# `grpo-router` Phase 0 Implementation Plan (Laptop-Only, Zero GPU Spend)

Verified against `grpo-router/PROJECT_PLAN.md`, `AGENTS.md`, and the actual files in `grpo-study/results/{raw,evals}` and `grpo-study/data/`.

---

## 1. Verified Trace Extraction Contract (`grpo-study` -> `grpo-router`)

### What actually exists on disk
| Source in `grpo-study` | Exists? | Granularity | Exact Schema / Stats |
|---|---|---|---|
| `results/raw/{R2_lr3e-6_seed0, R2_lr3e-6_seed1, R_G8_seed0, R_G8_seed1}/completions.jsonl` | **Yes** (4 runs, 81–132 MB each) | **Per-rollout** (80 steps x 32 prompts x G=8 = 20,480 rows/run) | `step, prompt_index, sample, text, completion_ids, reward, format_ok, finish, logprobs`. `R2_lr3e-6_seed0` `len(completion_ids)`: min 18, p50 107, p90 185, p95 233, p99 512, max 512, mean 124.2 (`stop`: 19,997, `eos`: 148, `length`: 335). |
| `results/raw/{P_lr1e-6, P_lr3e-6}/completions.jsonl` | **Yes** (2 runs, ~18 MB each) | **Per-rollout** (20 steps x 32 prompts x G=8 = 5,120 rows/run) | Same schema as above. |
| `results/raw/A_G{2,4,16}_seed{0,1}/` | **No `completions.jsonl`** | Step-level only (`metrics.jsonl`) + `val_completions.jsonl` (no `completion_ids`) | Do **not** assume per-rollout training traces exist for G in {2, 4, 16}. |
| `results/evals/*.json` (`base.json`, `R2_seed0_step80.json`, etc.) | **Yes** (11 files) | Per-question eval (`n=1024`, `modes.{greedy,sample}`) | Parallel arrays `reward, format_ok, length, finish, texts` (1 sample/prompt, not grouped). |
| `data/train.jsonl` | **Yes** (3.5 MB) | Per-question text | `question, answer` indexed by `prompt_index`. |

### Extraction script contract (`sim/extract_traces.py`)
- **Primary input:** `grpo-study/results/raw/R2_lr3e-6_seed0/completions.jsonl` (and `seed1`, `R_G8_seed0` as secondary fixtures). Read-only dependency.
- **Missing field handling (`prompt_len`):** `completions.jsonl` does **not** record `prompt_len`. Compute `prompt_len` via:
  1. Exact tokenization of the 3-shot GSM8K template + `data/train.jsonl[prompt_index]["question"]` using local `.hf_cache` OLMo-2 tokenizer if present; or
  2. Deterministic fallback (`shared_prefix_tokens=320` + `round(len(question.split()) * 1.35)`), explicitly tagged `"prompt_len_source": "tokenized" | "estimated"`.
- **Output fixture schema** (`sim/traces/r2_seed0_g8.jsonl`, ~250 KB, git-tracked):
  One JSON object per `(step, prompt_index)`:
  ```json
  {
    "run_id": "R2_lr3e-6_seed0",
    "step": 1,
    "prompt_index": 3155,
    "shared_prefix_id": "gsm8k_3shot_v1",
    "shared_prefix_len": 320,
    "prompt_len": 384,
    "prompt_len_source": "tokenized",
    "completion_lens": [142, 98, 211, 89, 105, 512, 114, 93],
    "rewards": [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
    "finishes": ["stop", "stop", "stop", "stop", "stop", "length", "stop", "stop"]
  }
  ```
- **Deriving G in {4, 16} & Regime B in Phase 0 (explicitly labeled):**
  - **G=4 (Regime A):** Deterministic subsample of first 4 rollouts per `R2` group.
  - **G=16 (Regime A):** Deterministic seeded bootstrap/pairing from the `R2` (G=8) group's empirical lengths (labeled `derived_from_g8_bootstrap`).
  - **Regime B (Long-shared-prefix + heavy-tail):** Deterministic transform of `R2` traces: `shared_prefix_len` scaled to 2,048 or 4,096 tokens (either shared across all prompts in a bucket or 2-turn self-correction where turn 2 extends turn 1's KV prefix) + completion lengths scaled by 2–4x with cap at 1,024 or 2,048 (labeled `synthetic_regime_b`).

---

## 2. Module Interfaces & Data Structures

All core modules use Python 3.11+ stdlib + `dataclasses` / `typing` (zero heavy ML dependencies in Phase 0).

### `router/radix.py` (~120 LOC)
- **Block hashing:**
  ```python
  BlockHash = bytes  # 8-byte (64-bit) blake2b cumulative hash

  def compute_block_hashes(
      token_ids: Sequence[int],
      block_size: int = 16,
      drop_incomplete_tail: bool = True,
  ) -> tuple[BlockHash, ...]:
      """Cumulative hash: h_i = blake2b(h_{i-1} || block_i, digest_size=8)."""
  ```
- **Data structure:** `VersionedPrefixRadixTree`
  - Keyed by `(policy_version: int, block_hash: BlockHash)` so prefix entries from stale weights never match newer policy versions and workers can roll over asynchronously without a stop-the-world flush.
  - Public methods: `insert`, `match_prefix`, `evict_worker`, `evict_block_prefix`, `invalidate_below`, `flush_all`.

### `router/tracker.py` (~80 LOC)
- `WorkerLoad` (frozen dataclass): `worker_id`, `policy_version`, `active_prefill_blocks`, `active_decode_blocks`, `active_seqs`, `active_requests`, `kv_capacity_blocks`, `total_active_blocks`.
- `ActiveRequest` (dataclass): `req_id`, `worker_id`, `policy_version`, `group_id`, `num_seqs`, `uncached_prefill_blocks`, `cached_prefix_blocks`, `decode_blocks`.
- `ActiveSlotTracker`: `register_worker`, `set_worker_version`, `admit`, `finish_prefill`, `advance_decode`, `complete`, `snapshot(policy_version=...)`.

### `router/policy.py` (~140 LOC)
- `RoutingRequest`, `RouteDecision`, `RoutingPolicy` protocol (`route(req, radix, tracker) -> list[RouteDecision]`).
- **5 mandatory policies** (deterministic tie-breaking on `(score, active_decode_blocks, active_prefill_blocks, worker_id)`):
  1. `rr_rollout` (per-rollout round-robin)
  2. `rr_group` (prompt-level round-robin, honest strong baseline)
  3. `least_loaded` (alpha=0, beta=1)
  4. `pure_prefix` (alpha=1, beta=0)
  5. `kv_balanced(alpha, beta=1.0)` (alpha in {0.1, 0.5, 1.0, 2.0, 5.0})
- **Step-level LPT ordering:** `order_group_requests(requests, mode in {"fifo", "lpt_prompt_len", "lpt_est_decode", "lpt_oracle"})`.
- **Optional straggler-aware group splitting:** evaluates `m in {1, 2, 4}` (`m | G`, `m <= W`), splitting only when estimated marginal decode/tail savings exceed `alpha * (m - 1) * uncached_prefill`.

### `sim/replay_sim.py` (~220 LOC)
- Discrete-event `heapq` engine with exact next-completion event jumps (no fixed-dt quantization error).
- Analytical `LatencyModel` (Phase 0 placeholder, swappable with Phase 1 GPU-profiled curves).
- Per-worker finite LRU KV cache (`OrderedDict`) that calls `radix.evict_block_prefix(...)` on eviction so radix state reflects real cache pressure.
- Execution modes: `sync` (barrier per step + `learner_s` + `weight_sync_s` + `policy_version += 1`) and `async_1step` (staggered worker version rollover).
- Metrics: `makespan_s`, `p50/p95/p99_req_latency_s`, `bubble_fraction`, `prefix_hit_rate`, `prefill_s`, `decode_s`, `weight_sync_s`, `throughput_tok_s`.

---

## 3. Frozen Phase 0 Simulation Hypotheses (Pre-Registered Before Sweeps & GPU Phase 1)

1. **H1 (Regime A — Short-prefix GSM8K `R2` trace, P~384, D~124, max 512):** `least_loaded` and `kv_balanced` (small alpha in [0.1, 0.5]) match or beat `rr_group` on makespan and p95/p99 by >=5–15% at W in {4, 8}; `pure_prefix` degrades makespan and bubble fraction at G >= 8 due to straggler pileups.
2. **H2 (Regime B — Long shared prefix P in {2048, 4096} + heavy-tail decode up to 2,048):** `kv_balanced` (alpha in [0.5, 2.0]) strictly Pareto-dominates both `rr_group` and `least_loaded`, reducing step makespan by >=15–25% at W in {4, 8}.
3. **H3 (LPT vs. FIFO scheduling in synchronous GRPO):** Descending estimated length (`lpt_est_decode` / `lpt_oracle`) reduces synchronous step makespan and bubble fraction vs. `fifo` (target >=8–15% bubble reduction at W >= 4).
4. **H4 (Straggler-aware group splitting):** Splitting G=16 -> 8+8 reduces makespan in Regime A (W >= 4) but hurts in Regime B (P=4096) unless decode imbalance exceeds the prefill break-even threshold.
5. **H5 (1-step-async versioned radix tree):** Staggered worker weight updates eliminate the global step barrier bubble while incurring a bounded cache-rewarm penalty proportional to weight-sync frequency.

---

## 4. Concrete Unit Test List (`tests/`)

- `tests/test_radix.py` (4 tests): cumulative prefix sensitivity, longest contiguous match, version isolation & invalidation, worker eviction & branch pruning.
- `tests/test_tracker.py` (3 tests): slot conservation lifecycle returning to 0, duplicate/unknown/negative guards, version-filtered snapshot.
- `tests/test_policy.py` (5 tests): `rr_rollout` vs `rr_group` distribution, deterministic tie-breaking, `kv_balanced` extremes matching `least_loaded` / `pure_prefix`, LPT ordering stability, group splitting conservation & break-even.
- `tests/test_sim.py` (4 tests): bitwise determinism, conservation invariants (`bubble_fraction`, completed rollouts, tracker=0 at end), LRU eviction syncing radix tree, async version rollover with zero stale hits.

---

## 5. Ordered Smallest-Step Checklist for Phase 0

1. Scaffold `grpo-router/{router,sim,tests,configs,results,docs}/`, `pytest.ini`, and `docs/STATUS.md` with frozen H1–H5.
2. Build & verify `sim/extract_traces.py` -> `sim/traces/r2_seed0_g8.jsonl` (assert 2,560 groups = 80 steps x 32 prompts).
3. Implement `router/radix.py` + `tests/test_radix.py`.
4. Implement `router/tracker.py` + `tests/test_tracker.py`.
5. Implement `router/policy.py` + `tests/test_policy.py`.
6. Implement `sim/replay_sim.py` + `tests/test_sim.py`.
7. Run `sim/run_phase0_sweep.py` (5 policies x 2 regimes x G in {4, 8, 16} x W in {2, 4, 8} x {fifo, lpt}), check H1–H5, update `docs/STATUS.md`.
