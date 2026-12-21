# `grpo-router` Architecture & Onboarding Report

**Purpose:** A minimal, zero-dependency Python implementation of NVIDIA Dynamo's core KV-aware routing primitives tailored specifically to GRPO reinforcement-learning rollouts, paired with a trace-driven discrete-event simulator calibrated to real `grpo-study` rollout traces.

---

## 1. Does This Preserve Dynamo's Core Functionality with Minimal Complexity?

**Yes — with an explicit, intentional boundary between core routing logic and distributed infrastructure.**

The entire live router (`router/*.py`) is **782 lines of pure Python stdlib** (zero external packages, `17/17` tests passing in `1.66s`), preserving all four core algorithmic pillars of Dynamo's KV-aware router plus the RL weight-update extension:

| Core Dynamo Concept | What We Built (`grpo-router`) | Exact File & LOC |
|---|---|---|
| **KV Prefix Indexer (Radix Tree)** | Cumulative 64-bit `blake2b` block hashing + `VersionedPrefixRadixTree` keyed by `(policy_version, block_hash)` supporting `insert`, `match_prefix`, subtree `evict_block_prefix`, `evict_worker`, `invalidate_below`, `flush_all`. | [router/radix.py](file:///Users/nikhilkuniyil/Documents/ml-research-roadmap/grpo-router/router/radix.py) (168 LOC) |
| **Active Slot / KV Block Tracker** | `ActiveSlotTracker` tracking per-worker `active_prefill_blocks`, `active_decode_blocks`, `active_seqs`, `active_requests`, `kv_capacity_blocks`, and `policy_version` with strict conservation invariants. | [router/tracker.py](file:///Users/nikhilkuniyil/Documents/ml-research-roadmap/grpo-router/router/tracker.py) (135 LOC) |
| **KV-Aware Cost Function + Baselines** | $\text{cost}(w, r) = \alpha \cdot \text{UncachedPrefillBlocks}(w, r) + \beta \cdot \text{ActiveLoad}(w)$ (with immediate admission-slot reservation), plus honest baselines (`rr_rollout`, `rr_group`, `least_loaded`, `pure_prefix`), step-level LPT ordering, and optional straggler-aware group splitting. | [router/policy.py](file:///Users/nikhilkuniyil/Documents/ml-research-roadmap/grpo-router/router/policy.py) (233 LOC) |
| **Live Cluster Router + RL Weight-Sync Hook** | Multithreaded stdlib HTTP router (`POST /v1/rollout_group`, `POST /admin/bump_version`, `POST /admin/flush`, `GET /health`) forwarding to vLLM/SGLang `/v1/completions` workers with real-time tracker & radix updates. | [router/server.py](file:///Users/nikhilkuniyil/Documents/ml-research-roadmap/grpo-router/router/server.py) (245 LOC) |
| **Multi-GPU Worker Launcher** | Launches `W` independent vLLM workers (`1` GPU each, `--enable-prefix-caching`) on distinct ports. | [workers/launch_vllm.sh](file:///Users/nikhilkuniyil/Documents/ml-research-roadmap/grpo-router/workers/launch_vllm.sh) (23 LOC) |

### What Production Dynamo Has That We Intentionally Omitted (Scope Boundary)
Knowing what is *not* in a minimal implementation is just as important as knowing what *is*:
1. **Disaggregated prefill/decode KV transfer (NIXL / RDMA):** Each worker here handles both prefill and decode locally (standard co-located vLLM/SGLang workers). Disaggregated prefill→decode KV migration is out of scope for a minimal router.
2. **Real-time engine eviction pub/sub (NATS / etcd):** In production Dynamo, workers publish live KV block-eviction events over NATS to the router. Here, the simulator (`replay_sim.py`) models exact per-worker finite LRU eviction callbacks into `radix.evict_block_prefix`, while the live HTTP router (`server.py`) relies on `insert` + `/admin/bump_version` / `/admin/flush` (keeping the server dependency-free and readable).
3. **Distributed weight broadcast:** `server.py` exposes `/admin/bump_version` (global or per-worker rolling update) to invalidate stale KV cache entries when the learner updates weights; the actual weight sync mechanism (NCCL / shared filesystem / vLLM weight reload) lives in the training driver (Phase 2).

---

## 2. How a Request Flows End-to-End

```text
GRPO Trainer / Client
   │  POST /v1/rollout_group  {prompt, token_ids, n=G, max_tokens}
   ▼
router/server.py  (GRPORouterEngine)
   ├─ 1. compute_block_hashes(token_ids, block_size=16)       [router/radix.py]
   ├─ 2. policy.route(req, radix, tracker) -> RouteDecision(s) [router/policy.py]
   ├─ 3. tracker.admit(ActiveRequest)  (reserves prefill+seq slots immediately)
   ├─ 4. POST http://worker_k/v1/completions  (parallel if group split)
   ├─ 5. On return: radix.insert(worker_k, policy_ver, hashes) + tracker.complete()
   ▼
Returns gathered G completions + latency + workers_used

On GRPO weight update:
   POST /admin/bump_version  (global or worker_ids=[...] for rolling async update)
   └─ tracker.set_worker_version(...) + radix.evict_worker(...) + radix.invalidate_below(...)
```

---

## 3. Trace Pipeline & Simulator (`sim/`, 722 LOC)

- **[sim/extract_traces.py](file:///Users/nikhilkuniyil/Documents/ml-research-roadmap/grpo-router/sim/extract_traces.py) (95 LOC):** One-way read-only extractor from `../grpo-study/results/raw/R2_lr3e-6_seed{0,1}/completions.jsonl`. Produced `sim/traces/r2_lr3e-6_seed{0,1}_g8.jsonl` (`2,560` groups / `20,480` rollouts each; `seed0` completion lengths: `min=18, p50=107, p95=233, max=512, mean=124.2`).
- **[sim/replay_sim.py](file:///Users/nikhilkuniyil/Documents/ml-research-roadmap/grpo-router/sim/replay_sim.py) (515 LOC):** Exact next-event discrete-event continuous-batching simulator (no fixed-dt quantization error), with per-worker finite LRU caches synced to `VersionedPrefixRadixTree` and both `sync` (step barrier) and `async_1step` (staggered version rollover) modes.
- **[sim/run_phase0_sweep.py](file:///Users/nikhilkuniyil/Documents/ml-research-roadmap/grpo-router/sim/run_phase0_sweep.py) (111 LOC):** Reproducible sweep testing all 5 frozen hypotheses (`H1`–`H5`) → [results/sim_phase0/sweep_summary.json](file:///Users/nikhilkuniyil/Documents/ml-research-roadmap/grpo-router/results/sim_phase0/sweep_summary.json).

---

## 4. Key Phase 0 Findings (Already Publishable Systems Insights)

1. **Admission-slot reservation is mandatory:** Our first simulator pass scored only already-generated `active_decode_blocks`, which made newly admitted workers look empty until 16 tokens were generated and caused **53% idle bubble**. Reserving `active_prefill_blocks + active_decode_blocks + active_seqs` on admission fixed it immediately (`17.5%` bubble).
2. **Strawman vs. honest baseline (`H1`, Regime A — real GSM8K, `W=4, G=8`):** Naive per-rollout Round-Robin (`285.1s`) is `3.3×` slower than prompt-level `rr_group` (`90.1s`). Against the honest `rr_group` baseline, `kv_balanced` / `least_loaded` improve makespan modestly (`87.5s`, `-2.9%`) because all prompts share the same short prefix.
3. **Long shared prefixes (`H2`, Regime B — `P=2,048`, 4 prefix buckets):** `kv_balanced(α=1.0)` (`226.4s`, `19.9%` bubble) beats both `rr_group` (`239.6s`) and `least_loaded` (`239.1s`) while keeping lower straggler bubble than `pure_prefix` (`24.6%`).
4. **LPT difficulty scheduling is the biggest synchronous win (`H3`):** Prompt length (`lpt_prompt_len`) does not predict solve length, whereas estimated decode length (`lpt_est_decode`) cuts synchronous rollout wall time by **`-14.8%` in Regime A (`87.5s → 74.5s`, bubble `17.5% → 8.7%`)** and **`-11.3%` in Regime B (`226.4s → 200.8s`)**.
5. **Group splitting (`H4`, `G=16`) trades batching for tail latency:** Splitting slashes bubble (`19.0% → 4.6%`) and `p95` latency (`3.05s → 2.41s`), but *slows* total makespan in Regime A (`107.3s → 153.6s`) by losing intra-worker decode batching efficiency.
6. **1-step-async versioned routing (`H5`, Regime B):** Staggered worker version rollover with `(policy_version, block_hash)` keys cuts rollout wall time **`-35.8%` (`226.4s → 145.3s`)**, drops bubble **`19.9% → 3.2%`**, and lifts throughput **`+55.8%`**.

---

## 5. Verification & Next Steps

- **Tests (`tests/`, 344 LOC):** `17/17` passing (`0.08s` core + `1.6s` live HTTP integration with mock vLLM workers):
  - `tests/test_radix.py` (4), `tests/test_tracker.py` (3), `tests/test_policy.py` (5), `tests/test_sim.py` (4), `tests/test_server.py` (1 live HTTP end-to-end).
- **Next step (Phase 1 — requires GPU approval):** Rent a 2× or 4× cheap GPU node, run `workers/launch_vllm.sh`, profile real `OLMo-2-0425-1B` prefill/decode latency curves to calibrate `LatencyModel`, and validate the 5 policies + LPT + async version rollover on live vLLM workers.
