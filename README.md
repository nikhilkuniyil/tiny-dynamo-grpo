# `tiny-dynamo-grpo`

**A minimal, zero-dependency Python implementation (~780 LOC core) of NVIDIA Dynamo's KV-aware routing primitives tailored for GRPO reinforcement-learning rollouts — paired with a trace-driven discrete-event simulator.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](#quick-start)
[![Dependencies: None](https://img.shields.io/badge/dependencies-stdlib%20only-success.svg)](#architecture)
[![Tests](https://img.shields.io/badge/tests-20%20passing-brightgreen.svg)](#quick-start)
[![Companion Study](https://img.shields.io/badge/traces-grpo--dissected-111827.svg)](https://github.com/nikhilkuniyil/grpo-dissected)

> **Why GRPO + Dynamo?** Rollout generation consumes 60–85% of GRPO wall-clock time and hits the exact bottlenecks KV-aware routing solves: **shared prefixes** across groups/turns, **heavy-tailed decode stragglers** (wrong math chains ramble 50–70 tokens longer than right ones), and **periodic policy weight updates** requiring versioned KV cache invalidation.

---

## Architecture

```text
GRPO Trainer / Client
   │  POST /v1/rollout_group  {prompt, token_ids, n=G, max_tokens}
   ▼
router/server.py  (GRPORouterEngine, stdlib ThreadingHTTPServer)
   ├─ 1. compute_block_hashes(token_ids, block_size=16)         [router/radix.py]
   ├─ 2. policy.route(req, radix, tracker) -> RouteDecision(s)  [router/policy.py]
   ├─ 3. tracker.admit(ActiveRequest)  (immediate slot reservation)
   ├─ 4. POST http://worker_k/v1/completions  (parallel across split workers)
   └─ 5. On return: radix.insert(worker_k, policy_ver, hashes) + tracker.complete()

On GRPO Policy Weight Update:
   POST /admin/bump_version  (global or rolling per-worker async update)
   └─ tracker.set_worker_version(...) + radix.evict_worker(...) + radix.invalidate_below(...)
```

### Core Dynamo Primitives Preserved (782 LOC, Zero External Packages)

| Dynamo Component | Implementation | LOC |
|---|---|---:|
| **KV Prefix Indexer (Radix Tree)** | [`router/radix.py`](router/radix.py) — Cumulative 64-bit `blake2b` block hashing, `(policy_version, block_hash)` isolation, subtree LRU eviction, version invalidation | 168 |
| **Active Slot / KV Block Tracker** | [`router/tracker.py`](router/tracker.py) — Per-worker `active_prefill_blocks`, `active_decode_blocks`, `active_seqs`, `policy_version`, strict conservation invariants | 135 |
| **KV-Aware Cost Router + Baselines** | [`router/policy.py`](router/policy.py) — $\alpha \cdot \text{UncachedPrefill} + \beta \cdot \text{ActiveLoad}$ with admission-slot reservation, 5 policies, LPT ordering, optional group splitting | 233 |
| **Live Cluster HTTP Router** | [`router/server.py`](router/server.py) — `/v1/rollout_group`, `/admin/bump_version`, `/admin/flush`, `/health` for live vLLM/SGLang workers | 245 |

*Explicitly out of scope (to stay minimal & readable):* disaggregated prefill→decode RDMA KV transfer (NIXL), live engine eviction pub/sub (NATS/etcd), and distributed NCCL weight broadcast. See [`docs/ARCHITECTURE_REPORT.md`](docs/ARCHITECTURE_REPORT.md) for the full design boundary.

---

## Phase 0 Simulation Results (Real `OLMo-2-1B` GSM8K Traces)

Replaying 20 steps of real `G=8` rollout traces extracted from [`grpo-dissected`](https://github.com/nikhilkuniyil/grpo-dissected) (`W=4` workers, leaf-first finite LRU caches synced to the radix tree, apples-to-apples group-level `p95` latency, zero oracle leakage, exact GPU-second time conservation):

| Experiment | Configuration | Rollout Wall (s) | Group p95 (s) | Bubble % | Prefix Hit % | Throughput (tok/s) | Key Finding |
|---|---|---:|---:|---:|---:|---:|---|
| **H1 (Regime A, `P≈384`)** | `rr_rollout` (strawman) | 145.06 | 6.81 | 8.3% | 96.7% | 4,222 | 1.44× slower — never use as sole baseline |
| | `rr_group` (honest baseline) | **100.58** | 4.52 | 14.0% | 75.1% | **6,090** | Ties dynamic routers under tight `max_inflight=2` cap |
| | `kv_balanced (α=1.0)` | 101.01 | 4.50 | 14.4% | 75.1% | 6,064 | Tight admission caps leave only 1 free worker at a time |
| **H2 (Regime B, `P=2,048`)** | `rr_group` / `kv_balanced` | 282.6–284.4 | 12.66 | 13.5–14.0% | 54.8–55.0% | 5,384–5,418 | Saturation collapses policy choice unless headroom (`W≥8` or higher cap) exists |
| **H3 (LPT Scheduling)** | `kv_balanced` + `lpt_est_decode` (`r=0.57`, A) | **89.54** | **4.42** | **6.4%** | 75.1% | **6,841** | **`-11.4%` makespan**, cuts bubble >2× (zero oracle leak!) |
| | `kv_balanced` + `lpt_est_decode` (`r=0.57`, B) | **253.10** | **12.49** | **6.0%** | 53.9% | **6,050** | **`-11.0%` makespan** (~73% of oracle `-15.0%`) |
| **H4 (Group Split, `G=16`)** | `kv_balanced_split` vs intact (A / B) | 125.9 vs 116.9 | 5.81 vs 5.28 | 12.4% | 76.6% | 9,761 | Honest negative: splitting hurts batching & group p95 under saturation |
| **H5 (Async Pipelining)** | `async_1step` staggered drain-sync (B) | **249.48** | **7.08** | **0.5%** | 54.7% | **6,138** | **`-12.3%` wall time**, **`-44%` group p95**, bubble `14.0% → 0.5%` |

---

## Repository Structure

```text
tiny-dynamo-grpo/
├── router/                 # Core stdlib router: radix.py, tracker.py, policy.py, server.py
├── sim/                    # extract_traces.py, replay_sim.py, run_phase0_sweep.py, traces/*.jsonl
├── workers/                # launch_vllm.sh (1 GPU per worker, --enable-prefix-caching)
├── tests/                  # 17 unit + live HTTP integration tests (mock vLLM workers)
├── results/sim_phase0/     # Sweep summary JSON
├── docs/                   # ARCHITECTURE_REPORT.md, STATUS.md
├── PROJECT_PLAN.md         # Full systems roadmap & anti-trap benchmark design
└── PHASE0_PLAN.md          # Frozen Phase 0 hypotheses & module contracts
```

---

## Quick Start

```bash
# 1. Run all 17 unit + live HTTP integration tests (zero dependencies, ~1.5s)
pytest -q

# 2. Replay real grpo-dissected traces across all 5 policies & 2 regimes
python3 -m sim.run_phase0_sweep

# 3. Launch live router against vLLM workers (GPU Phase 1)
bash workers/launch_vllm.sh 2 8001 allenai/OLMo-2-0425-1B
python3 -m router.server \
  --workers http://127.0.0.1:8001,http://127.0.0.1:8002 \
  --policy kv_balanced --alpha 1.0 --port 8000
```

---

## Roadmap

- [x] **Phase 0 (Complete):** Versioned radix tree, admission-aware slot tracker, 5 policies + LPT + group splitting, live HTTP router, trace-driven simulator, 17 passing tests, H1–H5 sweep.
- [ ] **Phase 1 (Next, 2×–4× GPU node):** Profile real `OLMo-2-0425-1B` vLLM prefill/decode curves, calibrate `LatencyModel`, and validate the 5-policy × 2-regime matrix on live GPUs.
- [ ] **Phase 2:** End-to-end 20–40 step GRPO training loop validating wall-clock speedup and reward/KL parity.

---

## Citation

```bibtex
@misc{kuniyil2026tinydynamogrpo,
  author       = {Nikhil Kuniyil},
  title        = {tiny-dynamo-grpo: Lightweight KV-Aware and Straggler-Aware Rollout Routing for GRPO},
  year         = {2026},
  howpublished = {\url{https://github.com/nikhilkuniyil/tiny-dynamo-grpo}}
}
```
