# `tiny-dynamo-grpo`

**A minimal, zero-dependency Python implementation (~780 LOC core) of NVIDIA Dynamo's KV-aware routing primitives tailored for GRPO reinforcement-learning rollouts — benchmarked live on 4× NVIDIA RTX 3090 GPUs.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](#quick-start)
[![Dependencies: None](https://img.shields.io/badge/dependencies-stdlib%20only-success.svg)](#architecture)
[![Tests](https://img.shields.io/badge/tests-21%20passing-brightgreen.svg)](#quick-start)
[![Companion Study](https://img.shields.io/badge/traces-grpo--dissected-111827.svg)](https://github.com/nikhilkuniyil/grpo-dissected)

> **Companion Writeup** (draft in `docs/`):
> - [*Building a Minimal Dynamo-Style KV Router for GRPO Rollouts (and Benchmarking It on 4× RTX 3090s)*](docs/article3_tiny_dynamo_grpo.md)
> - **Related RL & Interp Repo:** [`grpo-dissected`](https://github.com/nikhilkuniyil/grpo-dissected) — source of the real `OLMo-2-0425-1B` GSM8K rollout traces and the `r=0.57` solvability probe motivating LPT scheduling.

<p align="center">
  <img src="results/figures/fig4_sync_vs_async.svg" alt="Sync barrier vs 1-step-async versioned radix tree on live 4x RTX 3090s" width="96%"/>
</p>

---

## Live 4× RTX 3090 Benchmark Highlights (`vLLM 0.36.0`, `bf16`, `--block-size 16`)

All 5 experiments ran across **4 isolated RTX 3090 (24 GB) vLLM workers** (`1` GPU/worker, `--enable-prefix-caching`), replaying real `grpo-dissected` completion-length traces with controlled `ignore_eos=True` token budgets (zero sampling-length confound):

| Experiment | Configuration | Rollout Wall (s) | Group p95 (s) | TTFT p95 | Hit % | Throughput (tok/s) | Finding |
|---|---|---:|---:|---:|---:|---:|---|
| **Exp 1 (Profile)** | Cold → Warm TTFT (`P=384..3584`) | — | — | **8.7–12.9 ms** | — | 4,622 (1 GPU, B=32) | **`2.2× → 10.6×`** prefix-cache prefill speedup |
| **Exp 2A (`P≈384`)** | `rr_rollout` (strawman) | 73.40 | 11.74 | 6,183 ms | 43.1% | 3,693 | `3.5×` slower — never use as sole baseline |
| | `rr_group` vs. `kv_balanced (α=1)` | 21.23 vs **20.99** | 2.96 | 48 ms | 43.1% | **12,916** | `rr_group` is already within `1.1%` on 1 short prefix |
| **Exp 2B (`P=2,048`)** | `rr_group` (baseline) | 106.02 | 15.61 | 463 ms | 38.6% | 6,392 | High TTFT from missed multi-bucket prefixes |
| | `pure_prefix` | 110.59 | 16.18 | 275 ms | 48.3% | 6,128 | **Worst wall time** — straggler pileup on hot GPUs |
| | **`kv_balanced (α=1.0)`** | **105.66** | 16.10 | **270 ms** | 41.2% | **6,414** | Fastest wall + **`-42%` TTFT p95** vs. `rr_group` |
| **Exp 3 (LPT Sync)** | `fifo` vs. `lpt_prompt_len` | 128.66 vs 131.03 | 19.11 | 196 ms | 58.9% | 5,267 | Prompt length fails (`+1.8%` slower) |
| | **`lpt_est_decode` (`r=0.57`)** | **117.10** | 19.93 | **179 ms** | 55.9% | **5,787** | **`-9.0%` wall time** (`88%` of oracle `-10.2%`!) |
| **Exp 4 (`G=16` Split)** | Intact vs. `split` (`P≈384`) | 36.67 vs 35.96 | 5.40 vs 5.53 | 52 → **413 ms** | 65.8% | 15,078 | Minor wall gain, **`8×` TTFT spike** from extra prefills |
| **Exp 5 (Async)** | `sync` vs. **`async_1step`** (`P=2,048`) | 108.15 → **89.48** | 16.68 → **12.35** | 481 → **72 ms** | 40.6 → **56.9%** | **7,574** | **`-17.3%` wall, `-26%` p95g, `-85%` TTFT, `+20.9%` tok/s** |

<details>
<summary><b>Click to expand additional live 4× RTX 3090 figures (GPU profile, Policy Pareto frontier, LPT scheduling)</b></summary>

![RTX 3090 hardware profile](results/figures/fig1_gpu_profile.svg)
![Routing policies across Regime A and Regime B](results/figures/fig2_policies_regimes.svg)
![Difficulty-aware LPT scheduling](results/figures/fig3_lpt_scheduling.svg)

</details>

---

## Architecture

```text
GRPO Trainer / Client
   │  POST /v1/rollout_group  {token_ids, n=G, max_tokens, stream=true}
   ▼
router/server.py  (GRPORouterEngine, stdlib ThreadingHTTPServer)
   ├─ 1. compute_block_hashes(token_ids, block_size=16)         [router/radix.py]
   ├─ 2. policy.route(req, radix, tracker) -> RouteDecision(s)  [router/policy.py]
   ├─ 3. tracker.admit(ActiveRequest)  (immediate slot reservation)
   ├─ 4. POST http://worker_k/v1/completions  (SSE stream: live TTFT + decode blocks)
   └─ 5. On first token: radix.insert(worker_k, policy_ver, hashes) + finish_prefill()

On GRPO Policy Weight Update:
   POST /admin/bump_version  (global or rolling per-worker async update)
   └─ tracker.set_worker_version(...) + radix.evict_worker(...) + radix.invalidate_below(...)
```

### Core Dynamo Primitives Preserved (Zero External Dependencies)

| Dynamo Component | Implementation | LOC |
|---|---|---:|
| **KV Prefix Indexer (Radix Tree)** | [`router/radix.py`](router/radix.py) — Cumulative 64-bit `blake2b` block hashing, `(policy_version, block_hash)` isolation, iterative subtree eviction, version invalidation | 173 |
| **Active Slot / KV Block Tracker** | [`router/tracker.py`](router/tracker.py) — Per-worker `active_prefill_blocks`, `active_decode_blocks`, `active_seqs`, `policy_version`, strict conservation invariants | 144 |
| **KV-Aware Cost Router + Baselines** | [`router/policy.py`](router/policy.py) — $\alpha \cdot \text{UncachedPrefill} + \beta \cdot \text{ActiveLoad}$ with immediate admission-slot reservation, 5 policies, LPT ordering, optional group splitting | 240 |
| **Live Cluster HTTP/SSE Router** | [`router/server.py`](router/server.py) — Streaming SSE TTFT + live `advance_decode`, leaf-first bounded LRU, atomic `/admin/bump_version` + `/reset_prefix_cache` | 350 |

---

## Repository Structure

```text
tiny-dynamo-grpo/
├── router/                 # Core stdlib router: radix.py, tracker.py, policy.py, server.py
├── sim/                    # extract_traces.py, replay_sim.py, run_phase0_sweep.py, traces/*.jsonl
├── benchmarks/             # profile_gpu.py, run_live_matrix.py, make_figures.py
├── workers/                # setup_gpu_node.sh, launch_vllm.sh (auto bf16/fp16, --block-size 16)
├── tests/                  # 21 unit + live HTTP/SSE integration tests (mock vLLM workers)
├── results/
│   ├── sim_phase0/         # Calibrated discrete-event simulator sweep JSON
│   ├── phase1/             # Live 4x RTX 3090 vLLM benchmark JSONs (Exp 1-5)
│   └── figures/            # Publication vector SVGs generated from live 4x 3090 results
└── docs/                   # ARCHITECTURE_REPORT.md, STATUS.md, article3_tiny_dynamo_grpo.md
```

---

## Quick Start

```bash
# 1. Run all 21 unit + live HTTP/SSE tests locally (zero dependencies, ~2.5s)
pytest -q

# 2. Replay real grpo-dissected traces in the discrete-event simulator
python3 -m sim.run_phase0_sweep

# 3. Regenerate all 4 SVG figures from live 4x RTX 3090 results
python3 -m benchmarks.make_figures

# 4. Run live multi-GPU benchmarks (2x-4x Ampere/Ada GPUs)
bash workers/setup_gpu_node.sh
bash workers/launch_vllm.sh 4 8001 allenai/OLMo-2-0425-1B
.venv/bin/python -m benchmarks.profile_gpu --worker http://127.0.0.1:8001
.venv/bin/python -m benchmarks.run_live_matrix --workers http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004 --exp exp5_async
```

---

## Roadmap

- [x] **Phase 0 (Complete):** Versioned radix tree, admission-aware slot tracker, 5 policies + LPT + group splitting, live HTTP/SSE router, discrete-event simulator, 21 passing tests.
- [x] **Phase 1 (Complete):** Live 4× RTX 3090 `vLLM` hardware calibration & Experiments 1–5 (`gpu_profile`, `exp2_regimeA/B`, `exp3_lpt`, `exp4_split`, `exp5_async`), 4 SVG figures, and Article 3 draft.
- [ ] **Phase 2 (Optional):** End-to-end 20–40 step GRPO training loop measuring real NCCL weight-broadcast cost and 1-step-async reward/KL staleness frontier.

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
