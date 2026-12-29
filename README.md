# `tiny-dynamo-grpo`

**A minimal, zero-dependency Python implementation (~780 LOC core) of NVIDIA Dynamo's KV-aware routing primitives tailored for GRPO reinforcement-learning rollouts — benchmarked live on 4× NVIDIA RTX 3090 GPUs.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](#quick-start)
[![Dependencies: None](https://img.shields.io/badge/dependencies-stdlib%20only-success.svg)](#architecture)
[![Tests](https://img.shields.io/badge/tests-21%20passing-brightgreen.svg)](#quick-start)
[![Companion Study](https://img.shields.io/badge/traces-grpo--dissected-111827.svg)](https://github.com/nikhilkuniyil/grpo-dissected)

> **Companion Writeup:** [*Building a Minimal Dynamo-Style KV Router for GRPO Rollouts (and Benchmarking It on 4× RTX 3090s)*](docs/article3_tiny_dynamo_grpo.md)
> **Related RL & Interp Repo:** [`grpo-dissected`](https://github.com/nikhilkuniyil/grpo-dissected) — source of the real `OLMo-2-0425-1B` GSM8K rollout traces and the solvability probe motivating LPT scheduling.

---

## Why This Exists

In GRPO (and RLVR post-training generally), autoregressive rollout generation eats **60–85% of wall-clock training time**. Yet most RL tutorials treat rollout generation as a black-box `model.generate()` call, while most LLM serving posts only test synthetic chat traffic.

GRPO rollouts naturally hit the exact bottlenecks KV-aware routers like NVIDIA Dynamo are built to solve—plus one RL-specific twist:

1. **Prefix sharing:** Each prompt spawns a group of $G$ rollouts sharing the exact same prompt prefix (and in long-context or multi-turn reasoning, multiple prompts share 2k–4k token prefixes).
2. **Decode stragglers:** Reasoning lengths are heavily skewed—wrong math chains ramble much longer than correct ones, leaving some GPUs idle at the step barrier while one GPU finishes a long tail.
3. **Policy weight updates:** Unlike static inference serving, model weights change every RL step, so cached KV prefixes become stale and must be invalidated cleanly across workers.

This repo implements the core routing ideas in readable, dependency-free Python and tests them against honest baselines on **4 isolated RTX 3090 GPUs running `vLLM`** (replaying real completion-length traces from `grpo-dissected` with controlled token lengths so every policy does identical work).

<p align="center">
  <img src="results/figures/fig4_sync_vs_async.svg" alt="Sync barrier vs 1-step-async versioned radix tree on live 4x RTX 3090s" width="94%"/>
</p>

---

## What the Experiments Test

Rather than comparing only against a weak baseline, the benchmark suite (`benchmarks/`) asks five concrete systems questions on live 4× RTX 3090 hardware:

1. **Hardware Calibration (`profile_gpu.py`):** How much faster is a warm vLLM prefix-cache hit than a cold prefill across prompt lengths (`384` to `3,584` tokens), and how does decode latency scale with concurrent batch size? *(Prefix caching yields up to a `10.6×` TTFT speedup at long prompts, while decode throughput scales strongly with batch size.)*
2. **Routing Policies Across Two Regimes (`exp2_regimeA`, `exp2_regimeB`):** Does balanced KV-aware routing actually beat prompt-level Round-Robin (`rr_group`, the honest baseline)?
   - On **short-prefix GSM8K**, `rr_group` is already within ~1% of optimal once every worker warms the single shared prompt (exposing per-rollout Round-Robin as a `3.5×` strawman).
   - On **long shared prefixes (`P = 2,048`)**, naive `pure_prefix` routing causes straggler pileups on cache-hot GPUs and posts the *worst* wall time, whereas balanced KV-aware routing (`α = 1.0`) gets the fastest wall time and cuts `p95` TTFT by `42%`.
3. **Difficulty-Aware LPT Scheduling (`exp3_lpt`):** In synchronous GRPO, can we hide stragglers inside the step barrier by dispatching predicted-hard prompts first? Sorting by prompt length fails, while a realistic noisy predictor calibrated to `grpo-dissected`'s Layer-10 solvability probe (`r = 0.57`, zero oracle leakage) cuts live rollout wall time by **`9.0%`**—capturing `88%` of the oracle upper bound.
4. **Group Splitting (`exp4_split`):** When $G = 16$, is it better to keep all 16 rollouts on one GPU or split them across workers? Splitting shaves ~2% off wall time but spikes `p95` TTFT `8×` by triggering extra concurrent prefills and hurting intra-worker decode batching.
5. **Sync Step Barriers vs. 1-Step-Async Versioned Routing (`exp5_async`):** How much do we gain by replacing stop-the-world step barriers + global cache flushes with a continuous pipeline where workers roll over to `policy_version + 1` one by one using `(policy_version, block_hash)` radix keys? On 4× RTX 3090s, this was the single biggest win: **`-17.3%` rollout wall time**, **`-26%` group `p95` latency**, **`-85%` `p95` TTFT**, and **`+20.9%` throughput**.

*(Full tables, raw JSONs, and plots live in [`docs/article3_tiny_dynamo_grpo.md`](docs/article3_tiny_dynamo_grpo.md), [`docs/STATUS.md`](docs/STATUS.md), and [`results/phase1/`](results/phase1/).)*

<details>
<summary><b>Click to view the other live 4× RTX 3090 figures</b></summary>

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

| Dynamo Primitive | Implementation |
|---|---|
| **KV Prefix Indexer** | [`router/radix.py`](router/radix.py) — Cumulative 64-bit `blake2b` block hashing, `(policy_version, block_hash)` isolation, iterative leaf-first eviction |
| **Active Slot Tracker** | [`router/tracker.py`](router/tracker.py) — Per-worker prefill, decode, and active sequence slot accounting with strict conservation invariants |
| **KV-Aware Router & Baselines** | [`router/policy.py`](router/policy.py) — $\alpha \cdot \text{UncachedPrefill} + \beta \cdot \text{ActiveLoad}$ with immediate admission reservation, 5 policies, LPT ordering, group splitting |
| **Live HTTP/SSE Cluster Router** | [`router/server.py`](router/server.py) — Live SSE TTFT + decode tracking, leaf-first bounded LRU, atomic `/admin/bump_version` + `/reset_prefix_cache` |

---

## Repository Structure

```text
tiny-dynamo-grpo/
├── router/                 # Core stdlib router: radix.py, tracker.py, policy.py, server.py
├── sim/                    # Trace extractor + exact next-event discrete-event simulator
├── benchmarks/             # profile_gpu.py, run_live_matrix.py, make_figures.py
├── workers/                # setup_gpu_node.sh, launch_vllm.sh (auto bf16/fp16, --block-size 16)
├── tests/                  # 21 unit + live HTTP/SSE integration tests (mock vLLM workers)
├── results/                # Phase 0 sim sweep, live 4x RTX 3090 JSONs, and SVG figures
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

## Citation

```bibtex
@misc{kuniyil2026tinydynamogrpo,
  author       = {Nikhil Kuniyil},
  title        = {tiny-dynamo-grpo: Lightweight KV-Aware and Straggler-Aware Rollout Routing for GRPO},
  year         = {2026},
  howpublished = {\url{https://github.com/nikhilkuniyil/tiny-dynamo-grpo}}
}
```
