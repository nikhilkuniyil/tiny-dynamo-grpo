# `tiny-dynamo-grpo`

A minimal, zero-dependency Python implementation (~780 LOC core) of NVIDIA Dynamo's KV-aware routing primitives for GRPO rollouts, benchmarked live on 4× RTX 3090 GPUs.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](#quick-start)
[![Dependencies: None](https://img.shields.io/badge/dependencies-stdlib%20only-success.svg)](#whats-inside)
[![Tests](https://img.shields.io/badge/tests-21%20passing-brightgreen.svg)](#quick-start)
[![Companion Study](https://img.shields.io/badge/traces-grpo--dissected-111827.svg)](https://github.com/nikhilkuniyil/grpo-dissected)

[Writeup](docs/article3_tiny_dynamo_grpo.md) · [Architecture](docs/ARCHITECTURE_REPORT.md) · [Companion Study (`grpo-dissected`)](https://github.com/nikhilkuniyil/grpo-dissected)

<p align="center">
  <img src="results/figures/fig4_sync_vs_async.svg" alt="Sync barrier vs 1-step-async versioned radix tree on 4x RTX 3090s" width="92%"/>
</p>

## What's Inside

- **Versioned Prefix Radix Tree** ([`router/radix.py`](router/radix.py)) — tracks `(policy_version, cumulative_block_hash) → workers` so RL weight updates cleanly invalidate stale KV blocks without a global stall.
- **Active Slot Tracker** ([`router/tracker.py`](router/tracker.py)) — tracks in-flight prefill, decode, and sequence slots per GPU with immediate admission reservation.
- **KV-Aware Router & Baselines** ([`router/policy.py`](router/policy.py)) — balances uncached prefill vs. active decode load against `rr_rollout`, `rr_group`, `least_loaded`, and `pure_prefix`, plus LPT ordering and optional group splitting.
- **Live HTTP/SSE Router** ([`router/server.py`](router/server.py)) — streams SSE chunks from isolated `vLLM` workers for live TTFT and decode-block tracking, with `/admin/bump_version` for rolling policy updates.
- **Trace-Driven Simulator & Live 4× RTX 3090 Suite** ([`sim/`](sim/), [`benchmarks/`](benchmarks/)) — replays real `OLMo-2-0425-1B` GSM8K length traces across short/long shared prefixes, difficulty-aware LPT scheduling, group splitting, and 1-step-async pipelining.

<details>
<summary><b>More figures (RTX 3090 profile, Policy Pareto frontier, LPT scheduling)</b></summary>

![RTX 3090 hardware profile](results/figures/fig1_gpu_profile.svg)
![Routing policies](results/figures/fig2_policies_regimes.svg)
![LPT scheduling](results/figures/fig3_lpt_scheduling.svg)

</details>

## Quick Start

```bash
# Run all 21 unit + live HTTP/SSE tests (stdlib only, ~2.5s)
pytest -q

# Replay real GRPO traces in the discrete-event simulator
python3 -m sim.run_phase0_sweep

# Regenerate all SVG figures from live 4x RTX 3090 logs
python3 -m benchmarks.make_figures

# Launch 4 isolated vLLM workers & run a live benchmark (Ampere/Ada GPUs)
bash workers/setup_gpu_node.sh
bash workers/launch_vllm.sh 4 8001 allenai/OLMo-2-0425-1B
.venv/bin/python -m benchmarks.run_live_matrix --workers http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004 --exp exp5_async
```

## Layout

```text
router/        radix.py, tracker.py, policy.py, server.py (stdlib only)
sim/           extract_traces.py, replay_sim.py, run_phase0_sweep.py, traces/
benchmarks/    profile_gpu.py, run_live_matrix.py, make_figures.py
workers/       setup_gpu_node.sh, launch_vllm.sh
tests/         21 unit + live HTTP/SSE tests
results/       phase0 sim JSON, live 4x RTX 3090 JSONs, SVG figures
docs/          article3_tiny_dynamo_grpo.md, ARCHITECTURE_REPORT.md, STATUS.md
```

## Citation

```bibtex
@misc{kuniyil2026tinydynamogrpo,
  author       = {Nikhil Kuniyil},
  title        = {tiny-dynamo-grpo: Lightweight KV-Aware Rollout Routing for GRPO},
  year         = {2026},
  howpublished = {\url{https://github.com/nikhilkuniyil/tiny-dynamo-grpo}}
}
```
