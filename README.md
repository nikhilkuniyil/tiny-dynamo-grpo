# GRPO-Router: Lightweight Dynamo-Style KV-Aware Rollout Routing

A minimal, zero-dependency Python implementation (~780 LOC core) of NVIDIA Dynamo's core KV-aware routing primitives tailored to **GRPO reinforcement-learning rollouts**, paired with a trace-driven discrete-event simulator replaying real `OLMo-2-0425-1B` GSM8K rollout traces.

## Core Components

- **[router/radix.py](router/radix.py)** — `VersionedPrefixRadixTree` keyed by `(policy_version, cumulative_block_hash)` for prefix matching, LRU eviction callbacks, and RL weight-update cache invalidation.
- **[router/tracker.py](router/tracker.py)** — `ActiveSlotTracker` tracking per-worker active prefill blocks, decode blocks, sequences, and policy versions with immediate admission-slot reservation.
- **[router/policy.py](router/policy.py)** — Tunable KV-aware cost router ($\alpha \cdot \text{UncachedPrefillBlocks} + \beta \cdot \text{ActiveLoad}$) plus honest baselines (`rr_rollout`, `rr_group`, `least_loaded`, `pure_prefix`), LPT step ordering, and optional straggler-aware group splitting.
- **[router/server.py](router/server.py)** — Multithreaded stdlib HTTP router (`POST /v1/rollout_group`, `POST /admin/bump_version`, `POST /admin/flush`, `GET /health`) for live vLLM/SGLang workers.
- **[sim/replay_sim.py](sim/replay_sim.py)** & **[sim/run_phase0_sweep.py](sim/run_phase0_sweep.py)** — Exact next-event continuous-batching simulator with finite LRU caches synced to the radix tree (`sync` and `async_1step` modes).
- **[workers/launch_vllm.sh](workers/launch_vllm.sh)** — Multi-GPU vLLM worker launcher (`1` GPU per worker, `--enable-prefix-caching`).

## Quick Start (Zero GPU, Stdlib Only)

```bash
pytest -q                                # 17 unit + live HTTP integration tests
python3 -m sim.run_phase0_sweep          # replay real GRPO traces across 5 policies & 2 regimes
```

See [docs/ARCHITECTURE_REPORT.md](docs/ARCHITECTURE_REPORT.md) for the full design breakdown and [docs/STATUS.md](docs/STATUS.md) for Phase 0 simulation findings.
