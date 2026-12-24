# Status
## Current milestone
**Phase 0 COMPLETE (laptop-only, zero GPU spend).** All core router modules (`radix.py`, `tracker.py`, `policy.py`), trace extractor (`extract_traces.py`), discrete-event simulator (`replay_sim.py`), 16 unit tests, and the full Phase 0 sweep (`H1`–`H5`) are implemented and verified. Ready to plan/approve GPU Phase 1 (2x–4x GPU latency profiling + vLLM/SGLang validation).

## Completed and verified
- Extracted real per-group `G=8` rollout traces from `grpo-study/results/raw/R2_lr3e-6_seed{0,1}/completions.jsonl` (`sim/traces/r2_lr3e-6_seed{0,1}_g8.jsonl`: 2,560 groups / 20,480 rollouts each).
- Implemented stdlib-only core router:
  - `router/radix.py` (`VersionedPrefixRadixTree`, cumulative 64-bit blake2b block hashing, `(policy_version, block_hash)` isolation, subtree eviction & pruning).
  - `router/tracker.py` (`ActiveSlotTracker` with exact prefill/decode/seq slot conservation).
  - `router/policy.py` (all 5 policies: `rr_rollout`, `rr_group`, `least_loaded`, `pure_prefix`, `kv_balanced(alpha, beta)`, LPT ordering, optional group splitting, and immediate admission-slot reservation).
  - `sim/replay_sim.py` (exact next-event discrete-event engine, finite per-worker LRU KV cache synced to radix tree, `sync` and `async_1step` execution modes).
- **16/16 unit tests pass** (`0.08s`) covering radix prefix sensitivity, version isolation, slot conservation, policy tie-breaking, simulator determinism, LRU-to-radix eviction sync, and async version rollover.

## Latest commands and run IDs
- `python3 -m sim.extract_traces --run R2_lr3e-6_seed0` & `seed1` -> `sim/traces/r2_lr3e-6_seed{0,1}_g8.jsonl`
- `pytest -q` -> 16 passed in 0.08s
- `python3 -m sim.run_phase0_sweep` -> `results/sim_phase0/sweep_summary.json`

## Results (with artifact paths)
Phase 0 sweep (`results/sim_phase0/sweep_summary.json`, 20 steps, `W=4` workers, analytical latency model):
- **H1 (Regime A, real GSM8K `P~384`, `G=8`):** `rr_rollout` = 285.1s (3.3x slower strawman); `rr_group` = 90.08s (6,800 tok/s, 16.0% bubble); `least_loaded`/`kv_balanced` = 87.46s (7,003 tok/s, -2.9% vs `rr_group`). All 4 workers warm the single shared GSM8K prefix quickly (64.4% hit rate).
- **H2 (Regime B, `P=2048` across 4 prefix buckets, `G=8`):** `rr_group` = 239.55s (51.2% hit); `least_loaded` = 239.13s (50.9% hit); `pure_prefix` = 226.89s (72.2% hit, 24.6% bubble); `kv_balanced(alpha=1.0)` = **226.39s** (6,764 tok/s, -5.5% vs `rr_group`, lower bubble 19.9% vs `pure_prefix`'s 24.6%).
- **H3 (LPT vs FIFO — largest sync win):** `lpt_prompt_len` does *not* help (prompt length is a weak proxy for solve length), whereas **`lpt_est_decode` cuts rollout time by -14.8% in Regime A (87.46s -> 74.52s, bubble 17.5% -> 8.7%) and -11.3% in Regime B (226.39s -> 200.79s, bubble 19.9% -> 13.6%)**; `lpt_oracle` reaches -15.6% / -16.5%. Directly motivates difficulty/length-aware scheduling (bridging `grpo-study`'s `P5` solvability probe).
- **H4 (Group splitting at `G=16`):** Slashes bubble (19.0% -> 4.6% in Regime A) and p95 request latency (3.05s -> 2.41s), *but* worsens total makespan in Regime A (107.3s -> 153.6s) by sacrificing intra-worker decode batching efficiency (`t_decode_base` paid across split workers). Important nuance to validate on real vLLM/SGLang in Phase 1.
- **H5 (Sync vs 1-step-async versioned radix tree, Regime B):** Drops rollout wall time **-35.8% (226.39s -> 145.29s)**, slashes bubble **19.9% -> 3.2%**, and boosts throughput **+55.8% (6,764 -> 10,540 tok/s)**.

## Decisions and rationale
- Caught and fixed an admission-flooding bug in `router/policy.py`: scoring only already-generated `active_decode_blocks` made newly admitted workers look empty until 16 tokens were generated (causing 53% bubble). Reserving `active_prefill_blocks + active_decode_blocks + active_seqs` immediately on admission eliminated the flood.

## Blockers / resource constraints
- Phase 0 uses an analytical latency model. Phase 1 requires user approval to rent a 2x or 4x GPU node to profile real vLLM/SGLang prefill/decode curves and validate the 5 policies on real hardware.

## Next 1–3 tasks
1. Review Phase 0 findings and decide whether to initialize git for `grpo-router/` and add `router/server.py` (async HTTP router for vLLM/SGLang workers).
2. When ready for GPU Phase 1, rent a 2x or 4x cheap GPU node to profile `OLMo-2-0425-1B` prefill/decode latency curves and calibrate `LatencyModel`.
3. Run real multi-GPU benchmark comparing `rr_group`, `least_loaded`, `pure_prefix`, `kv_balanced`, LPT scheduling, and 1-step-async versioned routing.


## Adversarial Audit Fixes & Honest Re-Sweep (2026-12-24)
Fixed all 10 Critical + Moderate findings from the adversarial code audit:
1. `router/server.py`: added SSE streaming (`stream=True`) for live `finish_prefill` (real TTFT) and `advance_decode` updates, direct `token_ids` forwarding to vLLM `/v1/completions`, bounded leaf-first per-worker LRU, atomic `bump_version` + optional `/reset_prefix_cache` hook, structured HTTP 400/502/503 JSON errors, OpenAI param pass-through, and `engine.close()`.
2. `router/radix.py` & `router/tracker.py` & `router/policy.py`: iterative post-order `_remove_worker_subtree` (safe past 20k tokens), `eligible_workers` filtering in `route()`, and `policy_version` / non-negative guards in `admit()`.
3. `workers/launch_vllm.sh`: pinned `--block-size 16`, `--gpu-memory-utilization`, `--max-model-len`, `VLLM_SERVER_DEV_MODE=1`, parent `CUDA_VISIBLE_DEVICES` support, PID logging, and `/health` wait loop.
4. `sim/replay_sim.py`: leaf-first LRU + descendant sync, prefill cache re-check at job start, shared prompt KV in `decode_step_time_s`, zero oracle leak (causal rolling EMA for `fifo`/`allow_split`, calibrated `r=0.57` noisy predictor for `lpt_est_decode`), true group-level `p50/p95/p99` latency, staggered 1-by-1 drain-then-sync in `async_1step`, and strict GPU-second time conservation (`prefill + decode + idle + sync == W * wall`).
5. **20/20 unit + live HTTP/SSE tests pass (`2.65s`).** Honest Phase 0 sweep updated in `results/sim_phase0/sweep_summary.json` and `README.md`.
