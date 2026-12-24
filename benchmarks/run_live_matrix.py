"""Live Multi-GPU Benchmark Runner for tiny-dynamo-grpo Phase 1 (Experiments 2, 3, 4, 5).

Drives GRPORouterEngine directly against W live vLLM workers using real completion-length
traces from grpo-dissected (with ignore_eos=True and controlled max_tokens=max_len_of_group
or per-rollout lengths so every policy generates the exact same token workload with zero
sampling-length confound).

Supports:
  - exp2_regimeA : 5 policies on short-prefix GSM8K (P~384, G=8)
  - exp2_regimeB : 5 policies on long-shared-prefix Regime B (P=2048, 4 buckets, G=8) + headroom sweep
  - exp3_lpt     : FIFO vs lpt_prompt_len vs lpt_est_decode (r=0.57) vs lpt_oracle
  - exp4_split   : G=16 intact vs straggler-aware group splitting
  - exp5_async   : sync barrier + version bump vs 1-step-async rolling worker version bump
"""
from __future__ import annotations

import argparse
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from router.policy import RoutingRequest, make_policy, order_group_requests
from router.radix import compute_block_hashes
from router.server import GRPORouterEngine
from sim.replay_sim import TraceGroup, load_trace_groups

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACE = ROOT / "sim" / "traces" / "r2_lr3e-6_seed0_g8.jsonl"


def _make_token_ids(g: TraceGroup) -> list[int]:
    """Deterministic valid token IDs preserving exact shared_prefix_id/len + prompt tail."""
    sp_seed = sum((i + 1) * ord(c) for i, c in enumerate(g.shared_prefix_id)) % 500
    n_sp = g.shared_prefix_len
    n_tail = max(0, g.prompt_len - n_sp)
    # Use safe mid-vocab token IDs (1000..40000) valid in OLMo-2 tokenizer (vocab ~100k)
    sp = [1000 + ((sp_seed * 73 + i) % 15000) for i in range(n_sp)]
    tail = [20000 + ((g.prompt_index * 31 + i) % 15000) for i in range(n_tail)]
    return sp + tail


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return float(s[min(len(s) - 1, int(math.floor(p * (len(s) - 1))))])


def run_live_workload(
    worker_urls: dict[str, str],
    steps: list[list[TraceGroup]],
    policy_name: str,
    alpha: float = 1.0,
    allow_split: bool = False,
    order_mode: str = "fifo",
    exec_mode: str = "sync",
    max_concurrency: int = 8,
    stream: bool = True,
    model: str = "allenai/OLMo-2-0425-1B",
    reset_worker_cache: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute a controlled live multi-GPU rollout workload and collect latency/throughput metrics."""
    engine = GRPORouterEngine(
        worker_urls=worker_urls,
        policy=make_policy(policy_name, alpha=alpha, allow_split=allow_split),
        stream_workers=stream,
    )
    rng_pred = random.Random(seed + 1337)
    group_latencies: list[float] = []
    ttfts: list[float] = []
    step_walls: list[float] = []
    total_tokens = 0
    worker_counts: dict[str, int] = {w: 0 for w in worker_urls}

    def _order_step(step_groups: list[TraceGroup]) -> list[tuple[TraceGroup, float]]:
        max_lens = [float(max(g.completion_lens)) for g in step_groups]
        mu = sum(max_lens) / max(1, len(max_lens))
        sd = math.sqrt(sum((x - mu) ** 2 for x in max_lens) / max(1, len(max_lens))) or 1.0
        r_corr = 0.57
        ns = math.sqrt(1.0 - r_corr * r_corr)
        reqs = []
        gmap: dict[str, tuple[TraceGroup, float]] = {}
        for idx, g in enumerate(step_groups):
            if order_mode == "lpt_oracle":
                est = float(max(g.completion_lens))
            elif order_mode == "lpt_est_decode":
                z = (float(max(g.completion_lens)) - mu) / sd
                est = max(16.0, mu + sd * (r_corr * z + ns * rng_pred.gauss(0.0, 1.0)))
            else:
                est = 128.0
            gid = f"s{g.step}_p{g.prompt_index}_{idx}"
            reqs.append(RoutingRequest(gid, gid, 1, (), g.prompt_len, len(g.completion_lens), est))
            gmap[gid] = (g, est)
        ordered = order_group_requests(reqs, order_mode)  # type: ignore[arg-type]
        return [gmap[r.group_id] for r in ordered]

    def _dispatch_group(g: TraceGroup, est_dec: float, arrival_t: float) -> tuple[float, float | None, int, list[str]]:
        toks = _make_token_ids(g)
        # Controlled length: max_tokens = median/mean or max of group with ignore_eos=True
        # Using max(completion_lens) ensures every policy runs the exact same straggler work per group
        target_len = max(1, max(g.completion_lens))
        payload = {
            "model": model,
            "token_ids": toks,
            "n": len(g.completion_lens),
            "max_tokens": target_len,
            "temperature": 1.0,
            "stream": stream,
            "est_decode_tokens": est_dec,
            "ignore_eos": True,
        }
        res = engine.route_group(payload)
        lat = time.perf_counter() - arrival_t
        return lat, res.get("ttft_s"), target_len * len(g.completion_lens), res["workers_used"]

    t_all0 = time.perf_counter()
    try:
        if exec_mode == "sync":
            for step_idx, step_groups in enumerate(steps, start=1):
                if step_idx > 1:
                    engine.bump_version(reset_worker_cache=reset_worker_cache)
                ordered = _order_step(step_groups)
                t_s0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
                    futs = [pool.submit(_dispatch_group, g, est, t_s0) for g, est in ordered]
                    for f in futs:
                        lat, ttft, ntoks, wused = f.result()
                        group_latencies.append(lat)
                        if ttft is not None:
                            ttfts.append(ttft)
                        total_tokens += ntoks
                        for w in wused:
                            worker_counts[w] = worker_counts.get(w, 0) + 1
                step_walls.append(time.perf_counter() - t_s0)
        else:
            # async_1step: continuous pipeline across all steps with rolling per-worker version bumps
            all_items: list[tuple[TraceGroup, float]] = []
            for step_groups in steps:
                all_items.extend(_order_step(step_groups))
            groups_per_step = len(steps[0]) if steps else 32
            wids = sorted(worker_urls.keys())
            t_s0 = time.perf_counter()
            lock = threading.Lock()
            completed = 0
            cur_ver = 1

            def _async_task(g: TraceGroup, est: float):
                nonlocal completed, cur_ver
                arr = time.perf_counter()
                out = _dispatch_group(g, est, arr)
                with lock:
                    completed += 1
                    target_v = 1 + completed // max(1, groups_per_step)
                    if target_v > cur_ver and target_v <= len(steps):
                        cur_ver = target_v
                        # Rolling per-worker version bump (non-blocking across workers)
                        for wid in wids:
                            engine.bump_version(worker_ids=[wid], new_version=cur_ver, reset_worker_cache=reset_worker_cache)
                return out

            with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
                futs = [pool.submit(_async_task, g, est) for g, est in all_items]
                for f in futs:
                    lat, ttft, ntoks, wused = f.result()
                    group_latencies.append(lat)
                    if ttft is not None:
                        ttfts.append(ttft)
                    total_tokens += ntoks
                    for w in wused:
                        worker_counts[w] = worker_counts.get(w, 0) + 1
            step_walls.append(time.perf_counter() - t_s0)

        wall_s = time.perf_counter() - t_all0
        h = engine.health()
        return {
            "policy": engine.policy.name,
            "order_mode": order_mode,
            "exec_mode": exec_mode,
            "max_concurrency": max_concurrency,
            "num_workers": len(worker_urls),
            "steps": len(steps),
            "groups": sum(len(s) for s in steps),
            "rollout_wall_s": round(wall_s, 3),
            "mean_step_s": round(wall_s / max(1, len(steps)), 3),
            "p50_group_latency_s": round(_pct(group_latencies, 0.50), 3),
            "p95_group_latency_s": round(_pct(group_latencies, 0.95), 3),
            "ttft_p50_s": round(_pct(ttfts, 0.50), 4),
            "ttft_p95_s": round(_pct(ttfts, 0.95), 4),
            "prefix_hit_rate": h["prefix_hit_rate"],
            "throughput_tok_s": round(total_tokens / max(1e-9, wall_s), 1),
            "worker_counts": worker_counts,
        }
    finally:
        engine.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", required=True, help="Comma-separated vLLM URLs")
    ap.add_argument("--exp", required=True, choices=["exp2_regimeA", "exp2_regimeB", "exp3_lpt", "exp4_split", "exp5_async"])
    ap.add_argument("--steps", type=int, default=4, help="Number of GRPO steps to replay per condition")
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--max-concurrency", type=int, default=16)
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--trace", default=str(DEFAULT_TRACE))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    urls = {f"w{i}": u.strip() for i, u in enumerate(a.workers.split(",")) if u.strip()}
    trace = Path(a.trace)
    rows: list[dict[str, Any]] = []

    def _trim(st: list[list[TraceGroup]]) -> list[list[TraceGroup]]:
        return [s[: a.prompts_per_step] for s in st]

    if a.exp == "exp2_regimeA":
        st = _trim(load_trace_groups(trace, max_steps=a.steps, group_size=8, regime="A"))
        for pname, alpha in [("rr_rollout", 0.0), ("rr_group", 0.0), ("least_loaded", 0.0), ("pure_prefix", 1.0), ("kv_balanced", 1.0)]:
            rows.append(run_live_workload(urls, st, pname, alpha=alpha, max_concurrency=a.max_concurrency, model=a.model))
    elif a.exp == "exp2_regimeB":
        st = _trim(load_trace_groups(trace, max_steps=a.steps, group_size=8, regime="B", regime_b_prefix_tokens=2048, regime_b_buckets=4))
        for pname, alpha in [("rr_group", 0.0), ("least_loaded", 0.0), ("pure_prefix", 1.0), ("kv_balanced", 0.5), ("kv_balanced", 1.0), ("kv_balanced", 2.0)]:
            rows.append(run_live_workload(urls, st, pname, alpha=alpha, max_concurrency=a.max_concurrency, model=a.model))
    elif a.exp == "exp3_lpt":
        st = _trim(load_trace_groups(trace, max_steps=a.steps, group_size=8, regime="B", regime_b_prefix_tokens=2048, regime_b_buckets=4))
        for omode in ("fifo", "lpt_prompt_len", "lpt_est_decode", "lpt_oracle"):
            rows.append(run_live_workload(urls, st, "kv_balanced", alpha=1.0, order_mode=omode, max_concurrency=a.max_concurrency, model=a.model))
    elif a.exp == "exp4_split":
        st = _trim(load_trace_groups(trace, max_steps=a.steps, group_size=16, regime="A"))
        for sp in (False, True):
            rows.append(run_live_workload(urls, st, "kv_balanced", alpha=1.0, allow_split=sp, max_concurrency=a.max_concurrency, model=a.model))
    elif a.exp == "exp5_async":
        st = _trim(load_trace_groups(trace, max_steps=a.steps, group_size=8, regime="B", regime_b_prefix_tokens=2048, regime_b_buckets=4))
        for emode in ("sync", "async_1step"):
            rows.append(run_live_workload(urls, st, "kv_balanced", alpha=1.0, exec_mode=emode, max_concurrency=a.max_concurrency, model=a.model))

    print(f"\n=== Live Multi-GPU Results: {a.exp} ===")
    print(f"{'Policy':20s} {'Ord':14s} {'Exec':11s} {'Wall(s)':>8s} {'p95g(s)':>8s} {'TTFT95':>7s} {'Hit%':>6s} {'Tok/s':>8s}")
    for r in rows:
        print(
            f"{r['policy']:20s} {r['order_mode']:14s} {r['exec_mode']:11s} "
            f"{r['rollout_wall_s']:8.2f} {r['p95_group_latency_s']:8.2f} "
            f"{r['ttft_p95_s']*1000:6.0f}ms {r['prefix_hit_rate']*100:5.1f}% {r['throughput_tok_s']:8.0f}"
        )

    out_path = Path(a.out) if a.out else (ROOT / "results" / "phase1" / f"{a.exp}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"exp": a.exp, "workers": urls, "rows": rows}, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
