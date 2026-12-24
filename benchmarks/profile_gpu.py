"""Experiment 1: Profile live vLLM prefill (cold vs warm) and decode latency on target GPU.

Measures real OLMo-2-0425-1B latency curves on a single vLLM worker and fits LatencyModel
parameters to calibrate sim/replay_sim.py against real hardware.

Usage:
  python3 -m benchmarks.profile_gpu --worker http://127.0.0.1:8001 --out results/phase1/gpu_profile.json
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def _reset_cache(worker_url: str) -> bool:
    url = worker_url.rstrip("/") + "/reset_prefix_cache"
    try:
        req = urllib.request.Request(url, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=15.0):
            return True
    except Exception:
        return False


def _stream_completion(worker_url: str, model: str, token_ids: list[int], max_tokens: int) -> dict[str, float]:
    url = worker_url.rstrip("/") + "/v1/completions"
    body = {
        "model": model,
        "prompt": token_ids,
        "n": 1,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            if ttft is None:
                ttft = time.perf_counter() - t0
            n_chunks += 1
    total = time.perf_counter() - t0
    ttft = ttft if ttft is not None else total
    itl = (total - ttft) / max(1, n_chunks - 1) if n_chunks > 1 else 0.0
    return {"ttft_s": ttft, "total_s": total, "itl_s": itl, "tokens": float(n_chunks)}


def _ols_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Fit y = a + b * x via ordinary least squares (stdlib only)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs) or 1e-12
    b = num / den
    a = my - b * mx
    return a, b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/phase1/gpu_profile.json")
    a = ap.parse_args()

    # Warmup
    _stream_completion(a.worker, a.model, [100 + (i % 500) for i in range(64)], max_tokens=8)

    prefill_lengths = [384, 1024, 2048, 4096]
    cold_rows, warm_rows = [], []
    for p_len in prefill_lengths:
        toks = [1000 + (i % 2000) for i in range(p_len)]
        c_ttfts, w_ttfts = [], []
        for r in range(a.repeats):
            _reset_cache(a.worker)
            # Use unique tail per cold repeat in case /reset_prefix_cache is disabled
            cold_toks = toks[:-16] + [9000 + r * 32 + j for j in range(16)]
            res_c = _stream_completion(a.worker, a.model, cold_toks, max_tokens=2)
            c_ttfts.append(res_c["ttft_s"])
            # Immediately re-run exact same prefix to measure warm prefix-cache hit TTFT
            res_w = _stream_completion(a.worker, a.model, cold_toks, max_tokens=2)
            w_ttfts.append(res_w["ttft_s"])
        cold_med = sorted(c_ttfts)[len(c_ttfts) // 2]
        warm_med = sorted(w_ttfts)[len(w_ttfts) // 2]
        cold_rows.append({"prompt_tokens": p_len, "cold_ttft_s": round(cold_med, 5), "samples": [round(x, 5) for x in c_ttfts]})
        warm_rows.append({"prompt_tokens": p_len, "warm_ttft_s": round(warm_med, 5), "samples": [round(x, 5) for x in w_ttfts]})
        print(f"Prefill P={p_len:4d}: cold TTFT={cold_med*1000:6.1f} ms | warm TTFT={warm_med*1000:6.1f} ms ({cold_med/max(1e-6,warm_med):.1f}x speedup)", flush=True)

    # Decode ITL vs concurrent batch size
    decode_batches = [1, 4, 8, 16, 32]
    decode_rows = []
    for bsz in decode_batches:
        with ThreadPoolExecutor(max_workers=bsz) as pool:
            futs = [
                pool.submit(_stream_completion, a.worker, a.model, [2000 + i * 100 + (j % 50) for j in range(256)], 128)
                for i in range(bsz)
            ]
            res_list = [f.result() for f in futs]
        med_itl = sorted(r["itl_s"] for r in res_list)[len(res_list) // 2]
        decode_rows.append({"batch_size": bsz, "median_itl_s": round(med_itl, 6)})
        print(f"Decode B={bsz:2d}: median ITL={med_itl*1000:5.2f} ms/tok ({bsz/max(1e-6, med_itl):7.0f} agg tok/s)", flush=True)

    # Fit analytical LatencyModel parameters
    pf_a, pf_b = _ols_line([float(r["prompt_tokens"]) for r in cold_rows], [r["cold_ttft_s"] for r in cold_rows])
    wm_a, wm_b = _ols_line([float(r["prompt_tokens"]) for r in warm_rows], [r["warm_ttft_s"] for r in warm_rows])
    dec_a, dec_b = _ols_line([float(r["batch_size"]) for r in decode_rows], [r["median_itl_s"] for r in decode_rows])

    fitted = {
        "t_prefill_overhead_s": round(max(0.001, pf_a), 6),
        "prefill_tok_per_s": round(1.0 / max(1e-9, pf_b), 1),
        "cache_read_tok_per_s": round(1.0 / max(1e-9, wm_b), 1) if wm_b > 1e-8 else 1_000_000.0,
        "t_decode_base_s": round(max(0.0005, dec_a), 6),
        "c_seq_s": round(max(0.0, dec_b), 6),
    }
    print("\nFitted LatencyModel:", json.dumps(fitted, indent=2))

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"cold_prefill": cold_rows, "warm_prefill": warm_rows, "decode": decode_rows, "fitted": fitted}, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
