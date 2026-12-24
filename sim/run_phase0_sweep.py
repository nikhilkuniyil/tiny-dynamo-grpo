"""Honest Phase 0 simulation sweep on real grpo-study R2_seed0 & R2_seed1 traces.

Zero oracle leakage in fifo/allow_split/lpt_est_decode; apples-to-apples group-level latency;
leaf-first LRU eviction; exact GPU-second time conservation.
"""
from __future__ import annotations

import json
from pathlib import Path

from sim.replay_sim import SimConfig, load_trace_groups, run_simulation

ROOT = Path(__file__).resolve().parent.parent
TRACE = ROOT / "sim" / "traces" / "r2_lr3e-6_seed0_g8.jsonl"
OUT = ROOT / "results" / "sim_phase0" / "sweep_summary.json"


def run_suite() -> dict:
    results: dict[str, list[dict]] = {}

    # 1. H1 (Regime A, W=4, G=8, 20 steps)
    steps_a8 = load_trace_groups(TRACE, max_steps=20, group_size=8, regime="A")
    h1_rows = []
    for pname, alpha in [
        ("rr_rollout", 0.0),
        ("rr_group", 0.0),
        ("least_loaded", 0.0),
        ("pure_prefix", 1.0),
        ("kv_balanced", 0.2),
        ("kv_balanced", 1.0),
        ("kv_balanced", 5.0),
    ]:
        res = run_simulation(steps_a8, SimConfig(num_workers=4, policy_name=pname, alpha=alpha, max_steps=20, group_size=8, regime="A"))
        res.pop("step_metrics")
        h1_rows.append(res)
    results["H1_regimeA_W4_G8"] = h1_rows

    # 2. H2 (Regime B, W=4, G=8, P=2048 across 4 shared buckets, 20 steps)
    steps_b8 = load_trace_groups(TRACE, max_steps=20, group_size=8, regime="B", regime_b_prefix_tokens=2048, regime_b_buckets=4)
    h2_rows = []
    for pname, alpha in [
        ("rr_rollout", 0.0),
        ("rr_group", 0.0),
        ("least_loaded", 0.0),
        ("pure_prefix", 1.0),
        ("kv_balanced", 0.5),
        ("kv_balanced", 1.0),
        ("kv_balanced", 2.0),
    ]:
        res = run_simulation(steps_b8, SimConfig(num_workers=4, policy_name=pname, alpha=alpha, max_steps=20, group_size=8, regime="B"))
        res.pop("step_metrics")
        h2_rows.append(res)
    results["H2_regimeB_W4_G8"] = h2_rows

    # 3. H3 (LPT vs FIFO in sync GRPO, Regime A & B, W=4, G=8; lpt_est_decode uses calibrated r=0.57 predictor)
    h3_rows = []
    for reg, st in [("A", steps_a8), ("B", steps_b8)]:
        for omode in ("fifo", "lpt_prompt_len", "lpt_est_decode", "lpt_oracle"):
            res = run_simulation(st, SimConfig(num_workers=4, policy_name="kv_balanced", alpha=1.0, order_mode=omode, max_steps=20, group_size=8, regime=reg))
            res.pop("step_metrics")
            h3_rows.append(res)
    results["H3_lpt_vs_fifo"] = h3_rows

    # 4. H4 (Group splitting at G=16, W=4, Regime A vs Regime B P=4096; strictly causal EMA prior)
    steps_a16 = load_trace_groups(TRACE, max_steps=20, group_size=16, regime="A")
    steps_b16 = load_trace_groups(TRACE, max_steps=20, group_size=16, regime="B", regime_b_prefix_tokens=4096, regime_b_buckets=4)
    h4_rows = []
    for reg, st, p_tok in [("A", steps_a16, 384), ("B", steps_b16, 4096)]:
        for split in (False, True):
            res = run_simulation(
                st,
                SimConfig(
                    num_workers=4,
                    policy_name="kv_balanced",
                    alpha=1.0,
                    allow_split=split,
                    max_steps=20,
                    group_size=16,
                    regime=reg,
                    regime_b_prefix_tokens=p_tok,
                ),
            )
            res.pop("step_metrics")
            h4_rows.append(res)
    results["H4_group_split_G16"] = h4_rows

    # 5. H5 (sync vs async_1step staggered drain-then-sync, Regime B, W=4, G=8)
    h5_rows = []
    for emode in ("sync", "async_1step"):
        res = run_simulation(steps_b8, SimConfig(num_workers=4, policy_name="kv_balanced", alpha=1.0, exec_mode=emode, max_steps=20, group_size=8, regime="B"))
        res.pop("step_metrics")
        h5_rows.append(res)
    results["H5_sync_vs_async"] = h5_rows

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    return results


def print_table(title: str, rows: list[dict]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Policy':22s} {'Ord':14s} {'Exec':11s} {'Reg':>3s} {'Rollout(s)':>10s} {'p95g(s)':>8s} {'Bubble':>7s} {'Hit%':>6s} {'Tok/s':>8s}")
    for r in rows:
        print(
            f"{r['policy']:22s} {r['order_mode']:14s} {r['exec_mode']:11s} {r['regime']:>3s} "
            f"{r['rollout_wall_s']:10.2f} {r['p95_group_latency_s']:8.2f} "
            f"{r['bubble_fraction']*100:6.1f}% {r['prefix_hit_rate']*100:5.1f}% {r['throughput_tok_s']:8.0f}"
        )


def main() -> None:
    results = run_suite()
    for title, rows in results.items():
        print_table(title, rows)
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
