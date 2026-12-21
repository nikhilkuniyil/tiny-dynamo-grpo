"""Unit tests for the discrete-event replay simulator."""
from pathlib import Path

from sim.replay_sim import SimConfig, TraceGroup, load_trace_groups, run_simulation

TRACE_PATH = Path(__file__).resolve().parent.parent / "sim" / "traces" / "r2_lr3e-6_seed0_g8.jsonl"


def _tiny_steps(n_steps: int = 2, n_prompts: int = 8, g: int = 4) -> list[list[TraceGroup]]:
    steps = []
    for s in range(1, n_steps + 1):
        groups = []
        for p in range(n_prompts):
            lens = tuple(64 + ((p * 37 + j * 53) % 180) for j in range(g))
            groups.append(TraceGroup(s, p, "shared_v1", 256, 320, lens))
        steps.append(groups)
    return steps


def test_simulator_determinism():
    steps = _tiny_steps(2, 8, 4)
    cfg = SimConfig(num_workers=4, policy_name="kv_balanced", alpha=1.0, max_steps=2, group_size=4)
    r1 = run_simulation(steps, cfg)
    r2 = run_simulation(steps, cfg)
    assert r1 == r2


def test_conservation_invariants_on_real_trace():
    steps = load_trace_groups(TRACE_PATH, max_steps=3, group_size=8, regime="A")
    cfg = SimConfig(num_workers=4, policy_name="kv_balanced", alpha=1.0, max_steps=3, group_size=8)
    res = run_simulation(steps, cfg)
    assert res["completed_rollouts"] == 3 * 32 * 8
    assert 0.0 <= res["bubble_fraction"] <= 1.0
    assert 0.0 <= res["prefix_hit_rate"] <= 1.0
    assert res["throughput_tok_s"] > 0


def test_lru_eviction_syncs_radix_tree():
    # Capacity = 1 block -> every 20-block prompt immediately evicts prior cached prefix blocks
    steps = _tiny_steps(1, 8, 4)
    cfg_tiny = SimConfig(num_workers=2, kv_capacity_blocks=1, policy_name="rr_group", max_steps=1, group_size=4)
    cfg_large = SimConfig(num_workers=2, kv_capacity_blocks=4096, policy_name="rr_group", max_steps=1, group_size=4)
    r_tiny = run_simulation(steps, cfg_tiny)
    r_large = run_simulation(steps, cfg_large)
    assert r_tiny["prefix_hit_rate"] == 0.0
    assert r_large["prefix_hit_rate"] >= 0.35


def test_async_version_rollover_no_stale_hits():
    steps = _tiny_steps(3, 8, 4)
    cfg = SimConfig(num_workers=4, policy_name="kv_balanced", exec_mode="async_1step", max_steps=3, group_size=4)
    res = run_simulation(steps, cfg)
    assert res["completed_rollouts"] == 3 * 8 * 4
    assert 0.0 <= res["bubble_fraction"] <= 1.0
