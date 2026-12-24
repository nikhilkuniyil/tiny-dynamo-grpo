"""Smoke test for Phase 1 live multi-GPU benchmark harness using local mock streaming workers."""
from benchmarks.run_live_matrix import run_live_workload
from sim.replay_sim import TraceGroup
from tests.test_server import _start_mock_worker


def test_live_benchmark_harness_sync_and_async_with_mock_workers():
    s0, u0, _ = _start_mock_worker("w0")
    s1, u1, _ = _start_mock_worker("w1")
    steps = [
        [TraceGroup(s, p, "shared_b0", 64, 96, (32, 48, 64, 40)) for p in range(4)]
        for s in (1, 2)
    ]
    try:
        res_sync = run_live_workload(
            {"w0": u0, "w1": u1},
            steps,
            policy_name="kv_balanced",
            alpha=1.0,
            order_mode="lpt_est_decode",
            exec_mode="sync",
            max_concurrency=4,
            stream=True,
            reset_worker_cache=False,
        )
        assert res_sync["groups"] == 8
        assert res_sync["ttft_p50_s"] >= 0.0
        assert res_sync["rollout_wall_s"] > 0.0

        res_async = run_live_workload(
            {"w0": u0, "w1": u1},
            steps,
            policy_name="kv_balanced",
            alpha=1.0,
            exec_mode="async_1step",
            max_concurrency=4,
            stream=True,
            reset_worker_cache=False,
        )
        assert res_async["groups"] == 8
        assert res_async["rollout_wall_s"] > 0.0
    finally:
        s0.shutdown()
        s1.shutdown()
