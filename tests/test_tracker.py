"""Unit tests for ActiveSlotTracker."""
import pytest

from router.tracker import ActiveRequest, ActiveSlotTracker


def test_slot_conservation_lifecycle():
    t = ActiveSlotTracker()
    t.register_worker("w0", kv_capacity_blocks=100, policy_version=1)
    req = ActiveRequest(
        req_id="r1",
        worker_id="w0",
        policy_version=1,
        group_id="g1",
        num_seqs=8,
        uncached_prefill_blocks=12,
        cached_prefix_blocks=20,
    )
    t.admit(req)
    s = t.snapshot()["w0"]
    assert s.active_prefill_blocks == 12
    assert s.active_decode_blocks == 0
    assert s.active_seqs == 8
    assert s.active_requests == 1

    t.finish_prefill("r1")
    t.advance_decode("r1", 16)
    s = t.snapshot()["w0"]
    assert s.active_prefill_blocks == 0
    assert s.active_decode_blocks == 16
    assert s.total_active_blocks == 16

    t.complete("r1")
    s = t.snapshot()["w0"]
    assert s.active_prefill_blocks == 0
    assert s.active_decode_blocks == 0
    assert s.active_seqs == 0
    assert s.active_requests == 0


def test_duplicate_and_unknown_guards():
    t = ActiveSlotTracker()
    t.register_worker("w0", kv_capacity_blocks=64)
    req = ActiveRequest("r1", "w0", 0, "g1", 4, 5, 0)
    t.admit(req)
    with pytest.raises(ValueError):
        t.admit(req)
    with pytest.raises(ValueError):
        t.admit(ActiveRequest("r2", "missing", 0, "g1", 4, 5, 0))
    with pytest.raises(ValueError):
        t.advance_decode("r1", -1)
    with pytest.raises(ValueError):
        t.complete("missing")


def test_version_filtered_snapshot():
    t = ActiveSlotTracker()
    t.register_worker("w0", kv_capacity_blocks=64, policy_version=1)
    t.register_worker("w1", kv_capacity_blocks=64, policy_version=2)
    assert set(t.snapshot(policy_version=2).keys()) == {"w1"}
    t.set_worker_version("w0", 2)
    assert set(t.snapshot(policy_version=2).keys()) == {"w0", "w1"}
