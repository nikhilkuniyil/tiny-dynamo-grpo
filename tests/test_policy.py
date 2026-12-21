"""Unit tests for all 5 routing policies, LPT ordering, and group splitting."""
from router.policy import (
    KVBalancedPolicy,
    RoutingRequest,
    make_policy,
    order_group_requests,
)
from router.radix import VersionedPrefixRadixTree, compute_block_hashes
from router.tracker import ActiveRequest, ActiveSlotTracker


def _setup_cluster(n_workers: int = 4):
    radix = VersionedPrefixRadixTree()
    tracker = ActiveSlotTracker()
    for i in range(n_workers):
        tracker.register_worker(f"w{i}", kv_capacity_blocks=1024, policy_version=1)
    return radix, tracker


def _req(req_id="r0", num_rollouts=8, n_tokens=64, est_decode=128.0):
    hashes = compute_block_hashes(list(range(n_tokens)), block_size=16)
    return RoutingRequest(req_id, f"g_{req_id}", 1, hashes, n_tokens, num_rollouts, est_decode)


def test_rr_rollout_vs_rr_group_distribution():
    radix, tracker = _setup_cluster(4)
    rr_r = make_policy("rr_rollout")
    decs = rr_r.route(_req(num_rollouts=8), radix, tracker)
    assert len(decs) == 8
    assert sum(d.sub_group_size for d in decs) == 8
    assert [d.worker_id for d in decs] == ["w0", "w1", "w2", "w3", "w0", "w1", "w2", "w3"]

    rr_g = make_policy("rr_group")
    d0 = rr_g.route(_req("r0", 8), radix, tracker)
    d1 = rr_g.route(_req("r1", 8), radix, tracker)
    assert len(d0) == 1 and d0[0].worker_id == "w0" and d0[0].sub_group_size == 8
    assert len(d1) == 1 and d1[0].worker_id == "w1" and d1[0].sub_group_size == 8


def test_policy_deterministic_tie_breaking():
    radix, tracker = _setup_cluster(3)
    pol = make_policy("kv_balanced", alpha=1.0)
    # All workers identical -> must pick w0 deterministically
    assert pol.route(_req(), radix, tracker)[0].worker_id == "w0"
    # Give w0 active prefill, w1 and w2 equal decode=0 -> picks w1 (lowest prefill, then worker_id)
    tracker.admit(ActiveRequest("p0", "w0", 1, "gp", 1, uncached_prefill_blocks=5, cached_prefix_blocks=0))
    assert pol.route(_req(), radix, tracker)[0].worker_id == "w1"


def test_kv_balanced_extremes_match_baselines():
    radix, tracker = _setup_cluster(2)
    req = _req(n_tokens=128)  # 8 blocks
    # w0 has full prefix cached, but heavy decode load; w1 has 0 prefix cached, 0 decode load
    radix.insert("w0", 1, req.block_hashes)
    tracker.admit(ActiveRequest("d0", "w0", 1, "gd", 8, 0, 8, decode_blocks=100))

    assert make_policy("least_loaded").route(req, radix, tracker)[0].worker_id == "w1"
    assert KVBalancedPolicy(alpha=0.0, beta=1.0).route(req, radix, tracker)[0].worker_id == "w1"

    assert make_policy("pure_prefix").route(req, radix, tracker)[0].worker_id == "w0"
    assert KVBalancedPolicy(alpha=1e6, beta=1.0).route(req, radix, tracker)[0].worker_id == "w0"


def test_lpt_ordering_stability():
    reqs = [
        _req("a", n_tokens=64, est_decode=100.0),
        _req("b", n_tokens=128, est_decode=200.0),
        _req("c", n_tokens=128, est_decode=200.0),
        _req("d", n_tokens=96, est_decode=50.0),
    ]
    assert [r.req_id for r in order_group_requests(reqs, "fifo")] == ["a", "b", "c", "d"]
    assert [r.req_id for r in order_group_requests(reqs, "lpt_prompt_len")] == ["b", "c", "d", "a"]
    assert [r.req_id for r in order_group_requests(reqs, "lpt_est_decode")] == ["b", "c", "a", "d"]


def test_group_splitting_conservation_and_breakeven():
    radix, tracker = _setup_cluster(4)
    # Short prefix (4 blocks), heavy decode (est 512 tokens = 32 blocks/seq) -> splitting wins
    short_req = _req("short", num_rollouts=16, n_tokens=64, est_decode=512.0)
    pol_split = make_policy("kv_balanced", alpha=1.0, allow_split=True)
    decs_short = pol_split.route(short_req, radix, tracker)
    assert len(decs_short) > 1
    assert sum(d.sub_group_size for d in decs_short) == 16
    assert len({d.worker_id for d in decs_short}) == len(decs_short)

    # Huge prefix (256 blocks = 4096 tokens), tiny decode (est 32 tokens = 2 blocks/seq) -> do NOT split
    long_req = _req("long", num_rollouts=16, n_tokens=4096, est_decode=32.0)
    decs_long = pol_split.route(long_req, radix, tracker)
    assert len(decs_long) == 1 and decs_long[0].sub_group_size == 16
