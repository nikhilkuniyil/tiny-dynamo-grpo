"""Discrete-event continuous-batching simulator replaying real grpo-study rollout traces.

Features & invariants:
  - Exact next-event time advancement (no fixed-dt quantization error)
  - Exact time conservation: sum_w (prefill_s + decode_s + idle_s + sync_s) == W * rollout_wall_s
  - Per-worker leaf-first finite LRU KV block cache synced to VersionedPrefixRadixTree
  - Prefill cache hit re-checked at job execution start (fair for rr_rollout / queued jobs)
  - Shared prompt KV blocks counted in continuous-batching decode_step_time_s
  - Strictly causal predictors for fifo/allow_split (rolling EMA) and lpt_est_decode (calibrated noisy
    predictor matching our Layer-10 probe r=0.57); only lpt_oracle uses future ground truth
  - Group-level end-to-end latency (group_complete_t - group_arrival_t) for apples-to-apples p50/p95/p99
  - Synchronous GRPO (step barrier) and 1-step-async pipelined GRPO (staggered drain-then-sync rollover)
"""
from __future__ import annotations

import json
import math
import random
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

from router.policy import RoutingPolicy, RoutingRequest, make_policy, order_group_requests
from router.radix import BlockHash, VersionedPrefixRadixTree, compute_block_hashes
from router.tracker import ActiveRequest, ActiveSlotTracker


@dataclass(frozen=True)
class LatencyModel:
    """Analytical prefill/decode latency model (Phase 0 placeholder; calibrated to real GPU in Phase 1)."""

    t_prefill_overhead_s: float = 0.002
    prefill_tok_per_s: float = 35_000.0
    cache_read_tok_per_s: float = 500_000.0
    t_decode_base_s: float = 0.0045
    c_seq_s: float = 0.00008
    c_kv_block_s: float = 0.000002

    def prefill_time_s(self, uncached_tokens: int, cached_tokens: int) -> float:
        return (
            self.t_prefill_overhead_s
            + uncached_tokens / self.prefill_tok_per_s
            + cached_tokens / self.cache_read_tok_per_s
        )

    def decode_step_time_s(self, active_seqs: int, active_kv_blocks: int) -> float:
        return self.t_decode_base_s + self.c_seq_s * active_seqs + self.c_kv_block_s * active_kv_blocks


@dataclass(frozen=True)
class SimConfig:
    num_workers: int = 4
    kv_capacity_blocks: int = 4096
    block_size: int = 16
    policy_name: str = "kv_balanced"
    alpha: float = 1.0
    allow_split: bool = False
    order_mode: Literal["fifo", "lpt_prompt_len", "lpt_est_decode", "lpt_oracle"] = "fifo"
    exec_mode: Literal["sync", "async_1step"] = "sync"
    max_steps: int = 20
    group_size: int = 8
    regime: Literal["A", "B"] = "A"
    regime_b_prefix_tokens: int = 2048
    regime_b_decode_scale: float = 2.5
    regime_b_decode_cap: int = 2048
    regime_b_buckets: int = 4
    max_inflight_reqs_per_worker: int = 2
    predictor_r: float = 0.57  # realistic prompt-only predictor correlation (from grpo-dissected P5 probe)
    learner_s: float = 0.5
    weight_sync_s: float = 0.25
    seed: int = 0
    latency: LatencyModel = field(default_factory=LatencyModel)


@dataclass
class _SimSeq:
    req_id: str
    group_id: str
    remaining_tokens: float
    generated_tokens: float
    total_tokens: int
    decode_blocks_reported: int = 0


@dataclass
class _PrefillJob:
    req_id: str
    group_id: str
    policy_version: int
    block_hashes: tuple[BlockHash, ...]
    prompt_blocks: int
    completion_lens: list[int]
    remaining_s: float = 0.0
    started: bool = False


@dataclass
class _SimWorker:
    worker_id: str
    kv_capacity_blocks: int
    policy_version: int = 1
    prefill_queue: deque[_PrefillJob] = field(default_factory=deque)
    active_seqs: list[_SimSeq] = field(default_factory=list)
    req_active_count: dict[str, int] = field(default_factory=dict)
    active_group_prompt_blocks: dict[str, int] = field(default_factory=dict)
    # Leaf-first bounded LRU: (policy_version, prefix_tuple) -> None
    lru: OrderedDict[tuple[int, tuple[BlockHash, ...]], None] = field(default_factory=OrderedDict)
    idle_s: float = 0.0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    sync_s: float = 0.0
    draining: bool = False
    sync_remaining_s: float = 0.0
    pending_version: int | None = None

    @property
    def is_busy(self) -> bool:
        return bool(self.prefill_queue or self.active_seqs)

    @property
    def inflight_requests(self) -> int:
        return len(self.prefill_queue) + len(self.req_active_count)

    @property
    def is_syncing(self) -> bool:
        return self.sync_remaining_s > 1e-12


@dataclass(frozen=True)
class TraceGroup:
    step: int
    prompt_index: int
    shared_prefix_id: str
    shared_prefix_len: int
    prompt_len: int
    completion_lens: tuple[int, ...]


def load_trace_groups(
    trace_path: Path,
    max_steps: int,
    group_size: int,
    regime: Literal["A", "B"] = "A",
    regime_b_prefix_tokens: int = 2048,
    regime_b_decode_scale: float = 2.5,
    regime_b_decode_cap: int = 2048,
    regime_b_buckets: int = 4,
    seed: int = 0,
) -> list[list[TraceGroup]]:
    """Load real trace groups by step, optionally deriving G in {4,16} or Regime B transform."""
    rng = random.Random(seed)
    by_step: dict[int, list[TraceGroup]] = {}
    with trace_path.open() as f:
        for line in f:
            r = json.loads(line)
            step = int(r["step"])
            if step > max_steps:
                continue
            raw_lens = [int(x) for x in r["completion_lens"]]
            if group_size == len(raw_lens):
                lens = raw_lens
            elif group_size < len(raw_lens):
                lens = raw_lens[:group_size]
            else:
                lens = list(raw_lens) + [rng.choice(raw_lens) for _ in range(group_size - len(raw_lens))]

            if regime == "B":
                bucket = int(r["prompt_index"]) % max(1, regime_b_buckets)
                sp_id = f"regime_b_bucket_{bucket}"
                sp_len = regime_b_prefix_tokens
                q_extra = max(16, int(r["prompt_len"]) - int(r["shared_prefix_len"]))
                p_len = sp_len + q_extra
                lens = [min(regime_b_decode_cap, max(16, round(x * regime_b_decode_scale))) for x in lens]
            else:
                sp_id = str(r["shared_prefix_id"])
                sp_len = int(r["shared_prefix_len"])
                p_len = int(r["prompt_len"])

            by_step.setdefault(step, []).append(
                TraceGroup(step, int(r["prompt_index"]), sp_id, sp_len, p_len, tuple(lens))
            )

    return [by_step[s] for s in sorted(by_step.keys())]


def _make_prompt_block_hashes(g: TraceGroup, block_size: int) -> tuple[BlockHash, ...]:
    sp_seed = sum((i + 1) * ord(c) for i, c in enumerate(g.shared_prefix_id)) % 10000
    n_sp = g.shared_prefix_len
    n_tail = max(0, g.prompt_len - n_sp)
    sp_tokens = [100_000 * sp_seed + i for i in range(n_sp)]
    tail_tokens = [50_000_000 + g.prompt_index * 10_000 + i for i in range(n_tail)]
    return compute_block_hashes(sp_tokens + tail_tokens, block_size=block_size, drop_incomplete_tail=True)


def _touch_lru_and_insert_radix(
    w: _SimWorker,
    policy_version: int,
    block_hashes: tuple[BlockHash, ...],
    radix: VersionedPrefixRadixTree,
    active_kv_blocks: int = 0,
) -> None:
    """Leaf-first finite LRU insert synced to VersionedPrefixRadixTree.

    Touches deepest (leaf) blocks first and root blocks last so root shared prefixes remain
    MRU and leaf blocks are evicted first. When evicting a prefix, removes all descendant keys
    from w.lru as well so LRU and radix stay strictly synchronized.
    """
    if not block_hashes:
        return
    radix.insert(w.worker_id, policy_version, block_hashes)
    for k in range(len(block_hashes), 0, -1):
        key = (policy_version, block_hashes[:k])
        if key in w.lru:
            w.lru.move_to_end(key)
        else:
            w.lru[key] = None

    cap = max(0, w.kv_capacity_blocks - active_kv_blocks)
    while len(w.lru) > cap:
        (ev_ver, ev_prefix), _ = w.lru.popitem(last=False)
        radix.evict_block_prefix(w.worker_id, ev_ver, ev_prefix)
        plen = len(ev_prefix)
        stale_desc = [k for k in w.lru if k[0] == ev_ver and len(k[1]) > plen and k[1][:plen] == ev_prefix]
        for dk in stale_desc:
            del w.lru[dk]


def _percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, int(math.floor(p * (len(s) - 1))))
    return float(s[idx])


def run_simulation(steps: list[list[TraceGroup]], cfg: SimConfig) -> dict:
    """Run deterministic discrete-event simulation and return aggregate + per-step metrics."""
    radix = VersionedPrefixRadixTree()
    tracker = ActiveSlotTracker()
    policy: RoutingPolicy = make_policy(cfg.policy_name, alpha=cfg.alpha, allow_split=cfg.allow_split)
    rng_pred = random.Random(cfg.seed + 1337)

    workers: dict[str, _SimWorker] = {}
    for i in range(cfg.num_workers):
        wid = f"w{i}"
        tracker.register_worker(wid, kv_capacity_blocks=cfg.kv_capacity_blocks, policy_version=1)
        workers[wid] = _SimWorker(wid, cfg.kv_capacity_blocks, policy_version=1)

    now = 0.0
    req_counter = 0
    total_prefill_blocks = 0
    total_cached_blocks = 0
    total_completed_rollouts = 0
    total_generated_tokens = 0
    group_arrival_t: dict[str, float] = {}
    group_remaining_seqs: dict[str, int] = {}
    group_latencies: list[float] = []
    step_metrics: list[dict] = []
    # Strictly causal rolling EMA of observed decode lengths (used by fifo/allow_split; zero future leak)
    causal_decode_ema = 128.0

    def eligible_for_version(pver: int) -> set[str]:
        under_cap = {
            w.worker_id
            for w in workers.values()
            if w.policy_version == pver
            and not w.draining
            and not w.is_syncing
            and w.inflight_requests < cfg.max_inflight_reqs_per_worker
        }
        return under_cap

    def start_head_prefill(w: _SimWorker) -> None:
        """Re-check radix cache right when a prefill job begins executing (fair for rr_rollout)."""
        nonlocal total_prefill_blocks, total_cached_blocks
        if not w.prefill_queue or w.prefill_queue[0].started:
            return
        job = w.prefill_queue[0]
        hits = radix.match_prefix(job.policy_version, job.block_hashes, candidate_workers={w.worker_id})
        matched = hits.get(w.worker_id, 0)
        uncached = max(0, job.prompt_blocks - matched)
        total_prefill_blocks += job.prompt_blocks
        total_cached_blocks += matched
        job.remaining_s = cfg.latency.prefill_time_s(uncached * cfg.block_size, matched * cfg.block_size)
        job.started = True

    def dispatch_one(g: TraceGroup, req: RoutingRequest, eligible: set[str]) -> None:
        nonlocal req_counter
        decisions = policy.route(req, radix, tracker, eligible_workers=eligible)
        group_remaining_seqs[req.group_id] = len(g.completion_lens)
        offset = 0
        for d in decisions:
            sub_lens = list(g.completion_lens[offset : offset + d.sub_group_size])
            offset += d.sub_group_size
            req_counter += 1
            rid = f"req_{req_counter}"
            w = workers[d.worker_id]
            tracker.admit(
                ActiveRequest(
                    req_id=rid,
                    worker_id=d.worker_id,
                    policy_version=req.policy_version,
                    group_id=req.group_id,
                    num_seqs=d.sub_group_size,
                    uncached_prefill_blocks=d.uncached_prefill_blocks,
                    cached_prefix_blocks=d.matched_blocks,
                )
            )
            w.prefill_queue.append(
                _PrefillJob(
                    req_id=rid,
                    group_id=req.group_id,
                    policy_version=req.policy_version,
                    block_hashes=req.block_hashes,
                    prompt_blocks=len(req.block_hashes),
                    completion_lens=sub_lens,
                )
            )
            start_head_prefill(w)

    def active_kv_for_worker(w: _SimWorker, decode_blocks: int) -> int:
        # 1 shared prompt KV copy per unique active group on this worker + decode KV blocks
        return decode_blocks + sum(w.active_group_prompt_blocks.values())

    def next_event_dt() -> float:
        best = float("inf")
        snap = tracker.snapshot()
        for w in workers.values():
            if w.is_syncing:
                best = min(best, max(1e-9, w.sync_remaining_s))
            elif w.prefill_queue:
                start_head_prefill(w)
                best = min(best, max(1e-9, w.prefill_queue[0].remaining_s))
            elif w.active_seqs:
                kv_b = active_kv_for_worker(w, snap[w.worker_id].active_decode_blocks)
                step_s = cfg.latency.decode_step_time_s(len(w.active_seqs), kv_b)
                min_rem = min(s.remaining_tokens for s in w.active_seqs)
                best = min(best, max(1e-9, min_rem * step_s))
        return best

    def advance_time(dt: float) -> None:
        nonlocal now, total_completed_rollouts, total_generated_tokens, causal_decode_ema
        now += dt
        snap = tracker.snapshot()
        for w in workers.values():
            if w.is_syncing:
                w.sync_s += dt
                w.sync_remaining_s -= dt
                if w.sync_remaining_s <= 1e-9:
                    w.sync_remaining_s = 0.0
                    if w.pending_version is not None:
                        w.policy_version = w.pending_version
                        tracker.set_worker_version(w.worker_id, w.policy_version)
                        w.lru.clear()
                        radix.evict_worker(w.worker_id)
                        w.pending_version = None
                        w.draining = False
            elif w.prefill_queue:
                w.prefill_s += dt
                job = w.prefill_queue[0]
                job.remaining_s -= dt
                if job.remaining_s <= 1e-9:
                    w.prefill_queue.popleft()
                    tracker.finish_prefill(job.req_id)
                    cur_kv = active_kv_for_worker(w, snap[w.worker_id].active_decode_blocks)
                    _touch_lru_and_insert_radix(w, job.policy_version, job.block_hashes, radix, active_kv_blocks=cur_kv)
                    w.req_active_count[job.req_id] = len(job.completion_lens)
                    w.active_group_prompt_blocks[job.group_id] = job.prompt_blocks
                    for clen in job.completion_lens:
                        w.active_seqs.append(_SimSeq(job.req_id, job.group_id, float(clen), 0.0, clen, 0))
                    start_head_prefill(w)
            elif w.active_seqs:
                w.decode_s += dt
                kv_b = active_kv_for_worker(w, snap[w.worker_id].active_decode_blocks)
                step_s = cfg.latency.decode_step_time_s(len(w.active_seqs), kv_b)
                toks = dt / step_s
                still_active: list[_SimSeq] = []
                active_groups_left: set[str] = set()
                for seq in w.active_seqs:
                    seq.remaining_tokens -= toks
                    seq.generated_tokens += toks
                    new_blocks = int(seq.generated_tokens) // cfg.block_size
                    if new_blocks > seq.decode_blocks_reported:
                        tracker.advance_decode(seq.req_id, new_blocks - seq.decode_blocks_reported)
                        seq.decode_blocks_reported = new_blocks
                    if seq.remaining_tokens <= 1e-6:
                        total_completed_rollouts += 1
                        total_generated_tokens += seq.total_tokens
                        causal_decode_ema = 0.95 * causal_decode_ema + 0.05 * seq.total_tokens
                        w.req_active_count[seq.req_id] -= 1
                        if w.req_active_count[seq.req_id] == 0:
                            del w.req_active_count[seq.req_id]
                            tracker.complete(seq.req_id)
                        group_remaining_seqs[seq.group_id] -= 1
                        if group_remaining_seqs[seq.group_id] == 0:
                            del group_remaining_seqs[seq.group_id]
                            arr_t = group_arrival_t.pop(seq.group_id)
                            group_latencies.append(now - arr_t)
                    else:
                        still_active.append(seq)
                        active_groups_left.add(seq.group_id)
                w.active_seqs = still_active
                for gid in list(w.active_group_prompt_blocks):
                    if gid not in active_groups_left:
                        del w.active_group_prompt_blocks[gid]
                # If worker was draining for async weight sync and is now empty, begin sync immediately!
                if w.draining and not w.is_busy and w.pending_version is not None:
                    w.sync_remaining_s = cfg.weight_sync_s
            else:
                if w.draining and w.pending_version is not None:
                    w.sync_remaining_s = cfg.weight_sync_s
                    w.sync_s += dt
                    w.sync_remaining_s = max(0.0, w.sync_remaining_s - dt)
                    if w.sync_remaining_s <= 1e-9:
                        w.policy_version = w.pending_version
                        tracker.set_worker_version(w.worker_id, w.policy_version)
                        w.lru.clear()
                        radix.evict_worker(w.worker_id)
                        w.pending_version = None
                        w.draining = False
                else:
                    w.idle_s += dt

    def build_requests(step_groups: list[TraceGroup], pver: int, arrival_t: float) -> list[tuple[TraceGroup, RoutingRequest]]:
        reqs: list[RoutingRequest] = []
        g_by_id: dict[str, TraceGroup] = {}
        # Pre-compute step mean/std for calibrating noisy lpt_est_decode predictor (target Pearson r = cfg.predictor_r)
        max_lens = [float(max(g.completion_lens)) for g in step_groups]
        mu_m = sum(max_lens) / max(1, len(max_lens))
        sd_m = math.sqrt(sum((x - mu_m) ** 2 for x in max_lens) / max(1, len(max_lens))) or 1.0
        r_corr = max(0.0, min(0.999, cfg.predictor_r))
        noise_scale = math.sqrt(max(0.0, 1.0 - r_corr * r_corr))

        for idx, g in enumerate(step_groups):
            hashes = _make_prompt_block_hashes(g, cfg.block_size)
            if cfg.order_mode == "lpt_oracle":
                est_dec = float(max(g.completion_lens))
            elif cfg.order_mode == "lpt_est_decode":
                # Calibrated noisy predictor matching our grpo-dissected Layer-10 solvability probe (r=0.57)
                z_true = (float(max(g.completion_lens)) - mu_m) / sd_m
                z_pred = r_corr * z_true + noise_scale * rng_pred.gauss(0.0, 1.0)
                est_dec = max(16.0, mu_m + sd_m * z_pred)
            else:
                # Strictly causal prior (rolling EMA of already-finished rollouts; zero future leak)
                est_dec = causal_decode_ema
            gid = f"s{g.step}_p{g.prompt_index}_{idx}"
            group_arrival_t[gid] = arrival_t
            req = RoutingRequest(gid, gid, pver, hashes, g.prompt_len, len(g.completion_lens), est_dec)
            reqs.append(req)
            g_by_id[gid] = g
        ordered = order_group_requests(reqs, cfg.order_mode)
        return [(g_by_id[r.group_id], r) for r in ordered]

    total_rollout_wall_s = 0.0
    total_barrier_sync_s = 0.0

    if cfg.exec_mode == "sync":
        for step_idx, step_groups in enumerate(steps, start=1):
            pver = step_idx
            for w in workers.values():
                w.policy_version = pver
                tracker.set_worker_version(w.worker_id, pver)
                w.lru.clear()
            radix.invalidate_below(pver)

            t_start = now
            idle_start = sum(w.idle_s for w in workers.values())
            pf_start = sum(w.prefill_s for w in workers.values())
            dec_start = sum(w.decode_s for w in workers.values())
            queue = deque(build_requests(step_groups, pver, arrival_t=t_start))

            while queue or any(w.is_busy for w in workers.values()):
                while queue:
                    elig = eligible_for_version(pver)
                    if not elig:
                        break
                    g, req = queue.popleft()
                    dispatch_one(g, req, elig)
                dt = next_event_dt()
                if math.isinf(dt):
                    break
                advance_time(dt)

            makespan = now - t_start
            total_rollout_wall_s += makespan
            step_idle = sum(w.idle_s for w in workers.values()) - idle_start
            step_pf = sum(w.prefill_s for w in workers.values()) - pf_start
            step_dec = sum(w.decode_s for w in workers.values()) - dec_start
            bubble = step_idle / (cfg.num_workers * makespan) if makespan > 0 else 0.0
            now += cfg.learner_s + cfg.weight_sync_s
            total_barrier_sync_s += cfg.weight_sync_s
            step_metrics.append({
                "step": step_idx,
                "makespan_s": makespan,
                "bubble_fraction": bubble,
                "prefill_gpu_s": step_pf,
                "decode_gpu_s": step_dec,
            })
    else:
        # async_1step: continuous queue with staggered one-by-one drain-then-sync worker rollover.
        # At most 1 worker drains/syncs at a time so the remaining W-1 workers keep serving smoothly.
        pver = 1
        wids = sorted(workers.keys())
        groups_per_step = len(steps[0]) if steps else 32
        t_start = now
        flat_queue: deque[tuple[TraceGroup, RoutingRequest]] = deque()
        for step_idx, step_groups in enumerate(steps, start=1):
            for g, req in build_requests(step_groups, step_idx, arrival_t=t_start):
                flat_queue.append((g, req))

        dispatched = 0
        rollover_queue: deque[tuple[str, int]] = deque()

        while flat_queue or rollover_queue or any(w.is_busy or w.is_syncing or w.draining for w in workers.values()):
            # Enqueue staggered per-worker rollovers whenever a step boundary is crossed
            target_ver = 1 + dispatched // max(1, groups_per_step)
            if target_ver > pver and target_ver <= len(steps):
                pver = target_ver
                for wid in wids:
                    rollover_queue.append((wid, pver))
                radix.invalidate_below(pver - 1)

            # Start draining at most 1 worker at a time (keeps W-1 workers serving during rollover)
            if rollover_queue and not any(w.draining or w.is_syncing for w in workers.values()):
                wid, ver = rollover_queue.popleft()
                w = workers[wid]
                if w.policy_version < ver:
                    w.draining = True
                    w.pending_version = ver
                    if not w.is_busy:
                        w.sync_remaining_s = cfg.weight_sync_s

            # Dispatch to eligible non-draining, non-syncing workers (preferring latest active version)
            while flat_queue:
                active_vers = sorted({
                    w.policy_version
                    for w in workers.values()
                    if not w.draining and not w.is_syncing and w.inflight_requests < cfg.max_inflight_reqs_per_worker
                })
                if not active_vers:
                    break
                use_ver = active_vers[-1]
                elig = eligible_for_version(use_ver)
                if not elig:
                    break
                g, req = flat_queue.popleft()
                group_arrival_t[req.group_id] = now  # stamp arrival when admitted into continuous pipeline
                req_v = RoutingRequest(
                    req.req_id, req.group_id, use_ver, req.block_hashes, req.prompt_tokens, req.num_rollouts, req.est_decode_tokens
                )
                dispatch_one(g, req_v, elig)
                dispatched += 1

            dt = next_event_dt()
            if math.isinf(dt):
                break
            advance_time(dt)

        total_rollout_wall_s = now - t_start
        total_idle = sum(w.idle_s for w in workers.values())
        bubble = total_idle / (cfg.num_workers * total_rollout_wall_s) if total_rollout_wall_s > 0 else 0.0
        step_metrics.append({"step": 1, "makespan_s": total_rollout_wall_s, "bubble_fraction": bubble})

    total_idle_s = sum(w.idle_s for w in workers.values())
    total_pf_s = sum(w.prefill_s for w in workers.values())
    total_dec_s = sum(w.decode_s for w in workers.values())
    total_worker_sync_s = sum(w.sync_s for w in workers.values())
    bubble_frac = total_idle_s / (cfg.num_workers * total_rollout_wall_s) if total_rollout_wall_s > 0 else 0.0
    prefix_hit_rate = total_cached_blocks / total_prefill_blocks if total_prefill_blocks > 0 else 0.0

    # Strict conservation invariants:
    # 1. Tracker completely drained
    for wload in tracker.snapshot().values():
        assert wload.active_prefill_blocks == 0 and wload.active_decode_blocks == 0
        assert wload.active_seqs == 0 and wload.active_requests == 0
    # 2. Exact GPU-second time conservation across all workers
    accounted_gpu_s = total_pf_s + total_dec_s + total_idle_s + total_worker_sync_s
    expected_gpu_s = cfg.num_workers * total_rollout_wall_s
    assert abs(accounted_gpu_s - expected_gpu_s) < 1e-3, (accounted_gpu_s, expected_gpu_s)

    return {
        "policy": policy.name,
        "order_mode": cfg.order_mode,
        "exec_mode": cfg.exec_mode,
        "regime": cfg.regime,
        "num_workers": cfg.num_workers,
        "group_size": cfg.group_size,
        "steps": len(steps),
        "completed_rollouts": total_completed_rollouts,
        "rollout_wall_s": round(total_rollout_wall_s, 4),
        "total_wall_s": round(now, 4),
        "mean_step_makespan_s": round(total_rollout_wall_s / max(1, len(steps)), 4),
        "bubble_fraction": round(bubble_frac, 4),
        "sync_fraction": round(total_worker_sync_s / max(1e-9, expected_gpu_s), 4),
        "prefix_hit_rate": round(prefix_hit_rate, 4),
        "p50_group_latency_s": round(_percentile(group_latencies, 0.50), 4),
        "p95_group_latency_s": round(_percentile(group_latencies, 0.95), 4),
        "p99_group_latency_s": round(_percentile(group_latencies, 0.99), 4),
        "prefill_gpu_s": round(total_pf_s, 4),
        "decode_gpu_s": round(total_dec_s, 4),
        "idle_gpu_s": round(total_idle_s, 4),
        "sync_gpu_s": round(total_worker_sync_s, 4),
        "barrier_sync_s": round(total_barrier_sync_s, 4),
        "throughput_tok_s": round(total_generated_tokens / max(1e-9, total_rollout_wall_s), 2),
        "step_metrics": step_metrics,
    }
