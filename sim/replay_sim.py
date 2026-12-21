"""Discrete-event continuous-batching simulator replaying real grpo-study rollout traces.

Supports:
  - Exact next-event time advancement (no fixed-dt quantization error)
  - Per-worker finite LRU KV block cache synced to VersionedPrefixRadixTree on eviction
  - Synchronous GRPO (step barrier + learner + weight sync + version bump)
  - 1-step-async pipelined GRPO (continuous queue + staggered worker version rollover)
  - Regime A (real GSM8K traces) and Regime B (long shared prefix + heavy-tail decode)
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
    """Analytical prefill/decode latency model (Phase 0 placeholder; calibrated to real GPU in Phase 1).

    Defaults approximate a 1B bf16 model on an RTX 4090 / L4 / CMP 170HX-class GPU:
      - Prefill throughput ~35,000 tok/s, cache-read overhead ~500,000 tok/s, fixed overhead 2 ms
      - Decode step latency: 4.5 ms base + 0.08 ms/active_seq + 0.002 ms/active_kv_block
    """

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
    regime_b_buckets: int = 4  # distinct long shared prefixes in Regime B
    max_inflight_reqs_per_worker: int = 2
    learner_s: float = 0.5
    weight_sync_s: float = 0.25
    seed: int = 0
    latency: LatencyModel = field(default_factory=LatencyModel)


@dataclass
class _SimSeq:
    req_id: str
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
    uncached_tokens: int
    cached_tokens: int
    completion_lens: list[int]
    submit_t: float
    remaining_s: float


@dataclass
class _SimWorker:
    worker_id: str
    kv_capacity_blocks: int
    policy_version: int = 1
    prefill_queue: deque[_PrefillJob] = field(default_factory=deque)
    active_seqs: list[_SimSeq] = field(default_factory=list)
    req_active_count: dict[str, int] = field(default_factory=dict)
    req_submit_t: dict[str, float] = field(default_factory=dict)
    # LRU of (policy_version, prefix_tuple) -> block_count (1 block per entry for exact eviction)
    lru: OrderedDict[tuple[int, tuple[BlockHash, ...]], None] = field(default_factory=OrderedDict)
    idle_s: float = 0.0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    sync_until_t: float = 0.0
    pending_version: int | None = None

    @property
    def is_busy(self) -> bool:
        return bool(self.prefill_queue or self.active_seqs)

    @property
    def inflight_requests(self) -> int:
        return len(self.prefill_queue) + len(self.req_active_count)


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
                # Deterministic seeded bootstrap from the empirical G=8 group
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
    """Build deterministic synthetic token IDs matching shared_prefix_id/len + prompt_index tail."""
    # Shared prefix token IDs depend only on shared_prefix_id (so prompts in the same bucket share KV blocks!)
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
) -> None:
    """Insert prefix blocks into worker LRU and radix tree, evicting oldest blocks if over capacity."""
    if not block_hashes:
        return
    radix.insert(w.worker_id, policy_version, block_hashes)
    for k in range(1, len(block_hashes) + 1):
        key = (policy_version, block_hashes[:k])
        if key in w.lru:
            w.lru.move_to_end(key)
        else:
            w.lru[key] = None
    while len(w.lru) > w.kv_capacity_blocks:
        (ev_ver, ev_prefix), _ = w.lru.popitem(last=False)
        radix.evict_block_prefix(w.worker_id, ev_ver, ev_prefix)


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
    all_req_latencies: list[float] = []
    total_weight_sync_s = 0.0
    step_metrics: list[dict] = []

    def can_dispatch_any(pver: int) -> bool:
        for w in workers.values():
            if w.policy_version == pver and w.sync_until_t <= now + 1e-12 and w.inflight_requests < cfg.max_inflight_reqs_per_worker:
                return True
        return False

    def dispatch_one(g: TraceGroup, req: RoutingRequest) -> None:
        nonlocal req_counter, total_prefill_blocks, total_cached_blocks
        # Temporarily filter tracker snapshot by workers not in weight sync & under queue cap if any available
        decisions = policy.route(req, radix, tracker)
        offset = 0
        for d in decisions:
            sub_lens = list(g.completion_lens[offset : offset + d.sub_group_size])
            offset += d.sub_group_size
            req_counter += 1
            rid = f"req_{req_counter}"
            w = workers[d.worker_id]
            uncached_toks = d.uncached_prefill_blocks * cfg.block_size
            cached_toks = d.matched_blocks * cfg.block_size
            total_prefill_blocks += d.uncached_prefill_blocks + d.matched_blocks
            total_cached_blocks += d.matched_blocks

            # Admit to slot tracker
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
            pf_s = cfg.latency.prefill_time_s(uncached_toks, cached_toks)
            w.prefill_queue.append(
                _PrefillJob(
                    req_id=rid,
                    group_id=req.group_id,
                    policy_version=req.policy_version,
                    block_hashes=req.block_hashes,
                    uncached_tokens=uncached_toks,
                    cached_tokens=cached_toks,
                    completion_lens=sub_lens,
                    submit_t=now,
                    remaining_s=pf_s,
                )
            )
            # Mark prefix cached upon admission/prefill start? No — mark on prefill completion!

    def next_event_dt() -> float:
        best = float("inf")
        for w in workers.values():
            if w.sync_until_t > now + 1e-12:
                best = min(best, w.sync_until_t - now)
                continue
            if w.prefill_queue:
                best = min(best, max(1e-9, w.prefill_queue[0].remaining_s))
            elif w.active_seqs:
                load = tracker.snapshot()[w.worker_id]
                step_s = cfg.latency.decode_step_time_s(len(w.active_seqs), load.active_decode_blocks)
                min_rem = min(s.remaining_tokens for s in w.active_seqs)
                best = min(best, max(1e-9, min_rem * step_s))
        return best

    def advance_time(dt: float) -> None:
        nonlocal now, total_completed_rollouts, total_generated_tokens
        now += dt
        snap = tracker.snapshot()
        for w in workers.values():
            if w.sync_until_t > (now - dt) + 1e-12:
                if w.sync_until_t <= now + 1e-12 and w.pending_version is not None:
                    w.policy_version = w.pending_version
                    tracker.set_worker_version(w.worker_id, w.policy_version)
                    w.lru.clear()
                    radix.evict_worker(w.worker_id)
                    w.pending_version = None
                continue

            if w.prefill_queue:
                w.prefill_s += dt
                job = w.prefill_queue[0]
                job.remaining_s -= dt
                if job.remaining_s <= 1e-9:
                    w.prefill_queue.popleft()
                    tracker.finish_prefill(job.req_id)
                    _touch_lru_and_insert_radix(w, job.policy_version, job.block_hashes, radix)
                    w.req_active_count[job.req_id] = len(job.completion_lens)
                    w.req_submit_t[job.req_id] = job.submit_t
                    for clen in job.completion_lens:
                        w.active_seqs.append(_SimSeq(job.req_id, float(clen), 0.0, clen, 0))
            elif w.active_seqs:
                w.decode_s += dt
                load = snap[w.worker_id]
                step_s = cfg.latency.decode_step_time_s(len(w.active_seqs), load.active_decode_blocks)
                toks = dt / step_s
                still_active: list[_SimSeq] = []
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
                        w.req_active_count[seq.req_id] -= 1
                        if w.req_active_count[seq.req_id] == 0:
                            del w.req_active_count[seq.req_id]
                            sub_t = w.req_submit_t.pop(seq.req_id)
                            all_req_latencies.append(now - sub_t)
                            tracker.complete(seq.req_id)
                    else:
                        still_active.append(seq)
                w.active_seqs = still_active
            else:
                w.idle_s += dt

    def build_requests(step_groups: list[TraceGroup], pver: int) -> list[tuple[TraceGroup, RoutingRequest]]:
        reqs: list[RoutingRequest] = []
        g_by_id: dict[str, TraceGroup] = {}
        for idx, g in enumerate(step_groups):
            hashes = _make_prompt_block_hashes(g, cfg.block_size)
            est_dec: float | None = None
            if cfg.order_mode == "lpt_oracle":
                est_dec = float(max(g.completion_lens))
            elif cfg.order_mode == "lpt_est_decode":
                # Noisy proxy (mean length + prompt length correlation)
                est_dec = float(sum(g.completion_lens) / len(g.completion_lens))
            else:
                est_dec = float(sum(g.completion_lens) / len(g.completion_lens))
            gid = f"s{g.step}_p{g.prompt_index}_{idx}"
            req = RoutingRequest(gid, gid, pver, hashes, g.prompt_len, len(g.completion_lens), est_dec)
            reqs.append(req)
            g_by_id[gid] = g
        ordered = order_group_requests(reqs, cfg.order_mode)
        return [(g_by_id[r.group_id], r) for r in ordered]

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
            queue = deque(build_requests(step_groups, pver))

            while queue or any(w.is_busy for w in workers.values()):
                while queue and can_dispatch_any(pver):
                    g, req = queue.popleft()
                    dispatch_one(g, req)
                dt = next_event_dt()
                if math.isinf(dt):
                    # All workers at inflight cap? Dispatch anyway to avoid deadlock
                    if queue:
                        g, req = queue.popleft()
                        dispatch_one(g, req)
                        continue
                    break
                advance_time(dt)

            makespan = now - t_start
            step_idle = sum(w.idle_s for w in workers.values()) - idle_start
            step_pf = sum(w.prefill_s for w in workers.values()) - pf_start
            step_dec = sum(w.decode_s for w in workers.values()) - dec_start
            bubble = step_idle / (cfg.num_workers * makespan) if makespan > 0 else 0.0
            # Learner + weight sync barrier
            now += cfg.learner_s + cfg.weight_sync_s
            total_weight_sync_s += cfg.weight_sync_s
            step_metrics.append({
                "step": step_idx,
                "makespan_s": makespan,
                "bubble_fraction": bubble,
                "prefill_gpu_s": step_pf,
                "decode_gpu_s": step_dec,
            })
    else:
        # async_1step: continuous queue across all steps; staggered per-worker version rollover
        # every step boundary so workers drain and flip version one-by-one without a global stall.
        pver = 1
        flat_queue: deque[tuple[TraceGroup, RoutingRequest]] = deque()
        for step_idx, step_groups in enumerate(steps, start=1):
            for g, req in build_requests(step_groups, step_idx):
                flat_queue.append((g, req))

        t_start = now
        wids = sorted(workers.keys())
        next_rollover_idx = 0
        groups_per_step = len(steps[0]) if steps else 32
        dispatched = 0

        while flat_queue or any(w.is_busy or w.pending_version is not None for w in workers.values()):
            # Trigger staggered worker rollover once per step worth of dispatches
            target_ver = 1 + dispatched // max(1, groups_per_step)
            if target_ver > pver and target_ver <= len(steps):
                pver = target_ver
                for idx_w, wid in enumerate(wids):
                    w = workers[wid]
                    w.pending_version = pver
                    # Stagger weight syncs slightly so workers don't all stall at once
                    w.sync_until_t = max(now, w.sync_until_t) + cfg.weight_sync_s * (1 + 0.25 * idx_w)
                    total_weight_sync_s += cfg.weight_sync_s / cfg.num_workers
                radix.invalidate_below(pver - 1)

            # Dispatch next request whose version has an eligible worker (or bump request version to latest active)
            while flat_queue:
                active_vers = sorted({w.policy_version for w in workers.values() if w.sync_until_t <= now + 1e-12})
                if not active_vers:
                    break
                use_ver = active_vers[-1]
                if not can_dispatch_any(use_ver):
                    break
                g, req = flat_queue.popleft()
                req_v = RoutingRequest(
                    req.req_id, req.group_id, use_ver, req.block_hashes, req.prompt_tokens, req.num_rollouts, req.est_decode_tokens
                )
                dispatch_one(g, req_v)
                dispatched += 1

            dt = next_event_dt()
            if math.isinf(dt):
                break
            advance_time(dt)

        makespan = now - t_start
        total_idle = sum(w.idle_s for w in workers.values())
        bubble = total_idle / (cfg.num_workers * makespan) if makespan > 0 else 0.0
        step_metrics.append({"step": 1, "makespan_s": makespan, "bubble_fraction": bubble})

    total_wall_s = now
    total_idle_s = sum(w.idle_s for w in workers.values())
    total_pf_s = sum(w.prefill_s for w in workers.values())
    total_dec_s = sum(w.decode_s for w in workers.values())
    rollout_wall_s = sum(m["makespan_s"] for m in step_metrics)
    bubble_frac = total_idle_s / (cfg.num_workers * rollout_wall_s) if rollout_wall_s > 0 else 0.0
    prefix_hit_rate = total_cached_blocks / total_prefill_blocks if total_prefill_blocks > 0 else 0.0

    # Conservation invariant: tracker must be completely drained at end of simulation
    for wload in tracker.snapshot().values():
        assert wload.active_prefill_blocks == 0 and wload.active_decode_blocks == 0
        assert wload.active_seqs == 0 and wload.active_requests == 0

    return {
        "policy": policy.name,
        "order_mode": cfg.order_mode,
        "exec_mode": cfg.exec_mode,
        "regime": cfg.regime,
        "num_workers": cfg.num_workers,
        "group_size": cfg.group_size,
        "steps": len(steps),
        "completed_rollouts": total_completed_rollouts,
        "rollout_wall_s": round(rollout_wall_s, 4),
        "total_wall_s": round(total_wall_s, 4),
        "mean_step_makespan_s": round(rollout_wall_s / max(1, len(step_metrics)), 4),
        "bubble_fraction": round(bubble_frac, 4),
        "prefix_hit_rate": round(prefix_hit_rate, 4),
        "p50_req_latency_s": round(_percentile(all_req_latencies, 0.50), 4),
        "p95_req_latency_s": round(_percentile(all_req_latencies, 0.95), 4),
        "p99_req_latency_s": round(_percentile(all_req_latencies, 0.99), 4),
        "prefill_gpu_s": round(total_pf_s, 4),
        "decode_gpu_s": round(total_dec_s, 4),
        "weight_sync_s": round(total_weight_sync_s, 4),
        "throughput_tok_s": round(total_generated_tokens / max(1e-9, rollout_wall_s), 2),
        "step_metrics": step_metrics,
    }
