"""Routing policies, LPT step ordering, and straggler-aware group splitting for GRPO rollouts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Literal, Protocol, Sequence

from router.radix import BlockHash, VersionedPrefixRadixTree
from router.tracker import ActiveSlotTracker, WorkerLoad


@dataclass(frozen=True)
class RoutingRequest:
    req_id: str
    group_id: str
    policy_version: int
    block_hashes: tuple[BlockHash, ...]
    prompt_tokens: int
    num_rollouts: int
    est_decode_tokens: float | None = None


@dataclass(frozen=True)
class RouteDecision:
    worker_id: str
    sub_group_size: int
    matched_blocks: int
    uncached_prefill_blocks: int
    score: float


class RoutingPolicy(Protocol):
    name: str

    def route(
        self,
        req: RoutingRequest,
        radix: VersionedPrefixRadixTree,
        tracker: ActiveSlotTracker,
        eligible_workers: AbstractSet[str] | None = None,
    ) -> list[RouteDecision]: ...


def _eligible_workers(
    tracker: ActiveSlotTracker,
    policy_version: int,
    eligible_workers: AbstractSet[str] | None = None,
) -> dict[str, WorkerLoad]:
    snap = tracker.snapshot(policy_version=policy_version)
    if eligible_workers is not None:
        snap = {w: load for w, load in snap.items() if w in eligible_workers}
    if not snap:
        raise RuntimeError(f"No eligible workers on policy_version={policy_version}")
    return snap


def _match_and_uncached(
    req: RoutingRequest,
    radix: VersionedPrefixRadixTree,
    workers: dict[str, WorkerLoad],
) -> tuple[dict[str, int], dict[str, int]]:
    total_blocks = len(req.block_hashes)
    hits = radix.match_prefix(req.policy_version, req.block_hashes, candidate_workers=workers.keys())
    matched = {w: hits.get(w, 0) for w in workers}
    uncached = {w: max(0, total_blocks - matched[w]) for w in workers}
    return matched, uncached


class RoundRobinRolloutPolicy:
    """Naive baseline: routes each of the G rollouts independently via round-robin."""

    name = "rr_rollout"

    def __init__(self) -> None:
        self._cursor = 0

    def route(
        self,
        req: RoutingRequest,
        radix: VersionedPrefixRadixTree,
        tracker: ActiveSlotTracker,
        eligible_workers: AbstractSet[str] | None = None,
    ) -> list[RouteDecision]:
        if req.num_rollouts <= 0:
            raise ValueError(f"num_rollouts must be > 0, got {req.num_rollouts}")
        workers = _eligible_workers(tracker, req.policy_version, eligible_workers)
        wids = sorted(workers.keys())
        matched, uncached = _match_and_uncached(req, radix, workers)
        decisions: list[RouteDecision] = []
        for _ in range(req.num_rollouts):
            wid = wids[self._cursor % len(wids)]
            self._cursor += 1
            decisions.append(
                RouteDecision(
                    worker_id=wid,
                    sub_group_size=1,
                    matched_blocks=matched[wid],
                    uncached_prefill_blocks=uncached[wid],
                    score=0.0,
                )
            )
        return decisions


class RoundRobinGroupPolicy:
    """Honest strong baseline: sends all G rollouts of a prompt group to one worker."""

    name = "rr_group"

    def __init__(self) -> None:
        self._cursor = 0

    def route(
        self,
        req: RoutingRequest,
        radix: VersionedPrefixRadixTree,
        tracker: ActiveSlotTracker,
        eligible_workers: AbstractSet[str] | None = None,
    ) -> list[RouteDecision]:
        if req.num_rollouts <= 0:
            raise ValueError(f"num_rollouts must be > 0, got {req.num_rollouts}")
        workers = _eligible_workers(tracker, req.policy_version, eligible_workers)
        wids = sorted(workers.keys())
        matched, uncached = _match_and_uncached(req, radix, workers)
        wid = wids[self._cursor % len(wids)]
        self._cursor += 1
        return [
            RouteDecision(
                worker_id=wid,
                sub_group_size=req.num_rollouts,
                matched_blocks=matched[wid],
                uncached_prefill_blocks=uncached[wid],
                score=0.0,
            )
        ]


class KVBalancedPolicy:
    """Cost(w, r) = alpha * uncached_prefill_blocks(w, r) + beta * active_load(w),
    where active_load(w) = active_decode_blocks + active_prefill_blocks + active_seqs
    (reserving in-flight prefill and sequence slots immediately upon admission).

    Special cases:
      - least_loaded: alpha=0.0, beta=1.0
      - pure_prefix:  alpha=1.0, beta=0.0
      - kv_balanced:  alpha > 0, beta=1.0 (optionally with straggler-aware group splitting)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        name: str | None = None,
        allow_split: bool = False,
        block_size: int = 16,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.allow_split = allow_split
        self.block_size = block_size
        self.name = name or (f"kv_balanced_a{alpha:g}_split" if allow_split else f"kv_balanced_a{alpha:g}")

    def route(
        self,
        req: RoutingRequest,
        radix: VersionedPrefixRadixTree,
        tracker: ActiveSlotTracker,
        eligible_workers: AbstractSet[str] | None = None,
    ) -> list[RouteDecision]:
        if req.num_rollouts <= 0:
            raise ValueError(f"num_rollouts must be > 0, got {req.num_rollouts}")
        workers = _eligible_workers(tracker, req.policy_version, eligible_workers)
        matched, uncached = _match_and_uncached(req, radix, workers)

        def _active_load(w: str) -> int:
            wl = workers[w]
            return wl.active_decode_blocks + wl.active_prefill_blocks + wl.active_seqs

        ranked = sorted(
            workers.keys(),
            key=lambda w: (
                self.alpha * uncached[w] + self.beta * _active_load(w),
                _active_load(w),
                workers[w].active_prefill_blocks,
                w,
            ),
        )

        if not self.allow_split or len(ranked) < 2 or req.num_rollouts < 2:
            w = ranked[0]
            sc = self.alpha * uncached[w] + self.beta * _active_load(w)
            return [RouteDecision(w, req.num_rollouts, matched[w], uncached[w], sc)]

        est_decode_blocks_per_seq = max(1.0, (req.est_decode_tokens or 128.0) / self.block_size)
        best_m = 1
        best_obj = float("inf")
        for m in (1, 2, 4):
            if m > len(ranked) or req.num_rollouts % m != 0:
                continue
            sub_g = req.num_rollouts // m
            chosen = ranked[:m]
            total_prefill = sum(uncached[w] for w in chosen)
            peak_decode = max(_active_load(w) + sub_g * est_decode_blocks_per_seq for w in chosen)
            obj = self.alpha * total_prefill + self.beta * peak_decode
            if obj < best_obj - 1e-9:
                best_obj = obj
                best_m = m

        sub_g = req.num_rollouts // best_m
        return [
            RouteDecision(
                worker_id=w,
                sub_group_size=sub_g,
                matched_blocks=matched[w],
                uncached_prefill_blocks=uncached[w],
                score=self.alpha * uncached[w] + self.beta * _active_load(w),
            )
            for w in ranked[:best_m]
        ]


def make_policy(name: str, alpha: float = 1.0, allow_split: bool = False) -> RoutingPolicy:
    if name == "rr_rollout":
        return RoundRobinRolloutPolicy()
    if name == "rr_group":
        return RoundRobinGroupPolicy()
    if name == "least_loaded":
        return KVBalancedPolicy(alpha=0.0, beta=1.0, name="least_loaded", allow_split=allow_split)
    if name == "pure_prefix":
        return KVBalancedPolicy(alpha=1.0, beta=0.0, name="pure_prefix", allow_split=False)
    if name == "kv_balanced":
        return KVBalancedPolicy(alpha=alpha, beta=1.0, allow_split=allow_split)
    raise ValueError(f"Unknown policy {name!r}")


def order_group_requests(
    requests: Sequence[RoutingRequest],
    mode: Literal["fifo", "lpt_prompt_len", "lpt_est_decode", "lpt_oracle"] = "fifo",
) -> list[RoutingRequest]:
    """Order prompt groups within a step (descending for LPT variants, stable on ties)."""
    if mode == "fifo":
        return list(requests)
    if mode == "lpt_prompt_len":
        return sorted(requests, key=lambda r: -r.prompt_tokens)
    if mode in ("lpt_est_decode", "lpt_oracle"):
        return sorted(requests, key=lambda r: -(r.est_decode_tokens if r.est_decode_tokens is not None else 0.0))
    raise ValueError(f"Unknown ordering mode {mode!r}")
