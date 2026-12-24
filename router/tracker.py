"""Per-worker active KV block and in-flight request slot tracker."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkerLoad:
    worker_id: str
    policy_version: int
    active_prefill_blocks: int
    active_decode_blocks: int
    active_seqs: int
    active_requests: int
    kv_capacity_blocks: int

    @property
    def total_active_blocks(self) -> int:
        return self.active_prefill_blocks + self.active_decode_blocks


@dataclass
class ActiveRequest:
    req_id: str
    worker_id: str
    policy_version: int
    group_id: str
    num_seqs: int
    uncached_prefill_blocks: int
    cached_prefix_blocks: int
    decode_blocks: int = 0


@dataclass
class _WorkerState:
    worker_id: str
    kv_capacity_blocks: int
    policy_version: int = 0
    active_prefill_blocks: int = 0
    active_decode_blocks: int = 0
    active_seqs: int = 0
    active_requests: int = 0


class ActiveSlotTracker:
    """Tracks exact in-flight prefill/decode KV blocks and sequence slots per worker."""

    def __init__(self) -> None:
        self._workers: dict[str, _WorkerState] = {}
        self._requests: dict[str, ActiveRequest] = {}

    def register_worker(self, worker_id: str, kv_capacity_blocks: int, policy_version: int = 0) -> None:
        if kv_capacity_blocks <= 0:
            raise ValueError(f"kv_capacity_blocks must be > 0, got {kv_capacity_blocks}")
        if worker_id in self._workers:
            raise ValueError(f"worker {worker_id!r} already registered")
        self._workers[worker_id] = _WorkerState(
            worker_id=worker_id,
            kv_capacity_blocks=kv_capacity_blocks,
            policy_version=policy_version,
        )

    def set_worker_version(self, worker_id: str, policy_version: int) -> None:
        w = self._get_worker(worker_id)
        w.policy_version = policy_version

    def admit(self, req: ActiveRequest) -> None:
        if req.req_id in self._requests:
            raise ValueError(f"duplicate req_id {req.req_id!r}")
        if (
            req.num_seqs <= 0
            or req.uncached_prefill_blocks < 0
            or req.cached_prefix_blocks < 0
            or req.decode_blocks < 0
        ):
            raise ValueError(f"invalid request counts: {req}")
        w = self._get_worker(req.worker_id)
        if req.policy_version != w.policy_version:
            raise ValueError(
                f"policy_version mismatch: req={req.policy_version} != worker {req.worker_id}={w.policy_version}"
            )
        self._requests[req.req_id] = req
        w.active_prefill_blocks += req.uncached_prefill_blocks
        w.active_decode_blocks += req.decode_blocks
        w.active_seqs += req.num_seqs
        w.active_requests += 1

    def finish_prefill(self, req_id: str) -> None:
        req = self._get_request(req_id)
        if req.uncached_prefill_blocks > 0:
            w = self._get_worker(req.worker_id)
            w.active_prefill_blocks -= req.uncached_prefill_blocks
            req.uncached_prefill_blocks = 0

    def advance_decode(self, req_id: str, delta_blocks: int) -> None:
        if delta_blocks < 0:
            raise ValueError(f"delta_blocks must be >= 0, got {delta_blocks}")
        req = self._get_request(req_id)
        if delta_blocks == 0:
            return
        w = self._get_worker(req.worker_id)
        req.decode_blocks += delta_blocks
        w.active_decode_blocks += delta_blocks

    def complete(self, req_id: str) -> ActiveRequest:
        req = self._requests.pop(req_id, None)
        if req is None:
            raise ValueError(f"unknown req_id {req_id!r}")
        w = self._get_worker(req.worker_id)
        w.active_prefill_blocks -= req.uncached_prefill_blocks
        w.active_decode_blocks -= req.decode_blocks
        w.active_seqs -= req.num_seqs
        w.active_requests -= 1
        assert w.active_prefill_blocks >= 0 and w.active_decode_blocks >= 0
        assert w.active_seqs >= 0 and w.active_requests >= 0
        return req

    def snapshot(self, policy_version: int | None = None) -> dict[str, WorkerLoad]:
        out: dict[str, WorkerLoad] = {}
        for wid, w in self._workers.items():
            if policy_version is not None and w.policy_version != policy_version:
                continue
            out[wid] = WorkerLoad(
                worker_id=w.worker_id,
                policy_version=w.policy_version,
                active_prefill_blocks=w.active_prefill_blocks,
                active_decode_blocks=w.active_decode_blocks,
                active_seqs=w.active_seqs,
                active_requests=w.active_requests,
                kv_capacity_blocks=w.kv_capacity_blocks,
            )
        return out

    def _get_worker(self, worker_id: str) -> _WorkerState:
        w = self._workers.get(worker_id)
        if w is None:
            raise ValueError(f"unknown worker_id {worker_id!r}")
        return w

    def _get_request(self, req_id: str) -> ActiveRequest:
        r = self._requests.get(req_id)
        if r is None:
            raise ValueError(f"unknown req_id {req_id!r}")
        return r
