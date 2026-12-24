"""Versioned Prefix Radix Tree Indexer for KV-aware RL rollout routing.

Maps (policy_version, cumulative_block_hash) -> set[worker_id] so prefix cache entries
from stale policy weights never match newer policy versions, and workers can roll over
weights asynchronously without a global stop-the-world flush.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from typing import AbstractSet, Sequence

BlockHash = bytes  # 8-byte (64-bit) blake2b cumulative digest


def compute_block_hashes(
    token_ids: Sequence[int],
    block_size: int = 16,
    drop_incomplete_tail: bool = True,
) -> tuple[BlockHash, ...]:
    """Compute cumulative per-block hashes: h_i = blake2b(h_{i-1} || block_i, digest_size=8)."""
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    n_tokens = len(token_ids)
    n_full = n_tokens // block_size
    n_blocks = n_full if drop_incomplete_tail else (n_tokens + block_size - 1) // block_size
    if n_blocks == 0:
        return ()

    hashes: list[BlockHash] = []
    prev = b"\x00" * 8
    for b in range(n_blocks):
        chunk = token_ids[b * block_size : (b + 1) * block_size]
        payload = prev + struct.pack(f"<{len(chunk)}q", *chunk)
        prev = hashlib.blake2b(payload, digest_size=8).digest()
        hashes.append(prev)
    return tuple(hashes)


@dataclass
class _Node:
    workers: set[str] = field(default_factory=set)
    children: dict[BlockHash, _Node] = field(default_factory=dict)


class VersionedPrefixRadixTree:
    """Prefix tree partitioned by policy_version for RL weight-update cache invalidation."""

    def __init__(self) -> None:
        self._roots: dict[int, _Node] = {}

    def insert(self, worker_id: str, policy_version: int, block_hashes: Sequence[BlockHash]) -> None:
        """Record that worker_id holds the contiguous prefix block_hashes under policy_version."""
        if not block_hashes:
            return
        node = self._roots.setdefault(policy_version, _Node())
        for h in block_hashes:
            child = node.children.get(h)
            if child is None:
                child = _Node()
                node.children[h] = child
            child.workers.add(worker_id)
            node = child

    def match_prefix(
        self,
        policy_version: int,
        block_hashes: Sequence[BlockHash],
        candidate_workers: AbstractSet[str] | None = None,
    ) -> dict[str, int]:
        """Return {worker_id: longest_contiguous_matched_blocks} for workers with >= 1 hit."""
        root = self._roots.get(policy_version)
        if root is None or not block_hashes:
            return {}

        matched: dict[str, int] = {}
        node = root
        active: set[str] | None = None
        for depth, h in enumerate(block_hashes, start=1):
            child = node.children.get(h)
            if child is None:
                break
            here = child.workers if candidate_workers is None else (child.workers & candidate_workers)
            active = set(here) if active is None else (active & here)
            if not active:
                break
            for w in active:
                matched[w] = depth
            node = child
        return matched

    def evict_block_prefix(
        self,
        worker_id: str,
        policy_version: int,
        block_hashes: Sequence[BlockHash],
    ) -> bool:
        """Remove worker_id from the node at block_hashes and its entire subtree, pruning empty nodes.

        Called when a worker's LRU cache evicts a block: any descendant block depending on that
        evicted prefix block is also no longer usable as a contiguous prefix on that worker.
        """
        root = self._roots.get(policy_version)
        if root is None or not block_hashes:
            return False

        trail: list[tuple[_Node, BlockHash, _Node]] = []
        node = root
        for h in block_hashes:
            child = node.children.get(h)
            if child is None:
                return False
            trail.append((node, h, child))
            node = child

        removed = self._remove_worker_subtree(node, worker_id)
        if removed:
            for parent, h, child in reversed(trail):
                if not child.workers and not child.children:
                    del parent.children[h]
                else:
                    break
            if not root.children:
                del self._roots[policy_version]
        return removed > 0

    def evict_worker(self, worker_id: str, policy_version: int | None = None) -> int:
        """Remove worker_id from all nodes (for one policy_version or all) and prune empty branches."""
        versions = [policy_version] if policy_version is not None else list(self._roots.keys())
        total = 0
        for v in versions:
            root = self._roots.get(v)
            if root is None:
                continue
            total += self._remove_worker_subtree(root, worker_id)
            if not root.children:
                del self._roots[v]
        return total

    def invalidate_below(self, min_policy_version: int) -> int:
        """Drop all version roots strictly below min_policy_version. Returns count of versions dropped."""
        stale = [v for v in self._roots if v < min_policy_version]
        for v in stale:
            del self._roots[v]
        return len(stale)

    def flush_all(self) -> None:
        """Clear every version and cached prefix entry."""
        self._roots.clear()

    @property
    def active_versions(self) -> tuple[int, ...]:
        return tuple(sorted(self._roots.keys()))

    def _remove_worker_subtree(self, node: _Node, worker_id: str) -> int:
        """Iterative post-order traversal to avoid RecursionError on >16k-token prompts."""
        removed = 0
        stack: list[tuple[_Node, bool]] = [(node, False)]
        while stack:
            cur, visited = stack.pop()
            if not visited:
                stack.append((cur, True))
                for child in cur.children.values():
                    stack.append((child, False))
            else:
                if worker_id in cur.workers:
                    cur.workers.remove(worker_id)
                    removed += 1
                empty_keys = [h for h, ch in cur.children.items() if not ch.workers and not ch.children]
                for h in empty_keys:
                    del cur.children[h]
        return removed
