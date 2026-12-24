"""Lightweight live HTTP router for multi-worker GRPO rollout clusters (stdlib-only).

Exposes:
  - POST /v1/rollout_group   : routes (prompt/token_ids, n=G, max_tokens, ...) to worker(s) using
                               the configured Dynamo-style policy, forwards to vLLM/SGLang
                               /v1/completions (supporting SSE streaming for live TTFT + real-time
                               active_decode_blocks tracking), updates ActiveSlotTracker &
                               bounded VersionedPrefixRadixTree, and returns gathered completions.
  - POST /admin/bump_version : atomically advances policy_version (globally or per-worker) and
                               invalidates stale prefix entries on GRPO weight sync.
  - POST /admin/flush        : clears all prefix cache entries across all versions.
  - GET  /health             : returns worker loads, active policy_version, and router stats.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from router.policy import RoutingPolicy, RoutingRequest, make_policy
from router.radix import BlockHash, VersionedPrefixRadixTree, compute_block_hashes
from router.tracker import ActiveRequest, ActiveSlotTracker

_PASSTHROUGH_KEYS = ("stop", "top_p", "seed", "logprobs", "presence_penalty", "frequency_penalty")


class GRPORouterEngine:
    """Thread-safe coordinator wrapping RadixTree + ActiveSlotTracker + RoutingPolicy + HTTP dispatch."""

    def __init__(
        self,
        worker_urls: dict[str, str],
        policy: RoutingPolicy,
        kv_capacity_blocks: int = 4096,
        block_size: int = 16,
        timeout_s: float = 120.0,
        stream_workers: bool = False,
        require_token_ids: bool = False,
    ) -> None:
        if not worker_urls:
            raise ValueError("worker_urls must contain at least one worker")
        self.worker_urls = dict(worker_urls)
        self.policy = policy
        self.kv_capacity_blocks = kv_capacity_blocks
        self.block_size = block_size
        self.timeout_s = timeout_s
        self.stream_workers = stream_workers
        self.require_token_ids = require_token_ids

        self.radix = VersionedPrefixRadixTree()
        self.tracker = ActiveSlotTracker()
        self.policy_version = 1
        # Leaf-first bounded LRU per worker: maps (policy_version, prefix_tuple) -> None
        self._worker_lru: dict[str, OrderedDict[tuple[int, tuple[BlockHash, ...]], None]] = {}
        for wid in sorted(self.worker_urls):
            self.tracker.register_worker(wid, kv_capacity_blocks=kv_capacity_blocks, policy_version=1)
            self._worker_lru[wid] = OrderedDict()

        self._lock = threading.Lock()
        self._req_seq = 0
        self._pool = ThreadPoolExecutor(max_workers=max(4, len(worker_urls) * 4))
        self.stats = {
            "groups_routed": 0,
            "sub_requests": 0,
            "failed_requests": 0,
            "total_blocks": 0,
            "cached_blocks": 0,
        }

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def _insert_prefix_lru_locked(self, wid: str, pver: int, block_hashes: tuple[BlockHash, ...]) -> None:
        """Insert prefix into radix + bounded per-worker LRU (leaf-first eviction order)."""
        if not block_hashes:
            return
        self.radix.insert(wid, pver, block_hashes)
        lru = self._worker_lru[wid]
        # Touch deepest (leaf) blocks first, then root blocks LAST so root blocks stay newest (MRU)
        # and leaf blocks are evicted before shared roots.
        for k in range(len(block_hashes), 0, -1):
            key = (pver, block_hashes[:k])
            if key in lru:
                lru.move_to_end(key)
            else:
                lru[key] = None
        while len(lru) > self.kv_capacity_blocks:
            (ev_ver, ev_prefix), _ = lru.popitem(last=False)
            self.radix.evict_block_prefix(wid, ev_ver, ev_prefix)
            # Remove any descendant keys of ev_prefix from lru to keep LRU & radix strictly in sync
            plen = len(ev_prefix)
            stale_desc = [k for k in lru if k[0] == ev_ver and len(k[1]) > plen and k[1][:plen] == ev_prefix]
            for dk in stale_desc:
                del lru[dk]

    def bump_version(
        self,
        worker_ids: list[str] | None = None,
        new_version: int | None = None,
        reset_worker_cache: bool = False,
    ) -> int:
        """Atomically advance policy_version globally or for specific workers (rolling async weight sync)."""
        with self._lock:
            targets = list(self.worker_urls.keys()) if worker_ids is None else list(worker_ids)
            if not targets:
                raise ValueError("worker_ids must be non-empty when provided")
            unknown = [w for w in targets if w not in self.worker_urls]
            if unknown:
                raise ValueError(f"unknown worker_ids: {unknown}")
            target = new_version if new_version is not None else (self.policy_version + 1)
            if target <= 0:
                raise ValueError(f"policy_version must be > 0, got {target}")

            self.policy_version = max(self.policy_version, target)
            for wid in targets:
                self.tracker.set_worker_version(wid, target)
                self.radix.evict_worker(wid)
                self._worker_lru[wid].clear()
            min_ver = min(w.policy_version for w in self.tracker.snapshot().values())
            self.radix.invalidate_below(min_ver)

        if reset_worker_cache:
            for wid in targets:
                url = self.worker_urls[wid].rstrip("/") + "/reset_prefix_cache"
                try:
                    req = urllib.request.Request(url, data=b"", method="POST")
                    with urllib.request.urlopen(req, timeout=10.0):
                        pass
                except Exception:
                    pass
        return target

    def flush_all(self) -> None:
        with self._lock:
            self.radix.flush_all()
            for lru in self._worker_lru.values():
                lru.clear()

    def health(self) -> dict[str, Any]:
        with self._lock:
            snap = {
                wid: {
                    "url": self.worker_urls[wid],
                    "policy_version": w.policy_version,
                    "active_prefill_blocks": w.active_prefill_blocks,
                    "active_decode_blocks": w.active_decode_blocks,
                    "active_seqs": w.active_seqs,
                    "active_requests": w.active_requests,
                    "cached_lru_blocks": len(self._worker_lru[wid]),
                }
                for wid, w in self.tracker.snapshot().items()
            }
            hit_rate = self.stats["cached_blocks"] / self.stats["total_blocks"] if self.stats["total_blocks"] else 0.0
            return {
                "policy": self.policy.name,
                "policy_version": self.policy_version,
                "active_radix_versions": list(self.radix.active_versions),
                "prefix_hit_rate": round(hit_rate, 4),
                "stats": dict(self.stats),
                "workers": snap,
            }

    def route_group(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Route a GRPO prompt group (prompt / token_ids + n=G) to worker(s) and gather results."""
        if "prompt" not in payload and "token_ids" not in payload:
            raise ValueError("payload must include 'prompt' or 'token_ids'")
        n = int(payload.get("n", 8))
        if n <= 0:
            raise ValueError(f"'n' must be > 0, got {n}")

        token_ids = payload.get("token_ids")
        if token_ids is None:
            if self.require_token_ids:
                raise ValueError("'token_ids' is required when require_token_ids=True")
            prompt_str = str(payload["prompt"])
            # Fallback for lightweight mock tests; real vLLM callers should pass BPE token_ids
            token_ids = list(prompt_str.encode("utf-8"))
            worker_prompt: Any = prompt_str
        else:
            token_ids = [int(t) for t in token_ids]
            # Forward exact token_ids to vLLM /v1/completions so KV block boundaries match 1:1
            worker_prompt = token_ids

        block_hashes = compute_block_hashes(token_ids, block_size=self.block_size, drop_incomplete_tail=True)
        est_decode = payload.get("est_decode_tokens")
        use_stream = bool(payload.get("stream", self.stream_workers))

        t0 = time.perf_counter()
        admitted: list[tuple[str, str, int, int, int, int]] = []
        with self._lock:
            pver = int(payload.get("policy_version", self.policy_version))
            self._req_seq += 1
            gid = f"grp_{self._req_seq}"
            req = RoutingRequest(gid, gid, pver, block_hashes, len(token_ids), n, est_decode)
            decisions = self.policy.route(req, self.radix, self.tracker)
            for idx, d in enumerate(decisions):
                rid = f"{gid}_{idx}"
                self.tracker.admit(
                    ActiveRequest(
                        req_id=rid,
                        worker_id=d.worker_id,
                        policy_version=pver,
                        group_id=gid,
                        num_seqs=d.sub_group_size,
                        uncached_prefill_blocks=d.uncached_prefill_blocks,
                        cached_prefix_blocks=d.matched_blocks,
                    )
                )
                admitted.append((rid, d.worker_id, pver, d.sub_group_size, d.uncached_prefill_blocks, d.matched_blocks))

        def _call_worker(item: tuple[str, str, int, int, int, int]) -> dict[str, Any]:
            rid, wid, pver, sub_g, uncached_b, matched_b = item
            body: dict[str, Any] = {
                "model": payload.get("model", "allenai/OLMo-2-0425-1B"),
                "prompt": worker_prompt,
                "n": sub_g,
                "max_tokens": int(payload.get("max_tokens", 512)),
                "temperature": float(payload.get("temperature", 1.0)),
                "stream": use_stream,
            }
            for k in _PASSTHROUGH_KEYS:
                if k in payload:
                    body[k] = payload[k]

            url = self.worker_urls[wid].rstrip("/") + "/v1/completions"
            http_req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            ttft_s: float | None = None
            usage: dict[str, int] = {}
            try:
                if not use_stream:
                    with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
                        resp_json = json.loads(resp.read().decode("utf-8"))
                    ttft_s = time.perf_counter() - t0
                    choices = resp_json.get("choices", [])
                    usage = resp_json.get("usage", {})
                    with self._lock:
                        self.tracker.finish_prefill(rid)
                        if self.tracker.snapshot()[wid].policy_version == pver:
                            self._insert_prefix_lru_locked(wid, pver, block_hashes)
                        self.tracker.complete(rid)
                        self.stats["sub_requests"] += 1
                        self.stats["total_blocks"] += uncached_b + matched_b
                        self.stats["cached_blocks"] += matched_b
                    return {"worker_id": wid, "choices": choices, "ttft_s": ttft_s, "usage": usage}

                # SSE streaming path: live finish_prefill on first token + live advance_decode per block
                texts: dict[int, list[str]] = {}
                tok_counts: dict[int, int] = {}
                reported_blocks = 0
                prefill_finished = False
                with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        if not prefill_finished:
                            prefill_finished = True
                            ttft_s = time.perf_counter() - t0
                            with self._lock:
                                self.tracker.finish_prefill(rid)
                                if self.tracker.snapshot()[wid].policy_version == pver:
                                    self._insert_prefix_lru_locked(wid, pver, block_hashes)
                        if "usage" in chunk and isinstance(chunk["usage"], dict):
                            usage = chunk["usage"]
                        for ch in chunk.get("choices", []):
                            idx_c = int(ch.get("index", 0))
                            txt = ch.get("text", "")
                            texts.setdefault(idx_c, []).append(txt)
                            if txt:
                                tok_counts[idx_c] = tok_counts.get(idx_c, 0) + 1
                        cur_blocks = sum(c // self.block_size for c in tok_counts.values())
                        if cur_blocks > reported_blocks:
                            with self._lock:
                                self.tracker.advance_decode(rid, cur_blocks - reported_blocks)
                            reported_blocks = cur_blocks

                choices = [{"index": i, "text": "".join(texts[i])} for i in sorted(texts)]
                with self._lock:
                    if not prefill_finished:
                        self.tracker.finish_prefill(rid)
                        if self.tracker.snapshot()[wid].policy_version == pver:
                            self._insert_prefix_lru_locked(wid, pver, block_hashes)
                    self.tracker.complete(rid)
                    self.stats["sub_requests"] += 1
                    self.stats["total_blocks"] += uncached_b + matched_b
                    self.stats["cached_blocks"] += matched_b
                return {"worker_id": wid, "choices": choices, "ttft_s": ttft_s, "usage": usage}
            except Exception:
                with self._lock:
                    self.tracker.complete(rid)
                    self.stats["failed_requests"] += 1
                raise

        if len(admitted) == 1:
            part_results = [_call_worker(admitted[0])]
        else:
            futs = [self._pool.submit(_call_worker, item) for item in admitted]
            part_results = [f.result() for f in futs]

        with self._lock:
            self.stats["groups_routed"] += 1

        choices = []
        workers_used = []
        ttfts = []
        for pr in part_results:
            workers_used.append(pr["worker_id"])
            choices.extend(pr["choices"])
            if pr["ttft_s"] is not None:
                ttfts.append(pr["ttft_s"])
        return {
            "group_id": gid,
            "policy": self.policy.name,
            "policy_version": pver,
            "workers_used": workers_used,
            "latency_s": round(time.perf_counter() - t0, 4),
            "ttft_s": round(max(ttfts), 4) if ttfts else None,
            "choices": choices,
        }


def make_http_server(engine: GRPORouterEngine, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n == 0:
                return {}
            try:
                return json.loads(self.rfile.read(n).decode("utf-8"))
            except json.JSONDecodeError as e:
                raise ValueError(f"malformed JSON: {e}") from e

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, engine.health())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/v1/rollout_group":
                    self._send_json(200, engine.route_group(body))
                elif self.path == "/admin/bump_version":
                    ver = engine.bump_version(
                        body.get("worker_ids"),
                        body.get("policy_version"),
                        bool(body.get("reset_worker_cache", False)),
                    )
                    self._send_json(200, {"policy_version": ver})
                elif self.path == "/admin/flush":
                    engine.flush_all()
                    self._send_json(200, {"flushed": True})
                else:
                    self._send_json(404, {"error": "not found"})
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
            except RuntimeError as e:
                self._send_json(503, {"error": str(e)})
            except (urllib.error.URLError, TimeoutError) as e:
                self._send_json(502, {"error": f"worker error: {e}"})
            except Exception as e:
                self._send_json(500, {"error": f"internal error: {e}"})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", required=True, help="Comma-separated worker URLs")
    ap.add_argument("--policy", default="kv_balanced", choices=["rr_rollout", "rr_group", "least_loaded", "pure_prefix", "kv_balanced"])
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--allow-split", action="store_true")
    ap.add_argument("--stream", action="store_true", help="Stream SSE from vLLM workers for live TTFT & decode tracking")
    ap.add_argument("--kv-capacity-blocks", type=int, default=4096)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    urls = {f"w{i}": u.strip() for i, u in enumerate(a.workers.split(",")) if u.strip()}
    engine = GRPORouterEngine(
        urls,
        make_policy(a.policy, alpha=a.alpha, allow_split=a.allow_split),
        kv_capacity_blocks=a.kv_capacity_blocks,
        stream_workers=a.stream,
    )
    srv = make_http_server(engine, a.host, a.port)
    print(f"tiny-dynamo-grpo listening on http://{a.host}:{a.port} policy={engine.policy.name} stream={a.stream}", flush=True)
    try:
        srv.serve_forever()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
