"""Lightweight live HTTP router for multi-worker GRPO rollout clusters (stdlib-only, ~180 LOC).

Exposes:
  - POST /v1/rollout_group   : routes (prompt, token_ids, n=G, max_tokens, ...) to worker(s) using the
                               configured Dynamo-style policy, forwards to vLLM/SGLang /v1/completions,
                               updates ActiveSlotTracker & VersionedPrefixRadixTree, returns completions.
  - POST /admin/bump_version : increments policy_version (or sets explicit version) and invalidates stale
                               prefix entries in the VersionedPrefixRadixTree on GRPO weight sync.
  - POST /admin/flush        : clears all prefix cache entries across all versions.
  - GET  /health             : returns worker loads, active policy_version, and router stats.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from router.policy import RoutingPolicy, RoutingRequest, make_policy
from router.radix import VersionedPrefixRadixTree, compute_block_hashes
from router.tracker import ActiveRequest, ActiveSlotTracker


class GRPORouterEngine:
    """Thread-safe coordinator wrapping RadixTree + ActiveSlotTracker + RoutingPolicy + HTTP dispatch."""

    def __init__(
        self,
        worker_urls: dict[str, str],
        policy: RoutingPolicy,
        kv_capacity_blocks: int = 4096,
        block_size: int = 16,
        timeout_s: float = 120.0,
    ) -> None:
        self.worker_urls = dict(worker_urls)
        self.policy = policy
        self.block_size = block_size
        self.timeout_s = timeout_s

        self.radix = VersionedPrefixRadixTree()
        self.tracker = ActiveSlotTracker()
        self.policy_version = 1
        for wid in sorted(self.worker_urls):
            self.tracker.register_worker(wid, kv_capacity_blocks=kv_capacity_blocks, policy_version=1)

        self._lock = threading.Lock()
        self._req_seq = 0
        self._pool = ThreadPoolExecutor(max_workers=max(4, len(worker_urls) * 4))
        self.stats = {"groups_routed": 0, "sub_requests": 0, "total_blocks": 0, "cached_blocks": 0}

    def bump_version(self, worker_ids: list[str] | None = None, new_version: int | None = None) -> int:
        """Advance policy_version globally or for specific workers (rolling async weight sync)."""
        with self._lock:
            target = new_version if new_version is not None else (self.policy_version + 1)
            self.policy_version = max(self.policy_version, target)
            targets = worker_ids if worker_ids is not None else list(self.worker_urls.keys())
            for wid in targets:
                self.tracker.set_worker_version(wid, target)
                self.radix.evict_worker(wid)
            # Prune versions older than the minimum active worker version
            min_ver = min(w.policy_version for w in self.tracker.snapshot().values())
            self.radix.invalidate_below(min_ver)
            return target

    def flush_all(self) -> None:
        with self._lock:
            self.radix.flush_all()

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
        """Route a GRPO prompt group (prompt + optional token_ids + n=G) to worker(s) and gather results."""
        prompt = payload["prompt"]
        n = int(payload.get("n", 8))
        token_ids = payload.get("token_ids")
        if token_ids is None:
            # Lightweight deterministic fallback when caller omits pre-tokenized IDs
            token_ids = [b for b in prompt.encode("utf-8")]
        block_hashes = compute_block_hashes(token_ids, block_size=self.block_size, drop_incomplete_tail=True)
        est_decode = payload.get("est_decode_tokens")

        t0 = time.perf_counter()
        admitted: list[tuple[str, str, int, int, int, int]] = []  # (rid, wid, pver, sub_g, uncached, matched)
        with self._lock:
            pver = int(payload.get("policy_version", self.policy_version))
            self._req_seq += 1
            gid = f"grp_{self._req_seq}"
            req = RoutingRequest(gid, gid, pver, block_hashes, len(token_ids), n, est_decode)
            decisions = self.policy.route(req, self.radix, self.tracker)
            self.stats["groups_routed"] += 1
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
                self.stats["sub_requests"] += 1
                self.stats["total_blocks"] += d.uncached_prefill_blocks + d.matched_blocks
                self.stats["cached_blocks"] += d.matched_blocks
                admitted.append((rid, d.worker_id, pver, d.sub_group_size, d.uncached_prefill_blocks, d.matched_blocks))

        def _call_worker(item: tuple[str, str, int, int, int, int]) -> dict[str, Any]:
            rid, wid, pver, sub_g, _, _ = item
            body = {
                "model": payload.get("model", "allenai/OLMo-2-0425-1B"),
                "prompt": prompt,
                "n": sub_g,
                "max_tokens": int(payload.get("max_tokens", 512)),
                "temperature": float(payload.get("temperature", 1.0)),
            }
            if "stop" in payload:
                body["stop"] = payload["stop"]
            url = self.worker_urls[wid].rstrip("/") + "/v1/completions"
            http_req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
                with self._lock:
                    self.tracker.finish_prefill(rid)
                    # Only cache prefix if worker is still on the same policy version
                    cur_ver = self.tracker.snapshot()[wid].policy_version
                    if cur_ver == pver:
                        self.radix.insert(wid, pver, block_hashes)
                    self.tracker.complete(rid)
                return {"worker_id": wid, "choices": resp_json.get("choices", [])}
            except Exception:
                with self._lock:
                    self.tracker.complete(rid)
                raise

        if len(admitted) == 1:
            part_results = [_call_worker(admitted[0])]
        else:
            futs = [self._pool.submit(_call_worker, item) for item in admitted]
            part_results = [f.result() for f in futs]

        choices = []
        workers_used = []
        for pr in part_results:
            workers_used.append(pr["worker_id"])
            choices.extend(pr["choices"])
        return {
            "group_id": gid,
            "policy": self.policy.name,
            "workers_used": workers_used,
            "latency_s": round(time.perf_counter() - t0, 4),
            "choices": choices,
        }


def make_http_server(engine: GRPORouterEngine, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet by default

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, engine.health())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            body = self._read_json()
            if self.path == "/v1/rollout_group":
                self._send_json(200, engine.route_group(body))
            elif self.path == "/admin/bump_version":
                ver = engine.bump_version(body.get("worker_ids"), body.get("policy_version"))
                self._send_json(200, {"policy_version": ver})
            elif self.path == "/admin/flush":
                engine.flush_all()
                self._send_json(200, {"flushed": True})
            else:
                self._send_json(404, {"error": "not found"})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", required=True, help="Comma-separated worker URLs, e.g. http://127.0.0.1:8001,http://127.0.0.1:8002")
    ap.add_argument("--policy", default="kv_balanced", choices=["rr_rollout", "rr_group", "least_loaded", "pure_prefix", "kv_balanced"])
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--allow-split", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    urls = {f"w{i}": u.strip() for i, u in enumerate(a.workers.split(",")) if u.strip()}
    engine = GRPORouterEngine(urls, make_policy(a.policy, alpha=a.alpha, allow_split=a.allow_split))
    srv = make_http_server(engine, a.host, a.port)
    print(f"grpo-router listening on http://{a.host}:{a.port} policy={engine.policy.name} workers={urls}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
