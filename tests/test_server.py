"""End-to-end live HTTP tests for router/server.py using local mock vLLM workers (zero GPU)."""
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from router.policy import make_policy
from router.server import GRPORouterEngine, make_http_server


def _start_mock_worker(worker_label: str):
    calls = []

    class MockVLLM(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            calls.append(body)
            g = int(body.get("n", 1))
            resp = {"choices": [{"text": f"{worker_label}_sample_{i}"} for i in range(g)]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockVLLM)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", calls


def _post(url: str, body: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def test_live_http_routing_prefix_hit_and_version_bump():
    s0, u0, c0 = _start_mock_worker("w0")
    s1, u1, c1 = _start_mock_worker("w1")
    engine = GRPORouterEngine({"w0": u0, "w1": u1}, make_policy("kv_balanced", alpha=1.0))
    rsrv = make_http_server(engine, "127.0.0.1", 0)
    rport = rsrv.server_address[1]
    rt = threading.Thread(target=rsrv.serve_forever, daemon=True)
    rt.start()
    base = f"http://127.0.0.1:{rport}"

    try:
        toks = list(range(64))  # 4 blocks
        # First request: cold cache -> lands on w0 deterministically
        r1 = _post(f"{base}/v1/rollout_group", {"prompt": "hello", "token_ids": toks, "n": 4})
        assert len(r1["choices"]) == 4
        assert r1["workers_used"] == ["w0"]

        # Second request with identical prefix: w0 now has 4 cached blocks -> routes to w0 with 100% hit!
        r2 = _post(f"{base}/v1/rollout_group", {"prompt": "hello", "token_ids": toks, "n": 4})
        assert r2["workers_used"] == ["w0"]
        h = _get(f"{base}/health")
        assert h["prefix_hit_rate"] == 0.5  # 0/4 on req1 + 4/4 on req2 = 4/8
        assert h["workers"]["w0"]["active_requests"] == 0

        # Bump policy version (simulating GRPO weight update) -> invalidates v1 radix entries
        bv = _post(f"{base}/admin/bump_version", {})
        assert bv["policy_version"] == 2
        h2 = _get(f"{base}/health")
        assert h2["active_radix_versions"] == []
    finally:
        rsrv.shutdown()
        s0.shutdown()
        s1.shutdown()
