"""End-to-end live HTTP tests for router/server.py using local mock vLLM workers (zero GPU)."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from router.policy import make_policy
from router.server import GRPORouterEngine, make_http_server


def _start_mock_worker(worker_label: str, fail: bool = False):
    calls = []

    class MockVLLM(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            calls.append(body)
            if fail:
                self.send_response(500)
                self.end_headers()
                return
            g = int(body.get("n", 1))
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                # Emit 20 token chunks per sequence so advance_decode crosses block_size=16
                for step in range(20):
                    for i in range(g):
                        chunk = {"choices": [{"index": i, "text": f"t{step} "}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    if step == 17:
                        time.sleep(0.02)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                resp = {"choices": [{"index": i, "text": f"{worker_label}_sample_{i}"} for i in range(g)]}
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
    threading.Thread(target=rsrv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{rport}"

    try:
        toks = list(range(64))  # 4 blocks
        r1 = _post(f"{base}/v1/rollout_group", {"prompt": "hello", "token_ids": toks, "n": 4})
        assert len(r1["choices"]) == 4
        assert r1["workers_used"] == ["w0"]
        # Exact token_ids must be forwarded directly to vLLM, not re-tokenized string
        assert c0[-1]["prompt"] == toks

        r2 = _post(f"{base}/v1/rollout_group", {"prompt": "hello", "token_ids": toks, "n": 4})
        assert r2["workers_used"] == ["w0"]
        h = _get(f"{base}/health")
        assert h["prefix_hit_rate"] == 0.5
        assert h["workers"]["w0"]["active_requests"] == 0

        # Invalid bump_version must return HTTP 400 and NOT mutate policy_version
        try:
            _post(f"{base}/admin/bump_version", {"worker_ids": ["nonexistent"]})
            assert False, "expected HTTP 400"
        except urllib.error.HTTPError as e:
            assert e.code == 400
        assert _get(f"{base}/health")["policy_version"] == 1

        # Valid bump_version -> invalidates v1 radix entries
        bv = _post(f"{base}/admin/bump_version", {})
        assert bv["policy_version"] == 2
        assert _get(f"{base}/health")["active_radix_versions"] == []
    finally:
        rsrv.shutdown()
        engine.close()
        s0.shutdown()
        s1.shutdown()


def test_live_sse_streaming_updates_decode_blocks_and_worker_error_releases_slots():
    s0, u0, _ = _start_mock_worker("w0", fail=False)
    s_bad, u_bad, _ = _start_mock_worker("w_bad", fail=True)
    engine = GRPORouterEngine({"w0": u0}, make_policy("kv_balanced", alpha=1.0), stream_workers=True)
    rsrv = make_http_server(engine, "127.0.0.1", 0)
    rport = rsrv.server_address[1]
    threading.Thread(target=rsrv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{rport}"

    bad_engine = GRPORouterEngine({"w0": u_bad}, make_policy("kv_balanced", alpha=1.0))
    bad_srv = make_http_server(bad_engine, "127.0.0.1", 0)
    bport = bad_srv.server_address[1]
    threading.Thread(target=bad_srv.serve_forever, daemon=True).start()

    try:
        # SSE streaming path completes cleanly and reports TTFT
        res = _post(f"{base}/v1/rollout_group", {"token_ids": list(range(64)), "n": 2, "stream": True})
        assert len(res["choices"]) == 2
        assert res["ttft_s"] is not None and res["ttft_s"] >= 0.0
        assert _get(f"{base}/health")["workers"]["w0"]["active_decode_blocks"] == 0

        # Failing worker returns 502 and releases tracker slots cleanly
        try:
            _post(f"http://127.0.0.1:{bport}/v1/rollout_group", {"token_ids": list(range(32)), "n": 2})
            assert False, "expected HTTP 502"
        except urllib.error.HTTPError as e:
            assert e.code == 502
        bh = _get(f"http://127.0.0.1:{bport}/health")
        assert bh["workers"]["w0"]["active_requests"] == 0
        assert bh["stats"]["failed_requests"] == 1
    finally:
        rsrv.shutdown()
        bad_srv.shutdown()
        engine.close()
        bad_engine.close()
        s0.shutdown()
        s_bad.shutdown()
