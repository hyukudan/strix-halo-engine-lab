#!/usr/bin/env python3
"""Host tests for strix-bench-web (PR-1: runner, store, API, suite, serve_bench hooks).

Uses a local loopback fake SSE server; stdlib Python only, no engine, no GPU.
"""

from __future__ import annotations

import copy
import csv
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import serve_bench as sb  # noqa: E402
from tools.bench.web import runner as web_runner  # noqa: E402
from tools.bench.web import server as web_server  # noqa: E402
from tools.bench.web import store as web_store  # noqa: E402


class FakeSSEServer:
    """Configurable local OpenAI-compatible SSE server for deterministic tests."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak_in_flight = 0
        self.requests: list[dict] = []
        self.auth_headers: list[str | None] = []
        self.mode = "normal"
        self.chunk_delay_s = 0.0
        self.num_chunks = 10
        self.prompt_tokens = 200
        self.completion_tokens = 64
        self.cached_tokens = 0
        self.prefill_ms: float | None = 50.0
        self.decode_ms: float | None = 200.0
        self.queue_ms: float | None = 5.0
        self.concurrency_barrier: threading.Barrier | None = None
        self.first_request_done = threading.Event()
        self.hold_second_request = threading.Event()
        self.second_request_started = threading.Event()

        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002, A003
                return

            def do_GET(self):  # noqa: N802
                if self.path == "/health":
                    body = json.dumps({"ok": True, "release": {"git_sha": "deadbeef01"}}).encode()
                elif self.path == "/api/status":
                    body = json.dumps({"profile": "fast", "context_tokens": 16384, "slots_total": 8}).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req_body = json.loads(raw.decode("utf-8"))
                auth = self.headers.get("Authorization")

                with parent.lock:
                    req_index = len(parent.requests)
                    parent.requests.append(req_body)
                    parent.auth_headers.append(auth)
                    parent.in_flight += 1
                    if parent.in_flight > parent.peak_in_flight:
                        parent.peak_in_flight = parent.in_flight

                try:
                    barrier = parent.concurrency_barrier
                    if barrier is not None:
                        try:
                            barrier.wait(timeout=5.0)
                        except threading.BrokenBarrierError:
                            pass

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    cached = parent.cached_tokens
                    if parent.mode == "multi_turn_cache":
                        # First turn has 0 cached tokens; subsequent turns reuse cache.
                        messages = req_body.get("messages") or []
                        cached = 0 if len(messages) <= 1 else 128

                    completion = parent.completion_tokens
                    if parent.mode == "short":
                        completion = max(1, int(req_body.get("max_tokens", 64)) // 4)

                    if parent.mode == "cancel_after_first" and req_index >= 1:
                        parent.second_request_started.set()
                        # Stream slowly until client disconnects or hold event is released.
                        for i in range(200):
                            if parent.hold_second_request.is_set():
                                break
                            chunk = {"choices": [{"delta": {"content": f"t{i} "}, "index": 0}]}
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                            self.wfile.flush()
                            time.sleep(0.05)
                        return

                    for i in range(parent.num_chunks):
                        if parent.chunk_delay_s > 0:
                            time.sleep(parent.chunk_delay_s)
                        chunk = {"choices": [{"delta": {"content": f"w{i} "}, "index": 0}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()

                    strix_receipt = {
                        "mtp_proposed": 16,
                        "mtp_accepted": 12,
                        "token_ids": list(range(1, completion + 1)),
                    }
                    if parent.prefill_ms is not None:
                        strix_receipt["prefill_ms"] = parent.prefill_ms
                    if parent.decode_ms is not None:
                        strix_receipt["decode_ms"] = parent.decode_ms
                    if parent.queue_ms is not None:
                        strix_receipt["queue_ms"] = parent.queue_ms

                    final_chunk = {
                        "choices": [{"delta": {}, "finish_reason": "length", "index": 0}],
                        "usage": {
                            "prompt_tokens": parent.prompt_tokens,
                            "completion_tokens": completion,
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
                        "strix": strix_receipt,
                    }
                    self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

                    if parent.mode == "cancel_after_first" and req_index == 0:
                        parent.first_request_done.set()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with parent.lock:
                        parent.in_flight -= 1
                    self.close_connection = True

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.hold_second_request.set()
        self.httpd.shutdown()
        self.httpd.server_close()


def _http_request(
    port: int,
    method: str,
    path: str,
    *,
    token: str | None = None,
    host: str | None = None,
    origin: str | None = None,
    body: dict | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers: dict[str, str] = {}
    if host is not None:
        headers["Host"] = host
    else:
        headers["Host"] = f"127.0.0.1:{port}"
    if origin is not None:
        headers["Origin"] = origin
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    payload = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


class BenchWebTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.runs_dir = Path(self.tempdir.name) / "runs"
        self.fake = FakeSSEServer()
        self.fake.start()
        self.token = "test-session-token-123456"
        self.server = web_server.create_server(
            host="127.0.0.1",
            port=0,
            runs_dir=self.runs_dir,
            target_url=self.fake.url,
            token=self.token,
        )
        self.port = self.server.server_address[1]
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.fake.stop()
        self.tempdir.cleanup()

    def _wait_run_done(self, run_id: str, timeout: float = 10.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status, _, data = _http_request(self.port, "GET", f"/v1/bench/runs/{run_id}", token=self.token)
            if status == 200:
                detail = json.loads(data)
                if detail.get("status") != "running":
                    return detail
            time.sleep(0.02)
        self.fail(f"run {run_id} did not finish within {timeout}s")

    def test_exact_metrics_and_p95_threshold(self) -> None:
        # Known timings: 200 prompt tokens, 0 cached, prefill_ms=50 -> 4000 tok/s
        # 64 completion tokens, decode_ms=200 -> (64 - 1) / 0.2 = 315.0 tok/s, tpot_ms = 200 / 63
        # total_ms = 250 -> effective_tok_s = 64 / 0.25 = 256.0 tok/s
        event = {
            "arrival": 10.0,
            "token_times": [10.05, 10.25],
            "finished": 10.25,
            "prompt_tokens": 200,
            "cached_tokens": 0,
            "tokens": 64,
            "strix": {"prefill_ms": 50.0, "decode_ms": 200.0, "queue_ms": 5.0},
            "error": None,
        }
        m = web_runner.compute_sample_metrics(event, max_tokens=64, allow_cached=False, min_completion_ratio=0.5)
        self.assertTrue(m["valid"])
        self.assertIsNone(m["invalid_reason"])
        self.assertAlmostEqual(m["prefill_tok_s"], 4000.0, places=6)
        self.assertAlmostEqual(m["decode_tok_s"], 315.0, places=6)
        self.assertAlmostEqual(m["effective_tok_s"], 256.0, places=6)
        self.assertAlmostEqual(m["tpot_ms"], 200.0 / 63.0, places=6)

        # Emission trace precedence: 5 tokens in 3 publications (first pub = 1 tok, next 4 toks over 0.1s -> 40 tok/s)
        ev_trace = {
            "arrival": 0.0,
            "token_times": [0.02, 0.12],
            "finished": 0.12,
            "prompt_tokens": 100,
            "cached_tokens": 0,
            "tokens": 5,
            "emission_trace_valid": True,
            "emission_times_ns": [1_000_000_000, 1_050_000_000, 1_100_000_000],
            "emission_counts": [1, 2, 2],
            "error": None,
        }
        mt = web_runner.compute_sample_metrics(ev_trace, max_tokens=8, allow_cached=False, min_completion_ratio=0.5)
        self.assertTrue(mt["valid"])
        self.assertAlmostEqual(mt["decode_tok_s"], 40.0, places=6)
        self.assertAlmostEqual(mt["tpot_ms"], 25.0, places=6)

        # p95 is None for n < 100 and populated for n >= 100.
        samples_99 = [
            {"arm": "A", "workload": "code", "c": 1, "warmup": False, "valid": True, "decode_tok_s": float(i + 1)}
            for i in range(99)
        ]
        summary_99 = web_runner.summarize_samples(samples_99)
        self.assertEqual(len(summary_99), 1)
        self.assertEqual(summary_99[0]["n"], 99)
        self.assertIsNone(summary_99[0]["p95"])

        samples_100 = samples_99 + [
            {"arm": "A", "workload": "code", "c": 1, "warmup": False, "valid": True, "decode_tok_s": 100.0}
        ]
        summary_100 = web_runner.summarize_samples(samples_100)
        self.assertEqual(summary_100[0]["n"], 100)
        self.assertIsNotNone(summary_100[0]["p95"])
        self.assertAlmostEqual(summary_100[0]["p95"], 95.05, places=6)

    def test_genuine_c8_concurrency(self) -> None:
        self.fake.concurrency_barrier = threading.Barrier(8)
        status, _, data = _http_request(
            self.port,
            "POST",
            "/v1/bench/run",
            token=self.token,
            body={"workloads": ["code"], "passes": 1, "warmup": 0, "concurrency": [8], "max_tokens": 64},
        )
        self.assertEqual(status, 202)
        run_id = json.loads(data)["id"]
        detail = self._wait_run_done(run_id)
        self.assertEqual(detail["status"], "done")
        self.assertEqual(self.fake.peak_in_flight, 8)
        self.assertEqual(len(detail["samples"]), 8)
        self.assertTrue(all(s["valid"] for s in detail["samples"]))

    def test_cached_and_short_sample_invalidation(self) -> None:
        # 1. Cached tokens > 0 on 'code' -> invalidated
        self.fake.cached_tokens = 32
        status, _, data = _http_request(
            self.port,
            "POST",
            "/v1/bench/run",
            token=self.token,
            body={"workloads": ["code"], "passes": 1, "concurrency": [1], "max_tokens": 64},
        )
        self.assertEqual(status, 202)
        detail = self._wait_run_done(json.loads(data)["id"])
        self.assertEqual(len(detail["samples"]), 1)
        self.assertFalse(detail["samples"][0]["valid"])
        self.assertIn("cached_tokens", detail["samples"][0]["invalid_reason"])

        # 2. Cached tokens > 0 on 'multi_turn' -> valid!
        self.fake.cached_tokens = 0
        self.fake.mode = "multi_turn_cache"
        status, _, data = _http_request(
            self.port,
            "POST",
            "/v1/bench/run",
            token=self.token,
            body={"workloads": ["multi_turn"], "passes": 1, "concurrency": [1], "max_tokens": 64},
        )
        self.assertEqual(status, 202)
        detail = self._wait_run_done(json.loads(data)["id"])
        self.assertEqual(len(detail["samples"]), 4)
        self.assertTrue(all(s["valid"] for s in detail["samples"]))
        self.assertEqual(detail["samples"][0]["cached_tokens"], 0)
        self.assertGreater(detail["samples"][1]["cached_tokens"], 0)

        # 3. Short completion (< max_tokens / 2) -> invalidated
        self.fake.mode = "short"
        status, _, data = _http_request(
            self.port,
            "POST",
            "/v1/bench/run",
            token=self.token,
            body={"workloads": ["prose"], "passes": 1, "concurrency": [1], "max_tokens": 64},
        )
        self.assertEqual(status, 202)
        detail = self._wait_run_done(json.loads(data)["id"])
        self.assertEqual(len(detail["samples"]), 1)
        self.assertFalse(detail["samples"][0]["valid"])
        self.assertIn("short_completion", detail["samples"][0]["invalid_reason"])

    def test_cancel_preserves_partial_and_conflict_409(self) -> None:
        self.fake.mode = "cancel_after_first"
        status, _, data = _http_request(
            self.port,
            "POST",
            "/v1/bench/run",
            token=self.token,
            body={"workloads": ["code"], "passes": 3, "concurrency": [1], "max_tokens": 64},
        )
        self.assertEqual(status, 202)
        run_id = json.loads(data)["id"]

        self.assertTrue(self.fake.first_request_done.wait(timeout=5.0))
        self.assertTrue(self.fake.second_request_started.wait(timeout=5.0))

        # Second concurrent run must return 409 Conflict.
        status_conflict, _, _ = _http_request(
            self.port,
            "POST",
            "/v1/bench/run",
            token=self.token,
            body={"workloads": ["code"], "passes": 1, "concurrency": [1], "max_tokens": 64},
        )
        self.assertEqual(status_conflict, 409)

        # Cancel active run.
        status_cancel, _, _ = _http_request(
            self.port, "POST", f"/v1/bench/runs/{run_id}/cancel", token=self.token
        )
        self.assertEqual(status_cancel, 200)

        detail = self._wait_run_done(run_id, timeout=5.0)
        self.assertEqual(detail["status"], "cancelled")
        # First pass sample must be preserved on disk.
        self.assertGreaterEqual(len(detail["samples"]), 1)
        self.assertTrue(detail["samples"][0]["valid"])
        self.assertTrue(len(detail["summary"]) > 0)

    def test_security_origin_host_token_and_path_traversal(self) -> None:
        # Missing token -> 403
        status, _, _ = _http_request(self.port, "GET", "/v1/bench/suites", token=None)
        self.assertEqual(status, 403)

        # Wrong token -> 403
        status, _, _ = _http_request(self.port, "GET", "/v1/bench/suites", token="wrong-token")
        self.assertEqual(status, 403)

        # Bad Origin -> 403 and no CORS allow header
        status, headers, _ = _http_request(
            self.port, "GET", "/v1/bench/suites", token=self.token, origin="https://evil.example"
        )
        self.assertEqual(status, 403)
        self.assertNotIn("access-control-allow-origin", headers)

        # Bad Host -> 403
        status, _, _ = _http_request(
            self.port, "GET", "/v1/bench/suites", token=self.token, host="evil.example:8099"
        )
        self.assertEqual(status, 403)

        # Good loopback Origin -> 200 with exact CORS echo
        status, headers, _ = _http_request(
            self.port, "GET", "/v1/bench/suites", token=self.token, origin="http://127.0.0.1:8080"
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("access-control-allow-origin"), "http://127.0.0.1:8080")

        # Path traversal run IDs rejected via HTTP and store
        for bad_path in (
            "/v1/bench/runs/../secret",
            "/v1/bench/runs/%2e%2e%2fsecret",
            "/v1/bench/runs/..%5csecret",
        ):
            status, _, _ = _http_request(self.port, "GET", bad_path, token=self.token)
            self.assertEqual(status, 400, f"expected 400 for {bad_path}, got {status}")

        for bad_id in ("../escape", "..", "a/b", "a\\b", "CON", "nul.txt", ""):
            with self.assertRaises(ValueError):
                web_store.validate_run_id(bad_id)

    def test_api_key_never_persisted_and_suite_sha_changes(self) -> None:
        secret_key = "sk-super-secret-do-not-persist-987654"
        with mock.patch.dict(os.environ, {"STRIX_API_KEY": secret_key}):
            status, _, data = _http_request(
                self.port,
                "POST",
                "/v1/bench/run",
                token=self.token,
                body={
                    "workloads": ["code"],
                    "passes": 1,
                    "concurrency": [1],
                    "max_tokens": 64,
                    "arms": [{"name": "A", "url": self.fake.url, "api_key": secret_key}],
                },
            )
            self.assertEqual(status, 202)
            run_id = json.loads(data)["id"]
            detail = self._wait_run_done(run_id)
            self.assertEqual(detail["status"], "done")

        # Fake server MUST have received the Authorization header.
        self.assertTrue(any(h == f"Bearer {secret_key}" for h in self.fake.auth_headers))

        # Secret must NOT appear in any file under runs_dir or in JSON/CSV exports.
        for file_path in self.runs_dir.rglob("*"):
            if file_path.is_file():
                content = file_path.read_text(encoding="utf-8", errors="replace")
                self.assertNotIn(secret_key, content, f"secret leaked in {file_path}")
        _, _, export_json = _http_request(
            self.port, "GET", f"/v1/bench/runs/{run_id}/export?format=json", token=self.token
        )
        _, _, export_csv = _http_request(
            self.port, "GET", f"/v1/bench/runs/{run_id}/export?format=csv", token=self.token
        )
        self.assertNotIn(secret_key, export_json.decode("utf-8"))
        self.assertNotIn(secret_key, export_csv.decode("utf-8"))

        # Changing any prompt changes suite SHA-256.
        suite_orig, sha_orig = web_runner.load_suite()
        suite_mod = copy.deepcopy(suite_orig)
        suite_mod["workloads"][0]["prompt"] += " Extra sentence."
        sha_mod = web_runner.suite_sha256(suite_mod)
        self.assertNotEqual(sha_orig, sha_mod)

    def test_sse_events_label_patch_csv_sanitization_and_delete(self) -> None:
        status, _, data = _http_request(
            self.port,
            "POST",
            "/v1/bench/run",
            token=self.token,
            body={
                "workloads": ["code"],
                "passes": 1,
                "concurrency": [1],
                "max_tokens": 64,
                "name": "=CMD|' /C calc'!A0",
                "tags": ["+tag,with,comma", "@mention"],
                "notes": '-quoted "note", line',
            },
        )
        self.assertEqual(status, 202)
        run_id = json.loads(data)["id"]

        # Stream SSE events until done.
        status_ev, headers_ev, ev_body = _http_request(
            self.port, "GET", f"/v1/bench/runs/{run_id}/events", token=self.token
        )
        self.assertEqual(status_ev, 200)
        self.assertIn("text/event-stream", headers_ev.get("content-type", ""))
        ev_text = ev_body.decode("utf-8")
        self.assertIn("event: sample", ev_text)
        self.assertIn("event: summary", ev_text)
        self.assertIn("event: done", ev_text)

        # Export CSV and verify formula-injection neutralization + comma/quote escaping.
        status_csv, headers_csv, csv_bytes = _http_request(
            self.port, "GET", f"/v1/bench/runs/{run_id}/export?format=csv", token=self.token
        )
        self.assertEqual(status_csv, 200)
        self.assertIn("text/csv", headers_csv.get("content-type", ""))
        rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))
        self.assertGreaterEqual(len(rows), 2)
        header = rows[0]
        row = rows[1]
        by_col = dict(zip(header, row))
        self.assertEqual(by_col["run_name"], "'=CMD|' /C calc'!A0")
        self.assertEqual(by_col["run_tags"], "'+tag,with,comma;@mention")
        self.assertEqual(by_col["run_notes"], '\'-quoted "note", line')

        # PATCH label updates label.json.
        status_patch, _, patch_data = _http_request(
            self.port,
            "PATCH",
            f"/v1/bench/runs/{run_id}",
            token=self.token,
            body={"name": "clean-baseline", "tags": ["v1"], "notes": "verified"},
        )
        self.assertEqual(status_patch, 200)
        self.assertEqual(json.loads(patch_data)["label"]["name"], "clean-baseline")

        # List runs includes the run.
        status_list, _, list_data = _http_request(self.port, "GET", "/v1/bench/runs", token=self.token)
        self.assertEqual(status_list, 200)
        run_ids = [r["id"] for r in json.loads(list_data)["runs"]]
        self.assertIn(run_id, run_ids)

        # DELETE removes the run.
        status_del, _, _ = _http_request(self.port, "DELETE", f"/v1/bench/runs/{run_id}", token=self.token)
        self.assertEqual(status_del, 200)
        status_after, _, _ = _http_request(self.port, "GET", f"/v1/bench/runs/{run_id}", token=self.token)
        self.assertEqual(status_after, 404)

    def test_serve_bench_hooks_cancel_and_receipt(self) -> None:
        lines = [b"data: first\n", b"data: second\n", b"data: third\n"]
        seen = []
        for payload in sb.sse_data(iter(lines), is_cancelled=lambda: len(seen) >= 1):
            seen.append(payload)
        self.assertEqual(seen, [b"first"])

        event = sb.stream_request(
            self.fake.url + "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "stream": True},
            timeout=5,
            api_key="explicit-hook-key",
        )
        self.assertIsNone(event["error"])
        self.assertIn("strix", event)
        self.assertEqual(event["strix"]["prefill_ms"], 50.0)
        self.assertEqual(event["strix"]["decode_ms"], 200.0)
        self.assertEqual(self.fake.auth_headers[-1], "Bearer explicit-hook-key")
        self.assertNotIn("explicit-hook-key", json.dumps(event))


if __name__ == "__main__":
    unittest.main()
