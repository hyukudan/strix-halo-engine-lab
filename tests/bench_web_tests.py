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
from tools.bench.web import stats as web_stats  # noqa: E402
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
    extra_headers: dict[str, str] | None = None,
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
    if extra_headers:
        headers.update(extra_headers)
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

        # DELETE removes the run and prevents SSE replay from in-memory job cache.
        status_del, _, _ = _http_request(self.port, "DELETE", f"/v1/bench/runs/{run_id}", token=self.token)
        self.assertEqual(status_del, 200)
        status_after, _, _ = _http_request(self.port, "GET", f"/v1/bench/runs/{run_id}", token=self.token)
        self.assertEqual(status_after, 404)
        status_ev_after, _, _ = _http_request(
            self.port, "GET", f"/v1/bench/runs/{run_id}/events", token=self.token
        )
        self.assertEqual(status_ev_after, 404)
        self.assertIsNone(self.server.runner.get_job(run_id))

    def test_cors_preflight_and_startup_url_alignment(self) -> None:
        # Loopback preflight OPTIONS succeeds with Authorization & Content-Type allowed.
        status, headers, _ = _http_request(
            self.port,
            "OPTIONS",
            "/v1/bench/run",
            origin="http://127.0.0.1:8080",
            extra_headers={
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        self.assertEqual(status, 204)
        self.assertEqual(headers.get("access-control-allow-origin"), "http://127.0.0.1:8080")
        allow_hdrs = {h.strip().lower() for h in headers.get("access-control-allow-headers", "").split(",")}
        self.assertIn("authorization", allow_hdrs)
        self.assertIn("content-type", allow_hdrs)
        allow_methods = {m.strip().upper() for m in headers.get("access-control-allow-methods", "").split(",")}
        self.assertTrue({"GET", "POST", "PATCH", "DELETE", "OPTIONS"}.issubset(allow_methods))
        self.assertEqual(headers.get("vary"), "Origin")

        # Non-loopback preflight OPTIONS is rejected with 403 and no CORS headers.
        status_bad, headers_bad, _ = _http_request(
            self.port,
            "OPTIONS",
            "/v1/bench/run",
            origin="https://evil.example",
            extra_headers={"Access-Control-Request-Method": "POST"},
        )
        self.assertEqual(status_bad, 403)
        self.assertNotIn("access-control-allow-origin", headers_bad)

        # Startup URLs align with dashboard #bench&bench_token=...&bench_host=...
        sidecar_url, dash_url = web_server.format_startup_urls(
            "127.0.0.1", 8099, "http://127.0.0.1:8080/", "tok_abc123"
        )
        self.assertEqual(sidecar_url, "http://127.0.0.1:8099")
        self.assertEqual(
            dash_url,
            "http://127.0.0.1:8080/dashboard#bench&bench_token=tok_abc123&bench_host=127.0.0.1:8099",
        )
        sidecar_v6, dash_v6 = web_server.format_startup_urls("::1", 8099, "http://[::1]:8080", "tok_v6")
        self.assertEqual(sidecar_v6, "http://[::1]:8099")
        self.assertIn("bench_host=[::1]:8099", dash_v6)

    def test_ssrf_url_validation_and_api_key_non_leakage(self) -> None:
        # Disallowed schemes and non-loopback targets must be rejected with HTTP 400.
        bad_urls = [
            "file:///etc/passwd",
            "file://localhost/etc/passwd",
            "ftp://127.0.0.1:21/file",
            "gopher://127.0.0.1:70/",
            "http://169.254.169.254/latest/meta-data/",
            "http://evil.example:8080",
            "https://evil.example",
            "http://127.0.0.1@evil.example:8080",
            "http://localhost.evil.example:8080",
            "http://127.0.0.1:8080?leak=1",
            "http://127.0.0.1:8080#frag",
            "not-a-url",
        ]
        for bad_url in bad_urls:
            status, _, data = _http_request(
                self.port,
                "POST",
                "/v1/bench/run",
                token=self.token,
                body={
                    "workloads": ["code"],
                    "passes": 1,
                    "concurrency": [1],
                    "arms": [{"name": "A", "url": bad_url}],
                },
            )
            self.assertEqual(status, 400, f"expected 400 for {bad_url!r}, got {status}: {data!r}")

        # OPENAI_API_KEY must NEVER be forwarded (neither by serve_bench nor by runner).
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-openai-secret"}, clear=False):
            os.environ.pop("STRIX_API_KEY", None)
            self.assertIsNone(sb._resolve_api_key(None, url="http://127.0.0.1:8080/v1/chat/completions"))
            self.assertEqual(self.server.runner._resolve_arm_api_key(self.fake.url), "")

        # STRIX_API_KEY must NOT be forwarded by serve_bench to non-loopback URLs.
        with mock.patch.dict(os.environ, {"STRIX_API_KEY": "sk-strix-secret"}, clear=False):
            self.assertEqual(
                sb._resolve_api_key(None, url="http://127.0.0.1:8080/v1/chat/completions"),
                "sk-strix-secret",
            )
            self.assertIsNone(sb._resolve_api_key(None, url="http://10.0.0.5:8080/v1/chat/completions"))

            # Runner must NOT leak STRIX_API_KEY to a different loopback server != default_target_url.
            other_fake = FakeSSEServer()
            other_fake.start()
            try:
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
                        "arms": [{"name": "B", "url": other_fake.url}],
                    },
                )
                self.assertEqual(status, 202)
                detail = self._wait_run_done(json.loads(data)["id"])
                self.assertEqual(detail["status"], "done")
                self.assertTrue(other_fake.requests)
                self.assertTrue(all(h is None for h in other_fake.auth_headers))
            finally:
                other_fake.stop()

            # Non-loopback default_target_url never gets env STRIX_API_KEY unless explicitly opted in.
            remote_runner_default = web_runner.BenchRunner(
                self.server.store,
                default_target_url="http://10.0.0.5:8080",
            )
            self.assertEqual(remote_runner_default._resolve_arm_api_key("http://10.0.0.5:8080"), "")

            remote_runner_optin = web_runner.BenchRunner(
                self.server.store,
                default_target_url="http://10.0.0.5:8080",
                allow_env_api_key_non_loopback=True,
            )
            self.assertEqual(
                remote_runner_optin._resolve_arm_api_key("http://10.0.0.5:8080"),
                "sk-strix-secret",
            )

    def test_active_job_cleanup_on_start_failure_and_jobs_pruning(self) -> None:
        # 1. If store.create_run fails after reserving _active_job, runner must roll back cleanly.
        with mock.patch.object(self.server.store, "create_run", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.server.runner.start_run({"workloads": ["code"], "passes": 1, "concurrency": [1]})
        self.assertIsNone(self.server.runner.active_run_id())
        self.assertEqual(len(self.server.runner._jobs), 0)

        # 2. If worker thread launch fails, runner must also roll back cleanly (no 409 deadlock).
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("thread limit")):
            with self.assertRaises(RuntimeError):
                self.server.runner.start_run({"workloads": ["code"], "passes": 1, "concurrency": [1]})
        self.assertIsNone(self.server.runner.active_run_id())
        self.assertEqual(len(self.server.runner._jobs), 0)

        # Subsequent HTTP run must succeed with 202 (not 409).
        self.server.runner._max_retained_jobs = 2
        run_ids: list[str] = []
        for _ in range(4):
            status, _, data = _http_request(
                self.port,
                "POST",
                "/v1/bench/run",
                token=self.token,
                body={"workloads": ["code"], "passes": 1, "concurrency": [1], "max_tokens": 64},
            )
            self.assertEqual(status, 202)
            rid = json.loads(data)["id"]
            self._wait_run_done(rid)
            run_ids.append(rid)

        # In-memory _jobs cache must stay pruned to max_retained_jobs.
        self.assertLessEqual(len(self.server.runner._jobs), 2)
        self.assertIsNone(self.server.runner.get_job(run_ids[0]))
        self.assertIsNotNone(self.server.runner.get_job(run_ids[-1]))

    def test_write_label_lock_and_ab_identical_prompts_and_ttft_metric(self) -> None:
        # 1. A/B arms must receive identical prompts (nonce independent of arm name) and ttft_ms in summary.
        self.assertIn("ttft_ms", web_runner.METRIC_NAMES)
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
                "seed": 42,
                "arms": [
                    {"name": "A", "url": self.fake.url},
                    {"name": "B", "url": self.fake.url},
                ],
            },
        )
        self.assertEqual(status, 202)
        run_id = json.loads(data)["id"]
        detail = self._wait_run_done(run_id)
        self.assertEqual(detail["status"], "done")
        self.assertEqual(len(detail["samples"]), 2)
        self.assertEqual(detail["samples"][0]["prompt_sha256"], detail["samples"][1]["prompt_sha256"])
        self.assertEqual(self.fake.requests[0]["messages"], self.fake.requests[1]["messages"])
        summary_metrics = {row["metric"] for row in detail["summary"]}
        self.assertIn("ttft_ms", summary_metrics)

        # 2. Concurrent write_label calls on distinct fields must serialize cleanly without data loss.
        errors: list[Exception] = []
        barrier = threading.Barrier(3)

        def patch_field(payload: dict) -> None:
            try:
                barrier.wait(timeout=5.0)
                for _ in range(10):
                    self.server.store.write_label(run_id, payload)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=patch_field, args=({"name": "final-name"},)),
            threading.Thread(target=patch_field, args=({"tags": ["t1", "t2"]},)),
            threading.Thread(target=patch_field, args=({"notes": "final-notes"},)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        self.assertEqual(errors, [])
        final_label = self.server.store.read_label(run_id)
        self.assertEqual(final_label["name"], "final-name")
        self.assertEqual(final_label["tags"], ["t1", "t2"])
        self.assertEqual(final_label["notes"], "final-notes")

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

    def test_multi_turn_arm_isolation_on_shared_url(self) -> None:
        # Simulate a server whose prefix cache remembers exact Turn-0 prompts across arms.
        seen_turn0_prompts: set[str] = set()
        orig_mode = self.fake.mode

        # Track whether Turn 0 of Arm B hits Arm A's prompt when sharing one URL.
        self.fake.mode = "multi_turn_cache"
        status, _, data = _http_request(
            self.port,
            "POST",
            "/v1/bench/run",
            token=self.token,
            body={
                "workloads": ["multi_turn"],
                "passes": 1,
                "concurrency": [1],
                "max_tokens": 64,
                "seed": 77,
                "arms": [
                    {"name": "A", "url": self.fake.url},
                    {"name": "B", "url": self.fake.url},
                ],
            },
        )
        self.assertEqual(status, 202)
        detail = self._wait_run_done(json.loads(data)["id"])
        self.assertEqual(detail["status"], "done")
        arm_a_t0 = [s for s in detail["samples"] if s["arm"] == "A" and s["turn"] == 0]
        arm_b_t0 = [s for s in detail["samples"] if s["arm"] == "B" and s["turn"] == 0]
        self.assertEqual(len(arm_a_t0), 1)
        self.assertEqual(len(arm_b_t0), 1)
        self.assertNotEqual(arm_a_t0[0]["prompt_sha256"], arm_b_t0[0]["prompt_sha256"])
        for req in self.fake.requests:
            msgs = req.get("messages") or []
            if len(msgs) == 1:
                seen_turn0_prompts.add(msgs[0]["content"])
        self.assertEqual(len(seen_turn0_prompts), 2)

        # When arms target two distinct server URLs, multi_turn Turn-0 prompts remain identical.
        other_fake = FakeSSEServer()
        other_fake.mode = "multi_turn_cache"
        other_fake.start()
        try:
            status2, _, data2 = _http_request(
                self.port,
                "POST",
                "/v1/bench/run",
                token=self.token,
                body={
                    "workloads": ["multi_turn"],
                    "passes": 1,
                    "concurrency": [1],
                    "max_tokens": 64,
                    "seed": 77,
                    "arms": [
                        {"name": "A", "url": self.fake.url},
                        {"name": "B", "url": other_fake.url},
                    ],
                },
            )
            self.assertEqual(status2, 202)
            detail2 = self._wait_run_done(json.loads(data2)["id"])
            self.assertEqual(detail2["status"], "done")
            a2_t0 = [s for s in detail2["samples"] if s["arm"] == "A" and s["turn"] == 0]
            b2_t0 = [s for s in detail2["samples"] if s["arm"] == "B" and s["turn"] == 0]
            self.assertEqual(a2_t0[0]["prompt_sha256"], b2_t0[0]["prompt_sha256"])
        finally:
            other_fake.stop()
            self.fake.mode = orig_mode

    def test_store_concurrent_write_append_and_read_run(self) -> None:
        run_id = "concurrent-store-test"
        base_doc = {
            "id": run_id,
            "status": "running",
            "created_at": "2026-12-24T00:00:00Z",
            "finished_at": None,
            "arms": [],
            "plan": {},
            "summary": [],
        }
        self.server.store.create_run(run_id, base_doc)
        errors: list[Exception] = []
        barrier = threading.Barrier(3)

        def writer() -> None:
            try:
                barrier.wait(timeout=5.0)
                for i in range(25):
                    doc = dict(base_doc, status="done" if i == 24 else "running", seq=i)
                    self.server.store.write_run(run_id, doc)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def appender() -> None:
            try:
                barrier.wait(timeout=5.0)
                for i in range(25):
                    self.server.store.append_sample(run_id, {"arm": "A", "pass": i, "valid": True})
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def reader() -> None:
            try:
                barrier.wait(timeout=5.0)
                for _ in range(25):
                    doc = self.server.store.read_run(run_id)
                    self.assertIsNotNone(doc)
                    detail = self.server.store.get_run_detail(run_id)
                    self.assertIsNotNone(detail)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=writer),
            threading.Thread(target=appender),
            threading.Thread(target=reader),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
        self.assertEqual(errors, [])
        final_detail = self.server.store.get_run_detail(run_id)
        self.assertIsNotNone(final_detail)
        self.assertEqual(final_detail["status"], "done")
        self.assertEqual(len(final_detail["samples"]), 25)

    def test_remote_target_url_origin_allowed_for_dashboard(self) -> None:
        remote_server = web_server.create_server(
            host="127.0.0.1",
            port=0,
            runs_dir=self.runs_dir,
            target_url="http://10.0.0.5:8080/",
            token="remote-tok",
        )
        remote_port = remote_server.server_address[1]
        t = threading.Thread(target=remote_server.serve_forever, daemon=True)
        t.start()
        try:
            status_ok, headers_ok, _ = _http_request(
                remote_port, "GET", "/v1/bench/suites", token="remote-tok", origin="http://10.0.0.5:8080"
            )
            self.assertEqual(status_ok, 200)
            self.assertEqual(headers_ok.get("access-control-allow-origin"), "http://10.0.0.5:8080")

            status_bad, _, _ = _http_request(
                remote_port, "GET", "/v1/bench/suites", token="remote-tok", origin="https://evil.example"
            )
            self.assertEqual(status_bad, 403)
        finally:
            remote_server.shutdown()
            remote_server.server_close()
            t.join(timeout=5.0)


class StatsTests(unittest.TestCase):
    """Pure-stdlib paired ABBA statistics tests (PR-3)."""

    def test_abba_order_exact(self) -> None:
        self.assertEqual(web_stats.abba_order(0), [])
        self.assertEqual(web_stats.abba_order(1), ["A", "B"])
        self.assertEqual(web_stats.abba_order(2), ["A", "B", "B", "A"])
        self.assertEqual(web_stats.abba_order(3), ["A", "B", "B", "A", "A", "B"])
        self.assertEqual(web_stats.abba_order(4), ["A", "B", "B", "A", "A", "B", "B", "A"])
        self.assertEqual(
            web_stats.abba_order(6),
            ["A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B", "A"],
        )
        self.assertEqual(web_stats.abba_order(2, "base", "cand"), ["base", "cand", "cand", "base"])
        with self.assertRaises(ValueError):
            web_stats.abba_order(-1)

    def test_t_quantile_reference_values(self) -> None:
        # Reference two-sided t_{0.975, df} values (SciPy / NIST).
        refs = {
            1: 12.7062047364,
            2: 4.3026527299,
            5: 2.5705818366,
            10: 2.2281388520,
            30: 2.0422724563,
            60: 2.0002978211,
            120: 1.9799304051,
            1000: 1.9623390808,
        }
        for df, expected in refs.items():
            self.assertAlmostEqual(web_stats.t_quantile(df, 0.05), expected, places=6)

        # Analytic df=1 and df=2 at alpha=0.10 (two-sided 90% CI).
        self.assertAlmostEqual(web_stats.t_quantile(1, 0.10), 6.3137515147, places=6)
        self.assertAlmostEqual(web_stats.t_quantile(2, 0.10), 2.9199855804, places=6)

        with self.assertRaises(ValueError):
            web_stats.t_quantile(0, 0.05)
        with self.assertRaises(ValueError):
            web_stats.t_quantile(5, 0.0)
        with self.assertRaises(ValueError):
            web_stats.t_quantile(5, 1.0)

    def test_ci95_against_reference_values(self) -> None:
        # Construct 6 pairs with known exact log-ratios:
        # d = [0.04, 0.05, 0.06, 0.04, 0.05, 0.06]
        # mean = 0.05, sample variance = 4 * 0.01^2 / 5 = 0.00008, sd = sqrt(0.00008)
        # se = sqrt(0.00008 / 6), df = 5, t_crit = 2.5705818366
        import math

        log_ds = [0.04, 0.05, 0.06, 0.04, 0.05, 0.06]
        a_vals = [100.0] * len(log_ds)
        b_vals = [100.0 * math.exp(d) for d in log_ds]

        res = web_stats.paired_log_ratio_test(a_vals, b_vals)
        expected_mean = 0.05
        expected_sd = math.sqrt(0.00008)
        expected_se = expected_sd / math.sqrt(6.0)
        expected_t = 2.5705818366
        expected_lo = math.exp(expected_mean - expected_t * expected_se)
        expected_hi = math.exp(expected_mean + expected_t * expected_se)

        self.assertEqual(res["n_pairs"], 6)
        self.assertEqual(res["verdict"], "faster")
        self.assertFalse(res["low_power"])
        self.assertAlmostEqual(res["log_mean"], expected_mean, places=10)
        self.assertAlmostEqual(res["log_sd"], expected_sd, places=10)
        self.assertAlmostEqual(res["log_se"], expected_se, places=10)
        self.assertAlmostEqual(res["t_crit"], expected_t, places=8)
        self.assertAlmostEqual(res["ratio"], math.exp(expected_mean), places=10)
        self.assertAlmostEqual(res["ci95_ratio"][0], expected_lo, places=8)
        self.assertAlmostEqual(res["ci95_ratio"][1], expected_hi, places=8)
        self.assertAlmostEqual(res["ci95_pct"][0], (expected_lo - 1.0) * 100.0, places=6)
        self.assertAlmostEqual(res["ci95_pct"][1], (expected_hi - 1.0) * 100.0, places=6)

    def test_synthetic_aa_noise_and_plus5pct_faster_and_insufficient(self) -> None:
        # Synthetic A/A with symmetric zero-mean jitter -> "noise".
        a_aa = [100.0, 100.4, 99.6, 100.2, 99.8, 100.1]
        b_aa = [100.2, 99.9, 100.1, 99.7, 100.3, 99.9]
        res_aa = web_stats.paired_log_ratio_test(a_aa, b_aa)
        self.assertEqual(res_aa["verdict"], "noise")
        self.assertFalse(res_aa["low_power"])
        self.assertLessEqual(res_aa["ci95_ratio"][0], 1.0)
        self.assertGreaterEqual(res_aa["ci95_ratio"][1], 1.0)

        # +5% low-noise -> "faster" (higher_is_better=True) and "slower" (higher_is_better=False).
        a_fast = [100.0, 100.2, 99.8, 100.1, 99.9, 100.0]
        b_fast = [105.0, 105.3, 104.7, 105.1, 104.9, 105.2]
        res_fast = web_stats.paired_log_ratio_test(a_fast, b_fast, higher_is_better=True)
        self.assertEqual(res_fast["verdict"], "faster")
        self.assertGreater(res_fast["ci95_ratio"][0], 1.0)
        self.assertAlmostEqual(res_fast["pct_change"], 5.033, delta=0.1)

        res_latency = web_stats.paired_log_ratio_test(a_fast, b_fast, higher_is_better=False)
        self.assertEqual(res_latency["verdict"], "slower")

        # -5% low-noise -> "slower" for throughput, "faster" for latency.
        res_slow = web_stats.paired_log_ratio_test(b_fast, a_fast, higher_is_better=True)
        self.assertEqual(res_slow["verdict"], "slower")
        res_lat_fast = web_stats.paired_log_ratio_test(b_fast, a_fast, higher_is_better=False)
        self.assertEqual(res_lat_fast["verdict"], "faster")

        # 2 pairs -> "insufficient".
        res_insuff = web_stats.paired_log_ratio_test([100.0, 100.0], [110.0, 110.0])
        self.assertEqual(res_insuff["verdict"], "insufficient")
        self.assertEqual(res_insuff["n_pairs"], 2)
        self.assertIsNone(res_insuff["ci95_ratio"])
        self.assertTrue(res_insuff["low_power"])

        # 3 pairs -> minimum allowed (valid verdict, but low_power=True).
        res_min = web_stats.paired_log_ratio_test([100.0, 100.1, 99.9], [105.0, 105.2, 104.8])
        self.assertEqual(res_min["verdict"], "faster")
        self.assertTrue(res_min["low_power"])

    def test_summarize_ab_and_two_arm_run_populates_ab(self) -> None:
        arms = [{"name": "base"}, {"name": "fast"}]
        samples = []
        for p in range(4):
            samples.append({
                "arm": "base", "workload": "short", "c": 1, "pass": p, "lane": 0, "turn": 0,
                "warmup": False, "valid": True, "ids_sha256": f"hash-{p}",
                "decode_tok_s": 100.0 + (p % 2) * 0.2, "tpot_ms": 10.0 - (p % 2) * 0.02,
            })
            samples.append({
                "arm": "fast", "workload": "short", "c": 1, "pass": p, "lane": 0, "turn": 0,
                "warmup": False, "valid": True, "ids_sha256": f"hash-{p}",
                "decode_tok_s": 120.0 + (p % 2) * 0.2, "tpot_ms": 8.33 - (p % 2) * 0.02,
            })
        ab = web_runner.summarize_ab(samples, arms)
        by_metric = {row["metric"]: row for row in ab}
        self.assertEqual(set(by_metric.keys()), {"decode_tok_s", "tpot_ms"})
        self.assertEqual(by_metric["decode_tok_s"]["verdict"], "faster")
        self.assertEqual(by_metric["tpot_ms"]["verdict"], "faster")
        self.assertEqual(by_metric["decode_tok_s"]["ids"], "exact")
        self.assertEqual(by_metric["decode_tok_s"]["n_pairs"], 4)
        self.assertIsInstance(by_metric["decode_tok_s"]["ci95"], list)
        self.assertGreater(by_metric["decode_tok_s"]["delta_pct"], 15.0)
        self.assertLess(by_metric["tpot_ms"]["delta_pct"], -10.0)

        # Single-arm runs return empty ab list.
        self.assertEqual(web_runner.summarize_ab(samples, [{"name": "base"}]), [])

        # Multi-turn arms on the same origin receive per-arm nonce salts, so prompt_sha256 differs.
        # In that case, ids must be reported as "unavailable" rather than "mismatch".
        salted_samples = []
        for p in range(4):
            salted_samples.append({
                "arm": "base", "workload": "multi_turn", "c": 1, "pass": p, "lane": 0, "turn": 0,
                "warmup": False, "valid": True, "prompt_sha256": f"prompt-a-{p}", "ids_sha256": f"id-a-{p}",
                "decode_tok_s": 100.0 + (p % 2) * 0.2, "tpot_ms": 10.0 - (p % 2) * 0.02,
            })
            salted_samples.append({
                "arm": "fast", "workload": "multi_turn", "c": 1, "pass": p, "lane": 0, "turn": 0,
                "warmup": False, "valid": True, "prompt_sha256": f"prompt-b-{p}", "ids_sha256": f"id-b-{p}",
                "decode_tok_s": 120.0 + (p % 2) * 0.2, "tpot_ms": 8.33 - (p % 2) * 0.02,
            })
        salted_ab = web_runner.summarize_ab(salted_samples, arms)
        salted_by_metric = {row["metric"]: row for row in salted_ab}
        self.assertEqual(salted_by_metric["decode_tok_s"]["ids"], "unavailable")
        self.assertEqual(salted_by_metric["tpot_ms"]["ids"], "unavailable")

        # End-to-end 2-arm runner execution populates run_doc["ab"].
        srv_a = FakeSSEServer()
        srv_b = FakeSSEServer()
        srv_a.decode_ms = 200.0
        srv_b.decode_ms = 100.0
        srv_a.start()
        srv_b.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = web_store.RunStore(Path(tmp))
                runner = web_runner.BenchRunner(store, default_target_url=srv_a.url)
                started = runner.start_run({
                    "arms": [
                        {"name": "A", "url": srv_a.url, "model": "m"},
                        {"name": "B", "url": srv_b.url, "model": "m"},
                    ],
                    "workloads": ["code"],
                    "max_tokens": 64,
                    "passes": 3,
                    "warmup": 0,
                    "concurrency": [1],
                })
                run_id = started["id"]
                job = runner.get_job(run_id)
                self.assertIsNotNone(job)
                assert job is not None
                job.done_event.wait(timeout=15)
                doc = store.read_run(run_id)
                self.assertEqual(doc["status"], "done")
                ab_rows = doc.get("ab") or []
                self.assertTrue(ab_rows)
                dec = next(r for r in ab_rows if r["metric"] == "decode_tok_s")
                self.assertEqual(dec["n_pairs"], 3)
                self.assertEqual(dec["verdict"], "faster")
                self.assertEqual(dec["ids"], "exact")
                self.assertAlmostEqual(dec["delta_pct"], 100.0, delta=1.0)
        finally:
            srv_a.stop()
            srv_b.stop()


if __name__ == "__main__":
    unittest.main()
