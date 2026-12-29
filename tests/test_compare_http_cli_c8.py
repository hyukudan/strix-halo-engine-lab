import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import compare_http_cli_c8 as bench

SSE = (b': ping\n\ndata: {"choices":[{"delta":{"content":""}}]}\n\n'
       b'data: {"choices":[{"delta":{"content":" "}}]}\r\n\r\n'
       b'data: {"usage":{"prompt_tokens":12,"completion_tokens":400}}\n\n'
       b'data: [DONE]\n\n')


def snapshot(n):
    return dict(finished_requests=n, graphs=dict(cohort=dict(
        captures=int(n > 0), launches=n * 3, replays=max(0, n * 3 - 1))))


class BenchTests(unittest.TestCase):
    def test_event_clock(self):
        with patch.object(bench.time, "perf_counter_ns", side_effect=[11, 12, 14, 19]):
            self.assertEqual(bench.read_stream(io.BytesIO(SSE), 10),
                             dict(ttft_ns=2, wall_ns=9, prompt_tokens=12, completion_tokens=400))

    def test_invalid_stream(self):
        for body in (SSE.split(b"[DONE]")[0], b"data: [DONE]\n\n",
                     SSE.replace(b"400", b"false"), b'data: {"error":{}}\n\n'):
            with self.assertRaises(ValueError):
                bench.read_stream(io.BytesIO(body), 0)

    def test_delta_validation(self):
        with self.assertRaises(ValueError):
            bench.graph_delta(snapshot(8), snapshot(17))
        reset = snapshot(16)
        reset["graphs"]["cohort"]["launches"] = 0
        with self.assertRaises(ValueError):
            bench.graph_delta(snapshot(8), reset)

    def test_last_stream_and_target(self):
        rows = [dict(completion_tokens=400, wall_ns=i * 10**9) for i in range(7, 15)]

        def result():
            return bench.summarize(rows, snapshot(8), snapshot(16))

        self.assertEqual(result()["barrier_to_last_tok_s"], 3200 / 14)
        self.assertTrue(result()["exceeds_target"])
        rows[-1]["wall_ns"] = 14473100000
        self.assertFalse(result()["exceeds_target"])
        rows[0]["completion_tokens"] = 399
        self.assertIsNone(result()["exceeds_target"])

    def test_offline(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(bench, "urlopen") as http:
            bench.main(["--dry-run", "--output", folder])
            http.assert_not_called()
            self.assertEqual(json.loads((Path(folder) / "receipt.json").read_text())["trials"], [])

    def test_http_receipts(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                status = dict(slots=8, mtp=False, use_graph=True)
                payload = {"/status": status, "/stats": dict(route_counters=snapshot(len(seen)))}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(payload[self.path]).encode())

            def do_POST(self):
                seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(SSE)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompts = [str(i) for i in range(8)]
            (root / "inputs").write_text(json.dumps(prompts))
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                bench.main(["--base-url", f"http://127.0.0.1:{server.server_port}",
                            "--prompts", str(root / "inputs"), "--output", tmp, "--repeats", "2"])
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(len(seen), 24)
            for start in range(0, 24, 8):
                self.assertCountEqual([r["messages"][0]["content"] for _, r in seen[start:start+8]], prompts)
            for path, request in seen:
                self.assertEqual(path, "/v1/chat/completions")
                self.assertEqual(request["max_tokens"], 400)
                self.assertTrue(request["stream_options"]["include_usage"])
            trials = json.loads((root / "receipt.json").read_text())["trials"]
            self.assertEqual(len(trials), 2)
            self.assertEqual(trials[0]["graph_delta"]["cohort"], dict(captures=0, launches=24, replays=24))
            self.assertEqual(trials[1]["completion_tokens"], 3200)
            md = (root / "receipt.md").read_text()
            self.assertIn("16 minus 8", md)
            self.assertIn("24 minus 16", md)


if __name__ == "__main__":
    unittest.main()
