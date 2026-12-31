#!/usr/bin/env python3
"""Focused stdlib-only unit tests for ``run_loop.py`` and ``mcp_server.py``.

Requires NO Blender, NO numpy, and NO GPU.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest import mock

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.blender_check import mcp_server, run_loop  # noqa: E402


def _make_minimal_glb(path: Path) -> None:
    """Write a minimal valid single-triangle GLB using only stdlib struct/json."""
    # 3 float32 VEC3 vertices (36 bytes) + 3 uint16 indices (6 bytes + 2 pad = 8 bytes)
    verts = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    indices = struct.pack("<3H2x", 0, 1, 2)
    bin_chunk = verts + indices  # 44 bytes, 4-byte aligned

    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 6},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0.0, 0.0, 0.0],
                "max": [1.0, 1.0, 0.0],
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": 3,
                "type": "SCALAR",
                "min": [0],
                "max": [2],
            },
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0},
                        "indices": 1,
                        "mode": 4,
                    }
                ]
            }
        ],
    }
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * pad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunk)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    b_hdr = struct.pack("<II", len(bin_chunk), 0x004E4942)
    path.write_bytes(header + j_hdr + json_bytes + b_hdr + bin_chunk)


def _minimal_job() -> Dict[str, Any]:
    return {
        "schema_version": "1.0",
        "name": "test_job",
        "asset": {"path": "fixture.glb", "format": "glb"},
        "frame": {"source_up": "Y", "units": "m", "expected_height_m": [0.5, 2.0]},
        "cameras": [
            {
                "id": "front",
                "position": [0.0, 0.0, 2.0],
                "target": [0.0, 0.0, 0.0],
                "up": [0.0, 1.0, 0.0],
                "width": 64,
                "height": 64,
            }
        ],
        "regions": [{"name": "body", "object_names": ["Mesh"]}],
        "controls": [{"name": "scale_x", "min": -1.0, "max": 1.0, "step": 0.1}],
        "limits": {"max_vertices": 1000, "max_triangles": 1000},
        "budgets": {"max_turns": 3, "min_gain": 0.01},
    }


class TestRunLoopCLI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="blender_check_mcp_test_")
        self.tmp = Path(self._tmp.name)
        self.glb = self.tmp / "fixture.glb"
        self.job = self.tmp / "job.json"
        self.out = self.tmp / "out.json"
        _make_minimal_glb(self.glb)
        self.job.write_text(json.dumps(_minimal_job()), encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_help_flag(self) -> None:
        script = os.path.join(REPO_ROOT, "tools", "blender_check", "run_loop.py")
        proc = subprocess.run(
            [sys.executable, script, "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--glb", "--job", "--out", "--endpoint", "--model", "--transport", "--max-turns", "--blender", "--attempts-log"):
            self.assertIn(flag, proc.stdout)

    def test_normalize_base_url(self) -> None:
        self.assertEqual(
            run_loop.normalize_base_url("http://127.0.0.1:8080/v1/chat/completions"),
            "http://127.0.0.1:8080",
        )
        self.assertEqual(
            run_loop.normalize_base_url("http://127.0.0.1:8080/"),
            "http://127.0.0.1:8080",
        )

    def test_parse_args(self) -> None:
        parser = run_loop.build_parser()
        args = parser.parse_args(
            [
                "--glb", "a.glb",
                "--job", "j.json",
                "--out", "o.json",
                "--endpoint", "http://localhost:9000/v1/chat/completions",
                "--model", "qwen",
                "--transport", "tools",
                "--max-turns", "4",
                "--blender", "blender",
                "--attempts-log", "attempts.jsonl",
            ]
        )
        self.assertEqual(args.transport, "tools")
        self.assertEqual(args.max_turns, 4)
        self.assertEqual(args.model, "qwen")
        self.assertEqual(args.attempts_log, "attempts.jsonl")

    def test_preflight_rejects_invalid_extension(self) -> None:
        bad = self.tmp / "bad.blend"
        bad.write_bytes(b"BLENDER")
        rc = run_loop.main(["--glb", str(bad), "--job", str(self.job), "--out", str(self.out)])
        self.assertEqual(rc, 1)
        data = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertFalse(data["ok"])
        self.assertEqual(data["reason"], "preflight_rejected")
        self.assertEqual(data["preflight"]["errors"][0]["code"], "not_glb")

    def test_preflight_rejects_missing_glb(self) -> None:
        missing = self.tmp / "missing.glb"
        rc = run_loop.main(["--glb", str(missing), "--job", str(self.job), "--out", str(self.out)])
        self.assertEqual(rc, 1)
        data = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertFalse(data["ok"])
        self.assertEqual(data["preflight"]["errors"][0]["code"], "missing_file")

    def test_invalid_max_turns_returns_error(self) -> None:
        rc = run_loop.main(["--glb", str(self.glb), "--job", str(self.job), "--out", str(self.out), "--max-turns", "9"])
        self.assertEqual(rc, 2)

    def test_out_path_colliding_with_input_rejected(self) -> None:
        rc1 = run_loop.main(["--glb", str(self.glb), "--job", str(self.job), "--out", str(self.glb)])
        self.assertEqual(rc1, 2)
        rc2 = run_loop.main(["--glb", str(self.glb), "--job", str(self.job), "--out", str(self.job)])
        self.assertEqual(rc2, 2)

    def test_non_loopback_endpoint_rejected_unless_allowlisted(self) -> None:
        with mock.patch.dict(os.environ, {"STRIX_BLENDER_ALLOWED_HOSTS": ""}, clear=False):
            ok, msg = run_loop.is_allowed_endpoint("https://example.com/v1/chat/completions")
            self.assertFalse(ok)
            self.assertIn("not loopback", msg)
            rc = run_loop.main(
                [
                    "--glb", str(self.glb),
                    "--job", str(self.job),
                    "--out", str(self.out),
                    "--endpoint", "https://example.com/v1/chat/completions",
                ]
            )
            self.assertEqual(rc, 2)
        with mock.patch.dict(os.environ, {"STRIX_BLENDER_ALLOWED_HOSTS": "example.com"}, clear=False):
            ok, _ = run_loop.is_allowed_endpoint("https://example.com/v1/chat/completions")
            self.assertTrue(ok)

    def test_artifact_stem_collision_rejected(self) -> None:
        # fixture.glb has stem "fixture"; collision if artifact_stem produces "fixture.candidate.glb"
        colliding_glb = self.tmp / "myrun.candidate.glb"
        _make_minimal_glb(colliding_glb)
        rc = run_loop.main(
            [
                "--glb", str(colliding_glb),
                "--job", str(self.job),
                "--out", str(self.out),
                "--artifact-dir", str(self.tmp),
                "--artifact-stem", "myrun",
            ]
        )
        self.assertEqual(rc, 2)

    def test_worker_without_eval_handler_exits_2(self) -> None:
        """run_loop must fail closed (exit 2) when worker returns unknown_op for eval."""
        fake_wc = mock.MagicMock()

        def _fake_call(op: str, args: Dict[str, Any] | None = None) -> Dict[str, Any]:
            if op == "ping":
                return {"ok": True, "result": {"eval_available": True}}
            if op in ("load", "set_controls"):
                return {"id": 1, "ok": True, "state": {"digest": "abc"}, "ms": 1.0, "result": {}}
            if op == "eval":
                return {
                    "id": 2,
                    "ok": False,
                    "state": {"digest": "abc"},
                    "ms": 1.0,
                    "error": {"code": "unknown_op", "path": "op", "msg": "Unsupported op: eval"},
                }
            raise AssertionError(f"Unexpected worker op: {op}")

        fake_wc.call.side_effect = _fake_call

        with (
            mock.patch.object(run_loop, "find_blender", return_value="blender"),
            mock.patch.object(run_loop.worker, "EVAL_AVAILABLE", True),
            mock.patch.object(run_loop.worker, "WorkerClient", return_value=fake_wc),
        ):
            rc = run_loop.main(
                [
                    "--glb", str(self.glb),
                    "--job", str(self.job),
                    "--out", str(self.out),
                    "--endpoint", "http://127.0.0.1:8080/v1/chat/completions",
                ]
            )

        self.assertEqual(rc, 2)
        fake_wc.close.assert_called_once()
        data = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertFalse(data["ok"])
        self.assertEqual(data["status"], "error")
        self.assertEqual(data["exit_code"], 2)
        self.assertIn("refusing silent baseline fallback", data["error"])

    def test_sanitize_non_finite_and_violation_categories(self) -> None:
        clean = run_loop.sanitize_json_value(
            {"a": float("inf"), "b": float("-inf"), "c": float("nan"), "history": [{"score": float("inf")}]}
        )
        self.assertEqual(clean, {"a": None, "b": None, "c": None, "history": [{"score": None}]})
        self.assertEqual(run_loop._violation_check_category("contact_penetration"), "contact")
        self.assertEqual(run_loop._violation_check_category("uv_flipped"), "uv")
        self.assertEqual(run_loop._violation_check_category("normal_flip"), "normals")
        self.assertEqual(run_loop._violation_check_category("open_edge"), "topology")
        self.assertEqual(run_loop._violation_check_category("silhouette_iou"), "outline")
        self.assertEqual(run_loop._violation_check_category("landmark_drift"), "landmarks")
        rep = run_loop._report_to_eval(
            {
                "complete": True,
                "violations": [{"code": "contact_penetration", "region": "eyelid_L"}],
                "summary": {"score": math.inf},
            }
        )
        self.assertEqual(rep["violations"][0]["check"], "contact")
        self.assertEqual(rep["violations"][0]["code"], "contact_penetration")
        self.assertEqual(rep["score"], 1.0)


class TestMCPServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="blender_mcp_srv_test_")
        root = mock.patch.object(mcp_server, "_ROOT", self._tmp.name)
        root.start()
        self.addCleanup(root.stop)
        self.tmp = Path(self._tmp.name)
        self.glb = self.tmp / "fixture.glb"
        self.job = self.tmp / "job.json"
        _make_minimal_glb(self.glb)
        self.job.write_text(json.dumps(_minimal_job()), encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_initialize_and_notification(self) -> None:
        reply = mcp_server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
        )
        assert reply is not None
        self.assertEqual(reply["jsonrpc"], "2.0")
        self.assertEqual(reply["id"], 1)
        self.assertEqual(reply["result"]["serverInfo"]["name"], "blender-check")
        self.assertIn("tools", reply["result"]["capabilities"])

        notif = mcp_server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertIsNone(notif)

    def test_ping(self) -> None:
        reply = mcp_server.handle_message({"jsonrpc": "2.0", "id": "p1", "method": "ping"})
        assert reply is not None
        self.assertEqual(reply["id"], "p1")
        self.assertEqual(reply["result"], {})

    def test_tools_list(self) -> None:
        reply = mcp_server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert reply is not None
        names = {t["name"] for t in reply["result"]["tools"]}
        self.assertEqual(names, {"blender_preflight", "blender_check_glb", "blender_validate_job"})

    def test_tools_call_preflight_valid_fixture(self) -> None:
        reply = mcp_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "blender_preflight", "arguments": {"glb_path": str(self.glb)}},
            }
        )
        assert reply is not None
        self.assertFalse(reply["result"]["isError"])
        payload = json.loads(reply["result"]["content"][0]["text"])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["stats"]["vertices"], 3)
        self.assertEqual(payload["stats"]["triangles"], 1)

    def test_tools_call_preflight_rejects_bad_file(self) -> None:
        bad = self.tmp / "bad.gltf"
        bad.write_text("{}", encoding="utf-8")
        reply = mcp_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "blender_preflight", "arguments": {"glb_path": str(bad)}},
            }
        )
        assert reply is not None
        self.assertFalse(reply["result"]["isError"])
        payload = json.loads(reply["result"]["content"][0]["text"])
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "not_glb")

    def test_error_handling(self) -> None:
        # Unknown tool
        r1 = mcp_server.handle_message(
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}}
        )
        assert r1 is not None
        self.assertEqual(r1["error"]["code"], -32602)

        # Missing required arg
        r2 = mcp_server.handle_message(
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "blender_preflight", "arguments": {}}}
        )
        assert r2 is not None
        self.assertEqual(r2["error"]["code"], -32602)

        # Extra unexpected arg
        r3 = mcp_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "blender_preflight", "arguments": {"glb_path": str(self.glb), "shell": True}},
            }
        )
        assert r3 is not None
        self.assertEqual(r3["error"]["code"], -32602)

        # Unknown method
        r4 = mcp_server.handle_message({"jsonrpc": "2.0", "id": 13, "method": "resources/list"})
        assert r4 is not None
        self.assertEqual(r4["error"]["code"], -32601)

    def test_stdio_serve_stream(self) -> None:
        requests = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            "{not valid json",
        ]
        in_buf = io.StringIO("\n".join(requests) + "\n")
        out_buf = io.StringIO()
        rc = mcp_server.serve_stdio(in_buf, out_buf)
        self.assertEqual(rc, 0)
        lines = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)  # notification produced no reply
        self.assertEqual(lines[0]["id"], 1)
        self.assertEqual(lines[1]["id"], 2)
        self.assertEqual(lines[2]["error"]["code"], -32700)

    def test_stdio_subprocess_smoke(self) -> None:
        script = os.path.join(REPO_ROOT, "tools", "blender_check", "mcp_server.py")
        msgs = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "blender_preflight", "arguments": {"glb_path": str(self.glb)}},
                    }
                ),
            ]
        ) + "\n"
        with subprocess.Popen(
            [sys.executable, "-B", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", env=dict(os.environ, STRIX_BLENDER_JOB_ROOT=str(self.tmp)),
        ) as proc:
            watchdog = threading.Timer(10, proc.kill)
            watchdog.start()
            try:
                proc.stdin.write(msgs)
                proc.stdin.flush()
                lines = [json.loads(proc.stdout.readline()) for _ in range(3)]
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout=5), 0)
            finally:
                watchdog.cancel()
                if proc.poll() is None:
                    proc.kill()
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["id"], 1)
        self.assertEqual(lines[1]["id"], 2)
        self.assertEqual(lines[2]["id"], 3)
        pf = json.loads(lines[2]["result"]["content"][0]["text"])
        self.assertTrue(pf["ok"])

    def call(self, name="blender_check_glb", **changes):
        args = {"glb_path": str(self.glb), "job_path": str(self.job), "out_path": "out.json"}
        args.update(changes)
        return mcp_server.handle_message({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                                          "params": {"name": name, "arguments": args}})

    def payload(self, reply):
        return json.loads(reply["result"]["content"][0]["text"])

    @mock.patch.object(mcp_server, "_launch")
    def test_refuse_repair_without_history_or_launch(self, launch):
        path = self.tmp / "out.json"
        path.write_text('{"history":["secret"]}')
        reply = self.call("blender_run_loop", attempts_log=str(path))
        self.assertTrue(reply["result"]["isError"])
        self.assertEqual(self.payload(reply)["reason"], "worker_eval_unavailable")
        self.assertNotIn("secret", str(reply))
        launch.assert_not_called()

    @mock.patch.object(mcp_server, "_launch")
    def test_authority_and_aliases(self, launch):
        for args in ({"blender_bin": str(self.tmp / "blender.exe")}, {"job_path": str(self.glb)},
                     {"out_path": str(self.job)}, {"out_path": str(self.glb)}, {"out_path": None},
                     {"out_path": "../escape.json"}, {"glb_path": "//host/share/x.glb"},
                     {"job_path": r"\\?\C:\job.json"}, {"job_path": "NUL.json"},
                     {"out_path": "out:ads.json"}, {"out_path": str(self.tmp.parent / "other.json")}):
            with self.subTest(args=args):
                self.assertEqual(self.call(**args)["error"]["code"], -32602)
        with mock.patch.object(mcp_server, "_BIN", "blender"):
            self.assertEqual(self.payload(self.call())["reason"], "blender_unavailable")
        with mock.patch.object(mcp_server, "_ROOT", ""):
            self.assertEqual(self.call()["error"]["code"], -32602)
        os.link(self.job, self.tmp / "alias.json")
        self.assertEqual(self.call(out_path="alias.json")["error"]["code"], -32602)
        launch.assert_not_called()

    def test_link_escape(self):
        with tempfile.TemporaryDirectory() as outside:
            link = self.tmp / "link"
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "mklink", "/J", str(link), outside],
                               check=True, capture_output=True)
            else:
                link.symlink_to(outside, target_is_directory=True)
            try:
                self.assertEqual(self.call(out_path="link/out.json")["error"]["code"], -32602)
            finally:
                if os.name == "nt":
                    link.rmdir()
                else:
                    link.unlink()

    @mock.patch.object(mcp_server, "_launch")
    def test_invalid_jobs(self, launch):
        job = _minimal_job()
        control = job["controls"][0]
        for update in ({"schema_version": "2"}, {"extra": True}, {"limits": []},
                       {"limits": {"max_vertices": True}}, {"limits": {"max_file_bytes": 10**12}},
                       {"budgets": {"timeout_s": -1}}, {"budgets": {"max_turns": 7}},
                       {"controls": [dict(control, init=2)]}, {"controls": [dict(control, step=0)]},
                       {"controls": [dict(control, name=str(i)) for i in range(9)]},
                       {"cameras": job["cameras"] * 2}, {"regions": []},
                       {"frame": dict(job["frame"], expected_height_m=[2, 1])},
                       {"asset": dict(job["asset"], path="../x.glb")}, {"weights": {"x": math.inf}}):
            with self.subTest(update=update):
                self.job.write_text(json.dumps({**job, **update}))
                payload = self.payload(self.call())
                self.assertEqual(payload["reason"], "invalid_job")
                self.assertTrue(payload["field"])
        launch.assert_not_called()

    @mock.patch.object(mcp_server, "_installation", return_value="pinned")
    def test_publication_requires_consistent_evidence(self, installation):
        out = self.tmp / "out.json"
        pf = {"ok": True, "sha256": hashlib.sha256(self.glb.read_bytes()).hexdigest()}
        good = {"valid": True, "complete": True, "violations": [], "summary": {"violation_count": 0},
                "checks_run": {"uv": "ok"}, "preflight": pf}
        bad = dict(good, violations=[{"code": "uv_invalid_shape", "msg": "secret"}] * 10,
                   summary={"violation_count": 10})

        def fake(cmd, call):
            self.assertEqual(cmd[0], "pinned")
            if report is not None:
                Path(cmd[-1]).write_text(json.dumps(report))
            return rc

        with mock.patch.object(mcp_server, "_launch", fake):
            out.write_text("prior")
            invalid = [(0, {k: v for k, v in good.items() if k != key})
                       for key in ("checks_run", "preflight")]
            invalid.extend((0, dict(good, checks_run=value))
                           for value in (None, [], {}, {"": "ok"}, {"uv": "secret"}))
            invalid.extend((0, dict(good, preflight=value))
                           for value in (None, [], {}, {"ok": True}, dict(pf, ok=False),
                                         dict(pf, errors=["secret"]), dict(pf, sha256="0" * 64)))
            invalid.extend([(0, dict(good, status="fail")), (0, dict(good, status="incomplete")),
                            (1, dict(bad, status="pass")), (1, dict(bad, exit_code=0)),
                            (0, dict(good, exit_code=False)), (1, dict(bad, preflight={"ok": True}))])
            for rc, report in invalid:
                with self.subTest(rc=rc, report=report):
                    reply = self.call()
                    self.assertTrue(reply["result"]["isError"])
                    self.assertEqual(self.payload(reply), {"ok": False, "exit_code": 2, "reason": "invalid_report"})
                    self.assertEqual(out.read_text(), "prior")
            for rc, report in [(0, None), (0, {}), (0, dict(good, valid=1)), (0, dict(good, complete=False)),
                               (0, dict(good, violations={})), (0, dict(good, summary={})),
                               (0, dict(good, summary={"violation_count": False})),
                               (0, dict(good, violations=[{}])), (0, bad), (1, good), (1, None),
                               (2, good), (-9, good), (0, dict(good, score=math.nan))]:
                with self.subTest(rc=rc, report=report):
                    reply = self.call()
                    self.assertTrue(reply["result"]["isError"])
                    self.assertEqual(self.payload(reply)["exit_code"], 2)
                    self.assertEqual(out.read_text(), "prior")
            for rc, report in [(0, good), (0, dict(good, status="pass", exit_code=0)),
                               (1, dict(bad, status="fail", exit_code=1)), (1, bad)]:
                reply = self.call()
                self.assertFalse(reply["result"]["isError"])
                self.assertEqual(self.payload(reply)["ok"], rc == 0)
                self.assertEqual(json.loads(out.read_text()), dict(report, preflight=dict(pf, path=str(self.glb))))
            self.assertNotIn("secret", str(reply))
            self.assertEqual(len(self.payload(reply)["violations"]), 8)
            self.assertEqual(self.payload(reply)["violations"][0]["code"], "uv_invalid_shape")

    def test_validation_tool_and_digest(self):
        job = _minimal_job()
        job["controls"][0]["init"] = 0.25
        job["asset"]["sha256"] = "0" * 64
        self.job.write_text(json.dumps(job))
        reply = mcp_server.handle_message({"jsonrpc": "2.0", "id": 8, "method": "tools/call",
                                            "params": {"name": "blender_validate_job",
                                                       "arguments": {"job_path": "job.json"}}})
        self.assertTrue(self.payload(reply)["ok"])
        self.assertEqual(self.payload(self.call())["field"], "asset.sha256")

    def test_recover_binary_frames(self):
        ping = b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
        for frame in (b"\xff", b"NaN", b"Infinity", b"1e999", b"9" * 10000, b'"\\ud800"',
                      b"[" * 65 + b"]" * 65, b'{"a":1,"a":2}', b"x" * (3 * mcp_server.MAX_FRAME)):
            output = io.StringIO()
            mcp_server.serve_stdio(io.BytesIO(frame + b"\n" + ping), output)
            err, ok = map(json.loads, output.getvalue().splitlines())
            self.assertEqual(err["error"]["code"], -32700)
            self.assertEqual(ok["result"], {})

    def test_rpc_envelope_and_readiness(self):
        session = mcp_server.Session()
        req = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        for rid in (None, True, 1.5, {}, []):
            reply = session.handle(dict(req, id=rid))
            self.assertEqual(reply["error"]["code"], -32600)
            self.assertIsNone(reply["id"])
        for method in ("ping", "initialize", "tools/list", "tools/call"):
            self.assertEqual(session.handle(dict(req, method=method, params=None))["error"]["code"], -32602)
        self.assertEqual(session.handle(req)["error"]["code"], -32002)
        session.handle(dict(req, method="initialize"))
        self.assertEqual(session.handle(dict(req, method="notifications/initialized"))["error"]["code"], -32601)
        self.assertEqual(session.handle(req)["error"]["code"], -32002)
        session.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertIn("result", session.handle(req))

    @mock.patch.object(mcp_server, "_installation", return_value="pinned")
    def test_ping_cancel_disconnect_and_deadline(self, installation):
        out = self.tmp / "out.json"
        out.write_text("prior")
        req = {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "blender_check_glb", "arguments": {
                "glb_path": "fixture.glb", "job_path": "job.json", "out_path": "out.json"}}}

        def late(cmd, call):
            Path(cmd[-1]).write_text(json.dumps({"valid": True, "complete": True, "violations": [],
                                                "summary": {"violation_count": 0}}))
            started.set()
            if mode == "deadline":
                call.deadline = 0
            else:
                for _ in range(300):
                    if call.cancelled:
                        break
                    time.sleep(.01)
            return 0

        for mode in ("cancel", "disconnect", "deadline"):
            started = threading.Event()
            output = io.StringIO()
            frames = iter([dict(req, id=1, method="initialize", params={}),
                           {"jsonrpc": "2.0", "method": "notifications/initialized"}, req])

            def read(size):
                frame = next(frames, None)
                if frame:
                    return json.dumps(frame) + "\n"
                self.assertTrue(started.wait(3))
                if mode == "cancel" and not pinged.is_set():
                    pinged.set()
                    return '{"jsonrpc":"2.0","id":6,"method":"ping"}\n'
                if mode == "cancel" and not cancelled.is_set():
                    self.assertIn('"id":6', output.getvalue())
                    cancelled.set()
                    return '{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":5}}\n'
                if mode != "disconnect":
                    for _ in range(200):
                        if '"id":5' in output.getvalue():
                            break
                        time.sleep(.01)
                    self.assertIn('"id":5', output.getvalue())
                return ""

            pinged, cancelled = threading.Event(), threading.Event()
            with mock.patch.object(mcp_server, "_launch", late):
                mcp_server.serve_stdio(mock.Mock(readline=read), output)
            payload = self.payload(json.loads(output.getvalue().splitlines()[-1]))
            self.assertEqual(payload["reason"], "deadline_exceeded" if mode == "deadline" else "cancelled")
            self.assertEqual(out.read_text(), "prior")

    @mock.patch.object(mcp_server, "_installation", return_value="pinned")
    def test_launch_uses_preflight_snapshot(self, installation):
        original = self.glb.read_bytes()
        check = mcp_server.preflight.check_glb
        inspected = []

        def swap(path, **kwargs):
            result = check(path, **kwargs)
            inspected.append(Path(path))
            self.glb.write_bytes(b"changed")
            return result

        def launch(cmd, call):
            path = Path(cmd[cmd.index("--glb") + 1])
            self.assertEqual(inspected, [path])
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(json.loads(Path(cmd[cmd.index("--job") + 1]).read_text())["asset"]["path"], str(path))
            return 2

        with mock.patch.object(mcp_server.preflight, "check_glb", swap), mock.patch.object(
                mcp_server, "_launch", side_effect=launch) as child:
            self.call()
            child.assert_called_once()
        self.assertFalse(inspected[0].exists())

    @unittest.skipUnless(os.name == "nt", "Windows Job Objects")
    def test_windows_job_memory_limit(self):
        with mock.patch.object(mcp_server.worker, "_WindowsJobObject",
                               wraps=mcp_server.worker._WindowsJobObject) as job:
            self.assertEqual(mcp_server._launch([sys.executable, "-B", "-c", "pass"], mcp_server.Call()), 0)
            job.assert_called_once_with(2048)

    def test_child_deadline(self):
        call = mcp_server.Call()
        call.deadline = time.monotonic() + 0.3
        with self.assertRaises(TimeoutError):
            mcp_server._launch([sys.executable, "-B", "-c", "import time; time.sleep(10)"], call)


if __name__ == "__main__":
    unittest.main(verbosity=2)
