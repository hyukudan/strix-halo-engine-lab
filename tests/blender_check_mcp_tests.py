#!/usr/bin/env python3
"""Focused stdlib-only unit tests for ``run_loop.py`` and ``mcp_server.py``.

Requires NO Blender, NO numpy, and NO GPU.
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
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

        def _fake_call(op: str, args: Dict[str, Any]) -> Dict[str, Any]:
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
        self.assertEqual(names, {"blender_preflight", "blender_check_glb", "blender_run_loop"})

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
        proc = subprocess.run(
            [sys.executable, script],
            input=msgs,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["id"], 1)
        self.assertEqual(lines[1]["id"], 2)
        self.assertEqual(lines[2]["id"], 3)
        pf = json.loads(lines[2]["result"]["content"][0]["text"])
        self.assertTrue(pf["ok"])

    def test_non_loopback_endpoint_rejected_unless_allowlisted(self) -> None:
        req = {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "blender_run_loop",
                "arguments": {
                    "glb_path": str(self.glb),
                    "job_path": str(self.job),
                    "endpoint": "https://evil.example.org/v1/chat/completions",
                },
            },
        }
        with mock.patch.dict(os.environ, {"STRIX_BLENDER_ALLOWED_HOSTS": ""}, clear=False):
            reply = mcp_server.handle_message(req)
            assert reply is not None
            self.assertEqual(reply["error"]["code"], -32602)
            self.assertIn("not loopback", reply["error"]["message"])

        with (
            mock.patch.dict(os.environ, {"STRIX_BLENDER_ALLOWED_HOSTS": "evil.example.org"}, clear=False),
            mock.patch.object(
                mcp_server.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(args=[], returncode=2, stdout="", stderr="boom"),
            ),
        ):
            reply = mcp_server.handle_message(req)
            assert reply is not None
            self.assertIn("result", reply)
            self.assertTrue(reply["result"]["isError"])

    def test_out_path_collision_and_bad_blender_bin_rejected(self) -> None:
        r_glb = mcp_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "blender_check_glb",
                    "arguments": {
                        "glb_path": str(self.glb),
                        "job_path": str(self.job),
                        "out_path": str(self.glb),
                    },
                },
            }
        )
        assert r_glb is not None
        self.assertEqual(r_glb["error"]["code"], -32602)

        r_bin = mcp_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "blender_check_glb",
                    "arguments": {
                        "glb_path": str(self.glb),
                        "job_path": str(self.job),
                        "out_path": str(self.tmp / "rep.json"),
                        "blender_bin": "cmd.exe",
                    },
                },
            }
        )
        assert r_bin is not None
        self.assertEqual(r_bin["error"]["code"], -32602)
        self.assertIn("basename", r_bin["error"]["message"])

    def test_stale_out_path_never_returned_as_ok_on_failure(self) -> None:
        stale_rep = self.tmp / "stale_report.json"
        stale_rep.write_text(json.dumps({"ok": True, "complete": True, "violations": []}), encoding="utf-8")

        fake_fail = subprocess.CompletedProcess(args=[], returncode=2, stdout="", stderr="crash")
        with (
            mock.patch.object(mcp_server.run_loop, "find_blender", return_value="blender"),
            mock.patch.object(mcp_server.subprocess, "run", return_value=fake_fail) as m_run,
        ):
            r_chk = mcp_server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 30,
                    "method": "tools/call",
                    "params": {
                        "name": "blender_check_glb",
                        "arguments": {
                            "glb_path": str(self.glb),
                            "job_path": str(self.job),
                            "out_path": str(stale_rep),
                        },
                    },
                }
            )
            self.assertEqual(m_run.call_args.kwargs.get("stdin"), subprocess.DEVNULL)
        assert r_chk is not None
        self.assertTrue(r_chk["result"]["isError"])
        p_chk = json.loads(r_chk["result"]["content"][0]["text"])
        self.assertFalse(p_chk["ok"])
        self.assertEqual(p_chk["exit_code"], 2)
        self.assertNotIn("out_path", p_chk)

        # Exit code 1 with NO report file must escalate to exit_code 2 / isError True
        fake_crash_rc1 = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="segfault")
        with (
            mock.patch.object(mcp_server.run_loop, "find_blender", return_value="blender"),
            mock.patch.object(mcp_server.subprocess, "run", return_value=fake_crash_rc1),
        ):
            r_rc1 = mcp_server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 32,
                    "method": "tools/call",
                    "params": {
                        "name": "blender_check_glb",
                        "arguments": {
                            "glb_path": str(self.glb),
                            "job_path": str(self.job),
                            "out_path": str(stale_rep),
                        },
                    },
                }
            )
        assert r_rc1 is not None
        self.assertTrue(r_rc1["result"]["isError"])
        p_rc1 = json.loads(r_rc1["result"]["content"][0]["text"])
        self.assertFalse(p_rc1["ok"])
        self.assertEqual(p_rc1["exit_code"], 2)
        self.assertNotIn("out_path", p_rc1)
        self.assertIn("segfault", p_rc1["stderr"])

        # attempts_log colliding with glb_path rejected
        r_log = mcp_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 33,
                "method": "tools/call",
                "params": {
                    "name": "blender_run_loop",
                    "arguments": {
                        "glb_path": str(self.glb),
                        "job_path": str(self.job),
                        "endpoint": "http://127.0.0.1:8080/v1/chat/completions",
                        "attempts_log": str(self.glb),
                    },
                },
            }
        )
        assert r_log is not None
        self.assertEqual(r_log["error"]["code"], -32602)

        with mock.patch.object(mcp_server.subprocess, "run", return_value=fake_fail) as m_run2:
            r_loop = mcp_server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 31,
                    "method": "tools/call",
                    "params": {
                        "name": "blender_run_loop",
                        "arguments": {
                            "glb_path": str(self.glb),
                            "job_path": str(self.job),
                            "out_path": str(stale_rep),
                            "endpoint": "http://127.0.0.1:8080/v1/chat/completions",
                        },
                    },
                }
            )
            self.assertEqual(m_run2.call_args.kwargs.get("stdin"), subprocess.DEVNULL)
            called_cmd = m_run2.call_args.args[0]
            self.assertIn("--artifact-stem", called_cmd)
            stem_idx = called_cmd.index("--artifact-stem")
            self.assertEqual(called_cmd[stem_idx + 1], stale_rep.stem)
        assert r_loop is not None
        self.assertTrue(r_loop["result"]["isError"])
        p_loop = json.loads(r_loop["result"]["content"][0]["text"])
        self.assertFalse(p_loop["ok"])
        self.assertEqual(p_loop["exit_code"], 2)
        self.assertNotIn("out_path", p_loop)


if __name__ == "__main__":
    unittest.main(verbosity=2)
