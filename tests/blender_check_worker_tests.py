"""Host-only regressions for worker supervision and loop publication."""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.blender_check import run_loop as cli, worker  # noqa: E402


class LoopTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.asset = self.root / "source.glb"
        self.asset.write_bytes(b"input")
        self.job = self.root / "job.json"
        self.job.write_text(json.dumps({
            "schema_version": "1.0", "asset": {"path": self.asset.name, "format": "glb"},
            "frame": {"source_up": "Y", "units": "m", "expected_height_m": [1, 2]},
            "cameras": [{"id": "front", "position": [0, 0, 2], "target": [0, 0, 0],
                         "up": [0, 1, 0], "width": 64, "height": 64}],
            "regions": [{"name": "body", "object_names": ["Mesh"]}],
            "limits": {}, "budgets": {},
        }))
        self.out = self.root / "result.json"
        self.args = [
            "--glb",
            str(self.asset),
            "--job",
            str(self.job),
            "--out",
            str(self.out),
        ]

    def test_denied_override_and_aliases_before_io(self):
        with mock.patch.object(cli, "_snapshot") as snapshot:
            for extra in (
                ["--blender", "blender"],
                ["--attempts-log", str(self.out)],
                ["--attempts-log", str(self.root / "result.candidate.glb")],
                ["--artifact-stem", "../escape"],
                ["--attempts-log", str(self.root.parent / "outside.log")],
            ):
                self.assertEqual(cli.main(self.args + extra), 2)
            os.link(self.asset, self.out)
            self.assertEqual(cli.main(self.args), 2)
            snapshot.assert_not_called()
        self.assertIsNone(cli.find_blender("blender"))
        for path in ("//host/share/file", "NUL", "a:stream"):
            with self.assertRaises(ValueError):
                cli._local_path(Path(path))

    def test_snapshot_and_early_refusal_do_not_read_previous_history(self):
        log = self.root / "history"
        log.write_text('{"secret":1}\n')

        def check(path, limits):
            self.asset.write_bytes(b"replaced")
            self.assertEqual(path.read_bytes(), b"input")
            return {"ok": True, "sha256": hashlib.sha256(b"input").hexdigest()}

        with (
            mock.patch.object(cli.preflight, "check_glb", side_effect=check),
            mock.patch.object(worker, "WorkerClient") as client,
        ):
            self.assertEqual(cli.main(self.args + ["--attempts-log", str(log)]), 2)
            client.assert_not_called()
        result = json.loads(self.out.read_text())
        self.assertEqual(result["reason"], "worker_eval_unavailable")
        self.assertEqual(result["history"], [])
        self.assertNotIn("secret", self.out.read_text())
        self.assertEqual(log.read_text(), '{"secret":1}\n')

    def test_declared_hash(self):
        job = json.loads(self.job.read_text())
        job["asset"]["sha256"] = "0" * 64
        self.job.write_text(json.dumps(job))
        with mock.patch.object(cli.preflight, "check_glb") as check:
            self.assertEqual(cli.main(self.args), 2)
            check.assert_not_called()

    def test_atomic_cleanup(self):
        old = self.out.with_suffix(".json.tmp")
        old.write_text("unchanged")
        cli.write_json_atomic(self.out, {"n": 1})
        before = set(self.root.iterdir())
        with self.assertRaises(RuntimeError), cli._atomic_output(self.out) as dest:
            dest.write(b"partial")
            raise RuntimeError
        self.assertEqual(before, set(self.root.iterdir()))
        self.assertEqual(old.read_text(), "unchanged")
        self.assertEqual(json.loads(self.out.read_text()), {"n": 1})

    def test_export_and_reimport(self):
        sha = hashlib.sha256(b"edited").hexdigest()
        wc = mock.Mock()

        def export(op, args, expect_state):
            Path(args["path"]).write_bytes(b"edited")
            return {
                "ok": True,
                "state": worker.make_state("base", {}),
                "result": {"sha256": sha, "path": args["path"]},
            }

        wc.call.side_effect = export
        path, digest = cli._export_snapshot(wc, self.root, {}, "base")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        with self.assertRaises(ValueError):
            cli._export_snapshot(wc, self.root, {}, "base")
        report = {
            "valid": True,
            "complete": True,
            "preflight": {"ok": True, "sha256": sha},
            "summary": {"violation_count": 0, "preflight_ok": True},
            "violations": [],
        }

        def spawn(cmd, *args, **kwargs):
            Path(cmd[-1]).write_text(json.dumps(report))
            return mock.Mock(**{"wait.return_value": 0})

        with (
            mock.patch.object(cli, "find_blender", return_value="blender"),
            mock.patch.object(worker, "_WindowsJobObject"),
            mock.patch.object(worker, "spawn_owned", side_effect=spawn),
            mock.patch.object(worker, "kill_process_tree"),
        ):
            rc, loaded, _ = cli._run_fresh_check_glb("blender", path, self.job)
        self.assertEqual(loaded, report)
        self.assertEqual(cli._validate_report(rc, loaded, sha), 0)
        for changes in (
            {"complete": 1},
            {"valid": False},
            {"summary": {"preflight_ok": True}},
            {"violations": [{}]},
            {"ok": False},
            {"preflight": {"ok": True, "sha256": "old"}},
        ):
            with self.assertRaises(ValueError):
                cli._validate_report(0, {**report, **changes}, sha)
        for rc in (1, 2, -1):
            with self.assertRaises(ValueError):
                cli._validate_report(rc, report, sha)

    def test_redirected_or_wrong_digest(self):
        for result in ({"path": str(self.asset)}, {"sha256": "wrong"}):
            with tempfile.TemporaryDirectory() as td:
                wc = mock.Mock()

                def export(op, args, expect_state):
                    Path(args["path"]).write_bytes(b"edited")
                    return {
                        "ok": True,
                        "state": worker.make_state("base"),
                        "result": {"path": args["path"], **result},
                    }

                wc.call.side_effect = export
                with self.assertRaises(ValueError):
                    cli._export_snapshot(wc, Path(td), {}, "base")


class WorkerTests(unittest.TestCase):
    def serve(self, frames, **kwargs):
        output = io.StringIO()
        server = worker.WorkerServer(**kwargs)
        self.assertEqual(server.serve_streams(io.StringIO(frames), output), 0)
        return [json.loads(line, parse_constant=self.fail) for line in output.getvalue().splitlines()]

    def test_oversized_frame_discards_suffix_and_recovers(self):
        ping = '{"id":2,"op":"ping"}\n'
        with mock.patch.object(worker, "MAX_FRAME_BYTES", 512):
            bad, wide, good = self.serve(
                " " * 1026 + '{"op":"shutdown"}\n'
                + '{"op":"ping","x":"' + "é" * 256 + '"}\n'
                + ping.rjust(512)
            )
        for reply in (bad, wide):
            self.assertEqual(reply["error"]["code"], "bad_json")
        self.assertTrue(good["result"]["pong"])

    def test_bad_json_recovery(self):
        values = ("NaN", "Infinity", "-Infinity", "1e999", "[", "[" * 2000)
        frames = "".join('{"op":"ping","args":{"x":' + v + '}}\n' for v in values)
        *errors, good = self.serve(frames + '{"op":"ping"}\n')
        self.assertEqual([r["error"]["code"] for r in errors], ["bad_json"] * len(values))
        self.assertTrue(good["result"]["pong"])

    def test_invalid_handler_reply_retires_worker(self):
        for value in (float("nan"), float("inf"), -float("inf"), object()):
            with self.subTest(value=value):
                reply, = self.serve(
                    '{"id":1,"op":"probe"}\n{"op":"ping"}\n',
                    handler=lambda *_: {"score": value},
                )
                self.assertEqual(reply["id"], 1)
                self.assertEqual(reply["error"]["code"], "invalid_reply")

    def test_client_rejects_nonfinite_result(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            with self.subTest(token=token):
                client = worker.WorkerClient()
                frame = json.dumps({"id": 1, "ok": True, "state": worker.make_state(None),
                                    "result": "TOKEN"}).replace('"TOKEN"', token)
                client._proc = mock.Mock(stdin=io.StringIO(), stdout=io.StringIO(frame + "\n"))
                client._proc.poll.return_value = None
                with self.assertRaisesRegex(worker.WorkerCrashedError, "non-JSON"):
                    client._send_raw("ping", {}, None, 2)

    def test_no_fake_load(self):
        server = worker.WorkerServer()
        for op in ("load", "eval", "export_glb"):
            reply = server.handle_request({"op": op, "args": {"path": "fake"}})
            self.assertEqual(reply["error"]["code"], "worker_eval_unavailable")
        with (
            mock.patch.object(subprocess, "Popen") as popen,
            self.assertRaises(worker.WorkerError),
        ):
            worker.WorkerClient().start()
        popen.assert_not_called()

    def test_transactional_controls(self):
        def fail(op, args, server):
            server.controls.clear()
            raise ValueError("dirty")

        server = worker.WorkerServer(test_stub=True)
        server.handle_request(
            {"op": "load", "args": {"path": "x", "controls": {"x": 1}}}
        )
        initial = server.state
        for op in ("load", "set_controls"):
            reply = server.handle_request(
                {
                    "op": op,
                    "args": {"path": "y", "controls": {"x": 2, "z": float("inf")}},
                }
            )
            self.assertEqual(reply["error"]["code"], "non_finite")
            self.assertEqual(server.state, initial)
        server.handler = fail
        self.assertFalse(server.handle_request({"op": "reset"})["ok"])
        self.assertEqual(server.state, initial)
        self.assertTrue(server._should_exit)

    def test_assignment_failure(self):
        job = mock.Mock()
        job.assign.return_value = False
        with (
            mock.patch.object(worker.os, "name", "nt"),
            mock.patch.object(subprocess, "Popen") as spawn,
        ):
            proc = spawn.return_value
            proc.poll.return_value = None
            with self.assertRaises(worker.WorkerError):
                worker.spawn_owned(["test"], job)
            proc.kill.assert_called_once()
            proc.wait.assert_called_once()
            job.close.assert_called_once()

    def test_group_after_leader_exit(self):
        proc = mock.Mock(pid=1234)
        proc.poll.return_value = 1
        with (
            mock.patch.object(worker.os, "name", "posix"),
            mock.patch.object(worker.os, "killpg", create=True) as kill,
            mock.patch.object(worker.signal, "SIGKILL", 9, create=True),
        ):
            worker.kill_process_tree(proc)
            kill.assert_called_once_with(1234, 9)

    def test_verbose_worker_reset_replay_and_rss(self):
        code = """
import os,sys
from tools.blender_check.worker import run_worker_server
def handle(op,args,srv):
    if op=='eval':
        sys.stderr.buffer.write(b'x'*1000000)
        sys.stderr.flush()
        return {'secret':os.getenv('STRIX_BLENDER_API_KEY')}
    return {}
run_worker_server(handler=handle)
"""
        env = dict(os.environ, STRIX_BLENDER_API_KEY="secret", HTTPS_PROXY="secret")
        self.assertNotIn("HTTPS_PROXY", worker.child_env(env))
        with worker.WorkerClient(
            cmd=[sys.executable, "-c", code], env=env, timeout_s=3
        ) as client:
            client.call(
                "load", {"path": "x", "asset_sha256": "a", "controls": {"x": 5}}
            )
            client.call("reset")
            with mock.patch.object(worker, "_get_rss_mb", return_value=1900):
                reply = client.call("eval")
            self.assertEqual(client.restart_count, 1)
            self.assertEqual(reply["state"]["controls"], {})
            self.assertIsNone(reply["result"]["secret"])
            self.assertLessEqual(len(client._stderr_tail), 8192)

    def test_failed_recovery_preserves_timeout(self):
        code = """
from tools.blender_check.worker import run_worker_server
import time
def handle(op,args,srv):
    time.sleep(20)
run_worker_server(handler=handle)
"""
        with worker.WorkerClient(
            cmd=[sys.executable, "-c", code], recovery_timeout_s=0.1
        ) as client:
            client.cmd = [sys.executable, "-c", "import time; time.sleep(20)"]
            start = time.monotonic()
            with self.assertRaisesRegex(worker.WorkerTimeoutError, "hang"):
                client.call("hang", timeout_s=0.1)
            self.assertLess(time.monotonic() - start, 5)
            self.assertIn("ping", client.recovery_error)
            self.assertFalse(client.is_alive)

    def test_blocked_write(self):
        code = """
from tools.blender_check.worker import WorkerServer
import sys,time,json
print(json.dumps(WorkerServer().handle_request(json.loads(input()))),flush=True)
time.sleep(20)
"""
        with worker.WorkerClient(
            cmd=[sys.executable, "-c", code], auto_restart_on_timeout=False
        ) as client:
            start = time.monotonic()
            with self.assertRaises(worker.WorkerTimeoutError):
                client.call("hang", {"data": "a" * 2000000}, timeout_s=0.1)
            self.assertFalse(client.is_alive)
            self.assertLess(time.monotonic() - start, 5)

    def test_idle_death_replays_acknowledged_copy(self):
        cmd = [sys.executable, worker.__file__, "--serve", "--test-stub"]
        with worker.WorkerClient(cmd=cmd) as client:
            args = {"path": "x", "asset_sha256": "a", "controls": {"jaw": 1}}
            client.call("load", args)
            args["controls"]["jaw"] = 100
            reply = client.call("set_controls", {"controls": {"jaw": 2}})
            reply["state"]["controls"]["jaw"] = 200
            client._proc.kill()
            client._proc.wait(timeout=3)
            self.assertEqual(
                client.call("get_state")["state"], worker.make_state("a", {"jaw": 2})
            )
            self.assertEqual(client.restart_count, 1)

    def test_rejected_replay_disposes_process(self):
        cmd = [sys.executable, worker.__file__, "--serve", "--test-stub"]
        with worker.WorkerClient(cmd=cmd) as client:
            client.call("load", {"path": "x", "asset_sha256": "a"})
            client.cmd = cmd[:-1]
            with self.assertRaisesRegex(
                worker.WorkerCrashedError, "Recovery rejected load"
            ):
                client.restart()
            self.assertFalse(client.is_alive)

    def test_explicit_stub(self):
        with worker.WorkerClient(
            cmd=[sys.executable, worker.__file__, "--serve", "--test-stub"]
        ) as client:
            self.assertTrue(client.call("load", {"path": "x"})["ok"])
            self.assertEqual(
                client.call("eval")["error"]["code"], "worker_eval_unavailable"
            )


if __name__ == "__main__":
    unittest.main()
