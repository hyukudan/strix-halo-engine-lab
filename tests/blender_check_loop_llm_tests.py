"""Host-only tests for inference transport and repair scheduling."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.blender_check import llm, loop, run_loop as cli, search  # noqa: E402

FINISH = {"op": "finish", "reason": "target_met"}
STEP = {"op": "step_controls", "edits": [{"control": "x", "step": 1}]}
OPT = {"op": "optimize", "controls": ["x"], "goal": "overall", "effort": "low"}


def reply(op=FINISH):
    return {"choices": [{"message": {"content": json.dumps(op)}, "finish_reason": "stop"}]}


def client(backend=None, mode="json_text", **kwargs):
    return llm.LLMClient(mode, "mock", ["x"], ["contact", "overall"], transport_fn=backend, **kwargs)


class LoopCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.path = root / "job.json"
        self.out = root / "result.json"
        self.glb = root / "input.glb"
        self.glb.write_bytes(b"input")
        self.digest = hashlib.sha256(b"input").hexdigest()
        self.job = {
            "schema_version": "1.0",
            "asset": {"path": "input.glb", "format": "glb", "sha256": self.digest.upper()},
            "frame": {"source_up": "Y", "units": "m", "expected_height_m": [1, 2]},
            "cameras": [{"id": "front", "position": [0, 0, 2], "target": [0, 0, 0],
                         "up": [0, 1, 0], "width": 64, "height": 64}],
            "regions": [{"name": "body", "object_names": ["Mesh"]}],
            "controls": [{"name": "x", "min": -1, "max": 1, "step": 1}],
            "limits": {}, "weights": {"fit": 2},
            "budgets": {"max_turns": 3, "max_evals_per_turn": 4, "timeout_s": 5, "trade_tol": 0.1},
        }

    def load(self):
        self.path.write_text(json.dumps(self.job))
        return cli._load_job(self.path)

    def test_validate_before_building_controls(self):
        for digest in (self.digest.upper(), self.digest):
            self.job["asset"]["sha256"] = digest
            self.assertEqual(self.load()["asset"]["sha256"], self.digest)
        control = self.job["controls"][0]
        self.job["controls"] = [dict(control, name=str(i)) for i in range(9)]
        with self.assertRaisesRegex(ValueError, "at most 8"):
            self.load()
        self.job["controls"].pop()
        self.assertEqual(len(cli._build_specs(self.load())), 8)
        del self.job["controls"][0]["step"]
        with self.assertRaisesRegex(ValueError, "step"):
            self.load()

    def test_valid_job_early_refusal_preserves_previous_history(self):
        self.load()
        log = self.out.with_suffix(".jsonl")
        log.write_text('{"previous":true}\n')

        def check(path, limits):
            self.glb.write_bytes(b"replaced")
            self.assertEqual(path.read_bytes(), b"input")
            return {"ok": True, "sha256": self.digest}

        with (
            patch.object(cli.worker, "EVAL_AVAILABLE", False),
            patch.object(cli.worker, "WorkerClient") as worker,
            patch.object(cli.preflight, "check_glb", side_effect=check) as preflight,
        ):
            rc = cli.main(["--job", str(self.path), "--glb", str(self.glb),
                           "--out", str(self.out), "--attempts-log", str(log)])
            self.assertEqual(rc, cli.EXIT_ERROR)
            preflight.assert_called_once()
            worker.assert_not_called()
        result = json.loads(self.out.read_text())
        self.assertEqual(result["reason"], "worker_eval_unavailable")
        self.assertEqual(result["history"], [])
        self.assertEqual(log.read_text(), '{"previous":true}\n')

    def test_invalid_job_stops_before_preflight(self):
        self.job["controls"][0]["step"] = 0
        self.path.write_text(json.dumps(self.job))
        with patch.object(cli.preflight, "check_glb") as check:
            rc = cli.main(["--job", str(self.path), "--glb", str(self.glb), "--out", str(self.out)])
            self.assertEqual(rc, cli.EXIT_ERROR)
            check.assert_not_called()
        self.assertEqual(json.loads(self.out.read_text())["reason"], "invalid_job")

    def invoke(self, op, late=False):
        self.load()
        pf = {"ok": True, "sha256": self.digest}
        now = [0]

        def check(*args, **kwargs):
            if late:
                now[0] = 6
            return 0, {"valid": True, "complete": True, "preflight": pf.copy(), "violations": [],
                       "summary": {"violation_count": 0, "preflight_ok": True}}, ""

        with (
            patch.object(cli.worker, "EVAL_AVAILABLE", True),
            patch.object(cli.worker, "WorkerClient") as worker,
            patch.object(cli, "find_blender", return_value="blender"),
            patch.object(cli.preflight, "check_glb", return_value=pf),
            patch.object(cli, "_GuardedLLMClient", return_value=client(lambda *a, **kw: reply(op))),
            patch.object(cli, "_run_fresh_check_glb", side_effect=check) as cert,
            patch.object(cli.time, "monotonic", side_effect=lambda: now[0]),
            patch.object(loop, "run_loop", wraps=loop.run_loop) as run,
        ):
            worker.return_value.call.return_value = {"ok": True, "result": {
                "tier": "T2", "valid": True, "complete": True, "topology_id": "mesh",
                "checks_run": {"fit": "ok"}, "eval_available": True, "ok": True, "score": 3, "violations": [],
                "terms": {"fit": {"value": 3, "basis": "observed"}}}}
            rc = cli.main(["--job", str(self.path), "--glb", str(self.glb), "--out", str(self.out)])
            self.assertEqual(rc, cli.EXIT_FAIL)
            cfg = run.call_args.kwargs["config"]
            self.assertEqual(cfg.job_budgets, {**self.job["budgets"], "weights": self.job["weights"]})
            self.assertEqual(cfg.term_tolerances, {"fit": 0.1})
            self.assertEqual(cert.call_count, int(late))
        return json.loads(self.out.read_text())

    def test_handoff_and_weighted_score(self):
        result = self.invoke(dict(FINISH, reason="needs_human"))
        self.assertEqual(result["status"], "needs_human")
        self.assertFalse(result["ok"])
        self.assertEqual(result["baseline_score"], 6)

    def test_late_certification_does_not_publish(self):
        result = self.invoke(FINISH, late=True)
        self.assertEqual(result["stop_reason"], "deadline")
        self.assertFalse(result["certified"])
        self.assertFalse(self.out.with_suffix(".cert.report.json").exists())


class TransportTests(unittest.TestCase):
    def test_exact_origin(self):
        for url in (
            "http://example.org",
            "https://example.org:8443",
            "https://example.org.evil",
            "https://a@example.org",
            "https://example.org%2f",
            "https://example.org?x",
        ):
            with self.subTest(url=url), patch.object(llm._NO_REDIRECT_OPENER, "open") as send:
                result = client(base_url=url, api_key="key", approved_origin="https://example.org").decide(
                    "test"
                )
                self.assertFalse(result.ok)
                send.assert_not_called()

    def test_no_implicit_authorization(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(llm._NO_REDIRECT_OPENER, "open") as send:
            self.assertFalse(client(base_url="http://localhost", api_key="key").decide("test").ok)
            send.assert_not_called()

    def test_normalize_and_bound_reads(self):
        for suffix in ("", "/", "/v1/", "/v1/v1", "/v1/chat/completions"):
            with self.subTest(suffix=suffix), patch.object(llm._NO_REDIRECT_OPENER, "open") as send:
                read = send.return_value.__enter__.return_value.read
                read.return_value = json.dumps(reply()).encode()
                url = "https://example.org:443/api" + suffix
                result = client(base_url=url, api_key="key", approved_origin="https://EXAMPLE.org").decide(
                    "test"
                )
                self.assertTrue(result.ok)
                req = send.call_args.args[0]
                self.assertEqual(req.full_url, "https://example.org:443/api/v1/chat/completions")
                self.assertEqual(req.get_header("Authorization"), "Bearer key")
                read.assert_called_once_with(llm.MAX_RESPONSE_BYTES + 1)
                llm.probe_capabilities(url)
                self.assertEqual(
                    send.call_args.args[0].full_url, "https://example.org:443/api/v1/capabilities"
                )

    def test_repair_uses_remaining_timeout(self):
        with (
            patch.object(llm.time, "monotonic", return_value=0) as clock,
            patch.object(llm._NO_REDIRECT_OPENER, "open") as send,
        ):

            def read(size):
                clock.return_value += 2
                return json.dumps(reply({})).encode()

            send.return_value.__enter__.return_value.read.side_effect = read
            client(base_url="http://localhost", timeout_s=5).decide("test")
            self.assertEqual([call.kwargs["timeout"] for call in send.call_args_list], [5, 3])

    def test_large_response(self):
        with patch.object(llm._NO_REDIRECT_OPENER, "open") as send:
            read = send.return_value.__enter__.return_value.read
            read.return_value = json.dumps(reply()).encode() + b" " * llm.MAX_RESPONSE_BYTES
            self.assertFalse(client(base_url="http://localhost").decide("test").ok)
            self.assertIn("error", llm.probe_capabilities("http://localhost"))
            self.assertTrue(all(call.args == (llm.MAX_RESPONSE_BYTES + 1,) for call in read.call_args_list))

    def test_no_proxy_or_redirect(self):
        handlers = llm._NO_REDIRECT_OPENER.handlers
        self.assertFalse(any(isinstance(h, urllib.request.ProxyHandler) and h.proxies for h in handlers))
        redirect = next(h for h in handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
        self.assertIsNone(redirect.redirect_request(None, None, 302, "", {}, "http://other"))

    def test_tool_override(self):
        for args in (FINISH, json.dumps(FINISH)):
            fn = {"name": "inspect", "arguments": args}
            response = {"choices": [{"message": {"tool_calls": [{"function": fn}]}}]}
            result = client(Mock(return_value=response), "tools").decide("test")
            self.assertFalse(result.ok)
            self.assertEqual(result.error["code"], "op_override")
            self.assertIsNone(result.op)

    def test_malformed_both_attempts(self):
        for bad in (
            None,
            [],
            {"choices": [None]},
            {"choices": [{"message": 3}]},
            {"choices": [{"message": {"tool_calls": [False]}}]},
            dict(reply(), usage=[]),
            dict(reply(), usage={"prompt_tokens": True}),
            dict(reply(), usage={"total_tokens": -1}),
            dict(reply(), usage={"completion_tokens": "3"}),
        ):
            with self.subTest(bad=bad):
                backend = Mock(return_value=bad)
                result = client(backend).decide("test")
                self.assertFalse(result.ok)
                self.assertIsNone(result.op)
                self.assertEqual(backend.call_count, 2)
                self.assertTrue(client(Mock(side_effect=[bad, reply()])).decide("test").ok)

    def test_nullable_usage(self):
        first = dict(reply({}), usage={"prompt_tokens": 2, "completion_tokens": None})
        second = dict(reply(), usage={"prompt_tokens": None, "completion_tokens": 3})
        result = client(Mock(side_effect=[first, second])).decide("test")
        self.assertTrue(result.ok)
        self.assertEqual(result.tokens, {"prompt": 2, "completion": 3, "total": 0})
        self.assertTrue(client(Mock(return_value=dict(reply(), usage=None))).decide("test").ok)


class LoopTests(unittest.TestCase):
    def run_ops(self, *ops, certify=None, evaluate=None, backend=None, **options):
        self.backend = backend or Mock(side_effect=[reply(op) for op in ops])
        self.evals = []

        def observe(vec, tier):
            self.evals.append((tier, vec["x"]))
            result = evaluate(vec, tier) if evaluate else {"score": abs(1 - vec["x"])}
            return {
                "tier": tier, "valid": True, "complete": True, "topology_id": "mesh",
                "checks_run": {"fit": "ok"}, "ok": True, "violations": [],
                "terms": {"fit": {"value": result["score"], "basis": "observed"}},
                **result,
            }

        return loop.run_loop(
            specs=[search.ControlSpec("x", -5, 5, step=1)],
            initial_controls={"x": 0},
            eval_fn=observe,
            llm_client=client(self.backend, "schema"),
            config=loop.LoopConfig(**options),
            certify_fn=certify,
        )

    def test_handoff(self):
        cert = Mock(return_value={"certified": True})
        result = self.run_ops(dict(FINISH, reason="needs_human"), certify=cert)
        self.assertEqual(result.status, "needs_human")
        self.assertFalse(result.certified)
        cert.assert_not_called()

    def test_job_cap_and_no_final_hints(self):
        result = self.run_ops(STEP, job_budgets={"max_turns": 1, "max_evals_per_turn": 4})
        self.assertEqual(result.accepted_turns, 1)
        self.assertEqual(self.evals, [("T2", 0), ("T0", 1), ("T1", 1), ("T2", 1)])
        self.assertEqual(result.work["llm"], 1)

    def test_probes_promotions_and_goal(self):
        result = self.run_ops(
            OPT,
            max_turns=1,
            job_budgets={"max_evals_per_turn": 10},
            evaluate=lambda vec, _: {"ok": True, "complete": True, "score": abs(4 - vec["x"])},
        )
        self.assertLessEqual(len(self.evals), 10)
        self.assertEqual(len(self.evals), sum(result.work[k] for k in ("T0", "T1", "T2")))
        self.assertGreater(result.work["T1"], 0)
        self.assertGreater(result.work["T2"], 1)
        self.assertIn('Goals: ["overall"]', self.backend.call_args.args[0]["messages"][0]["content"])
        self.assertEqual(result.accepted_turns, 1)

    def test_failed_t2_cannot_win(self):
        def evaluate(vec, tier):
            return {"ok": tier != "T2" or vec["x"] == 0, "complete": True, "score": abs(4 - vec["x"])}

        result = self.run_ops(OPT, evaluate=evaluate, max_turns=1)
        self.assertGreater(result.work["T2"], 1)
        self.assertEqual(result.best_controls, {"x": 0})
        self.assertEqual(result.history[0]["rejection_codes"], ["invalid_or_incomplete"])

    def test_effort_includes_probes_and_promotions(self):
        self.run_ops(OPT, max_turns=1, effort_evals={"low": 7})
        self.assertLessEqual(len(self.evals), 7)

    def test_incomplete_promotion(self):
        result = self.run_ops(STEP, FINISH, max_evals_per_turn=3)
        self.assertEqual(result.history[0]["rejection_codes"], ["evaluation_limit"])
        self.assertEqual(result.stop_reason, "finish:target_met")
        self.assertEqual(len(self.evals), 3)
        self.assertEqual(result.accepted_turns, 0)

    def test_repair_reserves_certification(self):
        cert = Mock(return_value={"certified": True})
        result = self.run_ops({}, FINISH, max_work=3, certify=cert)
        self.assertEqual(result.stop_reason, "work_limit")
        self.assertEqual(result.work["llm"], 1)
        self.assertEqual(result.work["certify"], 1)
        self.assertTrue(result.certified)
        cert.assert_called_once_with({"x": 0})

    def test_repair_charged(self):
        result = self.run_ops({}, FINISH, max_work=3)
        self.assertEqual(result.work["llm"], 2)
        self.assertTrue(result.history[0]["repaired"])

    def test_deadline_before_repair(self):
        with patch.object(loop.time, "monotonic", return_value=0) as clock:

            def slow(payload):
                clock.return_value = 9
                return {}

            cert = Mock(return_value={"certified": True})
            result = self.run_ops(backend=Mock(side_effect=slow), certify=cert, job_budgets={"timeout_s": 10})
            self.assertEqual(result.stop_reason, "deadline")
            self.assertEqual(self.backend.call_count, 1)
            cert.assert_called_once()

    def test_late_certification(self):
        with patch.object(loop.time, "monotonic", return_value=0) as clock:

            def slow(vec):
                clock.return_value = 11
                return {"certified": True}

            result = self.run_ops(FINISH, certify=slow, timeout_s=10)
            self.assertFalse(result.certified)
            self.assertEqual(result.stop_reason, "deadline")

    def test_checkpoint_before_failed_certification(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "attempts.jsonl"
            with self.assertRaisesRegex(RuntimeError, "cert failed"):
                self.run_ops(
                    STEP,
                    max_turns=1,
                    attempts_log_path=str(log),
                    certify=Mock(side_effect=RuntimeError("cert failed")),
                )
            self.assertEqual(
                json.loads(log.read_text())["checkpoint"], {"controls": {"x": 1}, "certified": False}
            )

    def test_edit_feedback(self):
        result = self.run_ops(STEP, STEP, FINISH)
        prompts = [call.args[0]["messages"][0]["content"] for call in self.backend.call_args_list]
        accepted, rejected = [
            json.loads(p.split("Current feedback: ")[1].splitlines()[0]) for p in prompts[1:]
        ]
        self.assertEqual(accepted["terms"]["fit"], [1, 0])
        self.assertEqual(accepted["score"]["best"], 1)
        self.assertEqual(accepted["score"]["retained"], 0)
        self.assertEqual(
            rejected["edits"][0], {"control": "x", "step": 1, "steps": 1, "pre": 1, "trial": 2, "retained": 1}
        )
        self.assertEqual(rejected["rejection_codes"], ["insufficient_gain", "trade_exceeded"])
        self.assertEqual(result.best_controls, {"x": 1})

    def test_real_pair_inspection(self):
        pair = {"code": "contact_penetration", "region": "lid-eye", "measured": 1, "limit": 0.1}
        op = {"op": "inspect", "check": "contact", "region": "lid-eye"}
        result = self.run_ops(op, FINISH, evaluate=lambda *_: {"score": 1, "ok": True, "violations": [pair]})
        self.assertEqual(result.history[0]["inspect"]["matches"], [pair])
        self.assertIn('"pair":"lid-eye"', self.backend.call_args.args[0]["messages"][0]["content"])

    def test_relative_excess(self):
        failures = [
            {"code": "boundary_edges", "measured": 2, "limit": 0},
            {"code": "inverted_shell", "measured": -1, "limit": 0},
            {"code": "contact_penetration", "measured": 0.5, "limit": 0.1},
            {"code": "scale_out_of_range", "measured": 210, "limit": [100, 200]},
        ]
        doc = json.loads(llm.format_feedback(turn=1, decision="test", state_label="", failures=failures))
        self.assertEqual([v["check"] for v in doc["why"]], ["contact", "topology", "normals"])


if __name__ == "__main__":
    unittest.main()
