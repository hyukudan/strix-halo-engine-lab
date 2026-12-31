#!/usr/bin/env python3
"""Pure-Python unit tests for ``tools/blender_check/`` P1a + P1b.

Requires NO Blender and NO GPU. Tests:
  1. Runtime schema generator emits ONLY server-allowed keywords (no
     minimum/maximum/pattern/oneOf/strict) and tools schema omits strict/tool_choice.
  2. Strict validator rejects invalid ops, duplicate controls, out-of-enum steps,
     unknown controls/goals/reasons, extra fields, and truncated length replies.
  3. All 3 transports (schema, tools, json_text) produce identical normalized
     ``{op, ...}`` through mock backends, enforce transport rules, handle multiple
     tool calls, and perform at most 1 repair attempt (never on length truncation).
  4. Compact feedback formatter stays strictly < 1536 bytes, strips all
     vertex/face indices, keeps top-3 worst failures, formats terms as
     [best, candidate], and includes sensitivity hints.
  5. Inner search repairs a synthetic perturbed quadratic objective with
     memoization, compares incumbent and finalist at T2, enforces <= 8 controls, and
     computes exact finite-difference sensitivity signs.
  6. Outer loop stops after 2 non-accepts, rejects bad LLM calls safely,
     restores best state on reject, handles finish -> fresh-process certification,
     and writes a valid JSONL attempts log.
  7. Worker subprocess protocol: fd 1 protection, ping/load/set_controls/get_state,
     stale expect_state rejection, clean EOF exit, recycle policy, and
     parent timeout + process tree kill/restart recovery.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Set

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.blender_check import llm, loop, search, worker  # noqa: E402


def _collect_schema_keys(node: Any, out: Set[str]) -> None:
    """Recursively collect JSON Schema structural keywords (skipping property names)."""
    if isinstance(node, dict):
        for k, v in node.items():
            out.add(k)
            if k == "properties" and isinstance(v, dict):
                # Property names are user field names, recurse into their schema values only
                for prop_schema in v.values():
                    _collect_schema_keys(prop_schema, out)
            elif k in ("items",):
                _collect_schema_keys(v, out)
            elif k == "anyOf" and isinstance(v, list):
                for item in v:
                    _collect_schema_keys(item, out)
    elif isinstance(node, list):
        for item in node:
            _collect_schema_keys(item, out)


class TestSchemaAndValidator(unittest.TestCase):
    CONTROLS = ["jaw_width", "eye_height", "lid_curve"]
    GOALS = ["outline_front", "outline_side", "eyes", "mouth"]

    def test_schema_uses_only_allowed_keywords(self) -> None:
        schema = llm.build_op_schema(self.CONTROLS, self.GOALS, morphs=["blink", "smile"])
        keys: Set[str] = set()
        _collect_schema_keys(schema, keys)

        forbidden = llm.FORBIDDEN_SCHEMA_KEYWORDS
        self.assertTrue(keys.isdisjoint(forbidden), f"Forbidden keywords found: {keys & forbidden}")
        extra = keys - llm.ALLOWED_SCHEMA_KEYWORDS
        self.assertFalse(extra, f"Unexpected schema keywords found: {extra}")
        self.assertIn("anyOf", keys)
        self.assertIn("const", keys)
        self.assertIn("enum", keys)
        self.assertIn("additionalProperties", keys)

    def test_tools_schema_has_no_strict_or_forbidden_keywords(self) -> None:
        tools = llm.build_tools_schema(self.CONTROLS, self.GOALS)
        self.assertEqual(len(tools), 4)
        for tool in tools:
            self.assertEqual(tool["type"], "function")
            fn = tool["function"]
            self.assertNotIn("strict", fn)
            self.assertNotIn("strict", tool)
            params_keys: Set[str] = set()
            _collect_schema_keys(fn["parameters"], params_keys)
            self.assertTrue(params_keys.isdisjoint(llm.FORBIDDEN_SCHEMA_KEYWORDS))

    def test_validator_accepts_valid_ops(self) -> None:
        cases = [
            {"op": "step_controls", "edits": [{"control": "jaw_width", "step": 2}, {"control": "eye_height", "step": -1}]},
            {"op": "optimize", "controls": ["jaw_width", "eye_height"], "goal": "eyes", "effort": "low"},
            {"op": "inspect", "check": "contact", "region": "eyelid_L", "morph": "blink"},
            {"op": "finish", "reason": "target_met"},
        ]
        for obj in cases:
            ok, norm, err = llm.validate_operation(
                obj, controls=self.CONTROLS, goals=self.GOALS, morphs=["blink", "smile"]
            )
            self.assertTrue(ok, f"Expected valid for {obj}, got err={err}")
            self.assertEqual(norm["op"], obj["op"])  # type: ignore[index]

    def test_validator_rejects_bad_ops(self) -> None:
        bad_cases = [
            ("unknown_op", {"op": "exec_python", "code": "print(1)"}),
            ("extra_fields", {"op": "finish", "reason": "target_met", "extra": 1}),
            ("duplicate_control", {"op": "step_controls", "edits": [{"control": "jaw_width", "step": 1}, {"control": "jaw_width", "step": 2}]}),
            ("duplicate_control", {"op": "optimize", "controls": ["jaw_width", "jaw_width"], "goal": "eyes"}),
            ("invalid_step", {"op": "step_controls", "edits": [{"control": "jaw_width", "step": 3}]}),
            ("invalid_step", {"op": "step_controls", "edits": [{"control": "jaw_width", "step": True}]}),
            ("unknown_control", {"op": "step_controls", "edits": [{"control": "nope", "step": 1}]}),
            ("invalid_edits", {"op": "step_controls", "edits": []}),
            ("unknown_goal", {"op": "optimize", "controls": ["jaw_width"], "goal": "not_a_goal"}),
            ("unknown_reason", {"op": "finish", "reason": "looks_fine"}),
        ]
        for expected_code, obj in bad_cases:
            ok, norm, err = llm.validate_operation(obj, controls=self.CONTROLS, goals=self.GOALS)
            self.assertFalse(ok, f"Expected rejection for {obj}")
            self.assertIsNone(norm)
            self.assertEqual(err["code"], expected_code, f"For {obj}, got {err}")  # type: ignore[index]


class TestThreeTransports(unittest.TestCase):
    CONTROLS = ["jaw_width", "eye_height"]
    GOALS = ["outline_front", "eyes"]

    def test_all_three_transports_produce_identical_op(self) -> None:
        expected_op = {"op": "optimize", "controls": ["jaw_width", "eye_height"], "goal": "eyes"}
        captured: Dict[str, Dict[str, Any]] = {}

        def schema_backend(payload: Dict[str, Any]) -> Dict[str, Any]:
            captured["schema"] = payload
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(expected_op)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }

        def tools_backend(payload: Dict[str, Any]) -> Dict[str, Any]:
            captured["tools"] = payload
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "optimize", "arguments": json.dumps({"controls": ["jaw_width", "eye_height"], "goal": "eyes"})}},
                            {"function": {"name": "finish", "arguments": json.dumps({"reason": "target_met"})}},
                        ],
                    },
                }],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            }

        def json_text_backend(payload: Dict[str, Any]) -> Dict[str, Any]:
            captured["json_text"] = payload
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": f"```json\n{json.dumps(expected_op)}\n```"}}],
                "usage": {"prompt_tokens": 14, "completion_tokens": 7, "total_tokens": 21},
            }

        results = {}
        for mode, fn in [("schema", schema_backend), ("tools", tools_backend), ("json_text", json_text_backend)]:
            client = llm.LLMClient(mode=mode, model="mock", controls=self.CONTROLS, goals=self.GOALS, transport_fn=fn)
            dec = client.decide("test prompt")
            self.assertTrue(dec.ok, f"mode={mode} failed: {dec.error}")
            results[mode] = dec.op
            if mode == "tools":
                self.assertEqual(len(dec.ignored_tool_calls), 1)

        self.assertEqual(results["schema"], expected_op)
        self.assertEqual(results["tools"], expected_op)
        self.assertEqual(results["json_text"], expected_op)

        # Verify server contract constraints per mode
        self.assertIn("response_format", captured["schema"])
        self.assertNotIn("tools", captured["schema"])

        self.assertIn("tools", captured["tools"])
        self.assertNotIn("response_format", captured["tools"])
        self.assertNotIn("tool_choice", captured["tools"])
        self.assertNotIn("parallel_tool_calls", captured["tools"])

        self.assertEqual(len(captured["json_text"]["messages"]), 1)
        self.assertEqual(captured["json_text"]["messages"][0]["role"], "user")
        self.assertIsInstance(captured["json_text"]["messages"][0]["content"], str)
        self.assertNotIn("tools", captured["json_text"])
        self.assertNotIn("response_format", captured["json_text"])

    def test_truncated_length_reply_is_discarded_without_repair(self) -> None:
        calls = 0

        def backend(payload: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal calls
            calls += 1
            return {
                "choices": [{"finish_reason": "length", "message": {"content": '{"op":"optimize","cont'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            }

        client = llm.LLMClient(mode="json_text", model="mock", controls=self.CONTROLS, goals=self.GOALS, transport_fn=backend)
        dec = client.decide("prompt")
        self.assertFalse(dec.ok)
        self.assertEqual(dec.error["code"], "truncated_length")  # type: ignore[index]
        self.assertFalse(dec.repaired)
        self.assertEqual(calls, 1, "Must NEVER attempt repair on finish_reason=='length'")

    def test_single_repair_attempt_succeeds(self) -> None:
        replies = [
            '{"op":"step_controls","edits":[{"control":"jaw_width","step":3}]}',  # invalid step 3
            '{"op":"step_controls","edits":[{"control":"jaw_width","step":2}]}',  # valid step 2
        ]
        seen_prompts: List[str] = []

        def backend(payload: Dict[str, Any]) -> Dict[str, Any]:
            seen_prompts.append(payload["messages"][0]["content"])
            content = replies[len(seen_prompts) - 1]
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }

        client = llm.LLMClient(mode="schema", model="mock", controls=self.CONTROLS, goals=self.GOALS, transport_fn=backend)
        dec = client.decide("prompt")
        self.assertTrue(dec.ok)
        self.assertTrue(dec.repaired)
        self.assertEqual(len(seen_prompts), 2)
        self.assertIn("invalid_step", seen_prompts[1])
        self.assertEqual(dec.op, {"op": "step_controls", "edits": [{"control": "jaw_width", "step": 2}]})


class TestFeedbackFormatter(unittest.TestCase):
    def test_feedback_under_1536_bytes_and_no_indices(self) -> None:
        failures = [
            {
                "check": "contact",
                "pair": "eyelid_L/eyeball_L",
                "depth_mm": 0.8 + i * 0.2,
                "limit_mm": 0.2,
                "basis": "measured",
                "vertex_indices": [1, 2, 3, 4, 5],
                "faces": [10, 11, 12],
                "msg": f"penetration near vertex 1234 and face 5678 " + ("x" * 200),
            }
            for i in range(6)
        ]
        text = llm.format_feedback(
            turn=2,
            decision="rejected",
            state_label="best is still turn 1",
            failures=failures,
            score_best=0.412,
            score_candidate=0.371,
            min_gain=0.01,
            terms={"outline_front_p95_px": [6.1, 4.0], "eyes_px": [3.2, 3.1]},
            controls={f"ctrl_{i}": {"now": float(i), "min": -20.0, "max": 20.0} for i in range(12)},
            sensitivity={"eye_height": {"hint": "raises contact depth"}, "lid_curve": {"hint": "lowers contact depth"}},
            turns_left=2,
        )
        raw_bytes = text.encode("utf-8")
        self.assertLess(len(raw_bytes), llm.MAX_FEEDBACK_BYTES)
        parsed = json.loads(text)
        self.assertLessEqual(len(parsed["why"]), 3)
        self.assertNotIn("vertex_indices", text)
        self.assertNotIn("faces", text)
        self.assertIsNone(re.search(r"\b(vertex|face)\s+#?\d+\b", text, re.I))
        self.assertEqual(parsed["terms"]["eyes_px"], [3.2, 3.1])
        self.assertIn("eye_height", parsed["sensitivity"])


class TestInnerSearch(unittest.TestCase):
    def test_pattern_search_repairs_quadratic_with_memoization_and_tiers(self) -> None:
        specs = [
            search.ControlSpec("a", -10.0, 10.0, step=1.0),
            search.ControlSpec("b", -10.0, 10.0, step=1.0),
            search.ControlSpec("c", -10.0, 10.0, step=1.0),
        ]
        target = {"a": 4.0, "b": -3.0, "c": 2.0}
        tier_calls = {"T0": 0, "T1": 0, "T2": 0}

        def eval_fn(ctrl: Dict[str, float], tier: str) -> Dict[str, Any]:
            tier_calls[tier] += 1
            score = sum((ctrl[k] - target[k]) ** 2 for k in target)
            return {"ok": True, "complete": True, "score": score, "terms": {"quad": score}, "violations": []}

        cache = search.EvalCache(names=("a", "b", "c"))
        start = {"a": -5.0, "b": 6.0, "c": -4.0}
        cache.evaluate(start, "T0", eval_fn)
        res = search.pattern_search(
            specs,
            start,
            eval_fn,
            max_evals=60,
            step_schedule=(4, 2, 1),
            t1_top_k=3,
            run_t2=True,
            cache=cache,
        )
        self.assertTrue(res.improved)
        self.assertEqual(res.best_score, 0.0)
        self.assertEqual(res.best_controls, target)
        self.assertEqual(tier_calls["T2"], 2, "T2 must compare the incumbent and best finalist")
        self.assertLessEqual(tier_calls["T1"], 3)
        self.assertGreater(res.cache_stats["hits"], 0)

    def test_sensitivity_exact_signs(self) -> None:
        specs = [
            search.ControlSpec("x", -10.0, 10.0, step=1.0),
            search.ControlSpec("y", -10.0, 10.0, step=1.0),
        ]

        def eval_fn(ctrl: Dict[str, float], tier: str) -> Dict[str, Any]:
            # score = (x - 5)^2 + (y + 5)^2
            # at (0, 0): d/dx = -10 (< 0), d/dy = +10 (> 0)
            score = (ctrl["x"] - 5.0) ** 2 + (ctrl["y"] + 5.0) ** 2
            return {"ok": True, "score": score}

        hints = search.compute_sensitivity(specs, {"x": 0.0, "y": 0.0}, eval_fn)
        self.assertEqual(hints["x"]["sign"], -1)
        self.assertAlmostEqual(hints["x"]["d_score"], -10.0, places=5)
        self.assertEqual(hints["y"]["sign"], 1)
        self.assertAlmostEqual(hints["y"]["d_score"], 10.0, places=5)

    def test_search_rejects_more_than_8_controls(self) -> None:
        specs = [search.ControlSpec(f"c{i}", -1.0, 1.0, step=1.0) for i in range(9)]
        with self.assertRaisesRegex(ValueError, "^At most 8 controls allowed, got 9$"):
            search.pattern_search(specs, {}, lambda c, t: {"ok": True, "score": 0.0})


def _report(score, tier="T2"):
    return {
        "ok": True, "valid": True, "complete": True, "tier": tier, "score": score,
        "topology_id": "mesh", "checks_run": {"contact": "ok"}, "violations": [],
        "terms": {"fit": {"basis": "observed", "value": score}},
    }


class TestLoopEvidence(unittest.TestCase):
    step = {"op": "step_controls", "edits": [{"control": "x", "step": 1}]}
    finish = {"op": "finish", "reason": "target_met"}
    optimize = {"op": "optimize", "controls": ["x"], "goal": "overall", "effort": "high"}

    def run_ops(self, evaluate, *ops, **options):
        replies = iter(ops)
        self.restored = []
        self.certified = []

        def backend(payload):
            return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(next(replies))}}]}

        return loop.run_loop(
            specs=[search.ControlSpec("x", -10, 10, step=1)], initial_controls={"x": 0},
            eval_fn=evaluate, config=loop.LoopConfig(max_turns=len(ops), **options),
            llm_client=llm.LLMClient("schema", "mock", ["x"], ["overall"], transport_fn=backend),
            restore_fn=self.restored.append, certify_fn=self.certified.append,
        )

    def test_strict_gate(self):
        base = _report(2)
        for change in ({"topology_id": "other"}, {"valid": False}, {"checks_run": {"uv": "ok"}},
                       {"terms": {"fit": {"basis": "estimated", "value": 0}}},
                       {"terms": base["terms"]}, {"tier": "T1"}, {"complete": False}):
            with self.subTest(change=change):
                candidate = dict(_report(1), **change)
                self.assertFalse(loop.evaluate_gate(base, base, candidate, min_gain=0)[0])

    def test_observed_trades(self):
        base, trial = _report(3), _report(1)
        for report, value in ((base, 0), (trial, 0.25)):
            report["terms"]["eyes"] = {"basis": "observed", "value": value}
        for tol, expected in (({}, False), ({"eyes": 0.1}, False), ({"eyes": 0.25}, True)):
            self.assertEqual(loop.evaluate_gate(base, base, trial, term_tolerances=tol)[0], expected)

    def test_bad_baseline_never_ready(self):
        for key in ("valid", "tier", "complete", "checks_run", "terms", "topology_id"):
            with self.subTest(key=key):
                report = _report(1)
                del report[key]
                result = self.run_ops(lambda *_: report, self.finish)
                self.assertEqual(result.stop_reason, "invalid_baseline")
                self.assertEqual(result.work["llm"], 0)
                self.assertEqual(self.certified, [])

    def test_manual_promotion_requires_each_tier(self):
        for bad in ("T0", "T1", "T2"):
            for change in ({"tier": "wrong"}, {"complete": False}):
                def evaluate(vec, tier):
                    report = _report(1 - vec["x"], tier)
                    if vec["x"] and tier == bad:
                        report.update(change)
                    return report

                result = self.run_ops(evaluate, self.step, max_evals_per_turn=4)
                self.assertEqual(result.accepted_turns, 0)
                self.assertEqual(result.work["T2"], 1 + int(bad == "T2"))

    def test_inspections_preserve_streak(self):
        inspect = {"op": "inspect", "check": "contact", "region": "face"}
        result = self.run_ops(lambda v, t: _report(v["x"] ** 2, t),
                              self.step, inspect, inspect, self.finish)
        self.assertEqual(result.stop_reason, "finish:target_met")
        self.assertEqual(result.work["inspect"], 2)
        self.assertEqual([r["non_accept_streak"] for r in result.history], [1, 1, 1, 1])

    def test_invalid_promotions_cannot_overspend_effort(self):
        def evaluate(vec, tier):
            report = _report(vec["x"] ** 2 if tier == "T2" else 10 - vec["x"], tier)
            if tier == "T1" and vec["x"] >= 8:
                report["complete"] = False
            return report

        result = self.run_ops(evaluate, self.optimize, self.finish, effort_evals={"high": 18})
        self.assertEqual(result.stop_reason, "finish:target_met")
        self.assertEqual(result.history[0]["rejection_codes"], ["evaluation_limit"])
        self.assertEqual(sum(result.work[t] for t in ("T0", "T1", "T2")), 18)

    def test_short_manual_step_rejects_only_one_turn(self):
        result = self.run_ops(lambda v, t: _report(1 - v["x"], t),
                              self.step, self.step, max_evals_per_turn=3)
        self.assertEqual(result.history[0]["rejection_codes"], ["evaluation_limit"])
        self.assertEqual(result.history[1]["decision"], "accepted")

    def test_losing_search_and_short_budget_continue(self):
        for limit in (3, 16):
            result = self.run_ops(lambda v, t: _report(v["x"] ** 2, t),
                                  self.optimize, self.finish, max_evals_per_turn=limit)
            self.assertEqual(result.history[0]["decision"], "rejected")
            self.assertEqual(result.stop_reason, "finish:target_met")
            self.assertEqual(self.restored[1], {"x": 0})
            self.assertLessEqual(sum(result.work[t] for t in ("T0", "T1", "T2")), limit)
            if limit == 16:
                self.assertEqual(result.work["T2"], 5)


class TestOuterLoop(unittest.TestCase):
    def test_stops_after_two_non_accepts_and_restores_best(self) -> None:
        specs = [search.ControlSpec("x", -10.0, 10.0, step=1.0)]
        restored: List[Dict[str, float]] = []

        def eval_fn(ctrl: Dict[str, float], tier: str) -> Dict[str, Any]:
            # Already optimal at x=0; any move worsens score
            score = ctrl["x"] ** 2
            return _report(score, tier)

        replies = [
            json.dumps({"op": "step_controls", "edits": [{"control": "x", "step": 2}]}),  # worse -> reject #1
            "not valid json at all",  # invalid -> repair
            "still not valid json",   # invalid -> reject #2 -> stop!
        ]
        idx = 0

        def backend(payload: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal idx
            content = replies[min(idx, len(replies) - 1)]
            idx += 1
            return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}

        client = llm.LLMClient(mode="json_text", model="mock", controls=["x"], goals=["outline_front"], transport_fn=backend)
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "attempts.jsonl")
            cfg = loop.LoopConfig(max_turns=6, max_non_accepts=2, attempts_log_path=log_path, certify_on_exit=False)
            res = loop.run_loop(
                specs=specs,
                initial_controls={"x": 0.0},
                eval_fn=eval_fn,
                llm_client=client,
                config=cfg,
                restore_fn=lambda c: restored.append(dict(c)),
            )
            self.assertEqual(res.stop_reason, "no_progress")
            self.assertEqual(res.turns_run, 2)
            self.assertEqual(res.non_accept_streak, 2)
            self.assertEqual(res.best_controls, {"x": 0.0})
            # Initial restore + restore after turn 1 + restore after turn 2
            self.assertEqual(len(restored), 3)
            self.assertTrue(all(r == {"x": 0.0} for r in restored))
            with open(log_path, "r", encoding="utf-8") as fh:
                lines = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual(len(lines), 2)

    def test_optimize_then_finish_triggers_certification(self) -> None:
        specs = [
            search.ControlSpec("a", -10.0, 10.0, step=1.0),
            search.ControlSpec("b", -10.0, 10.0, step=1.0),
        ]
        target = {"a": 3.0, "b": -2.0}
        cert_calls: List[Dict[str, float]] = []

        def eval_fn(ctrl: Dict[str, float], tier: str) -> Dict[str, Any]:
            score = sum((ctrl[k] - target[k]) ** 2 for k in target)
            return _report(score, tier)

        ops = [
            {"op": "optimize", "controls": ["a", "b"], "goal": "eyes", "effort": "high"},
            {"op": "finish", "reason": "target_met"},
        ]
        idx = 0

        def backend(payload: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal idx
            content = json.dumps(ops[idx])
            idx += 1
            return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}

        client = llm.LLMClient(mode="schema", model="mock", controls=["a", "b"], goals=["eyes"], transport_fn=backend)
        res = loop.run_loop(
            specs=specs,
            initial_controls={"a": -2.0, "b": 4.0},
            eval_fn=eval_fn,
            llm_client=client,
            config=loop.LoopConfig(max_turns=5, min_gain=0.01),
            certify_fn=lambda ctrl: (cert_calls.append(dict(ctrl)) or {"certified": True, "score": 0.0}),
        )
        self.assertTrue(res.certified)
        self.assertEqual(res.stop_reason, "finish:target_met")
        self.assertEqual(res.best_controls, target)
        self.assertEqual(res.accepted_turns, 1)
        self.assertEqual(cert_calls, [target])


class TestWorkerProtocol(unittest.TestCase):
    def _worker_cmd(self, extra_args: List[str] | None = None) -> List[str]:
        script = os.path.join(REPO_ROOT, "tools", "blender_check", "worker.py")
        return [sys.executable, script, "--serve", *(extra_args or [])]

    def test_worker_ping_load_stale_state_and_recycle(self) -> None:
        with worker.WorkerClient(cmd=self._worker_cmd(["--test-stub", "--max-loads", "2"]), max_loads=2, timeout_s=5.0) as w:
            r_ping = w.call("ping")
            self.assertTrue(r_ping["ok"])
            first_pid = r_ping["result"]["pid"]

            r_load = w.call("load", {"path": "dummy.glb", "asset_sha256": "abc123", "controls": {"a": 1.0}})
            self.assertTrue(r_load["ok"])
            good_digest = r_load["state"]["digest"]

            # Valid expect_state succeeds
            r_set = w.call("set_controls", {"controls": {"a": 2.0}}, expect_state=good_digest)
            self.assertTrue(r_set["ok"])

            # Stale expect_state rejected
            r_stale = w.call("set_controls", {"controls": {"a": 3.0}}, expect_state=good_digest)
            self.assertFalse(r_stale["ok"])
            self.assertEqual(r_stale["error"]["code"], "stale_state")

            # Second load hits max_loads=2; third load recycles subprocess
            r_load2 = w.call("load", {"path": "dummy2.glb", "asset_sha256": "def456"})
            self.assertTrue(r_load2["ok"])
            r_load3 = w.call("load", {"path": "dummy3.glb", "asset_sha256": "ghi789"})
            self.assertTrue(r_load3["ok"])
            r_ping2 = w.call("ping")
            self.assertGreaterEqual(w.restart_count, 1)
            self.assertNotEqual(r_ping2["result"]["pid"], first_pid)

    def test_stdout_protection_redirects_noise_to_stderr(self) -> None:
        # Subprocess calls protect_stdout(), prints noisy glTF log to stdout,
        # and writes clean JSON protocol line to the duplicated fd.
        code = (
            "import json, sys; "
            f"sys.path.insert(0, {REPO_ROOT!r}); "
            "from tools.blender_check.worker import protect_stdout; "
            "proto = protect_stdout(); "
            "print('INFO: Data are loaded, start creating Blender stuff'); "
            "proto.write(json.dumps({'ok': True}) + '\\n'); proto.flush()"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=5)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(proc.stdout.strip()), {"ok": True})
        self.assertIn("INFO: Data are loaded", proc.stderr)

    def test_timeout_kills_and_restarts_worker_restoring_state(self) -> None:
        # Inline worker script that sleeps on op=='hang'
        code = (
            "import sys, time\n"
            f"sys.path.insert(0, {REPO_ROOT!r})\n"
            "from tools.blender_check.worker import run_worker_server\n"
            "def h(op, args, srv):\n"
            "    if op == 'hang':\n"
            "        time.sleep(10)\n"
            "    return {'ok': True}\n"
            "raise SystemExit(run_worker_server(handler=h))\n"
        )
        with worker.WorkerClient(cmd=[sys.executable, "-c", code], timeout_s=5.0, auto_restart_on_timeout=True) as w:
            r_load = w.call("load", {"path": "x.glb", "asset_sha256": "deadbeef", "controls": {"jaw": 5.0}})
            self.assertTrue(r_load["ok"])
            old_pid = w.call("ping")["result"]["pid"]

            with self.assertRaises(worker.WorkerTimeoutError):
                w.call("hang", timeout_s=0.4)

            self.assertEqual(w.restart_count, 1)
            new_state = w.call("get_state")["result"]
            new_pid = w.call("ping")["result"]["pid"]
            self.assertNotEqual(new_pid, old_pid)
            self.assertEqual(new_state["state"]["asset_sha256"], "deadbeef")
            self.assertEqual(new_state["state"]["controls"], {"jaw": 5.0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
