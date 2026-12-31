"""Host-only regressions for the evidence gate and bounded search."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.blender_check import gate, search


def report(error=4):
    return {
        "valid": True, "complete": True, "topology_id": "mesh",
        "checks_run": {"geometry": "ok"}, "violations": [],
        "terms": {
            "front": {"basis": "observed", "value": error, "unit": "px", "sample": "left"},
            "side": {"basis": "observed", "value": 8, "unit": "px"},
            "guess": {"basis": "estimated", "value": 10},
        },
    }


class GateTests(unittest.TestCase):
    def test_literal_contract_on_each_arm(self):
        for index in range(3):
            for field, value in (
                ("valid", 1), ("complete", "yes"), ("ok", 1), ("incomplete", True),
                ("topology_id", ""), ("topology_id", "other"), ("checks_run", []),
                ("checks_run", {}), ("checks_run", {"geometry": "error"}),
                ("checks_run", {"geometry": True}), ("violations", {}),
            ):
                with self.subTest(index=index, field=field, value=value):
                    arms = [report(), report(), report(2)]
                    arms[index][field] = value
                    self.assertEqual(gate.decide(*arms)["decision"], "reject")
            for field in ("valid", "complete", "topology_id", "checks_run"):
                arms = [report(), report(), report(2)]
                del arms[index][field]
                self.assertEqual(gate.decide(*arms)["decision"], "reject")

    def test_disappearing_error_never_earns_gain(self):
        for index in range(3):
            arms = [report(), report(), report()]
            del arms[index]["terms"]["side"]
            result = gate.decide(*arms)
            self.assertIn("observations_changed", result["reasons"])
            self.assertIsNone(result["j_gain"])

    def test_observation_identity_and_numbers(self):
        for field, value in (
            ("sample", "right"), ("sample", math.nan), ("unit", "m"), ("basis", "estimated"),
            ("value", True), ("value", math.inf), ("value", math.nan),
            ("value", 10 ** 400), ("value", "1"),
        ):
            trial = report(1)
            trial["terms"]["front"][field] = value
            self.assertEqual(gate.decide(report(), report(), trial)["decision"], "reject")

    def test_policy_and_overflow(self):
        for policy in (
            {"required_checks": ["absent"]}, {"required_checks": "geometry"},
            {"trade_tol": math.inf}, {"min_gain": -1}, {"min_gain": False},
            {"weights": []}, {"weights": {"unknown": 1}}, {"weights": {"guess": 1}},
            *({"weights": {"front": w}} for w in (0, -1, True, "1", math.nan, math.inf, 1e308)),
        ):
            with self.subTest(policy=policy):
                self.assertEqual(gate.decide(report(), report(), report(1), policy)["decision"], "reject")

    def test_positive_gain_and_raw_trade_limits(self):
        trial = report()
        trial["terms"]["guess"]["value"] = 0
        self.assertEqual(gate.decide(report(), report(), trial, {"min_gain": 0})["decision"], "reject")
        trial["terms"]["front"]["value"] = 2
        trial["terms"]["side"]["value"] = 9
        policy = {"weights": {"front": 2}, "trade_tol": 0.9}
        result = gate.decide(report(), report(), trial, policy)
        self.assertEqual(result["j_gain"], 3)
        self.assertEqual(result["trades"][0]["term"], "side")
        self.assertEqual(result["decision"], "reject")
        policy["trade_tol"] = 1
        self.assertEqual(gate.decide(report(), report(), trial, policy)["decision"], "accept")


def evaluation(score):
    return {"ok": True, "complete": True, "score": score}


X = search.ControlSpec("x", -1, 1)


class SearchTests(unittest.TestCase):
    def assert_no_winner(self, result):
        self.assertFalse(result.improved)
        self.assertFalse(result.best_eval["ok"])
        self.assertIsNone(result.t2_eval)
        self.assertEqual(result.best_controls, {"x": 0})
        self.assertEqual(result.best_tier, "")

    def test_both_t2_required(self):
        for baseline in (True, False):
            for bad in (
                {"ok": True, "score": 1}, {"complete": False}, {"complete": 1},
                {"ok": 1}, {"checks_run": []}, {"tier": "T1"}, {"incomplete": True}, {"score": True},
                {"score": math.inf}, {"score": math.nan}, {"score": 10 ** 400},
            ):
                def evaluate(vec, tier):
                    if tier == "T2" and (vec["x"] == 0) == baseline:
                        return {"ok": True, "score": 5 - vec["x"], **bad}
                    return evaluation(5 - vec["x"])

                with self.subTest(baseline=baseline, bad=bad):
                    self.assert_no_winner(search.pattern_search([X], {}, evaluate))

    def test_explicit_loop_completion_and_cached_reference(self):
        cache = search.EvalCache(("x",))

        def evaluate(vec, tier):
            return {"ok": True, "incomplete": False, "score": 5 - vec["x"]}

        cache.evaluate({"x": 0.0}, "T2", evaluate)
        result = search.pattern_search([X], {"x": 0.0}, evaluate, cache=cache)
        self.assertTrue(result.improved)
        self.assertEqual(result.cache_stats["hits"], 1)
        self.assertEqual(result.cache_stats["evals_by_tier"]["T2"], 2)

    def test_no_lower_tier_fallback(self):
        for failed in ("T0", "T1", "T2", "disabled"):
            def evaluate(vec, tier):
                return {"ok": False} if tier == failed else evaluation(3 - vec["x"])

            self.assert_no_winner(search.pattern_search([X], {}, evaluate, run_t2=failed != "disabled"))

    def test_symmetric_unique_poll_and_t2_runner_up(self):
        calls = []

        def evaluate(vec, tier):
            x = vec["x"]
            calls.append((x, tier))
            if tier == "T2":
                return evaluation({0: 100, 1: 101, -1: 99}[x])
            return evaluation({0: 5, 1: 1, -1: 2}[x])

        result = search.pattern_search([X], {}, evaluate)
        self.assertEqual(calls[:3], [(0, "T0"), (1, "T0"), (-1, "T0")])
        self.assertEqual(calls[-3:], [(0, "T2"), (1, "T2"), (-1, "T2")])
        self.assertEqual(result.cache_stats["hits"], 0)
        self.assertEqual(result.best_controls, {"x": -1})
        self.assertEqual(result.best_score, 99)
        self.assertEqual(result.best_tier, "T2")

    def test_invalid_leader_does_not_hide_runner_up(self):
        for failed in ("T1", "T2"):
            def evaluate(vec, tier):
                if vec["x"] == 1 and tier == failed:
                    return {"ok": False}
                return evaluation({0: 5, 1: 1, -1: 2}[vec["x"]])

            result = search.pattern_search([X], {}, evaluate, t1_top_k=1 if failed == "T1" else 2)
            self.assertEqual(result.best_controls, {"x": -1})

    def test_budget_does_not_bias_sign(self):
        for limit in (0, 1, 2):
            result = search.pattern_search([X], {}, lambda v, t: evaluation(-v["x"]), max_evals=limit)
            self.assertLessEqual(result.evals_used, limit)
            self.assert_no_winner(result)

    def test_unknown_flat_and_one_sided(self):
        for spec, fn in (
            (X, lambda v, t: evaluation(math.nan if v["x"] > 0 else 0)),
            (search.ControlSpec("x", 0, 0), lambda v, t: evaluation(0)),
        ):
            hint = search.compute_sensitivity([spec], {}, fn)["x"]
            self.assertIsNone(hint["sign"])
            self.assertIsNone(hint["d_score"])
            self.assertEqual(hint["hint"], "unknown")
        flat = search.compute_sensitivity([X], {}, lambda v, t: evaluation(0))["x"]
        self.assertEqual(flat["sign"], 0)
        bound = search.compute_sensitivity([X], {"x": 1}, lambda v, t: evaluation(v["x"]), metric_key="m")["x"]
        self.assertEqual(bound["d_score"], 1)
        self.assertIsNone(bound["d_metric"])
        self.assertIn("unknown", bound["hint"])


class CacheTests(unittest.TestCase):
    def test_namespace_and_isolation(self):
        cache = search.EvalCache(("x",))

        def evaluate(vec, tier):
            return evaluation(1)

        first, _ = cache.evaluate({}, "T0", evaluate)
        first["score"] = 8
        self.assertEqual(cache.evaluate({}, "T0", evaluate), (evaluation(1), True))
        for field in ("asset_id", "job_id", "evaluator_id", "pose_id"):
            setattr(cache, field, "changed")
            self.assertFalse(cache.evaluate({}, "T0", evaluate)[1])
        self.assertFalse(cache.evaluate({}, "T1", evaluate)[1])
        self.assertFalse(cache.evaluate({"y": 2}, "T1", evaluate)[1])
        self.assertFalse(cache.evaluate({}, "T1", lambda v, t: evaluation(2))[1])

    def test_failed_evaluation_retried(self):
        cache = search.EvalCache(("x",))
        replies = iter([{"ok": False}, evaluation(math.nan), {**evaluation(1), "complete": False}, evaluation(2)])

        def evaluate(vec, tier):
            return next(replies)

        for _ in range(4):
            self.assertFalse(cache.evaluate({}, "T2", evaluate)[1])
        self.assertTrue(cache.evaluate({}, "T2", evaluate)[1])

    def test_lru_and_byte_limit(self):
        def evaluate(vec, tier):
            return evaluation(vec["x"])

        cache = search.EvalCache(("x",), max_entries=2)
        for x in (1, 2, 1, 3):
            cache.evaluate({"x": x}, "T0", evaluate)
        self.assertEqual(cache.stats()["entries"], 2)
        self.assertFalse(cache.evaluate({"x": 2}, "T0", evaluate)[1])
        size = cache.stats()["bytes"] // 2
        for limit, count in ((size, 1), (size - 1, 0)):
            cache = search.EvalCache(("x",), max_bytes=limit)
            for x in (1, 2):
                cache.evaluate({"x": x}, "T0", evaluate)
            self.assertLessEqual(cache.stats()["bytes"], limit)
            self.assertEqual(cache.stats()["entries"], count)


if __name__ == "__main__":
    unittest.main()
