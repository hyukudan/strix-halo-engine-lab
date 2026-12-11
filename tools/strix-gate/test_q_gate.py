import contextlib
import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import q_gate as gate


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


class TestQGate(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.classes = {}
        self.tasks = {}
        self.tokens = {}
        self.plan = {
            "schema": "strix-q-gate-plan/v2",
            "moe": False,
            "seed": 42,
            "setup_sha256": sha("setup"),
            "config_sha256": {arm: sha(arm) for arm in gate.ARMS},
            "dev_sha256": [sha("dev")],
            "items": {},
            "windows": {},
        }
        for cls in gate.CLASSES:
            for i in range(800):
                case = f"{cls}-{i}"
                self.classes[case] = cls
                prompt_sha = sha(case)
                self.plan["items"][case] = {"prompt_sha256": prompt_sha, "hard": i < 100}
                row = self.record(case, prompt_sha)
                self.tasks[case] = row
                row.update(warm=True, order=list(gate.ARMS[i % 4:] + gate.ARMS[:i % 4]))
                for arm, evidence in row["arms"].items():
                    evidence.update(correct=i >= 30 or arm == gate.CAND, tokens=100,
                                    wall_ms_to_answer=50 + gate.ARMS.index(arm))
        self.window("w", 10)

    def record(self, case, input_sha):
        return {"case": case, "input_sha256": input_sha, "setup_sha256": self.plan["setup_sha256"],
                "arms": {arm: {"config_sha256": self.plan["config_sha256"][arm]} for arm in gate.ARMS}}

    def window(self, case, token):
        labels = np.full(40, token)
        (self.root / f"{case}.ids").write_text(" ".join(map(str, labels)), encoding="utf-8")
        win = dict(context_length=1, context_ids_sha256=gate.ids_digest(np.array([4])),
                   labels_length=len(labels), labels_sha256=gate.ids_digest(labels))
        win["window_input_sha256"] = gate.window_digest(**win)
        self.plan["windows"][case] = win
        row = self.record(case, win["window_input_sha256"])
        row.update(win)
        self.tokens[case] = row
        for record in row["arms"].values():
            record.update(triggered=[], logits_sha256=[sha("logits")] * 40, top1=[0] * 40, nll=[2.] * 40)
        row["arms"][gate.CAND]["triggered"] = [0, 1]
        row["arms"][gate.RAND]["triggered"] = gate.random_positions(case, 40, 2, self.plan["seed"])

    def run_gate(self, expected, corrupt_hash=False):
        paths = {name: self.root / name for name in ("plan", "classes", "tasks", "manifest", "tokens")}
        paths["classes"].write_text(json.dumps(self.classes), encoding="utf-8")
        self.plan["classes_sha256"] = hashlib.sha256(paths["classes"].read_bytes()).hexdigest()
        paths["plan"].write_text(json.dumps(self.plan), encoding="utf-8")
        for name, rows in (("tasks", self.tasks), ("tokens", self.tokens)):
            paths[name].write_text("\n".join(json.dumps(row) for row in rows.values()), encoding="utf-8")
        paths["manifest"].write_text("".join(f"{case} 40 {case}.ids\n" for case in self.plan["windows"]),
                                     encoding="utf-8")
        plan_sha = "0" * 64 if corrupt_hash else hashlib.sha256(paths["plan"].read_bytes()).hexdigest()
        argv = ["--plan-sha256", plan_sha, "--routes", str(self.root)]
        for name, path in paths.items():
            argv.extend((f"--{name}", str(path)))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = gate.main(argv)
        self.assertEqual(code, gate.EXIT.get(expected, 2), err.getvalue() or out.getvalue())
        if expected == "ERROR":
            return err.getvalue()
        result = json.loads(out.getvalue())
        self.assertEqual(result["state"], expected)
        return result

    def test_pass_and_wall_time(self):
        result = self.run_gate("PASS")
        for cls in gate.CLASSES:
            row = result["classes"][cls]
            self.assertEqual(row["state"], "PASS")
            self.assertEqual(row["comparisons"]["Ref"]["wins"], 30)
            self.assertEqual(row["comparisons"]["Ref"]["losses"], 0)
            self.assertEqual(row["wall_ms_to_answer"]["Cand"], {"median": 51, "p90": 51})
        self.assertEqual(result["token_integrity"]["windows"][0]["non_triggered"], 38)

    def test_each_class_vetoes_independently(self):
        for cls in gate.CLASSES:
            with self.subTest(cls=cls):
                records = [self.tasks[f"{cls}-{i}"]["arms"]["Cand"] for i in range(51)]
                for record in records:
                    record["correct"] = False
                result = self.run_gate("FAIL")
                self.assertEqual(result["classes"][cls]["state"], "FAIL")
                self.assertTrue(all(row["state"] == "PASS"
                                    for key, row in result["classes"].items() if key != cls))
                for record in records:
                    record["correct"] = True

    def test_insufficient_pairs(self):
        del self.tasks["math-799"]
        result = self.run_gate("UNRESOLVED")
        self.assertEqual(result["classes"]["math"]["rows"], 799)

    def test_full_but_inconclusive_factual_class(self):
        for i in range(1, 30):
            self.tasks[f"factual-{i}"]["arms"]["Cand"]["correct"] = False
        self.tasks["factual-30"]["arms"]["Cand"]["correct"] = False
        result = self.run_gate("UNRESOLVED")
        self.assertLess(result["classes"]["factual"]["comparisons"]["Ref"]["ci95"][0], 0)

    def test_length_ceiling_with_unchanged_total_budget(self):
        for i in range(800):
            self.tasks[f"code_edit-{i}"]["arms"]["Cand"]["tokens"] = 103 if i < 720 else 73
        row = self.run_gate("FAIL")["classes"]["code_edit"]
        self.assertEqual(row["tokens"]["total"], 1)
        self.assertFalse(row["checks"]["length_tail"])

    def test_length_ceiling_on_total(self):
        self.tasks["math-799"]["arms"]["Cand"]["tokens"] = 101
        row = self.run_gate("FAIL")["classes"]["math"]
        self.assertFalse(row["checks"]["length_total"])
        self.assertTrue(row["checks"]["length_tail"])

    def test_early_stop_floor(self):
        for i in range(30, 39):
            self.tasks[f"long_reason-{i}"]["arms"]["Cand"].update(correct=False, tokens=59)
        row = self.run_gate("FAIL")["classes"]["long_reason"]
        self.assertEqual(row["tokens"]["early_stop_losses"], 9)
        self.assertFalse(row["checks"]["early_stop"])
        self.assertTrue(row["checks"]["gain_over_Ref"])

    def test_reject_zero_contrast_control_with_triggers(self):
        self.tokens["w"]["arms"]["Null-Pass0"]["triggered"] = [0]
        self.assertIn("must bypass", self.run_gate("ERROR"))

    def test_reject_altered_task_control_ids(self):
        arms = self.tasks["math-0"]["arms"]
        for arm in (gate.REF, gate.PASS0):
            arms[arm]["ids"] = [5] * arms[arm]["tokens"]
        arms[gate.PASS0]["ids"][-1] = 4
        self.assertIn("Null-Pass0 changed generated IDs", self.run_gate("ERROR"))

    def test_reject_altered_structural_control(self):
        control = self.tokens["w"]["arms"][gate.PASS0]
        for key, value in (("logits_sha256", sha("altered")), ("top1", 1), ("nll", 99.)):
            with self.subTest(key=key):
                original = control[key][0]
                control[key][0] = value
                self.assertIn("Null-Pass0: bit-exact parity failed", self.run_gate("ERROR"))
                control[key][0] = original
        control["nll"].pop()
        self.assertIn("invalid or unpaired", self.run_gate("ERROR"))

    def test_reject_changed_context_same_labels(self):
        row = self.tokens["w"]
        row["context_ids_sha256"] = gate.ids_digest(np.array([5]))
        self.assertIn("context or labels", self.run_gate("ERROR"))
        row["input_sha256"] = row["window_input_sha256"] = gate.window_digest(
            1, row["context_ids_sha256"], 40, row["labels_sha256"])
        self.assertIn("context or labels", self.run_gate("ERROR"))

    def test_window_cross_language_vector_and_legacy_refusal(self):
        self.assertEqual(gate.window_digest(1, gate.ids_digest(np.array([4])), 10,
                                            gate.ids_digest(np.array([1, 2, 3, 4, 5, 6, 0, 1, 2, 3]))),
                         "1761ab833d5e798bbc36179a47b41bf2d163cdddcb6854322462ca1fd26f316f")
        self.plan["schema"] = "strix-q-gate-plan/v1"
        self.assertIn("schema", self.run_gate("ERROR"))

    def test_reject_swapped_manifest_labels(self):
        (self.root / "w.ids").write_text("11 " * 40, encoding="utf-8")
        self.assertIn("token labels", self.run_gate("ERROR"))

    def test_detect_nontriggered_bit_change_with_equal_nll_and_top1(self):
        self.tokens["w"]["arms"]["Cand"]["logits_sha256"][2] = sha("different logits")
        self.assertIn("bit-exact parity failed", self.run_gate("ERROR"))

    def test_reject_random_control_with_wrong_selection_even_at_same_rate(self):
        rand = self.tokens["w"]["arms"]["Null-Rand"]
        rand["triggered"] = [38, 39] if rand["triggered"] != [38, 39] else [0, 1]
        self.assertIn("seeded sample", self.run_gate("ERROR"))

    def test_reject_unfrozen_plan(self):
        self.assertIn("expected SHA-256", self.run_gate("ERROR", corrupt_hash=True))

    def test_r4_holds_suspect_and_outlier(self):
        self.window("other", 11)
        self.window("outlier", 12)
        for record in self.tokens["outlier"]["arms"].values():
            record["nll"] = [10.] * 40
        self.tokens["w"]["arms"]["Cand"]["nll"][:2] = [1., 1.]
        receipt = self.run_gate("HOLD")["token_integrity"]
        self.assertEqual(receipt["off_distribution"], ["outlier"])
        self.assertTrue(next(w for w in receipt["windows"] if w["name"] == "w")["reference_suspect"])

    def test_moe_route_control(self):
        self.plan["moe"] = True

        def routes(arm, ids):
            header = b"STXROUT1" + struct.pack("<II", 1, 0)
            record = struct.pack("<IIII", 0, len(ids), 1, 0)
            payload = struct.pack(f"<{len(ids)}I{len(ids)}f", *ids, *([1.] * len(ids)))
            (self.root / f"w.{arm}.routes").write_bytes(header + record + payload)

        routes("Ref", [1, 1])
        routes("Null-Rand", [2, 1])
        routes("Cand", [2, 1])
        self.run_gate("PASS")
        routes("Cand", [2, 2])
        result = self.run_gate("FAIL")
        self.assertEqual(result["token_integrity"]["windows"][0]["route_flips"]["ratio"], 2)

    def test_sign_test_handles_large_discordance(self):
        self.assertAlmostEqual(gate.exact_sign_p(10, 0), 2 / 1024)
        self.assertEqual(gate.exact_sign_p(8000, 8000), 1.0)
        self.assertLess(gate.exact_sign_p(8000, 6000), 1e-20)


if __name__ == "__main__":
    unittest.main()
