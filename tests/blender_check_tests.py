#!/usr/bin/env python3
"""Unit and integration tests for tools/blender_check (P0a + P0b).

Runs completely without Blender using pure Python + numpy.
Set STRIX_BLENDER_NATIVE_TESTS=1 to run CPU-only Blender GLB smoke tests.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL_DIR = REPO_ROOT / "tools" / "blender_check"
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import checks  # noqa: E402
import gate  # noqa: E402
import make_fixtures  # noqa: E402
import preflight  # noqa: E402


def _find_blender() -> str | None:
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    candidates = [
        Path(r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"),
        Path(r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def _build_custom_glb(doc: dict, bin_bytes: bytes = b"") -> bytes:
    j_raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad_j = (4 - (len(j_raw) % 4)) % 4
    j_raw += b" " * pad_j
    pad_b = (4 - (len(bin_bytes) % 4)) % 4
    b_raw = bin_bytes + (b"\x00" * pad_b)
    total = 12 + 8 + len(j_raw) + 8 + len(b_raw)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(j_raw), 0x4E4F534A)
        + j_raw
        + struct.pack("<II", len(b_raw), 0x004E4942)
        + b_raw
    )


class TestPreflight(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.fixtures = make_fixtures.generate_all_fixtures(self.tmp)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_clean_glb_passes(self) -> None:
        res = preflight.check_glb(self.fixtures["clean"])
        self.assertTrue(res["ok"], f"expected clean GLB to pass: {res['errors']}")
        self.assertEqual(len(res["sha256"]), 64)
        self.assertGreater(res["stats"]["vertices"], 0)
        self.assertGreater(res["stats"]["triangles"], 0)

    def test_reject_non_glb_extension(self) -> None:
        blend_path = self.tmp / "bad.blend"
        blend_path.write_bytes(b"BLENDER-v305")
        res = preflight.check_glb(blend_path)
        self.assertFalse(res["ok"])
        self.assertIn("not_glb", {e["code"] for e in res["errors"]})

    def test_reject_bad_magic_and_length(self) -> None:
        bad = self.tmp / "bad_magic.glb"
        bad.write_bytes(b"NOPE" + b"\x00" * 20)
        res = preflight.check_glb(bad)
        self.assertFalse(res["ok"])
        self.assertIn("bad_magic", {e["code"] for e in res["errors"]})

        trunc = self.tmp / "trunc.glb"
        raw = self.fixtures["clean"].read_bytes()
        trunc.write_bytes(raw[:-4])
        res2 = preflight.check_glb(trunc)
        self.assertFalse(res2["ok"])
        self.assertIn("length_mismatch", {e["code"] for e in res2["errors"]})

    def test_reject_oversized_json(self) -> None:
        res = preflight.check_glb(self.fixtures["clean"], limits={"max_json_bytes": 16})
        self.assertFalse(res["ok"])
        self.assertIn("json_too_large", {e["code"] for e in res["errors"]})

    def test_reject_non_data_uri(self) -> None:
        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"uri": "file:///etc/passwd", "byteLength": 4}],
        }
        p = self.tmp / "evil_uri.glb"
        p.write_bytes(_build_custom_glb(doc, b"\x00\x00\x00\x00"))
        res = preflight.check_glb(p)
        self.assertFalse(res["ok"])
        self.assertIn("forbidden_uri", {e["code"] for e in res["errors"]})

        doc_rel = {
            "asset": {"version": "2.0"},
            "images": [{"uri": "../secret.png"}],
        }
        p2 = self.tmp / "rel_uri.glb"
        p2.write_bytes(_build_custom_glb(doc_rel, b""))
        res2 = preflight.check_glb(p2)
        self.assertFalse(res2["ok"])
        self.assertIn("forbidden_uri", {e["code"] for e in res2["errors"]})

    def test_reject_nan_position(self) -> None:
        verts = struct.pack("<9f", 0.0, 0.0, 0.0, float("nan"), 0.0, 0.0, 0.0, 1.0, 0.0)
        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(verts)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(verts)}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
        }
        p = self.tmp / "nan.glb"
        p.write_bytes(_build_custom_glb(doc, verts))
        res = preflight.check_glb(p)
        self.assertFalse(res["ok"])
        self.assertIn("non_finite_value", {e["code"] for e in res["errors"]})

    def test_reject_index_out_of_range(self) -> None:
        verts = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        idxs = struct.pack("<3I", 0, 1, 99)
        bin_data = verts + idxs
        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(bin_data)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(verts)},
                {"buffer": 0, "byteOffset": len(verts), "byteLength": len(idxs)},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"},
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        }
        p = self.tmp / "bad_idx.glb"
        p.write_bytes(_build_custom_glb(doc, bin_data))
        res = preflight.check_glb(p)
        self.assertFalse(res["ok"])
        self.assertIn("index_out_of_range", {e["code"] for e in res["errors"]})


class TestChecksAndFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.fixtures = make_fixtures.generate_all_fixtures(cls.tmp)
        cls.job = json.loads(cls.fixtures["job"].read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _eval(self, key: str) -> dict:
        parts = make_fixtures.load_glb_as_parts(self.fixtures[key], self.job)
        return checks.evaluate_asset(parts, self.job, frame="gltf_y_up")

    def test_clean_fixture_zero_violations(self) -> None:
        report = self._eval("clean")
        self.assertTrue(report["complete"])
        self.assertEqual(report["frame"], "gltf_y_up")
        self.assertEqual(report["units"], "m")
        self.assertEqual(
            report["summary"]["violation_count"],
            0,
            f"clean fixture had unexpected violations: {report['violations']}",
        )

    def _assert_defect(self, key: str, *expected: tuple[str, str, str | None], complete: bool = True) -> dict:
        report = self._eval(key)
        self.assertEqual(report["complete"], complete)
        self.assertCountEqual(
            [(v["code"], v["region"], v["morph"]) for v in report["violations"]],
            expected,
        )
        return report

    def test_defect_hole(self) -> None:
        self._assert_defect("defect_hole", ("boundary_edges", "head", None), ("open_shell", "head", None))

    def test_defect_local_flip(self) -> None:
        self._assert_defect(
            "defect_local_flip",
            ("winding_conflict", "head", None),
            ("normal_mismatch", "head", None),
            ("uv_flipped", "head", None),
        )

    def test_defect_full_flip(self) -> None:
        self._assert_defect(
            "defect_full_flip",
            ("inverted_shell", "eyeball_L", None),
            ("normal_mismatch", "eyeball_L", None),
            ("uv_flipped", "eyeball_L", None),
            ("contact_prerequisite", "eyelid_L/eyeball_L", "blink"),
            complete=False,
        )

    def test_defect_degenerate(self) -> None:
        self._assert_defect(
            "defect_degenerate",
            ("degenerate_tri", "head", None),
            ("collapsed_face", "head", None),
            ("open_shell", "head", None),
            ("boundary_edges", "head", None),
            ("non_manifold_edges", "head", None),
        )

    def test_defect_bad_uv(self) -> None:
        self._assert_defect("defect_bad_uv", ("uv_flipped", "head", None))

    def test_defect_scale(self) -> None:
        self._assert_defect("defect_scale", ("scale_out_of_range", "asset", None))

    def test_defect_axis(self) -> None:
        self._assert_defect("defect_axis", ("axis_up_mismatch", "asset", None))

    def test_defect_blink_contact(self) -> None:
        r = self._assert_defect(
            "defect_blink_contact",
            *[("contact_intersection", "eyelid_L/eyeball_L", "blink")] * 3,
            *[("contact_penetration", "eyelid_L/eyeball_L", "blink")] * 3,
        )
        contact = r["metrics"]["contacts"]["eyelid_L/eyeball_L"]
        self.assertIsNotNone(contact["first_fail"])
        self.assertGreater(contact["max_depth_mm"], contact["limit_mm"])

    def test_silhouette_and_landmarks(self) -> None:
        parts = make_fixtures.load_glb_as_parts(self.fixtures["clean"], self.job)
        cam = self.job["cameras"][0]
        mask_a = checks.render_silhouette_mask(parts, cam)
        same = checks.compare_silhouettes(mask_a, mask_a)
        self.assertEqual(same["iou"], 1.0)
        self.assertEqual(same["mean_px"], 0.0)
        self.assertEqual(same["p95_px"], 0.0)

        mask_shift = np.roll(mask_a, shift=3, axis=1)
        diff = checks.compare_silhouettes(mask_a, mask_shift)
        self.assertLess(diff["iou"], 1.0)
        self.assertGreater(diff["mean_px"], 0.0)
        self.assertGreater(diff["p95_px"], 0.0)

        lm_3d = {"eyes": np.array([[0.032, 0.028, 0.082], [-0.032, 0.028, 0.082]])}
        proj = checks.project_points(lm_3d["eyes"], cam)
        ref_2d = {"eyes": (proj + np.array([[2.0, 0.0], [0.0, 4.0]])).tolist()}
        lm_res = checks.check_landmarks(lm_3d, cam, ref_2d, basis="observed")
        self.assertEqual(lm_res["eyes"]["basis"], "observed")
        self.assertAlmostEqual(lm_res["eyes"]["mean_px"], 3.0, places=3)
        self.assertAlmostEqual(lm_res["eyes"]["max_px"], 4.0, places=3)

    def test_determinism_three_runs(self) -> None:
        for fixture_key in ("clean", "defect_blink_contact"):
            blobs = [
                json.dumps(self._eval(fixture_key), sort_keys=True, separators=(",", ":"))
                for _ in range(3)
            ]
            self.assertEqual(blobs[0], blobs[1], f"non-deterministic report on {fixture_key} (run 1 vs 2)")
            self.assertEqual(blobs[1], blobs[2], f"non-deterministic report on {fixture_key} (run 2 vs 3)")


class TestGate(unittest.TestCase):
    def _rep(
        self,
        *,
        valid: bool = True,
        complete: bool = True,
        topo: str = "topo-1",
        violations: list | None = None,
        terms: dict | None = None,
        checks_run: dict | None = None,
    ) -> dict:
        return {
            "valid": valid,
            "complete": complete,
            "topology_id": topo,
            "violations": violations or [],
            "terms": terms or {},
            "checks_run": checks_run if checks_run is not None else {"geometry": "ok", "contact_pairs": "ok"},
        }

    def test_accept_all_five_lines(self) -> None:
        base = self._rep(
            violations=[{"code": "boundary_edges", "region": "head", "morph": None, "value": None}],
            terms={"outline_front_p95_px": {"value": 6.0, "basis": "observed"}, "eyes_px": {"value": 3.0, "basis": "observed"}},
        )
        best = base
        cand = self._rep(
            violations=[{"code": "boundary_edges", "region": "head", "morph": None, "value": None}],
            terms={"outline_front_p95_px": {"value": 4.0, "basis": "observed"}, "eyes_px": {"value": 2.9, "basis": "observed"}},
        )
        res = gate.decide(base, best, cand, {"min_gain": 0.1, "trade_tol": 0.05, "required_checks": ["geometry", "contact_pairs"]})
        self.assertEqual(res["decision"], "accept")
        self.assertTrue(all(res["lines"].values()))

    def test_reject_invalid_and_topology_change(self) -> None:
        base = self._rep(terms={"a": {"value": 2.0, "basis": "observed"}})
        cand = self._rep(topo="topo-2", terms={"a": {"value": 1.0, "basis": "observed"}})
        res = gate.decide(base, base, cand, {"min_gain": 0.1})
        self.assertEqual(res["decision"], "reject")
        self.assertCountEqual(res["reasons"], ["topology_identity_changed"])
        self.assertFalse(res["lines"]["valid"])

    def test_defect_identity_and_severity(self):
        row = dict(key=["normal_mismatch", "L", "face", None, None], measured=2, limit=0)
        base = self._rep(violations=[row], terms={"a": {"value": 2, "basis": "observed"}})
        for change in (dict(key=["normal_mismatch", "R", "face", None, None]), dict(measured=3)):
            cand = self._rep(violations=[dict(row, **change)], terms={"a": {"value": 1, "basis": "observed"}})
            self.assertFalse(gate.decide(base, base, cand)["lines"]["no_new"])

    def test_loop_rejects_replaced_code(self):
        from tools.blender_check.loop import evaluate_gate
        row = dict(check="normals", code="normal_mismatch", region="face")
        base = dict(ok=True, score=2, violations=[row])
        cand = dict(base, score=1, violations=[dict(row, code="inverted_shell")])
        self.assertEqual(evaluate_gate(base, base, cand), (False, ["new_violations:1"]))
        cand["violations"][0]["key"] = [row["code"], None, "face", None, None]
        self.assertFalse(evaluate_gate(base, base, cand)[0])

    def test_reject_new_violation_vs_baseline(self) -> None:
        base = self._rep(terms={"a": {"value": 2.0, "basis": "observed"}})
        cand = self._rep(
            violations=[{"code": "contact_penetration", "region": "eyelid_L/eyeball_L", "morph": "blink", "value": 0.75}],
            terms={"a": {"value": 1.0, "basis": "observed"}},
        )
        res = gate.decide(base, base, cand, {"min_gain": 0.1})
        self.assertEqual(res["decision"], "reject")
        self.assertCountEqual(res["reasons"], ["new_violations:1"])
        self.assertFalse(res["lines"]["no_new"])
        self.assertEqual(len(res["new_violations"]), 1)

    def test_reject_insufficient_gain(self) -> None:
        base = self._rep(terms={"a": {"value": 2.0, "basis": "observed"}})
        cand = self._rep(terms={"a": {"value": 1.995, "basis": "observed"}})
        res = gate.decide(base, base, cand, {"min_gain": 0.01})
        self.assertEqual(res["decision"], "reject")
        self.assertCountEqual(res["reasons"], ["insufficient_gain:0.005000"])
        self.assertFalse(res["lines"]["material"])

    def test_reject_trade_beyond_tolerance(self) -> None:
        base = self._rep(
            terms={
                "outline_front": {"value": 5.0, "basis": "observed"},
                "eyes_px": {"value": 2.0, "basis": "observed"},
            }
        )
        cand = self._rep(
            terms={
                "outline_front": {"value": 3.0, "basis": "observed"},
                "eyes_px": {"value": 2.5, "basis": "observed"},
            }
        )
        res = gate.decide(base, base, cand, {"min_gain": 0.1, "trade_tol": 0.1})
        self.assertEqual(res["decision"], "reject")
        self.assertCountEqual(res["reasons"], ["trade_exceeded:1"])
        self.assertFalse(res["lines"]["no_trade"])

    def test_reject_incomplete(self) -> None:
        base = self._rep(terms={"a": {"value": 2.0, "basis": "observed"}})
        cand = self._rep(
            complete=False,
            terms={"a": {"value": 1.0, "basis": "observed"}},
            checks_run={"geometry": "ok", "contact_pairs": "not_run"},
        )
        res = gate.decide(base, base, cand, {"min_gain": 0.1, "required_checks": ["geometry", "contact_pairs"]})
        self.assertEqual(res["decision"], "reject")
        self.assertCountEqual(res["reasons"], ["incomplete_evaluation:candidate", "check_not_ok:candidate:contact_pairs"])
        self.assertFalse(res["lines"]["complete"])

    def test_estimated_alone_cannot_accept(self) -> None:
        base = self._rep(terms={"profile_est": {"value": 10.0, "basis": "estimated"}})
        cand = self._rep(terms={"profile_est": {"value": 1.0, "basis": "estimated"}})
        res = gate.decide(base, base, cand, {"min_gain": 0.01})
        self.assertEqual(res["decision"], "reject")
        self.assertCountEqual(res["reasons"], ["estimated_only_cannot_accept"])
        self.assertFalse(res["lines"]["material"])

    def test_estimated_cannot_offset_worse_observed(self) -> None:
        base = self._rep(
            terms={
                "real_obs": {"value": 2.0, "basis": "observed"},
                "profile_est": {"value": 100.0, "basis": "estimated"},
            }
        )
        cand = self._rep(
            terms={
                "real_obs": {"value": 2.2, "basis": "observed"},
                "profile_est": {"value": 0.0, "basis": "estimated"},
            }
        )
        res = gate.decide(base, base, cand, {"min_gain": 0.01, "trade_tol": 0.05})
        self.assertEqual(res["decision"], "reject")
        self.assertCountEqual(res["reasons"], ["insufficient_gain:-0.200000", "trade_exceeded:1"])
        self.assertFalse(res["lines"]["material"])
        self.assertFalse(res["lines"]["no_trade"])


@unittest.skipUnless(
    os.environ.get("STRIX_BLENDER_NATIVE_TESTS") == "1",
    "set STRIX_BLENDER_NATIVE_TESTS=1 for native Blender CPU smoke tests",
)
class TestBlenderCliOptional(unittest.TestCase):
    def setUp(self) -> None:
        self.blender = _find_blender()
        if not self.blender:
            self.fail("Native tests requested but Blender was not found")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _check(self, asset: Path, job: Path, expected_codes: list[str]) -> None:
        out = asset.with_suffix(".report.json")
        proc = subprocess.run(
            [self.blender, "--background", "--factory-startup", "--disable-autoexec", "--offline-mode",
             "--python-exit-code", "1", "--python", str(TOOL_DIR / "check_glb.py"), "--",
             "--glb", str(asset), "--job", str(job), "--out", str(out)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES=""),
            capture_output=True, text=True, errors="replace", timeout=60,
        )
        self.assertEqual(proc.returncode, int(bool(expected_codes)), proc.stdout + proc.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(report["complete"])
        self.assertEqual(report["frame"], "blender_z_up")
        self.assertCountEqual([v["code"] for v in report["violations"]], expected_codes)

    def test_blender_cpu_cli_smoke(self) -> None:
        fixtures = make_fixtures.generate_all_fixtures(self.tmp)
        self._check(fixtures["clean"], fixtures["job"], [])
        self._check(fixtures["defect_hole"], fixtures["job"], ["boundary_edges", "open_shell"])

    def test_blender_exported_cubes(self) -> None:
        for key, asset in make_fixtures.export_cube_fixtures(self.blender, self.tmp).items():
            with self.subTest(asset=key):
                job = asset.with_suffix(".json")
                job.write_text(json.dumps(make_fixtures.build_cube_job(asset.name)), encoding="utf-8")
                self._check(asset, job, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
