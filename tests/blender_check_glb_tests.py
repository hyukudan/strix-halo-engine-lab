"""CPU-only GLB shell regressions. No Blender installation needed."""

import json
import sys
import tempfile
from unittest import mock
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tools/blender_check"), *sys.path]):
    import check_glb as cli


class Bulk(list):
    def foreach_get(self, field, dest):
        dest[:] = np.asarray([getattr(row, field) for row in self]).ravel()


def points(coords):
    return Bulk(NS(co=p, normal=(1, 0, 1)) for p in coords)


class ShellTests(unittest.TestCase):
    def setUp(self):
        self.coords = [(0, 0, 0), (1, 0, -1), (0, 1, 0)]
        self.layer = NS(data=Bulk(NS(uv=p) for p in [(0, 0), (1, 0), (0, 1)]))
        self.mesh = NS(
            vertices=points(self.coords),
            calc_loop_triangles=Mock(),
            loop_triangles=Bulk([NS(vertices=(0, 1, 2), loops=(0, 1, 2))]),
            corner_normals=Bulk(NS(vector=v) for v in np.eye(3)),
            uv_layers=NS(active=self.layer),
            shape_keys=None,
        )
        self.obj = NS(type="MESH", name="jaw", matrix_world=np.eye(4), data=self.mesh)
        self.context = NS(
            scene=NS(objects=[self.obj, NS(type="EMPTY", name="rig")]), evaluated_depsgraph_get=Mock()
        )
        self.bpy = NS(
            context=self.context,
            data=NS(objects=[self.obj, NS(type="MESH", name="helper")]),
            ops=NS(wm=Mock(), import_scene=Mock()),
        )
        stub = patch.dict(sys.modules, bpy=self.bpy)
        stub.start()
        self.addCleanup(stub.stop)

    def extract(self):
        (part,) = cli._extract_parts_from_blender({})
        return part

    def test_reflection_and_scene_only(self):
        self.obj.matrix_world = np.diag([-2.0, 1.0, 4.0, 1.0])
        self.obj.matrix_world[:3, 3] = [3, 4, 5]
        part = self.extract()
        np.testing.assert_array_equal(part.faces, [[0, 2, 1]])
        np.testing.assert_array_equal(part.uvs, [[[0, 0], [0, 1], [1, 0]]])
        np.testing.assert_array_equal(part.corner_normals, [[[-1, 0, 0], [0, 0, 1], [0, 1, 0]]])
        np.testing.assert_allclose(part.normals[0], np.array([-2, 0, 1]) / np.sqrt(5))
        report = cli._evaluate([part], {})
        self.assertEqual(report["metrics"]["parts"]["jaw/jaw"]["pivot_m"], [3, 4, 5])
        self.assertNotIn("uv_flipped", report["summary"]["violation_codes"])
        strict = cli._evaluate([part], {"uv": {"allow_flipped_islands": False}})
        self.assertIn("uv_flipped", strict["summary"]["violation_codes"])

    def test_uv_once_and_zero_area(self):
        np.testing.assert_array_equal(self.extract().uvs, [[[0, 0], [1, 0], [0, 1]]])
        strict = cli._evaluate([self.extract()], {"uv": {"allow_flipped_islands": False}})
        self.assertNotIn("uv_flipped", strict["summary"]["violation_codes"])
        self.layer.data[2].uv = (0, 0)
        self.assertIn("uv_zero_area", cli._evaluate([self.extract()], {})["summary"]["violation_codes"])

    def test_reject_bad_geometry(self):
        for face in [(-1, 1, 2), (0, 1, 3), (0, 0, 1)]:
            self.mesh.loop_triangles[0].vertices = face
            with self.assertRaises(ValueError):
                self.extract()
        self.mesh.loop_triangles[0].vertices = (0, 1, 2)
        self.mesh.vertices[0].co = (np.nan, 0, 0)
        with self.assertRaises(ValueError):
            self.extract()
        self.mesh.vertices = points(self.coords)
        self.mesh.loop_triangles.clear()
        with self.assertRaises(ValueError):
            self.extract()
        self.context.scene.objects.clear()
        with self.assertRaises(ValueError):
            self.extract()

    def test_singular(self):
        self.obj.matrix_world[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "singular"):
            self.extract()

    def test_unresolved_items(self):
        part = self.extract()
        self.assertTrue(cli._evaluate([part], {})["complete"])
        for job in [
            {"regions": [{"name": "jaw", "object_names": ["jaw", "missing"]}]},
            {"frame": {"up_regions": ["jaw", "missing"]}},
            {"frame": {"front_regions": ["jaw", "jaw"]}},
            {"contact_pairs": [{"name": "hit", "region_a": "jaw", "region_b": "missing"}]},
            {"controls": [{"name": "open", "morph": "missing"}]},
            {"morphs": {"key_pairs": [["a", "b"]]}},
            {"references": [{"id": "ref", "camera_id": "cam"}], "cameras": [{"id": "cam"}]},
        ]:
            with self.subTest(job=job):
                self.assertFalse(cli._evaluate([part], job)["complete"])

    def test_evaluated_reset_and_release(self):
        root = NS(data=points(self.coords))
        key = NS(
            name="open", relative_key=root, vertex_group="", mute=False, data=points(self.coords), value=0.7
        )
        self.mesh.shape_keys = NS(use_relative=True, animation_data=None, key_blocks=[root, key])
        self.obj.evaluated_get = Mock(return_value=self.obj)
        self.obj.to_mesh_clear = Mock()

        def evaluated():
            self.assertEqual(key.value, 0)
            self.mesh.vertices[0].co = (0, 0, 0.01)
            return self.mesh

        self.obj.to_mesh = evaluated
        part = self.extract()
        self.assertFalse(part.basis_vertices.flags.writeable)
        self.assertIn("morph_nonzero_at_zero", cli._evaluate([part], {})["summary"]["violation_codes"])
        self.mesh.loop_triangles.clear()
        with self.assertRaises(ValueError):
            self.extract()
        self.assertEqual(self.obj.to_mesh_clear.call_count, 2)
        self.assertEqual(key.value, 0.7)

    def test_named_hinge(self):
        hinge = self.context.scene.objects[1]
        hinge.name = "hinge"
        hinge.matrix_world = np.eye(4)
        hinge.matrix_world[:3, 3] = [1, 2, 3]
        self.assertEqual(cli._scene_anchors(self.context.scene), {"hinge": [1, 2, 3]})

    def test_missing_contact_key(self):
        a, b = self.extract(), self.extract()
        b.name = b.region = "other"
        job = {
            "contact_pairs": [{"name": "hit", "region_a": "jaw", "region_b": "other", "mode": "intersection", "morph_name": "open"}]
        }
        self.assertFalse(cli._evaluate([a, b], job)["complete"])
        a.morphs["open"] = np.zeros_like(a.vertices)
        self.assertTrue(cli._evaluate([a, b], job)["complete"])

    def test_single_collapse_once_with_or_without_requested_midpoint(self):
        part = self.extract()
        part.morphs["a"] = -2 * part.vertices
        for values in ([], [0, 0.5, 0.5, 1]):
            report = cli._evaluate([part], {"morphs": {"sample_values": values}})
            rows = [v for v in report["violations"] if v["morph"] == "a" and v["value"] == 0.5]
            self.assertEqual(len(rows), 1, rows)

    def test_disjoint_keys_unresolved(self):
        a, b = self.extract(), self.extract()
        b.name = b.region = "other"
        a.morphs["a"] = np.zeros_like(a.vertices)
        b.morphs["b"] = np.zeros_like(b.vertices)
        report = cli._evaluate([a, b], {"morphs": {"key_pairs": [["a", "b"]]}})
        self.assertEqual(report["checks_run"]["keys/a/b"], "unresolved")
        self.assertFalse(report["complete"])

    def test_paired_interior_collapse(self):
        part = self.extract()
        delta = np.zeros_like(part.vertices)
        delta[1] = -part.vertices[1]
        part.morphs = {"a": delta, "b": delta}
        report = cli._evaluate([part], {"morphs": {"key_pairs": [["a", "b"], ["b", "a"]], "sample_values": [0.5]}})
        self.assertEqual(report["checks_run"]["keys/a/b"], "ok")
        self.assertNotIn("keys/b/a", report["checks_run"])
        self.assertIn(("a+b", 0.5), [(v["morph"], v["value"]) for v in report["violations"]])

    def test_cancelled(self):
        self.bpy.ops.import_scene.gltf.return_value = {"CANCELLED"}
        with (
            patch.object(Path, "read_text", return_value="{}"),
            patch.object(cli.preflight, "check_glb", return_value={"ok": True}),
            patch.object(cli, "_write_json_atomic"),
            patch.object(cli, "_extract_parts_from_blender") as extract,
        ):
            self.assertEqual(cli.main(["cli", "--glb", "a", "--job", "b", "--out", "c"]), 2)
            extract.assert_not_called()


class DirectAdmission(unittest.TestCase):
    def setUp(self):
        from blender_check_mcp_tests import _make_minimal_glb, _minimal_job
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.asset = Path(tmp.name) / "fixture.glb"
        self.job = self.asset.with_suffix(".json")
        self.spec = _minimal_job()
        _make_minimal_glb(self.asset)
        self.argv = ["cli", "--glb", str(self.asset), "--job", str(self.job),
                     "--out", str(self.job.parent / "report.json")]

    def test_output_cannot_replace_inputs(self):
        self.job.write_text(json.dumps(self.spec))
        alias = self.asset.parent / "alias"
        alias.hardlink_to(self.asset)
        for path in (self.asset, self.job, alias):
            original = path.read_bytes()
            with patch.object(cli.preflight, "snapshot_file") as snapshot:
                self.assertEqual(cli.main([*self.argv[:-1], str(path)]), 2)
                snapshot.assert_not_called()
            self.assertEqual(path.read_bytes(), original)

    def test_random_sibling_preserves_predictable_tmp(self):
        out = Path(self.argv[-1])
        sentinel = out.with_suffix(".json.tmp")
        sentinel.write_text("untouched")
        cli._write_json_atomic(out, {"ok": True})
        self.assertEqual(json.loads(out.read_text()), {"ok": True})
        self.assertEqual(sentinel.read_text(), "untouched")

    def test_failed_publication_clears_stale_report_and_temp(self):
        out = Path(self.argv[-1])
        bpy = Mock()
        bpy.ops.import_scene.gltf.return_value = {"FINISHED"}
        bpy.context.scene.objects = []
        for ok in (False, True):
            out.write_text("stale")
            report = {"metrics": {}, "summary": {"violation_count": 1}, "complete": True}
            with (
                patch.dict(sys.modules, bpy=bpy),
                patch.object(cli, "_extract_parts_from_blender"),
                patch.object(cli, "_evaluate", return_value=report),
                patch.object(Path, "replace", side_effect=OSError("write failed")) as replace,
            ):
                status = cli._check_snapshot(self.asset, {}, out, {"ok": ok, "errors": []})
                replace.assert_called_once_with(out)
            self.assertEqual(status, 2)
            self.assertFalse(out.exists())
            self.assertEqual(list(out.parent.glob("*.tmp")), [])

    def test_invalid_schema_or_digest_never_imports(self):
        bpy = mock.Mock()
        with mock.patch.dict(sys.modules, {"bpy": bpy}):
            for spec in (dict(self.spec, schema_version="unknown"),
                         dict(self.spec, asset=dict(self.spec["asset"], sha256="0" * 64))):
                self.job.write_text(json.dumps(spec))
                self.assertEqual(cli.main(self.argv), 2)
                bpy.ops.import_scene.gltf.assert_not_called()

    def test_import_reads_only_checked_bytes(self):
        self.job.write_text(json.dumps(self.spec))
        original = self.asset.read_bytes()
        check = cli.preflight.check_glb
        inspected, imported = [], []

        def swap(path, **kwargs):
            result = check(path, **kwargs)
            inspected.append(path)
            self.asset.write_bytes(b"changed")
            return result

        def capture(filepath):
            imported.append((Path(filepath), Path(filepath).read_bytes()))
            return {"CANCELLED"}

        bpy = mock.Mock()
        bpy.ops.import_scene.gltf.side_effect = capture
        with mock.patch.dict(sys.modules, {"bpy": bpy}), mock.patch.object(cli.preflight, "check_glb", swap):
            self.assertEqual(cli.main(self.argv), 2)
        self.assertEqual(len(inspected), 1)
        self.assertEqual(imported, [(inspected[0], original)])
        self.assertFalse(inspected[0].exists())


if __name__ == "__main__":
    unittest.main()
