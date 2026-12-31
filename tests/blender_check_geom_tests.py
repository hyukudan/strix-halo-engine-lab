"""CPU-only regression cases for the shared mesh checks."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/blender_check"))
import checks as c  # noqa: E402
from job_validation import Invalid, validate_job  # noqa: E402
from make_fixtures import build_job_spec  # noqa: E402


def mesh(vertices, faces=((0, 1, 2),), **kw):
    return c.MeshPart("part", "region", np.array(vertices, float), np.array(faces, int), **kw)


def tetra():
    return mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], closed=True)


def codes(rows):
    return {v["code"] for v in rows}


CAM = dict(id="c", position=[0, 0, 0], target=[0, 0, 1], up=[0, 1, 0], width=301, height=301, near_m=0.1, fov_deg=90)


class Geometry(unittest.TestCase):
    def test_component_limit_is_per_region_in_either_order(self):
        strict = mesh(np.vstack([np.eye(3), np.eye(3) + 3]), [[0, 1, 2], [3, 4, 5]])
        other = tetra()
        other.name = other.region = "other"
        job = {"regions": [{"name": strict.region, "max_components": 1}, {"name": other.region}]}
        for parts in ([strict, other], [other, strict]):
            rows = c.evaluate_asset(parts, job)["violations"]
            self.assertEqual([r["region"] for r in rows if r["code"] == "detached_component"], [strict.region])

    def test_job_uv_convention(self):
        job = build_job_spec()
        validate_job(job)
        for convention in ("gltf", "blender"):
            job["uv"]["convention"] = convention
            validate_job(job)
        job["uv"]["convention"] = "unknown"
        with self.assertRaises(Invalid):
            validate_job(job)

    def test_job_positive_uncertainty_and_weights(self):
        job = build_job_spec()
        ref = dict(id="r", camera_id="front", basis="measured", source="mask", uncertainty_px=0.25)
        job["references"] = [ref]
        job["weights"] = {"shape": 0.25}
        validate_job(job)
        for record, key in ((ref, "uncertainty_px"), (job["weights"], "shape")):
            for value in (0, -1):
                with self.subTest(key=key, value=value), self.assertRaises(Invalid):
                    record[key] = value
                    validate_job(job)
            record[key] = 0.25

    def test_enrichment_prefers_split_normals(self):
        p = mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], normals=np.tile([0, 0, 1], (3, 1)))
        job = {"regions": [{"name": p.region, "allowed_open_edges": 3}]}
        p.corner_normals = -p.normals[p.faces]
        self.assertIn("normal_mismatch", codes(c.evaluate_asset([p], job)["violations"]))
        p.corner_normals = None
        self.assertNotIn("normal_mismatch", codes(c.evaluate_asset([p], job)["violations"]))
        p.normals *= -1
        self.assertIn("normal_mismatch", codes(c.evaluate_asset([p], job)["violations"]))

    def test_uv_policy_and_conversion(self):
        p = mesh(np.eye(3), uvs=np.array([[0, 0], [1, 0], [0, 1]]))
        strict = {"allow_flipped_islands": False}
        self.assertEqual(c.check_uvs(p, {})[1], [])
        self.assertIn("uv_flipped", codes(c.check_uvs(p, strict)[1]))
        self.assertFalse(c.check_uvs(p, dict(strict, convention="blender"))[1])
        p.uvs[:] = 0
        self.assertIn("uv_zero_area", codes(c.check_uvs(p, {})[1]))

    def test_uv_overlap_excludes_shared_edge(self):
        p = mesh(np.eye(3), [[0, 1, 2], [0, 2, 1]], uvs=np.array([[[0, 0], [1, 0], [0, 1]], [[1, 1], [0, 1], [1, 0]]]))
        spec = {"allow_overlap": False}
        self.assertFalse(c.check_uvs(p, spec)[1])
        p.uvs[1] = p.uvs[0]
        self.assertIn("uv_overlap", codes(c.check_uvs(p, spec)[1]))

    def test_cube_advisory_parity(self):
        vertices = np.array(list(np.ndindex(2, 2, 2)), float)
        faces = []
        for axis in range(3):
            for side in range(2):
                a, b, d, e = np.flatnonzero(vertices[:, axis] == side)
                for face in [[a, b, e], [a, e, d]]:
                    x, y, z = vertices[face]
                    if np.cross(y - x, z - x) @ (x - 0.5) < 0:
                        face.reverse()
                    faces.append(face)
        cube = mesh(vertices, faces, closed=True, uvs=np.tile([[0, 0], [0, 1], [1, 0]], (12, 1, 1)))
        self.assertFalse(c.evaluate_asset([cube], {})["violations"])

    def test_material_channel_and_missing_evidence(self):
        p = tetra()
        p.uv_channels["detail"] = np.tile([[0, 0], [0, 1], [1, 0]], (4, 1, 1))
        texture = dict(channel="detail", role="data", image="map", decoded=True)
        p.materials["mat"] = dict(maps=dict(normal=texture), tangents_valid=True)
        self.assertFalse(c.check_uvs(p, {})[1])
        texture.update(channel="missing", decoded=False)
        self.assertEqual(codes(c.check_uvs(p, {})[1]), {"material_binding", "uv_missing"})

    def test_anchor_and_midpoint(self):
        p = mesh(np.eye(3), anchors={"pivot": np.zeros(3)})
        p.morphs["flip"] = 2 * (p.vertices[::-1] - p.vertices)
        job = dict(regions=[dict(name="region", anchors={"pivot": [1, 0, 0]})], morphs=dict(sample_values=[0.25]))
        rows = c.evaluate_asset([p], job)["violations"]
        self.assertIn("anchor_mismatch", codes(rows))
        self.assertTrue(any(v["code"] == "degenerate_tri" and v["value"] == 0.25 for v in rows))

    def test_self_intersection_exception(self):
        p = mesh([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1], [0, 2, 1]], [[0, 1, 2], [3, 4, 5]])
        self.assertIn("self_intersection", codes(c.evaluate_asset([p], {})["violations"]))
        meta = dict(name="region", attachment_exceptions=[[0, 1]])
        self.assertNotIn("self_intersection", codes(c.evaluate_asset([p], dict(regions=[meta]))["violations"]))

    def test_defect_comparison(self):
        v = dict(code="a", object="mesh", region="r", value=0.1, measured=4, limit=1, key=["spoof"])
        for worse in (dict(v, object="other"), dict(v, value=0.10000001), dict(v, measured=5)):
            self.assertEqual(c.defect_regressions([worse], [v], [v]), [worse])
        self.assertEqual(c.defect_regressions([v, v], [v], [v, v]), [v])
        self.assertEqual(c.defect_regressions([v], [v], []), [v])
        self.assertFalse(c.defect_regressions([dict(v, measured=2)], [v], [v]))
        rows = c.evaluate_asset([tetra()], {})["violations"]
        self.assertEqual(rows[0]["key"], ["uv_missing", "part", "region", None, None])

    def test_welding_fans_duplicates_and_collapse(self):
        self.assertEqual(
            c._weld_vertices(np.array([[0.99, 0, 0], [1.01, 0, 0], [0.1, 0.9, 0.9]]), 1).tolist(), [0, 0, 2]
        )
        p = mesh(np.eye(3), [[0, 1, 2], [2, 1, 0], [0, 0, 1]])
        self.assertTrue({"duplicate_face", "collapsed_face"} <= codes(c.check_topology_edges(p)[1]))
        p = mesh(np.vstack([np.eye(3), -np.eye(3)]), [[0, 1, 2], [0, 4, 5]])
        self.assertIn("disconnected_fan", codes(c.check_topology_edges(p)[1]))

    def test_nesting_and_inverted_island(self):
        p = tetra()
        p.vertices = np.vstack([p.vertices, p.vertices * 0.1 + 0.1])
        p.faces = np.vstack([p.faces, p.faces[:, ::-1] + 4])
        self.assertFalse(c.check_normals_and_winding(p)[1])
        p.vertices[4:] += 2
        self.assertIn("inverted_shell", codes(c.check_normals_and_winding(p)[1]))

    def test_local_area(self):
        p = mesh(np.eye(3) * 1e-8)
        m, v = c.check_degenerate_tris(p, p.vertices, 1e9)
        self.assertFalse(v)
        self.assertEqual(m["sliver_count"], 0)
        p.vertices[:] = [[0, 0, 0], [1, 0, 0], [0, 1e-12, 0]]
        self.assertEqual(c.check_degenerate_tris(p, p.vertices, 1)[0]["sliver_count"], 1)

    def test_frame(self):
        a, b = tetra(), tetra()
        a.region, b.region = "back", "front"
        b.vertices[:, 1] -= 2
        spec = dict(
            source_up="Y",
            source_forward="Z",
            front_regions=["back", "front"],
            expected_bounds_m=dict(min=[0, 0, 0], max=[1, 1, 3]),
        )
        self.assertFalse(c.check_bounds_scale_axes([a, b], spec, "blender_z_up")[1])
        spec["source_forward"] = "-Z"
        spec["expected_bounds_m"]["max"][0] = 4
        self.assertEqual(
            codes(c.check_bounds_scale_axes([a, b], spec, "blender_z_up")[1]),
            {"axis_forward_mismatch", "scale_out_of_range"},
        )

    def test_bvh_against_full_scan(self):
        rng = np.random.default_rng(42)
        tris = rng.normal(size=(129, 3, 3))
        tris[-1] = tris[0]
        tree = c._FaceTree(tris)
        for p in [tris[0, 0], *rng.normal(size=(20, 3))]:
            _, sq = c._point_to_triangle_closest_sq(p, *tris.transpose(1, 0, 2))
            dist, index = tree.nearest(p)
            self.assertAlmostEqual(dist, sq.min())
            self.assertEqual(index, sq.argmin())

    def test_contacts(self):
        a, b = mesh([[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.1, 0.2, 0.1]]), tetra()

        def run(mode):
            return codes(
                c.check_contact_pairs({"a": [a], "b": [b]}, [dict(name="ab", region_a="a", region_b="b", mode=mode)])[1]
            )

        self.assertIn("contact_penetration", run("outside"))
        self.assertFalse(run("inside"))
        b.closed = False
        self.assertIn("contact_prerequisite", run("outside"))
        self.assertFalse(run("intersection"))
        self.assertIn("support_gap", run("support"))
        a.vertices[:] = [[-1, -1, 0.3], [3, -1, 0.3], [-1, 3, 0.3]]
        self.assertIn("contact_intersection", run("intersection"))

    def test_near_clip_and_tiles(self):
        p = mesh([[-1, -1, 1], [1, -1, 1], [0, 1, -1]])
        with self.assertRaises(ValueError):
            c.project_points(p.vertices, CAM)
        self.assertTrue(c.render_silhouette_mask([p], CAM).any())
        p.vertices[:, 2] = -1
        self.assertFalse(c.render_silhouette_mask([p], CAM).any())
        with self.assertRaises(ValueError):
            c.render_silhouette_mask([], dict(CAM, up=CAM["target"]))
        mask = np.zeros((301, 301), bool)
        c._raster_triangle(mask, np.array([[0, 0], [300, 0], [0, 300]]))
        np.testing.assert_array_equal(mask, np.indices(mask.shape).sum(0) <= 300)

    def test_visual_prerequisites(self):
        zero = np.zeros((4, 4), bool)
        self.assertEqual(c.compare_silhouettes(zero, zero)["iou"], 0)
        with self.assertRaises(ValueError):
            c.compare_silhouettes(zero, zero[:1])
        ref = dict(id="r", camera_id="c", landmarks={"p": [[152, 150]]}, uncertainty_px=2, basis="observed")
        job = dict(cameras=[CAM], references=[ref])
        self.assertFalse(c.evaluate_asset([tetra()], job)["complete"])
        anchors = {"p": np.array([[0, 0, 1]])}
        self.assertEqual(c.evaluate_asset([tetra()], job, landmarks_3d=anchors)["terms"]["lm_r_p_px"]["value"], 1)
        job["cameras"] = [dict(CAM, held_out=True)]
        report = c.evaluate_asset([tetra()], job, landmarks_3d=anchors)
        self.assertFalse(report["terms"])
        self.assertFalse(report["metrics"]["landmarks"])
        validation = c.evaluate_asset([tetra()], job, landmarks_3d=anchors, include_held_out=True)
        self.assertIn("r", validation["metrics"]["landmarks"])
        self.assertFalse(validation["terms"])

    def test_contour_blocks(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(300, 2)), rng.normal(size=(521, 2))
        np.testing.assert_allclose(c._directed_contour_distances(a, b), np.linalg.norm(a[:, None] - b, axis=2).min(1))


if __name__ == "__main__":
    unittest.main()
