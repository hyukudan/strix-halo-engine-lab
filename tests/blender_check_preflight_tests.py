"""Host-only regression tests for the dense GLB admission boundary."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from tools.blender_check import preflight as pf


DATA = struct.pack("<9f3I", 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2)


def triangle():
    return {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "buffers": [{"byteLength": len(DATA)}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 12}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 3},
            {"bufferView": 1, "componentType": 5125, "type": "SCALAR", "count": 3},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }


def container(body):
    return struct.pack("<III", pf.GLB_MAGIC, 2, 12 + len(body)) + body


def glb(doc, data=DATA):
    raw = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    data += b"\0" * (-len(data) % 4)
    return container(
        struct.pack("<II", len(raw), pf.CHUNK_TYPE_JSON)
        + raw
        + struct.pack("<II", len(data), pf.CHUNK_TYPE_BIN)
        + data
    )


class PreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "source.glb"
        self.path.write_bytes(glb(triangle()))

    def check(self, doc, data=DATA, **limits):
        self.path.write_bytes(glb(doc, data))
        return pf.check_glb(self.path, limits)

    def rejected(self, result, code):
        self.assertFalse(result["ok"])
        self.assertEqual([e["code"] for e in result["errors"]], [code], result)
        json.dumps(result, allow_nan=False)

    def cases(self, rows):
        for path, value, code in rows:
            with self.subTest(path=path, value=value):
                doc = triangle()
                parent = doc
                *keys, field = path.split(".")
                for key in keys:
                    parent = parent[int(key) if key.isdigit() else key]
                parent[int(field) if field.isdigit() else field] = value
                self.rejected(self.check(doc), code)

    def test_snapshot_identity_and_cleanup(self):
        raw = self.path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        for kwargs in (
            {"max_bytes": len(raw) - 1},
            {"expected_sha256": "0" * 64},
            {"max_bytes": False},
            {"expected_sha256": []},
        ):
            with self.assertRaises(pf.Rejection):
                pf.snapshot_file(self.path, self.root, **kwargs)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        snap, actual = pf.snapshot_file(
            self.path, self.root, max_bytes=len(raw), expected_sha256=digest.upper()
        )
        self.path.write_bytes(b"changed")
        self.assertEqual(actual, digest)
        self.assertEqual(snap.read_bytes(), raw)
        self.assertTrue(pf.check_glb(snap, expected_sha256=digest)["ok"])
        self.rejected(pf.check_glb(self.path, expected_sha256=digest), "sha256_mismatch")
        job = self.root / "job.json"
        job.write_bytes(b"{}")
        self.assertEqual(pf.snapshot_file(job, self.root)[0].read_bytes(), b"{}")
        with self.assertRaisesRegex(pf.Rejection, "unsupported file"):
            pf.snapshot_file(self.root / "bad.txt", self.root)

    def test_headers(self):
        with patch.object(pf.os, "fstat") as stat:
            stat.return_value.st_size = 1
            self.rejected(pf.check_glb(self.path), "input_changed")
        j = struct.pack("<II", 4, pf.CHUNK_TYPE_JSON) + b"{}  "
        b = struct.pack("<II", 4, pf.CHUNK_TYPE_BIN)
        for raw, code in [
            (b"", "truncated_header"),
            (bytes(12), "bad_magic"),
            (struct.pack("<III", pf.GLB_MAGIC, 1, 12), "bad_version"),
            (glb(triangle())[:-1], "length_mismatch"),
            (container(b""), "missing_json_chunk"),
            (container(b), "bad_json_chunk_type"),
            (container(j[:8]), "truncated_json_chunk"),
            (container(b"\1" + j[1:]), "unaligned_chunk"),
            (container(j + b"x"), "truncated_bin_header"),
            (container(j + j), "bad_bin_chunk_type"),
            (container(j + b), "truncated_bin_chunk"),
            (container(j + b + bytes(5)), "trailing_data"),
            (container(j + b"\1" + b[1:] + b"x"), "unaligned_chunk"),
        ]:
            with self.subTest(code=code):
                self.path.write_bytes(raw)
                self.rejected(pf.check_glb(self.path), code)
        self.rejected(pf.check_glb(self.root / "missing.glb"), "missing_file")
        self.rejected(pf.check_glb(self.root / "bad.txt"), "not_glb")
        with patch.object(Path, "open", side_effect=OSError):
            self.rejected(pf.check_glb(self.path), "read_error")

    def test_json(self):
        for bad in [
            b'"\xff"',
            b"{",
            b'{"a":1,"a":2}',
            b'{"x":"\\ud800"}',
            b"NaN",
            b"Infinity",
            b"-Infinity",
            b"1e999",
            b"9" * 5000,
            b'{"x":18446744073709551616}',
        ]:
            self.rejected(self.check(bad), "invalid_json")
        self.rejected(self.check([]), "invalid_json_root")
        self.rejected(self.check(b"[" * 2000 + b"]" * 2000), "json_too_deep")
        self.rejected(self.check(b"[" + b"0," * 500000 + b"0]"), "json_too_complex")
        self.rejected(self.check(triangle(), max_json_bytes=8), "json_too_large")
        doc = triangle()
        doc["extras"] = '"\\' + "[" * 200
        self.assertTrue(self.check(doc)["ok"])

    def test_metadata(self):
        self.cases(
            [
                ("asset", None, "unsupported_asset"),
                ("asset.version", 2, "unsupported_asset"),
                ("asset.minVersion", "2.1", "unsupported_asset"),
                ("extensionsRequired", ["unknown"], "unsupported_feature"),
                ("extensionsUsed", True, "unsupported_feature"),
                ("nodes.0.extensions", {"EXT_mesh_gpu_instancing": {}}, "unsupported_extension"),
                ("animations", [{}], "unsupported_feature"),
                ("skins", [{}], "unsupported_feature"),
                ("buffers.0.uri", "data:application/octet-stream;base64,AAAA", "forbidden_uri"),
                ("images", [{"uri": "../bad.png"}], "forbidden_uri"),
                ("extras", [{"uri": None}], "forbidden_uri"),
                ("buffers", [], "missing_buffer"),
                ("buffers", [{}, {}], "multiple_buffers"),
                ("buffers.0.byteLength", True, "invalid_buffer_length"),
                ("buffers.0.byteLength", 49, "buffer_out_of_bounds"),
                ("buffers.0.byteLength", 44, "buffer_out_of_bounds"),
                ("bufferViews", {}, "invalid_array"),
                ("bufferViews.0", None, "invalid_entry"),
                ("bufferViews.0.buffer", False, "bad_buffer_index"),
                ("bufferViews.0.byteOffset", -1, "buffer_view_out_of_bounds"),
                ("bufferViews.0.byteLength", 0, "buffer_view_out_of_bounds"),
                ("bufferViews.0.target", 42, "bad_buffer_target"),
            ]
        )
        doc = triangle()
        doc["buffers"][0]["byteLength"] = 47
        self.rejected(self.check(doc), "buffer_view_out_of_bounds")
        self.rejected(self.check(doc, DATA[:-1] + b"x"), "buffer_out_of_bounds")

    def test_accessors(self):
        rows = [
            ("sparse", {}, "unsupported_sparse"),
            ("bufferView", False, "bad_accessor_buffer_view"),
            ("componentType", [], "bad_component_type"),
            ("componentType", 5126.0, "bad_component_type"),
            ("type", {}, "bad_accessor_type"),
            ("normalized", True, "bad_normalized"),
            ("normalized", 0, "bad_normalized"),
            ("count", True, "bad_accessor_count"),
            ("count", 0, "bad_accessor_count"),
            ("count", 4, "accessor_out_of_bounds"),
            ("byteOffset", 2, "bad_accessor_offset"),
            ("byteOffset", 4, "accessor_out_of_bounds"),
            ("min", [False, 1, 2], "invalid_vector"),
            ("max", [1], "invalid_vector"),
        ]
        self.cases([("accessors.0." + k, v, code) for k, v, code in rows])
        self.cases([("bufferViews.0.byteStride", v, "bad_buffer_view_stride") for v in (0, True, 8, 13, 256)])
        doc = triangle()
        del doc["accessors"][0]["bufferView"]
        self.rejected(self.check(doc), "bad_accessor_buffer_view")

    def test_primitives(self):
        self.cases(
            [
                ("meshes", [], "missing_meshes"),
                ("meshes.0.primitives", [], "missing_primitives"),
                ("accessors.0.type", "VEC2", "bad_attribute_type"),
                ("bufferViews.0.target", 34963, "bad_attribute_layout"),
                ("accessors.1.componentType", 5126, "bad_indices_type"),
                ("bufferViews.1.byteStride", 4, "bad_indices_type"),
                ("accessors.1.count", 2, "incomplete_triangle"),
            ]
        )
        self.cases(
            [
                ("meshes.0.primitives.0." + k, v, code)
                for k, v, code in [
                    ("mode", 5, "unsupported_mode"),
                    ("mode", 4.0, "unsupported_mode"),
                    ("material", 0, "bad_material"),
                    ("attributes", None, "invalid_attributes"),
                    ("attributes.POSITION", False, "bad_position_accessor"),
                    ("attributes.NORMAL", 2, "bad_attribute_reference"),
                    ("attributes.TEXCOORD_0", 0, "bad_attribute_type"),
                    ("indices", -1, "bad_indices_accessor"),
                    ("indices", True, "bad_indices_accessor"),
                    ("targets", [{"POSITION": []}], "bad_attribute_reference"),
                    ("targets", [{"COLOR_0": 0}], "bad_attribute_type"),
                    ("targets", [{}], "invalid_attributes"),
                ]
            ]
        )
        doc = triangle()
        doc["accessors"].append(dict(doc["accessors"][0], count=2))
        prims = doc["meshes"][0]["primitives"]
        prims[0]["targets"] = [{"POSITION": 2}]
        self.rejected(self.check(doc), "attribute_count_mismatch")
        prims[0]["targets"] = [{"POSITION": 0}]
        prims.append({"attributes": {"POSITION": 0}})
        self.rejected(self.check(doc), "morph_count_mismatch")

    def test_completed_scans_and_shared_maximum(self):
        doc = triangle()
        prims = doc["meshes"][0]["primitives"]
        prims[0]["attributes"] = {"_CUSTOM": 0, "POSITION": 0}
        prims.append(prims[0].copy())
        for value in (float("nan"), float("inf")):
            self.rejected(
                self.check(doc, DATA[:32] + struct.pack("<f", value) + DATA[36:]), "non_finite_value"
            )
        calls = []
        rows = pf.Accessor.rows

        def counted(acc, binary):
            calls.append(acc.component)
            yield from rows(acc, binary)

        with patch.object(pf.Accessor, "rows", counted):
            self.assertTrue(self.check(doc)["ok"])
            self.assertEqual(calls, [5126, 5125])
        doc["accessors"].append(dict(doc["accessors"][0], count=2))
        prims[1]["attributes"] = {"POSITION": 2}
        self.rejected(self.check(doc), "index_out_of_range")

    def test_graph(self):
        self.cases(
            [
                ("nodes.0.camera", 0, "bad_camera_reference"),
                ("nodes.0.skin", 0, "unsupported_feature"),
                ("nodes.0.mesh", True, "bad_mesh_reference"),
                ("scene", -1, "bad_scene"),
                ("nodes.0.children", [0], "node_cycle"),
                ("nodes.0.children", [True], "bad_node_reference"),
                ("nodes", [{"children": [1, 1]}, {}], "multiple_parents"),
                ("nodes", [{"children": [1]}, {"children": [0]}], "node_cycle"),
                ("scenes.0.nodes", [1], "bad_scene_root"),
                ("nodes.0.translation", [0, 0, 1e100], "invalid_vector"),
                ("nodes.0.rotation", [0, 0, 0, False], "invalid_vector"),
                ("nodes.0.scale", [1, 2], "invalid_vector"),
                ("nodes.0.matrix", "invalid", "invalid_vector"),
                ("nodes", [{"matrix": [0] * 16, "scale": [1] * 3}], "conflicting_transform"),
            ]
        )
        doc = triangle()
        doc["nodes"] = [{"mesh": 0, "children": [1]}, {"mesh": 0}]
        self.rejected(self.check(doc, max_node_depth=1), "node_depth_exceeded")
        self.rejected(self.check(doc, max_instances=1), "too_many_instances")
        self.rejected(self.check(doc, max_vertices=5), "too_many_vertices")
        self.rejected(self.check(doc, max_triangles=1), "too_many_triangles")
        self.assertEqual(self.check(doc)["stats"]["vertices"], 6)

    def test_limits_before_scans(self):
        doc = triangle()
        doc["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": 0}]
        with patch.object(pf.Accessor, "rows", side_effect=AssertionError):
            for key, code in [
                ("file_bytes", "file_too_large"),
                ("accessor_components", "too_many_components"),
                ("accessors", "too_many_accessors"),
                ("buffer_views", "too_many_buffer_views"),
                ("nodes", "too_many_nodes"),
                ("meshes", "too_many_meshes"),
                ("primitives", "too_many_primitives"),
                ("morphs", "too_many_morphs"),
                ("morph_vertices", "too_many_morph_vertices"),
                ("triangles", "too_many_triangles"),
                ("vertices", "too_many_vertices"),
            ]:
                self.rejected(self.check(doc, **{"max_" + key: 0}), code)
            doc["accessors"][0]["count"] = 100_000_000
            self.rejected(self.check(doc, max_accessor_components=10**10), "too_many_components")
        for value in (None, True, -1, 2.5, "12", []):
            self.rejected(self.check(triangle(), max_vertices=value), "invalid_limit")
        self.rejected(pf.check_glb(self.path, []), "invalid_limits")

    def test_images(self):
        self.cases(
            [
                ("images", [{}], "bad_image_buffer_view"),
                ("images", [{"bufferView": 0, "mimeType": "image/png"}], "unsupported_image"),
                ("textures", [{"source": False}], "bad_texture_source"),
            ]
        )
        for mime, data in [
            ("image/png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", 8, 4) + bytes(9)),
            ("image/jpeg", b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\x04\x00\x08" + bytes(4)),
        ]:
            doc = triangle()
            doc["buffers"][0]["byteLength"] += len(data)
            doc["bufferViews"].append({"buffer": 0, "byteOffset": len(DATA), "byteLength": len(data)})
            doc["images"] = [{"bufferView": 2, "mimeType": mime}] * 2
            doc["textures"] = [{"source": 0}]
            self.assertEqual(self.check(doc, DATA + data)["stats"]["decoded_pixels"], 64)
            self.rejected(self.check(doc, DATA + data, max_decoded_pixels=63), "invalid_image_dimensions")
            self.rejected(self.check(doc, DATA + data, max_textures=1), "too_many_textures")
            doc["images"] *= 32
            padded = data + bytes(1024)
            doc["buffers"][0]["byteLength"] = len(DATA + padded)
            doc["bufferViews"][2]["byteLength"] = len(padded)
            self.rejected(self.check(doc, DATA + padded, max_file_bytes=16384), "too_many_image_bytes")

    def test_strided_and_nonindexed(self):
        doc = triangle()
        doc["bufferViews"] = [{"buffer": 0, "byteLength": 48, "byteStride": 16}]
        doc["accessors"].pop()
        del doc["meshes"][0]["primitives"][0]["indices"]
        data = b"".join(DATA[i : i + 12] + bytes(4) for i in range(0, 36, 12))
        self.assertTrue(self.check(doc, data)["ok"])
        self.rejected(
            self.check(doc, data[:40] + struct.pack("<f", float("inf")) + data[44:]), "non_finite_value"
        )

    def test_cli_job(self):
        job = self.root / "job.json"
        out = self.root / "report.json"
        args = [str(self.path), "--job", str(job), "--out", str(out)]
        out.write_bytes(b"old")
        with contextlib.redirect_stderr(io.StringIO()):
            for raw in (b"[]", b"\xff", b'{"limits":true}', b'{"asset":{"sha256":null}}', b"NaN"):
                job.write_bytes(raw)
                self.assertEqual(pf.main(args), 2)
                self.assertEqual(out.read_bytes(), b"old")
            job.write_bytes(b'{"asset":{"sha256":"wrong"}}')
            self.assertEqual(pf.main(args), 1)
            self.rejected(json.loads(out.read_bytes()), "sha256_mismatch")
            job.write_bytes(b"{}")
            self.assertEqual(pf.main(args), 0)
            self.assertTrue(json.loads(out.read_bytes())["ok"])
            with patch.object(pf.os, "replace", side_effect=OSError):
                self.assertEqual(pf.main(args), 2)
            self.assertEqual(set(self.root.iterdir()), {job, out, self.path})


if __name__ == "__main__":
    unittest.main()
