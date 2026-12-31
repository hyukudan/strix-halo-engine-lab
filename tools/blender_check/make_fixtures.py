#!/usr/bin/env python3
"""GLB-only fixtures. OBJ, USD and FBX require separate loss and round-trip tests.

The default generator uses Python and NumPy. The optional cube pair uses
Blender's own exporter independently of the synthetic GLB writer.

Contains ZERO external or Face Lab assets. Produces:
  - clean.glb              (0 violations)
  - defect_hole.glb        (missing faces -> boundary_edges in 'head')
  - defect_local_flip.glb  (2 reversed faces -> winding_conflict in 'head')
  - defect_full_flip.glb   (all faces reversed on closed 'eyeball_L' -> inverted_shell)
  - defect_degenerate.glb  (zero-area triangle -> degenerate_tri in 'head')
  - defect_bad_uv.glb      (flipped UV island -> uv_flipped in 'head')
  - defect_scale.glb       (10x scale -> scale_out_of_range)
  - defect_axis.glb        (+90 deg X rotation -> axis_up_mismatch)
  - defect_blink_contact.glb (eyelid_L blink morph penetrates eyeball_L -> contact_penetration)
  - job.json               (matching job specification)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Allow importing checks.py when run directly
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from checks import MeshPart  # noqa: E402

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


def _make_closed_sphere(
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    n_lat: int = 12,
    n_lon: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a watertight UV-sphere with outward CCW winding, unit normals, and UVs.

    Pole vertices are kept unique (single north/south vertex) so the welded mesh
    has zero boundary edges and positive signed volume.
    """
    cx, cy, cz = center
    rx, ry, rz = radii
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    faces: list[list[int]] = []

    # North pole (index 0)
    verts.append([cx, cy + ry, cz])
    uvs.append([0.5, 1.0])

    # Interior latitude rings: 1 .. n_lat - 1
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        v_coord = 1.0 - (i / n_lat)
        for j in range(n_lon):
            theta = 2.0 * math.pi * j / n_lon
            x = cx + rx * sin_p * math.cos(theta)
            y = cy + ry * cos_p
            z = cz + rz * sin_p * math.sin(theta)
            verts.append([x, y, z])
            uvs.append([j / n_lon, v_coord])

    # South pole (last index)
    south_idx = 1 + (n_lat - 1) * n_lon
    verts.append([cx, cy - ry, cz])
    uvs.append([0.5, 0.0])

    # North pole cap (CCW outward)
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + jn, 1 + j])

    # Middle quads
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b, c, d = r0 + j, r0 + jn, r1 + j, r1 + jn
            faces.append([a, b, c])
            faces.append([b, d, c])

    # South pole cap (CCW outward)
    last_ring = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([south_idx, last_ring + j, last_ring + jn])

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    uv_arr = np.asarray(uvs, dtype=np.float64)

    # Ensure positive outward winding on every triangle
    center_arr = np.array(center, dtype=np.float64)
    for idx in range(len(f_arr)):
        i0, i1, i2 = f_arr[idx]
        p0, p1, p2 = v_arr[i0], v_arr[i1], v_arr[i2]
        n = np.cross(p1 - p0, p2 - p0)
        tri_c = (p0 + p1 + p2) / 3.0
        if np.dot(n, tri_c - center_arr) < 0.0:
            f_arr[idx] = [i0, i2, i1]

    # Outward ellipsoid normals
    rel = v_arr - center_arr
    inv_r2 = np.array([1.0 / (rx * rx), 1.0 / (ry * ry), 1.0 / (rz * rz)], dtype=np.float64)
    norms = rel * inv_r2
    lengths = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = norms / np.maximum(lengths, 1e-12)

    # Ensure UV winding is positive (no accidental flipped UV triangles from seam wrap)
    # Use clean planar/equirectangular face-free UVs per vertex -> re-map seam triangles safely
    # To guarantee zero flipped UV triangles on the clean sphere, project UVs cleanly by splitting?
    # Simpler & deterministic: assign per-face positive UVs by packing non-overlapping tiny tiles per face?
    # Better: keep clean front/back planar-safe hemisphere UVs by packing (u, v) cleanly!
    # Actually, on a grid UV sphere, seam wrap makes |u_next - u| > 0.5 which flips seam tris.
    # Avoid seam inversion by using continuous (atan2 + linear) check: use vertex split OR
    # pack clean non-flipped UVs per-triangle! Since glTF vertices are indexed, let's split
    # only the seam vertices so UV winding matches 3D outward winding cleanly everywhere.
    return _split_uv_seam(v_arr, f_arr, norms, uv_arr)


def _split_uv_seam(
    v_arr: np.ndarray,
    f_arr: np.ndarray,
    norms: np.ndarray,
    uv_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ensure every triangle has positive UV signed area matching its CCW winding."""
    v_list = v_arr.tolist()
    n_list = norms.tolist()
    uv_list = uv_arr.tolist()
    f_new = f_arr.copy()

    for t_idx in range(len(f_new)):
        i0, i1, i2 = int(f_new[t_idx, 0]), int(f_new[t_idx, 1]), int(f_new[t_idx, 2])
        u0, u1, u2 = uv_list[i0][0], uv_list[i1][0], uv_list[i2][0]
        # Wrap seam edge to u=1.0 via duplicated vertex
        us = [u0, u1, u2]
        if max(us) - min(us) > 0.5:
            for slot, vi in enumerate((i0, i1, i2)):
                if uv_list[vi][0] < 0.25:
                    new_vi = len(v_list)
                    v_list.append(v_list[vi])
                    n_list.append(n_list[vi])
                    uv_list.append([uv_list[vi][0] + 1.0, uv_list[vi][1]])
                    f_new[t_idx, slot] = new_vi
        # Ensure positive UV signed area for the clean fixture (avoiding pole degeneracy flips)
        a, b, c = int(f_new[t_idx, 0]), int(f_new[t_idx, 1]), int(f_new[t_idx, 2])
        p0, p1, p2 = uv_list[a], uv_list[b], uv_list[c]
        area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        if area < 0.0:
            # Flip V only on duplicated pole/vertex so clean sphere has zero flipped UVs
            for slot, vi in enumerate((a, b, c)):
                new_vi = len(v_list)
                v_list.append(v_list[vi])
                n_list.append(n_list[vi])
                uv_list.append([uv_list[vi][0], 1.0 - uv_list[vi][1]])
                f_new[t_idx, slot] = new_vi

    return (
        np.asarray(v_list, dtype=np.float64),
        f_new,
        np.asarray(n_list, dtype=np.float64),
        np.asarray(uv_list, dtype=np.float64),
    )


def _make_eyelid_cap(
    center: tuple[float, float, float],
    radius: float,
    margin: float = 0.0025,
    n_u: int = 8,
    n_v: int = 5,
    penetration_depth_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Create a curved open eyelid shell sitting outside the eyeball at rest.

    Morph target 'blink' rotates the eyelid downward over the front (+Z) of the
    eyeball. When penetration_depth_m == 0, it stays cleanly outside. When > 0,
    vertices push inward into the eyeball past blink >= ~0.5.
    """
    cx, cy, cz = center
    r = radius + margin
    verts: list[list[float]] = []
    norms: list[list[float]] = []
    uvs: list[list[float]] = []
    blink_deltas: list[list[float]] = []

    for iv in range(n_v):
        fv = iv / (n_v - 1)
        # Upper arc at rest: elevation from +25 deg (top edge) to +60 deg (hinge)
        elev_rest = math.radians(25.0 + 35.0 * fv)
        # At blink=1.0, rotate forward/down around X axis by 55 deg (lower edge moves to -30 deg)
        elev_blink = elev_rest - math.radians(55.0 * (1.0 - fv))
        for iu in range(n_u):
            fu = iu / (n_u - 1)
            az = math.radians(-45.0 + 90.0 * fu)

            dx = math.sin(az) * math.cos(elev_rest)
            dy = math.sin(elev_rest)
            dz = math.cos(az) * math.cos(elev_rest)
            p_rest = np.array([cx + r * dx, cy + r * dy, cz + r * dz], dtype=np.float64)

            r_blink = r
            if penetration_depth_m > 0.0:
                # Push lower-middle verts cleanly inside the eyeball at blink=1.0
                weight = math.sin(math.pi * fu) * (1.0 - fv)
                r_blink = r - (margin + penetration_depth_m) * weight

            bx = math.sin(az) * math.cos(elev_blink)
            by = math.sin(elev_blink)
            bz = math.cos(az) * math.cos(elev_blink)
            p_blink = np.array([cx + r_blink * bx, cy + r_blink * by, cz + r_blink * bz], dtype=np.float64)

            verts.append(p_rest.tolist())
            norms.append([dx, dy, dz])
            uvs.append([fu, fv])
            blink_deltas.append((p_blink - p_rest).tolist())

    faces: list[list[int]] = []
    for iv in range(n_v - 1):
        for iu in range(n_u - 1):
            a = iv * n_u + iu
            b = a + 1
            c = a + n_u
            d = c + 1
            # CCW outward toward +Z / +Y
            faces.append([a, b, d])
            faces.append([a, d, c])

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    n_arr = np.asarray(norms, dtype=np.float64)
    uv_arr = np.asarray(uvs, dtype=np.float64)
    c_arr = np.array(center, dtype=np.float64)
    for idx in range(len(f_arr)):
        i0, i1, i2 = f_arr[idx]
        p0, p1, p2 = v_arr[i0], v_arr[i1], v_arr[i2]
        n = np.cross(p1 - p0, p2 - p0)
        if np.dot(n, ((p0 + p1 + p2) / 3.0) - c_arr) < 0.0:
            f_arr[idx] = [i0, i2, i1]

    # Match UV winding to 3D winding (avoid flipped UV on clean eyelid)
    for idx in range(len(f_arr)):
        a, b, c = int(f_arr[idx, 0]), int(f_arr[idx, 1]), int(f_arr[idx, 2])
        p0, p1, p2 = uv_arr[a], uv_arr[b], uv_arr[c]
        area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        if area < 0.0:
            uv_arr[:, 1] = 1.0 - uv_arr[:, 1]
            break

    return v_arr, f_arr, n_arr, uv_arr, {"blink": np.asarray(blink_deltas, dtype=np.float64)}


def build_clean_parts(blink_penetration_m: float = 0.0) -> list[MeshPart]:
    """Construct the clean synthetic face + eyeball + eyelid test asset (glTF Y-up, meters)."""
    hv, hf, hn, huv = _make_closed_sphere((0.0, 0.0, 0.0), (0.085, 0.11, 0.095), n_lat=10, n_lon=14)
    el_v, el_f, el_n, el_uv = _make_closed_sphere((0.032, 0.028, 0.082), (0.013, 0.013, 0.013), n_lat=8, n_lon=10)
    er_v, er_f, er_n, er_uv = _make_closed_sphere((-0.032, 0.028, 0.082), (0.013, 0.013, 0.013), n_lat=8, n_lon=10)
    ll_v, ll_f, ll_n, ll_uv, ll_m = _make_eyelid_cap(
        (0.032, 0.028, 0.082), 0.013, margin=0.0025, penetration_depth_m=blink_penetration_m
    )
    lr_v, lr_f, lr_n, lr_uv, lr_m = _make_eyelid_cap(
        (-0.032, 0.028, 0.082), 0.013, margin=0.0025, penetration_depth_m=0.0
    )

    # The generators build V-up charts. Store glTF V-down UVs in every MeshPart.
    for uv in (huv, el_uv, er_uv, ll_uv, lr_uv):
        uv[:, 1] = 1.0 - uv[:, 1]
    return [
        MeshPart("head", "head", hv, hf, hn, huv, {}, closed=True, allowed_open_edges=0, allowed_non_manifold_edges=0),
        MeshPart("eyeball_L", "eyeball_L", el_v, el_f, el_n, el_uv, {}, closed=True, allowed_open_edges=0),
        MeshPart("eyeball_R", "eyeball_R", er_v, er_f, er_n, er_uv, {}, closed=True, allowed_open_edges=0),
        MeshPart("eyelid_L", "eyelid_L", ll_v, ll_f, ll_n, ll_uv, ll_m, closed=False, allowed_open_edges=22),
        MeshPart("eyelid_R", "eyelid_R", lr_v, lr_f, lr_n, lr_uv, lr_m, closed=False, allowed_open_edges=22),
    ]


def build_job_spec(asset_path: str = "clean.glb") -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "name": "synthetic_face_fixture",
        "asset": {"path": asset_path, "format": "glb"},
        "frame": {
            "source_up": "Y",
            "source_forward": "Z",
            "units": "m",
            "expected_height_m": [0.18, 0.26],
            "up_regions": ["head", "eyeball_L"],
            "axis_up_dot_min": 0.25,
            "scale_tol_frac": 0.25,
        },
        "cameras": [
            {
                "id": "front",
                "position": [0.0, 0.0, 0.6],
                "target": [0.0, 0.0, 0.0],
                "up": [0.0, 1.0, 0.0],
                "ortho_scale": 0.28,
                "width": 128,
                "height": 128,
                "held_out": False,
            },
            {
                "id": "side",
                "position": [0.6, 0.0, 0.0],
                "target": [0.0, 0.0, 0.0],
                "up": [0.0, 1.0, 0.0],
                "ortho_scale": 0.28,
                "width": 128,
                "height": 128,
                "held_out": True,
            },
        ],
        "references": [],
        "controls": [
            {"name": "lid_blink", "min": 0.0, "max": 1.0, "step": 0.05, "region": "eyelid_L", "morph": "blink"}
        ],
        "regions": [
            {"name": "head", "object_names": ["head"], "closed": True, "allowed_open_edges": 0, "allowed_non_manifold_edges": 0},
            {"name": "eyeball_L", "object_names": ["eyeball_L"], "closed": True, "allowed_open_edges": 0, "allowed_non_manifold_edges": 0},
            {"name": "eyeball_R", "object_names": ["eyeball_R"], "closed": True, "allowed_open_edges": 0, "allowed_non_manifold_edges": 0},
            {"name": "eyelid_L", "object_names": ["eyelid_L"], "closed": False, "allowed_open_edges": 22, "allowed_non_manifold_edges": 0, "morph_allowed": ["blink"]},
            {"name": "eyelid_R", "object_names": ["eyelid_R"], "closed": False, "allowed_open_edges": 22, "allowed_non_manifold_edges": 0, "morph_allowed": ["blink"]},
        ],
        "contact_pairs": [
            {
                "name": "eyelid_L/eyeball_L",
                "region_a": "eyelid_L",
                "region_b": "eyeball_L",
                "mode": "outside",
                "depth_limit_mm": 0.2,
                "morph_name": "blink",
                "morph_values": [0.0, 0.25, 0.5, 0.75, 1.0],
            },
            {
                "name": "eyelid_R/eyeball_R",
                "region_a": "eyelid_R",
                "region_b": "eyeball_R",
                "mode": "outside",
                "depth_limit_mm": 0.2,
                "morph_name": "blink",
                "morph_values": [0.0, 0.25, 0.5, 0.75, 1.0],
            },
        ],
        "morphs": {
            "sample_values": [0.0, 0.25, 0.5, 0.75, 1.0],
            "zero_tol_m": 1e-7,
            "region_leak_tol_m": 1e-5,
            "allowed_regions": {"blink": ["eyelid_L", "eyelid_R"]},
        },
        "uv": {
            "require_uv": True,
            "allow_out_of_unit": True,
            "allow_flipped_islands": False,
            "zero_area_tol": 1e-10,
        },
        "limits": {
            "max_file_bytes": 16 * 1024 * 1024,
            "max_json_bytes": 4 * 1024 * 1024,
            "max_vertices": 50_000,
            "max_triangles": 100_000,
            "max_textures": 8,
            "max_morphs": 32,
            "weld_tol_m": 1e-6,
            "degen_area_frac": 1e-10,
            "normal_angle_deg": 60.0,
        },
        "budgets": {
            "max_turns": 6,
            "max_evals_per_turn": 32,
            "timeout_s": 30.0,
            "min_gain": 0.01,
            "trade_tol": 0.05,
        },
    }


def build_cube_job(asset_path: str) -> dict[str, Any]:
    """Check Blender's two-meter cube without prescribing UV parity."""
    base = build_job_spec(asset_path)
    return {
        **{key: base[key] for key in ("schema_version", "asset", "limits", "budgets")},
        "name": "exported_cube",
        "frame": {"source_up": "Y", "units": "m", "expected_height_m": [1.99, 2.01]},
        "cameras": [{**base["cameras"][0], "position": [0, 0, 6], "ortho_scale": 3.0}],
        "regions": [{"name": "Cube", "object_names": ["Cube"], "closed": True}],
        "uv": {"require_uv": True},
    }


def export_cube_fixtures(blender: str, out_dir: Path) -> dict[str, Path]:
    """Export the factory cube twice, retaining the negative X node scale."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: out_dir.resolve() / f"{key}.glb" for key in ("cube", "mirrored_cube")}
    script = """
import bpy, sys
cube = bpy.context.scene.objects["Cube"]
for path, scale in zip(sys.argv[-2:], (1.0, -1.0)):
    cube.scale.x = scale
    bpy.context.view_layer.update()
    result = bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True)
    if result != {"FINISHED"}:
        raise RuntimeError(f"Cube export failed: {result}")
"""
    subprocess.run(
        [blender, "--background", "--factory-startup", "--disable-autoexec", "--offline-mode",
         "--python-exit-code", "1", "--python-expr", script, "--", *map(str, paths.values())],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES=""),
        check=True, timeout=60,
    )
    return paths


def write_glb(parts: list[MeshPart], out_path: str | Path) -> Path:
    """Serialize MeshPart list to a valid glTF 2.0 binary GLB (pure Python + numpy)."""
    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    def _pad4() -> None:
        rem = len(bin_buf) % 4
        if rem:
            bin_buf.extend(b"\x00" * (4 - rem))

    def _add_accessor(data: np.ndarray, comp_type: int, acc_type: str, with_minmax: bool = False) -> int:
        _pad4()
        offset = len(bin_buf)
        raw = np.ascontiguousarray(data).tobytes()
        bin_buf.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw)})
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(data.shape[0]),
            "type": acc_type,
        }
        if with_minmax and len(data) > 0:
            acc["min"] = [float(x) for x in data.min(axis=0)]
            acc["max"] = [float(x) for x in data.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    for part in parts:
        verts = np.asarray(part.vertices, dtype=np.float32)
        faces = np.asarray(part.faces, dtype=np.uint32).reshape(-1)
        pos_idx = _add_accessor(verts, 5126, "VEC3", with_minmax=True)
        idx_idx = _add_accessor(faces, 5125, "SCALAR", with_minmax=False)
        attrs: dict[str, int] = {"POSITION": pos_idx}
        if part.normals is not None:
            attrs["NORMAL"] = _add_accessor(np.asarray(part.normals, dtype=np.float32), 5126, "VEC3")
        if part.uvs is not None:
            attrs["TEXCOORD_0"] = _add_accessor(np.asarray(part.uvs, dtype=np.float32), 5126, "VEC2")

        prim: dict[str, Any] = {"attributes": attrs, "indices": idx_idx, "mode": 4}
        mesh_dict: dict[str, Any] = {"name": part.name, "primitives": [prim]}
        if part.morphs:
            target_names = sorted(part.morphs.keys())
            targets = []
            for mname in target_names:
                delta = np.asarray(part.morphs[mname], dtype=np.float32)
                targets.append({"POSITION": _add_accessor(delta, 5126, "VEC3", with_minmax=True)})
            prim["targets"] = targets
            mesh_dict["extras"] = {"targetNames": target_names}

        m_idx = len(meshes)
        meshes.append(mesh_dict)
        nodes.append({"name": part.name, "mesh": m_idx})

    gltf = {
        "asset": {"version": "2.0", "generator": "strix-blender-check-make-fixtures"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad_j = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * pad_j

    _pad4()
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", GLB_MAGIC, 2, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), CHUNK_JSON)
    b_hdr = struct.pack("<II", len(bin_buf), CHUNK_BIN)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(header + j_hdr + json_bytes + b_hdr + bytes(bin_buf))
    return out


def load_glb_as_parts(glb_path: str | Path, job: dict[str, Any] | None = None) -> list[MeshPart]:
    """Pure Python + numpy GLB reader for Blender-free tests."""
    raw = Path(glb_path).read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC or version != 2 or total_len != len(raw):
        raise ValueError(f"invalid GLB header: {glb_path}")
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    if j_type != CHUNK_JSON:
        raise ValueError("missing JSON chunk")
    doc = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<II", raw, b_off)
    if b_type != CHUNK_BIN:
        raise ValueError("missing BIN chunk")
    bin_data = raw[b_off + 8 : b_off + 8 + b_len]

    comp_dtypes = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    type_widths = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    bvs = doc["bufferViews"]
    accs = doc["accessors"]

    def _read_acc(acc_idx: int) -> np.ndarray:
        acc = accs[acc_idx]
        bv = bvs[acc["bufferView"]]
        dtype = comp_dtypes[acc["componentType"]]
        width = type_widths[acc["type"]]
        count = acc["count"]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * width, offset=start).copy()
        return arr.reshape((count, width)) if width > 1 else arr

    name_to_region: dict[str, str] = {}
    if job:
        for r in job.get("regions", []):
            for obj_name in r.get("object_names", []):
                name_to_region[obj_name] = r["name"]

    parts: list[MeshPart] = []
    for node in doc.get("nodes", []):
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        name = node.get("name") or mesh.get("name") or f"mesh_{node['mesh']}"
        prim = mesh["primitives"][0]
        attrs = prim["attributes"]
        verts = _read_acc(attrs["POSITION"]).astype(np.float64)
        faces = _read_acc(prim["indices"]).astype(np.int64).reshape((-1, 3))
        norms = _read_acc(attrs["NORMAL"]).astype(np.float64) if "NORMAL" in attrs else None
        uvs = _read_acc(attrs["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in attrs else None
        morphs: dict[str, np.ndarray] = {}
        target_names = mesh.get("extras", {}).get("targetNames", [])
        for t_idx, target in enumerate(prim.get("targets", [])):
            if "POSITION" in target:
                mname = target_names[t_idx] if t_idx < len(target_names) else f"target_{t_idx}"
                morphs[mname] = _read_acc(target["POSITION"]).astype(np.float64)
        region = name_to_region.get(name, name)
        parts.append(MeshPart(name=name, region=region, vertices=verts, faces=faces, normals=norms, uvs=uvs, morphs=morphs))
    return parts


def _clone_parts(parts: list[MeshPart]) -> list[MeshPart]:
    return [
        MeshPart(
            name=p.name,
            region=p.region,
            vertices=p.vertices.copy(),
            faces=p.faces.copy(),
            normals=p.normals.copy() if p.normals is not None else None,
            uvs=p.uvs.copy() if p.uvs is not None else None,
            morphs={k: v.copy() for k, v in p.morphs.items()},
            closed=p.closed,
            allowed_open_edges=p.allowed_open_edges,
            allowed_non_manifold_edges=p.allowed_non_manifold_edges,
            morph_allowed=p.morph_allowed,
        )
        for p in parts
    ]


def generate_all_fixtures(out_dir: str | Path) -> dict[str, Path]:
    """Write clean.glb, all 8 seeded defect GLBs, and job.json into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    job = build_job_spec("clean.glb")
    job_path = out / "job.json"
    job_path.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["job"] = job_path

    clean = build_clean_parts(blink_penetration_m=0.0)
    paths["clean"] = write_glb(clean, out / "clean.glb")

    # 1. Hole: remove 2 faces from head
    p_hole = _clone_parts(clean)
    p_hole[0].faces = p_hole[0].faces[2:].copy()
    paths["defect_hole"] = write_glb(p_hole, out / "defect_hole.glb")

    # 2. Local flip: reverse winding on 2 faces of head
    p_lflip = _clone_parts(clean)
    p_lflip[0].faces[0] = p_lflip[0].faces[0][[0, 2, 1]]
    p_lflip[0].faces[5] = p_lflip[0].faces[5][[0, 2, 1]]
    paths["defect_local_flip"] = write_glb(p_lflip, out / "defect_local_flip.glb")

    # 3. Full flip: reverse winding on ALL faces of closed eyeball_L
    p_fflip = _clone_parts(clean)
    for part in p_fflip:
        if part.region == "eyeball_L":
            part.faces = part.faces[:, [0, 2, 1]].copy()
    paths["defect_full_flip"] = write_glb(p_fflip, out / "defect_full_flip.glb")

    # 4. Degenerate triangle: collapse face 0 of head to zero area
    p_degen = _clone_parts(clean)
    v0_idx, v1_idx, v2_idx = p_degen[0].faces[0]
    p_degen[0].vertices[v2_idx] = p_degen[0].vertices[v0_idx]
    paths["defect_degenerate"] = write_glb(p_degen, out / "defect_degenerate.glb")

    # 5. Bad UV: flip V on head UVs so triangles become flipped UV islands
    p_uv = _clone_parts(clean)
    assert p_uv[0].uvs is not None
    p_uv[0].uvs[:, 1] = 1.0 - p_uv[0].uvs[:, 1]
    paths["defect_bad_uv"] = write_glb(p_uv, out / "defect_bad_uv.glb")

    # 6. Scale error: 10x larger
    p_scale = _clone_parts(clean)
    for part in p_scale:
        part.vertices *= 10.0
        for mk in list(part.morphs.keys()):
            part.morphs[mk] *= 10.0
    paths["defect_scale"] = write_glb(p_scale, out / "defect_scale.glb")

    # 7. Axis error: rotate +90 deg around X (Y -> Z, Z -> -Y)
    p_axis = _clone_parts(clean)
    rot_x90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    for part in p_axis:
        part.vertices = part.vertices @ rot_x90.T
        if part.normals is not None:
            part.normals = part.normals @ rot_x90.T
        for mk in list(part.morphs.keys()):
            part.morphs[mk] = part.morphs[mk] @ rot_x90.T
    paths["defect_axis"] = write_glb(p_axis, out / "defect_axis.glb")

    # 8. Blink contact: push eyelid_L into eyeball_L by 4.5 mm at blink=1.0
    p_blink = build_clean_parts(blink_penetration_m=0.0045)
    paths["defect_blink_contact"] = write_glb(p_blink, out / "defect_blink_contact.glb")

    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic GLB fixtures for blender_check")
    parser.add_argument("--out", required=True, help="Output directory for generated GLBs and job.json")
    args = parser.parse_args(argv)
    paths = generate_all_fixtures(args.out)
    print(json.dumps({k: str(v) for k, v in sorted(paths.items())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
