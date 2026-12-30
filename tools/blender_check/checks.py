"""Pure numpy geometry, topology, normal, morph, contact, UV, silhouette, and landmark checks.

NO `bpy` import: this module is directly testable without Blender and shared
between the cold CLI (`check_glb.py`) and future warm worker.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class MeshPart:
    name: str
    region: str
    vertices: np.ndarray  # (N, 3) float64
    faces: np.ndarray  # (M, 3) int64
    normals: np.ndarray | None = None  # (N, 3) float64
    uvs: np.ndarray | None = None  # (N, 2) float64 or (M, 3, 2) float64
    morphs: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (N, 3) float64 deltas
    closed: bool = False
    allowed_open_edges: int = 0
    allowed_non_manifold_edges: int = 0
    morph_allowed: tuple[str, ...] | None = None


def _violation(
    code: str,
    region: str,
    morph: str | None,
    value: float | None,
    measured: Any,
    limit: Any,
    msg: str,
    basis: str = "measured",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    val_r = round(float(value), 6) if value is not None else None
    entry: dict[str, Any] = {
        "code": code,
        "region": region,
        "morph": morph,
        "value": val_r,
        "key": [code, region, morph, val_r],
        "measured": measured,
        "limit": limit,
        "basis": basis,
        "msg": msg,
    }
    if extra:
        entry.update(extra)
    return entry


def _up_axis_index(frame: str) -> int:
    if frame == "blender_z_up":
        return 2
    return 1  # gltf_y_up


def _axis_vector(axis_name: str) -> np.ndarray:
    mapping = {
        "X": np.array([1.0, 0.0, 0.0]),
        "-X": np.array([-1.0, 0.0, 0.0]),
        "Y": np.array([0.0, 1.0, 0.0]),
        "-Y": np.array([0.0, -1.0, 0.0]),
        "Z": np.array([0.0, 0.0, 1.0]),
        "-Z": np.array([0.0, 0.0, -1.0]),
    }
    return mapping.get(axis_name, np.array([0.0, 1.0, 0.0]))


def _weld_vertices(vertices: np.ndarray, weld_tol_m: float) -> np.ndarray:
    """Deterministic position welding via grid quantization.

    Returns remap array of shape (N,) mapping each raw vertex index to its
    canonical welded vertex id.
    """
    if len(vertices) == 0:
        return np.zeros((0,), dtype=np.int64)
    tol = max(float(weld_tol_m), 1e-12)
    q = np.round(vertices / tol).astype(np.int64)
    _, inverse = np.unique(q, axis=0, return_inverse=True)
    return inverse.astype(np.int64)


def _triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if len(faces) == 0:
        return np.zeros((0,), dtype=np.float64)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    return 0.5 * np.linalg.norm(cross, axis=1)


def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    out = np.zeros_like(cross)
    valid = norms[:, 0] > 1e-15
    out[valid] = cross[valid] / norms[valid]
    return out


def _signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def compute_topology_identity(parts: list[MeshPart]) -> str:
    """Stable hash of mesh names, vertex counts, and face index arrays."""
    h = hashlib.sha256()
    for p in sorted(parts, key=lambda x: (x.region, x.name)):
        h.update(p.region.encode("utf-8"))
        h.update(b":")
        h.update(p.name.encode("utf-8"))
        h.update(f":{len(p.vertices)}:{len(p.faces)}:".encode("ascii"))
        h.update(np.ascontiguousarray(p.faces, dtype=np.int64).tobytes())
    return h.hexdigest()


def check_bounds_scale_axes(
    parts: list[MeshPart],
    frame_spec: dict[str, Any],
    frame: str = "gltf_y_up",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    if not parts:
        return {"height_m": 0.0, "diagonal_m": 0.0, "bounds_min": [0, 0, 0], "bounds_max": [0, 0, 0]}, violations

    all_v = np.concatenate([p.vertices for p in parts if len(p.vertices) > 0], axis=0)
    bmin = all_v.min(axis=0)
    bmax = all_v.max(axis=0)
    ext = bmax - bmin
    diag = float(np.linalg.norm(ext))

    up_idx = _up_axis_index(frame)
    expected_up = np.zeros(3, dtype=np.float64)
    expected_up[up_idx] = 1.0
    height_m = float(ext[up_idx])

    exp_h = frame_spec.get("expected_height_m", [0.05, 5.0])
    h_min, h_max = float(exp_h[0]), float(exp_h[1])
    if not (h_min <= height_m <= h_max):
        violations.append(
            _violation(
                "scale_out_of_range",
                "asset",
                None,
                None,
                round(height_m, 6),
                [h_min, h_max],
                f"asset height {height_m:.4f} m outside expected [{h_min:.4f}, {h_max:.4f}] m",
            )
        )

    # Axis orientation check using declared up_regions (e.g. ["head", "crown"] or ["head", "eyeball_L"])
    up_dot: float | None = None
    up_regions = frame_spec.get("up_regions")
    axis_up_dot_min = float(frame_spec.get("axis_up_dot_min", 0.5))
    if isinstance(up_regions, (list, tuple)) and len(up_regions) == 2:
        low_r, high_r = up_regions[0], up_regions[1]
        low_verts = [p.vertices for p in parts if p.region == low_r and len(p.vertices) > 0]
        high_verts = [p.vertices for p in parts if p.region == high_r and len(p.vertices) > 0]
        if low_verts and high_verts:
            c_low = np.concatenate(low_verts, axis=0).mean(axis=0)
            c_high = np.concatenate(high_verts, axis=0).mean(axis=0)
            vec = c_high - c_low
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                up_dot = float(np.dot(vec / norm, expected_up))
                if up_dot < axis_up_dot_min:
                    violations.append(
                        _violation(
                            "axis_up_mismatch",
                            "asset",
                            None,
                            None,
                            round(up_dot, 6),
                            axis_up_dot_min,
                            f"up vector dot({low_r}->{high_r}, up) = {up_dot:.3f} < {axis_up_dot_min:.3f}",
                        )
                    )

    # Optional height-vs-horizontal sanity check when source_up bounds are provided
    exp_bounds = frame_spec.get("expected_bounds_m")
    if isinstance(exp_bounds, dict) and "min" in exp_bounds and "max" in exp_bounds:
        emin = np.asarray(exp_bounds["min"], dtype=np.float64)
        emax = np.asarray(exp_bounds["max"], dtype=np.float64)
        eext = emax - emin
        tol = float(frame_spec.get("scale_tol_frac", 0.25))
        e_up_idx = 2 if frame == "blender_z_up" else _up_axis_index(frame_spec.get("source_up", "Y") == "Z" and "blender_z_up" or "gltf_y_up")
        exp_h_center = float(eext[e_up_idx])
        if exp_h_center > 1e-9 and abs(height_m - exp_h_center) / exp_h_center > tol:
            if not any(v["code"] == "scale_out_of_range" for v in violations):
                violations.append(
                    _violation(
                        "scale_out_of_range",
                        "asset",
                        None,
                        None,
                        round(height_m, 6),
                        round(exp_h_center, 6),
                        f"height {height_m:.4f} m deviates from expected {exp_h_center:.4f} m by > {tol:.0%}",
                    )
                )

    metrics = {
        "frame": frame,
        "units": "m",
        "bounds_min": [round(float(x), 6) for x in bmin],
        "bounds_max": [round(float(x), 6) for x in bmax],
        "extents_m": [round(float(x), 6) for x in ext],
        "height_m": round(height_m, 6),
        "diagonal_m": round(diag, 6),
        "up_dot": round(up_dot, 6) if up_dot is not None else None,
    }
    return metrics, violations


def check_degenerate_tris(
    part: MeshPart,
    vertices: np.ndarray,
    diag_m: float,
    degen_area_frac: float = 1e-10,
    morph: str | None = None,
    value: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    areas = _triangle_areas(vertices, part.faces)
    thresh = float(degen_area_frac) * (diag_m ** 2)
    degen_mask = areas <= thresh
    degen_count = int(np.sum(degen_mask))
    min_area = float(areas.min()) if len(areas) > 0 else 0.0
    violations: list[dict[str, Any]] = []
    if degen_count > 0:
        violations.append(
            _violation(
                "degenerate_tri",
                part.region,
                morph,
                value,
                degen_count,
                0,
                f"{degen_count} degenerate triangle(s) in {part.region} (area <= {thresh:.3e} m^2)",
            )
        )
    return {
        "degenerate_count": degen_count,
        "min_area_m2": round(min_area, 12),
        "threshold_m2": round(thresh, 12),
    }, violations


def _edge_incidence(faces: np.ndarray) -> tuple[int, int]:
    """Return (boundary_edge_count, non_manifold_edge_count) for undirected edges."""
    if len(faces) == 0:
        return 0, 0
    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    edges = np.concatenate([e0, e1, e2], axis=0)
    # Ignore collapsed edges (created by welding)
    keep = edges[:, 0] != edges[:, 1]
    edges = edges[keep]
    if len(edges) == 0:
        return 0, 0
    undir = np.sort(edges, axis=1)
    _, counts = np.unique(undir, axis=0, return_counts=True)
    boundary = int(np.sum(counts == 1))
    non_manifold = int(np.sum(counts > 2))
    return boundary, non_manifold


def check_topology_edges(
    part: MeshPart,
    weld_tol_m: float = 1e-6,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_boundary, raw_non_manifold = _edge_incidence(part.faces)
    remap = _weld_vertices(part.vertices, weld_tol_m)
    welded_faces = remap[part.faces] if len(part.faces) > 0 else part.faces
    welded_boundary, welded_non_manifold = _edge_incidence(welded_faces)

    violations: list[dict[str, Any]] = []
    if welded_boundary > part.allowed_open_edges:
        violations.append(
            _violation(
                "boundary_edges",
                part.region,
                None,
                None,
                welded_boundary,
                part.allowed_open_edges,
                f"{part.region}: {welded_boundary} welded boundary edges > allowed {part.allowed_open_edges}",
            )
        )
    if welded_non_manifold > part.allowed_non_manifold_edges:
        violations.append(
            _violation(
                "non_manifold_edges",
                part.region,
                None,
                None,
                welded_non_manifold,
                part.allowed_non_manifold_edges,
                f"{part.region}: {welded_non_manifold} welded non-manifold edges > allowed {part.allowed_non_manifold_edges}",
            )
        )
    metrics = {
        "weld_tol_m": float(weld_tol_m),
        "raw_boundary": raw_boundary,
        "raw_non_manifold": raw_non_manifold,
        "welded_boundary": welded_boundary,
        "welded_non_manifold": welded_non_manifold,
    }
    return metrics, violations


def check_normals_and_winding(
    part: MeshPart,
    weld_tol_m: float = 1e-6,
    normal_angle_deg: float = 60.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []

    # 1. Winding conflicts on welded directed edges
    remap = _weld_vertices(part.vertices, weld_tol_m)
    welded_faces = remap[part.faces] if len(part.faces) > 0 else part.faces
    dir_conflicts = 0
    if len(welded_faces) > 0:
        edges = np.concatenate(
            [welded_faces[:, [0, 1]], welded_faces[:, [1, 2]], welded_faces[:, [2, 0]]],
            axis=0,
        )
        edges = edges[edges[:, 0] != edges[:, 1]]
        if len(edges) > 0:
            dir_counts: dict[tuple[int, int], int] = {}
            undir_counts: dict[tuple[int, int], int] = {}
            for a, b in edges.tolist():
                dk = (a, b)
                uk = (a, b) if a < b else (b, a)
                dir_counts[dk] = dir_counts.get(dk, 0) + 1
                undir_counts[uk] = undir_counts.get(uk, 0) + 1
            for (a, b), c in dir_counts.items():
                uk = (a, b) if a < b else (b, a)
                if c > 1 and undir_counts.get(uk, 0) == 2:
                    dir_conflicts += 1

    if dir_conflicts > 0:
        violations.append(
            _violation(
                "winding_conflict",
                part.region,
                None,
                None,
                dir_conflicts,
                0,
                f"{part.region}: {dir_conflicts} winding conflict edge(s)",
            )
        )

    # 2. Signed volume check ONLY on declared closed parts
    signed_vol: float | None = None
    if part.closed:
        signed_vol = _signed_volume(part.vertices, part.faces)
        if signed_vol < 0.0:
            violations.append(
                _violation(
                    "inverted_shell",
                    part.region,
                    None,
                    None,
                    round(signed_vol, 9),
                    0.0,
                    f"{part.region}: closed shell has negative signed volume ({signed_vol:.6e} m^3)",
                )
            )

    # 3. Stored-vs-face normal angle check
    max_angle_deg = 0.0
    bad_normal_faces = 0
    if part.normals is not None and len(part.normals) == len(part.vertices) and len(part.faces) > 0:
        fn = _face_normals(part.vertices, part.faces)
        sn = part.normals[part.faces].mean(axis=1)
        sn_norm = np.linalg.norm(sn, axis=1, keepdims=True)
        valid = (sn_norm[:, 0] > 1e-12) & (np.linalg.norm(fn, axis=1) > 1e-12)
        if np.any(valid):
            sn_unit = sn[valid] / sn_norm[valid]
            dots = np.clip(np.einsum("ij,ij->i", fn[valid], sn_unit), -1.0, 1.0)
            angles = np.degrees(np.arccos(dots))
            max_angle_deg = float(angles.max())
            bad_normal_faces = int(np.sum(angles > float(normal_angle_deg)))
            if bad_normal_faces > 0:
                violations.append(
                    _violation(
                        "normal_mismatch",
                        part.region,
                        None,
                        None,
                        bad_normal_faces,
                        0,
                        f"{part.region}: {bad_normal_faces} face(s) exceed stored-vs-face normal angle {normal_angle_deg} deg (max {max_angle_deg:.1f} deg)",
                    )
                )

    metrics = {
        "winding_conflicts": dir_conflicts,
        "signed_volume_m3": round(signed_vol, 9) if signed_vol is not None else None,
        "max_normal_angle_deg": round(max_angle_deg, 4),
        "bad_normal_faces": bad_normal_faces,
    }
    return metrics, violations


def check_morph_integrity(
    part: MeshPart,
    morph_spec: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    zero_tol = float(morph_spec.get("zero_tol_m", 1e-7))
    leak_tol = float(morph_spec.get("region_leak_tol_m", 1e-5))
    allowed_regions_map = morph_spec.get("allowed_regions", {})

    summary: dict[str, Any] = {}
    for morph_name in sorted(part.morphs.keys()):
        delta = np.asarray(part.morphs[morph_name], dtype=np.float64)
        finite = bool(np.all(np.isfinite(delta)))
        if not finite:
            violations.append(
                _violation(
                    "morph_non_finite",
                    part.region,
                    morph_name,
                    None,
                    "non_finite",
                    "finite",
                    f"{part.region} morph '{morph_name}' contains NaN/Inf deltas",
                )
            )
            summary[morph_name] = {"finite": False, "max_disp_m": None, "moved_verts": 0}
            continue

        # Zero effect at value 0.0
        zero_disp = float(np.max(np.abs((part.vertices + 0.0 * delta) - part.vertices))) if len(delta) > 0 else 0.0
        if zero_disp > zero_tol:
            violations.append(
                _violation(
                    "morph_nonzero_at_zero",
                    part.region,
                    morph_name,
                    0.0,
                    round(zero_disp, 9),
                    zero_tol,
                    f"{part.region} morph '{morph_name}' moves mesh at value 0.0 by {zero_disp:.3e} m",
                )
            )

        dists = np.linalg.norm(delta, axis=1) if len(delta) > 0 else np.zeros((0,))
        max_disp = float(dists.max()) if len(dists) > 0 else 0.0
        moved = int(np.sum(dists > leak_tol))

        # Check allowed regions
        if isinstance(allowed_regions_map, dict) and morph_name in allowed_regions_map:
            allowed = set(allowed_regions_map[morph_name])
            if part.region not in allowed and max_disp > leak_tol:
                violations.append(
                    _violation(
                        "morph_region_leak",
                        part.region,
                        morph_name,
                        1.0,
                        round(max_disp, 6),
                        leak_tol,
                        f"morph '{morph_name}' unexpectedly moves region '{part.region}' by {max_disp:.5f} m",
                    )
                )
        elif part.morph_allowed is not None and morph_name not in part.morph_allowed and max_disp > leak_tol:
            violations.append(
                _violation(
                    "morph_region_leak",
                    part.region,
                    morph_name,
                    1.0,
                    round(max_disp, 6),
                    leak_tol,
                    f"morph '{morph_name}' not allowed in region '{part.region}' (max disp {max_disp:.5f} m)",
                )
            )

        summary[morph_name] = {
            "finite": True,
            "max_disp_m": round(max_disp, 6),
            "moved_verts": moved,
        }
    return summary, violations


def _point_to_triangle_closest_sq(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized closest point on triangle (a, b, c) for point p (single point, M triangles).

    Returns (closest_points (M, 3), sq_dists (M,)).
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    closest = np.empty_like(a)

    # Region 1: vertex A
    r1 = (d1 <= 0.0) & (d2 <= 0.0)
    closest[r1] = a[r1]

    # Region 2: vertex B
    r2 = (d3 >= 0.0) & (d4 <= d3) & (~r1)
    closest[r2] = b[r2]

    # Region 3: edge AB
    vc = d1 * d4 - d3 * d2
    r3 = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (~r1) & (~r2)
    if np.any(r3):
        denom = d1[r3] - d3[r3]
        v = np.where(np.abs(denom) > 1e-18, d1[r3] / denom, 0.0)
        closest[r3] = a[r3] + v[:, None] * ab[r3]

    # Region 4: vertex C
    r4 = (d6 >= 0.0) & (d5 <= d6) & (~r1) & (~r2) & (~r3)
    closest[r4] = c[r4]

    # Region 5: edge AC
    vb = d5 * d2 - d1 * d6
    r5 = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~r1) & (~r2) & (~r3) & (~r4)
    if np.any(r5):
        denom = d2[r5] - d6[r5]
        w = np.where(np.abs(denom) > 1e-18, d2[r5] / denom, 0.0)
        closest[r5] = a[r5] + w[:, None] * ac[r5]

    # Region 6: edge BC
    va = d3 * d6 - d5 * d4
    r6 = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & (~r1) & (~r2) & (~r3) & (~r4) & (~r5)
    if np.any(r6):
        denom = (d4[r6] - d3[r6]) + (d5[r6] - d6[r6])
        w = np.where(np.abs(denom) > 1e-18, (d4[r6] - d3[r6]) / denom, 0.0)
        closest[r6] = b[r6] + w[:, None] * (c[r6] - b[r6])

    # Region 7: interior
    r7 = ~(r1 | r2 | r3 | r4 | r5 | r6)
    if np.any(r7):
        denom = va[r7] + vb[r7] + vc[r7]
        safe = np.where(np.abs(denom) > 1e-18, denom, 1.0)
        v = vb[r7] / safe
        w = vc[r7] / safe
        closest[r7] = a[r7] + v[:, None] * ab[r7] + w[:, None] * ac[r7]

    diff = p - closest
    sq = np.einsum("ij,ij->i", diff, diff)
    return closest, sq


def _max_penetration_mm(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    faces_b: np.ndarray,
) -> float:
    """Compute maximum penetration depth (mm) of vertices A inside closed surface B."""
    if len(verts_a) == 0 or len(faces_b) == 0:
        return 0.0

    # Broad-phase AABB filter on B
    bmin = verts_b.min(axis=0)
    bmax = verts_b.max(axis=0)
    in_box = np.all((verts_a >= bmin) & (verts_a <= bmax), axis=1)
    candidates = verts_a[in_box]
    if len(candidates) == 0:
        return 0.0

    a = verts_b[faces_b[:, 0]]
    b = verts_b[faces_b[:, 1]]
    c = verts_b[faces_b[:, 2]]
    fn = _face_normals(verts_b, faces_b)

    max_depth_m = 0.0
    for p in candidates:
        closest, sq = _point_to_triangle_closest_sq(p, a, b, c)
        idx = int(np.argmin(sq))
        dist = math.sqrt(float(sq[idx]))
        # Inside test: vector from closest surface point to p opposes outward face normal
        vec = p - closest[idx]
        if float(np.dot(vec, fn[idx])) < 0.0:
            if dist > max_depth_m:
                max_depth_m = dist
    return max_depth_m * 1000.0


def _eval_part_vertices(part: MeshPart, morph_name: str | None, value: float) -> np.ndarray:
    if morph_name is None or morph_name not in part.morphs:
        return part.vertices
    return part.vertices + float(value) * part.morphs[morph_name]


def check_contact_pairs(
    parts_by_region: dict[str, list[MeshPart]],
    contact_pairs: list[dict[str, Any]],
    default_morph_values: list[float] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    results: dict[str, Any] = {}
    default_vals = [float(x) for x in (default_morph_values or [0.0, 0.25, 0.5, 0.75, 1.0])]

    for pair in contact_pairs:
        name = pair["name"]
        ra = pair["region_a"]
        rb = pair["region_b"]
        depth_limit_mm = float(pair.get("depth_limit_mm", 0.2))
        morph_name = pair.get("morph_name")
        vals = sorted({float(v) for v in pair.get("morph_values", default_vals)})

        parts_a = parts_by_region.get(ra, [])
        parts_b = parts_by_region.get(rb, [])
        if not parts_a or not parts_b:
            results[name] = {"status": "missing_region", "max_depth_mm": 0.0}
            continue

        # Collect morphs to test (declared morph_name or base only if None)
        morph_list: list[str | None]
        if morph_name:
            morph_list = [morph_name]
        else:
            all_morphs = sorted({m for p in parts_a + parts_b for m in p.morphs.keys()})
            morph_list = all_morphs if all_morphs else [None]

        pair_max_depth = 0.0
        first_fail_val: float | None = None
        samples_out: list[dict[str, Any]] = []

        for mname in morph_list:
            sample_vals = vals if mname is not None else [0.0]
            prev_pass: float | None = None
            first_fail_m: float | None = None
            for val in sample_vals:
                va = np.concatenate([_eval_part_vertices(p, mname, val) for p in parts_a], axis=0)
                vb_list = []
                fb_list = []
                offset = 0
                for pb in parts_b:
                    vb_p = _eval_part_vertices(pb, mname, val)
                    vb_list.append(vb_p)
                    fb_list.append(pb.faces + offset)
                    offset += len(vb_p)
                vb = np.concatenate(vb_list, axis=0)
                fb = np.concatenate(fb_list, axis=0)
                depth_mm = _max_penetration_mm(va, vb, fb)
                if depth_mm > pair_max_depth:
                    pair_max_depth = depth_mm
                samples_out.append({"morph": mname, "value": round(val, 6), "depth_mm": round(depth_mm, 4)})
                if depth_mm > depth_limit_mm:
                    if first_fail_m is None:
                        first_fail_m = val
                        # Bisect between prev_pass and val to pinpoint first_fail
                        if prev_pass is not None:
                            lo, hi = prev_pass, val
                            for _ in range(8):
                                mid = 0.5 * (lo + hi)
                                va_m = np.concatenate([_eval_part_vertices(p, mname, mid) for p in parts_a], axis=0)
                                vb_m = np.concatenate([_eval_part_vertices(p, mname, mid) for p in parts_b], axis=0)
                                if _max_penetration_mm(va_m, vb_m, fb) > depth_limit_mm:
                                    hi = mid
                                else:
                                    lo = mid
                            first_fail_m = hi
                        if first_fail_val is None or first_fail_m < first_fail_val:
                            first_fail_val = first_fail_m
                    violations.append(
                        _violation(
                            "contact_penetration",
                            name,
                            mname,
                            val,
                            round(depth_mm, 4),
                            depth_limit_mm,
                            f"{name} penetrates {depth_mm:.3f} mm > {depth_limit_mm:.3f} mm at {mname}={val:.2f}",
                            extra={"first_fail": round(first_fail_m, 4)},
                        )
                    )
                else:
                    prev_pass = val

        results[name] = {
            "max_depth_mm": round(pair_max_depth, 4),
            "limit_mm": depth_limit_mm,
            "first_fail": round(first_fail_val, 4) if first_fail_val is not None else None,
            "samples": samples_out,
        }

    return results, violations


def check_uvs(
    part: MeshPart,
    uv_spec: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    require_uv = bool(uv_spec.get("require_uv", True))
    allow_out_of_unit = bool(uv_spec.get("allow_out_of_unit", True))
    allow_flipped = bool(uv_spec.get("allow_flipped_islands", False))
    zero_area_tol = float(uv_spec.get("zero_area_tol", 1e-10))

    if part.uvs is None:
        if require_uv:
            violations.append(
                _violation(
                    "uv_missing",
                    part.region,
                    None,
                    None,
                    False,
                    True,
                    f"{part.region}: missing UV layer",
                )
            )
        return {"present": False, "zero_area_tris": 0, "flipped_tris": 0, "out_of_unit": 0}, violations

    uv = np.asarray(part.uvs, dtype=np.float64)
    if not np.all(np.isfinite(uv)):
        violations.append(
            _violation(
                "uv_nan",
                part.region,
                None,
                None,
                "non_finite",
                "finite",
                f"{part.region}: UV layer contains NaN/Inf",
            )
        )
        return {"present": True, "finite": False}, violations

    if uv.ndim == 2 and uv.shape[1] == 2:
        tri_uv = uv[part.faces] if len(part.faces) > 0 else np.zeros((0, 3, 2), dtype=np.float64)
    elif uv.ndim == 3 and uv.shape[1:] == (3, 2):
        tri_uv = uv
    else:
        violations.append(
            _violation(
                "uv_invalid_shape",
                part.region,
                None,
                None,
                list(uv.shape),
                "(N,2)|(M,3,2)",
                f"{part.region}: invalid UV shape {uv.shape}",
            )
        )
        return {"present": True, "finite": True}, violations

    e1 = tri_uv[:, 1, :] - tri_uv[:, 0, :]
    e2 = tri_uv[:, 2, :] - tri_uv[:, 0, :]
    signed_area = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    zero_count = int(np.sum(np.abs(signed_area) <= zero_area_tol))
    flipped_count = int(np.sum(signed_area < -zero_area_tol))
    out_of_unit = int(np.sum((uv < -1e-6) | (uv > 1.0 + 1e-6)))

    if zero_count > 0:
        violations.append(
            _violation(
                "uv_zero_area",
                part.region,
                None,
                None,
                zero_count,
                0,
                f"{part.region}: {zero_count} zero-area UV triangle(s)",
            )
        )
    if flipped_count > 0 and not allow_flipped:
        violations.append(
            _violation(
                "uv_flipped",
                part.region,
                None,
                None,
                flipped_count,
                0,
                f"{part.region}: {flipped_count} flipped UV triangle(s)",
            )
        )
    if out_of_unit > 0 and not allow_out_of_unit:
        violations.append(
            _violation(
                "uv_out_of_unit",
                part.region,
                None,
                None,
                out_of_unit,
                0,
                f"{part.region}: {out_of_unit} UV coordinate(s) outside [0, 1]",
            )
        )

    return {
        "present": True,
        "finite": True,
        "zero_area_tris": zero_count,
        "flipped_tris": flipped_count,
        "out_of_unit": out_of_unit,
    }, violations


def _camera_basis(camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos = np.asarray(camera["position"], dtype=np.float64)
    target = np.asarray(camera["target"], dtype=np.float64)
    up_hint = np.asarray(camera["up"], dtype=np.float64)
    fwd = target - pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, up_hint)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, fwd)
    return pos, right, up, fwd


def project_points(points: np.ndarray, camera: dict[str, Any]) -> np.ndarray:
    """Project (N, 3) world points to (N, 2) pixel coordinates (origin top-left)."""
    pos, right, up, fwd = _camera_basis(camera)
    w = float(camera["width"])
    h = float(camera["height"])
    rel = points - pos
    xc = rel @ right
    yc = rel @ up
    zc = rel @ fwd

    if "ortho_scale" in camera and camera["ortho_scale"] is not None:
        scale = float(camera["ortho_scale"])
        aspect = w / h
        xn = xc / (0.5 * scale * aspect)
        yn = yc / (0.5 * scale)
    else:
        fov_rad = math.radians(float(camera.get("fov_deg", 35.0)))
        f = 1.0 / math.tan(0.5 * fov_rad)
        aspect = w / h
        safe_z = np.where(zc > 1e-6, zc, 1e-6)
        xn = (xc * f / aspect) / safe_z
        yn = (yc * f) / safe_z

    px = (xn * 0.5 + 0.5) * (w - 1.0)
    py = (0.5 - yn * 0.5) * (h - 1.0)
    return np.stack([px, py], axis=1)


def render_silhouette_mask(parts: list[MeshPart], camera: dict[str, Any]) -> np.ndarray:
    """Pure numpy CPU silhouette rasterizer returning bool array of shape (H, W)."""
    w = int(camera["width"])
    h = int(camera["height"])
    mask = np.zeros((h, w), dtype=bool)
    for part in parts:
        if len(part.faces) == 0 or len(part.vertices) == 0:
            continue
        pts = project_points(part.vertices, camera)
        tris = pts[part.faces]
        for t in tris:
            x0, y0 = float(t[0, 0]), float(t[0, 1])
            x1, y1 = float(t[1, 0]), float(t[1, 1])
            x2, y2 = float(t[2, 0]), float(t[2, 1])
            xmin = max(0, int(math.floor(min(x0, x1, x2))))
            xmax = min(w - 1, int(math.ceil(max(x0, x1, x2))))
            ymin = max(0, int(math.floor(min(y0, y1, y2))))
            ymax = min(h - 1, int(math.ceil(max(y0, y1, y2))))
            if xmin > xmax or ymin > ymax:
                continue
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-12:
                continue
            xs = np.arange(xmin, xmax + 1, dtype=np.float64)[None, :]
            ys = np.arange(ymin, ymax + 1, dtype=np.float64)[:, None]
            a = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
            b = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
            c = 1.0 - a - b
            inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
            mask[ymin : ymax + 1, xmin : xmax + 1] |= inside
    return mask


def _extract_contour(mask: np.ndarray) -> np.ndarray:
    """Return (K, 2) array of (y, x) contour pixel coordinates (4-connected boundary)."""
    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.float64)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    boundary = mask & (~interior)
    return np.argwhere(boundary).astype(np.float64)


def _directed_contour_distances(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Exact minimum Euclidean distance from each pixel in src to dst (chunked numpy)."""
    if len(src) == 0 or len(dst) == 0:
        return np.zeros((0,), dtype=np.float64)
    out = np.empty((len(src),), dtype=np.float64)
    chunk = 256
    for i in range(0, len(src), chunk):
        s = src[i : i + chunk]
        diff = s[:, None, :] - dst[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        out[i : i + chunk] = np.sqrt(np.min(d2, axis=1))
    return out


def compare_silhouettes(mask_ref: np.ndarray, mask_cand: np.ndarray) -> dict[str, float]:
    """Compute IoU and symmetric contour distance (mean_px, p95_px)."""
    inter = int(np.sum(mask_ref & mask_cand))
    union = int(np.sum(mask_ref | mask_cand))
    iou = float(inter / union) if union > 0 else 1.0

    c_ref = _extract_contour(mask_ref)
    c_cand = _extract_contour(mask_cand)
    if len(c_ref) == 0 and len(c_cand) == 0:
        return {"iou": iou, "mean_px": 0.0, "p95_px": 0.0}
    if len(c_ref) == 0 or len(c_cand) == 0:
        diag = float(math.hypot(mask_ref.shape[0], mask_ref.shape[1]))
        return {"iou": iou, "mean_px": round(diag, 4), "p95_px": round(diag, 4)}

    d_rc = _directed_contour_distances(c_ref, c_cand)
    d_cr = _directed_contour_distances(c_cand, c_ref)
    sym = np.concatenate([d_rc, d_cr], axis=0)
    return {
        "iou": round(iou, 6),
        "mean_px": round(float(np.mean(sym)), 4),
        "p95_px": round(float(np.percentile(sym, 95)), 4),
    }


def check_landmarks(
    landmarks_3d: dict[str, np.ndarray],
    camera: dict[str, Any],
    ref_landmarks_2d: dict[str, list[list[float]]],
    basis: str = "observed",
) -> dict[str, dict[str, Any]]:
    """Compute pixel reprojection error per landmark group with explicit basis."""
    out: dict[str, dict[str, Any]] = {}
    for group in sorted(ref_landmarks_2d.keys()):
        if group not in landmarks_3d:
            continue
        pts_3d = np.asarray(landmarks_3d[group], dtype=np.float64)
        ref_2d = np.asarray(ref_landmarks_2d[group], dtype=np.float64)
        if len(pts_3d) == 0 or len(pts_3d) != len(ref_2d):
            continue
        proj_2d = project_points(pts_3d, camera)
        errs = np.linalg.norm(proj_2d - ref_2d, axis=1)
        out[group] = {
            "mean_px": round(float(np.mean(errs)), 4),
            "max_px": round(float(np.max(errs)), 4),
            "count": int(len(errs)),
            "basis": basis,
        }
    return out


def evaluate_asset(
    parts: list[MeshPart],
    job: dict[str, Any],
    frame: str = "gltf_y_up",
    landmarks_3d: dict[str, np.ndarray] | None = None,
    ref_silhouettes: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run all P0 checks deterministically and produce a structured report dict."""
    limits = job.get("limits", {})
    weld_tol_m = float(limits.get("weld_tol_m", 1e-6))
    degen_area_frac = float(limits.get("degen_area_frac", 1e-10))
    normal_angle_deg = float(limits.get("normal_angle_deg", 60.0))
    frame_spec = job.get("frame", {})
    morph_spec = job.get("morphs", {})
    uv_spec = job.get("uv", {})
    contact_pairs = job.get("contact_pairs", [])

    # Apply region metadata from job.json onto MeshPart objects without mutating caller inputs
    region_meta = {r["name"]: r for r in job.get("regions", []) if isinstance(r, dict) and "name" in r}
    enriched_parts: list[MeshPart] = []
    for p in parts:
        rm = region_meta.get(p.region, {})
        enriched_parts.append(
            MeshPart(
                name=p.name,
                region=p.region,
                vertices=np.asarray(p.vertices, dtype=np.float64),
                faces=np.asarray(p.faces, dtype=np.int64),
                normals=np.asarray(p.normals, dtype=np.float64) if p.normals is not None else None,
                uvs=np.asarray(p.uvs, dtype=np.float64) if p.uvs is not None else None,
                morphs={k: np.asarray(v, dtype=np.float64) for k, v in p.morphs.items()},
                closed=bool(rm.get("closed", p.closed)),
                allowed_open_edges=int(rm.get("allowed_open_edges", p.allowed_open_edges)),
                allowed_non_manifold_edges=int(rm.get("allowed_non_manifold_edges", p.allowed_non_manifold_edges)),
                morph_allowed=tuple(rm["morph_allowed"]) if "morph_allowed" in rm else p.morph_allowed,
            )
        )
    enriched_parts.sort(key=lambda x: (x.region, x.name))

    checks_run: dict[str, str] = {}
    violations: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    terms: dict[str, dict[str, Any]] = {}

    # 1. Bounds / scale / axes
    bounds_m, v_bounds = check_bounds_scale_axes(enriched_parts, frame_spec, frame=frame)
    metrics["bounds"] = bounds_m
    violations.extend(v_bounds)
    checks_run["bounds_scale_axes"] = "ok"
    diag_m = float(bounds_m["diagonal_m"])

    # 2. Per-part geometry checks
    per_part: dict[str, Any] = {}
    parts_by_region: dict[str, list[MeshPart]] = {}
    for p in enriched_parts:
        parts_by_region.setdefault(p.region, []).append(p)
        degen_m, v_degen = check_degenerate_tris(p, p.vertices, diag_m, degen_area_frac)
        topo_m, v_topo = check_topology_edges(p, weld_tol_m)
        norm_m, v_norm = check_normals_and_winding(p, weld_tol_m, normal_angle_deg)
        morph_m, v_morph = check_morph_integrity(p, morph_spec)
        uv_m, v_uv = check_uvs(p, uv_spec)

        # Also check degenerate tris at morph extreme 1.0
        for mname in sorted(p.morphs.keys()):
            if np.all(np.isfinite(p.morphs[mname])):
                vm = _eval_part_vertices(p, mname, 1.0)
                _, v_degen_m = check_degenerate_tris(p, vm, diag_m, degen_area_frac, morph=mname, value=1.0)
                violations.extend(v_degen_m)

        violations.extend(v_degen)
        violations.extend(v_topo)
        violations.extend(v_norm)
        violations.extend(v_morph)
        violations.extend(v_uv)
        per_part[f"{p.region}/{p.name}"] = {
            "vertices": int(len(p.vertices)),
            "triangles": int(len(p.faces)),
            "closed": p.closed,
            "degenerate": degen_m,
            "topology": topo_m,
            "normals": norm_m,
            "morphs": morph_m,
            "uv": uv_m,
        }

    metrics["parts"] = per_part
    checks_run["degenerate_tris"] = "ok"
    checks_run["topology_edges"] = "ok"
    checks_run["normals_winding"] = "ok"
    checks_run["morph_integrity"] = "ok"
    checks_run["uv"] = "ok"

    # 3. Declared contact pairs
    contact_m, v_contact = check_contact_pairs(
        parts_by_region,
        contact_pairs,
        default_morph_values=morph_spec.get("sample_values", [0.0, 0.25, 0.5, 0.75, 1.0]),
    )
    metrics["contacts"] = contact_m
    violations.extend(v_contact)
    checks_run["contact_pairs"] = "ok"

    # 4. Fixed-camera silhouettes & landmark reprojection
    cam_by_id = {c["id"]: c for c in job.get("cameras", []) if isinstance(c, dict) and "id" in c}
    refs = job.get("references", [])
    sil_metrics: dict[str, Any] = {}
    lm_metrics: dict[str, Any] = {}

    for ref in sorted(refs, key=lambda r: r.get("id", "")):
        cam_id = ref.get("camera_id")
        ref_id = ref.get("id", cam_id or "ref")
        basis = ref.get("basis", "estimated")
        if cam_id not in cam_by_id:
            continue
        cam = cam_by_id[cam_id]
        if ref_silhouettes and ref_id in ref_silhouettes:
            cand_mask = render_silhouette_mask(enriched_parts, cam)
            sil = compare_silhouettes(ref_silhouettes[ref_id], cand_mask)
            sil["basis"] = basis
            sil_metrics[ref_id] = sil
            terms[f"outline_{ref_id}_p95_px"] = {"value": sil["p95_px"], "basis": basis, "unit": "px"}
            terms[f"outline_{ref_id}_mean_px"] = {"value": sil["mean_px"], "basis": basis, "unit": "px"}
        if landmarks_3d and isinstance(ref.get("landmarks"), dict):
            lm = check_landmarks(landmarks_3d, cam, ref["landmarks"], basis=basis)
            lm_metrics[ref_id] = lm
            for grp, info in sorted(lm.items()):
                terms[f"lm_{ref_id}_{grp}_px"] = {"value": info["mean_px"], "basis": basis, "unit": "px"}

    metrics["silhouettes"] = sil_metrics
    metrics["landmarks"] = lm_metrics
    checks_run["silhouettes_landmarks"] = "ok"

    # Canonical violation sort for deterministic JSON output
    violations.sort(key=lambda v: (v["code"], v["region"], str(v["morph"]), str(v["value"]), str(v["msg"])))

    return {
        "schema_version": "1.0",
        "frame": frame,
        "units": "m",
        "valid": True,
        "complete": all(st == "ok" for st in checks_run.values()),
        "topology_id": compute_topology_identity(enriched_parts),
        "checks_run": checks_run,
        "metrics": metrics,
        "terms": terms,
        "violations": violations,
        "summary": {
            "violation_count": len(violations),
            "violation_codes": sorted({v["code"] for v in violations}),
        },
    }
