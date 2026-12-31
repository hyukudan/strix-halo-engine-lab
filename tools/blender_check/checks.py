"""Pure numpy geometry, topology, normal, morph, contact, UV, silhouette, and landmark checks.

NO `bpy` import: this module is directly testable without Blender and shared
between the cold CLI (`check_glb.py`) and future warm worker.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
import hashlib
import math
from dataclasses import dataclass, field, replace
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
    anchors: dict[str, np.ndarray] = field(default_factory=dict)
    uv_channels: dict[str, np.ndarray] = field(default_factory=dict)
    # Optional per-material bindings supplied by extraction. Map records hold
    # channel, image identifier, decoded status and color/data role.
    materials: dict[str, dict[str, Any]] = field(default_factory=dict)


def defect_identity(v):
    return (v["code"], v.get("object"), v["region"], v.get("morph"), v.get("sample", v.get("value")))


def measured_excess(v):
    x, limit = v.get("measured"), v.get("limit")
    if isinstance(x, (float, int)):
        if isinstance(limit, (float, int)):
            return abs(x - limit)
        if isinstance(limit, (list, tuple)) and len(limit) == 2:
            return max(limit[0] - x, x - limit[1], 0)
    return 1


def defect_regressions(candidate, baseline, best):
    """Match worst to worst within each identity against both reference lists."""

    def grouped(rows):
        groups = defaultdict(list)
        for row in rows:
            groups[defect_identity(row)].append(row)
        for group in groups.values():
            group.sort(key=measured_excess, reverse=True)
        return groups

    refs = grouped(baseline), grouped(best)
    return [
        row
        for key, rows in grouped(candidate).items()
        for i, row in enumerate(rows)
        if any(i >= len(ref[key]) or measured_excess(row) > measured_excess(ref[key][i]) for ref in refs)
    ]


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
    val_r = float(value) if value is not None else None
    entry: dict[str, Any] = {
        "code": code,
        "region": region,
        "morph": morph,
        "value": val_r,
        "object": None,
        "measured": measured,
        "limit": limit,
        "basis": basis,
        "msg": msg,
    }
    if extra:
        entry.update(extra)
    entry["key"] = list(defect_identity(entry))
    entry["excess"] = measured_excess(entry)
    return entry


def _identify(rows, name):
    for row in rows:
        row["object"] = name
        row["key"] = list(defect_identity(row))
    return rows


def _up_axis_index(frame: str) -> int:
    if frame == "blender_z_up":
        return 2
    if frame != "gltf_y_up":
        raise ValueError("unknown coordinate frame")
    return 1


def _axis_vector(axis_name: str) -> np.ndarray:
    mapping = {
        "X": np.array([1.0, 0.0, 0.0]),
        "-X": np.array([-1.0, 0.0, 0.0]),
        "Y": np.array([0.0, 1.0, 0.0]),
        "-Y": np.array([0.0, -1.0, 0.0]),
        "Z": np.array([0.0, 0.0, 1.0]),
        "-Z": np.array([0.0, 0.0, -1.0]),
    }
    return mapping[axis_name]


def _weld_vertices(vertices: np.ndarray, weld_tol_m: float) -> np.ndarray:
    """Match only representatives within Euclidean tolerance, including across cells."""
    if weld_tol_m == 0:
        return np.unique(vertices, axis=0, return_inverse=True)[1].reshape(-1)
    if not math.isfinite(weld_tol_m) or weld_tol_m < 0:
        raise ValueError("invalid weld tolerance")
    cells = defaultdict(list)
    offsets = tuple(product((-1, 0, 1), repeat=3))
    remap = np.arange(len(vertices))
    for i, point in enumerate(vertices):
        x, y, z = (math.floor(v / weld_tol_m) for v in point)
        match = min(
            (
                j
                for dx, dy, dz in offsets
                for j in cells.get((x + dx, y + dy, z + dz), ())
                if math.dist(vertices[j], point) <= weld_tol_m
            ),
            default=i,
        )
        remap[i] = match
        if match == i:
            cells[x, y, z].append(i)
    return remap


def _frame_rotation(spec, frame):
    up = spec.get("source_up", "XYZ"[_up_axis_index(frame)])
    if up not in ("Y", "Z") or spec.get("units", "m") != "m":
        raise ValueError("unsupported source frame")
    if up == "XYZ"[_up_axis_index(frame)]:
        return np.eye(3)
    y_to_z = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    return y_to_z if up == "Y" else y_to_z.T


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
    rotation = _frame_rotation(frame_spec, frame)
    if not any(len(p.vertices) for p in parts):
        violations.append(_violation("empty_asset", "asset", None, None, 0, 1, "No vertices"))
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
                height_m,
                [h_min, h_max],
                f"asset height {height_m:.4f} m outside expected [{h_min:.4f}, {h_max:.4f}] m",
            )
        )

    def axis_check(label, regions, expected, threshold):
        if regions is None:
            return None
        centers = []
        for region in regions:
            vs = [p.vertices for p in parts if p.region == region and len(p.vertices)]
            if vs:
                centers.append(np.concatenate(vs).mean(axis=0))
        dot = None
        if len(centers) == 2:
            delta = centers[1] - centers[0]
            length = np.linalg.norm(delta)
            if length > 0:
                dot = float(delta @ expected / length)
        if dot is None or dot < threshold:
            violations.append(
                _violation(
                    f"axis_{label}_mismatch",
                    "asset",
                    None,
                    None,
                    dot,
                    threshold,
                    f"Cannot verify {label} direction from {regions}",
                )
            )
        return dot

    up_dot = axis_check("up", frame_spec.get("up_regions"), expected_up, frame_spec.get("axis_up_dot_min", 0.5))
    source_up = frame_spec.get("source_up", "XYZ"[up_idx])
    forward = rotation @ _axis_vector(frame_spec.get("source_forward", "Z" if source_up == "Y" else "-Y"))
    if forward @ expected_up:
        raise ValueError("forward parallel to up")
    front_dot = axis_check(
        "forward", frame_spec.get("front_regions"), forward, frame_spec.get("axis_forward_dot_min", 0.5)
    )
    bounds = frame_spec.get("expected_bounds_m")
    if bounds:
        expected = np.abs(rotation) @ (np.asarray(bounds["max"]) - bounds["min"])
        tol = frame_spec.get("scale_tol_frac", 0.25)
        for axis, actual, target in zip("XYZ", ext, expected):
            if target < 0 or tol < 0:
                raise ValueError("invalid expected bounds")
            if abs(actual - target) > max(1e-12, tol * target):
                violations.append(
                    _violation(
                        "scale_out_of_range",
                        "asset",
                        None,
                        None,
                        float(actual),
                        [float(target * (1 - tol)), float(target * (1 + tol))],
                        f"{axis} extent outside tolerance",
                        extra={"object": axis},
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
        "forward_dot": front_dot,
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
    tri = vertices[part.faces]
    edges = tri - np.roll(tri, 1, axis=1)
    longest_sq = np.max(np.sum(edges**2, axis=2), axis=1)
    degen_mask = areas == 0
    slivers = int(np.sum((areas > 0) & (areas <= degen_area_frac * longest_sq)))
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
                f"{degen_count} degenerate triangle(s) in {part.region}",
            )
        )
    return {
        "degenerate_count": degen_count,
        "min_area_m2": min_area,
        "threshold_m2": 0.0,
        "sliver_count": slivers,
        "local_area_frac": degen_area_frac,
    }, _identify(violations, part.name)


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


def _components(faces):
    """Edge-connected face islands and vertices with disconnected incident fans."""
    incident = defaultdict(set)
    edges = defaultdict(list)
    for i, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            incident[u].add(i)
            edges[min(u, v), max(u, v)].append(i)
    neighbors = [set() for _ in faces]
    for ids in edges.values():
        for i in ids[1:]:
            neighbors[ids[0]].add(i)
            neighbors[i].add(ids[0])

    def groups(remaining):
        while remaining:
            stack = [remaining.pop()]
            group = []
            while stack:
                i = stack.pop()
                group.append(i)
                found = neighbors[i] & remaining
                remaining.difference_update(found)
                stack.extend(found)
            yield group

    fans = sum(len(list(groups(ids))) > 1 for ids in incident.values())
    return list(groups(set(range(len(faces))))), fans


def check_topology_edges(
    part: MeshPart,
    weld_tol_m: float = 1e-6,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_boundary, raw_non_manifold = _edge_incidence(part.faces)
    remap = _weld_vertices(part.vertices, weld_tol_m)
    welded_faces = remap[part.faces] if len(part.faces) > 0 else part.faces
    welded_boundary, welded_non_manifold = _edge_incidence(welded_faces)

    violations: list[dict[str, Any]] = []
    canonical = np.sort(welded_faces, axis=1)
    collapsed = int(np.any(np.diff(canonical, axis=1) == 0, axis=1).sum())
    duplicates = len(canonical) - len(np.unique(canonical, axis=0))
    islands, fans = _components(welded_faces)
    for code, count in (("collapsed_face", collapsed), ("duplicate_face", duplicates), ("disconnected_fan", fans)):
        if count:
            violations.append(_violation(code, part.region, None, None, count, 0, f"{count} {code}"))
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
        "components": len(islands),
        "collapsed_faces": collapsed,
        "duplicate_faces": duplicates,
        "disconnected_fans": fans,
        "raw_boundary": raw_boundary,
        "raw_non_manifold": raw_non_manifold,
        "welded_boundary": welded_boundary,
        "welded_non_manifold": welded_non_manifold,
    }
    return metrics, _identify(violations, part.name)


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
    volumes = []
    if part.closed:
        islands, _ = _components(welded_faces)
        shells = []
        for ids in islands:
            if _edge_incidence(welded_faces[ids]) != (0, 0):
                violations.append(
                    _violation("open_shell", part.region, None, None, 1, 0, "Declared solid is open or non-manifold")
                )
                continue
            tri = part.vertices[part.faces[ids]]
            centered = tri - tri[0, 0]
            volume = _signed_volume(centered.reshape(-1, 3), np.arange(3 * len(ids)).reshape(-1, 3))
            shells.append((_FaceTree(tri), volume))
        # Nesting requires full bounds inclusion. Query shell boxes first to
        # avoid scanning every other solid in a disconnected assembly.
        boxes = _FaceTree(np.array([tree.root[:2] for tree, _ in shells]).reshape(-1, 2, 3))
        for i, (tree, volume) in enumerate(shells):
            lo, hi = tree.root[:2]
            depth = sum(
                shells[j][0].contains(tree.tri[0, 0])
                for j in boxes.query(lo, lo)
                if j != i and np.all(boxes.hi[j] >= hi)
            )
            volumes.append({"volume_m3": volume, "nesting": depth})
            if volume * (-1) ** depth <= 0:
                code = "inverted_shell" if volume else "collapsed_shell"
                violations.append(
                    _violation(
                        code, part.region, None, None, volume, 0.0, f"Invalid shell volume at nesting depth {depth}"
                    )
                )
        signed_vol = sum(volume for _, volume in shells)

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
        "shells": volumes,
        "signed_volume_m3": round(signed_vol, 9) if signed_vol is not None else None,
        "max_normal_angle_deg": round(max_angle_deg, 4),
        "bad_normal_faces": bad_normal_faces,
    }
    return metrics, _identify(violations, part.name)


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
                    zero_disp,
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
                        max_disp,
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
                    max_disp,
                    leak_tol,
                    f"morph '{morph_name}' not allowed in region '{part.region}' (max disp {max_disp:.5f} m)",
                )
            )

        summary[morph_name] = {
            "finite": True,
            "max_disp_m": max_disp,
            "moved_verts": moved,
        }
    return summary, _identify(violations, part.name)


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

    closest = np.empty_like(a, dtype=float)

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
        v = np.where(denom != 0, d1[r3] / denom, 0.0)
        closest[r3] = a[r3] + v[:, None] * ab[r3]

    # Region 4: vertex C
    r4 = (d6 >= 0.0) & (d5 <= d6) & (~r1) & (~r2) & (~r3)
    closest[r4] = c[r4]

    # Region 5: edge AC
    vb = d5 * d2 - d1 * d6
    r5 = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~r1) & (~r2) & (~r3) & (~r4)
    if np.any(r5):
        denom = d2[r5] - d6[r5]
        w = np.where(denom != 0, d2[r5] / denom, 0.0)
        closest[r5] = a[r5] + w[:, None] * ac[r5]

    # Region 6: edge BC
    va = d3 * d6 - d5 * d4
    r6 = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & (~r1) & (~r2) & (~r3) & (~r4) & (~r5)
    if np.any(r6):
        denom = (d4[r6] - d3[r6]) + (d5[r6] - d6[r6])
        w = np.where(denom != 0, (d4[r6] - d3[r6]) / denom, 0.0)
        closest[r6] = b[r6] + w[:, None] * (c[r6] - b[r6])

    # Region 7: interior
    r7 = ~(r1 | r2 | r3 | r4 | r5 | r6)
    if np.any(r7):
        denom = va[r7] + vb[r7] + vc[r7]
        safe = np.where(denom != 0, denom, 1.0)
        v = vb[r7] / safe
        w = vc[r7] / safe
        closest[r7] = a[r7] + v[:, None] * ab[r7] + w[:, None] * ac[r7]

    diff = p - closest
    sq = np.einsum("ij,ij->i", diff, diff)
    return closest, sq


class _FaceTree:
    """Median-split AABB tree, local to one evaluated pose (also works in UV space)."""

    def __init__(self, triangles):
        self.tri = np.asarray(triangles, dtype=float)
        self.lo = self.tri.min(axis=1)
        self.hi = self.tri.max(axis=1)
        centers = (self.lo + self.hi) * 0.5

        def build(ids):
            lo, hi = self.lo[ids].min(axis=0), self.hi[ids].max(axis=0)
            if len(ids) <= 16:
                return lo, hi, ids, ()
            axis = np.argmax(hi - lo)
            mid = len(ids) // 2
            ids = ids[np.argpartition(centers[ids, axis], mid)]
            return lo, hi, None, (build(ids[:mid]), build(ids[mid:]))

        self.root = build(np.arange(len(self.tri))) if len(self.tri) else None

    def query(self, low, high):
        stack = [self.root] if self.root else []
        while stack:
            lo, hi, ids, children = stack.pop()
            if np.any(hi < low) or np.any(lo > high):
                continue
            if children:
                stack.extend(children)
            else:
                yield from ids[np.all((self.hi[ids] >= low) & (self.lo[ids] <= high), axis=1)]

    def nearest(self, point):
        def bound(node):
            delta = np.maximum(0, np.maximum(node[0] - point, point - node[1]))
            return delta @ delta

        best = (math.inf, -1)
        stack = [self.root] if self.root else []
        while stack:
            node = stack.pop()
            if bound(node) > best[0]:
                continue
            if node[3]:
                stack.extend(sorted(node[3], key=bound, reverse=True))
            else:
                ids = node[2]
                _, sq = _point_to_triangle_closest_sq(point, *self.tri[ids].transpose(1, 0, 2))
                best = min(best, min(zip(sq, ids)))
        return best

    def contains(self, point):
        # +X ray. Half-open projected edges count shared-edge hits exactly once.
        ids = list(self.query(point, [np.inf, *point[1:]]))
        if not ids:
            return False
        t = self.tri[ids] - point
        a, b, c = t.transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        hit = np.sum(n * a, axis=1) * n[:, 0] > 0
        for u, v in ((a, b), (b, c), (c, a)):
            side = (u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]) * n[:, 0]
            dy, dz = ((v - u)[:, 1:] * n[:, 0, None]).T
            hit &= (side > 0) | ((side == 0) & ((dy > 0) | ((dy == 0) & (dz > 0))))
        return bool(np.count_nonzero(hit) % 2)


def _depth_mm(points, tree, mode="outside"):
    depth = 0.0
    for point in points:
        if tree.contains(point) == (mode == "outside"):
            depth = max(depth, math.sqrt(tree.nearest(point)[0]))
    return depth * 1000


def _max_penetration_mm(verts_a, verts_b, faces_b):
    return _depth_mm(verts_a, _FaceTree(verts_b[faces_b]))


def _overlap(a, b):
    """Separating axes for UV area overlap or proper 3D triangle crossing."""
    ea, eb = np.roll(a, -1, axis=0) - a, np.roll(b, -1, axis=0) - b
    if a.shape[1] == 2:
        # Translate each axis to its own edge origin. A shared diagonal
        # then has exactly zero side even for non-integer UV coordinates.
        for tri, edges, other in ((a, ea, b), (b, eb, a)):
            delta = other[None, :, :] - tri[:, None, :]
            sides = edges[:, 0, None] * delta[:, :, 1] - edges[:, 1, None] * delta[:, :, 0]
            orient = edges[0, 0] * edges[1, 1] - edges[0, 1] * edges[1, 0]
            if not np.all(np.any(sides * np.sign(orient) > 0, axis=1)):
                return False
        return True
    na, nb = np.cross(ea[0], ea[1]), np.cross(eb[0], eb[1])
    da, db = (b - a[0]) @ na, (a - b[0]) @ nb
    eps = 32 * np.finfo(float).eps * max(np.max(abs(ea)), np.max(abs(eb)))
    da[np.abs(da) <= eps * np.linalg.norm(na)] = 0
    db[np.abs(db) <= eps * np.linalg.norm(nb)] = 0
    if np.all(da == 0) and np.all(db == 0):
        k = np.argmax(abs(na))
        return _overlap(np.delete(a, k, axis=1), np.delete(b, k, axis=1))
    if not (da.min() < 0 < da.max() and db.min() < 0 < db.max()):
        return False
    axes = np.cross(ea[:, None], eb).reshape(-1, 3)
    axes = axes[np.any(axes, axis=1)]
    pa, pb = a @ axes.T, b @ axes.T
    return bool(np.all((pa.max(0) > pb.min(0)) & (pb.max(0) > pa.min(0))))


def _crossings(triangles, tree, faces=None, exceptions=()):
    count = 0
    for i, t in enumerate(triangles):
        for j in tree.query(t.min(0), t.max(0)):
            if faces is not None and (i >= j or not set(faces[i]).isdisjoint(faces[j])):
                continue
            if (i, j) not in exceptions and _overlap(t, tree.tri[j]):
                count += 1
    return count


def _eval_part_vertices(part: MeshPart, morph_name: str | None, value: float) -> np.ndarray:
    if morph_name is None or morph_name not in part.morphs:
        return part.vertices
    return part.vertices + float(value) * part.morphs[morph_name]


def _joined_faces(parts):
    offset = 0
    faces = []
    for part in parts:
        faces.append(part.faces + offset)
        offset += len(part.vertices)
    return np.concatenate(faces)


def _support_gap_mm(triangles, tree):
    """Minimum unsigned surface distance including interior edge pairs."""
    other = _FaceTree(triangles)
    best = min(
        target.nearest(p)[0] for source, target in ((tree, other), (other, tree)) for p in source.tri.reshape(-1, 3)
    )
    for a in triangles:
        r = math.sqrt(best)
        for j in tree.query(a.min(0) - r, a.max(0) + r):
            b = tree.tri[j]
            if _overlap(a, b):
                return 0.0
            for p, u in zip(a, np.roll(a, -1, axis=0) - a):
                for q, v in zip(b, np.roll(b, -1, axis=0) - b):
                    n = np.cross(u, v)
                    den = n @ n
                    if den:
                        s = np.cross(q - p, v) @ n / den
                        t = np.cross(q - p, u) @ n / den
                        if 0 < s < 1 and 0 < t < 1:
                            best = min(best, ((q - p) @ n) ** 2 / den)
    return math.sqrt(best) * 1000


def _solid_ready(part, weld_tol_m):
    if not part.closed or not len(part.faces):
        return False
    topo, _ = check_topology_edges(part, weld_tol_m)
    _, issues = check_normals_and_winding(replace(part, normals=None), weld_tol_m)
    if issues or any(
        topo[k]
        for k in ("welded_boundary", "welded_non_manifold", "duplicate_faces", "collapsed_faces", "disconnected_fans")
    ):
        return False
    triangles = part.vertices[part.faces]
    return not _crossings(triangles, _FaceTree(triangles), _weld_vertices(part.vertices, weld_tol_m)[part.faces])


def check_contact_pairs(
    parts_by_region: dict[str, list[MeshPart]],
    contact_pairs: list[dict[str, Any]],
    default_morph_values: list[float] | None = None,
    weld_tol_m: float = 1e-6,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    results: dict[str, Any] = {}
    default_vals = [float(x) for x in (default_morph_values or [0.0, 0.25, 0.5, 0.75, 1.0])]

    for pair in contact_pairs:
        start = len(violations)
        name = pair["name"]
        ra = pair["region_a"]
        rb = pair["region_b"]
        depth_limit_mm = float(pair.get("depth_limit_mm", 0.2))
        morph_name = pair.get("morph_name")
        vals = sorted({float(v) for v in pair.get("morph_values", default_vals)})

        parts_a = parts_by_region.get(ra, [])
        parts_b = parts_by_region.get(rb, [])
        objects = repr((sorted(p.name for p in parts_a), sorted(p.name for p in parts_b)))
        mode = pair.get("mode", "outside")
        failure = None
        if any(not math.isfinite(x) or x < 0 for x in (depth_limit_mm, pair.get("gap_limit_mm", 0))):
            failure = "invalid_limit"
        elif not parts_a or not parts_b:
            failure = "missing_region"
        elif mode not in ("outside", "inside", "intersection", "support", "support_gap"):
            failure = "invalid_mode"
        elif (
            not vals
            or not all(map(math.isfinite, vals))
            or (morph_name and not any(morph_name in p.morphs for p in parts_a + parts_b))
        ):
            failure = "missing_sample"
        elif not all(len(p.faces) for p in parts_b) or not any(len(p.vertices) for p in parts_a):
            failure = "empty_surface"
        elif any(
            not np.isfinite(p.vertices).all()
            or any(not np.isfinite(delta).all() for delta in p.morphs.values())
            or np.any(_triangle_areas(p.vertices, p.faces) == 0)
            for p in parts_a + parts_b
        ):
            failure = "invalid_geometry"
        elif mode in ("inside", "outside") and not all(_solid_ready(p, weld_tol_m) for p in parts_b):
            failure = "requires_oriented_closed_target"
        elif (mode in ("intersection", "support", "support_gap") or "gap_limit_mm" in pair) and not any(
            len(p.faces) for p in parts_a
        ):
            failure = "empty_surface"
        if failure:
            results[name] = {"status": failure, "max_depth_mm": None}
            violations.append(
                _violation(
                    "contact_prerequisite", name, morph_name, None, failure, "ready", failure, extra={"object": objects}
                )
            )
            continue
        fa, fb = _joined_faces(parts_a), _joined_faces(parts_b)
        exceptions = set(map(tuple, pair.get("attachment_exceptions", [])))
        static_tree = None
        if not any(p.morphs for p in parts_b):
            static_tree = _FaceTree(np.concatenate([p.vertices for p in parts_b])[fb])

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
                tree = static_tree
                if tree is None:
                    posed = [replace(p, vertices=_eval_part_vertices(p, mname, val)) for p in parts_b]
                    if mode in ("inside", "outside") and not all(_solid_ready(p, weld_tol_m) for p in posed):
                        violations.append(
                            _violation(
                                "contact_prerequisite",
                                name,
                                mname,
                                val,
                                "invalid_pose",
                                "solid",
                                "Invalid posed target",
                            )
                        )
                        samples_out.append({"morph": mname, "value": val, "status": "invalid_pose"})
                        continue
                    tree = _FaceTree(np.concatenate([p.vertices for p in posed])[fb])
                depth_mm = _depth_mm(va, tree, mode) if mode in ("outside", "inside") else 0.0
                sample = {"morph": mname, "value": val, "depth_mm": depth_mm}
                if mode in ("support", "support_gap") or "gap_limit_mm" in pair:
                    gap = _support_gap_mm(va[fa], tree)
                    limit = pair.get("gap_limit_mm", depth_limit_mm)
                    sample["gap_mm"] = gap
                    if gap > limit:
                        violations.append(
                            _violation("support_gap", name, mname, val, gap, limit, "Support too far away")
                        )
                if mode == "intersection" or pair.get("check_intersection", mode in ("inside", "outside")):
                    crossings = _crossings(va[fa], tree, exceptions=exceptions)
                    sample["intersections"] = crossings
                    if crossings:
                        violations.append(
                            _violation("contact_intersection", name, mname, val, crossings, 0, "Surfaces intersect")
                        )
                if depth_mm > pair_max_depth:
                    pair_max_depth = depth_mm
                samples_out.append(sample)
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
                                if _depth_mm(va_m, static_tree or _FaceTree(vb_m[fb]), mode) > depth_limit_mm:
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
                            depth_mm,
                            depth_limit_mm,
                            f"{name} penetrates {depth_mm:.3f} mm > {depth_limit_mm:.3f} mm at {mname}={val:.2f}",
                            extra={"first_fail": round(first_fail_m, 4)},
                        )
                    )
                else:
                    prev_pass = val

        _identify(violations[start:], objects)
        results[name] = {
            "mode": mode,
            "max_depth_mm": round(pair_max_depth, 4),
            "limit_mm": depth_limit_mm,
            "first_fail": round(first_fail_val, 4) if first_fail_val is not None else None,
            "samples": samples_out,
        }

    return results, violations


def _material_checks(part, spec):
    """Check extracted evidence without opening image paths from the asset."""
    issues = []
    channels = {}
    for name, binding in part.materials.items():

        def invalid(field, name=name):
            issues.append(
                _violation(
                    "material_binding",
                    part.region,
                    None,
                    None,
                    field,
                    "valid",
                    f"Invalid {field} for {name}",
                    extra={"sample": repr((name, field))},
                )
            )

        alpha = binding.get("alpha_mode", "OPAQUE")
        if alpha not in ("OPAQUE", "BLEND", "MASK") or (
            alpha == "MASK" and not 0 <= binding.get("alpha_cutoff", 0.5) <= 1
        ):
            invalid("alpha")
        for slot, texture in binding.get("maps", {}).items():
            channel = texture.get("channel")
            if channel is not None:
                channels.setdefault(channel, set()).update(binding.get("faces", range(len(part.faces))))
            expected = "color" if slot in ("baseColor", "emissive") else "data"
            if not texture.get("image") or texture.get("decoded") is not True or texture.get("role") != expected:
                invalid(slot)
            if slot == "normal" and not binding.get("tangents_valid"):
                invalid("tangents")
    results = {}
    for channel, indices in channels.items():
        ids = np.asarray(sorted(indices), dtype=int)
        if np.any(ids < 0) or np.any(ids >= len(part.faces)):
            raise ValueError("invalid material face indices")
        uv = part.uv_channels.get(channel)
        if uv is not None and uv.ndim == 3 and len(uv) == len(part.faces):
            uv = uv[ids]
        subset = replace(part, faces=part.faces[ids], materials={}, uv_channels={channel: uv})
        results[channel], rows = check_uvs(subset, dict(spec, channel=channel, require_uv=True))
        for row in rows:
            row["sample"] = channel
        issues.extend(rows)
    return results, issues


def check_uvs(
    part: MeshPart,
    uv_spec: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    require_uv = bool(uv_spec.get("require_uv", True))
    allow_out_of_unit = bool(uv_spec.get("allow_out_of_unit", True))
    allow_flipped = bool(uv_spec.get("allow_flipped_islands", True))
    zero_area_tol = float(uv_spec.get("zero_area_tol", 1e-10))

    if part.materials:
        channels, issues = _material_checks(part, uv_spec)
        if channels:
            return {"present": all(m["present"] for m in channels.values()), "channels": channels}, _identify(
                issues, part.name
            )
        violations.extend(issues)
    selected = part.uv_channels.get(uv_spec["channel"]) if "channel" in uv_spec else part.uvs
    if selected is None:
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
        return {"present": False, "zero_area_tris": 0, "flipped_tris": 0, "out_of_unit": 0}, _identify(
            violations, part.name
        )

    uv = np.asarray(selected, dtype=np.float64)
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
        return {"present": True, "finite": False}, _identify(violations, part.name)

    # The Blender reader already provides glTF UVs. Convert raw Blender input only on request.
    convention = uv_spec.get("convention", "gltf")
    if convention == "blender" and uv.shape[-1:] == (2,):
        uv = uv.copy()
        uv[..., 1] = 1 - uv[..., 1]
    elif convention not in ("gltf", "blender"):
        raise ValueError("unknown UV convention")
    if uv.shape == (len(part.vertices), 2):
        tri_uv = uv[part.faces] if len(part.faces) > 0 else np.zeros((0, 3, 2), dtype=np.float64)
    elif uv.shape == (len(part.faces), 3, 2):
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
        return {"present": True, "finite": True}, _identify(violations, part.name)

    e1 = tri_uv[:, 1, :] - tri_uv[:, 0, :]
    e2 = tri_uv[:, 2, :] - tri_uv[:, 0, :]
    signed_area = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    zero_count = int(np.sum(np.abs(signed_area) <= zero_area_tol))
    flipped_count = int(np.sum(signed_area < -zero_area_tol))
    out_of_unit = int(np.sum((uv < -1e-6) | (uv > 1.0 + 1e-6)))

    overlaps = None
    if not uv_spec.get("allow_overlap", True):
        tree = _FaceTree(tri_uv[np.abs(signed_area) > zero_area_tol])
        overlaps = sum(
            _overlap(t, tree.tri[j])
            for i, t in enumerate(tree.tri)
            for j in tree.query(tree.lo[i], tree.hi[i])
            if j > i
        )
        if overlaps:
            violations.append(_violation("uv_overlap", part.region, None, None, overlaps, 0, "UV triangles overlap"))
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
        "overlap_pairs": overlaps,
        "flipped_tris": flipped_count,
        "out_of_unit": out_of_unit,
    }, _identify(violations, part.name)


def _camera_basis(camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos = np.asarray(camera["position"], dtype=np.float64)
    target = np.asarray(camera["target"], dtype=np.float64)
    up_hint = np.asarray(camera["up"], dtype=np.float64)
    w, h = camera["width"], camera["height"]
    near = float(camera.get("near_m", camera.get("near", 1e-6)))
    scale = camera.get("ortho_scale")
    if not all(isinstance(d, int) and 1 < d <= 16384 for d in (w, h)) or w * h > 16777216:
        raise ValueError("invalid or oversized camera dimensions")
    if not 0 < near < math.inf or not (
        0 < float(scale) < math.inf if scale is not None else 0 < float(camera.get("fov_deg", 35)) < 180
    ):
        raise ValueError("invalid camera projection")
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (pos, target, up_hint)):
        raise ValueError("invalid camera vector")
    fwd = target - pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, up_hint)
    if np.linalg.norm(right) < 1e-12:
        raise ValueError("degenerate camera basis")
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, fwd)
    return pos, right, up, fwd


def project_points(points: np.ndarray, camera: dict[str, Any]) -> np.ndarray:
    """Project (N, 3) world points to (N, 2) pixel coordinates (origin top-left)."""
    pos, right, up, fwd = _camera_basis(camera)
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("invalid points")
    local = (points - pos) @ np.stack((right, up, fwd)).T
    if np.any(local[:, 2] < camera.get("near_m", camera.get("near", 1e-6))):
        raise ValueError("point behind near plane")
    return _project_local(local, camera)


def _project_local(local, camera):
    xc, yc, zc = local.T
    w, h = camera["width"], camera["height"]
    if "ortho_scale" in camera and camera["ortho_scale"] is not None:
        scale = float(camera["ortho_scale"])
        aspect = w / h
        xn = xc / (0.5 * scale * aspect)
        yn = yc / (0.5 * scale)
    else:
        fov_rad = math.radians(float(camera.get("fov_deg", 35.0)))
        f = 1.0 / math.tan(0.5 * fov_rad)
        aspect = w / h
        xn = (xc * f / aspect) / zc
        yn = (yc * f) / zc

    px = (xn * 0.5 + 0.5) * (w - 1.0)
    py = (0.5 - yn * 0.5) * (h - 1.0)
    return np.stack([px, py], axis=1)


def _clip_near(t, near):
    polygon = []
    prev = t[-1]
    for cur in t:
        if (prev[2] >= near) != (cur[2] >= near):
            cut = prev + (cur - prev) * ((near - prev[2]) / (cur[2] - prev[2]))
            cut[2] = near
            polygon.append(cut)
        if cur[2] >= near:
            polygon.append(cur)
        prev = cur
    return np.asarray(polygon)


def _raster_triangle(mask, t):
    h, w = mask.shape
    (x0, y0), (x1, y1), (x2, y2) = t
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-12:
        return
    xmin, ymin = (max(0, math.floor(v)) for v in t.min(0))
    xmax, ymax = (min(size, math.ceil(v) + 1) for size, v in zip((w, h), t.max(0)))
    for y in range(ymin, ymax, 128):
        ys = np.arange(y, min(y + 128, ymax))[:, None]
        for x in range(xmin, xmax, 128):
            xs = np.arange(x, min(x + 128, xmax))[None, :]
            a = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
            b = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
            mask[y : y + len(ys), x : x + xs.size] |= (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)


def render_silhouette_mask(parts: list[MeshPart], camera: dict[str, Any]) -> np.ndarray:
    pos, right, up, fwd = _camera_basis(camera)
    near = camera.get("near_m", camera.get("near", 1e-6))
    mask = np.zeros((camera["height"], camera["width"]), dtype=bool)
    for part in parts:
        local = (part.vertices - pos) @ np.stack((right, up, fwd)).T
        visible = local[:, 2] >= near
        projected = np.empty((len(local), 2))
        projected[visible] = _project_local(local[visible], camera)
        for face in part.faces:
            if visible[face].all():
                _raster_triangle(mask, projected[face])
            elif visible[face].any():
                polygon = _project_local(_clip_near(local[face], near), camera)
                for i in range(2, len(polygon)):
                    _raster_triangle(mask, polygon[[0, i - 1, i]])
    return mask


def _extract_contour(mask: np.ndarray) -> np.ndarray:
    """Return (K, 2) array of (y, x) contour pixel coordinates (4-connected boundary)."""
    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.float64)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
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
        best = np.full(len(s), np.inf)
        for j in range(0, len(dst), chunk):
            diff = s[:, None, :] - dst[None, j : j + chunk, :]
            best = np.minimum(best, np.einsum("ijk,ijk->ij", diff, diff).min(axis=1))
        out[i : i + chunk] = np.sqrt(best)
    return out


def compare_silhouettes(mask_ref: np.ndarray, mask_cand: np.ndarray) -> dict[str, float]:
    """Compute IoU and symmetric contour distance (mean_px, p95_px)."""
    if mask_ref.ndim != 2 or mask_ref.shape != mask_cand.shape or not 0 < mask_ref.size <= 16777216:
        raise ValueError("invalid mask dimensions")
    if not np.isfinite(mask_ref).all() or not np.isfinite(mask_cand).all():
        raise ValueError("nonfinite mask")
    mask_ref, mask_cand = mask_ref.astype(bool, copy=False), mask_cand.astype(bool, copy=False)
    inter = int(np.sum(mask_ref & mask_cand))
    union = int(np.sum(mask_ref | mask_cand))
    iou = float(inter / union) if union > 0 else 0.0

    c_ref = _extract_contour(mask_ref)
    c_cand = _extract_contour(mask_cand)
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
            raise ValueError(f"missing landmark {group}")
        pts_3d = np.asarray(landmarks_3d[group], dtype=np.float64)
        ref_2d = np.asarray(ref_landmarks_2d[group], dtype=np.float64)
        if not len(pts_3d) or ref_2d.shape != (len(pts_3d), 2) or not np.isfinite(ref_2d).all():
            raise ValueError("invalid landmark group")
        if np.any(ref_2d < 0) or np.any(ref_2d >= [camera["width"], camera["height"]]):
            raise ValueError("reference landmark outside camera")
        proj_2d = project_points(pts_3d, camera)
        if np.any(proj_2d < 0) or np.any(proj_2d >= [camera["width"], camera["height"]]):
            raise ValueError("landmark outside camera")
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
    *,
    include_held_out: bool = False,
) -> dict[str, Any]:
    """Evaluate one pose. Only validation reports may request held-out metrics.

    Mesh coordinates and extracted anchors use frame. Job cameras, bounds and
    supplied landmarks use the declared source axes. Masks use top-left pixels.
    """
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
                anchors=p.anchors,
                uv_channels=p.uv_channels,
                materials=p.materials,
                uvs=p.uvs,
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
        for key, expected in rm.get("anchors", {}).items():
            actual = p.anchors.get(key)
            limit = rm.get("anchor_tol_m", weld_tol_m)
            distance = (
                None
                if actual is None
                else float(np.linalg.norm(np.asarray(actual) - _frame_rotation(frame_spec, frame) @ expected))
            )
            if distance is None or distance > limit:
                v_topo.append(
                    _violation(
                        "anchor_mismatch",
                        p.region,
                        None,
                        None,
                        distance,
                        limit,
                        f"Missing or misplaced {key}",
                        extra={"sample": key},
                    )
                )
        if rm.get("check_self_intersection", True):
            tri = p.vertices[p.faces]
            count = _crossings(
                tri,
                _FaceTree(tri),
                _weld_vertices(p.vertices, weld_tol_m)[p.faces],
                set(map(tuple, rm.get("attachment_exceptions", []))),
            )
            topo_m["self_intersections"] = count
            if count:
                v_topo.append(
                    _violation("self_intersection", p.region, None, None, count, 0, "Nonadjacent faces intersect")
                )
        if topo_m["components"] > rm.get("max_components", math.inf):
            v_topo.append(
                _violation(
                    "detached_component",
                    p.region,
                    None,
                    None,
                    topo_m["components"],
                    rm["max_components"],
                    "Too many disconnected components",
                )
            )
        morph_m, v_morph = check_morph_integrity(p, morph_spec)
        uv_m, v_uv = check_uvs(p, uv_spec)

        for mname, delta in sorted(p.morphs.items()):
            if np.all(np.isfinite(delta)):
                for value in sorted({1.0, *morph_spec.get("sample_values", [])} - {0.0}):
                    vm = _eval_part_vertices(p, mname, value)
                    _, rows = check_degenerate_tris(p, vm, diag_m, degen_area_frac, morph=mname, value=value)
                    violations.extend(rows)

        violations.extend(v_degen)
        violations.extend(_identify(v_topo, p.name))
        violations.extend(v_norm)
        violations.extend(v_morph)
        violations.extend(v_uv)
        per_part[f"{p.region}/{p.name}"] = {
            "anchors": {k: np.asarray(v).tolist() for k, v in p.anchors.items()},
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
        weld_tol_m=weld_tol_m,
        default_morph_values=morph_spec.get("sample_values", [0.0, 0.25, 0.5, 0.75, 1.0]),
    )
    metrics["contacts"] = contact_m
    violations.extend(v_contact)
    checks_run["contact_pairs"] = "invalid" if any(v["code"] == "contact_prerequisite" for v in v_contact) else "ok"

    # 4. Fixed-camera silhouettes & landmark reprojection
    cam_by_id = {c["id"]: c for c in job.get("cameras", []) if isinstance(c, dict) and "id" in c}
    refs = job.get("references", [])
    sil_metrics: dict[str, Any] = {}
    lm_metrics: dict[str, Any] = {}

    rotation = _frame_rotation(frame_spec, frame)
    # Caller-provided anchors and cameras use the job frame. Extracted anchors
    # already share the evaluated mesh coordinates.
    anchors = {k: np.asarray(v) @ rotation.T for k, v in (landmarks_3d or {}).items()}
    for part in enriched_parts:
        for key, point in part.anchors.items():
            anchors[f"{part.name}/{key}"] = np.atleast_2d(point)

    visual_status = "ok"
    # Group by camera so only one full candidate mask is live at a time.
    cached_id, cand_mask = None, None
    for ref in sorted(refs, key=lambda r: (r.get("camera_id", ""), r.get("id", ""))):
        cam_id = ref.get("camera_id")
        ref_id = ref.get("id", cam_id or "ref")
        basis = ref.get("basis", "estimated")
        try:
            if cam_id not in cam_by_id:
                raise ValueError("unknown camera")
            cam = dict(cam_by_id[cam_id])
            if cam.get("held_out") and not include_held_out:
                continue
            for key in ("position", "target", "up"):
                if key not in cam:
                    raise ValueError(f"missing camera {key}")
                cam[key] = rotation @ np.asarray(cam[key])
            _camera_basis(cam)
            uncertainty = float(ref.get("uncertainty_px", 1.0))
            if not 0 < uncertainty < math.inf:
                raise ValueError("invalid uncertainty")
            losses = {}
            if ref_silhouettes is not None and ref_id in ref_silhouettes:
                if cached_id != cam_id:
                    cand_mask = render_silhouette_mask(enriched_parts, cam)
                    cached_id = cam_id
                target = ref_silhouettes[ref_id]
                sil = compare_silhouettes(target, cand_mask)
                if not target.any() or not cand_mask.any():
                    raise ValueError("empty silhouette")
                sil_metrics[ref_id] = dict(sil, basis=basis)
                for key in ("mean_px", "p95_px"):
                    losses[f"outline_{ref_id}_{key}"] = sil[key]
                if sil["iou"] < ref.get("min_iou", 0):
                    violations.append(
                        _violation(
                            "silhouette_iou", ref_id, None, None, sil["iou"], ref["min_iou"], "Insufficient IoU", basis
                        )
                    )
            elif "silhouette_path" in ref:
                raise ValueError("missing silhouette")
            if ref.get("landmarks"):
                lm = check_landmarks(anchors, cam, ref["landmarks"], basis=basis)
                lm_metrics[ref_id] = lm
                for grp, info in lm.items():
                    losses[f"lm_{ref_id}_{grp}_px"] = info["mean_px"]
                    if info["max_px"] > ref.get("max_landmark_px", math.inf):
                        violations.append(
                            _violation(
                                "landmark_drift",
                                ref_id,
                                None,
                                None,
                                info["max_px"],
                                ref["max_landmark_px"],
                                "Landmark exceeds limit",
                                basis,
                                {"object": grp},
                            )
                        )
            if not losses:
                raise ValueError("no visual observations")
            if not cam.get("held_out"):
                for key, loss in losses.items():
                    terms[key] = {
                        "value": loss / uncertainty,
                        "basis": basis,
                        "unit": "sigma" if "uncertainty_px" in ref else "px",
                    }
        except ValueError as exc:
            visual_status = "invalid"
            violations.append(
                _violation("visual_prerequisite", ref_id, None, None, str(exc), "visible", str(exc), basis)
            )

    metrics["silhouettes"] = sil_metrics
    metrics["landmarks"] = lm_metrics
    checks_run["silhouettes_landmarks"] = visual_status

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
