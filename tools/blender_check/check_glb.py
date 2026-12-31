#!/usr/bin/env python3
"""Thin Blender CLI shell for blender_check (P0b).

Recommended invocation (CPU-only, isolated, deterministic):
  blender --background --factory-startup --disable-autoexec --offline-mode \
    --python-exit-code 1 \
    --python tools/blender_check/check_glb.py -- \
    --glb asset.glb --job job.json --out report.json

Exit codes:
  0  pass  (preflight ok, complete, 0 violations)
  1  fail  (preflight rejected, or >= 1 violation)
  2  error (bad args, missing files, import failure, incomplete evaluation)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import checks  # noqa: E402
import job_validation  # noqa: E402
import preflight  # noqa: E402


def protect_stdout() -> int:
    """Duplicate fd 1 for structured protocol output and redirect fd 1 -> stderr.

    Prevents Blender's glTF importer INFO logs from corrupting JSON protocol output
    (optional helper for P1 warm worker reuse). Returns the duplicated protocol fd.
    """
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    return proto_fd


def _split_blender_argv(argv: list[str]) -> list[str]:
    if "--" in argv:
        return argv[argv.index("--") + 1 :]
    return argv[1:]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    )
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _publish_report(path, report, status):
    try:
        _write_json_atomic(path, report)
    except (OSError, ValueError, TypeError) as exc:
        print(f"cannot write report {path}: {exc}", file=sys.stderr)
        try:
            path.unlink(missing_ok=True)
        except OSError as cleanup:
            print(f"cannot remove stale report {path}: {cleanup}", file=sys.stderr)
        return 2
    return status


@dataclass(kw_only=True)
class ImportedPart(checks.MeshPart):
    pivot: np.ndarray
    basis_vertices: np.ndarray | None = None
    corner_normals: np.ndarray | None = None


def _read(rows, field, width=3, *, indices=False):
    """Blender RNA exposes single precision floats and signed 32-bit indices."""
    if hasattr(rows, "foreach_get"):
        values = np.empty(len(rows) * width, dtype=np.int32 if indices else np.float32)
        rows.foreach_get(field, values)
        values = values.reshape(-1, width)
    else:
        values = np.asarray([getattr(row, field)[:] for row in rows]).reshape(-1, width)
    if indices:
        if values.size and values.dtype.kind not in "iu":
            raise ValueError(f"noninteger {field}")
        return values.astype(np.int64)
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite {field}")
    return values.astype(np.float64, copy=False)


def _normals(rows, field, inverse):
    # Row vectors multiply the transpose of the normal matrix.
    normals = _read(rows, field) @ inverse
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, lengths, out=normals, where=lengths > 0)


def _extract_mesh(obj, mesh, region, basis, morphs):
    mesh.calc_loop_triangles()
    world = np.asarray(obj.matrix_world, dtype=np.float64)
    linear, pivot = world[:3, :3], world[:3, 3].copy()
    if not np.isfinite(world).all():
        raise ValueError(f"{obj.name}: nonfinite transform")
    sign = np.linalg.slogdet(linear)[0]
    if not sign:
        raise ValueError(f"{obj.name}: singular transform")
    inverse = np.linalg.inv(linear)
    vertices = _read(mesh.vertices, "co") @ linear.T + pivot
    faces = _read(mesh.loop_triangles, "vertices", indices=True)
    if not len(faces) or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f"{obj.name}: missing or invalid indexed triangles")
    if not np.isfinite(vertices).all() or not np.any(checks._triangle_areas(vertices, faces) > 0):
        raise ValueError(f"{obj.name}: no usable finite geometry")
    normals = _normals(mesh.vertices, "normal", inverse)
    uvs = corners = None
    layer = mesh.uv_layers.active
    split = getattr(mesh, "corner_normals", ())
    if sign < 0:
        faces = faces[:, [0, 2, 1]]
    if layer is not None or len(split):
        loops = _read(mesh.loop_triangles, "loops", indices=True)
        if loops.min() < 0:
            raise ValueError(f"{obj.name}: negative loop index")
        if sign < 0:
            loops = loops[:, [0, 2, 1]]
        if layer is not None:
            # Import already converted glTF V to Blender's bottom-left convention.
            uvs = _read(layer.data, "uv", 2)[loops]
        if len(split):
            corners = _normals(split, "vector", inverse)[loops]

    if basis is not None:
        if basis.shape != vertices.shape:
            raise ValueError(f"{obj.name}: evaluated topology changed")
        basis = basis @ linear.T + pivot
        basis.setflags(write=False)
    for name in morphs:
        morphs[name] = morphs[name] @ linear.T
    return ImportedPart(
        name=obj.name,
        region=region,
        vertices=vertices,
        faces=faces,
        normals=normals,
        uvs=uvs,
        pivot=pivot,
        corner_normals=corners,
        basis_vertices=basis,
        morphs=morphs,
    )


def _extract_object(obj, region, context):
    # Static relative keys are linear. Raw deltas cannot represent a skinned pose.
    if getattr(obj, "modifiers", ()) or getattr(obj, "animation_data", None):
        raise ValueError(f"{obj.name}: unsupported modified or animated pose")
    keys = obj.data.shape_keys
    if not keys or not keys.key_blocks:
        return _extract_mesh(obj, obj.data, region, None, {})
    if not keys.use_relative or keys.animation_data:
        raise ValueError(f"{obj.name}: unsupported animated or absolute keys")
    root = keys.key_blocks[0]
    basis = _read(root.data, "co")
    saved = [(key, key.value) for key in keys.key_blocks[1:]]
    deltas = {}
    try:
        for key, _ in saved:
            if key.relative_key != root or key.vertex_group or key.mute:
                raise ValueError(f"{obj.name}: unsupported key {key.name}")
            delta = _read(key.data, "co")
            if delta.shape != basis.shape:
                raise ValueError(f"{obj.name}: invalid key size")
            delta -= basis
            deltas[key.name] = delta
            key.value = 0.0
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            return _extract_mesh(evaluated, mesh, region, basis, deltas)
        finally:
            evaluated.to_mesh_clear()
    finally:
        for key, value in saved:
            key.value = value


def _extract_parts_from_blender(job: dict[str, Any]) -> list[ImportedPart]:
    import bpy  # type: ignore[import-not-found]

    regions = {name: r["name"] for r in job.get("regions", []) for name in r["object_names"]}
    objects = sorted(bpy.context.scene.objects, key=lambda o: o.name)
    parts = [
        _extract_object(o, regions.get(o.name, o.name), bpy.context) for o in objects if o.type == "MESH"
    ]
    if not parts:
        raise ValueError("no mesh in imported scene")
    return parts


def _scene_anchors(scene):
    """Keep named empty nodes (including hinge markers) out of triangle counts."""
    anchors = {}
    for obj in scene.objects:
        if obj.type == "EMPTY":
            position = np.asarray(obj.matrix_world, dtype=np.float64)[:3, 3]
            if not np.isfinite(position).all():
                raise ValueError(f"{obj.name}: nonfinite anchor")
            anchors[obj.name] = position.tolist()
    return anchors


def _evaluate(parts, job):
    uv = {"allow_flipped_islands": True, **job.get("uv", {}), "convention": "blender"}
    report = checks.evaluate_asset(parts, {**job, "uv": uv}, frame="blender_z_up")
    metrics = report["metrics"]
    outcomes = report["checks_run"]
    spec = job.get("morphs", {})
    violations = report["violations"]

    def record(item, resolved):
        outcomes[item] = "ok" if resolved else "unresolved"

    objects = {p.name: p.region for p in parts}
    regions = set(objects.values())
    keys = {key for p in parts for key in p.morphs}
    for r in job.get("regions", []):
        record(f"region/{r['name']}", r["name"] in regions and r["object_names"])
        for name in r["object_names"]:
            record(f"object/{r['name']}/{name}", objects.get(name) == r["name"])
    for axis in ("up_regions", "front_regions"):
        anchors = job.get("frame", {}).get(axis)
        if anchors is not None:
            centers = []
            for name in anchors:
                group = [p.vertices for p in parts if p.region == name]
                if group:
                    centers.append(sum(v.sum(axis=0) for v in group) / sum(map(len, group)))
            record(axis, len(centers) == 2 and np.linalg.norm(centers[1] - centers[0]) > 1e-12)

    for control in job.get("controls", []):
        region, key = control.get("region"), control.get("morph")
        record(
            f"control/{control['name']}",
            any((region is None or region == p.region) and (key is None or key in p.morphs) for p in parts),
        )
    for key, allowed in spec.get("allowed_regions", {}).items():
        record(f"key/{key}", key in keys and set(allowed) <= regions)
    for pair in job.get("contact_pairs", []):
        name = pair["name"]
        sides = {pair["region_a"], pair["region_b"]}
        key = pair.get("morph_name")
        samples = metrics["contacts"].get(name, {}).get("samples", [])
        record(
            f"contact/{name}",
            len(sides) == 2
            and sides <= regions
            and samples
            and (key is None or any(key in p.morphs for p in parts if p.region in sides)),
        )
    cameras = {c["id"] for c in job.get("cameras", [])}
    for ref in job.get("references", []):
        # This CLI has no reference mask loader or 3D landmark binding.
        record(f"camera/{ref['id']}", ref["camera_id"] in cameras)
        record(f"view/{ref['id']}", False)
        outcomes["silhouettes_landmarks"] = "unavailable"

    pairs = sorted({tuple(sorted(pair)) for pair in spec.get("key_pairs", [])})
    for a, b in pairs:
        record(f"keys/{a}/{b}", False)
    # evaluate_asset already samples each single key at the requested values and 1.
    shared = {1.0, *spec.get("sample_values", [])}
    interior = {0.25, 0.5, 0.75}
    extra_values = sorted(interior - shared)
    pair_values = sorted((interior | shared) - {0.0})
    for p in parts:
        detail = metrics["parts"][f"{p.region}/{p.name}"]
        record(f"mesh/{p.name}", detail["triangles"] > detail["degenerate"]["degenerate_count"])
        detail["pivot_m"] = p.pivot.tolist()
        if p.basis_vertices is not None:
            error = float(np.linalg.norm(p.vertices - p.basis_vertices, axis=1).max())
            detail["reset_error_m"] = error
            tol = spec.get("zero_tol_m", 1e-7)
            if error > tol:
                violations.append(
                    checks._violation(
                        "morph_nonzero_at_zero",
                        p.region,
                        None,
                        0.0,
                        error,
                        tol,
                        f"{p.name}: evaluated reset differs from frozen basis",
                    )
                )
        groups = [(key,) for key in p.morphs]
        groups.extend((a, b) for a, b in pairs if a != b and a in p.morphs and b in p.morphs)
        for group in groups:
            delta = p.morphs[group[0]]
            if len(group) == 2:
                delta = delta + p.morphs[group[1]]
            for value in (pair_values if len(group) == 2 else extra_values):
                _, failures = checks.check_degenerate_tris(
                    p,
                    p.vertices + value * delta,
                    metrics["bounds"]["diagonal_m"],
                    job.get("limits", {}).get("degen_area_frac", 1e-10),
                    "+".join(group),
                    value,
                )
                violations.extend(failures)
            if len(group) == 2:
                record(f"keys/{group[0]}/{group[1]}", True)

    violations.sort(key=lambda v: (v["code"], v["region"], str(v["morph"]), str(v["value"]), v["msg"]))
    report["complete"] = report["complete"] and all(s == "ok" for s in outcomes.values())
    report["summary"].update(
        violation_count=len(violations), violation_codes=sorted({v["code"] for v in violations})
    )
    return report


def main(argv: list[str] | None = None) -> int:
    raw_argv = argv if argv is not None else sys.argv
    args_list = _split_blender_argv(raw_argv)

    parser = argparse.ArgumentParser(description="Headless Blender GLB checker")
    parser.add_argument("--glb", required=True, help="Path to input .glb file")
    parser.add_argument("--job", required=True, help="Path to job.json specification")
    parser.add_argument("--out", required=True, help="Path to output report.json")
    try:
        args = parser.parse_args(args_list)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    glb_path = Path(args.glb)
    job_path = Path(args.job)
    out_path = Path(args.out)

    try:
        for source in (glb_path, job_path):
            if out_path.resolve() == source.resolve() or (out_path.exists() and out_path.samefile(source)):
                raise ValueError(f"report aliases input {source}")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"invalid output path: {exc}", file=sys.stderr)
        return 2

    try:
        job = job_validation._read(job_path, job_validation.MAX_FRAME)
        job_validation.validate_job(job)
    except (OSError, ValueError, RecursionError, OverflowError) as exc:
        print(f"invalid job.json: {exc}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="blender_check_") as tmp:
        try:
            snapshot, sha = preflight.snapshot_file(
                glb_path, tmp, max_bytes=job.get("limits", {}).get("max_file_bytes"),
                expected_sha256=job["asset"].get("sha256"))
        except (OSError, ValueError) as exc:
            print(f"cannot snapshot GLB: {exc}", file=sys.stderr)
            return 2
        pf = preflight.check_glb(snapshot, limits=job.get("limits"), expected_sha256=sha)
        pf["path"] = str(glb_path)
        return _check_snapshot(snapshot, job, out_path, pf)


def _check_snapshot(snapshot, job, out_path, pf):
    if not pf["ok"]:
        report = {
            "schema_version": "1.0",
            "frame": "preflight",
            "units": "m",
            "valid": False,
            "complete": False,
            "preflight": pf,
            "violations": [
                {
                    "code": f"preflight_{e['code']}",
                    "region": "file",
                    "morph": None,
                    "value": None,
                    "key": [f"preflight_{e['code']}", None, "file", None, None],
                    "measured": e["path"],
                    "limit": "valid_glb",
                    "basis": "measured",
                    "msg": e["msg"],
                }
                for e in pf["errors"]
            ],
            "summary": {"violation_count": len(pf["errors"]), "preflight_ok": False},
        }
        return _publish_report(out_path, report, 1)

    # 2. Import GLB into fresh empty Blender scene
    try:
        import bpy  # type: ignore[import-not-found]

        bpy.ops.wm.read_factory_settings(use_empty=True)
        if bpy.ops.import_scene.gltf(filepath=str(snapshot)) != {"FINISHED"}:
            raise ValueError("GLB import did not finish")
        parts = _extract_parts_from_blender(job)
        report = _evaluate(parts, job)
        report["metrics"]["anchors_m"] = _scene_anchors(bpy.context.scene)
    except Exception as exc:  # noqa: BLE001
        print(f"error checking GLB in Blender: {exc}", file=sys.stderr)
        report = {
            "schema_version": "1.0",
            "frame": "blender_z_up",
            "units": "m",
            "valid": False,
            "complete": False,
            "checks_run": {"import_and_evaluation": "error"},
            "violations": [],
            "summary": {"violation_count": 0},
        }

    report["preflight"] = pf
    report["summary"]["preflight_ok"] = True
    status = int(bool(report["summary"]["violation_count"])) if report["complete"] else 2
    return _publish_report(out_path, report, status)


if __name__ == "__main__":
    raise SystemExit(main())
