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
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import checks  # noqa: E402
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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _extract_parts_from_blender(job: dict[str, Any]) -> list[checks.MeshPart]:
    import bpy  # type: ignore[import-not-found]

    name_to_region: dict[str, str] = {}
    for r in job.get("regions", []):
        for obj_name in r.get("object_names", []):
            name_to_region[obj_name] = r["name"]

    parts: list[checks.MeshPart] = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        if obj.type != "MESH":
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()

        # World-space vertex coordinates (Blender Z-up, meters)
        mw = np.asarray(obj.matrix_world, dtype=np.float64)
        rot = mw[:3, :3]
        trans = mw[:3, 3]
        raw_verts = np.array([v.co[:] for v in mesh.vertices], dtype=np.float64)
        verts = raw_verts @ rot.T + trans
        faces = np.array([tri.vertices[:] for tri in mesh.loop_triangles], dtype=np.int64)

        raw_norms = np.array([v.normal[:] for v in mesh.vertices], dtype=np.float64)
        norms = raw_norms @ rot.T
        nlen = np.linalg.norm(norms, axis=1, keepdims=True)
        norms = norms / np.maximum(nlen, 1e-12)

        # Extract per-triangle UVs if present
        uvs: np.ndarray | None = None
        if mesh.uv_layers.active is not None and len(mesh.loop_triangles) > 0:
            uv_data = mesh.uv_layers.active.data
            tri_uvs = np.empty((len(mesh.loop_triangles), 3, 2), dtype=np.float64)
            for t_idx, tri in enumerate(mesh.loop_triangles):
                for c_idx, loop_idx in enumerate(tri.loops):
                    u, v = uv_data[loop_idx].uv[:]
                    # Blender's glTF importer maps V -> 1 - V (bottom-left origin vs glTF top-left)
                    tri_uvs[t_idx, c_idx] = (u, 1.0 - v)
            uvs = tri_uvs

        # Extract shape keys (morph targets) as world-space position deltas
        morphs: dict[str, np.ndarray] = {}
        if mesh.shape_keys and mesh.shape_keys.key_blocks:
            basis = mesh.shape_keys.key_blocks[0]
            basis_co = np.array([d.co[:] for d in basis.data], dtype=np.float64)
            for kb in mesh.shape_keys.key_blocks[1:]:
                kb_co = np.array([d.co[:] for d in kb.data], dtype=np.float64)
                morphs[kb.name] = (kb_co - basis_co) @ rot.T

        region = name_to_region.get(obj.name, obj.name)
        parts.append(
            checks.MeshPart(
                name=obj.name,
                region=region,
                vertices=verts,
                faces=faces,
                normals=norms,
                uvs=uvs,
                morphs=morphs,
            )
        )
    _ = depsgraph
    return parts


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
        job = json.loads(job_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error reading job.json: {exc}", file=sys.stderr)
        return 2

    # 1. Preflight BEFORE Blender touches the file
    pf = preflight.check_glb(glb_path, limits=job.get("limits"))
    if not pf["ok"]:
        report = {
            "schema_version": "1.0",
            "frame": "preflight",
            "units": "m",
            "valid": False,
            "complete": True,
            "preflight": pf,
            "violations": [
                {
                    "code": f"preflight_{e['code']}",
                    "region": "file",
                    "morph": None,
                    "value": None,
                    "key": [f"preflight_{e['code']}", "file", None, None],
                    "measured": e["path"],
                    "limit": "valid_glb",
                    "basis": "measured",
                    "msg": e["msg"],
                }
                for e in pf["errors"]
            ],
            "summary": {"violation_count": len(pf["errors"]), "preflight_ok": False},
        }
        _write_json_atomic(out_path, report)
        return 1

    # 2. Import GLB into fresh empty Blender scene
    try:
        import bpy  # type: ignore[import-not-found]

        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(glb_path))
        parts = _extract_parts_from_blender(job)
    except Exception as exc:  # noqa: BLE001
        print(f"error importing GLB in Blender: {exc}", file=sys.stderr)
        return 2

    # 3. Evaluate in Blender Z-up frame using the shared pure-numpy checks
    report = checks.evaluate_asset(parts, job, frame="blender_z_up")
    report["preflight"] = pf
    report["summary"]["preflight_ok"] = True
    _write_json_atomic(out_path, report)

    if not report["complete"]:
        return 2
    return 0 if report["summary"]["violation_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
