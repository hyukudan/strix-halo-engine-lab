#!/usr/bin/env python3
"""Stdlib-only GLB integrity and safety preflight checker.

Runs BEFORE Blender opens any file. Rejects non-GLB inputs, non-data: URIs,
malformed headers/chunks, out-of-bounds bufferViews/accessors, NaN/Inf floats,
out-of-range triangle indices, and files exceeding configured resource limits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_VERSION_SUPPORTED = 2
CHUNK_TYPE_JSON = 0x4E4F534A  # b"JSON"
CHUNK_TYPE_BIN = 0x004E4942   # b"BIN\0"

COMPONENT_INFO: dict[int, tuple[str, int]] = {
    5120: ("b", 1),  # BYTE
    5121: ("B", 1),  # UNSIGNED_BYTE
    5122: ("h", 2),  # SHORT
    5123: ("H", 2),  # UNSIGNED_SHORT
    5125: ("I", 4),  # UNSIGNED_INT
    5126: ("f", 4),  # FLOAT
}

TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

DEFAULT_LIMITS: dict[str, Any] = {
    "max_file_bytes": 256 * 1024 * 1024,
    "max_json_bytes": 16 * 1024 * 1024,
    "max_vertices": 500_000,
    "max_triangles": 1_000_000,
    "max_textures": 64,
    "max_morphs": 256,
}


def _err(errors: list[dict[str, str]], code: str, path: str, msg: str) -> None:
    errors.append({"code": code, "path": path, "msg": msg})


def _scan_uris(obj: Any, path: str, errors: list[dict[str, str]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            child_path = f"{path}.{k}" if path else k
            if k == "uri":
                if not isinstance(v, str) or not v.startswith("data:"):
                    _err(
                        errors,
                        "forbidden_uri",
                        child_path,
                        f"non-data: URI rejected ({type(v).__name__})",
                    )
            else:
                _scan_uris(v, child_path, errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scan_uris(v, f"{path}[{i}]", errors)


def _read_accessor_element_offset(
    bv_offset: int,
    acc_offset: int,
    byte_stride: int,
    elem_size: int,
    index: int,
) -> int:
    stride = byte_stride if byte_stride > 0 else elem_size
    return bv_offset + acc_offset + index * stride


def check_glb(glb_path: str | os.PathLike[str], limits: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate a GLB file using only the Python standard library."""
    lim = dict(DEFAULT_LIMITS)
    if limits:
        for k, v in limits.items():
            if k in lim and v is not None:
                lim[k] = v

    p = Path(glb_path)
    errors: list[dict[str, str]] = []
    stats: dict[str, int] = {
        "meshes": 0,
        "primitives": 0,
        "vertices": 0,
        "triangles": 0,
        "textures": 0,
        "morph_targets": 0,
    }
    result: dict[str, Any] = {
        "ok": False,
        "path": str(p),
        "sha256": "",
        "file_bytes": 0,
        "json_bytes": 0,
        "stats": stats,
        "errors": errors,
    }

    if p.suffix.lower() != ".glb":
        _err(errors, "not_glb", "path", f"expected .glb file, got '{p.suffix}'")
        return result

    if not p.is_file():
        _err(errors, "missing_file", "path", "file does not exist or is not a regular file")
        return result

    file_bytes = p.stat().st_size
    result["file_bytes"] = file_bytes

    if file_bytes > lim["max_file_bytes"]:
        _err(
            errors,
            "file_too_large",
            "file_bytes",
            f"{file_bytes} > limit {lim['max_file_bytes']}",
        )
        return result

    if file_bytes < 12:
        _err(errors, "truncated_header", "header", f"file size {file_bytes} < 12 bytes")
        return result

    raw = p.read_bytes()
    result["sha256"] = hashlib.sha256(raw).hexdigest()

    magic, version, total_length = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC:
        _err(errors, "bad_magic", "header.magic", f"expected 0x{GLB_MAGIC:08x}, got 0x{magic:08x}")
        return result
    if version != GLB_VERSION_SUPPORTED:
        _err(errors, "bad_version", "header.version", f"expected 2, got {version}")
        return result
    if total_length != len(raw):
        _err(
            errors,
            "length_mismatch",
            "header.length",
            f"header length {total_length} != actual file size {len(raw)}",
        )
        return result

    # Parse chunks
    offset = 12
    if offset + 8 > len(raw):
        _err(errors, "missing_json_chunk", "chunks[0]", "file ends before JSON chunk header")
        return result

    json_len, json_type = struct.unpack_from("<II", raw, offset)
    offset += 8
    if json_type != CHUNK_TYPE_JSON:
        _err(errors, "bad_json_chunk_type", "chunks[0].type", f"expected JSON chunk, got 0x{json_type:08x}")
        return result
    if json_len > lim["max_json_bytes"]:
        _err(
            errors,
            "json_too_large",
            "chunks[0].length",
            f"{json_len} > limit {lim['max_json_bytes']}",
        )
        return result
    if json_len % 4 != 0:
        _err(errors, "unaligned_chunk", "chunks[0].length", f"JSON chunk length {json_len} not 4-byte aligned")
        return result
    if offset + json_len > len(raw):
        _err(errors, "truncated_json_chunk", "chunks[0]", "JSON chunk extends past EOF")
        return result

    json_bytes = raw[offset : offset + json_len]
    offset += json_len
    result["json_bytes"] = json_len

    try:
        doc = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _err(errors, "invalid_json", "chunks[0]", f"failed to decode JSON chunk: {exc}")
        return result

    if not isinstance(doc, dict):
        _err(errors, "invalid_json_root", "chunks[0]", "glTF JSON root must be an object")
        return result

    bin_chunk = b""
    if offset < len(raw):
        if offset + 8 > len(raw):
            _err(errors, "truncated_bin_header", "chunks[1]", "file ends inside BIN chunk header")
            return result
        bin_len, bin_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        if bin_type != CHUNK_TYPE_BIN:
            _err(errors, "bad_bin_chunk_type", "chunks[1].type", f"expected BIN chunk, got 0x{bin_type:08x}")
            return result
        if offset + bin_len > len(raw):
            _err(errors, "truncated_bin_chunk", "chunks[1]", "BIN chunk extends past EOF")
            return result
        bin_chunk = raw[offset : offset + bin_len]
        offset += bin_len
        if offset != len(raw):
            _err(errors, "trailing_data", "file", f"{len(raw) - offset} unexpected trailing bytes")
            return result

    # Reject any non-data: URI anywhere in the JSON document
    _scan_uris(doc, "", errors)

    # Validate buffers
    buffers = doc.get("buffers", [])
    if not isinstance(buffers, list):
        _err(errors, "invalid_buffers", "buffers", "buffers must be a list")
        buffers = []
    if len(buffers) > 1:
        _err(errors, "multiple_buffers", "buffers", f"only single embedded BIN buffer supported, got {len(buffers)}")
    for i, buf in enumerate(buffers):
        if not isinstance(buf, dict):
            _err(errors, "invalid_buffer", f"buffers[{i}]", "buffer entry must be an object")
            continue
        blen = buf.get("byteLength")
        if not isinstance(blen, int) or blen < 0:
            _err(errors, "invalid_buffer_length", f"buffers[{i}].byteLength", "invalid byteLength")
        elif i == 0 and "uri" not in buf and blen > len(bin_chunk):
            _err(
                errors,
                "buffer_out_of_bounds",
                f"buffers[{i}].byteLength",
                f"{blen} > BIN chunk size {len(bin_chunk)}",
            )

    # Validate images/textures limit
    images = doc.get("images", [])
    if not isinstance(images, list):
        _err(errors, "invalid_images", "images", "images must be a list")
        images = []
    stats["textures"] = len(images)
    if len(images) > lim["max_textures"]:
        _err(
            errors,
            "too_many_textures",
            "images",
            f"{len(images)} > limit {lim['max_textures']}",
        )

    # Validate bufferViews
    buffer_views = doc.get("bufferViews", [])
    if not isinstance(buffer_views, list):
        _err(errors, "invalid_buffer_views", "bufferViews", "bufferViews must be a list")
        buffer_views = []
    bv_ranges: list[tuple[int, int, int]] = []  # (byteOffset, byteLength, byteStride)
    for i, bv in enumerate(buffer_views):
        if not isinstance(bv, dict):
            _err(errors, "invalid_buffer_view", f"bufferViews[{i}]", "entry must be an object")
            bv_ranges.append((0, 0, 0))
            continue
        buf_idx = bv.get("buffer", -1)
        bv_off = bv.get("byteOffset", 0)
        bv_len = bv.get("byteLength", -1)
        bv_stride = bv.get("byteStride", 0)
        if buf_idx != 0:
            _err(errors, "bad_buffer_index", f"bufferViews[{i}].buffer", f"invalid buffer index {buf_idx}")
        if not isinstance(bv_off, int) or bv_off < 0:
            _err(errors, "bad_buffer_view_offset", f"bufferViews[{i}].byteOffset", f"invalid offset {bv_off}")
            bv_off = 0
        if not isinstance(bv_len, int) or bv_len < 0:
            _err(errors, "bad_buffer_view_length", f"bufferViews[{i}].byteLength", f"invalid length {bv_len}")
            bv_len = 0
        if not isinstance(bv_stride, int) or bv_stride < 0:
            _err(errors, "bad_buffer_view_stride", f"bufferViews[{i}].byteStride", f"invalid stride {bv_stride}")
            bv_stride = 0
        if bv_off + bv_len > len(bin_chunk):
            _err(
                errors,
                "buffer_view_out_of_bounds",
                f"bufferViews[{i}]",
                f"[{bv_off}, {bv_off + bv_len}) exceeds BIN size {len(bin_chunk)}",
            )
        bv_ranges.append((bv_off, bv_len, bv_stride))

    for i, img in enumerate(images):
        if isinstance(img, dict) and "bufferView" in img:
            bv_idx = img["bufferView"]
            if not isinstance(bv_idx, int) or not (0 <= bv_idx < len(bv_ranges)):
                _err(errors, "bad_image_buffer_view", f"images[{i}].bufferView", f"invalid index {bv_idx}")

    # Validate accessors
    accessors = doc.get("accessors", [])
    if not isinstance(accessors, list):
        _err(errors, "invalid_accessors", "accessors", "accessors must be a list")
        accessors = []

    accessor_meta: list[dict[str, Any] | None] = []
    for i, acc in enumerate(accessors):
        if not isinstance(acc, dict):
            _err(errors, "invalid_accessor", f"accessors[{i}]", "entry must be an object")
            accessor_meta.append(None)
            continue
        comp_type = acc.get("componentType")
        acc_type = acc.get("type")
        count = acc.get("count")
        acc_off = acc.get("byteOffset", 0)
        if comp_type not in COMPONENT_INFO:
            _err(errors, "bad_component_type", f"accessors[{i}].componentType", f"unsupported {comp_type}")
            accessor_meta.append(None)
            continue
        if acc_type not in TYPE_COUNTS:
            _err(errors, "bad_accessor_type", f"accessors[{i}].type", f"unsupported {acc_type}")
            accessor_meta.append(None)
            continue
        if not isinstance(count, int) or count < 0:
            _err(errors, "bad_accessor_count", f"accessors[{i}].count", f"invalid count {count}")
            accessor_meta.append(None)
            continue
        if not isinstance(acc_off, int) or acc_off < 0:
            _err(errors, "bad_accessor_offset", f"accessors[{i}].byteOffset", f"invalid byteOffset {acc_off}")
            accessor_meta.append(None)
            continue

        # Check finite min/max metadata if present
        for bound_key in ("min", "max"):
            bvals = acc.get(bound_key)
            if isinstance(bvals, list):
                for j, val in enumerate(bvals):
                    if not isinstance(val, (int, float)) or not math.isfinite(val):
                        _err(
                            errors,
                            "non_finite_accessor_bound",
                            f"accessors[{i}].{bound_key}[{j}]",
                            f"non-finite value {val!r}",
                        )

        fmt_char, comp_size = COMPONENT_INFO[comp_type]
        num_comps = TYPE_COUNTS[acc_type]
        elem_size = comp_size * num_comps
        bv_idx = acc.get("bufferView")
        valid_bounds = False
        bv_off = 0
        bv_len = 0
        bv_stride = 0
        if bv_idx is not None:
            if not isinstance(bv_idx, int) or not (0 <= bv_idx < len(bv_ranges)):
                _err(errors, "bad_accessor_buffer_view", f"accessors[{i}].bufferView", f"invalid index {bv_idx}")
            else:
                bv_off, bv_len, bv_stride = bv_ranges[bv_idx]
                stride = bv_stride if bv_stride > 0 else elem_size
                if count == 0:
                    needed_end = acc_off
                else:
                    needed_end = acc_off + (count - 1) * stride + elem_size
                if needed_end > bv_len:
                    _err(
                        errors,
                        "accessor_out_of_bounds",
                        f"accessors[{i}]",
                        f"end {needed_end} > bufferView byteLength {bv_len}",
                    )
                elif bv_off + needed_end > len(bin_chunk):
                    _err(
                        errors,
                        "accessor_out_of_bin",
                        f"accessors[{i}]",
                        f"end {bv_off + needed_end} > BIN size {len(bin_chunk)}",
                    )
                else:
                    valid_bounds = True

        # Validate sparse bufferViews if present
        sparse = acc.get("sparse")
        if isinstance(sparse, dict):
            for sk in ("indices", "values"):
                sub = sparse.get(sk)
                if isinstance(sub, dict) and "bufferView" in sub:
                    sbv = sub["bufferView"]
                    if not isinstance(sbv, int) or not (0 <= sbv < len(bv_ranges)):
                        _err(
                            errors,
                            "bad_sparse_buffer_view",
                            f"accessors[{i}].sparse.{sk}.bufferView",
                            f"invalid index {sbv}",
                        )

        accessor_meta.append(
            {
                "componentType": comp_type,
                "fmt_char": fmt_char,
                "comp_size": comp_size,
                "num_comps": num_comps,
                "elem_size": elem_size,
                "count": count,
                "acc_off": acc_off,
                "bv_idx": bv_idx,
                "bv_off": bv_off,
                "bv_stride": bv_stride,
                "valid_bounds": valid_bounds,
            }
        )

    def _check_float_accessor_finite(acc_idx: int, label: str) -> None:
        if not (0 <= acc_idx < len(accessor_meta)):
            return
        meta = accessor_meta[acc_idx]
        if meta is None or not meta["valid_bounds"] or meta["componentType"] != 5126:
            return
        count = meta["count"]
        num_comps = meta["num_comps"]
        elem_size = meta["elem_size"]
        stride = meta["bv_stride"] if meta["bv_stride"] > 0 else elem_size
        base = meta["bv_off"] + meta["acc_off"]
        fmt = f"<{num_comps}f"
        unpack = struct.unpack_from
        for idx in range(count):
            vals = unpack(fmt, bin_chunk, base + idx * stride)
            for c, v in enumerate(vals):
                if not math.isfinite(v):
                    _err(
                        errors,
                        "non_finite_value",
                        f"{label}[{idx}][{c}]",
                        f"non-finite float {v!r} in accessor {acc_idx}",
                    )
                    return

    def _check_indices_range(acc_idx: int, vert_count: int, label: str) -> None:
        if not (0 <= acc_idx < len(accessor_meta)):
            _err(errors, "bad_indices_accessor", label, f"invalid accessor index {acc_idx}")
            return
        meta = accessor_meta[acc_idx]
        if meta is None or not meta["valid_bounds"]:
            return
        if meta["num_comps"] != 1 or meta["componentType"] not in (5121, 5123, 5125):
            _err(errors, "bad_indices_type", label, f"unsupported index accessor format")
            return
        stride = meta["bv_stride"] if meta["bv_stride"] > 0 else meta["elem_size"]
        base = meta["bv_off"] + meta["acc_off"]
        fmt = f"<{meta['fmt_char']}"
        unpack = struct.unpack_from
        for i in range(meta["count"]):
            (v_idx,) = unpack(fmt, bin_chunk, base + i * stride)
            if v_idx >= vert_count:
                _err(
                    errors,
                    "index_out_of_range",
                    f"{label}[{i}]",
                    f"index {v_idx} >= vertex count {vert_count}",
                )
                return

    # Validate meshes, primitives, counts, NaN/Inf, index range
    meshes = doc.get("meshes", [])
    if not isinstance(meshes, list):
        _err(errors, "invalid_meshes", "meshes", "meshes must be a list")
        meshes = []
    stats["meshes"] = len(meshes)

    checked_float_accessors: set[int] = set()
    for m_idx, mesh in enumerate(meshes):
        if not isinstance(mesh, dict):
            continue
        prims = mesh.get("primitives", [])
        if not isinstance(prims, list):
            continue
        for p_idx, prim in enumerate(prims):
            if not isinstance(prim, dict):
                continue
            stats["primitives"] += 1
            attrs = prim.get("attributes", {})
            if not isinstance(attrs, dict):
                continue
            prim_path = f"meshes[{m_idx}].primitives[{p_idx}]"
            vert_count = 0
            pos_idx = attrs.get("POSITION")
            if isinstance(pos_idx, int) and 0 <= pos_idx < len(accessor_meta) and accessor_meta[pos_idx]:
                vert_count = accessor_meta[pos_idx]["count"]
                stats["vertices"] += vert_count
            elif pos_idx is not None:
                _err(errors, "bad_position_accessor", f"{prim_path}.attributes.POSITION", f"invalid accessor {pos_idx}")

            for attr_name, acc_idx in attrs.items():
                if isinstance(acc_idx, int) and acc_idx not in checked_float_accessors:
                    checked_float_accessors.add(acc_idx)
                    if attr_name in ("POSITION", "NORMAL", "TANGENT") or attr_name.startswith("TEXCOORD_"):
                        _check_float_accessor_finite(acc_idx, f"{prim_path}.attributes.{attr_name}")

            mode = prim.get("mode", 4)
            idx_acc = prim.get("indices")
            if isinstance(idx_acc, int):
                if 0 <= idx_acc < len(accessor_meta) and accessor_meta[idx_acc]:
                    idx_count = accessor_meta[idx_acc]["count"]
                    if mode == 4:
                        stats["triangles"] += idx_count // 3
                _check_indices_range(idx_acc, vert_count, f"{prim_path}.indices")
            elif mode == 4:
                stats["triangles"] += vert_count // 3

            targets = prim.get("targets", [])
            if isinstance(targets, list):
                stats["morph_targets"] += len(targets)
                for t_idx, target in enumerate(targets):
                    if not isinstance(target, dict):
                        continue
                    for t_attr, t_acc in target.items():
                        if isinstance(t_acc, int) and t_acc not in checked_float_accessors:
                            checked_float_accessors.add(t_acc)
                            _check_float_accessor_finite(
                                t_acc,
                                f"{prim_path}.targets[{t_idx}].{t_attr}",
                            )

    if stats["vertices"] > lim["max_vertices"]:
        _err(errors, "too_many_vertices", "stats.vertices", f"{stats['vertices']} > limit {lim['max_vertices']}")
    if stats["triangles"] > lim["max_triangles"]:
        _err(errors, "too_many_triangles", "stats.triangles", f"{stats['triangles']} > limit {lim['max_triangles']}")
    if stats["morph_targets"] > lim["max_morphs"]:
        _err(
            errors,
            "too_many_morphs",
            "stats.morph_targets",
            f"{stats['morph_targets']} > limit {lim['max_morphs']}",
        )

    result["ok"] = len(errors) == 0
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stdlib-only GLB preflight checker")
    parser.add_argument("glb", help="Path to .glb file")
    parser.add_argument("--job", help="Optional job.json to load limits from")
    parser.add_argument("--out", help="Optional path to write JSON result")
    args = parser.parse_args(argv)

    limits = None
    if args.job:
        try:
            job = json.loads(Path(args.job).read_text(encoding="utf-8"))
            limits = job.get("limits")
        except (OSError, json.JSONDecodeError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
            return 2

    res = check_glb(args.glb, limits=limits)
    payload = json.dumps(res, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
