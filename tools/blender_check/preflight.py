#!/usr/bin/env python3
"""Stdlib-only GLB integrity and safety preflight checker.

Runs BEFORE Blender opens any file. Rejects non-GLB inputs, all URIs,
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
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_VERSION_SUPPORTED = 2
CHUNK_TYPE_JSON = 0x4E4F534A  # b"JSON"
CHUNK_TYPE_BIN = 0x004E4942  # b"BIN\0"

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
    "max_nodes": 8192,
    "max_node_depth": 128,
    "max_instances": 4096,
    "max_meshes": 4096,
    "max_primitives": 16384,
    "max_accessors": 32768,
    "max_buffer_views": 32768,
    "max_accessor_components": 32_000_000,
    "max_morph_vertices": 4_000_000,
    "max_decoded_pixels": 64 * 1024 * 1024,
    "max_json_depth": 64,
}


class Rejection(ValueError):
    def __init__(self, code, path):
        self.code = code
        self.path = path
        super().__init__(f"{path}: {code.replace('_', ' ')}")


def _require(condition, code, path):
    if not condition:
        raise Rejection(code, path)


def _integer(value, low=0, high=0xFFFFFFFF):
    return type(value) is int and low <= value <= high


def _limits(overrides):
    limits = DEFAULT_LIMITS.copy()
    if overrides is not None:
        _require(isinstance(overrides, dict), "invalid_limits", "limits")
        for key in limits:
            if key in overrides:
                value = overrides[key]
                _require(type(value) is int and value >= 0, "invalid_limit", key)
                limits[key] = min(value, limits[key])
    return limits


def _bounded_read(path, ceiling):
    _require(path.is_file(), "missing_file", "path")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        _require(0 <= size <= ceiling, "file_too_large", "file_bytes")
        data = stream.read(size + 1)
    _require(len(data) == size, "input_changed", "file_bytes")
    return data


def _digest(data, expected):
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None:
        _require(isinstance(expected, str) and expected.lower() == digest, "sha256_mismatch", "asset.sha256")
    return digest


def snapshot_file(source, private_dir, *, max_bytes=None, expected_sha256=None):
    """Copy once into a caller-owned private directory. Return (Path, SHA-256).

    Pass the returned path to preflight and import. The caller owns cleanup.
    Works for both GLB and job files, with a tighter ceiling for JSON.
    """
    source = Path(source)
    suffix = source.suffix.lower()
    _require(suffix in (".glb", ".json"), "unsupported_file", "path")
    key = "max_json_bytes" if suffix == ".json" else "max_file_bytes"
    ceiling = _limits({key: max_bytes} if max_bytes is not None else None)[key]
    data = _bounded_read(source, ceiling)
    digest = _digest(data, expected_sha256)
    return _write_temp(private_dir, suffix, data), digest


def _write_temp(directory, suffix, data):
    out = tempfile.NamedTemporaryFile(dir=directory, suffix=suffix, delete=False)
    path = Path(out.name)
    try:
        with out:
            out.write(data)
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return path


def _finite(token):
    _require(len(token) <= 128, "invalid_json", "number")
    number = float(token)
    _require(math.isfinite(number), "invalid_json", "number")
    return number


def _bounded_integer(token):
    _require(len(token) <= 21, "invalid_json", "integer")
    value = int(token)
    _require(value.bit_length() <= 64, "invalid_json", "integer")
    return value


def _unique_object(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "invalid_json", "duplicate key")
    return obj


def strict_json_loads(data: bytes, limits=None, *, gltf=False):
    lim = _limits(limits)
    _require(len(data) <= lim["max_json_bytes"], "json_too_large", "json")
    text = data.decode("utf-8")
    # Count nesting outside strings before invoking the recursive decoder.
    quoted = escaped = False
    depth = separators = 0
    for ch in text:
        if escaped:
            escaped = False
        elif quoted and ch == "\\":
            escaped = True
        elif ch == '"':
            quoted = not quoted
        elif not quoted:
            if ch in "[{":
                depth += 1
                _require(depth <= lim["max_json_depth"], "json_too_deep", "json")
            elif ch in "]}":
                depth -= 1
            if ch in "[{,":
                separators += 1
                _require(separators <= 500_000, "json_too_complex", "json")
    value = json.loads(
        text,
        parse_constant=_finite,
        parse_float=_finite,
        parse_int=_bounded_integer,
        object_pairs_hook=_unique_object,
    )
    _inspect(value, gltf)
    return value


def _inspect(value, gltf):
    if isinstance(value, dict):
        if gltf:
            _require("uri" not in value, "forbidden_uri", "uri")
            _require(value.get("extensions", {}) == {}, "unsupported_extension", "extensions")
        for key, child in value.items():
            key.encode("utf-8")
            _inspect(child, gltf)
    elif isinstance(value, list):
        for child in value:
            _inspect(child, gltf)
    elif isinstance(value, str):
        value.encode("utf-8")


def _array(obj, key, ceiling, code=None):
    items = obj.get(key, [])
    _require(isinstance(items, list), "invalid_array", key)
    _require(len(items) <= ceiling, code or "too_many_" + key, key)
    return items


def _objects(obj, key, ceiling, code=None):
    items = _array(obj, key, ceiling, code)
    _require(all(isinstance(item, dict) for item in items), "invalid_entry", key)
    return items


def _vector(obj, key, size, path):
    if key in obj:
        values = obj[key]
        _require(
            isinstance(values, list)
            and len(values) == size
            and all(type(v) in (float, int) and abs(v) <= 3.40282346e38 for v in values),
            "invalid_vector",
            f"{path}.{key}",
        )


class Accessor(NamedTuple):
    component: int
    shape: str
    count: int
    normalized: bool
    base: int
    stride: int
    view: dict
    offset: int

    def rows(self, binary):
        fmt = struct.Struct("<" + str(TYPE_COUNTS[self.shape]) + COMPONENT_INFO[self.component][0])
        for i in range(self.count):
            yield fmt.unpack_from(binary, self.base + i * self.stride)


def _layouts(doc, binary, lim):
    buffers = _objects(doc, "buffers", 1, "multiple_buffers")
    _require(buffers and binary, "missing_buffer", "buffers")
    length = buffers[0].get("byteLength")
    _require(_integer(length, 1), "invalid_buffer_length", "buffers[0]")
    _require(
        0 <= len(binary) - length <= 3 and not any(binary[length:]), "buffer_out_of_bounds", "buffers[0]"
    )
    views = _objects(doc, "bufferViews", lim["max_buffer_views"], "too_many_buffer_views")
    for i, view in enumerate(views):
        path = f"bufferViews[{i}]"
        _require(_integer(view.get("buffer"), 0, 0), "bad_buffer_index", path)
        start, size = view.get("byteOffset", 0), view.get("byteLength")
        _require(
            _integer(start) and _integer(size, 1) and start + size <= length,
            "buffer_view_out_of_bounds",
            path,
        )
        if "byteStride" in view:
            stride = view["byteStride"]
            _require(_integer(stride, 4, 252) and stride % 4 == 0, "bad_buffer_view_stride", path)
        if "target" in view:
            _require(_integer(view["target"]) and view["target"] in (34962, 34963), "bad_buffer_target", path)

    layouts = []
    components = 0
    for i, acc in enumerate(_objects(doc, "accessors", lim["max_accessors"])):
        path = f"accessors[{i}]"
        _require("sparse" not in acc, "unsupported_sparse", path)
        ref = acc.get("bufferView")
        _require(_integer(ref, 0, len(views) - 1), "bad_accessor_buffer_view", path)
        view = views[ref]
        comp, shape = acc.get("componentType"), acc.get("type")
        _require(_integer(comp) and comp in COMPONENT_INFO, "bad_component_type", path)
        _require(
            isinstance(shape, str) and shape in TYPE_COUNTS and (not shape.startswith("MAT") or comp == 5126),
            "bad_accessor_type",
            path,
        )
        norm = acc.get("normalized", False)
        _require(type(norm) is bool and (not norm or comp < 5125), "bad_normalized", path)
        count = acc.get("count")
        _require(_integer(count, 1), "bad_accessor_count", path)
        width = TYPE_COUNTS[shape]
        components += count * width
        _require(components <= lim["max_accessor_components"], "too_many_components", path)
        for key in ("min", "max"):
            _vector(acc, key, width, path)
        unit = COMPONENT_INFO[comp][1]
        size = unit * width
        offset = acc.get("byteOffset", 0)
        _require(
            _integer(offset) and offset % unit == 0 and view.get("byteOffset", 0) % unit == 0,
            "bad_accessor_offset",
            path,
        )
        stride = view.get("byteStride", size)
        _require(stride >= size, "bad_buffer_view_stride", path)
        _require(offset + (count - 1) * stride + size <= view["byteLength"], "accessor_out_of_bounds", path)
        layouts.append(
            Accessor(comp, shape, count, norm, view.get("byteOffset", 0) + offset, stride, view, offset)
        )
    return views, layouts


def _image_size(data, mime, path):
    if mime == "image/png" and len(data) >= 33 and data[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        return struct.unpack_from(">II", data, 16)
    if mime == "image/jpeg" and data[:2] == b"\xff\xd8":
        # Admit baseline/progressive JPEG with a bounded marker prefix.
        pos = 2
        for _ in range(256):
            if pos + 4 > len(data) or data[pos] != 255:
                break
            marker = data[pos + 1]
            size = struct.unpack_from(">H", data, pos + 2)[0]
            if size < 2 or pos + 2 + size > len(data):
                break
            if marker in (192, 194) and size >= 11:
                return struct.unpack_from(">HH", data, pos + 5)
            if marker not in (*range(224, 240), 254, 219, 196, 221):
                break
            pos += 2 + size
    raise Rejection("unsupported_image", path)


def _images(doc, views, binary, lim, stats):
    images = _objects(doc, "images", lim["max_textures"], "too_many_textures")
    stats["textures"] = len(images)
    pixels = encoded = 0
    for i, image in enumerate(images):
        path = f"images[{i}]"
        ref = image.get("bufferView")
        _require(_integer(ref, 0, len(views) - 1), "bad_image_buffer_view", path)
        view = views[ref]
        _require("byteStride" not in view and "target" not in view, "bad_image_buffer_view", path)
        start = view.get("byteOffset", 0)
        encoded += view["byteLength"]
        _require(encoded <= lim["max_file_bytes"], "too_many_image_bytes", path)
        data = binary[start : start + view["byteLength"]]
        w, h = _image_size(data, image.get("mimeType"), path)
        pixels += w * h
        _require(
            0 < min(w, h) and max(w, h) <= 16384 and pixels <= lim["max_decoded_pixels"],
            "invalid_image_dimensions",
            path,
        )
    stats["decoded_pixels"] = pixels
    for texture in _objects(doc, "textures", lim["max_textures"]):
        _require(_integer(texture.get("source"), 0, len(images) - 1), "bad_texture_source", "textures")


def _instances(doc, meshes, lim):
    nodes = _objects(doc, "nodes", lim["max_nodes"])
    cameras = _objects(doc, "cameras", 256)
    counts = [0] * len(meshes)
    parents = set()
    edges = []
    total = 0
    for i, node in enumerate(nodes):
        path = f"nodes[{i}]"
        _require("skin" not in node, "unsupported_feature", path)
        if "camera" in node:
            _require(_integer(node["camera"], 0, len(cameras) - 1), "bad_camera_reference", path)
        _require(
            "matrix" not in node or not {"translation", "rotation", "scale"}.intersection(node),
            "conflicting_transform",
            path,
        )
        for key, size in (("matrix", 16), ("translation", 3), ("rotation", 4), ("scale", 3)):
            _vector(node, key, size, path)
        if "mesh" in node:
            mesh = node["mesh"]
            _require(_integer(mesh, 0, len(meshes) - 1), "bad_mesh_reference", path)
            counts[mesh] += 1
            total += 1
            _require(total <= lim["max_instances"], "too_many_instances", path)
        children = _array(node, "children", len(nodes))
        for child in children:
            _require(_integer(child, 0, len(nodes) - 1), "bad_node_reference", path)
            _require(child not in parents, "multiple_parents", path)
            parents.add(child)
        edges.append(children)

    roots = set(range(len(nodes))) - parents
    pending = [(root, 1) for root in roots]
    visited = 0
    while pending:
        node, depth = pending.pop()
        _require(depth <= lim["max_node_depth"], "node_depth_exceeded", "nodes")
        visited += 1
        pending.extend((child, depth + 1) for child in edges[node])
    _require(visited == len(nodes), "node_cycle", "nodes")
    scenes = _objects(doc, "scenes", 64)
    if "scene" in doc:
        _require(_integer(doc["scene"], 0, len(scenes) - 1), "bad_scene", "scene")
    seen = set()
    for scene in scenes:
        for root in _array(scene, "nodes", len(nodes)):
            _require(_integer(root) and root in roots and root not in seen, "bad_scene_root", "scenes")
            seen.add(root)
    return counts


def _attribute(name, acc, count, morph, path):
    _require(acc.count == count, "attribute_count_mismatch", path)
    _require(
        acc.offset % 4 == acc.base % 4 == acc.stride % 4 == 0 and acc.view.get("target", 34962) == 34962,
        "bad_attribute_layout",
        path,
    )
    floating = acc.component == 5126
    unsigned = acc.component in (5121, 5123)
    if name in ("POSITION", "NORMAL", "TANGENT"):
        valid = floating and acc.shape == ("VEC4" if name == "TANGENT" and not morph else "VEC3")
    elif morph:
        valid = False
    elif name.startswith("_"):
        valid = acc.component != 5125 and not acc.shape.startswith("MAT")
    else:
        semantic, _, channel = name.partition("_")
        valid = channel in ("0", "1", "2", "3", "4", "5", "6", "7")
        if semantic == "JOINTS":
            valid = valid and unsigned and not acc.normalized and acc.shape == "VEC4"
        else:
            shapes = {"COLOR": ("VEC3", "VEC4"), "WEIGHTS": ("VEC4",), "TEXCOORD": ("VEC2",)}
            valid = (
                valid and (floating or unsigned and acc.normalized) and acc.shape in shapes.get(semantic, ())
            )
    _require(valid, "bad_attribute_type", path)


def _geometry(doc, layouts, binary, lim, stats):
    meshes = _objects(doc, "meshes", lim["max_meshes"])
    _require(meshes, "missing_meshes", "meshes")
    stats["meshes"] = len(meshes)
    instances = _instances(doc, meshes, lim)
    stats["instances"] = sum(instances)
    stats["morph_vertices"] = 0
    index_limits = {}
    morph_counts = []
    materials = _objects(doc, "materials", 4096)
    for i, mesh in enumerate(meshes):
        copies = max(1, instances[i])  # Also bound unreferenced definitions.
        prims = _objects(mesh, "primitives", (lim["max_primitives"] - stats["primitives"]) // copies)
        _require(prims, "missing_primitives", f"meshes[{i}]")
        stats["primitives"] += copies * len(prims)
        morph_count = None
        for j, prim in enumerate(prims):
            path = f"meshes[{i}].primitives[{j}]"
            _require(_integer(prim.get("mode", 4), 4, 4), "unsupported_mode", path)
            if "material" in prim:
                _require(_integer(prim["material"], 0, len(materials) - 1), "bad_material", path)
            attrs = prim.get("attributes")
            _require(isinstance(attrs, dict) and len(attrs) <= 32, "invalid_attributes", path)
            pos = attrs.get("POSITION")
            _require(_integer(pos, 0, len(layouts) - 1), "bad_position_accessor", path)
            count = layouts[pos].count
            stats["vertices"] += count * copies
            _require(stats["vertices"] <= lim["max_vertices"], "too_many_vertices", path)
            elements = count
            if "indices" in prim:
                ref = prim["indices"]
                _require(_integer(ref, 0, len(layouts) - 1), "bad_indices_accessor", path)
                idx = layouts[ref]
                _require(
                    idx.component in (5121, 5123, 5125)
                    and idx.shape == "SCALAR"
                    and not idx.normalized
                    and "byteStride" not in idx.view
                    and idx.view.get("target", 34963) == 34963,
                    "bad_indices_type",
                    path,
                )
                elements = idx.count
                # One maximum must satisfy the tightest of all consumers.
                index_limits[ref] = min(index_limits.get(ref, count), count)
            _require(elements % 3 == 0, "incomplete_triangle", path)
            stats["triangles"] += copies * (elements // 3)
            _require(stats["triangles"] <= lim["max_triangles"], "too_many_triangles", path)
            targets = _objects(
                prim, "targets", (lim["max_morphs"] - stats["morph_targets"]) // copies, "too_many_morphs"
            )
            stats["morph_targets"] += copies * len(targets)
            stats["morph_vertices"] += copies * len(targets) * count
            _require(stats["morph_vertices"] <= lim["max_morph_vertices"], "too_many_morph_vertices", path)
            _require(morph_count in (None, len(targets)), "morph_count_mismatch", path)
            morph_count = len(targets)
            for k, group in enumerate([attrs, *targets]):
                _require(group and (not k or len(group) <= 3), "invalid_attributes", path)
                for name, ref in group.items():
                    _require(_integer(ref, 0, len(layouts) - 1), "bad_attribute_reference", path)
                    _attribute(name, layouts[ref], count, bool(k), path)
        _vector(mesh, "weights", morph_count, f"meshes[{i}]")
        morph_counts.append(morph_count)
    for i, node in enumerate(doc.get("nodes", [])):
        if "weights" in node:
            _require("mesh" in node, "bad_mesh_reference", f"nodes[{i}]")
            _vector(node, "weights", morph_counts[node["mesh"]], f"nodes[{i}]")

    # All workload checks precede binary iteration. No semantic can mark a
    # float accessor checked without actually scanning it.
    maxima = {}
    for i, acc in enumerate(layouts):
        path = f"accessors[{i}]"
        if acc.component == 5126:
            for row in acc.rows(binary):
                _require(all(map(math.isfinite, row)), "non_finite_value", path)
        elif i in index_limits:
            maxima[i] = max(row[0] for row in acc.rows(binary))
            _require(maxima[i] < index_limits[i], "index_out_of_range", path)


def _validate(doc, binary, lim, stats):
    asset = doc.get("asset")
    _require(
        isinstance(asset, dict) and asset.get("version") == "2.0" and asset.get("minVersion", "2.0") == "2.0",
        "unsupported_asset",
        "asset",
    )
    for key in ("extensionsUsed", "extensionsRequired", "animations", "skins"):
        _require(doc.get(key, []) == [], "unsupported_feature", key)
    views, layouts = _layouts(doc, binary, lim)
    _images(doc, views, binary, lim, stats)
    _geometry(doc, layouts, binary, lim, stats)


def _err(errors: list[dict[str, str]], code: str, path: str, msg: str) -> None:
    errors.append({"code": code, "path": path, "msg": msg})


def check_glb(
    glb_path: str | os.PathLike[str],
    limits: dict[str, Any] | None = None,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Check a bounded GLB. Use snapshot_file first if a later consumer reopens it."""
    result = {
        "ok": False,
        "path": "",
        "sha256": "",
        "file_bytes": 0,
        "json_bytes": 0,
        "stats": dict.fromkeys(
            ("meshes", "primitives", "vertices", "triangles", "textures", "morph_targets"), 0
        ),
        "errors": [],
    }
    try:
        p = Path(glb_path)
        result["path"] = str(p)
        _require(p.suffix.lower() == ".glb", "not_glb", "path")
        lim = _limits(limits)
        raw = _bounded_read(p, lim["max_file_bytes"])
        result["file_bytes"] = len(raw)
        result["sha256"] = _digest(raw, expected_sha256)
        return _chunks(raw, lim, result)
    except Rejection as exc:
        _err(result["errors"], exc.code, exc.path, str(exc))
    except OSError:
        _err(result["errors"], "read_error", "path", "cannot read file")
    except (ValueError, TypeError, RecursionError, OverflowError, struct.error):
        _err(result["errors"], "invalid_json", "input", "invalid input or JSON value")
    return result


def _chunks(raw, lim, result):
    errors = result["errors"]
    _require(len(raw) >= 12, "truncated_header", "header")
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
        _err(
            errors, "unaligned_chunk", "chunks[0].length", f"JSON chunk length {json_len} not 4-byte aligned"
        )
        return result
    if offset + json_len > len(raw):
        _err(errors, "truncated_json_chunk", "chunks[0]", "JSON chunk extends past EOF")
        return result

    json_bytes = raw[offset : offset + json_len]
    offset += json_len
    result["json_bytes"] = json_len

    doc = strict_json_loads(json_bytes, lim, gltf=True)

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
        _require(bin_len % 4 == 0, "unaligned_chunk", "chunks[1]")
        bin_chunk = memoryview(raw)[offset : offset + bin_len]
        offset += bin_len
        if offset != len(raw):
            _err(errors, "trailing_data", "file", f"{len(raw) - offset} unexpected trailing bytes")
            return result

    _validate(doc, bin_chunk, lim, result["stats"])
    result["ok"] = True
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stdlib-only GLB preflight checker")
    parser.add_argument("glb", help="Path to .glb file")
    parser.add_argument("--job", help="Optional job.json to load limits from")
    parser.add_argument("--out", help="Optional path to write JSON result")
    args = parser.parse_args(argv)

    try:
        limits = expected = None
        if args.job:
            job = strict_json_loads(_bounded_read(Path(args.job), DEFAULT_LIMITS["max_json_bytes"]))
            _require(isinstance(job, dict), "invalid_job", "job")
            asset = job.get("asset", {})
            _require(isinstance(asset, dict), "invalid_job", "asset")
            if "sha256" in asset:
                expected = asset["sha256"]
                _require(isinstance(expected, str), "invalid_job", "asset.sha256")
            limits = job.get("limits", {})
            _require(isinstance(limits, dict), "invalid_job", "limits")
            _limits(limits)
        res = check_glb(args.glb, limits=limits, expected_sha256=expected)
        payload = json.dumps(res, indent=2, sort_keys=True, allow_nan=False)
        if args.out:
            destination = Path(args.out)
            staged = _write_temp(destination.parent, ".tmp", (payload + "\n").encode())
            try:
                os.replace(staged, destination)
            finally:
                staged.unlink(missing_ok=True)
        else:
            print(payload)
        return 0 if res["ok"] else 1
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)[:256]}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
