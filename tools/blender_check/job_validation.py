"""Bounded JSON decoding and schema checks shared by Blender entry points."""

import json
import math
import re
import sys
from pathlib import Path

MAX_FRAME = 1 << 20
MAX_DEPTH = 64
_SCHEMA = json.loads(Path(__file__).with_name("job.schema.json").read_text(encoding="utf-8"))


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _decode(raw, limit):
    if len(raw) > limit:
        raise ValueError("too large")
    text = raw.decode("utf-8")
    # Bound nesting before invoking the recursive decoder.
    quoted = escaped = False
    depth = 0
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
            elif ch in "]}":
                depth -= 1
            if depth > MAX_DEPTH:
                raise ValueError("too deep")
    value = json.loads(text, object_pairs_hook=_unique)
    # Reject overflow, nonstandard constants and unpaired escaped surrogates.
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return value


def _read(path, limit):
    with path.open("rb") as stream:
        return _decode(stream.read(limit + 1), limit)


class Invalid(ValueError):
    """Only field names or fixed diagnostics may be exposed to clients."""


def _require(condition, field):
    if not condition:
        raise Invalid(field)


_TYPES = {"object": (dict,), "array": (list,), "number": (int, float),
          "integer": (int,), "string": (str,), "boolean": (bool,)}


def _validate(value, rule, field):
    """Interpret the subset used by the bundled job and tool schemas."""
    if "$ref" in rule:
        rule = _SCHEMA["$defs"][rule["$ref"].split("/")[-1]]
    if "type" in rule:
        _require(type(value) in _TYPES[rule["type"]], field)
    if "const" in rule:
        _require(value == rule["const"], field)
    if "enum" in rule:
        _require(value in rule["enum"], field)
    if isinstance(value, dict):
        for key in rule.get("required", []):
            _require(key in value, f"{field}.{key}")
        for key, item in value.items():
            sub = rule["properties"].get(key) if "properties" in rule else None
            if sub is None:
                sub = rule["additionalProperties"]
                _require(sub and key.strip(), field + ".unknown")
                _validate(item, sub, field + ".*")
            else:
                _validate(item, sub, f"{field}.{key}")
    elif isinstance(value, list):
        _require(rule.get("minItems", 0) <= len(value) <= rule.get("maxItems", math.inf), field)
        for i, item in enumerate(value):
            sub = rule["items"] if "items" in rule else rule["prefixItems"][i]
            _validate(item, sub, f"{field}[{i}]")
    elif isinstance(value, str):
        _require(value.strip() and "\0" not in value and len(value) <= rule.get("maxLength", math.inf)
                 and re.search(rule.get("pattern", "."), value), field)
    elif type(value) in (int, float):
        _require(-sys.float_info.max <= value <= sys.float_info.max
                 and rule.get("minimum", -math.inf) <= value <= rule.get("maximum", math.inf)
                 and rule.get("exclusiveMinimum", -math.inf) < value < rule.get("exclusiveMaximum", math.inf), field)


def validate_job(job):
    _validate(job, _SCHEMA, "job")
    ids = {}
    for group in ("cameras", "references", "regions", "controls", "contact_pairs"):
        key = "id" if group in ("cameras", "references") else "name"
        ids[group] = set()
        for i, item in enumerate(job.get(group, [])):
            name = item[key]
            _require(name == name.strip() and name not in ids[group], f"{group}[{i}].{key}")
            ids[group].add(name)
    frame = job["frame"]
    lo, hi = frame["expected_height_m"]
    _require(lo <= hi and hi > 0, "frame.expected_height_m")
    bounds = frame.get("expected_bounds_m")
    if bounds:
        _require(all(a <= b for a, b in zip(bounds["min"], bounds["max"])), "frame.expected_bounds_m")
    for key in ("up_regions", "front_regions"):
        if key in frame:
            _require(len(set(frame[key])) == 2 and set(frame[key]) <= ids["regions"], "frame." + key)
    for i, control in enumerate(job.get("controls", [])):
        _require(control["min"] < control["max"] and
                 control["min"] <= control.get("init", 0) <= control["max"], f"controls[{i}].init")
        if "region" in control:
            _require(control["region"] in ids["regions"], f"controls[{i}].region")
    for i, pair in enumerate(job.get("contact_pairs", [])):
        regions = {pair["region_a"], pair["region_b"]}
        _require(len(regions) == 2 and regions <= ids["regions"], f"contact_pairs[{i}]")
    for names in job.get("morphs", {}).get("allowed_regions", {}).values():
        _require(set(names) <= ids["regions"], "morphs.allowed_regions")
    for i, ref in enumerate(job.get("references", [])):
        _require(ref["camera_id"] in ids["cameras"], f"references[{i}].camera_id")
