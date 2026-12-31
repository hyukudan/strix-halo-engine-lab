#!/usr/bin/env python3
"""Model-agnostic 3-transport LLM client for ``tools/blender_check/``.

Implements Section 3 of the Opus blender_check review:
  - Three transports behind one operation format:
      1. ``schema``    : ``response_format: {"type": "json_schema", ...}``, NO ``tools``
      2. ``tools``     : one tool per op, NO ``strict``, NO ``tool_choice``, NO ``response_format``
      3. ``json_text`` : single user string message (stateless, works with Nano-95B)
  - Runtime schema generator from job controls using ONLY server-allowed keywords
    (``anyOf``, ``const``, ``enum``, ``additionalProperties``, ``type``,
     ``required``, ``properties``, ``items``, ``minItems``, ``maxItems``).
    NO ``minimum``, ``maximum``, ``pattern``, or ``oneOf``!
  - Strict validator rejecting unknown ops, duplicate controls, out-of-enum steps,
    extra fields, invalid types, and truncated ``finish_reason == "length"`` replies.
  - At most 1 repair attempt containing only error code, path, and allowed values
    (never repairs truncated ``length`` replies).
  - Compact ``< 1.5 KB`` feedback formatter with NO vertex/face indices, top-3
    worst failures, ``terms: [best, candidate]``, and ``sensitivity`` hints.

Pure Python stdlib only. No Blender or GPU required.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

TRANSPORTS: Tuple[str, ...] = ("schema", "tools", "json_text")
DEFAULT_STEP_ENUM: Tuple[int, ...] = (-8, -4, -2, -1, 1, 2, 4, 8)
DEFAULT_EFFORT_ENUM: Tuple[str, ...] = ("low", "medium", "high")
DEFAULT_FINISH_REASONS: Tuple[str, ...] = ("target_met", "no_further_gain", "needs_human")
ALLOWED_SCHEMA_KEYWORDS = frozenset(
    {
        "anyOf",
        "const",
        "enum",
        "additionalProperties",
        "type",
        "required",
        "properties",
        "items",
        "minItems",
        "maxItems",
    }
)
FORBIDDEN_SCHEMA_KEYWORDS = frozenset({"minimum", "maximum", "pattern", "oneOf", "strict"})
MAX_FEEDBACK_BYTES = 1536  # strictly < 1.5 KB

_FORBIDDEN_INDEX_KEYS = frozenset(
    {
        "verts",
        "vertices",
        "vertex_indices",
        "vert_indices",
        "vert_idx",
        "faces",
        "face_indices",
        "face_idx",
        "tris",
        "triangles",
        "triangle_indices",
        "indices",
        "edge_indices",
    }
)


# ---------------------------------------------------------------------------
# Runtime schema generator
# ---------------------------------------------------------------------------


def build_op_schema(
    controls: Sequence[str],
    goals: Sequence[str],
    *,
    checks: Sequence[str] = ("topology", "contact", "normals", "uv", "outline", "landmarks"),
    regions: Sequence[str] = ("face", "eyes", "eyelid_L", "eyelid_R", "mouth", "jaw"),
    morphs: Optional[Sequence[str]] = None,
    step_enum: Sequence[int] = DEFAULT_STEP_ENUM,
    effort_enum: Sequence[str] = DEFAULT_EFFORT_ENUM,
    finish_reasons: Sequence[str] = DEFAULT_FINISH_REASONS,
    max_edits: int = 8,
) -> Dict[str, Any]:
    """Generate the runtime JSON schema for all 4 operations from job controls.

    Uses ONLY server-allowed keywords (``anyOf``, ``const``, ``enum``,
    ``additionalProperties``, ``type``, ``required``, ``properties``, ``items``,
    ``minItems``, ``maxItems``). Never emits ``minimum``, ``maximum``,
    ``pattern``, or ``oneOf``.
    """
    ctrl_list = list(controls)
    goal_list = list(goals)
    check_list = list(checks)
    region_list = list(regions)
    steps_list = [int(s) for s in step_enum]
    efforts_list = list(effort_enum)
    reasons_list = list(finish_reasons)

    inspect_props: Dict[str, Any] = {
        "op": {"const": "inspect"},
        "check": {"enum": check_list},
        "region": {"enum": region_list},
    }
    if morphs:
        inspect_props["morph"] = {"enum": list(morphs)}

    variants: List[Dict[str, Any]] = [
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["op", "edits"],
            "properties": {
                "op": {"const": "step_controls"},
                "edits": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": int(max_edits),
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["control", "step"],
                        "properties": {
                            "control": {"enum": ctrl_list},
                            "step": {"enum": steps_list},
                        },
                    },
                },
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["op", "controls", "goal"],
            "properties": {
                "op": {"const": "optimize"},
                "controls": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": int(max_edits),
                    "items": {"enum": ctrl_list},
                },
                "goal": {"enum": goal_list},
                "effort": {"enum": efforts_list},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["op", "check", "region"],
            "properties": inspect_props,
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["op", "reason"],
            "properties": {
                "op": {"const": "finish"},
                "reason": {"enum": reasons_list},
            },
        },
    ]
    return {"anyOf": variants}


def build_tools_schema(
    controls: Sequence[str],
    goals: Sequence[str],
    *,
    checks: Sequence[str] = ("topology", "contact", "normals", "uv", "outline", "landmarks"),
    regions: Sequence[str] = ("face", "eyes", "eyelid_L", "eyelid_R", "mouth", "jaw"),
    morphs: Optional[Sequence[str]] = None,
    step_enum: Sequence[int] = DEFAULT_STEP_ENUM,
    effort_enum: Sequence[str] = DEFAULT_EFFORT_ENUM,
    finish_reasons: Sequence[str] = DEFAULT_FINISH_REASONS,
    max_edits: int = 8,
) -> List[Dict[str, Any]]:
    """Build OpenAI-style function tools list WITHOUT ``strict`` or ``tool_choice``."""
    op_schema = build_op_schema(
        controls,
        goals,
        checks=checks,
        regions=regions,
        morphs=morphs,
        step_enum=step_enum,
        effort_enum=effort_enum,
        finish_reasons=finish_reasons,
        max_edits=max_edits,
    )
    tools: List[Dict[str, Any]] = []
    descriptions = {
        "step_controls": "Apply discrete integer steps to up to 8 controls.",
        "optimize": "Run bounded inner numeric search over up to 8 controls toward a goal.",
        "inspect": "Inspect a bounded slice of one failure without changing state.",
        "finish": "Request fresh-process certification and stop the loop.",
    }
    for variant in op_schema["anyOf"]:
        op_name = variant["properties"]["op"]["const"]
        params = {
            "type": "object",
            "additionalProperties": False,
            "required": [k for k in variant["required"] if k != "op"],
            "properties": {k: v for k, v in variant["properties"].items() if k != "op"},
        }
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": op_name,
                    "description": descriptions.get(op_name, ""),
                    "parameters": params,
                },
            }
        )
    return tools


# ---------------------------------------------------------------------------
# Strict operation validator
# ---------------------------------------------------------------------------


def _val_err(
    code: str,
    path: str,
    msg: str,
    allowed: Any = None,
) -> Tuple[bool, None, Dict[str, Any]]:
    err: Dict[str, Any] = {"code": code, "path": path, "msg": msg}
    if allowed is not None:
        err["allowed"] = allowed
    return False, None, err


def validate_operation(
    obj: Any,
    *,
    controls: Sequence[str],
    goals: Sequence[str],
    checks: Sequence[str] = ("topology", "contact", "normals", "uv", "outline", "landmarks"),
    regions: Sequence[str] = ("face", "eyes", "eyelid_L", "eyelid_R", "mouth", "jaw"),
    morphs: Optional[Sequence[str]] = None,
    step_enum: Sequence[int] = DEFAULT_STEP_ENUM,
    effort_enum: Sequence[str] = DEFAULT_EFFORT_ENUM,
    finish_reasons: Sequence[str] = DEFAULT_FINISH_REASONS,
    max_edits: int = 8,
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Strictly validate one normalized operation object across all 3 transports."""
    if not isinstance(obj, dict):
        return _val_err("not_object", "$", "Operation must be a JSON object")

    op = obj.get("op")
    allowed_ops = ["step_controls", "optimize", "inspect", "finish"]
    if not isinstance(op, str) or op not in allowed_ops:
        return _val_err("unknown_op", "$.op", f"Unknown op {op!r}", allowed_ops)

    ctrl_set = set(controls)
    step_set = set(int(s) for s in step_enum)
    goal_set = set(goals)
    check_set = set(checks)
    region_set = set(regions)
    effort_set = set(effort_enum)
    reason_set = set(finish_reasons)
    morph_set = set(morphs) if morphs else None

    if op == "step_controls":
        extra = set(obj.keys()) - {"op", "edits"}
        if extra:
            return _val_err("extra_fields", "$", f"Unexpected fields: {sorted(extra)}", ["op", "edits"])
        edits = obj.get("edits")
        if not isinstance(edits, list) or not (1 <= len(edits) <= max_edits):
            return _val_err(
                "invalid_edits", "$.edits", f"'edits' must be a list of 1..{max_edits} items"
            )
        seen: set[str] = set()
        norm_edits: List[Dict[str, Any]] = []
        for idx, item in enumerate(edits):
            p = f"$.edits[{idx}]"
            if not isinstance(item, dict):
                return _val_err("invalid_edit", p, "Each edit must be an object")
            extra_i = set(item.keys()) - {"control", "step"}
            if extra_i:
                return _val_err("extra_fields", p, f"Unexpected fields: {sorted(extra_i)}", ["control", "step"])
            ctrl = item.get("control")
            step = item.get("step")
            if not isinstance(ctrl, str) or ctrl not in ctrl_set:
                return _val_err("unknown_control", f"{p}.control", f"Unknown control {ctrl!r}", list(controls))
            if ctrl in seen:
                return _val_err("duplicate_control", f"{p}.control", f"Duplicate control {ctrl!r}")
            seen.add(ctrl)
            if isinstance(step, bool) or not isinstance(step, int) or step not in step_set:
                return _val_err("invalid_step", f"{p}.step", f"Step {step!r} not in allowed enum", sorted(step_set))
            norm_edits.append({"control": ctrl, "step": step})
        return True, {"op": "step_controls", "edits": norm_edits}, None

    if op == "optimize":
        extra = set(obj.keys()) - {"op", "controls", "goal", "effort"}
        if extra:
            return _val_err(
                "extra_fields", "$", f"Unexpected fields: {sorted(extra)}",
                ["op", "controls", "goal", "effort"],
            )
        ctrls = obj.get("controls")
        if not isinstance(ctrls, list) or not (1 <= len(ctrls) <= max_edits):
            return _val_err(
                "invalid_controls", "$.controls", f"'controls' must be a list of 1..{max_edits} items"
            )
        seen_c: set[str] = set()
        norm_ctrls: List[str] = []
        for idx, c in enumerate(ctrls):
            if not isinstance(c, str) or c not in ctrl_set:
                return _val_err("unknown_control", f"$.controls[{idx}]", f"Unknown control {c!r}", list(controls))
            if c in seen_c:
                return _val_err("duplicate_control", f"$.controls[{idx}]", f"Duplicate control {c!r}")
            seen_c.add(c)
            norm_ctrls.append(c)
        goal = obj.get("goal")
        if not isinstance(goal, str) or goal not in goal_set:
            return _val_err("unknown_goal", "$.goal", f"Unknown goal {goal!r}", list(goals))
        norm: Dict[str, Any] = {"op": "optimize", "controls": norm_ctrls, "goal": goal}
        if "effort" in obj and obj["effort"] is not None:
            eff = obj["effort"]
            if not isinstance(eff, str) or eff not in effort_set:
                return _val_err("invalid_effort", "$.effort", f"Unknown effort {eff!r}", list(effort_enum))
            norm["effort"] = eff
        return True, norm, None

    if op == "inspect":
        allowed_keys = {"op", "check", "region", "morph"}
        extra = set(obj.keys()) - allowed_keys
        if extra:
            return _val_err("extra_fields", "$", f"Unexpected fields: {sorted(extra)}", sorted(allowed_keys))
        check = obj.get("check")
        if not isinstance(check, str) or check not in check_set:
            return _val_err("unknown_check", "$.check", f"Unknown check {check!r}", list(checks))
        region = obj.get("region")
        if not isinstance(region, str) or region not in region_set:
            return _val_err("unknown_region", "$.region", f"Unknown region {region!r}", list(regions))
        norm_i: Dict[str, Any] = {"op": "inspect", "check": check, "region": region}
        if "morph" in obj and obj["morph"] is not None:
            morph = obj["morph"]
            if not isinstance(morph, str):
                return _val_err("invalid_morph", "$.morph", "morph must be a string")
            if morph_set is not None and morph not in morph_set:
                return _val_err("unknown_morph", "$.morph", f"Unknown morph {morph!r}", list(morphs or []))
            norm_i["morph"] = morph
        return True, norm_i, None

    # finish
    extra = set(obj.keys()) - {"op", "reason"}
    if extra:
        return _val_err("extra_fields", "$", f"Unexpected fields: {sorted(extra)}", ["op", "reason"])
    reason = obj.get("reason")
    if not isinstance(reason, str) or reason not in reason_set:
        return _val_err("unknown_reason", "$.reason", f"Unknown reason {reason!r}", list(finish_reasons))
    return True, {"op": "finish", "reason": reason}, None


# ---------------------------------------------------------------------------
# Compact feedback formatter (< 1.5 KB, NO vertex/face indices)
# ---------------------------------------------------------------------------


def _scrub_indices(value: Any) -> Any:
    """Recursively drop vertex/face index lists and forbidden keys."""
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            kl = str(k).lower()
            if kl in _FORBIDDEN_INDEX_KEYS or kl.endswith(("_idx", "_indices")):
                continue
            out[k] = _scrub_indices(v)
        return out
    if isinstance(value, list):
        return [_scrub_indices(item) for item in value]
    if isinstance(value, str):
        # Scrub explicit "vert 123" / "face 456" index tokens if accidentally present
        return re.sub(r"\b(vert(?:ex|ices)?|face|tri(?:angle)?)\s*#?\d+\b", r"\1", value, flags=re.I)
    return value


def checker_category(item: Dict[str, Any]) -> str:
    code = str(item.get("code", ""))
    if code in ("boundary_edges", "non_manifold_edges", "degenerate_tri"):
        return "topology"
    if code in ("inverted_shell", "winding_conflict", "normal_mismatch"):
        return "normals"
    if code in ("axis_up_mismatch", "axis_forward_mismatch", "scale_out_of_range"):
        return "frame"
    for prefix in ("contact", "uv", "morph", "outline", "landmark"):
        if code.startswith(prefix):
            return "landmarks" if prefix == "landmark" else prefix
    return item.get("check") or code


def _failure_severity(item: Dict[str, Any]) -> float:
    """Relative distance beyond the allowed interval, in units of one for zero limits."""
    def number(x: Any) -> bool:
        return type(x) in (float, int) and abs(x) <= sys.float_info.max

    measured = item.get("measured", item.get("depth_mm", item.get("error_px")))
    limit = item.get("limit", item.get("limit_mm", item.get("limit_px")))
    if number(measured):
        if isinstance(limit, list) and len(limit) == 2 and all(map(number, limit)):
            bound = min(max(measured, limit[0]), limit[1])
            return abs(measured - bound) / (abs(bound) or 1)
        if number(limit):
            delta = measured - limit
            # Frame and silhouette checks emit minimums without a direction tag.
            if item.get("direction") == "min" or item.get("code") in (
                "inverted_shell", "silhouette_iou", "axis_up_mismatch", "axis_forward_mismatch", "axis_dot",
            ):
                delta = -delta
            return max(0, delta) / (abs(limit) or 1)
    for key in ("normalized_excess", "excess", "severity", "depth_mm", "error_px", "count"):
        if number(item.get(key)):
            return float(item[key])
    return 0.0


def format_feedback(
    *,
    turn: int,
    decision: str,
    state_label: str,
    failures: Optional[Sequence[Dict[str, Any]]] = None,
    score_best: Optional[float] = None,
    score_candidate: Optional[float] = None,
    min_gain: float = 0.01,
    terms: Optional[Dict[str, Sequence[float]]] = None,
    controls: Optional[Dict[str, Dict[str, float]]] = None,
    sensitivity: Optional[Dict[str, Any]] = None,
    turns_left: int = 0,
    max_bytes: int = MAX_FEEDBACK_BYTES,
    retained: Optional[float] = None,
    edits: Optional[List[Dict[str, Any]]] = None,
    rejection_codes: Sequence[str] = (),
) -> str:
    """Format compact feedback JSON strictly under ``max_bytes`` (default < 1.5 KB).

    Guarantees:
      - Zero vertex/face index fields or tokens.
      - At most 3 worst failures in ``why``.
      - ``terms`` are ``[best, candidate]`` pairs.
      - ``sensitivity`` contains concise per-control direction hints.
    """
    why_clean: List[Dict[str, Any]] = []
    if failures:
        scrubbed = [_scrub_indices(dict(f)) for f in failures if isinstance(f, dict)]
        scrubbed.sort(key=_failure_severity, reverse=True)
        why_clean = scrubbed[:3]
        for failure in why_clean:
            failure["check"] = checker_category(failure)
            if failure["check"] == "contact" and failure.get("region"):
                failure["pair"] = failure["region"]
            if isinstance(failure.get("msg"), str):
                failure["msg"] = failure["msg"][:96]

    sens_compact: Dict[str, str] = {}
    if isinstance(sensitivity, dict):
        for k, v in list(sensitivity.items())[:8]:
            if isinstance(v, dict):
                sens_compact[str(k)] = str(v.get("hint", "flat"))[:60]
            else:
                sens_compact[str(k)] = str(v)[:60]

    terms_compact: Dict[str, List[float]] = {}
    if isinstance(terms, dict):
        for k, pair in list(terms.items())[:8]:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                terms_compact[str(k)] = [round(float(pair[0]), 4), round(float(pair[1]), 4)]

    controls_compact: Dict[str, Dict[str, float]] = {}
    if isinstance(controls, dict):
        for k, info in list(controls.items())[:12]:
            if isinstance(info, dict):
                controls_compact[str(k)] = {
                    "step": info.get("step"),
                    "now": round(float(info.get("now", 0.0)), 4),
                    "min": round(float(info.get("min", 0.0)), 4),
                    "max": round(float(info.get("max", 0.0)), 4),
                }

    doc: Dict[str, Any] = {
        "turn": int(turn),
        "decision": str(decision),
        "state": str(state_label)[:80],
        "why": why_clean,
        "edits": _scrub_indices(edits or []),
        "rejection_codes": list(rejection_codes),
        "score": {
            "retained": score_best if retained is None else retained,
            "best": float(score_best) if score_best is not None else None,
            "candidate": float(score_candidate) if score_candidate is not None else None,
            "min_gain": round(float(min_gain), 4),
        },
        "terms": terms_compact,
        "controls": controls_compact,
        "sensitivity": sens_compact,
        "turns_left": int(turns_left),
    }

    encoded = json.dumps(doc, separators=(",", ":"))
    if len(encoded.encode("utf-8")) < max_bytes:
        return encoded

    # Progressive trimming to guarantee < max_bytes
    for key in ("controls", "why", "sensitivity", "terms", "edits", "rejection_codes"):
        while len(encoded.encode("utf-8")) >= max_bytes and isinstance(doc.get(key), dict) and doc[key]:
            last_k = next(reversed(doc[key]))
            doc[key].pop(last_k, None)
            encoded = json.dumps(doc, separators=(",", ":"))
        while len(encoded.encode("utf-8")) >= max_bytes and isinstance(doc.get(key), list) and doc[key]:
            # First shorten string values inside failures before dropping items
            doc[key].pop()
            encoded = json.dumps(doc, separators=(",", ":"))

    if len(encoded.encode("utf-8")) >= max_bytes:
        minimal = {
            "turn": int(turn),
            "decision": str(decision)[:24],
            "state": str(state_label)[:40],
            "why": [],
            "turns_left": int(turns_left),
        }
        encoded = json.dumps(minimal, separators=(",", ":"))
    return encoded


def build_stateless_prompt(
    *,
    controls: Sequence[str],
    goals: Sequence[str],
    feedback_json: str,
    recent_attempts: Sequence[Dict[str, Any]],
    step_enum: Sequence[int] = DEFAULT_STEP_ENUM,
    job_summary: str = "",
) -> str:
    """Rebuild the full single-message stateless prompt for this turn."""
    attempts_slice = list(recent_attempts)[-3:]
    lines = [
        "You are a 3D mesh repair controller. Return EXACTLY ONE JSON operation.",
        "Rules: terms are [pre-edit best, candidate]; lower score is better; no free-form Python.",
        f"Controls: {json.dumps(list(controls))}",
        f"Goals: {json.dumps(list(goals))}",
        f"Step enum: {json.dumps(list(step_enum))}",
        "Allowed ops:",
        '- {"op":"step_controls","edits":[{"control":"<name>","step":<int>}]}',
        '- {"op":"optimize","controls":["<name>"],"goal":"<goal>","effort":"low|medium|high"}',
        '- {"op":"inspect","check":"<check>","region":"<region>","morph":"<optional>"}',
        '- {"op":"finish","reason":"target_met|no_further_gain|needs_human"}',
    ]
    if job_summary:
        lines.append(f"Job: {job_summary}")
    lines.append(f"Current feedback: {feedback_json}")
    if attempts_slice:
        lines.append(f"Last {len(attempts_slice)} attempts: {json.dumps(attempts_slice, separators=(',', ':'))}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM Client (3 transports + capability probe + 1 repair attempt)
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
        raw = re.sub(r"\s*```$", "", raw)
        raw = raw.strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, None
        return None, "Response JSON is not an object"
    except (ValueError, RecursionError) as exc:
        return None, f"Invalid JSON: {exc}"


@dataclass
class LLMDecision:
    """Result of one ``LLMClient.decide()`` turn."""

    ok: bool
    op: Optional[Dict[str, Any]]
    error: Optional[Dict[str, Any]]
    mode: str
    model: str
    raw_reply: str
    tokens: Dict[str, int]
    latency_ms: float
    repaired: bool = False
    ignored_tool_calls: List[Dict[str, Any]] = field(default_factory=list)


class _OriginError(ValueError):
    """Endpoint or credential configuration cannot be repaired by the model."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP 3xx redirects so Authorization headers cannot be forwarded."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
MAX_RESPONSE_BYTES = 1024 * 1024


def _origin(url: str) -> tuple:
    parts = urllib.parse.urlsplit(url)
    if (parts.scheme not in ("http", "https") or not parts.hostname
            or parts.username is not None or parts.query or parts.fragment
            or any(c in url for c in ("?", "#", chr(92))) or "%" in parts.netloc
            or not parts.netloc.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in url)):
        raise _OriginError("Invalid inference endpoint")
    port = parts.port
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    if parts.netloc.lower() != host + (f":{port}" if port is not None else ""):
        raise _OriginError("Ambiguous inference authority")
    return parts.scheme, parts.hostname, port if port is not None else (443 if parts.scheme == "https" else 80)


def _endpoint(base: str, resource: str) -> str:
    _origin(base)
    parts = urllib.parse.urlsplit(base)
    url = parts.path.rstrip("/").removesuffix("/chat/completions")
    while url.endswith("/v1"):
        url = url[:-3]
    return f"{parts.scheme}://{parts.netloc}{url}/v1/{resource}"


def _read_response(resp: Any) -> Any:
    data = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError("Inference response too large")
    return json.loads(data.decode("utf-8"))


def probe_capabilities(base_url: str, timeout_s: float = 5.0) -> Dict[str, Any]:
    """Query ``GET /v1/capabilities`` on an inference server (best-effort)."""
    try:
        req = urllib.request.Request(_endpoint(base_url, "capabilities"), method="GET")
        with _NO_REDIRECT_OPENER.open(req, timeout=timeout_s) as resp:
            result = _read_response(resp)
            return result if isinstance(result, dict) else {"error": "Invalid capabilities"}
    except (ValueError, RecursionError, OSError) as exc:
        return {"error": str(exc)}


@dataclass
class LLMClient:
    """Model-agnostic 3-transport client behind one operation validator."""

    mode: str
    model: str
    controls: Sequence[str]
    goals: Sequence[str]
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    transport_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    timeout_s: float = 60.0
    checks: Sequence[str] = ("topology", "contact", "normals", "uv", "outline", "landmarks")
    regions: Sequence[str] = ("face", "eyes", "eyelid_L", "eyelid_R", "mouth", "jaw")
    morphs: Optional[Sequence[str]] = None
    step_enum: Sequence[int] = DEFAULT_STEP_ENUM
    effort_enum: Sequence[str] = DEFAULT_EFFORT_ENUM
    finish_reasons: Sequence[str] = DEFAULT_FINISH_REASONS
    max_edits: int = 8
    approved_origin: Optional[str] = None
    before_request: Optional[Callable[[], float]] = None

    def __post_init__(self) -> None:
        if self.mode not in TRANSPORTS:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected one of {TRANSPORTS}")
        if self.transport_fn is None and not self.base_url:
            raise ValueError("Provide either transport_fn or base_url")

    def _build_payload(self, prompt: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.mode == "schema":
            schema = build_op_schema(
                self.controls,
                self.goals,
                checks=self.checks,
                regions=self.regions,
                morphs=self.morphs,
                step_enum=self.step_enum,
                effort_enum=self.effort_enum,
                finish_reasons=self.finish_reasons,
                max_edits=self.max_edits,
            )
            # Never combine tools and response_format.
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "blender_op", "schema": schema},
            }
        elif self.mode == "tools":
            # Never set strict, tool_choice, or parallel_tool_calls.
            payload["tools"] = build_tools_schema(
                self.controls,
                self.goals,
                checks=self.checks,
                regions=self.regions,
                morphs=self.morphs,
                step_enum=self.step_enum,
                effort_enum=self.effort_enum,
                finish_reasons=self.finish_reasons,
                max_edits=self.max_edits,
            )
        # json_text sends exactly one user string message with no tools/response_format.
        return payload

    def _call_backend(self, payload: Dict[str, Any], *, timeout: Optional[float] = None) -> Dict[str, Any]:
        timeout = self.timeout_s if timeout is None else timeout
        if self.before_request:
            timeout = min(timeout, self.before_request())
        if self.transport_fn is not None:
            return self.transport_fn(payload)
        assert self.base_url is not None
        url = _endpoint(self.base_url, "chat/completions")
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            approved = self.approved_origin or os.environ.get("STRIX_BLENDER_API_KEY_ORIGIN")
            if (not approved or _origin(approved) != _origin(url)
                    or urllib.parse.urlsplit(approved).path not in ("", "/")):
                raise _OriginError("Bearer token requires an exact approved origin")
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
            return _read_response(resp)

    def _parse_response(
        self,
        resp: Dict[str, Any],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], str, Dict[str, int], List[Dict[str, Any]], bool]:
        """Parse one chat completion reply into ``(candidate_op, err, raw, tokens, ignored, truncated)``."""
        tokens = {"prompt": 0, "completion": 0, "total": 0}

        def malformed(path: str):
            return None, {"code": "invalid_envelope", "path": path}, "", tokens, [], False

        if not isinstance(resp, dict) or resp.get("error") is not None:
            return malformed("$")
        usage = resp.get("usage")
        if usage is not None and not isinstance(usage, dict):
            return malformed("$.usage")
        for key in tokens:
            count = (usage or {}).get(key + "_tokens")
            if count is not None:
                if type(count) is not int or not 0 <= count < 2**63:
                    return malformed("$.usage." + key + "_tokens")
                tokens[key] = count
        choices = resp.get("choices")
        if not isinstance(choices, list) or not choices:
            return None, {"code": "empty_choices", "path": "$.choices", "msg": "No choices in response"}, "", tokens, [], False
        if len(choices) != 1:
            return malformed("$.choices")
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            return malformed("$.choices[0]")
        finish_reason = choice.get("finish_reason")
        if finish_reason not in (None, "stop", "length", "tool_calls"):
            return malformed("$.choices[0].finish_reason")
        message = choice["message"]
        if message.get("role", "assistant") != "assistant" or message.get("refusal"):
            return malformed("$.message")
        content = message.get("content")
        tool_calls = message.get("tool_calls")
        if content is not None and not isinstance(content, str):
            return malformed("$.message.content")
        if tool_calls is not None and (not isinstance(tool_calls, list)
                                       or any(not isinstance(call, dict) for call in tool_calls)):
            return malformed("$.message.tool_calls")
        content = content or ""
        raw_reply = json.dumps(tool_calls) if (self.mode == "tools" and tool_calls) else str(content)

        if finish_reason == "tool_calls" and not tool_calls:
            return malformed("$.message.tool_calls")
        if tool_calls and self.mode != "tools":
            return malformed("$.message.tool_calls")
        if finish_reason == "length":
            return (
                None,
                {"code": "truncated_length", "path": "$.finish_reason", "msg": "Reply truncated (finish_reason=length); discarded"},
                raw_reply,
                tokens,
                [],
                True,
            )

        ignored: List[Dict[str, Any]] = []
        if self.mode == "tools":
            if not isinstance(tool_calls, list) or not tool_calls:
                # Fallback if model emitted JSON text instead of tool_calls
                if isinstance(content, str) and content.strip():
                    obj, jerr = _extract_json_object(content)
                    if obj is not None:
                        return obj, None, raw_reply, tokens, [], False
                    return None, {"code": "bad_json", "path": "$", "msg": jerr or "No tool call"}, raw_reply, tokens, [], False
                return None, {"code": "no_tool_call", "path": "$.tool_calls", "msg": "No tool call returned"}, raw_reply, tokens, [], False
            first = tool_calls[0]
            if len(tool_calls) > 1:
                ignored = list(tool_calls[1:])
            fn = first.get("function") if isinstance(first, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                return None, {"code": "bad_tool_call", "path": "$.tool_calls[0]", "msg": "Malformed tool_call"}, raw_reply, tokens, ignored, False
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                args_obj, jerr = _extract_json_object(raw_args)
                if args_obj is None:
                    return None, {"code": "bad_tool_args", "path": "$.tool_calls[0].arguments", "msg": jerr or "Bad args JSON"}, raw_reply, tokens, ignored, False
            elif isinstance(raw_args, dict):
                args_obj = dict(raw_args)
            else:
                return None, {"code": "bad_tool_args", "path": "$.tool_calls[0].arguments", "msg": "Arguments must be object or JSON string"}, raw_reply, tokens, ignored, False
            if "op" in args_obj:
                return None, {"code": "op_override", "path": "$.tool_calls[0].arguments.op"}, raw_reply, tokens, ignored, False
            candidate = {"op": fn["name"], **args_obj}
            return candidate, None, raw_reply, tokens, ignored, False

        # schema or json_text
        if not isinstance(content, str) or not content.strip():
            return None, {"code": "empty_content", "path": "$.message.content", "msg": "Empty reply content"}, raw_reply, tokens, [], False
        obj, jerr = _extract_json_object(content)
        if obj is None:
            return None, {"code": "bad_json", "path": "$", "msg": jerr or "Invalid JSON"}, raw_reply, tokens, [], False
        return obj, None, raw_reply, tokens, [], False

    def _validate(self, obj: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        return validate_operation(
            obj,
            controls=self.controls,
            goals=self.goals,
            checks=self.checks,
            regions=self.regions,
            morphs=self.morphs,
            step_enum=self.step_enum,
            effort_enum=self.effort_enum,
            finish_reasons=self.finish_reasons,
            max_edits=self.max_edits,
        )

    def decide(self, prompt: str) -> LLMDecision:
        """Send one stateless turn, validate strictly, and allow at most 1 repair attempt."""
        t0 = time.perf_counter()
        deadline = time.monotonic() + self.timeout_s
        total = {"prompt": 0, "completion": 0, "total": 0}
        for repair in (False, True):
            try:
                payload = self._build_payload(prompt)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Inference deadline expired")
                resp = self._call_backend(payload, timeout=remaining)
                if time.monotonic() >= deadline:
                    raise TimeoutError("Inference deadline expired")
                candidate, error, raw, tokens, ignored, truncated = self._parse_response(resp)
                for key in total:
                    total[key] += tokens[key]
                if candidate is not None:
                    _, candidate, error = self._validate(candidate)
            except _OriginError as exc:
                candidate, raw, ignored = None, "", []
                error = {"code": "unapproved_origin", "path": "$", "msg": str(exc)}
                break
            except (ValueError, TypeError, RecursionError, OverflowError):
                candidate, raw, ignored, truncated = None, "", [], False
                error = {"code": "invalid_response", "path": "$"}
            if error is None or repair or truncated:
                break
            info = {key: error.get(key) for key in ("code", "path", "allowed")}
            prompt += ("\n\nPrevious reply was rejected. Fix ONLY this error and return one valid operation:\n"
                       + json.dumps(info, separators=(",", ":")))
        return LLMDecision(
            ok=error is None and candidate is not None, op=candidate, error=error,
            mode=self.mode, model=self.model, raw_reply=raw, tokens=total,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            repaired=repair, ignored_tool_calls=ignored,
        )
