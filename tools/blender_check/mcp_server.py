#!/usr/bin/env python3
"""Stdlib-only JSON-RPC 2.0 stdio MCP server for ``tools/blender_check/``.

Exposes three strictly validated tools:
  - ``blender_preflight``  : stdlib GLB integrity & safety check (no Blender)
  - ``blender_check_glb``  : headless Blender ``check_glb.py`` evaluation
  - ``blender_run_loop``   : iterative P1 loop via ``run_loop.py``

Protocol: newline-delimited JSON-RPC 2.0 over stdin/stdout.
All diagnostic logs go strictly to stderr; stdout carries ONLY JSON-RPC messages.
No shell interpolation; all subprocesses use list-form ``subprocess.run``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.blender_check import llm, preflight, run_loop, worker  # noqa: E402

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "blender-check"
SERVER_VERSION = "1.0.0"

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "blender_preflight",
        "description": "Run stdlib-only GLB integrity and safety preflight check without launching Blender.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["glb_path"],
            "properties": {
                "glb_path": {"type": "string", "description": "Path to input .glb file."},
                "job_path": {"type": "string", "description": "Optional path to job.json for resource limits."},
            },
        },
    },
    {
        "name": "blender_check_glb",
        "description": "Run headless CPU-only Blender check_glb.py (preflight always runs first) and return summary JSON.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["glb_path", "job_path", "out_path"],
            "properties": {
                "glb_path": {"type": "string", "description": "Path to input .glb file."},
                "job_path": {"type": "string", "description": "Path to job.json specification."},
                "out_path": {"type": "string", "description": "Path to output report.json."},
                "blender_bin": {"type": "string", "description": "Optional explicit path to Blender executable."},
            },
        },
    },
    {
        "name": "blender_run_loop",
        "description": "Run the iterative blender_check P1 loop (worker + llm + loop) against an OpenAI-compatible endpoint.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["glb_path", "job_path", "endpoint"],
            "properties": {
                "glb_path": {"type": "string", "description": "Path to input .glb file."},
                "job_path": {"type": "string", "description": "Path to job.json specification."},
                "endpoint": {"type": "string", "description": "OpenAI-compatible chat completions URL."},
                "model": {"type": "string", "description": "Optional model name."},
                "transport": {
                    "type": "string",
                    "enum": list(llm.TRANSPORTS),
                    "description": "LLM transport mode: schema, tools, or json_text.",
                },
                "max_turns": {"type": "integer", "description": "Maximum outer loop turns (3..6)."},
                "out_path": {"type": "string", "description": "Optional path to output result JSON."},
                "blender_bin": {"type": "string", "description": "Optional explicit path to Blender executable."},
                "attempts_log": {"type": "string", "description": "Optional JSONL attempts log path."},
            },
        },
    },
]


class InvalidParamsError(ValueError):
    """Raised when tool arguments fail strict validation."""


def _require_str(args: Dict[str, Any], key: str) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise InvalidParamsError(f"Parameter '{key}' must be a non-empty string")
    return val.strip()


def _optional_str(args: Dict[str, Any], key: str) -> Optional[str]:
    val = args.get(key)
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise InvalidParamsError(f"Parameter '{key}' must be a non-empty string when provided")
    return val.strip()


def _check_extra_keys(args: Dict[str, Any], allowed: set[str]) -> None:
    extra = set(args.keys()) - allowed
    if extra:
        raise InvalidParamsError(f"Unexpected parameters: {sorted(extra)}")


def _tool_preflight(args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    _check_extra_keys(args, {"glb_path", "job_path"})
    glb_path = _require_str(args, "glb_path")
    job_path = _optional_str(args, "job_path")
    limits: Optional[Dict[str, Any]] = None
    if job_path is not None:
        try:
            job = json.loads(Path(job_path).read_text(encoding="utf-8"))
            if isinstance(job, dict) and isinstance(job.get("limits"), dict):
                limits = job["limits"]
        except (OSError, json.JSONDecodeError) as exc:
            return {"ok": False, "error": f"Failed reading job_path: {exc}"}, True
    res = preflight.check_glb(glb_path, limits=limits)
    return res, False


def _tool_check_glb(args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    _check_extra_keys(args, {"glb_path", "job_path", "out_path", "blender_bin"})
    glb_path = _require_str(args, "glb_path")
    job_path = _require_str(args, "job_path")
    out_path = _require_str(args, "out_path")
    blender_bin_arg = _optional_str(args, "blender_bin")

    limits: Optional[Dict[str, Any]] = None
    try:
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        if isinstance(job, dict) and isinstance(job.get("limits"), dict):
            limits = job["limits"]
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "exit_code": 2, "error": f"Failed reading job_path: {exc}"}, True

    # Strict GLB preflight BEFORE launching Blender
    pf = preflight.check_glb(glb_path, limits=limits)
    if not pf["ok"]:
        return {"ok": False, "exit_code": 1, "reason": "preflight_rejected", "preflight": pf}, False

    blender_bin = run_loop.find_blender(blender_bin_arg)
    if not blender_bin:
        return {"ok": False, "exit_code": 2, "error": "Blender executable not found"}, True

    check_script = _HERE / "check_glb.py"
    cmd = [
        blender_bin,
        *worker.BLENDER_LAUNCH_FLAGS,
        "--python",
        str(check_script),
        "--",
        "--glb",
        glb_path,
        "--job",
        job_path,
        "--out",
        out_path,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=run_loop.cpu_only_env(),
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "exit_code": 2, "error": f"Blender invocation failed: {exc}"}, True

    summary: Dict[str, Any] = {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "out_path": out_path,
        "preflight_ok": True,
    }
    out_file = Path(out_path)
    if out_file.is_file():
        try:
            report = json.loads(out_file.read_text(encoding="utf-8"))
            if isinstance(report, dict):
                summary["complete"] = report.get("complete")
                summary["valid"] = report.get("valid")
                summary["summary"] = report.get("summary")
                summary["violation_count"] = len(report.get("violations") or [])
        except (OSError, json.JSONDecodeError) as exc:
            summary["report_read_error"] = str(exc)
    if proc.returncode == 2:
        summary["stderr"] = (proc.stderr or "").strip()[-2000:]
    return summary, (proc.returncode == 2)


def _tool_run_loop(args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    allowed = {
        "glb_path",
        "job_path",
        "endpoint",
        "model",
        "transport",
        "max_turns",
        "out_path",
        "blender_bin",
        "attempts_log",
    }
    _check_extra_keys(args, allowed)
    glb_path = _require_str(args, "glb_path")
    job_path = _require_str(args, "job_path")
    endpoint = _require_str(args, "endpoint")
    model = _optional_str(args, "model")
    transport = _optional_str(args, "transport")
    out_path = _optional_str(args, "out_path")
    blender_bin = _optional_str(args, "blender_bin")
    attempts_log = _optional_str(args, "attempts_log")

    if transport is not None and transport not in llm.TRANSPORTS:
        raise InvalidParamsError(f"Parameter 'transport' must be one of {list(llm.TRANSPORTS)}")

    max_turns_raw = args.get("max_turns")
    max_turns: Optional[int] = None
    if max_turns_raw is not None:
        if isinstance(max_turns_raw, bool) or not isinstance(max_turns_raw, int) or not (3 <= max_turns_raw <= 6):
            raise InvalidParamsError("Parameter 'max_turns' must be an integer in 3..6")
        max_turns = max_turns_raw

    # Strict GLB preflight BEFORE spawning subprocess/Blender
    pf = preflight.check_glb(glb_path)
    if not pf["ok"]:
        return {"ok": False, "exit_code": 1, "reason": "preflight_rejected", "preflight": pf}, False

    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if out_path is None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="blender_check_mcp_")
            eff_out = str(Path(tmp_ctx.name) / "result.json")
        else:
            eff_out = out_path

        cmd = [
            sys.executable,
            str(_HERE / "run_loop.py"),
            "--glb",
            glb_path,
            "--job",
            job_path,
            "--out",
            eff_out,
            "--endpoint",
            endpoint,
        ]
        if model is not None:
            cmd.extend(["--model", model])
        if transport is not None:
            cmd.extend(["--transport", transport])
        if max_turns is not None:
            cmd.extend(["--max-turns", str(max_turns)])
        if blender_bin is not None:
            cmd.extend(["--blender", blender_bin])
        if attempts_log is not None:
            cmd.extend(["--attempts-log", attempts_log])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=run_loop.cpu_only_env(),
            timeout=600,
            check=False,
        )
        result_data: Dict[str, Any] = {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
        }
        eff_file = Path(eff_out)
        if eff_file.is_file():
            try:
                parsed = json.loads(eff_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    result_data = parsed
            except (OSError, json.JSONDecodeError) as exc:
                result_data["result_read_error"] = str(exc)
        if out_path is not None:
            result_data["out_path"] = out_path
        if proc.returncode == 2:
            result_data["stderr"] = (proc.stderr or "").strip()[-2000:]
        return result_data, (proc.returncode == 2)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "exit_code": 2, "error": f"run_loop failed: {exc}"}, True
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


_TOOL_HANDLERS = {
    "blender_preflight": _tool_preflight,
    "blender_check_glb": _tool_check_glb,
    "blender_run_loop": _tool_run_loop,
}


def _jsonrpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def handle_message(msg: Any) -> Optional[Dict[str, Any]]:
    """Handle one parsed JSON-RPC 2.0 message. Returns ``None`` for notifications."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        req_id = msg.get("id") if isinstance(msg, dict) else None
        return _jsonrpc_error(req_id, -32600, "Invalid Request")

    method = msg["method"]
    req_id = msg.get("id")
    has_id = "id" in msg
    params = msg.get("params")
    if params is None:
        params = {}

    # Notifications have no id and receive no reply.
    if not has_id or method.startswith("notifications/"):
        return None

    if method == "initialize":
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

    if method == "tools/call":
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'params' must be an object")
        tool_name = params.get("name")
        tool_args = params.get("arguments", {})
        if not isinstance(tool_name, str) or tool_name not in _TOOL_HANDLERS:
            return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}")
        if not isinstance(tool_args, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object")
        try:
            payload, is_error = _TOOL_HANDLERS[tool_name](tool_args)
        except InvalidParamsError as exc:
            return _jsonrpc_error(req_id, -32602, str(exc))
        except Exception as exc:  # noqa: BLE001
            print(f"tool '{tool_name}' error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return _jsonrpc_error(req_id, -32603, f"Internal error: {type(exc).__name__}: {exc}")

        return _jsonrpc_result(
            req_id,
            {
                "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}],
                "isError": bool(is_error),
            },
        )

    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def serve_stdio(in_stream: Any = None, out_stream: Any = None) -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP server on stdio."""
    inp = sys.stdin if in_stream is None else in_stream
    out = sys.stdout if out_stream is None else out_stream
    for raw_line in inp:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            reply = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
        else:
            reply = handle_message(msg)
        if reply is not None:
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
    return 0


def main() -> int:
    # Ensure diagnostic env marker does not leak GPU into child processes
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
