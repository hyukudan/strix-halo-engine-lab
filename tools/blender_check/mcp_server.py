#!/usr/bin/env python3
"""Trusted local Blender diagnostics over newline-delimited MCP stdio."""

from __future__ import annotations

import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path, PureWindowsPath
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent.parent))

from tools.blender_check import preflight, run_loop, worker  # noqa: E402

PROTOCOL_VERSION = "2024-11-05"
MAX_FRAME = 1 << 20
MAX_DEPTH = 64
MAX_REPORT = 16 << 20
TIMEOUT = 180
_SCHEMA = json.loads((_HERE / "job.schema.json").read_text(encoding="utf-8"))
_ROOT = os.environ.get("STRIX_BLENDER_JOB_ROOT", "")
_BIN = os.environ.get("STRIX_BLENDER_BIN", "")


def _definition(name, description, required, optional=()):
    return {"name": name, "description": description, "inputSchema": {
        "type": "object", "additionalProperties": False, "required": required,
        "properties": {k: {"type": "string", "pattern": r"\S", "maxLength": 4096}
                       for k in (*required, *optional)},
    }}


TOOL_DEFINITIONS = [
    _definition("blender_preflight", "Check GLB integrity and optionally validate a job.",
                ["glb_path"], ["job_path"]),
    _definition("blender_validate_job", "Validate a local version 1.0 job without Blender.", ["job_path"]),
    _definition("blender_check_glb", "Run a trusted local CPU diagnostic and publish a JSON report.",
                ["glb_path", "job_path", "out_path"]),
]
_SCHEMAS = {t["name"]: t["inputSchema"] for t in TOOL_DEFINITIONS}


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


def _local(raw):
    _require(len(raw) <= 4096, "path too long")
    win = PureWindowsPath(raw)
    path = Path(raw)
    _require(raw and not raw.replace("\\", "/").startswith("//")
             and not (win.anchor and not path.is_absolute())
             and (os.name == "nt" or "\\" not in raw), "local path required")
    parts = path.parts[1:] if path.anchor else path.parts
    for part in parts:
        _require(part != ".." and not part.endswith((" ", "."))
                 and not re.search(r'[:*?"<>|\x00-\x1f]', part)
                 and not re.fullmatch(r"(?i)(con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[0-9\u00b9\u00b2\u00b3])",
                                      part.split(".")[0].rstrip()), "unsafe path")
    return path


def _inspect(path):
    # Walk from the volume down, refusing links before touching their targets.
    if os.name == "nt":
        import ctypes
        _require(ctypes.windll.kernel32.GetDriveTypeW(path.anchor) in (2, 3, 6), "local drive required")
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            _require(part == path, "missing parent")
            return None
        _require(not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 1024,
                 "links forbidden")
        if part != path:
            _require(stat.S_ISDIR(info.st_mode), "invalid parent")
    return info


def _paths(args):
    root = _local(_ROOT)
    _require(root.is_absolute(), "job root required")
    info = _inspect(root)
    _require(info and stat.S_ISDIR(info.st_mode) and root != root.parent
             and not _HERE.is_relative_to(root.resolve()), "invalid job root")
    resolved_root = root.resolve()
    seen = set()
    paths = {}
    for key, raw in args.items():
        path = root / _local(raw)
        _require(path.is_relative_to(root) and path != root, key)
        info = _inspect(path)
        _require(info is None or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1), key)
        if os.name != "nt":
            _require(path.parent.stat().st_dev == root.stat().st_dev, key)
        if key == "out_path":
            _require(path.suffix.lower() == ".json", key)
        canonical = path.resolve()
        _require(canonical.is_relative_to(resolved_root) and canonical not in seen, key)
        seen.add(canonical)
        paths[key] = canonical
    return paths


def _installation():
    binary = _local(_BIN)
    _require(binary.is_absolute() and binary.name.lower() in ("blender", "blender.exe"), "invalid installation")
    for path in (binary, _HERE / "check_glb.py"):
        info = _inspect(path)
        _require(info and stat.S_ISREG(info.st_mode), "invalid installation")
    _require(not binary.resolve().is_relative_to(Path(_ROOT).resolve()), "invalid installation")
    return str(binary)


class Call:
    def __init__(self):
        self.deadline = time.monotonic() + TIMEOUT
        self.lock = threading.Lock()
        self.cancelled = False
        self.published = False

    def cancel(self):
        with self.lock:
            if not self.published:
                self.cancelled = True

    def check(self):
        if self.cancelled:
            raise InterruptedError
        if time.monotonic() >= self.deadline:
            raise TimeoutError

    def publish(self, args, path, report):
        stage = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        sibling = Path(stage.name)
        try:
            with stage:
                stage.write(json.dumps(report, allow_nan=False).encode())
            _require(_paths(args)["out_path"] == path, "out_path")
            with self.lock:
                self.check()
                os.replace(sibling, path)
                self.published = True
        finally:
            sibling.unlink(missing_ok=True)


def _launch(cmd, call):
    """Own a process group or assign a suspended child to a Windows job."""
    call.check()
    windows = os.name == "nt"
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env=run_loop.cpu_only_env(),
                            start_new_session=not windows,
                            creationflags=0x4 if windows else 0)  # CREATE_SUSPENDED
    tree = None
    try:
        if windows:
            import ctypes
            tree = worker._WindowsJobObject()
            if not tree.assign(proc) or ctypes.windll.ntdll.NtResumeProcess(ctypes.c_void_p(int(proc._handle))):
                raise OSError("job assignment or resume failed")
        while True:
            call.check()
            try:
                return proc.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if tree:
            tree.terminate()
            tree.close()
        if not windows:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def _failure(reason, **details):
    return {"ok": False, "exit_code": 2, "reason": reason, **details}, True


def _summary(report, rc):
    if not isinstance(report, dict):
        return None
    rows = report.get("violations")
    summary = report.get("summary")
    if not isinstance(rows, list) or not isinstance(summary, dict):
        return None
    count = summary.get("violation_count")
    pf = report.get("preflight")
    checks = report.get("checks_run")
    if "checks_run" in report:
        if not isinstance(checks, dict) or not checks or any(v != "ok" for v in checks.values()):
            return None
    if (report.get("valid") is not True or report.get("complete") is not True
            or ("ok" in report and report["ok"] is not (rc == 0))
            or ("preflight" in report and (not isinstance(pf, dict) or pf.get("ok") is not True))
            or summary.get("preflight_ok", True) is not True
            or type(count) is not int or count != len(rows) or rc != int(count > 0)
            or any(not isinstance(row, dict) or not isinstance(row.get("code"), str)
                   or not row["code"].strip() for row in rows)):
        return None
    preview = [{k: v[:96] if isinstance(v, str) else v for k, v in row.items()
                if k in ("code", "region", "morph", "measured", "limit", "value")
                and type(v) in (str, int, float)} for row in rows[:8]]
    return {"ok": rc == 0, "valid": True, "complete": True, "exit_code": rc,
            "preflight_ok": True, "violation_count": count, "violations": preview}


def _tool(name, args, call):
    if name == "blender_run_loop":
        return _failure("worker_eval_unavailable")
    _validate(args, _SCHEMAS[name], "arguments")
    try:
        paths = _paths(args)
    except (OSError, ValueError):
        raise Invalid("invalid local paths") from None
    job = {}
    if "job_path" in paths:
        try:
            job = _read(paths["job_path"], MAX_FRAME)
            validate_job(job)
            declared = {"asset.path": job["asset"]["path"]}
            for i, ref in enumerate(job.get("references", [])):
                if "silhouette_path" in ref:
                    declared[f"references[{i}].silhouette_path"] = ref["silhouette_path"]
            declared_paths = _paths(declared)
            for key, path in declared_paths.items():
                _require(path not in (paths["job_path"], paths.get("out_path")), key)
        except Invalid as exc:
            return _failure("invalid_job", field=str(exc))
        except (OSError, ValueError, RecursionError, OverflowError):
            return _failure("invalid_job", field="job_path")
        timeout = job["budgets"].get("timeout_s", TIMEOUT)
        call.deadline -= TIMEOUT - min(TIMEOUT, timeout)
        call.check()
        if name == "blender_validate_job":
            return {"ok": True, "schema_version": job["schema_version"]}, False
    call.check()
    pf = preflight.check_glb(str(paths["glb_path"]), limits=job.get("limits"))
    call.check()
    digest = job.get("asset", {}).get("sha256")
    if pf["ok"] and digest and digest.lower() != pf["sha256"]:
        return _failure("invalid_job", field="asset.sha256")
    pf.pop("path", None)
    pf["errors"] = [{"code": e["code"]} for e in pf.get("errors", [])[:8]]
    if name == "blender_preflight":
        return pf, False
    if not pf["ok"]:
        return {"ok": False, "exit_code": 1, "reason": "preflight_rejected", "preflight": pf}, False
    if job.get("references"):
        return _failure("unsupported_references")
    try:
        binary = _installation()
    except (OSError, Invalid):
        return _failure("blender_unavailable")
    with tempfile.TemporaryDirectory(prefix="blender_check_") as tmp:
        report_path = Path(tmp) / "report.json"
        job_path = Path(tmp) / "job.json"
        job_path.write_text(json.dumps(job, allow_nan=False), encoding="utf-8")
        cmd = [binary, *worker.BLENDER_LAUNCH_FLAGS, "--python", str(_HERE / "check_glb.py"),
               "--", "--glb", str(paths["glb_path"]), "--job", str(job_path), "--out", str(report_path)]
        rc = _launch(cmd, call)
        call.check()
        if rc not in (0, 1):
            return _failure("checker_failed")
        try:
            info = _inspect(report_path)
            if not info or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return _failure("invalid_report")
            report = _read(report_path, MAX_REPORT)
            summary = _summary(report, rc)
        except (OSError, ValueError, RecursionError, OverflowError):
            return _failure("invalid_report")
        if summary is None:
            return _failure("invalid_report")
        call.publish(args, paths["out_path"], report)
        return dict(summary, out_path=args["out_path"]), False


def _result(rid, result):
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _error(rid, code, message):
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _valid_id(value):
    return type(value) in (str, int)


def _execute(rid, params, call):
    try:
        try:
            payload, failed = _tool(params["name"], params.get("arguments", {}), call)
        except InterruptedError:
            payload, failed = _failure("cancelled")
        except TimeoutError:
            payload, failed = _failure("deadline_exceeded")
        except OSError:
            payload, failed = _failure("io_error")
        content = [{"type": "text", "text": json.dumps(payload, allow_nan=False)}]
        return _result(rid, {"content": content, "isError": failed})
    except Invalid as exc:
        return _error(rid, -32602, str(exc))
    except Exception:
        return _error(rid, -32603, "Tool execution failed")


class Session:
    def __init__(self, emit=None):
        self.emit = emit
        self.initialized = self.ready = False
        self.active = None
        self.lock = threading.Lock()

    def cancel(self, rid=None):
        with self.lock:
            if self.active and (rid is None or self.active[0] == rid):
                self.active[1].cancel()

    def _run(self, rid, params, call):
        reply = _execute(rid, params, call)
        with self.lock:
            self.active = None
        self.emit(reply)

    def handle(self, msg):
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0"
                or not isinstance(msg.get("method"), str)
                or ("id" in msg and not _valid_id(msg["id"]))):
            return _error(None, -32600, "Invalid Request")
        method = msg["method"]
        params = msg.get("params", {})
        if "id" not in msg:
            if isinstance(params, dict):
                if method == "notifications/initialized" and self.initialized:
                    self.ready = True
                if method == "notifications/cancelled" and _valid_id(params.get("requestId")):
                    self.cancel(params["requestId"])
            return None
        rid = msg["id"]
        invalid = _error(rid, -32602, "Invalid params")
        if not isinstance(params, dict) or not isinstance(params.get("_meta", {}), dict):
            return invalid
        with self.lock:
            if self.active and self.active[0] == rid:
                return _error(rid, -32600, "Duplicate active id")
        keys = set(params) - {"_meta"}
        if method == "initialize":
            if self.initialized:
                return _error(rid, -32600, "Already initialized")
            if (keys - {"protocolVersion", "capabilities", "clientInfo"}
                    or not isinstance(params.get("protocolVersion", ""), str)
                    or not isinstance(params.get("capabilities", {}), dict)
                    or not isinstance(params.get("clientInfo", {}), dict)):
                return invalid
            self.initialized = True
            return _result(rid, {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                                 "serverInfo": {"name": "blender-check", "version": "1.1.0"}})
        if method == "ping":
            return invalid if keys else _result(rid, {})
        if method not in ("tools/list", "tools/call"):
            return _error(rid, -32601, "Method not found")
        if not self.ready:
            return _error(rid, -32002, "Not initialized")
        if method == "tools/list":
            return invalid if keys else _result(rid, {"tools": TOOL_DEFINITIONS})
        name = params.get("name")
        if (keys - {"name", "arguments"} or not isinstance(name, str)
                or (name not in _SCHEMAS and name != "blender_run_loop")
                or not isinstance(params.get("arguments", {}), dict)):
            return invalid
        call = Call()
        if self.emit is None:
            return _execute(rid, params, call)
        with self.lock:
            if self.active:
                return _error(rid, -32000, "Tool busy")
            thread = threading.Thread(target=self._run, args=(rid, params, call))
            self.active = rid, call, thread
            thread.start()
        return None


def handle_message(msg: Any):
    """Synchronous adapter for a single already-connected tool request."""
    session = Session()
    session.ready = True
    return session.handle(msg)


def serve_stdio(in_stream=None, out_stream=None):
    inp = sys.stdin.buffer if in_stream is None else in_stream
    out = sys.stdout if out_stream is None else out_stream
    writer = threading.Lock()

    def emit(reply):
        try:
            line = json.dumps(reply, allow_nan=False, separators=(",", ":")) + "\n"
        except (TypeError, ValueError, RecursionError, OverflowError):
            line = json.dumps(_error(None, -32603, "Serialization failed")) + "\n"
        with writer:
            try:
                out.write(line)
                out.flush()
            except OSError:
                session.cancel()

    session = Session(emit)
    try:
        while raw := inp.readline(MAX_FRAME + 2):
            try:
                if not raw.endswith(b"\n" if isinstance(raw, bytes) else "\n"):
                    while tail := inp.readline(MAX_FRAME + 2):
                        if tail.endswith(b"\n" if isinstance(tail, bytes) else "\n"):
                            break
                    raise ValueError("unterminated or oversized frame")
                if isinstance(raw, str):
                    raw = raw.encode()
                msg = _decode(raw[:-1].removesuffix(b"\r"), MAX_FRAME)
                reply = session.handle(msg)
            except (ValueError, RecursionError, OverflowError, TypeError):
                reply = _error(None, -32700, "Parse error")
            if reply is not None:
                emit(reply)
    finally:
        session.cancel()
        with session.lock:
            active = session.active
        if active:
            active[2].join()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
