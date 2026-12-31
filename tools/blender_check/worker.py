#!/usr/bin/env python3
"""Warm JSON-lines Blender subprocess worker and parent supervisor.

Protocol:
  - Request:  {"id": ..., "op": ..., "args": {...}, "expect_state": ...}
  - Reply:    {"id": ..., "ok": bool, "state": ..., "ms": float, "result"|"error": ...}
  - fd 1 duplication + redirect to stderr before any Blender/glTF import so
    importer log lines never corrupt the JSON-lines protocol channel.
  - Exits cleanly on stdin EOF.
  - Rejects stale ``expect_state`` requests.
  - Recycle policy (``max_loads=200``, memory cap, or explicit digest mismatch).
  - Parent-owned request timeout + Windows-safe process tree kill (Job Object
    with KILL_ON_JOB_CLOSE and optional memory limit)
    and automatic restart/reload of the best state.

Can be imported in plain Python with no ``bpy`` or GPU dependencies.
"""

from __future__ import annotations

import argparse
import ctypes
import copy
import math
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

BLENDER_LAUNCH_FLAGS: Tuple[str, ...] = (
    "--background",
    "--factory-startup",
    "--disable-autoexec",
    "--offline-mode",
    "--python-exit-code",
    "1",
)

DEFAULT_MAX_LOADS = 200
DEFAULT_MAX_MEMORY_MB = 2048
MAX_FRAME_BYTES = 8 * 1024 * 1024  # Includes the newline.
DEFAULT_TIMEOUT_S = 30.0
EVAL_AVAILABLE = False  # No native import/eval/export handler is bundled.


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


def _parse_frame(line: str) -> Any:
    if len(line.encode("utf-8")) > MAX_FRAME_BYTES:
        raise ValueError("Frame too large")
    # parse_float also catches overflow in otherwise valid numbers such as 1e999.
    return json.loads(line, parse_constant=_finite_float, parse_float=_finite_float)


def child_env(source=None):
    source = os.environ if source is None else source
    keys = ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL")
    env = {key: source[key] for key in keys if key in source}
    env.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", PYTHONUTF8="1")
    return env


class WorkerError(RuntimeError):
    """Base error raised by ``WorkerClient``."""

    def __init__(self, code: str, msg: str, path: str = "") -> None:
        super().__init__(f"{code}: {msg}")
        self.code = code
        self.msg = msg
        self.path = path


class WorkerTimeoutError(WorkerError):
    """Raised when a worker request exceeds the parent-owned timeout."""

    def __init__(self, msg: str, timeout_s: float) -> None:
        super().__init__("timeout", msg, "")
        self.timeout_s = timeout_s


class WorkerCrashedError(WorkerError):
    """Raised when the worker subprocess exits or closes stdout unexpectedly."""

    def __init__(self, msg: str) -> None:
        super().__init__("worker_crashed", msg, "")


def state_digest(state: Optional[Dict[str, Any]]) -> str:
    """Compute a stable SHA-256 hex digest for a worker state dictionary."""
    canonical = json.dumps(state or {}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def make_state(
    asset_sha256: Optional[str],
    controls: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Build a canonical state descriptor (data, not a scene)."""
    ctrl = {k: float(v) for k, v in sorted((controls or {}).items())}
    payload = {"asset_sha256": asset_sha256, "controls": ctrl}
    payload["digest"] = state_digest(payload)
    return payload


def _states_match(current: Dict[str, Any], expected: Any) -> bool:
    if expected is None:
        return True
    if isinstance(expected, str):
        return expected == current.get("digest") or expected == current.get("asset_sha256")
    if isinstance(expected, dict):
        if not expected or set(expected) - {"digest", "asset_sha256", "controls"}:
            return False
        if "digest" in expected and expected["digest"] != current.get("digest"):
            return False
        if "asset_sha256" in expected and expected["asset_sha256"] != current.get("asset_sha256"):
            return False
        if "controls" in expected:
            cur_c = current.get("controls", {})
            if cur_c != expected["controls"]:
                return False
        return True
    return False


def protect_stdout() -> Any:
    """Duplicate fd 1 for the JSON-lines protocol and redirect fd 1 to stderr.

    Must be called BEFORE any ``bpy`` / glTF import so C or Python stdout logs
    (e.g. ``INFO: Data are loaded, start creating Blender stuff``) go to stderr
    instead of corrupting the JSON-lines channel.

    Returns a UTF-8 line-buffered text file object bound to the duplicated fd.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    # Rebind sys.stdout to stderr as well so Python-level print() follows fd 1.
    sys.stdout = sys.stderr
    return os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1, newline="\n")


def _get_rss_mb(pid: int) -> Optional[float]:
    """Best-effort RSS query in MB without third-party dependencies."""
    if os.name == "nt":
        try:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            PROCESS_VM_READ = 0x0010

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.OpenProcess.restype = ctypes.c_void_p
            handle = k32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid)
            )
            if not handle:
                return None
            try:
                counters = PROCESS_MEMORY_COUNTERS()
                counters.cb = ctypes.sizeof(counters)
                if psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb):
                    return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
            finally:
                k32.CloseHandle(ctypes.c_void_p(handle))
        except Exception:
            return None
        return None
    # POSIX / Linux /proc fallback
    try:
        with open(f"/proc/{int(pid)}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        return None
    return None


def _error_reply(
    req_id: Any,
    state: Dict[str, Any],
    ms: float,
    code: str,
    msg: str,
    path: str = "",
) -> Dict[str, Any]:
    return {
        "id": req_id,
        "ok": False,
        "state": state,
        "ms": round(ms, 3),
        "error": {"code": code, "path": path, "msg": msg},
    }


def _ok_reply(
    req_id: Any,
    state: Dict[str, Any],
    ms: float,
    result: Any,
) -> Dict[str, Any]:
    return {
        "id": req_id,
        "ok": True,
        "state": state,
        "ms": round(ms, 3),
        "result": result,
    }


class WorkerServer:
    """In-process JSON-lines request dispatcher (used inside Blender or --serve)."""

    def __init__(
        self,
        *,
        max_loads: int = DEFAULT_MAX_LOADS,
        max_memory_mb: float = DEFAULT_MAX_MEMORY_MB,
        test_stub: bool = False,
        handler: Optional[Callable[[str, Dict[str, Any], "WorkerServer"], Any]] = None,
    ) -> None:
        self.max_loads = int(max_loads)
        self.max_memory_mb = float(max_memory_mb)
        self.handler = handler
        self.test_stub = test_stub
        self.asset_sha256: Optional[str] = None
        self.asset_path: Optional[str] = None
        self.controls: Dict[str, float] = {}
        self.load_count: int = 0
        self.request_count: int = 0
        self._should_exit: bool = False

    @property
    def state(self) -> Dict[str, Any]:
        return make_state(self.asset_sha256, self.controls)

    def recycle_reason(self) -> Optional[str]:
        if self.load_count >= self.max_loads:
            return f"max_loads reached ({self.load_count} >= {self.max_loads})"
        rss = _get_rss_mb(os.getpid())
        if rss is not None and rss >= self.max_memory_mb:
            return f"memory cap reached ({rss:.1f} MB >= {self.max_memory_mb:.1f} MB)"
        return None

    def handle_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.request_count += 1
        req_id = req.get("id")
        op = req.get("op")
        args = req.get("args")
        expect_state = req.get("expect_state")

        if not isinstance(op, str) or not op:
            return _error_reply(
                req_id, self.state, (time.perf_counter() - t0) * 1000.0,
                "invalid_op", "Request 'op' must be a non-empty string", "op",
            )
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _error_reply(
                req_id, self.state, (time.perf_counter() - t0) * 1000.0,
                "invalid_args", "Request 'args' must be a JSON object", "args",
            )

        cur_state = self.state
        if expect_state is not None and not _states_match(cur_state, expect_state):
            return _error_reply(
                req_id,
                cur_state,
                (time.perf_counter() - t0) * 1000.0,
                "stale_state",
                f"Expected state {expect_state!r} does not match current digest {cur_state['digest']}",
                "expect_state",
            )

        if self._should_exit:
            return _error_reply(req_id, cur_state, 0.0, "worker_closed", "Worker discarded", "")
        saved = self.asset_path, self.asset_sha256, dict(self.controls), self.load_count
        invoked = False
        try:
            if self.handler is None and (op in ("eval", "export_glb") or (
                not self.test_stub and op in ("load", "reset", "set_controls")
            )):
                raise WorkerError("worker_eval_unavailable", "No evaluation handler installed")
            if op == "ping":
                result: Any = {
                    "pong": True,
                    "eval_available": self.handler is not None,
                    "pid": os.getpid(),
                    "load_count": self.load_count,
                    "request_count": self.request_count,
                    "rss_mb": _get_rss_mb(os.getpid()),
                    "recycle_reason": self.recycle_reason(),
                }
            elif op == "get_state":
                result = {
                    "asset_path": self.asset_path,
                    "load_count": self.load_count,
                    "state": self.state,
                }
            elif op in ("load", "set_controls", "reset"):
                updates = {} if op == "reset" else args.get("controls", {} if op == "load" else None)
                if not isinstance(updates, dict):
                    raise WorkerError("invalid_args", "Expected controls object", "args.controls")
                staged = dict(self.controls) if op == "set_controls" else {}
                for key, value in updates.items():
                    if not isinstance(key, str) or type(value) not in (int, float):
                        raise WorkerError("invalid_args", "Expected numeric controls", "args.controls")
                    if not math.isfinite(value):
                        raise WorkerError("non_finite", "Expected finite control", f"args.controls.{key}")
                    staged[key] = float(value)
                if op == "load":
                    path = args.get("path")
                    if not isinstance(path, str) or not path:
                        raise WorkerError("invalid_args", "Missing asset path", "args.path")
                    sha = args.get("asset_sha256")
                    if not self.test_stub and os.path.isfile(path):
                        digest = hashlib.sha256()
                        with open(path, "rb") as stream:
                            for chunk in iter(lambda: stream.read(65536), b""):
                                digest.update(chunk)
                        if sha is not None and sha != digest.hexdigest():
                            raise WorkerError("asset_mismatch", "Asset digest mismatch")
                        sha = digest.hexdigest()
                    self.asset_path, self.asset_sha256 = path, sha
                    self.load_count += 1
                self.controls = staged
                if self.handler is not None:
                    invoked = True
                    result = self.handler(op, args, self)
                else:
                    result = {"loaded": op == "load", "reset": op == "reset", "controls": dict(staged)}
            elif op == "shutdown":
                self._should_exit = True
                result = {"bye": True}
            elif self.handler is not None:
                invoked = True
                result = self.handler(op, args, self)
            else:
                return _error_reply(
                    req_id, self.state, (time.perf_counter() - t0) * 1000.0,
                    "unknown_op", f"Unsupported op: {op}", "op",
                )
            if invoked and isinstance(result, dict) and result.get("ok") is False:
                raise WorkerError("handler_failed", "Handler rejected operation")
        except Exception as exc:
            self.asset_path, self.asset_sha256, self.controls, self.load_count = saved
            if invoked:
                self._should_exit = True  # Native mutations cannot be undone by restoring metadata.
            err = exc if isinstance(exc, WorkerError) else WorkerError("internal_error", str(exc))
            return _error_reply(
                req_id, self.state, (time.perf_counter() - t0) * 1000.0,
                err.code, err.msg, err.path,
            )

        return _ok_reply(req_id, self.state, (time.perf_counter() - t0) * 1000.0, result)

    def serve_streams(self, in_stream: Any, out_stream: Any) -> int:
        """Read JSON lines from ``in_stream`` and write replies to ``out_stream``.

        Exits cleanly on stdin EOF or ``shutdown`` op.
        """
        while line := in_stream.readline(MAX_FRAME_BYTES + 1):
            prior_state = self.state
            try:
                if len(line) > MAX_FRAME_BYTES:
                    # Discard the entire frame so its suffix cannot become a request.
                    while line and not line.endswith("\n"):
                        line = in_stream.readline(MAX_FRAME_BYTES)
                    raise ValueError("Frame too large")
                if not line.strip(" \t\r\n"):
                    continue
                req = _parse_frame(line)
            except (ValueError, TypeError, RecursionError) as exc:
                reply = _error_reply(
                    None, prior_state, 0.0, "bad_json", f"Invalid JSON request: {exc}", ""
                )
            else:
                if not isinstance(req, dict):
                    reply = _error_reply(
                        None, prior_state, 0.0, "bad_request", "Request must be a JSON object", ""
                    )
                else:
                    reply = self.handle_request(req)
            try:
                encoded = json.dumps(reply, separators=(",", ":"), allow_nan=False)
            except (ValueError, TypeError, RecursionError):
                # The handler may have mutated native state without a usable acknowledgement.
                self._should_exit = True
                failure = _error_reply(
                    reply["id"] if type(reply["id"]) is int else None,
                    prior_state, 0.0, "invalid_reply", "Cannot encode worker reply"
                )
                encoded = json.dumps(failure, separators=(",", ":"), allow_nan=False)
            out_stream.write(encoded + "\n")
            out_stream.flush()
            if self._should_exit:
                break
        return 0


def run_worker_server(
    *,
    max_loads: int = DEFAULT_MAX_LOADS,
    max_memory_mb: float = DEFAULT_MAX_MEMORY_MB,
    handler: Optional[Callable[[str, Dict[str, Any], WorkerServer], Any]] = None,
    test_stub: bool = False,
    protect_fd1: bool = True,
) -> int:
    """Entry point for the warm worker process."""
    out_stream = protect_stdout() if protect_fd1 else sys.stdout
    server = WorkerServer(
        max_loads=max_loads,
        max_memory_mb=max_memory_mb,
        handler=handler,
        test_stub=test_stub,
    )
    try:
        return server.serve_streams(sys.stdin, out_stream)
    finally:
        if protect_fd1:
            try:
                out_stream.close()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Windows Job Object helper (safe process-tree kill + optional memory cap)
# ---------------------------------------------------------------------------


class _WindowsJobObject:
    """Lightweight ctypes wrapper for a Windows Job Object.

    Ensures child process trees are terminated when the job is closed or
    terminated explicitly, and optionally enforces a per-job memory cap.
    """

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JOB_OBJECT_LIMIT_JOB_MEMORY = 0x0200
    _JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS = 9

    def __init__(self, max_memory_mb: Optional[float] = None) -> None:
        self._handle: Optional[int] = None
        if os.name != "nt":
            return
        try:
            k32 = ctypes.windll.kernel32
            k32.CreateJobObjectW.restype = ctypes.c_void_p
            handle = k32.CreateJobObjectW(None, None)
            if not handle:
                return

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            flags = self._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if max_memory_mb is not None and max_memory_mb > 0:
                flags |= self._JOB_OBJECT_LIMIT_JOB_MEMORY
                info.JobMemoryLimit = int(max_memory_mb * 1024 * 1024)
            info.BasicLimitInformation.LimitFlags = flags
            ok = k32.SetInformationJobObject(
                ctypes.c_void_p(handle),
                self._JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if ok:
                self._handle = int(handle)
            else:
                k32.CloseHandle(ctypes.c_void_p(handle))
        except Exception:
            self._handle = None

    def assign(self, proc: subprocess.Popen[str]) -> bool:
        if os.name != "nt" or self._handle is None:
            return False
        try:
            proc_handle = int(proc._handle)  # type: ignore[attr-defined]
            return bool(ctypes.windll.kernel32.AssignProcessToJobObject(
                ctypes.c_void_p(self._handle), ctypes.c_void_p(proc_handle)
            ))
        except Exception:
            return False

    def terminate(self, exit_code: int = 1) -> None:
        if os.name != "nt" or self._handle is None:
            return
        try:
            ctypes.windll.kernel32.TerminateJobObject(ctypes.c_void_p(self._handle), exit_code)
        except Exception:
            pass

    def close(self) -> None:
        if os.name != "nt" or self._handle is None:
            return
        try:
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(self._handle))
        except Exception:
            pass
        self._handle = None


def kill_process_tree(
    proc: subprocess.Popen[Any],
    job: Optional[_WindowsJobObject] = None,
) -> None:
    """Terminate a subprocess and all of its descendants safely on Windows/POSIX."""
    if job is not None:
        job.terminate(1)
        job.close()
    if os.name != "nt":
        # All owned children start a new session. The leader may already be gone.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass


# ---------------------------------------------------------------------------
def spawn_owned(cmd, job, env=None, **kwargs):
    """Start an owned session, assigning Windows children before first execution."""
    if os.name != "nt":
        return subprocess.Popen(cmd, start_new_session=True, env=child_env(env), **kwargs)
    try:
        proc = subprocess.Popen(cmd, creationflags=0x00000004,  # CREATE_SUSPENDED
                                env=child_env(env), **kwargs)
    except BaseException:
        job.close()
        raise
    try:
        if not job.assign(proc):
            raise WorkerError("containment_failed", "Windows job assignment failed")
        if ctypes.windll.ntdll.NtResumeProcess(ctypes.c_void_p(int(proc._handle))) != 0:
            raise WorkerError("containment_failed", "Could not resume worker")
        return proc
    except BaseException:
        kill_process_tree(proc, job)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream:
                stream.close()
        raise


# Parent-side client supervisor
# ---------------------------------------------------------------------------


@dataclass
class WorkerClient:
    """Parent supervisor for a warm JSON-lines worker subprocess.

    Owns request timeouts, process-tree kill/restart recovery, and recycling
    after ``max_loads``, memory threshold, or explicit digest mismatch.
    """

    # Explicit trusted harness command only. Never sourced from CLI or job data.
    cmd: Optional[List[str]] = None
    blender_exe: str = "blender"
    max_loads: int = DEFAULT_MAX_LOADS
    max_memory_mb: float = DEFAULT_MAX_MEMORY_MB
    timeout_s: float = DEFAULT_TIMEOUT_S
    env: Optional[Dict[str, str]] = None
    auto_restart_on_timeout: bool = True

    _proc: Optional[subprocess.Popen[str]] = field(default=None, init=False, repr=False)
    _job: Optional[_WindowsJobObject] = field(default=None, init=False, repr=False)
    recovery_timeout_s: float = 5.0
    recovery_error: Optional[str] = field(default=None, init=False)
    _stderr_thread: Optional[threading.Thread] = field(default=None, init=False, repr=False)
    _stderr_tail: bytearray = field(default_factory=bytearray, init=False, repr=False)
    _req_seq: int = field(default=0, init=False, repr=False)
    _load_count: int = field(default=0, init=False, repr=False)
    _restart_count: int = field(default=0, init=False, repr=False)
    _last_load_args: Optional[Dict[str, Any]] = field(default=None, init=False, repr=False)
    _last_controls: Optional[Dict[str, float]] = field(default=None, init=False, repr=False)
    _last_state: Optional[Dict[str, Any]] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in (
            self.max_memory_mb, self.timeout_s, self.recovery_timeout_s, self.max_loads
        )):
            raise ValueError("Worker limits must be positive and finite")

    def _build_cmd(self) -> List[str]:
        if self.cmd is not None:
            return list(self.cmd)
        raise WorkerError("worker_eval_unavailable", "No native worker handler installed")

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def restart_count(self) -> int:
        return self._restart_count

    @property
    def last_state(self) -> Optional[Dict[str, Any]]:
        return copy.deepcopy(self._last_state)

    def start(self, deadline: Optional[float] = None) -> None:
        if self.is_alive:
            return
        if deadline is None and self._last_load_args is not None:
            self.restart()
            return
        self.kill()
        cmd = self._build_cmd()
        self._job = _WindowsJobObject(max_memory_mb=self.max_memory_mb)
        proc = self._proc = spawn_owned(
            cmd, self._job, self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8",
        )
        self._load_count = 0
        tail = self._stderr_tail = bytearray()

        def drain() -> None:
            assert proc.stderr is not None
            try:
                while chunk := proc.stderr.buffer.read1(8192):
                    tail.extend(chunk)
                    del tail[:-8192]
            except (OSError, ValueError):
                pass  # Pipe closed during teardown.

        self._stderr_thread = threading.Thread(target=drain, daemon=True)
        self._stderr_thread.start()
        try:
            timeout = self.timeout_s if deadline is None else max(0, deadline - time.monotonic())
            ready = self._send_raw("ping", {}, None, timeout)
            if (not ready["ok"] or not isinstance(ready.get("result"), dict)
                    or ready["result"].get("pong") is not True or ready["state"] != make_state(None)):
                raise WorkerCrashedError("Worker readiness check failed")
        except BaseException:
            self.kill()
            raise

    def close(self) -> None:
        proc = self._proc
        if proc and proc.stdin:
            try:
                proc.stdin.close()
                proc.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.kill()

    def kill(self) -> None:
        proc, job = self._proc, self._job
        self._proc = self._job = None
        if proc is not None:
            kill_process_tree(proc, job)
            if self._stderr_thread:
                self._stderr_thread.join(timeout=1)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def restart(self, *, restore_state: bool = True) -> None:
        self.kill()
        self._restart_count += 1
        deadline = time.monotonic() + self.recovery_timeout_s
        if not restore_state:
            self._last_load_args = self._last_state = self._last_controls = None
        self.start(deadline)
        if self._last_load_args is None:
            return
        try:
            def replay(op, args):
                reply = self._send_raw(op, args, None, max(0, deadline - time.monotonic()))
                if not reply["ok"]:
                    raise WorkerCrashedError(f"Recovery rejected {op}")
                return reply["state"]

            state = replay("load", self._last_load_args)
            self._load_count = 1
            asset = self._last_state["asset_sha256"]
            if state != make_state(asset, self._last_load_args.get("controls")):
                raise WorkerCrashedError("Recovered load mismatch")
            if state != self._last_state:
                state = replay("reset", {})
                if state != make_state(asset):
                    raise WorkerCrashedError("Recovered reset mismatch")
                if self._last_controls:
                    state = replay("set_controls", {"controls": self._last_controls})
            if state != self._last_state:
                raise WorkerCrashedError("Recovery state mismatch")
        except BaseException:
            self.kill()
            raise

    def _should_recycle(self, *, loading=True) -> bool:
        if loading and self._load_count >= self.max_loads:
            return True
        if self._proc is not None:
            rss = _get_rss_mb(self._proc.pid)
            return rss is not None and rss >= 0.9 * self.max_memory_mb
        return False

    def _send_raw(
        self,
        op: str,
        args: Dict[str, Any],
        expect_state: Any,
        timeout_s: float,
    ) -> Dict[str, Any]:
        if not self.is_alive:
            raise WorkerCrashedError("Worker exited before request")
        assert self._proc is not None and self._proc.stdin is not None
        self._req_seq += 1
        req_id = self._req_seq
        payload = {
            "id": req_id,
            "op": op,
            "args": args,
            "expect_state": expect_state,
        }
        line = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
        proc = self._proc
        replies = queue.Queue(maxsize=1)

        def exchange():
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
                replies.put(proc.stdout.readline(MAX_FRAME_BYTES))
            except (OSError, ValueError):
                replies.put(None)

        threading.Thread(target=exchange, daemon=True).start()
        try:
            raw_reply = replies.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise WorkerTimeoutError(
                f"Worker did not reply to '{op}' within {timeout_s:.2f}s",
                timeout_s=timeout_s,
            ) from exc

        if not raw_reply or not raw_reply.endswith("\n"):
            raise WorkerCrashedError(f"Worker closed stdout while handling '{op}'")

        try:
            reply = _parse_frame(raw_reply)
        except (ValueError, TypeError, RecursionError) as exc:
            raise WorkerCrashedError(
                f"Worker emitted non-JSON line: {raw_reply[:256]!r} ({exc})"
            ) from exc

        if not isinstance(reply, dict):
            raise WorkerCrashedError(f"Worker reply is not a JSON object: {reply!r}")
        if type(reply.get("id")) is not int or reply.get("id") != req_id:
            raise WorkerCrashedError(
                f"Worker reply id mismatch: expected {req_id}, got {reply.get('id')!r}"
            )
        state = reply.get("state")
        if (type(reply.get("ok")) is not bool or not isinstance(state, dict)
                or (reply["ok"] and "result" not in reply)
                or (not reply["ok"] and not isinstance(reply.get("error"), dict))):
            raise WorkerCrashedError("Invalid reply envelope")
        try:
            controls = state["controls"]
            if not isinstance(controls, dict) or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in controls.values()
            ) or state != make_state(state["asset_sha256"], controls):
                raise ValueError
        except (KeyError, ValueError, OverflowError, TypeError) as exc:
            raise WorkerCrashedError("Invalid worker state") from exc
        return reply

    def call(
        self,
        op: str,
        args: Optional[Dict[str, Any]] = None,
        *,
        expect_state: Any = None,
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Send one request and return the full reply envelope.

        On timeout or crash, kills the process tree and restarts/reloads best state
        when ``auto_restart_on_timeout`` is True, then re-raises the error so the
        outer loop can count the turn as failed.
        """
        args = copy.deepcopy(args or {})
        eff_timeout = float(self.timeout_s if timeout_s is None else timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0:
            raise ValueError("Invalid request timeout")
        if not self.is_alive:
            self.start()
        elif op in ("load", "eval") and self._should_recycle(loading=op == "load"):
            self.restart(restore_state=op != "load" or expect_state is not None)

        try:
            reply = self._send_raw(op, args, expect_state, eff_timeout)
            state = reply["state"]
            if not reply["ok"]:
                if state != (self._last_state or make_state(None)):
                    raise WorkerCrashedError("Rejected request changed state")
                if (reply.get("error") or {}).get("code") != "stale_state":
                    self.kill()
                return reply
            expected = self._last_state or make_state(None)
            if op == "load":
                expected = make_state(args.get("asset_sha256", state["asset_sha256"]), args.get("controls"))
            elif op in ("set_controls", "reset"):
                merged = {**expected["controls"], **args["controls"]} if op == "set_controls" else {}
                expected = make_state(expected["asset_sha256"], merged)
            if state != expected:
                raise WorkerCrashedError("Acknowledged state does not match request")
            if op == "load":
                self._load_count += 1
                self._last_load_args = args
            self._last_state = copy.deepcopy(state)
            self._last_controls = dict(state["controls"])
            return reply
        except (WorkerTimeoutError, WorkerCrashedError):
            self.recovery_error = None
            self.kill()
            if self.auto_restart_on_timeout:
                try:
                    self.restart()
                except Exception as exc:
                    self.recovery_error = str(exc)
            raise

    def __enter__(self) -> "WorkerClient":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _main(argv: Optional[List[str]] = None) -> int:
    # Blender passes script args after "--"
    if argv is None:
        raw = sys.argv[1:]
        if "--" in raw:
            raw = raw[raw.index("--") + 1 :]
        argv = raw
    parser = argparse.ArgumentParser(description="blender_check warm JSON-lines worker")
    parser.add_argument("--serve", action="store_true", help="Run JSON-lines server on stdin/stdout")
    parser.add_argument("--max-loads", type=int, default=DEFAULT_MAX_LOADS)
    parser.add_argument("--max-memory-mb", type=float, default=DEFAULT_MAX_MEMORY_MB)
    parser.add_argument("--no-protect-fd1", action="store_true")
    parser.add_argument("--test-stub", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.serve:
        return run_worker_server(
            test_stub=args.test_stub,
            max_loads=args.max_loads,
            max_memory_mb=args.max_memory_mb,
            protect_fd1=not args.no_protect_fd1,
        )
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
