#!/usr/bin/env python3
"""Single CLI entry point tying worker.py + llm.py + loop.py together.

Runs preflight on private snapshots. Repair is unavailable until a native
worker handler is installed. Paths must stay under STRIX_BLENDER_JOB_ROOT
(default: the local job directory). Only trusted local jobs are supported.

Stdlib-only (plus sibling modules in ``tools/blender_check/``). No GPU usage.

Exit codes:
  0  pass  (preflight ok, certified / 0 violations)
  1  fail  (preflight rejected, violations remain, or not certified)
  2  error (bad args, missing job/Blender, worker or LLM error, unimplemented op)
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import stat
from contextlib import contextmanager, nullcontext
import json
import math
import ntpath
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.blender_check import job_validation, llm, loop, preflight, search, worker  # noqa: E402

DEFAULT_ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_MODEL = "default"
DEFAULT_TRANSPORT = "schema"
DEFAULT_MAX_TURNS = 6
DEFAULT_TIMEOUT_S = 30.0
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_ERROR = 2

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
ALLOWED_BLENDER_BASENAMES = frozenset({"blender", "blender.exe"})


class _LLMTransportError(RuntimeError):
    """Raised when the HTTP LLM backend fails or times out."""


def normalize_base_url(endpoint: str) -> str:
    """Normalize a chat completions URL or base URL to the server base URL.

    ``LLMClient._call_backend`` appends ``/v1/chat/completions`` to ``base_url``.
    """
    url = endpoint.strip().rstrip("/")
    suffix = "/v1/chat/completions"
    if url.endswith(suffix):
        url = url[: -len(suffix)]
    return url.rstrip("/")


def get_allowed_hosts() -> frozenset[str]:
    """Return allowed endpoint hosts (loopback plus ``STRIX_BLENDER_ALLOWED_HOSTS``)."""
    extra = os.environ.get("STRIX_BLENDER_ALLOWED_HOSTS", "")
    hosts = set(LOOPBACK_HOSTS)
    for item in extra.split(","):
        h = item.strip().lower()
        if h:
            hosts.add(h)
    return frozenset(hosts)


def is_allowed_endpoint(endpoint: str) -> Tuple[bool, str]:
    """Validate that ``endpoint`` is http(s) and targets an allowed host."""
    try:
        parsed = urllib.parse.urlparse(endpoint.strip())
    except ValueError as exc:
        return False, f"Invalid endpoint URL: {exc}"
    if parsed.scheme not in ("http", "https"):
        return False, f"Unsupported endpoint scheme {parsed.scheme!r}; expected http or https"
    host = (parsed.hostname or "").lower()
    if parsed.username is not None or parsed.password is not None:
        return False, "Endpoint credentials are forbidden"
    if not host:
        return False, "Endpoint URL must include a hostname"
    allowed = get_allowed_hosts()
    if host not in allowed:
        return (
            False,
            f"Endpoint host {host!r} is not loopback or in STRIX_BLENDER_ALLOWED_HOSTS",
        )
    return True, host


def paths_collide(a: Path, b: Path) -> bool:
    """Return True if two paths refer to the same location (case-insensitive on Windows)."""
    na = os.path.normcase(str(a.resolve()))
    nb = os.path.normcase(str(b.resolve()))
    return na == nb or (a.exists() and b.exists() and a.samefile(b))


def sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf/-Inf) with ``None``."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_json_value(v) for v in obj]
    return obj


def _violation_check_category(code: str) -> str:
    """Map a ``check_glb.py`` violation code to an ``inspect`` check category."""
    c = (code or "").lower()
    if c.startswith("contact") or "penetration" in c or "clearance" in c:
        return "contact"
    if c.startswith("uv") or "texcoord" in c:
        return "uv"
    if c.startswith("normal") or "flipped_normal" in c or "winding" in c:
        return "normals"
    if c.startswith("outline") or c.startswith("sil") or "silhouette" in c:
        return "outline"
    if c.startswith("landmark"):
        return "landmarks"
    if (
        c.startswith("topo")
        or "open_edge" in c
        or "non_manifold" in c
        or "degenerate" in c
        or "watertight" in c
    ):
        return "topology"
    return c or "unknown"


def find_blender(explicit: Optional[str] = None) -> Optional[str]:
    """Only the operator can pin a local absolute installation."""
    configured = os.environ.get("STRIX_BLENDER_BIN")
    if explicit is not None or not configured:
        return None
    path = Path(configured)
    if not path.is_absolute() or path.name.lower() not in ALLOWED_BLENDER_BASENAMES:
        return None
    try:
        _local_path(path)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    except (OSError, ValueError):
        pass
    return None


def cpu_only_env() -> Dict[str, str]:
    return worker.child_env()


def _local_path(path: Path) -> Path:
    win = PureWindowsPath(path)
    reserved = ntpath.isreserved(path) if hasattr(ntpath, "isreserved") else win.is_reserved()
    if (str(path).replace("\\", "/").startswith("//") or ".." in path.parts
            or reserved or (win.drive and (not path.is_absolute() or os.name != "nt"))
            or any(":" in part or part.endswith((" ", ".")) for part in path.parts if part != path.anchor)):
        raise ValueError("Invalid local path")
    path = path.absolute()
    if os.name == "nt" and ctypes.windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3, 6):
        raise ValueError("Expected a local drive")
    for part in reversed((path, *path.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            break
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Links and reparse points are not allowed")
    return path


def _validate_paths(paths, root):
    root = _local_path(root)
    for path in paths:
        if not path.absolute().is_relative_to(root):
            raise ValueError("Path outside job root")
        if _local_path(path).exists() and not path.is_file():
            raise ValueError("Expected regular file")
    if any(path.exists() and path.stat().st_nlink != 1 for path in paths[2:]):
        raise ValueError("Hard-linked outputs are not allowed")
    if any(paths_collide(a, b) for a, b in itertools.combinations(paths, 2)):
        raise ValueError("Input and output paths must be distinct")


@contextmanager
def _atomic_output(path, deadline=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            yield stream
        if deadline is not None and time.monotonic() >= deadline:
            raise loop._Exhausted("deadline")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json_atomic(path: Path, payload: Dict[str, Any], *, deadline=None) -> None:
    data = json.dumps(sanitize_json_value(payload), indent=2, sort_keys=True, allow_nan=False)
    with _atomic_output(path, deadline) as stream:
        stream.write((data + "\n").encode("utf-8"))


def _copy_bounded(source, dest, limit):
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(65536):
            limit -= len(chunk)
            if limit < 0:
                raise ValueError("File exceeds size limit")
            digest.update(chunk)
            dest.write(chunk)
    return digest.hexdigest()


def _snapshot(source, dest, limit):
    with dest.open("xb") as stream:
        return _copy_bounded(source, stream, limit)


def _load_job(job_path: Path) -> Dict[str, Any]:
    job = job_validation._read(job_path, 4 * 1024 * 1024)
    controls = job.get("controls") if isinstance(job, dict) else None
    if isinstance(controls, list) and len(controls) > search.MAX_CONTROLS:
        raise ValueError(f"job.controls allows at most {search.MAX_CONTROLS} controls")
    job_validation.validate_job(job)
    asset = job["asset"]
    if "sha256" in asset:
        if len(asset["sha256"]) != 64:
            raise ValueError("job.asset.sha256")
        asset["sha256"] = asset["sha256"].lower()
    if any(weight <= 0 for weight in job.get("weights", {}).values()):
        raise ValueError("job.weights must be positive")
    return job


def _build_specs(job: Dict[str, Any]) -> List[search.ControlSpec]:
    return [
        search.ControlSpec(name=item["name"], min_val=float(item["min"]),
                           max_val=float(item["max"]), step=float(item["step"]),
                           init_val=float(item.get("init", 0.0)))
        for item in job.get("controls", [])
    ]


def _apply_policy(evaluation, cfg):
    budgets = cfg.job_budgets
    weights = budgets.get("weights", {})
    if not weights and "trade_tol" not in budgets:
        return evaluation
    # Score observed values only. Keep the original evidence for gate.decide.
    terms = {}
    for name, term in evaluation.get("terms", {}).items():
        if isinstance(term, dict):
            if term.get("basis") == "estimated":
                continue
            term = term.get("value")
        if type(term) not in (int, float) or not math.isfinite(term):
            raise ValueError("Invalid observed term")
        terms[name] = term
    if weights.keys() - terms.keys():
        raise ValueError("Missing weighted observation")
    if "trade_tol" in budgets:
        cfg.term_tolerances.update(dict.fromkeys(terms, budgets["trade_tol"]))
    result = evaluation.copy()
    if weights:
        result["score"] = sum(weights.get(k, 1.0) * terms[k] for k in sorted(terms))
    return result


def _extract_goals(job: Dict[str, Any]) -> List[str]:
    goals: List[str] = ["overall", "contact", "normals", "uv", "outline", "landmarks"]
    for region in job.get("regions") or []:
        if isinstance(region, dict) and isinstance(region.get("name"), str):
            rname = region["name"]
            if rname not in goals:
                goals.append(rname)
    return goals


def _extract_regions(job: Dict[str, Any]) -> List[str]:
    regions = [
        r["name"]
        for r in (job.get("regions") or [])
        if isinstance(r, dict) and isinstance(r.get("name"), str) and r["name"]
    ]
    return regions or ["face", "eyes", "eyelid_L", "eyelid_R", "mouth", "jaw"]


def _report_to_eval(report: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a ``check_glb.py`` report dict into a ``loop.py`` eval dict."""
    viols = report.get("violations")
    if not isinstance(viols, list):
        viols = []
    norm_viols: List[Dict[str, Any]] = []
    for v in viols:
        if not isinstance(v, dict):
            continue
        raw_code = str(v.get("code", "unknown"))
        norm_viols.append(
            {
                "check": _violation_check_category(raw_code),
                "code": raw_code,
                "region": v.get("region", "asset"),
                "morph": v.get("morph"),
                "value": v.get("value"),
                "msg": v.get("msg", ""),
                "measured": v.get("measured"),
                "limit": v.get("limit"),
            }
        )
    summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
    raw_score = summary.get("score")
    if isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score)):
        score = float(raw_score)
    else:
        score = float(len(norm_viols))
    terms = report.get("terms") if isinstance(report.get("terms"), dict) else {"violations": float(len(norm_viols))}
    complete = bool(report.get("complete", False))
    return {
        "ok": complete,
        "incomplete": not complete,
        "score": score,
        "terms": sanitize_json_value(terms),
        "violations": sanitize_json_value(norm_viols),
    }


def _read_jsonl_partial(path: Optional[str]) -> List[Dict[str, Any]]:
    if not path:
        return []
    p = Path(path)
    if not p.is_file():
        return []
    items: List[Dict[str, Any]] = []
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                items.append(parsed)
    except (OSError, json.JSONDecodeError):
        pass
    return items


class _GuardedLLMClient(llm.LLMClient):
    """Wraps ``LLMClient.decide`` so HTTP/timeout errors surface as ``_LLMTransportError``."""

    def decide(self, prompt: str) -> llm.LLMDecision:
        try:
            return super().decide(prompt)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise _LLMTransportError(f"{type(exc).__name__}: {exc}") from exc


def _run_fresh_check_glb(
    blender_bin: str,
    glb_path: Path,
    job_path: Path,
    timeout_s: float = 120.0,
) -> tuple[int, Optional[Dict[str, Any]], str]:
    """Return private evidence only. Publication requires independent validation."""
    if not blender_bin or blender_bin != find_blender():
        raise ValueError("Unpinned executable")
    check_script = _local_path(_HERE / "check_glb.py")
    with tempfile.TemporaryDirectory(prefix="blender_check_report_") as td:
        tmp_report = Path(td) / "report.json"
        cmd = [
            blender_bin,
            *worker.BLENDER_LAUNCH_FLAGS,
            "--python",
            str(check_script),
            "--",
            "--glb",
            str(glb_path),
            "--job",
            str(job_path),
            "--out",
            str(tmp_report),
        ]
        job = worker._WindowsJobObject(worker.DEFAULT_MAX_MEMORY_MB)
        proc = worker.spawn_owned(cmd, job, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            rc = proc.wait(timeout=timeout_s)
        finally:
            worker.kill_process_tree(proc, job)
        if rc not in (0, 1) or not tmp_report.is_file() or tmp_report.is_symlink():
            raise RuntimeError(f"Fresh check failed (exit {rc})")
        return rc, job_validation._read(tmp_report, 16 * 1024 * 1024), ""


def _validate_report(rc, report, digest):
    if not isinstance(report, dict):
        raise ValueError("Missing certification report")
    if (report.get("ok", rc == 0) is not (rc == 0)
            or report.get("exit_code", rc) != rc
            or report.get("status", "pass" if rc == 0 else "fail") != ("pass" if rc == 0 else "fail")):
        raise ValueError("Conflicting report status")
    summary, pf = report.get("summary"), report.get("preflight")
    violations = report.get("violations")
    count = summary.get("violation_count") if isinstance(summary, dict) else None
    if (type(rc) is not int or rc not in (0, 1) or report.get("valid") is not True or report.get("complete") is not True
            or not isinstance(pf, dict) or pf.get("ok") is not True or pf.get("sha256") != digest
            or type(count) is not int or not isinstance(violations, list) or count != len(violations)
            or summary.get("preflight_ok") is not True or rc != int(count > 0)):
        raise ValueError("Inconsistent certification evidence")
    return count


def _export_snapshot(wc, work, controls, original_sha):
    expected = worker.make_state(original_sha, controls)
    target = work / "export.glb"
    if os.path.lexists(target):
        raise ValueError("Stale export")
    reply = wc.call("export_glb", {"path": str(target), "controls": controls},
                    expect_state=expected["digest"])
    result = reply.get("result")
    if (reply.get("ok") is not True or reply.get("state") != expected or not isinstance(result, dict)
            or not ("path" in result or "modified_glb_path" in result)
            or any(result[k] != str(target) for k in ("path", "modified_glb_path") if k in result)
            or not _local_path(target).is_file() or target.stat().st_nlink != 1):
        raise ValueError("Invalid export path or selected state")
    candidate = work / "candidate.glb"
    digest = _snapshot(target, candidate, preflight.DEFAULT_LIMITS["max_file_bytes"])
    if digest == original_sha or result.get("sha256") != digest:
        raise ValueError("Export digest mismatch or unchanged bytes")
    return candidate, digest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_loop.py",
        description="Preflight a trusted local job. Repair requires a native evaluation handler (unavailable).",
    )
    parser.add_argument("--glb", required=True, help="Path to input .glb asset")
    parser.add_argument("--job", required=True, help="Path to job.json specification")
    parser.add_argument("--out", required=True, help="Path to write final JSON result/report")
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"OpenAI-compatible chat completions URL (default: {DEFAULT_ENDPOINT})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model name sent in requests (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--transport",
        choices=llm.TRANSPORTS,
        default=DEFAULT_TRANSPORT,
        help=f"LLM transport mode (default: {DEFAULT_TRANSPORT})",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Maximum outer loop turns, 3..6 (default: {DEFAULT_MAX_TURNS})",
    )
    parser.add_argument(
        "--blender",
        default=None,
        help="Removed. Overrides are refused. Configure STRIX_BLENDER_BIN on the host.",
    )
    parser.add_argument(
        "--attempts-log",
        default=None,
        help="Optional path to append JSONL per-turn attempt records",
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="Optional directory for certified GLB and certification report artifacts (defaults to --out parent)",
    )
    parser.add_argument(
        "--artifact-stem",
        default=None,
        help="Optional filename stem for certification artifacts (defaults to --out stem)",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-request worker timeout in seconds (default: {DEFAULT_TIMEOUT_S})",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_ERROR if exc.code != 0 else EXIT_PASS

    if not (3 <= args.max_turns <= 6):
        print(f"error: --max-turns must be in 3..6, got {args.max_turns}", file=sys.stderr)
        return EXIT_ERROR

    glb_path = Path(args.glb)
    job_path = Path(args.job)
    out_path = Path(args.out)

    if args.blender is not None or not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        print("error: executable overrides and invalid timeouts are refused", file=sys.stderr)
        return EXIT_ERROR
    base = Path(args.artifact_dir) if args.artifact_dir else out_path.parent
    stem = args.artifact_stem or out_path.stem
    cert = base / f"{stem}.cert.report.json"
    candidate = base / f"{stem}.candidate.glb"
    paths = [glb_path, job_path, out_path, cert, candidate]
    if args.attempts_log:
        paths.append(Path(args.attempts_log))
    try:
        if PureWindowsPath(stem).name != stem or stem in (".", ".."):
            raise ValueError("Invalid artifact stem")
        root = Path(os.environ.get("STRIX_BLENDER_JOB_ROOT", job_path.parent))
        _validate_paths(paths, root)
        with tempfile.TemporaryDirectory(prefix="blender_loop_") as td:
            work = Path(td)
            try:
                return _run(args, work, cert, candidate)
            finally:
                attempts = work / "attempts.jsonl"
                if args.attempts_log and attempts.is_file():
                    with Path(args.attempts_log).open("ab") as log, attempts.open("rb") as source:
                        shutil.copyfileobj(source, log)
    except (ValueError, OSError, TypeError, RecursionError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _run(args, work, cert_report_path, exported_glb_path):
    out_path = Path(args.out)
    job_path = work / "job.json"
    glb_path = work / ("input" + Path(args.glb).suffix)
    history_path = str(work / "attempts.jsonl")
    # Validate endpoint host before sending any requests or credentials
    endpoint_ok, endpoint_info = is_allowed_endpoint(args.endpoint)
    if not endpoint_ok:
        print(f"error: {endpoint_info}", file=sys.stderr)
        return EXIT_ERROR

    # 1. Load job specification
    try:
        _snapshot(Path(args.job), job_path, 4 * 1024 * 1024)
        try:
            job = _load_job(job_path)
        except ValueError as exc:
            write_json_atomic(out_path, {"ok": False, "status": "error", "exit_code": EXIT_ERROR,
                                         "reason": "invalid_job", "error": str(exc), "history": []})
            print(f"invalid_job: {exc}", file=sys.stderr)
            return EXIT_ERROR
        digest = None
        if Path(args.glb).is_file():
            digest = _snapshot(Path(args.glb), glb_path, preflight.DEFAULT_LIMITS["max_file_bytes"])
            asset = job.get("asset", {})
            if "sha256" in asset and asset["sha256"] != digest:
                raise ValueError("Declared asset digest mismatch")
    except (OSError, ValueError) as exc:
        print(f"error preparing input snapshots: {exc}", file=sys.stderr)
        return EXIT_ERROR

    # 2. Always run stdlib preflight BEFORE launching Blender
    pf = preflight.check_glb(glb_path, limits=job.get("limits"))
    pf["path"] = args.glb
    if pf["ok"] and pf.get("sha256") != digest:
        raise ValueError("Snapshot digest mismatch")
    if pf["ok"] is not True:
        payload: Dict[str, Any] = {
            "ok": False,
            "status": "fail",
            "exit_code": EXIT_FAIL,
            "reason": "preflight_rejected",
            "glb": args.glb,
            "job": args.job,
            "preflight": pf,
        }
        try:
            write_json_atomic(out_path, payload)
        except OSError as exc:
            print(f"error writing output '{out_path}': {exc}", file=sys.stderr)
            return EXIT_ERROR
        return EXIT_FAIL

    if not worker.EVAL_AVAILABLE:
        msg = "worker_eval_unavailable: no native handler, refusing silent baseline fallback"
        write_json_atomic(out_path, {"ok": False, "status": "error", "exit_code": EXIT_ERROR,
                                     "reason": "worker_eval_unavailable", "error": msg,
                                     "preflight": pf, "history": []})
        print(msg, file=sys.stderr)
        return EXIT_ERROR
    blender_bin = find_blender()
    if not blender_bin:
        print("error: configure an absolute STRIX_BLENDER_BIN", file=sys.stderr)
        return EXIT_ERROR

    # 4. Prepare specs, goals, regions, LLM client, and loop config
    specs = _build_specs(job)
    if not specs:
        specs = [search.ControlSpec(name="noop", min_val=0.0, max_val=0.0, step=1.0, init_val=0.0)]
    initial_controls = {s.name: s.init_val for s in specs}
    goals = _extract_goals(job)
    regions = _extract_regions(job)

    budgets = {**job["budgets"], "weights": job.get("weights", {})}
    min_gain = float(budgets.get("min_gain", 0.01))
    loop_cfg = loop.LoopConfig(
        max_turns=int(args.max_turns),
        min_gain=min_gain,
        job_budgets=budgets,
        attempts_log_path=history_path,
        job_summary=str(job.get("name", glb_path.name)),
    )

    # Host allowlisting alone does not authorize forwarding a key to another port.
    pinned = os.environ.get("STRIX_BLENDER_API_ENDPOINT", DEFAULT_ENDPOINT)
    api_key = os.environ.get("STRIX_BLENDER_API_KEY") if args.endpoint == pinned else None
    llm_client = _GuardedLLMClient(
        mode=args.transport,
        model=args.model,
        controls=[s.name for s in specs],
        goals=goals,
        regions=regions,
        base_url=normalize_base_url(args.endpoint),
        api_key=api_key,
        timeout_s=max(float(args.timeout_s), 60.0),
    )

    # 5. Start warm Blender worker and enforce clean teardown
    wc = worker.WorkerClient(
        blender_exe=blender_bin,
        timeout_s=float(args.timeout_s),
        env=cpu_only_env(),
    )
    try:
        wc.start()
        if wc.call("ping")["result"].get("eval_available") is not True:
            raise worker.WorkerError("worker_eval_unavailable", "Worker lacks evaluation capability")
        load_reply = wc.call(
            "load",
            {
                "path": str(glb_path.resolve()),
                "asset_sha256": pf["sha256"],
                "controls": initial_controls,
            },
        )
        if not load_reply.get("ok"):
            raise worker.WorkerError(
                str((load_reply.get("error") or {}).get("code", "load_failed")),
                str((load_reply.get("error") or {}).get("msg", "worker load failed")),
            )

        def _restore(controls: Dict[str, float]) -> None:
            reply = wc.call("set_controls", {"controls": controls})
            if not reply.get("ok"):
                err = reply.get("error") or {}
                raise worker.WorkerError(
                    str(err.get("code", "set_controls_failed")),
                    str(err.get("msg", "worker set_controls failed")),
                )

        def _eval(controls: Dict[str, float], tier: str) -> Dict[str, Any]:
            set_reply = wc.call("set_controls", {"controls": controls})
            if not set_reply.get("ok"):
                err = set_reply.get("error") or {}
                raise worker.WorkerError(
                    str(err.get("code", "set_controls_failed")),
                    str(err.get("msg", "worker set_controls failed")),
                )
            reply = wc.call("eval", {"controls": controls, "tier": tier, "job": job})
            if not reply.get("ok") or not isinstance(reply.get("result"), dict):
                err = reply.get("error") or {}
                code = str(err.get("code", "eval_failed"))
                msg = str(err.get("msg", "worker eval failed or returned non-object"))
                raise worker.WorkerError(
                    code,
                    f"Worker does not support real eval ({code}: {msg}); refusing silent baseline fallback",
                )
            return _apply_policy(reply["result"], loop_cfg)

        def _certify(best_controls: Dict[str, float]) -> Dict[str, Any]:
            controls_unchanged = best_controls == initial_controls
            _restore(best_controls)
            cert_glb, digest = glb_path, pf["sha256"]
            check_job = job_path
            if not controls_unchanged:
                cert_glb, digest = _export_snapshot(wc, work, best_controls, digest)
                exp_pf = preflight.check_glb(cert_glb, limits=job.get("limits"))
                if exp_pf["ok"] is not True or exp_pf["sha256"] != digest:
                    raise ValueError("Candidate preflight failed")
                check_job = work / "candidate.json"
                write_json_atomic(check_job, {**job, "asset": {**job.get("asset", {}),
                                  "path": str(cert_glb), "sha256": digest}})
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise loop._Exhausted("deadline")
            checker_timeout = max(args.timeout_s * 2, 60.0)
            try:
                rc, cert_report, cert_err = _run_fresh_check_glb(
                    blender_bin, cert_glb, check_job, timeout_s=min(remaining, checker_timeout),
                )
            except subprocess.TimeoutExpired as exc:
                if remaining <= checker_timeout:
                    raise loop._Exhausted("deadline") from exc
                raise
            viol_count = _validate_report(rc, cert_report, digest)
            certified = rc == 0
            if certified:
                cert_report["preflight"]["path"] = args.glb if controls_unchanged else str(exported_glb_path)
                cert_report["controls"] = best_controls
                # Stage both files and check time once before the first rename.
                candidate = nullcontext() if controls_unchanged else _atomic_output(exported_glb_path)
                with candidate as dest:
                    if dest is not None:
                        if _copy_bounded(cert_glb, dest, preflight.DEFAULT_LIMITS["max_file_bytes"]) != digest:
                            raise ValueError("Candidate changed after reimport")
                        dest.flush()
                    write_json_atomic(cert_report_path, cert_report, deadline=deadline)
            return {
                "certified": certified,
                "exit_code": rc,
                "violation_count": viol_count,
                "certified_glb": (args.glb if controls_unchanged else str(exported_glb_path)) if certified else None,
                "sha256": digest,
                "controls_unchanged": controls_unchanged,
                "controls": best_controls,
                "report_path": str(cert_report_path) if certified else None,
                "stderr": cert_err if rc != 0 else "",
            }

        # Mirror the ledger cap just before it starts, conservatively including setup.
        deadline = time.monotonic() + min(loop_cfg.timeout_s, budgets.get("timeout_s", loop_cfg.timeout_s))
        result = loop.run_loop(
            specs=specs,
            initial_controls=initial_controls,
            eval_fn=_eval,
            llm_client=llm_client,
            config=loop_cfg,
            restore_fn=_restore,
            certify_fn=_certify,
        )
    except Exception as exc:  # noqa: BLE001
        err_payload: Dict[str, Any] = {
            "ok": False,
            "status": "error",
            "exit_code": EXIT_ERROR,
            "error": f"{type(exc).__name__}: {exc}",
            "glb": args.glb,
            "job": args.job,
            "preflight": pf,
            "history": _read_jsonl_partial(history_path),
        }
        try:
            write_json_atomic(out_path, err_payload)
        except OSError:
            pass
        print(f"error during run_loop: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        wc.close()

    passed = bool(result.certified)
    exit_code = EXIT_PASS if passed else EXIT_FAIL
    final_payload: Dict[str, Any] = {
        "ok": passed,
        "status": "needs_human" if result.status == "needs_human" else ("pass" if passed else "fail"),
        "exit_code": exit_code,
        "glb": args.glb,
        "job": args.job,
        "endpoint": args.endpoint,
        "model": args.model,
        "transport": args.transport,
        "blender": blender_bin,
        "preflight": pf,
        "stop_reason": result.stop_reason,
        "turns_run": result.turns_run,
        "accepted_turns": result.accepted_turns,
        "non_accept_streak": result.non_accept_streak,
        "baseline_score": result.baseline_score if math.isfinite(result.baseline_score) else None,
        "best_score": result.best_score if math.isfinite(result.best_score) else None,
        "best_controls": result.best_controls,
        "certified": result.certified,
        "certification": result.certification,
        "history": result.history,
    }
    try:
        write_json_atomic(out_path, final_payload)
    except OSError as exc:
        print(f"error writing output '{out_path}': {exc}", file=sys.stderr)
        return EXIT_ERROR
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
