#!/usr/bin/env python3
"""Single CLI entry point tying worker.py + llm.py + loop.py together.

Runs preflight BEFORE launching Blender, drives the iterative LLM + inner
numeric search loop against any OpenAI-compatible ``strix serve`` endpoint,
always tears down the worker subprocess cleanly, and writes a final JSON report.

Stdlib-only (plus sibling modules in ``tools/blender_check/``). No GPU usage.

Exit codes:
  0  pass  (preflight ok, certified / 0 violations)
  1  fail  (preflight rejected, violations remain, or not certified)
  2  error (bad args, missing job/Blender, worker or LLM error)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.blender_check import llm, loop, preflight, search, worker  # noqa: E402

DEFAULT_ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_MODEL = "default"
DEFAULT_TRANSPORT = "schema"
DEFAULT_MAX_TURNS = 6
DEFAULT_TIMEOUT_S = 30.0
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_ERROR = 2


def normalize_base_url(endpoint: str) -> str:
    """Normalize a chat completions URL or base URL to the server base URL.

    ``LLMClient._call_backend`` appends ``/v1/chat/completions`` to ``base_url``.
    """
    url = endpoint.strip().rstrip("/")
    suffix = "/v1/chat/completions"
    if url.endswith(suffix):
        url = url[: -len(suffix)]
    return url.rstrip("/")


def find_blender(explicit: Optional[str] = None) -> Optional[str]:
    """Locate a Blender executable (explicit path, PATH, or common installs)."""
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        found = shutil.which(explicit)
        return found
    found = shutil.which("blender")
    if found:
        return found
    if os.name == "nt":
        for root_env in ("ProgramFiles", "ProgramFiles(x86)"):
            base = os.environ.get(root_env)
            if not base:
                continue
            bf_dir = Path(base) / "Blender Foundation"
            if not bf_dir.is_dir():
                continue
            candidates = sorted(bf_dir.glob("Blender */blender.exe"), reverse=True)
            for cand in candidates:
                if cand.is_file():
                    return str(cand)
    return None


def cpu_only_env() -> Dict[str, str]:
    """Return a copy of ``os.environ`` with GPU visibility disabled."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIP_VISIBLE_DEVICES"] = "-1"
    return env


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write JSON to ``path`` creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_job(job_path: Path) -> Dict[str, Any]:
    data = json.loads(job_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("job JSON root must be an object")
    return data


def _build_specs(job: Dict[str, Any]) -> List[search.ControlSpec]:
    raw_controls = job.get("controls") or []
    specs: List[search.ControlSpec] = []
    for item in raw_controls[: search.MAX_CONTROLS]:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            continue
        min_v = float(item.get("min", -1.0))
        max_v = float(item.get("max", 1.0))
        step_v = float(item.get("step", 0.01))
        init_v = float(item.get("init", 0.0))
        spec = search.ControlSpec(
            name=name,
            min_val=min_v,
            max_val=max_v,
            step=step_v if step_v > 0 else 0.01,
            init_val=init_v,
        )
        specs.append(spec)
    return specs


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
        norm_viols.append(
            {
                "check": v.get("code", "unknown"),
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
        "terms": terms,
        "violations": norm_viols,
    }


def _run_fresh_check_glb(
    blender_bin: str,
    glb_path: Path,
    job_path: Path,
    report_path: Path,
    timeout_s: float = 120.0,
) -> tuple[int, Optional[Dict[str, Any]], str]:
    """Run headless Blender ``check_glb.py`` in a fresh process (list-form subprocess)."""
    check_script = _HERE / "check_glb.py"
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
        str(report_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=cpu_only_env(),
        timeout=timeout_s,
        check=False,
    )
    report: Optional[Dict[str, Any]] = None
    if report_path.is_file():
        try:
            parsed = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                report = parsed
        except (OSError, json.JSONDecodeError):
            report = None
    stderr_tail = (proc.stderr or "").strip()[-2000:]
    return proc.returncode, report, stderr_tail


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_loop.py",
        description="Run the iterative blender_check P1 loop (worker + llm + loop) against an OpenAI-compatible endpoint.",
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
        help="Path to Blender executable (optional; auto-detected if omitted)",
    )
    parser.add_argument(
        "--attempts-log",
        default=None,
        help="Optional path to append JSONL per-turn attempt records",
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

    # 1. Load job specification
    try:
        job = _load_job(job_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error reading job JSON '{job_path}': {exc}", file=sys.stderr)
        return EXIT_ERROR

    # 2. Always run stdlib preflight BEFORE launching Blender
    pf = preflight.check_glb(glb_path, limits=job.get("limits"))
    if not pf["ok"]:
        payload: Dict[str, Any] = {
            "ok": False,
            "status": "fail",
            "exit_code": EXIT_FAIL,
            "reason": "preflight_rejected",
            "glb": str(glb_path),
            "job": str(job_path),
            "preflight": pf,
        }
        try:
            write_json_atomic(out_path, payload)
        except OSError as exc:
            print(f"error writing output '{out_path}': {exc}", file=sys.stderr)
            return EXIT_ERROR
        return EXIT_FAIL

    # 3. Locate Blender executable
    blender_bin = find_blender(args.blender)
    if not blender_bin:
        print(
            "error: Blender executable not found; pass --blender <path>",
            file=sys.stderr,
        )
        return EXIT_ERROR

    # 4. Prepare specs, goals, regions, LLM client, and loop config
    specs = _build_specs(job)
    if not specs:
        specs = [search.ControlSpec(name="noop", min_val=0.0, max_val=0.0, step=1.0, init_val=0.0)]
    initial_controls = {s.name: s.init_val for s in specs}
    goals = _extract_goals(job)
    regions = _extract_regions(job)

    budgets = job.get("budgets") if isinstance(job.get("budgets"), dict) else {}
    min_gain = float(budgets.get("min_gain", 0.01))
    loop_cfg = loop.LoopConfig(
        max_turns=int(args.max_turns),
        min_gain=min_gain,
        attempts_log_path=args.attempts_log,
        job_summary=str(job.get("name", glb_path.name)),
    )

    llm_client = llm.LLMClient(
        mode=args.transport,
        model=args.model,
        controls=[s.name for s in specs],
        goals=goals,
        regions=regions,
        base_url=normalize_base_url(args.endpoint),
        api_key=os.environ.get("OPENAI_API_KEY"),
        timeout_s=max(float(args.timeout_s), 60.0),
    )

    # 5. Start warm Blender worker and enforce clean teardown
    wc = worker.WorkerClient(
        blender_exe=blender_bin,
        timeout_s=float(args.timeout_s),
        env=cpu_only_env(),
    )
    baseline_report_path = out_path.with_suffix(".baseline.report.json")
    cert_report_path = out_path.with_suffix(".cert.report.json")
    cached_baseline_eval: Dict[str, Any] = {"ok": False, "incomplete": True, "score": math.inf, "violations": []}
    worker_supports_eval: List[bool] = [True]

    try:
        wc.start()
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

        # Obtain deterministic baseline report via fresh check_glb.py
        _, base_report, base_err = _run_fresh_check_glb(
            blender_bin, glb_path, job_path, baseline_report_path, timeout_s=max(float(args.timeout_s) * 2.0, 60.0)
        )
        if base_report is not None:
            cached_baseline_eval = _report_to_eval(base_report)
        elif base_err:
            print(f"warning: baseline check_glb failed: {base_err}", file=sys.stderr)

        def _restore(controls: Dict[str, float]) -> None:
            wc.call("set_controls", {"controls": controls})

        def _eval(controls: Dict[str, float], tier: str) -> Dict[str, Any]:
            wc.call("set_controls", {"controls": controls})
            if worker_supports_eval[0]:
                reply = wc.call("eval", {"controls": controls, "tier": tier, "job": job})
                if reply.get("ok") and isinstance(reply.get("result"), dict):
                    return reply["result"]
                err_code = str((reply.get("error") or {}).get("code", ""))
                if err_code == "unknown_op":
                    worker_supports_eval[0] = False
                else:
                    return {"ok": False, "incomplete": True, "score": math.inf, "violations": []}
            return dict(cached_baseline_eval)

        def _certify(best_controls: Dict[str, float]) -> Dict[str, Any]:
            rc, cert_report, cert_err = _run_fresh_check_glb(
                blender_bin, glb_path, job_path, cert_report_path, timeout_s=max(float(args.timeout_s) * 2.0, 60.0)
            )
            viol_count = (
                int((cert_report.get("summary") or {}).get("violation_count", 0))
                if isinstance(cert_report, dict)
                else -1
            )
            certified = rc == 0 and isinstance(cert_report, dict) and cert_report.get("complete", False) and viol_count == 0
            return {
                "certified": certified,
                "exit_code": rc,
                "violation_count": viol_count,
                "controls": best_controls,
                "report_path": str(cert_report_path),
                "stderr": cert_err if rc != 0 else "",
            }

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
            "glb": str(glb_path),
            "job": str(job_path),
            "preflight": pf,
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
        "status": "pass" if passed else "fail",
        "exit_code": exit_code,
        "glb": str(glb_path),
        "job": str(job_path),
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
