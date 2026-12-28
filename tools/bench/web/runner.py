"""Benchmark execution engine for strix-bench-web (stdlib Python only).

Reuses tools/serve_bench.py SSE streaming client with real thread-based concurrency,
deterministic per-pass nonces, cache/length invalidation, exact metric calculation,
and cooperative cancellation preserving partial results.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import secrets
import subprocess
import sys
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

# Ensure tools/ is importable so we reuse tools/serve_bench.py directly.
_TOOLS_DIR = str(Path(__file__).resolve().parents[2])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import serve_bench as sb  # noqa: E402

from . import SCHEMA  # noqa: E402
from .stats import paired_log_ratio_test  # noqa: E402
from .store import RunStore, sanitize_secrets  # noqa: E402

DEFAULT_SUITE_PATH = Path(__file__).resolve().parent / "suite_core_v1.json"
METRIC_NAMES = ("prefill_tok_s", "decode_tok_s", "effective_tok_s", "tpot_ms", "ttft_ms")
METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "prefill_tok_s": True,
    "decode_tok_s": True,
    "effective_tok_s": True,
    "tpot_ms": False,
    "ttft_ms": False,
}
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_MAX_RETAINED_JOBS = 16


class RunConflictError(RuntimeError):
    """Raised when attempting to start a run while another run is active."""


class SuiteError(ValueError):
    """Raised on invalid suite or run request parameters."""


def suite_sha256(suite_data: dict[str, Any]) -> str:
    """Deterministic SHA-256 over canonical JSON representation of a suite."""
    canonical = json.dumps(
        suite_data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_suite(path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    suite_path = Path(path) if path is not None else DEFAULT_SUITE_PATH
    with open(suite_path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or not isinstance(data.get("workloads"), list):
        raise SuiteError(f"invalid suite file: {suite_path}")
    return data, suite_sha256(data)


def longctx_filler(chars: int) -> str:
    """Deterministic sensor-log filler matching scripts/bench/prompts/longctx.py."""
    x, lines, size, i = 12345, [], 0, 0
    while size < chars:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        line = "log %05d station=%03d temp=%d.%d hum=%d wind=%d ok=%d" % (
            i, x % 997, x % 41, (x >> 7) % 10, (x >> 11) % 100, (x >> 17) % 60, x & 1
        )
        lines.append(line)
        size += len(line) + 1
        i += 1
    return "\n".join(lines)


def deterministic_nonce(
    seed: int,
    workload_id: str,
    concurrency: int,
    pass_idx: int,
    lane_idx: int,
    turn_idx: int = 0,
    *,
    arm_salt: str | None = None,
) -> str:
    """Deterministic per-pass nonce.

    Independent of arm name by default so single-turn A/B arms receive identical
    prompts. Pass arm_salt (for multi_turn arms sharing a server origin) to isolate
    retained prefix caches between arms without changing prompt structure or length.
    """
    raw_str = f"{seed}:{workload_id}:{concurrency}:{pass_idx}:{lane_idx}:{turn_idx}"
    if arm_salt is not None:
        raw_str = f"{raw_str}:{arm_salt}"
    return hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:16]


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def _first_positive(*candidates: Any) -> float | None:
    for val in candidates:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0:
            return float(val)
    return None


def _first_nonneg(*candidates: Any) -> float | None:
    for val in candidates:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0:
            return float(val)
    return None


def compute_sample_metrics(
    event: dict[str, Any],
    *,
    max_tokens: int,
    allow_cached: bool = False,
    min_completion_ratio: float = 0.5,
) -> dict[str, Any]:
    """Compute exact benchmark metrics and validity flags from one stream_request event."""
    strix = event.get("strix") if isinstance(event.get("strix"), dict) else {}
    timings = event.get("timings") if isinstance(event.get("timings"), dict) else {}

    token_times = event.get("token_times") or []
    arrival = event.get("arrival")
    finished = event.get("finished")

    ttft_ms: float | None = None
    if arrival is not None and token_times:
        delta = token_times[0] - arrival
        if delta > 0:
            ttft_ms = delta * 1000.0

    total_ms: float | None = None
    end_ts = finished if finished is not None else (token_times[-1] if token_times else None)
    if arrival is not None and end_ts is not None:
        delta = end_ts - arrival
        if delta > 0:
            total_ms = delta * 1000.0

    prompt_tokens = event.get("prompt_tokens")
    if type(prompt_tokens) is not int:
        prompt_tokens = None

    cached_tokens = event.get("cached_tokens")
    if type(cached_tokens) is not int:
        restored = event.get("restored_tokens")
        cached_tokens = restored if type(restored) is int else 0

    completion_tokens = event.get("tokens")
    if type(completion_tokens) is not int:
        completion_tokens = len(token_times) if token_times else 0

    queue_ms = _first_nonneg(strix.get("queue_ms"), timings.get("queue_ms"))
    prefill_ms = _first_positive(strix.get("prefill_ms"), timings.get("prefill_ms"), timings.get("prompt_ms"))
    if prefill_ms is None and ttft_ms is not None and ttft_ms > 0:
        if queue_ms is not None and 0 <= queue_ms < ttft_ms:
            prefill_ms = ttft_ms - queue_ms
        else:
            prefill_ms = ttft_ms

    emissions_valid = bool(event.get("emission_trace_valid"))
    emission_times_ns = event.get("emission_times_ns") if emissions_valid else None
    emission_counts = event.get("emission_counts") if emissions_valid else None

    decode_ms: float | None = None
    tokens_after_first = 0
    if (
        isinstance(emission_times_ns, list)
        and isinstance(emission_counts, list)
        and len(emission_times_ns) >= 2
        and len(emission_times_ns) == len(emission_counts)
    ):
        delta_ns = emission_times_ns[-1] - emission_times_ns[0]
        if delta_ns > 0:
            decode_ms = delta_ns / 1e6
            tokens_after_first = sum(emission_counts) - emission_counts[0]
    else:
        decode_ms = _first_positive(
            strix.get("decode_ms"), timings.get("decode_ms"), timings.get("predicted_ms")
        )
        if decode_ms is None and len(token_times) >= 2:
            delta_s = token_times[-1] - token_times[0]
            if delta_s > 0:
                decode_ms = delta_s * 1000.0
        tokens_after_first = max(0, completion_tokens - 1) if completion_tokens > 1 else 0

    prefill_tok_s: float | None = None
    if prompt_tokens is not None and prefill_ms is not None and prefill_ms > 0:
        uncached = prompt_tokens - cached_tokens
        if uncached > 0:
            prefill_tok_s = uncached / (prefill_ms / 1000.0)

    decode_tok_s: float | None = None
    tpot_ms: float | None = None
    if tokens_after_first > 0 and decode_ms is not None and decode_ms > 0:
        decode_tok_s = tokens_after_first / (decode_ms / 1000.0)
        tpot_ms = decode_ms / tokens_after_first

    effective_tok_s: float | None = None
    if completion_tokens > 0 and total_ms is not None and total_ms > 0:
        effective_tok_s = completion_tokens / (total_ms / 1000.0)

    valid = True
    invalid_reason: str | None = None
    if event.get("cancelled"):
        valid = False
        invalid_reason = "cancelled"
    elif event.get("error"):
        valid = False
        invalid_reason = f"error:{event['error']}"
    elif not allow_cached and cached_tokens > 0:
        valid = False
        invalid_reason = f"cached_tokens:{cached_tokens}"
    elif completion_tokens <= 0:
        valid = False
        invalid_reason = "empty_completion"
    elif min_completion_ratio > 0 and max_tokens > 0 and completion_tokens < (max_tokens * min_completion_ratio):
        valid = False
        invalid_reason = f"short_completion:{completion_tokens}<{max_tokens * min_completion_ratio:g}"

    mtp_proposed = strix.get("mtp_proposed")
    mtp_accepted = strix.get("mtp_accepted")

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": event.get("finish_reason"),
        "ids_sha256": event.get("ids_sha256"),
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "queue_ms": queue_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "emissions": emissions_valid,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "effective_tok_s": effective_tok_s,
        "tpot_ms": tpot_ms,
        "mtp_proposed": mtp_proposed if type(mtp_proposed) is int else None,
        "mtp_accepted": mtp_accepted if type(mtp_accepted) is int else None,
        "memory": strix.get("memory"),
        "armed": bool(strix.get("armed")) if "armed" in strix else None,
        "valid": valid,
        "invalid_reason": invalid_reason,
    }


def summarize_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate valid non-warmup samples by (arm, workload, c, metric).

    p95 is reported ONLY when n >= 100; otherwise None (null in JSON).
    """
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for sample in samples:
        if sample.get("warmup") or not sample.get("valid"):
            continue
        key = (
            str(sample.get("arm", "A")),
            str(sample.get("workload", "")),
            int(sample.get("c", 1)),
        )
        grouped.setdefault(key, []).append(sample)

    summary: list[dict[str, Any]] = []
    for (arm, workload, c), bucket in sorted(grouped.items()):
        for metric in METRIC_NAMES:
            values = [
                float(s[metric])
                for s in bucket
                if isinstance(s.get(metric), (int, float))
                and not isinstance(s.get(metric), bool)
                and math.isfinite(s[metric])
            ]
            if not values:
                continue
            n = len(values)
            p25 = percentile(values, 0.25)
            p50 = percentile(values, 0.50)
            p75 = percentile(values, 0.75)
            p95 = percentile(values, 0.95) if n >= 100 else None
            summary.append({
                "arm": arm,
                "workload": workload,
                "c": c,
                "metric": metric,
                "n": n,
                "median": p50,
                "iqr": [p25, p75],
                "p50": p50,
                "p95": p95,
            })
    return summary


def summarize_ab(samples: list[dict[str, Any]], arms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute paired A/B log-ratio statistics across the first two arms using stats.py."""
    if len(arms) < 2:
        return []
    arm_a = str(arms[0].get("name", "A"))
    arm_b = str(arms[1].get("name", "B"))
    if not arm_a or not arm_b or arm_a == arm_b:
        return []

    by_bucket: dict[tuple[str, int], dict[str, dict[tuple[int, int, int], dict[str, Any]]]] = {}
    for sample in samples:
        if sample.get("warmup") or not sample.get("valid"):
            continue
        arm_name = str(sample.get("arm", ""))
        if arm_name != arm_a and arm_name != arm_b:
            continue
        bucket_key = (str(sample.get("workload", "")), int(sample.get("c", 1)))
        pair_key = (
            int(sample.get("pass", 0)),
            int(sample.get("lane", 0)),
            int(sample.get("turn", 0)),
        )
        by_bucket.setdefault(bucket_key, {arm_a: {}, arm_b: {}})[arm_name][pair_key] = sample

    ab_rows: list[dict[str, Any]] = []
    for (workload, c), arm_map in sorted(by_bucket.items()):
        a_map = arm_map[arm_a]
        b_map = arm_map[arm_b]
        common_keys = sorted(a_map.keys() & b_map.keys())
        if not common_keys:
            continue

        compared_ids = 0
        mismatched_ids = False
        prompts_differ = False
        for key in common_keys:
            prompt_a = a_map[key].get("prompt_sha256")
            prompt_b = b_map[key].get("prompt_sha256")
            if (
                isinstance(prompt_a, str)
                and prompt_a
                and isinstance(prompt_b, str)
                and prompt_b
                and prompt_a != prompt_b
            ):
                prompts_differ = True
                continue
            id_a = a_map[key].get("ids_sha256")
            id_b = b_map[key].get("ids_sha256")
            if isinstance(id_a, str) and id_a and isinstance(id_b, str) and id_b:
                compared_ids += 1
                if id_a != id_b:
                    mismatched_ids = True
        ids_status = (
            "unavailable"
            if (prompts_differ or compared_ids == 0)
            else ("mismatch" if mismatched_ids else "exact")
        )

        for metric in METRIC_NAMES:
            a_vals = [a_map[k].get(metric) for k in common_keys]
            b_vals = [b_map[k].get(metric) for k in common_keys]
            res = paired_log_ratio_test(
                a_vals,
                b_vals,
                higher_is_better=METRIC_HIGHER_IS_BETTER.get(metric, True),
            )
            if res["n_pairs"] == 0:
                continue
            valid_a: list[float] = []
            valid_b: list[float] = []
            for av, bv in zip(a_vals, b_vals):
                if (
                    isinstance(av, (int, float))
                    and not isinstance(av, bool)
                    and math.isfinite(av)
                    and av > 0.0
                    and isinstance(bv, (int, float))
                    and not isinstance(bv, bool)
                    and math.isfinite(bv)
                    and bv > 0.0
                ):
                    valid_a.append(float(av))
                    valid_b.append(float(bv))
            ab_rows.append({
                "arm_a": arm_a,
                "arm_b": arm_b,
                "workload": workload,
                "c": c,
                "metric": metric,
                "n_pairs": res["n_pairs"],
                "a": percentile(valid_a, 0.50),
                "b": percentile(valid_b, 0.50),
                "ratio": res["ratio"],
                "delta_pct": res["pct_change"],
                "ci95": res["ci95_pct"],
                "ci95_ratio": res["ci95_ratio"],
                "verdict": res["verdict"],
                "low_power": res["low_power"],
                "ids": ids_status,
            })
    return ab_rows


def _client_info() -> dict[str, Any]:
    git_sha = ""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=10", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            cwd=str(Path(__file__).resolve().parent),
        )
        if proc.returncode == 0:
            git_sha = proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "git_sha": git_sha,
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}".strip(),
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}-{secrets.token_hex(2)}"


def _url_origin(url: str) -> tuple[str, str, int]:
    """Parse and strictly validate an http/https target URL, returning (scheme, host, port)."""
    if not isinstance(url, str):
        raise SuiteError("target URL must be a string")
    cleaned = url.strip()
    if not cleaned:
        raise SuiteError("target URL must not be empty")
    if any(ch.isspace() or ord(ch) < 0x20 for ch in cleaned):
        raise SuiteError("target URL contains whitespace or control characters")
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise SuiteError(f"disallowed target URL scheme: {scheme or '<none>'} (only http/https allowed)")
    if parsed.username is not None or parsed.password is not None:
        raise SuiteError("target URL must not contain credentials")
    if parsed.query or parsed.fragment:
        raise SuiteError("target URL must not contain query or fragment")
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise SuiteError("target URL missing hostname")
    try:
        port = parsed.port
    except ValueError as exc:
        raise SuiteError(f"invalid port in target URL: {exc}") from exc
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    return (scheme, hostname, effective_port)


def is_loopback_url(url: str) -> bool:
    """Return True iff url is a valid http/https URL pointing to a loopback host."""
    try:
        _, hostname, _ = _url_origin(url)
    except SuiteError:
        return False
    return hostname in LOOPBACK_HOSTS


def validate_target_url(
    url: str,
    *,
    allowed_origins: set[tuple[str, str, int]] | None = None,
) -> str:
    """Validate an arm target URL against SSRF and disallowed schemes."""
    origin = _url_origin(url)
    _, hostname, _ = origin
    if hostname in LOOPBACK_HOSTS:
        return url.strip()
    if allowed_origins is not None and origin in allowed_origins:
        return url.strip()
    raise SuiteError(
        f"target URL host {hostname!r} is not loopback (use 127.0.0.1/localhost/[::1] or --allow-target)"
    )


def _chat_endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/v1/chat/completions") or clean.endswith("/v1/completions"):
        return clean
    return clean + "/v1/chat/completions"


class RunJob:
    """Live execution state and SSE event broadcaster for one benchmark run."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()
        self._lock = threading.Lock()
        self._open_responses: set[Any] = set()
        self._active_barrier: threading.Barrier | None = None
        self._events: list[tuple[str, dict[str, Any]]] = []
        self._subscribers: list[queue.Queue[tuple[str, dict[str, Any]] | None]] = []

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def register_response(self, response: Any) -> None:
        with self._lock:
            if self.cancel_event.is_set():
                try:
                    response.close()
                except Exception:
                    pass
                return
            self._open_responses.add(response)

    def unregister_response(self, response: Any) -> None:
        with self._lock:
            self._open_responses.discard(response)

    def set_barrier(self, barrier: threading.Barrier | None) -> None:
        with self._lock:
            self._active_barrier = barrier
            if barrier is not None and self.cancel_event.is_set():
                try:
                    barrier.abort()
                except Exception:
                    pass

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._lock:
            if self._active_barrier is not None:
                try:
                    self._active_barrier.abort()
                except Exception:
                    pass
            responses = list(self._open_responses)
            self._open_responses.clear()
        for resp in responses:
            try:
                resp.close()
            except Exception:
                pass

    def emit(self, event_type: str, data: dict[str, Any]) -> None:
        item = (event_type, sanitize_secrets(data))
        with self._lock:
            self._events.append(item)
            subscribers = list(self._subscribers)
        for sub in subscribers:
            try:
                sub.put_nowait(item)
            except queue.Full:
                pass

    def finish(self) -> None:
        self.done_event.set()
        with self._lock:
            subscribers = list(self._subscribers)
        for sub in subscribers:
            try:
                sub.put_nowait(None)
            except queue.Full:
                pass

    def subscribe(self) -> tuple[list[tuple[str, dict[str, Any]]], queue.Queue[tuple[str, dict[str, Any]] | None], bool]:
        sub: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(maxsize=4096)
        with self._lock:
            backlog = list(self._events)
            done = self.done_event.is_set()
            if not done:
                self._subscribers.append(sub)
        return backlog, sub, done

    def unsubscribe(self, sub: queue.Queue[tuple[str, dict[str, Any]] | None]) -> None:
        with self._lock:
            try:
                self._subscribers.remove(sub)
            except ValueError:
                pass


class BenchRunner:
    """Manages benchmark suite loading and single-active-run execution."""

    def __init__(
        self,
        store: RunStore,
        *,
        suite_path: str | Path | None = None,
        default_target_url: str = "http://127.0.0.1:8080",
        request_timeout: float = 300.0,
        allowed_targets: list[str] | set[str] | tuple[str, ...] | None = None,
        allow_env_api_key_non_loopback: bool = False,
        max_retained_jobs: int = DEFAULT_MAX_RETAINED_JOBS,
    ) -> None:
        self.store = store
        self.suite_path = Path(suite_path) if suite_path is not None else DEFAULT_SUITE_PATH
        self._default_target_origin = _url_origin(default_target_url)
        self.default_target_url = default_target_url.strip()
        self._allowed_target_origins: set[tuple[str, str, int]] = {self._default_target_origin}
        for target in allowed_targets or ():
            self._allowed_target_origins.add(_url_origin(target))
        self.allow_env_api_key_non_loopback = bool(allow_env_api_key_non_loopback)
        self.request_timeout = request_timeout
        self._max_retained_jobs = max(1, int(max_retained_jobs))
        self._lock = threading.Lock()
        self._active_job: RunJob | None = None
        self._jobs: dict[str, RunJob] = {}

    def get_suite(self) -> tuple[dict[str, Any], str]:
        return load_suite(self.suite_path)

    def suites_payload(self) -> dict[str, Any]:
        suite_data, sha = self.get_suite()
        workloads_meta = [
            {
                "id": w["id"],
                "label": w.get("label", w["id"]),
                "kind": w.get("kind", "single"),
                "enable_thinking": bool(w.get("enable_thinking", False)),
                "max_tokens": int(w.get("max_tokens", 512)),
                "allow_cached": bool(w.get("allow_cached", False)),
                "concurrency_capable": bool(w.get("concurrency_capable", False)),
            }
            for w in suite_data["workloads"]
        ]
        return {
            "suites": [
                {
                    "id": suite_data["id"],
                    "version": suite_data["version"],
                    "name": suite_data.get("name", f"{suite_data['id']}-v{suite_data['version']}"),
                    "description": suite_data.get("description", ""),
                    "sha256": sha,
                    "workloads": workloads_meta,
                }
            ],
            "arms": [
                {
                    "name": "A",
                    "url": self.default_target_url,
                }
            ],
        }

    def active_run_id(self) -> str | None:
        with self._lock:
            if self._active_job is not None and not self._active_job.done_event.is_set():
                return self._active_job.run_id
            return None

    def get_job(self, run_id: str) -> RunJob | None:
        with self._lock:
            return self._jobs.get(run_id)

    def _prune_jobs_locked(self) -> None:
        """Evict oldest finished jobs when in-memory cache exceeds max_retained_jobs."""
        if len(self._jobs) <= self._max_retained_jobs:
            return
        for candidate_id in list(self._jobs.keys()):
            if len(self._jobs) <= self._max_retained_jobs:
                break
            candidate = self._jobs[candidate_id]
            if candidate is self._active_job or not candidate.done_event.is_set():
                continue
            self._jobs.pop(candidate_id, None)

    def forget_job(self, run_id: str) -> bool:
        """Remove a non-active run from in-memory job cache (e.g. on DELETE)."""
        with self._lock:
            if (
                self._active_job is not None
                and self._active_job.run_id == run_id
                and not self._active_job.done_event.is_set()
            ):
                return False
            job = self._jobs.pop(run_id, None)
        if job is not None:
            job.finish()
        return True

    def cancel_run(self, run_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(run_id)
        if job is None:
            return False
        job.cancel()
        return True

    def start_run(self, spec: dict[str, Any], *, api_key: str | None = None) -> dict[str, Any]:
        suite_data, sha = self.get_suite()
        workloads_by_id = {w["id"]: w for w in suite_data["workloads"]}

        requested_workloads = spec.get("workloads")
        if requested_workloads is None:
            selected_ids = [w["id"] for w in suite_data["workloads"]]
        else:
            if not isinstance(requested_workloads, list) or not requested_workloads:
                raise SuiteError("workloads must be a non-empty list")
            selected_ids = []
            for wid in requested_workloads:
                if wid not in workloads_by_id:
                    raise SuiteError(f"unknown workload: {wid}")
                selected_ids.append(wid)

        passes = int(spec.get("passes", 1))
        warmup = int(spec.get("warmup", 0))
        if passes < 1 or passes > 500:
            raise SuiteError("passes must be between 1 and 500")
        if warmup < 0 or warmup > 50:
            raise SuiteError("warmup must be between 0 and 50")

        concurrency = spec.get("concurrency", [1])
        if not isinstance(concurrency, list) or not concurrency:
            raise SuiteError("concurrency must be a non-empty list of positive integers")
        concurrency = [int(c) for c in concurrency]
        if any(c < 1 or c > 64 for c in concurrency):
            raise SuiteError("concurrency values must be between 1 and 64")

        seed = int(spec.get("seed", 0))
        temperature = float(spec.get("temperature", 0.0))
        max_tokens_override = spec.get("max_tokens")
        if max_tokens_override is not None:
            max_tokens_override = int(max_tokens_override)
            if max_tokens_override < 1:
                raise SuiteError("max_tokens must be positive")
        min_completion_ratio_override = spec.get("min_completion_ratio")
        if min_completion_ratio_override is not None:
            min_completion_ratio_override = float(min_completion_ratio_override)

        return_token_emissions = bool(spec.get("return_token_emissions", False))

        raw_arms = spec.get("arms")
        if not raw_arms:
            raw_arms = [{"name": "A", "url": self.default_target_url, "model": spec.get("model", "")}]
        if not isinstance(raw_arms, list):
            raise SuiteError("arms must be a list")
        arms: list[dict[str, Any]] = []
        arm_api_keys: dict[int, str] = {}
        for idx, raw_arm in enumerate(raw_arms):
            if isinstance(raw_arm, str):
                validated_url = validate_target_url(
                    self.default_target_url,
                    allowed_origins=self._allowed_target_origins,
                )
                arms.append({"name": raw_arm, "url": validated_url, "model": ""})
            elif isinstance(raw_arm, dict):
                raw_arm_key = raw_arm.get("api_key")
                if isinstance(raw_arm_key, str) and raw_arm_key:
                    arm_api_keys[idx] = raw_arm_key
                arm_clean = sanitize_secrets(dict(raw_arm))
                arm_clean.setdefault("name", chr(ord("A") + idx))
                arm_clean.setdefault("url", self.default_target_url)
                arm_clean["url"] = validate_target_url(
                    arm_clean["url"],
                    allowed_origins=self._allowed_target_origins,
                )
                arm_clean.setdefault("model", "")
                arms.append(arm_clean)
            else:
                raise SuiteError("invalid arm specification")

        # Never read or store api_key from persisted spec; keep only in memory for requests.
        runtime_api_key = api_key
        if runtime_api_key is None and isinstance(spec.get("api_key"), str):
            runtime_api_key = spec.get("api_key")

        run_id = _new_run_id()
        job = RunJob(run_id)
        with self._lock:
            if self._active_job is not None and not self._active_job.done_event.is_set():
                raise RunConflictError(f"run {self._active_job.run_id} is already active")
            self._active_job = job
            self._jobs[run_id] = job
            self._prune_jobs_locked()

        started = False
        try:
            plan = {
                "passes": passes,
                "warmup": warmup,
                "concurrency": concurrency,
                "workloads": selected_ids,
                "order": str(spec.get("order", "sequential")),
                "seed": seed,
                "temperature": temperature,
                "return_token_emissions": return_token_emissions,
            }
            run_doc = {
                "schema": SCHEMA,
                "id": run_id,
                "status": "running",
                "created_at": _now_iso(),
                "finished_at": None,
                "suite": {
                    "id": suite_data["id"],
                    "version": suite_data["version"],
                    "sha256": sha,
                },
                "client": _client_info(),
                "hardware": {
                    "label": "",
                    "gpu": "",
                    "driver": "",
                    "memory_bytes": 0,
                    "power_mode": "",
                },
                "arms": arms,
                "plan": plan,
                "summary": [],
                "ab": [],
            }
            label = {
                "name": spec.get("name", ""),
                "tags": spec.get("tags", []),
                "notes": spec.get("notes", ""),
            }
            self.store.create_run(run_id, run_doc, label=label)

            worker = threading.Thread(
                target=self._execute_run,
                args=(
                    job,
                    run_doc,
                    [workloads_by_id[wid] for wid in selected_ids],
                    max_tokens_override,
                    min_completion_ratio_override,
                    runtime_api_key,
                    arm_api_keys,
                ),
                daemon=True,
                name=f"bench-run-{run_id}",
            )
            worker.start()
            started = True
        finally:
            if not started:
                job.finish()
                with self._lock:
                    if self._active_job is job:
                        self._active_job = None
                    self._jobs.pop(run_id, None)
        return {"id": run_id, "status": "running"}

    def _resolve_arm_api_key(
        self,
        arm_url: str,
        *,
        explicit_arm_key: str | None = None,
        runtime_api_key: str | None = None,
    ) -> str:
        """Resolve per-arm API key without leaking env keys to non-default or non-loopback targets."""
        if explicit_arm_key:
            return explicit_arm_key
        if runtime_api_key:
            return runtime_api_key
        origin = _url_origin(arm_url)
        if origin == self._default_target_origin and (
            origin[1] in LOOPBACK_HOSTS or self.allow_env_api_key_non_loopback
        ):
            return os.environ.get("STRIX_API_KEY") or ""
        # Return "" (not None) so serve_bench._resolve_api_key() never reads process env vars.
        return ""

    def _probe_arm(self, arm: dict[str, Any], api_key: str | None) -> None:
        base = str(arm.get("url", self.default_target_url)).rstrip("/")
        effective_key = self._resolve_arm_api_key(base) if api_key is None else api_key
        health = sb.get_status(base, "/health", timeout=2, api_key=effective_key)
        if isinstance(health, dict):
            release = health.get("release") if isinstance(health.get("release"), dict) else {}
            if isinstance(release.get("git_sha"), str):
                arm.setdefault("git_sha", release["git_sha"])
        status = sb.get_status(base, "/api/status", timeout=2, api_key=effective_key)
        if isinstance(status, dict):
            if isinstance(status.get("profile"), str):
                arm.setdefault("profile", status["profile"])
            if isinstance(status.get("context_tokens"), int):
                arm.setdefault("context_tokens", status["context_tokens"])
            if isinstance(status.get("slots_total"), int):
                arm.setdefault("slots", status["slots_total"])

    def _build_request_body(
        self,
        *,
        arm: dict[str, Any],
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        enable_thinking: bool,
        retain_cache: bool,
        return_token_emissions: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "enable_thinking": enable_thinking,
            "state_cache": {"retain": retain_cache},
        }
        if arm.get("model"):
            body["model"] = arm["model"]
        if return_token_emissions:
            body["return_token_emissions"] = True
        return body

    def _run_one_request(
        self,
        job: RunJob,
        url: str,
        body: dict[str, Any],
        api_key: str | None,
        *,
        max_tokens: int,
        allow_cached: bool,
        min_completion_ratio: float,
        identity: dict[str, Any],
    ) -> dict[str, Any]:
        prompt_blob = json.dumps(body.get("messages", []), sort_keys=True, ensure_ascii=False).encode("utf-8")
        prompt_sha = hashlib.sha256(prompt_blob).hexdigest()

        opened_ref: list[Any] = []

        def on_open(resp: Any) -> None:
            opened_ref.append(resp)
            job.register_response(resp)

        try:
            event = sb.stream_request(
                url,
                body,
                self.request_timeout,
                api_key=api_key,
                is_cancelled=job.is_cancelled,
                on_open=on_open,
            )
        finally:
            for resp in opened_ref:
                job.unregister_response(resp)

        metrics = compute_sample_metrics(
            event,
            max_tokens=max_tokens,
            allow_cached=allow_cached,
            min_completion_ratio=min_completion_ratio,
        )
        sample = {
            "arm": identity["arm"],
            "workload": identity["workload"],
            "c": identity["c"],
            "pass": identity["pass"],
            "pair": identity.get("pair", 0),
            "load": identity.get("load", 0),
            "lane": identity["lane"],
            "turn": identity.get("turn", 0),
            "warmup": identity["warmup"],
            "prompt_sha256": prompt_sha,
            **metrics,
        }
        return sample

    def _execute_run(
        self,
        job: RunJob,
        run_doc: dict[str, Any],
        workloads: list[dict[str, Any]],
        max_tokens_override: int | None,
        min_completion_ratio_override: float | None,
        api_key: str | None,
        arm_api_keys: dict[int, str] | None = None,
    ) -> None:
        run_id = run_doc["id"]
        plan = run_doc["plan"]
        passes = plan["passes"]
        warmup = plan["warmup"]
        concurrencies = plan["concurrency"]
        seed = plan["seed"]
        temperature = plan["temperature"]
        return_token_emissions = plan["return_token_emissions"]
        per_arm_keys = arm_api_keys or {}

        all_samples: list[dict[str, Any]] = []
        status = "done"

        try:
            resolved_keys: list[str] = [
                self._resolve_arm_api_key(
                    str(arm.get("url", self.default_target_url)),
                    explicit_arm_key=per_arm_keys.get(idx),
                    runtime_api_key=api_key,
                )
                for idx, arm in enumerate(run_doc["arms"])
            ]

            for idx, arm in enumerate(run_doc["arms"]):
                if job.is_cancelled():
                    break
                self._probe_arm(arm, resolved_keys[idx])

            arm_origins = [_url_origin(str(arm.get("url", self.default_target_url))) for arm in run_doc["arms"]]
            origin_counts: dict[tuple[str, str, int], int] = {}
            for origin in arm_origins:
                origin_counts[origin] = origin_counts.get(origin, 0) + 1

            for idx, arm in enumerate(run_doc["arms"]):
                if job.is_cancelled():
                    break
                arm_name = arm["name"]
                arm_key = resolved_keys[idx]
                endpoint = _chat_endpoint(str(arm["url"]))
                shares_origin = origin_counts.get(arm_origins[idx], 0) > 1
                context_limit = arm.get("context_tokens") if isinstance(arm.get("context_tokens"), int) else None

                for workload in workloads:
                    if job.is_cancelled():
                        break
                    wid = workload["id"]
                    kind = workload.get("kind", "single")
                    enable_thinking = bool(workload.get("enable_thinking", False))
                    allow_cached = bool(workload.get("allow_cached", False))
                    max_tokens = max_tokens_override or int(workload.get("max_tokens", 512))
                    min_ratio = (
                        min_completion_ratio_override
                        if min_completion_ratio_override is not None
                        else float(workload.get("min_completion_ratio", 0.5))
                    )

                    # Expand long_context into its tiers (skipping tiers that exceed context_limit).
                    if kind == "long_context":
                        tiers = workload.get("tiers") or []
                        sub_workloads = []
                        for tier in tiers:
                            target_tok = int(tier.get("target_tokens", 0))
                            if context_limit and target_tok + max_tokens > context_limit:
                                continue
                            filler_text = longctx_filler(int(tier.get("filler_chars", 7600)))
                            full_prompt = (
                                "Background log, not needed for the task below:\n"
                                + filler_text
                                + "\n\nTask:\n"
                                + str(workload.get("task_prompt", ""))
                            )
                            sub_workloads.append((f"{wid}:{tier['id']}", "single", full_prompt, None))
                    elif kind == "multi_turn":
                        sub_workloads = [(wid, "multi_turn", None, workload.get("turns") or [])]
                    else:
                        sub_workloads = [(wid, "single", str(workload.get("prompt", "")), None)]

                    for effective_wid, sub_kind, prompt_text, turns in sub_workloads:
                        if job.is_cancelled():
                            break
                        c_list = concurrencies if (sub_kind == "single") else [1]
                        for c in c_list:
                            if job.is_cancelled():
                                break
                            total_passes = warmup + passes
                            for pass_idx in range(total_passes):
                                if job.is_cancelled():
                                    break
                                is_warmup = pass_idx < warmup
                                measured_pass = pass_idx - warmup if not is_warmup else pass_idx
                                job.emit("pass_start", {
                                    "run_id": run_id,
                                    "arm": arm_name,
                                    "workload": effective_wid,
                                    "c": c,
                                    "pass": measured_pass,
                                    "warmup": is_warmup,
                                })

                                if sub_kind == "multi_turn":
                                    arm_salt = f"arm-{idx}:{arm_name}" if shares_origin else None
                                    nonce = deterministic_nonce(
                                        seed, effective_wid, c, pass_idx, 0, 0, arm_salt=arm_salt
                                    )
                                    history: list[dict[str, str]] = []
                                    for turn_idx, turn in enumerate(turns or []):
                                        if job.is_cancelled():
                                            break
                                        user_text = str(turn["user"])
                                        if turn_idx == 0:
                                            user_text = f"Session marker {nonce}.\n\n{user_text}"
                                        history.append({"role": "user", "content": user_text})
                                        body = self._build_request_body(
                                            arm=arm,
                                            messages=list(history),
                                            max_tokens=max_tokens,
                                            temperature=temperature,
                                            enable_thinking=enable_thinking,
                                            retain_cache=True,
                                            return_token_emissions=return_token_emissions,
                                        )
                                        sample = self._run_one_request(
                                            job,
                                            endpoint,
                                            body,
                                            arm_key,
                                            max_tokens=max_tokens,
                                            allow_cached=(turn_idx > 0) or allow_cached,
                                            min_completion_ratio=min_ratio,
                                            identity={
                                                "arm": arm_name,
                                                "workload": effective_wid,
                                                "c": 1,
                                                "pass": measured_pass,
                                                "lane": 0,
                                                "turn": turn_idx,
                                                "warmup": is_warmup,
                                            },
                                        )
                                        if job.is_cancelled() and sample.get("invalid_reason") == "cancelled":
                                            break
                                        self.store.append_sample(run_id, sample)
                                        all_samples.append(sample)
                                        job.emit("sample", sample)
                                        if turn.get("assistant") is not None:
                                            history.append({"role": "assistant", "content": str(turn["assistant"])})
                                else:
                                    pass_samples = self._run_concurrent_pass(
                                        job=job,
                                        arm=arm,
                                        endpoint=endpoint,
                                        effective_wid=effective_wid,
                                        prompt_text=prompt_text or "",
                                        c=c,
                                        pass_idx=pass_idx,
                                        measured_pass=measured_pass,
                                        is_warmup=is_warmup,
                                        seed=seed,
                                        max_tokens=max_tokens,
                                        temperature=temperature,
                                        enable_thinking=enable_thinking,
                                        allow_cached=allow_cached,
                                        min_ratio=min_ratio,
                                        return_token_emissions=return_token_emissions,
                                        api_key=arm_key,
                                    )
                                    for sample in pass_samples:
                                        if sample is None:
                                            continue
                                        if job.is_cancelled() and sample.get("invalid_reason") == "cancelled":
                                            continue
                                        self.store.append_sample(run_id, sample)
                                        all_samples.append(sample)
                                        job.emit("sample", sample)

                            current_summary = summarize_samples(all_samples)
                            job.emit("summary", {"run_id": run_id, "summary": current_summary})

            if job.is_cancelled():
                status = "cancelled"
        except Exception as exc:
            status = "failed"
            job.emit("error", {"run_id": run_id, "error": f"{type(exc).__name__}: {exc}"[:300]})
        finally:
            run_doc["status"] = status
            run_doc["finished_at"] = _now_iso()
            run_doc["summary"] = summarize_samples(all_samples)
            run_doc["ab"] = summarize_ab(all_samples, run_doc.get("arms") or [])
            try:
                self.store.write_run(run_id, run_doc)
            except Exception:
                pass
            job.emit("done", {
                "run_id": run_id,
                "status": status,
                "samples": len(all_samples),
                "summary": run_doc["summary"],
                "ab": run_doc["ab"],
            })
            job.finish()
            with self._lock:
                if self._active_job is job:
                    self._active_job = None
                self._prune_jobs_locked()

    def _run_concurrent_pass(
        self,
        *,
        job: RunJob,
        arm: dict[str, Any],
        endpoint: str,
        effective_wid: str,
        prompt_text: str,
        c: int,
        pass_idx: int,
        measured_pass: int,
        is_warmup: bool,
        seed: int,
        max_tokens: int,
        temperature: float,
        enable_thinking: bool,
        allow_cached: bool,
        min_ratio: float,
        return_token_emissions: bool,
        api_key: str | None,
    ) -> list[dict[str, Any] | None]:
        def run_lane(lane_idx: int, barrier: threading.Barrier | None) -> dict[str, Any] | None:
            nonce = deterministic_nonce(seed, effective_wid, c, pass_idx, lane_idx, 0)
            messages = [{"role": "user", "content": f"Request nonce {nonce}.\n\n{prompt_text}"}]
            body = self._build_request_body(
                arm=arm,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=enable_thinking,
                retain_cache=False,
                return_token_emissions=return_token_emissions,
            )
            if barrier is not None:
                try:
                    barrier.wait(timeout=30)
                except threading.BrokenBarrierError:
                    return None
            if job.is_cancelled():
                return None
            return self._run_one_request(
                job,
                endpoint,
                body,
                api_key,
                max_tokens=max_tokens,
                allow_cached=allow_cached,
                min_completion_ratio=min_ratio,
                identity={
                    "arm": arm["name"],
                    "workload": effective_wid,
                    "c": c,
                    "pass": measured_pass,
                    "lane": lane_idx,
                    "turn": 0,
                    "warmup": is_warmup,
                },
            )

        if c == 1:
            return [run_lane(0, None)]

        barrier = threading.Barrier(c)
        job.set_barrier(barrier)
        try:
            with ThreadPoolExecutor(max_workers=c) as pool:
                futures = [pool.submit(run_lane, lane_idx, barrier) for lane_idx in range(c)]
                return [f.result() for f in futures]
        finally:
            job.set_barrier(None)
