#!/usr/bin/env python3
"""Live 2x Strix Halo PR-2a/PR-2b dual-role + Ring prefill verification harness.

Verifies a live dual-role TP2 <-> DP2 pair (`--cluster-group` + `--cluster-leader-url`)
behind `strix-router --adaptive-cluster` across:
  1. C=1   TP2 lockstep (`AR85 + Sharded DFly2`, `X-Strix-Cluster-Mode: lockstep_pair`)
  2. C=1->2 Live physical split (PR-2a stagger: `joint -> local`, 0 B state transfer)
  3. C=2   DP2 (`1+1`, `2x TURBO+DFly2`, balanced across rank 0 and rank 1)
  4. C=4   DP2 (`2+2`, balanced across rank 0 and rank 1; PR-2b multi-lane or 1-slot queued)
  5. C=0->1 Idle dwell + physical rejoin (`local -> joint`, `joins` +1, speed recovery)
  6. Optional Ring prefill check (`--ring-prompt-file` / `--ring-prompt-tokens`)

Invariants asserted:
  - 0 weight reloads (stable `worker_instance_id`, `state_tx_bytes == 0`, 0 new `model_load` log lines)
  - Matching `whole_drafter` on both ranks (`/v1/capabilities`: `dual_role=true`, identical
    `hy4_drafters`, `drafter_nextn_bytes`, and `drafter_dfly_bytes`; optional startup log parity)
  - `usb4 integrity: clean` (no `REPAIRED` / non-clean integrity reports in rank logs; optional
    strict requirement via `--require-usb4-clean` and optional Linux sysfs netdev error check)
  - Zero dispatch refusals / unverified dispatches (`refused_at_dispatch == 0`, `unverified_at_dispatch == 0`)
  - Optional exact token-ID match against C=1 reference (`--exact`, always reported)

Standard library only (reuses `tools/serve_bench.py` SSE/metrics helpers).

Exit codes:
  0  PASS (all phases and invariants verified)
  2  Precondition failure (unhealthy router/workers, missing adaptive_cluster, bad flags)
  3  Exact token ID mismatch (`--exact`)
  4  Routing, split, placement, or C=0->C=1 rejoin failure
  5  Invariant failure (weight reload, whole_drafter mismatch, or USB4 integrity violation)
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import serve_bench as bench  # noqa: E402

SCHEMA = "strix.pair.pr2_dual_role.v1"

PROMPTS = [
    "Explain step by step how a hash table handles collisions, with concrete examples.",
    "Write a thorough guide to how TCP congestion control adapts to packet loss.",
    "Describe how modern out-of-order CPUs use reorder buffers and register renaming.",
    "Explain how public-key cryptography and digital signatures provide authenticity.",
    "Describe the water cycle and atmospheric heat transport in detail.",
    "Write a clear explanation of B-trees and why databases prefer them over binary trees.",
    "Explain how garbage collectors combine generational hypotheses with write barriers.",
    "Describe how compilers perform static single assignment optimization passes.",
]

USB4_INTEGRITY_RE = re.compile(r"usb4 integrity:\s*(\S+)(.*)")
MODEL_LOAD_RE = re.compile(r"serve startup\s+stage=model_load\b")
DRAFTER_LOG_RE = re.compile(
    r"hy4 serve tp2\s+rank=(\d+)\b.*?drafters=(\S+).*?cluster_group=(\S+).*?drafter_mib=(\d+)\s+\(mtp=(\d+)\s+dfly=(\d+)\)"
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--router", help="strix-router base URL (e.g. http://127.0.0.1:8090)")
    p.add_argument("--rank0", help="Rank 0 worker base URL (default: derived from /router/status replica 0)")
    p.add_argument("--rank1", help="Rank 1 worker base URL (default: derived from /router/status replica 1)")
    p.add_argument("--cluster-group", default="hy4-tp2", help="expected --cluster-group name (default: hy4-tp2)")
    p.add_argument("--solo", help="optional 1x solo worker base URL for live 2x vs 1x scaling table")
    p.add_argument("--solo-baseline", type=Path, help="optional JSON with 1x solo baseline tok/s & latency")
    p.add_argument("--model", default="auto", help="model id or 'auto' (first id from GET /v1/models)")
    p.add_argument("--max-tokens", type=int, default=128, help="decode tokens per request (default: 128)")
    p.add_argument("--split-short-tokens", type=int, default=32,
                   help="max_tokens for late arrival during C=1->C=2 live split check (default: 32)")
    p.add_argument("--after-events", type=int, default=3,
                   help="SSE content chunks from incumbent before firing late split request (default: 3)")
    p.add_argument("--trials", type=int, default=1, help="timed trials for C=1, C=2, C=4 bursts (default: 1)")
    p.add_argument("--prompts-file", type=Path, help="JSON array of >= 4 distinct prompts")
    p.add_argument("--chat", action="store_true", help="use /v1/chat/completions instead of /v1/completions")
    p.add_argument("--ring-prompt-file", type=Path, help="optional long prompt file to verify Ring prefill")
    p.add_argument("--ring-prompt-tokens", type=int, default=0,
                   help="if > 0 and no --ring-prompt-file, synthesize a long prompt of ~N words for Ring prefill")
    p.add_argument("--ring-max-tokens", type=int, default=16, help="max_tokens for Ring prefill probe (default: 16)")
    p.add_argument("--rank0-log", type=Path, help="optional Rank 0 server log for 0-reload / USB4 / drafter checks")
    p.add_argument("--rank1-log", type=Path, help="optional Rank 1 server log for 0-reload / USB4 / drafter checks")
    p.add_argument("--require-usb4-clean", action="store_true",
                   help="require at least one explicit 'usb4 integrity: clean' line in logs (fails if absent)")
    p.add_argument("--check-sysfs", action="store_true",
                   help="also inspect local Linux /sys/class/net/thunderbolt* error counters")
    p.add_argument("--no-direct-worker-probe", action="store_true",
                   help="skip direct GET /api/status and /v1/capabilities calls to rank 0/1")
    p.add_argument("--no-spec", action="store_true", help="plain non-speculative run (do not require MTP/DFly2)")
    p.add_argument("--allow-no-dfly", action="store_true",
                   help="allow drafter_dfly_bytes == 0 (e.g. MTP-only model without DFly2 sidecar)")
    p.add_argument("--exact", action="store_true", help="fail (exit 3) on any token ID mismatch vs C=1 reference")
    p.add_argument("--settle-s", type=float, default=15.0, help="idle settle timeout in seconds (default: 15)")
    p.add_argument("--rejoin-margin-ms", type=int, default=200,
                   help="extra wait beyond policy rejoin_dwell_ms before C=0->C=1 rejoin (default: 200)")
    p.add_argument("--rejoin-min-ratio", type=float, default=0.0,
                   help="optional minimum rejoin/initial C=1 tok/s ratio (0 = report only, e.g. 0.85)")
    p.add_argument("--timeout", type=float, default=600.0, help="per-request HTTP timeout seconds (default: 600)")
    p.add_argument("--api-key-file", type=Path, help="optional file containing Bearer API key")
    p.add_argument("--out", type=Path, help="write full JSON report to this path")
    p.add_argument("--dry-run", action="store_true", help="print verification plan and exit without network I/O")
    p.add_argument("--print-launch", action="store_true",
                   help="print reproducible 2x Strix Halo launch commands (rank0, rank1, router) and exit")
    p.add_argument("--emit-policy", type=Path,
                   help="write a starter adaptive-cluster + RingCurve policy JSON template and exit")
    p.add_argument("--launch-model-gguf", default="/models/Hy4-Flash-Q4_K_M.gguf",
                   help="model path placeholder used by --print-launch")
    p.add_argument("--launch-rank0-host", default="10.0.0.1",
                   help="rank 0 IP/host placeholder used by --print-launch")
    p.add_argument("--launch-rank1-host", default="10.0.0.2",
                   help="rank 1 IP/host placeholder used by --print-launch")
    p.add_argument("--launch-profile", default="turbo", choices=("exact", "fast", "turbo"),
                   help="profile used by --print-launch / --emit-policy (default: turbo)")
    args = p.parse_args(argv)
    if args.max_tokens < 4 or args.trials < 1 or args.after_events < 1:
        p.error("--max-tokens >= 4, --trials >= 1, --after-events >= 1 required")
    if args.split_short_tokens < 1:
        p.error("--split-short-tokens must be >= 1")
    if not (args.dry_run or args.print_launch or args.emit_policy) and not args.router:
        p.error("--router is required unless --dry-run, --print-launch, or --emit-policy is given")
    return args


def build_policy_template(profile: str, execution_identity: str = "REPLACE_WITH_WORKER_EXECUTION_IDENTITY") -> dict:
    """Adaptive-cluster v1 policy template with PR-2a/2b TP2<->DP2 + RingCurve (N,K,W) entries."""
    return {
        "version": 1,
        "execution_identity": execution_identity,
        "profile": profile,
        "memory_fit_single_node": True,
        "local_ms": [28.0, 34.0, 42.0, 52.0],
        "lockstep_ms": [19.0, 0.0, 0.0, 0.0],
        "prefill_ms_per_ktok": 980.0,
        "pair_prefill_ms_per_ktok": 560.0,
        "long_prefill_tokens": 4096,
        "allow_ring_prefill_dp_decode": True,
        "ring_peer_opportunity_ms": 0.0,
        "ring_curves": [
            {"world": 2, "windows": 2, "width": 2048, "ring_ms": 2300.0},
            {"world": 2, "windows": 4, "width": 2048, "ring_ms": 4400.0},
            {"world": 2, "windows": 8, "width": 2048, "ring_ms": 8600.0},
        ],
        "arrival_gather_ms": 0,
        "rejoin_dwell_ms": 100,
        "pair_setup_ms": 1.0,
        "min_gain": 0.03,
        "prefix_credit": 0.0,
        "defer_unprotected_prefill": True,
    }


def render_launch_commands(args) -> str:
    g = args.cluster_group
    m = args.launch_model_gguf
    h0 = args.launch_rank0_host
    h1 = args.launch_rank1_host
    prof = args.launch_profile
    return "\n".join([
        "# 2x Strix Halo PR-2a/PR-2b Dual-Role + Ring Launch Commands",
        "#",
        "# 1. Rank 0 (Node A — leader, serves HTTP on :8080, USB4 TP2 + AR85 + Sharded DFly2):",
        f"STRIX_SERVE_RECEIPT=1 STRIX_HY4_TP_ALLREDUCE85=1 \\",
        f"  strix-serve --model hy4_flash --asset {m} --bind 0.0.0.0 --port 8080 -- \\",
        f"  --tp2 --rank 0 --transport usb4auto --profile {prof} --prefill-route auto \\",
        f"  --cluster-group {g} 2>&1 | tee rank0.log",
        "",
        "# 2. Rank 1 (Node B — dual-role follower + independent DP2 worker on :8080):",
        f"STRIX_SERVE_RECEIPT=1 STRIX_HY4_TP_ALLREDUCE85=1 \\",
        f"  strix-serve --model hy4_flash --asset {m} --bind 0.0.0.0 --port 8080 -- \\",
        f"  --tp2 --rank 1 --transport usb4auto --profile {prof} --prefill-route auto \\",
        f"  --cluster-group {g} --cluster-leader-url http://{h0}:8080 2>&1 | tee rank1.log",
        "",
        "# 3. Query execution_identity and stamp policy.json:",
        f"EXEC_ID=$(curl -fsS http://{h0}:8080/api/status | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"execution_identity\"])')",
        f"python3 scripts/pair/bench_pr2_dual_role.py --emit-policy policy.json --launch-profile {prof}",
        "python3 -c 'import json,os; p=\"policy.json\"; d=json.load(open(p)); d[\"execution_identity\"]=os.environ[\"EXEC_ID\"]; json.dump(d,open(p,\"w\"),indent=2)'",
        "",
        "# 4. Adaptive Router (in front of both ranks):",
        f"strix-router --listen 0.0.0.0:8090 \\",
        f"  --replica http://{h0}:8080 --replica http://{h1}:8080 \\",
        f"  --adaptive-cluster policy.json",
        "",
        "# 5. Run live PR-2a/PR-2b + Ring verification:",
        f"python3 scripts/pair/bench_pr2_dual_role.py \\",
        f"  --router http://127.0.0.1:8090 --rank0 http://{h0}:8080 --rank1 http://{h1}:8080 \\",
        f"  --cluster-group {g} --rank0-log rank0.log --rank1-log rank1.log \\",
        f"  --max-tokens 128 --exact --out pr2_live_report.json",
    ])


# ---------------------------------------------------------------------------------------------------------- HTTP utils


def http_get_json(base_url: str, path: str, api_key: str | None = None, timeout: float = 30.0) -> dict:
    url = base_url.rstrip("/") + path
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    with bench._open_url(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def derive_worker_urls(router_status: dict, rank0_arg: str | None, rank1_arg: str | None) -> tuple[str | None, str | None]:
    replicas = router_status.get("replicas") or []
    by_rank: dict[int, str] = {}
    for row in replicas:
        ep = row.get("endpoint")
        if not ep:
            continue
        url = ep if ep.startswith(("http://", "https://")) else f"http://{ep}"
        cluster = row.get("cluster") or {}
        if isinstance(cluster.get("rank"), int):
            by_rank[cluster["rank"]] = url
        elif isinstance(row.get("index"), int):
            by_rank.setdefault(row["index"], url)
    r0 = (rank0_arg.rstrip("/") if rank0_arg else by_rank.get(0))
    r1 = (rank1_arg.rstrip("/") if rank1_arg else by_rank.get(1))
    return r0, r1


def resolve_model_id(base_url: str, requested: str, api_key: str | None, timeout: float) -> str:
    if requested != "auto":
        return requested
    listed = http_get_json(base_url, "/v1/models", api_key=api_key, timeout=timeout)
    data = listed.get("data") or []
    first = data[0] if data else None
    model = first.get("id") if isinstance(first, dict) else first
    if not model:
        raise RuntimeError(f"GET {base_url}/v1/models returned no model id")
    return str(model)


def fresh_router_idle(router_url: str, api_key: str | None, timeout_s: float) -> dict:
    """Wait for at least one fresh router sweep reporting both replicas completely idle."""
    deadline = time.monotonic() + timeout_s
    cur = http_get_json(router_url, "/router/status", api_key=api_key, timeout=min(30.0, timeout_s))
    target_sweep = int(cur.get("status_sweep", 0)) + 2
    while True:
        replicas = cur.get("replicas") or []
        busy = int(cur.get("queued", 0)) > 0 or any(
            int(r.get("inflight", 0)) > 0
            or int((r.get("capacity") or {}).get("slots_busy", 0)) > 0
            or int((r.get("capacity") or {}).get("queue_depth", 0)) > 0
            for r in replicas
        )
        if int(cur.get("status_sweep", 0)) >= target_sweep and not busy:
            return cur
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"router did not settle idle within {timeout_s:.1f}s (queued={cur.get('queued')})")
        time.sleep(min(0.05, remaining))
        cur = http_get_json(router_url, "/router/status", api_key=api_key, timeout=min(30.0, remaining))


def send_stream_request(
    base_url: str,
    model: str,
    prompt: str | list[int],
    max_tokens: int,
    chat: bool,
    timeout: float,
    api_key: str | None = None,
    on_content=None,
) -> dict:
    endpoint = base_url.rstrip("/") + ("/v1/chat/completions" if chat else "/v1/completions")
    extra = {
        "model": model,
        "return_token_ids": True,
        "return_token_emissions": True,
    }
    body = bench.request_body(prompt, max_tokens, chat, extra)
    ev = bench.stream_request(endpoint, body, timeout, on_content=on_content, api_key=api_key)
    strix_obj = ev.get("strix") or {}
    ids = strix_obj.get("token_ids") or strix_obj.get("generated_ids")
    if isinstance(ids, list):
        ev["token_ids"] = ids
    return ev


def run_burst(
    base_url: str,
    model: str,
    prompts: list[str | list[int]],
    concurrency: int,
    max_tokens: int,
    chat: bool,
    timeout: float,
    api_key: str | None = None,
) -> tuple[list[dict], float]:
    events: list[dict | None] = [None] * concurrency
    barrier = threading.Barrier(concurrency + 1)

    def worker(idx: int):
        barrier.wait(timeout=60.0)
        events[idx] = send_stream_request(
            base_url, model, prompts[idx % len(prompts)], max_tokens, chat, timeout, api_key=api_key
        )

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(worker, i) for i in range(concurrency)]
        barrier.wait(timeout=60.0)
        t0 = time.perf_counter()
        for f in futs:
            f.result()
        wall_s = time.perf_counter() - t0
    return [e for e in events if e is not None], wall_s


def run_stagger_split(
    router_url: str,
    model: str,
    prompt_a: str | list[int],
    prompt_b: str | list[int],
    max_tokens_a: int,
    max_tokens_b: int,
    after_events: int,
    chat: bool,
    timeout: float,
    api_key: str | None = None,
) -> tuple[list[dict], float]:
    """Start incumbent request A (C=1 TP2), wait for `after_events` content chunks, then launch B (triggers split)."""
    ready = threading.Event()
    t0 = time.perf_counter()

    def run_a():
        try:
            return send_stream_request(
                router_url,
                model,
                prompt_a,
                max_tokens_a,
                chat,
                timeout,
                api_key=api_key,
                on_content=lambda n: ready.set() if n >= after_events else None,
            )
        finally:
            ready.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(run_a)
        if not ready.wait(timeout=timeout):
            raise TimeoutError("incumbent request produced no SSE content before split trigger timeout")
        ev_b = send_stream_request(router_url, model, prompt_b, max_tokens_b, chat, timeout, api_key=api_key)
        ev_a = fut_a.result()
    wall_s = time.perf_counter() - t0
    return [ev_a, ev_b], wall_s


# ------------------------------------------------------------------------------------------------- Log & Invariant Checks


def inspect_log_text(text: str) -> dict:
    """Parse model_load count, USB4 integrity lines, and dual-role drafter startup receipts from a rank log."""
    loads = len(MODEL_LOAD_RE.findall(text))
    integrity_lines = []
    integrity_clean = None
    for m in USB4_INTEGRITY_RE.finditer(text):
        state = m.group(1).strip()
        full = f"usb4 integrity: {state}{m.group(2)}".strip()
        integrity_lines.append({"state": state, "line": full})
        if state.lower() == "clean":
            if integrity_clean is None:
                integrity_clean = True
        else:
            integrity_clean = False
    drafters = []
    for m in DRAFTER_LOG_RE.finditer(text):
        drafters.append({
            "rank": int(m.group(1)),
            "drafters": m.group(2),
            "cluster_group": m.group(3),
            "drafter_mib": int(m.group(4)),
            "mtp_mib": int(m.group(5)),
            "dfly_mib": int(m.group(6)),
        })
    return {
        "model_loads": loads,
        "usb4_integrity_lines": integrity_lines,
        "usb4_integrity_clean": integrity_clean,
        "drafter_lines": drafters,
    }


def read_log_safe(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def check_local_usb4_sysfs() -> dict:
    """Inspect local Linux /sys/class/net/thunderbolt* counters (non-fatal if absent)."""
    devs = []
    clean = True
    for d in sorted(glob.glob("/sys/class/net/thunderbolt*")):
        def _r(rel: str) -> int:
            try:
                return int(Path(d, rel).read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                return 0
        rx_err = _r("statistics/rx_errors")
        tx_err = _r("statistics/tx_errors")
        rx_drop = _r("statistics/rx_dropped")
        rx_pkts = _r("statistics/rx_packets")
        if rx_err > 0 or tx_err > 0:
            clean = False
        devs.append({
            "name": os.path.basename(d),
            "rx_packets": rx_pkts,
            "rx_errors": rx_err,
            "tx_errors": tx_err,
            "rx_dropped": rx_drop,
        })
    return {"checked": True, "devices": devs, "clean": clean}


def verify_whole_drafter_parity(
    cap0: dict | None,
    cap1: dict | None,
    log0: dict | None,
    log1: dict | None,
    *,
    expect_spec: bool = True,
    allow_no_dfly: bool = False,
) -> tuple[bool, list[str], dict]:
    """Assert both ranks loaded matching full local drafters (`whole_drafter`) for dual-role TP2 <-> DP2."""
    errors: list[str] = []
    summary: dict = {"checked_via": []}
    if cap0 is not None and cap1 is not None:
        summary["checked_via"].append("v1_capabilities")
        for idx, cap in ((0, cap0), (1, cap1)):
            if not cap.get("dual_role"):
                errors.append(f"rank {idx} /v1/capabilities missing dual_role=true")
        d0, d1 = cap0.get("hy4_drafters"), cap1.get("hy4_drafters")
        n0, n1 = cap0.get("drafter_nextn_bytes"), cap1.get("drafter_nextn_bytes")
        f0, f1 = cap0.get("drafter_dfly_bytes"), cap1.get("drafter_dfly_bytes")
        summary["rank0"] = {"hy4_drafters": d0, "drafter_nextn_bytes": n0, "drafter_dfly_bytes": f0,
                            "gather_route": cap0.get("gather_route"), "prefill_route": cap0.get("prefill_route")}
        summary["rank1"] = {"hy4_drafters": d1, "drafter_nextn_bytes": n1, "drafter_dfly_bytes": f1,
                            "gather_route": cap1.get("gather_route"), "prefill_route": cap1.get("prefill_route")}
        if d0 != d1:
            errors.append(f"hy4_drafters mismatch across ranks: rank0={d0!r} vs rank1={d1!r}")
        if n0 != n1:
            errors.append(f"drafter_nextn_bytes mismatch across ranks: rank0={n0} vs rank1={n1}")
        if f0 != f1:
            errors.append(f"drafter_dfly_bytes mismatch across ranks: rank0={f0} vs rank1={f1}")
        if expect_spec:
            if not d0 or d0 in ("none", "off"):
                errors.append(f"speculation expected but hy4_drafters={d0!r}")
            if not isinstance(n0, int) or n0 <= 0:
                errors.append(f"speculation expected but drafter_nextn_bytes={n0!r} on both ranks")
            if not allow_no_dfly and (not isinstance(f0, int) or f0 <= 0):
                errors.append(f"DFly2 expected (use --allow-no-dfly to waive) but drafter_dfly_bytes={f0!r}")
    if log0 and log1 and log0.get("drafter_lines") and log1.get("drafter_lines"):
        summary["checked_via"].append("startup_logs")
        l0 = log0["drafter_lines"][-1]
        l1 = log1["drafter_lines"][-1]
        summary["log_rank0"] = l0
        summary["log_rank1"] = l1
        if l0["drafters"] != l1["drafters"] or l0["mtp_mib"] != l1["mtp_mib"] or l0["dfly_mib"] != l1["dfly_mib"]:
            errors.append(f"startup log drafter mismatch: rank0={l0} vs rank1={l1}")
    if not summary["checked_via"]:
        errors.append("no /v1/capabilities or startup log evidence available to verify whole_drafter")
    return not errors, errors, summary


def verify_zero_reloads(
    initial_instances: dict[int, str],
    final_instances: dict[int, str],
    before_status: dict,
    after_status: dict,
    log0_before: dict | None,
    log0_after: dict | None,
    log1_before: dict | None,
    log1_after: dict | None,
) -> tuple[bool, list[str], dict]:
    """Assert zero weight reloads across the entire campaign (instance IDs, state_tx_bytes, model_load count)."""
    errors: list[str] = []
    reloads_observed = 0
    for rank in (0, 1):
        i0 = initial_instances.get(rank)
        i1 = final_instances.get(rank)
        if i0 and i1 and i0 != i1:
            errors.append(f"rank {rank} worker_instance_id changed ({i0} -> {i1}): process restarted / reloaded")
            reloads_observed += 1
    pre_reps = before_status.get("replicas") or []
    post_reps = after_status.get("replicas") or []
    state_tx_deltas = {}
    for pre, post in zip(pre_reps, post_reps):
        a = pre.get("cluster_status") or {}
        b = post.get("cluster_status") or {}
        delta = int(b.get("state_tx_bytes", 0)) - int(a.get("state_tx_bytes", 0))
        state_tx_deltas[pre.get("index")] = delta
        if delta != 0:
            errors.append(f"replica {pre.get('index')} transferred state_tx_bytes={delta} (expected 0)")
    log_deltas = {}
    for rank, lb, la in ((0, log0_before, log0_after), (1, log1_before, log1_after)):
        if lb is not None and la is not None:
            delta = la["model_loads"] - lb["model_loads"]
            log_deltas[rank] = {"before": lb["model_loads"], "after": la["model_loads"], "delta": delta}
            if delta > 0:
                errors.append(f"rank {rank} log recorded {delta} additional model_load event(s)")
                reloads_observed += delta
    return not errors, errors, {
        "reloads": reloads_observed,
        "state_tx_deltas": state_tx_deltas,
        "log_model_load_deltas": log_deltas,
    }


def verify_usb4_integrity(
    log0: dict | None,
    log1: dict | None,
    *,
    require_clean_line: bool = False,
    sysfs: dict | None = None,
) -> tuple[bool, list[str], dict]:
    errors: list[str] = []
    clean_count = 0
    non_clean = []
    for rank, info in ((0, log0), (1, log1)):
        if not info:
            continue
        for entry in info.get("usb4_integrity_lines") or []:
            if entry["state"].lower() == "clean":
                clean_count += 1
            else:
                non_clean.append({"rank": rank, **entry})
                errors.append(f"rank {rank} reported non-clean USB4 integrity: {entry['line']}")
    if require_clean_line and clean_count == 0:
        errors.append("no 'usb4 integrity: clean' line found in rank logs (--require-usb4-clean)")
    if sysfs and not sysfs.get("clean", True):
        errors.append(f"local thunderbolt netdev errors detected: {sysfs.get('devices')}")
    state = "clean" if (not errors and clean_count > 0) else ("no_errors_observed" if not errors else "FAILED")
    return not errors, errors, {
        "status": state,
        "clean_lines": clean_count,
        "non_clean_lines": non_clean,
        "sysfs": sysfs,
    }


# ---------------------------------------------------------------------------------------------------- Metrics helpers


def summarize_events(
    events: list[dict],
    wall_s: float,
    ref_ids: list[list[int]] | None = None,
) -> dict:
    """Compute wall tok/s, pure-decode tok/s, per-stream latencies, TTFT, modes, placement, and ids_equal."""
    for idx, ev in enumerate(events):
        if ev.get("error") or not ev.get("finished"):
            raise RuntimeError(f"request {idx} failed: {ev.get('error') or 'incomplete stream'}")
    bm = bench.burst_metrics(events)
    detail = bm["requests_detail"]
    lat_ms = [1000.0 * (r["finished"] - r["arrival"]) for r in detail]
    ttft_ms = [1000.0 * r["ttft_s"] for r in detail if r["ttft_s"] is not None]
    stream_decode_tps = []
    for r, ev in zip(detail, events):
        if r.get("decode_tok_s") is not None:
            stream_decode_tps.append(r["decode_tok_s"])
        elif r.get("tok_s") is not None:
            stream_decode_tps.append(r["tok_s"])
        else:
            st = ev.get("strix") or {}
            if isinstance(st.get("decode_tokens_per_second"), (int, float)) and st["decode_tokens_per_second"] > 0:
                stream_decode_tps.append(float(st["decode_tokens_per_second"]))
    # Pure-decode aggregate: sum of per-stream decode rates when streams overlap, or single-stream decode rate for C=1.
    pure_decode_agg = sum(stream_decode_tps) if len(stream_decode_tps) == len(events) else None
    modes = Counter(ev.get("cluster_mode") or "unknown" for ev in events)
    placed = Counter(str(ev.get("replica")) for ev in events if ev.get("replica") is not None)
    ids_equal = None
    matched = 0
    if ref_ids is not None:
        for idx, ev in enumerate(events):
            got = ev.get("token_ids")
            want = ref_ids[idx % len(ref_ids)]
            if got == want:
                matched += 1
        ids_equal = (matched == len(events))
    total_tokens = int(bm["output_tokens"])
    return {
        "requests": len(events),
        "tokens": total_tokens,
        "wall_s": wall_s,
        "wall_tok_s": total_tokens / wall_s if wall_s > 0 else 0.0,
        "pure_decode_tok_s": pure_decode_agg,
        "per_stream_decode_tok_s_p50": bench.percentile(stream_decode_tps, 50) if stream_decode_tps else None,
        "latency_ms_p50": bench.percentile(lat_ms, 50),
        "latency_ms_p95": bench.percentile(lat_ms, 95),
        "latency_ms_max": max(lat_ms) if lat_ms else None,
        "ttft_ms_p50": bench.percentile(ttft_ms, 50),
        "ttft_ms_p95": bench.percentile(ttft_ms, 95),
        "modes": dict(modes),
        "placed": dict(placed),
        "ids_equal": ids_equal,
        "ids_matched": matched,
        "token_ids_sha256": [ev.get("ids_sha256") for ev in events],
        "prompt_tokens": [ev.get("prompt_tokens") for ev in events],
    }


def check_cluster_transition(before: dict, after: dict, expect_split: int = 0, expect_join: int = 0) -> tuple[bool, list[str]]:
    """Verify synchronized physical ownership transitions (`splits`, `joins`, `epoch`, `state_tx_bytes == 0`)."""
    errors: list[str] = []
    pre_reps = before.get("replicas") or []
    post_reps = after.get("replicas") or []
    if len(pre_reps) != 2 or len(post_reps) != 2:
        return False, [f"expected 2 replicas in router status, got {len(pre_reps)} -> {len(post_reps)}"]
    epochs = set()
    for pre, post in zip(pre_reps, post_reps):
        idx = pre.get("index")
        a = pre.get("cluster_status") or {}
        b = post.get("cluster_status") or {}
        if not a or not b:
            errors.append(f"replica {idx} missing cluster_status in /router/status")
            continue
        ds = int(b.get("splits", 0)) - int(a.get("splits", 0))
        dj = int(b.get("joins", 0)) - int(a.get("joins", 0))
        de = int(b.get("epoch", 0)) - int(a.get("epoch", 0))
        dst = int(b.get("state_tx_bytes", 0)) - int(a.get("state_tx_bytes", 0))
        dctl = int(b.get("control_tx_bytes", 0)) - int(a.get("control_tx_bytes", 0))
        if ds != expect_split:
            errors.append(f"replica {idx} splits delta={ds}, expected {expect_split}")
        if dj != expect_join:
            errors.append(f"replica {idx} joins delta={dj}, expected {expect_join}")
        if de != expect_split + expect_join:
            errors.append(f"replica {idx} epoch delta={de}, expected {expect_split + expect_join}")
        if dst != 0:
            errors.append(f"replica {idx} state_tx_bytes delta={dst}, expected 0")
        min_ctl = 224 * (expect_split + expect_join)
        if min_ctl > 0 and "control_tx_bytes" in b and dctl < min_ctl:
            errors.append(f"replica {idx} control_tx_bytes delta={dctl} < expected minimum {min_ctl}")
        epochs.add((int(a.get("epoch", 0)), int(b.get("epoch", 0)), b.get("ownership")))
    if len(epochs) != 1:
        errors.append(f"ranks disagree on epoch/ownership: {sorted(epochs)}")
    return not errors, errors


# ---------------------------------------------------------------------------------------------------- Table Rendering


def _fmt(val, fmt: str = ".1f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return f"{val:{fmt}}{suffix}"


def render_report_tables(report: dict) -> str:
    lines: list[str] = []
    lines.append("=" * 114)
    lines.append(f"2x Strix Halo PR-2a/PR-2b Dual-Role + Ring Verification  (group={report['cluster_group']}, model={report['model']})")
    lines.append("=" * 114)
    hdr = (f"{'Phase':<22} {'Mode':<18} {'Placed':<13} {'Wall tok/s':>10} {'Pure tok/s':>10} "
           f"{'Lat p50/max ms':>16} {'TTFT p50':>9} {'IDs=':>6} {'Result':>6}")
    lines.append(hdr)
    lines.append("-" * 114)
    for ph in report["phases"]:
        m = ph["metrics"]
        mode_str = ",".join(f"{k}:{v}" for k, v in sorted((m.get("modes") or {}).items()))[:18]
        placed_str = ",".join(f"r{k}={v}" for k, v in sorted((m.get("placed") or {}).items()))[:13]
        lat_str = f"{_fmt(m.get('latency_ms_p50'), '.0f')}/{_fmt(m.get('latency_ms_max'), '.0f')}"
        ids_str = "n/a" if m.get("ids_equal") is None else ("YES" if m["ids_equal"] else "NO")
        lines.append(
            f"{ph['name']:<22} {mode_str:<18} {placed_str:<13} "
            f"{_fmt(m.get('wall_tok_s')):>10} {_fmt(m.get('pure_decode_tok_s')):>10} "
            f"{lat_str:>16} {_fmt(m.get('ttft_ms_p50'), '.0f', 'ms'):>9} {ids_str:>6} "
            f"{('PASS' if ph['ok'] else 'FAIL'):>6}"
        )
    lines.append("")
    lines.append("2x Pair vs 1x Solo Scaling Table")
    lines.append("-" * 92)
    lines.append(f"{'Width / Phase':<22} {'1x tok/s':>10} {'2x tok/s':>10} {'2x / 1x':>9} {'1x Lat p50':>12} {'2x Lat p50':>12}")
    lines.append("-" * 92)
    for row in report.get("scaling", []):
        lines.append(
            f"{row['label']:<22} {_fmt(row.get('solo_tok_s')):>10} {_fmt(row.get('pair_tok_s')):>10} "
            f"{_fmt(row.get('ratio'), '.2f', 'x'):>9} "
            f"{_fmt(row.get('solo_lat_ms'), '.0f', 'ms'):>12} {_fmt(row.get('pair_lat_ms'), '.0f', 'ms'):>12}"
        )
    lines.append("")
    inv = report["invariants"]
    lines.append("Invariants:")
    lines.append(f"  weight_reloads   : {inv['zero_reloads']['reloads']}  ({'PASS' if inv['zero_reloads']['ok'] else 'FAIL'})")
    lines.append(f"  whole_drafter    : {'MATCH' if inv['whole_drafter']['ok'] else 'MISMATCH'}  "
                 f"(via={','.join(inv['whole_drafter'].get('checked_via', [])) or 'none'})")
    lines.append(f"  usb4_integrity   : {inv['usb4_integrity']['status']}  "
                 f"(clean_lines={inv['usb4_integrity']['clean_lines']}, {'PASS' if inv['usb4_integrity']['ok'] else 'FAIL'})")
    lines.append(f"  dispatch_health  : refused={inv['dispatch']['refused']} unverified={inv['dispatch']['unverified']}  "
                 f"({'PASS' if inv['dispatch']['ok'] else 'FAIL'})")
    lines.append(f"VERDICT {'PASS' if report['ok'] else 'FAIL'}"
                 + (f" ({'; '.join(report['failures'])})" if report["failures"] else ""))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------- Main Driver


def run_verification(args) -> tuple[int, dict]:
    api_key = args.api_key_file.read_text(encoding="utf-8").strip() if args.api_key_file else None
    prompts = json.loads(args.prompts_file.read_text(encoding="utf-8")) if args.prompts_file else list(PROMPTS)
    if len(prompts) < 4:
        raise ValueError("need at least 4 distinct prompts for C=4 DP2 verification")

    router_url = args.router.rstrip("/")
    router_before = fresh_router_idle(router_url, api_key, args.settle_s)
    replicas = router_before.get("replicas") or []
    if len(replicas) != 2 or not all(r.get("healthy") for r in replicas):
        return 2, {"ok": False, "failures": [f"router requires 2 healthy replicas, got {len(replicas)}"]}
    if "adaptive_cluster" not in router_before:
        return 2, {"ok": False, "failures": ["router /router/status missing adaptive_cluster (start with --adaptive-cluster)"]}
    groups = {(r.get("cluster") or {}).get("group") for r in replicas}
    ranks = {(r.get("cluster") or {}).get("rank") for r in replicas}
    if groups != {args.cluster_group} or ranks != {0, 1}:
        return 2, {"ok": False, "failures": [f"expected cluster group={args.cluster_group!r} ranks={{0,1}}, got groups={groups} ranks={ranks}"]}
    if not all((r.get("cluster") or {}).get("can_split") for r in replicas):
        return 2, {"ok": False, "failures": ["both replicas must report cluster.can_split=true"]}

    model = resolve_model_id(router_url, args.model, api_key, args.timeout)
    rank0_url, rank1_url = derive_worker_urls(router_before, args.rank0, args.rank1)

    log0_before = inspect_log_text(read_log_safe(args.rank0_log)) if args.rank0_log else None
    log1_before = inspect_log_text(read_log_safe(args.rank1_log)) if args.rank1_log else None

    cap0 = cap1 = None
    initial_instances: dict[int, str] = {}
    if not args.no_direct_worker_probe and rank0_url and rank1_url:
        st0 = http_get_json(rank0_url, "/api/status", api_key=api_key, timeout=30.0)
        st1 = http_get_json(rank1_url, "/api/status", api_key=api_key, timeout=30.0)
        if st0.get("worker_instance_id"):
            initial_instances[0] = str(st0["worker_instance_id"])
        if st1.get("worker_instance_id"):
            initial_instances[1] = str(st1["worker_instance_id"])
        cap0 = http_get_json(rank0_url, "/v1/capabilities", api_key=api_key, timeout=30.0)
        cap1 = http_get_json(rank1_url, "/v1/capabilities", api_key=api_key, timeout=30.0)

    wd_ok, wd_errs, wd_summary = verify_whole_drafter_parity(
        cap0, cap1, log0_before, log1_before,
        expect_spec=not args.no_spec, allow_no_dfly=args.allow_no_dfly,
    )

    # Optional 1x solo baseline
    solo_data: dict[str, dict] = {}
    if args.solo_baseline:
        solo_data = json.loads(args.solo_baseline.read_text(encoding="utf-8"))
    elif args.solo:
        solo_url = args.solo.rstrip("/")
        solo_model = resolve_model_id(solo_url, args.model, api_key, args.timeout)
        send_stream_request(solo_url, solo_model, "Count from one to three.", 8, args.chat, args.timeout, api_key)
        for c in (1, 2, 4):
            evs, ws = run_burst(solo_url, solo_model, prompts, c, args.max_tokens, args.chat, args.timeout, api_key)
            sm = summarize_events(evs, ws)
            solo_data[f"C={c}"] = {"tok_s": sm["wall_tok_s"], "pure_decode_tok_s": sm["pure_decode_tok_s"],
                                   "latency_ms_p50": sm["latency_ms_p50"]}

    phases: list[dict] = []
    failures: list[str] = []
    exit_code = 0

    def record_failure(code: int, msg: str):
        nonlocal exit_code
        failures.append(msg)
        if exit_code == 0:
            exit_code = code

    # Warmup C=1 reference capture for 4 prompts (for exact ID comparison across DP2 / C=4 / rejoin)
    ref_ids: list[list[int]] = []
    for p_idx in range(4):
        fresh_router_idle(router_url, api_key, args.settle_s)
        ev = send_stream_request(router_url, model, prompts[p_idx], args.max_tokens, args.chat, args.timeout, api_key)
        if ev.get("error") or not ev.get("token_ids"):
            return 2, {"ok": False, "failures": [f"failed to capture C=1 reference IDs for prompt {p_idx}: {ev.get('error')}"]}
        ref_ids.append(ev["token_ids"])

    # Phase 1: C=1 TP2 (AR85 + Sharded DFly2)
    policy = router_before["adaptive_cluster"].get("policy") or {}
    dwell_ms = int(policy.get("rejoin_dwell_ms", 100))
    time.sleep((dwell_ms + args.rejoin_margin_ms) / 1000.0)
    st_c1_before = fresh_router_idle(router_url, api_key, args.settle_s)
    c1_trials = []
    for _ in range(args.trials):
        evs, ws = run_burst(router_url, model, [prompts[0]], 1, args.max_tokens, args.chat, args.timeout, api_key)
        c1_trials.append(summarize_events(evs, ws, [ref_ids[0]]))
    c1_m = c1_trials[len(c1_trials) // 2]
    st_c1_after = fresh_router_idle(router_url, api_key, args.settle_s)
    c1_errs = []
    if c1_m["modes"].get("lockstep_pair", 0) != 1:
        c1_errs.append(f"C=1 expected X-Strix-Cluster-Mode=lockstep_pair, got {c1_m['modes']}")
    if args.exact and not c1_m["ids_equal"]:
        c1_errs.append("C=1 token IDs diverged from C=1 reference")
        record_failure(3, c1_errs[-1])
    elif c1_errs:
        record_failure(4, "; ".join(c1_errs))
    phases.append({"name": "C=1 TP2 (AR85+DFly2)", "ok": not c1_errs, "errors": c1_errs, "metrics": c1_m})

    # Phase 2a: Live physical split C=1 -> C=2 (PR-2a)
    st_split_before = fresh_router_idle(router_url, api_key, args.settle_s)
    split_evs, split_ws = run_stagger_split(
        router_url, model, prompts[0], prompts[1],
        args.max_tokens, args.split_short_tokens, args.after_events,
        args.chat, args.timeout, api_key,
    )
    split_m = summarize_events(split_evs, split_ws)
    st_split_after = fresh_router_idle(router_url, api_key, args.settle_s)
    split_errs = []
    got_modes = [e.get("cluster_mode") for e in split_evs]
    got_places = {str(e.get("replica")) for e in split_evs}
    if got_modes != ["lockstep_pair", "replicated_dp"] or got_places != {"0", "1"}:
        split_errs.append(f"live split expected modes=['lockstep_pair','replicated_dp'] on {{0,1}}, got {got_modes} on {got_places}")
    pre_own = (st_split_before["replicas"][0].get("cluster_status") or {}).get("ownership")
    expect_join = 1 if pre_own == "local" else 0
    tr_ok, tr_errs = check_cluster_transition(st_split_before, st_split_after, expect_split=1, expect_join=expect_join)
    if not tr_ok:
        split_errs.extend(tr_errs)
    if split_errs:
        record_failure(4, "; ".join(split_errs))
    phases.append({"name": "C=1->2 Live Split", "ok": not split_errs, "errors": split_errs, "metrics": split_m})

    # Phase 2b: Simultaneous C=2 DP2 (1+1, 2x TURBO+DFly2)
    c2_trials = []
    for _ in range(args.trials):
        fresh_router_idle(router_url, api_key, args.settle_s)
        evs, ws = run_burst(router_url, model, prompts[:2], 2, args.max_tokens, args.chat, args.timeout, api_key)
        c2_trials.append(summarize_events(evs, ws, ref_ids[:2]))
    c2_m = c2_trials[len(c2_trials) // 2]
    st_c2_after = fresh_router_idle(router_url, api_key, args.settle_s)
    c2_errs = []
    if c2_m["placed"] != {"0": 1, "1": 1}:
        c2_errs.append(f"C=2 DP2 expected 1+1 placement {{'0':1,'1':1}}, got {c2_m['placed']}")
    # With arrival_gather_ms==0 and dwell elapsed, req 0 may enter lockstep_pair and req 1 immediately splits to DP2.
    c2_valid_modes = (
        c2_m["modes"] == {"replicated_dp": 2}
        or c2_m["modes"] == {"lockstep_pair": 1, "replicated_dp": 1}
    )
    if not c2_valid_modes:
        c2_errs.append(f"C=2 DP2 expected replicated_dp:2 (or 1+1 split), got {c2_m['modes']}")
    if any((r.get("cluster_status") or {}).get("ownership") != "local" for r in st_c2_after.get("replicas") or []):
        c2_errs.append("C=2 DP2 did not end in ownership=local on both ranks")
    if args.exact and not c2_m["ids_equal"]:
        c2_errs.append(f"C=2 DP2 exact mismatch ({c2_m['ids_matched']}/2)")
        record_failure(3, c2_errs[-1])
    elif c2_errs:
        record_failure(4, "; ".join(c2_errs))
    phases.append({"name": "C=2 DP2 (1+1)", "ok": not c2_errs, "errors": c2_errs, "metrics": c2_m})

    # Phase 3: C=4 DP2 (2+2)
    slots_per_worker = [int((r.get("capacity") or {}).get("slots_total") or 1) for r in replicas]
    c4_trials = []
    for _ in range(args.trials):
        fresh_router_idle(router_url, api_key, args.settle_s)
        evs, ws = run_burst(router_url, model, prompts[:4], 4, args.max_tokens, args.chat, args.timeout, api_key)
        c4_trials.append(summarize_events(evs, ws, ref_ids[:4]))
    c4_m = c4_trials[len(c4_trials) // 2]
    c4_m["slots_per_worker"] = slots_per_worker
    st_c4_after = fresh_router_idle(router_url, api_key, args.settle_s)
    c4_errs = []
    if c4_m["placed"] != {"0": 2, "1": 2}:
        c4_errs.append(f"C=4 DP2 expected 2+2 placement {{'0':2,'1':2}}, got {c4_m['placed']}")
    c4_valid_modes = (
        c4_m["modes"] == {"replicated_dp": 4}
        or c4_m["modes"] == {"lockstep_pair": 1, "replicated_dp": 3}
    )
    if not c4_valid_modes:
        c4_errs.append(f"C=4 DP2 expected replicated_dp:4 (or 1+3 split), got {c4_m['modes']}")
    if any((r.get("cluster_status") or {}).get("ownership") != "local" for r in st_c4_after.get("replicas") or []):
        c4_errs.append("C=4 DP2 did not end in ownership=local on both ranks")
    if args.exact and not c4_m["ids_equal"]:
        c4_errs.append(f"C=4 DP2 exact mismatch ({c4_m['ids_matched']}/4)")
        record_failure(3, c4_errs[-1])
    elif c4_errs:
        record_failure(4, "; ".join(c4_errs))
    phases.append({"name": "C=4 DP2 (2+2)", "ok": not c4_errs, "errors": c4_errs, "metrics": c4_m})

    # Phase 4: C=0 -> C=1 Rejoin (idle dwell -> local -> joint)
    st_rejoin_before = fresh_router_idle(router_url, api_key, args.settle_s)
    time.sleep((dwell_ms + args.rejoin_margin_ms) / 1000.0)
    rejoin_evs, rejoin_ws = run_burst(router_url, model, [prompts[0]], 1, args.max_tokens, args.chat, args.timeout, api_key)
    rejoin_m = summarize_events(rejoin_evs, rejoin_ws, [ref_ids[0]])
    st_rejoin_after = fresh_router_idle(router_url, api_key, args.settle_s)
    rejoin_errs = []
    if rejoin_m["modes"].get("lockstep_pair", 0) != 1:
        rejoin_errs.append(f"C=0->1 rejoin expected lockstep_pair:1, got {rejoin_m['modes']}")
    rj_tr_ok, rj_tr_errs = check_cluster_transition(st_rejoin_before, st_rejoin_after, expect_split=0, expect_join=1)
    if not rj_tr_ok:
        rejoin_errs.extend(rj_tr_errs)
    rejoin_ratio = (rejoin_m["wall_tok_s"] / c1_m["wall_tok_s"]) if c1_m["wall_tok_s"] > 0 else None
    rejoin_m["rejoin_vs_c1_ratio"] = rejoin_ratio
    if args.rejoin_min_ratio > 0 and (rejoin_ratio is None or rejoin_ratio < args.rejoin_min_ratio):
        rejoin_errs.append(f"rejoin speed ratio {rejoin_ratio:.3f} < --rejoin-min-ratio {args.rejoin_min_ratio:.3f}")
    if args.exact and not rejoin_m["ids_equal"]:
        rejoin_errs.append("C=0->1 rejoin token IDs diverged from C=1 reference")
        record_failure(3, rejoin_errs[-1])
    elif rejoin_errs:
        record_failure(4, "; ".join(rejoin_errs))
    phases.append({"name": "C=0->1 Rejoin TP2", "ok": not rejoin_errs, "errors": rejoin_errs, "metrics": rejoin_m})

    # Optional Phase 5: Ring Prefill probe
    ring_prompt = None
    if args.ring_prompt_file:
        ring_prompt = args.ring_prompt_file.read_text(encoding="utf-8")
    elif args.ring_prompt_tokens > 0:
        ring_prompt = ("Explain distributed tensor and context-parallel ring prefill scheduling. " *
                       max(1, args.ring_prompt_tokens // 8))
    if ring_prompt is not None:
        fresh_router_idle(router_url, api_key, args.settle_s)
        ring_evs, ring_ws = run_burst(router_url, model, [ring_prompt], 1, args.ring_max_tokens, args.chat, args.timeout, api_key)
        ring_m = summarize_events(ring_evs, ring_ws)
        st_ring_after = fresh_router_idle(router_url, api_key, args.settle_s)
        last_dec = (st_ring_after.get("adaptive_cluster") or {}).get("last") or {}
        ring_m["prefill_ring_advised"] = bool(last_dec.get("prefill_ring"))
        if ring_m["prompt_tokens"] and ring_m["prompt_tokens"][0] and ring_m["ttft_ms_p50"]:
            ring_m["prefill_tok_s"] = ring_m["prompt_tokens"][0] / (ring_m["ttft_ms_p50"] / 1000.0)
        phases.append({"name": "Ring Prefill Probe", "ok": True, "errors": [], "metrics": ring_m})

    # Final invariant checks
    router_after = fresh_router_idle(router_url, api_key, args.settle_s)
    final_instances: dict[int, str] = {}
    if not args.no_direct_worker_probe and rank0_url and rank1_url:
        st0_f = http_get_json(rank0_url, "/api/status", api_key=api_key, timeout=30.0)
        st1_f = http_get_json(rank1_url, "/api/status", api_key=api_key, timeout=30.0)
        if st0_f.get("worker_instance_id"):
            final_instances[0] = str(st0_f["worker_instance_id"])
        if st1_f.get("worker_instance_id"):
            final_instances[1] = str(st1_f["worker_instance_id"])
    log0_after = inspect_log_text(read_log_safe(args.rank0_log)) if args.rank0_log else None
    log1_after = inspect_log_text(read_log_safe(args.rank1_log)) if args.rank1_log else None

    zr_ok, zr_errs, zr_summary = verify_zero_reloads(
        initial_instances, final_instances, router_before, router_after,
        log0_before, log0_after, log1_before, log1_after,
    )
    sysfs = check_local_usb4_sysfs() if args.check_sysfs else None
    u4_ok, u4_errs, u4_summary = verify_usb4_integrity(
        log0_after, log1_after, require_clean_line=args.require_usb4_clean, sysfs=sysfs
    )
    rows_after = router_after.get("replicas") or []
    refused = sum(int(r.get("refused_at_dispatch", 0)) for r in rows_after)
    unverified = sum(int(r.get("unverified_at_dispatch", 0)) for r in rows_after)
    disp_ok = (refused == 0 and unverified == 0)

    if not wd_ok:
        record_failure(5, "whole_drafter: " + "; ".join(wd_errs))
    if not zr_ok:
        record_failure(5, "zero_reloads: " + "; ".join(zr_errs))
    if not u4_ok:
        record_failure(5, "usb4_integrity: " + "; ".join(u4_errs))
    if not disp_ok:
        record_failure(4, f"dispatch counters nonzero: refused={refused}, unverified={unverified}")

    scaling = []
    for label, key, metric in (
        ("C=1 (TP2 vs 1x)", "C=1", c1_m),
        ("C=2 (DP2 vs 1x)", "C=2", c2_m),
        ("C=4 (DP2 vs 1x)", "C=4", c4_m),
        ("C=0->1 Rejoin", "C=1", rejoin_m),
    ):
        s_row = solo_data.get(key) or {}
        s_tps = s_row.get("tok_s")
        p_tps = metric.get("wall_tok_s")
        scaling.append({
            "label": label,
            "solo_tok_s": s_tps,
            "pair_tok_s": p_tps,
            "ratio": (p_tps / s_tps) if (s_tps and p_tps) else None,
            "solo_lat_ms": s_row.get("latency_ms_p50"),
            "pair_lat_ms": metric.get("latency_ms_p50"),
        })

    report = {
        "schema": SCHEMA,
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "cluster_group": args.cluster_group,
        "model": model,
        "router": router_url,
        "rank0": rank0_url,
        "rank1": rank1_url,
        "phases": phases,
        "scaling": scaling,
        "invariants": {
            "zero_reloads": {"ok": zr_ok, "errors": zr_errs, **zr_summary},
            "whole_drafter": {"ok": wd_ok, "errors": wd_errs, **wd_summary},
            "usb4_integrity": {"ok": u4_ok, "errors": u4_errs, **u4_summary},
            "dispatch": {"ok": disp_ok, "refused": refused, "unverified": unverified},
        },
        "failures": failures,
    }
    return exit_code, report


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.print_launch:
        print(render_launch_commands(args))
        return 0
    if args.emit_policy:
        policy = build_policy_template(args.launch_profile)
        args.emit_policy.parent.mkdir(parents=True, exist_ok=True)
        args.emit_policy.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote adaptive-cluster + RingCurve policy template to {args.emit_policy}")
        return 0
    if args.dry_run:
        plan = {
            "schema": SCHEMA,
            "dry_run": True,
            "cluster_group": args.cluster_group,
            "phases": [
                "C=1 TP2 (AR85 + Sharded DFly2, lockstep_pair)",
                "C=1->2 Live Split (PR-2a stagger, joint -> local, 0 B state_tx)",
                "C=2 DP2 (1+1, 2x TURBO+DFly2, replicated_dp)",
                "C=4 DP2 (2+2, PR-2b multi-lane or 1-slot queued)",
                "C=0->1 Rejoin (idle dwell -> local -> joint, joins +1)",
            ] + (["Ring Prefill Probe"] if (args.ring_prompt_file or args.ring_prompt_tokens > 0) else []),
            "invariants": [
                "0 weight reloads (worker_instance_id stable, state_tx_bytes == 0, model_load delta == 0)",
                "matching whole_drafter on both ranks (/v1/capabilities + optional startup logs)",
                "usb4 integrity: clean (rank logs + optional Linux sysfs)",
                "refused_at_dispatch == 0 and unverified_at_dispatch == 0",
            ],
            "max_tokens": args.max_tokens,
            "trials": args.trials,
            "exact": args.exact,
        }
        print(json.dumps(plan, indent=2))
        return 0

    try:
        code, report = run_verification(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("VERDICT FAIL error")
        return 2
    if "phases" in report:
        print(render_report_tables(report))
    else:
        print(f"PRECONDITION FAIL: {'; '.join(report.get('failures', []))}")
        print("VERDICT FAIL precondition")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
