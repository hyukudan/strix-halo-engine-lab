#!/usr/bin/env python3
"""1x / 2x DP2 C=1, 2, 4, 8, 16, 32 cohort step-budget breakdown harness.

Measures and prints the exact cohort step-budget table across concurrency levels
C = 1, 2, 4, 8, 16, 32 for 1x single-node, 2x DP2 (`strix-router` over two workers),
or side-by-side `compare` (1x vs 2x DP2):

  - fixed_ms          Fixed per-step overhead from `ms = fixed_ms + row_ms * rows + lane_ms * lanes`
                      (exact `CycleLedger::fit` via `/api/status` `cycle_ledger` or `serve cycle` logs
                      when `STRIX_SERVE_RECEIPT=1`; clearly marked client OLS fallback otherwise)
  - row_ms            Marginal per-row step time (ms/row)
  - ttft_ms           Time-to-first-token (p50 / p95 ms)
  - pure_decode_tok_s Pure-decode aggregate tok/s (steady-state cycle-receipt decode rate when
                      available, plus committed-publication / SSE post-TTFT decode tok/s)
  - wall_clock_tok_s  End-to-end burst wall-clock tok/s (`total_output_tokens / burst_wall_s`)
  - ids_equal_all     True iff EVERY request in EVERY trial at concurrency C matches its C=1
                      greedy reference token-for-token (`matched/total`)

Standard library only (reuses `tools/serve_bench.py` cycle ledger & SSE parsers).

Exit codes:
  0  PASS
  2  Precondition / connectivity failure
  3  Token ID mismatch when `--strict-exact` is set
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time
import urllib.request

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import serve_bench as bench  # noqa: E402

SCHEMA = "strix.pair.cohort_budget.v1"

# 32 distinct prompts so C=32 runs without duplicate prompt collapse.
PROMPTS = [
    "Write a detailed essay about the history of the printing press and its effect on science.",
    "Explain step by step how a hash table handles collisions, with examples.",
    "Describe the water cycle in depth for a high school student.",
    "Write a long story about a lighthouse keeper who finds a message in a bottle.",
    "Explain how public key cryptography works and why it is secure.",
    "Describe the main causes and consequences of the industrial revolution.",
    "Write a thorough guide to planting and caring for a vegetable garden.",
    "Explain the theory of plate tectonics and the evidence that supports it.",
    "Write a detailed review of the ideas behind functional programming.",
    "Describe how the human immune system responds to a viral infection.",
    "Explain how a compiler turns source code into machine instructions.",
    "Write a long letter from a sailor describing a voyage across the Atlantic.",
    "Describe the life cycle of a star from nebula to its final state.",
    "Explain the principles of supply and demand with several examples.",
    "Write a detailed account of how bread is made from wheat to loaf.",
    "Explain how neural networks learn, including gradient descent.",
    "Write a detailed history of the bicycle and how its design changed over time.",
    "Explain how a relational database executes a join, with examples.",
    "Describe the ecology of a coral reef and the threats it faces.",
    "Write a long story about a clockmaker who repairs a clock that runs backwards.",
    "Explain how the TCP protocol provides reliable delivery over an unreliable network.",
    "Describe the causes and course of the French Revolution in depth.",
    "Write a thorough guide to learning a new language as an adult.",
    "Explain how vaccines train the immune system, with historical examples.",
    "Write a detailed review of the ideas behind object oriented design.",
    "Describe how glaciers form, move and shape the landscape.",
    "Explain how an operating system schedules processes and threads.",
    "Write a long diary of a traveller crossing a desert by caravan.",
    "Describe how photosynthesis converts light into chemical energy.",
    "Explain the basic ideas of game theory with several examples.",
    "Write a detailed account of how paper is made from wood pulp.",
    "Explain how a search engine indexes and ranks web pages.",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mode", choices=("1x", "2x-dp2", "compare"), default="1x",
                   help="benchmark topology: 1x single worker, 2x-dp2 router, or compare both (default: 1x)")
    p.add_argument("--url", help="target URL for 1x worker or 2x-dp2 router")
    p.add_argument("--solo", help="1x worker URL (for --mode compare)")
    p.add_argument("--router", help="2x DP2 router URL (for --mode compare or 2x-dp2)")
    p.add_argument("--workers", nargs=2, metavar=("WORKER_0", "WORKER_1"),
                   help="worker base URLs for 2x-dp2 /api/status cycle_ledger snapshots")
    p.add_argument("--log", type=Path, help="optional 1x server log path (STRIX_SERVE_RECEIPT=1)")
    p.add_argument("--worker-logs", nargs=2, type=Path, metavar=("LOG_0", "LOG_1"),
                   help="optional 2x DP2 worker log paths (STRIX_SERVE_RECEIPT=1)")
    p.add_argument("--concurrency", default="1,2,4,8,16,32",
                   help="comma-separated concurrency levels (default: 1,2,4,8,16,32)")
    p.add_argument("--max-tokens", type=int, default=128, help="decode tokens per request (default: 128)")
    p.add_argument("--trials", type=int, default=1, help="trials per concurrency level (default: 1)")
    p.add_argument("--model", default="auto", help="model id or 'auto' (first id from GET /v1/models)")
    p.add_argument("--prompts-file", type=Path, help="JSON array of >= max(concurrency) distinct prompts")
    p.add_argument("--chat", action="store_true", help="use /v1/chat/completions instead of /v1/completions")
    p.add_argument("--reference", type=Path, help="load pre-recorded C=1 reference token IDs JSON")
    p.add_argument("--save-reference", type=Path, help="save captured C=1 reference token IDs to JSON")
    p.add_argument("--strict-exact", action="store_true",
                   help="exit 3 if ids_equal_all is False at any concurrency")
    p.add_argument("--settle-s", type=float, default=10.0, help="idle settle timeout between bursts (default: 10)")
    p.add_argument("--timeout", type=float, default=600.0, help="per-request HTTP timeout seconds (default: 600)")
    p.add_argument("--api-key-file", type=Path, help="optional Bearer API key file")
    p.add_argument("--out", type=Path, help="write full JSON breakdown to this path")
    p.add_argument("--replay-json", type=Path, help="re-render tables from a saved JSON report and exit")
    p.add_argument("--dry-run", action="store_true", help="print planned sweep matrix and exit")
    args = p.parse_args(argv)

    levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    if not levels or min(levels) < 1:
        p.error("--concurrency must contain positive integers")
    args.levels = levels
    if args.trials < 1 or args.max_tokens < 2:
        p.error("--trials >= 1 and --max-tokens >= 2 required")
    if args.dry_run or args.replay_json:
        return args
    if args.mode == "1x":
        args.solo = args.solo or args.url
        if not args.solo:
            p.error("--url (or --solo) is required for --mode 1x")
    elif args.mode == "2x-dp2":
        args.router = args.router or args.url
        if not args.router:
            p.error("--url (or --router) is required for --mode 2x-dp2")
    else:
        if not args.solo or not args.router:
            p.error("--solo and --router are both required for --mode compare")
    return args


# ---------------------------------------------------------------------------------------------------------- HTTP utils


def http_get_json(base_url: str, path: str, api_key: str | None = None, timeout: float = 30.0) -> dict | None:
    url = base_url.rstrip("/") + path
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with bench._open_url(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def resolve_model_id(base_url: str, requested: str, api_key: str | None, timeout: float) -> str:
    if requested != "auto":
        return requested
    listed = http_get_json(base_url, "/v1/models", api_key=api_key, timeout=timeout) or {}
    data = listed.get("data") or []
    first = data[0] if data else None
    model = first.get("id") if isinstance(first, dict) else first
    if not model:
        raise RuntimeError(f"GET {base_url}/v1/models listed no model")
    return str(model)


def derive_dp2_workers(router_url: str, explicit: list[str] | None, api_key: str | None) -> list[str]:
    if explicit:
        return [w.rstrip("/") for w in explicit]
    st = http_get_json(router_url, "/router/status", api_key=api_key) or {}
    out = []
    for row in st.get("replicas") or []:
        ep = row.get("endpoint")
        if ep:
            out.append(ep if ep.startswith(("http://", "https://")) else f"http://{ep}")
    return out


def settle_idle(target_url: str, is_router: bool, api_key: str | None, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    path = "/router/status" if is_router else "/api/status"
    while True:
        st = http_get_json(target_url, path, api_key=api_key, timeout=min(15.0, timeout_s))
        if st is None:
            return
        if is_router:
            busy = int(st.get("queued", 0)) > 0 or any(
                int(r.get("inflight", 0)) > 0
                or int((r.get("capacity") or {}).get("slots_busy", 0)) > 0
                or int((r.get("capacity") or {}).get("queue_depth", 0)) > 0
                for r in (st.get("replicas") or [])
            )
        else:
            cap = st.get("capacity") or {}
            busy = int(cap.get("slots_busy", 0)) > 0 or int(cap.get("queue_depth", 0)) > 0
        if not busy or time.monotonic() >= deadline:
            return
        time.sleep(0.05)


def send_request(
    base_url: str,
    model: str,
    prompt: str | list[int],
    max_tokens: int,
    chat: bool,
    timeout: float,
    api_key: str | None = None,
) -> dict:
    endpoint = base_url.rstrip("/") + ("/v1/chat/completions" if chat else "/v1/completions")
    extra = {
        "model": model,
        "return_token_ids": True,
        "return_token_emissions": True,
    }
    body = bench.request_body(prompt, max_tokens, chat, extra)
    ev = bench.stream_request(endpoint, body, timeout, api_key=api_key)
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
        events[idx] = send_request(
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


# --------------------------------------------------------------------------------------------- Step-Budget Fit Helpers


def snapshot_ledgers(worker_urls: list[str], api_key: str | None) -> list[dict | None]:
    snaps = []
    for u in worker_urls:
        st = http_get_json(u, "/api/status", api_key=api_key, timeout=15.0)
        snaps.append(bench.find_ledger(st) if st else None)
    return snaps


def log_sizes(paths: list[Path | None]) -> list[int]:
    sizes = []
    for p in paths:
        try:
            sizes.append(p.stat().st_size if p and p.is_file() else 0)
        except OSError:
            sizes.append(0)
    return sizes


def read_log_slices(paths: list[Path | None], offsets: list[int]) -> list[str]:
    chunks = []
    for p, off in zip(paths, offsets):
        if p is None or not p.is_file():
            chunks.append("")
            continue
        try:
            with p.open("rb") as f:
                f.seek(off)
                chunks.append(f.read().decode("utf-8", errors="replace"))
        except OSError:
            chunks.append("")
    return chunks


def combine_ledger_deltas(
    ledgers_before: list[dict | None],
    ledgers_after: list[dict | None],
    log_slices: list[str],
) -> dict:
    """Compute step-budget fit (fixed_ms, row_ms, lane_ms) and steady-state pure-decode tok/s.

    Aggregates across 1 worker (1x) or 2 workers (2x DP2) using raw sufficient statistics
    (`fit_sums` from `CycleLedger` or parsed `serve cycle` lines).
    """
    raw_sums = dict(n=0.0, r=0.0, l=0.0, rr=0.0, rl=0.0, ll=0.0, y=0.0, ry=0.0, ly=0.0, yy=0.0)
    steady_tok_s_workers: list[float] = []
    total_cycles = 0
    source = "none"

    for before, after in zip(ledgers_before, ledgers_after):
        if not after or not isinstance(after.get("fit_sums"), dict):
            continue
        b_sums = (before or {}).get("fit_sums") or {}
        delta_n = float(after["fit_sums"].get("n", 0.0)) - float(b_sums.get("n", 0.0))
        if delta_n <= 0:
            continue
        source = "ledger"
        total_cycles += int(delta_n)
        for k in raw_sums:
            raw_sums[k] += float(after["fit_sums"].get(k, 0.0)) - float(b_sums.get(k, 0.0))
        steady, _, _ = bench.ledger_window(before, after, active=None)
        if steady.get("aggregate_tok_s") is not None:
            steady_tok_s_workers.append(float(steady["aggregate_tok_s"]))

    if source == "none" and any(log_slices):
        for text in log_slices:
            cycles = bench.parse_cycles(text)
            if not cycles:
                continue
            source = "log"
            total_cycles += len(cycles)
            cs = bench.cycle_sums(cycles)
            for k in raw_sums:
                raw_sums[k] += cs[k]
            steady = bench.steady_state(cycles, active=None)
            if steady.get("aggregate_tok_s") is not None:
                steady_tok_s_workers.append(float(steady["aggregate_tok_s"]))

    fit = bench.fit_from_sums(raw_sums) if total_cycles > 0 else None
    return {
        "source": source,
        "cycles": total_cycles,
        "fit": fit,
        "steady_decode_tok_s": sum(steady_tok_s_workers) if steady_tok_s_workers else None,
        "raw_sums": raw_sums,
    }


def client_pure_decode_tok_s(events: list[dict]) -> float | None:
    """Compute aggregate pure-decode tok/s (excluding TTFT/prefill) from server emissions or SSE timestamps."""
    bm = bench.burst_metrics(events)
    rates = []
    for r, ev in zip(bm["requests_detail"], events):
        if r.get("decode_tok_s") is not None:
            rates.append(float(r["decode_tok_s"]))
        elif r.get("tok_s") is not None:
            rates.append(float(r["tok_s"]))
        else:
            st = ev.get("strix") or {}
            if isinstance(st.get("decode_tokens_per_second"), (int, float)) and st["decode_tokens_per_second"] > 0:
                rates.append(float(st["decode_tokens_per_second"]))
    return sum(rates) if len(rates) == len(events) and rates else None


def fit_cross_concurrency_fallback(rows: list[dict], num_workers: int) -> tuple[float, float] | None:
    """Fallback OLS fit of per-worker step_ms ~= fixed_ms + row_ms * active_lanes when cycle receipts are off."""
    pts = []
    for row in rows:
        c = row["concurrency"]
        pure = row.get("pure_decode_tok_s")
        if not pure or pure <= 0:
            continue
        lanes_per_worker = max(1.0, float(c) / float(max(1, num_workers)))
        # Per-worker step_ms assuming ~1 committed token per active lane per step (or effective step duration):
        per_worker_tps = pure / float(max(1, num_workers))
        step_ms = 1000.0 * lanes_per_worker / per_worker_tps
        pts.append((lanes_per_worker, step_ms))
    if len(pts) < 2:
        return None
    n = float(len(pts))
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx <= 1e-9:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in pts)
    row_ms = sxy / sxx
    fixed_ms = my - row_ms * mx
    return fixed_ms, row_ms


# ---------------------------------------------------------------------------------------------------- Sweep Execution


def run_topology_sweep(
    label: str,
    target_url: str,
    worker_urls: list[str],
    worker_logs: list[Path | None],
    is_router: bool,
    model: str,
    prompts: list[str | list[int]],
    ref_ids: list[list[int]],
    levels: list[int],
    max_tokens: int,
    trials: int,
    chat: bool,
    settle_s: float,
    timeout: float,
    api_key: str | None,
) -> dict:
    # Warmup
    settle_idle(target_url, is_router, api_key, settle_s)
    send_request(target_url, model, "Count from one to three.", 8, chat, timeout, api_key)

    sweep_rows: list[dict] = []
    global_sums = dict(n=0.0, r=0.0, l=0.0, rr=0.0, rl=0.0, ll=0.0, y=0.0, ry=0.0, ly=0.0, yy=0.0)
    global_fit_source = "none"

    for c in levels:
        trial_records = []
        matched_total = 0
        expected_total = 0
        for trial in range(trials):
            settle_idle(target_url, is_router, api_key, settle_s)
            led_before = snapshot_ledgers(worker_urls, api_key)
            offsets = log_sizes(worker_logs)
            events, wall_s = run_burst(target_url, model, prompts, c, max_tokens, chat, timeout, api_key)
            for idx, ev in enumerate(events):
                if ev.get("error") or not ev.get("finished"):
                    raise RuntimeError(f"{label} C={c} trial={trial + 1} req={idx} failed: {ev.get('error')}")
            led_after = snapshot_ledgers(worker_urls, api_key)
            slices = read_log_slices(worker_logs, offsets)
            receipt = combine_ledger_deltas(led_before, led_after, slices)
            if receipt["source"] != "none":
                global_fit_source = receipt["source"]
                for k in global_sums:
                    global_sums[k] += receipt["raw_sums"][k]

            bm = bench.burst_metrics(events)
            ttft_ms_list = [1000.0 * r["ttft_s"] for r in bm["requests_detail"] if r["ttft_s"] is not None]
            client_pure = client_pure_decode_tok_s(events)
            pure_tps = receipt["steady_decode_tok_s"] if receipt["steady_decode_tok_s"] is not None else client_pure
            wall_tps = float(bm["output_tokens"]) / wall_s if wall_s > 0 else 0.0

            matched = 0
            for idx, ev in enumerate(events):
                if ev.get("token_ids") == ref_ids[idx % len(ref_ids)]:
                    matched += 1
            matched_total += matched
            expected_total += len(events)

            fit = receipt["fit"]
            trial_records.append({
                "trial": trial + 1,
                "tokens": int(bm["output_tokens"]),
                "wall_s": wall_s,
                "wall_clock_tok_s": wall_tps,
                "pure_decode_tok_s": pure_tps,
                "client_pure_decode_tok_s": client_pure,
                "steady_decode_tok_s": receipt["steady_decode_tok_s"],
                "ttft_ms_p50": bench.percentile(ttft_ms_list, 50),
                "ttft_ms_p95": bench.percentile(ttft_ms_list, 95),
                "fixed_ms": fit["fixed_ms"] if fit else None,
                "row_ms": fit["row_ms"] if fit else None,
                "lane_ms": fit["lane_ms"] if fit else None,
                "residual_sd": fit["residual_sd"] if fit else None,
                "fit_terms": fit["terms"] if fit else 0,
                "fit_cycles": receipt["cycles"],
                "fit_source": receipt["source"],
                "ids_matched": matched,
                "ids_total": len(events),
                "ids_equal_all": matched == len(events),
            })

        def _med(key: str):
            vals = [t[key] for t in trial_records if t[key] is not None]
            return statistics.median(vals) if vals else None

        fit_src = next((t["fit_source"] for t in trial_records if t["fit_source"] != "none"), "none")
        max_terms = max((t["fit_terms"] for t in trial_records), default=0)
        sweep_rows.append({
            "topology": label,
            "concurrency": c,
            "fixed_ms": _med("fixed_ms") if max_terms >= 2 else None,
            "row_ms": _med("row_ms") if max_terms >= 2 else None,
            "lane_ms": _med("lane_ms") if max_terms >= 2 else None,
            "step_ms_mean": _med("fixed_ms") if max_terms == 1 else None,
            "ttft_ms": _med("ttft_ms_p50"),
            "ttft_ms_p95": _med("ttft_ms_p95"),
            "pure_decode_tok_s": _med("pure_decode_tok_s"),
            "wall_clock_tok_s": _med("wall_clock_tok_s"),
            "ids_equal_all": matched_total == expected_total,
            "ids_matched": matched_total,
            "ids_total": expected_total,
            "fit_source": fit_src,
            "trials": trial_records,
        })

    # Global cross-concurrency fit (exact CycleLedger sums across all C if available, else OLS fallback)
    global_fit = None
    if global_sums["n"] > 0:
        global_fit = bench.fit_from_sums(global_sums)
        global_fit["source"] = global_fit_source
        # Backfill per-C rows whose burst had constant row/lane count (terms < 2) from the cross-C ledger fit.
        for row in sweep_rows:
            if row["fixed_ms"] is None:
                row["fixed_ms"] = global_fit["fixed_ms"]
                row["row_ms"] = global_fit["row_ms"]
                row["lane_ms"] = global_fit["lane_ms"]
                row["fit_source"] = f"{global_fit_source}_global"
    else:
        fb = fit_cross_concurrency_fallback(sweep_rows, num_workers=max(1, len(worker_urls)))
        if fb is not None:
            fixed_fb, row_fb = fb
            global_fit = {"fixed_ms": fixed_fb, "row_ms": row_fb, "lane_ms": 0.0,
                          "cycles": len(sweep_rows), "terms": 2, "source": "client_ols_fallback"}
            for row in sweep_rows:
                if row["fixed_ms"] is None:
                    row["fixed_ms"] = fixed_fb
                    row["row_ms"] = row_fb
                    row["fit_source"] = "client_ols_fallback"

    return {
        "topology": label,
        "target_url": target_url,
        "workers": worker_urls,
        "global_fit": global_fit,
        "rows": sweep_rows,
        "ids_equal_all": all(r["ids_equal_all"] for r in sweep_rows),
    }


# ---------------------------------------------------------------------------------------------------- Table Rendering


def _fmt(val, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return f"{val:{fmt}}{suffix}"


def render_budget_tables(report: dict) -> str:
    lines: list[str] = []
    lines.append("=" * 116)
    lines.append(f"Cohort Step-Budget Breakdown  (mode={report['mode']}, model={report['model']}, max_tokens={report['max_tokens']})")
    lines.append("=" * 116)
    hdr = (f"{'Topology':<9} {'C':>3} {'fixed_ms':>9} {'row_ms':>8} {'ttft_ms (p50/p95)':>19} "
           f"{'pure_decode tok/s':>17} {'wall_clock tok/s':>17} {'ids_equal_all':>14} {'fit_src':<12}")
    lines.append(hdr)
    lines.append("-" * 116)
    for topo in report["topologies"]:
        for r in topo["rows"]:
            ttft = f"{_fmt(r.get('ttft_ms'), '.1f')}/{_fmt(r.get('ttft_ms_p95'), '.1f')}"
            eq = f"{'PASS' if r['ids_equal_all'] else 'FAIL'} ({r['ids_matched']}/{r['ids_total']})"
            lines.append(
                f"{r['topology']:<9} {r['concurrency']:>3d} {_fmt(r.get('fixed_ms'), '.2f'):>9} "
                f"{_fmt(r.get('row_ms'), '.3f'):>8} {ttft:>19} "
                f"{_fmt(r.get('pure_decode_tok_s'), '.1f'):>17} {_fmt(r.get('wall_clock_tok_s'), '.1f'):>17} "
                f"{eq:>14} {r.get('fit_source', 'none'):<12}"
            )
        gf = topo.get("global_fit")
        if gf:
            lines.append(
                f"  -> {topo['topology']} global fit ({gf.get('source')}): "
                f"fixed_ms={_fmt(gf.get('fixed_ms'), '.2f')}  row_ms={_fmt(gf.get('row_ms'), '.3f')}  "
                f"lane_ms={_fmt(gf.get('lane_ms'), '.3f')}  cycles={gf.get('cycles', 0)}"
            )
        lines.append("-" * 116)

    if len(report["topologies"]) == 2:
        by_c_1x = {r["concurrency"]: r for r in report["topologies"][0]["rows"]}
        by_c_2x = {r["concurrency"]: r for r in report["topologies"][1]["rows"]}
        lines.append("")
        lines.append("2x DP2 vs 1x Scaling Summary")
        lines.append("-" * 92)
        lines.append(f"{'C':>3} {'1x pure':>11} {'2x pure':>11} {'pure 2x/1x':>11} "
                     f"{'1x wall':>11} {'2x wall':>11} {'wall 2x/1x':>11} {'ids_eq':>8}")
        lines.append("-" * 92)
        for c in sorted(set(by_c_1x) & set(by_c_2x)):
            a, b = by_c_1x[c], by_c_2x[c]
            pr = (b["pure_decode_tok_s"] / a["pure_decode_tok_s"]) if (a.get("pure_decode_tok_s") and b.get("pure_decode_tok_s")) else None
            wr = (b["wall_clock_tok_s"] / a["wall_clock_tok_s"]) if (a.get("wall_clock_tok_s") and b.get("wall_clock_tok_s")) else None
            eq = "PASS" if (a["ids_equal_all"] and b["ids_equal_all"]) else "FAIL"
            lines.append(
                f"{c:>3d} {_fmt(a.get('pure_decode_tok_s'), '.1f'):>11} {_fmt(b.get('pure_decode_tok_s'), '.1f'):>11} "
                f"{_fmt(pr, '.2f', 'x'):>11} {_fmt(a.get('wall_clock_tok_s'), '.1f'):>11} "
                f"{_fmt(b.get('wall_clock_tok_s'), '.1f'):>11} {_fmt(wr, '.2f', 'x'):>11} {eq:>8}"
            )
    lines.append(f"VERDICT {'PASS' if report['ok'] else 'FAIL'}"
                 + ("" if report["ids_equal_all"] else " (token ID mismatch)"))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------- Main Driver


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.replay_json:
        report = json.loads(args.replay_json.read_text(encoding="utf-8"))
        print(render_budget_tables(report))
        return 0 if report.get("ok") else 3
    if args.dry_run:
        print(json.dumps({
            "schema": SCHEMA,
            "dry_run": True,
            "mode": args.mode,
            "concurrency": args.levels,
            "max_tokens": args.max_tokens,
            "trials": args.trials,
            "metrics": ["fixed_ms", "row_ms", "ttft_ms", "pure_decode_tok_s", "wall_clock_tok_s", "ids_equal_all"],
        }, indent=2))
        return 0

    api_key = args.api_key_file.read_text(encoding="utf-8").strip() if args.api_key_file else None
    prompts = json.loads(args.prompts_file.read_text(encoding="utf-8")) if args.prompts_file else list(PROMPTS)
    max_c = max(args.levels)
    if len(prompts) < max_c:
        print(f"PRECONDITION need at least {max_c} distinct prompts, got {len(prompts)}", file=sys.stderr)
        return 2

    ref_endpoint = args.solo if args.mode in ("1x", "compare") else args.router
    model = resolve_model_id(ref_endpoint, args.model, api_key, args.timeout)

    if args.reference:
        saved = json.loads(args.reference.read_text(encoding="utf-8"))
        ref_ids = saved["ids"][:max_c]
        if len(ref_ids) < max_c:
            print(f"PRECONDITION reference file has only {len(ref_ids)} prompts, need {max_c}", file=sys.stderr)
            return 2
    else:
        ref_ids = []
        settle_idle(ref_endpoint, args.mode == "2x-dp2", api_key, args.settle_s)
        for i in range(max_c):
            ev = send_request(ref_endpoint, model, prompts[i], args.max_tokens, args.chat, args.timeout, api_key)
            if ev.get("error") or not ev.get("token_ids"):
                print(f"PRECONDITION failed to capture C=1 reference for prompt {i}: {ev.get('error')}", file=sys.stderr)
                return 2
            ref_ids.append(ev["token_ids"])
        if args.save_reference:
            args.save_reference.parent.mkdir(parents=True, exist_ok=True)
            args.save_reference.write_text(
                json.dumps({"model": model, "max_tokens": args.max_tokens, "ids": ref_ids}, indent=2) + "\n",
                encoding="utf-8",
            )

    topologies = []
    if args.mode in ("1x", "compare"):
        solo_url = args.solo.rstrip("/")
        topologies.append(run_topology_sweep(
            "1x", solo_url, [solo_url], [args.log], False, model, prompts, ref_ids,
            args.levels, args.max_tokens, args.trials, args.chat, args.settle_s, args.timeout, api_key,
        ))
    if args.mode in ("2x-dp2", "compare"):
        router_url = args.router.rstrip("/")
        workers = derive_dp2_workers(router_url, args.workers, api_key)
        wlogs = list(args.worker_logs) if args.worker_logs else [None] * len(workers)
        topologies.append(run_topology_sweep(
            "2x-dp2", router_url, workers, wlogs, True, model, prompts, ref_ids,
            args.levels, args.max_tokens, args.trials, args.chat, args.settle_s, args.timeout, api_key,
        ))

    all_eq = all(t["ids_equal_all"] for t in topologies)
    ok = all_eq or not args.strict_exact
    report = {
        "schema": SCHEMA,
        "ok": ok,
        "mode": args.mode,
        "model": model,
        "max_tokens": args.max_tokens,
        "trials": args.trials,
        "concurrency": args.levels,
        "ids_equal_all": all_eq,
        "topologies": topologies,
    }
    print(render_budget_tables(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
