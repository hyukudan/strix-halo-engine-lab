#!/usr/bin/env python3
"""Closed-burst load harness for the serving engines (CPU only, standard library only).

For every (concurrency C, max_tokens) pair it sends C streamed requests at once to an OpenAI-style completion
route and reports the metrics every serving change is judged on:

  steady-state aggregate tok/s  tokens emitted by all lanes in the decode cycles in which exactly
                                min(C, slots) lanes decoded and no prompt unit ran, divided by the time of those
                                cycles. Comes from the server's cycle receipts, never from client timestamps.
  per-request tok/s             per request (generated tokens - 1) / (last token time - first token time);
                                p50 and minimum over the burst.
  end-to-end tok/s              sum of output tokens / (last token of the burst - first arrival); TTFT p50/p95.
  context                       active lanes, physical / useful / padding rows per cycle, accepted tokens per
                                physical row (A/R), prompt tokens restored, slots, and the cost model
                                cycle_ms = fixed + row_ms * rows + lane_ms * lanes fitted on the burst's cycles.

Cycle receipts are read from the server log (--log, the bytes the burst appended) and/or from the status route
(--status-path, two snapshots subtracted). Two line forms are understood:

  serve cycle seq=.. lanes=.. rows=.. useful=.. pad=.. emitted=.. draft_rows=a/b/.. draft_ms=.. verify_ms=..
      host_ms=.. ms=.. prompt=0|1 begin_ns=.. end_ns=..        (strix/serve/cycle_receipt.hpp, STRIX_SERVE_RECEIPT=1)
      [admitted=.. forwards=.. solo=single/no_rows/wide/padding/alone/no_owner]   (optional; forwards = logical target executions)
  batch cycle sessions=.. groups=.. rows=.. solo=.. emitted=.. ms=.. begin_ns=.. end_ns=..   (older cycle log)

The older form has no prompt flag and no useful/padding split; the report says so instead of guessing.

A lever is accepted on the aggregate and the end-to-end numbers, never on the sum of per-request rates.
With C above the slot count the burst is min(C, slots) active requests plus queued ones; the report states it.

Examples:
  serve_bench.py --url http://127.0.0.1:8080 --prompt-file prompt.txt --concurrency 1,4,8,16 \\
      --max-tokens 128,512 --receipt --log server.log --out bench.json
  serve_bench.py --replay-events events.json --log server.log --concurrency 4 --max-tokens 128
  serve_bench.py --compare base.json --out candidate.json ...      (token ids identical? rates within noise?)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

SCHEMA = "strix.serve_bench.v1"
COHORT_REGIME_COSTS_SCHEMA = "strix.cohort_regime_costs.v1"
COHORT_REGIME_TIERS = ("exact", "fast", "turbo")
COHORT_REGIME_MAX_WIDE = 64
LEDGER_SCHEMA = "strix.serve.cycle_ledger.v1"
SERVE_CYCLE = re.compile(r"^.*?serve cycle (seq=.*)$", re.M)
BATCH_CYCLE = re.compile(r"^.*?batch cycle (sessions=.*)$", re.M)
PAIR = re.compile(r"(\w+)=(\S+)")
HOST_USAGE_COUNTERS = ("majflt", "minflt", "nivcsw", "process_page_faults", "thread_context_switches")
COHORT_COUNTERS = ("admission_ms", "prompt_ms", "prompt_rows", "spec_ms", "decision_ms", "commit_ms",
                   "queue_depth", "capacity_blocks", "physical_cap", "graph_captures", "graph_replays",
                   "eager_passes", "pass_rows", "h2d_bytes", "d2h_bytes", "d2d_bytes", "row_plan_ms",
                   "unaccounted_ms", *HOST_USAGE_COUNTERS)
RESTORED_KEYS = ("restored_tokens", "prefix_restored_tokens", "inflight_restored_tokens", "prompt_tokens_restored")
ID_KEYS = ("token_ids", "generated_ids")


class BenchError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------
# Cycle receipts


def _number(text):
    try:
        return int(text)
    except ValueError:
        try:
            value = float(text)
        except ValueError:
            return None
        return value if math.isfinite(value) else None


def parse_cycles(log):
    """Server log text -> list of cycles, in log order.

    Each cycle: lanes, rows, emitted, ms (numbers), useful / pad / prompt / draft_ms / verify_ms / host_ms /
    draft_rows (None when the line form does not carry them), begin_ns, end_ns, form ('serve' or 'batch').
    When the log holds 'serve cycle' lines they are used alone (an engine may print both forms for one cycle)."""
    cycles = []
    for line in SERVE_CYCLE.findall(log):
        fields = dict(PAIR.findall(line))
        values = {k: _number(v) for k, v in fields.items() if k != "draft_rows"}
        if any(values.get(k) is None for k in ("lanes", "rows", "useful", "pad", "emitted", "ms")):
            continue
        draft_rows = None
        if re.fullmatch(r"\d+(/\d+)*", fields.get("draft_rows", "")):
            draft_rows = [int(v) for v in fields["draft_rows"].split("/")]
        solo = None
        if re.fullmatch(r"\d+(/\d+)*", fields.get("solo", "")):
            solo = [int(v) for v in fields["solo"].split("/")]
        cycles.append(dict(form="serve", seq=values.get("seq"), lanes=values["lanes"], rows=values["rows"], useful=values["useful"],
                           pad=values["pad"], emitted=values["emitted"], ms=float(values["ms"]),
                           prompt=bool(values["prompt"]) if values.get("prompt") is not None else None,
                           draft_ms=values.get("draft_ms"), verify_ms=values.get("verify_ms"),
                           host_ms=values.get("host_ms"), draft_rows=draft_rows,
                           begin_ns=values.get("begin_ns"), end_ns=values.get("end_ns"),
                           admitted=values.get("admitted"), forwards=values.get("forwards"), solo=solo,
                           slot_digest=fields.get("slot_digest"), rng_digest=fields.get("rng_digest"),
                           **{k: values[k] for k in COHORT_COUNTERS if values.get(k) is not None
                              and (k not in HOST_USAGE_COUNTERS or values[k] >= 0)}))
    if cycles:
        return cycles
    for line in BATCH_CYCLE.findall(log):
        values = {k: _number(v) for k, v in PAIR.findall(line)}
        if any(values.get(k) is None for k in ("sessions", "rows", "emitted", "ms")):
            continue
        cycles.append(dict(form="batch", lanes=values["sessions"], rows=values["rows"], useful=None, pad=None,
                           emitted=values["emitted"], ms=float(values["ms"]), prompt=None, draft_ms=None,
                           verify_ms=None, host_ms=None, draft_rows=None,
                           begin_ns=values.get("begin_ns"), end_ns=values.get("end_ns")))
    return cycles


def parse_startup(log):
    startup = {}
    for line in log.splitlines():
        _, marker, payload = line.partition("serve startup ")
        if not marker:
            continue
        fields = dict(PAIR.findall(payload))
        if fields.get("stage") == "model_load":
            begin = _number(fields.get("begin_ns", ""))
            end = _number(fields.get("end_ns", ""))
            if type(begin) is int and type(end) is int and end >= begin >= 0:
                startup["model_load_ms"] = (end - begin) / 1e6
        ready = _number(fields.get("ready_ns", ""))
        first = _number(fields.get("first_token_ns", ""))
        if "ready_to_first_token_ms" not in startup and type(ready) is int and type(first) is int and first >= ready >= 0:
            startup.update(ready_ns=ready, first_token_ns=first, ready_to_first_token_ms=(first - ready) / 1e6)
    return startup or None


def fit_from_sums(s):
    """Least squares of ms = fixed + row_ms * rows + lane_ms * lanes from raw sums (same arithmetic as
    strix::serve::CycleLedger::fit). terms: 3 all identified; 2 rows and lanes moved together or one never moved
    (slope on the one that moved, rows first); 1 mean only; 0 no cycle."""
    out = dict(fixed_ms=0.0, row_ms=0.0, lane_ms=0.0, residual_sd=0.0, cycles=0, terms=0)
    n = s["n"]
    if not n >= 1:
        return out
    out["cycles"] = int(n)
    mr, ml, my = s["r"] / n, s["l"] / n, s["y"] / n
    srr, sll = max(0.0, s["rr"] - n * mr * mr), max(0.0, s["ll"] - n * ml * ml)
    srl, sry, sly = s["rl"] - n * mr * ml, s["ry"] - n * mr * my, s["ly"] - n * ml * my
    syy = max(0.0, s["yy"] - n * my * my)
    rows_moved, lanes_moved = srr > 1e-9 * max(1.0, s["rr"]), sll > 1e-9 * max(1.0, s["ll"])
    det = srr * sll - srl * srl
    if rows_moved and lanes_moved and det > 1e-9 * srr * sll:
        out.update(row_ms=(sry * sll - sly * srl) / det, lane_ms=(sly * srr - sry * srl) / det, terms=3)
    elif rows_moved:
        out.update(row_ms=sry / srr, terms=2)
    elif lanes_moved:
        out.update(lane_ms=sly / sll, terms=2)
    else:
        out["terms"] = 1
    out["fixed_ms"] = my - out["row_ms"] * mr - out["lane_ms"] * ml
    sse = max(0.0, syy - out["row_ms"] * sry - out["lane_ms"] * sly)
    out["residual_sd"] = math.sqrt(sse / (n - out["terms"])) if n > out["terms"] else 0.0
    return out


def cycle_sums(cycles):
    s = dict(n=0.0, r=0.0, l=0.0, rr=0.0, rl=0.0, ll=0.0, y=0.0, ry=0.0, ly=0.0, yy=0.0)
    for c in cycles:
        if not c["lanes"]:
            continue
        r, l, y = float(c["rows"]), float(c["lanes"]), float(c["ms"])
        s["n"] += 1
        s["r"] += r
        s["l"] += l
        s["rr"] += r * r
        s["rl"] += r * l
        s["ll"] += l * l
        s["y"] += y
        s["ry"] += r * y
        s["ly"] += l * y
        s["yy"] += y * y
    return s


def fit_cycles(cycles):
    return fit_from_sums(cycle_sums(cycles))


def _rate(tokens, ms):
    return tokens * 1000.0 / ms if ms > 0 else None


def _ratio(a, b):
    return a / b if b else None


def steady_state(cycles, active):
    """The steady-state window of one burst: cycles with exactly `active` lanes and no prompt unit.

    `active` None (slot count unknown) takes the largest lane count seen. Cycles whose line form has no prompt
    flag cannot be excluded for a prompt unit; prompt_flag reports 'receipt', 'unavailable' or 'none'."""
    if active is None:
        active = max((c["lanes"] for c in cycles), default=0)
    chosen = [c for c in cycles if c["lanes"] == active and c["prompt"] is not True]
    flags = {c["prompt"] is not None for c in chosen}
    ms = sum(c["ms"] for c in chosen)
    emitted = sum(c["emitted"] for c in chosen)
    rows = sum(c["rows"] for c in chosen)
    split = [c for c in chosen if c["useful"] is not None]
    count = len(chosen)
    measured = [c for c in chosen if type(c.get("forwards")) is int and c["forwards"] > 0]
    passes = sum(c["forwards"] for c in measured)
    return dict(
        active_lanes=active, cycles=count, emitted=emitted, window_ms=ms, aggregate_tok_s=_rate(emitted, ms),
        physical_rows_per_cycle=_ratio(rows, count),
        useful_rows_per_cycle=_ratio(sum(c["useful"] for c in split), len(split)) if split else None,
        padding_rows_per_cycle=_ratio(sum(c["pad"] for c in split), len(split)) if split else None,
        accepted_per_row=_ratio(emitted, rows), cycle_ms=_ratio(ms, count),
        prompt_flag="none" if not chosen else "receipt" if flags == {True} else "unavailable",
        passes=passes, pass_cycles=len(measured),
        tokens_per_pass=_ratio(sum(c["emitted"] for c in measured), passes),
        source="log")


def find_key(obj, key):
    """First value stored under `key` anywhere in a JSON value (depth first), else None."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_key(value, key)
            if found is not None:
                return found
    return None


def find_ledger(status):
    """The cycle ledger object inside a status document (or the document itself), else None."""
    if isinstance(status, dict) and status.get("schema") == LEDGER_SCHEMA:
        return status
    if isinstance(status, dict):
        for value in status.values():
            found = find_ledger(value)
            if found is not None:
                return found
    elif isinstance(status, list):
        for value in status:
            found = find_ledger(value)
            if found is not None:
                return found
    return None


def ledger_window(before, after, active):
    """Two cumulative ledger snapshots -> the burst's own steady-state row and fit (after - before)."""
    def buckets(ledger):
        return {b["lanes"]: b for b in (ledger or {}).get("by_lanes", [])}
    old, new = buckets(before), buckets(after)
    delta = {}
    for lanes, b in new.items():
        o = old.get(lanes, {})
        row = {k: b[k] - o.get(k, 0) for k in ("cycles", "physical_rows", "useful_rows", "emitted", "total_ms")}
        for key in ("passes", "pass_cycles", "pass_emitted"):
            row[key] = b.get(key, 0) - o.get(key, 0)
        if row["cycles"] > 0:
            delta[lanes] = row
    if active is None:
        active = max(delta, default=0)
    b = delta.get(active, dict(cycles=0, physical_rows=0, useful_rows=0, emitted=0, total_ms=0.0))
    sums = {k: after["fit_sums"][k] - (before or {}).get("fit_sums", {}).get(k, 0.0) for k in after["fit_sums"]}
    steady = dict(
        active_lanes=active, cycles=b["cycles"], emitted=b["emitted"], window_ms=b["total_ms"],
        aggregate_tok_s=_rate(b["emitted"], b["total_ms"]),
        physical_rows_per_cycle=_ratio(b["physical_rows"], b["cycles"]),
        useful_rows_per_cycle=_ratio(b["useful_rows"], b["cycles"]),
        padding_rows_per_cycle=_ratio(b["physical_rows"] - b["useful_rows"], b["cycles"]),
        accepted_per_row=_ratio(b["emitted"], b["physical_rows"]), cycle_ms=_ratio(b["total_ms"], b["cycles"]),
        prompt_flag="receipt" if b["cycles"] else "none", source="status",
        passes=b.get("passes", 0), pass_cycles=b.get("pass_cycles", 0),
        tokens_per_pass=_ratio(b.get("pass_emitted", 0), b.get("passes", 0)))
    depth = [a - o for a, o in zip(after["totals"]["draft_rows_by_depth"],
                                   (before or {}).get("totals", {}).get("draft_rows_by_depth", [0] * 64))]
    return steady, fit_from_sums(sums), depth


# ---------------------------------------------------------------------------------------------------------------
# Requests


def percentile(values, q):
    """Linear-interpolated percentile of a non-empty list (q in 0..100); None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    low = int(math.floor(position))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def peak_1s(times, chunk_token_counts):
    """Peak tokens in a half-open 1 s arrival window; None without measured counts for every chunk,
    or when arrivals span less than 1 s. Total usage cannot recover variable chunk sizes."""
    if (not times or not isinstance(chunk_token_counts, (list, tuple))
            or len(times) != len(chunk_token_counts)
            or any(type(n) is not int or n < 0 for n in chunk_token_counts)
            or max(times) - min(times) < 1.0):
        return None
    chunks, best, total, j = sorted(zip(times, chunk_token_counts)), 0, 0, 0
    for t, count in chunks:
        while j < len(chunks) and chunks[j][0] < t + 1.0:
            total += chunks[j][1]
            j += 1
        best = max(best, total)
        total -= count
    return float(best)


def peak_events_1s(events):
    """Pool measured chunks, never per-request usage ratios; incomplete measurements yield None."""
    times, counts = [], []
    traced = any(event.get("emission_trace_present") for event in events)
    for event in events:
        if traced:
            if (event.get("error") is not None or not event.get("emission_trace_valid")):
                return None
            times.extend(event["emission_times_ns"])
            counts.extend(event["emission_counts"])
            continue
        ts = event.get("token_times") or []
        if event.get("error") is not None or not ts:
            continue
        ns = event.get("chunk_token_counts")
        if not isinstance(ns, (list, tuple)) or len(ns) != len(ts):
            return None
        times.extend(ts)
        counts.extend(ns)
    if traced and times:
        origin = min(times)
        times = [(t - origin) / 1e9 for t in times]
    return peak_1s(times, counts)


def token_publications(event):
    """One clock and measured token counts for every publication group."""
    if event.get("emission_trace_present"):
        if event.get("emission_trace_valid"):
            ns = event["emission_times_ns"]
            times = [(t - ns[0]) / 1e9 for t in ns]
            return times, event["emission_counts"], "server_publications"
        return [], [], None
    times = event.get("token_times") or []
    counts = event.get("chunk_token_counts")
    if (times and isinstance(counts, (list, tuple)) and len(counts) == len(times)
            and all(type(n) is int and n > 0 for n in counts)
            and event.get("tokens") in (None, sum(counts))
            and all(a <= b for a, b in zip(times, times[1:]))):
        return times, counts, "client_measured_chunks"
    return [], [], None


def request_metrics(event):
    """TTFT uses client delivery time. Decode TPS and ITL use measured token publications."""
    times = event.get("token_times") or []
    tokens = event.get("tokens")
    if tokens is None:
        tokens = len(times)
    first, last = (times[0], times[-1]) if times else (None, None)
    finished = event.get("finished")
    if finished is None:
        finished = last
    # Keep the legacy content-chunk rate for old report consumers.
    rate = (tokens - 1) / (last - first) if tokens >= 2 and times and last > first else None
    stamps, counts, basis = token_publications(event)
    # The first publication may contain multiple tokens. Its entire group precedes the timed decode interval.
    decode = (sum(counts[1:]) / (stamps[-1] - stamps[0])
              if len(stamps) > 1 and stamps[-1] > stamps[0] else None)
    # Each token after the first contributes an interval. A shared publication stamp yields zero ITL.
    gaps = []
    for i, count in enumerate(counts):
        if i:
            gaps.append(stamps[i] - stamps[i - 1])
        gaps.extend([0.0] * (count - 1))
    return dict(tokens=tokens, arrival=event["arrival"], first_token=first, last_token=last, finished=finished,
                ttft_s=first - event["arrival"] if first is not None else None, tok_s=rate,
                decode_tok_s=decode, publication_basis=basis, itl_gaps_s=gaps,
                planned_offset_ms=event.get("planned_offset_ms"), prompt_index=event.get("prompt_index"),
                rng_digest=event.get("rng_digest"),
                peak_1s_tok_s=peak_events_1s([event]), prompt_tokens=event.get("prompt_tokens"),
                restored_tokens=event.get("restored_tokens"), ids_sha256=event.get("ids_sha256"),
                error=event.get("error"))


def burst_metrics(events):
    """The client side of one burst: end-to-end tok/s, TTFT and per-request rates."""
    requests = [request_metrics(e) for e in events]
    done = [r for r in requests if r["error"] is None and r["last_token"] is not None]
    tokens = sum(r["tokens"] for r in done)
    wall = max(r["finished"] for r in done) - min(r["arrival"] for r in requests) if done else None
    latency = [r["finished"] - r["arrival"] for r in done]
    text_times = [event.get("token_times") or () for event in events if event.get("error") is None]
    gaps = [b - a for times in text_times for a, b in zip(times, times[1:])]
    rates = [r["tok_s"] for r in done if r["tok_s"] is not None]
    ttft = [r["ttft_s"] for r in done]
    decoded = [r for r in requests if r["error"] is None and r["publication_basis"] is not None]
    # A mixed publication clock/transport would obscure the tail. Keep it visible on the per-request rows.
    bases = {r["publication_basis"] for r in decoded}
    decode_rates = [r["decode_tok_s"] for r in decoded if r["decode_tok_s"] is not None] if len(bases) == 1 else []
    itl = [gap for r in decoded for gap in r["itl_gaps_s"]] if len(bases) == 1 else []
    restored = [r["restored_tokens"] for r in done if r["restored_tokens"] is not None]
    return dict(
        requests=len(requests), failed=len(requests) - len(done), output_tokens=tokens, wall_s=wall,
        end_to_end_tok_s=tokens / wall if wall and wall > 0 else None,
        ttft_p50_s=percentile(ttft, 50), ttft_p95_s=percentile(ttft, 95),
        ttft_p99_s=percentile(ttft, 99), ttft_samples=len(ttft),
        itl_p99_s=percentile(itl, 99), itl_samples=len(itl), publication_bases=sorted(bases),
        per_request_decode_tok_s_p50=percentile(decode_rates, 50),
        per_request_decode_tok_s_min=min(decode_rates) if decode_rates else None,
        per_request_decode_samples=len(decode_rates),
        requests_detail=[{k: v for k, v in r.items() if k != "itl_gaps_s"} for r in requests],
        latency_p50_s=percentile(latency, 50), latency_p95_s=percentile(latency, 95), latency_p99_s=percentile(latency, 99),
        stream_gap_p50_s=percentile(gaps, 50), stream_gap_p95_s=percentile(gaps, 95),
        stream_gap_p99_s=percentile(gaps, 99),
        ttft_samples_s=ttft, latency_samples_s=latency,
        per_request_tok_s_p50=percentile(rates, 50), per_request_tok_s_min=min(rates) if rates else None,
        sum_per_request_tok_s=sum(rates) if rates else None,
        peak_1s_tok_s=peak_events_1s(events),
        prompt_tokens=sum(r["prompt_tokens"] or 0 for r in done),
        prompt_tokens_restored=sum(restored) if restored else None,
        ids_sha256=[r["ids_sha256"] for r in requests],
        errors=[r["error"] for r in requests if r["error"] is not None])


def burst_report(concurrency, max_tokens, events, cycles, slots, ledger_before=None, ledger_after=None,
                 limiting=None, startup=None):
    """Everything the report holds for one (C, max_tokens) burst."""
    active = min(concurrency, slots) if slots else None
    report = dict(concurrency=concurrency, max_tokens=max_tokens, slots=slots, slot_limit=limiting,
                  queued=concurrency - active if active is not None else None, client=burst_metrics(events),
                  startup=startup)
    depth = None
    if ledger_after is not None:
        report["steady"], report["fit"], depth = ledger_window(ledger_before, ledger_after, active)
    if cycles and (ledger_after is None or not report["steady"]["cycles"]):
        report["steady"], report["fit"] = steady_state(cycles, active), fit_cycles(cycles)
        with_depth = [c["draft_rows"] for c in cycles if c["draft_rows"]]
        depth = [sum(column) for column in zip(*with_depth)] if with_depth else None
    if "steady" not in report:
        report["steady"], report["fit"] = steady_state([], active), fit_from_sums(cycle_sums([]))
    counts = {}
    for event in events:
        offset = event.get("planned_offset_ms")
        if offset is not None:
            counts[offset] = counts.get(offset, 0) + 1
    report["arrival_mix"] = [dict(offset_ms=offset, requests=count) for offset, count in sorted(counts.items())]
    report["draft_rows_by_depth"] = depth
    report["log_cycles"] = len(cycles)
    report["observed_peak_lanes"] = max((c["lanes"] for c in cycles), default=None)
    report["cycle_digests"] = [{key: c.get(key) for key in ("seq", "lanes", "slot_digest", "rng_digest")}
                               for c in cycles if c.get("slot_digest") or c.get("rng_digest")]
    counters = {k: [c[k] for c in cycles if k in c] for k in COHORT_COUNTERS}
    report["cohort_work"] = {k: (max(values) if k in ("queue_depth", "physical_cap", "pass_rows") else sum(values))
                             for k, values in counters.items() if values
                             and (k not in HOST_USAGE_COUNTERS or len(values) == len(cycles))}
    if report["cohort_work"]:
        report["cohort_work"]["peak_live"] = max((c.get("admitted") or 0 for c in cycles), default=0)
        report["cohort_work"]["peak_step_rows"] = max((c["rows"] for c in cycles), default=0)
    report["prompt_cycles"] = sum(1 for c in cycles if c["prompt"]) if cycles else None
    return report


# ---------------------------------------------------------------------------------------------------------------
# Live client


def load_prompt_ids(path):
    with open(path, encoding="utf-8") as stream:
        ids = json.load(stream)
    if (not isinstance(ids, list) or not ids or
            any(type(token) is not int or not 0 <= token <= 0xffffffff for token in ids)):
        raise ValueError("expected a nonempty JSON array of unsigned 32-bit integers")
    return ids


def request_body(prompt, max_tokens, chat, extra):
    body = dict(max_tokens=max_tokens, temperature=0, stream=True, stream_options=dict(include_usage=True))
    if chat:
        body["messages"] = [dict(role="user", content=prompt)]
    else:
        body["prompt"] = prompt
    body.update(extra)
    return body


def _chunk_has_text(chunk):
    for choice in chunk.get("choices") or []:
        if choice.get("text"):
            return True
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content"):
            return True
    return False


def measured_chunk_tokens(chunk):
    """Count only per-token logprob entries aligned to this chunk's emitted text.

    Chat uses logprobs.content/reasoning_content; completions use logprobs.tokens.
    Arrays of alternatives, final usage, and cumulative token IDs are not counts.
    Unknown or unaligned entries make the chunk unmeasured, rather than estimated.
    """
    def aligned(entries, text, chat):
        if not isinstance(entries, list) or not entries:
            return None
        if chat:
            if not all(isinstance(e, dict) and isinstance(e.get("token"), str) for e in entries):
                return None
            spellings = [e["token"] for e in entries]
        else:
            if not all(isinstance(e, str) for e in entries):
                return None
            spellings = entries
        if "".join(spellings) == text:
            return len(entries)
        # Standard chat logprobs can spell byte-fallback tokens differently from
        # their decoded text. Their actual bytes still provide direct alignment.
        if chat and all(isinstance(e.get("bytes"), list) and
                        all(type(b) is int and 0 <= b <= 255 for b in e["bytes"]) for e in entries):
            raw = bytes(b for e in entries for b in e["bytes"])
            if raw.decode("utf-8", errors="replace") == text:
                return len(entries)
        return None

    total, measured = 0, False
    for choice in chunk.get("choices") or []:
        logprobs = choice.get("logprobs") or {}
        if not isinstance(logprobs, dict):
            return None
        if choice.get("text"):
            count = aligned(logprobs.get("tokens"), choice["text"], False)
            if count is None:
                return None
            total, measured = total + count, True
        delta = choice.get("delta") or {}
        for field in ("content", "reasoning_content"):
            if delta.get(field):
                count = aligned(logprobs.get(field), delta[field], True)
                if count is None:
                    return None
                total, measured = total + count, True
    return total if measured else None


def validate_emission_trace(trace, tokens):
    """Validate committed-token publications; their server clock is independent of client arrival time."""
    if not isinstance(trace, dict) or trace.get("clock") != "steady_ns" or trace.get("includes_stop_tokens") is not True:
        return None, "unsupported emission trace contract"
    events = trace.get("events")
    if not isinstance(events, list) or type(tokens) is not int or tokens < 0:
        return None, "missing emission events or final usage"
    times, counts = [], []
    for event in events:
        if (not isinstance(event, list) or len(event) != 2 or type(event[0]) is not int or event[0] < 0
                or type(event[1]) is not int or event[1] <= 0 or (times and event[0] < times[-1])):
            return None, "invalid or nonmonotonic emission event"
        times.append(event[0])
        counts.append(event[1])
    if sum(counts) != tokens:
        return None, "emission count differs from final usage"
    return (times, counts), None


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_loopback_url(url):
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urllib.parse.urlparse(url.strip())
    if (parsed.scheme or "").lower() not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP 30x redirects so Authorization headers can never be forwarded across hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

    def http_error_302(self, req, fp, code, msg, headers):
        if fp is not None:
            try:
                fp.close()
            except OSError:
                pass
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"redirect refused ({msg})",
            headers,
            None,
        )

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


# Never follow 30x redirects or consult HTTP_PROXY/HTTPS_PROXY env vars so loopback
# Bearer tokens and target allowlists cannot be bypassed.
_HTTP_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


def _open_url(request, timeout):
    return _HTTP_OPENER.open(request, timeout=timeout)


def _resolve_api_key(api_key=None, url=None):
    """Return explicit api_key or STRIX_API_KEY (loopback targets only); never OPENAI_API_KEY."""
    if api_key is not None:
        return api_key or None
    env_key = os.environ.get("STRIX_API_KEY") or None
    if url is not None and not _is_loopback_url(url):
        if env_key:
            parsed = urllib.parse.urlparse(url.strip())
            target = parsed.netloc or url
            print(
                f"serve_bench WARNING: ignoring STRIX_API_KEY for non-loopback target {target!r}; "
                "pass api_key explicitly (or --api-key) to authenticate remote targets",
                file=sys.stderr,
            )
        return None
    return env_key


def sse_data(response, *, is_cancelled=None):
    """Yield payloads from the serving API's one-line SSE data fields."""
    for line in response:
        if is_cancelled is not None and is_cancelled():
            break
        if line.startswith(b"data:"):
            yield line[5:].strip()
        if is_cancelled is not None and is_cancelled():
            break


def stream_request(url, body, timeout, clock=time.perf_counter, *, on_content=None,
                   api_key=None, is_cancelled=None, on_open=None):
    """Sends one streamed request and returns its event record (see request_metrics)."""
    event = dict(arrival=clock(), token_times=[], chunk_token_counts=[], tokens=None, error=None)
    if is_cancelled is not None and is_cancelled():
        event["cancelled"] = True
        return event
    headers = {"Content-Type": "application/json"}
    token = _resolve_api_key(api_key, url=url)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        with _open_url(request, timeout=timeout) as response:
            if on_open is not None:
                on_open(response)
            for key, header in (("replica", "X-Strix-Replica"), ("cluster_mode", "X-Strix-Cluster-Mode")):
                value = getattr(response, "headers", {}).get(header)
                if value:
                    event[key] = value
            for payload in sse_data(response, is_cancelled=is_cancelled):
                now = clock()
                if payload == b"[DONE]":
                    event["finished"] = now
                    break
                chunk = json.loads(payload)
                strix_chunk = chunk.get("strix")
                if isinstance(strix_chunk, dict):
                    event.setdefault("strix", {}).update(strix_chunk)
                timings_chunk = chunk.get("timings")
                if isinstance(timings_chunk, dict):
                    event.setdefault("timings", {}).update(timings_chunk)
                trace = find_key(strix_chunk, "token_emissions")
                if trace is not None:
                    event["emission_trace_present"] = True
                    event["emission_trace"] = trace
                if "error" in chunk:
                    event["error"] = "server error: " + json.dumps(chunk["error"])[:200]
                    break
                for choice in chunk.get("choices") or []:
                    if isinstance(choice, dict) and isinstance(choice.get("finish_reason"), str):
                        event["finish_reason"] = choice["finish_reason"]
                if _chunk_has_text(chunk):
                    event["token_times"].append(now)
                    if on_content is not None:
                        on_content(len(event["token_times"]))
                    count = measured_chunk_tokens(chunk)
                    if count is None:
                        event["chunk_token_counts"] = None
                    elif event["chunk_token_counts"] is not None:
                        event["chunk_token_counts"].append(count)
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("completion_tokens"), int):
                        event["tokens"] = usage["completion_tokens"]
                    if isinstance(usage.get("prompt_tokens"), int):
                        event["prompt_tokens"] = usage["prompt_tokens"]
                    details = usage.get("prompt_tokens_details")
                    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
                        event["cached_tokens"] = details["cached_tokens"]
                for key in RESTORED_KEYS:
                    value = find_key(chunk, key)
                    if isinstance(value, int) and not isinstance(value, bool):
                        event["restored_tokens"] = value
                        break
                sampling = find_key(strix_chunk, "sampling_receipt")
                if isinstance(sampling, dict) and isinstance(sampling.get("rng_digest"), str):
                    event["rng_digest"] = sampling["rng_digest"]
                for key in ID_KEYS:
                    ids = find_key(strix_chunk, key)
                    if isinstance(ids, list):
                        if all(type(token) is int and 0 <= token <= 0xffffffff for token in ids):
                            event["ids_count"] = len(ids)
                        event["ids_sha256"] = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
                        break
            if is_cancelled is not None and is_cancelled() and "finished" not in event:
                event["cancelled"] = True
    except (urllib.error.URLError, OSError, ValueError) as error:
        if is_cancelled is not None and is_cancelled():
            event["cancelled"] = True
        else:
            event["error"] = f"{type(error).__name__}: {error}"[:200]
    # A usage mismatch can reveal omitted textless/EOS tokens. Never distribute
    # those tokens over chunks or derive a count from final/cumulative metadata.
    if (event["chunk_token_counts"] is not None and event["tokens"] is not None
            and sum(event["chunk_token_counts"]) != event["tokens"]):
        event["chunk_token_counts"] = None
    if event.get("emission_trace_present"):
        measured, reason = validate_emission_trace(event.pop("emission_trace"), event["tokens"])
        event["emission_trace_valid"] = measured is not None
        event["emission_trace_reason"] = reason
        event["emission_peak_scope"] = "server committed publications, stop tokens included as in final usage"
        if measured is not None:
            ns, counts = measured
            # Pool integer stamps before subtracting one origin, avoiding long-uptime precision loss.
            event["emission_times_ns"] = ns
            event["emission_counts"] = counts
    return event


def run_burst(url, prompts, concurrency, max_tokens, chat, extra, timeout, offsets_ms=(0.0,), *, api_key=None):
    """Release requests at offsets from one barrier; return results in request order."""
    events = [None] * concurrency
    origin = 0.0

    def start():
        nonlocal origin
        origin = time.perf_counter()

    barrier = threading.Barrier(concurrency, action=start)

    def worker(index):
        prompt_index = index % len(prompts)
        body = request_body(prompts[prompt_index], max_tokens, chat, extra)
        offset = offsets_ms[index % len(offsets_ms)]
        try:
            barrier.wait(timeout=60)
        except threading.BrokenBarrierError:
            events[index] = dict(arrival=time.perf_counter(), error="request start barrier broken")
            return
        remaining = origin + offset / 1000 - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        events[index] = stream_request(url, body, timeout, api_key=api_key)
        events[index].update(planned_offset_ms=offset, prompt_index=prompt_index)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return events


def run_campaign(url, prompts, concurrency, count, max_tokens, chat, extra, timeout, mode, rate, offsets_ms=(0.0,),
                 *, api_key=None):
    if mode == "burst":
        return run_burst(url, prompts, concurrency, max_tokens, chat, extra, timeout, offsets_ms, api_key=api_key)
    if mode == "offline":
        return run_burst(url, prompts, count, max_tokens, chat, extra, timeout, offsets_ms, api_key=api_key)

    def send(index):
        prompt_index = index % len(prompts)
        event = stream_request(url, request_body(prompts[prompt_index], max_tokens, chat, extra), timeout,
                               api_key=api_key)
        event["prompt_index"] = prompt_index
        if mode == "open":
            event["planned_offset_ms"] = 1000 * index / rate
        return event

    # Closed load submits a replacement as soon as a worker finishes. Open load has a fixed launch schedule.
    with ThreadPoolExecutor(max_workers=concurrency if mode == "closed" else count) as pool:
        if mode == "closed":
            return list(pool.map(send, range(count)))
        origin = time.perf_counter()
        pending = []
        for i in range(count):
            delay = origin + i / rate - time.perf_counter()
            if delay > 0.0:
                time.sleep(delay)
            pending.append(pool.submit(send, i))
        return [request.result() for request in pending]


def get_status(base, path, timeout=30, api_key=None):
    try:
        headers = {}
        target = base + path
        token = _resolve_api_key(api_key, url=target)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(target, headers=headers)
        with _open_url(request, timeout=timeout) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None


def read_from(path, offset):
    with open(path, "rb") as stream:
        stream.seek(offset)
        return stream.read().decode("utf-8", "replace")


def file_size(path):
    with open(path, "rb") as stream:
        stream.seek(0, 2)
        return stream.tell()


# ---------------------------------------------------------------------------------------------------------------
# Report


def _fmt(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_table(bursts):
    """The metrics table, one row per burst (markdown)."""
    lines = ["| C | max_tokens | active+queued | peak lanes | arrival offsets ms | steady agg tok/s | req decode tok/s p50 | req decode tok/s min | e2e tok/s "
             "| TTFT p50 s | TTFT p95 s | TTFT p99 s | ITL p99 s | tokens/pass | rows phys/useful/pad | A/R | cycle ms "
             "| ready to first ms | restored | fit fixed+row*R+lane*L ms |", "|" + "---|" * 20]
    for b in bursts:
        s, c, f = b["steady"], b["client"], b["fit"]
        lanes = (f"{s['active_lanes']}+{b['queued']}" if b["queued"] is not None else f"{s['active_lanes']}+?")
        rows = "/".join(_fmt(s[k]) for k in ("physical_rows_per_cycle", "useful_rows_per_cycle", "padding_rows_per_cycle"))
        fit = (f"{f['fixed_ms']:.1f}+{f['row_ms']:.2f}R+{f['lane_ms']:.2f}L (sd {f['residual_sd']:.1f}, n={f['cycles']}, "
               f"terms={f['terms']})" if f["cycles"] else "n/a")
        offsets = b["arrival_mix"]
        mix = ", ".join(f"{a['offset_ms']:g} × {a['requests']}" for a in offsets[:4])
        if len(offsets) > 4:
            mix += f", … ({len(offsets)} offsets)"
        if not mix:
            mix = "n/a"
        startup_ms = (b["startup"] or {}).get("ready_to_first_token_ms")
        lines.append(
            f"| {b['concurrency']} | {b['max_tokens']} | {lanes} | {_fmt(b['observed_peak_lanes'], 0)} | {mix} | "
            f"{_fmt(s['aggregate_tok_s'])} | "
            f"{_fmt(c['per_request_decode_tok_s_p50'])} | {_fmt(c['per_request_decode_tok_s_min'])} | {_fmt(c['end_to_end_tok_s'])} | "
            f"{_fmt(c['ttft_p50_s'], 3)} | {_fmt(c['ttft_p95_s'], 3)} | {_fmt(c['ttft_p99_s'], 3)} | "
            f"{_fmt(c['itl_p99_s'], 3)} | {_fmt(s['tokens_per_pass'], 2)} | {rows} | {_fmt(s['accepted_per_row'], 2)} | "
            f"{_fmt(s['cycle_ms'])} | {_fmt(startup_ms, 3)} | {c['prompt_tokens_restored'] if c['prompt_tokens_restored'] is not None else 'n/a'} | "
            f"{fit} |")
    return "\n".join(lines)


def format_notes(bursts):
    notes = []
    for b in bursts:
        tag = f"C={b['concurrency']} max_tokens={b['max_tokens']}"
        s = b["steady"]
        if b["queued"]:
            notes.append(f"{tag}: {s['active_lanes']} active + {b['queued']} queued ({b['slots']} slots"
                         + (f", limited by {b['slot_limit']}" if b["slot_limit"] else "") + ").")
        if b["slots"] is None:
            notes.append(f"{tag}: slot count unknown; the steady window is the largest lane count seen.")
        if not s["cycles"]:
            notes.append(f"{tag}: no cycle receipt in the steady window; the aggregate is not reported "
                         "(client timestamps are not a substitute).")
        elif s["prompt_flag"] == "unavailable":
            notes.append(f"{tag}: the cycle lines carry no prompt flag; cycles next to a prompt unit are included "
                         "and useful/padding rows are unknown.")
        if b["fit"]["cycles"] and b["fit"]["terms"] < 3:
            notes.append(f"{tag}: rows and lanes did not move independently (terms={b['fit']['terms']}); "
                         "the row and lane slopes are not separated in this burst.")
        if b["client"]["failed"]:
            notes.append(f"{tag}: {b['client']['failed']} request(s) failed: {b['client']['errors'][0]}")
    return notes


def compare(base, candidate, noise_pct):
    """Receipt on/off (or any A/B) check: identical token ids per request and rates within noise_pct."""
    rows, ok = [], True
    by_key = {(b["concurrency"], b["max_tokens"]): b for b in base["bursts"]}
    for b in candidate["bursts"]:
        a = by_key.get((b["concurrency"], b["max_tokens"]))
        if a is None:
            continue
        ids_a, ids_b = a["client"]["ids_sha256"], b["client"]["ids_sha256"]
        known = all(i is not None for i in ids_a + ids_b) and bool(ids_a)
        # A burst's requests are interchangeable when they share a prompt: compare as sorted lists.
        same = known and sorted(ids_a) == sorted(ids_b)
        row = dict(concurrency=b["concurrency"], max_tokens=b["max_tokens"],
                   ids="identical" if same else "different" if known else "unavailable")
        for name, pick in (("end_to_end", lambda x: x["client"]["end_to_end_tok_s"]),
                           ("aggregate", lambda x: x["steady"]["aggregate_tok_s"])):
            old, new = pick(a), pick(b)
            row[name + "_delta_pct"] = (new - old) * 100.0 / old if old and new is not None else None
        deltas = [row[k] for k in ("end_to_end_delta_pct", "aggregate_delta_pct") if row[k] is not None]
        row["within_noise"] = bool(deltas) and all(abs(d) <= noise_pct for d in deltas)
        ok = ok and same and row["within_noise"]
        rows.append(row)
    return dict(noise_pct=noise_pct, rows=rows, verdict="PASS" if ok and rows else "FAIL")


def _detect_git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _burst_ns_per_token(burst):
    """Return steady-state nanoseconds per committed token for one burst, or (None, reason)."""
    client = burst.get("client") or {}
    if client.get("failed"):
        return None, "failed_requests"
    steady = burst.get("steady") or {}
    width = burst.get("concurrency")
    if type(width) is not int or width < 1 or width > COHORT_REGIME_MAX_WIDE:
        return None, "unsupported_width"
    if steady.get("active_lanes") != width:
        return None, "partial_active_lanes"
    cycles = steady.get("cycles")
    emitted = steady.get("emitted")
    window_ms = steady.get("window_ms")
    if not (isinstance(cycles, int) and cycles > 0 and isinstance(emitted, int) and emitted > 0
            and isinstance(window_ms, (int, float)) and math.isfinite(window_ms) and window_ms > 0.0):
        return None, "missing_steady_receipt"
    ns = (float(window_ms) * 1_000_000.0) / float(emitted)
    if not math.isfinite(ns) or ns <= 0.0:
        return None, "invalid_cost"
    return ns, None


def _burst_ids_signature(burst):
    ids = (burst.get("client") or {}).get("ids_sha256")
    if not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item for item in ids):
        return None
    return sorted(ids)


def emit_cohort_regime_costs(incumbent_reports, candidate_reports, *, tier="exact",
                             model="", gpu_arch="", commit=None):
    """Build a STRIX_SERVE_COHORT_REGIME_COSTS receipt from paired incumbent (off) vs candidate (on) runs.

    Accepts one or more serve_bench.py JSON reports per arm (e.g. ABBA replicates) and aggregates steady-state
    nanoseconds per committed token via the median at each concurrency width C in 1..64.
    For tier='exact', requires identical sorted token-ID sha256 lists across every paired burst at width C
    (fail-closed: mismatched or unavailable IDs exclude that width from the emitted cost string).
    """
    if tier not in COHORT_REGIME_TIERS:
        raise ValueError(f"unsupported tier {tier!r}; expected one of {COHORT_REGIME_TIERS}")
    if not incumbent_reports or not candidate_reports:
        raise ValueError("at least one --incumbent and one --candidate report are required")

    def collect(reports):
        by_width = {}
        for report in reports:
            for burst in report.get("bursts", ()):
                width = burst.get("concurrency")
                if type(width) is not int or width < 1 or width > COHORT_REGIME_MAX_WIDE:
                    continue
                bucket = by_width.setdefault(width, dict(samples=[], max_tokens=set(), ids=[], rejections=[]))
                max_tokens = burst.get("max_tokens")
                if max_tokens is not None:
                    bucket["max_tokens"].add(max_tokens)
                ns, reason = _burst_ns_per_token(burst)
                if reason is not None:
                    bucket["rejections"].append(reason)
                    continue
                bucket["samples"].append(ns)
                bucket["ids"].append(_burst_ids_signature(burst))
        return by_width

    inc_map = collect(incumbent_reports)
    cand_map = collect(candidate_reports)
    widths = []
    entries = []
    for width in sorted(set(inc_map) & set(cand_map)):
        inc = inc_map[width]
        cand = cand_map[width]
        combined_max_tokens = inc["max_tokens"] | cand["max_tokens"]
        if len(combined_max_tokens) > 1:
            raise ValueError(
                f"width C={width} mixes multiple max_tokens values across arms: {sorted(combined_max_tokens)}")
        record = dict(
            width=width,
            max_tokens=next(iter(combined_max_tokens)) if combined_max_tokens else None,
            incumbent_samples=len(inc["samples"]),
            candidate_samples=len(cand["samples"]),
            incumbent_ns=None,
            candidate_ns=None,
            delta_pct=None,
            winner="incumbent",
            identity="unavailable",
            admitted=False,
            reason="ok",
            rejections=dict(
                incumbent=list(inc["rejections"]),
                candidate=list(cand["rejections"]),
            ),
        )
        if not inc["samples"] or not cand["samples"]:
            record["reason"] = "missing_valid_samples"
            widths.append(record)
            continue
        if inc["rejections"] or cand["rejections"]:
            record["reason"] = "rejected_bursts"
            widths.append(record)
            continue
        inc_ids = inc["ids"]
        cand_ids = cand["ids"]
        if all(sig is not None for sig in inc_ids + cand_ids):
            ref = inc_ids[0]
            same = all(sig == ref for sig in inc_ids[1:] + cand_ids)
            record["identity"] = "identical" if same else "different"
        inc_ns = max(1, int(round(statistics.median(inc["samples"]))))
        cand_ns = max(1, int(round(statistics.median(cand["samples"]))))
        record["incumbent_ns"] = inc_ns
        record["candidate_ns"] = cand_ns
        record["delta_pct"] = (cand_ns - inc_ns) * 100.0 / inc_ns
        record["winner"] = "candidate" if cand_ns < inc_ns else "incumbent"
        if tier == "exact" and record["identity"] != "identical":
            record["reason"] = f"exact_identity_{record['identity']}"
            widths.append(record)
            continue
        record["admitted"] = True
        entries.append(f"{tier}/{width}:{inc_ns}:{cand_ns}")
        widths.append(record)

    resolved_commit = commit if commit else _detect_git_commit()
    costs_str = ",".join(entries)
    arch_label = gpu_arch or "unknown-arch"
    model_label = model or "unknown-model"
    cpp_seed_comment = (
        f"// Receipt: commit={resolved_commit} model={model_label} gpu_arch={arch_label} tier={tier} "
        f"arms=incumbent:{len(incumbent_reports)},candidate:{len(candidate_reports)}\n"
        f"// STRIX_SERVE_COHORT_REGIME_COSTS=\"{costs_str}\""
    )
    return dict(
        schema=COHORT_REGIME_COSTS_SCHEMA,
        tier=tier,
        model=model,
        gpu_arch=gpu_arch,
        commit=resolved_commit,
        incumbent_arms=len(incumbent_reports),
        candidate_arms=len(candidate_reports),
        costs=costs_str,
        cpp_seed_comment=cpp_seed_comment,
        widths=widths,
    )


# ---------------------------------------------------------------------------------------------------------------
# Entry point


def int_list(text):
    values = [int(v) for v in text.split(",") if v.strip()]
    if not values or any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("expected positive integers separated by commas")
    return values


def arrival_offsets(text):
    try:
        offsets = [float(v) for v in text.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated arrival offsets in ms") from error
    if any(not math.isfinite(v) or v < 0 for v in offsets) or min(offsets) != 0:
        raise argparse.ArgumentTypeError("arrival offsets must be finite, nonnegative, and include zero")
    return offsets


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", help="server base URL, e.g. http://127.0.0.1:8080")
    p.add_argument("--path", default=None, help="completion route (default /v1/completions, or /v1/chat/completions with --chat)")
    p.add_argument("--chat", action="store_true", help="send chat messages instead of a prompt string")
    prompt = p.add_mutually_exclusive_group()
    prompt.add_argument("--prompt-file", action="append", default=[], help="UTF-8 prompt file; repeat to cycle prompts over the burst")
    prompt.add_argument("--prompt-ids-file", action="append", default=[],
                        help="JSON array of token IDs for completions; repeat to cycle prompts over the burst")
    p.add_argument("--concurrency", type=int_list, default=[1, 4, 8, 16])
    p.add_argument("--max-tokens", type=int_list, default=[128])
    p.add_argument("--arrival-offsets-ms", type=arrival_offsets, default=[0.0],
                   help="repeat a comma-separated list of client arrival offsets within each burst")
    p.add_argument("--token-emissions", action=argparse.BooleanOptionalAction, default=True,
                   help="request committed-token timestamps (omit the extension with --no-token-emissions)")
    p.add_argument("--workload", choices=("burst", "closed", "open", "offline"), default="burst")
    p.add_argument("--requests", type=int, help="request count for closed, open or offline load")
    p.add_argument("--arrival-rate", type=float, help="requests per second for open load")
    p.add_argument("--warmup", type=int, default=0, help="unmeasured requests before sampling each regime")
    p.add_argument("--receipt", action="store_true", help="require cycle receipts (fail when the steady window is empty)")
    p.add_argument("--log", help="server log file (local); the bytes each burst appends are parsed for cycle lines")
    p.add_argument("--status-path", help="status route that carries the cycle ledger and the slot count")
    p.add_argument("--slots", type=int, help="server slot count (default: slots_total of the status route)")
    p.add_argument("--body-extra", default="{}", help="JSON object merged into every request body")
    p.add_argument("--api-key", default=None, help="explicit Bearer token for authenticated/remote targets (overrides STRIX_API_KEY)")
    p.add_argument("--timeout", type=float, default=1800.0, help="per-request timeout in seconds")
    p.add_argument("--settle", type=float, default=0.5, help="seconds to wait after a burst before reading the log")
    p.add_argument("--out", help="write the full result as JSON")
    p.add_argument("--replay-events", help="offline: JSON list of request event records for one burst (no server)")
    p.add_argument("--compare", help="baseline result JSON: report identical token ids and rate deltas")
    p.add_argument("--noise-pct", type=float, default=1.0, help="allowed rate change for --compare (default 1 %%)")
    p.add_argument("--emit-cohort-regime-costs", action="store_true",
                   help="offline: emit STRIX_SERVE_COHORT_REGIME_COSTS from paired --incumbent / --candidate JSONs")
    p.add_argument("--incumbent", action="append", default=[],
                   help="incumbent (STRIX_SERVE_COHORT_REGIMES=off) serve_bench JSON; repeat for ABBA replicates")
    p.add_argument("--candidate", action="append", default=[],
                   help="candidate (STRIX_SERVE_COHORT_REGIMES=on) serve_bench JSON; repeat for ABBA replicates")
    p.add_argument("--tier", choices=COHORT_REGIME_TIERS, default="exact",
                   help="tier prefix for --emit-cohort-regime-costs (default: exact)")
    p.add_argument("--model", default="", help="model name metadata for --emit-cohort-regime-costs")
    p.add_argument("--gpu-arch", default="", help="GPU arch metadata (e.g. gfx1151) for --emit-cohort-regime-costs")
    p.add_argument("--commit", default=None, help="receipt commit hash override for --emit-cohort-regime-costs")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.emit_cohort_regime_costs:
        if not args.incumbent or not args.candidate:
            raise SystemExit("--emit-cohort-regime-costs requires at least one --incumbent and one --candidate JSON")
        incumbent_reports = []
        for path in args.incumbent:
            with open(path, encoding="utf-8") as stream:
                incumbent_reports.append(json.load(stream))
        candidate_reports = []
        for path in args.candidate:
            with open(path, encoding="utf-8") as stream:
                candidate_reports.append(json.load(stream))
        try:
            emitted = emit_cohort_regime_costs(
                incumbent_reports, candidate_reports,
                tier=args.tier, model=args.model, gpu_arch=args.gpu_arch, commit=args.commit)
        except ValueError as error:
            raise SystemExit(f"--emit-cohort-regime-costs: {error}") from error
        print(emitted["cpp_seed_comment"])
        print(f"STRIX_SERVE_COHORT_REGIME_COSTS={emitted['costs']}")
        if args.out:
            with open(args.out, "w", encoding="utf-8") as stream:
                json.dump(emitted, stream, indent=1)
                stream.write("\n")
        return 0 if emitted["costs"] else 1
    try:
        extra = json.loads(args.body_extra)
        if not isinstance(extra, dict):
            raise ValueError("not an object")
    except ValueError as error:
        raise SystemExit(f"--body-extra: {error}")
    if args.warmup < 0 or (args.workload != "burst" and (args.requests is None or args.requests < 1)):
        raise SystemExit("warmup must be nonnegative and non-burst workloads require a positive --requests")
    if args.workload == "open" and (args.arrival_rate is None or not math.isfinite(args.arrival_rate) or
                                    args.arrival_rate <= 0):
        raise SystemExit("open load requires a finite positive --arrival-rate")
    if args.workload in ("closed", "open") and args.arrival_offsets_ms != [0.0]:
        raise SystemExit("custom arrival offsets apply to burst and offline workloads")
    if args.token_emissions:
        extra.setdefault("return_token_emissions", True)
    bursts = []
    if args.replay_events:
        with open(args.replay_events, encoding="utf-8") as stream:
            events = json.load(stream)
        log = read_from(args.log, 0) if args.log else ""
        bursts.append(burst_report(args.concurrency[0] if len(args.concurrency) == 1 else len(events),
                                   args.max_tokens[0], events, parse_cycles(log), args.slots,
                                   startup=parse_startup(log)))
    else:
        if not args.url or not (args.prompt_file or args.prompt_ids_file):
            raise SystemExit("--url and a prompt file are required (or --replay-events)")
        if args.prompt_ids_file and (args.chat or "prompt" in extra):
            raise SystemExit("--prompt-ids-file requires completions and cannot be combined with a --body-extra prompt")
        prompts = []
        for path in args.prompt_file:
            with open(path, encoding="utf-8") as stream:
                prompts.append(stream.read())
        for path in args.prompt_ids_file:
            try:
                ids = load_prompt_ids(path)
            except (OSError, ValueError) as error:
                raise SystemExit(f"--prompt-ids-file {path}: {error}") from error
            prompts.append(ids)
        base = args.url.rstrip("/")
        url = base + (args.path or ("/v1/chat/completions" if args.chat else "/v1/completions"))
        startup = parse_startup(read_from(args.log, 0)) if args.log else None
        regimes = (args.concurrency if args.workload in ("burst", "closed") else [args.requests])
        for max_tokens in args.max_tokens:
            for concurrency in regimes:
                if args.warmup:
                    warm_requests = run_burst(url, prompts, args.warmup, max_tokens, args.chat, extra, args.timeout,
                                              api_key=args.api_key)
                    if any(event["error"] for event in warm_requests):
                        raise SystemExit("warmup request failed")
                    time.sleep(max(args.settle, 0.0))
                status = get_status(base, args.status_path, api_key=args.api_key) if args.status_path else None
                slots = args.slots or find_key(status, "slots_total")
                limiting = find_key(status, "slot_limit") or find_key(status, "limiting_term")
                offset = file_size(args.log) if args.log else 0
                events = run_campaign(url, prompts, concurrency, args.requests or concurrency, max_tokens,
                                      args.chat, extra, args.timeout, args.workload, args.arrival_rate,
                                      args.arrival_offsets_ms, api_key=args.api_key)
                time.sleep(max(args.settle, 0.0))
                log = read_from(args.log, offset) if args.log else ""
                cycles = parse_cycles(log)
                after = get_status(base, args.status_path, api_key=args.api_key) if args.status_path else None
                report = burst_report(concurrency, max_tokens, events, cycles, slots if isinstance(slots, int) else None,
                                      find_ledger(status), find_ledger(after),
                                      limiting if isinstance(limiting, str) else None,
                                      {**(startup or {}), **(parse_startup(log) or {})} or None)
                report["request_count"] = len(events)
                report["client_concurrency_limit"] = concurrency if args.workload in ("burst", "closed") else None
                bursts.append(report)
    result = dict(schema=SCHEMA, bursts=bursts, notes=format_notes(bursts), workload=args.workload,
                  arrival_rate=args.arrival_rate, warmup_requests=args.warmup)
    print(format_table(bursts))
    for note in result["notes"]:
        print("- " + note)
    failed = any(b["client"]["failed"] for b in bursts)
    if args.receipt and any(not b["steady"]["cycles"] for b in bursts):
        print("FAIL: --receipt was given and a burst has no cycle receipt in its steady window", file=sys.stderr)
        failed = True
    if args.compare:
        with open(args.compare, encoding="utf-8") as stream:
            result["compare"] = compare(json.load(stream), result, args.noise_pct)
        for row in result["compare"]["rows"]:
            print(f"compare C={row['concurrency']} max_tokens={row['max_tokens']}: ids {row['ids']}, "
                  f"e2e {_fmt(row['end_to_end_delta_pct'], 2)} %, aggregate {_fmt(row['aggregate_delta_pct'], 2)} %")
        print("compare verdict: " + result["compare"]["verdict"])
        failed = failed or result["compare"]["verdict"] != "PASS"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=1)
            stream.write("\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
