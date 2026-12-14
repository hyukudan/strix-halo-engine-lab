#!/usr/bin/env python3
"""Offline acceptance calibration of chained 2-block DSpark windows (STRIX_DS41_DSPARK_CHAIN2).

Input: STRIX_DS41_DSPARK_TRACE files of strix-deepseek41-dspark-rank (rank 0), one per content class, recorded with
STRIX_DS41_DSPARK_CHAIN2=2 (every drafted window also drafts block 2; the trace keeps all ten drafts "d" + "d2" and
their confidences "c" + "c2", verified or not) and STRIX_DS41_DSPARK_WINDOW=fixed:5. Greedy output is unique, so a
draft d_j of the window at output index pos is correct exactly when d_1..d_j equal out[pos + 1 .. pos + j]: the
acceptance of every depth 1..10 is measured from the final "out" of each prompt, without an 11-row verify route.

Reports per class: P(d_j ok | d_<j ok) for j = 1..10, the expected tokens per round with K = 5 and K = 10, and the
predicted decode rate (tokens / round cost) for CHAIN2=0 (K = 5), CHAIN2=2 (K = 10) and CHAIN2=1 at each survival
threshold (block 2 when prod sigmoid(c_0..c_4) >= MIN_SURV, then k in [5, 10] by E/cost from the confidences, as
ds41_dspark.cpp choose_chain_drafts). Round costs are a table (--costs v1,..,v11,draft in ms), by default the
PREDICTION of ds41_dspark_driver.cpp default_chain_curve. Every rate it prints is a prediction from a trace, not a
timing receipt: the speed claim needs the interleaved ABBA run on the 16-row route.

  ds41_dspark_chain2_calib.py json=trace_json.jsonl code=trace_code.jsonl prose=trace_prose.jsonl [--costs ...] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

BLOCK = 5
CHAIN = 10


def default_costs() -> tuple[list[float], float]:
    verify = [0.0] * (CHAIN + 2)
    for r in range(1, CHAIN + 2):
        verify[r] = 36.7 + 3.2 * (r - 1) if r <= BLOCK + 1 else 52.7 + 1.5 * (r - BLOCK - 1)
    return verify, 10.4


def fill(verify: list[float]) -> list[float]:
    """0 = not measured: interpolate, or extrapolate with the slope of the two largest measured sizes
    (strix/spec/chain_window.hpp VerifyCurve::rows)."""
    measured = [r for r in range(1, len(verify)) if verify[r] > 0]
    if not measured:
        sys.exit("--costs: no measured verify size")
    out = list(verify)
    for r in range(1, len(verify)):
        if verify[r] > 0:
            continue
        lo = [m for m in measured if m < r]
        hi = [m for m in measured if m > r]
        if lo and hi:
            a, b = lo[-1], hi[0]
            out[r] = verify[a] + (verify[b] - verify[a]) * (r - a) / (b - a)
        elif len(lo) >= 2:
            a, b = lo[-2], lo[-1]
            out[r] = verify[b] + (verify[b] - verify[a]) / (b - a) * (r - b)
        else:
            out[r] = verify[(lo or hi)[-1 if lo else 0]]
    return out


def window_costs(verify: list[float], draft: float) -> list[float]:
    verify = fill(verify)
    return [(1 if k <= BLOCK else 2) * draft + verify[k + 1] for k in range(CHAIN + 1)]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def choose(conf: list[float], cost: list[float], lo: int, hi: int) -> int:
    best, best_rate, e, s = lo, -1.0, 1.0, 1.0
    for k in range(hi + 1):
        if k:
            s *= sigmoid(conf[k - 1])
            e += s
        if k >= lo and e / cost[k] > best_rate:
            best, best_rate = k, e / cost[k]
    return best


def load(path: Path) -> list[dict]:
    windows, outs = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("done"):
            outs[rec["p"]] = rec["out"]
        else:
            windows.append(rec)
    rows = []
    for w in windows:
        out = outs.get(w["p"])
        if out is None or "d2" not in w:
            continue
        drafts = list(w["d"]) + list(w["d2"])
        conf = list(w["c"]) + list(w.get("c2", [0.0] * BLOCK))
        pos = w["pos"]
        room = len(out) - 1 - pos  # drafts with a known greedy answer
        if room < 1:
            continue
        a = 0
        while a < min(CHAIN, room) and drafts[a] == out[pos + 1 + a]:
            a += 1
        rows.append({"accepted": a, "room": min(CHAIN, room), "conf": conf})
    return rows


def summarize(rows: list[dict], cost: list[float], thresholds: list[float]) -> dict:
    reached, hit = [0] * CHAIN, [0] * CHAIN
    for r in rows:
        for j in range(min(r["accepted"] + 1, r["room"])):
            reached[j] += 1
            if j < r["accepted"]:
                hit[j] += 1
    surv = [hit[j] / reached[j] if reached[j] else float("nan") for j in range(CHAIN)]

    def rate(policy) -> float:
        tokens = time = 0.0
        for r in rows:
            k = min(policy(r), r["room"])
            tokens += min(r["accepted"], k) + 1
            time += cost[k]
        return 1e3 * tokens / time if time else float("nan")

    out = {
        "windows": len(rows),
        "survival": surv,
        "tokens_per_round_k5": sum(min(r["accepted"], BLOCK) + 1 for r in rows) / max(1, len(rows)),
        "tokens_per_round_k10": sum(min(r["accepted"], CHAIN) + 1 for r in rows) / max(1, len(rows)),
        "pred_tok_s": {"chain2=0 (K=5)": rate(lambda r: BLOCK), "chain2=2 (K=10)": rate(lambda r: CHAIN)},
    }
    for t in thresholds:
        def gated(r, t=t):
            s1 = math.prod(sigmoid(c) for c in r["conf"][:BLOCK])
            return choose(r["conf"], cost, BLOCK, CHAIN) if s1 >= t else BLOCK
        out["pred_tok_s"][f"chain2=1 (min_surv {t:g})"] = rate(gated)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("traces", nargs="+", help="CLASS=TRACE.jsonl")
    ap.add_argument("--costs", help="v1,..,v11,draft in ms, 0 = not measured (default: the prediction curve)")
    ap.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--json", help="write the summary as JSON")
    a = ap.parse_args()
    verify, draft = default_costs()
    if a.costs:
        v = [float(x) for x in a.costs.split(",")]
        if len(v) != CHAIN + 2:
            sys.exit("--costs needs v1..v11 and the draft ms")
        verify, draft = [0.0] + v[:CHAIN + 1], v[-1]
    cost = window_costs(verify, draft)
    thresholds = [float(x) for x in a.thresholds.split(",")]
    report = {"costs_ms": cost, "costs_source": "--costs" if a.costs else "prediction", "classes": {}}
    for spec in a.traces:
        label, _, path = spec.partition("=")
        rows = load(Path(path))
        s = summarize(rows, cost, thresholds)
        report["classes"][label] = s
        print(f"== {label}: {s['windows']} chained windows")
        print("  P(d_j ok | d_<j ok): " + " ".join(f"{p:.3f}" for p in s["survival"]))
        print(f"  tokens/round K=5 {s['tokens_per_round_k5']:.2f}, K=10 {s['tokens_per_round_k10']:.2f}")
        for name, r in s["pred_tok_s"].items():
            print(f"  PREDICTION {name}: {r:.1f} tok/s")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
