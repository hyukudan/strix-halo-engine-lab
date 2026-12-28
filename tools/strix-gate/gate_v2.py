#!/usr/bin/env python3
"""FAST gate v2: one statistics implementation for every engine (README "FAST gate v2").

Limits are the FAST gate's (KL <= 0.02, top-1 >= 0.93, dNLL <= 0.01), applied pooled AND per window, measured so
that the reference's own chaos is not charged to the lever:
  R1 MoE engines: the lever arm replays the reference's expert routes (ids and weights); the route flip rate of the
     free-running lever arm, over the free-running null arm's, must be <= 1.5 (reported per window and pooled).
  R2 per window: KL <= max(0.02, 1.5 x the null arm's KL on that window).
  Null floor (pooled bars only): a pooled bar whose pooled null (same windows, row-weighted mean of the null arms) fails
     it, or lies within 2 of its own row se of failing it, is judged relative to that null and only relaxed:
     KL <= max(0.02, null + 0.02), top-1 >= min(0.93, null - 0.01), dNLL <= max(0.01, null + 0.01). Printed on its own
     NULL-FLOOR line (JSON pooled.null_floor), with the bars that pass only under the floor.
     Top-1 and dNLL per window are three-state (one-sided, z = 2): PASS at disagreement <= L, FAIL above
     L + z x sqrt(L (1 - L) / rows), UNRESOLVED between, with L = max(0.07, 1.5 x the null arm's disagreement); dNLL
     PASS at <= 0.01, FAIL above 0.01 + z x se, UNRESOLVED between, se capped at 1.5 x the null's se on that window.
     A 63-row window has dNLL se ~0.02, twice the limit: the absolute form failed the exact one-ulp null itself on 7 of
     16 DS41 windows, and a two-state "significant only" form passed a real loss on one content class 5 times in 6.
     An UNRESOLVED window is cleared only by its content class: the windows of a class (declared before scoring;
     default one class, or the prompt-length band with a manifest) are pooled and judged by the same rule; a class
     verdict is final on >= 800 rows. The pooled top-1 and dNLL limits stay absolute (>= 800 rows pooled).
  R3 dNLL on held-out ids (labels that neither arm generated), at least 800 scored rows pooled, standard error shown.
  R4 reference check: a window or final class where the candidate beats the exact reference by more than 3 se (and, with a null, the
     candidate-minus-null difference is also below -3 se) is "reference suspect"; a window whose reference NLL is far
     above the others (> max(3 x median, median + 2 nats), >= 3 windows) is "off-distribution" (control or
     chat-template ids, a timing prompt). Either makes the verdict HOLD, never PASS.
  Nulls are evaluation-order (one-ulp class) runs; a null equal to the reference (KL 0) is refused (no verdict).

  python gate_v2.py qual OUT --ref REF --cand FAST --null NULL [--cand-free FASTF --null-free NULLF] [--json F]
      option_qual runner output: OUT/logits/<case>.<arm>.bin, OUT/log/<case>.<arm>.stderr, OUT/routes/<case>.<arm>.rte
  python gate_v2.py qual OUT --format head --manifest M --ref exact --cand FAST --null NULL [--trace-diag LOG ...]
      prefill quality tool head dumps OUT/<case>-<arm>.f32 (64 x V rows, labels = the manifest's prompt IDs); an engine
      without a route tap runs every arm free and reports R1 flips from its trace diag lines
  fast_logit_gate.py compare REF CAND --rule v2 --null-arm NULL ...   (sealed strix-fast-dump arms)
  qual --classes C.json: {"case": "class", ...} declares the content class of each window before scoring.
  qual --r4-frozen R.json --r4-sha256 SHA --reference-identity ID.json: use the pinned, reference-only R4 record.
      r4-freeze freezes the original windows of a preregistered plan; r4-substitute writes a new version with one
      independently approved change. The complete live set must match that version. See the README for intake,
      reference evidence and retrospective diagnostics.
  qual --tier turbo: the same rules with KL <= 0.12, top-1 >= 0.85, dNLL <= 0.06 and route flip ratio <= 3.0.
      The per-window disagreement floor is 0.15. Any window with KL > 0.5 or top-1 < 0.70 fails outright.
      Qualified TURBO levers turn on automatically under --profile turbo in regimes where they beat FAST.
      FAST is the default profile and has its own gate. EXACT is bit-exact. The gate prints the TURBO limits on the
      TIER line and stores them in JSON ("tier", "limits"). The default gate tier is FAST.
Exit 0 = PASS, 1 = FAIL, 2 = no verdict (bookkeeping defect, too few rows, labels not held out, missing null),
     3 = UNRESOLVED (provisional: the lever stays opt-in for the unresolved classes), 4 = HOLD (reference check).
"""
import argparse
import contextlib
import hashlib
import io
import glob
import json
import math
import os
import pathlib
import re
import stat
import statistics
import subprocess
import struct
import sys
import threading
import time
import traceback
from concurrent.futures import Future
import tempfile

import numpy as np

_GATE_DIR = str(pathlib.Path(__file__).resolve().parent)
if _GATE_DIR not in sys.path:
    sys.path.insert(0, _GATE_DIR)
import tail_rule  # noqa: E402

# FAST "class" rule: the verdict comes from each content class (>= min_rows rows) and the total, each against
# max(absolute, mean + null_z sd of >= min_nulls null arms); a window only fails the catastrophe guard
# (KL > max(catastrophic_window_kl, catastrophic_window_null_factor x its mean null KL) or top-1 < catastrophic_window_top1).
# TURBO keeps the "window" rule (every window judged against 1.5 x its null).
LIMITS = {"max_kl": 0.02, "min_top1": 0.93, "max_dnll": 0.01, "null_factor": 1.5, "max_flip_ratio": 1.5, "min_rows": 800,
          "window_z": 2.0, "suspect_z": 3.0, "se_null_cap": 1.5, "ref_nll_factor": 3.0, "ref_nll_margin": 2.0,
          "floor_z": 2.0, "floor_kl_margin": 0.02, "floor_top1_margin": 0.01, "floor_dnll_margin": 0.01,
          "rule": "class", "null_z": 2.0, "min_nulls": 3, "max_dnll_cap": 0.03,
          "catastrophic_window_kl": 0.06, "catastrophic_window_null_factor": 3.0, "catastrophic_window_top1": 0.85}
TURBO_LIMITS = dict(LIMITS, max_kl=0.12, min_top1=0.85, max_dnll=0.06, max_flip_ratio=3.0, rule="window",
                    catastrophic_window_kl=0.5, catastrophic_window_null_factor=0.0, catastrophic_window_top1=0.70)
TIERS = {"fast": LIMITS, "turbo": TURBO_LIMITS}
EXIT = {"PASS": 0, "FAIL": 1, "UNRESOLVED": 3, "HOLD": 4}
ROUTE_MAGIC = b"STXROUT1"
RECEIPT = re.compile(rb"^strix-route-file/v1 (\{.*\})\s*$", re.M)
MIN_LABEL_ROWS = 32  # below this the held-out check cannot tell greedy ids from text


class GateError(Exception):
    """A defect of the evidence: no verdict (exit 2)."""


def unsigned_trace(path):
    """Read position or token IDs without rounding fractional labels to integers."""
    words = pathlib.Path(path).read_bytes().split()
    if not all(word.isdigit() for word in words):
        raise GateError(f"{path}: expected unsigned decimal IDs")
    try:
        return np.asarray(words, dtype=np.int64)
    except (ValueError, OverflowError) as e:
        raise GateError(f"{path}: ID outside signed 64-bit range") from e


def positioned_logits(path, vocab, positions=None):
    """Validate a captured FP32 matrix against an explicit position trace and vocabulary."""
    path = pathlib.Path(path)
    sidecar = pathlib.Path(str(path) + ".pos")
    if sidecar.exists():
        pos = unsigned_trace(sidecar)
        if positions is not None and not np.array_equal(pos, positions):
            raise GateError(f"{path}: positions differ from the capture trace")
    elif positions is not None:
        pos = np.asarray(positions, dtype=np.int64)
    else:
        raise GateError(f"{path}: missing position trace")
    if pos.ndim != 1 or (pos < 0).any() or vocab <= 0 or path.stat().st_size != pos.size * vocab * 4:
        raise GateError(f"{path}: expected {pos.size} rows of {vocab} FP32 logits at nonnegative positions")
    data = np.fromfile(path, "<f4").reshape(pos.size, vocab)
    if not np.isfinite(data).all():
        raise GateError(f"{path}: nonfinite logits")
    return pos, data


def mean_se(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        raise GateError("no scored rows")
    se = float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else float("inf")
    return float(x.mean()), se


def null_row_mean(name, metric, values, shape):
    rows = np.asarray(values, np.float64)
    if rows.shape == shape:
        rows = rows[np.newaxis, :]
    if rows.ndim != 2 or not rows.shape[0] or rows.shape[1:] != shape or not np.isfinite(rows).all():
        raise GateError(f"{name}: invalid or unpaired null {metric} rows")
    return np.sort(rows, axis=0).mean(axis=0)


def null_spread(values, z):
    """mean + z sd (ddof 1) over the null arms' values; None with fewer than two arms."""
    v = np.asarray(values, np.float64)
    return float(v.mean() + z * v.std(ddof=1)) if v.size > 1 else None


def _judge(kl, agree, d, null_kl, null_dis, null_d, limits, arms=None, short="relative"):
    """R2 + R4 on one window, one pooled content class or the total: KL two-state, top-1 and dNLL three-state.

    null_d: per-row dNLL of the null arm on the same labels (None: the reference check has no null term).
    arms: per-null-arm means {"kl", "dis", "dnll"} of these rows (class and total under the class rule): every bar
    becomes max(absolute, mean + null_z sd of the arms). With fewer than min_nulls arms the bars stay as before the
    class rule: short="relative" (a class: KL and top-1 at null_factor x the null) or "absolute" (the total).
    The dNLL standard error is the se of these rows; only the window rule (TURBO) still caps it at se_null_cap x the
    null's se (under the class rule an exact replay null, se ~1e-4, made the dNLL test two-state)."""
    z = limits.get("window_z", LIMITS["window_z"])
    dnll, se = mean_se(d)
    dis = 1.0 - float(agree.mean())
    kl_limit = max(limits["max_kl"], limits["null_factor"] * null_kl)
    dis_pass = min(1.0, max(1.0 - limits["min_top1"], limits["null_factor"] * null_dis))
    dnll_pass = limits["max_dnll"]
    spread = None
    if arms is not None:
        nz, k = limits.get("null_z", 2.0), len(arms["kl"])
        spread = {"k": k, "enough": k >= max(2, limits.get("min_nulls", 3))}
        if spread["enough"] or short == "absolute":
            kl_limit, dis_pass = limits["max_kl"], 1.0 - limits["min_top1"]
        if spread["enough"]:
            spread["kl"] = null_spread(arms["kl"], nz)
            kl_limit = max(limits["max_kl"], spread["kl"])
            if arms.get("dis") is not None:
                spread["dis"] = null_spread(arms["dis"], nz)
                dis_pass = min(1.0, max(1.0 - limits["min_top1"], spread["dis"]))
            if arms.get("dnll") is not None:
                spread["dnll"] = null_spread(arms["dnll"], nz)
                dnll_pass = min(max(limits["max_dnll"], spread["dnll"]), limits.get("max_dnll_cap", limits["max_dnll"]))
    # one-sided binomial score test of "disagreement <= dis_pass" on these rows
    dis_fail = min(1.0, dis_pass + z * math.sqrt(dis_pass * (1.0 - dis_pass) / max(int(agree.size), 1)))
    j = {"kl": float(kl.mean()), "top1": 1.0 - dis, "dnll": dnll, "null_kl": null_kl, "kl_limit": kl_limit,
         "top1_pass": 1.0 - dis_pass, "top1_limit": 1.0 - dis_fail}
    se_used = se
    if null_d is not None:
        # A single observation has a mean but no sample standard error.
        # Keep the infinity sentinel internal so the public receipt is valid JSON.
        j["null_dnll"], null_se = mean_se(null_d)
        j["null_dnll_se"] = null_se if math.isfinite(null_se) else None
        cap = limits.get("se_null_cap", LIMITS["se_null_cap"]) * null_se
        if limits.get("rule") != "class" and math.isfinite(cap) and cap < se:
            se_used, j["dnll_se_rows"] = cap, se
    j["dnll_se"] = se_used if math.isfinite(se_used) else None
    j["dnll_pass"] = dnll_pass
    j["dnll_limit"] = dnll_pass + (z * se_used if math.isfinite(se_used) else 0.0)
    j["states"] = {"kl": "pass" if j["kl"] <= kl_limit else "fail",
                   "top1": "pass" if dis <= dis_pass else ("fail" if dis > dis_fail else "unresolved"),
                   "dnll": "pass" if dnll <= dnll_pass else ("fail" if dnll > j["dnll_limit"] else "unresolved")}
    if spread is not None:
        j["null_spread"] = spread
    s = j["states"].values()
    j["state"] = "fail" if "fail" in s else ("unresolved" if "unresolved" in s else "pass")
    # R4: the lever beats the exact reference on the true text by more than suspect_z se, and the null does not move
    # the same way (paired candidate-minus-null is also below -suspect_z se).
    sz = limits.get("suspect_z", LIMITS["suspect_z"])
    suspect = math.isfinite(se) and dnll < -sz * se
    if suspect and null_d is not None and null_d.size == d.size and d.size > 1:
        j["cand_minus_null"], cn_se = mean_se(d - null_d)
        suspect = j["cand_minus_null"] < -sz * cn_se
    j["reference_suspect"] = bool(suspect)
    return j


def window_stats(name, kl, agree, nll_ref, nll_cand, null_kls, hit_ref=None, hit_cand=None, limits=LIMITS, null_top1s=None,
                 null_nlls=None, cls=None, null_kl_rows=None, null_top1_rows=None):
    """One window: R2 KL limit relative to this window's null; top-1 and dNLL PASS / UNRESOLVED / FAIL on its rows; R4.

    null_top1s: the null arms' top-1 agreement on this window (None: the null-relative top-1 term is absent).
    null_nlls: the null arms' per-row NLL on the same labels (mean per row for the se cap and paired reference check).
    cls: the window's content class, declared before scoring (None: one class for the whole gate set).
    null_kl_rows and null_top1_rows: per-row KL and agreement of the null arms, for the pooled null-floor se."""
    kl, agree = np.asarray(kl, np.float64), np.asarray(agree, bool)
    nll_ref = np.asarray(nll_ref, np.float64)
    nll_cand = np.asarray(nll_cand, np.float64)
    if nll_ref.ndim != 1 or nll_cand.shape != nll_ref.shape or kl.ndim != 1 or agree.shape != kl.shape or not kl.size:
        raise GateError(f"{name}: unpaired or empty score rows")
    if not all(np.isfinite(v).all() for v in (kl, nll_ref, nll_cand, null_kls)):
        raise GateError(f"{name}: non-finite score or null evidence")
    d = nll_cand - nll_ref
    if not null_kls:
        raise GateError(f"{name}: no null arm (v2 needs the one-ulp / order-only null of every window)")
    null_kl = float(np.mean(sorted(null_kls)))
    if null_top1s and not all(0.0 <= x <= 1.0 for x in null_top1s):
        raise GateError(f"{name}: null top-1 agreement is outside [0, 1]")
    null_dis = 1.0 - float(np.mean(sorted(null_top1s))) if null_top1s else 0.0
    null_d = None
    if null_nlls:
        null_nll = null_row_mean(name, "NLL", null_nlls, nll_ref.shape)
        null_d = null_nll - nll_ref
    if null_kl_rows is not None:
        null_kl_rows = null_row_mean(name, "KL", null_kl_rows, kl.shape)
    if null_top1_rows is not None:
        null_top1_rows = null_row_mean(name, "top-1", null_top1_rows, agree.shape)
    w = {"name": name, "class": cls or "all", "rows": int(kl.size), "dnll_rows": int(d.size),
         "ref_nll": float(nll_ref.mean())}
    # per-null-arm means, in arm order, for the class / total spread of the class rule
    w["_arm"] = {"kl": [float(x) for x in null_kls],
                 "dis": [1.0 - float(x) for x in null_top1s] if null_top1s and len(null_top1s) == len(null_kls) else None,
                 "dnll": ([float(np.mean(np.asarray(x, np.float64) - nll_ref)) for x in null_nlls]
                          if null_nlls and len(null_nlls) == len(null_kls) else None)}
    w.update(_judge(kl, agree, d, null_kl, null_dis, null_d, limits))
    guard_kl = max(limits.get("catastrophic_window_kl", math.inf),
                   limits.get("catastrophic_window_null_factor", 0.0) * null_kl)
    catastrophic = []
    if w["kl"] > guard_kl:
        catastrophic.append("kl")
    if w["top1"] < limits.get("catastrophic_window_top1", 0.0):
        catastrophic.append("top1")
    if limits.get("rule") == "class":
        # the window bars above are advisory; the window itself only fails the catastrophe guard
        w["guard_kl"] = guard_kl
        w["advisory"] = {"state": w["state"], "states": dict(w["states"])}
        w["states"] = {"kl": "fail" if "kl" in catastrophic else "pass",
                       "top1": "fail" if "top1" in catastrophic else "pass"}
        w["state"] = "fail" if catastrophic else "pass"
    if catastrophic:
        w["catastrophic"] = catastrophic
        w["states"].update(dict.fromkeys(catastrophic, "fail"))
        w["state"] = "fail"
    if null_top1s:
        w["null_top1"] = 1.0 - null_dis
    if hit_ref is not None:
        w["label_is_ref_top1"] = float(np.mean(hit_ref))
        w["label_is_cand_top1"] = float(np.mean(hit_cand))
    w["checks"] = {k: v != "fail" for k, v in w["states"].items()}   # not failed (UNRESOLVED is not a pass)
    w["pass"] = w["state"] == "pass"
    w["_rows"] = {"kl": kl, "agree": agree, "dnll": d}
    if null_d is not None:
        w["_rows"]["null_dnll"] = null_d
        w["null_dnll_mean"] = w["null_dnll"]  # receipt alias for the pooled control mean
    if null_kl_rows is not None:
        w["_rows"]["null_kl"] = null_kl_rows
    if null_top1_rows is not None:
        w["_rows"]["null_top1"] = null_top1_rows
    return w


def check_held_out(windows):
    """R3: detect greedy labels in each sufficiently large window and in the pooled set."""
    measured = [w for w in windows if "label_is_ref_top1" in w]
    rows = sum(w["dnll_rows"] for w in measured)
    if rows < MIN_LABEL_ROWS:
        return None
    pooled = {}
    for arm, key in (("reference", "label_is_ref_top1"), ("candidate", "label_is_cand_top1")):
        pooled[key] = sum(w[key] * w["dnll_rows"] for w in measured) / rows
        greedy = next((w for w in measured if w["dnll_rows"] >= MIN_LABEL_ROWS and w[key] == 1.0), None)
        if greedy is not None or pooled[key] == 1.0:
            scope = f"{greedy['name']}: " if greedy is not None else ""
            raise GateError(f"{scope}every label equals the {arm}'s top-1: the labels are that arm's greedy ids, "
                            "not held-out text (R3)")
    return pooled


def read_routes(path, opener=None):
    """strix-route-file/v1 -> list of (layer, ids[rows, k] uint32, weights[rows, k] float32)."""
    with open(path, "rb", opener=opener) as f:
        return _parse_routes(f.read(), path)


def _parse_routes(data, path, *, strict=False):
    if len(data) < 16 or data[:8] != ROUTE_MAGIC or int.from_bytes(data[8:12], "little") != 1:
        raise GateError(f"{path}: not a strix-route-file/v1")
    if strict and data[12:16] != bytes(4):
        raise GateError(f"{path}: invalid strix-route-file/v1 header flags")
    out, at = [], 16
    while at < len(data):
        if at + 16 > len(data):
            raise GateError(f"{path}: truncated record header")
        layer, rows, k, flags = np.frombuffer(data, "<u4", 4, at).tolist()
        n = rows * k
        if rows == 0 or k == 0 or k > 64 or flags != 0 or at + 16 + 8 * n > len(data):
            raise GateError(f"{path}: corrupt or truncated record {len(out)}")
        ids = np.frombuffer(data, "<u4", n, at + 16).reshape(rows, k)
        w = np.frombuffer(data, "<f4", n, at + 16 + 4 * n).reshape(rows, k)
        out.append((layer, ids, w))
        at += 16 + 8 * n
    return out


def route_flips(ref_path, arm_path, opener=None):
    """Order-independent ID differences and weight differences on matching experts, for the same call sequence."""
    a, b = read_routes(ref_path, opener), read_routes(arm_path, opener)
    return _route_flips(a, b, arm_path, ref_path)


def _route_flips(a, b, arm_path, ref_path="reference"):
    if not a:
        raise GateError(f"{ref_path}: no router calls")
    if len(a) != len(b):
        raise GateError(f"{arm_path}: {len(b)} router calls, the reference has {len(a)}")
    per = {}
    max_weight_delta, sq_weight_delta, matched, rows = 0.0, 0.0, 0, 0
    finite_weights = True
    for i, ((la, ia, wa), (lb, ib, wb)) in enumerate(zip(a, b)):
        if la != lb or ia.shape != ib.shape:
            raise GateError(f"{arm_path}: call {i} is layer {lb} shape {ib.shape}, the reference has layer {la} shape {ia.shape}")
        if not np.isfinite(wa).all():
            raise GateError(f"{ref_path}: non-finite reference router weight at call {i}")
        finite_weights &= bool(np.isfinite(wb).all())
        missing = 0
        # Bound the temporary rows x top-k x top-k matrix; long prompt
        # recordings may contain many millions of rows across their layers.
        for start in range(0, ia.shape[0], 4096):
            span = slice(start, start + 4096)
            x, y = ia[span], ib[span]
            for ids in (x, y):
                ordered = np.sort(ids, axis=1)
                if np.any(ordered[:, 1:] == ordered[:, :-1]):
                    raise GateError(f"{arm_path}: repeated expert ID within a row at call {i}")
            if np.array_equal(x, y):
                delta = wa[span].astype(np.float64) - wb[span] if finite_weights else None
            else:
                matches = x[:, :, None] == y[:, None, :]
                present = matches.any(axis=2)
                missing += present.size - int(present.sum())
                delta = ((wa[span].astype(np.float64) - np.take_along_axis(wb[span], matches.argmax(axis=2), axis=1))[present]
                         if finite_weights else None)
            if delta is not None and delta.size:
                max_weight_delta = max(max_weight_delta, float(np.abs(delta).max()))
                sq_weight_delta += float(np.sum(delta * delta))
                matched += delta.size
        s = per.setdefault(int(la), [0, 0])
        s[0] += ia.size
        s[1] += missing
        rows += ia.shape[0]
    slots, ids = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
    return {"slots": slots, "ids": ids, "rate": ids / slots if slots else 0.0, "per_layer": per,
            "records": len(a), "rows": rows, "finite_weights": finite_weights,
            "max_abs_weight_delta": max_weight_delta if finite_weights else None,
            "rms_weight_delta": (math.sqrt(sq_weight_delta / matched) if matched else 0.0) if finite_weights else None}


def merge_flips(parts):
    """Several free-running nulls -> one null flip record: slots and ids summed (the pooled rate is their mean for equal
    slots), per-layer counts summed, max of the max weight delta, RMS over all matched weights. One part: itself."""
    if len(parts) == 1:
        return parts[0]
    if len({(p["records"], p["rows"], p["slots"]) for p in parts}) != 1:
        raise GateError("free-running nulls cover different router calls")
    per = {}
    for p in parts:
        for k, v in p["per_layer"].items():
            s = per.setdefault(k, [0, 0])
            s[0] += v[0]
            s[1] += v[1]
    slots, ids = sum(p["slots"] for p in parts), sum(p["ids"] for p in parts)
    finite = all(p["finite_weights"] for p in parts)
    return {"slots": slots, "ids": ids, "rate": ids / slots if slots else 0.0, "per_layer": per,
            "records": parts[0]["records"], "rows": parts[0]["rows"], "finite_weights": finite, "nulls": len(parts),
            "max_abs_weight_delta": max(p["max_abs_weight_delta"] for p in parts) if finite else None,
            "rms_weight_delta": math.sqrt(sum(p["rms_weight_delta"] ** 2 for p in parts) / len(parts)) if finite else None}


def route_sites(flips, limit):
    """Report only: per-layer candidate/null flip ratio pooled over the windows (rates, so unequal slot counts compare),
    the worst site and how many sites exceed the pooled limit. Never gates; flip_ratio over all layers stays the gate."""
    acc = {}
    for f in flips:
        for side in ("cand", "null"):
            for layer, (slots, ids) in (f[side].get("per_layer") or {}).items():
                s = acc.setdefault(str(layer), {"cand": [0, 0], "null": [0, 0]})[side]
                s[0] += slots
                s[1] += ids
    sites = []
    for layer, v in acc.items():
        cr = v["cand"][1] / v["cand"][0] if v["cand"][0] else 0.0
        nr = v["null"][1] / v["null"][0] if v["null"][0] else 0.0
        ratio = (1.0 if cr == 0.0 else float("inf")) if nr == 0.0 else cr / nr
        sites.append({"layer": int(layer) if layer.lstrip("-").isdigit() else layer, "ratio": ratio,
                      "cand_flips": v["cand"][1], "null_flips": v["null"][1]})
    if not sites:
        return None
    sites.sort(key=lambda x: (-x["ratio"], -x["cand_flips"], str(x["layer"])))
    return {"worst": sites[0], "over_limit": sum(x["ratio"] > limit for x in sites), "count": len(sites),
            "limit": limit, "sites": sites}


def flip_ratio(cand, null):
    if null["rate"] == 0.0:
        return 1.0 if cand["rate"] == 0.0 else float("inf")
    return cand["rate"] / null["rate"]


def route_receipt(stderr_bytes, what):
    found = RECEIPT.findall(stderr_bytes)
    if len(found) != 1:
        raise GateError(f"{what}: expected one strix-route-file/v1 receipt line, found {len(found)}")
    return json.loads(found[0])


def check_teacher_prompt_capture(stderr_bytes, *, input_rows, head_rows, tier, wmma, what):
    """Require the prompt route that produced these logits, including the candidate's actual WMMA launch."""
    found = re.findall(rb"^strix-teacher-prompt/v1 (\{.*\})\r?$", stderr_bytes, re.M)
    if len(found) != 1:
        raise GateError(f"{what}: expected one completed teacher prompt receipt")
    receipt = json.loads(found[0])
    if not isinstance(receipt, dict):
        raise GateError(f"{what}: malformed teacher prompt receipt")
    tile, tiled_rows = receipt.get("tile"), receipt.get("tiled_rows")
    if (type(tile) is not int or tile < 16 or type(tiled_rows) is not int or
            not max(16, input_rows - head_rows + 1) <= tiled_rows <= input_rows or
            receipt.get("input_rows") != input_rows):
        raise GateError(f"{what}: scored rows do not cover the tiled prompt")
    if receipt.get("tier") != tier or receipt.get("grouped_moe") is not True:
        raise GateError(f"{what}: expected grouped prompt MoE under tier {tier}")
    lines = stderr_bytes.splitlines()
    executed = (b"MoE prompt rows: grouped FP16 WMMA K-quant envelope (FAST, unqualified)" in lines or
                (tier == "turbo" and b"MoE prompt rows: grouped FP16 WMMA H32 IQ4_NL (TURBO, unqualified)" in lines))
    if (receipt.get("moe_wmma") is not wmma or executed != wmma or
            b"prompt MoE WMMA declined for a step:" in stderr_bytes):
        raise GateError(f"{what}: prompt MoE WMMA execution differs from the declared arm")
    return tile, tiled_rows


def check_resident_step_digest(stderr_bytes, expected, what):
    rows = re.findall(rb"^strix-resident-decode-step/v2 .*?$", stderr_bytes, re.M)
    prefix = b"strix-resident-decode-step/v2 plan=resident-cuda-batched-step@2 digest="
    bound = prefix + expected.encode("ascii") + b" phase=gate "
    if len(rows) != 1 or not rows[0].startswith(bound):
        raise GateError(f"{what}: expected one resident-cuda-batched-step@2 gate receipt with digest {expected}")


def null_control_applied(receipt):
    control = receipt.get("null", {})
    return control.get("nudged", 0) > 0 or (control.get("order") and control.get("applications", 0) > 0)


def check_replay(ref_receipt, arm_receipt, ref_file, what, null=False, max_tail_rows=0, allow_rechunk=True):
    """R1 bookkeeping: each arm replayed every route and the null exercised its declared control.

    Row-sequence replay (the arm splits the reference's token rows into other calls) is reported as rechunked_calls and
    refused when allow_rechunk is false. A trimmed final layer leaves arm rows on their own routes
    (tail_unreferenced_rows) and skips reference rows (tail_dropped_rows); "rows" counts the dropped rows as consumed,
    so their sum is bounded by max_tail_rows (default 0: the caller declares the trimmed tail it expects)."""
    out = ref_receipt.get("out")
    if not out or "in" in ref_receipt or "null" in ref_receipt:
        raise GateError(f"{what}: the reference must record its routes free-running (out only)")
    rin = arm_receipt.get("in")
    if not rin:
        raise GateError(f"{what}: the arm did not replay the reference's routes")
    if pathlib.PurePath(rin["path"]).name != pathlib.PurePath(ref_file).name:
        raise GateError(f"{what}: replayed {rin['path']}, not the reference file {ref_file}")
    if not rin["complete"] or rin["consumed"] != out["records"] or rin["records"] != out["records"]:
        raise GateError(f"{what}: replay consumed {rin['consumed']} of {rin['records']} records, the reference wrote {out['records']}")
    if rin.get("rows") != out.get("rows"):
        raise GateError(f"{what}: replay applied {rin.get('rows')} rows, the reference recorded {out.get('rows')}")
    counters = {k: rin.get(k, 0) for k in ("rechunked_calls", "tail_unreferenced_rows", "tail_dropped_rows")}
    if any(type(v) is not int or v < 0 for v in counters.values()):
        raise GateError(f"{what}: malformed row-sequence replay counters {counters}")
    tail_rows = counters["tail_unreferenced_rows"] + counters["tail_dropped_rows"]
    if counters["rechunked_calls"] and not allow_rechunk:
        raise GateError(f"{what}: {counters['rechunked_calls']} calls replayed by row sequence; this path replays call for call")
    if tail_rows and not counters["rechunked_calls"]:
        raise GateError(f"{what}: tail rows without row-sequence replay in the route receipt")
    if counters["tail_dropped_rows"] > rin["rows"] or tail_rows > max_tail_rows:
        raise GateError(f"{what}: trimmed-tail replay left {counters['tail_unreferenced_rows']} arm rows on their own routes and "
                        f"dropped {counters['tail_dropped_rows']} reference rows; the declared bound is {max_tail_rows} "
                        f"(--replay-tail-rows)")
    if null and not null_control_applied(arm_receipt):
        raise GateError(f"{what}: no applied null control in the route receipt")
    return {"records": rin["consumed"], "rows": rin["rows"], **counters, "local_flips": arm_receipt.get("local_flips"),
            "null": arm_receipt.get("null")}


def check_free_record(receipt, path, counts, what, null=False):
    out = receipt.get("out", {})
    if "in" in receipt or not out or ("null" in receipt and not null):
        raise GateError(f"{what}: expected a free-running route recording")
    if (pathlib.PurePath(out.get("path", "")).name != pathlib.PurePath(path).name
            or any(out.get(k) != counts[k] for k in ("records", "rows"))):
        raise GateError(f"{what}: route recording does not match its receipt")
    if null and not null_control_applied(receipt):
        raise GateError(f"{what}: no applied null control in the free-running route receipt")


def verdict(windows, flips=None, limits=LIMITS, allow_null_floor=False, frozen_bars=None, r4_frozen=None):
    """Pooled + per-window verdict. windows: window_stats dicts with their per-row arrays under '_rows'."""
    if len({w["name"] for w in windows}) != len(windows):
        raise GateError("duplicate window in pooled evidence")
    secondary_partition = None
    if r4_frozen is not None:
        rec, expected = r4_frozen
        _r4_inventory((w["name"] for w in windows), expected)
        partition = rec["plan"]["partition"]
        if _r4_strict(rec["plan"]):
            secondary_partition = "content" if partition == "band" else "band"
        for w in windows:
            slot, ref = expected[w["name"]]
            if w["rows"] != slot["rows"] or w["dnll_rows"] != slot["rows"]:
                raise GateError(f"{w['name']}: R4 scored row count differs")
            _r4_check_reference(w["name"], {**w["r4_reference"], "ref_nll": w["ref_nll"]}, ref)
            w["r4_content_class"] = slot["class"]
            w["r4_prompt_band"] = slot["band"]
            w["class"] = slot["band"] if partition == "band" else slot["class"]
    held = check_held_out(windows)
    kl = np.concatenate([w["_rows"]["kl"] for w in windows])
    agree = np.concatenate([w["_rows"]["agree"] for w in windows])
    d = np.concatenate([w["_rows"]["dnll"] for w in windows])
    dnll, se = mean_se(d)
    pooled = {"rows": int(kl.size), "dnll_rows": int(d.size), "kl": float(kl.mean()), "top1": float(agree.mean()),
              "dnll": dnll, "dnll_se": se, "held_out": held}
    if d.size < limits["min_rows"]:
        raise GateError(f"{d.size} scored dNLL rows pooled, v2 needs at least {limits['min_rows']} (se {se:.4f})")
    floor = null_floor(windows, pooled, limits)
    pooled["null_floor"] = floor
    floor["enabled"] = bool(allow_null_floor)
    checks = {b: floor[b]["pass"] if allow_null_floor else floor[b]["absolute_pass"] for b in FLOOR_BARS}
    class_rule = limits.get("rule") == "class"
    if class_rule:
        rows_w = np.array([w["rows"] for w in windows], np.float64)
        null_d_all = (np.concatenate([w["_rows"]["null_dnll"] for w in windows])
                      if all("null_dnll" in w["_rows"] for w in windows) else None)
        null_dis = (float(np.dot(rows_w, [1.0 - w["null_top1"] for w in windows]) / rows_w.sum())
                    if all("null_top1" in w for w in windows) else 0.0)
        total = _judge(kl, agree, d, float(np.dot(rows_w, [w["null_kl"] for w in windows]) / rows_w.sum()), null_dis,
                       null_d_all, limits, arms=pool_arms(windows), short="absolute")
        pooled["total"] = {k: v for k, v in total.items() if k not in ("kl", "top1", "dnll")}
        floored = {b for b in FLOOR_BARS if allow_null_floor and floor[b]["pass"]}
        for b in FLOOR_BARS:
            checks[b] = total["states"][b] != "fail" or b in floored
        total_unresolved = any(total["states"][b] == "unresolved" and b not in floored for b in FLOOR_BARS)
    checks["windows"] = all(w["state"] != "fail" for w in windows)
    pooled["classes"] = class_verdicts(windows, limits)
    final_pass = {c["name"] for c in pooled["classes"] if c["final"] and c["state"] == "pass"}
    secondary = []
    secondary_pass = set()
    secondary_key = "r4_content_class" if secondary_partition == "content" else "r4_prompt_band"
    if secondary_partition:
        secondary = pooled["secondary_classes"] = class_verdicts(windows, limits, key=secondary_key)
        secondary_pass = {c["name"] for c in secondary if c["final"] and c["state"] == "pass"}
        pooled["secondary_partition"] = secondary_partition
    for w in windows:
        if w["state"] == "unresolved":
            w["cleared_by_class"] = (w["class"] in final_pass and
                                     (not secondary_partition or w[secondary_key] in secondary_pass))
    pooled["off_distribution"] = off_distribution(windows, limits, rec if r4_frozen is not None else None)
    if frozen_bars is not None:
        outliers = {w["name"] for w in windows if w["ref_nll"] > frozen_bars[w["class"]]}
        outliers.update(pooled["off_distribution"])
        pooled["off_distribution"] = [w["name"] for w in windows if w["name"] in outliers]
    pooled["reference_suspect"] = [w["name"] for w in windows if w["reference_suspect"]]
    suspect_classes = [c["name"] for c in pooled["classes"] if c["final"] and c["reference_suspect"]]
    if suspect_classes:
        pooled["reference_suspect_classes"] = suspect_classes
    pooled["unresolved"] = sorted({w["class"] for w in windows if w["state"] == "unresolved" and not w["cleared_by_class"]} |
                                  {c["name"] for c in pooled["classes"] if c["state"] == "unresolved" or not c["final"]} |
                                  {f"{secondary_partition} {c['name']}" for c in secondary
                                   if c["state"] == "unresolved" or not c["final"]} |
                                  ({"total"} if class_rule and total_unresolved else set()))
    if r4_frozen is not None:
        pooled["r4_frozen"] = _r4_receipt(windows, rec)
        sparse = [c["name"] for c in pooled["r4_frozen"]["classes"] if c["bar"] is None]
        if sparse:
            pooled["unresolved"] = sorted(set(pooled["unresolved"]) | set(sparse))
    if flips is not None:
        cand = {"slots": sum(f["cand"]["slots"] for f in flips), "ids": sum(f["cand"]["ids"] for f in flips)}
        null = {"slots": sum(f["null"]["slots"] for f in flips), "ids": sum(f["null"]["ids"] for f in flips)}
        for x in (cand, null):
            x["rate"] = x["ids"] / x["slots"] if x["slots"] else 0.0
        pooled["flips"] = {"cand": cand, "null": null, "ratio": flip_ratio(cand, null)}
        sites = route_sites(flips, limits["max_flip_ratio"])  # report only, not a check
        if sites:
            pooled["flips"]["route_sites"] = sites
        checks["flip_ratio"] = pooled["flips"]["ratio"] <= limits["max_flip_ratio"]
    checks["classes"] = all(c["state"] != "fail" for c in (*pooled["classes"], *secondary))
    pooled["checks"] = checks
    if not all(checks.values()):
        pooled["state"] = "FAIL"
    elif pooled["reference_suspect"] or suspect_classes or pooled["off_distribution"]:
        pooled["state"] = "HOLD"     # never PASS: the exact path is examined on those windows first
    elif pooled["unresolved"]:
        pooled["state"] = "UNRESOLVED"   # provisional: the lever stays opt-in for these classes
    else:
        pooled["state"] = "PASS"
    pooled["pass"] = pooled["state"] == "PASS"
    return pooled


FLOOR_BARS = ("kl", "top1", "dnll")


def null_floor(windows, pooled, limits=LIMITS):
    """Null-floor rule for the POOLED bars, judged against the pooled null of the same windows (row-weighted).

    A bar is engaged when the pooled null fails it or lies within floor_z of its own row se of failing it (the null is
    not measurably inside the bar). An engaged bar only relaxes: KL <= max(0.02, null + 0.02), top-1 >= min(0.93,
    null - 0.01), dNLL <= max(0.01, null + 0.01). Without the null's evidence for a bar (no per-window null top-1 / null
    NLL rows) that bar stays absolute. The pooled null and its se use the paired per-row averages of all null arms
    (KL without per-row evidence: se 0, agreement without per-row evidence: binomial se)."""
    rows = np.array([w["rows"] for w in windows], np.float64)
    z = limits["floor_z"]
    out = {"z": z}
    nk = float(np.dot(rows, [w["null_kl"] for w in windows]) / rows.sum())
    kr = [w["_rows"].get("null_kl") for w in windows]
    nk_se = mean_se(np.concatenate(kr))[1] if all(x is not None for x in kr) else None
    nt = nt_se = None
    if all("null_top1" in w for w in windows):
        nt = float(np.dot(rows, [w["null_top1"] for w in windows]) / rows.sum())
        tr = [w["_rows"].get("null_top1") for w in windows]
        nt_se = (mean_se(np.concatenate(tr))[1] if all(x is not None for x in tr)
                 else math.sqrt(nt * (1.0 - nt) / rows.sum()))
    nd = nd_se = None
    if all("null_dnll" in w["_rows"] for w in windows):
        nd, nd_se = mean_se(np.concatenate([w["_rows"]["null_dnll"] for w in windows]))
    for b, value, absl, null, se, margin, sign in (
            ("kl", pooled["kl"], limits["max_kl"], nk, nk_se, limits["floor_kl_margin"], 1.0),
            ("top1", pooled["top1"], limits["min_top1"], nt, nt_se, limits["floor_top1_margin"], -1.0),
            ("dnll", pooled["dnll"], limits["max_dnll"], nd, nd_se, limits["floor_dnll_margin"], 1.0)):
        # sign +1: lower is better (value <= limit); -1: higher is better (value >= limit)
        engaged = null is not None and sign * (null - absl) + z * (se or 0.0) >= 0.0
        limit = absl
        if engaged:
            limit = max(absl, null + margin) if sign > 0 else min(absl, null - margin)
        out[b] = {"value": value, "absolute": absl, "null": null, "null_se": se, "margin": margin, "engaged": engaged,
                  "limit": limit, "relaxed": limit != absl, "pass": bool(sign * (limit - value) >= 0.0),
                  "absolute_pass": bool(sign * (absl - value) >= 0.0)}
    out["applied"] = [b for b in FLOOR_BARS if out[b]["relaxed"]]
    out["decisive"] = [b for b in out["applied"] if out[b]["pass"] and not out[b]["absolute_pass"]]
    return out


def floor_line(p):
    """The separate NULL-FLOOR verdict line: every pooled bar, its pooled null, engaged or not, the limit used."""
    f = p["null_floor"]
    parts = []
    for b in FLOOR_BARS:
        x = f[b]
        nul = "null n/a" if x["null"] is None else (
            f"null {x['null']:.5f}" + (f" se {x['null_se']:.5f}" if x["null_se"] is not None else " se n/a"))
        op = ">=" if b == "top1" else "<="
        lim = (f"limit {x['limit']:.5f} = null {'-' if b == 'top1' else '+'} {x['margin']:g}" if x["relaxed"] else
               f"limit {x['absolute']:g} absolute{' (engaged, relax-only)' if x['engaged'] else ''}")
        parts.append(f"{b} {x['value']:.5f} {op} {lim}, {nul} -> {'pass' if x['pass'] else 'FAIL'}")
    tail = ("not applied (every pooled null measurably inside its bar)" if not f["applied"] else
            f"applied to {','.join(f['applied'])}" + (f"; these pooled bars pass ONLY under the floor: {','.join(f['decisive'])}"
                                                      if f["decisive"] else ""))
    policy = "enabled by explicit opt-in" if f["enabled"] else "ADVISORY ONLY; absolute pooled limits govern PASS/FAIL"
    return f"NULL-FLOOR ({policy}; pooled null of the same windows, z {f['z']:g}): " + "; ".join(parts) + f" -> {tail}"


def pool_arms(windows):
    """Row-weighted per-null-arm means over windows ({"kl": [], "dis", "dnll": list or None}); K = 0 when the windows
    do not carry the same number of per-arm values."""
    ks = {len(w.get("_arm", {}).get("kl") or ()) for w in windows}
    if len(ks) != 1 or not ks.pop():
        return {"kl": [], "dis": None, "dnll": None}
    out = {}
    for b, n in (("kl", "rows"), ("dis", "rows"), ("dnll", "dnll_rows")):
        if any(w["_arm"][b] is None for w in windows):
            out[b] = None
            continue
        wt = np.array([w[n] for w in windows], np.float64)
        out[b] = list(np.asarray([w["_arm"][b] for w in windows], np.float64).T @ wt / wt.sum())
    return out


def class_verdicts(windows, limits=LIMITS, *, key="class"):
    """Pool and judge windows by the selected grouping (final on >= min_rows rows)."""
    groups = {}
    for w in windows:
        groups.setdefault(w[key], []).append(w)
    out = []
    for name, ws in groups.items():
        cat = lambda k: np.concatenate([w["_rows"][k] for w in ws])  # noqa: E731
        rows = np.array([w["rows"] for w in ws], np.float64)
        null_kl = float(np.dot(rows, [w["null_kl"] for w in ws]) / rows.sum())
        null_dis = (float(np.dot(rows, [1.0 - w["null_top1"] for w in ws]) / rows.sum())
                    if all("null_top1" in w for w in ws) else 0.0)
        null_d = cat("null_dnll") if all("null_dnll" in w["_rows"] for w in ws) else None
        c = {"name": name, "windows": [w["name"] for w in ws], "rows": sum(w["dnll_rows"] for w in ws)}
        c.update(_judge(cat("kl"), cat("agree"), cat("dnll"), null_kl, null_dis, null_d, limits,
                        arms=pool_arms(ws) if limits.get("rule") == "class" else None))
        c["final"] = c["rows"] >= limits["min_rows"]
        out.append(c)
    return out


def _r4_bar(nlls, limits=LIMITS):
    """R4 off-distribution statistics of a set of reference NLLs: (median, max(factor x median, median + margin))."""
    med = float(np.median([float(x) for x in nlls]))
    return med, max(limits["ref_nll_factor"] * med, med + limits["ref_nll_margin"])


R4_PLAN_SCHEMA = "strix-gate-r4-plan/v2"
R4_SCHEMA = "strix-gate-r4-frozen/v3"
R4_LEGACY_PLAN = "strix-gate-r4-plan/v1"
R4_LEGACY_RECORD = "strix-gate-r4-frozen/v2"
R4_INTAKE_SCHEMA = "strix-gate-r4-intake/v1"
R4_RUNS_SCHEMA = "strix-gate-r4-runs/v1"
R4_REF_RUNS_SCHEMA = "strix-gate-r4-ref-runs/v1"
R4_CLASS_MIN = 3
R4_SUBSTITUTE_DIVISOR = 10
R4_NLL_TOL = 1e-9


def _r4_digest(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()


def _r4_json(path):
    return _r4_decode_json(pathlib.Path(path).read_bytes(), path)


def _r4_decode_json(data, path):
    def unique(pairs):
        doc = {}
        for key, value in pairs:
            if key in doc:
                raise GateError(f"{path}: duplicate JSON key {key}")
            doc[key] = value
        return doc

    return json.loads(data, object_pairs_hook=unique)


def _r4_fields(doc, fields, what):
    if not isinstance(doc, dict) or set(doc) != set(fields.split()):
        raise GateError(f"{what}: expected fields {fields}")


def _r4_text(value):
    return isinstance(value, str) and bool(value.strip())


def _r4_name(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", value))


def _r4_sha(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _r4_timestamp(value):
    return type(value) is int and value > 0


def _r4_pinned(path, pin, what):
    if not path or not _r4_sha(pin):
        raise GateError(f"R4 requires independently pinned {what}")
    doc = _r4_json(path)
    if _r4_digest(doc) != pin:
        raise GateError(f"R4 {what} differs from the independently pinned digest")
    return doc


def _r4_reference_identity(identity):
    fields = "model checkpoint_sha256 tokenizer_sha256 tier profile device_class regime"
    if isinstance(identity, dict) and "build_sha256" in identity:
        fields += " build_sha256"
        if not _r4_sha(identity["build_sha256"]):
            raise GateError("R4 reference identity: invalid build digest")
    _r4_fields(identity, fields, "R4 reference identity")
    if (identity["tier"] not in ("exact", "base") or
            not all(_r4_sha(identity[k]) for k in ("checkpoint_sha256", "tokenizer_sha256")) or
            not all(_r4_text(identity[k]) for k in ("model", "profile", "device_class", "regime"))):
        raise GateError("R4 reference identity: invalid model/checkpoint, tokenizer, tier/profile, device class or regime")
    return identity


def _r4_slot(slot, fmt, name, routes=None):
    fields = "class band tokens ids_sha256 rows labels_sha256"
    if routes is not None and fmt == "steps":
        fields += " first_position"
    replay = routes is not None and routes["mode"] == "replay"
    if replay:
        fields += " route_calls"
    _r4_fields(slot, fields, f"R4 slot {name}")
    if (not all(_r4_text(slot[k]) for k in ("class", "band")) or
            not all(type(slot[k]) is int and slot[k] > 0 for k in ("tokens", "rows")) or
            not all(_r4_sha(slot[k]) for k in ("ids_sha256", "labels_sha256")) or
            ((fmt == "head" or routes is not None) and slot["rows"] >= slot["tokens"])):
        raise GateError(f"R4 slot {name}: invalid class, band, token length, scored rows or hash")
    if "first_position" in slot and (type(slot["first_position"]) is not int or slot["first_position"] < 0):
        raise GateError(f"R4 slot {name}: invalid first scored position")
    if replay:
        calls = slot["route_calls"]
        if (not isinstance(calls, list) or not calls or
                any(not isinstance(call, list) or len(call) != 2 or
                    type(call[0]) is not int or type(call[1]) is not int or call[1] <= 0 for call in calls) or
                sorted({layer for layer, _ in calls}) != routes["layers"]):
            raise GateError(f"R4 slot {name}: invalid declared router call sequence")


def _r4_cell(slot):
    return slot["class"], slot["band"]


def _r4_strict(plan):
    return plan["schema"] == R4_PLAN_SCHEMA


def _r4_plan(plan):
    fields = "schema set_id reference format partition originals reserves extensions"
    strict = isinstance(plan, dict) and plan.get("schema") == R4_PLAN_SCHEMA
    if strict:
        fields += " vocab registered_at_ns routes"
    _r4_fields(plan, fields, "R4 plan")
    fmt = plan["format"]
    if (plan["schema"] not in (R4_PLAN_SCHEMA, R4_LEGACY_PLAN) or not _r4_text(plan["set_id"]) or
            fmt not in ("head", "steps", "spool") or
            plan["partition"] not in ("content", "band")):
        raise GateError("R4 plan: invalid schema, set ID, format or partition")
    _r4_reference_identity(plan["reference"])
    routes = None
    if strict:
        if ("build_sha256" not in plan["reference"] or type(plan["vocab"]) is not int or
                plan["vocab"] < 2 or not _r4_timestamp(plan["registered_at_ns"])):
            raise GateError("R4 plan: reference build, positive registration time and output vocabulary are required")
        routes = plan["routes"]
        _r4_fields(routes, "mode layers top_k", "R4 route policy")
        mode, layers, top_k = (routes[k] for k in ("mode", "layers", "top_k"))
        if (mode not in ("none", "trace", "replay") or not isinstance(layers, list) or
                any(type(i) is not int or i < 0 for i in layers) or layers != sorted(set(layers)) or
                type(top_k) is not int or
                (mode == "none" and (layers or top_k != 0)) or
                (mode != "none" and (not layers or not 1 <= top_k <= 64))):
            raise GateError("R4 plan: invalid expected route mode, layers or top-k")
    originals, reserves, extensions = (plan[k] for k in ("originals", "reserves", "extensions"))
    if not all(isinstance(x, dict) for x in (originals, reserves, extensions)) or len(originals) < R4_CLASS_MIN:
        raise GateError("R4 plan: expected at least three originals and maps for reserves and extensions")
    if (set(reserves) | set(extensions)) - set(originals):
        raise GateError("R4 plan: reserve or extension names an unknown original")
    seen = set(originals)
    prompt_hashes = []
    for name, slot in originals.items():
        if not _r4_name(name):
            raise GateError(f"R4 plan: invalid window name {name!r}")
        _r4_slot(slot, fmt, name, routes)
        prompt_hashes.append(slot["ids_sha256"])
    for original, options in reserves.items():
        if not isinstance(options, list) or not options:
            raise GateError(f"R4 plan: {original} needs an ordered list of reserves")
        for option in options:
            _r4_fields(option, "case slot", f"R4 reserve for {original}")
            case, slot = option["case"], option["slot"]
            if not _r4_name(case) or case in seen:
                raise GateError(f"R4 plan: invalid or repeated reserve {case!r}")
            _r4_slot(slot, fmt, case, routes)
            if _r4_cell(slot) != _r4_cell(originals[original]):
                raise GateError(f"R4 plan: reserve {case} differs in class or band from {original}")
            seen.add(case)
            prompt_hashes.append(slot["ids_sha256"])
    if strict and len(set(prompt_hashes)) != len(prompt_hashes):
        raise GateError("R4 plan: prompts cannot be reused across originals and reserves")
    for name, extension in extensions.items():
        _r4_fields(extension, "rows labels_sha256 reason" if strict else "rows labels_sha256", f"R4 extension {name}")
        if strict and not _r4_text(extension["reason"]):
            raise GateError(f"R4 extension {name}: a preregistered reason is required")
        slot = {**originals[name], "rows": extension["rows"], "labels_sha256": extension["labels_sha256"]}
        _r4_slot(slot, fmt, name, routes)
        if fmt != "head" or slot["rows"] <= originals[name]["rows"]:
            raise GateError(f"R4 extension {name}: expected a longer, nested head slice")
    return plan


def _r4_nll(nll, what):
    if type(nll) not in (int, float) or not 0 <= nll <= sys.float_info.max:
        raise GateError(f"{what}: reference NLL must be finite and nonnegative")
    return nll


def _r4_stats(plan, originals, limits):
    if set(originals) != set(plan["originals"]):
        raise GateError("R4 record: original reference evidence differs from the plan")
    groups = {}
    for name, evidence in originals.items():
        _r4_evidence(evidence, name, plan)
        groups.setdefault(plan["originals"][name]["class"], []).append(evidence["ref_nll"])

    def stats(nlls):
        median, bar = _r4_bar(nlls, limits) if len(nlls) >= R4_CLASS_MIN else (None, None)
        if bar is not None and not math.isfinite(bar):
            raise GateError("R4 record: derived bar must be finite")
        return {"n": len(nlls), "median": median, "bar": bar}

    return {"pooled": stats([w["ref_nll"] for w in originals.values()]),
            "classes": {cls: stats(nlls) for cls, nlls in sorted(groups.items())}}


def _r4_evidence(evidence, name, plan):
    fields = "ref_nll ref_sha256 routes_sha256"
    _r4_fields(evidence, fields + (" stderr_sha256" if _r4_strict(plan) else ""), f"R4 evidence {name}")
    _r4_nll(evidence["ref_nll"], name)
    if not _r4_sha(evidence["ref_sha256"]) or (evidence["routes_sha256"] is not None and
                                             not _r4_sha(evidence["routes_sha256"])):
        raise GateError(f"R4 evidence {name}: invalid reference artifact hash")
    if _r4_strict(plan):
        stderr = evidence["stderr_sha256"]
        if plan["routes"]["mode"] == "replay" and not _r4_sha(stderr):
            raise GateError(f"R4 evidence {name}: reference route receipt digest required")
        if plan["routes"]["mode"] != "replay" and (stderr is not None or evidence["routes_sha256"] is not None):
            raise GateError(f"R4 evidence {name}: unexpected reference route evidence")
        if plan["routes"]["mode"] == "replay" and evidence["routes_sha256"] is None:
            raise GateError(f"R4 evidence {name}: reference routes digest required")


def _r4_alternative(rec, replaced, by):
    plan = rec["plan"]
    original = plan["originals"].get(replaced)
    if original is None:
        raise GateError(f"R4 substitution: {replaced} must be an original slot")
    if by == replaced:
        extension = plan["extensions"].get(replaced)
        if extension is None:
            raise GateError(f"R4 substitution: {replaced} has no preregistered row extension")
        slot = {**original, "rows": extension["rows"], "labels_sha256": extension["labels_sha256"]}
        return slot, {"kind": "preregistered-extension", "original_rows": original["rows"]}
    reserves = plan["reserves"].get(replaced)
    if not reserves or reserves[0]["case"] != by:
        raise GateError(f"R4 substitution: {by} is not the first preregistered reserve for {replaced}")
    # Retrospective receipts can reproduce the historical, pooled reference-only trigger.
    stats = rec["stats"]
    ref_nll = rec["originals"][replaced]["ref_nll"]
    bar = stats["pooled"]["bar"] if rec["retrospective"] else stats["classes"][original["class"]]["bar"]
    if bar is None or ref_nll <= bar:
        raise GateError(f"R4 substitution: {replaced} has no reference-only outlier trigger")
    return reserves[0]["slot"], {"kind": "off-distribution", "original_nll": ref_nll, "bar": bar}


def _r4_expected(rec):
    """Verify the complete ledger and return the exact effective window inventory."""
    ledger = rec["substitutions"]
    plan = rec["plan"]
    expected = {name: (slot, rec["originals"][name]) for name, slot in plan["originals"].items()}
    if not isinstance(ledger, list) or len(ledger) > len(expected) // R4_SUBSTITUTE_DIVISOR:
        raise GateError("R4 substitution cap: at most 10% of original windows")
    cells, replaced_slots = set(), set()
    strict = _r4_strict(plan)
    run_ids = set()
    if strict and rec["reference_runs"] is not None:
        _r4_capture_record(rec["reference_runs"], run_ids, plan["registered_at_ns"])
    if strict and not rec["retrospective"] and not run_ids:
        raise GateError("R4 record requires independent original REF and REF repeat receipts")
    for index, entry in enumerate(ledger):
        fields = "previous_sha256 replaced by reason approval slot reference selection"
        _r4_fields(entry, fields + (" reference_runs" if strict else ""), "R4 substitution")
        replaced, by = entry["replaced"], entry["by"]
        if not _r4_name(replaced) or not _r4_name(by) or replaced in replaced_slots:
            raise GateError("R4 substitution: invalid or repeated original slot")
        if not _r4_text(entry["reason"]) or not _r4_text(entry["approval"]):
            raise GateError("R4 substitution: reason and independent approval are required")
        prior = _r4_digest({**rec, "substitutions": ledger[:index]})
        if entry["previous_sha256"] != prior:
            raise GateError("R4 substitution: previous record digest differs")
        slot, trigger = _r4_alternative(rec, replaced, by)
        extension = trigger["kind"] == "preregistered-extension"
        if strict and extension and entry["reason"] != plan["extensions"][replaced]["reason"]:
            raise GateError("R4 substitution: extension reason differs from the preregistered reason")
        if strict:
            if entry["reference_runs"] is not None:
                _r4_capture_record(entry["reference_runs"], run_ids, plan["registered_at_ns"])
            elif not rec["retrospective"]:
                raise GateError("R4 substitution requires independent reference run receipts")
        if entry["slot"] != slot:
            raise GateError("R4 substitution: replacement hash, class, band or scored slice differs from the plan")
        cell = _r4_cell(slot)
        if cell in cells:
            raise GateError("R4 substitution cap: at most one change per class-band cell")
        cells.add(cell)
        replaced_slots.add(replaced)
        evidence = entry["reference"]
        _r4_evidence(evidence, by, plan)
        proof = {"ref_repeat_sha256": evidence["ref_sha256"], "routes_repeat_sha256": evidence["routes_sha256"]}
        if strict and extension:
            trigger["overlap_sha256"] = rec["originals"][replaced]["ref_sha256"]
        historical_extension = rec["retrospective"] and extension
        selection = entry["selection"]
        if selection != {**trigger, **proof} and not (historical_extension and
                selection == {**trigger, "ref_repeat_sha256": None, "routes_repeat_sha256": None}):
            raise GateError("R4 substitution: missing or inconsistent reference-only selection evidence")
        del expected[replaced]
        expected[by] = slot, evidence
    return expected


def load_r4_frozen(path, pin, limits=LIMITS):
    """Verify against the independently recorded digest, including the complete substitution ledger."""
    doc = _r4_json(path)
    strict = isinstance(doc, dict) and doc.get("schema") == R4_SCHEMA
    fields = "schema plan_sha256 plan retrospective originals stats substitutions record_sha256"
    _r4_fields(doc, fields + (" reference_runs" if strict else ""), "R4 record")
    rec = {k: v for k, v in doc.items() if k != "record_sha256"}
    if not _r4_sha(pin):
        raise GateError("R4 requires the independently pinned record digest (--r4-sha256)")
    if doc["schema"] not in (R4_SCHEMA, R4_LEGACY_RECORD) or type(rec["retrospective"]) is not bool:
        raise GateError(f"{path}: invalid R4 record schema")
    if not isinstance(rec["originals"], dict):
        raise GateError("R4 record: invalid original reference evidence")
    plan = _r4_plan(rec["plan"])
    if strict != _r4_strict(plan):
        raise GateError("R4 record and plan schemas differ")
    if _r4_digest(plan) != rec["plan_sha256"]:
        raise GateError("R4 record: preregistered plan digest differs")
    if _r4_stats(plan, rec["originals"], limits) != rec["stats"]:
        raise GateError("R4 record: per-class or pooled n/median/bar differs from the original windows")
    if doc["record_sha256"] != pin or _r4_digest(rec) != pin:
        raise GateError("R4 record differs from the independently pinned record digest")
    return rec, _r4_expected(rec)


def _r4_token_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def _r4_inputs(case, slot, ids, head, plan):
    if ids is None or len(ids) != slot["tokens"] or _r4_token_sha(ids) != slot["ids_sha256"]:
        raise GateError(f"{case}: R4 input content hash or token length differs")
    rows = slot["rows"]
    if _r4_strict(plan) and ((ids < 0).any() or (ids >= plan["vocab"]).any()):
        raise GateError(f"{case}: R4 prompt ID outside the pinned vocabulary")
    if head or _r4_strict(plan):
        labels = ids[1:rows + 1] if plan["format"] == "spool" else ids[-rows:]
        if _r4_token_sha(labels) != slot["labels_sha256"]:
            raise GateError(f"{case}: R4 scored labels or row selection differs")
    return {"ids": ids, "rows": rows + 1} if head else {}


def _r4_artifact(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _r4_dump(path, plan, slot, ids):
    """Validate a dump against the plan, returning the digest of the bytes validated."""
    fmt, vocab, rows = plan["format"], plan["vocab"], slot["rows"]
    if fmt == "head":
        if path.stat().st_size != (rows + 1) * vocab * 4:
            raise GateError(f"{path}: R4 head shape differs from the pinned rows and vocabulary")
        return _r4_artifact(path)
    from tools.qualification.option_qual.records import SPOOL_MAGIC, reader

    digest = hashlib.sha256()
    if fmt == "spool":
        header = SPOOL_MAGIC + struct.pack("<QQQ", vocab, rows, len(ids)) + ids.astype("<u4").tobytes()

        class SpoolHash:
            def update(self, block):
                at = self.offset
                end = min(at + len(block), len(header))
                if at < end and block[:end - at] != header[at:end]:
                    raise GateError(f"{path}: R4 spool prompt IDs or shape differ from the pinned plan")
                self.offset += len(block)
                digest.update(block)

            offset = 0

        hasher = SpoolHash()
        first, labels = 0, ids[1:rows + 1]
    else:
        hasher = digest
        first, labels = slot["first_position"], ids[-rows:]
    count = 0
    for i, row in enumerate(reader(fmt)(path, hasher)):
        if (i >= rows or row.step != i or row.position != first + i or
                row.label != labels[i] or row.logits.size != vocab):
            raise GateError(f"{path}: R4 row {i} differs from the pinned position, label or vocabulary")
        count += 1
    if count != rows:
        raise GateError(f"{path}: R4 scored row count differs")
    return digest.hexdigest()


def _r4_overlap(path, slot, original, frozen, info):
    """Hash the nested original selection, including the final unscored row."""
    skip = (slot["rows"] - original["rows"]) * info["vocab"] * 4
    whole, overlap = hashlib.sha256(), hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            whole.update(block)
            overlap.update(block[skip:])
            skip = max(0, skip - len(block))
    if whole.hexdigest() != info["ref_sha256"] or overlap.hexdigest() != frozen["ref_sha256"]:
        raise GateError(f"{path}: R4 extension changes the frozen reference overlap")
    return overlap.hexdigest()


def _r4_checked_bytes(path, pin):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise GateError(f"{path}: R4 run artifact hash differs")
    return data


def _r4_capture_record(capture, seen, registered):
    _r4_fields(capture, "sha256 run_ids finished_at_ns", "R4 reference run evidence")
    if not _r4_timestamp(capture["finished_at_ns"]) or capture["finished_at_ns"] <= registered:
        raise GateError("R4 reference run chronology differs from the registered plan")
    ids = capture["run_ids"]
    if (not _r4_sha(capture["sha256"]) or not isinstance(ids, list) or len(ids) != 2 or
            not all(_r4_name(r) for r in ids) or
            len(set(ids)) != 2 or seen.intersection(ids)):
        raise GateError("R4 reference requires distinct independent run identities")
    seen.update(ids)


def _r4_run_arms(doc, roles, slots, plan, after, seen):
    """Validate the role and per-window assertions of a pinned executor receipt."""
    arms = doc["arms"]
    _r4_fields(arms, " ".join(roles), "R4 run receipt arms")
    mode = plan["routes"]["mode"]
    for arm, (role, identity) in roles.items():
        run = arms[arm]
        _r4_fields(run, "role identity run_id started_at_ns finished_at_ns windows", f"R4 run {arm}")
        run_id, start, finish = (run[k] for k in ("run_id", "started_at_ns", "finished_at_ns"))
        if run["role"] != role or run["identity"] != identity:
            raise GateError(f"{arm}: R4 run role or numerical identity differs")
        if not _r4_name(run_id) or run_id in seen:
            raise GateError(f"{arm}: R4 requires distinct independent run identities")
        seen.add(run_id)
        if not _r4_timestamp(start) or not _r4_timestamp(finish) or not after < start <= finish:
            raise GateError(f"{arm}: R4 run chronology differs from the approved intake or plan")
        _r4_fields(run["windows"], " ".join(slots), f"R4 run {arm} window inventory")
        for case, window in run["windows"].items():
            _r4_fields(window, "slot vocab logits_sha256 routes_sha256 stderr_sha256 replay_sha256", f"R4 run {arm}/{case}")
            if (_r4_digest(window["slot"]) != _r4_digest(slots[case]) or type(window["vocab"]) is not int or
                    window["vocab"] != plan["vocab"]):
                raise GateError(f"{arm}/{case}: R4 run window inventory or vocabulary differs")
            route_file = mode == "replay" and role in ("reference", "reference-repeat", "candidate-free", "null-free")
            stderr = mode == "replay"
            replay = mode == "replay" and role in ("candidate", "null")
            for field, required in (("logits_sha256", True), ("routes_sha256", route_file),
                                    ("stderr_sha256", stderr), ("replay_sha256", replay)):
                if not (_r4_sha(window[field]) if required else window[field] is None):
                    raise GateError(f"{arm}/{case}: R4 run requires the declared {field} evidence")
    return arms


def _r4_distinct(paths, seen):
    for path in paths:
        st = path.stat()
        key = st.st_dev, st.st_ino
        if key in seen:
            raise GateError(f"{path}: R4 requires separate artifacts for each role and window")
        seen.add(key)


def _r4_capture_runs(a, plan, slots, previous):
    doc = _r4_pinned(a.r4_runs, a.r4_runs_sha256, "reference run receipts (--r4-runs and --r4-runs-sha256)")
    _r4_fields(doc, "schema plan_sha256 previous_sha256 arms", "R4 reference run receipts")
    if (doc["schema"] != R4_REF_RUNS_SCHEMA or doc["plan_sha256"] != _r4_digest(plan) or
            doc["previous_sha256"] != previous):
        raise GateError("R4 reference run receipts belong to another plan or record version")
    _r4_arm_names((a.ref, a.ref_repeat))
    roles = {a.ref: ("reference", plan["reference"]), a.ref_repeat: ("reference-repeat", plan["reference"])}
    seen = set()
    arms = _r4_run_arms(doc, roles, slots, plan, plan["registered_at_ns"], seen)
    return arms, {"sha256": a.r4_runs_sha256, "run_ids": sorted(seen),
                  "finished_at_ns": max(run["finished_at_ns"] for run in arms.values())}


def _r4_arm_names(arms):
    if not all(_r4_name(arm) for arm in arms) or len(set(arms)) != len(arms):
        raise GateError("R4 requires distinct arm names for separate roles")


def _r4_qualification(a, rec, expected):
    plan = rec["plan"]
    mode = plan["routes"]["mode"]
    if mode == "trace":
        raise GateError("R4 trace mode is diagnostic-only: qualifying MoE requires replay")
    intake = _r4_pinned(a.r4_intake, a.r4_intake_sha256, "intake (--r4-intake and --r4-intake-sha256)")
    _r4_fields(intake, "schema qualification_id plan_sha256 record_sha256 approval approved_at_ns "
               "reuse_approval candidate tier allow_null_floor null_order null_controls", "R4 intake")
    if (intake["schema"] != R4_INTAKE_SCHEMA or intake["plan_sha256"] != rec["plan_sha256"] or
            intake["record_sha256"] != a.r4_sha256):
        raise GateError("R4 intake authorizes a different plan or final record")
    qid = intake["qualification_id"]
    reuse = intake["reuse_approval"]
    if (not _r4_text(qid) or not _r4_text(intake["approval"]) or
            not (reuse is None if qid == plan["set_id"] else _r4_text(reuse))):
        raise GateError("R4 intake requires approval and explicit authorization for reference reuse")
    if (intake["tier"] != a.tier or intake["allow_null_floor"] is not a.allow_null_floor or
            intake["null_order"] != a.null):
        raise GateError("R4 requested scoring policy differs from the intake")
    candidate = intake["candidate"]
    _r4_fields(candidate, "lever profile build_sha256", "R4 candidate identity")
    if not _r4_text(candidate["lever"]) or not _r4_text(candidate["profile"]) or not _r4_sha(candidate["build_sha256"]):
        raise GateError("R4 intake: invalid candidate lever, profile or build digest")
    free = (a.cand_free, a.null_free) if mode == "replay" else ()
    _r4_arm_names((a.ref, a.cand, *a.null, *free))
    if a.trace_diag or (mode != "replay" and (a.cand_free is not None or a.null_free is not None)):
        raise GateError("R4 route evidence must use the approved receipt mode")
    controls = intake["null_controls"]
    _r4_fields(controls, " ".join(a.null), "R4 intake null controls")
    if not all(_r4_text(control) for control in controls.values()):
        raise GateError("R4 intake requires an evaluation-order identity for every null")
    roles = {a.cand: ("candidate", candidate)}
    roles.update({n: ("null", {"reference": plan["reference"], "control": controls[n]}) for n in a.null})
    if mode == "replay":
        roles[a.cand_free] = "candidate-free", candidate
        roles[a.null_free] = "null-free", roles[a.null[0]][1]
    runs = _r4_pinned(a.r4_runs, a.r4_runs_sha256, "scored run receipts (--r4-runs and --r4-runs-sha256)")
    _r4_fields(runs, "schema intake_sha256 record_sha256 null_order arms", "R4 scored run receipts")
    if (runs["schema"] != R4_RUNS_SCHEMA or runs["intake_sha256"] != a.r4_intake_sha256 or
            runs["record_sha256"] != a.r4_sha256 or runs["null_order"] != a.null):
        raise GateError("R4 scored run receipts belong to another qualification, record or null order")
    captures = [rec["reference_runs"], *(e["reference_runs"] for e in rec["substitutions"])]
    approval = intake["approved_at_ns"]
    if not _r4_timestamp(approval) or approval <= max(c["finished_at_ns"] for c in captures):
        raise GateError("R4 intake must approve the final record after reference capture and before scoring")
    seen = {r for c in captures for r in c["run_ids"]}
    arms = _r4_run_arms(runs, roles, {c: slot for c, (slot, _) in expected.items()}, plan, approval, seen)
    return intake, {arm: run["windows"] for arm, run in arms.items()}


def _r4_routes(out, case, arm):
    path = out / "routes" / f"{case}.{arm}.rte"
    return _r4_artifact(path) if path.exists() else None


def _r4_route_file(path, pin, policy, slot):
    calls = _parse_routes(_r4_checked_bytes(path, pin), path, strict=True)
    if [[layer, len(ids)] for layer, ids, _ in calls] != slot["route_calls"]:
        raise GateError(f"{path}: R4 incomplete route row coverage for the declared router call sequence")
    for _, ids, weights in calls:
        if ids.shape[1] != policy["top_k"] or not np.isfinite(weights).all():
            raise GateError(f"{path}: R4 route top-k or weights differ from the declared coverage")
        if ids.shape[1] > 1:
            ordered = np.sort(ids, axis=1)
            if (ordered[:, :-1] == ordered[:, 1:]).any():
                raise GateError(f"{path}: R4 route row has repeated expert IDs")
    return calls


def _r4_route_log(path, pin):
    marker = b"strix-route-file/v1"
    found = [line[len(marker):] for line in _r4_checked_bytes(path, pin).splitlines() if line.startswith(marker)]
    if len(found) != 1:
        raise GateError(f"{path}: expected one strix-route-file/v1 receipt line, found {len(found)}")
    receipt = _r4_decode_json(found[0], path)
    if (not isinstance(receipt, dict) or
            ("local_flips" in receipt and not isinstance(receipt["local_flips"], dict))):
        raise GateError(f"{path}: invalid route receipt")
    return receipt


def _r4_free_route(receipt, calls, path):
    output = receipt.get("out")
    if (not isinstance(output, dict) or "in" in receipt or
            any(type(output.get(k)) is not int for k in ("records", "rows")) or
            output.get("records") != len(calls) or output.get("rows") != sum(len(ids) for _, ids, _ in calls) or
            type(output.get("path")) is not str or pathlib.PurePath(output["path"]).name != path.name):
        raise GateError(f"{path}: R4 free-running route receipt differs from the captured routes")


def _r4_null_route(receipt, control, what):
    null = receipt.get("null")
    if isinstance(null, dict):
        if null.get("order") == control and type(null.get("applications")) is int and null["applications"] > 0:
            return
        if ("order" not in null and all(type(null.get(k)) is int for k in ("layer", "seed", "nudged")) and
                null["nudged"] > 0 and control == f"route-nudge/{null['layer']}/{null['seed']}"):
            return
    raise GateError(f"{what}: R4 null route receipt does not show the approved control")


def _r4_case_routes(a, out, case, plan, slot, pinned, intake, artifacts, seen):
    policy = plan["routes"]
    mode = policy["mode"]
    route = lambda arm: out / "routes" / f"{case}.{arm}.rte"  # noqa: E731
    err = lambda arm: out / "log" / f"{case}.{arm}.stderr"  # noqa: E731
    allowed = {a.ref, a.cand_free, a.null_free} if mode == "replay" else set()
    for arm in {a.ref, *artifacts} - allowed:
        if route(arm).exists():
            raise GateError(f"{case}.{arm}: R4 unexpected route artifact for the approved evidence mode")
    if mode == "none":
        return None, None
    _r4_distinct((route(arm) for arm in allowed), seen)
    _r4_distinct((err(arm) for arm in (a.ref, *artifacts)), seen)
    ref = _r4_route_file(route(a.ref), pinned["routes_sha256"], policy, slot)
    ref_log = _r4_route_log(err(a.ref), pinned["stderr_sha256"])
    _r4_free_route(ref_log, ref, route(a.ref))
    controls = intake["null_controls"]
    replay = {}
    for arm in (a.cand, *a.null):
        log = _r4_route_log(err(arm), artifacts[arm]["stderr_sha256"])
        if artifacts[arm]["replay_sha256"] != pinned["routes_sha256"]:
            raise GateError(f"{case}.{arm}: R4 replay receipt binds a different reference route artifact")
        if arm in controls:
            _r4_null_route(log, controls[arm], err(arm))
        elif "null" in log:
            raise GateError(f"{case}.{arm}: R4 candidate unexpectedly applied a null control")
        source = log.get("in")
        if (not isinstance(source, dict) or not {"path", "complete", "consumed", "records", "rows"} <= source.keys() or
                type(source["path"]) is not str or source["complete"] is not True or
                any(type(source[k]) is not int for k in ("consumed", "records", "rows")) or
                source["rows"] != ref_log["out"]["rows"] or "out" in log):
            raise GateError(f"{case}.{arm}: R4 incomplete replay route coverage")
        # R4 preregisters the call sequence and row counts: no row-sequence replay, no trimmed tail.
        replay[arm] = check_replay(ref_log, log, route(a.ref), f"{case}.{arm}", null=arm in controls, allow_rechunk=False)
    flips = {}
    for role, arm in (("cand", a.cand_free), ("null", a.null_free)):
        calls = _r4_route_file(route(arm), artifacts[arm]["routes_sha256"], policy, slot)
        log = _r4_route_log(err(arm), artifacts[arm]["stderr_sha256"])
        _r4_free_route(log, calls, route(arm))
        if role == "null":
            _r4_null_route(log, controls[a.null[0]], err(arm))
        elif "null" in log:
            raise GateError(f"{case}.{arm}: R4 candidate unexpectedly applied a null control")
        flips[role] = _route_flips(ref, calls, route(arm))
    return flips, {"cand": replay[a.cand], "null": [replay[n] for n in a.null]}


def _r4_reference(case, slot, arrays, info, routes, plan, stderr=None):
    if info["rows"] != slot["rows"] or _r4_token_sha(arrays["label"]) != slot["labels_sha256"]:
        raise GateError(f"{case}: R4 scored labels or row count differs")
    nll = arrays["nll_r"]
    if (nll < 0).any() or not np.isfinite(nll).all():
        raise GateError(f"{case}: reference NLL must be finite and nonnegative on every row")
    if _r4_strict(plan) and info["vocab"] != plan["vocab"]:
        raise GateError(f"{case}: R4 reduced vocabulary differs from the pinned plan")
    evidence = {"ref_nll": _r4_nll(float(nll.mean()), case), "ref_sha256": info["ref_sha256"], "routes_sha256": routes}
    if _r4_strict(plan):
        evidence["stderr_sha256"] = stderr
    return evidence


def _r4_inventory(live, expected):
    live, expected = set(live), set(expected)
    missing, extra = sorted(expected - live), sorted(live - expected)
    if missing or extra:
        raise GateError(f"R4 window inventory differs: missing {missing}; unexpected {extra}")


def _r4_discover(out, pattern, arm):
    # Discover the live reference set independently of --cases and the prompt manifest.
    template = (out / pattern.format(case="\0", arm=arm)).as_posix()
    if template.count("\0") != 1:
        raise GateError("R4 logit path must contain one {case}")
    prefix, suffix = template.split("\0")
    wildcard = glob.escape(prefix) + "*" + glob.escape(suffix)
    return {path[len(prefix):len(path) - len(suffix) if suffix else None]
            for path in (pathlib.Path(p).as_posix() for p in glob.iglob(wildcard))}


def _r4_run(a, manifest, out, pattern, limits):
    rec, expected = load_r4_frozen(a.r4_frozen, getattr(a, "r4_sha256", None), limits)
    plan = rec["plan"]
    _r4_run_identity(a, plan)
    if getattr(a, "r4_regime", None) not in (None, plan["reference"]["regime"]):
        raise GateError("R4 regime differs from the pinned reference identity")
    if a.format != plan["format"]:
        raise GateError("R4 logit format differs from the pinned plan")
    if getattr(a, "classes", None) is not None:
        raise GateError("R4 class partition comes from the pinned plan; omit --classes")
    if (rec["retrospective"] or not _r4_strict(plan)) and not getattr(a, "r4_diagnostic", False):
        raise GateError("R4 retrospective or legacy record requires --r4-diagnostic")
    if manifest is None:
        raise GateError("R4 requires --manifest with the complete effective window set")
    _r4_inventory(manifest, expected)
    for arm in (a.ref, a.cand, *a.null):
        _r4_inventory(_r4_discover(out, pattern, arm), expected)
    if a.cases is not None:
        _r4_inventory(a.cases, expected)
        if len(a.cases) != len(expected):
            raise GateError("R4 --cases repeats a window")
    return rec, expected


def _r4_check_reference(case, actual, expected):
    ref = expected["ref_nll"]
    if (actual["ref_sha256"] != expected["ref_sha256"] or
            actual["routes_sha256"] != expected["routes_sha256"] or
            actual.get("stderr_sha256") != expected.get("stderr_sha256")):
        raise GateError(f"{case}: R4 reference artifact hash differs")
    if abs(actual["ref_nll"] - ref) > R4_NLL_TOL * max(1.0, ref):
        raise GateError(f"{case}: R4 reference NLL differs from the pinned value")


def _r4_receipt(windows, rec):
    plan, stats = rec["plan"], rec["stats"]
    classes = []
    live_median, live_bar = _r4_bar([w["ref_nll"] for w in windows])
    for cls, st in sorted(stats["classes"].items()):
        live = sorted((w for w in windows if w["r4_content_class"] == cls), key=lambda w: (-w["ref_nll"], w["name"]))
        classes.append({"name": cls, **st, "live": len(live), "highest": [live[0]["name"], live[0]["ref_nll"]],
                        "flagged": [w["name"] for w in live if w["off_distribution"]]})
    return {"set_id": plan["set_id"], "reference": plan["reference"], "record_sha256": _r4_digest(rec),
            "plan_sha256": rec["plan_sha256"], "retrospective": rec["retrospective"], "pooled_diagnostic": stats["pooled"],
            "live_median": live_median, "live_bar": live_bar, "classes": classes, "substitutions": rec["substitutions"]}


def _r4_lines(r):
    pooled = r["pooled_diagnostic"]
    lines = [f"R4 frozen {r['set_id']} {r['reference']['regime']}: record sha256 {r['record_sha256']}; "
             f"plan sha256 {r['plan_sha256']}",
             f"R4 pooled diagnostic: {pooled['n']} original windows median {pooled['median']:.3f} bar {pooled['bar']:.3f}; "
             f"live median {r['live_median']:.3f} bar {r['live_bar']:.3f}"]
    for c in r["classes"]:
        bar = (f"bar {c['bar']:.3f} (median {c['median']:.3f})" if c["bar"] is not None
               else f"provisional (requires {R4_CLASS_MIN} original windows)")
        lines.append(f"R4 class {c['name']}: {c['n']} original windows, {bar}; live {c['live']}, "
                     f"highest {c['highest'][0]} {c['highest'][1]:.3f}, flagged {','.join(c['flagged']) or 'none'}")
    lines.extend(f"R4 substitution: {s['replaced']} -> {s['by']} [{s['slot']['class']}, {s['slot']['band']}] "
                 f"approval {s['approval']}, {s['selection']['kind']}: {s['reason']}" for s in r["substitutions"])
    return lines


def off_distribution(windows, limits=LIMITS, frozen=None):
    """Windows whose reference NLL is far above the gate set's (control / chat-template ids, a timing prompt).
    A verified record supplies the original per-class bars."""
    if frozen is not None:
        bars = {c: st["bar"] for c, st in frozen["stats"]["classes"].items() if st["bar"] is not None}
        flagged = [w["name"] for w in windows if w["ref_nll"] > bars.get(w["r4_content_class"], math.inf)]
    elif len(windows) < 3:
        return []
    else:
        bar = _r4_bar([w["ref_nll"] for w in windows], limits)[1]
        flagged = [w["name"] for w in windows if w["ref_nll"] > bar]
    for w in windows:
        w["off_distribution"] = w["name"] in flagged
    return flagged


def tier_line(tier, limits):
    return (f"TIER {tier}: KL <= {limits['max_kl']:g}, top-1 >= {limits['min_top1']:g}, "
            f"dNLL <= {limits['max_dnll']:g}, route flip ratio <= {limits['max_flip_ratio']:g}; "
            f"hard window limits KL <= {limits['catastrophic_window_kl']:g}, "
            f"top-1 >= {limits['catastrophic_window_top1']:.2f}")


def _se_text(value):
    return "n/a" if value is None else f"{value:.5f}"


def window_line(w, flips=None, limits=LIMITS, *, flip_scope="free"):
    fl = ""
    if flips:
        fl = (f"; flips {flip_scope} cand {flips['cand']['rate']:.3e} null {flips['null']['rate']:.3e} ratio "
              f"{flip_ratio(flips['cand'], flips['null']):.2f}")
        if flips["cand"].get("max_abs_weight_delta") is not None:
            fl += (f"; max matched route weight delta cand {flips['cand']['max_abs_weight_delta']:.3e} "
                   f"null {flips['null']['max_abs_weight_delta']:.3e}; RMS cand {flips['cand']['rms_weight_delta']:.3e} "
                   f"null {flips['null']['rms_weight_delta']:.3e}")
    nt = f", null {w['null_top1']:.4f}" if "null_top1" in w else ""
    nd = (f"; null dNLL {w['null_dnll']:+.5f} se {_se_text(w['null_dnll_se'])}" if "null_dnll" in w else "; null dNLL n/a")
    cap = f" (rows se {w['dnll_se_rows']:.5f}, capped 1.5 x null)" if "dnll_se_rows" in w else ""
    flags = "".join(f" [{f}]" for f in ("reference_suspect", "off_distribution") if w.get(f))
    if w.get("catastrophic"):
        flags += f" [catastrophic window: {','.join(w['catastrophic'])}]"
    if w.get("cleared_by_class"):
        flags += f" [cleared by class {w['class']}]"
    return (f"window {w['name']} [{w['class']}]: rows {w['rows']} ref NLL {w['ref_nll']:.3f} KL {w['kl']:.5f} (limit "
            f"{w['kl_limit']:.5f} = max({limits['max_kl']:g}, 1.5 x null {w['null_kl']:.5f})) top-1 {w['top1']:.4f} "
            f"(limit "
            f"{w['top1_limit']:.4f}{nt}; pass >= {w['top1_pass']:.4f}) dNLL {w['dnll']:+.5f} se {_se_text(w['dnll_se'])}{cap} "
            f"(pass <= {limits['max_dnll']:+g}, fail > {w['dnll_limit']:+.5f}){nd}{fl}"
            + (f" [advisory {_state_text(w['advisory'])}] guard KL <= {w['guard_kl']:.5f}, top-1 >= "
               f"{limits['catastrophic_window_top1']:.2f}" if "advisory" in w else "")
            + f" -> {_state_text(w)}{flags}")


def _state_text(x):
    st = x["state"]
    return st.upper() + ("" if st == "pass" else " " + ",".join(k for k, v in x["states"].items() if v == st))


def spread_text(x):
    """The class rule's null term: K nulls and the mean + z sd bars (empty without the class rule)."""
    sp = x.get("null_spread")
    if sp is None:
        return ""
    if not sp["enough"]:
        return f" [nulls {sp['k']} < 3: bars as before the class rule]"
    return f" [nulls {sp['k']}: mean + 2 sd KL {sp['kl']:.5f}" + "".join(
        f", {b} {sp[b]:+.5f}" for b in ("dis", "dnll") if sp.get(b) is not None) + "]"


def class_line(c, partition="class"):
    flag = " [reference_suspect]" if c["reference_suspect"] else ""
    return (f"{partition} {c['name']}: windows {len(c['windows'])} rows {c['rows']} ({'final' if c['final'] else 'provisional'}, "
            f">= {LIMITS['min_rows']}) KL {c['kl']:.5f} (<= {c['kl_limit']:.5f}) top-1 {c['top1']:.4f} (pass >= "
            f"{c['top1_pass']:.4f}, fail < {c['top1_limit']:.4f}) dNLL {c['dnll']:+.5f} se {_se_text(c['dnll_se'])} (pass <= "
            f"{c['dnll_pass']:+.5f}, fail > {c['dnll_limit']:+.5f}){spread_text(c)} -> {_state_text(c)}{flag}")


def pooled_line(p, limits=LIMITS, *, flip_scope="free"):
    fl = ""
    if "flips" in p:
        f = p["flips"]
        fl = (f"; route flips {flip_scope} cand {f['cand']['rate']:.3e} / null {f['null']['rate']:.3e} = {f['ratio']:.2f} "
              f"(<= {limits['max_flip_ratio']:g})")
    bad = [k for k, ok in p["checks"].items() if not ok]
    why = {"FAIL": ",".join(bad), "UNRESOLVED": "classes " + ",".join(p.get("unresolved", [])) + " (provisional: opt-in there)",
           "HOLD": "; ".join(x for x in (
               ("reference suspect " + ",".join(p.get("reference_suspect", []))) if p.get("reference_suspect") else "",
               ("reference suspect class " + ",".join(p["reference_suspect_classes"])) if p.get("reference_suspect_classes") else "",
               ("off-distribution reference " + ",".join(p.get("off_distribution", []))) if p.get("off_distribution") else "")
               if x) + " (examine the exact path on those windows, then re-run)", "PASS": ""}[p["state"]]
    primary = "band" if p.get("secondary_partition") == "content" else "class"
    lines = [class_line(c, primary) for c in p.get("classes", [])]
    lines.extend(class_line(c, p["secondary_partition"]) for c in p.get("secondary_classes", []))
    lines.append(floor_line(p))
    rs = p.get("flips", {}).get("route_sites")
    if rs:
        w = rs["worst"]
        lines.append(f"ROUTE-SITES worst L{w['layer']} ratio {w['ratio']:.2f} (cand {w['cand_flips']} / null "
                     f"{w['null_flips']}); sites over {rs['limit']:g}: {rs['over_limit']}/{rs['count']} (report only)")
    lim = {b: p["null_floor"][b]["limit" if p["null_floor"]["enabled"] else "absolute"] for b in FLOOR_BARS}
    if "total" in p:
        t = p["total"]
        lim = {"kl": t["kl_limit"], "top1": t["top1_pass"], "dnll": t["dnll_pass"]}
        if p["null_floor"]["enabled"]:
            lim = {b: (p["null_floor"][b]["limit"] if p["null_floor"][b]["relaxed"] else lim[b]) for b in FLOOR_BARS}
        lines.append(f"TOTAL (class rule): KL <= {t['kl_limit']:.5f}, top-1 pass >= {t['top1_pass']:.4f} fail < "
                     f"{t['top1_limit']:.4f}, dNLL pass <= {t['dnll_pass']:+.5f} fail > {t['dnll_limit']:+.5f}"
                     f"{spread_text(t)} -> {_state_text(t)}")
    lines.append(f"POOLED v2 rows {p['rows']} (dNLL rows {p['dnll_rows']}, >= {LIMITS['min_rows']}): KL {p['kl']:.5f} "
                 f"(<= {lim['kl']:.5g}) top-1 {p['top1']:.4f} (>= {lim['top1']:.5g}) dNLL {p['dnll']:+.5f} (<= "
                 f"{lim['dnll']:+.5g}) se {p['dnll_se']:.5f}{fl} -> {p['state']}"
                 + (f" {why}" if why else ""))
    return "\n".join(lines)


def _option_qual_reduce():
    root = pathlib.Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools.qualification.option_qual.reduce import reduce_pair  # noqa: E402
    return reduce_pair


def read_manifest(path, opener=None):
    """Prompt manifest rows NAME TOKENS IDS_PATH [ARMS] -> {name: ids}; the IDs file is whitespace-separated (a relative
    path is next to the manifest)."""
    path, rows = pathlib.Path(path), {}
    with open(path, encoding="utf-8", opener=opener) as f:
        lines = f.read().splitlines()
    for line in lines:
        f = line.split()
        if not f or f[0].startswith("#"):
            continue
        if len(f) < 3:
            raise GateError(f"{path}: manifest row {line!r} needs NAME TOKENS IDS_PATH")
        if f[0] in rows:
            raise GateError(f"{path}: case {f[0]} twice")
        ids_path = pathlib.Path(f[2]) if pathlib.Path(f[2]).is_absolute() else path.parent / f[2]
        with open(ids_path, encoding="utf-8", opener=opener) as ids_file:
            ids = np.array(ids_file.read().split(), dtype=np.int64)
        if ids.size != int(f[1]):
            raise GateError(f"{path}: {f[0]} has {ids.size} IDs, the manifest says {f[1]}")
        rows[f[0]] = ids
    return rows


TRACE_DIAG = re.compile(r'^\{"diag":1,"case":"([^"]+)","arm":"([^"]+)"')


def read_trace_diag(paths, opener=None):
    """Free-running route flips from an engine's per-layer trace, for engines without a route tap: lines
    {"diag":1,"case":C,"arm":A,...,"layers":[{"l":0,...,"router_ids":I,...},...]} where router_ids counts the
    reference's selected experts missing from the arm's selection on that layer (order-free, over the traced rows).
    Returns {(case, arm): (ids, layer_ids)}; a diag line without layers (trace off) is skipped."""
    out = {}
    for p in paths or []:
        with open(p, encoding="utf-8", errors="replace", opener=opener) as f:
            lines = f.read().splitlines()
        for line in lines:
            m = TRACE_DIAG.match(line)
            if not m:
                continue
            layers = json.loads(line).get("layers", [])
            if not layers:
                continue
            per_layer = {}
            for layer in layers:
                number, ids = layer.get("l"), layer.get("router_ids")
                if type(number) is not int or number < 0 or number in per_layer or type(ids) is not int or ids < 0:
                    raise GateError(f"{p}: invalid router trace layers for {m.group(1)}.{m.group(2)}")
                per_layer[number] = ids
            if m.groups() in out:
                raise GateError(f"{p}: a second trace of {m.group(1)}.{m.group(2)}")
            out[m.groups()] = (sum(per_layer.values()), tuple(sorted(per_layer)))
    return out


def null_moved(name, null_kls):
    """A null arm equal to the reference (KL exactly 0 on every row) measured nothing: its perturbation was absorbed
    (e.g. one f32 ulp under an FP16 input rounding). Refuse it (no verdict) instead of flooring the null-relative limit."""
    for i, k in enumerate(null_kls):
        if float(k) == 0.0:
            raise GateError(f"{name}: null arm {i} equals the reference (KL 0 on every row): the perturbation was absorbed, "
                            "not a null (re-run it with a step that survives the consumer's input rounding)")


def score_window(case, rows, controls, cls, limits):
    return window_stats(case, rows["kl_rc"], rows["agree"].astype(bool), rows["nll_r"], rows["nll_c"],
                        [float(x["kl_rc"].mean()) for x in controls], rows["top1_r_is_label"], rows["top1_c_is_label"],
                        null_top1s=[float(x["agree"].mean()) for x in controls], null_nlls=[x["nll_c"] for x in controls],
                        cls=cls, null_kl_rows=[x["kl_rc"] for x in controls],
                        null_top1_rows=[x["agree"] for x in controls], limits=limits)


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def ids_digest(ids):
    return hashlib.sha256(ids.astype("<u4").tobytes()).hexdigest()


def frozen_qualification(plan, cases, classes, limits, opener):
    path, expected = plan
    with open(path, "rb", opener=opener) as f:
        data = f.read(R4_MAX_INPUT_BYTES + 1)
    if len(data) > R4_MAX_INPUT_BYTES or not digest(expected) or hashlib.sha256(data).hexdigest() != expected:
        raise GateError("frozen qualification plan exceeds size limit or differs from its expected SHA-256")
    doc = json.loads(data)
    if not isinstance(doc, dict) or doc.get("schema") != "strix-gate-frozen-qualification/v1":
        raise GateError("invalid frozen qualification plan")
    windows, original = doc.get("windows"), doc.get("reference_nll")
    if not isinstance(windows, dict) or set(windows) != set(cases):
        raise GateError("frozen qualification window set differs from the scored cases")
    if classes is not None and not isinstance(classes, dict):
        raise GateError("--classes needs a JSON mapping of cases to content classes")
    for case, win in windows.items():
        if (not isinstance(win, dict) or not isinstance(win.get("class"), str) or not win["class"].strip()
                or not digest(win.get("ids_sha256"))):
            raise GateError(f"{case}: frozen qualification needs an IDs digest and content class")
        if classes is not None and classes.get(case) != win["class"]:
            raise GateError(f"{case}: --classes differs from the frozen qualification plan")
    if not isinstance(original, dict) or set(original) != {win["class"] for win in windows.values()}:
        raise GateError("frozen qualification reference NLL must cover every content class")
    bars = {}
    for cls, values in original.items():
        if not isinstance(values, list) or len(values) < R4_CLASS_MIN or any(
                type(nll) not in (int, float) or not 0 <= nll <= sys.float_info.max for nll in values):
            raise GateError(f"{cls}: frozen qualification needs {R4_CLASS_MIN} or more finite original NLLs")
        bars[cls] = _r4_class_stats(values, limits)["bar"]
    envelope = doc.get("null_envelope")
    if "null_envelope" in doc and (
            not isinstance(envelope, dict) or set(envelope) != {"max_kl", "min_top1", "max_abs_dnll"}
            or any(type(v) not in (int, float) or not 0 <= v <= sys.float_info.max for v in envelope.values())
            or envelope["min_top1"] > 1):
        raise GateError("frozen null envelope needs finite max_kl, min_top1 in [0, 1], and max_abs_dnll")
    return windows, bars, envelope


def check_null_envelope(case, arms, rows, envelope):
    """Check each control before the null-relative statistics combine arms or windows."""
    for arm, control in zip(arms, rows):
        kl = float(control["kl_rc"].mean())
        top1 = float(control["agree"].mean())
        dnll = float((control["nll_c"] - control["nll_r"]).mean())
        if not (kl <= envelope["max_kl"] and top1 >= envelope["min_top1"] and abs(dnll) <= envelope["max_abs_dnll"]):
            raise GateError(f"{case}.{arm}: exceeds the frozen null envelope (KL {kl:.6g}, top-1 {top1:.6g}, dNLL {dnll:+.6g})")


def document_uncertainty(windows, frozen):
    """Cluster score standard error for the row-weighted dNLL mean, assuming independent documents."""
    groups = {}
    for w in windows:
        rows = w["_rows"]["dnll"]
        groups.setdefault(frozen[w["name"]]["document"], []).append(rows)
    d = np.concatenate([w["_rows"]["dnll"] for w in windows])
    mean, row_se = mean_se(d)
    clusters = len(groups)
    cluster_se = None
    if clusters > 1:
        scores = [math.fsum(float(np.sum(rows - mean)) for rows in group) for group in groups.values()]
        cluster_se = math.sqrt(clusters / (clusters - 1) * math.fsum(s * s for s in scores)) / d.size
    return {"documents": clusters, "dnll_row_se": row_se if math.isfinite(row_se) else None,
            "dnll_cluster_se": cluster_se}


def witnessed_null_control(control):
    """An applied null control as a launcher records it: an engine's versioned order-only control
    {"order": NAME, "applications": N > 0}, or the MoE route-file one-ulp control exactly as its strix-route-file/v1
    receipt reports it {"layer": L >= 0, "seed": S >= 0, "nudged": N > 0} (the control null_control_applied() accepts)."""
    if not isinstance(control, dict):
        return False
    if "order" in control:
        return (isinstance(control["order"], str) and bool(control["order"].strip())
                and type(control.get("applications")) is int and control["applications"] > 0)
    return (set(control) == {"layer", "seed", "nudged"} and all(type(control[k]) is int for k in control)
            and control["layer"] >= 0 and control["seed"] >= 0 and control["nudged"] > 0)


def verify_null_witness(witness, case, arms, capture_hashes, head_ids):
    """Bind a launcher's control evidence to the consumed files and exact baseline identity."""
    records = witness.get(case)
    if not isinstance(records, dict) or set(records) != set(arms):
        raise GateError(f"{case}: null witness must cover the reference and every null arm")
    identity_fields = ("binary_sha256", "model_sha256", "numerical_config_sha256")
    head_hash = ids_digest(head_ids) if head_ids is not None else None
    baseline = None
    for role, (arm, capture_hash) in enumerate(zip(arms, capture_hashes)):
        rec = records[arm]
        if not isinstance(rec, dict) or not all(digest(rec.get(k)) for k in (*identity_fields, "logits_sha256")):
            raise GateError(f"{case}.{arm}: null witness needs SHA-256 identities and a logit digest")
        if rec["logits_sha256"] != capture_hash or rec.get("head_ids_sha256") != head_hash:
            raise GateError(f"{case}.{arm}: null witness differs from the consumed capture or head IDs")
        identity = tuple(rec[k] for k in identity_fields)
        control = rec.get("control")
        if role == 0:
            baseline = identity
            if "control" not in rec or control is not None:
                raise GateError(f"{case}.{arm}: null witness reference must run without a control")
        else:
            if identity != baseline:
                raise GateError(f"{case}.{arm}: null witness differs from the reference binary, model or configuration")
            if not witnessed_null_control(control):
                raise GateError(f"{case}.{arm}: null witness needs an applied order-only or route-nudge control")


def verify_promotion_pair(records, case, arm, info, baseline, labels_sha, expected_config=None):
    rec = records.get(arm)
    fields = ("binary_sha256", "model_sha256", "numerical_config_sha256", "logits_sha256")
    if not isinstance(rec, dict) or not all(digest(rec.get(k)) for k in fields):
        raise GateError(f"{case}.{arm}: promotion witness needs candidate and capture identities")
    if (info.get("ref_sha256") != baseline["logits_sha256"] or info.get("cand_sha256") != rec["logits_sha256"]
            or rec.get("ids_sha256") != labels_sha):
        raise GateError(f"{case}.{arm}: promotion witness differs from the paired captures or held-out IDs")
    if expected_config is not None and any(rec[k] != expected_config[k] for k in fields[:3]):
        raise GateError(f"{case}.{arm}: promotion witness differs from the replayed execution")
    return tuple(rec[k] for k in fields[:3])


def qual(a):
    """option_qual adapter: reduce every case's REF vs CAND / NULL logits, check replay receipts, count free flips."""
    # --null-free may repeat (several free-running nulls, e.g. three seeds): the window bars average the free nulls like
    # the replay --null list and the free flip rate is theirs pooled. a.null_free stays the first (every single-null
    # path, receipt and JSON key unchanged); the extra free nulls run on the plain route-file path only.
    free_all = a.null_free if isinstance(a.null_free, list) else ([a.null_free] if a.null_free else [])
    a.null_free_all, a.null_free = list(free_all), (free_all[0] if free_all else None)
    if len(free_all) > 1 and getattr(a, "trace_diag", None):
        raise GateError("several --null-free arms need route files (not --trace-diag)")
    frozen_path = getattr(a, "r4_frozen", None)
    r4_opts = ("r4_sha256", "r4_regime", "reference_identity", "r4_diagnostic",
               "r4_intake", "r4_intake_sha256", "r4_runs", "r4_runs_sha256")
    if frozen_path is None and any(getattr(a, opt, None) not in (None, False) for opt in r4_opts):
        raise GateError("frozen R4 options require --r4-frozen")
    out = pathlib.Path(a.out)
    r4_input = getattr(a, "r4_assess", None)
    protected = set()

    def record_open(path, flags):
        fd = os.open(path, flags)
        try:
            protected.add(_r4_identity(fd))
        except OSError:
            protected.add(None)
        return fd

    opener = record_open if r4_input is not None else None

    def reduce(ref, cand, **kw):
        if opener is None:
            return reduce_pair(ref, cand, a.format, **kw)
        return _r4_reduce_pair(reduce_pair, ref, cand, a.format, opener, **kw)

    promotion = getattr(a, "promotion", False)
    promotion_path = getattr(a, "held_out_witness", None)
    if promotion and not (getattr(a, "frozen_qualification", None) and promotion_path and a.json):
        raise GateError("--promotion requires --frozen-qualification, --held-out-witness and --json")
    if promotion_path and not promotion:
        raise GateError("--held-out-witness requires --promotion")
    if promotion and getattr(a, "allow_null_floor", False):
        raise GateError("promotion requires the absolute pooled bars")
    if promotion and getattr(a, "null_control_witness", None):
        raise GateError("the promotion witness includes the null control witness")
    if promotion and bool(a.cand_free) != bool(a.null_free):
        raise GateError("promotion requires both free-running arms for replay")
    tier = getattr(a, "tier", "fast") or "fast"
    if frozen_path is None and len(set([a.ref, a.cand, *a.null])) != 2 + len(a.null):
        raise GateError("v2 needs distinct reference, candidate and null arms")
    if tier not in TIERS:
        raise GateError(f"unknown tier {tier}; tiers {sorted(TIERS)}")
    limits = TIERS[tier]
    if tier != "fast":
        print(tier_line(tier, limits))
    reduce_pair = _option_qual_reduce()
    head = a.format == "head"
    prompt_bound = head or a.format == "spool-tail"
    manifest = read_manifest(a.manifest, opener) if a.manifest else None
    classes = None
    if getattr(a, "classes", None):
        with open(a.classes, encoding="utf-8", opener=opener) as f:
            classes = json.load(f)
    if prompt_bound and manifest is None:
        raise GateError(f"--format {a.format} needs --manifest (the prompt IDs are the held-out labels)")
    pattern = a.logits or ("{case}-{arm}.f32" if head else "logits/{case}.{arm}.bin")
    path_of = lambda case, arm: out / pattern.format(case=case, arm=arm)  # noqa: E731
    r4_frozen = _r4_run(a, manifest, out, pattern, limits) if frozen_path is not None else None
    diagnostic = r4_frozen is not None and getattr(a, "r4_diagnostic", False)
    intake, runs, seen = None, {}, set()
    plan, extensions = None, {}
    if r4_frozen is not None:
        cases = sorted(r4_frozen[1])
        rec, expected = r4_frozen
        plan = rec["plan"]
        extensions = {s["by"]: s for s in rec["substitutions"] if s["replaced"] == s["by"]}
        if not diagnostic:
            intake, runs = _r4_qualification(a, rec, expected)
            for arm in runs:
                _r4_inventory(_r4_discover(out, pattern, arm), expected)
    elif a.cases:
        cases = a.cases
    elif manifest is not None:
        cases = [c for c in manifest if path_of(c, a.ref).exists()]
    else:
        cases = sorted(p.name[:-len(f".{a.ref}.bin")] for p in (out / "logits").glob(f"*.{a.ref}.bin"))
    if not cases:
        raise GateError(f"{out} holds no {a.ref} logits")
    legacy_plan = getattr(a, "frozen_qualification", None)
    if r4_frozen is not None and legacy_plan is not None:
        raise GateError("select one frozen qualification input")
    frozen_windows, frozen_bars, null_envelope = (
        frozen_qualification(legacy_plan, cases, classes, limits, opener) if legacy_plan else ({}, None, None))
    doc_uncertainty = getattr(a, "document_uncertainty", False)
    if doc_uncertainty and (not legacy_plan or any(not isinstance(w.get("document"), str) or not w["document"].strip()
                                            for w in frozen_windows.values())):
        raise GateError("--document-uncertainty needs a frozen qualification plan with a document ID for every window")
    witness_path = getattr(a, "null_control_witness", None)
    promotion_sha = None
    execution_pairs = set()
    require_prompt_wmma = getattr(a, "require_prompt_moe_wmma", False)
    if require_prompt_wmma and (a.format != "spool-tail" or not a.manifest or not a.cand_free or not a.null_free):
        raise GateError("--require-prompt-moe-wmma needs spool-tail, a manifest and both free-running route arms")
    resident_step_digest = getattr(a, "resident_step_digest", None)
    if resident_step_digest is not None and not re.fullmatch(r"[a-f0-9]{16}", resident_step_digest):
        raise GateError("--resident-step-digest requires 16 lowercase hex digits")
    if promotion:
        if null_envelope is None:
            raise GateError("promotion requires a frozen null envelope")
        with open(promotion_path, "rb", opener=opener) as f:
            data = f.read(R4_MAX_INPUT_BYTES + 1)
        if len(data) > R4_MAX_INPUT_BYTES:
            raise GateError("promotion witness exceeds size limit")
        doc = json.loads(data)
        if (not isinstance(doc, dict) or doc.get("schema") != "strix-gate-held-out-witness/v1"
                or doc.get("plan_sha256") != legacy_plan[1] or not isinstance(doc.get("cases"), dict)
                or set(doc["cases"]) != set(cases) or len(cases) != len(set(cases))):
            raise GateError("promotion witness must name the frozen plan and cover every scored case once")
        promotion_sha = hashlib.sha256(data).hexdigest()
        witness_path = None
        witness = doc["cases"]
    elif null_envelope is not None and not witness_path:
        raise GateError("a frozen null envelope requires --null-control-witness")
    if not promotion:
        witness = None
    if witness_path:
        with open(witness_path, encoding="utf-8", opener=opener) as f:
            doc = json.load(f)
        if (not isinstance(doc, dict) or doc.get("schema") != "strix-gate-null-witness/v1"
                or not isinstance(doc.get("cases"), dict) or set(doc["cases"]) != set(cases)):
            raise GateError("null witness must be a strix-gate-null-witness/v1 record of every scored case")
        witness = doc["cases"]
    diag = read_trace_diag(a.trace_diag, opener)
    if diag and manifest is None:
        raise GateError("--trace-diag needs --manifest (flip slots = prompt rows x traced layers)")
    windows, flips, replay, traced = [], [], {}, 0
    tail_cand, tail_nulls = [], [[] for _ in a.null]
    tail_available = True
    promotion_lengths = set()
    nonfinite_candidate = []
    free_windows, nonfinite_free = [], []
    for case in cases:
        if manifest is not None and case not in manifest:
            raise GateError(f"{case}: not in the manifest")
        if r4_frozen is not None:
            slot, pinned = r4_frozen[1][case]
            kw = _r4_inputs(case, slot, manifest[case], head, plan)
        else:
            kw = {"ids": manifest[case], "rows": a.head_rows} if prompt_bound else {}
        if head:
            kw["include_unscored"] = True
        logit = lambda arm: path_of(case, arm)  # noqa: E731
        route = lambda arm: out / "routes" / f"{case}.{arm}.rte"  # noqa: E731
        def err(arm):
            with open(out / "log" / f"{case}.{arm}.stderr", "rb", opener=opener) as f:
                return f.read()

        if require_prompt_wmma:
            if not route(a.ref).is_file():
                raise GateError(f"{case}: prompt WMMA qualification needs recorded reference routes")
            wmma_arms = (a.cand, a.cand_free)
            shapes = {check_teacher_prompt_capture(err(arm), input_rows=len(manifest[case]), head_rows=a.head_rows,
                                                   tier=tier if arm in wmma_arms else "exact",
                                                   wmma=arm in wmma_arms, what=f"{case}.{arm}")
                      for arm in (a.ref, a.cand, a.cand_free, *a.null, *a.null_free_all)}
            if len(shapes) != 1:
                raise GateError(f"{case}: teacher prompt tile or tiled row coverage differs between arms")
        if resident_step_digest is not None:
            for arm in (a.cand, a.cand_free) if a.cand_free else (a.cand,):
                check_resident_step_digest(err(arm), resident_step_digest, f"{case}.{arm}")

        validated, artifacts = {}, {arm: windows[case] for arm, windows in runs.items()}
        if plan is not None and _r4_strict(plan):
            checked = (a.ref, *artifacts) if intake else (a.ref, a.cand, *a.null)
            if intake:
                _r4_distinct((logit(arm) for arm in checked), seen)
            for arm in checked:
                validated[arm] = _r4_dump(logit(arm), plan, slot, manifest[case])
                if arm in artifacts and validated[arm] != artifacts[arm]["logits_sha256"]:
                    raise GateError(f"{case}.{arm}: R4 run logit artifact hash differs")
        ra, ra_info = reduce(logit(a.ref), logit(a.cand), **kw)
        frozen = frozen_windows.get(case)
        labels_sha = ids_digest(manifest[case] if prompt_bound else ra["label"]) if frozen else None
        if frozen and labels_sha != frozen["ids_sha256"]:
            raise GateError(f"{case}: frozen qualification IDs differ from the scored window")
        null_pairs = [reduce(logit(a.ref), logit(n), **kw) for n in a.null]
        nulls = [rows for rows, _ in null_pairs]
        if witness is not None:
            ref_sha = ra_info.get("ref_sha256")
            if any(info.get("ref_sha256") != ref_sha for _, info in null_pairs):
                raise GateError(f"{case}: reference capture changed while reading controls")
            capture_hashes = [ref_sha, *(info.get("cand_sha256") for _, info in null_pairs)]
            controls = [a.ref, *a.null]
            null_witness = witness
            if promotion:
                records = witness[case]
                free_arms = [a.cand_free, a.null_free] if route(a.ref).exists() else []
                expected_arms = [*controls, a.cand, *free_arms]
                if (None in expected_arms or len(set(expected_arms)) != len(expected_arms)
                        or not isinstance(records, dict) or set(records) != set(expected_arms)):
                    raise GateError(f"{case}: promotion witness must cover all distinct executed arms")
                if any(not isinstance(rec, dict) or rec.get("ids_sha256") != labels_sha for rec in records.values()):
                    raise GateError(f"{case}: promotion witness differs from the held-out IDs")
                null_witness = {case: {arm: records[arm] for arm in controls}}
            verify_null_witness(null_witness, case, controls, capture_hashes, manifest[case] if prompt_bound else None)
            if promotion:
                baseline = records[a.ref]
                candidate = verify_promotion_pair(records, case, a.cand, ra_info, baseline, labels_sha)
                # Head dumps and selected-tail spools bind the full prompt through the frozen IDs
                # (prompt_bound). A step capture starts with the last prompt position and binds it
                # through the logit bytes.
                if prompt_bound:
                    promotion_lengths.add(len(manifest[case]))
                elif a.format == "steps":
                    promotion_lengths.add(ra_info["first_position"] + 1)
                if tier == "fast" and candidate[1] != baseline["model_sha256"]:
                    raise GateError(f"{case}: FAST promotion must use the same reference and candidate pack")
                execution_pairs.add((baseline["binary_sha256"], baseline["model_sha256"],
                                     baseline["numerical_config_sha256"], *candidate))
        if ra["nonfinite_r"].any() or ra_info.get("ref_unscored_nonfinite"):
            raise GateError(f"{case}: non-finite reference logits")
        if any(rows["nonfinite_c"].any() or info.get("cand_unscored_nonfinite") for rows, info in null_pairs):
            raise GateError(f"{case}: non-finite null logits")
        null_moved(case, [float(x["kl_rc"].mean()) for x in nulls])
        if null_envelope is not None:
            check_null_envelope(case, a.null, nulls, null_envelope)
        if ra["nonfinite_c"].any() or ra_info.get("cand_unscored_nonfinite"):
            nonfinite_candidate.append(case)
            continue
        if r4_frozen is not None:
            if validated:
                for arm, (scores, info) in zip((a.cand, *a.null), ((ra, ra_info), *null_pairs)):
                    if (info["ref_sha256"] != validated[a.ref] or info["cand_sha256"] != validated[arm] or
                            info["vocab"] != plan["vocab"]):
                        raise GateError(f"{case}.{arm}: R4 logits changed during validation or reduction")
                    if (info["rows"] != slot["rows"] or _r4_token_sha(scores["label"]) != slot["labels_sha256"] or
                            any(not np.isfinite(scores[k]).all() for k in ("kl_rc", "nll_r", "nll_c"))):
                        raise GateError(f"{case}.{arm}: R4 incomplete or non-finite scored evidence")
            if case in extensions:
                original = plan["originals"][case]
                _r4_inputs(case, original, manifest[case], head, plan)
                _r4_overlap(logit(a.ref), slot, original, rec["originals"][case], ra_info)
            if intake:
                # These digests are checked against immutable bytes by _r4_case_routes below.
                routes, stderr = pinned["routes_sha256"], pinned["stderr_sha256"]
            else:
                routes, stderr = _r4_routes(out, case, a.ref), None
                if pinned.get("stderr_sha256") is not None:
                    stderr = hashlib.sha256(err(a.ref)).hexdigest()
            reference = _r4_reference(case, slot, ra, ra_info, routes, plan, stderr)
            _r4_check_reference(case, reference, pinned)
            if any(info["ref_sha256"] != pinned["ref_sha256"] for _, info in null_pairs):
                raise GateError(f"{case}: R4 reference changed between candidate and null reduction")
            partition = r4_frozen[0]["plan"]["partition"]
            cls = slot["band"] if partition == "band" else slot["class"]
        else:
            cls = frozen["class"] if frozen else window_class(case, classes, manifest)
        w = score_window(case, ra, nulls, cls, limits)
        if tail_available and "gap_r" in ra and all("gap_r" in n for n in nulls):
            tail_cand.append({"agree": ra["agree"], "margin_ref": ra["gap_r"]})
            for i, n in enumerate(nulls):
                tail_nulls[i].append({"agree": n["agree"], "margin_ref": n["gap_r"]})
        else:
            tail_available = False
        if r4_frozen is not None:
            w["r4_reference"] = reference
        ref_route = route(a.ref)
        moe = ref_route.exists()
        f = None
        if intake:
            f, replay_case = _r4_case_routes(a, out, case, plan, slot, pinned, intake, artifacts, seen)
            moe = replay_case is not None
            if moe:
                replay[case] = w["replay"] = replay_case
        if moe:
            if not (a.cand_free and a.null_free):
                raise GateError(f"{case}: MoE routes present: --cand-free and --null-free arms are required")
            extra_free = a.null_free_all[1:]
            if extra_free and (intake or promotion or null_envelope is not None):
                raise GateError(f"{case}: several --null-free arms are supported on the plain route-file path only")
            arms = [a.ref, a.cand, *a.null, a.cand_free, *a.null_free_all]
            if len(set(arms)) != len(arms):
                raise GateError(f"{case}: replayed and free-running qualification arms must be distinct")
            if not intake:
                ref_r = route_receipt(err(a.ref), f"{case}.{a.ref}")
                tail = getattr(a, "replay_tail_rows", 0)
                replay[case] = {"cand": check_replay(ref_r, route_receipt(err(a.cand), f"{case}.{a.cand}"), ref_route,
                                                     f"{case}.{a.cand}", max_tail_rows=tail),
                                "null": [check_replay(ref_r, route_receipt(err(n), f"{case}.{n}"), ref_route, f"{case}.{n}",
                                                      null=True, max_tail_rows=tail)
                                         for n in a.null]}
                w["replay"] = replay[case]
                null_flips = [route_flips(ref_route, route(n), opener) for n in a.null_free_all]
                f = {"cand": route_flips(ref_route, route(a.cand_free), opener), "null": merge_flips(null_flips)}
                check_free_record(ref_r, ref_route, f["cand"], f"{case}.{a.ref}")
                for counts, arm in ((f["cand"], a.cand_free), *zip(null_flips, a.null_free_all)):
                    what = f"{case}.{arm}"
                    check_free_record(route_receipt(err(arm), what), route(arm), counts, what, null=arm != a.cand_free)
            fc, fc_info = reduce(logit(a.ref), logit(a.cand_free), **kw)
            fn, fn_info = reduce(logit(a.ref), logit(a.null_free), **kw)
            fn_extra = []
            for n in extra_free:
                x, x_info = reduce(logit(a.ref), logit(n), **kw)
                if (x["nonfinite_r"].any() or x_info.get("ref_unscored_nonfinite") or x["nonfinite_c"].any()
                        or x_info.get("cand_unscored_nonfinite")):
                    raise GateError(f"{case}.{n}: non-finite free-running null logits")
                fn_extra.append(x)
            if intake:
                for arm, info in ((a.cand_free, fc_info), (a.null_free, fn_info)):
                    if info.get("ref_sha256") != validated[a.ref] or info.get("cand_sha256") != validated[arm]:
                        raise GateError(f"{case}.{arm}: R4 logits changed during free-running reduction")
            if promotion:
                verify_promotion_pair(records, case, a.cand_free, fc_info, baseline, labels_sha, records[a.cand])
                verify_promotion_pair(records, case, a.null_free, fn_info, baseline, labels_sha, baseline)
            if (fc["nonfinite_r"].any() or fc_info.get("ref_unscored_nonfinite")
                    or fn["nonfinite_r"].any() or fn_info.get("ref_unscored_nonfinite")):
                raise GateError(f"{case}: non-finite reference logits")
            if fn["nonfinite_c"].any() or fn_info.get("cand_unscored_nonfinite") or not f["null"]["finite_weights"]:
                raise GateError(f"{case}: non-finite free-running null logits or router weights")
            null_moved(f"{case} free-running", [float(x["kl_rc"].mean()) for x in (fn, *fn_extra)])
            if null_envelope is not None:
                check_null_envelope(case, [a.null_free], [fn], null_envelope)
            if fc["nonfinite_c"].any() or fc_info.get("cand_unscored_nonfinite") or not f["cand"]["finite_weights"]:
                nonfinite_free.append(case)
            else:
                free = score_window(case, fc, [fn, *fn_extra], w["class"], limits)
                if r4_frozen is not None:
                    free["r4_reference"] = reference
                free_windows.append(free)
                w["free_run"] = {k: v for k, v in free.items() if k != "_rows"}
                print("  free-running " + window_line(free, limits=limits))
            flips.append(f)
            w["flips"] = {k: {x: v[x] for x in ("slots", "ids", "rate", "max_abs_weight_delta", "rms_weight_delta")}
                          for k, v in f.items()}
        elif diag:
            # no route tap: every arm ran free, so the flips come from the engine trace of the candidate and the null
            if len(a.null) > 1 and not a.null_free:
                raise GateError(f"{case}: --trace-diag with multiple null arms requires an explicit --null-free")
            fc, fn = diag.get((case, a.cand_free or a.cand)), diag.get((case, a.null_free or a.null[0]))
            if (fc is None) != (fn is None):
                raise GateError(f"{case}: trace of only one of the free-running candidate / null arms (R1 needs both)")
            if fc is not None:
                if fc[1] != fn[1]:
                    raise GateError(f"{case}: candidate trace layers {fc[1]} differ from null layers {fn[1]}")
                slots = int(manifest[case].size) * len(fc[1])
                f = {k: {"slots": slots, "ids": v[0], "rate": v[0] / slots} for k, v in (("cand", fc), ("null", fn))}
                flips.append(f)
                w["flips"] = f
                traced += 1
        windows.append(w)
        print(window_line(w, f, limits))
        for c in ([replay[case]["cand"]] + replay[case]["null"]) if moe else []:
            lf = c["local_flips"] or {}
            evidence = c["null"]
            suffix = ""
            if evidence and "order" in evidence:
                suffix = f"; null order {evidence['order']} applications {evidence['applications']}"
            elif evidence:
                suffix = f"; null layer {evidence['layer']} seed {evidence['seed']} nudged {evidence['nudged']}"
            print(f"  replay {case}: {c['records']} router calls, {c['rows']} rows replayed; local flips "
                  f"{lf.get('ids', 0)}/{lf.get('slots', 0)}{suffix}")
    r1 = "replay" if replay else (f"free-running, trace flips on {traced} of {len(windows)} windows" if traced else "none")
    if traced and not replay:
        print(f"R1: no route tap: every arm ran free, so KL / top-1 / dNLL include route flips; flips from the engine trace "
              f"on {traced} of {len(windows)} windows (slots = prompt rows x traced layers)")
    if nonfinite_candidate:
        p = {"state": "FAIL", "pass": False, "checks": {"candidate_finite": False},
             "nonfinite_candidate": nonfinite_candidate}
        print(f"POOLED v2 -> FAIL non-finite candidate logits: {', '.join(nonfinite_candidate)}")
    else:
        if replay and len(replay) != len(windows):
            raise GateError("route replay evidence is required for every window of a replayed qualification")
        p = verdict(windows, flips if flips else None, limits=limits,
                    allow_null_floor=getattr(a, 'allow_null_floor', False), frozen_bars=frozen_bars, r4_frozen=r4_frozen)
        if legacy_plan:
            p["frozen_qualification"] = {"sha256": legacy_plan[1], "reference_nll_bars": frozen_bars}
            if null_envelope is not None:
                p["frozen_qualification"]["null_envelope"] = null_envelope
        if intake:
            p["r4_frozen"].update(qualification_id=intake["qualification_id"], candidate=intake["candidate"],
                                  intake_sha256=a.r4_intake_sha256, runs_sha256=a.r4_runs_sha256)
            print(f"R4 qualification {intake['qualification_id']}: intake sha256 {a.r4_intake_sha256}; "
                  f"scored runs sha256 {a.r4_runs_sha256}")
        for line in _r4_lines(p["r4_frozen"]) if r4_frozen is not None else []:
            print(line)
        if not diagnostic:
            print(pooled_line(p, limits))
        if replay:
            if nonfinite_free:
                free_pooled = {"state": "FAIL", "pass": False, "nonfinite_candidate": nonfinite_free}
                print(f"FREE-RUNNING -> FAIL non-finite candidate logits or router weights: {', '.join(nonfinite_free)}")
            else:
                free_pooled = verdict(free_windows, limits=limits,
                                      allow_null_floor=getattr(a, "allow_null_floor", False),
                                      frozen_bars=frozen_bars, r4_frozen=r4_frozen)
                print("FREE-RUNNING " + pooled_line(free_pooled, limits))
            p["free_run"] = free_pooled
            p["replay_state"] = p["state"]
            p["checks"]["free_run"] = free_pooled["pass"]
            for state in ("FAIL", "HOLD", "UNRESOLVED", "PASS"):
                if state in (p["replay_state"], free_pooled["state"]):
                    p["state"], p["pass"] = state, state == "PASS"
                    break
            print(f"REPLAY + FREE-RUNNING -> {p['state']}")
        if doc_uncertainty:
            uncertainty = document_uncertainty(windows, frozen_windows)
            p["document_uncertainty"] = uncertainty
            print(f"DNLL DIAGNOSTIC (document clusters) {json.dumps(uncertainty, sort_keys=True)}")
        if tail_available and tail_cand:
            all_kl = np.concatenate([w["_rows"]["kl"] for w in windows])
            p["kl_q99"] = float(np.quantile(all_kl, 0.99))
            p["kl_max"] = float(all_kl.max())
            tv = tail_rule.tail_verdict(tail_cand, tail_nulls)
            p["tail"] = tv
            blocking = bool(getattr(a, "tail_blocking", False))
            label = "TAIL (blocking)" if blocking else "TAIL (reported, not in the exit code)"
            print(f"{label} {tail_rule.describe(tv, cases)}; KL q99 {p['kl_q99']:.5f}, max {p['kl_max']:.5f}")
            if blocking:
                p["checks"]["tail"] = tv["pass"]
                if not tv["pass"]:
                    p["state"], p["pass"] = "FAIL", False
    if promotion and len(execution_pairs) != 1:
        raise GateError("promotion needs one reference and candidate execution identity across cases")
    if promotion and p["pass"] and ((a.cand_free and not replay) or (diag and traced != len(windows))):
        raise GateError("promotion requires all declared replay or trace evidence")
    if diagnostic:
        print("R4 DIAGNOSTIC ONLY (no qualification verdict)")
        print("\n".join(f"DIAGNOSTIC {line}" for line in pooled_line(p, limits).splitlines()))
        p.update(diagnostic_state=p["state"], state="NO VERDICT", **{"pass": False})
    if require_prompt_wmma:
        p["teacher_prompt_moe_wmma_verified"] = True
    if resident_step_digest is not None:
        p["resident_decode_step"] = {"plan": "resident-cuda-batched-step@2", "digest": resident_step_digest}
        print(f"Resident decode step resident-cuda-batched-step@2 digest={resident_step_digest}")
    exit_code = 2 if diagnostic else EXIT[p["state"]]
    if a.json:
        doc = {"schema": "strix-fast-gate-v2/v1", "limits": limits, "ref": a.ref, "cand": a.cand, "null": a.null,
               "format": a.format, "r1": r1,
               "windows": [{k: v for k, v in w.items() if k != "_rows"} for w in windows], "pooled": p}
        if tier != "fast":
            doc["tier"] = tier
        if promotion:
            ref_binary, ref_pack, ref_config, cand_binary, cand_pack, cand_config = next(iter(execution_pairs))
            doc["promotion"] = {"schema": "strix-gate-promotion/v1", "plan_sha256": legacy_plan[1],
                                "witness_sha256": promotion_sha, "reference_binary_sha256": ref_binary,
                                "reference_pack_sha256": ref_pack, "candidate_binary_sha256": cand_binary,
                                "candidate_pack_sha256": cand_pack, "reference_config_sha256": ref_config,
                                "candidate_config_sha256": cand_config,
                                "prompt_lengths": sorted(promotion_lengths)}
        if replay:
            doc.update(cand_free=a.cand_free, null_free=a.null_free)
            if len(a.null_free_all) > 1:
                doc["null_free_all"] = a.null_free_all
        with open(a.json, "w", encoding="utf-8", opener=opener) as f:
            f.write(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    stdout = sys.stdout
    # Ordinary stdout must finish before optional output, including in the plain CLI.
    # Flush real Python stdio here so a daemon never owns its buffer lock at shutdown.
    stdout_flushed = type(stdout) is io.TextIOWrapper
    if stdout_flushed:
        try:
            stdout.flush()
        except (OSError, ValueError):
            return exit_code
    if r4_input is not None and not nonfinite_candidate:
        try:
            _run_r4_diagnostic(r4_input, windows, p, classes, manifest, limits, protected,
                               stdout, sys.stderr, stdout_flushed)
        except BaseException:
            pass  # The ordinary verdict and receipt are already final.
    return exit_code


def window_class(case, classes, manifest):
    """The declared content class (--classes), else the prompt-length band with a manifest, else one class."""
    if classes:
        if case not in classes:
            raise GateError(f"{case}: --classes declares no class for this window (classes are declared before scoring)")
        return str(classes[case])
    if manifest is not None and case in manifest:
        n = int(manifest[case].size)
        for band in (4096, 16384, 65536):
            if n <= band:
                return f"prompt<={band // 1024}K"
        return "prompt>64K"
    return "all"


R4_MAX_INPUT_BYTES = 1024 * 1024
R4_MAX_OUTPUT_BYTES = 4096


def _r4_class_stats(nlls, limits):
    n = len(nlls)
    med = float(statistics.median(nlls)) if n >= R4_CLASS_MIN else None
    bar = max(limits["ref_nll_factor"] * med, med + limits["ref_nll_margin"]) if med is not None else None
    if bar is not None and not math.isfinite(bar):
        raise GateError("derived bar must be finite")
    return {"n": n, "median": med, "bar": bar}


def _r4_label(text):
    # Keep labels on one line and reserve the uppercase verdict token for "would be PASS".
    return json.dumps(text).replace("PASS", r"\u0050ASS")


def _open_r4_original(path):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0) | getattr(os, "O_BINARY", 0)
    return os.fdopen(os.open(path, flags), "rb")


def _read_r4_original(source):
    with (contextlib.nullcontext(source) if isinstance(source, io.IOBase) else _open_r4_original(source)) as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise GateError("original NLL JSON must be a regular file")
        data = f.read(R4_MAX_INPUT_BYTES + 1)
    if len(data) > R4_MAX_INPUT_BYTES:
        raise GateError(f"original NLL JSON exceeds size limit ({R4_MAX_INPUT_BYTES} bytes)")
    source = data.decode("utf-8")
    # Bound nesting before handing the text to the recursive JSON decoder. The schema needs two levels.
    depth = 0
    quoted = escaped = False
    for char in source:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > 2:
                raise GateError("original NLL JSON exceeds nesting limit (2 levels)")
        elif char in "]}":
            depth = max(0, depth - 1)
    return json.loads(source)


def r4_assessment(path, windows, pooled, manifest, limits):
    original = _read_r4_original(path)
    if not isinstance(original, dict) or not original:
        raise GateError("expected a JSON object mapping content classes to original reference NLLs")
    for nlls in original.values():
        if not isinstance(nlls, list) or any(
                type(nll) not in (int, float) or not math.isfinite(nll) or nll < 0 for nll in nlls):
            raise GateError("original reference NLLs must be arrays of finite, nonnegative numbers")

    lines, flagged = [], []
    content = {c["name"]: c for c in class_verdicts(windows, limits)}
    band_windows = [dict(w, **{"class": window_class(w["name"], None, manifest)}) for w in windows]
    bands = {c["name"]: c for c in class_verdicts(band_windows, limits)}
    unresolved = False
    for cls in sorted(original.keys() | content.keys()):
        stats = _r4_class_stats(original.get(cls, []), limits)
        n, med, bar = stats["n"], stats["median"], stats["bar"]
        detail = f"median {med:.3f}, bar {bar:.3f}" if bar is not None else f"bar unavailable (need {R4_CLASS_MIN} originals)"
        outliers = [w["name"] for w in windows if w["class"] == cls and bar is not None and w["ref_nll"] > bar]
        flagged.extend(outliers)
        rows = content.get(cls, {}).get("rows", 0)
        provisional = bar is None or rows < limits["min_rows"] or content[cls]["state"] == "unresolved"
        unresolved |= provisional
        lines.append(f"content class {_r4_label(cls)}: {n} original windows, {detail}; {rows} scored rows"
                     + (" (provisional; UNRESOLVED)" if bar is None else " (provisional)" if provisional else "")
                     + (f"; off-distribution {_r4_label(', '.join(outliers))}" if outliers else ""))
    for band in sorted({window_class(case, None, manifest) for case in manifest}):
        rows = bands.get(band, {}).get("rows", 0)
        provisional = rows < limits["min_rows"] or bands[band]["state"] == "unresolved"
        unresolved |= provisional
        lines.append(f"prompt band {_r4_label(band)}: {rows} scored rows" + (" (provisional)" if provisional else ""))

    failed = any(not ok for k, ok in pooled["checks"].items() if k != "classes") or any(
        c["state"] == "fail" for c in (*content.values(), *bands.values()))
    suspect_class = any(c["final"] and c["reference_suspect"] for c in (*content.values(), *bands.values()))
    state = ("FAIL" if failed else "HOLD" if flagged or pooled["reference_suspect"] or suspect_class
             else "UNRESOLVED" if unresolved else "PASS")
    return [*lines, f"frozen-bar assessment would be {state}"]


def _r4_identity(fd):
    info = os.fstat(fd)
    return (info.st_dev, info.st_ino) if info.st_ino else None


def _r4_reduce_pair(reduce_pair, ref, cand, fmt, opener, **kw):
    # The shared readers accept descriptors and close them after reading.
    # Reclaim descriptors that an early validation error left unopened.
    pending = {}
    try:
        for path in (ref, cand):
            fd = opener(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            pending[fd] = _r4_identity(fd)
        return reduce_pair(*pending, fmt, **kw)
    except BaseException as exc:
        # Release any suspended reader generators before reclaiming unused descriptors.
        traceback.clear_frames(exc.__traceback__)
        for fd, identity in pending.items():
            with contextlib.suppress(OSError):
                if _r4_identity(fd) == identity:
                    os.close(fd)
        raise


def _r4_alias(fd, protected):
    info = os.fstat(fd)
    if (stat.S_ISREG(info.st_mode) and not info.st_ino
            or (stat.S_ISREG(info.st_mode) or stat.S_ISFIFO(info.st_mode)) and None in protected):
        return True  # An unidentified regular file cannot safely receive the report.
    return bool(info.st_ino and (info.st_dev, info.st_ino) in protected)


def _r4_refusal(protected):
    # A redirected stderr cannot carry its own refusal. Use a separate terminal if present.
    tty = "CONOUT$" if os.name == "nt" else "/dev/tty"
    fd = os.open(tty, os.O_WRONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if os.isatty(fd) and not _r4_alias(fd, protected):
            return _start_r4_writer(fd, "diagnostic unavailable: stderr aliases a gate input or output\n")
    finally:
        os.close(fd)


def _start_r4_writer(fd, text):
    # The helper waits for authorization before writing, even if launching it stalls.
    script = ("import os, sys\n"
              "if os.read(0, 1):\n"
              "    try: os.write(2, sys.argv[1].encode('ascii'))\n"
              "    except OSError: pass\n")
    return subprocess.Popen([sys.executable, "-I", "-S", "-c", script, text],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=fd, bufsize=0)


def _write_r4_diagnostic(fd, stderr, text, protected):
    if fd is None:
        stderr.write(text)  # In-memory capture in embedded calls.
        return
    # Hold a duplicate only for the handoff, and check the handle the helper will inherit.
    fd = os.dup(fd)
    try:
        if _r4_alias(fd, protected):
            return _r4_refusal(protected)
        return _start_r4_writer(fd, text)
    finally:
        os.close(fd)


def _run_r4_diagnostic(*args):
    result = Future()
    deadline = time.monotonic() + 0.5
    threading.Thread(target=_r4_diagnostic, daemon=True, args=(*args, result)).start()
    try:
        writer = result.result(timeout=max(0, deadline - time.monotonic()))
    except BaseException:
        if result.cancel():
            return
        writer = result.result()  # The worker has claimed the handoff and is publishing it.
    if writer is not None:
        with writer:
            try:
                if time.monotonic() < deadline:
                    writer.stdin.write(b"1")  # One byte fits in the empty control pipe.
                    writer.wait(timeout=max(0, deadline - time.monotonic()))
            finally:
                if writer.poll() is None:
                    writer.kill()


def _r4_diagnostic(path, windows, pooled, classes, manifest, limits, protected, stdout, stderr,
                   stdout_flushed, result):
    fd, writer = None, None
    try:
        if stdout is stderr:
            return
        if not stdout_flushed:
            stdout.flush()  # An embedded stream may block; keep it inside the deadline.
        if result.cancelled():
            return
        if not isinstance(stderr, io.StringIO):
            fd = stderr.fileno()
            mode = os.fstat(fd).st_mode
            if stat.S_ISREG(mode) or stat.S_ISFIFO(mode):
                with contextlib.suppress(AttributeError, OSError, ValueError):
                    identity = _r4_identity(stdout.fileno())
                    if identity is not None:
                        protected.add(identity)
            if _r4_alias(fd, protected):
                writer = _r4_refusal(protected)
                return
        try:
            with _open_r4_original(path) as source:
                try:
                    protected.add(_r4_identity(source.fileno()))
                except OSError:
                    protected.add(None)
                if fd is not None and _r4_alias(fd, protected):
                    if not result.cancelled():
                        writer = _r4_refusal(protected)
                    return
                if not classes or manifest is None:
                    raise GateError("requires --classes and --manifest for content and prompt-band checks")
                lines = r4_assessment(source, windows, pooled, manifest, limits)
            text = "".join(f"R4 DIAGNOSTIC ONLY: {line}\n" for line in lines)
            if len(text) > R4_MAX_OUTPUT_BYTES:  # Assessment lines are ASCII.
                raise GateError(f"diagnostic output exceeds size limit ({R4_MAX_OUTPUT_BYTES} bytes)")
            if not result.cancelled():
                writer = _write_r4_diagnostic(fd, stderr, text, protected)
        except BaseException as e:
            if not result.cancelled():
                if fd is not None and isinstance(e, OSError) and not isinstance(e, FileNotFoundError):
                    protected.add(None)
                if fd is not None and _r4_alias(fd, protected):
                    writer = _r4_refusal(protected)
                else:
                    text = f"diagnostic unavailable: {type(e).__name__} {_r4_label(str(e)[:256])}\n"
                    writer = _write_r4_diagnostic(fd, stderr, text, protected)
    except BaseException:
        pass
    finally:
        if result.set_running_or_notify_cancel():
            result.set_result(writer)
        elif writer is not None:
            with writer:
                writer.kill()


def _r4_run_identity(a, plan):
    identity_path = getattr(a, "reference_identity", None)
    if identity_path is None:
        raise GateError("R4 requires a reference run receipt (--reference-identity)")
    if _r4_reference_identity(_r4_json(identity_path)) != plan["reference"]:
        raise GateError("R4 reference identity differs from the pinned plan")


def _r4_capture(a, plan, slots, previous=None, retrospective=False):
    """Measure only reference arms. The reducer hashes the actual input bytes it reads."""
    _r4_run_identity(a, plan)
    manifest = read_manifest(a.manifest)
    out, fmt = pathlib.Path(a.out), plan["format"]
    head = fmt == "head"
    pattern = a.logits or ("{case}-{arm}.f32" if head else "logits/{case}.{arm}.bin")
    reduce_pair = _option_qual_reduce()
    strict = _r4_strict(plan)
    repeat = a.ref_repeat is not None
    runs, capture, evidence, overlaps, seen = None, None, {}, {}, set()
    if strict and (not retrospective or a.r4_runs is not None or a.r4_runs_sha256 is not None):
        if not repeat:
            raise GateError("R4 requires an independent reference repeat (--ref-repeat)")
        runs, capture = _r4_capture_runs(a, plan, slots, _r4_digest(previous) if previous is not None else None)
    elif a.r4_runs is not None or a.r4_runs_sha256 is not None:
        raise GateError("R4 reference run receipts require a v2 plan")
    for case, slot in slots.items():
        ids = manifest.get(case)
        kw = _r4_inputs(case, slot, ids, head, plan)
        original = plan["originals"].get(case)
        extended = original is not None and slot["rows"] != original["rows"]
        if extended:
            _r4_inputs(case, original, ids, head, plan)
        ref = out / pattern.format(case=case, arm=a.ref)
        second = out / pattern.format(case=case, arm=a.ref_repeat) if repeat else ref
        if repeat and ref.samefile(second):
            raise GateError(f"{case}: R4 selection evidence requires a separate reference repeat")
        paths = {a.ref: ref}
        if repeat:
            paths[a.ref_repeat] = second
        validated = {}
        if strict:
            _r4_distinct(paths.values(), seen)
            for arm, path in paths.items():
                validated[arm] = _r4_dump(path, plan, slot, ids)
        arrays, info = reduce_pair(ref, second, fmt, **kw)
        if strict and (info["ref_sha256"] != validated[a.ref] or
                       info["cand_sha256"] != validated[a.ref_repeat if repeat else a.ref]):
            raise GateError(f"{case}: R4 reference bytes changed during validation or reduction")
        routes = _r4_routes(out, case, a.ref)
        if info["ref_sha256"] != info["cand_sha256"] or (repeat and routes != _r4_routes(out, case, a.ref_repeat)):
            raise GateError(f"{case}: reference repeat is not bitwise identical")
        if extended:
            overlaps[case] = _r4_overlap(ref, slot, original, previous["originals"][case], info)
        stderr = None
        if runs:
            policy = plan["routes"]
            for arm, path in paths.items():
                window = runs[arm]["windows"][case]
                if window["logits_sha256"] != validated[arm] or window["routes_sha256"] != routes:
                    raise GateError(f"{case}.{arm}: R4 reference run artifact hash differs")
                if policy["mode"] == "replay":
                    route = out / "routes" / f"{case}.{arm}.rte"
                    err = out / "log" / f"{case}.{arm}.stderr"
                    _r4_distinct((route, err), seen)
                    calls = _r4_route_file(route, routes, policy, slot)
                    log = _r4_route_log(err, window["stderr_sha256"])
                    _r4_free_route(log, calls, route)
                    if "null" in log:
                        raise GateError(f"{case}.{arm}: R4 reference unexpectedly applied a null control")
            stderr = runs[a.ref]["windows"][case]["stderr_sha256"]
        elif strict and plan["routes"]["mode"] == "replay":
            stderr = _r4_artifact(out / "log" / f"{case}.{a.ref}.stderr")
        evidence[case] = _r4_reference(case, slot, arrays, info, routes, plan, stderr)
    return evidence, capture, overlaps


def _r4_write(path, rec):
    """Publish one complete, immutable version. A concurrent publisher of this path must fail."""
    path = pathlib.Path(path)
    if path.exists():
        raise GateError(f"{path} exists: a frozen R4 version is written once")
    pin = _r4_digest(rec)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as tmp:
        temporary = pathlib.Path(tmp.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(dict(rec, record_sha256=pin), f, indent=1, sort_keys=True, allow_nan=False)
            f.write("\n")
        os.link(temporary, path)
    finally:
        temporary.unlink()
    print(f"R4 record sha256 {pin}")


def r4_freeze_cmd(a):
    plan = _r4_plan(_r4_json(a.r4_plan))
    if _r4_digest(plan) != a.r4_plan_sha256:
        raise GateError("R4 plan differs from the independently pinned plan digest")
    if pathlib.Path(a.record).exists():
        raise GateError(f"{a.record} exists: a frozen R4 version is written once")
    strict = _r4_strict(plan)
    if not strict and not a.retrospective:
        raise GateError("R4 legacy plans require --retrospective")
    originals, capture, _ = _r4_capture(a, plan, plan["originals"], retrospective=a.retrospective)
    rec = {"schema": R4_SCHEMA if strict else R4_LEGACY_RECORD,
           "plan_sha256": a.r4_plan_sha256, "plan": plan, "retrospective": a.retrospective,
           "originals": originals, "stats": _r4_stats(plan, originals, LIMITS), "substitutions": []}
    if strict:
        rec["reference_runs"] = capture
    _r4_expected(rec)
    _r4_write(a.record, rec)
    return 0


def r4_substitute_cmd(a):
    rec, _ = load_r4_frozen(a.record, a.r4_sha256)
    slot, trigger = _r4_alternative(rec, a.replaced, a.by)
    repeat = a.ref_repeat is not None
    extension = trigger["kind"] == "preregistered-extension"
    if not repeat and not (rec["retrospective"] and extension):
        raise GateError("R4 substitution requires an independent reference repeat (--ref-repeat)")
    plan = rec["plan"]
    strict = _r4_strict(plan)
    if strict and extension and a.reason != plan["extensions"][a.replaced]["reason"]:
        raise GateError("R4 substitution: extension reason differs from the preregistered reason")
    captured, capture, overlaps = _r4_capture(a, plan, {a.by: slot}, rec, retrospective=rec["retrospective"])
    reference = captured[a.by]
    if strict and extension:
        trigger["overlap_sha256"] = overlaps[a.by]
    entry = {"previous_sha256": a.r4_sha256, "replaced": a.replaced, "by": a.by, "reason": a.reason,
             "approval": a.approval, "slot": slot, "reference": reference,
             "selection": {**trigger, "ref_repeat_sha256": reference["ref_sha256"] if repeat else None,
                           "routes_repeat_sha256": reference["routes_sha256"] if repeat else None}}
    if strict:
        entry["reference_runs"] = capture
    rec["substitutions"].append(entry)
    _r4_expected(rec)
    _r4_write(a.new_record, rec)
    return 0


def _r4_capture_args(parser):
    parser.add_argument("--out", required=True, help="directory of the reference run")
    parser.add_argument("--manifest", required=True, help="NAME TOKENS IDS_PATH [ARMS] rows")
    parser.add_argument("--reference-identity", required=True, help="reference run identity JSON receipt")
    parser.add_argument("--ref", required=True, help="reference arm name")
    parser.add_argument("--ref-repeat", help="independently repeated reference arm name (required for qualification)")
    parser.add_argument("--logits", help="logit path under OUT, {case} {arm}")
    _r4_runs_args(parser)


def _r4_runs_args(parser):
    parser.add_argument("--r4-runs", help="independently attested run receipt bundle JSON")
    parser.add_argument("--r4-runs-sha256", help="canonical receipt bundle digest from independent intake")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("qual", help="gate option_qual runner output")
    q.add_argument("out")
    q.add_argument("--ref", required=True)
    q.add_argument("--cand", required=True)
    q.add_argument("--null", action="append", required=True)
    q.add_argument("--null-control-witness", metavar="JSON", help="bind captured nulls to the exact baseline and an applied order control")
    q.add_argument("--cand-free")
    q.add_argument("--null-free", action="append", help="free-running null arm (repeat: several seeds, averaged)")
    q.add_argument("--replay-tail-rows", type=int, default=0,
                   help="most rows per replay arm that a trimmed final layer may leave unreplayed (arm rows on their own "
                        "routes + dropped reference rows; plain route-file path); default 0 refuses any")
    q.add_argument("--cases", nargs="*")
    q.add_argument("--format", default="steps", choices=["steps", "spool", "spool-tail", "head"])
    q.add_argument("--manifest", help="NAME TOKENS IDS_PATH [ARMS] rows (needed by head, spool-tail and --trace-diag)")
    q.add_argument("--head-rows", type=int, default=64, help="head rows, including the last unscored row (head or spool-tail)")
    q.add_argument("--logits", help="logit path under OUT, {case} {arm} (default logits/{case}.{arm}.bin; head {case}-{arm}.f32)")
    q.add_argument("--trace-diag", action="append", help="engine log with per-layer trace diag lines (no route tap)")
    q.add_argument("--classes", help="JSON {case: content class} declared before scoring (default: prompt-length band "
                   "with --manifest, else one class)")
    q.add_argument("--frozen-qualification", nargs=2, metavar=("PLAN", "SHA256"),
                   help="require the preregistered window IDs, content labels and reference NLL bars")
    q.add_argument("--promotion", action="store_true", help="write a promotion receipt with verified paired evidence")
    q.add_argument("--held-out-witness", metavar="JSON", help="bind the frozen IDs, captures and execution identities of every promotion arm")
    q.add_argument("--document-uncertainty", action="store_true", help="also report dNLL SE for the frozen plan's document clusters")
    q.add_argument("--r4-assess", metavar="ORIGINAL_NLLS", help="diagnostic only on stderr: JSON {content class: "
                   "[original reference NLLs]} (requires --classes and --manifest)")
    q.add_argument("--resident-step-digest", help="pin the @2 composite digest in every candidate gate receipt")
    q.add_argument("--require-prompt-moe-wmma", action="store_true",
                   help="require tiled teacher receipts and observed prompt MoE WMMA execution in the candidate arms")
    q.add_argument("--json")
    q.add_argument("--tier", default="fast", choices=sorted(TIERS), help="acceptance limits: fast (default, "
                   "the FAST gate v2 bars) or turbo (TURBO limits with hard per-window limits)")
    q.add_argument("--allow-null-floor", action="store_true", help="explicitly opt in to relaxed pooled acceptance bars; default keeps absolute FAST limits")
    q.add_argument("--tail-blocking", action="store_true", help="enforce tail_rule.py confident-flip event check as blocking (default: advisory report only)")
    q.add_argument("--r4-frozen", help="frozen R4 record of the qualification set (r4-freeze): the off-distribution bar "
                   "of the ORIGINAL windows; without it the bar comes from these windows")
    q.add_argument("--r4-sha256", help="independently pinned R4 record digest from qualification intake")
    q.add_argument("--r4-regime", help="optionally assert the regime of the reference run")
    q.add_argument("--reference-identity", help="reference run identity JSON receipt for frozen R4")
    q.add_argument("--r4-diagnostic", action="store_true", help="score frozen R4 for diagnosis only (exit 2)")
    q.add_argument("--r4-intake", help="independent pre-score approval of the final record and candidate")
    q.add_argument("--r4-intake-sha256", help="canonical approval digest from independent intake")
    _r4_runs_args(q)
    pd = sub.add_parser("r4-plan-digest", help="validate and print the canonical digest of a preregistration plan")
    pd.add_argument("plan")
    fz = sub.add_parser("r4-freeze", help="write frozen R4 from the pinned original set's reference artifacts")
    fz.add_argument("record")
    fz.add_argument("--r4-plan", required=True, help="preregistered window set plan JSON")
    fz.add_argument("--r4-plan-sha256", required=True, help="independently pinned canonical plan digest")
    fz.add_argument("--retrospective", action="store_true", help="mark an archived reconstruction diagnostic-only")
    _r4_capture_args(fz)
    sb = sub.add_parser("r4-substitute", help="publish a new frozen record version with one approved change")
    sb.add_argument("record")
    sb.add_argument("new_record")
    sb.add_argument("--r4-sha256", required=True, help="independently pinned previous record digest")
    sb.add_argument("--replaced", required=True)
    sb.add_argument("--by", required=True)
    sb.add_argument("--reason", required=True)
    sb.add_argument("--approval", required=True, help="independent review receipt or decision ID")
    _r4_capture_args(sb)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "r4-plan-digest":
            print(_r4_digest(_r4_plan(_r4_json(a.plan))))
            return 0
        if a.cmd == "r4-freeze":
            return r4_freeze_cmd(a)
        if a.cmd == "r4-substitute":
            return r4_substitute_cmd(a)
        return qual(a)
    except GateError as e:
        print(f"NO VERDICT: {e}")
        return 2
    except (OSError, ValueError) as e:  # a missing / malformed arm file is a defect of the evidence, never a FAIL (exit 1)
        print(f"NO VERDICT: {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
