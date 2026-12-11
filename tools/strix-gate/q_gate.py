#!/usr/bin/env python3
"""Host-side gate for optional quality levers. See the shared gate README."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from gate_v2 import (EXIT, LIMITS, GateError, check_held_out, digest, flip_ratio,
                     ids_digest, mean_se, off_distribution, read_manifest, route_flips,
                     window_class)

ARMS = ("Ref", "Cand", "Null-Rand", "Null-Pass0")
REF, CAND, RAND, PASS0 = ARMS
CLASSES = ("factual", "math", "code_edit", "long_reason")
MIN_ROWS = LIMITS["min_rows"]
ALPHA = 0.05
BOOTSTRAPS = 20_000


def require(ok, message):
    if not ok:
        raise GateError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"repeated JSON key {key!r}")
        result[key] = value
    return result


def decode(data):
    return json.loads(data, object_pairs_hook=unique_object)


def keyed_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = decode(line)
            case = row.get("case") if isinstance(row, dict) else None
            require(isinstance(case, str) and case and case not in rows,
                    f"{path}:{i}: missing or repeated case")
            rows[case] = row
    return rows


def window_digest(context_length, context_ids_sha256, labels_length, labels_sha256):
    text = f"strix-qgate-window/v2\n{context_length}:{context_ids_sha256}\n{labels_length}:{labels_sha256}"
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def valid_window(win):
    return (isinstance(win, dict)
            and all(type(win.get(k)) is int and 0 < win[k] < 2**32 for k in ("context_length", "labels_length"))
            and digest(win.get("context_ids_sha256")) and digest(win.get("labels_sha256"))
            and win.get("window_input_sha256") == window_digest(
                win["context_length"], win["context_ids_sha256"], win["labels_length"], win["labels_sha256"]))


def read_plan(path, expected, classes_path):
    raw = path.read_bytes()
    require(digest(expected) and hashlib.sha256(raw).hexdigest() == expected,
            "qualification plan differs from the expected SHA-256")
    plan = decode(raw)
    require(isinstance(plan, dict) and plan.get("schema") == "strix-q-gate-plan/v2",
            "invalid qualification plan schema")
    require(type(plan.get("moe")) is bool and type(plan.get("seed")) is int
            and 0 <= plan["seed"] < 2**32, "plan needs moe and a uint32 seed")
    configs = plan.get("config_sha256")
    require(isinstance(configs, dict) and set(configs) == set(ARMS)
            and all(digest(value) for value in configs.values()),
            "plan needs a frozen config SHA-256 for each arm")
    require(digest(plan.get("setup_sha256")), "plan needs a frozen setup SHA-256")
    items = plan.get("items")
    windows = plan.get("windows")
    dev = plan.get("dev_sha256")
    require(isinstance(items, dict) and isinstance(windows, dict) and windows
            and not (items.keys() & windows.keys()), "plan needs disjoint item and token window IDs")
    require(all(case and isinstance(row, dict) and digest(row.get("prompt_sha256"))
                for case, row in items.items()), "invalid item or prompt SHA-256")
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", name) and valid_window(win)
                for name, win in windows.items()), "invalid token window name or IDs SHA-256")
    require(isinstance(dev, list) and dev and all(digest(sha) for sha in dev),
            "plan needs development input hashes")
    heldout = [row["prompt_sha256"] for row in items.values()] + [
        win["labels_sha256"] for win in windows.values()]
    heldout.extend(win["window_input_sha256"] for win in windows.values())
    require(not {win["context_ids_sha256"] for win in windows.values()}.intersection(dev),
            "held-out contexts must be disjoint from development")
    require(len(set(heldout)) == len(heldout) and not set(heldout).intersection(dev),
            "held-out input hashes must be unique and disjoint from development")
    classes_raw = classes_path.read_bytes()
    require(hashlib.sha256(classes_raw).hexdigest() == plan.get("classes_sha256"),
            "--classes differs from the frozen plan")
    classes = decode(classes_raw)
    require(isinstance(classes, dict) and classes.keys() == items.keys()
            and all(value in CLASSES for value in classes.values()),
            "--classes must assign one of the four classes to every planned item")
    require(all(type(row.get("hard")) is bool
                for case, row in items.items() if window_class(case, classes, None) == "math"),
            "math items need a frozen hard flag")
    return plan, classes


def number(value, minimum=0):
    return type(value) in (int, float) and minimum <= value <= sys.float_info.max


def bound_arms(row, plan, input_sha, case):
    arms = row.get("arms")
    require(row.get("input_sha256") == input_sha
            and row.get("setup_sha256") == plan["setup_sha256"]
            and isinstance(arms, dict) and set(arms) == set(ARMS),
            f"{case}: mismatched pairing or missing arm")
    for arm, record in arms.items():
        require(isinstance(record, dict)
                and record.get("config_sha256") == plan["config_sha256"][arm],
                f"{case}.{arm}: configuration differs from the frozen plan")
    return arms


def task_groups(rows, plan, classes):
    require(rows.keys() <= plan["items"].keys(), "found unplanned task evidence")
    groups = {cls: [] for cls in CLASSES}
    for case, row in sorted(rows.items()):
        item = plan["items"][case]
        arms = bound_arms(row, plan, item["prompt_sha256"], case)
        order = row.get("order")
        require(row.get("warm") is True and isinstance(order, list) and len(order) == len(ARMS)
                and all(arm in order for arm in ARMS),
                f"{case}: each warm timing block must record the order of all four arms")
        for arm, record in arms.items():
            tokens = record.get("tokens")
            close = record.get("think_end_token")
            wall = record.get("wall_ms_to_answer")
            require(type(record.get("correct")) is bool and type(tokens) is int and 0 <= tokens < 2**32
                    and number(wall) and wall > 0
                    and (close is None or (type(close) is int and 0 <= close <= tokens)),
                    f"{case}.{arm}: invalid correctness, length, reasoning close or wall-time receipt")
        # Free-running captures may omit IDs after scoring. When captured,
        # the structural pass must reproduce the reference trajectory.
        ref, control = arms[REF], arms[PASS0]
        if "ids" in ref or "ids" in control:
            for record in (ref, control):
                ids = record.get("ids")
                require(isinstance(ids, list) and len(ids) == record["tokens"]
                        and all(type(t) is int and 0 <= t < 2**32 for t in ids),
                        f"{case}: invalid structural control IDs")
            require(ref["ids"] == control["ids"], f"{case}: Null-Pass0 changed generated IDs")
        groups[window_class(case, classes, None)].append((arms, item.get("hard", False)))
    return groups


def random_positions(case, size, count, seed):
    """Stable sample without replacement. Capture Cand once, then schedule Null-Rand."""
    ranks = sorted(range(size), key=lambda i: (hashlib.sha256(f"{seed}:{case}:{i}".encode()).digest(), i))
    return sorted(ranks[:count])


def positions(values, size, label):
    require(isinstance(values, list) and all(type(i) is int and 0 <= i < size for i in values)
            and values == sorted(set(values)), f"{label}: invalid trigger positions")
    return values


def nll_stats(values):
    if len(values) == 0:
        return {"mean": None, "se": None}
    mean, se = mean_se(values)
    return {"mean": mean, "se": se if math.isfinite(se) else None}


def token_window(case, row, labels, plan, routes_dir):
    frozen = plan["windows"][case]
    require(valid_window(row) and row["window_input_sha256"] == frozen["window_input_sha256"],
            f"{case}: window context or labels differ from the frozen plan")
    arms = bound_arms(row, plan, frozen["window_input_sha256"], case)
    size = len(labels)
    masks, nll = {}, {}
    for arm, record in arms.items():
        label = f"{case}.{arm}"
        masks[arm] = positions(record.get("triggered"), size, label)
        logits = record.get("logits_sha256")
        top1 = record.get("top1")
        losses = record.get("nll")
        require(isinstance(logits, list) and len(logits) == size and all(map(digest, logits))
                and isinstance(top1, list) and len(top1) == size
                and all(type(t) is int and 0 <= t < 2**32 for t in top1)
                and isinstance(losses, list) and len(losses) == size and all(map(number, losses)),
                f"{label}: invalid or unpaired logits digests, top-1 IDs or NLL")
        nll[arm] = np.asarray(losses, dtype=np.float64)
    require(not masks[REF] and not masks[PASS0], f"{case}: Ref and Null-Pass0 must bypass the lever")
    require(masks[RAND] == random_positions(case, size, len(masks[CAND]), plan["seed"]),
            f"{case}: Null-Rand must use the seeded sample at Cand's exact trigger rate")
    for arm in (PASS0, CAND, RAND):
        activated = set(masks[arm])
        for i in range(size):
            if i not in activated and any(
                    arms[arm][key][i] != arms[REF][key][i]
                    for key in ("logits_sha256", "top1", "nll")):
                raise GateError(f"{case}.{arm}: bit-exact parity failed at non-triggered token {i}")

    active = masks[CAND]
    delta = nll[CAND][active] - nll[REF][active]
    minus_null = nll[CAND][active] - nll[RAND][active]
    dnll, cand_minus_null = nll_stats(delta), nll_stats(minus_null)
    z = LIMITS["suspect_z"]
    suspect = (dnll["se"] is not None and dnll["mean"] < -z * dnll["se"]
               and cand_minus_null["mean"] < -z * cand_minus_null["se"])
    result = {
        "name": case, "rows": size, "triggered": len(active), "non_triggered": size - len(active),
        "ref_nll": mean_se(nll[REF])[0], "triggered_dnll": dnll,
        "triggered_cand_minus_null_rand": cand_minus_null,
        "null_pass0_dnll": nll_stats(nll[PASS0] - nll[REF]),
        "reference_suspect": suspect, "dnll_rows": size,
        "label_is_ref_top1": float(np.mean(labels == arms[REF]["top1"])),
        "label_is_cand_top1": float(np.mean(labels == arms[CAND]["top1"])),
    }
    if plan["moe"] and active:
        # Capture each arm's free routing on the same Cand-triggered prefixes.
        ref = routes_dir / f"{case}.{REF}.routes"
        cand = route_flips(ref, routes_dir / f"{case}.{CAND}.routes")
        null = route_flips(ref, routes_dir / f"{case}.{RAND}.routes")
        require(cand["finite_weights"] and null["finite_weights"],
                f"{case}: non-finite router weights")
        ratio = flip_ratio(cand, null)
        result["route_flips"] = {
            "cand": cand, "null_rand": null, "ratio": ratio if math.isfinite(ratio) else None,
            "pass": ratio <= LIMITS["max_flip_ratio"],
        }
    return result


def token_checks(rows, manifest, plan, routes_dir):
    require(manifest.keys() == plan["windows"].keys() and rows.keys() <= manifest.keys(),
            "held-out token manifest or traces differ from the frozen plan")
    require(not plan["moe"] or routes_dir is not None, "MoE qualification needs --routes")
    windows = []
    for case, labels in sorted(manifest.items()):
        require(len(labels) and np.all((0 <= labels) & (labels < 2**32))
                and len(labels) == plan["windows"][case]["labels_length"]
                and ids_digest(labels) == plan["windows"][case]["labels_sha256"],
                f"{case}: token labels differ from the frozen plan")
        if case in rows:
            windows.append(token_window(case, rows[case], labels, plan, routes_dir))
    check_held_out(windows)
    outliers = off_distribution(windows)
    failed = any(not w.get("route_flips", {}).get("pass", True) for w in windows)
    complete = len(windows) == len(manifest) and any(w["triggered"] for w in windows) and any(
        w["non_triggered"] for w in windows)
    state = ("FAIL" if failed else "HOLD" if outliers or any(w["reference_suspect"] for w in windows)
             else "PASS" if complete else "UNRESOLVED")
    return {"state": state, "windows": windows, "planned_windows": len(manifest),
            "off_distribution": outliers}


def exact_sign_p(wins, losses):
    """Two-sided exact sign test on discordant pairs."""
    n = wins + losses
    k = min(wins, losses)
    if 2 * k >= n - 1:
        return 1.0
    term = tail = 1
    for i in range(1, k + 1):
        term = term * (n - i + 1) // i
        tail += term
    return min(1.0, (2 * tail) / (1 << n))


def paired(diffs, seed):
    n = len(diffs)
    if n == 0:
        return None
    wins = int(np.count_nonzero(diffs > 0))
    losses = int(np.count_nonzero(diffs < 0))
    ties = n - wins - losses
    # A paired binary-score bootstrap is exactly a multinomial on -1, 0, +1.
    draws = np.random.default_rng(seed).multinomial(n, [losses / n, ties / n, wins / n], BOOTSTRAPS)
    ci = np.quantile((draws[:, 2] - draws[:, 0]) / n, [0.025, 0.975]).tolist()
    return {"wins": wins, "losses": losses, "ties": ties, "delta_acc": (wins - losses) / n,
            "ci95": ci, "sign_p": exact_sign_p(wins, losses)}


def summary(values):
    median, p90 = np.quantile(values, [0.5, 0.9])
    return {"median": float(median), "p90": float(p90)}


def ratio(cand, ref):
    # A class with a zero baseline may contain empty generations.
    return cand / ref if ref else (1.0 if cand == 0 else None)


def lengths(rows):
    ref, cand = ([arms[arm]["tokens"] for arms, _ in rows] for arm in (REF, CAND))
    rs, cs = summary(ref), summary(cand)
    collapse = 0
    for arms, _ in rows:
        r, c = arms[REF], arms[CAND]
        rc, cc = r.get("think_end_token"), c.get("think_end_token")
        short = 5 * c["tokens"] < 3 * r["tokens"]
        early = rc is not None and cc is not None and 5 * cc < 3 * rc
        collapse += r["correct"] and not c["correct"] and (short or early)
    return {"total": ratio(sum(cand), sum(ref)),
            "median": ratio(cs["median"], rs["median"]), "p90": ratio(cs["p90"], rs["p90"]),
            "early_stop_losses": collapse, "early_stop_loss_rate": collapse / len(rows)}


def class_result(cls, rows, planned, seed):
    n = len(rows)
    result = {"rows": n, "planned_rows": planned, "state": "UNRESOLVED", "checks": {}}
    if not n:
        return result
    scores = {arm: np.array([r[arm]["correct"] for r, _ in rows], dtype=np.int8) for arm in ARMS}
    comparisons = {arm: paired(scores[CAND] - scores[arm], seed) for arm in (REF, RAND, PASS0)}
    base = comparisons[REF]
    length = lengths(rows)
    checks = {
        "length_total": length["total"] is not None and length["total"] <= 1.00,
        "length_tail": all(length[k] is not None and length[k] <= 1.02 for k in ("median", "p90")),
        "early_stop": length["early_stop_losses"] * 100 <= n,
    }
    confidence = {}
    if cls == "factual":
        checks["accuracy_margin"] = (base["wins"] - base["losses"]) * 100 >= -n
        confidence["factual_nonnegative_lower_bound"] = base["ci95"][0] >= 0
    elif cls == "math":
        checks["accuracy_margin"] = (base["wins"] - base["losses"]) * 100 >= -n
        hard = np.array([hard for _, hard in rows], dtype=bool)
        difficult = paired((scores[CAND] - scores[REF])[hard], seed)
        result["hard_math"] = difficult
        if difficult:
            checks["hard_math_net_gain"] = difficult["wins"] > difficult["losses"]
        confidence["hard_math_positive_lower_bound"] = difficult is not None and difficult["ci95"][0] > 0
    elif cls == "code_edit":
        checks["accuracy_margin"] = (base["wins"] - base["losses"]) * 200 >= -n
    else:
        # Bonferroni over the three predeclared claims of long-answer gain.
        for arm, stats in comparisons.items():
            stats["adjusted_p"] = min(1.0, len(comparisons) * stats["sign_p"])
            checks[f"gain_over_{arm}"] = stats["wins"] > stats["losses"] and stats["adjusted_p"] < ALPHA
    result.update(comparisons=comparisons, tokens=length, checks=checks, confidence=confidence,
                  accuracy={arm: float(score.mean()) for arm, score in scores.items()},
                  wall_ms_to_answer={arm: summary([r[arm]["wall_ms_to_answer"] for r, _ in rows]) for arm in ARMS},
                  paired_wall_ratio=summary([r[CAND]["wall_ms_to_answer"] / r[REF]["wall_ms_to_answer"]
                                             for r, _ in rows]))
    # A partial run cannot establish a class result, even if the partial set reaches 800.
    if n >= MIN_ROWS and n == planned:
        result["state"] = "FAIL" if not all(checks.values()) else "PASS" if all(confidence.values()) else "UNRESOLVED"
    return result


def evaluate(args):
    plan, classes = read_plan(args.plan, args.plan_sha256, args.classes)
    groups = task_groups(keyed_rows(args.tasks), plan, classes)
    evidence = token_checks(keyed_rows(args.tokens), read_manifest(args.manifest), plan, args.routes)
    results = {cls: class_result(cls, groups[cls], sum(value == cls for value in classes.values()), plan["seed"])
               for cls in CLASSES}
    states = {evidence["state"], *(row["state"] for row in results.values())}
    return {"schema": "strix-q-gate/v2", "plan_sha256": args.plan_sha256,
            "state": next(state for state in ("FAIL", "HOLD", "UNRESOLVED", "PASS") if state in states),
            "min_rows_per_class": MIN_ROWS, "classes": results, "token_integrity": evidence}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, help_text in (
        ("plan", "frozen qualification plan"), ("classes", "JSON mapping task IDs to classes"),
        ("tasks", "JSONL with paired task scores and warm wall times"),
        ("manifest", "held-out token manifest (gate_v2 format)"),
        ("tokens", "JSONL with aligned token traces"),
    ):
        parser.add_argument(f"--{name}", required=True, type=Path, help=help_text)
    parser.add_argument("--plan-sha256", required=True, help="plan SHA-256 recorded before capture")
    parser.add_argument("--routes", type=Path, help="MoE route capture directory")
    args = parser.parse_args(argv)
    try:
        result = evaluate(args)
        print(json.dumps(result, indent=2, allow_nan=False))
        return EXIT[result["state"]]
    except (GateError, ValueError, OSError, OverflowError) as exc:
        print(f"q_gate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
