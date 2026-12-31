"""Pure 5-line accept/reject gate for blender_check.

Rules (Opus review Section 1.4 & 2.3):
  1 valid      finite values, controls in range, same vertex/face identity as base
  2 no_new     new_violations(candidate) - violations(baseline) is empty,
               keyed by (code, region, morph, value)
  3 material   J(best) - J(candidate) >= min_gain   (observed terms ONLY)
  4 no_trade   no single observed view, region, or landmark group worsens
               beyond trade_tol relative to best
  5 complete   every required check ran; "not_run" or "error" is never a pass

Basis enforcement:
  - `estimated` terms NEVER justify an accept alone.
  - `estimated` improvements NEVER offset a worse `observed` term.
"""

from __future__ import annotations

from typing import Any


def violation_key(v: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical baseline-diff key: (check/code, region, morph, value)."""
    if "key" in v and isinstance(v["key"], (list, tuple)) and len(v["key"]) == 4:
        return tuple(v["key"])
    return (v.get("code"), v.get("region"), v.get("morph"), v.get("value"))


def _compute_observed_score(
    report: dict[str, Any],
    weights: dict[str, float] | None,
) -> tuple[float | None, dict[str, float], int]:
    """Compute weighted objective J over `basis == 'observed'` terms ONLY.

    Returns (j_total_or_None, observed_values_by_name, observed_term_count).
    """
    terms = report.get("terms", {})
    obs_values: dict[str, float] = {}
    if not isinstance(terms, dict):
        return None, obs_values, 0

    for name in sorted(terms.keys()):
        entry = terms[name]
        if not isinstance(entry, dict):
            continue
        if entry.get("basis") != "observed":
            continue
        val = entry.get("value")
        if isinstance(val, (int, float)) and val == val and abs(val) != float("inf"):
            obs_values[name] = float(val)

    if not obs_values:
        return None, obs_values, 0

    total = 0.0
    for name, val in obs_values.items():
        w = 1.0
        if weights and name in weights:
            w = float(weights[name])
        total += w * val
    return total, obs_values, len(obs_values)


def decide(
    baseline: dict[str, Any],
    best: dict[str, Any],
    candidate: dict[str, Any],
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply the 5-line gate to decide accept or reject."""
    pol = policy or {}
    min_gain = float(pol.get("min_gain", 0.01))
    trade_tol = float(pol.get("trade_tol", 0.0))
    weights = pol.get("weights")
    required_checks = list(pol.get("required_checks", []))

    reasons: list[str] = []

    # Line 1: valid
    valid_ok = bool(candidate.get("valid", True))
    base_id = baseline.get("topology_id")
    cand_id = candidate.get("topology_id")
    if base_id is not None and cand_id is not None and base_id != cand_id:
        valid_ok = False
        reasons.append("topology_identity_changed")
    if not candidate.get("valid", True):
        reasons.append("candidate_invalid")

    # Line 2: no_new violations vs BASELINE (keyed by check, region, morph, value)
    base_keys = {violation_key(v) for v in baseline.get("violations", [])}
    cand_violations = list(candidate.get("violations", []))
    new_violations = [v for v in cand_violations if violation_key(v) not in base_keys]
    no_new_ok = len(new_violations) == 0
    if not no_new_ok:
        reasons.append(f"new_violations:{len(new_violations)}")

    # Line 5: complete
    checks_run = candidate.get("checks_run", {})
    complete_ok = bool(candidate.get("complete", False))
    if not complete_ok:
        reasons.append("incomplete_evaluation")
    if isinstance(checks_run, dict):
        for chk in required_checks:
            status = checks_run.get(chk)
            if status != "ok":
                complete_ok = False
                reasons.append(f"check_not_ok:{chk}={status}")
        for chk, status in sorted(checks_run.items()):
            if status in ("not_run", "error"):
                complete_ok = False
                msg = f"check_{status}:{chk}"
                if msg not in reasons:
                    reasons.append(msg)

    # Line 3: material gain in J(best) - J(candidate) >= min_gain (observed ONLY)
    j_best, obs_best, count_best = _compute_observed_score(best, weights)
    j_cand, obs_cand, count_cand = _compute_observed_score(candidate, weights)

    material_ok = False
    j_gain: float | None = None
    if count_cand == 0 or count_best == 0:
        material_ok = False
        reasons.append("estimated_only_cannot_accept")
    else:
        assert j_best is not None and j_cand is not None
        j_gain = j_best - j_cand
        if j_gain >= min_gain:
            material_ok = True
        else:
            reasons.append(f"insufficient_gain:{j_gain:.6f}<{min_gain:.6f}")

    # Line 4: no_trade on any observed term relative to best
    trades: list[dict[str, Any]] = []
    for name in sorted(set(obs_best.keys()) & set(obs_cand.keys())):
        delta = obs_cand[name] - obs_best[name]
        if delta > trade_tol:
            trades.append(
                {
                    "term": name,
                    "best": obs_best[name],
                    "candidate": obs_cand[name],
                    "worsened_by": delta,
                    "trade_tol": trade_tol,
                    "basis": "observed",
                }
            )
    no_trade_ok = len(trades) == 0
    if not no_trade_ok:
        reasons.append(f"trade_exceeded:{len(trades)}")

    accepted = valid_ok and no_new_ok and material_ok and no_trade_ok and complete_ok
    return {
        "decision": "accept" if accepted else "reject",
        "lines": {
            "valid": valid_ok,
            "no_new": no_new_ok,
            "material": material_ok,
            "no_trade": no_trade_ok,
            "complete": complete_ok,
        },
        "new_violations": new_violations,
        "j_best": j_best,
        "j_candidate": j_cand,
        "j_gain": j_gain,
        "min_gain": min_gain,
        "trades": trades,
        "reasons": reasons,
    }
