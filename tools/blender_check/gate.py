"""Pure five-rule accept/reject gate for blender_check.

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

import json
import math
from dataclasses import dataclass
from typing import Any


def violation_key(v: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical baseline-diff key: (check/code, region, morph, value)."""
    if "key" in v and isinstance(v["key"], (list, tuple)) and len(v["key"]) == 4:
        return tuple(v["key"])
    return (v.get("code"), v.get("region"), v.get("morph"), v.get("value"))


def _number(value: Any) -> bool:
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class _Evidence:
    topology: str
    checks: set[str]
    observations: dict[str, float]
    metadata: str
    violations: list[dict[str, Any]]


def _evidence(report: Any, role: str, reasons: list[str], incomplete: list[str]) -> _Evidence:
    """Parse each arm identically. A named scalar without a unit is dimensionless."""
    if not isinstance(report, dict):
        report = {}
    if (report.get("valid") is not True or report.get("ok", True) is not True
            or report.get("incomplete", False) is not False):
        reasons.append(f"{role}_invalid")
    if report.get("complete") is not True:
        incomplete.append(f"incomplete_evaluation:{role}")
    checks = report.get("checks_run")
    if not isinstance(checks, dict) or not checks:
        incomplete.append(f"invalid_checks_run:{role}")
        checks = {}
    for key, status in checks.items():
        if not _name(key) or status != "ok":
            incomplete.append(f"check_not_ok:{role}:{key}")

    topology = report.get("topology_id")
    if not _name(topology):
        reasons.append(f"missing_topology:{role}")
    violations = report.get("violations")
    if not isinstance(violations, list) or not all(isinstance(v, dict) for v in violations):
        reasons.append(f"invalid_violations:{role}")
        violations = []

    values = {}
    metadata = {}
    terms = report.get("terms")
    if not isinstance(terms, dict):
        reasons.append(f"invalid_terms:{role}")
        terms = {}
    for name, term in terms.items():
        if not _name(name) or not isinstance(term, dict):
            reasons.append(f"invalid_term:{role}")
            continue
        if term.get("basis") == "estimated":
            continue
        if (term.get("basis") != "observed" or not _number(term.get("value"))
                or not _name(term.get("unit", "dimensionless"))
                or not _name(term.get("units", "dimensionless"))):
            reasons.append(f"invalid_observation:{role}:{name}")
            continue
        values[name] = float(term["value"])
        metadata[name] = {k: v for k, v in term.items() if k != "value"}
    # JSON comparison preserves sample types (True and 1 compare equal in Python).
    context = {k: report[k] for k in ("unit", "units", "sample", "samples", "sample_ids")
               if k in report}
    if any(not _name(context[k]) for k in ("unit", "units") if k in context):
        reasons.append(f"invalid_units:{role}")
    try:
        signature = json.dumps([context, metadata], sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        reasons.append(f"invalid_metadata:{role}")
        signature = ""
    return _Evidence(topology, set(checks), values, signature, violations)


def decide(
    baseline: dict[str, Any],
    best: dict[str, Any],
    candidate: dict[str, Any],
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score only a fixed panel of observations validated across all three arms."""
    reasons: list[str] = []
    incomplete: list[str] = []
    pol = {} if policy is None else policy
    if not isinstance(pol, dict):
        reasons.append("invalid_policy")
        pol = {}
    minimum = pol.get("min_gain", 0.01)
    tolerance = pol.get("trade_tol", 0.0)
    weights = pol.get("weights", {})
    required = pol.get("required_checks", [])
    if not _number(minimum) or minimum < 0:
        reasons.append("invalid_min_gain")
        minimum = None
    if not _number(tolerance) or tolerance < 0:
        reasons.append("invalid_trade_tol")
    if not isinstance(required, (list, tuple)) or not all(map(_name, required)):
        reasons.append("invalid_required_checks")
        required = []

    base, incumbent, trial = arms = [
        _evidence(report, role, reasons, incomplete)
        for role, report in zip(("baseline", "best", "candidate"), (baseline, best, candidate))
    ]
    if not base.topology == incumbent.topology == trial.topology:
        reasons.append("topology_identity_changed")
    required_names = base.checks | set(required)
    if any(not required_names <= arm.checks for arm in arms):
        incomplete.append("missing_required_checks")
    if not all(arm.observations for arm in arms):
        reasons.append("estimated_only_cannot_accept")
    if not base.metadata == incumbent.metadata == trial.metadata:
        reasons.append("observations_changed")
    if not isinstance(weights, dict) or any(
        name not in base.observations or not _number(w) or w <= 0
        for name, w in weights.items()
    ):
        reasons.append("invalid_weights")

    new_violations = []
    try:
        keys = {violation_key(v) for v in base.violations}
        new_violations = [v for v in trial.violations if violation_key(v) not in keys]
    except TypeError:
        reasons.append("invalid_violation_key")

    trades = []
    j_best = j_cand = gain = None
    if not reasons and not incomplete:
        names = sorted(base.observations)
        totals = [sum(weights.get(n, 1.0) * arm.observations[n] for n in names)
                  for arm in arms]
        delta = totals[1] - totals[2]
        if not all(map(math.isfinite, [*totals, delta])):
            reasons.append("nonfinite_objective")
        else:
            _, j_best, j_cand = totals
            gain = delta
            for name in names:
                old, new = incumbent.observations[name], trial.observations[name]
                if not math.isfinite(new - old):
                    reasons.append(f"nonfinite_trade:{name}")
                elif new - old > tolerance:
                    trades.append({"term": name, "best": old, "candidate": new,
                                   "worsened_by": new - old, "trade_tol": tolerance,
                                   "basis": "observed"})

    lines = {
        "valid": not reasons,
        "no_new": not new_violations,
        "material": gain is not None and gain > 0 and gain >= minimum,
        "no_trade": gain is not None and not trades,
        "complete": not incomplete,
    }
    reasons.extend(incomplete)
    if new_violations:
        reasons.append(f"new_violations:{len(new_violations)}")
    if gain is not None and not lines["material"]:
        reasons.append(f"insufficient_gain:{gain:.6f}")
    if trades:
        reasons.append(f"trade_exceeded:{len(trades)}")
    return {
        "decision": "accept" if all(lines.values()) else "reject",
        "lines": lines,
        "new_violations": new_violations,
        "j_best": j_best,
        "j_candidate": j_cand,
        "j_gain": gain,
        "min_gain": minimum,
        "trades": trades,
        "reasons": reasons,
    }
