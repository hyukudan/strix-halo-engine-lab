#!/usr/bin/env python3
"""Dependency-free bounded coordinate/pattern inner numeric search.

Implements Section 1.2 & 3.3 of the Opus blender_check review:
  - Bounded coordinate / pattern search over at most 8 controls.
  - Candidate vector hash memoization / cache (per evaluation tier).
  - Tiered evaluation callback interface:
        T0  every candidate   (ranges, finite values, topology, fixed-camera fit)
        T1  best few          (region intersections, all views)
        T2  incumbent and finalists   (morph sweep and allowed key pairs)
  - 2-eval finite-difference sensitivity direction hints per control so a
    text-only LLM knows which direction lowers/raises the objective or metric.

Pure Python stdlib only. No Blender, numpy, or GPU required.
"""

from __future__ import annotations

from collections import OrderedDict
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

MAX_CONTROLS = 8
TIERS: Tuple[str, ...] = ("T0", "T1", "T2")


@dataclass(frozen=True)
class ControlSpec:
    """Definition of one numeric control exposed to the loop/search."""

    name: str
    min_val: float
    max_val: float
    step: float = 1.0
    init_val: float = 0.0

    def clamp_and_snap(self, value: float) -> float:
        """Clamp ``value`` to ``[min_val, max_val]`` and snap to step grid."""
        v = max(self.min_val, min(self.max_val, float(value)))
        if self.step > 0:
            snapped = self.min_val + round((v - self.min_val) / self.step) * self.step
            v = max(self.min_val, min(self.max_val, snapped))
        return round(v, 9)


def vector_key(controls: Dict[str, float], names: Sequence[str]) -> Tuple[float, ...]:
    """Canonical hashable key for a candidate control vector."""
    return tuple(round(float(controls.get(name, 0.0)), 9) for name in names)


def _finite(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _is_valid_eval(res: Any, tier: Optional[str] = None) -> bool:
    if not isinstance(res, dict) or res.get("ok") is not True or not _finite(res.get("score")):
        return False
    if tier and res.get("tier", tier) != tier:
        return False
    if res.get("valid", True) is not True or res.get("incomplete", False) is not False:
        return False
    if "checks_run" in res:
        checks = res["checks_run"]
        if not isinstance(checks, dict) or not checks or any(v != "ok" for v in checks.values()):
            return False
    # The loop adapter expresses completion as an explicit inverted flag.
    return res.get("complete", tier != "T2" or "incomplete" in res) is True


def _score_of(res: Dict[str, Any]) -> float:
    return float(res["score"]) if _is_valid_eval(res) else math.inf


@dataclass
class EvalCache:
    """LRU for JSON evaluations. Scope IDs must change when inputs change in place.

    Byte limit counts encoded keys and values. Entry limit bounds container overhead.
    A different callback automatically starts a fresh evaluator scope.
    """

    names: Tuple[str, ...]
    asset_id: str = ""
    job_id: str = ""
    evaluator_id: str = ""
    pose_id: str = ""
    max_entries: int = 128
    max_bytes: int = 4 * 1024 * 1024
    _store: OrderedDict[bytes, bytes] = field(default_factory=OrderedDict, init=False)
    _callback: Any = field(default=None, init=False, repr=False)
    _bytes: int = field(default=0, init=False)
    hits: int = 0
    misses: int = 0
    evals_by_tier: Dict[str, int] = field(default_factory=lambda: dict.fromkeys(TIERS, 0))

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 0 for n in (self.max_entries, self.max_bytes)):
            raise ValueError("Cache limits must be nonnegative integers")

    def evaluate(
        self,
        controls: Dict[str, float],
        tier: str,
        eval_fn: Callable[[Dict[str, float], str], Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], bool]:
        if tier not in TIERS:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {TIERS}")
        if self._callback is not eval_fn:
            self._store.clear()
            self._bytes = 0
            self._callback = eval_fn
        key = json.dumps(
            [self.asset_id, self.job_id, self.evaluator_id, self.pose_id, tier, controls],
            sort_keys=True, allow_nan=False, separators=(",", ":"),
        ).encode()
        if key in self._store:
            self.hits += 1
            self._store.move_to_end(key)
            return json.loads(self._store[key]), True
        self.misses += 1
        self.evals_by_tier[tier] += 1
        res = eval_fn(dict(controls), tier)
        if not _is_valid_eval(res, tier) or not self.max_entries or not self.max_bytes:
            return res, False
        try:
            payload = json.dumps(res, allow_nan=False, separators=(",", ":")).encode()
        except (TypeError, ValueError, RecursionError):
            return res, False
        size = len(key) + len(payload)
        if size > self.max_bytes:
            return res, False
        while len(self._store) >= self.max_entries or self._bytes + size > self.max_bytes:
            old_key, old_value = self._store.popitem(last=False)
            self._bytes -= len(old_key) + len(old_value)
        self._store[key] = payload
        self._bytes += size
        return res, False

    def stats(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total_calls": self.hits + self.misses,
            "evals_by_tier": dict(self.evals_by_tier),
            "entries": len(self._store),
            "bytes": self._bytes,
        }


@dataclass
class SearchResult:
    """Outcome of a bounded inner pattern search."""

    best_controls: Dict[str, float]
    best_eval: Dict[str, Any]
    best_score: float
    best_tier: str
    t1_candidates: List[Tuple[Dict[str, float], Dict[str, Any]]]
    t2_eval: Optional[Dict[str, Any]]
    cache_stats: Dict[str, Any]
    evals_used: int
    improved: bool


def pattern_search(
    specs: Sequence[ControlSpec],
    start_controls: Dict[str, float],
    eval_fn: Callable[[Dict[str, float], str], Dict[str, Any]],
    *,
    max_evals: int = 40,
    step_schedule: Sequence[int] = (4, 2, 1),
    t1_top_k: int = 4,
    run_t2: bool = True,
    cache: Optional[EvalCache] = None,
) -> SearchResult:
    """Run bounded coordinate + pattern search over at most ``MAX_CONTROLS`` controls.

    Args:
        specs: 1..8 ``ControlSpec`` definitions to search.
        start_controls: Starting full control dict (controls outside ``specs`` are
            preserved unchanged).
        eval_fn: Callback ``(controls, tier) -> {"ok": bool, "score": float, ...}``.
            Lower ``score`` is better. T2 requires complete=True or the loop
            adapter's explicit incomplete=False. Contradictions fail closed.
        max_evals: Maximum new T0 evaluations allowed during search.
        step_schedule: Descending integer multipliers applied to each ``spec.step``.
        t1_top_k: Number of top distinct T0 candidates promoted to ``T1``.
        run_t2: Certify against the starting T2. False returns diagnostics only.
        cache: Optional shared ``EvalCache`` for memoization across turns.
    """
    if not specs:
        raise ValueError("specs must contain at least 1 control")
    if len(specs) > MAX_CONTROLS:
        raise ValueError(f"At most {MAX_CONTROLS} controls allowed, got {len(specs)}")
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate control names in specs")

    all_names = tuple(sorted(set(start_controls.keys()) | set(names)))
    if cache is None:
        cache = EvalCache(names=all_names)
    current = dict(start_controls)
    for spec in specs:
        current[spec.name] = spec.clamp_and_snap(current.get(spec.name, spec.init_val))

    pool: Dict[Tuple[float, ...], Tuple[Dict[str, float], float]] = {}
    evals_used = 0
    best_vec = current
    best_score = math.inf

    def poll(vec: Dict[str, float]) -> None:
        nonlocal evals_used, best_vec, best_score
        key = vector_key(vec, all_names)
        if key in pool or evals_used >= max_evals:
            return
        res, cached = cache.evaluate(vec, "T0", eval_fn)
        evals_used += int(not cached)
        score = _score_of(res) if _is_valid_eval(res, "T0") else math.inf
        pool[key] = (vec, score)
        if score < best_score:
            best_vec, best_score = vec, score

    poll(current)
    for mult in step_schedule:
        while evals_used < max_evals:
            center = best_vec
            for spec in specs:
                pair = {}
                for sign in (1, -1):
                    x = spec.clamp_and_snap(center[spec.name] + sign * spec.step * mult)
                    vec = {**center, spec.name: x}
                    key = vector_key(vec, all_names)
                    if key not in pool:
                        pair[key] = vec
                # Never spend the last slot on just the first of two new signs.
                if len(pair) <= max_evals - evals_used:
                    for vec in pair.values():
                        poll(vec)
            if best_vec is center:
                break
            accel = dict(best_vec)
            for spec in specs:
                name = spec.name
                accel[name] = spec.clamp_and_snap(2 * best_vec[name] - center[name])
            poll(accel)

    t1_candidates = []
    for vec, score in sorted(pool.values(), key=lambda item: item[1]):
        if len(t1_candidates) >= t1_top_k or not math.isfinite(score):
            break
        if vec == current:
            continue
        result, _ = cache.evaluate(vec, "T1", eval_fn)
        if _is_valid_eval(result, "T1"):
            t1_candidates.append((vec, result))

    winner = current
    evidence = None
    if run_t2 and t1_candidates:
        reference, _ = cache.evaluate(current, "T2", eval_fn)
        if _is_valid_eval(reference, "T2"):
            for vec, _ in sorted(t1_candidates, key=lambda item: _score_of(item[1])):
                trial, _ = cache.evaluate(vec, "T2", eval_fn)
                if _is_valid_eval(trial, "T2") and trial["score"] < reference["score"]:
                    winner, evidence = vec, trial
                    break

    return SearchResult(
        best_controls=dict(winner),
        best_eval=evidence if evidence is not None else {"ok": False, "error": "no_t2_winner"},
        best_score=_score_of(evidence) if evidence is not None else math.inf,
        best_tier="T2" if evidence is not None else "",
        t1_candidates=t1_candidates,
        t2_eval=evidence,
        cache_stats=cache.stats(),
        evals_used=evals_used,
        improved=evidence is not None,
    )


def compute_sensitivity(
    specs: Sequence[ControlSpec],
    base_controls: Dict[str, float],
    eval_fn: Callable[[Dict[str, float], str], Dict[str, Any]],
    *,
    tier: str = "T0",
    metric_key: Optional[str] = None,
    cache: Optional[EvalCache] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute 2-eval finite-difference sensitivity direction hints per control.

    Uses central differences ``(f(x+h) - f(x-h)) / (2h)`` when both probes stay
    inside ``[min_val, max_val]``, falling back to a one-sided difference at a
    bound. Returns per-control ``d_score``, ``sign`` (``+1``, ``-1``, or ``0``),
    and a concise human-readable ``hint``. Unknown derivatives and signs are None.
    """
    if len(specs) > MAX_CONTROLS:
        raise ValueError(f"At most {MAX_CONTROLS} controls allowed, got {len(specs)}")

    all_names = tuple(sorted(set(base_controls.keys()) | {s.name for s in specs}))
    if cache is None:
        cache = EvalCache(names=all_names)

    base_controls = dict(base_controls)
    for spec in specs:
        base_controls[spec.name] = spec.clamp_and_snap(base_controls.get(spec.name, spec.init_val))
    base_res, _ = cache.evaluate(base_controls, tier, eval_fn)
    def slope(
        lo: Tuple[float, Dict[str, Any]],
        hi: Tuple[float, Dict[str, Any]],
        metric: Optional[str] = None,
    ) -> Optional[float]:
        x0, left = lo
        x1, right = hi
        if x1 == x0 or not all(_is_valid_eval(r, tier) for r in (base_res, left, right)):
            return None
        values = []
        for result in (left, right):
            value = result["score"]
            if metric:
                terms = result.get("terms")
                value = result.get(metric, terms.get(metric) if isinstance(terms, dict) else None)
                if isinstance(value, dict):
                    value = value.get("value")
            if not _finite(value):
                return None
            values.append(float(value))
        derivative = (values[1] - values[0]) / (x1 - x0)
        return derivative if math.isfinite(derivative) else None

    hints: Dict[str, Dict[str, Any]] = {}

    for s in specs:
        x0 = s.clamp_and_snap(base_controls.get(s.name, s.init_val))
        h = s.step if s.step > 0 else (s.max_val - s.min_val) * 0.05
        x_plus = s.clamp_and_snap(x0 + h)
        x_minus = s.clamp_and_snap(x0 - h)

        probes: List[Tuple[float, Dict[str, Any]]] = []
        if x_plus != x0:
            v_plus = dict(base_controls)
            v_plus[s.name] = x_plus
            r_plus, _ = cache.evaluate(v_plus, tier, eval_fn)
            probes.append((x_plus, r_plus))
        if x_minus != x0:
            v_minus = dict(base_controls)
            v_minus[s.name] = x_minus
            r_minus, _ = cache.evaluate(v_minus, tier, eval_fn)
            probes.append((x_minus, r_minus))

        points = [(x0, base_res), *probes]
        lo = min(points, key=lambda point: point[0])
        hi = max(points, key=lambda point: point[0])
        d_score = slope(lo, hi)
        sign = None if d_score is None else int(d_score > 1e-12) - int(d_score < -1e-12)
        hint = {None: "unknown", 1: "raises score", -1: "lowers score", 0: "flat"}[sign]
        entry = {"d_score": d_score, "sign": sign, "hint": hint}
        if metric_key:
            d_metric = slope(lo, hi, metric_key)
            entry.update(metric=metric_key, d_metric=d_metric)
            if d_metric is None:
                entry["hint"] += f", {metric_key} unknown"
            elif d_score is not None and abs(d_metric) > 1e-12:
                entry["hint"] = ("raises " if d_metric > 0 else "lowers ") + metric_key
        hints[s.name] = entry

    return hints
