#!/usr/bin/env python3
"""Dependency-free bounded coordinate/pattern inner numeric search.

Implements Section 1.2 & 3.3 of the Opus blender_check review:
  - Bounded coordinate / pattern search over at most 8 controls.
  - Candidate vector hash memoization / cache (per evaluation tier).
  - Tiered evaluation callback interface:
        T0  every candidate   (ranges, finite values, topology, fixed-camera fit)
        T1  best few          (region intersections, all views)
        T2  the winner only   (morph sweep and allowed key pairs)
  - 2-eval finite-difference sensitivity direction hints per control so a
    text-only LLM knows which direction lowers/raises the objective or metric.

Pure Python stdlib only. No Blender, numpy, or GPU required.
"""

from __future__ import annotations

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


def _is_valid_eval(res: Dict[str, Any]) -> bool:
    if not isinstance(res, dict) or not res.get("ok", False):
        return False
    score = res.get("score")
    return isinstance(score, (int, float)) and math.isfinite(float(score))


def _score_of(res: Dict[str, Any]) -> float:
    if not _is_valid_eval(res):
        return math.inf
    return float(res["score"])


@dataclass
class EvalCache:
    """Memoization cache keyed by (control_vector, tier)."""

    names: Tuple[str, ...]
    _store: Dict[Tuple[Tuple[float, ...], str], Dict[str, Any]] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0
    evals_by_tier: Dict[str, int] = field(default_factory=lambda: {"T0": 0, "T1": 0, "T2": 0})

    def evaluate(
        self,
        controls: Dict[str, float],
        tier: str,
        eval_fn: Callable[[Dict[str, float], str], Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], bool]:
        """Return ``(result, was_cached)`` for ``(controls, tier)``."""
        if tier not in TIERS:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {TIERS}")
        key = (vector_key(controls, self.names), tier)
        if key in self._store:
            self.hits += 1
            return self._store[key], True
        self.misses += 1
        self.evals_by_tier[tier] = self.evals_by_tier.get(tier, 0) + 1
        res = eval_fn(dict(controls), tier)
        self._store[key] = res
        return res, False

    def stats(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total_calls": self.hits + self.misses,
            "evals_by_tier": dict(self.evals_by_tier),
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
            Lower ``score`` is better.
        max_evals: Maximum new T0 evaluations allowed during search.
        step_schedule: Descending integer multipliers applied to each ``spec.step``.
        t1_top_k: Number of top distinct T0 candidates promoted to ``T1``.
        run_t2: If True, run ``T2`` ONLY on the single winning ``T1`` candidate.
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
    elif cache.names != all_names:
        # Preserve caller cache if it already covers the active names.
        for n in all_names:
            if n not in cache.names:
                cache = EvalCache(names=all_names)
                break

    def _eval_t0(vec: Dict[str, float]) -> Tuple[Dict[str, Any], bool]:
        return cache.evaluate(vec, "T0", eval_fn)

    current = dict(start_controls)
    for s in specs:
        current[s.name] = s.clamp_and_snap(current.get(s.name, s.init_val))

    t0_pool: Dict[Tuple[float, ...], Tuple[Dict[str, float], Dict[str, Any]]] = {}

    def _record_t0(vec: Dict[str, float], res: Dict[str, Any]) -> None:
        k = vector_key(vec, all_names)
        if k not in t0_pool:
            t0_pool[k] = (dict(vec), res)

    start_eval, start_cached = _eval_t0(current)
    evals_used = 0 if start_cached else 1
    _record_t0(current, start_eval)
    best_vec = dict(current)
    best_eval = start_eval
    best_score = _score_of(start_eval)
    start_score = best_score

    for mult in step_schedule:
        if evals_used >= max_evals:
            break
        improved_at_scale = True
        while improved_at_scale and evals_used < max_evals:
            improved_at_scale = False
            prev_best = dict(best_vec)

            # Exploratory coordinate moves (+/- mult * step)
            for s in specs:
                if evals_used >= max_evals:
                    break
                delta = s.step * float(mult)
                for sign in (1.0, -1.0):
                    if evals_used >= max_evals:
                        break
                    cand = dict(best_vec)
                    cand_val = s.clamp_and_snap(cand[s.name] + sign * delta)
                    if cand_val == cand[s.name]:
                        continue
                    cand[s.name] = cand_val
                    res, cached = _eval_t0(cand)
                    if not cached:
                        evals_used += 1
                    _record_t0(cand, res)
                    sc = _score_of(res)
                    if sc < best_score:
                        best_vec = cand
                        best_eval = res
                        best_score = sc
                        improved_at_scale = True

            # Pattern acceleration step if exploratory pass improved
            if improved_at_scale and evals_used < max_evals:
                accel = dict(best_vec)
                changed = False
                for s in specs:
                    diff = best_vec[s.name] - prev_best[s.name]
                    if diff != 0.0:
                        nv = s.clamp_and_snap(best_vec[s.name] + diff)
                        if nv != best_vec[s.name]:
                            accel[s.name] = nv
                            changed = True
                if changed:
                    res, cached = _eval_t0(accel)
                    if not cached:
                        evals_used += 1
                    _record_t0(accel, res)
                    sc = _score_of(res)
                    if sc < best_score:
                        best_vec = accel
                        best_eval = res
                        best_score = sc

    # Rank distinct T0 candidates and promote top-K to T1
    ranked_t0 = sorted(
        t0_pool.values(),
        key=lambda item: _score_of(item[1]),
    )
    t1_limit = max(1, int(t1_top_k))
    t1_candidates: List[Tuple[Dict[str, float], Dict[str, Any]]] = []
    for vec, t0_res in ranked_t0:
        if len(t1_candidates) >= t1_limit:
            break
        if not _is_valid_eval(t0_res) and len(t1_candidates) > 0:
            break
        t1_res, _ = cache.evaluate(vec, "T1", eval_fn)
        t1_candidates.append((vec, t1_res))

    # Pick winning T1 candidate (fallback to best T0 if all T1 failed)
    t1_ranked = sorted(t1_candidates, key=lambda item: _score_of(item[1]))
    winner_vec, winner_eval = t1_ranked[0]
    best_tier = "T1"
    t2_eval: Optional[Dict[str, Any]] = None

    if run_t2 and _is_valid_eval(winner_eval):
        t2_eval, _ = cache.evaluate(winner_vec, "T2", eval_fn)
        if _is_valid_eval(t2_eval):
            winner_eval = t2_eval
            best_tier = "T2"

    final_score = _score_of(winner_eval)
    return SearchResult(
        best_controls=dict(winner_vec),
        best_eval=winner_eval,
        best_score=final_score,
        best_tier=best_tier,
        t1_candidates=t1_candidates,
        t2_eval=t2_eval,
        cache_stats=cache.stats(),
        evals_used=evals_used,
        improved=final_score < start_score,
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
    and a concise human-readable ``hint`` string suitable for the LLM feedback.
    """
    if len(specs) > MAX_CONTROLS:
        raise ValueError(f"At most {MAX_CONTROLS} controls allowed, got {len(specs)}")

    all_names = tuple(sorted(set(base_controls.keys()) | {s.name for s in specs}))
    if cache is None:
        cache = EvalCache(names=all_names)

    base_res, _ = cache.evaluate(base_controls, tier, eval_fn)
    base_score = _score_of(base_res)

    def _extract_metric(res: Dict[str, Any]) -> Optional[float]:
        if not metric_key or not isinstance(res, dict):
            return None
        if metric_key in res and isinstance(res[metric_key], (int, float)):
            return float(res[metric_key])
        terms = res.get("terms")
        if isinstance(terms, dict) and isinstance(terms.get(metric_key), (int, float)):
            return float(terms[metric_key])
        return None

    base_metric = _extract_metric(base_res)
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

        if len(probes) == 2:
            x_hi, r_hi = probes[0]
            x_lo, r_lo = probes[1]
            dx = x_hi - x_lo
            s_hi, s_lo = _score_of(r_hi), _score_of(r_lo)
            d_score = (s_hi - s_lo) / dx if (dx != 0 and math.isfinite(s_hi) and math.isfinite(s_lo)) else 0.0
            m_hi, m_lo = _extract_metric(r_hi), _extract_metric(r_lo)
            d_metric = (m_hi - m_lo) / dx if (dx != 0 and m_hi is not None and m_lo is not None) else None
        elif len(probes) == 1:
            x_p, r_p = probes[0]
            dx = x_p - x0
            s_p = _score_of(r_p)
            d_score = (s_p - base_score) / dx if (dx != 0 and math.isfinite(s_p) and math.isfinite(base_score)) else 0.0
            m_p = _extract_metric(r_p)
            d_metric = (m_p - base_metric) / dx if (dx != 0 and m_p is not None and base_metric is not None) else None
        else:
            d_score = 0.0
            d_metric = None

        eps = 1e-12
        if d_score > eps:
            sign = 1
            hint = "raises score"
        elif d_score < -eps:
            sign = -1
            hint = "lowers score"
        else:
            sign = 0
            hint = "flat"

        if metric_key and d_metric is not None:
            if d_metric > eps:
                hint = f"raises {metric_key}"
            elif d_metric < -eps:
                hint = f"lowers {metric_key}"

        entry: Dict[str, Any] = {
            "d_score": round(d_score, 8),
            "sign": sign,
            "hint": hint,
        }
        if metric_key and d_metric is not None:
            entry["d_metric"] = round(d_metric, 8)
            entry["metric"] = metric_key
        hints[s.name] = entry

    return hints
