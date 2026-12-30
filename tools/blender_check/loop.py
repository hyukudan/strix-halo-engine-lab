#!/usr/bin/env python3
"""Outer iterative controller for ``tools/blender_check/``.

Implements Section 1.2, 1.4, and 1.5 of the Opus blender_check review:
  - ``max_turns=3..6`` outer LLM loop.
  - Stops after 2 turns without an accept.
  - Rebuilds stateless prompt every turn from job + feedback + last 3 attempts.
  - Dispatches validated ops:
      * ``step_controls`` : applies discrete integer steps clamped to bounds
      * ``optimize``      : runs bounded inner ``search.pattern_search`` + sensitivity
      * ``inspect``       : returns bounded detail slice, NO state change
      * ``finish``        : triggers fresh-process certification callback
  - Always restores best state on reject or error.
  - Writes one JSONL record per turn to ``attempts_log_path`` (when configured).

Pure Python stdlib only (plus local ``search`` and ``llm``). No Blender or GPU required.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .llm import (
    LLMClient,
    build_stateless_prompt,
    format_feedback,
)
from .search import (
    ControlSpec,
    EvalCache,
    compute_sensitivity,
    pattern_search,
)

EFFORT_MAX_EVALS: Dict[str, int] = {
    "low": 16,
    "medium": 32,
    "high": 64,
}


@dataclass
class LoopConfig:
    """Configuration for ``run_loop``."""

    max_turns: int = 6
    max_non_accepts: int = 2
    min_gain: float = 0.01
    t1_top_k: int = 4
    effort_evals: Dict[str, int] = field(default_factory=lambda: dict(EFFORT_MAX_EVALS))
    term_tolerances: Dict[str, float] = field(default_factory=dict)
    sensitivity_metric: Optional[str] = None
    attempts_log_path: Optional[str] = None
    certify_on_exit: bool = True
    job_summary: str = ""

    def __post_init__(self) -> None:
        if not (3 <= int(self.max_turns) <= 6):
            raise ValueError(f"max_turns must be in 3..6, got {self.max_turns}")
        if int(self.max_non_accepts) < 1:
            raise ValueError("max_non_accepts must be >= 1")


def _violation_key(v: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    return (
        v.get("check"),
        v.get("region"),
        v.get("morph"),
        v.get("value"),
    )


def evaluate_gate(
    baseline_eval: Dict[str, Any],
    best_eval: Dict[str, Any],
    candidate_eval: Dict[str, Any],
    *,
    min_gain: float = 0.01,
    term_tolerances: Optional[Dict[str, float]] = None,
) -> Tuple[bool, List[str]]:
    """Pure gate check aligned with Section 1.4.

    Accept only if:
      1. valid: finite score, ``ok`` is True, all required checks ran.
      2. no new violations relative to ``baseline_eval``.
      3. material: ``J(best) - J(candidate) >= min_gain``.
      4. no trade: no single term worsens beyond its declared tolerance.
    """
    reasons: List[str] = []
    if not isinstance(candidate_eval, dict) or not candidate_eval.get("ok", False):
        return False, ["invalid_or_incomplete"]
    cand_score = candidate_eval.get("score")
    best_score = best_eval.get("score")
    if not isinstance(cand_score, (int, float)) or not math.isfinite(float(cand_score)):
        return False, ["non_finite_score"]
    if candidate_eval.get("incomplete", False):
        return False, ["incomplete_checks"]

    base_keys = {_violation_key(v) for v in baseline_eval.get("violations", []) if isinstance(v, dict)}
    new_viols = [
        v for v in candidate_eval.get("violations", [])
        if isinstance(v, dict) and _violation_key(v) not in base_keys
    ]
    if new_viols:
        reasons.append(f"new_violations:{len(new_viols)}")

    if isinstance(best_score, (int, float)) and math.isfinite(float(best_score)):
        gain = float(best_score) - float(cand_score)
        if gain < float(min_gain):
            reasons.append(f"insufficient_gain:{gain:.4f}<{min_gain:.4f}")

    if term_tolerances:
        best_terms = best_eval.get("terms") or {}
        cand_terms = candidate_eval.get("terms") or {}
        for term, tol in term_tolerances.items():
            if term in best_terms and term in cand_terms:
                b_val = float(best_terms[term])
                c_val = float(cand_terms[term])
                if c_val - b_val > float(tol):
                    reasons.append(f"term_regression:{term}:{c_val - b_val:.4f}>{tol:.4f}")

    return (len(reasons) == 0), reasons


def _controls_summary(
    specs: Sequence[ControlSpec],
    current: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    return {
        s.name: {
            "now": current.get(s.name, s.init_val),
            "min": s.min_val,
            "max": s.max_val,
        }
        for s in specs
    }


def _terms_pair(
    best_eval: Dict[str, Any],
    cand_eval: Dict[str, Any],
) -> Dict[str, List[float]]:
    bt = best_eval.get("terms") or {}
    ct = cand_eval.get("terms") or {}
    out: Dict[str, List[float]] = {}
    for k in sorted(set(bt.keys()) | set(ct.keys())):
        bv = bt.get(k)
        cv = ct.get(k)
        if isinstance(bv, (int, float)) and isinstance(cv, (int, float)):
            out[k] = [float(bv), float(cv)]
    return out


def _append_jsonl(path: Optional[str], record: Dict[str, Any]) -> None:
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")


@dataclass
class LoopResult:
    """Final result returned by ``run_loop``."""

    best_controls: Dict[str, float]
    best_score: float
    best_eval: Dict[str, Any]
    baseline_score: float
    stop_reason: str
    turns_run: int
    accepted_turns: int
    non_accept_streak: int
    certified: bool
    certification: Optional[Dict[str, Any]]
    history: List[Dict[str, Any]]


def run_loop(
    *,
    specs: Sequence[ControlSpec],
    initial_controls: Dict[str, float],
    eval_fn: Callable[[Dict[str, float], str], Dict[str, Any]],
    llm_client: LLMClient,
    config: Optional[LoopConfig] = None,
    restore_fn: Optional[Callable[[Dict[str, float]], None]] = None,
    inspect_fn: Optional[Callable[[str, str, Optional[str], Dict[str, float]], Dict[str, Any]]] = None,
    certify_fn: Optional[Callable[[Dict[str, float]], Dict[str, Any]]] = None,
) -> LoopResult:
    """Run the outer iterative LLM + inner numeric search controller."""
    cfg = config or LoopConfig()
    spec_map = {s.name: s for s in specs}
    all_names = tuple(sorted(set(initial_controls.keys()) | set(spec_map.keys())))
    cache = EvalCache(names=all_names)

    best_controls = dict(initial_controls)
    for s in specs:
        best_controls[s.name] = s.clamp_and_snap(best_controls.get(s.name, s.init_val))

    if restore_fn is not None:
        restore_fn(dict(best_controls))

    baseline_eval, _ = cache.evaluate(best_controls, "T2", eval_fn)
    best_eval = dict(baseline_eval)
    best_score = float(best_eval.get("score", math.inf))
    baseline_score = best_score

    sensitivity = compute_sensitivity(
        specs,
        best_controls,
        eval_fn,
        tier="T0",
        metric_key=cfg.sensitivity_metric,
        cache=cache,
    )

    last_feedback = format_feedback(
        turn=0,
        decision="baseline",
        state_label="initial baseline",
        failures=best_eval.get("violations"),
        score_best=best_score,
        score_candidate=best_score,
        min_gain=cfg.min_gain,
        terms=_terms_pair(best_eval, best_eval),
        controls=_controls_summary(specs, best_controls),
        sensitivity=sensitivity,
        turns_left=cfg.max_turns,
    )

    recent_attempts: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    accepted_turns = 0
    non_accept_streak = 0
    stop_reason = "max_turns"
    turns_run = 0
    certification: Optional[Dict[str, Any]] = None
    finish_requested = False

    for turn in range(1, cfg.max_turns + 1):
        turns_run = turn
        turns_left = cfg.max_turns - turn
        prompt = build_stateless_prompt(
            controls=[s.name for s in specs],
            goals=list(llm_client.goals),
            feedback_json=last_feedback,
            recent_attempts=recent_attempts,
            step_enum=llm_client.step_enum,
            job_summary=cfg.job_summary,
        )

        llm_res = llm_client.decide(prompt)
        record: Dict[str, Any] = {
            "turn": turn,
            "mode": llm_res.mode,
            "model": llm_res.model,
            "raw_reply": llm_res.raw_reply,
            "tokens": llm_res.tokens,
            "latency_ms": llm_res.latency_ms,
            "repaired": llm_res.repaired,
            "ignored_tool_calls": llm_res.ignored_tool_calls,
            "op": llm_res.op,
            "score_best_before": best_score,
        }

        if not llm_res.ok or llm_res.op is None:
            non_accept_streak += 1
            if restore_fn is not None:
                restore_fn(dict(best_controls))
            record.update(
                {
                    "decision": "invalid_llm",
                    "error": llm_res.error,
                    "score_candidate": None,
                    "non_accept_streak": non_accept_streak,
                }
            )
            history.append(record)
            _append_jsonl(cfg.attempts_log_path, record)
            recent_attempts.append({"turn": turn, "op": None, "decision": "invalid_llm"})
            last_feedback = format_feedback(
                turn=turn,
                decision="rejected",
                state_label="best unchanged (invalid op)",
                failures=best_eval.get("violations"),
                score_best=best_score,
                score_candidate=best_score,
                min_gain=cfg.min_gain,
                terms=_terms_pair(best_eval, best_eval),
                controls=_controls_summary(specs, best_controls),
                sensitivity=sensitivity,
                turns_left=turns_left,
            )
            if non_accept_streak >= cfg.max_non_accepts:
                stop_reason = "no_progress"
                break
            continue

        op = llm_res.op
        op_name = op["op"]

        if op_name == "finish":
            finish_requested = True
            stop_reason = f"finish:{op['reason']}"
            record.update(
                {
                    "decision": "finish",
                    "score_candidate": best_score,
                    "non_accept_streak": non_accept_streak,
                }
            )
            history.append(record)
            _append_jsonl(cfg.attempts_log_path, record)
            break

        if op_name == "inspect":
            inspect_data: Dict[str, Any] = {}
            if inspect_fn is not None:
                inspect_data = inspect_fn(
                    op["check"], op["region"], op.get("morph"), dict(best_controls)
                )
            else:
                matches = [
                    v for v in best_eval.get("violations", [])
                    if isinstance(v, dict)
                    and v.get("check") == op["check"]
                    and v.get("region") == op["region"]
                    and (op.get("morph") is None or v.get("morph") == op.get("morph"))
                ]
                inspect_data = {"matches": matches[:3]}
            non_accept_streak += 1
            if restore_fn is not None:
                restore_fn(dict(best_controls))
            record.update(
                {
                    "decision": "inspect",
                    "inspect": inspect_data,
                    "score_candidate": best_score,
                    "non_accept_streak": non_accept_streak,
                }
            )
            history.append(record)
            _append_jsonl(cfg.attempts_log_path, record)
            recent_attempts.append({"turn": turn, "op": "inspect", "decision": "inspect"})
            last_feedback = format_feedback(
                turn=turn,
                decision="inspect",
                state_label="state unchanged",
                failures=inspect_data.get("matches") or best_eval.get("violations"),
                score_best=best_score,
                score_candidate=best_score,
                min_gain=cfg.min_gain,
                terms=_terms_pair(best_eval, best_eval),
                controls=_controls_summary(specs, best_controls),
                sensitivity=sensitivity,
                turns_left=turns_left,
            )
            if non_accept_streak >= cfg.max_non_accepts:
                stop_reason = "no_progress"
                break
            continue

        if op_name == "step_controls":
            cand_controls = dict(best_controls)
            for edit in op["edits"]:
                s = spec_map[edit["control"]]
                cand_controls[s.name] = s.clamp_and_snap(
                    cand_controls.get(s.name, s.init_val) + float(edit["step"]) * s.step
                )
            cand_eval, _ = cache.evaluate(cand_controls, "T0", eval_fn)
            if cand_eval.get("ok"):
                cand_eval, _ = cache.evaluate(cand_controls, "T1", eval_fn)
            if cand_eval.get("ok"):
                cand_eval, _ = cache.evaluate(cand_controls, "T2", eval_fn)
        elif op_name == "optimize":
            chosen_specs = [spec_map[c] for c in op["controls"]]
            effort = op.get("effort", "medium")
            max_evals = int(cfg.effort_evals.get(effort, 32))
            sr = pattern_search(
                chosen_specs,
                best_controls,
                eval_fn,
                max_evals=max_evals,
                t1_top_k=cfg.t1_top_k,
                run_t2=True,
                cache=cache,
            )
            cand_controls = sr.best_controls
            cand_eval = sr.best_eval
            record["search_cache"] = sr.cache_stats
            record["search_evals_used"] = sr.evals_used
        else:  # pragma: no cover - guarded by validator
            non_accept_streak += 1
            continue

        accepted, gate_reasons = evaluate_gate(
            baseline_eval,
            best_eval,
            cand_eval,
            min_gain=cfg.min_gain,
            term_tolerances=cfg.term_tolerances,
        )
        cand_score = float(cand_eval.get("score", math.inf)) if isinstance(cand_eval, dict) else math.inf

        if accepted:
            best_controls = dict(cand_controls)
            best_eval = dict(cand_eval)
            best_score = cand_score
            accepted_turns += 1
            non_accept_streak = 0
            decision_str = "accepted"
            state_label = f"accepted turn {turn}"
            sensitivity = compute_sensitivity(
                specs,
                best_controls,
                eval_fn,
                tier="T0",
                metric_key=cfg.sensitivity_metric,
                cache=cache,
            )
        else:
            non_accept_streak += 1
            if restore_fn is not None:
                restore_fn(dict(best_controls))
            decision_str = "rejected"
            state_label = f"best is still {accepted_turns} accepts"

        record.update(
            {
                "decision": decision_str,
                "gate_reasons": gate_reasons,
                "score_candidate": cand_score if math.isfinite(cand_score) else None,
                "score_best_after": best_score,
                "non_accept_streak": non_accept_streak,
            }
        )
        history.append(record)
        _append_jsonl(cfg.attempts_log_path, record)
        recent_attempts.append(
            {"turn": turn, "op": op_name, "decision": decision_str, "score": round(cand_score, 4) if math.isfinite(cand_score) else None}
        )

        last_feedback = format_feedback(
            turn=turn,
            decision=decision_str,
            state_label=state_label,
            failures=cand_eval.get("violations") if not accepted else best_eval.get("violations"),
            score_best=best_score,
            score_candidate=cand_score if math.isfinite(cand_score) else None,
            min_gain=cfg.min_gain,
            terms=_terms_pair(best_eval, cand_eval),
            controls=_controls_summary(specs, best_controls),
            sensitivity=sensitivity,
            turns_left=turns_left,
        )

        if non_accept_streak >= cfg.max_non_accepts:
            stop_reason = "no_progress"
            break

    certified = False
    if certify_fn is not None and (finish_requested or cfg.certify_on_exit):
        certification = certify_fn(dict(best_controls))
        certified = bool(isinstance(certification, dict) and certification.get("certified", False))

    return LoopResult(
        best_controls=dict(best_controls),
        best_score=best_score,
        best_eval=dict(best_eval),
        baseline_score=baseline_score,
        stop_reason=stop_reason,
        turns_run=turns_run,
        accepted_turns=accepted_turns,
        non_accept_streak=non_accept_streak,
        certified=certified,
        certification=certification,
        history=history,
    )
