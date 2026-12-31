#!/usr/bin/env python3
"""Outer iterative controller for ``tools/blender_check/``.

Implements Section 1.2, 1.4, and 1.5 of the Opus blender_check review:
  - ``max_turns=1..6`` outer LLM loop.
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
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .llm import (
    LLMClient,
    build_stateless_prompt,
    format_feedback,
    checker_category,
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
    """Pass the validated job's budgets as job_budgets to tighten operator caps.

    The first turn pays for baseline and initial probes. Each turn pays for
    its promotions and follow-up hints. max_work also counts model requests,
    inspections and certification. Callback deadlines are cooperative.
    """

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
    max_evals_per_turn: int = 64
    timeout_s: float = 300.0
    certification_reserve_s: float = 30.0
    max_work: Optional[int] = None
    job_budgets: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (1 <= int(self.max_turns) <= 6):
            raise ValueError(f"max_turns must be in 1..6, got {self.max_turns}")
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
        v
        for v in candidate_eval.get("violations", [])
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
            "step": s.step,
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
    status: str
    work: Dict[str, int]


class _Exhausted(RuntimeError):
    pass


class _Ledger:
    """One unit per uncached evaluation, model request, inspection or certification."""

    def __init__(self, cfg: LoopConfig, certify: bool):
        limits = cfg.job_budgets

        def cap(name, value, integer=True):
            job_value = limits.get(name, value)
            for n in (value, job_value):
                if (
                    type(n) not in (int, float)
                    or (integer and type(n) is not int)
                    or not math.isfinite(n)
                    or n <= 0
                ):
                    raise ValueError(f"Invalid budget {name}")
            return min(value, job_value)

        self.turns = cap("max_turns", cfg.max_turns)
        self.per_turn = cap("max_evals_per_turn", cfg.max_evals_per_turn)
        duration = cap("timeout_s", cfg.timeout_s, False)
        self.deadline = time.monotonic() + duration
        self.reserve = int(certify)
        if not math.isfinite(cfg.certification_reserve_s) or cfg.certification_reserve_s < 0:
            raise ValueError("Invalid certification reserve")
        self.search_deadline = self.deadline - self.reserve * min(duration / 4, cfg.certification_reserve_s)
        default_work = self.turns * (self.per_turn + 3) + self.reserve
        self.remaining = cap("max_work", cfg.max_work if cfg.max_work is not None else default_work)
        self.evals_left = self.per_turn
        self.counts = dict.fromkeys(("T0", "T1", "T2", "llm", "inspect", "certify"), 0)

    def check(self, certification=False):
        left = (self.deadline if certification else self.search_deadline) - time.monotonic()
        if left <= 0:
            raise _Exhausted("deadline")
        return left

    def charge(self, kind):
        cert = kind == "certify"
        left = self.check(cert)
        if self.remaining <= (0 if cert else self.reserve):
            raise _Exhausted("work_limit")
        if kind in ("T0", "T1", "T2"):
            if self.evals_left <= 0:
                raise _Exhausted("evaluation_limit")
            self.evals_left -= 1
        self.remaining -= 1
        self.counts[kind] += 1
        return left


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
    min_gain = max(cfg.min_gain, cfg.job_budgets.get("min_gain", cfg.min_gain))
    spec_map = {s.name: s for s in specs}
    all_names = tuple(sorted(set(initial_controls.keys()) | set(spec_map.keys())))
    cache = EvalCache(names=all_names)

    best_controls = dict(initial_controls)
    for s in specs:
        best_controls[s.name] = s.clamp_and_snap(best_controls.get(s.name, s.init_val))

    ledger = _Ledger(cfg, certify_fn is not None)
    # A caller may name its sole scalar objective. Multi-goal dispatch is unsupported.
    goals = tuple(llm_client.goals) if len(llm_client.goals) == 1 else ("overall",)
    client = replace(llm_client, goals=goals, before_request=lambda: ledger.charge("llm"))

    def evaluate(vector, tier):
        ledger.charge(tier)
        result = eval_fn(vector, tier)
        ledger.check()
        return result

    def restore():
        if restore_fn is not None:
            ledger.check()
            restore_fn(dict(best_controls))
            ledger.check()

    def hints(effort_left):
        # Leave room for a decision, a repair and a complete step on the first turn.
        cost = 1 + 2 * len(specs)
        if min(ledger.evals_left, effort_left) < cost + 3 or ledger.remaining - ledger.reserve < cost + 5:
            return {}
        result = compute_sensitivity(
            specs, best_controls, evaluate, tier="T0", metric_key=cfg.sensitivity_metric, cache=cache
        )
        restore()
        return result

    history = []
    record = {}
    accepted_turns = non_accept_streak = turns_run = 0
    stop_reason = "max_turns"
    certification = None
    certified = finish_requested = False
    baseline_score = best_score = math.inf
    best_eval = {}
    ready = False
    try:
        restore()
        baseline_eval, _ = cache.evaluate(best_controls, "T2", evaluate)
        best_eval = dict(baseline_eval)
        baseline_score = best_score = float(best_eval.get("score", math.inf))
        observed = best_eval.get("violations", [])
        client.checks = tuple(dict.fromkeys([*client.checks, *(checker_category(v) for v in observed)]))
        client.regions = tuple(
            dict.fromkeys([*client.regions, *(v["region"] for v in observed if v.get("region"))])
        )
        ready = True
        sensitivity = hints(min(cfg.effort_evals.values(), default=16) - 1)
        last_feedback = format_feedback(
            turn=0,
            decision="baseline",
            state_label="initial baseline",
            failures=best_eval.get("violations"),
            score_best=best_score,
            score_candidate=best_score,
            min_gain=min_gain,
            terms=_terms_pair(best_eval, best_eval),
            controls=_controls_summary(specs, best_controls),
            sensitivity=sensitivity,
            turns_left=ledger.turns,
        )
        for turn in range(1, ledger.turns + 1):
            if turn > 1:
                ledger.evals_left = ledger.per_turn
            turns_left = ledger.turns - turn
            prompt = build_stateless_prompt(
                controls=list(spec_map),
                goals=goals,
                feedback_json=last_feedback,
                recent_attempts=[
                    {k: row[k] for k in ("turn", "op", "decision", "gate_reasons") if k in row}
                    for row in history[-3:]
                ],
                step_enum=client.step_enum,
                job_summary=cfg.job_summary,
            )
            turns_run = turn
            record = {"turn": turn, "score_best_before": best_score}
            reply = client.decide(prompt)
            ledger.check()
            op = reply.op if reply.ok else None
            name = op["op"] if op else None
            record = {
                "turn": turn,
                "mode": reply.mode,
                "model": reply.model,
                "raw_reply": reply.raw_reply,
                "tokens": reply.tokens,
                "latency_ms": reply.latency_ms,
                "repaired": reply.repaired,
                "ignored_tool_calls": reply.ignored_tool_calls,
                "op": op,
                "score_best_before": best_score,
            }
            pre_eval = best_eval
            trial = best_eval
            trial_controls = dict(best_controls)
            failures = best_eval.get("violations", [])
            reasons = []
            edits = []
            effort = ledger.per_turn
            if name == "finish":
                finish_requested = op["reason"] != "needs_human"
                stop_reason = "finish:" + op["reason"]
                decision = "finish" if finish_requested else "needs_human"
            elif name == "inspect":
                ledger.charge("inspect")
                if inspect_fn is not None:
                    data = inspect_fn(op["check"], op["region"], op.get("morph"), dict(best_controls))
                    ledger.check()
                else:
                    matches = [
                        v
                        for v in failures
                        if checker_category(v) == op["check"]
                        and v.get("region") == op["region"]
                        and (op.get("morph") is None or v.get("morph") == op["morph"])
                    ]
                    data = {"matches": matches[:3]}
                record["inspect"] = data
                failures = data.get("matches") or failures
                decision = "inspect"
            elif name is None:
                decision = "invalid_llm"
                record["error"] = reply.error
                reasons = [(reply.error or {}).get("code", "invalid_llm")]
                trial = {}
            else:
                if name == "step_controls":
                    for edit in op["edits"]:
                        spec = spec_map[edit["control"]]
                        trial_controls[spec.name] = spec.clamp_and_snap(
                            best_controls[spec.name] + edit["step"] * spec.step
                        )
                    for tier in ("T0", "T1", "T2"):
                        trial, _ = cache.evaluate(trial_controls, tier, evaluate)
                        if trial.get("ok") is not True:
                            trial = dict(trial, ok=False)
                            break
                else:
                    effort = cfg.effort_evals.get(op.get("effort", "medium"), 32)
                    used = ledger.per_turn - ledger.evals_left
                    available = min(effort - used, ledger.evals_left, ledger.remaining - ledger.reserve)
                    if available < 3:
                        raise _Exhausted("evaluation_limit")
                    top_k = min(max(1, cfg.t1_top_k), (available - 1) // 2)
                    before = ledger.evals_left
                    search = pattern_search(
                        [spec_map[c] for c in op["controls"]],
                        best_controls,
                        evaluate,
                        max_evals=available - top_k - 1,
                        t1_top_k=top_k,
                        run_t2=True,
                        cache=cache,
                    )
                    trial_controls = search.best_controls
                    trial = search.t2_eval or {"ok": False}
                    if trial.get("ok") is not True:
                        trial = dict(trial, ok=False)
                    record.update(
                        search_cache=search.cache_stats, search_evals_used=before - ledger.evals_left
                    )

                accepted, reasons = evaluate_gate(
                    baseline_eval,
                    best_eval,
                    trial,
                    min_gain=min_gain,
                    term_tolerances=cfg.term_tolerances,
                )
                failures = trial.get("violations")
                requested = {e["control"]: e["step"] for e in op.get("edits", [])}
                for key in op.get("controls", requested):
                    edits.append(
                        {
                            "control": key,
                            "step": spec_map[key].step,
                            "steps": requested.get(key),
                            "pre": best_controls[key],
                            "trial": trial_controls[key],
                            "retained": trial_controls[key] if accepted else best_controls[key],
                        }
                    )
                if accepted:
                    best_controls = dict(trial_controls)
                    best_eval = dict(trial)
                    best_score = float(trial["score"])
                    accepted_turns += 1
                    decision = "accepted"
                    record["checkpoint"] = {"controls": dict(best_controls), "certified": False}
                else:
                    decision = "rejected"

            if decision == "accepted":
                non_accept_streak = 0
            elif name != "finish":
                non_accept_streak += 1
            score = trial.get("score")
            if not isinstance(score, (int, float)) or not math.isfinite(score):
                score = None
            codes = [reason.split(":")[0] for reason in reasons]
            record.update(
                decision=decision,
                gate_reasons=reasons,
                rejection_codes=codes,
                edits=edits,
                score_candidate=score,
                score_best_after=best_score,
                non_accept_streak=non_accept_streak,
                work=dict(ledger.counts),
            )
            history.append(record)
            _append_jsonl(cfg.attempts_log_path, record)
            if name == "finish":
                break
            if name is not None:
                restore()
            if non_accept_streak >= cfg.max_non_accepts:
                stop_reason = "no_progress"
                break
            if not turns_left:
                break
            if decision == "accepted":
                sensitivity = hints(effort - (ledger.per_turn - ledger.evals_left))
            last_feedback = format_feedback(
                turn=turn,
                decision=decision,
                state_label="retained best",
                failures=failures,
                score_best=record["score_best_before"],
                score_candidate=score,
                retained=best_score,
                min_gain=min_gain,
                terms=_terms_pair(pre_eval, trial),
                controls=_controls_summary(specs, best_controls),
                sensitivity=sensitivity,
                turns_left=turns_left,
                edits=edits,
                rejection_codes=codes,
            )
    except _Exhausted as exc:
        stop_reason = str(exc)
        if turns_run > len(history):
            record.update(
                decision="interrupted",
                rejection_codes=[stop_reason],
                score_best_after=best_score,
                work=dict(ledger.counts),
            )
            history.append(record)
            _append_jsonl(cfg.attempts_log_path, record)
        if restore_fn is not None and time.monotonic() < ledger.search_deadline:
            restore_fn(dict(best_controls))
    except Exception:
        if restore_fn is not None and time.monotonic() < ledger.search_deadline:
            restore_fn(dict(best_controls))
        raise

    handoff = stop_reason == "finish:needs_human"
    if ready and not handoff and certify_fn is not None and (finish_requested or cfg.certify_on_exit):
        try:
            ledger.charge("certify")
            if restore_fn is not None:
                restore_fn(dict(best_controls))
                ledger.check(True)
            certification = certify_fn(dict(best_controls))
            ledger.check(True)
            certified = isinstance(certification, dict) and certification.get("certified") is True
        except _Exhausted as exc:
            stop_reason = str(exc)
            certification = {"certified": False, "reason": stop_reason}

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
        work=ledger.counts,
        status="needs_human" if handoff else ("certified" if certified else "uncertified"),
    )
