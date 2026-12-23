"""Pure-stdlib paired ABBA statistics for strix-bench-web (zero NumPy).

Implements Student-t critical values (exact lookup table for df=1..30 at alpha=0.05,
analytic closed forms for df=1..2, and 4-term Cornish-Fisher asymptotic expansion for
large df or arbitrary alpha), ABBA pair scheduling, paired t-test over log-ratios,
95% confidence intervals, and four-way verdicts (faster|slower|noise|insufficient).
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Sequence

MIN_PAIRS = 3
RECOMMENDED_PAIRS = 6

# Two-sided Student-t critical values t_{1 - alpha/2, df} for alpha = 0.05 (95% CI).
_T95_TABLE: dict[int, float] = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
    7: 2.3646242510,
    8: 2.3060041350,
    9: 2.2621571627,
    10: 2.2281388520,
    11: 2.2009851601,
    12: 2.1788128297,
    13: 2.1603686565,
    14: 2.1447866879,
    15: 2.1314495456,
    16: 2.1199052992,
    17: 2.1098155778,
    18: 2.1009220402,
    19: 2.0930240544,
    20: 2.0859634473,
    21: 2.0796138447,
    22: 2.0738730679,
    23: 2.0686576104,
    24: 2.0638985616,
    25: 2.0595385528,
    26: 2.0555294386,
    27: 2.0518305165,
    28: 2.0484071418,
    29: 2.0452296421,
    30: 2.0422724563,
}

_NORMAL = statistics.NormalDist(0.0, 1.0)


def t_quantile(df: int, alpha: float = 0.05) -> float:
    """Two-sided Student-t critical value t_{1 - alpha/2, df}.

    Uses an exact table for df=1..30 at alpha=0.05, exact closed-form formulas for
    df=1 and df=2 at any alpha, and a 4-term Cornish-Fisher asymptotic expansion
    otherwise.
    """
    if isinstance(df, bool) or not isinstance(df, int) or df < 1:
        raise ValueError(f"df must be a positive integer, got {df!r}")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")

    if abs(alpha - 0.05) < 1e-12 and df in _T95_TABLE:
        return _T95_TABLE[df]

    if df == 1:
        return math.tan(math.pi * (0.5 - alpha / 2.0))
    if df == 2:
        return (1.0 - alpha) * math.sqrt(2.0) / math.sqrt(alpha * (2.0 - alpha))

    # 4-term Cornish-Fisher expansion of the Student-t quantile in terms of z = Phi^{-1}(1 - alpha/2).
    z = _NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z2 = z * z
    z3 = z2 * z
    z5 = z3 * z2
    z7 = z5 * z2
    z9 = z7 * z2
    v = float(df)
    g1 = (z3 + z) / 4.0
    g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0
    g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0
    g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z) / 92160.0
    return z + g1 / v + g2 / (v * v) + g3 / (v * v * v) + g4 / (v * v * v * v)


def abba_order(n_pairs: int, arm_a: str = "A", arm_b: str = "B") -> list[str]:
    """Return the interleaved ABBA execution schedule for ``n_pairs`` paired blocks.

    Even-indexed pairs run (A, B); odd-indexed pairs run (B, A) to cancel linear
    thermal or clock drift across consecutive pairs.
    """
    if isinstance(n_pairs, bool) or not isinstance(n_pairs, int) or n_pairs < 0:
        raise ValueError(f"n_pairs must be a non-negative integer, got {n_pairs!r}")
    schedule: list[str] = []
    for pair_idx in range(n_pairs):
        if pair_idx % 2 == 0:
            schedule.extend((arm_a, arm_b))
        else:
            schedule.extend((arm_b, arm_a))
    return schedule


def _is_positive_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    )


def paired_log_ratio_test(
    a_values: Sequence[float | None],
    b_values: Sequence[float | None],
    *,
    higher_is_better: bool = True,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired Student-t test on log-ratios ln(B_i / A_i) with CI95 and verdict.

    Returns a JSON-serializable summary dict:
      - ``verdict``: ``"faster"`` | ``"slower"`` | ``"noise"`` | ``"insufficient"``
      - ``n_pairs``: count of valid positive finite pairs
      - ``ratio``: geometric mean of B_i / A_i (or None when n_pairs == 0)
      - ``pct_change``: (ratio - 1) * 100 (or None when n_pairs == 0)
      - ``ci95_ratio``: [lo, hi] ratio CI (or None when n_pairs < MIN_PAIRS)
      - ``ci95_pct``: [lo_pct, hi_pct] percent-change CI (or None when n_pairs < MIN_PAIRS)
      - ``low_power``: True when n_pairs < RECOMMENDED_PAIRS (6)
    """
    if len(a_values) != len(b_values):
        raise ValueError(
            f"a_values and b_values must have the same length ({len(a_values)} != {len(b_values)})"
        )
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")

    log_ratios: list[float] = []
    for a_val, b_val in zip(a_values, b_values):
        if _is_positive_finite(a_val) and _is_positive_finite(b_val):
            log_ratios.append(math.log(float(b_val) / float(a_val)))

    n = len(log_ratios)
    if n == 0:
        return {
            "n_pairs": 0,
            "min_pairs": MIN_PAIRS,
            "recommended_pairs": RECOMMENDED_PAIRS,
            "higher_is_better": higher_is_better,
            "alpha": alpha,
            "ratio": None,
            "pct_change": None,
            "log_mean": None,
            "log_sd": None,
            "log_se": None,
            "t_crit": None,
            "t_stat": None,
            "ci95_ratio": None,
            "ci95_pct": None,
            "verdict": "insufficient",
            "low_power": True,
        }

    log_mean = math.fsum(log_ratios) / n
    ratio = math.exp(log_mean)
    pct_change = (ratio - 1.0) * 100.0

    if n < MIN_PAIRS:
        log_sd: float | None = None
        log_se: float | None = None
        if n >= 2:
            ss = math.fsum((d - log_mean) ** 2 for d in log_ratios)
            log_sd = math.sqrt(ss / (n - 1))
            log_se = log_sd / math.sqrt(n)
        return {
            "n_pairs": n,
            "min_pairs": MIN_PAIRS,
            "recommended_pairs": RECOMMENDED_PAIRS,
            "higher_is_better": higher_is_better,
            "alpha": alpha,
            "ratio": ratio,
            "pct_change": pct_change,
            "log_mean": log_mean,
            "log_sd": log_sd,
            "log_se": log_se,
            "t_crit": None,
            "t_stat": None,
            "ci95_ratio": None,
            "ci95_pct": None,
            "verdict": "insufficient",
            "low_power": True,
        }

    ss = math.fsum((d - log_mean) ** 2 for d in log_ratios)
    log_sd = math.sqrt(ss / (n - 1))
    log_se = log_sd / math.sqrt(n)
    t_crit = t_quantile(n - 1, alpha)
    margin = t_crit * log_se
    ci_lo_log = log_mean - margin
    ci_hi_log = log_mean + margin
    ci_lo_ratio = math.exp(ci_lo_log)
    ci_hi_ratio = math.exp(ci_hi_log)

    if log_se > 0.0:
        t_stat: float | None = log_mean / log_se
    elif log_mean == 0.0:
        t_stat = 0.0
    else:
        t_stat = None

    if ci_lo_log > 0.0:
        verdict = "faster" if higher_is_better else "slower"
    elif ci_hi_log < 0.0:
        verdict = "slower" if higher_is_better else "faster"
    else:
        verdict = "noise"

    return {
        "n_pairs": n,
        "min_pairs": MIN_PAIRS,
        "recommended_pairs": RECOMMENDED_PAIRS,
        "higher_is_better": higher_is_better,
        "alpha": alpha,
        "ratio": ratio,
        "pct_change": pct_change,
        "log_mean": log_mean,
        "log_sd": log_sd,
        "log_se": log_se,
        "t_crit": t_crit,
        "t_stat": t_stat,
        "ci95_ratio": [ci_lo_ratio, ci_hi_ratio],
        "ci95_pct": [(ci_lo_ratio - 1.0) * 100.0, (ci_hi_ratio - 1.0) * 100.0],
        "verdict": verdict,
        "low_power": n < RECOMMENDED_PAIRS,
    }
