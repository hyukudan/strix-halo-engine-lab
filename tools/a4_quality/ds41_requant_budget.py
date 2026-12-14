#!/usr/bin/env python3
"""Error budget of the DS41 W4A4 expert body (core/iu4a4_rot.hpp numerics), CPU only, numpy only.

DS41 stores its routed experts as IQ2_XXS (gate / up) and Q2_K (down). The W4A4 body re-quantises those stored weights
into the rotated 4-bit image (fwht128, one FP32 step per output and 128 inputs), so, unlike a checkpoint whose weights are
already the W4 image, the weight side adds its own error on top of the activation side. This script measures both on
synthetic experts of the stored formats (the real IQ2_XXS grid of include/strix/ggml_iq2_xxs_grid.inc, a Q2_K-like affine
2-bit form per 16) and heavy-tailed rows (Student-t(4) times a gain, sink tokens), against the FP product with the
stored weights:

  * rotated weight re-quantisation error per rule: amax (v1), mse_clip (v2), mse_s16 (v3), and finer weight groups;
  * expert output error y = down(swiglu_clamped(gate x, up x)) of the incumbent A8 form and of W4A4, split into the
    weight-only and activation-only parts, per projection, with natural and massive (2 channels x 40) down inputs;
  * the effect of the integer relative activation scales (u, kUMax = 255) against FP32 per-group scales.

usage: ds41_requant_budget.py [--hidden 1024] [--inter 512] [--tokens 256] [--seed 7]
The widths are scaled down from 5120 / 2304 (multiples of 128) so the IQ2_XXS grid search stays fast; the relative
errors do not depend on the width. Synthetic data: the ranking holds, the end metric needs the gate.
"""
from __future__ import annotations

import argparse
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIMIT = 10.0  # DS41 swiglu_limit


def iq2_grid() -> np.ndarray:
    text = (ROOT / "include" / "strix" / "ggml_iq2_xxs_grid.inc").read_text()
    words = [int(w, 16) for w in re.findall(r"0x[0-9a-fA-F]{16}", text)]
    assert len(words) == 256, "IQ2_XXS grid"
    return np.array([[(w >> (8 * j)) & 255 for j in range(8)] for w in words], dtype=np.float64)


def hadamard128() -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


H128 = hadamard128()


def rot(x: np.ndarray) -> np.ndarray:
    s = x.shape
    return (x.reshape(*s[:-1], -1, 128) @ H128).reshape(s)


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ---------------------------------------------------------------- stored formats (synthetic)
def to_iq2xxs(w: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Per 32 a least-squares scale, per 8 the nearest grid magnitude vector, free signs (the sign parity is ignored)."""
    rows, k = w.shape
    a = np.abs(w.reshape(rows, k // 32, 4, 8))
    sign = np.where(w.reshape(rows, k // 32, 4, 8) < 0, -1.0, 1.0)
    amax = a.max(axis=(2, 3), keepdims=True) + 1e-30
    best = rec_best = None
    for ratio in np.linspace(0.6, 1.4, 17):
        q = a / (amax * ratio / 43.0)
        mag = grid[((q[..., None, :] - grid[None, None, None]) ** 2).sum(-1).argmin(-1)]
        s = (a * mag).sum(axis=(2, 3), keepdims=True) / (mag * mag).sum(axis=(2, 3), keepdims=True)
        err = ((a - s * mag) ** 2).sum(axis=(2, 3), keepdims=True)
        if best is None:
            best, rec_best = err, s * mag
        else:
            m = err < best
            best, rec_best = np.where(m, err, best), np.where(m, s * mag, rec_best)
    return (sign * rec_best).reshape(rows, k)


def to_q2k(w: np.ndarray) -> np.ndarray:
    rows, k = w.shape
    g = w.reshape(rows, k // 16, 16)
    lo = np.minimum(g.min(-1, keepdims=True), 0.0)
    sc = (g.max(-1, keepdims=True) - lo) / 3.0 + 1e-30
    return (np.clip(np.rint((g - lo) / sc), 0, 3) * sc + lo).reshape(rows, k)


# ---------------------------------------------------------------- the body's rules
def code(v, step, lo=-7):
    return np.clip(np.rint(v / step), lo, 7)


def w4_image(w: np.ndarray, rule: str = "mse_clip", group: int = 128) -> np.ndarray:
    """Dequantised rotated weight image (rotated basis) under iu4a4_rot's weight rules."""
    r = rot(w)
    v = r.reshape(*r.shape[:-1], -1, group)
    amax = np.abs(v).max(-1, keepdims=True)
    safe = lambda s: np.where(s > 0, s, 1.0)  # noqa: E731  (a4_step_f / a4s16_step_f: 1 for a zero block)
    lo = -8 if rule == "mse_s16" else -7
    cands = [safe(amax / 7)]
    if rule != "amax":
        cands = []
        for c in range(21):
            clipped = amax * (1.0 - 0.02 * c)
            cands.append(safe(clipped / 7))
            if rule == "mse_s16":
                cands += [safe(clipped / 8), -safe(clipped / 8)]
    best = step = None
    for s in cands:
        e = ((v - s * code(v, s, lo)) ** 2).sum(-1, keepdims=True)
        if best is None:
            best, step = e, s
        else:
            m = e < best
            best, step = np.where(m, e, best), np.where(m, s, step)
    return (code(v, step, lo) * step).reshape(r.shape)


def a4_rows(x: np.ndarray, integer_u: bool = True) -> np.ndarray:
    """Rotated A4 rows: groups of 32, integer relative scales u = ceil(amax_g / (7 base)) in [1, 255] (quantise_row), or
    FP32 per-group steps amax_g / 7."""
    y = rot(x)
    v = y.reshape(y.shape[0], -1, 32)
    ag = np.abs(v).max(-1, keepdims=True)
    if integer_u:
        base = np.abs(y).max(-1, keepdims=True)[..., None] / (7 * 255)
        base = np.where(base > 0, base, 1e-30)
        step = base * np.clip(np.ceil(ag / (7 * base)), 1, 255)
    else:
        step = np.where(ag > 0, ag / 7, 1.0)
    return (code(v, step) * step).reshape(y.shape)


def a8_rows(x: np.ndarray) -> np.ndarray:
    v = x.reshape(x.shape[0], -1, 32)
    s = np.abs(v).max(-1, keepdims=True) / 127 + 1e-30
    return (np.clip(np.rint(v / s), -127, 127) * s).reshape(x.shape)


def swiglu(g, u):
    g = np.minimum(g, LIMIT)
    u = np.clip(u, -LIMIT, LIMIT)
    return g / (1 + np.exp(-g)) * u


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    assert a.hidden % 256 == 0 and a.inter % 256 == 0
    rng = np.random.default_rng(a.seed)
    grid = iq2_grid()
    H, I, T = a.hidden, a.inter, a.tokens
    gain = np.abs(rng.normal(1, 0.3, H))
    gain[rng.choice(H, 4, replace=False)] *= 8
    x = rng.standard_t(4, (T, H))
    x = x / np.sqrt((x ** 2).mean(-1, keepdims=True)) * gain
    x[rng.choice(T, max(1, T // 64), replace=False), rng.integers(0, H)] *= 30
    row_gain = lambda n: np.exp(rng.normal(0, 0.25, (n, 1)))  # noqa: E731
    Wg = to_iq2xxs(rng.normal(0, 1 / np.sqrt(H), (I, H)) * row_gain(I), grid)
    Wu = to_iq2xxs(rng.normal(0, 1 / np.sqrt(H), (I, H)) * row_gain(I), grid)
    Wd = to_q2k(rng.normal(0, 1 / np.sqrt(I), (H, I)) * row_gain(H))
    xa8 = a8_rows(x)  # the body's input rows are the incumbent's A8 image of the normed row
    h_ref = swiglu(x @ Wg.T, x @ Wu.T)
    massive = rng.choice(I, 2, replace=False)

    print(f"# hidden {H} inter {I} tokens {T} (synthetic IQ2_XXS gate/up, Q2_K down)")
    print("rotated weight re-quantisation, relative error (gate | down):")
    for rule in ("amax", "mse_clip", "mse_s16"):
        print(f"  {rule:9s} g128   {rel(w4_image(Wg, rule), rot(Wg)):.4f} | {rel(w4_image(Wd, rule), rot(Wd)):.4f}")
    for group in (64, 32):
        print(f"  mse_clip  g{group:<4d}  {rel(w4_image(Wg, 'mse_clip', group), rot(Wg)):.4f} | "
              f"{rel(w4_image(Wd, 'mse_clip', group), rot(Wd)):.4f}   (not a kernel form: weight steps are per 128)")

    def run(imgs, act_up, act_dn, scale):
        hr = h_ref.copy()
        if scale:
            hr[:, massive] *= scale
        y_ref = hr @ Wd.T
        gi, ui, di = imgs
        xr = {"a8": rot(xa8), "a4": a4_rows(xa8), "a4fp": a4_rows(xa8, False)}[act_up]
        h = swiglu(xr @ (gi if gi is not None else rot(Wg)).T, xr @ (ui if ui is not None else rot(Wu)).T)
        if scale:
            h[:, massive] *= scale
        hr2 = {"a8": rot(a8_rows(h)), "a4": a4_rows(h), "a4fp": a4_rows(h, False)}[act_dn]
        return rel(hr2 @ (di if di is not None else rot(Wd)).T, y_ref)

    stored = (None, None, None)
    for scenario, scale in (("natural", None), ("massive x40", 40.0)):
        v2 = tuple(w4_image(w, "mse_clip") for w in (Wg, Wu, Wd))
        v3 = tuple(w4_image(w, "mse_s16") for w in (Wg, Wu, Wd))
        full = run(v2, "a4", "a4", scale)
        rows = [
            ("A8 incumbent (stored weights, A8 rows)", run(stored, "a8", "a8", scale)),
            ("W4A4 mse_clip (the body today)", full),
            ("  weights only (A8 rows)", run(v2, "a8", "a8", scale)),
            ("    gate/up weights only", run((v2[0], v2[1], None), "a8", "a8", scale)),
            ("    down weights only", run((None, None, v2[2]), "a8", "a8", scale)),
            ("  activations only (stored weights)", run(stored, "a4", "a4", scale)),
            ("    gate/up rows only", run(stored, "a4", "a8", scale)),
            ("    down rows only", run(stored, "a8", "a4", scale)),
            ("W4A4, FP32 group scales instead of integer u", run(v2, "a4fp", "a4fp", scale)),
            ("W4A4 mse_s16 (STRIX_DS41_W4A4_WEIGHT=mse_s16)", run(v3, "a4", "a4", scale)),
            ("gate/up W4A4 mse_clip, down stored + A8", run((v2[0], v2[1], None), "a4", "a8", scale)),
            ("gate/up W4A4 mse_s16, down stored + A8", run((v3[0], v3[1], None), "a4", "a8", scale)),
        ]
        print(f"expert output, relative error / error power vs the body today ({scenario} down input):")
        for name, e in rows:
            print(f"  {name:48s} {e:.4f}  {e * e / (full * full):6.3f}")


if __name__ == "__main__":
    main()
