#!/usr/bin/env python3
"""CPU tests of tools/ds41_k2k1_plan.py: the K2 / K1 knapsack (exact greedy, protected layers, w2 priority, budget
edges, the DS41 totals) and the mixed pack builder on two tiny synthetic packs."""
from __future__ import annotations

import importlib.util
import json
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ds41_k2k1_plan", ROOT / "tools" / "ds41_k2k1_plan.py")
plan_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan_mod)

GIB = float(1 << 30)


def check(cond: bool, what: str) -> None:
    if not cond:
        raise AssertionError(what)


def write_hist(path: Path, cells) -> None:
    path.write_text(json.dumps({"format": "strix-route-hist/v1", "calls": 1, "rows": 1, "cells": cells}))


def test_ds41_totals() -> None:
    s = plan_mod.Shape(40, 384, 5120, 2304)
    all_k1 = 40 * 384 * 3 * s.matrix_bytes(1) / GIB
    all_k2 = 40 * 384 * 3 * s.matrix_bytes(2) / GIB
    check(abs(all_k1 - 63.92) < 0.02 and abs(all_k2 - 127.2) < 0.05, f"DS41 totals {all_k1:.3f} / {all_k2:.3f} GiB")
    check(3 * (s.tile_bytes(2) + s.vector_bytes()) == 8891904 and 3 * (s.tile_bytes(1) + s.vector_bytes()) == 4468224,
          "bytes per expert K2 / K1")
    p = plan_mod.plan(s, int(102.1 * GIB), {}, {}, {0, 39}, 2.0, 0.067, 0.2656, 1e-3)
    frac = p["matrices_k2"] / p["matrices"]
    check(p["bytes"] <= 102.1 * GIB and abs(frac - 0.603) < 0.01, f"102.1 GiB: K2 fraction {frac:.4f}")
    check(abs(p["bpw"] - 1.613) < 0.01, f"102.1 GiB: {p['bpw']:.4f} bpw")
    # without a histogram every w2 outranks every w1 / w3 (priority 2): w2 is all K2 before any w1 / w3 is
    check(p["k2_by_role"]["w2"] == 40 * 384, "w2 first")
    rtx = plan_mod.plan(s, int(86.0 * GIB), {}, {}, {0, 39}, 2.0, 0.067, 0.2656, 1e-3)
    check(rtx["bytes"] <= 86.0 * GIB and rtx["matrices_k2"] < p["matrices_k2"], "86 GiB plan")


def test_small_greedy(tmp: Path) -> None:
    s = plan_mod.Shape(4, 8, 256, 128)
    step = s.matrix_bytes(2) - s.matrix_bytes(1)
    base = 4 * 8 * 3 * s.matrix_bytes(1)
    cells = [[l, e, 10, float((l * 8 + e) % 5 + 1), 1.0] for l in range(4) for e in range(8)]
    write_hist(tmp / "h.json", cells)
    mass = plan_mod.load_hist(str(tmp / "h.json"), s, "mass")
    protected = {0, 3}
    extra = 7
    budget = base + (2 * 8 * 3 + extra) * step  # the protected layers plus 7 upgrades
    p = plan_mod.plan(s, budget, mass, {}, protected, 2.0, 0.067, 0.2656, 0.0)
    for l in protected:
        check(all(b == 2 for e in p["bits"][l] for b in e), f"layer {l} protected")
    check(p["matrices_k2"] == 2 * 8 * 3 + extra and p["bytes"] <= budget < p["bytes"] + step, "budget filled exactly")
    # the upgraded unprotected matrices are the largest gains: mass x (2 for w2)
    gains = sorted(((mass[(l, e)] * (2.0 if r == 2 else 1.0), r == 2) for l in (1, 2) for e in range(8) for r in range(3)), reverse=True)
    chosen = sorted((mass[(l, e)] * (2.0 if r == 2 else 1.0) for l in (1, 2) for e in range(8) for r in range(3)
                     if p["bits"][l][e][r] == 2), reverse=True)
    check(chosen == [g for g, _ in gains[:extra]], f"greedy picks the largest gains: {chosen}")
    check(p["objective"] < p["objective_all_k1"] if p["objective_all_k1"] else True, "objective")
    try:
        plan_mod.plan(s, base - 1, mass, {}, set(), 2.0, 0.067, 0.2656, 0.0)
        raise AssertionError("budget below all-K1 accepted")
    except SystemExit:
        pass
    try:
        plan_mod.plan(s, base + step, mass, {}, {0}, 2.0, 0.067, 0.2656, 0.0)
        raise AssertionError("protected layer above budget accepted")
    except SystemExit:
        pass
    # moments: a large w1 trace outranks w2 priority
    mom = tmp / "m.json"
    w1 = [[l, e, "w1", 1000.0 if (l, e) == (1, 0) else 1.0] for l in range(4) for e in range(8)]  # absent cells: role mean
    mom.write_text(json.dumps({"format": "strix-k2k1-moments/v1", "cells": w1}))
    p2 = plan_mod.plan(s, base + step, {}, plan_mod.load_moments(str(mom)), set(), 2.0, 0.067, 0.2656, 0.0)
    check(p2["bits"][1][0][0] == 2 and p2["matrices_k2"] == 1, "moments decide")


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header, data, off = {}, b"", 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        data += raw
        off += len(raw)
    text = json.dumps(header)
    text += " " * ((8 - len(text) % 8) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(text)) + text.encode() + data)


def read_safetensors(path: Path) -> dict[str, tuple[list[int], bytes]]:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    return {k: (v["shape"], raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]) for k, v in header.items()}


def test_build(tmp: Path) -> None:
    layers, experts, H, I = 2, 3, 32, 16
    for k, root in ((2, tmp / "k2"), (1, tmp / "k1")):
        for l in range(layers):
            t = {}
            for e in range(experts):
                for ri, role in enumerate(plan_mod.ROLES):
                    i, o = (H, I) if ri < 2 else (I, H)
                    base = plan_mod.tensor_name(l, e, role)
                    fill = bytes([(k * 64 + l * 16 + e * 4 + ri) & 255])
                    t[base + ".trellis"] = ("I16", [i // 16, o // 16, 16 * k], fill * (i * o * k // 8))
                    t[base + ".suh"] = ("F16", [i], fill * (2 * i))
                    t[base + ".svh"] = ("F16", [o], fill * (2 * o))
                    t[base + ".mul1"] = ("I32", [], bytes([0x2D, 0xD1, 0xDC, 0x83]))
            # layer 0 of the K1 pack in the root (Pack's fallback layout), the rest under L<l>
            write_safetensors((root / f"L{l}" if (k == 2 or l > 0) else root) / f"x.L{l}.safetensors", t)
    bits = [[[2, 1, 2], [1, 1, 1], [2, 2, 2]], [[1, 2, 1], [2, 1, 1], [1, 1, 2]]]
    p = {"shape": {"layers": layers, "experts": experts, "hidden": H, "inter": I}, "bits": bits}
    plan_mod.build(p, tmp / "out", tmp / "k2", tmp / "k1", chunk=7)
    for l in range(layers):
        got = read_safetensors(tmp / "out" / f"L{l}" / f"k21.L{l}.safetensors")
        check(len(got) == experts * 3 * 4, "tensor count")
        for e in range(experts):
            for ri, role in enumerate(plan_mod.ROLES):
                k = bits[l][e][ri]
                shape, raw = got[plan_mod.tensor_name(l, e, role) + ".trellis"]
                check(shape[-1] == 16 * k and raw[0] == (k * 64 + l * 16 + e * 4 + ri) & 255, f"L{l} e{e} {role} from K{k}")
                check(got[plan_mod.tensor_name(l, e, role) + ".mul1"][1] == bytes([0x2D, 0xD1, 0xDC, 0x83]), "mul1 marker")


def main() -> int:
    test_ds41_totals()
    with tempfile.TemporaryDirectory() as d:
        test_small_greedy(Path(d))
        test_build(Path(d))
    print("ds41_k2k1_plan tests: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
