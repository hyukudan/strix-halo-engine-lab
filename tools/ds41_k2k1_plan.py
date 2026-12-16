#!/usr/bin/env python3
"""K2 / K1 allocation of the deepseek41 routed experts under a byte budget, and the mixed pack it selects.

Every routed matrix (layer, expert, role in {w1, w3, w2}) is stored as an EXL3 trellis K1 or K2 matrix (mul1
codebook; the ds41::k2 pack read by the HIP and CUDA routed-expert paths, which admit any per-matrix mix). The plan
minimises the expected distortion

    sum over matrices of  importance(l, e, r) * D(K)        D(K2) = --mse-k2, D(K1) = --mse-k1 (per weight)

subject to the device bytes of the pack <= --budget-gib, where importance = route mass m(l, e) (sum of router weights
of the expert, strix-route-hist/v1; rows with --weight rows) x tr(H(l, e, r)) (an optional moments file; 1 without)
x --w2-priority for w2. Upgrading any matrix from K1 to K2 costs the same bytes (H x I / 8, for w1, w3 and w2 alike),
so the knapsack is solved exactly by taking the largest gains first (ties: w2 first, then layer, expert, role). The
protected layers (--protect, default 0 and the last layer) are K2 whatever their gain.

Inputs
  --hist FILE      strix-route-hist/v1 ({"cells": [[layer, expert, rows, mass, mass2], ...]}); without it every
                   expert has mass 1 (only roles, priorities and protection decide)
  --moments FILE   optional strix-k2k1-moments/v1 ({"cells": [[layer, expert, "w1"|"w3"|"w2", trace], ...]}):
                   tr(H) of the matrix's input second moments (absent cells: the mean trace of that role)
Outputs
  --out FILE       strix-ds41-k2k1-plan/v1 JSON: the budget, bytes, bpw, counts and "bits"[layer][expert] = [w1, w3, w2]
  --build DIR --k2-pack DIR --k1-pack DIR
                   writes the mixed pack: per layer DIR/L<l>/k21.L<l>.safetensors with every expert's
                   .trellis / .suh / .svh / .mul1 tensors copied (streamed) from the K2 or K1 pack the plan picked
                   (each pack: <root>/L<l>/*.safetensors or <root>/*.safetensors, ds41::k2::Pack's layout)
Budgets used for the single-device regimes (routed pack bytes, GiB): 102.1 and 100.4 (one Strix Halo, 128 GiB UMA,
prefill rows 4096 / 8192), 86.0 (one RTX PRO 6000, 96 GB). All K1 is 63.93 GiB and all K2 127.2 GiB at the DS41 shape.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

ROLES = ("w1", "w3", "w2")  # gate, up, down (ds41::k2::Mat order)
GIB = float(1 << 30)


class Shape:
    def __init__(self, layers: int, experts: int, hidden: int, inter: int):
        self.layers, self.experts, self.hidden, self.inter = layers, experts, hidden, inter

    def tile_bytes(self, k: int) -> int:  # one matrix's trellis tiles
        return self.hidden * self.inter * k // 8

    def vector_bytes(self) -> int:  # suh + svh of one matrix (FP16 in + out = H + I values)
        return 2 * (self.hidden + self.inter)

    def matrix_bytes(self, k: int) -> int:  # device bytes: tiles, suh / svh and the 8-byte descriptor word
        return self.tile_bytes(k) + self.vector_bytes() + 8

    def weights(self) -> int:
        return self.layers * self.experts * 3 * self.hidden * self.inter


def load_hist(path: str | None, shape: Shape, weight: str) -> dict[tuple[int, int], float]:
    mass: dict[tuple[int, int], float] = {}
    if not path:
        return mass
    data = json.loads(Path(path).read_text())
    if data.get("format") != "strix-route-hist/v1":
        raise SystemExit(f"{path}: not a strix-route-hist/v1 histogram")
    for layer, expert, rows, m, _m2 in data["cells"]:
        if layer < shape.layers and expert < shape.experts:
            key = (int(layer), int(expert))
            mass[key] = mass.get(key, 0.0) + float(rows if weight == "rows" else m)
    return mass


def load_moments(path: str | None) -> dict[tuple[int, int, str], float]:
    tr: dict[tuple[int, int, str], float] = {}
    if not path:
        return tr
    data = json.loads(Path(path).read_text())
    if data.get("format") != "strix-k2k1-moments/v1":
        raise SystemExit(f"{path}: not a strix-k2k1-moments/v1 file")
    for layer, expert, role, trace in data["cells"]:
        if role not in ROLES:
            raise SystemExit(f"{path}: role {role!r}")
        tr[(int(layer), int(expert), role)] = float(trace)
    return tr


def plan(shape: Shape, budget_bytes: int, mass: dict, traces: dict, protect: set[int], w2_priority: float,
         mse_k2: float, mse_k1: float, floor: float) -> dict:
    if not mse_k1 > mse_k2 >= 0.0:
        raise SystemExit("--mse-k1 must exceed --mse-k2")
    mean_mass = (sum(mass.values()) / len(mass)) if mass else 1.0
    role_mean = {}
    for r in ROLES:
        vals = [v for (_, _, rr), v in traces.items() if rr == r]
        role_mean[r] = sum(vals) / len(vals) if vals else 1.0
    bits = [[[1, 1, 1] for _ in range(shape.experts)] for _ in range(shape.layers)]
    base = shape.layers * shape.experts * 3 * shape.matrix_bytes(1)
    step = shape.matrix_bytes(2) - shape.matrix_bytes(1)
    used = base
    if used > budget_bytes:
        raise SystemExit(f"budget {budget_bytes / GIB:.3f} GiB is below the all-K1 pack ({base / GIB:.3f} GiB)")
    candidates = []
    for layer in range(shape.layers):
        for expert in range(shape.experts):
            m = mass.get((layer, expert), 0.0) if mass else 1.0
            m = m + floor * mean_mass  # unseen experts keep a small, equal weight (ties broken by role / position)
            for ri, role in enumerate(ROLES):
                imp = m * traces.get((layer, expert, role), role_mean[role]) * (w2_priority if role == "w2" else 1.0)
                gain = imp * (mse_k1 - mse_k2)
                if layer in protect:
                    bits[layer][expert][ri] = 2
                    used += step
                else:
                    candidates.append((-gain, 0 if role == "w2" else 1, layer, expert, ri))
    if used > budget_bytes:
        raise SystemExit(f"the protected layers alone need {used / GIB:.3f} GiB (budget {budget_bytes / GIB:.3f} GiB)")
    candidates.sort()
    upgraded = 0
    objective = 0.0
    for neg_gain, _, layer, expert, ri in candidates:
        if used + step <= budget_bytes:
            bits[layer][expert][ri] = 2
            used += step
            upgraded += 1
    # objective: sum importance x D(K) over every matrix (protected included), for the report
    for layer in range(shape.layers):
        for expert in range(shape.experts):
            m = (mass.get((layer, expert), 0.0) if mass else 1.0) + floor * mean_mass
            for ri, role in enumerate(ROLES):
                imp = m * traces.get((layer, expert, role), role_mean[role]) * (w2_priority if role == "w2" else 1.0)
                objective += imp * (mse_k2 if bits[layer][expert][ri] == 2 else mse_k1)
    k2 = sum(b == 2 for L in bits for e in L for b in e)
    total = shape.layers * shape.experts * 3
    by_role = {r: sum(bits[l][e][ri] == 2 for l in range(shape.layers) for e in range(shape.experts)) for ri, r in enumerate(ROLES)}
    return {
        "format": "strix-ds41-k2k1-plan/v1",
        "shape": {"layers": shape.layers, "experts": shape.experts, "hidden": shape.hidden, "inter": shape.inter},
        "budget_gib": budget_bytes / GIB,
        "bytes": used,
        "gib": used / GIB,
        "bpw": 8.0 * (used - total * 8) / shape.weights(),  # descriptor words are not weights
        "matrices": total,
        "matrices_k2": k2,
        "matrices_k1": total - k2,
        "k2_by_role": by_role,
        "protected_layers": sorted(protect),
        "objective": objective,
        "objective_all_k1": None,
        "bits": bits,
    }


# ---- mixed pack builder (safetensors, streamed)

def read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def pack_index(root: Path, layer: int) -> dict[str, tuple[Path, int, dict]]:
    d = root / f"L{layer}"
    if not d.is_dir():
        d = root
    index: dict[str, tuple[Path, int, dict]] = {}
    for f in sorted(d.glob("*.safetensors")):
        header, data_start = read_header(f)
        for name, info in header.items():
            if name != "__metadata__":
                index[name] = (f, data_start, info)
    return index


def tensor_name(layer: int, expert: int, role: str) -> str:
    return f"layers.{layer}.ffn.experts.{expert}.{role}"


def build(plan_data: dict, out: Path, k2_root: Path, k1_root: Path, chunk: int = 64 << 20) -> None:
    shape = plan_data["shape"]
    for layer in range(shape["layers"]):
        sources = {2: pack_index(k2_root, layer), 1: pack_index(k1_root, layer)}
        entries = []  # (name, source file, absolute offset, bytes, dtype, shape)
        for expert in range(shape["experts"]):
            for ri, role in enumerate(ROLES):
                k = plan_data["bits"][layer][expert][ri]
                base = tensor_name(layer, expert, role)
                for suffix in (".trellis", ".suh", ".svh", ".mul1"):
                    name = base + suffix
                    if name not in sources[k]:
                        raise SystemExit(f"K{k} pack: no {name}")
                    f, data_start, info = sources[k][name]
                    a, b = info["data_offsets"]
                    if suffix == ".trellis" and int(info["shape"][-1]) != 16 * k:
                        raise SystemExit(f"K{k} pack: {name} has shape {info['shape']} (expected K{k})")
                    entries.append((name, f, data_start + a, b - a, info["dtype"], info["shape"]))
        header = {}
        off = 0
        for name, _f, _o, n, dtype, shp in entries:
            header[name] = {"dtype": dtype, "shape": shp, "data_offsets": [off, off + n]}
            off += n
        text = json.dumps(header, separators=(",", ":"))
        text += " " * ((8 - len(text) % 8) % 8)
        d = out / f"L{layer}"
        d.mkdir(parents=True, exist_ok=True)
        target = d / f"k21.L{layer}.safetensors"
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as w:
            w.write(struct.pack("<Q", len(text)))
            w.write(text.encode())
            handles: dict[Path, object] = {}
            try:
                for _name, f, o, n, _dt, _sh in entries:
                    h = handles.get(f)
                    if h is None:
                        h = handles[f] = f.open("rb")
                    h.seek(o)
                    left = n
                    while left:
                        buf = h.read(min(chunk, left))
                        if not buf:
                            raise SystemExit(f"{f}: short read")
                        w.write(buf)
                        left -= len(buf)
            finally:
                for h in handles.values():
                    h.close()
        os.replace(tmp, target)
        print(f"layer {layer}: {target} ({off / GIB:.3f} GiB)", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget-gib", type=float, required=True, help="device bytes of the routed pack (GiB)")
    ap.add_argument("--hist", help="strix-route-hist/v1 route / mass histogram")
    ap.add_argument("--weight", choices=("mass", "rows"), default="mass", help="expert importance from the histogram")
    ap.add_argument("--moments", help="strix-k2k1-moments/v1 Hessian traces per (layer, expert, role)")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--inter", type=int, default=2304)
    ap.add_argument("--protect", default=None, help="comma-separated K2 layers (default: 0 and the last layer)")
    ap.add_argument("--w2-priority", type=float, default=2.0, help="importance factor of w2 over w1 / w3")
    ap.add_argument("--mse-k2", type=float, default=0.0670, help="per-weight MSE of K2 (normalized)")
    ap.add_argument("--mse-k1", type=float, default=0.2656, help="per-weight MSE of K1 (normalized)")
    ap.add_argument("--floor", type=float, default=1e-3, help="mass added to every expert, x the mean mass")
    ap.add_argument("--out", help="write the plan JSON here")
    ap.add_argument("--build", help="write the mixed pack to this directory")
    ap.add_argument("--k2-pack", help="K2 pack root (with --build)")
    ap.add_argument("--k1-pack", help="K1 pack root (with --build)")
    a = ap.parse_args(argv)
    shape = Shape(a.layers, a.experts, a.hidden, a.inter)
    protect = {0, a.layers - 1} if a.protect is None else {int(x) for x in a.protect.split(",") if x.strip()}
    if any(not 0 <= p < a.layers for p in protect):
        raise SystemExit("--protect: layer outside the model")
    mass = load_hist(a.hist, shape, a.weight)
    traces = load_moments(a.moments)
    p = plan(shape, int(a.budget_gib * GIB), mass, traces, protect, a.w2_priority, a.mse_k2, a.mse_k1, a.floor)
    all_k1 = plan(shape, shape.layers * shape.experts * 3 * shape.matrix_bytes(1), mass, traces, set(), a.w2_priority,
                  a.mse_k2, a.mse_k1, a.floor)
    p["objective_all_k1"] = all_k1["objective"]
    summary = {k: v for k, v in p.items() if k != "bits"}
    summary["k2_by_layer"] = [sum(b == 2 for e in L for b in e) for L in p["bits"]]
    print(json.dumps(summary))
    if a.out:
        Path(a.out).write_text(json.dumps(p, separators=(",", ":")))
    if a.build:
        if not a.k2_pack or not a.k1_pack:
            raise SystemExit("--build needs --k2-pack and --k1-pack")
        build(p, Path(a.build), Path(a.k2_pack), Path(a.k1_pack))
    return 0


if __name__ == "__main__":
    sys.exit(main())
