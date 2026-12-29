#!/usr/bin/env python3
"""End-to-end test for FactorCache on cone= lines in strix-rot-lut-pack-build."""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def make_safetensors(path: Path, tensors: dict[str, tuple[list[int], bytes]]) -> None:
    header = {}
    offset = 0
    blobs = []
    for name, (shape, raw) in tensors.items():
        header[name] = {
            "dtype": "BF16",
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        blobs.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in blobs:
            f.write(blob)


def bf16_matrix(rows: int, cols: int, seed: int) -> bytes:
    out = bytearray(rows * cols * 2)
    x = seed & 0xFFFFFFFF
    for i in range(rows * cols):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        v = ((x >> 8) / float(1 << 24) - 0.5) * 0.2
        bits = struct.unpack("<I", struct.pack("<f", v))[0] >> 16
        out[2 * i] = bits & 0xFF
        out[2 * i + 1] = (bits >> 8) & 0xFF
    return bytes(out)


def write_moments_v4(path: Path, width: int, inputs: list[tuple[str, int, list[float], list[str]]],
                     *, first_id: int = 100) -> None:
    ids = list(range(first_id, first_id + 40))  # 40 tokens -> 9 shingles of 32 tokens
    id_bytes = struct.pack(f"<{len(ids)}I", *ids)
    win_digest = hashlib.sha256(id_bytes).hexdigest()
    shingles = sorted(
        {
            struct.unpack("<Q", hashlib.sha256(struct.pack("<32I", *ids[i : i + 32])).digest()[:8])[0]
            for i in range(len(ids) - 31)
        }
    )
    with open(path, "wb") as f:
        f.write(f"strix-calib-moments/v4 {len(inputs)} 1 {len(shingles)}\n".encode("ascii"))
        f.write(f"window {win_digest} {len(ids)}\n".encode("ascii"))
        f.write(id_bytes)
        for s in shingles:
            f.write(struct.pack("<Q", s))
        for name, rows, lower_vals, consumers in inputs:
            f.write(f"input {name} {width} {rows} {rows} {','.join(consumers)}\n".encode("ascii"))
            f.write(struct.pack(f"<{len(lower_vals)}f", *lower_vals))


def write_moments_v5(
    path: Path,
    width: int,
    inputs: list[tuple[str, int, list[float], list[str], tuple[float, float] | None]],
) -> None:
    ids = list(range(100, 140))  # 40 tokens -> 9 shingles of 32 tokens
    id_bytes = struct.pack(f"<{len(ids)}I", *ids)
    win_digest = hashlib.sha256(id_bytes).hexdigest()
    shingles = sorted(
        {
            struct.unpack("<Q", hashlib.sha256(struct.pack("<32I", *ids[i : i + 32])).digest()[:8])[0]
            for i in range(len(ids) - 31)
        }
    )
    with open(path, "wb") as f:
        f.write(f"strix-calib-moments/v5 {len(inputs)} 1 {len(shingles)}\n".encode("ascii"))
        f.write(f"window {win_digest} {len(ids)}\n".encode("ascii"))
        f.write(id_bytes)
        for s in shingles:
            f.write(struct.pack("<Q", s))
        for name, rows, lower_vals, consumers, kish in inputs:
            if kish is None:
                kish_str = "kish=-"
            else:
                w1 = struct.unpack("<Q", struct.pack("<d", kish[0]))[0]
                w2 = struct.unpack("<Q", struct.pack("<d", kish[1]))[0]
                kish_str = f"kish={w1:016x},{w2:016x}"
            f.write(f"input {name} {width} {rows} {rows} {','.join(consumers)} {kish_str}\n".encode("ascii"))
            f.write(struct.pack(f"<{len(lower_vals)}f", *lower_vals))


def make_spd_lower(width: int, diag_base: float, corr: float) -> list[float]:
    vals = []
    for i in range(width):
        for j in range(i + 1):
            if i == j:
                vals.append(diag_base + 0.1 * ((i % 7) + 1))
            else:
                vals.append(corr * (0.9 ** (i - j)))
    return vals


def run_build(exe: Path, weights: Path, plan: Path, moments: Path, heldout: Path, out: Path, extra: list[str]) -> list[dict]:
    cmd = [
        str(exe),
        "--weights", str(weights),
        "--plan", str(plan),
        "--moments", str(moments),
        "--heldout", str(heldout),
        "--out", str(out),
        "--sweeps", "1",
        "--threads", "2",
        *extra,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"command failed ({res.returncode}): {' '.join(cmd)}\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
    return [json.loads(line) for line in res.stdout.splitlines() if line.strip()]


def check_parallel(exe: Path, d: Path) -> None:
    index = d / "model.safetensors.index.json"
    files = {"first": "z.safetensors", "second": "a.safetensors"}
    for seed, (name, shard) in enumerate(files.items()):
        make_safetensors(d / shard, {name: ([32, 256], bf16_matrix(32, 256, seed))})
    index.write_text(json.dumps({"metadata": {"total_size": 32768}, "weight_map": files}), encoding="ascii")
    plan = d / "parallel.plan"
    plan.write_text("first 4 dense\nsecond 6 head\n", encoding="ascii")
    digest = hashlib.sha256(b"strix-pack-sharded-checkpoint/v1")
    for path in [index, *(d / name for name in sorted(files.values()))]:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    images = []
    for threads, skip in [(1, False), (4, False), (4, True)]:
        out = d / f"parallel-{threads}-{skip}.pack"
        cmd = [exe, "--weights", index, "--plan", plan, "--out", out, "--threads", str(threads)]
        result = subprocess.run(cmd + (["--no-verify"] if skip else []), capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert ("verified " in result.stderr) == (not skip), result.stderr
        assert digest.hexdigest() in result.stderr
        images.append(out.read_bytes())
    assert images[0] == images[1] == images[2]
    # Repair the trailer after tampering so only the payload check can catch it.
    data = bytearray(images[0][:-32])
    data[-1] ^= 1
    out.write_bytes(data + hashlib.sha256(data).digest())
    result = subprocess.run([exe, "--inspect", out, "--threads", "4"], capture_output=True, text=True)
    assert result.returncode and "payload digest mismatch" in result.stderr, result.stderr


def check_auto(exe: Path, d: Path, heldout: Path) -> None:
    weights = d / "auto.safetensors"
    dense = "blk.39.attn_q.weight"
    gate = "blk.2.ffn_gate_exps.weight#0"
    up = "blk.2.ffn_up_exps.weight#0"
    down = "blk.2.ffn_down_exps.weight#0"
    boundary = "layers.34.ffn.experts.0.w3.weight"
    shared = "layers.2.ffn.shared_experts.w1.weight"
    make_safetensors(weights, {
        name: ([32, 256], bf16_matrix(32, 256, seed))
        for seed, name in enumerate([dense, gate, up, down, boundary, shared])
    })
    h = make_spd_lower(256, 2.0, 0.2)
    first, second = d / "dense.v4", d / "expert.v4"
    write_moments_v4(first, 256, [("query", 40, h, [dense])])
    write_moments_v4(second, 256, [
        ("L2.ffn_pool", 40, h, ["blk.2.ffn_gate_shexp.weight"]),
        ("L2.exp0.in", 10, h, [gate, up]),
        ("L2.act_pool", 40, h, [down.split("#")[0]]),
        ("L2.exp0.act", 10, h, [down]),
        ("L34.exp0.in", 10, h, [boundary]),
    ])
    plan, pack = d / "auto.plan", d / "auto.pack"
    base = [exe, "--weights", weights, "--threads", "2"]
    auto = [*base, "--auto", "s2", "--out", pack, "--print-plan", plan]
    stats = ["--moments", first, "--moments", second]
    refused = subprocess.run(auto + stats, capture_output=True, text=True)
    assert refused.returncode and "--heldout" in refused.stderr
    stats += ["--heldout", heldout]
    result = subprocess.run(auto + stats, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = set(plan.read_text().splitlines())
    assert {
        f"{dense} 6 dense query",
        f"{gate} 275 routed-expert L2.exp0.in cone=L2.ffn_pool",
        f"{up} 275 routed-expert L2.exp0.in cone=L2.ffn_pool",
        f"{down} 325 routed-expert L2.exp0.act cone=L2.act_pool",
        f"{boundary} 325 routed-expert L34.exp0.in",
        f"{shared} 6 shared-expert",
    } <= lines, lines
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert sum(r.get("damp") == 0.005 for r in records) == 5
    assert "1 unmatched (plain)" in result.stderr
    replay = d / "replay.pack"
    subprocess.run([*base, "--plan", plan, "--out", replay, *stats], check=True, capture_output=True)
    assert replay.read_bytes() == pack.read_bytes()
    plain = subprocess.run([*base, "--auto", "325+6", "--out", d / "plain.pack"], capture_output=True, text=True)
    assert plain.returncode == 0 and "--moments" in plain.stderr, plain.stderr


def main() -> int:
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} /path/to/strix-rot-lut-pack-build [--cuda]", file=sys.stderr)
        return 2
    exe = Path(sys.argv[1])
    width = 64
    rows = 32
    with tempfile.TemporaryDirectory(prefix="rot_lut_cone_cache_") as tmp:
        d = Path(tmp)
        check_parallel(exe, d)
        weights = d / "model.safetensors"
        make_safetensors(
            weights,
            {
                "e0.w1": ([rows, width], bf16_matrix(rows, width, 11)),
                "e0.w3": ([rows, width], bf16_matrix(rows, width, 22)),
                "e0.w1_tau": ([rows, width], bf16_matrix(rows, width, 33)),
                "e0.w1_pool2": ([rows, width], bf16_matrix(rows, width, 44)),
                "e0.w3_275": ([rows, width], bf16_matrix(rows, width, 55)),
                "layers.0.mlp.experts.0.down_proj.weight": ([rows, width], bf16_matrix(rows, width, 66)),
                "e0.w2_self": ([rows, width], bf16_matrix(rows, width, 77)),
            },
        )
        moments = d / "moments.v4"
        write_moments_v4(
            moments,
            width,
            [
                ("exp0", 16, make_spd_lower(width, 2.0, 0.2), ["e0.w1", "e0.w3"]),
                ("exp0_h", 16, make_spd_lower(width, 2.5, 0.25), ["layers.0.mlp.experts.0.down_proj.weight"]),
                ("pool", 64, make_spd_lower(width, 3.0, 0.15), ["e0.w1", "e0.w3"]),
                ("pool2", 64, make_spd_lower(width, 5.0, 0.05), ["e0.w1_pool2"]),
            ],
        )
        heldout_ids = d / "heldout.ids"
        heldout_ids.write_text(" ".join(str(x) for x in range(1000, 1040)) + "\n", encoding="ascii")
        heldout = d / "heldout.manifest"
        heldout.write_text("gate0 40 heldout.ids\n", encoding="ascii")
        check_auto(exe, d, heldout)
        plan = d / "plan.txt"
        # e0.w1 (325), e0.w3 (325), e0.w3_275 (275) share (pair, exp0, cone=pool, default tau=128).
        # e0.w1_tau has a distinct tau=64 -> must NOT reuse.
        # e0.w1_pool2 has a distinct cone=pool2 -> must NOT reuse.
        # down_proj with cone=pool auto-selects own-diagonal shrinkage and shares factor with explicit cone=self-diag!
        plan.write_text(
            "e0.w1 325 expert-gate exp0 cone=pool\n"
            "e0.w3 325 expert-up exp0 cone=pool:128\n"
            "e0.w1_tau 325 expert-gate exp0 cone=pool:64\n"
            "e0.w1_pool2 325 expert-gate exp0 cone=pool2\n"
            "e0.w3_275 275 expert-up exp0 cone=pool\n"
            "layers.0.mlp.experts.0.down_proj.weight 275 expert-down exp0_h cone=pool\n"
            "e0.w2_self 275 expert-down exp0_h cone=self-diag\n",
            encoding="ascii",
        )
        pack_cached = d / "cached.pack"
        pack_nocache = d / "nocache.pack"
        recs_cached = run_build(exe, weights, plan, moments, heldout, pack_cached, [])
        recs_nocache = run_build(exe, weights, plan, moments, heldout, pack_nocache, ["--no-factor-cache"])

        by_tensor = {r["tensor"]: r for r in recs_cached if "tensor" in r}
        assert by_tensor["e0.w1"]["factor_reused"] is False, f"expected e0.w1 cold: {by_tensor['e0.w1']}"
        assert by_tensor["e0.w1"]["cone_target"] == "pooled", f"expected pooled: {by_tensor['e0.w1']}"
        assert by_tensor["e0.w3"]["factor_reused"] is True, f"expected e0.w3 reused: {by_tensor['e0.w3']}"
        assert by_tensor["e0.w3_275"]["factor_reused"] is True, f"expected e0.w3_275 reused: {by_tensor['e0.w3_275']}"
        assert by_tensor["e0.w1_tau"]["factor_reused"] is False, f"expected distinct tau not reused: {by_tensor['e0.w1_tau']}"
        assert by_tensor["e0.w1_pool2"]["factor_reused"] is False, f"expected distinct pool not reused: {by_tensor['e0.w1_pool2']}"
        assert by_tensor["layers.0.mlp.experts.0.down_proj.weight"]["cone_target"] == "own-diagonal"
        assert by_tensor["e0.w2_self"]["cone_target"] == "own-diagonal"
        assert by_tensor["e0.w2_self"]["factor_reused"] is True, f"expected own-diagonal cache hit: {by_tensor['e0.w2_self']}"

        if pack_cached.read_bytes() != pack_nocache.read_bytes():
            raise AssertionError("cached pack bytes differ from --no-factor-cache pack bytes")
        print("ok: FactorCache reuses cone= factors (w1/w3/275), distinguishes tau & pool, and is byte-identical to --no-factor-cache")

        # Verify strix-calib-moments/v5 Kish n_eff drives shrinkage instead of raw rows (on both cone=pool and cone=self-diag).
        # Same raw rows=16 and identical matrices as v4, but heavily skewed gates (sum_w=1.0, sum_w2=0.8 -> n_eff=1.25).
        moments_v5 = d / "moments.v5"
        write_moments_v5(
            moments_v5,
            width,
            [
                ("exp0", 16, make_spd_lower(width, 2.0, 0.2), ["e0.w1", "e0.w3"], (1.0, 0.8)),
                ("exp0_h", 16, make_spd_lower(width, 2.5, 0.25), ["layers.0.mlp.experts.0.down_proj.weight"], (1.0, 0.8)),
                ("pool", 64, make_spd_lower(width, 3.0, 0.15), ["e0.w1", "e0.w3"], None),
                ("pool2", 64, make_spd_lower(width, 5.0, 0.05), ["e0.w1_pool2"], None),
            ],
        )
        kish_plan = d / "kish_plan.txt"
        kish_plan.write_text(
            "e0.w1 275 expert-gate exp0 cone=pool:8\n"
            "layers.0.mlp.experts.0.down_proj.weight 275 expert-down exp0_h cone=self-diag:8\n",
            encoding="ascii",
        )
        pack_v4_kish = d / "v4_kish.pack"
        pack_v5_kish = d / "v5_kish.pack"
        recs_v4 = run_build(exe, weights, kish_plan, moments, heldout, pack_v4_kish, [])
        recs_v5 = run_build(exe, weights, kish_plan, moments_v5, heldout, pack_v5_kish, [])
        by_v4 = {r["tensor"]: r for r in recs_v4 if "tensor" in r}
        by_v5 = {r["tensor"]: r for r in recs_v5 if "tensor" in r}
        for t in ("e0.w1", "layers.0.mlp.experts.0.down_proj.weight"):
            assert abs(by_v4[t]["effective_rows"] - 16.0) < 1e-6, f"v4 should use raw rows=16: {by_v4[t]}"
            assert by_v5[t].get("kish_weighted") is True, f"v5 should report kish_weighted=true: {by_v5[t]}"
            assert abs(by_v5[t]["effective_rows"] - 1.25) < 1e-6, f"v5 should use Kish n_eff=1.25: {by_v5[t]}"
            assert by_v5[t]["relative_output_error"] != by_v4[t]["relative_output_error"], (
                f"Kish n_eff=1.25 should alter cone shrinkage vs raw rows=16 on {t}"
            )
        print("ok: strix-calib-moments/v5 Kish n_eff (1.25 vs raw 16) drives both cone=pool and cone=self-diag shrinkage")

        if "--cuda" in sys.argv[2:]:
            cuda_plan = d / "cuda_plan.txt"
            cuda_plan.write_text(
                "e0.w1 275 expert-gate exp0 cone=pool\n"
                "e0.w3 275 expert-up exp0 cone=pool\n"
                "layers.0.mlp.experts.0.down_proj.weight 275 expert-down exp0_h cone=pool\n",
                encoding="ascii",
            )
            pack_cpu2 = d / "cpu2.pack"
            pack_cuda = d / "cuda.pack"
            pack_fast = d / "fast.pack"
            run_build(exe, weights, cuda_plan, moments, heldout, pack_cpu2, [])
            recs_cuda = run_build(exe, weights, cuda_plan, moments, heldout, pack_cuda, ["--cuda"])
            recs_fast = run_build(exe, weights, cuda_plan, moments, heldout, pack_fast, ["--cuda-fast"])
            if pack_cpu2.read_bytes() != pack_cuda.read_bytes():
                raise AssertionError("CLI CPU pack bytes differ from --cuda pack bytes")
            by_c = {r["tensor"]: r for r in recs_cuda if "tensor" in r}
            by_f = {r["tensor"]: r for r in recs_fast if "tensor" in r}
            assert by_f["e0.w1"]["factor_reused"] is False and by_f["e0.w3"]["factor_reused"] is True
            assert by_f["layers.0.mlp.experts.0.down_proj.weight"]["cone_target"] == "own-diagonal"
            for t in by_c:
                ec = by_c[t]["relative_output_error"]
                ef = by_f[t]["relative_output_error"]
                rel = abs(ef - ec) / max(ec, 1e-12)
                assert rel < 0.01, f"--cuda-fast diverged on {t}: exact={ec} fast={ef}"
            print("ok: CLI CPU == --cuda bitwise, --cuda-fast matches within <1% and reuses GPU factor across w1/w3")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} /path/to/strix-rot-lut-pack-build [--cuda]", file=sys.stderr)
        sys.exit(2)
    sys.exit(main())
