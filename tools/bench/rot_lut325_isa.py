#!/usr/bin/env python3
"""Check gfx1151 Wave32 resources and count one executed RotLUT-3.25 K step."""
import argparse
from collections import Counter
import re
from pathlib import Path


def field(text, label):
    match = re.search(rf"(?m)^\s*{re.escape(label)}\s*[:=]\s*(\d+)", text)
    if not match:
        raise ValueError(f"missing compiler field {label}")
    return int(match[1])


def loop(body):
    """Include the back edge and expand only verified four-strip countdown loops."""
    start = re.search(r"(?m)^(\.LBB\d+_\d+):.*Loop Header: Depth=1\s*$", body)
    if not start:
        return None
    count = Counter()
    before, inner = [], []
    label = None
    for line in body[start.end():].splitlines():
        if line.startswith(".LBB") and "Parent Loop" in line:
            if label:
                return None
            label = line.partition(":")[0]
        stripped = line.partition(";")[0].strip()
        if not stripped or not stripped[0].isalpha():
            continue
        op = stripped.split()[0]
        count[op] += 1
        (inner if label else before).append(stripped)
        if "branch" in op:
            if not label:
                return count if stripped.split()[-1] == start[1] else None
            if stripped != "s_cbranch_scc1 " + label:
                return None
            # The compiler can change the shape of the loop. Never
            # multiply an unrecognized schedule by a guessed trip count.
            scalar = [s for s in inner[:-1] if s.startswith("s_") and
                      not s.startswith(("s_waitcnt", "s_delay_alu", "s_clause", "s_nop"))]
            test = scalar and re.fullmatch(r"s_cmp_lg_u32 (s\d+), 0", scalar[-1])
            if not test or f"s_mov_b32 {test[1]}, 4" not in before:
                return None
            writes = [s for s in inner if re.match(rf"\w+ {test[1]},", s) and "cmp" not in s]
            if writes != [f"s_add_i32 {test[1]}, {test[1]}, -1"]:
                return None
            count.update([s.split()[0] for s in inner] * 3)
            before, inner, label = [], [], None
    return None


def audit(source):
    assembly, sep, metadata = source.partition(".amdgpu_metadata")
    if not sep or "gfx1151" not in assembly:
        raise ValueError("need a gfx1151 device assembly listing with AMDGPU metadata")
    seen = set()
    for kernel in re.split(r"(?m)^\s*- \.args:", metadata)[1:]:
        symbol = kernel.split(".name:", 1)[1].split()[0]
        if "rot_lut325" not in symbol:
            continue
        if "prepare" in symbol or "combine" in symbol:
            name = "prepare" if "prepare" in symbol else "combine"
        else:
            dims = re.search(r"ELj(\d+)ELb([01])E", symbol)
            if not dims:
                raise ValueError(f"unknown kernel {symbol}")
            name = ("moe" if dims[2] == "1" else "dense") + dims[1]
        if name in seen:
            raise ValueError(f"duplicate kernel {name}")
        seen.add(name)
        body = assembly.split("\n" + symbol + ":", 1)[1].split("; COMPUTE_PGM_RSRC2", 1)[0]
        vgpr, sgpr, wave = (field(kernel, "." + k) for k in ("vgpr_count", "sgpr_count", "wavefront_size"))
        if wave != 32 or vgpr > 96:
            raise ValueError(f"{name} wave={wave} vgpr={vgpr}")
        for key in ("sgpr_spill_count", "vgpr_spill_count", "private_segment_fixed_size", "group_segment_fixed_size"):
            if field(kernel, "." + key):
                raise ValueError(f"{name} nonzero {key}")
        if re.search(r"\b(ds_bpermute_b32|buffer_gl0_inv|scratch_(load|store)\w*)\b", body):
            raise ValueError(f"{name} forbidden instruction")
        line = (f"{name:8} VGPR={vgpr:2} SGPR={sgpr:2} occupancy={field(body, '; Occupancy')} "
                f"code_bytes={field(body, '; codeLenInByte')}")
        if "project" in symbol:
            if "v_perm_b32" not in body or not re.search(r"(?:global|buffer)_load_(?:b128|dwordx4)", body):
                raise ValueError(f"{name} missing register lookup or vector load")
            counts = loop(body)
            if not counts or counts["v_perm_b32"] != 32:
                raise ValueError(f"{name} inspect changed loop control manually")
            n = sum(counts.values())
            valu = sum(c for op, c in counts.items() if op.startswith("v_"))
            vector = sum(c for op, c in counts.items() if op.endswith(("_load_b128", "_load_dwordx4")))
            line += (f" K_inst={n} VALU={valu} perm={counts['v_perm_b32']} waits={counts['s_waitcnt']}"
                     f" loads128={vector} wave_inst/weight_byte={n / 832:.5f}")
        print(line)
    expected = {"prepare", "combine", "moe1", "dense1", "dense2", "dense4", "dense8", "dense16"}
    if seen != expected:
        raise ValueError(f"unexpected kernel set, difference {sorted(seen ^ expected)}")
    print("Wave32 PASS scratch=0 spills=0 LDS=0 buffer_gl0_inv=0 ds_bpermute_b32=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", type=Path)
    try:
        audit(parser.parse_args().assembly.read_text(encoding="utf-8"))
    except (ValueError, IndexError, OSError) as exc:
        parser.error(str(exc))
