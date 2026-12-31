"""Check gfx1151 HIP device assembly produced with --cuda-device-only -S.

Run on one production-flags translation unit containing the B17 W1 T8 launch.
The baseline is <16, 8, false, false> (transpose and read-ahead off).
"""

import argparse
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", type=Path)
    args = parser.parse_args()
    asm = args.assembly.read_text(encoding="utf-8")
    if not re.search(r"^amdhsa\.target:\s+amdgcn-amd-amdhsa--gfx1151\b", asm, re.M):
        parser.error("expected gfx1151 AMDHSA metadata")

    symbol = "moe_b17_up_dedup128_q8_1_kernelILi16ELi8ELb0ELb0EE"
    records = re.split(r"^  - \.args:", asm, flags=re.M)[1:]
    matches = [r for r in records if re.search(r"^    \.name: +\S*" + symbol, r, re.M)]
    if len(matches) != 1:
        parser.error(f"expected one dedup128 baseline, found {len(matches)}")
    fields = dict(re.findall(r"^    \.(\w+): +(\d+) *$", matches[0], re.M))
    for key, low, high in (
        ("wavefront_size", 32, 32),
        ("vgpr_count", 1, 96),
        ("sgpr_spill_count", 0, 0),
        ("vgpr_spill_count", 0, 0),
        ("private_segment_fixed_size", 0, 0),
    ):
        value = fields.get(key)
        if value is None or not low <= int(value) <= high:
            parser.error(f"dedup128 {key}={value}, expected {low}..{high}")
    print(f"dedup128 gfx1151: {fields['vgpr_count']}/96 VGPRs, no spills or scratch")


if __name__ == "__main__":
    main()
