#!/bin/sh
# CPU smoke only. The planner accepts placeholder paths without opening weights.
set -eu
exec python3 -IB - "$(dirname "$0")/.." "$@" <<'PY'
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, sys.argv.pop(1))
from magi2_validate_e2e import KEYS, MODES, PAYLOAD, check_plan

parser = argparse.ArgumentParser(prog="magi2_strix_plan_matrix.sh")
parser.add_argument("--cli", default="strix-magi2-cli")
parser.add_argument("--reserve-gib", type=int, default=12)
args = parser.parse_args()
reserve = args.reserve_gib
os.environ.pop("STRIX_MAGI2_CONFIG_JSON", None)
paths = dict.fromkeys(KEYS, "placeholder")
cmd = [args.cli, "--print-plan", "--dry-run", "--reserve-gib", str(reserve)]
for key, value in paths.items():
    cmd.extend(["--" + key.replace("_", "-"), value])

print(f"CPU plan, {reserve} GiB reserved/rank | DESIGN.md whole-slot estimates")
print("mode topology     slots  design  coverage  overflow GB  lifecycle")
for mode in MODES:
    extra = ["--input-image", "placeholder.png", "--strength", "0.5"] if mode == "i2i" else []
    expected = dict(paths, config_json=None)
    if mode == "t2i":
        expected["wan22_vae"] = None
    for topology in PAYLOAD:
        try:
            output = subprocess.check_output(cmd + extra + ["--mode", mode, "--topology", topology])
            plan = json.loads(output)
            design = check_plan(plan, topology, expected, mode, reserve)
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            sys.exit(f"{mode} {topology}: {error}")
        r = plan["residency"]
        slots = r["resident_slots"]
        print(f"{mode}  {topology:10} {slots:7} {design:7} {slots/r['total_slots']:9.2%}"
              f" {r['overflow_bytes']/1e9:12.2f}  PASS")
PY
