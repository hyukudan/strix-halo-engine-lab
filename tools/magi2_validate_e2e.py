"""CPU readiness check. Build strix-magi2-cli and optionally magi2_shard_verify.

python tools/magi2_validate_e2e.py --config paths.json --bin-dir build
Append --verify-shards after download, or --sha256 for full SHA256SUMS verification.
Relative asset paths follow the CLI's working directory. No inference is run.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

MODES = ("t2i", "i2i", "t2v", "i2v", "r2v")
TEXT_MODES = ("t2i", "t2v")
OPTIONS = ("input_image", "strength", "steps", "seed", "width", "height")
KEYS = ("magi2_dir", "text_encoder", "turbo_vaed", "ear_vae", "wan22_vae")
# Default 8192 padded rows. Both EP2 placements are public CLI contracts.
PAYLOAD = {"1x": 0, "ep2-rep": 4831838208, "ep2-hybrid": 16106127360, "pp2": 402653184}
STAGES = ("TextEncode FreeTextEncoder OptionalRefEncode FreeRefEncoders LoadDiT "
          "Denoise ReleaseDiTForDecode DecodeVideo DecodeAudio Complete").split()


def resolve(config, mode, env):
    data = json.loads(config.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("expected a flat JSON object")
    unknown = data.keys() - set(KEYS)
    if unknown:
        raise ValueError(f"unknown config fields {sorted(unknown)}")
    paths = {"config_json": str(config)}
    for key in KEYS:
        if (key == "wan22_vae" and mode == "t2i") or (key == "ear_vae" and mode in ("t2i", "i2i")):
            paths[key] = None
            continue
        value = data.get(key, "")
        if not isinstance(value, str) or "\0" in value:
            raise ValueError(f"invalid path for {key}")
        suffix = "DIR" if key == "magi2_dir" else key.upper()
        value = value or env.get("STRIX_MAGI2_" + suffix)
        if not value and not (key == "wan22_vae" and mode == "t2v"):
            raise ValueError(f"missing path for {key}")
        paths[key] = value or None
    return paths


def check_plan(plan, topology, paths, mode, reserve_gib=7):
    def expect(section, fields):
        for key, value in fields.items():
            if (not isinstance(section, dict) or type(section.get(key)) is not type(value)
                    or section.get(key) != value):
                raise ValueError(f"{topology} unexpected or missing {key}")

    expect(plan, dict(dry_run=True, mode=mode, topology=topology, tokens=8192,
                      usb4_payload_bytes_per_step=PAYLOAD[topology]))
    expect(plan.get("paths"), paths)
    if topology == "pp2":
        expect(plan, dict(additional_return_bytes_per_video_row=96,
                          additional_return_bytes_per_audio_row=128))

    # MAGI-2 geometry and whole-slot UMA capacity estimate.
    total, slot = 36 * 4096, 1769472
    ranks = 1 if topology == "1x" else 2
    fixed = 272247008400 - total * slot
    if topology in ("pp2", "ep2-hybrid"):
        fixed //= 2
    if topology == "ep2-hybrid":
        fixed += 400_000_000
    usable = (1172 << 30) // 10 - (reserve_gib << 30)
    slots = min(total // ranks, (usable - fixed) // slot)
    expect(plan.get("residency"), dict(
        ranks=ranks, reserve_gib_per_rank=reserve_gib, usable_bytes_per_rank=usable,
        fixed_bytes_per_rank=fixed, slots_per_rank=slots, resident_slots=ranks * slots,
        total_slots=total, overflow_bytes=(total - ranks * slots) * slot))
    expect(plan.get("lifecycle"), dict(
        order_and_dit_budget_ok=True, reference_enabled=mode not in TEXT_MODES,
        peak_dit_bytes_per_rank=fixed + slots * slot, stages=STAGES))
    return ranks * slots


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--bin-dir", type=Path, default=Path("build"))
    parser.add_argument("--mode", choices=MODES, default="t2v")
    # Preserve the exact spelling for the native parser, including overflow cases.
    for key in OPTIONS:
        parser.add_argument("--" + key.replace("_", "-"))
    parser.add_argument("--verify-shards", action="store_true")
    parser.add_argument("--sha256", action="store_true", help="implies --verify-shards")
    args = parser.parse_args(argv)
    suffix = ".exe" if os.name == "nt" else ""
    binaries = args.bin_dir.resolve()
    try:
        paths = resolve(args.config, args.mode, os.environ)
        for topology in PAYLOAD:
            cmd = [binaries / ("strix-magi2-cli" + suffix), "--dry-run", "--config",
                   args.config, "--mode", args.mode, "--topology", topology]
            for key in OPTIONS:
                value = getattr(args, key)
                if value is not None:
                    cmd.extend(["--" + key.replace("_", "-"), value])
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, encoding="utf-8")
            check_plan(json.loads(result.stdout), topology, paths, args.mode)
            print(f"PASS {topology} CPU plan", flush=True)
        if args.verify_shards or args.sha256:
            cmd = [binaries / ("magi2_shard_verify" + suffix), paths["magi2_dir"]]
            if args.sha256:
                cmd.append("--sha256")
            subprocess.run(cmd, check=True)
        else:
            print("SKIP shard verification (plan only)")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
