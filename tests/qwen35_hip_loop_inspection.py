"""Compare both HIP entry points without a checkpoint, device or live pair."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(decode, serve, model_spec):
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRIX_")}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        model = root / "missing.gguf"
        adapter = root / "adapter.safetensors"
        drafter = root / "model-mtp.safetensors"
        quality = root / "quality.toml"
        quality.write_text(Path(model_spec).read_text(encoding="utf-8") +
                           '\n[presets.quality]\nlevers = "fast"\nloop = "4"\n', encoding="utf-8")

        def inspect(*args, spec=model_spec, depth="4", markers="10,11", setting=None, refused=None,
                    binaries=(decode, serve)):
            common = ["--model", str(model), "--print-effective-config", "--loop-spec", str(spec),
                      "--loop-adapter", str(adapter), "--loop-think", markers]
            if depth:
                common.extend(["--loop", depth])
            records = []
            for binary in binaries:
                result = subprocess.run([binary, *common, *args], env={**env, **(setting or {})},
                                        capture_output=True, text=True, timeout=10)
                if refused:
                    if not result.returncode or refused not in result.stderr:
                        raise AssertionError((result.args, refused, result.returncode, result.stderr))
                    continue
                if result.returncode:
                    raise AssertionError((result.args, result.returncode, result.stderr))
                config = json.loads(result.stdout)
                assert config["device_probe"] == "skipped for inspection"
                assert config["quality"]["qualification"] == "pending"
                assert config["decode_kv"]["precision"] == "bf16"
                records.append({k: config[k] for k in ("arithmetic_base", "profile_requested", "quality",
                                                       "decode_kv", "levers", "loop")})
            if refused:
                return
            assert all(record == records[0] for record in records), records
            return records[0]

        pair = ["--tp-pair", "--rank", "0", "--tp-rates", "120,105"]
        exact = inspect(*pair)
        loop = exact["loop"]
        assert exact["arithmetic_base"] == "exact" and loop["placement_requested"] == "tp-pair"
        assert loop["think_open"] == 10 and loop["think_close"] == 11 and loop["extrapolation_active"]
        assert loop["state_slots"] == 112 and loop["gdn_state"] == loop["kv"] == "per_pass"
        assert loop["speculation"] == "off" and loop["drafter_source"] == "loop-sidecar-absent"
        assert inspect("--profile", "exact", markers="off")["loop"]["extrapolation_active"] is False
        peer = ["--tp-pair", "--rank", "1", "--tp-rates", "120,105"]
        assert inspect(*peer) == exact
        assert inspect("--tp-rank", "1", "--tp-rates", "120,105", binaries=(decode,)) == exact
        assert inspect(*peer, "--slots", "1", "--linear-kv", binaries=(serve,)) == exact
        inspect(*peer, "--slots", "2", binaries=(serve,), refused="--slots")
        inspect(*peer, "--iu4-reference", binaries=(decode,), refused="--iu4-reference")
        inspect(*peer, "--state-out", "out", binaries=(decode,), refused="--state-out")
        inspect(*peer, "--tp-trip-us", "nan", binaries=(decode,), refused="--tp-trip-us")
        assert inspect("--profile", "quality", depth="auto")["arithmetic_base"] == "exact"
        assert inspect(*pair, setting={"STRIX_PROFILE": "fast"})["arithmetic_base"] == "fast"
        # Discovery uses only the filename and declaration. Execution validates the tensors.
        drafter.touch()
        fast = inspect(*pair, "--profile", "fast", "--wide", "512", "--decode-attn", "exact", "--kv", "bf16")
        assert fast["levers"]["wide_rows"]["value"] == "512" and fast["loop"]["speculation"] == "mtp+context"
        assert fast["loop"]["drafter_source"] == "loop-sidecar"
        projected = inspect("--profile", "quality", depth=None, spec=quality)
        assert projected["profile_requested"] == "quality" and projected["arithmetic_base"] == "fast"
        assert projected["loop"]["passes"] == 4 and projected["loop"]["placement_requested"] == "single"
        assert inspect("--mtp", str(drafter))["loop"]["drafter_source"] == "loop-file"
        assert inspect("--no-mtp")["loop"]["speculation"] == "off"
        assert inspect(*pair, "--no-draft", binaries=(serve,))["loop"]["speculation"] == "off"
        assert inspect(*peer, "--profile", "quality", depth=None, spec=quality)["loop"]["arithmetic_base"] == "fast"
        inspect(*peer, "--profile", "fast", "--wide", "512", setting={"STRIX_DENSE_FAST4_EMU": "h64"},
                refused="STRIX_DENSE_FAST4_EMU")
        assert inspect("--mtp", "off")["loop"]["speculation"] == "off"
        assert inspect(*pair, setting={"STRIX_MTP": "0"})["loop"]["speculation"] == "off"
        assert inspect(*pair, depth="3")["loop"]["drafter_source"] == "loop-depth-uncovered"
        assert inspect(*pair, depth="8")["loop"]["state_slots"] == 176
        inspect(*pair, "--mtp", str(drafter), depth="3", refused="calibration")
        inspect("--mtp", "stock.gguf", refused="--mtp FILE")
        inspect(*pair, "--profile", "turbo", refused="turbo")
        inspect("--profile", "fast", "--decode-attn", "split", refused="split")
        inspect("--profile", "fast", "--kv", "int8", refused="--kv int8")
        inspect("--profile", "exact", "--wide", "512", refused="--wide-exact")
        inspect(*pair, markers="10,10", refused="think")
        inspect("--tp-pair", "--rank", "1", "--tp-rates", "120,-1", refused="--tp-rates")


if __name__ == "__main__":
    main(*sys.argv[1:])
