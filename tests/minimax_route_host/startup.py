"""Check rank and serve effective-config startup in isolated processes."""
import os
import subprocess
import sys


def run(command, args, **settings):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("STRIX_")}
    env.update(settings)
    return subprocess.run([*command, *args, "--print-effective-config"], env=env,
                          text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=15)


def check(result, expected, refused=False, tail="0"):
    needle = f"STRIX_MMX_PF_ORDER.effective={expected}"
    if refused:
        ok = result.returncode == 2 and expected in result.stdout
    else:
        lines = result.stdout.splitlines()
        ok = result.returncode == 0 and needle in lines and f"STRIX_MM_PF_DENSE_TAIL_FIXED={tail}" in lines
    if not ok:
        raise SystemExit(f"{result.args}: expected {'refusal' if refused else expected}; exit {result.returncode}\n{result.stdout}")


def main(rank, serve):
    rank = [rank]
    serve = [serve]
    rank_args = ["MODEL_DIR", "0", "usb4-auto", "OUT_DIR"]
    serve_args = ["MODEL_DIR", "--rank", "0", "--transport", "usb4-auto"]
    for cmd, args in [(rank, rank_args), (serve, serve_args)]:
        for tier in ["fast", "turbo"]:
            enabled = run(cmd, args + ["--profile", tier], STRIX_MM_DECODE_WIRE_BF16="1")
            assert enabled.returncode == 0, enabled.stdout
            assert "decode.wire_identity=minimax-decode-xjoin-bf16-rne-v1" in enabled.stdout
            assert "decode.wire_qualification=gate-v2-fast-pass" in enabled.stdout
            default = run(cmd, args + ["--profile", tier])
            assert default.returncode == 0 and "decode.wire_format=bf16" in default.stdout, default.stdout
            assert "decode.wire_identity=minimax-decode-xjoin-bf16-rne-v1" in default.stdout
            restored = run(cmd, args + ["--profile", tier], STRIX_MM_DECODE_WIRE_BF16="0")
            assert restored.returncode == 0 and "decode.wire_format=f32" in restored.stdout, restored.stdout
        exact = run(cmd, args + ["--profile", "exact"], STRIX_MM_DECODE_WIRE_BF16="1")
        assert exact.returncode == 2 and "STRIX_MM_DECODE_WIRE_BF16" in exact.stdout, exact.stdout
        off = run(cmd, args + ["--profile", "exact"], STRIX_MM_DECODE_WIRE_BF16="0")
        assert off.returncode == 0 and "decode.wire_format=f32" in off.stdout, off.stdout
        implicit = run(cmd, args)  # no --profile: the model's FAST preset selects the BF16 decode wire
        assert implicit.returncode == 0 and "decode.wire_format=bf16" in implicit.stdout, implicit.stdout
        exact_default = run(cmd, args + ["--profile", "exact"])
        assert exact_default.returncode == 0 and "decode.wire_format=f32" in exact_default.stdout, exact_default.stdout
        for options, env in [(["--baseline"], {}), ([], {"STRIX_BASELINE": "1"}), ([], {"STRIX_MM_BASELINE": "1"})]:
            base = run(cmd, args + options, **env)
            assert base.returncode == 0 and "decode.wire_format=f32" in base.stdout, base.stdout
    check(run(rank, rank_args), "invariant")
    check(run(serve, serve_args), "invariant")
    tail_needs_order = "STRIX_MM_PF_DENSE_TAIL_FIXED=1 needs STRIX_MMX_PF_ORDER=invariant"
    for options, env in [(["--baseline"], {}), ([], {"STRIX_MM_BASELINE": "1"})]:
        # The historical baseline runs on both entry points (adaptive order), as on the landing base.
        check(run(rank, rank_args + options, **env), "adaptive")
        check(run(serve, serve_args + options, **env), "adaptive")
        check(run(rank, rank_args + options, STRIX_MM_PF_DENSE_TAIL_FIXED="1", **env), tail_needs_order, refused=True)
        check(run(serve, serve_args + options, STRIX_MM_PF_DENSE_TAIL_FIXED="1", **env), tail_needs_order, refused=True)
        env["STRIX_MMX_PF_ORDER"] = "invariant"
        check(run(rank, rank_args + options, **env), "invariant")
        check(run(serve, serve_args + options, **env), "invariant")
    for command, args in [(rank, rank_args), (serve, serve_args)]:
        check(run(command, args, STRIX_MMX_PF_ORDER="adaptive"), "adaptive")
        check(run(command, args, STRIX_MM_PF_DENSE_TAIL_FIXED="1"), "invariant", tail="1")
        check(run(command, args, STRIX_MM_PF_DENSE_TAIL_FIXED="1", STRIX_MMX_PF_ORDER="adaptive"), tail_needs_order,
              refused=True)
        check(run(command, args, STRIX_MM_PF_DENSE_TAIL_FIXED="1", STRIX_MM_PREFILL_IDENTITY="fp32"),
              "STRIX_MM_PF_DENSE_TAIL_FIXED=1 conflicts with STRIX_MM_PREFILL_IDENTITY=fp32", refused=True)
    print("rank/serve startup: default, baseline, explicit orders and dense tail conflicts passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
