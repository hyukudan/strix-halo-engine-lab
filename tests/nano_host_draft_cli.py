"""Exercise the actual CUDA runner parser, stopping before device selection."""
import os
import subprocess
import sys


def check(*args, expected):
    # Missing EP2 peer is checked after draft resolution and before SetDevice.
    result = subprocess.run(
        [sys.argv[1], "--shard", "unused.gguf", "--ep2-world", "2", "--spec-timing", *args],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
    )
    if not result.returncode or not all(item in result.stdout for item in expected):
        raise AssertionError((args, result.returncode, result.stdout))


if __name__ == "__main__":
    stop = "--ep2-world 2 requires"
    check("--target-only", expected=[stop, "mtp_draft=0)"])
    for route, default in (("eagle3", 1), ("dflash", 4)):
        draft = f"--{route}-draft"
        depth = f"--{route}-k"
        check(draft, "unused.bin", expected=[stop, f"mtp_draft={default})"])
        for k in range(1, 5):
            check(draft, "unused.bin", depth, str(k), expected=[stop, f"mtp_draft={k})"])
        for k in ("0", "5"):
            check(draft, "unused.bin", depth, k, expected=[f"{depth} requires 1..4"])
        check(depth, "1", expected=[f"{depth} requires {draft}"])
        check(draft, "unused.bin", "--target-only", expected=["conflicts"])
    check("--dflash-draft", "a", "--eagle3-draft", "b", expected=["conflicts"])
