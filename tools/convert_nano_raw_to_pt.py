"""Convert one Nano --dump-draft-captures directory to a validated .pt shard.

Usage: python tools/convert_nano_raw_to_pt.py raw_dir --out data/000.pt
Raw files are little-endian, contiguous, in sequence-major order.
"""
import argparse
from pathlib import Path
import sys

import torch

from capture_nano_draft_data import TAPS, write_shard


def convert(directory, out):
    if sys.byteorder != "little":
        raise ValueError("Nano raw captures require a little-endian host")

    def read(name, dtype):
        path = directory / (name + ".bin")
        count, remainder = divmod(path.stat().st_size, dtype.itemsize)
        if not count or remainder:
            raise ValueError(f"empty or truncated {path}")
        return torch.from_file(str(path), size=count, dtype=dtype)

    policy = read("on_policy", torch.uint8)
    if (policy > 1).any():
        raise ValueError("expected binary on_policy flags")
    tokens = read("tokens", torch.int32).reshape(policy.numel(), -1)
    n, t = tokens.shape
    write_shard(out, dict(
        tokens=tokens,
        hidden=read("hidden", torch.float16).reshape(n, t, len(TAPS), 3072),
        top_ids=read("top_ids", torch.int32).reshape(n, t, 16),
        top_logits=read("top_logits", torch.float32).reshape(n, t, 16),
        on_policy=policy.bool(),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    convert(args.directory, args.out)
