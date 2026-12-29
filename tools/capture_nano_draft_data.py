"""CPU capture utilities for train_nano_multistep_draft.py.

  python tools/capture_nano_draft_data.py validate raw/
  python tools/capture_nano_draft_data.py merge raw/ --out merged.pt
  python tools/capture_nano_draft_data.py split raw/ --out dataset/ --heldout 0.1
  python tools/capture_nano_draft_data.py --smoke

Producers call write_shard(path, data) with contiguous CPU tensors. Supply
post-layer taps in order (2, 20, 39) and raw next-token scores at each t.
Tensor values alone cannot establish tap provenance or prediction alignment.
Merge and split require matching trailing shapes and dtypes and materialize
their outputs in RAM. Train with --data dataset/train, keeping heldout separate.
"""
import argparse
import hashlib
import os
from pathlib import Path
import random
import tempfile

import torch

TAPS = (2, 20, 39)
FIELDS = ("tokens", "hidden", "top_ids", "top_logits", "on_policy")


def validate_shard(data, *, teacher_dim=3072, vocab=262144, top_k=16, eos=2, pad=11):
    """Return a normalized dictionary. Missing policy flags mean offline."""
    if teacher_dim < 1 or vocab < 2 or not 1 <= top_k <= vocab:
        raise ValueError("invalid teacher dimension, vocabulary or top-k")
    if not isinstance(data, dict) or set(data) not in (set(FIELDS), set(FIELDS[:-1])):
        raise ValueError("expected tokens, hidden, top_ids, top_logits and optional on_policy")
    for key, x in data.items():
        if (not isinstance(x, torch.Tensor) or x.device.type != "cpu"
                or x.layout != torch.strided or not x.is_contiguous()):
            raise ValueError(f"{key} must be a contiguous CPU tensor")
    tokens, hidden, ids, scores = (data[key] for key in FIELDS[:-1])
    if tokens.ndim != 2 or not tokens.numel():
        raise ValueError("expected nonempty tokens [N,T]")
    n, t = tokens.shape
    if hidden.shape != (n, t, len(TAPS), teacher_dim):
        raise ValueError(f"expected hidden [N,T,3,{teacher_dim}] for taps {TAPS}")
    if (ids.ndim != 3 or ids.shape[:2] != tokens.shape or scores.shape != ids.shape
            or not top_k <= ids.size(-1) <= vocab):
        raise ValueError("expected matching top_ids/top_logits [N,T,K'] with top_k <= K' <= vocab")
    tags = data.get("on_policy")
    if tags is None:
        tags = torch.zeros(n, dtype=torch.bool)
    if tags.shape != (n,) or tags.dtype != torch.bool:
        raise ValueError("expected bool on_policy [N]")
    for key, x in (("tokens", tokens), ("top_ids", ids)):
        if x.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{key} must be int32 or int64")
    for key, x in (("hidden", hidden), ("top_logits", scores)):
        if not x.is_floating_point():
            raise ValueError(f"{key} must be floating point")
        for chunk in x.view(-1).split(1 << 20):
            if not torch.isfinite(chunk.float()).all():
                raise ValueError(f"{key} contains nonfinite values in trainer precision")
    stop = (tokens == eos) | (tokens == pad)
    if (((tokens < 0) | (tokens >= vocab)) & ~stop).any():
        raise ValueError("token outside vocabulary")
    if (stop[:, :-1] & (tokens[:, 1:] != pad)).any():
        raise ValueError("only padding may follow EOS or pad")
    if ids.min() < 0 or ids.max() >= vocab:
        raise ValueError("teacher id outside vocabulary")
    if (scores[..., 1:] > scores[..., :-1]).any():
        raise ValueError("teacher scores must be nonincreasing")
    for block in ids.view(-1, ids.size(-1)).split(4096):
        if (block.sort().values.diff() == 0).any():
            raise ValueError("duplicate teacher id")
    return dict(data, on_policy=tags)


def write_shard(path, data, **schema):
    """Validate before atomically replacing a single .pt file."""
    path = Path(path)
    if path.suffix != ".pt":
        raise ValueError("shard path must end in .pt")
    data = validate_shard(data, **schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            torch.save(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_shard(path, **schema):
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    try:
        return validate_shard(data, **schema)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def merge_shards(shards):
    """Concatenate validated dictionaries without casting or truncating."""
    if not shards:
        raise ValueError("no shards to merge")
    for key in FIELDS:
        first = shards[0][key]
        if any(d[key].shape[1:] != first.shape[1:] or d[key].dtype != first.dtype
               for d in shards[1:]):
            raise ValueError(f"incompatible {key} shape or dtype across shards")
    return {key: torch.cat([d[key] for d in shards]) for key in FIELDS}


def split_shard(data, heldout=0.1, seed=42, eos=2, pad=11):
    """Reserve a fraction of unique token sequences, independent of input order."""
    if not 0 < heldout < 1:
        raise ValueError("heldout fraction must be between zero and one")
    keys = []
    for row in data["tokens"]:
        end = ((row == eos) | (row == pad)).nonzero()
        length = int(end[0, 0]) if end.numel() else len(row)
        digest = hashlib.sha256(f"{seed}:".encode())
        digest.update(row[:length].long().numpy().tobytes())
        keys.append(digest.digest())
    unique = sorted(set(keys))
    if len(unique) < 2:
        raise ValueError("split requires at least two distinct sequences")
    count = max(1, min(len(unique) - 1, round(heldout * len(unique))))
    reserved = set(unique[:count])
    mask = torch.tensor([key in reserved for key in keys])
    return tuple({k: v[select] for k, v in data.items()} for select in (~mask, mask))


def smoke():
    if __package__:
        from . import train_nano_multistep_draft as trainer
    else:
        import train_nano_multistep_draft as trainer

    assert trainer.TAPS == TAPS
    schema = dict(teacher_dim=4, vocab=32, top_k=2, eos=2, pad=11)
    args = argparse.Namespace(**schema, depth=2, anchors=2, batch=2, on_policy=.35)
    tokens = torch.tensor([[i, 5, 6, 7, 8, 2, 11] for i in (3, 4, 3, 9, 10)])
    tokens[2, 5] = 11
    data = dict(tokens=tokens, hidden=torch.arange(420).float().view(5, 7, 3, 4),
                top_ids=torch.tensor([4, 6, 8], dtype=torch.int32).repeat(5, 7, 1),
                top_logits=torch.tensor([3., 1., 0.]).repeat(5, 7, 1),
                on_policy=torch.tensor([True, False, False, True, False]))
    with tempfile.TemporaryDirectory() as root:
        paths = [Path(root) / f"{i}.pt" for i in range(2)]
        for path, rows in zip(paths, (slice(None, 2), slice(2, None))):
            write_shard(path, {k: v[rows].clone() for k, v in data.items()}, **schema)
        for key, index, value in (
                ("hidden", (0, 0, 0, 0), float("nan")),
                ("top_logits", (0, 0, 0), float("inf")),
                ("top_ids", (0, 0, 2), 4), ("top_logits", (0, 0, 2), 2.),
                ("tokens", (0, 6), 7), ("tokens", (0, 1), 32)):
            bad = {k: v.clone() for k, v in data.items()}
            bad[key][index] = value
            try:
                write_shard(paths[0], bad, **schema)
            except ValueError:
                continue
            raise AssertionError(f"accepted invalid {key}")
        merged = merge_shards([load_shard(p, **schema) for p in paths])
        assert all(torch.equal(merged[k], data[k]) for k in FIELDS)
        parts = split_shard(merged, .5)
        reverse = split_shard({k: v.flip(0) for k, v in merged.items()}, .5)
        assert all(torch.equal(a[k], b[k].flip(0)) for a, b in zip(parts, reverse) for k in FIELDS)
        assert set(parts[0]["tokens"][:, 0].tolist()).isdisjoint(parts[1]["tokens"][:, 0].tolist())
        for name, part in zip(("train", "heldout"), parts):
            path = Path(root) / name / "shard.pt"
            write_shard(path, part, **schema)
            loaded = load_shard(path, **schema)
            assert all(torch.equal(loaded[k], part[k]) for k in FIELDS)
            captures = trainer.Captures([loaded], args)
            assert sum(map(len, captures.pools)) == len(part["tokens"])
            taps, inputs, ids, scores, targets = captures.batch(random.Random(42))
            assert taps.shape == (2, 2, 3, 4) and inputs.shape == targets.shape == (2, 2, 2)
            assert ids.shape == scores.shape == (2, 2, 2, 2)
            print(f"{name}: {len(part['tokens'])} rows, Captures.batch OK")
    print("PASS CPU: atomic write, validation, merge, deterministic disjoint split, trainer round-trip")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("command", nargs="?", choices=("validate", "merge", "split"))
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--heldout", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-dim", type=int, default=3072)
    parser.add_argument("--vocab", type=int, default=262144)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--eos", type=int, default=2)
    parser.add_argument("--pad", type=int, default=11)
    a = parser.parse_args()
    if a.smoke:
        return smoke()
    if not a.command or not a.inputs or (a.command != "validate" and not a.out):
        parser.error("provide a command, input shards or directories, and --out for merge/split")
    paths = [p for src in a.inputs for p in (sorted(src.glob("*.pt")) if src.is_dir() else [src])]
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        parser.error("expected one or more distinct input shards")
    if a.command != "validate" and a.out.exists():
        parser.error("choose a new output file or split directory")
    schema = dict(teacher_dim=a.teacher_dim, vocab=a.vocab, top_k=a.top_k, eos=a.eos, pad=a.pad)
    try:
        shards = [load_shard(path, **schema) for path in paths]
        print(f"validated {len(paths)} shards, {sum(len(d['tokens']) for d in shards)} rows")
        if a.command == "validate":
            return
        merged = merge_shards(shards)
        if a.command == "merge":
            write_shard(a.out, merged, **schema)
        else:
            parts = split_shard(merged, a.heldout, a.seed, a.eos, a.pad)
            for name, part in zip(("train", "heldout"), parts):
                write_shard(a.out / name / "shard.pt", part, **schema)
                print(f"{name}: {len(part['tokens'])} rows")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
