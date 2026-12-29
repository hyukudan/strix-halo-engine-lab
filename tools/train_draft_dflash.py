"""Train DFlash from Nano .pt captures (see train_nano_multistep_draft).

--out names the resumable checkpoint. --resume continues to total --steps
(keep the same horizon for cosine replay). Final exports use .fp16.bin and
.mxfp4.bin alongside it. They use Nano V2 framing with a DFlash-specific
manifest, requiring a DFlash reader. EMA, when enabled, is the export model.
"""
import argparse
import hashlib
import json
import math
import random
import struct
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
from torch.nn import functional as F

if __package__:
    from .draft_dflash import DFlashBlockDrafter, parallel_loss
    from .train_nano_multistep_draft import Captures, TAPS, learning_rate
else:
    from draft_dflash import DFlashBlockDrafter, parallel_loss
    from train_nano_multistep_draft import Captures, TAPS, learning_rate


@contextmanager
def atomic_file(path):
    f = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            yield f
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def pack_mxfp4(x):
    """One E8M0 scale per row group, nearest E2M1 with ties to even."""
    groups = F.pad(x, (0, -x.size(1) % 32)).reshape(-1, 32)
    exponent = (groups.abs().amax(1, keepdim=True).log2().floor() - 2).clamp(-127, 127)
    values = groups / exponent.exp2()
    mag = values.abs()
    codes = torch.bucketize(mag, x.new_tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.]))
    for tie in (.75, 1.75, 3.5):
        codes += mag == tie
    codes = codes.byte() | ((values < 0).byte() << 3)
    return torch.cat(((exponent + 127).byte(), codes[:, :16] | (codes[:, 16:] << 4)), 1)


def export(path, state, a, fmt):
    table = {}
    digest = hashlib.sha256()
    with atomic_file(path) as f:
        f.write(bytes(8192))
        for name, weight in state.items():
            offset = f.tell()
            packed = weight.ndim == 2 and fmt == "mxfp4"
            dtype = "float32" if weight.ndim == 1 else "float16"
            entry = dict(offset=offset, shape=list(weight.shape), dtype=dtype)
            if packed:
                entry.update(dtype="mxfp4", block_elements=32, row_padding="zero",
                             block="E8M0 then 16 E2M1 bytes, low i high i+16")
            # Bound scratch memory even for the full vocabulary table.
            for chunk in weight.detach().split(max(1, 1048576 // weight.size(-1))):
                x = chunk.cpu().float()
                if not x.isfinite().all() or (not packed and dtype == "float16"
                                               and x.abs().max() > 65504):
                    raise ValueError(f"unrepresentable tensor {name}")
                if packed:
                    raw = pack_mxfp4(x).numpy().tobytes()
                else:
                    raw = x.numpy().astype("<f4" if dtype == "float32" else "<f2").tobytes()
                f.write(raw)
                digest.update(raw)
            entry["nbytes"] = f.tell() - offset
            table[name] = entry
            pad = bytes(-f.tell() % 256)
            f.write(pad)
            digest.update(pad)
        arch_id = "DFlashBlockDrafterLA" if getattr(a, "live_align", False) else "DFlashBlockDrafter"
        manifest = dict(magic="NANODRFT", version=2, arch_id=arch_id,
                        alignment=256, byte_order="little", order="C", format=fmt,
                        file_bytes=f.tell(), tensors=table, sha256=digest.hexdigest(),
                        header_sha256="0" * 64, output_weight="embedding.weight",
                        taps=TAPS, teacher_dim=a.teacher_dim, vocab=a.vocab,
                        vocab_rank=a.rank, width=a.hidden, layers=a.n_layers,
                        heads=8, block_size=a.block_size)

        def header():
            data = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode()
            if len(data) > 8192 - 16:
                raise ValueError("tensor manifest exceeds Nano V2 header capacity")
            return (struct.pack("<8sII", b"NANODRFT", 2, len(data)) + data).ljust(8192, b"\0")

        manifest["header_sha256"] = hashlib.sha256(header()).hexdigest()
        f.seek(0)
        f.write(header())


def captures(a):
    if a.smoke:
        tokens = torch.arange(a.block_size + 1 + int(a.live_align))[None] + 1
        ids = (tokens[..., None] + torch.arange(1, a.top_k + 1)) % a.vocab
        shards = [dict(tokens=tokens, hidden=torch.randn(1, tokens.size(1), 3, a.teacher_dim),
                       top_ids=ids, top_logits=-torch.arange(a.top_k).float().expand_as(ids))]
    else:
        paths = sorted(a.data.glob("*.pt")) if a.data.is_dir() else [a.data]
        if a.out.resolve() in {p.resolve() for p in paths} or (
                a.data.is_dir() and a.out.resolve().parent == a.data.resolve()):
            raise ValueError("keep checkpoint outside the capture directory")
        shards = [torch.load(p, map_location="cpu", mmap=True, weights_only=True) for p in paths]
        if shards:
            a.teacher_dim = shards[0]["hidden"].size(-1)
            a.top_k = min(d["top_ids"].size(-1) for d in shards)
    return Captures(shards, a)


def train(a):
    if a.out.exists() and not a.resume:
        raise FileExistsError("checkpoint exists, use --resume or change --out")
    if a.smoke:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(a.seed)
    rng = random.Random(a.seed)
    data = captures(a)
    model = DFlashBlockDrafter(a.teacher_dim, a.vocab, a.hidden, a.n_layers,
                               a.block_size, a.rank or None).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    config = {k: v for k, v in vars(a).items() if k not in
              ("out", "data", "resume", "steps", "device", "log_every", "save_every", "export")}
    start = 0
    ema = None
    if a.resume:
        ck = torch.load(a.out, map_location="cpu", weights_only=True)
        if ck["config"] != config or ck["step"] > a.steps:
            raise ValueError("incompatible configuration or earlier target step")
        start = ck["step"]
        model.load_state_dict(ck.get("raw_model", ck["model"]))
        opt.load_state_dict(ck["optimizer"])
        rng.setstate(ck["rng"])
        if a.ema_decay:
            ema = {k: v.to(a.device) for k, v in ck["model"].items()}
        del ck
    elif a.ema_decay:
        ema = {k: v.clone() for k, v in model.state_dict().items()}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(start + 1, a.steps + 1):
        lr = learning_rate(a, step)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = 0.
        for _ in range(a.grad_accum):
            taps, inputs, ids, scores, targets = (x.to(a.device) for x in data.batch(rng))
            loss = parallel_loss(model(taps, inputs, live_align=a.live_align), targets, ids=ids, scores=scores,
                                 kl_weight=.7, kl_temp=a.kl_temp, fredraft=a.fredraft,
                                 eal_weight=a.eal_weight) / a.grad_accum
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if ema:
            for name, value in model.state_dict().items():
                ema[name].lerp_(value, 1 - a.ema_decay)
        if a.log_every and (step % a.log_every == 0 or step == a.steps):
            print(f"step={step} loss={total.item():.7f} lr={lr:.6g}", flush=True)
        if step == a.steps or (a.save_every and step % a.save_every == 0):
            ck = dict(config=config, step=step, model=ema or model.state_dict(),
                      optimizer=opt.state_dict(), rng=rng.getstate())
            if ema:
                ck["raw_model"] = model.state_dict()
            with atomic_file(a.out) as f:
                torch.save(ck, f)
    for fmt in ("fp16", "mxfp4"):
        if a.export in ("both", fmt):
            export(a.out.with_suffix(f".{fmt}.bin"), ema or model.state_dict(), a, fmt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path)
    source.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--block-size", type=int, choices=(4, 8), default=4)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    p.add_argument("--live-align", action="store_true", help="train and export one-pass DFlash v14")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fredraft", action="store_true")
    p.add_argument("--export", choices=("both", "none", "fp16", "mxfp4"), default="both")
    for key, default in dict(steps=None, hidden=None, n_layers=None, rank=None, vocab=None,
                             grad_accum=1, batch=2, warmup_steps=0, seed=42, eos=2, pad=11,
                             save_every=1000, log_every=1).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    p.add_argument("--lr", type=float)
    p.add_argument("--ema-decay", type=float, default=0.)
    p.add_argument("--eal-weight", type=float, default=0.)
    p.add_argument("--kl-temp", type=float, default=1.)
    a = p.parse_args()
    defaults = (6, 32, 1, 16, 32, .01) if a.smoke else (50000, 1024, 2, 512, 262144, .0002)
    for key, value in zip(("steps", "hidden", "n_layers", "rank", "vocab", "lr"), defaults):
        if getattr(a, key) is None:
            setattr(a, key, value)
    if (min(a.steps, a.batch, a.grad_accum, a.n_layers, a.hidden, a.vocab) < 1
            or min(a.rank, a.warmup_steps, a.log_every, a.save_every) < 0 or a.hidden % 8
            or not 0 <= a.ema_decay < 1 or not 0 < a.lr < math.inf
            or not 0 < a.kl_temp < math.inf or not 0 <= a.eal_weight < math.inf):
        p.error("invalid training settings (hidden must be divisible by 8, rank 0 means full)")
    vars(a).update(depth=a.block_size, anchors=1, min_anchor=0,
                   max_anchor=None, on_policy=.35, min_lr_ratio=.1)
    if a.smoke:
        if a.device != "cpu" or a.vocab <= a.block_size + 1 + int(a.live_align):
            p.error("smoke requires CPU and vocab > block_size + 1")
        vars(a).update(teacher_dim=12, top_k=4, eos=-1, pad=-1)
    if a.out is None:
        if not a.smoke or a.resume:
            p.error("--out required for captures or resume")
        with TemporaryDirectory() as tmp:
            a.out = Path(tmp) / "smoke.pt"
            train(a)
    else:
        train(a)


if __name__ == "__main__":
    main()
