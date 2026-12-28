"""Train a recurrent, teacher-forced Nano block drafter from offline captures.

  python tools/train_nano_multistep_draft.py --smoke
  python tools/train_nano_multistep_draft.py --data captures --out draft.pt --device cuda
  # Repeat with --resume to continue to the requested total --steps.

--data is one torch.save dictionary or a directory of *.pt shards (keep output
elsewhere). Use contiguous CPU tensors in the default zip serialization:
  tokens [N,T] integer, right padded, one sequence per row
  hidden [N,T,3,H] floating, post-layer taps in order 2,20,39 (zero-based)
  top_ids [N,T,K'] integer, distinct, descending by teacher score
  top_logits [N,T,K'] floating raw scores, K' >= --top-k
  on_policy [N] optional bool, true for captured on-policy continuations.
At t, hidden includes tokens[t] and teacher scores predict tokens[t+1].
Only the anchor's hidden is used. Subsequent inputs are recorded tokens.
The first EOS or pad ends a row, with the terminator itself excluded.
Sampling mixes tagged sequences with replacement, then draws distinct anchors
per sequence. Keep captures and settings fixed across resumes.

The output is an FP32 training checkpoint. The size guard estimates packed
matrix payload only (plus FP32 vectors), not training memory or a quantized
export. Deployment still requires conversion and separate qualification.
"""
import argparse
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


TAPS = (2, 20, 39)


class Draft(nn.Module):
    def __init__(self, teacher_dim, width, vocab, layers):
        super().__init__()
        self.fuse = nn.Sequential(nn.RMSNorm(3 * teacher_dim),
                                  nn.Linear(3 * teacher_dim, width, bias=False),
                                  nn.RMSNorm(width))
        self.embedding = nn.Embedding(vocab, width)
        self.decoder = nn.GRU(width, width, layers, batch_first=True)
        self.norm = nn.RMSNorm(width)

    def forward(self, taps, inputs):
        # Flatten sequence and anchor axes. Each anchor has independent state.
        state = self.fuse(taps.flatten(-2)).reshape(-1, self.embedding.embedding_dim)
        state = state.unsqueeze(0).repeat(self.decoder.num_layers, 1, 1)
        x = self.embedding(inputs.reshape(-1, inputs.size(-1)))
        decoded, _ = self.decoder(x, state)
        return F.linear(self.norm(decoded), self.embedding.weight)


def packed_bytes(model, fmt):
    total = 0
    for p in model.parameters():  # tied embedding counted once
        if p.ndim == 1:
            total += 4 * p.numel()
        elif fmt == "mxfp4":
            total += p.size(0) * math.ceil(p.size(1) / 32) * 17
        else:
            total += p.numel() + 4 * p.size(0)  # one FP32 scale per FP8 row
    return total


def objective(logits, ids, scores, targets, boost=1.5, margin_weight=0.0):
    """Weighted mean over positions, then over anchors. All reductions FP32."""
    logits = logits.float()
    ids = ids.reshape(*logits.shape[:-1], -1)
    scores = scores.reshape_as(ids).float()
    targets = targets.reshape(*logits.shape[:-1], 1)
    log_q = F.log_softmax(scores, dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    kl = (log_q.exp() * (log_q - log_p.gather(-1, ids))).sum(-1)
    gold = log_p.gather(-1, targets)
    loss = 0.70 * kl - 0.30 * gold.squeeze(-1)
    if margin_weight:
        values, indices = logits.topk(2, dim=-1)
        rival = torch.where(indices[..., :1] == targets, values[..., 1:], values[..., :1])
        loss = loss + margin_weight * F.relu(1 + rival - logits.gather(-1, targets)).squeeze(-1)
    weights = 0.85 ** torch.arange(logits.size(1), device=logits.device, dtype=torch.float32)
    weights[0] *= boost
    return (loss * weights).sum(-1).mean() / weights.sum()


def anchor_counts(tokens, depth, eos, pad):
    stop = (tokens == eos) | (tokens == pad)
    lengths = (~stop).long().cumprod(1).sum(1)
    return (lengths - depth).clamp_min(0)


class Captures:
    def __init__(self, shards, a):
        self.shards = shards
        self.a = a
        self.pools = ([], [])
        for i, d in enumerate(shards):
            tokens = d["tokens"]
            n, t = tokens.shape
            tags = d.get("on_policy", torch.zeros(n, dtype=torch.bool))
            if (d["hidden"].shape != (n, t, 3, a.teacher_dim)
                    or d["top_ids"].ndim != 3 or d["top_ids"].shape[:2] != (n, t)
                    or d["top_ids"].shape != d["top_logits"].shape
                    or d["top_ids"].size(-1) < a.top_k
                    or tags.shape != (n,) or tags.dtype != torch.bool
                    or tokens.dtype not in (torch.int32, torch.int64)
                    or d["top_ids"].dtype not in (torch.int32, torch.int64)
                    or not d["hidden"].is_floating_point()
                    or not d["top_logits"].is_floating_point()):
                raise ValueError(f"invalid capture schema in shard {i}")
            counts = anchor_counts(tokens, a.depth, a.eos, a.pad)
            for row, count in enumerate(counts.tolist()):
                if count >= a.anchors:
                    self.pools[int(tags[row])].append((i, row, count))
        if not any(self.pools):
            raise ValueError("no rows with enough complete distinct anchors")
        self.rate = a.on_policy if all(self.pools) else float(bool(self.pools[1]))

    def batch(self, rng):
        a = self.a
        samples = []
        for _ in range(a.batch):
            pool = self.pools[int(rng.random() < self.rate)]
            i, row, count = rng.choice(pool)
            d = self.shards[i]
            starts = torch.tensor(rng.sample(range(count), a.anchors))
            pos = starts[:, None] + torch.arange(a.depth)
            tok = d["tokens"][row]
            samples.append((d["hidden"][row, starts].float(), tok[pos].long(),
                            d["top_ids"][row, :, :a.top_k][pos].long(),
                            d["top_logits"][row, :, :a.top_k][pos].float(),
                            tok[pos + 1].long()))
        batch = tuple(torch.stack(field) for field in zip(*samples))
        for field in (batch[1], batch[2], batch[4]):
            if field.min() < 0 or field.max() >= a.vocab:
                raise ValueError("capture token outside vocabulary")
        if (batch[2].sort().values.diff() == 0).any():
            raise ValueError("duplicate teacher id")
        return batch


def train(a):
    paths = sorted(a.data.glob("*.pt")) if a.data.is_dir() else [a.data]
    if a.out.resolve() in {p.resolve() for p in paths} or (
            a.data.is_dir() and a.out.resolve().parent == a.data.resolve()):
        raise ValueError("keep checkpoint outside the capture directory")
    if a.out.exists() and not a.resume:
        raise FileExistsError("checkpoint exists, use --resume or another --out")
    data = Captures([torch.load(p, map_location="cpu", mmap=True, weights_only=True)
                     for p in paths], a)
    print(f"eligible rows offline/on-policy={tuple(map(len, data.pools))} "
          f"effective on-policy probability={data.rate:g}", flush=True)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    with torch.device("meta"):
        model = Draft(a.teacher_dim, a.width, a.vocab, a.layers)
    size = packed_bytes(model, a.format) / 2**30
    print(f"estimated {a.format} payload {size:.4f} GiB", flush=True)
    if size > 0.90:
        raise ValueError("estimated payload exceeds 0.90 GiB")
    model = Draft(a.teacher_dim, a.width, a.vocab, a.layers).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    config = {k: v for k, v in vars(a).items()
              if k not in ("data", "out", "resume", "steps", "device", "save_every", "smoke")}
    config["taps"] = TAPS
    start = 0
    if a.resume:
        ck = torch.load(a.out, map_location="cpu", weights_only=True)
        if ck["config"] != config:
            raise ValueError("checkpoint configuration mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        rng.setstate(ck["rng"])
        start = ck["step"]
        del ck
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(start + 1, a.steps + 1):
        taps, inputs, ids, scores, targets = (x.to(a.device) for x in data.batch(rng))
        opt.zero_grad(set_to_none=True)
        loss = objective(model(taps, inputs), ids, scores, targets, a.boost, a.margin_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == start + 1 or step % 100 == 0 or step == a.steps:
            print(f"step={step} loss={loss.detach().item():.6f}", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            tmp = a.out.with_name(a.out.name + ".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                            step=step, config=config, rng=rng.getstate()), tmp)
            tmp.replace(a.out)


def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    ids = torch.tensor([[[0, 1], [0, 1]]])
    scores = torch.tensor([[[3., 1.], [3., 1.]]]).log()
    gold = torch.tensor([[0, 2]])
    x = torch.tensor([[[.75, .25, 0.], [.375, .125, .5]]]).log().requires_grad_()
    # Matching shortlist with zero leakage has zero KL. Half the mass
    # outside the same shortlist adds log(2), even at identical relative odds.
    loss = objective(x, ids, scores, gold)
    expected = (1.5 * .30 * math.log(4 / 3) + .85 * math.log(2)) / (1.5 + .85)
    torch.testing.assert_close(loss, torch.tensor(expected))
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad[0, 0, 2] == 0 and x.grad[0, 1, 2] > 0
    a = argparse.Namespace(depth=3, anchors=2, batch=2, teacher_dim=4, vocab=12,
                           top_k=2, eos=2, pad=11, on_policy=.35)
    tokens = torch.tensor([[1, 3, 4, 5, 6, 2, 2], [1, 3, 2, 4, 5, 6, 7],
                           [1, 4, 5, 6, 7, 11, 11], [2] * 7])
    assert anchor_counts(tokens, 3, 2, 11).tolist() == [2, 0, 2, 0]
    d = dict(tokens=tokens, hidden=torch.randn(4, 7, 3, 4),
             top_ids=torch.tensor([3, 4]).expand(4, 7, 2),
             top_logits=torch.randn(4, 7, 2), on_policy=torch.tensor([False, False, True, True]))
    data = Captures([d], a)
    assert data.rate == .35 and list(map(len, data.pools)) == [1, 1]
    taps, inputs, ids, scores, targets = data.batch(random.Random(7))
    assert taps.shape == (2, 2, 3, 4) and ids.shape == (2, 2, 3, 2)
    assert targets.shape == inputs.shape == (2, 2, 3)
    assert (inputs[:, 0, 0] != inputs[:, 1, 0]).all()
    assert torch.equal(inputs[..., 1:], targets[..., :-1])
    assert not ((targets == 2) | (targets == 11)).any()
    model = Draft(4, 8, 12, 2)
    logits = model(taps, inputs)
    assert logits.shape == (4, 3, 12)
    objective(logits, ids, scores, targets, margin_weight=.1).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    print("PASS CPU: weighted KL/CE, leakage, EOS/pad, tagged anchors, shapes, gradients")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, default=Path("draft.pt"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--format", choices=["mxfp4", "fp8"], default="mxfp4")
    defaults = dict(teacher_dim=3072, width=1024, vocab=262144, layers=1, depth=3,
                    anchors=4, batch=2, top_k=16, steps=50000, save_every=1000)
    for name, value in defaults.items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eos", type=int, default=2)
    p.add_argument("--pad", type=int, default=11)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--boost", type=float, default=1.5)
    p.add_argument("--margin-weight", type=float, default=0.)
    p.add_argument("--on-policy", type=float, default=.35)
    a = p.parse_args()
    if a.smoke:
        smoke()
        return
    if not a.data or any(getattr(a, k) < 1 for k in defaults):
        p.error("provide --data and positive dimensions, steps and save interval")
    if (a.vocab < 2 or a.top_k > a.vocab or not 0 <= a.on_policy <= 1
            or not 0 < a.lr < math.inf or not 1 <= a.boost < math.inf
            or not 0 <= a.margin_weight < math.inf):
        p.error("invalid vocabulary, shortlist, sampling probability or loss settings")
    train(a)


if __name__ == "__main__":
    main()
