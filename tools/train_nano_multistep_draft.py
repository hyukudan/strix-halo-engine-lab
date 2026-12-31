"""Train a recurrent, teacher-forced Nano block drafter from offline captures.

  python tools/train_nano_multistep_draft.py --smoke
  python tools/train_nano_multistep_draft.py --data captures --out draft.pt --device cuda
  # Repeat with --resume to continue to the requested total --steps.

--data is one torch.save dictionary or a directory of *.pt shards (keep output
elsewhere). Append one shard with --extra-data. Use contiguous CPU tensors in the default zip serialization:
  tokens [N,T] integer, right padded, one sequence per row
  hidden [N,T,3,H] floating, post-layer taps in order 2,20,39 (zero-based)
  top_ids [N,T,K'] integer, distinct, descending by teacher score
  top_logits [N,T,K'] floating raw scores, K' >= --top-k
  on_policy [N] optional bool, true for captured on-policy continuations.
At t, hidden includes tokens[t] and teacher scores predict tokens[t+1].
Only the anchor's hidden is used. Subsequent inputs are recorded tokens.
By default supervision starts at t+1. With --live-align, tokens[t] warms
the GRU and the depth supervised targets run from t+2 through t+depth+1.
The first EOS or pad ends a row, with the terminator itself excluded.
Sampling mixes tagged sequences with replacement, then draws distinct anchors
per sequence. Keep captures and settings fixed across resumes.

Steps, warmup and intervals count optimizer updates, each sampling batch *
grad_accum rows. Keep total steps fixed for a reproducible cosine schedule.
With --save-ema, model contains EMA weights for evaluation/export and
raw_model holds the optimizer's weights for resume. Otherwise model stays raw.
Interval agreement measures the teacher winner in the draft's top 1/3
across all teacher-forced positions. Depth losses exclude depth weights.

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


if __package__:
    from . import draft_losses_2026 as losses
else:
    import draft_losses_2026 as losses


TAPS = (2, 20, 39)
OPTION_DEFAULTS = dict(fredraft=False, eal_weight=0., vat_weight=0., residual_target=False)
LEGACY_DEFAULTS = dict(live_align=False, min_anchor=0, max_anchor=None,
                       grad_accum=1, lr_schedule="constant", warmup_steps=0,
                       min_lr_ratio=0., ema_decay=0., kl_temp=1., scheduled_noise=0.)


class Draft(nn.Module):
    def __init__(self, teacher_dim, width, vocab, layers, residual_target=False):
        super().__init__()
        self.residual_target = residual_target
        self.fuse = nn.Sequential(nn.RMSNorm(3 * teacher_dim),
                                  nn.Linear(3 * teacher_dim, width, bias=False),
                                  nn.RMSNorm(width))
        self.embedding = nn.Embedding(vocab, width)
        self.decoder = nn.GRU(width, width, layers, batch_first=True)
        self.norm = nn.RMSNorm(width)

    def forward(self, taps, inputs, live_align=False, return_hidden=False):
        # Flatten sequence and anchor axes. Each anchor has independent state.
        state = self.fuse(taps.flatten(-2)).reshape(-1, self.embedding.embedding_dim)
        state = state.unsqueeze(0).repeat(self.decoder.num_layers, 1, 1)
        x = self.embedding(inputs.reshape(-1, inputs.size(-1)))
        decoded, _ = self.decoder(x, state)
        if live_align:
            decoded = decoded[:, 1:]  # Keep the warm-up in the recurrent gradient path.
        if self.residual_target:
            # The same fused target anchor bypasses recurrence at every depth.
            decoded = decoded + state[0, :, None, :]
        hidden = self.norm(decoded)
        logits = F.linear(hidden, self.embedding.weight)
        return (logits, hidden) if return_hidden else logits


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


def objective(logits, ids, scores, targets, boost=1.5, margin_weight=0.0,
              kl_temp=1., metrics=None, *, fredraft=False, eal_weight=0.,
              vat_weight=0., vat_head=None, hidden=None):
    """Weighted mean over positions, then over anchors. All reductions FP32."""
    logits = logits.float()
    ids = ids.reshape(*logits.shape[:-1], -1)
    scores = scores.reshape_as(ids).float()
    targets = targets.reshape(*logits.shape[:-1], 1)
    log_q = F.log_softmax(scores if kl_temp == 1 else scores / kl_temp, dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    soft_p = log_p if kl_temp == 1 else F.log_softmax(logits / kl_temp, dim=-1)
    kl = (log_q.exp() * (log_q - soft_p.gather(-1, ids))).sum(-1)
    if kl_temp != 1:
        kl = kl * kl_temp**2
    gold = log_p.gather(-1, targets)
    loss = 0.70 * kl - 0.30 * gold.squeeze(-1)
    if margin_weight:
        values, indices = logits.topk(2, dim=-1)
        rival = torch.where(indices[..., :1] == targets, values[..., 1:], values[..., :1])
        loss = loss + margin_weight * F.relu(1 + rival - logits.gather(-1, targets)).squeeze(-1)
    weights = 0.85 ** torch.arange(logits.size(1), device=logits.device, dtype=torch.float32)
    weights[0] *= boost
    verifier = ids[..., 0]  # Sorted teacher shortlist, independent of recorded text.
    if fredraft:
        accept = log_p.detach().gather(-1, ids[..., :1]).squeeze(-1).exp()
        weights = weights * losses.prefix_survival_weights(accept)
        mean = (loss * weights).sum() / weights.sum()
    else:
        mean = (loss * weights).sum(-1).mean() / weights.sum()
    if eal_weight:
        mean = mean + eal_weight * losses.eal_greedy_surrogate_loss(logits, verifier)
    if vat_weight:
        mean = mean + vat_weight * losses.vat_aux_head_loss(
            vat_head, hidden, logits.argmax(-1), verifier)
    if metrics is not None:
        with torch.no_grad():
            best = logits.topk(min(3, logits.size(-1)), dim=-1).indices
            hits = best == ids[..., :1]
            metrics[0] += mean
            metrics[1:-2] += loss.mean(0)
            metrics[-2] += hits[..., 0].float().mean()
            metrics[-1] += hits.any(-1).float().mean()
    return mean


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
            counts = anchor_counts(tokens, a.depth + int(a.live_align), a.eos, a.pad)
            if a.max_anchor is not None:
                counts = counts.clamp_max(a.max_anchor + 1)
            counts = (counts - a.min_anchor).clamp_min(0)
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
            starts = torch.tensor(rng.sample(range(count), a.anchors)) + a.min_anchor
            inputs = starts[:, None] + torch.arange(a.depth + int(a.live_align))
            pos = inputs[:, int(a.live_align):]  # Teacher at p predicts token p+1.
            tok = d["tokens"][row]
            samples.append((d["hidden"][row, starts].float(), tok[inputs].long(),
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


def learning_rate(a, step):
    if step <= a.warmup_steps:
        return a.lr * step / a.warmup_steps
    if a.lr_schedule == "constant" or a.steps == 1:
        return a.lr
    peak = max(1, a.warmup_steps)
    progress = (step - peak) / (a.steps - peak)
    cosine = .5 * (1 + math.cos(math.pi * progress))
    return a.lr * (a.min_lr_ratio + (1 - a.min_lr_ratio) * cosine)


def train(a):
    paths = sorted(a.data.glob("*.pt")) if a.data.is_dir() else [a.data]
    if getattr(a, "extra_data", None):
        paths.append(a.extra_data)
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
    model = Draft(a.teacher_dim, a.width, a.vocab, a.layers, a.residual_target).to(a.device)
    params = list(model.parameters())
    vat_head = None
    if a.vat_weight:
        vat_head = nn.Linear(a.width, 1).to(a.device)
        params.extend(vat_head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)
    config = {k: v for k, v in vars(a).items()
              if k not in ("data", "extra_data", "out", "resume", "steps", "device", "save_every",
                           "smoke", "log_every", "save_ema")}
    for key, default in OPTION_DEFAULTS.items():
        if config[key] == default:
            del config[key]  # Preserve the incumbent checkpoint schema when disabled.
    config["taps"] = TAPS
    noise = torch.Generator().manual_seed(a.seed) if a.scheduled_noise else None
    ema = None
    start = 0
    if a.resume:
        ck = torch.load(a.out, map_location="cpu", weights_only=True)
        if {**LEGACY_DEFAULTS, **ck["config"]} != config:
            raise ValueError("checkpoint configuration mismatch")
        model.load_state_dict(ck.get("raw_model", ck["model"]))
        if a.ema_decay:
            saved = ck["model"] if "raw_model" in ck else ck["ema"]
            ema = {k: v.to(a.device) for k, v in saved.items()}
            del saved
        if noise is not None:
            noise.set_state(ck["noise_rng"])
        if vat_head is not None:
            vat_head.load_state_dict(ck["vat_head"])
        opt.load_state_dict(ck["optimizer"])
        rng.setstate(ck["rng"])
        start = ck["step"]
        del ck
    if a.ema_decay and ema is None:
        ema = {k: v.clone() for k, v in model.state_dict().items()}
    metrics = torch.zeros(a.depth + 3, device=a.device) if a.log_every else None
    count = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(start + 1, a.steps + 1):
        lr = learning_rate(a, step)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.
        for _ in range(a.grad_accum):
            taps, inputs, ids, scores, targets = data.batch(rng)
            if noise is not None:
                taps.add_(torch.randn(taps.shape, generator=noise), alpha=a.scheduled_noise)
            logits = model(taps.to(a.device), inputs.to(a.device), live_align=a.live_align,
                           return_hidden=vat_head is not None)
            hidden = None
            if vat_head is not None:
                logits, hidden = logits
            loss = objective(logits, ids.to(a.device), scores.to(a.device), targets.to(a.device),
                             a.boost, a.margin_weight, a.kl_temp, metrics,
                             fredraft=a.fredraft, eal_weight=a.eal_weight,
                             vat_weight=a.vat_weight, vat_head=vat_head, hidden=hidden)
            (loss if a.grad_accum == 1 else loss / a.grad_accum).backward()
            if metrics is None:
                step_loss = step_loss + loss.detach()
            del logits
            count += 1
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if ema is not None:
            for name, value in model.state_dict().items():
                ema[name].lerp_(value, 1 - a.ema_decay)
        if metrics is not None:
            if step % a.log_every == 0 or step == a.steps:
                mean, *depths, top1, top3 = (metrics / count).tolist()
                detail = " ".join(f"d{i}={v:.6f}" for i, v in enumerate(depths, 1))
                print(f"step={step} lr={lr:.6g} mean_loss={mean:.6f} {detail} "
                      f"top1={top1:.2%} top3={top3:.2%}", flush=True)
                metrics.zero_()
                count = 0
        elif step == start + 1 or step % 100 == 0 or step == a.steps:
            print(f"step={step} loss={step_loss.item() / a.grad_accum:.6f}", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            tmp = a.out.with_name(a.out.name + ".tmp")
            checkpoint = dict(model=model.state_dict(), optimizer=opt.state_dict(),
                              step=step, config=config, rng=rng.getstate())
            if vat_head is not None:
                checkpoint["vat_head"] = vat_head.state_dict()
            if noise is not None:
                checkpoint["noise_rng"] = noise.get_state()
            if a.save_ema:
                checkpoint["raw_model"], checkpoint["model"] = checkpoint["model"], ema
            elif ema is not None:
                checkpoint["ema"] = ema
            torch.save(checkpoint, tmp)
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
                           top_k=2, eos=2, pad=11, on_policy=.35, **OPTION_DEFAULTS, **LEGACY_DEFAULTS)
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

    a.live_align = True
    a.anchors = 1
    a.on_policy = 0.
    d["top_ids"] = torch.arange(7)[:, None].expand(7, 2).clone().repeat(4, 1, 1)
    d["top_ids"][..., 1] += 1
    data = Captures([d], a)
    assert data.pools == ([(0, 0, 1)], [(0, 2, 1)])
    taps, inputs, ids, scores, targets = data.batch(random.Random(7))
    for field, expected in zip((taps, inputs, ids, scores, targets),
                               (d["hidden"][0, 0], tokens[0, :4], d["top_ids"][0, 1:4],
                                d["top_logits"][0, 1:4], tokens[0, 2:5])):
        torch.testing.assert_close(field, expected.expand(2, 1, *expected.shape))
    model.zero_grad(set_to_none=True)
    logits = model(taps, inputs, live_align=True)
    assert logits.shape == (2, 3, 12)
    torch.testing.assert_close(logits, model(taps, inputs)[:, 1:])
    logits.retain_grad()
    objective(logits, ids, scores, targets).backward()
    assert (logits.grad.abs().sum(-1) > 0).all()
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in model.parameters())
    print("PASS CPU: live warm-up, shifted teacher and gold, EOS/pad, gradients at K=1,2,3")

    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        tokens[0, 5:] = torch.tensor([7, 8])
        a.min_anchor = a.max_anchor = 1
        data = Captures([d], a)
        assert data.pools == ([(0, 0, 1)], [])
        assert (data.batch(random.Random(7))[1][..., 0] == tokens[0, 1]).all()
        a.data, a.out = Path(tmp) / "data.pt", Path(tmp) / "draft.pt"
        torch.save(d, a.data)
        vars(a).update(width=8, layers=2, seed=7, format="mxfp4", device="cpu",
                       lr=2e-4, boost=1.5, margin_weight=0., save_every=1, steps=1, resume=False,
                       log_every=0, save_ema=False)
        train(a)
        a.resume, a.steps = True, 2
        train(a)
        ck = torch.load(a.out, map_location="cpu", weights_only=True)
        assert ck["step"] == 2 and ck["config"]["live_align"] is True
        assert ck["config"]["min_anchor"] == ck["config"]["max_anchor"] == 1
        a.live_align = False
        try:
            train(a)
        except ValueError as exc:
            assert str(exc) == "checkpoint configuration mismatch"
        else:
            raise AssertionError("accepted incompatible alignment")
        vars(a).update(LEGACY_DEFAULTS, resume=False, steps=1, out=Path(tmp) / "legacy.pt")
        train(a)
        ck = torch.load(a.out, map_location="cpu", weights_only=True)
        for key in LEGACY_DEFAULTS:
            del ck["config"][key]
        torch.save(ck, a.out)
        a.resume, a.steps = True, 2
        train(a)
        assert torch.load(a.out, map_location="cpu", weights_only=True)["step"] == 2
        vars(a).update(steps=5, warmup_steps=2, lr_schedule="cosine", min_lr_ratio=.1,
                       grad_accum=2, ema_decay=.9, save_ema=True, scheduled_noise=.01,
                       kl_temp=1.5, log_every=2, resume=False, out=Path(tmp) / "ema.pt")
        rates = [learning_rate(a, step) / a.lr for step in range(1, 6)]
        torch.testing.assert_close(rates, [.5, 1., .775, .325, .1])
        train(a)
        full = torch.load(a.out, weights_only=True)
        assert all(torch.isfinite(v).all() for v in full["model"].values())
        # Stop during warmup so the first two updates have the same LR in both runs.
        a.steps = 2
        a.out = Path(tmp) / "split.pt"
        train(a)
        split = torch.load(a.out, weights_only=True)
        a.steps, a.resume, a.save_ema = 3, True, False
        train(a)
        third = torch.load(a.out, weights_only=True)
        for key, raw in third["model"].items():
            torch.testing.assert_close(third["ema"][key], split["model"][key].lerp(raw, .1))
        # Replay from the warmup boundary with the original cosine horizon.
        torch.save(split, a.out)
        a.steps = 5
        train(a)
        resumed = torch.load(a.out, weights_only=True)
        for key, raw in resumed["model"].items():
            assert torch.equal(raw, full["raw_model"][key])
            assert torch.equal(resumed["ema"][key], full["model"][key])
        vars(a).update(fredraft=True, eal_weight=.25, vat_weight=.1, residual_target=True,
                       live_align=True, resume=False, save_ema=True, out=Path(tmp) / "all.pt")
        train(a)
        all_flags = torch.load(a.out, weights_only=True)
        assert all_flags["model"].keys() == full["model"].keys()
        a.steps, a.out = 2, Path(tmp) / "all_split.pt"
        train(a)
        a.steps, a.resume = 5, True
        train(a)
        replay = torch.load(a.out, weights_only=True)
        for group in ("model", "raw_model", "vat_head"):
            for key, value in all_flags[group].items():
                assert torch.equal(value, replay[group][key])
    print("PASS CPU: FreDraft, EAL, VAT, persistent residual and exact resume")
    print("PASS CPU: accumulation, cosine, warmup, EMA, temperature, noise and exact resume")
    print("PASS CPU: inclusive anchor range, aligned and legacy resume, mismatch rejection")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--extra-data", type=Path, help="additional capture shard")
    p.add_argument("--fredraft", action="store_true", help="weight by prior prefix survival")
    p.add_argument("--eal-weight", type=float, default=0., help="greedy accepted length loss")
    p.add_argument("--vat-weight", type=float, default=0., help="training-only survival head")
    p.add_argument("--residual-target", action="store_true",
                   help="add fused anchor before output norm at every depth (unsupported by V1)")
    p.add_argument("--out", type=Path, default=Path("draft.pt"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--live-align", action="store_true", help="warm up on t and supervise from t+2")
    p.add_argument("--min-anchor", type=int, default=0, help="first eligible t (zero-based, inclusive)")
    p.add_argument("--max-anchor", type=int, help="last eligible t (zero-based, inclusive)")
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
    p.add_argument("--grad-accum", type=int, default=1, help="microbatches per update")
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    p.add_argument("--warmup-steps", type=int, default=0, help="linear ramp to --lr")
    p.add_argument("--min-lr-ratio", type=float, default=0., help="final cosine LR / peak LR")
    p.add_argument("--ema-decay", type=float, default=0., help="EMA retention per update, 0 disables")
    p.add_argument("--save-ema", action="store_true", help="use EMA as checkpoint model")
    p.add_argument("--kl-temp", type=float, default=1., help="KL temperature with T squared scaling")
    p.add_argument("--scheduled-noise", type=float, default=0., help="Gaussian std on anchor taps")
    p.add_argument("--log-every", type=int, default=0, help="interval metrics, 0 keeps legacy logging")
    a = p.parse_args()
    if a.smoke:
        smoke()
        return
    if a.min_anchor < 0 or (a.max_anchor is not None and a.max_anchor < a.min_anchor):
        p.error("require 0 <= min-anchor <= max-anchor when bounded")
    if not a.data or any(getattr(a, k) < 1 for k in defaults):
        p.error("provide --data and positive dimensions, steps and save interval")
    if (a.vocab < 2 or a.top_k > a.vocab or not 0 <= a.on_policy <= 1
            or not 0 < a.lr < math.inf or not 1 <= a.boost < math.inf
            or not 0 <= a.eal_weight < math.inf or not 0 <= a.vat_weight < math.inf
            or not 0 <= a.margin_weight < math.inf):
        p.error("invalid vocabulary, shortlist, sampling probability or loss settings")
    if (a.grad_accum < 1 or a.log_every < 0 or not 0 <= a.warmup_steps <= a.steps
            or not 0 <= a.min_lr_ratio <= 1 or not 0 <= a.ema_decay < 1
            or not 0 < a.kl_temp < math.inf or not 0 <= a.scheduled_noise < math.inf):
        p.error("invalid accumulation, logging, schedule, EMA, temperature or noise setting")
    if a.save_ema and not a.ema_decay:
        p.error("--save-ema requires a positive --ema-decay")
    train(a)


if __name__ == "__main__":
    main()
