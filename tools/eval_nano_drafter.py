"""CPU evaluation of a Nano training checkpoint on held-out trainer captures.

  py -3.10 -B tools/eval_nano_drafter.py --checkpoint draft.pt --data heldout.pt \
      --target-step-ms 10 --draft-step-ms 1

--data accepts a capture or directory of .pt shards with tokens, hidden,
top_ids and top_logits (see train_nano_multistep_draft.py). Tokens alone
cannot supply teacher taps or distributions. Use disjoint held-out rows.
Every complete anchor has equal weight at every depth. Inputs are teacher
forced. Alpha measures agreement with teacher argmax, not sampled tokens.
KL uses the teacher's renormalized training shortlist against full draft
probabilities. Leakage is draft probability outside the teacher's top 16.

Predictions assume independent position matches, one fixed target pass
(including the bonus token) and K serial draft steps. Timings are inputs,
not measured here. Ties favor shorter drafts. K=0 means target only.
"""
import argparse
import math
from pathlib import Path

import torch

from train_nano_multistep_draft import Captures, Draft, TAPS


def metrics(logits, ids, scores, top_k):
    """Return [anchor, position, metric], retaining full-vocabulary normalization."""
    if not torch.isfinite(logits).all() or not torch.isfinite(scores).all():
        raise ValueError("nonfinite draft or teacher logits")
    if (ids.sort().values.diff() == 0).any() or (scores.diff() > 0).any():
        raise ValueError("expected distinct teacher IDs in descending score order")
    hit = logits.argmax(-1) == ids[..., 0]
    log_p = logits.gather(-1, ids).double() - logits.logsumexp(-1, keepdim=True).double()
    log_q = scores[..., :top_k].double().log_softmax(-1)
    kl = (log_q.exp() * (log_q - log_p[..., :top_k])).sum(-1)
    leak = (1 - log_p[..., :16].exp().sum(-1)).clamp(0, 1)
    return torch.stack((hit, kl, leak), -1)


def forecast(alpha, target_ms, draft_ms):
    """Index by K, with an empty product of one for target only."""
    chain = torch.cat((alpha.new_ones(1), alpha.cumprod(0)))
    committed = chain.cumsum(0)
    cost = target_ms + torch.arange(len(chain), dtype=alpha.dtype) * draft_ms
    rate = committed / cost
    return chain, committed, rate, rate * target_ms, int(rate.argmax())


@torch.inference_mode()
def evaluate(model, data, batch):
    a = data.a
    total = torch.zeros(a.depth, 3, dtype=torch.float64)
    count = 0
    for pool in data.pools:
        for shard, row, n in pool:
            d = data.shards[shard]
            end = a.min_anchor + n + a.depth + int(a.live_align)
            tokens = d["tokens"][row, :end].long()
            if tokens.min() < 0 or tokens.max() >= a.vocab:
                raise ValueError("token outside vocabulary")
            for start in range(0, n, batch):
                anchors = torch.arange(start, min(start + batch, n)) + a.min_anchor
                inputs = anchors[:, None] + torch.arange(a.depth + int(a.live_align))
                pos = inputs[:, int(a.live_align):]
                taps = d["hidden"][row, anchors].float()
                ids = d["top_ids"][row, :, :a.top_k][pos].long()
                scores = d["top_logits"][row, :, :a.top_k][pos]
                if ids.min() < 0 or ids.max() >= a.vocab:
                    raise ValueError("teacher ID outside vocabulary")
                logits = model(taps, tokens[inputs], live_align=a.live_align)
                total += metrics(logits, ids, scores, a.kl_k).sum(0)
                count += len(anchors)
    return count, total / count


def run(args):
    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    ck = load(args.checkpoint)
    a = argparse.Namespace(**{"live_align": False, "min_anchor": 0, "max_anchor": None,
                              **ck["config"]})
    if tuple(a.taps) != TAPS or not 1 <= a.top_k <= a.vocab:
        raise ValueError("incompatible checkpoint taps or shortlist")
    if args.depth is not None:
        a.depth = args.depth
    a.anchors = 1
    a.kl_k = a.top_k
    a.top_k = max(16, a.kl_k)
    paths = sorted(args.data.glob("*.pt")) if args.data.is_dir() else [args.data]
    paths = [p for p in paths if p.resolve() != args.checkpoint.resolve()]
    shards = [load(p) for p in paths]
    if any(d["top_ids"].size(-1) < a.top_k for d in shards):
        raise ValueError(f"need at least {a.top_k} teacher scores per position for KL and leakage")
    data = Captures(shards, a)
    with torch.device("meta"):
        model = Draft(a.teacher_dim, a.width, a.vocab, a.layers, getattr(a, "residual_target", False))
    model.load_state_dict(ck["model"], assign=True)
    count, means = evaluate(model.eval(), data, args.batch)
    chain, committed, rate, speedup, best = forecast(
        means[:, 0], args.target_step_ms, args.draft_step_ms)
    print(f"step={ck['step']} anchors={count} depth={a.depth} teacher_forced KL_top_k={a.kl_k}")
    print(f"Predicted target_step_ms={args.target_step_ms:g} draft_step_ms={args.draft_step_ms:g}")
    print("K p alpha chain KL_nats leak16 E[C] committed_tokens/ms speedup")
    print(f"0 - - 1.000000 - - 1.000000 {rate[0]:.6f} 1.000000x")
    for p, (alpha, kl, leak) in enumerate(means):
        k = p + 1
        print(f"{k} {p} {alpha:.6f} {chain[k]:.6f} {kl:.6f} {leak:.6f} "
              f"{committed[k]:.6f} {rate[k]:.6f} {speedup[k]:.6f}x")
    print(f"mean_KL_nats={means[:, 1].mean():.6f} mean_leak16={means[:, 2].mean():.6f}")
    print(f"K*={best} predicted_speedup={speedup[best]:.6f}x")


def smoke():
    torch.set_num_threads(1)
    # Teacher weights sum to 17. Adding weight 17 outside its support
    # flips argmax, halves retained mass and adds exactly ln(2) to KL.
    ids = torch.arange(16).expand(2, 3, 16)
    scores = torch.zeros_like(ids, dtype=torch.float64)
    scores[..., 0] = math.log(2)
    outside = torch.tensor([[0., 0., 17.], [0., 17., 17.]], dtype=torch.float64)
    # Use a negligible finite weight for zero outside mass.
    logits = torch.cat((scores, outside.clamp_min(1e-300).log().unsqueeze(-1)), -1)
    means = metrics(logits, ids, scores, 16).mean(0)

    def check(actual, expected):
        torch.testing.assert_close(actual, actual.new_tensor(expected), atol=1e-12, rtol=0)

    check(means[:, 0], [1, .5, 0])
    check(means[:, 1], [0, math.log(2) / 2, math.log(2)])
    check(means[:, 2], [0, .25, .5])
    chain, committed, rate, speedup, best = forecast(means[:, 0], 10, 2)
    check(chain, [1, 1, .5, 0])
    check(committed, [1, 2, 2.5, 2.5])
    check(rate, [.1, 1/6, 5/28, 5/32])
    check(speedup, [1, 5/3, 25/14, 25/16])
    if best != 2 or forecast(means[:, 0], 10, 10)[-1] != 0:
        raise AssertionError("incorrect optimal depth or target-only tie break")
    print("PASS CPU: alpha, chain, E[C], KL, top-16 leakage, committed tokens/ms, speedup, K*")
    print("alpha=[1, 0.5, 0] chain=[1, 0.5, 0] E[C]=2.5 K*=2 speedup=1.785714x")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--depth", "--draft-depth", type=int, help="defaults to checkpoint depth")
    p.add_argument("--batch", type=int, default=8, help="anchors per CPU batch")
    p.add_argument("--target-step-ms", type=float)
    p.add_argument("--draft-step-ms", type=float)
    args = p.parse_args()
    if args.smoke:
        smoke()
        return
    if not args.checkpoint or not args.data:
        p.error("provide --checkpoint and --data")
    if args.batch < 1 or (args.depth is not None and args.depth < 1):
        p.error("batch and depth must be positive")
    if (args.target_step_ms is None or not 0 < args.target_step_ms < math.inf
            or args.draft_step_ms is None or not 0 <= args.draft_step_ms < math.inf):
        p.error("provide positive --target-step-ms and nonnegative --draft-step-ms")
    try:
        run(args)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
