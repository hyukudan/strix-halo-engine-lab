"""Parallel masked block prediction from Nano capture anchors. Run for cost estimates."""
import torch
from torch import nn
from torch.nn import functional as F


class BlockLayer(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.norm = nn.RMSNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, bias=False, batch_first=True)
        self.ff = nn.Sequential(nn.RMSNorm(hidden), nn.Linear(hidden, 4 * hidden, bias=False),
                                nn.SiLU(), nn.Linear(4 * hidden, hidden, bias=False))

    def forward(self, slots, context):
        q = self.norm(slots)
        # Read-only target and anchor KV, then all K latent slots in both directions.
        kv = torch.cat((context, q), dim=1)
        slots = slots + self.attn(q, kv, kv, need_weights=False)[0]
        return slots + self.ff(slots)


class DFlashBlockDrafter(nn.Module):
    """Tied token table with optional low-rank input/output projection (None for full)."""

    def __init__(self, teacher_dim=3072, vocab=262144, hidden=1024, n_layers=2,
                 block_size=4, head_rank=512, heads=8):
        super().__init__()
        if min(teacher_dim, vocab, hidden, n_layers, block_size, heads) < 1 or hidden % heads:
            raise ValueError("positive dimensions and hidden divisible by heads required")
        if head_rank is not None and head_rank < 1:
            raise ValueError("head_rank must be positive or None")
        self.teacher_dim = teacher_dim
        self.block_size = block_size
        self.fuse = nn.Sequential(nn.RMSNorm(3 * teacher_dim),
                                  nn.Linear(3 * teacher_dim, hidden, bias=False),
                                  nn.RMSNorm(hidden))
        self.embedding = nn.Embedding(vocab, head_rank or hidden)
        nn.init.normal_(self.embedding.weight, std=hidden ** -0.5)
        self.up = nn.Linear(head_rank, hidden, bias=False) if head_rank else None
        self.anchor_norm = nn.RMSNorm(hidden)
        # A distinct learned mask embedding for each prediction depth.
        self.slots = nn.Parameter(torch.randn(block_size, hidden) * 0.02)
        self.layers = nn.ModuleList(BlockLayer(hidden, heads) for _ in range(n_layers))
        self.norm = nn.RMSNorm(hidden)

    def forward(self, taps, inputs, live_align=False):
        """Return [flattened anchors,K,vocab] as in the GRU trainer.

        taps [...,3,H] at t in layer order 2,20,39. Pass either anchor IDs [...]
        or Captures.batch inputs [...,depth]. For windows select t (live: t+1)
        and predict the following K tokens. Individual IDs are already aligned.
        """
        if taps.shape[-2:] != (3, self.teacher_dim):
            raise ValueError("expected three target taps per anchor")
        if inputs.ndim == taps.ndim - 1:
            inputs = inputs[..., int(live_align)]
        if inputs.shape != taps.shape[:-2]:
            raise ValueError("anchor axes must match taps")
        target = self.fuse(taps.reshape(-1, 3 * self.teacher_dim))
        anchor = self.embedding(inputs.reshape(-1))
        if self.up is not None:
            anchor = self.up(anchor)
        context = torch.stack((target, self.anchor_norm(anchor)), dim=1)
        x = self.slots.expand(target.size(0), -1, -1)
        for layer in self.layers:
            x = layer(x, context)
        x = self.norm(x)
        if self.up is not None:
            x = x @ self.up.weight
        return F.linear(x, self.embedding.weight)

    def sizes(self):
        """Weight bytes only. MXFP4 uses 17 bytes per padded row group of 32, FP32 norms."""
        count = sum(p.numel() for p in self.parameters())
        packed = sum(4 * p.numel() if p.ndim == 1 else
                     17 * p.size(0) * ((p.size(1) + 31) // 32) for p in self.parameters())
        return dict(params=count, fp16=count * 2, mxfp4=packed)


def parallel_loss(logits, targets, *, decay=0.85, boost=1.5, fredraft=False,
                  eal_weight=0., kl_weight=0., ids=None, scores=None, kl_temp=1.):
    """Decay-weighted CE with optional sorted capture shortlist KL and acceptance losses.

    Set kl_weight=.7 for the GRU mixture. Without ids, gold tokens stand in
    for verifier argmax in the acceptance objectives.
    """
    if not (0 < decay <= 1 and boost > 0 and 0 <= kl_weight <= 1 and kl_temp > 0):
        raise ValueError("invalid weighting or temperature")
    logits = logits.float()
    shape = logits.shape[:-1]
    gold = targets.reshape(*shape, 1)
    log_p = logits.log_softmax(-1)
    loss = -log_p.gather(-1, gold).squeeze(-1)
    if ids is not None:
        ids = ids.reshape(*shape, -1)
    if kl_weight:
        if ids is None or scores is None:
            raise ValueError("KL requires teacher ids and scores")
        log_q = (scores.reshape_as(ids).float() / kl_temp).log_softmax(-1)
        student = log_p if kl_temp == 1 else (logits / kl_temp).log_softmax(-1)
        kl = (log_q.exp() * (log_q - student.gather(-1, ids))).sum(-1)
        loss = (1 - kl_weight) * loss + kl_weight * kl_temp**2 * kl
    weights = decay ** torch.arange(shape[-1], device=logits.device, dtype=torch.float32)
    weights[0] *= boost
    if fredraft or eal_weight:
        verifier = gold if ids is None else ids[..., :1]
        survival = log_p.gather(-1, verifier).squeeze(-1).exp().cumprod(-1)
        if fredraft:
            weights = weights * F.pad(survival.detach()[..., :-1], (1, 0), value=1.)
    mean = (loss * weights).sum() / weights.expand_as(loss).sum()
    if eal_weight:
        mean = mean - eal_weight * survival.sum(-1).mean()
    return mean


def compare_costs(teacher_dim=3072, vocab=262144, hidden=1024, n_layers=2,
                  head_rank=512, gru_layers=1):
    """Batch one, two FLOPs per MAC. Count matrix products and streamed matrix weights."""
    d = hidden
    fuse = 3 * teacher_dim * d
    print(f"H={teacher_dim} V={vocab} width={d} GRU layers={gru_layers} "
          f"block layers={n_layers} rank={head_rank}")
    print("Theoretical FP16 weight traffic, no cache across steps, no activations,"
          " lookup rows, biases, norms or elementwise ops")
    print("model    K  serial rounds   GFLOPs   MiB read")
    for k in (3, 4):
        mac = fuse + k * (6 * gru_layers * d*d + vocab*d)
        print(f"GRU      {k}       {k}         {2*mac/1e9:6.2f}   {2*mac/2**20:8.1f}")
    for k in (4, 8):
        # Meta tensors give exact parameter shapes without allocating the large table.
        with torch.device("meta"):
            model = DFlashBlockDrafter(teacher_dim, vocab, d, n_layers, k, head_rank)
        sizes = model.sizes()
        bridge = d * (head_rank or 0)
        table = vocab * (head_rank or d)
        # Q/out + FFN on K slots, K/V on K+2, and both attention products.
        layer = (12*k + 4)*d*d + 2*k*(k+2)*d
        mac = fuse + bridge + n_layers*layer + k*(bridge + table)
        reads = fuse + 2*bridge + table + n_layers*12*d*d + k*d
        print(f"DFlash   {k}       1         {2*mac/1e9:6.2f}   {2*reads/2**20:8.1f}"
              f"   {sizes['params']:,} params, FP16 {sizes['fp16']/2**20:.1f} MiB,"
              f" MXFP4 {sizes['mxfp4']/2**20:.1f} MiB")


if __name__ == "__main__":
    compare_costs()
