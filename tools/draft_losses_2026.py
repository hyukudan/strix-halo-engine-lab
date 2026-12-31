"""Training-only objectives for aligned speculative windows.

Each leading index denotes one complete window. The final two logits axes
are depth and vocabulary. Supply verifier outputs on the same prefixes.
EAL and WTV return negative mean accepted length in tokens (no bonus token).
See arXiv:2609.24150 for the window overlap objective.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _work(x: Tensor) -> Tensor:
    if not x.is_floating_point():
        raise TypeError("expected floating point inputs")
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def prefix_survival_weights(p_accept: Tensor, *, detach: bool = True) -> Tensor:
    """Exclusive prefix products for probabilities in [0, 1] shaped (..., depth).

    Stop gradients by default so a weighted token loss cannot reward early
    rejection. Set detach=False to differentiate through the weights.
    """
    if not p_accept.ndim or not p_accept.size(-1):
        raise ValueError("expected a nonempty depth axis")
    p = _work(p_accept.detach() if detach else p_accept)
    return torch.cat((torch.ones_like(p[..., :1]), p[..., :-1].cumprod(-1)), -1)


def _distribution(logits: Tensor, temperature: float) -> Tensor:
    if logits.ndim < 2 or not logits.numel():
        raise ValueError("expected nonempty (..., depth, vocabulary) logits")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    x = _work(logits)
    return ((x - x.amax(-1, keepdim=True)) / temperature).softmax(-1)


def _negative_length(acceptance: Tensor) -> Tensor:
    return -acceptance.cumprod(-1).sum(-1).mean()


def eal_greedy_surrogate_loss(
    draft_logits: Tensor, target_ids: Tensor, temperature: float = 1.0
) -> Tensor:
    """Smooth greedy matches using draft softmax mass on verifier argmax IDs.

    target_ids is a long tensor shaped (..., depth). Temperature controls
    surrogate sharpness independently of the greedy decoding policy.
    """
    p = _distribution(draft_logits, temperature)
    if target_ids.shape != p.shape[:-1]:
        raise ValueError("expected one verifier ID per depth")
    return _negative_length(p.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1))


def vat_aux_head_loss(
    head: nn.Module, hidden: Tensor, draft_ids: Tensor, target_ids: Tensor
) -> Tensor:
    """Train a separate Linear(width, 1) on inclusive greedy prefix survival.

    Pass hidden states (..., depth, width) and aligned greedy IDs (..., depth).
    Optimize head alongside the drafter, then export only the drafter.
    """
    if hidden.ndim < 2 or not hidden.numel() or draft_ids.shape != hidden.shape[:-1]:
        raise ValueError("expected a draft ID for every hidden state")
    if target_ids.shape != draft_ids.shape:
        raise ValueError("expected aligned verifier and draft IDs")
    scores = _work(head(hidden))
    if scores.shape != (*draft_ids.shape, 1):
        raise ValueError("expected one binary logit per depth")
    survived = draft_ids.eq(target_ids).to(scores.dtype).cumprod(-1)
    return F.binary_cross_entropy_with_logits(scores.squeeze(-1), survived)


def wtv_sampling_loss(
    draft_logits: Tensor, target_logits: Tensor, temperature: float = 1.0
) -> Tensor:
    """Use 1 - TV at each depth as conditional sampling acceptance.

    The verifier is frozen. For overlapping windows pass each start as
    a separate leading index.
    """
    if draft_logits.shape != target_logits.shape:
        raise ValueError("expected aligned draft and verifier logits")
    p = _distribution(draft_logits, temperature)
    q = _distribution(target_logits.detach(), temperature)
    tv = (p - q).abs().sum(-1) * 0.5
    return _negative_length((1 - tv).clamp_min(0))
