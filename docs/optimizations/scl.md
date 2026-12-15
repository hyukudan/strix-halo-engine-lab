# Selective contrastive lookahead

SCL optionally changes greedy token selection. The shared controller defaults to
off and uses the model's ordinary path in that state. It has three actions based
on the final logit margin.

| Margin | Action |
| --- | --- |
| `>= tau` | Keep the plain pick. |
| `tau_branch <= margin < tau` | Reuse the model's head on the declared residual tap. Among tokens with `p >= plausible * p_max`, choose the highest `logp_final - alpha * logp_tap`. |
| `< tau_branch` | Extend `b` candidate branches to `d` scored rows with the existing drafter. Run a scored target window per branch and discard it after scoring. Select the token from the branch with the highest mean log-probability over the common verified prefix. Exclude roots without a scored continuation unless all roots lack one. |

Use `--scl off|on|on:key=value,...` or `STRIX_SCL`. The CLI takes precedence.
Recognized keys are `tau`, `tau_branch`, `alpha`, `plausible`, `tap`, `b` (2–4),
`d` (1–8) and `beta`. The model specification declares defaults. Only `beta=0`
is supported. The CLI and Q-gate reject nonzero values until a decoder binds
LoopCD to the last two passes.

The CLI and Q-gate candidate apply the same rule to the prefill logits for the
first generated token, including one-token requests. They repeat it on each
decode row and limit lookahead to the remaining request budget. The raw logits
stay unchanged. The READY binding is the
Inkling 2 Mini HIP and CUDA CLI for greedy serial decode. Its server declines
active SCL. [Adaptive depth and device evidence](../quality/adaptive-depth.md).
