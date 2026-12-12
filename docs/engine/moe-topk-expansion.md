# Experimental MoE top-k expansion

Use `--moe-topk N` to run more routed experts for each target token.
The trained width remains part of the checkpoint. With no flags the engine
keeps its existing route, arithmetic, drafter policy and identities.

The first binding is Qwen4-35B-A3B on HIP. It runs one eager text request on
one device, with the same width for every prompt and decode row. The router
selects 8 experts from 256 at native width. The admitted expansion widths are
10, 12 and 16. The experiment is unqualified. No profile enables it by default.

## Run a controlled comparison

Start with inspection. Supply a compatible model and an ordinary prompt token
in place of the example arguments.

```sh
strix-hip-decode-token MODEL.gguf 42 --generate 32 --no-mtp --profile exact \
  --moe-topk 12 --moe-norm-scale eq4 --print-effective-config
```

Remove `--print-effective-config` to run. To compare widths, keep the same
model, prompt, context, profile, sampler and budget. Use `--no-mtp` throughout
and check the effective prompt route. For a serial native CLI control with a
longer prompt, use `--known-prefix-window=0 --known-prefix-prefill-rows=0`
and check that no tiled prefill was admitted.

| Run | Startup controls |
| --- | --- |
| Native control | `--moe-topk 8 --moe-norm-scale none` |
| Wider selection, unit sum | `--moe-topk 12 --moe-norm-scale none` |
| Wider selection, mass ratio | `--moe-topk 12 --moe-norm-scale eq4` |

Repeat both expanded runs at 10 and 16. Width alone selects `none`.
`eq4` requires a numeric width. An explicit native width bypasses scaling
even with `eq4`. `--moe-topk off` cancels inherited expansion and scaling.
`--moe-norm-scale off` aliases `none`. Duplicates, conflicting settings,
reductions and unsupported widths fail admission.

The controls are independent of `--profile exact|fast|turbo|quality`.
An expanded target with an EXACT base changes the model output distribution.
Use the native arm for an EXACT reference. On this model, an explicit expansion
under `quality` uses the exact base without adding layer repetitions.
Automatic proposals for incompatible routed arithmetic are declined.
An explicit conflict fails startup.

## Serve a fixed width

```sh
strix serve qwen4-35b-a3b --backend hip --asset MODEL.gguf --profile exact \
  --moe-topk 12 --moe-norm-scale eq4 -- --no-mtp --http-batch 0
```

The same startup options are available on `strix run`, `strix-serve` and
the direct HIP decoder. A numeric native width with `--no-mtp` also enables
the one-request serial HTTP control. Each request starts with fresh state.
Restart the server between arms and replay the same generation requests.
To restore the ordinary serving route, omit both MoE controls and restore
the normal drafting and batching settings.

In a `--serve-config` TOML file, set the two startup keys at the top level.

```toml
moe_topk = 12
moe_norm_scale = "eq4"
```

Command-line values take precedence. Request-level routing overrides,
including those in extra options, return HTTP 400. The request's `top_k`
still controls vocabulary sampling. The attention indexer is unchanged.

With explicit controls, inspect `moe_expansion` in the effective configuration
or under `strix` at `GET /v1/capabilities`. The report separates requested
and effective scale, trained and executed widths, and the admission reason.
The bound expansion also reports the selector, target phases, versioned
identity, qualification and logical buffer sizes. Index storage includes any
alignment and status word. Routed weight bytes exclude the optional shared
gate. These sizes describe individual buffers before arena reuse.

## Per-token rule

For each routed layer, compute the existing full FP32 softmax once. Preserve
the selector's tie rule. Sum the best probabilities in selection order,
saving the prefix mass at the trained width $k_0$ before continuing to
the executed width $r$. For a selected expert $i$,

$$
M_j = \sum_{a=1}^{j} p_{i_a},\qquad
\alpha = \frac{M_r}{\max(M_{k_0},10^{-8})},\qquad
w_i = (p_i / M_r)\,\alpha.
$$

This implements [Ebing and Glavaš, Eq. 4](https://arxiv.org/abs/2612.13386)
on the routed branch. Plain expansion uses $\alpha=1$. The implementation
normalizes before multiplying and preserves the resulting sum. The shared
expert, its gate and the residual keep their own arithmetic. A malformed
expanded row fails validation before an invalid expert can be gathered.

## Admission and ownership

| Stage | Shared owner | Binding requirement |
| --- | --- | --- |
| Trained width and tensor roles | Model description and loader | One unbiased, ungrouped normalized softmax plane at every target layer |
| Width and scale | `profile/moe_expansion.hpp` | Explicit policy for the whole engine, no mutable global width |
| Compilation and storage | Execution binding, serial buffer planner and HIP catalog | Matching versioned route and expert forms, checked slot storage |
| Selection and combine | `moe/expansion.hpp`, `src/moe_core` and HIP launchers | FP32 selected weights and ordered accumulation with BF16 expert inputs |
| State and serving | Session and serving owners | Target only, fresh state, single request, no graph or cache reuse |

The serial binding checks separate gate, up and down tensors for every layer.
It supports matching Q4_K, Q5_K or Q8_0 gate and up tensors with supported
Q5_1, Q8_0 or K-quant down tensors. Tiled prefill, pruning, A8 expert
arithmetic, converted routed banks, drafts, route replay, state restore,
graphs, cohorts and distributed execution remain outside this binding.

The shared launchers accept native widths for the other described MoE
families. Expansion is refused on CUDA and on Qwen3.8 Flash Next, Inkling2,
MiniMax, GLM, ERNIE, HY4 and DeepSeek. Their arithmetic or downstream slot
contracts require separate admission. A host test or a successful inspection
does not establish native execution, model fidelity, latency or a quality gain.
