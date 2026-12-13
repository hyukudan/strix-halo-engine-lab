# Experimental MoE top-k expansion

Use `--moe-topk N` to run more routed experts for each target token.
The trained width remains part of the checkpoint. With no flags the engine
keeps its existing route, arithmetic, drafter policy and identities.

On Qwen4-35B-A3B HIP the router normally selects 8 experts from 256. The
target can select 10, 12 or 16 on one device. The setting applies to every
prompt, decode and MTP verification row, including rows from concurrent
HTTP requests. The drafter keeps its trained width of 8. Expansion is
experimental and unqualified. No profile enables it by default.

## Run a controlled comparison

Use a compatible checkpoint, the [pinned Qwen4 MTP sidecar](../models/qwen4-35b-a3b.md#start-http)
and a text file containing at least 17 whitespace-separated prompt token IDs.
The first 16 rows supply the default calibration. Start with inspection.

```sh
strix-hip-decode-token MODEL.gguf --prompt-ids prompt.ids --context 8192 --generate 64 --profile exact \
  --moe-topk 12 --moe-norm-scale eq4 --print-effective-config
```

Check that `moe_expansion` reports `executed_k=12`, `norm_scale=eq4`,
`draft=true` and `draft_top_k=8`. Remove `--print-effective-config` to run.
Use the same binary and prompt for the serial reference.

```sh
strix-hip-decode-token MODEL.gguf --prompt-ids prompt.ids --context 8192 --generate 64 --profile exact \
  --moe-topk 12 --moe-norm-scale eq4 --no-mtp
```

For greedy decoding, the exactness contract is equality with that expanded
serial run. Each accepted draft token must equal the corresponding target
choice. At the first disagreement the target supplies the correction and
the rejected suffix contributes no persistent state. On full acceptance
the target supplies the next token. Compare all token IDs, raw target logits
at committed positions and canonical state digests. Keep the model, context,
KV policy, profile, sampler and budget fixed. Changing the width or scale
is a separate comparison.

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
Expansion changes the model distribution even with an EXACT base. Use the
native arm to measure that change. On this model, an explicit expansion
under `quality` uses the exact base without adding layer repetitions.
The tiled prompt retains the serial attention budget and recurrent
arithmetic. The resolver declines automatic bit-changing prefill options
and incompatible expert arithmetic. An explicit conflict fails startup.

## Serve a fixed width

```sh
strix-serve --model qwen4-35b-a3b --backend hip --asset MODEL.gguf --profile exact \
  --moe-topk 12 --moe-norm-scale eq4 -- \
  --prompt-ids calibration.ids --context 8192 --generate 64 --http-batch 4
```

Use at least 17 calibration IDs. Omit `--http-batch` for automatic capacity,
use a positive cap to limit slots, or use `--http-batch 0` for single-request
MTP. The [HTTP scheduler](serving/serving.md) admits slots from the available
memory and can group the verification rows of several requests. Each request
owns separate state. The target-only HTTP control uses `--no-mtp --http-batch 0`
with a numeric width and serves one request at a time. Restart between arms
and replay the same requests, including mixed prompt lengths and simultaneous
requests. The same MoE controls are available on `strix run`, `strix serve`
and the direct HIP decoder.

In a `--serve-config` TOML file, set the two startup keys at the top level.

```toml
moe_topk = 12
moe_norm_scale = "eq4"
```

Command-line values take precedence. Request-level routing overrides,
including those in extra options, return HTTP 400. The request's `top_k`
still controls vocabulary sampling. The attention indexer is unchanged.

With explicit controls, inspect the top-level `moe_expansion` object in the
effective configuration or at `GET /v1/capabilities`. The report separates requested
and effective scale, trained and executed widths, and the admission reason.
The bound expansion also reports the selector, target phases, draft policy,
versioned identity, qualification and logical buffer sizes. A model-only
preset cannot resolve drafter assets. Index storage includes any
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
normalizes before multiplying and preserves the resulting sum. Each row
computes its own masses before grouping by expert. The grouped kernels
scatter results back to the original row and accumulate in slot order.
The shared expert, its gate and the residual keep their own arithmetic.
A malformed expanded row fails validation before an invalid expert can
be gathered.

## Admission and ownership

| Stage | Shared owner | Binding requirement |
| --- | --- | --- |
| Trained width and tensor roles | Model description and loader | One unbiased, ungrouped normalized softmax plane at every target layer |
| Width and scale | `profile/moe_expansion.hpp` | Explicit policy for the whole engine, no mutable global width |
| Compilation and storage | Execution binding, serial buffer planner and HIP catalog | Matching versioned route and expert forms, checked slot storage |
| Selection and combine | `moe/expansion.hpp`, `src/moe_core` and HIP launchers | FP32 selected weights and ordered accumulation with BF16 expert inputs |
| MTP verification | Compiled known-prefix windows and the MTP verifier | Clone the expanded serial target into 2, 4 and 8 rows and commit only the verified prefix |
| State and serving | Session and serving owners | Common target policy across slots, fresh state per request, no graph or prefix reuse |

The binding checks separate gate, up and down tensors for every layer.
It supports matching Q4_K, Q5_K or Q8_0 gate and up tensors with supported
Q5_1, Q8_0 or K-quant down tensors. The exact tiled prompt and verification
plans size router, expert and grouping storage from the executed width.
The MTP calibration key includes the target width and scale. A golden
without a matching target identity cannot supply expanded calibration.
Pruning, A8 expert arithmetic, converted routed banks, other draft mechanisms,
route replay, state restore, graphs, prefix and session caches, and distributed
execution remain outside the binding.

The shared launchers accept native widths for the other described MoE
families. Expansion is refused on CUDA and on Qwen3.8 Flash Next, Inkling2,
MiniMax, GLM, ERNIE, HY4 and DeepSeek. Their arithmetic or downstream slot
contracts require separate admission.

## Verification scope

The host tests cover per-row Eq. 4 weights, ordered combination, greedy
acceptance and rejection, compiled windows, drafter discovery and CLI/HTTP
admission. The no-model HIP fixtures `strix-hip-qwen-router-expanded-tests`,
`strix-hip-qwen-moe-expanded-grouped-tests` and `strix-hip-moe-wave-rows-probe-tests`
compare the corresponding device operations with serial launches. A host
test or successful compilation does not establish a device pass. End-to-end
identity, workload throughput and model quality still require separate
native evidence.
