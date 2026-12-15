# Loop depth and the quality profile

A looped model runs one range of its layers several times per token (recurrent depth). The shared core describes
the loop as data in the model specification and builds the layer schedule from it at run time. No model loops by
default: the option is off everywhere, and Inkling 2 Mini keeps the native depth it was trained with.

## Model data: the `[loop]` section

```toml
[loop]
first = 6                # first looped physical layer
last = 17                # last looped physical layer (inclusive)
passes_native = 3        # depth of the checkpoint (1 for a stock model)
passes_max = 3           # largest selectable depth (at most 64)
passes_default = 3       # depth of --loop auto under the quality profile (default: passes_native)
kv = "per_pass"          # per_pass | shared_first
gdn_state = "per_pass"   # per_pass | snapshot_restore | pass0_only
exit_rule = "fixed"      # fixed | extrapolate (then omega = 0..1 is required)

[loop.adapter]           # optional sidecar beside the checkpoint
file = "loop-adapter.safetensors"

[loop.drafter]           # optional drafter calibrated for the listed depths
file = "loop-drafter.safetensors"
passes = [3]
```

- `kv = "per_pass"` gives every visit its own KV rows and recurrent state (the native Inkling layout).
  `shared_first` keeps one slot per physical layer: pass 0 writes the rows and later passes read them. With per-pass
  KV the recurrent state is also per pass.
- `strix-model-gen` emits the keys as `model_data::<model>::loop::*`. The legacy `[schedule] core_first`,
  `core_last` and `core_passes` keys are still accepted, but never together with `[loop]`.
- In a `strix-model/v2` declaration (`graph::ModelDecl`), `[loop]` builds the visit schedule at the native depth.
  When `[schedule] order` is also present, both must give the same visits. `ModelDecl::loop` keeps the parsed
  section.

`include/strix/core/loop_plan.hpp` holds `LoopSpec` (the section; parsed by `strix/core/loop_spec.hpp`) and `LoopPlan` (one resolved depth: visits, state
slots, the order string `0..5, (6..17)*3, 18..23`). The compile-time `core::LoopedLayers` used by Inkling 2 Mini is a
view of a per-pass `LoopPlan`, so the native schedule and a run-time schedule share one set of index rules.

## Run-time switch: `--loop off|N|auto`

`strix run`, `strix serve` and `strix-serve` accept `--loop`. The environment twin is `STRIX_LOOP`. The resolver
is `strix/profile/loop.hpp`, and every source goes through the same value parser (`lever::ValueDecl`).

| Value | Depth |
|---|---|
| `off` (builtin) | the native depth: 1 for a stock model, 3 for Inkling 2 Mini |
| `N` | N passes, with 1 <= N <= `loop.passes_max`; a model without `[loop]` accepts only 1 |
| `auto` | `loop.passes_default` under the quality profile, the native depth under any other profile |

Precedence: `--loop` > `STRIX_LOOP` > `presets.quality.loop` (quality profile only) > `off`. When a source sets a
value, `--print-effective-config` adds a `loop` member (value, origin, passes, native depth, reason and plan).
Default configurations print as before.

The generic launchers refuse a schedule change without an executable depth binding and give the
reason. Model-only inspection (`--print-effective-config`) still reports the plan. `off` and the native depth
run the same program as before, bit for bit.

## Profile `quality`

[MoE top-k expansion](moe-topk-expansion.md) is a separate, explicit
intervention. On Qwen4-35B-A3B it can supply the width intervention for
`quality` without a depth schedule. `--loop off` governs depth and
`--moe-topk off` restores the trained width.

For a depth intervention, `--profile quality` combines a base tier with a loop
schedule. The model declares a preset.

```toml
[presets.quality]
levers = "fast"   # exact or fast: the tier the engine receives
loop = "auto"     # optional; auto (default) | off | N
```

- The engine receives `--profile <levers>`. The launcher uses the word `quality` alone and never passes it to a
  native resolver, where some engines have an unrelated column with the same name.
- `presets.default` can't select `quality`. A depth preset requires both `[presets.quality]` and `[loop]`.
- Placement and `--all-on` use the base tier.
- The speed ladder (TURBO >= FAST >= EXACT) doesn't apply. Quality trades speed for accuracy and is judged by a
  quality gate in its declared regime.

### Inspection and receipts

The launcher and shared profile receipts distinguish `profile_requested` from
`arithmetic_base`. A projected quality preset carries its exact or fast base through
native resolution. The legacy `profile` word remains local to each resolver.
The `quality` object records `intervention`, `effective` and `reason`. A native
resolver without quality rows uses exact arithmetic and reports `no-quality-rows`.
A distinct native pack keeps its own column and reports `native-pack`.
A native-depth preset reports `native-depth`. A plan the launcher cannot execute
reports `depth-binding-unavailable` during inspection. These fields describe
selection and do not establish a quality gain.

## Qwen3.8-27B on HIP

`strix run`, `strix serve` and the native handoff from `strix-serve` supply
the registered TOML and resolved pass count. For example, inspect the command
with `strix serve qwen3.8-27b --backend hip --asset MODEL.gguf --profile quality --dry-run`.
Quality serving requires a non-native depth. Omit the quality profile for native serving.

`strix-hip-qwen35-decode` and `strix-hip-qwen35-serve` share the depth,
arithmetic and drafter resolvers. Pass `--loop-spec models/qwen3.8-27b.toml`
and a fixed `--loop N`. The shipped specification repeats layers 24 through 39.
At depth 4 the engine visits 112 layers and keeps 112 distinct state slots.
Pass zero uses the stock core. The additional passes use the adapter. The
layers after the repeated range run once. The declared adapter lives beside
the GGUF unless `--loop-adapter FILE` selects another path.

For the single-rank reference, use the same depth and adapter as the run
being checked. This example turns off drafting and uses the exact base.

```sh
strix-hip-qwen35-decode --model MODEL.gguf --prompt-ids @PROMPT.ids --gen 64 \
  --loop-spec models/qwen3.8-27b.toml --loop 4 --profile exact --no-mtp
```

### Arithmetic and inspection

| Request at changed depth | Effective arithmetic |
|---|---|
| No tier or `--profile exact` | EXACT. Use `--wide-exact N` for an explicit exact prompt window. |
| `--profile fast --loop N` | FAST base. An explicit `--wide N` above 16 rows selects FAST prompt projections. Native-depth FAST defaults remain outside this regime. |
| `--profile quality --loop auto` | The declared default depth (4). The shipped spec uses EXACT. A `[presets.quality]` table can set `levers = "fast"` or `"exact"` with a HIP override. |

An explicit `--profile` overrides `STRIX_PROFILE`. Both bases default to the exact
attention walk and per-pass BF16 KV. On one rank, a FAST base admits
experimental `--decode-attn split` over BF16 or `--kv int8|int4` with
a separate shadow for each attention visit. A shadow accepts
`--kv-bf16-tail N` and requires the split walk. Windows above the decode
row limit populate the mirrors and attend over BF16. These options have
no looped device qualification. EXACT and TP retain the exact walk.
Looped wide prompts omit the native flash buffers. A final attention visit
in the coda can stop after writing KV if the prompt has no live output.
The binding refuses TURBO, active A4W4 layer overrides and
`STRIX_QWEN35_DECODE_ATTN_CORE=1`. Leave `STRIX_DENSE_FAST4_EMU` unset or
set it to `0` for wide FAST prefill. The emulation changes prompt logits
and is refused on this route. A FAST base alone makes no speed or quality
guarantee. Use `--loop off` for native depth. The adapter and thinking
overrides require a changed schedule.

In a one-row window the adapter sites that read a layer's input norm (GDN qkv, b
and a, or attention q, k and v) run their A matrices as one stacked projection
and each B on its slice of the result
([grouped LoRA A projections](../optimizations.md#qwen27-hip-loop-lora-group)).
Explicit `STRIX_LOOP_LORA_GROUP=1` also groups multi-row windows when
scratch fits. Each B receives contiguous rows copied from its stacked slice.
Device identity is pending. `STRIX_LOOP_LORA_GROUP=0` restores separate projections.

Add `--print-effective-config` to a looped command to inspect it before device
or transport setup. The `loop` record includes the visit order, `state_slots`,
`arithmetic_base`, `placement_requested`, `speculation` and `drafter_source`.
Inspection resolves file selection. Execution validates shapes and types
and decides placement.

### Two-rank tensor parallelism

Run the same command once per rank, with complementary `--rank 0` and
`--rank 1`. Supply the measured read rates in rank order to both processes.
For example, the following server command uses the declared quality depth.

```sh
strix-hip-qwen35-serve --model MODEL.gguf --loop-spec models/qwen3.8-27b.toml \
  --profile quality --loop auto --tp-pair --rank "$RANK" \
  --tp-rates "$RATE0,$RATE1" --transport usb4auto
```

The same `--tp-pair` flags work on the decoder. It also retains `--tp-rank`
and `--tp-transport`. Both ranks need the full IU4 trunk, adapter and matching
sidecar selection. The handshake checks the asset contents, schedule, thinking
IDs, extrapolation weight, arithmetic, GDN rollback mode, context, rates and
gather settings. The decoder's `--iu4-reference` diagnostic is single-rank.
Decoder ranks also agree on the prompt, generation and stop controls, sampling
and calibration mode. The server receives requests on rank 0.

Set `STRIX_Q35_GDN_ROLLBACK` identically on both ranks. The default
`legacy` replays saved projections for a partial commit. The `replay`
and `tape` modes use the shared recurrent commit path with saved operands
or row checkpoints respectively. The checkpoint mode needs additional
matrix storage for every recurrent visit in a verification window.

Each rank prefills the whole prompt. Before decode each rank compacts the
committed K/V rows, recurrent matrices and convolution histories of **every
visit** into its own head order. A repeated layer shares its physical weights
and has its own state and rollback data. The adapter's B rows follow the
projection's column ownership, including interleaved GDN value heads. An A
projection that reads a joined activation receives the original FP32 values.
All ranks apply the same mixer and thinking mask.

The decoder prices all visits and joins, including replicated adapter work,
against one rank. A losing plan keeps the one-rank walk on each replica.
For a split vocabulary, both ranks follow the replicated score demand.
Greedy decode exchanges an eight-byte pick per row. A score consumer
requests the full logits, including when temperature is zero.
The server checks discarded one-row passes at startup and refuses a pair
that fails to beat one rank including control traffic. Check the placement
receipt to see whether TP was admitted. Layer cuts, stock state images and
the decoder's native deployment inventory cannot represent these visits.

### Depth-matched drafting

With `--mtp auto` (the default), a changed depth uses the sidecar named by
`[loop.drafter]` only when its `passes` list covers that depth and the file
exists beside the model. The shipped declaration selects
`model-mtp.safetensors` at depth 4 only. Other depths and missing automatic
assets run target-only. `--mtp FILE` can relocate the named file. A wrong
name or uncovered depth is refused. The stock embedded head is ineligible.
The dense binding reads BF16 checkpoint matrices and normalization offsets,
or the converted predictor from a declared GGUF sidecar.

Use `--no-mtp`, `--mtp off` or `STRIX_MTP=0` for target-only execution.
The server also accepts `--no-draft`. The decoder's logit dump and active
token penalties use the target directly. With TP, rank 0 makes proposals.
Both ranks run the looped target on the same input rows and commit the same
prefix. A rejected suffix leaves no live KV rows, GDN updates or delimiter
changes. A zero commit preserves the thinking cursor. The final emitted
token contributes to the reply but has no input row until fed back.

### Thinking rows and generation

The adapter's extrapolation (`omega`) runs only on thinking rows, so the
delimiters must be bound whenever the depth extrapolates. When `--loop-think` is
omitted and `omega` is nonzero at the selected depth, the binding looks up the
single tokens `<think>` and `</think>` in the model's vocabulary and uses their
IDs. `--loop-think OPEN,CLOSE` overrides the lookup; the IDs must be distinct and
in the vocabulary. `--loop-think off` runs the depth without thinking rows. The
loop receipt reports `omega`, both IDs (null when unbound), `think_source`
(`option`, `vocabulary`, `off`, `absent` or `unused`) and
`extrapolation_active`. A depth whose `omega` is nonzero with no bound
delimiters prints one warning at startup.

Thinking rows are the rows the engine consumed between the opening and the
closing delimiter: the opening row counts and the closing row does not. A chat
template that closes the thinking block inside the prompt therefore leaves no
generated thinking row. At the end of a looped run the decoder prints
a `loop thinking rows:` line with the prompt and generated row counts and, when extrapolation was bound
and no generated row was a thinking row, one warning on stderr that names the cause. Leave the block
open at the end of the prompt for the extrapolation to run during decode. A reply of one token feeds
no generated ID back, so its warning states that no decode row ran and names no other cause.

Generation keeps the fixed `--gen N` budget by default, so fixed-length
measurements are unchanged. To include a terminal token and stop there, use
`--stop-token ID` or `--stop-on-eos`. `--stop-token` accepts one ID or a comma
list (`--stop-token 248044,248046`) and may repeat; all spellings form one set.
`--stop-on-eos` stops on the GGUF `tokenizer.ggml.eos_token_id` and on the chat
template's turn-end tokens `<|im_end|>` and `<|endoftext|>` when the vocabulary
holds them, because a pack's EOS names only one of the two. It requires a valid
EOS ID within the engine's embedding rows. The decoder reads the scalar and
optional marker spellings directly from GGUF metadata. A token-ID-only pack
needs no BPE encoder or merge table.
Explicit IDs take precedence over the vocabulary set. Either option disables resident
pipelining. Speculative verification stops at the first terminal selection,
including one inside an accepted draft.

The same decoder executes the token penalties of
[`logit-transform-v1`](serving/serving.md#chat-requests):
`--presence-penalty P`, `--frequency-penalty F` (each in [-2, 2]) and
`--repetition-penalty R` (in [0.1, 10]). They are applied to the FP32 row that
selects each token, before greedy selection or the sampling transform, over the
prompt and the generated IDs. The neutral values (0, 0, 1) are the default and
keep the unpenalized route and its bits. A penalized run selects on the host
from full logits, so it uses the serial decode route and refuses `--repeat`
above one. Commands that do not execute the penalties refuse these options by
name.

### Serving and qualification

A changed schedule serves one request at a time through the shared serial
slot. `--slots 1` is optional. Larger cohorts, packed and grouped rows, layer
cuts, prefix caching and sessions are refused. Native depth retains its own
routes. Each completed request reports `loop_thinking` with `prompt_rows`,
`generated_rows`, `fed_rows` and `emitted_tokens`. On cancellation only the
executed prompt prefix counts. The warning distinguishes a request with
no output from a one-token reply.

The host tests cover schedule and column ownership, per-pass traffic, rank
agreement, partial commits, retries, sidecar admission and thinking rows.
A two-rank in-memory cohort test compares greedy and sampled replies with a
serial reference, including rejected closing markers and a terminal token.
`strix-qwen35-hip-loop-inspection` checks both binaries without a model or
device. **Device qualification is pending.** Compare complete token IDs,
logits and canonical per-pass state with a single-rank run at the same depth,
base and prompt policy. Include target-only and draft runs, partial accepts
across both delimiters and consecutive requests. FAST changes also require
the model fidelity and complete-workload gates. Quality claims require the
[Q-gate](../quality/q-gate.md).

## Observing generated repetition

The shared serial generation CLI accepts `--loop-guard off|observe`. HTTP generation
accepts `{"strix":{"loop_guard":"observe"}}`. The default `off` performs no detector
work per token and emits no guard record. `observe` reads committed IDs once generation
ends. It never changes sampling, termination, speculative acceptance or model state.

The `loop_guard` receipt reports the longest exactly periodic run with period 1 to
128, at least four copies and at least 48 tokens. Ties prefer the smaller period.
`coverage` counts IDs and `end` is exclusive. `interventions` is always zero.
Explicit structured requests and recognizable code, JSON or markup are excluded
from detection. Syntax checks are conservative heuristics. With IDs alone, the
observer cannot distinguish intentional repetition from a loop.

## Selective exit: `[loop.exit]` and `--loop-exit off|on`

A looped checkpoint may carry per-row exit heads (tensors of its `[loop.adapter]` sidecar). After core pass `k`
(`min_passes <= k < passes`) the head scores the row; when `sigmoid(logit) > threshold` the row skips the remaining
core passes and the coda reads pass `k` through that pass's exit bridge (and its coda LoRA). Rows that run every pass
use the stock coda.

```toml
[loop.exit]
threshold = 0.5   # P(exit) cut the checkpoint was validated at (required, within (0, 1))
min_passes = 1    # first pass count with an exit head (default 1, below passes_max)
```

- `--loop-exit off|on` (env `STRIX_LOOP_EXIT`; option > environment > `off`). `on` arms the recorded threshold on
  the resolved `LoopPlan` (`exit_threshold`, `selective()`); it is refused without `[loop.exit]` or when the depth
  does not loop. It changes outputs, so it is never a default and never part of `exact`.
- `LoopPlan::exits(k, logit)` compares in logit space (`logit > log(t / (1 - t))`; `t = 0.5`: `logit > 0`).
  `LoopPlan::schedule_exiting_after(k)` lists the visits such a row executes; the coda keeps its full-plan
  logical visit (state slot). The skipped core slots of that row must still be filled by the engine for the rows
  that come after it (per-pass KV / recurrent state); the binding states its rule and the first device check
  measures it.
- Sidecar roles and the FP32 host reference (`map_exit_adapter`, `exit_head_logit_reference`,
  `exit_bridge_row_reference`) are in `include/strix/core/loop_adapter.hpp`:
  head `x = [rms(h; norm) ; |h - h_prev| / (|h| + 1e-6)]`, `logit = w2 silu(w1 x + b1) + b2`; bridge
  `h + tanh(alpha) up(silu(gate n) * down n)`, `n = rms(h; norm)` (RMS eps 1e-6).
- No engine executes selective exit in this build: a launch with `on` is refused; inspection reports the plan.

## Tests

`strix-loop-plan-tests` checks the plan against the native Inkling schedule (each visit and slot), the `[loop]`
parser, the multi-valued lever rule, CLI = server = environment parity, the quality tier and every shipped model
spec (default and `off` keep the native schedule). `strix-model-decl-tests` checks that a `[loop]` section matches
the equivalent `schedule.order`.
`strix-loop-lora-group-tests` checks the grouped A projection plan, its admission rule, the stacked matrix and the
bit identity of the stacked and per-site projections in the dense family's summation order.
`strix-loop-exit-tests` checks the selective-exit schedule, the logit threshold, the exit sidecar map of an
Inkling 2 Mini shaped checkpoint and the head / bridge references against an independent transcription of the
training arithmetic.
