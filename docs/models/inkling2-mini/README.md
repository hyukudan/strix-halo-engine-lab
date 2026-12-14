# Inkling 2 Mini native bring-up

The text decoder can run a serial CPU reference directly from the original
checkpoint. The native HIP and CUDA text decoders compose all 48 visits
using resident weights, a device route plan, and a persistent state slice per
visit. CPU compilers and both device toolchains can build the bring-up
fixtures. Full-device behavior still needs qualification on hardware.

## Checkpoint inspection

The inspector checks the original single-shard text tensor schema at
[checkpoint revision ed40e7d](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7).
It reads tensor metadata and validates the optional index against the shard.
The vision tensors are counted. Their model-specific geometry and the separate
drafter checkpoint require their own admission checks.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target strix-inkling2-mini-inspect
build/strix-inkling2-mini-inspect MODEL_DIR/model-00001-of-00001.safetensors \
    MODEL_DIR/model.safetensors.index.json
```

Expert matrices in physical layers 0â€“19 pack two E2M1 values in each byte.
Each block of 16 has an E4M3 scale and each expert has an outer scale of
`amax / outer_scale_denominator`. Layers 20â€“23 use E4M3 weights with E8M0
scales for blocks of 32. This schema validates their metadata. Scale values
and device weight decoding are separate numerical checks.

## CPU text reference

```sh
cmake --build build --target strix-inkling2-mini-cpu
build/strix-inkling2-mini-cpu MODEL_DIR/model-00001-of-00001.safetensors \
    TOKEN_ID TOKEN_ID --generate 2 --logits next-token.f32
```

Pass the input token IDs in sequence. The reference evaluates prompt rows
serially and projects logits only for the last prompt row and requested decode
steps. The optional logits file contains the next-token row as 200058
little-endian FP32 values. Generation uses greedy selection and stops on EOS.
The loader reads only selected expert matrices during each MoE call. The CPU
cache stores BF16 operands widened to FP32, so the BF16 cache budget below
applies to the planned device layout. CPU output still needs numerical
qualification against an independent reference for the full checkpoint.

## Native text entry points

```sh
cmake -S . -B build-hip -DSTRIX_ENABLE_HIP_RUNTIME=ON
cmake --build build-hip --target strix-inkling2-mini-hip

cmake -S . -B build-cuda -DSTRIX_CUDA_CORE=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-cuda --target strix-inkling2-mini-cuda
```

Both commands accept token IDs, raw text via `--prompt`, or chat via
`--messages FILE`. The chat file can be a JSON message array or an object
with `messages` and optional `tools` and `reasoning_effort` fields. A chat
file without `reasoning_effort` uses the model file's default (`[chat]
reasoning_effort = "none"`), the same as the server. Earlier builds of the
command line rendered it as `high` (0.9), so the output for the same chat file
changes; set `"reasoning_effort": "high"` to keep the earlier prompt
([catalogue row](../../optimizations.md#inkling2-chat-default-effort)). The
official `tokenizer.json` defaults to the checkpoint directory. Supply
`--tokenizer FILE` to select another copy of the same tokenizer. Use
`--tokenize FILE` to print raw-text token IDs without loading model weights.
Chat files may carry images as base64 `image_url` parts; see
[Inkling 2 Mini image input](../../engine/vision-adapters.md#inkling-2-mini).
HTTP serving accepts `--no-vision` to skip loading the image tower before slot sizing.
Its image embedding cache defaults to 256 MiB and keys rows by checkpoint content,
recipe and encoder arithmetic. Completed image prefill releases the cohort's supplied-row
guard; subsequent text decode can use the normal speculative and grouped scheduling routes.

Generation defaults to greedy selection and can emit one FP32 prompt logits row
with `--logits FILE`. The file appears only when the run succeeds (a failed run leaves none) and an existing file
is never replaced: a name that exists at the start, or that appears during the run, fails the run and keeps its
bytes. On Linux the output directory must be on a file system that supports `O_TMPFILE` (the dump has no name
until the run succeeds). Repeating the example below needs a new name (or removing the previous file). CPU and device generation accept `--temperature`,
`--top-k` and `--seed` through the shared sampler.

```sh
build-hip/strix-inkling2-mini-hip MODEL.safetensors \
    --prompt 'Write one line about Ibiza.' --generate 24
build-cuda/strix-inkling2-mini-cuda MODEL.safetensors \
    TOKEN_ID TOKEN_ID --prefill-chunk 128 --generate 24
```

Decode runs the experts on the one-row packed form by default on the command
line (both backends; `--expert-batch-decode` selects the grouped tile kernel there,
printed as `moe_decode` in `strix-decode-route/v1`). `strix-serve` holds
the last prompt token back and decodes it. On HIP it keeps its existing
route in every profile and takes no decode form flag: prompts run in 128-row
chunks (`--prefill-rows`, clamped to the context, which without `--slots`
also caps the lanes), and a cohort decodes with the grouped form in one
batched forward, whose lane bits depend on the cohort width as before. On
CUDA it runs the command line's decode form (every decode row takes the
packed one-row body at any cohort width, so every lane's bits equal its lone
run, and every prefill row the grouped tile; `--packed-decode` /
`--expert-batch-decode` as on the command line) and, without `--prefill-rows`, the command line's prompt chunk:
it keeps the largest of 8192, 2048 and 128 rows whose load leaves the slot
count of the 128-row chunk (startup line `prefill_chunk`), and a prompt
admitted beside a decoding lane runs in the shared long pieces of 1024 rows
(`serve::kMixedServiceLongPieces`, cut at 32-row steps), so a decoding lane
waits about one piece and one decode round (190 ms on an RTX PRO 6000); the
pieces run back to back with one decode round between them (prompt share 0,
`STRIX_SERVE_PROMPT_SHARE` replaces it); every prompt row,
a one-row chunk included, runs the prefill form, so the bits do not change
with the chunk or the pieces. Every server runs the command line's route by
default (`inkling2-mini-served-cli-route@1`, the build's behaviour; the switch
`STRIX_INK_SERVED_CLI_ROUTE=0` keeps the held-back route above): the final
prompt row is a prefill row and the first id comes from it, as on the command
line, so the served EXACT ids are the command line's (RTX PRO 6000: 8/8 prompts,
at the held-back route's speed and slot bytes). The chunk ladder still guards
the slot count: the command line's chunk runs this route, a smaller candidate
runs the held-back route (one startup line says so). On HIP the smaller
candidate is the held-back 128-row chunk, so the command line's chunk and tail
(a larger working memory per slot) never cost a session slot; gfx1151 served
EXACT prefill with the command line's chunk: 8K 601 -> 2,030 tok/s, 32K
578 -> 1,870, ids equal to the held-back route. The startup
line reports it as `served_route off`, `declined`, or `on qualification
qualified` with its form, chunk and tail; the command line prints
`strix-served-route/v1 ... effective n/a`. On that route decode is packed and
a served lane keeps the bits of its own lone decode at any cohort width:
cohorts run in passes of at most 16 lanes, the row limit of the dense one-row
form, with one head launch per pass; lanes default to 128 without `--slots`.
A cohort decode on that route checks every lane before any pass appends and
runs its passes through `serve::run_cohort_passes`: the input ids are copied
before the first pass, the picks are published after the last one, and every
lane of the cohort is retired if a pass fails. The packed route uses one kernel for gate/up with BF16
activation and one for down with ordered expert combine.

## Serving from a local installation

Place the checkpoint shard and `tokenizer.json` in `models/inkling2-mini/`.
Install the DFlash 2 `config.json` and `model.safetensors` together in
`models/inkling2-mini/dflash2/` or the sibling `models/Inkling-2-Mini-DFlash2/`.
Then start the native HIP or CUDA server.

```sh
strix-serve --model inkling2-mini --profile fast
```

The server also accepts the published checkpoint shard by name in the
current directory and reads the published model's Hugging Face cache.
An installed snapshot of `incoai/Inkling-2-Mini-DFlash2` works with either a
local checkpoint or a cached model. The resolver uses each repository's
cached `refs/main` or its only usable snapshot. Pass `--dflash DIR` to select
a different repository's snapshot or a specific revision. You can point the server at a
specific file or directory with `--checkpoint`. The native generation CLI
accepts the same file or directory as its first argument.

## Tier defaults

The manifest and native HIP/CUDA generation default to FAST. FAST and TURBO enable automatic speculation on
both backends. At one live request, CUDA uses resident DFlash verification
and HIP uses the shared chain selector with DFlash, the DSpark sidecar when
available, and context lookup. Eligible sampled requests use resident
verification on both backends. Multiple live requests use the shared
cohort cost policy. An installed drafter and the same drafter selected with
`--dflash DIR` use the same policy. If the automatic DFlash binding fails,
the startup warning identifies the searched paths or rejection reason.

Use `--dflash off` to skip DFlash discovery, `--dspark FILE` to select a
DSpark sidecar, or `--dspark off` to suppress the sidecar and implicit
DFlash discovery. You can combine `--dflash DIR --dspark off` to select
only DFlash. Use `--speculation off` to run target decoding alone.
`STRIX_SERVE_BLOCK_ROUTE=auto|chain|resident` selects the singleton greedy
route in FAST and TURBO on both entry points. Unset, the HIP server and both
command lines use the measured cohort route; the CUDA server keeps the
named-only served route for a named `--dflash` and gives an installed
drafter the measured cohort route (as a chain arm it decoded at C1 28 %
slower, same ids). `strix-block-route/v1` reports the choice. Sampled verification uses its
own admission, including the sampler's RNG and policy requirements.

In FAST and TURBO, `STRIX_DFLASH_CONTEXT_BF16=1` uses the original BF16
K/V weights to project committed context for a packed drafter. The draft
block keeps the packed matrices. The startup receipt reports the format
and additional weight bytes (47,185,920 bytes for the published drafter).
It is off by default on both backends (the drafter's packed projection)
until a measured receipt decides a default. EXACT uses BF16 for both.
[Default drafting by route](../../architecture/09-speculative-decoding.md#default-drafting-by-route).

The drafter's block K/V store and flash launch once per 64 lanes, and its
committed-tap passes widen, rotate and store up to 64 lane slices per launch
(`include/strix/attn/prepared_lanes.hpp`, block lane band); each lane keeps its
one-lane arithmetic. In FAST and TURBO, `STRIX_DRAFT_CONTEXT_ROWS=<rows>`
(a whole number of at least 256) widens the drafter's 256-row context
projection pass up to the target's dense rows, so a wide cohort's committed
taps project in one pass. It is off by default and refused under EXACT until a
device receipt decides it.

On HIP in FAST and TURBO the block drafter scores its lone chain pass over the
shortlist head of `[drafter.policy.block_shortlist]` (98,304 static ids, the
control range and 4,096 hot-rare slots) instead of every id; a miss window
returns a pass to the full head. `STRIX_DFLASH_SHORTLIST_HEAD=0` restores the
full head on every pass. Proposals and acceptance can change, generated ids
are the target's. The policy has no device receipt of the gain on this model
yet.

`--dflash-rot-lut PACK` (command line and server, HIP) replaces the block
drafter's projection matrices with rot-lut images coded from the drafter's
own `model.safetensors`; a pack that does not admit is refused by name.
Without the option, FAST and TURBO look for `*.rotlut-pack` files inside the
drafter directory, or beside it when it holds none, and bind the first one
coded from the drafter's checkpoint; other packs are skipped and, when none
admits, one decline is recorded and the drafter keeps its BF16 matrices.
`--dflash-rot-lut off` skips the search. EXACT never searches. The startup
line `strix-dflash-rot-lut-pack/v1` names the source, the pack and its
identity. Calls of up to 16 rows use the integer evaluation, wider calls
the FP16 tile step; both are identities of the drafter, not of the target.

`STRIX_ROT_LUT_PACK=FILE` (FAST or TURBO by the pack's tier rule, HIP) makes
the resident forward evaluate the vocabulary head from the pack on the
command line and on the server
([family bindings](../../engine/family-multipliers.md#rot-lut-pack)). Its
dense and expert entries are verified and declined by record. It changes
target logits, is off unless set, and has no quality-gate verdict yet.

Set `STRIX_DFLASH_ROW_WINDOW=1` to use the DFlash 2 host reference's
sliding context on CUDA and HIP. For anchor `A`, block length `R`, and
nonzero window `W`, row `r` sees keys in
`[min(A, max(0, A + r - W + 1)), A + R)`. The entire draft block is
bidirectional, and attention skips key tiles outside the first row's range.
`STRIX_INK_DSPARK_ROW_WINDOW=1` opts the DSpark local layers into the same policy.
DSpark defaults to the checkpoint's block-anchored window. DFlash 2 keeps the
block-anchored default for `W > 1` pending acceptance and decode measurements.
The switches can change draft proposals and accepted tokens per round. The
target still verifies every committed proposal using the same target policy.

| Tier | HIP resident CLI block arm | Block `wins_ties` | Additional HIP arithmetic |
|---|---|---|---|
| EXACT | Automatic with a valid asset | true | BF16 attention and head, BF16 expert operand image |
| FAST | Automatic with a valid asset | true | SP4 attention projections and head for one decode lane at 916–2,141 resident positions, with the matching pack |
| TURBO | Automatic with a valid asset | true | FAST SP4 where eligible. IU4 expert prefill at 1,143–35,170 prompt tokens on one lane |

SP4 changes decode arithmetic and prefills on the BF16 route. An eligible resident instance
can keep the pack for the requests that match its band. `STRIX_INK_LOWBIT_HEAD=0` disables SP4.
The TURBO IU4 prefill band applies on gfx1151 and uses the BF16 tile outside the band.
`STRIX_INK_MOE_W4A4=0` disables it. The checkpoint's NVFP4/MXFP8 expert storage is available
in every tier. Native NVFP4 expert compute and calibrated TURBO decode remain explicit.
On CUDA, decode and verify expert projections of 1 to 16 rows use the narrow r16 tile with chunked scales in
every tier; it gives the same bits as the decode body. `STRIX_MOE_CUDA_NARROW=0` restores the decode body.
On CUDA, BF16 expert chunks of 65 to 1024 rows (mean of at most 64 routed rows per expert) run 64-row tall
panels in every tier; the bits are those of the 128-row panel. `STRIX_MOE_CUDA_PLAN_TILE=0` restores the 128-row panel.
On CUDA TURBO, block-scaled NVFP4/MXFP8 expert decode is the default; `STRIX_INK_MOE_BLOCK_SCALED_DECODE=0`
disables it. Set `STRIX_CUDA_MOE_MXFP8_GATE_QUANTIZE=1` to enable the fused gate-up epilogue on MXFP8 layers whose
64-output tile owns complete 32-channel scale blocks. The epilogue applies SwiGLU and writes the UE8M0 scales and
activation codes consumed by down. The default uses separate activation and quantizer launches.
The HIP controller fuses eligible decode, verify and cohort calls of 1–16 rows in every tier.
`STRIX_RESIDUAL_CONTROLLER_FUSED=0` restores the separate launches. Prepared attention round
folding and the shared multirow expert union are on in every HIP tier where admitted.
`STRIX_MOE_R1_UNION=0` restores per-row dispatch. The served CLI-style prefill route is the default. CUDA also
defaults to projected attention bias and the screened decode head. See
[serving defaults](../../engine/serving/serving.md#grouped-prompt-prefill) for grouping and replica routing.

| Tier | Device | Regime | Date and base receipt | Result |
|---|---|---|---|---|
| FAST | One Strix Halo node (gfx1151) | Resident CLI, one greedy request, SP4 attention and head, five code and two prose prompts with two repetitions | 2026-11-28, `47f64ab942` | Selector with block ties 1.089× geometric mean vs MTP alone, minimum 0.978×. Token IDs agree |
| TURBO | One Strix Halo node (gfx1151) | HTTP prefill, first request at 35,170 tokens, 36,864-position capacity | 2026-11-28, `a729d50b2e` | BF16 tile 18.215 / 18.268 s, IU4 16.774 / 16.810 s |

On CUDA, FAST selects the sealed one-row split-K attention band and the sealed
W4A4 class r2 prefill band when their respective execution keys match. TURBO
inherits them. EXACT and out-of-band requests keep the admitted lower-tier
arithmetic. The decode promotion covers a non-drafting load. Verify and cohort
steps keep their existing attention forms. Use `STRIX_INKLING_DECODE_SPLIT=0`
and `STRIX_INK_MOE_W4A4=0` to disable the individual levers.
[Decode band and gate](../../optimizations.md#inkling-2-mini-cuda-decode-one-row-attention-through-the-shared-split-kv-decode-fast--turbo-default).

A packed CUDA cohort (the default decode form) runs every served lane (64, or
256 with STRIX_SERVE_WIDE_COHORT) in one forward; each lane keeps its one-row bits at any width. A non-packed
decode keeps 32 rows per forward. `STRIX_CUDA_COHORT_ROWS` (1–512) overrides
the physical rows per forward for A/B arms with the same explicit slot count. The grouped
BF16 MoE candidate is separately enabled with `STRIX_INK_WIDE_GROUPED_MOE=1`
in FAST or TURBO on supported CUDA devices.

## KV precision and placement

The native cache precision is BF16. CLI, `strix-serve` and serve config
use the same precision selector (`--kv FORMAT` or `kv = "FORMAT"`). The
startup receipt reports the selected precision, form and layout. The
server also exposes these as `kv` and `kv_layout` in `/v1/capabilities`.

Set `STRIX_INK_KV_PAGED=1` to use 128-row KV blocks on CUDA or HIP. The slot
allocates blocks as its sequence grows and releases them when the sequence
retires. Slot admission still budgets the maximum context of each accepted
slot. Paged attention currently uses eager resident launches.

- EXACT accepts `--kv native` and `--kv bf16`.
- Inkling HIP FAST and TURBO start with BF16. If the admitted memory budget
  limits the requested slots at the configured context, FAST tries paged INT8
  and TURBO tries paged INT4. The compact form is selected when it admits more
  slots. The startup receipt records the reason and the slot counts. An explicit
  `--kv` takes precedence, and `STRIX_INK_KV_PAGED=0` disables the paged candidates.
- With paging enabled, FAST and TURBO accept explicit `fp8`, `int8` and
  `int4` on both backends. CUDA also accepts `nvfp4` with power-of-two
  scales. CUDA defaults to BF16.
- `STRIX_SERVE_PRESET=wide` (server and command line, FAST or TURBO, default
  off) turns on the wide served configuration as one switch set: paged K/V,
  the INT8 head, W8 attention and the INT8 drafter. With pages and no `--kv`
  the K/V request is `nvfp4-recip` on CUDA (plain `nvfp4` on HIP under TURBO); with `STRIX_INK_KV_PAGED=0` the
  backend default stays. Under FAST on HIP the set names no K/V word: HIP NVFP4 K/V passes the TURBO gate only, so the
  shared K/V resolver decides (native BF16, or the FAST-gated INT8 under resident memory pressure), and the decode
  WMMA route reads it. An explicit `--kv` or member switch wins. Members that this build does
  not define are listed as `absent` in the `[serve-preset] wide` startup line.
  Under `--profile turbo` on CUDA the set also binds the round pipeline by default (successor draft in the verify
  program, lagged commit, verify window K/V in the fused prologue and its programmatic edge; startup line
  `[serve-turbo-wide-pipeline] 1(tier-default)`): RTX PRO C64 +3.9 %, C1 and C8 tie.
  `STRIX_SERVE_TURBO_WIDE_PIPELINE=0` turns it off; each member's own `=0` turns that member off.
  The server and the command line bind the set through one function
  (`bind_mini_serve_preset`); `strix-inkling-serve-preset-parity-tests` checks
  that both give the same members, K/V request, paging, writer and refusal.
- `STRIX_INK_TENSOR_HEAD=w8a8-short` is a CUDA FAST/TURBO trial for the INT8
  head. It quantizes activations to INT8 for 1–8 live score rows, including
  solo speculative verification, and follows `STRIX_INK_TENSOR_HEAD=1` above
  eight rows. Use `1` for the tier's usual head policy, `w8a8` to force W8A8
  at every width, or `0` to disable the tensor head. The trial awaits a
  same-device timing receipt and Gate v2 qualification.
- Decode and verify attention on HIP gfx1151 under FAST (and plain TURBO, which nests it) uses the row-invariant
  BQ16 WMMA window `attn.hip.decode-wmma-bq16-window@1` (`STRIX_HIP_DECODE_WMMA=window`): every row reduces as a
  one-row tile, so its bits do not depend on the window, the pass width or its neighbours. Gate v2 FAST PASS (replay
  and free-running, BF16 paged K/V, 36 held-out windows, 4,572 rows, every class final, no window failed). The
  default is a startup ladder row (`kMiniStartupLadder`, hip/gfx1151): FAST wide `--kv native` C8 decode time
  x1.18 over the lane flash (three AB/BA pairs, same binary), C1 39.5 -> 40.3 tok/s. `STRIX_HIP_DECODE_WMMA=0`
  restores the lane flash; the turbo-wide preset keeps the legacy BQ32 window (`=1`), faster there. EXACT never
  runs it.
- `--profile turbo` on HIP is `turbo-wide` by default: with `STRIX_SERVE_PRESET`
  unset and the drafter admitted, the shared preset binder binds its speculative
  set as the TURBO default (receipt `preset=turbo-wide(tier-default)`);
  `STRIX_SERVE_PRESET=off` runs the plain TURBO column, and plain decode
  (`--speculation off`, `--dflash off`) keeps the TURBO column unless the preset
  is named.
- `STRIX_SERVE_PRESET=turbo-wide` (HIP, TURBO; binds TURBO when no `--profile`
  is given) turns on the wide speculative TURBO configuration: block drafter
  at fixed depth 7 with W6 projections and head, split-KV window drafter
  attention, replayed round and step, decode fusions, window WMMA decode
  attention for the verify rows (`STRIX_HIP_DECODE_WMMA=1`; its BQ32 reduction
  depends on the window, so FAST refuses it), FP16 MoE and TURBO prefill
  attention. With the
  drafter the attention projections are W6 tiled register-B images and SP4
  takes the head (`sp4t`). Plain decode (`--speculation off` or `--dflash off`,
  command line and server alike) binds the plain set instead: SP4 attention
  projections, output gate and head (`STRIX_INK_LOWBIT_HEAD=sp4t-attn-gate`,
  decode only). The K-split router stays off in both sets
  (explicit `STRIX_HIP_MOE_ROUTE_KSPLIT=1` still selects it): it runs only on
  visits of at most 8 rows, shows no cost change there, and changes the router
  weight bits, so long requests follow another token stream and their round
  counts differ in either direction. Inside the gate arm's measured band (gfx1151, one lane,
  2,286..8,230 positions) the gate pack is required; outside it the arm lowers
  to `sp4t-attn` with a decline line. gfx1151 C1 6.4K, same binary: plain
  43.4 (W6) -> 46.0 tok/s, speculative 94.5 (W6) -> 81.1 (SP4), hence the split. It binds no K/V word: the shared K/V resolver
  keeps native BF16 (compact K/V is a capacity lever on HIP), and an explicit `--kv`
  selects any admitted form. One `strix-serve-preset/v1` startup line lists every
  member and its source. One dispatcher reads `STRIX_SERVE_PRESET` for both
  values (`wide` binds at the tier stage, `turbo-wide` at the option stage);
  an unknown value is refused once.
- `--kv nvfp4-recip` (CUDA, paged, FAST or TURBO, opt-in) selects the
  reciprocal-scale paged16 NVFP4 writer (`kv-nvfp4-g16-paged16-mae-v2`): one
  reciprocal per candidate scale instead of 16 divides, the four-over-six
  pick, and FP32 input values where the prologue holds them. Its bytes equal
  `nvfp4_group::encode_4o6` (`strix-kv-nvfp4-recip-tests`). The paged16
  default stays `kv-nvfp4-g16-paged16-mae-v1` (`x / s`, also named by
  `--kv nvfp4-mae-v1`) until the mae-v2 gate v2 and TURBO quality rows pass.
- `--kv fp8-e4m3` (CUDA, linear layout, TURBO, explicit only, no gate
  receipt) stores unit-scale E4M3 rows (`kv-fp8-e4m3-unit-v1`: satfinite cast
  of the value, no scales; `kv_grouped_rows::Fp8Unit`).
- With paging disabled, CUDA retains its explicit TURBO
  `--kv fp8` option. FP8 uses E4M3 codes and one E8M0 scale per 32 values.

On CUDA with the linear layout, `--kv-host-tail ROWS` places the last
`ROWS` positions of each global attention visit in mapped host memory.
The context capacity includes the device prefix and host tail. Sliding
attention and convolution history stay on the device. The receipt reports
the mapped rows and bytes. FP8 and mapped host KV use eager resident launches.

## Performance measurements

### Strix Halo decode

These Strix Halo measurements use Radeon 8060S graphics, 128 GB per node and factory power limits.

Measured on `697e0a9296`, 2026-11-30. FAST with default settings. One HTTP request (C1), up to 256 greedy
output tokens, after warm-up. Decode rates exclude time to first token (TTFT). Each triplet follows the
listed prompt lengths.

| Model | Hardware | Content | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| Inkling 2 Mini | 1 node | Code | Auto | 2,074 / 7,974 / 27,121 | 38.5 / 39.7 / 37.0 | 36.9 / 35.5 / 32.2 |
| Inkling 2 Mini | 1 node | Prose | Auto | 2,030 / 7,180 / 27,498 | 43.1 / 42.8 / 40.5 | 36.9 / 35.6 / 32.1 |
| Inkling 2 Mini | 1 node | Chat | Auto | 1,990 / 7,575 / 28,229 | 35.9 / 34.4 / 34.0 | 36.9 / 35.6 / 32.0 |

### Strix Halo prefill

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings except where marked TURBO. Measured
pairs used host-only USB4 transport with the 2bq layout. CLI rows at 32,500 tokens come from one run.
HTTP runs discarded warm-up.

| Model | Hardware | Route | Profile | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| Inkling 2 Mini | 1 node | HTTP | FAST | 2,280 / 9,116 / 35,170 | 1,859.6 / 2,251.9 / 1,920.9 |
| Inkling 2 Mini | 1 node | HTTP | TURBO | 2,280 / 9,116 / 35,170 | 2,131.9 / 2,441.8 / 2,076.9 |

### Strix Halo HTTP cohorts

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings. C denotes concurrent clients. Aggregate
wall-clock tok/s include TTFT, with up to 128 output tokens per request after warm-up. Runs used short
prompts and the listed slot settings.

| Model | Hardware | Server | C1 | C2 | C4 | C8 | C16 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 1 node | Auto slots, 8,192 context | 29.4 | 31.5 | 38.0 | 44.3 | 50.6 |

### RTX PRO 6000 (CUDA)

Measured on `697e0a9296`, 2026-11-30. RTX PRO 6000, 522 W power limit. FAST with default settings, HTTP
C1, one slot, 34,816-token context limit, and 256 greedy tokens per request after warm-up. Decode
excludes TTFT. Inkling used the executable built at `4598ff4edc`, with the same CUDA source
as `697e0a9296`.

| Model | Content | Drafting | Prompt (tokens) | Default (tok/s) | Plain (tok/s) |
| --- | --- | --- | --- | ---: | ---: |
| Inkling 2 Mini | Code | Auto | 2,074 / 7,974 / 27,121 | 87.6 / 88.7 / 61.0 | 88.4 / 78.3 / 56.9 |
| Inkling 2 Mini | Prose | Auto | 2,030 / 7,180 / 27,498 | 96.4 / 85.2 / 60.1 | 88.5 / 79.4 / 56.6 |
| Inkling 2 Mini | Chat | Auto | 1,990 / 7,575 / 28,229 | 90.7 / 80.7 / 58.9 | 88.6 / 78.8 / 55.8 |

Measured on `bfc66c472d`, 2026-11-30. Inkling 2 Mini CLI on one RTX PRO 6000 at 522 W.
EXACT, one request and 256 greedy output tokens. The two repeats used `STRIX_MOE_TAIL=1`.

| Content | Prompt (tokens) | Drafting on (tok/s) | Drafting off (tok/s) |
| --- | ---: | ---: | ---: |
| Code | 656 | 178.6 / 178.5 | 102.6 / 102.4 |
| Prose | 42 | 117.1 / 117.5 | 122.3 / 122.0 |

## Two nodes: replicas

The model fits one node, so two nodes serve independent requests as
replicas: one full `strix-serve` per node and `strix-router` in front. Each
request runs on one node with the single-node identity. The
`[multi_device]` section of `models/inkling2-mini.toml` declares this form;
`single` remains the default. Use `--placement replica` to select the declared two-node form.

Pin the same backend, profile, checkpoint and tokenizer on both workers: without `--backend` a build with HIP chooses HIP and a
CUDA-only build chooses CUDA, and the router checks the endpoint count and the requested tier, not the backend, so a
mixed pair would answer identical requests with different identities. `--backend` goes after `--` so it reaches the
Inkling adapter's own parser (the top-level `strix-serve --backend` is read by the shell and not forwarded to the
in-process arguments); `--profile` is a shell option and is forwarded to the adapter. Pass `--tokenizer PATH`
explicitly too: without it each worker loads the `tokenizer.json` next to its own checkpoint, the loader only checks
vocabulary size and EOS, and two tokenizers with different merges would tokenize the same request differently while
the router, which sees only health and capacity, could not tell.

```sh
# on node A and on node B: one worker each, listening on that node's private address
# (the listener defaults to 127.0.0.1, which the other node cannot reach); same --profile, --backend and checkpoint
strix-serve --model inkling2-mini --profile exact --bind NODE_A_ADDRESS --port 18196 -- --checkpoint MODEL.safetensors --tokenizer TOKENIZER.json --backend hip   # node A
strix-serve --model inkling2-mini --profile exact --bind NODE_B_ADDRESS --port 18196 -- --checkpoint MODEL.safetensors --tokenizer TOKENIZER.json --backend hip   # node B
# identity check, before any traffic: on each node, the checkpoint and tokenizer hashes must be equal across the two nodes
sha256sum MODEL.safetensors TOKENIZER.json
# and the effective identity of each worker (backend, tier/profile) must be the same on both nodes: print it with the worker's own
# command line plus --print-effective-config (the worker's listening line shows only its address; the checkpoint and
# tokenizer paths are the ones on its command line, pinned by the hashes above)
strix-serve --model inkling2-mini --profile exact --print-effective-config -- --checkpoint MODEL.safetensors --tokenizer TOKENIZER.json --backend hip
# only then check that both workers answer from the router's node
curl -fsS http://NODE_A_ADDRESS:18196/health && curl -fsS http://NODE_B_ADDRESS:18196/health
# on the node that takes the API traffic (the same tier the workers run)
strix-router --description models/inkling2-mini.toml --placement replica --profile exact \
  --replica http://NODE_A_ADDRESS:18196 --replica http://NODE_B_ADDRESS:18196 --listen 0.0.0.0:8090
# both endpoints must be listed (healthy, with capacity) before sending traffic
curl -fsS http://ROUTER_ADDRESS:8090/router/status
# then send independent requests through the router and check that both endpoints receive them
```

The router prints `effective-multi-device {...}` and refuses to start if
the model data does not admit replicas for that many endpoints (one
endpoint is refused, and so is the same `host:port` given twice: one worker
is not two replicas). Only the router executes the replica form: each
worker is a one-device launch, and `strix-serve --model inkling2-mini
--device-count 2 --placement replica -- --checkpoint MODEL.safetensors` is refused, since one
process would start one worker. In the `strix` CLI, `strix run
inkling2-mini --backend hip|cuda --asset MODEL.safetensors -- --prompt TEXT
--generate N` is a registered route: it starts the native generation CLI of
the selected backend (`strix-inkling2-mini-hip` or
`strix-inkling2-mini-cuda`, the `cli-generate` rows of the support matrix)
with the tier word and the caller's arguments. `strix serve inkling2-mini`
has no registered worker route and is refused, and `strix inspect
inkling2-mini` prints metadata only, so the standalone serving entry point
is `strix-serve`.
`strix-serve --model inkling2-mini --device-count 2 --placement replica
--print-effective-config` prints the same placement as the router. To roll
back, start the router without `--description`, or serve from one node.

Dos nodos: cada nodo ejecuta un `strix-serve` completo, escuchando en su
dirección privada (`--bind`; por defecto escucha en 127.0.0.1 y el otro
nodo no lo alcanza), y `strix-router` reparte las peticiones; cada petición
se resuelve en un solo nodo con la identidad de un nodo. Fija el mismo
backend, perfil, checkpoint y tokenizador en los dos workers (`--profile exact` y, tras
`--`, `--checkpoint ... --tokenizer RUTA --backend hip`; el `--backend` de nivel superior lo
consume el shell y no llega al adaptador), porque el router comprueba el
número de endpoints y el perfil, no el backend, y sin `--tokenizer` cada worker
carga el `tokenizer.json` junto a su propio checkpoint (el cargador solo
comprueba tamaño de vocabulario y EOS). Antes de enviar tráfico, comprueba que
`sha256sum` del checkpoint y del tokenizador coincide en los dos nodos y que la
identidad efectiva de cada worker (backend, perfil; `--print-effective-config`
con la misma línea de comandos) es la misma; solo después comprueba que
peticiones independientes llegan a ambos endpoints. Solo el router ejecuta la
forma `replica`; `strix-serve --model inkling2-mini --device-count 2 --placement replica --
--checkpoint MODEL.safetensors` se rechaza (la CLI `strix` no tiene ruta
nativa para Inkling) y el mismo `host:puerto` repetido no cuenta como dos
réplicas. Para volver atrás, arranca el router sin `--description` o sirve
desde un nodo.

Verify windows (lookup and drafter speculation on the command line) project
and attend each row with its own launches by default. The exact switch
`STRIX_INK_VERIFY_ROWS=1` (`inkling2-mini-verify-rows@1`, off in every profile
column, HIP only; CUDA declines it) projects a window of 2..8 rows through one
pitched rows head launch set, attends its rows in one lanes launch set (each
row at its own position with its one-row geometry) and records the window's
convolution inputs, so a partial commit rebuilds the histories by copies
instead of replaying the kept rows. Every row keeps its one-row arithmetic.
The command line prints `Inkling verify_rows on|off|declined`, the server's
startup line `verify_rows` (served lanes decode one row per step, so the
server's output does not change). It stays opt-in until device identity
against the per-row route.

`STRIX_INK_VERIFY_ROWS=2` adds the lanes pick: greedy picks whose scores
nobody reads (verify windows without a sampled or observing reader, served
cohorts of 2+ lanes whose groups declare no score read) go through the lanes
form of the EXACT screened head (BF16 head only; one read of the head plane
for all lanes, each lane with its one-row token). A later score read of a
served cohort lane recomputes the skipped rows through the per-row head, also
after another slot's verify window or prompt chunk (the rows are materialized
before their head inputs are overwritten); a verify window picked this way has
no later score reader. The tokens are those of the full head; it is a distinct
identity, and the startup lines print `on+lanes-pick`
(`on+lanes-pick-declined` without the BF16 screened head, and on a server with
one admitted slot or on the served CLI route, whose cohorts keep level 1).

On HIP, the command line prefills in chunks of 8192 rows (`--prefill-chunk`),
and a remainder of up to chunk / 8 rows (and more than 16) rides in the final
chunk (`STRIX_INKLING_PREFILL_TAIL=0` turns that off). A HIP server on the
command line's route uses the same schedule (`--prefill-rows` sets the chunk),
reads the whole prompt by prefill and takes the first id from its final row, as
the command line does. While another lane decodes it runs a prompt in 128-row
pieces cut inside those chunks only at 16-row wave tiles and never shorter than
17 rows, where every row keeps its route forms, so the answer does not depend
on other requests. A CUDA FAST or TURBO server instead carries the prompt
rows inside the same forward as the decoding lanes (co-forward,
`STRIX_INK_CO_FORWARD`, lever `serve.chunked-prefill`): a provisional default
bound by a CUDA startup row, so decode no longer waits for each prompt (C64
speculation off: prompt time 11.1 s -> 0.56 s, 462.6 -> 552.9 tok/s, ids
equal 8d307dd9000f). It is bit-changing until its mixed-workload identity
receipt: EXACT never runs it, HIP declines it with a strix-decline/v1 line,
and `STRIX_INK_CO_FORWARD=0` turns it off; the startup line prints
`co_forward_requested`. See docs/optimizations.md#inkling-cuda-co-forward.
The CUDA command line prefills in 8192-row chunks on the
EXACT profile and in 2048-row chunks on the others. An
explicit `--prefill-rows` without `--slots` also caps the served lanes at that
many rows, as before. The server's startup line prints `served_route` (`off`
or `declined` on the existing route; `on` adds `prefill_chunk`, `prefill_tail`
and `first_id prefill`); the command line prints `strix-prefill-route/v1`.

`STRIX_INK_CO_FORWARD=1` enables the FAST/TURBO qualification arm on a packed
server with the emits-first prompt route and resident BF16 KV. It is off by
default pending mixed-workload quality and timing qualification. The server
uses the admitted prefill chunk as the total token budget, reserves a row for
each decoding request and fills the remainder with chunks of waiting prompts.
`co_forward_tokens` in startup output and `/v1/capabilities` gives the admitted
budget (zero indicates off). `STRIX_SERVE_STEP_TRACE=1` reports prompt rows and
members sharing the forward. EXACT keeps the existing schedule.

Under memory pressure on CUDA, a GPU that cannot hold the 8192-row workspaces
of the EXACT default loads with 2048-row chunks instead: the command line
prints `strix-prefill-chunk 8192 -> 2048 (device memory)` (a shorter prompt
names its own size in place of 8192) and the
`strix-prefill-route/v1` line names the 2048-row chunk. EXACT output does not
depend on the chunk, so the generated ids are the same. Only a refused device
allocation selects the smaller chunk; any other load error is reported as is.
An explicit `--prefill-chunk` is never changed, and `--prefill-chunk 2048`
selects the smaller chunk up front. The CUDA server is not affected: it keeps
its own 128-row prompt chunks (`--prefill-rows`).

The greedy head on CUDA is the screened head in every profile (RTX identity
receipts: greedy ids equal the full head, CLI and served); an explicit
`STRIX_INK_SCREENED_HEAD=0` (`inkling2-mini-screened-head@1`) keeps the full
head. CUDA greedy picks that return no score row run the shared EXACT screened head
(`cuda/core/head_screened.cuh`, an 8-bit plane of the BF16 head built at
load): the same token and status as the full head. Steps that return or read
scores (`--logits`, sampled lanes, verify rows, cohort programs) keep the
full head; a sampled served lane reads the scores of its own step, projected
on the first read. A compact head, a plane that cannot be built, or (served) a
plane that would cost a KV slot keeps the full head. HIP keeps its own
screened head (`STRIX_SCREENED_HEAD=0` turns it off) and ignores the switch.
The command line, the gate and the server print `inkling2 head` with
`screened lever`, `full lever-off`, `full build-refused`, `full kv-slot` or,
on HIP, `screened hip-binding` / `full hip-binding`; the server's startup
line carries the same `head` field. When screened, the first screened pick
prints `inkling2 head screened first pick`, the decoder prints `inkling2 head
screened picks N` when it closes, and the CUDA step program's install line
ends with `head=screened`.

## Execution and reuse

| Stage | Shared component | Mini binding |
| --- | --- | --- |
| Weights | `strix-weight` safetensors indexer and packed K16 NVFP4/MXFP8 operand view | 822 text tensor names, extents and dtypes, including quantization sidecars. The loader exposes contiguous code and scale ranges by physical layer and projection for device residency. CPU and device expert tiles decode compact weights into BF16 operands with the checkpoint's gate/up row order. |
| Tied layers | `src/core/looped_layers.hpp` | 24 physical layers, with layers 6â€“17 visited three times for 48 visits |
| Residual and cross-pass messages | `src/core/residual_reference.hpp` | Save the prelude output and block bank. Before each repeat, capture the previous pass's second block input and final output, then restore the prelude. Read four messages from the captured bank and apply rank-64 gates. |
| Attention | `src/attn_core` causal GQA reference, prepared BF16 cache binding, dense HIP prefill and CUDA Flash | 24 query heads, 8 KV heads and dimension 128. Both backends append prepared K/V together and dispatch attention with relative logits and dynamic sinks on the same stream. |
| Short convolutions | `src/core/short_convolution.hpp` and the shared HIP/CUDA device body | Four histories per visit for K, V, post-attention and post-MoE. Full attention uses dynamic K/V taps. Local K/V and both output convolutions use static depthwise taps. The device primitive updates history after the output rows have consumed the previous history. |
| MoE | `strix::moe::RoutePolicy`, activation traits, expert-major plans and grouped BF16 WMMA/MMA | Sigmoid plus correction bias for selection of 8 of 128 experts. Normalize unbiased scores with scale 8. Softcap the two linear factors in SwiGLU and evaluate sigmoid on the raw gate. Both backends select routes, build expert-major descriptors, gather BF16 rows, project around softcapped SwiGLU and combine into token order on a single stream. The original host plan remains a fixture reference. |
| Embeddings, tokenizer and sampling | Shared embedding rows, tokenizer and logit selection | Learned embedding RMS norm, separate output matrix, final tanh softcap 30 and output vocabulary of 200058 tokens |
| Sessions and placement | `include/strix/session`, `include/strix/pair` and `include/strix/dist` | Own the weight binding by physical layer and the persistent state by logical visit. Preserve the two message-bank rows as dependencies at pass boundaries. |
| Vision and drafter | Shared image ops, serving and speculative verification | Vision tensor map and projector. Bind drafter taps and qualify rollback across all visits before enabling speculation. |

The Mini expert layout binds the checkpoint's physical-layer format and
gate/up order. The common Mini MoE dispatch binds model dimensions, BF16
scratch and softcaps, with HIP and CUDA adapters selecting backend tile sizes.
Each attention adapter binds the Mini query/KV head counts, relative logits,
sinks and window to its backend. The session plan fixes cache and history
offsets by logical visit at the largest admitted chunk so single-token decode
uses the same layout as prefill.

The routed MoE stage reuses each of its two temporary buffers after its last
reader. The gather and activation share a BF16 buffer, and the gate/up and
down projections share an FP32 buffer. This requires 13,824 bytes per routed
row, or 108 KiB per token at top-8, plus routing metadata. Choose a bounded
prefill chunk when allocating scratch.

The cache plan uses eight full-context KV allocations and 40 sliding KV rings.
At 1,048,576 positions, BF16 payload is 32 GiB for full attention and 160 MiB
for the sliding rings with one-row writes. For prefill that writes keys before
attention, size each sliding ring to hold the preceding 1023 keys and the
entire chunk. A later staged implementation can keep a 1024-row persistent
ring and expose the new chunk separately. Test prefill/decode parity across
the ring wrap before changing the storage strategy.

The residual controller shares two normalized bank rows across the repeat.
The lag projection reads the original K-by-N checkpoint layout in one launch
and keeps its FP32 accumulator and BF16 result. CUDA also reuses one
large-M activation split for compatible same-input projections.


## Verification

```sh
cmake -S tests/inkling2 -B build/inkling2-host -DCMAKE_BUILD_TYPE=Release
cmake --build build/inkling2-host
ctest --test-dir build/inkling2-host --output-on-failure
```

The root host CTest also registers the Inkling fixtures and includes a test for
the checkpoint inspector's schema and shared reader. The standalone build
runs the header-only fixtures.

`strix-hip-inkling2-mini-attention-test` is built by HIP offline CI. On a
compatible device it exercises the optional relative bias with and without
Split-K, contiguous and wrapped K/V, and Mini's cache-append path.
`strix-hip-inkling2-mini-short-conv-test` checks static and dynamic taps,
including history continuity from prefill into decode.
`strix-hip-inkling2-mini-grouped-test` exercises both expert formats,
interleaved gate/up rows, uneven route groups and Mini's down projection.
The grouped-row and expert-activation fixtures isolate ordering and rounding.
`strix-hip-inkling2-mini-moe-test` compares the full routed stage with a scalar
calculation using synthetic packed weights in both Mini formats. The CUDA
fixture uses the same calculation and packed weights. The CUDA short
convolution fixture likewise shares its data with HIP. The CUDA attention test
covers prepared full/wrapped KV, bias and sinks with both Flash layouts.

```sh
cmake -S . -B build-cuda -DSTRIX_CUDA_CORE=ON -DBUILD_TESTING=ON \
    -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-cuda --target strix-cuda-inkling2-mini-attention-test \
    strix-cuda-inkling2-mini-short-conv-test strix-cuda-inkling2-mini-moe-test
ctest --test-dir build-cuda -L inkling2 -R '^strix-cuda'
```

- [x] Pin the checkpoint and verify the original text tensor inventory.
- [x] Exercise pass restarts, message gates, state identities, score and router policies in host fixtures.
- [x] Execute the full CPU token path, including greedy generation, with a synthetic checkpoint in the published layout.
- [x] Compare CPU next-token logits with an independent calculation on a single-token prompt using the original checkpoint.
- [ ] Expand CPU parity coverage across prompt lengths, decode positions and the sliding-window boundary.
- [x] Build native text entry points and share resident execution between HIP and CUDA.
- [ ] Compare native operators with pinned reference intermediate tensors on device.
- [ ] Validate text prefill, multi-token decode and logits on a single Strix Halo with the official weights.
- [ ] Validate cache rollover, state restore and rollback for all visits.
- [ ] Qualify the integrated HIP text, CLI image and CLI DSpark paths on the original weights.
- [ ] Measure TTFT, prefill, decode and peak memory at 1K, 8K, 32K and 128K. Check long-context admission and continuation.

The [HIP qualification runbook](hip-qualification.md) records the per-gate status, device commands,
profile checks and measurement table.

Tracking #909 for Mini and #908 for Small.

### HTTP image binding and checkpoint admission

When the checkpoint contains its vision tower and projector, the HTTP service binds the same
`MiniMediaInput` and vision recipe as the serial CLI. HIP uses `vision::Encoder`; CUDA uses
`vision::CudaEncoder`. The tower loads before slot admission, so its resident allocation is
included in the available-memory decision. Tower and language-model loads share the opened
checkpoint shard. A text-only checkpoint retains the image-input HTTP 400; a partial or malformed
tower fails startup rather than advertising an unusable image adapter.

Image parts use the shared HTTP media normalizer, row budgets and embedding leases. The model's
image frames match the CLI. The shared fixed-KV cohort resolves image rows separately for each
slot and prompt slice and splices them through the resident decoder's existing supplied-row
arithmetic. Image requests use target-only decode and do not retain virtual IDs in conversation
or prefix caches. While an image lane is live, grouped and mixed prompt passes are declined;
text-only execution keeps its existing path. The image placeholder `<|unused_200054|>` is reserved:
a prompt that still holds it after media expansion (literal text of a text-only request) is refused
with HTTP 400 and is never rendered as an image frame without rows. Host fixtures cover the wiring.
The [2026-12-11 results](../../../README.md#results) include one end-to-end HTTP image timing.
Native CLI/HTTP token and state parity and broader image qualification remain pending.

HIP resolves `STRIX_INK_VERIFY_ROWS=2` under EXACT, FAST and TURBO using the existing exact
screened-head schedule and its recorded gfx1151 identity evidence. Explicit `0` restores the
builtin selection (a speculating run still requires level `1`, row verification without the lanes pick). CUDA FAST/TURBO retain
their existing values and sealed promotion keys; the CUDA decoder declines the HIP-only lever.

Conversation checkpoints still require `--profile exact`, including when FAST/TURBO requests
`--kv native`. This is an arithmetic-identity restriction, not a claim that BF16 storage differs:
the served prefill policy selects MoE, FP8-attention and dense-projection arithmetic using each
request's prompt length and position extent. Conversation checkpoint lookup uses token prefixes
and lane identity without that selected arithmetic identity. A prefix produced under one route
could therefore be restored under another. Compact KV and paged layouts add separate admission
guards. Widening admission requires route-aware keys or a certified fixed prefill route plus
same-build token/logit/state checks; matching KV storage alone is insufficient.
