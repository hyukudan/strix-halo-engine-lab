# Teacher-forced scoring over the tiled prefill

`--teacher-forced-score` (with or without `--teacher-logits-file`) runs on the serial eager route, or on the
tiled known-prefix prefill when the run also selects it:

```
--known-prefix-window --known-prefix-full-rows --known-prefix-prefill-rows T
--known-prefix-output-policy all-rows          (the default; terminal-row and state-only are rejected)
```

plus the usual tiled-prefill budgets (`--known-prefix-workspace-budget-bytes`,
`--known-prefix-host-metadata-budget-bytes`, `--known-prefix-uma-budget-bytes`,
`--known-prefix-host-headroom-bytes`). Any other known-prefix selection with teacher forcing is rejected
at option parsing. `--generate 1` and every other teacher-forced restriction are unchanged. As for any
known-prefix route with a numerical profile, the run states the full v5 organization flags explicitly
(a bare `--numerical-profile` is rejected there); the serial route resolves the same organization
automatically, and both produce the same logits.

## Qualifying the automatic prompt route

Use `--teacher-forced-score=prompt --generate 1` to score the route selected by
the shared prompt resolver for the model, profile and lever settings. Supply
the server's admitted `--context` when comparing its tile policy. The scorer
uses the same block ladder, including merged or balanced blocks, and computes
every row's R1 head. A refusal of automatic admission fails the command.
The `strix-teacher-prompt/v1` stderr receipt records the admitted tile and
the number of tiled and total input rows. A short unpadded suffix can still
be scored by the serial decode path.

For the Qwen prompt MoE WMMA gate, `tools/qwen4/gate_capture.py engine
--native-reference` emits the EXACT recording and null arms and the FAST
replay and free-running arms using the same pack. Set
`STRIX_QWEN_PROMPT_CAPABILITY=1`, `STRIX_QWEN_PROMPT_GROUPED_MOE=1` and
`STRIX_QWEN_PROMPT_MOE_WMMA=1` on all arms for a grouped EXACT reference.
The WMMA switch applies only to admitted FAST or TURBO routes. Pass
`--require-prompt-moe-wmma` to `tools/strix-gate/gate_v2.py qual` with
`--format spool-tail`. The gate requires tiled coverage in the scoring
window, matching tile and row coverage across arms, an execution witness in
both FAST arms, and the normal route-file replay evidence.

Without the switch, FAST and TURBO select the K-quant WMMA envelope by
regime: prompts (or the serving context bound) of at least 1,024 tokens on
a K-quant expert file; a served request shorter than that runs the exact
grouped chain. `STRIX_QWEN_PROMPT_MOE_WMMA=0` keeps the exact
grouped chain; `=1` forces the envelope at any length. The receipt shows
`moe_wmma=kquant-f16-fast-auto-8k` for the automatic choice (the word
predates the 1,024-token bound and is kept for receipt readers). H32 IQ4_NL
experts stay an explicit opt-in; with the switch on, their prefill union
admits the type 201 triplet and runs the FP16 H32 grouped form, and any
row set the envelope declines takes the per-token wave rows.

Where FAST or TURBO runs the A8 routed decode set (Q4_K gate/up with the
grouped Q5_1 down), the prompt MoE takes the same envelope at every prompt
length (`moe_union=a8-envelope moe_wmma_regime=a8-all-lengths`); a step the
envelope declines runs the per-row A8 launcher. This union is the FAST and
TURBO default only on a model contract that holds its gate v2 receipt
(`[gates] fast_v2_a8_envelope`, receipt word `a8_envelope_gate=`). Without
the receipt it runs only under `--allow-pending`, and the A8 column keeps its
per-row prompt route (`moe_union=a8-envelope-gate-v2-pending`).
`STRIX_QWEN_PROMPT_MOE_WMMA=0` restores the per-row prompt route.
`STRIX_PROMPT_A8_ENVELOPE_MIN_ROWS` (default `0`, every step) scopes that union
by step size: `1` keeps the envelope for prompt steps of more than 64 rows and
sends smaller steps to the per-row A8 launcher, whose bits are the A8 column's
own; a larger value sets the first row count that keeps the envelope. Full-T
prompt steps are whole multiples of 8 rows, so a value that is not a multiple
of 8 acts as the next one (65 keeps steps of 72 rows and more). Short served
prompts pay the envelope's per-expert cost for one or two rows per expert.
The known prefill plan records the scope: a plan whose T is below it names the
serial A8 rows in its numerical identity instead of the envelope, a scoped
plan that can run the envelope hashes the scope next to it, and the launcher
refuses a step whose plan scope differs from the process scope. The prompt
capability receipt reports `moe_union=a8-envelope-scoped
a8_envelope_min_rows=N a8_envelope_below=a8-rows`. The switch stays opt-in
until its served receipt.

The `moe_route_bf16` request (`--prefill-moe-route-bf16`,
`STRIX_QPF2K_MOE_ROUTE_BF16`, on by default in the FAST profile row) also
covers this envelope: its down stores the slot dots as BF16 (2 bytes per
value instead of 4) and the ordered merge reads them with the same slot
order and FP32 chain. The effective configuration reports
`prompt_moe_kquant_route16`, and the prefill identity carries the storage.
The BF16 code operand accepts the same compact image. The prefill identity
records both the code operand and the slot format when both are selected.

On the same capability prompt route, `STRIX_QWEN_CAPABILITY_PROMPT_F16=1`
under FAST or TURBO runs the
dense projections (GDN in/out, QSA q|k|v/out, shared expert) on the FP16
WMMA forms (`launch_dense_f16`, or its same-bits `STRIX_QPF2K_DENSE` tiled
form) for each family whose widths those kernels take and whose sites reach
them without dense A8 (the QSA output needs the decode wave8 Q8_0 output
organization). An engaged family runs FP16 on every whole 32-row group of the
prompt at any row count, independent of `STRIX_QPF2K_DENSE` and the dense A8
row width; the 8..24-row remainder keeps the exact rows, as in the fast
prefill profile. HC is admitted only for a geometry the HC launcher compiles
WMMA forms for, and the launcher gates it at run time (fast path: split-K +
lane-chain wide rows; prompt-only geometry: Q8_0 packs and the out16 or
output-2 WMMA output). EXACT and quality never take it. The `qwen prompt
capability` stderr line and the `qwen.capability_prompt_f16` route-receipt
lever list every family as `engaged`, `launcher-gated:<gate>` (HC) or
`declined:<reason>`; the arithmetic has its own profile-pair identity.

With a capability HC family admitted, `STRIX_PREFILL_HC_INJECT_NORM=1`
requests the fused MoE combine, residual injection and next HC RMS normalization.
It defaults to 0. The fused kernel writes the BF16 residual streams and FP32
normalized rows for the existing down, injection-dot and up forms. The owner
provides stream-local scratch when the arena's workspace overlaps a live
input. It submits the separate launches for small or nonuniform chunks, observable
intermediate steps, unavailable scratch, other norm forms and split or segmented
prefill. Device identity and launch-time qualification are pending.

Under `--profile turbo`, `STRIX_PREFILL_TAIL_MASK32=1` (explicit opt-in, off by
default; `tail-mask32-v1`) runs that 8..24-row remainder of the GDN and shared
expert projections as one FP16 WMMA launch on the nominal 32-row layout: the
missing rows read the last valid row again and are never stored (row mask), so
no row outside the remainder is written. The row ladder and its tail policy
live in `include/strix/prompt_tail_plan.hpp`; the receipt adds
`prompt_tail=tail-mask32-v1` (or `prompt_tail=declined-<reason>` under FAST,
EXACT or the FP16 master) and the pair takes its own identity. QSA keeps its
exact-row remainder. The TURBO gate and timing are pending.

### Integer W4A4 expert body on the prompt MoE

`STRIX_MOE_EXPERT_GEMM=w4a4` asks the shared expert GEMM table
(`src/moe_core/expert_gemm_select.hpp`) for its low-bit body. On RDNA
integer WMMA (gfx11xx, gfx115x, gfx12xx) that is the integer W4A4 body:
both operands are 4-bit codes and the products are exact int32 sums on
`v_wmma_i32_16x16x16_iu4`. It runs on prefill launches only and is
reachable from the command line and the HTTP server, which share one
resolver and one loader:

- Qwen GGUF banks: the grouped WMMA prompt MoE
  (`STRIX_QWEN_PROMPT_MOE_WMMA=1`, capability route) and the fast-prefill
  MoE of the qualified route (FP16 full-row prefill profile).
- Inkling2 on HIP: the same class as `STRIX_INK_MOE_W4A4=iu4`, selected
  wherever that lever resolves to the BF16 tile.

At load each routed expert matrix gets a 4-bit image (4.25 bits per
weight). The stored tensors stay resident: decode, short prompts and the
layers the policy keeps off A4 read them. The images take the place of
the prepared direct-B planes (`STRIX_QPF2K_MOE_DIRECT_B` is declined with
`moe-w4a4-images`), so the two are never resident together.

The recipe is the model's `[moe.a4_policy]`
(`include/strix/lowprec/a4_policy.hpp`):

- `rotation` 128 with `group` 32 selects the `rot` form, the rotated
  class of `src/core/iu4a4_rot.hpp` on the grouped kernels of
  `src/core/iu4a4_dense.hpp`. Each 128-input block of the activations and
  of every weight row is rotated by the Hadamard transform. Activations
  carry one integer relative scale per 32 inputs, which costs one integer
  multiply-add per output and group; a block of 128 inputs costs one
  convert and one FMA with the weight step. Weights carry one FP32 step
  per output and 128 inputs.
- `rotation` 128 with `group` 64 selects `h128`: the same rotation with
  FP32 scales per 64 inputs on both operands. `rotation` 0 selects
  `plain`, the 64-input form without rotation.
- `weight` `mse_clip` selects the clip search for the image, `amax` the
  full-range rule.
- `a8_layers` keeps a layer's projection off A4. A layer whose gate/up is
  listed runs its incumbent kernels. A layer whose down is listed runs
  gate/up at A4 and the down on the K-quant FP16 kernel.
- `smooth_down = "calibrated"` folds a per-channel smoothing into the up
  rows and the down columns at load. `smooth_gate_up = "calibrated"`
  folds it into the gate and up columns and multiplies the prompt rows by
  its inverse in the prologue; only the `rot` form takes it.

Three switches select what is measured:

- `STRIX_MOE_W4A4_ARM=p1` (default) runs gate/up and down at A4 on every
  layer the policy leaves at A4. `p3` is `p1` with the calibrated down
  smoothing folded in. `p2` runs gate/up at A4 and the down on the
  K-quant FP16 kernel on every such layer, and builds no down image.
- `STRIX_MOE_W4A4_ACT=policy` (default), `rot` (also `g32`), `h128`
  (also `h32`) or `plain` replaces the policy's form.
- `STRIX_MOE_W4A4_SMOOTH=PREFIX` names the calibration moments of a
  smoothing fold, one file `PREFIX.L<layer>.moments` per layer. Arm `p3`
  is declined without it. A layer without a file keeps its unsmoothed
  image and the load line counts it.

On the grouped WMMA prompt MoE a full W4A4 pass runs the prompt in the same passes as the K-quant
envelope (`STRIX_MOE_PROMPT_PASS_ROWS=2048`, `4096`, `8192`, `16384` or `32768`; default 16,384 rows, never more than the call), so each 128-row tile
of an expert holds more live rows; the scratch of the step grows with the pass.

The rot image is streamed by default (`STRIX_MOE_W4A4_IMAGE=stream`): only
the weight steps of each layer (one FP32 per output and 128 inputs, the
part that needs the weight rule's search) and the smoothing factors stay
resident; before each pass one launch per matrix encodes the 4-bit codes
of that layer from the stored experts at those steps into one layer
scratch (`grouped_iu4a4_csr::enqueue_stream_gguf`, one half-wave per
column and 128-input block in the lane form of the rotation). The codes
are the codes of the resident build, so both modes compute the same bits.
The resident steps can be searched on the device from the same stored
experts (`grouped_iu4a4_csr::hip::enqueue_stream_gguf_steps`: the
encoder's decode and rotation, then the weight rule's step search in the
same lane form, bitwise the host `build_matrix` steps; no host copy of the
experts). A host build that keeps the table on the host computes only the
steps (`build_steps`, used by `step_table_from_gguf`).
`STRIX_MOE_W4A4_IMAGE=resident` keeps the whole image resident (the
previous behaviour). The memory charge follows the mode. A layer whose
stored types the device decoder does not read keeps the resident image.

Other MoE engines bind the same body through
`moe_core/routed_iu4a4.hpp` (device top-k ids, the shared expert-major
plan, raw slot rows for the engine's own combine) under their
`[moe.a4_policy]` with `STRIX_MOE_EXPERT_GEMM=w4a4` on FAST / TURBO:
Hy4 (known-rows plan, top-16), DS41 (IQ2_XXS / Q2_K, A8 input rows),
ERNIE (MXFP4, every A4 layer of the policy), GLM and MiniMax (EXL3:
`moe_core/exl3_rot_source.hpp` rebuilds the plain-basis weight block from
the trellis, the input and output scales and the 128-point transforms).
All of them stream the codes at resident steps.

An expert-parallel rank calls `routed_iu4a4::enqueue_owned` with an
`expert_rows::OwnerRange`. Each image holds the experts in that range.
Routes outside it leave their slot rows untouched. An id past the bank
fails the plan through `expert_rows::BankOwnedPolicy`. In a DS41 pair
each rank covers its 192 experts in one or more disjoint ranges.
`PrefillMoe::half_from_slots` then sums the slot rows in the original
order, preserving `y = (shared + low) + high`.

DS41 searches the weight steps on the device with
`enqueue_stream_gguf_steps`. A layer uses the same steps and codes for
all of its pieces, including the peer and local passes. A layer with no
rows on the rank skips both searches and encodes. After the prompt DS41
checks all layer status words before publishing sequence state. A failed
plan abandons the sequence.

A layer takes W4A4 only when its total prompt rows reach
`STRIX_DS41_W4A4_MIN_ROWS` (default 8192; `0` admits every layer with
rows). The count is the layer's rows in the run's row plan, so both ranks
see the same number. Below the threshold the layer keeps the A8 route and
gets no step table and no encode. As more rows share an encoding,
the cost of encoding a complete expert bank falls per row. With
the cone, the decoder layers run only a short tail of the prompt, so a
long prompt runs W4A4 on the encoder layers and A8 on the decoder layers.
The layer set therefore depends on the prompt length, and a quality gate
of this route is scored per prompt-length band. Each run prints one line,
`ds41 w4a4 summary: layers_w4a4=.. layers_a8=.. encodes=.. encode_ms=..
steps_ms=.. min_rows=.. mc=.. rows=.. cached_layers=.. cache_hits=..
a8_layers=.. w4a4_mask=.. down_a8_mask=..`, with the device time of the encodes and step
searches, the admitted pass window and the effective layer set.

`STRIX_DS41_W4A4_A8_LAYERS=1-3,36-38` is an example of an explicit
quality experiment. The list adds zero-based layers or inclusive ranges to
the model's A8 exclusions. A bare range (or `L-M:all`) covers both
projections. `L-M:down` keeps only the down projection at A8: the layer
runs gate/up on the W4A4 body, which writes the SwiGLU rows `h` to the
raw slots, and the incumbent A8 down (`PrefillMoe::down_from_slots`: the
a8g32 rows of `h`, then the FAST batch down) turns them into the slot rows
the combine reads. A whole-layer entry wins over a `:down` entry for the
same layer. `:gate_up` alone is not a DS41 route and declines W4A4, as do
invalid ranges. A `:down` word in the model's `[moe.a4_policy]
a8_layers` takes the same route. Unset or `none` restores the model
policy. Examples: `1-3,36-38` leaves layers 4 through 35 eligible before
the row threshold, and `1-3,36-38,4-35:down` keeps their gate/up on W4A4
with the down at A8. Use the same value on both ranks: the D1 vote
compares the layer set and the down-only set. Each changed layer set
needs its own gate v2 and timing receipts. W4A4 remains off by default in
every tier.

A model policy outside the DS41 binding's class (smoothing on either
projection, or a rotation or group other than 128 / 32) keeps every layer
at A8 and records the reason as a decline. It is never silently replaced
by the plain recipe.

`STRIX_DS41_W4A4_WEIGHT` (default `policy`) selects the weight image rule of
those layers. `policy` keeps the model's `[moe.a4_policy]` rule (`mse_clip`).
`mse_s16` takes the 16-level rule of `src/core/iu4a4_rot.hpp` (contract
`dense-iu4a4-rot-v3`). Weight codes use the whole signed nibble `[-8, 7]`,
and each block's step carries the sign that puts level -8 on either tail.
Per clip ratio the search tries the `mse_clip` step and both signed `amax / 8`
steps, so no block error exceeds the `mse_clip` image's. Only the step search
and the code clamp of the encode change. The kernels, the integer bounds
(`|code product| <= 56`) and the activation side stay the same. On Gaussian
(rotated) blocks the weight error is 16 % lower in squared terms. The rule is
read once per process, and two ranks vote it with the D1 fingerprint. The
summary line names it (`weight=`). It changes bits and needs its own gate v2
receipt.

### W4A4 memory admission

The server makes two decisions. At startup, after loading the drafter,
`--prefill-rows auto` checks whether it can keep a whole prompt in one
piece. For an explicit W4A4 request with two ranks, row splitting, no
expert TP and no group storage, the prefill allocates local and peer
scratch for one rank's alternating windows, with room for an unsplit
short run and exchange padding. Global positions and persistent KV keep
their full bounds; the candidate table holds the windows of one rank. The startup log gives the base
scratch estimate and a conservative credit for the smaller row buffers.
Piece selection outside the whole-prompt band keeps its existing estimate.

The shared `exec::Arena` planner assigns the temporary views for Engram,
attention, routing, shared experts and half sums. The attention lanes
join before MoE. Packed exchange buffers stay live across the shared
expert until the input gather joins. The shared output stays live through
the half sum and fused FFN expansion. The next layer starts after those
reads. The startup credit excludes savings from these reused addresses.

At request entry each rank takes the smaller of HIP free bytes and Linux
`MemAvailable`. Both readings already reflect the resident model, drafter,
KV and prefill allocations. Reclaimable pages already contribute to
`MemAvailable`. On an integrated device with a valid host reading and
total, the rank keeps the shared host floor of `max(4 GiB, MemTotal / 32)`.
Otherwise it keeps the largest of 6 GiB, one sixteenth of device memory
and the available host floor. Without host readings the device limit
applies.

The request budget covers Engram hashes, row requests and growth of the
host staging buffer, pending FAST shared projections, status words, code
storage, step tables and one MoE arena. Planning rounds each pending
allocation up to a 2 MiB boundary to allow for backing pages. Rounding
the sum once can miss a page on every step table and cause a decline
during allocation. After allocation the live counters reflect the actual
charge. Retained buffers need no additional rounding allowance.

A8 and W4A4 use the same stream. Their shared scratch fits the larger
of the A8 routing and activation storage and the W4A4 plan and workspace.
The raw slots and packed joint inputs stay separate and live until the
last consumer finishes. A cold request allocates the
agreed window directly. An existing arena can serve a smaller window
when both its workspace and its slots fit. A replacement must fit while
the old allocation is still live.

A longer prompt may need more staging than a warm plan leaves free.
After evicting optional codes, prefill can return private step tables
from the end and reuse the rest. The new last table and the layers that
share it must rebuild their steps. If even one table and the current
window prevent admission above the floor, prefill releases the layout
and retries from cold. A retained A8 arena is released only if doing so
could admit a minimum plan. Each release waits for the stream and
admission reads both counters again.

The planner first tries a full code image of the rank's experts. It
tries whole chunks from the widest pass down to the base window,
preferring to retain all eligible step tables. When necessary, the
last physical table serves several layers. Each of those layers repeats
the same search before encoding. A smaller window down to one chunk
can still run when the base window cannot fit. Only layers in the
effective mask get storage. A change to either the layer mask or the
down-only mask releases the old set after a stream wait.

A layer with A8 down uses only gate/up codes and steps. The shared
scratch fits the largest selected image. Each extra resident image is
sized for its own layer. Full step tables come first in storage, then
gate/up tables, so the last physical table can hold any remaining layer.
The model still executes layers in order.

If a dedicated full image cannot fit at the base window, a split
sequence can lend the inactive residual buffer to the first expert
range. When a smaller allocation can hold the remaining experts and
admit a wider pass, both parts stay encoded for every piece of the
layer. At tighter budgets only the borrowed range fits. Each new
piece then reuses the previous piece's last range and re-encodes the
others. This trades more encodes for lower memory use.

Each range uses its own step slice and writes only its owned raw slots.
For A8 down the ranges write packed SwiGLU rows. After the last range
the incumbent down reads them and writes the final slots. The ordinary
half sum runs once after all ranges. The current residual remains intact. The following FFN expansion overwrites the borrowed
storage on the same stream. A change to the range boundaries invalidates
the step layout.

`STRIX_DS41_W4A4_CACHE_LAYERS` bounds extra resident code images for
the first eligible layers. The default `auto` uses surplus memory after
the window, full image and all step tables fit. A number caps the count
and `0` disables extra images. Each new image must fit a fresh reading.
An optional allocation failure leaves the remaining layers on the shared
scratch. Under pressure the rank evicts cached codes before reducing
the window or declining. A resident code image becomes reusable only
after its prompt settles, while its layer, tensor addresses and steps
remain valid. `cached_layers` reports actual residency and `cache_hits`
counts layers that skipped encoding. The earlier gfx1151 check of the
resident encoder matched the complete logits digest with two hits
against `0`.

For D1 the ranks vote the switch with the D1 fingerprint, agree on the
layer mask, down-only mask and threshold, and take the smaller window
and cache cap.
Each rank can use a different number of physical step tables and a
different local image width. During allocation each rank checks both
free counters before every buffer, including between shared gate and
up projections and between the MoE arena and joint input. The budget
includes pending host staging. The second vote coordinates fallback.
A veto or required allocation failure releases W4A4 storage on both
ranks and leaves D1 on the incumbent experts with
a `strix-decline/v1` diagnostic. A successful vote admits `d1+w4a4`
(or `d1+w4a4+tp-i1152` under expert TP with the `dup` layout) for
this request only. A single rank checks its own budget at request entry.

The `ds41 w4a4 memory` line reports both free readings, the reserve,
minimum new bytes with and without a full image, host staging, eligible
layers, physical tables and proposed rows before the vote.
`stripe_experts=0` means a dedicated full image. A positive value gives
the borrowed expert count and `keep_tail=1` means the remaining experts
have their own buffer for this layer. The summary counts each range
encode separately. The `ds41-w4a4-serve-*` host tests exercise startup
sizing, concurrent views, allocation failures, expert ownership, reuse
and D1 votes with simulated readings. Dropping available memory to the
reserve after each mandatory allocation in the masked 12 GiB case
stops the next allocation and vetoes the pair.
Native timing, model fidelity and end-to-end memory pressure require
separate device checks.

`STRIX_DS41_W4A4_STEPS_AT_LOAD` (default on; `0` restores the
first-pass search) builds, at load and before the warm-up run, the step
tables of every layer a fresh prompt of up to `max_positions` rows runs
on W4A4: the run's own layer rule (the policy,
`STRIX_DS41_W4A4_A8_LAYERS` and `STRIX_DS41_W4A4_MIN_ROWS`) applied to
the most rows each layer plans for such a prompt. Decoder layers run only
the cone of trailing rows (a few thousand), below the default 8192-row
threshold, so they get no table: with `STRIX_DS41_W4A4_A8_LAYERS=1-3,36-38`
the load builds layers 4-19 (`w4a4_mask=ffff0`), not the 32 policy
layers 4-35. It uses the same kernel and inputs as a layer's first W4A4
pass. The bytes are the same, so the first long prompt reports
`steps_ms=0.0` with the same logits. One FP32 step per output and 128
inputs: 1,105,920 bytes per expert, 202.5 MiB per layer on an
expert-parallel rank (192 experts) and 405 MiB at world 1; 16 layers take
3.16 GiB per rank (6.33 GiB at world 1), 38 layers 7.5 GiB (15.0 GiB).
The tables are built only when they fit together with the code scratch,
the plan and workspace and the MoE scratch of the widest window of a
`max_positions` prompt, after the reserve; otherwise (and with streamed
experts) nothing is built at load and each layer's first W4A4 pass
searches its table as before. The load builds tables only when every
selected layer gets its own physical table in the full-image layout
(no shared last table, no expert stripe). Only a decline for memory
(or a failed allocation) frees the tables. Any other decline (for
example a prompt whose layers all stay below
`STRIX_DS41_W4A4_MIN_ROWS`) keeps the step tables and their layout and
frees the rest. A request with another layer mask or down-only mask
still releases the old set first.

The two-rank quality runner (`strix-deepseek41-prefill-quality`) scores
this route with the arm `m16_sh_eng_fast3_w4a4`. That arm requests the
incumbent options and goes through the voted whole-prompt route with the
FAST startup profile, with no row split, no cone and 64 head rows, so
D1 then runs `m16_sh_eng_fast3`'s arithmetic. Set
`STRIX_MOE_EXPERT_GEMM=w4a4` on both ranks. The runner refuses the arm
unless the route is `d1+w4a4` (or `d1+w4a4+tp-i1152` under expert TP)
with at least one W4A4 layer, so prompts
need at least `STRIX_DS41_W4A4_MIN_ROWS` rows (the 32,768-token band).
Its run line adds `route`, `w4a4_layers` and the integer `w4a4_mask`
(bit L selects layer L). The per-layer trace
(`STRIX_QUALITY_TRACE=1`) only reads data after each layer, so it is not
a term of the D1 admission and the arm writes the same diagnostic lines
as the other arms. Gate mode supports the arm with profile `diagnostic`
(the voted prefill runs D1 + W4A4 and the 64 teacher-forced `extend`
rows run exact continuation, recorded as `extend_precision=exact` in
`numerical-config.txt` alongside `route`, `w4a4_mask`, `w4a4_down_mask`
and `expert_tp_inter`). The other arms keep their
direct runs: under the switch they decline W4A4 and run A8.

The moments come from a capture run: `STRIX_IU4_TAP_DIR=DIR` on the
grouped WMMA prompt MoE records every prompt row as the gate/up input and
the SwiGLU output of every slot of each fourth prompt row as the down
input, per layer. That run uses the K-quant FP16 kernels, never the W4A4
body. `strix-calib-moments-from-rows --layout diagonal` turns the rows
into the moment files.

The body is explicit and unqualified: the table rows are off by default
in FAST and TURBO. Each form and arm has its own numerical identity and
its tier is whatever gate v2 gives it. The moment files are not part of
the identity; the receipt names the recipe. It needs a model geometry of
the class (hidden 2048 with intermediate 512, or 2560 with 640) and
memory for the images (`--print-effective-config` charges them). A layer
without an image keeps its FP16 kernels and the decline is recorded. The
receipt shows for example
`moe_w4a4=p1-h128.g32.mse.s0/h128.g32.mse.s0-unqualified` (gate/up and
down recipe); the first step prints
`MoE prefill rows: integer W4A4 g32 body`.

### Qwen4 eight-head QSA and dependent prefill controls

The Qwen4 35B-A3B HIP capability route provisionally selects eight-head FP16
QSA in TURBO for prompt bounds of 8,192 through 16,384 tokens. The prompt
length supplies the bound for CLI generation, and the configured capacity
supplies it at server startup. The automatic default covers native rotary mode.
Admission requires BF16 KV, a supported
eight-query-head group and the prefill master switch clear. The effective
configuration names the selected operator and its numerical identity.
`STRIX_PREFILL_QSA_EIGHT_HEADS=0` restores the ordinary attention kernel.
FAST keeps explicit opt-in with `=1` pending held-out qualification.
`STRIX_QSA_EIGHT_HEADS_INT8=1` (default off) also admits Int8 KV rows
(`kv-int8-tok-v1`) to the same eight-head attend body through its Int8
loaders; without it an eight-head batch over Int8 KV keeps the ordinary
attention kernel. It is an unqualified candidate pending gate v2.

Two QSA schedules are available as explicit FAST and TURBO candidates on HIP.
`STRIX_PREFILL_INDEX_SCORE_WMMA=2` with `STRIX_QSA_POOL_PACKED=1` can score
up to 256 query rows and 256 pooled key blocks per CTA in the stage batch.
The scorer uses one score-ring lease at a time and retains the K16 panel order
and headwise ReLU of `=1`. Ineligible stage batches keep their ordinary scorer.
`STRIX_PREFILL_QSA_ATTEND_TR8=1` uses the group-major eight-head attend for
admitted BF16-KV batches with one split. The batch requires `STRIX_QSA_ATTEND_BATCH=1`
and bit 6 of `STRIX_QPF2K_QSA_MASK`. A union cap keeps the four-row attend.
The individual disables are `--prefill-disable index_score_wmma,qsa_attend_tr8`.
Both candidates still need native checks, long-context fidelity and timing.

<a id="qwen-qsa-prefill-layout"></a>
For the BF16-KV eight-head batch, mask bit 14 extends bit 6 to order
the existing four-row tiles group-major. With the usual mask, use
`STRIX_QPF2K_QSA_MASK=0x6257` for the order-only comparison.
`STRIX_QSA_FAST_KV_PAIR=1` with bit 6 schedules two adjacent four-row
tiles together when the paired loader fits without spills or a loss of
resident blocks. Each tile keeps its own union, mask, causal tail and
online-softmax order. Eight-head pairs reuse the K and V loads when the
same block occurs in the same slot of both tiles' current chunks. The
explicit `qsa_attend_tr8` numerical option still selects a single eight-row
union where it is eligible.

`STRIX_QSA_POOL_PACKED=2` stores only the BF16 image of the prefill
indexer pool. Ranges, norms and VALU fallbacks widen each word to its
original FP32 container bits. The index WMMA scorer stages the packed
words in 16-byte spans. Use `=1` for both pool images or `=0` for the
default FP32 containers. These startup controls apply to both the CLI
and HTTP prefill launcher. The eight-head schedules and BF16-only pool
remain explicit pending native identity and timing checks.

An explicit TURBO BF16-code MoE schedule request can select its parent
`STRIX_PREFILL_MOE_BF16_CODE` when unset. The compact BF16 raw-dot spelling and its alias can
select the grouped WMMA envelope on compatible K-quant experts when the
envelope is unset. The BF16-code down kernel can write the same compact raw dots.
The parent operand and envelope can still be disabled explicitly.

An explicit TURBO `STRIX_PREFILL_Q8_BF16_EPOCH=1` request can select
`STRIX_PREFILL_Q8_BF16` when unset. An explicit TURBO
`STRIX_PREFILL_HC_NEXT_INJECT=1` request can select
`STRIX_PREFILL_HC_DOWN_I8` and `STRIX_PREFILL_HC_INJECT_NORM` when neither is
explicitly disabled. Existing launcher shape, layout and workspace checks
still apply. `STRIX_PREFILL_GDN_SCAN_HISTORY=1`
can select the projection halo inside the admitted FP16 chunk, with
`STRIX_QPF2K_GDN_PROJECTION_CONV=0` preserving the explicit opt-out.

`STRIX_PREFILL_PLE_PREPARED_ROWS_HASH_ASYNC=1` lets an admitted eager
single prompt stage file-mapped PLE rows before the first layer, just as
segmented prefill can stage a successor segment. The consumer validates
the staged source and row IDs and can gather inline if staging fails.

## Execution

- Every complete T-row block runs with every row's LM head (no block is headless). The head of a block
  runs as the multi-row prefetch Q8_0 head in packs of eight rows when the serial head is the prefetch
  Q8_0 head (`--prefetch-q8-lm-head`, resolved by the automatic profile): one weight read per pack, and
  per row the leaf products, lane tree and local tree of the R1 head, so every row's logits are the R1
  head's bits. Other heads keep the R1 launcher per row. The receipt names the choice
  (`teacher_forced_tiled_lm_head`).
- After a block commits, its T full FP32 rows are downloaded with one strided copy from the block arena
  (the logits stripes already exist there; no device memory is added) into one pinned host staging
  buffer of T x vocabulary floats, retained for the run and counted in the prefill runtime payload. No
  prompt-sized buffer exists on either side.
- The rows are scored like serial rows: full-vocabulary finiteness check and the same requested-logprob
  arithmetic (`compute_requested_logprobs`, shared with the serial consumer). Rows are scored in parallel
  host threads; each row's arithmetic is unchanged. They are appended to the score ledger in position
  order before the next block starts; the block's spool append (position order, one writer) runs on a
  background thread while the next block computes, and is drained before the staging buffer is
  overwritten, before any serial row and before the receipt. A final teacher input inside a block
  completes the spool without a row. `STRIX_PREFILL_TIMING=1` prints the download, scoring and spool
  times of every block.
- The unpadded suffix (fewer than T inputs) runs as serial rows through the same consumer as the serial
  route.

The logits file and the `requested_logprobs_rows` have exactly the serial route's format, order and footer
(`TMLLOG01`/`TMLEOF01`, see the teacher-forced section of
[optimization-profile.md](../decode/optimization-profile.md)).

## Numerical profiles

Rows of complete blocks carry the arithmetic of the prefill profile (`--prefill-numerical-profile`, default
`--numerical-profile`); serial suffix rows carry the decode profile, as on every tiled route (see
[prefill-numerical-profile.md](prefill-numerical-profile.md)). With a single profile the two are the same.
With a split pair a file holds both unless T divides the number of inputs. The receipt records
`teacher_forced_route`, `teacher_forced_tiled_input_rows`, `teacher_forced_serial_input_rows`,
`teacher_forced_tiled_rows_numerical_profile` and `teacher_forced_serial_rows_numerical_profile`, next to
the existing prefill/decode profile identities.

## Exactness

On the bit-equivalent tiled route qualified in D-034, the tiled prefill reproduces the serial rows bit for bit, and the multi-row
head reproduces the R1 head per row, so the logits file is byte-identical to the serial route's file for
the same inputs. This is checked on full-model runs, not inferred; see docs/decisions/decision-register.md (D-034).
