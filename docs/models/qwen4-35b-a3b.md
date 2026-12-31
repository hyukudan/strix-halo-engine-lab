<a id="qwen4-35b-a3b-weight-packs"></a>

# Qwen4-35B-A3B

The Qwen4 converter takes a local BF16 release directory and writes a GGUF target.
Use the pinned 1207 sidecar for automatic MTP. The converter's `--mtp-out FILE`
writes a checkpoint-derived sidecar, while automatic MTP checks the 1207 identity.
The HIP route admits this model without a switch, and its HTTP server reports the model name `qwen4-35b-a3b`
(`--http-model-id NAME` overrides it). CUDA builds still require `STRIX_QWEN_DESCRIBED_MODELS=qwen4-35b-a3b`.
See [two-node inference](../engine/serve/two-node.md#qwen4-replicas-and-paired-prefill)
for replica admission and paired prefill.

## Experimental calibrated GDN inputs

Set `STRIX_QWEN_GDN_IN_I4=1` for both HIP decode Q4 calibration capture and
loading the resulting pack to admit Q8_0 `attn_qkv.weight` and `attn_gate.weight`
as tiled Q4G64. An incumbent overlay owning the same tensor conflicts with the
pack. Unset or `0` excludes these entries and keeps GDN output and shared expert
eligibility unchanged. The switch alone supplies no weights. Device performance
and fidelity remain unqualified.

## Prepare a Q4_K target

Use the official BF16 `Qwen/Qwen4-35B-A3B` text checkpoint. Revision `849378c8` is the
text checkpoint recorded in the [BF16 fixture manifest](../../tools/qwen4/golden-bf16/manifest.json).
Keep the config, tokenizer metadata, index and safetensors shards together in `HF_DIR`.
The [converter](../../tools/qwen4/convert.py) needs Python 3 and NumPy.

```sh
python3 tools/qwen4/convert.py HF_DIR qwen4-35b-a3b-q4_k.gguf --pack q4_k --plan-only
python3 tools/qwen4/convert.py HF_DIR qwen4-35b-a3b-q4_k.gguf --pack q4_k --receipt qwen4-q4_k.json
```

The plan prints the output tensor sizes. Leave disk space for the input checkpoint,
the planned GGUF plus header and padding, and the 1207 sidecar if serving. Conversion
reads safetensors by tensor and needs host memory for the active tensor and its
quantization buffers. The receipt records tensor bytes and the output file SHA-256. The
Q4_K target fits on a 128 GiB Strix Halo node in the documented regime. Context and
HTTP slots consume additional memory.

### Native context on HIP

The model declares 1,048,576 positions. Above 262,144, request the complete capacity
with `--context 1048576 --unqualified-context` and verify the
[native rotary contract](../getting-started/engine-reference.md#command-line) in
`--print-effective-config`. The CLI and HTTP server check the checkpoint geometry
before admitting the request. The resulting `longer_context_qualified` value is
`false`. Host admission alone establishes neither memory fit nor long-context quality.
Reserve space for generation within the requested capacity.

## Generate from the CLI

[Build the three HIP tools](../getting-started/README.md#build) and
[tokenize a prompt](../getting-started/README.md#prepare-token-ids) into `prompt.ids`.
For target-only generation, run:

```sh
./build/strix-hip-decode-token qwen4-35b-a3b-q4_k.gguf --prompt-ids prompt.ids --generate 64 --no-mtp
```

For automatic MTP, place the pinned file in `MTP/` beside the target, then run
with at least 17 prompt IDs and omit `--no-mtp`. If automatic MTP is selected,
startup refuses a missing or mismatched 1207 file. The published relayout and
its receipt are available from the [1207 sidecar release](https://huggingface.co/hyukudan/Qwen4-35B-A3B-MTP-Q8_0).
Check the [runtime pin](../../include/strix/qwen35/mtp/mtp_draft_profiles.hpp) before launching.

```sh
hf download hyukudan/Qwen4-35B-A3B-MTP-Q8_0 qwen4-35b-a3b-mtp-1207-q8_0.gguf --local-dir MTP
wc -c MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf
sha256sum MTP/qwen4-35b-a3b-mtp-1207-q8_0.gguf
```

Expected size is 926,117,504 bytes. Expected SHA-256 is
`ba542b5c2c3e7809faf292d334530c95cfff6e5ebf9cd3eecdea1302df874822`.

## Start HTTP

The ordinary HIP HTTP route needs the pinned sidecar. When `--prompt-ids` is
omitted, startup automatically synthesizes a deterministic 17-token in-vocab
calibration sequence so no manual `calibration.ids` file is required. On the
first launch, model loading and golden calibration run before the listener
starts (and cache the golden for subsequent launches). Allow time for both and
wait for the listener message. The calibration input is local to startup.

In the server terminal, run:

```sh
./build/strix-serve --model qwen4-35b-a3b --asset qwen4-35b-a3b-q4_k.gguf \
  --bind 127.0.0.1 --port 8080
```

You can still supply an explicit calibration prompt file (`>= 17` whitespace-separated
token IDs from the [tokenization procedure](../getting-started/README.md#prepare-token-ids))
via `-- --prompt-ids calibration.ids --generate 64` to override the automatic sequence.

In a second terminal, send a request after the listener starts:

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Name two moons of Mars."}],"max_tokens":64,"temperature":0}'
```

The response contains the generated answer in `choices[0].message.content`.
If startup refuses the drafter or calibration route, check the sidecar path and
hash (and if using an explicit `--prompt-ids` file, verify `wc -w < calibration.ids` is at least 17).

## Tier defaults

The [model manifest](../../models/qwen4-35b-a3b.toml) selects EXACT for an
omitted profile on both launchers. Direct HIP decode selects EXACT when the
GGUF metadata identifies this target, including target-only generation.
Unidentified assets retain the native FAST fallback. Use `--profile fast`
to request FAST explicitly. Add `--print-effective-config`
to inspect the selected route. See [launcher and native profile rules](../toggles.md#profiles-and-automatic-admission).

## Weight packs

| Pack | Stored weights | Selection |
| --- | --- | --- |
| Q4_K | Q4_K routed gate/up, Q5_1 down and the Q8_0 pack defaults for the other roles | Build with `--pack q4_k`. |
| Q8_0 | Existing Q8_0 pack and its declared PLE storage | Supply the model file for the incumbent EXACT route. |
| G5 (`qwen4-udplus-g5-q5ple-v1`) | Q5_K routed gate/up, copied Q5_K or Q6_K routed down, and a Q5_1 PLE n-gram table | The HIP TURBO launcher preset selects the adjacent `qwen4fix4-g5.gguf` when present. |
| UD+5 (`qwen4-udplus-q5ple-v1`) | Q4_K routed gate/up in blocks 0–23. Later gate/up are Q5_K. | Supply the asset explicitly. TURBO qualification remains pending. |
| G5 with a Q8_0 table (`qwen4-udplus-g5-q8ple-v1`) | The G5 pack with the PLE n-gram table in Q8_0 (136 bytes per row instead of 96) | Supply the asset explicitly. Build it from a G5 file with `--repack-ple`. Qualification is pending. |
| UD+5 with a Q8_0 table (`qwen4-udplus-q8ple-v1`) | The UD+5 pack with the PLE n-gram table in Q8_0 | Supply the asset explicitly. Qualification is pending. |
| Q8HC (`qwen4-strix-q8hc-v1`) | Q8_0 experts, dense weights, indexer and PLE. Block and output HC mixers are BF16. Norms, routing and other declared auxiliaries keep FP32. | Build with the recipe-capable converter and supply the asset explicitly. FAST qualification is pending. |
| H32 (`qwen4-h32-iq4-nl-v1`) | Rotated IQ4_NL for all routed expert roles with a shared signed Hadamard basis | Explicit HIP TURBO candidate when the H32 pack binding is available. |

## Run the G5 preset

Place `qwen4fix4-g5.gguf` beside the supplied asset and select the HIP preset through
the launcher. These commands use target-only generation for the pack comparison.

```sh
strix run qwen4-35b-a3b --backend hip --profile turbo --asset MODEL.gguf -- \
  --prompt-ids prompt.ids --generate 64 --no-mtp
```

The launcher projects `--turbo-profile-model` and `--turbo-profile-model-pack`. The
decoder selects the file before discovering the drafter. It prints the selected file and
checks the declared pack against the GGUF tensor types. A missing preset file keeps the
supplied asset and emits a note. An existing preset file with a different pack is an error.

For an explicit TURBO pack comparison, pass the native weight selection after the
launcher's `--` separator.

```sh
strix run qwen4-35b-a3b --backend hip --profile turbo --asset CANDIDATE.gguf -- \
  --prompt-ids prompt.ids --generate 64 --no-mtp --turbo-weights native
```

Explicit `--turbo-weight-bits`, `--turbo-weights-pack` and
`--turbo-weights-profile-pack` also keep the supplied GGUF. Keep the pack and drafter setting fixed when changing a runtime switch.

## Build G5 and the Q8HC quality candidate

The following commands require the recipe-capable converter. `--plan-only` checks the
mapping and sizes before writing. G5 regenerates gate/up for blocks 0–23 from the BF16
release and copies later gate/up and all down from `G5_BASE.gguf`. The converter checks
source names, shapes, storage types and extents before copying.

```sh
python3 tools/qwen4/convert.py HF_DIR qwen4fix4-g5.gguf \
  --recipe tools/qwen4/recipes/g5.json --recipe-source G5_BASE.gguf --receipt g5.json

python3 tools/qwen4/convert.py HF_DIR qwen4-strix-q8hc-v1.gguf \
  --recipe tools/qwen4/recipes/q8hc.json --receipt q8hc.json
```

The converter in the base integration can build the same layout with the legacy
pack controls. Pass both source GGUF shards as a comma-separated `--take-from` list
and use the matching UD+5 file for reuse.

```sh
python3 tools/qwen4/convert.py HF_DIR qwen4fix4-g5.gguf --pack q4_k --ple-type q5_1 \
  --take-from EXPERTS-1.gguf,EXPERTS-2.gguf --reuse UDPLUS.gguf --expert-raise gate_up:q5_k@0-23
```

### Change only the PLE table

`--repack-ple` writes a pack with another storage type for the PLE n-gram table and copies every
other byte. The table is stored from BF16 values: those of the pack itself when its table is BF16,
or those of `--ple-source`, a file of the same checkpoint with a BF16 table. Before writing, the
converter stores sampled source rows in the pack's current table type and compares them with the
pack's rows, so a table of another checkpoint is refused. `--ple-stats` records the storage error
of the written table against BF16, for the whole table and for each n-gram head. `--jobs N` sets
the worker threads. The bytes do not depend on it.

```sh
python3 tools/qwen4/convert.py --repack-ple qwen4fix4-g5.gguf qwen4fix4-g5-q8ple.gguf   --ple-type q8_0 --ple-source QWEN4_BF16.gguf --ple-stats --jobs 16 --receipt g5-q8ple.json
```

The result equals the bytes of the [g5-q8ple recipe](../../tools/qwen4/recipes/README.md) and
admits as `qwen4-udplus-g5-q8ple-v1`. Stored table sizes for the 160,003,086-row table of
128 elements: BF16 40.96 GB, Q8_0 21.76 GB, Q5_1 15.36 GB, IQ4_NL 11.52 GB (256, 136, 96 and
72 bytes per row; a token reads 16 rows).

The recipe chooses the formats for the whole target. Its optional
`--mtp-out` emits the standard Q8_0 sidecar. The HIP Q8HC candidate uses the file-backed
PLE lookup for its Q8_0 table.

Evidence for these combinations is **pending integrated run**. Use the
[optimization catalog](../optimizations.md#qwen4-weight-packs) for runtime controls and the
[gate methodology](../methodology.md#tiers-and-gate-v2) for qualification.

## Block drafter

`--dflash DIR` on `strix-hip-decode-token` loads the block-diffusion drafter declared in
`[drafter.policy]` of the model file (`config.json` and `model.safetensors` in `DIR`). The
engine never fetches the drafter. It has two arms.

| Arm | Selected by | Route | Effect |
|---|---|---|---|
| speculation | `--dflash-speculate`, or `--dflash` under `--profile fast` / `turbo` on the MTP route | MTP verify window, CLI and HTTP | each target pass commits `1 + accepted` tokens |
| acceptance | `--dflash-score-only`, or `--dflash` under `--profile exact` / `quality` | serial (`--no-mtp`), CLI only | proposals scored, never verified |

```sh
# speculation (MTP route, drafter bundle beside the model)
strix-hip-decode-token MODEL.gguf --prompt-ids prompt.ids --generate 256 --profile fast --dflash DIR --dflash-speculate
# acceptance arm, for an A/B of the same proposals without a verify window
strix-hip-decode-token MODEL.gguf --prompt-ids prompt.ids --generate 256 --no-mtp --dflash DIR --dflash-score-only
```

For a recognized target, omitting `--profile` selects EXACT. With MTP active, select the
speculation arm explicitly to keep that tier. Use `--no-mtp` for the scoring arm.
The [optional post-mix schedules](../engine/speculative/block-drafter-levers.md#post-mix-storage-copies-and-draft-width)
remain off by default. Check `dflash_schedule_requests` in `--print-effective-config` and the
live `strix-dflash-head/v1` receipt after shutdown.

Status: implemented, compiled and host-tested. The tap row the checkpoint was trained on is
**not established** (see [tap point](#tap-point)): no acceptance or speed number is published
for either arm, and the speculation arm should stay explicit until the acceptance arm has named
the tap point on a device.

Both arms keep the generated tokens. Every emitted id is the target's own greedy selection, so
the ids equal those of the same command without `--dflash`.

### Speculation arm

- Before each greedy cycle the drafter proposes up to `block - 1` (7) ids after the pending id
  (`HipMtpGreedyRuntime::set_block_proposer`, `strix/spec/verify/block_proposer.hpp`). The
  route's own verify window evaluates `[pending, proposal...]` in one target pass. That window
  uses the same 2/4/8-row owners, deferred GDN rows, prefix acceptance and checkpoint restore as
  MTP drafts. The cycle commits the accepted prefix plus the target's next id. A proposal
  replaces the cycle's MTP chain and context sources; the MTP predictor still reconciles from
  the committed rows. A cycle the drafter cannot serve runs the MTP drafts: a plane short of
  the anchor, a sampled request, a JSON-constrained request or a drafter failure.
- Taps reach the committed plane from the target rows a draft can read: serial rows of the
  target producer (`HipMtpTargetHidden::set_step_observer`), every verify-window row (the
  window owners' step observers) and, of every tiled prompt block, its last context rows
  (`spec::dflash::prefill_tap_rows`; every row of a block shorter than the drafter's
  context). The plane holds rows ahead of the frontier. At each cycle it commits by the target's frontier and drops the rejected
  rows (`spec::dflash::PostMixTapLedger`). The next proposal therefore reads the taps of the
  accepted tail.
- The window is sized from the proposals' learned per-row acceptance (external rows of the
  window controller).
- HTTP with `--dflash-speculate --http-batch N` (N > 1) on one device allocates a separate
  drafter, tap store and width controller per admitted slot, including lazy slots. The second
  slot probe includes the replica cost. This is a qualification route pending native parity.
  Automatic capacity, implicit speculation, baseline and split execution keep the drafter on slot 0 only.
  A request served from the prefix cache starts without
  the taps of the restored rows: its cycles keep the MTP drafts until the rows it computes
  cover the drafter's context, then the drafter proposes again.
- Refused by name: `--no-mtp` (use `--dflash-score-only`), sampling, `--mtp-copy-wide-rows`,
  `--mtp-cohort`. The default wide copy cycle is withdrawn under this arm because its rows
  carry no drafter taps.
- Record at exit: `strix-dflash-speculation/v1`. It reports rounds, proposed, verified,
  accepted and emitted ids, restarts, declined and foreign cycles, the accepted-length
  histogram, tokens per round, and the reason proposals stopped, if any.

### Acceptance arm

- No target row reads a draft; the proposal is compared with the ids the target commits by
  itself.
- It is a single-request, eager, serial route: pass `--no-mtp`. HTTP serving and replayed
  graphs are refused by name.
- Prompt rows a tiled prefill block or a known-row window computes are tapped like the
  speculation arm's, so a prompt of any length leaves the plane serving the first generated
  anchor.
- Record at exit: `strix-dflash-shadow/v1`. It reports rounds, the accepted-length histogram,
  tokens per round, draft wall time per round, the anchors the plane did not serve yet
  (`waited`, `waiting`), and the reason the plane closed, if any.

### Common to both arms

- Taps are one H-wide row per capture layer; `--dflash-tap` names it (default `block-input`,
  the model file's `block_drafter_tap`; see [tap point](#tap-point)).
- The tap plane is windowed: a draft reads the drafter's sliding context before its anchor
  (`context_rows` in the binding record), so a tiled prompt block stores only its last
  context rows (and the sequence start), and a committed row without taps (a restored
  prefix) delays the drafter until the stored rows cover its context instead of closing the
  plane. By default the allocation covers every context position with five BF16 rows
  of H each. `STRIX_DFLASH_TAP_RING=1` requests bounded storage for a finite window.
  Check `taps.ring` and `taps.bytes` in the exit receipt. This changes only the
  drafter's raw feature storage. The target still needs its full state budget.
- The drafter reads the pack's `token_embd.weight` and `output.weight` in place in their
  checkpoint layout: Q8_0, Q5_1, Q4_K, Q6_K, BF16, F16 or F32 rows. No copy of either
  table is built. The head reads the table once per call (one launch scores every proposal
  row of a block), not once per proposal row. A table in another layout is refused by name.
- `--dflash-head auto|stored`: with `auto` (the default) the proposal rows are scored through
  the image the target bound for its own output head when the pack has one (a rot-lut head
  image), otherwise through the stored head. `stored` always reads the stored head. The
  binding record names the head.
- The shortlist head scores the static ids, the control ids and the hot-rare slots of
  `[drafter.policy.block_shortlist]` instead of every id, through the same head; a miss
  window returns a pass to the full head. A candidate's logit is the full head's logit of
  that id. It is opt-in: `STRIX_DFLASH_SHORTLIST_HEAD=1` under the fast and turbo profiles
  (the model file declares `default_on = false`); unset or `0`, every pass scores the full
  head. The lever has no device receipt of a throughput gain yet, it lowered acceptance on
  the device run of the speculation arm, and a shortlist pass is never replayed from the
  draft graph.
- The drafter runs on its own device stream and records and replays its draft pass by
  default; `STRIX_DFLASH_GRAPH=0` or `--no-graph` keeps every pass eager, as do `--baseline`
  and a YaRN run while the switch is unset. A refused recording names its cause on stderr
  ([block drafter levers](../engine/speculative/block-drafter-levers.md)).
- The speculation arm binds the width planner of `[drafter.policy.burst]`: each round's
  verify width is planned from the pass's own selector probabilities and recorded; the plan
  shortens the proposal automatically with adaptive width after observing a verify cost.
  Explicit `STRIX_MTP_BURST_DEPTH=0` disables this logistic cut; `=1` requests it through
  its ordinary tier/route admission. Baseline keeps adaptation off.
- The speculation arm sizes each block cycle's verify window adaptively
  (`STRIX_DFLASH_WIDTH_ADAPT`, default on, `0` restores the incumbent choice; see
  [adaptive width](../engine/speculative/burst-depth-and-block-drafter-contract.md#adaptive-width-of-a-block-proposal)):
  recent per-row acceptance, the burst gears of `[drafter.policy.burst]` and the arbitration
  between the block drafter and the MTP drafts by measured tokens per millisecond. The route's
  widest verify window has 8 rows, so the B16 gear drafts 7 ids there. B16 policy coverage
  in host fixtures does not establish a native 16-row verifier or device token parity.
- `STRIX_DFLASH_PASS_CARRY=1` (opt-in, default off) lets the B16 gear draft its 15 ids in one
  pass on that route: the window verifies 7 and, when it accepts them all and the target's next
  id is the drafted one, the next window verifies the other 7 with no second pass
  ([pass carry](../engine/speculative/burst-depth-and-block-drafter-contract.md#pass-carry)).
  Both launches are the route's 8-row owner. No device receipt exists yet.
- Every one of these changes proposals only: generated ids are the target's own.
- The speculation arm writes `strix-dflash-head/v1` at exit. Check the head, shortlist
  hit rate, fallbacks, tap allocation and copy counts, and planned and applied width cuts.
  With `STRIX_DFLASH_SURVIVAL_FEEDBACK=1` it also records conditional acceptance and
  paired forecast errors at each reached depth in `survival_feedback.by_depth`.
- `--dflash-rot-lut PACK` replaces the drafter's projection matrices with rot-lut images
  coded from `DIR/model.safetensors` (admitted by checkpoint digest; a layer is replaced
  whole). Calls of up to 16 rows use the integer evaluation, wider calls the FP16 tile
  step; these are two numerical identities of the drafter, not of the target.
- Record at start: `strix-dflash-binding/v1` (arm, layers, block, taps, `tap_point`, table and
  projection forms).

### Tap point

The target carries four residual streams, so "the hidden state after layer L" has more than one
H-wide reading. The drafter was trained on one of them, and the capture code of its publisher is
not public. `--dflash-tap` selects the row the tap plane stores:

| `--dflash-tap` | Row stored for capture layer L | Arms |
|---|---|---|
| `stream0` | stream 0 of the residual after layer L's MLP injection | both |
| `mean` | mean over the four streams of that residual (a sum differs by a constant factor, which the drafter's `hidden_norm` removes) | both |
| `block-input` (default) | the collapsed row layer L + 1 feeds its first block (its attention input mix of that residual) | both |

The capture ids keep the "after layer L" reading in every form. The default is the row the
model file declares (`block_drafter_tap`). To compare the points, use the acceptance arm, one
run per value on the same prompt and pack, and compare `tokens_per_round` and the
accepted-length histogram of `strix-dflash-shadow/v1`:

```sh
strix-hip-decode-token MODEL.gguf --prompt-ids prompt.ids --generate 256 --no-mtp --dflash DIR --dflash-score-only --dflash-tap mean
```

`block-input` reads the attention input mix of the next layer. The serial route runs a tapped
step as its own step, a verify window launches every step, and a tiled prompt block never
folds a step the tap reads, so the row is materialised on every route. If a route ever hands
the tap a row of another form, the taps stop with a reason in the exit record
(`taps_stopped`) and the cycles run the route's own drafts. A point that is not the trained
one changes proposals only: generated ids are the target's in every form.

Home: `src/spec/dflash` (drafter, tap target, tap ledger, proposal controller),
`src/spec/mtp` (block proposer hook, serial step observer); `apps/qwen_dflash_binding.hpp`
and `apps/qwen_dflash_taps.hpp` hold only the tapped step, the two tensor names, the model
file's policy values and the arm selection.

## CUDA serving and K-quant support

On the CUDA fast router with cuBLASLt, set `STRIX_QRTX_ROUTE_SBGEMM=1` before
startup to try one wider logits GEMM across two or more full 2,048-row chunks.
The tail keeps its usual plan. A wider plan can select a different algorithm
and change logits. Device qualification is pending. Restart with
`STRIX_QRTX_ROUTE_SBGEMM=0` (the default) to restore per-chunk dispatch.

On CUDA (`apps/cuda_qwen_serve_main.cu`), `models/qwen4-35b-a3b.toml` declares
`[drafter.policy.block_default_rows] cuda = 6`, so DFlash-2 defaults to `B=6` when the
checkpoint's native block is at least 8 and `--dflash-block` is unset. Verified live
measurements on RTX PRO 6000 (`sm_120a`):

- **`UD-Q4_K_XL` (`9ac3532cfd`)**: AR `80.17 → 176.78 tok/s` (`2.21×`); DFlash-2 `B=6`
  `251.57 tok/s` (`3.14×`, `1024/1024` exact greedy parity).
- **`Qwen4-35B-A3B-Q4_K`**: DFlash-2 `B=6` `280.96 tok/s` at 256 tokens and `294.46 tok/s`
  sustained at 512 tokens; pass `--dflash-block 8` explicitly for high-acceptance reasoning
  prompts.
- **Screened LM head (`STRIX_QRTX_SCREENED_HEAD`, default off `0`)**: with
  `STRIX_QRTX_SCREENED_HEAD=1`, the 8-bit default (`STRIX_QRTX_SCREENED_HEAD_BITS=8`) fixes
  the 2/4-bit `-10%` regression, but end-to-end throughput is roughly a wash versus `=0`
  while costing `+548.5 MiB` VRAM.

The CUDA Qwen weight path (`src/cuda/weight/ggml_sources.cuh`, `src/cuda/weight/gsq_sources.cuh`,
`src/cuda/core/moe_a8.cuh`, `src/cuda/models/qwen/qwen_moe.cu`) supports `Q2_K`, `Q3_K`, and
`IQ2_XXS` decoders as well as `Q4_K`, `Q5_K`, and `Q6_K` A8/`moe_mma` routed MoE down
projections.

## Experimental HIP expert weight reads

Both switches default to `0`. Restart the process after changing either one.
They target gfx1151 serial decode with slot-parallel float Q5_1 down, 512 input
features, whole eight-row blocks and dword-aligned weights.

- `STRIX_HIP_MOE_STEP_READER=1` touches the first routed down blocks in dispatch
  order on the execution stream before activation. The budget is one quarter
  of reported L2 capacity. Missing capacity skips the touch.
- `STRIX_HIP_MOE_NT=1` stages down weights in shared memory. Each wave streams
  a complete aligned 128-byte line. Leading and trailing fragments use cached
  reads. The shared MALL streaming off switch also disables this path.

Neither experiment has device identity or performance qualification.
