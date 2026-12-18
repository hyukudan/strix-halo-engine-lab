# rot-lut pack binding

Status: **opt-in draft, default OFF.** The binding compiles and its host contract is tested; device execution,
the FAST / TURBO quality gates and timing are not run yet. No default, preset or EXACT path changes: without the
switch every launcher takes its incumbent path and the registry lookup is a single empty-table test.

A rot-lut pack is a checked low-bit pack (`strix-lowbit-pack/v3`) whose entries are `rot-lut4-g32-v1` or
`rot-lut6-g32-v1` matrices, written by `strix-rot-lut-pack-build` from a checkpoint and a plan. The binding layer
makes such a pack resident and lets the shared kernel families evaluate the bound matrices in place of the stored
weights during decode.

## Switches

| Switch | Environment | Meaning |
|---|---|---|
| `--rot-lut-pack PACK` | `STRIX_ROT_LUT_PACK` | Pack to bind. Unset = off. |
| `--rot-lut-source CHECKPOINT` | `STRIX_ROT_LUT_SOURCE` | The checkpoint file the pack was built from, when it is not the served model file (for example a pack built from the BF16 checkpoint and served with the Q8_0 file). Default: the model file. |
| (none) | `STRIX_ROT_LUT_PREFILL=1` | Full-T prompt steps of a bound routed layer evaluate the pack (below). Default off; requires a pack. Unqualified. |

The command line wins over the environment. Both forms `--rot-lut-pack PACK` and `--rot-lut-pack=PACK` are read.
The switches are server-level: `strix-hip-decode-token` and the HTTP server resolve them through the same code at
startup; restart to change them.

## Admission

The request is refused at startup, by name, when any of these holds:

- The tier is EXACT (no pack binds under `--profile exact`). A pack holding only 6-bit entries asks for the FAST
  gate; a pack with any 4-bit entry asks for the TURBO gate and is refused under `--profile fast`.
- Another low-bit weight source is on (turbo weights, the decode Q6P / IU4 / Q4 packs or taps, the Q4 head,
  a calibration tap). The sources are mutually exclusive.
- The route is not the plain default decode organization (paired prefill, a resident layer pair, image rows).
- The pack does not open, is not bound to the digest of the source checkpoint, names a tensor the model family does
  not offer, disagrees with a tensor shape, holds part of an expert bank, or holds part of a routed group
  (gate, up and down banks of one block bind together or not at all).

A pack may cover any subset of the offered matrices; the others keep their stored weights.

## What a bound matrix serves

| Site | Width used by the Qwen plan | Decode rows served | Kept on stored weights |
|---|---|---|---|
| Vocabulary head | 4-bit | single row, known windows, served cohorts | fused greedy head forms fall back to the unfused launch |
| Routed experts (gate, up, down banks) | 4-bit | single row (per-token chain); decode windows and served cohorts of 2 to 128 rows (grouped step, below), under the exact and the A8 expert configurations | full-T prefill unless `STRIX_ROT_LUT_PREFILL=1` (below), prompt rows under the reference scope |
| Shared expert, dense projections of the q8-rows family | 6-bit | 1 to 64 rows | paired-store forms, more than 64 rows, prefill |

Prompt prefill evaluates the stored weights unless the routed-expert prompt binding below is switched on. A site that
cannot be served while a pack is bound keeps its incumbent weights and writes one `strix-decline/v1` record (`lever=rot_lut_pack`) with the site and the reason.
The integer evaluation of 1 to 4 rows and of 5 to 64 rows is the same arithmetic, so a matrix has one numerical
identity across the single-row, window and cohort forms. One dense launch takes up to 64 rows;
`hip_rot_lut::project_rows_any` runs any row count as pieces of 64 through the same launches (each row's values are
those of its one-row launch; the stream's scratch is that of one piece). The vocabulary head uses it. The compiled
q8-rows sites above 64 rows are prompt rows and keep the stored weights, as the table says.

## Routed experts in windows and cohorts

A decode window or a served cohort round runs the routed experts of a bound layer as one grouped step on the plan
of the exact window union (touched experts, pair lists, status), in `src/moe_core/hip_moe_rot_lut_rows.inc`:

| Launch | Grid | Work |
|---|---|---|
| plan | the union's own | touched experts and their (row, slot) pairs |
| input stage | (hidden / 256, rows) | A8 codes and scales of every row, once per step |
| gate, up, activation | (intermediate / 8, touched experts) | one wave per output row of a touched expert, both matrices; stores the activated [gate, up] slot |
| activation stage | (intermediate / 256, pairs) | A8 codes and scales of every pair's activation row |
| down | (hidden / 64, touched experts) | one wave per eight output rows of a touched expert; one FP32 down row per pair |
| sum and commit | (hidden / 256, rows) | each row's slot-ordered sum of its pairs' down rows, the accumulation row and the BF16 row |

- The launch count does not depend on the number of rows or touched experts: no launch per expert.
- Single read: a wave decodes each tile of its matrix row once and applies it to every pair of the expert, in passes
  of at most 32 pairs (one running sum per lane, in registers; no LDS). Every touched expert is read once per matrix
  and step, whatever the row count. Gate and up share one read of a pair's activation words.
- Any row count: the kernels hold no row limit. A cohort above 32 rows only makes some experts hold more than 32
  pairs, which the same kernels walk in further 32-pair passes inside the launch: no second kernel, no extra launch,
  no LDS, the same grids. Only the step's scratch grows, linearly with the rows (A8 codes and scales of the pairs,
  one FP32 down row per pair). `include/strix/moe_rot_lut_rows_plan.hpp` states the admitted row counts, the passes,
  the grids and the scratch of a step; the launcher binds those values and `strix-moe-rot-lut-rows-plan-tests`
  checks on the host that every pair of a step of 1 to 128 rows is stored by exactly one pass and lane. What bounds
  a step is the union that feeds it (one R2 / R4 / R8 window, or a cohort union of 4 to 128 rows).
- Loads ahead: the storage words of the next tiles are issued before the first of them is decoded (two tiles of each
  of gate and up; four tiles of down, two rows of a 512-wide bank), then applied in order.
- An expert with one pair runs the per-token chain itself (every lane on that pair, no lane permute). Otherwise the
  pairs run in whole unrolled groups of two inside a pass, then one by one.
- Scalars: what the lanes of a wave share is one scalar in the fused kernels: the wave's output row (so its matrix
  rows, row scales and tile addresses) and a pair's staged row and prior sum, read from the lane that owns the pair.
  Weight and activation loads take a scalar base and the lane offset, and no address is held once per lane. The
  compiler reports 67 to 71 vector registers for the gate / up / activation kernel and 53 to 58 for the down kernel
  (gfx1151, no scratch, no spill), inside the register budget of the device's full wave occupancy; before, 142 to 146
  and 103 to 108. The values and their order are unchanged.
- One identity: each (pair, output) value is the lane schedule of the per-token chain on the same staged row (the
  same tile step and fold order), and the activation and accumulation are the per-token chain's statements
  (`routed_glu`, `routed_accumulate_step` in `src/core/lowprec_hip/rot_lut_bound_kernels.hpp`), neither contracted: the
  accumulation is a product and a sum in every translation unit, never a fused multiply-add. A row has the same bits
  as a single token, in a window and in a cohort of any size.
- The group size, the tiles loaded ahead and the output rows per down wave are compile-time constants of the trait
  and are not tuned on the device yet.

`STRIX_ROT_LUT_ROWS_FUSED=0` restores the launches this schedule replaced, with the same bits: gate and up in two
launches, the family's activation kernel, a down launch of grid (hidden / 8, row bands) that walks the touched experts
inside every block and keeps the pair sums of its band in LDS (a step wider than one band reads the touched experts
once per band), and the family's commit kernel. It is the off arm of a device comparison; read once at first use,
restart to change it. This is an EXACT schedule change.

An explicitly bound pack takes precedence over the A8 expert arithmetic: under an A8 expert configuration a layer
whose three banks are bound runs the pack on the plain step and runs its decode windows and cohort unions as the
grouped step above (same retained union workspace; the rows are viewed without the A8 operands), instead of the A8
union. A layer the pack cannot serve there (a cohort union outside 4 to 128 rows, a window outside R2 / R4 / R8, no
[gate, up] slots in the step's temporary) keeps the A8 kernels with one decline record.

The plain step evaluates gate, up and the family's activation in one launch after the input stage
(`routed_glu_valu` in `src/core/lowprec_hip/rot_lut_bound_kernels.hpp`): the two routed chains of an output share one
read of the activation words, and lane 0 stores the activation where the gate went and the up value after it, the
bytes of the separate gate, up and activation launches (the gate stays raw while the step's status reports an invalid
route, as the separate activation leaves it). A gate / up bank pair of two widths keeps the separate launches.

Device parity fixture: `strix-hip-moe-rot-lut-rows-probe-tests` compares the grouped step with the per-token chain
of every row byte for byte on random banks (windows of 2, 4 and 8 rows, cohorts of 8 to 32 rows and wide cohorts of 33, 48, 64, 96 and 128 rows, both
widths, gate and up banks of two widths, single-pair experts), in both schedules of the grouped step; it also compares
the fused sum-and-commit rows with the family's commit kernel, and the per-token chain's fused gate / up / activation
launch with its separate launches. It needs a device; the fused schedule is not run on a device yet.

## Routed experts in prompt prefill

`STRIX_ROT_LUT_PREFILL=1` (default off) runs the full-T prompt step of a layer whose gate, up and down banks are
bound from the pack, on the grouped FP16 tensor tile of the K-quant prompt envelope. The pass is the envelope's: the
same prologue, the same plan of (row, slot) assignments in tiles of 64 or 128 rows of one expert, the same K order,
FP32 accumulation, activation, fail-closed status and ordered merge. What the pack changes:

- Weights. Each tile stages its weight plane from the pack's tiles: a thread reads the code nibbles, the high plane
  (6-bit) and the tier word of its K32 groups and forms every operand in registers as
  `fp16(float(level) * tier_value(t))`. This is the format's FP16 evaluation; the register form is bitwise the
  format's (tier, code) table for all 256 (4-bit) and 1,024 (6-bit) entries (`strix-rot-lut-fp16-register-tests`),
  and the per-step staging order is checked against the table by `strix-moe-rot-lut-prompt-plan-tests`. Each output
  takes its row scale once, after the exact unscale. No table is gathered from shared memory.
- Inputs. The pack rows are stored in the rotated basis, so two one-wave launches write the rotated prompt rows and
  the rotated activation of every slot once as FP16 images, and the tiles stage them as copies. The row scale of the
  envelope gets three more bits of headroom, because a rotated value can reach 16 times the row's peak.

Gate and up of one width (4-bit or 6-bit), any down width; hidden and intermediate widths multiples of 256 inside
the envelope's geometry. The plan, the switch and the identity are in `strix/moe_rot_lut_prompt_plan.hpp`; the
decoder is `src/moe_core/grouped_rot_lut_f16.hpp` and the kernels `src/moe_core/hip_moe_rot_lut_f16_prefill.inc`.
The binding reserves the envelope's scratch at setup whether or not the K-quant envelope itself is selected, and
always in the FP32 slot layout its pass writes (`reserve_compact_activation`): a run whose K-quant selection asks for
the compact BF16 activation image keeps that image for its stored layers inside the larger reservation.

Reach. A prompt walk runs its rows inside one reference scope, where every other site of the pack answers nothing
and reads the stored weights. The single-request prompt walk declares that scope to the binding
(`hip_rot_lut::PromptWalkScope`), and the binding's own lookup (`find_bound_prompt`, rule `lookup_open`) answers at
exactly the declared depth, so the routed full-T steps of the walk reach the pack while the shared expert, dense rows
and head of the same walk keep the stored weights. An A8 envelope union step (the default prompt organization of an
A8 expert configuration such as a Q4_K file) is taken like an exact union step: the pack pass reads only the BF16
rows, routes and route weights of the envelope. A reference scope no walk declared (the speculative prompt walk with
its golden replay), a scope nested deeper and a calibration tap keep the lookup closed.

A step of a bound layer the binding does not take keeps the stored experts and writes one `strix-decline/v1` record
naming why (`step_decision`): a closed lookup (above), a step under 16 rows or not a multiple of 8 rows, route prune,
mixed gate / up widths, a missing bank or level table, a geometry outside the contract, an envelope that did not
admit the step. A closed-lookup record also names the calling thread's suspension depth, the depth a prompt walk
declared (`-1`: none) and the tap (`moe_rot_lut_prompt::scope_suffix`), so a receipt shows which scope held the rows.
Only a layer outside the pack is silent. The receipt counts the steps that ran from the pack as
`"prompt"` beside the other launch counters; with the switch on, a bound pack and `"prompt":0`, the decline records
name the reason.

The results differ in bits from the stored-weight prompt step (other weights, FP16 operands), so the form has its
own identity, `moe-rotlut-f16-prompt-v1`, and is unqualified: no device run, no gate run, no timing.

## Residency of the stored weights and upload order

A bound matrix replaces its tensor at the decode sites listed above; it does not replace the tensor. The stored
tensors of the bound matrices stay device-resident (registered with the model, as without a pack), because routes
of the same session read them:

| Reader of the stored tensor | Tensors |
|---|---|
| Prompt prefill (the shared expert and dense prompt rows; every prompt MoE form without `STRIX_ROT_LUT_PREFILL=1`) | routed banks, shared expert, dense |
| With `STRIX_ROT_LUT_PREFILL=1`: prompt steps the binding declines (short or ragged steps, route prune, table above) | routed banks |
| Rows under the reference scope and a calibration tap (with `STRIX_ROT_LUT_PREFILL=1`: except the routed full-T steps of a declared prompt walk) | every bound tensor |
| A decode step the pack declines (table above, one `strix-decline/v1` record each) | the declining site's tensor |
| The speculative drafter that shares the target's head | vocabulary head |

A served run therefore holds the pack next to the complete stored model, and the receipt states both sizes:
`resident_bytes` (the pack's device copies) and `stored_resident_bytes` (the stored tensors those copies stand in
for at decode, still resident). Leaving the stored routed banks unregistered is correct only when no route of the
session reads them. The prompt binding above removes the largest reader (full-T prompt steps), not all of them:
`moe_rot_lut_prompt::stored_release_refusal` names what is left (the binding switched off, prompt steps outside the
envelope's row contract, reference replays and calibration taps, any declined site of the layer). While it names a
reader nothing is released, `stored_released_bytes` stays 0, and the stored banks stay registered. Releasing them
needs those readers moved to the pack or refused at admission, and a device receipt of the resulting residency;
neither is part of this binding.

Upload order. The pack is the largest allocation beside the model. Its device copies need no model address, so they
are made before the model is registered when the pack and the model backing both fit the observed host and device
headroom, and are registered under their tensors' addresses once the model binding exists. Memory the allocation and
the pack file's page cache displace is then found while nothing is registered, instead of under registered model
pages (an invalidated registration evicts the queues of the process until it is revalidated). When the two do not
both fit, or with `STRIX_ROT_LUT_UPLOAD_EARLY=0`, the pack is uploaded after the model as before, behind the same
admission check. The startup stream prints the order and its reason, and the receipt carries `upload_order`
(`before_model` or `after_model`). Same copies, same registry and same bits in either order; the effect on queue
evictions is not measured yet. The early order is the default whenever a pack is bound.

Page cache of the pack file. Reading the pack leaves the whole file in the page cache: a second host copy of the
bytes the device copies hold. The upload therefore maps, checks and copies one matrix at a time and releases that
matrix's pages once it is on the device; the closing identity scan releases behind itself, and the file is released
whole when the upload ends. In the early order the cache is gone before the model is registered. These are cache
hints (`madvise` and `posix_fadvise`): no stored byte, copy, check or result changes, and
`STRIX_ROT_LUT_RELEASE_PAGE_CACHE=0` keeps the cache as before. The stored model tensors are not part of this: they
are the model's registered backing and prompt rows read them (table above), so none is released.

The startup stream closes the binding with one accounting line, and the receipt carries the same sizes
(`resident_bytes`, `stored_resident_bytes`, `stored_released_bytes`, `pack_file_bytes`,
`page_cache_released_bytes`):

```text
rot-lut residency: pack device bytes D; pack file bytes F, page cache released R, kept F-R; stored tensors
resident S (prompt rows and unserved sites read them), released 0; device-visible D+S; saved host R, device 0
```

`released` counts the bytes the kernel accepted the hint for, not pages observed leaving the cache.

## Identity and receipts

- The pack content identity is folded into the profile fingerprint, the execution identity and the prefix-cache
  key (a third owner role), so bound and unbound runs never share cached state.
- `STRIX_ROT_LUT_PREFILL=1` adds the identity of the prompt form (`moe-rotlut-f16-prompt-v1`) to the profile
  fingerprint and the execution identity, so prefix and session state computed from the pack never meets state
  computed from the stored weights. The switch without a pack is refused at startup.
- `--print-effective-config` reports `rot_lut_pack` with the identity, whether the source is the model or a
  separate checkpoint, and `prefill` with the prompt form's identity when it is on. The startup stream and the optimization receipt carry the plan: tag, tier, bound matrices per
  site, weights and device bytes.
- The device copies are admitted against available UMA / GTT before upload and appear in the owner inventory under
  `rot_lut_pack`.

## Binding another model

The layer is model-agnostic. `strix/weight/rot_lut_binding.hpp` plans pack entries against a list of model matrices
(name, site, shape, expert count, routed group); `strix/hip_rot_lut_binding.hpp` holds the device registry the shared
launchers consult, keyed by the device address of the tensor a matrix replaces; `strix/rot_lut_manifest_plan.hpp` and
`strix/hip_rot_lut_manifest_binding.hpp` do the plan and the upload for any GGUF-manifest engine. A model family
supplies one classifier function that names the site of each of its tensors (the Qwen one is
`strix/qwen_rot_lut.hpp`) and offers only tensors whose decode sites are wired.

## Open gates

Native execution on the device (including the grouped rows probe above), bitwise agreement of the bound kernels
with the host reference on the model's matrices, the FAST gate for 6-bit packs and the TURBO gate for 4-bit packs, the complete-workload check and the
no-model and model timing. Until they pass the binding stays opt-in and carries no performance claim.

The prompt binding adds its own: device execution of the four kernels on real pack tiles, agreement with the host
FP16 reference within its bound, the quality gate of the tier on prompt rows, the no-model throughput of the tile
against the K-quant tile, and the residency receipt once the remaining stored readers are closed.

Home: shared (`include/strix/weight`, `src/weight`, `src/core/lowprec_hip`, HIP backend binding).
