# Hybrid rot-lut overlay

Status: opt-in candidate arm. Host contract and its tests pass; every touched HIP unit compiles. No device run, no
quality gate and no timing exist yet, so no profile column names it and nothing is on by default.

The large routed MoE families keep their routed expert banks on the storage they load them in by default. The overlay
replaces the resident form of non-routed matrices and, under its own switch, of the routed banks
([routed replacement](#routed-replacement)) with entries of a checked rot-lut pack
(`rot-lut4-g32-v1` / `rot-lut6-g32-v1`, [pack loader](../../include/strix/weight/rot_lut_pack.hpp)).

| Pack role | Matrices | In the overlay |
|---|---|---|
| `head` | vocabulary projection | yes |
| `dense` | attention projections, dense FFN layers | yes |
| `shared-expert` | the always-on expert of a MoE layer | yes |
| `drafter` | a matrix read by draft passes only | yes, the target verifies every draft |
| `expert` / `routed-expert` | routed expert banks | only as rot-lut325 entries, when selected, in a family with a routed launch site ([routed replacement](#routed-replacement)); otherwise the pack is refused as a whole |

Home: [contract](../../include/strix/weight/hybrid_rot_lut_overlay.hpp) (backend neutral) and
[device half](../../include/strix/hip_hybrid_rot_lut_overlay.hpp) (HIP launches of the shared rot-lut launcher; no
kernel of its own). A family supplies a tensor naming map and the matrices it has a launch site for.

## Switches

All are unset by default. Unset means the incumbent path, byte for byte.

| Switch | Value | Meaning |
|---|---|---|
| `STRIX_HYBRID_ROT_LUT_PACK` | path | The pack. Unset, empty or `0`: off. |
| `STRIX_HYBRID_ROT_LUT_VERIFY` | 0 (default), 1 | Use 0 only for previously verified immutable local packs. Checks the index, checkpoint and optional trailer pin. Set 1 to recompute the full SHA-256 before admission. |
| `STRIX_HYBRID_ROT_LUT_CHECKPOINT` | 64 hex | SHA-256 of the source checkpoint the pack was coded from (its build receipt). Required. |
| `STRIX_HYBRID_ROT_LUT_PACK_ID` | 64 hex | Pinned content identity of the pack. Optional. |
| `STRIX_HYBRID_ROT_LUT_ROLES` | list | Any of `head,dense,shared-expert,drafter`. Default: all four. |
| `STRIX_HYBRID_ROT_LUT_ROUTED` | `off`, `rot-lut325`, `rot-lut275`, `rot-lut225`, `+` mixes (e.g. `rot-lut225+275+325`), `auto` | Bind the pack's routed-expert entries of the selected pair width(s) in place of the family's routed banks (a family with a routed launch site for the width only; first gate TURBO). Default `off`. |
| `STRIX_HYBRID_ROT_LUT_WIDE` | `off`, `f16` | `f16`: draft and prefill passes of 17 rows or more use the FP16 evaluation. Default `off`. |
| `STRIX_HYBRID_ROT_LUT_EXACT_OPT_IN` | `0`, `1` | `1`: admit the overlay under the EXACT or quality profile as an explicit candidate arm. |
| `STRIX_HYBRID_ROT_LUT_TIER` | `exact`, `fast`, `turbo`, `baseline` | The tier of the run. The family's defaults resolver exports it; unset is `exact`. |

A parameter set without the pack, an unknown value, or a preset tier that differs from the resolved one is refused
with the variable's name.

## Admission

1. Tier. A pack of 6-bit entries only needs FAST or TURBO. A pack with a 4-bit entry needs TURBO. EXACT and quality
   need the explicit opt-in; the run then has the pack's identity, not EXACT. A baseline run refuses the overlay.
2. Binding. The pack must be the checked container version, bound to the stated checkpoint digest and, when pinned,
   to the stated content identity. Each bound matrix verifies its payload digest when it is mapped.
3. Roles. Every entry must be a matrix of the family, labelled with the role the family gives it, with `K % 256 == 0`
   and the declared shape. A head may also be labelled `drafter`: it then serves draft passes only. One routed bank,
   router, norm or foreign tensor refuses the whole pack.
4. Launch sites. A selected role without a launch site stays on its incumbent storage, with one record per role.

Every refusal is one `strix-decline/v1` record with lever `hybrid_rot_lut` and effective value `incumbent`. Nothing
is half bound.

## Evaluations

| Pass | Rows | Evaluation |
|---|---|---|
| decode, verify | any | integer (`rows_valu` up to 4 rows, `tile_iu8` up to 64; wider passes are cut into 64-row launches) |
| draft, prefill | below 17, or wide route off | integer |
| draft, prefill | 17 or more, wide route `f16` | FP16 (`tile_f16`), its own numerical identity |

Decode and verify always use the integer evaluation, so a verify window reproduces the decode bits.

## Family bindings

| Family | Naming map | Launch site today |
|---|---|---|
| DeepSeek-V4.1 | [ds41_hybrid_rot_lut.hpp](../../include/strix/ds41_hybrid_rot_lut.hpp) | head, in the device forward (one rank and the pair) and in the serving batch forward (one lane and a cohort) |
| GLM-5.3 | [glm_hybrid_rot_lut.hpp](../../src/glm/load/glm_hybrid_rot_lut.hpp) | head, target and MTP draft head passes; routed expert banks of completely coded layers |
| MiniMax-M3.1 | [mm_hybrid_rot_lut.hpp](../../src/minimax/engine/mm_hybrid_rot_lut.hpp) | head, target tiles, draft logits and prefill logits |

Each rank launches its vocabulary slice as a row window of the one resident head. The dense and shared-expert roles
are admitted by the contract and stay on their incumbent storage until their sites bind the shared launch.

### Residency: replace, never add

A bound matrix whose label serves every pass of its site (`head`, `dense`, `shared-expert`) supersedes the
incumbent matrix it covers (`supersedes`, `keeps_incumbent`). The family does not keep both. It either skips the
incumbent at plan time, or releases it once the overlay matrix is resident and its window is verified. A matrix
labelled `drafter` serves draft passes only, so its incumbent stays for the target passes. A tensor-parallel family
passes its rank's rows of the head (`RowWindow`, `even_rows`) to `HybridDevice::open`. Only those rows are then
uploaded, in the layout `rot_lut::resident_bytes` states, and `head_window` serves slices inside them. A launch on
the window reads the same bytes as the same launch on that window of a whole upload, and
`strix-hip-hybrid-rot-lut-window-tests` compares the two bit for bit. `Residency` is the load receipt:
`replaced_base_bytes`, `overlay_bytes`, `net_saved_bytes` (against the run without the overlay),
`saved_vs_additive_bytes`, and `double_resident_bytes`, a superseded incumbent left resident. The receipt counts
that last case as a defect.

GLM-5.3 binds both rules. Each rank uploads its vocabulary rows `[vocab0, +vocab_n)` of the pack head, which is the
trellis head's own out-slice. A head labelled `head` then releases the prepared trellis head (`Lib::release_prepared`).
The load line prints `hybrid_rot_lut residency ...`. DeepSeek-V4.1 and MiniMax-M3.1 still upload the whole head
and keep their incumbent heads. Adopting the window and the release there is a per-family binding of the same
calls.

The DeepSeek-V4.1 rank command line and the HTTP server open the overlay through the same call
(`HybridDevice::open`, `head_window`) and launch the head through the same one (`HybridDevice::launch`, decode
pass). A step of one row writes each slice in place in the logit row; a step of more rows (a verify window, a
cohort of lanes) writes contiguous rows per slice. [ds41_head_rows.hpp](../../include/strix/ds41_head_rows.hpp)
holds that placement rule for both forwards, and `strix-deepseek41-head-rows-tests` pins it. A head step with
the overlay runs eagerly (no captured head graph) in both. Prompt prefill keeps the model's own head on both
entry points: the overlay has no prefill head site in this family.

The DeepSeek dense and shared-expert sites stay unbound for a stated reason. The overlay's launch evaluates one
matrix, or a row window of it, from FP32 rows to FP32 rows. The attention projections of the pair run as rank
slices placed side by side, the output projection is cut by input columns with the two halves summed across the
exchange, and the shared expert reads the 8-bit activation pack it shares with the routed experts and overlaps
that exchange. The MiniMax-M3.1 sites are in the same position: its output projection runs on each rank's input
columns and publishes into the exchange, and its shared expert runs as a bank of the expert kernels. None of
these is a row window of one matrix, so binding them is a trait of those kernel families and their exchange
plans. The head is the one site of these forwards that already is a single matrix to FP32 scores.

## Routed replacement

`STRIX_HYBRID_ROT_LUT_ROUTED=rot-lut325` binds the routed-expert
entries of the pack in place of the family's routed banks. It is off
by default. Off, an admitted pack's routed entries stay unbound and
the routed banks are untouched. `rot-lut275` is the same statement for
[2.75-bit entries](rot-lut325.md#rotlut-275) of a family whose routed
launch reads that width. `rot-lut275+325` (`rot-lut325+275`, `auto`)
binds both widths, so a mixed pack replaces each layer at the pair
width the pack codes for it. Selecting a single width leaves entries of
the other width unbound.

- **Entries.** One [pair entry](rot-lut325.md#pack-entries) per
  expert matrix, labelled `routed-expert` (or `expert`), of the
  checkpoint shape. A routed matrix in a width the family has no routed
  launch for, or under another label, refuses the pack. So does a pair
  entry for a matrix that is not routed.
- **Layers.** One rule for every family
  (`include/strix/weight/hybrid_rot_lut_routed.hpp`): a layer is
  replaced only as a whole, when every expert matrix of the layer is a
  bound pair site of the checkpoint shape and one width. A resident
  bank is contiguous tiles of one format, so a layer that mixes both
  widths keeps its incumbent bank. Each layer that is coded and not
  replaced gets one decline line. A family supplies its tensor names,
  shapes, widths and the layers that are not this run's.
- **Tier.** A pack with a pair entry has first gate TURBO. EXACT
  needs the explicit opt-in arm. A baseline run refuses it.
- **Plan-time skip.** `keeps_incumbent` is false for a bound routed
  site. The family skips the incumbent bank in its memory plan and in
  its load, so the incumbent bytes are never allocated. The residency
  receipt counts a replaced layer whose incumbent matrix is resident
  as `double_resident_bytes` and the load stops.
- **Evaluation.** The family's routed launch on the shared integer
  walk (`rot-lut325-h64-pair-a8g64-v1`,
  `rot-lut275-h64-pair-a8g64-v1`), for every pass.

GLM-5.3 is the first family with a routed launch site
(`src/glm/load/glm_hybrid_rot_lut.hpp`,
`src/glm/engine/glm_rot_lut325_moe.hip`).

- A MoE layer is replaced when the pack codes all 288 x 3 routed
  matrices of that layer. A layer coded in part, and the MTP layer,
  keep their EXL3 routed slices, each with one decline record.
- A rank holds its window of every expert: the rank's output rows of
  gate and up, the rank's input groups of down. One allocation per
  layer, 1,472,200,704 bytes per rank at world 2.
- Decode and verify rows run one input stage per row, the gated walk
  with the R15 activation, the activation stage, the down walk and the
  R16 combine. The shared expert stays on its EXL3 arithmetic.
- Prefill rows of a replaced layer take the same seam in blocks of
  8 rows. The planned prefill MoE of the other layers is unchanged.
- A replaced layer does not publish its partial from a kernel, so the
  pair exchange carries it for that layer. The publication query is per
  layer: every layer that keeps its EXL3 routed slices keeps the direct
  publication and split-frame overlap of the incumbent seam, with the
  same kernels as a run without the overlay.
- Both ranks must replace the same layers from the same pack. The
  rank policy handshake refuses a mismatch.
- The fast_i4 model format, the 4-bit integer prefill and the
  reference MoE seam are refused together with the switch.

The run identity is `glm-routed-rot-lut325-a8g64-v1`. It has no gate
receipt yet: device parity of the walk, the FAST / TURBO gate against
the EXL3 path and complete-workload receipts are owed before any
default. The seam's device workspace is owned by one member, so a
constructor that fails part-way releases what it allocated.

### DeepSeek-V4.1

`include/strix/ds41_hybrid_rot_lut.hpp` states the routed replacement
for this family on both pair widths. It is a host statement and a
launch trait; no forward binds it yet.

- **Names.** A routed matrix is a member of a GGUF bank
  (`blk.L.ffn_gate_exps.weight#E`, the plan tool's entry name) or a
  tensor of the released checkpoint (`layers.L.ffn.experts.E.w1.weight`:
  `w1` gate, `w3` up, `w2` down).
- **Geometry.** A rank holds whole experts of its range: gate and up
  `[expert width, hidden]`, down `[hidden, expert width]`, 832 bytes
  per 2048 weights at 3.25 bits and 704 at 2.75.
- **Window.** `routed_reference` is the CPU statement of one routed
  window: the shared input stage, the integer walk of gate and up, the
  family's clamped SwiGLU in FP32, the input stage of the activation
  and the integer walk of down, one raw vector per slot. Route weights
  and the ordered combine with the shared expert stay the family's
  step. The device sequence is `stage_a8`, `swiglu_clamped_a8`,
  `stage_a8`, `project_a8` of the shared launchers;
  `swiglu_clamped_a8` is the gated walk with the clamp trait at limit
  10 and refuses another limit. Its gfx1151 kernels use no scratch.
- **Identity.** `ds41-routed-rot-lut325-a8g64-v1` and
  `ds41-routed-rot-lut275-a8g64-v1`.
- **Status.** The family the two forwards open declares no routed
  site, so they refuse a pack that codes a routed bank, as before, and
  every default path keeps its bits. `kRoutedFamily` is the admission
  a forward opens once its routed step launches the sequence above
  and its memory plan skips the incumbent bank of a replaced layer.
  Owed before that: the launch seam in the batch forward, the device
  forward and prefill, the plan-time skip with its residency receipt,
  the two-rank agreement on replaced layers, device parity with
  `routed_reference`, and the TURBO gate against the exact path.
  `strix-hybrid-rot-lut-overlay-tests` covers names, admission, the
  layer plan and the window on synthetic banks of both widths.

## Qualification still owed

- Device parity and timing of the head site on each family (no-model bench first, then a model run).
- Gate v2 on the pack arm against the exact path of the same engine, with the held-out manifests the pack was built
  with. Until a gate verdict and a measured gain exist the overlay stays opt-in.
