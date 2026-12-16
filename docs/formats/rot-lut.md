# rot-lut weight format (`rot-lut4-g32-v1`, `rot-lut6-g32-v1`)

[English](rot-lut.md) · [Español](rot-lut.es.md)

rot-lut is the engine's own low-bit weight format for matrix products on RDNA 3.5 (`gfx1151`, Strix Halo).
It stores a matrix at 4 or 6 bits per weight. The weights are rotated, mapped to a per-matrix non-uniform level
table and scaled per 32 weights in quarter-octave steps. Packs are bound to the checkpoint they were coded from.

| Item | State |
| --- | --- |
| Format contract, host reference, calibrated coder | Implemented, host tests pass |
| Pack tool `strix-rot-lut-pack-build` | Implemented (`--auto 4+6` and custom plans) |
| HIP launcher and kernels (`rows_valu`, `tile_iu8`, `tile_f16`) | Implemented, bitwise parity with the host reference on `gfx1151` |
| Device bench `strix-hip-rot-lut-pack-bench` | Implemented, no model |
| Engine binding (loader, opt-in switches) | **Opt-in bindings implemented (default OFF).** Qwen HIP binds `--rot-lut-pack` / `STRIX_ROT_LUT_PACK` ([rot-lut pack binding](../engine/rot-lut-pack-binding.md)); Inkling 2 Mini, Hy4 and ERNIE bind `STRIX_ROT_LUT_PACK` ([family multipliers](../engine/family-multipliers.md)); DeepSeek V4.1, GLM-5.3 and MiniMax M3.1 bind `STRIX_HYBRID_ROT_LUT_PACK` ([hybrid rot-lut overlay](../engine/hybrid-rot-lut-overlay.md)) |
| Model quality (gate v2) and end-to-end tok/s | Opt-in TURBO measurements exist for Qwen4-35B-A3B `rot_lut4+6` ([results](../results.md)); full gate v2 verdicts and promotion to tier defaults remain pending per route |

The pack format, tools, kernels and opt-in family bindings can be used today to build, inspect, time and test packs.
No profile enables a rot-lut pack by default until its route passes the required quality gate.

- [What it is and why it exists](#what-it-is-and-why-it-exists)
- [How a weight is stored](#how-a-weight-is-stored)
- [How the device evaluates a matrix](#how-the-device-evaluates-a-matrix)
- [How the coder chooses the bytes](#how-the-coder-chooses-the-bytes)
- [Pack files and checkpoint binding](#pack-files-and-checkpoint-binding)
- [Where to use each width](#where-to-use-each-width)
- [Step by step: build, inspect and time a pack](#step-by-step-build-inspect-and-time-a-pack)
- [Measured results](#measured-results)
- [Open work](#open-work)
- [Source map](#source-map)

## What it is and why it exists

Decode on Strix Halo reads every weight of the active layers once per token. The bytes read set the token rate, so
the format aims to minimise them. It also needs exact integer arithmetic so that every row count gives the same
bits. rot-lut combines five parts:

1. **Rotation (Walsh–Hadamard, 256 wide).** Every block of 256 inputs is multiplied by a fixed orthogonal matrix
   `R = (1/16) H256 D`. `H256` is the Sylvester Hadamard matrix and `D` is a fixed sign diagonal. The stored rows are
   `W' = W Rᵀ`, and the consumer rotates its input once: `y = W x = W' (R x)`. A rotation spreads a single large
   weight or input over its 256-block, so fewer bits cover the remaining spread. This is the `iu4r-h256-v1` basis of
   [`src/core/iu4r.hpp`](../../src/core/iu4r.hpp).
2. **Per-matrix non-uniform level table (LUT).** A code is a sign and an index into a table of 8 (4-bit) or 32 (6-bit)
   int8 magnitudes in `[1, 127]`, strictly increasing and with no zero level. The coder fits one table per matrix to
   the shape of that matrix's weight distribution. Uniform levels would waste codes in the sparse tails.
3. **Quarter-octave micro-tiers.** Each group of 32 weights has a 4-bit tier `t` and is scaled by `2^(-t/4)`, from 1
   down to `2^-3.75`. The step between tiers is about 16 %. Each group therefore fits the table to its own range
   for 4 bits per 32 weights (0.125 bit per weight).
4. **One FP32 scale per output row.** With `iso-var` the head's row scales can also be corrected to restore the
   variance of each row's output. Without that correction, quantisation shrinks the logit spread
   ([variance correction](#variance-correction-iso-var)).
5. **Checkpoint binding.** A pack records the SHA-256 of the checkpoint, plus a source, calibration and payload digest
   for every matrix. The loader refuses a pack coded from other bytes
   ([pack files](#pack-files-and-checkpoint-binding)).

The value of a stored weight is

```text
weight(row, j) = s_row * 2^(-t_g / 4) * level(code_j)
level(code)    = (sign ? -1 : +1) * table[index],   code = sign << (Bits - 1) | index
```

## How a weight is stored

A row is `K / 256` tiles. A tile is the work of one 32-lane wave, and every field is 4-byte aligned. This layout is
called "wave-striped".

| Width | Tile bytes | Tile layout | Bits per weight (tiles) | With the row scale, K = 2048 | K = 512 |
| --- | ---: | --- | ---: | ---: | ---: |
| `rot-lut4-g32-v1` | 132 | 32 words of eight 4-bit codes, then one word of eight tiers | 4.125 | 4.141 | 4.188 |
| `rot-lut6-g32-v1` | 196 | the 4-bit low plane as above, 32 half-words of the 2 high bits, then the tier word | 6.125 | 6.141 | 6.188 |

- Word `l` of the low plane holds elements `8l .. 8l+7`, with element `j` in nibble `j % 8`.
- Nibble `g` of the tier word is the tier of elements `32g .. 32g+31`.
- Per-tensor header (`8 + 2^(Bits-1)` bytes): version `1`, bits, log2 tier group `5`, flags `0`, log2 tile `8`, three
  zero bytes, then the int8 table.
- `K` (the input width) must be a positive multiple of 256. Matrices with any other width cannot be coded.

## How the device evaluates a matrix

There are two numerical identities.

**Integer identity (decode, M = 1 .. 65,535 rows).** The rotated input is coded as signed 8-bit values with one FP32
scale per 256-block. For each output row and input row:

```text
d_g      = sum over the 32 elements of group g of level * a8               (int32, exact)
tile_sum = fma(tier(t_7), d_7, ... fma(tier(t_0), d_0, +0) ...)            (FP32, g ascending)
acc      = fma(tile_sum, s_row * act_scale, acc)                           (FP32, tiles ascending)
```

The integer dots are exact, and the two FP32 steps have a fixed order. Any schedule that keeps this order gives the
same bits, so the lane schedule and the tensor schedule are bitwise equal.

**FP16 identity (prefill and wide drafter batches).** Weights are expanded through a 256-entry FP16 table
`fp16(level * 2^(-t/4))` and multiplied against FP16 inputs with the FP16 tensor step. The FP32 accumulation order
inside the tensor instruction is not fixed by the contract. This identity is therefore checked against a double
reference within `(K + 4) * 2^-24` of the absolute sum, not bitwise. It is a separate identity from the integer one.

| Schedule | Rows (M) | Hardware path | Identity |
| --- | --- | --- | --- |
| `rows_valu` | 1 .. 4 | One wave per output, packed 4-byte integer dots (any wave32 device) | Integer |
| `tile_iu8` (`tile_iu8_multi`) | any, default from M = 4 | Signed 8-bit 16×16×16 tensor step; a workgroup covers 64 outputs × up to 64 input rows and decodes each weight once for all of them | Integer (bitwise equal to `rows_valu`) |
| `tile_f16` | any | FP16 tensor step | FP16 (bounded) |

`tile_iu8` and `tile_f16` need the RDNA 3 / RDNA 3.5 tensor instructions and fragment layout. On other devices
their launchers refuse with `hipErrorNotSupported` instead of computing something else. With the launcher default
(`kLaneScheduleRows = 3`), the integer path takes `rows_valu` up to 3 rows and `tile_iu8` from 4 rows. Both give
the same bits.

**Decoding without a table in memory.** A 16-entry codebook is held in four registers. Codes are mapped to level
bytes with the AMD byte-permute instruction (`v_perm_b32`). A 4-bit word of eight weights decodes in eleven integer
operations, with no memory lookup and no sign step. 6-bit codes use two such codebooks and a byte mask. The host
statement of the permute rule is `byte_select_model` in the format header. The device parity fixture probes the
instruction against it before it compares any kernel result.

## How the coder chooses the bytes

The coder runs on the host and reads the source values directly (BF16, Q8_0, other formats the pack source reader
decodes, or an expert of a GGUF bank). It never reads an intermediate quantised copy. It has two modes:

- **Plain** (no `--moments`): it minimises the squared weight error in the rotated basis.
- **Calibrated** (`--moments`): it minimises the output error `(w - q)ᵀ H (w - q)`, where `H = Σ x xᵀ` is the second
  moment (a Hessian proxy) of the inputs that actually feed the matrix, rotated like the weights.

Each matrix goes through these steps ([`host_rot_lut_calib.hpp`](../../include/strix/weight/host_rot_lut_calib.hpp)):

1. **Table fit.** The coder starts from a generalised-Gaussian Lloyd-Max grid that matches the kurtosis of the
   group-normalised weights. It then refines the levels by least squares on up to 512 sampled rows, weighted by the
   input energies when moments are given.
2. **Start scale.** It tries nine row scales, from `peak / top level` down to half an octave below. A smaller scale
   clips the peak but tightens the grid of every group.
3. **Error-fed coding** (calibrated). Codes are chosen in ascending `K`, and each input's rounding error is fed
   forward to the inputs not yet coded through the verified inverse factor of the damped `H`. The factor is checked:
   `max |Uᵀ U H − I| < 1e-5`, or the build stops. `rtn_guard` keeps the result no worse than plain nearest-level
   coding.
4. **Refit and descent.** A closed-form refit of the row scale and a joint refit of each group's tier and codes
   alternate with coordinate-descent sweeps (`--sweeps`, default 3). A step is accepted only when it lowers the
   output error.
5. **`frozen_guard`** (on by default). Each row also runs the refit that keeps its codes, from the same start. The
   row keeps whichever path ends lower, so it is never above either path. This doubles the refit and descent cost
   of each row.

The coder gives the same bytes for any thread count and any host instruction set. Its sums never use fused
multiply-adds, and every reduction keeps a fixed order. The `strix-rot-lut-calib-fma-hash` test compares a build
with FMA available against the base build.

### Variance correction (`iso-var`)

Quantisation removes a little energy from each row. For the vocabulary head this narrows the logit distribution.
`iso-var=ALPHA` multiplies each row scale by `(wᵀ H w / qᵀ H q)^(ALPHA/2)`, clamped to `[0.98, 1.12]`. A row with
poorly estimated energies therefore moves its logit only by a bounded factor. Without moments, `H = I`. `ALPHA` is in `[0, 1]`, and 0 leaves
the scales unchanged.

### Routed experts (`cone=`)

A rarely routed expert sees few calibration rows. `cone=POOLED[:TAU]` shrinks that expert's own moments towards
the bank's pooled moments: `H_e = n/(n+τ) H̃_e + τ/(n+τ) H̃_pool + damp·I`. The default `τ` is 512 rows for
`K ≥ 2048` and 128 below. An expert that was never routed codes against the pool.

### Shared factors (`FactorCache`)

The inverse factor depends only on the moments and `--damp`. Matrices that read the same input share one factor:
for example q, k and v of a layer, or gate and up. The factor is built at the first such matrix and released after
the last. `--no-factor-cache` builds one factor per matrix instead and gives the same pack bytes.

## Pack files and checkpoint binding

`strix-rot-lut-pack-build` writes the shared low-bit pack container in its checked version,
`strix-lowbit-pack/v3` ([`rot_lut_pack.hpp`](../../include/strix/weight/rot_lut_pack.hpp)):

- **Checkpoint binding.** The pack records the raw SHA-256 of the checkpoint it was coded from. Opening the pack
  with `--weights` hashes the checkpoint and refuses a mismatch.
- **Per-entry digests.** Each matrix carries a source digest (the bytes it was coded from), a calibration digest
  (the statistics file, input name and coder options) and a payload digest. The file also has a whole-file digest.
- **Content identity.** This is one hash over everything above. Receipts quote the short tag, and a binding pins the
  full identity.
- **Pack identity.** `rot-lut4-g32-v1` (every entry 4-bit), `rot-lut6-g32-v1` (every entry 6-bit) or
  `rot-lut4+6-g32-v1` (both widths), followed by `@` and the first 16 hex digits of the content identity.
- **`first_gate`.** This names the quality gate to run first: `fast` for a pack of 6-bit entries only and `turbo`
  for any pack with 4-bit entries.
- **Alignment.** Each payload starts at a 4096-byte file offset, so the planes are word-aligned in a mapping.

The pack is a sidecar. It holds only the matrices named in its plan, and the checkpoint still supplies everything
else (embeddings, norms, routers and so on). The examples below use the file suffix `.rotlut-pack`; the tools do not
require any particular suffix. The engines' existing loader (`LowbitPack::open`) refuses rot-lut packs, so a pack is
used only where a binding asks for the rot-lut loader.

## Where to use each width

### Bytes per weight compared with common GGUF block types

The table lists storage cost only. Quality relative to these types has **not** been measured for rot-lut (see
[open work](#open-work)).

| Storage | Bytes per 256 weights | Bits per weight |
| --- | ---: | ---: |
| `rot-lut4-g32-v1` (K = 2048, row scale included) | 132 + row share | 4.141 |
| GGUF `Q4_K` | 144 | 4.500 |
| GGUF `Q5_K` | 176 | 5.500 |
| `rot-lut6-g32-v1` (K = 2048, row scale included) | 196 + row share | 6.141 |
| GGUF `Q6_K` | 210 | 6.5625 |
| GGUF `Q8_0` | 272 | 8.500 |
| BF16 | 512 | 16 |

Mixed GGUF checkpoints raise sensitive tensors to wider types, so their average bits per weight is above that of
their base type.

### Placement guidance

This is guidance for writing plans. It is not a qualified default. Every placement still needs its own gate.

**Models up to about 100B weights** (Qwen4-35B-A3B, Inkling 2, Nemotron, Hy4, ERNIE): code the whole model in
rot-lut4+6.

- 4-bit: routed experts and the vocabulary head (head with `iso-var`).
- 6-bit: dense projections, attention, shared experts and any matrix the plan marks as sensitive.

**Large MoE models of 300B to 500B weights** (DeepSeek V4.1, GLM-5.3, MiniMax M3.1): proposed hybrid.

- Keep the routed experts in the EXL3 trellis format (format attribution: exllamav3) at about 3 bits per weight,
  through the shared [trellis codec](../engine/kernels/trellis-codec.md).
- Code the vocabulary head, dense and attention matrices and the drafters in a rot-lut sidecar pack.
- Memory arithmetic, not a measurement: each 100B routed-expert weights take about 14 GB less at 3.0 bits than at
  rot-lut4's 4.14 bits (`1e11 × 1.14 / 8` bytes), or about 55 GB for 385B expert weights. The trellis format's own
  per-row and per-column scales add a little to its side.
- Opt-in hybrid overlay bindings exist for DeepSeek V4.1, GLM-5.3 and MiniMax M3.1 (`STRIX_HYBRID_ROT_LUT_PACK`,
  [hybrid rot-lut overlay](../engine/hybrid-rot-lut-overlay.md)); default remains OFF pending full quality gates.

**Drafters (DFlash2, MTP):** use `rot-lut4-g32`. With exact target verification, the target checks every drafted
token, so the output tokens are the target's own whatever the drafter's precision. The drafter's precision can
change only the acceptance rate, and with it the speed. The acceptance rate of rot-lut drafters has not been
measured yet. The packed matrices take 4.14 instead of 16 bits per weight, 3.9 times less.

### What a plan must leave out

- Tensors that are not matrix products: token embeddings (`embed_tokens`, `token_embd`, which are row lookups), norms,
  biases, routers you want to keep exact, and the DFlash `candidate_selector.*` tensors.
- Matrices whose input width `K` is not a multiple of 256. The tool refuses these before it hashes or writes anything.

Unlisted tensors stay in the checkpoint unchanged.

## Step by step: build, inspect and time a pack

Commands use relative placeholders: `MODEL.gguf` (or a safetensors file, directory or index), `PLAN.txt` and
`OUT.rotlut-pack`.

### 0. Build the tools

```sh
cmake --build build --target strix-rot-lut-pack-build          # host, any OS
cmake --build build --target strix-hip-rot-lut-pack-bench      # HIP build, gfx1151
```

### One-command build (`--auto`)

```sh
strix-rot-lut-pack-build --weights MODEL.gguf --auto 4+6 [--family generic|hy4|inkling2-mini|ernie|qwen]     [--out PACK] [--print-plan PLAN.txt] [--dflash DRAFTER.safetensors [--dflash-bits 4|6] [--dflash-out PACK]]
```

`--auto` writes the plan from a tensor naming map (`strix/weight/rot_lut_auto_plan.hpp`) and builds the
pack in the same run. `4+6` codes routed expert banks 4-bit and dense projections and the vocabulary head
6-bit (`rot-lut4+6-g32-v1`); `6` or `4` code every matrix at that width. `325+6` and `275+6` code the routed
expert banks as [H64 pair entries](../engine/rot-lut325.md#pack-entries) at 3.25 or 2.75 bits per weight and keep
dense projections and the head 6-bit; a plan may mix both pair widths line by line. `--family` selects the family's
own naming map, so the pack names exactly what that family's binding admits; `generic` (the default)
classes the common GGUF and safetensors layer names. A rank-3 GGUF bank is planned as its `BANK#EXPERT`
entries. Any container the pack reader accepts works (safetensors, GGUF, a checkpoint directory or its
index, EXL3 trellis linears). A matrix the coder cannot take (an input width that is not a multiple of
256, a source encoding without a reader) is listed as skipped with its reason and stays on the
checkpoint's weights. Without `--out` the pack is written as `<checkpoint stem>.rotlut-pack` beside the
checkpoint, the first name [sibling discovery](../engine/family-multipliers.md#sibling-discovery)
looks for. `--print-plan` saves the generated plan in the `--plan` form for editing. `--dflash` also codes
the block drafter's checkpoint (`fc.weight` and every layer whose seven linears can all be coded,
4-bit unless `--dflash-bits 6`) into its own pack beside the drafter, for `--dflash-rot-lut`.

Progress goes to stderr (plan summary, checkpoint SHA-256, one line per coded matrix, then the
verification of the published file: whole-file and payload SHA-256 digests and the checkpoint binding);
stdout carries the JSON lines only. Auto plans still require qualification.

`--auto s2` (alias `s2+6`) selects 6 bits for dense, shared and head matrices. Routed down
uses 325 throughout. Routed gate/up uses 325 in the first two and last six layers and 275
in between. Layer count is the largest indexed checkpoint layer plus one. Overlapping
boundary ranges leave no middle layers.

```sh
strix-rot-lut-pack-build --weights MODEL.gguf --family deepseek41 --auto s2 --moments FIT.bin --heldout GATE.manifest --print-plan PLAN.txt
```

Without `--moments`, coding is plain. With one or more files, the first matching file supplies
each matrix's input by consumer name (including `BANK#EXPERT`). A same-file bank pool or
`L<N>.ffn_pool` / `L<N>.act_pool` enables cone shrinkage. Down uses its own diagonal.
Unmatched matrices remain plain and the tool reports their count. A completely unmatched
build fails. Replay the printed plan with the same moments files and held-out manifest.
Calibrated pair coding defaults to relative damping 0.005, activation ordering, block feedback,
scale refit and three descent sweeps. `--cuda` dispatches calibrated pairs to the device
and keeps 6-bit coding on the host.

### 1. Write the plan

Each line names one matrix:

```text
TENSOR BITS ROLE [INPUT|-] [iso-var=ALPHA] [cone=POOLED[:TAU]]
```

| Field | Meaning |
| --- | --- |
| `TENSOR` | Checkpoint tensor name. For a rank-3 GGUF expert bank, `BANK#EXPERT` selects one expert (decimal, no leading zeros; an exact tensor name takes precedence). |
| `BITS` | `4` or `6`. |
| `ROLE` | A label of `[a-z0-9_.@-]`, at most 64 characters (`dense`, `head`, `expert-gate`, ...). It is stored with the entry. |
| `INPUT` | The input name in a `--moments` file for calibrated coding. `-` or nothing gives plain coding. |
| `iso-var=ALPHA` | Row-scale variance correction, `ALPHA` in `[0, 1]`. Use it for the vocabulary head. |
| `cone=POOLED[:TAU]` | Shrinks a routed expert's moments towards the pooled moments `POOLED` of its bank. Needs `INPUT`. |

`#` starts a comment, either at the start of a line or after whitespace. A duplicate tensor or an empty plan is
refused.

```text
# PLAN.txt: rot-lut4+6, plain coding
output.weight              4 head    -  iso-var=0.5
blk.0.attn_qkv.weight      6 dense
blk.0.attn_output.weight   6 dense
blk.0.ffn_gate_shexp.weight 6 shared
blk.0.ffn_gate_exps.weight#0 4 expert-gate
blk.0.ffn_gate_exps.weight#1 4 expert-gate
```

A shell loop writes the expert lines of a bank:

```sh
for e in $(seq 0 255); do echo "blk.0.ffn_up_exps.weight#$e 4 expert-up"; done >> PLAN.txt
```

`iso-var` without moments uses `H = I`. The `0.5` above is only an example value. Take the value that your gate
selects.

### 2a. Build a plain pack

```sh
strix-rot-lut-pack-build --weights MODEL.gguf --plan PLAN.txt --out OUT.rotlut-pack \
    --threads 32 --report OUT.tsv
```

The tool first resolves and checks every planned matrix (name, shape, `K % 256`), then hashes the checkpoint, then
codes. It refuses to overwrite an existing `--out` or `--report`. It prints one JSON line per matrix, then one line for
the pack. The per-matrix lines include `identity`, `bits_per_weight`, `payload_bytes`, the fitted `table` and
`relative_weight_error` (`Σ|q−w|² / Σ|w|²` in the rotated basis). The pack line is the same as the
[inspect](#3-inspect-and-verify) line.

`--threads N` (default: the hardware threads) is the work of one matrix. `--jobs N` (default: `--threads`) codes up
to N plain matrices (no `INPUT`) of at most 16 Mi weights at once, one thread each: a checkpoint of many small
matrices, such as the `BANK#EXPERT` entries of routed banks, keeps every thread busy instead of starting a thread team
per matrix. A larger matrix waits for those and runs alone on `--threads`. Entries, JSON lines and report rows keep the
plan order, and the pack bytes are the same for every `--threads` and `--jobs` value. `--jobs 1` codes one matrix at a
time.

### 2b. Build a calibrated pack

1. Capture the inputs of the planned matrices and write full-layout moment files
   (`strix-calib-moments/v4`, through `strix-calib-moments-from-rows --layout full`; see
   [calibrated low-bit packs](../engine/lowbit-calibration.md)).
2. Write a held-out manifest that lists every gate window you will judge the pack on. Each line is
   `NAME TOKEN_COUNT IDS_PATH`.

```sh
strix-rot-lut-pack-build --weights MODEL.gguf --plan PLAN.txt --out OUT.rotlut-pack \
    --moments fit.moments --heldout GATE_MANIFEST.txt \
    --damp 0.005 --sweeps 3 --threads 32 --report OUT.tsv
```

- `--moments` requires at least one `--heldout`. Statistics whose windows, or any run of 32 token ids, overlap a
  held-out window are refused. The pack can then be judged fairly on that gate set.
- Each plan line with `INPUT` needs that input in one of the `--moments` files, with a width equal to the matrix's
  `K` and the full layout.
- Several `--moments` files are read one at a time, in the order given.
- Calibrated lines also print `relative_output_error`, `factor_identity_error`, `damp` and `factor_reused`. The cone
  and `iso-var` parameters are printed when used.
- Options: `--damp D` sets the damping relative to the mean diagonal (default 0.005). `--sweeps N` sets the descent
  sweeps. `--no-feedback` turns off error-fed coding. `--no-refit` turns off the refits. `--no-factor-cache` turns
  off factor sharing and leaves the bytes unchanged.

### 3. Inspect and verify

```sh
strix-rot-lut-pack-build --inspect OUT.rotlut-pack --weights MODEL.gguf
```

With `--weights`, the tool checks that the pack is bound to this checkpoint. It also checks the container, every
payload digest, the content identity and every entry's binding, and prints:

```json
{"pack":"OUT.rotlut-pack","identity":"rot-lut4+6-g32-v1","tag":"rot-lut4+6-g32-v1@<16 hex>",
 "content_identity":"<64 hex>","checkpoint":"<64 hex>","checkpoint_verified":true,"first_gate":"turbo",
 "lut4_entries":...,"lut6_entries":...,"weights":...,"payload_bytes":...,"bits_per_weight":...}
```

Without `--weights` it still checks the pack, but prints `"checkpoint_verified":false`.

### 4. Qualify and time on the device

Run the device fixture first. It writes a random four-matrix pack covering both widths and `K = 256 / 512 / 2048`,
then qualifies it:

```sh
strix-hip-rot-lut-pack-bench --synthetic ./rot-lut-synthetic     # directory must not exist
```

Then run the real pack:

```sh
strix-hip-rot-lut-pack-bench --pack OUT.rotlut-pack --weights MODEL.gguf \
    --tensor output.weight --tensor blk.0.attn_qkv.weight --iterations 30
```

For each matrix, the bench checks the first `--check-rows` outputs (default 512) and the last 16:

- The device A8 and FP16 input packs equal the host packs bit for bit.
- `rows_valu` at M = 1 .. 4 equals the host reference bit for bit.
- `tile_iu8` at M = 96 equals the reference, and equals itself at M = 1, 2, 3, 4, 5, 16, 17, 33, 48, 64 and 65.
- `tile_f16` at M = 96 is within the FP16 bound.

It then times the whole matrix: `rows_valu` at M = 1, 3 and 4, `tile_iu8` at M = 4 to 128, and `tile_f16` at M = 16 to
128. Each case is one discarded launch followed by `--iterations` synchronised launches, and the bench reports the
best and the median. Exit `0` means every check passed, `1` means a check failed and `77` means there is no HIP
device. The bench runs no model, so record the device, power state, kernel and `amdgpu.iommu_perfopt` with any time
you quote.

### 5. Gate before use

A pack is a numerical proposal until the model gate passes. After a route binds it, run
[gate v2](../methodology.md#tiers-and-gate-v2) at the tier given by `first_gate` against the exact path of the same
engine, on the windows of the held-out manifest.

## Measured results

All results below are from one AMD Radeon 8060S (`gfx1151`, 120 W Performance). These are **pack builds and no-model
kernel benchmarks only**:

- No model ran on these packs, and no tok/s or quality figure for a model is claimed.
- The running kernel and the `amdgpu.iommu_perfopt` setting were not recorded with these times. Record them when
  these runs are repeated.
- End-to-end model tok/s and gate v2 quality against BF16 are pending clean runs after the engine wiring merges.

### Packs built

| Pack | Matrices | Weights | Identity | Bits per weight | Pack file | Relative weight error |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Qwen4-35B-A3B, full model | 30,971 | 34.13B | `rot-lut4+6-g32-v1` | 4.2377 | 17.0 GiB | about 0.67 % (4-bit head and experts), about 0.047 % (6-bit dense and shared) |
| Qwen4-35B-A3B DFlash2 drafter | 46 | — | `rot-lut4-g32-v1` | 4.1372 | 132 MiB | — |
| Inkling 2 Mini DFlash2 drafter | 46 | — | `rot-lut4-g32-v1` | 4.1357 | 194 MiB | — |
| Inkling 2 Mini, dense and head | 420 | — | `rot-lut6-g32-v1` (`first_gate: fast`) | 6.1408 | 721 MiB | 0.047 % |
| Inkling 2 Mini MTP drafter | 30 | — | — | — | 158 MiB | — |
| Nemotron MTP drafter | 23 | — | — | — | 5.8 MiB | — |

Notes on this table:

- Relative weight error is `Σ|q−w|² / Σ|w|²` per matrix, from the tool's JSON lines.
- Pack file sizes include the container index and the 4096-byte alignment of each entry. The Qwen4 payload alone is
  `34.13e9 × 4.2377 / 8` ≈ 18.1 GB (16.8 GiB).
- The BF16 drafter files are about 535 MB (Qwen4 DFlash2) and 945 MB (Inkling 2 Mini DFlash2). Those files also hold
  tensors the packs leave out (embeddings, selector tables). For the packed matrices themselves the ratio is
  `16 / 4.14` ≈ 3.9.

### Kernel timings

The matrices were taken from the full Qwen4-35B-A3B pack. Each entry is one launch over the whole matrix, measured
over 30 timed launches. Bandwidth is the matrix payload bytes divided by the time.

`rows_valu` and `tile_iu8` passed bitwise parity with the host reference on every check, and `tile_f16` passed its
FP16 bound.

`output.weight`: 248,320 × 2,048, `rot-lut4-g32`, 263.2 MB.

| M (input rows) | Schedule | Identity | Time (ms) | GB/s |
| ---: | --- | --- | ---: | ---: |
| 1 | `rows_valu` | Integer | 1.272 | 206.9 |
| 4 | `tile_iu8` | Integer | 1.448 | 181.8 |
| 16 | `tile_iu8` | Integer | 1.491 | 176.5 |
| 32 | `tile_iu8` | Integer | 2.369 | 111.1 |
| 64 | `tile_iu8` | Integer | 4.454 | 59.1 |
| 64 | `tile_f16` | FP16 | 2.794 | 94.2 |

At M = 4, `tile_iu8` is 1.50× faster than `rows_valu` at M = 4 on this matrix. That is why the integer path switches
to the tensor schedule from 4 rows.

`blk.0.attn_qkv.weight`: 8,192 × 2,048, `rot-lut6-g32`, 12.9 MB.

| M (input rows) | Schedule | Identity | Time (ms) | GB/s |
| ---: | --- | --- | ---: | ---: |
| 1 | `rows_valu` | Integer | 0.0492 | 261.7 |
| 16 | `tile_iu8` | Integer | 0.0769 | 167.4 |
| 64 | `tile_iu8` | Integer | 0.1925 | 66.9 |
| 64 | `tile_f16` | FP16 | 0.1298 | 99.2 |

From 1 to 16 rows the time of the large head matrix grows by only 17 %: the weights are read once for all rows. At
64 rows `tile_f16` is faster than `tile_iu8`. Because it is a different identity, a route can choose it only where its
own gate allows (prefill, wide drafter batches).

## Open work

- Bind the loader in an engine route and record which tier it runs under.
- Gate v2 for each pack at its `first_gate` tier against the exact path, on held-out windows.
- Measure the acceptance rate of drafters with rot-lut drafter packs.
- End-to-end tok/s on a quiet node, with kernel and `amdgpu.iommu_perfopt` recorded.
- Time `strix-rot-lut-pack-build` on a real checkpoint with `frozen_guard` on and off.
- Add the bench to the kernel scratch census (`tools/kernel_scratch_targets.txt`) so scratch and spills of these
  kernels are checked in CI.

## Source map

| Piece | File |
| --- | --- |
| Format contract, storage, host reference | [`include/strix/weight/formats/rot_lut_g32.hpp`](../../include/strix/weight/formats/rot_lut_g32.hpp) |
| Tile plan of the tensor schedule | [`include/strix/weight/formats/rot_lut_tile_plan.hpp`](../../include/strix/weight/formats/rot_lut_tile_plan.hpp) |
| Rotation basis `iu4r-h256-v1` | [`src/core/iu4r.hpp`](../../src/core/iu4r.hpp) |
| Calibrated coder | [`include/strix/weight/host_rot_lut_calib.hpp`](../../include/strix/weight/host_rot_lut_calib.hpp) |
| Pack entries, identity, loader | [`include/strix/weight/rot_lut_pack.hpp`](../../include/strix/weight/rot_lut_pack.hpp) |
| Checkpoint matrix sources, `BANK#EXPERT` | [`include/strix/weight/pack_source.hpp`](../../include/strix/weight/pack_source.hpp) |
| HIP kernels | [`src/core/lowprec_hip/rot_lut4_g32_kernels.hpp`](../../src/core/lowprec_hip/rot_lut4_g32_kernels.hpp) |
| HIP launcher | [`include/strix/hip_rot_lut_launcher.hpp`](../../include/strix/hip_rot_lut_launcher.hpp) |
| Pack tool | [`tools/rot_lut_pack_build.cpp`](../../tools/rot_lut_pack_build.cpp) |
| Device bench | [`tools/bench/hip_rot_lut_pack_bench.hip`](../../tools/bench/hip_rot_lut_pack_bench.hip) |
| Calibration statistics and provenance | [calibrated low-bit packs](../engine/lowbit-calibration.md) |
