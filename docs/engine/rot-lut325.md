# RotLUT-3.25

The draft storage identity is `strix.rot_lut325_h64@1` and the arithmetic
identity is `rot-lut325-h64-pair-v1`. The shared registry admits reference
decoding of projection matrices and expert banks. No model preset selects
this image. Host reconstruction tests do not establish model fidelity.

## Geometry and bytes

The [codec](../../include/strix/core/rot_lut325.hpp) accepts a dense matrix
`[N,K]` or a contiguous bank `[E,N,K]` with positive 32-bit dimensions.
A row consists of `G = K/64` complete groups. Define `L = gcd(G,32)` and
`P = 32/L`. Each expert must have a multiple of P output rows. Reject
incomplete tiles and size overflow before allocating.

Each tile contains P rows by L groups, or 2,048 weights. Order tiles by
expert, then row panel, then group panel. Within a tile, lane
`(row % P) * L + group % L` owns one group. Every tile is 832 bytes,
aligned to 64 bytes, and multibyte fields are little endian.

| Byte range | Contents per lane | Address of lane l |
| --- | --- | --- |
| 0–511 | Code words 0 through 3 | `16*l` |
| 512–767 | Code words 4 and 5 | `512 + 8*l` |
| 768–831 | Scale and header, one 16-bit field | `768 + 2*l` |

For each field f the scale is the positive binary16 value with bits
`(f >> 1) & 0x7ff8`. This retains five exponent bits and seven fraction
bits. Zero is legal. The all-ones exponent is invalid. The low nibbles
of the 32 fields encode four 32-bit words, least significant nibble first,
in order `0x01353252` (R25, revision 1), N, K, E. The four words must
agree across all tiles. No other header or side table is required.
The complete image therefore costs `832 * 8 / 2048 = 3.25` bits per
weight, including all scales, alignment and shape information. An outer
file container and activation workspace are separate costs.

## Rotation and pair quantizer

Write `H[j,k] = (-1)^popcount(j & k) / 8` for the normalized Hadamard
matrix of order 64. D is diagonal with entry
`(-1)^(b0*b1 + b2*b3 + b4*b5)` for the six bits of the local column.
Both the weight group and input group use `H D`. Dequantization into
the original basis uses `D H`. The FP32 butterfly uses ascending strides
1, 2, 4, 8, 16, 32, then multiplies by 1/8.

Each 32-value half uses three code words a, b and c. Byte j of each
word carries six bits for one pair in strip 0, 1 or 2. Concatenating
their two high bits in that order, a least significant, gives strip 3.
In strip p the six-bit value v selects coefficients at positions
`8*p+j` and `8*p+j+4` in the half. The respective levels are
`kX[v & 15]` and `kY[v >> 2]` in the codec. Both multiply by
`scale / 64`. The two shared bits choose one of four rectangular
subgrids. Each subgrid has two magnitudes and both signs per coordinate.

The [host packer](../../src/core/rot_lut325.cpp) tries RMS and peak
initial scales. For each scale it tests the nearest point of each
subgrid, refits a least-squares scale and rounds it onto the stored
grid. Ties use the earlier choice. The tables are fixed by the revision.
Packing is deterministic under the shared strict host FP settings.

## Reference and qualification

For each output, lane i visits groups `i, i+L, ...` in order. It starts
at positive zero and applies FP32 FMA to decoded rotated weights and
rotated inputs in ascending local column order. The lanes reduce at
XOR distances 1, 2, 4, 8, 16 below L. This is the numerical contract
for a single row and for verification batches. A dot product after
inverse rotation provides an independent mathematical check with a
different floating-point order.

## Device projections

The [launch plan](../../include/strix/core/rot_lut325_launch.hpp)
gives the exact lengths in floats for input, output and scratch. Use the
bytes from a validated view unchanged, at a 64-byte-aligned device address.
Pass nonoverlapping output and 16-byte-aligned scratch. All memory,
including any route vectors, must stay live until the supplied stream
finishes. Both launchers are asynchronous.

* [HIP](../../include/strix/hip_rot_lut325_launcher.hpp) uses a Wave32
  register table with two byte permutes per four decoded levels and DPP
  exchange. [CUDA](../../include/strix/cuda/core/rot_lut325.hpp) keeps
  one table per half warp and uses register shuffles. Neither lookup
  indexes shared memory.
* The first pass rotates each input group once. Each projection wave
  then reads one tile per K step using contiguous 16-, 8- and 2-byte
  planes per lane. Dense widths 1 through 16 use the smallest covering
  kernel from 1, 2, 4, 8 and 16. Inactive rows reuse a valid input
  address and do not write output. Larger windows require caller tiling.
* For a bank, supply device expert IDs in `[R,top_k]` order. Each visit
  uses an input from `[R,K]` or, for `slot_inputs`, `[R,top_k,K]`.
  The raw output is `[R,top_k,N]`. Supplying FP32 coefficients of
  shape `[R,top_k]` requests an ordered slot FMA reduction to `[R,N]`.
  Repetitions are legal. The host rejects invalid IDs. A device ID
  outside the bank writes NaN to its projection without reading weights.

For a Wave32 device assembly audit, use the HIP compiler from the
configured SDK and the same include paths and arithmetic flags as the
library. For example, from the project root run

```sh
clang++ -std=c++20 -x hip --offload-arch=gfx1151 -mno-wavefrontsize64 \
  -O3 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee \
  -Iinclude -Isrc -S --offload-device-only src/hip_rot_lut325_launcher.hip -o rot325.s
python3 tools/bench/rot_lut325_isa.py rot325.s
```

The audit counts issued instructions in one steady K step, including
waits, delays and the loop back edge. A dual instruction counts once.
The denominator is the tile's 832 weight bytes. These counts exclude
activation preparation, final reductions and any routing epilogue.
Instruction counts alone cannot determine sustained bandwidth.

The optional `strix-hip-rot-lut325-bench` and
`strix-cuda-rot-lut325-bench` targets accept `N K R TOP_K SAMPLES`.
Use zero for dense TOP_K. The routed workload visits R × TOP_K distinct
experts with an ordered combine. The probe generates synthetic pair
codes, checks one complete output panel per input against the FP32
reference, warms the device and reports the median event time of the
whole projection. The numerator for effective GB/s is the unique image
size. Choose an image larger than the last-level cache and report
the power state, clock policy and hardware counters separately for
any DRAM utilization claim.

## Dual-resident weights

The shared [weight binding](../../include/strix/weight/dual_resident.hpp)
is off by default. It takes two previously admitted plans for the same
logical tensor, role, expert axis and checkpoint digest. A loader must
establish that digest from the original checkpoint, even when the two
source packs have distinct content hashes. Each image keeps its own
source, sidecars, storage, arithmetic, architecture and kernel ABI in the
shared image cache. An available decoder does not authorize a model to
change its declared arithmetic.

1. Supply the available bytes from the device and an explicit image-cache
   budget in `Hardware`. Set `reserve_bytes` for pending allocations such as
   KV and execution arenas. Use the same device cache across tensors and
   update the available memory estimate as allocations are committed.
2. Set `enabled`, a positive `prefill_min_rows` and an explicit
   `fidelity_tag`. The two images and both workspace charges must fit the
   smaller of the cache budget and free memory after the reserve. Native
   images also charge each scale or other sidecar. A conversion callback
   must include all resident planes in its declared image size. The
   binding checks capacity and does not allocate caller execution scratch.
3. Check `bind` before using the pair. Failure publishes no route. Unpinned
   entries from a partial build remain eligible for ordinary cache eviction.
   OFF releases both leases and leaves selection to the incumbent binding.
4. Call `select` with the original execution context, phase and row count.
   Only prefill at or above the threshold selects the wide representation.
   Smaller prefill, decode, verify and draft use the compact representation.
   An unrelated phase, a zero row count or a different device, stream or
   runtime returns no selection. The caller must enforce kernel shape
   admission and retain the binding through the last enqueue.

Record the selected image key, phase and rows alongside the binding
receipt. The receipt carries capacity, threshold, checkpoint, per-plan
qualification and the caller's paired fidelity tag and digest. A zero
paired digest denotes an untested combination. A nonzero digest identifies
external evidence for the loader to verify. Binding does not certify
quality or promote any model default. Prefix and state identities must
distinguish the actual prefill arithmetic.

## Integer evaluation

`rot-lut325-h64-pair-a8g64-v1` evaluates the same image with an 8-bit
input. It is its own arithmetic identity, not the FP32 walk.

- **Input stage** (`stage_a8`). A row is rotated once per 64-column
  group (the signed H64 of the image) and coded as 64 signed bytes
  with one FP32 step: `peak = max |x|`, `step = peak / 127`,
  `code = rint(clamp(x * (127 / peak), -127, 127))`. A nonfinite value
  makes the step of its group NaN. One stage serves every expert and
  every matrix that reads the row.
- **Walk** (`walk_a8`). A tile is decoded once into signed level
  bytes (the two 16-entry tables through a byte permute, no memory
  table) and applied to each pair with 4-byte integer dots. A group
  contributes `fma(float(sum level * code), weight scale * step, lane
  sum)`: the integer sum is exact, so the only rounding is the input
  code and the FP32 lane sums. Lanes and their XOR tree are those of
  the FP32 walk. A value depends on its own input row and expert only.
- **Pairs.** A walk takes direct pairs (one per routed slot, a decode
  step or a verify window) or the expert-major lists of
  `moe_core/compact_route_plan.hpp` (grouped prompt rows, `chunk` 4).
  `project_a8` writes raw projections of one bank. A gated walk
  evaluates the gate and the up bank of a pair in the same wave and
  applies the family's activation. `combine_pairs` folds a row's pairs
  in slot order by FMA.
- **Windows.** `window` copies rows and groups of one expert into a
  bank of another shape without changing a code or a scale. A
  tensor-parallel rank keeps its output rows of gate and up and its
  input groups of down this way.

gfx1151 resources of the kernels (compiler report, wave32). None uses
LDS or scratch and none spills.

| Kernel | VGPRs | Occupancy | Per group of 64 weights |
|---|---:|---:|---|
| `stage_a8` | 14 | 16 | one wave per group |
| `walk_a8` plain, chunk 1 | 57 | 16 | 32 byte permutes, 16 integer dots, 1 FMA |
| `walk_a8` plain, chunk 4 | 97 | 12 | 32 byte permutes, 64 integer dots, 4 FMA |
| `walk_a8` gated, chunk 1 | 92 | 16 | 64 byte permutes, 32 integer dots, 2 FMA |
| `walk_a8` gated, chunk 4 | 103 | 12 | 64 byte permutes, 128 integer dots, 8 FMA |
| `combine_pairs` | 7 | 16 | one FMA per pair and output |

The FP32 walk spends 32 byte permutes and about 127 FMA on the same
group for one input row. `strix-hip-rot-lut325-moe-tests` compares
every device result bit for bit with the host statement
(`stage_a8`, `gemv_a8`), and with `--bench` times one routed block at
a serving shape with synthetic codes. A number from that bench is a
kernel receipt, not a model speed.

## Pack entries

A checked rot-lut pack (`strix/weight/rot_lut_pack.hpp`) holds one
entry per matrix: storage `strix.rot_lut325_h64`, coder label
`rot-lut325-h64-pair-v1`, no tensor header, the tiles as payload.
`strix-rot-lut-pack-build` codes a plan line `TENSOR 325 ROLE` with
the fixed-table coder. That coder reads no statistics, so such lines
code side by side under `--jobs` and the pack bytes do not depend on
the job count. A line `TENSOR 325 ROLE INPUT [cone=POOLED[:TAU]]`
with `--moments` uses the calibrated coder
(`strix/weight/host_rot_lut_pair_calib.hpp`). It applies block
feedback through the input's inverse factor, an exact descent of each
group with a scale refit, and `--sweeps` descent sweeps. Its output
error is never above the fixed-table coder's.

`--cuda` / `--cuda-device N` (a `STRIX_ENABLE_CUDA` build) runs both
coders, for both pair widths (325 and 275), on a CUDA device
(`strix/weight/rot_lut_pack_cuda.hpp`, bodies in
`src/cuda/core/rot_lut_pair_coder.cuh`). `--hip` / `--hip-device N` (a
`STRIX_ENABLE_HIP_RUNTIME` build, any HIP target including gfx1151)
runs the plain coder of both widths on a HIP device; calibrated lines
stay on the CPU. Give at most one device flag. The payload bytes and
every reported error equal the CPU coder's bit for bit, and a failure
is the CPU coder's exception for the same first failing group in
`[row, group]` order. Both plain coders stream the source in bounded
slabs (256 MiB by default) and return the image's error sums from the
device, so the host does not decode the image again. The HIP coder
runs the host search itself (`strix/core/rot_lut_pair_fit.hpp`), one
lane per pair with the host's FP64 summation order. The CUDA
calibrated coder keeps the host's sum orders: each `k x k` product is
a tiled GEMM whose outputs accumulate in ascending order without fused
multiply-add. It keeps the factor of an input resident for the
matrices that share it. A build without the backend refuses the flag
by name. `strix-cuda-rot-lut-pack-coder-tests` and
`strix-hip-rot-lut-pack-coder-tests` check payload and error bits
against the CPU coders; `--bench` (and `--bench-calib` on CUDA) time
them.
A pack with a 3.25-bit entry has first gate TURBO.
The [hybrid overlay](hybrid-rot-lut-overlay.md#routed-replacement)
binds such entries as routed expert banks.

## Calibrated coding

A plan line with an input, `TENSOR 325 ROLE INPUT [cone=POOLED[:TAU]]`,
selects the calibrated pair coder
([host_rot_lut_pair_calib.hpp](../../include/strix/weight/host_rot_lut_pair_calib.hpp)).
It writes the same bytes layout for the same decoder and kernels; only
the choice of codes and scales changes. The input's second moments `H`
(`--moments`, full layout) are rotated into the H64 basis of the format,
`H' = R H R^T`, damped and factored once per input. Each row is then coded
group by group against `|(w - q) X|^2`:

1. block feedback: the error of a coded group is propagated to the groups
   not yet coded through the inverse factor (LDLQ over 64-column blocks);
2. group descent: every pair of the group is re-chosen over all of its
   pair codes under the group's own block of `H'`, alternating with the
   least-squares scale on the stored binary16 grid;
3. a guard that starts from the lower of the feedback result and the
   plain result, a scale refit, and `--sweeps` coordinate-descent passes
   over the whole row.

The entry never has a higher output error under its moments than the
plain entry of the same matrix; the tool prints both
(`relative_output_error`, `plain_relative_output_error`). `cone=` shrinks
a routed expert's moments towards the pooled moments of its bank, as for
the G32 widths. `iso-var` does not apply (a pair entry has no row scales).
With feedback, refit and sweeps off the bytes are the plain entry's. The
result does not depend on the thread count. The coder runs on the host;
the CUDA coder below codes plain entries only.

`strix-rot-lut-pair-calib-host-tests` codes a synthetic matrix against
correlated, anisotropic inputs and compares the output error of the
decoded weights with its own sums, on the calibration moments and on
held-out rows of the same distribution. That is a statement about the
coder, not about a model.

## RotLUT-2.75

`rot-lut275-h64-pair-v1` (storage `strix.rot_lut275_h64@1`,
[codec](../../include/strix/core/rot_lut275.hpp)) is the 2.75-bit member
of the same family. Rotation, group size, tile geometry, group scale,
lane field and tags are those above; the tag magic differs, so neither
view opens the other's image. A pair takes five bits instead of six. One
tile holds 2048 weights in 704 bytes:

| Bytes | Per lane | Content |
|---|---|---|
| `[0, 512)` | 16 | the 32 pair nibbles; pair `4 * strip + j` in byte `4 * (strip / 2) + j`, low nibble for an even strip |
| `[512, 640)` | 4 | one bit per pair; pair `4 * strip + j` in bit `strip` of byte `j` |
| `[640, 704)` | 2 | the field: binary16 group scale and tag bits |

A pair is one of 32 points, eight per quadrant mirrored by the two signs.
The nibble `n` selects the first coordinate `kX[n]` (bit 3: negative).
With the pair's mask bit `b`, the second is `kY[n ^ (b << 3)]`: the mask
bit says that the two signs differ. Unlike the 3.25-bit product grid, the
eight magnitude points are free; they were fitted offline (Lloyd
iterations with a least-squares group scale) to H64-rotated groups of FP4
expert weights and of Gaussian rows, and include one diagonal point so a
constant group and an isolated spike are represented exactly. On the
synthetic Gaussian rows of `strix-rot-lut275-tests` the plain coder's
relative weight error is 5.39e-2 against 2.73e-2 for the 3.25-bit format
on the same rows. This is a host reconstruction figure.

The coder, the decoder, the FP32 reference, the integer evaluation
(`rot-lut275-h64-pair-a8g64-v1`), windows and the routed CPU reference
are the shared bodies of the family
([rot_lut_pair_body.hpp](../../src/core/rot_lut_pair_body.hpp)) with this
format's trait. The calibrated coder above takes it unchanged (plan
width word `275`).

The device kernels are the Wave32/warp32 walks of this page,
instantiated with the format's lane load and decode
([rot_lut275_device.hpp](../../src/core/rot_lut275_device.hpp)): a lane
loads 16 + 4 + 2 bytes per K step; a strip's nibbles are one mask of a
plane word, and the second-coordinate selectors are the nibbles XOR the
shifted mask word. Both tables stay in registers. Launch arguments,
plans, routes, the input stage and the ordered combine are shared
(`hip_rot_lut275::launch`, `project_a8`, `swiglu_a8`, and the same names
under `cuda::core::rot_lut275`). The gfx1151 kernels use no scratch.
The device tests compare raw FP32 bits with the CPU statements on the
same cases as the 3.25-bit format. No model preset selects this image and
no timing or model-fidelity claim is made for it.

In a pack, a `TENSOR 275 ROLE [INPUT]` line codes a `rot-lut275` entry;
one pack may hold both pair widths. `--auto 275+6` codes routed expert
banks at 2.75 bits and dense projections and the head 6-bit. `--cuda`
codes plain entries of either pair width on the device, byte for byte the
host coder's payload. A pack with a 2.75-bit entry has first gate TURBO.

## RotLUT-2.25

`rot-lut225-h64-pair-v1` (storage `strix.rot_lut225_h64@1`,
[codec](../../include/strix/core/rot_lut225.hpp)) is the 2.25-bit member
of the same H64 pair family (`kMagic = 0x01323252`, `R22` revision 1). A
pair takes one 4-bit nibble (`(sign_x << 3) | (sign_y << 2) | (mag & 3)`)
with no mask plane. One tile holds 2048 weights in 576 bytes (`9 x 64 B`):

| Bytes | Per lane | Content |
|---|---|---|
| `[0, 512)` | 16 | the 32 pair nibbles (`uint4`); pair `4 * strip + j` in byte `4 * (strip / 2) + j`, low nibble for an even strip |
| `[512, 576)` | 2 | the field: binary16 group scale and tag bits |

A pair is one of 16 points: four first-quadrant magnitude pairs fitted
offline (Lloyd with least-squares group scale and a diagonal point) to
H64-rotated MXFP4 and Gaussian groups, mirrored independently by both
signs. Each coordinate reads an 8-entry signed register table through a
single `prmt.b32` (CUDA `sm_120`) or `v_perm_b32` (HIP `gfx1151`)
instruction with no mask plane or XOR, feeding `__dp4a`,
`v_dot4_i32_iu8`, or `v_wmma_i32_16x16x16_iu8` with zero scratch on
`gfx1151`. In a pack, plan width word `225` and `--auto 225+6` select
`rot-lut225` (including mixed `225+275+325` packs), with CPU, `--cuda`,
`--cuda-fast`, and `--hip` coder support. First gate is TURBO.

## Testing

Run `ctest --test-dir build -R "rot-lut(325|275|-pair)" --output-on-failure` for
the configured tests. The CPU fixture checks basis vectors, wire
format, malformed inputs, reconstruction and linear outputs. The
Q4_K comparison uses the shared Python encoder and requires NumPy.
For a device test expose one target GPU to the process. A skipped
test supplies no parity evidence. Each backend compares raw FP32
bits against the CPU projection and checks output and scratch guards.
These are synthetic checks. Native parity, held-out model gates,
routing fidelity and complete workload receipts are required before
promotion.
