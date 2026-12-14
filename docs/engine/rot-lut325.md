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
the fixed-table coder. The coder reads no statistics, so such lines
code side by side under `--jobs` and the pack bytes do not depend on
the job count. A pack with a 3.25-bit entry has first gate TURBO.
The [hybrid overlay](hybrid-rot-lut-overlay.md#routed-replacement)
binds such entries as routed expert banks.

## Testing

Run `ctest --test-dir build -R rot-lut325 --output-on-failure` for
the configured tests. The CPU fixture checks basis vectors, wire
format, malformed inputs, reconstruction and linear outputs. The
Q4_K comparison uses the shared Python encoder and requires NumPy.
For a device test expose one target GPU to the process. A skipped
test supplies no parity evidence. Each backend compares raw FP32
bits against the CPU projection and checks output and scratch guards.
These are synthetic checks. Native parity, held-out model gates,
routing fidelity and complete workload receipts are required before
promotion.
