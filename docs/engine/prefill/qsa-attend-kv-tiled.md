# Block-tiled KV source of the prefill attend

Status: implemented and covered on the host. The launcher compiles for gfx1151 with a
compile-only toolchain, and the image kernels of both wave forms show the row attend's register
count, LDS size and occupancy with no scratch. The image attend has not been executed on a device
on a 16 / 2 model: the binding to the eight-head form is newer than every device run. Both
switches are opt-in and unset by default, so a run without them executes the incumbent attend,
byte for byte. No device receipt, gate or timing exists.

## What changes

The batched four-row QSA prefill attend (`attend_body`, `src/hip_qsa_fast_prefill.inc`) reads the
K and V of the selected blocks of a tile in chunks of four blocks. Its loader waves read
token-major BF16 rows `[K heads | V heads]`: the four tokens of a block are four rows apart, K and
V of a token are `kv_heads x 256 x 2` bytes apart, and each V task is transposed into the staged
`[feature][slot]` tile.

The KV source is a trait of that body (`src/attn_core/selected_flash_kv_tiled.hpp`):

| source | reads | staged tiles |
|---|---|---|
| `rows_bf16` (incumbent) | token-major BF16 rows | reference |
| `tiled_bf16` | block-tiled image, BF16 K and V | the reference bits |
| `tiled_f16v` | block-tiled image, BF16 K, FP16 V | K: the reference bits; V: differs outside the binary16 normals |

The image is the page layout of the paged KV pool
(`include/strix/session/paged_kv_pool.hpp`, `src/attn_core/paged_kv_block_tiled.hpp`) with one
layer and consecutive pages. The four tokens of a block are adjacent per 16-feature K tile and
per V feature, so:

- a V task (one block, eight features) is one 64-byte run of eight `VLoadHoist` groups already in
  staged order: the loader converts and stores without the transposition, and with FP16 V without
  the conversion;
- the loads of one selected block of one KV head span 2 KiB per plane instead of 7.5 KiB of rows
  (two KV heads).

The compute waves, the online softmax, the combine and the output roundings are unchanged.

`tiled_f16v` stores V as binary16 with round to nearest even, the store statement of the paged
`fast_f16v` form. The incumbent loader truncates (`v_cvt_pkrtz`). The two agree on zero and on
every binary16 normal; they differ below 2^-14 and above 65504, where the incumbent saturates at
65504 and the store rounds to infinity. That makes it a separate identity.

## Lifetime of the image

The image is built per attend batch from the contiguous BF16 KV: tokens `[0, max visible)` of the
layer, one thread per (block, KV head, eight features). It is stream-ordered, allocated before the
build and freed after the attend. It never lives into decode, and the BF16 cache is unchanged.
It is taken only while 2 GiB of device memory stay free beside it. At 262,144 tokens and two KV
heads the image is 516 MiB.

Without a capped union, the build reads and writes the whole prefix once per batch and layer.
A capped union (`STRIX_QPF2K_QSA_UNION_CAP`) flushes the batch once per score-ring slice, which is 64
flushes per 16384-row window at 256 ring rows. The image then stays across the slice flushes of
one layer call and each flush re-tiles only from the last partial block of the previous prefix
(`retile_first_block`). Pages are token-major with a fixed page size, so every block the attend
can address is byte for byte the image built from scratch (host test: `incremental_image` in
`tests/selected_flash_kv_tiled_tests.cpp`, with a control that skips the partial block and
mismatches). A new image reserves room for twice its prefix when that still leaves the 2 GiB free,
so the following slices extend it in place. Any flush that does not keep the image releases it:
the end of the layer call, a change of batch geometry, another stream, other rows or another
form. So an image never outlives the call whose rows it holds, and no writer of the contiguous KV
needs an invalidation hook. Whether the attend saves more than the build costs at each length is
still the open measurement.

## Switches

| switch | values | default | class | identity |
|---|---|---|---|---|
| `STRIX_QSA_ATTEND_KV_TILED` | `0`, `1` | `0` | EXACT schedule | unchanged |
| `STRIX_PREFILL_QSA_KV_F16V` | `0`, `1` | `0` | FAST / TURBO candidate, outside READY | `qsa-kvf16v-v1` |

`STRIX_QSA_ATTEND_KV_TILED=1` is off under the baseline, `STRIX_QPF2K_DEFAULTS=0` and GSQ
checkpoints. When the image is not taken (memory), the batch runs the row attend: same bits.

`STRIX_PREFILL_QSA_KV_F16V=1` is the governed prefill option `qsa_kv_f16v`
(`--prefill-disable qsa_kv_f16v`, config `prefill_disable = ["qsa_kv_f16v"]`, master
`STRIX_PREFILL_EXACT_FP16=1`). It implies the image. EXACT refuses it; FAST and TURBO run it only
under pending admission. When the image is not taken the launch is refused by name: free memory
never chooses the arithmetic. MTP routes exclude it.

Both apply to the batched 64-row groups of the four-row attend with BF16 KV, in both of its wave
forms (`attend_plan` in `src/attn_core/selected_flash_kv_tiled.hpp` is the dispatch the launcher
runs):

| query heads per KV head | wave pairs per workgroup | grid of the image attend |
|---|---|---|
| 8 (16 / 2, Qwen4-35B-A3B) | 2 (eight heads) | (tile, KV head); group-major with `STRIX_QPF2K_QSA` bits 6 and 14 |
| a multiple of 12 (24 / 2) | 3 (twelve heads) | group-major with bit 6 (default), else (tile, KV head x head group) |

The grid is the one the row attend of that form uses, so only the KV loads differ. An earlier
revision bound the image to the twelve-head form only: on a 16 / 2 model the default prefill
attend is the eight-head form, the request was silently ignored there, and a bitwise comparison
of the two arms compared the row attend with itself.

The eight-row ordered tile (`qsa_attend_tr8`), the FP16 shadow attend, int8 KV and the
single-group launch (groups of fewer than 64 rows, an inactive attend batch) keep the row source.
The active launch prints `qpf2k qsa attend kv source ... active (... grid, N query heads per
workgroup)`. A batch that was asked for the image and runs a form that does not read it records
one `strix-decline/v1 lever=STRIX_QSA_ATTEND_KV_TILED` (or `STRIX_PREFILL_QSA_KV_F16V`) line with
`effective=rows_bf16` and the reason. A requested switch alone is not evidence of execution: look
for the `... active` line. The launch statistics line `qpf2k qsa attend
kv tiled launches` counts the batches that took the image and those that did not.

## Checks

`tests/selected_flash_kv_tiled_tests.cpp` (`strix-selected-flash-kv-tiled-tests`), host only:

- the image built by the kernel's statement (`tile_task`) equals `append_rows_reference` of the
  same rows through an identity page table, for both forms, whole and partial pages;
- the tiled loader's statements stage the incumbent K and V tiles bit for bit with BF16 V, over
  random chunks with repeated blocks, the tail block, padding entries past the visible prefix and
  one-token tiles;
- with FP16 V the K tile is bitwise and every changed V value belongs to a live token whose BF16
  value is not zero or a binary16 normal; on normal values the V tile is bitwise too;
- every loader word is 16-byte aligned, a V pair is two adjacent `VLoadHoist` groups, and the
  launch policy (requested source, memory admission, no fallback for the FP16-V identity);
- dispatch: every model described in `include/strix/qsa_shape.hpp` takes the image on its default
  batched attend under the default `STRIX_QPF2K_QSA_MASK`; Qwen4-35B-A3B (16 / 2 x 256) resolves
  two wave pairs, grid (16 tiles per group, 2 KV heads), 256 threads; the eight-row tile, the
  shadow attend and a partial head group decline with a reason.

The host model of the loader conversion is round toward zero with saturation at 65504. The device
equality of `tiled_bf16` rests on the same `bf16x2_to_f16x2` being applied to the same BF16 words;
it still needs the device comparison below.

## Device qualification (pending)

1. Compile the launcher and `tests/qsa_flash_prod.inc` users for gfx1151; read the generated code
   of `attend_tiled_multi_kernel`, `attend_tiled_order_kernel` (wave pairs 2 and 3) and
   `kv_tile_kernel` (registers, spills, LDS) against `attend_multi_kernel`.
2. `STRIX_QSA_ATTEND_KV_TILED=1` against `0`: last-row logits and state digests bitwise at 32K,
   131K and 262K, on a run whose log carries the `... active` line. A comparison without that line
   is not evidence (the 16 / 2 comparison made before the eight-head binding was such a run).
3. Per-block milliseconds for blocks 0, 7 and 15 of a 262K prefill, per arm (rows, BF16 image,
   FP16-V image), with the build and the attend reported separately.
4. `qsa_kv_f16v`: the FAST gate with long-context windows before any promotion.
