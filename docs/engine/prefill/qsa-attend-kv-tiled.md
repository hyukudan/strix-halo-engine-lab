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

The build reads and writes the whole prefix once per batch and layer. Whether the attend saves
more than the build costs at each length is the open measurement; a persistent image appended
per chunk needs an invalidation hook on every writer of the contiguous KV and is not part of
this change.

## Switches

| switch | values | default | class | identity |
|---|---|---|---|---|
| `STRIX_QSA_ATTEND_KV_TILED` | `0`, `1` | `1` | EXACT schedule | unchanged |
| `STRIX_PREFILL_QSA_KV_F16V` | `0`, `1` | `0` | FAST / TURBO candidate, outside READY | `qsa-kvf16v-v1` |

`STRIX_QSA_ATTEND_KV_TILED` is on by default (Qwen4 32K: same last-row logits and state hash
`b3670cfe2ccf` as the row source); `=0` restores the row source. It is off under the baseline,
`STRIX_QPF2K_DEFAULTS=0` and GSQ checkpoints. When the image is not taken (memory), the batch runs
the row attend: same bits. Only an explicit `=1` records a decline on a form without the image
loaders; the default runs that form's rows silently.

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

The eight-row ordered tile (`qsa_attend_tr8`, `strix::QsaAttendEightRowTile`) also takes the
image: `attend_tiled_order_kernel<64, 8, 4, Kv>` is the eight-row row attend's body, grid
(groups x 8 tiles x KV heads, always group-major) and 384 threads with the image loaders, so its
bits are the `qsa-tr8-v1` bits (BF16 image) or their composition with `qsa-kvf16v-v1` (FP16 V). One
chunk's K and V tiles then serve eight prompt rows instead of four. The plan's static LDS is
41,540 bytes for four wave pairs (37,444 for two), against the 64 KiB limit; the image adds no LDS
and the loaders hold the same registers as the row loaders. Both switches must be set:
`STRIX_PREFILL_QSA_ATTEND_TR8=1` (eight-head batched route, mask bit 6, one split, no union cap)
and `STRIX_QSA_ATTEND_KV_TILED=1`; `STRIX_QSA_ATTEND_KV_TILED=0` is the same tile on the rows.
A tile height other than four or eight declines with `the attend tile height has no block-tiled
loader form`.

### Work of the eight-row tile

`strix::QsaAttendTileWork` (`include/strix/qsa_prefill_stage_plan.hpp`) is the work model of
the eight-head attend per tile height. Every wave pair of a workgroup runs every chunk (four
union blocks) of its tile's union. A row that did not select a block still runs that block's
chunk with masked scores. The eight-row tile's union `U8` is the union of its two four-row halves
`Ua` and `Ub`, so `max(|Ua|, |Ub|) <= |U8| <= |Ua| + |Ub|`. Compared with the two four-row tiles
over the same rows:

| | TR=4 (two tiles, G=2 each) | TR=8 (one tile, G=4) | ratio TR=8 / TR=4 |
|---|---|---|---|
| wave-pair chunk steps (QK, softmax, PV) | `2 (chunks(Ua) + chunks(Ub))` | `4 chunks(U8)` | `>= 1` |
| chunk fetches (16 K + 16 V slots) | `chunks(Ua) + chunks(Ub)` | `chunks(U8)` | `[1/2, 1]` |

The eight-row tile never runs less compute. It matches TR=4 only when both halves select the same
blocks, and it saves at most half of the chunk fetches. It can win only while the attend is
fetch-bound and the union inflation stays below two. The block-tiled image makes each fetch
cheaper, which moves the attend toward compute-bound, so TR=8 pays the full inflation there.
`tests/qsa_attend_tile_work_tests.cpp` checks these bounds over random selections, the geometry
against the launched forms, and the half-union recount.

TR=8 is admitted only with the exact union (`STRIX_QPF2K_QSA_UNION_CAP` unset or `0`), so it never
runs under a capped union. The union kernel of the eight-row tile always uses the range form
(`kMergeFits<8>` is false). Below 6 x 8192 blocks (about 196K tokens) the four-row tile uses the
range form too.

`STRIX_QPF2K_QSA_UNION_STATS=1` prints `half_chunks` and `tile_inflation`
(`2 chunks / half_chunks`) per layer for the tile height that ran. Under
`STRIX_PREFILL_QSA_ATTEND_TR8=1`, `tile_inflation` is the TR=8 / TR=4 compute ratio, measured on
the run's own selections.

The FP16 shadow attend, int8 KV and the single-group launch (groups of fewer than 64 rows, an
inactive attend batch) keep the row source.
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
  two wave pairs, grid (16 tiles per group, 2 KV heads), 256 threads; the shadow attend and a
  partial head group decline with a reason;
- eight-row tile: Qwen4 takes the image with four wave pairs, 384 threads, ys = KV heads and the
  group-major grid under every mask; the eight-row tile on a non-eight-head model, other tile
  heights, the shadow attend and malformed head counts decline by name; the LDS bytes per wave-pair
  count; the grid runs every (group, tile, KV head) once and the wave pairs cover every (row, query
  head) once; the loaders stage every K word and V task once; and the chunks of random eight-row
  unions (tile visible prefix = the largest of the eight rows, padding past it) stage the row
  source's tiles bit for bit (BF16) or differ only outside the binary16 normals (FP16 V).

The host model of the loader conversion is round toward zero with saturation at 65504. The device
equality of `tiled_bf16` rests on the same `bf16x2_to_f16x2` being applied to the same BF16 words;
it still needs the device comparison below.

## Device qualification (pending)

1. Compile the launcher and `tests/qsa_flash_prod.inc` users for gfx1151; read the generated code
   of `attend_tiled_multi_kernel`, `attend_tiled_order_kernel` (wave pairs 2 and 3, and the
   eight-row `<64, 8, 4>` against `attend_order_kernel<64, 8, 4>`) and `kv_tile_kernel` (registers,
   spills, LDS) against `attend_multi_kernel`.
   Eight-row arm: `STRIX_PREFILL_QSA_ATTEND_TR8=1` with `STRIX_QSA_ATTEND_KV_TILED=1` against `=0`
   must be bitwise and its log must carry `qpf2k qsa attend ordered TR=8 active (... kv source
   block-tiled BF16 image ...)`.
2. `STRIX_QSA_ATTEND_KV_TILED=1` against `0`: last-row logits and state digests bitwise at 32K,
   131K and 262K, on a run whose log carries the `... active` line. A comparison without that line
   is not evidence (the 16 / 2 comparison made before the eight-head binding was such a run).
3. Per-block milliseconds for blocks 0, 7 and 15 of a 262K prefill, per arm (rows, BF16 image,
   FP16-V image), with the build and the attend reported separately.
4. `qsa_kv_f16v`: the FAST gate with long-context windows before any promotion.
5. Eight-row tile: on the TR=8 arm, the `tile_inflation` from `STRIX_QPF2K_QSA_UNION_STATS=1`, and
   the attend kernel times of both arms from a kernel trace. Use the same grid in both arms:
   TR=8 is always group-major, so the TR=4 arm needs `STRIX_QPF2K_QSA_MASK` bits 6 and 14 (`0x4040`). TR=8 is a
   candidate only where its attend time falls below TR=4's.
