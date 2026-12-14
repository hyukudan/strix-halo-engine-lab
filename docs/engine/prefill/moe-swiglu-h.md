# Routed MoE SwiGLU h: LDS max |h| table and the FP16 h option

This page covers the routed-expert gate/up epilogue of the f16x kernels (`src/moe_core/hip_moe_f16x_project_body.inc`).
It has two parts:

- an exact change that is always on;
- a FAST option, off by default.

The shared rules live in `src/moe_core/swiglu_h_tiles.hpp`. The host test is
`tests/moe_core/swiglu_h_tiles_host_test.cpp` (CTest `strix-swiglu-h-tiles-host-test`).

## max |h| through an LDS table (EXACT, always on)

The down scales each (row, slot) by `f16_exponent(max |h|)`. Before this change, each 16-column group's lane 0 issued
its own global `atomicMax`. At tunes 80/82 (128 h columns per tile, 8 column groups) and I = 512, that is 32 atomics per
(row, slot), about 4.2M per 16,384-row pass of Qwen4 (top-8).

Now:

1. Each group stores its word into an LDS table placed on the K loop's stage, which is dead after the loop (one barrier).
2. After a second barrier, one thread per row combines the groups by unsigned max.
3. That thread issues one global `atomicMax`.

This is T::Groups times fewer global atomics: 8 at tunes 80/82, so 4 per (row, slot) at I = 512.

Unsigned max is commutative and associative. The final word is therefore the same for any grouping and arrival order,
including NaN and infinity partials. The change adds no LDS: the table takes `Groups × Batch × 4` bytes of the stage. A
tile whose stage is too small keeps the per-group atomics (compile-time choice). The BF16 code-image and compact-activation
forms never published a max and are unchanged.

## FP16 h (`STRIX_QPF2K_MOE_H_FP16=1`, FAST, default off)

On the K-quant envelope's DA16 gate/up (the `project_quantized_prefill_f16x_da16_mg` launch, tunes 80/82, not clamped),
each tile writes h as FP16 instead of FP32:

1. The tile stores FP16 of `h × 2^e_t` for its 128 columns. `e_t` is the `f16_exponent` rule applied to the tile's own
   max |h| of the (row, slot), and is known from the LDS table above.
2. The tile stores `e_t` after the FP16 words, in the same FP32 h row.
3. The last-arriving tile's image writer restores `h16 × 2^-e_t` exactly in FP32. It then applies the usual row scale
   and FP16 rounding (`f16_from_f32`).

**Bytes.** h traffic between gate/up and the image writer halves: 2 B instead of 4 B per element, written and read. For
Qwen4 32K that is about 43 GB → 21.5 GB per prompt. This is a prediction, not a measurement.

**Numerics.** Scaling by a power of two commutes with rounding in the FP16 normal range. The image word therefore equals
the EXACT word wherever the EXACT word is a normal FP16. Below that range (values more than about 2^27 under the row's
max |h|), the second rounding can move the word by one subnormal step.

The host test checks this on 10.24M serving-shape words (I = 512, four tiles, per-tile spreads of 2^-20 to 2^10, zero
and deep-tail columns):

- 0 normal-range mismatches;
- 85,670 subnormal one-step differences;
- 0 overflows.

Its negative control (dropping the tile exponent) fails.

**Admission.** This is a FAST lever. It needs a `tools/strix-gate/gate_v2.py` verdict on its declared inputs before any
profile may enable it. `STRIX_BASELINE` (and therefore `--baseline`) turns it off. All other gate/up routes (panels,
clamp, P1, tiers, tile64, GSQ) keep FP32 h. When it is active, a one-time stderr line names it:
`qpf2k MoE K-quant envelope: FP16 h active (FAST)`.
