# Qwen prompt router logits on BF16 WMMA (`STRIX_QPF2K_ROUTER_WMMA`, FAST/TURBO, default off)

This page covers the MoE router logits of the capability prompt route (Qwen) during prefill.

## Why

On the capability prompt route, the router logits of the prefill tiles run `lanes_tiles_moe_route_logits_kernel`
(`src/hip_moe_route_launcher.hip`). Each lane holds one (row, expert) FP32 FMA chain over the 2048 hidden features.
Its inputs are BF16 activations, decoded to FP32 at every FMA, and the FP32 `ffn_gate_inp` router weights. The kernel
is VALU bound: about one decode op per FMA, on the vector FP32 rate.

The rocprofv3 trace of Qwen4-35B-A3B at 32K on gfx1151 measured this kernel at 312 ms over 79 launches. That is 3.8% of
the prefill. Its roofs:

| Roof | Cost | Time |
| --- | --- | --- |
| DRAM | 6.75 GB | about 32 ms |
| BF16 WMMA | 1.37 TFLOP | about 34 ms |

The fast prefill profile (`fast-prefill-f16wmma-v1`, component `router`) already has BF16 WMMA router kernels in
`src/hip_router_fast_prefill.inc`. The capability prompt route never set `HipMoeRouteLauncherConfig::router_fast_prefill`,
so it never reached them.

## What the lever does

`STRIX_QPF2K_ROUTER_WMMA=1` is an explicit opt-in on FAST or TURBO. The capability resolution
(`resolve_capability_profile`) sets the component `kFastPrefillCapRouter`. The receipt reads
`router_wmma=router-bf16-wmma-v1-unqualified`.

The lever is declined when any of these holds:

| Condition | Receipt |
| --- | --- |
| EXACT tier | `declined-tier` |
| `STRIX_PREFILL_EXACT_FP16` set | `declined-master-off` |
| Prompt rows not admitted | `declined-prompt-rows` |
| MoE expansion active | `declined-moe-expansion` |

With the component set, the known-prefix window sets these on the route launcher config:

- `router_fast_prefill`;
- `router_wmma_raster`.

The prefill tiles then take `router_fast::logits_presplit_kernel`:

- **One term**, when the load registered the exact BF16 copy of the router (`qwen_router_bf16`, default on for weights
  that are exact BF16 values). The products are exact, and the m term is +0.
- **Two terms** otherwise: `h + m` keeps each weight to 2^-17 relative.

Accumulation is FP32 in K16 planes. The summation order differs from the lane chain, so the component has its own
numerical identity (`router-bf16-wmma-v1` in `numerical_profile_pair_identity`).

The raster grid is (expert blocks, row blocks), so the expert blocks of a 128-row block are dispatched back to back. Their
activations are read from DRAM once instead of twice: about 64 MB less per 16K-row call. The raster changes no bit
(`src/moe_core/router_wmma_tiles.hpp`).

The fused select (`STRIX_PREFILL_ROUTER_FUSE=1`) keeps the default grid. The unfused path is the one the lever takes.

## Tests and status

The host test is `tests/moe_core/router_wmma_tiles_host_test.cpp` (CTest `strix-router-wmma-tiles-host-test`). It covers:

- workgroup coverage and raster for 1..16384 rows;
- BF16 rounding and the h/m split;
- the WMMA arithmetic model against the FP32 chain on the Qwen shape: error per logit is below 1e-5 of sum |x w|, and
  the top-8 sets agree on decided rows;
- negative controls;
- the identity of the component.

Status: unqualified. A device receipt is still needed, `STRIX_PREFILL_ROUTER_CHECK=1` route flips plus an ABBA against
the lane chains, before this becomes a gate v2 candidate.
