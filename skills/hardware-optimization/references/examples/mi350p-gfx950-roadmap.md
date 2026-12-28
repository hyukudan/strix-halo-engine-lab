# Two AMD Instinct MI350P devices

This is a bring-up plan. No native run or speedup is claimed. Use the [playbook](../../SKILL.md) and [phase prompts](../agent-prompts.md) with the following inputs.

| Field | Value |
|---|---|
| TARGET_ARCH | gfx950 |
| FAMILY | AMD CDNA 4 |
| BACKEND | HIP/ROCm |
| TOPOLOGY | One host, 2× MI350P, peer path to be measured |

## 0. Establish the build

Confirm both devices and their reported architecture with rocminfo. Record runtime and compiler versions, memory limits, power state and topology. Inspect `kGfx950` in `include/strix/hip/arch.hpp` and compare the [AMD GPU specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html). In the selected HIP build configuration set `-DSTRIX_HIP_ARCHS=gfx950`. Verify the emitted code object and repeat the compile with the incumbent and a mixed list such as `-DSTRIX_HIP_ARCHS="gfx1151;gfx950"`.

## 1. Prove a wave64 operation

- Start with one shared dense operation. Check `STRIX_HIP_TARGET_WAVE_SIZE` and `STRIX_HAS_BUILTIN` in `include/strix/hip_arch_caps.hpp`. Inspect the wave64 MFMA 16×16×32 path for the chosen operand type. Verify lane ownership with asymmetric values, tail dimensions and partial tiles.
- Treat 160 KiB LDS as a per-CU budget. The repository labels `lds_bytes` per workgroup. Check actual per-block and kernel limits before accepting a tile. Include static and dynamic storage, padding and pipeline stages.
- Audit OCP FP8 E4M3/E5M2 separately from FNUZ. For FP4, MXFP4 and FP6 verify encoding, packing, scale granularity where applicable, accumulation and compiler support per form. Test zeros, extrema and scale boundaries against the reference decoder. Refuse missing bindings.
- Inspect generated ISA and run a no-model bench on each device. Capture an admitted one-device EXACT reference before changing scheduling.

## 2. Test one hypothesis

If a trace shows repeated HBM reads dominating prefill, test one tile reuse change in the shared HIP family. Predict fewer bytes per output. Compare measured traffic, LDS bank conflicts, registers, spills and resident waves. Check bitwise identity, then time matched prefill and decode separately. Send arithmetic changes through the tier gate instead.

## 3. Admit a pair

Discover peer access in both directions. Verify whether XGMI is present and active. Measure latency and bandwidth at actual exchange sizes. Evaluate RCCL collectives only where installed and explicitly bound. Record the transport actually used. Check one shared partition plan against single-device execution, including both ranks' state and synchronization. Gate CLI and serving under matched capacity and drafting policy. Record one-device throughput, pair throughput and pair/single ratio for each phase. Keep the single-device plan if the pair loses.

## What NOT to do

- Force wave32, carry over 32-bit ballot masks, or assume RDNA WMMA and DPP layouts.
- Use `STRIX_HIP_ARCH_CDNA` alone to authorize a gfx950-only instruction. It also covers gfx942.
- Allocate the full CU LDS budget per block without querying limits or copy a UMA tuning table.
- Reinterpret FNUZ bytes as OCP, infer native execution from a format reader, or add a private model kernel.
- Assume an XGMI link, hide host staging, double a single-card prediction or promote defaults from a microbench.
