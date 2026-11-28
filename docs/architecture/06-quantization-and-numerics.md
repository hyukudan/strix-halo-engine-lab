# 06 — Quantization and Numerical Rules

## Decision

Numerical behavior is part of the engine contract.

Quantization, kernel fusion, speculative verification and batching MUST be qualified against explicit references.

## Validation layers

The engine MUST distinguish three different claims:

1. **model fidelity** — the engine implements the intended model and operator semantics, checked against an independent trusted oracle or fixtures;
2. **within-plan execution equivalence** — serial/optimized, solo/shared, fresh/resumed and speculative/serial paths preserve the same declared numerical plan;
3. **alternative numerical modes** — a different quantization, accumulation, prefill decomposition or distributed reduction plan may be valid, but requires separate fidelity qualification.

Agreement between two optimized paths is not sufficient proof of model fidelity because both paths can preserve the same implementation error.

## Separate contracts

The engine MUST distinguish:

- weight-storage quantization;
- activation precision;
- accumulator precision;
- KV-cache precision;
- recurrent-state precision;
- sampling precision.

Changing one does not authorize changing the others.

## Shared low-precision operations

The shared contract declares signed/scaled GEMM and attention KV reads independently of
the backend. A GEMM contract fixes operand geometry and byte strides, scale granularity,
accumulation order and output type. A KV-read contract additionally fixes the logical
key selection, causal/window bounds, grouped heads, query representation and output
accumulation. HIP and CUDA bind these contracts to device bodies. The CPU reference
implements the same packed reads and supplies operator fixtures.

| Storage class | Contract |
| --- | --- |
| BF16, FP16, FP32 | Scalar floating-point data with explicit row and column stride. |
| Signed INT8 and INT4 | Byte and packed-nibble codes with independent scale groups for each operand. Scaled GEMM computes signed integer dots between scale boundaries and folds them in ascending order in FP32. Raw INT32 GEMM keeps the integer result. |
| FP8 E4M3 and E5M2 | Byte codes with explicit scale geometry. The standard encodings and the FNUZ instruction classes are distinct. |
| NVFP4 | Packed FP4 codes, E4M3 block scales over 16 values and an outer scale. |
| SP2, SP3, SP4, SP4T and Q4K/A8 | Shared encoded layout descriptors and accessors. Q4K/A8 retains the affine correction of the declared format. |

The architecture capability table describes the available instruction classes. Each
operation also checks its backend body, compiled image, operand layout and execution regime.

| Architecture family | Matrix instructions | Classes in the capability table |
| --- | --- | --- |
| AMD RDNA 3 and 3.5, including `gfx1151` | Wave32 WMMA | BF16, FP16, IU8, IU4 |
| AMD RDNA 4 | WMMA | BF16, FP16, IU8, IU4, FP8, sparse capability |
| AMD CDNA 3 | MFMA | BF16, FP16, INT8, FP8 FNUZ |
| AMD CDNA 4 | MFMA | BF16, FP16, INT8, FP8, FP4, MXFP4, FP6 |
| NVIDIA Ampere (`sm_80` family) | Warp MMA | BF16, FP16, INT8, INT4 |
| NVIDIA Ada (`sm_89`) | Warp MMA | BF16, FP16, INT8, INT4, FP8 |
| NVIDIA Hopper (`sm_90`) | Warp-group MMA capability | BF16, FP16, INT8, FP8 |
| NVIDIA Blackwell (`sm_100`, `sm_120` families) | Blackwell matrix instructions | BF16, FP16, INT8, FP8, NVFP4, FP4, MXFP4, FP6 |

The new HIP integer body uses the RDNA 3/3.5 WMMA layout. The CUDA implementation
binds warp MMA for the supported GEMM forms and the `sm_120` family image for native
NVFP4. The capability entries for other families describe hardware. Each binding still
requires compiler, native execution, model fidelity and whole-workload evidence.

EXACT selects the declared reference body and its storage contract. FAST and TURBO
select from native candidates with a versioned identity, the appropriate quality pass
and a measured gain in the device and workload regime. Fixed input storage can use an
admitted BF16 conversion and FP32 accumulation body with a separate identity and gate.
Raw integer output requires an integer body.
[Operation contracts and storage descriptors](../../include/strix/lowprec/contract.hpp) ·
[Architecture capability table](../../include/strix/lowprec/capability.hpp).

## Numerical-plan identity

Every qualified execution plan SHOULD identify at least:

- weight interpretation and execution layout;
- activation and accumulator precision;
- reduction and contraction policy;
- sampling algorithm and deterministic tie rules;
- prefill arithmetic/chunk plan when relevant;
- distributed partition and reduction order when relevant.

Retained state, snapshots, graph plans and tuning records MUST be invalidated when an incompatible numerical-plan component changes.

## Packed execution

Packed weight formats SHOULD be consumed directly by kernels.

Temporary or cached dequantization MAY be used when bounded and demonstrably faster.

Full-model expansion to wider formats SHOULD be avoided on a unified-memory system because it sacrifices context and concurrency capacity.

## Accumulation

Reduction and accumulation precision MUST be declared per operator family.

FP32 accumulation SHOULD be the conservative default for numerically sensitive reductions unless a lower-precision path is qualified.

Compiler contraction, denormal handling and approximate transcendental operations MUST be controlled where they can change token decisions or recurrent state.

## Row invariance

Any multi-row decode or verify kernel MUST be tested against the same row executed alone.

Batching MUST NOT silently change the arithmetic of a request unless that difference is an explicitly qualified mode.

## Deterministic ties

Routing, top-k selection and any discrete choice with equal scores MUST have a deterministic tie rule.

The rule MUST be identical between:

- reference implementation;
- optimized kernel;
- batched execution;
- speculative verification.

Sampling randomness SHOULD be keyed to stable logical properties such as an explicit seed and absolute token position. It MUST NOT depend on a transient worker slot, rejected speculative work, transport epoch or the node that happens to execute the sampler.

## KV quantization

KV quantization MAY be supported as a separate capacity mode.

It MUST:

- have its own memory accounting;
- use explicit group/scale geometry;
- validate fresh and resumed prompts;
- validate serial and speculative decoding;
- expose that model output may differ from the higher-precision cache.

The engine MUST NOT present a quantized KV mode as numerically identical unless it has been proven so.

## Golden references

Reference outputs SHOULD be generated by a simple, transparent implementation.

A failed optimized kernel MUST NOT be "fixed" by updating golden outputs.

Tolerance changes require a documented numerical reason.
