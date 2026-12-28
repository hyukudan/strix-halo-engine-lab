#pragma once
// Shared CUDA (sm_120a+) kernels for native 68-byte/group symmetric INT4 g128 routed MoE experts
// (strix/weight/formats/int4_g128.hpp):
//   bytes [0, 4):   little-endian FP32 group scale (preserves all finite BF16/F16/F32 scales including sub-FP16 BF16)
//   bytes [4, 68):  16 little-endian uint32_t words = 128 offset-8 4-bit nibbles (q = int(nibble) - 8 in [-8, +7])
//
// Provides two complementary execution families on the exact same 68 B/group weight image:
//   1. Native FP32/TF32 high-precision MoE (zero activation quantization loss, >0.999999 cosine vs FP32 host ref):
//      - Decode R=1: fused coalesced half-warp gate/up + SwiGLU, down, deterministic combine.
//      - Verify union R=2..8: GPU expert-union plan builder + weight-reusing gate/up + SwiGLU + down + combine
//        (0 ULP bitwise match against R independent R=1 decode calls).
//      - Grouped prefill R=1..4096: GPU CSR expert-tile schedule + adaptive register-tiled (count <= 8) /
//        TF32 Tensor Core mma.m16n8k8 (count > 8) gate/up + SwiGLU + down + combine.
//   2. PR-B A8 g32 bit-exact MoE (0 ULP vs strix::moe_q4k_a8::evaluate_int4_g128_row):
//      - A8 g32 activation quantizer (FP32 / BF16 -> int8[-127..127], deltas, sums).
//      - __dp4a decode (R=1) and IMMA m16n8k32.s8.s8 grouped prefill (R=1..4096).
//
// Home: shared CUDA core (src/cuda/core); model-agnostic.

#include "strix/moe/combine.hpp"
#include "strix/moe/expert_union.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::int4_g128 {

inline constexpr std::uint32_t kGroupSize = ::strix::weight::int4_g128::kGroupSize;           // 128
inline constexpr std::uint32_t kBlockBytes = ::strix::weight::int4_g128::kRowBlockBytes;      // 68
inline constexpr std::uint32_t kWordsPerGroup = ::strix::weight::int4_g128::kWordsPerGroup;   // 16
inline constexpr std::uint32_t kMaxUnionRows = ::strix::moe::expert_union::max_rows;          // 8
inline constexpr std::uint32_t kMaxUnionTopK = ::strix::moe::expert_union::max_top_k;         // 16
inline constexpr std::uint32_t kPrefillTileM = 32U;                                           // max tokens per CSR tile
inline constexpr std::uint32_t kMaxPrefillRows = 4096U;

// Weighted expert combine mode for the MoE combine epilogue.
enum class CombineMode : std::uint8_t {
    plain_f32 = 0,       // acc = acc + rw * eo (ascending slot order, matches project_routed_experts)
    bf16_steps = 1,      // acc = bf(acc + bf(eo * rw)) (matches Hy4 CombineForm::bf16_steps)
    f32_steps_bf16 = 2,  // acc = acc + (rw * eo), then bf(acc + base)
    fma_f32 = 3,         // acc = fma(rw, eo, acc) + base
};

struct MoeShape {
    std::uint32_t hidden = 0;        // latent input/output width (positive multiple of 128)
    std::uint32_t intermediate = 0;  // expert_ff width (positive multiple of 128)
    std::uint32_t experts = 0;       // total routed experts (e.g. 512)
    std::uint32_t top_k = 0;         // active experts per row (e.g. 16)
    std::uint32_t rows = 1;          // token rows R
};

// Device bindings for native FP32/TF32 int4_g128 MoE (decode R=1, union R=2..8, grouped prefill R=1..4096).
// Weight layout:
//   - Separate gate [E, I, row_block_bytes(L)] and up [E, I, row_block_bytes(L)], OR
//   - Fused gate_up [E, 2*I, row_block_bytes(L)] when `fused_gate_up` is true (pass gate_up as `gate`, `up = nullptr`).
//   - down [E, L, row_block_bytes(I)].
struct MoeBindings {
    const float* input = nullptr;           // [R, hidden] FP32
    const std::uint8_t* gate = nullptr;     // [E, I, row_block_bytes(L)] or fused [E, 2*I, row_block_bytes(L)]
    const std::uint8_t* up = nullptr;       // [E, I, row_block_bytes(L)] (ignored when fused_gate_up == true)
    const std::uint8_t* down = nullptr;     // [E, L, row_block_bytes(I)]
    const std::uint32_t* routes = nullptr;  // [R, top_k] expert IDs
    const float* route_weights = nullptr;   // [R, top_k] FP32 weights (optional if combined == nullptr)
    const float* base = nullptr;            // optional [R, hidden] residual/shared addend for combine
    float* act_scratch = nullptr;           // [R, top_k, intermediate] FP32 SwiGLU scratch
    float* rawdots = nullptr;               // [R, top_k, hidden] FP32 per-slot down outputs
    float* combined = nullptr;              // optional [R, hidden] FP32 combined output
    std::uint32_t* status = nullptr;        // optional sticky device status word (bit 0 = invalid route)
    bool fused_gate_up = false;
    bool raw_bf16 = false;                  // When true (and STRIX_CUDA_INT4_RAW_BF16 unset), prefill IMMA v2 stores BF16 rawdots
    float swiglu_limit = 10.0F;             // pass +inf for unclamped SwiGLU
    CombineMode combine_mode = CombineMode::plain_f32;
    bool input_bf16_exact = false;  // Union only. All FP32 input words have zero low 16 bits.
};

// Device-resident CSR schedule for grouped prefill (R=1..4096).
struct PrefillCsrPlan {
    std::uint32_t* counts = nullptr;        // [experts]
    std::uint32_t* offsets = nullptr;       // [experts + 1]
    std::uint32_t* cursors = nullptr;       // [experts]
    std::uint32_t* sorted_rows = nullptr;   // [rows * top_k]
    std::uint32_t* sorted_slots = nullptr;  // [rows * top_k]
    std::uint32_t* tile_experts = nullptr;  // [max_tiles]
    std::uint32_t* tile_begins = nullptr;   // [max_tiles + 1]
    std::uint32_t* tile_count = nullptr;    // [1]
    std::uint32_t max_tiles = 0;
    std::uint32_t* block_counts = nullptr;  // optional [max_blocks * experts] scratch for multi-CTA scatter
    std::uint32_t max_blocks = 0;
};

// Exact tight upper bound on CSR tiles needed for (rows, top_k, experts) with tile size kPrefillTileM:
//   sum_{c_e > 0} ceil(c_e / M) <= min(assign, experts + floor(assign / M)).
[[nodiscard]] constexpr std::uint32_t max_prefill_tiles(std::uint32_t rows, std::uint32_t top_k,
                                                        std::uint32_t experts) noexcept {
    const std::uint64_t assign = static_cast<std::uint64_t>(rows) * top_k;
    const std::uint64_t tight = static_cast<std::uint64_t>(experts) + assign / kPrefillTileM;
    return static_cast<std::uint32_t>(assign < tight ? assign : tight);
}

// Total workspace bytes required for a contiguous PrefillCsrPlan buffer (256-byte aligned sub-allocations).
[[nodiscard]] std::size_t prefill_csr_workspace_bytes(std::uint32_t rows, std::uint32_t top_k,
                                                      std::uint32_t experts) noexcept;

// Initializes PrefillCsrPlan pointers inside a caller-owned device workspace of at least prefill_csr_workspace_bytes().
[[nodiscard]] PrefillCsrPlan bind_prefill_csr_plan(void* workspace, std::uint32_t rows, std::uint32_t top_k,
                                                   std::uint32_t experts) noexcept;

// ---- Native FP32/TF32 int4_g128 MoE Launchers ------------------------------------------------------------------

// R=1 decode: fused gate/up + SwiGLU -> down -> optional weighted combine.
cudaError_t enqueue_moe_decode_r1(const MoeShape& shape, const MoeBindings& b, cudaStream_t stream = nullptr);

// R=2..8 verify union: builds expert_union::Plan on device, then runs weight-reusing gate/up + SwiGLU -> down -> combine.
// Active entries are sorted by expert ID and retain the original per-row slots.
// `union_plan` must point to at least strix::moe::expert_union::plan_bytes of device memory.
// Bitwise 0 ULP identical to calling enqueue_moe_decode_r1 R times.
cudaError_t enqueue_moe_union(const MoeShape& shape, const MoeBindings& b,
                              ::strix::moe::expert_union::Plan* union_plan, cudaStream_t stream = nullptr);

// Split decode/union overloads require unfused MoeBindings. Each weight pointer
// addresses 64-byte-aligned groups of four uint4 payloads. The matching plane
// stores one FP32 scale per group in the same [expert, output, group] order.
struct MoeSplitScales {
    const float* gate = nullptr;
    const float* up = nullptr;
    const float* down = nullptr;
};

cudaError_t enqueue_moe_decode_r1(const MoeShape& shape, const MoeBindings& b,
                                  const MoeSplitScales& scales, cudaStream_t stream = nullptr);
cudaError_t enqueue_moe_union(const MoeShape& shape, const MoeBindings& b,
                              ::strix::moe::expert_union::Plan* union_plan,
                              const MoeSplitScales& scales, cudaStream_t stream = nullptr);

// R=1..4096 grouped/batched prefill: builds CSR expert tiles on device, then runs grouped gate/up + SwiGLU -> down -> combine.
// Tiles with count <= 8 use the register-tiled FP32 body; tiles with count > 8 use the TF32 Tensor Core (m16n8k8) body.
// Both paths apply the 128-group FP32 scale outside the integer nibble dot so sub-FP16 BF16 scales remain lossless.
cudaError_t enqueue_moe_prefill(const MoeShape& shape, const MoeBindings& b, const PrefillCsrPlan& csr,
                                cudaStream_t stream = nullptr);

// Standalone deterministic weighted combine over rawdots [R, top_k, hidden] -> combined [R, hidden].
cudaError_t enqueue_moe_combine(std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden,
                                CombineMode mode, const float* rawdots, const float* route_weights,
                                const float* base, float* combined, cudaStream_t stream = nullptr);

// ---- PR-B Bit-Exact A8 g32 int4_g128 MoE Launchers (0 ULP vs evaluate_int4_g128_row) ---------------------------

// Quantizes [rows, width] FP32 or BF16 activations into symmetric A8 g32 (int8 codes in [-127..127], FP32 deltas, int32 sums).
// Bitwise 0 ULP match vs strix::moe_q4k_a8::quantize_f32 / quantize_bf16.
cudaError_t enqueue_quantize_a8_g32_f32(const float* input, std::uint32_t rows, std::uint32_t width,
                                        std::int8_t* codes, float* deltas, std::int32_t* sums,
                                        std::uint32_t* status, cudaStream_t stream = nullptr);

cudaError_t enqueue_quantize_a8_g32_bf16(const std::uint16_t* input, std::uint32_t rows, std::uint32_t width,
                                         std::int8_t* codes, float* deltas, std::int32_t* sums,
                                         std::uint32_t* status, cudaStream_t stream = nullptr);

// PR-B A8 g32 int4_g128 projection for R=1 decode (__dp4a) or R>=1 grouped prefill (IMMA m16n8k32.s8.s8):
// Computes y[r, k, o] = evaluate_int4_g128_row(W[routes[r, k], o], a8[r]) with 0 ULP parity vs CPU oracle.
// `out_stride_rows`: number of output rows per expert (intermediate for gate/up, hidden for down).
// `w_experts`: [E, out_rows, row_block_bytes(in_cols)].
cudaError_t enqueue_a8_int4_g128_dp4a(const std::uint8_t* w_experts, const std::int8_t* codes,
                                      const float* deltas, const std::int32_t* sums,
                                      const std::uint32_t* routes, std::uint32_t rows, std::uint32_t top_k,
                                      std::uint32_t experts, std::uint32_t in_cols, std::uint32_t out_rows,
                                      float* output, std::uint32_t* status, cudaStream_t stream = nullptr);

cudaError_t enqueue_a8_int4_g128_imma_prefill(const std::uint8_t* w_experts, const std::int8_t* codes,
                                              const float* deltas, const std::int32_t* sums,
                                              const PrefillCsrPlan& csr, std::uint32_t experts,
                                              std::uint32_t in_cols, std::uint32_t out_rows,
                                              std::uint32_t top_k, float* output,
                                              cudaStream_t stream = nullptr);

// Caller-owned A8 g32 activation scratch for fused IMMA MoE prefill (enqueue_moe_prefill_a8_imma).
// Note: act_codes/act_deltas/act_sums total ~1.25 * R * top_k * intermediate bytes and may alias an unused FP32
// act_scratch buffer [R, top_k, intermediate] (4 * R * top_k * intermediate bytes) when 256 B-aligned non-overlapping.
struct MoeA8Scratch {
    std::int8_t* x_codes = nullptr;       // [R, hidden]
    float* x_deltas = nullptr;            // [R, hidden / 32]
    std::int32_t* x_sums = nullptr;       // [R, hidden / 32]
    std::int8_t* act_codes = nullptr;     // [R * top_k, intermediate]
    float* act_deltas = nullptr;          // [R * top_k, intermediate / 32]
    std::int32_t* act_sums = nullptr;     // [R * top_k, intermediate / 32]
};

// Full fused PR-B A8 g32 IMMA (m16n8k32.s8.s8) MoE prefill pipeline:
//   CSR build -> A8 quantize input -> fused gate/up + SwiGLU + A8 quantize -> 64-out/CTA IMMA down -> weighted combine.
// Bit-exact (0 ULP) against PR-B A8 g32 evaluate_int4_g128_row + swiglu_clamped + quantize_a8_g32 + combine_ref.
cudaError_t enqueue_moe_prefill_a8_imma(const MoeShape& shape, const MoeBindings& b, const PrefillCsrPlan& csr,
                                        const MoeA8Scratch& a8, cudaStream_t stream = nullptr);

// Standalone GPU CSR builder (for callers driving custom prefill stages such as A8 IMMA).
cudaError_t enqueue_build_prefill_csr(const std::uint32_t* routes, std::uint32_t rows, std::uint32_t top_k,
                                      std::uint32_t experts, const PrefillCsrPlan& csr,
                                      std::uint32_t* status, cudaStream_t stream = nullptr);

// ---- Dense Linear Projection on Native 68 B/group int4_g128 Weights (e.g., compact draft LM head) -------------
// Computes y[r, o] = sum_k dequant_int4_g128(weight[o, k]) * x[r, k] for r in [0, rows), o in [0, out_rows).
// Weight is row-major [out_rows, row_block_bytes(in_cols)] (in_cols > 0, in_cols % 128 == 0, 4-byte aligned).
// Reads each weight row once across up to 8 rows with row-invariant reduction order (0 ULP vs R=1).
cudaError_t enqueue_linear_rows(const std::uint8_t* weight, const float* x, float* y,
                                std::uint32_t rows, std::uint32_t in_cols, std::uint32_t out_rows,
                                cudaStream_t stream = nullptr);

}  // namespace strix::cuda::core::int4_g128
