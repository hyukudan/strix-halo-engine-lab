#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::dense {

// One warp per group of 32 values, with ascending row and group addresses.
cudaError_t launch_quantize_a8(const float* x, std::uint32_t rows, std::uint32_t groups, std::uint32_t x_stride,
                               std::int8_t* codes, float* deltas, std::int32_t* sums, std::uint32_t out_stride,
                               cudaStream_t stream);

// Packed Q8_0 weights and already quantized A8 activations. Tiled weights use the separate MMA schedule.
// Each output group selects its own contiguous window of the activation.
struct PackedQ8A8Rows {
    const std::uint8_t* weight;
    std::size_t weight_row_bytes;
    std::uint32_t first, count, per_group, k_offset, width;
    const std::int8_t* codes;
    const float* deltas;
    std::uint32_t rows, x_stride;
    float* out;
    std::uint32_t out_stride;
    bool accumulate;
};
cudaError_t launch_packed_q8_a8(const PackedQ8A8Rows& v, cudaStream_t stream);

// Optional multi-output scatter descriptor for fusing sibling projections sharing the same A8 activation
// (e.g., [attn_gate; attn_q_a; attn_kv_a_mqa; indexer_attn_k] or [ffn_routed_down; ffn_gate_shexp; ffn_up_shexp])
// into a single Q8SplitPack IMMA GEMM launch.
struct Q8A8MultiOut {
    static constexpr std::uint32_t kMaxOuts = 4U;
    float* out[kMaxOuts]{};
    std::uint32_t out_stride[kMaxOuts]{};
    std::uint32_t row_end[kMaxOuts]{};  // strictly increasing cumulative output-row bounds; row_end[n-1] == count
    std::uint32_t n = 0U;               // 0 => single out/out_stride; 2..4 => scatter epilogue to sibling buffers
};

// Wide-tile SMEM-tiled raw Q8_0 x A8 IMMA (m16n8k32.s8) prefill GEMM:
//   - Reads raw 34 B/block Q8_0 weights directly (no weight repack!), supports batched per_group (e.g. MLA k_b/v_b),
//     and fuses optional broadcast bias + BF16 output rounding (or direct BF16 u16 strided-group store) in the epilogue.
//   - Dispatches BM=128xBN=128 (or BM=128xBN=64 / BM=64xBN={64,128}) 3-stage cp.async.cg + ldmatrix.x4 when aligned.
//   - Requirements: width % 64 == 0, (per_group == count || per_group % 64 == 0), count > 0, rows > 0.
struct RawQ8A8GemmDesc {
    const std::uint8_t* weight = nullptr;
    const float* bias = nullptr;
    std::size_t weight_row_bytes = 0;
    std::uint32_t count = 0;
    std::uint32_t per_group = 0;
    std::uint32_t width = 0;
    const std::int8_t* codes = nullptr;
    const float* deltas = nullptr;
    std::uint32_t rows = 0;
    std::uint32_t x_stride = 0;
    float* out = nullptr;
    std::uint32_t out_stride = 0;
    bool round_bf16 = false;
    std::uint16_t* out_bf16 = nullptr;   // optional direct BF16 u16 output (ignores float `out` when non-null)
    std::uint32_t out_group_stride = 0;  // optional per-group column stride when per_group < count (0 => per_group)
};
cudaError_t launch_q8_0_a8_gemm_prefill(const RawQ8A8GemmDesc& v, cudaStream_t stream);

// Zero-overhead split Q8_0 storage ("Q8SplitPack"):
//   - Contiguous [rows, width] int8 codes + [rows, width/32] FP16 (uint16_t) scales (exact same 34 B / 32 weights).
//   - Enables 16B cp.async.cg + ldmatrix.x4 on BOTH A (s_x) and B (s_w) with zero __funnelshift_r.
constexpr std::size_t q8_split_code_bytes(std::uint32_t rows, std::uint32_t width) noexcept {
    return static_cast<std::size_t>(rows) * width;
}
constexpr std::size_t q8_split_scale_count(std::uint32_t rows, std::uint32_t width) noexcept {
    return static_cast<std::size_t>(rows) * (width / 32U);
}

// Repack raw 34 B/block Q8_0 [rows, width] weights into split (out_codes, out_scales) on GPU.
cudaError_t launch_q8_0_split_pack(const std::uint8_t* raw_weight, std::size_t raw_row_bytes,
                                   std::uint32_t rows, std::uint32_t width,
                                   std::int8_t* out_codes, std::uint16_t* out_scales,
                                   cudaStream_t stream);

struct SigmoidGateA8 {
    const float* gate = nullptr;
    std::int8_t* codes = nullptr;
    float* deltas = nullptr;
};

struct SplitQ8A8GemmDesc {
    SigmoidGateA8 gate_a8{};  // Optional packed output replacing out. Must be disjoint from input A8.
    const std::int8_t* w_codes = nullptr;     // [count, width], 16B-aligned
    const std::uint16_t* w_scales = nullptr;  // [count, width/32], 4B-aligned FP16 scale bits
    const float* bias = nullptr;              // optional [count] broadcast bias
    std::uint32_t count = 0;
    std::uint32_t per_group = 0;              // 0 or count => single group; else batched (e.g. MLA k_b/v_b)
    std::uint32_t width = 0;                  // multiple of 64
    const std::int8_t* codes = nullptr;       // [rows, x_stride] A8 int8 codes, 16B-aligned
    const float* deltas = nullptr;            // [rows, x_stride/32] A8 FP32 deltas
    std::uint32_t rows = 0;
    std::uint32_t x_stride = 0;               // multiple of 32
    float* out = nullptr;                     // [rows, out_stride] (ignored if out_bf16 != nullptr or multi_out.n >= 2)
    std::uint32_t out_stride = 0;
    bool round_bf16 = false;
    std::uint16_t* out_bf16 = nullptr;        // optional direct BF16 u16 output (ignores float `out` when non-null)
    std::uint32_t out_group_stride = 0;       // optional per-group column stride when per_group < count (0 => per_group)
    Q8A8MultiOut multi_out{};                 // optional sibling output scatter (requires single group & out_bf16 == nullptr)
};
cudaError_t launch_q8_0_split_a8_gemm_prefill(const SplitQ8A8GemmDesc& v, cudaStream_t stream);

}  // namespace strix::cuda::core::dense
