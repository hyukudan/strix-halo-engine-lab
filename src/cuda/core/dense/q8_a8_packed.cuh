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

// Wide-tile 64x64 SMEM-tiled raw Q8_0 x A8 IMMA (m16n8k32.s8) prefill GEMM:
//   - Reads raw 34 B/block Q8_0 weights directly (no weight repack!), supports batched per_group (e.g. MLA k_b/v_b),
//     and fuses optional broadcast bias + BF16 output rounding in the store epilogue.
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
};
cudaError_t launch_q8_0_a8_gemm_prefill(const RawQ8A8GemmDesc& v, cudaStream_t stream);

}  // namespace strix::cuda::core::dense
