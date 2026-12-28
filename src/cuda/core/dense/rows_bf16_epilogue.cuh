#pragma once

#include "core/row_transforms.hpp"

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace strix::cuda_core {

enum class Bf16Fp32Store { round, softcap, identity };

template <Bf16Fp32Store Kind>
struct Bf16Store {
    float cap;
    __device__ float operator()(float value) const {
        if constexpr (Kind == Bf16Fp32Store::softcap)
            core::row_transforms::Bf16Softcap{&value, cap}(0);
        else if constexpr (Kind == Bf16Fp32Store::round)
            core::row_transforms::Bf16Round{&value}(0);
        return value;
    }
};

// Same FP32 R1 reduction as dense_rows_multi. Output stays a float image.
cudaError_t dense_bf16_fp32_r1_epilogue(const std::uint16_t* weights, const float* input, float* output,
                                       unsigned in, unsigned out, Bf16Fp32Store store, float cap,
                                       cudaStream_t stream);

// The FP32 R1 reduction and BF16-softcap epilogue for a batch of independent input rows, sharing the weight loads
// across rows. Writes exactly `out` values per row at the supplied output pitch (pitch >= out; a padded score image
// passes out == pitch to score its stored padding rows too).
cudaError_t dense_bf16_fp32_softcap_rows(const std::uint16_t* weights, const float* input, float* output,
                                       unsigned in, unsigned out, unsigned rows, unsigned pitch, float cap,
                                       cudaStream_t stream);
// The same entry with the output-major raster form chosen explicitly (the one above passes STRIX_CUDA_HEAD_RASTER).
// raster only takes effect from decode_geometry::head_raster_min_rows rows; both forms store identical bits.
cudaError_t dense_bf16_fp32_softcap_rows(const std::uint16_t* weights, const float* input, float* output,
                                       unsigned in, unsigned out, unsigned rows, unsigned pitch, float cap,
                                       cudaStream_t stream, bool raster);

// Mapped-rows trait of the same kernel family: group g computes head row ids[g] (every row 0..rows-1 when *count > capacity)
// with the incumbent per-output instruction sequence and stores store(y) at output[g]. ids / count are device data written
// by a predecessor launch (waited for inside). Warps loop over groups: any `blocks` gives the same output.
// Lanes (blockIdx.y): lane l uses input + l * x, ids + l * ids, count + l * count and output + l * y (element strides);
// lane_count = 1 is the single-row form and ignores the strides.
struct MappedLaneStrides {
    std::size_t x = 0, y = 0, ids = 0, count = 0;
};
cudaError_t dense_bf16_fp32_r1_mapped_epilogue(const std::uint16_t* weights, const float* input, float* output,
                                               const std::uint32_t* ids, const std::uint32_t* count,
                                               unsigned capacity, unsigned rows, unsigned in, Bf16Fp32Store store,
                                               float cap, unsigned blocks, cudaStream_t stream, unsigned lane_count = 1U,
                                               MappedLaneStrides lanes = {});

}  // namespace strix::cuda_core
