// Shared CUDA Engram row preparation kernels (decode, decode_bf16, head_rms_bf16).
// Compiled with --fmad=false --prec-div=true --prec-sqrt=true --ftz=false for 0 ULP parity vs row_prep_reference().

#include "engram_row_prep.cuh"

#include "strix/numeric/declared.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::engram {
namespace {

using ::strix::engram::RowFormat;
using ::strix::engram::RowPrepForm;
using ::strix::engram::RowPrepView;
using ::strix::engram::RowScale;

constexpr unsigned kWave = 32U;
constexpr unsigned kThreads = 256U;
constexpr unsigned kRowsPerBlock = kThreads / kWave;  // 8

template <RowScale Scale>
__device__ __forceinline__ float row_value_device(const unsigned char* __restrict__ row, unsigned elements,
                                                  unsigned j) {
    if constexpr (Scale == RowScale::bf16) {
        const std::uint32_t lo = row[2U * j];
        const std::uint32_t hi = row[2U * j + 1U];
        return ::strix::weight::scalar_float::u2f((lo | (hi << 8U)) << 16U);
    } else if constexpr (Scale == RowScale::i8_bf16_per_row) {
        const auto q = static_cast<std::int8_t>(row[j]);
        const std::uint32_t lo = row[elements];
        const std::uint32_t hi = row[elements + 1U];
        return static_cast<float>(q) * ::strix::weight::scalar_float::u2f((lo | (hi << 8U)) << 16U);
    } else {
        const float v = ::strix::weight::scalar_float::e4m3(row[j]);
        if constexpr (Scale == RowScale::e8m0_per32) {
            return v * ::strix::weight::scalar_float::e8m0(row[elements + j / 32U]);
        } else if constexpr (Scale == RowScale::f32_per_row) {
            const std::uint32_t b0 = row[elements];
            const std::uint32_t b1 = row[elements + 1U];
            const std::uint32_t b2 = row[elements + 2U];
            const std::uint32_t b3 = row[elements + 3U];
            const float s = ::strix::weight::scalar_float::u2f(b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U));
            return v * s;
        } else {
            return v;
        }
    }
}

template <RowScale Scale, bool RoundBf16>
__global__ __launch_bounds__(kThreads) void row_decode_kernel(const unsigned char* __restrict__ rows,
                                                              std::uint64_t row_count, unsigned elements,
                                                              unsigned row_bytes, float* __restrict__ out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (idx >= row_count * elements) return;
    const unsigned char* row = rows + (idx / elements) * row_bytes;
    const unsigned j = static_cast<unsigned>(idx % elements);
    const float v = row_value_device<Scale>(row, elements, j);
    out[idx] = RoundBf16 ? ::strix::numeric::round_to_bf16(v) : v;
}

template <RowScale Scale, unsigned MaxPer>
__global__ __launch_bounds__(kThreads) void row_head_rms_kernel(const unsigned char* __restrict__ rows,
                                                                unsigned row_count, unsigned elements,
                                                                unsigned row_bytes, unsigned heads,
                                                                const float* __restrict__ weight, float eps,
                                                                float* __restrict__ out) {
    const unsigned lane = threadIdx.x & (kWave - 1U);
    const unsigned r = blockIdx.x * kRowsPerBlock + (threadIdx.x / kWave);
    if (r >= row_count) return;  // uniform across the warp
    const unsigned char* row = rows + static_cast<std::size_t>(r) * row_bytes;
    float x[MaxPer];
    float acc = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < MaxPer; ++i) {
        const unsigned j = lane + kWave * i;
        x[i] = 0.0F;
        if (j < elements) {
            x[i] = ::strix::numeric::round_to_bf16(row_value_device<Scale>(row, elements, j));
            acc = acc + x[i] * x[i];
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        acc = acc + __shfl_xor_sync(0xFFFFFFFFU, acc, d, static_cast<int>(kWave));
    }
    const float ss = 0.0F + acc;
    const float rr = 1.0F / ::strix::numeric::declared_sqrt(ss / static_cast<float>(elements) + eps);
    const float* w = weight + static_cast<std::size_t>(r % heads) * elements;
    float* o = out + static_cast<std::size_t>(r) * elements;
#pragma unroll
    for (unsigned i = 0; i < MaxPer; ++i) {
        const unsigned j = lane + kWave * i;
        if (j < elements) {
            o[j] = ::strix::numeric::round_to_bf16(w[j] * ::strix::numeric::round_to_bf16(x[i] * rr));
        }
    }
}

template <RowScale Scale>
cudaError_t launch_scale(const RowPrepView& v, cudaStream_t stream) {
    const unsigned elements = v.fmt.elements;
    const unsigned row_bytes = v.fmt.bytes();
    if (v.form == RowPrepForm::decode || v.form == RowPrepForm::decode_bf16) {
        const std::uint64_t values = v.row_count * elements;
        const unsigned blocks = static_cast<unsigned>((values + kThreads - 1U) / kThreads);
        if (v.form == RowPrepForm::decode) {
            row_decode_kernel<Scale, false><<<blocks, kThreads, 0, stream>>>(
                v.rows, v.row_count, elements, row_bytes, v.out);
        } else {
            row_decode_kernel<Scale, true><<<blocks, kThreads, 0, stream>>>(
                v.rows, v.row_count, elements, row_bytes, v.out);
        }
        return cudaGetLastError();
    }
    if (v.row_count > 0xFFFFFFFFULL - kRowsPerBlock || v.norm_weight == nullptr) {
        return cudaErrorInvalidValue;
    }
    const unsigned rows = static_cast<unsigned>(v.row_count);
    const unsigned blocks = (rows + kRowsPerBlock - 1U) / kRowsPerBlock;
    if (elements <= 96U) {
        row_head_rms_kernel<Scale, 3U><<<blocks, kThreads, 0, stream>>>(
            v.rows, rows, elements, row_bytes, v.heads, v.norm_weight, v.eps, v.out);
    } else if (elements <= 256U) {
        row_head_rms_kernel<Scale, 8U><<<blocks, kThreads, 0, stream>>>(
            v.rows, rows, elements, row_bytes, v.heads, v.norm_weight, v.eps, v.out);
    } else {
        row_head_rms_kernel<Scale, 20U><<<blocks, kThreads, 0, stream>>>(
            v.rows, rows, elements, row_bytes, v.heads, v.norm_weight, v.eps, v.out);
    }
    return cudaGetLastError();
}

}  // namespace

cudaError_t enqueue_row_prep(const RowPrepView& v, cudaStream_t stream) {
    if (::strix::engram::row_prep_invalid(v) != nullptr || v.rows == nullptr || v.out == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (v.row_count == 0U) return cudaSuccess;
    switch (v.fmt.scale) {
    case RowScale::bf16: return launch_scale<RowScale::bf16>(v, stream);
    case RowScale::i8_bf16_per_row: return launch_scale<RowScale::i8_bf16_per_row>(v, stream);
    case RowScale::none: return launch_scale<RowScale::none>(v, stream);
    case RowScale::e8m0_per32: return launch_scale<RowScale::e8m0_per32>(v, stream);
    case RowScale::f32_per_row: return launch_scale<RowScale::f32_per_row>(v, stream);
    default: return cudaErrorInvalidValue;
    }
}

}  // namespace strix::cuda::core::engram
