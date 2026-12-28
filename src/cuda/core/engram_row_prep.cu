// Shared CUDA Engram row preparation kernels (decode, decode_bf16, head_rms_bf16).
// Compiled with --fmad=false --prec-div=true --prec-sqrt=true --ftz=false for 0 ULP parity vs row_prep_reference().

#include "engram_row_prep.cuh"

#include "strix/engram/inject.hpp"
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

namespace {

__device__ __forceinline__ float inject_warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = v + __shfl_xor_sync(0xFFFFFFFFU, v, d, 32);
    }
    return v;
}

__global__ __launch_bounds__(1024) void engram_inject_normalized_bf16_kernel(
    float* __restrict__ hc_stream, const float* __restrict__ kv,
    const float* __restrict__ gate_w, const float* __restrict__ hc_scale,
    const float* __restrict__ pre_gamma, const std::uint8_t* __restrict__ gate_off,
    unsigned hidden, float eps, float inv_sqrt_hidden) {
    constexpr unsigned kCopies = 4U;
    constexpr unsigned kWave = ::strix::engram::inject_wave;    // 32
    constexpr unsigned kChunk = ::strix::engram::inject_chunk;  // 640
    if (gate_off != nullptr && gate_off[blockIdx.x] != 0U) return;

    __shared__ float part[3][kCopies][32];
    __shared__ float scales[2U * kCopies + 1U];  // rq[0..3], rk[0..3], rv
    __shared__ float gates[kCopies];

    const unsigned chunks = (hidden + kChunk - 1U) / kChunk;
    const unsigned w = threadIdx.x / kWave;
    const unsigned l = threadIdx.x % kWave;
    const unsigned cc = w / chunks;
    const unsigned c = w % chunks;
    float* h = hc_stream + static_cast<std::size_t>(blockIdx.x) * kCopies * hidden;
    const float* row_kv = kv + static_cast<std::size_t>(blockIdx.x) * (kCopies + 1U) * hidden;
    const float* value = row_kv + kCopies * hidden;
    const unsigned c0 = c * kChunk;
    const unsigned end = (c0 + kChunk < hidden) ? (c0 + kChunk) : hidden;

    if (cc < kCopies) {
        const float* hcp = h + cc * hidden;
        const float* key = row_kv + cc * hidden;
        float hh = 0.0F, kk = 0.0F, vv = 0.0F;
        for (unsigned i = c0 + l; i < end; i += kWave) {
            hh = hh + hcp[i] * hcp[i];
            kk = kk + key[i] * key[i];
            if (cc == 0U) vv = vv + value[i] * value[i];
        }
        hh = inject_warp_sum(hh);
        kk = inject_warp_sum(kk);
        vv = inject_warp_sum(vv);
        if (l == 0U) {
            part[0][cc][c] = hh;
            part[1][cc][c] = kk;
            part[2][cc][c] = vv;
        }
    }
    __syncthreads();
    if (threadIdx.x <= kCopies) {
        const unsigned cp = threadIdx.x;
        float a = 0.0F, b = 0.0F;
        for (unsigned j = 0; j < chunks; ++j) {
            if (cp < kCopies) {
                a = a + part[0][cp][j];
                b = b + part[1][cp][j];
            } else {
                a = a + part[2][0][j];
            }
        }
        if (cp < kCopies) {
            scales[cp] = ::strix::numeric::declared_rsqrt(a / static_cast<float>(hidden) + eps);
            scales[kCopies + cp] = ::strix::numeric::declared_rsqrt(b / static_cast<float>(hidden) + eps);
        } else {
            scales[2U * kCopies] = ::strix::numeric::declared_rsqrt(a / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    if (cc < kCopies) {
        const float* hcp = h + cc * hidden;
        const float* key = row_kv + cc * hidden;
        const float* gw = gate_w + cc * hidden;
        const float rq = scales[cc];
        const float rk = scales[kCopies + cc];
        float s = 0.0F;
        for (unsigned i = c0 + l; i < end; i += kWave) {
            const float kn = ::strix::numeric::round_to_bf16(key[i] * rk);
            const float qn = ::strix::numeric::round_to_bf16(hcp[i] * rq);
            s = s + ::strix::numeric::round_to_bf16(::strix::numeric::round_to_bf16(kn * gw[i]) * qn);
        }
        s = inject_warp_sum(s);
        if (l == 0U) part[0][cc][c] = s;
    }
    __syncthreads();
    if (threadIdx.x < kCopies) {
        const unsigned cp = threadIdx.x;
        float s = 0.0F;
        for (unsigned j = 0; j < chunks; ++j) s = s + part[0][cp][j];
        gates[cp] = ::strix::engram::normalized_gate_of(::strix::numeric::round_to_bf16(s * inv_sqrt_hidden));
    }
    __syncthreads();
    const float rv = scales[2U * kCopies];
    for (unsigned i = threadIdx.x; i < kCopies * hidden; i += blockDim.x) {
        const unsigned e = i % hidden;
        const float m = ::strix::numeric::round_to_bf16(pre_gamma[e] * ::strix::numeric::round_to_bf16(value[e] * rv));
        const float out = ::strix::numeric::round_to_bf16(
            ::strix::numeric::round_to_bf16(gates[i / hidden] * m) +
            ::strix::numeric::round_to_bf16(hc_scale[i] * m));
        h[i] = ::strix::numeric::round_to_bf16(h[i] + out);
    }
}

}  // namespace

cudaError_t enqueue_inject_normalized_bf16(float* stream_x, const float* kv, const float* gate_w,
                                           const float* hc_scale, const float* pre_gamma,
                                           const std::uint8_t* gate_off, std::uint32_t rows,
                                           std::uint32_t hidden, float eps, cudaStream_t stream) {
    if (!stream_x || !kv || !gate_w || !hc_scale || !pre_gamma || rows == 0U || hidden == 0U) {
        return cudaErrorInvalidValue;
    }
    const unsigned chunks = (hidden + ::strix::engram::inject_chunk - 1U) / ::strix::engram::inject_chunk;
    const unsigned threads = 4U * chunks * ::strix::engram::inject_wave;
    if (chunks == 0U || chunks > 32U || threads > 1024U) return cudaErrorInvalidValue;
    engram_inject_normalized_bf16_kernel<<<rows, threads, 0, stream>>>(
        stream_x, kv, gate_w, hc_scale, pre_gamma, gate_off, hidden, eps,
        ::strix::engram::inv_sqrt_hidden_of(hidden));
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::engram
