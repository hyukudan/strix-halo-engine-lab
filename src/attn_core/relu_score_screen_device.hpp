#pragma once

#include "attn_core/relu_score_interval.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "strix/hip_arch_caps.hpp"
#include "strix/hip_wave32_dpp.hpp"
#else
#include <cuda_runtime.h>
#endif

#include <cstddef>

namespace strix::attn_core::relu_screen {
namespace interval = relu_interval;

// Dense 4x128 query rows against one pooled key prefix. A row's causal
// partial block stays with the caller's picker.
struct Args {
    const float* queries;
    const float* keys;
    float* scores;
    std::size_t score_stride;
    std::uint32_t first_position;
    unsigned rows, groups, block_width, top_k;

    struct Row {
        const float* query;
        float* scores;
        unsigned visible;
    };

    __device__ Row row(unsigned index) const {
        return {queries + std::size_t{index} * interval::heads * interval::dimensions,
                scores + std::size_t{index} * score_stride,
                static_cast<unsigned>((std::uint64_t{first_position} + index + 1U) / block_width)};
    }
};

namespace detail {

inline constexpr unsigned screen_threads = 128;
inline constexpr unsigned pick_threads = 256;
inline constexpr unsigned warp_width = 32;
inline constexpr unsigned full_warp = 0xffffffffU;

#if defined(__HIPCC__)
using Error = hipError_t;
using Stream = hipStream_t;
inline constexpr Error success = hipSuccess, invalid = hipErrorInvalidValue;
inline Error last_error() { return hipGetLastError(); }
#else
using Error = cudaError_t;
using Stream = cudaStream_t;
inline constexpr Error success = cudaSuccess, invalid = cudaErrorInvalidValue;
inline Error last_error() { return cudaGetLastError(); }
#endif

__device__ __forceinline__ float from_bits(unsigned bits) {
    return weight::scalar_float::u2f(bits);
}
__device__ __forceinline__ unsigned to_bits(float value) {
    return weight::scalar_float::f2u(value);
}
__device__ __forceinline__ float exchange(float value, unsigned offset) {
#if defined(__HIPCC__)
    return ::strix::hip_wave32_dpp::xor32(value, offset);
#else
    return __shfl_xor_sync(full_warp, value, static_cast<int>(offset));
#endif
}
__device__ __forceinline__ unsigned broadcast(unsigned value) {
#if defined(__HIPCC__)
    return __shfl(value, 0, warp_width);
#else
    return __shfl_sync(full_warp, value, 0);
#endif
}
__device__ __forceinline__ int dot4(unsigned a, unsigned b, int accum) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(STRIX_HAS_SUDOT4) && STRIX_HAS_SUDOT4
    return __builtin_amdgcn_sudot4(true, a, true, b, accum, false);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(static_cast<int>(a), static_cast<int>(b), accum);
#else
    for (unsigned j = 0; j < 32U; j += 8U) {
        const int x = static_cast<int>(((a >> j) & 255U) ^ 128U) - 128;
        const int y = static_cast<int>(((b >> j) & 255U) ^ 128U) - 128;
        accum += x * y;
    }
    return accum;
#endif
}
__device__ __forceinline__ float normalized(float value) {
#if defined(__HIPCC__)
    return value / sqrtf(static_cast<float>(interval::dimensions));
#else
    return __fdiv_rn(value, __fsqrt_rn(static_cast<float>(interval::dimensions)));
#endif
}

static __global__ void pack_relu_vectors(const float* input, unsigned count, interval::Vector* output) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned index = blockIdx.x * (screen_threads / 32U) + threadIdx.x / 32U;
    if (index >= count) return;
    const float infinity = from_bits(0x7f800000U);
    auto& packed = output[index];
    const float* src = input + std::size_t{index} * interval::dimensions + 4U * lane;
    float values[4], maximum = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        values[i] = src[i];
        const float magnitude = fabsf(values[i]);
        maximum = fmaxf(maximum, isfinite(magnitude) ? magnitude : infinity);
    }
    for (unsigned d = 16U; d; d /= 2U) maximum = fmaxf(maximum, exchange(maximum, d));
    // This range keeps scaled integer products and all finite bounds away from overflow.
    if (maximum > 0x1p40F) {
        if (lane == 0) packed.scale = 0.0F;
        return;
    }
    int exponent;
    frexpf(fmaxf(maximum, 0x1p-40F), &exponent);
    const float scale = ldexpf(1.0F, exponent - 7);
    const float inv = ldexpf(1.0F, 7 - exponent);
    unsigned codes = 0;
    float absolute_sum = 0.0F, residual_sum = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const int code = max(-127, min(127, static_cast<int>(rintf(values[i] * inv))));
        codes |= (static_cast<unsigned>(code) & 255U) << (8U * i);
        absolute_sum += fabsf(values[i]);
        residual_sum += fabsf(values[i] - static_cast<float>(code) * scale);
    }
    packed.codes[lane] = codes;
    for (unsigned d = 16U; d; d /= 2U) {
        absolute_sum += exchange(absolute_sum, d);
        residual_sum += exchange(residual_sum, d);
    }
    if (lane == 0) {
        packed.scale = scale;
        packed.maximum = maximum;
        packed.absolute_sum = absolute_sum;
        packed.residual_sum = residual_sum;
    }
}

template <bool Prune>
__global__ void score_tree(Args args, const unsigned* cutoffs) {
    const auto input = args.row(blockIdx.y);
    const unsigned lane = threadIdx.x % warp_width;
    const unsigned i = blockIdx.x * (screen_threads / warp_width) + threadIdx.x / warp_width;
    if (input.visible <= args.top_k || i >= input.visible) return;
    if constexpr (Prune) {
        const unsigned packed = lane == 0U ? to_bits(input.scores[i]) : 0U;
        if (!interval::rescore(broadcast(packed), cutoffs[blockIdx.y])) {
            if (lane == 0U) input.scores[i] = from_bits(0xff800000U);
            return;
        }
    }
    const float* key = args.keys + std::size_t{i} * interval::dimensions + lane;
    float total = 0.0F;
#pragma unroll
    for (unsigned h = 0; h < interval::heads; ++h) {
        const float* q = input.query + h * interval::dimensions + lane;
        float dot = (q[0] * key[0] + q[64] * key[64]) + (q[32] * key[32] + q[96] * key[96]);
#pragma unroll
        for (unsigned stride = 16U; stride > 0U; stride /= 2U) dot += exchange(dot, stride);
        total += fmaxf(0.0F, dot);
    }
    if (lane == 0U) input.scores[i] = normalized(total);
}

static __global__ void screen_relu_scores(Args args, const interval::Vector* queries,
                                  const interval::Vector* keys) {
    const auto input = args.row(blockIdx.y);
    const unsigned i = blockIdx.x * screen_threads + threadIdx.x;
    if (input.visible <= args.top_k || i >= input.visible) return;
    const auto* q = queries + blockIdx.y * interval::heads;
    const auto& k = keys[i];
    constexpr unsigned unknown = 0x7f800000U;
    if (k.scale == 0.0F) {
        input.scores[i] = from_bits(unknown);
        return;
    }
    float lower = 0.0F, upper = 0.0F;
#pragma unroll
    for (unsigned h = 0; h < interval::heads; ++h) {
        if (q[h].scale == 0.0F) {
            input.scores[i] = from_bits(unknown);
            return;
        }
        int dot = 0;
#pragma unroll 4
        for (unsigned w = 0; w < interval::words; ++w)
            dot = dot4(q[h].codes[w], k.codes[w], dot);
        const auto bounds = interval::dot(dot, q[h], k);
        lower += bounds.lower;
        upper += bounds.upper;
    }
    constexpr float margin = 0x1p-15F;
    lower = fmaxf(0.0F, normalized(lower * (1.0F - margin) - 0x1p-110F));
    upper = normalized(upper * (1.0F + margin) + 0x1p-110F);
    input.scores[i] = from_bits(interval::pack(to_bits(lower), to_bits(upper)));
}

static __global__ void screen_relu_cutoffs(Args args, unsigned* cutoff) {
    const auto input = args.row(blockIdx.x);
    if (input.visible <= args.top_k) return;
    __shared__ unsigned histogram[256], prefix;
    unsigned remaining = args.top_k;
    unsigned selected = 0;
    for (unsigned pass = 0; pass < 2U; ++pass) {
        const unsigned shift = pass == 0 ? 8U : 0U;
        histogram[threadIdx.x] = 0;
        __syncthreads();
        for (unsigned i = threadIdx.x; i < input.visible; i += pick_threads) {
            const unsigned lower = interval::lower(to_bits(input.scores[i]));
            if (shift != 0 || (lower >> 8U) == selected)
                atomicAdd(&histogram[(lower >> shift) & 255U], 1U);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (unsigned bin = 256; bin != 0; --bin) {
                if (histogram[bin - 1U] >= remaining) {
                    prefix = (selected << 8U) | (bin - 1U);
                    break;
                }
                remaining -= histogram[bin - 1U];
            }
        }
        __syncthreads();
        selected = prefix;
        __syncthreads();
    }
    if (threadIdx.x == 0) cutoff[blockIdx.x] = selected;
}

} // namespace detail

[[nodiscard]] constexpr std::size_t scratch_bytes(unsigned count, unsigned groups) {
    const auto vectors = std::size_t{count} * interval::heads + groups;
    return vectors * sizeof(interval::Vector) + std::size_t{count} * sizeof(unsigned);
}

[[nodiscard]] inline bool valid(const Args& args) {
    return args.rows != 0U && args.rows <= 65535U && args.top_k != 0U && args.block_width != 0U &&
        args.groups > args.top_k && (std::uint64_t{args.first_position} + args.rows) / args.block_width == args.groups &&
        args.score_stride >= args.groups && args.queries && args.keys && args.scores;
}

// Workspace may alias a later attention scratch image. Use the backend's
// strict FP32 flags. Certified omissions are -inf for the ordinary picker.
inline detail::Error enqueue(const Args& args, void* scratch, std::size_t bytes, detail::Stream stream) {
    using namespace detail;
    constexpr unsigned warps = screen_threads / warp_width;
    if (!valid(args) || !scratch || bytes < scratch_bytes(args.rows, args.groups))
        return invalid;
    auto* queries = static_cast<interval::Vector*>(scratch);
    const auto query_heads = args.rows * interval::heads;
    auto* keys = queries + query_heads;
    auto* cutoff = reinterpret_cast<unsigned*>(keys + args.groups);
    pack_relu_vectors<<<(query_heads + warps - 1U) / warps, screen_threads, 0, stream>>>(args.queries, query_heads, queries);
    if (auto e = last_error(); e != success) return e;
    pack_relu_vectors<<<1U + (args.groups - 1U) / warps, screen_threads, 0, stream>>>(args.keys, args.groups, keys);
    if (auto e = last_error(); e != success) return e;
    const dim3 grid(1U + (args.groups - 1U) / screen_threads, args.rows);
    screen_relu_scores<<<grid, screen_threads, 0, stream>>>(args, queries, keys);
    if (auto e = last_error(); e != success) return e;
    screen_relu_cutoffs<<<args.rows, pick_threads, 0, stream>>>(args, cutoff);
    if (auto e = last_error(); e != success) return e;
    const dim3 rescore_grid(1U + (args.groups - 1U) / warps, args.rows);
    score_tree<true><<<rescore_grid, screen_threads, 0, stream>>>(args, cutoff);
    return last_error();
}

} // namespace strix::attn_core::relu_screen
