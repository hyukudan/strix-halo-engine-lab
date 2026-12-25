#pragma once
// HIP body of the group-256 symmetric INT8 TP-join wire (contract: strix/pair/int8_g256_wire.hpp).
// Reuses strix::dist::pack_int8_g256 for aligned full-group messages and adds a bounds-checked tail packer,
// elementwise decode helper, and row placer mirroring xport/bf16_wire_hip.hpp.
#include "strix/dist/int8_g256_wire_hip.hpp"
#include "strix/pair/int8_g256_wire.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strix::xport::int8_g256_wire {
namespace contract = strix::pair::int8_g256_wire;

__device__ __forceinline__ float decode_at(const std::uint32_t* wire, std::size_t groups, std::size_t i) {
    const std::size_t g = i >> 8U;
    const std::uint32_t word = wire[i >> 2U];
    const unsigned shift = static_cast<unsigned>(i & 3U) * 8U;
    const float q = static_cast<float>(static_cast<signed char>((word >> shift) & 0xFFU));
    const __half* scales = reinterpret_cast<const __half*>(wire + groups * contract::kWordsPerGroup);
    return __half2float(scales[g]) * q;
}

static __global__ __launch_bounds__(64) void pack_tail_kernel(const float* __restrict__ src, std::uint32_t* __restrict__ dst,
                                                       std::size_t n, std::size_t groups) {
    const std::size_t g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const std::size_t base = g * contract::kGroupElems + std::size_t{t} * 4U;
    const float v0 = base + 0U < n ? src[base + 0U] : 0.0F;
    const float v1 = base + 1U < n ? src[base + 1U] : 0.0F;
    const float v2 = base + 2U < n ? src[base + 2U] : 0.0F;
    const float v3 = base + 3U < n ? src[base + 3U] : 0.0F;
    float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#if defined(__gfx1151__)
    __shared__ float wave_max[2];
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    if ((t & 31U) == 0U) wave_max[t >> 5] = peak;
    __syncthreads();
    const float gmax = fmaxf(wave_max[0], wave_max[1]);
#else
    __shared__ float peaks[64];
    peaks[t] = peak;
    __syncthreads();
    for (unsigned d = 32U; d; d >>= 1) {
        if (t < d) peaks[t] = fmaxf(peaks[t], peaks[t + d]);
        __syncthreads();
    }
    const float gmax = peaks[0];
#endif
    const float raw_scale = (gmax <= contract::kMaxScale * 127.0F) ? (gmax / 127.0F) : contract::kMaxScale;
    const __half h_scale = __float2half(fminf(contract::kMaxScale, fmaxf(raw_scale, contract::kMinScale)));
    const float inv = 1.0F / __half2float(h_scale);
    auto q8 = [&](float x) -> unsigned {
        const int q = static_cast<int>(nearbyintf(fminf(127.0F, fmaxf(-127.0F, x * inv))));
        return static_cast<unsigned>(static_cast<unsigned char>(static_cast<signed char>(q)));
    };
    dst[g * contract::kWordsPerGroup + t] = q8(v0) | (q8(v1) << 8) | (q8(v2) << 16) | (q8(v3) << 24);
    if (t == 0U) {
        auto* scales = reinterpret_cast<__half*>(dst + groups * contract::kWordsPerGroup);
        scales[g] = h_scale;
        if (g + 1U == groups && (groups & 1U) != 0U) scales[groups] = __float2half(0.0F);
    }
}

struct PlaceArgs {
    const std::uint32_t* wire;  // swapped buffer: slot 0 | slot 1, `slot_words` uint32_t words each
    std::size_t slot_words;
    std::size_t groups;
    std::size_t at, pitch, count;
    unsigned rows;
    float* full;                // [rows][cols]
    std::size_t cols;
};

template <unsigned kBlock>
__global__ __launch_bounds__(kBlock) void place_kernel(PlaceArgs a) {
    const std::size_t per = a.count * a.rows;
    for (std::size_t i = std::size_t{blockIdx.x} * kBlock + threadIdx.x; i < 2U * per;
         i += std::size_t{gridDim.x} * kBlock) {
        const std::size_t q = i / per;
        const std::size_t k = i - q * per;
        const std::size_t r = k / a.count;
        const std::size_t j = k - r * a.count;
        a.full[r * a.cols + q * a.count + j] =
            decode_at(a.wire + q * a.slot_words, a.groups, a.at + r * a.pitch + j);
    }
}

static __global__ __launch_bounds__(64) void sum_tail_kernel(const std::uint32_t* __restrict__ local,
                                                             const std::uint32_t* __restrict__ remote,
                                                             float* __restrict__ dst, std::size_t n,
                                                             std::size_t groups) {
    const std::size_t g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const std::size_t base = g * contract::kGroupElems + std::size_t{t} * 4U;
    const float l_scale = __half2float(reinterpret_cast<const __half*>(local + groups * contract::kWordsPerGroup)[g]);
    const float r_scale = __half2float(reinterpret_cast<const __half*>(remote + groups * contract::kWordsPerGroup)[g]);
    const std::uint32_t lw = local[g * contract::kWordsPerGroup + t];
    const std::uint32_t rw = remote[g * contract::kWordsPerGroup + t];
    auto add_lane = [&](unsigned shift) -> float {
        const float lv = static_cast<float>(static_cast<signed char>((lw >> shift) & 0xFFU));
        const float rv = static_cast<float>(static_cast<signed char>((rw >> shift) & 0xFFU));
        return strix::weight::scalar_float::bf16_round(l_scale * lv + r_scale * rv);
    };
    if (base + 0U < n) dst[base + 0U] = add_lane(0U);
    if (base + 1U < n) dst[base + 1U] = add_lane(8U);
    if (base + 2U < n) dst[base + 2U] = add_lane(16U);
    if (base + 3U < n) dst[base + 3U] = add_lane(24U);
}

inline unsigned blocks_for(std::size_t n) {
    return static_cast<unsigned>(std::clamp<std::size_t>((n + 255U) / 256U, 1U, 1024U));
}

inline hipError_t enqueue_pack(const float* src, std::uint32_t* dst, std::size_t n, hipStream_t s) {
    if (n == 0U) return hipSuccess;
    if (src == nullptr || dst == nullptr) return hipErrorInvalidValue;
    const std::size_t g = contract::groups(n);
    if (g > 0xFFFFFFFFU) return hipErrorInvalidValue;
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) & 15U) == 0U;
    if ((n % contract::kGroupElems) == 0U && aligned) {
        dist::pack_int8_g256<<<static_cast<unsigned>(g), 64U, 0, s>>>(src, reinterpret_cast<float*>(dst),
                                                                       static_cast<unsigned>(g));
    } else {
        pack_tail_kernel<<<static_cast<unsigned>(g), 64U, 0, s>>>(src, dst, n, g);
    }
    return hipGetLastError();
}

// [rows, hidden] packer with overflow check for R=1..8 decode/verify AllReduce partials.
inline hipError_t enqueue_pack_rows(const float* src, std::uint32_t* dst, std::uint32_t rows, std::size_t hidden,
                                    hipStream_t s) {
    if (rows == 0U || hidden == 0U) return hipSuccess;
    if (hidden > (std::numeric_limits<std::size_t>::max() / std::size_t{rows})) return hipErrorInvalidValue;
    return enqueue_pack(src, dst, contract::rows_elems(rows, hidden), s);
}

// Bounds-checked, 16B-alignment-guarded AllReduce sum over `n` elements.
// Uses dist::sum_mapped_int8_g256 (float4 vectorized store) when `n` is a multiple of 256 and `dst` is 16B aligned,
// falling back to `sum_tail_kernel` otherwise so arbitrary hidden widths or unaligned targets never overflow or fault.
inline hipError_t enqueue_sum_elems(const std::uint32_t* local, const std::uint32_t* remote, float* dst, std::size_t n,
                                    hipStream_t s) {
    if (n == 0U) return hipSuccess;
    if (local == nullptr || remote == nullptr || dst == nullptr) return hipErrorInvalidValue;
    const std::size_t g = contract::groups(n);
    if (g > 0xFFFFFFFFU) return hipErrorInvalidValue;
    const bool dst_aligned = (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U;
    if ((n % contract::kGroupElems) == 0U && dst_aligned) {
        dist::sum_mapped_int8_g256<<<static_cast<unsigned>(g), 64U, 0, s>>>(
            reinterpret_cast<const float*>(local), reinterpret_cast<const float*>(remote), dst,
            static_cast<unsigned>(g));
    } else {
        sum_tail_kernel<<<static_cast<unsigned>(g), 64U, 0, s>>>(local, remote, dst, n, g);
    }
    return hipGetLastError();
}

inline hipError_t enqueue_sum(const std::uint32_t* local, const std::uint32_t* remote, float* dst, std::size_t groups,
                              hipStream_t s) {
    if (groups == 0U) return hipSuccess;
    if (groups > 0xFFFFFFFFU) return hipErrorInvalidValue;
    return enqueue_sum_elems(local, remote, dst, groups * contract::kGroupElems, s);
}

// [rows, hidden] AllReduce sum (R=1..8 decode/verify partials).
inline hipError_t enqueue_sum_rows(const std::uint32_t* local, const std::uint32_t* remote, float* dst,
                                   std::uint32_t rows, std::size_t hidden, hipStream_t s) {
    if (rows == 0U || hidden == 0U) return hipSuccess;
    if (hidden > (std::numeric_limits<std::size_t>::max() / std::size_t{rows})) return hipErrorInvalidValue;
    return enqueue_sum_elems(local, remote, dst, contract::rows_elems(rows, hidden), s);
}

inline hipError_t enqueue_place(const PlaceArgs& a, hipStream_t s) {
    const std::size_t n = 2U * a.count * a.rows;
    if (n == 0U) return hipSuccess;
    place_kernel<256U><<<blocks_for(n), 256U, 0, s>>>(a);
    return hipGetLastError();
}

}  // namespace strix::xport::int8_g256_wire
