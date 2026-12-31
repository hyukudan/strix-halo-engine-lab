#pragma once

#if defined(__HIPCC__) || defined(__HIP__)
#include "strix/env_flags.hpp"
#include "strix/decode_weight_sweep.hpp"
#include <cstdint>
#include <hip/hip_runtime.h>
#endif

namespace strix::core {

// Switch the cache policy on an aligned immutable weight read.
template <class T>
__device__ __forceinline__ T streaming_weight_load(const T* p, bool streaming) {
#if defined(__HIPCC__)
    if (!streaming) return *p;
    // Keep LLVM from merging the two loads and discarding the temporal hint.
    asm volatile("" ::: "memory");
    const T value = __builtin_nontemporal_load(p);
    asm volatile("" ::: "memory");
    return value;
#else
    return streaming ? __ldcs(p) : *p;
#endif
}

#if defined(__HIPCC__) || defined(__HIP__)

// Shared opt-out gate for read-once non-temporal MALL weight streaming on gfx1151.
// Default ON (EXACT: cache-policy hint only, identical bits). Set STRIX_HIP_MALL_STREAM_WEIGHTS=0 for A/B.
inline bool mall_stream_weights_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_HIP_MALL_STREAM_WEIGHTS", true, strix::EnvFlagMatch::exact);
    return enabled;
}

// Compile-time non-temporal scalar/vector loads for read-once weight sweeps: no compiler barrier
// so LLVM can freely schedule and coalesce loads while emitting slc/nt cache-policy hints.
template <bool Streaming, class T>
__device__ __forceinline__ T load_weight(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Streaming) return __builtin_nontemporal_load(p);
#endif
    return *p;
}

template <bool Streaming, unsigned Align = 4U>
__device__ __forceinline__ std::uint32_t load_weight_u32(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Streaming) {
        if constexpr (Align >= 4U) {
            using Word = std::uint32_t __attribute__((aligned(4), may_alias));
            return __builtin_nontemporal_load(reinterpret_cast<const Word*>(p));
        } else {
            using Word = std::uint32_t __attribute__((aligned(1), may_alias));
            return __builtin_nontemporal_load(reinterpret_cast<const Word*>(p));
        }
    }
#endif
    std::uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// gfx1151: one wave32 per aligned 128-byte line. All threads participate.
// The caller supplies dword-aligned storage and synchronizes before consumption.
template <unsigned Words>
__device__ __forceinline__ void stage_wave32_weight_tile(const std::uint32_t* src, std::uint32_t* dst) {
    const auto lines = decode::whole_lines(static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(src) / 4U),
                                           Words, 32U);
    for (unsigned i = lines.begin + threadIdx.x; i < lines.end; i += blockDim.x)
        dst[i] = load_weight_u32<true>(src + i);
    if (threadIdx.x < lines.begin) dst[threadIdx.x] = load_weight_u32<false>(src + threadIdx.x);
    const unsigned tail = lines.end + threadIdx.x;
    if (tail < Words) dst[tail] = load_weight_u32<false>(src + tail);
}

template <bool Streaming, unsigned Align = 4U>
__device__ __forceinline__ uint2 load_weight_u32x2(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Streaming) {
        if constexpr (Align >= 8U) {
            using Words = std::uint32_t __attribute__((ext_vector_type(2), aligned(8), may_alias));
            const auto v = __builtin_nontemporal_load(reinterpret_cast<const Words*>(p));
            return make_uint2(v[0], v[1]);
        } else if constexpr (Align >= 4U) {
            using Words = std::uint32_t __attribute__((ext_vector_type(2), aligned(4), may_alias));
            const auto v = __builtin_nontemporal_load(reinterpret_cast<const Words*>(p));
            return make_uint2(v[0], v[1]);
        } else {
            using Words = std::uint32_t __attribute__((ext_vector_type(2), aligned(1), may_alias));
            const auto v = __builtin_nontemporal_load(reinterpret_cast<const Words*>(p));
            return make_uint2(v[0], v[1]);
        }
    }
#endif
    uint2 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

template <bool Streaming, unsigned Align = 1U>
__device__ __forceinline__ uint4 load_weight_u32x4(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Streaming) {
        if constexpr (Align >= 16U) {
            using Words = std::uint32_t __attribute__((ext_vector_type(4), aligned(16), may_alias));
            const auto v = __builtin_nontemporal_load(reinterpret_cast<const Words*>(p));
            return make_uint4(v[0], v[1], v[2], v[3]);
        } else if constexpr (Align >= 4U) {
            using Words = std::uint32_t __attribute__((ext_vector_type(4), aligned(4), may_alias));
            const auto v = __builtin_nontemporal_load(reinterpret_cast<const Words*>(p));
            return make_uint4(v[0], v[1], v[2], v[3]);
        } else {
            using Words = std::uint32_t __attribute__((ext_vector_type(4), aligned(1), may_alias));
            const auto v = __builtin_nontemporal_load(reinterpret_cast<const Words*>(p));
            return make_uint4(v[0], v[1], v[2], v[3]);
        }
    }
#endif
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

#endif

}  // namespace strix::core
