#pragma once
// Shared HIP wire KV INT8/INT4 pack/unpack kernels and diagnostic digest / norm scan kernels.

#include "core/lds_barrier.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strix::hip::core::kv_pack_diag {

__device__ __forceinline__ float kv_bf16_to_f(std::uint16_t b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16U);
}
__device__ __forceinline__ std::uint16_t kv_f_to_bf16(float x) {
    const unsigned u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
}

// Planar INT8 group-256 wire pack/unpack directly on bf16 K/V buffers.
__global__ __launch_bounds__(64) void pack_kv_i8_kernel(const std::uint16_t* __restrict__ src,
                                                         std::uint8_t* __restrict__ dst,
                                                         std::size_t elems,
                                                         std::size_t scale_off) {
    const std::size_t g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const std::size_t base = g * 256U + std::size_t{t} * 4U;
    float v[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    if (base + 4U <= elems && (reinterpret_cast<std::uintptr_t>(src) & 7U) == 0U) {
        const uint2 packed = *reinterpret_cast<const uint2*>(src + base);
        v[0] = kv_bf16_to_f(static_cast<std::uint16_t>(packed.x & 0xFFFFU));
        v[1] = kv_bf16_to_f(static_cast<std::uint16_t>(packed.x >> 16U));
        v[2] = kv_bf16_to_f(static_cast<std::uint16_t>(packed.y & 0xFFFFU));
        v[3] = kv_bf16_to_f(static_cast<std::uint16_t>(packed.y >> 16U));
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (base + k < elems) v[k] = kv_bf16_to_f(src[base + k]);
    }
    float peak = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#if defined(__gfx1151__)
    __shared__ float wmax[2];
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    if ((t & 31U) == 0U) wmax[t >> 5] = peak;
    __syncthreads();
    const float gmax = fmaxf(wmax[0], wmax[1]);
#else
    __shared__ float smax[64];
    smax[t] = peak;
    __syncthreads();
    for (unsigned d = 32U; d; d >>= 1) {
        if (t < d) smax[t] = fmaxf(smax[t], smax[t + d]);
        __syncthreads();
    }
    const float gmax = smax[0];
#endif
    const __half hs = __float2half(fmaxf(gmax / 127.0F, 1.0e-12F));
    const float inv = 1.0F / __half2float(hs);
    if (base + 4U <= elems) {
        unsigned pack = 0U;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = static_cast<int>(nearbyintf(fminf(127.0F, fmaxf(-127.0F, v[k] * inv))));
            pack |= static_cast<unsigned>(static_cast<unsigned char>(static_cast<signed char>(q))) << (k * 8U);
        }
        reinterpret_cast<unsigned*>(dst)[base >> 2U] = pack;
    } else {
        for (int k = 0; k < 4; ++k) {
            if (base + k < elems) {
                const int q = static_cast<int>(nearbyintf(fminf(127.0F, fmaxf(-127.0F, v[k] * inv))));
                reinterpret_cast<signed char*>(dst)[base + k] = static_cast<signed char>(q);
            }
        }
    }
    if (t == 0U) reinterpret_cast<__half*>(dst + scale_off)[g] = hs;
}

__global__ __launch_bounds__(256) void unpack_kv_i8_kernel(const std::uint8_t* __restrict__ src,
                                                           std::uint16_t* __restrict__ dst,
                                                           std::size_t elems,
                                                           std::size_t scale_off) {
    const std::size_t idx4 = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t base = idx4 * 4U;
    if (base >= elems) return;
    const float sc = __half2float(reinterpret_cast<const __half*>(src + scale_off)[base >> 8U]);
    if (base + 4U <= elems) {
        const unsigned w = reinterpret_cast<const unsigned*>(src)[idx4];
        std::uint16_t out[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float q = static_cast<float>(static_cast<signed char>((w >> (k * 8U)) & 0xFFU));
            out[k] = kv_f_to_bf16(q * sc);
        }
        *reinterpret_cast<uint2*>(dst + base) = *reinterpret_cast<const uint2*>(out);
    } else {
        for (std::size_t k = 0; k < 4U && base + k < elems; ++k) {
            const float q = static_cast<float>(reinterpret_cast<const signed char*>(src)[base + k]);
            dst[base + k] = kv_f_to_bf16(q * sc);
        }
    }
}

// Planar INT4 group-64 wire pack/unpack directly on bf16 K/V buffers (signed [-7, 7]).
__global__ __launch_bounds__(32) void pack_kv_i4_kernel(const std::uint16_t* __restrict__ src,
                                                         std::uint8_t* __restrict__ dst,
                                                         std::size_t elems,
                                                         std::size_t scale_off) {
    const std::size_t g = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const std::size_t base = g * 64U + std::size_t{lane} * 2U;
    float v0 = 0.0F;
    float v1 = 0.0F;
    if (base + 2U <= elems && (reinterpret_cast<std::uintptr_t>(src) & 3U) == 0U) {
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(src + base);
        v0 = kv_bf16_to_f(static_cast<std::uint16_t>(packed & 0xFFFFU));
        v1 = kv_bf16_to_f(static_cast<std::uint16_t>(packed >> 16U));
    } else {
        v0 = base < elems ? kv_bf16_to_f(src[base]) : 0.0F;
        v1 = base + 1U < elems ? kv_bf16_to_f(src[base + 1U]) : 0.0F;
    }
    float peak = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    const __half hs = __float2half(fmaxf(peak / 7.0F, 1.0e-12F));
    const float inv = 1.0F / __half2float(hs);
    const int q0 = static_cast<int>(nearbyintf(fminf(7.0F, fmaxf(-7.0F, v0 * inv))));
    const int q1 = static_cast<int>(nearbyintf(fminf(7.0F, fmaxf(-7.0F, v1 * inv))));
    if (base < elems) dst[g * 32U + lane] = static_cast<std::uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    if (lane == 0U) reinterpret_cast<__half*>(dst + scale_off)[g] = hs;
}

__global__ __launch_bounds__(256) void unpack_kv_i4_kernel(const std::uint8_t* __restrict__ src,
                                                           std::uint16_t* __restrict__ dst,
                                                           std::size_t elems,
                                                           std::size_t scale_off) {
    const std::size_t pair = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t base = pair * 2U;
    if (base >= elems) return;
    const float sc = __half2float(reinterpret_cast<const __half*>(src + scale_off)[pair >> 5U]);
    const unsigned b = src[pair];
    const int q0 = static_cast<int>(static_cast<signed char>(b << 4U)) >> 4;
    const int q1 = static_cast<int>(static_cast<signed char>(b)) >> 4;
    dst[base] = kv_f_to_bf16(static_cast<float>(q0) * sc);
    if (base + 1U < elems) dst[base + 1U] = kv_f_to_bf16(static_cast<float>(q1) * sc);
}

// Deterministic pseudo-random bf16 in [-2, 2) * scale (bench inputs only).
__global__ void fill_bf16_kernel(std::uint16_t* p, std::size_t n, std::uint64_t seed, float scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    std::uint64_t z = seed + i * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    const float u = (static_cast<float>(z >> 40) / 16777216.0F) * 4.0F - 2.0F;
    p[i] = static_cast<std::uint16_t>(__float_as_uint(u * scale) >> 16);
}

// Order-free residual digest: sum over elements of splitmix64(global index * 2^16 + bits) mod 2^64 (integer adds are
// associative, so the atomic order never changes the value). Same value for the same rows on any rank / launch shape.
__device__ __forceinline__ std::uint64_t mix64(std::uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
// Combine unsigned maxima or modulo-2^64 digest sums, one atomic per
// workgroup. All lanes participate in the first reduction, even on tails.
template <class T>
__device__ __forceinline__ T scan_wave(T v) {
#pragma unroll
    for (unsigned d = 16U; d; d >>= 1U) {
        const T other = __shfl_down(v, d, 32);
        if constexpr (std::is_same_v<T, unsigned>) v = v > other ? v : other;
        else v += other;
    }
    return v;
}
template <class T>
__device__ __forceinline__ void commit_scan(T v, T* out) {
    static_assert(std::is_same_v<T, unsigned> || std::is_same_v<T, unsigned long long>);
    __shared__ T waves[8];
    const unsigned t = threadIdx.x;
    v = scan_wave(v);
    if ((t & 31U) == 0) waves[t >> 5U] = v;
    ::strix::core::lds_barrier();
    if (t < 32U) {
        v = scan_wave(t < 8U ? waves[t] : T{0});
        if (!t) {
            if constexpr (std::is_same_v<T, unsigned>) {
#if STRIX_HIP_ARCH_RDNA35
                // This flag is a hipMalloc word read only after the scan.
                // Some HIP compilers expand atomicMax to a compare/exchange
                // retry loop. Issue the non-returning device update once.
                asm volatile("global_atomic_max_u32 %0, %1, off" : : "v"(out), "v"(v) : "memory");
#else
                atomicMax(out, v);
#endif
            } else atomicAdd(out, v);
        }
    }
}

__global__ __launch_bounds__(256) void digest_kernel(const std::uint16_t* x, std::uint64_t n, std::uint64_t index0, unsigned long long* out) {
    std::uint64_t acc = 0;
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::uint64_t{gridDim.x} * blockDim.x)
        acc += mix64(((index0 + i) << 16) | x[i]);
    commit_scan(static_cast<unsigned long long>(acc), out);
}
// Max over (row, head) of ||v||_2 of a token-major [rows][56][128] bf16 buffer (row pitch kInner), fp64 sum rounded
// up to fp32, folded with an unsigned atomic max (non-negative floats order as their bits).
template <class NormScan, unsigned kHeadDim = 128>
__global__ __launch_bounds__(256) void max_norm_kernel(const std::uint16_t* v, std::uint64_t vectors, unsigned* out) {
    // Each wave reads a contiguous 256-byte head and reduces its
    // exact scaled integer squares. Redistribute the 256 results over
    // all lanes for the correctly rounded root and any wide retries.
    static_assert(kHeadDim == 128);
    __shared__ std::uint64_t partial[256];
    const unsigned t = threadIdx.x;
    const std::uint64_t first = std::uint64_t{blockIdx.x} * 256U;
#pragma unroll 1
    for (unsigned i = t / 32U; i < 256U && first + i < vectors; i += 8U) {
        const uint2 b = reinterpret_cast<const uint2*>(v + (first + i) * kHeadDim)[t % 32U];
        const unsigned mag[4] = {b.x & 0x7fffU, (b.x >> 16U) & 0x7fffU, b.y & 0x7fffU, (b.y >> 16U) & 0x7fffU};
        const unsigned high = max(max(mag[0], mag[1]), max(mag[2], mag[3]));
        const auto peak = __builtin_amdgcn_readfirstlane(static_cast<int>(scan_wave(high)));
        const auto base = NormScan::base_exponent(static_cast<unsigned>(peak));
        bool wide = false;
        unsigned long long sum = 0;
#pragma unroll
        for (unsigned d = 0; d < 4U; ++d) {
            const auto x = NormScan::units(mag[d], base, wide);
            sum += std::uint64_t{x} * x;
        }
        const auto encoded = __any(wide) ? NormScan::retry : NormScan::encode(scan_wave(sum), base);
        if (!(t % 32U)) partial[i] = encoded;
    }
    ::strix::core::lds_barrier();
    double ss = 0;
    if (first + t < vectors) {
        const auto encoded = partial[t];
        if (encoded != NormScan::retry) {
            ss = NormScan::restore(encoded);
        } else {
            // Wider exponents and all nonfinite inputs use the original
            // ascending FP64 sum. A BF16 square is exact in binary64.
            const auto* row = v + (first + t) * kHeadDim;
#pragma unroll 1
            for (unsigned d = 0; d < kHeadDim; d += 8U) {
                using Strip = unsigned __attribute__((ext_vector_type(4)));
                const Strip words = *reinterpret_cast<const Strip*>(row + d);
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) {
                    const double x = __uint_as_float(words[j] << 16);
                    const double y = __uint_as_float(words[j] & 0xffff0000U);
                    ss = __builtin_fma(x, x, ss);
                    ss = __builtin_fma(y, y, ss);
                }
            }
        }
    }
    commit_scan(__float_as_uint(__double2float_ru(sqrt(ss))), out);
}
// Max bf16 magnitude bits (& 0x7fff) of the V part of the fused QKV rows [rows][3 * 7168] (V at column 2 * 7168):
// as unsigned, NaN > Inf > every finite magnitude, so one atomic max keeps a non-finite value visible.
template <unsigned kInner = 7168>
__global__ __launch_bounds__(256) void max_abs_v_kernel(const std::uint16_t* qkv, std::uint64_t rows, unsigned* out) {
    unsigned m = 0;
    // Whole CTA rows, with no division/modulo in the vector walk.
    static_assert(kInner % (256U * 4U) == 0);
    for (std::uint64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const auto* v = reinterpret_cast<const uint2*>(qkv + (3U * r + 2U) * kInner);
#pragma unroll
        for (unsigned c = 0; c < kInner / 4U; c += 256U) {
            const uint2 b = v[c + threadIdx.x];
            m = max(m, b.x & 0x7fffU);
            m = max(m, (b.x >> 16U) & 0x7fffU);
            m = max(m, b.y & 0x7fffU);
            m = max(m, (b.y >> 16U) & 0x7fffU);
        }
    }
    commit_scan(m, out);
}

// Order-free digest of LUT lists: sum over lists l (global list id = list0 + l, x 2 + key block) and positions e of
// mix64(mix64(id) + e * golden + entry): a rank's lists add to the other rank's into the 1-node value.
__global__ __launch_bounds__(256) void lut_digest_kernel(const std::int32_t* entries, const std::uint32_t* offsets, std::uint32_t lists, std::uint64_t list0, unsigned kb,
    unsigned long long* out) {
    std::uint64_t acc = 0;
    for (std::uint32_t l = blockIdx.x * blockDim.x + threadIdx.x; l < lists; l += gridDim.x * blockDim.x) {
        const std::uint64_t id = mix64((list0 + l) * 2U + kb);
        for (std::uint32_t e = offsets[l]; e < offsets[l + 1U]; ++e)
            acc += mix64(id + std::uint64_t{e - offsets[l]} * 0x9e3779b97f4a7c15ULL + static_cast<std::uint32_t>(entries[e]));
    }
    commit_scan(static_cast<unsigned long long>(acc), out);
}

}  // namespace strix::hip::core::kv_pack_diag
