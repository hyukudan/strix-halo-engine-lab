#pragma once

#include <cmath>
#include <cstddef>
#include "strix/attn/selected_keys.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#if defined(__HIPCC__)
#include "strix/hip/arch.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip_wave32_dpp.hpp"
#define STRIX_SELECTED_HD __host__ __device__
#else
#define STRIX_SELECTED_HD
#endif

namespace strix::hip::core::selected_pf {

// FAST candidate. Q and output [rows,16,256], absolute IDs [rows,stride].
// Finite inputs with representable half operands. Empty intersections return zero.
inline constexpr unsigned tile = 64, width = 256, heads = 16;
constexpr bool admits(unsigned local_heads, unsigned kv_heads, unsigned head_dim) noexcept {
    return kv_heads == 1U && head_dim == width && local_heads == heads;
}
constexpr std::size_t workspace_elements(unsigned keys) {
    return std::size_t(keys) * 2 * width;
}

#if defined(__HIPCC__) || defined(__FLT16_MAX__)
STRIX_SELECTED_HD inline _Float16 decode(std::uint8_t code, float scale) {
    return static_cast<_Float16>(weight::scalar_float::e4m3(code) * scale);
}
#endif

STRIX_SELECTED_HD inline unsigned lookup(attn::SelectedKeys keys, std::size_t index, unsigned limit) {
    return index < keys.size && keys.ids[index] < limit ? keys.ids[index] : limit;
}

struct Online {
    float maximum = -INFINITY;
    float sum = 0;

    STRIX_SELECTED_HD float advance(float peak) {
        const float old = maximum;
        maximum = fmaxf(old, peak);
        return old == -INFINITY ? 0.0f : expf(old - maximum);
    }
    STRIX_SELECTED_HD float probability(float score) const {
        return score == -INFINITY ? 0.0f : expf(score - maximum);
    }
};

// Rotate aligned eight-half groups across the 32 LDS banks. Fold in
// dimension bit 4 so the two staging lanes per key use different banks.
STRIX_SELECTED_HD constexpr unsigned value_index(unsigned d, unsigned key) {
    return d * tile + (key ^ (((d & 7U) ^ ((d & 16U) >> 2)) * 8));
}
// Spread consecutive eight-dimension producer lanes as well as PV columns.
STRIX_SELECTED_HD constexpr unsigned packed_index(unsigned d, unsigned key) {
    return d * tile + (key ^ (((d ^ (d >> 3)) & 7U) * 8));
}
#undef STRIX_SELECTED_HD

#ifndef STRIX_DSA_SELECTED_PF_SWIZZLE
#define STRIX_DSA_SELECTED_PF_SWIZZLE 0
#endif

#ifndef STRIX_DSA_SELECTED_PF_SWIZZLE_8W
#define STRIX_DSA_SELECTED_PF_SWIZZLE_8W 0
#endif

#if defined(__HIPCC__)
namespace detail {
constexpr unsigned splits = STRIX_DSA_SELECTED_PF_SWIZZLE_8W ? 2 : 1;
constexpr unsigned threads = 128 * splits, columns = 4 / splits;
using Fragment = _Float16 __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));

static __global__ void unpack(const std::uint8_t *kv, const float *scales, _Float16 *buffer) {
    const std::size_t i = std::size_t(blockIdx.x) * 512 + threadIdx.x;
    buffer[i] = decode(kv[i], scales[i / 128]);
    buffer[i + width] = decode(kv[i + width], scales[(i + width) / 128]);
}

template<bool Max, unsigned Step = 1>
__device__ __forceinline__ float reduce(float x) {
    const float y = hip_wave32_dpp::xor32<Step, hip_wave32_dpp::DppExchange>(x);
    const float z = Max ? fmaxf(x, y) : x + y;
    if constexpr (Step < 16) return reduce<Max, Step * 2>(z);
    return z;
}

__device__ __forceinline__ Fragment load(const _Float16 *p) {
    Fragment x;
    __builtin_memcpy(&x, p, sizeof(x));
    return x;
}

#if STRIX_DSA_SELECTED_PF_SWIZZLE_8W
// Two int4-sized reads per wave. memcpy also handles rows with odd strides.
struct TileIds {
    using Quad = unsigned __attribute__((ext_vector_type(4)));
    unsigned k;
    Quad v[2];

    __device__ __forceinline__ void fetch(attn::SelectedKeys keys, std::size_t start,
                                          unsigned slot, unsigned wave, unsigned limit) {
        k = lookup(keys, start + slot, limit);
        const auto first = start + wave * 8;
        if (first + 8 <= keys.size) {
            __builtin_memcpy(v, keys.ids + first, sizeof(v));
        } else {
            // Only a partial wave needs bounded scalar reads. Never read past count.
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                v[i / 4][i % 4] = first + i < keys.size ? keys.ids[first + i] : 0;
        }
    }
};

struct Prefetch {
    using Pack = _Float16 __attribute__((ext_vector_type(8)));
    Fragment k[4];
    Pack v[8];

    __device__ __forceinline__ void fetch_k(const _Float16 *buffer, unsigned id, unsigned limit,
                                            unsigned parity, unsigned wave) {
        // Invalid slots read finite row zero. Their score stays masked to -inf.
        const auto src = buffer + std::size_t(id < limit ? id : 0) * 512;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            k[i] = load(src + (wave & 1) * 128 + i * 32 + parity * 16);
    }

    __device__ __forceinline__ void fetch_v(const _Float16 *buffer, const TileIds &ids,
                                            unsigned limit, unsigned lane) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned id = ids.v[i / 4][i % 4];
            const auto src = buffer + std::size_t(id < limit ? id : 0) * 512;
            __builtin_memcpy(&v[i], src + width + lane * 8, 16);
        }
    }

    __device__ __forceinline__ void publish(_Float16 *values, unsigned wave, unsigned lane) const {
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
            Pack row;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) row[i] = v[i][r];
            __builtin_memcpy(values + packed_index(lane * 8 + r, wave * 8), &row, 16);
        }
    }
};
#elif STRIX_DSA_SELECTED_PF_SWIZZLE
struct Prefetch {
    Fragment k[8], v[8];

    __device__ __forceinline__ void fetch(const _Float16 *buffer, unsigned id, unsigned limit,
                                          unsigned parity) {
        if (id >= limit) {
            *this = {};
            return;
        }
        const auto src = buffer + std::size_t(id) * 512 + parity * 16;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            k[i] = load(src + i * 32);
            v[i] = load(src + width + i * 32);
        }
    }
};
#endif

#if STRIX_DSA_SELECTED_PF_SWIZZLE_8W
// Three 8-wave groups per WGP need six waves per SIMD. A VGPR cap alone
// can still leave the kernel descriptor padded past that occupancy tier.
__attribute__((amdgpu_waves_per_eu(6)))
#endif
static __global__ __launch_bounds__(threads) void attention(
    const _Float16 *buffer, const unsigned *ids, const unsigned *counts,
    const float *q, float *out, unsigned stride, unsigned base) {
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(__gfx1151__) || !STRIX_HAS_WMMA_F16_W32)
    __builtin_trap();
#else
#if STRIX_DSA_SELECTED_PF_SWIZZLE || STRIX_DSA_SELECTED_PF_SWIZZLE_8W
    __shared__ _Float16 query[heads][width], p[heads][tile];
    __shared__ float alpha[heads], denom[heads];
    union alignas(16) Storage {
        float scores[splits][heads][tile];
        _Float16 values[width * tile];
    };
    __shared__ Storage storage;
    auto &score = storage.scores[(threadIdx.x / 32) % splits];
#else
    __shared__ _Float16 query[heads][width], value[tile][width + 8], p[heads][tile];
    __shared__ float score[heads][tile], alpha[heads], denom[heads];
#endif
    const unsigned row = blockIdx.x, t = threadIdx.x, wave = t / 32, lane = t % 32;
    const unsigned col = lane % 16, parity = lane / 16, slot = wave / splits * 16 + col;
    const unsigned limit = base + row + 1;
    const auto keys = attn::selected_keys(ids, counts, row, stride);
    const auto offset = std::size_t(row) * heads * width;
    for (unsigned i = t; i < heads * width; i += threads)
        query[i / width][i % width] = static_cast<_Float16>(q[offset + i]);
    Acc result[columns] = {};
    Online state[columns];
#if !STRIX_DSA_SELECTED_PF_SWIZZLE_8W
    unsigned id = lookup(keys, slot, limit);
#endif
#if STRIX_DSA_SELECTED_PF_SWIZZLE || STRIX_DSA_SELECTED_PF_SWIZZLE_8W
    Prefetch stage;
#if STRIX_DSA_SELECTED_PF_SWIZZLE_8W
    TileIds current, next;
    current.fetch(keys, 0, slot, wave, limit);
    next.fetch(keys, tile, slot, wave, limit);
    unsigned id = current.k;
    stage.fetch_k(buffer, id, limit, parity, wave);
    stage.fetch_v(buffer, current, limit, lane);
#else
    unsigned next = lookup(keys, tile + slot, limit);
    stage.fetch(buffer, id, limit, parity);
#endif
#else
    Fragment first = id < limit ? load(buffer + std::size_t(id) * 512) : Fragment{};
#endif
    __syncthreads();

    for (std::size_t start = 0; start < keys.size; start += tile) {
        // One or two waves cover 16 keys against all heads. Mask before addressing KV.
        Acc dots = {};
#if STRIX_DSA_SELECTED_PF_SWIZZLE || STRIX_DSA_SELECTED_PF_SWIZZLE_8W
#pragma unroll
        for (unsigned i = 0; i < 8 / splits; ++i) {
            // Limit hoisting of query fragments while K and V are live.
            asm volatile("" ::: "memory");

            // Paired lanes hold alternating K fragments. Restore WMMA order.
            using Words = unsigned __attribute__((ext_vector_type(8)));
            const Words local = __builtin_bit_cast(Words, stage.k[i]);
            Words remote;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                remote[j] = hip_wave32_dpp::xor32<16, hip_wave32_dpp::DppExchange>(local[j]);
            const Fragment peer = __builtin_bit_cast(Fragment, remote);
            const Fragment lo = parity ? peer : stage.k[i];
            const Fragment hi = parity ? stage.k[i] : peer;
            const unsigned d = (wave % splits) * 128 + i * 32;
            dots = STRIX_HIP_WMMA_F16(load(query[col] + d), lo, dots);
            dots = STRIX_HIP_WMMA_F16(load(query[col] + d + 16), hi, dots);
        }
#else
        const auto k = buffer + std::size_t(id < limit ? id : 0) * 512;
#pragma unroll 4
        for (unsigned d = 0; d < width; d += 16) {
            const Fragment b = d == 0 ? first : load(k + d);
            dots = STRIX_HIP_WMMA_F16(load(query[col] + d), b, dots);
        }
#endif
#pragma unroll
        for (unsigned e = 0; e < 8; ++e)
            score[2 * e + parity][slot] = id < limit ? dots[e] * 0.0625f : -INFINITY;

#if STRIX_DSA_SELECTED_PF_SWIZZLE_8W
        id = next.k;
        const bool more = start + tile < keys.size;
        if (more) stage.fetch_k(buffer, id, limit, parity, wave);
        current = next;
#elif STRIX_DSA_SELECTED_PF_SWIZZLE
        id = next;
        next = lookup(keys, start + 2 * tile + slot, limit);
#else
        // Two lanes per key stage V. Prefetch the next K fragment across softmax/PV.
#pragma unroll
        for (unsigned d = 0; d < width; d += 32) {
            const unsigned j = d + parity * 16;
            const Fragment v = id < limit ? load(k + width + j) : Fragment{};
            __builtin_memcpy(value[slot] + j, &v, sizeof(v));
        }
        id = lookup(keys, start + tile + slot, limit);
        first = id < limit ? load(buffer + std::size_t(id) * 512) : Fragment{};
#endif
        __syncthreads();

#pragma unroll
        for (unsigned i = 0; i < columns; ++i) {
            const unsigned h = wave * columns + i;
#if STRIX_DSA_SELECTED_PF_SWIZZLE_8W
            // Both partials are scaled by 1/16. Masked pairs sum to -inf.
            const auto &parts = storage.scores;
            const float a = parts[0][h][lane] + parts[1][h][lane];
            const float b = parts[0][h][lane + 32] + parts[1][h][lane + 32];
#else
            const float a = score[h][lane], b = score[h][lane + 32];
#endif
            const float factor = state[i].advance(reduce<true>(fmaxf(a, b)));
            const float x = state[i].probability(a), y = state[i].probability(b);
            state[i].sum = state[i].sum * factor + reduce<false>(x + y);
            p[h][lane] = static_cast<_Float16>(x);
            p[h][lane + 32] = static_cast<_Float16>(y);
            if (!lane) {
                alpha[h] = factor;
                denom[h] = state[i].sum;
            }
        }
        __syncthreads();
#if STRIX_DSA_SELECTED_PF_SWIZZLE_8W
        stage.publish(storage.values, wave, lane);
        __syncthreads();
        if (more) stage.fetch_v(buffer, current, limit, lane);
        // Consume this set of V IDs before fetching the next set across PV.
        next.fetch(keys, start + 2 * tile, slot, wave, limit);
#elif STRIX_DSA_SELECTED_PF_SWIZZLE
        // All score readers have finished. Publish V before any wave starts PV.
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
#pragma unroll
            for (unsigned r = 0; r < 16; ++r)
                storage.values[value_index(i * 32 + parity * 16 + r, slot)] = stage.v[i][r];
        }
        __syncthreads();
        // Issue after the barrier so VMEM can overlap this tile's PV.
        stage.fetch(buffer, id, limit, parity);
#endif
#pragma unroll
        for (unsigned j = 0; j < columns; ++j) {
#pragma unroll
            for (unsigned e = 0; e < 8; ++e)
                result[j][e] *= alpha[2 * e + parity];
        }
        // Reuse each probability fragment across the independent PV
        // accumulators. Keep the key order within each accumulator unchanged.
#pragma unroll 1
        for (unsigned s = 0; s < tile; s += 16) {
            const Fragment prob = load(p[col] + s);
#pragma unroll
            for (unsigned j = 0; j < columns; ++j) {
                const unsigned d = wave * columns * 16 + j * 16 + col;
#if STRIX_DSA_SELECTED_PF_SWIZZLE || STRIX_DSA_SELECTED_PF_SWIZZLE_8W
                Fragment v;
#pragma unroll
                for (unsigned i = 0; i < 16; i += 8)
                    __builtin_memcpy(reinterpret_cast<_Float16 *>(&v) + i,
                                     storage.values + (splits == 2 ? packed_index(d, s + i)
                                                                   : value_index(d, s + i)), 16);
#else
                Fragment v;
#pragma unroll
                for (unsigned i = 0; i < 16; ++i) v[i] = value[s + i][d];
#endif
                result[j] = STRIX_HIP_WMMA_F16(prob, v, result[j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned e = 0; e < 8; ++e) {
        const unsigned h = 2 * e + parity;
        const float sum = keys.size ? denom[h] : 0.0f;
#pragma unroll
        for (unsigned j = 0; j < columns; ++j)
            out[offset + h * width + wave * columns * 16 + j * 16 + col] =
                sum != 0.0f ? result[j][e] / sum : 0.0f;
    }
#endif
}
} // namespace detail

// Caller admits a gfx1151 wave32 image and supplies nonaliasing storage.
// One call per layer/chunk. KV [base+rows,2,256], scales [base+rows,2,2].
inline hipError_t enqueue(arch::Target target, const std::uint8_t *kv, const float *scales, _Float16 *buffer,
                          std::size_t capacity, const unsigned *ids, const unsigned *counts,
                          const float *q, float *out, unsigned base, unsigned rows,
                          unsigned stride, hipStream_t stream) {
    if (target != arch::Target::Gfx1151) return hipErrorInvalidDeviceFunction;
    if (!rows || !kv || !scales || !buffer || !ids || !q || !out ||
        rows > 0x7fffffffU || base > 0x7fffffffU - rows ||
        capacity < workspace_elements(base + rows)) return hipErrorInvalidValue;
    detail::unpack<<<base + rows, 256, 0, stream>>>(kv, scales, buffer);
    const auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    detail::attention<<<rows, detail::threads, 0, stream>>>(buffer, ids, counts, q, out, stride, base);
    return hipGetLastError();
}
#endif
} // namespace strix::hip::core::selected_pf
