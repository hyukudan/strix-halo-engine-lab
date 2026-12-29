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
constexpr std::size_t workspace_elements(unsigned keys) {
    return std::size_t(keys) * 2 * width;
}

STRIX_SELECTED_HD inline _Float16 decode(std::uint8_t code, float scale) {
    return static_cast<_Float16>(weight::scalar_float::e4m3(code) * scale);
}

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
#undef STRIX_SELECTED_HD

#if defined(__HIPCC__)
namespace detail {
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

// RDNA3 WMMA needs identical K fragments in both half-waves. Fetch
// disjoint halves and exchange packed pairs without changing their bits.
__device__ __forceinline__ Fragment load_key(const _Float16 *k, unsigned parity) {
    unsigned local[4], packed[8];
    __builtin_memcpy(local, k + parity * 8, sizeof(local));
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned peer = hip_wave32_dpp::xor32<16, hip_wave32_dpp::DppExchange>(local[i]);
        packed[i] = parity ? peer : local[i];
        packed[i + 4] = parity ? local[i] : peer;
    }
    Fragment fragment;
    __builtin_memcpy(&fragment, packed, sizeof(fragment));
    return fragment;
}

// One wave per softmax head and per 16-column output fragment.
inline constexpr unsigned waves = heads, threads = waves * 32, qk_waves = tile / 16;
static_assert(waves * 16 == width && waves > qk_waves);

static __global__ __launch_bounds__(threads) void attention(
    const _Float16 *buffer, const unsigned *ids, const unsigned *counts,
    const float *q, float *out, unsigned stride, unsigned base) {
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(__gfx1151__) || !STRIX_HAS_WMMA_F16_W32)
    __builtin_trap();
#else
    __shared__ _Float16 query[heads][width], value[tile][width + 8], p[heads][tile];
    __shared__ float score[heads][tile], alpha[heads], denom[heads];
    const unsigned row = blockIdx.x, t = threadIdx.x, wave = t / 32, lane = t % 32;
    const unsigned col = lane % 16, parity = lane / 16;
    const unsigned limit = base + row + 1;
    const auto keys = attn::selected_keys(ids, counts, row, stride);
    const auto offset = std::size_t(row) * heads * width;
    for (unsigned i = t; i < heads * width; i += threads)
        query[i / width][i % width] = static_cast<_Float16>(q[offset + i]);
    Acc result = {};
    Online state;
    __syncthreads();

    for (std::size_t start = 0; start < keys.size; start += tile) {
        // Four waves compute scores. The other waves stage V in contiguous
        // half-wave strips, with one 16-half fragment per lane.
        if (wave < qk_waves) {
            const unsigned slot = wave * 16 + col;
            const unsigned id = lookup(keys, start + slot, limit);
            const auto k = buffer + std::size_t(id < limit ? id : 0) * 512;
            Acc dots = {};
#pragma unroll 4
            for (unsigned d = 0; d < width; d += 16) {
                const Fragment b = id < limit ? load_key(k + d, parity) : Fragment{};
                dots = STRIX_HIP_WMMA_F16(load(query[col] + d), b, dots);
            }
#pragma unroll
            for (unsigned e = 0; e < 8; ++e)
                score[2 * e + parity][slot] = id < limit ? dots[e] * 0.0625f : -INFINITY;
        } else {
            for (unsigned slot = (wave - qk_waves) * 2 + parity; slot < tile;
                 slot += (waves - qk_waves) * 2) {
                const unsigned id = lookup(keys, start + slot, limit);
                const unsigned d = col * 16;
                const Fragment v = id < limit ? load(buffer + std::size_t(id) * 512 + width + d)
                                              : Fragment{};
                __builtin_memcpy(value[slot] + d, &v, sizeof(v));
            }
        }
        __syncthreads();

        {
            const unsigned h = wave;
            const float a = score[h][lane], b = score[h][lane + 32];
            const float factor = state.advance(reduce<true>(fmaxf(a, b)));
            const float x = state.probability(a), y = state.probability(b);
            state.sum = state.sum * factor + reduce<false>(x + y);
            p[h][lane] = static_cast<_Float16>(x);
            p[h][lane + 32] = static_cast<_Float16>(y);
            if (!lane) {
                alpha[h] = factor;
                denom[h] = state.sum;
            }
        }
        __syncthreads();
        {
#pragma unroll
            for (unsigned e = 0; e < 8; ++e)
                result[e] *= alpha[2 * e + parity];
            const unsigned d = wave * 16 + col;
#pragma unroll 1
            for (unsigned s = 0; s < tile; s += 16) {
                Fragment v;
#pragma unroll
                for (unsigned i = 0; i < 16; ++i) v[i] = value[s + i][d];
                result = STRIX_HIP_WMMA_F16(load(p[col] + s), v, result);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned e = 0; e < 8; ++e) {
        const unsigned h = 2 * e + parity;
        const float sum = keys.size ? denom[h] : 0.0f;
        out[offset + h * width + wave * 16 + col] = sum != 0.0f ? result[e] / sum : 0.0f;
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
