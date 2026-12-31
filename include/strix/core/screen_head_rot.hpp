#pragma once

#include "strix/env_flags.hpp"
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

// Statistical exclusion only. The spherical residual model is not an EXACT certificate.
namespace strix::core::screen_head_rot {
inline constexpr unsigned width = 3072, rows = 262144, limit = 65536;
inline constexpr unsigned tile = 256, shards = rows / 1024;
inline constexpr unsigned waves = tile / 32, partials = limit / waves;
static_assert(partials * waves == limit && rows % limit == 0 && shards <= partials);
inline constexpr unsigned default_prefix = 2048U;
inline constexpr float damping = 0.3f;

// Canonical ROT prefix width shared by all model bindings and capability resolution.
// Matches Nano (3072 -> 2048), Qwen3.5 (5120 -> 2048), and Flash (5632 -> 2048).
// For narrower hidden widths (<= 2048), falls back to the largest 32-aligned two-thirds prefix < width.
[[nodiscard]] constexpr unsigned default_prefix_bits(unsigned w) noexcept {
    if (w < 64U || (w % 32U) != 0U) return 0U;
    if (w > default_prefix) return default_prefix;
    const unsigned two_thirds = ((w * 2U) / 3U) & ~31U;
    if (two_thirds == 0U) return 32U;
    return two_thirds >= w ? w - 32U : two_thirds;
}

// Host-callable constexpr shape admission matching Config<Width, Rows, Prefix> and TiledIu4Head<Width, Rows>.
[[nodiscard]] constexpr bool admits_tiled_iu4_shape(unsigned w, unsigned r, unsigned prefix_bits = 0U) noexcept {
    if (w < 64U || (w % 64U) != 0U) return false;
    const unsigned words = w / 32U;
    if (words > tile) return false;
    if (r == 0U || (r % 16U) != 0U) return false;
    if (r > 0xffffffffU / words) return false;
    const unsigned pb = prefix_bits != 0U ? prefix_bits : default_prefix_bits(w);
    if (pb == 0U || pb >= w || (pb % 32U) != 0U) return false;
    const unsigned probes = (r + 1023U) / 1024U;
    return probes <= partials;
}

template<unsigned Width = width, unsigned Rows = rows, unsigned PrefixBits = default_prefix>
struct Config {
    static_assert(Width >= 64 && Width % 32 == 0);
    static_assert(PrefixBits && PrefixBits < Width && PrefixBits % 32 == 0);
    static constexpr unsigned words = Width / 32;
    static_assert(Rows && Rows <= 0xffffffffU / words);
    static constexpr unsigned columns = Width, size = Rows, prefix = PrefixBits;
    static constexpr unsigned blocks = (Rows + tile - 1) / tile;
    static constexpr unsigned probes = (Rows + 1023) / 1024;
    static_assert(probes <= partials);
};

inline unsigned configured_prefix() {
    const auto bits = envcfg::number("STRIX_NANO_SCREEN_HEAD_ROT_PREFIX", 2048U, 1536U, 2048U);
    if (bits != 1536 && bits != 2048)
        throw std::invalid_argument("STRIX_NANO_SCREEN_HEAD_ROT_PREFIX expects 1536 or 2048");
    return bits;
}

inline float configured_sigma() {
    return static_cast<float>(envcfg::number("STRIX_NANO_SCREEN_HEAD_ROT_SIGMA", 8.33L, 8.33L, 9.42L));
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROT_HD __host__ __device__
#else
#define STRIX_ROT_HD
#endif

// Packed partials feed one batched final reduction.
struct Row {
    const float *hidden;
    float *values;
    unsigned *ids;
};
template<unsigned Width = width>
inline Row row_at(unsigned i, const float *hidden, float *values, unsigned *ids) {
    return {hidden + i * Width, values + i * partials, ids + i * partials};
}

struct Winner { float score; unsigned id; };
STRIX_ROT_HD constexpr Winner best(Winner a, Winner b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

STRIX_ROT_HD constexpr unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

// Each block is orthonormal. Transposing streams between rounds
// prevents the prefix from ignoring a fixed block of the original coordinates.
template<unsigned Width = width, class Barrier>
STRIX_ROT_HD inline void rotate(float *v, float *tmp, unsigned lane, unsigned stride, Barrier sync) {
    // Largest power-of-two divisor gives equal Hadamard blocks (3 x 1024 for Nano).
    constexpr unsigned span = Width & (0U - Width);
    const float scale = 1.f / sqrtf(float(span));
    for (unsigned round = 0; round < 2; ++round) {
        float *src = round ? tmp : v;
        float *dst = round ? v : tmp;
        for (unsigned i = lane; i < Width; i += stride)
            dst[i] = src[(i % span) * (Width / span) + i / span] *
                     ((mix(i + round * Width + 17U) & 1U) ? -scale : scale);
        sync();
        for (unsigned h = 1; h < span; h *= 2) {
            for (unsigned j = lane; j < Width / 2; j += stride) {
                const unsigned i = j + (j & ~(h - 1U));
                const float a = dst[i], b = dst[i + h];
                dst[i] = a + b;
                dst[i + h] = a - b;
            }
            sync();
        }
    }
}

struct Envelope {
    float a, b;
    template<unsigned Width = width>
    STRIX_ROT_HD float allowance(float norm, float step, float sigma) const {
        const float t = a * norm;
        return sigma * sqrtf(t * t / (Width - 1) + step * step * (a*a + b*b) * 0.25f)
               + 2e-5f * b * norm;
    }
};

// f = ||v||? / <c,v> makes fc-v orthogonal to v. b = ||v||/f.
STRIX_ROT_HD inline Envelope residual(float norm2, float l1, unsigned n) {
    const float b = l1 / sqrtf(norm2);
    return {sqrtf(fmaxf(0.f, float(n) - b*b)), b};
}

// The two spans can be equally wide. Only the dense scan is tiled.
template<unsigned Bits, unsigned Width = width, unsigned Rows = rows>
struct Split : Config<Width, Rows, Bits> {
    static constexpr unsigned first = Bits / 32, last = (Width - Bits) / 32;
    STRIX_ROT_HD static constexpr unsigned scan_offset(unsigned r, unsigned word) {
        const unsigned base = r / tile * tile;
        const unsigned stride = Rows - base < tile ? Rows - base : tile;
        return base * first + word * stride + r % tile;
    }
    STRIX_ROT_HD static constexpr unsigned tail_offset(unsigned r, unsigned word) {
        return Rows * first + r * last + word;
    }
};

STRIX_ROT_HD inline int quantize(float x, float step, unsigned seed) {
    const float u = float(mix(seed) >> 8) * 0x1p-24f;
    return int(floorf(fmaxf(-15.f, fminf(15.f, x / step)) + u));
}

STRIX_ROT_HD constexpr int plane_weight(unsigned p) {
    return p == 4 ? -16 : 1 << p;
}

template<class C>
struct QueryFor {
    unsigned planes[C::words][5];
    float step, add[2];
    int bias[2];
};

using Query = QueryFor<Config<>>;

inline constexpr unsigned max_batch = 8;

// Each lane owns a contiguous range of bitmap words, in vocabulary order.
template<class C>
struct OrderedLayout {
    static constexpr unsigned words = (C::size + 31U) / 32U;
    static constexpr unsigned span = (words + tile - 1U) / tile;
    STRIX_ROT_HD static constexpr unsigned begin(unsigned lane) {
        return lane * span < words ? lane * span : words;
    }

    STRIX_ROT_HD static unsigned emit(unsigned word, unsigned mask, unsigned *ids, unsigned pos) {
        for (; mask; mask &= mask - 1U) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const unsigned bit = static_cast<unsigned>(__ffs(static_cast<int>(mask)) - 1);
#else
            const unsigned bit = static_cast<unsigned>(std::countr_zero(mask));
#endif
            ids[pos++] = word * 32U + bit;
        }
        return pos;
    }
};

// All accumulators consume the same tiled sign word before advancing.
template<unsigned Bits, unsigned N, class C>
STRIX_ROT_HD inline void prefix_upper(const unsigned *bits, unsigned r, float scale,
                                       const QueryFor<C> *queries, float (&upper)[N]) {
    static_assert(N >= 1 && N <= max_batch);
    int sum[N]{};
    if constexpr (N <= 4) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 4
#endif
        for (unsigned j = 0; j < Split<Bits, C::columns, C::size>::first; ++j) {
            const unsigned sign = bits[Split<Bits, C::columns, C::size>::scan_offset(r,j)];
            for (unsigned m = 0; m < N; ++m) {
                for (unsigned p = 0; p < 5; ++p) {
                    const unsigned mask = sign & queries[m].planes[j][p];
#if defined(__HIP_DEVICE_COMPILE__)
                    const int count = __builtin_popcount(mask);
#elif defined(__CUDA_ARCH__)
                    const int count = __popc(mask);
#else
                    const int count = std::popcount(mask);
#endif
                    sum[m] += plane_weight(p) * count;
                }
            }
        }
    } else {
        // Keep N=1..4 codegen unchanged above. For N=5..8, scan each sign word once
        // from HBM (64 MiB single pass) with unroll=1 on j and chunked m=4 groups to
        // bound VGPR/SGPR pressure and preserve 0 B/thread scratch.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
        for (unsigned j = 0; j < Split<Bits, C::columns, C::size>::first; ++j) {
            const unsigned sign = bits[Split<Bits, C::columns, C::size>::scan_offset(r,j)];
            for (unsigned base = 0; base < N; base += 4) {
                const unsigned end = base + 4 < N ? base + 4 : N;
                for (unsigned m = base; m < end; ++m) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                    for (unsigned p = 0; p < 5; ++p) {
                        const unsigned mask = sign & queries[m].planes[j][p];
#if defined(__HIP_DEVICE_COMPILE__)
                        const int count = __builtin_popcount(mask);
#elif defined(__CUDA_ARCH__)
                        const int count = __popc(mask);
#else
                        const int count = std::popcount(mask);
#endif
                        sum[m] += plane_weight(p) * count;
                    }
                }
            }
        }
    }
    for (unsigned m = 0; m < N; ++m) {
        const auto &q = queries[m];
        const float dot = float(2 * sum[m] - q.bias[0]) * q.step;
        upper[m] = scale * (dot + q.add[0]);
    }
}

STRIX_ROT_HD constexpr bool fallback(unsigned count, bool invalid = false) {
    return invalid || count > limit;
}

// Tiled IU4 g64 layout ([K/16][N/16][n%16][(k%16)/2], two's-complement signed nibbles,
// followed by FP16 scales [N][K/64] at packed_bytes = N * (K / 2)).
STRIX_ROT_HD constexpr std::size_t tiled_iu4_byte_offset(unsigned row, unsigned col, unsigned num_rows) {
    return ((std::size_t(col / 16U) * (num_rows / 16U) + (row / 16U)) * 16U +
            (row % 16U)) * 8U + ((col % 16U) / 2U);
}

STRIX_ROT_HD constexpr int tiled_iu4_nibble(std::uint8_t byte, unsigned col) {
    const unsigned nib = (unsigned(byte) >> ((col & 1U) * 4U)) & 15U;
    return int(nib ^ 8U) - 8;
}

STRIX_ROT_HD inline float f16_bits_to_f32(std::uint16_t bits) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
#elif defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(bits));
#else
    const std::uint32_t sign = (std::uint32_t(bits) & 0x8000U) << 16U;
    const std::uint32_t exp16 = (std::uint32_t(bits) >> 10U) & 0x1FU;
    const std::uint32_t mant16 = std::uint32_t(bits) & 0x03FFU;
    std::uint32_t f32 = 0U;
    if (exp16 == 0U) {
        if (mant16 == 0U) {
            f32 = sign;
        } else {
            std::uint32_t m = mant16, e = 113U;
            while ((m & 0x0400U) == 0U) {
                m <<= 1U;
                --e;
            }
            f32 = sign | (e << 23U) | ((m & 0x03FFU) << 13U);
        }
    } else if (exp16 == 31U) {
        f32 = sign | (mant16 == 0U ? 0x7F800000U : (0x7FC00000U | (mant16 << 13U)));
    } else {
        f32 = sign | ((exp16 + 112U) << 23U) | (mant16 << 13U);
    }
    return std::bit_cast<float>(f32);
#endif
}

// Matches dense_linear_iu4::to_f16_value (saturated IEEE binary16 RNE, NaN propagated)
// widened back to FP32 so TiledIu4Head::score matches the normal IU4 head's activation arithmetic.
STRIX_ROT_HD inline float round_f16_act(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float clamped = v != v ? v : fminf(65504.0F, fmaxf(-65504.0F, v));
    return static_cast<float>(static_cast<_Float16>(clamped));
#elif defined(__CUDA_ARCH__)
    const float clamped = v != v ? v : fminf(65504.0F, fmaxf(-65504.0F, v));
    return __half2float(__float2half_rn(clamped));
#else
    if (v != v) return v;
    const float clamped = v > 65504.0F ? 65504.0F : (v < -65504.0F ? -65504.0F : v);
    const std::uint32_t x = std::bit_cast<std::uint32_t>(clamped);
    const std::uint32_t sign = (x >> 16U) & 0x8000U;
    const std::uint32_t exp32 = (x >> 23U) & 0xFFU;
    const std::uint32_t mant32 = x & 0x007FFFFFU;
    const int exp = int(exp32) - 112;
    std::uint16_t h = 0U;
    if (exp <= 0) {
        if (exp < -10) {
            h = static_cast<std::uint16_t>(sign);
        } else {
            const std::uint32_t full = mant32 | 0x00800000U;
            const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
            std::uint32_t half = full >> shift;
            const std::uint32_t rem = full & ((1U << shift) - 1U);
            const std::uint32_t mid = 1U << (shift - 1U);
            if (rem > mid || (rem == mid && (half & 1U) != 0U)) ++half;
            h = static_cast<std::uint16_t>(sign | half);
        }
    } else {
        std::uint32_t half = (static_cast<std::uint32_t>(exp) << 10U) | (mant32 >> 13U);
        const std::uint32_t rem = mant32 & 0x1FFFU;
        if (rem > 0x1000U || (rem == 0x1000U && (half & 1U) != 0U)) ++half;
        if (half >= 0x7C00U) half = 0x7BFFU;
        h = static_cast<std::uint16_t>(sign | half);
    }
    return f16_bits_to_f32(h);
#endif
}
#undef STRIX_ROT_HD
} // namespace strix::core::screen_head_rot
