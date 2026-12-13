#pragma once
// Shared x86 routed rows. Only the integer dot and its register width differ between
// AVX2, AVX-VNNI and AVX-512 VNNI. Keep each instantiation in its ISA translation unit.
#include "cpu/core/routed_expert_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(_MSC_VER)
#pragma warning(disable : 4752)  // Explicit intrinsics behind the host feature checks.
#pragma fp_contract(off)
#define STRIX_X86_INLINE __forceinline
#else
#define STRIX_X86_INLINE inline __attribute__((always_inline))
#endif

namespace strix::cpu::arch::x86 {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using i8 = std::int8_t;
using i32 = std::int32_t;
using expert::detail::kMaxAssign;

STRIX_X86_INLINE u32 word(const u8* p) {
    u32 v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

STRIX_X86_INLINE __m256i load32(const void* p) {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

// Sum the eight int32 partials for each group separately. No horizontal FP
// reassociation: the four outputs correspond to groups 0,1,2,3 in that order.
STRIX_X86_INLINE __m128i reduce4(__m256i a, __m256i b, __m256i c, __m256i d) {
    const auto t = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    return _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
}

struct TwoGroups {
    __m256i lo, hi;
};

template <class Dot>
struct Narrow {
    using Pair = TwoGroups;
    static STRIX_X86_INLINE Pair pack(__m256i lo, __m256i hi) { return {lo, hi}; }

    template <bool Signed>
    static STRIX_X86_INLINE __m128i dot4(Pair a, Pair b, const i8* x) {
        return reduce4(Dot::template product<Signed>(a.lo, load32(x)),
                       Dot::template product<Signed>(a.hi, load32(x + 32)),
                       Dot::template product<Signed>(b.lo, load32(x + 64)),
                       Dot::template product<Signed>(b.hi, load32(x + 96)));
    }
    static constexpr bool biased = Dot::biased;
};

// Four low 6-bit factors and four more assembled from the two high bits
// and the packed nibbles. No vector load extends beyond the 16-byte header.
STRIX_X86_INLINE __m256 factors(u32 first, u32 tail) {
    const u32 high = (tail & 0x0f0f0f0fU) | ((first >> 2U) & 0x30303030U);
    const auto v = _mm_set_epi32(0, 0, static_cast<int>(high), static_cast<int>(first & 0x3f3f3f3fU));
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
}

STRIX_X86_INLINE __m256i down_q51(const u8* p) {
    const auto nibbles = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8));
    const auto q = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(nibbles, 4), nibbles), _mm256_set1_epi8(15));
    const auto spread = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL, 0x0101010101010101LL, 0);
    const auto bits = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(word(p + 4))), spread);
    const auto mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const auto set = _mm256_cmpeq_epi8(_mm256_and_si256(bits, mask), mask);
    return _mm256_or_si256(q, _mm256_and_si256(set, _mm256_set1_epi8(16)));
}

STRIX_X86_INLINE float finish(__m128 v) {
    const auto pairs = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
}

template <class Dot>
struct Rows {
    using Pair = typename Dot::Pair;

    template <bool Q5K, unsigned P>
    static STRIX_X86_INLINE Pair gate_pair(const u8* block, __m256i high) {
        const auto nibbles = load32(block + (Q5K ? 48 : 16) + P * 32);
        const auto mask = _mm256_set1_epi8(15);
        auto lo = _mm256_and_si256(nibbles, mask);
        auto hi = _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask);
        if constexpr (Q5K) {
            const auto one = _mm256_set1_epi8(1);
            const auto bit0 = _mm256_and_si256(_mm256_srli_epi16(high, 2 * P), one);
            const auto bit1 = _mm256_and_si256(_mm256_srli_epi16(high, 2 * P + 1), one);
            lo = _mm256_or_si256(lo, _mm256_slli_epi16(bit0, 4));
            hi = _mm256_or_si256(hi, _mm256_slli_epi16(bit1, 4));
        }
        return Dot::pack(lo, hi);
    }

    template <bool Q5K, unsigned N>
    static void gate(const u8* w, u32 blocks, const expert::RowA8* const* rows, u32 count, float* out) {
        constexpr auto bytes = expert::detail::kGateBlockBytes[Q5K];
        const u32 n = N ? N : count;
        __m128 acc[N ? N : kMaxAssign]{};
        for (u32 b = 0; b < blocks; ++b, w += bytes) {
            const auto dm = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(word(w))));
            const auto tail = word(w + 12);
            const auto scale = _mm256_mul_ps(_mm256_broadcastss_ps(dm), factors(word(w + 4), tail));
            const auto minimum = _mm256_mul_ps(_mm256_broadcastss_ps(_mm_shuffle_ps(dm, dm, 0x55)),
                                                factors(word(w + 8), tail >> 4));
            const auto high = Q5K ? load32(w + 16) : _mm256_setzero_si256();
            const auto q0 = gate_pair<Q5K, 0>(w, high);
            const auto q1 = gate_pair<Q5K, 1>(w, high);
            const auto q2 = gate_pair<Q5K, 2>(w, high);
            const auto q3 = gate_pair<Q5K, 3>(w, high);
            for (u32 a = 0; a < n; ++a) {
                const auto& row = *rows[a];
                const auto* x = row.codes + 256 * b;
                const auto lo = Dot::template dot4<false>(q0, q1, x);
                const auto hi = Dot::template dot4<false>(q2, q3, x + 128);
                const auto dots = _mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo));
                const auto sums = _mm256_cvtepi32_ps(load32(row.sums + 8 * b));
                const auto value = _mm256_sub_ps(_mm256_mul_ps(scale, dots), _mm256_mul_ps(minimum, sums));
                const auto y = _mm256_mul_ps(_mm256_loadu_ps(row.deltas + 8 * b), value);
                const auto pairs = _mm_hadd_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1));
                acc[a] = _mm_add_ps(acc[a], pairs);
            }
        }
        for (u32 a = 0; a < n; ++a) out[a] = finish(acc[a]);
    }

    template <bool Q51>
    static STRIX_X86_INLINE Pair down_pair(const u8* p) {
        if constexpr (Q51) {
            return Dot::pack(down_q51(p), down_q51(p + expert::detail::kDownBlockBytes[0]));
        } else {
            auto a = load32(p + 2);
            auto b = load32(p + 2 + expert::detail::kDownBlockBytes[1]);
            if constexpr (Dot::biased) {
                const auto sign = _mm256_set1_epi8(-128);
                a = _mm256_xor_si256(a, sign);
                b = _mm256_xor_si256(b, sign);
            }
            return Dot::pack(a, b);
        }
    }

    template <bool Q51, unsigned N>
    static void down(const u8* w, u32 groups, const i8* const* codes, const float* const* deltas,
                     const i32* const* sums, u32 count, float* out) {
        constexpr auto bytes = expert::detail::kDownBlockBytes[!Q51];
        const u32 n = N ? N : count;
        __m128 acc[N ? N : kMaxAssign]{};
        for (u32 g = 0; g < groups; g += 4, w += 4 * bytes) {
            const auto headers = _mm_set_epi32(static_cast<int>(word(w + 3 * bytes)), static_cast<int>(word(w + 2 * bytes)),
                                               static_cast<int>(word(w + bytes)), static_cast<int>(word(w)));
            const auto low = _mm_set_epi64x(0, 0x0d0c090805040100LL);
            const auto d = _mm_cvtph_ps(_mm_shuffle_epi8(headers, low));
            __m128 m{};
            if constexpr (Q51) m = _mm_cvtph_ps(_mm_shuffle_epi8(headers, _mm_set_epi64x(0, 0x0f0e0b0a07060302LL)));
            const auto q0 = down_pair<Q51>(w);
            const auto q1 = down_pair<Q51>(w + 2 * bytes);
            for (u32 a = 0; a < n; ++a) {
                const auto* x = codes[a] + 32 * g;
                auto dots = Dot::template dot4<!Q51>(q0, q1, x);
                __m128i s{};
                if constexpr (Q51 || Dot::biased) s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sums[a] + g));
                // XOR made each signed weight 128 larger. Correct in i32 before conversion to FP32.
                if constexpr (!Q51 && Dot::biased) dots = _mm_sub_epi32(dots, _mm_slli_epi32(s, 7));
                auto value = _mm_mul_ps(d, _mm_cvtepi32_ps(dots));
                if constexpr (Q51) value = _mm_add_ps(value, _mm_mul_ps(m, _mm_cvtepi32_ps(s)));
                acc[a] = _mm_add_ps(acc[a], _mm_mul_ps(_mm_loadu_ps(deltas[a] + g), value));
            }
        }
        for (u32 a = 0; a < n; ++a) out[a] = finish(acc[a]);
    }
};

}  // namespace
}  // namespace strix::cpu::arch::x86
