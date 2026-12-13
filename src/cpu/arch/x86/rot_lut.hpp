#pragma once

#include "cpu/core/rot_lut_product.hpp"
#include <immintrin.h>

namespace strix::cpu::arch::x86 {

template <class Dot>
struct RotLut {
    __m256i tables[4];
    explicit RotLut(const std::int8_t* levels) {
        for (unsigned j = 0; j < 4; ++j)
            tables[j] = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(levels + j * 16)));
    }

    template <unsigned Bits>
    auto load(const std::uint8_t* tile, unsigned g) const {
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + g * 16));
        const auto p = _mm256_cvtepu8_epi16(packed);
        const auto low = _mm256_and_si256(_mm256_or_si256(p, _mm256_slli_epi16(p, 4)), _mm256_set1_epi8(15));
        auto bytes = _mm256_shuffle_epi8(tables[0], low);
        if constexpr (Bits == 6) {
            // Expand four 2-bit selectors per byte, first into halfwords
            // and then into bytes. The two selector bits choose a table.
            const auto* high = tile + weight::rot_lut::Lut6Storage::low_bytes + g * 8;
            const auto q = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(high)));
            const auto h = _mm256_and_si256(_mm256_or_si256(q, _mm256_slli_epi32(q, 12)), _mm256_set1_epi32(0xf000f));
            const auto s = _mm256_or_si256(h, _mm256_slli_epi16(h, 6));
            const auto bank = _mm256_slli_epi16(s, 7);
            const auto a = _mm256_blendv_epi8(bytes, _mm256_shuffle_epi8(tables[1], low), bank);
            const auto b = _mm256_blendv_epi8(_mm256_shuffle_epi8(tables[2], low),
                                              _mm256_shuffle_epi8(tables[3], low), bank);
            bytes = _mm256_blendv_epi8(a, b, _mm256_slli_epi16(s, 6));
        }
        return Dot::from_bytes(bytes);
    }

    static int dot(const auto& w, const std::int8_t* x) { return Dot::product(w, Dot::load(x)); }
};

}  // namespace strix::cpu::arch::x86
