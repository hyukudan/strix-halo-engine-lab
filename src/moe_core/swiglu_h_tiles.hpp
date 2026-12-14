#pragma once
// SwiGLU h epilogue of the f16x gate/up (moe_core/hip_moe_f16x_project_body.inc) and its DA16 image writer
// (moe_core/hip_moe_da16_image_writer.inc): the backend-neutral rules, shared by the HIP bodies and the host tests
// (tests/moe_core/swiglu_h_tiles_host_test.cpp).
//
// max |h| (EXACT). The down scales each (row, slot) by f16_exponent(max |h|). The published word is the unsigned
// maximum of the FP32 bit patterns of every |h| partial of that (row, slot), the operation of the global atomicMax on
// unsigned. Unsigned max is commutative and associative, so a CTA may first combine the partials of its column groups
// in LDS and publish one word per (row, slot): the final word is the same for any grouping and any order.
//
// FP16 h (FAST, STRIX_QPF2K_MOE_H_FP16). Each gate/up tile stores its h columns as FP16 of h * 2^e_t, where e_t is the
// tile exponent of the tile's own max |h| of the (row, slot), and stores e_t next to them. The last-arriving tile's
// image writer forms h16 * 2^-e_t * 2^e_row (both products exact in FP32) and rounds once more to FP16. Where the
// image value is a normal FP16 this equals the direct rounding of h * 2^e_row (scaling by a power of two commutes with
// rounding). Below the FP16 normal range the two roundings can differ by one subnormal step.

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SWIGLU_H_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_SWIGLU_H_INLINE inline
#endif

namespace strix::moe_core::swiglu_h {

// The global atomicMax combine of two max |h| words.
STRIX_SWIGLU_H_INLINE constexpr std::uint32_t max_word(std::uint32_t a, std::uint32_t b) { return a > b ? a : b; }

// One CTA's LDS table of max |h| partials: one word per (column group, batch row), written by a plain store of the
// group's lane 0 (no initialization: every live row has a word from every group), read after a barrier.
template<unsigned Groups, unsigned Batch>
struct MaxPartials {
    static_assert(Groups > 0U && Batch > 0U);
    static constexpr unsigned words = Groups * Batch;
    static constexpr unsigned bytes = words * 4U;
    STRIX_SWIGLU_H_INLINE static constexpr unsigned index(unsigned group, unsigned row) { return group * Batch + row; }
    // The CTA's word for one row: its groups combined in ascending order.
    STRIX_SWIGLU_H_INLINE static std::uint32_t reduce(const std::uint32_t* table, unsigned row) {
        std::uint32_t word = table[index(0U, row)];
        for (unsigned g = 1U; g < Groups; ++g) word = max_word(word, table[index(g, row)]);
        return word;
    }
};

// 2^e as an FP32 value, e in [-126, 127] (a normal value: the products below are exact).
STRIX_SWIGLU_H_INLINE float pow2(int e) {
    return __builtin_bit_cast(float, static_cast<std::uint32_t>(e + 127) << 23U);
}

// The scale exponent of a max |h| word: s with peak * 2^s in [2^13, 2^14), 0 for a zero, negative or non-finite peak,
// clamped to [-120, 120]. The same rule as the HIP f16_exponent (frexpf), computed from the bits.
STRIX_SWIGLU_H_INLINE int f16_scale_exponent(std::uint32_t peak_bits) {
    if (peak_bits == 0U || peak_bits >= 0x7f800000U) return 0;  // +0, sign set, inf, NaN
    const unsigned biased = peak_bits >> 23U;
    int e = 0;  // peak in [2^(e-1), 2^e)
    if (biased != 0U) {
        e = static_cast<int>(biased) - 126;
    } else {
        unsigned top = 22U;  // subnormal: the highest set mantissa bit
        while (((peak_bits >> top) & 1U) == 0U) --top;
        e = static_cast<int>(top) - 148;
    }
    const int s = 14 - e;
    return s < -120 ? -120 : (s > 120 ? 120 : s);
}

// FP16 h layout inside the FP32 h rows of one (row, slot) (2 * outputs FP32 words, of which the FP32 form uses the
// first outputs): the FP16 words of every column, then one int exponent per gate/up tile.
STRIX_SWIGLU_H_INLINE constexpr unsigned h16_exponent_word(unsigned outputs, unsigned tile) { return outputs / 2U + tile; }
STRIX_SWIGLU_H_INLINE constexpr bool h16_fits(unsigned outputs, unsigned tile_outputs) {
    return tile_outputs != 0U && outputs % tile_outputs == 0U && outputs % 8U == 0U &&
        outputs / 2U + outputs / tile_outputs <= 2U * outputs;
}

}  // namespace strix::moe_core::swiglu_h

#undef STRIX_SWIGLU_H_INLINE
