#pragma once
// Weight operand of the packed-operand tile core (core/f16_tile_gemm.hpp gemm_kernel<Binding, Sched>) over the row images
// of the shared row sweep in format weight_decode::Format::mxfp4_b32: per row, 17-byte blocks {E8M0 scale byte, 16 bytes
// of E2M1 nibbles, low nibble first} (strix/weight/formats/microscaled.hpp pack_mxfp4_row_blocks). The same resident
// bytes serve the row sweep (decode, verify) and this operand (prefill tiles): no second copy of the experts.
//
// A 16-value tile is half a block: its 8 code bytes and the block's scale byte. decode_bf16 stores the BF16 bits of
// e2m1(code) x e8m0(scale), the row sweep's one FP32 product (weight_decode Chunk<mxfp4_b32>). That product is exact in
// FP32 (an E2M1 magnitude has at most two significant bits, the scale is a power of two; E8M0 0 is the subnormal
// 2^-127) and has at most two significant bits, so its BF16 RNE encode is the product itself: the operand equals the
// sweep's weight bit for bit (a NaN scale 0xff stays NaN, an overflowing product stays inf). With a BF16 activation
// operand the WMMA products are exact; only the summation order differs from the sweep (FAST class).
#include "strix/hip_arch_caps.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#define STRIX_MXFP4_ROWS_HD __host__ __device__ __forceinline__
#else
#define STRIX_MXFP4_ROWS_HD inline
#endif

// Packed byte-permute decode dispatch via strix/hip_arch_caps.hpp:
//   - RDNA3/RDNA3.5 (gfx1151) and RDNA4: native single-cycle v_perm_b32 (__builtin_amdgcn_perm);
//     no native FP4->BF16 scaled convert instruction, so the 4-VGPR byte-plane LUT eliminates all
//     16 per-nibble e2m1() decodes and 16 FP32 multiplies per Tile16.
//   - CDNA (gfx942, gfx950): native v_perm_b32 (__builtin_amdgcn_perm); uses the same bit-exact
//     integer byte-plane LUT so E8M0=0 subnormals, E8M0=253/254 overflow, E8M0=255 NaN, and -0.0
//     stay 0-ULP identical across wave32 and wave64 targets.
//   - Unknown HIP device targets and host builds: fail closed to the portable byte-permute helper.
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && STRIX_HAS_BUILTIN(__builtin_amdgcn_perm) && \
    (STRIX_HIP_ARCH_RDNA3_LAYOUT || STRIX_HIP_ARCH_RDNA4 || STRIX_HIP_ARCH_CDNA)
#define STRIX_MXFP4_USE_AMDGCN_PERM 1
#else
#define STRIX_MXFP4_USE_AMDGCN_PERM 0
#endif

namespace strix::core {

namespace mxfp4_detail {

enum class DecodeArch : std::uint8_t { portable, rdna_perm, cdna_perm };

#if STRIX_MXFP4_USE_AMDGCN_PERM && STRIX_HIP_ARCH_CDNA
inline constexpr DecodeArch kDecodeArch = DecodeArch::cdna_perm;
#elif STRIX_MXFP4_USE_AMDGCN_PERM && (STRIX_HIP_ARCH_RDNA3_LAYOUT || STRIX_HIP_ARCH_RDNA4)
inline constexpr DecodeArch kDecodeArch = DecodeArch::rdna_perm;
#else
inline constexpr DecodeArch kDecodeArch = DecodeArch::portable;
#endif

// Selectors 0..3 address bytes of `low`, 4..7 address bytes of `high` (matching v_perm_b32).
STRIX_MXFP4_ROWS_HD std::uint32_t perm_u32(std::uint32_t high, std::uint32_t low, std::uint32_t selectors) {
#if STRIX_MXFP4_USE_AMDGCN_PERM
    return __builtin_amdgcn_perm(high, low, selectors);
#else
    const std::uint64_t source = (std::uint64_t{high} << 32U) | std::uint64_t{low};
    std::uint32_t result = 0U;
    for (unsigned shift = 0U; shift < 32U; shift += 8U) {
        const std::uint32_t sel = (selectors >> shift) & 0xFFU;
        if (sel < 8U) {
            result |= static_cast<std::uint32_t>((source >> (8U * sel)) & 0xFFU) << shift;
        }
    }
    return result;
#endif
}

}  // namespace mxfp4_detail

struct Mxfp4RowsOperand {
    static constexpr bool kNvfp4 = false;  // decode_tile_bf16 calls decode_bf16 below (no NVFP4 table)
    static constexpr unsigned kBlockElements = 32U, kBlockBytes = 17U;
    static constexpr mxfp4_detail::DecodeArch kDecodeArch = mxfp4_detail::kDecodeArch;

    const std::uint8_t* rows{};  // [outputs][row_bytes]
    std::size_t row_bytes{};     // inputs / 32 * 17

    struct Tile16 {
        std::uint32_t lo, hi;  // code bytes 0..3 and 4..7 (byte i holds values 2 i and 2 i + 1)
        std::uint32_t scale;   // the block's E8M0 byte
    };

    // Full 32-element MXFP4 block (17 bytes: 1 shared E8M0 scale + 16 code bytes = two Tile16 halves).
    struct Block32 {
        std::uint32_t q[4];    // code bytes 0..15 in little-endian dwords
        std::uint32_t scale;   // the block's shared E8M0 byte

        STRIX_MXFP4_ROWS_HD Tile16 tile16(unsigned half) const {
            return {q[2U * half], q[2U * half + 1U], scale};
        }
    };

    // Byte-plane BF16 magnitude LUT for one E8M0 scale byte: 8 positive BF16 magnitudes M[0..7]
    // split into low-byte planes (lo0: M[0..3], lo1: M[4..7]) and high-byte planes (hi0, hi1).
    // For all finite scales [0, 254], positive BF16 high bytes have bit 7 == 0 (sign bit clear),
    // so hi0 == 0xFFFFFFFFU uniquely flags E8M0 255 (qNaN).
    struct ScaleTable {
        std::uint32_t lo0, hi0, lo1, hi1;

        STRIX_MXFP4_ROWS_HD bool is_nan() const { return hi0 == 0xFFFFFFFFU; }

        STRIX_MXFP4_ROWS_HD static ScaleTable from_e8m0(std::uint8_t scale_byte) {
            const std::uint32_t s = scale_byte;
            if (s - 2U <= 250U) {
                // Normal finite domain s in [2, 252]: all 8 E2M1 magnitudes stay normal without
                // subnormal underflow or infinity overflow, and e2m1(c) * 2^(s - 127) has exact
                // top 16 BF16 bits: M[0]=0, M[1]=(s-1)<<7, M[2..7] = (s + {0,0,1,1,2,2})<<7 | {0,0x40,...}.
                const std::uint32_t s7 = s << 7U;
                const std::uint32_t m01 = (s7 - 0x0080U) << 16U;
                const std::uint32_t m23 = s7 | ((s7 | 0x0040U) << 16U);
                const std::uint32_t m45 = m23 + 0x00800080U;
                const std::uint32_t m67 = m23 + 0x01000100U;
                return {mxfp4_detail::perm_u32(m23, m01, 0x06040200U),
                        mxfp4_detail::perm_u32(m23, m01, 0x07050301U),
                        mxfp4_detail::perm_u32(m67, m45, 0x06040200U),
                        mxfp4_detail::perm_u32(m67, m45, 0x07050301U)};
            }
            // Exact constant byte planes for the four finite boundary scales (subnormals / overflow):
            //   s=0   (2^-127): {0x0000, 0x0020, 0x0040, 0x0060, 0x0080, 0x00C0, 0x0100, 0x0140}
            //   s=1   (2^-126): {0x0000, 0x0040, 0x0080, 0x00C0, 0x0100, 0x0140, 0x0180, 0x01C0}
            //   s=253 (2^126) : {0x0000, 0x7E00, 0x7E80, 0x7EC0, 0x7F00, 0x7F40, 0x7F80, 0x7F80}
            //   s=254 (2^127) : {0x0000, 0x7E80, 0x7F00, 0x7F40, 0x7F80, 0x7F80, 0x7F80, 0x7F80}
            if (s == 0U) return {0x60402000U, 0x00000000U, 0x4000C080U, 0x01010000U};
            if (s == 1U) return {0xC0804000U, 0x00000000U, 0xC0804000U, 0x01010101U};
            if (s == 253U) return {0xC0800000U, 0x7E7E7E00U, 0x80804000U, 0x7F7F7F7FU};
            if (s == 254U) return {0x40008000U, 0x7F7F7E00U, 0x80808080U, 0x7F7F7F7FU};
            return {0U, 0xFFFFFFFFU, 0U, 0U};  // s == 255 (qNaN)
        }

        // Decode 8 nibbles packed in one 32-bit word (bytes 0..3 -> 4 packed BF16 pairs in out4[0..3]).
        // Precondition: !is_nan().
        STRIX_MXFP4_ROWS_HD void decode_word8(std::uint32_t word, std::uint32_t* out4) const {
            const std::uint32_t word_hi = word >> 4U;

            const std::uint32_t c0 = mxfp4_detail::perm_u32(word_hi, word, 0x05010400U);
            const std::uint32_t sel0 = c0 & 0x07070707U;
            const std::uint32_t l0 = mxfp4_detail::perm_u32(lo1, lo0, sel0);
            const std::uint32_t h0 = mxfp4_detail::perm_u32(hi1, hi0, sel0) | ((c0 & 0x08080808U) << 4U);
            out4[0] = mxfp4_detail::perm_u32(h0, l0, 0x05010400U);
            out4[1] = mxfp4_detail::perm_u32(h0, l0, 0x07030602U);

            const std::uint32_t c1 = mxfp4_detail::perm_u32(word_hi, word, 0x07030602U);
            const std::uint32_t sel1 = c1 & 0x07070707U;
            const std::uint32_t l1 = mxfp4_detail::perm_u32(lo1, lo0, sel1);
            const std::uint32_t h1 = mxfp4_detail::perm_u32(hi1, hi0, sel1) | ((c1 & 0x08080808U) << 4U);
            out4[2] = mxfp4_detail::perm_u32(h1, l1, 0x05010400U);
            out4[3] = mxfp4_detail::perm_u32(h1, l1, 0x07030602U);
        }
    };

    // Per-group / multi-row scale reuse cache: avoids rebuilding ScaleTable when consecutive
    // tiles or blocks share the same E8M0 scale byte.
    struct ScaleCache {
        ScaleTable table{};
        std::uint32_t scale = 0x100U;  // sentinel outside [0, 255]

        STRIX_MXFP4_ROWS_HD const ScaleTable& get(std::uint32_t scale_byte) {
            const std::uint32_t s = scale_byte & 0xFFU;
            if (s != scale) {
                table = ScaleTable::from_e8m0(static_cast<std::uint8_t>(s));
                scale = s;
            }
            return table;
        }

        STRIX_MXFP4_ROWS_HD void decode_bf16(const Tile16& t, std::uint32_t (&out)[8]) {
            Mxfp4RowsOperand::decode_bf16(t, get(t.scale), out);
        }

        STRIX_MXFP4_ROWS_HD void decode_bf16(const Block32& b, std::uint32_t (&out)[16]) {
            Mxfp4RowsOperand::decode_bf16(b, get(b.scale), out);
        }
    };

    static constexpr std::size_t row_image_bytes(std::size_t inputs) { return inputs / kBlockElements * kBlockBytes; }

    // column = weight row (output), k = first input of the tile (a multiple of 16). Blocks are byte aligned only.
    template <bool Aligned = false>
    STRIX_MXFP4_ROWS_HD Tile16 load_tile16(std::size_t column, std::size_t k) const {
        const std::uint8_t* block = rows + column * row_bytes + k / kBlockElements * kBlockBytes;
        const std::uint8_t* q = block + 1U + (k % kBlockElements) / 2U;
        Tile16 t{};
#if defined(__HIPCC__)
        __builtin_memcpy(&t.lo, q, 4U);
        __builtin_memcpy(&t.hi, q + 4U, 4U);
#else
        std::memcpy(&t.lo, q, 4U);
        std::memcpy(&t.hi, q + 4U, 4U);
#endif
        t.scale = block[0];
        return t;
    }

    // Load a full 32-element block once so both 16-element halves share a single scale load and ScaleTable.
    // column = weight row (output), k = first input of the block (a multiple of 32).
    template <bool Aligned = false>
    STRIX_MXFP4_ROWS_HD Block32 load_block32(std::size_t column, std::size_t k) const {
        const std::uint8_t* block = rows + column * row_bytes + k / kBlockElements * kBlockBytes;
        Block32 b{};
#if defined(__HIPCC__)
        __builtin_memcpy(b.q, block + 1U, 16U);
#else
        std::memcpy(b.q, block + 1U, 16U);
#endif
        b.scale = block[0];
        return b;
    }

    // BF16 bits of one weight: the top half of the exact FP32 product (equal to its RNE encode, see above).
    STRIX_MXFP4_ROWS_HD static std::uint32_t weight_bf16(std::uint32_t code, float scale) {
        return weight::scalar_float::f2u(weight::scalar_float::e2m1(static_cast<std::uint8_t>(code)) * scale) >> 16U;
    }

    // Reference scalar decode of 16 nibbles (used as the exact NaN-scale fallback and host equivalence reference).
    STRIX_MXFP4_ROWS_HD static void decode_bf16_scalar_words(std::uint32_t lo, std::uint32_t hi,
                                                             std::uint8_t scale_byte, std::uint32_t* out8) {
        const float scale = weight::scalar_float::e8m0(scale_byte);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (unsigned p = 0U; p < 8U; ++p) {
            const std::uint32_t byte = ((p < 4U ? lo : hi) >> (8U * (p % 4U))) & 0xFFU;
            out8[p] = weight_bf16(byte & 0x0FU, scale) | (weight_bf16(byte >> 4U, scale) << 16U);
        }
    }

    STRIX_MXFP4_ROWS_HD static void decode_bf16_scalar(const Tile16& t, std::uint32_t (&out)[8]) {
        decode_bf16_scalar_words(t.lo, t.hi, static_cast<std::uint8_t>(t.scale), out);
    }

    // Decode a 16-value tile with a prebuilt ScaleTable (per-group scale reuse).
    STRIX_MXFP4_ROWS_HD static void decode_bf16(const Tile16& t, const ScaleTable& table, std::uint32_t (&out)[8]) {
        if (table.is_nan()) {
            decode_bf16_scalar_words(t.lo, t.hi, 255U, out);
            return;
        }
        table.decode_word8(t.lo, out);
        table.decode_word8(t.hi, out + 4U);
    }

    // Decode a full 32-value block with a prebuilt ScaleTable (shared across both 16-value halves).
    STRIX_MXFP4_ROWS_HD static void decode_bf16(const Block32& b, const ScaleTable& table, std::uint32_t (&out)[16]) {
        if (table.is_nan()) {
            decode_bf16_scalar_words(b.q[0], b.q[1], 255U, out);
            decode_bf16_scalar_words(b.q[2], b.q[3], 255U, out + 8U);
            return;
        }
        table.decode_word8(b.q[0], out);
        table.decode_word8(b.q[1], out + 4U);
        table.decode_word8(b.q[2], out + 8U);
        table.decode_word8(b.q[3], out + 12U);
    }

    // out[p] = values 2 p (low half) and 2 p + 1 (high half) of the tile, the packed-operand core's word order.
    STRIX_MXFP4_ROWS_HD void decode_bf16(const Tile16& t, std::uint32_t (&out)[8]) const {
        decode_bf16(t, ScaleTable::from_e8m0(static_cast<std::uint8_t>(t.scale)), out);
    }

    // Decode a full 32-value block, building ScaleTable once for both 16-value halves.
    STRIX_MXFP4_ROWS_HD void decode_bf16(const Block32& b, std::uint32_t (&out)[16]) const {
        decode_bf16(b, ScaleTable::from_e8m0(static_cast<std::uint8_t>(b.scale)), out);
    }
};

}  // namespace strix::core

#undef STRIX_MXFP4_USE_AMDGCN_PERM
#undef STRIX_MXFP4_ROWS_HD
