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
#include "strix/weight/formats/scalar_float.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#define STRIX_MXFP4_ROWS_HD __host__ __device__
#else
#define STRIX_MXFP4_ROWS_HD
#endif

namespace strix::core {

struct Mxfp4RowsOperand {
    static constexpr bool kNvfp4 = false;  // decode_tile_bf16 calls decode_bf16 below (no NVFP4 table)
    static constexpr unsigned kBlockElements = 32U, kBlockBytes = 17U;

    const std::uint8_t* rows{};  // [outputs][row_bytes]
    std::size_t row_bytes{};     // inputs / 32 * 17

    struct Tile16 {
        std::uint32_t lo, hi;  // code bytes 0..3 and 4..7 (byte i holds values 2 i and 2 i + 1)
        std::uint32_t scale;   // the block's E8M0 byte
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

    // BF16 bits of one weight: the top half of the exact FP32 product (equal to its RNE encode, see above).
    STRIX_MXFP4_ROWS_HD static std::uint32_t weight_bf16(std::uint32_t code, float scale) {
        return weight::scalar_float::f2u(weight::scalar_float::e2m1(static_cast<std::uint8_t>(code)) * scale) >> 16U;
    }

    // out[p] = values 2 p (low half) and 2 p + 1 (high half) of the tile, the packed-operand core's word order.
    STRIX_MXFP4_ROWS_HD void decode_bf16(const Tile16& t, std::uint32_t (&out)[8]) const {
        const float scale = weight::scalar_float::e8m0(static_cast<std::uint8_t>(t.scale));
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (unsigned p = 0; p < 8U; ++p) {
            const std::uint32_t byte = ((p < 4U ? t.lo : t.hi) >> (8U * (p % 4U))) & 0xFFU;
            out[p] = weight_bf16(byte & 0x0FU, scale) | (weight_bf16(byte >> 4U, scale) << 16U);
        }
    }
};

}  // namespace strix::core

#undef STRIX_MXFP4_ROWS_HD
