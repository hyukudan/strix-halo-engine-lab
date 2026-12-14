#pragma once
// E2M1 high nibble first, one signed E4M3 scale per 16 weights. Preserve
// the raw exponent-15 encodings of this format (including +/-480) and -0.
#include "core/f16_panel.hpp"
#include "core/lds_barrier.hpp"
#include "core/microscaled_f16_staging.hpp"

namespace strix::core::microscaled_f16::panel {

#if defined(__HIPCC__)
#define STRIX_PANEL_HD __host__ __device__
#else
#define STRIX_PANEL_HD
#endif

STRIX_PANEL_HD inline std::uint16_t raw_e4m3_bits(unsigned b) {
    // All nonzero scales are normal FP16. Exponent zero represents m * 2^-9.
    constexpr std::uint64_t tiny = 0x232221201e1c1800ULL;
    const unsigned mag = b & 127U;
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned small = __builtin_amdgcn_perm(static_cast<unsigned>(tiny >> 32U), static_cast<unsigned>(tiny),
                                                 0x0c0c0c00U | (mag & 7U));
#else
    const unsigned small = static_cast<unsigned>(tiny >> (8U * (mag & 7U))) & 255U;
#endif
    const unsigned magnitude = mag >= 8U ? (mag + 64U) << 7U : small << 8U;
    return static_cast<std::uint16_t>(((b & 128U) << 8U) | magnitude);
}

STRIX_PANEL_HD constexpr unsigned high_first(unsigned word) {
    return ((word & 0x0F0F0F0FU) << 4U) | ((word >> 4U) & 0x0F0F0F0FU);
}

#undef STRIX_PANEL_HD

#if defined(__HIPCC__)
struct Block {
    unsigned code[2];
    unsigned scale;
};
using F16x8 = _Float16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ F16x8 decode(unsigned word, unsigned scale) {
    std::uint32_t pair[4];
    e2m1_pairs(high_first(word), pair);
    // At most six significant bits in a product. Magnitudes are zero or in [2^-10, 2880].
    return __builtin_bit_cast(F16x8, pair) * __builtin_bit_cast(_Float16, raw_e4m3_bits(scale));
}

// Each 16 x 16 tile reads consecutive K blocks of 16 source rows, then
// one wave writes a whole [16 n][16 k] panel in consecutive 16-byte vectors.
// The caller allocates panels for ceil(rows/16) complete groups.
template<bool Tiled>
__global__ __launch_bounds__(256) void expand_kernel(const unsigned char* codes, const unsigned char* bscale,
                                                     unsigned rows, unsigned k, _Float16* panels) {
    const unsigned blocks = k / 16U, tid = threadIdx.x;
    const unsigned n = blockIdx.y * 16U + tid / 16U, kb = blockIdx.x * 16U + tid % 16U;
    const std::size_t i = std::size_t(n) * blocks + kb;
    Block src{};
    if (n < rows && kb < blocks) {
        __builtin_memcpy(src.code, codes + 8U * i, sizeof(src.code));
        src.scale = bscale[i];
    }
    const std::size_t base = std::size_t(blockIdx.y) * blocks;
    if constexpr (Tiled) {
        __shared__ Block tile[16][17];
        tile[tid / 16U][tid % 16U] = src;
        core::lds_barrier();
#pragma unroll
        for (unsigned pass = 0; pass < 2; ++pass) {
            const unsigned col = pass * 8U + tid / 32U;
            const unsigned dest = blockIdx.x * 16U + col;
            if (dest < blocks) {
                const auto& b = tile[(tid / 2U) % 16U][col];
                const F16x8 v = decode(b.code[tid % 2U], b.scale);
                *reinterpret_cast<F16x8*>(panels + (base + dest) * 256U + (tid % 32U) * 8U) = v;
            }
        }
    } else if (kb < blocks) {
        // Direct schedule for isolation. It consumes exactly the same raw codes.
        auto* dst = reinterpret_cast<F16x8*>(panels + (base + kb) * 256U + (n % 16U) * 16U);
        dst[0] = decode(src.code[0], src.scale);
        dst[1] = decode(src.code[1], src.scale);
    }
}
#endif

}  // namespace strix::core::microscaled_f16::panel
