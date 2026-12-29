#pragma once

#include <cstdint>
#include <cstring>

#ifdef __HIPCC__
#include "strix/hip_arch_caps.hpp"
#include <hip/hip_runtime.h>
#define STRIX_B17_HD __host__ __device__
#else
#define STRIX_B17_HD
#endif

namespace strix::hip::core::b17 {

// Twice E2M1 for one K16 slice of a B17 block. The slow exponent range
// follows the scalar B17 contract, including zero and signed-zero handling.
STRIX_B17_HD constexpr int twice(unsigned byte, unsigned half_index) {
    const unsigned code = byte >> (4 * half_index);
    const int mag = int((0x0c08060403020100ULL >> (8 * (code & 7))) & 255);
    return code & 8 ? -mag : mag;
}

STRIX_B17_HD constexpr bool table_range(unsigned e) {
    return e >= 114 && e <= 140;
}

// Host emulation covers the byte indices and zero selector used below.
STRIX_B17_HD inline unsigned perm_bytes(unsigned hi, unsigned lo, unsigned selectors) {
#if defined(__HIP_DEVICE_COMPILE__) && STRIX_HAS_WMMA_F16_W32
    return __builtin_amdgcn_perm(hi, lo, selectors);
#else
    const auto bytes = (std::uint64_t(hi) << 32) | lo;
    unsigned result = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const unsigned index = (selectors >> shift) & 255;
        if (index < 8) result |= unsigned((bytes >> (8 * index)) & 255) << shift;
    }
    return result;
#endif
}

struct HalfPairs { unsigned first, second; };

// Within table_range all nonzero halves are normal with zero low byte.
// Add the exponent bias to each high byte except magnitude zero.
template<unsigned Half>
STRIX_B17_HD inline HalfPairs decode_word(unsigned w, unsigned e) {
    const unsigned d = (e - 128U) * 4U;
    const unsigned lo = 0x42403c00U + d * 0x01010100U;
    const unsigned hi = 0x4a484644U + d * 0x01010101U;
    const unsigned mag = perm_bytes(hi, lo, (w >> (4 * Half)) & 0x07070707U);
    const unsigned m = mag | ((Half ? w : w << 4) & 0x80808080U);
    return {perm_bytes(0, m, 0x010c000cU), perm_bytes(0, m, 0x030c020cU)};
}

// B17Ops multiplies signed E2M1 halves only in this narrower interval.
// Outside it the scalar integer path maps nibble 8 to positive zero.
STRIX_B17_HD constexpr bool lds_table_range(unsigned e) {
    return e >= 115 && e <= 139;
}

// Each lane owns eight consecutive payload bytes. LDS supplies both WMMA
// lane halves, so the register-only schedule's peer exchange is unnecessary.
template<class Half>
STRIX_B17_HD inline void store_word(unsigned word, unsigned e, Half *dst) {
    static_assert(sizeof(Half) == 2 && sizeof(HalfPairs) == 8);
    const auto lo = decode_word<0>(word, e);
    const auto hi = decode_word<1>(word, e);
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_memcpy(dst, &lo, sizeof(lo));
    __builtin_memcpy(dst + 16, &hi, sizeof(hi));
#else
    std::memcpy(dst, &lo, sizeof(lo));
    std::memcpy(dst + 16, &hi, sizeof(hi));
#endif
}

} // namespace strix::hip::core::b17
#undef STRIX_B17_HD
