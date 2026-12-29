#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRIX_HC_X16_HD __host__ __device__ __forceinline__
#else
#define STRIX_HC_X16_HD inline
#endif

#include "core/dense_pair_map.hpp"

namespace strix::hip::core::hc {

// One producer owns columns [8*chunk, 8*chunk+8). values starts at that
// chunk and needs only the live elements. Both outputs are matrix bases:
// x16 uses padded K64 tiles, fp32 is dense [rows,width] and may be null
// when disabled. Bind the consumer's converter (e.g. TileRne4::Rne).
template<bool WriteFP32, class X16, class Convert>
STRIX_HC_X16_HD void write_x16_chunk(X16* x16, float* fp32, unsigned rows, unsigned row,
                                     unsigned width, unsigned chunk, const float* values, Convert convert) {
    static_assert(sizeof(X16) == 2 && std::is_trivially_copyable_v<X16>);
    if (row >= rows || !width || chunk > (width - 1U) / 8U) return;
    const unsigned k = chunk * 8U;
    const unsigned left = width - k;
    auto* dst = x16 + strix::core::dense_pair_map::x16_index(rows, row, k);
    if constexpr (WriteFP32) fp32 += std::size_t(row) * width + k;

    // Eight divides 64, so a full chunk never straddles two tiles.
    if (left >= 8U && (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
        alignas(16) X16 packed[8];
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (unsigned i = 0; i < 8U; ++i) {
            const float v = values[i];
            packed[i] = convert(v);
            if constexpr (WriteFP32) fp32[i] = v;
        }
        // Preserve the destination's aliasing contract for both 16-bit formats.
#if defined(__HIP_DEVICE_COMPILE__)
        using Words = unsigned __attribute__((ext_vector_type(4)));
        const Words words = __builtin_bit_cast(Words, packed);
        __builtin_memcpy(__builtin_assume_aligned(dst, 16), &words, sizeof(words));
#else
        std::memcpy(dst, packed, sizeof(packed));
#endif
        return;
    }
    for (unsigned i = 0; i < 8U && i < left; ++i) {
        const float v = values[i];
        dst[i] = convert(v);
        if constexpr (WriteFP32) fp32[i] = v;
    }
}

} // namespace strix::hip::core::hc

#undef STRIX_HC_X16_HD
