#pragma once
// Row images of the shared row sweep (core/weight_decode.hpp: e4m3_b128, mxfp4_b32) as FP16 operands of the 128-row
// projection tile of the f16 tile GEMM family (core/f16_tile_gemm.hpp q8_core; launcher gemm_decoded_projections below).
// Same interface as the low-bit staging (core/lowbit_f16_staging.hpp LowBitF16Staging): a thread stages the 16 elements
// [k0 + 16 half, + 16) of one weight row into LDS as FP16 operands and publishes the group multiplier in the row's pad
// word kScaleWord; the tile core runs one WMMA chain from +0 per kGroupK group and folds it into the FP32 accumulator,
// acc = fma(group sum, multiplier, acc), groups in ascending k.
//
// Class FAST (not the exact FP32 chains of the row sweep). The operands are exact re-expressions of the image weights:
//   e4m3_b128 (132-byte blocks {f32 scale s, 128 E4M3 codes}): operand = e4m3(code) x 2^-8 (exact in FP16, subnormals
//     included; microscaled_f16::e4m3_pairs), multiplier = s x 2^8 (exact for |s| < 2^120), group 128;
//   mxfp4_b32 (17-byte blocks {E8M0 scale, 16 nibble bytes, low nibble first}): operand = e2m1(nibble) (exact in FP16;
//     microscaled_f16::e2m1_pairs), multiplier = e8m0(scale) (exact in FP32; 0xff -> NaN), group 32 (a weight whose
//     e2m1 x scale exceeds FP32, scale bytes 253 / 254, decodes to inf in the sweep; the tile folds the group sum instead);
// so operand x multiplier is the exact real product code x scale (host contract below, tests): for mxfp4_b32 that is the
// row sweep's FP32 decode bit for bit; for e4m3_b128 the row sweep rounds e4m3(q) x s to FP32 per weight, the tile applies
// s once per group to the group sum. Other bit changes: x rounded to FP16 (RNE; finite values beyond the FP16 range
// become inf) and the summation order.
// Limits (callers check, fits_decoded): K % group == 0 (the image's own block rule), K % 32 == 0, rows * K * 4 < 2^32.
#include "core/weight_decode.hpp"
#include "core/microscaled_f16_staging.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strix::core::decoded_f16 {

namespace wd = weight_decode;

template <wd::Format F> struct Block;
template <> struct Block<wd::Format::e4m3_b128> {
    static constexpr unsigned elements = 128U, bytes = 132U, payload = 4U, group = 128U;
};
template <> struct Block<wd::Format::mxfp4_b32> {
    static constexpr unsigned elements = 32U, bytes = 17U, payload = 1U, group = 32U;
};
template <wd::Format F> inline constexpr bool kStaged = requires { Block<F>::group; };

inline constexpr bool fits_decoded(wd::Format f, unsigned inputs, unsigned rows) {
    const unsigned group = f == wd::Format::e4m3_b128 ? 128U : f == wd::Format::mxfp4_b32 ? 32U : 0U;
    return group != 0U && inputs != 0U && inputs % group == 0U && std::uint64_t{rows} * inputs * 4U < (std::uint64_t{1} << 32U);
}

// Route rule (backend-neutral, the resident Q8_0 rule core/resident_row_plan.hpp use_resident_q8_tile): a FAST / TURBO
// launch of more rows than the row sweep's widest bucket runs the tile; decode and verify widths stay on the sweep.
inline constexpr unsigned kSweepRows = 16U;
inline constexpr bool use_decoded_tile(bool fast_arithmetic, unsigned rows) {
    return fast_arithmetic && rows > kSweepRows && rows <= 65535U * 128U;
}

// Host contract (tests): the FP32 multiplier the staging publishes for a block's scale field, and the FP16 operand value.
inline float e4m3_b128_multiplier(float s) { return s * 256.0F; }
inline float mxfp4_b32_multiplier(std::uint8_t e) { return weight::scalar_float::e8m0(e); }
// FP16 value of the staged E4M3 operand (bits from microscaled_f16::e4m3_f16_pair, the device builder's own function).
inline float e4m3_operand(std::uint8_t code) {
    const std::uint32_t pair = microscaled_f16::e4m3_f16_pair(std::uint32_t{code} << 8U);
    const std::uint32_t h = pair & 0xFFFFU, e = (h >> 10U) & 31U, m = h & 1023U;
    const float sign = (h & 0x8000U) != 0U ? -1.0F : 1.0F;
    if (e == 31U) return m != 0U ? std::numeric_limits<float>::quiet_NaN() : sign * std::numeric_limits<float>::infinity();
    // FP16 value = m 2^-24 (subnormal) or (1024 + m) 2^(e - 25): exact in FP32.
    return sign * std::ldexp(static_cast<float>(e == 0U ? m : 1024U + m), e == 0U ? -24 : static_cast<int>(e) - 25);
}

#if defined(__HIPCC__)
template <wd::Format F>
struct Staging {
    using B = Block<F>;
    static constexpr unsigned kGroupK = B::group;
    static constexpr unsigned kScaleWord = 16U;  // dwords 0..15 hold the stage's 32 FP16 values, 16..19 are pad
    // scale is the block's scale as loaded (e4m3_b128: the FP32 bits; mxfp4_b32: the E8M0 byte). load() reads no
    // loaded word: the multiplier is formed in publish(), so the wait for the scale load (which, the memory counter
    // being in issue order, also covers the A rows issued before it) stands after the stage's WMMAs. Same bits.
    // A dead column keeps the zero multiplier word it always had: scale 0 is +0 * 256 for e4m3_b128, and mxfp4_b32
    // marks it with kDeadScale (no byte load gives it) because the E8M0 value of byte 0 is not zero.
    static constexpr std::uint32_t kDeadScale = 0x100U;
    struct Raw {
        std::uint32_t c[F == wd::Format::e4m3_b128 ? 4U : 2U];
        std::uint32_t scale, half;
    };

    __device__ __forceinline__ static Raw load(const std::uint8_t* row, unsigned k0, unsigned half) {
        Raw raw{};
        raw.half = half;
        if constexpr (F != wd::Format::e4m3_b128) raw.scale = kDeadScale;
        if (!row) return raw;  // dead column: zero operands, never stored
        const unsigned k = k0 + 16U * half;
        const std::uint8_t* block = row + std::size_t{k / B::elements} * B::bytes;
        if constexpr (F == wd::Format::e4m3_b128) {
            using W = lowbit_f16::WordsG;  // the 132-byte stride keeps scale and payload 4-byte aligned
            raw.scale = *(W*)block;
            const std::uint8_t* q = block + B::payload + k % B::elements;
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) raw.c[i] = *(W*)(q + 4U * i);
        } else {
            raw.scale = block[0];
            const std::uint8_t* q = block + B::payload + (k % B::elements) / 2U;  // byte aligned only
            __builtin_memcpy(&raw.c[0], q, 4U);
            __builtin_memcpy(&raw.c[1], q + 4U, 4U);
        }
        return raw;
    }

    // dst = the row's dword 8 half; half 0 alone stores the multiplier word (one writer; the tile's barrier orders it).
    __device__ __forceinline__ static void publish(const Raw& raw, unsigned, std::uint32_t* dst) {
        using U4 = weight::hip::gfx1151::U4;
        std::uint32_t words[8];
        if constexpr (F == wd::Format::e4m3_b128) {
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) microscaled_f16::e4m3_pairs(raw.c[i], words + 2U * i);
        } else {
            microscaled_f16::e2m1_pairs(raw.c[0], words);
            microscaled_f16::e2m1_pairs(raw.c[1], words + 4);
        }
        *reinterpret_cast<U4*>(dst) = U4{words[0], words[1], words[2], words[3]};
        *reinterpret_cast<U4*>(dst + 4U) = U4{words[4], words[5], words[6], words[7]};
        if (raw.half == 0U) {
            if constexpr (F == wd::Format::e4m3_b128)
                dst[kScaleWord] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(float, raw.scale) * 256.0F);
            else
                dst[kScaleWord] = raw.scale == kDeadScale
                    ? 0U : __builtin_bit_cast(std::uint32_t, weight::scalar_float::e8m0(static_cast<std::uint8_t>(raw.scale)));
        }
    }

    __device__ __forceinline__ static float scale(const std::uint32_t* row) { return __builtin_bit_cast(float, row[kScaleWord]); }
};
#endif

}  // namespace strix::core::decoded_f16

#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"  // STRIX_HIP_WMMA_F16 (tile core)
#include "strix/hip/legacy_launch.hpp"      // STRIX_HIP_LAUNCH, LaunchRequirement::Rdna3Layout
#include "core/f16_tile_gemm.hpp"

namespace strix::core::f16_tile_gemm {

// Projections of one input over weight_decode row images (e4m3_b128 / mxfp4_b32) on the 128-row projection tile:
// the Q8_0 projection core with the decoded staging trait (core/decoded_f16_staging.hpp; FAST). RoundBf16 stores the
// BF16-rounded FP32 sum (the row sweep's B(Linear) store). Each projection: weights = row image, outputs, output rows
// [rows][outputs] FP32.
template <unsigned Capacity, weight_decode::Format F, bool RoundBf16>
__global__ __launch_bounds__(kThreads)
void decoded_projection_kernel(const float* a, unsigned rows, unsigned K, std::size_t w_row_bytes,
                               Q8WeightProjectionGroup<Capacity> group) {
    const Args p{a, nullptr, K, 0U, nullptr, w_row_bytes, 0U, nullptr, 0U, 0U, rows, K, 0U, 1U};
    __shared__ Storage lds;
    q8_core<Capacity, decoded_f16::Staging<F>, RoundBf16>(p, lds, group);
}

template <weight_decode::Format F, bool RoundBf16, unsigned Capacity>
inline hipError_t gemm_decoded_projections(const float* a, unsigned rows, unsigned K,
                                           const Q8WeightProjectionGroup<Capacity>& group, hipStream_t stream) {
    static_assert(Capacity <= 32U);  // The total panel count fits unsigned.
    static_assert(decoded_f16::kStaged<F>);
    if (rows == 0U || group.count == 0U) return hipSuccess;
    if (!decoded_f16::fits_decoded(F, K, rows)) return hipErrorInvalidValue;
    const dim3 grid((group.first_panel[group.count] + 1U) / 2U, (rows + kBM - 1U) / kBM);
    const auto w_row_bytes = weight_decode::row_bytes(F, K);
    STRIX_HIP_LAUNCH(Rdna3Layout, decoded_projection_kernel<Capacity, F, RoundBf16>
                                  <<<grid, kThreads, 0, stream>>>(a, rows, K, w_row_bytes, group));
    return hipGetLastError();
}

}  // namespace strix::core::f16_tile_gemm
#endif
