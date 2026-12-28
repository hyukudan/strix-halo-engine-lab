#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <limits>

#include "strix/moe/mxfp4_soa.hpp"

namespace strix::moe {

// Bijective 3-plane bit-plane sizes for one 32-element MXFP4 block (16 B packed nibbles):
//   Plane 0 (sign_b3):   4 B (32 x 1-bit sign b3, LSB-first)
//   Plane 1 (coarse_b2): 4 B (32 x 1-bit coarse magnitude b2, LSB-first)
//   Plane 2 (fine_b1b0): 8 B (32 x 2-bit fine magnitude b1:b0, 4 elems/byte, LSB-first)
inline constexpr std::size_t kBitplaneSignBytesPerBlock = 4;
inline constexpr std::size_t kBitplaneCoarseBytesPerBlock = 4;
inline constexpr std::size_t kBitplaneFineBytesPerBlock = 8;

// Exact E2M1 magnitude interval midpoints and radii conditioned on coarse bit b2:
//   b2 == 0 -> {0.0, 0.5, 1.0, 1.5} => [0.0, 1.5], midpoint = 0.75, radius = 0.75
//   b2 == 1 -> {2.0, 3.0, 4.0, 6.0} => [2.0, 6.0], midpoint = 4.0,  radius = 2.0
inline constexpr float kE2m1MidB2Zero = 0.75F;
inline constexpr float kE2m1RadB2Zero = 0.75F;
inline constexpr float kE2m1MidB2One = 4.0F;
inline constexpr float kE2m1RadB2One = 2.0F;

// Conformal early-exit multipliers for: y_coarse + c_conf * err_bound <= tau.
inline constexpr float kBitplaneConfExact = 1.0F; // Exact upper bound (0 KL)
inline constexpr float kBitplaneConfFast = 0.45F; // Conformal FAST option

struct Mxfp4BitplaneBlock {
    std::array<std::uint8_t, kBitplaneSignBytesPerBlock> sign_b3{};
    std::array<std::uint8_t, kBitplaneCoarseBytesPerBlock> coarse_b2{};
    std::array<std::uint8_t, kBitplaneFineBytesPerBlock> fine_b1b0{};
};

static_assert(sizeof(Mxfp4BitplaneBlock) == kMxfp4CodeBytesPerBlock,
              "Mxfp4BitplaneBlock must match 16 B MXFP4_SOA code block size");

// Bijective split: 16 B packed E2M1 nibbles -> 3-plane Mxfp4BitplaneBlock.
constexpr void split_mxfp4_block_to_bitplanes(const std::uint8_t codes16[kMxfp4CodeBytesPerBlock],
                                              Mxfp4BitplaneBlock& out) noexcept {
    out.sign_b3.fill(0);
    out.coarse_b2.fill(0);
    out.fine_b1b0.fill(0);

    for (std::size_t e = 0; e < kMxfp4BlockElements; ++e) {
        const std::uint8_t packed = codes16[e >> 1U];
        const std::uint8_t nib = ((e & 1U) == 0U) ? (packed & 0x0FU) : ((packed >> 4U) & 0x0FU);
        const std::uint8_t b3 = (nib >> 3U) & 0x01U;
        const std::uint8_t b2 = (nib >> 2U) & 0x01U;
        const std::uint8_t b1b0 = nib & 0x03U;

        const std::size_t byte1 = e >> 3U;
        const std::size_t shift1 = e & 7U;
        out.sign_b3[byte1] = static_cast<std::uint8_t>(out.sign_b3[byte1] | (b3 << shift1));
        out.coarse_b2[byte1] = static_cast<std::uint8_t>(out.coarse_b2[byte1] | (b2 << shift1));

        const std::size_t byte2 = e >> 2U;
        const std::size_t shift2 = (e & 3U) * 2U;
        out.fine_b1b0[byte2] = static_cast<std::uint8_t>(out.fine_b1b0[byte2] | (b1b0 << shift2));
    }
}

[[nodiscard]] constexpr Mxfp4BitplaneBlock
split_mxfp4_block_to_bitplanes(std::span<const std::uint8_t, kMxfp4CodeBytesPerBlock> codes16) noexcept {
    Mxfp4BitplaneBlock out{};
    split_mxfp4_block_to_bitplanes(codes16.data(), out);
    return out;
}

// Exact inverse of split_mxfp4_block_to_bitplanes.
constexpr void reconstruct_mxfp4_block_from_bitplanes(const Mxfp4BitplaneBlock& in,
                                                      std::uint8_t codes16[kMxfp4CodeBytesPerBlock]) noexcept {
    for (std::size_t i = 0; i < kMxfp4CodeBytesPerBlock; ++i) {
        codes16[i] = 0;
    }

    for (std::size_t e = 0; e < kMxfp4BlockElements; ++e) {
        const std::size_t byte1 = e >> 3U;
        const std::size_t shift1 = e & 7U;
        const std::uint8_t b3 = (in.sign_b3[byte1] >> shift1) & 0x01U;
        const std::uint8_t b2 = (in.coarse_b2[byte1] >> shift1) & 0x01U;

        const std::size_t byte2 = e >> 2U;
        const std::size_t shift2 = (e & 3U) * 2U;
        const std::uint8_t b1b0 = (in.fine_b1b0[byte2] >> shift2) & 0x03U;

        const std::uint8_t nib = static_cast<std::uint8_t>((b3 << 3U) | (b2 << 2U) | b1b0);
        const std::size_t dst = e >> 1U;
        codes16[dst] = static_cast<std::uint8_t>(codes16[dst] | (((e & 1U) == 0U) ? nib : (nib << 4U)));
    }
}

constexpr void reconstruct_mxfp4_block_from_bitplanes(
    const Mxfp4BitplaneBlock& in,
    std::span<std::uint8_t, kMxfp4CodeBytesPerBlock> codes16) noexcept {
    reconstruct_mxfp4_block_from_bitplanes(in, codes16.data());
}

[[nodiscard]] constexpr float e2m1_coarse_midpoint(std::uint8_t b3, std::uint8_t b2) noexcept {
    const float mid = (b2 & 0x01U) ? kE2m1MidB2One : kE2m1MidB2Zero;
    return (b3 & 0x01U) ? -mid : mid;
}

[[nodiscard]] constexpr float e2m1_coarse_radius(std::uint8_t b2) noexcept {
    return (b2 & 0x01U) ? kE2m1RadB2One : kE2m1RadB2Zero;
}

struct BitplaneW1Bound {
    float y_coarse = 0.0F;
    float err_bound = 0.0F;
};

namespace bitplane_w1_detail {

// Exact non-contracted IEEE-754 binary32 multiply/add matching CUDA's
// __fmul_rn / __fadd_rn in bitplane_w1_cuda.cuh. Preventing FMA contraction
// preserves the intermediate rounding step so host and device block bounds
// stay bit-identical even under -ffp-contract=fast.
[[nodiscard]] inline float fmul_rn(float a, float b) noexcept {
    const volatile float prod = a * b;
    return prod;
}

[[nodiscard]] inline float fadd_rn(float a, float b) noexcept {
    const volatile float sum = a + b;
    return sum;
}

} // namespace bitplane_w1_detail

// Accumulate exact coarse midpoint dot product and radius error bound for one 32-element block.
// Uses sequential non-contracted FP32 multiply-add for bit-exact parity with CUDA block_bound().
[[nodiscard]] inline BitplaneW1Bound bitplane_w1_block_bound(const Mxfp4BitplaneBlock& blk,
                                                             std::uint8_t e8m0_scale,
                                                             const float x32[kMxfp4BlockElements]) noexcept {
    const float scale = e8m0_to_fp32(e8m0_scale);
    float y_coarse = 0.0F;
    float lower = 0.0F, upper = 0.0F;

    for (std::size_t e = 0; e < kMxfp4BlockElements; ++e) {
        const std::size_t byte1 = e >> 3U;
        const std::size_t shift1 = e & 7U;
        const std::uint8_t b3 = (blk.sign_b3[byte1] >> shift1) & 0x01U;
        const std::uint8_t b2 = (blk.coarse_b2[byte1] >> shift1) & 0x01U;
        const float xe = x32[e];
        // Endpoint dots include sequential FP32 accumulation error under cancellation;
        // keep non-contracted FP32 ops consistent with CUDA __fadd_rn / __fmul_rn.
        const float mid = e2m1_coarse_midpoint(b3, b2);
        const float delta = std::copysign(e2m1_coarse_radius(b2), xe);
        y_coarse = bitplane_w1_detail::fadd_rn(
            y_coarse, bitplane_w1_detail::fmul_rn(bitplane_w1_detail::fmul_rn(mid, scale), xe));
        lower = bitplane_w1_detail::fadd_rn(
            lower, bitplane_w1_detail::fmul_rn(bitplane_w1_detail::fmul_rn(mid - delta, scale), xe));
        upper = bitplane_w1_detail::fadd_rn(
            upper, bitplane_w1_detail::fmul_rn(bitplane_w1_detail::fmul_rn(mid + delta, scale), xe));
    }

    if (!std::isfinite(lower) || !std::isfinite(upper) || !std::isfinite(y_coarse))
        return {0.0F, std::numeric_limits<float>::infinity()};
    float err_bound = std::fmax(upper - y_coarse, y_coarse - lower);
    if (y_coarse + err_bound < upper || y_coarse - err_bound > lower)
        err_bound = std::nextafter(err_bound, std::numeric_limits<float>::infinity());
    return BitplaneW1Bound{
        .y_coarse = y_coarse,
        .err_bound = err_bound,
    };
}

// Early-exit upper-bound predicate: y_coarse + c_conf * err_bound <= tau.
[[nodiscard]] constexpr bool bitplane_w1_should_skip(float y_coarse, float err_bound, float tau,
                                                     float c_conf = kBitplaneConfExact) noexcept {
    return err_bound >= 0.0F && err_bound <= std::numeric_limits<float>::max() &&
           (y_coarse + c_conf * err_bound) <= tau;
}

} // namespace strix::moe
