#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "strix/moe/mxfp4_soa.hpp"

namespace strix::moe {

// Layout descriptor for transposing ReLU^2 activation-sparse W2 experts:
//   w2_row [E, out_rows, in_cols]  (MXFP4_SOA per expert, codes grouped along in_cols)
//   w2_col [E, in_cols, out_rows]  (MXFP4_SOA per expert, codes grouped along out_rows)
// When both out_rows and in_cols are positive multiples of 32, the planar codes plane
// is inherently 16B-aligned with zero extra code VRAM overhead.
struct W2ColLayout {
    std::size_t num_experts = 0;
    std::size_t out_rows = 0;
    std::size_t in_cols = 0;
    Mxfp4SoaLayout row_layout{}; // [out_rows, in_cols] per expert
    Mxfp4SoaLayout col_layout{}; // [in_cols, out_rows] per expert
    std::size_t expert_codes_bytes = 0;
    std::size_t expert_scales_bytes = 0;
    std::size_t expert_total_bytes = 0;
    std::size_t total_codes_bytes = 0;
    std::size_t total_scales_bytes = 0;
    std::size_t total_bytes = 0;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return num_experts > 0 && out_rows > 0 && in_cols > 0 &&
               row_layout.valid() && col_layout.valid() &&
               row_layout.rows == out_rows && row_layout.cols == in_cols &&
               col_layout.rows == in_cols && col_layout.cols == out_rows &&
               expert_codes_bytes == col_layout.codes_bytes &&
               expert_scales_bytes == col_layout.scales_bytes &&
               expert_total_bytes == col_layout.total_bytes &&
               total_codes_bytes == num_experts * expert_codes_bytes &&
               total_scales_bytes == num_experts * expert_scales_bytes &&
               total_bytes == total_codes_bytes + total_scales_bytes;
    }

    [[nodiscard]] constexpr bool codes_plane_16b_aligned() const noexcept {
        return col_layout.codes_plane_16b_aligned() &&
               (expert_codes_bytes % kMxfp4SoaAlignment) == 0;
    }

    [[nodiscard]] constexpr std::size_t extra_code_vram_bytes() const noexcept {
        return col_layout.codes_bytes >= row_layout.codes_bytes
                   ? num_experts * (col_layout.codes_bytes - row_layout.codes_bytes)
                   : 0;
    }

    [[nodiscard]] constexpr std::size_t expert_codes_offset(std::size_t expert) const noexcept {
        return expert * expert_codes_bytes;
    }

    [[nodiscard]] constexpr std::size_t expert_scales_offset(std::size_t expert) const noexcept {
        return expert * expert_scales_bytes;
    }

    [[nodiscard]] constexpr std::size_t col_codes_offset(std::size_t expert,
                                                         std::size_t in_col) const noexcept {
        return expert * expert_codes_bytes + in_col * col_layout.codes_row_stride;
    }

    [[nodiscard]] constexpr std::size_t col_scales_offset(std::size_t expert,
                                                          std::size_t in_col) const noexcept {
        return expert * expert_scales_bytes + in_col * col_layout.scales_row_stride;
    }
};

[[nodiscard]] inline W2ColLayout make_w2_col_layout(std::size_t num_experts,
                                                    std::size_t out_rows,
                                                    std::size_t in_cols) {
    if (num_experts == 0 || out_rows == 0 || in_cols == 0 ||
        (out_rows % kMxfp4BlockElements) != 0 || (in_cols % kMxfp4BlockElements) != 0) {
        throw std::invalid_argument(
            "sparse_w2: invalid shape (num_experts > 0, out_rows % 32 == 0, in_cols % 32 == 0)");
    }

    const Mxfp4SoaLayout row_layout = make_mxfp4_soa_layout(out_rows, in_cols);
    const Mxfp4SoaLayout col_layout = make_mxfp4_soa_layout(in_cols, out_rows);

    const std::size_t max_size = std::numeric_limits<std::size_t>::max();
    if (num_experts > max_size / col_layout.total_bytes) {
        throw std::invalid_argument("sparse_w2: byte size overflow");
    }

    return W2ColLayout{
        .num_experts = num_experts,
        .out_rows = out_rows,
        .in_cols = in_cols,
        .row_layout = row_layout,
        .col_layout = col_layout,
        .expert_codes_bytes = col_layout.codes_bytes,
        .expert_scales_bytes = col_layout.scales_bytes,
        .expert_total_bytes = col_layout.total_bytes,
        .total_codes_bytes = num_experts * col_layout.codes_bytes,
        .total_scales_bytes = num_experts * col_layout.scales_bytes,
        .total_bytes = num_experts * col_layout.total_bytes,
    };
}

// ---------------------------------------------------------------------------
// 1-bit nz_mask helpers (uint32_t bitsets, ceil(n_mid / 32) words per slot)
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr std::size_t mask_words(std::size_t n_mid) noexcept {
    return n_mid / 32U + (n_mid % 32U != 0U);
}

inline void set_active(std::uint32_t* mask, std::size_t idx) noexcept {
    mask[idx >> 5U] |= (std::uint32_t{1} << (idx & 31U));
}

[[nodiscard]] inline bool is_active(const std::uint32_t* mask, std::size_t idx) noexcept {
    return (mask[idx >> 5U] & (std::uint32_t{1} << (idx & 31U))) != 0U;
}

[[nodiscard]] inline std::size_t count_active(const std::uint32_t* mask,
                                              std::size_t n_mid) noexcept {
    const std::size_t full_words = n_mid >> 5U;
    const std::size_t tail_bits = n_mid & 31U;
    std::size_t total = 0;
    for (std::size_t w = 0; w < full_words; ++w) {
        total += static_cast<std::size_t>(std::popcount(mask[w]));
    }
    if (tail_bits != 0U) {
        const std::uint32_t tail_mask = (std::uint32_t{1} << tail_bits) - 1U;
        total += static_cast<std::size_t>(std::popcount(mask[full_words] & tail_mask));
    }
    return total;
}

inline void union_mask(std::uint32_t* dst, const std::uint32_t* src,
                       std::size_t n_words) noexcept {
    for (std::size_t w = 0; w < n_words; ++w) {
        dst[w] |= src[w];
    }
}

// ---------------------------------------------------------------------------
// Host/CPU reference transpose: w2_row [E, out_rows, in_cols] -> w2_col [E, in_cols, out_rows]
// ---------------------------------------------------------------------------

[[nodiscard]] inline std::uint8_t fp32_to_e2m1_nibble(float v) noexcept {
    constexpr float kMag[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const std::uint8_t sign = (v < 0.0F) ? 0x08U : 0x00U;
    const float a = std::fabs(v);
    std::uint8_t best = 0;
    float best_err = std::fabs(a - kMag[0]);
    for (std::uint8_t i = 1; i < 8; ++i) {
        const float err = std::fabs(a - kMag[i]);
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

[[nodiscard]] inline std::uint8_t e8m0_from_absmax(float absmax) noexcept {
    if (!(absmax > 0.0F)) {
        return 127U; // 2^0 = 1.0 for all-zero block
    }
    int exp = 0;
    // Choose the smallest power of two covering the maximum, including exact ties.
    if (std::frexp(static_cast<double>(absmax) / 6.0, &exp) == 0.5) --exp;
    int biased = exp + 127;
    if (biased < 0) {
        biased = 0;
    } else if (biased > 254) {
        biased = 254;
    }
    return static_cast<std::uint8_t>(biased);
}

inline void quant_mxfp4_soa_block_fp32(const float* in32,
                                       std::uint8_t* codes16_out,
                                       std::uint8_t& scale_out) noexcept {
    float absmax = 0.0F;
    for (std::size_t i = 0; i < kMxfp4BlockElements; ++i) {
        const float a = std::fabs(in32[i]);
        if (a > absmax) {
            absmax = a;
        }
    }
    const std::uint8_t scale_byte = e8m0_from_absmax(absmax);
    scale_out = scale_byte;
    const float inv_s = std::ldexp(1.0F, 127 - static_cast<int>(scale_byte));
    for (std::size_t i = 0; i < kMxfp4CodeBytesPerBlock; ++i) {
        const std::uint8_t lo = fp32_to_e2m1_nibble(in32[2 * i] * inv_s);
        const std::uint8_t hi = fp32_to_e2m1_nibble(in32[2 * i + 1] * inv_s);
        codes16_out[i] = static_cast<std::uint8_t>(lo | (hi << 4U));
    }
}

// Transpose planar MXFP4_SOA experts from row-major w2_row [E, out_rows, in_cols]
// to column-major w2_col [E, in_cols, out_rows] by dequantizing each 32-element
// block along in_cols and re-quantizing 32-element blocks along out_rows.
inline void transpose_mxfp4_row_to_col(std::span<const std::uint8_t> row_codes,
                                       std::span<const std::uint8_t> row_scales,
                                       std::span<std::uint8_t> col_codes_out,
                                       std::span<std::uint8_t> col_scales_out,
                                       const W2ColLayout& layout) {
    if (!layout.valid()) {
        throw std::invalid_argument("transpose_mxfp4_row_to_col: invalid layout");
    }
    if (row_codes.size() != layout.total_codes_bytes ||
        row_scales.size() != layout.total_scales_bytes ||
        col_codes_out.size() != layout.total_codes_bytes ||
        col_scales_out.size() != layout.total_scales_bytes) {
        throw std::invalid_argument("transpose_mxfp4_row_to_col: buffer size mismatch");
    }

    const std::size_t in_cols = layout.in_cols;
    const std::size_t row_blocks = layout.row_layout.blocks_per_row;
    const std::size_t col_blocks = layout.col_layout.blocks_per_row;

    float block32[kMxfp4BlockElements]{};

    for (std::size_t e = 0; e < layout.num_experts; ++e) {
        const std::uint8_t* src_codes = row_codes.data() + e * layout.expert_codes_bytes;
        const std::uint8_t* src_scales = row_scales.data() + e * layout.expert_scales_bytes;
        std::uint8_t* dst_codes = col_codes_out.data() + e * layout.expert_codes_bytes;
        std::uint8_t* dst_scales = col_scales_out.data() + e * layout.expert_scales_bytes;

        for (std::size_t k = 0; k < in_cols; ++k) {
            const std::size_t kb = k / kMxfp4BlockElements;
            const std::size_t k_in_blk = k % kMxfp4BlockElements;
            const std::size_t byte_in_blk = k_in_blk >> 1U;
            const std::uint8_t nibble_shift = static_cast<std::uint8_t>((k_in_blk & 1U) * 4U);

            for (std::size_t rb = 0; rb < col_blocks; ++rb) {
                const std::size_t r_base = rb * kMxfp4BlockElements;
                for (std::size_t j = 0; j < kMxfp4BlockElements; ++j) {
                    const std::size_t r = r_base + j;
                    const std::size_t src_blk = r * row_blocks + kb;
                    const std::uint8_t packed =
                        src_codes[src_blk * kMxfp4CodeBytesPerBlock + byte_in_blk];
                    const std::uint8_t nibble =
                        static_cast<std::uint8_t>((packed >> nibble_shift) & 0x0FU);
                    const float s = e8m0_to_fp32(src_scales[src_blk]);
                    block32[j] = e2m1_nibble_to_fp32(nibble) * s;
                }

                const std::size_t dst_blk = k * col_blocks + rb;
                quant_mxfp4_soa_block_fp32(
                    block32,
                    dst_codes + dst_blk * kMxfp4CodeBytesPerBlock,
                    dst_scales[dst_blk]);
            }
        }
    }
}

} // namespace strix::moe
