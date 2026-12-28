#pragma once

#include <strix/moe/mxfp4_soa.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::moe {

// Two output rows share one byte per input column and retain two scales per block.
static_assert(kMxfp4BlockElements == 2 * kMxfp4CodeBytesPerBlock);
static_assert(kMxfp4ScaleBytesPerBlock == 1);

struct W2LosslessColLayout {
    const std::size_t num_experts;
    const std::size_t mid_dim;
    const std::size_t out_dim;
    const Mxfp4SoaLayout soa;
    const std::size_t codes_bytes;
    const std::size_t scales_bytes;
    const std::size_t total_bytes;

    W2LosslessColLayout(std::size_t experts, std::size_t mid, std::size_t out)
        : num_experts(experts), mid_dim(mid), out_dim(out),
          soa(make_mxfp4_soa_layout(checked_rows(experts, out), mid)),
          codes_bytes(experts * (out / 2) * mid),
          scales_bytes(experts * out * (mid / kMxfp4BlockElements)),
          total_bytes(codes_bytes + scales_bytes) {
        if (codes_bytes != soa.codes_bytes || scales_bytes != soa.scales_bytes ||
            total_bytes != soa.total_bytes) {
            throw std::logic_error("W2 column planes must match MXFP4_SOA sizes");
        }
    }

    // [expert, mid, out/2] followed by [expert, mid/32, out].
    [[nodiscard]] std::size_t codes_column(std::size_t e, std::size_t k) const noexcept {
        return (e * mid_dim + k) * (out_dim / 2);
    }

    [[nodiscard]] std::size_t scales_column(std::size_t e, std::size_t block) const noexcept {
        return codes_bytes + (e * soa.blocks_per_row + block) * out_dim;
    }

private:
    static std::size_t checked_rows(std::size_t experts, std::size_t out) {
        if (!experts || !out || out % 2 || experts > std::numeric_limits<std::size_t>::max() / out) {
            throw std::invalid_argument("W2 requires positive experts and even positive output width within range");
        }
        return experts * out;
    }
};

// Host staging only. Upload the returned buffer in place of the original SOA allocation.
[[nodiscard]] inline std::vector<std::uint8_t> transpose_w2_lossless_col(
    const W2LosslessColLayout& layout, std::span<const std::uint8_t> source) {
    const auto src = make_mxfp4_soa_view(source, layout.soa.rows, layout.mid_dim);
    std::vector<std::uint8_t> dst(layout.total_bytes);
    const auto stride = layout.soa.codes_row_stride;
    for (std::size_t e = 0; e < layout.num_experts; ++e) {
        for (std::size_t r = 0; r < layout.out_dim; r += 2) {
            const auto row = e * layout.out_dim + r;
            for (std::size_t b = 0; b < layout.soa.blocks_per_row; ++b) {
                const auto s = layout.scales_column(e, b) + r;
                dst[s] = src.scales[row * layout.soa.blocks_per_row + b];
                dst[s + 1] = src.scales[(row + 1) * layout.soa.blocks_per_row + b];
            }
            for (std::size_t j = 0; j < stride; ++j) {
                const auto a = src.codes[row * stride + j];
                const auto b = src.codes[(row + 1) * stride + j];
                dst[layout.codes_column(e, 2 * j) + r / 2] =
                    static_cast<std::uint8_t>((a & 15U) | ((b & 15U) << 4));
                dst[layout.codes_column(e, 2 * j + 1) + r / 2] =
                    static_cast<std::uint8_t>((a >> 4) | (b & 0xf0U));
            }
        }
    }
    return dst;
}

// Finite decoded weights and activations. Preserve ascending input order for each FP32 dot.
[[nodiscard]] inline std::vector<float> sparse_w2_lossless_col_dot(
    const W2LosslessColLayout& layout, std::span<const std::uint8_t> weights,
    std::size_t expert, std::span<const float> x) {
    if (expert >= layout.num_experts || weights.size() != layout.total_bytes || x.size() != layout.mid_dim) {
        throw std::invalid_argument("W2 expert or buffer size mismatch");
    }
    std::vector<float> y(layout.out_dim, 0.0F);
    for (std::size_t k = 0; k < x.size(); ++k) {
        if (x[k] == 0.0F) {
            continue;
        }
        const auto codes = layout.codes_column(expert, k);
        const auto scales = layout.scales_column(expert, k / kMxfp4BlockElements);
        for (std::size_t r = 0; r < y.size(); ++r) {
            const auto packed = weights[codes + r / 2];
            const auto code = static_cast<std::uint8_t>((packed >> (4 * (r % 2))) & 15U);
            const float w = e2m1_nibble_to_fp32(code) * e8m0_to_fp32(weights[scales + r]);
            y[r] += w * x[k];
        }
    }
    return y;
}

} // namespace strix::moe
