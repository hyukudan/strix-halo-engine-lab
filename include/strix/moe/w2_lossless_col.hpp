#pragma once

#include <strix/moe/mxfp4_soa.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::moe {

// Two output rows share one byte per input column and retain two scales per block.
static_assert(kMxfp4BlockElements == 2 * kMxfp4CodeBytesPerBlock);
static_assert(kMxfp4ScaleBytesPerBlock == 1);

// Launch indices are unsigned. Check the combined allocation before multiplying.
[[nodiscard]] constexpr bool valid_w2_lossless_col_layout(
    std::size_t experts, std::size_t mid, std::size_t out,
    std::size_t codes, std::size_t scales, std::size_t total) noexcept {
    constexpr auto limit = std::numeric_limits<unsigned>::max();
    if (!experts || experts > limit || !mid || mid > limit || mid % kMxfp4BlockElements ||
        !out || out > limit || out % 2U)
        return false;
    const auto groups = mid / kMxfp4BlockElements;
    if (experts > SIZE_MAX / kMxfp4B17BlockBytes / out / groups) return false;
    const auto blocks = experts * out * groups;
    return codes == blocks * kMxfp4CodeBytesPerBlock && scales == blocks &&
           total == blocks * kMxfp4B17BlockBytes;
}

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

// Contiguous codes, base[E,D], delta[E,ceil(G/4),D], raw[exceptions,G].
// The checked SOA scale count bounds both metadata planes together (G >= 16)
// and the raw plane separately. Only the final addition can exceed size_t.
struct W2S2Layout {
    const W2LosslessColLayout col;
    const std::size_t groups, delta_rows, exceptions;
    const std::size_t base_offset, delta_offset, raw_offset, total_bytes;

    W2S2Layout(const W2LosslessColLayout& layout, std::size_t count)
        : col(layout), groups(checked_groups(col)), delta_rows((groups + 3) / 4),
          exceptions(count), base_offset(col.codes_bytes), delta_offset(base_offset + col.soa.rows),
          raw_offset(delta_offset + delta_rows * col.soa.rows), total_bytes(checked_size()) {}

    [[nodiscard]] std::size_t delta_index(std::size_t e, std::size_t row, std::size_t d) const {
        if (e >= col.num_experts || row >= delta_rows || d >= col.out_dim) {
            throw std::invalid_argument("W2 S2 delta index outside plane");
        }
        return delta_offset + (e * delta_rows + row) * col.out_dim + d;
    }

private:
    static std::size_t checked_groups(const W2LosslessColLayout& layout) {
        if (layout.soa.blocks_per_row < 16) {
            throw std::invalid_argument("W2 S2 requires at least 16 groups");
        }
        return layout.soa.blocks_per_row;
    }

    [[nodiscard]] std::size_t checked_size() const {
        if (exceptions > col.soa.rows ||
            (exceptions && exceptions - 1 > std::numeric_limits<std::uint32_t>::max()) ||
            exceptions > (std::numeric_limits<std::size_t>::max() - raw_offset) / groups) {
            throw std::invalid_argument("W2 S2 invalid group count, exception count or byte size");
        }
        return raw_offset + exceptions * groups;
    }
};

struct W2S2Storage {
    W2S2Layout layout;
    std::vector<std::uint8_t> bytes;
};

[[nodiscard]] inline W2S2Storage pack_s2(const W2LosslessColLayout& col,
                                         std::span<const std::uint8_t> transposed) {
    const auto groups = col.soa.blocks_per_row;
    if (groups < 16 || transposed.size() != col.total_bytes) {
        throw std::invalid_argument("W2 S2 requires at least 16 groups and exact column storage");
    }
    std::vector<std::uint8_t> bases(col.soa.rows);
    std::size_t count = 0;
    for (std::size_t e = 0; e < col.num_experts; ++e) {
        for (std::size_t d = 0; d < col.out_dim; ++d) {
            std::uint8_t lo = 255, hi = 0;
            for (std::size_t g = 0; g < groups; ++g) {
                const auto scale = transposed[col.scales_column(e, g) + d];
                lo = std::min(lo, scale);
                hi = std::max(hi, scale);
            }
            auto& base = bases[e * col.out_dim + d];
            base = hi - lo > 3 ? 255 : lo;
            count += base == 255;
        }
    }
    const W2S2Layout s(col, count);
    std::vector<std::uint8_t> dst(s.total_bytes, 0);
    std::copy_n(transposed.data(), col.codes_bytes, dst.data());
    std::copy(bases.begin(), bases.end(), dst.data() + s.base_offset);
    std::size_t ordinal = 0;
    for (std::size_t e = 0; e < col.num_experts; ++e) {
        for (std::size_t d = 0; d < col.out_dim; ++d) {
            const auto base = bases[e * col.out_dim + d];
            if (base == 255) {
                for (unsigned i = 0; i < 4; ++i) {
                    dst[s.delta_index(e, i, d)] = static_cast<std::uint8_t>(ordinal >> (8 * i));
                }
                for (std::size_t g = 0; g < groups; ++g) {
                    dst[s.raw_offset + ordinal * groups + g] = transposed[col.scales_column(e, g) + d];
                }
                ++ordinal;
            } else {
                for (std::size_t g = 0; g < groups; ++g) {
                    const auto diff = transposed[col.scales_column(e, g) + d] - base;
                    dst[s.delta_index(e, g / 4, d)] |= static_cast<std::uint8_t>(diff << (2 * (g % 4)));
                }
            }
        }
    }
    return {s, std::move(dst)};
}

[[nodiscard]] inline std::vector<std::uint8_t> unpack_s2(const W2LosslessColLayout& col,
                                                         const W2S2Storage& packed) {
    const auto& s = packed.layout;
    const auto& src = packed.bytes;
    if (s.col.num_experts != col.num_experts || s.col.mid_dim != col.mid_dim ||
        s.col.out_dim != col.out_dim || src.size() != s.total_bytes) {
        throw std::invalid_argument("W2 S2 shape or byte size mismatch");
    }
    std::vector<std::uint8_t> dst(col.total_bytes);
    std::copy_n(src.data(), col.codes_bytes, dst.data());
    std::size_t next = 0;
    for (std::size_t e = 0; e < col.num_experts; ++e) {
        for (std::size_t d = 0; d < col.out_dim; ++d) {
            const auto base = src[s.base_offset + e * col.out_dim + d];
            if (base == 255) {
                std::uint32_t ordinal = 0;
                for (unsigned i = 0; i < 4; ++i) {
                    ordinal |= std::uint32_t{src[s.delta_index(e, i, d)]} << (8 * i);
                }
                if (ordinal != next || next >= s.exceptions) {
                    throw std::invalid_argument("W2 S2 invalid exception ordinal");
                }
                for (std::size_t i = 4; i < s.delta_rows; ++i) {
                    if (src[s.delta_index(e, i, d)] != 0) {
                        throw std::invalid_argument("W2 S2 nonzero exception padding");
                    }
                }
                for (std::size_t g = 0; g < s.groups; ++g) {
                    dst[col.scales_column(e, g) + d] = src[s.raw_offset + next * s.groups + g];
                }
                ++next;
                continue;
            }
            for (std::size_t i = 0; i < s.delta_rows; ++i) {
                unsigned bits = src[s.delta_index(e, i, d)];
                for (std::size_t j = 0; j < 4 && 4 * i + j < s.groups; ++j) {
                    const auto value = base + (bits & 3U);
                    if (value > 255) {
                        throw std::invalid_argument("W2 S2 scale overflow");
                    }
                    dst[col.scales_column(e, 4 * i + j) + d] = static_cast<std::uint8_t>(value);
                    bits >>= 2;
                }
                if (bits) {
                    throw std::invalid_argument("W2 S2 nonzero delta padding");
                }
            }
        }
    }
    if (next != s.exceptions) {
        throw std::invalid_argument("W2 S2 unused exceptions");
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
