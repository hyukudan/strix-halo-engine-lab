#pragma once
// Shared INT4 group-128 (compressed-tensors pack-quantized) MoE expert storage and kernel reference.
//
// Resident storage uses the native 68-byte/group row-block layout (`strix/weight/formats/int4_g128.hpp`):
//   per 128-column group: 4B little-endian FP32 scale + 64B packed offset-8 nibbles (16 x uint32_t).
// This preserves bit-exact weights for every finite BF16, F16, and F32 checkpoint scale while keeping every 16-weight
// chunk load (`core/weight_decode.hpp Chunk<Format::int4_g128>`) 4-byte aligned and group-local.
//
// Supports loading both real checkpoint layouts:
//   - Fused rank-3 expert banks (`experts.gate_up_proj_packed [E, 2*inter, latent/8]` + `down_proj_packed [E, latent, inter/8]`)
//   - Per-expert rank-2 modules (`experts.{e}.{gate,up,down}_proj.weight_packed`)
//
// Provides:
//   - exact row/matrix dequant round-trip and optional exact GGML Q4_0 export (when scales fit FP16 bit-identically)
//   - portable host/device g128 row dot (`dot_row_g128`) in exact-dequant and grouped-scale-factored modes
//   - grouped routed-expert SwiGLU + combine forward (`project_routed_experts`) matching Hy4/LatentMoE semantics
#include "core/weight_decode.hpp"
#include "strix/moe/declared_exp.hpp"
#include "strix/weight/compressed_tensors.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_G128_MOE_HD __host__ __device__ inline
#else
#define STRIX_G128_MOE_HD inline
#endif

namespace strix::moe_core::int4_g128 {

namespace fmt = ::strix::weight::int4_g128;

enum class DotMode : std::uint8_t {
    // Multiplies each dequantised weight w[c] = float(q) * s by x[c] and sums in ascending column order.
    // Bit-identical to a dense FP32 dot over the unpacked weights.
    exact_dequant,
    // Factors the per-128-group scale outside the inner 128-element nibble dot:
    //   acc += scale[g] * sum_{j=0..127}(float(q[g, j]) * x[g*128 + j]).
    grouped_scale_factored,
};

// Computes one output row dot product y = <row_blocks, x> over `cols` (a positive multiple of 128).
STRIX_G128_MOE_HD float dot_row_g128(const std::uint8_t* row_blocks,
                                     const float* x,
                                     std::size_t cols,
                                     DotMode mode = DotMode::exact_dequant) noexcept {
    if (mode == DotMode::exact_dequant) {
        float acc = 0.0F;
        for (std::size_t c = 0; c < cols; c += 16U) {
            const core::weight_decode::Chunk<weight::DecoderFormat::int4_g128> chunk(
                row_blocks, static_cast<unsigned>(c));
            for (unsigned j = 0; j < 16U; ++j) {
                acc = acc + chunk.at(j) * x[c + j];
            }
        }
        return acc;
    }

    float acc = 0.0F;
    const std::size_t groups = cols / fmt::kGroupSize;
    for (std::size_t g = 0; g < groups; ++g) {
        const std::uint8_t* block = row_blocks + g * fmt::kRowBlockBytes;
        const float scale = weight::scalar_float::u2f(fmt::read_u32_le(block));
        const float* xg = x + g * fmt::kGroupSize;
        float group_dot = 0.0F;
        for (std::size_t w = 0; w < fmt::kWordsPerGroup; ++w) {
            const std::uint32_t word = fmt::read_u32_le(block + 4U + w * 4U);
            const std::size_t base = w * fmt::kPackFactor;
            for (unsigned j = 0; j < fmt::kPackFactor; ++j) {
                group_dot = group_dot + static_cast<float>(fmt::decode_nibble(word, j)) * xg[base + j];
            }
        }
        acc = acc + group_dot * scale;
    }
    return acc;
}

// Resident native 68B/group row-block matrix [rows, cols].
struct ExpertMatrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t row_stride = 0;
    std::vector<std::uint8_t> blocks;

    [[nodiscard]] const std::uint8_t* row_ptr(std::size_t r) const noexcept {
        return blocks.data() + r * row_stride;
    }

    [[nodiscard]] weight::Status load_from_wire(std::span<const std::uint8_t> packed_bytes,
                                                std::span<const std::uint8_t> scale_bytes,
                                                fmt::ScaleDtype scale_dtype,
                                                std::size_t num_rows,
                                                std::size_t num_cols) {
        const std::size_t s_elem = fmt::scale_dtype_bytes(scale_dtype);
        if (num_rows == 0U || num_cols == 0U || num_cols % fmt::kGroupSize != 0U || s_elem == 0U) {
            return {weight::Error::unsupported_shape, "int4_g128::ExpertMatrix: invalid matrix shape or scale dtype"};
        }
        const std::size_t code_row = (num_cols / fmt::kPackFactor) * 4U;
        const std::size_t scale_row = (num_cols / fmt::kGroupSize) * s_elem;
        if (packed_bytes.size() != num_rows * code_row || scale_bytes.size() != num_rows * scale_row) {
            return {weight::Error::malformed, "int4_g128::ExpertMatrix: wire byte sizes disagree with shape"};
        }
        const std::size_t stride = fmt::row_block_bytes(num_cols);
        std::vector<std::uint8_t> packed_blocks(num_rows * stride);
        for (std::size_t r = 0; r < num_rows; ++r) {
            if (!fmt::pack_row_blocks_from_wire(
                    packed_bytes.subspan(r * code_row, code_row),
                    scale_bytes.subspan(r * scale_row, scale_row),
                    scale_dtype, num_cols,
                    std::span(packed_blocks).subspan(r * stride, stride))) {
                return {weight::Error::malformed, "int4_g128::ExpertMatrix: non-finite scale at row " + std::to_string(r)};
            }
        }
        rows = num_rows;
        cols = num_cols;
        row_stride = stride;
        blocks = std::move(packed_blocks);
        return {weight::Error::ok, {}};
    }

    [[nodiscard]] weight::Status load_from_view(const weight::CompressedInt4MatrixView& view) {
        const std::size_t s_elem = fmt::scale_dtype_bytes(view.scale_dtype);
        if (view.rows == 0U || view.cols == 0U || view.cols % fmt::kGroupSize != 0U || s_elem == 0U) {
            return {weight::Error::unsupported_shape, "int4_g128::ExpertMatrix: invalid CompressedInt4MatrixView"};
        }
        std::vector<std::uint8_t> packed(static_cast<std::size_t>(view.codes.range.bytes));
        std::vector<std::uint8_t> scales(static_cast<std::size_t>(view.scales.range.bytes));
        if (auto st = weight::read_slice(view.codes, std::as_writable_bytes(std::span(packed))); !st) return st;
        if (auto st = weight::read_slice(view.scales, std::as_writable_bytes(std::span(scales))); !st) return st;
        return load_from_wire(packed, scales, view.scale_dtype, view.rows, view.cols);
    }

    [[nodiscard]] weight::Status decode_all(std::vector<float>& out) const {
        if (rows == 0U || cols == 0U || row_stride != fmt::row_block_bytes(cols) || blocks.size() != rows * row_stride) {
            return {weight::Error::unsupported_shape, "int4_g128::ExpertMatrix: uninitialized"};
        }
        std::vector<float> dense(rows * cols);
        for (std::size_t r = 0; r < rows; ++r) {
            if (!fmt::decode_row_blocks(std::span(blocks).subspan(r * row_stride, row_stride), cols,
                                        std::span(dense).subspan(r * cols, cols))) {
                return {weight::Error::malformed, "int4_g128::ExpertMatrix: decode failed at row " + std::to_string(r)};
            }
        }
        out = std::move(dense);
        return {weight::Error::ok, {}};
    }

    // Exports this matrix losslessly to GGML Q4_0 row blocks, failing if any group scale does not fit FP16 identically.
    [[nodiscard]] weight::Status export_q4_0_exact(std::vector<std::uint8_t>& out) const {
        if (rows == 0U || cols == 0U || row_stride != fmt::row_block_bytes(cols) || blocks.size() != rows * row_stride) {
            return {weight::Error::unsupported_shape, "int4_g128::ExpertMatrix: uninitialized"};
        }
        const std::size_t groups = cols / fmt::kGroupSize;
        const std::size_t q4_row = fmt::q4_0_row_bytes(cols);
        std::vector<std::uint8_t> q4(rows * q4_row);
        std::vector<std::uint8_t> wire_codes(groups * fmt::kCodeBytesPerGroup);
        std::vector<std::uint8_t> wire_scales(groups * 4U);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::uint8_t* rp = row_ptr(r);
            for (std::size_t g = 0; g < groups; ++g) {
                const std::uint8_t* blk = rp + g * fmt::kRowBlockBytes;
                std::memcpy(wire_scales.data() + g * 4U, blk, 4U);
                std::memcpy(wire_codes.data() + g * fmt::kCodeBytesPerGroup, blk + 4U, fmt::kCodeBytesPerGroup);
            }
            if (!fmt::convert_wire_row_to_q4_0_exact(wire_codes, wire_scales, fmt::ScaleDtype::f32, cols,
                                                     std::span(q4).subspan(r * q4_row, q4_row))) {
                return {weight::Error::unsupported_arithmetic,
                        "int4_g128::ExpertMatrix: scale at row " + std::to_string(r) +
                            " cannot convert losslessly to FP16 Q4_0"};
            }
        }
        out = std::move(q4);
        return {weight::Error::ok, {}};
    }
};

// Resident native 68B/group MoE expert bank for one layer (supports fused gate_up + down and split per-expert loading).
// Memory layout:
//   gate_up: [experts, 2 * intermediate, latent] in row-block bytes (rows [0, inter) = gate, [inter, 2*inter) = up)
//   down:    [experts, latent, intermediate] in row-block bytes
struct ExpertBank {
    std::size_t experts = 0;
    std::size_t latent = 0;
    std::size_t intermediate = 0;
    ExpertMatrix gate_up;
    ExpertMatrix down;

    [[nodiscard]] const std::uint8_t* gate_row(std::size_t expert, std::size_t r) const noexcept {
        return gate_up.row_ptr(expert * (2U * intermediate) + r);
    }
    [[nodiscard]] const std::uint8_t* up_row(std::size_t expert, std::size_t r) const noexcept {
        return gate_up.row_ptr(expert * (2U * intermediate) + intermediate + r);
    }
    [[nodiscard]] const std::uint8_t* down_row(std::size_t expert, std::size_t r) const noexcept {
        return down.row_ptr(expert * latent + r);
    }

    // Loads from fused rank-3 compressed-tensors banks (`experts.gate_up_proj_packed` + `experts.down_proj_packed`).
    [[nodiscard]] weight::Status load_fused(const weight::CompressedInt4ExpertBankView& gate_up_bank,
                                            const weight::CompressedInt4ExpertBankView& down_bank) {
        if (!gate_up_bank.fused_gate_up || (gate_up_bank.rows % 2U) != 0U ||
            gate_up_bank.experts == 0U || gate_up_bank.experts != down_bank.experts) {
            return {weight::Error::unsupported_shape, "int4_g128::ExpertBank: incompatible fused gate_up / down banks"};
        }
        const std::size_t E = gate_up_bank.experts;
        const std::size_t inter = gate_up_bank.rows / 2U;
        const std::size_t lat = gate_up_bank.cols;
        if (down_bank.rows != lat || down_bank.cols != inter) {
            return {weight::Error::unsupported_shape, "int4_g128::ExpertBank: down_proj shape disagrees with gate_up_proj"};
        }
        weight::CompressedInt4MatrixView flat_gu;
        flat_gu.rows = E * 2U * inter;
        flat_gu.cols = lat;
        flat_gu.codes = gate_up_bank.codes;
        flat_gu.scales = gate_up_bank.scales;
        flat_gu.scale_kind = gate_up_bank.scale_kind;
        flat_gu.scale_dtype = gate_up_bank.scale_dtype;

        weight::CompressedInt4MatrixView flat_dn;
        flat_dn.rows = E * lat;
        flat_dn.cols = inter;
        flat_dn.codes = down_bank.codes;
        flat_dn.scales = down_bank.scales;
        flat_dn.scale_kind = down_bank.scale_kind;
        flat_dn.scale_dtype = down_bank.scale_dtype;

        ExpertMatrix gu_mat, dn_mat;
        if (auto st = gu_mat.load_from_view(flat_gu); !st) return st;
        if (auto st = dn_mat.load_from_view(flat_dn); !st) return st;
        experts = E;
        latent = lat;
        intermediate = inter;
        gate_up = std::move(gu_mat);
        down = std::move(dn_mat);
        return {weight::Error::ok, {}};
    }

    // Loads from per-expert rank-2 views (`experts.{e}.{gate_proj,up_proj,down_proj}.weight_packed`).
    [[nodiscard]] weight::Status load_per_expert(std::span<const weight::CompressedInt4MatrixView> gate_views,
                                                 std::span<const weight::CompressedInt4MatrixView> up_views,
                                                 std::span<const weight::CompressedInt4MatrixView> down_views) {
        if (gate_views.empty() || gate_views.size() != up_views.size() || gate_views.size() != down_views.size()) {
            return {weight::Error::unsupported_shape, "int4_g128::ExpertBank: per-expert view count mismatch"};
        }
        const std::size_t E = gate_views.size();
        const std::size_t inter = gate_views[0].rows;
        const std::size_t lat = gate_views[0].cols;
        if (inter == 0U || lat == 0U || inter % fmt::kGroupSize != 0U || lat % fmt::kGroupSize != 0U) {
            return {weight::Error::unsupported_shape, "int4_g128::ExpertBank: dimensions must be positive multiples of 128"};
        }
        const std::size_t gu_stride = fmt::row_block_bytes(lat);
        const std::size_t dn_stride = fmt::row_block_bytes(inter);

        ExpertMatrix gu_mat, dn_mat;
        gu_mat.rows = E * 2U * inter;
        gu_mat.cols = lat;
        gu_mat.row_stride = gu_stride;
        gu_mat.blocks.resize(gu_mat.rows * gu_stride);

        dn_mat.rows = E * lat;
        dn_mat.cols = inter;
        dn_mat.row_stride = dn_stride;
        dn_mat.blocks.resize(dn_mat.rows * dn_stride);

        for (std::size_t e = 0; e < E; ++e) {
            if (gate_views[e].rows != inter || gate_views[e].cols != lat ||
                up_views[e].rows != inter || up_views[e].cols != lat ||
                down_views[e].rows != lat || down_views[e].cols != inter) {
                return {weight::Error::unsupported_shape,
                        "int4_g128::ExpertBank: shape mismatch at expert " + std::to_string(e)};
            }
            ExpertMatrix g_e, u_e, d_e;
            if (auto st = g_e.load_from_view(gate_views[e]); !st) return st;
            if (auto st = u_e.load_from_view(up_views[e]); !st) return st;
            if (auto st = d_e.load_from_view(down_views[e]); !st) return st;
            std::memcpy(gu_mat.blocks.data() + (e * 2U * inter) * gu_stride, g_e.blocks.data(), g_e.blocks.size());
            std::memcpy(gu_mat.blocks.data() + (e * 2U * inter + inter) * gu_stride, u_e.blocks.data(), u_e.blocks.size());
            std::memcpy(dn_mat.blocks.data() + (e * lat) * dn_stride, d_e.blocks.data(), d_e.blocks.size());
        }
        experts = E;
        latent = lat;
        intermediate = inter;
        gate_up = std::move(gu_mat);
        down = std::move(dn_mat);
        return {weight::Error::ok, {}};
    }
};

// Runs routed MoE forward for `num_rows` tokens with `top_k` active experts per row:
//   for each (r, k):
//     e = expert_ids[r * top_k + k], w = route_weights[r * top_k + k]
//     g[i] = <W_gate[e, i], x[r]>, u[i] = <W_up[e, i], x[r]>
//     act[i] = declared_swiglu(g[i], u[i], swiglu_limit)   (pass +inf for unclamped SwiGLU)
//     y[j] = <W_down[e, j], act>
//     out[r, j] += w * y[j]
[[nodiscard]] inline weight::Status project_routed_experts(const ExpertBank& bank,
                                                           std::span<const float> x_rows,
                                                           std::span<const std::uint32_t> expert_ids,
                                                           std::span<const float> route_weights,
                                                           std::size_t num_rows,
                                                           std::size_t top_k,
                                                           float swiglu_limit,
                                                           std::span<float> out_rows,
                                                           DotMode mode = DotMode::exact_dequant) {
    if (bank.experts == 0U || bank.latent == 0U || bank.intermediate == 0U) {
        return {weight::Error::unsupported_shape, "project_routed_experts: uninitialized bank"};
    }
    if (num_rows == 0U || top_k == 0U ||
        x_rows.size() != num_rows * bank.latent ||
        expert_ids.size() != num_rows * top_k ||
        route_weights.size() != num_rows * top_k ||
        out_rows.size() != num_rows * bank.latent) {
        return {weight::Error::unsupported_shape, "project_routed_experts: tensor dimension mismatch"};
    }
    std::vector<float> act(bank.intermediate);
    for (std::size_t r = 0; r < num_rows; ++r) {
        const float* xr = x_rows.data() + r * bank.latent;
        float* out_r = out_rows.data() + r * bank.latent;
        for (std::size_t j = 0; j < bank.latent; ++j) out_r[j] = 0.0F;
        for (std::size_t k = 0; k < top_k; ++k) {
            const std::uint32_t e = expert_ids[r * top_k + k];
            if (e >= bank.experts) {
                return {weight::Error::unsupported_shape, "project_routed_experts: expert id out of range"};
            }
            const float rw = route_weights[r * top_k + k];
            for (std::size_t i = 0; i < bank.intermediate; ++i) {
                const float g = dot_row_g128(bank.gate_row(e, i), xr, bank.latent, mode);
                const float u = dot_row_g128(bank.up_row(e, i), xr, bank.latent, mode);
                act[i] = moe::declared_math::swiglu_clamped(g, u, swiglu_limit);
            }
            for (std::size_t j = 0; j < bank.latent; ++j) {
                const float y = dot_row_g128(bank.down_row(e, j), act.data(), bank.intermediate, mode);
                out_r[j] = out_r[j] + rw * y;
            }
        }
    }
    return {weight::Error::ok, {}};
}

}  // namespace strix::moe_core::int4_g128

#undef STRIX_G128_MOE_HD
