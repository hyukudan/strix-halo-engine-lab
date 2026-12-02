#pragma once

#include "strix/env_flags.hpp"
#include "strix/serve/resident_head_policy.hpp"
#include "core/screened_head_candidates.hpp"
#include "strix/lowprec/row_weight.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/weight/resident_slices.hpp"

#include <array>
#include <limits>

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "core/resident_q8_rows.hpp"
#include "cuda/core/dense/bf16_row_abi.hpp"
#include "cuda/core/dense/rows_bf16_epilogue.cuh"

#include <cmath>
#endif

namespace strix::serve {

inline bool resident_batched_head_enabled() {
    static const bool enabled = envcfg::flag("STRIX_RESIDENT_BATCHED_HEAD", true, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr unsigned kLegacyResidentScreenRows = 32U;

[[nodiscard]] inline unsigned resident_screen_capacity(unsigned native_capacity) {
    return resident_batched_head_enabled() ? native_capacity : kLegacyResidentScreenRows;
}

[[nodiscard]] constexpr unsigned resident_head_batches(unsigned rows, unsigned capacity) noexcept {
    return rows == 0U || capacity == 0U ? 0U : 1U + (rows - 1U) / capacity;
}

inline bool packed_candidate_head_enabled() {
    static const bool enabled = envcfg::flag("STRIX_RESIDENT_PACKED_HEAD_SCREEN", true, EnvFlagMatch::exact);
    return enabled;
}

inline bool supports_packed_candidate_head(lowprec::TensorWeight format) {
    return format == lowprec::TensorWeight::int8_row || format == lowprec::TensorWeight::w6_group32;
}

inline core::screened_head_candidates::View packed_candidate_rows(const weight::ResidentMatrixView& matrix,
                                                                  lowprec::TensorWeight format) {
    namespace packed = core::screened_head_candidates;
    if (format == lowprec::TensorWeight::w6_group32) {
        if (matrix.rows > std::numeric_limits<unsigned>::max() || matrix.columns > std::numeric_limits<unsigned>::max())
            return {};
        const auto inputs = static_cast<unsigned>(matrix.columns);
        const auto rows = static_cast<unsigned>(matrix.rows);
#if defined(__HIPCC__)
        const bool tiled = matrix.storage == lowprec::w6::kTiledStorage;
#else
        constexpr bool tiled = false;
#endif
        const auto stride = tiled ? 0U : lowprec::w6::storage_bytes(1U, inputs);
        const auto bytes = lowprec::w6::storage_bytes(tiled ? lowprec::w6::tiled_outputs(rows) : rows, inputs);
        if (bytes != 0U && bytes <= matrix.bytes.size() && matrix.row_bytes == stride)
            return {matrix.bytes.data(), nullptr, packed::Format::q6p32, tiled};
    }
    if (format == lowprec::TensorWeight::int8_row) {
        const auto layout = lowprec::row_weight_image_layout(lowprec::int8_row_weight, matrix.rows, matrix.columns);
        if (layout.bytes != 0U && layout.bytes <= matrix.bytes.size() && matrix.row_bytes == matrix.columns)
            return {matrix.bytes.data(), reinterpret_cast<const float*>(matrix.bytes.data() + layout.scale_offset),
                    packed::Format::int8_row};
    }
    return {};
}

enum class ResidentHeadPath { screened, bf16, wide_bf16, compact, tensor, per_row };
inline constexpr std::array kResidentHeadPaths{"screened", "bf16", "wide-bf16-mma3", "compact", "tensor", "per-row"};

inline bool resident_head_receipt_enabled() {
    static const bool enabled = envcfg::flag("STRIX_RESIDENT_HEAD_RECEIPT", false, EnvFlagMatch::exact);
    return enabled;
}

#if defined(__CUDACC__) && !defined(__HIPCC__)

inline cudaError_t enqueue_cuda_resident_bf16_head(const float* input, unsigned rows,
    const core::Bf16HeadShape& shape, unsigned pitch, const std::uint16_t* weights, std::span<float> logits,
    cudaStream_t stream, bool wide_mma = false) {
    if (!input || !weights || rows == 0U || shape.input_width == 0U || shape.live_outputs == 0U ||
        shape.live_outputs > shape.stored_outputs || pitch < shape.live_outputs ||
        logits.size() < shape.live_outputs || rows - 1U > (logits.size() - shape.live_outputs) / pitch ||
        !(shape.softcap > 0.0F) || !std::isfinite(shape.softcap))
        return cudaErrorInvalidValue;

    const auto tiled = resident_cuda_mma_head_outputs(shape.input_width, shape.live_outputs, shape.stored_outputs);
    const bool live_mma = tiled == shape.live_outputs;
    const bool padded_mma = wide_mma && rows > kResidentWideHeadRows && tiled != 0U && pitch == tiled &&
        rows <= cuda_core::kMaxDecodeRows && rows <= logits.size() / pitch;
    if (!live_mma && !padded_mma) {
        // Keep the FP32 chain of the single-row head for an unaligned live vocabulary.
        return cuda_core::dense_bf16_fp32_softcap_rows(weights, input, logits.data(), shape.input_width,
            shape.live_outputs, rows, pitch, shape.softcap, stream);
    }

    // The tile reads only resident weight rows. Argmax and score readers use live_outputs.
    if (pitch != tiled || rows > logits.size() / pitch) return cudaErrorInvalidValue;
    const cuda_core::DenseWeight weight{weights, cuda_core::WeightFormat::bf16, tiled, shape.input_width};
    return core::enqueue_bf16_softcap_head(rows, {weights, tiled, logits.data()}, shape.softcap, stream,
        [&](std::span<const core::Bf16RowProjection>) {
            float* output = logits.data();
            return rows > cuda_core::kMaxShortRows
                ? cuda_core::dense_bf16_mma3_rows_wide(&weight, &output, 1, input, rows, false, stream)
                : cuda_core::dense_rows(weight, input, output, rows, nullptr, stream, cuda_core::DenseArith::mma3);
        });
}

inline cudaError_t enqueue_cuda_resident_compact_head(const weight::ResidentMatrixView& matrix, unsigned live,
    unsigned pitch, const float* input, unsigned rows, std::span<float> scores, float cap, cudaStream_t stream,
    core::LowBitArithmetic arithmetic) {
    if (!head::pitched_rows_fit(rows, live, pitch, matrix.rows, scores.size()) || !(cap > 0.0F) || !std::isfinite(cap))
        return cudaErrorInvalidValue;
    if (matrix.storage == weight::kSP4TWeightStorage)
        return core::enqueue_resident_q8_softcap_head(matrix, pitch, input, rows, scores, cap, stream, arithmetic);

    if (!core::valid_resident_q8_rows(matrix, pitch, input, rows, scores.data())) return cudaErrorInvalidValue;
    const auto width = static_cast<unsigned>(matrix.columns);
    const cuda_core::DenseWeight weights{matrix.bytes.data(), cuda_core::WeightFormat::q8_0, pitch, width};
    // Choose the reduction using the live shape. Rounding the pitch to a tile boundary must not select MMA.
    const auto math = cuda_core::detail::bf16_mma3_tile(width, live)
        ? cuda_core::DenseArith::mma3 : cuda_core::DenseArith::fp32;
    const auto status = cuda_core::dense_rows(weights, input, scores.data(), rows, nullptr, stream, math);
    if (status != cudaSuccess) return status;
    return core::enqueue_bf16_head_softcap(rows, pitch, scores.data(), cap, stream);
}

#endif

}  // namespace strix::serve
