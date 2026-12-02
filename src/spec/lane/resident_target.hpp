#pragma once

#include "strix/device/runtime.hpp"
#include "strix/serve/device_decode_readback.hpp"
#include "strix/lowprec/moe_projection.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "spec/dspark/device/markov_head_device.hpp"

#if defined(__HIPCC__)
#include "core/gemv_rows.hpp"
#include "core/lowprec_hip/q6p32.hpp"
#else
#include "cuda/core/lowprec/row_weight.cuh"
#include "strix/cuda_core/types.hpp"
#endif

#include <span>
#include <stdexcept>

namespace strix::spec {

// Both draft families borrow the target's stream and committed state. The
// native decoder owns all the buffers until the draft instance is destroyed.
template <class Decoder>
class ResidentDFlashTarget {
    using Model = typename Decoder::Model;
public:
    explicit ResidentDFlashTarget(Decoder& target) : target_(&target) {}

    [[nodiscard]] lowprec::TensorWeight draft_tensor_format() const { return target_->tensor_formats_.drafter; }
    [[nodiscard]] lowprec::TensorSchedule draft_tensor_schedule() const {
        return target_->tensor_formats_.draft_schedule;
    }
    [[nodiscard]] device::native::Stream stream() const { return target_->stream_.get(); }
    [[nodiscard]] unsigned max_rows() const { return target_->max_rows_; }
    void dense(const float* input, unsigned width, unsigned rows, std::span<const core::Bf16RowProjection> projections,
               device::native::Stream stream) {
        target_->backend_.dense(input, width, rows, projections, stream);
    }
    [[nodiscard]] serve::DeviceSideStream& side_stream() const noexcept { return target_->backend_.programs().side_stream(); }
    [[nodiscard]] const std::uint16_t* embed_table() const { return Model::embed(target_->weights_).data(); }
    [[nodiscard]] const std::uint16_t* embed_norm() const { return Model::embed_norm(target_->weights_).data(); }
    [[nodiscard]] static float embed_eps() { return Model::draft_embed_epsilon; }
    void head(const float* rows, unsigned count, float* logits) {
        target_->project_head(rows, std::span<float>(logits, std::size_t{count} * Model::output_vocabulary), false, count);
    }
#if defined(__HIPCC__)
    [[nodiscard]] q6p::Tensor prepare_selector_w6() {
        if (target_->has_tensor_head())
            return target_->tensor_weights_->head->w6_weights();
        auto& packed = target_->selector_w6_head_;
        if (!packed) {
            using Image = lowprec::hip_backend::w6::ResidentImage;
            const auto& weights = target_->weights_;
            if (!weights.compact_head_bound() || weights.bf16_bound()) {
                packed = Image::from_device_bf16(Model::unembed(weights), Model::output_vocabulary, Model::hidden_width, stream());
            } else {
                const auto& head = weights.compact_head();
                if (head.storage == weight::kQ8WeightStorage && head.rows >= Model::output_vocabulary &&
                    head.columns == Model::hidden_width && head.row_bytes == weight::Q8Storage::row_bytes(Model::hidden_width))
                    packed = Image::from_device_q8(head.bytes, Model::output_vocabulary, Model::hidden_width, stream());
            }
        }
        return packed ? packed->view() : q6p::Tensor{};
    }
#endif
    [[nodiscard]] static unsigned vocab_out() { return Model::output_vocabulary; }
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const { return target_->committed_taps(); }

    [[nodiscard]] std::span<const std::uint16_t> lane_taps(unsigned slot, unsigned position) const {
        return target_->cohort_committed_taps(slot, position);
    }
    [[nodiscard]] std::uint64_t lane_sequence(unsigned slot) const {
        return target_->cohort_tap_sequence(slot);
    }

    // Both small-row dense bindings keep a rounded projection's arithmetic
    // per live row. Cap the graph's padding at the backend's short-row limit.
    [[nodiscard]] static constexpr unsigned graph_context_rows() {
#if defined(__HIPCC__)
        return core::gemv_rows::max_rows;
#else
        return cuda_core::kMaxShortRows;
#endif
    }
    [[nodiscard]] std::uint64_t graph_identity() const { return target_->resident_draft_identity(); }

    [[nodiscard]] auto draft_projection_binding() const noexcept
        requires requires(const Decoder& decoder) { decoder.backend_.draft_projection_binding(); } {
        return target_->backend_.draft_projection_binding();
    }

private:
    Decoder* target_;
};

template <class Decoder>
class ResidentDSparkTarget {
    using Model = typename Decoder::Model;
public:
    // The target outlives the drafter, as it also owns the stream and target weights.
    ResidentDSparkTarget(Decoder& target) : target_(target) {}
    [[nodiscard]] device::native::Stream stream() const { return target_.stream_.get(); }
    [[nodiscard]] unsigned max_rows() const { return target_.max_rows_; }
    [[nodiscard]] bool row_window() const {
        return Model::dspark_row_window();
    }
    void dense(const float* input, unsigned width, unsigned rows, std::span<const core::Bf16RowProjection> projections) {
        target_.backend_.dense(input, width, rows, projections);
    }
    [[nodiscard]] auto embed_table() const { return Model::embed(target_.weights_); }
    [[nodiscard]] auto embed_norm() const { return Model::embed_norm(target_.weights_); }
    void head(const float* rows, std::span<float> logits, unsigned count) {
        target_.project_head(rows, logits, false, count);
    }
#if defined(__HIPCC__)
    [[nodiscard]] bool admits_draft_graph() const { return target_.backend_.programs().admits_draft_graph(); }
    [[nodiscard]] std::uint64_t graph_identity() const { return target_.resident_draft_identity(); }
#endif
    [[nodiscard]] auto committed_taps() const { return target_.committed_taps(); }
    [[nodiscard]] auto slot0_sequence() const { return target_.slot0_sequence(); }
    [[nodiscard]] auto cohort_draft_tap_rows() const { return target_.cohort_draft_tap_rows(); }
    [[nodiscard]] auto cohort_tap_sequence(unsigned slot) const { return target_.cohort_tap_sequence(slot); }
    [[nodiscard]] auto cohort_committed_taps(unsigned slot, unsigned position) const {
        return target_.cohort_committed_taps(slot, position);
    }

    template <class Fold>
    void with_fold_head(Fold run) const {
        using namespace core::markov_device;
        if (target_.has_tensor_head()) {
            const auto& head = *target_.tensor_weights_->head;
#if defined(__HIPCC__)
            if (const auto view = head.w6_weights(); view.base) {
                run(lowprec::hip_backend::w6::ScalarMatrix{view});
                return;
            }
#else
            if (const auto view = head.w6_weights(); view.base) {
                run(cuda::core::lowprec::Q6P32ScalarMatrix{view});
                return;
            }
#endif
            if (!lowprec::tensor_weight_row_scaled(head.format()))
                throw std::invalid_argument("DSpark tensor head fold requires Q6P32 or a row-scaled head");
            run(head.scalar_weights());
            return;
        }
        if (target_.weights_.compact_head_bound() && !target_.weights_.bf16_bound()) {
            const auto& head = target_.weights_.compact_head();
            const auto stride = static_cast<std::size_t>(head.row_bytes);
            if (head.storage == weight::kSP4TWeightStorage)
                throw std::invalid_argument("resident drafter: the head fold has no strix.sp4t reader");
            if (head.storage == weight::kQ4G64WeightStorage)
                run(LowBitMatrix<weight::Q4G64Storage>{head.bytes.data(), stride});
            else if (head.storage == weight::kQ6G64WeightStorage)
                run(LowBitMatrix<weight::Q6G64Storage>{head.bytes.data(), stride});
            else
                run(Q8Matrix{head.bytes.data(), stride});
        } else {
            run(Bf16Matrix{Model::unembed(target_.weights_).data(), Model::hidden_width});
        }
    }

private:
    Decoder& target_;
};

}  // namespace strix::spec
