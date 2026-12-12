#pragma once

#include "strix/device/runtime.hpp"
#include "strix/serve/device_decode_readback.hpp"
#include "strix/lowprec/moe_projection.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "spec/dspark/device/markov_head_device.hpp"
#include "strix/spec/dflash/packed_projector.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"

#if defined(__HIPCC__)
#include "core/gemv_rows.hpp"
#include "core/lowprec_hip/q6p32.hpp"
#else
#include "cuda/core/lowprec/row_weight.cuh"
#include "strix/cuda_core/types.hpp"
#endif

#include <algorithm>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec {

// Keep wide draft forwards in one batch when the borrowed target projection
// has a narrower workspace. Each slice writes the same tight row image.
template <class Dense>
void project_resident_draft_rows(const float* input, unsigned width, unsigned rows, unsigned capacity,
                                 std::span<const core::Bf16RowProjection> projections, Dense&& dense) {
    if (rows <= capacity) {
        dense(input, rows, projections);
        return;
    }
    std::vector<core::Bf16RowProjection> slice(projections.begin(), projections.end());
    for (unsigned first = 0U; first < rows;) {
        const auto take = std::min(rows - first, capacity);
        for (std::size_t i = 0U; i < slice.size(); ++i)
            slice[i].output = projections[i].output + std::size_t{first} * projections[i].outputs;
        dense(input + std::size_t{first} * width, take, slice);
        first += take;
    }
}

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
    [[nodiscard]] bool draft_selector_w6_requested() const { return target_->tensor_formats_.w6_draft_head; }
    // CUDA TURBO W8A8 row band (STRIX_*_TENSOR_W8A8=band): the drafter's 8-bit layer images bind it as well.
    [[nodiscard]] bool draft_w8a8_band() const { return target_->tensor_formats_.w8a8_band; }
    [[nodiscard]] device::native::Stream stream() const { return target_->stream_.get(); }
    [[nodiscard]] unsigned max_rows() const { return target_->max_rows_; }
    void dense(const float* input, unsigned width, unsigned rows, std::span<const core::Bf16RowProjection> projections,
               device::native::Stream stream) {
        project_resident_draft_rows(input, width, rows, max_rows(), projections,
            [&](const float* slice, unsigned take, std::span<const core::Bf16RowProjection> outputs) {
                target_->backend_.dense(slice, width, take, outputs, stream);
            });
    }
    // Draft dense rows are sliced to max_rows() above: a backend with a row-scaled dense context stages its
    // workspace and split tables for these widths before a draft graph records (a backend without one: no-op).
    void prepare_dense_capture(std::span<const unsigned> widths) {
        if constexpr (requires { target_->backend_.prepare_dense_capture(widths); })
            target_->backend_.prepare_dense_capture(widths);
    }
    [[nodiscard]] serve::DeviceSideStream& side_stream() const noexcept { return target_->backend_.programs().side_stream(); }
    [[nodiscard]] const std::uint16_t* embed_table() const { return Model::embed(target_->weights_).data(); }
    [[nodiscard]] const std::uint16_t* embed_norm() const { return Model::embed_norm(target_->weights_).data(); }
    [[nodiscard]] static float embed_eps() { return Model::draft_embed_epsilon; }
    void head(const float* rows, unsigned count, float* logits) {
        for (unsigned first = 0U; first < count;) {
            const auto take = std::min(count - first, max_rows());
            target_->project_head(rows + std::size_t{first} * Model::hidden_width,
                std::span<float>(logits + std::size_t{first} * Model::output_vocabulary,
                                 std::size_t{take} * Model::output_vocabulary), false, take);
            first += take;
        }
    }
#if defined(__HIPCC__)
    void head_slice(const float* rows, unsigned count, unsigned begin, unsigned size, float* logits) {
        if (!size || begin >= vocab_out() || size > vocab_out() - begin || target_->has_tensor_head() ||
            (target_->weights_.compact_head_bound() && !target_->weights_.bf16_bound()))
            throw std::invalid_argument("parallel draft needs a native BF16 head");
        const auto* base = Model::unembed(target_->weights_).data() + std::size_t{begin} * Model::hidden_width;
        for (unsigned first = 0U; first < count;) {
            const auto take = std::min(count - first, max_rows());
            const std::array part{core::Bf16RowProjection{base, size, logits + std::size_t{first} * size}};
            target_->backend_.check(Model::dense_rows_hip(rows + std::size_t{first} * Model::hidden_width,
                                                        Model::hidden_width, take, part, stream()));
            first += take;
        }
    }

    [[nodiscard]] q6p::Tensor prepare_selector_w6(bool tiled) {
        using Image = lowprec::hip_backend::w6::ResidentImage;
        auto& canonical = target_->selector_w6_head_;
        auto& panels = target_->selector_w6_tiled_head_;
        if (target_->has_tensor_head()) {
            const auto view = target_->tensor_weights_->head->w6_weights();
            if (tiled && view.base && view.kind == q6p::Kind::q6p32) {
                if (!panels) panels = Image::tile_device_q6p32(view, stream());
                if (panels) return panels->view();
            }
            return view;
        }
        if (tiled && canonical) {
            if (!panels) panels = Image::tile_device_q6p32(canonical->view(), stream());
            return panels ? panels->view() : canonical->view();
        }
        auto& packed = tiled ? panels : canonical;
        if (!packed) {
            const auto layout = tiled ? q6p::Kind::q6p32_tiled : q6p::Kind::q6p32;
            const auto& weights = target_->weights_;
            if (!weights.compact_head_bound() || weights.bf16_bound()) {
                packed = Image::from_device_bf16(Model::unembed(weights), Model::output_vocabulary,
                                                Model::hidden_width, stream(), layout);
            } else {
                const auto& head = weights.compact_head();
                if (head.storage == weight::kQ8WeightStorage && head.rows >= Model::output_vocabulary &&
                    head.columns == Model::hidden_width && head.row_bytes == weight::Q8Storage::row_bytes(Model::hidden_width))
                    packed = Image::from_device_q8(head.bytes, Model::output_vocabulary, Model::hidden_width,
                                                  stream(), layout);
            }
        }
        if (packed) return packed->view();
        return tiled ? prepare_selector_w6(false) : q6p::Tensor{};
    }
#endif
    [[nodiscard]] static unsigned vocab_out() { return Model::output_vocabulary; }
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const { return target_->committed_taps(); }

    // Images of the drafter's projection matrices the entry point bound to the decoder (bind_draft), or nullptr.
    [[nodiscard]] dflash::PackedProjector* draft_projector() const noexcept {
        return target_->draft_bindings().projector.get();
    }
#if defined(__HIPCC__)
    // Shortlist head, image form (STRIX_DFLASH_SHORTLIST_HEAD): the model's policy as bound to the decoder and the
    // decoder's resident BF16 head rows ([vocabulary][hidden], the first vocab_out() scored). nullptr while the BF16
    // head is not resident (a compact head without its BF16 rows): an explicit 1 is then refused by name and the
    // model's default stays off.
    [[nodiscard]] dflash::shortlist::Geometry shortlist_geometry() const noexcept {
        auto geometry = target_->draft_bindings().shortlist;
        geometry.vocab = Model::output_vocabulary;
        return geometry;
    }
    [[nodiscard]] dflash::shortlist::PressureConfig shortlist_pressure() const noexcept {
        return target_->draft_bindings().pressure;
    }
    [[nodiscard]] const std::uint16_t* shortlist_head_table() const {
        const auto& weights = target_->weights_;
        return !weights.compact_head_bound() || weights.bf16_bound() ? Model::unembed(weights).data() : nullptr;
    }
    [[nodiscard]] bool shortlist_default_on() const {
        const auto& bound = target_->draft_bindings();
        return bound.shortlist_default && shortlist_geometry().valid() && bound.pressure.window != 0U &&
               bound.pressure.window_miss_trigger != 0U && shortlist_head_table() != nullptr;
    }
    // The decoder's owners drive the drafter through the ChainDrafter interface: accept() reports the committed ids.
    [[nodiscard]] static constexpr bool shortlist_chain_feed() noexcept { return true; }
#endif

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

    [[nodiscard]] auto draft_launch_binding() const noexcept
        requires requires(const Decoder& decoder) { decoder.backend_.draft_launch_binding(); } {
        return target_->backend_.draft_launch_binding();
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
        project_resident_draft_rows(input, width, rows, max_rows(), projections,
            [&](const float* slice, unsigned take, std::span<const core::Bf16RowProjection> outputs) {
                target_.backend_.dense(slice, width, take, outputs);
            });
    }
    [[nodiscard]] auto embed_table() const { return Model::embed(target_.weights_); }
    [[nodiscard]] auto embed_norm() const { return Model::embed_norm(target_.weights_); }
    void head(const float* rows, std::span<float> logits, unsigned count) {
        if (count <= max_rows()) {
            target_.project_head(rows, logits, false, count);
            return;
        }
        for (unsigned first = 0U; first < count;) {
            const auto take = std::min(count - first, max_rows());
            target_.project_head(rows + std::size_t{first} * Model::hidden_width,
                logits.subspan(std::size_t{first} * Model::output_vocabulary,
                               std::size_t{take} * Model::output_vocabulary), false, take);
            first += take;
        }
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
        // The fold stores one scalar projection for every predecessor. Bind
        // the same head image as the shared one-row route.
        if (target_.tensor_head_preferred(1U)) {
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
                run(Q8WeightGrid{head.bytes.data(), stride});
        } else {
            run(Bf16Matrix{Model::unembed(target_.weights_).data(), Model::hidden_width});
        }
    }

private:
    Decoder& target_;
};

}  // namespace strix::spec
