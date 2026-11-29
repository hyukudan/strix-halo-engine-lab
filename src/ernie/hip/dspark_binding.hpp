#pragma once

#include "ernie/hip/dspark_device.hpp"
#include "ernie/hip/rank_device.hpp"
#include "strix/ernie/dspark_forward.hpp"

#include <cstdio>
#include <optional>

namespace strix::ernie::device {

// Rank 1 owns the model taps and the DSpark weights. Rank 0 supplies an anchor embedding.
class DsparkBinding {
    static constexpr auto kPositions = model::narrow<unsigned>(draft_data::speculation::context_positions);

public:
    DsparkBinding(HipRank& rank, std::string_view mode) : rank_(rank) {
        if (rank.rank() != 1U || (mode != "auto" && mode != dspark_declaration.id)) return;
        const auto& missing = rank.weights().inventory().missing_known;
        if (!rank.weights().has(std::string(dspark_declaration.tensors) + "feature_projection.weight") ||
            std::ranges::any_of(missing, [](std::string_view name) {
                return name.starts_with(dspark_declaration.tensors) && name != dspark_declaration.confidence;
            })) {
            std::fprintf(stderr, "ernie draft dspark unavailable: incomplete checkpoint tensors\n");
            return;
        }
        noise_.resize(kHidden);
        device_ = std::make_unique<DsparkDevice>(rank.weights(), [this](std::uint32_t id, std::span<float> out) {
            const auto row = id == dspark_declaration.noise_token ? std::span<const float>(noise_) : embedding_;
            std::ranges::copy(row, out.begin());
        }, kPositions, dspark_declaration.noise_token, rank.stream());
        binding_.emplace(*device_, dspark_block_policy, kPositions);
        check(hipStreamSynchronize(rank.stream()), "draft load sync");
    }
    ~DsparkBinding() { rank_.observe_draft({}); }

    pair::FollowerDraft hooks() {
        if (!binding_) return {};
        return {
            [this](std::uint32_t prompt) {
                binding_->reset();
                collected_ = 0;
                const bool active = prompt != 0U && binding_->can_draft(prompt);
                if (active) {
                    rank_.observe_draft([this](unsigned layer, const float*, const float* block, unsigned rows) {
                        collect(layer, block, rows);
                    });
                } else rank_.observe_draft({});
                return active;
            },
            [this](std::uint32_t position, std::uint32_t keep) {
                if (keep != 0U && binding_->can_draft(std::uint64_t{position} + keep)) {
                    binding_->committed(std::span<const float>(taps_).first(std::size_t{keep} * dspark::kTapWidth),
                                        keep, position);
                } else if (keep != 0U) {
                    rank_.observe_draft({});
                }
                collected_ = 0;
            },
            [this](std::span<const float> embedding, std::uint32_t anchor, std::uint32_t position,
                   std::span<std::uint32_t> ids) {
                embedding_ = embedding.first(kHidden);
                if (embedding.size() == 2U * kHidden) std::ranges::copy(embedding.last(kHidden), noise_.begin());
                spec::ParallelBlockDrafter drafter(dspark_block_policy, *binding_);
                drafter.start(anchor, position);
                std::vector<std::uint32_t> proposals;
                drafter.draft({}, static_cast<std::uint32_t>(ids.size()), proposals);
                if (proposals.size() != ids.size()) throw std::logic_error("ernie draft: wrong proposal width");
                std::ranges::copy(proposals, ids.begin());
                embedding_ = {};
            },
        };
    }

private:
    void collect(unsigned layer, const float* block, unsigned rows) {
        const auto tap = std::ranges::find(dspark_taps, static_cast<std::int32_t>(layer));
        if (tap == dspark_taps.end()) return;
        streams_.resize(std::size_t{rows} * kFlat);
        taps_.resize(std::size_t{collected_ + rows} * dspark::kTapWidth);
        check(hipMemcpyAsync(streams_.data(), block, streams_.size() * sizeof(float), hipMemcpyDeviceToHost,
                             rank_.stream()), "draft tap download");
        check(hipStreamSynchronize(rank_.stream()), "draft tap sync");
        const auto offset = static_cast<std::size_t>(tap - dspark_taps.begin()) * kHidden;
        for (unsigned row = 0; row < rows; ++row)
            dspark::tap_mean_bf16(std::span<const float>(streams_).subspan(std::size_t{row} * kFlat, kFlat),
                                std::span<float>(taps_).subspan(std::size_t{collected_ + row} * dspark::kTapWidth + offset, kHidden));
        if (layer == static_cast<unsigned>(dspark_taps.back())) collected_ += rows;
    }

    HipRank& rank_;
    std::unique_ptr<DsparkDevice> device_;
    std::optional<dspark::BlockForwardBinding<DsparkDevice>> binding_;
    unsigned collected_ = 0;
    std::span<const float> embedding_;
    std::vector<float> noise_, streams_, taps_;
};

}  // namespace strix::ernie::device
