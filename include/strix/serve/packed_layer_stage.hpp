#pragma once

#include "strix/pair/cohort_layers.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/slot_rows.hpp"

#include <algorithm>
#include <memory>
#include <span>
#include <vector>

namespace strix::serve {

// Adapts the native hooks of one layer stage to PackedSlotCohort. The same
// packed row order is used at both ends of the seam. State images are local
// to a rank and ReplicatedCohort mirrors their capture and restore.
namespace detail {
template <class Stage, bool Bounded = requires { Stage::kMaxSlotWindow; }>
struct PackedLayerStageWindow {};

template <class Stage>
struct PackedLayerStageWindow<Stage, true> {
    static constexpr std::uint32_t kMaxSlotWindow = Stage::kMaxSlotWindow;
};
} // namespace detail

template <class Stage>
class PackedLayerStage : public detail::PackedLayerStageWindow<Stage> {
public:
    PackedLayerStage(Stage& stage, dist::Transport& transport, bool head)
        : stage_(stage), seam_(transport), head_(head) {}

    std::uint32_t vocab() const { return stage_.vocab(); }
    void configure_slots(std::uint32_t lanes) { stage_.configure_slots(lanes); }
    void reset_slot(std::uint32_t lane) { stage_.reset_slot(lane); }
    void release_slot(std::uint32_t lane) { stage_.release_slot(lane); }
    void commit_slots(std::span<const std::uint32_t> keep) { stage_.commit_slots(keep); }

    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> picks) {
        // A stage with its own prompt windows runs a lone prompt piece unit by unit, its rows crossing the seam per unit
        // (Stage::prompt_units(piece, ids, picks, seam); picks: the head stage fills the piece's last row).
        if constexpr (requires { stage_.prompt_units(groups.front(), ids, picks, seam_); }) {
            if (eager == 1U && groups.size() == 1U && stage_.prompt_units_on()) {
                std::ranges::fill(picks, 0U);
                seam_.forward_units(head_, picks, [&] { stage_.prompt_units(groups.front(), ids, picks, seam_); });
                return;
            }
        }
        const auto rows = static_cast<std::uint32_t>(ids.size());
        hidden_.resize(ids.size() * (stage_.hidden_row_bytes() / sizeof(float)));
        // Some prompt passes only score the last row of each lane.
        std::ranges::fill(picks, 0U);
        seam_.forward(head_, hidden_, picks, [&] { stage_.forward_slots(groups, ids, eager, picks); },
                      [&](float* out) { stage_.export_hidden(out, rows); },
                      [&](const float* in) { stage_.import_hidden(in, rows); });
    }

    void read_slot_logits(std::uint32_t row, std::span<float> scores) {
        seam_.read_scores(head_, scores, [&] { stage_.read_slot_logits(row, scores); });
    }

    session::RankState capture_slot(std::uint32_t lane, std::uint32_t rows) {
        auto image = std::make_shared<std::vector<std::byte>>(stage_.packed_slot_state_bytes(rows));
        stage_.export_packed_slot(lane, rows, *image);
        return {image, image->size()};
    }
    bool restore_slot(std::uint32_t lane, const session::RankState& state, std::uint32_t rows) {
        const auto* image = static_cast<const std::vector<std::byte>*>(state.owner.get());
        if (!image || image->size() != stage_.packed_slot_state_bytes(rows)) return false;
        stage_.import_packed_slot(lane, rows, *image);
        return true;
    }

private:
    Stage& stage_;
    pair::layers::CohortLayers seam_;
    bool head_;
    std::vector<float> hidden_;
};

} // namespace strix::serve
