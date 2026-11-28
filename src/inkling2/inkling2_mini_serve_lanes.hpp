#pragma once

#include "inkling2_mini_resident_decoder.hpp"
#include "inkling2_mini_resident_dflash.hpp"
#include "inkling2_mini_resident_dspark.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::inkling2 {

// The served lone-lane speculation of an Inkling 2 Mini cohort, HIP or CUDA (serve::FixedKvLaneBinding): the command
// line's drafters (the resolver of inkling2_mini_drafters.hpp: the MTP sidecar DSpark and the block-diffusion drafter
// DFlash 2) over the served decoder's slot 0 tap plane. Both bound: both are offered as arms of the shared per-regime
// selector (DSpark arm 0, the block arm with the tier's tie declaration, mini_block_arm), as the command line's
// chain_arms; one bound: it alone. Slot 0's taps are its only tap plane: a lane on another slot, or slot 0 after one
// of its rows ran inside a grouped forward or a cohort program (no tap store), drafts lookup-only (the shared
// LaneSpeculator asks ready() first). The drafters live with the server; each new slot-0 sequence restarts their
// projected context.
class MiniServeLaneBinding final : public serve::FixedKvLaneBinding {
public:
    // dspark / dflash: the resolved sidecar file / block drafter directory (empty: not bound; at least one is set).
    MiniServeLaneBinding(MiniResidentDecoder& decoder, unsigned positions, const std::string& dspark,
                         const std::string& dflash, bool block_wins_ties)
        : decoder_(decoder), block_wins_ties_(block_wins_ties) {
        if (!dspark.empty()) dspark_.emplace(decoder, positions, dspark);
        if (!dflash.empty()) dflash_.emplace(MiniDFlashTarget{decoder}, dflash);
        if (!dspark_ && !dflash_) throw std::invalid_argument("served lane binding: no drafter");
    }

    // Both drafters bound and healthy: the selector's arms (the command line's DeviceCliDecoder::chain_arms).
    [[nodiscard]] std::vector<spec::ChainArm> chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                         std::uint64_t position) override {
        if (!dspark_ || !dflash_ || !restart(lane, position) || dflash_->failed()) return {};
        dspark_->start(anchor, static_cast<std::uint32_t>(position));
        dflash_->start(anchor, static_cast<std::uint32_t>(position));
        // The backend's order (mini_arm_order, model data [speculation.block_lead]), as the command line's arms.
        constexpr auto order = mini_arm_order(kMiniBuildBackend == "hip");
        if (order.block_first)
            return {{&*dflash_, "dflash2", 0.0, block_wins_ties_},
                    {&*dspark_, "dspark", 0.0, false, order.sidecar_probe_max_tokens}};
        return {{&*dspark_, "dspark", 0.0, false}, {&*dflash_, "dflash2", 0.0, block_wins_ties_}};
    }
    // One drafter (the command line's chain_drafter: the block drafter when bound, else the sidecar).
    [[nodiscard]] spec::ChainDrafter* chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                    std::uint64_t position) override {
        if (!restart(lane, position)) return nullptr;
        if (dflash_ && !dflash_->failed()) {
            dflash_->start(anchor, static_cast<std::uint32_t>(position));
            return &*dflash_;
        }
        if (!dspark_) return nullptr;
        dspark_->start(anchor, static_cast<std::uint32_t>(position));
        return &*dspark_;
    }
    [[nodiscard]] bool ready(std::uint32_t lane) const override {
        return lane == 0U && decoder_.slot0_taps_complete();
    }
    [[nodiscard]] const char* drafters_name() const noexcept {
        return dspark_ && dflash_ ? "dspark+dflash2 (selector)" : dflash_ ? "dflash2" : "dspark";
    }

private:
    // The drafters' context follows slot 0's sequence; false when the lane cannot draft from the model.
    bool restart(std::uint32_t lane, std::uint64_t position) {
        if (!ready(lane) || (dspark_ && dspark_->failed()) || position > std::numeric_limits<std::uint32_t>::max())
            return false;
        if (decoder_.slot0_sequence() != sequence_) {
            if (dspark_) dspark_->restart_sequence();
            if (dflash_) dflash_->restart_sequence();
            sequence_ = decoder_.slot0_sequence();
        }
        return true;
    }

    MiniResidentDecoder& decoder_;
    std::optional<MiniResidentDSpark> dspark_;
    std::optional<MiniResidentDFlash> dflash_;
    bool block_wins_ties_;
    std::uint64_t sequence_ = 0;  // the slot-0 sequence the drafters' context was projected for (0: none yet)
};

} // namespace strix::inkling2
