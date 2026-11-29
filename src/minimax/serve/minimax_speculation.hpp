#pragma once

#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/serve/lane_speculation.hpp"

namespace strix::minimax::serve {

namespace draft_data = model_data::minimax_m3_1_flash::drafter;

// DSpark reads the pending id and the committed taps from this lane.
class BlockChain final : public spec::ChainDrafter {
public:
    using Proposal = std::function<void(std::uint32_t, std::uint64_t, std::uint32_t,
                                        std::vector<std::uint32_t>&)>;

    explicit BlockChain(Proposal proposal) : proposal_(std::move(proposal)) {}
    void position(std::uint32_t anchor, std::uint64_t pos) { anchor_ = anchor; pos_ = pos; }
    void draft(std::span<const std::uint32_t>, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        proposal_(anchor_, pos_, k, out);
    }
    void accept(std::span<const std::uint32_t>) override {}  // The target's committed taps advance both ranks.

private:
    Proposal proposal_;
    std::uint32_t anchor_ = 0;
    std::uint64_t pos_ = 0;
};

using SpecLane = strix::serve::LaneSpeculator::Linear;
inline SpecLane::Config spec_lane_config(std::uint32_t rows, bool copy, std::uint32_t lookup_tokens) {
    return {rows, copy, lookup_tokens, draft_data::kind, static_cast<std::uint32_t>(draft_data::block), {}};
}

}  // namespace strix::minimax::serve
