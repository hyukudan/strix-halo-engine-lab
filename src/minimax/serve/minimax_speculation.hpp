#pragma once

#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/spec/draft/fixed_depth.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "strix/spec/window_rate.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace strix::minimax::serve {

namespace draft_data = model_data::minimax_m3_1_flash::drafter;

// DSpark reads the pending id and the committed taps from this lane.
class BlockChain final : public spec::ChainDrafter {
public:
    using Proposal = std::function<void(std::uint32_t, std::uint64_t, std::uint32_t,
                                        std::vector<std::uint32_t>&)>;
    using ScoredProposal = std::function<void(std::uint32_t, std::uint64_t, std::uint32_t,
                                              std::vector<std::uint32_t>&, std::vector<float>&)>;

    explicit BlockChain(Proposal proposal) : proposal_(std::move(proposal)) {}
    explicit BlockChain(ScoredProposal proposal) : scored_proposal_(std::move(proposal)) {}
    void position(std::uint32_t anchor, std::uint64_t pos) { anchor_ = anchor; pos_ = pos; }
    void price_verify(const spec::Arbiter& arbiter, std::uint64_t context, strix::spec::ChainPrice price) override {
        price_ = &arbiter;
        price_context_ = context;
        price_draft_ms_ = std::isfinite(price.draft_ms) && price.draft_ms > 0.0 ? price.draft_ms : 0.0;
    }
    void draft(std::span<const std::uint32_t>, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        struct ClearPrice {
            const spec::Arbiter*& price;
            ~ClearPrice() { price = nullptr; }
        } clear_price{price_};
        confidence_.clear();
        if (scored_proposal_) scored_proposal_(anchor_, pos_, k, out, confidence_);
        else proposal_(anchor_, pos_, k, out);
        if (!confidence_.empty() && confidence_.size() >= out.size() && price_ != nullptr &&
            !out.empty() && spec::draft::forced_fixed_depth() == 0U) {
            const auto n = static_cast<std::uint32_t>(out.size());
            std::vector<double> costs(n + 1U);
            for (std::uint32_t j = 0; j <= n; ++j) {
                const double v = price_->verify_ms(j + 1U, price_context_);
                costs[j] = std::max(v + price_draft_ms_, 1e-9);
            }
            const auto keep = spec::best_window_rate<double>(
                costs, 0U, n, 0U, -1.0, [&](std::uint32_t depth) {
                    const float p = confidence_[depth];
                    return std::isfinite(p) ? std::clamp(static_cast<double>(p), 0.0, 1.0) : 0.0;
                });
            if (keep < n) {
                out.resize(keep);
                ++trimmed_;
            }
        }
    }
    void accept(std::span<const std::uint32_t>) override {}  // The target's committed taps advance both ranks.
    [[nodiscard]] std::span<const float> last_confidence() const noexcept { return confidence_; }
    [[nodiscard]] std::uint64_t trimmed() const noexcept { return trimmed_; }

private:
    Proposal proposal_;
    ScoredProposal scored_proposal_;
    std::uint32_t anchor_ = 0;
    std::uint64_t pos_ = 0;
    const spec::Arbiter* price_ = nullptr;
    std::uint64_t price_context_ = 0;
    double price_draft_ms_ = 0.0;
    std::vector<float> confidence_;
    std::uint64_t trimmed_ = 0;
};

using SpecLane = strix::serve::LaneSpeculator::Linear;
inline SpecLane::Config spec_lane_config(std::uint32_t rows, bool copy, std::uint32_t lookup_tokens) {
    return {rows, copy, lookup_tokens, draft_data::kind, static_cast<std::uint32_t>(draft_data::block), {}};
}

}  // namespace strix::minimax::serve
