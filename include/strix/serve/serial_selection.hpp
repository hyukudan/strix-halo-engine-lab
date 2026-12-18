#pragma once

#include "strix/spec/verify/row_rule.hpp"
#include "strix/token_penalties.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// Serial owners can select on one rank and receive that same ID on another.
// A row read has no effect on reply counts. Only accept() records the ID.
// Speculative windows use the cohort's transactional selection instead.
class SerialRowSelection {
public:
    SerialRowSelection(const spec::RowRule& rule, TokenPenalties penalties,
                       std::span<const std::uint32_t> prompt, std::uint32_t vocab)
        : rule_(rule), history_(penalties, prompt), row_(rule.sampled() || penalties.active() ? vocab : 0U) {
        if (rule_.sampled() && !history_.active()) sampler_.emplace(rule_.make_sampler());
    }

    // Only the unmodified sampled row can take a fused device pick. A
    // transform requires the final logits, even for a greedy request.
    [[nodiscard]] TokenSampler* device_sampler() noexcept { return sampler_ ? &*sampler_ : nullptr; }

    template<class TryDevice, class ReadRow>
    [[nodiscard]] std::uint32_t select(std::uint64_t position, TryDevice&& attempt, ReadRow&& read) {
        if (row_.empty()) throw std::logic_error("serial selection requires a target logits row");
        std::uint32_t id{};
        if (sampler_ && attempt(*sampler_, position, id)) return id;
        read(std::span<float>(row_));
        history_.apply(row_);
        return rule_.row_token(row_, position);
    }

    void accept(std::uint32_t token) {
        if (history_.active()) history_.accept(token);
    }

private:
    spec::RowRule rule_;
    TokenPenaltyHistory history_;
    std::vector<float> row_;
    std::optional<TokenSampler> sampler_;
};

} // namespace strix::serve
