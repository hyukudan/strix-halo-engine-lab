#pragma once

#include "strix/spec/suffix_automaton.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace strix::spec {

enum class SamMode : std::uint8_t { inherit, off, standalone, hybrid };

struct SamConfig {
    SamMode mode = SamMode::inherit;  // resolve at the request boundary, default off
    std::uint32_t min_match = 4;
    std::uint32_t max_verify_rows = kSamMaxDraft;  // includes the pending anchor
    SamLimits limits{};
    SamPromptPtr prefix{};  // optional immutable prefix from a previous turn

    [[nodiscard]] constexpr bool enabled() const noexcept { return mode == SamMode::standalone || mode == SamMode::hybrid; }
};

[[nodiscard]] SamMode resolve_sam_mode(SamMode requested = SamMode::inherit);

[[nodiscard]] constexpr std::string_view sam_mode_name(SamMode mode) noexcept {
    return mode == SamMode::standalone ? "dual-sam" : mode == SamMode::hybrid ? "dual-sam-hybrid" : "off";
}

enum class SamRoute : std::uint8_t { target, copy, model };

struct SamChoice {
    SamRoute route = SamRoute::target;
    std::uint32_t rows = 1U;
};

// One lane's scheduling evidence. Neither match confidence nor the acceptance
// EMA is a sampling probability. They only limit work before target selection.
class SamPolicy {
public:
    explicit SamPolicy(const SamConfig& config)
        : mode_(config.mode), min_match_(config.min_match), cap_(config.max_verify_rows) {
        if (!config.enabled() || !min_match_ || !cap_ || cap_ > kSamMaxDraft)
            throw std::invalid_argument("Dual-SAM needs an active mode, a positive match and 1..16 verify rows");
    }

    [[nodiscard]] SamChoice choose(const SamProposal& match, std::uint32_t room) const noexcept {
        room = std::min(room, cap_);
        if (room <= 1U) return {SamRoute::target, room};
        if (match.match_len < min_match_ || !match.count)
            return mode_ == SamMode::hybrid ? SamChoice{SamRoute::model, room} : SamChoice{};
        if (backoff_ || ema_ < 0.35)
            return mode_ == SamMode::hybrid ? SamChoice{SamRoute::model, room} : SamChoice{};
        const auto confidence = match.match_len >= 16U ? 16U : match.match_len >= 8U ? 8U : 4U;
        const auto recent = ema_ >= 0.85 ? 16U : ema_ >= 0.60 ? 8U : 4U;
        return {SamRoute::copy, std::min({room, confidence, recent, 1U + match.count})};
    }

    // A bad window stops speculation on the very next matching step. A
    // single shadow prediction can be scored against that step's target
    // token without buying a draft row, so K=1 cannot latch permanently.
    void observe(std::uint32_t proposed, std::uint32_t accepted) noexcept {
        if (proposed == 0U) return;
        const double rate = static_cast<double>(std::min(proposed, accepted)) / proposed;
        ema_ += 0.5 * (rate - ema_);
        backoff_ = rate < 0.25;
    }

    [[nodiscard]] double acceptance() const noexcept { return ema_; }
    void reset() noexcept { ema_ = 1.0; backoff_ = false; }

private:
    SamMode mode_;
    std::uint32_t min_match_, cap_;
    double ema_ = 1.0;
    bool backoff_ = false;
};

}  // namespace strix::spec
