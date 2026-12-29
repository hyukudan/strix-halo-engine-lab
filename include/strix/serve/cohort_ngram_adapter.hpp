#pragma once

#include "strix/env_flags.hpp"
#include "strix/serve/multislot_ngram_spec.hpp"

#include <bitset>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>

namespace strix::serve {

// Owned by one cohort scheduler. Sample the switch once. When disabled,
// leave the caller's ordinary one-row decode path and storage untouched.
class CohortNgramAdapter {
public:
    using Token = MultislotNgramSpec::Token;
    using Batch = MultislotNgramSpec::Batch;

    CohortNgramAdapter(std::size_t lanes, std::size_t capacity, std::size_t minimum = 3)
        : lanes_(lanes) {
        const auto* value = envcfg::lookup_unrecorded("STRIX_NANO_MULTISLOT_NGRAM");
        if (!value || value[0] != '0' || value[1] != '\0')
            spec_.emplace(lanes, capacity, minimum);
    }

    [[nodiscard]] bool enabled() const noexcept { return spec_.has_value(); }

    // Admit before prefill. Replay any restored prefix here as well.
    void admit(std::size_t lane, std::span<const Token> prefix = {}) {
        if (!spec_) return;
        check_lane(lane);
        active_.set(lane);
        reset(lane);
        append(lane, prefix);
    }

    // Release immediately. Defer rebuilding the history until reuse.
    void evict(std::size_t lane) {
        if (!spec_) return;
        check_lane(lane);
        active_.reset(lane);
    }

    // First prefill chunk or rewind of an admitted lane.
    void reset(std::size_t lane) {
        if (!spec_) return;
        require_active(lane);
        if (dirty_.test(lane)) {
            spec_->reset(lane);
            dirty_.reset(lane);
        }
    }

    // Feed committed chunks only, including the pending token exactly once.
    void append(std::size_t lane, std::span<const Token> tokens) {
        if (!spec_) return;
        require_active(lane);
        if (tokens.empty()) return;
        dirty_.set(lane);
        for (auto token : tokens) spec_->append(lane, token);
    }

    [[nodiscard]] std::optional<Token> propose(std::size_t lane) {
        if (!spec_) return std::nullopt;
        require_active(lane);
        return spec_->propose(lane);
    }

    // A plan is advisory. Only a verifier supporting two-row windows can
    // consume draft rows. The plain Nano backend must retain single rows.
    [[nodiscard]] std::optional<Batch> plan(std::span<const std::size_t> lanes) {
        if (!spec_) return std::nullopt;
        for (auto lane : lanes) require_active(lane);
        return spec_->plan(lanes);
    }

private:
    void check_lane(std::size_t lane) const {
        if (lane >= lanes_) throw std::out_of_range("invalid cohort lane");
    }

    void require_active(std::size_t lane) const {
        check_lane(lane);
        if (!active_.test(lane)) throw std::logic_error("inactive cohort lane");
    }

    std::size_t lanes_;
    std::optional<MultislotNgramSpec> spec_;
    std::bitset<MultislotNgramSpec::max_slots> active_, dirty_;
};

} // namespace strix::serve
