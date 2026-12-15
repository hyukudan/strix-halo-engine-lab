#pragma once

#include "strix/cohort_step_plan.hpp"
#include "strix/engine_profile.hpp"
#include "strix/serve/proposal_depth.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace strix::serve {

enum class CohortRegime { incumbent, speculative, batched, wide };

// Reprice proposal depths at the same live width and commit boundary.
// Beyond four lanes, one proposal per lane is still a distinct verify shape:
// two proposals require an R4 owner, while one fits R2.
struct SmallCohortProposalPrice {
    [[nodiscard]] unsigned depth(unsigned cap, unsigned first = 3U) noexcept {
        if (cap <= first) return cap;
        auto best = first;
        for (auto candidate = first; candidate <= cap; ++candidate) {
            if (!quotes[candidate].priced_steady()) return candidate;
            if (quotes[candidate].steady_ms < quotes[best].steady_ms) best = candidate;
        }
        if (++rounds % WideLivePrice::default_refresh_period == 0U) {
            const auto cycle = rounds / WideLivePrice::default_refresh_period - 1U;
            return first + cycle % (cap - first + 1U);
        }
        return best;
    }

    void observe(unsigned depth, double ms_per_token) noexcept {
        if (depth != 0U && depth < quotes.size()) quotes[depth].observe(true, ms_per_token);
    }

private:
    std::array<WideLivePrice, 8U> quotes{};
    unsigned rounds = 0;
};

// Reuse the served price estimator for both transitions, 0 to 1 and 1 to 2.
// Samples are cost per committed token, so a rejected second proposal pays
// its verification cost without getting credit for an extra token.
struct BatchedProposalPrice {
    WideLivePrice first, second;
    bool probe_second = false;

    [[nodiscard]] unsigned depth(unsigned cap) noexcept {
        if (cap == 0U || !first.priced_plain()) return 0U;
        if (!first.priced_steady()) return 1U;
        if (cap >= 2U && !second.priced_steady()) return 2U;

        const bool two = cap >= 2U && second.steady_ms < first.steady_ms;
        const double best = two ? second.steady_ms : first.steady_ms;
        if (best >= first.plain_ms) {
            if (!first.probe_due()) return 0U;
            probe_second = !probe_second;
            return cap >= 2U && probe_second ? 2U : 1U;
        }
        first.won();
        if (first.plain_refresh_due()) return 0U;
        if (cap < 2U) return 1U;
        if (!two) return second.probe_due() ? 2U : 1U;
        second.won();
        return second.plain_refresh_due() ? 1U : 2U;
    }

    void observe(unsigned depth, double ms_per_token) noexcept {
        if (depth <= 1U) first.observe(depth == 1U, ms_per_token);
        if (depth >= 1U && depth <= 2U) second.observe(depth == 2U, ms_per_token);
    }
};

// Plain rounds deliberately gather no acceptance samples. Probe periodically
// so the same cohort can recover after a change in text without a slot turnover.
struct WideCohortAcceptance {
    static constexpr double minimum = 0.45;

    [[nodiscard]] unsigned depth(double acceptance) noexcept {
        if (acceptance >= minimum) {
            probe.won();
            return 1U;
        }
        return probe.probe_due() ? 1U : 0U;
    }

private:
    WideLivePrice probe;
};

[[nodiscard]] constexpr std::string_view cohort_regime_name(CohortRegime regime) {
    switch (regime) {
    case CohortRegime::speculative: return "speculative";
    case CohortRegime::batched: return "batched";
    case CohortRegime::wide: return "wide";
    case CohortRegime::incumbent: break;
    }
    return "incumbent";
}

// Auto is the default. It requires gated cost evidence for the exact tier and
// live width. Explicit auto also accepts the legacy width-only trial input.
// On forces plan selection for qualification without changing verify admission.
class CohortRegimes {
public:
    static constexpr unsigned max_speculative = 8U;
    static constexpr unsigned max_batched = 24U;
    static constexpr unsigned max_wide = kCohortWidthLimits.back().max_sessions;
    static constexpr double min_wide_acceptance = WideCohortAcceptance::minimum;

    [[nodiscard]] constexpr bool enabled() const noexcept { return forced_ || measured_; }

    [[nodiscard]] static constexpr unsigned row_budget(CohortRegime regime) noexcept {
        return regime == CohortRegime::wide ? kCohortOperatorMaxRows : 48U;
    }

    // The logical window may end inside its physical prefix owner. Budget
    // the owner here so irregular tails still fit in the same pass.
    [[nodiscard]] static constexpr unsigned draft_cap(CohortRegime regime, unsigned width,
                                                       double acceptance, bool explore_wide = false) noexcept {
        if (width == 0U || regime == CohortRegime::incumbent) return 0U;
        if (regime == CohortRegime::wide && !(acceptance >= min_wide_acceptance)) return 0U;
        const auto room = std::bit_floor(row_budget(regime) / width);
        // Existing measured rows qualify only the one-draft wide schedule.
        const auto limit = regime == CohortRegime::wide ? (explore_wide ? 3U : 1U)
                         : regime == CohortRegime::speculative ? 7U : 2U;
        return room > 1U ? std::min(room - 1U, limit) : 0U;
    }

    [[nodiscard]] constexpr unsigned admitted_cap(CohortRegime regime, unsigned width) const noexcept {
        return draft_cap(regime, width, 1.0, explore_wide_);
    }

    [[nodiscard]] static CohortRegimes resolve(std::string_view mode, std::string_view measured,
                                               profile::Name tier = profile::Name::standard) {
        CohortRegimes result;
        if (mode == "off") return result;
        if (mode == "on") {
            result.forced_ = true;
            result.explore_wide_ = tier == profile::Name::fast || tier == profile::Name::turbo;
            return result;
        }
        if (!mode.empty() && mode != "auto")
            throw std::invalid_argument("STRIX_SERVE_COHORT_REGIMES expects off, on or auto");
        std::array<std::array<bool, max_wide + 1U>, 4U> seen{};
        while (!measured.empty()) {
            const auto comma = measured.find(',');
            auto entry = measured.substr(0, comma);
            auto key = field(entry);
            const auto slash = key.find('/');
            unsigned owner = 0U;
            if (slash != std::string_view::npos) {
                const auto name = key.substr(0, slash);
                if (name == "exact") owner = 1U;
                else if (name == "fast") owner = 2U;
                else if (name == "turbo") owner = 3U;
                else bad_costs();
                key.remove_prefix(slash + 1U);
            }
            const auto width = parse_cost(key);
            const auto incumbent = parse_cost(field(entry));
            const auto candidate = parse_cost(entry);
            if (width > max_wide || seen[owner][width])
                throw std::invalid_argument("STRIX_SERVE_COHORT_REGIME_COSTS has a duplicate or unsupported width");
            seen[owner][width] = true;
            if (owner == tier_key(tier)) result.costs_[width] = {incumbent, candidate};
            else if (owner == 0U && mode == "auto" && !seen[tier_key(tier)][width])
                result.costs_[width] = {incumbent, candidate};
            if (comma == std::string_view::npos) break;
            measured.remove_prefix(comma + 1U);
            if (measured.empty()) bad_costs();
        }
        result.measured_ = std::ranges::any_of(result.costs_, [](const Cost& cost) {
            return cost.candidate < cost.incumbent;
        });
        return result;
    }

    [[nodiscard]] constexpr CohortRegime select(unsigned width) const noexcept {
        if (width == 0U || width > max_wide) return CohortRegime::incumbent;
        const auto cost = costs_[width];
        if (!forced_ && (cost.incumbent == 0U || cost.candidate >= cost.incumbent)) return CohortRegime::incumbent;
        if (width <= max_speculative) return CohortRegime::speculative;
        return width <= max_batched ? CohortRegime::batched : CohortRegime::wide;
    }

private:
    [[nodiscard]] static constexpr unsigned tier_key(profile::Name tier) noexcept {
        if (tier == profile::Name::fast) return 2U;
        if (tier == profile::Name::turbo) return 3U;
        return 1U;
    }

    struct Cost {
        std::uint64_t incumbent = 0, candidate = 0;
    };

    [[noreturn]] static void bad_costs() {
        throw std::invalid_argument("STRIX_SERVE_COHORT_REGIME_COSTS expects [tier/]width:incumbent_ns:candidate_ns entries");
    }

    static std::string_view field(std::string_view& entry) {
        const auto end = entry.find(':');
        if (end == std::string_view::npos) bad_costs();
        const auto value = entry.substr(0, end);
        entry.remove_prefix(end + 1U);
        return value;
    }

    static std::uint64_t parse_cost(std::string_view value) {
        if (value.empty()) bad_costs();
        std::uint64_t result = 0;
        const auto* last = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), last, result);
        if (parsed.ec != std::errc{} || parsed.ptr != last || result == 0U) bad_costs();
        return result;
    }

    bool explore_wide_ = false;
    bool forced_ = false;
    bool measured_ = false;
    std::array<Cost, max_wide + 1U> costs_{};
};

// Request and owner admission belongs to the backend. The live depth prices
// and the acceptance gate use the same policy for any admitted binding.
class CohortRegimePlanner {
public:
    [[nodiscard]] unsigned depth(CohortRegime regime, unsigned width, unsigned cap, double acceptance) noexcept {
        switch (regime) {
        case CohortRegime::speculative: return small_[width].depth(cap, width <= 4U ? 3U : 1U);
        case CohortRegime::batched: return medium_[width].depth(cap);
        case CohortRegime::wide:
            if (cap == 0U || wide_[width].depth(acceptance) == 0U) return 0U;
            // Recovery probes only test the first proposal.
            return acceptance >= CohortRegimes::min_wide_acceptance
                ? wide_prices_[width].depth(std::min(cap, 3U), 1U) : 1U;
        case CohortRegime::incumbent: return cap;
        }
        return cap;
    }

    void observe(CohortRegime regime, std::size_t width, unsigned depth, double ms_per_token) noexcept {
        if (regime == CohortRegime::speculative) small_[width].observe(depth, ms_per_token);
        if (regime == CohortRegime::wide) wide_prices_[width].observe(depth, ms_per_token);
        if (regime == CohortRegime::batched) medium_[width].observe(depth, ms_per_token);
    }

private:
    std::array<SmallCohortProposalPrice, CohortRegimes::max_speculative + 1U> small_{};
    std::array<BatchedProposalPrice, CohortRegimes::max_batched + 1U> medium_{};
    std::array<SmallCohortProposalPrice, CohortRegimes::max_wide + 1U> wide_prices_{};
    std::array<WideCohortAcceptance, CohortRegimes::max_wide + 1U> wide_{};
};

}  // namespace strix::serve
