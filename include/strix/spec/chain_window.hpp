#pragma once

// Chained block drafting (engine-neutral policy). A block drafter proposes B tokens per call (DSpark: B = 5 rows,
// [t, noise x (B - 1)]). A chained window drafts a second block from the first block's last draft, so one verify
// window can carry up to blocks * B drafts and commit up to blocks * B + 1 tokens per target pass. This header owns
// only the decisions; it never changes tokens (the target verifies every draft greedily, rejected rows roll back).
//
//  - Mode: off (the incumbent: no second block, no extra work), gated (draft the second block only when the first
//    block's window is full and its survival product reaches a threshold), forced (always draft and verify every
//    chained draft the window admits; acceptance calibration).
//  - Cost of a window of k drafts: blocks_for(k) draft calls + verify(k + 1 rows). verify(R) is interpolated
//    between measured sizes and extrapolated with the slope of the two largest measured ones.
//  - Window choice: k in [min_k, max_k] maximising E_k / cost[k], E_k = 1 + sum_{j < k} prod_{i <= j} p_i; the smaller
//    k on ties (spec::best_window_rate).
//
// Callers keep the decision deterministic in its inputs, so two ranks that share the confidences and the cost table
// reach the same windows.

#include "strix/spec/window_rate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::spec::chain {

enum class Mode : std::uint8_t { off = 0, gated = 1, forced = 2 };

struct Policy {
    Mode mode = Mode::off;
    double min_survival = 0.6;  // gated: the first block's survival product must reach this
};

// nullptr, "" or "0" = off, "1" = gated, "2" = forced; anything else throws.
[[nodiscard]] inline Mode parse_mode(const char* value, const char* name) {
    if (value == nullptr || *value == 0) return Mode::off;
    const std::string v(value);
    if (v == "0") return Mode::off;
    if (v == "1") return Mode::gated;
    if (v == "2") return Mode::forced;
    throw std::invalid_argument(std::string(name) + " must be 0 (off), 1 (confidence-gated) or 2 (forced)");
}

// A probability in (0, 1]; nullptr or "" = fallback.
[[nodiscard]] inline double parse_probability(const char* value, const char* name, double fallback) {
    if (value == nullptr || *value == 0) return fallback;
    std::size_t used = 0;
    const double p = std::stod(std::string(value), &used);
    if (used != std::string(value).size() || !(p > 0.0 && p <= 1.0)) throw std::invalid_argument(std::string(name) + " must be in (0, 1]");
    return p;
}

// Draft calls a window of k drafts needs (k = 0 still paid the first call: the choice follows the draft).
[[nodiscard]] constexpr std::uint32_t blocks_for(std::uint32_t drafts, std::uint32_t block) noexcept {
    return drafts == 0U ? 1U : (drafts + block - 1U) / block;
}

// Whether the second block is drafted. first_k = the drafts the incumbent policy chose from the first block alone.
[[nodiscard]] constexpr bool draft_second_block(const Policy& p, double first_survival, std::uint32_t first_k, std::uint32_t block) noexcept {
    switch (p.mode) {
    case Mode::off: return false;
    case Mode::forced: return true;
    case Mode::gated: return first_k == block && first_survival >= p.min_survival;
    }
    return false;
}

// Product of per-depth probabilities p(0) .. p(n - 1).
template <class Probability>
[[nodiscard]] double survival(std::uint32_t n, Probability&& p) {
    double s = 1.0;
    for (std::uint32_t j = 0; j < n; ++j) s *= static_cast<double>(p(j));
    return s;
}

// Verify cost per window row count (seconds or ms, any unit), index R = rows; 0 = not measured.
struct VerifyCurve {
    std::vector<double> verify;  // [0] unused
    double draft = 0.0;          // one draft call

    [[nodiscard]] double rows(std::uint32_t R) const {
        if (R == 0U) throw std::invalid_argument("chain verify curve: a window has at least one row");
        const auto n = static_cast<std::uint32_t>(verify.size());
        if (R < n && verify[R] > 0.0) return verify[R];
        std::uint32_t lo = 0, hi = 0, lo2 = 0;
        for (std::uint32_t r = 1; r < n && r < R; ++r)
            if (verify[r] > 0.0) lo2 = lo, lo = r;
        for (std::uint32_t r = R + 1U; r < n; ++r)
            if (verify[r] > 0.0) { hi = r; break; }
        const double x = R;
        if (lo != 0U && hi != 0U) return verify[lo] + (verify[hi] - verify[lo]) * (x - lo) / (static_cast<double>(hi) - lo);
        if (lo != 0U && lo2 != 0U) return verify[lo] + (verify[lo] - verify[lo2]) / (static_cast<double>(lo) - lo2) * (x - lo);
        if (lo != 0U) return verify[lo];
        if (hi != 0U) return verify[hi];
        throw std::invalid_argument("chain verify curve: no measured size");
    }
    // cost[k] for k = 0 .. max_drafts
    [[nodiscard]] std::vector<double> window_costs(std::uint32_t max_drafts, std::uint32_t block) const {
        std::vector<double> c(max_drafts + 1U);
        for (std::uint32_t k = 0; k <= max_drafts; ++k) c[k] = blocks_for(k, block) * draft + rows(k + 1U);
        return c;
    }
};

// k in [min_k, max_k] maximising E_k / cost[k] (cost.size() > max_k), the smaller k on ties.
template <class Probability>
[[nodiscard]] std::uint32_t choose(std::span<const double> cost, std::uint32_t min_k, std::uint32_t max_k, Probability&& p) {
    if (min_k > max_k || cost.size() <= max_k) throw std::invalid_argument("chain window choice geometry");
    return best_window_rate(cost, min_k, max_k, min_k, -std::numeric_limits<double>::infinity(),
                            [&](std::uint32_t depth) { return static_cast<double>(p(depth)); });
}

// Drafts one chained window may verify: blocks * block, the verify route's row limit (rows - 1) and the rows left
// before the generation ends (remaining tokens - 1).
[[nodiscard]] constexpr std::uint32_t window_cap(std::uint32_t blocks, std::uint32_t block, std::uint32_t max_rows,
                                                 std::uint32_t remaining) noexcept {
    std::uint32_t k = blocks * block;
    if (max_rows != 0U) k = std::min(k, max_rows - 1U);
    if (remaining != 0U) k = std::min(k, remaining - 1U);
    return k;
}

}  // namespace strix::spec::chain
