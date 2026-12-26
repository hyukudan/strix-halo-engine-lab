#pragma once

#include "strix/env_flags.hpp"

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <vector>

#if __has_include(<tierstream/ts.h>)
#include <tierstream/ts.h>
#endif

namespace strix::tier {

// Opt-out gate for TierStream accepted-only speculative admission.
// Default on; set STRIX_SPEC_DEFERRED_ADMIT=0 to disable.
inline bool spec_deferred_admit_enabled() {
    return envcfg::flag("STRIX_SPEC_DEFERRED_ADMIT", true, EnvFlagMatch::exact);
}

struct DeferredUnit {
    std::int32_t gated = 0;
    std::int32_t unit = 0;

    constexpr bool operator==(const DeferredUnit&) const noexcept = default;
    constexpr auto operator<=>(const DeferredUnit&) const noexcept = default;
};

#if __has_include(<tierstream/ts.h>)
using DefaultDeferredUnit = ts_dg_unit;
#else
using DefaultDeferredUnit = DeferredUnit;
#endif

namespace detail {

template <class Context>
constexpr bool has_ts_deferred_admit_set() noexcept {
    return requires(Context* ctx, int enable) {
        ts_dg_set_deferred_admit(ctx, enable);
    };
}

template <class Context, class Unit>
constexpr bool has_ts_deferred_admit_commit() noexcept {
    return requires(Context* ctx, const Unit* units, unsigned n) {
        ts_dg_commit_admit(ctx, units, n);
    };
}

}  // namespace detail

// Tracks per-row cold (gated_layer, local_unit) misses across a speculative
// verification pass of R rows (row 0 = anchor, rows 1..R-1 = drafted).
//
// After verification determines `accepted_rows` (1 <= accepted_rows <= R),
// commits ONLY the deduplicated, sorted cold units touched by rows
// [0, accepted_rows) via `ts_dg_commit_admit`. Cold units touched exclusively
// by rejected rows [accepted_rows, R) are never committed — avoiding resident
// evictions, LRU pollution, and wasted writebacks.
//
// Builds against older TierStream headers lacking `ts_dg_set_deferred_admit`
// / `ts_dg_commit_admit` compile cleanly as a safe no-op via C++20 `requires`.
class DeferredAdmitTracker {
public:
    struct Stats {
        std::uint64_t passes_started = 0;
        std::uint64_t passes_committed = 0;
        std::uint64_t passes_discarded = 0;
        std::uint64_t units_committed = 0;
        std::uint64_t units_rejected_only = 0;
    };

    explicit DeferredAdmitTracker(bool enable = spec_deferred_admit_enabled()) noexcept
        : enabled_(enable) {}

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] bool is_context_deferred() const noexcept { return ctx_deferred_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

    // Call between tokens (before ts_begin). Enables TierStream deferred
    // admission when `enabled_` is true, `speculative` is true, and `rows > 1`
    // (speculative verification pass). For single-row or non-speculative
    // multi-row passes (e.g. plain C=2/C=8 decode), disables deferred mode if
    // previously active so normal admission stays intact.
    template <class Context, class Unit = DefaultDeferredUnit>
    bool begin_pass(Context* ctx, std::uint32_t rows, bool speculative = true) {
        clear_rows();
        active_ = false;
        rows_ = 0;
        if (!enabled_ || !ctx) return false;
        if constexpr (!detail::has_ts_deferred_admit_set<Context>() ||
                      !detail::has_ts_deferred_admit_commit<Context, Unit>()) {
            (void)rows;
            (void)speculative;
            return false;
        } else {
            if (rows <= 1U || !speculative) {
                disable(ctx);
                return false;
            }
            if (!ctx_deferred_) {
                if (static_cast<int>(ts_dg_set_deferred_admit(ctx, 1)) != 0) {
                    return false;
                }
                ctx_deferred_ = true;
            }
            if (row_misses_.size() < rows) row_misses_.resize(rows);
            rows_ = rows;
            active_ = true;
            ++stats_.passes_started;
            return true;
        }
    }

    // Record a single cold miss at `row` for `(gated, unit)`.
    // Callers must only record units that were NOT resident before the pass.
    void record_miss(std::uint32_t row, std::int32_t gated, std::int32_t unit) {
        if (!active_ || row >= rows_ || gated < 0 || unit < 0) return;
        row_misses_[row].push_back(DeferredUnit{gated, unit});
    }

    // Record all cold misses for `rows` x `top_k` routed expert IDs on `gated`.
    // `ids` is row-major [rows][top_k] in global expert coordinates; entries
    // outside `[first_expert, first_expert + local_count)` are skipped.
    // `is_resident(local_unit)` must return true iff `local_unit` was already
    // resident before the pass began.
    template <class ResidentFn>
    void record_layer_routes(std::int32_t gated, const std::uint32_t* ids,
                             std::uint32_t rows, std::uint32_t top_k,
                             std::uint32_t first_expert, std::uint32_t local_count,
                             ResidentFn&& is_resident) {
        if (!active_ || !ids || gated < 0 || !local_count) return;
        const std::uint32_t n_rows = std::min(rows, rows_);
        for (std::uint32_t r = 0; r < n_rows; ++r) {
            auto& bucket = row_misses_[r];
            const std::uint32_t* row_ids = ids + std::size_t{r} * top_k;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t id = row_ids[k];
                if (id < first_expert || id - first_expert >= local_count) continue;
                const std::uint32_t local_u = id - first_expert;
                if (!is_resident(local_u)) {
                    bucket.push_back(DeferredUnit{gated, static_cast<std::int32_t>(local_u)});
                }
            }
        }
    }

    // Collect deduplicated, sorted cold units touched by rows where bit `r` of `row_mask` is set.
    // If `max_units > 0`, truncates the sorted list to at most `max_units`.
    [[nodiscard]] std::vector<DeferredUnit> collect_accepted_mask(std::uint64_t row_mask,
                                                                  std::uint32_t max_units = 0) const {
        std::vector<DeferredUnit> out;
        if (!active_) return out;
        const std::uint32_t limit = std::min<std::uint32_t>(rows_, 64U);
        std::size_t total = 0;
        for (std::uint32_t r = 0; r < limit; ++r) {
            if ((row_mask & (std::uint64_t{1} << r)) != 0ULL) total += row_misses_[r].size();
        }
        out.reserve(total);
        for (std::uint32_t r = 0; r < limit; ++r) {
            if ((row_mask & (std::uint64_t{1} << r)) != 0ULL) {
                out.insert(out.end(), row_misses_[r].begin(), row_misses_[r].end());
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        if (max_units > 0U && out.size() > max_units) out.resize(max_units);
        return out;
    }

    // Collect deduplicated, sorted cold units touched by rows [0, accepted_rows).
    // If `max_units > 0`, truncates the sorted list to at most `max_units`.
    [[nodiscard]] std::vector<DeferredUnit> collect_accepted(std::uint32_t accepted_rows,
                                                             std::uint32_t max_units = 0) const {
        std::vector<DeferredUnit> out;
        if (!active_) return out;
        const std::uint32_t limit = std::min(accepted_rows, rows_);
        std::size_t total = 0;
        for (std::uint32_t r = 0; r < limit; ++r) total += row_misses_[r].size();
        out.reserve(total);
        for (std::uint32_t r = 0; r < limit; ++r) {
            out.insert(out.end(), row_misses_[r].begin(), row_misses_[r].end());
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        if (max_units > 0U && out.size() > max_units) out.resize(max_units);
        return out;
    }

    // Call between tokens (after ts_end / ts_dg_end_rows and verification).
    // Commits only unique cold units touched by rows selected by `row_mask`
    // and discards any cold units touched only by unselected rows.
    template <class Context, class Unit = DefaultDeferredUnit>
    bool commit_accepted_mask(Context* ctx, std::uint64_t row_mask, std::uint32_t max_units = 0) {
        if (!active_ || !ctx) {
            active_ = false;
            rows_ = 0;
            clear_rows();
            return false;
        }
        if constexpr (!detail::has_ts_deferred_admit_commit<Context, Unit>()) {
            (void)row_mask;
            (void)max_units;
            active_ = false;
            rows_ = 0;
            clear_rows();
            return false;
        } else {
            const auto accepted = collect_accepted_mask(row_mask, max_units);
            const auto all_unique = collect_accepted(rows_, 0U);
            const std::uint64_t rejected_only =
                all_unique.size() > accepted.size() ? static_cast<std::uint64_t>(all_unique.size() - accepted.size()) : 0ULL;

            std::vector<Unit> payload;
            payload.reserve(accepted.size());
            for (const auto& u : accepted) {
                Unit item{};
                item.gated = u.gated;
                item.unit = u.unit;
                payload.push_back(item);
            }
            const bool ok = static_cast<int>(ts_dg_commit_admit(
                                ctx, payload.empty() ? nullptr : payload.data(),
                                static_cast<unsigned>(payload.size()))) == 0;
            active_ = false;
            rows_ = 0;
            clear_rows();
            if (ok) {
                ++stats_.passes_committed;
                stats_.units_committed += static_cast<std::uint64_t>(payload.size());
                stats_.units_rejected_only += rejected_only;
            }
            return ok;
        }
    }

    // Call between tokens (after ts_end / ts_dg_end_rows and verification).
    // Commits only unique cold units touched by rows [0, accepted_rows) and
    // discards any cold units touched only by rejected rows [accepted_rows, R).
    template <class Context, class Unit = DefaultDeferredUnit>
    bool commit_accepted(Context* ctx, std::uint32_t accepted_rows, std::uint32_t max_units = 0) {
        if (!active_ || !ctx) {
            active_ = false;
            rows_ = 0;
            clear_rows();
            return false;
        }
        if constexpr (!detail::has_ts_deferred_admit_commit<Context, Unit>()) {
            (void)accepted_rows;
            (void)max_units;
            active_ = false;
            rows_ = 0;
            clear_rows();
            return false;
        } else {
            const auto accepted = collect_accepted(accepted_rows, max_units);
            const auto all_unique = collect_accepted(rows_, 0U);
            const std::uint64_t rejected_only =
                all_unique.size() > accepted.size() ? static_cast<std::uint64_t>(all_unique.size() - accepted.size()) : 0ULL;

            std::vector<Unit> payload;
            payload.reserve(accepted.size());
            for (const auto& u : accepted) {
                Unit item{};
                item.gated = u.gated;
                item.unit = u.unit;
                payload.push_back(item);
            }
            const bool ok = static_cast<int>(ts_dg_commit_admit(
                                ctx, payload.empty() ? nullptr : payload.data(),
                                static_cast<unsigned>(payload.size()))) == 0;
            active_ = false;
            rows_ = 0;
            clear_rows();
            if (ok) {
                ++stats_.passes_committed;
                stats_.units_committed += static_cast<std::uint64_t>(payload.size());
                stats_.units_rejected_only += rejected_only;
            }
            return ok;
        }
    }

    // Discard all outstanding deferred candidates from the last pass.
    template <class Context, class Unit = DefaultDeferredUnit>
    void discard(Context* ctx) {
        if (!active_) return;
        if constexpr (detail::has_ts_deferred_admit_commit<Context, Unit>()) {
            if (ctx) {
                (void)ts_dg_commit_admit(ctx, static_cast<const Unit*>(nullptr), 0U);
                ++stats_.passes_discarded;
            }
        }
        active_ = false;
        rows_ = 0;
        clear_rows();
    }

    // Mark an externally-committed pass inactive without issuing a second commit.
    void finish_pass() noexcept {
        active_ = false;
        rows_ = 0;
        clear_rows();
    }

    // Restore TierStream's open-time admission mode between tokens.
    template <class Context>
    void disable(Context* ctx) {
        active_ = false;
        rows_ = 0;
        clear_rows();
        if (!ctx_deferred_) return;
        if constexpr (detail::has_ts_deferred_admit_set<Context>()) {
            if (ctx) (void)ts_dg_set_deferred_admit(ctx, 0);
        }
        ctx_deferred_ = false;
    }

private:
    void clear_rows() noexcept {
        for (auto& bucket : row_misses_) bucket.clear();
    }

    bool enabled_ = false;
    bool active_ = false;
    bool ctx_deferred_ = false;
    std::uint32_t rows_ = 0;
    std::vector<std::vector<DeferredUnit>> row_misses_;
    Stats stats_{};
};

}  // namespace strix::tier
