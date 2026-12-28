#pragma once
#include "strix/env_flags.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix {
// Native operator tiles have their own physical limits. A wide forward runs
// several tiles per operator while keeping every session window intact.
// The narrow band (<= 16 sessions / 32 rows) keeps its launch shapes; the
// operators accept the full logical band (64 sessions / 128 rows) as row tiles
// of the same kernels, so a C64 round runs as one wide pass.
inline constexpr std::uint32_t kCohortNarrowSessions = 16U;
inline constexpr std::uint32_t kCohortNarrowRows = 32U;
inline constexpr std::uint32_t kCohortOperatorMaxSessions = 64U;
inline constexpr std::uint32_t kCohortOperatorMaxRows = 128U;

struct CohortWidthLimits {
    std::uint32_t max_sessions;
    std::uint32_t step_rows;
    std::uint32_t joint_rows;
    std::uint32_t draft_rows_per_lane;  // physical rows including the anchor, when drafting is enabled
};

inline constexpr std::array<CohortWidthLimits, 3> kCohortWidthLimits{{
    {kCohortNarrowSessions, 16U, kCohortNarrowRows, 0U},
    {32U, 32U, 64U, 4U},
    {kCohortOperatorMaxSessions, 64U, kCohortOperatorMaxRows, 4U},
}};

// Widths outside the extended bands keep the legacy configuration.
[[nodiscard]] constexpr const CohortWidthLimits& cohort_width_limits(std::size_t lanes) noexcept {
    for (const auto& limits : kCohortWidthLimits)
        if (lanes <= limits.max_sessions) return limits;
    return kCohortWidthLimits.front();
}

// The producer and combine may use different scopes. Order every detached
// producer before selecting the wide, chunk or member combine on their common stream.
template<class Owner, class Member, class MemberOwner, class Join>
void join_cohort_combine(std::span<Owner* const> primaries, std::span<Member> members,
                        std::uint32_t layer, MemberOwner member_owner, Join join) {
    for (auto* primary : primaries) if (primary) join(*primary, layer);
    for (auto& member : members) join(member_owner(member), layer);
}

struct CohortRowLaunch {
    std::size_t offset = 0;
    std::size_t rows = 0;
};
// For 0..128 rows; zero-row entries are unused. Up to 32 rows: split only if >=2 pad rows are saved to amortize
// extra launches. Above 32 rows, full 32-row launches come first and the tail follows the same rule.
inline constexpr std::size_t kCohortRowSplitMax = 6U;
constexpr std::array<CohortRowLaunch, kCohortRowSplitMax> cohort_row_split(std::size_t count) {
    if (count > kCohortOperatorMaxRows) throw std::invalid_argument("cohort row split requires 0..128 rows");
    std::array<CohortRowLaunch, kCohortRowSplitMax> plan{};
    std::size_t offset = 0;
    std::size_t launch = 0;
    while (count > kCohortNarrowRows) {
        plan[launch++] = {offset, kCohortNarrowRows};
        offset += kCohortNarrowRows;
        count -= kCohortNarrowRows;
    }
    if (count == 15U || count == 31U) {
        plan[launch] = {offset, count + 1U};
        return plan;
    }
    while (count != 0U) {
        const auto rows = count >= 32U ? 32U : count >= 16U ? 16U : count >= 8U ? 8U : count;
        plan[launch++] = {offset, rows};
        offset += rows;
        count -= rows;
    }
    return plan;
}
// Whole sessions of a cohort step packed in order into consecutive launches of at most `capacity` rows (a session's
// rows never straddle two launches). Returns the session index where each launch ends (the last is
// session_rows.size()); empty for no sessions. Used by the wide row launchers whose row table holds `capacity` rows:
// the split-K HC table (32) and the exact R <= 8 window kernels, whose per-row arithmetic does not depend on the
// launch's row count, so every row keeps its own bits in any packing.
inline std::vector<std::size_t> cohort_session_tiles(std::span<const std::uint32_t> session_rows, std::uint32_t capacity) {
    std::vector<std::size_t> ends;
    std::uint32_t count = 0;
    for (std::size_t s = 0; s < session_rows.size(); ++s) {
        const auto rows = session_rows[s];
        if (rows == 0U || rows > capacity) throw std::invalid_argument("cohort session tile needs 1..capacity rows per session");
        if (count + rows > capacity) { ends.push_back(s); count = 0; }
        count += rows;
    }
    if (!session_rows.empty()) ends.push_back(session_rows.size());
    return ends;
}
// Unsplit tiling of a 0..128-row cohort operator into launches of at most `tile` rows (32, or the 64-row wide
// tile): full tiles first, then one tail of 1..8 rows (own form) or padded to 16, 32 or `tile` rows. Each launch
// streams that operator's weights once, so the wide tile halves that operator's sweeps of a 33..128-row step (2 -> 1
// at 64 rows, 4 -> 2 at 128); other families keep their own tiles (multi-request-cohort.md). Rows keep their order;
// a padded launch extends past `count` (its padding rows get private storage: cohort_pad_layout).
inline constexpr std::size_t kCohortWideTileRows = 64U;
constexpr std::array<CohortRowLaunch, kCohortRowSplitMax> cohort_tile_plan(std::size_t count, std::size_t tile) {
    if (count > kCohortOperatorMaxRows) throw std::invalid_argument("cohort tile plan requires 0..128 rows");
    if (tile != kCohortNarrowRows && tile != kCohortWideTileRows)
        throw std::invalid_argument("cohort tile plan requires a 32- or 64-row tile");
    std::array<CohortRowLaunch, kCohortRowSplitMax> plan{};
    if (count == 0U) return plan;
    std::size_t offset = 0;
    std::size_t launch = 0;
    for (; count - offset > tile; offset += tile) plan[launch++] = {offset, tile};
    const auto tail = count - offset;
    plan[launch] = {offset, tail <= 8U ? tail : tail <= 16U ? 16U : tail <= 32U ? 32U : tile};
    return plan;
}
// Rows a plan launches (>= count when its last launch is padded).
constexpr std::size_t cohort_plan_padded_rows(const std::array<CohortRowLaunch, kCohortRowSplitMax>& plan, std::size_t count) {
    std::size_t padded = count;
    for (const auto& launch : plan) padded = std::max(padded, launch.offset + launch.rows);
    return padded;
}
// Private storage of the padding rows of a padded cohort launch. Each padding row gets its own workspace and its own
// output slice (256-byte aligned), so the per-row CTAs of a padded launch (e.g. the norm dispatch, blockIdx.y = row)
// never share an address: no write race between padding rows, and none with a real row.
struct CohortPadLayout {
    std::uint64_t workspace_bytes = 0;  // per padding row, aligned
    std::uint64_t output_bytes = 0;     // per padding row, aligned
    std::uint64_t stride = 0;           // workspace + output
    std::uint64_t bytes = 0;            // all padding rows
    [[nodiscard]] constexpr std::uint64_t workspace(std::size_t pad_row) const noexcept { return pad_row * stride; }
    [[nodiscard]] constexpr std::uint64_t output(std::size_t pad_row) const noexcept { return pad_row * stride + workspace_bytes; }
};
constexpr CohortPadLayout cohort_pad_layout(std::size_t pad_rows, std::uint64_t workspace_bytes, std::uint64_t output_bytes) noexcept {
    CohortPadLayout layout;
    layout.workspace_bytes = (workspace_bytes + 255U) / 256U * 256U;
    layout.output_bytes = (output_bytes + 255U) / 256U * 256U;
    layout.stride = layout.workspace_bytes + layout.output_bytes;
    layout.bytes = static_cast<std::uint64_t>(pad_rows) * layout.stride;
    return layout;
}
namespace detail {
// One process-wide setting, read once by the callers' statics (nullptr when unset).
inline const char* cohort_setting(const char* name) noexcept {
    return ::strix::envcfg::lookup_unrecorded(name);
}
}  // namespace detail
// Served MTP cohort policy: <=8 rows -> default path, 9-15 -> wide R16 MoE,
// exactly 16 -> wide with project G=4. STRIX_COHORT_AUTO=0 restores the old defaults; explicit knobs win.
inline bool cohort_auto() {
    static const bool enabled = [] {
        const char* value = detail::cohort_setting("STRIX_COHORT_AUTO");
        if (!value) return true;
        return !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}
inline std::uint32_t cohort_step_rows() {
    static const std::uint32_t rows = [] {
        const char* value = detail::cohort_setting("STRIX_COHORT_STEP_ROWS");
        if (!value) return cohort_auto() ? kCohortWidthLimits.front().step_rows : 8U;
        return std::string_view(value) == "16" ? 16U : 8U;
    }();
    return rows;
}
// STRIX_COHORT_STEP_ROWS given explicitly (the planners then keep cohort_step_rows() as set).
inline bool cohort_step_rows_explicit() {
    static const bool set = [] {
        return detail::cohort_setting("STRIX_COHORT_STEP_ROWS") != nullptr;
    }();
    return set;
}
// The step a cohort planner bins its rows into (cohort_step_chunks). A step wider than the largest prefix owner
// (owner_rows) has no owner that holds its rows, so a step that is not run wide (one launch over every chunk) runs
// once per member instead of once per chunk. The wide step is therefore planned only when the members' windows run
// every chunk-shared row family wide (wide_rows_complete); otherwise the step is the owner's width, where every such
// family runs once per chunk. An explicit step (explicit_rows) is kept as set.
[[nodiscard]] constexpr std::uint32_t cohort_plan_step_rows(std::uint32_t step_rows, bool explicit_rows,
                                                            bool wide_rows_complete, std::uint32_t owner_rows) noexcept {
    return explicit_rows || wide_rows_complete || step_rows <= owner_rows ? step_rows : owner_rows;
}
inline std::uint32_t cohort_plan_step_rows(bool wide_rows_complete, std::uint32_t owner_rows) {
    return cohort_plan_step_rows(cohort_step_rows(), cohort_step_rows_explicit(), wide_rows_complete, owner_rows);
}
// The joint cycle's row budget (STRIX_COHORT_ROWS=16|32, default 32): every cohort route's cycle holds at most
// max(this, 2 * lanes) verify rows (the batch runner's joint cycle and the serve cohort route).
inline std::uint32_t cohort_joint_rows() {
    static const std::uint32_t rows = [] {
        const char* value = detail::cohort_setting("STRIX_COHORT_ROWS");
        return value && std::atoi(value) == 16 ? 16U : kCohortWidthLimits.front().joint_rows;
    }();
    return rows;
}
// The draft budget of a decoder that buys draft rows by price (the serve cohort route's max_draft_by_live): one
// widest cohort step (cohort_step_rows(), 16 by default), so from 5 live lanes on a round is one weight pass of the
// expert union instead of 2-4 steps; at most 4 lanes the table equals the joint budget's. STRIX_COHORT_ROWS set
// (16 | 32) overrides it (32 = the joint cycle's budget, the former table). The joint cycle keeps cohort_joint_rows().
inline std::uint32_t cohort_priced_rows() {
    static const std::uint32_t rows = [] {
        if (detail::cohort_setting("STRIX_COHORT_ROWS")) return cohort_joint_rows();
        return cohort_step_rows();
    }();
    return rows;
}
// A decoder that prices each round's depth class before drafting (serve::round_class_price_enabled, FAST/TURBO) never
// drafts rows it will not verify and never pays a partial owner, so its budget is the joint cycle's (32 rows: up to 4 rows
// per lane at 5..8 lanes); the class price then picks one step (16 rows) or the joint rows per round from the lanes'
// acceptance and the measured round walls. STRIX_COHORT_ROWS set keeps its value either way.
inline std::uint32_t cohort_priced_rows(bool class_priced_rounds) {
    if (class_priced_rounds && !detail::cohort_setting("STRIX_COHORT_ROWS")) return cohort_joint_rows();
    return cohort_priced_rows();
}
// The priced cycle's row budget at `lanes` lanes, at least two rows per lane: every pricer of the decoder's draft rows
// (the by-live table and a regime's per-round cap) uses it, so a narrower step (STRIX_COHORT_STEP_ROWS=8) splits the
// round into more chunks instead of leaving every lane without a draft (8 rows / 8 lanes = the certain row only).
[[nodiscard]] constexpr std::uint32_t cohort_priced_budget(std::uint32_t priced_rows, std::uint32_t lanes) noexcept {
    return priced_rows > 2U * lanes ? priced_rows : 2U * lanes;
}
inline std::uint32_t cohort_priced_budget(std::uint32_t lanes) { return cohort_priced_budget(cohort_priced_rows(), lanes); }
inline std::uint32_t cohort_round_budget(std::uint32_t lanes, bool class_priced_rounds) {
    return cohort_priced_budget(cohort_priced_rows(class_priced_rounds), lanes);
}
// A budget group of at most 8 rows runs the default small plan (STRIX_COHORT_SMALL_DEFAULT=1|0, default cohort_auto()).
inline bool cohort_small_default() {
    static const bool enabled = [] {
        const char* value = detail::cohort_setting("STRIX_COHORT_SMALL_DEFAULT");
        if (!value) return cohort_auto();
        return std::string_view(value) == "1";
    }();
    return enabled;
}
// Input is already in stable descending window order; a session is never split.
// The narrow owner path keeps its original specialized sums. Wider steps
// accept any sum and form their native owner chunks separately.
inline std::vector<std::vector<std::size_t>> cohort_step_plan(
    std::span<const std::uint32_t> rows, std::uint32_t cap) {
    std::vector<std::vector<std::size_t>> bins;
    std::vector<std::uint32_t> sums;
    for (std::size_t index = 0; index < rows.size(); ++index) {
        bool placed = false;
        for (std::size_t bin = 0; bin < bins.size(); ++bin) {
            if (sums[bin] <= cap && rows[index] <= cap - sums[bin]) {
                bins[bin].push_back(index); sums[bin] += rows[index]; placed = true; break;
            }
        }
        if (!placed) { bins.push_back({index}); sums.push_back(rows[index]); }
    }
    if (cap > kCohortWidthLimits.front().step_rows) return bins;
    std::vector<std::vector<std::size_t>> result;
    for (std::size_t bin = 0; bin < bins.size(); ++bin) {
        auto& entries = bins[bin];
        std::vector<std::size_t> tail;
        while (entries.size() >= 2U && sums[bin] != 4U && sums[bin] != 8U && sums[bin] != 16U) {
            tail.push_back(entries.back()); sums[bin] -= rows[entries.back()]; entries.pop_back();
        }
        result.push_back(entries);
        for (auto index = tail.rbegin(); index != tail.rend(); ++index) result.push_back({*index});
    }
    return result;
}

// The joint cycle's verify passes, shared by every cohort route of the engine (the batch runner's budget cohorts and
// the serve::CohortDecoder backend), so the two routes plan the same passes from the same windows.
//
// cohort_budget_groups: window rows in stable descending order, first-fit into groups of at most `budget` rows; a
// window of 0 rows joins no group (the caller runs it alone). Returns input indices per group, input order kept.
inline std::vector<std::vector<std::size_t>> cohort_budget_groups(std::span<const std::uint32_t> rows,
                                                                  std::uint32_t budget) {
    std::vector<std::vector<std::size_t>> groups;
    std::vector<std::uint32_t> sums;
    for (std::size_t index = 0; index < rows.size(); ++index) {
        if (!rows[index]) continue;
        bool placed = false;
        for (std::size_t g = 0; g < groups.size() && !placed; ++g)
            if (sums[g] + rows[index] <= budget) { groups[g].push_back(index); sums[g] += rows[index]; placed = true; }
        if (!placed) { groups.push_back({index}); sums.push_back(rows[index]); }
    }
    return groups;
}

// One step of a budget group: members (indices into the group's rows) and the idle prefix owner they share; a chunk
// of one, or of two or more without an idle owner (primary null), runs its members alone.
template <class Owner>
struct CohortStepChunk {
    std::vector<std::size_t> members;
    std::shared_ptr<Owner> primary;
};
// cohort_step_chunks: a group's rows (stable descending order, every entry > 0) binned into cohort steps of `step`
// rows (cohort_step_plan). owner(k, rows) is member k's prefix owner of `rows` rows (null: none). The owners the
// members verify with this cycle (owner(k, rows[k]), asked once per member in order) are busy; each chunk of two or
// more takes the first idle owner(k, min(total, owner_rows)) over the members in order.
// Nonzero wide_step additionally bounds the logical bins before forming physical chunks.
template <class Owner, class OwnerOf>
std::vector<CohortStepChunk<Owner>> cohort_step_chunks(std::span<const std::uint32_t> rows, std::uint32_t step,
                                                       std::uint32_t owner_rows, OwnerOf&& owner,
                                                       std::uint32_t wide_step = 0U) {
    auto plan = [&] {
        if (wide_step == 0U) return cohort_step_plan(rows, step);
        // Keep arbitrary sums in the wide step. Within it, use the existing
        // physical chunks so that operators can still fall back to their owners.
        std::vector<std::vector<std::size_t>> chunks;
        for (const auto& bin : cohort_step_plan(rows, wide_step)) {
            std::vector<std::uint32_t> counts;
            for (const auto j : bin) counts.push_back(rows[j]);
            for (auto& chunk : cohort_step_plan(counts, step)) {
                for (auto& j : chunk) j = bin[j];
                chunks.push_back(std::move(chunk));
            }
        }
        return chunks;
    }();
    std::vector<const Owner*> used;
    for (std::size_t k = 0; k < rows.size(); ++k) used.push_back(owner(k, rows[k]).get());
    std::vector<CohortStepChunk<Owner>> out;
    for (auto& indices : plan) {
        CohortStepChunk<Owner> chunk{std::move(indices), nullptr};
        if (chunk.members.size() >= 2U) {
            std::uint32_t total = 0;
            for (const auto j : chunk.members) total += rows[j];
            for (std::size_t k = 0; k < rows.size(); ++k) {
                auto o = owner(k, std::min(total, owner_rows));
                if (o && std::find(used.begin(), used.end(), o.get()) == used.end()) { chunk.primary = std::move(o); break; }
            }
            if (chunk.primary) used.push_back(chunk.primary.get());
        }
        out.push_back(std::move(chunk));
    }
    return out;
}

// The draft rows per lane by live lanes of a cohort route whose cycle holds `budget` rows on prefix owners of at most
// `owner_rows` rows. A shared step runs on an owner no member verifies with (cohort_step_chunks), so a lane that
// shares holds fewer rows than the largest owner: at n >= 2 live lanes a lane gets the largest power of two
// <= min(owner_rows / 2, max(budget / n, rows_per_lane)) rows, alone (n = 1) up to owner_rows; minus its certain row.
// A selected width may supply a per-lane floor, pricing a budget that grows in proportion to live lanes. Entry n - 1 is the cap
// at n live lanes (serve::CohortConfig::max_draft_by_live), n = 1..max_lanes. Budget 8 gives {7, 3, 1, ...}.
[[nodiscard]] inline std::uint32_t cohort_draft_rows_for_width(std::uint32_t budget, std::uint32_t owner_rows,
                                                              std::uint32_t lanes,
                                                              std::uint32_t rows_per_lane = 0U) {
    if (lanes == 0U) return 0U;
    const auto largest = lanes == 1U ? owner_rows : owner_rows / 2U;
    const auto room = std::min(largest, std::max(budget / lanes, rows_per_lane));
    std::uint32_t rows = 1U;
    while (rows <= room / 2U) rows *= 2U;
    return rows - 1U;
}

inline std::vector<std::uint32_t> cohort_draft_rows_by_live(std::uint32_t budget, std::uint32_t owner_rows,
                                                            std::uint32_t max_lanes) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t live = 0U; live < std::max(max_lanes, 1U); ++live)
        out.push_back(cohort_draft_rows_for_width(budget, owner_rows, live + 1U));
    return out;
}
}
