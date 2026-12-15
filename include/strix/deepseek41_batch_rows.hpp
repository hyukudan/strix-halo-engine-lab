#pragma once

// Row planning of a deepseek41 BatchForward step: the step's row limit, how a cohort's rows tile into steps, how a
// step's rows tile into the launches of the row-capped kernel sites, and the residency ledger a wide step is admitted
// against. Host only (no device or model file): BatchForward binds it, the tests exercise it alone.
//
// Three row counts:
//   segment_rows    one request's rows in a step (a decode row, a prompt chunk or a verify window): rings, snapshots
//                   and rollback are laid out for it. Never changes with the step width.
//   qualified_rows  the widest step with a device qualification (STRIX_DS41_BATCH_ROWS16=1).
//   physical_rows   the widest step the forward, the rank packets and the control frame carry. A step above
//                   qualified_rows is explicit (STRIX_DS41_BATCH_ROWS), greedy only, and admitted against the
//                   rank's residency budget.
//
// A step of R rows is one pass over the weights and one exchange per join for every row. Inside it, the kernel sites
// with a row cap (the Q8_0 x A8 and native FP8 x A8 products, the F16 and F8 rows, the router) launch in parts of at
// most their cap, each part the launch a narrower step makes for those rows; every other site takes R on its launch
// grid. So a row's arithmetic is that of a step holding only its part, which is the arithmetic of the request alone
// (the verify-window contract). The route builder is one launch of the compact split builder, the only builder that
// takes more than qualified_rows rows: the forward checks for it at load.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix {
class TokenSampler;
}

namespace strix::deepseek41::batch_rows {

// One row of the latest step whose token a sampler decides (BatchForward::sample_decode_rows): the row, the absolute
// position of the decided token and the request's sampler on the deciding rank (null on the other rank).
struct SampledRow {
    std::uint32_t row = 0;
    std::uint64_t position = 0;
    TokenSampler* sampler = nullptr;
};

inline constexpr std::uint32_t segment_rows = 8;
inline constexpr std::uint32_t qualified_rows = 16;
inline constexpr std::uint32_t physical_rows = 64;
// Rows of one launch of a capped kernel site (ds41::site_part_rows of hip_ds41_layer.hpp: enqueue_q8_0_a8,
// enqueue_f16_step_rows) and of the router (ds41::product_max_rows); the forward's translation unit asserts both.
inline constexpr std::uint32_t site_part_rows = 16;
inline constexpr std::uint32_t router_part_rows = 8;
// Sampled rows of one step: their indices travel in a 32-bit mask of the control frame and their logits in one
// exchange sized for qualified_rows rows.
inline constexpr std::uint32_t sampled_mask_rows = 32;
inline constexpr std::uint32_t sampled_rows_per_step = qualified_rows;
static_assert(segment_rows <= qualified_rows && qualified_rows <= physical_rows && physical_rows % segment_rows == 0U);

// ---- the step's row limit ----

// STRIX_DS41_BATCH_ROWS=N (a multiple of segment_rows in [segment_rows, physical_rows]) names the limit; without it
// STRIX_DS41_BATCH_ROWS16=1 is qualified_rows, =0 segment_rows, and anything else the model's default. Both ranks
// resolve the same value (the serve hello carries it). Any other STRIX_DS41_BATCH_ROWS text is refused
// (std::invalid_argument), never replaced by another limit: an arm of a comparison must not run at a width it did not
// name.
struct RowLimit {
    std::uint32_t rows = segment_rows;
    const char* source = "default";  // "rows" | "rows16" | "default"
    [[nodiscard]] constexpr bool wide() const noexcept { return rows > qualified_rows; }
};

[[nodiscard]] constexpr std::uint32_t parse_rows(std::string_view text) noexcept {
    if (text.empty() || text.size() > 2U) return 0U;
    std::uint32_t n = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') return 0U;
        n = n * 10U + static_cast<std::uint32_t>(c - '0');
    }
    return n >= segment_rows && n <= physical_rows && n % segment_rows == 0U ? n : 0U;
}

[[nodiscard]] constexpr RowLimit resolve_row_limit(const char* rows, const char* rows16, std::uint32_t default_rows) {
    if (rows != nullptr && rows[0] != '\0') {
        if (const auto n = parse_rows(rows); n != 0U) return {n, "rows"};
        throw std::invalid_argument("STRIX_DS41_BATCH_ROWS must be a multiple of 8 from 8 to 64");
    }
    if (rows16 != nullptr && (rows16[0] == '0' || rows16[0] == '1') && rows16[1] == '\0')
        return {rows16[0] == '0' ? segment_rows : qualified_rows, "rows16"};
    return {default_rows, "default"};
}

// ---- a cohort's rows in steps ----

// One request's rows of a round (consecutive positions; at most segment_rows).
struct Segment {
    std::uint32_t slot = 0, rows = 0;
};
struct StepTile {
    std::uint32_t first_segment = 0, segments = 0, rows = 0;
    [[nodiscard]] constexpr bool operator==(const StepTile&) const = default;
};
// The round's segments in steps of at most `limit` rows, in order, a segment never split (its rows share one step).
// The fewest steps a greedy fill gives: with every segment at most segment_rows and limit a multiple of it, a step
// only closes when the next segment does not fit.
[[nodiscard]] inline std::vector<StepTile> tile_steps(std::span<const Segment> segments, std::uint32_t limit) {
    if (limit < segment_rows || limit > physical_rows) throw std::invalid_argument("deepseek41 batch rows: step limit outside [8, 64]");
    std::vector<StepTile> steps;
    StepTile open;
    for (std::uint32_t i = 0; i < segments.size(); ++i) {
        const auto rows = segments[i].rows;
        if (rows == 0U || rows > segment_rows) throw std::invalid_argument("deepseek41 batch rows: a segment has 1..8 rows");
        for (std::uint32_t j = open.first_segment; j < i; ++j)
            if (segments[j].slot == segments[i].slot) {  // a slot holds one run of a step: its next run opens the next step
                steps.push_back(open);
                open = {i, 0U, 0U};
                break;
            }
        if (open.rows + rows > limit) {
            steps.push_back(open);
            open = {i, 0U, 0U};
        }
        ++open.segments;
        open.rows += rows;
    }
    if (open.segments != 0U) steps.push_back(open);
    return steps;
}
// Steps (weight passes, and exchanges per join) a round of `rows` single-row requests takes.
[[nodiscard]] constexpr std::uint32_t steps_for_rows(std::uint32_t rows, std::uint32_t limit) noexcept {
    return limit == 0U ? 0U : (rows + limit - 1U) / limit;
}

// ---- a step's rows in the launches of a capped site ----

struct RowPart {
    std::uint32_t first = 0, rows = 0;
    [[nodiscard]] constexpr bool operator==(const RowPart&) const = default;
};
struct RowParts {
    std::array<RowPart, physical_rows> part{};
    std::uint32_t count = 0;
    [[nodiscard]] constexpr const RowPart* begin() const noexcept { return part.data(); }
    [[nodiscard]] constexpr const RowPart* end() const noexcept { return part.data() + count; }
};
// rows in parts of at most `cap` rows, in order. rows <= cap: one part, the launch a narrower step makes.
[[nodiscard]] constexpr RowParts site_parts(std::uint32_t rows, std::uint32_t cap) {
    if (cap == 0U || rows > physical_rows) throw std::invalid_argument("deepseek41 batch rows: site parts geometry");
    RowParts out;
    for (std::uint32_t first = 0; first < rows; first += cap) out.part[out.count++] = {first, std::min(cap, rows - first)};
    return out;
}

// A forward that reserves the sampled head (BatchForwardOptions::sampling) keeps its step limit at qualified_rows: a
// wider step has no mask bit for its rows past sampled_mask_rows and one exchange of sampled_rows_per_step rows of
// logits, and the step planners do not place sampled rows. The forward refuses the combination at load, so a wide step
// carries greedy rows only and no cohort fails inside a step.
[[nodiscard]] constexpr bool sampling_admitted(std::uint32_t row_limit, bool sampling) noexcept {
    return !sampling || row_limit <= qualified_rows;
}
// The sampled rows of a step the forward takes: every index below the wire mask, at most sampled_rows_per_step of them.
[[nodiscard]] constexpr bool sampled_rows_admitted(std::uint64_t sampled_mask, std::uint32_t rows) noexcept {
    if (rows > physical_rows) return false;
    const std::uint64_t all = rows == 64U ? ~std::uint64_t{0} : (std::uint64_t{1} << rows) - 1U;
    if ((sampled_mask & ~all) != 0U || (sampled_mask >> sampled_mask_rows) != 0U) return false;
    std::uint32_t count = 0;
    for (std::uint64_t m = sampled_mask; m != 0U; m &= m - 1U) ++count;
    return count <= sampled_rows_per_step;
}
// Every row of the step as a 32-bit mask (rows past the mask are never sampled).
[[nodiscard]] constexpr std::uint32_t wire_all_rows(std::uint32_t rows) noexcept {
    return rows >= sampled_mask_rows ? ~std::uint32_t{0} : (std::uint32_t{1} << rows) - 1U;
}
[[nodiscard]] constexpr std::uint32_t wire_row_bit(std::uint32_t row) noexcept {
    return row < sampled_mask_rows ? std::uint32_t{1} << row : 0U;
}

// ---- residency ----

// What one rank holds resident, by owner: the forward's own entries (BatchForward::footprint's terms), the device
// bytes already held when the forward loads, and the owners its caller declares it still allocates afterwards.
struct Residency {
    struct Entry {
        std::string owner;
        std::uint64_t bytes = 0;
    };
    std::vector<Entry> entries;
    void add(std::string owner, std::uint64_t bytes) { entries.push_back({std::move(owner), bytes}); }
    [[nodiscard]] std::uint64_t total() const noexcept {
        std::uint64_t sum = 0;
        for (const auto& e : entries) sum = sum > UINT64_MAX - e.bytes ? UINT64_MAX : sum + e.bytes;  // saturates: never wraps under a budget
        return sum;
    }
};

// The budget a wide step is admitted against. No memory size is compiled in: it is the device's total bytes as the
// device reports them at load ("device"), or the deployment's explicit figure STRIX_DS41_RANK_BUDGET_MIB ("override";
// 0 there = no budget, "none").
struct RankBudget {
    std::uint64_t bytes = 0;  // 0: no budget, nothing is admitted against it
    const char* source = "none";
};
inline constexpr std::uint64_t max_budget_mib = std::uint64_t{1} << 30U;
// STRIX_DS41_RANK_BUDGET_MIB: whole MiB in decimal, at most max_budget_mib. Unset or empty: nullopt. Any other text is
// refused (std::invalid_argument), never replaced by another budget.
[[nodiscard]] inline std::optional<std::uint64_t> parse_budget_mib(const char* text) {
    if (text == nullptr || text[0] == '\0') return std::nullopt;
    std::uint64_t mib = 0;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') throw std::invalid_argument("STRIX_DS41_RANK_BUDGET_MIB must be a whole number of MiB (0 = no budget)");
        mib = mib * 10U + static_cast<std::uint64_t>(*p - '0');
        if (mib > max_budget_mib) throw std::invalid_argument("STRIX_DS41_RANK_BUDGET_MIB is above 2^30 MiB");
    }
    return mib;
}
[[nodiscard]] inline RankBudget resolve_budget(const char* override_mib, std::uint64_t device_total_bytes) {
    if (const auto mib = parse_budget_mib(override_mib)) return *mib == 0U ? RankBudget{0U, "none"} : RankBudget{*mib << 20U, "override"};
    return device_total_bytes == 0U ? RankBudget{0U, "none"} : RankBudget{device_total_bytes, "device"};
}

struct BudgetVerdict {
    bool fits = false;
    std::uint64_t total = 0;
    RankBudget budget;
    [[nodiscard]] std::uint64_t headroom() const noexcept { return fits && budget.bytes != 0U ? budget.bytes - total : 0U; }
    [[nodiscard]] std::uint64_t excess() const noexcept { return fits ? 0U : total - budget.bytes; }
};
[[nodiscard]] inline BudgetVerdict check_budget(const Residency& residency, const RankBudget& budget) noexcept {
    const auto total = residency.total();
    return {budget.bytes == 0U || total <= budget.bytes, total, budget};
}
// One line: the total against the budget and its source, then every owner. The ledger says itself what it covers.
[[nodiscard]] inline std::string describe(const Residency& residency, const BudgetVerdict& verdict) {
    const auto mib = [](std::uint64_t bytes) { return std::to_string((bytes + (std::uint64_t{1} << 19U)) >> 20U) + " MiB"; };
    std::string out = "resident " + mib(verdict.total) +
                      (verdict.budget.bytes != 0U ? " of budget " + mib(verdict.budget.bytes) + " (" + verdict.budget.source + ")" : std::string(" (no budget)")) + ":";
    for (const auto& e : residency.entries) out += " " + e.owner + " " + mib(e.bytes) + ";";
    return out;
}

// The forward's own entries at a step limit of `rows` (workspace and trellis are sized for that limit).
struct ForwardBytes {
    std::uint64_t weights = 0, trellis = 0, state_per_slot = 0, pool = 0, workspace = 0;
    std::uint32_t slots = 0;
    std::uint64_t hybrid = 0;  // hybrid rot-lut overlay (HybridDevice::device_bytes() + any non-HEADOUT head_rows)
};
// The rank's ledger when the forward loads: its own entries, `held_at_load` (the device's total minus free bytes at
// that moment: every owner already on the device, of this process or another), and `pending` (the owners the caller
// allocates on this rank after the forward, by name). Without pending owners the ledger says so: it then covers the
// forward and what is already held, not the rank's final residency.
[[nodiscard]] inline Residency rank_residency(const ForwardBytes& f, std::uint32_t rows, std::uint64_t held_at_load, const Residency& pending) {
    Residency r;
    r.add("weights", f.weights);
    r.add("trellis", f.trellis);
    if (f.hybrid != 0U) r.add("hybrid-rot-lut", f.hybrid);
    r.add("slot-state", f.state_per_slot * f.slots);
    r.add("kv-pool", f.pool);
    r.add("step-arena-" + std::to_string(rows) + "r", f.workspace);
    r.add("held-at-load", held_at_load);
    if (pending.entries.empty()) r.add("pending-owners-not-declared", 0U);
    for (const auto& e : pending.entries) r.add("pending:" + e.owner, e.bytes);
    return r;
}

}  // namespace strix::deepseek41::batch_rows
