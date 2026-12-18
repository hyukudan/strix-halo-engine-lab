#include "strix/cohort_small_plan.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <vector>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
enum class Decline { none, wide, no_rows, padding, alone };
struct Item {
    std::size_t member;
    std::uint32_t rows;
    bool operator==(const Item&) const = default;
};
struct Plan {
    std::vector<std::vector<Item>> groups;
    std::vector<Item> solo;
    std::vector<Decline> why;
    bool operator==(const Plan&) const = default;
};
void require(bool pass) {
    if (!pass) throw std::runtime_error("small cohort regression");
}
// Independent model of the established default first-fit and padding rules.
Plan reference(std::vector<Item> items, std::uint32_t fits_mask) {
    Plan plan{{}, {}, std::vector<Decline>(items.size(), Decline::none)};
    std::stable_sort(items.begin(), items.end(), [](Item a, Item b) { return a.rows > b.rows; });
    for (const auto item : items) {
        if (item.rows == 0 || item.rows >= 8) {
            plan.solo.push_back(item);
            plan.why[item.member] = item.rows ? Decline::wide : Decline::no_rows;
            continue;
        }
        auto destination = plan.groups.end();
        for (auto it = plan.groups.begin(); it != plan.groups.end(); ++it) {
            std::uint32_t total = item.rows;
            for (const auto x : *it) total += x.rows;
            if (total <= 8) { destination = it; break; }
        }
        if (destination == plan.groups.end()) plan.groups.push_back({item});
        else destination->push_back(item);
    }
    for (auto& group : plan.groups) {
        while (group.size() >= 2) {
            std::uint32_t total = 0;
            for (const auto x : group) total += x.rows;
            if (total == 4 || total == 8) break;
            const auto target = total < 4 ? 4U : 8U;
            bool repaired = false;
            for (std::size_t i = group.size(); i > 0 && !repaired; --i) {
                auto& x = group[i - 1];
                for (const auto factor : {2U, 4U}) {
                    const auto grown = x.rows * factor;
                    if (grown <= 8 && total - x.rows + grown == target &&
                        (fits_mask & (1U << x.member))) {
                        x.rows = grown; repaired = true; break;
                    }
                }
            }
            if (!repaired) {
                plan.why[group.back().member] = Decline::padding;
                plan.solo.push_back(group.back()); group.pop_back();
            }
        }
        if (group.size() == 1) {
            plan.why[group.front().member] = Decline::alone;
            plan.solo.push_back(group.front()); group.clear();
        }
    }
    return plan;
}
Plan actual(const std::vector<Item>& items, std::uint32_t fits_mask) {
    Plan plan;
    strix::cohort_default_small_plan<Item, Decline>(items, items.size(),
        [fits_mask](Item x, std::uint32_t) { return (fits_mask & (1U << x.member)) != 0; },
        [&](const auto& groups, const auto& solo, const auto& why) { plan = {groups, solo, why}; });
    return plan;
}
} // namespace

int main() {
    std::size_t checked = 0;
    // All C1..C4 row vectors with total <=8, including irregular padding,
    // zero-row declines, wide solos and every combination of owner fits.
    for (std::size_t count = 1; count <= 4; ++count) {
        std::size_t combinations = 1;
        for (std::size_t i = 0; i < count; ++i) combinations *= 9;
        for (std::size_t code = 0; code < combinations; ++code) {
            auto remainder = code;
            std::vector<Item> items;
            std::uint32_t total = 0;
            for (std::size_t i = 0; i < count; ++i) {
                const auto rows = static_cast<std::uint32_t>(remainder % 9);
                remainder /= 9; total += rows; items.push_back({i, rows});
            }
            if (total > 8) continue;
            require(strix::cohort_default_small_group(total, true));
            require(!strix::cohort_default_small_group(total, false));
            for (std::uint32_t mask = 0; mask < (1U << count); ++mask) {
                require(actual(items, mask) == reference(items, mask));
                ++checked;
            }
        }
    }
    for (std::uint32_t rows = 9; rows <= 16; ++rows)
        require(!strix::cohort_default_small_group(rows, true));
    // C4 depth-one windows form one eight-row verify with no padding.
    const auto c4 = actual({{0, 2}, {1, 2}, {2, 2}, {3, 2}}, 15);
    require(c4.groups.size() == 1 && c4.groups.front().size() == 4 && c4.solo.empty());
    std::cout << "PASS C1..C4 default/budget-small planner: " << checked << " cases\n";

    // Owner chunks of one shared-decoder verify pass: every lane runs exactly once, on an owner of 2/4/8 rows that
    // holds its real rows; a shared chunk is one 4- or 8-row window; a lone lane runs its own window.
    for (std::uint32_t real = 0; real <= 9; ++real) {
        const auto owner = strix::cohort_owner_rows(real, [](std::uint32_t) { return true; });
        require(real > 8 ? owner == 0 : owner == std::max<std::uint32_t>(2U, std::bit_ceil(std::max(real, 1U))));
    }
    require(strix::cohort_owner_rows(3, [](std::uint32_t r) { return r != 4U; }) == 8U);
    require(strix::cohort_owner_rows(5, [](std::uint32_t r) { return r != 8U; }) == 0U);
    std::size_t chunk_cases = 0;
    for (std::size_t lanes = 1; lanes <= 8; ++lanes) {
        std::size_t combinations = 1;
        for (std::size_t i = 0; i < lanes && combinations < 6561U; ++i) combinations *= 3;
        for (std::size_t code = 0; code < combinations; ++code) {
            std::vector<std::uint32_t> real(lanes), owners(lanes);
            auto remainder = code;
            for (std::size_t i = 0; i < lanes; ++i) {
                real[i] = std::array<std::uint32_t, 3>{1U, 3U, 6U}[remainder % 3];
                remainder /= 3;
                owners[i] = strix::cohort_owner_rows(real[i], [](std::uint32_t) { return true; });
            }
            for (const bool all_fit : {true, false}) {
                const auto plan = strix::cohort_chunk_plan(
                    owners, [all_fit](std::size_t, std::uint32_t rows) { return all_fit || rows <= 4U; });
                std::vector<int> seen(lanes, 0);
                std::size_t at = 0;
                for (const auto chunk : plan.chunks) {
                    require(chunk >= 1);
                    std::uint32_t total = 0;
                    for (std::size_t k = 0; k < chunk; ++k) {
                        const auto& q = plan.requests.at(at + k);
                        ++seen.at(q.lane);
                        require(q.rows >= real[q.lane] && (q.rows == 2 || q.rows == 4 || q.rows == 8));
                        total += q.rows;
                    }
                    require(chunk == 1 || total == 4 || total == 8);
                    at += chunk;
                }
                require(at == plan.requests.size() && at == lanes);
                for (const auto n : seen) require(n == 1);
                ++chunk_cases;
            }
        }
    }
    // C8 at one draft per lane (2 rows): two shared 8-row windows, no lone lane.
    const auto c8 = strix::cohort_chunk_plan(std::vector<std::uint32_t>(8, 2U), [](std::size_t, std::uint32_t) { return true; });
    require(c8.chunks == std::vector<std::size_t>{4, 4});
    std::cout << "PASS owner chunk plan: " << chunk_cases << " cases\n";
    // Plain lanes (budget tail, no drafts): every lane of a round of two or more rides a padded R2 owner in the shared
    // pass; a lone lane, an excluded lane or one whose owner does not fit keeps the serial verifier.
    static_assert(!strix::cohort_plain_lane_shares_pass(0U, true, false));
    static_assert(!strix::cohort_plain_lane_shares_pass(1U, true, false));
    static_assert(strix::cohort_plain_lane_shares_pass(2U, true, false));
    static_assert(strix::cohort_plain_lane_shares_pass(64U, true, false));
    static_assert(!strix::cohort_plain_lane_shares_pass(4U, false, false));
    static_assert(!strix::cohort_plain_lane_shares_pass(4U, true, true));
    // C4 / C8 tails: the padded owners make one shared plan (one chunk of 8 rows per four lanes), not lanes x solo.
    for (const std::size_t lanes : {4U, 8U}) {
        std::vector<std::uint32_t> owners;
        for (std::size_t i = 0; i < lanes; ++i)
            if (strix::cohort_plain_lane_shares_pass(lanes, true, false)) owners.push_back(2U);
        require(owners.size() == lanes);
        const auto tail = strix::cohort_chunk_plan(owners, [](std::size_t, std::uint32_t rows) { return rows == 2U; });
        require(tail.chunks == std::vector<std::size_t>(lanes / 4U, 4U));
    }
    std::cout << "PASS plain lanes share the pass\n";

    // The incumbent max_window clamp: a decoder window the verify pass can always give a prefix owner. For every set
    // of admitted owners {2, 4, 8} and rows 0..9: w <= rows, every r in [2, w] has a cohort_owner_rows owner (the
    // invariant behind forward_round's "fits no prefix owner" throw) and w is the widest such window.
    std::size_t window_cases = 0;
    for (std::uint32_t mask = 0; mask < 8U; ++mask) {
        const auto fits = [mask](std::uint32_t owner) {
            return (owner == 2U && (mask & 1U)) || (owner == 4U && (mask & 2U)) || (owner == 8U && (mask & 4U));
        };
        for (std::uint32_t rows = 0; rows <= 9; ++rows) {
            const auto w = strix::cohort_max_window(rows, fits);
            require(w <= rows && (rows == 0U || w >= 1U));
            for (std::uint32_t r = 2; r <= w; ++r) require(strix::cohort_owner_rows(r, fits) != 0U);
            if (w < rows && rows >= 2U) require(strix::cohort_owner_rows(w + 1U, fits) == 0U);
            if (rows <= 1U) require(w == rows);
            if (mask == 0U && rows >= 1U) require(w == 1U);
            if (mask == 7U && rows <= 8U) require(w == rows);  // every owner fits: the window is unchanged
            ++window_cases;
        }
    }
    const auto all = [](std::uint32_t) { return true; };
    const auto none = [](std::uint32_t) { return false; };
    const auto only2 = [](std::uint32_t r) { return r == 2U; };
    const auto not4 = [](std::uint32_t r) { return r != 4U; };
    require(strix::cohort_max_window(8, all) == 8U);    // normal operation
    require(strix::cohort_max_window(6, all) == 6U);
    for (std::uint32_t rows = 1; rows <= 8; ++rows)     // lineage history cap: every owner refused
        require(strix::cohort_max_window(rows, none) == 1U);
    require(strix::cohort_max_window(8, only2) == 2U);  // context room for two rows only
    require(strix::cohort_max_window(3, only2) == 2U);  // the crash: lane 3 window of 3 rows fits no prefix owner
    require(strix::cohort_owner_rows(strix::cohort_max_window(3, only2), only2) == 2U);
    require(strix::cohort_max_window(3, not4) == 3U);   // 2 and 8 fit, 4 does not: the 3-row window takes owner 8
    require(strix::cohort_owner_rows(3, not4) == 8U);
    require(strix::cohort_max_window(8, not4) == 8U);
    std::cout << "PASS incumbent max window fits a prefix owner: " << window_cases << " cases\n";

    // T7: --mtp-spec-min-p 0 and a non-power-of-two cohort window. max_window probes each owner with owner - 1
    // candidates (cohort_prefix_fits -> mtp_window_candidates_fit), then the round admits the lane's real candidates
    // on the smallest owner (cohort_fits). Under min_probability == 0 the single-window rule wants candidates + 1 >=
    // owner rows, so a 3-row window (2 drafts) on R4 and a 5/6/7-row window on R8 fit the probe but not the round:
    // the cohort rule (any non-empty draft of a prefix window) admits every one of them.
    for (const float min_p : {0.0F, 0.25F}) {
        for (std::uint32_t rows = 2U; rows <= 8U; ++rows) {
            const auto candidates = static_cast<std::size_t>(rows - 1U);
            const auto owner = strix::cohort_owner_rows(rows, [](std::uint32_t) { return true; });
            require(owner == std::bit_ceil(rows));
            require(strix::mtp_window_candidates_fit(true, min_p, owner - 1U, owner));  // the max_window probe
            const auto admitted = strix::cohort_owner_rows(rows, [&](std::uint32_t) {
                return strix::mtp_cohort_candidates_fit(true, candidates);
            });
            require(admitted == owner);
            const bool single = strix::mtp_window_candidates_fit(true, min_p, candidates, owner);
            require(single == (min_p > 0.0F || std::has_single_bit(rows)));
        }
    }
    require(!strix::mtp_window_candidates_fit(true, 0.0F, 2U, 4U));  // 3-row window on R4: the pre-fix mismatch
    require(!strix::mtp_window_candidates_fit(true, 0.0F, 4U, 8U));  // 5-row window on R8
    require(strix::mtp_cohort_candidates_fit(true, 2U) && strix::mtp_cohort_candidates_fit(true, 4U));
    require(strix::mtp_window_candidates_fit(true, 0.0F, 3U, 4U) && strix::mtp_window_candidates_fit(true, 0.0F, 7U, 8U));
    require(strix::mtp_window_candidates_fit(false, 0.5F, 1U, 2U) && !strix::mtp_window_candidates_fit(false, 0.5F, 1U, 4U));
    // An empty draft never fits a cohort window by itself (forward_cohort probes it with one candidate), nor does a
    // window of a verifier without prefix owners.
    static_assert(!strix::mtp_cohort_candidates_fit(true, 0U));
    static_assert(!strix::mtp_cohort_candidates_fit(false, 3U));
    std::cout << "PASS min_probability 0 cohort window admission\n";

    // Active-row prefix of one cohort request: greedy rows trim freely; a sampled or policy-selected lane trims only
    // to two or more rows of a serial-equivalent owner; 0 (every row) is always admitted; never past the owner.
    for (const std::uint32_t rows : {2U, 4U, 8U})
        for (std::uint32_t active = 0U; active <= rows + 1U; ++active)
            for (const bool policy : {false, true})
                for (const bool serial : {false, true}) {
                    const bool want = active <= rows && (active == 0U || !policy || (active >= 2U && serial));
                    require(strix::mtp_cohort_active_rows_admitted(active, rows, policy, serial) == want);
                }
    static_assert(strix::mtp_cohort_active_rows_admitted(1U, 2U, false, false));
    static_assert(!strix::mtp_cohort_active_rows_admitted(1U, 2U, true, true));
    static_assert(strix::mtp_cohort_active_rows_admitted(5U, 8U, true, true));
    static_assert(!strix::mtp_cohort_active_rows_admitted(5U, 8U, true, false));
    static_assert(!strix::mtp_cohort_active_rows_admitted(9U, 8U, false, true));

    // Regimes: a sampled lane, an image lane below its boundary or a lane without a fitting pending owner keeps the
    // round incumbent; a constrained lane joins speculative / batched but not wide.
    static_assert(!strix::cohort_regime_lane_declines(false, false, false, true, true));
    static_assert(!strix::cohort_regime_lane_declines(false, true, false, true, false));
    static_assert(strix::cohort_regime_lane_declines(false, true, false, true, true));
    static_assert(strix::cohort_regime_lane_declines(true, false, false, true, false));
    static_assert(strix::cohort_regime_lane_declines(false, false, true, true, false));
    static_assert(strix::cohort_regime_lane_declines(false, true, false, false, false));

    // Budget-tail lanes and active rows: sampled / constrained windows of two or more rows on a fitting (serial-
    // equivalent) owner join the wide pass and trim to their rows; their lone pending row verifies alone.
    std::size_t probes = 0;
    const auto fits = [&probes](bool v) { return [&probes, v] { ++probes; return v; }; };
    for (std::uint32_t rows = 1U; rows <= 8U; ++rows)
        for (const bool policy : {false, true})
            for (const bool image : {false, true})
                for (const bool owner : {false, true}) {
                    require(strix::cohort_budget_tail_lane_admitted(rows, policy, image, fits(owner)) ==
                            (!image && owner && (rows >= 2U || !policy)));
                    require(strix::cohort_policy_row_verifies_alone(rows, policy) == (rows == 1U && policy));
                    for (const bool wide : {false, true})
                        require(strix::cohort_request_active_rows(wide, rows, policy, fits(owner)) ==
                                (wide && (!policy || (rows >= 2U && owner)) ? rows : 0U));
                }
    // A plain lane's wide active rows never consult the prefix owner (the established greedy trim is unchanged).
    probes = 0;
    require(strix::cohort_request_active_rows(true, 5U, false, fits(false)) == 5U && probes == 0U);
    require(strix::cohort_request_active_rows(false, 5U, true, fits(true)) == 0U && probes == 0U);
    require(strix::cohort_request_active_rows(true, 1U, true, fits(true)) == 0U && probes == 0U);
    require(strix::cohort_request_active_rows(true, 5U, true, fits(true)) == 5U && probes == 1U);
    std::cout << "PASS selection / sampled cohort admission\n";
}
