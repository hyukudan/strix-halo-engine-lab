// pi-c8glue: the fused exact window-union plan (src/moe_core/hip_moe_exact_rows.inc exact_rows_plan_kernel) against the
// dispatch sequence it replaces (clear of [0, offsets), exact_grouped_count / scan / fill and exact_rows_summary_kernel).
// CPU models of both: every word of [0, offsets + E + 1) must be equal (Summary, status, zero gap, counts region with the
// touched list, offsets), and each expert's pair list must hold the same pairs (the sequence fills in atomics order, the
// fused block in ascending order). Invalid routes, nonfinite weights, duplicate experts in a row, narrow windows and wide
// cohort unions, active < rows. A wrong per-expert contribution is shown to differ (sensitivity control).
#include "strix/moe/exact_grouped_workspace.hpp"
#include "strix/moe/exact_rows_plan.hpp"
#include "strix/q51_known_rows.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
std::uint64_t state = 0x2545f4914f6cdd1dULL;
std::uint64_t next() { state ^= state << 13U; state ^= state >> 7U; state ^= state << 17U; return state; }
int failures = 0, cases = 0;
void require(bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++failures; } }

struct Step {
    std::uint32_t rows = 0, top_k = 0, experts = 0, summary_rows = 0, active = 0;
    bool wide = false;
    std::vector<std::uint32_t> route;
    std::vector<float> weight;
};
struct Arena {
    std::vector<std::uint32_t> words;
    std::uint64_t offsets = 0, pairs = 0;
};
Arena make_arena(const Step& s) {
    const auto layout = strix::q51_known_rows::exact_union_layout(std::max(s.summary_rows, s.rows), s.experts, s.top_k);
    Arena a;
    a.words.assign(static_cast<std::size_t>(layout.bytes / 4U), 0xa5a5a5a5U);   // poison: every planned word is written
    a.offsets = layout.offsets / 4U;
    a.pairs = layout.pairs / 4U;
    return a;
}
void put_summary(Arena& a, const strix::q51_known_rows::Summary& summary) {
    const auto words = std::bit_cast<std::array<std::uint32_t, sizeof(summary) / 4U>>(summary);
    std::copy(words.begin(), words.end(), a.words.begin());
}
bool valid(const Step& s, std::uint32_t p) { return s.route[p] < s.experts && std::isfinite(s.weight[p]); }

// The dispatch sequence: clear, count, scan (cursor aliases counts), fill in a shuffled order, single-thread summary.
Arena sequence(const Step& s) {
    auto a = make_arena(s);
    const auto layout = strix::q51_known_rows::exact_union_layout(std::max(s.summary_rows, s.rows), s.experts, s.top_k);
    std::fill(a.words.begin(), a.words.begin() + static_cast<std::ptrdiff_t>(layout.offsets / 4U), 0U);
    auto& status = a.words[layout.status / 4U];
    auto* counts = a.words.data() + layout.counts / 4U;
    auto* offsets = a.words.data() + a.offsets;
    auto* pairs = a.words.data() + a.pairs;
    const auto assignments = s.rows * s.top_k;
    for (std::uint32_t p = 0; p < assignments; ++p) {
        if (!valid(s, p)) { status |= 1U; continue; }
        ++counts[s.route[p]];
    }
    std::uint32_t sum = 0;
    for (std::uint32_t e = 0; e < s.experts; ++e) { const auto n = counts[e]; offsets[e] = sum; counts[e] = sum; sum += n; }
    offsets[s.experts] = sum;
    if (status == 0U) {
        std::vector<std::uint32_t> order(assignments);
        for (std::uint32_t p = 0; p < assignments; ++p) order[p] = p;
        for (std::uint32_t i = assignments; i > 1U; --i) std::swap(order[i - 1U], order[next() % i]);
        for (const auto p : order) pairs[counts[s.route[p]]++] = p;
    }
    strix::q51_known_rows::Summary summary{};   // the cleared header: all zero
    const auto bad = status;
    summary.status = bad; summary.version = 1U; summary.logical_rows = s.active; summary.assignments = s.active * s.top_k;
    const auto cap = s.summary_rows < 8U ? s.summary_rows : 8U;
    std::uint32_t touched = 0, maximum = 0, duplicates = 0, batches = 0;
    for (std::uint32_t e = 0; e < s.experts && bad == 0U; ++e) {
        const auto n = offsets[e + 1U] - offsets[e];
        if (!n) continue;
        counts[touched++] = e;
        maximum = std::max(maximum, n);
        std::uint64_t seen_lo = 0, seen_hi = 0;
        for (auto i = offsets[e]; i < offsets[e + 1U]; ++i) {
            const auto row = pairs[i] / s.top_k;
            if (row < 64U) seen_lo |= std::uint64_t{1} << (row % 64U);
            else seen_hi |= std::uint64_t{1} << (row % 64U);
        }
        const auto unique = static_cast<std::uint32_t>(std::popcount(seen_lo) + std::popcount(seen_hi));
        const auto bucket = s.wide && unique > 8U ? 8U : unique;
        ++summary.rows_per_expert_histogram[bucket - 1U];
        duplicates += n - unique;
        batches += n / cap + (n % cap ? 1U : 0U);
        summary.batch_size_histogram[cap - 1U] += n / cap;
        if (n % cap) ++summary.batch_size_histogram[n % cap - 1U];
    }
    summary.touched = touched; summary.maximum_assignments = maximum; summary.duplicate_assignments = duplicates;
    summary.batches = batches;
    put_summary(a, summary);
    return a;
}

// The fused block: LDS counts, the lane-range scan of counts and touched flags, ascending lists, per-expert
// contributions (moe_core::exact_plan_expert, integer sums in any order), the counts region and the zero gap.
Arena fused(const Step& s, bool control = false) {
    auto a = make_arena(s);
    const auto layout = strix::q51_known_rows::exact_union_layout(std::max(s.summary_rows, s.rows), s.experts, s.top_k);
    const auto assignments = s.rows * s.top_k;
    std::vector<std::uint32_t> count(s.experts), first(s.experts), listed(s.experts), route(assignments);
    std::uint32_t bad = 0;
    for (std::uint32_t p = 0; p < assignments; ++p) {
        route[p] = valid(s, p) ? s.route[p] : 0xffffffffU;
        if (valid(s, p)) ++count[s.route[p]];
        else bad |= 1U;
    }
    std::uint32_t lane_sum[32]{}, lane_flags[32]{};
    for (std::uint32_t l = 0; l < 32U; ++l) {
        const auto r = strix::moe_core::exact_grouped_scan_range(s.experts, l);
        for (auto e = r.first; e < r.last; ++e) { lane_sum[l] += count[e]; lane_flags[l] += count[e] != 0U; }
    }
    std::uint32_t total = 0, touched_total = 0;
    for (std::uint32_t l = 0; l < 32U; ++l) {
        const auto r = strix::moe_core::exact_grouped_scan_range(s.experts, l);
        auto sum = total, touched = touched_total;
        for (auto e = r.first; e < r.last; ++e) { first[e] = sum; sum += count[e]; if (count[e]) listed[touched++] = e; }
        total += lane_sum[l]; touched_total += lane_flags[l];
    }
    const bool ok = bad == 0U;
    auto* offsets = a.words.data() + a.offsets;
    auto* pairs = a.words.data() + a.pairs;
    for (std::uint32_t e = 0; e <= s.experts; ++e) offsets[e] = e < s.experts ? first[e] : total;
    strix::q51_known_rows::Summary summary{};
    const auto cap = strix::moe_core::exact_plan_batch_cap(s.summary_rows);
    // Experts in a shuffled order: the block's threads add their contributions in any order.
    std::vector<std::uint32_t> experts(s.experts);
    for (std::uint32_t e = 0; e < s.experts; ++e) experts[e] = e;
    for (std::uint32_t i = s.experts; i > 1U; --i) std::swap(experts[i - 1U], experts[next() % i]);
    for (const auto e : experts) {
        if (!ok || count[e] == 0U) continue;
        auto k = first[e];
        const auto end = k + count[e];
        std::uint32_t unique = 0, last = 0xffffffffU;
        for (std::uint32_t p = 0; p < assignments && k < end; ++p) {
            if (route[p] != e) continue;
            pairs[k++] = p;
            if (p / s.top_k != last) { ++unique; last = p / s.top_k; }
        }
        const auto c = strix::moe_core::exact_plan_expert(count[e], control ? unique + 1U : unique, cap, s.wide);
        summary.maximum_assignments = std::max(summary.maximum_assignments, count[e]);
        summary.duplicate_assignments += c.duplicates;
        summary.batches += c.batches;
        ++summary.rows_per_expert_histogram[c.row_bucket];
        if (c.full_batches) summary.batch_size_histogram[cap - 1U] += c.full_batches;
        if (c.tail) ++summary.batch_size_histogram[c.tail - 1U];
    }
    const auto touched = ok ? touched_total : 0U;
    auto* counts = a.words.data() + layout.counts / 4U;
    for (std::uint32_t e = 0; e < s.experts; ++e) counts[e] = e < touched ? listed[e] : first[e] + (ok ? count[e] : 0U);
    for (auto w = layout.status / 4U + 1U; w < layout.counts / 4U; ++w) a.words[w] = 0U;
    a.words[layout.status / 4U] = bad;
    summary.status = bad; summary.touched = touched; summary.assignments = s.active * s.top_k;
    summary.logical_rows = s.active; summary.version = 1U;
    put_summary(a, summary);
    return a;
}

bool same_plan(const Step& s, const Arena& x, const Arena& y) {
    if (!std::equal(x.words.begin(), x.words.begin() + static_cast<std::ptrdiff_t>(x.offsets + s.experts + 1U), y.words.begin()))
        return false;
    if (x.words[strix::q51_known_rows::exact_union_layout(std::max(s.summary_rows, s.rows), s.experts, s.top_k).status / 4U])
        return std::equal(x.words.begin() + static_cast<std::ptrdiff_t>(x.pairs), x.words.end(),
            y.words.begin() + static_cast<std::ptrdiff_t>(y.pairs));   // no list written: both keep the poison
    const auto* offsets = x.words.data() + x.offsets;
    for (std::uint32_t e = 0; e < s.experts; ++e) {
        std::vector<std::uint32_t> a(x.words.begin() + static_cast<std::ptrdiff_t>(x.pairs + offsets[e]),
            x.words.begin() + static_cast<std::ptrdiff_t>(x.pairs + offsets[e + 1U]));
        std::vector<std::uint32_t> b(y.words.begin() + static_cast<std::ptrdiff_t>(y.pairs + offsets[e]),
            y.words.begin() + static_cast<std::ptrdiff_t>(y.pairs + offsets[e + 1U]));
        if (!std::is_sorted(b.begin(), b.end())) return false;
        std::sort(a.begin(), a.end());
        if (a != b) return false;
    }
    return true;
}

Step make_step(std::uint32_t rows, std::uint32_t active, std::uint32_t top_k, std::uint32_t experts, bool wide, int fault,
    bool duplicates) {
    Step s;
    s.rows = active; s.top_k = top_k; s.experts = experts; s.summary_rows = rows; s.active = active; s.wide = wide;
    s.route.resize(static_cast<std::size_t>(active) * top_k);
    s.weight.resize(s.route.size());
    // A few hot experts so that cohort unions have experts with many rows (the wide bucket and long lists).
    const auto hot = std::max<std::uint32_t>(1U, experts / 16U);
    for (std::uint32_t r = 0; r < active; ++r) {
        std::vector<std::uint32_t> pool(experts);
        for (std::uint32_t e = 0; e < experts; ++e) pool[e] = e;
        for (std::uint32_t k = 0; k < top_k; ++k) {
            std::uint32_t e;
            if (duplicates && k && next() % 4U == 0U) e = s.route[r * top_k + k - 1U];
            else if (next() % 2U == 0U) e = static_cast<std::uint32_t>(next() % hot);
            else { const auto pick = k + static_cast<std::uint32_t>(next() % (experts - k)); std::swap(pool[k], pool[pick]); e = pool[k]; }
            s.route[r * top_k + k] = e;
            s.weight[r * top_k + k] = static_cast<float>(next() % 1000U) / 1000.0F;
        }
    }
    if (fault != 0 && !s.route.empty()) {
        const auto p = static_cast<std::size_t>(next() % s.route.size());
        if (fault == 1) s.route[p] = experts + static_cast<std::uint32_t>(next() % 7U);
        else s.weight[p] = fault == 2 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    }
    return s;
}
void check(const Step& s) {
    require(strix::moe_core::exact_plan_admitted(s.rows, s.top_k, s.experts), "fixture step is in the fused budget");
    const auto x = sequence(s), y = fused(s);
    require(same_plan(s, x, y), "fused plan words differ from the dispatch sequence");
    if (s.rows * s.top_k >= 4U && x.words[strix::q51_known_rows::exact_union_layout(std::max(s.summary_rows, s.rows),
            s.experts, s.top_k).status / 4U] == 0U)
        require(!same_plan(s, x, fused(s, true)), "control: a wrong unique-row count must change the plan");
    ++cases;
}
}  // namespace

int main() {
    // Admission: the decode budget, not prompt steps.
    require(strix::moe_core::exact_plan_admitted(128U, 10U, 512U), "128-row top-10 cohort union is admitted");
    require(!strix::moe_core::exact_plan_admitted(129U, 10U, 512U) && !strix::moe_core::exact_plan_admitted(16U, 8U, 513U) &&
        !strix::moe_core::exact_plan_admitted(0U, 8U, 256U), "steps past the block budget keep the dispatch sequence");
    check(make_step(80U, 80U, 16U, 256U, true, 0, false));
    check(make_step(8U, 8U, 12U, 256U, false, 0, false));
    require(!strix::moe_core::exact_plan_admitted(81U, 16U, 256U) &&
            !strix::moe_core::exact_plan_admitted(1U, 17U, 256U), "expanded plans keep both pair and slot bounds");
    // Launch admission: narrow windows by default; wide cohort unions only with the explicit wide switch.
    using strix::moe_core::exact_plan_fused_admitted;
    require(exact_plan_fused_admitted(8U, 8U, 256U, 8U, false, true, false), "narrow 8-row window is fused by default");
    require(!exact_plan_fused_admitted(16U, 8U, 256U, 16U, true, true, false) &&
        !exact_plan_fused_admitted(8U, 8U, 256U, 8U, true, true, false), "wide cohort unions keep the sequence by default");
    require(exact_plan_fused_admitted(16U, 8U, 256U, 16U, true, true, true), "the wide switch admits a 16-row cohort union");
    require(!exact_plan_fused_admitted(16U, 8U, 256U, 16U, true, false, true) &&
        !exact_plan_fused_admitted(8U, 8U, 256U, 8U, false, false, true), "STRIX_MOE_EXACT_PLAN_FUSED=0 restores every route");
    require(!exact_plan_fused_admitted(9U, 8U, 256U, 9U, false, true, true) &&
        !exact_plan_fused_admitted(4U, 8U, 256U, 9U, false, true, true), "narrow steps over 8 rows keep the sequence");
    require(!exact_plan_fused_admitted(129U, 10U, 512U, 129U, true, true, true), "the wide switch keeps the block budget");
    for (const auto experts : {96U, 256U, 512U})
        for (const auto top_k : {1U, 8U, 10U})
            for (const int fault : {0, 1, 2, 3})
                for (const bool duplicates : {false, true}) {
                    for (const auto rows : {2U, 4U, 8U}) {               // narrow windows (and their active rows)
                        check(make_step(rows, rows, top_k, experts, false, fault, duplicates));
                        if (rows > 2U) check(make_step(rows, rows - 1U, top_k, experts, false, fault, duplicates));
                    }
                    for (const auto rows : {9U, 16U, 24U, 32U, 40U, 64U, 128U}) {   // wide cohort unions
                        check(make_step(rows, rows, top_k, experts, true, fault, duplicates));
                        check(make_step(rows, rows - 3U, top_k, experts, true, fault, duplicates));
                    }
                }
    std::printf("exact plan: %d cases, fused block words equal the clear + count + scan + fill + summary sequence; %d failures\n",
        cases, failures);
    return failures == 0 ? 0 : 1;
}
