#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace strix {
inline bool cohort_default_small_group(std::uint32_t rows, bool enabled) { return enabled && rows <= 8U; }
// A plain lane (its pending row only, no drafts) of a verify round: true = it rides a padded R2 prefix owner (serial
// equivalent, HipMtpWindowVerifier::cohort_prefix_fits) inside the round's shared verify pass; false = the serial
// verifier, one more target forward for that lane alone. A lone lane keeps its own step; `excluded` carries the
// route's own lane exclusions (image boundary, request sampler, constrained selection). Every regime uses this one
// rule: budget-tail rounds (every lane one row) were one forward per lane (served Qwen4 TURBO: C4 4 x 25 ms, C8
// 8 x 25 ms) while the same padded shape in one shared pass is one R8 / R16 verify.
[[nodiscard]] constexpr bool cohort_plain_lane_shares_pass(std::size_t lanes, bool prefix_owner_fits, bool excluded) noexcept {
    return lanes >= 2U && prefix_owner_fits && !excluded;
}
// Draft rows of one MTP verify window on an owner of `owner_rows` rows (HipMtpWindowVerifier::Impl::fits): a prefix
// window under a minimum draft probability pads its inputs, so any non-empty draft fits; otherwise the drafts fill
// the owner. A cohort window (fits_cohort, cohort_fits) is a prefix window whatever min_probability is: the cohort
// pass pads its inputs past the candidates and the prefix commit rewinds every unkept row, so the max_window probe
// (owner - 1 candidates) and the round's own candidates agree under --mtp-spec-min-p 0 too.
[[nodiscard]] constexpr bool mtp_window_candidates_fit(bool prefix, float min_probability, std::size_t candidates,
                                                       std::uint32_t owner_rows) noexcept {
    return prefix && min_probability > 0.0F ? candidates != 0U : candidates + 1U >= owner_rows;
}
[[nodiscard]] constexpr bool mtp_cohort_candidates_fit(bool prefix, std::size_t candidates) noexcept {
    return prefix && candidates != 0U;
}
// The active-row prefix of one cohort request (HipMtpWindowVerifier::forward_cohort): rows past it are padding outside
// the expert union. `policy` = a sampled or policy-selected lane: those trim only to two or more rows of a serial-
// equivalent owner (cohort_prefix_fits), whose active rows keep their serial logits; a plain greedy row may keep one.
[[nodiscard]] constexpr bool mtp_cohort_active_rows_admitted(std::uint32_t active, std::uint32_t rows, bool policy,
                                                             bool serial_equivalent) noexcept {
    return active <= rows && (active == 0U || !policy || (active >= 2U && serial_equivalent));
}
// One lane of a decode round against a speculative / batched / wide regime candidate (HipMtpCohortBackend::
// select_regime): true = the round stays incumbent. A sampled lane, an image lane below its boundary or a lane whose
// pending row fits no serial-equivalent prefix owner declines every regime; a constrained (policy-selected) lane
// joins the speculative and batched regimes, whose windows keep only the decoder's rows, but not the wide one.
[[nodiscard]] constexpr bool cohort_regime_lane_declines(bool sampler, bool selection, bool image_bound,
                                                         bool pending_fits, bool wide_candidate) noexcept {
    return sampler || image_bound || !pending_fits || (selection && wide_candidate);
}
// One lane of a budget-tail round (HipMtpCohortBackend::forward_round, serve::cohort_budget_tail_fits): a plain lane
// of any width, or a sampled / constrained window of two or more rows, on a prefix owner that fits (serial equivalent,
// cohort_prefix_fits). A sampled or constrained lone pending row verifies alone (cohort_policy_row_verifies_alone).
template<class PrefixFits>
[[nodiscard]] constexpr bool cohort_budget_tail_lane_admitted(std::uint32_t rows, bool policy, bool image_bound,
                                                              PrefixFits prefix_fits) {
    return !image_bound && (rows >= 2U || !policy) && prefix_fits();
}
[[nodiscard]] constexpr bool cohort_policy_row_verifies_alone(std::uint32_t rows, bool policy) noexcept {
    return rows == 1U && policy;
}
// The active rows a wide pass gives one lane's request (HipMtpCohortBackend::plan_pass): the decoder's rows, for a
// sampled or constrained window only when they are two or more on a serial-equivalent owner; 0 = every owner row.
template<class PrefixFits>
[[nodiscard]] constexpr std::uint32_t cohort_request_active_rows(bool wide, std::uint32_t rows, bool policy,
                                                                 PrefixFits prefix_fits) {
    return wide && (!policy || (rows >= 2U && prefix_fits())) ? rows : 0U;
}
// A backend that decides a sampled lane's rows inside its own verify window (positional sampling over the window's
// logits) and serves no final scores: the lane's group enters the budget tail as a greedy row reader.
template<class Group, class InWindow>
void cohort_window_sampled_as_greedy(std::span<Group> groups, InWindow in_window) {
    for (auto& g : groups)
        if (g.output == decltype(g.output)::sampled && in_window(g.lane)) {
            g.output = decltype(g.output)::greedy;
            g.reads_scores = false;
        }
}
// Shared by the default route and every budget group of at most eight rows.
// Fits preserves the live verifier admission check, including padding repair.
template<class Item, class Decline, class Fits, class Execute>
void cohort_default_small_plan(std::vector<Item> items, std::size_t member_count,
    Fits fits, Execute execute) {
        std::vector<Item> solo;
        std::vector<Decline> why(member_count,Decline::none); // a solo session's reason
        std::vector<std::vector<Item>> groups;
        std::stable_sort(items.begin(),items.end(),[](const Item& a,const Item& b){return a.rows>b.rows;});
        for(const auto& item:items) {
            if(!item.rows || item.rows>=8U){
                solo.push_back(item);why[item.member]=item.rows?Decline::wide:Decline::no_rows;continue;
            }
            bool placed=false;
            for(auto& g:groups) {
                std::uint32_t sum=0;for(const auto& x:g)sum+=x.rows;
                if(sum+item.rows<=8U){g.push_back(item);placed=true;break;}
            }
            if(!placed)groups.push_back({item});
        }
        for(auto& g:groups) {
            for(;;) {
                if(g.size()<2U) break;
                std::uint32_t sum=0;for(const auto& x:g)sum+=x.rows;
                if(sum==4U || sum==8U) break;
                // Round up to the next cohort size with the padding rows of a smaller window.
                const auto target=sum<4U?4U:8U;
                bool grown=false;
                for(auto x=g.rbegin();x!=g.rend() && !grown;++x)
                    for(const auto rows:{x->rows*2U,x->rows*4U})
                        if(rows<=8U && sum-x->rows+rows==target && fits(*x,rows)){x->rows=rows;grown=true;break;}
                if(!grown){why[g.back().member]=Decline::padding;solo.push_back(g.back());g.pop_back();}
            }
            if(g.size()==1U){why[g.front().member]=Decline::alone;solo.push_back(g.front());g.clear();}
        }
    execute(groups, solo, why);
}
// The padding repair of the default small plan above for a budget-tail group (HipMtpCohortBackend::plan_pass):
// owner rows (2, 4 or 8 each) of two or more lanes that sum to neither 4 nor 8 would bin into lone chunks
// (cohort_step_plan), every lane then launching each dense family for itself. One lane's owner, from the last
// (smallest) one, grows x2 or x4 when that makes the sum 4 or 8 and fits(k, grown) admits it, so the group shares one
// primary; the added rows are padding outside the lane's active prefix. Returns the group's rows after the repair
// (unchanged when no growth fits or none is needed).
template<class Fits>
[[nodiscard]] std::uint32_t cohort_tail_repair(std::span<std::uint32_t> rows, Fits fits) {
    std::uint32_t sum = 0;
    for (const auto r : rows) sum += r;
    if (rows.size() < 2U || sum >= 8U || sum == 4U) return sum;
    const auto target = sum < 4U ? 4U : 8U;
    for (std::size_t k = rows.size(); k-- != 0U;)
        for (const auto grown : {rows[k] * 2U, rows[k] * 4U})
            if (rows[k] != 0U && (grown == 4U || grown == 8U) && sum - rows[k] + grown == target && fits(k, grown)) {
                rows[k] = grown;
                return target;
            }
    return sum;
}
// The prefix owner of one lane's verify window: the smallest owner (2, 4 or 8 rows) that holds its `rows` real rows
// (the pending row plus its drafts) and that fits(owner) admits; 0 when none does. Rows past the real ones are padding.
template<class Fits>
std::uint32_t cohort_owner_rows(std::uint32_t rows, Fits fits) {
    for (const std::uint32_t owner : {2U, 4U, 8U})
        if (owner >= rows && fits(owner)) return owner;
    return 0U;
}
// The widest verify window, at most `rows`, that every narrower multi-row window can also verify: each r in [2, w]
// has a cohort_owner_rows owner. An owner of o rows holds every window of 2..o rows, so this is min(rows, widest
// owner fits admits) -- non-monotonic admission (e.g. 2 and 8 fit, 4 does not) still gives the 3-row window owner 8.
// 1 = no multi-row owner fits: the lane verifies its pending row alone.
template<class Fits>
std::uint32_t cohort_max_window(std::uint32_t rows, Fits fits) {
    if (rows < 2U) return rows;
    for (const std::uint32_t owner : {8U, 4U, 2U})
        if (fits(owner)) return std::min(rows, owner);
    return 1U;
}
// One multi-request verify pass planned by the default small rule above: lane i verifies with owner_rows[i] rows
// (cohort_owner_rows). requests: the lanes in chunk order, each with the owner rows it runs (the padding repair may
// raise them); chunks[c]: the consecutive requests of chunk c. A chunk of two or more shares one window of 4 or 8 rows,
// a chunk of one runs the lane's own window. fits(lane, rows): the lane's owner of `rows` fits.
struct CohortChunkPlan {
    struct Request {
        std::size_t lane = 0;
        std::uint32_t rows = 0;
    };
    std::vector<Request> requests;
    std::vector<std::size_t> chunks;
};
template<class Fits>
CohortChunkPlan cohort_chunk_plan(const std::vector<std::uint32_t>& owner_rows, Fits fits) {
    struct Item {
        std::size_t member;
        std::uint32_t rows;
    };
    enum class Decline { none, wide, no_rows, padding, alone };
    std::vector<Item> items;
    items.reserve(owner_rows.size());
    for (std::size_t i = 0; i < owner_rows.size(); ++i) items.push_back({i, owner_rows[i]});
    CohortChunkPlan plan;
    cohort_default_small_plan<Item, Decline>(
        std::move(items), owner_rows.size(), [&](const Item& x, std::uint32_t rows) { return fits(x.member, rows); },
        [&](const auto& groups, const auto& solo, const auto&) {
            for (const auto& g : groups) {
                if (g.empty()) continue;
                for (const auto& x : g) plan.requests.push_back({x.member, x.rows});
                plan.chunks.push_back(g.size());
            }
            for (const auto& x : solo) {
                plan.requests.push_back({x.member, x.rows});
                plan.chunks.push_back(1U);
            }
        });
    return plan;
}
} // namespace strix
