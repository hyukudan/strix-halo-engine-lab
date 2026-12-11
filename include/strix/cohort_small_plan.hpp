#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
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
