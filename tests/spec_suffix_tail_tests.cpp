#include "strix/spec/lookup/suffix_tail.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace strix;
using namespace strix::spec;
using Ids = std::vector<std::uint32_t>;

void check(bool ok) {
    if (!ok) throw std::runtime_error("suffix tail invariant failed");
}

void hybrid() {
    const Ids prompt{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17};
    DualSam sam(prompt);
    sam.commit(std::span(prompt).first(12));
    const std::array costs{0.,1.4,2.4,3.4,1.4,5.};
    SuffixTailPolicy policy{costs,1.,1.,1.,5};
    Ids chain;
    check(greedy_suffix_window(sam,chain,policy)==3 && chain==Ids{13,14,15});
    chain={99,98,97};
    policy.expected=1.2;
    policy.survival=.01;
    check(greedy_suffix_window(sam,chain,policy)==3 && chain==Ids{13,14,15});
    policy.expected=4.;
    check(greedy_suffix_window(sam,chain,policy)==0 && chain==Ids{13,14,15});
    chain={13};
    policy.expected=2.;
    policy.survival=1.;
    check(greedy_suffix_window(sam,chain,policy)==2 && chain==Ids{13,14,15});
    DepthSurvival depth;
    depth.observe(15,8);
    depth.observe(4,3);
    check(depth.proposed[0]==2 && depth.survived[0]==1 && depth.survived[1]==1 &&
          depth.survived[2]==0 && depth.proposed[3]==1 && depth.survived[3]==0);
    check(accepted_suffix_rows(1,2,0)==0 && accepted_suffix_rows(1,2,1)==0 &&
          accepted_suffix_rows(1,2,2)==1 && accepted_suffix_rows(1,2,4)==2 &&
          accepted_suffix_rows(0,3,3)==3);
}

void gates() {
    const Ids anchor{1,2,3,4,5,6,7,8};
    auto run = [&](Ids history, SuffixTailPolicy policy) {
        DualSam sam(history);
        Ids chain = anchor;
        const auto n = append_suffix_tail(sam, chain, policy);
        check(chain.size() == anchor.size() + n && std::ranges::equal(anchor, std::span(chain).first(8)));
        for (unsigned i = 0; i < n; ++i) check(chain[8+i] == 9+i);
        return n;
    };
    Ids repeated{1,2,3,4,5,6,7,8,9,10,11,12,40,1,2,3,4,5,6,7,8,9,10,11,12,41};
    std::array<double, 18> costs;
    costs.fill(8.);
    SuffixTailPolicy p{costs, .5, 2., .5, 17};
    costs[10] = 9.;
    check(run(repeated,p) == 0);
    costs[10] = std::nextafter(9., 10.);
    check(run(repeated,p) == 0);
    costs[10] = std::nextafter(9., 8.);
    costs[11] = 9.5; // updated gain .125, expected 2.25
    check(run(repeated,p) == 1);
    costs.fill(8.);
    check(run(repeated,p) == 4);
    // Leave a successor so the last copied token still has an indexed vote.
    const Ids unique{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17};
    DualSam single(unique);
    Ids prefix(unique.begin(), unique.begin() + 11);
    check(append_suffix_tail(single, prefix, p) == 1);
    check(append_suffix_tail(single, prefix, p) == 4 && std::ranges::equal(prefix, std::span(unique).first(16)));
    p.route_budget = 64;
    p.top_k = 6;
    check(run(repeated,p) == 1);
    p.top_k = 8;
    check(run(repeated,p) == 0);
    p.top_k = 1;
    p.max_total_rows = 11;
    check(run(repeated,p) == 2);
    p.max_total_rows = 17;
    Ids short_match{5,6,7,8,9,10,11,12,40,5,6,7,8,9,10,11,12,41};
    check(run(short_match,p) == 1);
    DualSam generated(Ids{42});
    generated.commit(repeated);
    Ids draft = anchor;
    check(append_suffix_tail(generated,draft,p) == 4);
    check(generated.generated() == repeated.size());
    p.wide_match = 9;
    check(run(repeated,p) == 1);
    p.wide_match = 8;
    repeated[9] = 33;
    check(run(repeated,p) == 1);
    repeated[8] = 32;
    costs[10] = 8.5; // one of two votes halves the first gain
    check(run(repeated,p) == 0);
    costs[10] = 8.49;
    check(run(repeated,p) == 1);
}

TokenDistribution binary(double a) {
    return make_token_distribution_from_probabilities(std::array{0U,1U}, std::array{a,1.-a});
}

void exactness() {
    DualSam sam(Ids{8,9,10,0,1,7,8,9,10});
    const std::array costs{0.,1.,1.,1.};
    const SuffixTailPolicy policy{costs,1.,1.,1.,3};
    // All decision boundaries lie on quarter intervals. Integrate the
    // complete two-token law, including a fresh draw after correction.
    constexpr std::array grid{.125,.375,.625,.875};
    for (double a : {.25,.5,.75}) {
        const auto p = binary(a);
        double mass[2][2]{};
        for (unsigned y : {0U,1U}) {
            std::vector<TokenDraft> chain{{9,y,binary(.5),{}}};
            check(append_suffix_tail(sam,chain,policy) == 1-y);
            check(chain.size() == 2-y && chain.front().token == y && chain.front().position == 9 &&
                  chain.front().distribution.probability(y) == .5);
            if (!y) check(chain.back().position == 10 && chain.back().token == 1 &&
                          chain.back().distribution.tokens().size() == 1 &&
                          chain.back().distribution.probability(1) == 1.);
            for (double u : grid) for (double v : grid) {
                const auto first = decide_token(p,&chain.front(),0.,u,v);
                const auto conditional = binary(first.token ? .75 : .25);
                const auto* tail = first.accepted && chain.size() == 2 ? &chain.back() : nullptr;
                for (double r : grid) for (double s : grid) {
                    const auto second = decide_token(conditional,tail,r,r,s);
                    mass[first.token][second.token] += .5 / 256.;
                }
            }
        }
        for (unsigned x : {0U,1U}) for (unsigned z : {0U,1U})
            check(std::abs(mass[x][z] - p.probability(x)*binary(x ? .75 : .25).probability(z)) <= 1e-12);
    }
}

void replay(std::string_view name, std::string_view before, std::string_view after) {
    DualSam sam(Ids(before.begin(), before.end()));
    const Ids truth(after.begin(), after.end());
    std::array<double,9> costs{};
    for (unsigned i=1; i<=8; ++i) costs[i] = 1. + .03*i;
    unsigned proposed = 0, hits = 0;
    for (std::size_t i=0; i+2<truth.size();) {
        Ids chain{truth[i], truth[i+1]};
        SuffixTailPolicy policy{costs,.8,2.7,.9,8};
        policy.max_tail = static_cast<unsigned>(truth.size()-i-2);
        proposed += append_suffix_tail(sam,chain,policy);
        std::size_t n = 2;
        while (n < chain.size() && chain[n] == truth[i+n]) ++n;
        hits += static_cast<unsigned>(n-2);
        if (i+n < truth.size()) ++n;
        sam.commit(std::span(truth).subspan(i,n));
        i += n;
    }
    std::cout << name << " " << hits << "/" << proposed << '\n';
    check(name == "novel" ? proposed == 0 : hits > 0);
}
}

int main() {
    hybrid();
    gates();
    exactness();
    replay("edit","The cache holds 32 entries. Expire stale records after ten minutes.",
                  "The cache holds 64 entries. Expire stale records after five minutes.");
    replay("refactor","auto id = read(user.name); return lookup(id, user.region);",
                      "auto key = read(user.name); return lookup(key, user.region);");
    replay("json",R"([{"id":12,"state":"ready"},{"id":13,"state":"ready"}])",
                  R"([{"id":14,"state":"ready"},{"id":15,"state":"busy"}])");
    replay("tool",R"({"name":"find","arguments":{"path":"src/main.cpp","limit":20}})",
                  R"({"name":"find","arguments":{"path":"src/test.cpp","limit":10}})");
    replay("novel","A clock ticked beside a copper kettle.",
                   "Beyond misty hills, sparrows circled above freshly ploughed fields.");
}
