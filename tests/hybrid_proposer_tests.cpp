#include "strix/spec/hybrid_proposer.hpp"
#include "strix/spec/marginal_miss_cutter.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
#include <vector>

using Arbiter = strix::spec::HybridArbiter;
using Ids = std::initializer_list<unsigned>;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("hybrid proposer invariant");
}

static void expect(Arbiter::Tokens tokens, Ids expected) {
    check(std::equal(tokens.begin(), tokens.end(), expected.begin(), expected.end()));
}

int main() {
    {
        using Cut = strix::spec::MarginalMissCutter;
        Cut::Shadow s{};
        s.rows = 4;
        s.cold[0] = 100;
        s.cold[1] = 2;
        s.cold[2] = 3;
        check(Cut::width(s) == 4);
        Cut learner;
        learner.observe(4, 1, 12, 2, 2);
        s.prices = learner.prices();
        check(Cut::width(s) == 2);
        s.prices.slack[2] = 3;
        check(Cut::width(s) == 4);
        s.cold[1] = 20;
        check(Cut::width(s) == 1);
    }
    {
        Arbiter h;
        h.commit(Ids{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4});
        check(!h.begin(7));
        expect(h.finish({}), {5,6,7,8,9});
        h.observe(4);
        h.commit(Ids{5,6,7,8});
        check(!h.begin(7));
        expect(h.finish({}), {9,10,11,12,13,14,15});
        check(!h.begin(2));
        expect(h.finish({}), {9,10});
        check(!h.begin(0));
        expect(h.finish({}), {});
    }
    {
        Arbiter h;
        h.commit(Ids{1,2,3,4,5,6,7,0,1,2});
        check(h.begin(7));
        expect(h.finish(Ids{3,4}), {3,4,5,6});
        check(h.neural_count() == 2);
        h.observe(0);
        h.commit(Ids{40});
        check(h.begin(7));
        expect(h.finish(Ids{41}), {41});
        h.observe(0);
        for (unsigned j = 0; j < 2; ++j) {
            h.commit(Ids{50+j});
            check(!h.begin(7));
            expect(h.finish({}), {});
        }
        check(h.begin(7));
    }
    {
        Arbiter h;
        h.commit(Ids{1,2,3,4,5,9,1,2,3});
        check(h.begin(7));
        expect(h.finish({}), {4,5});
        h.commit(Ids{10,1,2,3,11,1,2,8,12,1,2});
        check(!h.begin(7));
        expect(h.finish({}), {3});
    }
    {
        Arbiter h;
        h.commit(Ids{1,2,3,4,99});
        h.commit(std::vector<unsigned>(Arbiter::capacity - 7, 42));
        h.commit(Ids{10,11,12,13,14,15,10,11,12,13});
        check(!h.begin(7));
        expect(h.finish({}), {14,15,10,11,12});
        h.commit(Ids{1,2,3,4});
        check(h.begin(7));
    }
    {
        Arbiter h;
        // A four-token occurrence ending right before the current anchor is
        // still valid. Repeated blocks must never read beyond committed data.
        h.commit(Ids{9,9,9,9,9});
        check(!h.begin(7));
        expect(h.finish({}), {9});
        h.commit(std::vector<unsigned>(2 * Arbiter::capacity, 8));
        h.commit(Ids{9,9,9,9});
        check(h.begin(7));
        expect(h.finish(Ids{1,2,3,4,5,6,7,8}), {1,2,3,4,5,6,7});
    }
    {
        // Independent simultaneous HTTP lanes, including a target-only step.
        Arbiter copy, model;
        copy.commit(Ids{1,2,3,4,5,6,7,8,9,10,1,2,3,4});
        model.commit(Ids{1,2,3,4});
        check(!copy.begin(5) && model.begin(2));
        expect(copy.finish({}), {5,6,7,8,9});
        expect(model.finish(Ids{42,43}), {42,43});
        check(copy.neural_count() == 0 && model.neural_count() == 2);
        check(!copy.begin(0) && copy.finish({}).empty());
    }
    // A diverging copy must publish only the verified prefix and correction.
    Arbiter h;
    h.commit(Ids{1,2,3,4,5,6,7,8,1,2,3,4});
    const std::array<unsigned, 12> greedy{5,6,99,1,2,3,4,5,6,7,8,9};
    std::vector<unsigned> out;
    while (out.size() < greedy.size()) {
        auto target = std::span(greedy).subspan(out.size());
        const bool launch = h.begin(static_cast<unsigned>(target.size()-1));
        const auto copy = h.finish(launch ? Arbiter::Tokens(target.first(1)) : Arbiter::Tokens{});
        const auto accepted = strix::spec::greedy_matching_prefix(copy, target);
        out.insert(out.end(), copy.begin(), copy.begin() + static_cast<std::ptrdiff_t>(accepted));
        out.push_back(target[accepted]);
        h.observe(static_cast<unsigned>(accepted));
        h.commit(target.first(accepted+1));
    }
    check(std::equal(out.begin(), out.end(), greedy.begin(), greedy.end()));
}
