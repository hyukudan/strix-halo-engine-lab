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
    for (unsigned length = 4; length <= 7; ++length) {
        Arbiter h;
        const std::array<unsigned, 8> block{1,2,3,4,5,6,7,8};
        h.commit(block);
        h.commit(Ids{9,10,11,12,13});
        h.commit(std::span(block).first(length));
        h.prepare(5);
        check(h.skip_neural_draft());
        Arbiter::Prices cold{{26,42,58,74,90,106}, 1., 25.};
        const auto copy = h.select({}, cold);
        check(!copy.empty() && copy.front() == length + 1);
        h.prepare(5);
        cold.seconds.fill(1000.);
        cold.seconds[0] = 1.;
        check(h.select({}, cold).empty());
        cold.prefer_full_copy = true;
        check(h.select({}, cold).size() == 5);
        h.prepare(5);
        cold.prefer_full_copy = false;
        check(h.select({}, cold).empty());
        h.observe(0, Ids{99});
        h.prepare(5);
        if (length < 6) check(!h.skip_neural_draft());
    }
    // Verification times in milliseconds.
    Arbiter::Prices prices{{27.7,39.7,55.7,66.1,78.5,90.7}, 1.668};
    {
        Arbiter h;
        const Ids block{1,2,3,4,5,6,7,8};
        h.commit(block);
        h.commit(block);
        for (unsigned i = 0; i < 12; ++i) {
            h.prepare(5);
            const auto proposal = h.select(Ids{99}, prices);
            check(!h.neural_count() && proposal.size() == 5);
            h.observe(5);
            h.commit(proposal);
            const unsigned bonus = (6 * i + 5) % 8 + 1;
            h.commit({&bonus, 1});
        }
        h.prepare(5);
        check(h.select(Ids{99}, prices).size() == 5);
        h.observe(1); // partial rejection immediately yields to DSpark
        h.prepare(5);
        expect(h.select(Ids{99}, prices), {99});
        check(h.neural_count() == 1);
        h.prepare(2);
        check(h.skip_neural_draft());
        check(h.select({}, prices).size() == 2);
    }
    {
        // A 2328-token synthetic history with repeated punctuation-like
        // four-grams and distinct continuations. Compare every verify charge.
        Arbiter h;
        std::vector<unsigned> prompt;
        for (unsigned i = 0; i < 388; ++i)
            prompt.insert(prompt.end(), {100+i, 500+i, 1, 2, 3, 4});
        h.commit(prompt);
        double baseline = 0, actual = 0;
        for (unsigned i = 0; i < 64; ++i) {
            h.prepare(5);
            const auto proposal = h.select(Ids{900+i}, prices);
            expect(proposal, {900+i});
            check(h.neural_count() == 1);
            baseline += prices.seconds[1];
            actual += prices.seconds[proposal.size()];
            h.observe(1);
            h.commit(Ids{900+i, 1, 2, 3, 4});
        }
        check(actual == baseline);
    }
    {
        Arbiter h;
        h.commit(std::vector<unsigned>(20, 7));
        h.prepare(5);
        auto expensive = prices;
        expensive.seconds.fill(1000.);
        expensive.seconds[0] = 10.;
        expensive.seconds[1] = 15.;
        expect(h.select(Ids{9}, expensive), {7});
        h.prepare(5);
        expensive.neural_tokens = 1.99;
        expect(h.select(Ids{9}, expensive), {9});
    }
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
