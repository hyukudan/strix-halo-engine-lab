#include "strix/serve/multislot_ngram_spec.hpp"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using Spec = strix::serve::MultislotNgramSpec;

void check(bool ok) {
    if (!ok) throw std::runtime_error("multislot copy-ngram check failed");
}

template<class Error, class F>
void rejects(F f) {
    try { f(); }
    catch (const Error&) { return; }
    throw std::runtime_error("expected exception");
}

void isolation(std::size_t count) {
    Spec spec(count, 7);
    std::vector<std::size_t> active;
    for (std::size_t i = 0; i < count; ++i) {
        active.push_back(count - i - 1);
        for (unsigned j = 0; j < 19; ++j) spec.append(i, j + 100);
        for (auto t : {41U, 42U, 43U, static_cast<Spec::Token>(i), 41U, 42U, 43U})
            spec.append(i, t);
    }
    const auto batch = spec.plan(active);
    check(batch.count == count && batch.verify_rows == 2 * count && batch.max_width() == 2);
    for (std::size_t j = 0; j < count; ++j) {
        const auto& lane = batch.lanes[j];
        check(lane.slot == active[j] && lane.row == 2 * j && lane.draft == active[j]);
        check(spec.propose(lane.slot) == lane.draft);
        spec.reset(lane.slot);
        for (auto t : {41U, 42U, 43U}) spec.append(lane.slot, t);
        check(!spec.propose(lane.slot));
    }
    const auto cold = spec.plan(active);
    check(cold.verify_rows == count && cold.max_width() == 1);
}

void mixed() {
    Spec spec(8, 16);
    check(spec.plan({}).max_width() == 0);
    for (auto t : {1U, 2U, 3U, 9U, 1U, 2U, 3U}) spec.append(7, t);
    const auto batch = spec.plan(std::array<std::size_t, 3>{2, 7, 0});
    check(batch.count == 3 && batch.verify_rows == 4 && batch.max_width() == 2);
    check(!batch.lanes[0].draft && batch.lanes[1].row == 1 && batch.lanes[1].draft == 9U);
    check(batch.lanes[2].row == 3 && !batch.lanes[2].draft);
    spec.append(7, 5);  // target rejected 9
    for (auto t : {1U, 2U, 3U}) spec.append(7, t);
    check(spec.propose(7) == 5U);  // nearest equal match
    spec.append(7, 5);
    check(spec.propose(7) == 1U);

    Spec small(1, 8, 4);
    for (auto t : {1U, 2U, 3U, 8U, 1U, 2U, 3U}) small.append(0, t);
    check(!small.propose(0));
    small.append(0, 8);
    check(small.propose(0) == 1U);
    for (unsigned i = 10; i < 18; ++i) small.append(0, i);
    for (auto t : {1U, 2U, 3U, 8U}) small.append(0, t);
    check(!small.propose(0));
}
} // namespace

int main() {
    for (std::size_t n = 1; n <= 32; ++n) isolation(n);
    mixed();
    rejects<std::invalid_argument>([] { Spec(0, 8); });
    rejects<std::invalid_argument>([] { Spec(33, 8); });
    rejects<std::invalid_argument>([] { Spec(1, 4, 4); });
    Spec spec(2, 8);
    rejects<std::out_of_range>([&] { spec.append(2, 7); });
    rejects<std::out_of_range>([&] { (void)spec.propose(2); });
    rejects<std::invalid_argument>([&] { (void)spec.plan(std::array<std::size_t, 2>{1, 1}); });
    std::puts("multislot_ngram_spec_tests passed");
}
