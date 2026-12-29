#include "strix/spec/lookup/uncoupled_copy.hpp"

#include <numeric>

namespace {
using namespace strix::lookup;

void check(bool ok) {
    if (!ok) throw std::runtime_error("uncoupled copy check failed");
}

void seed(UncoupledCopy& copy, unsigned length, unsigned gap = 0, unsigned prefix = 0) {
    std::vector<unsigned> input(prefix, 999);
    std::vector<unsigned> source(length + 15);
    std::iota(source.begin(), source.end(), 1U);
    input.insert(input.end(), source.begin(), source.end());
    input.insert(input.end(), gap, 999);
    input.insert(input.end(), source.begin(), source.begin() + length - 1);
    copy.append(input);
}

void tier(unsigned length, unsigned expected, unsigned gap = 0, unsigned prefix = 0,
          UncoupledCopyConfig config = {4, 15, 2048}) {
    UncoupledCopy copy(config);
    seed(copy, length, gap, prefix);
    const auto hit = copy.propose(length, 32);
    check(hit.count == expected && hit.skip_drafter == (expected != 0));
    for (unsigned i = 0; i < hit.count; ++i) check(hit.tokens[i] == length + 1 + i);
}
} // namespace

int main() {
    tier(3, 0);
    tier(4, 7);
    tier(15, 7);
    tier(16, 15);
    tier(20, 15, 0, 2040);
    tier(16, 0, 17000);
    tier(16, 15, 17000, 0, {});
    tier(3, 5, 17000, 0, {3, 5});
    tier(4, 0, 0, 0, {5, 7});

    UncoupledCopy bounded;
    bounded.append(std::array{1U, 2U, 3U, 4U, 8U, 1U, 2U, 3U});
    const auto one = bounded.propose(4, 15);
    check(one.count == 1 && one.tokens[0] == 8);
    check(bounded.commit(1, 99) == 99);
    check(bounded.history().tokens() == 10 && bounded.history().at(9) == 8);

    UncoupledCopy copy;
    seed(copy, 16);
    const auto n = copy.history().tokens();
    check(!copy.propose(16, 0).skip_drafter);
    check(copy.propose(16, 2).count == 2);
    copy.rollback();
    copy.rollback();
    check(copy.stats().cancelled == 1 && copy.history().tokens() == n);
    check(copy.propose(16, 15, std::array{19U}).count == 3);
    check(copy.commit(2, 19) == 19);
    check(copy.history().tokens() == n + 3 && copy.history().at(n + 2) == 18);
    try {
        (void)copy.commit(2, 19);
        check(false);
    } catch (const std::logic_error&) {}
    check(copy.propose(19, 15).tokens[0] == 20);
    check(copy.commit(0, 777) == 777);
    check(copy.history().tokens() == n + 4 && copy.history().at(n + 3) == 19);
    check(copy.stats().accepted == 2 && copy.stats().verified == 4);
    check(!copy.propose(777, 15).skip_drafter);
}
