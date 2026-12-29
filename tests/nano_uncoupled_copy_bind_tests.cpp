#include "strix/models/nemochonk/nano_uncoupled_copy_bind.hpp"

#include <numeric>
#include <source_location>

namespace {
using strix::nemochonk::nano_uncoupled_copy_round;
using strix::lookup::UncoupledCopy;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("Nano copy test line " + std::to_string(at.line()));
}

void exercise(unsigned k, unsigned accept, unsigned length = 16, unsigned gap = 0,
              unsigned stop = 0, unsigned remaining = 100) {
    UncoupledCopy copy(strix::nemochonk::nano_copy_config);
    std::vector<unsigned> seed(length + 15);
    std::iota(seed.begin(), seed.end(), 1U);
    seed.insert(seed.end(), gap, 999U);
    for (unsigned i = 1; i < length; ++i) seed.push_back(i);
    copy.append(seed);
    const auto base = static_cast<unsigned>(seed.size());
    auto pos = base;
    unsigned drafts = 0, verifies = 0, restores = 0;
    const auto end = base + (stop || remaining < 100 || length == 3 ? 100 : k + 1);
    const auto result = nano_uncoupled_copy_round(copy, length, pos, end, remaining,
        std::array{stop}, [&](std::span<const unsigned> input, std::uint64_t mask, std::span<unsigned> target) {
            ++verifies;
            check(input.size() == k + 1 && target.size() == input.size());
            check(mask == ((std::uint64_t{1} << k) - 1));
            for (unsigned i = 0; i <= k; ++i) {
                check(input[i] == length + i);
                target[i] = length + i + 1;
            }
            target[accept] = 777;
        }, [&](unsigned row) {
            ++restores;
            check(row == accept);
        }, [&](unsigned) { ++drafts; });
    check(drafts == 0 && verifies == 1 && result.skip_drafter);
    check(restores == unsigned(accept < k));
    check(result.matched == length && result.proposed == k && result.accepted == accept);
    check(pos == base + 1 + accept && copy.history().tokens() == pos);
    for (unsigned i = 0; i <= accept; ++i) check(copy.history().at(base + i) == length + i);
    if (accept == remaining || length + accept == stop) check(!result.pending);
    else {
        check(result.pending == 777);
        const auto miss = nano_uncoupled_copy_round(copy, result.pending.value(), pos, pos + 20, 10, {},
            [](auto...) { check(false); }, [](unsigned) { check(false); }, [&](unsigned) {
                ++drafts;
                copy.append(std::array{result.pending.value()});
                ++pos;
            });
        check(!miss.skip_drafter && drafts == 1 && copy.history().tokens() == pos);
        check(copy.history().at(pos - 1) == 777);
    }
}
} // namespace

int main() {
    for (unsigned k = 1; k <= 15; ++k)
        for (unsigned a = 0; a <= k; ++a) exercise(k, a);
    exercise(7, 5, 3, 17000);
    exercise(4, 4, 16, 0, 20);
    exercise(4, 2, 16, 0, 20);
    exercise(3, 3, 16, 0, 0, 3);

    UncoupledCopy copy;
    unsigned pos = 0, calls = 0;
    auto unused = [](auto...) { check(false); };
    auto round = [&](unsigned end, unsigned remaining, unsigned pending) {
        return nano_uncoupled_copy_round(copy, pending, pos, end, remaining, std::array{99U},
            unused, unused, [&](unsigned room) {
                ++calls;
                check(room == (end == 1 ? 0U : 15U));
            });
    };
    check(round(0, 2, 1).skip_drafter && round(50, 0, 1).skip_drafter);
    check(round(50, 2, 99).skip_drafter && calls == 0);
    check(!round(50, 40, 1).skip_drafter && calls == 1);
    check(!round(1, 2, 1).skip_drafter && calls == 2);
    copy.append(std::array{1U, 2U, 3U, 4U, 5U, 6U, 7U, 1U, 2U, 3U});
    pos = 10;
    try {
        (void)nano_uncoupled_copy_round(copy, 4, pos, 100, 50, {},
            [](auto...) { throw std::runtime_error("verify"); }, unused, unused);
        check(false);
    } catch (const std::runtime_error&) {
        check(copy.stats().cancelled == 1 && pos == 10 && copy.history().tokens() == pos);
    }
    const auto first = nano_uncoupled_copy_round(copy, 4, pos, 100, 50, {},
        [](auto input, auto, auto target) {
            check(input.size() == 4);
            target[0] = 5;
            target[1] = 6;
            target[2] = 7;
            target[3] = 1;
        }, unused, unused);
    check(first.pending == 1 && pos == 14 && copy.history().at(13) == 7);
    check(!round(100, 50, first.pending.value()).skip_drafter && calls == 3);
}
