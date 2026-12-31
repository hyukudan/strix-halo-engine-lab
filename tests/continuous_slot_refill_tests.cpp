#include "strix/core/continuous_slot_refill.hpp"

#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (false)

using strix::core::ContinuousSlotRefill;
using Pool = ContinuousSlotRefill<3, 2>;

constexpr bool drain() {
    Pool p;
    if (!p.submit({1, 5}) || !p.submit({2, 4}) || !p.submit({3, 1}) || !p.submit({4, 2}))
        return false;
    const Pool::Step mixed[] = {{2, 1, 0, false}, {1, 1, 0, false}, {0, 1, 0, true}};
    if (!p.advance(mixed, 3) || p.active_count() != 2 || p.waiting_count() ||
        p.lane(0).request.id != 4 || p.lane(0).epoch != 2 || p.lane(0).generated ||
        p.lane(1).request.id != 2 || p.lane(1).generated != 1 || p.lane(1).epoch != 1)
        return false;
    const Pool::Step next[] = {{0, 2, 0, true}, {1, 1, 1, false}};
    if (!p.advance(next, 2) || p.active_count() != 1 || p.lane(0).slot != 1 ||
        p.lane(0).generated != 2 || p.lane(1).request.id || p.lane(1).slot != 3)
        return false;
    const Pool::Step last{1, 1, 2, true};
    if (!p.advance(&last, 1) || p.active_count() || p.advance(&last, 1)) return false;
    return p.submit({1, 1}) && p.lane(0).slot == 0 && p.lane(0).epoch == 3 &&
           !p.lane(0).generated;
}
static_assert(drain());

void refusals() {
    Pool p;
    CHECK(!p.submit({0, 1}) && !p.submit({1, 0}));
    CHECK(p.submit({1, 2}) && !p.submit({1, 3}));
    const Pool::Step idle{1, 0, 0, false};
    CHECK(!p.advance(&idle, 1));
    for (unsigned i = 2; i <= 4; ++i) CHECK(p.submit({i, 2}));
    CHECK(!p.submit({4, 1}) && p.submit({5, 1}) && !p.submit({6, 1}));
    Pool::Step batch[] = {{0, 1, 0, true}, {3, 1, 0, false}};
    CHECK(!p.advance(nullptr, 1) && !p.advance(batch, 0) && !p.advance(batch, 4));
    CHECK(!p.advance(batch, 2));
    batch[1] = batch[0];
    CHECK(!p.advance(batch, 2));
    batch[1] = {1, 1, 1, false};
    CHECK(!p.advance(batch, 2));
    CHECK(p.active_count() == 3 && p.waiting_count() == 2 && p.lane(0).request.id == 1);
    batch[1].generated = 0;
    CHECK(p.advance(batch, 2));
    CHECK(!p.advance(batch, 1) && !p.advance(batch + 1, 1));
    CHECK(p.lane(0).request.id == 4 && p.lane(0).epoch == 2 && !p.lane(0).generated);
    CHECK(p.lane(1).generated == 1 && !p.lane(2).generated);
    batch[1].generated = 1;
    CHECK(p.advance(batch + 1, 1) && p.lane(1).request.id == 5 && !p.waiting_count());
}

template <std::size_t C>
void steady() {
    using Scheduler = ContinuousSlotRefill<C, C + 3>;
    Scheduler p;
    std::uint64_t submitted = 0;
    std::uint64_t admitted = C;
    for (std::size_t i = 0; i < 2 * C + 3; ++i) CHECK(p.submit({++submitted, 4}));
    for (unsigned round = 0; round < 256; ++round) {
        typename Scheduler::Step steps[C]{};
        typename Scheduler::Lane before[C]{};
        for (std::size_t i = 0; i < C; ++i) {
            before[i] = p.lane(i);
            CHECK(before[i].slot == i && before[i].request.max_tokens == 4);
            steps[C - i - 1] = {i, before[i].epoch, before[i].generated,
                                round % 11 == 0 || (round + i) % 5 == 0};
        }
        CHECK(p.advance(steps, C) && p.active_count() == C);
        for (std::size_t i = 0; i < C; ++i) {
            const auto now = p.lane(i);
            if (steps[C - i - 1].eos || before[i].generated == 3) {
                ++admitted;
                CHECK(now.request.id == admitted && now.epoch == before[i].epoch + 1 && !now.generated);
            } else {
                CHECK(now.request.id == before[i].request.id && now.epoch == before[i].epoch &&
                      now.generated == before[i].generated + 1);
            }
        }
        CHECK(p.waiting_count() == submitted - admitted);
        while (submitted - admitted < C + 3) CHECK(p.submit({++submitted, 4}));
    }
}

int main() {
    CHECK(drain());
    refusals();
    steady<8>();
    steady<16>();
    steady<32>();
    std::puts("continuous_slot_refill_tests: PASS");
}
