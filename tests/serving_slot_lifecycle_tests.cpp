#include "strix/core/serving_slot_lifecycle.hpp"

#include <cstdio>
#include <initializer_list>

namespace {
using Lifecycle = strix::core::ServingSlotLifecycle<2, 1, 2>;
using Guard = strix::core::KvEpochGuard;
constexpr Guard::Identity kIdentity{1, 2, 3};

#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (false)

constexpr int refill() {
    Lifecycle state{Guard{kIdentity, 16}, 100};
    CHECK(state.drained());
    CHECK(!state.acquire(0, 10, 4));
    CHECK(!state.acquire(1, 10, 17));
    const auto page = state.acquire(1, 80, 4);
    CHECK(page && !state.drained());
    CHECK(!state.acquire(1, 1, 4) && !state.acquire(2, 21, 4));
    CHECK(!state.configure(kIdentity, 16, true));
    const auto scratch = state.acquire(2, 20, 1);
    CHECK(scratch && state.bytes_used() == 100 && state.snapshot_count() == 2);
    CHECK(state.release(scratch) && !state.release(scratch));
    CHECK(state.submit({1, 3}) && state.submit({2, 2}) && state.submit({3, 1}));
    CHECK(!state.submit({4, 1}) && state.waiting_count() == 1);
    const auto first = state.lane(0);
    const auto second = state.lane(1);
    CHECK(!state.restore(first, page, 4));
    CHECK(state.publish(page) && !state.publish(page));
    CHECK(!state.restore(first, page, 3));
    CHECK(state.restore(first, page, 4) && !state.restore(first, page, 4));
    CHECK(state.configure(kIdentity, 32) && state.restore(second, page, 4));
    CHECK(!state.configure(kIdentity, 8) && !state.release(page));
    Lifecycle::Step batch[]{{1, second.epoch, 0, false}, {0, first.epoch, 0, true}};
    CHECK(!state.advance(nullptr, 2));
    batch[1].epoch++;
    CHECK(!state.advance(batch, 2) && !state.lane(1).generated);
    batch[1].epoch--;
    CHECK(state.advance(batch, 2));
    const auto next = state.lane(0);
    CHECK(next.request.id == 3 && next.epoch != first.epoch && !state.waiting_count());
    CHECK(!state.advance(batch + 1, 1) && !state.restore(first, page, 4));
    CHECK(!state.release(page));
    CHECK(state.restore(next, page, 4));
    const Lifecycle::Step finish[]{{0, next.epoch, 0, false}, {1, second.epoch, 1, false}};
    CHECK(state.advance(finish, 1) && state.lane(0).slot == 1 && !state.release(page));
    CHECK(state.advance(finish + 1, 1) && !state.drained());
    CHECK(state.release(page) && state.drained());
    const auto reused = state.acquire(1, 80, 4);
    CHECK(reused.slot == page.slot && !state.publish(page) && !state.release(page));
    CHECK(state.release(reused) && state.drained());
    return 0;
}

constexpr int invalidation() {
    Lifecycle state{Guard{kIdentity, 16}, 100};
    const auto page = state.acquire(7, 100, 8);
    CHECK(state.publish(page) && state.configure(kIdentity, 8));
    CHECK(state.drained() && state.configure(kIdentity, 16));
    const auto replacement = state.acquire(7, 100, 8);
    CHECK(state.publish(replacement) && state.submit({1, 1}));
    CHECK(!state.restore(state.lane(0), page, 8));
    CHECK(state.restore(state.lane(0), replacement, 8));
    const Lifecycle::Step step{0, state.lane(0).epoch, 0, false};
    CHECK(state.advance(&step, 1));
    CHECK(state.configure({1, 2, 4}, 16) && state.drained());
    CHECK(state.configure(kIdentity, 16, true) && state.stamp().epoch == 4);
    Lifecycle exhausted{Guard{kIdentity, 16, UINT64_MAX}, 100};
    CHECK(exhausted.configure(kIdentity, 16, true));
    CHECK(!exhausted.submit({1, 1}) && !exhausted.acquire(1, 1, 1));
    return 0;
}
} // namespace

int main() {
    for (const int failure : {refill(), invalidation()}) {
        if (failure) {
            std::fprintf(stderr, "Lifecycle check failed on line %d\n", failure);
            return 1;
        }
    }
    std::puts("Serving slot lifecycle passed");
}
