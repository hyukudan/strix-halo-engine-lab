#include <strix/core/kv_snapshot_slot_pool.hpp>

#include <cstdio>

namespace {
using Pool = strix::core::KvSnapshotSlotPool<3>;
constexpr auto missing = Pool::kInvalidSlot;

#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (false)

constexpr int mappings() {
    Pool pool(100);
    CHECK(pool.size() == 0 && pool.bytes_used() == 0 && pool.byte_budget() == 100);
    CHECK(pool.lookup(0) == missing && pool.lookup(42) == missing);
    CHECK(pool.entry_id(0) == 0 && pool.entry_id(missing) == 0 && pool.entry_id(SIZE_MAX) == 0);
    CHECK(pool.acquire(0, 1) == missing && pool.acquire(1, 0) == missing);
    CHECK(!pool.release(0) && !pool.release(42) && pool.evict_oldest() == 0);
    CHECK(!pool.pin(0) && !pool.pin(42) && !pool.unpin(42));
    const auto a = pool.acquire(UINT64_MAX, 10);
    const auto b = pool.acquire(42, 20);
    CHECK(a != missing && b != missing && a != b);
    CHECK(pool.lookup(UINT64_MAX) == a && pool.entry_id(a) == UINT64_MAX);
    CHECK(pool.acquire(42, 20) == missing && pool.acquire(42, 1) == missing);
    CHECK(pool.size() == 2 && pool.bytes_used() == 30 && pool.lookup(42) == b);
    CHECK(pool.acquire(3, 5) != missing && pool.acquire(4, 1) == missing);
    CHECK(pool.size() == 3 && pool.bytes_used() == 35);
    CHECK(pool.release(42) && !pool.release(42));
    CHECK(pool.lookup(42) == missing && pool.entry_id(b) == 0 && pool.bytes_used() == 15);
    CHECK(pool.acquire(4, 6) == b && pool.entry_id(b) == 4);
    CHECK(!pool.release(42) && pool.lookup(UINT64_MAX) == a);
    CHECK(pool.evict_oldest() == UINT64_MAX && pool.evict_oldest() == 3);
    CHECK(pool.lookup(4) == b && pool.bytes_used() == 6);
    CHECK(pool.release(4) && pool.size() == 0 && pool.bytes_used() == 0);
    return 0;
}

constexpr int pins() {
    Pool pool(60);
    const auto a = pool.acquire(1, 10);
    CHECK(a != missing && !pool.unpin(1) && pool.pin(1) && pool.pin(1));
    CHECK(pool.acquire(2, 20) != missing && pool.acquire(3, 30) != missing);
    CHECK(pool.pin(3) && !pool.release(1) && pool.evict_oldest() == 2);
    CHECK(pool.unpin(1) && !pool.release(1) && pool.evict_oldest() == 0);
    CHECK(pool.size() == 2 && pool.bytes_used() == 40 && pool.lookup(1) == a);
    CHECK(pool.acquire(4, 20) != missing && pool.pin(4));
    CHECK(pool.evict_oldest() == 0 && pool.acquire(5, 1) == missing);
    CHECK(pool.unpin(4) && pool.unpin(1) && !pool.unpin(1));
    CHECK(pool.evict_oldest() == 1 && !pool.unpin(1));
    CHECK(pool.evict_oldest() == 4 && pool.bytes_used() == 30);
    CHECK(pool.unpin(3) && pool.release(3) && pool.bytes_used() == 0);
    return 0;
}

constexpr int budgets() {
    Pool zero(0);
    CHECK(zero.acquire(1, 1) == missing && zero.bytes_used() == 0);
    Pool small(10);
    CHECK(small.acquire(1, 11) == missing && small.acquire(1, 7) != missing);
    CHECK(small.acquire(2, 4) == missing && small.bytes_used() == 7 && small.size() == 1);
    CHECK(small.acquire(2, 3) != missing && small.acquire(3, 1) == missing);
    CHECK(small.release(1) && small.acquire(3, 7) != missing && small.bytes_used() == 10);
    Pool large(UINT64_MAX);
    CHECK(large.acquire(1, UINT64_MAX - 1) != missing);
    CHECK(large.acquire(2, 2) == missing && large.acquire(2, 1) != missing);
    CHECK(large.bytes_used() == UINT64_MAX && large.acquire(3, 1) == missing);
    CHECK(large.evict_oldest() == 1 && large.bytes_used() == 1);
    CHECK(large.release(2) && large.acquire(3, UINT64_MAX) != missing);
    CHECK(large.release(3) && large.bytes_used() == 0);
    return 0;
}

#undef CHECK
static_assert(mappings() == 0);
static_assert(pins() == 0);
static_assert(budgets() == 0);
} // namespace

int main() {
    const int results[] = {mappings(), pins(), budgets()};
    for (int line : results) {
        if (line != 0) {
            std::printf("FAIL at line %d\n", line);
            return 1;
        }
    }
    std::puts("PASS: mappings, pins, budgets");
    return 0;
}
