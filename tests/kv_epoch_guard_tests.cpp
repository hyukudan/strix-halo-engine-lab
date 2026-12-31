#include <strix/core/kv_epoch_guard.hpp>

#include <type_traits>

namespace {
using Guard = strix::core::KvEpochGuard;
using Result = Guard::Result;
constexpr Guard::Identity base{11, 22, 33};

#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (false)

constexpr int exercise(std::uint64_t cap) {
    Guard guard(base, cap);
    const auto original = guard.stamp();
    CHECK(guard.lookup(nullptr, 1) == Result::miss);
    CHECK(guard.lookup(&original, cap) == Result::hit);
    CHECK(guard.lookup(&original, 0) == Result::invalid_length);
    CHECK(guard.lookup(&original, cap + 1) == Result::invalid_length);
    guard.configure(base, cap);
    guard.configure(base, cap + 1);
    CHECK(guard.lookup(&original, cap) == Result::hit);
    CHECK(guard.lookup(&original, cap + 1) == Result::invalid_length);
    guard.configure(base, cap - 1);
    CHECK(guard.lookup(&original, 1) == Result::ctx_cap_shrunk);
    guard.configure(base, cap);
    CHECK(guard.lookup(&original, 1) == Result::epoch_mismatch);
    const auto fresh = guard.stamp();
    CHECK(guard.lookup(&fresh, 1) == Result::hit);
    guard.bump_epoch();
    CHECK(guard.lookup(&fresh, 1) == Result::epoch_mismatch);
    const auto reloaded = guard.stamp();
    CHECK(reloaded.epoch == fresh.epoch + 1);
    CHECK(guard.lookup(&reloaded, 1) == Result::hit);

    struct Change { Guard::Identity id; Result reason; };
    constexpr Change changes[] = {
        {{12, 22, 33}, Result::model_mismatch},
        {{11, 23, 33}, Result::layout_mismatch},
        {{11, 22, 34}, Result::quant_mismatch},
        {{0, 22, 33}, Result::zero_hash},
        {{11, 0, 33}, Result::zero_hash},
        {{11, 22, 0}, Result::zero_hash},
    };
    for (const auto& change : changes) {
        const auto before = guard.stamp();
        guard.configure(change.id, cap);
        const auto during = guard.stamp();
        CHECK(guard.lookup(&before, 1) == change.reason);
        CHECK(guard.lookup(&during, 1) == (change.reason == Result::zero_hash ? Result::zero_hash : Result::hit));
        guard.configure(base, cap);
        CHECK(guard.lookup(&during, 1) == change.reason);
        CHECK(guard.lookup(&before, 1) == Result::epoch_mismatch);
    }

    Guard empty(base, 0);
    const auto none = empty.stamp();
    CHECK(empty.lookup(&none, 1) == Result::invalid_length);
    Guard edge(base, cap, UINT64_MAX - 1);
    const auto previous = edge.stamp();
    edge.bump_epoch();
    const auto last = edge.stamp();
    CHECK(last.epoch == UINT64_MAX);
    CHECK(edge.lookup(&previous, 1) == Result::epoch_mismatch);
    CHECK(edge.lookup(&original, 1) == Result::epoch_mismatch);
    CHECK(edge.lookup(&last, 1) == Result::hit);
    edge.bump_epoch();
    const auto closed = edge.stamp();
    CHECK(edge.lookup(&last, 1) == Result::epoch_exhausted);
    CHECK(edge.lookup(&closed, 1) == Result::epoch_exhausted);
    edge.bump_epoch();
    edge.configure(base, cap - 1);
    edge.configure(base, cap);
    CHECK(edge.lookup(&original, 1) == Result::epoch_exhausted);
    CHECK(guard.lookup(&closed, 1) == Result::epoch_mismatch);
    return 0;
}
#undef CHECK

static_assert(std::is_trivially_copyable_v<Guard::Stamp>);
static_assert(exercise(4096) == 0);
} // namespace

int main(int argc, char**) {
    return exercise(8192 + static_cast<std::uint64_t>(argc));
}
