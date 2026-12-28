#include "strix/session/page_locked_host_pool.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using strix::session::PageLockedHostPool;

namespace {

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

std::vector<std::byte> make_pattern(std::size_t bytes, std::uint64_t seed) {
    std::vector<std::byte> out(bytes);
    std::uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        out[i] = static_cast<std::byte>((x * 0x2545F4914F6CDD1DULL) >> 56);
    }
    return out;
}

bool bytes_equal(std::span<const std::byte> a, std::span<const std::byte> b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}

void test_default_off() {
    PageLockedHostPool pool;
    check(!pool.enabled(), "default pool must be OFF");
    check(pool.max_locked_bytes() == 0U, "default max_locked_bytes must be 0");

    auto empty = pool.allocate(0);
    check(empty.empty() && !empty.page_locked && empty.locked_bytes == 0U, "zero-byte allocation is empty");
    check(pool.stats().allocations == 0U, "zero-byte allocation does not increment allocations");

    const auto payload = make_pattern(6000, 1);
    auto buf = pool.allocate_copy(payload);
    check(!buf.empty() && !buf.page_locked && buf.locked_bytes == 0U, "default pool uses pageable memory");
    check(bytes_equal(buf.cspan(), payload), "default pool preserves payload bytes");

    const auto s1 = pool.stats();
    check(s1.locked_bytes == 0U && s1.lock_failures == 0U && s1.budget_fallbacks == 0U &&
              s1.fallback_bytes == payload.size() && s1.allocations == 1U,
          "default pool counters while live");

    buf = {};
    const auto s2 = pool.stats();
    check(s2.locked_bytes == 0U && s2.fallback_bytes == 0U && s2.allocations == 1U,
          "default pool counters after release");
}

void test_real_os_lock_release_and_budget_cap() {
    const std::uint64_t page = PageLockedHostPool::os_page_size();
    check(page >= 4096U && (page & (page - 1U)) == 0U, "valid power-of-two OS page size");

    const std::uint64_t cap = 2U * page;
    PageLockedHostPool pool(PageLockedHostPool::Config{true, cap});
    check(pool.enabled() && pool.max_locked_bytes() == cap, "opt-in pool enabled with configured cap");

    const auto p1 = make_pattern(static_cast<std::size_t>(page), 11);
    const auto p2 = make_pattern(static_cast<std::size_t>(page), 22);
    const auto p3 = make_pattern(static_cast<std::size_t>(page), 33);
    const auto p4 = make_pattern(static_cast<std::size_t>(page), 44);

    auto b1 = pool.allocate_copy(p1);
    auto b2 = pool.allocate_copy(p2);
    check(bytes_equal(b1.cspan(), p1) && bytes_equal(b2.cspan(), p2), "locked buffers preserve exact bytes");

    const auto memlock_limit = PageLockedHostPool::os_memlock_limit_bytes();
    const bool expect_real_lock = !memlock_limit || *memlock_limit >= cap;
    if (expect_real_lock) {
        check(b1.page_locked && b1.locked_bytes == page, "first buffer locked with real OS mlock/VirtualLock");
        check(b2.page_locked && b2.locked_bytes == page, "second buffer locked up to exact cap");
        const auto s = pool.stats();
        check(s.locked_bytes == cap && s.lock_failures == 0U && s.budget_fallbacks == 0U &&
                  s.fallback_bytes == 0U && s.allocations == 2U,
              "live counters at full lock cap");
    }

    // Third allocation exceeds the 2-page budget cap: must fall back cleanly to ordinary pageable memory.
    auto b3 = pool.allocate_copy(p3);
    check(!b3.empty() && !b3.page_locked && b3.locked_bytes == 0U, "over-cap allocation falls back cleanly");
    check(bytes_equal(b3.cspan(), p3), "over-cap fallback preserves exact bytes");
    {
        const auto s = pool.stats();
        check(s.locked_bytes <= cap, "locked_bytes never exceeds budget cap");
        check(s.fallback_bytes >= page && s.allocations == 3U, "fallback_bytes and allocations recorded");
        if (expect_real_lock) {
            check(s.locked_bytes == cap && s.budget_fallbacks == 1U && s.lock_failures == 0U &&
                      s.fallback_bytes == page,
                  "exact counters after budget-cap fallback");
        }
    }

    // Releasing b1 unlocks its page and returns 1 page of budget without disturbing b2 or b3.
    b1 = {};
    check(bytes_equal(b2.cspan(), p2) && bytes_equal(b3.cspan(), p3), "release of b1 preserves sibling payloads");
    if (expect_real_lock) {
        check(pool.stats().locked_bytes == page, "releasing locked buffer reduces locked_bytes");
    }

    // Next allocation reuses the released lock budget.
    auto b4 = pool.allocate_copy(p4);
    check(bytes_equal(b4.cspan(), p4), "reused-budget buffer preserves exact bytes");
    if (expect_real_lock) {
        check(b4.page_locked && b4.locked_bytes == page, "reused lock budget succeeds");
        check(pool.stats().locked_bytes == cap, "locked_bytes returns to cap after reuse");
    }

    b2 = {};
    b3 = {};
    b4 = {};
    const auto final_stats = pool.stats();
    check(final_stats.locked_bytes == 0U && final_stats.fallback_bytes == 0U && final_stats.allocations == 4U,
          "all live byte gauges reconcile to zero on release");
}

void test_subpage_rounding_and_tiny_budget() {
    const std::uint64_t page = PageLockedHostPool::os_page_size();
    std::atomic<std::uint64_t> locks{0}, unlocks{0};
    PageLockedHostPool::LockOps ops{
        [&](void*, std::size_t) {
            locks.fetch_add(1, std::memory_order_relaxed);
            return true;
        },
        [&](void*, std::size_t) { unlocks.fetch_add(1, std::memory_order_relaxed); },
    };

    // Unaligned payload of (page + 137) bytes rounds up to 2*page against the cap.
    PageLockedHostPool pool(PageLockedHostPool::Config{true, 2U * page}, ops);
    const auto payload = make_pattern(static_cast<std::size_t>(page + 137U), 55);
    auto b1 = pool.allocate_copy(payload);
    check(b1.page_locked && b1.bytes == page + 137U && b1.locked_bytes == 2U * page,
          "sub-page payload charges rounded page footprint");
    check(bytes_equal(b1.cspan(), payload), "unaligned locked payload preserved byte-for-byte");

    // Even a 1-byte request needs 1 full OS page and therefore falls back cleanly.
    auto b2 = pool.allocate(1U);
    b2.span()[0] = std::byte{0x5A};
    check(!b2.page_locked && b2.locked_bytes == 0U && b2.span()[0] == std::byte{0x5A},
          "1-byte allocation beyond rounded cap falls back");
    check(pool.stats().budget_fallbacks == 1U && pool.stats().fallback_bytes == 1U,
          "budget fallback counted for rounded overflow");

    b1 = {};
    b2 = {};
    check(locks.load() == 1U && unlocks.load() == 1U, "exact lock/unlock pairing");
    check(pool.stats().locked_bytes == 0U && pool.stats().fallback_bytes == 0U, "clean release");

    // Cap smaller than a single OS page can never lock a page and always falls back safely.
    PageLockedHostPool tiny(PageLockedHostPool::Config{true, page / 2U}, ops);
    auto b3 = tiny.allocate_copy(make_pattern(64, 77));
    check(!b3.page_locked && tiny.stats().locked_bytes == 0U && tiny.stats().budget_fallbacks == 1U &&
              tiny.stats().fallback_bytes == 64U,
          "sub-page budget cap falls back without locking");
    b3 = {};
    check(tiny.stats().fallback_bytes == 0U, "tiny budget fallback reconciles");
}

void test_os_lock_failure_graceful_fallback() {
    const std::uint64_t page = PageLockedHostPool::os_page_size();
    std::atomic<std::uint64_t> lock_calls{0}, unlock_calls{0};
    std::atomic<bool> allow_lock{false};

    PageLockedHostPool::LockOps ops{
        [&](void*, std::size_t) {
            lock_calls.fetch_add(1, std::memory_order_relaxed);
            return allow_lock.load(std::memory_order_relaxed);
        },
        [&](void*, std::size_t) { unlock_calls.fetch_add(1, std::memory_order_relaxed); },
    };

    PageLockedHostPool pool(PageLockedHostPool::Config{true, 8U * page}, ops);
    const auto payload = make_pattern(static_cast<std::size_t>(3U * page + 77U), 99);

    // Simulated RLIMIT_MEMLOCK refusal: must never throw or refuse, keeps full payload in pageable memory.
    auto b_fail = pool.allocate_copy(payload);
    check(!b_fail.empty() && !b_fail.page_locked && b_fail.locked_bytes == 0U,
          "OS lock failure falls back cleanly to pageable memory");
    check(bytes_equal(b_fail.cspan(), payload), "OS lock fallback preserves exact byte-for-byte payload");
    {
        const auto s = pool.stats();
        check(s.locked_bytes == 0U && s.lock_failures == 1U && s.budget_fallbacks == 0U &&
                  s.fallback_bytes == payload.size() && s.allocations == 1U,
              "OS lock failure counters");
    }

    // Lock reservation from the failed call must have been returned so a subsequent lock succeeds.
    allow_lock.store(true, std::memory_order_relaxed);
    const auto p_ok = make_pattern(static_cast<std::size_t>(8U * page), 101);
    auto b_ok = pool.allocate_copy(p_ok);
    check(b_ok.page_locked && b_ok.locked_bytes == 8U * page && bytes_equal(b_ok.cspan(), p_ok),
          "failed lock released reservation for subsequent full-budget lock");

    b_fail = {};
    check(unlock_calls.load() == 0U, "releasing failed-lock fallback never calls unlock");
    check(pool.stats().fallback_bytes == 0U && pool.stats().locked_bytes == 8U * page,
          "releasing fallback leaves locked buffer intact");

    b_ok = {};
    check(lock_calls.load() == 2U && unlock_calls.load() == 1U, "unlock called only for locked buffer");
    const auto done = pool.stats();
    check(done.locked_bytes == 0U && done.fallback_bytes == 0U && done.lock_failures == 1U && done.allocations == 2U,
          "final failure-recovery counters");
}

void test_buffer_outlives_pool_handle() {
    const std::uint64_t page = PageLockedHostPool::os_page_size();
    std::atomic<std::uint64_t> unlocks{0};
    PageLockedHostPool::LockOps ops{
        [](void*, std::size_t) { return true; },
        [&](void*, std::size_t) { unlocks.fetch_add(1, std::memory_order_relaxed); },
    };

    const auto p_locked = make_pattern(static_cast<std::size_t>(page), 201);
    const auto p_fallback = make_pattern(static_cast<std::size_t>(page), 202);
    PageLockedHostPool::Buffer b_locked;
    PageLockedHostPool::Buffer b_fallback;
    {
        PageLockedHostPool pool(PageLockedHostPool::Config{true, page}, ops);
        b_locked = pool.allocate_copy(p_locked);
        b_fallback = pool.allocate_copy(p_fallback);
        check(b_locked.page_locked && !b_fallback.page_locked, "one locked and one fallback before pool destruction");
    }
    // Pool handle is gone; leased buffers must remain valid and cleanly release.
    check(bytes_equal(b_locked.cspan(), p_locked) && bytes_equal(b_fallback.cspan(), p_fallback),
          "buffers remain byte-for-byte intact after pool handle destruction");
    b_locked = {};
    b_fallback = {};
    check(unlocks.load() == 1U, "locked buffer cleanly unlocked after pool handle destruction");
}

void test_concurrent_budget_invariant() {
    const std::uint64_t page = PageLockedHostPool::os_page_size();
    const std::uint64_t cap = 4U * page;
    std::atomic<std::uint64_t> active_locked{0}, max_seen_locked{0};
    PageLockedHostPool::LockOps ops{
        [&](void*, std::size_t bytes) {
            const auto now = active_locked.fetch_add(bytes, std::memory_order_acq_rel) + bytes;
            auto prev = max_seen_locked.load(std::memory_order_relaxed);
            while (now > prev && !max_seen_locked.compare_exchange_weak(prev, now, std::memory_order_relaxed)) {
            }
            return true;
        },
        [&](void*, std::size_t bytes) { active_locked.fetch_sub(bytes, std::memory_order_acq_rel); },
    };

    auto pool = std::make_shared<PageLockedHostPool>(PageLockedHostPool::Config{true, cap}, ops);
    constexpr int kThreads = 4;
    constexpr int kIters = 200;
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            for (int i = 0; i < kIters; ++i) {
                const std::size_t n = static_cast<std::size_t>(((i + t) % 2 + 1) * page - 17U);
                const auto expected = make_pattern(n, static_cast<std::uint64_t>(t * 10000 + i));
                auto buf = pool->allocate_copy(expected);
                const auto s = pool->stats();
                if (s.locked_bytes > cap || !bytes_equal(buf.cspan(), expected)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    check(!failed.load(), "concurrent allocations never exceed cap or corrupt bytes");
    check(max_seen_locked.load() <= cap, "OS lock footprint never exceeded budget cap under concurrency");
    check(active_locked.load() == 0U, "all OS locks released");
    const auto s = pool->stats();
    check(s.locked_bytes == 0U && s.fallback_bytes == 0U && s.allocations == static_cast<std::uint64_t>(kThreads * kIters),
          "concurrent counters reconcile cleanly");
}

}  // namespace

int main() {
    try {
        test_default_off();
        test_real_os_lock_release_and_budget_cap();
        test_subpage_rounding_and_tiny_budget();
        test_os_lock_failure_graceful_fallback();
        test_buffer_outlives_pool_handle();
        test_concurrent_budget_invariant();
        std::cout << "PASS session page-locked host buffer pool\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
