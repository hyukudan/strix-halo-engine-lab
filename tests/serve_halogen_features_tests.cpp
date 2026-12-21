#include "strix/serve/prefill_progress.hpp"
#include "strix/serve/prefix_coalescer.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "FAIL line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<std::uint32_t> make_tokens(std::uint32_t base, std::size_t count) {
    std::vector<std::uint32_t> out(count);
    for (std::size_t i = 0; i < count; ++i) out[i] = base + static_cast<std::uint32_t>(i);
    return out;
}

std::vector<std::uint32_t> concat(const std::vector<std::uint32_t>& a,
                                  const std::vector<std::uint32_t>& b) {
    std::vector<std::uint32_t> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

void test_coalescer_shared_prefix() {
    using namespace strix::serve;
    const auto sys = make_tokens(1, 32);
    const auto req1 = CoalesceRequest{101, concat(sys, make_tokens(1000, 8)), 1};
    const auto req2 = CoalesceRequest{102, concat(sys, make_tokens(2000, 10)), 2};
    const auto req3 = CoalesceRequest{103, concat(sys, make_tokens(3000, 6)), 3};
    const auto req4 = CoalesceRequest{104, make_tokens(9000, 20), 4};

    PrefixCoalescer coalescer({.min_shared_prefix = 16, .max_group_size = 0, .reserve_final_token = true});
    const auto plan = coalescer.plan(std::vector<CoalesceRequest>{req3, req1, req4, req2});

    CHECK(plan.total_requests == 4);
    CHECK(plan.groups_shared == 1);
    CHECK(plan.groups.size() == 2);
    CHECK(plan.saved_prefill_tokens == 64);

    const auto& shared = plan.groups[0];
    CHECK(shared.is_shared());
    CHECK(shared.leader_id == 101);  // earliest arrival_seq
    CHECK(shared.shared_prefix_len == 32);
    CHECK(shared.shared_prefix == sys);
    CHECK(shared.follower_ids.size() == 2);
    CHECK(shared.follower_ids[0] == 102);
    CHECK(shared.follower_ids[1] == 103);

    const auto& solo = plan.groups[1];
    CHECK(!solo.is_shared());
    CHECK(solo.leader_id == 104);
    CHECK(solo.shared_prefix_len == 0);
}

void test_coalescer_longest_prefix_first_and_reserve_final_token() {
    using namespace strix::serve;
    const auto sys = make_tokens(1, 20);
    const auto tools = make_tokens(100, 20);
    const auto sys_tools = concat(sys, tools);  // 40 tokens

    const auto r_sys = CoalesceRequest{1, concat(sys, make_tokens(500, 4)), 1};
    const auto r_deep1 = CoalesceRequest{2, concat(sys_tools, make_tokens(600, 4)), 2};
    const auto r_deep2 = CoalesceRequest{3, concat(sys_tools, make_tokens(700, 4)), 3};

    PrefixCoalescer coalescer({.min_shared_prefix = 16, .max_group_size = 0, .reserve_final_token = true});
    const auto plan = coalescer.plan(std::vector<CoalesceRequest>{r_sys, r_deep1, r_deep2});

    CHECK(plan.groups_shared == 1);
    CHECK(plan.groups.size() == 2);
    CHECK(plan.groups[0].leader_id == 2);
    CHECK(plan.groups[0].follower_ids.size() == 1);
    CHECK(plan.groups[0].follower_ids[0] == 3);
    CHECK(plan.groups[0].shared_prefix_len == 40);
    CHECK(plan.saved_prefill_tokens == 40);
    CHECK(plan.groups[1].leader_id == 1);

    // Identical prompts reserve their final token by default.
    const auto ident1 = CoalesceRequest{10, make_tokens(1, 20), 1};
    const auto ident2 = CoalesceRequest{11, make_tokens(1, 20), 2};
    const auto ident_plan = coalescer.plan(std::vector<CoalesceRequest>{ident1, ident2});
    CHECK(ident_plan.groups_shared == 1);
    CHECK(ident_plan.groups[0].shared_prefix_len == 19);
    CHECK(ident_plan.saved_prefill_tokens == 19);

    // Without reserving final token, all 20 match.
    PrefixCoalescer no_reserve({.min_shared_prefix = 16, .max_group_size = 0, .reserve_final_token = false});
    const auto no_res_plan = no_reserve.plan(std::vector<CoalesceRequest>{ident1, ident2});
    CHECK(no_res_plan.groups[0].shared_prefix_len == 20);
}

void test_coalescer_max_group_size() {
    using namespace strix::serve;
    const auto sys = make_tokens(1, 24);
    std::vector<CoalesceRequest> reqs;
    for (std::uint64_t i = 0; i < 5; ++i) {
        reqs.push_back(CoalesceRequest{i + 1, concat(sys, make_tokens(1000 + static_cast<std::uint32_t>(i * 10), 4)), i});
    }
    PrefixCoalescer coalescer({.min_shared_prefix = 16, .max_group_size = 3, .reserve_final_token = true});
    const auto plan = coalescer.plan(reqs);
    CHECK(plan.groups.size() == 2);
    CHECK(plan.groups[0].member_count() == 3);
    CHECK(plan.groups[1].member_count() == 2);
    CHECK(plan.saved_prefill_tokens == 24 * 3);
}

void test_pin_aware_lru_eviction() {
    using namespace strix::serve;
    PinAwarePrefixLru cache({.max_entries = 3, .max_bytes = 300});

    CHECK(cache.insert_or_touch(1, 1001, 100, 100).inserted);  // oldest: system prompt
    CHECK(cache.insert_or_touch(2, 1002, 100, 100).inserted);  // unpinned
    CHECK(cache.insert_or_touch(3, 1003, 100, 100).inserted);  // MRU unpinned
    CHECK(cache.size() == 3);
    CHECK(cache.used_bytes() == 300);

    // Pin entry 1 (oldest); it must survive eviction.
    CHECK(cache.pin(1));
    CHECK(cache.pinned_count() == 1);

    const auto res4 = cache.insert_or_touch(4, 1004, 100, 100);
    CHECK(res4.inserted);
    CHECK(res4.evicted_handles.size() == 1);
    CHECK(res4.evicted_handles[0] == 1002);  // entry 2 evicted instead of pinned entry 1
    CHECK(cache.contains(1));
    CHECK(!cache.contains(2));
    CHECK(cache.contains(3));
    CHECK(cache.contains(4));
    CHECK(cache.evictions() == 1);

    // Pin remaining entries; inserting entry 5 must be refused without evicting pinned entries.
    CHECK(cache.pin(3));
    CHECK(cache.pin(4));
    CHECK(cache.pinned_count() == 3);
    const auto res5 = cache.insert_or_touch(5, 1005, 100, 100);
    CHECK(!res5.inserted);
    CHECK(res5.evicted_handles.empty());
    CHECK(cache.size() == 3);
    CHECK(cache.eviction_refused_all_pinned() == 1);

    // Unpinning entry 3 allows entry 5 to evict it.
    CHECK(cache.unpin(3));
    CHECK(cache.pinned_count() == 2);
    const auto res5_retry = cache.insert_or_touch(5, 1005, 100, 100);
    CHECK(res5_retry.inserted);
    CHECK(res5_retry.evicted_handles.size() == 1);
    CHECK(res5_retry.evicted_handles[0] == 1003);
    CHECK(cache.contains(1));
    CHECK(cache.contains(4));
    CHECK(cache.contains(5));

    // Touching entry 4 updates hit counter & LRU order.
    const auto hit = cache.find_and_touch(4);
    CHECK(hit.has_value());
    CHECK(hit->hit_count == 1);
    CHECK(cache.hits() == 1);
    CHECK(!cache.find_and_touch(999).has_value());
    CHECK(cache.misses() == 1);

    // Explicit erase removes even pinned entries cleanly.
    CHECK(cache.erase(1));
    CHECK(!cache.contains(1));
    CHECK(cache.pinned_count() == 1);
    CHECK(cache.used_bytes() == 200);
}

void test_prefill_progress_single_and_table() {
    using namespace strix::serve;
    PrefillProgress p;
    const auto idle = p.snapshot();
    CHECK(!idle.is_prefilling);
    CHECK(idle.processed_tokens == 0);
    CHECK(idle.cached_tokens == 0);
    CHECK(idle.total_tokens == 0);
    CHECK(std::fabs(idle.fraction() - 1.0) < 1e-9);

    p.begin(1000, 250);
    p.advance(250);
    auto mid = p.snapshot();
    CHECK(mid.is_prefilling);
    CHECK(mid.cached_tokens == 250);
    CHECK(mid.processed_tokens == 250);
    CHECK(mid.total_tokens == 1000);
    CHECK(std::fabs(mid.fraction() - 0.5) < 1e-9);

    p.advance(500);
    p.finish();
    auto done = p.snapshot();
    CHECK(!done.is_prefilling);
    CHECK(done.processed_tokens == 750);
    CHECK(done.cached_tokens == 250);
    CHECK(std::fabs(done.fraction() - 1.0) < 1e-9);

    // Table aggregation across active prefill slots only.
    PrefillProgressTable table(3);
    table.slot(0).begin(400, 100);
    table.slot(0).advance(150);
    table.slot(1).begin(600, 0);
    table.slot(1).advance(300);
    table.slot(2).begin(200, 50);
    table.slot(2).advance(150);
    table.slot(2).finish();

    CHECK(table.active_prefill_slots() == 2);
    const auto agg = table.aggregate();
    CHECK(agg.is_prefilling);
    CHECK(agg.processed_tokens == 450);
    CHECK(agg.cached_tokens == 100);
    CHECK(agg.total_tokens == 1000);

    bool threw = false;
    try {
        (void)table.slot(3);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw);
}

void test_prefill_progress_concurrent_reader() {
    using namespace strix::serve;
    PrefillProgress p;
    constexpr std::uint64_t total = 10000;
    constexpr std::uint64_t step = 100;
    std::atomic<bool> writer_done{false};
    std::atomic<std::uint64_t> max_seen{0};
    std::atomic<bool> saw_active{false};
    std::atomic<bool> monotonic_ok{true};

    std::thread reader([&] {
        std::uint64_t prev = 0;
        while (!writer_done.load(std::memory_order_acquire)) {
            const auto s = p.snapshot();
            if (s.is_prefilling) saw_active.store(true, std::memory_order_relaxed);
            if (s.processed_tokens < prev) monotonic_ok.store(false, std::memory_order_relaxed);
            prev = s.processed_tokens;
            if (prev > max_seen.load(std::memory_order_relaxed))
                max_seen.store(prev, std::memory_order_relaxed);
        }
    });

    p.begin(total, 0);
    for (std::uint64_t done = 0; done < total; done += step) {
        p.advance(step);
    }
    p.finish();
    writer_done.store(true, std::memory_order_release);
    reader.join();

    CHECK(monotonic_ok.load());
    CHECK(p.processed_tokens.load() == total);
    CHECK(!p.is_prefilling.load());
    (void)saw_active;
    (void)max_seen;
}

} // namespace

int main() {
    test_coalescer_shared_prefix();
    test_coalescer_longest_prefix_first_and_reserve_final_token();
    test_coalescer_max_group_size();
    test_pin_aware_lru_eviction();
    test_prefill_progress_single_and_table();
    test_prefill_progress_concurrent_reader();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "serve_halogen_features_tests: PASS\n";
    return 0;
}
