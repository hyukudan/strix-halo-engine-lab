#include "moe_core/wide_moe_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <vector>

namespace {
thread_local std::size_t* allocation_count = nullptr;

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void free_test_allocation(void* ptr) noexcept { std::free(ptr); }
}  // namespace

void* operator new(std::size_t size) {
    if (allocation_count != nullptr) ++*allocation_count;
    if (void* ptr = std::malloc(size == 0 ? 1 : size)) return ptr;
    throw std::bad_alloc{};
}

void operator delete(void* ptr) noexcept { free_test_allocation(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }

namespace {

struct CountAllocations {
    std::size_t count = 0;
    CountAllocations() { allocation_count = &count; }
    ~CountAllocations() { allocation_count = nullptr; }
};

using namespace strix::moe_core::wide_moe;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct ModelConfig {
    const char* name;
    std::uint32_t num_experts;
    std::uint32_t top_k;
};

const ModelConfig kModels[] = {
    {"DS41", 384U, 6U},
    {"GLM", 288U, 8U},
    {"MiniMax", 128U, 4U},
    {"Nano-422B", 512U, 10U},
};

const std::uint32_t kBatchWidths[] = {1U, 8U, 16U, 32U, 64U};

std::vector<std::uint32_t> make_routes(
    std::mt19937& rng, std::uint32_t rows, std::uint32_t top_k, std::uint32_t num_experts) {
    std::uniform_int_distribution<std::uint32_t> dist(0U, num_experts - 1U);
    std::vector<std::uint32_t> ids(std::size_t{rows} * top_k);
    for (auto& id : ids) {
        id = dist(rng);
    }
    return ids;
}

std::vector<float> make_weights(std::mt19937& rng, std::uint32_t rows, std::uint32_t top_k) {
    std::uniform_real_distribution<float> dist(0.05F, 1.5F);
    std::vector<float> w(std::size_t{rows} * top_k);
    for (auto& v : w) {
        v = dist(rng);
    }
    return w;
}

void verify_plan_invariants(
    const WideMoePlanView& plan,
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint32_t expert_begin,
    std::uint32_t expert_end,
    const std::uint32_t* expert_ids,
    const float* weights) {
    CHECK(plan.ok());
    CHECK(plan.rows == rows);
    CHECK(plan.top_k == top_k);
    CHECK(plan.expert_begin == expert_begin);
    CHECK(plan.expert_end == expert_end);
    CHECK(plan.offsets[0] == 0U);
    CHECK(plan.offsets[plan.union_size] == plan.total_visits);

    // 1. active_experts strictly ascending and inside [expert_begin, expert_end) (zero duplicates).
    std::uint32_t expected_max = 0U;
    std::uint32_t counted_visits = 0U;
    for (std::uint32_t u = 0U; u < plan.union_size; ++u) {
        const std::uint32_t eid = plan.active_experts[u];
        CHECK(eid >= expert_begin && eid < expert_end);
        if (u > 0U) {
            CHECK(eid > plan.active_experts[u - 1U]);
        }
        const std::uint32_t count = plan.expert_count(u);
        CHECK(count > 0U);
        if (count > expected_max) {
            expected_max = count;
        }
        counted_visits += count;

        // 2. entries within each active expert strictly sorted by (row, slot).
        const auto bucket = plan.expert_entries(u);
        CHECK(bucket.size() == count);
        for (std::size_t i = 0; i < bucket.size(); ++i) {
            const auto& e = bucket[i];
            CHECK(e.row < rows);
            CHECK(e.slot < top_k);
            const std::size_t flat = std::size_t{e.row} * top_k + e.slot;
            CHECK(expert_ids[flat] == eid);
            const float expected_w = weights ? weights[flat] : 1.0F;
            CHECK(e.weight == expected_w);
            if (i > 0U) {
                const auto& prev = bucket[i - 1U];
                CHECK(e.row > prev.row || (e.row == prev.row && e.slot > prev.slot));
            }
        }
    }

    CHECK(counted_visits == plan.total_visits);
    CHECK(plan.max_rows_per_expert == expected_max);
    if (plan.union_size == 0U) {
        CHECK(plan.mean_rows_per_active_expert == 0.0);
    } else {
        const double expected_mean =
            static_cast<double>(plan.total_visits) / static_cast<double>(plan.union_size);
        CHECK(std::abs(plan.mean_rows_per_active_expert - expected_mean) < 1e-12);
    }

    // 3. Exact CSR entry reconstruction vs naive token-major routing.
    std::vector<std::uint8_t> seen(std::size_t{rows} * top_k, 0U);
    for (std::uint32_t u = 0U; u < plan.union_size; ++u) {
        for (const auto& e : plan.expert_entries(u)) {
            const std::size_t flat = std::size_t{e.row} * top_k + e.slot;
            CHECK(seen[flat] == 0U);
            seen[flat] = 1U;
        }
    }

    std::uint32_t naive_visits = 0U;
    std::vector<double> token_sum_ref(rows, 0.0);
    for (std::uint32_t r = 0U; r < rows; ++r) {
        for (std::uint32_t s = 0U; s < top_k; ++s) {
            const std::size_t flat = std::size_t{r} * top_k + s;
            const std::uint32_t eid = expert_ids[flat];
            const bool in_shard = (eid >= expert_begin && eid < expert_end);
            CHECK(seen[flat] == (in_shard ? 1U : 0U));
            if (in_shard) {
                ++naive_visits;
                token_sum_ref[r] += static_cast<double>(weights ? weights[flat] : 1.0F);
            }
        }
    }
    CHECK(naive_visits == plan.total_visits);

    std::vector<double> token_sum_csr(rows, 0.0);
    for (std::uint32_t u = 0U; u < plan.union_size; ++u) {
        for (const auto& e : plan.expert_entries(u)) {
            token_sum_csr[e.row] += static_cast<double>(e.weight);
        }
    }
    for (std::uint32_t r = 0U; r < rows; ++r) {
        CHECK(std::abs(token_sum_csr[r] - token_sum_ref[r]) < 1e-6);
    }
}

void test_model_matrix() {
    std::mt19937 rng(0xC0FFEE42U);
    for (const auto& m : kModels) {
        for (std::uint32_t r : kBatchWidths) {
            const auto ids = make_routes(rng, r, m.top_k, m.num_experts);
            const auto w = make_weights(rng, r, m.top_k);

            const auto full = build_wide_moe_plan(r, m.top_k, m.num_experts, ids.data(), w.data());
            verify_plan_invariants(full.view(), r, m.top_k, 0U, m.num_experts, ids.data(), w.data());

            // Also verify null weights path defaults to 1.0F.
            const auto unit = build_wide_moe_plan(r, m.top_k, m.num_experts, ids.data(), nullptr);
            verify_plan_invariants(unit.view(), r, m.top_k, 0U, m.num_experts, ids.data(), nullptr);

            // EP2 sharding: [0, E/2) + [E/2, E) partitions cleanly with zero loss/overlap.
            const std::uint32_t mid = m.num_experts / 2U;
            const auto s0 = build_wide_moe_plan(r, m.top_k, m.num_experts, 0U, mid, ids.data(), w.data());
            const auto s1 =
                build_wide_moe_plan(r, m.top_k, m.num_experts, mid, m.num_experts, ids.data(), w.data());
            verify_plan_invariants(s0.view(), r, m.top_k, 0U, mid, ids.data(), w.data());
            verify_plan_invariants(s1.view(), r, m.top_k, mid, m.num_experts, ids.data(), w.data());
            CHECK(s0.union_size + s1.union_size == full.union_size);
            CHECK(s0.total_visits + s1.total_visits == full.total_visits);
            CHECK(s0.total_visits + s1.total_visits == r * m.top_k);

            // Single-pass reads == union_size; verify tiled reads helper.
            const std::size_t single_pass_reads =
                count_expert_reads_if_tiled(r, m.top_k, m.num_experts, ids.data(), r);
            CHECK(single_pass_reads == full.union_size);
            const std::size_t tiled8_reads =
                count_expert_reads_if_tiled(r, m.top_k, m.num_experts, ids.data(), 8U);
            CHECK(tiled8_reads >= full.union_size);
        }
    }
}

void test_skewed_and_duplicates() {
    // All tokens & slots routed to expert 7 (max skew + duplicate (row, expert) pairs).
    constexpr std::uint32_t R = 32U;
    constexpr std::uint32_t K = 8U;
    constexpr std::uint32_t E = 288U;
    std::vector<std::uint32_t> ids(R * K, 7U);
    std::vector<float> w(R * K);
    for (std::uint32_t i = 0; i < R * K; ++i) {
        w[i] = static_cast<float>(i + 1U) * 0.125F;
    }

    const auto plan = build_wide_moe_plan(R, K, E, ids.data(), w.data());
    verify_plan_invariants(plan.view(), R, K, 0U, E, ids.data(), w.data());
    CHECK(plan.union_size == 1U);
    CHECK(plan.active_experts[0] == 7U);
    CHECK(plan.total_visits == R * K);
    CHECK(plan.max_rows_per_expert == R * K);
    CHECK(plan.mean_rows_per_active_expert == static_cast<double>(R * K));

    // Single-pass reads expert 7 EXACTLY ONCE, whereas 8-row tiling reads it 4 times.
    CHECK(count_expert_reads_if_tiled(R, K, E, ids.data(), R) == 1U);
    CHECK(count_expert_reads_if_tiled(R, K, E, ids.data(), 8U) == 4U);
}

void test_tiled_reads_strictly_greater_than_union() {
    // R=64 GLM (E=288, K=8): deterministic route where experts repeat across 8-row tiles.
    constexpr std::uint32_t R = 64U;
    constexpr std::uint32_t K = 8U;
    constexpr std::uint32_t E = 288U;
    std::mt19937 rng(20261222U);
    const auto ids = make_routes(rng, R, K, E);
    const auto plan = build_wide_moe_plan(R, K, E, ids.data());
    // Single-pass reads == union_size; verify 7-arg tiled counter with partial shards.
    const std::size_t single = count_expert_reads_if_tiled(R, K, E, ids.data(), R);
    const std::size_t tiled8 = count_expert_reads_if_tiled(R, K, E, ids.data(), 8U);
    CHECK(single == plan.union_size);
    CHECK(tiled8 > plan.union_size);

    const std::size_t shard0_tiled8 = count_expert_reads_if_tiled(R, K, E, ids.data(), 8U, 0U, E / 2U);
    const std::size_t shard1_tiled8 = count_expert_reads_if_tiled(R, K, E, ids.data(), 8U, E / 2U, E);
    CHECK(shard0_tiled8 + shard1_tiled8 == tiled8);
}

void test_empty_and_zero_alloc_reuse() {
    // Default-constructed view must not report valid/non-empty state.
    WideMoePlanView default_view;
    CHECK(!default_view.ok());
    CHECK(default_view.active_expert_span().empty());
    CHECK(default_view.offset_span().empty());

    // Empty rows / empty shard.
    const std::uint32_t dummy_id = 0U;
    const auto empty_rows = build_wide_moe_plan(0U, 8U, 288U, &dummy_id);
    CHECK(empty_rows.ok());
    CHECK(empty_rows.union_size == 0U);
    CHECK(empty_rows.total_visits == 0U);
    CHECK(empty_rows.offsets.size() == 1U && empty_rows.offsets[0] == 0U);

    const auto empty_shard = build_wide_moe_plan(16U, 4U, 128U, 64U, 64U,
        std::vector<std::uint32_t>(64U, 0U).data());
    CHECK(empty_shard.ok());
    CHECK(empty_shard.union_size == 0U);
    CHECK(empty_shard.total_visits == 0U);

    // Positive control: allocation counter detects a real heap allocation.
    {
        CountAllocations guard;
        std::size_t probe_bytes = 16U * sizeof(std::uint32_t);
        volatile std::size_t* bytes_ptr = &probe_bytes;
        void* raw = ::operator new(*bytes_ptr);
        volatile void* sink = raw;
        (void)sink;
        ::operator delete(raw);
        CHECK(guard.count > 0U);
    }

    // Zero heap allocations across repeated plan_into calls after workspace reservation.
    constexpr std::uint32_t max_R = 64U;
    constexpr std::uint32_t max_K = 10U;
    constexpr std::uint32_t max_E = 512U;
    WideMoePlanWorkspace ws;
    ws.reserve(max_R, max_K, max_E);

    std::mt19937 rng(123456U);
    const auto ids = make_routes(rng, max_R, max_K, max_E);
    const auto weights = make_weights(rng, max_R, max_K);

    {
        CountAllocations guard;
        WideMoePlanView view;
        for (int iter = 0; iter < 50; ++iter) {
            const std::uint32_t r = kBatchWidths[static_cast<std::size_t>(iter) % 5U];
            const WideMoeStatus st = plan_into(ws, view, r, max_K, max_E, ids.data(), weights.data());
            CHECK(st == WideMoeStatus::ok);
            CHECK(view.ok());
        }
        CHECK(guard.count == 0U);
    }
}

void test_invalid_inputs() {
    const std::uint32_t ok_ids[4] = {0U, 1U, 2U, 3U};
    const std::uint32_t bad_ids[4] = {0U, 1U, 128U, 3U};

    CHECK(build_wide_moe_plan(1U, 4U, 0U, ok_ids).status == WideMoeStatus::zero_experts);
    CHECK(build_wide_moe_plan(1U, 4U, 128U, 64U, 32U, ok_ids).status == WideMoeStatus::invalid_range);
    CHECK(build_wide_moe_plan(1U, 4U, 128U, 0U, 129U, ok_ids).status == WideMoeStatus::invalid_range);
    CHECK(build_wide_moe_plan(1U, 4U, 128U, nullptr).status == WideMoeStatus::null_expert_ids);
    CHECK(build_wide_moe_plan(1U, 4U, 128U, bad_ids).status == WideMoeStatus::expert_id_out_of_range);

    // Out-of-range id must be rejected even when checking a different shard.
    CHECK(build_wide_moe_plan(1U, 4U, 128U, 0U, 64U, bad_ids).status ==
          WideMoeStatus::expert_id_out_of_range);

    // Integer overflow guard on rows * top_k.
    const std::uint32_t huge = std::numeric_limits<std::uint32_t>::max();
    CHECK(build_wide_moe_plan(huge, 2U, 128U, ok_ids).status == WideMoeStatus::overflow);

    // Invalid tile_rows / top_k == 0 / invalid shard range return 0.
    CHECK(count_expert_reads_if_tiled(1U, 4U, 128U, ok_ids, 0U) == 0U);
    CHECK(count_expert_reads_if_tiled(1U, 4U, 0U, ok_ids, 8U) == 0U);
    CHECK(count_expert_reads_if_tiled(1U, 4U, 128U, bad_ids, 8U) == 0U);
    CHECK(count_expert_reads_if_tiled(1U, 0U, 128U, ok_ids, 8U) == 0U);
    CHECK(count_expert_reads_if_tiled(1U, 4U, 128U, ok_ids, 8U, 64U, 32U) == 0U);
    CHECK(count_expert_reads_if_tiled(1U, 4U, 128U, ok_ids, 8U, 0U, 129U) == 0U);
}

}  // namespace

int main() {
    test_model_matrix();
    test_skewed_and_duplicates();
    test_tiled_reads_strictly_greater_than_union();
    test_empty_and_zero_alloc_reuse();
    test_invalid_inputs();
    std::printf("PASS: moe_core_wide_plan_tests\n");
    return 0;
}
