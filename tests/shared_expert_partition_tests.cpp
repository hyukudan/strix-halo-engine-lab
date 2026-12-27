// Host unit tests for shared-expert TP-sharding vs full-replication planning
// (include/strix/moe/shared_expert_partition.hpp).

#include "strix/moe/shared_expert_partition.hpp"

#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace moe = strix::moe;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, std::uint64_t a = 0U, std::uint64_t b = 0U) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s (a=%llu, b=%llu)\n",
                     msg, static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
        ++g_failures;
    }
}

void test_partition_geometry() {
    // Single-rank (world == 1): always full hidden, zero offset, no AR needed.
    for (bool rep : {false, true}) {
        check(moe::shared_expert_partition_valid(7168U, 0U, 1U, rep), "world=1 valid");
        const auto p = moe::plan_shared_expert_partition(7168U, 0U, 1U, rep);
        check(p.is_replicated(), "world=1 placement is replicated");
        check(p.local_dim == 7168U && p.offset == 0U && !p.needs_allreduce, "world=1 full slice, no AR",
              p.local_dim, p.offset);
    }

    // World == 2, sharded TP (default opt-out of replication):
    {
        const auto r0 = moe::plan_shared_expert_partition(7168U, 0U, 2U, false);
        const auto r1 = moe::plan_shared_expert_partition(7168U, 1U, 2U, false);
        check(!r0.is_replicated() && !r1.is_replicated(), "TP2 sharded placement");
        check(r0.local_dim == 3584U && r0.offset == 0U && r0.needs_allreduce, "TP2 rank0 slice", r0.local_dim, r0.offset);
        check(r1.local_dim == 3584U && r1.offset == 3584U && r1.needs_allreduce, "TP2 rank1 slice", r1.local_dim, r1.offset);
        const auto w0 = moe::shared_expert_config_word(r0);
        const auto w1 = moe::shared_expert_config_word(r1);
        check(moe::shared_expert_config_matches(w0, w1), "TP2 sharded config words match across ranks", w0, w1);
        check(moe::shared_expert_placement_from_config_word(w0) == moe::SharedExpertPlacement::sharded_tp,
              "TP2 sharded placement decode");
    }

    // World == 2, replicated shared expert:
    {
        const auto r0 = moe::plan_shared_expert_partition(7168U, 0U, 2U, true);
        const auto r1 = moe::plan_shared_expert_partition(7168U, 1U, 2U, true);
        check(r0.is_replicated() && r1.is_replicated(), "TP2 replicated placement");
        check(r0.local_dim == 7168U && r0.offset == 0U && !r0.needs_allreduce, "TP2 rep rank0 full, no AR",
              r0.local_dim, r0.offset);
        check(r1.local_dim == 7168U && r1.offset == 0U && !r1.needs_allreduce, "TP2 rep rank1 full, no AR",
              r1.local_dim, r1.offset);
        const auto w0 = moe::shared_expert_config_word(r0);
        const auto w1 = moe::shared_expert_config_word(r1);
        check(moe::shared_expert_config_matches(w0, w1), "TP2 replicated config words match across ranks", w0, w1);
        check(moe::shared_expert_placement_from_config_word(w0) == moe::SharedExpertPlacement::replicated,
              "TP2 replicated placement decode");

        // Mismatched rank0=replicated vs rank1=sharded_tp must be caught cleanly.
        const auto r1_sharded = moe::plan_shared_expert_partition(7168U, 1U, 2U, false);
        const auto w1_sh = moe::shared_expert_config_word(r1_sharded);
        check(!moe::shared_expert_config_matches(w0, w1_sh), "mismatched placement detected", w0, w1_sh);
    }

    // Validation edge cases:
    check(!moe::shared_expert_partition_valid(7168U, 0U, 0U, false), "world=0 invalid");
    check(!moe::shared_expert_partition_valid(7168U, 2U, 2U, false), "rank>=world invalid");
    check(!moe::shared_expert_partition_valid(7169U, 0U, 2U, false), "indivisible sharded invalid");
    check(moe::shared_expert_partition_valid(7169U, 0U, 2U, true), "indivisible replicated valid");
}

void test_replication_budget() {
    // 2-matrix shared expert [7168, 5632] + [5632, 7168] across 36 layers, world=2:
    // Extra elements per layer = 7168 * 5632 = 40,370,176.
    // IU4 g64 SoA (34 bytes per 64 elems): 21,446,656 B/layer -> 772,079,616 B total (36 layers).
    const auto b_iu4 = moe::estimate_shared_expert_replication_budget(7168U, 5632U, 36U, 2U, 2U, 64U, 34U);
    check(b_iu4.extra_elements_per_layer == 40370176ULL, "IU4 extra elems/layer", b_iu4.extra_elements_per_layer, 40370176ULL);
    check(b_iu4.extra_bytes_per_layer == 21446656ULL, "IU4 extra bytes/layer", b_iu4.extra_bytes_per_layer, 21446656ULL);
    check(b_iu4.total_extra_bytes == 772079616ULL, "IU4 total extra bytes (36 layers)", b_iu4.total_extra_bytes, 772079616ULL);
    check(b_iu4.decode_wire_elems_saved_per_tok == 202752ULL, "decode wire elems saved/tok",
          b_iu4.decode_wire_elems_saved_per_tok, 202752ULL);
    check(b_iu4.decode_wire_elems_saved_per_tok * 2ULL == 405504ULL, "BF16 decode wire bytes saved/tok",
          b_iu4.decode_wire_elems_saved_per_tok * 2ULL, 405504ULL);
    check(b_iu4.prefill_allreduces_eliminated == 36U, "prefill ARs eliminated", b_iu4.prefill_allreduces_eliminated, 36U);

    // Q8_0 g32 SoA (34 bytes per 32 elems): 42,893,312 B/layer -> 1,544,159,232 B total (36 layers).
    const auto b_q8 = moe::estimate_shared_expert_replication_budget(7168U, 5632U, 36U, 2U, 2U, 32U, 34U);
    check(b_q8.total_extra_bytes == 1544159232ULL, "Q8_0 total extra bytes (36 layers)", b_q8.total_extra_bytes, 1544159232ULL);

    // BF16 (2 bytes per elem): 80,740,352 B/layer -> 2,906,652,672 B total (36 layers).
    const auto b_bf16 = moe::estimate_shared_expert_replication_budget(7168U, 5632U, 36U, 2U, 2U, 1U, 2U);
    check(b_bf16.total_extra_bytes == 2906652672ULL, "BF16 total extra bytes (36 layers)", b_bf16.total_extra_bytes, 2906652672ULL);

    // World == 1: zero extra cost, zero wire saved.
    const auto b_w1 = moe::estimate_shared_expert_replication_budget(7168U, 5632U, 36U, 1U, 2U, 64U, 34U);
    check(b_w1.total_extra_bytes == 0ULL && b_w1.prefill_allreduces_eliminated == 0U, "world=1 zero budget");
}

}  // namespace

int main() {
    test_partition_geometry();
    test_replication_budget();
    if (g_failures != 0) {
        std::fprintf(stderr, "shared_expert_partition_tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("shared_expert_partition_tests: ok");
    return 0;
}
