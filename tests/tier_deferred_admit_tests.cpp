#include "strix/tier/deferred_admit.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mock_new_ts {

struct Ctx {
    int set_calls = 0;
    int last_enable = -1;
    int set_status = 0;
    int commit_calls = 0;
    int commit_status = 0;
    std::vector<strix::tier::DeferredUnit> last_committed;
    std::vector<std::vector<strix::tier::DeferredUnit>> commit_history;
};

inline int ts_dg_set_deferred_admit(Ctx* ctx, int enable) {
    ++ctx->set_calls;
    ctx->last_enable = enable;
    return ctx->set_status;
}

inline int ts_dg_commit_admit(Ctx* ctx, const strix::tier::DeferredUnit* units, unsigned n) {
    ++ctx->commit_calls;
    ctx->last_committed.clear();
    if (units && n > 0U) {
        ctx->last_committed.assign(units, units + n);
    }
    ctx->commit_history.push_back(ctx->last_committed);
    return ctx->commit_status;
}

}  // namespace mock_new_ts

namespace mock_old_ts {

// Represents an older TierStream installation without ts_dg_set_deferred_admit
// or ts_dg_commit_admit declarations.
struct LegacyCtx {
    int sentinel = 42;
};

}  // namespace mock_old_ts

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

void test_accepted_dedup_and_rejected_exclusion() {
    mock_new_ts::Ctx ctx;
    strix::tier::DeferredAdmitTracker tracker(true);

    // 4-row speculative pass: row 0 (anchor), rows 1..3 (drafted).
    require(tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 4U),
            "begin_pass should activate for R=4");
    require(ctx.set_calls == 1 && ctx.last_enable == 1, "ts_dg_set_deferred_admit(1) called once");

    // Layer 0 (top_k = 3), experts 0..15; experts {1, 5} are already resident.
    // Row 0 (accepted): {1 (hit), 2 (miss), 7 (miss)}
    // Row 1 (accepted): {2 (miss, dup of row 0), 9 (miss), 5 (hit)}
    // Row 2 (rejected): {7 (miss, shared with row 0), 11 (miss, rejected-only), 12 (miss, rejected-only)}
    // Row 3 (rejected): {13 (miss, rejected-only), 9 (miss, shared with row 1), 1 (hit)}
    const std::uint32_t l0_ids[] = {
        1, 2, 7,
        2, 9, 5,
        7, 11, 12,
        13, 9, 1,
    };
    tracker.record_layer_routes(0, l0_ids, 4U, 3U, 0U, 16U, [](std::uint32_t u) {
        return u == 1U || u == 5U;
    });

    // Layer 2 (top_k = 2), experts 0..15; none resident.
    // Row 0 (accepted): {4, 4} (duplicate within same row)
    // Row 1 (accepted): {3, 4}
    // Row 2 (rejected): {14, 15} (rejected-only)
    // Row 3 (rejected): {4, 15}
    const std::uint32_t l2_ids[] = {
        4, 4,
        3, 4,
        14, 15,
        4, 15,
    };
    tracker.record_layer_routes(2, l2_ids, 4U, 2U, 0U, 16U, [](std::uint32_t) { return false; });

    // Suppose verification accepted 2 rows (rows 0 and 1); rows 2 and 3 rejected.
    require(tracker.commit_accepted<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 2U),
            "commit_accepted should succeed");
    require(ctx.commit_calls == 1, "ts_dg_commit_admit called exactly once");

    // Expected sorted, deduplicated cold units from rows [0, 2):
    // Layer 0: {2, 7, 9} (1 and 5 were resident hits; 11, 12, 13 were rejected-only; 7 & 9 shared with rejected rows ARE kept)
    // Layer 2: {3, 4} (14, 15 were rejected-only)
    const std::vector<strix::tier::DeferredUnit> expected = {
        {0, 2}, {0, 7}, {0, 9},
        {2, 3}, {2, 4},
    };
    require(ctx.last_committed == expected, "committed units must match deduplicated accepted-only cold misses");
    require(!tracker.active(), "tracker inactive after commit");
    require(tracker.stats().passes_started == 1U, "passes_started == 1");
    require(tracker.stats().passes_committed == 1U, "passes_committed == 1");
    require(tracker.stats().units_committed == 5U, "units_committed == 5");
    require(tracker.stats().units_rejected_only == 5U, "units_rejected_only == 5 ({0,11},{0,12},{0,13},{2,14},{2,15})");
}

void test_ep2_rank_local_slicing() {
    mock_new_ts::Ctx ctx;
    strix::tier::DeferredAdmitTracker tracker(true);

    require(tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 3U), "begin_pass R=3");

    // Rank 1 owns global experts [192, 384) -> local [0, 192).
    // Row 0 (accepted): global {10 (rank 0, ignore), 195 (local 3, miss), 200 (local 8, hit)}
    // Row 1 (rejected): global {195 (local 3, shared), 210 (local 18, rejected-only), 50 (rank 0)}
    // Row 2 (rejected): global {383 (local 191, rejected-only), 0, 1}
    const std::uint32_t ids[] = {
        10, 195, 200,
        195, 210, 50,
        383, 0, 1,
    };
    tracker.record_layer_routes(5, ids, 3U, 3U, 192U, 192U, [](std::uint32_t local_u) {
        return local_u == 8U;
    });

    require(tracker.commit_accepted<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 1U), "commit R_acc=1");
    const std::vector<strix::tier::DeferredUnit> expected = {{5, 3}};
    require(ctx.last_committed == expected, "EP2 rank-local slice should commit only local unit 3");
}

void test_disabled_flag_makes_zero_calls() {
    mock_new_ts::Ctx ctx;
    strix::tier::DeferredAdmitTracker tracker(false);

    require(!tracker.enabled(), "tracker should be disabled");
    require(!tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 4U),
            "begin_pass must return false when disabled");
    tracker.record_miss(0U, 0, 7);
    require(!tracker.commit_accepted<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 2U),
            "commit_accepted must return false when disabled");
    tracker.discard<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx);
    tracker.disable(&ctx);

    require(ctx.set_calls == 0, "disabled tracker must make 0 ts_dg_set_deferred_admit calls");
    require(ctx.commit_calls == 0, "disabled tracker must make 0 ts_dg_commit_admit calls");
}

void test_legacy_tierstream_noop() {
    static_assert(!strix::tier::detail::has_ts_deferred_admit_set<mock_old_ts::LegacyCtx>(),
                  "LegacyCtx must not satisfy has_ts_deferred_admit_set");
    static_assert(!strix::tier::detail::has_ts_deferred_admit_commit<mock_old_ts::LegacyCtx, strix::tier::DeferredUnit>(),
                  "LegacyCtx must not satisfy has_ts_deferred_admit_commit");

    mock_old_ts::LegacyCtx legacy;
    strix::tier::DeferredAdmitTracker tracker(true);

    require(!tracker.begin_pass<mock_old_ts::LegacyCtx, strix::tier::DeferredUnit>(&legacy, 4U),
            "legacy TierStream must safely return false on begin_pass");
    tracker.record_miss(0U, 1, 2);
    require(!tracker.commit_accepted<mock_old_ts::LegacyCtx, strix::tier::DeferredUnit>(&legacy, 2U),
            "legacy TierStream must safely return false on commit_accepted");
    tracker.discard<mock_old_ts::LegacyCtx, strix::tier::DeferredUnit>(&legacy);
    tracker.disable(&legacy);
    require(legacy.sentinel == 42, "legacy context untouched");
}

void test_single_row_and_capacity_refusal_and_discard() {
    mock_new_ts::Ctx ctx;
    strix::tier::DeferredAdmitTracker tracker(true);

    // Speculative pass activates deferred mode.
    require(tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 4U), "begin R=4");
    require(ctx.set_calls == 1 && ctx.last_enable == 1, "deferred enabled");
    tracker.record_miss(0U, 0, 10);
    tracker.record_miss(0U, 0, 11);
    tracker.record_miss(0U, 0, 12);
    // Bounded commit (max_units = 2).
    require(tracker.commit_accepted<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 1U, 2U), "bounded commit");
    require(ctx.last_committed.size() == 2U && ctx.last_committed[0].unit == 10 && ctx.last_committed[1].unit == 11,
            "max_units should bound committed payload");

    // Next pass is R=1 (non-speculative): should disable deferred mode and not activate.
    require(!tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 1U), "R=1 should not activate");
    require(ctx.set_calls == 2 && ctx.last_enable == 0, "R=1 should disable deferred mode");
    require(!tracker.is_context_deferred(), "context no longer deferred");

    // Discard path sends empty commit (n=0).
    require(tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 3U), "begin R=3");
    tracker.record_miss(0U, 1, 5);
    tracker.discard<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx);
    require(ctx.commit_calls == 2 && ctx.last_committed.empty(), "discard must send empty commit");
    require(tracker.stats().passes_discarded == 1U, "passes_discarded == 1");

    // Capacity refusal on ts_dg_set_deferred_admit(1).
    tracker.disable(&ctx);
    ctx.set_status = -5;  // simulated SS_E_CAPACITY
    const int commits_before = ctx.commit_calls;
    require(!tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 4U),
            "capacity refusal must fail safely");
    require(!tracker.commit_accepted<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 2U),
            "no commit after capacity refusal");
    require(ctx.commit_calls == commits_before, "zero commit calls after capacity refusal");
}

void test_multi_slot_mask_and_r16() {
    mock_new_ts::Ctx ctx;
    strix::tier::DeferredAdmitTracker tracker(true);

    // 16-row multi-slot pass: slot 0 owns rows [0..8), keeps [0..3); slot 1 owns rows [8..16), keeps [8..12).
    require(tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 16U), "begin R=16");
    tracker.record_miss(0U, 0, 10);
    tracker.record_miss(2U, 0, 11);
    tracker.record_miss(4U, 0, 12);   // rejected in slot 0
    tracker.record_miss(8U, 1, 20);
    tracker.record_miss(11U, 1, 21);
    tracker.record_miss(15U, 1, 22);  // rejected in slot 1

    const std::uint64_t mask = ((1ULL << 3U) - 1ULL) | (((1ULL << 4U) - 1ULL) << 8U);
    require(tracker.commit_accepted_mask<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, mask), "commit mask R=16");
    require(ctx.last_committed.size() == 4U, "only 4 accepted units committed");
    require(ctx.last_committed[0] == (strix::tier::DeferredUnit{0, 10}), "slot0 row0");
    require(ctx.last_committed[1] == (strix::tier::DeferredUnit{0, 11}), "slot0 row2");
    require(ctx.last_committed[2] == (strix::tier::DeferredUnit{1, 20}), "slot1 row8");
    require(ctx.last_committed[3] == (strix::tier::DeferredUnit{1, 21}), "slot1 row11");
    require(tracker.stats().units_committed == 4U, "stats units_committed == 4");
    require(tracker.stats().units_rejected_only == 2U, "stats units_rejected_only == 2");
}

void test_env_flag_gating() {
    set_env_var("STRIX_SPEC_DEFERRED_ADMIT", nullptr);
    require(strix::tier::spec_deferred_admit_enabled(), "unset env must default ON");
    set_env_var("STRIX_SPEC_DEFERRED_ADMIT", "0");
    require(!strix::tier::spec_deferred_admit_enabled(), "0 must be OFF");
    set_env_var("STRIX_SPEC_DEFERRED_ADMIT", "1");
    require(strix::tier::spec_deferred_admit_enabled(), "1 must be ON");
    set_env_var("STRIX_SPEC_DEFERRED_ADMIT", "0");
}

void test_explicit_disable_overrides_env_on() {
    // Regression guard for per-layer GatedBank callers (e.g. NemoChonk-422B
    // SpecDeferredAdmit): passing enable=false must suppress all deferred-admit
    // TierStream calls even when STRIX_SPEC_DEFERRED_ADMIT=1 is set globally.
    set_env_var("STRIX_SPEC_DEFERRED_ADMIT", "1");
    require(strix::tier::spec_deferred_admit_enabled(), "env should be ON");

    mock_new_ts::Ctx ctx;
    strix::tier::DeferredAdmitTracker tracker(false);
    require(!tracker.enabled(), "explicit disable must override env");
    require(!tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 3U),
            "begin_pass must stay inactive when explicitly disabled");
    tracker.record_miss(0U, 0, 4);
    require(!tracker.commit_accepted<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 2U),
            "commit_accepted must return false when explicitly disabled");
    tracker.discard<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx);
    tracker.disable(&ctx);
    require(ctx.set_calls == 0 && ctx.commit_calls == 0,
            "explicitly disabled tracker must make 0 TierStream deferred-admit calls");

    set_env_var("STRIX_SPEC_DEFERRED_ADMIT", "0");
}

void test_non_speculative_multirow_disables_deferral() {
    mock_new_ts::Ctx ctx;
    strix::tier::DeferredAdmitTracker tracker(true);

    // Plain C=2 and C=8 non-speculative batches must not enable deferred admission.
    require(!tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 2U, false),
            "plain C=2 (speculative=false) must not activate deferred admission");
    require(!tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 8U, false),
            "plain C=8 (speculative=false) must not activate deferred admission");
    require(ctx.set_calls == 0 && !tracker.is_context_deferred(),
            "non-speculative multi-row batches must make 0 enable calls when inactive");

    // A speculative multi-row pass enables deferred admission.
    require(tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 4U, true),
            "speculative R=4 must activate deferred admission");
    require(ctx.set_calls == 1 && ctx.last_enable == 1 && tracker.is_context_deferred(),
            "context should now be deferred");
    tracker.discard<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx);

    // Switching back to a plain C=2 non-speculative batch must disable deferred admission.
    require(!tracker.begin_pass<mock_new_ts::Ctx, strix::tier::DeferredUnit>(&ctx, 2U, false),
            "plain C=2 after speculative pass must not activate deferred admission");
    require(ctx.set_calls == 2 && ctx.last_enable == 0 && !tracker.is_context_deferred(),
            "plain C=2 must disable deferred admission on the context");
}

#if __has_include(<tierstream/ts.h>)
void test_real_tierstream_header_detection() {
    // When built against TierStream main (fb820f8+), both C APIs are detected at compile time.
    static_assert(strix::tier::detail::has_ts_deferred_admit_set<ts_ctx>(),
                  "TierStream main ts_ctx must satisfy has_ts_deferred_admit_set");
    static_assert(strix::tier::detail::has_ts_deferred_admit_commit<ts_ctx, ts_dg_unit>(),
                  "TierStream main ts_ctx must satisfy has_ts_deferred_admit_commit");
}
#endif

}  // namespace

int main() {
    test_accepted_dedup_and_rejected_exclusion();
    test_ep2_rank_local_slicing();
    test_disabled_flag_makes_zero_calls();
    test_legacy_tierstream_noop();
    test_single_row_and_capacity_refusal_and_discard();
    test_multi_slot_mask_and_r16();
    test_env_flag_gating();
    test_explicit_disable_overrides_env_on();
    test_non_speculative_multirow_disables_deferral();
#if __has_include(<tierstream/ts.h>)
    test_real_tierstream_header_detection();
#endif
    std::cout << "tier_deferred_admit_tests: ALL PASSED\n";
    return 0;
}
