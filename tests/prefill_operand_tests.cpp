// Host unit tests for engine-neutral tall-prefill operand policy (include/strix/exec/prefill_operand.hpp).
#include "strix/exec/prefill_operand.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>

namespace {

using namespace strix::exec;

int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

struct FakeEnv {
    std::map<std::string, std::string> vars;
    const char* operator()(const char* name) const noexcept {
        if (name == nullptr) return nullptr;
        const auto it = vars.find(name);
        return it == vars.end() ? nullptr : it->second.c_str();
    }
};

void test_tier_parsing() {
    CHECK(parse_prefill_tier("exact") == PrefillTier::exact);
    CHECK(parse_prefill_tier("default") == PrefillTier::exact);
    CHECK(parse_prefill_tier("baseline") == PrefillTier::exact);
    CHECK(parse_prefill_tier("fast") == PrefillTier::fast);
    CHECK(parse_prefill_tier("turbo") == PrefillTier::turbo);
    CHECK(!parse_prefill_tier("unknown").has_value());
    CHECK(!parse_prefill_tier("").has_value());

    CHECK(prefill_tier_name(PrefillTier::exact) == "exact");
    CHECK(prefill_tier_name(PrefillTier::fast) == "fast");
    CHECK(prefill_tier_name(PrefillTier::turbo) == "turbo");

    CHECK(!prefill_tier_admits_bit_changing(PrefillTier::exact));
    CHECK(prefill_tier_admits_bit_changing(PrefillTier::fast));
    CHECK(prefill_tier_admits_bit_changing(PrefillTier::turbo));

    bool threw = false;
    try {
        (void)parse_prefill_tier_or_throw("invalid_tier");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

void test_exact_rejects_imma_by_default() {
    const auto policy = resolve_prefill_operand_policy(PrefillTier::exact);
    CHECK(policy.tier == PrefillTier::exact);
    CHECK(!policy.imma_enabled);
    CHECK(!policy.q8_imma_enabled);
    CHECK(!policy.imma_forced);
    CHECK(!policy.q8_imma_forced);
    CHECK(policy.min_rows == kPrefillImmaMinRows);
    CHECK(!prefill_operand_needs_scratch(policy, 2048U));

    for (const std::uint32_t R : {1U, 8U, 64U, 127U, 128U, 512U, 2048U}) {
        const auto dec = admit_prefill_operands(policy, PrefillPassContext{R, /*speculative=*/false, /*cohort=*/false});
        CHECK(dec.tall_prefill == (R >= 128U));
        CHECK(!dec.int4_moe_imma);
        CHECK(!dec.q8_a8_imma);
        CHECK(!dec.flash_mla_prefill);
        CHECK(!dec.big_router_gemm);
    }
}

void test_fast_and_turbo_admit_tall_prefill_only() {
    for (const PrefillTier tier : {PrefillTier::fast, PrefillTier::turbo}) {
        const auto policy = resolve_prefill_operand_policy(tier);
        CHECK(policy.tier == tier);
        CHECK(policy.imma_enabled);
        CHECK(policy.q8_imma_enabled);
        CHECK(!policy.imma_forced);
        CHECK(!policy.q8_imma_forced);
        CHECK(!prefill_operand_needs_scratch(policy, 127U));
        CHECK(prefill_operand_needs_scratch(policy, 128U));
        CHECK(prefill_operand_needs_scratch(policy, 2048U));

        // Short prefill (R < 128) must NOT admit IMMA.
        for (const std::uint32_t R : {0U, 1U, 2U, 8U, 16U, 64U, 127U}) {
            const auto dec = admit_prefill_operands(policy, PrefillPassContext{R, false, false});
            CHECK(!dec.tall_prefill);
            CHECK(!dec.int4_moe_imma);
            CHECK(!dec.q8_a8_imma);
            CHECK(!dec.flash_mla_prefill);
            CHECK(!dec.big_router_gemm);
        }

        // Tall non-speculative, non-cohort prefill (R >= 128) admits IMMA.
        for (const std::uint32_t R : {128U, 256U, 1024U, 2048U}) {
            const auto dec = admit_prefill_operands(policy, PrefillPassContext{R, false, false});
            CHECK(dec.tall_prefill);
            CHECK(dec.int4_moe_imma);
            CHECK(dec.q8_a8_imma);
            CHECK(dec.flash_mla_prefill);
            CHECK(dec.big_router_gemm);
        }

        // Speculative verify passes NEVER admit IMMA even when rows >= 128.
        for (const std::uint32_t R : {1U, 8U, 128U, 256U}) {
            const auto dec = admit_prefill_operands(policy, PrefillPassContext{R, /*speculative=*/true, false});
            CHECK(!dec.tall_prefill);
            CHECK(!dec.int4_moe_imma);
            CHECK(!dec.q8_a8_imma);
            CHECK(!dec.flash_mla_prefill);
            CHECK(!dec.big_router_gemm);
        }
    }
}

void test_cohorts_never_get_bm64_imma() {
    FakeEnv forced_env;
    forced_env.vars["STRIX_PREFILL_IMMA"] = "1";
    forced_env.vars["STRIX_PREFILL_Q8_IMMA"] = "1";
    forced_env.vars["STRIX_PREFILL_IMMA_MIN_ROWS"] = "9";

    for (const PrefillTier tier : {PrefillTier::exact, PrefillTier::fast, PrefillTier::turbo}) {
        const auto policy = resolve_prefill_operand_policy_with_lookup(tier, forced_env);
        CHECK(policy.imma_enabled);
        CHECK(policy.q8_imma_enabled);
        CHECK(policy.min_rows == 9U);

        for (const std::uint32_t N : {1U, 4U, 16U, 32U, 64U, 128U, 256U}) {
            const auto dec = admit_prefill_operands(policy, PrefillPassContext{N, /*speculative=*/false, /*cohort=*/true});
            CHECK(!dec.tall_prefill);
            CHECK(!dec.int4_moe_imma);
            CHECK(!dec.q8_a8_imma);
            CHECK(!dec.flash_mla_prefill);
            CHECK(!dec.big_router_gemm);
        }
    }
}

void test_env_overrides() {
    PrefillEnvNames hy4_names{};
    hy4_names.legacy_imma = "STRIX_HY4_PREFILL_IMMA";
    hy4_names.legacy_q8_imma = "STRIX_HY4_PREFILL_Q8_IMMA";

    // 1. EXACT + unset env -> strictly OFF.
    {
        FakeEnv env;
        const auto p = resolve_prefill_operand_policy_with_lookup(PrefillTier::exact, env, hy4_names);
        CHECK(!p.imma_enabled);
        CHECK(!p.q8_imma_enabled);
        CHECK(!p.imma_forced);
    }

    // 2. EXACT + engine-neutral STRIX_PREFILL_IMMA=1 -> forced ON (both MoE + Q8 IMMA).
    {
        FakeEnv env;
        env.vars["STRIX_PREFILL_IMMA"] = "1";
        const auto p = resolve_prefill_operand_policy_with_lookup(PrefillTier::exact, env, hy4_names);
        CHECK(p.imma_enabled);
        CHECK(p.q8_imma_enabled);
        CHECK(p.imma_forced);
        CHECK(prefill_operand_needs_scratch(p, 128U));
        const auto d_tall = admit_prefill_operands(p, PrefillPassContext{128U, false, false});
        CHECK(d_tall.int4_moe_imma && d_tall.q8_a8_imma && d_tall.flash_mla_prefill && d_tall.big_router_gemm);
        const auto d_short = admit_prefill_operands(p, PrefillPassContext{64U, false, false});
        CHECK(!d_short.int4_moe_imma && !d_short.q8_a8_imma);
    }

    // 3. EXACT + legacy STRIX_HY4_PREFILL_IMMA=1 -> preserved override.
    {
        FakeEnv env;
        env.vars["STRIX_HY4_PREFILL_IMMA"] = "1";
        const auto p = resolve_prefill_operand_policy_with_lookup(PrefillTier::exact, env, hy4_names);
        CHECK(p.imma_enabled);
        CHECK(p.q8_imma_enabled);
        CHECK(p.imma_forced);
    }

    // 4. EXACT + STRIX_HY4_PREFILL_IMMA=1 + STRIX_HY4_PREFILL_Q8_IMMA=0 -> MoE IMMA on, Q8 IMMA off.
    {
        FakeEnv env;
        env.vars["STRIX_HY4_PREFILL_IMMA"] = "1";
        env.vars["STRIX_HY4_PREFILL_Q8_IMMA"] = "0";
        const auto p = resolve_prefill_operand_policy_with_lookup(PrefillTier::exact, env, hy4_names);
        CHECK(p.imma_enabled);
        CHECK(!p.q8_imma_enabled);
        const auto d = admit_prefill_operands(p, PrefillPassContext{256U, false, false});
        CHECK(d.int4_moe_imma);
        CHECK(!d.q8_a8_imma);
    }

    // 5. FAST + STRIX_HY4_PREFILL_IMMA=0 -> master rollback disables both MoE and Q8 IMMA.
    {
        FakeEnv env;
        env.vars["STRIX_HY4_PREFILL_IMMA"] = "0";
        const auto p = resolve_prefill_operand_policy_with_lookup(PrefillTier::fast, env, hy4_names);
        CHECK(!p.imma_enabled);
        CHECK(!p.q8_imma_enabled);
        CHECK(!prefill_operand_needs_scratch(p, 2048U));
    }

    // 6. TURBO + STRIX_PREFILL_Q8_IMMA=0 -> MoE IMMA stays on, Q8 IMMA off.
    {
        FakeEnv env;
        env.vars["STRIX_PREFILL_Q8_IMMA"] = "0";
        const auto p = resolve_prefill_operand_policy_with_lookup(PrefillTier::turbo, env, hy4_names);
        CHECK(p.imma_enabled);
        CHECK(!p.q8_imma_enabled);
    }

    // 7. Precedence: engine-neutral STRIX_PREFILL_IMMA overrides legacy STRIX_HY4_PREFILL_IMMA.
    {
        FakeEnv env;
        env.vars["STRIX_PREFILL_IMMA"] = "0";
        env.vars["STRIX_HY4_PREFILL_IMMA"] = "1";
        const auto p = resolve_prefill_operand_policy_with_lookup(PrefillTier::fast, env, hy4_names);
        CHECK(!p.imma_enabled);
        CHECK(!p.q8_imma_enabled);
    }

    // 8. Custom min_rows threshold via STRIX_PREFILL_IMMA_MIN_ROWS.
    {
        FakeEnv env;
        env.vars["STRIX_PREFILL_IMMA_MIN_ROWS"] = "256";
        const auto p = resolve_prefill_operand_policy_with_lookup(PrefillTier::fast, env, hy4_names);
        CHECK(p.min_rows == 256U);
        CHECK(!admit_prefill_operands(p, PrefillPassContext{128U, false, false}).int4_moe_imma);
        CHECK(admit_prefill_operands(p, PrefillPassContext{256U, false, false}).int4_moe_imma);
    }

    // 9. Invalid env values throw std::invalid_argument (never silently fallback).
    {
        FakeEnv bad_bool;
        bad_bool.vars["STRIX_PREFILL_IMMA"] = "maybe";
        bool threw = false;
        try {
            (void)resolve_prefill_operand_policy_with_lookup(PrefillTier::exact, bad_bool, hy4_names);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        FakeEnv bad_rows;
        bad_rows.vars["STRIX_PREFILL_IMMA_MIN_ROWS"] = "0";
        bool threw = false;
        try {
            (void)resolve_prefill_operand_policy_with_lookup(PrefillTier::fast, bad_rows, hy4_names);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_scratch_and_dispatch_helpers() {
    // Hy4 MoE alias math: R=2048, top_k=16, intermediate=2048 inside FP32 act_scratch (R * K * I * 4).
    const std::uint32_t R = 2048U, K = 16U, I = 2048U;
    const std::size_t fp32_act_bytes = std::size_t{R} * K * I * sizeof(float);
    const auto alias = plan_moe_a8_scratch_alias(R, K, I);
    CHECK(alias.valid);
    CHECK(alias.codes_offset == 0U);
    CHECK((alias.deltas_offset % kPrefillA8ScratchAlign) == 0U);
    CHECK((alias.sums_offset % kPrefillA8ScratchAlign) == 0U);
    CHECK(alias.deltas_offset >= std::size_t{R} * K * I);
    CHECK(alias.sums_offset >= alias.deltas_offset + std::size_t{R} * K * (I / 32U) * sizeof(float));
    CHECK(alias.total_bytes >= alias.sums_offset + std::size_t{R} * K * (I / 32U) * sizeof(std::int32_t));
    CHECK(alias.fits(fp32_act_bytes));
    CHECK(!alias.fits(alias.total_bytes - 1U));

    // Invalid intermediate (not multiple of 32) rejected cleanly.
    CHECK(!plan_moe_a8_scratch_alias(128U, 16U, 30U).valid);
    CHECK(!plan_moe_a8_scratch_alias(0U, 16U, 2048U).valid);

    // Prefill IMMA scratch sizing with and without Q8 tiled repack buffer.
    const auto sp_full = plan_prefill_imma_scratch(2048U, 4096U, 4096U * 2048U, /*include_q8_tiled=*/true);
    CHECK(sp_full.a8_max_elems == 2048ULL * 4096ULL);
    CHECK(sp_full.a8_groups == sp_full.a8_max_elems / 32U);
    CHECK(sp_full.q8_tiled_elems == 4096ULL * 2048ULL);
    CHECK(sp_full.q8_tiled_groups == sp_full.q8_tiled_elems / 32U);

    const auto sp_no_q8 = plan_prefill_imma_scratch(2048U, 4096U, 4096U * 2048U, /*include_q8_tiled=*/false);
    CHECK(sp_no_q8.a8_max_elems == sp_full.a8_max_elems);
    CHECK(sp_no_q8.q8_tiled_elems == 0U);
    CHECK(sp_no_q8.total_bytes < sp_full.total_bytes);

    // MoE IMMA admission & fallback when scratch doesn't fit.
    const auto fast_dec = admit_prefill_operands(
        resolve_prefill_operand_policy(PrefillTier::fast), PrefillPassContext{128U, false, false});
    MoeA8ScratchAliasLayout out_layout{};
    CHECK(admit_int4_g128_moe_imma(fast_dec, 128U, 512U, 16U, 2048U, sp_full.a8_max_elems, fp32_act_bytes, &out_layout));
    CHECK(out_layout.valid);
    CHECK(!admit_int4_g128_moe_imma(fast_dec, 128U, 512U, 16U, 2048U, sp_full.a8_max_elems, 1024U, &out_layout));

    // Q8_0 x A8 IMMA linear/grouped admission and raw vs tiled dispatch selection.
    CHECK(admit_q8_a8_imma_linear(fast_dec, 128U, 4096U, 2048U, sp_full.a8_max_elems, sp_full.q8_tiled_elems));
    CHECK(!admit_q8_a8_imma_linear(fast_dec, 128U, 4096U, 2040U, sp_full.a8_max_elems, sp_full.q8_tiled_elems));
    CHECK(admit_q8_a8_imma_grouped(fast_dec, 128U, 32U, 192U, 512U, sp_full.a8_max_elems, sp_full.q8_tiled_elems));

    CHECK(select_q8_a8_imma_dispatch(4096U, 2048U, 2048U, 0x1000U, 0x2000U) == Q8A8ImmaDispatch::raw_gemm64);
    CHECK(select_q8_a8_imma_dispatch(192U, 32U * 512U, 512U, 0x1000U, 0x2000U) == Q8A8ImmaDispatch::raw_gemm64);
    // width=96 is multiple of 32 but not 64 -> falls back to tiled_repack.
    CHECK(select_q8_a8_imma_dispatch(96U, 128U, 128U, 0x1000U, 0x2000U) == Q8A8ImmaDispatch::tiled_repack);
    // Unaligned codes pointer -> falls back to tiled_repack.
    CHECK(select_q8_a8_imma_dispatch(4096U, 2048U, 2048U, 0x1000U, 0x2004U) == Q8A8ImmaDispatch::tiled_repack);
    // Invalid width (not multiple of 32) -> none.
    CHECK(select_q8_a8_imma_dispatch(48U, 128U, 128U, 0x1000U, 0x2000U) == Q8A8ImmaDispatch::none);
}

}  // namespace

int main() {
    test_tier_parsing();
    test_exact_rejects_imma_by_default();
    test_fast_and_turbo_admit_tall_prefill_only();
    test_cohorts_never_get_bm64_imma();
    test_env_overrides();
    test_scratch_and_dispatch_helpers();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS prefill_operand_tests\n");
    return 0;
}
