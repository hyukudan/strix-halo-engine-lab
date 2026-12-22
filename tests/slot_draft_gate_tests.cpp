#include "strix/serve/slot_draft_gate.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++g_failures;
    }
}

using strix::serve::CycleCost;
using strix::serve::SlotDraftGate;
using strix::serve::SlotDraftGateConfig;
using strix::serve::SlotDraftGateLiveCost;
using strix::serve::SlotDraftGatePrice;
using strix::serve::SlotDraftGateState;
using strix::serve::SlotDraftSource;
using strix::serve::resolve_slot_draft_gate_price;

SlotDraftGateConfig make_moe_config(bool source_aware) {
    SlotDraftGateConfig cfg{};
    cfg.enabled = true;
    cfg.source_aware = source_aware;
    cfg.min_lanes = 4U;
    cfg.warmup_samples = 3U;
    cfg.ewma_alpha = 0.20;
    cfg.reprobe_interval = 0U;
    cfg.reprobe_hit_interval = 4U;
    cfg.margin = 0.02;
    cfg.routed_experts = 384U;
    cfg.active_experts = 6U;
    cfg.dense_expert_ratio = 17.4;
    cfg.draft_fixed_expert_ratio = 1.5;
    cfg.draft_slot_expert_ratio = 0.5;
    return cfg;
}

std::vector<SlotDraftGateState*> ptrs_of(std::vector<SlotDraftGateState>& states) {
    std::vector<SlotDraftGateState*> out(states.size());
    for (std::size_t i = 0U; i < states.size(); ++i) out[i] = &states[i];
    return out;
}

void test_legacy_parity() {
    const auto cfg_legacy = make_moe_config(false);
    const auto cfg_source = make_moe_config(true);
    const CycleCost prior{};
    const SlotDraftGateLiveCost no_live{};
    const auto price8 = resolve_slot_draft_gate_price(cfg_legacy, 8U, prior, no_live, false);

    // Default expected_prefix_tokens is 0.0 (unset) -> exact legacy 1-token EWMA credit.
    {
        SlotDraftGateState st;
        check(st.expected_prefix_tokens == 0.0 && st.prefix_observations == 0U,
              "default SlotDraftGateState has unset expected_prefix_tokens");
        check(st.lookup.expected_prefix_tokens == 0.0 && st.device_draft.expected_prefix_tokens == 0.0,
              "default SlotDraftSourceStats has unset expected_prefix_tokens");
        st.ewma = 0.72;
        st.lookup.ewma = 0.88;
        st.device_draft.ewma = 0.31;
        check(st.expected_tokens(cfg_legacy) == 0.72, "legacy expected_tokens matches ewma when prefix unset");
        check(st.expected_tokens_for(SlotDraftSource::lookup, cfg_legacy) == 0.72,
              "non-source-aware expected_tokens_for matches legacy ewma");
        check(st.expected_tokens_for(SlotDraftSource::lookup, cfg_source) == 0.88 &&
                  st.expected_tokens_for(SlotDraftSource::device_draft, cfg_source) == 0.31,
              "source-aware expected_tokens_for matches per-source ewma when prefix unset");
    }

    // Legacy C8 mixed: 4 code (0.90) + 4 prose (0.45) -> exact 4 admitted, 4 gated.
    {
        SlotDraftGate gate;
        const std::vector<double> ewm{0.90, 0.45, 0.90, 0.45, 0.90, 0.45, 0.90, 0.45};
        std::vector<SlotDraftGateState> states(8U);
        for (std::size_t i = 0U; i < 8U; ++i) {
            states[i].ewma = ewm[i];
            states[i].observations = 10U;
        }
        std::vector<std::uint32_t> rooms(8U, 3U);
        std::vector<std::uint8_t> reprobes(8U, 0U);
        const auto res = gate.apply(cfg_legacy, 8U, rooms, ptrs_of(states), price8, reprobes);
        check(res.admitted == 4U && res.gated == 4U && res.reprobes == 0U,
              "legacy C8 mixed admits only the 4 high-acceptance slots");
        for (std::size_t i = 0U; i < 8U; ++i) {
            check(rooms[i] == (i % 2U == 0U ? 3U : 0U), "legacy C8 mixed preserves room depth on admitted slots");
        }
    }

    // Source-aware legacy fallback (expected_prefix_tokens unset) at C32.
    {
        SlotDraftGate gate;
        SlotDraftGatePrice price;
        price.plain_cost = 100.0;
        price.extra_row_cost = 2.0;
        price.draft_fixed_cost = 10.4;
        price.draft_slot_cost = 1.5;
        std::vector<SlotDraftGateState> states(32U);
        std::vector<SlotDraftSource> sources(32U);
        std::vector<std::uint32_t> rooms(32U, 1U);
        std::vector<std::uint8_t> reprobes(32U, 0U);
        for (std::size_t i = 0U; i < 32U; ++i) {
            const bool is_lookup = (i % 2U) == 0U;
            sources[i] = is_lookup ? SlotDraftSource::lookup : SlotDraftSource::device_draft;
            states[i].lookup.ewma = 0.75;
            states[i].lookup.observations = 10U;
            states[i].device_draft.ewma = 0.75;
            states[i].device_draft.observations = 10U;
        }
        const auto res = gate.apply(cfg_source, 32U, rooms, ptrs_of(states), price, reprobes, sources);
        check(res.admitted == 16U && res.gated == 16U,
              "source-aware legacy fallback admits 16 lookup lanes and gates 16 device_draft lanes");
    }
}

void test_prefix_ewma_helpers() {
    const auto cfg_legacy = make_moe_config(false);
    const auto cfg_source = make_moe_config(true);

    // observe_prefix tracks prefix_observations independently of warmup `observations`
    // and does not activate until prefix_observations >= max(1, cfg.warmup_samples).
    SlotDraftGateState st;
    st.observe(true, cfg_legacy);
    st.observe_prefix(3.5, cfg_legacy);
    check(st.observations == 1U && st.prefix_observations == 1U,
          "observe_prefix does not double-count warmup observations");
    check(!st.has_prefix_estimate(cfg_legacy) && st.expected_tokens(cfg_legacy) == 1.0,
          "single prefix sample does not override settled legacy ewma before warmup");
    st.observe_prefix(3.5, cfg_legacy);
    check(!st.has_prefix_estimate(cfg_legacy), "two prefix samples still below warmup_samples=3");
    st.observe_prefix(3.5, cfg_legacy);
    check(st.has_prefix_estimate(cfg_legacy) && std::fabs(st.expected_tokens(cfg_legacy) - 3.5) < 1e-12,
          "prefix estimate activates at warmup_samples=3");

    // Measured 0.0 (after warmup) MUST NOT fall back to a stale high legacy EWMA.
    SlotDraftGateState zero_st;
    zero_st.ewma = 0.90;
    zero_st.observations = 10U;
    for (int i = 0; i < 3; ++i) zero_st.observe_prefix(0.0, cfg_legacy);
    check(zero_st.has_prefix_estimate(cfg_legacy) && zero_st.expected_tokens(cfg_legacy) == 0.0,
          "measured 0.0 prefix overrides stale 0.90 legacy ewma");

    // Per-source observe_prefix isolates lookup and device_draft.
    SlotDraftGateState src_st;
    for (int i = 0; i < 8; ++i) {
        src_st.observe_prefix(3.5, cfg_source, SlotDraftSource::lookup);
        src_st.observe_prefix(0.3, cfg_source, SlotDraftSource::device_draft);
    }
    check(src_st.lookup.prefix_observations == 8U && src_st.device_draft.prefix_observations == 8U,
          "per-source prefix observations increment independently");
    check(std::fabs(src_st.expected_tokens_for(SlotDraftSource::lookup, cfg_source) - 3.5) < 1e-12 &&
              std::fabs(src_st.expected_tokens_for(SlotDraftSource::device_draft, cfg_source) - 0.3) < 1e-12,
          "per-source expected_tokens_for returns tracked EcoSpec prefix");

    // Non-finite samples (NaN/Inf) are IGNORED (do not halve 3.5 to 1.75 or increment count).
    SlotDraftGateState safe_st;
    safe_st.observe_prefix(3.5, cfg_source, SlotDraftSource::lookup);
    safe_st.observe_prefix(std::numeric_limits<double>::quiet_NaN(), cfg_source, SlotDraftSource::lookup);
    safe_st.observe_prefix(std::numeric_limits<double>::infinity(), cfg_source, SlotDraftSource::lookup);
    safe_st.observe_prefix(-std::numeric_limits<double>::infinity(), cfg_source, SlotDraftSource::lookup);
    check(safe_st.lookup.prefix_observations == 1U &&
              std::fabs(safe_st.lookup.expected_prefix_tokens - 3.5) < 1e-12,
          "non-finite samples are ignored without updating prefix EWMA or count");

    // Negative finite samples clamp to 0.0.
    safe_st.observe_prefix(-5.0, cfg_source, SlotDraftSource::lookup);
    check(safe_st.lookup.prefix_observations == 2U &&
              std::fabs(safe_st.lookup.expected_prefix_tokens - 1.75) < 1e-12,
          "negative finite prefix sample clamps to 0.0");

    // UINT32_MAX saturation safety (no wrap).
    SlotDraftGateState sat_st;
    sat_st.prefix_observations = std::numeric_limits<std::uint32_t>::max();
    sat_st.expected_prefix_tokens = 2.0;
    sat_st.observe_prefix(4.0, cfg_legacy);
    check(sat_st.prefix_observations == std::numeric_limits<std::uint32_t>::max() &&
              std::isfinite(sat_st.expected_prefix_tokens) && sat_st.expected_prefix_tokens > 2.0,
          "prefix_observations saturates cleanly at UINT32_MAX");

    // Invalid ewma_alpha falls back safely without producing NaN.
    SlotDraftGateConfig bad_alpha = cfg_legacy;
    bad_alpha.ewma_alpha = std::numeric_limits<double>::quiet_NaN();
    SlotDraftGateState alpha_st;
    alpha_st.observe_prefix(2.5, bad_alpha);
    check(std::isfinite(alpha_st.expected_prefix_tokens) && std::fabs(alpha_st.expected_prefix_tokens - 2.5) < 1e-12,
          "observe_prefix handles NaN ewma_alpha safely");
}

void test_credit_cap_and_multirow_cost() {
    const auto cfg_source = make_moe_config(true);
    const auto cfg_legacy = make_moe_config(false);
    SlotDraftGate gate;

    // 1. Credit MUST be capped at rooms[k]: a lane with expected_prefix_tokens = 3.5 and rooms[k] = 1
    //    can only earn 1.0 token, NOT 3.5!
    //    Here plain_rate = 8/100 = 0.08, required_rate = 0.08 * 1.02 = 0.0816.
    //    With extra_row_cost = 15.0:
    //      - If uncapped (3.5/15 = 0.233 > 0.0816), it would wrongly be admitted!
    //      - Properly capped (1.0/15 = 0.0667 < 0.0816), it MUST be gated!
    {
        SlotDraftGatePrice price;
        price.plain_cost = 100.0;
        price.extra_row_cost = 15.0;
        price.draft_fixed_cost = 0.0;
        price.draft_slot_cost = 0.0;
        std::vector<SlotDraftGateState> states(8U);
        std::vector<SlotDraftSource> sources(8U, SlotDraftSource::lookup);
        std::vector<std::uint32_t> rooms(8U, 1U);
        std::vector<std::uint8_t> reprobes(8U, 0U);
        for (auto& s : states) {
            s.lookup.observations = 10U;
            s.lookup.prefix_observations = 10U;
            s.lookup.expected_prefix_tokens = 3.5;
        }
        const auto res = gate.apply(cfg_source, 8U, rooms, ptrs_of(states), price, reprobes, sources);
        check(res.admitted == 0U && res.gated == 8U,
              "credit capped at rooms[k]=1 prevents over-crediting 3.5 tokens");
    }

    // 2. A lane with rooms[k] = 4 and expected_prefix_tokens = 3.5 MUST pay 4 rows of cost!
    //    plain_cost = 100, extra_row_cost = 31.25 -> plain_rate = 8/100 = 0.08.
    //    2 Edit lanes (each 3.5 tok, 4 rows) give:
    //      (8 + 7) / (100 + 2 * 4 * 31.25) = 15 / 350 = 0.0429 < 0.08 -> MUST be gated!
    {
        SlotDraftGatePrice price;
        price.plain_cost = 100.0;
        price.extra_row_cost = 31.25;
        price.draft_fixed_cost = 0.0;
        price.draft_slot_cost = 0.0;
        std::vector<SlotDraftGateState> states(8U);
        std::vector<SlotDraftSource> sources(8U, SlotDraftSource::lookup);
        std::vector<std::uint32_t> rooms(8U, 4U);
        std::vector<std::uint8_t> reprobes(8U, 0U);
        for (std::size_t i = 0U; i < 8U; ++i) {
            states[i].lookup.observations = 10U;
            states[i].lookup.prefix_observations = 10U;
            states[i].lookup.expected_prefix_tokens = (i < 2U) ? 3.5 : 0.0;
        }
        const auto res = gate.apply(cfg_source, 8U, rooms, ptrs_of(states), price, reprobes, sources);
        check(res.admitted == 0U && res.gated == 8U,
              "multi-row lane paying 4 rows of cost is gated when (8+7)/350 < plain_rate");
    }

    // 3. Mixed legacy (1-row) + prefix (multi-row) lanes in the same apply() call,
    //    plus clamping admitted prefix lane rooms to planned_rows = ceil(2.5) = 3.
    {
        SlotDraftGatePrice price;
        price.plain_cost = 100.0;
        price.extra_row_cost = 4.0;
        price.draft_fixed_cost = 0.0;
        price.draft_slot_cost = 0.0;
        // plain_rate = 8/100 = 0.08, required_rate = 0.0816.
        // - Lanes 0..1: legacy (no prefix), ewma = 0.90, planned_rows = 1 -> 0.90 / 4.0 = 0.225 (ADMIT, room stays 4)
        // - Lanes 2..3: prefix = 2.5, rooms = 4 -> planned_rows = 3, credit = 2.5 -> 2.5 / 12.0 = 0.208 (ADMIT, room clamped to 3)
        // - Lanes 4..5: prefix = 0.2, rooms = 4 -> planned_rows = 1, credit = 0.2 -> 0.2 / 4.0 = 0.05 (GATE)
        // - Lanes 6..7: legacy, ewma = 0.20 -> 0.20 / 4.0 = 0.05 (GATE)
        std::vector<SlotDraftGateState> states(8U);
        std::vector<std::uint32_t> rooms(8U, 4U);
        std::vector<std::uint8_t> reprobes(8U, 0U);
        for (std::size_t i = 0U; i < 8U; ++i) {
            states[i].observations = 10U;
            if (i < 2U) {
                states[i].ewma = 0.90;
            } else if (i < 4U) {
                states[i].prefix_observations = 10U;
                states[i].expected_prefix_tokens = 2.5;
            } else if (i < 6U) {
                states[i].prefix_observations = 10U;
                states[i].expected_prefix_tokens = 0.2;
                states[i].ewma = 0.95;  // stale high ewma overridden by settled prefix
            } else {
                states[i].ewma = 0.20;
            }
        }
        const auto res = gate.apply(cfg_legacy, 8U, rooms, ptrs_of(states), price, reprobes);
        check(res.admitted == 4U && res.gated == 4U,
              "mixed legacy + prefix lanes admit profitable lanes and gate weak ones");
        check(rooms[0] == 4U && rooms[1] == 4U, "legacy admitted lanes keep original rooms");
        check(rooms[2] == 3U && rooms[3] == 3U, "prefix admitted lanes clamp rooms to planned_rows=ceil(2.5)=3");
        check(rooms[4] == 0U && rooms[5] == 0U && rooms[6] == 0U && rooms[7] == 0U,
              "weak prefix and weak legacy lanes are gated");
    }
}

void test_ecospec_utility_high_concurrency() {
    const auto cfg_source = make_moe_config(true);
    const auto cfg_legacy = make_moe_config(false);
    const CycleCost prior{};
    const SlotDraftGateLiveCost no_live{};

    // Across C = 8, 16, 32, 64:
    // - Free lookup/copy Edit lanes (expected_prefix_tokens = 3.5, rooms = 4 -> planned_rows = 4)
    //   beat Prose (0.3) and paid DSpark (0.8) even when marginal expert-union cost (DeltaU) is non-zero.
    for (const std::uint32_t C : {8U, 16U, 32U, 64U}) {
        SlotDraftGatePrice price;
        price.plain_cost = 100.0;
        // Scale marginal row cost relative to plain_cost/C:
        // plain_rate = C / 100.
        // With extra_row_cost = (100/C) * 0.75:
        //   Edit lookup (3.5 tok, 4 rows): rate/row = (3.5/4) / extra_row_cost = 0.875 / 0.75 * plain_rate = 1.167 * plain_rate (ADMIT)
        //   Prose lookup (0.3 tok, 1 row): 0.3 / 0.75 * plain_rate = 0.40 * plain_rate (GATE)
        //   DSpark (0.8 tok, 1 row, +draft_slot_cost): < 0.40 * plain_rate (GATE)
        price.extra_row_cost = (100.0 / static_cast<double>(C)) * 0.75;
        price.draft_fixed_cost = 25.0;
        price.draft_slot_cost = (100.0 / static_cast<double>(C)) * 1.5;

        const double u_edit = price.speculation_utility(3.5 / 4.0, SlotDraftSource::lookup);
        const double u_prose = price.speculation_utility(0.3, SlotDraftSource::lookup);
        const double u_dspark = price.speculation_utility(0.8, SlotDraftSource::device_draft);
        const double required_rate = (static_cast<double>(C) / price.plain_cost) * (1.0 + cfg_source.margin);
        check(u_edit > required_rate && u_prose < required_rate && u_dspark < required_rate,
              "EcoSpec per-row utility orders Edit lookup above break-even and Prose/DSpark below");

        const std::size_t n_edit = C / 4U;
        const std::size_t n_prose = C / 4U;
        std::vector<SlotDraftGateState> states(C);
        std::vector<SlotDraftSource> sources(C);
        std::vector<std::uint32_t> rooms(C, 4U);
        std::vector<std::uint8_t> reprobes(C, 0U);
        for (std::size_t i = 0U; i < C; ++i) {
            if (i < n_edit) {
                sources[i] = SlotDraftSource::lookup;
                states[i].lookup.observations = 10U;
                states[i].lookup.prefix_observations = 10U;
                states[i].lookup.expected_prefix_tokens = 3.5;
                states[i].lookup.ewma = 0.0;
            } else if (i < n_edit + n_prose) {
                sources[i] = SlotDraftSource::lookup;
                states[i].lookup.observations = 10U;
                states[i].lookup.prefix_observations = 10U;
                states[i].lookup.expected_prefix_tokens = 0.3;
                states[i].lookup.ewma = 0.9;
            } else {
                sources[i] = SlotDraftSource::device_draft;
                states[i].device_draft.observations = 10U;
                states[i].device_draft.prefix_observations = 10U;
                states[i].device_draft.expected_prefix_tokens = 0.8;
            }
        }
        SlotDraftGate gate;
        const auto res = gate.apply(cfg_source, C, rooms, ptrs_of(states), price, reprobes, sources);
        check(res.admitted == n_edit && res.gated == C - n_edit,
              "source-aware EcoSpec admits only Edit lookup lanes at C=8/16/32/64");
        for (std::size_t i = 0U; i < C; ++i) {
            check(rooms[i] == (i < n_edit ? 4U : 0U),
                  "source-aware EcoSpec keeps Edit rooms=4 and gates Prose/DSpark rooms");
        }

        // Non-source-aware EcoSpec path also admits Edit (3.5) over Prose (0.3) with real MoE price.
        const auto moe_price = resolve_slot_draft_gate_price(cfg_legacy, C, prior, no_live, false);
        std::vector<SlotDraftGateState> legacy_states(C);
        std::vector<std::uint32_t> legacy_rooms(C, 4U);
        std::vector<std::uint8_t> legacy_reprobes(C, 0U);
        for (std::size_t i = 0U; i < C; ++i) {
            legacy_states[i].observations = 10U;
            legacy_states[i].prefix_observations = 10U;
            legacy_states[i].expected_prefix_tokens = (i % 2U == 0U) ? 3.5 : 0.3;
        }
        const auto legacy_res =
            gate.apply(cfg_legacy, C, legacy_rooms, ptrs_of(legacy_states), moe_price, legacy_reprobes);
        check(legacy_res.admitted > 0U && legacy_res.gated >= C / 2U,
              "non-source-aware EcoSpec admits high-prefix Edit lanes and gates Prose lanes");
        for (std::size_t i = 0U; i < C; ++i) {
            if ((i % 2U) == 1U) {
                check(legacy_rooms[i] == 0U, "low-prefix Prose lane gated in non-source-aware EcoSpec");
            }
        }
    }
}

void test_numeric_safety() {
    SlotDraftGatePrice zero_marginal;
    zero_marginal.plain_cost = 50.0;
    zero_marginal.extra_row_cost = 0.0;
    zero_marginal.draft_fixed_cost = 0.0;
    zero_marginal.draft_slot_cost = 0.0;

    // Division-by-zero safety in speculation_utility.
    check(std::isinf(zero_marginal.speculation_utility(3.5, SlotDraftSource::lookup)),
          "zero marginal row cost yields +inf utility for positive prefix");
    check(zero_marginal.speculation_utility(0.0, SlotDraftSource::lookup) == 0.0 &&
              zero_marginal.speculation_utility(-1.0, SlotDraftSource::lookup) == 0.0 &&
              zero_marginal.speculation_utility(std::numeric_limits<double>::quiet_NaN(), SlotDraftSource::lookup) ==
                  0.0 &&
              zero_marginal.speculation_utility(std::numeric_limits<double>::infinity(), SlotDraftSource::lookup) ==
                  0.0,
          "speculation_utility rejects zero, negative, NaN, and Inf tokens");

    SlotDraftGatePrice invalid_price;
    invalid_price.plain_cost = 0.0;
    check(invalid_price.speculation_utility(3.5, SlotDraftSource::lookup) == 0.0,
          "speculation_utility returns 0 on invalid price");

    // NaN / Inf / negative expected_prefix_tokens and ewma do not poison gate decisions.
    const auto cfg_source = make_moe_config(true);
    const auto cfg_legacy = make_moe_config(false);
    SlotDraftGatePrice price;
    price.plain_cost = 100.0;
    price.extra_row_cost = 2.0;
    price.draft_fixed_cost = 10.0;
    price.draft_slot_cost = 1.0;

    std::vector<SlotDraftGateState> states(8U);
    std::vector<SlotDraftSource> sources(8U, SlotDraftSource::lookup);
    std::vector<std::uint32_t> rooms(8U, 4U);
    std::vector<std::uint8_t> reprobes(8U, 0U);
    for (auto& s : states) {
        s.observations = 10U;
        s.lookup.observations = 10U;
        s.lookup.prefix_observations = 10U;
    }
    states[0].lookup.expected_prefix_tokens = std::numeric_limits<double>::quiet_NaN();
    states[0].lookup.ewma = -1.0;
    states[1].lookup.expected_prefix_tokens = std::numeric_limits<double>::infinity();
    states[1].lookup.ewma = std::numeric_limits<double>::quiet_NaN();
    states[2].lookup.expected_prefix_tokens = -3.0;
    states[2].lookup.ewma = -0.5;
    states[3].lookup.expected_prefix_tokens = 3.5;
    for (std::size_t i = 4U; i < 8U; ++i) {
        states[i].lookup.expected_prefix_tokens = 0.0;
        states[i].lookup.ewma = 0.0;
    }

    SlotDraftGate gate;
    const auto res = gate.apply(cfg_source, 8U, rooms, ptrs_of(states), price, reprobes, sources);
    check(res.admitted == 1U && res.gated == 7U && rooms[3] == 4U && rooms[0] == 0U && rooms[1] == 0U && rooms[2] == 0U,
          "NaN/Inf/negative prefix and ewma lanes are safely treated as 0 credit");

    // +Inf margin MUST gate all settled lanes (do not return early leaving them drafting).
    SlotDraftGateConfig inf_margin = cfg_legacy;
    inf_margin.margin = std::numeric_limits<double>::infinity();
    std::vector<std::uint32_t> rooms2(8U, 4U);
    std::vector<std::uint8_t> reprobes2(8U, 0U);
    for (auto& s : states) s.ewma = 0.95;
    const auto res2 = gate.apply(inf_margin, 8U, rooms2, ptrs_of(states), price, reprobes2);
    check(res2.admitted == 0U && res2.gated == 8U, "+Inf margin gates all settled lanes");

    // +Inf margin on source_aware=true AND multi-row paths.
    {
        SlotDraftGateConfig inf_src = cfg_source;
        inf_src.margin = std::numeric_limits<double>::infinity();
        std::vector<SlotDraftGateState> s_multi(8U);
        std::vector<SlotDraftSource> srcs(8U, SlotDraftSource::lookup);
        std::vector<std::uint32_t> r_multi(8U, 4U);
        std::vector<std::uint8_t> rep_multi(8U, 0U);
        for (std::size_t i = 0U; i < 8U; ++i) {
            srcs[i] = (i % 2U == 0U) ? SlotDraftSource::lookup : SlotDraftSource::device_draft;
            s_multi[i].observations = 10U;
            s_multi[i].prefix_observations = 10U;
            s_multi[i].expected_prefix_tokens = 3.5;
            s_multi[i].lookup.observations = 10U;
            s_multi[i].lookup.prefix_observations = 10U;
            s_multi[i].lookup.expected_prefix_tokens = 3.5;
            s_multi[i].device_draft.observations = 10U;
            s_multi[i].device_draft.prefix_observations = 10U;
            s_multi[i].device_draft.expected_prefix_tokens = 3.5;
        }
        const auto res_src = gate.apply(inf_src, 8U, r_multi, ptrs_of(s_multi), price, rep_multi, srcs);
        check(res_src.admitted == 0U && res_src.gated == 8U,
              "+Inf margin gates all lanes on source_aware=true multi-row path");

        SlotDraftGateConfig inf_legacy_mr = cfg_legacy;
        inf_legacy_mr.margin = std::numeric_limits<double>::infinity();
        std::vector<std::uint32_t> r_legacy_mr(8U, 4U);
        std::vector<std::uint8_t> rep_legacy_mr(8U, 0U);
        const auto res_leg = gate.apply(inf_legacy_mr, 8U, r_legacy_mr, ptrs_of(s_multi), price, rep_legacy_mr);
        check(res_leg.admitted == 0U && res_leg.gated == 8U,
              "+Inf margin gates all lanes on legacy multi-row path");

        // NaN margin fails closed (gates all).
        SlotDraftGateConfig nan_margin = cfg_source;
        nan_margin.margin = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::uint32_t> r_nan(8U, 4U);
        std::vector<std::uint8_t> rep_nan(8U, 0U);
        const auto res_nan = gate.apply(nan_margin, 8U, r_nan, ptrs_of(s_multi), price, rep_nan, srcs);
        check(res_nan.admitted == 0U && res_nan.gated == 8U, "NaN margin fails closed and gates all lanes");

        // -Inf margin behaves like 0.0 (admits profitable lanes).
        SlotDraftGateConfig neginf_margin = cfg_source;
        neginf_margin.margin = -std::numeric_limits<double>::infinity();
        std::vector<std::uint32_t> r_neg(8U, 4U);
        std::vector<std::uint8_t> rep_neg(8U, 0U);
        const auto res_neg = gate.apply(neginf_margin, 8U, r_neg, ptrs_of(s_multi), price, rep_neg, srcs);
        check(res_neg.admitted > 0U, "-Inf margin clamps to 0.0 and admits profitable lanes");
        // Huge finite margin overflowing required_rate also gates all (matching +Inf).
        SlotDraftGateConfig huge_margin = cfg_source;
        huge_margin.margin = std::numeric_limits<double>::max();
        std::vector<std::uint32_t> r_huge(8U, 4U);
        std::vector<std::uint8_t> rep_huge(8U, 0U);
        const auto res_huge = gate.apply(huge_margin, 8U, r_huge, ptrs_of(s_multi), price, rep_huge, srcs);
        check(res_huge.admitted == 0U && res_huge.gated == 8U,
              "huge finite margin overflowing required_rate gates all lanes");
    }

    // SlotDraftGateState::observe saturates cleanly at UINT32_MAX (no wrap / div-by-zero).
    {
        SlotDraftGateState obs_sat;
        obs_sat.observations = std::numeric_limits<std::uint32_t>::max();
        obs_sat.ewma = 0.5;
        obs_sat.observe(true, cfg_legacy);
        check(obs_sat.observations == std::numeric_limits<std::uint32_t>::max() &&
                  std::isfinite(obs_sat.ewma) && obs_sat.ewma > 0.5 && obs_sat.ewma <= 1.0,
              "SlotDraftGateState::observe saturates cleanly at UINT32_MAX");
    }
}

void test_observe_prefix_with_depth() {
    const auto cfg_legacy = make_moe_config(false);
    const auto cfg_source = make_moe_config(true);

    SlotDraftGateState st;
    check(!st.observe_prefix_with_depth(2.0, 0U, cfg_legacy),
          "observe_prefix_with_depth skips depth == 0");
    check(!st.observe_prefix_with_depth(std::numeric_limits<double>::quiet_NaN(), 4U, cfg_legacy),
          "observe_prefix_with_depth skips NaN");
    check(!st.observe_prefix_with_depth(std::numeric_limits<double>::infinity(), 4U, cfg_legacy),
          "observe_prefix_with_depth skips Inf");
    check(st.prefix_observations == 0U && st.expected_prefix_tokens == 0.0,
          "skipped samples leave prefix stats untouched");

    // Right-censored sample (accepted >= depth) records max(expected_prefix_tokens, depth) instead of dropping.
    check(st.observe_prefix_with_depth(3.0, 3U, cfg_legacy),
          "observe_prefix_with_depth records right-censored sample (accepted == depth)");
    check(st.prefix_observations == 1U && std::fabs(st.expected_prefix_tokens - 3.0) < 1e-12,
          "right-censored sample initializes estimate to depth");

    // When current estimate > depth, right-censored sample floors at current estimate (no downward pull).
    st.expected_prefix_tokens = 3.5;
    st.prefix_observations = 10U;
    check(st.observe_prefix_with_depth(2.0, 2U, cfg_legacy),
          "observe_prefix_with_depth records right-censored sample when est > depth");
    check(st.prefix_observations == 11U && std::fabs(st.expected_prefix_tokens - 3.5) < 1e-12,
          "right-censored sample does not pull estimate below current value");

    // Uncensored sample updates normally.
    SlotDraftGateState unc;
    check(unc.observe_prefix_with_depth(2.0, 3U, cfg_legacy),
          "observe_prefix_with_depth records uncensored sample (accepted < depth)");
    check(unc.prefix_observations == 1U && std::fabs(unc.expected_prefix_tokens - 2.0) < 1e-12,
          "uncensored sample updates prefix estimate");

    // Source-aware overload isolates lookup vs device_draft.
    SlotDraftGateState src_st;
    check(src_st.observe_prefix_with_depth(4.0, 4U, cfg_source, SlotDraftSource::lookup),
          "source-aware observe_prefix_with_depth records censored lookup sample as lower bound");
    check(src_st.lookup.prefix_observations == 1U && src_st.device_draft.prefix_observations == 0U &&
              std::fabs(src_st.lookup.expected_prefix_tokens - 4.0) < 1e-12,
          "source-aware observe_prefix_with_depth updates only targeted source");

    // Closed-loop test: a 90%-per-token acceptance lane at room=4 MUST stay admitted across 100 rounds
    // (dropping censored samples would collapse it to 0 and gate it).
    {
        SlotDraftGatePrice price;
        price.plain_cost = 100.0;
        price.extra_row_cost = 10.0;
        price.draft_fixed_cost = 0.0;
        price.draft_slot_cost = 0.0;
        // plain_rate = 4/100 = 0.04, required_rate = 0.0408.
        // At depth=4 with 90% per-token acceptance, E[accepted] ~= 3.10 -> 3.10 / 40 = 0.0775 >> 0.0408.

        std::vector<SlotDraftGateState> states(4U);
        for (auto& s : states) {
            s.observations = 10U;
            s.ewma = 0.90;
            s.prefix_observations = 10U;
            s.expected_prefix_tokens = 3.10;
        }
        SlotDraftGate gate;
        // Deterministic 10-round pattern (~90% per-token acceptance at depth 4, interleaved):
        // Under the old drop-censored behavior this collapses to ~0.30 and gets gated;
        // flooring right-censored samples at max(expected_prefix_tokens, depth) keeps it admitted > 2.0.
        constexpr std::uint32_t kUncensored[10] = {4U, 4U, 3U, 4U, 4U, 2U, 4U, 4U, 4U, 0U};
        bool stayed_admitted = true;
        for (std::size_t round = 0U; round < 100U; ++round) {
            std::vector<std::uint32_t> rooms(4U, 4U);
            std::vector<std::uint8_t> reprobes(4U, 0U);
            const auto res = gate.apply(cfg_legacy, 4U, rooms, ptrs_of(states), price, reprobes);
            if (res.admitted != 4U) {
                stayed_admitted = false;
                break;
            }
            const std::uint32_t raw_acc = kUncensored[round % 10U];
            for (std::size_t i = 0U; i < 4U; ++i) {
                const std::uint32_t observed = std::min(raw_acc, rooms[i]);
                states[i].observe_prefix_with_depth(static_cast<double>(observed), rooms[i], cfg_legacy);
            }
        }
        check(stayed_admitted && states[0].expected_prefix_tokens > 2.0,
              "closed-loop 90%-acceptance lane at room=4 stays admitted under observe_prefix_with_depth");
    }
}

void test_reprobe_hit_resets_prefix() {
    SlotDraftGatePrice price;
    price.plain_cost = 100.0;
    price.extra_row_cost = 10.0;
    price.draft_fixed_cost = 0.0;
    price.draft_slot_cost = 0.0;

    // 1. Non-source-aware: gated prose prefix lane (0.3) gets re-probed and hits ->
    //    prefix_observations and expected_prefix_tokens reset so it re-warms at full depth (room=4).
    {
        auto cfg = make_moe_config(false);
        cfg.reprobe_interval = 2U;
        cfg.reprobe_hit_interval = 4U;

        std::vector<SlotDraftGateState> states(4U);
        for (std::size_t i = 0U; i < 4U; ++i) {
            states[i].observations = 10U;
            states[i].ewma = 0.30;
            states[i].prefix_observations = 10U;
            states[i].expected_prefix_tokens = 0.30;
        }
        // Lane 0 is due for re-probe.
        states[0].gated_rounds = 2U;

        SlotDraftGate gate;
        std::vector<std::uint32_t> rooms(4U, 4U);
        std::vector<std::uint8_t> reprobes(4U, 0U);
        const auto res1 = gate.apply(cfg, 4U, rooms, ptrs_of(states), price, reprobes);
        check(res1.reprobes == 1U && reprobes[0] == 1U && rooms[0] == 1U && states[0].last_was_reprobe,
              "due gated prefix lane is selected for 1-row re-probe");

        // Simulate a re-probe hit on lane 0: resets prefix state and bumps ewma.
        states[0].ewma = 0.90;
        states[0].observe(true, cfg);
        check(states[0].prefix_observations == 0U && states[0].expected_prefix_tokens == 0.0 &&
                  !states[0].has_prefix_estimate(cfg) && states[0].next_reprobe == 4U,
              "re-probe hit resets prefix_observations and expected_prefix_tokens");

        // Next round: without prefix estimate, lane 0 uses ewma (0.92 > threshold 0.408)
        // and keeps its full depth room=4 for re-warming!
        std::vector<std::uint32_t> rooms2(4U, 4U);
        std::vector<std::uint8_t> reprobes2(4U, 0U);
        const auto res2 = gate.apply(cfg, 4U, rooms2, ptrs_of(states), price, reprobes2);
        check(res2.admitted == 1U && rooms2[0] == 4U,
              "recovered lane after re-probe hit is admitted at full depth (room=4) to re-warm");
    }

    // 2. Source-aware: re-probe hit resets ONLY the hit source's prefix stats.
    {
        auto cfg = make_moe_config(true);
        cfg.reprobe_interval = 2U;
        cfg.reprobe_hit_interval = 4U;

        std::vector<SlotDraftGateState> states(4U);
        std::vector<SlotDraftSource> sources(4U, SlotDraftSource::lookup);
        for (std::size_t i = 0U; i < 4U; ++i) {
            states[i].lookup.observations = 10U;
            states[i].lookup.ewma = 0.30;
            states[i].lookup.prefix_observations = 10U;
            states[i].lookup.expected_prefix_tokens = 0.30;
            states[i].device_draft.observations = 10U;
            states[i].device_draft.ewma = 0.25;
            states[i].device_draft.prefix_observations = 10U;
            states[i].device_draft.expected_prefix_tokens = 0.25;
        }
        states[0].gated_rounds = 2U;

        SlotDraftGate gate;
        std::vector<std::uint32_t> rooms(4U, 4U);
        std::vector<std::uint8_t> reprobes(4U, 0U);
        const auto res1 = gate.apply(cfg, 4U, rooms, ptrs_of(states), price, reprobes, sources);
        check(res1.reprobes == 1U && reprobes[0] == 1U,
              "source-aware due gated prefix lane is selected for re-probe");

        states[0].lookup.ewma = 0.90;
        states[0].observe(true, cfg, SlotDraftSource::lookup);
        check(states[0].lookup.prefix_observations == 0U && states[0].lookup.expected_prefix_tokens == 0.0 &&
                  states[0].device_draft.prefix_observations == 10U &&
                  std::fabs(states[0].device_draft.expected_prefix_tokens - 0.25) < 1e-12,
              "source-aware re-probe hit resets only the hit source's prefix stats");
    }
}

void test_dinkelbach_matches_bruteforce() {
    struct CaseItem {
        SlotDraftSource src;
        bool use_prefix;
        double credit_or_ewma;
        std::uint32_t room;
    };

    const std::vector<CaseItem> items = {
        {SlotDraftSource::lookup, true, 3.6, 4U},        // planned=4, credit=3.6
        {SlotDraftSource::lookup, true, 2.2, 4U},        // planned=3, credit=2.2
        {SlotDraftSource::lookup, false, 0.92, 4U},      // planned=1, credit=0.92
        {SlotDraftSource::lookup, true, 0.35, 4U},       // planned=1, credit=0.35
        {SlotDraftSource::device_draft, true, 3.1, 4U},  // planned=4, credit=3.1
        {SlotDraftSource::device_draft, true, 1.8, 3U},  // planned=2, credit=1.8
        {SlotDraftSource::device_draft, false, 0.85, 4U},// planned=1, credit=0.85
        {SlotDraftSource::device_draft, true, 0.20, 4U}, // planned=1, credit=0.20
    };
    const std::uint32_t n = static_cast<std::uint32_t>(items.size());

    auto make_states = [&](std::vector<SlotDraftGateState>& states, std::vector<std::uint32_t>& rooms,
                           std::vector<SlotDraftSource>& sources) {
        states.assign(n, SlotDraftGateState{});
        rooms.assign(n, 0U);
        sources.assign(n, SlotDraftSource::lookup);
        for (std::size_t i = 0U; i < n; ++i) {
            rooms[i] = items[i].room;
            sources[i] = items[i].src;
            states[i].observations = 10U;
            states[i].lookup.observations = 10U;
            states[i].device_draft.observations = 10U;
            if (items[i].use_prefix) {
                states[i].prefix_observations = 10U;
                states[i].expected_prefix_tokens = items[i].credit_or_ewma;
                auto& s = states[i].source_stats(items[i].src);
                s.prefix_observations = 10U;
                s.expected_prefix_tokens = items[i].credit_or_ewma;
            } else {
                states[i].ewma = items[i].credit_or_ewma;
                states[i].source_stats(items[i].src).ewma = items[i].credit_or_ewma;
            }
        }
    };

    auto planned_for = [](const CaseItem& it) -> std::uint32_t {
        if (!it.use_prefix || it.room <= 1U || it.credit_or_ewma <= 1.0) return 1U;
        return static_cast<std::uint32_t>(std::min(std::ceil(it.credit_or_ewma), static_cast<double>(it.room)));
    };
    auto credit_for = [&](const CaseItem& it) -> double {
        return it.use_prefix ? std::min(it.credit_or_ewma, static_cast<double>(planned_for(it))) : it.credit_or_ewma;
    };

    // Sweep several fixed/marginal cost regimes to stress both lookup-only and lookup+device trade-offs.
    const double fixed_costs[] = {0.0, 5.0, 20.0, 80.0};
    for (double draft_fixed : fixed_costs) {
        SlotDraftGatePrice price;
        price.plain_cost = 100.0;
        price.extra_row_cost = 6.0;
        price.draft_fixed_cost = draft_fixed;
        price.draft_slot_cost = 3.0;

        // 1. Source-aware Dinkelbach vs brute-force 2^n subsets.
        {
            const auto cfg = make_moe_config(true);
            const double plain_rate = static_cast<double>(n) / price.plain_cost;
            const double required_rate = plain_rate * (1.0 + cfg.margin);

            double brute_best = required_rate;
            for (std::uint32_t mask = 1U; mask < (1U << n); ++mask) {
                double tokens = static_cast<double>(n);
                double cost = price.plain_cost;
                bool any_device = false;
                for (std::size_t i = 0U; i < n; ++i) {
                    if ((mask & (1U << i)) == 0U) continue;
                    const std::uint32_t p = planned_for(items[i]);
                    tokens += credit_for(items[i]);
                    cost += static_cast<double>(p) * price.marginal_row_cost(items[i].src);
                    if (items[i].src == SlotDraftSource::device_draft) any_device = true;
                }
                if (any_device) cost += price.draft_fixed_cost;
                const double rate = tokens / cost;
                if (rate > brute_best) brute_best = rate;
            }

            std::vector<SlotDraftGateState> states;
            std::vector<std::uint32_t> rooms;
            std::vector<SlotDraftSource> sources;
            make_states(states, rooms, sources);
            std::vector<std::uint8_t> reprobes(n, 0U);
            SlotDraftGate gate;
            gate.apply(cfg, n, rooms, ptrs_of(states), price, reprobes, sources);

            double gate_rate = required_rate;
            double tokens = static_cast<double>(n);
            double cost = price.plain_cost;
            bool any_admitted = false;
            bool any_device = false;
            for (std::size_t i = 0U; i < n; ++i) {
                if (rooms[i] == 0U) continue;
                any_admitted = true;
                const std::uint32_t p = planned_for(items[i]);
                tokens += credit_for(items[i]);
                cost += static_cast<double>(p) * price.marginal_row_cost(items[i].src);
                if (items[i].src == SlotDraftSource::device_draft) any_device = true;
            }
            if (any_admitted) {
                if (any_device) cost += price.draft_fixed_cost;
                gate_rate = tokens / cost;
            }
            check(std::fabs(gate_rate - brute_best) < 1e-12,
                  "source-aware Dinkelbach matches global brute-force optimum");
        }

        // 2. Non-source-aware Dinkelbach vs brute-force 2^n subsets.
        {
            const auto cfg = make_moe_config(false);
            const double plain_rate = static_cast<double>(n) / price.plain_cost;
            const double required_rate = plain_rate * (1.0 + cfg.margin);
            const double marginal_row = price.extra_row_cost + price.draft_slot_cost;

            double brute_best = required_rate;
            for (std::uint32_t mask = 1U; mask < (1U << n); ++mask) {
                double tokens = static_cast<double>(n);
                double cost = price.plain_cost + price.draft_fixed_cost;
                for (std::size_t i = 0U; i < n; ++i) {
                    if ((mask & (1U << i)) == 0U) continue;
                    tokens += credit_for(items[i]);
                    cost += static_cast<double>(planned_for(items[i])) * marginal_row;
                }
                const double rate = tokens / cost;
                if (rate > brute_best) brute_best = rate;
            }

            std::vector<SlotDraftGateState> states;
            std::vector<std::uint32_t> rooms;
            std::vector<SlotDraftSource> sources;
            make_states(states, rooms, sources);
            std::vector<std::uint8_t> reprobes(n, 0U);
            SlotDraftGate gate;
            gate.apply(cfg, n, rooms, ptrs_of(states), price, reprobes);

            double gate_rate = required_rate;
            double tokens = static_cast<double>(n);
            double cost = price.plain_cost + price.draft_fixed_cost;
            bool any_admitted = false;
            for (std::size_t i = 0U; i < n; ++i) {
                if (rooms[i] == 0U) continue;
                any_admitted = true;
                tokens += credit_for(items[i]);
                cost += static_cast<double>(planned_for(items[i])) * marginal_row;
            }
            if (any_admitted) gate_rate = tokens / cost;
            check(std::fabs(gate_rate - brute_best) < 1e-12,
                  "non-source-aware Dinkelbach matches global brute-force optimum");
        }
    }
}

}  // namespace

int main() {
    test_legacy_parity();
    test_prefix_ewma_helpers();
    test_credit_cap_and_multirow_cost();
    test_ecospec_utility_high_concurrency();
    test_numeric_safety();
    test_observe_prefix_with_depth();
    test_reprobe_hit_resets_prefix();
    test_dinkelbach_matches_bruteforce();
    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "All slot_draft_gate tests passed.\n";
    return EXIT_SUCCESS;
}
