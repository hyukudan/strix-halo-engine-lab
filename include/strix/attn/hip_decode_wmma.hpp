#pragma once

#include "strix/engine_profile.hpp"
#include "strix/kv_storage.hpp"

namespace strix::attn {

struct HipDecodeWmma {
    static constexpr unsigned panel_queries = 16U;
    static constexpr unsigned query_pack = 2U * panel_queries;
    static constexpr auto identity = "attn.hip.decode-wmma-bq32@4";
    static constexpr auto row_identity = "attn.hip.decode-wmma-bq16-row@6";
    // Window mode (@1): verify windows pack up to 16/G rows into one BQ16 panel with the four key streams of the row
    // tile, and every row reduces in the order of a one-row tile (streams anchored at its own first key tile, the
    // WMMA key pairs at its own visible edges see the zero padding of a one-row tile). A row's bits do not depend on
    // the window, the pass width or its neighbours, so the route is admissible in FAST without a width trial.
    static constexpr auto window_identity = "attn.hip.decode-wmma-bq16-window@1";
    static constexpr unsigned min_decode_keys = 2048U;
    // Row mode (@6): one decode row admits WMMA from 512 visible keys, so a 1024-key sliding window packs its GQA
    // group into one BQ16 panel with four key streams (gfx1151 no-model bench 12-05: window 1024, 31.2 -> 23.9 us)
    // instead of the per-head lane flash. Shorter rows keep the lane flash.
    static constexpr unsigned row_min_decode_keys = 512U;

    bool enabled = false;
    bool independent_rows = false;
    unsigned max_window_rows = 0U;  // Zero when the launch only knows its total row count.

    bool row_schedule = false;
    // STRIX_HIP_DECODE_SPLIT_FILL (FAST/TURBO, strix/attn/decode_split_fill.hpp): the processor count the batch split
    // planner fills; 0 keeps the incumbent per-position split rule. Lane launches that run the WMMA kernels ignore it.
    // The HIP binding stores its reported count here (WGPs on RDNA, half the CUs: split_fill_budget_units).
    unsigned split_fill_cus = 0U;
    // Live requests of the step (set by the forward that owns the cohort; 0 = unknown). The sequence and paged-row
    // routes take the split planner only for one live request (split_fill::sequence_route_admits).
    unsigned live_requests = 0U;
    bool invariant_window = false;  // Window mode: row-invariant BQ16 window tiles (window_identity).
    // STRIX_HIP_DECODE_STEP_SPLITS (TURBO, attn.hip.decode-step-splits@1): the key splits of a captured one-row step
    // that the WMMA route declines (the sliding-window visits below its crossover): the step flash runs this many
    // splits x KV heads work-groups instead of one split per 128 keys. 0 keeps the incumbent rule.
    unsigned step_splits = 0U;
    // STRIX_HIP_DECODE_FP8_RING (TURBO): the WMMA route also reads E4M3 group-32 rows (attn.hip.decode-wmma kv=fp8).
    bool fp8_rows = false;

    [[nodiscard]] static constexpr HipDecodeWmma resolve(profile::Name tier, std::string_view arch, bool trial,
                                                          bool row_schedule = false, bool invariant_window = false) {
        return {.enabled = (tier == profile::Name::fast || tier == profile::Name::turbo) && arch == "gfx1151" && trial,
                .independent_rows = row_schedule, .row_schedule = row_schedule,
                .invariant_window = invariant_window && !row_schedule};
    }

    [[nodiscard]] constexpr bool admits(kv::Form form) const {
        return enabled && (form == kv::Form::bf16 || form == kv::Form::int8_token ||
                           (fp8_rows && form == kv::Form::e4m3_e8m0_g32));
    }

    [[nodiscard]] constexpr HipDecodeWmma for_decode(bool decoding, bool independent = false) const {
        auto result = *this;
        result.enabled = enabled && decoding;
        result.independent_rows = independent || row_schedule;
        result.max_window_rows = 0U;
        return result;
    }

    // The step's live request count, stamped by the shared step binder of any engine that resolves this route
    // (resolve_hip_decode_wmma): one call per step, before the attention launches of that step.
    [[nodiscard]] constexpr HipDecodeWmma for_step(unsigned requests) const {
        auto result = *this;
        result.live_requests = requests;
        return result;
    }

    [[nodiscard]] constexpr const char* active_identity() const {
        // The batch split planner runs on the non-WMMA lane launches: its fill shows in the identity there.
        return enabled ? (row_schedule ? row_identity : invariant_window ? window_identity : identity) : split_fill_cus != 0U ? "off+split-fill" : "off";
    }

    // A verified row can reuse the same keys even in a short context.
    // For ordinary one-row decode, reserve the trial for long key spans.
    // Independent queries share no window: each one packs as a single row.
    // The one-row crossover of this route; the WMMA launch and its short-row lane launch filter rows by it.
    // Window mode takes every row (1 = no row is short): a lane-flash fallback for short rows would make a row's
    // arithmetic depend on whether its window holds one row.
    [[nodiscard]] constexpr unsigned short_keys() const {
        return invariant_window ? 1U : row_schedule ? row_min_decode_keys : min_decode_keys;
    }
    [[nodiscard]] constexpr HipDecodeWmma for_window(unsigned rows, unsigned visible_keys) const {
        auto result = *this;
        result.max_window_rows = independent_rows ? 1U : rows;
        result.enabled = enabled && (result.max_window_rows > 1U || visible_keys >= short_keys());
        return result;
    }
};

inline constexpr profile::Lever kHipDecodeWmmaLever{
    .name = HipDecodeWmma::identity, .env = "STRIX_HIP_DECODE_WMMA", .option = "",
    .value = {"", "window", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
    .ready = {false, true, false, false}, .runnable = {false, true, false, true}, .target = "window", .off = "0",
    .source = "HIP gfx1151 prepared decode and verify, BF16 or token-scaled INT8 KV. Row mode uses an independent BQ16 tile per query. Window mode packs verify windows into BQ16 panels with row-invariant reduction. Legacy mode 1 is a width trial. FAST window (TURBO inherits it; the turbo-wide preset sets 1): Inkling HIP gfx1151 gate v2 FAST PASS replay + free, BF16 paged K/V, 36 held-out windows, 4,572 rows, every class final, 0 windows failed, route flips 1.27 x null; startup ladder row kMiniStartupLadder (hip/gfx1151).",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "v1"}, {"1", HipDecodeWmma::identity}, {"row", HipDecodeWmma::row_identity},
                  {"window", HipDecodeWmma::window_identity}}}, .env_flag_match = EnvFlagMatch::exact,
    .omit_builtin_ladder = true,
};

} // namespace strix::attn
