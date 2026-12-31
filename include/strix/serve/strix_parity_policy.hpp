#pragma once

#include "strix/env_flags.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix::serve {

// Both frontends start here and apply only explicit overrides. Slots are
// capacity, independent of the number of requests currently in the cohort.
// These limits describe dense packed execution, not tiled HTTP memory fit.
struct StrixParityOptions {
    std::uint32_t slots = 8;
    std::uint32_t packed_rows = 16;
    std::uint32_t prefill_rows = 64;
    std::uint32_t group_rows = 0;  // admitted paged window, zero disables widening
    bool paged_kv = true;
    bool draft = true;
    bool tp_pair = false;
    std::vector<double> tp_rates;
    std::uint32_t pair_cut = 0;
    bool mtp_asset = false;  // auto and off do not name an asset
    bool vision = false;
    bool looped = false;  // Serial loop admission owns its KV and draft settings.
};

struct StrixParityPolicy {
    bool interleave;
    std::uint32_t slots;
    std::uint32_t slot_limit;
    std::uint32_t prefill_chunk;

    bool operator==(const StrixParityPolicy&) const = default;
};

// HTTP and lockstep CLI cohorts admit prompt blocks between decode cycles.
[[nodiscard]] inline bool batch_interleave(const char* raw, bool automatic = true) {
    const std::string_view flag = raw ? raw : "";
    if (flag.empty()) return automatic;
    if (flag != "0" && flag != "1")
        throw std::invalid_argument("STRIX_BATCH_INTERLEAVE must be 0 or 1");
    return flag == "1";
}

// Resolve once at startup. Private batch admission defaults on for both
// callers. Never silently shrink a requested cohort or switch pair routes.
[[nodiscard]] inline StrixParityPolicy resolve_strix_parity(const StrixParityOptions& o = {}) {
    if (o.tp_pair && (o.pair_cut || o.tp_rates.empty()))
        throw std::invalid_argument("--tp-pair requires --tp-rates G0,G1 without a layer cut");
    if (!o.tp_pair && !o.tp_rates.empty())
        throw std::invalid_argument("--tp-rates requires --tp-pair");
    if (o.vision && (o.tp_pair || o.pair_cut || o.looped))
        throw std::invalid_argument("--vision is supported on the single-device packed serve route only");
    if (o.tp_pair) {
        if (o.tp_rates.size() != 2 || !std::all_of(o.tp_rates.begin(), o.tp_rates.end(),
                [](double rate) { return std::isfinite(rate) && rate > 0; }))
            throw std::invalid_argument("--tp-rates requires two positive finite rates in GB/s");
        if (!o.looped && (o.slots != 1 || o.paged_kv || o.draft || o.packed_rows != 16 || o.mtp_asset))
            throw std::invalid_argument("native --tp-pair requires --slots 1 --linear-kv --no-draft "
                                        "and the native packed width, without an MTP asset");
    }
    if (o.pair_cut && (o.slots < 2 || !o.paged_kv))
        throw std::invalid_argument("the layer pair needs two or more slots and paged KV");
    const auto limit = o.tp_pair ? 1U : (std::min)(o.packed_rows, 32U);
    if (!o.slots || o.slots > limit)
        throw std::invalid_argument("--slots must be between 1 and min(--packed-rows, 32)");
    if (!o.prefill_rows)
        throw std::invalid_argument("--prefill-rows must be positive");

    // A linear slot can use the full prefill window. A paged slot can
    // exceed packed width only through an admitted grouped prompt pass.
    const auto window = o.paged_kv ? (std::min)(o.prefill_rows, o.group_rows) : o.prefill_rows;
    const char* raw = strix::envcfg::lookup_unrecorded("STRIX_BATCH_INTERLEAVE");
    return {batch_interleave(raw), o.slots, limit, (std::max)(o.packed_rows, window)};
}

}  // namespace strix::serve
