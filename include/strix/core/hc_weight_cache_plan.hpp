#pragma once
// Capacity-plan side of the residency HC prefill weight cache (backend-neutral policy; the device allocation and
// the pack kernels stay with the backend's HC kernel family, src/core/hc_weight_cache.hpp).
//
// The cache holds, once per model residency, what the prompt HC route otherwise rebuilds on every call: the packed
// FP16 down operand, the aligned Q8 up image and (optional tier) the packed FP16 up operand of the out16 kernel.
// It is an optional image: the capacity plan funds every required reservation first (model, state, workspace,
// tails, headroom) and grants the cache only from what is left, so a tile that fits without the cache still fits
// with the grant refused. No byte figure is compiled in: the demand follows from the model's HC dimensions and
// the grant from the memory the plan observed.
//
//   declared budget   STRIX_QPF2K_HC_WEIGHT_CACHE_BYTES (operator override; 0 declares "no cache");
//   plan grant        weight_cache_grant() below, written by the owner of the capacity plan after its admission;
//   neither           no cache: the per-call pack / copy runs as before.

#include "strix/core/pack_residency.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace strix::core::hc {

inline constexpr std::uint64_t kWeightCacheSlotAlign = 256U;   // slab slot alignment (bytes)
inline constexpr std::uint64_t kWeightCacheGuardBytes = 256U;  // the pack kernels' overflow word, after the payload
inline constexpr std::uint64_t kQ8BlockBytes = 34U;            // Q8_0: FP16 scale + 32 codes
inline constexpr std::uint64_t kQ8BlockCodes = 32U;

[[nodiscard]] constexpr std::uint64_t weight_cache_slot_bytes(std::uint64_t bytes) noexcept {
    return (bytes + kWeightCacheSlotAlign - 1U) / kWeightCacheSlotAlign * kWeightCacheSlotAlign;
}

// Slot bytes of one HC site from the model's dimensions (the compiled layout PrefillWeightPackLayout<G> is
// asserted equal to these in src/core/hc_weight_cache.hpp).
struct WeightCacheSite {
    std::uint64_t down_pack = 0;  // FP16 [rank][streams * hidden]
    std::uint64_t up_raw = 0;     // Q8_0 [streams * hidden][rank]
    std::uint64_t up_pack = 0;    // FP16 [streams * hidden][rank]
};
[[nodiscard]] constexpr WeightCacheSite weight_cache_site(std::uint64_t hidden, std::uint64_t streams,
                                                          std::uint64_t rank) noexcept {
    const std::uint64_t width = streams * hidden;
    return {weight_cache_slot_bytes(rank * width * 2U),
            weight_cache_slot_bytes(width * (rank / kQ8BlockCodes) * kQ8BlockBytes),
            weight_cache_slot_bytes(width * rank * 2U)};
}

// Bytes the cache asks for. `base` is the incumbent content (down packs + raw up images + guard); `packed_up` is the
// optional tier on top of it. A model without HC sites, or with a rank that is not whole Q8 blocks, asks for nothing.
struct WeightCacheDemand {
    std::uint64_t base = 0;
    std::uint64_t packed_up = 0;
    [[nodiscard]] constexpr std::uint64_t full() const noexcept { return base + packed_up; }
};
[[nodiscard]] constexpr WeightCacheDemand weight_cache_demand(std::uint64_t hidden, std::uint64_t streams,
                                                              std::uint64_t rank, std::uint64_t down_sites,
                                                              std::uint64_t up_sites) noexcept {
    if (!hidden || !streams || !rank || rank % kQ8BlockCodes != 0U || (!down_sites && !up_sites)) return {};
    const auto site = weight_cache_site(hidden, streams, rank);
    return {down_sites * site.down_pack + up_sites * site.up_raw + kWeightCacheGuardBytes, up_sites * site.up_pack};
}
// HC sites of a layer stack: one attention mix and one feed-forward mix per layer, and the final mix.
[[nodiscard]] constexpr std::uint64_t weight_cache_sites(std::uint64_t layers) noexcept {
    return layers ? 2U * layers + 1U : 0U;
}

enum class WeightCacheGrantReason : unsigned { granted_full, granted_base, no_demand, no_headroom, over_share };
[[nodiscard]] constexpr const char* weight_cache_grant_reason(WeightCacheGrantReason reason) noexcept {
    switch (reason) {
    case WeightCacheGrantReason::granted_full: return "granted";
    case WeightCacheGrantReason::granted_base: return "granted without the packed up tier";
    case WeightCacheGrantReason::no_demand: return "no cacheable HC weights";
    case WeightCacheGrantReason::no_headroom: return "no memory left after the required reservations";
    case WeightCacheGrantReason::over_share: return "exceeds the optional-image share of the available memory";
    }
    return "unknown";
}
struct WeightCacheGrant {
    std::uint64_t bytes = 0;
    WeightCacheGrantReason reason = WeightCacheGrantReason::no_demand;
    [[nodiscard]] constexpr bool granted() const noexcept { return bytes != 0U; }
};
// The plan's grant. `optional_headroom` is what the device and the host both still have after every required
// reservation and the plan's own headroom (0 when unknown or exhausted). `available` is the memory the plan observed
// before its reservations; an optional image never takes more than the residency share of it
// (PackResidencyBudget::kFreeShare, the same share the other repacked weight images draw from), so later lazy
// growth keeps its room. The full demand is granted when it fits, else the base tier, else nothing.
[[nodiscard]] constexpr WeightCacheGrant plan_weight_cache_grant(const WeightCacheDemand& demand,
                                                                 std::uint64_t optional_headroom,
                                                                 std::uint64_t available) noexcept {
    if (demand.base == 0U) return {0U, WeightCacheGrantReason::no_demand};
    const std::uint64_t share = available / PackResidencyBudget::kFreeShare;
    const std::uint64_t limit = std::min(optional_headroom, share);
    if (demand.packed_up != 0U && demand.full() <= limit) return {demand.full(), WeightCacheGrantReason::granted_full};
    if (demand.base <= limit) return {demand.base, demand.packed_up ? WeightCacheGrantReason::granted_base
                                                                   : WeightCacheGrantReason::granted_full};
    return {0U, demand.base > optional_headroom ? WeightCacheGrantReason::no_headroom : WeightCacheGrantReason::over_share};
}

// The budget the launcher builds the cache under: a declared budget wins (0 declares none), else the plan's grant.
enum class WeightCacheBudgetSource : unsigned { none, declared, plan };
[[nodiscard]] constexpr const char* weight_cache_budget_source_name(WeightCacheBudgetSource source) noexcept {
    switch (source) {
    case WeightCacheBudgetSource::none: return "none";
    case WeightCacheBudgetSource::declared: return "declared";
    case WeightCacheBudgetSource::plan: return "capacity-plan";
    }
    return "none";
}
struct WeightCacheBudget {
    std::uint64_t bytes = 0;
    WeightCacheBudgetSource source = WeightCacheBudgetSource::none;
};
[[nodiscard]] constexpr WeightCacheBudget weight_cache_budget(bool declared, std::uint64_t declared_bytes,
                                                              std::uint64_t plan_grant_bytes) noexcept {
    if (declared) return {declared_bytes, declared_bytes ? WeightCacheBudgetSource::declared : WeightCacheBudgetSource::none};
    if (plan_grant_bytes) return {plan_grant_bytes, WeightCacheBudgetSource::plan};
    return {};
}

// Which tiers a budget funds for the actual slab the launcher found (never more than was asked for).
struct WeightCacheTiers {
    bool base = false, packed_up = false;
    std::uint64_t bytes = 0;
};
[[nodiscard]] constexpr WeightCacheTiers weight_cache_tiers(const WeightCacheDemand& actual, bool want_packed_up,
                                                            std::uint64_t budget_bytes,
                                                            std::uint64_t device_free_bytes) noexcept {
    const std::uint64_t limit = std::min(budget_bytes, device_free_bytes);
    if (actual.base == 0U || actual.base > limit) return {};
    if (want_packed_up && actual.packed_up != 0U && actual.full() <= limit) return {true, true, actual.full()};
    return {true, false, actual.base};
}

// The plan's grant for this process (bytes; 0: none). Written once by the owner of the capacity plan after its
// admission and before the first prompt; read by the launcher when it builds the cache.
[[nodiscard]] inline std::atomic<std::uint64_t>& weight_cache_grant() noexcept {
    static std::atomic<std::uint64_t> bytes{0U};
    return bytes;
}

}  // namespace strix::core::hc
