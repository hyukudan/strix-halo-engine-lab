#pragma once

#include "hc_geometry.hpp"
#include "strix/core/hc_weight_cache_plan.hpp"

#include <cstdint>
#include <span>

namespace strix::core::hc {

// Residency-bound prefill HC weight cache entry: keyed by the immutable model
// tensor's device address AND allocation generation so freed/reused addresses
// (e.g. unit-test buffers or reloaded models) can never falsely hit.
struct WeightBankEntry {
    std::uintptr_t source = 0;
    std::uint64_t generation = 0;
    const void* cached = nullptr;
};

[[nodiscard]] constexpr std::uint64_t align_slab_bytes(std::uint64_t bytes, std::uint64_t alignment = 256U) noexcept {
    return alignment ? (bytes + alignment - 1U) / alignment * alignment : bytes;
}

template <class Geometry>
struct PrefillWeightPackLayout {
    static constexpr std::uint64_t down_raw_bytes =
        std::uint64_t{Geometry::rank} * Geometry::stages * 34U;
    static constexpr std::uint64_t down_pack_bytes = Geometry::down_pack_halves * 2U;
    static constexpr std::uint64_t down_slot_bytes = align_slab_bytes(down_pack_bytes, 256U);
    static constexpr std::uint64_t up_raw_bytes =
        std::uint64_t{Geometry::streams} * Geometry::hidden * Geometry::rank_blocks * 34U;
    static constexpr std::uint64_t up_slot_bytes = align_slab_bytes(up_raw_bytes, 256U);
    // Optional tier: the FP16 up operand of the out16 kernel (hcw_pack_up_kernel's image, Geometry::up_pack_halves).
    static constexpr std::uint64_t up_pack_bytes = Geometry::up_pack_halves * 2U;
    static constexpr std::uint64_t up_pack_slot_bytes = align_slab_bytes(up_pack_bytes, 256U);

    static constexpr std::uint64_t slab_bytes(std::uint64_t down_count, std::uint64_t up_count) noexcept {
        return down_count * down_slot_bytes + up_count * up_slot_bytes;
    }
    // What the launcher asks the budget for: the base slab plus the pack kernels' guard word, and the packed up tier.
    static constexpr WeightCacheDemand demand(std::uint64_t down_count, std::uint64_t up_count) noexcept {
        if (!down_count && !up_count) return {};
        return {slab_bytes(down_count, up_count) + kWeightCacheGuardBytes, up_count * up_pack_slot_bytes};
    }
    // The capacity plan prices the same slots from the model's dimensions alone.
    static_assert(weight_cache_site(Geometry::hidden, Geometry::streams, Geometry::rank).down_pack == down_slot_bytes &&
                  weight_cache_site(Geometry::hidden, Geometry::streams, Geometry::rank).up_raw == up_slot_bytes &&
                  weight_cache_site(Geometry::hidden, Geometry::streams, Geometry::rank).up_pack == up_pack_slot_bytes,
                  "the capacity plan and the compiled layout agree on every slot");
};

[[nodiscard]] inline const void* find_weight_entry(std::span<const WeightBankEntry> entries,
                                                   std::uintptr_t source,
                                                   std::uint64_t generation) noexcept {
    if (!source || !generation) return nullptr;
    for (const auto& entry : entries)
        if (entry.source == source && entry.generation == generation) return entry.cached;
    return nullptr;
}

// Admission of the residency weight cache. No byte figure is compiled in: the budget is the
// capacity plan's grant (strix/core/hc_weight_cache_plan.hpp, from the memory left after every
// required reservation) or the operator's declaration (STRIX_QPF2K_HC_WEIGHT_CACHE_BYTES, which
// wins), and the free figure is the device's own report at build time. Without either the cache
// is not built and the per-call pack/copy runs as before, so context, slots and lazy growth are
// never reduced for it.
enum class WeightCacheAdmission : unsigned { admitted, empty, no_budget, over_budget, over_free };

[[nodiscard]] constexpr WeightCacheAdmission weight_cache_admission(std::uint64_t bytes,
                                                                    std::uint64_t budget_bytes,
                                                                    std::uint64_t device_free_bytes) noexcept {
    if (bytes == 0U) return WeightCacheAdmission::empty;
    if (budget_bytes == 0U) return WeightCacheAdmission::no_budget;
    if (bytes > budget_bytes) return WeightCacheAdmission::over_budget;
    if (bytes > device_free_bytes) return WeightCacheAdmission::over_free;
    return WeightCacheAdmission::admitted;
}

[[nodiscard]] constexpr const char* weight_cache_admission_reason(WeightCacheAdmission admission) noexcept {
    switch (admission) {
    case WeightCacheAdmission::admitted: return "admitted";
    case WeightCacheAdmission::empty: return "no cacheable weights";
    case WeightCacheAdmission::no_budget: return "no byte budget granted or declared";
    case WeightCacheAdmission::over_budget: return "exceeds the byte budget";
    case WeightCacheAdmission::over_free: return "exceeds the device's free memory";
    }
    return "unknown";
}

}  // namespace strix::core::hc
