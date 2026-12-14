#pragma once

#include "strix/moe/slot_capacity.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MOE_EXPANSION_HD __host__ __device__
#else
#define STRIX_MOE_EXPANSION_HD
#endif

namespace strix::moe {

enum class NormScale : std::uint8_t { none, eq4 };

// An empty extension is the original execution contract, including its hashes.
// The checkpoint width never changes. This value travels with the target plan.
struct Expansion {
    std::uint32_t trained_k = 0;
    std::uint32_t executed_k = 0;
    NormScale scale = NormScale::none;

    [[nodiscard]] constexpr bool active() const noexcept { return executed_k != 0U; }
    constexpr bool operator==(const Expansion&) const = default;
};

// Tag the target's ordered FP32 full-softmax form. Widths are checked before
// encoding. The parent execution identity already binds the model and kernels.
[[nodiscard]] constexpr std::uint64_t expansion_identity(Expansion plan) noexcept {
    if (!plan.active()) return 0U;
    return 0x4d4f450001000000ULL | (std::uint64_t{plan.trained_k} << 16U) |
        (std::uint64_t{plan.executed_k} << 8U) | static_cast<std::uint8_t>(plan.scale);
}

inline constexpr std::string_view expansion_marker = ".expand-v1-";
[[nodiscard]] inline std::string expansion_kernel_tag(Expansion plan) {
    if (!plan.active()) return {};
    return std::string(expansion_marker) + std::to_string(plan.trained_k) + "-" +
        std::to_string(plan.executed_k) + (plan.scale == NormScale::eq4 ? "-eq4" : "-plain");
}

[[nodiscard]] inline bool expansion_kernel_matches(std::string_view id, Expansion plan) {
    const auto at = id.find(expansion_marker);
    if (!plan.active()) return at == id.npos;
    if (at == id.npos || id.find(expansion_marker, at + 1U) != id.npos) return false;
    const auto end = id.find('.', at + 1U);
    return id.substr(at, end - at) == expansion_kernel_tag(plan);
}

// The experiment has a finite width inventory. An explicit native width is a
// bypass even if the caller requested scaling. Validate before narrowing.
[[nodiscard]] constexpr Expansion resolve_expansion(std::uint64_t trained, std::uint64_t requested,
    std::uint64_t experts, NormScale scale, std::uint32_t path_limit = kMaxExpandedTopK) {
    if (scale != NormScale::none && scale != NormScale::eq4)
        throw std::invalid_argument("MoE norm scale must be none or eq4");
    if (!trained || trained > experts)
        throw std::invalid_argument("MoE expansion requires a routed stage with a valid trained width");
    if (requested < trained)
        throw std::invalid_argument("MoE top-k reduction below the trained width is unsupported");
    if (requested > experts)
        throw std::invalid_argument("MoE top-k exceeds the number of routed experts");
    if (requested > kMaxExpandedTopK || requested > path_limit)
        throw std::invalid_argument("MoE top-k exceeds the supported slot capacity (at most 16)");
    if (requested == trained) return {};
    if (requested > 2U * trained || (requested != 10U && requested != 12U && requested != 16U))
        throw std::invalid_argument("MoE expansion admits 10, 12 or 16 slots up to twice the trained width");
    return {static_cast<std::uint32_t>(trained), static_cast<std::uint32_t>(requested), scale};
}

[[nodiscard]] constexpr std::uint64_t execution_top_k(Expansion plan, std::uint64_t trained,
                                                     std::uint64_t experts) {
    if (plan == Expansion{}) return trained;
    if (plan.trained_k != trained || resolve_expansion(trained, plan.executed_k, experts, plan.scale) != plan)
        throw std::invalid_argument("MoE expansion differs from the trained router or is not canonical");
    return plan.executed_k;
}

struct RouteMass {
    float trained = 0.0F;
    float selected = 0.0F;
    float alpha = 1.0F;
};

// Ebing & Glavaš, Eq. 4 (arXiv:2612.13386). The inputs are the selected
// probabilities of ONE full FP32 softmax, still in rank order. Accumulate
// the prefix before any output reordering. No shared gate, residual or
// subsequent normalization participates. This function only runs on expansion.
[[nodiscard]] STRIX_MOE_EXPANSION_HD inline bool finalize_expanded_route(
    Expansion plan, std::uint32_t experts, const std::uint32_t* ids, const float* ranked,
    float* weights, RouteMass& mass) noexcept {
    mass = {};
    if (!plan.trained_k || plan.trained_k >= plan.executed_k || plan.executed_k > kMaxExpandedTopK ||
        plan.executed_k > experts || (plan.scale != NormScale::none && plan.scale != NormScale::eq4)) return false;
    for (std::uint32_t j = 0; j < plan.executed_k; ++j) {
        const float p = ranked[j];
        if (ids[j] >= experts || !(p >= 0.0F && p <= 1.0F) || (j && p > ranked[j - 1U])) return false;
        for (std::uint32_t i = 0; i < j; ++i)
            if (ids[i] == ids[j]) return false;
        mass.selected = mass.selected + p;
        if (j + 1U == plan.trained_k) mass.trained = mass.selected;
    }
    if (!(mass.trained > 0.0F)) return false;
    if (plan.scale == NormScale::eq4) {
        mass.alpha = mass.selected / (mass.trained < 1e-8F ? 1e-8F : mass.trained);
        // The ranked prefix has at least the mean probability of the full
        // selection. Allow FP32 rounding of the 16 additions and division.
        const float limit = static_cast<float>(plan.executed_k) / static_cast<float>(plan.trained_k);
        if (!(mass.alpha >= 1.0F && mass.alpha <= limit + 0x1p-17F)) return false;
    }
    for (std::uint32_t j = 0; j < plan.executed_k; ++j) {
        const float normalized = ranked[j] / mass.selected;
        weights[j] = plan.scale == NormScale::eq4 ? normalized * mass.alpha : normalized;
    }
    return true;
}

}  // namespace strix::moe

#undef STRIX_MOE_EXPANSION_HD
