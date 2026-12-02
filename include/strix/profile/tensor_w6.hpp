#pragma once

#include "strix/profile/tensor_weights.hpp"

namespace strix::profile {

inline constexpr std::string_view kTensorW6Identity = "tensor-q6p32-a16@1";

[[nodiscard]] constexpr Lever tensor_w6_lever(std::string_view name, std::string_view env,
    std::span<const LadderRow> bands, std::string_view identity = kTensorW6Identity) {
    auto lever = tensor_weight_lever(name, env, identity, bands);
    lever.value[static_cast<unsigned>(Name::fast)] = "";
    lever.ready[static_cast<unsigned>(Name::fast)] = false;
    lever.runnable[static_cast<unsigned>(Name::fast)] = false;
    lever.source = "Requires TURBO Gate v2 and a same-device workload timing per backend";
    return lever;
}

[[nodiscard]] inline bool tensor_w6_selected(const Resolution& tier, std::string_view name) {
    const auto* entry = tier.find(name);
    if (!entry || entry->value == "0" || entry->value == "off") return false;
    if (entry->value != "1" || tier.profile != Name::turbo)
        throw std::invalid_argument(std::string(name) + " requires value 1 under TURBO");
    return true;
}

struct TensorW6Weights : TensorWeights {
    bool w6_head{}, w6_attention{};
    bool attention_candidate{};
    bool w6_tiled_attention{};
    lowprec::TensorSchedule draft_schedule{};
};

struct HipTensorW6Levers {
    std::string_view tiled_attention, draft_split_k4;
    bool backend_is_hip{};
};

// The model supplies role names. All consumers use the same tier admission
// and activation conflict policy before allocating any resident image.
[[nodiscard]] inline TensorW6Weights apply_tensor_w6(const TensorWeights& baseline, const Resolution& tier,
    std::string_view head,
    std::string_view attention, std::string_view draft, std::string_view attention_schedule = {},
    HipTensorW6Levers hip = {}) {
    TensorW6Weights weights{baseline};
    weights.w6_head = tensor_w6_selected(tier, head);
    const auto select_hip = [&](std::string_view name) {
        const auto* entry = tier.find(name);
        if (!entry || entry->value == "0" || entry->value == "off") return false;
        if (!hip.backend_is_hip || entry->value != "1" || (tier.profile != Name::fast && tier.profile != Name::turbo))
            throw std::invalid_argument(std::string(name) + " requires HIP and value 1 under FAST or TURBO");
        return true;
    };
    weights.w6_tiled_attention = select_hip(hip.tiled_attention);
    weights.w6_attention = tensor_w6_selected(tier, attention) || weights.w6_tiled_attention;
    if (weights.activation8 && (weights.w6_head || weights.w6_attention))
        throw std::invalid_argument("8-bit activation images conflict with W6 target weights");
    constexpr auto w6 = lowprec::TensorWeight::w6_group32;
    if (weights.w6_head) weights.head = w6;
    if (weights.w6_attention) weights.qkvr = weights.wo = w6;
    if (tensor_w6_selected(tier, draft)) weights.drafter = w6;
    if (select_hip(hip.draft_split_k4)) {
        weights.drafter = w6;
        weights.draft_schedule = lowprec::TensorSchedule::w6_draft_split_k4;
    }
    if (const auto* schedule = tier.find(attention_schedule); schedule && schedule->value != "0" &&
        schedule->value != "off") {
        if (schedule->value != "1" || (tier.profile != Name::fast && tier.profile != Name::turbo))
            throw std::invalid_argument(std::string(attention_schedule) + " requires value 1 under FAST or TURBO");
        weights.attention_candidate = weights.qkvr == lowprec::TensorWeight::e4m3_row || weights.qkvr == w6 ||
                                      weights.wo == lowprec::TensorWeight::e4m3_row || weights.wo == w6;
    }
    return weights;
}

} // namespace strix::profile
