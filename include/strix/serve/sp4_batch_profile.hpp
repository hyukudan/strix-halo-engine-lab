#pragma once

#include "strix/engine_profile.hpp"
#include "strix/serve/resident_dense_policy.hpp"

namespace strix::serve {

inline constexpr char kSp4BatchDenseIdentity[] = "sp4t-attention-cohort@1";

inline constexpr profile::Lever kSp4BatchDenseLever{
    .name = kSp4BatchDenseIdentity, .env = "STRIX_HIP_SP4_BATCH_DENSE", .option = "",
    .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing,
    .runnable = {false, true, false, true}, .target = "1", .off = "0",
    .source = "explicit HIP FAST/TURBO candidate for live cohorts with resident SP4 attention weights",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "v1"}, {"1", kSp4BatchDenseIdentity}}},
    .omit_builtin_ladder = true,
};

[[nodiscard]] inline ResidentSp4CohortPolicy sp4_batch_dense_policy(const profile::Resolution& tier, bool hip) {
    const auto* entry = tier.find(kSp4BatchDenseLever.name);
    if (!hip || (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo) ||
        !entry || entry->value == "0" || entry->value == "off") return {};
    if (entry->value != "1") throw std::invalid_argument("STRIX_HIP_SP4_BATCH_DENSE requires 1 or 0");
    return {.batched = true};
}

[[nodiscard]] constexpr ResidentSp4CohortPolicy bind_sp4_batch_dense_policy(ResidentSp4CohortPolicy policy,
    bool request_weights, bool decode_only, bool packed, bool tensor_attention, bool integer_attention, unsigned lanes) {
    return {policy.batched && request_weights && decode_only && packed && !tensor_attention && !integer_attention &&
            lanes > 1U};
}

[[nodiscard]] constexpr const char* sp4_request_weight_name(ResidentCompactWeights format) {
    if (format == ResidentCompactWeights::sp4_dense) return kSp4BatchDenseIdentity;
    return format == ResidentCompactWeights::all ? "sp4t-attn" : "incumbent";
}

}  // namespace strix::serve
