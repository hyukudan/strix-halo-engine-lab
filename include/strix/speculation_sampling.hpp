#pragma once

#include "strix/speculation_rng.hpp"

#include <cstdint>
#include <span>

namespace strix {

// The legacy identity uses the platform's long-double format (80-bit x87 on GCC/Linux, binary64 on
// MSVC), so the same request can sample different tokens across platforms. The binary64_v1 identity
// defines the arithmetic for supplied probability rows and is platform independent; it is the
// default for new requests. Legacy stays selectable explicitly (a request that must keep the bits of
// an older run sets probability_identity = legacy). The identity is not persisted in any saved state.
enum class SpeculationProbabilityIdentity : std::uint8_t {
    legacy,
    binary64_v1,
};

inline constexpr SpeculationProbabilityIdentity kDefaultSpeculationProbabilityIdentity =
    SpeculationProbabilityIdentity::binary64_v1;

// Receipt/diagnostic name of an identity.
[[nodiscard]] constexpr const char* speculation_probability_identity_name(
    SpeculationProbabilityIdentity identity) noexcept {
    return identity == SpeculationProbabilityIdentity::binary64_v1 ? "binary64-v1" : "legacy-long-double";
}

struct SpeculativeSamplingStepRequest {
    std::span<const double> target_probabilities;
    std::span<const double> draft_probabilities;
    std::uint32_t draft_token = 0;
    SpeculationRngIdentity rng;
    std::uint64_t absolute_position = 0;
    std::uint32_t acceptance_draw_index = 0;
    std::uint32_t residual_draw_index = 0;
    SpeculationProbabilityIdentity probability_identity = kDefaultSpeculationProbabilityIdentity;
};

struct SpeculativeSamplingStepResult {
    bool accepted = false;
    bool used_residual = false;
    std::uint32_t token = 0;
    double acceptance_probability = 0.0;
    double acceptance_uniform = 0.0;
    double residual_mass = 0.0;
    double residual_uniform = 0.0;
};

[[nodiscard]] std::uint32_t sample_speculation_target_token(
    std::span<const double> target_probabilities,
    const SpeculationRngIdentity& rng,
    std::uint64_t absolute_position,
    std::uint32_t draw_index = 0,
    SpeculationProbabilityIdentity probability_identity = kDefaultSpeculationProbabilityIdentity);

[[nodiscard]] SpeculativeSamplingStepResult
verify_speculative_sample(
    const SpeculativeSamplingStepRequest& request);

}  // namespace strix
