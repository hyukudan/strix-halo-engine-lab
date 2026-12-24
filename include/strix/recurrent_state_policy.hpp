#pragma once
// Recurrent state storage policy: ONE resolver for the CLI, the server and every backend (HIP, CUDA, host).
// STRIX_RECURRENT_STATE = f32 (EXACT/baseline/unqualified default, incumbent bits) | f16 | bf16 (FAST/TURBO,
// bit-changing: see strix/recurrent_state_type.hpp). Unknown values are rejected (no silent fallback). The resolved
// value is recorded for --print-effective-config through envcfg.
// STRIX_RECURRENT_STATE_ACCUM = row (default for f32 and FAST; incumbent bits of the chosen type) | window (TURBO,
// register-resident FP32 carry across the window, single RNE narrow on store: strix/recurrent_state_type.hpp,
// RecurrentStateCadence). window with an f32 state is the same bits and resolves to row.
// Tier-aware resolution (recurrent_state_policy_for_tier):
//   - EXACT (standard), quality, or baseline=true: strictly f32 + row (incumbent bits; non-f32 / window refused).
//   - FAST: promotes unset storage to bf16 + row (2x smaller state / traffic while preserving route invariance).
//   - TURBO: promotes unset storage to bf16 + window (2x smaller state + register window carry, 1x narrow per commit).
// Explicit STRIX_RECURRENT_STATE / STRIX_RECURRENT_STATE_ACCUM values always override the tier default (subject to
// require_recurrent_state_tier). The tier-less recurrent_state_policy() stays f32 + row by default so unqualified /
// f32-only boundaries fail closed.
#include "strix/core/profile_name.hpp"
#include "strix/env_flags.hpp"
#include "strix/recurrent_state_type.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace strix {

inline constexpr const char* kRecurrentStateEnv = "STRIX_RECURRENT_STATE";
inline constexpr const char* kRecurrentStateAccumEnv = "STRIX_RECURRENT_STATE_ACCUM";
static_assert(std::string_view(kRecurrentStateEnv) == "STRIX_RECURRENT_STATE" &&
              std::string_view(kRecurrentStateAccumEnv) == "STRIX_RECURRENT_STATE_ACCUM",
              "the resolver reads these names as literals (recurrent_state_policy)");

struct RecurrentStatePolicy {
    RecurrentStateType type = RecurrentStateType::f32;
    bool fast = false;              // bit-changing relative to the f32 contract
    const char* origin = "default"; // "default" | "profile" | "explicit"
    RecurrentStateCadence cadence = RecurrentStateCadence::row;  // window: bit-changing relative to the row cadence
};

[[nodiscard]] inline RecurrentStatePolicy recurrent_state_policy_from(const char* raw) {
    RecurrentStatePolicy policy;
    if (raw == nullptr || raw[0] == '\0') return policy;
    const std::string value(raw);
    if (value == "f32") policy.type = RecurrentStateType::f32;
    else if (value == "f16") policy.type = RecurrentStateType::f16;
    else if (value == "bf16") policy.type = RecurrentStateType::bf16;
    else detail::env_reject(kRecurrentStateEnv, raw, "expected one of f32, f16, bf16");
    policy.fast = policy.type != RecurrentStateType::f32;
    policy.origin = "explicit";
    return policy;
}

// Cadence of an already resolved type. Unknown values are rejected; an f32 state has nothing to narrow, so its
// cadence is row whatever was asked (same bits).
[[nodiscard]] inline RecurrentStateCadence recurrent_state_cadence_from(const char* raw, RecurrentStateType type) {
    if (raw == nullptr || raw[0] == '\0') return RecurrentStateCadence::row;
    const std::string value(raw);
    if (value != "row" && value != "window") detail::env_reject(kRecurrentStateAccumEnv, raw, "expected one of row, window");
    return value == "window" && type != RecurrentStateType::f32 ? RecurrentStateCadence::window : RecurrentStateCadence::row;
}
[[nodiscard]] inline RecurrentStatePolicy recurrent_state_policy_from(const char* raw, const char* raw_accum) {
    auto policy = recurrent_state_policy_from(raw);
    policy.cadence = recurrent_state_cadence_from(raw_accum, policy.type);
    return policy;
}

// Process-wide resolution (read once, recorded).
[[nodiscard]] inline RecurrentStatePolicy recurrent_state_policy() {
    static const RecurrentStatePolicy policy = [] {
        // Literal names at the read site: the switch census and the lever registry (tools/levers_registry_gen.py)
        // see only literals, and every bit-changing switch must have its registry row.
        const char* raw = envcfg::text("STRIX_RECURRENT_STATE");
        const char* raw_accum = envcfg::text("STRIX_RECURRENT_STATE_ACCUM");
        const auto resolved = recurrent_state_policy_from(raw, raw_accum);
        envcfg::record(kRecurrentStateEnv, raw, recurrent_state_type_name(resolved.type));
        envcfg::record(kRecurrentStateAccumEnv, raw_accum, recurrent_state_cadence_name(resolved.cadence));
        return resolved;
    }();
    return policy;
}

inline void require_recurrent_state_tier(RecurrentStateType type, profile::Name tier, bool baseline) {
    if (type != RecurrentStateType::f32 &&
        (baseline || (tier != profile::Name::fast && tier != profile::Name::turbo)))
        throw std::invalid_argument(std::string(kRecurrentStateEnv) + "=" + recurrent_state_type_name(type) +
            " requires a FAST or TURBO profile");
}

// The window cadence trades more bits than the stored type alone (its states depend on the commit boundaries): TURBO only.
inline void require_recurrent_state_tier(RecurrentStateType type, RecurrentStateCadence cadence, profile::Name tier,
    bool baseline) {
    require_recurrent_state_tier(type, tier, baseline);
    if (cadence == RecurrentStateCadence::window && (baseline || tier != profile::Name::turbo))
        throw std::invalid_argument(std::string(kRecurrentStateAccumEnv) + "=window requires the TURBO profile");
}

// Whether a recurrence kernel rounds its FP32 register state back through the 16-bit stored codec after every row.
// False for f32 (no narrowing) and for 16-bit window cadence (FP32 carry across the window, single RNE narrow on store).
[[nodiscard]] constexpr bool recurrent_state_rounds_each_row(RecurrentStateType type,
    RecurrentStateCadence cadence) noexcept {
    return type != RecurrentStateType::f32 && cadence == RecurrentStateCadence::row;
}
[[nodiscard]] constexpr bool recurrent_state_rounds_each_row(const RecurrentStatePolicy& policy) noexcept {
    return recurrent_state_rounds_each_row(policy.type, policy.cadence);
}

// Tier-aware policy resolution:
//   - EXACT (standard), quality, or baseline=true: strictly f32 + row; explicit non-f32 or window throws.
//   - FAST (!baseline): promotes unset storage to bf16 + row (2x smaller state, route-invariant across serial/window/cohort).
//   - TURBO (!baseline): promotes unset storage to bf16 + window (2x smaller state + FP32 register carry, 1x narrow per commit).
// Explicit env values override the tier default (e.g. STRIX_RECURRENT_STATE=f32 or STRIX_RECURRENT_STATE_ACCUM=row) and are
// always validated against both the syntax rules and require_recurrent_state_tier.
[[nodiscard]] inline RecurrentStatePolicy recurrent_state_policy_for_tier(profile::Name tier, bool baseline,
    const char* raw, const char* raw_accum) {
    const bool type_explicit = raw != nullptr && raw[0] != '\0';
    const bool accum_explicit = raw_accum != nullptr && raw_accum[0] != '\0';
    // Parse and validate explicit env spellings first so unknown values are rejected in every tier.
    RecurrentStatePolicy policy = recurrent_state_policy_from(raw, raw_accum);
    if (!baseline && !type_explicit && (tier == profile::Name::fast || tier == profile::Name::turbo)) {
        policy.type = RecurrentStateType::bf16;
        policy.fast = true;
        policy.origin = "profile";
    }
    if (policy.type == RecurrentStateType::f32) {
        policy.cadence = RecurrentStateCadence::row;
    } else if (accum_explicit) {
        policy.cadence = recurrent_state_cadence_from(raw_accum, policy.type);
    } else if (!baseline && tier == profile::Name::turbo) {
        policy.cadence = RecurrentStateCadence::window;
    } else {
        policy.cadence = RecurrentStateCadence::row;
    }
    require_recurrent_state_tier(policy.type, policy.cadence, tier, baseline);
    return policy;
}

[[nodiscard]] inline RecurrentStatePolicy recurrent_state_policy_for_tier(profile::Name tier, bool baseline) {
    const char* raw = envcfg::text("STRIX_RECURRENT_STATE");
    const char* raw_accum = envcfg::text("STRIX_RECURRENT_STATE_ACCUM");
    const auto resolved = recurrent_state_policy_for_tier(tier, baseline, raw, raw_accum);
    envcfg::record(kRecurrentStateEnv, raw, recurrent_state_type_name(resolved.type));
    envcfg::record(kRecurrentStateAccumEnv, raw_accum, recurrent_state_cadence_name(resolved.cadence));
    return resolved;
}

// Admission of a route under the window cadence: only kernels that keep the window in FP32 registers and narrow once
// on store implement it. Returns an empty string when admitted, else the observable reason.
[[nodiscard]] inline std::string recurrent_state_cadence_route_refusal(RecurrentStateCadence cadence, bool route_windowed,
    const char* route) {
    if (cadence == RecurrentStateCadence::row || route_windowed) return {};
    return std::string(kRecurrentStateAccumEnv) + "=window refused: route " + route +
        " narrows the recurrent state after every row (no window-accumulate form)";
}

// Admission of a route that has no typed form yet: a 16-bit state may only reach kernels that implement the
// codec (strix/attn_core/recurrent_state.hpp). Returns an empty string when admitted, else the observable reason.
[[nodiscard]] inline std::string recurrent_state_route_refusal(RecurrentStateType type, bool route_typed,
    const char* route) {
    if (type == RecurrentStateType::f32 || route_typed) return {};
    return std::string(kRecurrentStateEnv) + "=" + recurrent_state_type_name(type) + " refused: route " + route +
        " reads/writes the recurrent state as f32 only (no typed form yet)";
}

// Fail closed at application/protocol boundaries whose typed-state contract is
// not qualified. Storage support in a kernel alone does not admit composition.
inline void require_f32_recurrent_state(RecurrentStateType type, const char* route) {
    if (type != RecurrentStateType::f32)
        throw std::invalid_argument(std::string(kRecurrentStateEnv) + "=" + recurrent_state_type_name(type) +
            " refused: " + route + " requires f32 recurrent state");
}

}  // namespace strix
