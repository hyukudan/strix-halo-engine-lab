#pragma once

#include "strix/engine_profile.hpp"
#include "strix/serve/cohort_decode.hpp"

#include <array>
#include <cstdio>
#include <string_view>

namespace strix::serve {

// One switch for phase-program co-forward on every engine (PhaseProgram, CohortBackend::phase_program). Each pass
// keeps its solo bits, but the decode width a token sees depends on arrivals (a prefilling lane leaves the decode
// round), so the served bits follow arrival timing: the lever is bit_changing, FAST / TURBO only, and EXACT never
// runs it. No column is a default: no staggered-arrival timing receipt qualifies one yet.
inline constexpr auto kCoForwardControl = "STRIX_SERVE_CO_FORWARD";
inline constexpr std::string_view kCoForwardIdentity = "serve-phase-programs@1";
inline constexpr std::string_view kCoForwardReceipt = "strix-serve-co-forward/v1";
inline constexpr std::array<profile::Lever, 1> kCoForwardLevers{{
    {.name = "serve-co-forward", .env = kCoForwardControl, .option = "",
     .value = {"", "1", "", "1"}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "requires a staggered-arrival served timing receipt per engine",
     .omit_builtin_fingerprint = true,
     .identity = {{{"0", "serve-separate-prompt-passes@1"}, {"1", kCoForwardIdentity}}},
     .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true},
}};
inline constexpr profile::Engine kCoForwardProfile{
    "serve-co-forward", "", kCoForwardLevers, false, "serve-co-forward-v1",
};

[[nodiscard]] constexpr bool co_forward_tier(profile::Name tier) noexcept {
    return tier == profile::Name::fast || tier == profile::Name::turbo;
}

// True when the tier is FAST or TURBO and STRIX_SERVE_CO_FORWARD=1 resolves through the profile resolver.
[[nodiscard]] inline bool co_forward_requested(profile::Name tier, const profile::Lookup& source = {}) {
    if (!co_forward_tier(tier)) return false;
    if (!envcfg::parse_flag(profile::environment(source, kCoForwardControl), false, EnvFlagMatch::exact)) return false;
    profile::Inputs inputs;
    inputs.profile = tier;
    inputs.env = [&source](const char* key) { return profile::environment(source, key); };
    const auto candidate = profile::resolve(kCoForwardProfile, inputs);
    const auto* entry = candidate.find(kCoForwardLevers.front().name);
    return entry && entry->value == "1";
}

// The engine's phase-program bounds, enabled when the switch resolves for its tier.
[[nodiscard]] inline PhaseProgram co_forward_phase_program(profile::Name tier, PhaseProgram bounds,
                                                           const profile::Lookup& source = {}) {
    bounds.enabled = co_forward_requested(tier, source);
    return bounds;
}

// One receipt line per requested engine: which programs a co-forward step runs, and whether the cohort bound them
// (bound = its forward_prompt_rows().phase_programs). Generic phase programs can leave the first id to decode.
// A one-lane cohort or a decoder with its own incompatible co-forward trait can decline the generic program.
inline void print_co_forward_receipt(std::FILE* out, std::string_view engine, const PhaseProgram& program, bool bound) {
    if (!program.enabled) return;
    std::fprintf(out, "%.*s engine=%.*s route=%.*s bound=%d piece_rows=%u prompt_rows=%llu\n",
                 static_cast<int>(kCoForwardReceipt.size()), kCoForwardReceipt.data(),
                 static_cast<int>(engine.size()), engine.data(),
                 static_cast<int>(kCoForwardIdentity.size()), kCoForwardIdentity.data(), bound ? 1 : 0,
                 program.piece_rows, static_cast<unsigned long long>(program.prompt_rows));
}

}  // namespace strix::serve
