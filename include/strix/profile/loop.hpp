#pragma once

// --loop off|N|auto (env STRIX_LOOP): the run-time depth of a looped model, one resolver for the strix launcher,
// strix-serve and every engine that reads the environment twin.
//
//   off    the model's native depth (1 for a stock model; Inkling 2 Mini keeps its trained 3 passes)
//   N      N passes over the [loop] range, 1 <= N <= loop.passes_max (a model without [loop] accepts only 1)
//   auto   loop.passes_default under the quality profile, the native depth under every other profile
//
// Precedence: --loop > STRIX_LOOP > presets.quality.loop (quality profile only) > builtin "off". Nothing loops by
// default: no model selects the quality profile by default (presets.default is exact or fast), so every default run
// keeps its native schedule. The plan itself is strix/core/loop_plan.hpp.
#include "strix/core/loop_spec.hpp"
#include "strix/engine_profile.hpp"
#include "strix/lever.hpp"
#include "strix/model_description.hpp"
#include "strix/serve/json.hpp"

#include <array>
#include <optional>
#include <string>
#include <string_view>

namespace strix::profile::loop {

inline constexpr char kEnv[] = "STRIX_LOOP";
inline constexpr char kOption[] = "--loop";
inline constexpr std::array<std::string_view, 2> kWords{"off", "auto"};
inline constexpr lever::ValueDecl kLever{"loop", kEnv, kOption, kWords, 1, 64, "off",
                                          "docs/engine/loop-and-quality.md"};
static_assert(lever::valid_value_decl(kLever));

// --loop-exit off|on (env STRIX_LOOP_EXIT): selective exit of a looped model (LoopPlan::selective). `on` arms the
// threshold recorded in the model's [loop.exit] section; it changes outputs (rows leave the loop early), so it is
// never on by default and is refused when the model declares no exit heads or the depth does not loop.
// Precedence: --loop-exit > STRIX_LOOP_EXIT > builtin "off" (no profile cell).
inline constexpr char kExitEnv[] = "STRIX_LOOP_EXIT";
inline constexpr char kExitOption[] = "--loop-exit";
inline constexpr std::array<std::string_view, 2> kExitWords{"off", "on"};
inline constexpr lever::ValueDecl kExitLever{"loop_exit", kExitEnv, kExitOption, kExitWords, 1, 0, "off",
                                              "docs/engine/loop-and-quality.md"};
static_assert(lever::valid_value_decl(kExitLever));

struct Decision {
    lever::Value value;           // the switch as resolved (word or depth) and its origin
    unsigned passes = 1;          // effective depth over the loop range
    unsigned native = 1;          // the model's native depth
    core::LoopPlan plan{};        // the layer schedule at `passes`
    std::string reason;           // why this depth (one route-line phrase)
    lever::Value exit_value{"off"};  // --loop-exit as resolved; plan.selective() when armed

    [[nodiscard]] bool changes_schedule() const { return passes != native; }
    // Set by a source (option, environment, quality preset) or changing the schedule: launchers add the "loop" member
    // to the effective configuration only then, so every default configuration prints as before.
    [[nodiscard]] bool reported() const {
        return value.origin != lever::ValueOrigin::builtin || exit_value.origin != lever::ValueOrigin::builtin ||
               changes_schedule();
    }
    [[nodiscard]] serve::Json json() const;
    // Launcher inspection cannot claim an unbound schedule was executed.
    void report(serve::Json& config) const;
};

// `option` is the --loop text (nullptr or empty: unset), `env` the STRIX_LOOP text, `profile_cell` the preset's
// loop cell (presets.quality.loop). Throws std::invalid_argument with the reason on a refused value.
[[nodiscard]] Decision resolve(const core::LoopSpec&, Name tier, const char* option, const char* env,
                               std::string_view profile_cell = {});
[[nodiscard]] Decision resolve(const model_description::ModelDescription&, Name tier, const char* option,
                               const char* env, std::string_view profile_cell = {});
// Applies --loop-exit (option text, STRIX_LOOP_EXIT text) to a resolved depth: `on` arms the recorded [loop.exit]
// threshold on d.plan. Throws std::invalid_argument with the reason on a refused value or an unarmable plan.
void resolve_exit(Decision& d, const core::LoopSpec&, const char* option, const char* env);
// Engine side: reads STRIX_LOOP through the recorded environment (--print-effective-config lists it).
[[nodiscard]] Decision from_environment(const core::LoopSpec&, Name tier, std::string_view profile_cell = {});

// Validates a --loop text at parse time (the same parser as every other source).
[[nodiscard]] inline lever::Value parse_value_text(std::string_view text) {
    return lever::parse_value(kLever, text, kOption, lever::ValueOrigin::option);
}
[[nodiscard]] inline lever::Value parse_exit_text(std::string_view text) {
    return lever::parse_value(kExitLever, text, kExitOption, lever::ValueOrigin::option);
}

// The launcher decision, one function for `strix run|serve` and `strix-serve`: the tier (or the model's default tier),
// the --loop text (empty: unset), STRIX_LOOP and presets.quality.loop. Without a description only off/auto/1 pass.
// `exit_option` is the --loop-exit text (empty: unset; STRIX_LOOP_EXIT then).
[[nodiscard]] Decision launch(const model_description::ModelDescription* description, std::optional<Name> tier,
                              std::string_view option, std::string_view exit_option = {});
// A launch through the common launchers (not an inspection) is admitted only at the native schedule until they
// forward a depth adapter: std::invalid_argument naming the depth and the native entry point that executes it
// otherwise. An engine with its own binding resolves the depth itself (strix/serve/loop_cli.hpp).
void admit(const Decision&);

}  // namespace strix::profile::loop
