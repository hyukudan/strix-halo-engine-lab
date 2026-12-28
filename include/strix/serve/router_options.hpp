#pragma once

// strix-router command line: ONE option table for the router binary and for the launchers that start it
// (`strix serve MODEL --pair ...`, `strix-serve --model MODEL --pair ...`), and the policy presets.
//
// The launchers own the endpoints, the model admission and inspection (`--listen`, `--replica`, `--pair`,
// `--description`, `--profile`, `--print-effective-config`); every other router option is a placement policy or a
// tuning value that a launcher forwards to the router unchanged, so a pair launch reaches every router switch the
// direct router invocation has. The parser of the values is src/serve/router_cli.cpp (strix_serve); this header is
// standard-library only so the launcher library can validate names without linking the router.
//
// Presets (`--preset NAME`, also `--preset=NAME`):
//   incumbent  the earlier placement: count requests, no idle-peer guard, no slot cap, no KV reservation.
//   optimal    the default: --work-aware=priced --idle-peer-guard --slot-cap, and the KV credit the workers
//              publish, adopted only
//              while every healthy worker publishes it (`--kv-bytes-per-token worker` restricted so that a worker
//              without a published layout is never excluded). An explicit switch of the same policy wins over the
//              preset whatever its position on the command line, so `--preset optimal --no-slot-cap` is the preset
//              without the cap. `--preset incumbent` (and each `--no-*` switch) restores the earlier placement.

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::serve::router_options {

struct Option {
    std::string_view name;
    bool takes_value;  // the next argument (or `--name=value`) is its value
    bool forwarded;    // a launcher passes it to the router; false: the launcher owns it
};

inline constexpr Option kOptions[] = {
    // Owned by the launchers (endpoints, admission, inspection).
    {"--listen", true, false},
    {"--replica", true, false},
    {"--pair", false, false},
    {"--print-effective-config", false, false},
    {"--description", true, false},
    {"--profile", true, false},
    // Policy preset and placement admission form.
    {"--preset", true, true},
    {"--adaptive-cluster", true, true},
    {"--placement", true, true},
    {"--allow-heterogeneous", false, true},
    // Placement policies (each has an on and an off switch).
    {"--work-aware", false, true},
    {"--work-aware=tokens", false, true},
    {"--work-aware=priced", false, true},
    {"--no-work-aware", false, true},
    {"--idle-peer-guard", false, true},
    {"--no-idle-peer-guard", false, true},
    {"--slot-cap", false, true},
    {"--no-slot-cap", false, true},
    {"--session-escape-when-full", false, true},
    {"--no-session-escape-when-full", false, true},
    // Policy and tuning values.
    {"--guard-min-prefix-tokens", true, true},
    {"--guard-cost-ratio", true, true},
    {"--max-queued", true, true},
    {"--queue-timeout-ms", true, true},
    {"--queue-aging-tokens-per-ms", true, true},
    {"--cohort-dilation", true, true},
    {"--estimator-warmup-samples", true, true},
    {"--estimator-stale-placements", true, true},
    {"--kv-bytes-per-token", true, true},
    {"--poll-ms", true, true},
    {"--connect-timeout-ms", true, true},
    {"--idle-timeout-s", true, true},
    {"--block-bytes", true, true},
    {"--affinity-entries", true, true},
    {"--max-connections", true, true},
    {"--status-target", true, true},
};

enum class Preset : std::uint8_t { incumbent, optimal };

[[nodiscard]] constexpr std::string_view preset_name(Preset preset) noexcept {
    return preset == Preset::optimal ? "optimal" : "incumbent";
}

[[nodiscard]] inline Preset parse_preset(std::string_view word) {
    if (word == "optimal" || word == "default") return Preset::optimal;
    if (word == "incumbent") return Preset::incumbent;
    throw std::invalid_argument("--preset: expected optimal or incumbent");
}

// The table row of `arg`: an exact name, or `--name=value` of an option that takes a value (the value is returned
// in `inline_value`). nullptr: not a router option.
[[nodiscard]] inline const Option* find(std::string_view arg, std::optional<std::string_view>* inline_value = nullptr) {
    for (const auto& option : kOptions)
        if (arg == option.name) return &option;
    if (const auto eq = arg.find('='); eq != std::string_view::npos) {
        const auto name = arg.substr(0, eq);
        for (const auto& option : kOptions)
            if (option.takes_value && name == option.name) {
                if (inline_value) *inline_value = arg.substr(eq + 1);
                return &option;
            }
    }
    return nullptr;
}

// Launcher side: the router arguments of a pair launch, in order and unchanged. Every argument must be a forwarded
// option of the table with its value present; an option the launcher owns, an unknown option or a missing value is
// refused by name. The router checks the values themselves (and `--print-effective-config` shows the result).
[[nodiscard]] inline std::vector<std::string> launcher_arguments(std::span<const std::string> args) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::optional<std::string_view> inline_value;
        const auto* option = find(args[i], &inline_value);
        if (!option)
            throw std::invalid_argument("--pair routes to running workers: '" + args[i] +
                "' is not a strix-router option (engine options go to the workers)");
        if (!option->forwarded)
            throw std::invalid_argument("--pair: " + std::string(option->name) + " is set by the launcher itself");
        out.push_back(args[i]);
        if (option->takes_value && !inline_value) {
            if (i + 1 >= args.size()) throw std::invalid_argument(std::string(option->name) + ": missing value");
            out.push_back(args[++i]);
        }
    }
    return out;
}

} // namespace strix::serve::router_options
