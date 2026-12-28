#pragma once

// Unified flat-key serve.toml option tables shared by `strix serve` (src/cli/cli.cpp) and
// `strix-serve` (src/serve/run.cpp). Keeping one definition prevents key drift between the
// unified CLI entrypoint and the shared serving shell.

#include "strix/serve/serve_config.hpp"
#include "strix/session/kv_precision.hpp"

#include <array>
#include <cstddef>

namespace strix::serve::config_file {

inline constexpr std::array<Option, 25> kCliServeConfigOptions = {{
    {"model", "--model", Kind::value},
    {"bind", "--bind", Kind::value},
    {"host", "--bind", Kind::value},
    {"port", "--port", Kind::value},
    {"profile", "--profile", Kind::value},
    {"backend", "--backend", Kind::value},
    {"asset", "--asset", Kind::path},
    {"device_count", "--device-count", Kind::value},
    {"concurrency", "--concurrency", Kind::value},
    {"placement", "--placement", Kind::value},
    {"placement_prompt_rows", "--placement-prompt-rows", Kind::value},
    {"topology", "--topology", Kind::path},
    {"rank", "--rank", Kind::value},
    {"pair_mode", "--pair-mode", Kind::value},
    {"rot_lut", "--rot-lut", Kind::value},
    {"native_profile", "--native-profile", Kind::flag},
    {"prefix_cache_intermediate_limit", "--prefix-cache-intermediate-limit", Kind::value},
    {"all_on", "--all-on", Kind::flag},
    {"all_on_band", "--all-on-band", Kind::value},
    {"moe_topk", "--moe-topk", Kind::value},
    {"moe_norm_scale", "--moe-norm-scale", Kind::value, 0, {}, "--moe-topk"},
    {"loop", "--loop", Kind::value},
    {"loop_exit", "--loop-exit", Kind::value},
    {"vision", "--vision", Kind::path},
    session::kv_precision::kServeConfigOption,
}};

inline constexpr std::array<Option, 3> kShellOnlyServeConfigOptions = {{
    {"registry_root", "--registry-root", Kind::path},
    {"registry", "--registry", Kind::path},
    {"description", "--description", Kind::value},
}};

inline constexpr auto kShellServeConfigOptions = []() constexpr {
    std::array<Option, kCliServeConfigOptions.size() + kShellOnlyServeConfigOptions.size()> merged{};
    std::size_t out = 0;
    for (const auto& opt : kCliServeConfigOptions) merged[out++] = opt;
    for (const auto& opt : kShellOnlyServeConfigOptions) merged[out++] = opt;
    return merged;
}();

}  // namespace strix::serve::config_file
