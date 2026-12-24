#pragma once

#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/serve/cohort_regimes.hpp"

#include <array>
#include <string>
#include <string_view>

namespace strix::qwen {

// Normalize a HIP gcnArchName (e.g. "gfx1151:sramecc-:xnack-") to its base architecture ("gfx1151").
[[nodiscard]] constexpr std::string_view normalize_gpu_arch(std::string_view gpu_arch) noexcept {
    const auto colon = gpu_arch.find(':');
    return colon == std::string_view::npos ? gpu_arch : gpu_arch.substr(0, colon);
}

struct CohortRegimeSeed {
    std::string_view costs{};   // comma-separated tier/width:incumbent_ns:candidate_ns (empty = fail-closed incumbent)
    std::string_view source{};  // e.g. "seeded:gfx1151" when populated, "empty" when unseeded
};

// Declarative per-(model, gpu_arch) seed table for CohortRegimes.
// Only cells backed by verified paired ABBA receipts on the target architecture belong here.
// Unmeasured architectures or models return empty costs (fail-closed to incumbent).
[[nodiscard]] constexpr CohortRegimeSeed default_cohort_regime_seed(
    std::string_view model_name, std::string_view gpu_arch) noexcept {
    const auto arch = normalize_gpu_arch(gpu_arch);
    if (model_name == model_data::qwen4_35b_a3b::name && arch == "gfx1151") {
        // No verified paired ABBA cohort-regime receipt is checked in for (qwen4-35b-a3b, gfx1151) yet.
        // Generate verified entries with:
        //   python3 tools/serve_bench.py --emit-cohort-regime-costs --tier <exact|fast|turbo> \
        //       --model qwen4-35b-a3b --gpu-arch gfx1151 --incumbent off_a.json --candidate on_b.json ...
        return {std::string_view{}, std::string_view{"empty"}};
    }
    return {std::string_view{}, std::string_view{"empty"}};
}

[[nodiscard]] constexpr std::string_view default_cohort_regime_costs(
    std::string_view model_name, std::string_view gpu_arch) noexcept {
    return default_cohort_regime_seed(model_name, gpu_arch).costs;
}

struct CohortRegimeResolution {
    std::string_view mode = "off";
    std::string_view costs_source = "off";  // "off" | "on" | "env" | "seeded:<arch>" | "empty"
    serve::CohortRegimes regimes{};
};

// Pure resolution of CohortRegimes with precedence:
//   (1) baseline / non-qwen4 / quality tier / mode=="off" -> incumbent ("off")
//   (2) mode=="on" -> forced qualification ("on")
//   (3) costs_env non-empty -> manual/CI override ("env")
//   (4) default_cohort_regime_seed(model_name, gpu_arch) non-empty -> architecture seed ("seeded:<arch>")
//   (5) otherwise -> empty fail-closed incumbent ("empty")
// Optional `seed_override` lets host tests verify seeded precedence and selection without fabricating receipts.
[[nodiscard]] inline CohortRegimeResolution resolve_cohort_regimes(
    bool baseline,
    std::string_view model_name,
    profile::Name tier,
    std::string_view mode_env,
    std::string_view costs_env,
    std::string_view gpu_arch = {},
    CohortRegimeSeed seed_override = {}) {
    CohortRegimeResolution out;
    if (baseline || model_name != model_data::qwen4_35b_a3b::name || tier == profile::Name::quality) {
        return out;
    }
    if (mode_env == "off") {
        out.mode = "off";
        out.costs_source = "off";
        out.regimes = serve::CohortRegimes::resolve(mode_env, {}, tier);
        return out;
    }
    if (mode_env == "on") {
        out.mode = "on";
        out.costs_source = "on";
        out.regimes = serve::CohortRegimes::resolve(mode_env, {}, tier);
        return out;
    }
    if (!mode_env.empty() && mode_env != "auto") {
        // Delegate to CohortRegimes::resolve to preserve its exact invalid_argument error message.
        static_cast<void>(serve::CohortRegimes::resolve(mode_env, {}, tier));
    }
    out.mode = "auto";
    std::string_view effective_costs{};
    if (!costs_env.empty()) {
        effective_costs = costs_env;
        out.costs_source = "env";
    } else {
        const auto seed = !seed_override.costs.empty()
            ? seed_override
            : default_cohort_regime_seed(model_name, gpu_arch);
        if (!seed.costs.empty()) {
            effective_costs = seed.costs;
            out.costs_source = seed.source.empty() ? std::string_view{"seeded"} : seed.source;
        } else {
            out.costs_source = "empty";
        }
    }
    out.regimes = serve::CohortRegimes::resolve(mode_env, effective_costs, tier);
    return out;
}

inline constexpr std::array<unsigned, 5U> kCohortRegimeSummaryWidths = {4U, 8U, 16U, 32U, 64U};

[[nodiscard]] inline std::string format_cohort_regime_summary(const serve::CohortRegimes& regimes) {
    std::string out;
    for (const unsigned w : kCohortRegimeSummaryWidths) {
        if (!out.empty()) out += ',';
        out += 'C';
        out += std::to_string(w);
        out += '=';
        out += serve::cohort_regime_name(regimes.select(w));
    }
    return out;
}

}  // namespace strix::qwen
