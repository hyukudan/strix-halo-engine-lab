#pragma once

// Conditional forecast evidence for both block and chained proposals.
#include "strix/spec/verify_width_optimizer.hpp"

#include <cstddef>
#include <string>

namespace strix::spec::dflash {

// Report conditional evidence at the pass's one-based depth, including any verified carry.
// Leave unobserved depths out. They cannot be treated as failures in a survival curve.
[[nodiscard]] inline std::string survival_depth_json(const DraftSurvivalCalibration::Stats& stats) {
    std::string out = "[";
    for (std::size_t j = 0; j < stats.by_depth.size(); ++j) {
        const auto& d = stats.by_depth[j];
        if (!d.reached) continue;
        if (out.size() > 1U) out += ',';
        out += "{\"depth\":" + std::to_string(j + 1U) + ",\"reached\":" + std::to_string(d.reached) +
            ",\"accepted\":" + std::to_string(d.accepted) + ",\"adjusted\":" + std::to_string(d.adjusted) +
            ",\"prior_sum\":" + std::to_string(d.prior_sum) + ",\"forecast_sum\":" + std::to_string(d.forecast_sum) +
            ",\"prior_squared_error\":" + std::to_string(d.prior_squared_error) +
            ",\"squared_error\":" + std::to_string(d.squared_error) + "}";
    }
    return out + ']';
}

[[nodiscard]] inline std::string survival_evidence_fields(const DraftSurvivalCalibration::Stats& stats) {
    return "\"passes\":" + std::to_string(stats.passes) + ",\"reached\":" + std::to_string(stats.reached) +
        ",\"accepted\":" + std::to_string(stats.accepted) +
        ",\"prior_squared_error\":" + std::to_string(stats.prior_squared_error) +
        ",\"squared_error\":" + std::to_string(stats.squared_error) +
        ",\"by_depth\":" + survival_depth_json(stats);
}

}  // namespace strix::spec::dflash
