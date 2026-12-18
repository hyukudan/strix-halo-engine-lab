#pragma once

#include "strix/model_description.hpp"
#include "strix/serve/api.hpp"
#include "strix/token_sampling.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace strix::serve {

// Omission and an explicit zero are different wire values. A route may pin
// greedy selection even with filters, or let the API infer a temperature.
enum class FilterTemperature { infer, greedy };

inline void apply_filter_temperature(ApiConfig& config, FilterTemperature mode) {
    config.infer_filter_temperature = mode == FilterTemperature::infer;
    if (mode == FilterTemperature::greedy) config.default_temperature = 0.0;
}

// Project a startup sampler onto the API before request overrides. Keep the
// seed even when it is zero, and retain the startup sampler's float rounding.
inline void apply_sampling_defaults(ApiConfig& config, const TokenSamplingPolicy& policy,
                                    FilterTemperature mode = FilterTemperature::greedy,
                                    bool explicit_temperature = false) {
    apply_filter_temperature(config, mode);
    if (mode == FilterTemperature::greedy || policy.temperature != 0.0F || explicit_temperature)
        config.default_temperature = policy.temperature;
    config.default_top_p = policy.top_p;
    config.default_top_k = policy.top_k;
    config.default_min_p = policy.min_p;
    config.default_seed = policy.seed;
    config.float_sampling_parameters = true;
}

// A deployment-supplied default has precedence. ApiService still applies explicit request fields.
inline void apply_model_sampling_defaults(ApiConfig& config, double temperature, double top_p, double min_p) {
    if (!config.default_temperature) config.default_temperature = temperature;
    if (!config.default_top_p) config.default_top_p = top_p;
    if (!config.default_min_p) config.default_min_p = min_p;
}

inline void apply_model_sampling_defaults(ApiConfig& config, const model_description::ModelDescription& model) {
    const auto apply_real = [&](std::optional<double>& target, const char* key, double minimum, double maximum,
                                bool open_minimum = false) {
        if (target) return;
        const auto* value = model.find(key);
        if (!value) return;
        double parsed = std::numeric_limits<double>::quiet_NaN();
        if (const auto* real = std::get_if<double>(&value->data)) parsed = *real;
        else if (const auto* integer = std::get_if<std::int64_t>(&value->data)) parsed = static_cast<double>(*integer);
        if (!std::isfinite(parsed) || parsed < minimum || parsed > maximum || (open_minimum && parsed == minimum))
            throw std::invalid_argument(std::string("invalid model ") + key);
        target = parsed;
    };
    apply_real(config.default_temperature, "sampling.temperature", 0.0, config.maximum_temperature);
    apply_real(config.default_top_p, "sampling.top_p", 0.0, 1.0, true);
    apply_real(config.default_min_p, "sampling.min_p", 0.0, std::nextafter(1.0, 0.0));
    if (!config.default_top_k) {
        if (const auto* value = model.find("sampling.top_k")) {
            const auto* integer = std::get_if<std::int64_t>(&value->data);
            if (!integer || *integer < 0 || *integer > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("invalid model sampling.top_k");
            config.default_top_k = static_cast<std::uint32_t>(*integer);
        }
    }
}

} // namespace strix::serve
