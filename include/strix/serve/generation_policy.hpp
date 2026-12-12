#pragma once

#include "strix/serve/api.hpp"
#include "strix/serve/stop_tokens.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// Route defaults are applied before deployment and request overrides. An
// omitted temperature and an explicit zero have different receipt sources.
enum class FilterTemperature { infer, greedy };
enum class TurnEnd { eos, chatml };

struct GenerationPolicy {
    FilterTemperature filter_temperature;
    TurnEnd turn_end;
    std::uint32_t minimum_prompt;

    template<class Tokenizer>
    [[nodiscard]] std::vector<std::uint32_t> stops(const Tokenizer& tokenizer) const {
        if (turn_end == TurnEnd::eos) return {tokenizer.eos_token()};
        auto ids = chatml_stop_tokens(tokenizer);
        if (ids.empty()) throw std::invalid_argument("the model's tokenizer names no end token");
        return ids;
    }

    template<class Tokenizer>
    void bind(ApiConfig& config, const Tokenizer& tokenizer) const {
        config.infer_filter_temperature = filter_temperature == FilterTemperature::infer;
        if (!config.infer_filter_temperature) config.default_temperature = 0.0;
        config.stop_tokens = stops(tokenizer);
    }

    void validate(const GenerationJob& job, std::uint32_t vocab) const {
        if (job.copy_rows || job.window_rows)
            throw std::invalid_argument("per-request copy_rows and window_rows are unavailable");
        if (job.prompt.size() < minimum_prompt ||
            std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid dense prompt token IDs");
    }
};

} // namespace strix::serve
