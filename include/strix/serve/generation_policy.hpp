#pragma once

#include "strix/serve/model_sampling.hpp"
#include "strix/serve/stop_tokens.hpp"
#include "strix/session/embed_rows.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strix::serve {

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
        apply_filter_temperature(config, filter_temperature);
        config.stop_tokens = stops(tokenizer);
    }

    void validate(const GenerationJob& job, std::uint32_t vocab) const {
        if (job.copy_rows || job.window_rows)
            throw std::invalid_argument("per-request copy_rows and window_rows are unavailable");
        if (job.prompt.size() < minimum_prompt ||
            std::ranges::any_of(job.prompt, [vocab, embeds = bool(job.embeds)](auto id) {
                return id >= vocab && !(embeds && session::is_embed_id(id));
            }))
            throw std::invalid_argument("invalid dense prompt token IDs");
    }
};

} // namespace strix::serve
