#pragma once

// Host binding shared by the dense HIP server's native, layer-pair and serial routes.
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/stop_tokens.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strix::qwen35 {

// The chat turn ends on <|im_end|> and the pack's tokenizer EOS is <|endoftext|>.
inline std::vector<std::uint32_t> dense_stop_tokens(const serve::BpeTokenizer& tokenizer) {
    auto stops = serve::chatml_stop_tokens(tokenizer);
    if (stops.empty()) throw std::invalid_argument("the model's tokenizer names no end token");
    return stops;
}

inline serve::CohortSessionHooks dense_job_hooks(std::uint32_t vocab) {
    serve::CohortSessionHooks hooks;
    hooks.shared_thinking_budget = true;
    hooks.validate = [vocab](const serve::GenerationJob& job) {
        if (job.copy_rows || job.window_rows)
            throw std::invalid_argument("per-request copy_rows and window_rows are unavailable");
        if (job.prompt.empty() || std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
            throw std::invalid_argument("invalid dense prompt token IDs");
    };
    return hooks;
}

inline serve::CohortSessionHooks dense_packed_job_hooks(std::uint32_t vocab) {
    auto hooks = dense_job_hooks(vocab);
    hooks.prepare = [](const serve::GenerationJob&, serve::CohortRequest& request) {
        request.sampler_options.acceptance = SampledAcceptance::coupled;
    };
    return hooks;
}

}  // namespace strix::qwen35
