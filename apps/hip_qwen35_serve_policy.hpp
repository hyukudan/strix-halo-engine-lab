#pragma once

// Host binding shared by the dense HIP server's native, layer-pair and serial routes.
#include "strix/serve/cohort_session.hpp"
#include "strix/qwen35/serve_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strix::qwen35 {

// The chat turn ends on <|im_end|> and the pack's tokenizer EOS is <|endoftext|>.
inline std::vector<std::uint32_t> dense_stop_tokens(const serve::BpeTokenizer& tokenizer) {
    return hip_packed.stops(tokenizer);
}

inline serve::CohortSessionHooks dense_job_hooks(std::uint32_t vocab, serve::GenerationPolicy policy = hip_packed) {
    serve::CohortSessionHooks hooks;
    hooks.shared_thinking_budget = true;
    hooks.validate = [vocab, policy](const serve::GenerationJob& job) { policy.validate(job, vocab); };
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
