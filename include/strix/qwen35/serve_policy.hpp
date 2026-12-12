#pragma once

#include "strix/serve/generation_policy.hpp"

namespace strix::qwen35 {

// Preserve each admitted route's wire contract. The two pair routes and
// CUDA pin an omitted temperature to zero, even with a non-neutral filter.
inline constexpr serve::GenerationPolicy hip_packed{
    serve::FilterTemperature::infer, serve::TurnEnd::chatml, 1U};
inline constexpr auto hip_loop = hip_packed;
inline constexpr serve::GenerationPolicy hip_layer_pair{
    serve::FilterTemperature::greedy, serve::TurnEnd::chatml, 1U};
inline constexpr auto hip_tensor_pair = hip_layer_pair;
inline constexpr serve::GenerationPolicy cuda_packed{
    serve::FilterTemperature::greedy, serve::TurnEnd::eos, 2U};

} // namespace strix::qwen35
