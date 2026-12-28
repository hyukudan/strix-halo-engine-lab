#pragma once
// Generation and stop-token policy for Nemotron-Labs-Cascade-3-30B-A3B.
// Tokenizer config: bos = 1 ("<s>"), pad = 0, eos = [2, 11 ("<|im_end|>")].

#include <cstdint>

#include "strix/serve/generation_policy.hpp"

namespace strix::nemotron_cascade3 {

inline constexpr std::uint32_t kPadTokenId = 0U;
inline constexpr std::uint32_t kBosTokenId = 1U;
inline constexpr std::uint32_t kEosTokenIds[] = {2U, 11U};

inline constexpr serve::GenerationPolicy cpu_reference{
    serve::FilterTemperature::greedy, serve::TurnEnd::chatml, 1U};
inline constexpr serve::GenerationPolicy cuda_packed{
    serve::FilterTemperature::greedy, serve::TurnEnd::chatml, 1U};
inline constexpr serve::GenerationPolicy hip_packed{
    serve::FilterTemperature::infer, serve::TurnEnd::chatml, 1U};

}  // namespace strix::nemotron_cascade3
