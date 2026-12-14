#include "schema.hpp"

namespace strix::weight {

Status bind_gemma4(const TensorIndex& index, WeightMap& out) {
    static constexpr FormatId linear[] = {
        {"plain.f32", 1}, {"plain.bf16", 1}, {"gguf.q8_0", 1}, {"gguf.q4_k", 1},
        {"gguf.q6_k", 1}, {"exl3.gemma.transport", 1}};
    static constexpr FormatId plain[] = {{"plain.f32", 1}, {"plain.bf16", 1}};
    return detail::bind_model(index, {.family = "gemma4", .linear = linear, .plain = plain, .text_only = true,
        .text_prefix = "model.language_model.", .text_head = "lm_head.weight"}, out);
}

} // namespace strix::weight
