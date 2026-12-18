#include "schema.hpp"

namespace strix::weight {

Status bind_ds41(const TensorIndex& index, WeightMap& out) {
    static constexpr FormatId linear[] = {
        {"plain.f32", 1}, {"plain.f16", 1}, {"plain.bf16", 1}, {"gguf.iq2_xxs", 1}, {"gguf.q2_k", 1},
        {"gguf.mxfp4", 1}, {"gguf.q8_0", 1}, {"row.e4m3-e8m0.g32", 1}, {"block.e4m3-e8m0.32x32", 1},
        {"exl3.mul1.tiles16", 1}};
    return detail::bind_model(index, {.family = "ds41", .linear = linear,
        .transformed = true, .native_fp8 = true}, out);
}

} // namespace strix::weight
