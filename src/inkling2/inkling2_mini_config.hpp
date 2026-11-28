#pragma once

#include "strix/model/bind.hpp"
#include "strix/model_data/inkling2_mini.hpp"

namespace strix::inkling2 {

namespace mini_dims = model_data::inkling2_mini::dims;

inline constexpr auto kMaxContext = model::narrow<unsigned>(mini_dims::context);
inline constexpr auto kSlidingWindow = model::narrow<unsigned>(mini_dims::window);
inline constexpr auto kHiddenWidth = model::narrow<unsigned>(mini_dims::hidden);
inline constexpr auto kVocabulary = model::narrow<unsigned>(mini_dims::vocab);
inline constexpr auto kOutputVocabulary = model::narrow<unsigned>(mini_dims::vocab_out);
inline constexpr auto kMiniEosToken = model::narrow<unsigned>(mini_dims::eos_token);
inline constexpr float kLogitSoftcap = model::exact_float(model_data::inkling2_mini::head::softcap);
inline constexpr auto kHeadWidth = model::narrow<unsigned>(mini_dims::head_dim);
inline constexpr auto kQueryHeads = model::narrow<unsigned>(mini_dims::heads);
inline constexpr auto kKvHeads = model::narrow<unsigned>(mini_dims::kv_heads);
inline constexpr auto kQueryWidth = model::narrow<unsigned>(mini_dims::query_width);
inline constexpr auto kKvWidth = model::narrow<unsigned>(mini_dims::kv_width);
inline constexpr auto kRelativeWidth = model::narrow<unsigned>(mini_dims::relative_width);
inline constexpr auto kRelativeExtent = model::narrow<unsigned>(mini_dims::relative_extent);
inline constexpr auto kConvTaps = model::narrow<unsigned>(mini_dims::conv_taps);
inline constexpr auto kExperts = model::narrow<unsigned>(mini_dims::experts);
inline constexpr auto kExpertsPerToken = model::narrow<unsigned>(mini_dims::top_k);
inline constexpr auto kExpertWidth = model::narrow<unsigned>(mini_dims::ffn);
inline constexpr auto kMxFp8First = model::narrow<unsigned>(model_data::inkling2_mini::moe::mxfp8_first);
inline constexpr auto kControllerRank = model::narrow<unsigned>(mini_dims::rank);
inline constexpr float kRouteScale = model::exact_float(model_data::inkling2_mini::moe::route_scale);
inline constexpr float kMlpGateSoftcap = model::exact_float(model_data::inkling2_mini::moe::gate_softcap);
inline constexpr float kMlpUpSoftcap = model::exact_float(model_data::inkling2_mini::moe::up_softcap);

static_assert(kQueryWidth == kQueryHeads * kHeadWidth && kKvWidth == kKvHeads * kHeadWidth);

enum class MiniExpertProjection { gate_up, down };

struct MiniExpertGeometry {
    unsigned inputs;
    unsigned outputs;
};

constexpr MiniExpertGeometry mini_expert_geometry(MiniExpertProjection projection) {
    if (projection == MiniExpertProjection::gate_up) return {kHiddenWidth, 2U * kExpertWidth};
    if (projection == MiniExpertProjection::down) return {kExpertWidth, kHiddenWidth};
    return {};
}

}  // namespace strix::inkling2
