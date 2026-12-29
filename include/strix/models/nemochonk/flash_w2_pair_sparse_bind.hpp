#pragma once

#include <algorithm>
#include <strix/model_data/nemochonk_flash_422b.hpp>
#include <strix/moe/w2_pair_binding.hpp>

namespace strix::nemochonk::flash_w2_pair_sparse {

namespace params = model_data::nemochonk_flash_422b::params;
static_assert(params::ffn_type == "squared_relu");
// W2 consumes clamped ReLU² rows [M,H] and returns latent rows [M,D].
// The shared binding takes output width first. Routing weights apply downstream.
inline constexpr unsigned H = params::moe::expert_hidden_dim;
inline constexpr unsigned D = params::moe::expert_latent_dim;
inline constexpr unsigned E = params::moe::num_experts;
inline constexpr unsigned top_k = params::moe::num_experts_per_tok;
inline constexpr unsigned moe_layers = std::ranges::count(params::hybrid_layer_pattern, 'E');
using Binding = moe::W2PairBinding<D, H, E, moe_layers>;

} // namespace strix::nemochonk::flash_w2_pair_sparse
