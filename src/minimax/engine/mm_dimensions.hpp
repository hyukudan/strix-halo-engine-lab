#pragma once
#include "strix/model/bind.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include <cstdint>
#include <string>

namespace strix::minimax::engine::detail {

// Model dimensions and constants come from models/minimax-m3.1-flash.toml (generated header, strix/model/bind.hpp).
namespace toml = strix::model_data::minimax_m3_1_flash;
using strix::model::narrow;
using strix::model::nearest_float;
constexpr unsigned kHidden = narrow<unsigned>(toml::dims::hidden), kQ = narrow<unsigned>(toml::dims::q);
constexpr unsigned kKV = narrow<unsigned>(toml::dims::kv), kIdxQ = narrow<unsigned>(toml::dims::index_q);
constexpr unsigned kDense = narrow<unsigned>(toml::dims::intermediate);
constexpr unsigned kExpertI = narrow<unsigned>(toml::moe::intermediate);
constexpr unsigned kLayers = narrow<unsigned>(toml::dims::layers), kFirstMoe = narrow<unsigned>(toml::moe::first_layer);
constexpr unsigned kExperts = narrow<unsigned>(toml::moe::experts), kTopE = narrow<unsigned>(toml::moe::top_k);
constexpr float kEps = nearest_float(toml::math::eps), kAlpha = nearest_float(toml::math::alpha);
constexpr float kLimit = nearest_float(toml::math::limit);
constexpr std::uint64_t kVocab = narrow<std::uint64_t>(toml::dims::vocab);
constexpr std::uint64_t kVocabPad = narrow<std::uint64_t>(toml::dims::vocab_rank_pad);  // rank 0's share (H128 blocks)
static_assert(kQ == 64 * 128 && kKV == 4 * 128 && kIdxQ == 4 * 128 && kVocabPad == 782 * 128);
static_assert(kEps == 1e-6F && kAlpha == 1.702F && kLimit == 7.0F, "TOML reals round to the engine's binary32 values");
inline const std::string kP = "language_model.model.";

}  // namespace strix::minimax::engine::detail
