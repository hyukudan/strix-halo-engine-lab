#pragma once
// Loads every tensor the DSpark drafter reads (the draft file's three stages and the target's token
// embedding and output head) into memory and builds the Weights views of them.

#include "strix/deepseek41/dspark/ds41_dspark.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strix::ds41::dspark {

// Declared in the model data: the sidecar's file suffix and the tokens of history a request's copy proposer keeps.
inline constexpr auto sidecar_suffix = model_data::deepseek_v4_1_flash::drafter::file_suffix;
inline constexpr auto lookup_capacity = static_cast<std::uint32_t>(model_data::deepseek_v4_1_flash::drafter::lookup_tokens);

struct LoadedWeights {
    std::map<std::string, std::vector<std::uint8_t>> bytes;
    Weights weights;
};
// target: the deepseek41 model file (token_embd, output); draft: the deepseek41-dspark file.
struct LoadOptions {
    bool skip_token_embd = false;
};
[[nodiscard]] std::unique_ptr<LoadedWeights> load_weights(const std::string& target, const std::string& draft,
                                                          LoadOptions options = {});

} // namespace strix::ds41::dspark
