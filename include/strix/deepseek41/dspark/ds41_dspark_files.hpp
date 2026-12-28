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

namespace strix::weights { class MappedFile; }

namespace strix::ds41::dspark {

// Declared in the model data: the sidecar's file suffix and the tokens of history a request's copy proposer keeps.
inline constexpr auto sidecar_suffix = model_data::deepseek_v4_1_flash::drafter::file_suffix;
inline constexpr auto lookup_capacity = static_cast<std::uint32_t>(model_data::deepseek_v4_1_flash::drafter::lookup_tokens);

struct LoadedWeights {
    std::map<std::string, std::vector<std::uint8_t>> bytes;
    // Native UMA upload can reclaim clean file pages while the device copy grows.
    std::vector<std::shared_ptr<weights::MappedFile>> files;
    std::map<std::string, std::span<const std::uint8_t>> views;
    Weights weights;
};
// target: the deepseek41 model file (token_embd, output); draft: the deepseek41-dspark file.
// Borrowing validates the embedding shape and leaves bits empty. Supply the device table to DeviceDrafter.
[[nodiscard]] std::unique_ptr<LoadedWeights> load_weights(const std::string& target, const std::string& draft, bool borrow_target_embed = false, bool map_upload = false);

} // namespace strix::ds41::dspark
