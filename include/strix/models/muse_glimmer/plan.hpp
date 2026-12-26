#pragma once

#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/chat_template.hpp"
#include <cmath>
#include <filesystem>
#include <map>
#include <string>

namespace strix::models::muse_glimmer {

serve::AssistantOutput parse_turn(std::string_view text, const serve::Json& tools);

struct Layer {
    unsigned window;
    float theta;
    unsigned first_key(unsigned position) const;
    // Q and K are already normalized and scaled. All rows use split-half order.
    void reference_row(unsigned position, std::span<float> q, std::span<float> k,
                       std::span<const float> v, std::span<const float> gate,
                       std::span<float> keys, std::span<float> values, std::span<float> output) const;
};

struct Plan {
    bool nvfp4;
    std::vector<Layer> layers;
    std::map<std::string, std::string> tensors;
    float multiplier, cap;
    float logit(float raw) const { return cap * std::tanh(raw * multiplier / cap); }
};

std::shared_ptr<const serve::BpeTokenizer> tokenizer(const std::filesystem::path& directory);
Plan inspect(const std::filesystem::path& directory);
spec::dflash::Config assistant(const std::filesystem::path& directory, bool nvfp4);

inline float gated(float output, float gate) {
    return output / (1.0F + std::exp(-gate));
}

} // namespace strix::models::muse_glimmer
