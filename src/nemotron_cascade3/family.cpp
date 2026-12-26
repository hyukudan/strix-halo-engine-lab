#include "strix/gguf_reader.hpp"
#include "strix/model_family_registry.hpp"
#include "strix/nemotron_cascade3/config.hpp"

#include <stdexcept>
#include <string>
#include <unordered_map>

namespace strix::nemotron_cascade3 {
namespace {

constexpr std::uint32_t kF32 = 0U, kF16 = 1U, kQ8_0 = 8U, kBF16 = 30U, kMXFP4 = 39U;

bool matrix_type_ok(std::uint32_t t) noexcept {
    return t == kF32 || t == kF16 || t == kBF16 || t == kQ8_0 || t == kMXFP4 ||
           t == gguf::kNvfp4TilePack || t == gguf::type_strix_iu4_g64;
}

bool aux_type_ok(std::uint32_t t) noexcept {
    return t == kF32 || t == kBF16;
}

}  // namespace

Config validate(const gguf::FileInfo& info, std::uint32_t max_positions) {
    const Config config = config_from_gguf(info);
    if (max_positions != 0U) validate_backend(config, max_positions);
    std::unordered_map<std::string, const gguf::TensorInfo*> by_name;
    for (const auto& t : info.tensors) {
        if (!by_name.emplace(t.name, &t).second)
            throw std::invalid_argument("nemotron_cascade3: duplicate tensor: " + t.name);
    }
    for (const auto& spec : expected_tensors(config)) {
        const auto it = by_name.find(spec.name);
        if (it == by_name.end())
            throw std::invalid_argument("nemotron_cascade3: required tensor missing: " + spec.name);
        const auto& t = *it->second;
        if (t.dimensions != spec.dimensions)
            throw std::invalid_argument("nemotron_cascade3: unexpected shape for " + spec.name);
        const bool ok = spec.matrix ? matrix_type_ok(t.ggml_type) : aux_type_ok(t.ggml_type);
        if (!ok) {
            throw std::invalid_argument("nemotron_cascade3: unexpected tensor type " +
                                          std::to_string(t.ggml_type) + " for " + spec.name);
        }
    }
    return config;
}

void register_family() {
    if (model_family_registered(kFamilyName)) return;
    ModelFamily family;
    family.name = kFamilyName;
    family.architectures = {kHfModelType, kGgufArchitecture};
    family.validate = [](const gguf::FileInfo& info) { (void)validate(info); };
    family.describe = [](const gguf::FileInfo& info) {
        const auto c = validate(info);
        const auto pat = c.pattern();
        return std::string(kFamilyName) + ": " + std::to_string(c.layers) + " layers (" +
               std::to_string(pat.mamba_count()) + " Mamba-2, " + std::to_string(pat.moe_count()) + " MoE, " +
               std::to_string(pat.attention_count()) + " NoPE-GQA), hidden " + std::to_string(c.hidden) +
               ", vocab " + std::to_string(c.vocab) + ", " + std::to_string(info.tensors.size()) + " tensors";
    };
    register_model_family(std::move(family));
}

}  // namespace strix::nemotron_cascade3
