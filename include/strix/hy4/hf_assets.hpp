#pragma once
// HuggingFace checkpoint metadata, tokenizer, and chat-template helpers for Hy4 / Hy4.1.
// Supports loading config.json, generation_config.json, tokenizer_config.json, tokenizer.json,
// and chat_template.jinja from a local HF checkpoint directory (or any file inside it).
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/hy4_chat.hpp"
#include "strix/weight/hy4_hf_map.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace strix::hy4 {

struct HfCheckpointAssets {
    std::filesystem::path dir;
    weight::hy4_hf::Hy4HfModelConfig model_config;
    std::uint64_t context_length = 0;
    std::uint32_t bos_token_id = 120000U;
    std::uint32_t eos_token_id = 120025U;
    std::uint32_t pad_token_id = 120002U;
    std::uint32_t num_nextn_predict_layers = 0U;
    std::string eos_token_text;
    std::string chat_template;
    ::strix::serve::Hy4ChatDialect chat_dialect;
    bool has_generation_config = false;
    std::optional<double> temperature;
    std::optional<double> top_p;
    std::optional<std::int64_t> top_k;
};

// True when `path` points to a HuggingFace checkpoint directory, safetensors shard, or JSON manifest/config
// (as opposed to a .gguf file).
[[nodiscard]] bool is_hf_checkpoint_path(const std::filesystem::path& path);

// Resolves a checkpoint directory or a file inside it (config.json, model.safetensors.index.json, *.safetensors)
// to the checkpoint directory containing config.json / tokenizer.json / chat_template.jinja.
[[nodiscard]] std::filesystem::path resolve_hf_checkpoint_dir(const std::filesystem::path& path);

// Reads config.json, optional generation_config.json, tokenizer_config.json, and chat_template.jinja.
// Throws std::invalid_argument / std::runtime_error on missing or malformed assets.
[[nodiscard]] HfCheckpointAssets load_hf_checkpoint_assets(const std::filesystem::path& path);

// Loads the Hy4 chat_template.jinja (or tokenizer_config.json chat_template) and parses its Hy4ChatDialect.
[[nodiscard]] ::strix::serve::Hy4ChatDialect load_hf_chat_dialect(const std::filesystem::path& path);

// Loads a Hy4 BPE tokenizer from either a GGUF file or a HuggingFace checkpoint directory / tokenizer.json.
// For HF checkpoints, resolves the explicit EOS token spelling from tokenizer_config.json (or default
// "<｜hy_end:opensource｜>") and validates it through BpeTokenizer::load_hf_byte_bpe().
[[nodiscard]] std::shared_ptr<const ::strix::serve::BpeTokenizer> load_hy4_tokenizer(const std::filesystem::path& path);

}  // namespace strix::hy4
