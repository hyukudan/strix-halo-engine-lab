#pragma once

#include "strix/models/magi2/magi2_model_paths.hpp"
#include "strix/models/magi2/magi2_staged_lifecycle.hpp"
#include "strix/weight/gguf_metadata.hpp"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::magi2 {

struct TextRequest {
    GenerationMode mode;
    std::string prompt, negative_prompt;
    std::string edit_instruction;
    std::vector<std::string> conditioning_tags;

    void validate() const {
        auto blank = [](const std::string& s) {
            return s.find_first_not_of(" \t\r\n") == std::string::npos;
        };
        switch (mode) {
        case GenerationMode::T2I:
        case GenerationMode::T2V:
            if (blank(prompt) || !edit_instruction.empty() || !conditioning_tags.empty())
                throw std::invalid_argument("Expected MAGI-2 prompt and optional negative prompt");
            return;
        case GenerationMode::I2V:
        case GenerationMode::R2V:
            if (!blank(prompt) && edit_instruction.empty()) break;
            [[fallthrough]];
        case GenerationMode::I2I:
            if (!prompt.empty() || !negative_prompt.empty() || blank(edit_instruction) ||
                conditioning_tags.empty())
                throw std::invalid_argument("Expected MAGI-2 edit instruction and conditioning tags");
            break;
        default:
            throw std::invalid_argument("Unknown MAGI-2 text mode");
        }
        for (const auto& tag : conditioning_tags)
            if (blank(tag)) throw std::invalid_argument("Empty MAGI-2 conditioning tag");
    }
};

// The shared v3 reader validates magic, KV records and tensor ranges without
// materializing tensor data. This only admits the encoder geometry for loading.
inline gguf::FileInfo inspect_text_encoder(const std::filesystem::path& path) {
    gguf::Limits limits;
    limits.max_metadata_entries = 4096;
    limits.max_tensors = 4096;
    auto header = gguf::read_file(path, limits);
    const weight::GgufMetadata metadata{header};
    if (!metadata.architecture_is("qwen35") || metadata.unsigned_value("qwen35.block_count") != 64 ||
        metadata.unsigned_value("qwen35.embedding_length") != 5120 || header.tensors.empty())
        throw std::runtime_error("Expected Qwen3.5-27B GGUF text encoder");
    return header;
}

struct TextStageBytes {
    std::uint64_t retained;
    std::uint64_t encoder_and_workspace;
    std::uint64_t conditioning;
};

// load returns an owning encoder whose destructor synchronously releases it.
// encode must return independent, owning conditioning. On failure discard the
// run: the lifecycle never reports FreeTextEncoder for an incomplete encode.
template<class Load>
auto run_text_stage(StagedLifecycle& lifecycle, const ModelPaths& paths,
                    const TextRequest& request, TextStageBytes bytes, Load&& load) {
    if (lifecycle.stage() != Stage::Uninitialized)
        throw std::logic_error("MAGI-2 text stage must run first");
    request.validate();
    if (bytes.conditioning > UINT64_MAX - bytes.encoder_and_workspace)
        throw std::overflow_error("MAGI-2 text stage size overflow");
    lifecycle.transition(Stage::TextEncode, bytes.retained,
                         bytes.encoder_and_workspace + bytes.conditioning);
    auto conditioning = [&] {
        const auto header = inspect_text_encoder(paths.text_encoder);
        auto encoder = load(paths.text_encoder, header);
        return encoder.encode(request);
    }();
    lifecycle.transition(Stage::FreeTextEncoder, bytes.retained + bytes.conditioning, 0);
    return conditioning;
}

} // namespace strix::magi2
