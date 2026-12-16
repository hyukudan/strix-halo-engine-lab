#pragma once

#include "strix/deepseek41_attention_state.hpp"
#include "strix/ds41_attention.hpp"
#include "strix/model_content_hash.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <string>

namespace strix::deepseek41::handoff {

inline std::uint32_t number(const std::string& value) {
    std::uint32_t n{};
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end) throw std::invalid_argument("expected unsigned integer");
    return n;
}

inline std::size_t cut(std::span<const std::uint32_t> prompt, std::uint32_t replay, std::uint32_t window = 8U) {
    if (replay >= prompt.size() || prompt.size() > 2097152U ||
        std::any_of(prompt.begin(), prompt.end(), [](auto id) { return id >= 129280U; }))
        throw std::invalid_argument("handoff requires valid text IDs and a nonempty prefix within 2M positions");
    // A direct decode import can consume an odd carry. Only extend needs alignment.
    if (replay && (!window || (prompt.size() - replay) % window))
        throw std::invalid_argument("handoff replay requires a prefix aligned to window_rows");
    return prompt.size() - replay;
}

// The operator digest covers the producer/target overlays. Independently
// bind the shared GGUF (including tokenizer and dense weights) and attention ABI.
struct Identity {
    std::string asset, model, engram;
    unsigned dimension = ds41::attn::kRopeDim;
    unsigned window_theta = ds41::attn::kWindowTheta;
    unsigned compressed_theta = ds41::attn::kCompressedTheta;
    strix::attn::HybridYarn yarn = ds41::attn::kCompressedYarn;
};

inline Identity identify(const std::string& asset, const std::filesystem::path& model, const std::string& engram) {
    return {asset, model_content_identity_hex(sha256_file_content(model, FileHashPolicy::cached)), engram};
}

inline std::string header(const Identity& id) {
    for (const auto* digest : {&id.asset, &id.model})
        if (digest->size() != 64 || digest->find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::invalid_argument("handoff requires lowercase SHA-256 asset and model digests");
    if (id.engram != "file" && id.engram != "zero") throw std::invalid_argument("invalid handoff Engram mode");
    const auto bits = [](double x) { return std::to_string(std::bit_cast<std::uint64_t>(x)); };
    return "DS41-HANDOFF-2 " + id.asset + " " + id.model + " " + id.engram + " " +
           std::to_string(id.dimension) + " " + std::to_string(id.window_theta) + " " +
           std::to_string(id.compressed_theta) + " " + bits(id.yarn.original_context) + " " +
           bits(id.yarn.factor) + " " + bits(id.yarn.beta_fast) + " " + bits(id.yarn.beta_slow) + " ";
}

inline std::string metadata(const AttentionState& state, std::span<const std::uint32_t> prompt,
                            std::uint32_t replay, const Identity& id) {
    const auto pos = cut(prompt, replay);
    if (state.position != pos || state.tokens.size() != pos || state.next_token >= 129280U ||
        !std::equal(state.tokens.begin(), state.tokens.end(), prompt.begin()))
        throw std::invalid_argument("handoff position, prediction or history mismatch");
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto token : prompt) hash = (hash ^ token) * 1099511628211ULL;
    return header(id) + std::to_string(pos) + " " + std::to_string(replay) + " " +
           std::to_string(hash) + " " + std::to_string(state.digest());
}

inline void save(const std::string& file, const AttentionState& state, std::span<const std::uint32_t> prompt,
                 std::uint32_t replay, const Identity& id) {
    const auto line = metadata(state, prompt, replay, id);
    save_attention_state(file, state);
    std::ofstream out(file + ".meta", std::ios::binary);
    out << line << '\n';
    out.close();
    if (!out) throw std::runtime_error("cannot write handoff metadata");
}

inline AttentionState load(const std::string& file, std::span<const std::uint32_t> prompt,
                           std::uint32_t replay, const Identity& id) {
    std::ifstream in(file + ".meta", std::ios::binary);
    std::string line;
    if (!std::getline(in, line) || in.peek() != EOF)
        throw std::invalid_argument("missing or malformed handoff metadata");
    const auto expected = header(id);
    std::string_view fields(expected);
    std::string_view actual(line);
    for (const char* field : {"version", "asset", "model", "Engram"}) {
        const auto size = fields.find(' ') + 1U;
        if (!actual.starts_with(fields.substr(0, size)))
            throw std::invalid_argument(std::string("handoff ") + field + " mismatch");
        fields.remove_prefix(size);
        actual.remove_prefix(size);
    }
    if (!actual.starts_with(fields)) throw std::invalid_argument("handoff RoPE mismatch");
    auto state = load_attention_state(file);
    if (line != metadata(state, prompt, replay, id))
        throw std::invalid_argument("handoff asset, prompt or state metadata mismatch");
    return state;
}

}  // namespace strix::deepseek41::handoff
