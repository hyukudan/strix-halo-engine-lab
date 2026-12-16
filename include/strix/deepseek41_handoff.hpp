#pragma once

#include "strix/deepseek41_attention_state.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>

namespace strix::deepseek41::handoff {

inline std::uint32_t number(const std::string& value) {
    std::uint32_t n{};
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end) throw std::invalid_argument("expected unsigned integer");
    return n;
}

inline std::size_t cut(std::span<const std::uint32_t> prompt, std::uint32_t replay) {
    if (replay >= prompt.size() || prompt.size() > 2097152U ||
        std::any_of(prompt.begin(), prompt.end(), [](auto id) { return id >= 129280U; }))
        throw std::invalid_argument("handoff requires valid text IDs and a nonempty prefix within 2M positions");
    return prompt.size() - replay;
}

// The asset ID is the operator's digest of the frozen producer/target contract.
// Keep it outside DS41ATST. The state digest detects accidental file mixups.
inline std::string metadata(const AttentionState& state, std::span<const std::uint32_t> prompt,
                            std::uint32_t replay, const std::string& asset) {
    const auto pos = cut(prompt, replay);
    if (asset.size() != 64 || asset.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::invalid_argument("--asset-id requires a lowercase SHA-256 digest");
    if (state.position != pos || state.tokens.size() != pos || state.next_token >= 129280U ||
        !std::equal(state.tokens.begin(), state.tokens.end(), prompt.begin()))
        throw std::invalid_argument("handoff position, prediction or history mismatch");
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto id : prompt) hash = (hash ^ id) * 1099511628211ULL;
    return "DS41-HANDOFF-1 " + asset + " " + std::to_string(pos) + " " + std::to_string(replay) + " " +
           std::to_string(hash) + " " + std::to_string(state.digest());
}

inline void save(const std::string& file, const AttentionState& state, std::span<const std::uint32_t> prompt,
                 std::uint32_t replay, const std::string& asset) {
    const auto line = metadata(state, prompt, replay, asset);
    save_attention_state(file, state);
    std::ofstream out(file + ".meta", std::ios::binary);
    out << line << '\n';
    out.close();
    if (!out) throw std::runtime_error("cannot write handoff metadata");
}

inline AttentionState load(const std::string& file, std::span<const std::uint32_t> prompt,
                           std::uint32_t replay, const std::string& asset) {
    auto state = load_attention_state(file);
    std::ifstream in(file + ".meta", std::ios::binary);
    std::string line;
    if (!std::getline(in, line) || in.peek() != EOF || line != metadata(state, prompt, replay, asset))
        throw std::invalid_argument("handoff asset, prompt or state metadata mismatch");
    return state;
}

}  // namespace strix::deepseek41::handoff
