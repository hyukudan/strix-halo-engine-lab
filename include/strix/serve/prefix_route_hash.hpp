#pragma once
// Shared HTTP prompt-route canonicalization and 64-bit block-chain hashing.
// Used identically by ReplicaRouter (placement / forget_prefix) and ApiService
// (attaching routing block chains to cached prefix snapshots so worker eviction
// telemetry names the exact chains ReplicaProxy should forget).

#include "strix/serve/json.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strix::serve {

inline constexpr std::size_t kMinPrefixRouteBlockBytes = 16U;
inline constexpr std::size_t kMaxPrefixRouteBlockBytes = 1U << 20U;
inline constexpr std::size_t kDefaultPrefixRouteBlockBytes = 1024U;
inline constexpr std::size_t kMaxPrefixRouteChainsPerRequest = 512U;

namespace detail {

inline constexpr std::uint64_t kPrefixRouteFnvOffset = 1469598103934665603ULL;
inline constexpr std::uint64_t kPrefixRouteFnvPrime = 1099511628211ULL;

[[nodiscard]] inline std::uint64_t prefix_route_fnv(std::uint64_t h, std::string_view bytes) noexcept {
    for (const char c : bytes) {
        h ^= static_cast<unsigned char>(c);
        h *= kPrefixRouteFnvPrime;
    }
    return h;
}

// Final avalanche (splitmix64) so table slots do not follow FNV's weak low bits. Never returns 0 (0 = empty slot).
[[nodiscard]] inline std::uint64_t prefix_route_mix(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    x ^= x >> 31U;
    return x ? x : 1U;
}

[[nodiscard]] inline bool prefix_route_data_url(std::string_view s) noexcept {
    if (!s.starts_with("data:")) return false;
    const auto comma = s.find(',');
    return comma != std::string_view::npos && comma <= 256U && s.substr(0, comma).ends_with(";base64");
}

// A long string of base64 characters only (no space, no punctuation of text): a bare encoded payload.
[[nodiscard]] inline bool prefix_route_opaque_payload(std::string_view s) noexcept {
    if (s.size() < 4096U) return false;
    for (const char c : s) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' ||
                        c == '/' || c == '=' || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

inline void prefix_route_append_hex(std::string& out, std::uint64_t v) {
    static constexpr char digits[] = "0123456789abcdef";
    for (unsigned shift = 64U; shift != 0U; shift -= 4U) out.push_back(digits[(v >> (shift - 4U)) & 15U]);
}

// Two independent 64-bit FNV-1a chains (different offsets) and the byte count: a routing identity, not a security hash.
inline void prefix_route_append_media_digest(std::string& out, std::string_view payload) {
    std::uint64_t a = kPrefixRouteFnvOffset, b = kPrefixRouteFnvOffset ^ 0x9e3779b97f4a7c15ULL;
    for (const char c : payload) {
        const auto byte = static_cast<unsigned char>(c);
        a = (a ^ byte) * kPrefixRouteFnvPrime;
        b = (b ^ static_cast<std::uint64_t>(byte + 0x100U)) * kPrefixRouteFnvPrime;
    }
    std::string text = "strix-media:";
    prefix_route_append_hex(text, prefix_route_mix(a));
    prefix_route_append_hex(text, prefix_route_mix(b));
    text += ':';
    text += std::to_string(payload.size());
    append_json_string(out, text);
}

[[nodiscard]] inline bool prefix_route_image_part_type(std::string_view type) noexcept {
    return type == "image_url" || type == "input_image" || type == "image";
}

}  // namespace detail

struct PrefixRouteMediaCount {
    std::uint64_t inline_payloads = 0;  // replaced by a digest
    std::uint64_t remote_parts = 0;     // image parts that carry no inline payload (a remote URL, a file id)
};

// Json::dump() of `v` with every inline media payload replaced by its digest. Bytes equal dump() when there is none.
inline void dump_prefix_route_key(const Json& v, std::string& out, PrefixRouteMediaCount& media, unsigned depth = 0U) {
    if (v.is_string()) {
        if (!detail::prefix_route_data_url(v.as_string()) && !detail::prefix_route_opaque_payload(v.as_string())) {
            append_json_string(out, v.as_string());
            return;
        }
        ++media.inline_payloads;
        detail::prefix_route_append_media_digest(out, v.as_string());
        return;
    }
    if (depth >= 128U || (!v.is_array() && !v.is_object())) {
        out += v.dump();
        return;
    }
    if (v.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const Json& item : v.as_array()) {
            if (!first) out.push_back(',');
            first = false;
            dump_prefix_route_key(item, out, media, depth + 1U);
        }
        out.push_back(']');
        return;
    }
    const Json* type = v.find("type");
    const bool base64_source = type && type->is_string() && type->as_string() == "base64";
    const bool image_part = type && type->is_string() && detail::prefix_route_image_part_type(type->as_string());
    const std::uint64_t before = media.inline_payloads;
    out.push_back('{');
    bool first = true;
    for (const auto& [name, member] : v.as_object()) {
        if (!first) out.push_back(',');
        first = false;
        append_json_string(out, name);
        out.push_back(':');
        if (base64_source && name == "data" && member.is_string()) {
            ++media.inline_payloads;
            detail::prefix_route_append_media_digest(out, member.as_string());
        } else {
            dump_prefix_route_key(member, out, media, depth + 1U);
        }
    }
    out.push_back('}');
    if (image_part && media.inline_payloads == before) ++media.remote_parts;
}

inline void build_prefix_route_prompt(const Json& parsed, std::string_view raw_body,
                                      std::string& out, PrefixRouteMediaCount& media) {
    out.clear();
    if (!parsed.is_object()) {
        out.assign(raw_body);
        return;
    }
    const bool may_hold_media = raw_body.size() >= 4096U || raw_body.find("base64") != std::string_view::npos ||
                                raw_body.find("image") != std::string_view::npos;
    for (const char* name : {"tools", "system", "instructions", "messages", "input", "prompt"}) {
        const Json* v = parsed.find(name);
        if (!v || v->is_null()) continue;
        if (may_hold_media) dump_prefix_route_key(*v, out, media);
        else out += v->dump();
    }
}

// Chain hash of block i covers blocks 0..i, so equal hashes mean an equal prefix up to that block boundary.
// Only full blocks count: a partial tail is the part of the prompt most likely to differ.
template <class F>
inline void for_each_prefix_route_block(std::string_view prompt, std::size_t block_bytes, F&& visit) {
    if (block_bytes == 0U || prompt.size() < block_bytes) return;
    std::uint64_t h = detail::kPrefixRouteFnvOffset;
    for (std::size_t at = 0; at <= prompt.size() - block_bytes; at += block_bytes) {
        h = detail::prefix_route_fnv(h, prompt.substr(at, block_bytes));
        if (!visit(detail::prefix_route_mix(h))) return;
    }
}

[[nodiscard]] inline std::vector<std::uint64_t> prefix_route_chain_hashes(
    std::string_view prompt, std::size_t block_bytes, std::size_t max_chains = 0U) {
    std::vector<std::uint64_t> hashes;
    if (block_bytes == 0U || prompt.size() < block_bytes) return hashes;
    const std::size_t total = prompt.size() / block_bytes;
    const std::size_t limit = max_chains != 0U ? (total < max_chains ? total : max_chains) : total;
    hashes.reserve(limit);
    for_each_prefix_route_block(prompt, block_bytes, [&](std::uint64_t key) {
        hashes.push_back(key);
        return hashes.size() < limit;
    });
    return hashes;
}

[[nodiscard]] inline std::vector<std::uint64_t> prefix_route_chains_from_json(
    const Json& parsed, std::string_view raw_body, std::size_t block_bytes,
    std::size_t max_chains = kMaxPrefixRouteChainsPerRequest) {
    if (block_bytes == 0U) return {};
    std::string prompt;
    PrefixRouteMediaCount media;
    build_prefix_route_prompt(parsed, raw_body, prompt, media);
    return prefix_route_chain_hashes(prompt, block_bytes, max_chains);
}

}  // namespace strix::serve
