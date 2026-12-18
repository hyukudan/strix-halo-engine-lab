#pragma once

#include <cstdint>
#include <filesystem>
#include <list>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace strix::exec {

inline constexpr std::size_t prefix_block_tokens = 128;

// Preserve the DS41 block directory wire identity. Zero denotes the root.
inline std::uint64_t prefix_chain(std::uint64_t parent, std::span<const std::uint32_t> block) {
    std::uint64_t h = 14695981039346656037ULL;
    const auto mix = [&](auto bytes) {
        for (auto b : bytes) h = (h ^ static_cast<std::uint8_t>(b)) * 1099511628211ULL;
    };
    mix(std::as_bytes(std::span(&parent, 1)));
    mix(std::as_bytes(block));
    return h ? h : 1;
}

struct PrefixIdentity {
    std::string model_sha256, tokenizer_hash, numerics, kv_geometry, partition;
};

struct PrefixSnapshot {
    std::uint64_t causal_length = 0;
    // Family codecs may bundle history and partials into their complete KV image.
    std::vector<std::uint8_t> kv, engram, drafter, compressor, frontier;
    bool operator==(const PrefixSnapshot&) const = default;
};

struct PrefixCounts {
    std::size_t restored_tokens, fresh_tokens;
};

// Only complete, zero-based prefixes. Concurrent operations are serialized.
// Storage quota covers retained records and bookkeeping, excluding caller and scratch buffers.
class PrefixRing {
public:
    explicit PrefixRing(std::uint64_t bytes = 512ULL << 20, std::filesystem::path directory = {});
    bool store(const PrefixIdentity&, std::span<const std::uint32_t>, const PrefixSnapshot&);
    // On miss leave output unchanged. Family adapters validate staged codec data before device import.
    PrefixCounts restore(const PrefixIdentity&, std::span<const std::uint32_t>, PrefixSnapshot&);
    std::uint64_t resident_bytes() const;

private:
    struct Entry {
        std::uint64_t chain;
        std::vector<std::uint8_t> record;
        std::uint64_t charge() const { return sizeof(Entry) + 2 * sizeof(void*) + record.capacity(); }
    };
    const std::uint64_t budget_;
    const std::filesystem::path directory_;
    mutable std::mutex mutex_;
    std::list<Entry> lru_;
    std::uint64_t used_ = 0;
};

}  // namespace strix::exec
