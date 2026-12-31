#pragma once
// Pure C++20, SDK-free, host-RAM LRU embedding cache for multimodal vision turns.
//
// Caches ProjectedRows (BF16), SpanLayout, and optional PatchGrid keyed by:
//   (SHA-256 of raw image bytes, 64-bit FNV-1a hash of EncoderConfig + backend/adapter identity).
//
// Thread-safe and bounded by an exact byte budget (`max_bytes`, default 256 MiB).
// Zero CUDA/HIP/link dependencies: safe to compile directly on CPU with MSVC / GCC / Clang.

#include "strix/vision/adapter.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace strix::vision {

using Sha256Digest = std::array<std::uint8_t, 32>;

namespace detail {

inline std::uint32_t rotr32(std::uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32U - n));
}

inline Sha256Digest compute_sha256(std::span<const std::uint8_t> data) noexcept {
    static constexpr std::array<std::uint32_t, 64> k = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
    };

    std::array<std::uint32_t, 8> h = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };

    const auto process_block = [&](const std::uint8_t* block) noexcept {
        std::uint32_t w[64];
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4U]) << 24U) |
                   (static_cast<std::uint32_t>(block[i * 4U + 1U]) << 16U) |
                   (static_cast<std::uint32_t>(block[i * 4U + 2U]) << 8U) |
                   static_cast<std::uint32_t>(block[i * 4U + 3U]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr32(w[i - 15], 7U) ^ rotr32(w[i - 15], 18U) ^ (w[i - 15] >> 3U);
            const std::uint32_t s1 = rotr32(w[i - 2], 17U) ^ rotr32(w[i - 2], 19U) ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const std::uint32_t S0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    const std::size_t full_blocks = data.size() / 64U;
    for (std::size_t i = 0; i < full_blocks; ++i) {
        process_block(data.data() + i * 64U);
    }

    std::uint8_t tail[128]{};
    const std::size_t rem = data.size() % 64U;
    if (rem > 0U) {
        std::memcpy(tail, data.data() + full_blocks * 64U, rem);
    }
    tail[rem] = 0x80U;
    const std::size_t pad_len = (rem < 56U) ? 64U : 128U;
    const std::uint64_t bit_len = static_cast<std::uint64_t>(data.size()) * 8ULL;
    for (std::size_t i = 0; i < 8U; ++i) {
        tail[pad_len - 1U - i] = static_cast<std::uint8_t>(bit_len >> (i * 8U));
    }
    process_block(tail);
    if (pad_len == 128U) {
        process_block(tail + 64U);
    }

    Sha256Digest digest{};
    for (std::size_t i = 0; i < 8U; ++i) {
        digest[i * 4U] = static_cast<std::uint8_t>(h[i] >> 24U);
        digest[i * 4U + 1U] = static_cast<std::uint8_t>(h[i] >> 16U);
        digest[i * 4U + 2U] = static_cast<std::uint8_t>(h[i] >> 8U);
        digest[i * 4U + 3U] = static_cast<std::uint8_t>(h[i]);
    }
    return digest;
}

class Fnv1a64 {
public:
    static constexpr std::uint64_t kOffset = 14695981039346656037ULL;
    static constexpr std::uint64_t kPrime = 1099511628211ULL;

    void mix_bytes(const void* ptr, std::size_t n) noexcept {
        const auto* p = static_cast<const std::uint8_t*>(ptr);
        for (std::size_t i = 0; i < n; ++i) {
            h_ ^= static_cast<std::uint64_t>(p[i]);
            h_ *= kPrime;
        }
    }
    void mix_u8(std::uint8_t v) noexcept {
        h_ ^= static_cast<std::uint64_t>(v);
        h_ *= kPrime;
    }
    void mix_u32(std::uint32_t v) noexcept { mix_bytes(&v, sizeof(v)); }
    void mix_u64(std::uint64_t v) noexcept { mix_bytes(&v, sizeof(v)); }
    void mix_f32(float v) noexcept {
        if (v == 0.0F) v = 0.0F;  // normalize -0.0f to +0.0f
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        mix_u32(bits);
    }
    void mix_str(std::string_view s) noexcept {
        mix_u64(static_cast<std::uint64_t>(s.size()));
        if (!s.empty()) mix_bytes(s.data(), s.size());
    }
    std::uint64_t value() const noexcept { return h_; }

private:
    std::uint64_t h_ = kOffset;
};

}  // namespace detail

struct EmbeddingCacheKey {
    Sha256Digest content_sha256{};
    std::uint64_t config_hash = 0;

    bool operator==(const EmbeddingCacheKey& o) const noexcept {
        return config_hash == o.config_hash && content_sha256 == o.content_sha256;
    }

    static Sha256Digest sha256(std::span<const std::uint8_t> data) noexcept {
        return detail::compute_sha256(data);
    }

    static std::uint64_t hash_config_identity(std::string_view identity) noexcept {
        detail::Fnv1a64 h;
        h.mix_str(identity);
        return h.value();
    }

    static std::uint64_t hash_encoder_config(const EncoderConfig& cfg, std::string_view identity = {}) noexcept {
        detail::Fnv1a64 h;
        h.mix_u32(cfg.layers);
        h.mix_u32(cfg.width);
        h.mix_u32(cfg.heads);
        h.mix_u32(cfg.mlp_width);
        h.mix_u8(static_cast<std::uint8_t>(cfg.norm));
        h.mix_f32(cfg.eps);
        h.mix_u8(static_cast<std::uint8_t>(cfg.mlp));
        h.mix_f32(cfg.swiglu_limit);
        h.mix_u8(cfg.swiglu_gate_first ? 1U : 0U);
        h.mix_u8(cfg.qkv_bias ? 1U : 0U);
        h.mix_u8(cfg.out_bias ? 1U : 0U);
        h.mix_u8(cfg.mlp_bias ? 1U : 0U);
        h.mix_u8(cfg.patch_bias ? 1U : 0U);
        h.mix_u8(cfg.qk_norm ? 1U : 0U);
        h.mix_u8(static_cast<std::uint8_t>(cfg.pos));
        h.mix_f32(cfg.rope_theta);
        h.mix_u8(static_cast<std::uint8_t>(cfg.rope_pairing));
        h.mix_u32(cfg.pos_grid);
        h.mix_u32(cfg.patch);
        h.mix_u32(cfg.temporal);
        h.mix_u32(cfg.channels);
        h.mix_u64(static_cast<std::uint64_t>(cfg.deepstack_taps.size()));
        for (const unsigned tap : cfg.deepstack_taps) h.mix_u32(tap);
        h.mix_u8(cfg.embed_norm ? 1U : 0U);
        h.mix_u8(cfg.final_norm ? 1U : 0U);
        h.mix_u64(static_cast<std::uint64_t>(cfg.full_attention_layers.size()));
        for (const bool full : cfg.full_attention_layers) h.mix_u8(full ? 1U : 0U);
        h.mix_str(identity);
        return h.value();
    }

    static EmbeddingCacheKey make(std::span<const std::uint8_t> image_bytes, std::string_view identity) noexcept {
        return {sha256(image_bytes), hash_config_identity(identity)};
    }

    static EmbeddingCacheKey make(std::span<const std::uint8_t> image_bytes, const EncoderConfig& cfg,
                                  std::string_view identity = {}) noexcept {
        return {sha256(image_bytes), hash_encoder_config(cfg, identity)};
    }
};

struct EmbeddingCacheKeyHash {
    std::size_t operator()(const EmbeddingCacheKey& k) const noexcept {
        std::uint64_t a = 0, b = 0;
        std::memcpy(&a, k.content_sha256.data(), sizeof(a));
        std::memcpy(&b, k.content_sha256.data() + 8U, sizeof(b));
        std::uint64_t x = a ^ (b * 0x9e3779b97f4a7c15ULL) ^ (k.config_hash + 0x9e3779b97f4a7c15ULL + (a << 6U) + (a >> 2U));
        return static_cast<std::size_t>(x);
    }
};

// Header-only byte estimators (avoids linking src/vision/reference.cpp).
inline std::size_t projected_rows_bytes(const ProjectedRows& p) noexcept {
    std::size_t b = p.bf16.size() * sizeof(std::uint16_t);
    for (const auto& d : p.deep) b += d.size() * sizeof(std::uint16_t);
    return b;
}

inline std::size_t span_layout_bytes(const SpanLayout& l) noexcept {
    return l.role.size() * sizeof(SpanLayout::Role) +
           l.lm_pos.size() * sizeof(std::array<std::uint32_t, 3>);
}

inline std::size_t patch_grid_bytes(const PatchGrid& g) noexcept {
    return g.data.size() * sizeof(float) +
           g.y.size() * sizeof(std::uint16_t) +
           g.x.size() * sizeof(std::uint16_t) +
           g.tile_end.size() * sizeof(unsigned);
}

struct CachedEmbedding {
    ProjectedRows projected;
    SpanLayout layout;
    PatchGrid grid;
    std::size_t bytes = 0;  // payload bytes accounted against EmbeddingCache::max_bytes
};

inline std::size_t cached_embedding_bytes(const CachedEmbedding& e) noexcept {
    return projected_rows_bytes(e.projected) + span_layout_bytes(e.layout) + patch_grid_bytes(e.grid);
}

class EmbeddingCache {
public:
    static constexpr std::size_t kDefaultMaxBytes = std::size_t{256} << 20U;  // 256 MiB

    struct Stats {
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;
        std::uint64_t evictions = 0;
        std::uint64_t rejected = 0;
        std::size_t bytes = 0;
        std::size_t entries = 0;
        std::size_t max_bytes = 0;
    };

    using EntryPtr = std::shared_ptr<const CachedEmbedding>;

    explicit EmbeddingCache(std::size_t max_bytes = kDefaultMaxBytes) : max_bytes_(max_bytes) {}

    EntryPtr get(const EmbeddingCacheKey& key) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto it = index_.find(key);
        if (it == index_.end()) {
            ++stats_.misses;
            return nullptr;
        }
        ++stats_.hits;
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->value;
    }

    // Stores (projected, layout, optional grid) under key and returns a shared immutable view.
    // Entries larger than max_bytes are returned but not stored (stats.rejected incremented).
    // Replacing an existing key updates its value and byte accounting and promotes it to MRU.
    EntryPtr put(const EmbeddingCacheKey& key, ProjectedRows projected, SpanLayout layout, PatchGrid grid = {}) {
        auto entry = std::make_shared<CachedEmbedding>();
        entry->projected = std::move(projected);
        entry->layout = std::move(layout);
        entry->grid = std::move(grid);
        entry->bytes = cached_embedding_bytes(*entry);
        const std::size_t bytes = entry->bytes;
        EntryPtr shared = entry;

        const std::lock_guard<std::mutex> lock(mutex_);
        if (const auto it = index_.find(key); it != index_.end()) {
            stats_.bytes -= it->second->bytes;
            lru_.erase(it->second);
            index_.erase(it);
        }
        if (bytes > max_bytes_) {
            ++stats_.rejected;
            return shared;
        }
        while (stats_.bytes + bytes > max_bytes_ && !lru_.empty()) {
            evict_lru_locked();
        }
        lru_.push_front(Node{key, shared, bytes});
        index_.emplace(key, lru_.begin());
        stats_.bytes += bytes;
        return shared;
    }

    bool contains(const EmbeddingCacheKey& key) const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return index_.find(key) != index_.end();
    }

    bool erase(const EmbeddingCacheKey& key) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto it = index_.find(key);
        if (it == index_.end()) return false;
        stats_.bytes -= it->second->bytes;
        lru_.erase(it->second);
        index_.erase(it);
        return true;
    }

    void set_max_bytes(std::size_t new_max_bytes) {
        const std::lock_guard<std::mutex> lock(mutex_);
        max_bytes_ = new_max_bytes;
        while (stats_.bytes > max_bytes_ && !lru_.empty()) {
            evict_lru_locked();
        }
    }

    void clear() {
        const std::lock_guard<std::mutex> lock(mutex_);
        lru_.clear();
        index_.clear();
        stats_.bytes = 0;
    }

    Stats stats() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        Stats s = stats_;
        s.entries = lru_.size();
        s.max_bytes = max_bytes_;
        return s;
    }

    std::size_t max_bytes() const noexcept {
        const std::lock_guard<std::mutex> lock(mutex_);
        return max_bytes_;
    }

    std::size_t used_bytes() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return stats_.bytes;
    }

    std::size_t size() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return lru_.size();
    }

private:
    struct Node {
        EmbeddingCacheKey key;
        EntryPtr value;
        std::size_t bytes = 0;
    };

    void evict_lru_locked() {
        const auto& last = lru_.back();
        stats_.bytes -= last.bytes;
        index_.erase(last.key);
        lru_.pop_back();
        ++stats_.evictions;
    }

    mutable std::mutex mutex_;
    std::size_t max_bytes_ = kDefaultMaxBytes;
    std::list<Node> lru_;  // front = most recently used, back = least recently used
    std::unordered_map<EmbeddingCacheKey, std::list<Node>::iterator, EmbeddingCacheKeyHash> index_;
    Stats stats_{};
};

}  // namespace strix::vision
