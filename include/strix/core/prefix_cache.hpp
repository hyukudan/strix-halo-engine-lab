#pragma once
// Reusable, header-only prefix/turn cache for block-aligned KV + recurrent (GDP/GDN/KDA) state snapshots.
//
// Design:
// - Entries are keyed only at `block_tokens` boundaries (e.g. 64 or 256 tokens), matching the
//   chunk-invariance contract where recurrent state and KV commits happen at absolute block multiples.
// - Block keys are hash-chained (`std::uint64_t` rolling/combined hash of `(prev_hash, token_slice)`),
//   paired with the aligned prefix length, and optionally verified against stored exact tokens to
//   guarantee zero false hits even under hash collisions.
// - O(1) LRU tracking and eviction respecting both `max_entries` and `max_bytes`, returning evicted
//   `EntryId`s so backends can reclaim or reuse their state/KV snapshot slots.
// - Zero external dependencies beyond the C++20 standard library.

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::core {

class PrefixCache {
  public:
    using EntryId = std::uint64_t;
    using BlockHasher = std::uint64_t (*)(std::uint64_t prev_hash,
                                          std::span<const std::uint32_t> block_tokens) noexcept;

    static constexpr EntryId kInvalidEntryId = 0;

    struct Config {
        std::size_t block_tokens = 64;
        std::size_t max_entries = 64;
        std::uint64_t max_bytes = std::numeric_limits<std::uint64_t>::max();
        bool verify_tokens = true;
        std::uint64_t hash_seed = 0;
        // Optional custom block hash function; nullptr uses `default_block_hash`.
        BlockHasher block_hasher = nullptr;
    };

    struct LookupResult {
        EntryId entry_id = kInvalidEntryId;
        std::size_t matched_tokens = 0;

        [[nodiscard]] constexpr bool hit() const noexcept {
            return entry_id != kInvalidEntryId && matched_tokens > 0;
        }
        [[nodiscard]] constexpr explicit operator bool() const noexcept { return hit(); }
    };

    struct InsertResult {
        EntryId entry_id = kInvalidEntryId;
        std::size_t stored_tokens = 0;
        std::vector<EntryId> evicted;
        bool updated_existing = false;

        [[nodiscard]] constexpr bool ok() const noexcept {
            return entry_id != kInvalidEntryId && stored_tokens > 0;
        }
        [[nodiscard]] constexpr explicit operator bool() const noexcept { return ok(); }
    };

    struct Stats {
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;
        std::uint64_t hit_tokens = 0;
        std::uint64_t evictions = 0;
        std::uint64_t bytes_used = 0;
        std::size_t entries = 0;
    };

    explicit PrefixCache() : PrefixCache(Config{}) {}

    explicit PrefixCache(Config cfg) : config_(cfg) {
        if (config_.block_tokens == 0) {
            throw std::invalid_argument("PrefixCache: block_tokens must be >= 1");
        }
    }

    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;
    PrefixCache(PrefixCache&&) noexcept = default;
    PrefixCache& operator=(PrefixCache&&) noexcept = default;
    ~PrefixCache() = default;

    [[nodiscard]] const Config& config() const noexcept { return config_; }

    [[nodiscard]] std::size_t align_down(std::size_t token_count) const noexcept {
        return (token_count / config_.block_tokens) * config_.block_tokens;
    }

    [[nodiscard]] bool is_aligned(std::size_t token_count) const noexcept {
        return token_count % config_.block_tokens == 0;
    }

    [[nodiscard]] static constexpr std::uint64_t mix64(std::uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31U);
    }

    // Helper to fold a version/contract string (e.g. chunk_contract_tag) into `Config::hash_seed`.
    [[nodiscard]] static constexpr std::uint64_t hash_tag(std::string_view tag) noexcept {
        std::uint64_t h = 0xcbf29ce484222325ULL;
        for (const char c : tag) {
            h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));
            h *= 0x100000001b3ULL;
        }
        return mix64(h ^ static_cast<std::uint64_t>(tag.size()));
    }

    [[nodiscard]] static std::uint64_t default_block_hash(
        std::uint64_t prev_hash, std::span<const std::uint32_t> block_slice) noexcept {
        return default_block_hash_impl(prev_hash, block_slice);
    }

    // Lookup longest cached prefix aligned to `block_tokens` with `matched_tokens <= tokens.size()`.
    // Promotes the matched entry to MRU on hit and updates hit/miss/hit_tokens statistics.
    [[nodiscard]] LookupResult lookup_longest(std::span<const std::int32_t> tokens) {
        return lookup_longest_impl(tokens);
    }

    template <std::ranges::contiguous_range Range>
        requires std::same_as<std::remove_cvref_t<std::ranges::range_value_t<Range>>, std::uint32_t>
    [[nodiscard]] LookupResult lookup_longest(const Range& tokens) {
        return lookup_longest_impl(std::span<const std::uint32_t>(std::ranges::data(tokens),
                                                                  std::ranges::size(tokens)));
    }

    // Insert (or update if identical prefix already cached) the longest `block_tokens`-aligned prefix
    // of `tokens`. Evicts LRU entries as needed to satisfy both `max_entries` and `max_bytes`.
    // Returns invalid `entry_id` (and performs no eviction) if `tokens.size() < block_tokens`,
    // `max_entries == 0`, or `size_bytes > max_bytes`.
    [[nodiscard]] InsertResult insert(std::span<const std::int32_t> tokens, std::uint64_t size_bytes) {
        return insert_impl(tokens, size_bytes);
    }

    template <std::ranges::contiguous_range Range>
        requires std::same_as<std::remove_cvref_t<std::ranges::range_value_t<Range>>, std::uint32_t>
    [[nodiscard]] InsertResult insert(const Range& tokens, std::uint64_t size_bytes) {
        return insert_impl(
            std::span<const std::uint32_t>(std::ranges::data(tokens), std::ranges::size(tokens)),
            size_bytes);
    }

    // Promote an existing entry to MRU in O(1). Returns false if `entry_id` is not present.
    bool touch(EntryId entry_id) noexcept {
        const auto it = entries_.find(entry_id);
        if (it == entries_.end()) return false;
        promote_mru(it->second);
        return true;
    }

    // Remove an entry by ID in O(1) (amortized). Returns true if present and removed.
    bool erase(EntryId entry_id) noexcept {
        const auto it = entries_.find(entry_id);
        if (it == entries_.end()) return false;
        remove_entry(it);
        return true;
    }

    // Remove all cached entries without resetting cumulative hit/miss/eviction counters.
    void clear() noexcept {
        entries_.clear();
        index_.clear();
        lru_.clear();
        bytes_used_ = 0;
    }

    void reset_stats() noexcept {
        stats_.hits = 0;
        stats_.misses = 0;
        stats_.hit_tokens = 0;
        stats_.evictions = 0;
    }

    [[nodiscard]] bool contains(EntryId entry_id) const noexcept {
        return entries_.find(entry_id) != entries_.end();
    }

    [[nodiscard]] std::size_t entry_tokens(EntryId entry_id) const noexcept {
        const auto it = entries_.find(entry_id);
        return it == entries_.end() ? 0 : it->second.key.num_tokens;
    }

    [[nodiscard]] std::uint64_t entry_bytes(EntryId entry_id) const noexcept {
        const auto it = entries_.find(entry_id);
        return it == entries_.end() ? 0 : it->second.size_bytes;
    }

    [[nodiscard]] Stats stats() const noexcept {
        Stats s = stats_;
        s.bytes_used = bytes_used_;
        s.entries = entries_.size();
        return s;
    }

  private:
    struct BlockKey {
        std::uint64_t hash = 0;
        std::size_t num_tokens = 0;

        [[nodiscard]] bool operator==(const BlockKey&) const noexcept = default;
    };

    struct BlockKeyHash {
        [[nodiscard]] std::size_t operator()(const BlockKey& k) const noexcept {
            const std::uint64_t mixed = mix64(k.hash ^ static_cast<std::uint64_t>(k.num_tokens));
            return static_cast<std::size_t>(mixed);
        }
    };

    struct Entry {
        EntryId id = kInvalidEntryId;
        BlockKey key{};
        std::uint64_t size_bytes = 0;
        std::list<EntryId>::iterator lru_it{};
        std::vector<std::uint32_t> tokens;
    };

    template <class TokenT>
    [[nodiscard]] static std::uint64_t default_block_hash_impl(
        std::uint64_t prev_hash, std::span<const TokenT> block_slice) noexcept {
        std::uint64_t h = mix64(prev_hash ^ (static_cast<std::uint64_t>(block_slice.size()) *
                                             0x9e3779b97f4a7c15ULL));
        std::size_t i = 0;
        for (; i + 1U < block_slice.size(); i += 2U) {
            const std::uint64_t lo = static_cast<std::uint32_t>(block_slice[i]);
            const std::uint64_t hi = static_cast<std::uint32_t>(block_slice[i + 1U]);
            h = mix64(h ^ (lo | (hi << 32U)));
        }
        if (i < block_slice.size()) {
            const std::uint64_t tail = static_cast<std::uint32_t>(block_slice[i]);
            h = mix64(h ^ (tail | (1ULL << 63U)));
        }
        return h;
    }

    [[nodiscard]] std::uint64_t initial_chain_hash() const noexcept {
        return mix64(config_.hash_seed ^ 0x517cc1b727220a95ULL);
    }

    template <class TokenT>
    [[nodiscard]] std::uint64_t step_block_hash(std::uint64_t prev_hash,
                                                std::span<const TokenT> block_slice,
                                                std::vector<std::uint32_t>& scratch) const {
        if (config_.block_hasher == nullptr) {
            return default_block_hash_impl(prev_hash, block_slice);
        }
        if constexpr (std::same_as<TokenT, std::uint32_t>) {
            return config_.block_hasher(prev_hash, block_slice);
        } else {
            scratch.resize(block_slice.size());
            for (std::size_t i = 0; i < block_slice.size(); ++i) {
                scratch[i] = static_cast<std::uint32_t>(block_slice[i]);
            }
            return config_.block_hasher(prev_hash, scratch);
        }
    }

    template <class TokenT>
    [[nodiscard]] bool verify_match(const Entry& entry, std::span<const TokenT> tokens,
                                    std::size_t prefix_tokens) const noexcept {
        if (!config_.verify_tokens) return true;
        if (entry.tokens.size() != prefix_tokens || tokens.size() < prefix_tokens) return false;
        for (std::size_t i = 0; i < prefix_tokens; ++i) {
            if (entry.tokens[i] != static_cast<std::uint32_t>(tokens[i])) return false;
        }
        return true;
    }

    void promote_mru(Entry& entry) noexcept {
        if (entry.lru_it != lru_.begin()) {
            lru_.splice(lru_.begin(), lru_, entry.lru_it);
        }
    }

    void remove_from_index(const BlockKey& key, EntryId id) noexcept {
        const auto idx_it = index_.find(key);
        if (idx_it == index_.end()) return;
        auto& bucket = idx_it->second;
        for (std::size_t i = 0; i < bucket.size(); ++i) {
            if (bucket[i] == id) {
                bucket[i] = bucket.back();
                bucket.pop_back();
                break;
            }
        }
        if (bucket.empty()) {
            index_.erase(idx_it);
        }
    }

    void remove_entry(std::unordered_map<EntryId, Entry>::iterator it) noexcept {
        const EntryId id = it->first;
        const BlockKey key = it->second.key;
        bytes_used_ -= it->second.size_bytes;
        lru_.erase(it->second.lru_it);
        entries_.erase(it);
        remove_from_index(key, id);
    }

    EntryId evict_one_lru() noexcept {
        const EntryId victim_id = lru_.back();
        const auto it = entries_.find(victim_id);
        remove_entry(it);
        ++stats_.evictions;
        return victim_id;
    }

    template <class TokenT>
    [[nodiscard]] LookupResult lookup_longest_impl(std::span<const TokenT> tokens) {
        const std::size_t num_blocks = tokens.size() / config_.block_tokens;
        if (num_blocks == 0 || entries_.empty()) {
            ++stats_.misses;
            return LookupResult{};
        }

        std::vector<std::uint64_t> block_hashes;
        block_hashes.reserve(num_blocks);
        std::vector<std::uint32_t> scratch;

        std::uint64_t h = initial_chain_hash();
        for (std::size_t b = 0; b < num_blocks; ++b) {
            const auto slice = tokens.subspan(b * config_.block_tokens, config_.block_tokens);
            h = step_block_hash(h, slice, scratch);
            block_hashes.push_back(h);
        }

        // Probe from longest aligned prefix down to shortest so a true hit performs at most one verification.
        for (std::size_t b = num_blocks; b-- > 0;) {
            const std::size_t prefix_tokens = (b + 1U) * config_.block_tokens;
            const BlockKey key{block_hashes[b], prefix_tokens};
            const auto idx_it = index_.find(key);
            if (idx_it == index_.end()) continue;

            for (const EntryId id : idx_it->second) {
                const auto entry_it = entries_.find(id);
                if (entry_it == entries_.end()) continue;
                if (verify_match(entry_it->second, tokens, prefix_tokens)) {
                    promote_mru(entry_it->second);
                    ++stats_.hits;
                    stats_.hit_tokens += prefix_tokens;
                    return LookupResult{id, prefix_tokens};
                }
            }
        }

        ++stats_.misses;
        return LookupResult{};
    }

    template <class TokenT>
    [[nodiscard]] InsertResult insert_impl(std::span<const TokenT> tokens, std::uint64_t size_bytes) {
        const std::size_t num_blocks = tokens.size() / config_.block_tokens;
        const std::size_t aligned_tokens = num_blocks * config_.block_tokens;
        if (aligned_tokens == 0 || config_.max_entries == 0 || size_bytes > config_.max_bytes) {
            return InsertResult{};
        }

        std::vector<std::uint32_t> scratch;
        std::uint64_t h = initial_chain_hash();
        for (std::size_t b = 0; b < num_blocks; ++b) {
            const auto slice = tokens.subspan(b * config_.block_tokens, config_.block_tokens);
            h = step_block_hash(h, slice, scratch);
        }
        const BlockKey key{h, aligned_tokens};

        // Deduplicate: update in place if the exact prefix is already cached.
        if (const auto idx_it = index_.find(key); idx_it != index_.end()) {
            for (const EntryId existing_id : idx_it->second) {
                const auto entry_it = entries_.find(existing_id);
                if (entry_it == entries_.end()) continue;
                if (verify_match(entry_it->second, tokens, aligned_tokens)) {
                    InsertResult res;
                    res.entry_id = existing_id;
                    res.stored_tokens = aligned_tokens;
                    res.updated_existing = true;

                    promote_mru(entry_it->second);
                    const std::uint64_t old_bytes = entry_it->second.size_bytes;
                    bytes_used_ -= old_bytes;
                    while (lru_.size() > 1U && size_bytes > config_.max_bytes - bytes_used_) {
                        res.evicted.push_back(evict_one_lru());
                    }
                    entry_it->second.size_bytes = size_bytes;
                    bytes_used_ += size_bytes;
                    return res;
                }
            }
        }

        InsertResult res;
        while (!lru_.empty() &&
               (entries_.size() >= config_.max_entries ||
                size_bytes > config_.max_bytes - bytes_used_)) {
            res.evicted.push_back(evict_one_lru());
        }

        const EntryId new_id = next_entry_id_++;
        lru_.push_front(new_id);

        Entry entry;
        entry.id = new_id;
        entry.key = key;
        entry.size_bytes = size_bytes;
        entry.lru_it = lru_.begin();
        if (config_.verify_tokens) {
            entry.tokens.resize(aligned_tokens);
            for (std::size_t i = 0; i < aligned_tokens; ++i) {
                entry.tokens[i] = static_cast<std::uint32_t>(tokens[i]);
            }
        }

        entries_.emplace(new_id, std::move(entry));
        index_[key].push_back(new_id);
        bytes_used_ += size_bytes;

        res.entry_id = new_id;
        res.stored_tokens = aligned_tokens;
        res.updated_existing = false;
        return res;
    }

    Config config_{};
    std::unordered_map<EntryId, Entry> entries_;
    std::unordered_map<BlockKey, std::vector<EntryId>, BlockKeyHash> index_;
    std::list<EntryId> lru_;
    std::uint64_t bytes_used_ = 0;
    EntryId next_entry_id_ = 1;
    Stats stats_{};
};

}  // namespace strix::core
