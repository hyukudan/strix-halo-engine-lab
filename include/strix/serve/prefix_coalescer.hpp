#pragma once
// Shared-prefix single-read coalescer and pin-aware LRU cache helper.
//
// Inspired by Halogen/Loom 0.23.12 serving:
//   1. Concurrent requests arriving with overlapping token prefixes are grouped so
//      the longest shared prefix is prefilled ONCE by a leader request, and child
//      followers reuse the computed KV handle / prefix token count.
//   2. Pin-aware LRU eviction protects frequently-reused system/tool prefixes
//      (pin_count > 0) from eviction when cache capacity fills.
//
// Header-only and standard-library-only; callers synchronize access if shared
// across threads.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace strix::serve {

[[nodiscard]] inline std::size_t longest_common_prefix(std::span<const std::uint32_t> a,
                                                       std::span<const std::uint32_t> b) noexcept {
    const std::size_t limit = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < limit && a[i] == b[i]) ++i;
    return i;
}

struct CoalesceRequest {
    std::uint64_t id = 0;
    std::vector<std::uint32_t> tokens;
    std::uint64_t arrival_seq = 0;
};

struct CoalesceGroup {
    std::uint64_t leader_id = 0;
    std::uint64_t kv_handle = 0;
    std::size_t shared_prefix_len = 0;
    std::vector<std::uint32_t> shared_prefix;
    std::vector<std::uint64_t> follower_ids;

    [[nodiscard]] bool is_shared() const noexcept { return !follower_ids.empty() && shared_prefix_len > 0; }
    [[nodiscard]] std::size_t member_count() const noexcept { return 1U + follower_ids.size(); }
};

struct CoalescePlan {
    std::vector<CoalesceGroup> groups;
    std::uint64_t total_requests = 0;
    std::uint64_t saved_prefill_tokens = 0;
    std::uint64_t groups_shared = 0;
};

struct PrefixCoalescerConfig {
    std::size_t min_shared_prefix = 16;
    std::size_t max_group_size = 0;       // 0 = unlimited
    bool reserve_final_token = true;      // keep >= 1 token unshared per request for last-token logits
};

class PrefixCoalescer {
public:
    explicit PrefixCoalescer(PrefixCoalescerConfig config = {}) noexcept : config_(config) {}

    [[nodiscard]] const PrefixCoalescerConfig& config() const noexcept { return config_; }

    // Groups concurrent requests by longest overlapping prefix so each group's shared
    // prefix is prefilled once by its leader and reused by its follower_ids.
    [[nodiscard]] CoalescePlan plan(std::span<const CoalesceRequest> requests) const {
        CoalescePlan result;
        result.total_requests = static_cast<std::uint64_t>(requests.size());
        if (requests.empty()) return result;

        // Stable order by (arrival_seq, id).
        std::vector<std::size_t> order(requests.size());
        for (std::size_t i = 0; i < requests.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
            if (requests[lhs].arrival_seq != requests[rhs].arrival_seq)
                return requests[lhs].arrival_seq < requests[rhs].arrival_seq;
            return requests[lhs].id < requests[rhs].id;
        });

        const auto matchable_len = [&](std::size_t idx) noexcept -> std::size_t {
            const std::size_t n = requests[idx].tokens.size();
            if (!config_.reserve_final_token) return n;
            return n > 0 ? n - 1U : 0U;
        };

        const auto effective_lcp = [&](std::size_t a, std::size_t b) noexcept -> std::size_t {
            const std::size_t cap_a = matchable_len(a);
            const std::size_t cap_b = matchable_len(b);
            if (cap_a == 0 || cap_b == 0) return 0;
            return longest_common_prefix(
                std::span<const std::uint32_t>(requests[a].tokens.data(), cap_a),
                std::span<const std::uint32_t>(requests[b].tokens.data(), cap_b));
        };

        std::vector<bool> assigned(requests.size(), false);
        std::size_t remaining = requests.size();

        while (remaining > 0) {
            // Find the unassigned pair with the longest shared prefix >= min_shared_prefix.
            std::size_t best_lcp = 0;
            std::size_t best_i = 0;
            std::size_t best_j = 0;
            bool found_pair = false;

            for (std::size_t oi = 0; oi < order.size(); ++oi) {
                const std::size_t i = order[oi];
                if (assigned[i]) continue;
                for (std::size_t oj = oi + 1; oj < order.size(); ++oj) {
                    const std::size_t j = order[oj];
                    if (assigned[j]) continue;
                    const std::size_t lcp = effective_lcp(i, j);
                    if (lcp >= config_.min_shared_prefix && lcp > best_lcp) {
                        best_lcp = lcp;
                        best_i = i;
                        best_j = j;
                        found_pair = true;
                    }
                }
            }

            if (!found_pair) break;

            // Build the group starting with the earliest-ordered member as leader.
            CoalesceGroup group;
            group.shared_prefix_len = best_lcp;
            group.shared_prefix.assign(
                requests[best_i].tokens.begin(),
                requests[best_i].tokens.begin() + static_cast<std::ptrdiff_t>(best_lcp));
            group.leader_id = requests[best_i].id;
            group.follower_ids.push_back(requests[best_j].id);
            assigned[best_i] = true;
            assigned[best_j] = true;
            remaining -= 2U;

            const std::span<const std::uint32_t> target_prefix(group.shared_prefix.data(), best_lcp);
            for (const std::size_t k : order) {
                if (assigned[k]) continue;
                if (config_.max_group_size > 0 && group.member_count() >= config_.max_group_size) break;
                if (matchable_len(k) < best_lcp) continue;
                if (longest_common_prefix(
                        std::span<const std::uint32_t>(requests[k].tokens.data(), best_lcp),
                        target_prefix) == best_lcp) {
                    group.follower_ids.push_back(requests[k].id);
                    assigned[k] = true;
                    --remaining;
                }
            }

            result.saved_prefill_tokens += static_cast<std::uint64_t>(group.follower_ids.size()) *
                                           static_cast<std::uint64_t>(group.shared_prefix_len);
            ++result.groups_shared;
            result.groups.push_back(std::move(group));
        }

        // Any remaining requests become singleton groups in arrival order.
        for (const std::size_t idx : order) {
            if (assigned[idx]) continue;
            CoalesceGroup singleton;
            singleton.leader_id = requests[idx].id;
            result.groups.push_back(std::move(singleton));
        }

        return result;
    }

private:
    PrefixCoalescerConfig config_{};
};

struct PrefixCacheEntry {
    std::uint64_t key = 0;
    std::uint64_t kv_handle = 0;
    std::size_t token_count = 0;
    std::size_t bytes = 0;
    std::uint32_t pin_count = 0;
    std::uint64_t last_access_seq = 0;
    std::uint64_t hit_count = 0;
};

struct PrefixLruConfig {
    std::size_t max_entries = 0;  // 0 = unlimited
    std::size_t max_bytes = 0;    // 0 = unlimited
};

struct PrefixLruInsertResult {
    bool inserted = false;
    bool hit = false;
    std::vector<std::uint64_t> evicted_handles;
};

// Pin-aware LRU cache for prefix KV handles.
// Front of lru_ is most-recently-used; back is least-recently-used.
// Eviction skips any entry with pin_count > 0.
class PinAwarePrefixLru {
public:
    explicit PinAwarePrefixLru(PrefixLruConfig config = {}) noexcept : config_(config) {}

    [[nodiscard]] const PrefixLruConfig& config() const noexcept { return config_; }

    PrefixLruInsertResult insert_or_touch(std::uint64_t key, std::uint64_t kv_handle,
                                          std::size_t token_count, std::size_t bytes) {
        PrefixLruInsertResult result;
        if (const auto it = index_.find(key); it != index_.end()) {
            auto& entry = *it->second;
            const std::size_t old_bytes = entry.bytes;
            if (bytes > old_bytes && !can_fit_additional(bytes - old_bytes, 0, key)) {
                evict_unpinned_for(bytes - old_bytes, 0, key, result.evicted_handles);
                if (!can_fit_additional(bytes - old_bytes, 0, key)) {
                    ++eviction_refused_all_pinned_;
                    return result;
                }
            }
            used_bytes_ = used_bytes_ - old_bytes + bytes;
            entry.kv_handle = kv_handle;
            entry.token_count = token_count;
            entry.bytes = bytes;
            entry.last_access_seq = ++access_seq_;
            ++entry.hit_count;
            ++hits_;
            lru_.splice(lru_.begin(), lru_, it->second);
            result.inserted = true;
            result.hit = true;
            return result;
        }

        if (config_.max_bytes > 0 && bytes > config_.max_bytes) {
            ++eviction_refused_all_pinned_;
            return result;
        }

        if (!can_fit_additional(bytes, 1, key)) {
            evict_unpinned_for(bytes, 1, key, result.evicted_handles);
            if (!can_fit_additional(bytes, 1, key)) {
                ++eviction_refused_all_pinned_;
                return result;
            }
        }

        PrefixCacheEntry entry;
        entry.key = key;
        entry.kv_handle = kv_handle;
        entry.token_count = token_count;
        entry.bytes = bytes;
        entry.last_access_seq = ++access_seq_;
        lru_.push_front(entry);
        index_[key] = lru_.begin();
        used_bytes_ += bytes;
        result.inserted = true;
        return result;
    }

    std::optional<PrefixCacheEntry> find_and_touch(std::uint64_t key) {
        const auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return std::nullopt;
        }
        auto& entry = *it->second;
        entry.last_access_seq = ++access_seq_;
        ++entry.hit_count;
        ++hits_;
        lru_.splice(lru_.begin(), lru_, it->second);
        return entry;
    }

    bool pin(std::uint64_t key) noexcept {
        const auto it = index_.find(key);
        if (it == index_.end()) return false;
        if (it->second->pin_count < std::numeric_limits<std::uint32_t>::max()) {
            if (it->second->pin_count == 0) ++pinned_count_;
            ++it->second->pin_count;
        }
        return true;
    }

    bool unpin(std::uint64_t key) noexcept {
        const auto it = index_.find(key);
        if (it == index_.end() || it->second->pin_count == 0) return false;
        --it->second->pin_count;
        if (it->second->pin_count == 0) --pinned_count_;
        return true;
    }

    bool erase(std::uint64_t key) noexcept {
        const auto it = index_.find(key);
        if (it == index_.end()) return false;
        if (it->second->pin_count > 0) --pinned_count_;
        used_bytes_ -= it->second->bytes;
        lru_.erase(it->second);
        index_.erase(it);
        return true;
    }

    [[nodiscard]] bool contains(std::uint64_t key) const noexcept { return index_.find(key) != index_.end(); }

    [[nodiscard]] std::optional<PrefixCacheEntry> get(std::uint64_t key) const noexcept {
        const auto it = index_.find(key);
        if (it == index_.end()) return std::nullopt;
        return *it->second;
    }

    [[nodiscard]] std::size_t size() const noexcept { return lru_.size(); }
    [[nodiscard]] std::size_t used_bytes() const noexcept { return used_bytes_; }
    [[nodiscard]] std::size_t pinned_count() const noexcept { return pinned_count_; }
    [[nodiscard]] std::uint64_t hits() const noexcept { return hits_; }
    [[nodiscard]] std::uint64_t misses() const noexcept { return misses_; }
    [[nodiscard]] std::uint64_t evictions() const noexcept { return evictions_; }
    [[nodiscard]] std::uint64_t eviction_refused_all_pinned() const noexcept { return eviction_refused_all_pinned_; }

private:
    [[nodiscard]] bool can_fit_additional(std::size_t extra_bytes, std::size_t extra_entries,
                                          std::uint64_t /*skip_key*/) const noexcept {
        if (config_.max_entries > 0 && lru_.size() + extra_entries > config_.max_entries) return false;
        if (config_.max_bytes > 0) {
            if (extra_bytes > config_.max_bytes) return false;
            if (used_bytes_ > config_.max_bytes - extra_bytes) return false;
        }
        return true;
    }

    void evict_unpinned_for(std::size_t extra_bytes, std::size_t extra_entries,
                            std::uint64_t skip_key, std::vector<std::uint64_t>& evicted_handles) {
        if (lru_.empty()) return;
        auto it = lru_.end();
        while (it != lru_.begin() && !can_fit_additional(extra_bytes, extra_entries, skip_key)) {
            --it;
            if (it->pin_count > 0 || it->key == skip_key) continue;
            const auto to_erase = it;
            evicted_handles.push_back(to_erase->kv_handle);
            used_bytes_ -= to_erase->bytes;
            index_.erase(to_erase->key);
            it = lru_.erase(to_erase);
            ++evictions_;
        }
    }

    PrefixLruConfig config_{};
    std::list<PrefixCacheEntry> lru_;
    std::unordered_map<std::uint64_t, std::list<PrefixCacheEntry>::iterator> index_;
    std::size_t used_bytes_ = 0;
    std::size_t pinned_count_ = 0;
    std::uint64_t access_seq_ = 0;
    std::uint64_t hits_ = 0;
    std::uint64_t misses_ = 0;
    std::uint64_t evictions_ = 0;
    std::uint64_t eviction_refused_all_pinned_ = 0;
};

} // namespace strix::serve
