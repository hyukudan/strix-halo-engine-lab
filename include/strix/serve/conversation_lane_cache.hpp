#pragma once

#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/conversation_snapshot_cache.hpp"
#include "strix/serve/paged_prefix.hpp"

#include <algorithm>
#include <exception>
#include <iterator>
#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

namespace strix::serve {

// The incumbent conversation checkpoint borrows append-only planes on one
// lane. A paged checkpoint instead owns page references across all lanes of
// the same backend, including after the producer retires.
// A paged home also keeps a finished reply (prompt ++ reply, the decode end)
// under the lane store's rule (CohortLaneStore::retire): only when the backend
// certifies decode-written rows equal to prefill-written rows
// (CohortBackend::decode_rows_reusable) and the frontier is a restore point.
class ConversationLaneCache final : public CohortLaneHome {
public:
    enum class Storage { lane, paged };

    struct Stats {
        std::uint64_t hits = 0;
        std::uint64_t leaf_hits = 0;
        std::uint64_t misses = 0;
        std::uint64_t restored_rows = 0;
        std::uint64_t captures = 0;
        std::uint64_t capture_failed = 0;
        std::uint64_t restore_declined = 0;
        std::uint64_t restore_failed = 0;
        std::uint64_t miss_no_match = 0;
        std::uint64_t miss_ineligible = 0;
        std::uint64_t miss_declined = 0;
        std::uint64_t miss_failed = 0;
    };

    ConversationLaneCache(CohortBackend& backend, std::uint64_t bytes, std::uint32_t slice,
                          Storage storage = Storage::lane)
        : backend_(backend), cache_(storage == Storage::lane ? bytes : 0U),
          slice_(slice), tail_(backend.prompt_tail_rows()), held_back_(!backend.prefill_emits_first()) {
        if (storage == Storage::paged) paged_.emplace(bytes);
        else leaves_.resize(backend.lanes());
    }

    [[nodiscard]] static bool uses_lane_checkpoint(const CohortBackend& backend, std::uint64_t bytes) {
        return bytes != 0U && backend.paged_kv_block_rows() == 0U;
    }

    // Only ordinary nonterminal slices are candidates: both prompts run the
    // same physical chunk here, even if they can absorb different final tails.
    [[nodiscard]] std::size_t common_checkpoint(const CohortRequest& request,
                                                 const CohortRequest& producer) const {
        if (!request.reuse || !producer.retain || !eligible(request) || !eligible(producer)) return 0U;
        if (const auto limit = std::min(checkpoint(request), checkpoint(producer)); limit >= slice_) {
            const auto first = std::span(request.prompt).first(slice_);
            if (std::ranges::equal(first, std::span(producer.prompt).first(slice_))) return slice_;
        }
        return 0U;
    }

    [[nodiscard]] bool has_paged_prefix(const CohortRequest& request) const {
        if (!paged_ || !request.reuse || !eligible(request)) return false;
        try {
            return paged_match(request).entry != 0U;
        } catch (const std::exception&) {
            return false;
        }
    }

    [[nodiscard]] std::uint64_t resident_prefix_rows(std::uint32_t lane,
                                                     const CohortRequest& request) const noexcept override {
        // Shared pages have the same affinity for every slot.
        if (paged_ || !request.reuse) return 0U;
        const auto* entry = cache_.find(identity(lane), lookup_key(request));
        return entry ? entry->frontier : 0U;
    }

    [[nodiscard]] unsigned idle_lane_priority(std::uint32_t lane) const noexcept override {
        if (!cache_.get(id(lane))) return 2U;
        return cache_.oldest() == id(lane) ? 1U : 0U;
    }

    std::uint64_t admit(std::uint32_t lane, const CohortRequest& request) override {
        if (paged_) {
            if (!request.reuse || !eligible(request)) {
                ++stats_.misses;
                ++stats_.miss_ineligible;
                return 0U;
            }
            try {
                const auto hit = paged_match(request);
                if (!hit.entry) {
                    ++stats_.misses;
                    ++stats_.miss_no_match;
                    return 0U;
                }
                if (backend_.restore_lane_prefix(lane, hit.tokens, paged_->state(hit.entry))) {
                    paged_->touch(hit.entry);
                    ++stats_.hits;
                    stats_.restored_rows += hit.tokens;
                    return hit.tokens;
                }
                ++stats_.restore_declined;
                ++stats_.misses;
                ++stats_.miss_declined;
            } catch (const std::exception&) {
                // A failed restore falls back to the lane's fresh prefill.
                ++stats_.restore_failed;
                ++stats_.misses;
                ++stats_.miss_failed;
            }
            return 0U;
        }
        if (request.reuse && !request.prompt_scores && !request.embeds) {
            const auto* entry = cache_.lookup(identity(lane), lookup_key(request));
            if (entry) {
                try {
                    if (backend_.restore_lane_checkpoint(lane, entry->frontier, *cache_.state(entry->id))) {
                        cache_.touch(entry->id);
                        (void)cache_.acquire(entry->id);
                        ++stats_.hits;
                        stats_.restored_rows += entry->frontier;
                        return entry->frontier;
                    }
                    ++stats_.restore_declined;
                    ++stats_.misses;
                    ++stats_.miss_declined;
                } catch (const std::exception&) {
                    // Cold prefill resets the lane if restoring its image failed.
                    ++stats_.restore_failed;
                    ++stats_.misses;
                    ++stats_.miss_failed;
                }
            } else {
                ++stats_.misses;
                ++stats_.miss_no_match;
            }
        } else {
            ++stats_.misses;
            ++stats_.miss_ineligible;
        }
        forget_resident(lane);
        return 0U;
    }

    std::uint64_t admit_with_leaf(std::uint32_t lane, const CohortRequest& request,
            const session::PromptLeafKey& key, std::shared_ptr<const session::PromptLeaf>& leaf) override {
        leaf.reset();
        if (request.reuse && eligible(request) && !held_back_) {
            if (paged_) {
                const auto hit = paged_->find_leaf(key, request.prompt);
                if (hit.entry) {
                    if (backend_.restore_lane_prefix(lane, hit.tokens, paged_->state(hit.entry))) {
                        leaf = paged_->leaf(hit.entry);
                        paged_->touch(hit.entry);
                        ++stats_.hits;
                        ++stats_.leaf_hits;
                        stats_.restored_rows += hit.tokens;
                        return hit.tokens;
                    }
                    ++stats_.restore_declined;
                }
            } else if (const auto& saved = leaves_.at(lane); saved && saved->matches(key, request.prompt.size())) {
                const auto* entry = cache_.keep().find_prompt(leaf_identity(lane), request.prompt);
                if (entry && cache_.acquire(entry->id)) {
                    const auto* image = cache_.state(entry->id);
                    if (image && backend_.restore_lane_checkpoint(lane, entry->frontier, *image)) {
                        leaf = saved;
                        cache_.touch(entry->id);
                        ++stats_.hits;
                        ++stats_.leaf_hits;
                        stats_.restored_rows += entry->frontier;
                        return entry->frontier;
                    }
                    if (image) ++stats_.restore_declined;
                    cache_.release(entry->id);
                }
            }
        }
        return admit(lane, request);
    }

    void prompt_leaf(std::uint32_t lane, const CohortRequest& request, std::span<const std::uint32_t> committed,
                     std::shared_ptr<const session::PromptLeaf> leaf) noexcept override {
        if (!leaf || !request.retain || held_back_ || !eligible(request) ||
            leaf->tokens != request.prompt || !std::ranges::equal(committed, request.prompt)) return;
        try {
            if (paged_) {
                if (committed.size() % attn::kv_grouped_rows::prefix_page_rows != 0U ||
                    paged_->find_leaf(leaf->key, committed).entry) return;
                const auto bytes = backend_.lane_prefix_bytes(lane, committed.size());
                if (!bytes || bytes > UINT64_MAX - leaf->bytes()) return;
                const auto charge = PagedEntries::charge(bytes + leaf->bytes(), committed.size());
                if (!paged_->admits(charge)) return;
                if (auto image = backend_.capture_lane_prefix(lane, committed.size())) {
                    if (paged_->insert(committed, charge, std::move(image), std::move(leaf))) ++stats_.captures;
                } else {
                    ++stats_.capture_failed;
                }
            } else {
                // Capture before dropping a borrowed cut. The old and staged
                // images must fit together until the transfer has completed.
                const auto bytes = backend_.lane_checkpoint_bytes(lane, committed.size());
                if (!bytes || bytes > UINT64_MAX - leaf->bytes() ||
                    !cache_.can_stage(bytes + leaf->bytes(), committed.size())) return;
                auto state = backend_.capture_lane_checkpoint(lane, committed.size());
                if (state.size() != bytes) {
                    ++stats_.capture_failed;
                    return;
                }
                KeepCandidate candidate{id(lane), leaf_identity(lane), KeepKind::prompt_end,
                                        {committed.begin(), committed.end()}, committed.size(), bytes};
                forget_resident(lane);
                if (!cache_.prepare(std::move(candidate), std::move(state), leaf->bytes())) return;
                cache_.commit(true);
                ++stats_.captures;
                if (cache_.acquire(id(lane))) leaves_.at(lane) = std::move(leaf);
            }
        } catch (const std::exception&) {
            // An optional snapshot failure never publishes a score by itself.
            ++stats_.capture_failed;
        }
    }

    void prefill_checkpoint(std::uint32_t lane, const CohortRequest& request,
                            std::span<const std::uint32_t> key) noexcept override {
        if (paged_) {
            if (request.retain && eligible(request) && !key.empty() &&
                key.size() <= checkpoint(request) && key.size() % slice_ == 0U) {
                try {
                    capture_paged(lane, key, std::span(request.prompt).first(key.size() + 1U));
                } catch (const std::exception&) {
                    // Retention is optional; the committed lane stays usable.
                    ++stats_.capture_failed;
                }
            }
            return;
        }
        if (!request.retain || key.empty() || key.size() != checkpoint(request)) return;
        const auto lane_id = id(lane);
        const auto* previous = cache_.get(lane_id);
        if (previous && previous->frontier >= key.size()) return;
        try {
            const auto bytes = backend_.lane_checkpoint_bytes(lane, key.size());
            const auto charge = ConversationKeep::charged_bytes(bytes, key.size());
            const auto budget = cache_.budget();
            const auto other_bytes = cache_.bytes() - (previous ? previous->bytes : 0U);
            // Appends leave the previous checkpoint's borrowed prefix intact.
            // Keep it if the replacement cannot fit alongside the other lanes.
            if (bytes == 0U || charge > budget || other_bytes > budget - charge) return;
            // Capture before the lane's previous checkpoint goes: a capture that throws or returns another size
            // stores nothing, and then the previous checkpoint must still be there.
            auto state = backend_.capture_lane_checkpoint(lane, key.size());
            if (state.size() != bytes) {
                ++stats_.capture_failed;
                return;
            }
            forget_resident(lane);
            KeepCandidate candidate{lane_id, identity(lane), KeepKind::prompt_end,
                                    {key.begin(), key.end()}, key.size(), bytes};
            if (!cache_.prepare(std::move(candidate), std::move(state))) return;
            cache_.commit(true);
            ++stats_.captures;
            (void)cache_.acquire(lane_id);
        } catch (const std::exception&) {
            // Retention is optional. Capture only reads committed state.
            ++stats_.capture_failed;
        }
    }

    void prompt_read(std::uint32_t, const CohortRequest&, std::span<const std::uint32_t>) noexcept override {}

    void retire(std::uint32_t lane, const CohortRequest& request, std::span<const std::uint32_t> committed,
                bool complete) noexcept override {
        if (paged_ && complete) publish_decode_end(lane, request, committed);
        cache_.release(id(lane));
        if (!complete) forget_resident(lane);
    }

    void forget_resident(std::uint32_t lane) noexcept override {
        cache_.release(id(lane));
        (void)cache_.erase(id(lane), KeepEvict::replaced);
        if (lane < leaves_.size()) leaves_[lane].reset();
    }

    // Kept entries and their charged bytes (paged home: shared prefix images; lane home: lane checkpoints).
    [[nodiscard]] std::size_t entries() const noexcept { return paged_ ? paged_->size() : cache_.size(); }
    [[nodiscard]] std::uint64_t retained_bytes() const noexcept { return paged_ ? paged_->bytes() : cache_.bytes(); }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] CohortCacheStats cache_stats() const noexcept override {
        return {
            .entries = entries(),
            .bytes = retained_bytes(),
            .hits = stats_.hits,
            .misses = stats_.misses,
            .restored_rows = stats_.restored_rows,
            .capture_failed = stats_.capture_failed,
            .restore_declined = stats_.restore_declined,
            .restore_failed = stats_.restore_failed,
            .miss_no_match = stats_.miss_no_match,
            .miss_ineligible = stats_.miss_ineligible,
            .miss_declined = stats_.miss_declined,
            .miss_failed = stats_.miss_failed,
        };
    }

private:
    class PagedEntries {
    public:
        explicit PagedEntries(std::uint64_t budget) : budget_(budget) {}

        [[nodiscard]] static std::uint64_t charge(std::uint64_t bytes, std::size_t tokens) noexcept {
            // Reserve index and owner metadata as well as payload and exact key.
            constexpr std::uint64_t per_block = 64U;
            const auto blocks = tokens / attn::kv_grouped_rows::prefix_page_rows;
            if (blocks > (UINT64_MAX - bytes) / per_block) return UINT64_MAX;
            return ConversationKeep::charged_bytes(bytes + blocks * per_block, tokens);
        }

        [[nodiscard]] PrefixMatch find(std::span<const std::uint32_t> tokens) const {
            return index_.lookup({}, tokens);
        }
        [[nodiscard]] PrefixMatch find_leaf(const session::PromptLeafKey& key,
                                            std::span<const std::uint32_t> tokens) const {
            const auto match = index_.lookup_exact(leaf_index(key), tokens);
            if (!match.entry) return {};
            const auto& row = leaf(match.entry);
            return row && row->matches(key, tokens.size()) ? match : PrefixMatch{};
        }
        [[nodiscard]] const std::shared_ptr<const session::PromptLeaf>& leaf(std::uint64_t id) const {
            return entries_.at(id)->leaf;
        }
        [[nodiscard]] const CohortPrefixImage& state(std::uint64_t id) const {
            return *entries_.at(id)->image;
        }
        void touch(std::uint64_t id) {
            lru_.splice(lru_.end(), lru_, entries_.at(id));
        }
        // A charge above the whole budget can never be kept; nothing is evicted to find that out.
        [[nodiscard]] bool admits(std::uint64_t charge) const noexcept { return charge <= budget_; }
        [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
        [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
        // The caller holds the captured image. Everything that can refuse or throw (the directory seal, the list
        // node, the map node) happens before the first eviction, so a failed insert leaves the kept entries as they
        // were; the evictions and the publication that follow cannot fail.
        bool insert(std::span<const std::uint32_t> tokens, std::uint64_t charge,
                    std::unique_ptr<const CohortPrefixImage> image,
                    std::shared_ptr<const session::PromptLeaf> leaf = {}) {
            if (!image || charge > budget_) return false;
            const auto id = index_.seal(leaf ? leaf_index(leaf->key) : PrefixKey{}, tokens);
            if (id == 0U) return false;
            std::list<Entry> node;
            try {
                node.push_back({id, charge, std::move(image), std::move(leaf)});
                entries_.emplace(id, node.begin());
            } catch (...) {
                index_.withdraw(id);
                throw;
            }
            while (bytes_ > budget_ - charge) {
                const auto& entry = lru_.front();
                index_.withdraw(entry.id);
                entries_.erase(entry.id);
                bytes_ -= entry.charge;
                lru_.pop_front();
            }
            lru_.splice(lru_.end(), node);
            bytes_ += charge;
            return true;
        }

    private:
        // Nonzero generation separates terminal products from continuations.
        // Hashes only narrow the candidates. find_leaf checks the full key.
        static PrefixKey leaf_index(const session::PromptLeafKey& k) {
            const std::hash<std::string> hash;
            return {k.generation, hash(k.scope), hash(k.template_id) ^ hash(k.producer) ^ k.route};
        }
        struct Entry {
            std::uint64_t id, charge;
            std::unique_ptr<const CohortPrefixImage> image;
            std::shared_ptr<const session::PromptLeaf> leaf;
        };

        std::uint64_t budget_, bytes_ = 0U;
        PrefixDirectory index_{attn::kv_grouped_rows::prefix_page_rows, attn::kv_grouped_rows::prefix_page_rows};
        std::list<Entry> lru_;
        std::unordered_map<std::uint64_t, std::list<Entry>::iterator> entries_;
    };

    // One paged entry at exactly key.size() rows; probe = key plus any one token (the directory leaves the caller a
    // suffix token), so an equal entry is found and not captured twice.
    void capture_paged(std::uint32_t lane, std::span<const std::uint32_t> key, std::span<const std::uint32_t> probe) {
        if (paged_->find(probe).tokens == key.size()) return;
        const auto bytes = backend_.lane_prefix_bytes(lane, key.size());
        if (bytes == 0U) return;
        const auto charge = PagedEntries::charge(bytes, key.size());
        if (!paged_->admits(charge)) return;
        // Capture first, evict after: a capture that returns nothing or throws leaves every warm entry in place.
        if (auto image = backend_.capture_lane_prefix(lane, key.size())) {
            if (paged_->insert(key, charge, std::move(image))) ++stats_.captures;
        } else {
            ++stats_.capture_failed;
        }
    }

    [[nodiscard]] std::uint64_t restore_alignment() const {
        return std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
    }

    // The lane holds exactly `committed` rows (a step boundary, before release). Capture them when they extend past
    // the prompt checkpoints and a follow-up may restore there bit-exactly.
    void publish_decode_end(std::uint32_t lane, const CohortRequest& request,
                            std::span<const std::uint32_t> committed) noexcept {
        try {
            const auto rows = committed.size();
            if (!request.retain || !request.retain_resident_reply || !eligible(request) || rows <= checkpoint(request) ||
                rows % attn::kv_grouped_rows::prefix_page_rows != 0U || !backend_.decode_rows_reusable() ||
                rows % restore_alignment() != 0U)
                return;
            std::vector<std::uint32_t> probe(committed.begin(), committed.end());
            probe.push_back(0U);
            capture_paged(lane, committed, probe);
        } catch (const std::exception&) {
            // Retention is optional; the reply is already delivered.
            ++stats_.capture_failed;
        }
    }

    // Longest restorable paged entry. Prompt checkpoints end on a complete nonterminal slice, so a restore there tiles
    // like the cold prefill. With certified decode rows, an entry past the checkpoint (a kept decode end) is a restore
    // point only on the backend's restore alignment.
    [[nodiscard]] PrefixMatch paged_match(const CohortRequest& request) const {
        const auto ordinary = paged_->find(lookup_key(request));
        const auto prompt = std::span<const std::uint32_t>(request.prompt);
        const auto rows = prompt.size() - std::min(prompt.size(), static_cast<std::size_t>(held_back_));
        if (rows <= checkpoint(request) + 1U || !backend_.decode_rows_reusable()) return ordinary;
        const auto extended = paged_->find(prompt.first(rows));
        return extended.tokens > ordinary.tokens && extended.tokens % restore_alignment() == 0U ? extended : ordinary;
    }

    [[nodiscard]] bool eligible(const CohortRequest& request) const noexcept {
        return slice_ != 0U && slice_ % attn::kv_grouped_rows::prefix_page_rows == 0U &&
               !request.turn && !request.embeds && !request.prompt_scores && request.traits.empty();
    }

    static constexpr std::uint64_t id(std::uint32_t lane) { return std::uint64_t{lane} + 1U; }
    static constexpr KeepIdentity identity(std::uint32_t lane) { return {0U, id(lane)}; }
    static constexpr KeepIdentity leaf_identity(std::uint32_t lane) { return {1U, id(lane)}; }

    [[nodiscard]] std::size_t checkpoint(const CohortRequest& request) const noexcept {
        // Complete nonterminal slices only. Leave more than the largest
        // absorbable tail so a different suffix cannot change the saved pass.
        if (request.prompt.size() <= static_cast<std::size_t>(held_back_)) return 0U;
        const auto rows = request.prompt.size() - static_cast<std::size_t>(held_back_);
        return slice_ != 0U && rows > tail_ ? (rows - tail_ - 1U) / slice_ * slice_ : 0U;
    }
    [[nodiscard]] std::span<const std::uint32_t> lookup_key(const CohortRequest& request) const noexcept {
        const auto prompt = std::span<const std::uint32_t>(request.prompt);
        return prompt.first(std::min(prompt.size(), checkpoint(request) + 1U));
    }

    CohortBackend& backend_;
    ConversationSnapshotCache cache_;
    std::optional<PagedEntries> paged_;
    std::vector<std::shared_ptr<const session::PromptLeaf>> leaves_;
    std::size_t slice_, tail_;
    bool held_back_;
    Stats stats_{};
};

} // namespace strix::serve
