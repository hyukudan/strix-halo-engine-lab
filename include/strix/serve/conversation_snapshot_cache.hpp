#pragma once

#include "strix/serve/conversation_keep.hpp"
#include "strix/session/prefix_cache.hpp"

#include <utility>

namespace strix::serve {

// Couples serialized lane snapshots to the conversation ledger. The caller owns
// the snapshot format and coordinates the vote before exposing a staged entry.
class ConversationSnapshotCache {
public:
    explicit ConversationSnapshotCache(std::uint64_t budget = 0, PrefixBlockHash hash = nullptr)
        : keep_(budget, hash) {}

    const KeepEntry* find(const KeepIdentity& identity, std::span<const std::uint32_t> prompt) const {
        return keep_.find(identity, prompt);
    }
    const KeepEntry* lookup(const KeepIdentity& identity, std::span<const std::uint32_t> prompt) {
        return keep_.lookup(identity, prompt);
    }
    const KeepEntry* get(std::uint64_t id) const { return keep_.get(id); }
    const std::vector<std::uint8_t>* state(std::uint64_t id) const {
        return keep_.get(id) ? payload_->find(std::to_string(id)) : nullptr;
    }
    std::uint64_t replacement_id() const { return keep_.replacement_id(); }
    std::uint64_t oldest() const { return keep_.oldest(); }
    bool erase(std::uint64_t id, KeepEvict reason = KeepEvict::lru) {
        const auto key = std::to_string(id);
        if (!keep_.erase(id, reason)) return false;
        payload_->erase(key);
        return true;
    }
    void touch(std::uint64_t id) { keep_.touch(id); }
    bool acquire(std::uint64_t id) { return keep_.acquire(id); }
    void release(std::uint64_t id) { keep_.release(id); }
    bool prepare(KeepCandidate c, std::vector<std::uint8_t> state, std::uint64_t extra = 0U) {
        commit(false);
        if (extra > UINT64_MAX - state.size()) { note_refused(); return false; }
        c.payload_bytes = state.size() + extra;
        if (!keep_.can_stage(c.payload_bytes, c.ids.size())) { note_refused(); return false; }
        try {
            const auto charge = ConversationKeep::charged_bytes(c.payload_bytes, c.ids.size());
            auto key = std::to_string(c.id);
            if (!keep_.prepare(std::move(c))) return false;
            if (!payload_) payload_.emplace(UINT64_MAX, UINT64_MAX);
            pending_ = std::move(key);
            if (!payload_->put_charged_encoded(pending_, std::move(state), charge)) {
                commit(false);
                note_refused();
                return false;
            }
        } catch (...) { commit(false); note_refused(); return false; }
        return true;
    }
    // Ordered eviction list that makes room for the prepared entry (lead only; the follower replays the erasures).
    bool victims(std::vector<std::uint64_t>& out) const { return keep_.victims(out); }
    bool pending_fits() const { return keep_.pending_fits(); }
    void commit(bool accept) noexcept {
        // Staging has already attached the encoded owner. A successful vote
        // changes its visibility in the index without allocating.
        if (!keep_.commit(accept) && !pending_.empty()) payload_->erase(pending_);
        pending_.clear();
    }
    bool can_stage(std::uint64_t bytes, std::size_t tokens) const { return keep_.can_stage(bytes, tokens); }
    std::vector<std::uint64_t> reclaim_plan(std::uint64_t target) const { return keep_.reclaim_plan(target); }
    std::vector<std::uint64_t> shrink_plan() const { return keep_.shrink_plan(); }
    std::vector<std::uint64_t> room_plan(std::uint64_t bound, const KeepIdentity& identity,
                                         std::span<const std::uint32_t> ids) const {
        return keep_.room_plan(bound, identity, ids);
    }
    // A single-process owner can release its payloads immediately. Paired owners replay the plan on each rank.
    bool make_room(std::uint64_t bound, const KeepIdentity& identity, std::span<const std::uint32_t> ids) {
        if (can_stage(bound, ids.size())) return true;
        const auto plan = room_plan(bound, identity, ids);
        if (plan.empty()) return false;
        for (const auto id : plan) erase(id);
        return true;
    }
    void set_budget(std::uint64_t b) { keep_.set_budget(b); }
    void clear() { commit(false); keep_.clear(); payload_.reset(); }
    std::uint64_t bytes() const { return payload_ ? payload_->bytes() - keep_.pending_bytes() : 0; }
    std::uint64_t pending_bytes() const { return keep_.pending_bytes(); }
    std::uint64_t budget() const { return keep_.budget(); }
    std::size_t size() const { return keep_.size(); }
    // Refusals detected by the caller before staging are included in the ledger receipt.
    void note_refused() { ++refused_; }
    KeepStats stats() const {
        auto k = keep_.stats();
        k.bytes = bytes();
        k.refused += refused_;
        return k;
    }
    ConversationKeep& keep() { return keep_; }
    const ConversationKeep& keep() const { return keep_; }

private:
    ConversationKeep keep_;
    std::uint64_t refused_ = 0;
    // The keep policy governs budget and victim order, including staged
    // charge and paired replay. This scope owns the bytes and physical receipts.
    std::optional<session::NamedStateCache> payload_;
    std::string pending_;
};


}  // namespace strix::serve
