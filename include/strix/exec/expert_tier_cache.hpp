#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::exec {

// Single scheduler owner. Dispatch worker completions back to that owner.
// Use one instance per backing pool. Hold the RAM lease through device copy.
// Keys identify complete experts within the lifetime of the pool.
class ExpertTierCache {
public:
    using Key = std::uint64_t;
    enum class Tier { ram, device };
    enum class State { free, reading, h2d, ready, leased, evictable };
    enum class Result { miss, pending, hit, busy, draining };
    struct Ticket {
        const ExpertTierCache* pool{};
        std::size_t slot{};
        std::uint64_t generation{};
        bool operator==(const Ticket&) const = default;
    };
    struct Request {
        Result result;
        Ticket ticket{};
    };

    ExpertTierCache(Tier tier, std::size_t capacity) : tier_(tier), slots_(capacity) {
        free_.reserve(capacity);
        while (capacity) free_.push_back(--capacity);
    }
    ExpertTierCache(const ExpertTierCache&) = delete;
    ExpertTierCache& operator=(const ExpertTierCache&) = delete;

    // Only the miss owner submits work. Pending callers retry lease on publication
    // or re-request after invalidation. A hit also requires an explicit lease.
    Request request(Key key) {
        if (draining_) return {Result::draining};
        if (auto it = index_.find(key); it != index_.end()) {
            const auto i = it->second;
            const auto& s = slots_[i];
            if (s.cancelled) return {Result::busy};
            return {inflight(s) ? Result::pending : Result::hit, ticket(i)};
        }
        if (free_.empty() && victims_.empty()) return {Result::busy};
        const auto i = free_.empty() ? victims_.begin()->second : free_.back();
        index_.emplace(key, i);
        auto& s = slots_[i];
        if (s.state == State::free) {
            free_.pop_back();
        } else {
            victims_.erase(victims_.begin());
            index_.erase(s.key);
        }
        s = Slot{key, s.generation + 1, State::reading};
        return {Result::miss, ticket(i)};
    }

    State state(Ticket t) const {
        return valid(t) ? slots_[t.slot].state : State::free;
    }

    // Report failure only after all writers for this stage have stopped.
    // True means the completion was consumed, including cancellation.
    bool complete(Ticket t, State stage, bool success) {
        if (state(t) != stage || (stage != State::reading && stage != State::h2d))
            return false;
        auto& s = slots_[t.slot];
        if (s.cancelled || !success) {
            retire(t.slot);
        } else {
            s.state = stage == State::reading && tier_ == Tier::device
                ? State::h2d : State::ready;
        }
        return true;
    }

    // Ready is reserved until first use or explicit cancellation.
    bool lease(Ticket t) {
        if (!valid(t)) return false;
        auto& s = slots_[t.slot];
        if (s.cancelled || inflight(s)) return false;
        if (s.state == State::evictable) victims_.erase({s.score, t.slot});
        ++s.users;
        s.state = State::leased;
        // A repeat use buys one extra access of protection, capped so old
        // hot experts eventually age out. Equal scores prefer the older use.
        s.bonus = (std::min)(s.bonus + 1, slots_.size());
        ++clock_;
        s.score = {clock_ + s.bonus, clock_};
        return true;
    }

    // Balance each successful lease exactly once.
    bool release(Ticket t) {
        if (state(t) != State::leased) return false;
        auto& s = slots_[t.slot];
        if (--s.users == 0) {
            if (s.cancelled) {
                retire(t.slot);
            } else {
                victims_.emplace(s.score, t.slot);
                s.state = State::evictable;
            }
        }
        return true;
    }

    // Cancellation applies to the whole fill. The owner must still report
    // completion (also for unsubmitted work) or release outstanding leases.
    bool cancel(Ticket t) {
        if (!valid(t)) return false;
        auto& s = slots_[t.slot];
        s.cancelled = true;
        if (!inflight(s) && !s.users) retire(t.slot);
        return true;
    }

    void begin_drain() {
        draining_ = true;
        for (std::size_t i = 0; i < slots_.size(); ++i) cancel(ticket(i));
    }
    bool drained() const { return draining_ && index_.empty(); }

private:
    using Score = std::pair<std::uint64_t, std::uint64_t>;
    struct Slot {
        Key key{};
        std::uint64_t generation{};
        State state{};
        bool cancelled{};
        std::size_t users{}, bonus{};
        Score score{};
    };
    static bool inflight(const Slot& s) {
        return s.state == State::reading || s.state == State::h2d;
    }
    Ticket ticket(std::size_t i) const { return {this, i, slots_[i].generation}; }
    bool valid(Ticket t) const {
        return t.pool == this && t.slot < slots_.size() && ticket(t.slot) == t
            && slots_[t.slot].state != State::free;
    }
    void retire(std::size_t i) {
        auto& s = slots_[i];
        if (s.state == State::evictable) victims_.erase({s.score, i});
        index_.erase(s.key);
        s.state = State::free;
        free_.push_back(i);
    }

    Tier tier_;
    std::vector<Slot> slots_;
    std::vector<std::size_t> free_;
    std::unordered_map<Key, std::size_t> index_;
    std::set<std::pair<Score, std::size_t>> victims_;
    std::uint64_t clock_{};
    bool draining_{};
};
} // namespace strix::exec
