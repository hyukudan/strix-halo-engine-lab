#pragma once

// Placement policy for independent replicas, a detachable pair or a sharded service leader.
// No sockets or engine types. A front end fills ReplicaState from each replica's status route and calls
// place() / first_token() / finished() around every forwarded request.

#include "strix/serve/deployment.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace strix::serve {

struct ReplicaState {
    ServeCapacity capacity;
    bool healthy = false;
    double ewma_ms_per_token = 0; // 0 = unknown
    std::string worker_instance_id{}; // empty for a legacy status response
    std::string model_id{};           // published "model" in status; empty if not published
    // Pack, tier, numerical and lever identity of the worker's execution; empty for a worker that does not publish it.
    // Two replicas with different values can return different tokens for the same request.
    std::string execution_identity{};
    // The router's own in-flight count to this replica when the status above was probed (the larger of the counts
    // before and after the probe), set by a front end that probes through the router. Then the reported load counts
    // only work the router did not place (reported minus this, at least 0) and the router's own requests are counted
    // live, so a request that finished after the probe no longer weighs on the replica until the next sweep.
    // Unset: the reported load and the router's count are combined by their maximum (the previous rule).
    std::optional<std::uint64_t> routed_at_probe{};
    // Router KV bytes reserved before and still live after the probe above (lower bound already accounted for when
    // slots_busy >= routed_at_probe). Unset preserves the incumbent subtraction of all router KV reservations.
    std::optional<std::uint64_t> reserved_kv_at_probe{};
    double ewma_prefill_ms_per_ktok = 0; // time to first token per 1000 prompt tokens; 0 = unknown
    // Published by the worker in its status capacity (`kv_bytes_per_token`, `kv_bytes_total`); 0 = not published.
    std::uint64_t kv_bytes_per_token = 0;
    std::uint64_t kv_bytes_total = 0;
    std::uint64_t context_tokens = 0; // published context limit; 0 = unknown
    ClusterWorker cluster{};          // empty group = independent endpoint
    std::optional<std::uint64_t> ownership_epoch{};
    bool joint = false;
    Json cluster_status{};            // whitelisted physical counters from the last probe
    std::uint64_t phase_prompt_rows = 0; // zero or absent = no effective phase-program bound
    // Additive prefix-cache eviction telemetry from /api/status (`prefix_cache`).
    // Monotonic per worker incarnation; 0 when unpublished or no eviction has occurred.
    std::uint64_t prefix_eviction_epoch = 0;
    std::vector<std::uint64_t> evicted_prefix_chains{};
    std::vector<std::string> evicted_prefix_prompts{};
    bool prefix_full_invalidation = false;
};

// A pair binding is all-or-nothing. Plain replicas have no group, and a
// capacity-sharded endpoint cannot advertise the detachable pair contract.
[[nodiscard]] bool cluster_members_compatible(const ClusterPolicy& policy, std::span<const ReplicaState> states);

struct RouteRequest {
    std::string_view session_key;   // named session / conversation id; empty = none
    std::string_view prompt_bytes;  // rendered messages, for prefix affinity
    std::uint64_t estimated_tokens = 0;  // prompt plus requested output
    // Explicit landing credit. Zero preserves ordinary independent routing.
    std::uint64_t kv_bytes_required = 0;
    // The prompt part of estimated_tokens (the prefill phase). Zero: the whole estimate is priced as prefill.
    std::uint64_t prompt_tokens = 0;
    // The request occupies one generation slot of the worker from placement to completion. false: a control
    // request (model list, capabilities, a session command): it is placed by the same affinity and load rules, but
    // it neither counts toward nor waits on the slot cap, reserves no KV and enters no ledger.
    bool holds_slot = true;
    // Media parts of the request (inline payloads and remote image parts), each priced at kRouteMediaTokenEstimate.
    std::uint64_t media_parts = 0;
    // Estimated credit: clamp to the selected worker's context or pool before reserving. The front end records
    // the selected byte count in kv_bytes_required for finished(), so a later status refresh cannot change it.
    std::uint64_t kv_bytes_per_token = 0;
    bool co_forward_eligible = false; // exact prompt rows, greedy whole prompt, no selection policy
    bool local_only = false;  // a coordinated worker explicitly declined joint admission before work
    // True when the request carries its full prompt rather than a delta against worker-only session state.
    bool full_prompt = false;
};

[[nodiscard]] std::uint64_t estimated_kv_bytes(const RouteRequest& request, const ReplicaState& worker) noexcept;

inline constexpr std::size_t kNoReplica = static_cast<std::size_t>(-1);

// One admission turn. A long prompt may need an idle device even when
// slots are free. Only later waiters in priority order yield that device.
struct AdmissionDrain {
    std::uint64_t reserved = 0;  // worker mask held by earlier waiters
    std::uint64_t requested = 0; // mask to hold while this request waits
    std::uint64_t batch_size = 1; // equal-shaped waiters, no capacity granted in advance
};

struct AdmissionBatch {
    std::uint64_t estimated_tokens = 0; // zero excludes this waiter from burst pricing
    std::chrono::milliseconds gather{};
};

// Why place() chose a replica; reported by front ends, not used by the policy. `saturated` accompanies kNoReplica:
// a healthy replica exists but every one is at its slot cap (or its KV is held by requests this router placed), so
// the request may wait for a completion instead of being refused.
enum class RouteReason : std::uint8_t { none, session, prefix, load, saturated };
[[nodiscard]] std::string_view route_reason_name(RouteReason reason) noexcept;

// How a replica's outstanding work is weighed.
//   count   requests in flight (the incumbent default);
//   tokens  the sum of the outstanding token estimates (the incumbent opt-in);
//   priced  expected milliseconds from two ledgers per replica (prompt tokens still in prefill, requests holding a
//           decode slot) and the two speed estimators fed by first_token() / finished().
enum class WorkPolicy : std::uint8_t { count, tokens, priced };
[[nodiscard]] std::string_view work_policy_name(WorkPolicy policy) noexcept;

// The defaults are the incumbent policy: counting, no guard, no slot cap. The priced policy, the idle-peer guard and
// the slot cap are opt-in until a device run qualifies them. No value here is a device measurement: the speeds the
// priced policy uses come from its estimators, and the one device property it can use (cohort_dilation) is 0 unless
// the deployment states it.
struct ReplicaRouterOptions {
    std::size_t affinity_entries = 4096;
    std::size_t block_bytes = 1024;
    WorkPolicy work = WorkPolicy::count;
    bool prefer_capacity = false;
    // A replica with nothing in flight takes a request from a busy replica that holds its prefix, unless the busy
    // replica is still clearly cheaper. Priced policy: the costs that differ between the two (the prefill still
    // ahead of the request plus its own unmatched prompt, the cohort term, a slower decode) are compared, holder
    // below guard_cost_ratio times the idle peer; the decode both would pay alike is left out, so a large output
    // limit does not hide a cached prompt. The other policies see no phase, so they keep a busy holder only for a
    // matched prefix of at least guard_min_prefix_tokens.
    bool idle_peer_guard = false;
    // Never place more slot-holding requests on a replica than its slots_total.
    bool slot_cap = false;
    // When a pinned session's holder is at slot capacity and another usable replica is idle, escape and re-bind
    // ONLY for requests carrying their full prompt (not worker-only session state).
    bool session_escape_when_full = false;
    // Shortest matched prefix (estimated tokens, bytes / 4) a busy holder keeps. kGuardPrefixAuto scales with the
    // block size: one block for the priced policy (the shortest prefix the router recognises; its cost comparison
    // decides), kGuardCountingBlocks blocks for the counting and token-sum policies.
    static constexpr std::uint64_t kGuardPrefixAuto = 0;
    static constexpr std::uint64_t kGuardCountingBlocks = 16;
    std::uint64_t guard_min_prefix_tokens = kGuardPrefixAuto;
    double guard_cost_ratio = 0.85;
    // Marginal decode slowdown per request already in the replica's cohort: a property of one engine on one device,
    // so it is supplied by the deployment. 0 = neutral (decode is priced without a cohort term; equal costs then go
    // to the replica with fewer requests in flight).
    double cohort_dilation = 0.0;
    double ewma_alpha = 0.15;
    double speed_tie = 0.03;          // estimators within this fraction of the fastest count as equal
    std::uint64_t default_generation_tokens = 256;  // output estimate of a request that names no limit
    // Samples of each estimator discarded after construction and after forget() (a restart, a health transition):
    // the first request after a load pays one-time costs and is not a speed.
    std::uint32_t estimator_warmup_samples = 1;
    // An estimate ages while its replica is passed over: after this many placements on other replicas, made while
    // the replica had nothing in flight, it is priced as the fastest replica again (so it receives a request) and
    // the sample of that request replaces it. In between the estimate moves linearly, and a new sample weighs
    // against the old estimate by the same fraction. 0 = an estimate never ages.
    std::uint32_t estimator_stale_placements = 32;
    bool allow_heterogeneous = false;
    std::optional<ClusterPolicy> cluster{};
};

// Policy order:
//  1. a named session goes to the replica that holds it (while that replica is healthy). Only a request that holds
//     a slot (a generation) binds or moves a session; a control request follows the binding and never writes one;
//  2. the replica recorded for the deepest block of the prompt's hash chain, unless its load exceeds the least
//     loaded healthy replica by more than one request (and, with the idle-peer guard, unless another replica is
//     idle). The hash of a block covers every block before it, so one recorded block proves the whole prefix up to
//     it: blocks whose table slot was taken by another prompt in between do not end the match;
//  3. least load. Counting policy: then more reported KV and slots when prefer_capacity is enabled, then lower
//     ewma_ms_per_token, then lower index. Priced policy: lowest expected milliseconds
//       J(r) = (prefill_inflight[r] + (1 - prefix_fraction[r]) * prompt) * prefill_ms_per_ktok[r] / 1000
//            + (1 + cohort_dilation * decode_slots[r]) * output * ms_per_token[r]
//     then fewer requests in flight, then (prefer_capacity) the higher 5 % bucket of free KV and more slots, then a
//     round-robin cursor.
// Load = max(slots_busy + queue_depth as reported, requests this router placed there and has not finished): the
// second term covers placements made between two status reads.
// Unhealthy replicas are never chosen; with none healthy place() returns kNoReplica and records nothing.
// Thread-safe. Memory is fixed at construction: affinity_entries prefix slots in sets of kPrefixWays (a new block
// takes a free slot of its set, else replaces the set's least recently used one) and affinity_entries session slots in
// sets of kSessionWays (a new session takes a free slot of its set, else replaces the set's least recently used one),
// so colliding keys that share a set do not immediately evict each other.
class ReplicaRouter {
public:
    static constexpr std::size_t kMaxReplicas = 64;
    static constexpr std::size_t kSessionWays = 8;
    static constexpr std::size_t kPrefixWays = 4;
    // The counting policy: no guard, no slot cap; token sums when work_aware.
    explicit ReplicaRouter(std::size_t replicas, std::size_t affinity_entries = 4096, std::size_t block_bytes = 1024,
        bool work_aware = false, bool prefer_capacity = false);
    ReplicaRouter(std::size_t replicas, const ReplicaRouterOptions& options);

    // Returns the replica index, or kNoReplica. states.size() must equal replicas().
    std::size_t place(const RouteRequest& request, std::span<const ReplicaState> states);
    // As place(), never choosing a replica whose bit is set in `excluded` (a replica that just refused a connection).
    std::size_t place(const RouteRequest& request, std::span<const ReplicaState> states, std::uint64_t excluded,
                      AdmissionDrain* drain = nullptr);

    // The placed request produced its first output token: its prompt leaves the prefill ledger and (ttft_ms > 0) the
    // replica's prefill estimator takes the sample. At most once per placement; a request that holds no slot is
    // ignored here and in finished().
    void first_token(std::size_t replica, const RouteRequest& request, double ttft_ms = 0) noexcept;
    struct Completion {
        bool first_token_seen = false;  // first_token() was called for this placement
        double decode_ms = 0;           // first output to last output
        std::uint64_t tokens = 0;       // outputs counted in that span; fewer than two give no sample
    };
    void finished(std::size_t replica, const RouteRequest& request) noexcept;
    void finished(std::size_t replica, const RouteRequest& request, const Completion& completion) noexcept;

    // A verified response from this pair incarnation. Late responses from
    // earlier epochs cannot reverse a confirmed split or restart its dwell.
    void confirm_ownership(std::size_t leader, bool joint, std::uint64_t epoch) noexcept;

    // A replica restarted or went away: drop the sessions, prefix chains and speed estimates recorded for it.
    void forget(std::size_t replica) noexcept;
    // A replica evicted a cached prefix: drop its affinity for one block hash or for every block of `prompt_bytes`.
    void forget_prefix(std::uint64_t prefix_hash, std::size_t replica) noexcept;
    void forget_prefix(std::string_view prompt_bytes, std::size_t replica) noexcept;
    // Drop all cached prefix affinity for `replica` while preserving active sessions and speed estimators.
    void forget_all_prefixes(std::size_t replica) noexcept;
    // Chain hash of the deepest full block of `prompt_bytes`, or 0 when shorter than block_bytes (for forget_prefix).
    [[nodiscard]] std::uint64_t prefix_hash(std::string_view prompt_bytes) const noexcept;
    // All full-block chain hashes of `prompt_bytes` in block order (matching `forget_prefix`).
    [[nodiscard]] std::vector<std::uint64_t> prefix_chain_hashes(std::string_view prompt_bytes) const;

    // The session is known to live on `replica` (a session command it answered with success): later requests of
    // the session return there. For front ends; place() binds the session of every generation itself.
    void bind_session(std::string_view session_key, std::size_t replica) noexcept;
    // The session was deleted: its next request is placed like a new one.
    void release_session(std::string_view session_key) noexcept;
    // The replica bound to the session, or kNoReplica.
    [[nodiscard]] std::size_t session_replica(std::string_view session_key) const noexcept;

    [[nodiscard]] std::size_t replicas() const noexcept { return inflight_.size(); }
    // Requests placed and not finished (each holds one decode slot from placement to completion).
    [[nodiscard]] std::uint64_t inflight(std::size_t replica) const noexcept;
    [[nodiscard]] std::uint64_t reserved_kv(std::size_t replica) const noexcept;
    [[nodiscard]] std::uint64_t decode_slots_inflight(std::size_t replica) const noexcept { return inflight(replica); }
    // Prompt tokens placed whose first output has not arrived (priced policy; the token sum of the tokens policy).
    [[nodiscard]] std::uint64_t prefill_tokens_inflight(std::size_t replica) const noexcept;
    [[nodiscard]] double ewma_ms_per_token(std::size_t replica) const noexcept;
    [[nodiscard]] double ewma_prefill_ms_per_ktok(std::size_t replica) const noexcept;
    [[nodiscard]] RouteReason last_reason() const noexcept;
    [[nodiscard]] ClusterCounters cluster_counters() const;
    // Number of leading full prompt blocks proven for `replica`: the depth of the deepest block recorded for it
    // (test and status aid).
    [[nodiscard]] std::size_t matching_blocks(std::string_view prompt_bytes, std::size_t replica) const noexcept;

private:
    struct Session { std::uint64_t key = 0; std::uint32_t replica_plus_one = 0, used = 0; };
    struct Chain { std::uint64_t key = 0; std::uint64_t mask = 0; std::uint64_t used = 0; };
    template<class F> void for_each_block(std::string_view prompt, F&& visit) const;
    // Caller holds mutex_. The set of a session key; its slot in that set (or nullptr); bind: its slot, a free one
    // or the least recently used of the set.
    [[nodiscard]] static std::uint64_t session_hash(std::string_view session_key) noexcept;
    [[nodiscard]] std::size_t session_set(std::uint64_t key) const noexcept;
    [[nodiscard]] const Session* find_session(std::uint64_t key) const noexcept;
    void bind_session_slot(std::uint64_t key, std::size_t replica) noexcept;
    // Caller holds mutex_. 4-way set-associative LRU table for prefix chains.
    [[nodiscard]] std::size_t chain_set(std::uint64_t key) const noexcept;
    [[nodiscard]] const Chain* find_chain(std::uint64_t key) const noexcept;
    void record_chain(std::uint64_t key, std::size_t replica) noexcept;
    void clear_chain(std::uint64_t key, std::size_t replica) noexcept;
    // One speed estimate of one replica: its value, the samples offered since the last reset and the placements
    // that passed the replica over since its last accepted sample.
    struct Estimate { double value = 0.0; std::uint32_t offered = 0, passed_over = 0; };
    void sample(Estimate& estimate, double value) const noexcept;
    // Weight of an estimate against the fastest known one: 1 fresh, 0 after estimator_stale_placements.
    [[nodiscard]] double confidence(const Estimate& estimate) const noexcept;

    mutable std::mutex mutex_;
    ReplicaRouterOptions options_;
    bool priced_ = false;   // millisecond objective; false keeps the counting policy bit for bit
    std::vector<std::uint64_t> inflight_;
    std::vector<std::uint64_t> inflight_tokens_;  // allocated only for work-aware placement
    std::vector<std::uint64_t> reserved_kv_bytes_;
    std::vector<Estimate> ewma_decode_, ewma_prefill_;
    std::vector<Session> sessions_;
    std::vector<Chain> chains_;
    std::size_t session_ways_ = 1;
    std::uint32_t session_clock_ = 0;   // advances on every session use; compared by distance, so it may wrap
    std::size_t prefix_ways_ = 1;
    std::uint64_t chain_clock_ = 0;     // advances on every prefix block write; compared by distance, so it may wrap
    std::size_t cursor_ = 0;
    RouteReason last_reason_ = RouteReason::none;
    ClusterCounters cluster_;
    struct GroupOwnership {
        std::optional<std::uint64_t> confirmed_epoch{};
        bool joint = false;
        std::chrono::steady_clock::time_point split_at{};
    };
    void observe_ownership(std::size_t leader, bool joint, std::uint64_t epoch) noexcept;
    std::vector<GroupOwnership> group_ownership_;
    std::vector<std::size_t> member_leader_;
};

// Bounded wait for a slot. A request that place() answered `saturated` parks its thread here; a completion calls
// wake() and the waiters try again in order: fewest prompt tokens first, where every waited millisecond counts as
// `aging_tokens_per_ms` fewer tokens. The head start of a short prompt is bounded by half the waiter's timeout
// (key = min(tokens, aging x timeout / 2) + arrival x aging): whatever its length, a waiter is overtaken only by
// requests that arrive during the first half of its timeout, so a long prompt is not starved by a stream of short
// ones (aging 0 is plain shortest-first, with no bound). A waiter whose try fails passes its turn for that wake, so
// one request bound to a full replica does not hold the others back. A request that joins while others wait takes
// its turn in the same order: within one wake no waiter tries before a waiter that is ahead of it and has not tried.
//
// Order across a capacity change. A turn belongs to the wake it was granted in. The caller changes capacity and
// calls wake() under one lock L, and attempt(turn) takes capacity under the same L only while current(turn) holds;
// otherwise it returns Try::stale and the waiter goes back into the order of the new wake. A slot that frees while
// a later waiter is in the middle of its try is therefore offered to the first waiter in order, not to that one;
// and with every request sent through wait() while queued() is not zero, an arrival never takes a freed slot
// ahead of the queue. (An attempt that takes no argument has no such lock and keeps the plain per-wake order.)
class AdmissionQueue {
public:
    static constexpr std::chrono::milliseconds kCancelPoll{50};
    enum class Try : std::uint8_t { placed, saturated, unplaceable, stale };
    enum class Result : std::uint8_t { admitted, full, timeout, cancelled, unplaceable };

    explicit AdmissionQueue(double aging_tokens_per_ms = 8.0)
        : aging_(aging_tokens_per_ms >= 0.0 ? aging_tokens_per_ms : 0.0) {}

    // Ordering key, also usable with a simulated monotonic clock.
    [[nodiscard]] double priority(std::uint64_t prompt_tokens, double arrival_ms,
                                  std::chrono::milliseconds timeout) const noexcept {
        const double tokens = static_cast<double>(prompt_tokens);
        const double head_start = aging_ > 0.0 ? std::min(tokens,
            aging_ * static_cast<double>(std::max<std::chrono::milliseconds::rep>(timeout.count(), 0)) / 2.0) : tokens;
        return head_start + arrival_ms * aging_;
    }

    // Blocks until attempt() returns placed (admitted) or unplaceable, `timeout` passes, cancelled() turns true
    // (polled every `poll`) or `max_queued` requests are already waiting (full, attempt never called).
    // attempt(turn, drain) may reserve a device until the next wake. Also
    // accepts attempt(turn) and attempt() for callers without idle constraints.
    template<class Attempt, class Cancelled>
    Result wait(std::uint64_t prompt_tokens, std::size_t max_queued, std::chrono::milliseconds timeout,
        Attempt&& attempt, Cancelled&& cancelled, std::chrono::milliseconds poll = kCancelPoll,
        AdmissionBatch batch = {}) {
        const auto start = std::chrono::steady_clock::now();
        std::unique_lock lock(mutex_);
        if (waiters_.size() >= max_queued) return Result::full;
        // aging 0: plain shortest-first, in which nothing bounds the head start (a stated choice, not a default).
        const double arrival_ms = std::chrono::duration<double, std::milli>(start - origin_).count();
        Waiter self{priority(prompt_tokens, arrival_ms, timeout), ++sequence_, 0U, 0U, prompt_tokens, batch.estimated_tokens};
        // A single, non-extending window. A heterogeneous arrival ends the
        // gather early and the normal age order applies to all waiters.
        if (waiters_.empty()) {
            gather_until_ = start + std::min(timeout / 2, batch.gather);
        } else if (start < gather_until_ && !self.matches(*waiters_.front())) {
            gather_until_ = start;
            cv_.notify_all();
        }
        waiters_.push_back(&self);
        // Every exit, an exception of attempt() or cancelled() included, removes the waiter before its frame dies.
        struct Leave {
            AdmissionQueue& queue;
            Waiter& waiter;
            std::unique_lock<std::mutex>& held;
            bool attempting = false;
            ~Leave() {
                if (!held.owns_lock()) held.lock();
                if (attempting) queue.attempting_ = false;
                std::erase(queue.waiters_, &waiter);
                if (waiter.drain) ++queue.epoch_; // reconsider holds on cancellation or timeout
                queue.cv_.notify_all();
            }
        } leave{*this, self, lock};
        if (start < gather_until_) {
            const auto deadline = gather_until_;
            cv_.wait_until(lock, deadline, [&] { return gather_until_ < deadline; });
            lock.unlock();
            const bool gone = cancelled();
            lock.lock();
            if (gone) return Result::cancelled;
        }
        for (;;) {
            if (next() == &self) {
                // One attempt at a time: while the first waiter in order tries, no later one may take its slot.
                const std::uint64_t turn = epoch_, tried_before = self.tried;
                self.tried = turn;
                AdmissionDrain drain;
                if constexpr (std::is_invocable_v<Attempt&, std::uint64_t, AdmissionDrain&>) {
                    bool compatible = true;
                    for (const auto* other : waiters_) {
                        if (before(*other, self)) drain.reserved |= other->drain;
                        compatible &= self.matches(*other);
                    }
                    if (compatible) drain.batch_size = waiters_.size();
                }
                attempting_ = leave.attempting = true;
                lock.unlock();
                Try outcome;
                if constexpr (std::is_invocable_v<Attempt&, std::uint64_t, AdmissionDrain&>) outcome = attempt(turn, drain);
                else if constexpr (std::is_invocable_v<Attempt&, std::uint64_t>) outcome = attempt(turn);
                else outcome = attempt();
                lock.lock();
                attempting_ = leave.attempting = false;
                if (outcome == Try::placed) return Result::admitted;
                if (outcome == Try::unplaceable) return Result::unplaceable;
                // stale: capacity changed while this waiter tried, so it did not use its turn; the order of the
                // new wake decides who tries first. saturated: the next waiter of this wake takes its turn.
                if (outcome == Try::stale) self.tried = tried_before;
                else self.drain = drain.requested;
                cv_.notify_all();
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - start >= timeout) return Result::timeout;
            lock.unlock();
            const bool gone = cancelled();
            lock.lock();
            if (gone) return Result::cancelled;
            if (next() == &self) continue;
            cv_.wait_for(lock, std::min<std::chrono::steady_clock::duration>(poll, timeout - (now - start)));
        }
    }

    // Capacity may have changed (a completion, a status sweep): every waiter may try once more.
    void wake() noexcept {
        { const std::lock_guard lock(mutex_); ++epoch_; }
        cv_.notify_all();
    }
    [[nodiscard]] std::size_t queued() const noexcept {
        const std::lock_guard lock(mutex_);
        return waiters_.size();
    }
    // The turn handed to attempt(turn) is still the current wake: no capacity change was announced since.
    [[nodiscard]] bool current(std::uint64_t turn) const noexcept {
        const std::lock_guard lock(mutex_);
        return turn == epoch_;
    }

private:
    struct Waiter {
        double key;
        std::uint64_t sequence, tried, drain, prompt, tokens;
        bool matches(const Waiter& other) const noexcept {
            return tokens && prompt == other.prompt && tokens == other.tokens;
        }
    };
    static bool before(const Waiter& a, const Waiter& b) noexcept {
        return a.key < b.key || (a.key == b.key && a.sequence < b.sequence);
    }
    // The first waiter in order that has not tried since the last wake; none while an attempt is running.
    [[nodiscard]] const Waiter* next() const noexcept {
        if (attempting_) return nullptr;
        const Waiter* best = nullptr;
        for (const auto* w : waiters_)
            if (w->tried < epoch_ && (!best || before(*w, *best)))
                best = w;
        return best;
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Waiter*> waiters_;
    std::chrono::steady_clock::time_point origin_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point gather_until_{};
    double aging_;
    std::uint64_t epoch_ = 1, sequence_ = 0;
    bool attempting_ = false;
};

// ReplicaState from the body of a replica's status route (`capacity` object of deployment_status, `state`).
// healthy = the body parses, carries a capacity with slots_total > 0 and the state is neither failed nor draining.
// nullopt when the body is not a JSON object.
[[nodiscard]] std::optional<ReplicaState> replica_state_from_status(std::string_view status_json, bool adaptive = false);

// Prompt rows one media part (an image) is priced at by route_request_from_http: the router does not decode the image,
// and a worker turns it into a few hundred to about a thousand embedding rows whatever its encoded byte size.
inline constexpr std::uint64_t kRouteMediaTokenEstimate = 768;

// The routing view of one API request. `storage` owns the bytes the returned views point into.
// Inline media (a base64 data URL, an Anthropic base64 source, or a long string of base64 characters only) enters
// `storage.prompt` as a digest of its bytes ("strix-media:<32 hex>:<byte count>"), not as its text: the key keeps the
// identity of the image, so equal leading images still share a prefix, and the token estimate counts
// kRouteMediaTokenEstimate per media part instead of a quarter of the encoded bytes. A request without media gets
// the bytes it always had. Calibrated routing counts completion token IDs
// directly. Keep the existing byte estimate for incumbent placement.
struct RouteKeyStorage { std::string session, prompt; };
[[nodiscard]] RouteRequest route_request_from_http(std::string_view path, std::string_view session_header,
    std::string_view body, RouteKeyStorage& storage, bool count_prompt_ids = false);

} // namespace strix::serve
