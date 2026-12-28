#pragma once

// Dynamic Coordinator PR-4a: shared-core prefill/decode disaggregation handoff between independent workers.
//
// Binds strix::pair::prefill_decode::{send, receive} (Order::layers, pre-prefill landing lease, cancellation,
// commit, and Request::id deduplication) between an independent prefill producer (worker P) and an independent
// decode consumer (worker D) — never using capture_lane as cross-node transport.
//
// Invariants:
//   1. Pre-prefill landing reservation: worker D's private landing slot is reserved via non-blocking try-reserve
//      BEFORE worker P runs layer 0 of prefill (via Request::lookahead_rows landing_vote).
//   2. Layer-by-layer streaming: defaults to Order::layers with layer-granular advance(frontier, end_layer) so
//      each layer's state crosses the link while later layers are still computing.
//   3. Mandatory deadlock rule: NEVER block on a remote landing slot while holding a local slot. Worker D's
//      reservation is strictly non-blocking (nullptr -> TransferResult::retry -> clean local prefill fallback),
//      and LocalSlotGuard + local_slots_held_on_thread() refuse remote handoff if the calling thread holds a
//      local slot.
//   4. Request::id deduplication: when the final ACK is lost after publication (ack_uncertain), worker D's
//      PrefillDecodeDedupLedger ensures retries with the same Request::id and ImportBinding never double-commit
//      (both via fast-path lookup and defense-in-depth wire-level idempotency), while binding conflicts fail closed.
//   5. Fail-closed wire compatibility: mismatched world, geometry, bytes, dtype, layout, or numeric_identity
//      (and missing explicit wire identity when required) fail closed before prefill or slot reservation.
//
// Pure shared-core host code: no model includes, no device types, no raw getenv, no spin-waits.

#include "strix/dist/transport.hpp"
#include "strix/pair/prefill_decode.hpp"
#include "strix/pair/state_commit.hpp"
#include "strix/pair/state_owners.hpp"
#include "strix/serve/json.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strix::serve {

// Wire contract advertised by an independent worker participating in P/D disaggregation.
struct PrefillDecodeContract {
    std::string worker_id;
    std::string execution_identity;
    pair::state::Family family{};
    // Indices into family.pieces that are append-only row pieces (streamed early on every window).
    std::vector<std::size_t> append_only{};
    // Continuation payload size (e.g. prompt logits / first-step decode input).
    std::size_t continuation_bytes = 0;
    std::size_t frame_bytes = pair::seam_piece_bytes;
    pair::prefill_decode::Order order = pair::prefill_decode::Order::layers;
    // When true, every piece must declare explicit dtype, layout, and nonzero numeric_identity.
    bool require_explicit_wire_identity = true;
};

// Fail-closed contract compatibility check between producer (worker P) and decoder (worker D).
// Rejects any mismatch in world, piece count, geometry, bytes, dtype, layout, numeric_identity,
// order, continuation_bytes, frame_bytes, append_only, or missing explicit wire identity.
[[nodiscard]] pair::prefill_decode::Compatibility check_handoff_compatibility(
    const PrefillDecodeContract& producer,
    const PrefillDecodeContract& decoder);

// Deterministic non-zero 32-byte ImportBinding covering the full contract metadata (including dtype,
// layout, numeric_identity, world, piece geometry, frame schedule), prompt tokens, and lookahead rows.
[[nodiscard]] pair::state::ImportBinding make_prefill_decode_binding(
    const PrefillDecodeContract& contract,
    std::span<const std::uint32_t> prompt_tokens,
    std::uint64_t lookahead_rows = 0);

// Thread-scoped tracker enforcing the mandatory deadlock rule: a thread holding a local decode/prefill
// slot must NEVER initiate a remote landing-slot reservation.
[[nodiscard]] std::uint32_t local_slots_held_on_thread() noexcept;

class LocalSlotGuard {
public:
    LocalSlotGuard() noexcept;
    ~LocalSlotGuard() noexcept;
    LocalSlotGuard(const LocalSlotGuard&) = delete;
    LocalSlotGuard& operator=(const LocalSlotGuard&) = delete;
    LocalSlotGuard(LocalSlotGuard&& other) noexcept;
    LocalSlotGuard& operator=(LocalSlotGuard&& other) noexcept;

private:
    bool active_ = false;
};

enum class DedupState : std::uint8_t {
    unknown,          // Request::id not currently tracked
    in_flight,        // Request::id is currently streaming into this decoder
    committed,        // Request::id already committed with matching ImportBinding
    binding_conflict  // Request::id seen with a DIFFERENT ImportBinding (fail closed)
};

struct CommittedRecord {
    std::uint64_t request_id = 0;
    pair::state::ImportBinding binding{};
    std::uint64_t committed_slot_id = 0;
    std::uint64_t commit_sequence = 0;
};

struct DedupLookup {
    DedupState state = DedupState::unknown;
    std::optional<CommittedRecord> record{};
};

// Bounded, thread-safe Request::id deduplication ledger owned by a decode worker (worker D).
class PrefillDecodeDedupLedger {
public:
    explicit PrefillDecodeDedupLedger(std::size_t max_committed = 4096);

    [[nodiscard]] DedupLookup lookup(std::uint64_t request_id,
                                     const pair::state::ImportBinding& binding) const;

    // Atomically claims request_id as in-flight if it is currently unknown.
    // Returns DedupState::unknown when the caller acquired in-flight ownership; otherwise returns
    // committed (+ existing record), in_flight, or binding_conflict without modifying state.
    [[nodiscard]] DedupLookup try_begin_inflight(std::uint64_t request_id,
                                                 const pair::state::ImportBinding& binding);

    struct CommitResult {
        bool freshly_committed = false;
        CommittedRecord record{};
    };

    // Atomically transitions an in-flight request_id to committed.
    // Idempotent for identical (request_id, binding): returns freshly_committed=false with the existing
    // record instead of double-committing. Throws std::runtime_error on binding conflict.
    CommitResult commit(std::uint64_t request_id,
                        const pair::state::ImportBinding& binding,
                        std::uint64_t committed_slot_id);

    void abort_inflight(std::uint64_t request_id) noexcept;

    [[nodiscard]] std::size_t committed_count() const noexcept;
    [[nodiscard]] std::size_t inflight_count() const noexcept;

private:
    std::size_t max_committed_;
    mutable std::mutex mutex_;
    std::uint64_t next_sequence_ = 0;
    std::unordered_map<std::uint64_t, pair::state::ImportBinding> in_flight_;
    std::unordered_map<std::uint64_t, CommittedRecord> committed_;
    std::deque<std::uint64_t> committed_order_;
};

enum class HandoffStatus : std::uint8_t {
    committed,            // fresh remote prefill streamed and committed on worker D
    deduplicated,         // Request::id already committed on worker D (zero double commit)
    retry_fallback_local, // remote busy/declined (non-blocking retry); fell back or ready to fall back locally
    incompatible,         // fail-closed contract mismatch (dtype, layout, numeric_identity, world, geometry)
    ack_uncertain,        // continuation handed over, final ACK lost; caller must deduplicate by Request::id
    cancelled,            // cancelled cleanly before publication (landing lease released)
    local_slot_held,      // refused by deadlock guard: caller holds a local slot on this thread
    binding_conflict,     // duplicate Request::id with a different ImportBinding (fail closed)
    in_flight_duplicate,  // same Request::id is already streaming into worker D
    failed                // transport or backend fault before handover (nothing published)
};

[[nodiscard]] std::string_view handoff_status_name(HandoffStatus status) noexcept;

struct HandoffOutcome {
    HandoffStatus status = HandoffStatus::failed;
    std::uint64_t request_id = 0;
    std::uint64_t committed_slot_id = 0;
    bool ack_uncertain = false;
    bool deduplicated = false;
    bool fell_back_local = false;
    std::uint64_t windows = 0;
    std::uint64_t frames = 0;
    std::uint64_t bytes = 0;
    std::string error{};

    [[nodiscard]] bool ok() const noexcept {
        return status == HandoffStatus::committed || status == HandoffStatus::deduplicated;
    }
};

struct PrefillDecodeHandoffStats {
    std::atomic<std::uint64_t> attempted{0};
    std::atomic<std::uint64_t> committed{0};
    std::atomic<std::uint64_t> deduplicated{0};
    std::atomic<std::uint64_t> retry_fallback_local{0};
    std::atomic<std::uint64_t> incompatible_rejected{0};
    std::atomic<std::uint64_t> ack_uncertain{0};
    std::atomic<std::uint64_t> cancelled{0};
    std::atomic<std::uint64_t> deadlock_guard_refused{0};
    std::atomic<std::uint64_t> binding_conflicts{0};
    std::atomic<std::uint64_t> failed{0};
    std::atomic<std::uint64_t> frames_transferred{0};
    std::atomic<std::uint64_t> bytes_transferred{0};

    [[nodiscard]] Json json() const;
};

// One prompt handoff job executed between worker P and worker D.
struct PrefillDecodeHandoffJob {
    std::uint64_t request_id = 0;
    std::vector<std::uint32_t> prompt_tokens{};
    // Prefill window frontiers in Family::rows_of units (strictly increasing).
    // If empty, defaults to a single window {prompt_tokens.size()}.
    std::vector<std::uint64_t> windows{};
    // Extra rows reserved on worker D beyond prompt rows. Always engages pre-prefill landing_vote
    // (0 reserves prompt backing only).
    std::uint64_t lookahead_rows = 0;
    // Optional explicit ImportBinding override; if unset or all-zero, derived via make_prefill_decode_binding().
    std::optional<pair::state::ImportBinding> binding_override{};
};

// Private landing slot owned exclusively by an in-flight receive() until publish_landing() takes
// ownership. Destroying an unpublished slot must immediately release its capacity back to worker D.
class PrefillDecodeLandingSlot {
public:
    virtual ~PrefillDecodeLandingSlot() = default;
    [[nodiscard]] virtual std::uint64_t slot_id() const noexcept = 0;
    virtual void restore(const pair::prefill_decode::Range& range,
                         std::span<const std::byte> data) = 0;
};

// Independent decode worker (worker D) hook interface.
class PrefillDecodeDecoderBackend {
public:
    virtual ~PrefillDecodeDecoderBackend() = default;
    [[nodiscard]] virtual const PrefillDecodeContract& contract() const = 0;

    // MUST BE STRICTLY NON-BLOCKING: immediately returns nullptr if no landing slot / KV capacity
    // is available for `total_rows`. Never waits on another worker or lock held across I/O.
    [[nodiscard]] virtual std::shared_ptr<PrefillDecodeLandingSlot> try_reserve_landing(
        std::uint64_t request_id, std::uint64_t total_rows) = 0;

    // Atomically publishes the completed private slot + continuation into worker D's decode pool.
    // Returns the published decode slot identifier (must be nonzero).
    virtual std::uint64_t publish_landing(
        std::uint64_t request_id,
        const pair::state::ImportBinding& binding,
        std::shared_ptr<PrefillDecodeLandingSlot> slot,
        std::span<const std::byte> continuation) = 0;
};

// Per-request layer-granular prefill session on worker P.
class PrefillDecodeProducerSession {
public:
    virtual ~PrefillDecodeProducerSession() = default;
    // Runs window `frontier` through layers [previous end_layer, end_layer).
    virtual void advance_layers(std::uint64_t frontier, std::uint64_t end_layer) = 0;
    // Copies state bytes for a completed layer into `dest`.
    virtual void save(const pair::prefill_decode::Range& range, std::span<std::byte> dest) = 0;
    // Writes the first-step decode continuation (e.g. prompt logits) after the final layer completes.
    virtual void write_continuation(std::span<std::byte> dest) = 0;
};

// Independent prefill worker (worker P) hook interface.
class PrefillDecodeProducerBackend {
public:
    virtual ~PrefillDecodeProducerBackend() = default;
    [[nodiscard]] virtual const PrefillDecodeContract& contract() const = 0;
    [[nodiscard]] virtual std::unique_ptr<PrefillDecodeProducerSession> begin_prefill(
        std::uint64_t request_id,
        std::span<const std::uint32_t> prompt_tokens) = 0;
};

// Decode-side (worker D) endpoint binding strix::pair::prefill_decode::receive().
class PrefillDecodeReceiver {
public:
    explicit PrefillDecodeReceiver(PrefillDecodeDecoderBackend& backend,
                                   std::size_t dedup_capacity = 4096);

    [[nodiscard]] const PrefillDecodeContract& contract() const { return backend_.contract(); }
    [[nodiscard]] DedupLookup lookup_committed(std::uint64_t request_id,
                                               const pair::state::ImportBinding& binding) const;
    [[nodiscard]] const PrefillDecodeDedupLedger& ledger() const noexcept { return ledger_; }
    [[nodiscard]] const PrefillDecodeHandoffStats& stats() const noexcept { return stats_; }

    // Executes one handoff receive over `link` via strix::pair::prefill_decode::receive():
    //   - Reserves private landing slot BEFORE prefill via non-blocking try_reserve_landing().
    //   - Restores layer-by-layer frames as they arrive (Order::layers).
    //   - Deduplicates by Request::id (never double-commits; binding conflicts fail closed).
    //   - Preserves ack_uncertain when the final ACK is lost after publication.
    HandoffOutcome receive(dist::Transport& link,
                           const PrefillDecodeHandoffJob& job,
                           const PrefillDecodeContract* expected_producer = nullptr,
                           pair::prefill_decode::Control control = {},
                           pair::Pipe::Checksum checksum = {});

private:
    PrefillDecodeDecoderBackend& backend_;
    PrefillDecodeDedupLedger ledger_;
    PrefillDecodeHandoffStats stats_;
};

// Prefill-side (worker P) endpoint binding strix::pair::prefill_decode::send().
class PrefillDecodeSender {
public:
    explicit PrefillDecodeSender(PrefillDecodeProducerBackend& backend);

    [[nodiscard]] const PrefillDecodeContract& contract() const { return backend_.contract(); }
    [[nodiscard]] const PrefillDecodeHandoffStats& stats() const noexcept { return stats_; }

    // Executes one handoff send over `link` via strix::pair::prefill_decode::send():
    //   - Refuses immediately if the calling thread holds a local slot (deadlock rule).
    //   - Fails closed before prefill if expected_decoder is incompatible.
    //   - Engages landing_vote BEFORE prefill (retry -> retry_fallback_local with 0 prefill work).
    //   - Streams each layer as it completes (Order::layers + advance(frontier, end_layer)).
    //   - Reports ack_uncertain if the link dies after continuation handover.
    HandoffOutcome send(dist::Transport& link,
                        const PrefillDecodeHandoffJob& job,
                        const PrefillDecodeContract* expected_decoder = nullptr,
                        pair::prefill_decode::Control control = {},
                        pair::Pipe::Checksum checksum = {});

private:
    PrefillDecodeProducerBackend& backend_;
    PrefillDecodeHandoffStats stats_;
};

struct PrefillDecodeCoordinatorOptions {
    // When true and dedup_query is provided, automatically reconciles an ack_uncertain outcome
    // against worker D's dedup ledger before returning. When false, returns ack_uncertain so the
    // caller can explicitly retry with the same Request::id.
    bool auto_reconcile_uncertain_ack = false;
};

// High-level coordinator binding worker P -> worker D handoff with:
//   - fail-closed contract validation,
//   - fast-path Request::id deduplication before retry,
//   - non-blocking peer channel acquisition & remote slot reservation,
//   - clean local prefill fallback on remote busy / retry (never holding a local slot during remote reserve).
class PrefillDecodeCoordinator {
public:
    using DedupQueryFn = std::function<DedupLookup(std::uint64_t request_id,
                                                   const pair::state::ImportBinding& binding)>;
    // Non-blocking link lease: returns an active Transport for one handoff, or nullptr if the
    // remote peer channel is currently busy (triggers immediate local fallback, zero blocking).
    struct TransportLease {
        dist::Transport* transport = nullptr;
        std::shared_ptr<void> guard{};
        explicit operator bool() const noexcept { return transport != nullptr; }
    };
    using TryAcquireTransportFn = std::function<TransportLease(const PrefillDecodeHandoffJob& job)>;
    // Local fallback invoked ONLY after remote reservation declined/busy (never while blocked on remote).
    // Returns the local decode slot id.
    using LocalFallbackFn = std::function<std::uint64_t(const PrefillDecodeHandoffJob& job)>;

    using Options = PrefillDecodeCoordinatorOptions;

    PrefillDecodeCoordinator(PrefillDecodeSender& sender,
                             PrefillDecodeContract decoder_contract,
                             TryAcquireTransportFn try_acquire_transport,
                             DedupQueryFn dedup_query = {},
                             LocalFallbackFn local_fallback = {},
                             Options options = {});

    HandoffOutcome dispatch(const PrefillDecodeHandoffJob& job,
                            pair::prefill_decode::Control control = {},
                            pair::Pipe::Checksum checksum = {});

    [[nodiscard]] const PrefillDecodeHandoffStats& stats() const noexcept { return stats_; }

private:
    PrefillDecodeSender& sender_;
    PrefillDecodeContract decoder_contract_;
    TryAcquireTransportFn try_acquire_transport_;
    DedupQueryFn dedup_query_;
    LocalFallbackFn local_fallback_;
    Options options_;
    PrefillDecodeHandoffStats stats_;
};

} // namespace strix::serve
