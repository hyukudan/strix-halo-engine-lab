// Dynamic Coordinator PR-4a host unit tests:
//   1. Independent mock workers (worker P -> worker D) using strix::pair::prefill_decode::{send, receive}
//      with Order::layers streaming and pre-prefill landing slot reservation: bit-exact state & decode logits
//      vs local prefill, and verified layer-0 wire overlap before worker P finishes the final layer.
//   2. Remote busy / retry -> non-blocking fallback to local prefill (zero deadlock), including
//      simultaneous bidirectional offload contention and runtime LocalSlotGuard deadlock protection.
//   3. Uncertain ACK / duplicate Request::id -> exact deduplication (no double commit) via both
//      coordinator dedup reconciliation and direct wire-level idempotency, plus fail-closed binding conflict.
//   4. Mismatched numeric_identity, dtype, layout, world, and unspecified wire identity -> fail closed
//      with clean diagnostics at both pre-flight contract check and wire handshake (0 prefill, 0 slots).
//   5. Mid-stream cancellation -> landing slot released, dedup in-flight cleared, 0 commits, slot reusable.

#include "strix/serve/prefill_decode_handoff.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace pd = strix::pair::prefill_decode;
namespace state = strix::pair::state;
namespace serve = strix::serve;
using namespace std::chrono_literals;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Ordered duplex in-memory loopback transport supporting peer abort and deterministic ACK drop injection.
struct Mailboxes {
    std::mutex mutex;
    std::condition_variable cv;
    std::array<std::vector<std::byte>, 2> queue;
    bool closed = false;
};

class LoopbackEnd final : public strix::dist::Transport {
public:
    LoopbackEnd(Mailboxes& boxes, std::size_t rank, std::size_t drop_size = 0, std::size_t drop_send = 0)
        : boxes_(boxes), rank_(rank), drop_size_(drop_size), drop_send_(drop_send) {}

    void send(std::span<const std::byte> bytes) override {
        if (drop_send_ != 0U && bytes.size() == drop_size_ && ++sized_sends_ == drop_send_) {
            throw std::runtime_error("loopback: injected link failure on send");
        }
        std::unique_lock lock(boxes_.mutex);
        auto& pending = boxes_.queue[rank_];
        boxes_.cv.wait(lock, [&] { return boxes_.closed || pending.empty(); });
        require(!boxes_.closed, "loopback closed during send");
        pending.assign(bytes.begin(), bytes.end());
        boxes_.cv.notify_all();
    }

    void receive(std::span<std::byte> bytes) override {
        std::unique_lock lock(boxes_.mutex);
        auto& pending = boxes_.queue[1U - rank_];
        boxes_.cv.wait(lock, [&] { return boxes_.closed || !pending.empty(); });
        require(!boxes_.closed && pending.size() == bytes.size(), "loopback closed or message size mismatch");
        std::ranges::copy(pending, bytes.begin());
        pending.clear();
        boxes_.cv.notify_all();
    }

    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        send(out);
        receive(in);
    }

    [[nodiscard]] std::string name() const override { return "loopback"; }
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string&) noexcept override {
        std::lock_guard lock(boxes_.mutex);
        boxes_.closed = true;
        boxes_.cv.notify_all();
    }

private:
    Mailboxes& boxes_;
    std::size_t rank_;
    std::size_t drop_size_;
    std::size_t drop_send_;
    std::size_t sized_sends_ = 0;
};

// Deterministic 6-layer synthetic hybrid model:
//   - piece 0 ("kv"):        attention KV rows on layers 1, 3, 5 (append-only, BF16 row-major)
//   - piece 1 ("index"):     pooled index rows on layers 1, 3, 5 (append-only, FP8 row-major)
//   - piece 2 ("recurrent"): recurrent fixed state on layers 0, 2, 4 (final window only, FP32 planar)
//   - piece 3 ("conv"):      conv carry fixed state on layers 0, 2, 4 (final window only, BF16 planar)
constexpr std::uint64_t kStrixNumericId = 0x57A1CAFE00000001ULL;
constexpr std::uint64_t kCudaNumericId  = 0xC0DAFACE00000002ULL;
constexpr std::size_t kVocabSize = 8;
constexpr std::size_t kContinuationBytes = kVocabSize * sizeof(float);
constexpr std::size_t kFrameBytes = 32;

std::array<state::Piece, 4> make_model_pieces(
    state::Dtype kv_dtype = state::Dtype::bf16,
    state::Layout kv_layout = state::Layout::row_major,
    std::uint64_t numeric_id = kStrixNumericId) {
    return {{
        {"kv",        0, state::Owner::stage,    state::Extent::rows,  4, 3, 1, 2, 1, 0, "", kv_dtype,             kv_layout,             numeric_id},
        {"index",     1, state::Owner::shared,   state::Extent::rows,  2, 3, 1, 2, 2, 0, "", state::Dtype::fp8_e4m3, state::Layout::row_major, numeric_id},
        {"recurrent", 2, state::Owner::per_rank, state::Extent::fixed, 20, 3, 0, 2, 1, 0, "", state::Dtype::f32,     state::Layout::planar,    numeric_id},
        {"conv",      3, state::Owner::shared,   state::Extent::fixed, 8,  3, 0, 2, 1, 0, "", state::Dtype::bf16,    state::Layout::planar,    numeric_id},
    }};
}

using StateImage = std::map<std::pair<std::size_t, std::uint32_t>, std::vector<std::byte>>;

std::uint64_t prompt_seed(std::span<const std::uint32_t> prompt) {
    std::uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (const auto tok : prompt) h = h * 1315423911ULL + (tok + 17ULL);
    return h;
}

std::byte synthetic_state_byte(std::uint64_t seed, const state::Piece& p, std::size_t piece_idx,
                               std::uint32_t layer, std::uint64_t offset, std::uint64_t frontier) {
    const std::uint64_t rev = p.extent == state::Extent::rows ? 0ULL : frontier;
    const std::uint64_t v = (seed ^ (piece_idx * 37ULL) ^ (layer * 19ULL) ^ (offset * 13ULL) ^ (rev * 7ULL)) + 11ULL;
    return static_cast<std::byte>(v & 0xFFU);
}

std::array<float, kVocabSize> compute_prompt_logits(std::span<const std::uint32_t> prompt, const StateImage& state_img) {
    std::array<float, kVocabSize> logits{};
    std::uint64_t acc = prompt_seed(prompt);
    for (const auto& [key, bytes] : state_img) {
        acc ^= (static_cast<std::uint64_t>(key.first) << 8U) ^ key.second;
        for (const auto b : bytes) acc = acc * 33ULL + std::to_integer<std::uint64_t>(b);
    }
    for (std::size_t i = 0; i < kVocabSize; ++i) {
        const std::uint32_t bucket = static_cast<std::uint32_t>((acc >> (i * 5U)) & 0xFFU);
        logits[i] = static_cast<float>(bucket) * 0.125f - 16.0f + static_cast<float>(i) * 0.03125f;
    }
    return logits;
}

struct DecodeTrace {
    std::vector<std::uint32_t> tokens;
    std::vector<std::array<float, kVocabSize>> step_logits;
    bool operator==(const DecodeTrace&) const = default;
};

// Deterministic multi-step decode starting from (StateImage, initial prompt logits).
DecodeTrace run_decode_steps(const StateImage& state_img,
                             std::span<const std::byte> continuation_bytes,
                             std::size_t steps) {
    require(continuation_bytes.size() == kContinuationBytes, "continuation bytes size mismatch");
    std::array<float, kVocabSize> logits{};
    std::memcpy(logits.data(), continuation_bytes.data(), kContinuationBytes);

    std::uint64_t state_digest = 0xCBF29CE484222325ULL;
    for (const auto& [key, bytes] : state_img) {
        state_digest ^= (static_cast<std::uint64_t>(key.first) << 16U) ^ key.second;
        for (const auto b : bytes) {
            state_digest ^= std::to_integer<std::uint64_t>(b);
            state_digest *= 0x100000001B3ULL;
        }
    }

    DecodeTrace trace;
    for (std::size_t step = 0; step < steps; ++step) {
        trace.step_logits.push_back(logits);
        const auto best = std::ranges::max_element(logits);
        const auto tok = static_cast<std::uint32_t>(best - logits.begin());
        trace.tokens.push_back(tok);

        state_digest ^= (static_cast<std::uint64_t>(tok) + 1ULL) * (step + 3ULL);
        state_digest *= 0x100000001B3ULL;
        for (std::size_t v = 0; v < kVocabSize; ++v) {
            const std::uint32_t mixed = static_cast<std::uint32_t>((state_digest >> ((v * 7U) % 56U)) & 0xFFU);
            logits[v] = static_cast<float>(mixed) * 0.0625f - 8.0f + logits[v] * 0.25f;
        }
    }
    return trace;
}

// Independent mock worker supporting both Producer (worker P) and Decoder (worker D) roles,
// plus local prefill + decode baseline execution.
class MockWorker final : public serve::PrefillDecodeProducerBackend,
                         public serve::PrefillDecodeDecoderBackend {
public:
    struct CommittedSlot {
        std::uint64_t slot_id = 0;
        std::uint64_t request_id = 0;
        state::ImportBinding binding{};
        std::uint64_t reserved_rows = 0;
        StateImage image{};
        std::vector<std::byte> continuation{};
    };

    MockWorker(std::string worker_id,
               std::uint32_t max_slots,
               std::array<state::Piece, 4> pieces,
               std::uint32_t world = 1,
               bool require_explicit = true)
        : pieces_(pieces), max_slots_(max_slots) {
        contract_.worker_id = std::move(worker_id);
        contract_.execution_identity = "mock-hybrid-v1";
        contract_.family = state::Family{"mock-hybrid", "N", pieces_, world};
        contract_.append_only = {0, 1};
        contract_.continuation_bytes = kContinuationBytes;
        contract_.frame_bytes = kFrameBytes;
        contract_.order = pd::Order::layers;
        contract_.require_explicit_wire_identity = require_explicit;
    }

    [[nodiscard]] const serve::PrefillDecodeContract& contract() const override { return contract_; }

    // Optional hooks for verifying layer-0 streaming overlap and pre-prefill reservation order.
    std::function<void(std::uint64_t frontier, std::uint64_t end_layer)> on_advance_layers{};
    std::function<void(const pd::Range&)> on_restore_range{};
    std::function<void(std::uint64_t request_id, std::uint64_t total_rows, bool granted)> on_try_reserve{};

    std::atomic<std::uint64_t> prefill_sessions_started{0};
    std::atomic<std::uint64_t> layer_steps_run{0};
    std::atomic<std::uint64_t> reserve_attempts{0};
    std::atomic<std::uint64_t> reserve_granted{0};
    std::atomic<std::uint64_t> publish_count{0};
    std::atomic<std::uint64_t> local_prefill_count{0};

    // ---- Producer (worker P) ----
    class Session final : public serve::PrefillDecodeProducerSession {
    public:
        Session(MockWorker& owner, std::span<const std::uint32_t> prompt)
            : owner_(owner), prompt_(prompt.begin(), prompt.end()), seed_(prompt_seed(prompt)) {}

        void advance_layers(std::uint64_t frontier, std::uint64_t end_layer) override {
            if (frontier != frontier_) {
                require(frontier > frontier_, "windows must advance strictly");
                frontier_ = frontier;
                computed_layer_bound_ = 0;
            }
            require(end_layer > computed_layer_bound_, "layer bound must advance strictly");
            if (owner_.on_advance_layers) owner_.on_advance_layers(frontier, end_layer);

            const auto& pieces = owner_.pieces_;
            for (std::uint64_t layer = computed_layer_bound_; layer < end_layer; ++layer) {
                for (std::size_t i = 0; i < pieces.size(); ++i) {
                    const auto& p = pieces[i];
                    if (layer < p.layer0) continue;
                    const std::uint64_t rel = layer - p.layer0;
                    if (rel % p.layer_stride != 0U || rel / p.layer_stride >= p.layers) continue;
                    auto& buf = state_[{i, static_cast<std::uint32_t>(layer)}];
                    const auto needed = static_cast<std::size_t>(state::piece_bytes(p, 0, frontier));
                    buf.resize(needed);
                    for (std::size_t b = 0; b < needed; ++b) {
                        buf[b] = synthetic_state_byte(seed_, p, i, static_cast<std::uint32_t>(layer), b, frontier);
                    }
                }
            }
            computed_layer_bound_ = end_layer;
            owner_.layer_steps_run.fetch_add(1U, std::memory_order_relaxed);
        }

        void save(const pd::Range& range, std::span<std::byte> dest) override {
            require(range.layer < computed_layer_bound_, "save called before layer completed prefill");
            const auto& buf = state_.at({range.piece, range.layer});
            require(range.offset + range.bytes <= buf.size(), "save range out of bounds");
            std::memcpy(dest.data(), buf.data() + range.offset, range.bytes);
        }

        void write_continuation(std::span<std::byte> dest) override {
            require(dest.size() == kContinuationBytes, "continuation buffer size mismatch");
            const auto logits = compute_prompt_logits(prompt_, state_);
            std::memcpy(dest.data(), logits.data(), kContinuationBytes);
        }

    private:
        MockWorker& owner_;
        std::vector<std::uint32_t> prompt_;
        std::uint64_t seed_ = 0;
        std::uint64_t frontier_ = 0;
        std::uint64_t computed_layer_bound_ = 0;
        StateImage state_{};
    };

    std::unique_ptr<serve::PrefillDecodeProducerSession> begin_prefill(
        std::uint64_t /*request_id*/, std::span<const std::uint32_t> prompt_tokens) override {
        prefill_sessions_started.fetch_add(1U, std::memory_order_relaxed);
        return std::make_unique<Session>(*this, prompt_tokens);
    }

    // ---- Decoder (worker D) ----
    class LandingSlot final : public serve::PrefillDecodeLandingSlot {
    public:
        LandingSlot(MockWorker& owner, std::uint64_t id, std::uint64_t total_rows)
            : owner_(owner), id_(id), total_rows_(total_rows) {}

        ~LandingSlot() override {
            if (!transferred_) owner_.release_reserved_slot(id_);
        }

        [[nodiscard]] std::uint64_t slot_id() const noexcept override { return id_; }

        void restore(const pd::Range& range, std::span<const std::byte> data) override {
            auto& buf = staged_[{range.piece, range.layer}];
            const auto end = static_cast<std::size_t>(range.offset + range.bytes);
            if (buf.size() < end) buf.resize(end);
            std::memcpy(buf.data() + range.offset, data.data(), range.bytes);
            if (owner_.on_restore_range) owner_.on_restore_range(range);
        }

        StateImage take_image() { return std::move(staged_); }
        [[nodiscard]] std::uint64_t reserved_rows() const noexcept { return total_rows_; }
        void mark_transferred() noexcept { transferred_ = true; }

    private:
        MockWorker& owner_;
        std::uint64_t id_ = 0;
        std::uint64_t total_rows_ = 0;
        bool transferred_ = false;
        StateImage staged_{};
    };

    // STRICTLY NON-BLOCKING: immediately returns nullptr if at slot capacity.
    std::shared_ptr<serve::PrefillDecodeLandingSlot> try_reserve_landing(
        std::uint64_t request_id, std::uint64_t total_rows) override {
        reserve_attempts.fetch_add(1U, std::memory_order_relaxed);
        std::shared_ptr<LandingSlot> slot;
        {
            const std::lock_guard lock(mutex_);
            if (active_slots_ >= max_slots_) {
                if (on_try_reserve) on_try_reserve(request_id, total_rows, false);
                return nullptr;
            }
            ++active_slots_;
            const std::uint64_t id = ++next_slot_id_;
            slot = std::make_shared<LandingSlot>(*this, id, total_rows);
        }
        reserve_granted.fetch_add(1U, std::memory_order_relaxed);
        if (on_try_reserve) on_try_reserve(request_id, total_rows, true);
        return slot;
    }

    std::uint64_t publish_landing(std::uint64_t request_id,
                                  const state::ImportBinding& binding,
                                  std::shared_ptr<serve::PrefillDecodeLandingSlot> raw_slot,
                                  std::span<const std::byte> continuation) override {
        auto slot = std::static_pointer_cast<LandingSlot>(std::move(raw_slot));
        require(slot != nullptr, "publish_landing requires a valid reserved landing slot");
        CommittedSlot committed;
        committed.slot_id = slot->slot_id();
        committed.request_id = request_id;
        committed.binding = binding;
        committed.reserved_rows = slot->reserved_rows();
        committed.image = slot->take_image();
        committed.continuation.assign(continuation.begin(), continuation.end());
        slot->mark_transferred();
        {
            const std::lock_guard lock(mutex_);
            committed_slots_.emplace(committed.slot_id, std::move(committed));
        }
        publish_count.fetch_add(1U, std::memory_order_relaxed);
        return slot->slot_id();
    }

    // Local prefill + publish (used for bit-exact baseline and non-blocking local fallback).
    std::uint64_t run_local_prefill(const serve::PrefillDecodeHandoffJob& job) {
        serve::LocalSlotGuard guard;
        local_prefill_count.fetch_add(1U, std::memory_order_relaxed);
        const std::uint64_t final_frontier = job.windows.empty()
            ? static_cast<std::uint64_t>(job.prompt_tokens.size())
            : job.windows.back();
        const std::uint64_t seed = prompt_seed(job.prompt_tokens);
        StateImage img;
        for (std::size_t i = 0; i < pieces_.size(); ++i) {
            const auto& p = pieces_[i];
            for (std::uint32_t idx = 0; idx < p.layers; ++idx) {
                const std::uint32_t layer = p.layer0 + idx * p.layer_stride;
                auto& buf = img[{i, layer}];
                const auto needed = static_cast<std::size_t>(state::piece_bytes(p, 0, final_frontier));
                buf.resize(needed);
                for (std::size_t b = 0; b < needed; ++b) {
                    buf[b] = synthetic_state_byte(seed, p, i, layer, b, final_frontier);
                }
            }
        }
        const auto logits = compute_prompt_logits(job.prompt_tokens, img);
        std::vector<std::byte> cont(kContinuationBytes);
        std::memcpy(cont.data(), logits.data(), kContinuationBytes);

        const std::lock_guard lock(mutex_);
        const std::uint64_t id = ++next_slot_id_;
        ++active_slots_;
        CommittedSlot slot;
        slot.slot_id = id;
        slot.request_id = job.request_id;
        slot.binding = serve::make_prefill_decode_binding(contract_, job.prompt_tokens, job.lookahead_rows);
        slot.reserved_rows = final_frontier + job.lookahead_rows;
        slot.image = std::move(img);
        slot.continuation = std::move(cont);
        committed_slots_.emplace(id, std::move(slot));
        return id;
    }

    // Occupy one decode slot manually (simulating an incumbent decode job on worker D).
    std::uint64_t occupy_slot() {
        const std::lock_guard lock(mutex_);
        require(active_slots_ < max_slots_, "worker already at slot capacity");
        ++active_slots_;
        return ++next_slot_id_;
    }

    void free_slot(std::uint64_t slot_id) {
        const std::lock_guard lock(mutex_);
        committed_slots_.erase(slot_id);
        if (active_slots_ > 0U) --active_slots_;
    }

    [[nodiscard]] std::uint32_t active_slots() const {
        const std::lock_guard lock(mutex_);
        return active_slots_;
    }

    [[nodiscard]] CommittedSlot get_committed(std::uint64_t slot_id) const {
        const std::lock_guard lock(mutex_);
        return committed_slots_.at(slot_id);
    }

private:
    void release_reserved_slot(std::uint64_t /*slot_id*/) {
        const std::lock_guard lock(mutex_);
        if (active_slots_ > 0U) --active_slots_;
    }

    std::array<state::Piece, 4> pieces_;
    serve::PrefillDecodeContract contract_;
    std::uint32_t max_slots_ = 1;
    mutable std::mutex mutex_;
    std::uint32_t active_slots_ = 0;
    std::uint64_t next_slot_id_ = 100;
    std::map<std::uint64_t, CommittedSlot> committed_slots_;
};

// ------------------------------------------------------------------------------------------------
// Test 1: Worker P prefills and streams layer-by-layer (Order::layers) to Worker D's pre-reserved
// landing slot; Worker D continues decode with bit-exact state and logits vs local prefill.
// ------------------------------------------------------------------------------------------------
void test_layer_streaming_bit_exact_decode() {
    MockWorker worker_p("worker-P", 2, make_model_pieces());
    MockWorker worker_d("worker-D", 2, make_model_pieces());
    serve::PrefillDecodeSender sender(worker_p);
    serve::PrefillDecodeReceiver receiver(worker_d);

    serve::PrefillDecodeHandoffJob job;
    job.request_id = 1001;
    job.prompt_tokens = {11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132};
    job.windows = {4, 8, 12};
    job.lookahead_rows = 6;

    // 1. Run local baseline on worker_p for bit-exact reference state and decode logits.
    const auto baseline_slot_id = worker_p.run_local_prefill(job);
    const auto baseline = worker_p.get_committed(baseline_slot_id);
    const auto baseline_trace = run_decode_steps(baseline.image, baseline.continuation, 8);
    worker_p.free_slot(baseline_slot_id);

    // 2. Verify pre-prefill landing reservation AND layer-0 wire overlap in the final window.
    std::mutex sync_mu;
    std::condition_variable sync_cv;
    bool reserved_before_prefill = false;
    bool final_layer0_landed_on_d = false;
    bool overlap_verified = false;

    worker_d.on_try_reserve = [&](std::uint64_t req_id, std::uint64_t total_rows, bool granted) {
        require(req_id == job.request_id, "unexpected request_id in try_reserve_landing");
        require(total_rows == job.windows.back() + job.lookahead_rows, "landing rows must include lookahead");
        require(granted, "worker D should have free landing capacity");
        // Crucial invariant: worker P has NOT started any prefill layer yet!
        require(worker_p.layer_steps_run.load() == 0U, "landing slot must be reserved BEFORE prefill begins");
        reserved_before_prefill = true;
    };

    worker_d.on_restore_range = [&](const pd::Range& range) {
        // Piece 2 (recurrent, fixed) only ships in the final window, starting at layer 0.
        if (range.piece == 2U && range.layer == 0U) {
            std::lock_guard lock(sync_mu);
            final_layer0_landed_on_d = true;
            sync_cv.notify_all();
        }
    };

    worker_p.on_advance_layers = [&](std::uint64_t frontier, std::uint64_t end_layer) {
        if (frontier == job.windows.back() && end_layer == 6U) {
            // Before layer 5 finishes on worker P, layer 0 of the final window must ALREADY have
            // arrived on worker D (Order::layers streaming overlap!).
            std::unique_lock lock(sync_mu);
            require(sync_cv.wait_for(lock, 5s, [&] { return final_layer0_landed_on_d; }),
                    "Order::layers overlap broken: layer 0 did not arrive on worker D before final layer");
            overlap_verified = true;
        }
    };

    Mailboxes boxes;
    LoopbackEnd link_p(boxes, 0), link_d(boxes, 1);
    serve::HandoffOutcome recv_outcome;

    std::thread d_thread([&] {
        recv_outcome = receiver.receive(link_d, job, &worker_p.contract());
    });

    serve::PrefillDecodeCoordinator coordinator(
        sender,
        worker_d.contract(),
        [&](const serve::PrefillDecodeHandoffJob&) {
            return serve::PrefillDecodeCoordinator::TransportLease{&link_p, {}};
        },
        [&](std::uint64_t req_id, const state::ImportBinding& binding) {
            return receiver.lookup_committed(req_id, binding);
        });

    const auto send_outcome = coordinator.dispatch(job);
    d_thread.join();

    require(reserved_before_prefill, "landing reservation hook did not fire before prefill");
    require(overlap_verified, "layer-by-layer streaming overlap was not observed");
    require(send_outcome.status == serve::HandoffStatus::committed && !send_outcome.ack_uncertain,
            "sender did not commit cleanly");
    require(recv_outcome.status == serve::HandoffStatus::committed && !recv_outcome.ack_uncertain,
            "receiver did not commit cleanly");
    require(send_outcome.committed_slot_id == recv_outcome.committed_slot_id && recv_outcome.committed_slot_id != 0U,
            "committed slot id mismatch");
    require(worker_d.publish_count.load() == 1U && worker_d.active_slots() == 1U,
            "worker D should have exactly 1 published slot");

    // Bit-exact comparison of state image, continuation logits, and multi-step decode trajectory!
    const auto handed = worker_d.get_committed(recv_outcome.committed_slot_id);
    require(handed.image == baseline.image, "transferred state bytes differ from local prefill baseline");
    require(handed.continuation == baseline.continuation, "transferred continuation logits differ from local baseline");
    const auto remote_trace = run_decode_steps(handed.image, handed.continuation, 8);
    require(remote_trace == baseline_trace, "worker D decode trajectory differs from local prefill baseline");
}

// ------------------------------------------------------------------------------------------------
// Test 2: Remote busy / retry -> non-blocking fallback to local prefill (zero deadlock), plus
// bidirectional contention stress test and LocalSlotGuard runtime deadlock guard.
// ------------------------------------------------------------------------------------------------
void test_busy_retry_local_fallback_and_deadlock_freedom() {
    // 2a: Worker D is full -> landing_vote returns retry -> 0 remote prefill work -> clean local fallback.
    {
        MockWorker worker_p("worker-P", 2, make_model_pieces());
        MockWorker worker_d("worker-D", 1, make_model_pieces());
        const auto incumbent_slot = worker_d.occupy_slot();
        require(worker_d.active_slots() == 1U, "worker D should be full");

        serve::PrefillDecodeSender sender(worker_p);
        serve::PrefillDecodeReceiver receiver(worker_d);

        serve::PrefillDecodeHandoffJob job;
        job.request_id = 2001;
        job.prompt_tokens = {3, 1, 4, 1, 5, 9, 2, 6};
        job.windows = {4, 8};
        job.lookahead_rows = 4;

        Mailboxes boxes;
        LoopbackEnd link_p(boxes, 0), link_d(boxes, 1);
        serve::HandoffOutcome recv_outcome;

        std::thread d_thread([&] {
            recv_outcome = receiver.receive(link_d, job, &worker_p.contract());
        });

        serve::PrefillDecodeCoordinator coordinator(
            sender,
            worker_d.contract(),
            [&](const serve::PrefillDecodeHandoffJob&) {
                return serve::PrefillDecodeCoordinator::TransportLease{&link_p, {}};
            },
            [&](std::uint64_t req_id, const state::ImportBinding& binding) {
                return receiver.lookup_committed(req_id, binding);
            },
            [&](const serve::PrefillDecodeHandoffJob& fallback_job) {
                return worker_p.run_local_prefill(fallback_job);
            });

        const auto outcome = coordinator.dispatch(job);
        d_thread.join();

        require(recv_outcome.status == serve::HandoffStatus::retry_fallback_local,
                "busy worker D must return retry_fallback_local");
        require(outcome.status == serve::HandoffStatus::retry_fallback_local && outcome.fell_back_local,
                "coordinator must fall back locally on remote retry");
        require(worker_p.prefill_sessions_started.load() == 0U && worker_p.layer_steps_run.load() == 0U,
                "zero remote prefill work allowed when remote landing slot is busy");
        require(worker_p.local_prefill_count.load() == 1U && outcome.committed_slot_id != 0U,
                "local fallback must produce a valid local decode slot");
        require(worker_d.publish_count.load() == 0U && receiver.ledger().inflight_count() == 0U,
                "worker D must publish nothing and leave no stale in-flight dedup entries");
        require(coordinator.stats().retry_fallback_local.load() == 1U, "retry counter mismatch");
        worker_d.free_slot(incumbent_slot);
    }

    // 2b: Deadlock rule runtime guard — holding a local slot on the calling thread refuses remote reserve!
    {
        MockWorker worker_p("worker-P", 2, make_model_pieces());
        MockWorker worker_d("worker-D", 2, make_model_pieces());
        serve::PrefillDecodeSender sender(worker_p);
        bool transport_touched = false;

        serve::PrefillDecodeCoordinator coordinator(
            sender,
            worker_d.contract(),
            [&](const serve::PrefillDecodeHandoffJob&) {
                transport_touched = true;
                return serve::PrefillDecodeCoordinator::TransportLease{};
            });

        serve::PrefillDecodeHandoffJob job;
        job.request_id = 2002;
        job.prompt_tokens = {7, 8, 9, 10};

        serve::LocalSlotGuard held_local_slot;
        require(serve::local_slots_held_on_thread() == 1U, "LocalSlotGuard must track held local slot");
        const auto refused = coordinator.dispatch(job);
        require(refused.status == serve::HandoffStatus::local_slot_held,
                "deadlock guard must refuse remote handoff while holding a local slot");
        require(!transport_touched, "transport must not be touched when deadlock guard fires");
        require(coordinator.stats().deadlock_guard_refused.load() == 1U, "deadlock guard counter mismatch");
    }
    require(serve::local_slots_held_on_thread() == 0U, "LocalSlotGuard must decrement on scope exit");

    // 2c: Simultaneous bidirectional contention (A -> B and B -> A while BOTH workers are full):
    // verifies zero AB/BA deadlock under concurrent offload attempts.
    {
        MockWorker worker_a("worker-A", 1, make_model_pieces());
        MockWorker worker_b("worker-B", 1, make_model_pieces());
        const auto a_busy = worker_a.occupy_slot();
        const auto b_busy = worker_b.occupy_slot();

        serve::PrefillDecodeSender sender_a(worker_a), sender_b(worker_b);
        serve::PrefillDecodeReceiver recv_a(worker_a), recv_b(worker_b);

        serve::PrefillDecodeHandoffJob job_ab{2010, {1, 2, 3, 4}, {4}, 2};
        serve::PrefillDecodeHandoffJob job_ba{2011, {5, 6, 7, 8}, {4}, 2};

        Mailboxes box_ab, box_ba;
        LoopbackEnd ab_p(box_ab, 0), ab_d(box_ab, 1);
        LoopbackEnd ba_p(box_ba, 0), ba_d(box_ba, 1);

        serve::HandoffOutcome out_send_ab, out_recv_ab, out_send_ba, out_recv_ba;
        const auto t0 = std::chrono::steady_clock::now();

        std::thread t_recv_b([&] { out_recv_ab = recv_b.receive(ab_d, job_ab, &worker_a.contract()); });
        std::thread t_recv_a([&] { out_recv_ba = recv_a.receive(ba_d, job_ba, &worker_b.contract()); });

        std::thread t_send_a([&] {
            serve::PrefillDecodeCoordinator coord_a(
                sender_a, worker_b.contract(),
                [&](const auto&) { return serve::PrefillDecodeCoordinator::TransportLease{&ab_p, {}}; },
                {},
                [&](const auto& j) { return worker_a.run_local_prefill(j); });
            out_send_ab = coord_a.dispatch(job_ab);
        });
        std::thread t_send_b([&] {
            serve::PrefillDecodeCoordinator coord_b(
                sender_b, worker_a.contract(),
                [&](const auto&) { return serve::PrefillDecodeCoordinator::TransportLease{&ba_p, {}}; },
                {},
                [&](const auto& j) { return worker_b.run_local_prefill(j); });
            out_send_ba = coord_b.dispatch(job_ba);
        });

        t_send_a.join();
        t_send_b.join();
        t_recv_a.join();
        t_recv_b.join();

        const auto elapsed = std::chrono::steady_clock::now() - t0;
        require(elapsed < 5s, "bidirectional contention must resolve without deadlock");
        require(out_send_ab.status == serve::HandoffStatus::retry_fallback_local && out_send_ab.fell_back_local,
                "A->B must fall back cleanly");
        require(out_send_ba.status == serve::HandoffStatus::retry_fallback_local && out_send_ba.fell_back_local,
                "B->A must fall back cleanly");
        require(out_recv_ab.status == serve::HandoffStatus::retry_fallback_local &&
                out_recv_ba.status == serve::HandoffStatus::retry_fallback_local,
                "both busy receivers must decline cleanly with retry");
        worker_a.free_slot(a_busy);
        worker_b.free_slot(b_busy);
    }

    // 2d: Non-blocking busy transport channel (try_acquire_transport returns empty) -> immediate local fallback.
    {
        MockWorker worker_p("worker-P", 2, make_model_pieces());
        MockWorker worker_d("worker-D", 2, make_model_pieces());
        serve::PrefillDecodeSender sender(worker_p);
        serve::PrefillDecodeCoordinator coord(
            sender,
            worker_d.contract(),
            [](const auto&) { return serve::PrefillDecodeCoordinator::TransportLease{}; },
            {},
            [&](const auto& j) { return worker_p.run_local_prefill(j); });
        serve::PrefillDecodeHandoffJob job{2020, {2, 4, 6, 8}, {4}, 2};
        const auto out = coord.dispatch(job);
        require(out.status == serve::HandoffStatus::retry_fallback_local && out.fell_back_local &&
                out.committed_slot_id != 0U && worker_p.prefill_sessions_started.load() == 0U &&
                worker_p.local_prefill_count.load() == 1U,
                "busy peer channel must fall back immediately to local prefill");
    }
}

// ------------------------------------------------------------------------------------------------
// Test 3: Uncertain ACK / duplicate Request::id -> exact deduplication (no double commit).
// Tests:
//   3a: Final ACK lost after worker D publishes -> sender sees ack_uncertain (does NOT blindly
//       re-run locally); retrying same Request::id via coordinator deduplicates in O(1) with 0
//       extra prefill and publish_count == 1.
//   3b: Direct wire-level duplicate Request::id without coordinator pre-check -> worker D discards
//       duplicate stream without reserving a real decode slot and without double-committing.
//   3c: Reusing the same Request::id with a DIFFERENT prompt/ImportBinding fails closed!
// ------------------------------------------------------------------------------------------------
void test_uncertain_ack_and_request_id_deduplication() {
    MockWorker worker_p("worker-P", 2, make_model_pieces());
    MockWorker worker_d("worker-D", 1, make_model_pieces()); // capacity = 1 slot!
    serve::PrefillDecodeSender sender(worker_p);
    serve::PrefillDecodeReceiver receiver(worker_d);

    serve::PrefillDecodeHandoffJob job;
    job.request_id = 3001;
    job.prompt_tokens = {10, 20, 30, 40, 50, 60, 70, 80};
    job.windows = {4, 8};
    job.lookahead_rows = 4;

    // Baseline for bit-exact decode verification.
    const auto base_slot = worker_p.run_local_prefill(job);
    const auto base_trace = run_decode_steps(worker_p.get_committed(base_slot).image,
                                             worker_p.get_committed(base_slot).continuation, 6);
    worker_p.free_slot(base_slot);

    // Compute exact frame count so we drop the FINAL 16-byte consumption ACK sent by worker D
    // right after publish() returns!
    const pd::Plan plan(worker_p.contract().family, job.windows, worker_p.contract().append_only,
                        worker_p.contract().continuation_bytes, worker_p.contract().frame_bytes,
                        worker_p.contract().order);

    // 3a: Attempt 1 — link dies on final consumption ACK after worker D publishes.
    Mailboxes boxes1;
    // Decoder sends of 16 bytes: 1 landing_vote + N frame consumption ACKs -> drop the last ACK!
    LoopbackEnd link_p1(boxes1, 0), link_d1(boxes1, 1, 16U, 1U + plan.frames().size());

    serve::HandoffOutcome recv_out1;
    std::thread d_thread1([&] {
        recv_out1 = receiver.receive(link_d1, job, &worker_p.contract());
    });

    std::atomic<bool> transport_open_called{false};
    bool link1_used = false;
    serve::PrefillDecodeCoordinator coordinator(
        sender,
        worker_d.contract(),
        [&](const serve::PrefillDecodeHandoffJob&) -> serve::PrefillDecodeCoordinator::TransportLease {
            transport_open_called.store(true);
            if (!link1_used) {
                link1_used = true;
                return {&link_p1, {}};
            }
            return {};
        },
        [&](std::uint64_t req_id, const state::ImportBinding& binding) {
            return receiver.lookup_committed(req_id, binding);
        },
        [&](const serve::PrefillDecodeHandoffJob& fallback_job) {
            return worker_p.run_local_prefill(fallback_job);
        });

    const auto local_before = worker_p.local_prefill_count.load();
    const auto send_out1 = coordinator.dispatch(job);
    d_thread1.join();

    require(recv_out1.status == serve::HandoffStatus::committed && recv_out1.ack_uncertain,
            "worker D must remain committed with ack_uncertain=true when final ACK is lost");
    require(send_out1.status == serve::HandoffStatus::ack_uncertain && send_out1.ack_uncertain,
            "worker P must report ack_uncertain when link fails after continuation handover");
    require(!send_out1.fell_back_local && worker_p.local_prefill_count.load() == local_before,
            "uncertain ACK must NEVER blindly trigger local prefill fallback (would double-execute)");
    require(worker_d.publish_count.load() == 1U && worker_d.active_slots() == 1U,
            "worker D must have exactly 1 published slot");

    // Attempt 2 — retry the exact same Request::id through the coordinator: deduplicates in O(1)!
    transport_open_called.store(false);
    const auto prefill_sessions_before = worker_p.prefill_sessions_started.load();
    const auto send_out2 = coordinator.dispatch(job);

    require(send_out2.status == serve::HandoffStatus::deduplicated && send_out2.deduplicated,
            "retrying committed Request::id must deduplicate cleanly");
    require(send_out2.committed_slot_id == recv_out1.committed_slot_id,
            "deduplicated retry must return the exact original committed_slot_id");
    require(!transport_open_called.load() && worker_p.prefill_sessions_started.load() == prefill_sessions_before,
            "fast-path dedup must perform zero re-prefill and zero transport I/O");
    require(worker_d.publish_count.load() == 1U && worker_d.active_slots() == 1U,
            "publish_count must stay 1 (zero double commit)");

    // Verify worker D's single committed slot decodes bit-exact tokens!
    const auto committed = worker_d.get_committed(send_out2.committed_slot_id);
    require(run_decode_steps(committed.image, committed.continuation, 6) == base_trace,
            "deduplicated slot decode differs from baseline");

    // 3b: Defense-in-depth — direct wire-level duplicate Request::id bypassing coordinator pre-check!
    // Notice worker_d has max_slots == 1 and 1 active slot (full!), yet a duplicate Request::id with
    // matching binding must NOT need a new slot and must NOT double-commit!
    {
        Mailboxes boxes_dup;
        LoopbackEnd dup_p(boxes_dup, 0), dup_d(boxes_dup, 1);
        serve::HandoffOutcome dup_recv;
        std::thread t_dup([&] {
            dup_recv = receiver.receive(dup_d, job, &worker_p.contract());
        });
        const auto dup_send = sender.send(dup_p, job, &worker_d.contract());
        t_dup.join();

        require(dup_send.status == serve::HandoffStatus::committed,
                "wire-level duplicate sender must receive clean commit ACK");
        require(dup_recv.status == serve::HandoffStatus::deduplicated && dup_recv.deduplicated,
                "wire-level duplicate receiver must report deduplicated");
        require(dup_recv.committed_slot_id == recv_out1.committed_slot_id,
                "wire-level duplicate must map to original committed_slot_id");
        require(worker_d.publish_count.load() == 1U && worker_d.active_slots() == 1U,
                "wire-level duplicate must NEVER double-commit or allocate a second slot");
    }

    // 3c: Binding conflict — same Request::id with a DIFFERENT prompt fails closed!
    {
        serve::PrefillDecodeHandoffJob conflicting = job;
        conflicting.prompt_tokens = {99, 98, 97, 96, 95, 94, 93, 92};
        const auto conflict_out = coordinator.dispatch(conflicting);
        require(conflict_out.status == serve::HandoffStatus::binding_conflict,
                "same Request::id with different prompt/binding must fail closed with binding_conflict");
        require(worker_d.publish_count.load() == 1U, "conflict must never overwrite or publish");
    }

    // 3d: Coordinator with auto_reconcile_uncertain_ack=true reconciles a lost final ACK in one dispatch!
    {
        MockWorker wp2("worker-P2", 2, make_model_pieces());
        MockWorker wd2("worker-D2", 2, make_model_pieces());
        serve::PrefillDecodeSender s2(wp2);
        serve::PrefillDecodeReceiver r2(wd2);
        serve::PrefillDecodeHandoffJob job2{3099, {5, 10, 15, 20, 25, 30, 35, 40}, {4, 8}, 2};
        const pd::Plan plan2(wp2.contract().family, job2.windows, wp2.contract().append_only,
                             wp2.contract().continuation_bytes, wp2.contract().frame_bytes,
                             wp2.contract().order);
        Mailboxes boxes2;
        LoopbackEnd lp2(boxes2, 0), ld2(boxes2, 1, 16U, 1U + plan2.frames().size());
        serve::HandoffOutcome recv_auto;
        std::thread td2([&] { recv_auto = r2.receive(ld2, job2, &wp2.contract()); });
        serve::PrefillDecodeCoordinator coord2(
            s2,
            wd2.contract(),
            [&](const auto&) { return serve::PrefillDecodeCoordinator::TransportLease{&lp2, {}}; },
            [&](std::uint64_t id, const state::ImportBinding& b) { return r2.lookup_committed(id, b); },
            [&](const auto& j) { return wp2.run_local_prefill(j); },
            serve::PrefillDecodeCoordinator::Options{/*auto_reconcile_uncertain_ack=*/true});
        const auto out2 = coord2.dispatch(job2);
        td2.join();
        require(recv_auto.status == serve::HandoffStatus::committed && recv_auto.ack_uncertain,
                "decoder must commit with ack_uncertain=true");
        require(out2.status == serve::HandoffStatus::deduplicated && out2.deduplicated &&
                out2.committed_slot_id == recv_auto.committed_slot_id && !out2.fell_back_local,
                "auto_reconcile_uncertain_ack must reconcile against decoder ledger without local fallback");
        require(wd2.publish_count.load() == 1U && wp2.local_prefill_count.load() == 0U,
                "auto-reconciled uncertain ACK must have zero double commits and zero local fallback");
    }
}

// ------------------------------------------------------------------------------------------------
// Test 4: Mismatched numeric_identity, dtype, layout, world, or unspecified wire identity ->
// fail closed with clean diagnostic error (zero silent cross-arch corruption).
// ------------------------------------------------------------------------------------------------
void test_fail_closed_mismatches() {
    MockWorker strix_p("strix-P", 2, make_model_pieces(state::Dtype::bf16, state::Layout::row_major, kStrixNumericId));
    serve::PrefillDecodeHandoffJob job{4001, {1, 2, 3, 4}, {4}, 2};

    const auto expect_incompatible = [&](MockWorker& bad_d, std::string_view expected_substr, const char* label) {
        // 4a: Pre-flight coordinator check fails closed immediately with clean diagnostic.
        serve::PrefillDecodeSender sender(strix_p);
        bool transport_called = false;
        serve::PrefillDecodeCoordinator coord(
            sender,
            bad_d.contract(),
            [&](const auto&) {
                transport_called = true;
                return serve::PrefillDecodeCoordinator::TransportLease{};
            });
        const auto prefill_before = strix_p.prefill_sessions_started.load();
        const auto out = coord.dispatch(job);
        require(out.status == serve::HandoffStatus::incompatible, label);
        require(out.error.find(expected_substr) != std::string::npos, label);
        require(!transport_called && strix_p.prefill_sessions_started.load() == prefill_before,
                "incompatible handoff must fail before transport or prefill");
        require(bad_d.reserve_attempts.load() == 0U && bad_d.publish_count.load() == 0U,
                "incompatible handoff must never touch decoder slots");

        // 4b: Even if pre-flight contract check is bypassed (expected_decoder = nullptr),
        // wire-level Plan::hash() / ImportBinding handshake in strix::pair::prefill_decode::agree()
        // MUST STILL fail closed before landing_vote or prefill!
        if (bad_d.contract().family.world > 0U && !bad_d.contract().require_explicit_wire_identity) {
            Mailboxes boxes;
            LoopbackEnd link_p(boxes, 0), link_d(boxes, 1);
            serve::PrefillDecodeReceiver recv(bad_d);
            serve::HandoffOutcome recv_out;
            std::thread t_d([&] { recv_out = recv.receive(link_d, job, nullptr); });
            const auto send_out = sender.send(link_p, job, nullptr);
            t_d.join();
            require(send_out.status == serve::HandoffStatus::failed &&
                    recv_out.status == serve::HandoffStatus::failed,
                    "wire handshake must fail closed when pre-flight check is bypassed");
            require(strix_p.prefill_sessions_started.load() == prefill_before && bad_d.publish_count.load() == 0U,
                    "wire rejection must occur before prefill or publish");
        }
    };

    // CUDA vs HIP numeric_identity mismatch (both pre-flight and wire handshake).
    {
        MockWorker cuda_d("cuda-D", 2, make_model_pieces(state::Dtype::bf16, state::Layout::row_major, kCudaNumericId), 1, false);
        expect_incompatible(cuda_d, "numeric_identity mismatch", "CUDA vs HIP numeric_identity mismatch must fail closed");
    }
    // Dtype mismatch (BF16 vs FP8).
    {
        MockWorker fp8_d("fp8-D", 2, make_model_pieces(state::Dtype::fp8_e4m3, state::Layout::row_major, kStrixNumericId), 1, false);
        expect_incompatible(fp8_d, "dtype mismatch", "BF16 vs FP8 dtype mismatch must fail closed");
    }
    // Layout mismatch (row_major vs paged).
    {
        MockWorker paged_d("paged-D", 2, make_model_pieces(state::Dtype::bf16, state::Layout::paged, kStrixNumericId), 1, false);
        expect_incompatible(paged_d, "layout mismatch", "row_major vs paged layout mismatch must fail closed");
    }
    // World mismatch (world 1 vs world 2).
    {
        MockWorker world2_d("world2-D", 2, make_model_pieces(state::Dtype::bf16, state::Layout::row_major, kStrixNumericId), 2, false);
        expect_incompatible(world2_d, "world mismatch", "world mismatch must fail closed");
    }
    // Unspecified numeric_identity == 0 on both sides rejected when require_explicit_wire_identity == true.
    {
        MockWorker untyped_p("untyped-P", 2, make_model_pieces(state::Dtype::bf16, state::Layout::row_major, 0U), 1, true);
        MockWorker untyped_d("untyped-D", 2, make_model_pieces(state::Dtype::bf16, state::Layout::row_major, 0U), 1, true);
        const auto compat = serve::check_handoff_compatibility(untyped_p.contract(), untyped_d.contract());
        require(!compat && compat.reason.find("numeric_identity") != std::string::npos,
                "zero numeric_identity must fail closed when explicit wire identity is required");
    }
}

// ------------------------------------------------------------------------------------------------
// Test 5: Mid-stream cancellation releases worker D's landing lease, clears in-flight dedup state,
// publishes nothing, and leaves the slot reusable for a fresh request.
// ------------------------------------------------------------------------------------------------
void test_midstream_cancellation_releases_lease() {
    MockWorker worker_p("worker-P", 2, make_model_pieces());
    MockWorker worker_d("worker-D", 1, make_model_pieces()); // single slot!
    serve::PrefillDecodeSender sender(worker_p);
    serve::PrefillDecodeReceiver receiver(worker_d);

    serve::PrefillDecodeHandoffJob job{5001, {1, 2, 3, 4, 5, 6, 7, 8}, {4, 8}, 2};
    std::atomic<bool> cancel{false};
    worker_p.on_advance_layers = [&](std::uint64_t frontier, std::uint64_t) {
        if (frontier == 4U) cancel.store(true);
    };

    Mailboxes boxes1;
    LoopbackEnd p1(boxes1, 0), d1(boxes1, 1);
    serve::HandoffOutcome recv1;
    std::thread t1([&] { recv1 = receiver.receive(d1, job, &worker_p.contract()); });
    const auto send1 = sender.send(p1, job, &worker_d.contract(), pd::Control{[&] { return cancel.load(); }, nullptr});
    t1.join();

    require(send1.status == serve::HandoffStatus::cancelled, "producer cancel must report cancelled");
    require(recv1.status == serve::HandoffStatus::failed, "decoder must see aborted peer as failed");
    require(worker_d.publish_count.load() == 0U && worker_d.active_slots() == 0U,
            "cancelled transfer must publish nothing and release the landing slot immediately");
    require(receiver.ledger().inflight_count() == 0U && receiver.ledger().committed_count() == 0U,
            "cancelled transfer must clear dedup ledger cleanly");

    // Verify the freed slot is immediately reusable for the same Request::id (since it never committed)!
    worker_p.on_advance_layers = {};
    Mailboxes boxes2;
    LoopbackEnd p2(boxes2, 0), d2(boxes2, 1);
    serve::HandoffOutcome recv2;
    std::thread t2([&] { recv2 = receiver.receive(d2, job, &worker_p.contract()); });
    const auto send2 = sender.send(p2, job, &worker_d.contract());
    t2.join();

    require(send2.status == serve::HandoffStatus::committed && recv2.status == serve::HandoffStatus::committed,
            "re-submitting a previously cancelled Request::id must commit cleanly once the slot is free");
    require(worker_d.publish_count.load() == 1U && worker_d.active_slots() == 1U,
            "reused slot must hold the newly committed request");

    // Verify stats JSON serialization works cleanly.
    const auto stats_json = receiver.stats().json();
    require(stats_json.is_object() && stats_json.find("committed")->as_int() == 1,
            "stats JSON must report committed=1");
}

// ------------------------------------------------------------------------------------------------
// Test 6: Wire-level duplicate discard lease survives FIFO dedup-ledger eviction between reserve()
// and publish() without falling through to publish_landing(..., nullptr, ...).
// ------------------------------------------------------------------------------------------------
void test_duplicate_discard_after_fifo_eviction() {
    MockWorker worker_p("worker-P", 4, make_model_pieces());
    MockWorker worker_d("worker-D", 4, make_model_pieces());
    serve::PrefillDecodeSender sender(worker_p);
    serve::PrefillDecodeReceiver receiver(worker_d, /*dedup_capacity=*/2);

    const serve::PrefillDecodeHandoffJob job1{6001, {1, 2, 3, 4, 5, 6, 7, 8}, {4, 8}, 2};
    const serve::PrefillDecodeHandoffJob job2{6002, {9, 10, 11, 12, 13, 14, 15, 16}, {4, 8}, 2};
    const serve::PrefillDecodeHandoffJob job3{6003, {17, 18, 19, 20, 21, 22, 23, 24}, {4, 8}, 2};

    const auto run_transfer = [&](const serve::PrefillDecodeHandoffJob& j, serve::HandoffOutcome& recv_out) {
        Mailboxes boxes;
        LoopbackEnd lp(boxes, 0), ld(boxes, 1);
        std::thread td([&] { recv_out = receiver.receive(ld, j, &worker_p.contract()); });
        const auto send_out = sender.send(lp, j, &worker_d.contract());
        td.join();
        return send_out;
    };

    // 1. Commit job1 initially.
    serve::HandoffOutcome recv1;
    const auto send1 = run_transfer(job1, recv1);
    require(send1.status == serve::HandoffStatus::committed && recv1.status == serve::HandoffStatus::committed,
            "initial job1 commit must succeed");
    const auto slot1 = recv1.committed_slot_id;
    require(slot1 != 0U && worker_d.publish_count.load() == 1U, "job1 published exactly once");

    // 2. Start a wire-level duplicate of job1. Once worker_p enters advance_layers(), worker_d's
    //    reserve() has already returned an is_duplicate_discard lease (lease->slot == nullptr)
    //    with published_slot_id == slot1. Evict job1 from the capacity-2 FIFO dedup ledger by
    //    committing job2 and job3 BEFORE job1's duplicate reaches publish()!
    std::atomic<bool> evicted{false};
    worker_p.on_advance_layers = [&](std::uint64_t, std::uint64_t) {
        if (evicted.exchange(true)) return;
        serve::HandoffOutcome r2, r3;
        const auto s2 = run_transfer(job2, r2);
        const auto s3 = run_transfer(job3, r3);
        require(s2.status == serve::HandoffStatus::committed && r2.status == serve::HandoffStatus::committed,
                "job2 commit during duplicate stream must succeed");
        require(s3.status == serve::HandoffStatus::committed && r3.status == serve::HandoffStatus::committed,
                "job3 commit during duplicate stream must succeed");
        const auto binding1 = serve::make_prefill_decode_binding(
            worker_d.contract(), job1.prompt_tokens, job1.lookahead_rows);
        require(receiver.lookup_committed(job1.request_id, binding1).state == serve::DedupState::unknown,
                "job1 must be FIFO-evicted from capacity-2 dedup ledger before duplicate publish()");
    };

    serve::HandoffOutcome dup_recv;
    const auto dup_send = run_transfer(job1, dup_recv);
    worker_p.on_advance_layers = {};

    require(evicted.load(), "FIFO eviction hook must have executed during duplicate stream");
    require(dup_send.status == serve::HandoffStatus::committed,
            "duplicate sender must still receive clean commit ACK after FIFO eviction");
    require(dup_recv.status == serve::HandoffStatus::deduplicated && dup_recv.deduplicated,
            "is_duplicate_discard must return deduplicated even after FIFO eviction");
    require(dup_recv.committed_slot_id == slot1,
            "is_duplicate_discard must preserve committed_slot_id captured at reserve()");
    require(worker_d.publish_count.load() == 3U,
            "is_duplicate_discard must never fall through to publish_landing(..., nullptr, ...)");
}

// ------------------------------------------------------------------------------------------------
// Test 7: Engaged all-zero binding_override derives via make_prefill_decode_binding() (matching
// the header contract), deduplicates identically to std::nullopt, and preserves non-zero overrides.
// ------------------------------------------------------------------------------------------------
void test_zero_binding_override_derives_binding() {
    MockWorker worker_p("worker-P", 4, make_model_pieces());
    MockWorker worker_d("worker-D", 4, make_model_pieces());
    serve::PrefillDecodeSender sender(worker_p);
    serve::PrefillDecodeReceiver receiver(worker_d);

    serve::PrefillDecodeHandoffJob job{7001, {3, 6, 9, 12, 15, 18, 21, 24}, {4, 8}, 2};
    job.binding_override = state::ImportBinding{};  // engaged, all-zero -> must derive!

    const auto expected_binding = serve::make_prefill_decode_binding(
        worker_d.contract(), job.prompt_tokens, job.lookahead_rows);
    require(expected_binding != state::ImportBinding{}, "derived binding must be non-zero");

    Mailboxes boxes;
    LoopbackEnd lp(boxes, 0), ld(boxes, 1);
    serve::HandoffOutcome recv_out;
    std::thread td([&] { recv_out = receiver.receive(ld, job, &worker_p.contract()); });

    serve::PrefillDecodeCoordinator coord(
        sender,
        worker_d.contract(),
        [&](const auto&) { return serve::PrefillDecodeCoordinator::TransportLease{&lp, {}}; },
        [&](std::uint64_t id, const state::ImportBinding& b) { return receiver.lookup_committed(id, b); });

    const auto send_out = coord.dispatch(job);
    td.join();

    require(send_out.status == serve::HandoffStatus::committed && recv_out.status == serve::HandoffStatus::committed,
            "handoff with all-zero binding_override must commit cleanly");
    const auto committed = worker_d.get_committed(recv_out.committed_slot_id);
    require(committed.binding == expected_binding,
            "all-zero binding_override must derive via make_prefill_decode_binding()");

    // Retrying the same Request::id with binding_override unset must deduplicate identically.
    serve::PrefillDecodeHandoffJob retry_job = job;
    retry_job.binding_override.reset();
    const auto dedup_out = coord.dispatch(retry_job);
    require(dedup_out.status == serve::HandoffStatus::deduplicated && dedup_out.deduplicated &&
                dedup_out.committed_slot_id == recv_out.committed_slot_id,
            "all-zero binding_override and unset binding_override must produce the same dedup binding");

    // A non-zero explicit binding_override must still be preserved verbatim.
    serve::PrefillDecodeHandoffJob custom_job{7002, {3, 6, 9, 12}, {4}, 1};
    state::ImportBinding custom_binding{};
    custom_binding[0] = 0x5AU;
    custom_binding[31] = 0xA5U;
    custom_job.binding_override = custom_binding;

    Mailboxes boxes2;
    LoopbackEnd lp2(boxes2, 0), ld2(boxes2, 1);
    serve::HandoffOutcome recv_custom;
    std::thread td2([&] { recv_custom = receiver.receive(ld2, custom_job, &worker_p.contract()); });
    const auto send_custom = sender.send(lp2, custom_job, &worker_d.contract());
    td2.join();

    require(send_custom.status == serve::HandoffStatus::committed &&
                recv_custom.status == serve::HandoffStatus::committed,
            "handoff with explicit non-zero binding_override must commit cleanly");
    require(worker_d.get_committed(recv_custom.committed_slot_id).binding == custom_binding,
            "explicit non-zero binding_override must be preserved verbatim");
}

} // namespace

int main() {
    try {
        test_layer_streaming_bit_exact_decode();
        test_busy_retry_local_fallback_and_deadlock_freedom();
        test_uncertain_ack_and_request_id_deduplication();
        test_fail_closed_mismatches();
        test_midstream_cancellation_releases_lease();
        test_duplicate_discard_after_fifo_eviction();
        test_zero_binding_override_derives_binding();
    } catch (const std::exception& e) {
        std::cerr << "prefill_decode_handoff_tests: FAILED: " << e.what() << '\n';
        return 1;
    }
    std::cout << "prefill_decode_handoff_tests: Order::layers streaming, bit-exact decode, "
                 "non-blocking retry/fallback (deadlock-free), Request::id deduplication, "
                 "fail-closed numeric_identity/dtype/layout, and cancel cleanup passed\n";
    return 0;
}
