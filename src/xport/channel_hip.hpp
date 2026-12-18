#pragma once
// The HIP runtime comes first: shared headers below define __host__ __device__ helpers that need its device builtins.
#include <hip/hip_runtime.h>
#include "channel.hpp"
#include "staging.hpp"
#include "row_fold.hpp"
#include "zero_copy_grant.hpp"
#include "busy_telemetry.hpp"
// Shared TP2 staging/progress engine; engine-specific wire ABI lives in Traits.
#include "strix/dist/communicator.hpp"
#include "strix/dist/replay_ring.hpp"
#include "strix/dist/run_ahead.hpp"
#include "strix/pair/argmax_status.hpp"


#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strix::xport {

inline constexpr std::size_t kChannelHostJobs = 256U;

template<class Traits>
struct ChannelOptions {
    std::uint32_t rank = 0;
    std::uint64_t epoch = 1;
    std::uint64_t plan = Traits::kPlan;  // "GLMX"
    std::size_t capacity = 0;            // largest payload in bytes
    unsigned depth = 4;                  // TX / RX slots
    // Zero-copy slots (Transport::register_direct) when the transport offers them: one spare physical slot, so the GPU
    // refills a TX slot only after the next RX flag, which proves the peer received that slot's message (the peer
    // posts message s + 1 only after it has received s). Off by default: owners that index slots by `depth` themselves
    // (GLM seqpar) keep exactly the old layout.
    bool zero_copy = false;
    hipStream_t stream = nullptr;
    Publish publish = Publish::kernel;   // default for send()
    bool crc = Traits::kCrc;
    bool crc_deferred = Traits::kCrcDeferred;             // CRC off the critical path (see kInlineCrcMax); measured exact, never slower
                                          // (N=1 -24 %, N=8 -36 % exchange cost); STRIX_GLMX_CRC=1 restores inline
    Memory tx_memory = Memory::host_coherent, rx_memory = Memory::host_coherent;
    int progress_cpu = -1;
    int crc_cpu = -1;
    std::uint64_t test_corrupt_sequence = 0;  // tests only (STRIX_GLMX_TEST_CORRUPT): flip one received byte of this sequence
    unsigned idle_spin_us = 3000;        // progress thread: spin this long without a job before sleeping
    bool small_spin = false;            // shared opt-in ordered small-message progress
    std::chrono::milliseconds timeout{120000};
    // Exchange row fold (row_fold.hpp): largest message a fold may be requested for; 0 = no fold slots are allocated
    // and fold_next() is refused. The fold slots are host-coherent like the default RX slots.
    std::size_t fold_capacity = 0;
    // Host job slots for the entire admitted step, including an optional CRC seal.
    // TX/RX payload slot ownership is still ordered on the device streams.
    std::size_t run_ahead_jobs = 0;
    bool replicated_state_check = false;  // opt-in on a binding that declares replicated seams
    // Latency-bound Channel (decode): frames of at most this many bytes go through Transport::exchange_eager, which a
    // USB4 host transport moves on the progress thread's eager loop instead of its per-stream threads (strix/xport
    // decode_eager.hpp). 0 = the transport's own limit. <ENV>EAGER overrides (cap 1 MiB).
    std::size_t eager_bytes = 0;
    // In-band producer-busy telemetry (busy_telemetry.hpp): frames without an inline payload CRC carry this rank's
    // busy time of the last step. Both ranks set it alike (<ENV>BUSY=1); off leaves every trailer byte as it was.
    bool busy_telemetry = false;
    // Reads the STRIX_GLMX_* variables over these values.
    void from_env();
};

template<class Traits>
class Channel {
    struct Job;

public:
    template<class Ops> using Staging = StagingChannel<typename Traits::Tag, Ops>;
    using Options = ChannelOptions<Traits>;
    using Tag = typename Traits::Tag;
    using Kind = typename Traits::Kind;
    using Trailer = typename Traits::Trailer;
    using Schedule = typename Traits::Schedule;
    using Payload = typename Traits::Payload;
    struct Ticket { Tag tag; std::uint64_t sequence; };
    struct StagingView { void* data; ProducerTarget producer; };
    static_assert(Schedule::row_bytes(1) == Traits::kWidth * sizeof(Payload));
    static constexpr std::size_t kInlineCrcMax = Traits::kInlineCrc;
    static constexpr std::uint64_t kTrailerMagic = Traits::kMagic;
    static constexpr std::uint16_t kTrailerDeferred = Traits::kDeferred, kTrailerPrev = Traits::kPrevious;
    Channel(std::unique_ptr<dist::Transport> owned, Options options);
    Channel(dist::Transport& borrowed, Options options);
    ~Channel();
    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;

    // Payload buffer (device-accessible, host-coherent) of the next exchange; producers write the message here.
    [[nodiscard]] void* tx();
    // For a producer that publishes itself (Publish::producer): the flag, its counter and the value, for the next send.
    [[nodiscard]] ProducerTarget producer_target();
    // The channel owns this staging storage; producers publish through its existing flags.
    [[nodiscard]] StagingView staging() { return {tx(), producer_target()}; }
    [[nodiscard]] Ticket post(const Tag& tag, StagingView source, std::size_t bytes, Publish how) {
        if (recording_) throw std::logic_error("xport: tagged posting inside a recorded round");
        if (source.data != tx() || source.producer.sequence != next_ + 1)
            throw std::invalid_argument("xport: stale or foreign staging view");
        send(bytes, tag, how);
        const Ticket ticket{tag, next_};
        tickets_.push_back(ticket);
        return ticket;
    }
    // This ordered-stream backend admits waits in posting order. Wire matching still checks
    // the complete tag in process(), independently of the physical staging slot.
    [[nodiscard]] const void* wait(const Ticket& ticket, hipStream_t stream) {
        if (stream != options_.stream || ticket.sequence != received_ + 1)
            throw std::invalid_argument("xport: wait must use the posting stream and order");
        for (auto i = tickets_.begin(); i != tickets_.end(); ++i) {
            if (i->sequence != ticket.sequence) continue;
            if (i->tag.kind != ticket.tag.kind || i->tag.layer != ticket.tag.layer || i->tag.step != ticket.tag.step)
                throw std::invalid_argument("xport: ticket tag differs");
            const void* remote = recv();
            tickets_.erase(i);
            return remote;
        }
        throw std::invalid_argument("xport: unknown ticket");
    }
    // The message of `bytes` is produced by the work enqueued so far on the stream: publish it (per `how`) and hand
    // the transfer to the progress thread. Never blocks.
    void send(std::size_t bytes, const Tag& tag, Publish how);
    void send(std::size_t bytes, const Tag& tag) { send(bytes, tag, options_.publish); }
    // Copy `bytes` of device buffer `local` into tx() with one kernel whose last block publishes, then send.
    void send_copy(const void* local, std::size_t bytes, const Tag& tag);
    enum class HostOrdering { caller, stream };
    // Host control message (tens of bytes, both ranks at the same point): `local` -> the peer, the peer's -> `remote`,
    // both host memory, blocking. The same frame, trailer and checks as send() + recv() (inline CRC unless deferred,
    // then sealed and checked before returning), with no device copy, publish kernel or stream wait: the stream is
    // synchronized first (every earlier producer published, every earlier slot released), the CPU publishes the TX
    // flag and waits for the RX flag itself. Every earlier send() must have been received.
    // Stream ordering uses coherent aliases directly with a separate trailer. The stream publishes and waits;
    // both aliases must remain live until their stream consumers retire and the channel has drained or been destroyed.
    // Both peers select the same ordering; any CRC on a borrowed alias is inline.
    void exchange_host(const void* local, void* remote, std::size_t bytes, const Tag& tag,
                       HostOrdering ordering = HostOrdering::caller);
    void exchange_control(std::span<const std::byte> local, std::span<std::byte> remote, const Tag& tag) {
        if (local.size() != remote.size()) throw std::invalid_argument("xport: unequal host control sizes");
        exchange_host(local.data(), remote.data(), local.size(), tag);
    }
    void verify_replicated_device_state(const void* device_state, std::size_t bytes, const Tag& control_tag) {
        if (options_.replicated_state_check) exchange_device_state_digest(device_state, bytes, control_tag);
    }
    [[nodiscard]] std::optional<pair::Failure> pair_failure() const noexcept { return transport_->pair_failure(); }
    void consumers_retired(bool retired) noexcept { consumers_retired_ &= retired; }
    // The stream waits for the peer's message of the oldest send() not yet received; returns its payload (RX slot).
    [[nodiscard]] const void* recv();
    // As recv() without the checked acquire kernel: the consumer kernels wait in-kernel (glmx_wait), saving the command
    // processor's wake-up and the launch behind it. Same lifetime rules as recv().
    [[nodiscard]] RxView recv_view();
    // Acquire and optionally copy in the first consuming kernel. Every
    // stream observes the terminal sentinel and the view's wait budget.
    static void acquire_view(RxView view, hipStream_t stream, void* dst = nullptr, std::size_t bytes = 0);
    // The local payload of the exchange recv() just returned (its TX slot), for consumers of (part0, part1).
    [[nodiscard]] const void* last_local() const noexcept;
    // Exchange row fold. fold_next(op): the next send()'s exchange is folded by the progress thread before its RX flag
    // is published: fold slot = op(rank 0's partial, rank 1's partial) over the message bytes. last_folded(): the fold
    // slot (device pointer) of the exchange recv() / recv_view() just returned, or nullptr if it was not folded. The
    // slot has the lifetime of the RX slot; a consumer reads it only after the RX flag (stream wait or in-kernel wait).
    [[nodiscard]] bool can_fold(std::size_t bytes) const noexcept {
        return fx_host_ != nullptr && bytes != 0 && bytes <= options_.fold_capacity && bytes % sizeof(float) == 0;
    }
    void fold_next(RowFold op) {
        if (op != RowFold::none && fx_host_ == nullptr) throw std::logic_error("xport: fold_next() without fold slots");
        fold_next_ = op;
        fold_elems_next_ = 0;
    }
    // The same for a message in a wire format (xport/exchange_format.hpp): `wire_bytes` on the link, `elems` values.
    // The fold slot holds the FP32 sum, elems * 4 bytes, in the element order of the wire; a split_head() of the same
    // message must fall on whole scale groups (split_frame.hpp block_aligned_head). send() checks the exact shape.
    [[nodiscard]] bool can_fold(std::size_t wire_bytes, std::size_t elems, RowFold op) const noexcept {
        return fx_host_ != nullptr && op != RowFold::none && elems != 0 && wire_bytes != 0 &&
               elems <= options_.fold_capacity / sizeof(float) && wire_bytes <= options_.capacity;
    }
    void fold_next(RowFold op, std::size_t elems) {
        if (op != RowFold::none && (fx_host_ == nullptr || elems == 0 || elems > options_.fold_capacity / sizeof(float)))
            throw std::logic_error("xport: fold_next() outside the fold slots");
        fold_next_ = op;
        fold_elems_next_ = op == RowFold::none ? 0 : elems;
    }
    [[nodiscard]] const void* last_folded() const noexcept;
    // Split-producer chunk frame (opt-in; multi-row decode). The next send()'s message is produced in two parts: the
    // first `head` bytes of the TX slot by the producers enqueued before split_head(), the rest by those enqueued after
    // it. split_head(head, how) publishes the head (per `how`; Publish::producer: the head producer's own last block
    // publishes through head_target()). The progress thread moves the head as soon as it is published, while the GPU
    // still computes the tail, then the tail with the trailer; the RX flag (consumers) is raised only after both, so
    // consumers see exactly the unsplit message (same bytes, same sums: bitwise). Both ranks must split the same
    // messages at the same head (the resolver decides it once for the pair; the trailer carries kTrailerSplit, so a
    // rank that splits facing one that does not fails the identity check). Costs one more transport round per message:
    // worth it only when the tail's compute time exceeds that round (multi-row decode, see xport/split_frame.hpp).
    [[nodiscard]] ProducerTarget head_target();
    void split_head(std::size_t head, Publish how);
    // A split_head() is pending for the next send() (a producer that writes the whole message itself must refuse it).
    [[nodiscard]] bool split_pending() const noexcept { return head_next_ != 0; }
    static constexpr std::uint16_t kTrailerSplit = 0x8000;
    static_assert(((Traits::kDeferred | Traits::kPrevious) & (kTrailerSplit | kTrailerBusy)) == 0);
    static_assert((kTrailerSplit & kTrailerBusy) == 0);
    // CPU: waits until every posted exchange is complete, then check(). Between steps / requests only.
    void drain();
    // Throws with the cause if an exchange failed (the stream was released with garbage).
    void check() const;
    // Counters of the progress thread: read only after drain() (its acquire of the completion count orders them).
    [[nodiscard]] Stats stats() const;
    // The busy telemetry of the progress thread (busy_telemetry.hpp): read only after drain(), like stats().
    [[nodiscard]] BusyTelemetry busy() const;
    // A round records stream work and a list of wire jobs without posting them.
    // Submit on the same stream and channel, with the same starting ring slot.
    // Up to dist::kReplayRunAhead submitted rounds may be in flight: each round's sequence base has its own word
    // of the replay ring (strix/dist/replay_ring.hpp), so the next round is prepared while the previous ones run.
    // A split_head() / fold_next() pending when the recording starts belongs to its first message; a replay of
    // that round needs the same pending request (the head producer and its publication stay outside the graph).
    class Replay {
        friend class Channel;
        std::vector<Job> jobs;
        std::size_t received = 0;
        const Channel* owner = nullptr;
        unsigned phase = 0;
        ReplayCarry carry;
    };
    [[nodiscard]] bool supports_replay() const noexcept {
        return !options_.replicated_state_check && wait_budget_ != 0 &&
               options_.tx_memory == Memory::host_coherent && options_.rx_memory == Memory::host_coherent;
    }
    [[nodiscard]] unsigned replay_phase() const noexcept { return ring_replay_phase(next_, slots_); }
    // Physical TX / RX slots: depth, plus one spare with zero-copy slots (ChannelOptions::zero_copy).
    [[nodiscard]] unsigned slot_count() const noexcept { return slots_; }
    static constexpr unsigned kArgmaxMaxSplits = 64U;
    static constexpr unsigned kArgmaxSplitMaxRows = 8U;
    [[nodiscard]] void* argmax_partials() const noexcept { return argmax_scratch_dev_; }
    [[nodiscard]] unsigned* argmax_row_counters() const noexcept {
        return argmax_scratch_dev_ ? reinterpret_cast<unsigned*>(argmax_scratch_dev_ + kArgmaxMaxSplits * 16U) : nullptr;
    }
    [[nodiscard]] unsigned argmax_target_blocks() const noexcept { return argmax_target_blocks_; }
    template <class Work>
    void record_replay(Replay& replay, std::size_t messages, Work&& work) {
        begin_replay(replay, messages);
        struct Restore {
            Channel& owner;
            ~Restore() { owner.end_replay(); }
        } restore{*this};
        work();
    }
    // Publishes the round's sequence base. Returns false only when the round cannot replay at this boundary (another
    // phase, request or message count than recorded; a round larger than the job queue); the caller then runs the step
    // eagerly and may discard the recording. A shortage of progress completions (job queue room, the run-ahead bound
    // of the replay ring) is waited out for up to options().timeout, never declined; a deadline there is a failure.
    [[nodiscard]] bool prepare_replay(const Replay& replay, std::size_t messages);
    // Submitted rounds whose jobs the progress thread has not completed (at most dist::kReplayRunAhead), and the
    // number of rounds submitted so far. A caller that retires rounds late reads its result when this count drops.
    [[nodiscard]] unsigned replay_outstanding() const noexcept {
        return replay_ring_.outstanding(done_.load(std::memory_order_acquire));
    }
    [[nodiscard]] std::uint64_t replay_epochs() const noexcept { return replay_ring_.launched(); }
    void submit_replay(const Replay& replay, std::uint64_t step);
    [[noreturn]] void fail_replay();
    [[nodiscard]] std::uint64_t sent() const noexcept { return next_ + (recording_ ? recording_->jobs.size() : 0U); }
    // The caller enqueued the last consumer of RX `sequence` on the channel stream (caller thread): every later send's
    // TX publication follows it on the device, so the peer may then write sequence + depth zero-copy.
    void note_released(std::uint64_t sequence) noexcept { if (sequence > released_) released_ = sequence; }
    [[nodiscard]] const Options& options() const noexcept { return options_; }
    [[nodiscard]] std::string name() const;

private:
    struct Job {
        std::uint64_t sequence = 0;
        std::size_t bytes = 0;
        Tag tag;
        bool seal = false;  // host-only 0-byte message carrying the last deferred CRC (drain())
        const std::byte* direct_tx = nullptr;
        std::byte* direct_rx = nullptr;
        RowFold fold = RowFold::none;
        std::size_t head = 0;  // split-producer frame: bytes moved on the head flag before the tail (0 = one frame)
        std::size_t fold_elems = 0;  // values of the folded message (FP32 words of the fold slot)
        // Zero-copy grant (Transport::exchange_direct): RX sequences up to `released` had their consumers retired on
        // the channel stream before this job's TX publication. Recorded (replayed) jobs never go zero-copy.
        std::uint64_t released = 0;
        bool recorded = false;
    };
    struct RxTrace { std::uint64_t sequence, kind, bytes, tx_seen_ns, wire_done_ns, rx_published_ns; };
    class CrcWorker;
    static constexpr std::size_t kQueue = kChannelHostJobs;
    void init();
    void release_buffers() noexcept;  // idempotent: the destructor and a failed init()
    void run();
    void process(const Job& job, const Job& previous_job);
    void post(const Job& job);
    void publish_jobs();
    void begin_replay(Replay& replay, std::size_t messages);
    void end_replay() noexcept;
    [[nodiscard]] std::uint64_t last_received() const noexcept {
        return received_ + (recording_ ? recording_->received : 0U);
    }
    [[nodiscard]] ProducerTarget target(std::size_t flag, unsigned* counter) const noexcept;
    void require_run_ahead_slot();
    void exchange_device_state_digest(const void* device_state, std::size_t bytes, const Tag& control_tag);
    [[nodiscard]] std::size_t job_capacity() const noexcept {
        return run_ahead_jobs_.empty() ? kQueue : run_ahead_jobs_.size();
    }
    Job& job_at(std::uint64_t sequence) noexcept {
        return run_ahead_jobs_.empty() ? jobs_[sequence % kQueue]
                                      : run_ahead_jobs_[sequence % run_ahead_jobs_.size()];
    }
    [[noreturn]] void fail(const std::string& why, pair::FailureReason reason = pair::FailureReason::protocol) const;
    [[nodiscard]] std::size_t slot_index(std::uint64_t sequence) const noexcept { return ring_slot_index(sequence, slots_); }
    std::byte* tx_slot(std::uint64_t sequence) const;
    std::byte* rx_slot(std::uint64_t sequence) const;
    std::byte* fx_slot_host(std::uint64_t sequence) const;
    std::byte* fx_slot_dev(std::uint64_t sequence) const;

    std::unique_ptr<dist::Transport> owned_;
    std::vector<Ticket> tickets_; // tagged API only; legacy GLM send/recv has no extra work
    dist::Transport* transport_ = nullptr;
    Options options_;
    bool deferred_declined_ = false;  // deferred CRC asked, transport does not verify delivery: checked before publication
    bool consumers_retired_ = true;   // any consumer outside options_.stream must prove retirement before teardown
    std::size_t stride_ = 0;
    std::byte* tx_host_ = nullptr;
    std::byte* rx_host_ = nullptr;
    std::byte* tx_dev_ = nullptr;
    std::byte* rx_dev_ = nullptr;
    void* tx_alloc_ = nullptr;
    void* rx_alloc_ = nullptr;
    std::uint64_t* flags_host_ = nullptr;  // [0] TX flag (GPU writes), [8] RX flag (CPU writes), [24] device wait abort
    std::uint64_t wait_budget_ = 0;        // RxView::budget of recv_view() (shader cycles, WaitMeter; 0 = unbounded)
    std::uint64_t* flags_dev_ = nullptr;
    unsigned* counter_dev_ = nullptr;
    std::uint64_t* gate_dev_ = nullptr;
    std::byte* argmax_scratch_dev_ = nullptr;  // multi-block argmax partials [kArgmaxMaxSplits x 16B] + per-row counters
    unsigned argmax_target_blocks_ = 1U;       // device compute units (clamped to kArgmaxMaxSplits) for split argmax
    std::uint64_t next_ = 0;       // sequences 1.. ; next_ = last sequence handed out by send()
    std::uint64_t released_ = 0;   // note_released(): highest RX sequence retired on the channel stream (caller side)
    int direct_id_ = -1;           // Transport::register_direct of the TX/RX slots; -1 = ordinary exchanges
    bool direct_slots_ = false;    // the slots come from host_pin::allocate_io (a zero-copy transport)
    unsigned slots_ = 0;           // physical slots: options_.depth, + 1 with direct_slots_ (set in init)
    std::uint64_t received_ = 0;   // last sequence whose recv() was enqueued
    std::uint64_t tx_taken_ = 0;   // last sequence whose tx() was handed out
    std::uint64_t jobs_posted_ = 0;  // caller side job counter (sends + seals)
    bool tail_deferred_ = false;     // caller side: the last send's CRC is deferred and not yet sealed
    // progress thread, deferred CRCs
    bool prev_deferred_ = false;
    std::uint32_t prev_tx_crc_ = 0;
    std::uint64_t prev_rx_ticket_ = 0, prev_sequence_ = 0;
    std::byte seal_tx_[64 + 64] = {}, seal_rx_[64 + 64] = {};
    std::unique_ptr<CrcWorker> crc_worker_;
    const void* last_local_ = nullptr;
    // row fold: slots (host-coherent), caller-side request state
    std::byte* fx_host_ = nullptr;
    std::byte* fx_dev_ = nullptr;
    std::size_t fx_stride_ = 0;
    RowFold fold_next_ = RowFold::none;
    std::size_t fold_elems_next_ = 0;  // caller side: values of the next send's fold (0: FP32 words, from its bytes)
    std::size_t head_next_ = 0;  // caller side: split_head() of the next send
    std::vector<std::uint8_t> folded_;  // per slot: the exchange in it was folded (caller only)
    const void* last_folded_ = nullptr;
    // <ENV>RX_TRACE=<path>: the progress thread records per exchange when it saw the producer, when the wire call
    // returned and when it published the RX flag (CLOCK_MONOTONIC ns); written to <path>.<rank> by the destructor.
    std::string rx_trace_path_;
    std::vector<RxTrace> rx_trace_;
    std::uint64_t folds_ = 0;  // progress thread only
    dist::ReplayRing replay_ring_;  // caller side
    BusyLink busy_link_;  // progress thread only (read by busy() after drain()); enabled in init()
    Replay* recording_ = nullptr;
    const Replay* prepared_ = nullptr;
    Job jobs_[kQueue];
    std::vector<Job> run_ahead_jobs_;
    dist::RunAheadWake run_ahead_wake_;
    std::atomic<std::uint64_t> posted_{0}, done_{0};
    std::atomic<bool> stop_{false}, sleeping_{false};
    mutable std::atomic<bool> failed_{false};
    std::mutex mutex_;
    std::condition_variable wake_;
    mutable std::string failure_;
    mutable std::mutex failure_mutex_;
    Stats stats_;
    HostWaitMetric slot_wait_{"channel", "slot"}; // caller only
    HostWaitMetric peer_wait_{"channel", "peer"}; // progress thread only
    HostWaitMetric direct_trailer_wait_{"channel", "direct-trailer"}; // progress thread only
    std::thread thread_;
};

// Greedy head split by vocabulary (rank 0 owns ids [0, vocab0), rank 1 the rest): one exchange of `rows` x 8 bytes.
// Each rank's candidate per row is (max, id) over its logits with the first maximum winning (lowest id: the host scan
// `if (l[i] > l[best]) best = i`), written into the TX slot by one kernel that publishes itself; after the exchange a
// pick kernel writes per row the peer-agreed token, rank 0 winning ties (lower ids), into `out_ids` (device memory),
// so the next step's embedding can be read on the GPU without the CPU. A row with any non-finite logit on either rank
// gives kNonFinite (the caller treats it as an error after the step). `logits` is rows x ld, the first vn of each row.
inline constexpr std::uint32_t kNonFinite = strix::pair::kNonFiniteId;  // one sentinel for every head collective
template<class Traits>
void argmax_exchange(Channel<Traits>& x, const float* logits, unsigned rows, unsigned vn, unsigned ld, std::uint32_t id0, std::uint64_t step,
                     std::uint32_t* out_ids);

}  // namespace strix::xport
