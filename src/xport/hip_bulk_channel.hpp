#pragma once
// HIP adapter for the chunked BulkChannel wire protocol. Each slot contains a
// complete message plus optional record space. Independent TX/RX CRC lanes
// follow the transport's chunks. Full/final-slab readiness follows validation.
// The single producer stream orders reuse after the prior consumer's retire().
#include <hip/hip_runtime.h>

#include "framed_exchange.hpp"
#include "exchange_format.hpp"
#include "row_slabs.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/dist/host_wait.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace strix::xport {

struct BulkChannelStats {
    std::uint64_t exchanges = 0, bytes = 0;
    double producer_wait = 0.0;  // job taken -> TX flag seen (GPU still producing)
    double wire = 0.0;           // header + chunks + trailer exchanges
    double tail = 0.0;           // last chunk landed -> all CRCs compared, RX flag written
};


template<class Traits, class OptionsType>
class HipBulkChannel {
    using Header = typename Traits::Header;
    using Tag = typename Traits::Tag;
    using SlabTiming = typename Traits::SlabTiming;
    using Options = OptionsType;
public:
    HipBulkChannel(dist::Transport& borrowed, Options options);
    ~HipBulkChannel();
    HipBulkChannel(const HipBulkChannel&) = delete;
    HipBulkChannel& operator=(const HipBulkChannel&) = delete;

    // Device pointer of the TX slot of the next send() (producers that write the message themselves).
    [[nodiscard]] void* tx();
    // TX slot of the send() `ahead` sends after the next one (a producer that writes several messages before the first
    // send(); tx(0) == tx()). The same slot-reuse contract as tx(), for that later sequence.
    [[nodiscard]] void* tx(unsigned ahead);
    // Between complete, retired batches only; waits for the stream before replacing TX storage. Returns false (one-line
    // notice, TX stays host-coherent) when uncached device memory cannot be allocated.
    bool set_tx_uncached(bool on);
    // Copies `bytes` of device memory `local` into the next TX slot (one kernel; its last block publishes) and hands
    // the transfer to the progress thread. Never blocks the CPU.
    void send_copy(const void* local, std::size_t bytes, const Tag& tag);
    // The message of `bytes` was written into tx() by work enqueued so far: publish it (1-block kernel) and send.
    void send(std::size_t bytes, const Tag& tag);
    // Rounds `elems` (multiple of 8) FP32 values of device memory `local` to the selected 16-bit format into
    // the next TX slot (one kernel; its last block publishes) and sends elems * 2 bytes. Never blocks the CPU.
    void send_packed(const float* local, std::size_t elems, const Tag& tag, ExchangeFormat format);
    // Pack errors since construction (16-bit finite overflow or nonfinite block-format input).
    [[nodiscard]] std::uint64_t pack_overflows() const;
    // The stream waits for the oldest exchange not yet received; returns {local TX slot, peer RX slot} (device).
    struct View {
        const void* local = nullptr;
        const void* peer = nullptr;
        // recv_slabs() only: host-coherent slab flags (acquire-load), the sequence, and diagnostic storage (or nullptr).
        const std::uint64_t* slab_flags = nullptr;
        std::uint64_t sequence = 0;
        SlabTiming* timing = nullptr;
    };
    [[nodiscard]] View recv();
    // Receive without a whole-message wait: enqueue wait_slab(k) before each slab's consumer. The last slab's wait still
    // implies the full trailer / CRC compare. slabs() / wait_slab() address the oldest received, unretired message.
    [[nodiscard]] View recv_slabs();
    [[nodiscard]] unsigned slabs() const;
    void wait_slab(unsigned k);
    // The last consumer of the oldest received exchange is enqueued: its TX / RX slots may be reused by sequence
    // s + depth (the producer of s + depth runs after that consumer on the stream; its TX flag then also proves that
    // the RX slot is no longer read). tx() / send() of s + depth require it.
    void retire();
    // CPU: waits until every posted exchange is complete, then check(). Call before the transport is used by anyone
    // else (the communicator, mmxfer) and at the end of every prefill.
    void drain();
    void check() const;
    [[nodiscard]] BulkChannelStats stats() const;
    [[nodiscard]] std::uint64_t sent() const noexcept { return next_; }
    [[nodiscard]] std::uint64_t received() const noexcept { return received_; }
    [[nodiscard]] const Options& options() const noexcept { return options_; }
    [[nodiscard]] std::string name() const;
    // Atomically published counters and flags for concurrent hang reports.
    [[nodiscard]] std::string debug_state() const;

private:
    static std::string error_message(std::string_view what) {
        return std::string(Traits::kLabel) + ": " + std::string(what);
    }

    struct Job {
        std::uint64_t sequence = 0;
        std::size_t bytes = 0;
        Tag tag;
    };
    // One CRC lane: computes the CRCs of chunks [0, count) of a buffer as `ready` advances; `done` = chunks finished.
    struct Lane {
        std::thread thread;
        std::atomic<std::uint64_t> generation{0};  // a new job
        std::atomic<std::size_t> ready{0}, done{0};
        const std::byte* data = nullptr;
        std::size_t bytes = 0, chunk = 0, count = 0;
        std::chrono::steady_clock::time_point deadline;
        std::vector<std::uint32_t> crcs;
        std::atomic<bool> stop{false};
        std::mutex mutex;  // sleep / wake of an idle lane (no std::atomic::wait: libstdc++ out-of-line ABI)
        std::condition_variable wake;
    };
    static constexpr std::size_t kQueue = 512;
    void run();
    void lane_run(Lane& lane, int cpu);
    void process(const Job& job);
    void post_job(std::uint64_t s, std::size_t bytes, const Tag& tag);  // queue a launched copy / pack for the progress thread
    void post_lane(Lane& lane, const std::byte* data, std::size_t bytes, std::size_t ready,
                   std::chrono::steady_clock::time_point deadline);
    void wait_lane(Lane& lane, std::chrono::steady_clock::time_point deadline);
    void check_slabs(std::size_t bytes, const Tag& tag) const;
    void publish_slabs(const Job& job, std::size_t landed, unsigned& published);
    void release_flags();
    [[noreturn]] void fail(const std::string& why, pair::FailureReason reason = pair::FailureReason::protocol);
    std::byte* tx_slot(std::uint64_t sequence) const;
    std::byte* rx_slot(std::uint64_t sequence) const;

    dist::Transport* transport_ = nullptr;
    Options options_;
    dist::link::PipelinedExchange* pipeline_ = nullptr;
    std::mutex pipeline_mutex_;  // failure publication waits for retained TX slices
    std::size_t stride_ = 0, max_chunks_ = 0;
    std::byte* tx_host_ = nullptr;
    std::byte* rx_host_ = nullptr;
    std::byte* tx_dev_ = nullptr;
    std::byte* rx_dev_ = nullptr;
    std::uint64_t* flags_host_ = nullptr;  // [0] TX flag (GPU writes), [8] RX flag (CPU writes)
    std::uint64_t* flags_dev_ = nullptr;
    unsigned* counter_dev_ = nullptr;
    std::uint64_t next_ = 0, received_ = 0, retired_ = 0;
    Job jobs_[kQueue];
    std::atomic<std::uint64_t> posted_{0}, done_{0};
    std::atomic<bool> stop_{false}, failed_{false}, sleeping_{false};
    std::mutex mutex_;
    std::condition_variable wake_;
    std::string failure_;
    mutable std::mutex failure_mutex_;
    BulkChannelStats stats_;
    HostWaitMetric slot_wait_{Traits::kOwner, "slot"}; // caller only
    HostWaitMetric peer_wait_{Traits::kOwner, "peer"}; // progress thread only
    mutable std::mutex stats_mutex_;
    Lane tx_lane_, rx_lane_;
    BulkChannel<Header> frame_;
    std::uint32_t forms_ = frame_rendezvous; // progress thread: the agreed forms (after the hello)
    bool negotiated_ = false;
    std::thread thread_;
};

}  // namespace strix::xport
