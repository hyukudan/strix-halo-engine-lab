#pragma once

#include "strix/pair/failure.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <span>
#include <string>

namespace strix::dist {

namespace link {
struct ExchangeDigests;

// Optional borrowed-buffer contract for a run of bulk chunks.
class PipelinedExchange {
public:
    // The same exchange for a run of bulk chunks: it returns when `out` is handed to the driver and `in` has arrived,
    // without waiting for the peer's acknowledgement of `out`. `out` is not copied: it must stay unchanged until
    // settle_pipelined() returns. `last`: no further chunk follows before the settle (its acknowledgement is not delayed).
    virtual void exchange_pipelined(std::span<const std::byte> out, std::span<std::byte> in, bool last, ExchangeDigests* digests) = 0;
    // Every pipelined chunk is acknowledged by the peer (or the transport failed by name): the buffers are the caller's again.
    virtual void settle_pipelined() = 0;
    // The owner of the pipelined buffers is about to free them: after a failure (no settle) no thread of the transport
    // reads them once this returns.
    virtual void release_pipelined() noexcept = 0;

protected:
    ~PipelinedExchange() = default;
};
} // namespace link

// Moves whole messages (payload + trailer) between the two ranks, in order. Payloads are host memory.
// Backends: an in-process pair (two ranks in one process, the emulated two-node setup), TCP (bring-up and
// debugging) and the host path of USB4 streams (striped over the streams of a cable).
class Transport {
public:
    virtual ~Transport() = default;
    virtual void send(std::span<const std::byte> message) = 0;
    // Receives exactly message.size() bytes (the size is known from shared data).
    virtual void receive(std::span<std::byte> message) = 0;
    // Sends `out` and receives `in` at the same time (both ranks call it with their own message); the
    // backends do it with persistent progress threads, never one thread per call.
    virtual void exchange(std::span<const std::byte> out, std::span<std::byte> in) = 0;
    // The same exchange; on_wire(context) runs exactly once on the calling thread, while the bytes move when the
    // backend can (USB4 host: once every write is handed to the streams), else after the exchange. It may read `out`.
    virtual void exchange_overlapped(std::span<const std::byte> out, std::span<std::byte> in, void (*on_wire)(void*), void* context) {
        exchange(out, in);
        on_wire(context);
    }
    // The same exchange for a latency-bound caller (a decode step waits on it on the device): a backend that hands
    // large messages to per-stream threads may move a message of at most `eager_bytes` on the calling thread instead
    // (USB4 host: its eager poll loop). Same bytes, same order, same integrity; only who moves them changes. Both
    // ranks pass the same value for the same message. Default: exchange().
    virtual void exchange_eager(std::span<const std::byte> out, std::span<std::byte> in, std::size_t eager_bytes) {
        (void)eager_bytes;
        exchange(out, in);
    }
    // Zero-copy (optional). Both ranks call register_direct at the same point with regions of the same sizes:
    // this rank sends from `tx` and receives into `rx`. A backend that accepts returns an id (>= 0): exchange_direct
    // may then move a message straight from the sender's `out` into the receiver's `in`, without the backend's own
    // staging copies. -1 (the default) declines: exchange_direct is then plain exchange(). unregister_direct(id) on
    // both ranks at the same point, after the last exchange_direct and before the regions are freed.
    virtual int register_direct(std::span<const std::byte> /*tx*/, std::span<std::byte> /*rx*/) { return -1; }
    // Whether register_direct may accept: callers then allocate the regions from pages the NIC can pin
    // (host_pin::allocate_io: engine-owned anonymous pages, never the runtime's driver pages).
    [[nodiscard]] virtual bool direct_capable() const noexcept { return false; }
    virtual void unregister_direct(int /*id*/) {}
    // exchange() with zero-copy allowed. `out` lies in a registered TX region and `in` in the same pair's RX region,
    // at the offset the peer's `in` has in its RX region too (symmetric layouts). `sequence` numbers the caller's
    // messages (equal on both ranks, increasing); `grant` lets the peer write this caller's messages up to that
    // number straight into this rank's RX region: the caller promises those receive buffers are free. A message
    // without the peer's grant takes the backend's ordinary path. Same bytes, order and integrity as exchange().
    // `reuse_ordered`: the caller orders the reuse of `out` after the peer's next message itself, so the backend need
    // not wait for the write to leave `out` before returning; false (the default) returns only once it has.
    virtual void exchange_direct(std::span<const std::byte> out, std::span<std::byte> in, std::uint64_t /*sequence*/,
                                 std::uint64_t /*grant*/, bool /*reuse_ordered*/ = false) {
        exchange(out, in);
    }
    [[nodiscard]] virtual std::string name() const = 0;
    // Local port's negotiated single-link rate in integer Gb/s when known (e.g. RDMA ibv_query_port); 0 otherwise.
    // Switched links may negotiate asymmetrically across ranks, so multi-rate pair callers must agree on the key.
    [[nodiscard]] virtual unsigned link_gbps() const noexcept { return 0; }
    // Deadline for a pending control exchange. Zero declines detached
    // service, which needs periodic progress independently of backend work.
    [[nodiscard]] virtual std::chrono::milliseconds control_timeout() const noexcept { return {}; }
    // Whether abort (including with an empty reason) ends pending peer I/O without destroying the transport.
    [[nodiscard]] virtual bool supports_peer_abort() const noexcept { return false; }
    // Stops the transport for good and closes its channel, so the peer's pending reads end at once (the peer sees
    // the close) instead of at its own deadline. Called by the communicator when a local wait expires.
    virtual void abort(const std::string& /*why*/) {}
    // Preserve the first cause. A transport that can frame a notice sends it before closing.
    void abort_pair(pair::Failure failure, const std::string& why) {
        const bool originated = record_failure(failure) && failure.rank != pair::Failure::unknown_rank;
        if (originated) {
            try { notify_failure(failure); } catch (...) {}
        }
        abort(why);
        if (originated)
            std::fprintf(stderr, "pair failure: rank %u reason %s\n", failure.rank, pair::failure_name(failure.reason));
    }
    // A recorded abort closes admission even if the diagnostic cannot
    // attribute its reason to a specific rank.
    [[nodiscard]] bool failure_recorded() const noexcept {
        return failure_.load(std::memory_order_acquire) != 0;
    }
    [[nodiscard]] std::optional<pair::Failure> pair_failure() const noexcept {
        return pair::decode_failure(failure_.load(std::memory_order_acquire));
    }
    void note_peer_response() noexcept {
        last_peer_response_.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
    }
    [[nodiscard]] bool peer_recently_responsive() const noexcept {
        using Clock = std::chrono::steady_clock;
        const auto observed = last_peer_response_.load(std::memory_order_relaxed);
        return observed != 0 && Clock::now() - Clock::time_point(Clock::duration(observed)) <= std::chrono::seconds(1);
    }
    // Progress of the transfer in flight, for failure reports (per stream: bytes done / expected, last read and
    // write, last poll events). Empty when the backend keeps none.
    [[nodiscard]] virtual std::string state() const { return {}; }
    // Whether every byte a receive / exchange returns has already been checked against what the peer sent (sequence +
    // checksum per unit, lost or damaged units resent), so a consumer may use it before any later check of its own.
    // False unless the backend proves it: a layer above must then verify a payload before it publishes it.
    [[nodiscard]] virtual bool verifies_delivery() const noexcept { return false; }
    // Non-owning, valid for this transport's lifetime. Unsupported backends keep synchronous exchange.
    [[nodiscard]] virtual link::PipelinedExchange* pipelined_exchange() noexcept { return nullptr; }
    // Whether both ends of the link live in this process (dist::memory_pair: both ranks of a pair program on one node
    // and one device). A device-waited exchange (xport::Channel: a stream wait packet per received frame) is not
    // admitted on such a link: the two ranks' waits and producers share one device's queues, and the exchange is a
    // host copy, so the communicator route carries it (device_waits_admitted).
    [[nodiscard]] virtual bool in_process() const noexcept { return false; }

protected:
    bool record_failure(pair::Failure failure) noexcept {
        std::uint32_t empty = 0;
        return failure_.compare_exchange_strong(empty, pair::encode_failure(failure), std::memory_order_acq_rel);
    }
    virtual void notify_failure(pair::Failure) {}

private:
    std::atomic<std::uint32_t> failure_{0};
    std::atomic<std::chrono::steady_clock::rep> last_peer_response_{0};
};

// Bind a rank's native owner after transport setup so exceptions notify the peer before teardown.
class PairAbortOnUnwind {
public:
    PairAbortOnUnwind(Transport* transport, std::uint32_t rank) noexcept : transport_(transport), rank_(rank) {}
    PairAbortOnUnwind(const PairAbortOnUnwind&) = delete;
    PairAbortOnUnwind& operator=(const PairAbortOnUnwind&) = delete;
    ~PairAbortOnUnwind() {
        if (transport_ && std::uncaught_exceptions() > exceptions_) {
            try { transport_->abort_pair({rank_, pair::FailureReason::worker}, "pair worker failed"); } catch (...) {}
        }
    }

private:
    Transport* transport_;
    std::uint32_t rank_;
    int exceptions_ = std::uncaught_exceptions();
};

} // namespace strix::dist
