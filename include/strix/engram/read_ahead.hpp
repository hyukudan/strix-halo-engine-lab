#pragma once

// Read-ahead of Engram rows whose token ids are known before the layer that needs them (a prompt window, the next
// window of the same prompt). One worker thread reads the submitted blocks through a RowReader, in submission order,
// into buffers it owns. The consumer waits per block. A block's bytes are what RowReader::read returns for the same
// requests, so moving a read ahead changes no bit. Vendor-free: the caller copies the bytes to its device.
//
// Bounded by the caller: a block's buffer lives from submit() until release(). An I/O failure is that block's
// failure: wait() rethrows it, and the blocks after it are still read.

#include "strix/engram/async_prefetcher.hpp"
#include "strix/engram/row_reader.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strix::engram {

struct ReadAheadStats {
    std::uint64_t blocks = 0, rows = 0;
    double read_seconds = 0.0;  // worker time inside RowReader::read
    double wait_seconds = 0.0;  // consumer time blocked in wait() (the read not hidden by other work)
    std::uint64_t slab_allocs = 0;  // new slab allocations (page-aligned, uninitialized)
    std::uint64_t slab_reuses = 0;  // blocks served from recycled slab pool (zero alloc / zero-fill)
    std::uint64_t slab_pinned = 0;  // slabs successfully page-locked (or custom pinned-allocated)
    std::uint64_t ready_signals = 0;  // ReadySignal / SlabReadyCallback notifications fired
    std::uint64_t wait_calls = 0;     // total wait() calls completed
    std::uint64_t wait_blocked = 0;   // wait() calls that blocked on an in-flight block

    [[nodiscard]] double read_ms() const noexcept { return read_seconds * 1000.0; }
    [[nodiscard]] double wait_ms() const noexcept { return wait_seconds * 1000.0; }
    // Worker read time overlapped with host/GPU work outside wait() (clamped to [0, read_seconds]).
    [[nodiscard]] double hidden_seconds() const noexcept {
        return read_seconds > wait_seconds ? (read_seconds - wait_seconds) : 0.0;
    }
    [[nodiscard]] double hidden_ms() const noexcept { return hidden_seconds() * 1000.0; }
    // Exposed wait delta between two snapshots (e.g. per-prompt or per-window cold wait attribution).
    [[nodiscard]] ReadAheadStats delta_since(const ReadAheadStats& before) const noexcept {
        ReadAheadStats d{};
        d.blocks = blocks >= before.blocks ? (blocks - before.blocks) : 0ULL;
        d.rows = rows >= before.rows ? (rows - before.rows) : 0ULL;
        d.read_seconds = read_seconds >= before.read_seconds ? (read_seconds - before.read_seconds) : 0.0;
        d.wait_seconds = wait_seconds >= before.wait_seconds ? (wait_seconds - before.wait_seconds) : 0.0;
        d.slab_allocs = slab_allocs >= before.slab_allocs ? (slab_allocs - before.slab_allocs) : 0ULL;
        d.slab_reuses = slab_reuses >= before.slab_reuses ? (slab_reuses - before.slab_reuses) : 0ULL;
        d.slab_pinned = slab_pinned >= before.slab_pinned ? (slab_pinned - before.slab_pinned) : 0ULL;
        d.ready_signals = ready_signals >= before.ready_signals ? (ready_signals - before.ready_signals) : 0ULL;
        d.wait_calls = wait_calls >= before.wait_calls ? (wait_calls - before.wait_calls) : 0ULL;
        d.wait_blocked = wait_blocked >= before.wait_blocked ? (wait_blocked - before.wait_blocked) : 0ULL;
        return d;
    }
    // Formatted key=value diagnostic line exposing cold wait_seconds alongside read overlap.
    [[nodiscard]] std::string format_report() const;
};

// Metadata passed to SlabReadyCallback when a ReadAhead block completes, fails, or is cancelled.
struct SlabReadyInfo {
    std::uint64_t ticket = 0ULL;
    std::uint32_t layer = 0U;
    std::span<const std::uint8_t> bytes{};  // pre-allocated slab span (zero-filled on error/cancel)
    std::uint64_t signal_value = 0ULL;      // value published to ReadySignal::flag (default: ticket + 1)
    bool ok = true;                         // false on read exception or teardown cancellation
    std::exception_ptr error{};             // non-null when RowReader threw
};

// Invoked on the ReadAhead worker thread once a block's bytes are populated (or zeroed on error/cancel)
// and after any ReadySignal::flag store-release. Exceptions thrown by the callback are caught and ignored.
using SlabReadyCallback = std::function<void(const SlabReadyInfo&)>;

// Optional device-visible readiness publication hook (e.g. hipStreamWaitValue64 / HipHostReady) so GPU
// callers can obtain the pre-allocated pinned slab via buffer(ticket) and enqueue stream waits without
// blocking the CPU submission thread on wait(). Guaranteed to fire in strict submission order for every
// returned ticket — including on read failure (after zeroing the slab) and teardown cancellation.
struct ReadySignal {
    std::uint64_t* flag = nullptr;  // coherent host/device word released via atomic_ref::store(..., release)
    std::uint64_t value = 0ULL;     // value to store; 0 => monotonic (ticket + 1)
    SlabReadyCallback on_ready{};   // optional callback invoked after `flag` publication

    [[nodiscard]] bool active() const noexcept { return flag != nullptr || static_cast<bool>(on_ready); }

    [[nodiscard]] static ReadySignal host_flag(std::uint64_t* word, std::uint64_t ready_value = 0ULL) noexcept {
        return ReadySignal{word, ready_value, {}};
    }
    [[nodiscard]] static ReadySignal callback(SlabReadyCallback cb) noexcept {
        return ReadySignal{nullptr, 0ULL, std::move(cb)};
    }
};

class ReadAhead {
public:
    // Optional custom backing allocator for GPU/runtime-pinned host slabs (e.g. cudaHostAlloc/hipHostMalloc).
    // When unset, ReadAhead uses a reusable page-aligned host slab pool with best-effort OS page-locking
    // (VirtualLock/mlock) so repeated Engram layers avoid per-layer 6+ MiB pageable allocations & zero-fills.
    struct SlabAllocator {
        std::function<void*(std::size_t)> allocate;
        std::function<void(void*, std::size_t)> deallocate;
    };

    explicit ReadAhead(RowReader& reader, SlabAllocator allocator = {}, SlabReadyCallback on_ready = {});
    ~ReadAhead();  // cancels unstarted queued blocks, drains any in-flight read, fires unfired signals, then joins
    ReadAhead(const ReadAhead&) = delete;
    ReadAhead& operator=(const ReadAhead&) = delete;

    // Queues one block for `layer` (defaults to 0U when unknown) and pre-acquires its pinned slab so GPU
    // callers can immediately inspect buffer(ticket) / ready_value(ticket) without blocking on wait().
    // Returns its ticket (increasing from 0).
    std::uint64_t submit(std::vector<RowRequest> requests, std::uint32_t layer = 0U, ReadySignal signal = {});
    // Non-blocking view of the ticket's pre-allocated slab (valid until release(ticket)). Callers must
    // synchronize via ReadySignal (e.g. hipStreamWaitValue64) or wait(ticket) before reading the bytes.
    // Throws std::out_of_range for an unknown or released ticket.
    [[nodiscard]] std::span<const std::uint8_t> buffer(std::uint64_t ticket) const;
    // Value that will be (or was) published to ReadySignal::flag / SlabReadyInfo::signal_value for `ticket`.
    [[nodiscard]] std::uint64_t ready_value(std::uint64_t ticket) const;
    [[nodiscard]] bool is_ticket_ready(std::uint64_t ticket) const;
    // Blocks until the ticket's rows are read. Returns requests.size() x row_bytes bytes (request i at i x row_bytes),
    // valid until release(ticket). Rethrows the block's read error. Throws std::out_of_range for an unknown or
    // released ticket.
    std::span<const std::uint8_t> wait(std::uint64_t ticket);
    void release(std::uint64_t ticket);
    // Tickets submitted and not yet released.
    [[nodiscard]] std::size_t held() const;
    [[nodiscard]] ReadAheadStats stats() const;
    [[nodiscard]] ReadAheadStats stats_since(const ReadAheadStats& baseline) const;
    [[nodiscard]] double wait_seconds() const noexcept;
    [[nodiscard]] std::string format_wait_report() const;
    [[nodiscard]] bool is_layer_ready(std::uint32_t layer) const noexcept;
    [[nodiscard]] AsyncPrefetcherStats prefetcher_stats() const noexcept;

private:
    static constexpr std::size_t kQueueDepth = 256U;
    static constexpr std::size_t kPageBytes = 4096U;
    static constexpr std::size_t kMaxPooledSlabs = 16U;
    static constexpr std::size_t kMaxPooledBytes = 128ULL << 20U;
    static constexpr std::size_t kMaxPinnedPoolBytes = 128ULL << 20U;

    struct Slab {
        std::uint8_t* data = nullptr;
        std::size_t capacity = 0U;
        bool page_locked = false;
        bool custom_alloc = false;
    };

    struct Block {
        std::vector<RowRequest> requests;
        Slab slab{};
        std::size_t size = 0U;
        std::uint32_t layer = 0U;
        ReadySignal signal{};
        std::uint64_t signal_value = 0ULL;
        std::exception_ptr error;
        bool done = false;
        bool signal_fired = false;
    };

    Slab acquire_slab(std::size_t need_bytes);
    void recycle_slab(Slab slab) noexcept;
    void free_slab(Slab& slab) noexcept;
    bool fire_ready_signal(std::uint64_t ticket, std::uint32_t layer, std::span<const std::uint8_t> bytes,
                           const ReadySignal& signal, std::uint64_t signal_value, bool ok,
                           std::exception_ptr error) noexcept;
    void run_block(std::uint64_t ticket);

    RowReader& reader_;
    SlabAllocator allocator_;
    SlabReadyCallback default_on_ready_;
    mutable std::mutex mutex_;
    std::condition_variable done_;
    std::map<std::uint64_t, Block> blocks_;
    std::vector<Slab> free_slabs_;
    std::size_t pooled_bytes_ = 0U;
    std::size_t pinned_bytes_ = 0U;
    std::uint64_t next_ticket_ = 0;
    ReadAheadStats stats_;
    AsyncPrefetcher prefetcher_;
};

// Holds a window's blocks until the caller's last use of their bytes. The caller
// schedules one layer at a time, or drains pending submissions for eager mode.
class WindowReadAhead {
public:
    WindowReadAhead(ReadAhead& reader, std::span<const std::uint32_t> layers,
                    std::uint32_t first, std::uint32_t last, bool stagger);
    ~WindowReadAhead();
    WindowReadAhead(const WindowReadAhead&) = delete;
    WindowReadAhead& operator=(const WindowReadAhead&) = delete;

    [[nodiscard]] bool pending() const noexcept { return next_ < ordinals_.size(); }
    [[nodiscard]] bool final_layer(std::size_t ordinal) const noexcept {
        return !ordinals_.empty() && ordinals_.back() == ordinal;
    }

    template <class Requests> void submit_next(Requests&& requests, ReadySignal signal = {}) {
        if (!pending()) return;
        const auto ordinal = ordinals_[next_];
        const auto layer = layer_ids_[next_];
        tickets_[ordinal] = reader_.submit(requests(ordinal), layer, std::move(signal));
        ++next_;
    }

    [[nodiscard]] std::uint64_t ticket(std::size_t ordinal) const;
    [[nodiscard]] std::span<const std::uint8_t> buffer(std::size_t ordinal) const;
    [[nodiscard]] std::uint64_t ready_value(std::size_t ordinal) const;
    std::span<const std::uint8_t> wait(std::size_t ordinal);
    [[nodiscard]] ReadAheadStats window_stats() const;
    [[nodiscard]] double wait_seconds() const;

private:
    ReadAhead& reader_;
    ReadAheadStats start_stats_{};
    std::vector<std::size_t> ordinals_;
    std::vector<std::uint32_t> layer_ids_;
    std::vector<std::optional<std::uint64_t>> tickets_;
    std::size_t next_ = 0;
};

} // namespace strix::engram
