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
#include <vector>

namespace strix::engram {

struct ReadAheadStats {
    std::uint64_t blocks = 0, rows = 0;
    double read_seconds = 0.0;  // worker time inside RowReader::read
    double wait_seconds = 0.0;  // consumer time blocked in wait() (the read not hidden by other work)
    std::uint64_t slab_allocs = 0;  // new slab allocations (page-aligned, uninitialized)
    std::uint64_t slab_reuses = 0;  // blocks served from recycled slab pool (zero alloc / zero-fill)
    std::uint64_t slab_pinned = 0;  // slabs successfully page-locked (or custom pinned-allocated)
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

    explicit ReadAhead(RowReader& reader, SlabAllocator allocator = {});
    ~ReadAhead();  // cancels unstarted queued blocks, drains any in-flight read, then joins
    ReadAhead(const ReadAhead&) = delete;
    ReadAhead& operator=(const ReadAhead&) = delete;

    // Queues one block for `layer` (defaults to 0U when unknown). Returns its ticket (increasing from 0).
    std::uint64_t submit(std::vector<RowRequest> requests, std::uint32_t layer = 0U);
    // Blocks until the ticket's rows are read. Returns requests.size() x row_bytes bytes (request i at i x row_bytes),
    // valid until release(ticket). Rethrows the block's read error. Throws std::out_of_range for an unknown or
    // released ticket.
    std::span<const std::uint8_t> wait(std::uint64_t ticket);
    void release(std::uint64_t ticket);
    // Tickets submitted and not yet released.
    [[nodiscard]] std::size_t held() const;
    [[nodiscard]] ReadAheadStats stats() const;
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
        std::exception_ptr error;
        bool done = false;
    };

    Slab acquire_slab(std::size_t need_bytes);
    void recycle_slab(Slab slab) noexcept;
    void free_slab(Slab& slab) noexcept;
    void run_block(std::uint64_t ticket);

    RowReader& reader_;
    SlabAllocator allocator_;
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

    template <class Requests> void submit_next(Requests&& requests) {
        if (!pending()) return;
        const auto ordinal = ordinals_[next_];
        const auto layer = layer_ids_[next_];
        tickets_[ordinal] = reader_.submit(requests(ordinal), layer);
        ++next_;
    }

    std::span<const std::uint8_t> wait(std::size_t ordinal);

private:
    ReadAhead& reader_;
    std::vector<std::size_t> ordinals_;
    std::vector<std::uint32_t> layer_ids_;
    std::vector<std::optional<std::uint64_t>> tickets_;
    std::size_t next_ = 0;
};

} // namespace strix::engram
