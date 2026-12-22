#pragma once

// Single-stream split all-reduce helper for overlapping USB4 GPU-direct ring
// exchanges with independent GPU compute on the SAME compute stream.
//
// Design rules (see Nano-95B TP2 overlap audit):
//   - Single compute stream ONLY: no secondary comm stream, no cross-stream events.
//   - At most one exchange in flight at a time (compatible with GpuDirectExchange).
//   - Equal-chunk splitting avoids trailing tiny chunks (e.g. 6.34 MB @ ring 1024
//     splits into 4 equal 1.59 MB chunks instead of 3x 2 MB + 1 tiny tail).
//   - Caller places start() before independent compute, advance() (= finish(prev)
//     + start(next)) at mid-compute split points, and finish() before reading RX.
//   - Validates next-exchange hint sizes and propagates direct->failure().
//
// Pure header with zero __global__ kernels and no mandatory HIP header dependency
// on host builds (unit-tested via tests/split_allreduce_host_tests.cpp).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::dist {

struct SplitChunk {
    std::size_t offset = 0;
    std::size_t bytes = 0;
};

struct SplitAllReducePlan {
    std::size_t payload_bytes = 0;
    std::size_t max_chunk = 0;
    std::size_t alignment = 1;
    std::vector<SplitChunk> chunks;

    [[nodiscard]] bool valid() const noexcept { return !chunks.empty(); }
    [[nodiscard]] std::size_t chunk_count() const noexcept { return chunks.size(); }
    [[nodiscard]] const SplitChunk& chunk(std::size_t i) const { return chunks.at(i); }
};

// Computes a contiguous partition of [0, payload_bytes) into the minimum number
// of roughly equal chunks such that every chunk has 0 < bytes <= max_chunk.
// When alignment <= max_chunk, chunk boundaries prefer multiples of `alignment`
// (any unaligned remainder byte(s) are placed in the final chunk).
[[nodiscard]] inline SplitAllReducePlan plan_equal_chunks(std::size_t payload_bytes,
                                                          std::size_t max_chunk,
                                                          std::size_t alignment = 4U) {
    SplitAllReducePlan plan;
    plan.payload_bytes = payload_bytes;
    plan.max_chunk = max_chunk;
    plan.alignment = alignment == 0U ? 1U : alignment;

    if (payload_bytes == 0U || max_chunk == 0U) {
        return plan;
    }

    if (payload_bytes <= max_chunk) {
        plan.chunks.push_back(SplitChunk{0U, payload_bytes});
        return plan;
    }

    const std::size_t eff_align = (plan.alignment <= max_chunk) ? plan.alignment : 1U;
    std::size_t n_chunks = 1U + (payload_bytes - 1U) / max_chunk;

    const std::size_t units = payload_bytes / eff_align;
    const std::size_t rem_bytes = payload_bytes % eff_align;

    // Ensure largest chunk (including any trailing unaligned remainder) fits in max_chunk.
    bool separate_rem = false;
    while (true) {
        const std::size_t base_units = units / n_chunks;
        const std::size_t extra_units = units % n_chunks;
        const std::size_t max_aligned = (base_units + (extra_units > 0U ? 1U : 0U)) * eff_align;
        const std::size_t last_bytes =
            (base_units + ((n_chunks - 1U) < extra_units ? 1U : 0U)) * eff_align + rem_bytes;
        if (base_units > 0U && max_aligned <= max_chunk && last_bytes <= max_chunk) {
            separate_rem = false;
            break;
        }
        // If merging rem_bytes onto the last aligned chunk overflows max_chunk (or n_chunks > units),
        // try placing rem_bytes in its own final chunk so all non-final boundaries stay aligned.
        if (rem_bytes > 0U && n_chunks >= 2U) {
            const std::size_t aligned_chunks = n_chunks - 1U;
            const std::size_t sep_base = units / aligned_chunks;
            const std::size_t sep_extra = units % aligned_chunks;
            const std::size_t sep_max = (sep_base + (sep_extra > 0U ? 1U : 0U)) * eff_align;
            if (sep_base > 0U && sep_max <= max_chunk && rem_bytes <= max_chunk) {
                separate_rem = true;
                break;
            }
        }
        ++n_chunks;
        if (n_chunks > payload_bytes) {
            // Unreachable for valid max_chunk >= 1, guard against infinite loops.
            return SplitAllReducePlan{};
        }
    }

    plan.chunks.reserve(n_chunks);
    std::size_t offset = 0U;
    if (separate_rem) {
        const std::size_t aligned_chunks = n_chunks - 1U;
        const std::size_t base_units = units / aligned_chunks;
        const std::size_t extra_units = units % aligned_chunks;
        for (std::size_t i = 0U; i < aligned_chunks; ++i) {
            const std::size_t len = (base_units + (i < extra_units ? 1U : 0U)) * eff_align;
            plan.chunks.push_back(SplitChunk{offset, len});
            offset += len;
        }
        plan.chunks.push_back(SplitChunk{offset, rem_bytes});
    } else {
        const std::size_t base_units = units / n_chunks;
        const std::size_t extra_units = units % n_chunks;
        for (std::size_t i = 0U; i < n_chunks; ++i) {
            std::size_t len = (base_units + (i < extra_units ? 1U : 0U)) * eff_align;
            if (i + 1U == n_chunks) {
                len += rem_bytes;
            }
            plan.chunks.push_back(SplitChunk{offset, len});
            offset += len;
        }
    }
    return plan;
}

// Validates and normalizes the next-exchange size hint passed to expect_next().
// Returns 0 when no hint should be sent (next_payload_bytes == 0).
// Throws std::invalid_argument if max_chunk == 0 while next_payload_bytes > 0.
[[nodiscard]] inline std::size_t validate_next_ep_hint(std::size_t next_payload_bytes,
                                                       std::size_t max_chunk,
                                                       bool next_is_equal_split = false,
                                                       std::size_t alignment = 4U) {
    if (next_payload_bytes == 0U) {
        return 0U;
    }
    if (max_chunk == 0U) {
        throw std::invalid_argument("split_allreduce: max_chunk must be non-zero for next_ep_bytes hint");
    }
    if (next_payload_bytes <= max_chunk) {
        return next_payload_bytes;
    }
    if (next_is_equal_split) {
        const auto next_plan = plan_equal_chunks(next_payload_bytes, max_chunk, alignment);
        return next_plan.valid() ? next_plan.chunk(0U).bytes : max_chunk;
    }
    return max_chunk;
}

// Computes the usable max chunk size from a DeviceExchange capacity(), matching
// the 4 KiB floor alignment used by the USB4 ring transport.
[[nodiscard]] inline std::size_t ring_max_chunk_bytes(std::size_t capacity) noexcept {
    return (capacity >= 4096U) ? (capacity & ~std::size_t{4095U}) : capacity;
}

enum class SplitAllReduceState : unsigned char {
    idle,
    in_flight,
    done,
    failed,
};

// Single-stream split all-reduce driver.
//
// `DirectT` must provide:
//   - void expect_next(std::size_t bytes, unsigned rings)
//   - void start(StreamT stream, const void* local, std::size_t bytes, const IdentityT& identity)
//   - void finish(StreamT stream, void* remote)
//   - bool signal_cancel(const char* reason) noexcept  (false: unsupported, nothing signalled)
//   - std::string failure() const
//
// `IdentityFn` is called as `identity_fn()` for each chunk to assign sequential
// ExchangeIdentity request IDs.
template <class DirectT, class StreamT, class IdentityFn>
class SplitAllReduce {
public:
    SplitAllReduce(DirectT* direct,
                   StreamT stream,
                   const std::byte* tx_bytes,
                   std::byte* rx_bytes,
                   SplitAllReducePlan plan,
                   std::size_t next_ep_bytes,
                   IdentityFn identity_fn,
                   bool next_is_equal_split = false)
        : direct_(direct),
          stream_(stream),
          tx_(tx_bytes),
          rx_(rx_bytes),
          plan_(std::move(plan)),
          next_hint_bytes_(validate_next_ep_hint(next_ep_bytes,
                                                   plan_.max_chunk,
                                                   next_is_equal_split,
                                                   plan_.alignment)),
          identity_fn_(std::move(identity_fn)) {
        if (!direct_) {
            throw std::invalid_argument("split_allreduce: direct exchange is null");
        }
        if (!plan_.valid()) {
            throw std::invalid_argument("split_allreduce: empty/invalid split plan");
        }
        if (!tx_ || !rx_) {
            throw std::invalid_argument("split_allreduce: tx/rx buffer is null");
        }
    }

    SplitAllReduce(const SplitAllReduce&) = delete;
    SplitAllReduce& operator=(const SplitAllReduce&) = delete;

    SplitAllReduce(SplitAllReduce&& other) noexcept
        : direct_(std::exchange(other.direct_, nullptr)),
          stream_(other.stream_),
          tx_(other.tx_),
          rx_(other.rx_),
          plan_(std::move(other.plan_)),
          next_hint_bytes_(other.next_hint_bytes_),
          identity_fn_(std::move(other.identity_fn_)),
          idx_(other.idx_),
          state_(std::exchange(other.state_, SplitAllReduceState::done)) {}

    SplitAllReduce& operator=(SplitAllReduce&& other) noexcept {
        if (this != &other) {
            abandon_if_in_flight();
            direct_ = std::exchange(other.direct_, nullptr);
            stream_ = other.stream_;
            tx_ = other.tx_;
            rx_ = other.rx_;
            plan_ = std::move(other.plan_);
            next_hint_bytes_ = other.next_hint_bytes_;
            identity_fn_ = std::move(other.identity_fn_);
            idx_ = other.idx_;
            state_ = std::exchange(other.state_, SplitAllReduceState::done);
        }
        return *this;
    }

    ~SplitAllReduce() noexcept { abandon_if_in_flight(); }

    // Starts chunk 0 on the compute stream.
    void start() {
        if (state_ != SplitAllReduceState::idle) {
            throw std::logic_error("split_allreduce: start() called outside idle state");
        }
        idx_ = 0U;
        try {
            post_hint_for_current();
            const auto& c = plan_.chunk(idx_);
            direct_->start(stream_, tx_ + c.offset, c.bytes, identity_fn_());
            state_ = SplitAllReduceState::in_flight;
        } catch (...) {
            state_ = SplitAllReduceState::failed;
            throw;
        }
    }

    // Finishes the in-flight chunk, checks direct->failure(), and starts the next chunk.
    // Returns true if further chunks remain after the newly started chunk.
    bool advance() {
        if (state_ != SplitAllReduceState::in_flight) {
            throw std::logic_error("split_allreduce: advance() called outside in_flight state");
        }
        if (idx_ + 1U >= plan_.chunk_count()) {
            throw std::logic_error("split_allreduce: advance() called on final chunk");
        }
        finish_current();
        ++idx_;
        try {
            post_hint_for_current();
            const auto& c = plan_.chunk(idx_);
            direct_->start(stream_, tx_ + c.offset, c.bytes, identity_fn_());
            return has_more();
        } catch (...) {
            state_ = SplitAllReduceState::failed;
            throw;
        }
    }

    // Finishes the final in-flight chunk and checks direct->failure().
    void finish() {
        if (state_ != SplitAllReduceState::in_flight) {
            throw std::logic_error("split_allreduce: finish() called outside in_flight state");
        }
        if (idx_ + 1U != plan_.chunk_count()) {
            throw std::logic_error("split_allreduce: finish() called with chunks still unstarted");
        }
        finish_current();
        state_ = SplitAllReduceState::done;
    }

    [[nodiscard]] bool has_more() const noexcept {
        return state_ == SplitAllReduceState::in_flight && (idx_ + 1U) < plan_.chunk_count();
    }
    [[nodiscard]] bool is_done() const noexcept { return state_ == SplitAllReduceState::done; }
    [[nodiscard]] std::size_t current_chunk() const noexcept { return idx_; }
    [[nodiscard]] std::size_t chunk_count() const noexcept { return plan_.chunk_count(); }
    [[nodiscard]] std::size_t next_hint_bytes() const noexcept { return next_hint_bytes_; }
    [[nodiscard]] SplitAllReduceState state() const noexcept { return state_; }

private:
    void abandon_if_in_flight() noexcept {
        if (direct_ != nullptr && state_ == SplitAllReduceState::in_flight) {
            try {
                (void)direct_->signal_cancel("split all-reduce abandoned");
            } catch (...) {
            }
            state_ = SplitAllReduceState::failed;
        }
    }

    void post_hint_for_current() {
        if (idx_ + 1U < plan_.chunk_count()) {
            direct_->expect_next(plan_.chunk(idx_ + 1U).bytes, 0U);
        } else if (next_hint_bytes_ > 0U) {
            direct_->expect_next(next_hint_bytes_, 0U);
        }
    }

    void finish_current() {
        const auto& c = plan_.chunk(idx_);
        try {
            direct_->finish(stream_, rx_ + c.offset);
            const std::string err = direct_->failure();
            if (!err.empty()) {
                state_ = SplitAllReduceState::failed;
                throw std::runtime_error("split_allreduce: " + err);
            }
        } catch (...) {
            state_ = SplitAllReduceState::failed;
            throw;
        }
    }

    DirectT* direct_;
    StreamT stream_;
    const std::byte* tx_;
    std::byte* rx_;
    SplitAllReducePlan plan_;
    std::size_t next_hint_bytes_;
    IdentityFn identity_fn_;
    std::size_t idx_ = 0U;
    SplitAllReduceState state_ = SplitAllReduceState::idle;
};

template <class DirectT, class StreamT, class IdentityFn>
[[nodiscard]] SplitAllReduce<DirectT, StreamT, IdentityFn> make_split_allreduce(
    DirectT* direct,
    StreamT stream,
    const std::byte* tx_bytes,
    std::byte* rx_bytes,
    std::size_t payload_bytes,
    std::size_t max_chunk,
    std::size_t next_ep_bytes,
    IdentityFn identity_fn,
    bool next_is_equal_split = false,
    std::size_t alignment = 4U) {
    return SplitAllReduce<DirectT, StreamT, IdentityFn>(
        direct,
        stream,
        tx_bytes,
        rx_bytes,
        plan_equal_chunks(payload_bytes, max_chunk, alignment),
        next_ep_bytes,
        std::move(identity_fn),
        next_is_equal_split);
}

}  // namespace strix::dist
