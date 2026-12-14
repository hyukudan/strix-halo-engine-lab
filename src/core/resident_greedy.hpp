#pragma once

#include "strix/device/runtime.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/head_argmax.hpp"
#if defined(__HIPCC__)
#include "strix/core/hip_greedy_output.hpp"
#include "strix/core/hip_greedy_top2.hpp"
#include "core/pointwise.hpp"
#else
#include "cuda/core/head_argmax.cuh"
#endif

#include <algorithm>
#include <array>
#include <memory>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace strix::core {

// Optional single-row read for a scored head. Reserve before graph capture,
// retain the same addresses for replay, and read only after the forward fence.
// Ordinary ResidentGreedy instances need no runner-up storage or extra launch.
class ResidentGreedyTop2 {
    using Reply = head_argmax::CompactPick2;
    struct FreePinned {
        void operator()(Reply* p) const noexcept {
#if defined(__HIPCC__)
            (void)hipHostFree(p);
#else
            (void)cudaFreeHost(p);
#endif
        }
    };

public:
    explicit ResidentGreedyTop2(unsigned vocabulary)
        : vocabulary_(vocabulary), partials_(partial_count(vocabulary)) {
        void* host{};
        void* mapped{};
#if defined(__HIPCC__)
        device::native::check(hipHostMalloc(&host, sizeof(Reply), hipHostMallocMapped | hipHostMallocCoherent),
                              "allocate resident HIP top2 reply");
        reply_.reset(static_cast<Reply*>(host));
        device::native::check(hipHostGetDevicePointer(&mapped, host, 0U), "map resident HIP top2 reply");
#else
        device::native::check(cudaHostAlloc(&host, sizeof(Reply), cudaHostAllocMapped),
                              "allocate resident CUDA top2 reply");
        reply_.reset(static_cast<Reply*>(host));
        device::native::check(cudaHostGetDevicePointer(&mapped, host, 0U), "map resident CUDA top2 reply");
#endif
        device_reply_ = static_cast<Reply*>(mapped);
    }

    // Called outside capture on every step, including replays. A missing
    // producer must never leave the previous step's winner admissible.
    void begin_read() { *reply_ = head_argmax::compact_pick2({}); }

    void enqueue(std::span<const float> logits, device::native::Stream stream) {
        if (logits.size() != vocabulary_) throw std::invalid_argument("invalid resident top2 logits shape");
#if defined(__HIPCC__)
        enqueue_hip_greedy_top2(logits, partials_.span(), device_reply_, stream);
#else
        namespace argmax = cuda::core::head_argmax;
        const argmax::View view{logits.data(), vocabulary_, vocabulary_, 1U, 0U, partial_count(vocabulary_)};
        const argmax::EmitCompactPick2 emit{device_reply_};
        const auto status = serve::resident_tail_overlap_enabled()
            ? argmax::pick2_rows<argmax::Launch::resident>(view, partials_.data(), emit, stream)
            : argmax::pick2_rows(view, partials_.data(), emit, stream);
        device::native::check(status, "enqueue resident CUDA top2 pick");
#endif
    }

    [[nodiscard]] Reply read() const { return *reply_; }

private:
    static unsigned partial_count(unsigned vocabulary) {
        if (!vocabulary) throw std::invalid_argument("invalid resident top2 vocabulary");
#if defined(__HIPCC__)
        return (vocabulary - 1U) / hip_greedy_rows_partial_logits + 1U;
#else
        return head_argmax::default_chunks(vocabulary);
#endif
    }

    unsigned vocabulary_;
    device::native::Buffer<head_argmax::Pick2> partials_;
    std::unique_ptr<Reply, FreePinned> reply_;
    Reply* device_reply_ = nullptr;
};

#if defined(__HIPCC__)

__host__ __device__ inline std::uint32_t greedy_reply_token(const HipGreedyRowsReply& reply) {
    return reply.status != 0U ? head_argmax::kNone : reply.token;
}

struct StoreGreedyReplyToken {
    const HipGreedyRowsReply* reply;
    std::uint32_t* result;
    __device__ void operator()(std::size_t row) const { result[row] = greedy_reply_token(reply[row]); }
};

// Greedy over a contiguous logits matrix in one stream. The shared selector
// reduces logits in bounded launch groups. A direct producer can write the
// whole contiguous reply buffer in one launch. Read the replies after the
// stream completes.
class ResidentGreedy {
    struct FreePinned {
        void operator()(HipGreedyRowsReply* p) const noexcept { (void)hipHostFree(p); }
    };
public:
    explicit ResidentGreedy(unsigned capacity, unsigned vocabulary)
        : capacity_(capacity), vocabulary_(vocabulary), partials_(static_cast<std::size_t>(
              hip_greedy_rows_scratch_bytes(std::min(capacity, hip_greedy_rows_max), vocabulary_))) {
        if (!capacity || !vocabulary) throw std::invalid_argument("invalid resident greedy capacity");
        void* address{};
        device::native::check(hipHostMalloc(&address, std::size_t{capacity} * sizeof(HipGreedyRowsReply),
            hipHostMallocMapped | hipHostMallocCoherent), "allocate resident HIP greedy replies");
        replies_.reset(static_cast<HipGreedyRowsReply*>(address));
        void* mapped{};
        device::native::check(hipHostGetDevicePointer(&mapped, address, 0U), "map resident HIP greedy replies");
        device_replies_ = static_cast<HipGreedyRowsReply*>(mapped);
    }

    void enqueue(std::span<const float> logits, device::native::Stream stream, bool readback = true) {
        submitted_rows_ = 0;
        const auto rows = logits.size() / vocabulary_;
        if (!rows || rows > capacity_ || logits.size() % vocabulary_ != 0)
            throw std::invalid_argument("invalid resident HIP greedy logits shape");
        enqueue_rows(logits, static_cast<unsigned>(rows), vocabulary_, stream, readback);
    }

    // Rows start every row_stride floats (row_stride >= vocabulary), e.g. a padded pitch that keeps each
    // row 16-byte aligned for the dense head that writes it. Picks equal those of the contiguous rows.
    void enqueue_rows(std::span<const float> logits, unsigned rows, std::size_t row_stride,
                      device::native::Stream stream, bool readback = true) {
        submitted_rows_ = 0;
        if (rows > capacity_ || !::strix::head_argmax::strided_rows_fit(logits.size(), rows, row_stride, vocabulary_))
            throw std::invalid_argument("invalid resident HIP greedy logits shape");
        const ExecutionBufferAddress scratch{{}, reinterpret_cast<std::uintptr_t>(partials_.data()),
                                             partials_.span().size_bytes(), 0U};
        const auto row_bytes = std::size_t{vocabulary_} * sizeof(float);
        std::array<ExecutionBufferAddress, hip_greedy_rows_max> addresses{};
        for (std::size_t base = 0; base < rows; base += addresses.size()) {
            const auto count = std::min(addresses.size(), rows - base);
            for (std::size_t i = 0; i < count; ++i) {
                const auto* row = logits.data() + (base + i) * row_stride;
                addresses[i] = {{}, reinterpret_cast<std::uintptr_t>(row), row_bytes, 0U};
            }
            enqueue_hip_greedy_rows_device(std::span(addresses).first(count), vocabulary_, scratch,
                                           native_replies(readback) + base, stream);
        }
        submitted_rows_ = rows;
        readback_ = readback;
    }
    void export_device_tokens(unsigned rows, std::uint32_t* tokens, device::native::Stream stream) const {
        for (unsigned base = 0U; base < rows; base += hip_greedy_rows_max) {
            const auto count = std::min(rows - base, hip_greedy_rows_max);
            device::native::check(pointwise::elements(count, StoreGreedyReplyToken{device_replies_ + base, tokens + base}, stream),
                                  "export resident HIP greedy tokens");
        }
    }

    static constexpr unsigned max_device_pick_rows = exec::kCohortTableMaxRows;
    struct DevicePicks {
        const HipGreedyRowsReply* replies;
        __device__ std::uint32_t operator()(unsigned row) const { return greedy_reply_token(replies[row]); }
    };
    void reserve_device_only() {
        if (!resident_replies_)
            resident_replies_ = std::make_unique<device::native::Buffer<HipGreedyRowsReply>>(capacity_);
    }

    [[nodiscard]] DevicePicks device_picks(bool readback) const { return {native_replies(readback)}; }
    [[nodiscard]] DevicePicks device_picks() const { return device_picks(readback_); }

    // Row 0 picked by another device producer that writes the same token and status as enqueue over the full row
    // (e.g. the EXACT screened head, core/hip_screened_head.hpp): `produce` enqueues it on the stream with the
    // device-visible reply of row 0; token(0) then reads it after the same stream fence.
    template <class Producer>
    void enqueue_produced(Producer&& produce, bool readback = true) {
        submitted_rows_ = 0;
        produce_checked(std::forward<Producer>(produce), native_replies(readback), "enqueue produced HIP greedy reply");
        submitted_rows_ = 1;
        readback_ = readback;
    }
    // Rows 0..rows-1 picked by one device producer (e.g. the lanes form of the EXACT screened head): `produce`
    // enqueues them with the device-visible reply buffer, row r at replies[r].
    // The producer supplies its own launch width limit.
    template <class Producer>
    void enqueue_produced_rows(unsigned rows, Producer&& produce, bool readback = true) {
        submitted_rows_ = 0;
        if (rows == 0U || rows > capacity_)
            throw std::invalid_argument("invalid resident HIP greedy produced rows");
        produce_checked(std::forward<Producer>(produce), native_replies(readback), "enqueue produced HIP greedy replies");
        submitted_rows_ = rows;
        readback_ = readback;
    }

    // A producer may return its launch status (cudaError_t / hipError_t): a rejected launch must not publish the
    // reply of an earlier submission, so the status is checked (throws) before the row is marked submitted.
    template <class Producer, class Target>
    static void produce_checked(Producer&& produce, Target target, const char* operation) {
        if constexpr (std::is_void_v<std::invoke_result_t<Producer&&, Target>>)
            std::forward<Producer>(produce)(target);
        else
            device::native::check(std::forward<Producer>(produce)(target), operation);
    }

    [[nodiscard]] unsigned token(std::size_t row = 0) const {
        if (row >= submitted_rows_) throw std::out_of_range("invalid resident HIP greedy reply row");
        return greedy_reply_token(replies_.get()[row]);
    }

    void replayed(unsigned rows) {
        if (rows == 0U || rows > capacity_) throw std::invalid_argument("invalid resident HIP greedy replay rows");
        submitted_rows_ = rows;
        readback_ = true;
    }

private:
    [[nodiscard]] HipGreedyRowsReply* native_replies(bool readback) const {
        if (readback) return device_replies_;
        if (!resident_replies_) throw std::logic_error("HIP greedy device reply not reserved");
        return resident_replies_->data();
    }

    unsigned capacity_, vocabulary_;
    std::size_t submitted_rows_ = 0;
    bool readback_ = true;
    device::native::Buffer<std::uint8_t> partials_;
    std::unique_ptr<HipGreedyRowsReply, FreePinned> replies_;
    HipGreedyRowsReply* device_replies_ = nullptr;
    std::unique_ptr<device::native::Buffer<HipGreedyRowsReply>> resident_replies_;
};


#else

// The caller reads the pinned index rows after the same stream fence as the
// forward status. The native CUDA picker supplies first-max and finite checks.
class ResidentGreedy {
    struct FreePinned {
        void operator()(std::uint32_t* p) const noexcept { (void)cudaFreeHost(p); }
    };

public:
    explicit ResidentGreedy(unsigned capacity, unsigned vocabulary)
        : capacity_(capacity), vocabulary_(vocabulary), chunks_(head_argmax::default_chunks(vocabulary)),
          partials_(std::size_t{capacity} * chunks_), device_tokens_(capacity) {
        if (!capacity || !vocabulary) throw std::invalid_argument("invalid resident greedy capacity");
        void* address{};
        device::native::check(cudaMallocHost(&address, std::size_t{capacity} * sizeof(std::uint32_t)),
                              "allocate resident CUDA greedy replies");
        replies_.reset(static_cast<std::uint32_t*>(address));
    }

    void enqueue(std::span<const float> logits, device::native::Stream stream, bool readback = true) {
        submitted_rows_ = 0;
        const auto rows = logits.size() / vocabulary_;
        if (!rows || rows > capacity_ || logits.size() % vocabulary_ != 0)
            throw std::invalid_argument("invalid resident CUDA greedy logits shape");
        enqueue_rows(logits, static_cast<unsigned>(rows), vocabulary_, stream, readback);
    }

    // Rows start every row_stride floats (row_stride >= vocabulary), e.g. a padded pitch that keeps each
    // row 16-byte aligned for the dense head that writes it. Picks equal those of the contiguous rows.
    void enqueue_rows(std::span<const float> logits, unsigned rows, std::size_t row_stride,
                      device::native::Stream stream, bool readback = true) {
        namespace argmax = cuda::core::head_argmax;
        submitted_rows_ = 0;
        if (rows > capacity_ || !::strix::head_argmax::strided_rows_fit(logits.size(), rows, row_stride, vocabulary_))
            throw std::invalid_argument("invalid resident CUDA greedy logits shape");
        const argmax::View view{logits.data(), row_stride, vocabulary_, rows, 0U, chunks_, partials_.data()};
        const argmax::EmitIndexOrNone emit{device_tokens_.data()};
        const auto status = serve::resident_tail_overlap_enabled()
            ? argmax::pick_rows<argmax::Launch::resident>(view, emit, stream)
            : argmax::pick_rows(view, emit, stream);
        device::native::check(status, "enqueue resident CUDA greedy pick");
        if (readback) device::native::copy(replies_.get(), device_tokens_.data(), rows * sizeof(std::uint32_t),
                                          device::native::device_to_host, stream);
        submitted_rows_ = rows;
    }

    // Row 0 picked by another device producer that writes the same index-or-none word as enqueue over the full row
    // (e.g. the EXACT screened head, cuda/core/head_screened.cuh): `produce` enqueues it on the stream into the device
    // token of row 0; the pinned reply copy follows on the same stream and token(0) reads it after the stream fence.
    template <class Producer>
    void enqueue_produced(Producer&& produce, device::native::Stream stream, bool readback = true) {
        submitted_rows_ = 0;
        produce_checked(std::forward<Producer>(produce), device_tokens_.data(), "enqueue produced CUDA greedy pick");
        if (readback) device::native::copy(replies_.get(), device_tokens_.data(), sizeof(std::uint32_t),
                             device::native::device_to_host, stream);
        submitted_rows_ = 1;
    }

    // Rows 0..rows-1 picked by another device producer that writes the index-or-none word of row r at device_tokens[r]
    // (e.g. the lanes form of the EXACT screened head); one pinned reply copy follows on the same stream and token(r)
    // reads row r after the stream fence.
    template <class Producer>
    void enqueue_produced_rows(unsigned rows, Producer&& produce, device::native::Stream stream, bool readback = true) {
        submitted_rows_ = 0;
        if (!rows || rows > capacity_) throw std::invalid_argument("invalid resident CUDA greedy produced rows");
        produce_checked(std::forward<Producer>(produce), device_tokens_.data(), "enqueue produced CUDA greedy rows");
        if (readback) device::native::copy(replies_.get(), device_tokens_.data(), rows * sizeof(std::uint32_t),
                             device::native::device_to_host, stream);
        submitted_rows_ = rows;
    }

    // A producer may return its launch status (cudaError_t / hipError_t): a rejected launch must not publish the
    // reply of an earlier submission, so the status is checked (throws) before the row is marked submitted.
    template <class Producer, class Target>
    static void produce_checked(Producer&& produce, Target target, const char* operation) {
        if constexpr (std::is_void_v<std::invoke_result_t<Producer&&, Target>>)
            std::forward<Producer>(produce)(target);
        else
            device::native::check(std::forward<Producer>(produce)(target), operation);
    }

    [[nodiscard]] unsigned token(std::size_t row = 0) const {
        if (row >= submitted_rows_) throw std::out_of_range("invalid resident CUDA greedy reply row");
        return replies_.get()[row];
    }

    // A captured program replayed the producer and the pinned reply copy of `rows` rows (the host enqueue ran only at
    // capture): publish those rows for token(). The caller replays only a program captured with this object's enqueue.
    void replayed(unsigned rows) {
        if (!rows || rows > capacity_) throw std::invalid_argument("invalid resident CUDA greedy replayed rows");
        submitted_rows_ = rows;
    }

    // Raw buffers for the optional CUDA step-program route (row 0).
    [[nodiscard]] auto* step_program_partials() noexcept { return partials_.data(); }
    [[nodiscard]] auto* step_program_device_token() noexcept { return device_tokens_.data(); }
    [[nodiscard]] auto* step_program_reply() noexcept { return replies_.get(); }

    static constexpr unsigned max_device_pick_rows = exec::kCohortTableMaxRows;
    struct DevicePicks {
        const std::uint32_t* tokens;
        __device__ std::uint32_t operator()(unsigned row) const { return tokens[row]; }
    };
    void reserve_device_only() const noexcept {}
    [[nodiscard]] DevicePicks device_picks(bool = true) const { return {device_tokens_.data()}; }

private:
    unsigned capacity_, vocabulary_, chunks_;
    std::size_t submitted_rows_ = 0;
    device::native::Buffer<head_argmax::Pick> partials_;
    device::native::Buffer<std::uint32_t> device_tokens_;
    std::unique_ptr<std::uint32_t, FreePinned> replies_;
};

#endif

} // namespace strix::core
