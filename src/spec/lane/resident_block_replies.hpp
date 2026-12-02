#pragma once

#include "core/pointwise.hpp"
#include "strix/device/runtime.hpp"
#include "strix/spec/resident_runtime.hpp"

#include <limits>
#include <memory>
#include <optional>
#include <type_traits>

namespace strix::spec {

namespace resident_block_detail {

template <class T>
class PinnedRows {
public:
    explicit PinnedRows(std::size_t count) : count_(count) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::invalid_argument("pinned draft rows exceed addressable size");
        if (count == 0U) return;
        void* address = nullptr;
#if defined(__HIPCC__)
        device::native::check(hipHostMalloc(&address, count * sizeof(T)), "allocate pinned draft rows");
#else
        device::native::check(cudaMallocHost(&address, count * sizeof(T)), "allocate pinned draft rows");
#endif
        data_ = static_cast<T*>(address);
        std::uninitialized_default_construct_n(data_, count);
    }
    ~PinnedRows() {
        if (!data_) return;
#if defined(__HIPCC__)
        (void)hipHostFree(data_);
#else
        (void)cudaFreeHost(data_);
#endif
    }
    PinnedRows(const PinnedRows&) = delete;
    PinnedRows& operator=(const PinnedRows&) = delete;

    [[nodiscard]] std::span<T> span() const noexcept { return {data_, count_}; }
    void abandon() noexcept { data_ = nullptr; count_ = 0U; }

private:
    T* data_ = nullptr;
    std::size_t count_;
};

class ReplyEvent {
public:
    ReplyEvent() {
#if defined(__HIPCC__)
        device::native::check(hipEventCreateWithFlags(&event_, hipEventDisableTiming | hipEventReleaseToSystem),
                              "create draft reply event");
#else
        device::native::check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming | cudaEventBlockingSync),
                              "create draft reply event");
#endif
    }
    ~ReplyEvent() {
#if defined(__HIPCC__)
        (void)hipEventDestroy(event_);
#else
        (void)cudaEventDestroy(event_);
#endif
    }
    ReplyEvent(const ReplyEvent&) = delete;
    ReplyEvent& operator=(const ReplyEvent&) = delete;

    void record(device::native::Stream stream) {
#if defined(__HIPCC__)
        device::native::check(hipEventRecord(event_, stream), "record draft reply");
#else
        device::native::check(cudaEventRecord(event_, stream), "record draft reply");
#endif
    }

    void wait() {
#if defined(__HIPCC__)
        device::native::check(hipEventSynchronize(event_), "wait for draft reply");
#else
        device::native::check(cudaEventSynchronize(event_), "wait for draft reply");
#endif
    }

private:
#if defined(__HIPCC__)
    hipEvent_t event_{};
#else
    cudaEvent_t event_{};
#endif
};

struct Pick {
    std::uint32_t token;
    float confidence;
    unsigned failure;
};
struct Pack {
    const std::uint32_t* tokens;
    const float* confidence;
    const unsigned* failure;
    Pick* output;
    unsigned depth, stride;
    __device__ void operator()(std::size_t i) const {
        const auto row = i % stride;
        if (row >= depth) {
            output[i] = {};
            return;
        }
        const auto pick = i / stride * depth + row;
        const auto bad = *failure;
        output[i] = bad != 0U ? Pick{0U, 0.0F, bad} : Pick{tokens[pick], confidence ? confidence[pick] : 0.0F, 0U};
    }
};

}  // namespace resident_block_detail

class ResidentBlockReplies {
    using Pick = resident_block_detail::Pick;
    using Stream = device::native::Stream;

public:
    void start(std::size_t lanes, unsigned stride) {
        start_device(lanes, stride, lanes);
        host_.resize(rows_);
        reply_ = host_;
    }

    void start_device(std::size_t lanes, unsigned stride, std::size_t capacity) {
        if (stride == 0U || lanes > capacity || capacity > std::numeric_limits<std::size_t>::max() / stride)
            throw std::invalid_argument("invalid block reply extent");
        const auto reserve = capacity * stride;
        if (!resident_ || resident_->span().size() < reserve) resident_.emplace(reserve);
        stride_ = stride;
        rows_ = lanes * stride;
        reply_ = {};
    }

    [[nodiscard]] std::span<const Pick> device_rows() const { return resident_->span().first(rows_); }

    void reserve_pinned() {
        const auto capacity = resident_->span().size();
        if (!pinned_ || pinned_->span().size() < capacity) pinned_.emplace(capacity);
        if (!event_) event_.emplace();
    }

    void enqueue_pinned_read(Stream stream) {
        const auto host = pinned_->span().first(rows_);
        device::native::copy(host.data(), resident_->data(), host.size_bytes(), device::native::device_to_host, stream);
    }

    void publish_pinned_read() { reply_ = pinned_->span().first(rows_); }

    void submit_pinned_read(Stream stream) {
        enqueue_pinned_read(stream);
        event_->record(stream);
    }

    void receive_pinned_read() {
        event_->wait();
        publish_pinned_read();
    }

    void read_pinned(Stream stream) {
        submit_pinned_read(stream);
        receive_pinned_read();
    }

    void abandon_pinned() noexcept {
        if (pinned_) pinned_->abandon();
    }

    // Physical passes reuse the same device scratch, while reply rows are
    // indexed over the whole logical round. Publish only after one readback.
    template <class Job, class Forward, class Publish>
    void collect(std::span<const Job> jobs, unsigned capacity, unsigned stride, Stream stream,
                 Forward forward, Publish publish) {
        start(jobs.size(), stride);
        for_each_resident_draft_pass(jobs, capacity, DraftPassPacking::full, forward);
        read(stream);
        for (std::size_t i = 0; i < jobs.size(); ++i) publish(i, jobs[i]);
    }

    // Every physical pass can reuse its own proposal buffers. Pack its
    // reply before the next pass overwrites them.
    void enqueue(std::size_t first, std::size_t lanes, unsigned depth, const std::uint32_t* tokens,
                 const float* confidence, const unsigned* failure, Stream stream) {
        device::native::check(core::pointwise::elements(lanes * stride_, resident_block_detail::Pack{tokens, confidence, failure,
            resident_->data() + first * stride_, depth, stride_}, stream), "pack block draft replies");
    }

    void read(Stream stream) {
        if (host_.empty()) return;
        const auto host = std::span(host_);
        device::native::copy(host.data(), resident_->data(), host.size_bytes(), device::native::device_to_host, stream);
        device::native::synchronize(stream);
    }

    [[nodiscard]] std::span<const Pick> checked_rows(std::size_t lane, unsigned depth, unsigned vocab) const {
        const auto rows = reply_.subspan(lane * stride_, depth);
        for (const auto& row : rows)
            if (row.failure != 0U || row.token >= vocab)
                throw std::runtime_error("invalid block draft reply");
        return rows;
    }

    void offer(std::size_t lane, unsigned depth, unsigned vocab, bool confidence, LaneDraftOffer& output) const {
        const auto rows = checked_rows(lane, depth, vocab);
        output.ids.clear();
        output.probability.clear();
        output.ids.reserve(depth);
        if (confidence) output.probability.reserve(depth);
        for (const auto& row : rows) {
            output.ids.push_back(row.token);
            if (confidence) output.probability.push_back(row.confidence);
        }
    }

private:
    std::optional<device::native::Buffer<Pick>> resident_;
    std::vector<Pick> host_;
    std::optional<resident_block_detail::PinnedRows<Pick>> pinned_;
    std::optional<resident_block_detail::ReplyEvent> event_;
    std::span<const Pick> reply_;
    std::size_t rows_ = 0U;
    unsigned stride_ = 0U;
};

}  // namespace strix::spec
