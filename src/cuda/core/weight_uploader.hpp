#pragma once

#include "strix/device/runtime.hpp"
#include "core/weight_load_queue.hpp"

#include <algorithm>
#include <deque>
#include <mutex>

namespace strix::cuda::core {

// The shared queue can fill staging and submit the next ticket while the copy
// engine is busy. A ticket's event protects its staging until all its copies finish.
class WeightUploader final : public strix::core::WeightUploader {
    struct ReadyEvent {
        Token token = 0;
        unsigned waiters = 0;
        cudaEvent_t event = nullptr;
    };

public:
    explicit WeightUploader(bool pipelined = strix::core::startup_upload_pipeline_enabled())
        : pipelined_(pipelined) {}

    ~WeightUploader() override {
        if (events_.empty()) return;
        (void)cudaSetDevice(device_);
        if (std::ranges::any_of(events_, [](const auto& entry) { return entry.token != 0; }))
            (void)cudaStreamSynchronize(stream_.get());
        for (const auto& entry : events_) (void)cudaEventDestroy(entry.event);
    }

    std::uint8_t* allocate(std::uint64_t bytes) override {
        void* result = nullptr;
        namespace api = strix::device::native;
        api::select(device_);
        api::check(cudaHostAlloc(&result, static_cast<std::size_t>(bytes), cudaHostAllocPortable),
                   "allocate weight upload staging");
        return static_cast<std::uint8_t*>(result);
    }
    void release(std::uint8_t* staging, std::uint64_t) noexcept override { (void)cudaFreeHost(staging); }

    Token submit(const std::uint8_t* staging, const Copy* copies, std::size_t count) override {
        namespace api = strix::device::native;
        std::lock_guard lock(mutex_);
        api::select(device_);
        auto* ready = pipelined_ ? &unused_event() : nullptr;
        try {
            for (std::size_t i = 0; i < count; ++i)
                api::copy(copies[i].device, staging + copies[i].staging_offset,
                          static_cast<std::size_t>(copies[i].bytes), api::host_to_device, stream_.get());
            if (ready) api::check(cudaEventRecord(ready->event, stream_.get()), "record weight upload event");
            else api::synchronize(stream_.get());
        } catch (...) {
            (void)cudaStreamSynchronize(stream_.get());
            throw;
        }
        const auto token = ++latest_;
        if (ready) ready->token = token;
        return token;
    }

    bool done(Token token) override {
        if (!pipelined_) return true;
        std::lock_guard lock(mutex_);
        const auto* ready = find_event(token);
        if (!ready) return true;
        namespace api = strix::device::native;
        api::select(device_);
        const auto status = cudaEventQuery(ready->event);
        if (status == cudaErrorNotReady) return false;
        api::check(status, "query weight upload event");
        return true;
    }

    void wait(Token token) override {
        if (!pipelined_) return;
        ReadyEvent* entry = nullptr;
        cudaEvent_t event = nullptr;
        {
            std::lock_guard lock(mutex_);
            entry = find_event(token);
            if (!entry) return;
            ++entry->waiters;
            event = entry->event;
        }
        struct WaiterRelease {
            std::mutex& mutex;
            ReadyEvent* entry;
            ~WaiterRelease() {
                std::lock_guard lock(mutex);
                --entry->waiters;
            }
        } release{mutex_, entry};
        strix::device::native::select(device_);
        strix::device::native::check(cudaEventSynchronize(event), "wait for weight upload event");
    }

    void retire(Token token) noexcept override {
        if (!pipelined_) return;
        std::lock_guard lock(mutex_);
        if (auto* ready = find_event(token)) ready->token = 0;
    }

    void drain() override {
        if (!pipelined_) return;
        std::lock_guard lock(mutex_);
        strix::device::native::select(device_);
        strix::device::native::synchronize(stream_.get());
    }

private:
    ReadyEvent* find_event(Token token) noexcept {
        const auto entry = std::ranges::find(events_, token, &ReadyEvent::token);
        return entry == events_.end() ? nullptr : &*entry;
    }

    ReadyEvent& unused_event() {
        for (auto& entry : events_) {
            if (entry.token == 0 && entry.waiters == 0) return entry;
        }
        events_.emplace_back();
        const auto status = cudaEventCreateWithFlags(&events_.back().event, cudaEventDisableTiming);
        if (status != cudaSuccess) {
            events_.pop_back();
            strix::device::native::check(status, "create weight upload event");
        }
        return events_.back();
    }

    const bool pipelined_;
    int device_{strix::device::native::current_device()};
    strix::device::native::StreamOwner stream_;
    std::mutex mutex_;
    std::deque<ReadyEvent> events_;
    Token latest_{};
};

}  // namespace strix::cuda::core
