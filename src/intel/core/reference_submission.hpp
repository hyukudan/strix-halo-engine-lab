#pragma once

#include "backend_sycl.hpp"
#include "reference.hpp"
#include "strix/session/backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::intel::detail {

// One in-order queue. Only the synchronous reference owns this adapter. Raw
// Queue copies and native weight dispatch keep their asynchronous contracts.
class ReferenceTransfers final : private session::Backend {
    struct QueueOwner {
        Queue handle;
        ~QueueOwner() { close_queue(handle); }
    };
    struct Storage final : session::detail::BufferState {
        Queue queue;
        void* data = nullptr;
        std::unique_ptr<std::byte[]> host;
        ReferenceStats* stats = nullptr;
        bool resident = false, quarantined = false;

        ~Storage() override {
            if (!data) return;
            if (quarantined) {
                // Both waits threw. Neither side of a pending copy can be
                // reclaimed safely, including after the reference is closed.
                (void)host.release();
                if (stats) stats->quarantined_bytes += bytes;
                return;
            }
            if (release(queue, data) == Status::ok && stats) {
                ++stats->releases;
                stats->live_bytes -= bytes;
            }
        }
    };

public:
    explicit ReferenceTransfers(ReferenceOptions options) : options_(std::move(options)) {
        const auto status = open_queue(0, &owner_.handle, &caps_);
        const auto refusal = reference_refusal(status, caps_);
        if (!refusal.empty()) throw std::runtime_error(std::string(refusal));
        queue_ = create_queue();
    }
    const Capabilities& caps() const { return caps_; }

    // Bind all ranges and stage inputs before issuing any commands. Each
    // kernel reads/writes only these regions, never a borrowed host address.
    class Operation {
        struct Region {
            session::Buffer temporary;
            Storage* storage = nullptr;
            std::size_t upload = 0, download = 0;
            void* destination = nullptr;
            bool image = false, touched = false;
        };

    public:
        explicit Operation(ReferenceTransfers& transfers)
            : transfers_(transfers), queue_(transfers.checked(transfers.queue_)) {}
        Operation(const Operation&) = delete;
        Operation& operator=(const Operation&) = delete;

        template<class T> const T* input(std::span<const T> values) {
            if (values.empty()) return nullptr;
            if (!values.data()) throw std::invalid_argument("missing Intel reference input");
            return static_cast<const T*>(bind(bytes<T>(values.size()), values.data(), nullptr, 0));
        }

        template<class T> T* output(std::span<T> values, std::size_t padded_count = 0) {
            const auto count = padded_count ? padded_count : values.size();
            return static_cast<T*>(bind(bytes<T>(count), nullptr, values.data(), bytes<T>(values.size())));
        }

        template<class T> T* inout(std::span<T> values) {
            return static_cast<T*>(bind(bytes<T>(values.size()), values.data(), values.data(), values.size_bytes()));
        }

        template<class T> T* scratch(std::size_t count) {
            return static_cast<T*>(bind(bytes<T>(count), nullptr, nullptr, 0));
        }

        const std::uint8_t* image(session::Buffer& buffer, const std::uint8_t* source, std::size_t size) {
            return static_cast<const std::uint8_t*>(bind(size, source, nullptr, 0, &buffer));
        }

        template<class... Kernels> void execute(const Kernels&... kernels) {
            const auto submit = [&] {
                for (auto& r : regions_)
                    if (r.upload) copy_region(r, true);
                launch(kernels...);
                for (auto& r : regions_)
                    if (r.download) copy_region(r, false);
            };
            try {
                if (transfers_.options_.batch_submissions) transfers_.run(queue_, submit);
                else submit();
            } catch (...) {
                if (!transfers_.completed_)
                    for (auto& r : regions_)
                        if (r.touched) r.storage->quarantined = true;
                throw;
            }
            // Publish all readbacks together, after the last successful wait.
            for (auto& r : regions_) {
                if (r.download) std::memcpy(r.destination, r.storage->host.get(), r.download);
                if (r.image && r.upload) {
                    r.storage->resident = true;
                    r.storage->host.reset();
                }
            }
            if (auto* stats = transfers_.stats()) ++stats->operators;
        }

    private:
        ReferenceTransfers& transfers_;
        session::detail::QueueState& queue_;
        std::array<Region, 5> regions_{}; // Q/K/V, scores and result, or the five route bindings
        std::size_t count_ = 0;

        template<class T> static std::size_t bytes(std::size_t count) {
            if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
                throw std::overflow_error("Intel reference operand size overflow");
            return count * sizeof(T);
        }

        void* bind(std::size_t size, const void* input, void* output, std::size_t download,
                   session::Buffer* image_buffer = nullptr) {
            if (count_ == regions_.size()) throw std::logic_error("too many Intel reference operands");
            if (!size || download > size || (download && !output))
                throw std::invalid_argument("invalid Intel reference operand");
            auto& r = regions_[count_++];
            r.image = image_buffer != nullptr;
            auto& buffer = image_buffer ? *image_buffer : r.temporary;
            if (!buffer) buffer = transfers_.allocate(size);
            const auto range = transfers_.checked({buffer, 0, size});
            auto& storage = static_cast<Storage&>(*range.state);
            r.storage = &storage;
            r.upload = input && !storage.resident ? size : 0;
            r.download = download;
            r.destination = output;
            if (r.upload || r.download) {
                if (!storage.host) storage.host = std::make_unique_for_overwrite<std::byte[]>(storage.bytes);
                if (r.upload) std::memcpy(storage.host.get(), input, size);
            }
            return storage.data;
        }

        template<class F> void command(const F& issue) {
            const auto submit = [&] {
                transfers_.completed_ = false;
                issue();
            };
            if (transfers_.options_.batch_submissions) submit();
            else transfers_.run(queue_, submit);
        }

        void copy_region(Region& r, bool upload) {
            command([&] {
                r.touched = true;
                auto* host = r.storage->host.get();
                auto* device = r.storage->data;
                const auto size = upload ? r.upload : r.download;
                const auto status = intel::copy(transfers_.owner_.handle, upload ? device : host,
                                                 upload ? host : device, size);
                if (status != Status::ok)
                    throw std::runtime_error(std::string("Intel reference copy submission: ") + status_name(status));
                if (auto* stats = transfers_.stats()) {
                    if (upload) { ++stats->uploads; stats->upload_bytes += size; }
                    else { ++stats->downloads; stats->download_bytes += size; }
                }
            });
        }

        template<class Range, class Kernel, class... Rest>
        void launch(const Range& range, const Kernel& kernel, const Rest&... rest) {
            command([&] {
                for (auto& r : regions_) r.touched = r.storage != nullptr;
                transfers_.native().parallel_for(range, kernel);
                if (auto* stats = transfers_.stats()) ++stats->kernels;
            });
            if constexpr (sizeof...(Rest)) launch(rest...);
        }
    };

private:
    ReferenceOptions options_;
    QueueOwner owner_;
    Capabilities caps_;
    session::Queue queue_;
    bool completed_ = true;

    ReferenceStats* stats() const { return options_.stats.get(); }
    sycl::queue& native() const { return native_queue(owner_.handle); }
    std::shared_ptr<session::detail::BufferState> allocate_buffer(std::size_t bytes, std::size_t alignment) override {
        auto buffer = std::make_shared<Storage>();
        buffer->queue = owner_.handle;
        buffer->stats = stats();
        try {
            buffer->data = sycl::aligned_alloc_device(alignment, bytes, native());
            if (!buffer->data) throw std::runtime_error("Intel reference device allocation failed");
        } catch (...) {
            if (stats()) ++stats()->allocation_failures;
            throw;
        }
        if (stats()) {
            ++stats()->allocations;
            stats()->live_bytes += bytes;
            stats()->peak_bytes = std::max(stats()->peak_bytes, stats()->live_bytes);
        }
        return buffer;
    }
    std::shared_ptr<session::detail::QueueState> make_queue() override {
        return std::make_shared<session::detail::QueueState>();
    }
    Completion complete() noexcept {
        using Clock = std::chrono::steady_clock;
        const auto start = stats() ? Clock::now() : Clock::time_point{};
        const auto result = wait_queue(owner_.handle);
        if (stats()) {
            ++stats()->waits;
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
            stats()->wait_ns += static_cast<std::uint64_t>(elapsed.count());
            if (!result.completed) ++stats()->failed_waits;
            else if (!completed_ && result.status != Status::ok) ++stats()->async_errors;
        }
        completed_ = completed_ || result.completed;
        return result;
    }
    void finish(session::detail::QueueState&) override {
        const auto result = complete();
        if (result.status != Status::ok)
            throw std::runtime_error(result.completed ? "Intel reference completion: device_error (asynchronous error)"
                                                     : "Intel reference completion: device_error (wait threw)");
    }
    void drain(session::detail::QueueState&) noexcept override { (void)complete(); }
    void execute_plan(session::ExecutionPlan&) override {
        throw session::UnsupportedOperation("unknown Intel reference execution plan");
    }
};

} // namespace strix::intel::detail
