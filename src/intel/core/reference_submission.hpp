#pragma once

#include "backend_sycl.hpp"
#include "reference.hpp"
#include "strix/device/intel_enumerator.hpp"
#include "strix/session/backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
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
    using Clock = std::chrono::steady_clock;
    static constexpr std::size_t max_regions = 5; // Q/K/V, scores and result, or the five route bindings
    struct Scratch {
        session::Buffer buffer;
        std::size_t capacity = 0;
    };
    struct QueueOwner {
        Queue handle;
        bool quarantined = false;
        // Retain the native context with its USM if the drain also failed.
        ~QueueOwner() { if (!quarantined) close_queue(handle); }
    };
    struct Storage final : session::detail::BufferState {
        ReferenceTransfers* transfers = nullptr;
        void* data = nullptr;
        std::unique_ptr<std::byte[]> host;
        ReferenceStats* stats = nullptr;
        bool resident = false, scratch = false, quarantined = false;

        void quarantine() noexcept {
            if (!quarantined && stats) stats->quarantined_bytes += bytes;
            quarantined = true;
        }

        ~Storage() override {
            if (!data) return;
            if (quarantined) {
                // Both waits threw. Neither side of a pending copy can be
                // reclaimed safely, including after the reference is closed.
                (void)host.release();
                return;
            }
            if (release(transfers->owner_.handle, data) == Status::ok) {
                transfers->allocated_ -= bytes;
                if (stats) {
                    ++stats->releases;
                    stats->live_bytes -= bytes;
                    if (resident) stats->image_bytes -= bytes;
                    if (scratch) stats->scratch_bytes -= bytes;
                }
            }
        }
    };

public:
    explicit ReferenceTransfers(ReferenceOptions options) : options_(std::move(options)) {
        if (options_.print_stats && !options_.stats) options_.stats = std::make_shared<ReferenceStats>();
        device::SyclEnumerator visible;
        device::Request request;
        request.select = options_.selection.select;
        request.profile = options_.selection.profile;
        const auto bound = device::start_gate(visible, request, options_.selection.devices_path);
        const auto& selected = visible.selected(bound.visible.ordinal);
        caps_ = capabilities(selected);
        const auto refusal = reference_refusal(Status::ok, caps_);
        if (!refusal.empty()) throw std::runtime_error(std::string(refusal));
        if (caps_.global_bytes) limit_ = std::min(limit_, caps_.global_bytes);
        if (bound.budget.device_bytes) limit_ = std::min(limit_, bound.budget.device_bytes);
        if (options_.device_bytes) limit_ = std::min(limit_, options_.device_bytes);
        create_native_queue(owner_.handle, selected);
        queue_ = create_queue();
        std::fprintf(stderr, "%s\n", device::receipt_line(bound).c_str());
        if (options_.print_stats)
            std::fprintf(stderr, "intel-reference global_bytes=%" PRIu64 " max_allocation_bytes=%" PRIu64
                         " limit_bytes=%" PRIu64 " compute_units=%u\n", caps_.global_bytes,
                         caps_.max_allocation_bytes, limit_, static_cast<unsigned>(caps_.compute_units));
    }
    ~ReferenceTransfers() override {
        if (options_.print_stats) print_stats(*stats());
    }
    const Capabilities& caps() const { return caps_; }

    bool stage_gather(std::size_t image, std::size_t result) const {
        if (!options_.gather_image_limit) return false;
        if (image > options_.gather_image_limit || !fits(image)) return true;
        const auto reusable = std::min(result, scratch_.front().capacity);
        return result - reusable > limit_ - allocated_ - image;
    }

    // Bind all ranges and stage inputs before issuing any commands. Each
    // kernel reads/writes only these regions, never a borrowed host address.
    class Operation {
    public:
        enum class Input { operand, packed_row, coefficients, selected_expert };
    private:
        struct Region {
            session::Buffer temporary;
            session::Buffer* image = nullptr;
            Storage* storage = nullptr;
            std::size_t upload = 0, download = 0;
            void* destination = nullptr;
            Input kind = Input::operand;
            bool touched = false;
        };

    public:
        Operation(ReferenceTransfers& transfers, ReferenceTiming ReferenceStats::*stage)
            : transfers_(transfers), queue_(transfers.checked(transfers.queue_)),
              timing_(transfers.stats() ? &(transfers.stats()->*stage) : nullptr),
              start_(timing_ ? Clock::now() : Clock::time_point{}) {}
        Operation(const Operation&) = delete;
        Operation& operator=(const Operation&) = delete;
        ~Operation() {
            // A later operand can fail admission. Do not retain an uninitialized
            // image or its upload snapshot across a retry.
            for (auto& r : regions_)
                if (r.image && r.storage && !r.storage->resident) r.image->reset();
        }

        template<class T> const T* input(std::span<const T> values, Input kind = Input::operand) {
            if (values.empty()) return nullptr;
            if (!values.data()) throw std::invalid_argument("missing Intel reference input");
            return static_cast<const T*>(bind(bytes<T>(values.size()), values.data(), nullptr, 0, nullptr, kind));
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
                if (!transfers_.completed_) {
                    transfers_.owner_.quarantined = true;
                    for (auto& r : regions_)
                        if (r.touched) r.storage->quarantine();
                }
                throw;
            }
            // Publish all readbacks together, after the last successful wait.
            for (auto& r : regions_) {
                if (r.download) std::memcpy(r.destination, r.storage->host.get(), r.download);
                if (r.image && r.upload) {
                    r.storage->resident = true;
                    r.storage->host.reset();
                    if (auto* stats = transfers_.stats()) {
                        stats->image_bytes += r.upload;
                        stats->peak_image_bytes = std::max(stats->peak_image_bytes, stats->image_bytes);
                    }
                } else if (r.image && transfers_.stats()) {
                    ++transfers_.stats()->image_hits;
                }
            }
            if (timing_) {
                ++transfers_.stats()->operators;
                ++timing_->calls;
                timing_->host_ns += elapsed_ns(start_);
            }
        }

    private:
        ReferenceTransfers& transfers_;
        session::detail::QueueState& queue_;
        ReferenceTiming* timing_;
        Clock::time_point start_;
        std::array<Region, max_regions> regions_{};
        std::size_t count_ = 0, temporary_count_ = 0;

        template<class T> static std::size_t bytes(std::size_t count) {
            if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
                throw std::overflow_error("Intel reference operand size overflow");
            return count * sizeof(T);
        }

        void* bind(std::size_t size, const void* input, void* output, std::size_t download,
                   session::Buffer* image_buffer = nullptr, Input kind = Input::operand) {
            if (count_ == regions_.size()) throw std::logic_error("too many Intel reference operands");
            if (!size || download > size || (download && !output))
                throw std::invalid_argument("invalid Intel reference operand");
            auto& r = regions_[count_++];
            r.kind = kind;
            r.image = image_buffer;
            auto& buffer = image_buffer ? *image_buffer :
                transfers_.temporary(temporary_count_++, size, r.temporary);
            if (!buffer) buffer = transfers_.allocate(size);
            const auto range = transfers_.checked({buffer, 0, size});
            auto& storage = static_cast<Storage&>(*range.state);
            r.storage = &storage;
            if (!r.image && transfers_.options_.reuse_scratch && !storage.scratch) {
                storage.scratch = true;
                if (storage.stats) storage.stats->scratch_bytes += storage.bytes;
            }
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
            if (transfers_.options_.batch_submissions) {
                submit();
            } else {
                transfers_.run(queue_, submit);
                // This control command completed. A later unknown wait can
                // only affect the bindings used by that later command.
                for (auto& r : regions_) r.touched = false;
            }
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
                    if (upload) {
                        ++stats->uploads;
                        stats->upload_bytes += size;
                        if (r.kind == Input::packed_row) stats->staged_row_bytes += size;
                        if (r.kind == Input::coefficients || r.kind == Input::selected_expert)
                            stats->fp32_weight_bytes += size;
                        if (r.kind == Input::selected_expert) stats->selected_expert_bytes += size;
                    } else {
                        ++stats->downloads;
                        stats->download_bytes += size;
                    }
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
    std::uint64_t allocated_ = 0, limit_ = std::numeric_limits<std::uint64_t>::max();
    // Independent aligned allocations avoid a single, potentially inadmissible
    // large block. A slot has one binding per operation and no in-flight reuse.
    std::array<Scratch, max_regions> scratch_{};

    ReferenceStats* stats() const { return options_.stats.get(); }
    sycl::queue& native() const { return native_queue(owner_.handle); }
    bool fits(std::size_t bytes, std::size_t replacing = 0) const {
        return (!caps_.max_allocation_bytes || bytes <= caps_.max_allocation_bytes) &&
               bytes <= limit_ - (allocated_ - replacing);
    }
    void admit(std::size_t bytes, std::size_t replacing = 0) const {
        if (fits(bytes, replacing)) return;
        if (stats()) ++stats()->allocation_failures;
        throw std::length_error("Intel reference device allocation exceeds limit");
    }
    session::Buffer& temporary(std::size_t index, std::size_t bytes, session::Buffer& local) {
        if (!options_.reuse_scratch) return local;
        auto& slot = scratch_[index];
        if (bytes > slot.capacity) {
            admit(bytes, slot.capacity);
            slot.buffer.reset();
            slot.capacity = 0;
            slot.buffer = allocate(bytes);
            slot.capacity = bytes;
        } else if (stats()) {
            ++stats()->scratch_hits;
        }
        return slot.buffer;
    }
    std::shared_ptr<session::detail::BufferState> allocate_buffer(std::size_t bytes, std::size_t alignment) override {
        admit(bytes);
        auto buffer = std::make_shared<Storage>();
        buffer->transfers = this;
        buffer->stats = stats();
        try {
            buffer->data = sycl::aligned_alloc_device(alignment, bytes, native());
            if (!buffer->data) throw std::runtime_error("Intel reference device allocation failed");
        } catch (...) {
            if (stats()) ++stats()->allocation_failures;
            throw;
        }
        allocated_ += bytes;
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
    static std::uint64_t elapsed_ns(Clock::time_point start) noexcept {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    }
    Completion complete() noexcept {
        const auto start = stats() ? Clock::now() : Clock::time_point{};
        const auto result = wait_queue(owner_.handle);
        if (stats()) {
            ++stats()->waits;
            stats()->wait_ns += elapsed_ns(start);
            if (!result.completed) ++stats()->failed_waits;
            else if (!completed_ && result.status != Status::ok) ++stats()->async_errors;
        }
        completed_ = completed_ || result.completed;
        return result;
    }
    void finish(session::detail::QueueState&) override {
        const auto result = complete();
        if (result.status == Status::ok) return;
        const auto* message = result.completed ? "Intel reference completion: device_error (asynchronous error)"
                                               : "Intel reference completion: device_error (wait threw)";
        if (result.error) {
            try { std::rethrow_exception(result.error); }
            catch (const std::exception& cause) { throw std::runtime_error(std::string(message) + ": " + cause.what()); }
            catch (...) {} // Still report which boundary failed.
        }
        throw std::runtime_error(message);
    }
    void drain(session::detail::QueueState&) noexcept override { (void)complete(); }
    void print_stats(const ReferenceStats& s) const noexcept {
        std::fprintf(stderr,
            "intel-reference batch=%d reuse=%d gather_limit=%" PRIu64 " operators=%" PRIu64
            " uploads=%" PRIu64 " upload_bytes=%" PRIu64 " downloads=%" PRIu64 " download_bytes=%" PRIu64
            " kernels=%" PRIu64 " waits=%" PRIu64 " wait_ns=%" PRIu64
            " allocations=%" PRIu64 " refused=%" PRIu64 " peak_bytes=%" PRIu64 " peak_image_bytes=%" PRIu64
            " image_hits=%" PRIu64 " staged_row_bytes=%" PRIu64 " fp32_weight_bytes=%" PRIu64
            " selected_expert_bytes=%" PRIu64 " scratch_bytes=%" PRIu64 " scratch_hits=%" PRIu64
            " failed_waits=%" PRIu64 " async_errors=%" PRIu64 " quarantined_bytes=%" PRIu64 "\n",
            static_cast<int>(options_.batch_submissions), static_cast<int>(options_.reuse_scratch), options_.gather_image_limit,
            s.operators, s.uploads, s.upload_bytes, s.downloads, s.download_bytes, s.kernels, s.waits, s.wait_ns,
            s.allocations, s.allocation_failures, s.peak_bytes, s.peak_image_bytes, s.image_hits, s.staged_row_bytes,
            s.fp32_weight_bytes, s.selected_expert_bytes, s.scratch_bytes, s.scratch_hits, s.failed_waits, s.async_errors,
            s.quarantined_bytes);
        const auto stage = [](const char* name, ReferenceTiming timing) {
            if (timing.calls)
                std::fprintf(stderr, "intel-reference stage=%s calls=%" PRIu64 " host_ns=%" PRIu64 "\n",
                             name, timing.calls, timing.host_ns);
        };
        stage("gather", s.gather);
        stage("q8_linear", s.q8_linear);
        stage("f32_linear", s.f32_linear);
        stage("route", s.route);
        stage("rms_norm", s.rms_norm);
        stage("rope", s.rope);
        stage("attention", s.attention);
    }
    void execute_plan(session::ExecutionPlan&) override {
        throw session::UnsupportedOperation("unknown Intel reference execution plan");
    }
};

} // namespace strix::intel::detail
