#pragma once

#include "strix/device/runtime.hpp"
#if defined(__HIPCC__)
#include "core/hip_tiered_head.hpp"
#else
#include "cuda/core/head_tiered.cuh"
#endif

#include <memory>
#include <thread>

namespace strix::core::tiered_head {

namespace rt = ::strix::device::native;
#if defined(__HIPCC__)
namespace backend = ::strix::core::hip_tiered_head;
inline constexpr auto success = hipSuccess;
inline constexpr auto invalid = hipErrorInvalidValue;
inline constexpr Order bf16_order = Order::dense16;
#else
namespace backend = ::strix::cuda::core::head_tiered;
inline constexpr auto success = cudaSuccess;
inline constexpr auto invalid = cudaErrorInvalidValue;
#ifdef CC_DENSE_FMA
inline constexpr Order bf16_order = Order::dense8_fma;
#else
inline constexpr Order bf16_order = Order::dense8;
#endif
#endif

// Each lane's counters have one writer, ordered by the resident stream.
// Capture/replay records actual decisions rather than host submissions.
template <class Emit>
__global__ void publish(const Receipt* receipts, Stats* counters, unsigned lanes, unsigned first, Emit emit) {
    const unsigned r = threadIdx.x;
    if (r < lanes) {
        const auto receipt = receipts[r];
        counters[r].record(receipt);
        emit(first + r, receipt.pick);
    }
}

// One immutable native image and a reusable workspace. Construction and
// reserve are load-time operations. Consumers may bind individual launches
// to their own scratch via image() instead.
class Resident {
    using ScratchBuffer = rt::Buffer<std::uint8_t>;

public:
    // The host bytes are the synchronized copy already read by the screened
    // head owner. Never keep a second copy of the native weights on device.
    static std::unique_ptr<Resident> build(Shape shape, const void* native, std::span<const std::uint8_t> host,
                                           unsigned capacity, rt::Stream stream, Options options = resolve(),
                                           std::span<const unsigned> hot_ids = {}) {
        if (!options.enabled || !backend::admitted(shape) || !native || reinterpret_cast<std::uintptr_t>(native) % 16U ||
            !capacity) return {};
        try {
            if (shape.softcap != 0.0F) {
                unsigned rejected = 0;
                rt::Buffer<unsigned> flag(1U);
                rt::clear(flag.data(), sizeof(rejected), stream);
                rt::check(backend::check_cap(shape.softcap, flag.data(), stream), "check head softcap");
                rt::copy(&rejected, flag.data(), sizeof(rejected), rt::device_to_host, stream);
                rt::synchronize(stream);
                if (rejected) return {};
            }
            const auto plan = pack(shape, host, options, hot_ids, std::min(16U, std::thread::hardware_concurrency()));
            if (!plan.plane.usable()) return {};
            return std::unique_ptr<Resident>(new Resident(plan, static_cast<const std::uint8_t*>(native),
                                                         std::min(capacity, max_lanes), stream));
        } catch (const DeviceAllocationError&) {
            return {};
        } catch (const std::bad_alloc&) {
            return {};
        }
    }

    [[nodiscard]] const Image& image() const noexcept { return image_; }
    [[nodiscard]] std::size_t device_bytes() const noexcept {
        return plane_bytes_ + scratch_->span().size_bytes() + counters_.span().size_bytes();
    }
    bool reserve(unsigned capacity) {
        capacity = std::min(capacity, max_lanes);
        if (capacity <= capacity_) return true;
        try {
            scratch_ = std::make_unique<ScratchBuffer>(scratch_layout(image_.layout, capacity).bytes);
            capacity_ = capacity;
            return true;
        } catch (const DeviceAllocationError&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    [[nodiscard]] Launch launch(const float* x, unsigned lanes, unsigned stride,
                                TokenSamplingPolicy policy = {}) const noexcept {
        return {image_, x, lanes, stride, scratch_->data(), scratch_->span().size_bytes(), policy};
    }

    template <class Emit>
    rt::Status greedy(const float* x, unsigned lanes, unsigned stride, Emit emit, rt::Stream stream) const {
        if (!x || !lanes || stride < image_.shape.width || stride % 4U) return invalid;
        for (unsigned first = 0; first < lanes;) {
            const auto n = std::min(lanes - first, capacity_);
            const auto a = launch(x + std::size_t{first} * stride, n, stride);
            if (const auto rc = backend::enqueue(a, stream); rc != success) return rc;
            publish<<<1, 32, 0, stream>>>(a.workspace().receipts, counters_.data(), n, first, emit);
            if (const auto rc = rt::take_last_error(); rc != success) return rc;
            first += n;
        }
        return success;
    }

    // Explicit telemetry read, outside capture. No readback on the hot path.
    [[nodiscard]] Stats stats(rt::Stream stream) const {
        Stats lanes[max_lanes]{};
        rt::copy(lanes, counters_.data(), sizeof(lanes), rt::device_to_host, stream);
        rt::synchronize(stream);
        Stats total;
        for (const auto& lane : lanes) {
            total.certified += lane.certified;
            total.fallback += lane.fallback;
            total.refined += lane.refined;
            total.native_rows += lane.native_rows;
        }
        return total;
    }

private:
    Resident(const Plan& plan, const std::uint8_t* weights, unsigned capacity, rt::Stream stream)
        : masks_(plan.plane.masks.size()), ids_(plan.plane.ids.size()), scales_(plan.plane.scales.size()),
          radii_(plan.plane.radii.size()), counters_(max_lanes),
          scratch_(std::make_unique<ScratchBuffer>(scratch_layout(plan.plane.layout, capacity).bytes)),
          image_{plan.shape, plan.plane.layout, weights, masks_.data(), scales_.data(), radii_.data(), ids_.data(),
                 plan.shape.softcap},
          plane_bytes_(plan.plane.bytes()), capacity_(capacity) {
        const auto upload = [&](const auto& device, const auto& host) {
            rt::copy(device.data(), host.data(), device.span().size_bytes(), rt::host_to_device, stream);
        };
        upload(masks_, plan.plane.masks);
        upload(ids_, plan.plane.ids);
        upload(scales_, plan.plane.scales);
        upload(radii_, plan.plane.radii);
        rt::clear(counters_.data(), counters_.span().size_bytes(), stream);
        rt::synchronize(stream);
    }

    rt::Buffer<unsigned> masks_, ids_;
    rt::Buffer<std::uint16_t> scales_;
    rt::Buffer<Radius> radii_;
    rt::Buffer<Stats> counters_;
    std::unique_ptr<ScratchBuffer> scratch_;
    Image image_;
    std::size_t plane_bytes_;
    unsigned capacity_;
};

}  // namespace strix::core::tiered_head
