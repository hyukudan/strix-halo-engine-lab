#pragma once
#include "channel_device.hpp"
#include "channel_bytes.hpp"

#include <cstddef>

namespace strix::xport::hip {
namespace {

inline constexpr unsigned kCopyThreads = 256;
[[maybe_unused]] __global__ __launch_bounds__(kCopyThreads) void copy_publish_kernel(std::byte* dst, const std::byte* src,
                                                                                     std::size_t bytes, ProducerTarget target) {
    copy_channel_lane(dst, src, bytes, static_cast<std::size_t>(blockIdx.x) * kCopyThreads + threadIdx.x,
                      static_cast<std::size_t>(gridDim.x) * kCopyThreads);
    publish(target, gridDim.x);
}

// A terminal release also satisfies a GTE packet. Check the actual flag
// (and the sticky abort word) in every block before touching the payload.
[[maybe_unused]] __global__ __launch_bounds__(kCopyThreads) void acquire_copy_kernel(RxView view, std::byte* dst,
                                                                                     std::size_t bytes) {
    view.gate = nullptr;
    wait_view(view);
    if (bytes)
        copy_channel_lane(dst, static_cast<const std::byte*>(view.payload), bytes,
                          static_cast<std::size_t>(blockIdx.x) * kCopyThreads + threadIdx.x,
                          static_cast<std::size_t>(gridDim.x) * kCopyThreads);
}

}  // namespace
}  // namespace strix::xport::hip
