#pragma once
#include <cstddef>
#include <cstdint>

namespace strix::xport {

// One lane of either direction of a channel copy. Only form vector
// addresses when both bases admit them, including offset staging views.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline void copy_channel_lane(std::byte* dst, const std::byte* src, std::size_t bytes,
                              std::size_t lane, std::size_t stride) {
    std::size_t tail = 0;
    if (((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) & 15U) == 0) {
        const auto groups = bytes / 16U;
        for (auto i = lane; i < groups; i += stride)
            __builtin_memcpy(__builtin_assume_aligned(dst + i * 16U, 16),
                             __builtin_assume_aligned(src + i * 16U, 16), 16);
        tail = groups * 16U;
    }
    for (auto i = tail + lane; i < bytes; i += stride) dst[i] = src[i];
}

} // namespace strix::xport
