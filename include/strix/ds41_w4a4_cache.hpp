#pragma once
// DS41 prefill W4A4 resident codes (STRIX_DS41_W4A4_CACHE_LAYERS): the host arithmetic of the memory budget and of the
// layer count that fits it (host only, no device headers; the device side is w4a4::Routed in
// src/hip_deepseek41_prefill_w4a4.inc). Code buffers are a cache: they never decline W4A4 and never take host memory below
// the shared admission floor (strix::host_memory::floor_bytes).
#include "strix/host_memory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::ds41::w4a4_cache {

// Kept free for the run's other allocations after the buffers: max(6 GiB, device total / 16) and, when /proc/meminfo is
// readable, at least the host floor (on a unified-memory node the buffers are host RAM).
[[nodiscard]] inline std::uint64_t reserve_bytes(std::uint64_t device_total, const host_memory::Reading& host) noexcept {
    const std::uint64_t device = std::max<std::uint64_t>(6U * host_memory::kGiB, device_total / 16U);
    return host.ok ? std::max(device, host_memory::floor_bytes(host.total)) : device;
}

// Bytes new buffers may take: min(device free, MemAvailable) less `held_back` (what the run still allocates) and the
// reserve, saturating at 0. An unreadable meminfo leaves the device reading alone.
[[nodiscard]] inline std::uint64_t budget(std::uint64_t device_free, std::uint64_t device_total, std::uint64_t held_back,
                                          const host_memory::Reading& host) noexcept {
    const std::uint64_t room = host.ok ? std::min(device_free, host.available) : device_free;
    const std::uint64_t keep = reserve_bytes(device_total, host);
    if (room <= keep || room - keep <= held_back) return 0U;
    return room - keep - held_back;
}

// How many of the first `want` layers of `mask` can hold codes when `budget` bytes may still be allocated, at
// `per_layer` bytes per new buffer (`held[l]` != 0: the layer already holds one, free).
[[nodiscard]] inline unsigned fit(const std::vector<std::uint8_t>& mask, const std::vector<std::uint8_t>& held, unsigned want,
                                  std::uint64_t per_layer, std::uint64_t budget) noexcept {
    unsigned n = 0;
    std::uint64_t need = 0;
    for (std::size_t l = 0; l < std::min(mask.size(), held.size()) && n < want; ++l) {
        if (mask[l] == 0U) continue;
        if (held[l] == 0U) {
            if (per_layer > budget - need) break;
            need += per_layer;
        }
        ++n;
    }
    return n;
}

// check_w4a4: the admission's new memory fits (need + headroom <= free, without wrapping).
[[nodiscard]] constexpr bool fits(std::uint64_t need, std::uint64_t headroom, std::uint64_t free_bytes) noexcept {
    return headroom <= free_bytes && need <= free_bytes - headroom;
}

}  // namespace strix::ds41::w4a4_cache
