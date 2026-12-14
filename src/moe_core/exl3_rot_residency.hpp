#pragma once
// Codes-scratch residency of the rotated W4A4 EXL3 source (moe_core/exl3_rot_source.hpp, exl3_rot::Pass::encode).
// Backend-neutral (no HIP): host-tested by tests/moe_core/exl3_rot_codes_residency_host_tests.cpp.
#include <atomic>
#include <cstdint>

namespace strix::moe_core::exl3_rot {

// Identity of one built Layer (build_layer), never reused in a process: the codes a pass encodes are a pure function of
// the layer's resident tables and steps, so the serial names them. 0 = no layer.
inline std::uint64_t next_layer_serial() noexcept {
    static std::atomic<std::uint64_t> serial{0};
    return serial.fetch_add(1U, std::memory_order_relaxed) + 1U;
}

// Which layer's codes the one codes scratch of a Pass holds, and on which stream they were enqueued. A pass of the same
// layer on the same stream (the chunks of a layer-major prefill group run back to back) reads them again instead of
// decoding and re-encoding the whole layer: the same bytes, since enqueue_codes is deterministic (same tables, steps,
// kernel), and the stream orders the earlier encode before every later read. Another layer or stream encodes; a failed
// encode holds nothing. Backend-neutral (host-tested).
struct CodesResidency {
    std::uint64_t layer{};  // Layer serial whose codes are in the scratch; 0 = none
    const void* stream{};   // the stream that enqueued them
    [[nodiscard]] constexpr bool holds(std::uint64_t serial, const void* s) const noexcept {
        return serial != 0U && layer == serial && stream == s;
    }
    constexpr void hold(std::uint64_t serial, const void* s) noexcept {
        layer = serial;
        stream = s;
    }
    constexpr void clear() noexcept {
        layer = 0U;
        stream = nullptr;
    }
};

}  // namespace strix::moe_core::exl3_rot
