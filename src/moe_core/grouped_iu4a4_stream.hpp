#pragma once
// The manifest planner and the device binding share image sizes and accepted formats.
#include "strix/moe/grouped_iu4_g64_class.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::moe_core::grouped_iu4a4_csr {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255U) / 256U * 256U; }

// Streamed image (HIP section: enqueue_stream_gguf): the weight steps of a layer (one FP32 per output and 128 inputs, the
// only part of the image that needs the weight rule's search) stay resident, built at load; the 4-bit codes are encoded
// right before each pass, from the stored experts at those steps, into one layer scratch. Bitwise the resident image.
struct StreamLayout {
    std::size_t gate_up_codes{}, down_codes{}, bytes{};
};
[[nodiscard]] constexpr StreamLayout stream_layout(unsigned experts, unsigned hidden, unsigned inter, bool down) noexcept {
    StreamLayout l{};
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) { const std::size_t o = at; at += align256(bytes); return o; };
    l.gate_up_codes = take(std::size_t{experts} * grouped_iu4_g64::code_bytes(hidden, 2U * inter));
    if (down) l.down_codes = take(std::size_t{experts} * grouped_iu4_g64::code_bytes(inter, hidden));
    l.bytes = at;
    return l;
}
// Resident step table of one layer: gate / up steps (experts x rot_step_count(hidden, 2 inter)), then down steps.
[[nodiscard]] constexpr std::size_t step_table_floats(unsigned experts, unsigned hidden, unsigned inter, bool down) noexcept {
    return std::size_t{experts} *
           (grouped_iu4_g64::rot_step_count(hidden, 2U * inter) + (down ? grouped_iu4_g64::rot_step_count(inter, hidden) : 0U));
}

// GGUF types the device decodes (hip_ggml block_element): X(ggml type).
#define STRIX_W4A4_STREAM_GGUF_TYPES(X) X(2) X(6) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(18) X(20) X(21) X(22) X(23) X(42)
[[nodiscard]] constexpr bool gguf_streamable(std::uint32_t type) noexcept {
    switch (type) {
#define STRIX_W4A4_STREAM_CASE(T) case T:
        STRIX_W4A4_STREAM_GGUF_TYPES(STRIX_W4A4_STREAM_CASE) return true;
#undef STRIX_W4A4_STREAM_CASE
        default: return false;
    }
}

}  // namespace strix::moe_core::grouped_iu4a4_csr
