#pragma once
#include <cstdint>

namespace strix {

// Full-bank check before slicing: an offset pointer cannot identify a registered replacement.
[[nodiscard]] bool plain_q8_head_rows(const void* weights, std::uint32_t hidden, std::uint32_t vocab);
struct ExecutionBufferAddress;
// Native contiguous Q8_0 bank. Partial token indices are local to the slice.
void launch_hip_q8_head_rows_greedy_slice(const std::uint16_t* hidden, const void* bank, unsigned width,
    unsigned vocabulary, unsigned first, unsigned count, unsigned rows, ExecutionBufferAddress partials, void* stream);

} // namespace strix
