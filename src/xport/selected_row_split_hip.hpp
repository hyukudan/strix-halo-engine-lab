#pragma once
// HIP body of the TP2 selected-row split wire (strix/pair/selected_row_split.hpp): pack and unpack kernels.
// Home: shared (backend core, HIP). Bound by: none yet.
#include "strix/pair/selected_row_split.hpp"
#include <hip/hip_runtime.h>

namespace strix::pair {
// Only live list entries travel. Unused columns and the single odd padding row
// are zeroed by the pack, with no full-buffer memset or stale scratch reads.
template<class Wire>
__global__ void selected_rows_pack_kernel(Wire* wire, const std::uint32_t* tokens,
        const std::uint32_t* counts, unsigned first, unsigned count, unsigned wire_rows,
        unsigned width, unsigned stride) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const std::size_t lists = std::size_t{wire_rows} * width;
    if (i >= lists + wire_rows) return;
    const unsigned row = static_cast<unsigned>(i < lists ? i / width : i - lists);
    const unsigned n = row < count ? counts[first + row] : 0U;
    if (n > width) __builtin_trap();
    wire[i] = selected_row_wire_element<Wire>(i, tokens, counts, first, count, wire_rows, width, stride);
}
template<class Wire>
__global__ void selected_rows_unpack_kernel(const Wire* wire, std::uint32_t* tokens,
        std::uint32_t* counts, unsigned first, unsigned count, unsigned wire_rows,
        unsigned width, unsigned stride, unsigned origin, unsigned capacity) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= std::size_t{count} * width) return;
    const unsigned row = static_cast<unsigned>(i / width), col = static_cast<unsigned>(i % width);
    const unsigned n = selected_row_unpack(wire[std::size_t{wire_rows} * width + row]);
    if (n > width) __builtin_trap();
    if (col == 0) counts[first + row] = n;
    if (col < n) {
        const unsigned token = selected_row_unpack(wire[std::size_t{row} * width + col]);
        if (token >= capacity || token > origin + first + row) __builtin_trap();
        tokens[std::size_t{first + row} * stride + col] = token;
    }
}
} // namespace strix::pair
