#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstddef>

namespace strix::cuda::core {
// Each arena slot holds three contiguous E2M1 planes (gate, down, up)
// followed by their three UE8M0 planes in the same order.
struct Mxfp4Routes {
    const std::uint8_t* arena;
    const unsigned *experts, *begins, *rows, *slots, *counts;
    const float* input;
    float *act, *raw; // indexed by contribution slot, widths inter and hidden
    unsigned hidden, inter, groups;
    float limit;
    // Optional prompt range in the logical union. Decode experts are already arena slots.
    const std::int32_t* slot_of = nullptr;
    unsigned first = 0;
    // Optional word-aligned FP8 prompt workspace of mxfp4_prompt_bytes.
    // entries covers all slots across the layer. Submit consecutive ranges starting at
    // first=0 on one stream with unchanged input and workspace throughout.
    std::uint8_t* packed_x = nullptr;
    unsigned input_rows = 0, entries = 0;
};
constexpr std::size_t mxfp4_prompt_bytes(std::size_t rows, unsigned hidden,
                                         std::size_t entries, unsigned inter) {
    return (rows * hidden + entries * inter) / 32 * 33;
}
// Single union group, arena points directly at its slot.
cudaError_t enqueue_mxfp4_stage(Mxfp4Routes view, cudaStream_t stream, bool fast, bool gate);
cudaError_t enqueue_mxfp4(Mxfp4Routes view, cudaStream_t stream, bool fast = false);
} // namespace strix::cuda::core
