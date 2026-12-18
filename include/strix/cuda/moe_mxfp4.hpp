#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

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
};
// One preselected expert. Arena order is w1 codes/scales then w2 codes/scales.
// Only arena, input, act, raw, hidden, inter and limit are used.
cudaError_t enqueue_mxfp4_squared_row(Mxfp4Routes view, cudaStream_t stream);
cudaError_t enqueue_mxfp4(Mxfp4Routes view, cudaStream_t stream, bool fast = false);
} // namespace strix::cuda::core
