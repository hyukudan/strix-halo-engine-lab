#pragma once

#include <strix/moe/mxfp4_soa.hpp>
#include <strix/moe/w2_column_policy.hpp>

namespace strix::moe {

enum class W2CudaRoute { invalid, gather2, gather4, vector, grouped_vector };

struct W2CudaRequest {
    std::size_t experts, mid, out, slots;
    std::uintptr_t weights, x, y;
    std::uintptr_t ids = 0; // implicit expert = slot
    bool enable_vector = false;
};

// Host selection for an already admitted CUDA image and contiguous column
// planes. Caller owns buffer extents, non-aliasing and the finite, non-FTZ,
// non-contracting arithmetic contract of w2_activity. Invalid means no launch.
[[nodiscard]] constexpr W2CudaRoute plan_w2_lossless_col_cuda(W2CudaRequest q) noexcept {
    constexpr auto max_grid_x = 0x7fffffffU;
    if (!q.experts || !q.mid || q.mid % kMxfp4BlockElements || !q.out || q.out % 2 ||
        !q.slots || q.slots > 65535 || (!q.ids && q.slots > q.experts) ||
        !q.weights || q.weights % 2 || !q.x || q.x % alignof(float) ||
        !q.y || q.y % alignof(float) || q.ids % alignof(int))
        return W2CudaRoute::invalid;

    // One 17-byte block per (expert, output, group of 32 columns).
    if (q.experts > SIZE_MAX / kMxfp4B17BlockBytes / q.out / (q.mid / kMxfp4BlockElements) ||
        q.mid > SIZE_MAX / sizeof(float) / q.slots ||
        q.out > SIZE_MAX / sizeof(float) / q.slots)
        return W2CudaRoute::invalid;

    const bool wide = q.weights % 4 == 0 && q.out % 4 == 0;
    if (q.enable_vector && wide && q.slots <= 8 && q.out % 64 == 0 &&
        q.out / 64 <= max_grid_x)
        return q.ids && q.slots > 1 ? W2CudaRoute::grouped_vector : W2CudaRoute::vector;

    const unsigned rows = wide ? 4U : 2U;
    if ((q.out - 1) / (128 * rows) >= max_grid_x) return W2CudaRoute::invalid;
    return wide ? W2CudaRoute::gather4 : W2CudaRoute::gather2;
}

// One 64-output tile for one expert. Grouped warps share the union of
// weight loads, but each warp must accumulate only its own active columns.
[[nodiscard]] constexpr W2BlockReads w2_cuda_tile_reads(
    std::span<const std::uint32_t> expert_masks) noexcept {
    std::uint32_t active = 0;
    for (auto mask : expert_masks) active |= mask;
    return w2_block_reads(active, 64);
}

} // namespace strix::moe
