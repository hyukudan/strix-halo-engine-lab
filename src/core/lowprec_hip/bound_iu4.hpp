#pragma once

// Included in strix::core after the tiled kernel launch specializations.
// Resident tiled operands preserve their existing FP32 group fold.

namespace {
hipError_t launch_grouped_bits(const IU4GroupedOperands& o, const IU4GroupTile* tiles,
    const uint32_t* ntiles, uint32_t max_tiles, float* output, int inputs, int outputs, hipStream_t stream, int tile) {
    const bool transform = o.col_scale != nullptr;
    switch (tile * 2 + int(transform)) {
        case 0: return wmma_tiled::launch_grouped<0, false>(o, tiles, ntiles, max_tiles, output, inputs, outputs, stream);
        case 1: return wmma_tiled::launch_grouped<0, true>(o, tiles, ntiles, max_tiles, output, inputs, outputs, stream);
        case 2: return wmma_tiled::launch_grouped<1, false>(o, tiles, ntiles, max_tiles, output, inputs, outputs, stream);
        case 3: return wmma_tiled::launch_grouped<1, true>(o, tiles, ntiles, max_tiles, output, inputs, outputs, stream);
        case 4: return wmma_tiled::launch_grouped<2, false>(o, tiles, ntiles, max_tiles, output, inputs, outputs, stream);
        default: return wmma_tiled::launch_grouped<2, true>(o, tiles, ntiles, max_tiles, output, inputs, outputs, stream);
    }
}
}  // namespace

inline hipError_t enqueue_bound_iu4(const IU4Operands& operands, float* output,
    int inputs, int outputs, int rows, hipStream_t stream, int tile, int32_t* group_sums) {
    if (tile == -1) tile = iu4_policy_tile(rows);
    const int group = operands.group;
    if (!iu4_geometry_ok(inputs, outputs, rows, tile) || !iu4_group_ok(group) || inputs % group ||
        !operands.a_q || !operands.w_q || !operands.a_scale || !operands.w_scale || !output ||
        (uintptr_t(operands.a_q) & 15U) || (uintptr_t(operands.w_q) & 15U) ||
        (uintptr_t(operands.a_scale) & 3U) || (uintptr_t(operands.w_scale) & 1U) ||
        (uintptr_t(output) & 3U) || (uintptr_t(group_sums) & 3U)) return hipErrorInvalidValue;
    // The core addresses packed A/W with 32-bit byte offsets.
    if (uint64_t(rows) * uint64_t(inputs) / 2U > UINT32_MAX || uint64_t(outputs) * uint64_t(inputs) / 2U > UINT32_MAX)
        return hipErrorNotSupported;
    switch (group) {
        case 64: return wmma_tiled::launch_iu4_group<64>(operands, output, inputs, outputs, rows, stream, tile, group_sums);
        case 128: return wmma_tiled::launch_iu4_group<128>(operands, output, inputs, outputs, rows, stream, tile, group_sums);
        default: return wmma_tiled::launch_iu4_group<256>(operands, output, inputs, outputs, rows, stream, tile, group_sums);
    }
}
inline hipError_t enqueue_bound_iu4_grouped(const IU4GroupedOperands& o,
    const IU4GroupTile* tiles, const uint32_t* ntiles, uint32_t max_tiles, float* output,
    int inputs, int outputs, hipStream_t stream, int tile) {
    if (!iu4_geometry_ok(inputs, outputs, 1, tile) || o.group != 64 || !tiles || !ntiles ||
        !o.a_q || !o.w_q || !o.a_scale || !o.w_scale || !output || !o.a_mul ||
        (uintptr_t(o.a_q) & 15U) || (uintptr_t(o.w_q) & 15U) || (o.w_expert_bytes & 15U) ||
        o.w_expert_bytes < size_t(inputs) * size_t(outputs) / 2U ||
        o.w_scale_expert < size_t(outputs) * size_t(inputs / 64) ||
        (uintptr_t(o.a_scale) & 3U) || (uintptr_t(o.w_scale) & 1U) || (uintptr_t(output) & 3U))
        return hipErrorInvalidValue;
    return launch_grouped_bits(o, tiles, ntiles, max_tiles, output, inputs, outputs, stream, tile);
}
