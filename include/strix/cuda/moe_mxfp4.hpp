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
    float *act, *raw; // inter and hidden widths, respectively. Raw always uses contribution slots.
    unsigned hidden, inter, groups;
    float limit;
    // Optional prompt range in the logical union. Decode experts are already arena slots.
    const std::int32_t* slot_of = nullptr;
    unsigned first = 0;
    // Optional word-aligned FP8 workspace of mxfp4_prompt_bytes.
    // entries covers all slots across the layer. Submit consecutive ranges starting at
    // first=0 on one stream with unchanged input and workspace throughout.
    std::uint8_t* packed_x = nullptr;
    unsigned input_rows = 0, entries = 0;
    // A compact tile indexes intermediate rows by sorted route entry.
    // The down projection still scatters to the original contribution slot.
    unsigned entry_begin = 0, entry_end = 0, act_capacity = 0;
    // Set only after pack_mxfp4_decode_input on this stream. Keep input,
    // workspace and full contribution slot capacity unchanged across passes.
    bool decode_input_ready = false;
};
constexpr unsigned mxfp4_act_rows(unsigned rows, bool compact) {
    return compact && rows > 1024U ? 1024U : rows;
}
constexpr std::size_t mxfp4_prompt_bytes(std::size_t rows, unsigned hidden,
                                         std::size_t entries, unsigned inter) {
    return (rows * hidden + entries * inter) / 32 * 33;
}
// Preflight on the capture device before beginning a FAST graph. All FAST
// submissions also check the selected image before packing or launching.
cudaError_t check_mxfp4_fast_image();
cudaError_t pack_mxfp4_decode_input(Mxfp4Routes view, cudaStream_t stream);
// A subset of a sorted union, carried in launch parameters to avoid a
// separate upload. Indices address begins/experts, never contribution slots.
struct Mxfp4Subset : Mxfp4Routes {
    static constexpr unsigned capacity = 192;
    unsigned char index[capacity];
};
cudaError_t enqueue_mxfp4_subset(const Mxfp4Subset& view, cudaStream_t stream);
// Single union group at first, bounded by *counts in both modes. Both need
// begins, slots and act. Gate needs rows and input, down needs raw.
// When direct is true, arena points directly at its slot;
// when direct is false, the slot is resolved on device via experts[first] (and slot_of if set).
cudaError_t enqueue_mxfp4_stage(Mxfp4Routes view, cudaStream_t stream, bool fast, bool gate, bool direct = true);
// One preselected expert. Arena order is w1 codes/scales then w2 codes/scales.
// Only arena, input, act, raw, hidden, inter and limit are used.
cudaError_t enqueue_mxfp4_squared_row(Mxfp4Routes view, cudaStream_t stream);
cudaError_t enqueue_mxfp4(Mxfp4Routes view, cudaStream_t stream, bool fast = false);

// Single-writer mapped mailbox for zero-sync native subset route publication.
struct SubsetRouteMailbox {
    static constexpr unsigned kMaxExperts = 1024;
    std::uint32_t seq;
    std::uint32_t count;
    std::uint32_t vram_misses;
    std::uint32_t io_misses;
    std::uint32_t error;
    std::uint32_t ids[kMaxExperts];
    std::uint32_t io_miss_groups[kMaxExperts];
};

// Publish routed union metadata and I/O miss list into a mapped host mailbox
// with system-scope release semantics (zero blocking cudaEventSynchronize).
cudaError_t enqueue_mxfp4_subset_publish(
    Mxfp4Routes view,
    const std::uint8_t* const* gpu_ptrs,
    const std::uint8_t* const* vram_ptrs,
    const std::uint32_t* abort_flag,
    unsigned experts,
    std::uint32_t seq,
    SubsetRouteMailbox* mailbox,
    cudaStream_t stream);

// Execute gate+up and down for all routed union groups whose expert_ptrs[id]
// is non-null (VRAM resident or mapped pinned DDR5), skipping null entries.
// Requires full slot-indexed act and raw, all five route arrays and input.
// Leave entry_begin, entry_end and act_capacity zero.
cudaError_t enqueue_mxfp4_ptrs(
    Mxfp4Routes view,
    const std::uint8_t* const* expert_ptrs,
    unsigned experts,
    const std::uint32_t* abort_flag,
    cudaStream_t stream,
    bool fast = false);
} // namespace strix::cuda::core
