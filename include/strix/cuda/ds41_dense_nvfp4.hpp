#pragma once

// deepseek41 CUDA binding of the shared nvfp4-a8-v1 core (strix/cuda/core/nvfp4_a8.hpp): the dense Q8_0 projections of
// a layer converted at load into NVFP4 images (converter nvfp4-rtn-g16-ts-amax) and their rows GEMV on the A8 rows the
// exact route already produces (codes [row][stride], deltas [row][stride / 32]). Only the weights change form; this is
// a TURBO-class onfly route (bits differ from the exact Q8_0 route, quality gate not run), opt in only.
//
// A site is up to two source tensors concatenated row-wise (q_a + kv, shared gate + up), as the tiled Q8_0 form: one
// image buffer with every row, one tensor scale per source tensor.

#include "strix/cuda/ds41_common.hpp"
#include "strix/cuda/ds41_core.hpp"

#include <cstdint>
#include <span>

namespace strix::ds41::cuda {

// Dense onfly mode of a LayerCore (--dense-nvfp4-onfly).
enum class DenseOnfly : std::uint8_t {
    off,   // tiled Q8_0 only (the exact route)
    keep,  // tiled Q8_0 and NVFP4 images: decode steps read the images, prompt steps the Q8_0 forms
    free,  // NVFP4 images only (no Q8_0 dense forms in VRAM): every step reads the images, run() is refused
};
[[nodiscard]] const char* dense_onfly_name(DenseOnfly mode) noexcept;

struct Nvfp4Dense {
    static constexpr std::uint32_t kMaxSegments = 2;
    const std::uint8_t* codes = nullptr;   // [rows][width / 2]
    const std::uint8_t* scales = nullptr;  // [rows][width / 16]
    std::uint32_t rows = 0, width = 0, segments = 0;
    std::uint32_t segment_end[kMaxSegments]{};  // first row after source tensor m
    float tensor_scale[kMaxSegments]{};
    [[nodiscard]] bool empty() const noexcept { return codes == nullptr; }
};

struct Nvfp4DenseBuffer {
    DeviceBuffer<std::uint8_t> codes, scales;
    Nvfp4Dense image;
    // From GGUF Q8_0 rows in device memory: the source tensors' rows concatenated (tensor_rows[m] rows each, width
    // values per row). Synchronises `stream` once per source tensor (the converter reads its amax). scratch: one
    // device float.
    void convert(const std::uint8_t* q8, std::span<const std::uint32_t> tensor_rows, std::uint32_t width, float* scratch,
                 cudaStream_t stream);
    [[nodiscard]] Nvfp4Dense view() const noexcept { return image; }
    [[nodiscard]] std::size_t bytes() const noexcept { return codes.size() + scales.size(); }
};

// out[r * out_stride + o] = nvfp4-a8-v1 dot of image row (first + o) with the A8 row r of x, o in [0, count). With
// per_group, output o reads the activation columns [(o / per_group) * width, + width) (the grouped attn_output_a);
// otherwise columns [0, width). x.width is ignored; x.stride is the row stride of codes (deltas: stride / 32).
struct Nvfp4A8View {
    Nvfp4Dense weight;
    std::uint32_t first = 0, count = 0, per_group = 0;
    A8Rows x;
    float* out = nullptr;
    std::uint32_t out_stride = 0;  // 0 = count
};
void enqueue_nvfp4_a8(const Nvfp4A8View& view, cudaStream_t stream);

// Shared expert on NVFP4 images: gate_up (gate rows then up rows, [2 inter][hidden]) -> SwiGLU clamped + A8 (the exact
// route's enqueue_swiglu_a8) -> down ([hidden][inter]). Reads view.x, limit, out, out_stride and workspace
// (shared_expert_workspace_bytes); the Q8_0 weights of the view are not read.
void enqueue_shared_expert_nvfp4(const SharedExpertView& view, const Nvfp4Dense& gate_up, const Nvfp4Dense& down,
                                 cudaStream_t stream);

}  // namespace strix::ds41::cuda
