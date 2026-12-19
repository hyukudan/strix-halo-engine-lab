#pragma once
// Join-map joins of the exact tensor-parallel pass on HIP: the gather of the slots' first rows x maxw words then
// out[rows][cols] = the joined rows (core tp_join kernels), FP32 and the FP16 form that feeds an IU4 GEMV. Launch configs and
// op order are the engines' own; slots, maps, rows are arguments.
// Home: shared (backend core, HIP). Bound by: qwen35 dense HIP exact TP decode (src/qwen35/hip/engine.hip tp_join /
// tp_join_x). Bodies moved unchanged.
#include "strix/hip/legacy_launch.hpp"
#include "strix/pair/gather_fn.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "../core/dense_linear_iu4.hpp"
#include "../core/tp_join.hpp"
#include "int8_g256_wire_hip.hpp"
#include "tp_join_exec_hip.hpp"

namespace strix::xport::tp_join_exec {

__global__ void tp_join_int8_g256_kernel(const std::uint32_t* wslots, std::size_t w_slot_words, std::size_t groups,
                                         unsigned slot_floats, const int* base, const int* stride, unsigned cols,
                                         unsigned rows, float* out) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < std::size_t(rows) * cols;
         i += std::size_t(gridDim.x) * blockDim.x) {
        const unsigned r = unsigned(i / cols), c = unsigned(i % cols);
        const std::size_t idx = std::size_t(base[c]) + std::size_t(r) * unsigned(stride[c]);
        const std::size_t q = idx / slot_floats;
        const std::size_t off = idx - q * slot_floats;
        out[i] = int8_g256_wire::decode_at(wslots + q * w_slot_words, groups, off);
    }
}

__global__ void tp_join16_int8_g256_kernel(const std::uint32_t* wslots, std::size_t w_slot_words, std::size_t groups,
                                           unsigned slot_floats, const int* base, const int* stride, unsigned cols,
                                           unsigned rows, _Float16* xh, bool paired) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < std::size_t(rows) * cols;
         i += std::size_t(gridDim.x) * blockDim.x) {
        const unsigned r = unsigned(i / cols), c = unsigned(i % cols);
        const std::size_t idx = std::size_t(base[c]) + std::size_t(r) * unsigned(stride[c]);
        const std::size_t q = idx / slot_floats;
        const std::size_t off = idx - q * slot_floats;
        xh[paired ? strix::core::iu4_pairs::paired_index(i) : i] =
            static_cast<_Float16>(int8_g256_wire::decode_at(wslots + q * w_slot_words, groups, off));
    }
}

// All-gather of the slots' first rows x maxw words, then out[rows][cols] = the joined rows (join map base / stride).
inline void join_map(const strix::pair::GatherFn& g, hipStream_t stream, float* slots, unsigned slot_floats, const int* base, const int* stride,
                     unsigned maxw, unsigned cols, unsigned rows, float* out, std::uint64_t& calls, std::size_t next_bytes = 0U) {
    swap(g, stream, slots, std::size_t(slot_floats) * 4U, std::size_t(rows) * maxw * 4U, calls, next_bytes);
    const unsigned n = rows * cols;
    STRIX_HIP_LAUNCH(Rdna3Layout, strix::core::tp_join::tp_join_kernel<<<std::min(1024U, (n + 255U) / 256U), 256, 0, stream>>>(slots, base, stride, cols, rows, out));
}

// The FP16 form: this rank's slot converted with prepare's elementwise kernel, the halves gathered, joined into the IU4
// activation rows xh in prepare's placement.
inline void join_map_f16(const strix::pair::GatherFn& g, hipStream_t stream, const float* own_slot, _Float16* hslots, unsigned rank, unsigned slot_floats,
                         const int* base, const int* stride, unsigned maxw, unsigned cols, unsigned rows, _Float16* xh, std::uint64_t& calls,
                         std::size_t next_bytes = 0U) {
    const std::size_t words = std::size_t(rows) * maxw;
    STRIX_HIP_LAUNCH(Rdna3Layout, strix::core::dense_iu4::to_f16_kernel<0><<<64, 256, 0, stream>>>(own_slot, hslots + std::size_t(rank) * slot_floats, words));
    swap(g, stream, hslots, std::size_t(slot_floats) * 2U, words * 2U, calls, next_bytes);
    const unsigned n = rows * cols;
    STRIX_HIP_LAUNCH(Rdna3Layout, strix::core::tp_join::tp_join16_kernel<<<std::min(1024U, (n + 255U) / 256U), 256, 0, stream>>>(hslots, base, stride, cols, rows, xh,
                                                                                                strix::core::dense_iu4::scalar_x()));
}

// INT8_G256 form (opt-in via STRIX_TP2_WIRE_INT8 / turbo): packs this rank's `rows * maxw` FP32 share into `wslots`
// ([2][wire_words(slot_floats)] uint32_t words), swaps, and joins directly into FP32 `out[rows][cols]`.
inline void join_map_int8_g256(const strix::pair::GatherFn& g, hipStream_t stream, const float* own_slot, std::uint32_t* wslots,
                               unsigned rank, unsigned slot_floats, const int* base, const int* stride, unsigned maxw, unsigned cols,
                               unsigned rows, float* out, std::uint64_t& calls, std::size_t next_bytes = 0U) {
    namespace xiw = strix::xport::int8_g256_wire;
    const std::size_t words = std::size_t(rows) * maxw;
    const std::size_t w_slot_words = xiw::contract::wire_words(slot_floats);
    const std::size_t w_bytes = xiw::contract::wire_bytes(words);
    const std::size_t groups = xiw::contract::groups(words);
    if (xiw::enqueue_pack(own_slot, wslots + std::size_t(rank) * w_slot_words, words, stream) != hipSuccess)
        throw std::runtime_error("tp join map: INT8_G256 pack");
    swap(g, stream, wslots, w_slot_words * sizeof(std::uint32_t), w_bytes, calls, next_bytes);
    const unsigned n = rows * cols;
    STRIX_HIP_LAUNCH(Rdna3Layout, tp_join_int8_g256_kernel<<<std::min(1024U, (n + 255U) / 256U), 256, 0, stream>>>(
        wslots, w_slot_words, groups, slot_floats, base, stride, cols, rows, out));
}

// INT8_G256 -> FP16 IU4 activation placement (2x smaller than FP16 wire, 4x smaller than FP32).
inline void join_map_f16_int8_g256(const strix::pair::GatherFn& g, hipStream_t stream, const float* own_slot, std::uint32_t* wslots,
                                   unsigned rank, unsigned slot_floats, const int* base, const int* stride, unsigned maxw, unsigned cols,
                                   unsigned rows, _Float16* xh, std::uint64_t& calls, std::size_t next_bytes = 0U) {
    namespace xiw = strix::xport::int8_g256_wire;
    const std::size_t words = std::size_t(rows) * maxw;
    const std::size_t w_slot_words = xiw::contract::wire_words(slot_floats);
    const std::size_t w_bytes = xiw::contract::wire_bytes(words);
    const std::size_t groups = xiw::contract::groups(words);
    if (xiw::enqueue_pack(own_slot, wslots + std::size_t(rank) * w_slot_words, words, stream) != hipSuccess)
        throw std::runtime_error("tp join map: INT8_G256 f16 pack");
    swap(g, stream, wslots, w_slot_words * sizeof(std::uint32_t), w_bytes, calls, next_bytes);
    const unsigned n = rows * cols;
    STRIX_HIP_LAUNCH(Rdna3Layout, tp_join16_int8_g256_kernel<<<std::min(1024U, (n + 255U) / 256U), 256, 0, stream>>>(
        wslots, w_slot_words, groups, slot_floats, base, stride, cols, rows, xh, strix::core::dense_iu4::scalar_x()));
}

}  // namespace strix::xport::tp_join_exec
