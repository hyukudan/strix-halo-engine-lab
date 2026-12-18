#pragma once

#include <hip/hip_runtime.h>
#include "core/dense_linear.hpp"
#include "core/row_transforms.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_argmax_core.hpp"
#include "strix/core/hip_greedy_output.hpp"

namespace strix::core {

// The tight BF16 sweep writes only this CTA's panel. Apply the same BF16
// boundary and softcap before comparing, including on the last short panel.
template<unsigned Rows>
__global__ __launch_bounds__(128) void bf16_softcap_greedy_panel(
    dense_linear::View matrix, const float* input, unsigned rows, float cap, argmax::Partial* records) {
    constexpr auto format = weight_decode::Format::bf16;
    constexpr unsigned tile = dense_linear::kTightTile<Rows, format>;
    constexpr unsigned panel = hip_greedy_rows_partial_logits;
    __shared__ float logits[Rows * panel];
    __shared__ argmax::Partial scratch[128];
    const unsigned start = blockIdx.x * panel;
    matrix.data += start * matrix.row_bytes;
    matrix.outputs -= start;
    if (matrix.outputs > panel) matrix.outputs = panel;
    for (unsigned block = 0; block * (4U * tile) < matrix.outputs; ++block)
        dense_linear::body<Rows, tile, format, dense_linear::Epilogue::store_tight_rows>(
            matrix, matrix, input, logits, rows, block);
    __syncthreads();
    for (unsigned r = 0; r < rows; ++r) {
        auto best = argmax::empty();
        for (unsigned j = threadIdx.x; j < matrix.outputs; j += blockDim.x) {
            const float value = row_transforms::bf16_softcap(logits[r * matrix.outputs + j], cap);
            best = argmax::choose(best, argmax::load(value, start + j));
        }
        best = argmax::block_argmax<128>(scratch, threadIdx.x, best);
        if (!threadIdx.x) records[std::size_t{r} * gridDim.x + blockIdx.x] = best;
        __syncthreads();
    }
}

inline void enqueue_bf16_softcap_greedy(const float* input, const std::uint16_t* weights, unsigned width,
                                        unsigned outputs, unsigned rows, float cap, ExecutionBufferAddress partials,
                                        hipStream_t stream) {
    if (!input || reinterpret_cast<std::uintptr_t>(input) % 16U || !weights ||
        reinterpret_cast<std::uintptr_t>(weights) % 16U || !width || width % 16U || !outputs ||
        !rows || rows > 16U || !(cap > 0) || !partials.address || partials.address % alignof(argmax::Partial) ||
        partials.bytes < rows * hip_greedy_rows_scratch_bytes(1U, outputs))
        throw std::invalid_argument("invalid BF16 greedy slice");
    const dense_linear::View matrix{reinterpret_cast<const std::uint8_t*>(weights), width, outputs,
                                    std::size_t{width} * sizeof(std::uint16_t)};
    const auto run = [&]<unsigned N>() {
        const dim3 blocks(1U + (outputs - 1U) / hip_greedy_rows_partial_logits);
        STRIX_HIP_LAUNCH_GGL(Wave32, bf16_softcap_greedy_panel<N>, blocks, dim3(128), 0, stream,
            matrix, input, rows, cap, reinterpret_cast<argmax::Partial*>(partials.address));
    };
    if (rows == 1) run.template operator()<1>();
    else if (rows == 2) run.template operator()<2>();
    else if (rows <= 4) run.template operator()<4>();
    else if (rows <= 8) run.template operator()<8>();
    else run.template operator()<16>();
    hip_check(hipGetLastError(), "BF16 greedy slice");
}

} // namespace strix::core
