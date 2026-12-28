#include "../../core/dense/q8_a8_rows.cuh"
#include "ds41_cuda_common.cuh"
#include "strix/cuda/ds41_prefill_q8.hpp"

namespace strix::ds41::cuda::pk {
namespace rows_core = ::strix::cuda::core::dense::q8_rows;
using detail::require;

bool q8_0_a8_rows_supported(const Q8A8View& v) {
    return rows_core::supported(v);
}

void enqueue_q8_0_a8_rows(const Q8A8View& v, cudaStream_t stream) {
    if (rows_core::try_enqueue(v, stream)) return;
    Q8A8View t = v;
    t.split = 1;
    enqueue_q8_0_a8_tiled(t, stream);
}

namespace {
std::size_t align256(std::size_t n) { return (n + 255U) / 256U * 256U; }
}  // namespace

void enqueue_shared_expert(const SharedExpertView& v, cudaStream_t stream) {
    if (!v.gate_up_tiled.codes) {
        cuda::enqueue_shared_expert(v, stream);
        return;
    }
    const std::uint32_t rows = v.x.rows, inter = v.gate_up_tiled.rows / 2U, hidden = v.gate_up_tiled.width;
    require(rows > 0 && v.workspace && v.x.width == hidden && v.down_tiled.codes && v.down_tiled.rows == hidden && v.down_tiled.width == inter,
            "shared expert geometry");
    // the workspace layout of shared_expert_workspace_bytes: [row][gate | up] floats, then the A8 of the activation
    auto* p = static_cast<std::uint8_t*>(v.workspace);
    const std::size_t f = align256(2U * std::size_t{rows} * inter * 4U), c = align256(std::size_t{rows} * inter),
                      g = align256(std::size_t{rows} * inter / 32U * 4U);
    float* gate = reinterpret_cast<float*>(p);
    const A8Rows act{reinterpret_cast<std::int8_t*>(p + f), reinterpret_cast<float*>(p + f + c), reinterpret_cast<std::int32_t*>(p + f + c + g),
                     rows, inter, inter};
    Q8A8View gu;
    gu.tiled = v.gate_up_tiled;
    gu.count = 2U * inter;
    gu.x = v.x;
    gu.out = gate;
    enqueue_q8_0_a8_rows(gu, stream);
    enqueue_swiglu_a8({gate, gate + inter, rows, inter, 2U * inter, v.limit, nullptr, act}, stream);
    Q8A8View d;
    d.tiled = v.down_tiled;
    d.count = hidden;
    d.x = act;
    d.out = v.out;
    d.out_stride = v.out_stride ? v.out_stride : hidden;
    enqueue_q8_0_a8_rows(d, stream);
}

}  // namespace strix::ds41::cuda::pk
