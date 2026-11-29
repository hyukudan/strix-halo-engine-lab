// deepseek41 CUDA layer core: A8 activations and the Q8_0 x A8 sites (ds41-exact-v1, bitwise the host reference).

#include "../../core/dense/q8_a8_packed.cuh"
#include "ds41_cuda_common.cuh"

#include "strix/cuda/ds41_core.hpp"

namespace strix::ds41::cuda {
namespace {

namespace dense = ::strix::cuda::core::dense;
using detail::require;

}  // namespace

void enqueue_quantize_a8(const QuantizeA8View& v, cudaStream_t stream) {
    const std::uint32_t x_stride = v.x_stride ? v.x_stride : v.width, out_stride = v.out.stride ? v.out.stride : v.width;
    require(v.width % 32U == 0 && v.width > 0 && v.rows > 0 && out_stride % 32U == 0 && out_stride >= v.width, "A8 geometry");
    STRIX_CUDA_CHECK(dense::launch_quantize_a8(v.x, v.rows, v.width / 32U, x_stride, v.out.codes, v.out.deltas,
                                              v.out.sums, out_stride, stream));
}

void enqueue_q8_0_a8(const Q8A8View& v, cudaStream_t stream) {
    if (v.tiled.codes) {
        enqueue_q8_0_a8_tiled(v, stream);
        return;
    }
    const std::uint32_t width = v.width ? v.width : v.weight.width, per_group = v.per_group ? v.per_group : v.count;
    const std::uint32_t out_stride = v.out_stride ? v.out_stride : v.count;
    require(width % 32U == 0 && width > 0 && v.k_offset % 32U == 0 && v.k_offset + width <= v.weight.width && v.count > 0 &&
                v.first + v.count <= v.weight.rows && v.count % per_group == 0 && v.x.rows > 0 && v.x.stride % 32U == 0,
            "Q8_0 x A8 geometry");
    require((v.count / per_group - 1U) * width + width <= v.x.stride, "Q8_0 x A8 activation stride");
    require(reinterpret_cast<std::uintptr_t>(v.weight.data) % 16U == 0 && v.weight.row_bytes() % 16U == 0 &&
                (v.k_offset / 32U * 34U) % 16U == 0 && reinterpret_cast<std::uintptr_t>(v.x.codes) % 16U == 0,
            "Q8_0 x A8 alignment (16-byte weight rows and activation codes)");
    STRIX_CUDA_CHECK(dense::launch_packed_q8_a8(
        {v.weight.data, v.weight.row_bytes(), v.first, v.count, per_group, v.k_offset, width, v.x.codes, v.x.deltas,
         v.x.rows, v.x.stride, v.out, out_stride, v.accumulate}, stream));
}

}  // namespace strix::ds41::cuda
