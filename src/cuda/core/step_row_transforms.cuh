#pragma once

#include "core/row_transforms.hpp"
#include "mix_cuda.cuh"
#include "step_rows.cuh"

namespace strix::cuda::core::step_row_transforms {

namespace mix = ::strix::core::residual_mix;
namespace pointwise = ::strix::core::pointwise;
namespace transforms = ::strix::core::row_transforms;

template <unsigned Width>
__global__ void bank_kernel(mix::NormalizePairArgs pair, StepRows<Width> rows) {
    if (!rows.valid(blockIdx.x)) return;
    __shared__ float scratch[mix::detail::kThreads];
    mix::detail::normalize_rows(blockIdx.y == 0U ? pair.first : pair.second, scratch);
}

template <unsigned Width, unsigned Threads>
__global__ void clip_kernel(ops::norm::Bf16HeadClipArgs args, StepRows<Width> rows) {
    __shared__ float scratch[Threads];
    ops::norm::clip_body(args, scratch, rows);
}

template <class Transform>
struct Offset {
    Transform transform;
    std::size_t first;
    __device__ void operator()(std::size_t i) const { transform(first + i); }
};

template <unsigned Width, class Transform>
__global__ void pointwise_kernel(StepRows<Width> rows, std::size_t elements, Transform transform) {
    const unsigned row = blockIdx.y;
    if (!rows.valid(row)) return;
    pointwise::visit_elements<true>(elements, Offset<Transform>{transform, row * elements});
}

template <unsigned Width, class Projection>
__global__ void relative_kernel(Projection a, StepRows<Width> rows) {
    const unsigned row = blockIdx.y;
    if (!rows.valid(row)) return;
    const auto elements = std::size_t{a.heads} * a.relative_extent;
    pointwise::visit_elements<true>(elements, transforms::ShortBf16Projection<16>{
        a.input + std::size_t{row} * a.heads * 16U, a.weights, a.output + row * elements, a.relative_extent});
}

}  // namespace strix::cuda::core::step_row_transforms
