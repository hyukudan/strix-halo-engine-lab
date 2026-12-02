#pragma once

#include "core/residual_mix.hpp"
#include "core/short_convolution.hpp"
#include "strix/exec/route_counters.hpp"

namespace strix::core::causal_conv {
namespace detail {

template <bool RoundConv, class Ops, class Add>
__global__ __launch_bounds__(LaunchPlan::threads) void convolve_add_kernel(
    ShortConvolution plan, Args args, Add add) {
    const auto first = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const auto stride = std::size_t{gridDim.x} * blockDim.x;
    for (auto channel = first; channel < plan.channels; channel += stride) {
        convolve_channel<false, true, RoundConv, false, Ops>(plan, args, plan.channels, channel, 0U, 1U);
        // The same thread owns the convolution, history and residual
        // element through both stores.
        add(channel);
    }
}

template <bool RoundConv, class Ops, class History, class Add>
__global__ void convolve_lanes_add_kernel(ShortConvolution plan, LaneArgs<History> args, Add add) {
    convolve_lane_rows<false, RoundConv, false, Ops>(plan, args, 0U, add);
}

}  // namespace detail

// One row and static tap weights. Only exact in-place add aliases are allowed
// (sum may be convolution output or residual). The convolution output must
// stay disjoint from the residual, input, weights and history. All remaining
// pairs of write and read ranges must be disjoint.
template <bool RoundConv, class Ops = IncumbentOps>
hipError_t launch_with_residual(const ShortConvolution& plan, const Args& args, const float* residual,
                                float* sum, bool convolution_first, bool round_sum, hipStream_t stream) {
    if (args.rows != 1U || plan.dynamic_groups != 0U || !valid(plan, args) || !residual || !sum ||
        args.output == residual) return hipErrorInvalidValue;
    const float* lhs = convolution_first ? args.output : residual;
    const float* rhs = convolution_first ? residual : args.output;
    const auto blocks = launch_plan(plan, args).channel_blocks;
    if (round_sum) {
        const residual_mix::detail::AddRound add{lhs, rhs, sum};
        detail::convolve_add_kernel<RoundConv, Ops><<<blocks, LaunchPlan::threads, 0, stream>>>(plan, args, add);
    } else {
        const pointwise::Add add{lhs, rhs, sum};
        detail::convolve_add_kernel<RoundConv, Ops><<<blocks, LaunchPlan::threads, 0, stream>>>(plan, args, add);
    }
    const auto status = hipGetLastError();
    if (status == hipSuccess) exec::record_fusion_site(exec::FusionSite::scalar_conv_add);
    return status;
}

// Each lane (or the head of a taped window) owns both operations on the
// same element. Padding still writes its transient rows, as in the split
// chain. Input, weights, history and tape are disjoint from residual and
// sum. The two add operands are disjoint. Sum may exactly alias either.
template <bool RoundConv, class Ops = IncumbentOps, class History>
hipError_t launch_lanes_with_residual(const ShortConvolution& plan, const LaneArgs<History>& args,
                                      residual_mix::AddArgs add, hipStream_t stream) {
    if (!valid_lanes(plan, args) || plan.dynamic_groups != 0U || !add.lhs || !add.rhs || !add.output ||
        (add.lhs == args.output) == (add.rhs == args.output) ||
        add.elements / args.lanes != plan.channels || add.elements % args.lanes != 0U ||
        args.input == add.output) return hipErrorInvalidValue;
    const Args shape{args.lanes, args.input, args.static_weights, nullptr, nullptr, args.output};
    const dim3 grid(launch_plan(plan, shape).channel_blocks, args.lanes);
    if (add.round_bf16) {
        const residual_mix::detail::AddRound tail{add.lhs, add.rhs, add.output};
        detail::convolve_lanes_add_kernel<RoundConv, Ops><<<grid, LaunchPlan::threads, 0, stream>>>(plan, args, tail);
    } else {
        const pointwise::Add tail{add.lhs, add.rhs, add.output};
        detail::convolve_lanes_add_kernel<RoundConv, Ops><<<grid, LaunchPlan::threads, 0, stream>>>(plan, args, tail);
    }
    const auto status = hipGetLastError();
    if (status == hipSuccess) exec::record_fusion_site(exec::FusionSite::lane_conv_add);
    return status;
}

}  // namespace strix::core::causal_conv
