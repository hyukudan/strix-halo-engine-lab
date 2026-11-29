#pragma once

#include "prepared_gqa_glue.hpp"

#include "core/row_transforms.hpp"
#include "core/short_convolution.hpp"
#include "ops/norm/norm_device.hpp"
#include "ops/norm/rms_bf16_rows.hpp"

#include <hip/hip_runtime.h>

#include <type_traits>

// HIP body of the grouped decode glue (see prepared_gqa_glue.hpp). Every stage calls the function of its separate
// launch: causal_conv::detail::convolve_channel (decode, one row), ops::norm::clip_head_lanes (the lane tree of
// clip_body), ops::norm::rmsnorm_wave_row (one wave per row of rmsnorm_wave_rows_kernel), and the
// row_transforms functors of the logits projection and of the sinks round. Only the block that owns an element runs it.
namespace strix::attn_core {
namespace glue_detail {

// The thread count of ops::norm::l2_clip_bf16 for a head of this width (device::decode_geometry::head_clip).
constexpr unsigned lane_tree(unsigned width) { return width <= 32U ? 32U : width <= 128U ? 128U : 256U; }
// The J of ops::norm::enqueue_rms_bf16_rows' wave-per-row form for a row of this width.
constexpr unsigned rms_waves(unsigned width) { return width <= 32U ? 1U : width <= 64U ? 2U : width <= 128U ? 4U : 8U; }

template <class Shape, bool Full, bool Check>
__global__ __launch_bounds__(PreparedGqaGluePlan<Shape>::kThreads) void prepared_gqa_glue_kernel(
    const PreparedGqaGlueArgs args, const bool wide) {
    using Plan = PreparedGqaGluePlan<Shape>;
    namespace rt = core::row_transforms;
    static_assert(lane_tree(Shape::kHeadWidth) == Plan::kThreads && lane_tree(Shape::kRelativeWidth) == 32U);
    static_assert(rms_waves(Shape::kHeadWidth) <= 4U);
    __shared__ float reductions[Plan::kThreads];
    const unsigned lane = threadIdx.x;
    const auto block = Plan::block(blockIdx.x);
    const unsigned head = block.head;
    const ops::norm::LogPositionScale scale = Full
        ? ops::norm::LogPositionScale{args.position, Shape::kPositionFloor, Shape::kPositionAlpha}
        : ops::norm::LogPositionScale{};
    const core::ShortConvolution conv_plan{Shape::kKvWidth, Shape::kConvTaps, Full ? Shape::kKvHeads : 0U, 1.0F,
                                           Full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};

    if (block.role == PreparedGqaGlueRole::query_clip) {
        const ops::norm::Bf16HeadClipArgs clip{args.query, args.query_gain, args.query, 1U, Shape::kQueryHeads,
                                               Shape::kHeadWidth, Shape::kAttentionEpsilon, Shape::kQkClip, scale};
        ops::norm::clip_head_lanes<lane_tree(Shape::kHeadWidth)>(clip, head, 0U, reductions, lane);
        if (lane == 0U) {  // the sinks round, one element per query head
            if constexpr (Check) rt::CheckedBf16Round{args.sinks, args.failure}(head);
            else rt::Bf16Round{args.sinks}(head);
        }
    } else if (block.role == PreparedGqaGlueRole::key_chain) {
        const core::causal_conv::Args conv{1U, args.raw_keys, args.key_convolution, Full ? args.dynamic_keys : nullptr,
                                           args.key_history, args.key};
        if (lane < Shape::kHeadWidth)
            core::causal_conv::detail::convolve_channel<Full, true, false, true, core::causal_conv::OrderedOps>(
                conv_plan, conv, Shape::kHeadWidth, std::size_t{head} * Shape::kHeadWidth + lane, 0U, 1U);
        const ops::norm::Bf16HeadClipArgs clip{args.key, nullptr, args.key, 1U, Shape::kKvHeads, Shape::kHeadWidth,
                                               Shape::kAttentionEpsilon, Shape::kQkClip, {}};
        ops::norm::clip_head_lanes<lane_tree(Shape::kHeadWidth)>(clip, head, 0U, reductions, lane);
    } else if (block.role == PreparedGqaGlueRole::value_chain) {
        const core::causal_conv::Args conv{1U, args.raw_values, args.value_convolution,
                                           Full ? args.dynamic_values : nullptr, args.value_history, args.value};
        if (lane < Shape::kHeadWidth)
            core::causal_conv::detail::convolve_channel<Full, true, true, true, core::causal_conv::OrderedOps>(
                conv_plan, conv, Shape::kHeadWidth, std::size_t{head} * Shape::kHeadWidth + lane, 0U, 1U);
        __syncthreads();  // the wave below reads the whole head, written by the other lanes
        if (lane < 32U)
            ops::norm::rmsnorm_wave_row<ops::norm::Bf16OrderedOperandsTraits, rms_waves(Shape::kHeadWidth)>(
                args.value, Shape::kHeadWidth, nullptr, typename ops::norm::Bf16OrderedOperandsTraits::ScaleFormat{},
                Shape::kHeadWidth, args.value_rms_epsilon, args.value,
                Shape::kHeadWidth, head, lane);
    } else {
        const ops::norm::Bf16HeadClipArgs clip{args.relative_features, args.relative_gain, args.relative_features, 1U,
                                               Shape::kQueryHeads, Shape::kRelativeWidth, Shape::kAttentionEpsilon,
                                               Shape::kRelativeClip, scale};
        ops::norm::clip_head_lanes<lane_tree(Shape::kRelativeWidth)>(clip, head, 0U, reductions, lane);
        if (args.relative_image) {
            __syncthreads();  // the logits of this head read all its clipped features
            constexpr unsigned outputs = Shape::kRelativeExtent;
            if constexpr (Shape::kRelativeWidth % 4U == 0U) {
                if (wide) {  // four adjacent outputs per element: the same per-output chain
                    using Wide = rt::ShortBf16Projection<Shape::kRelativeWidth, Check, 4U>;
                    const Wide body{args.relative_features, args.relative_bias, args.relative_logits, outputs,
                                    args.failure};
                    for (unsigned e = lane; e < outputs / 4U; e += Plan::kThreads)
                        body(std::size_t{head} * (outputs / 4U) + e);
                    return;
                }
            }
            using Narrow = rt::ShortBf16Projection<Shape::kRelativeWidth, Check, 1U>;
            const Narrow body{args.relative_features, args.relative_bias, args.relative_logits, outputs, args.failure};
            for (unsigned e = lane; e < outputs; e += Plan::kThreads) body(std::size_t{head} * outputs + e);
        }
    }
}

}  // namespace glue_detail

// Alignment and layout the wide logits form needs (the same test as the separate launch).
template <class Shape>
bool prepared_gqa_glue_wide(const PreparedGqaGlueArgs& args) {
    if constexpr (Shape::kRelativeWidth % 4U != 0U) {
        return false;
    } else {
        using Wide = core::row_transforms::ShortBf16Projection<Shape::kRelativeWidth, false, 4U>;
        return Wide::fits(args.relative_features, args.relative_bias, args.relative_logits, Shape::kRelativeExtent);
    }
}

template <class Shape>
hipError_t enqueue_prepared_gqa_glue(const PreparedGqaGlueArgs& args, hipStream_t stream) {
    using Plan = PreparedGqaGluePlan<Shape>;
    if (!args.query || !args.key || !args.value || !args.raw_keys || !args.raw_values || !args.key_convolution ||
        !args.value_convolution || !args.key_history || !args.value_history || !args.relative_features ||
        !args.sinks || !args.query_gain || !args.relative_gain || !(args.value_rms_epsilon > 0.0F) ||
        (args.full && (!args.dynamic_keys || !args.dynamic_values)) ||
        (args.relative_image && (!args.relative_logits || !args.relative_bias)))
        return hipErrorInvalidValue;
    const bool wide = args.relative_image && prepared_gqa_glue_wide<Shape>(args);
    const auto launch = [&]<bool Full, bool Check> {
        glue_detail::prepared_gqa_glue_kernel<Shape, Full, Check>
            <<<Plan::kBlocks, Plan::kThreads, 0, stream>>>(args, wide);
    };
    if (args.full) {
        if (args.failure) launch.template operator()<true, true>();
        else launch.template operator()<true, false>();
    } else {
        if (args.failure) launch.template operator()<false, true>();
        else launch.template operator()<false, false>();
    }
    return hipGetLastError();
}

}  // namespace strix::attn_core
