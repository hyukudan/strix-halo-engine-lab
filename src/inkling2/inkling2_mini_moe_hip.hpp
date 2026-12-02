#pragma once

#include "inkling2_mini_expert_hip.hpp"
#include "inkling2_mini_moe.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "moe_core/grouped_integer_projection.hpp"
#endif

#if defined(__HIPCC__)
#include "moe_core/route_wave_kernel.hpp"
#include "moe_core/route_tap_hip.hpp"
#include "strix/env_flags.hpp"
#endif

namespace strix::inkling2 {

#if defined(__HIPCC__)
// Config = MiniMoeNarrowConfig dispatches a narrow expert image (every layer NVFP4); the checkpoint entry below is unchanged.
template <class Config>
inline hipError_t enqueue_mini_hip_resident_moe_for(
    unsigned physical, unsigned rows, std::span<const float> input,
    std::span<const float> router_logits, std::span<const float> bias, std::span<float> output,
    MiniMoeResidentRouteBuffers buffers, std::span<const MiniMoeExpert> matrices,
    moe_core::device_grouped::CsrTables csr, moe_core::device_grouped::Output out,
    MiniMoeWorkspace workspace, hipStream_t stream, moe::RouteTap* tap = nullptr,
    moe_core::grouped_iu4a4::Selection iu4 = {},
    moe_core::grouped_integer_projection::Override<Config> integer = {},
    moe_core::grouped_microscaled::Schedule schedule = moe_core::grouped_microscaled::Schedule::automatic) {
    const auto select = [physical, tap](std::span<const float> logits, std::span<const float> selection_bias,
                           MiniMoeResidentRouteBuffers route, unsigned count, hipStream_t route_stream) {
        using Traits = moe::RouteWaveTraits<true, true>;
        static const bool grid = strix::envcfg::flag("STRIX_MOE_ROUTE_WAVE_GRID", false, strix::EnvFlagMatch::exact);
        const auto enqueue = grid ? moe_core::enqueue_route_wave_grid<MiniRoutePolicy, detail::MiniMoeMath, Traits>
                                  : moe_core::enqueue_route_wave<MiniRoutePolicy, detail::MiniMoeMath, Traits>;
        const auto status = enqueue(
            logits.data(), selection_bias.data(), route.ids.data(), route.weights.data(),
            route.status.data(), count, route_stream);
        if (status == hipSuccess)
            moe_core::route_tap(physical, count, kExpertsPerToken, kExperts, route.ids.data(),
                                route.weights.data(), route_stream, tap);
        return status;
    };
    return mini_grouped::enqueue_resident<Config, MiniHipMoeBackend>(
        physical, rows, input, router_logits, bias, output, buffers, matrices, csr, out, workspace, stream,
        mini_grouped::LogitExtent::exact, select, moe_core::grouped_microscaled::Decode::reference,
        moe_core::grouped_w4a4::Activations::bf16, schedule, iu4,
        moe_core::grouped_microscaled::Form::bf16_tile, false, integer);
}

inline hipError_t enqueue_mini_hip_resident_moe(
    unsigned physical, unsigned rows, std::span<const float> input,
    std::span<const float> router_logits, std::span<const float> bias, std::span<float> output,
    MiniMoeResidentRouteBuffers buffers, std::span<const MiniMoeExpert> matrices,
    moe_core::device_grouped::CsrTables csr, moe_core::device_grouped::Output out,
    MiniMoeWorkspace workspace, hipStream_t stream, moe::RouteTap* tap = nullptr,
    moe_core::grouped_iu4a4::Selection iu4 = {},
    moe_core::grouped_integer_projection::Override<MiniMoeConfig> integer = {},
    moe_core::grouped_microscaled::Schedule schedule = moe_core::grouped_microscaled::Schedule::automatic) {
    return enqueue_mini_hip_resident_moe_for<MiniMoeConfig>(physical, rows, input, router_logits, bias, output, buffers,
                                                            matrices, csr, out, workspace, stream, tap, iu4, integer, schedule);
}
#endif

}  // namespace strix::inkling2
