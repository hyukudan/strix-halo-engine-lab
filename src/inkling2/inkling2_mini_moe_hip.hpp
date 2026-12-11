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

#include <optional>

namespace strix::inkling2 {

#if defined(__HIPCC__)
// The grouped BF16 router/top-k of one visit, not yet launched: the resident route hook launches it, as the
// sparse plan's carrier (one launch, device_grouped::SparsePlanAfterRoute) when the dispatch takes the sparse
// plan, otherwise alone right before the separate materialization. STRIX_HIP_MOE_ROUTE_PLAN=0: launched at the
// call site as before (two launches).
struct MiniGroupedRoute {
    using Traits = moe::RouteWaveTraits<true, true>;
    moe_core::grouped_microscaled::Schedule schedule;
    unsigned rows;
    const float* input;
    const std::uint16_t* router;
    float* logits;
    const float* bias;
    std::uint32_t* ids;
    float* weights;
    unsigned* status;
    unsigned* arrivals;
    bool tight_router;
    // STRIX_HIP_MOE_ROUTE_KSPLIT=1 (TURBO lever, bit-changing): one CTA per expert, K split over its waves.
    moe_core::RouteProjection projection;
    static bool enabled() {
        static const bool on = envcfg::flag("STRIX_HIP_MOE_ROUTE_PLAN", true, EnvFlagMatch::exact);
        return on;
    }
    bool admits() const {
        return moe_core::grouped_bf16_route_topk_admits(schedule, rows, kHiddenWidth, input, router, logits, bias,
                                                        ids, weights, status, arrivals, tight_router);
    }
    template <class After = moe_core::detail::NoRouteAfter>
    std::optional<hipError_t> enqueue(hipStream_t stream, const After& after = {}) const {
        return moe_core::try_enqueue_grouped_bf16_route_topk<MiniRoutePolicy, detail::MiniMoeMath, Traits, After>(
            schedule, rows, kHiddenWidth, input, router, logits, bias, ids, weights, status, arrivals, stream,
            tight_router, after, projection);
    }
};

struct MiniGroupedSelect {
    unsigned physical;
    moe::RouteTap* tap;
    bool route_ready;
    const MiniGroupedRoute* deferred;
    hipError_t operator()(std::span<const float> logits, std::span<const float> selection_bias,
                          MiniMoeResidentRouteBuffers route, unsigned count, hipStream_t route_stream) const {
        using Traits = moe::RouteWaveTraits<true, true>;
        static const bool grid = strix::envcfg::flag("STRIX_MOE_ROUTE_WAVE_GRID", false, strix::EnvFlagMatch::exact);
        const auto enqueue = grid ? moe_core::enqueue_route_wave_grid<MiniRoutePolicy, detail::MiniMoeMath, Traits>
                                  : moe_core::enqueue_route_wave<MiniRoutePolicy, detail::MiniMoeMath, Traits>;
        const auto status = deferred ? deferred->enqueue(route_stream).value_or(hipErrorInvalidValue)
            : route_ready ? hipSuccess : enqueue(
            logits.data(), selection_bias.data(), route.ids.data(), route.weights.data(),
            route.status.data(), count, route_stream);
        if (status == hipSuccess)
            moe_core::route_tap(physical, count, kExpertsPerToken, kExperts, route.ids.data(),
                                route.weights.data(), route_stream, tap);
        return status;
    }
    // The deferred router/top-k carrying the sparse plan (nullopt: the dispatch runs select + materialize).
    // A route tap (the gate's or the process one) needs the select hook: the fused plan would skip its call.
    std::optional<hipError_t> sparse_plan(const moe_core::device_grouped::Args& args, hipStream_t stream) const {
        if (!deferred || tap || moe_core::route_tap_active() || args.ids != deferred->ids ||
            args.weights != deferred->weights ||
            (args.route_status && args.route_status != deferred->status) || args.rows != deferred->rows ||
            (args.sparse_token_input && args.sparse_token_input != deferred->input))
            return std::nullopt;
        using After = moe_core::device_grouped::SparsePlanAfterRoute<kExperts, kExpertsPerToken>;
        const auto after = After::bind(args, deferred->arrivals,
                                       moe_core::grouped_route_topk_blocks<MiniRoutePolicy>(deferred->projection),
                                       moe_core::kGroupedRouteTopkThreads);
        if (!after) return std::nullopt;
        return deferred->enqueue(stream, *after);
    }
};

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
    moe_core::grouped_microscaled::Schedule schedule = moe_core::grouped_microscaled::Schedule::automatic,
    bool route_ready = false, const MiniGroupedRoute* deferred = nullptr) {
    const MiniGroupedSelect select{physical, tap, route_ready, deferred};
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
    moe_core::grouped_microscaled::Schedule schedule = moe_core::grouped_microscaled::Schedule::automatic,
    bool route_ready = false, const MiniGroupedRoute* deferred = nullptr) {
    return enqueue_mini_hip_resident_moe_for<MiniMoeConfig>(physical, rows, input, router_logits, bias, output, buffers,
                                                            matrices, csr, out, workspace, stream, tap, iu4, integer, schedule, route_ready,
                                                            deferred);
}
#endif

}  // namespace strix::inkling2
