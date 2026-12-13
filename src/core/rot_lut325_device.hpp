#pragma once

// Common Wave32/warp32 weight walk. The backend supplies register LUT
// access, exchange and conversion, and instantiates this schedule once.
#include "strix/core/rot_lut325_launch.hpp"
#include "moe_core/rot_lut325_device.hpp"

#include <bit>

namespace strix::core::rot_lut325::device {

inline constexpr unsigned kWaves = 4;
inline constexpr unsigned kThreads = kWaves * kLanes;

template <class Ops, unsigned D>
__device__ __forceinline__ float butterfly(float x, unsigned lane) {
    const float other = Ops::template peer<D>(x);
    return lane & D ? other - x : x + other;
}

template <class Ops>
__device__ __forceinline__ float half_transform(float x, unsigned lane) {
    x = butterfly<Ops, 1>(x, lane);
    x = butterfly<Ops, 2>(x, lane);
    x = butterfly<Ops, 4>(x, lane);
    x = butterfly<Ops, 8>(x, lane);
    return butterfly<Ops, 16>(x, lane);
}

// One wave per input group, shared across every output and routed slot.
// Write [input, step, quartet, lane-within-row, 4] so the projection's
// float4 reads are adjacent (or identical for lanes in different rows).
template <class Ops>
__global__ void prepare(const float* input, float* rotated, unsigned groups, unsigned lanes) {
    const unsigned g = blockIdx.x * kWaves + threadIdx.x / kLanes;
    if (g >= groups) return;
    const unsigned lane = threadIdx.x % kLanes;
    const std::size_t first = (std::size_t{blockIdx.y} * groups + g) * kGroup;
    const float lo = input[first + lane], hi = input[first + lane + 32];
    const float a = half_transform<Ops>(negative(lane) ? -lo : lo, lane);
    const float b = half_transform<Ops>(negative(lane + 32) ? -hi : hi, lane);
    const unsigned within = g & (lanes - 1);
    const auto at = first - within * kGroup + ((lane / 4) * lanes + within) * 4 + lane % 4;
    rotated[at] = (a + b) * 0.125F;
    rotated[at + 32 * lanes] = (a - b) * 0.125F;
}

struct Work {
    const std::uint8_t* tiles;
    const float4* rotated;
    const std::uint32_t* ids;
    float* projected;
    unsigned rows, experts, inputs, lane_shift, steps, panels, top_k;
    bool slot_inputs;
};

template <unsigned Rows>
__device__ __forceinline__ void apply(float (&sum)[Rows], float4 w, const float4* a,
                                      unsigned stride, unsigned active) {
    #pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        // A partial tile reuses an in-range address. Only live rows are
        // committed. No per-operand branch or padded activation allocation.
        const unsigned row = Rows <= 2 || r < active ? r : 0U;
        const float4 x = a[std::size_t{row} * stride];
        float dot = fmaf(w.x, x.x, sum[r]);
        dot = fmaf(w.y, x.y, dot);
        dot = fmaf(w.z, x.z, dot);
        sum[r] = fmaf(w.w, x.w, dot);
    }
}

template <class Ops, unsigned Rows>
__device__ __forceinline__ void strip(const Ops& ops, float (&sum)[Rows], unsigned pairs, float scale,
                                       const float4* a, unsigned lanes, unsigned stride, unsigned active) {
    const float4 x = ops.template lookup<false>(pairs, scale);
    const float4 y = ops.template lookup<true>(pairs >> 2U, scale);
    apply(sum, x, a, stride, active);
    apply(sum, y, a + lanes, stride, active);
}

template <class Ops, unsigned Rows>
__device__ __forceinline__ void half_group(const Ops& ops, float (&sum)[Rows], unsigned a, unsigned b,
                                            unsigned c, float scale, const float4* x, unsigned lanes,
                                            unsigned stride, unsigned active) {
    // Bound code size for wide verification windows. Do not index a
    // register array dynamically, which can create a private stack.
    const unsigned d = fourth(a, b, c);
    constexpr unsigned unroll = Rows > 4 ? 1 : 4;
    #pragma unroll unroll
    for (unsigned p = 0; p < 4; ++p) {
        const unsigned code = a;
        a = b;
        b = c;
        c = d;
        strip(ops, sum, code, scale, x + 2 * p * lanes, lanes, stride, active);
    }
}

template <class Ops, unsigned D, unsigned Rows>
__device__ __forceinline__ void reduce(float (&sum)[Rows], unsigned lanes) {
    if (lanes > D) {
        #pragma unroll
        for (unsigned r = 0; r < Rows; ++r) sum[r] += Ops::template peer<D>(sum[r]);
    }
}

// One wave owns 32/L output rows. Each lane loads 16 + 8 + 2 bytes
// exactly once per K step, then reuses the weights for the live rows.
// Only routed visits index the expert bank. An invalid id poisons the
// projection without permitting an out-of-range read.
template <class Ops, unsigned Rows, bool Routed>
__global__ void project(Work w) {
    unsigned panel = blockIdx.x * kWaves + threadIdx.x / kLanes;
    if constexpr (Rows == 1) panel = Ops::uniform_panel(panel);
    if (panel >= w.panels) return;
    const unsigned lanes = 1U << w.lane_shift;
    const unsigned lane = threadIdx.x % kLanes, within = lane & (lanes - 1);
    const unsigned visit = Routed ? blockIdx.y : 0U;
    const unsigned expert = Routed ? w.ids[visit] : 0U;
    const unsigned input = Routed ? (w.slot_inputs ? visit : visit / w.top_k) : 0U;
    const unsigned stride = w.steps * lanes * 16;
    const unsigned row = (panel << (5U - w.lane_shift)) + (lane >> w.lane_shift);
    const std::size_t at = std::size_t{visit} * w.rows + row;
    if (Routed && expert >= w.experts) {
        if (!within) w.projected[at] = __int_as_float(0x7fc00000);
        return;
    }
    const auto* tile = w.tiles + (std::size_t{expert} * w.panels + panel) * w.steps * kTileBytes;
    const auto* x = w.rotated + std::size_t{input} * stride + within;
    float sum[Rows]{};
    const Ops ops(lane);
    #pragma unroll 1
    for (unsigned step = 0; step < w.steps; ++step) {
        const auto* t = tile + std::size_t{step} * kTileBytes;
        const uint4 a = reinterpret_cast<const uint4*>(t)[lane];
        const uint2 b = reinterpret_cast<const uint2*>(t + 16 * kLanes)[lane];
        const unsigned f = reinterpret_cast<const std::uint16_t*>(t + kScaleOffset)[lane];
        const float scale = Ops::widen(half_bits(f)) * kUnit;
        const auto* v = x + step * lanes * 16;
        half_group(ops, sum, a.x, a.y, a.z, scale, v, lanes, stride, w.inputs);
        half_group(ops, sum, a.w, b.x, b.y, scale, v + 8 * lanes, lanes, stride, w.inputs);
    }
    reduce<Ops, 1>(sum, lanes);
    reduce<Ops, 2>(sum, lanes);
    reduce<Ops, 4>(sum, lanes);
    reduce<Ops, 8>(sum, lanes);
    reduce<Ops, 16>(sum, lanes);
    if (!within) {
        #pragma unroll
        for (unsigned r = 0; r < Rows; ++r)
            if (Rows == 1 || r < w.inputs) w.projected[at + std::size_t{r} * w.rows] = sum[r];
    }
}

template <class Ops, class Runtime>
typename Runtime::Error launch(const Launch& a, typename Runtime::Stream stream) {
    using Grid = typename Runtime::Grid;
    const auto p = a.checked_plan();
    if (!p) return Runtime::invalid;
    const auto s = a.shape;
    prepare<Ops><<<Grid((s.groups() + kWaves - 1) / kWaves, p.input_rows), kThreads, 0, stream>>>(
        a.x.data(), a.scratch.data(), s.groups(), s.lanes());
    if (const auto status = Runtime::last_error(); status != Runtime::success) return status;
    const bool combine = !a.routes.coefficients.empty();
    const Work w{a.image.data(), reinterpret_cast<const float4*>(a.scratch.data()), a.routes.ids.data(),
                 combine ? a.scratch.data() + p.x_floats : a.output.data(),
                 s.rows, s.experts, a.inputs, static_cast<unsigned>(std::countr_zero(s.lanes())),
                 p.steps, p.panels, p.top_k, a.routes.slot_inputs};
    const Grid grid(1 + (p.panels - 1) / kWaves, p.top_k ? p.projections : 1);
    if (p.top_k) project<Ops, 1, true><<<grid, kThreads, 0, stream>>>(w);
    else if (a.inputs == 1) project<Ops, 1, false><<<grid, kThreads, 0, stream>>>(w);
    else if (a.inputs == 2) project<Ops, 2, false><<<grid, kThreads, 0, stream>>>(w);
    else if (a.inputs <= 4) project<Ops, 4, false><<<grid, kThreads, 0, stream>>>(w);
    else if (a.inputs <= 8) project<Ops, 8, false><<<grid, kThreads, 0, stream>>>(w);
    else project<Ops, 16, false><<<grid, kThreads, 0, stream>>>(w);
    if (const auto status = Runtime::last_error(); status != Runtime::success || !combine) return status;
    moe_core::rot_lut325::combine<Ops><<<Grid(1 + (s.rows - 1) / kThreads, a.inputs), kThreads, 0, stream>>>(
        w.projected, a.routes.coefficients.data(), a.output.data(), p.top_k, s.rows);
    return Runtime::last_error();
}

}  // namespace strix::core::rot_lut325::device
