#pragma once

// Shared CUDA bodies of the serial-lane route projection (plan and forms: src/moe_core/route_serial_plan.hpp; chain
// contract: include/strix/moe/route_project.hpp, RouteLaneDot<Acc, 1>). One kernel family for every CUDA engine whose
// router logit is that one-lane chain. The engine declares:
//   Acc   the chain step (strix::moe::RouteAccFma / RouteAccMulAdd);
//   W     the weight element: `type` (std::uint16_t or float) and `widen(type)`, an exact conversion to float;
//   Store its epilogue, called once per logit as store(row, expert, z) (score transform, selection key, flags);
//   Hidden the model's input width (a compile-time constant: the bodies' address arithmetic folds as in the
//   per-model kernels they replace).
// Weights are [experts][Hidden] row-major, x is [rows][Hidden]. Callers compile with --fmad=false (the producers do).

#include "moe_core/route_serial_plan.hpp"
#include "strix/moe/route_project.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::route {

namespace mc = ::strix::moe_core;

struct WeightF16 {
    using type = std::uint16_t;
    __device__ __forceinline__ static float widen(type h) { return __half2float(__ushort_as_half(h)); }
};
struct WeightBF16 {
    using type = std::uint16_t;
    __device__ __forceinline__ static float widen(type h) { return __uint_as_float(static_cast<unsigned>(h) << 16U); }
};
struct WeightF32 {
    using type = float;
    __device__ __forceinline__ static float widen(type v) { return v; }
};

// Staged form (rows <= 4, 16-bit weights): block (expert group, row). Shared rows of Wd = k / 2 + 1 words (the weight
// pairs + 1): lane e reads its own row without bank conflicts. The next chunk's weights and x sit in registers. One
// block's time is about (Hidden / k) x the latency of the chunk loads it waits for, so k is wide (256: 16 waits at
// 4096 inputs). Plain (coherent) global loads.
template <class Acc, class W, unsigned Hidden, class Store>
__global__ __launch_bounds__(mc::RouteSerialStaged::threads) void route_serial_staged(
    const float* x, const typename W::type* w, Store store) {
    constexpr unsigned hidden = Hidden;
    using S = mc::RouteSerialStaged;
    static_assert(sizeof(typename W::type) == 2, "route_serial_staged: 16-bit weights");
    constexpr unsigned C = S::k, E = S::experts, Wd = C / 2 + 1, Q = E * (C / 2) / S::threads, XQ = C / S::threads;
    static_assert(C % S::threads == 0 && E * (C / 2) % S::threads == 0);
    __shared__ std::uint32_t sw[E * Wd];
    __shared__ float sx[C];
    const unsigned t = threadIdx.x, e0 = blockIdx.x * E, r = blockIdx.y;
    const float* xr = x + static_cast<std::size_t>(r) * hidden;
    constexpr std::size_t pairs = hidden / 2U;
    const auto* rows = reinterpret_cast<const std::uint32_t*>(w + static_cast<std::size_t>(e0) * hidden);
    std::uint32_t pw[Q];
    float px[XQ];
#pragma unroll
    for (unsigned i = 0; i < XQ; ++i) px[i] = xr[t + S::threads * i];
#pragma unroll
    for (unsigned q = 0; q < Q; ++q) {
        const auto p = mc::staged_pair(t, q);
        pw[q] = rows[static_cast<std::size_t>(p.major) * pairs + p.column];
    }
    float v = 0.0F;
    for (unsigned c = 0; c < hidden; c += C) {
#pragma unroll
        for (unsigned q = 0; q < Q; ++q) {
            const auto p = mc::staged_pair(t, q);
            sw[p.major * Wd + p.column] = pw[q];
        }
#pragma unroll
        for (unsigned i = 0; i < XQ; ++i) sx[t + S::threads * i] = px[i];
        __syncthreads();
        if (c + C < hidden) {
#pragma unroll
            for (unsigned i = 0; i < XQ; ++i) px[i] = xr[c + C + t + S::threads * i];
#pragma unroll
            for (unsigned q = 0; q < Q; ++q) {
                const auto p = mc::staged_pair(t, q);
                pw[q] = rows[static_cast<std::size_t>(p.major) * pairs + (c + C) / 2 + p.column];
            }
        }
        if (t < E) {
            const auto* wr = reinterpret_cast<const typename W::type*>(sw + t * Wd);
#pragma unroll 16
            for (unsigned k = 0; k < C; ++k) v = Acc::step(v, W::widen(wr[k]), sx[k]);
        }
        __syncthreads();
    }
    if (t < E) store(static_cast<std::size_t>(r), e0 + t, v);
}

// Tiled form: block (row tile, expert tile). Thread (gy, gx) owns rows r0 + 4 gy .. + 3 and experts e0 + 4 gx .. + 3;
// a warp spans 8 expert groups x 4 row groups. Rows / experts past the end are staged as +0 and never stored.
template <class Acc, class W, unsigned Hidden, class Store>
__global__ __launch_bounds__(mc::RouteSerialTiled::threads) void route_serial_tiled(
    const float* __restrict__ x, const typename W::type* __restrict__ w, std::size_t rows, unsigned experts,
    Store store) {
    constexpr unsigned hidden = Hidden;
    using T = mc::RouteSerialTiled;
    using E = typename W::type;
    __shared__ __align__(16) float xs[T::k * T::x_stride];
    __shared__ __align__(16) float ws[T::k * T::w_stride];
    const unsigned t = threadIdx.x;
    const auto [gx, gy] = mc::tiled_group(t);
    const std::size_t r0 = static_cast<std::size_t>(blockIdx.x) * T::rows;
    const unsigned e0 = blockIdx.y * T::experts;
    float px[T::x_per_thread];
    E pw[T::w_per_thread];
    auto load = [&](unsigned c) {
#pragma unroll
        for (unsigned q = 0; q < T::x_per_thread; ++q) {
            const auto p = mc::tiled_slot(t, q);
            const std::size_t r = r0 + p.major;
            px[q] = r < rows ? x[r * hidden + c + p.column] : 0.0F;
        }
#pragma unroll
        for (unsigned q = 0; q < T::w_per_thread; ++q) {
            const auto p = mc::tiled_slot(t, q);
            const unsigned e = e0 + p.major;
            pw[q] = e < experts ? w[static_cast<std::size_t>(e) * hidden + c + p.column] : E{};
        }
    };
    float acc[T::row_regs][T::expert_regs];
#pragma unroll
    for (unsigned i = 0; i < T::row_regs; ++i)
#pragma unroll
        for (unsigned j = 0; j < T::expert_regs; ++j) acc[i][j] = 0.0F;
    load(0);
    for (unsigned c = 0; c < hidden; c += T::k) {
#pragma unroll
        for (unsigned q = 0; q < T::x_per_thread; ++q) {
            const auto p = mc::tiled_slot(t, q);
            xs[p.column * T::x_stride + p.major] = px[q];
        }
#pragma unroll
        for (unsigned q = 0; q < T::w_per_thread; ++q) {
            const auto p = mc::tiled_slot(t, q);
            ws[p.column * T::w_stride + p.major] = W::widen(pw[q]);
        }
        __syncthreads();
        if (c + T::k < hidden) load(c + T::k);
#pragma unroll 8
        for (unsigned k = 0; k < T::k; ++k) {
            static_assert(T::row_regs == 4 && T::expert_regs == 4, "route_serial_tiled: float4 operand vectors");
            const float4 xv = *reinterpret_cast<const float4*>(xs + k * T::x_stride + gy * T::row_regs);
            const float4 wv = *reinterpret_cast<const float4*>(ws + k * T::w_stride + gx * T::expert_regs);
            const float xa[4] = {xv.x, xv.y, xv.z, xv.w}, wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) acc[i][j] = Acc::step(acc[i][j], wa[j], xa[i]);
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < T::row_regs; ++i) {
        const std::size_t r = r0 + gy * T::row_regs + i;
#pragma unroll
        for (unsigned j = 0; j < T::expert_regs; ++j) {
            const unsigned e = e0 + gx * T::expert_regs + j;
            if (r < rows && e < experts) store(r, e, acc[i][j]);
        }
    }
}

// Enqueue the planned form. cudaErrorInvalidValue: geometry not admitted (moe_core::plan_route_serial).
template <class Acc, class W, unsigned Hidden, class Store>
inline cudaError_t enqueue_route_serial(const float* x, const typename W::type* w, std::size_t rows, unsigned experts,
                                        const Store& store, cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    if (x == nullptr || w == nullptr) return cudaErrorInvalidValue;
    const auto p = mc::plan_route_serial(rows, experts, Hidden, static_cast<unsigned>(sizeof(typename W::type)));
    switch (p.form) {
    case mc::RouteSerialForm::staged:
        if constexpr (sizeof(typename W::type) == 2)
            route_serial_staged<Acc, W, Hidden, Store><<<dim3(p.grid_x, p.grid_y), p.threads, 0, stream>>>(x, w, store);
        break;
    case mc::RouteSerialForm::tiled:
        route_serial_tiled<Acc, W, Hidden, Store><<<dim3(p.grid_x, p.grid_y), p.threads, 0, stream>>>(x, w, rows, experts,
                                                                                                      store);
        break;
    case mc::RouteSerialForm::none:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

}  // namespace strix::cuda::route
