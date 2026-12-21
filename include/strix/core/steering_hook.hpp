#pragma once

// Portable CUDA/HIP residual steering hook (Mode A: activation-space direction projection).
// Computes: h[i] -= alpha * dot(h, r_l) * r_l[i]
// Accumulates dot product in FP32 using warp/block reduction (< 2 us/layer).
// Guarantees ZERO kernel launch when !enabled || scale == 0.0f.

#include <cstdint>

namespace strix::core {

#if defined(__CUDACC__) || defined(__HIPCC__)

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
inline constexpr unsigned kSteeringWarpSize = 64U;
__device__ __forceinline__ float steering_warp_reduce_sum(float v) {
    for (unsigned offset = kSteeringWarpSize / 2U; offset > 0U; offset >>= 1U) {
        v += __shfl_down(v, static_cast<int>(offset));
    }
    return v;
}
#else
inline constexpr unsigned kSteeringWarpSize = 32U;
__device__ __forceinline__ float steering_warp_reduce_sum(float v) {
    for (unsigned offset = kSteeringWarpSize / 2U; offset > 0U; offset >>= 1U) {
        v += __shfl_down_sync(0xffffffffu, v, static_cast<int>(offset));
    }
    return v;
}
#endif

// One block per row (grid.x = rows). For single-token decode, rows = 1.
// Expected r_l is unit-normalized (||r_l||_2 == 1.0) in FP32.
__global__ void steering_direction_proj_kernel(
    float* __restrict__ h,
    unsigned hidden,
    const float* __restrict__ r_l,
    float alpha)
{
    constexpr unsigned kMaxWarps = 256U / kSteeringWarpSize;
    __shared__ float s_partial[kMaxWarps];
    __shared__ float s_coeff;

    const unsigned row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned stride = blockDim.x;
    float* h_row = h + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);

    // Pass 1: FP32 dot(h_row, r_l)
    float local_dot = 0.0f;
    for (unsigned i = tid; i < hidden; i += stride) {
        local_dot += h_row[i] * r_l[i];
    }

    local_dot = steering_warp_reduce_sum(local_dot);

    const unsigned lane = tid % kSteeringWarpSize;
    const unsigned warp = tid / kSteeringWarpSize;
    if (lane == 0U) {
        s_partial[warp] = local_dot;
    }
    __syncthreads();

    if (warp == 0U) {
        const unsigned num_warps = blockDim.x / kSteeringWarpSize;
        float val = (lane < num_warps) ? s_partial[lane] : 0.0f;
        val = steering_warp_reduce_sum(val);
        if (lane == 0U) {
            s_coeff = alpha * val;
        }
    }
    __syncthreads();

    // Pass 2: h_row[i] -= (alpha * dot) * r_l[i]
    const float coeff = s_coeff;
    for (unsigned i = tid; i < hidden; i += stride) {
        h_row[i] -= coeff * r_l[i];
    }
}

template <typename StreamT>
inline void launch_direction_proj(
    float* d_h,
    unsigned rows,
    unsigned hidden,
    const float* d_r_l,
    bool enabled,
    float scale,
    StreamT stream) noexcept
{
    if (!enabled || scale == 0.0f || rows == 0U || hidden == 0U || d_h == nullptr || d_r_l == nullptr) {
        return; // Zero kernel launch when disabled or scale == 0.0f.
    }
    constexpr unsigned kBlockThreads = 256U;
    steering_direction_proj_kernel<<<rows, kBlockThreads, 0, stream>>>(d_h, hidden, d_r_l, scale);
}

#else

// Host-only stub so backend-neutral TUs can include this header safely.
// For CPU reference projection, use strix::serve::apply_direction_proj_host.
template <typename StreamT>
inline void launch_direction_proj(
    float* d_h,
    unsigned rows,
    unsigned hidden,
    const float* d_r_l,
    bool enabled,
    float scale,
    StreamT /*stream*/) noexcept
{
    if (!enabled || scale == 0.0f || rows == 0U || hidden == 0U || d_h == nullptr || d_r_l == nullptr) {
        return;
    }
}

#endif

} // namespace strix::core
