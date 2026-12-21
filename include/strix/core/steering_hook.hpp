#pragma once

// Portable CUDA/HIP residual steering hooks:
//   - Mode A: activation-space direction projection:
//       h[i] -= alpha * dot(h, r_l) * r_l[i]
//   - Mode B: low-rank delta injection:
//       y += alpha * B(A(x)),  A: [rank, in_dim], B: [out_dim, rank]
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

// Mode B Stage 1: z[row, k] = sum_i A[k, i] * x[row, i]
// Grid: (rows, rank), block: 256 threads.
__global__ void steering_lowrank_project_a_kernel(
    float* __restrict__ z,
    const float* __restrict__ x,
    unsigned in_dim,
    const float* __restrict__ a,
    unsigned rank)
{
    constexpr unsigned kMaxWarps = 256U / kSteeringWarpSize;
    __shared__ float s_partial[kMaxWarps];

    const unsigned row = blockIdx.x;
    const unsigned k = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const unsigned stride = blockDim.x;

    const float* x_row = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim);
    const float* a_row = a + static_cast<std::size_t>(k) * static_cast<std::size_t>(in_dim);

    float local_dot = 0.0f;
    for (unsigned i = tid; i < in_dim; i += stride) {
        local_dot += a_row[i] * x_row[i];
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
            z[static_cast<std::size_t>(row) * static_cast<std::size_t>(rank) + static_cast<std::size_t>(k)] = val;
        }
    }
}

// Mode B Stage 2: y[row, o] += alpha * sum_k B[o, k] * z[row, k]
// Grid: (ceil(out_dim / 256), rows), block: 256 threads.
__global__ void steering_lowrank_apply_b_kernel(
    float* __restrict__ y,
    unsigned out_dim,
    const float* __restrict__ z,
    const float* __restrict__ b,
    unsigned rank,
    float alpha)
{
    const unsigned o = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = blockIdx.y;
    if (o >= out_dim) {
        return;
    }

    const float* z_row = z + static_cast<std::size_t>(row) * static_cast<std::size_t>(rank);
    const float* b_row = b + static_cast<std::size_t>(o) * static_cast<std::size_t>(rank);

    float acc = 0.0f;
    for (unsigned k = 0U; k < rank; ++k) {
        acc += b_row[k] * z_row[k];
    }

    float* y_ptr = y + static_cast<std::size_t>(row) * static_cast<std::size_t>(out_dim) + static_cast<std::size_t>(o);
    *y_ptr += alpha * acc;
}

template <typename StreamT>
inline void launch_lowrank_delta(
    float* d_y,
    unsigned rows,
    unsigned out_dim,
    const float* d_x,
    unsigned in_dim,
    const float* d_a,
    const float* d_b,
    float* d_z_scratch,
    unsigned rank,
    bool enabled,
    float scale,
    StreamT stream) noexcept
{
    if (!enabled || scale == 0.0f || rows == 0U || out_dim == 0U || in_dim == 0U || rank == 0U ||
        d_y == nullptr || d_x == nullptr || d_a == nullptr || d_b == nullptr || d_z_scratch == nullptr) {
        return; // Zero kernel launch and zero scratch usage when OFF.
    }
    constexpr unsigned kBlockThreads = 256U;
    const dim3 grid_a(rows, rank);
    steering_lowrank_project_a_kernel<<<grid_a, kBlockThreads, 0, stream>>>(d_z_scratch, d_x, in_dim, d_a, rank);

    const dim3 grid_b((out_dim + kBlockThreads - 1U) / kBlockThreads, rows);
    steering_lowrank_apply_b_kernel<<<grid_b, kBlockThreads, 0, stream>>>(d_y, out_dim, d_z_scratch, d_b, rank, scale);
}

#else

// Host-only stubs so backend-neutral TUs can include this header safely.
// For CPU reference ops, use strix::serve::apply_direction_proj_host and
// strix::serve::apply_lowrank_delta_host.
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

template <typename StreamT>
inline void launch_lowrank_delta(
    float* d_y,
    unsigned rows,
    unsigned out_dim,
    const float* d_x,
    unsigned in_dim,
    const float* d_a,
    const float* d_b,
    float* d_z_scratch,
    unsigned rank,
    bool enabled,
    float scale,
    StreamT /*stream*/) noexcept
{
    if (!enabled || scale == 0.0f || rows == 0U || out_dim == 0U || in_dim == 0U || rank == 0U ||
        d_y == nullptr || d_x == nullptr || d_a == nullptr || d_b == nullptr || d_z_scratch == nullptr) {
        return;
    }
}

#endif

} // namespace strix::core
