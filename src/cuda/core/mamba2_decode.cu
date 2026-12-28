// Shared Mamba-2 CUDA decode & transactional replay kernels for Blackwell sm_120a (Cascade-3-30B-A3B).
// Matches include/strix/nemotron_cascade3/reference_cpu.hpp FP32 oracle arithmetic:
//   - Fused causal depthwise conv1d(k=4, bias) + SiLU on interleaved in_proj rows (stride 10304)
//   - Discretization: dt = clamp(softplus(dt_raw + dt_bias), time_step_limit), dA = exp(dt * A)
//   - SSM recurrence: S[h,p,n] = dA[h] * S[h,p,n] + (dt[h] * x[h,p]) * B[g,n]
//                     y[h,p]   = sum_n S[h,p,n] * C[g,n] + D[h] * x[h,p]
//   - Fused MambaRMSNormGated (norm_before_gate = false default, n_groups = 8, group_size = 512)
//   - Multi-slot cohort execution (grid.y = slot) & transactional enqueue_replay rollback.

#include "mamba2_cuda.cuh"

#include "common.cuh"
#include "core/short_convolution_ring.hpp"

#include <cstdint>
#include <limits>

namespace strix::cuda::mamba2 {
namespace {

constexpr std::uint32_t kDecodeThreads = 256u;
constexpr std::uint32_t kWarpSize = 32u;
constexpr std::uint32_t kWarpsPerBlock = kDecodeThreads / kWarpSize;  // 8 warps
constexpr std::uint32_t kMaxGridY = 65535u;
constexpr std::size_t kAlignBytes = 256u;

struct Fp32ConvCodec {
    using Slot = float;
    __host__ __device__ __forceinline__ static float encode(float x) noexcept { return x; }
    __host__ __device__ __forceinline__ static float decode(float x) noexcept { return x; }
    __host__ __device__ __forceinline__ static float round(float x) noexcept { return x; }
};

[[nodiscard]] constexpr std::size_t align_up(std::size_t bytes, std::size_t align) noexcept {
    return (bytes + (align - 1u)) & ~(align - 1u);
}

__device__ __forceinline__ float m2_softplus(float x) {
    // Matches reference_cpu.cpp::softplus (PyTorch F.softplus(beta=1, threshold=20)).
    return x > 20.0f ? x : cuda_core::cc_log1pf(cuda_core::cc_expf(x));
}

__device__ __forceinline__ float m2_discretize_dt(float dt_raw, float dt_bias, float dt_min, float dt_max) {
    float dt = m2_softplus(__fadd_rn(dt_raw, dt_bias));
    if (dt < dt_min) dt = dt_min;
    if (dt > dt_max) dt = dt_max;
    return dt;
}

__device__ __forceinline__ float m2_load_a(const float* ssm_a, std::uint32_t h, bool a_is_log) {
    const float v = ssm_a[h];
    return a_is_log ? -cuda_core::cc_expf(v) : v;
}

__device__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

// Single-channel causal conv1d + optional bias + SiLU, shifting the channel's conv ring.
// Supports both compact [C][K-1] (default [6144][3]) and full [C][K] ([6144][4]) ring layouts.
template <std::uint32_t StaticK>
__device__ __forceinline__ float m2_conv1d_step_channel(
    float x_raw, const float* __restrict__ conv_weight, const float* __restrict__ conv_bias, bool use_bias,
    const float* __restrict__ conv_state_in, float* __restrict__ conv_state_out, std::uint32_t c,
    std::uint32_t dyn_k, std::uint32_t state_taps) {
    const std::uint32_t K = StaticK != 0u ? StaticK : dyn_k;
    const std::uint32_t hist = K - 1u;
    const std::uint32_t load_off = state_taps - hist;   // 0 for [C][K-1], 1 for [C][K]
    const std::uint32_t store_off = K - state_taps;     // 1 for [C][K-1], 0 for [C][K]
    const std::uint64_t state_base = static_cast<std::uint64_t>(c) * state_taps;
    const float* w = conv_weight + static_cast<std::uint64_t>(c) * K;

    if constexpr (StaticK == 4u) {
        float ring[4];
        ring[0] = 0.0f;
        ring[1] = conv_state_in[state_base + load_off + 0u];
        ring[2] = conv_state_in[state_base + load_off + 1u];
        ring[3] = conv_state_in[state_base + load_off + 2u];
        core::causal_conv::ring_advance_input<Fp32ConvCodec, 4u>(ring, x_raw);

        float acc = use_bias ? conv_bias[c] : 0.0f;
#pragma unroll
        for (std::uint32_t k = 0u; k < 4u; ++k) {
            acc = __fadd_rn(acc, __fmul_rn(Fp32ConvCodec::decode(ring[k]), w[k]));
        }
        if (state_taps == 3u) {
            conv_state_out[state_base + 0u] = ring[1];
            conv_state_out[state_base + 1u] = ring[2];
            conv_state_out[state_base + 2u] = ring[3];
        } else {
            conv_state_out[state_base + 0u] = ring[0];
            conv_state_out[state_base + 1u] = ring[1];
            conv_state_out[state_base + 2u] = ring[2];
            conv_state_out[state_base + 3u] = ring[3];
        }
        return Fp32ConvCodec::round(cuda_core::cc_silu(acc));
    } else {
        float ring[kMaxConvKernel];
        for (std::uint32_t i = 0u; i < hist; ++i) {
            ring[i] = conv_state_in[state_base + load_off + i];
        }
        ring[hist] = x_raw;

        float acc = use_bias ? conv_bias[c] : 0.0f;
        for (std::uint32_t k = 0u; k < K; ++k) {
            acc = __fadd_rn(acc, __fmul_rn(ring[k], w[k]));
        }
        for (std::uint32_t j = 0u; j < state_taps; ++j) {
            conv_state_out[state_base + j] = ring[store_off + j];
        }
        return cuda_core::cc_silu(acc);
    }
}

// Warp-cooperative single (h, p) SSM recurrence step over n = 0..N-1.
// Returns y_acc = sum_n S_new[n] * C_g[n] in all lanes when C_g != nullptr (0 otherwise).
__device__ __forceinline__ float m2_warp_ssm_row_step(
    const float* __restrict__ s_in, float* __restrict__ s_out, const float* __restrict__ b_g,
    const float* __restrict__ c_g, float dA, float dtx, std::uint32_t N, std::uint32_t lane) {
    float acc = 0.0f;
    const bool vec4 = ((N & 3u) == 0u) && is_aligned_16(s_in) && is_aligned_16(s_out) && is_aligned_16(b_g) &&
                      (c_g == nullptr || is_aligned_16(c_g));
    if (vec4) {
        const std::uint32_t n4 = N >> 2u;
        const auto* s_in4 = reinterpret_cast<const float4*>(s_in);
        auto* s_out4 = reinterpret_cast<float4*>(s_out);
        const auto* b4 = reinterpret_cast<const float4*>(b_g);
        const auto* c4 = reinterpret_cast<const float4*>(c_g);
        for (std::uint32_t i = lane; i < n4; i += kWarpSize) {
            const float4 sv = s_in4[i];
            const float4 bv = b4[i];
            float4 sn;
            sn.x = __fadd_rn(__fmul_rn(dA, sv.x), __fmul_rn(dtx, bv.x));
            sn.y = __fadd_rn(__fmul_rn(dA, sv.y), __fmul_rn(dtx, bv.y));
            sn.z = __fadd_rn(__fmul_rn(dA, sv.z), __fmul_rn(dtx, bv.z));
            sn.w = __fadd_rn(__fmul_rn(dA, sv.w), __fmul_rn(dtx, bv.w));
            s_out4[i] = sn;
            if (c4 != nullptr) {
                const float4 cv = c4[i];
                acc = __fadd_rn(acc, __fmul_rn(sn.x, cv.x));
                acc = __fadd_rn(acc, __fmul_rn(sn.y, cv.y));
                acc = __fadd_rn(acc, __fmul_rn(sn.z, cv.z));
                acc = __fadd_rn(acc, __fmul_rn(sn.w, cv.w));
            }
        }
    } else {
        for (std::uint32_t n = lane; n < N; n += kWarpSize) {
            const float sn = __fadd_rn(__fmul_rn(dA, s_in[n]), __fmul_rn(dtx, b_g[n]));
            s_out[n] = sn;
            if (c_g != nullptr) {
                acc = __fadd_rn(acc, __fmul_rn(sn, c_g[n]));
            }
        }
    }
    return c_g != nullptr ? cuda_core::warp_sum_xor(acc) : 0.0f;
}

// ============================================================================
// 1. Zero-scratch fully fused group decode kernel: grid = (G, num_slots), block = 256
//    Fuses conv1d(k=4, bias) + SiLU + dt softplus/clamp + dA + SSM + D*x + MambaRMSNormGated.
// ============================================================================
template <std::uint32_t StaticK>
__global__ void __launch_bounds__(kDecodeThreads) mamba2_decode_fused_group_kernel(
    Mamba2Params params, Mamba2StepArgs args, std::uint32_t out_stride, std::uint32_t replay_ssm_stride,
    std::uint64_t ssm_state_stride, std::uint64_t conv_state_stride) {
    extern __shared__ float smem[];

    const std::uint32_t g = blockIdx.x;
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;

    const std::uint32_t H = params.num_heads;
    const std::uint32_t P = params.head_dim;
    const std::uint32_t N = params.state_size;
    const std::uint32_t G = params.n_groups;
    const std::uint32_t hpg = H / G;
    const std::uint32_t d_inner = H * P;
    const std::uint32_t group_size = d_inner / G;
    const std::uint32_t gn = G * N;
    const std::uint32_t conv_ch = d_inner + 2u * gn;
    const std::uint32_t K = StaticK != 0u ? StaticK : params.conv_kernel;
    const std::uint32_t state_taps = params.effective_conv_state_taps();
    const std::uint32_t in_stride = params.effective_in_proj_stride();

    const std::uint32_t phys_slot = args.slot_ids != nullptr ? args.slot_ids[slot] : slot;
    float* out_row = args.out + static_cast<std::uint64_t>(slot) * out_stride + static_cast<std::uint64_t>(g) * group_size;
    if (phys_slot == kInvalidSlot) {
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) out_row[j] = 0.0f;
        return;
    }

    // Dynamic SMEM layout:
    //   sm_x[group_size] | sm_y[group_size] | sm_B[N] | sm_C[N] | sm_dt[hpg] | sm_dA[hpg] | sm_D[hpg] | sm_red[8]
    float* sm_x = smem;
    float* sm_y = sm_x + group_size;
    float* sm_B = sm_y + group_size;
    float* sm_C = sm_B + N;
    float* sm_dt = sm_C + N;
    float* sm_dA = sm_dt + hpg;
    float* sm_D = sm_dA + hpg;
    float* sm_red = sm_D + hpg;

    const float* in_row = args.in_proj + static_cast<std::uint64_t>(slot) * in_stride;
    const float* z_g = in_row + static_cast<std::uint64_t>(g) * group_size;
    const float* xbc_raw = in_row + d_inner;
    const float* dt_raw = xbc_raw + conv_ch;

    const float* conv_in = (args.conv_state_in != nullptr ? args.conv_state_in : args.conv_state) +
                           static_cast<std::uint64_t>(phys_slot) * conv_state_stride;
    float* conv_out = args.conv_state + static_cast<std::uint64_t>(phys_slot) * conv_state_stride;

    const float* ssm_in = (args.ssm_state_in != nullptr ? args.ssm_state_in : args.ssm_state) +
                          static_cast<std::uint64_t>(phys_slot) * ssm_state_stride;
    float* ssm_out = args.ssm_state + static_cast<std::uint64_t>(phys_slot) * ssm_state_stride;

    float* rep_conv = args.replay_conv_out != nullptr
                          ? (args.replay_conv_out + static_cast<std::uint64_t>(slot) * conv_ch)
                          : nullptr;
    float* rep_ssm = args.replay_ssm_out != nullptr
                         ? (args.replay_ssm_out + static_cast<std::uint64_t>(slot) * replay_ssm_stride)
                         : nullptr;

    // Stage 1: Fused causal depthwise conv1d + bias + SiLU for group g's x, B, C channels.
    const std::uint32_t x_base = g * group_size;
    for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) {
        const std::uint32_t c = x_base + j;
        const float raw = xbc_raw[c];
        if (rep_conv != nullptr) rep_conv[c] = raw;
        const float act = m2_conv1d_step_channel<StaticK>(
            raw, args.weights.conv_weight, args.weights.conv_bias, params.conv_bias, conv_in, conv_out, c, K,
            state_taps);
        sm_x[j] = act;
        if (rep_ssm != nullptr) rep_ssm[c] = act;
    }

    const std::uint32_t b_base = d_inner + g * N;
    for (std::uint32_t n = tid; n < N; n += kDecodeThreads) {
        const std::uint32_t c = b_base + n;
        const float raw = xbc_raw[c];
        if (rep_conv != nullptr) rep_conv[c] = raw;
        const float act = m2_conv1d_step_channel<StaticK>(
            raw, args.weights.conv_weight, args.weights.conv_bias, params.conv_bias, conv_in, conv_out, c, K,
            state_taps);
        sm_B[n] = act;
        if (rep_ssm != nullptr) rep_ssm[c] = act;
    }

    const std::uint32_t c_base = d_inner + gn + g * N;
    for (std::uint32_t n = tid; n < N; n += kDecodeThreads) {
        const std::uint32_t c = c_base + n;
        const float raw = xbc_raw[c];
        if (rep_conv != nullptr) rep_conv[c] = raw;
        const float act = m2_conv1d_step_channel<StaticK>(
            raw, args.weights.conv_weight, args.weights.conv_bias, params.conv_bias, conv_in, conv_out, c, K,
            state_taps);
        sm_C[n] = act;
        if (rep_ssm != nullptr && args.replay_has_c) rep_ssm[c] = act;
    }

    // Stage 2: Discretize dt = clamp(softplus(dt_raw + dt_bias), limit) and dA = exp(dt * A) for group g's heads.
    const std::uint32_t h_base = g * hpg;
    const std::uint32_t dt_rep_off = args.replay_has_c ? conv_ch : (d_inner + gn);
    for (std::uint32_t hl = tid; hl < hpg; hl += kDecodeThreads) {
        const std::uint32_t h = h_base + hl;
        const float dt_h = m2_discretize_dt(dt_raw[h], args.weights.dt_bias[h], params.time_step_limit_min,
                                            params.time_step_limit_max);
        const float a_h = m2_load_a(args.weights.ssm_a, h, params.a_is_log);
        sm_dt[hl] = dt_h;
        sm_dA[hl] = cuda_core::cc_expf(__fmul_rn(dt_h, a_h));
        sm_D[hl] = args.weights.ssm_d[h];
        if (rep_ssm != nullptr) rep_ssm[dt_rep_off + h] = dt_h;
    }
    __syncthreads();

    // Stage 3: SSM recurrence across all (h_loc, p) rows in group g (1 warp per row, zero block barriers in loop).
    const std::uint32_t warp_id = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    for (std::uint32_t hp = warp_id; hp < group_size; hp += kWarpsPerBlock) {
        const std::uint32_t hl = hp / P;
        const std::uint32_t p = hp - hl * P;
        const std::uint32_t h = h_base + hl;
        const std::uint64_t row_off = (static_cast<std::uint64_t>(h) * P + p) * N;
        const float x_hp = sm_x[hp];
        const float dtx = __fmul_rn(sm_dt[hl], x_hp);
        const float y_acc = m2_warp_ssm_row_step(ssm_in + row_off, ssm_out + row_off, sm_B, sm_C, sm_dA[hl], dtx, N,
                                                 lane);
        if (lane == 0u) {
            sm_y[hp] = __fadd_rn(y_acc, __fmul_rn(sm_D[hl], x_hp));
        }
    }
    __syncthreads();

    // Stage 4: Fused MambaRMSNormGated over group g (group_size = 512 for Cascade-3).
    const float* w_g = args.weights.norm_weight + static_cast<std::uint64_t>(g) * group_size;
    float local_sq = 0.0f;
    if (!params.norm_before_gate) {
        // Cascade-3 default: v = y * silu(z), out = RMSNorm_group(v) * weight
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) {
            const float v = __fmul_rn(sm_y[j], cuda_core::cc_silu(z_g[j]));
            sm_y[j] = v;
            local_sq = __fadd_rn(local_sq, __fmul_rn(v, v));
        }
        const float sum_sq = cuda_core::block_sum256(local_sq, sm_red);
        const float inv_rms =
            __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_sq, static_cast<float>(group_size)), params.rms_eps)));
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) {
            out_row[j] = __fmul_rn(__fmul_rn(sm_y[j], inv_rms), w_g[j]);
        }
    } else {
        // Alternative: out = RMSNorm_group(y) * weight * silu(z)
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) {
            const float v = sm_y[j];
            local_sq = __fadd_rn(local_sq, __fmul_rn(v, v));
        }
        const float sum_sq = cuda_core::block_sum256(local_sq, sm_red);
        const float inv_rms =
            __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_sq, static_cast<float>(group_size)), params.rms_eps)));
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) {
            const float normed = __fmul_rn(__fmul_rn(sm_y[j], inv_rms), w_g[j]);
            out_row[j] = __fmul_rn(normed, cuda_core::cc_silu(z_g[j]));
        }
    }
}

// ============================================================================
// 2. High-SM-occupancy split-head decode schedule (optional when scratch != nullptr && num_slots < 8)
//    Saturates all 170 SMs on sm_120a even for batch=1 by parallelizing SSM over (H * ceil(P / 8)).
// ============================================================================
template <std::uint32_t StaticK>
__global__ void __launch_bounds__(kDecodeThreads) mamba2_decode_conv_dt_kernel(
    Mamba2Params params, Mamba2StepArgs args, float* __restrict__ ws_xbc, float* __restrict__ ws_dt,
    std::uint32_t replay_ssm_stride, std::uint64_t conv_state_stride) {
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t phys_slot = args.slot_ids != nullptr ? args.slot_ids[slot] : slot;
    if (phys_slot == kInvalidSlot) return;

    const std::uint32_t H = params.num_heads;
    const std::uint32_t d_inner = params.d_inner();
    const std::uint32_t gn = params.gn();
    const std::uint32_t conv_ch = params.conv_channels();
    const std::uint32_t K = StaticK != 0u ? StaticK : params.conv_kernel;
    const std::uint32_t state_taps = params.effective_conv_state_taps();
    const std::uint32_t in_stride = params.effective_in_proj_stride();

    const float* in_row = args.in_proj + static_cast<std::uint64_t>(slot) * in_stride;
    const float* xbc_raw = in_row + d_inner;
    const float* dt_raw = xbc_raw + conv_ch;

    const float* conv_in = (args.conv_state_in != nullptr ? args.conv_state_in : args.conv_state) +
                           static_cast<std::uint64_t>(phys_slot) * conv_state_stride;
    float* conv_out = args.conv_state + static_cast<std::uint64_t>(phys_slot) * conv_state_stride;

    float* xbc_dst = ws_xbc + static_cast<std::uint64_t>(slot) * conv_ch;
    float* dt_dst = ws_dt + static_cast<std::uint64_t>(slot) * H;
    float* rep_conv = args.replay_conv_out != nullptr
                          ? (args.replay_conv_out + static_cast<std::uint64_t>(slot) * conv_ch)
                          : nullptr;
    float* rep_ssm = args.replay_ssm_out != nullptr
                         ? (args.replay_ssm_out + static_cast<std::uint64_t>(slot) * replay_ssm_stride)
                         : nullptr;

    const std::uint32_t c = blockIdx.x * kDecodeThreads + threadIdx.x;
    if (c < conv_ch) {
        const float raw = xbc_raw[c];
        if (rep_conv != nullptr) rep_conv[c] = raw;
        const float act = m2_conv1d_step_channel<StaticK>(
            raw, args.weights.conv_weight, args.weights.conv_bias, params.conv_bias, conv_in, conv_out, c, K,
            state_taps);
        xbc_dst[c] = act;
        if (rep_ssm != nullptr && (args.replay_has_c || c < d_inner + gn)) {
            rep_ssm[c] = act;
        }
    }

    if (blockIdx.x == 0u) {
        const std::uint32_t dt_rep_off = args.replay_has_c ? conv_ch : (d_inner + gn);
        for (std::uint32_t h = threadIdx.x; h < H; h += kDecodeThreads) {
            const float dt_h = m2_discretize_dt(dt_raw[h], args.weights.dt_bias[h], params.time_step_limit_min,
                                                params.time_step_limit_max);
            dt_dst[h] = dt_h;
            if (rep_ssm != nullptr) rep_ssm[dt_rep_off + h] = dt_h;
        }
    }
}

__global__ void __launch_bounds__(kDecodeThreads) mamba2_decode_ssm_split_kernel(
    Mamba2Params params, Mamba2StepArgs args, const float* __restrict__ ws_xbc, const float* __restrict__ ws_dt,
    float* __restrict__ ws_y, std::uint32_t p_blocks, std::uint64_t ssm_state_stride) {
    extern __shared__ float smem[];

    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t phys_slot = args.slot_ids != nullptr ? args.slot_ids[slot] : slot;
    if (phys_slot == kInvalidSlot) return;

    const std::uint32_t H = params.num_heads;
    const std::uint32_t P = params.head_dim;
    const std::uint32_t N = params.state_size;
    const std::uint32_t G = params.n_groups;
    const std::uint32_t hpg = H / G;
    const std::uint32_t d_inner = H * P;
    const std::uint32_t gn = G * N;
    const std::uint32_t conv_ch = d_inner + 2u * gn;

    const std::uint32_t h = blockIdx.x / p_blocks;
    const std::uint32_t pb = blockIdx.x - h * p_blocks;
    if (h >= H) return;
    const std::uint32_t g = h / hpg;

    float* sm_B = smem;
    float* sm_C = sm_B + N;

    const float* xbc_row = ws_xbc + static_cast<std::uint64_t>(slot) * conv_ch;
    const float* b_global = xbc_row + d_inner + static_cast<std::uint64_t>(g) * N;
    const float* c_global = xbc_row + d_inner + gn + static_cast<std::uint64_t>(g) * N;
    for (std::uint32_t n = threadIdx.x; n < N; n += kDecodeThreads) {
        sm_B[n] = b_global[n];
        sm_C[n] = c_global[n];
    }
    __syncthreads();

    const std::uint32_t warp_id = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t p = pb * kWarpsPerBlock + warp_id;
    if (p >= P) return;

    const float dt_h = ws_dt[static_cast<std::uint64_t>(slot) * H + h];
    const float a_h = m2_load_a(args.weights.ssm_a, h, params.a_is_log);
    const float dA = cuda_core::cc_expf(__fmul_rn(dt_h, a_h));
    const float d_h = args.weights.ssm_d[h];
    const float x_hp = xbc_row[static_cast<std::uint64_t>(h) * P + p];
    const float dtx = __fmul_rn(dt_h, x_hp);

    const float* ssm_in = (args.ssm_state_in != nullptr ? args.ssm_state_in : args.ssm_state) +
                          static_cast<std::uint64_t>(phys_slot) * ssm_state_stride;
    float* ssm_out = args.ssm_state + static_cast<std::uint64_t>(phys_slot) * ssm_state_stride;
    const std::uint64_t row_off = (static_cast<std::uint64_t>(h) * P + p) * N;

    const float y_acc =
        m2_warp_ssm_row_step(ssm_in + row_off, ssm_out + row_off, sm_B, sm_C, dA, dtx, N, lane);
    if (lane == 0u) {
        ws_y[static_cast<std::uint64_t>(slot) * d_inner + static_cast<std::uint64_t>(h) * P + p] =
            __fadd_rn(y_acc, __fmul_rn(d_h, x_hp));
    }
}

__global__ void __launch_bounds__(kDecodeThreads) mamba2_rms_norm_gated_decode_kernel(
    Mamba2Params params, Mamba2StepArgs args, const float* __restrict__ ws_y, std::uint32_t out_stride) {
    __shared__ float sm_red[8];

    const std::uint32_t g = blockIdx.x;
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;

    const std::uint32_t d_inner = params.d_inner();
    const std::uint32_t group_size = params.group_size();
    const std::uint32_t in_stride = params.effective_in_proj_stride();
    const std::uint32_t phys_slot = args.slot_ids != nullptr ? args.slot_ids[slot] : slot;

    float* out_g = args.out + static_cast<std::uint64_t>(slot) * out_stride + static_cast<std::uint64_t>(g) * group_size;
    if (phys_slot == kInvalidSlot) {
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) out_g[j] = 0.0f;
        return;
    }

    const float* y_g = ws_y + static_cast<std::uint64_t>(slot) * d_inner + static_cast<std::uint64_t>(g) * group_size;
    const float* z_g = args.in_proj + static_cast<std::uint64_t>(slot) * in_stride +
                       static_cast<std::uint64_t>(g) * group_size;
    const float* w_g = args.weights.norm_weight + static_cast<std::uint64_t>(g) * group_size;

    float local_sq = 0.0f;
    if (!params.norm_before_gate) {
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) {
            const float v = __fmul_rn(y_g[j], cuda_core::cc_silu(z_g[j]));
            out_g[j] = v;
            local_sq = __fadd_rn(local_sq, __fmul_rn(v, v));
        }
        const float sum_sq = cuda_core::block_sum256(local_sq, sm_red);
        const float inv_rms =
            __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_sq, static_cast<float>(group_size)), params.rms_eps)));
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) {
            out_g[j] = __fmul_rn(__fmul_rn(out_g[j], inv_rms), w_g[j]);
        }
    } else {
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) {
            const float v = y_g[j];
            local_sq = __fadd_rn(local_sq, __fmul_rn(v, v));
        }
        const float sum_sq = cuda_core::block_sum256(local_sq, sm_red);
        const float inv_rms =
            __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_sq, static_cast<float>(group_size)), params.rms_eps)));
        for (std::uint32_t j = tid; j < group_size; j += kDecodeThreads) {
            const float normed = __fmul_rn(__fmul_rn(y_g[j], inv_rms), w_g[j]);
            out_g[j] = __fmul_rn(normed, cuda_core::cc_silu(z_g[j]));
        }
    }
}

// ============================================================================
// 3. Transactional replay rollback kernels (enqueue_replay)
//    Replays accepted prefix [0..accepted-1] from published state images.
// ============================================================================
__global__ void __launch_bounds__(kDecodeThreads) mamba2_replay_ssm_kernel(
    Mamba2Params params, Mamba2ReplayArgs args, std::uint32_t p_blocks, std::uint32_t ssm_row_stride,
    std::uint64_t ssm_slot_stride, std::uint64_t ssm_state_stride) {
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t phys_slot = args.slot_ids != nullptr ? args.slot_ids[slot] : slot;
    if (phys_slot == kInvalidSlot) return;

    const std::uint32_t H = params.num_heads;
    const std::uint32_t P = params.head_dim;
    const std::uint32_t N = params.state_size;
    const std::uint32_t G = params.n_groups;
    const std::uint32_t hpg = H / G;
    const std::uint32_t d_inner = H * P;
    const std::uint32_t gn = G * N;

    const std::uint32_t h = blockIdx.x / p_blocks;
    const std::uint32_t pb = blockIdx.x - h * p_blocks;
    if (h >= H) return;

    const std::uint32_t warp_id = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t p = pb * kWarpsPerBlock + warp_id;
    if (p >= P) return;

    const std::uint32_t acc = args.accepted_per_slot != nullptr ? args.accepted_per_slot[slot] : args.accepted;
    const std::uint64_t row_off = static_cast<std::uint64_t>(phys_slot) * ssm_state_stride +
                                  (static_cast<std::uint64_t>(h) * P + p) * N;
    const float* s_pub = args.published_ssm_state + row_off;
    float* s_dst = args.target_ssm_state + row_off;

    if (acc == 0u) {
        if (s_dst != s_pub) {
            for (std::uint32_t n = lane; n < N; n += kWarpSize) s_dst[n] = s_pub[n];
        }
        return;
    }

    const std::uint32_t g = h / hpg;
    const float a_h = m2_load_a(args.ssm_a, h, params.a_is_log);
    const bool emit_y = (args.replay_y_out != nullptr) && args.replay_has_c;
    const float d_h = emit_y ? args.ssm_d[h] : 0.0f;
    const float dt_b = args.dt_is_raw ? args.dt_bias[h] : 0.0f;
    const std::uint32_t dt_off = args.replay_has_c ? (d_inner + 2u * gn) : (d_inner + gn);
    const float* slot_rows = args.replay_ssm_rows + static_cast<std::uint64_t>(slot) * ssm_slot_stride;

    // Fast register-resident path for N <= 128 (4 floats/lane = 128 elements):
    // reads published_ssm_state ONCE and writes target_ssm_state ONCE across all `acc` steps!
    if (N <= 128u) {
        float s_reg[4];
#pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const std::uint32_t n = i * kWarpSize + lane;
            s_reg[i] = n < N ? s_pub[n] : 0.0f;
        }
        for (std::uint32_t r = 0u; r < acc; ++r) {
            const float* row = slot_rows + static_cast<std::uint64_t>(r) * ssm_row_stride;
            const float x_hp = row[static_cast<std::uint64_t>(h) * P + p];
            const float dt_raw = row[dt_off + h];
            const float dt_h = args.dt_is_raw
                                   ? m2_discretize_dt(dt_raw, dt_b, params.time_step_limit_min,
                                                      params.time_step_limit_max)
                                   : dt_raw;
            const float dA = cuda_core::cc_expf(__fmul_rn(dt_h, a_h));
            const float dtx = __fmul_rn(dt_h, x_hp);
            const float* b_g = row + d_inner + static_cast<std::uint64_t>(g) * N;
            const float* c_g = emit_y ? (row + d_inner + gn + static_cast<std::uint64_t>(g) * N) : nullptr;
            float y_acc = 0.0f;
#pragma unroll
            for (std::uint32_t i = 0u; i < 4u; ++i) {
                const std::uint32_t n = i * kWarpSize + lane;
                if (n < N) {
                    const float sn = __fadd_rn(__fmul_rn(dA, s_reg[i]), __fmul_rn(dtx, b_g[n]));
                    s_reg[i] = sn;
                    if (c_g != nullptr) y_acc = __fadd_rn(y_acc, __fmul_rn(sn, c_g[n]));
                }
            }
            if (emit_y) {
                y_acc = cuda_core::warp_sum_xor(y_acc);
                if (lane == 0u) {
                    const std::uint64_t y_slot_base =
                        static_cast<std::uint64_t>(slot) * (args.max_steps != 0u ? args.max_steps : acc) * d_inner;
                    args.replay_y_out[y_slot_base + static_cast<std::uint64_t>(r) * d_inner +
                                      static_cast<std::uint64_t>(h) * P + p] = __fadd_rn(y_acc, __fmul_rn(d_h, x_hp));
                }
            }
        }
#pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const std::uint32_t n = i * kWarpSize + lane;
            if (n < N) s_dst[n] = s_reg[i];
        }
        return;
    }

    // General path for N > 128: step-by-step recurrence over s_dst (starting from s_pub on r = 0).
    for (std::uint32_t r = 0u; r < acc; ++r) {
        const float* row = slot_rows + static_cast<std::uint64_t>(r) * ssm_row_stride;
        const float x_hp = row[static_cast<std::uint64_t>(h) * P + p];
        const float dt_raw = row[dt_off + h];
        const float dt_h = args.dt_is_raw
                               ? m2_discretize_dt(dt_raw, dt_b, params.time_step_limit_min, params.time_step_limit_max)
                               : dt_raw;
        const float dA = cuda_core::cc_expf(__fmul_rn(dt_h, a_h));
        const float dtx = __fmul_rn(dt_h, x_hp);
        const float* b_g = row + d_inner + static_cast<std::uint64_t>(g) * N;
        const float* c_g = emit_y ? (row + d_inner + gn + static_cast<std::uint64_t>(g) * N) : nullptr;
        const float* src = (r == 0u) ? s_pub : s_dst;
        const float y_acc = m2_warp_ssm_row_step(src, s_dst, b_g, c_g, dA, dtx, N, lane);
        if (emit_y && lane == 0u) {
            const std::uint64_t y_slot_base =
                static_cast<std::uint64_t>(slot) * (args.max_steps != 0u ? args.max_steps : acc) * d_inner;
            args.replay_y_out[y_slot_base + static_cast<std::uint64_t>(r) * d_inner +
                              static_cast<std::uint64_t>(h) * P + p] = __fadd_rn(y_acc, __fmul_rn(d_h, x_hp));
        }
    }
}

// O(K) closed-form conv1d ring replay over accepted prefix [0..acc-1]. Safe for in-place target == published.
__global__ void __launch_bounds__(kDecodeThreads) mamba2_replay_conv_kernel(
    Mamba2Params params, Mamba2ReplayArgs args, std::uint32_t conv_row_stride, std::uint64_t conv_slot_stride,
    std::uint64_t conv_state_stride) {
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t phys_slot = args.slot_ids != nullptr ? args.slot_ids[slot] : slot;
    if (phys_slot == kInvalidSlot) return;

    const std::uint32_t conv_ch = params.conv_channels();
    const std::uint32_t c = blockIdx.x * kDecodeThreads + threadIdx.x;
    if (c >= conv_ch) return;

    const std::uint32_t K = params.conv_kernel;
    const std::uint32_t state_taps = params.effective_conv_state_taps();
    if (state_taps == 0u) return;

    const std::uint32_t hist = K - 1u;
    const std::uint32_t load_off = state_taps - hist;  // 0 for [C][K-1], 1 for [C][K]
    const std::uint32_t acc = args.accepted_per_slot != nullptr ? args.accepted_per_slot[slot] : args.accepted;

    const std::uint64_t off = static_cast<std::uint64_t>(phys_slot) * conv_state_stride +
                              static_cast<std::uint64_t>(c) * state_taps;
    const float* pub = args.published_conv_state + off;
    float* dst = args.target_conv_state + off;

    if (acc == 0u) {
        if (dst != pub) {
            for (std::uint32_t j = 0u; j < state_taps; ++j) dst[j] = pub[j];
        }
        return;
    }

    const float* slot_rows = args.replay_conv_rows + static_cast<std::uint64_t>(slot) * conv_slot_stride;
    // Virtual sample stream: [0..hist-1] = pub[load_off..load_off+hist-1], [hist..hist+acc-1] = slot_rows[0..acc-1][c].
    // After `acc` shifts, final state taps hold virtual indices [base .. base + state_taps - 1], base = acc - load_off.
    const std::uint32_t base = acc - load_off;
    float tmp[kMaxConvKernel];
    for (std::uint32_t j = 0u; j < state_taps; ++j) {
        const std::uint32_t idx = base + j;
        if (idx < hist) {
            tmp[j] = pub[load_off + idx];
        } else {
            tmp[j] = slot_rows[static_cast<std::uint64_t>(idx - hist) * conv_row_stride + c];
        }
    }
    for (std::uint32_t j = 0u; j < state_taps; ++j) {
        dst[j] = tmp[j];
    }
}

}  // namespace

std::size_t decode_scratch_bytes(const Mamba2Params& params, std::uint32_t num_slots) noexcept {
    if (!valid_params(params) || num_slots == 0u) return 0u;
    const std::size_t xbc_bytes =
        align_up(static_cast<std::size_t>(num_slots) * params.conv_channels() * sizeof(float), kAlignBytes);
    const std::size_t dt_bytes =
        align_up(static_cast<std::size_t>(num_slots) * params.num_heads * sizeof(float), kAlignBytes);
    const std::size_t y_bytes =
        align_up(static_cast<std::size_t>(num_slots) * params.d_inner() * sizeof(float), kAlignBytes);
    return xbc_bytes + dt_bytes + y_bytes;
}

cudaError_t enqueue_decode(const Mamba2Params& params, const Mamba2StepArgs& args, cudaStream_t stream) {
    if (!valid_params(params)) return cudaErrorInvalidValue;
    if (args.num_slots == 0u || args.num_slots > kMaxGridY) return cudaErrorInvalidValue;
    if (args.in_proj == nullptr || args.out == nullptr || args.ssm_state == nullptr) return cudaErrorInvalidValue;
    if (params.effective_conv_state_taps() > 0u && args.conv_state == nullptr) return cudaErrorInvalidValue;
    if (args.weights.conv_weight == nullptr || args.weights.dt_bias == nullptr || args.weights.ssm_a == nullptr ||
        args.weights.ssm_d == nullptr || args.weights.norm_weight == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (params.conv_bias && args.weights.conv_bias == nullptr) return cudaErrorInvalidValue;

    const std::uint32_t out_stride = args.out_stride != 0u ? args.out_stride : params.d_inner();
    if (out_stride < params.d_inner()) return cudaErrorInvalidValue;
    const std::uint32_t min_rep_ssm = params.replay_row_floats(args.replay_has_c);
    const std::uint32_t replay_ssm_stride = args.replay_ssm_stride != 0u ? args.replay_ssm_stride : min_rep_ssm;
    if (args.replay_ssm_out != nullptr && replay_ssm_stride < min_rep_ssm) return cudaErrorInvalidValue;

    const std::uint64_t ssm_stride =
        args.ssm_state_stride != 0ull ? args.ssm_state_stride : params.ssm_state_elements();
    const std::uint64_t conv_stride =
        args.conv_state_stride != 0ull ? args.conv_state_stride : params.conv_state_elements();
    if (ssm_stride < params.ssm_state_elements() || conv_stride < params.conv_state_elements()) {
        return cudaErrorInvalidValue;
    }

    const std::size_t need_scratch = decode_scratch_bytes(params, args.num_slots);
    const bool use_split =
        (args.scratch != nullptr) && (args.scratch_bytes >= need_scratch) && (args.num_slots < 8u);

    if (use_split) {
        auto* base = static_cast<std::uint8_t*>(args.scratch);
        const std::size_t xbc_bytes =
            align_up(static_cast<std::size_t>(args.num_slots) * params.conv_channels() * sizeof(float), kAlignBytes);
        const std::size_t dt_bytes =
            align_up(static_cast<std::size_t>(args.num_slots) * params.num_heads * sizeof(float), kAlignBytes);
        auto* ws_xbc = reinterpret_cast<float*>(base);
        auto* ws_dt = reinterpret_cast<float*>(base + xbc_bytes);
        auto* ws_y = reinterpret_cast<float*>(base + xbc_bytes + dt_bytes);

        const std::uint32_t conv_blocks = (params.conv_channels() + kDecodeThreads - 1u) / kDecodeThreads;
        const dim3 conv_grid(conv_blocks, args.num_slots);
        if (params.conv_kernel == 4u) {
            mamba2_decode_conv_dt_kernel<4u><<<conv_grid, kDecodeThreads, 0u, stream>>>(
                params, args, ws_xbc, ws_dt, replay_ssm_stride, conv_stride);
        } else {
            mamba2_decode_conv_dt_kernel<0u><<<conv_grid, kDecodeThreads, 0u, stream>>>(
                params, args, ws_xbc, ws_dt, replay_ssm_stride, conv_stride);
        }
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

        const std::uint32_t p_blocks = (params.head_dim + kWarpsPerBlock - 1u) / kWarpsPerBlock;
        const dim3 ssm_grid(params.num_heads * p_blocks, args.num_slots);
        const std::size_t ssm_smem = static_cast<std::size_t>(2u * params.state_size) * sizeof(float);
        mamba2_decode_ssm_split_kernel<<<ssm_grid, kDecodeThreads, ssm_smem, stream>>>(
            params, args, ws_xbc, ws_dt, ws_y, p_blocks, ssm_stride);
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

        const dim3 norm_grid(params.n_groups, args.num_slots);
        mamba2_rms_norm_gated_decode_kernel<<<norm_grid, kDecodeThreads, 0u, stream>>>(
            params, args, ws_y, out_stride);
        return cudaGetLastError();
    }

    // Zero-scratch single-launch fused group decode: grid = (n_groups, num_slots), block = 256.
    const std::size_t smem_floats = static_cast<std::size_t>(2u * params.group_size()) +
                                    static_cast<std::size_t>(2u * params.state_size) +
                                    static_cast<std::size_t>(3u * params.heads_per_group()) + 8u;
    const std::size_t smem_bytes = smem_floats * sizeof(float);
    const dim3 fused_grid(params.n_groups, args.num_slots);
    if (params.conv_kernel == 4u) {
        mamba2_decode_fused_group_kernel<4u><<<fused_grid, kDecodeThreads, smem_bytes, stream>>>(
            params, args, out_stride, replay_ssm_stride, ssm_stride, conv_stride);
    } else {
        mamba2_decode_fused_group_kernel<0u><<<fused_grid, kDecodeThreads, smem_bytes, stream>>>(
            params, args, out_stride, replay_ssm_stride, ssm_stride, conv_stride);
    }
    return cudaGetLastError();
}

cudaError_t enqueue_replay(const Mamba2Params& params, const Mamba2ReplayArgs& args, cudaStream_t stream) {
    if (!valid_params(params)) return cudaErrorInvalidValue;
    if (args.num_slots == 0u || args.num_slots > kMaxGridY) return cudaErrorInvalidValue;
    if (args.published_ssm_state == nullptr || args.target_ssm_state == nullptr || args.ssm_a == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (args.dt_is_raw && args.dt_bias == nullptr) return cudaErrorInvalidValue;
    if (args.replay_y_out != nullptr && (!args.replay_has_c || args.ssm_d == nullptr)) return cudaErrorInvalidValue;

    const bool do_conv = (args.published_conv_state != nullptr) && (args.target_conv_state != nullptr) &&
                         (args.replay_conv_rows != nullptr) && (params.effective_conv_state_taps() > 0u);

    // Host-known zero acceptance with in-place state: queue zero work (published state stays untouched).
    if (args.accepted_per_slot == nullptr && args.accepted == 0u &&
        args.target_ssm_state == args.published_ssm_state &&
        (!do_conv || args.target_conv_state == args.published_conv_state)) {
        return cudaSuccess;
    }

    if ((args.accepted_per_slot != nullptr || args.accepted > 0u) && args.replay_ssm_rows == nullptr) {
        return cudaErrorInvalidValue;
    }

    const std::uint32_t min_ssm_row = params.replay_row_floats(args.replay_has_c);
    const std::uint32_t ssm_row_stride = args.replay_ssm_row_stride != 0u ? args.replay_ssm_row_stride : min_ssm_row;
    if (ssm_row_stride < min_ssm_row) return cudaErrorInvalidValue;

    const std::uint32_t conv_row_stride =
        args.replay_conv_row_stride != 0u ? args.replay_conv_row_stride : params.conv_channels();
    if (do_conv && conv_row_stride < params.conv_channels()) return cudaErrorInvalidValue;

    const std::uint32_t steps_cap = args.max_steps != 0u ? args.max_steps : args.accepted;
    if (args.num_slots > 1u && args.replay_ssm_slot_stride == 0ull && steps_cap == 0u) return cudaErrorInvalidValue;

    const std::uint64_t ssm_slot_stride = args.replay_ssm_slot_stride != 0ull
                                              ? args.replay_ssm_slot_stride
                                              : static_cast<std::uint64_t>(steps_cap) * ssm_row_stride;
    const std::uint64_t conv_slot_stride = args.replay_conv_slot_stride != 0ull
                                               ? args.replay_conv_slot_stride
                                               : static_cast<std::uint64_t>(steps_cap) * conv_row_stride;
    const std::uint64_t ssm_state_stride =
        args.ssm_state_stride != 0ull ? args.ssm_state_stride : params.ssm_state_elements();
    const std::uint64_t conv_state_stride =
        args.conv_state_stride != 0ull ? args.conv_state_stride : params.conv_state_elements();
    if (ssm_state_stride < params.ssm_state_elements() ||
        (do_conv && conv_state_stride < params.conv_state_elements())) {
        return cudaErrorInvalidValue;
    }

    const std::uint32_t p_blocks = (params.head_dim + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    const dim3 ssm_grid(params.num_heads * p_blocks, args.num_slots);
    mamba2_replay_ssm_kernel<<<ssm_grid, kDecodeThreads, 0u, stream>>>(
        params, args, p_blocks, ssm_row_stride, ssm_slot_stride, ssm_state_stride);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return err;

    if (do_conv) {
        const std::uint32_t conv_blocks = (params.conv_channels() + kDecodeThreads - 1u) / kDecodeThreads;
        const dim3 conv_grid(conv_blocks, args.num_slots);
        mamba2_replay_conv_kernel<<<conv_grid, kDecodeThreads, 0u, stream>>>(
            params, args, conv_row_stride, conv_slot_stride, conv_state_stride);
        return cudaGetLastError();
    }

    return cudaSuccess;
}

}  // namespace strix::cuda::mamba2
