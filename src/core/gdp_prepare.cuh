#pragma once

#include "core/act_q8_1.cuh"

namespace strix::core::gdp {

template<class T>
__device__ __forceinline__ T lane_zero(T x) {
#ifdef __HIPCC__
    return __shfl(x, 0, 32);
#else
    return __shfl_sync(0xffffffffU, x, 0, 32);
#endif
}

template<int R>
__device__ __forceinline__ void prepare_gates(float *decay_b, float *beta_b, const float *log_a,
                                              const float *bias, unsigned heads, unsigned h,
                                              unsigned tok, float floor_val) {
    const float la_exp = expf(log_a[h]);
    const float dt = decay_b[size_t(tok) * heads + h] + bias[h];
    decay_b[size_t(tok) * heads + h] =
        expf(fmaxf(floor_val, -la_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))))));
    float *bp = beta_b + (size_t(tok) * heads + h) * R;
#pragma unroll
    for (int r = 0; r < R; ++r)
        bp[r] = 1.f / (1.f + expf(-bp[r]));
}

template <int R>
__global__ void gdp_precompute_gates_kernel(float *__restrict__ decay_b, float *__restrict__ beta_b,
                                            const float *__restrict__ log_a, const float *__restrict__ bias,
                                            unsigned heads, unsigned n_tok, float floor_val) {
    const unsigned h = blockIdx.x;
    const unsigned tok = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= n_tok) return;
    strix::core::gdp::prepare_gates<R>(decay_b, beta_b, log_a, bias, heads, h, tok, floor_val);
}

template<int K, int V, int R>
__device__ __forceinline__ void normalize_qk(float *x_conv_b, unsigned heads, float qk_eps) {
    constexpr int W = K + (K + V) * R;
    const unsigned h = blockIdx.x, tok = blockIdx.y;
    const unsigned wid = threadIdx.x >> 5, lane = threadIdx.x & 31U;
    if (wid > R) return;
    float *base = x_conv_b + size_t(tok) * heads * W + h * W + wid * K;
    float ss = 0.f;
    for (int i = int(lane); i < K; i += 32) {
        const float v = base[i];
        ss = fmaf(v, v, ss);
    }
    ss = lane_zero(act_q8_1::warp_sum32(ss)) + qk_eps;
    const float inv = 1.f / sqrtf(ss);
    for (int i = int(lane); i < K; i += 32) base[i] *= inv;
}

template<int K, int V, int R>
__global__ void gdp_qk_l2norm_batch_kernel(float *__restrict__ x_conv_b, unsigned heads, float qk_eps) {
    normalize_qk<K, V, R>(x_conv_b, heads, qk_eps);
}

#ifdef __HIPCC__
// Launch after all convolution tiles complete. Each block owns one
// (head, token), with one wave per Q/K vector and disjoint gate storage.
template<int K, int V, int R>
__global__ void qk_gates_kernel(float *x_conv_b, unsigned heads, float qk_eps,
                                float *decay, float *beta, const float *log_a,
                                const float *bias, float floor_val) {
    normalize_qk<K, V, R>(x_conv_b, heads, qk_eps);
    if (threadIdx.x == 0)
        prepare_gates<R>(decay, beta, log_a, bias, heads, blockIdx.x, blockIdx.y, floor_val);
}
#endif

// One device cursor per segment so graph replay needs neither a host step
// nor a block fence. Only lane zero accesses the cursor, even on reset.
template<bool Reset>
__device__ __forceinline__ unsigned take_phase(unsigned *phase, unsigned h, unsigned wid, unsigned lane) {
    unsigned slot = 0;
    if (lane == 0) {
        unsigned &cursor = phase[h * 7U + wid];
        slot = cursor;
        cursor = Reset ? 0U : (slot + 1U) & 3U;
    }
    return lane_zero(slot);
}

template<int K, int V, int R>
__global__ void canonical_history(float *history, unsigned *phase) {
    static_assert(K == 128 && V == 64 && R == 3);
    const unsigned wid = threadIdx.x / 32U, lane = threadIdx.x % 32U;
    const unsigned slot = take_phase<true>(phase, blockIdx.x, wid, lane);
    if (!slot) return;
    constexpr unsigned qk = (R + 1) * K;
    const unsigned base = blockIdx.x * (qk + R * V) + (wid <= R ? wid * K : qk + (wid - R - 1) * V);
    for (unsigned d = lane; d < (wid <= R ? K : V); d += 32U) {
        float *row = history + (base + d) * 4U;
        float tmp[4];
#pragma unroll
        for (unsigned t = 0; t < 4; ++t) tmp[t] = row[(slot + t) & 3U];
#pragma unroll
        for (unsigned t = 0; t < 4; ++t) row[t] = tmp[t];
    }
}

// Fused GDP pack + conv1d+SiLU + Q/K L2 norm + gate precompute (tiled prefill or single-tile verify).
// Eliminates gdp_qkv intermediate write/read (~35 GB HBM @ PF 8K), gdp_taps copy, and xconv L2-norm round-trip (~27 GB HBM).
// Zero shared memory, zero __syncthreads(): warps 0..3 own Q,K0..K2 (4 ch/lane), warps 4..6 own V0..V2 (2 ch/lane),
// warp 7 computes retain/beta for all BT tokens in parallel. Each thread slides a 4-tap window in registers.
template <int K, int V, int R, int TCONV, int BT = 16, bool Verify = false, bool Ring = false>
__global__ void __launch_bounds__(256)
gdp_pack_conv_l2_gates_kernel(
    const float *__restrict__ q_in, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ tc, const float *__restrict__ beta_rh, float *__restrict__ decay_io,
    const float *__restrict__ log_a, const float *__restrict__ dt_bias,
    const float *__restrict__ prev_hist, float *__restrict__ out_hist,
    float *__restrict__ out_xconv, float *__restrict__ out_beta,
    unsigned heads, unsigned n_tok, float qk_eps, float floor_val,
    float *__restrict__ snapshots = nullptr, unsigned stride = 0, unsigned *phase = nullptr) {
    static_assert(!Ring || (Verify && BT == 1));
    static_assert(K == 128 && V == 64 && R == 3 && TCONV == 4);
    constexpr int QW = K, KW = K * R, W = K + (K + V) * R;
    const unsigned h = blockIdx.x;
    const unsigned tok0 = blockIdx.y * BT;
    if (h >= heads || tok0 >= n_tok) return;
    const unsigned t_end = min(tok0 + unsigned(BT), n_tok);
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;

    // Warp 7: precompute retain[tok, h] and beta[tok, h, 0..R-1] for the BT tokens in parallel.
    if (wid == 7U) {
        const float la_exp = expf(__ldg(log_a + h));
        const float bias_h = __ldg(dt_bias + h);
        for (unsigned ti = lane; ti < (t_end - tok0); ti += 32U) {
            const unsigned tok = tok0 + ti;
            const float dt = __ldg(decay_io + size_t(tok) * heads + h) + bias_h;
            decay_io[size_t(tok) * heads + h] =
                expf(fmaxf(floor_val, -la_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))))));
            const float *bin = beta_rh + size_t(tok) * (size_t(R) * heads) + h;
            float *bout = out_beta + (size_t(tok) * heads + h) * R;
#pragma unroll
            for (int r = 0; r < R; ++r)
                bout[r] = 1.f / (1.f + expf(-__ldg(bin + size_t(r) * heads)));
        }
        return;
    }

    unsigned slot = 0;
    if constexpr (Ring) slot = take_phase<false>(phase, h, wid, lane);
    const bool is_qk = (wid <= unsigned(R));
    const unsigned n_per_lane = is_qk ? (K / 32) : (V / 32);  // 4 for Q/K, 2 for V
    const unsigned ch_base_in_head = is_qk ? (wid * K) : (QW + KW + (wid - unsigned(R + 1)) * V);

    // Input base pointer and token stride for this warp's segment (Q, K_r, or V_r).
    const float *in_base;
    size_t in_tok_stride;
    unsigned src_base;
    if (wid == 0U) {
        in_base = q_in + h * QW;
        in_tok_stride = size_t(heads) * QW;
        src_base = h * QW;
    } else if (is_qk) {
        const unsigned r = wid - 1U;
        const unsigned koff = (r * heads + h) * K;
        in_base = k_in + koff;
        in_tok_stride = size_t(heads) * KW;
        src_base = heads * QW + koff;
    } else {
        const unsigned r = wid - unsigned(R + 1);
        const unsigned voff = (r * heads + h) * V;
        in_base = v_in + voff;
        in_tok_stride = size_t(heads) * (size_t(R) * V);
        src_base = heads * (QW + KW) + voff;
    }

    // Load 4-tap conv weights and seed sliding window [tok0-3 .. tok0-1] once per tile.
    float w[4][TCONV];
    float p[4][TCONV - 1];
    const unsigned hc_base = h * W + ch_base_in_head;
#pragma unroll
    for (unsigned j = 0; j < 4U; ++j) {
        if (j < n_per_lane) {
            const unsigned d = lane + 32U * j;
            const unsigned src = src_base + d;
            const unsigned c = hc_base + d;
#pragma unroll
            for (int t = 0; t < TCONV; ++t) w[j][t] = __ldg(tc + size_t(src) * TCONV + t);
#pragma unroll
            for (int t = 0; t < TCONV - 1; ++t) {
                const int st = int(tok0) + t - (TCONV - 1);
                // Verify owns the whole sequence and updates live history in place.
                if constexpr (Ring) p[j][t] = out_hist[size_t(c) * TCONV + ((slot + t + 1U) & 3U)];
                else if constexpr (Verify) p[j][t] = out_hist[size_t(c) * TCONV + t + 1];
                else p[j][t] = (st < 0) ? __ldg(prev_hist + size_t(c) * TCONV + (st + TCONV))
                                   : __ldg(in_base + size_t(st) * in_tok_stride + d);
            }
        }
    }

    const size_t out_tok_stride = size_t(heads) * W;
    for (unsigned tok = tok0; tok < t_end; ++tok) {
        float y[4];
        float ss = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            if (j < n_per_lane) {
                const unsigned d = lane + 32U * j;
                const float cur = __ldg(in_base + size_t(tok) * in_tok_stride + d);
                float a = 0.f;
#pragma unroll
                for (int t = 0; t < TCONV - 1; ++t) a = fmaf(p[j][t], w[j][t], a);
                a = fmaf(cur, w[j][TCONV - 1], a);
                if constexpr (Ring) {
                    out_hist[size_t(hc_base + d) * TCONV + slot] = cur;
                } else if constexpr (Verify) {
                    // Partial prefixes restore from snapshots. Full acceptance keeps live state.
                    float *dst = tok + 1U == n_tok ? out_hist : snapshots + size_t(tok) * stride;
                    dst += size_t(hc_base + d) * TCONV;
#pragma unroll
                    for (int t = 0; t < TCONV - 1; ++t) dst[t] = p[j][t];
                    dst[TCONV - 1] = cur;
                }
                // Shift sliding window in registers.
#pragma unroll
                for (int t = 0; t < TCONV - 2; ++t) p[j][t] = p[j][t + 1];
                p[j][TCONV - 2] = cur;
                const float v = a / (1.f + (Verify ? expf(-a) : __expf(-a)));
                y[j] = v;
                if (is_qk) ss = fmaf(v, v, ss);
            }
        }
        float *out_ptr = out_xconv + size_t(tok) * out_tok_stride + hc_base;
        if (is_qk) {
            ss = lane_zero(strix::core::act_q8_1::warp_sum32(ss)) + qk_eps;
            const float inv = Verify ? 1.f / sqrtf(ss) : rsqrtf(ss);
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                if (j < n_per_lane) out_ptr[lane + 32U * j] = y[j] * inv;
            }
        } else {
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                if (j < n_per_lane) out_ptr[lane + 32U * j] = y[j];
            }
        }
    }

    // Last tile saves final 4-tap history window.
    if (!Verify && t_end == n_tok) {
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            if (j < n_per_lane) {
                const unsigned d = lane + 32U * j;
                const unsigned c = hc_base + d;
                // p[j][0..2] holds tokens [n_tok-3 .. n_tok-1]; slot 0 holds n_tok-4 (matches gdp_conv_silu_parallel_kernel).
                const int st0 = int(n_tok) - TCONV;
                out_hist[size_t(c) * TCONV + 0] = (st0 < 0)
                    ? __ldg(prev_hist + size_t(c) * TCONV + (st0 + TCONV))
                    : __ldg(in_base + size_t(st0) * in_tok_stride + d);
#pragma unroll
                for (int t = 1; t < TCONV; ++t)
                    out_hist[size_t(c) * TCONV + t] = p[j][t - 1];
            }
        }
    }
}

} // namespace strix::core::gdp
