#pragma once
// Chunked WY FP16 WMMA GDP recurrence (C=16, M=48 for K=128, V=64, R=3, HIST=4)
// and BQ=16 WMMA MQA FlashAttention for NemoChonk-Flash-422B prefill on gfx1151.

#if defined(__HIPCC__)

#include "strix/hip/legacy_intrinsics.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

namespace strix::nemochonk::flash_wy_fa {

namespace sf = weight::scalar_float;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using F32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ F32x8 wmma_f16(Half16 a, Half16 b, F32x8 c) {
    return STRIX_HIP_WMMA_F16(a, b, c);
}

__device__ __forceinline__ Half16 load_h16(const _Float16 *p) {
    Half16 r;
#pragma unroll
    for (unsigned i = 0; i < 16U; ++i) r[i] = p[i];
    return r;
}

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// ============================================================================
// 1. Chunked WY GDP Recurrence (C=16 tokens, R=3 updates/token => M=48 steps)
// ============================================================================
struct GdpWyWorkspace {
    _Float16 *q_dec = nullptr;   // [H, n_chunks, 16, 128] (decayed by gamma_t = exp(g_t))
    _Float16 *k_end = nullptr;   // [H, n_chunks, 48, 128] (decayed by exp(g_last - g_m))
    _Float16 *w_mat = nullptr;   // [H, n_chunks, 48, 64]  = T * (beta * V)
    _Float16 *a_mat = nullptr;   // [H, n_chunks, 48, 128] = T * (beta * gamma * K)
    _Float16 *p_mat = nullptr;   // [H, n_chunks, 16, 48]  = causal Q * K^T * decay
    float *gamma_end = nullptr;  // [H, n_chunks]          = exp(g_last)
    unsigned max_chunks = 0;
};

// Scratch size helper (in elements)
inline std::size_t wy_q_dec_elems(unsigned H, unsigned max_chunks) { return std::size_t(H) * max_chunks * 16U * 128U; }
inline std::size_t wy_k_end_elems(unsigned H, unsigned max_chunks) { return std::size_t(H) * max_chunks * 48U * 128U; }
inline std::size_t wy_w_elems(unsigned H, unsigned max_chunks)     { return std::size_t(H) * max_chunks * 48U * 64U; }
inline std::size_t wy_a_elems(unsigned H, unsigned max_chunks)     { return std::size_t(H) * max_chunks * 48U * 128U; }
inline std::size_t wy_p_elems(unsigned H, unsigned max_chunks)     { return std::size_t(H) * max_chunks * 16U * 48U; }
inline std::size_t wy_g_elems(unsigned H, unsigned max_chunks)     { return std::size_t(H) * max_chunks; }

// Prep kernel: 1 CTA per (head, chunk). Computes conv1d+SiLU+L2norm, cumulative log-decay,
// exact lower-triangular T = (I + L)^(-1) in FP32, and writes FP16 {q_dec, k_end, W, A, P, gamma_end}.
// Also updates `history` on the last chunk (chunk == gridDim.y - 1).
__global__ __launch_bounds__(256) void gdp_wy_prep_kernel(
    const float *__restrict__ history,   // [H, W, HIST] (W=704, HIST=4) read-only in prep!
    const float *__restrict__ input,     // [T, H, W]
    const float *__restrict__ taps,      // [H, W, HIST]
    const float *__restrict__ beta,      // [T, H, R]
    const float *__restrict__ decay,     // [T, H]
    const float *__restrict__ log_a,     // [H]
    const float *__restrict__ bias,      // [H]
    unsigned n_tok,
    float floor_val, float qk_eps,
    GdpWyWorkspace ws) {
    constexpr int K = 128;
    constexpr int V = 64;
    constexpr int R = 3;
    constexpr int HIST = 4;
    constexpr int C = 16;
    constexpr int M = C * R;             // 48
    constexpr int W = K + (K + V) * R;   // 704
    constexpr int SK = K + 8;            // 136 (bank-conflict-free stride for FP16? Keep 128 aligned for WMMA)

    const unsigned h = blockIdx.x;
    const unsigned ch = blockIdx.y;
    const unsigned H = gridDim.x;
    const unsigned n_chunks = gridDim.y;
    const unsigned first = ch * C;
    const unsigned m_tok = min(unsigned(C), n_tok - first);
    const unsigned m_steps = m_tok * R;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;

    __shared__ _Float16 s_q[C * K];          // 4 KiB
    __shared__ _Float16 s_k[M * K];          // 12 KiB
    __shared__ float s_v[M * V];             // 12 KiB
    __shared__ float s_g_tok[C];
    __shared__ float s_beta[M];
    __shared__ float s_kk[M * M];            // 9 KiB
    __shared__ float s_qk[C * M];            // 3 KiB
    __shared__ float s_T[M * (M + 1)];       // 9.4 KiB (unit lower triangular inverse)

    // 1. Compute conv1d + SiLU + L2 norm for all 16 tokens in this chunk.
    //    Use 8 warps: each warp handles 2 tokens (t = wid, wid + 8).
    //    Zero-pad rows t >= m_tok.
    for (int t = int(wid); t < C; t += 8) {
        const unsigned tok = first + unsigned(t);
        const bool live = (unsigned(t) < m_tok);
        float q_row[4];
        float k_row[R][4];
        float q_ss = 0.0f;
        float k_ss[R] = {0.0f, 0.0f, 0.0f};
        if (live) {
            // Q: channels 0..127 (4 per lane)
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ch_i = p * 32 + int(lane);
                const int g_ch = int(h) * W + ch_i;
                const float *tp = taps + g_ch * HIST;
                float a = 0.0f;
#pragma unroll
                for (int u = 0; u < HIST; ++u) {
                    const int src_t = int(tok) - (HIST - 1) + u;
                    const float val = (src_t < 0)
                        ? history[g_ch * HIST + (src_t + HIST)]
                        : input[(std::size_t(src_t) * H + h) * W + ch_i];
                    a = fmaf(val, tp[u], a);
                }
                const float sv = a / (1.0f + expf(-a));
                q_row[p] = sv;
                q_ss = fmaf(sv, sv, q_ss);
            }
            const float q_inv = rsqrtf(warp_sum32(q_ss) + qk_eps);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ch_i = p * 32 + int(lane);
                s_q[t * K + ch_i] = static_cast<_Float16>(q_row[p] * q_inv);
            }

            // K_r: r=0..2, channels (1+r)*128 .. (2+r)*128 - 1
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ch_i = (1 + r) * K + p * 32 + int(lane);
                    const int g_ch = int(h) * W + ch_i;
                    const float *tp = taps + g_ch * HIST;
                    float a = 0.0f;
#pragma unroll
                    for (int u = 0; u < HIST; ++u) {
                        const int src_t = int(tok) - (HIST - 1) + u;
                        const float val = (src_t < 0)
                            ? history[g_ch * HIST + (src_t + HIST)]
                            : input[(std::size_t(src_t) * H + h) * W + ch_i];
                        a = fmaf(val, tp[u], a);
                    }
                    const float sv = a / (1.0f + expf(-a));
                    k_row[r][p] = sv;
                    k_ss[r] = fmaf(sv, sv, k_ss[r]);
                }
                const float k_inv = rsqrtf(warp_sum32(k_ss[r]) + qk_eps);
                const int m_idx = t * R + r;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int d_i = p * 32 + int(lane);
                    s_k[m_idx * K + d_i] = static_cast<_Float16>(k_row[r][p] * k_inv);
                }
            }

            // V_r: r=0..2, channels (1+R)*K + r*V .. +V-1 (2 per lane)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int m_idx = t * R + r;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int d_i = p * 32 + int(lane);
                    const int ch_i = (1 + R) * K + r * V + d_i;
                    const int g_ch = int(h) * W + ch_i;
                    const float *tp = taps + g_ch * HIST;
                    float a = 0.0f;
#pragma unroll
                    for (int u = 0; u < HIST; ++u) {
                        const int src_t = int(tok) - (HIST - 1) + u;
                        const float val = (src_t < 0)
                            ? history[g_ch * HIST + (src_t + HIST)]
                            : input[(std::size_t(src_t) * H + h) * W + ch_i];
                        a = fmaf(val, tp[u], a);
                    }
                    s_v[m_idx * V + d_i] = a / (1.0f + expf(-a));
                }
            }
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) s_q[t * K + p * 32 + lane] = _Float16(0.0f);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int m_idx = t * R + r;
#pragma unroll
                for (int p = 0; p < 4; ++p) s_k[m_idx * K + p * 32 + lane] = _Float16(0.0f);
#pragma unroll
                for (int p = 0; p < 2; ++p) s_v[m_idx * V + p * 32 + lane] = 0.0f;
            }
        }
    }

    // 2. Cumulative log-decay and sigmoid(beta) in warp 0
    if (tid == 0) {
        const float exp_a_log = expf(log_a[h]);
        const float bias_h = bias[h];
        float g_acc = 0.0f;
        for (unsigned t = 0; t < C; ++t) {
            if (t < m_tok) {
                const unsigned tok = first + t;
                const float dt = decay[std::size_t(tok) * H + h] + bias_h;
                const float lr = fmaxf(floor_val, -exp_a_log * (fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt)))));
                g_acc += lr;
                s_g_tok[t] = g_acc;
                const float *bp = beta + (std::size_t(tok) * H + h) * R;
#pragma unroll
                for (int r = 0; r < R; ++r) s_beta[t * R + r] = 1.0f / (1.0f + expf(-bp[r]));
            } else {
                s_g_tok[t] = g_acc;
#pragma unroll
                for (int r = 0; r < R; ++r) s_beta[t * R + r] = 0.0f;
            }
        }
    }
    __syncthreads();

    const float g_last = s_g_tok[m_tok - 1U];
    const std::size_t hc = std::size_t(h) * n_chunks + ch;
    if (tid == 0) ws.gamma_end[hc] = expf(g_last);

    // 3. Compute K*K^T [48x48] (9 tiles of 16x16) and Q*K^T [16x48] (3 tiles of 16x16) using FP16 WMMA!
    //    Total 12 tiles across 8 warps.
    for (unsigned tile = wid; tile < 12U; tile += 8U) {
        const bool is_q = (tile >= 9U);
        const unsigned tr = is_q ? 0U : ((tile / 3U) * 16U);
        const unsigned tc = is_q ? ((tile - 9U) * 16U) : ((tile % 3U) * 16U);
        F32x8 acc = {};
        if (!is_q && tr < tc) {
            // Strictly upper block: skip (not needed for lower-triangular L)
        } else {
            const _Float16 *lhs = is_q ? s_q : s_k;
#pragma unroll
            for (unsigned p = 0; p < K / 16U; ++p) {
                const Half16 a = load_h16(lhs + (tr + l16) * K + p * 16U);
                const Half16 b = load_h16(s_k + (tc + l16) * K + p * 16U);
                acc = wmma_f16(a, b, acc);
            }
        }
        if (is_q) {
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = 2U * e + rh;
                const unsigned c = tc + l16;
                s_qk[r * M + c] = acc[e];
            }
        } else {
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned r = tr + 2U * e + rh;
                const unsigned c = tc + l16;
                s_kk[r * M + c] = acc[e];
            }
        }
    }
    __syncthreads();

    // 4. Write P [16x48], q_dec [16x128], k_end [48x128]
    _Float16 *out_p = ws.p_mat + hc * (C * M);
    for (unsigned idx = tid; idx < C * M; idx += 256U) {
        const unsigned t = idx / M;
        const unsigned m = idx % M;
        const unsigned m_tok_i = m / R;
        float pv = 0.0f;
        if (t < m_tok && m < m_steps && m <= t * R + (R - 1U)) {
            const float gd = s_g_tok[t] - s_g_tok[m_tok_i];
            pv = s_qk[idx] * expf(gd);
        }
        out_p[idx] = static_cast<_Float16>(pv);
    }
    _Float16 *out_qd = ws.q_dec + hc * (C * K);
    for (unsigned idx = tid; idx < C * K; idx += 256U) {
        const unsigned t = idx / K;
        const float g = (t < m_tok) ? expf(s_g_tok[t]) : 0.0f;
        out_qd[idx] = static_cast<_Float16>(float(s_q[idx]) * g);
    }
    _Float16 *out_ke = ws.k_end + hc * (M * K);
    for (unsigned idx = tid; idx < M * K; idx += 256U) {
        const unsigned m = idx / K;
        const unsigned t = m / R;
        const float g = (m < m_steps) ? expf(g_last - s_g_tok[t]) : 0.0f;
        out_ke[idx] = static_cast<_Float16>(float(s_k[idx]) * g);
    }

    // 5. Build L[i,j] in s_T (read-only after build) and invert T = (I + L)^(-1) using
    //    race-free block-wise 16x16 inversion (3 diagonal blocks in parallel on warps 0..2,
    //    then 3 off-diagonal 16x16 blocks).
    __shared__ _Float16 s_Th[M * M];   // 4.5 KiB (reuses LDS? Let's keep explicit, check total <= 64 KiB)
    for (unsigned idx = tid; idx < M * M; idx += 256U) {
        const unsigned i = idx / M;
        const unsigned j = idx % M;
        float val = 0.0f;
        if (i == j) val = 1.0f;
        else if (i > j && i < m_steps) {
            const unsigned ti = i / R;
            const unsigned tj = j / R;
            val = -s_beta[i] * expf(s_g_tok[ti] - s_g_tok[tj]) * s_kk[i * M + j];
        }
        s_T[i * (M + 1) + j] = val;
    }
    __syncthreads();

    // 5a. Invert the three 16x16 diagonal blocks in parallel (1 warp per block, zero __syncthreads!).
    //     Read row i into `row_val` BEFORE writing back so zero RAW/WAR race across threads!
    if (wid < 3U) {
        const unsigned base = wid * 16U;
        for (unsigned i = 1U; i < 16U; ++i) {
            const unsigned gi = base + i;
            const unsigned gj = base + lane;
            float sum = 0.0f;
            if (lane < i) {
                sum = s_T[gi * (M + 1) + gj];
                for (unsigned k = lane + 1U; k < i; ++k) {
                    sum += s_T[gi * (M + 1) + (base + k)] * s_T[(base + k) * (M + 1) + gj];
                }
            }
            __syncwarp();
            if (lane < i) {
                s_T[gi * (M + 1) + gj] = sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // 5b. Off-diagonal blocks:
    //     T10 = -T11 * (-L10) * T00  (note s_T holds -L in strictly lower blocks!)
    //     T21 = -T22 * (-L21) * T11
    //     First compute M10 = (-L10) * T00, M21 = (-L21) * T11, M20 = (-L20) * T00
    //     into s_kk (no longer needed!) in parallel with all 256 threads!
    //     Recall: s_T[i, j] = -L[i, j] for off-diagonal lower blocks.
    //     So T10 = T11 * (-L10) * T00, T21 = T22 * (-L21) * T11,
    //     T20 = T22 * ((-L20) * T00 + (-L21) * T10)!
    //     Note sign: (I + L) T = I => L10 T00 + (I+L11) T10 = 0 => T10 = T11 (-L10) T00. Exact!
    for (unsigned idx = tid; idx < 3U * 256U; idx += 256U) {
        const unsigned blk = idx >> 8;     // 0: M10, 1: M21, 2: M20
        const unsigned r = (idx >> 4) & 15U;
        const unsigned c = idx & 15U;
        const unsigned lr = (blk == 0U ? 16U : 32U) + r;
        const unsigned lc = (blk == 1U ? 16U : 0U);
        float acc = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < 16U; ++k) {
            acc = fmaf(s_T[lr * (M + 1) + (lc + k)], s_T[(lc + k) * (M + 1) + (lc + c)], acc);
        }
        s_kk[blk * 256U + r * 16U + c] = acc;
    }
    __syncthreads();

    // T10 = T11 * M10, T21 = T22 * M21
    for (unsigned idx = tid; idx < 2U * 256U; idx += 256U) {
        const unsigned blk = idx >> 8;     // 0: T10, 1: T21
        const unsigned r = (idx >> 4) & 15U;
        const unsigned c = idx & 15U;
        const unsigned tr = (blk == 0U ? 16U : 32U);
        const unsigned tc = (blk == 0U ? 0U : 16U);
        float acc = 0.0f;
#pragma unroll
        for (unsigned k = 0; k <= r; ++k) {
            acc = fmaf(s_T[(tr + r) * (M + 1) + (tr + k)], s_kk[blk * 256U + k * 16U + c], acc);
        }
        s_T[(tr + r) * (M + 1) + (tc + c)] = acc;
    }
    __syncthreads();

    // M20 += (-L21) * T10 -> reuse s_kk[2 * 256]
    for (unsigned idx = tid; idx < 256U; idx += 256U) {
        const unsigned r = idx >> 4;
        const unsigned c = idx & 15U;
        float acc = s_kk[2U * 256U + r * 16U + c];
#pragma unroll
        for (unsigned k = 0; k < 16U; ++k) {
            acc = fmaf(s_T[(32U + r) * (M + 1) + (16U + k)], s_T[(16U + k) * (M + 1) + c], acc);
        }
        s_kk[2U * 256U + r * 16U + c] = acc;
    }
    __syncthreads();

    // T20 = T22 * M20
    for (unsigned idx = tid; idx < 256U; idx += 256U) {
        const unsigned r = idx >> 4;
        const unsigned c = idx & 15U;
        float acc = 0.0f;
#pragma unroll
        for (unsigned k = 0; k <= r; ++k) {
            acc = fmaf(s_T[(32U + r) * (M + 1) + (32U + k)], s_kk[2U * 256U + k * 16U + c], acc);
        }
        s_T[(32U + r) * (M + 1) + c] = acc;
    }
    __syncthreads();

    // 6. Compute W = T * (beta * V) [48x64] and A = T * (beta * gamma * K) [48x128]
    //    Using FP16 WMMA! Convert T -> s_Th[48*48] and scale K in place.
    for (unsigned idx = tid; idx < M * M; idx += 256U) {
        const unsigned i = idx / M;
        const unsigned j = idx % M;
        s_Th[idx] = static_cast<_Float16>(i >= j ? s_T[i * (M + 1) + j] : 0.0f);
    }
    for (unsigned idx = tid; idx < M * K; idx += 256U) {
        const unsigned j = idx / K;
        const float bg = s_beta[j] * expf(s_g_tok[j / R]);
        s_k[idx] = static_cast<_Float16>(float(s_k[idx]) * bg);
    }
    // Scale V in place by beta[j]
    for (unsigned idx = tid; idx < M * V; idx += 256U) {
        const unsigned j = idx / V;
        s_v[idx] *= s_beta[j];
    }
    __syncthreads();

    // W[48, 64] = s_Th[48, 48] * (beta * V)[48, 64] -> 12 tiles of 16x16 via FP16 WMMA
    _Float16 *out_w = ws.w_mat + hc * (M * V);
    for (unsigned tile = wid; tile < 12U; tile += 8U) {
        const unsigned tr = (tile >> 2) * 16U;
        const unsigned tc = (tile & 3U) * 16U;
        F32x8 acc = {};
        const unsigned p_max = (tr >> 4) + 1U; // lower-triangular T!
        for (unsigned p = 0; p < p_max; ++p) {
            const Half16 a = load_h16(s_Th + (tr + l16) * M + p * 16U);
            Half16 b;
#pragma unroll
            for (unsigned kk = 0; kk < 16U; ++kk) b[kk] = static_cast<_Float16>(s_v[(p * 16U + kk) * V + tc + l16]);
            acc = wmma_f16(a, b, acc);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            out_w[(tr + 2U * e + rh) * V + (tc + l16)] = static_cast<_Float16>(acc[e]);
        }
    }

    // A[48, 128] = s_Th[48, 48] * (beta * gamma * K)[48, 128] -> 24 tiles of 16x16 via FP16 WMMA
    _Float16 *out_a = ws.a_mat + hc * (M * K);
    for (unsigned tile = wid; tile < 24U; tile += 8U) {
        const unsigned tr = (tile >> 3) * 16U;
        const unsigned tc = (tile & 7U) * 16U;
        F32x8 acc = {};
        const unsigned p_max = (tr >> 4) + 1U; // lower-triangular T!
        for (unsigned p = 0; p < p_max; ++p) {
            const Half16 a = load_h16(s_Th + (tr + l16) * M + p * 16U);
            Half16 b;
#pragma unroll
            for (unsigned kk = 0; kk < 16U; ++kk) b[kk] = s_k[(p * 16U + kk) * K + tc + l16];
            acc = wmma_f16(a, b, acc);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            out_a[(tr + 2U * e + rh) * K + (tc + l16)] = static_cast<_Float16>(acc[e]);
        }
    }

}

// Scan kernel: 1 CTA per head (40 CTAs = all 40 CUs on gfx1151!), 8 warps (256 threads).
// State S[64, 128] is kept in FP32 in registers across ALL chunks (4 tiles of 16x16 per warp!).
// Updates conv1d `history` at the end (race-free since prep has finished).
__global__ __launch_bounds__(256) void gdp_wy_scan_kernel(
    float *__restrict__ memory,         // [H, V, K] = [40, 64, 128]
    float *__restrict__ history,        // [H, W, HIST]
    const float *__restrict__ input,    // [T, H, W]
    const float *__restrict__ gate,     // [T, H, V]
    const float *__restrict__ gain,     // [H, V]
    float *__restrict__ out,            // [T, H, V]
    unsigned n_tok,
    unsigned n_chunks,
    float eps,
    GdpWyWorkspace ws) {
    constexpr int K = 128;
    constexpr int V = 64;
    constexpr int C = 16;
    constexpr int M = 48;

    const unsigned h = blockIdx.x;
    const unsigned H = gridDim.x;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;
    const float inv_sqrt_k = rsqrtf(float(K));

    __shared__ _Float16 s_S[V * K];     // 16 KiB (FP16 copy of state S for WMMA)
    __shared__ _Float16 s_U[M * V];     // 6 KiB  (effective delta U = W - A * S^T)
    __shared__ _Float16 s_A[M * K];     // 12 KiB
    __shared__ _Float16 s_Ke[M * K];    // 12 KiB
    __shared__ float s_O[C * V];        // 4 KiB
    __shared__ float s_red[8];

    // Each warp owns 4 output tiles of S[64, 128] (4x8 = 32 tiles across 8 warps):
    // tile row block: vr = (wid >> 1) * 16 (0, 16, 32, 48)
    // tile col block base: kc0 = (wid & 1) * 64 (0 or 64) -> 4 consecutive 16x16 tiles along K!
    const unsigned s_vr = (wid >> 1) * 16U;
    const unsigned s_kc0 = (wid & 1U) * 64U;

    F32x8 s_acc[4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const unsigned kc = s_kc0 + kt * 16U;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned r = s_vr + 2U * e + rh;
            const unsigned c = kc + l16;
            s_acc[kt][e] = memory[(std::size_t(h) * V + r) * K + c];
            s_S[r * K + c] = static_cast<_Float16>(s_acc[kt][e]);
        }
    }
    __syncthreads();

    for (unsigned ch = 0; ch < n_chunks; ++ch) {
        const std::size_t hc = std::size_t(h) * n_chunks + ch;
        const _Float16 *g_A = ws.a_mat + hc * (M * K);
        const _Float16 *g_W = ws.w_mat + hc * (M * V);
        const _Float16 *g_Q = ws.q_dec + hc * (C * K);
        const _Float16 *g_P = ws.p_mat + hc * (C * M);
        const _Float16 *g_Ke = ws.k_end + hc * (M * K);
        const float ge = ws.gamma_end[hc];

        // Load A and K_end into LDS cooperatively (uint4 = 8 halfs)
        {
            const uint4 *srcA = reinterpret_cast<const uint4 *>(g_A);
            uint4 *dstA = reinterpret_cast<uint4 *>(s_A);
            const uint4 *srcK = reinterpret_cast<const uint4 *>(g_Ke);
            uint4 *dstK = reinterpret_cast<uint4 *>(s_Ke);
            for (unsigned i = tid; i < (M * K) / 8U; i += 256U) {
                dstA[i] = srcA[i];
                dstK[i] = srcK[i];
            }
        }
        __syncthreads();

        // 1. U[48, 64] = W[48, 64] - A[48, 128] * S[64, 128]^T
        //    12 tiles of 16x16 across 8 warps.
        for (unsigned tile = wid; tile < 12U; tile += 8U) {
            const unsigned tr = (tile >> 2) * 16U;     // 0, 16, 32
            const unsigned tc = (tile & 3U) * 16U;     // 0, 16, 32, 48
            F32x8 acc = {};
#pragma unroll
            for (unsigned p = 0; p < K / 16U; ++p) {
                const Half16 a = load_h16(s_A + (tr + l16) * K + p * 16U);
                const Half16 b = load_h16(s_S + (tc + l16) * K + p * 16U);
                acc = wmma_f16(a, b, acc);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const unsigned r = tr + 2U * e + rh;
                const unsigned c = tc + l16;
                s_U[r * V + c] = static_cast<_Float16>(float(g_W[r * V + c]) - acc[e]);
            }
        }
        __syncthreads();

        // 2. O[16, 64] = Q_dec[16, 128] * S[64, 128]^T + P[16, 48] * U[48, 64]
        //    4 tiles of 16x16 (warps 0..3).
        if (wid < 4U) {
            const unsigned tc = wid * 16U;
            F32x8 acc = {};
#pragma unroll
            for (unsigned p = 0; p < K / 16U; ++p) {
                const Half16 a = load_h16(g_Q + l16 * K + p * 16U);
                const Half16 b = load_h16(s_S + (tc + l16) * K + p * 16U);
                acc = wmma_f16(a, b, acc);
            }
            // + P[16, 48] * U[48, 64]: pack column l16 of U into Half16
#pragma unroll
            for (unsigned p = 0; p < M / 16U; ++p) {
                const Half16 a = load_h16(g_P + l16 * M + p * 16U);
                Half16 b;
#pragma unroll
                for (unsigned kk = 0; kk < 16U; ++kk) b[kk] = s_U[(p * 16U + kk) * V + tc + l16];
                acc = wmma_f16(a, b, acc);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const unsigned r = 2U * e + rh;
                const unsigned c = tc + l16;
                s_O[r * V + c] = acc[e];
            }
        }

        // 3. S[64, 128] = ge * S + U[48, 64]^T * K_end[48, 128]
        //    Wait: can run in parallel with step 2 since step 2 only reads s_S (not s_acc)!
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_acc[kt][e] *= ge;
        }
#pragma unroll
        for (unsigned p = 0; p < M / 16U; ++p) {
            Half16 u_frag;
#pragma unroll
            for (unsigned kk = 0; kk < 16U; ++kk) u_frag[kk] = s_U[(p * 16U + kk) * V + s_vr + l16];
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const unsigned kc = s_kc0 + kt * 16U;
                Half16 k_frag;
#pragma unroll
                for (unsigned kk = 0; kk < 16U; ++kk) k_frag[kk] = s_Ke[(p * 16U + kk) * K + kc + l16];
                s_acc[kt] = wmma_f16(u_frag, k_frag, s_acc[kt]);
            }
        }
        __syncthreads();

        // Write updated FP16 S for next chunk (skip on very last chunk)
        if (ch + 1U < n_chunks) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const unsigned kc = s_kc0 + kt * 16U;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s_S[(s_vr + 2U * e + rh) * K + kc + l16] = static_cast<_Float16>(s_acc[kt][e]);
                }
            }
        }

        // 4. Apply inv_sqrt_k * silu(gate) + RMSNorm + gain to the 16 output rows of s_O!
        const unsigned first = ch * C;
        const unsigned m_tok = min(unsigned(C), n_tok - first);
        for (unsigned t = wid; t < m_tok; t += 8U) {
            const unsigned tok = first + t;
            const float *gp = gate + (std::size_t(tok) * H + h) * V;
            float *op = out + (std::size_t(tok) * H + h) * V;
            const float *gn = gain + std::size_t(h) * V;
            const float g0 = gp[lane];
            const float g1 = gp[lane + 32U];
            const float y0 = s_O[t * V + lane] * inv_sqrt_k * (g0 / (1.0f + expf(-g0)));
            const float y1 = s_O[t * V + lane + 32U] * inv_sqrt_k * (g1 / (1.0f + expf(-g1)));
            const float ss = warp_sum32(y0 * y0 + y1 * y1);
            const float inv = rsqrtf(ss / float(V) + eps);
            op[lane] = y0 * inv * gn[lane];
            op[lane + 32U] = y1 * inv * gn[lane + 32U];
        }
        if (ch + 1U < n_chunks) __syncthreads();
    }

    // Write final FP32 state back to global memory
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const unsigned kc = s_kc0 + kt * 16U;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            memory[(std::size_t(h) * V + s_vr + 2U * e + rh) * K + kc + l16] = s_acc[kt][e];
        }
    }

    // Update conv1d history race-free (prep has already finished reading history)
    constexpr int R = 3;
    constexpr int HIST = 4;
    constexpr int W = K + (K + V) * R;
    for (int i = int(tid); i < W; i += 256) {
        const int g_ch = int(h) * W + i;
        float *hp = history + g_ch * HIST;
        float saved[HIST];
#pragma unroll
        for (int u = 0; u < HIST; ++u) {
            const int src_t = int(n_tok) - HIST + u;
            saved[u] = (src_t < 0)
                ? hp[src_t + HIST]
                : input[(std::size_t(src_t) * H + h) * W + i];
        }
#pragma unroll
        for (int u = 0; u < HIST; ++u) hp[u] = saved[u];
    }
}

// ============================================================================
// 2. BQ=16 WMMA MQA FlashAttention over E4M3 KV cache (HEADS=32, D=256, TK=16)
//    grid = (ceil(T/BQ), HEADS/8), block = 256 (8 warps, 1 Q head per warp => zero VGPR spills!).
// ============================================================================
template <int HEADS = 32, int D = 256, int BQ = 16, int TK = 16>
__global__ __launch_bounds__(256) void dsa_mqa_wmma_fa_kernel(
    const std::uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    const float *__restrict__ q,
    float *__restrict__ out,
    unsigned base_pos,
    unsigned n_tok) {
    constexpr int WARPS = 8;
    constexpr int GROUPS = D / 128;    // 2 scale groups per KV row
    constexpr int DT = D / 16;         // 16 tiles along D

    __shared__ _Float16 s_k[TK * D];          // 8 KiB
    __shared__ _Float16 s_v[TK * D];          // 8 KiB
    __shared__ _Float16 s_p[WARPS][BQ * TK];  // 4 KiB

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;
    const unsigned q_block = blockIdx.x * BQ;
    const unsigned h_idx = blockIdx.y * WARPS + wid;
    const unsigned q_len = min(unsigned(BQ), n_tok - q_block);
    const unsigned max_n = base_pos + q_block + q_len;
    const float inv_sqrt_d = rsqrtf(float(D));

    // Online softmax state for THIS warp's single Q head (8 rows/lane -> 128 VGPRs total for o_acc!)
    float m_row[8];
    float l_row[8];
    F32x8 o_acc[DT];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        m_row[e] = -INFINITY;
        l_row[e] = 0.0f;
    }
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) o_acc[dt] = {};

    // Cooperative loader: 256 threads load TK=16 rows x D=256 (16 elements/thread)
    const unsigned load_row = tid >> 4;
    const unsigned load_col = (tid & 15U) << 4;
    const unsigned load_grp = load_col >> 7;
    const unsigned q_tok_r = q_block + l16;
    const bool q_live_r = (l16 < q_len);

    for (unsigned kt = 0; kt < max_n; kt += TK) {
        const unsigned t_row = kt + load_row;
        const unsigned tile_len = min(unsigned(TK), max_n - kt);
        if (t_row < max_n) {
            const std::uint8_t *kp = kv + std::size_t(t_row * 2U) * D + load_col;
            const std::uint8_t *vp = kv + std::size_t(t_row * 2U + 1U) * D + load_col;
            const float ks = kv_scales[std::size_t(t_row * 2U) * GROUPS + load_grp];
            const float vs = kv_scales[std::size_t(t_row * 2U + 1U) * GROUPS + load_grp];
            const uint4 ku4 = *reinterpret_cast<const uint4 *>(kp);
            const uint4 vu4 = *reinterpret_cast<const uint4 *>(vp);
            auto unpack_u32 = [&](std::uint32_t word, float sc, _Float16 *dst) {
                dst[0] = static_cast<_Float16>(sf::e4m3(word & 0xFFU) * sc);
                dst[1] = static_cast<_Float16>(sf::e4m3((word >> 8) & 0xFFU) * sc);
                dst[2] = static_cast<_Float16>(sf::e4m3((word >> 16) & 0xFFU) * sc);
                dst[3] = static_cast<_Float16>(sf::e4m3((word >> 24) & 0xFFU) * sc);
            };
            unpack_u32(ku4.x, ks, &s_k[load_row * D + load_col + 0]);
            unpack_u32(ku4.y, ks, &s_k[load_row * D + load_col + 4]);
            unpack_u32(ku4.z, ks, &s_k[load_row * D + load_col + 8]);
            unpack_u32(ku4.w, ks, &s_k[load_row * D + load_col + 12]);
            unpack_u32(vu4.x, vs, &s_v[load_row * D + load_col + 0]);
            unpack_u32(vu4.y, vs, &s_v[load_row * D + load_col + 4]);
            unpack_u32(vu4.z, vs, &s_v[load_row * D + load_col + 8]);
            unpack_u32(vu4.w, vs, &s_v[load_row * D + load_col + 12]);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_k[load_row * D + load_col + i] = _Float16(0.0f);
                s_v[load_row * D + load_col + i] = _Float16(0.0f);
            }
        }
        __syncthreads();

        // S[16, 16] = Q_h[16, 256] * K[16, 256]^T
        F32x8 s_acc = {};
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            Half16 qf;
            if (q_live_r) {
                const float *qp = q + (std::size_t(q_tok_r) * HEADS + h_idx) * D + dt * 16;
#pragma unroll
                for (int i = 0; i < 16; ++i) qf[i] = static_cast<_Float16>(qp[i]);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) qf[i] = _Float16(0.0f);
            }
            const Half16 kf = load_h16(s_k + l16 * D + dt * 16);
            s_acc = wmma_f16(qf, kf, s_acc);
        }

        // Online softmax across the 16 keys (l16 = 0..15) for each of the 8 rows owned by this lane
        float p_val[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned row_in_tile = 2U * e + rh;
            const unsigned key_pos = kt + l16;
            const bool valid = (row_in_tile < q_len) && (l16 < tile_len) &&
                               (key_pos <= base_pos + q_block + row_in_tile);
            const float sc = valid ? (s_acc[e] * inv_sqrt_d) : -INFINITY;
            float m_tile = sc;
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 1, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 2, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 4, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 8, 32));

            const float m_old = m_row[e];
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_new > -INFINITY) ? expf(m_old - m_new) : 0.0f;
            const float p = valid ? expf(sc - m_new) : 0.0f;
            p_val[e] = p;

            float l_tile = p;
            l_tile += __shfl_xor(l_tile, 1, 32);
            l_tile += __shfl_xor(l_tile, 2, 32);
            l_tile += __shfl_xor(l_tile, 4, 32);
            l_tile += __shfl_xor(l_tile, 8, 32);
            m_row[e] = m_new;
            l_row[e] = l_row[e] * alpha + l_tile;

#pragma unroll
            for (int dt = 0; dt < DT; ++dt) o_acc[dt][e] *= alpha;
        }

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_p[wid][(2U * e + rh) * TK + l16] = static_cast<_Float16>(p_val[e]);
        }
        __syncwarp();
        const Half16 pf = load_h16(&s_p[wid][l16 * TK]);
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            Half16 vf;
#pragma unroll
            for (int kk = 0; kk < TK; ++kk) vf[kk] = s_v[kk * D + dt * 16 + l16];
            o_acc[dt] = wmma_f16(pf, vf, o_acc[dt]);
        }
        __syncthreads();
    }

    // Write normalized output O[q_len, HEADS, D]
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned row_in_tile = 2U * e + rh;
        if (row_in_tile >= q_len) continue;
        const float inv_l = (l_row[e] > 0.0f) ? (1.0f / l_row[e]) : 0.0f;
        float *op = out + (std::size_t(q_block + row_in_tile) * HEADS + h_idx) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            op[dt * 16 + l16] = o_acc[dt][e] * inv_l;
        }
    }
}

} // namespace strix::nemochonk::flash_wy_fa

#endif // defined(__HIPCC__)
