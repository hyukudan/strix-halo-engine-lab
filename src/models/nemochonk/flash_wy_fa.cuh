#pragma once
// Chunked WY FP16 WMMA GDP recurrence (C=16, M=48 for K=128, V=64, R=3, HIST=4)
// and BQ=16 WMMA MQA FlashAttention for NemoChonk-Flash-422B prefill on gfx1151.

#if defined(__HIPCC__)

#include "strix/hip/legacy_intrinsics.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
#include <stdexcept>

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
    __shared__ float s_exp_g[C];
    __shared__ float s_exp_gm[C];
    __shared__ float s_beta[M];
    __shared__ float s_kk[M * M];            // 9 KiB
    __shared__ float s_qk[C * M];            // 3 KiB
    __shared__ float s_T[M * (M + 1)];       // 9.4 KiB (unit lower triangular inverse)

    // 1. Single-pass coalesced sliding-window conv1d + SiLU into LDS (reads each input row ONCE
    //    instead of 4x redundantly, and reads each tap ONCE instead of 16x redundantly!).
    //    256 threads cover W=704 channels in <=3 iterations, contiguous across lanes.
    for (int ch_i = int(tid); ch_i < W; ch_i += 256) {
        const int g_ch = int(h) * W + ch_i;
        const float *tp = taps + g_ch * HIST;
        const float t0 = tp[0];
        const float t1 = tp[1];
        const float t2 = tp[2];
        const float t3 = tp[3];
        auto load_src = [&](int src_t) -> float {
            return (src_t < 0)
                ? history[g_ch * HIST + (src_t + HIST)]
                : input[(std::size_t(src_t) * H + h) * W + ch_i];
        };
        float h0 = load_src(int(first) - 3);
        float h1 = load_src(int(first) - 2);
        float h2 = load_src(int(first) - 1);
        const bool is_q = (ch_i < K);
        const bool is_k = (!is_q && ch_i < (1 + R) * K);
        const int kr = is_k ? ((ch_i - K) / K) : 0;
        const int kd = is_k ? ((ch_i - K) & (K - 1)) : 0;
        const int vr = (!is_q && !is_k) ? ((ch_i - (1 + R) * K) / V) : 0;
        const int vd = (!is_q && !is_k) ? ((ch_i - (1 + R) * K) & (V - 1)) : 0;
        for (int t = 0; t < C; ++t) {
            if (unsigned(t) < m_tok) {
                const float h3 = input[(std::size_t(first + unsigned(t)) * H + h) * W + ch_i];
                const float a = fmaf(h3, t3, fmaf(h2, t2, fmaf(h1, t1, h0 * t0)));
                const float sv = a / (1.0f + expf(-a));
                if (is_q) {
                    s_q[t * K + ch_i] = static_cast<_Float16>(sv);
                } else if (is_k) {
                    s_k[(t * R + kr) * K + kd] = static_cast<_Float16>(sv);
                } else {
                    s_v[(t * R + vr) * V + vd] = sv;
                }
                h0 = h1; h1 = h2; h2 = h3;
            } else {
                if (is_q) {
                    s_q[t * K + ch_i] = _Float16(0.0f);
                } else if (is_k) {
                    s_k[(t * R + kr) * K + kd] = _Float16(0.0f);
                } else {
                    s_v[(t * R + vr) * V + vd] = 0.0f;
                }
            }
        }
    }

    // 2. Warp-parallel cumulative log-decay, sigmoid(beta), and FactorDecay tables (overlaps with step 1!)
    //    Replaces serial tid==0 loop and ~1,850 per-entry expf() calls with 48 expf() calls total.
    __shared__ float s_exp_inv[C];
    if (wid == 0U) {
        const float exp_a_log = expf(log_a[h]);
        const float bias_h = bias[h];
        const unsigned t = lane;
        float lr = 0.0f;
        if (t < C) {
            if (t < m_tok) {
                const unsigned tok = first + t;
                const float dt = decay[std::size_t(tok) * H + h] + bias_h;
                lr = fmaxf(floor_val, -exp_a_log * (fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt)))));
                const float *bp = beta + (std::size_t(tok) * H + h) * R;
#pragma unroll
                for (int r = 0; r < R; ++r) s_beta[t * R + r] = 1.0f / (1.0f + expf(-bp[r]));
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) s_beta[t * R + r] = 0.0f;
            }
        }
        // Inclusive prefix sum across lanes 0..15
        float g = lr;
#pragma unroll
        for (unsigned d = 1U; d < C; d <<= 1U) {
            const float u = __shfl_up(g, d, 32);
            if (lane >= d) g += u;
        }
        const float g_last_w = __shfl(g, static_cast<int>(m_tok - 1U), 32);
        if (t < C) {
            if (t >= m_tok) g = g_last_w;
            s_g_tok[t] = g;
            const bool bounded = (g_last_w >= -60.0f && g_last_w <= 0.0f);
            const float eg = (t < m_tok) ? expf(g) : 0.0f;
            const float einv = (t < m_tok && bounded) ? expf(-g) : 0.0f;
            s_exp_g[t] = eg;
            s_exp_inv[t] = einv;
            s_exp_gm[t] = (t < m_tok) ? (bounded ? (expf(g_last_w) * einv) : expf(g_last_w - g)) : 0.0f;
            if (t == 0U) ws.gamma_end[std::size_t(h) * n_chunks + ch] = expf(g_last_w);
        }
    }
    __syncthreads();

    // 2b. L2-normalize Q[16,128] and K[48,128] entirely in LDS (zero global loads!).
    //     64 rows total across 8 warps => 8 rows per warp.
    for (unsigned row = wid; row < (C + M); row += 8U) {
        const unsigned t = (row < C) ? row : ((row - C) / R);
        if (t >= m_tok) continue;
        _Float16 *rp = (row < C) ? (s_q + row * K) : (s_k + (row - C) * K);
        float vals[4];
        float ss = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float v = float(rp[p * 32 + lane]);
            vals[p] = v;
            ss = fmaf(v, v, ss);
        }
        const float inv = rsqrtf(warp_sum32(ss) + qk_eps);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            rp[p * 32 + lane] = static_cast<_Float16>(vals[p] * inv);
        }
    }
    __syncthreads();

    const float g_last = s_g_tok[m_tok - 1U];
    const bool g_bounded = (g_last >= -60.0f && g_last <= 0.0f);
    const std::size_t hc = std::size_t(h) * n_chunks + ch;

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
            const float gt = s_g_tok[t], gm = s_g_tok[m_tok_i];
            const float d = (t == m_tok_i) ? 1.0f
                          : (g_bounded && gt >= -60.0f && gt <= 0.0f && gm >= -60.0f && gm <= 0.0f)
                              ? (s_exp_g[t] * s_exp_inv[m_tok_i])
                              : expf(gt - gm);
            pv = s_qk[idx] * d;
        }
        out_p[idx] = static_cast<_Float16>(pv);
    }
    _Float16 *out_qd = ws.q_dec + hc * (C * K);
    for (unsigned idx = tid; idx < C * K; idx += 256U) {
        const unsigned t = idx / K;
        out_qd[idx] = static_cast<_Float16>(float(s_q[idx]) * s_exp_g[t]);
    }
    _Float16 *out_ke = ws.k_end + hc * (M * K);
    for (unsigned idx = tid; idx < M * K; idx += 256U) {
        const unsigned m = idx / K;
        const unsigned t = m / R;
        out_ke[idx] = static_cast<_Float16>(float(s_k[idx]) * ((m < m_steps) ? s_exp_gm[t] : 0.0f));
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
            const float gi = s_g_tok[ti], gj = s_g_tok[tj];
            const float d = (ti == tj) ? 1.0f
                          : (g_bounded && gi >= -60.0f && gi <= 0.0f && gj >= -60.0f && gj <= 0.0f)
                              ? (s_exp_g[ti] * s_exp_inv[tj])
                              : expf(gi - gj);
            val = -s_beta[i] * d * s_kk[i * M + j];
        }
        s_T[i * (M + 1) + j] = val;
    }
    __syncthreads();

    // 5a. Invert the three 16x16 diagonal blocks in parallel using wave-register forward
    //     substitution (1 wave per block, zero __syncwarp() / zero LDS round-trips!).
    //     Recall: s_T holds -L in the strictly lower triangle, so (I + L) T = I =>
    //     T[r, c] = I[r, c] + sum_{p < r} (-L[r, p]) * T[p, c].
    if (wid < 3U) {
        const unsigned base = wid * 16U;
        const unsigned r = lane & 15U;
        const unsigned col0 = (lane >= 16U) ? 8U : 0U;
        float x[8];
#pragma unroll
        for (unsigned c = 0; c < 8U; ++c) x[c] = (r == col0 + c) ? 1.0f : 0.0f;
#pragma unroll
        for (unsigned p = 0; p < 15U; ++p) {
            const float a = (r > p) ? s_T[(base + r) * (M + 1) + (base + p)] : 0.0f;
#pragma unroll
            for (unsigned c = 0; c < 8U; ++c) {
                const float xp = __shfl(x[c], static_cast<int>(p), 16);
                x[c] = fmaf(a, xp, x[c]);
            }
        }
#pragma unroll
        for (unsigned c = 0; c < 8U; ++c) {
            if (r >= col0 + c) s_T[(base + r) * (M + 1) + (base + col0 + c)] = x[c];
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

    // T10 = T11 * M10 -> write directly to s_T[16..31, 0..15].
    // T21 = T22 * M21 -> stage in s_kk[3 * 256] so we do NOT clobber (-L21) in s_T[32..47, 16..31] before M20!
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
        if (blk == 0U) {
            s_T[(tr + r) * (M + 1) + (tc + c)] = acc;
        } else {
            s_kk[3U * 256U + r * 16U + c] = acc;
        }
    }
    __syncthreads();

    // M20 += (-L21) * T10 -> reuse s_kk[2 * 256] (s_T[32..47, 16..31] still holds -L21!)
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

    // Now safe to write T21 -> s_T[32..47, 16..31] and T20 = T22 * M20 -> s_T[32..47, 0..15]
    for (unsigned idx = tid; idx < 256U; idx += 256U) {
        const unsigned r = idx >> 4;
        const unsigned c = idx & 15U;
        float acc = 0.0f;
#pragma unroll
        for (unsigned k = 0; k <= r; ++k) {
            acc = fmaf(s_T[(32U + r) * (M + 1) + (32U + k)], s_kk[2U * 256U + k * 16U + c], acc);
        }
        s_T[(32U + r) * (M + 1) + c] = acc;
        s_T[(32U + r) * (M + 1) + (16U + c)] = s_kk[3U * 256U + r * 16U + c];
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
        const float bg = s_beta[j] * s_exp_g[j / R];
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

// 2x32-row split GDP scan kernel (EXACT):
// Launches grid = dim3(H, 2), block = 256 (8 warps).
// On TP2 (H=20), 20 * 2 = 40 CTAs fill all 40 CUs on gfx1151 instead of 20.
// Each CTA owns one 32-row half of S[64, 128] (2 tiles/warp -> half VGPRs and LDS)
// and writes raw O_half[T, H, 32] into `out`. Final full-row RMSNorm runs in
// `gdp_wy_out_norm_kernel` (zero atomics, zero spin-waits, bit-exact over all 64 V).
__global__ __launch_bounds__(256) void gdp_wy_scan_split2_kernel(
    float *__restrict__ memory,         // [H, V, K] = [H, 64, 128]
    float *__restrict__ history,        // [H, W, HIST]
    const float *__restrict__ input,    // [T, H, W]
    float *__restrict__ out,            // [T, H, V] (raw O written here before norm)
    unsigned n_tok,
    unsigned n_chunks,
    GdpWyWorkspace ws) {
    constexpr int K = 128;
    constexpr int V = 64;
    constexpr int VH = 32;
    constexpr int C = 16;
    constexpr int M = 48;

    const unsigned h = blockIdx.x;
    const unsigned v_half = blockIdx.y; // 0 or 1
    const unsigned v_base = v_half * VH;
    const unsigned H = gridDim.x;
    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;

    __shared__ _Float16 s_S[VH * K];    // 8 KiB  (half state S[32, 128] for WMMA)
    __shared__ _Float16 s_U[M * VH];    // 3 KiB  (effective delta U_half = W_half - A * S_half^T)
    __shared__ _Float16 s_A[M * K];     // 12 KiB
    __shared__ _Float16 s_Ke[M * K];    // 12 KiB
    __shared__ float s_O[C * VH];       // 2 KiB

    // Each warp owns 2 output tiles of S_half[32, 128] (2x8 = 16 tiles across 8 warps):
    // tile row block: s_vr = (wid >> 2) * 16 (0 or 16; global V row = v_base + s_vr)
    // tile col block base: s_kc0 = (wid & 3) * 32 (0, 32, 64, 96) -> 2 tiles along K
    const unsigned s_vr = (wid >> 2) * 16U;
    const unsigned s_kc0 = (wid & 3U) * 32U;

    F32x8 s_acc[2];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const unsigned kc = s_kc0 + kt * 16U;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned r = s_vr + 2U * e + rh;
            const unsigned c = kc + l16;
            s_acc[kt][e] = memory[(std::size_t(h) * V + (v_base + r)) * K + c];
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

        // 1. U_half[48, 32] = W_half[48, 32] - A[48, 128] * S_half[32, 128]^T
        //    6 tiles of 16x16 across warps 0..5.
        if (wid < 6U) {
            const unsigned tr = (wid >> 1) * 16U;      // 0, 16, 32
            const unsigned tc = (wid & 1U) * 16U;      // 0, 16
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
                s_U[r * VH + c] = static_cast<_Float16>(float(g_W[r * V + (v_base + c)]) - acc[e]);
            }
        }
        __syncthreads();

        // 2. O_half[16, 32] = Q_dec[16, 128] * S_half[32, 128]^T + P[16, 48] * U_half[48, 32]
        //    2 tiles of 16x16 (warps 0..1).
        if (wid < 2U) {
            const unsigned tc = wid * 16U;
            F32x8 acc = {};
#pragma unroll
            for (unsigned p = 0; p < K / 16U; ++p) {
                const Half16 a = load_h16(g_Q + l16 * K + p * 16U);
                const Half16 b = load_h16(s_S + (tc + l16) * K + p * 16U);
                acc = wmma_f16(a, b, acc);
            }
#pragma unroll
            for (unsigned p = 0; p < M / 16U; ++p) {
                const Half16 a = load_h16(g_P + l16 * M + p * 16U);
                Half16 b;
#pragma unroll
                for (unsigned kk = 0; kk < 16U; ++kk) b[kk] = s_U[(p * 16U + kk) * VH + tc + l16];
                acc = wmma_f16(a, b, acc);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const unsigned r = 2U * e + rh;
                const unsigned c = tc + l16;
                s_O[r * VH + c] = acc[e];
            }
        }

        // 3. S_half[32, 128] = ge * S_half + U_half[48, 32]^T * K_end[48, 128]
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_acc[kt][e] *= ge;
        }
#pragma unroll
        for (unsigned p = 0; p < M / 16U; ++p) {
            Half16 u_frag;
#pragma unroll
            for (unsigned kk = 0; kk < 16U; ++kk) u_frag[kk] = s_U[(p * 16U + kk) * VH + s_vr + l16];
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const unsigned kc = s_kc0 + kt * 16U;
                Half16 k_frag;
#pragma unroll
                for (unsigned kk = 0; kk < 16U; ++kk) k_frag[kk] = s_Ke[(p * 16U + kk) * K + kc + l16];
                s_acc[kt] = wmma_f16(u_frag, k_frag, s_acc[kt]);
            }
        }
        __syncthreads();

        if (ch + 1U < n_chunks) {
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const unsigned kc = s_kc0 + kt * 16U;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s_S[(s_vr + 2U * e + rh) * K + kc + l16] = static_cast<_Float16>(s_acc[kt][e]);
                }
            }
        }

        // Write raw O_half[16, 32] into global `out`; exact full-row RMSNorm follows.
        const unsigned first = ch * C;
        const unsigned m_tok = min(unsigned(C), n_tok - first);
        for (unsigned t = wid; t < m_tok; t += 8U) {
            const unsigned tok = first + t;
            out[(std::size_t(tok) * H + h) * V + v_base + lane] = s_O[t * VH + lane];
        }
        if (ch + 1U < n_chunks) __syncthreads();
    }

    // Write final FP32 state half back to global memory
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const unsigned kc = s_kc0 + kt * 16U;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            memory[(std::size_t(h) * V + (v_base + s_vr + 2U * e + rh)) * K + kc + l16] = s_acc[kt][e];
        }
    }

    // Update conv1d history once per head (v_half == 0)
    if (v_half == 0U) {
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
}

// Exact full-row inv_sqrt_k * silu(gate) + RMSNorm + gain over V=64 rows written by
// `gdp_wy_scan_split2_kernel`. Zero atomics, bit-identical math to gdp_wy_scan_kernel step 4.
__global__ __launch_bounds__(256) void gdp_wy_out_norm_kernel(
    const float *__restrict__ gate,     // [T, H, V]
    const float *__restrict__ gain,     // [H, V]
    float *__restrict__ out,            // [T, H, V]
    unsigned n_tok,
    unsigned H,
    float eps) {
    constexpr int K = 128;
    constexpr int V = 64;
    const unsigned h = blockIdx.x;
    const unsigned wid = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned tok = blockIdx.y * 8U + wid;
    if (tok >= n_tok || h >= H) return;
    const float inv_sqrt_k = rsqrtf(float(K));
    const float *gp = gate + (std::size_t(tok) * H + h) * V;
    float *op = out + (std::size_t(tok) * H + h) * V;
    const float *gn = gain + std::size_t(h) * V;
    const float g0 = gp[lane];
    const float g1 = gp[lane + 32U];
    const float y0 = op[lane] * inv_sqrt_k * (g0 / (1.0f + expf(-g0)));
    const float y1 = op[lane + 32U] * inv_sqrt_k * (g1 / (1.0f + expf(-g1)));
    const float ss = warp_sum32(y0 * y0 + y1 * y1);
    const float inv = rsqrtf(ss / float(V) + eps);
    op[lane] = y0 * inv * gn[lane];
    op[lane + 32U] = y1 * inv * gn[lane + 32U];
}

// Convenience launcher for the 2x32-row split GDP scan + exact full-row RMSNorm.
inline void enqueue_gdp_wy_scan_split2(
    float *memory, float *history, const float *input,
    const float *gate, const float *gain, float *out,
    unsigned heads, unsigned n_tok, unsigned n_chunks,
    float eps, GdpWyWorkspace ws, hipStream_t stream) {
    gdp_wy_scan_split2_kernel<<<dim3(heads, 2U), 256, 0, stream>>>(
        memory, history, input, out, n_tok, n_chunks, ws);
    gdp_wy_out_norm_kernel<<<dim3(heads, (n_tok + 7U) / 8U), 256, 0, stream>>>(
        gate, gain, out, n_tok, heads, eps);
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

// ============================================================================
// 3. FAST Split-K WMMA MQA Attention for DSA selected keys (e.g. top-2048 decode)
//    Class: FAST (Q and P round to FP16 for WMMA).
//    Maps 16 query heads (sharing the single KV head) to the 16 WMMA rows,
//    splits the selected keys across `n_splits` CTAs (~32 for 40 CUs),
//    and merges partial (m, l, o_acc) with zero atomics and zero spin-waits.
//
//    KV layout matches selected_fast_kernel:
//      K row t: kv + (t * 2 + 0) * D, scales: kv_scales + (t * 2 + 0) * (D / 128)
//      V row t: kv + (t * 2 + 1) * D, scales: kv_scales + (t * 2 + 1) * (D / 128)
//
//    LDS budget (8 warps / 256 threads, TK=16, D=256):
//      s_k      : 16 * 256 * 2 B =  8,192 B
//      s_v      : 16 * 256 * 2 B =  8,192 B
//      s_s_part :  8 * 256 * 4 B =  8,192 B
//      s_p      : 16 *  16 * 2 B =    512 B
//      s_alpha  : 16 *       4 B =     64 B
//      total                     = 25,152 B (~24.6 KiB)
// ============================================================================
struct DsaSelectedWmmaWorkspace {
    float *part_m = nullptr;   // [max_splits * HEADS]
    float *part_l = nullptr;   // [max_splits * HEADS]
    float *part_o = nullptr;   // [max_splits * HEADS * D]
    unsigned max_splits = 0;
};

inline std::size_t dsa_sel_wmma_m_elems(unsigned max_splits, unsigned heads) {
    return std::size_t(max_splits) * heads;
}
inline std::size_t dsa_sel_wmma_l_elems(unsigned max_splits, unsigned heads) {
    return std::size_t(max_splits) * heads;
}
inline std::size_t dsa_sel_wmma_o_elems(unsigned max_splits, unsigned heads, unsigned d) {
    return std::size_t(max_splits) * heads * d;
}

template <int HEADS, int D = 256, int TK = 16>
__global__ __launch_bounds__(256) void dsa_selected_wmma_splitk_kernel(
    const std::uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    const unsigned *__restrict__ ids, // may be nullptr for linear [0..n)
    const float *__restrict__ q,      // [HEADS, D]
    unsigned n,
    unsigned split_stride,            // multiple of TK
    DsaSelectedWmmaWorkspace ws) {
    static_assert((HEADS % 16) == 0, "HEADS must be a multiple of 16");
    static_assert(D == 256 && TK == 16, "dsa_selected_wmma_splitk_kernel assumes D=256, TK=16");
    constexpr int WARPS = 8;
    constexpr int GROUPS = D / 128;      // 2 scale groups per KV row
    constexpr int DT_PER_WARP = (D / 16) / WARPS; // 2 tiles of 16 along D per warp

    __shared__ _Float16 s_k[TK * D];              // 8,192 B
    __shared__ _Float16 s_v[TK * D];              // 8,192 B
    __shared__ float s_s_part[WARPS][16 * TK];    // 8,192 B
    __shared__ _Float16 s_p[16 * TK];             //   512 B
    __shared__ float s_alpha[16];                 //    64 B

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;
    const unsigned split = blockIdx.x;
    const unsigned h_base = blockIdx.y * 16U;
    const unsigned split_start = split * split_stride;
    const unsigned split_end = (split_start < n) ? min(n, split_start + split_stride) : split_start;
    const float inv_sqrt_d = rsqrtf(float(D));

    // Preload this warp's 2 D-tiles of Q[h_base..h_base+16, wid*32..wid*32+32] into registers once.
    Half16 qf[DT_PER_WARP];
    {
        const float *qp = q + std::size_t(h_base + l16) * D + wid * (DT_PER_WARP * 16U);
#pragma unroll
        for (int dt = 0; dt < DT_PER_WARP; ++dt) {
#pragma unroll
            for (int i = 0; i < 16; ++i) qf[dt][i] = static_cast<_Float16>(qp[dt * 16 + i]);
        }
    }

    // Output accumulator for this warp's 2 D-tiles (16 FP32 VGPRs total).
    F32x8 o_acc[DT_PER_WARP];
#pragma unroll
    for (int dt = 0; dt < DT_PER_WARP; ++dt) o_acc[dt] = {};

    // Online softmax state: warp `wid` owns heads h_soft = wid * 2 + rh (0..15).
    const unsigned h_soft = wid * 2U + rh;
    float m_soft = -INFINITY;
    float l_soft = 0.0f;

    // Cooperative uint4 E4M3 loader: 256 threads load TK=16 rows x D=256 (16 B / thread).
    const unsigned load_row = tid >> 4;
    const unsigned load_col = (tid & 15U) << 4;
    const unsigned load_grp = load_col >> 7;

    auto unpack_u32 = [](std::uint32_t word, float sc, _Float16 *dst) {
        dst[0] = static_cast<_Float16>(sf::e4m3(word & 0xFFU) * sc);
        dst[1] = static_cast<_Float16>(sf::e4m3((word >> 8) & 0xFFU) * sc);
        dst[2] = static_cast<_Float16>(sf::e4m3((word >> 16) & 0xFFU) * sc);
        dst[3] = static_cast<_Float16>(sf::e4m3((word >> 24) & 0xFFU) * sc);
    };

    for (unsigned kt = split_start; kt < split_end; kt += TK) {
        const unsigned idx = kt + load_row;
        if (idx < split_end) {
            const unsigned row = ids ? __ldg(ids + idx) : idx;
            const std::uint8_t *kp = kv + std::size_t(row * 2U) * D + load_col;
            const std::uint8_t *vp = kv + std::size_t(row * 2U + 1U) * D + load_col;
            const float ks = __ldg(kv_scales + std::size_t(row * 2U) * GROUPS + load_grp);
            const float vs = __ldg(kv_scales + std::size_t(row * 2U + 1U) * GROUPS + load_grp);
            const uint4 ku4 = *reinterpret_cast<const uint4 *>(kp);
            const uint4 vu4 = *reinterpret_cast<const uint4 *>(vp);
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

        // 1. Partial S[16, 16] = Q[:, wid*32..+32] * K[:, wid*32..+32]^T
        F32x8 s_acc = {};
#pragma unroll
        for (int dt = 0; dt < DT_PER_WARP; ++dt) {
            const Half16 kf = load_h16(s_k + l16 * D + (wid * DT_PER_WARP + dt) * 16U);
            s_acc = wmma_f16(qf[dt], kf, s_acc);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_s_part[wid][(2U * e + rh) * TK + l16] = s_acc[e];
        }
        __syncthreads();

        // 2. Reduce 8 partial S tiles & update online softmax (warp `wid` owns heads wid*2 + {0,1}).
        {
            float score = 0.0f;
#pragma unroll
            for (int p = 0; p < WARPS; ++p) score += s_s_part[p][h_soft * TK + l16];
            const bool valid = (kt + l16 < split_end);
            const float sc = valid ? (score * inv_sqrt_d) : -INFINITY;
            float m_tile = sc;
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 1, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 2, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 4, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 8, 32));

            const float m_old = m_soft;
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_new > -INFINITY && m_old > -INFINITY) ? expf(m_old - m_new) : 0.0f;
            const float p = valid ? expf(sc - m_new) : 0.0f;

            float l_tile = p;
            l_tile += __shfl_xor(l_tile, 1, 32);
            l_tile += __shfl_xor(l_tile, 2, 32);
            l_tile += __shfl_xor(l_tile, 4, 32);
            l_tile += __shfl_xor(l_tile, 8, 32);

            m_soft = m_new;
            l_soft = l_soft * alpha + l_tile;
            s_p[h_soft * TK + l16] = static_cast<_Float16>(p);
            if (l16 == 0U) {
                s_alpha[h_soft] = alpha;
            }
        }
        __syncthreads();

        // 3. Rescale o_acc and accumulate P[16, 16] * V[16, wid*32..+32]
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float alpha = s_alpha[2U * e + rh];
#pragma unroll
            for (int dt = 0; dt < DT_PER_WARP; ++dt) o_acc[dt][e] *= alpha;
        }
        const Half16 pf = load_h16(&s_p[l16 * TK]);
#pragma unroll
        for (int dt = 0; dt < DT_PER_WARP; ++dt) {
            Half16 vf;
            const unsigned col = (wid * DT_PER_WARP + dt) * 16U + l16;
#pragma unroll
            for (int kk = 0; kk < TK; ++kk) vf[kk] = s_v[kk * D + col];
            o_acc[dt] = wmma_f16(pf, vf, o_acc[dt]);
        }
        if (kt + TK < split_end) __syncthreads();
    }

    // Write partial (m, l) for this split's 16 heads.
    if (l16 == 0U) {
        const unsigned h_global = h_base + h_soft;
        ws.part_m[std::size_t(split) * HEADS + h_global] = m_soft;
        ws.part_l[std::size_t(split) * HEADS + h_global] = l_soft;
    }

    // Write unnormalized partial O[split, h_base..+16, wid*32..+32].
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned h_global = h_base + 2U * e + rh;
        float *dst = ws.part_o + (std::size_t(split) * HEADS + h_global) * D;
#pragma unroll
        for (int dt = 0; dt < DT_PER_WARP; ++dt) {
            dst[(wid * DT_PER_WARP + dt) * 16U + l16] = o_acc[dt][e];
        }
    }
}

template <int HEADS, int D = 256>
__global__ __launch_bounds__(256) void dsa_selected_wmma_merge_kernel(
    DsaSelectedWmmaWorkspace ws,
    unsigned n_splits,
    float *__restrict__ out) {
    const unsigned h = blockIdx.x;
    const unsigned d = threadIdx.x;
    if (h >= HEADS || d >= D) return;

    float m_glob = -INFINITY;
    for (unsigned s = 0; s < n_splits; ++s) {
        m_glob = fmaxf(m_glob, __ldg(&ws.part_m[std::size_t(s) * HEADS + h]));
    }

    float l_glob = 0.0f;
    float o_glob = 0.0f;
    for (unsigned s = 0; s < n_splits; ++s) {
        const float ls = __ldg(&ws.part_l[std::size_t(s) * HEADS + h]);
        if (ls != 0.0f) {
            const float ms = __ldg(&ws.part_m[std::size_t(s) * HEADS + h]);
            const float w = expf(ms - m_glob);
            l_glob += ls * w;
            o_glob = fmaf(w, __ldg(&ws.part_o[(std::size_t(s) * HEADS + h) * D + d]), o_glob);
        }
    }
    out[std::size_t(h) * D + d] = (l_glob != 0.0f) ? (o_glob / l_glob) : 0.0f;
}

// Convenience launcher for FAST split-K WMMA attention over DSA selected keys (e.g. top-2048).
// Class: FAST (Q and P round to FP16). Zero atomics and zero spin-waits.
// Caller must pass explicit HEADS (16 on TP2, 32 on single-rank) and a valid workspace
// sized for at least `n_splits` splits (recommend n_splits = 32 for n = 2048).
template <int HEADS, int D = 256, int TK = 16>
inline void enqueue_dsa_selected_wmma_splitk(
    const std::uint8_t *kv,
    const float *kv_scales,
    const unsigned *ids,   // may be nullptr for linear [0..n)
    const float *q,        // [HEADS, D]
    float *out,            // [HEADS, D]
    unsigned n,
    unsigned n_splits,
    DsaSelectedWmmaWorkspace ws,
    hipStream_t stream) {
    if (ws.max_splits == 0U || !ws.part_m || !ws.part_l || !ws.part_o) {
        throw std::invalid_argument("enqueue_dsa_selected_wmma_splitk: workspace is uninitialized");
    }
    if (n_splits == 0U) n_splits = 1U;
    if (n_splits > ws.max_splits) n_splits = ws.max_splits;
    const unsigned total_tiles = (n + TK - 1U) / TK;
    const unsigned tiles_per_split = (total_tiles + n_splits - 1U) / n_splits;
    const unsigned split_stride = (tiles_per_split == 0U ? 1U : tiles_per_split) * TK;
    const unsigned head_groups = HEADS / 16U;
    dsa_selected_wmma_splitk_kernel<HEADS, D, TK><<<dim3(n_splits, head_groups), 256, 0, stream>>>(
        kv, kv_scales, ids, q, n, split_stride, ws);
    dsa_selected_wmma_merge_kernel<HEADS, D><<<HEADS, D, 0, stream>>>(ws, n_splits, out);
}

// ============================================================================
// 4. FAST Batched WMMA MQA Attention for DSA selected keys (prefill)
//    Class: FAST (Q and P round to FP16 for WMMA).
//    Grid: dim3(T, HEADS / 16) -- each CTA handles 1 token x 16 query heads
//    sharing the single KV head. For T=2048, HEADS=16 -> 2,048 CTAs across
//    40 CUs with zero split-K merge overhead.
//
//    KV layout matches selected_gathered_batch_kernel:
//      K row t: kv + (t * 2 + 0) * D, scales: kv_scales + (t * 2 + 0) * (D / 128)
//      V row t: kv + (t * 2 + 1) * D, scales: kv_scales + (t * 2 + 1) * (D / 128)
//
//    LDS budget (8 warps / 256 threads, TK=16, D=256):
//      s_k      : 16 * 256 * 2 B =  8,192 B
//      s_v      : 16 * 256 * 2 B =  8,192 B
//      s_s_part :  8 * 256 * 4 B =  8,192 B
//      s_p      : 16 *  16 * 2 B =    512 B
//      s_alpha  : 16 *       4 B =     64 B
//      s_l      : 16 *       4 B =     64 B
//      total                     = 25,216 B (<= 25,280 B)
// ============================================================================
template <int HEADS, int D = 256, int TK = 16>
__global__ __launch_bounds__(256) void dsa_selected_wmma_batch_kernel(
    const std::uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    const unsigned *__restrict__ ids, // [T, k_sel]
    const float *__restrict__ q,      // [T, HEADS, D]
    float *__restrict__ out,          // [T, HEADS, D]
    unsigned k_sel) {
    static_assert((HEADS % 16) == 0, "HEADS must be a multiple of 16");
    static_assert(D == 256 && TK == 16, "dsa_selected_wmma_batch_kernel assumes D=256, TK=16");
    constexpr int WARPS = 8;
    constexpr int GROUPS = D / 128;               // 2 scale groups per KV row
    constexpr int DT_PER_WARP = (D / 16) / WARPS; // 2 tiles of 16 along D per warp

    __shared__ _Float16 s_k[TK * D];              // 8,192 B
    __shared__ _Float16 s_v[TK * D];              // 8,192 B
    __shared__ float s_s_part[WARPS][16 * TK];    // 8,192 B
    __shared__ _Float16 s_p[16 * TK];             //   512 B
    __shared__ float s_alpha[16];                 //    64 B
    __shared__ float s_l[16];                     //    64 B

    const unsigned tid = threadIdx.x;
    const unsigned wid = tid >> 5;
    const unsigned lane = tid & 31U;
    const unsigned l16 = lane & 15U;
    const unsigned rh = lane >> 4;
    const unsigned tok = blockIdx.x;
    const unsigned h_base = blockIdx.y * 16U;
    const float inv_sqrt_d = rsqrtf(float(D));
    const unsigned *ids_tok = ids + std::size_t(tok) * k_sel;
    const float *q_tok = q + std::size_t(tok) * HEADS * D;

    // Preload this warp's 2 D-tiles of Q[tok, h_base..h_base+16, wid*32..wid*32+32] once.
    Half16 qf[DT_PER_WARP];
    {
        const float *qp = q_tok + std::size_t(h_base + l16) * D + wid * (DT_PER_WARP * 16U);
#pragma unroll
        for (int dt = 0; dt < DT_PER_WARP; ++dt) {
#pragma unroll
            for (int i = 0; i < 16; ++i) qf[dt][i] = static_cast<_Float16>(qp[dt * 16 + i]);
        }
    }

    // Output accumulator for this warp's 2 D-tiles (16 FP32 VGPRs total).
    F32x8 o_acc[DT_PER_WARP];
#pragma unroll
    for (int dt = 0; dt < DT_PER_WARP; ++dt) o_acc[dt] = {};

    // Online softmax state: warp `wid` owns heads h_soft = wid * 2 + rh (0..15).
    const unsigned h_soft = wid * 2U + rh;
    float m_soft = -INFINITY;
    float l_soft = 0.0f;

    // Cooperative uint4 E4M3 loader: 256 threads load TK=16 rows x D=256 (16 B / thread).
    const unsigned load_row = tid >> 4;
    const unsigned load_col = (tid & 15U) << 4;
    const unsigned load_grp = load_col >> 7;

    auto unpack_u32 = [](std::uint32_t word, float sc, _Float16 *dst) {
        dst[0] = static_cast<_Float16>(sf::e4m3(word & 0xFFU) * sc);
        dst[1] = static_cast<_Float16>(sf::e4m3((word >> 8) & 0xFFU) * sc);
        dst[2] = static_cast<_Float16>(sf::e4m3((word >> 16) & 0xFFU) * sc);
        dst[3] = static_cast<_Float16>(sf::e4m3((word >> 24) & 0xFFU) * sc);
    };

    for (unsigned kt = 0U; kt < k_sel; kt += TK) {
        const unsigned idx = kt + load_row;
        if (idx < k_sel) {
            const unsigned row = __ldg(ids_tok + idx);
            const std::uint8_t *kp = kv + std::size_t(row * 2U) * D + load_col;
            const std::uint8_t *vp = kv + std::size_t(row * 2U + 1U) * D + load_col;
            const float ks = __ldg(kv_scales + std::size_t(row * 2U) * GROUPS + load_grp);
            const float vs = __ldg(kv_scales + std::size_t(row * 2U + 1U) * GROUPS + load_grp);
            const uint4 ku4 = *reinterpret_cast<const uint4 *>(kp);
            const uint4 vu4 = *reinterpret_cast<const uint4 *>(vp);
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

        // 1. Partial S[16, 16] = Q[:, wid*32..+32] * K[:, wid*32..+32]^T
        F32x8 s_acc = {};
#pragma unroll
        for (int dt = 0; dt < DT_PER_WARP; ++dt) {
            const Half16 kf = load_h16(s_k + l16 * D + (wid * DT_PER_WARP + dt) * 16U);
            s_acc = wmma_f16(qf[dt], kf, s_acc);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_s_part[wid][(2U * e + rh) * TK + l16] = s_acc[e];
        }
        __syncthreads();

        // 2. Reduce 8 partial S tiles & update online softmax (warp `wid` owns heads wid*2 + {0,1}).
        {
            float score = 0.0f;
#pragma unroll
            for (int p = 0; p < WARPS; ++p) score += s_s_part[p][h_soft * TK + l16];
            const bool valid = (kt + l16 < k_sel);
            const float sc = valid ? (score * inv_sqrt_d) : -INFINITY;
            float m_tile = sc;
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 1, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 2, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 4, 32));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 8, 32));

            const float m_old = m_soft;
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_new > -INFINITY && m_old > -INFINITY) ? expf(m_old - m_new) : 0.0f;
            const float p = valid ? expf(sc - m_new) : 0.0f;

            float l_tile = p;
            l_tile += __shfl_xor(l_tile, 1, 32);
            l_tile += __shfl_xor(l_tile, 2, 32);
            l_tile += __shfl_xor(l_tile, 4, 32);
            l_tile += __shfl_xor(l_tile, 8, 32);

            m_soft = m_new;
            l_soft = l_soft * alpha + l_tile;
            s_p[h_soft * TK + l16] = static_cast<_Float16>(p);
            if (l16 == 0U) {
                s_alpha[h_soft] = alpha;
            }
        }
        __syncthreads();

        // 3. Rescale o_acc and accumulate P[16, 16] * V[16, wid*32..+32]
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float alpha = s_alpha[2U * e + rh];
#pragma unroll
            for (int dt = 0; dt < DT_PER_WARP; ++dt) o_acc[dt][e] *= alpha;
        }
        const Half16 pf = load_h16(&s_p[l16 * TK]);
#pragma unroll
        for (int dt = 0; dt < DT_PER_WARP; ++dt) {
            Half16 vf;
            const unsigned col = (wid * DT_PER_WARP + dt) * 16U + l16;
#pragma unroll
            for (int kk = 0; kk < TK; ++kk) vf[kk] = s_v[kk * D + col];
            o_acc[dt] = wmma_f16(pf, vf, o_acc[dt]);
        }
        if (kt + TK < k_sel) __syncthreads();
    }

    // Publish final softmax denominators across warps; preserve NaNs (l != 0.0f).
    if (l16 == 0U) {
        s_l[h_soft] = l_soft;
    }
    __syncthreads();

    float *o_tok = out + std::size_t(tok) * HEADS * D;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned h_local = 2U * e + rh;
        const float l_h = s_l[h_local];
        const float inv_l = (l_h != 0.0f) ? (1.0f / l_h) : 0.0f;
        float *dst = o_tok + std::size_t(h_base + h_local) * D;
#pragma unroll
        for (int dt = 0; dt < DT_PER_WARP; ++dt) {
            dst[(wid * DT_PER_WARP + dt) * 16U + l16] = o_acc[dt][e] * inv_l;
        }
    }
}

// Convenience launcher for FAST batched WMMA attention over DSA selected keys (prefill).
// Class: FAST (Q and P round to FP16). Zero split-K merge overhead.
// Caller must pass explicit HEADS (16 on TP2, 32 on single-rank).
template <int HEADS, int D = 256, int TK = 16>
inline void enqueue_dsa_selected_wmma_batch(
    const std::uint8_t *kv,
    const float *kv_scales,
    const unsigned *ids,   // [T, k_sel]
    const float *q,        // [T, HEADS, D]
    float *out,            // [T, HEADS, D]
    unsigned T,
    unsigned k_sel,
    hipStream_t stream) {
    static_assert((HEADS % 16) == 0, "HEADS must be a multiple of 16");
    static_assert(D == 256 && TK == 16, "enqueue_dsa_selected_wmma_batch assumes D=256, TK=16");
    if (T == 0U) return;
    const unsigned head_groups = HEADS / 16U;
    dsa_selected_wmma_batch_kernel<HEADS, D, TK><<<dim3(T, head_groups), 256, 0, stream>>>(
        kv, kv_scales, ids, q, out, k_sel);
}

} // namespace strix::nemochonk::flash_wy_fa

#endif // defined(__HIPCC__)
