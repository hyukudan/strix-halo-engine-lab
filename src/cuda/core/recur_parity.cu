// Gated DeltaNet decode with deferred commit: causal depthwise conv (k=4) + SiLU, l2norm q/k, delta rule with sequential rows
// into a shadow state side, gated RMSNorm. See gdn.hpp for the contract.
#include "strix/device/decode_geometry.hpp"

#include <limits>
#include "strix/cuda_core/gdn.hpp"
#include "../../core/short_convolution.hpp"

#include <cmath>

#include "recur_math.cuh"
#include "strix/lever.hpp"
#include "../../ops/recur/recur_decode_plan.hpp"

namespace strix::cuda_core {
namespace {

// Head geometry of the window / replay / parity kernels below: the per-head shape every compiled GDN decode shape shares
// (descriptor-generated, ops::recur::shape::compiled). The kernel bodies bind one thread per key/value channel of a head
// (128-thread blocks, backend policy) and the 4-tap conv in registers (w0..w3, three carried taps); a runtime GdnDims of
// another head width or tap count is declined at every entry (compiled_heads).
struct WindowHeads {
    static constexpr ::strix::ops::recur::GdnDecodeShape shape = ::strix::ops::recur::shape::compiled_heads();
    static constexpr std::uint32_t head_dim = shape.head_dim, taps = shape.taps;
    static constexpr std::uint32_t kBlockThreads = 128, kBodyTaps = 4;
    static_assert(head_dim == kBlockThreads && taps == kBodyTaps,
                  "the compiled GDN shapes must share the head width and tap count these kernel bodies are written for");
};

bool compiled_heads(const GdnDims& d) {
    return d.key_dim == WindowHeads::head_dim && d.value_dim == WindowHeads::head_dim && d.conv_kernel == WindowHeads::taps;
}

// 128-thread block sum with the documented 256-thread order (warps 4..7 would hold zeros): butterfly per warp, then 0..3.
__device__ __forceinline__ float block_sum128(float v, float* smem) {
    v = warp_sum_xor(v);
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) smem[w] = v;
    __syncthreads();
    float s = __fadd_rn(__fadd_rn(__fadd_rn(smem[0], smem[1]), smem[2]), smem[3]);
    __syncthreads();
    return s;
}

// Rows [r, r + n) of channel c, n <= B (block-uniform; red holds >= B rows), shared by the decode window and prefill kernels.
// Per row the operations and their order are the serial loop's: tap order oldest first ((0 + w0 s0) + w1 s1) + w2 s2) + w3 x,
// silu, and for q/k heads block_sum128's tree (butterfly, then warps 0..3 in order) of y*y, inv, (y * inv) * scale. Only the
// issue order changes: every row's raw value is loaded before the first use (one round trip instead of n dependent ones) and
// the n head sums share one barrier pair (instead of n). s0..s2 carry the taps to the next batch.
constexpr int kConvBatch = 16;  // decode window rows per batch (prefill blocks use 8: no spill at its address terms)
// TREE (token-tree window, strix/spec/tree_window.hpp): a row whose bit is set in `leaf` (window rows < 32) computes its output
// from the current taps and does not shift them (the next row's parent is the last non-leaf row).
// ROW0 (delta_conv_window_kernel): row 0's output is also returned in *row0, and stored only when store0 (n == 1).
template <int B, bool TREE = false, bool ROW0 = false>
__device__ __forceinline__ void conv_rows(float w0, float w1, float w2, float w3, float& s0, float& s1, float& s2,
                                          const float* __restrict__ raw, float* qc, std::uint32_t channels, std::uint32_t c,
                                          std::uint32_t r, std::uint32_t n, bool qk, float scale, float (*red)[4],
                                          std::uint32_t leaf = 0, float* row0 = nullptr, bool store0 = true) {
    float xv[B], yv[B];
#pragma unroll
    for (int i = 0; i < B; ++i)
        xv[i] = static_cast<std::uint32_t>(i) < n ? raw[static_cast<std::size_t>(r + static_cast<std::uint32_t>(i)) * channels + c] : 0.0f;
    // Rows go in groups of G with no branch inside a group, so the independent per-row chains (silu, the 5-step butterfly,
    // sqrt/div) interleave; rows i >= n of the last group compute on xv = 0, never shift the taps and are never stored.
    constexpr int G = 4;
    static_assert(B % G == 0, "row batch is whole groups");
#pragma unroll
    for (int g0 = 0; g0 < B; g0 += G) {
        if (static_cast<std::uint32_t>(g0) >= n) break;
#pragma unroll
        for (int i = g0; i < g0 + G; ++i) {
            const float samples[] = {s0, s1, s2, xv[i]};
            const float weights[] = {w0, w1, w2, w3};
            const float sum = core::causal_conv::weighted_taps<true, true>(4,
                [&](int tap) { return weights[tap]; }, [&](int tap) { return samples[tap]; });
            yv[i] = cc_silu(sum);
            bool on = static_cast<std::uint32_t>(i) < n;
            if constexpr (TREE) on = on && ((leaf >> (r + static_cast<std::uint32_t>(i))) & 1u) == 0u;
            s0 = on ? s1 : s0;
            s1 = on ? s2 : s1;
            s2 = on ? xv[i] : s2;
        }
    }
    if (qk) {  // block-uniform: every thread reaches both barriers
        const int w = static_cast<int>(threadIdx.x >> 5);
#pragma unroll
        for (int g0 = 0; g0 < B; g0 += G) {
            if (static_cast<std::uint32_t>(g0) >= n) break;
#pragma unroll
            for (int i = g0; i < g0 + G; ++i) {
                const float v = warp_sum_xor(__fmul_rn(yv[i], yv[i]));  // p = 0 + y*y is exact
                if ((threadIdx.x & 31) == 0) red[i][w] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g0 = 0; g0 < B; g0 += G) {
            if (static_cast<std::uint32_t>(g0) >= n) break;
#pragma unroll
            for (int i = g0; i < g0 + G; ++i) {
                const float ss = __fadd_rn(__fadd_rn(__fadd_rn(red[i][0], red[i][1]), red[i][2]), red[i][3]);
                const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
                yv[i] = __fmul_rn(__fmul_rn(yv[i], inv), scale);
            }
        }
        __syncthreads();  // red is reused by the next batch
    }
    if constexpr (ROW0) {
        *row0 = yv[0];
        if (store0) qc[static_cast<std::size_t>(r) * channels + c] = yv[0];
        return;
    }
#pragma unroll
    for (int i = 0; i < B; ++i)
        if (static_cast<std::uint32_t>(i) < n) qc[static_cast<std::size_t>(r + static_cast<std::uint32_t>(i)) * channels + c] = yv[i];
}

// Block = 128 channels. Blocks [0, qk_blocks) are q/k heads (conv + silu + l2norm); the rest are v channels (conv + silu).
// tap order oldest first: ((0 + w0 s0) + w1 s1) + w2 s2) + w3 x. The conv state is read-only here.
template <bool TREE>
__global__ void __launch_bounds__(128) conv_pre_kernel(const float* __restrict__ w, const float* __restrict__ conv_state,
                                                       const float* __restrict__ raw, float* qc, std::uint32_t channels,
                                                       std::uint32_t rows, std::uint32_t q_blocks, std::uint32_t qk_blocks,
                                                       float qscale, GdnSlotTable st, const std::uint32_t* leafp) {
    __shared__ float red[kConvBatch][4];
    if (st.row0) {  // multi-session: this block's group (blockIdx.y)
        pdl_wait();
        const std::uint32_t g = blockIdx.y;
        rows = st.nrows[g];
        conv_state += static_cast<std::size_t>(st.state_slot[g]) * st.conv_stride;
        raw += static_cast<std::size_t>(st.row0[g]) * channels;
        qc += static_cast<std::size_t>(st.row0[g]) * channels;
    }
    const std::uint32_t c = blockIdx.x * 128 + threadIdx.x;
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float s0 = conv_state[c * 3], s1 = conv_state[c * 3 + 1], s2 = conv_state[c * 3 + 2];  // committed state: written only outside the graph
    pdl_wait();
    pdl_trigger();  // after the wait: at most one dependent grid waits ahead of the running one
    std::uint32_t leaf = 0;
    if constexpr (TREE) leaf = *leafp;  // written by the window's input kernel (complete after the wait)
    const bool qk = blockIdx.x < qk_blocks;
    const float scale = blockIdx.x < q_blocks ? qscale : 1.0f;
    constexpr std::uint32_t kB = kConvBatch;
    for (std::uint32_t r = 0; r < rows; r += kB)
        conv_rows<kConvBatch, TREE>(w0, w1, w2, w3, s0, s1, s2, raw, qc, channels, c, r, min(kB, rows - r), qk, scale, red, leaf);
}

// Row-parallel form of conv_pre_kernel for prefill chunks (the same conv_rows body): block (128 channels, kConvRows rows).
// The conv taps of row r are raw rows r-3..r-1 (negative = committed conv state).
constexpr std::uint32_t kConvRows = 32;
__global__ void __launch_bounds__(128) conv_prefill_kernel(const float* __restrict__ w, const float* __restrict__ conv_state,
                                                           const float* __restrict__ raw, float* qc, std::uint32_t channels,
                                                           std::uint32_t rows, std::uint32_t q_blocks, std::uint32_t qk_blocks,
                                                           float qscale) {
    __shared__ float red[kConvBatch][4];
    const std::uint32_t c = blockIdx.x * 128 + threadIdx.x;
    const std::uint32_t r0 = blockIdx.y * kConvRows, r1 = min(rows, r0 + kConvRows);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float s[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int idx = static_cast<int>(r0) - 3 + i;
        s[i] = idx >= 0 ? raw[static_cast<std::size_t>(idx) * channels + c] : conv_state[c * 3 + (idx + 3)];
    }
    float s0 = s[0], s1 = s[1], s2 = s[2];
    const bool qk = blockIdx.x < qk_blocks;
    const float scale = blockIdx.x < q_blocks ? qscale : 1.0f;
    for (std::uint32_t r = r0; r < r1; r += 8)
        conv_rows<8>(w0, w1, w2, w3, s0, s1, s2, raw, qc, channels, c, r, min(8u, r1 - r), qk, scale, red);
}

struct DeltaArgs {
    float* base;         // [2][heads][128][128]
    const float* qkvc;   // [rows][channels]
    const float* a_raw;  // [rows][heads]
    const float* b_raw;
    const float* ssm_a;
    const float* dt_bias;
    const float* gain;  // gated norm (window forward only)
    const float* z;     // [rows][v_width]
    float* out;         // [rows][v_width]
    float* conv;        // commit only
    const float* raw;   // commit only
};
struct CommitBatch {
    DeltaArgs a[kMaxGdnLayers];
};

// The one-row causal conv of conv_pre_kernel, carried by the delta window (delta_conv_window_kernel).
struct ConvIn {
    const float* w;      // [channels][4]
    const float* state;  // [channels][3] committed taps
    const float* raw;    // [1][channels]
    float* qc;           // [1][channels] conv output (read by the commit replay)
    float qscale;
};

// TREE (token-tree window / path replay, strix/spec/tree_window.hpp): a row whose bit is set in `leaf` does not change S. With OUT
// it runs the same row code (the bits a linear window gives that row) between a backup of S to `bk` (shared memory) and its
// restore; without OUT (commit replay) the row is skipped.
// CONV (one linear row, delta_conv_window_kernel): the row's q / k (key head h % key_heads) and v (value head h) channels
// come from conv_rows on cv (conv_pre_kernel's body for that row, same operations and order) instead of a.qkvc. v is
// stored to cv.qc by every block, q / k by the block h < key_heads that owns the key head, so every channel of the row
// is stored once, as conv_pre_kernel stores it.
template <bool OUT, bool TREE = false, bool CONV = false>
__device__ __forceinline__ void delta_body(const DeltaArgs& a, const GdnDims& d, std::uint32_t rows, std::uint32_t parity,
                                           std::uint32_t h, float eps, std::uint32_t leaf = 0,
                                           const std::uint32_t* leafp = nullptr, float* bk = nullptr,
                                           const ConvIn* cv = nullptr) {
    constexpr int K = static_cast<int>(WindowHeads::head_dim);
    __shared__ float ks[K], qs[K];
    __shared__ float red[4];
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t kh = h % d.key_heads;
    const std::uint32_t channels = d.conv_channels();
    const std::size_t side = static_cast<std::size_t>(d.value_heads) * K * d.value_dim;
    const float* sp = a.base + parity * side + static_cast<std::size_t>(h) * K * d.value_dim + t;
    float* dp = a.base + (1 - parity) * side + static_cast<std::size_t>(h) * K * d.value_dim + t;
    float S[K];
    pdl_trigger();
#pragma unroll
    for (int k = 0; k < K; ++k) S[k] = sp[static_cast<std::size_t>(k) * d.value_dim];
    [[maybe_unused]] float cw[3][4], cs[3][3];
    [[maybe_unused]] std::uint32_t cc[3];
    if constexpr (CONV) {  // conv weights and committed taps: constant during the window (conv_pre_kernel reads them pre-wait)
        cc[0] = kh * K + t;
        cc[1] = d.qk_width() + kh * K + t;
        cc[2] = 2 * d.qk_width() + h * d.value_dim + t;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) cw[j][q] = cv->w[cc[j] * 4 + q];
#pragma unroll
            for (int q = 0; q < 3; ++q) cs[j][q] = cv->state[cc[j] * 3 + q];
        }
    }
    pdl_wait();
    if constexpr (TREE) {
        if (leafp) leaf = *leafp;  // device mask written by the window's input kernel (complete after the wait)
    }
    const float dtb = a.dt_bias[h], sa = a.ssm_a[h];
    // row inputs are prefetched one row ahead (loads only: the arithmetic and its order are unchanged)
    float c_ks = 0.f, c_qs = 0.f, c_v = 0.f, c_b = 0.f, c_a = 0.f, c_z = 0.f;
    auto fetch = [&](std::uint32_t r) {
        const float* row = a.qkvc + static_cast<std::size_t>(r) * channels;
        if constexpr (!CONV) c_ks = row[d.qk_width() + kh * K + t];
        if constexpr (OUT) {
            if constexpr (!CONV) c_qs = row[kh * K + t];
            c_z = a.z[static_cast<std::size_t>(r) * d.v_width() + h * d.value_dim + t];
        }
        if constexpr (!CONV) c_v = row[2 * d.qk_width() + h * d.value_dim + t];
        c_b = a.b_raw[static_cast<std::size_t>(r) * d.value_heads + h];
        c_a = a.a_raw[static_cast<std::size_t>(r) * d.value_heads + h];
    };
    if (rows > 0) fetch(0);
    if constexpr (CONV) {
        __shared__ float cred[4][4];
        const bool owner = h < d.key_heads;
        float* const outs[3] = {&c_qs, &c_ks, &c_v};
#pragma unroll
        for (int j = 0; j < 3; ++j)
            conv_rows<4, false, true>(cw[j][0], cw[j][1], cw[j][2], cw[j][3], cs[j][0], cs[j][1], cs[j][2], cv->raw, cv->qc,
                                      channels, cc[j], 0, 1, j < 2, j == 0 ? cv->qscale : 1.0f, cred, 0u, outs[j],
                                      j == 2 || owner);
    }
    for (std::uint32_t r = 0; r < rows; ++r) {
        ks[t] = c_ks;
        if constexpr (OUT) qs[t] = c_qs;
        const float vcol = c_v, zv = c_z;
        const float beta = cc_sigmoid(c_b);
        const float sp = cuda::recur::delta_softplus(__fadd_rn(c_a, dtb));
        const float decay = cc_expf(__fmul_rn(sa, sp));
        __syncthreads();
        if (r + 1 < rows) fetch(r + 1);
        bool leaf_row = false;
        if constexpr (TREE) {
            leaf_row = ((leaf >> r) & 1u) != 0u;  // block-uniform
            if (leaf_row) {
                if constexpr (!OUT) {  // path replay: a skipped leaf
                    __syncthreads();
                    continue;
                } else {
                    // The leaf runs the row code below unchanged (same instructions, same bits) and S is restored after it.
                    // Keeping S intact instead (S*decay as new values) needs > 255 registers and spilled; the backup is
                    // 128 x 128 floats of dynamic shared memory (the window has one block per value head, <= 1 per SM).
#pragma unroll
                    for (int k = 0; k < K; ++k) bk[k * 128 + t] = S[k];
                }
            }
        }
        float kv = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            S[k] = __fmul_rn(S[k], decay);
            kv = cuda::recur::add_product(kv, S[k], ks[k]);
        }
        const float dl = __fmul_rn(__fsub_rn(vcol, kv), beta);
        // Register budget: S[] already holds 128 registers. Without this fence the compiler keeps the 128 ks[] values loaded by the
        // kv loop live into the update loop (256 values > 255 registers) and spills inside this serial per-row loop. The fence makes
        // the update loop re-read ks[] from shared memory (same values, no store in between): loads only, arithmetic order unchanged.
        asm volatile("" ::: "memory");
        float acc = 0.0f;
        if constexpr (OUT) {
#pragma unroll
            for (int k = 0; k < K; ++k) {
                S[k] = cuda::recur::add_product(S[k], ks[k], dl);
                acc = cuda::recur::add_product(acc, S[k], qs[k]);
            }
            const float ss = block_sum128(__fmul_rn(acc, acc), red);
            const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(WindowHeads::head_dim)), eps)));
            float v = __fmul_rn(acc, inv);
            v = __fmul_rn(v, a.gain[t]);
            v = __fmul_rn(v, cc_silu(zv));
            a.out[static_cast<std::size_t>(r) * d.v_width() + h * d.value_dim + t] = v;
            if constexpr (TREE) {
                if (leaf_row) {
#pragma unroll
                    for (int k = 0; k < K; ++k) S[k] = bk[k * 128 + t];
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < K; ++k) S[k] = cuda::recur::add_product(S[k], ks[k], dl);
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < K; ++k) dp[static_cast<std::size_t>(k) * d.value_dim] = S[k];
}

// Multi-session adjustment of one group: offsets the row buffers and the state base, returns the group's rows and parity.
__device__ __forceinline__ void slot_adjust(DeltaArgs& a, const GdnDims& d, const GdnSlotTable& st, std::uint32_t g,
                                            std::uint32_t& rows, std::uint32_t& parity) {
    const std::size_t r0 = st.row0[g];
    const std::uint32_t ss = st.state_slot[g];
    rows = st.nrows[g];
    parity = st.parity[ss];
    a.base += static_cast<std::size_t>(ss) * st.delta_stride;
    a.qkvc += r0 * d.conv_channels();
    a.a_raw += r0 * d.value_heads;
    a.b_raw += r0 * d.value_heads;
    if (a.z) a.z += r0 * d.v_width();
    if (a.out) a.out += r0 * d.v_width();
}

__global__ void __launch_bounds__(128) delta_window_kernel(DeltaArgs a, GdnDims d, std::uint32_t rows,
                                                           const std::uint32_t* parity, float eps, GdnSlotTable st) {
    if (st.row0) {
        pdl_wait();
        std::uint32_t par = 0;
        slot_adjust(a, d, st, blockIdx.y, rows, par);
        delta_body<true>(a, d, rows, par, blockIdx.x, eps);
        return;
    }
    delta_body<true>(a, d, rows, *parity, blockIdx.x, eps);
}

// One linear row: conv_pre_kernel + delta_window_kernel in one launch (delta_body CONV). Bitwise both kernels.
__global__ void __launch_bounds__(128) delta_conv_window_kernel(DeltaArgs a, GdnDims d, const std::uint32_t* parity, float eps,
                                                                ConvIn cv) {
    delta_body<true, false, true>(a, d, 1, *parity, blockIdx.x, eps, 0u, nullptr, nullptr, &cv);
}

__global__ void __launch_bounds__(128) delta_window_tree_kernel(DeltaArgs a, GdnDims d, std::uint32_t rows,
                                                                const std::uint32_t* parity, float eps, const std::uint32_t* leafp) {
    extern __shared__ float leaf_backup[];  // [128 k][128 t]: S of a leaf row's parent (delta_body TREE)
    delta_body<true, true>(a, d, rows, *parity, blockIdx.x, eps, 0u, leafp, leaf_backup);
}

// Partial accept for multi-session: re-apply the first accept[g] rows (0 < accept < nrows) of group g for layer blockIdx.y.
__global__ void __launch_bounds__(128) delta_apply_slots_kernel(CommitBatch b, GdnDims d, GdnSlotTable st, const std::uint32_t* accept) {
    const std::uint32_t g = blockIdx.z;
    const std::uint32_t k = accept[g];
    if (k == 0 || k >= st.nrows[g]) return;
    DeltaArgs a = b.a[blockIdx.y];
    std::uint32_t rows = 0, par = 0;
    slot_adjust(a, d, st, g, rows, par);
    delta_body<false>(a, d, k, par, blockIdx.x, 0.0f);
}

__global__ void __launch_bounds__(128) conv_commit_slots_kernel(CommitBatch b, std::uint32_t channels, GdnSlotTable st,
                                                                const std::uint32_t* accept) {
    const std::uint32_t g = blockIdx.z;
    const std::uint32_t k = accept ? accept[g] : st.nrows[g];
    if (k == 0) return;
    const DeltaArgs& a = b.a[blockIdx.y];
    float* conv = a.conv + static_cast<std::size_t>(st.state_slot[g]) * st.conv_stride;
    const float* raw = a.raw + static_cast<std::size_t>(st.row0[g]) * channels;
    const std::uint32_t c = blockIdx.x * 128 + threadIdx.x;
    const float s[3] = {conv[c * 3], conv[c * 3 + 1], conv[c * 3 + 2]};
    float n[3];
    for (int i = 0; i < 3; ++i) {
        const int idx = static_cast<int>(k) - 3 + i;
        n[i] = idx >= 0 ? raw[static_cast<std::size_t>(idx) * channels + c] : s[idx + 3];
    }
    conv[c * 3] = n[0];
    conv[c * 3 + 1] = n[1];
    conv[c * 3 + 2] = n[2];
}

__global__ void flip_slots_kernel(GdnSlotTable st, const std::uint32_t* accept) {
    const std::uint32_t g = threadIdx.x;
    const std::uint32_t k = accept ? accept[g] : st.nrows[g];
    if (k > 0) st.parity[st.state_slot[g]] ^= 1u;
}

__global__ void __launch_bounds__(128) delta_apply_kernel(CommitBatch b, GdnDims d, std::uint32_t rows,
                                                          const std::uint32_t* parity) {
    delta_body<false>(b.a[blockIdx.y], d, rows, *parity, blockIdx.x, 0.0f);
}

// Token-tree path replay: rows [0, rows) except the `skip` rows (leaves not on the accepted path).
__global__ void __launch_bounds__(128) delta_apply_tree_kernel(CommitBatch b, GdnDims d, std::uint32_t rows,
                                                               const std::uint32_t* parity, std::uint32_t skip) {
    delta_body<false, true>(b.a[blockIdx.y], d, rows, *parity, blockIdx.x, 0.0f, skip);
}

// conv state after accepting raw rows: the last three of (s0, s1, s2, accepted raw rows). src[i] = raw row index of the new tap
// i, or -3..-1 = old state tap src[i] + 3 (linear accept of k rows: src = k-3, k-2, k-1).
struct ConvSrc {
    int i[3];
};
__global__ void __launch_bounds__(128) conv_commit_kernel(CommitBatch b, std::uint32_t channels, ConvSrc src) {
    const DeltaArgs& a = b.a[blockIdx.y];
    const std::uint32_t c = blockIdx.x * 128 + threadIdx.x;
    const float s[3] = {a.conv[c * 3], a.conv[c * 3 + 1], a.conv[c * 3 + 2]};
    float n[3];
    for (int i = 0; i < 3; ++i) {
        const int idx = src.i[i];  // index into raw rows; negative = old state
        n[i] = idx >= 0 ? a.raw[static_cast<std::size_t>(idx) * channels + c] : s[idx + 3];
    }
    a.conv[c * 3] = n[0];
    a.conv[c * 3 + 1] = n[1];
    a.conv[c * 3 + 2] = n[2];
}

__global__ void flip_kernel(std::uint32_t* p) { *p ^= 1u; }

bool valid_window(const GdnDims& d, std::uint32_t rows) {
    return compiled_heads(d) && rows > 0 && rows <= kMaxShortRows;
}

}  // namespace

cudaError_t gdn_row_span_convolution(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win,
                                   std::uint32_t rows, cudaStream_t stream, const std::uint32_t* leaf_dev) {
    if (!valid_window(d, rows)) return cudaErrorInvalidValue;
    const std::uint32_t C = d.conv_channels();
    const float qscale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d.key_dim)));
    const auto heads = device::decode_geometry::gdn_convolution_heads(d.key_heads, d.value_heads);
    if (heads > std::numeric_limits<std::uint32_t>::max() / 128U) return cudaErrorInvalidValue;
    const auto geometry = device::decode_geometry::gdn(static_cast<unsigned>(heads));
    const auto grid = geometry.grid<dim3>(), block = geometry.block<dim3>();
    return leaf_dev ? launch_pdl(conv_pre_kernel<true>, grid, block, stream, layer.conv_w, state.conv, win.raw,
                                 win.qkv_c, C, rows, d.key_heads, 2 * d.key_heads, qscale, GdnSlotTable{}, leaf_dev)
                    : launch_pdl(conv_pre_kernel<false>, grid, block, stream, layer.conv_w, state.conv, win.raw,
                                 win.qkv_c, C, rows, d.key_heads, 2 * d.key_heads, qscale, GdnSlotTable{},
                                 static_cast<const std::uint32_t*>(nullptr));
}

// Read the current committed image on the device, including on graph replay.
cudaError_t gdn_row_span_recurrence(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win,
                                  const float* z, float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev,
                                  cudaStream_t stream, const std::uint32_t* leaf_dev) {
    if (!valid_window(d, rows)) return cudaErrorInvalidValue;
    DeltaArgs a{state.delta_base, win.qkv_c, win.a_raw, win.b_raw, layer.ssm_a, layer.dt_bias, layer.norm_gain, z, out,
                nullptr, nullptr};
    if (leaf_dev) {
        constexpr std::size_t kBackup = 128u * 128u * sizeof(float);  // 64 KiB > the 48 KiB default: opt in once
        static const cudaError_t attr = cudaFuncSetAttribute(delta_window_tree_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                             static_cast<int>(kBackup));
        if (attr != cudaSuccess) return attr;
        return launch_pdl_smem(delta_window_tree_kernel, dim3(d.value_heads), dim3(128), kBackup, stream, a, d, rows, parity_dev, eps,
                               leaf_dev);
    }
    const device::LaunchGeometry geometry = device::decode_geometry::gdn(d.value_heads);
    return launch_pdl(delta_window_kernel, geometry.grid<dim3>(), geometry.block<dim3>(), stream, a, d, rows, parity_dev, eps, GdnSlotTable{});
}

}  // namespace strix::cuda_core

namespace strix::cuda::recur {
namespace {

using namespace strix::cuda_core;

cudaError_t enqueue(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                    float* out, float eps, std::uint32_t groups, const GdnSlotTable& t, cudaStream_t stream) {
    if (!compiled_heads(d) || groups == 0 || groups > kMaxRows || !t.row0) return cudaErrorInvalidValue;
    const std::uint32_t C = d.conv_channels();
    const float qscale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d.key_dim)));
    if (auto e = launch_pdl(conv_pre_kernel<false>, dim3(C / 128, groups), dim3(128), stream, layer.conv_w, state.conv, win.raw, win.qkv_c, C,
                            0u, d.key_heads, 2 * d.key_heads, qscale, t, static_cast<const std::uint32_t*>(nullptr));
        e != cudaSuccess)
        return e;
    DeltaArgs a{state.delta_base, win.qkv_c, win.a_raw, win.b_raw, layer.ssm_a, layer.dt_bias, layer.norm_gain, z, out,
                nullptr, nullptr};
    return launch_pdl(delta_window_kernel, dim3(d.value_heads, groups), dim3(128), stream, a, d, 0u, static_cast<const std::uint32_t*>(nullptr), eps, t);
}

CommitBatch pack_layers(const GdnCommitLayer* layers, std::uint32_t n) {
    CommitBatch b{};
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto& L = layers[i];
        b.a[i] = DeltaArgs{L.state.delta_base, L.win.qkv_c, L.win.a_raw, L.win.b_raw, L.layer.ssm_a, L.layer.dt_bias,
                           nullptr, nullptr, nullptr, L.state.conv, L.win.raw};
    }
    return b;
}

cudaError_t enqueue_commit(const GdnDims& d, const GdnCommitLayer* layers, std::uint32_t n, std::uint32_t groups,
                           const GdnSlotTable& t, const std::uint32_t* accept, bool partial, cudaStream_t stream) {
    if (n == 0 || n > kMaxGdnLayers || groups == 0 || groups > kMaxRows || !t.row0 || (partial && !accept)) return cudaErrorInvalidValue;
    const auto b = pack_layers(layers, n);
    const std::uint32_t C = d.conv_channels();
    if (partial) {
        delta_apply_slots_kernel<<<dim3(d.value_heads, n, groups), 128, 0, stream>>>(b, d, t, accept);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    conv_commit_slots_kernel<<<dim3(C / 128, n, groups), 128, 0, stream>>>(b, C, t, accept);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    flip_slots_kernel<<<1, groups, 0, stream>>>(t, accept);
    return cudaGetLastError();
}

cudaError_t enqueue_commit(const GdnDims& d, const GdnCommitLayer* layers, std::uint32_t n, std::uint32_t window_rows,
                           std::uint32_t end, std::uint32_t skip, bool replay, std::uint32_t* parity_dev, cudaStream_t stream) {
    if (n == 0 || n > kMaxGdnLayers || end > window_rows || window_rows > kMaxShortRows) return cudaErrorInvalidValue;
    if (end > 0 && (skip >> (end - 1) & 1u)) return cudaErrorInvalidValue;  // the path's last row is never skipped
    if (end == 0) return cudaSuccess;
    if (end < 32) skip &= (1u << end) - 1u;
    const auto b = pack_layers(layers, n);
    const std::uint32_t C = d.conv_channels();
    if (replay) {
        if (skip) delta_apply_tree_kernel<<<dim3(d.value_heads, n), 128, 0, stream>>>(b, d, end, parity_dev, skip);
        else delta_apply_kernel<<<dim3(d.value_heads, n), 128, 0, stream>>>(b, d, end, parity_dev);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    // new taps = the last three of (old taps -3..-1, accepted rows of [0, end) in order)
    ConvSrc src{{-3, -2, -1}};
    for (std::uint32_t r = 0; r < end; ++r) {
        if (skip >> r & 1u) continue;
        src.i[0] = src.i[1];
        src.i[1] = src.i[2];
        src.i[2] = static_cast<int>(r);
    }
    conv_commit_kernel<<<dim3(C / 128, n), 128, 0, stream>>>(b, C, src);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    flip_kernel<<<1, 1, 0, stream>>>(parity_dev);
    return cudaGetLastError();
}

cudaError_t enqueue_prefill(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                            float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev, const GdnChunkWork& chunk,
                            cudaStream_t stream) {
    if (!compiled_heads(d) || rows == 0) return cudaErrorInvalidValue;
    if (chunk.defer_norm && chunk.ws == nullptr) return cudaErrorInvalidValue;  // the serial kernel always applies the norm itself
    const std::uint32_t C = d.conv_channels();
    const float qscale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d.key_dim)));
    conv_prefill_kernel<<<dim3(C / 128, (rows + kConvRows - 1) / kConvRows), 128, 0, stream>>>(
        layer.conv_w, state.conv, win.raw, win.qkv_c, C, rows, d.key_heads, 2 * d.key_heads, qscale);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    if (chunk.ws != nullptr) {  // FAST gdn-chunk16-f32-v1 (recur_chunk.cu)
        if (auto e = gdn_chunk_delta(d, layer, state, win, z, out, rows, eps, parity_dev, chunk, stream); e != cudaSuccess) return e;
    } else {
        DeltaArgs a{state.delta_base, win.qkv_c, win.a_raw, win.b_raw, layer.ssm_a, layer.dt_bias, layer.norm_gain, z, out,
                    nullptr, nullptr};
        delta_window_kernel<<<dim3(d.value_heads), 128, 0, stream>>>(a, d, rows, parity_dev, eps, GdnSlotTable{});
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    CommitBatch b{};
    b.a[0] = DeltaArgs{state.delta_base, win.qkv_c, win.a_raw, win.b_raw, layer.ssm_a, layer.dt_bias, nullptr, nullptr, nullptr, state.conv, win.raw};
    const int ir = static_cast<int>(rows);  // chunk end: the last three raw rows (negative = old taps)
    conv_commit_kernel<<<dim3(C / 128, 1), 128, 0, stream>>>(b, C, ConvSrc{{ir - 3, ir - 2, ir - 1}});
    return cudaGetLastError();
}

cudaError_t enqueue_publish(std::uint32_t* parity_dev, cudaStream_t stream) {
    flip_kernel<<<1, 1, 0, stream>>>(parity_dev);
    return cudaGetLastError();
}

}  // namespace
}  // namespace strix::cuda::recur

namespace strix::cuda_core {

namespace {
// STRIX_CUDA_GDN_CONV_FOLD: bitwise (qkv_c, out and the new state side equal conv_pre + delta_window;
// tests/cuda_core/gdn_conv_fold_test.cu); default ON. =0 restores the two launches.
inline constexpr ::strix::lever::Decl gdn_conv_fold_lever{
    .name = "cuda_gdn_conv_fold", .env = "STRIX_CUDA_GDN_CONV_FOLD", .exactness = ::strix::lever::Exactness::bitwise,
    .default_on = true, .source = "tests/cuda_core/gdn_conv_fold_test.cu (bitwise vs conv_pre + delta_window)"};
int g_gdn_conv_fold_mode = -1;
}  // namespace

bool gdn_conv_fold_enabled() {
    if (g_gdn_conv_fold_mode >= 0) return g_gdn_conv_fold_mode == 1;
    static const bool on = ::strix::lever::select(gdn_conv_fold_lever, {}).on;
    return on;
}
void gdn_conv_fold_set(int mode) { g_gdn_conv_fold_mode = mode < 0 ? -1 : (mode ? 1 : 0); }

cudaError_t gdn_row_span(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                       float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev, cudaStream_t stream,
                       const std::uint32_t* leaf_dev) {
    if (rows == 1 && leaf_dev == nullptr && gdn_conv_fold_enabled()) {  // one linear row: conv carried by the delta window
        if (!valid_window(d, rows) || d.value_heads < d.key_heads) return cudaErrorInvalidValue;
        DeltaArgs a{state.delta_base, win.qkv_c, win.a_raw, win.b_raw, layer.ssm_a, layer.dt_bias, layer.norm_gain, z, out,
                    nullptr, nullptr};
        const ConvIn cv{layer.conv_w, state.conv, win.raw, win.qkv_c,
                        static_cast<float>(1.0 / std::sqrt(static_cast<double>(d.key_dim)))};
        const device::LaunchGeometry geometry = device::decode_geometry::gdn(d.value_heads);
        return launch_pdl(delta_conv_window_kernel, geometry.grid<dim3>(), geometry.block<dim3>(), stream, a, d, parity_dev, eps,
                          cv);
    }
    if (auto e = gdn_row_span_convolution(d, layer, state, win, rows, stream, leaf_dev); e != cudaSuccess) return e;
    return gdn_row_span_recurrence(d, layer, state, win, z, out, rows, eps, parity_dev, stream, leaf_dev);
}

cudaError_t gdn_row_span_slots(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                             float* out, std::uint32_t groups, const GdnSlotTable& t, float eps, cudaStream_t stream) {
    return cuda::recur::enqueue(d, layer, state, win, z, out, eps, groups, t, stream);
}

cudaError_t gdn_commit_slots(const GdnDims& d, const GdnCommitLayer* layers, std::uint32_t n, std::uint32_t groups,
                             const GdnSlotTable& t, const std::uint32_t* accept, bool partial, cudaStream_t stream) {
    return cuda::recur::enqueue_commit(d, layers, n, groups, t, accept, partial, stream);
}

cudaError_t gdn_commit_path(const GdnDims& d, const GdnCommitLayer* layers, std::uint32_t n, std::uint32_t window_rows,
                            std::uint32_t end, std::uint32_t skip, bool replay, std::uint32_t* parity_dev, cudaStream_t stream) {
    return cuda::recur::enqueue_commit(d, layers, n, window_rows, end, skip, replay, parity_dev, stream);
}

cudaError_t gdn_commit(const GdnDims& d, const GdnCommitLayer* layers, std::uint32_t n, std::uint32_t window_rows,
                       std::uint32_t k, std::uint32_t* parity_dev, cudaStream_t stream) {
    if (n == 0 || n > kMaxGdnLayers || k > window_rows) return cudaErrorInvalidValue;
    if (k == 0) return cudaSuccess;
    return gdn_commit_path(d, layers, n, window_rows, k, 0u, k < window_rows, parity_dev, stream);
}

cudaError_t gdn_prefill_layer(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                              float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev, cudaStream_t stream) {
    return gdn_prefill_layer(d, layer, state, win, z, out, rows, eps, parity_dev, GdnChunkWork{}, stream);
}

cudaError_t gdn_prefill_layer(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                              float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev, const GdnChunkWork& chunk,
                              cudaStream_t stream) {
    return cuda::recur::enqueue_prefill(d, layer, state, win, z, out, rows, eps, parity_dev, chunk, stream);
}

cudaError_t gdn_prefill_flip(std::uint32_t* parity_dev, cudaStream_t stream) {
    return cuda::recur::enqueue_publish(parity_dev, stream);
}

}  // namespace strix::cuda_core
