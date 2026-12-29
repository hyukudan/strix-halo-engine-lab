#pragma once
// Shared Blackwell (sm_120a) Wide Double-Buffered FP16 HMMA FlashAttention GQA.
//
// Key wins over scalar/BF16-converted gqa_rows.cuh::tensor_attention:
//   1. Native FP16 HMMA (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) directly
//      on the __half KV cache -> zero FP16->FP32->BF16 conversion overhead and
//      direct cp.async.cg.shared.global (16B) streaming into shared memory.
//   2. 2-stage double-buffered cp.async pipeline overlapping next K/V tile fetch
//      with current tile QK^T + online softmax + PV HMMA.
//   3. GQA head-grouping (GroupH Q-heads sharing the same KV head per CTA) cuts
//      KV global memory traffic by GroupH x (2x-8x) and eliminates causal warp
//      overhang when QRows == 16.
//   4. Full-tile Bc-wide (32 or 64 keys) online softmax rescales O once per Bc
//      keys instead of every 16 keys, with a branch-free unmasked interior fast
//      path for >90% of tiles in 8K prefill.
//   5. Exact [Local, Local, Local, Global] ring wrap + sliding window + causal
//      mask semantics matching gqa_rows.cuh.

#include "../../ptx.cuh"
#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::sm120 {

namespace gqa_wide_detail {

__device__ __forceinline__ float ex2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// Pack (lo, hi) FP32 -> FP16x2 with lo in low 16 bits, hi in high 16 bits.
__device__ __forceinline__ unsigned pack_f16(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

}  // namespace gqa_wide_detail

// Template parameters:
//   GroupH : number of Q heads sharing one KV head per CTA (must divide heads/kv; supports e.g. group=16 for 32Q/2KV)
//   QRows  : number of query rows per CTA (multiple of 16)
//   Bc     : key/value tile width (32 or 64)
//   Warps  = GroupH * (QRows / 16)  (typically 4 or 8 warps = 128 or 256 threads)
// Parameters:
//   gate   : optional [rows, heads, 128] sigmoid output gate; pass nullptr to skip gating (ungated/NoPE attention).
template <unsigned GroupH = 4, unsigned QRows = 16, unsigned Bc = 64>
__global__ void gqa_fa_wide_kernel(float* __restrict__ q,
                                   const float* __restrict__ gate,
                                   const __half* __restrict__ cache,
                                   const unsigned* __restrict__ start,
                                   unsigned capacity, unsigned window,
                                   unsigned heads, unsigned kv, unsigned rows) {
    static_assert(QRows % 16U == 0U, "QRows must be a multiple of 16");
    static_assert(Bc == 32U || Bc == 64U, "Bc must be 32 or 64");
    constexpr unsigned RowWarps = QRows / 16U;
    constexpr unsigned Warps = GroupH * RowWarps;
    constexpr unsigned Threads = Warps * 32U;
    constexpr unsigned Stride = 136U;  // (136 * 2) % 128 == 16 -> conflict-free ldmatrix
    constexpr unsigned KcTiles = Bc / 8U;
    constexpr unsigned KcSub = Bc / 16U;
    constexpr float kScaleLog2 = 0.08838834764831844F * 1.44269504089F;

    extern __shared__ __align__(16) __half smem_raw[];
    auto k_buf = [&](unsigned stage) -> __half* {
        return smem_raw + (stage * 2U + 0U) * Bc * Stride;
    };
    auto v_buf = [&](unsigned stage) -> __half* {
        return smem_raw + (stage * 2U + 1U) * Bc * Stride;
    };

    const unsigned warp = threadIdx.x >> 5U;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned g = lane >> 2U;
    const unsigned t = lane & 3U;
    const unsigned m = lane >> 3U;
    const unsigned r_ld = lane & 7U;

    const unsigned h_in_group = warp / RowWarps;
    const unsigned rw = warp - h_in_group * RowWarps;
    const unsigned q_head = blockIdx.x * GroupH + h_in_group;
    const unsigned kv_head = (blockIdx.x * GroupH) / (heads / kv);

    const unsigned cta_row_base = blockIdx.y * QRows;
    if (cta_row_base >= rows) return;
    const unsigned warp_row_base = cta_row_base + rw * 16U;

    const unsigned s0 = *start;
    const unsigned cta_end_row = min(cta_row_base + QRows, rows);
    unsigned begin = s0 + cta_row_base;
    begin = (window && begin >= window) ? (begin + 1U - window) : 0U;
    const unsigned end = s0 + cta_end_row;
    const unsigned num_tiles = (end > begin) ? ((end - begin + Bc - 1U) / Bc) : 0U;
    if (num_tiles == 0U) return;

    // Load Q[16 x 128] into FP16x2 register fragments once per warp.
    unsigned qa[8][4];
#pragma unroll
    for (unsigned ks = 0U; ks < 8U; ++ks) {
#pragma unroll
        for (unsigned i = 0U; i < 4U; ++i) {
            unsigned r = warp_row_base + g + 8U * (i & 1U);
            unsigned d = 16U * ks + 8U * (i >> 1U) + 2U * t;
            const float* xp = q + (std::size_t{r < rows ? r : 0U} * heads + q_head) * 128U + d;
            qa[ks][i] = gqa_wide_detail::pack_f16(xp[0], xp[1]);
        }
    }

    float o[16][4]{};
    float peak[2] = {-1e30F, -1e30F};
    float den[2] = {0.0F, 0.0F};

    // Per-thread row bounds for masked tiles.
    const unsigned r0 = warp_row_base + g;
    const unsigned r1 = r0 + 8U;
    const unsigned pos0 = s0 + r0;
    const unsigned pos1 = s0 + r1;
    const unsigned first0 = (window && pos0 >= window) ? (pos0 + 1U - window) : 0U;
    const unsigned first1 = (window && pos1 >= window) ? (pos1 + 1U - window) : 0U;

    // Per-warp bounds for fast unmasked / empty tile classification.
    const unsigned warp_min_pos = s0 + warp_row_base;
    const unsigned warp_max_pos = s0 + warp_row_base + 15U;
    const unsigned warp_min_first = (window && warp_min_pos >= window) ? (warp_min_pos + 1U - window) : 0U;
    const unsigned warp_max_first = (window && warp_max_pos >= window) ? (warp_max_pos + 1U - window) : 0U;
    const bool warp_in_bounds = (warp_row_base + 15U < rows);

    // Async stage helper: copies Bc keys (K and V, 512B/key) directly from __half cache.
    auto stage_tile = [&](unsigned stage, unsigned p, unsigned slot_base) {
        __half* k_dst = k_buf(stage);
        __half* v_dst = v_buf(stage);
#pragma unroll
        for (unsigned idx = threadIdx.x; idx < Bc * 32U; idx += Threads) {
            const unsigned key_local = idx >> 5U;
            const unsigned chunk = idx & 31U;
            const bool is_v = (chunk >= 16U);
            const unsigned d = (chunk & 15U) * 8U;
            const unsigned key = p + key_local;
            const bool valid = (key < end);
            unsigned r = slot_base + key_local;
            if (r >= capacity) r -= capacity;
            if (capacity < Bc) r = key % capacity;
            const __half* src = valid ? (cache + (std::size_t{r} * kv + kv_head) * 256U + (is_v ? 128U : 0U) + d)
                                      : cache;
            __half* dst = (is_v ? v_dst : k_dst) + key_local * Stride + d;
            ptx::cp_async16_zfill(ptx::smem_addr(dst), src, valid);
        }
        ptx::cp_async_commit();
    };

    unsigned slot = begin % capacity;
    stage_tile(0U, begin, slot);

    for (unsigned step = 0U; step < num_tiles; ++step) {
        const unsigned p = begin + step * Bc;
        const unsigned cur_stage = step & 1U;
        if (step + 1U < num_tiles) {
            unsigned next_slot = slot + Bc;
            if (next_slot >= capacity) next_slot -= capacity;
            if (capacity < Bc) next_slot = (p + Bc) % capacity;
            stage_tile(cur_stage ^ 1U, p + Bc, next_slot);
            slot = next_slot;
            ptx::cp_async_wait<1>();
        } else {
            ptx::cp_async_wait<0>();
        }
        __syncthreads();

        const bool warp_empty = (p > warp_max_pos) || (p + Bc <= warp_min_first);
        if (!warp_empty) {
            const __half* k_smem = k_buf(cur_stage);
            const __half* v_smem = v_buf(cur_stage);

            // 1. QK^T across all Bc keys (KcTiles m16n8 accumulators in parallel).
            float s[KcTiles][4]{};
            const unsigned k_row_off = (m >> 1U) * 8U + r_ld;
            const unsigned k_col_off = (m & 1U) * 8U;
#pragma unroll
            for (unsigned ks = 0U; ks < 8U; ++ks) {
#pragma unroll
                for (unsigned sub = 0U; sub < KcSub; ++sub) {
                    unsigned b[4];
                    const __half* kp = k_smem + (sub * 16U + k_row_off) * Stride + ks * 16U + k_col_off;
                    ptx::ldsm_x4(b, kp);
                    ptx::mma_f16(s[2U * sub + 0U], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b[0], b[1]);
                    ptx::mma_f16(s[2U * sub + 1U], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b[2], b[3]);
                }
            }

            // 2. Online softmax over all Bc keys at once.
            const bool full_valid = warp_in_bounds && (p >= warp_max_first) && (p + Bc - 1U <= warp_min_pos);
            float n0, n1;
            bool live0, live1;

            if (full_valid) {
                float mx0 = s[0][0], mx1 = s[0][2];
#pragma unroll
                for (unsigned j = 0U; j < KcTiles; ++j) {
                    mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
                    mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffU, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffU, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffU, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffU, mx1, 2));
                mx0 *= kScaleLog2;
                mx1 *= kScaleLog2;

                n0 = fmaxf(peak[0], mx0);
                n1 = fmaxf(peak[1], mx1);
                const float al0 = gqa_wide_detail::ex2_fast(peak[0] - n0);
                const float al1 = gqa_wide_detail::ex2_fast(peak[1] - n1);
                peak[0] = n0;
                peak[1] = n1;
                den[0] *= al0;
                den[1] *= al1;
#pragma unroll
                for (unsigned i = 0U; i < 16U; ++i) {
                    o[i][0] *= al0;
                    o[i][1] *= al0;
                    o[i][2] *= al1;
                    o[i][3] *= al1;
                }
                live0 = true;
                live1 = true;

                float ps0 = 0.0F, ps1 = 0.0F;
                const unsigned v_row_off = (m & 1U) * 8U + r_ld;
                const unsigned v_col_off = (m >> 1U) * 8U;
#pragma unroll
                for (unsigned sub = 0U; sub < KcSub; ++sub) {
                    float p00 = gqa_wide_detail::ex2_fast(fmaf(s[2U * sub + 0U][0], kScaleLog2, -n0));
                    float p01 = gqa_wide_detail::ex2_fast(fmaf(s[2U * sub + 0U][1], kScaleLog2, -n0));
                    float p02 = gqa_wide_detail::ex2_fast(fmaf(s[2U * sub + 0U][2], kScaleLog2, -n1));
                    float p03 = gqa_wide_detail::ex2_fast(fmaf(s[2U * sub + 0U][3], kScaleLog2, -n1));
                    float p10 = gqa_wide_detail::ex2_fast(fmaf(s[2U * sub + 1U][0], kScaleLog2, -n0));
                    float p11 = gqa_wide_detail::ex2_fast(fmaf(s[2U * sub + 1U][1], kScaleLog2, -n0));
                    float p12 = gqa_wide_detail::ex2_fast(fmaf(s[2U * sub + 1U][2], kScaleLog2, -n1));
                    float p13 = gqa_wide_detail::ex2_fast(fmaf(s[2U * sub + 1U][3], kScaleLog2, -n1));
                    ps0 += (p00 + p01) + (p10 + p11);
                    ps1 += (p02 + p03) + (p12 + p13);

                    unsigned pa[4];
                    pa[0] = gqa_wide_detail::pack_f16(p00, p01);
                    pa[1] = gqa_wide_detail::pack_f16(p02, p03);
                    pa[2] = gqa_wide_detail::pack_f16(p10, p11);
                    pa[3] = gqa_wide_detail::pack_f16(p12, p13);

                    const __half* vp = v_smem + (sub * 16U + v_row_off) * Stride + v_col_off;
#pragma unroll
                    for (unsigned i = 0U; i < 8U; ++i) {
                        unsigned b[4];
                        ptx::ldsm_x4_trans(b, vp + i * 16U);
                        ptx::mma_f16(o[2U * i + 0U], pa[0], pa[1], pa[2], pa[3], b[0], b[1]);
                        ptx::mma_f16(o[2U * i + 1U], pa[0], pa[1], pa[2], pa[3], b[2], b[3]);
                    }
                }
                den[0] += ps0;
                den[1] += ps1;
            } else {
                const float ninf = __uint_as_float(0xff800000U);
                float mx0 = ninf, mx1 = ninf;
#pragma unroll
                for (unsigned j = 0U; j < KcTiles; ++j) {
                    const unsigned k0 = p + 8U * j + 2U * t;
                    const unsigned k1 = k0 + 1U;
                    const bool v00 = (r0 < rows) && (k0 >= first0) && (k0 <= pos0);
                    const bool v01 = (r0 < rows) && (k1 >= first0) && (k1 <= pos0);
                    const bool v10 = (r1 < rows) && (k0 >= first1) && (k0 <= pos1);
                    const bool v11 = (r1 < rows) && (k1 >= first1) && (k1 <= pos1);
                    s[j][0] = v00 ? s[j][0] * kScaleLog2 : ninf;
                    s[j][1] = v01 ? s[j][1] * kScaleLog2 : ninf;
                    s[j][2] = v10 ? s[j][2] * kScaleLog2 : ninf;
                    s[j][3] = v11 ? s[j][3] * kScaleLog2 : ninf;
                    mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
                    mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffU, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffU, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffU, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffU, mx1, 2));

                live0 = (mx0 > -1e29F);
                live1 = (mx1 > -1e29F);
                n0 = live0 ? fmaxf(peak[0], mx0) : peak[0];
                n1 = live1 ? fmaxf(peak[1], mx1) : peak[1];
                const float al0 = live0 ? gqa_wide_detail::ex2_fast(peak[0] - n0) : 1.0F;
                const float al1 = live1 ? gqa_wide_detail::ex2_fast(peak[1] - n1) : 1.0F;
                peak[0] = n0;
                peak[1] = n1;
                if (live0) den[0] *= al0;
                if (live1) den[1] *= al1;
#pragma unroll
                for (unsigned i = 0U; i < 16U; ++i) {
                    if (live0) { o[i][0] *= al0; o[i][1] *= al0; }
                    if (live1) { o[i][2] *= al1; o[i][3] *= al1; }
                }

                float ps0 = 0.0F, ps1 = 0.0F;
                const unsigned v_row_off = (m & 1U) * 8U + r_ld;
                const unsigned v_col_off = (m >> 1U) * 8U;
#pragma unroll
                for (unsigned sub = 0U; sub < KcSub; ++sub) {
                    float p00 = live0 ? gqa_wide_detail::ex2_fast(s[2U * sub + 0U][0] - n0) : 0.0F;
                    float p01 = live0 ? gqa_wide_detail::ex2_fast(s[2U * sub + 0U][1] - n0) : 0.0F;
                    float p02 = live1 ? gqa_wide_detail::ex2_fast(s[2U * sub + 0U][2] - n1) : 0.0F;
                    float p03 = live1 ? gqa_wide_detail::ex2_fast(s[2U * sub + 0U][3] - n1) : 0.0F;
                    float p10 = live0 ? gqa_wide_detail::ex2_fast(s[2U * sub + 1U][0] - n0) : 0.0F;
                    float p11 = live0 ? gqa_wide_detail::ex2_fast(s[2U * sub + 1U][1] - n0) : 0.0F;
                    float p12 = live1 ? gqa_wide_detail::ex2_fast(s[2U * sub + 1U][2] - n1) : 0.0F;
                    float p13 = live1 ? gqa_wide_detail::ex2_fast(s[2U * sub + 1U][3] - n1) : 0.0F;
                    ps0 += (p00 + p01) + (p10 + p11);
                    ps1 += (p02 + p03) + (p12 + p13);

                    unsigned pa[4];
                    pa[0] = gqa_wide_detail::pack_f16(p00, p01);
                    pa[1] = gqa_wide_detail::pack_f16(p02, p03);
                    pa[2] = gqa_wide_detail::pack_f16(p10, p11);
                    pa[3] = gqa_wide_detail::pack_f16(p12, p13);

                    const __half* vp = v_smem + (sub * 16U + v_row_off) * Stride + v_col_off;
#pragma unroll
                    for (unsigned i = 0U; i < 8U; ++i) {
                        unsigned b[4];
                        ptx::ldsm_x4_trans(b, vp + i * 16U);
                        ptx::mma_f16(o[2U * i + 0U], pa[0], pa[1], pa[2], pa[3], b[0], b[1]);
                        ptx::mma_f16(o[2U * i + 1U], pa[0], pa[1], pa[2], pa[3], b[2], b[3]);
                    }
                }
                if (live0) den[0] += ps0;
                if (live1) den[1] += ps1;
            }
        }
        __syncthreads();
    }

    // Final normalization, optional sigmoid output gate (skipped when gate == nullptr for ungated/NoPE attention),
    // and BF16-rounded FP32 store.
#pragma unroll
    for (unsigned u = 0U; u < 2U; ++u) {
        float sum = den[u];
        sum += __shfl_xor_sync(0xffffffffU, sum, 1);
        sum += __shfl_xor_sync(0xffffffffU, sum, 2);
        const float inv_sum = 1.0F / sum;
        const unsigned r = warp_row_base + g + 8U * u;
        if (r < rows) {
#pragma unroll
            for (unsigned d = 0U; d < 32U; ++d) {
                const std::size_t i = (std::size_t{r} * heads + q_head) * 128U + 8U * (d >> 1U) + 2U * t + (d & 1U);
                float val = o[d >> 1U][2U * u + (d & 1U)] * inv_sum;
                if (gate != nullptr) val /= (1.0F + expf(-gate[i]));
                q[i] = weight::scalar_float::bf16_round(val);
            }
        }
    }
}

// Helper to configure dynamic shared memory (>48 KiB for Bc=64) before graph capture.
template <unsigned GroupH, unsigned QRows, unsigned Bc>
inline cudaError_t prepare_gqa_fa_wide_cfg() {
    constexpr unsigned Stride = 136U;
    constexpr std::size_t SmemBytes = 2ULL * 2ULL * Bc * Stride * sizeof(__half);
    if constexpr (SmemBytes > 48ULL * 1024ULL) {
        static std::atomic<std::uint64_t> configured_mask{0};
        int device = 0;
        if (const auto err = cudaGetDevice(&device); err != cudaSuccess) return err;
        // Ordinals outside the mask opt in on every call.
        const auto bit = device >= 0 && device < 64 ? (1ULL << static_cast<unsigned>(device)) : 0ULL;
        if ((configured_mask.load(std::memory_order_acquire) & bit) == 0ULL) {
            cudaError_t err = cudaFuncSetAttribute(
                gqa_fa_wide_kernel<GroupH, QRows, Bc>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(SmemBytes));
            if (err != cudaSuccess) return err;
            if (bit != 0ULL) configured_mask.fetch_or(bit, std::memory_order_release);
        }
    }
    return cudaSuccess;
}

inline cudaError_t prepare_gqa_fa_wide() {
    return prepare_gqa_fa_wide_cfg<8U, 16U, 64U>();
}

// Helper to configure dynamic shared memory (>48 KiB for Bc=64) and launch.
template <unsigned GroupH, unsigned QRows, unsigned Bc>
inline cudaError_t launch_gqa_fa_wide_cfg(float* q, const float* gate, const __half* cache,
                                          const unsigned* start, unsigned capacity, unsigned window,
                                          unsigned heads, unsigned kv, unsigned rows,
                                          cudaStream_t stream) {
    constexpr unsigned Warps = GroupH * (QRows / 16U);
    constexpr unsigned Threads = Warps * 32U;
    constexpr unsigned Stride = 136U;
    constexpr std::size_t SmemBytes = 2ULL * 2ULL * Bc * Stride * sizeof(__half);

    if (!q || !cache || !start || capacity == 0U || rows == 0U ||
        heads == 0U || kv == 0U || heads % kv != 0U || (heads / kv) % GroupH != 0U ||
        reinterpret_cast<std::uintptr_t>(cache) % 16U != 0U) return cudaErrorInvalidValue;
    const unsigned grid_y = 1U + (rows - 1U) / QRows;
    if (grid_y > 65535U || heads / GroupH > 0x7fffffffU) return cudaErrorInvalidConfiguration;

    cudaError_t err = prepare_gqa_fa_wide_cfg<GroupH, QRows, Bc>();
    if (err != cudaSuccess) return err;
    const dim3 grid(heads / GroupH, grid_y);
    gqa_fa_wide_kernel<GroupH, QRows, Bc><<<grid, Threads, SmemBytes, stream>>>(
        q, gate, cache, start, capacity, window, heads, kv, rows);
    return cudaGetLastError();
}

// Default dispatcher: selects highest-throughput 8-warp/SM GQA-grouped FlashAttention.
// Measured on RTX PRO 6000 (sm_120a) 52-layer 8K prefill:
//   <4, 16, 32> (2 CTAs/SM, 34 KiB smem): 80.3 ms (206 TF) at R=1024, 86.8 ms (190 TF) at R=512
//   <8, 16, 64> (1 CTA/SM,  68 KiB smem): 84.3 ms (196 TF) at R=1024, 85.2 ms (194 TF) at R=512
inline cudaError_t launch_gqa_fa_wide(float* q, const float* gate, const __half* cache,
                                      const unsigned* start, unsigned capacity, unsigned window,
                                      unsigned heads, unsigned kv, unsigned rows,
                                      cudaStream_t stream) {
    if (kv == 0U || heads == 0U || heads % kv != 0U) return cudaErrorInvalidValue;
    const unsigned gqa = heads / kv;
    if (gqa % 4U == 0U && rows >= 16U) {
        if (gqa % 8U == 0U && rows <= 512U) {
            return launch_gqa_fa_wide_cfg<8U, 16U, 64U>(
                q, gate, cache, start, capacity, window, heads, kv, rows, stream);
        }
        return launch_gqa_fa_wide_cfg<4U, 16U, 32U>(
            q, gate, cache, start, capacity, window, heads, kv, rows, stream);
    }
    if (gqa % 2U == 0U && rows >= 32U) {
        return launch_gqa_fa_wide_cfg<2U, 32U, 32U>(
            q, gate, cache, start, capacity, window, heads, kv, rows, stream);
    }
    return launch_gqa_fa_wide_cfg<1U, 64U, 32U>(
        q, gate, cache, start, capacity, window, heads, kv, rows, stream);
}

}  // namespace strix::cuda::core::sm120
