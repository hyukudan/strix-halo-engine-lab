#pragma once
// Shared Blackwell (sm_120a) INT4 -> FP8 (E4M3) on-the-fly scratch-stripe
// GEMM via cublasLtMatmul (CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3 -> BF16 / FP32).
//
// Keeps weights lossless in their original INT4 + FP16 group-256 layout on
// device, dequantizing one L2-resident stripe (<= 64 MiB) at a time into a
// single reusable FP8 scratch arena (~96 MiB total, zero full-model copy).
// Dynamic per-stripe weight scaling and per-tensor activation scaling use
// cuBLASLt device scale pointers with zero host synchronization, and direct
// CUDA_R_32F / CUDA_R_16BF output epilogues avoid any separate widen pass.

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::cuda::core::nvfp4::sm120 {

namespace fp8_detail {

inline void check_lt(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(cublasGetStatusString(status));
}

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// Device-side scratch for 1-launch lock-free amax reduction (no host sync,
// no cudaMemsetAsync between calls; last finishing CTA resets done/amax_bits).
struct AmaxState {
    unsigned amax_bits;
    unsigned done_blocks;
    float scale;      // amax / 448.0f  (passed to cuBLASLt *_SCALE_POINTER)
    float inv_scale;  // 448.0f / amax  (used during FP8 quantization)
};

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (unsigned d = 16; d > 0; d >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, d));
    return v;
}

// Reduce max |W| over a stripe's INT4 group scales and offsets:
//   W[n, k] = (q + offset) * scale,  q in [0, 15]
//   max |W| over group = max(|offset|, |15 + offset|) * |scale|
// Supports parts == 1 and parts == 2 (split [parts, N, panel] layout).
__global__ void reduce_int4_stripe_amax(const __half* __restrict__ scales,
                                        const __half* __restrict__ offsets,
                                        unsigned n_total, unsigned n0, unsigned n_cur,
                                        unsigned k_groups_per_panel, unsigned parts,
                                        AmaxState* __restrict__ state) {
    __shared__ float smem[8];
    const unsigned total_groups = parts * n_cur * k_groups_per_panel;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    float local_max = 0.0f;

    for (unsigned idx = tid; idx < total_groups; idx += stride) {
        unsigned rem = idx;
        unsigned g_in_panel = rem % k_groups_per_panel;
        rem /= k_groups_per_panel;
        unsigned n_local = rem % n_cur;
        unsigned p = rem / n_cur;
        std::size_t g = (std::size_t{p} * n_total + (n0 + n_local)) * k_groups_per_panel + g_in_panel;
        float s = fabsf(__half2float(scales[g]));
        float off = __half2float(offsets[g]);
        float m = fmaxf(fabsf(off), fabsf(15.0f + off)) * s;
        local_max = fmaxf(local_max, m);
    }

    local_max = warp_max(local_max);
    if ((threadIdx.x & 31U) == 0U) smem[threadIdx.x >> 5U] = local_max;
    __syncthreads();

    if (threadIdx.x < 8U) {
        float v = (threadIdx.x < (blockDim.x >> 5U)) ? smem[threadIdx.x] : 0.0f;
        for (unsigned d = 4; d > 0; d >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffU, v, d));
        if (threadIdx.x == 0U) {
            atomicMax(&state->amax_bits, __float_as_uint(v));
            __threadfence();
            unsigned finished = atomicAdd(&state->done_blocks, 1U) + 1U;
            if (finished == gridDim.x) {
                float amax = __uint_as_float(state->amax_bits);
                float safe_amax = fmaxf(amax, 1e-12f);
                state->scale = safe_amax * (1.0f / 448.0f);
                state->inv_scale = 448.0f / safe_amax;
                state->amax_bits = 0U;
                state->done_blocks = 0U;
            }
        }
    }
}

// Vectorized INT4 -> FP8 (E4M3) dequantization into contiguous [n_cur, K] stripe.
// 2D coalesced grid: 8 consecutive threads share one 256-element group's scale/offset
// via warp shuffle (eliminates 7/8 of metadata loads and removes per-thread int division
// for Parts == 1). When `precomp` is true, uses static host-precomputed (w_scale, w_inv_scale)
// and writes *out_w_scale from thread (0,0,0) so reduce_int4_stripe_amax is completely skipped.
template <unsigned Parts, unsigned RowsPerBlock = 8U, bool Precomp = false>
__global__ void dequant_int4_to_fp8_stripe_fast(const uint4* __restrict__ codes,
                                                const __half* __restrict__ scales,
                                                const __half* __restrict__ offsets,
                                                uint4* __restrict__ dst_fp8,
                                                const AmaxState* __restrict__ w_state,
                                                float* __restrict__ out_w_scale,
                                                float precomp_scale,
                                                float precomp_inv_scale,
                                                unsigned n_total, unsigned n0, unsigned n_cur,
                                                unsigned k_blocks) {
    if constexpr (Precomp) {
        if (blockIdx.x == 0U && blockIdx.y == 0U && threadIdx.x == 0U && threadIdx.y == 0U) {
            *out_w_scale = precomp_scale;
        }
    }
    const unsigned n_local = blockIdx.y * RowsPerBlock + threadIdx.y;
    const unsigned k_blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (k_blk >= k_blocks || n_local >= n_cur) return;

    const unsigned n = n0 + n_local;
    const float inv_w_scale = Precomp ? precomp_inv_scale : w_state->inv_scale;

    const unsigned panel_blocks = (Parts == 1U) ? k_blocks : (k_blocks / Parts);
    const unsigned p = (Parts == 1U) ? 0U : (k_blk >= panel_blocks ? 1U : 0U);
    const unsigned pk_blk = (Parts == 1U) ? k_blk : (k_blk - p * panel_blocks);
    const std::size_t wi32 = (std::size_t{p} * n_total + n) * panel_blocks + pk_blk;
    const uint4 raw = __ldg(codes + wi32);

    float s = 0.0f, b = 0.0f;
    if ((threadIdx.x & 7U) == 0U) {
        const std::size_t group = wi32 >> 3U;  // 256 / 32 = 8 blocks per group
        s = __half2float(__ldg(scales + group)) * inv_w_scale;
        b = __half2float(__ldg(offsets + group)) * s;
    }
    s = __shfl_sync(0xffffffffU, s, (threadIdx.x & ~7U));
    b = __shfl_sync(0xffffffffU, b, (threadIdx.x & ~7U));

    auto pack8 = [&](unsigned w) -> uint2 {
        __nv_fp8x2_storage_t a0 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaf(float(w & 15U), s, b), fmaf(float((w >> 4U) & 15U), s, b)),
            __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t a1 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaf(float((w >> 8U) & 15U), s, b), fmaf(float((w >> 12U) & 15U), s, b)),
            __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t a2 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaf(float((w >> 16U) & 15U), s, b), fmaf(float((w >> 20U) & 15U), s, b)),
            __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t a3 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaf(float((w >> 24U) & 15U), s, b), fmaf(float((w >> 28U) & 15U), s, b)),
            __NV_SATFINITE, __NV_E4M3);
        return make_uint2(unsigned(a0) | (unsigned(a1) << 16U), unsigned(a2) | (unsigned(a3) << 16U));
    };

    uint2 r0 = pack8(raw.x), r1 = pack8(raw.y), r2 = pack8(raw.z), r3 = pack8(raw.w);
    const std::size_t dst_idx = (std::size_t{n_local} * k_blocks + k_blk) * 2U;
    dst_fp8[dst_idx] = make_uint4(r0.x, r0.y, r1.x, r1.y);
    dst_fp8[dst_idx + 1U] = make_uint4(r2.x, r2.y, r3.x, r3.y);
}

// Legacy 1D launcher retained for standalone tools/benchmarks.
template <unsigned Parts>
__global__ void dequant_int4_to_fp8_stripe(const unsigned* __restrict__ codes,
                                           const __half* __restrict__ scales,
                                           const __half* __restrict__ offsets,
                                           uint4* __restrict__ dst_fp8,
                                           const AmaxState* __restrict__ w_state,
                                           unsigned n_total, unsigned n0, unsigned n_cur,
                                           unsigned k) {
    const unsigned k_blocks = k >> 5U;  // K / 32
    const unsigned total = n_cur * k_blocks;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const unsigned n_local = idx / k_blocks;
    const unsigned k_blk = idx - n_local * k_blocks;
    const unsigned n = n0 + n_local;

    const float inv_w_scale = w_state->inv_scale;

    std::size_t wi32;
    std::size_t group;
    if constexpr (Parts == 1U) {
        wi32 = (std::size_t{n} * k_blocks) + k_blk;
        group = wi32 >> 3U;  // 256 / 32 = 8 blocks per group
    } else {
        const unsigned panel_blocks = k_blocks / Parts;
        const unsigned p = k_blk / panel_blocks;
        const unsigned pk_blk = k_blk - p * panel_blocks;
        wi32 = (std::size_t{p} * n_total + n) * panel_blocks + pk_blk;
        group = wi32 >> 3U;
    }

    const uint4 raw = reinterpret_cast<const uint4*>(codes)[wi32];
    const float s = __half2float(scales[group]) * inv_w_scale;
    const float b = __half2float(offsets[group]) * s;

    auto pack_word = [&](unsigned w) -> unsigned {
        float f0 = fmaf(float(w & 15U), s, b);
        float f1 = fmaf(float((w >> 4U) & 15U), s, b);
        float f2 = fmaf(float((w >> 8U) & 15U), s, b);
        float f3 = fmaf(float((w >> 12U) & 15U), s, b);
        __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3);
        return unsigned(lo) | (unsigned(hi) << 16U);
    };

    auto pack_word_hi = [&](unsigned w) -> unsigned {
        float f4 = fmaf(float((w >> 16U) & 15U), s, b);
        float f5 = fmaf(float((w >> 20U) & 15U), s, b);
        float f6 = fmaf(float((w >> 24U) & 15U), s, b);
        float f7 = fmaf(float((w >> 28U) & 15U), s, b);
        __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f4, f5), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f6, f7), __NV_SATFINITE, __NV_E4M3);
        return unsigned(lo) | (unsigned(hi) << 16U);
    };

    uint4 out0, out1;
    out0.x = pack_word(raw.x);
    out0.y = pack_word_hi(raw.x);
    out0.z = pack_word(raw.y);
    out0.w = pack_word_hi(raw.y);
    out1.x = pack_word(raw.z);
    out1.y = pack_word_hi(raw.z);
    out1.z = pack_word(raw.w);
    out1.w = pack_word_hi(raw.w);

    const std::size_t dst_idx = std::size_t{idx} * 2U;
    dst_fp8[dst_idx] = out0;
    dst_fp8[dst_idx + 1U] = out1;
}

// Reduce max |X| over [rows * k] floats with float4 vectorized loads.
__global__ void reduce_f32_amax(const float4* __restrict__ src, unsigned vec_count,
                                AmaxState* __restrict__ state) {
    __shared__ float smem[8];
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    float local_max = 0.0f;
    for (unsigned i = tid; i < vec_count; i += stride) {
        float4 v = src[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                           fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    local_max = warp_max(local_max);
    if ((threadIdx.x & 31U) == 0U) smem[threadIdx.x >> 5U] = local_max;
    __syncthreads();
    if (threadIdx.x < 8U) {
        float v = (threadIdx.x < (blockDim.x >> 5U)) ? smem[threadIdx.x] : 0.0f;
        for (unsigned d = 4; d > 0; d >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffU, v, d));
        if (threadIdx.x == 0U) {
            atomicMax(&state->amax_bits, __float_as_uint(v));
            __threadfence();
            unsigned finished = atomicAdd(&state->done_blocks, 1U) + 1U;
            if (finished == gridDim.x) {
                float amax = __uint_as_float(state->amax_bits);
                float safe_amax = fmaxf(amax, 1e-12f);
                state->scale = safe_amax * (1.0f / 448.0f);
                state->inv_scale = 448.0f / safe_amax;
                state->amax_bits = 0U;
                state->done_blocks = 0U;
            }
        }
    }
}

// Quantize FP32 activations [rows, k] -> FP8 E4M3 [rows, k], 16 floats -> 1x uint4 (STG.E.128).
__global__ void quantize_f32_to_fp8(const float4* __restrict__ src,
                                    uint4* __restrict__ dst,
                                    const AmaxState* __restrict__ x_state,
                                    unsigned vec16_count) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vec16_count) return;
    const float inv_s = x_state->inv_scale;
    const std::size_t base = std::size_t{idx} * 4U;

    auto conv4 = [&](float4 v) -> unsigned {
        __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(v.x * inv_s, v.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(v.z * inv_s, v.w * inv_s), __NV_SATFINITE, __NV_E4M3);
        return unsigned(lo) | (unsigned(hi) << 16U);
    };

    uint4 out;
    out.x = conv4(src[base + 0U]);
    out.y = conv4(src[base + 1U]);
    out.z = conv4(src[base + 2U]);
    out.w = conv4(src[base + 3U]);
    dst[idx] = out;
}

// Single cuBLASLt FP8 TN plan: D[n_cur, rows] (ld=n_ld) = W^T(n_cur, k) * X(k, rows).
class Fp8LtPlan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t choice{};
    bool ready = false;

public:
    Fp8LtPlan() = default;
    Fp8LtPlan(const Fp8LtPlan&) = delete;
    Fp8LtPlan& operator=(const Fp8LtPlan&) = delete;
    Fp8LtPlan(Fp8LtPlan&& o) noexcept
        : op(o.op), w(o.w), x(o.x), y(o.y), pref(o.pref), choice(o.choice), ready(o.ready) {
        o.op = nullptr; o.w = nullptr; o.x = nullptr; o.y = nullptr; o.pref = nullptr; o.ready = false;
    }
    ~Fp8LtPlan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (op) cublasLtMatmulDescDestroy(op);
    }

    void prepare(cublasLtHandle_t handle, unsigned n_cur, unsigned k, unsigned rows,
                 unsigned n_ld, cudaDataType_t out_type,
                 const float* w_scale_dev, const float* x_scale_dev,
                 std::size_t workspace_bytes, bool fast_accum = false,
                 void* tune_w = nullptr, void* tune_x = nullptr, void* tune_y = nullptr,
                 void* tune_work = nullptr) {
        check_lt(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto set = [&](cublasLtMatmulDescAttributes_t field, auto value) {
            check_lt(cublasLtMatmulDescSetAttribute(op, field, &value, sizeof(value)));
        };
        set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
        set(CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N);
        set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, w_scale_dev);
        set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, x_scale_dev);
        if (fast_accum) {
            std::int8_t fa = 1;
            set(CUBLASLT_MATMUL_DESC_FAST_ACCUM, fa);
        }
        check_lt(cublasLtMatrixLayoutCreate(&w, CUDA_R_8F_E4M3, k, n_cur, k));
        check_lt(cublasLtMatrixLayoutCreate(&x, CUDA_R_8F_E4M3, k, rows, k));
        check_lt(cublasLtMatrixLayoutCreate(&y, out_type, n_cur, rows, n_ld));
        check_lt(cublasLtMatmulPreferenceCreate(&pref));
        check_lt(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)));
        constexpr int kMaxAlgos = 32;
        cublasLtMatmulHeuristicResult_t results[kMaxAlgos]{};
        int found = 0;
        check_lt(cublasLtMatmulAlgoGetHeuristic(handle, op, w, x, y, y, pref, kMaxAlgos, results, &found));
        if (!found) throw std::runtime_error("No FP8 E4M3 TN cuBLASLt algorithm");
        choice = results[0];
        if (found > 1 && tune_w && tune_x && tune_y && tune_work) {
            cudaEvent_t ev0{}, ev1{};
            check_cuda(cudaEventCreate(&ev0));
            check_cuda(cudaEventCreate(&ev1));
            float best_ms = 1e30f;
            const float alpha = 1.0f, beta = 0.0f;
            for (int i = 0; i < found; ++i) {
                if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasStatus_t st = cublasLtMatmul(handle, op, &alpha, tune_w, w, tune_x, x, &beta,
                                                   tune_y, y, tune_y, y, &results[i].algo, tune_work,
                                                   results[i].workspaceSize, nullptr);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                check_cuda(cudaEventRecord(ev0));
                for (int r = 0; r < 3; ++r) {
                    cublasLtMatmul(handle, op, &alpha, tune_w, w, tune_x, x, &beta,
                                   tune_y, y, tune_y, y, &results[i].algo, tune_work,
                                   results[i].workspaceSize, nullptr);
                }
                check_cuda(cudaEventRecord(ev1));
                check_cuda(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, ev0, ev1));
                if (ms < best_ms) {
                    best_ms = ms;
                    choice = results[i];
                }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
        ready = true;
    }

    void run(cublasLtHandle_t handle, const void* w_fp8, const void* x_fp8,
             void* y_out, void* workspace, cudaStream_t stream, float alpha = 1.0f) const {
        const float beta = 0.0f;
        check_lt(cublasLtMatmul(handle, op, &alpha, w_fp8, w, x_fp8, x, &beta,
                                y_out, y, y_out, y, &choice.algo, workspace,
                                choice.workspaceSize, stream));
    }
};

}  // namespace fp8_detail

// Reusable owner for on-the-fly INT4 -> FP8 E4M3 striped cuBLASLt projections.
// Allocates ONE compact scratch arena (single-stream, CUDA-Graph-capture safe):
//   - cuBLASLt workspace (32 MiB)
//   - FP8 weight scratch stripe (default 64 MiB -> fits in Blackwell 128 MiB L2!)
//   - FP8 activation buffer [rows, max_k]
// Supports direct FP32 output (project) and BF16 output (project_bf16) with
// zero separate widen pass.
class FourLtFp8Rows {
public:
    using Shape = std::pair<unsigned, unsigned>;

private:
    struct ShapePlans {
        unsigned n_stripe = 0;
        unsigned n_tail = 0;
        fp8_detail::Fp8LtPlan bf16_main;
        fp8_detail::Fp8LtPlan bf16_tail;
        fp8_detail::Fp8LtPlan f32_main;
        fp8_detail::Fp8LtPlan f32_tail;
    };

    struct StripeScale {
        float scale;
        float inv_scale;
    };

    cublasLtHandle_t handle{};
    std::map<Shape, ShapePlans> plans;
    std::map<const void*, std::vector<StripeScale>> precomp_w_scales;
    unsigned rows = 0;
    std::size_t stripe_budget = 48ULL << 20;
    static constexpr std::size_t workspace_budget = 32ULL << 20;

    void* arena = nullptr;
    void* workspace = nullptr;
    uint4* w_fp8 = nullptr;
    uint4* x_fp8 = nullptr;
    fp8_detail::AmaxState* w_state = nullptr;
    fp8_detail::AmaxState* x_state = nullptr;
    const float* last_x_ptr = nullptr;
    unsigned last_x_k = 0;

    static unsigned choose_stripe_n(unsigned n, unsigned k, std::size_t budget) {
        std::size_t total_bytes = std::size_t{n} * k;
        if (total_bytes <= budget) return n;
        constexpr unsigned kAlign = 256U;
        const unsigned align = (n % kAlign == 0U) ? kAlign : 128U;
        unsigned max_n = static_cast<unsigned>(budget / k);
        max_n = (max_n / align) * align;
        if (max_n < align) max_n = std::min(n, 128U);
        unsigned num_stripes = (n + max_n - 1U) / max_n;
        unsigned even_n = (n + num_stripes - 1U) / num_stripes;
        even_n = ((even_n + align - 1U) / align) * align;
        if (std::size_t{even_n} * k <= budget && even_n <= n) return even_n;
        return std::min(n, max_n);
    }

    template <bool OutF32>
    bool project_impl(const unsigned* codes, const __half* scales, const __half* offsets,
                      const float* input, void* out_ptr,
                      unsigned n, unsigned k, unsigned count, unsigned parts,
                      cudaStream_t stream, float alpha, bool reuse) {
        if (count != rows || (parts != 1U && parts != 2U) || (k % (256U * parts)) != 0U)
            return false;
        auto it = plans.find({n, k});
        if (it == plans.end()) return false;
        const auto& sp = it->second;

        // 1. Quantize activation X [rows, k] -> FP8 E4M3 once for all stripes
        //    (and skip completely when sharing input with the previous projection).
        if (!(reuse && last_x_ptr == input && last_x_k == k)) {
            const unsigned x_vec4 = (rows * k) >> 2U;
            const unsigned x_red_blocks = std::min(256U, (x_vec4 + 255U) / 256U);
            fp8_detail::reduce_f32_amax<<<x_red_blocks, 256, 0, stream>>>(
                reinterpret_cast<const float4*>(input), x_vec4, x_state);
            const unsigned x_vec16 = (rows * k) >> 4U;
            fp8_detail::quantize_f32_to_fp8<<<(x_vec16 + 255U) / 256U, 256, 0, stream>>>(
                reinterpret_cast<const float4*>(input), x_fp8, x_state, x_vec16);
            last_x_ptr = input;
            last_x_k = k;
        }

        // 2. Loop over L2-resident N stripes: (precomp or dynamic amax) -> INT4->FP8 dequant -> cuBLASLt FP8 GEMM.
        const unsigned k_blocks = k >> 5U;
        const unsigned k_groups_per_panel = (k / parts) / 256U;
        auto pre_it = precomp_w_scales.find(codes);
        const std::vector<StripeScale>* pre_vec = (pre_it != precomp_w_scales.end()) ? &pre_it->second : nullptr;

        unsigned stripe_idx = 0U;
        for (unsigned n0 = 0U; n0 < n; n0 += sp.n_stripe, ++stripe_idx) {
            const unsigned n_cur = std::min(sp.n_stripe, n - n0);
            dim3 deq_blk(32U, 8U);
            dim3 deq_grd((k_blocks + 31U) / 32U, (n_cur + 7U) / 8U);

            if (pre_vec && stripe_idx < pre_vec->size()) {
                const auto& sc = (*pre_vec)[stripe_idx];
                if (parts == 1U) {
                    fp8_detail::dequant_int4_to_fp8_stripe_fast<1U, 8U, true><<<deq_grd, deq_blk, 0, stream>>>(
                        reinterpret_cast<const uint4*>(codes), scales, offsets, w_fp8,
                        nullptr, &w_state->scale, sc.scale, sc.inv_scale, n, n0, n_cur, k_blocks);
                } else {
                    fp8_detail::dequant_int4_to_fp8_stripe_fast<2U, 8U, true><<<deq_grd, deq_blk, 0, stream>>>(
                        reinterpret_cast<const uint4*>(codes), scales, offsets, w_fp8,
                        nullptr, &w_state->scale, sc.scale, sc.inv_scale, n, n0, n_cur, k_blocks);
                }
            } else {
                const unsigned total_groups = parts * n_cur * k_groups_per_panel;
                const unsigned w_red_blocks = std::min(256U, (total_groups + 255U) / 256U);
                fp8_detail::reduce_int4_stripe_amax<<<w_red_blocks, 256, 0, stream>>>(
                    scales, offsets, n, n0, n_cur, k_groups_per_panel, parts, w_state);
                if (parts == 1U) {
                    fp8_detail::dequant_int4_to_fp8_stripe_fast<1U, 8U, false><<<deq_grd, deq_blk, 0, stream>>>(
                        reinterpret_cast<const uint4*>(codes), scales, offsets, w_fp8,
                        w_state, nullptr, 0.0f, 0.0f, n, n0, n_cur, k_blocks);
                } else {
                    fp8_detail::dequant_int4_to_fp8_stripe_fast<2U, 8U, false><<<deq_grd, deq_blk, 0, stream>>>(
                        reinterpret_cast<const uint4*>(codes), scales, offsets, w_fp8,
                        w_state, nullptr, 0.0f, 0.0f, n, n0, n_cur, k_blocks);
                }
            }

            if constexpr (OutF32) {
                const auto& plan = (n_cur == sp.n_stripe) ? sp.f32_main : sp.f32_tail;
                plan.run(handle, w_fp8, x_fp8, static_cast<float*>(out_ptr) + n0,
                         workspace, stream, alpha);
            } else {
                const auto& plan = (n_cur == sp.n_stripe) ? sp.bf16_main : sp.bf16_tail;
                plan.run(handle, w_fp8, x_fp8, static_cast<__nv_bfloat16*>(out_ptr) + n0,
                         workspace, stream, alpha);
            }
        }
        return true;
    }

public:
    FourLtFp8Rows(const FourLtFp8Rows&) = delete;
    FourLtFp8Rows& operator=(const FourLtFp8Rows&) = delete;

    FourLtFp8Rows(unsigned count, std::initializer_list<Shape> shapes,
                  std::size_t stripe_bytes = 48ULL << 20, bool fast_accum = false,
                  bool autotune = true)
        : rows(count), stripe_budget(stripe_bytes) {
        if (!rows || rows % 16U)
            throw std::invalid_argument("FourLtFp8Rows: rows must be a non-zero multiple of 16");
        std::size_t max_w_bytes = 0;
        std::size_t max_x_bytes = 0;
        std::size_t max_y_elems = 0;
        for (auto [n, k] : shapes) {
            if (!n || !k || (n % 128U) || (k % 256U))
                throw std::invalid_argument("FourLtFp8Rows: N%128==0 and K%256==0 required");
            unsigned ns = choose_stripe_n(n, k, stripe_budget);
            max_w_bytes = std::max(max_w_bytes, std::size_t{ns} * k);
            max_x_bytes = std::max(max_x_bytes, std::size_t{rows} * k);
            max_y_elems = std::max(max_y_elems, std::size_t{rows} * n);
        }
        auto align256 = [](std::size_t b) { return (b + 255ULL) & ~255ULL; };
        const std::size_t off_w = align256(workspace_budget);
        const std::size_t off_x = off_w + align256(max_w_bytes);
        const std::size_t off_st = off_x + align256(max_x_bytes);
        const std::size_t total_bytes = off_st + align256(2U * sizeof(fp8_detail::AmaxState));

        fp8_detail::check_cuda(cudaMalloc(&arena, total_bytes));
        auto* base = static_cast<std::uint8_t*>(arena);
        workspace = base;
        w_fp8 = reinterpret_cast<uint4*>(base + off_w);
        x_fp8 = reinterpret_cast<uint4*>(base + off_x);
        w_state = reinterpret_cast<fp8_detail::AmaxState*>(base + off_st);
        x_state = w_state + 1;
        fp8_detail::check_cuda(cudaMemset(w_state, 0, 2U * sizeof(fp8_detail::AmaxState)));

        void* tune_y_buf = nullptr;
        if (autotune) {
            fp8_detail::check_cuda(cudaMalloc(&tune_y_buf, max_y_elems * sizeof(float)));
        }

        try {
            fp8_detail::check_lt(cublasLtCreate(&handle));
            void* tw = autotune ? static_cast<void*>(w_fp8) : nullptr;
            void* tx = autotune ? static_cast<void*>(x_fp8) : nullptr;
            void* ty = autotune ? tune_y_buf : nullptr;
            void* twork = autotune ? workspace : nullptr;
            for (auto shape : shapes) {
                auto [n, k] = shape;
                ShapePlans sp;
                sp.n_stripe = choose_stripe_n(n, k, stripe_budget);
                sp.n_tail = n % sp.n_stripe;
                sp.bf16_main.prepare(handle, sp.n_stripe, k, rows, n, CUDA_R_16BF,
                                     &w_state->scale, &x_state->scale, workspace_budget,
                                     fast_accum, tw, tx, ty, twork);
                sp.f32_main.prepare(handle, sp.n_stripe, k, rows, n, CUDA_R_32F,
                                    &w_state->scale, &x_state->scale, workspace_budget,
                                    fast_accum, tw, tx, ty, twork);
                if (sp.n_tail > 0U) {
                    sp.bf16_tail.prepare(handle, sp.n_tail, k, rows, n, CUDA_R_16BF,
                                         &w_state->scale, &x_state->scale, workspace_budget,
                                         fast_accum, tw, tx, ty, twork);
                    sp.f32_tail.prepare(handle, sp.n_tail, k, rows, n, CUDA_R_32F,
                                        &w_state->scale, &x_state->scale, workspace_budget,
                                        fast_accum, tw, tx, ty, twork);
                }
                plans.emplace(shape, std::move(sp));
            }
        } catch (...) {
            if (tune_y_buf) cudaFree(tune_y_buf);
            if (handle) cublasLtDestroy(handle);
            cudaFree(arena);
            throw;
        }
        if (tune_y_buf) cudaFree(tune_y_buf);
    }

    ~FourLtFp8Rows() {
        plans.clear();
        if (handle) cublasLtDestroy(handle);
        if (arena) cudaFree(arena);
    }

    // Precompute static per-stripe (scale, inv_scale) for an immutable INT4 weight matrix
    // so runtime prefill skips reduce_int4_stripe_amax and its __threadfence() barrier.
    void prepare_weight_scales(const void* codes, const __half* scales, const __half* offsets,
                               unsigned n, unsigned k, unsigned parts, cudaStream_t stream) {
        auto it = plans.find({n, k});
        if (it == plans.end()) return;
        const auto& sp = it->second;
        const unsigned k_groups_per_panel = (k / parts) / 256U;
        std::vector<StripeScale> out;
        for (unsigned n0 = 0U; n0 < n; n0 += sp.n_stripe) {
            const unsigned n_cur = std::min(sp.n_stripe, n - n0);
            const unsigned total_groups = parts * n_cur * k_groups_per_panel;
            const unsigned w_red_blocks = std::min(256U, (total_groups + 255U) / 256U);
            fp8_detail::reduce_int4_stripe_amax<<<w_red_blocks, 256, 0, stream>>>(
                scales, offsets, n, n0, n_cur, k_groups_per_panel, parts, w_state);
            fp8_detail::AmaxState host_st{};
            fp8_detail::check_cuda(cudaMemcpyAsync(&host_st, w_state, sizeof(host_st),
                                                   cudaMemcpyDeviceToHost, stream));
            fp8_detail::check_cuda(cudaStreamSynchronize(stream));
            out.push_back(StripeScale{host_st.scale, host_st.inv_scale});
        }
        precomp_w_scales[codes] = std::move(out);
    }

    std::size_t stripe_bytes_for(unsigned n, unsigned k) const {
        auto it = plans.find({n, k});
        return it == plans.end() ? 0 : std::size_t{it->second.n_stripe} * k;
    }

    // Projection directly into BF16 output [rows, n].
    bool project_bf16(const unsigned* codes, const __half* scales, const __half* offsets,
                      const float* input, __nv_bfloat16* out_bf16,
                      unsigned n, unsigned k, unsigned count, unsigned parts,
                      cudaStream_t stream, float alpha = 1.0f, bool reuse = false) {
        return project_impl<false>(codes, scales, offsets, input, out_bf16,
                                   n, k, count, parts, stream, alpha, reuse);
    }

    // Drop-in float* output path: direct FP8xFP8 -> FP32 epilogue (zero widen kernel!).
    bool project(const unsigned* codes, const __half* scales, const __half* offsets,
                 const float* input, float* out,
                 unsigned n, unsigned k, unsigned count, unsigned parts,
                 cudaStream_t stream, float alpha = 1.0f, bool reuse = false) {
        return project_impl<true>(codes, scales, offsets, input, out,
                                  n, k, count, parts, stream, alpha, reuse);
    }
};

namespace fp8_soa_detail {

// Reduce max |W| over a stripe's signed SoA group scales:
//   IU4_G64_SOA: q in [-8, 7]   => max_q = 8.0f,   GroupSize = 64
//   Q8_0_SOA:    q in [-127,127]=> max_q = 127.0f, GroupSize = 32
template <unsigned GroupSize>
__global__ void reduce_soa_stripe_amax(const __half* __restrict__ scales,
                                       unsigned n0, unsigned n_cur,
                                       unsigned k_groups, float max_q,
                                       fp8_detail::AmaxState* __restrict__ state) {
    __shared__ float smem[8];
    const unsigned total_groups = n_cur * k_groups;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    float local_max = 0.0f;
    const std::size_t base = std::size_t{n0} * k_groups;

    for (unsigned idx = tid; idx < total_groups; idx += stride) {
        float s = fabsf(__half2float(scales[base + idx]));
        local_max = fmaxf(local_max, s * max_q);
    }

    local_max = fp8_detail::warp_max(local_max);
    if ((threadIdx.x & 31U) == 0U) smem[threadIdx.x >> 5U] = local_max;
    __syncthreads();

    if (threadIdx.x < 8U) {
        float v = (threadIdx.x < (blockDim.x >> 5U)) ? smem[threadIdx.x] : 0.0f;
        for (unsigned d = 4; d > 0; d >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xffU, v, d));
        if (threadIdx.x == 0U) {
            atomicMax(&state->amax_bits, __float_as_uint(v));
            __threadfence();
            unsigned finished = atomicAdd(&state->done_blocks, 1U) + 1U;
            if (finished == gridDim.x) {
                float amax = __uint_as_float(state->amax_bits);
                float safe_amax = fmaxf(amax, 1e-12f);
                state->scale = safe_amax * (1.0f / 448.0f);
                state->inv_scale = 448.0f / safe_amax;
                state->amax_bits = 0U;
                state->done_blocks = 0U;
            }
        }
    }
}

// Signed IU4_G64_SOA -> FP8 (E4M3) contiguous [n_cur, K] stripe.
// 4 consecutive threads share one 64-weight group's fp16 scale via warp shuffle.
// Each thread reads uint2 (8 bytes = 16 nibbles) and writes uint4 (16 FP8 bytes) coalesced.
template <unsigned RowsPerBlock = 8U, bool Precomp = true>
__global__ void dequant_iu4_g64_soa_to_fp8_stripe(const uint2* __restrict__ packed,
                                                  const __half* __restrict__ scales,
                                                  uint4* __restrict__ dst_fp8,
                                                  const fp8_detail::AmaxState* __restrict__ w_state,
                                                  float* __restrict__ out_w_scale,
                                                  float precomp_scale,
                                                  float precomp_inv_scale,
                                                  unsigned n0, unsigned n_cur,
                                                  unsigned k_vec16) {
    if constexpr (Precomp) {
        if (blockIdx.x == 0U && blockIdx.y == 0U && threadIdx.x == 0U && threadIdx.y == 0U) {
            *out_w_scale = precomp_scale;
        }
    }
    const unsigned n_local = blockIdx.y * RowsPerBlock + threadIdx.y;
    const unsigned kv = blockIdx.x * blockDim.x + threadIdx.x;
    if (kv >= k_vec16 || n_local >= n_cur) return;

    const unsigned n = n0 + n_local;
    const float inv_w_scale = Precomp ? precomp_inv_scale : w_state->inv_scale;
    const std::size_t wi16 = std::size_t{n} * k_vec16 + kv;
    const uint2 raw = __ldg(packed + wi16);

    float s = 0.0f;
    if ((threadIdx.x & 3U) == 0U) {
        const std::size_t group = wi16 >> 2U;  // 64 / 16 = 4 threads per group
        s = __half2float(__ldg(scales + group)) * inv_w_scale;
    }
    s = __shfl_sync(0xffffffffU, s, (threadIdx.x & ~3U));
    const float b = -8.0f * s;

    auto pack8 = [&](unsigned w) -> uint2 {
        const unsigned u = w ^ 0x88888888U;
        const float f0 = float(u & 15U);
        const float f1 = float((u >> 4U) & 15U);
        const float f2 = float((u >> 8U) & 15U);
        const float f3 = float((u >> 12U) & 15U);
        const float f4 = float((u >> 16U) & 15U);
        const float f5 = float((u >> 20U) & 15U);
        const float f6 = float((u >> 24U) & 15U);
        const float f7 = float((u >> 28U) & 15U);
        __nv_fp8x2_storage_t a0 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaf(f0, s, b), fmaf(f1, s, b)), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t a1 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaf(f2, s, b), fmaf(f3, s, b)), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t a2 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaf(f4, s, b), fmaf(f5, s, b)), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t a3 = __nv_cvt_float2_to_fp8x2(
            make_float2(fmaf(f6, s, b), fmaf(f7, s, b)), __NV_SATFINITE, __NV_E4M3);
        return make_uint2(unsigned(a0) | (unsigned(a1) << 16U),
                          unsigned(a2) | (unsigned(a3) << 16U));
    };

    const uint2 r0 = pack8(raw.x);
    const uint2 r1 = pack8(raw.y);
    dst_fp8[std::size_t{n_local} * k_vec16 + kv] = make_uint4(r0.x, r0.y, r1.x, r1.y);
}

// Signed Q8_0_SOA -> FP8 (E4M3) contiguous [n_cur, K] stripe.
// 2 consecutive threads share one 32-weight block's fp16 scale via warp shuffle.
// Each thread reads uint4 (16 int8 codes) and writes uint4 (16 FP8 bytes) coalesced.
template <unsigned RowsPerBlock = 8U, bool Precomp = true>
__global__ void dequant_q8_0_soa_to_fp8_stripe(const uint4* __restrict__ codes,
                                               const __half* __restrict__ scales,
                                               uint4* __restrict__ dst_fp8,
                                               const fp8_detail::AmaxState* __restrict__ w_state,
                                               float* __restrict__ out_w_scale,
                                               float precomp_scale,
                                               float precomp_inv_scale,
                                               unsigned n0, unsigned n_cur,
                                               unsigned k_vec16) {
    if constexpr (Precomp) {
        if (blockIdx.x == 0U && blockIdx.y == 0U && threadIdx.x == 0U && threadIdx.y == 0U) {
            *out_w_scale = precomp_scale;
        }
    }
    const unsigned n_local = blockIdx.y * RowsPerBlock + threadIdx.y;
    const unsigned kv = blockIdx.x * blockDim.x + threadIdx.x;
    if (kv >= k_vec16 || n_local >= n_cur) return;

    const unsigned n = n0 + n_local;
    const float inv_w_scale = Precomp ? precomp_inv_scale : w_state->inv_scale;
    const std::size_t wi16 = std::size_t{n} * k_vec16 + kv;
    const uint4 raw = __ldg(codes + wi16);

    float s = 0.0f;
    if ((threadIdx.x & 1U) == 0U) {
        const std::size_t group = wi16 >> 1U;  // 32 / 16 = 2 threads per block
        s = __half2float(__ldg(scales + group)) * inv_w_scale;
    }
    s = __shfl_sync(0xffffffffU, s, (threadIdx.x & ~1U));

    auto pack4 = [&](unsigned w) -> unsigned {
        float f0 = float(static_cast<std::int8_t>(w)) * s;
        float f1 = float(static_cast<std::int8_t>(w >> 8U)) * s;
        float f2 = float(static_cast<std::int8_t>(w >> 16U)) * s;
        float f3 = float(static_cast<std::int8_t>(w >> 24U)) * s;
        __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3);
        return unsigned(lo) | (unsigned(hi) << 16U);
    };

    dst_fp8[std::size_t{n_local} * k_vec16 + kv] =
        make_uint4(pack4(raw.x), pack4(raw.y), pack4(raw.z), pack4(raw.w));
}

}  // namespace fp8_soa_detail

// Reusable owner for on-the-fly IU4_G64_SOA / Q8_0_SOA -> FP8 E4M3 striped cuBLASLt projections.
// Shares fp8_detail::{Fp8LtPlan, AmaxState, reduce_f32_amax, quantize_f32_to_fp8} with FourLtFp8Rows.
class FourLtFp8Soa {
public:
    using Shape = std::pair<unsigned, unsigned>;

private:
    struct ShapePlans {
        unsigned n_stripe = 0;
        unsigned n_tail = 0;
        fp8_detail::Fp8LtPlan f32_main;
        fp8_detail::Fp8LtPlan f32_tail;
    };

    struct StripeScale {
        float scale;
        float inv_scale;
    };

    cublasLtHandle_t handle{};
    std::map<Shape, ShapePlans> plans;
    std::map<const void*, std::vector<StripeScale>> precomp_w_scales;
    unsigned rows = 0;
    unsigned max_k = 0;
    std::size_t stripe_budget = 48ULL << 20;
    static constexpr std::size_t workspace_budget = 32ULL << 20;
    bool fast_accum = false;
    bool autotune = true;

    void* arena = nullptr;
    void* workspace = nullptr;
    uint4* w_fp8 = nullptr;
    uint4* x_fp8 = nullptr;
    fp8_detail::AmaxState* w_state = nullptr;
    fp8_detail::AmaxState* x_state = nullptr;
    const float* last_x_ptr = nullptr;
    unsigned last_x_k = 0;

    static unsigned choose_stripe_n(unsigned n, unsigned k, std::size_t budget) {
        std::size_t total_bytes = std::size_t{n} * k;
        if (total_bytes <= budget) return n;
        constexpr unsigned kAlign = 256U;
        const unsigned align = (n % kAlign == 0U) ? kAlign : 128U;
        unsigned max_n = static_cast<unsigned>(budget / k);
        max_n = (max_n / align) * align;
        if (max_n < align) max_n = std::min(n, 128U);
        unsigned num_stripes = (n + max_n - 1U) / max_n;
        unsigned even_n = (n + num_stripes - 1U) / num_stripes;
        even_n = ((even_n + align - 1U) / align) * align;
        if (std::size_t{even_n} * k <= budget && even_n <= n) return even_n;
        return std::min(n, max_n);
    }

    void ensure_x_quant(const float* input, unsigned k, cudaStream_t stream, bool reuse) {
        if (reuse && last_x_ptr == input && last_x_k == k) return;
        const unsigned x_vec4 = (rows * k) >> 2U;
        const unsigned x_red_blocks = std::min(256U, (x_vec4 + 255U) / 256U);
        fp8_detail::reduce_f32_amax<<<x_red_blocks, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(input), x_vec4, x_state);
        const unsigned x_vec16 = (rows * k) >> 4U;
        fp8_detail::quantize_f32_to_fp8<<<(x_vec16 + 255U) / 256U, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(input), x_fp8, x_state, x_vec16);
        last_x_ptr = input;
        last_x_k = k;
    }

    template <unsigned GroupSize>
    const std::vector<StripeScale>* get_or_precomp_scales(const void* codes, const __half* scales,
                                                          unsigned n, unsigned k,
                                                          const ShapePlans& sp,
                                                          cudaStream_t stream) {
        auto it = precomp_w_scales.find(codes);
        if (it != precomp_w_scales.end()) return &it->second;
        const unsigned k_groups = k / GroupSize;
        const float max_q = (GroupSize == 64U) ? 8.0f : 127.0f;
        std::vector<StripeScale> out;
        for (unsigned n0 = 0U; n0 < n; n0 += sp.n_stripe) {
            const unsigned n_cur = std::min(sp.n_stripe, n - n0);
            const unsigned total_groups = n_cur * k_groups;
            const unsigned w_red_blocks = std::min(256U, (total_groups + 255U) / 256U);
            fp8_soa_detail::reduce_soa_stripe_amax<GroupSize><<<w_red_blocks, 256, 0, stream>>>(
                scales, n0, n_cur, k_groups, max_q, w_state);
            fp8_detail::AmaxState host_st{};
            fp8_detail::check_cuda(cudaMemcpyAsync(&host_st, w_state, sizeof(host_st),
                                                   cudaMemcpyDeviceToHost, stream));
            fp8_detail::check_cuda(cudaStreamSynchronize(stream));
            out.push_back(StripeScale{host_st.scale, host_st.inv_scale});
        }
        auto [ins, _] = precomp_w_scales.emplace(codes, std::move(out));
        return &ins->second;
    }

    const ShapePlans& get_or_prepare_shape(unsigned n, unsigned k) {
        auto it = plans.find({n, k});
        if (it != plans.end()) return it->second;
        ShapePlans sp;
        sp.n_stripe = choose_stripe_n(n, k, stripe_budget);
        sp.n_tail = n % sp.n_stripe;
        void* tune_y_buf = nullptr;
        if (autotune) {
            fp8_detail::check_cuda(cudaMalloc(&tune_y_buf, std::size_t{rows} * n * sizeof(float)));
        }
        void* tw = autotune ? static_cast<void*>(w_fp8) : nullptr;
        void* tx = autotune ? static_cast<void*>(x_fp8) : nullptr;
        void* twork = autotune ? workspace : nullptr;
        try {
            sp.f32_main.prepare(handle, sp.n_stripe, k, rows, n, CUDA_R_32F,
                                &w_state->scale, &x_state->scale, workspace_budget,
                                fast_accum, tw, tx, tune_y_buf, twork);
            if (sp.n_tail > 0U) {
                sp.f32_tail.prepare(handle, sp.n_tail, k, rows, n, CUDA_R_32F,
                                    &w_state->scale, &x_state->scale, workspace_budget,
                                    fast_accum, tw, tx, tune_y_buf, twork);
            }
        } catch (...) {
            if (tune_y_buf) cudaFree(tune_y_buf);
            throw;
        }
        if (tune_y_buf) cudaFree(tune_y_buf);
        auto [ins, _] = plans.emplace(Shape{n, k}, std::move(sp));
        return ins->second;
    }

public:
    FourLtFp8Soa(const FourLtFp8Soa&) = delete;
    FourLtFp8Soa& operator=(const FourLtFp8Soa&) = delete;

    FourLtFp8Soa(unsigned count, unsigned max_k_dim, std::size_t stripe_bytes = 48ULL << 20,
                 bool fast_accum_ = false, bool autotune_ = true)
        : rows(count), max_k(max_k_dim), stripe_budget(stripe_bytes),
          fast_accum(fast_accum_), autotune(autotune_) {
        if (!rows || rows % 16U)
            throw std::invalid_argument("FourLtFp8Soa: rows must be a non-zero multiple of 16");
        auto align256 = [](std::size_t b) { return (b + 255ULL) & ~255ULL; };
        const std::size_t off_w = align256(workspace_budget);
        const std::size_t off_x = off_w + align256(stripe_budget);
        const std::size_t off_st = off_x + align256(std::size_t{rows} * max_k);
        const std::size_t total_bytes = off_st + align256(2U * sizeof(fp8_detail::AmaxState));

        fp8_detail::check_cuda(cudaMalloc(&arena, total_bytes));
        auto* base = static_cast<std::uint8_t*>(arena);
        workspace = base;
        w_fp8 = reinterpret_cast<uint4*>(base + off_w);
        x_fp8 = reinterpret_cast<uint4*>(base + off_x);
        w_state = reinterpret_cast<fp8_detail::AmaxState*>(base + off_st);
        x_state = w_state + 1;
        fp8_detail::check_cuda(cudaMemset(w_state, 0, 2U * sizeof(fp8_detail::AmaxState)));
        fp8_detail::check_lt(cublasLtCreate(&handle));
    }

    ~FourLtFp8Soa() {
        plans.clear();
        if (handle) cublasLtDestroy(handle);
        if (arena) cudaFree(arena);
    }

    unsigned num_rows() const { return rows; }
    unsigned max_k_dim() const { return max_k; }
    void invalidate_x_cache() { last_x_ptr = nullptr; last_x_k = 0; }

    void warmup_iu4(const void* packed_codes, const __half* scales,
                    unsigned n, unsigned k, cudaStream_t stream) {
        if ((n % 128U) != 0U || (k % 256U) != 0U || k > max_k) return;
        const auto& sp = get_or_prepare_shape(n, k);
        (void)get_or_precomp_scales<64U>(packed_codes, scales, n, k, sp, stream);
    }
    void warmup_q8(const void* codes, const __half* scales,
                   unsigned n, unsigned k, cudaStream_t stream) {
        if ((n % 128U) != 0U || (k % 256U) != 0U || k > max_k) return;
        const auto& sp = get_or_prepare_shape(n, k);
        (void)get_or_precomp_scales<32U>(codes, scales, n, k, sp, stream);
    }

    bool project_iu4(const void* packed_codes, const __half* scales,
                     const float* input, float* out_f32,
                     unsigned n, unsigned k, unsigned count,
                     cudaStream_t stream, bool reuse = false) {
        if (count != rows || k > max_k || (n % 128U) != 0U || (k % 256U) != 0U)
            return false;
        const auto& sp = get_or_prepare_shape(n, k);
        const auto* pre_vec = get_or_precomp_scales<64U>(packed_codes, scales, n, k, sp, stream);
        ensure_x_quant(input, k, stream, reuse);

        const unsigned k_vec16 = k >> 4U;
        unsigned stripe_idx = 0U;
        for (unsigned n0 = 0U; n0 < n; n0 += sp.n_stripe, ++stripe_idx) {
            const unsigned n_cur = std::min(sp.n_stripe, n - n0);
            const auto& sc = (*pre_vec)[stripe_idx];
            dim3 deq_blk(32U, 8U);
            dim3 deq_grd((k_vec16 + 31U) / 32U, (n_cur + 7U) / 8U);
            fp8_soa_detail::dequant_iu4_g64_soa_to_fp8_stripe<8U, true><<<deq_grd, deq_blk, 0, stream>>>(
                reinterpret_cast<const uint2*>(packed_codes), scales, w_fp8,
                nullptr, &w_state->scale, sc.scale, sc.inv_scale, n0, n_cur, k_vec16);
            const auto& plan = (n_cur == sp.n_stripe) ? sp.f32_main : sp.f32_tail;
            plan.run(handle, w_fp8, x_fp8, out_f32 + n0, workspace, stream, 1.0f);
        }
        return true;
    }

    bool project_q8(const void* codes, const __half* scales,
                    const float* input, float* out_f32,
                    unsigned n, unsigned k, unsigned count,
                    cudaStream_t stream, bool reuse = false) {
        if (count != rows || k > max_k || (n % 128U) != 0U || (k % 256U) != 0U)
            return false;
        const auto& sp = get_or_prepare_shape(n, k);
        const auto* pre_vec = get_or_precomp_scales<32U>(codes, scales, n, k, sp, stream);
        ensure_x_quant(input, k, stream, reuse);

        const unsigned k_vec16 = k >> 4U;
        unsigned stripe_idx = 0U;
        for (unsigned n0 = 0U; n0 < n; n0 += sp.n_stripe, ++stripe_idx) {
            const unsigned n_cur = std::min(sp.n_stripe, n - n0);
            const auto& sc = (*pre_vec)[stripe_idx];
            dim3 deq_blk(32U, 8U);
            dim3 deq_grd((k_vec16 + 31U) / 32U, (n_cur + 7U) / 8U);
            fp8_soa_detail::dequant_q8_0_soa_to_fp8_stripe<8U, true><<<deq_grd, deq_blk, 0, stream>>>(
                reinterpret_cast<const uint4*>(codes), scales, w_fp8,
                nullptr, &w_state->scale, sc.scale, sc.inv_scale, n0, n_cur, k_vec16);
            const auto& plan = (n_cur == sp.n_stripe) ? sp.f32_main : sp.f32_tail;
            plan.run(handle, w_fp8, x_fp8, out_f32 + n0, workspace, stream, 1.0f);
        }
        return true;
    }
};

}  // namespace strix::cuda::core::nvfp4::sm120
