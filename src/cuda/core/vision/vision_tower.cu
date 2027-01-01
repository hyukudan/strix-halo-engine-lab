// Shared CUDA core: FP32 kernels of the vision tower (see vision_tower.hpp).
#include "vision_tower.hpp"
#ifdef STRIX_CUDA_HAS_SHARED_FLASH
#include "strix/cuda_core/attention.hpp"
#include "strix/env_flags.hpp"
#endif
#include "../norms/row_math.cuh"

#include <cmath>
#include <cuda_bf16.h>
#include <stdexcept>
#include <algorithm>
#include <cstdint>

namespace strix::cuda_core::vision {
namespace {

constexpr unsigned kBm = 64, kBn = 64, kBk = 16, kPad = 2;  // 16 K indices x two adjacent rows fill 32 banks

// 64 x 64 x 16 tile, 256 threads, 4 x 4 outputs per thread, fixed ascending k order.
template<class Weight>
__global__ __launch_bounds__(256) void gemm_nt_kernel(const float* __restrict__ x, const Weight* __restrict__ w, const float* __restrict__ bias,
                                                      float* __restrict__ y, unsigned m, unsigned n, unsigned k, unsigned ldy, bool accumulate) {
    __shared__ float As[kBk][kBm + kPad];
    __shared__ float Bs[kBk][kBn + kPad];
    const unsigned tid = threadIdx.x, tx = tid % 16U, ty = tid / 16U;
    const std::size_t row0 = static_cast<std::size_t>(blockIdx.y) * kBm, col0 = static_cast<std::size_t>(blockIdx.x) * kBn;
    float acc[4][4] = {};
    for (unsigned k0 = 0; k0 < k; k0 += kBk) {
        for (unsigned i = 0; i < 4U; ++i) {
            const unsigned e = tid + i * 256U, r = e / kBk, kk = e % kBk;
            const std::size_t gr = row0 + r, gc = col0 + r;
            As[kk][r] = gr < m && k0 + kk < k ? x[gr * k + k0 + kk] : 0.0F;
            Bs[kk][r] = gc < n && k0 + kk < k ? float(w[gc * k + k0 + kk]) : 0.0F;
        }
        __syncthreads();
#pragma unroll
        for (unsigned kk = 0; kk < kBk; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) {
                a[i] = As[kk][ty + 16U * i];
                b[i] = Bs[kk][tx + 16U * i];
            }
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i)
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (unsigned i = 0; i < 4U; ++i)
        for (unsigned j = 0; j < 4U; ++j) {
            const std::size_t r = row0 + ty + 16U * i, c = col0 + tx + 16U * j;
            if (r >= m || c >= n) continue;
            const float v = acc[i][j] + (bias ? bias[c] : 0.0F);
            float* dst = &y[r * ldy + c];
            *dst = accumulate ? *dst + v : v;
        }
}

__device__ float block_sum(float v, float* sh) {
    for (unsigned o = 16; o; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFU, v, o);
    if ((threadIdx.x & 31U) == 0) sh[threadIdx.x >> 5U] = v;
    __syncthreads();
    float t = 0.0F;
    for (unsigned i = 0; i < blockDim.x / 32U; ++i) t += sh[i];
    __syncthreads();
    return t;
}

__device__ float block_max(float v, float* sh) {
    for (unsigned o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, o));
    if ((threadIdx.x & 31U) == 0) sh[threadIdx.x >> 5U] = v;
    __syncthreads();
    float t = __int_as_float(0xff800000);
    for (unsigned i = 0; i < blockDim.x / 32U; ++i) t = fmaxf(t, sh[i]);
    __syncthreads();
    return t;
}

// One block per row; two passes over the row (mean, then centred square sum); each thread rewrites only what it read.
__global__ __launch_bounds__(256) void norm_kernel(const float* x, float* y, unsigned width, const float* w, const float* b, float eps, unsigned kind) {
    __shared__ float sh[8];
    const float* xr = x + static_cast<std::size_t>(blockIdx.x) * width;
    float* yr = y + static_cast<std::size_t>(blockIdx.x) * width;
    float mean = 0.0F;
    if (kind == 0U) {
        float s = 0.0F;
        for (unsigned i = threadIdx.x; i < width; i += blockDim.x) s += xr[i];
        mean = block_sum(s, sh) / static_cast<float>(width);
    }
    float q = 0.0F;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        const float d = xr[i] - mean;
        q += d * d;
    }
    const float inv = 1.0F / sqrtf(block_sum(q, sh) / static_cast<float>(width) + eps);
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + (b ? b[i] : 0.0F);
}

__global__ __launch_bounds__(256) void add_kernel(float* x, const float* a, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] += a[i];
}

__global__ __launch_bounds__(256) void rope_kernel(float* qkv, const float* cs, const float* sn, unsigned rows, unsigned heads, unsigned d, bool adjacent) {
    const unsigned half = d / 2U;
    const std::size_t total = static_cast<std::size_t>(rows) * 2U * heads * half;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const unsigned p = static_cast<unsigned>(i % half);
    std::size_t t = i / half;
    const unsigned h = static_cast<unsigned>(t % heads);
    t /= heads;
    const unsigned part = static_cast<unsigned>(t % 2U);  // 0: q, 1: k
    const std::size_t r = t / 2U;
    float* v = qkv + r * 3U * heads * d + static_cast<std::size_t>(part) * heads * d + static_cast<std::size_t>(h) * d;
    const unsigned a = adjacent ? 2U * p : p, b = adjacent ? 2U * p + 1U : p + half;
    const float c = cs[r * half + p], s = sn[r * half + p];
    cuda::core::row_math::rotate_pair(v[a], v[b], c, s);
}

// One warp per query row and head; keys and values staged 32 at a time; online softmax in FP32.
constexpr unsigned kWarps = 8, kKeys = 32, kMaxD = 128;
__global__ __launch_bounds__(kWarps * 32) void attention_kernel(const float* qkv, float* ao, unsigned row0, unsigned n, unsigned heads, unsigned d) {
    extern __shared__ float sm[];
    const unsigned dp = d + 1U;  // padded row: no bank conflicts on the per-lane key dot
    float* Ks = sm;
    float* Vs = Ks + kKeys * dp;
    float* Qs = Vs + kKeys * dp;
    const unsigned warp = threadIdx.x / 32U, lane = threadIdx.x % 32U, h = blockIdx.y;
    const std::size_t width = static_cast<std::size_t>(heads) * d, stride = 3U * width;
    const unsigned qi = blockIdx.x * kWarps + warp;
    const bool live = qi < n;
    const float* qrow = qkv + (row0 + (live ? qi : 0U)) * stride + static_cast<std::size_t>(h) * d;
    for (unsigned i = lane; i < d; i += 32U) Qs[warp * dp + i] = live ? qrow[i] : 0.0F;
    float acc[kMaxD / 32U] = {};
    float top = __int_as_float(0xff800000), sum = 0.0F;
    const float scale = 1.0F / sqrtf(static_cast<float>(d));
    for (unsigned j0 = 0; j0 < n; j0 += kKeys) {
        const unsigned nk = min(kKeys, n - j0);
        __syncthreads();
        for (unsigned e = threadIdx.x; e < kKeys * d; e += blockDim.x) {
            const unsigned j = e / d, c = e % d;
            const bool ok = j < nk;
            const float* kr = qkv + (row0 + j0 + (ok ? j : 0U)) * stride + width + static_cast<std::size_t>(h) * d;
            Ks[j * dp + c] = ok ? kr[c] : 0.0F;
            Vs[j * dp + c] = ok ? kr[width + c] : 0.0F;
        }
        __syncthreads();
        if (!live) continue;
        float s = __int_as_float(0xff800000);
        if (lane < nk) {
            float dot = 0.0F;
            for (unsigned c = 0; c < d; ++c) dot = fmaf(Qs[warp * dp + c], Ks[lane * dp + c], dot);
            s = dot * scale;
        }
        float cm = s;
        for (unsigned o = 16; o; o >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFU, cm, o));
        const float next = fmaxf(top, cm), alpha = expf(top - next);
        const float pj = lane < nk ? expf(s - next) : 0.0F;
        float ps = pj;
        for (unsigned o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xFFFFFFFFU, ps, o);
        sum = sum * alpha + ps;
        top = next;
        for (unsigned t = 0; t < kMaxD / 32U; ++t) acc[t] *= alpha;
        for (unsigned j = 0; j < nk; ++j) {
            const float p = __shfl_sync(0xFFFFFFFFU, pj, j);
            for (unsigned t = 0; t < kMaxD / 32U; ++t) {
                const unsigned c = lane + 32U * t;
                if (c < d) acc[t] = fmaf(p, Vs[j * dp + c], acc[t]);
            }
        }
    }
    if (!live) return;
    float* out = ao + (row0 + qi) * width + static_cast<std::size_t>(h) * d;
    for (unsigned t = 0; t < kMaxD / 32U; ++t) {
        const unsigned c = lane + 32U * t;
        if (c < d) out[c] = acc[t] / sum;
    }
}

__global__ __launch_bounds__(256) void act_kernel(const float* mid, float* act, unsigned rows, unsigned width, unsigned kind, float limit, bool gate_first) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(rows) * width) return;
    const std::size_t r = i / width, j = i % width;
    if (kind == 2U) {
        const float* m = mid + r * 2U * width;
        float gate = m[gate_first ? j : width + j], up = m[gate_first ? width + j : j];
        if (limit > 0.0F) {
            gate = fminf(gate, limit);
            up = fminf(fmaxf(up, -limit), limit);
        }
        act[i] = gate / (1.0F + expf(-gate)) * up;
        return;
    }
    const float v = mid[i];
    act[i] = kind == 0U ? 0.5F * v * (1.0F + erff(v * 0.70710678118654752440F))
                        : 0.5F * v * (1.0F + tanhf(0.79788456080286535588F * (v + 0.044715F * v * v * v)));
}

unsigned blocks_of(std::size_t count) { return static_cast<unsigned>((count + 255U) / 256U); }

template<class T>
__global__ void pack(const float* __restrict__ x, T* __restrict__ hi, T* __restrict__ lo, std::size_t count) {
    const std::size_t i = blockIdx.x * 256ULL + threadIdx.x;
    if (i >= count) return;
    const float v = x[i];
    const T h = T(v);
    hi[i] = h;
    if (lo) lo[i] = T(v - float(h));
}

__global__ void finish(const float* product, const float* bias, float* y, unsigned n, std::size_t count, bool add) {
    const std::size_t i = blockIdx.x * 256ULL + threadIdx.x;
    if (i >= count) return;
    const float v = product[i] + (bias ? bias[i % n] : 0.f);
    y[i] = add ? y[i] + v : v;
}

__device__ __forceinline__ void store_split_bf16(float value, __nv_bfloat16* __restrict__ hi_dst,
                                                 __nv_bfloat16* __restrict__ lo_dst) {
    const __nv_bfloat16 hi = __float2bfloat16(value);
    *hi_dst = hi;
    *lo_dst = __float2bfloat16(value - __bfloat162float(hi));
}

constexpr unsigned kProbWarps = 4;
constexpr unsigned kProbSmemMaxN = 10240;

// Softmax + compensated BF16 hi/lo split: single global read & single expf per score for n <= 256 (4 warps/block).
__global__ __launch_bounds__(kProbWarps * 32)
void probabilities_warp(const float* __restrict__ scores, __nv_bfloat16* __restrict__ p,
                        std::size_t plane, unsigned total_rows, unsigned n) {
    const unsigned warp = threadIdx.x >> 5U;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned row = blockIdx.x * kProbWarps + warp;
    if (row >= total_rows) return;
    const auto offset = std::size_t{row} * n;
    const float* row_scores = scores + offset;
    __nv_bfloat16* row_p = p + offset;
    float reg[8];
    float top = __int_as_float(0xff800000);
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) {
        const unsigned j = lane + k * 32U;
        if (j < n) {
            const float s = row_scores[j];
            reg[k] = s;
            top = fmaxf(top, s);
        }
    }
    for (unsigned o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFU, top, o));
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) {
        const unsigned j = lane + k * 32U;
        if (j < n) {
            const float e = expf(reg[k] - top);
            reg[k] = e;
            sum += e;
        }
    }
    for (unsigned o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFU, sum, o);
    const float inv_sum = 1.0F / sum;
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) {
        const unsigned j = lane + k * 32U;
        if (j < n) store_split_bf16(reg[k] * inv_sum, row_p + j, row_p + plane + j);
    }
}

// Single global read & single expf per score cached in registers for 256 < n <= 4096 (one 256-thread block per query).
template<unsigned kItems>
__global__ __launch_bounds__(256)
void probabilities_block_reg(const float* __restrict__ scores, __nv_bfloat16* __restrict__ p,
                             std::size_t plane, unsigned n) {
    __shared__ float sh[8];
    const auto offset = std::size_t{blockIdx.x} * n;
    const float* row_scores = scores + offset;
    __nv_bfloat16* row_p = p + offset;
    float reg[kItems];
    float top = __int_as_float(0xff800000);
#pragma unroll
    for (unsigned k = 0; k < kItems; ++k) {
        const unsigned j = threadIdx.x + k * 256U;
        if (j < n) {
            const float s = row_scores[j];
            reg[k] = s;
            top = fmaxf(top, s);
        }
    }
    top = block_max(top, sh);
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < kItems; ++k) {
        const unsigned j = threadIdx.x + k * 256U;
        if (j < n) {
            const float e = expf(reg[k] - top);
            reg[k] = e;
            sum += e;
        }
    }
    const float inv_sum = 1.0F / block_sum(sum, sh);
#pragma unroll
    for (unsigned k = 0; k < kItems; ++k) {
        const unsigned j = threadIdx.x + k * 256U;
        if (j < n) store_split_bf16(reg[k] * inv_sum, row_p + j, row_p + plane + j);
    }
}

// Single global read & single expf per score staged in shared memory for 4096 < n <= kProbSmemMaxN.
__global__ __launch_bounds__(256)
void probabilities_block_smem(const float* __restrict__ scores, __nv_bfloat16* __restrict__ p,
                              std::size_t plane, unsigned n) {
    extern __shared__ float sm[];
    float* sh = sm;
    float* buf = sm + 8;
    const auto offset = std::size_t{blockIdx.x} * n;
    const float* row_scores = scores + offset;
    __nv_bfloat16* row_p = p + offset;
    float top = __int_as_float(0xff800000);
    for (unsigned j = threadIdx.x; j < n; j += 256U) {
        const float s = row_scores[j];
        buf[j] = s;
        top = fmaxf(top, s);
    }
    top = block_max(top, sh);
    float sum = 0.0F;
    for (unsigned j = threadIdx.x; j < n; j += 256U) {
        const float e = expf(buf[j] - top);
        buf[j] = e;
        sum += e;
    }
    const float inv_sum = 1.0F / block_sum(sum, sh);
    for (unsigned j = threadIdx.x; j < n; j += 256U) {
        store_split_bf16(buf[j] * inv_sum, row_p + j, row_p + plane + j);
    }
}

// Two-pass online softmax fallback for arbitrary n > kProbSmemMaxN (2 global reads instead of 3).
__global__ __launch_bounds__(256)
void probabilities_block_online(const float* __restrict__ scores, __nv_bfloat16* __restrict__ p,
                                std::size_t plane, unsigned n) {
    __shared__ float sh[8];
    const auto offset = std::size_t{blockIdx.x} * n;
    const float* row_scores = scores + offset;
    __nv_bfloat16* row_p = p + offset;
    float top = __int_as_float(0xff800000);
    float sum = 0.0F;
    for (unsigned j = threadIdx.x; j < n; j += 256U) {
        const float s = row_scores[j];
        if (s > top) {
            sum = sum * expf(top - s) + 1.0F;
            top = s;
        } else if (s == __int_as_float(0xff800000)) {
            continue;
        } else {
            sum += expf(s - top);
        }
    }
    const float global_top = block_max(top, sh);
    const float rescaled = isnan(sum) ? sum : (sum > 0.0F ? sum * expf(top - global_top) : 0.0F);
    const float inv_sum = 1.0F / block_sum(rescaled, sh);
    for (unsigned j = threadIdx.x; j < n; j += 256U) {
        store_split_bf16(expf(row_scores[j] - global_top) * inv_sum, row_p + j, row_p + plane + j);
    }
}

void launch_probabilities(const float* scores, __nv_bfloat16* p, std::size_t plane, unsigned total_rows, unsigned n,
                          cudaStream_t s) {
    if (!total_rows || !n) return;
    if (n <= 256U) {
        probabilities_warp<<<(total_rows + kProbWarps - 1U) / kProbWarps, kProbWarps * 32U, 0, s>>>(
            scores, p, plane, total_rows, n);
    } else if (n <= 1024U) {
        probabilities_block_reg<4U><<<total_rows, 256U, 0, s>>>(scores, p, plane, n);
    } else if (n <= 2048U) {
        probabilities_block_reg<8U><<<total_rows, 256U, 0, s>>>(scores, p, plane, n);
    } else if (n <= 4096U) {
        probabilities_block_reg<16U><<<total_rows, 256U, 0, s>>>(scores, p, plane, n);
    } else if (n <= kProbSmemMaxN) {
        probabilities_block_smem<<<total_rows, 256U, sizeof(float) * (8U + n), s>>>(scores, p, plane, n);
    } else {
        probabilities_block_online<<<total_rows, 256U, 0, s>>>(scores, p, plane, n);
    }
}

__global__ void gather_cells(const float* x, float* y, unsigned h, unsigned w, unsigned width, unsigned r,
                             bool row_major, unsigned mw, std::size_t count) {
    const std::size_t i = blockIdx.x * 256ULL + threadIdx.x;
    if (i >= count) return;
    const auto c = i / r / r, cell = c / width;
    const auto row = cell / mw * r + (row_major ? i / r : i) % r;
    const auto col = cell % mw * r + (row_major ? i : i / r) % r;
    y[i] = row < h && col < w ? x[(row * w + col) * width + c % width] : 0.f;
}

__global__ void project_act(float* a, std::size_t count, unsigned kind) {
    const std::size_t i = blockIdx.x * 256ULL + threadIdx.x;
    if (i >= count) return;
    const double x = a[i];
    if (kind == 0) a[i] = float(0.5 * x * (1.0 + erf(x * 0.70710678118654752440)));
    else if (kind == 1) a[i] = float(0.5 * x * (1.0 + tanh(0.79788456080286535588 * (x + 0.044715 * x * x * x))));
    else a[i] = float(x / (1.0 + exp(-x)));
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}

unsigned blocks(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }
}  // namespace

void unshuffle(const float* x, float* y, unsigned h, unsigned w, unsigned width, unsigned ratio, bool row_major,
               unsigned mw, std::size_t count, cudaStream_t s) {
    gather_cells<<<blocks(count), 256, 0, s>>>(x, y, h, w, width, ratio, row_major, mw, count);
}

void project_activation(float* x, std::size_t count, unsigned kind, cudaStream_t s) {
    project_act<<<blocks(count), 256, 0, s>>>(x, count, kind);
}

void tensor_linear(cublasHandle_t handle, cudaStream_t s, const float* x, const void* w, cudaDataType type,
                   const float* bias, float* y, unsigned m, unsigned n, unsigned k, bool add, void* scratch) {
    const std::size_t input = std::size_t{m} * k, output = std::size_t{m} * n;
    auto* product = static_cast<float*>(scratch);
    auto* hi = product + output;
    if (type == CUDA_R_16BF) {
        auto* a = reinterpret_cast<__nv_bfloat16*>(hi);
        pack<<<blocks(input), 256, 0, s>>>(x, a, a + input, input);
    } else {
        auto* a = reinterpret_cast<__half*>(hi);
        pack<<<blocks(input), 256, 0, s>>>(x, a, a + input, input);
    }
    const float one = 1.f;
    for (int part = 0; part < 2; ++part) {
        const float beta = float(part);
        const auto* operand = reinterpret_cast<const char*>(hi) + part * 2 * input;
        check_blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w, type, k, operand, type, k,
                                &beta, product, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    finish<<<blocks(output), 256, 0, s>>>(product, bias, y, n, output, add);
}

void tensor_attention(cublasHandle_t handle, cudaStream_t s, const float* x, float* y, unsigned n, unsigned heads,
                      unsigned d, void* scratch) {
#ifdef STRIX_CUDA_HAS_SHARED_FLASH
    // FAST candidate. Single BF16 operands can lose low-contrast differences.
    static const bool flash = envcfg::flag("STRIX_CUDA_VISION_FLASH", false, EnvFlagMatch::exact);
    if (flash && d) {
        const AttentionDims dims{heads, heads, d, 1.f / std::sqrt(float(d)), n};
        bool launched = false;
        const auto status = try_bidirectional_qkv_flash(dims, x, y, scratch, s, launched);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        if (launched) return;
    }
#endif
    const unsigned width = heads * d, stride = 3 * width;
    const std::size_t count = std::size_t{n} * stride;
    auto* scores = static_cast<float*>(scratch);
    const auto plane = std::size_t{heads} * n * std::min(n, 256U);
    auto* q = reinterpret_cast<__nv_bfloat16*>(scores + plane);
    auto* p = q + 2 * count;
    pack<<<blocks(count), 256, 0, s>>>(x, q, q + count, count);
    const float scale = 1.f / std::sqrt(float(d)), zero = 0.f, one = 1.f;
    for (unsigned r = 0; r < n; r += 256) {
        const unsigned rows = std::min(n - r, 256U);
        const auto batch = std::size_t{rows} * n;
        // Accumulate hi*hi, lo*hi and hi*lo. A single BF16 term loses
        // small differences between similar keys on low-contrast tiles.
        for (int term = 0; term < 3; ++term) {
            const auto* key = q + width + (term == 1 ? count : 0);
            const auto* query = q + std::size_t{r} * stride + (term == 2 ? count : 0);
            check_blas(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, d, &scale,
                key, CUDA_R_16BF, stride, d, query, CUDA_R_16BF, stride, d,
                term ? &one : &zero, scores, CUDA_R_32F, n, batch, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        launch_probabilities(scores, p, plane, heads * rows, n, s);
        for (int term = 0; term < 3; ++term) {
            const auto* value = q + 2 * width + (term == 1 ? count : 0);
            const auto* prob = p + (term == 2 ? plane : 0);
            check_blas(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, d, rows, n, &one,
                value, CUDA_R_16BF, stride, d, prob, CUDA_R_16BF, n, batch,
                term ? &one : &zero, y + std::size_t{r} * width, CUDA_R_32F, width, d, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }
}

cudaError_t gemm_nt(const float* x, const void* w, cudaDataType type, const float* bias, float* y, unsigned m, unsigned n, unsigned k, unsigned ldy,
                    bool accumulate, cudaStream_t s) {
    if (!m || !n) return cudaSuccess;
    const dim3 grid((n + kBn - 1U) / kBn, (m + kBm - 1U) / kBm);
    const auto launch = [&](auto weights) {
        gemm_nt_kernel<<<grid, 256, 0, s>>>(x, weights, bias, y, m, n, k, ldy, accumulate);
    };
    if (type == CUDA_R_16BF) launch(static_cast<const __nv_bfloat16*>(w));
    else if (type == CUDA_R_16F) launch(static_cast<const __half*>(w));
    else launch(static_cast<const float*>(w));
    return cudaGetLastError();
}
cudaError_t norm_rows(const float* x, float* y, unsigned rows, unsigned width, const float* w, const float* b, float eps, Norm kind, cudaStream_t s) {
    if (!rows) return cudaSuccess;
    norm_kernel<<<rows, 256, 0, s>>>(x, y, width, w, b, eps, static_cast<unsigned>(kind));
    return cudaGetLastError();
}
cudaError_t add_rows(float* x, const float* add, std::size_t count, cudaStream_t s) {
    if (!count) return cudaSuccess;
    add_kernel<<<blocks_of(count), 256, 0, s>>>(x, add, count);
    return cudaGetLastError();
}
cudaError_t rope_qkv(float* qkv, const float* cs, const float* sn, unsigned rows, unsigned heads, unsigned d, bool adjacent, cudaStream_t s) {
    const std::size_t total = static_cast<std::size_t>(rows) * 2U * heads * (d / 2U);
    if (!total) return cudaSuccess;
    rope_kernel<<<blocks_of(total), 256, 0, s>>>(qkv, cs, sn, rows, heads, d, adjacent);
    return cudaGetLastError();
}
cudaError_t attention_tile(const float* qkv, float* ao, unsigned row0, unsigned n, unsigned heads, unsigned d, cudaStream_t s) {
    if (!n) return cudaSuccess;
    if (d > kMaxD || d == 0) return cudaErrorInvalidValue;
    const std::size_t smem = sizeof(float) * (2U * kKeys + kWarps) * (d + 1U);
    const dim3 grid((n + kWarps - 1U) / kWarps, heads);
    attention_kernel<<<grid, kWarps * 32U, smem, s>>>(qkv, ao, row0, n, heads, d);
    return cudaGetLastError();
}
cudaError_t activate_rows(const float* mid, float* act, unsigned rows, unsigned width, Act kind, float swiglu_limit, bool gate_first, cudaStream_t s) {
    const std::size_t total = static_cast<std::size_t>(rows) * width;
    if (!total) return cudaSuccess;
    act_kernel<<<blocks_of(total), 256, 0, s>>>(mid, act, rows, width, static_cast<unsigned>(kind), swiglu_limit, gate_first);
    return cudaGetLastError();
}

}  // namespace strix::cuda_core::vision
