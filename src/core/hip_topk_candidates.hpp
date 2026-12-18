#pragma once
// Shared HIP device primitives for zero-sync candidate selection and prefill status folding:
//   - enqueue_first_nonzero_u32: folds a per-row status array [count] into one uint64 ((row << 32) | mask),
//     allowing multi-layer prefill loops to avoid per-layer hipStreamSynchronize calls.
//   - enqueue_topk_candidates_f32: selects the top-K token indices per row from [rows][vocab] FP32 logits
//     entirely on device using exact (value desc, id asc) order via 4-pass 8-bit radix histogram selection
//     with ascending tie resolution, eliminating host D2H logit copies and CPU heap passes in block drafters
//     (DFly2, DFlash2, DSpark).
// Home: shared (backend core, HIP).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strix::core {

__device__ __forceinline__ std::uint32_t topk_float_desc_key(float v) {
    if (isnan(v)) return 0U;
    const std::uint32_t bits = __float_as_uint(v);
    if (bits == 0x80000000U) return 0x80000000U;  // -0.0f == +0.0f
    return (bits & 0x80000000U) != 0U ? ~bits : (bits | 0x80000000U);
}

__global__ void first_nonzero_u32_kernel(const std::uint32_t* status, std::uint32_t count, std::uint64_t* out_fault) {
    __shared__ std::uint32_t min_row[256];
    const std::uint32_t tid = threadIdx.x;
    std::uint32_t best = 0xffffffffU;
    for (std::uint32_t i = tid; i < count; i += 256U) {
        if (status[i] != 0U && i < best) best = i;
    }
    min_row[tid] = best;
    __syncthreads();
    for (std::uint32_t stride = 128U; stride > 0U; stride >>= 1U) {
        if (tid < stride) {
            const std::uint32_t other = min_row[tid + stride];
            if (other < min_row[tid]) min_row[tid] = other;
        }
        __syncthreads();
    }
    if (tid == 0U) {
        const std::uint32_t row = min_row[0];
        *out_fault = row == 0xffffffffU ? 0ULL : ((static_cast<std::uint64_t>(row) << 32U) | status[row]);
    }
}

__global__ void topk_candidates_f32_kernel(const float* logits, std::uint32_t vocab, std::uint32_t k,
                                           std::uint32_t* out_ids) {
    __shared__ std::uint32_t hist[256];
    __shared__ std::uint32_t scan[256];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_rem;
    __shared__ std::uint32_t s_out;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t row_idx = blockIdx.x;
    const float* row = logits + static_cast<std::size_t>(row_idx) * vocab;
    std::uint32_t* dst = out_ids + static_cast<std::size_t>(row_idx) * k;

    if (k >= vocab) {
        for (std::uint32_t i = tid; i < vocab; i += 256U) dst[i] = i;
        return;
    }

    std::uint32_t prefix = 0U;
    std::uint32_t mask = 0U;
    std::uint32_t rem = k;

    for (std::uint32_t pass = 0U; pass < 4U; ++pass) {
        const std::uint32_t shift = 24U - pass * 8U;
        hist[tid] = 0U;
        __syncthreads();
        for (std::uint32_t i = tid; i < vocab; i += 256U) {
            const std::uint32_t key = topk_float_desc_key(row[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xffU], 1U);
        }
        __syncthreads();
        if (tid == 0U) {
            std::uint32_t acc = 0U;
            std::uint32_t cut = 0U;
            for (int b = 255; b >= 0; --b) {
                const std::uint32_t c = hist[b];
                if (acc + c >= rem) {
                    cut = static_cast<std::uint32_t>(b);
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            s_prefix = prefix | (cut << shift);
            s_rem = rem;
        }
        __syncthreads();
        prefix = s_prefix;
        mask |= (0xffU << shift);
        rem = s_rem;
    }

    if (tid == 0U) s_out = 0U;
    __syncthreads();

    // Emit every element strictly above the cutoff key.
    for (std::uint32_t i = tid; i < vocab; i += 256U) {
        if (topk_float_desc_key(row[i]) > prefix) {
            const std::uint32_t pos = atomicAdd(&s_out, 1U);
            if (pos < k) dst[pos] = i;
        }
    }
    __syncthreads();

    // Resolve cutoff ties in strictly ascending token-id order until K elements are filled.
    for (std::uint32_t base = 0U; base < vocab && s_out < k; base += 256U) {
        const std::uint32_t i = base + tid;
        const std::uint32_t eq = (i < vocab && topk_float_desc_key(row[i]) == prefix) ? 1U : 0U;
        scan[tid] = eq;
        __syncthreads();
        for (std::uint32_t off = 1U; off < 256U; off <<= 1U) {
            const std::uint32_t add = tid >= off ? scan[tid - off] : 0U;
            __syncthreads();
            scan[tid] += add;
            __syncthreads();
        }
        const std::uint32_t base_out = s_out;
        if (eq != 0U) {
            const std::uint32_t pos = base_out + scan[tid] - 1U;
            if (pos < k) dst[pos] = i;
        }
        if (tid == 255U) {
            const std::uint32_t next = base_out + scan[255U];
            s_out = next < k ? next : k;
        }
        __syncthreads();
    }
}

inline void enqueue_first_nonzero_u32(const std::uint32_t* status, std::uint32_t count, std::uint64_t* out_fault,
                                      hipStream_t stream) {
    hipLaunchKernelGGL(first_nonzero_u32_kernel, dim3(1U), dim3(256U), 0, stream, status, count, out_fault);
}

inline void enqueue_topk_candidates_f32(const float* logits, std::uint32_t rows, std::uint32_t vocab, std::uint32_t k,
                                        std::uint32_t* out_ids, hipStream_t stream) {
    if (rows == 0U || vocab == 0U || k == 0U) return;
    hipLaunchKernelGGL(topk_candidates_f32_kernel, dim3(rows), dim3(256U), 0, stream, logits, vocab, k, out_ids);
}

}  // namespace strix::core
