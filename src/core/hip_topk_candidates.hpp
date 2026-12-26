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
    constexpr std::uint32_t kBlock = 1024U;
    __shared__ std::uint32_t hist[2048];
    __shared__ std::uint32_t scan[kBlock];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_rem;
    __shared__ std::uint32_t s_out;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t row_idx = blockIdx.x;
    const float* row = logits + static_cast<std::size_t>(row_idx) * vocab;
    std::uint32_t* dst = out_ids + static_cast<std::size_t>(row_idx) * k;

    if (k >= vocab) {
        for (std::uint32_t i = tid; i < vocab; i += kBlock) dst[i] = i;
        return;
    }

    // Pass 0: top 11 bits [31:21] (2048 bins) narrows the cutoff candidate set to ~0.3% of the vocabulary in one pass,
    // cutting LDS atomic contention and making passes 1..3 (3 x 7 bits = 32 bits exact) nearly atomic-free.
    hist[tid] = 0U;
    hist[tid + kBlock] = 0U;
    __syncthreads();
    for (std::uint32_t i = tid; i < vocab; i += kBlock) {
        atomicAdd(&hist[topk_float_desc_key(row[i]) >> 21U], 1U);
    }
    __syncthreads();
    if (tid == 0U) {
        std::uint32_t acc = 0U;
        std::uint32_t cut = 0U;
        for (int b = 2047; b >= 0; --b) {
            const std::uint32_t c = hist[b];
            if (acc + c >= k) {
                cut = static_cast<std::uint32_t>(b);
                s_rem = k - acc;
                break;
            }
            acc += c;
        }
        s_prefix = cut << 21U;
    }
    __syncthreads();

    std::uint32_t prefix = s_prefix;
    std::uint32_t mask = 0xffe00000U;
    std::uint32_t rem = s_rem;

    for (std::uint32_t pass = 0U; pass < 3U; ++pass) {
        const std::uint32_t shift = 14U - pass * 7U;
        if (tid < 128U) hist[tid] = 0U;
        __syncthreads();
        for (std::uint32_t i = tid; i < vocab; i += kBlock) {
            const std::uint32_t key = topk_float_desc_key(row[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0x7fU], 1U);
        }
        __syncthreads();
        if (tid == 0U) {
            std::uint32_t acc = 0U;
            std::uint32_t cut = 0U;
            for (int b = 127; b >= 0; --b) {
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
        mask |= (0x7fU << shift);
        rem = s_rem;
    }

    if (tid == 0U) s_out = 0U;
    __syncthreads();

    // Emit every element strictly above the cutoff key.
    for (std::uint32_t i = tid; i < vocab; i += kBlock) {
        if (topk_float_desc_key(row[i]) > prefix) {
            const std::uint32_t pos = atomicAdd(&s_out, 1U);
            if (pos < k) dst[pos] = i;
        }
    }
    __syncthreads();

    // Resolve cutoff ties in strictly ascending token-id order until K elements are filled.
    // Skip chunks with no ties in one barrier rather than running a full workgroup prefix scan per chunk.
    for (std::uint32_t base = 0U; base < vocab && s_out < k; base += kBlock) {
        const std::uint32_t base_out = s_out;
        const std::uint32_t i = base + tid;
        const std::uint32_t eq = (i < vocab && topk_float_desc_key(row[i]) == prefix) ? 1U : 0U;
        if (!__syncthreads_or(eq != 0U)) continue;
        scan[tid] = eq;
        __syncthreads();
        for (std::uint32_t off = 1U; off < kBlock; off <<= 1U) {
            const std::uint32_t add = tid >= off ? scan[tid - off] : 0U;
            __syncthreads();
            scan[tid] += add;
            __syncthreads();
        }
        if (eq != 0U) {
            const std::uint32_t pos = base_out + scan[tid] - 1U;
            if (pos < k) dst[pos] = i;
        }
        if (tid == kBlock - 1U) {
            const std::uint32_t next = base_out + scan[kBlock - 1U];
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
    hipLaunchKernelGGL(topk_candidates_f32_kernel, dim3(rows), dim3(1024U), 0, stream, logits, vocab, k, out_ids);
}

}  // namespace strix::core
