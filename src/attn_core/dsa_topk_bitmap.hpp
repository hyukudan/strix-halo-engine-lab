#pragma once
// SDK-free, deterministic DSA (DeepSeek Sparse Attention) Top-K bitmap selection
// sized to fit entirely in LDS/SMEM on both CUDA (SM89+/Blackwell) and HIP (gfx1151+).
//
// Design:
//   - Supports up to kMaxKeys = 131,072 keys (131072 / 32 = 4096 uint32_t words = 16 KB bitmap).
//   - Default kDefaultTopK = 2,048 (matching nemochonk.attention.indexer.top_k = 2048).
//   - Supports FP8/E4M3 scores (exact 1-pass 256-bin histogram, 1 KB LDS/SMEM) and
//     FP32 scores (exact 4-pass MSB-to-LSB 256-bin radix histogram, 1 KB LDS/SMEM).
//   - Deterministic ascending tie-breaking: every key strictly above the pivot is kept,
//     and ties at the pivot are admitted in ascending key-index order until top_k is met.
//   - NaN scores map to ordered key 0 so they are never selected ahead of finite scores.
//   - Total LDS/SMEM per CTA: 16 KB (bitmap) + 1 KB (hist) + scalars ~= 17.1 KB.
//   - Zero SDK includes or SDK types (passes tests/shared_headers_sdk_free.py).

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_DSA_HD __host__ __device__ __forceinline__
#else
#define STRIX_DSA_HD inline
#endif

namespace strix::attn_core::dsa_topk {

inline constexpr std::uint32_t kMaxKeys = 131072U;
inline constexpr std::uint32_t kDefaultTopK = 2048U;
inline constexpr std::uint32_t kBitmapWords = kMaxKeys / 32U;  // 4096 words = 16 KB
inline constexpr std::uint32_t kHistBins = 256U;               // 256 bins   = 1 KB
inline constexpr std::uint32_t kThreadsPerBlock = 256U;

// Map FP8 E4M3 byte (1s 4e 3m, NaN = 0x7f / 0xff) to a monotonic uint8_t key in [0, 255].
// Ordering: NaN -> 0, negative large -> negative small -> (-0 == +0) -> positive small -> positive large.
STRIX_DSA_HD std::uint8_t e4m3_to_ordered_key(std::uint8_t b) noexcept {
    if ((b & 0x7fU) == 0x7fU) return 0U;          // NaN -> lowest key
    if ((b & 0x7fU) == 0x00U) return 0x80U;       // -0.0 and +0.0 share the same key
    if (b & 0x80U) return static_cast<std::uint8_t>(0xffU - b);   // negative: invert full byte
    return static_cast<std::uint8_t>(b | 0x80U);                  // positive: shift above 0x80
}

// Map IEEE-754 float bits to a monotonic uint32_t key (NaN -> 0, -0 == +0).
STRIX_DSA_HD std::uint32_t f32_bits_to_ordered_key(std::uint32_t u) noexcept {
    const std::uint32_t exp_bits = u & 0x7f800000U;
    const std::uint32_t man_bits = u & 0x007fffffU;
    if (exp_bits == 0x7f800000U && man_bits != 0U) return 0U;  // NaN -> lowest key
    if ((u & 0x7fffffffU) == 0U) return 0x80000000U;           // -0.0 == +0.0
    return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

STRIX_DSA_HD std::uint32_t f32_to_ordered_key(float x) noexcept {
    std::uint32_t u = 0U;
#if defined(__CUDA_ARCH__)
    u = static_cast<std::uint32_t>(__float_as_uint(x));
#elif defined(__HIP_DEVICE_COMPILE__)
    u = static_cast<std::uint32_t>(__float_as_uint(x));
#else
    std::memcpy(&u, &x, sizeof(u));
#endif
    return f32_bits_to_ordered_key(u);
}

STRIX_DSA_HD std::uint32_t bitmap_words_for(std::uint32_t n_keys) noexcept {
    return (n_keys + 31U) >> 5U;
}

STRIX_DSA_HD bool bitmap_test(const std::uint32_t* bitmap, std::uint32_t idx) noexcept {
    return ((bitmap[idx >> 5U] >> (idx & 31U)) & 1U) != 0U;
}

STRIX_DSA_HD void bitmap_set_scalar(std::uint32_t* bitmap, std::uint32_t idx) noexcept {
    bitmap[idx >> 5U] |= (1U << (idx & 31U));
}

struct PivotResult {
    std::uint32_t pivot_bin;   // bin/byte value where cumulative count crosses k
    std::uint32_t above_count; // exact count of keys strictly above pivot_bin
    std::uint32_t tie_budget;  // exact number of keys to keep from pivot_bin (k - above_count)
};

// Scan a 256-bin histogram from bin 255 down to 0 to locate the exact Top-K pivot.
STRIX_DSA_HD PivotResult find_pivot_from_hist(const std::uint32_t* hist, std::uint32_t k) noexcept {
    std::uint32_t acc = 0U;
    for (int b = 255; b >= 0; --b) {
        const std::uint32_t c = hist[b];
        if (acc + c >= k) {
            return PivotResult{static_cast<std::uint32_t>(b), acc, k - acc};
        }
        acc += c;
    }
    return PivotResult{0U, acc, 0U};
}

// ----------------------------------------------------------------------------
// Host / CPU reference implementations (bit-for-bit identical to device kernels)
// ----------------------------------------------------------------------------

// Select exact Top-K keys from FP8/E4M3 scores into a compact bitmap (n_words >= ceil(n_keys/32)).
// Returns number of selected keys (== min(top_k, n_keys)).
inline std::uint32_t select_topk_bitmap_e4m3_cpu(
    const std::uint8_t* scores_e4m3,
    std::uint32_t n_keys,
    std::uint32_t top_k,
    std::uint32_t* out_bitmap) {
    const std::uint32_t n_words = bitmap_words_for(n_keys);
    for (std::uint32_t w = 0U; w < n_words; ++w) out_bitmap[w] = 0U;
    if (n_keys == 0U || top_k == 0U) return 0U;
    if (n_keys <= top_k) {
        for (std::uint32_t i = 0U; i < n_keys; ++i) bitmap_set_scalar(out_bitmap, i);
        return n_keys;
    }

    std::uint32_t hist[kHistBins]{};
    for (std::uint32_t i = 0U; i < n_keys; ++i) {
        ++hist[e4m3_to_ordered_key(scores_e4m3[i])];
    }
    const PivotResult p = find_pivot_from_hist(hist, top_k);

    std::uint32_t ties_left = p.tie_budget;
    std::uint32_t selected = 0U;
    for (std::uint32_t i = 0U; i < n_keys; ++i) {
        const std::uint8_t key = e4m3_to_ordered_key(scores_e4m3[i]);
        if (key > p.pivot_bin) {
            bitmap_set_scalar(out_bitmap, i);
            ++selected;
        } else if (key == p.pivot_bin && ties_left > 0U) {
            bitmap_set_scalar(out_bitmap, i);
            --ties_left;
            ++selected;
        }
    }
    return selected;
}

// Select exact Top-K keys from FP32 scores using 4-pass MSB-to-LSB 256-bin radix histogram.
// Returns number of selected keys (== min(top_k, n_keys)).
inline std::uint32_t select_topk_bitmap_f32_cpu(
    const float* scores_f32,
    std::uint32_t n_keys,
    std::uint32_t top_k,
    std::uint32_t* out_bitmap) {
    const std::uint32_t n_words = bitmap_words_for(n_keys);
    for (std::uint32_t w = 0U; w < n_words; ++w) out_bitmap[w] = 0U;
    if (n_keys == 0U || top_k == 0U) return 0U;
    if (n_keys <= top_k) {
        for (std::uint32_t i = 0U; i < n_keys; ++i) bitmap_set_scalar(out_bitmap, i);
        return n_keys;
    }

    std::uint32_t prefix = 0U;
    std::uint32_t prefix_mask = 0U;
    std::uint32_t remaining_k = top_k;
    std::uint32_t pivot_key = 0U;

    for (int shift = 24; shift >= 0; shift -= 8) {
        std::uint32_t hist[kHistBins]{};
        for (std::uint32_t i = 0U; i < n_keys; ++i) {
            const std::uint32_t key = f32_to_ordered_key(scores_f32[i]);
            if ((key & prefix_mask) == prefix) {
                ++hist[(key >> shift) & 0xffU];
            }
        }
        const PivotResult p = find_pivot_from_hist(hist, remaining_k);
        pivot_key |= (p.pivot_bin << shift);
        prefix = pivot_key;
        prefix_mask |= (0xffU << shift);
        remaining_k = p.tie_budget;
    }

    std::uint32_t ties_left = remaining_k;
    std::uint32_t selected = 0U;
    for (std::uint32_t i = 0U; i < n_keys; ++i) {
        const std::uint32_t key = f32_to_ordered_key(scores_f32[i]);
        if (key > pivot_key) {
            bitmap_set_scalar(out_bitmap, i);
            ++selected;
        } else if (key == pivot_key && ties_left > 0U) {
            bitmap_set_scalar(out_bitmap, i);
            --ties_left;
            ++selected;
        }
    }
    return selected;
}

// Extract selected key indices from a bitmap in strictly ascending order.
// Returns count of emitted indices (<= max_out).
inline std::uint32_t extract_selected_indices_cpu(
    const std::uint32_t* bitmap,
    std::uint32_t n_keys,
    std::uint32_t* out_indices,
    std::uint32_t max_out) {
    const std::uint32_t n_words = bitmap_words_for(n_keys);
    std::uint32_t count = 0U;
    for (std::uint32_t w = 0U; w < n_words && count < max_out; ++w) {
        std::uint32_t word = bitmap[w];
        if (word == 0U) continue;
        const std::uint32_t base = w << 5U;
        for (std::uint32_t b = 0U; b < 32U && (base + b) < n_keys && count < max_out; ++b) {
            if ((word >> b) & 1U) out_indices[count++] = base + b;
        }
    }
    return count;
}

// ----------------------------------------------------------------------------
// Device kernels (CUDA & HIP): 1-CTA LDS/SMEM bitmap + 256-bin radix histogram
// Total shared memory per CTA:
//   s_bitmap[4096] = 16 KB
//   s_hist[256]    =  1 KB
//   scalars        = 16 B
// ----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(__HIPCC__)

// Exact 1-pass E4M3 Top-K bitmap kernel (up to kMaxKeys = 131,072 keys).
// Grid:  1 block (per query row if batched via blockIdx.x)
// Block: 256 threads
// Writes packed bitmap words to out_bitmap[row * n_words .. +n_words].
template <int = 0>
__global__ __launch_bounds__(kThreadsPerBlock) void dsa_topk_bitmap_e4m3_kernel(
    const std::uint8_t* __restrict__ scores_e4m3,
    std::uint32_t n_keys,
    std::uint32_t top_k,
    std::uint32_t* __restrict__ out_bitmap) {
    __shared__ std::uint32_t s_bitmap[kBitmapWords];
    __shared__ std::uint32_t s_hist[kHistBins];
    __shared__ std::uint32_t s_pivot;
    __shared__ std::uint32_t s_ties_left;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t clamped_n = (n_keys <= kMaxKeys) ? n_keys : kMaxKeys;
    const std::uint32_t n_words = bitmap_words_for(clamped_n);

    // Zero bitmap and histogram in LDS/SMEM.
    for (std::uint32_t w = tid; w < n_words; w += kThreadsPerBlock) s_bitmap[w] = 0U;
    s_hist[tid] = 0U;
    __syncthreads();

    if (clamped_n == 0U || top_k == 0U) {
        for (std::uint32_t w = tid; w < n_words; w += kThreadsPerBlock) out_bitmap[w] = 0U;
        return;
    }

    // Fast path: keep all keys.
    if (clamped_n <= top_k) {
        for (std::uint32_t w = tid; w < n_words; w += kThreadsPerBlock) {
            const std::uint32_t base = w << 5U;
            const std::uint32_t rem = clamped_n - base;
            out_bitmap[w] = (rem >= 32U) ? 0xffffffffU : ((1U << rem) - 1U);
        }
        return;
    }

    // Pass 1: exact 256-bin histogram over ordered E4M3 keys.
    const std::uint8_t* row_scores = scores_e4m3 + static_cast<std::size_t>(blockIdx.x) * n_keys;
    for (std::uint32_t i = tid; i < clamped_n; i += kThreadsPerBlock) {
        const std::uint32_t bin = e4m3_to_ordered_key(row_scores[i]);
        atomicAdd(&s_hist[bin], 1U);
    }
    __syncthreads();

    if (tid == 0U) {
        const PivotResult p = find_pivot_from_hist(s_hist, top_k);
        s_pivot = p.pivot_bin;
        s_ties_left = p.tie_budget;
    }
    __syncthreads();

    const std::uint32_t pivot = s_pivot;

    // Pass 2a: mark all keys strictly above pivot in parallel.
    for (std::uint32_t i = tid; i < clamped_n; i += kThreadsPerBlock) {
        const std::uint32_t key = e4m3_to_ordered_key(row_scores[i]);
        if (key > pivot) {
            atomicOr(&s_bitmap[i >> 5U], 1U << (i & 31U));
        }
    }
    __syncthreads();

    // Pass 2b: deterministic ascending tie-break for keys == pivot.
    if (tid == 0U) {
        std::uint32_t ties_left = s_ties_left;
        for (std::uint32_t i = 0U; i < clamped_n && ties_left > 0U; ++i) {
            if (e4m3_to_ordered_key(row_scores[i]) == pivot) {
                s_bitmap[i >> 5U] |= (1U << (i & 31U));
                --ties_left;
            }
        }
    }
    __syncthreads();

    std::uint32_t* row_out = out_bitmap + static_cast<std::size_t>(blockIdx.x) * n_words;
    for (std::uint32_t w = tid; w < n_words; w += kThreadsPerBlock) {
        row_out[w] = s_bitmap[w];
    }
}

// Exact 4-pass MSB-to-LSB radix FP32 Top-K bitmap kernel (up to kMaxKeys = 131,072 keys).
template <int = 0>
__global__ __launch_bounds__(kThreadsPerBlock) void dsa_topk_bitmap_f32_kernel(
    const float* __restrict__ scores_f32,
    std::uint32_t n_keys,
    std::uint32_t top_k,
    std::uint32_t* __restrict__ out_bitmap) {
    __shared__ std::uint32_t s_bitmap[kBitmapWords];
    __shared__ std::uint32_t s_hist[kHistBins];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_prefix_mask;
    __shared__ std::uint32_t s_rem_k;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t clamped_n = (n_keys <= kMaxKeys) ? n_keys : kMaxKeys;
    const std::uint32_t n_words = bitmap_words_for(clamped_n);

    for (std::uint32_t w = tid; w < n_words; w += kThreadsPerBlock) s_bitmap[w] = 0U;
    if (tid == 0U) {
        s_prefix = 0U;
        s_prefix_mask = 0U;
        s_rem_k = top_k;
    }
    __syncthreads();

    if (clamped_n == 0U || top_k == 0U) {
        for (std::uint32_t w = tid; w < n_words; w += kThreadsPerBlock) out_bitmap[w] = 0U;
        return;
    }
    if (clamped_n <= top_k) {
        for (std::uint32_t w = tid; w < n_words; w += kThreadsPerBlock) {
            const std::uint32_t base = w << 5U;
            const std::uint32_t rem = clamped_n - base;
            out_bitmap[w] = (rem >= 32U) ? 0xffffffffU : ((1U << rem) - 1U);
        }
        return;
    }

    const float* row_scores = scores_f32 + static_cast<std::size_t>(blockIdx.x) * n_keys;

    // 4-pass MSB-to-LSB 8-bit radix histogram in 1 KB LDS/SMEM.
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0U;
        __syncthreads();

        const std::uint32_t prefix = s_prefix;
        const std::uint32_t pmask = s_prefix_mask;
        for (std::uint32_t i = tid; i < clamped_n; i += kThreadsPerBlock) {
            const std::uint32_t key = f32_to_ordered_key(row_scores[i]);
            if ((key & pmask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffU], 1U);
            }
        }
        __syncthreads();

        if (tid == 0U) {
            const PivotResult p = find_pivot_from_hist(s_hist, s_rem_k);
            s_prefix |= (p.pivot_bin << shift);
            s_prefix_mask |= (0xffU << shift);
            s_rem_k = p.tie_budget;
        }
        __syncthreads();
    }

    const std::uint32_t pivot_key = s_prefix;
    for (std::uint32_t i = tid; i < clamped_n; i += kThreadsPerBlock) {
        if (f32_to_ordered_key(row_scores[i]) > pivot_key) {
            atomicOr(&s_bitmap[i >> 5U], 1U << (i & 31U));
        }
    }
    __syncthreads();

    if (tid == 0U) {
        std::uint32_t ties_left = s_rem_k;
        for (std::uint32_t i = 0U; i < clamped_n && ties_left > 0U; ++i) {
            if (f32_to_ordered_key(row_scores[i]) == pivot_key) {
                s_bitmap[i >> 5U] |= (1U << (i & 31U));
                --ties_left;
            }
        }
    }
    __syncthreads();

    std::uint32_t* row_out = out_bitmap + static_cast<std::size_t>(blockIdx.x) * n_words;
    for (std::uint32_t w = tid; w < n_words; w += kThreadsPerBlock) {
        row_out[w] = s_bitmap[w];
    }
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace strix::attn_core::dsa_topk

#undef STRIX_DSA_HD
