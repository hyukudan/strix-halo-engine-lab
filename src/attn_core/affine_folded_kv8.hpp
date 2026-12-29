#pragma once
// SDK-free Affine-Folded KV8 (8.5-bit) quantization, Q*K scoring, and V accumulation.
//
// Format (group size = 64 elements):
//   - 64 x uint8_t codes               = 64 bytes
//   - (scale, b_folded) in IEEE FP16   =  4 bytes
//   - Total                            = 68 bytes / 64 elems = 8.5 bits/elem
//   - Compression vs FP16/BF16 (128 B) = 128 / 68 = 1.88235x (~1.88x)
//
// Key optimizations (pre-folded magic-bias + group epilogue factoring):
//   1. Magic-bias pre-folding at KV cache write time (once per written token):
//        u8 -> FP16 magic bit-OR:  m(u) = f16(0x6400 | u) == 1024.0 + u   (exact)
//        x_hat = u * s + b = (M + u) * s + (b - M * s) = m(u) * s + b'
//      with M = 1024.0 (0x6400 in FP16) and b' = b - M * s stored directly as FP16.
//      Eliminates the per-pair subtract / v_pk_add_f16 on every attention decode read.
//   2. V accumulation epilogue factoring:
//        O[g, d] = sum_t (p_t * s_{t,g}) * m(v_{t,g,d}) + sum_t (p_t * b'_{t,g})
//      Accumulates sum_t(p_t * b'_{t,g}) in a single scalar O_bias_acc per group of 64
//      and adds it ONCE in the epilogue (64 bias adds/token -> 1 add/group).
//   3. Q*K precomputed group sum:
//        q_g . (s * k_u8 + b) = s * (q_g . k_u8) + b * q_sum[g]
//      where q_sum[g] = sum_{i=0}^{63} q[g*64 + i] is precomputed once per query step.
//      Equivalently in folded form:
//        q_g . (s * m(k_u8) + b') = s * (q_g . m(k_u8)) + b' * q_sum[g].
//
// Zero SDK includes or SDK types (passes tests/shared_headers_sdk_free.py).
// Dual-backend CUDA/HIP kernels are guarded under __CUDACC__ || __HIPCC__.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_AFKV8_HD __host__ __device__ __forceinline__
#else
#define STRIX_AFKV8_HD inline
#endif

namespace strix::attn_core::affine_folded_kv8 {

inline constexpr std::uint32_t kGroupSize = 64U;
inline constexpr std::uint32_t kGroupCodeBytes = kGroupSize;  // 64 bytes
inline constexpr std::uint32_t kGroupMetaBytes = 4U;          // (scale_f16, b_folded_f16)
inline constexpr std::uint32_t kGroupTotalBytes = kGroupCodeBytes + kGroupMetaBytes;  // 68 bytes
inline constexpr std::uint32_t kMagicBiasF16Bits = 0x6400U;   // 1024.0 in IEEE-754 binary16
inline constexpr float kMagicBiasF32 = 1024.0f;
inline constexpr float kBitsPerElement = 8.5f;
inline constexpr double kCompressionVsFp16 = 128.0 / 68.0;    // 1.8823529411764706

struct alignas(4) GroupMeta {
    std::uint16_t scale_f16;     // IEEE-754 binary16 scale >= 0
    std::uint16_t b_folded_f16;  // IEEE-754 binary16 pre-folded bias: bias - 1024.0 * scale
};
static_assert(sizeof(GroupMeta) == kGroupMetaBytes, "GroupMeta must be 4 bytes");

// ----------------------------------------------------------------------------
// SDK-free bit-level FP32 <-> FP16 (IEEE-754 binary16, round-to-nearest-even)
// ----------------------------------------------------------------------------

STRIX_AFKV8_HD std::uint32_t f32_to_bits(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint32_t>(__float_as_uint(x));
#else
    std::uint32_t u = 0U;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

STRIX_AFKV8_HD float bits_to_f32(std::uint32_t u) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(static_cast<unsigned int>(u));
#else
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

STRIX_AFKV8_HD float f16_bits_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    std::uint32_t exp = static_cast<std::uint32_t>(h & 0x7C00U) >> 10U;
    std::uint32_t man = static_cast<std::uint32_t>(h & 0x03FFU);

    if (exp == 0U) {
        if (man == 0U) {
            return bits_to_f32(sign);
        }
        // Normalize subnormal binary16 value into binary32.
        exp = 113U;  // 127 - 15 + 1
        while ((man & 0x0400U) == 0U) {
            man <<= 1U;
            --exp;
        }
        man &= 0x03FFU;
        return bits_to_f32(sign | (exp << 23U) | (man << 13U));
    }
    if (exp == 31U) {
        // Inf or NaN
        return bits_to_f32(sign | 0x7F800000U | (man << 13U));
    }
    return bits_to_f32(sign | ((exp + 112U) << 23U) | (man << 13U));
}

STRIX_AFKV8_HD std::uint16_t f32_to_f16_bits(float x) noexcept {
    const std::uint32_t u = f32_to_bits(x);
    const std::uint32_t sign = (u >> 16U) & 0x8000U;
    const std::int32_t exp = static_cast<std::int32_t>((u >> 23U) & 0xFFU) - 127 + 15;
    std::uint32_t man = u & 0x007FFFFFU;

    if (((u >> 23U) & 0xFFU) == 0xFFU) {
        // Inf or NaN
        if (man == 0U) return static_cast<std::uint16_t>(sign | 0x7C00U);
        return static_cast<std::uint16_t>(sign | 0x7C00U | (man >> 13U) | 1U);
    }
    if (exp >= 31) {
        // Overflow -> Inf
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        man |= 0x00800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        const std::uint32_t half = 1U << (shift - 1U);
        const std::uint32_t sticky = man & ((1U << (shift - 1U)) - 1U);
        std::uint32_t res = man >> shift;
        const std::uint32_t round_bit = (man >> (shift - 1U)) & 1U;
        if (round_bit && (sticky != 0U || (res & 1U) != 0U)) ++res;
        (void)half;
        return static_cast<std::uint16_t>(sign | res);
    }

    // Normal binary16 with round-to-nearest-even.
    const std::uint32_t round_mask = 0x00001FFFU;
    const std::uint32_t round_half = 0x00001000U;
    const std::uint32_t frac = man & round_mask;
    std::uint32_t res = (static_cast<std::uint32_t>(exp) << 10U) | (man >> 13U);
    if (frac > round_half || (frac == round_half && (res & 1U) != 0U)) {
        ++res;
    }
    if (res >= 0x7C00U) return static_cast<std::uint16_t>(sign | 0x7C00U);
    return static_cast<std::uint16_t>(sign | res);
}

// ----------------------------------------------------------------------------
// Magic-bias & affine-fold primitives (shared host/device)
// ----------------------------------------------------------------------------

// Convert u8 in [0, 255] to IEEE FP16 bits representing exact value (1024.0 + u8).
STRIX_AFKV8_HD std::uint16_t magic_u8_to_f16_bits(std::uint8_t u) noexcept {
    return static_cast<std::uint16_t>(kMagicBiasF16Bits | static_cast<std::uint32_t>(u));
}

// Convert u8 in [0, 255] to FP32 via the FP16 magic-bias representation (exact 1024.0f + u).
STRIX_AFKV8_HD float magic_u8_to_f32(std::uint8_t u) noexcept {
    return f16_bits_to_f32(magic_u8_to_f16_bits(u));
}

// Pre-fold bias once at KV cache write time: b' = bias - M_magic * scale.
STRIX_AFKV8_HD float fold_bias_f32(float bias, float scale) noexcept {
    return bias - kMagicBiasF32 * scale;
}

// Recover effective bias from stored (scale, b_folded): b = b' + M_magic * scale.
STRIX_AFKV8_HD float unfold_bias_f32(float b_folded, float scale) noexcept {
    return b_folded + kMagicBiasF32 * scale;
}

// Exact folded dequantization (single FMA, no subtract needed in decode).
STRIX_AFKV8_HD float dequant_folded_f32(std::uint8_t u, float scale, float b_folded) noexcept {
    return magic_u8_to_f32(u) * scale + b_folded;
}

// Standard affine dequantization from (scale, bias).
STRIX_AFKV8_HD float dequant_standard_f32(std::uint8_t u, float scale, float bias) noexcept {
    return static_cast<float>(u) * scale + bias;
}

STRIX_AFKV8_HD std::uint8_t clamp_round_u8(float v) noexcept {
    if (v <= 0.0f) return 0U;
    if (v >= 255.0f) return 255U;
    return static_cast<std::uint8_t>(v + 0.5f);
}

STRIX_AFKV8_HD std::size_t storage_bytes_for_groups(std::size_t n_groups) noexcept {
    return n_groups * static_cast<std::size_t>(kGroupTotalBytes);
}

STRIX_AFKV8_HD std::uint32_t groups_for_dim(std::uint32_t head_dim) noexcept {
    return head_dim / kGroupSize;
}

STRIX_AFKV8_HD GroupMeta make_group_meta(float scale, float bias) noexcept {
    const std::uint16_t s_f16 = f32_to_f16_bits(scale);
    const float s_q = f16_bits_to_f32(s_f16);
    const float b_folded = fold_bias_f32(bias, s_q);
    return GroupMeta{s_f16, f32_to_f16_bits(b_folded)};
}

// ----------------------------------------------------------------------------
// Host / CPU reference functions (matching device kernels)
// ----------------------------------------------------------------------------

// Quantize one group of 64 FP32 elements into (codes[64], GroupMeta).
// Pre-folds b' = bias - 1024.0 * scale_q once at write time.
inline void quantize_group64_cpu(const float* src64, std::uint8_t* out_codes64, GroupMeta* out_meta) noexcept {
    float vmin = src64[0];
    float vmax = src64[0];
    for (std::uint32_t i = 1U; i < kGroupSize; ++i) {
        const float v = src64[i];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float range = vmax - vmin;
    const float raw_scale = (range > 0.0f) ? (range / 255.0f) : 0.0f;
    const std::uint16_t scale_f16 = f32_to_f16_bits(raw_scale);
    const float scale_q = f16_bits_to_f32(scale_f16);

    if (scale_q > 0.0f) {
        const float inv_scale = 1.0f / scale_q;
        for (std::uint32_t i = 0U; i < kGroupSize; ++i) {
            out_codes64[i] = clamp_round_u8((src64[i] - vmin) * inv_scale);
        }
    } else {
        for (std::uint32_t i = 0U; i < kGroupSize; ++i) {
            out_codes64[i] = 0U;
        }
    }

    const float b_folded = fold_bias_f32(vmin, scale_q);
    out_meta->scale_f16 = scale_f16;
    out_meta->b_folded_f16 = f32_to_f16_bits(b_folded);
}

// Quantize [n_rows, head_dim] (head_dim must be a multiple of 64).
inline void quantize_rows_cpu(
    const float* src,
    std::uint32_t n_rows,
    std::uint32_t head_dim,
    std::uint8_t* out_codes,
    GroupMeta* out_meta) noexcept {
    const std::uint32_t n_groups = groups_for_dim(head_dim);
    for (std::uint32_t r = 0U; r < n_rows; ++r) {
        const float* row = src + static_cast<std::size_t>(r) * head_dim;
        std::uint8_t* c_row = out_codes + static_cast<std::size_t>(r) * head_dim;
        GroupMeta* m_row = out_meta + static_cast<std::size_t>(r) * n_groups;
        for (std::uint32_t g = 0U; g < n_groups; ++g) {
            quantize_group64_cpu(row + g * kGroupSize, c_row + g * kGroupSize, &m_row[g]);
        }
    }
}

// Precompute Q_sum per group of 64 for a query vector [head_dim].
inline void precompute_q_sum_g64_cpu(const float* q, std::uint32_t head_dim, float* out_q_sum) noexcept {
    const std::uint32_t n_groups = groups_for_dim(head_dim);
    for (std::uint32_t g = 0U; g < n_groups; ++g) {
        const float* qg = q + g * kGroupSize;
        float acc = 0.0f;
        for (std::uint32_t i = 0U; i < kGroupSize; ++i) acc += qg[i];
        out_q_sum[g] = acc;
    }
}

// Q*K dot product for one group of 64 using pre-folded b' and precomputed q_sum.
// Note: q_g . (s * m(k_u8) + b') = s * (q_g . m(k_u8)) + b' * q_sum.
inline float qk_dot_group64_folded_cpu(
    const float* q64,
    float q_sum,
    const std::uint8_t* k_codes64,
    const GroupMeta& k_meta) noexcept {
    const float scale = f16_bits_to_f32(k_meta.scale_f16);
    const float b_folded = f16_bits_to_f32(k_meta.b_folded_f16);
    float dot = 0.0f;
    for (std::uint32_t i = 0U; i < kGroupSize; ++i) {
        dot += q64[i] * magic_u8_to_f32(k_codes64[i]);
    }
    return scale * dot + b_folded * q_sum;
}

// Q*K dot product for one group of 64 using standard per-element dequantization (reference).
inline float qk_dot_group64_standard_cpu(
    const float* q64,
    const std::uint8_t* k_codes64,
    const GroupMeta& k_meta) noexcept {
    const float scale = f16_bits_to_f32(k_meta.scale_f16);
    const float b_folded = f16_bits_to_f32(k_meta.b_folded_f16);
    const float bias = unfold_bias_f32(b_folded, scale);
    float dot = 0.0f;
    for (std::uint32_t i = 0U; i < kGroupSize; ++i) {
        dot += q64[i] * dequant_standard_f32(k_codes64[i], scale, bias);
    }
    return dot;
}

// Full Q*K dot product over all groups of a key row [head_dim].
inline float qk_dot_row_folded_cpu(
    const float* q,
    const float* q_sum,
    const std::uint8_t* k_codes,
    const GroupMeta* k_meta,
    std::uint32_t head_dim,
    float q_scale = 1.0f) noexcept {
    const std::uint32_t n_groups = groups_for_dim(head_dim);
    float total = 0.0f;
    for (std::uint32_t g = 0U; g < n_groups; ++g) {
        total += qk_dot_group64_folded_cpu(q + g * kGroupSize, q_sum[g], k_codes + g * kGroupSize, k_meta[g]);
    }
    return total * q_scale;
}

// V accumulation for one group of 64 over n_tokens:
// Accumulates O_bias_acc = sum_t(p_t * b'_t) in a SINGLE scalar per group and adds it
// ONCE at the epilogue.
inline void pv_accum_group64_folded_cpu(
    const float* probs,
    const std::uint8_t* v_codes,
    const GroupMeta* v_meta,
    std::uint32_t n_tokens,
    std::uint32_t code_row_stride,
    std::uint32_t meta_row_stride,
    std::uint32_t group_idx,
    float* out_o64) noexcept {
    float acc[kGroupSize]{};
    float o_bias_acc = 0.0f;

    for (std::uint32_t t = 0U; t < n_tokens; ++t) {
        const float p = probs[t];
        const GroupMeta m = v_meta[static_cast<std::size_t>(t) * meta_row_stride + group_idx];
        const float scale = f16_bits_to_f32(m.scale_f16);
        const float b_folded = f16_bits_to_f32(m.b_folded_f16);
        const float ps = p * scale;
        o_bias_acc += p * b_folded;

        const std::uint8_t* v_row =
            v_codes + static_cast<std::size_t>(t) * code_row_stride + group_idx * kGroupSize;
        for (std::uint32_t d = 0U; d < kGroupSize; ++d) {
            acc[d] += ps * magic_u8_to_f32(v_row[d]);
        }
    }

    // Single scalar bias add per group in the epilogue.
    for (std::uint32_t d = 0U; d < kGroupSize; ++d) {
        out_o64[d] = acc[d] + o_bias_acc;
    }
}

// Standard per-element V accumulation reference (for numerical equivalence checks).
inline void pv_accum_group64_standard_cpu(
    const float* probs,
    const std::uint8_t* v_codes,
    const GroupMeta* v_meta,
    std::uint32_t n_tokens,
    std::uint32_t code_row_stride,
    std::uint32_t meta_row_stride,
    std::uint32_t group_idx,
    float* out_o64) noexcept {
    float acc[kGroupSize]{};
    for (std::uint32_t t = 0U; t < n_tokens; ++t) {
        const float p = probs[t];
        const GroupMeta m = v_meta[static_cast<std::size_t>(t) * meta_row_stride + group_idx];
        const float scale = f16_bits_to_f32(m.scale_f16);
        const float b_folded = f16_bits_to_f32(m.b_folded_f16);
        const float bias = unfold_bias_f32(b_folded, scale);

        const std::uint8_t* v_row =
            v_codes + static_cast<std::size_t>(t) * code_row_stride + group_idx * kGroupSize;
        for (std::uint32_t d = 0U; d < kGroupSize; ++d) {
            acc[d] += p * dequant_standard_f32(v_row[d], scale, bias);
        }
    }
    for (std::uint32_t d = 0U; d < kGroupSize; ++d) {
        out_o64[d] = acc[d];
    }
}

inline void pv_accum_rows_folded_cpu(
    const float* probs,
    const std::uint8_t* v_codes,
    const GroupMeta* v_meta,
    std::uint32_t n_tokens,
    std::uint32_t head_dim,
    float* out_o) noexcept {
    const std::uint32_t n_groups = groups_for_dim(head_dim);
    for (std::uint32_t g = 0U; g < n_groups; ++g) {
        pv_accum_group64_folded_cpu(probs, v_codes, v_meta, n_tokens, head_dim, n_groups, g, out_o + g * kGroupSize);
    }
}

// ----------------------------------------------------------------------------
// Dual-backend CUDA / HIP device kernels (no SDK headers required)
// ----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(__HIPCC__)

namespace detail {

__device__ __forceinline__ float warp_reduce_sum(float val) noexcept {
#if defined(__HIPCC__)
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset, 32);
    }
#else
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffU, val, offset);
    }
#endif
    return val;
}

}  // namespace detail

// Quantize [n_rows, head_dim] FP32 -> Affine-Folded KV8 (68 bytes/group of 64).
// One block per group (64 threads per block, 1 element per thread).
// Computes and stores pre-folded b' = bias - 1024.0 * scale once at write time.
template <int = 0>
__global__ __launch_bounds__(kGroupSize) void quantize_affine_folded_kv8_kernel(
    const float* __restrict__ src,
    std::uint32_t n_groups_total,
    std::uint8_t* __restrict__ out_codes,
    GroupMeta* __restrict__ out_meta) {
    const std::uint32_t g = blockIdx.x;
    if (g >= n_groups_total) return;

    __shared__ float s_min[kGroupSize];
    __shared__ float s_max[kGroupSize];

    const std::uint32_t tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(g) * kGroupSize;
    const float v = src[base + tid];
    s_min[tid] = v;
    s_max[tid] = v;
    __syncthreads();

    for (std::uint32_t stride = kGroupSize >> 1U; stride > 0U; stride >>= 1U) {
        if (tid < stride) {
            if (s_min[tid + stride] < s_min[tid]) s_min[tid] = s_min[tid + stride];
            if (s_max[tid + stride] > s_max[tid]) s_max[tid] = s_max[tid + stride];
        }
        __syncthreads();
    }

    const float vmin = s_min[0];
    const float vmax = s_max[0];
    const float range = vmax - vmin;
    const float raw_scale = (range > 0.0f) ? (range / 255.0f) : 0.0f;
    const std::uint16_t scale_f16 = f32_to_f16_bits(raw_scale);
    const float scale_q = f16_bits_to_f32(scale_f16);

    const std::uint8_t code = (scale_q > 0.0f) ? clamp_round_u8((v - vmin) / scale_q) : 0U;
    out_codes[base + tid] = code;

    if (tid == 0U) {
        const float b_folded = fold_bias_f32(vmin, scale_q);
        out_meta[g] = GroupMeta{scale_f16, f32_to_f16_bits(b_folded)};
    }
}

// Precompute Q_sum per group of 64 for Q*K decode scoring.
// Launch with grid = (n_queries * n_groups), block = (64).
template <int = 0>
__global__ __launch_bounds__(kGroupSize) void precompute_q_sum_g64_kernel(
    const float* __restrict__ q,
    std::uint32_t n_groups_total,
    float* __restrict__ out_q_sum) {
    const std::uint32_t g = blockIdx.x;
    if (g >= n_groups_total) return;

    __shared__ float s_sum[kGroupSize];
    const std::uint32_t tid = threadIdx.x;
    s_sum[tid] = q[static_cast<std::size_t>(g) * kGroupSize + tid];
    __syncthreads();

    for (std::uint32_t stride = kGroupSize >> 1U; stride > 0U; stride >>= 1U) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    if (tid == 0U) out_q_sum[g] = s_sum[0];
}

// Decode Q*K score kernel using pre-folded b' and precomputed q_sum.
// Launch with grid = (n_tokens), block = (32) (1 warp per token).
template <int = 0>
__global__ __launch_bounds__(32) void qk_dot_affine_folded_kv8_kernel(
    const float* __restrict__ q,
    const float* __restrict__ q_sum,
    const std::uint8_t* __restrict__ k_codes,
    const GroupMeta* __restrict__ k_meta,
    std::uint32_t n_tokens,
    std::uint32_t head_dim,
    float q_scale,
    float* __restrict__ out_scores) {
    const std::uint32_t t = blockIdx.x;
    if (t >= n_tokens) return;

    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t n_groups = groups_for_dim(head_dim);
    const std::uint8_t* k_row = k_codes + static_cast<std::size_t>(t) * head_dim;
    const GroupMeta* m_row = k_meta + static_cast<std::size_t>(t) * n_groups;

    float total = 0.0f;
    for (std::uint32_t g = 0U; g < n_groups; ++g) {
        const std::uint32_t base = g * kGroupSize;
        const float p0 = q[base + lane] * magic_u8_to_f32(k_row[base + lane]);
        const float p1 = q[base + lane + 32U] * magic_u8_to_f32(k_row[base + lane + 32U]);
        const float dot = detail::warp_reduce_sum(p0 + p1);
        if (lane == 0U) {
            const GroupMeta m = m_row[g];
            const float scale = f16_bits_to_f32(m.scale_f16);
            const float b_folded = f16_bits_to_f32(m.b_folded_f16);
            total += scale * dot + b_folded * q_sum[g];
        }
    }
    if (lane == 0U) {
        out_scores[t] = total * q_scale;
    }
}

// Decode V accumulation kernel with epilogue-factored scalar O_bias_acc per group of 64.
// Launch with grid = (n_groups), block = (64) (1 thread per output dim in the group).
// Accumulates O_bias_acc = sum_t(p_t * b'_t) in a single scalar and adds it ONCE at the end.
template <int = 0>
__global__ __launch_bounds__(kGroupSize) void pv_accum_affine_folded_kv8_kernel(
    const float* __restrict__ probs,
    const std::uint8_t* __restrict__ v_codes,
    const GroupMeta* __restrict__ v_meta,
    std::uint32_t n_tokens,
    std::uint32_t head_dim,
    float* __restrict__ out_o) {
    const std::uint32_t g = blockIdx.x;
    const std::uint32_t n_groups = groups_for_dim(head_dim);
    if (g >= n_groups) return;

    const std::uint32_t d = threadIdx.x;
    const std::uint32_t col = g * kGroupSize + d;

    float acc = 0.0f;
    float o_bias_acc = 0.0f;

    for (std::uint32_t t = 0U; t < n_tokens; ++t) {
        const float p = probs[t];
        const GroupMeta m = v_meta[static_cast<std::size_t>(t) * n_groups + g];
        const float scale = f16_bits_to_f32(m.scale_f16);
        const float b_folded = f16_bits_to_f32(m.b_folded_f16);
        o_bias_acc += p * b_folded;
        acc += (p * scale) * magic_u8_to_f32(v_codes[static_cast<std::size_t>(t) * head_dim + col]);
    }

    // Single scalar bias add per group in the epilogue.
    out_o[col] = acc + o_bias_acc;
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace strix::attn_core::affine_folded_kv8

#undef STRIX_AFKV8_HD
