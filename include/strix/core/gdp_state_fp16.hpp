#pragma once
// Portable, header-only IEEE 754 binary16 (FP16) Round-to-Nearest-Even (RNE) GDP state helper.
//
// Designed for storing recurrent GDP (Gated Delta Product) state in FP16 while performing all
// recurrence accumulation in FP32, cutting GDP state VRAM footprint and DRAM bandwidth by 2x
// (e.g. 8 bytes/lane = two uint32_t / half2 pairs vs 16 bytes/lane = float4 for K=128 in
// `gdp_state_recur_multislot_reg_kernel`).
//
// Exact semantics:
//   - Load: FP16 state bits -> exact FP32 value (no precision loss; every finite FP16 value is
//     exactly representable in FP32).
//   - Compute: FP32 accumulate `fmaf(decay, state_f32, delta)` (or full multi-reflection GDP
//     recurrence `s *= retain; s = fmaf(k_r, (v_r - dot(k_r, s)) * inv_beta_r, s)` in FP32).
//   - Store: FP32 -> IEEE 754 binary16 Round-to-Nearest-Even (RNE), handling normals, subnormals,
//     exact ties-to-even, +/-0.0, +/-Inf, NaN, and optional finite-overflow clamping to +/-65504.0f.
//
// Portability:
//   - Zero CUDA/HIP hard dependencies in CPU builds.
//   - CUDA device (`__CUDA_ARCH__`): `__float2half_rn` / `__half2float` / `__floats2half2_rn` /
//     `__half22float2` via `<cuda_fp16.h>`.
//   - HIP device (`__HIP_DEVICE_COMPILE__`): hardware `_Float16` RNE conversions.
//   - CPU / host fallback: bit-exact software IEEE 754 binary16 RNE matching hardware bit-for-bit
//     on all non-NaN inputs across MSVC, GCC, and Clang.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#elif defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_GDP_FP16_HD __host__ __device__
#define STRIX_GDP_FP16_FI __host__ __device__ __forceinline__
#else
#define STRIX_GDP_FP16_HD
#define STRIX_GDP_FP16_FI inline
#endif

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (!defined(_MSC_VER) || defined(__clang__)))
#define STRIX_GDP_FP16_COPY __builtin_memcpy
#else
#define STRIX_GDP_FP16_COPY std::memcpy
#endif

namespace strix::core {

// ---- IEEE 754 binary16 constants ----

inline constexpr std::uint16_t kFp16PosZeroBits = 0x0000U;
inline constexpr std::uint16_t kFp16NegZeroBits = 0x8000U;
inline constexpr std::uint16_t kFp16MinSubnormalBits = 0x0001U;  // 2^-24
inline constexpr std::uint16_t kFp16MaxSubnormalBits = 0x03FFU;  // 1023 * 2^-24
inline constexpr std::uint16_t kFp16MinNormalBits = 0x0400U;     // 2^-14
inline constexpr std::uint16_t kFp16OneBits = 0x3C00U;           // 1.0f
inline constexpr std::uint16_t kFp16MaxFiniteBits = 0x7BFFU;     // 65504.0f
inline constexpr std::uint16_t kFp16PosInfBits = 0x7C00U;        // +Inf
inline constexpr std::uint16_t kFp16NegInfBits = 0xFC00U;        // -Inf
inline constexpr std::uint16_t kFp16CanonicalQNaNBits = 0x7E00U; // +qNaN

inline constexpr float kFp16MaxFinite = 65504.0F;
// Smallest magnitude that rounds to +/-Inf under binary16 RNE: 65504 + 16 = 65520 (0x477FF000).
inline constexpr float kFp16OverflowThresholdRne = 65520.0F;

namespace detail {

inline constexpr std::uint32_t kFp32OverflowThresholdRneBits = 0x477FF000U;
inline constexpr std::uint32_t kFp32PosInfBits = 0x7F800000U;

[[nodiscard]] STRIX_GDP_FP16_FI std::uint32_t float_to_bits(float f) noexcept {
    std::uint32_t bits = 0U;
    STRIX_GDP_FP16_COPY(&bits, &f, sizeof(bits));
    return bits;
}

[[nodiscard]] STRIX_GDP_FP16_FI float bits_to_float(std::uint32_t bits) noexcept {
    float f = 0.0F;
    STRIX_GDP_FP16_COPY(&f, &bits, sizeof(f));
    return f;
}

[[nodiscard]] STRIX_GDP_FP16_FI float fma_f32(float a, float b, float c) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::fmaf(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

}  // namespace detail

// ---- Classification helpers ----

[[nodiscard]] STRIX_GDP_FP16_HD constexpr bool fp16_is_nan(std::uint16_t h) noexcept {
    return (h & 0x7FFFU) > kFp16PosInfBits;
}

[[nodiscard]] STRIX_GDP_FP16_HD constexpr bool fp16_is_inf(std::uint16_t h) noexcept {
    return (h & 0x7FFFU) == kFp16PosInfBits;
}

[[nodiscard]] STRIX_GDP_FP16_HD constexpr bool fp16_is_finite(std::uint16_t h) noexcept {
    return (h & 0x7FFFU) < kFp16PosInfBits;
}

[[nodiscard]] STRIX_GDP_FP16_HD constexpr bool fp16_signbit(std::uint16_t h) noexcept {
    return (h & 0x8000U) != 0U;
}

// ---- Storage / bandwidth geometry helpers ----

[[nodiscard]] STRIX_GDP_FP16_HD constexpr std::size_t gdp_fp32_state_bytes(std::size_t elements) noexcept {
    return elements * sizeof(float);
}

[[nodiscard]] STRIX_GDP_FP16_HD constexpr std::size_t gdp_fp16_state_bytes(std::size_t elements) noexcept {
    return elements * sizeof(std::uint16_t);
}

[[nodiscard]] STRIX_GDP_FP16_HD constexpr std::size_t gdp_fp16_pair_count(std::size_t elements) noexcept {
    return elements / 2U;
}

// ---- Portable bit-exact IEEE 754 binary16 RNE conversion ----

// Converts FP32 -> IEEE 754 binary16 bits using exact Round-to-Nearest-Even (RNE).
// When `clamp_overflow` is true, finite inputs whose rounded magnitude exceeds 65504.0f
// (i.e. |f| >= 65520.0f) clamp to +/-65504.0f (0x7BFF / 0xFBFF) instead of overflowing to +/-Inf.
// Non-finite inputs (+/-Inf, NaN) remain non-finite in both modes.
[[nodiscard]] STRIX_GDP_FP16_FI std::uint16_t fp32_to_fp16_rne_cpu(
    float f, bool clamp_overflow = false) noexcept {
    const std::uint32_t x = detail::float_to_bits(f);
    const std::uint32_t sign = (x >> 16U) & 0x8000U;
    const std::uint32_t exp32 = (x >> 23U) & 0xFFU;
    const std::uint32_t mant32 = x & 0x007FFFFFU;

    // Inf or NaN.
    if (exp32 == 0xFFU) {
        if (mant32 == 0U) {
            return static_cast<std::uint16_t>(sign | kFp16PosInfBits);
        }
        return static_cast<std::uint16_t>(sign | kFp16CanonicalQNaNBits);
    }

    // Rebias exponent from FP32 (bias 127) to FP16 (bias 15): exp = exp32 - 112.
    const int exp = static_cast<int>(exp32) - 112;

    // Strictly overflows FP16 finite range (|f| >= 65536.0f).
    if (exp >= 31) {
        return static_cast<std::uint16_t>(
            sign | (clamp_overflow ? kFp16MaxFiniteBits : kFp16PosInfBits));
    }

    // Subnormal FP16 or underflow to signed zero (|f| < 2^-14).
    if (exp <= 0) {
        // |f| < 2^-25 strictly rounds to signed zero; |f| == 2^-25 is handled at exp == -10.
        if (exp < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        const std::uint32_t full = mant32 | 0x00800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);  // in [14, 24]
        std::uint32_t half = full >> shift;
        const std::uint32_t rem = full & ((1U << shift) - 1U);
        const std::uint32_t mid = 1U << (shift - 1U);
        if (rem > mid || (rem == mid && (half & 1U) != 0U)) {
            ++half;  // Carry from 0x03FF -> 0x0400 seamlessly yields min normal 2^-14.
        }
        return static_cast<std::uint16_t>(sign | half);
    }

    // Normal FP16 range (exp in [1, 30]).
    std::uint32_t half = (static_cast<std::uint32_t>(exp) << 10U) | (mant32 >> 13U);
    const std::uint32_t rem = mant32 & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (half & 1U) != 0U)) {
        ++half;
    }
    if (clamp_overflow && half >= kFp16PosInfBits) {
        half = kFp16MaxFiniteBits;
    }
    return static_cast<std::uint16_t>(sign | half);
}

// Converts IEEE 754 binary16 bits -> exact FP32 value using pure integer bit manipulation
// (immune to FTZ/DAZ modes).
[[nodiscard]] STRIX_GDP_FP16_FI float fp16_to_fp32_cpu(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16U;
    const std::uint32_t exp16 = (static_cast<std::uint32_t>(h) >> 10U) & 0x1FU;
    const std::uint32_t mant16 = static_cast<std::uint32_t>(h) & 0x03FFU;

    std::uint32_t bits = 0U;
    if (exp16 == 0U) {
        if (mant16 == 0U) {
            bits = sign;
        } else {
            // Normalize subnormal mant16 * 2^-24 into FP32 normal form.
            std::uint32_t m = mant16;
            std::uint32_t e = 113U;
            while ((m & 0x0400U) == 0U) {
                m <<= 1U;
                --e;
            }
            bits = sign | (e << 23U) | ((m & 0x03FFU) << 13U);
        }
    } else if (exp16 == 31U) {
        if (mant16 == 0U) {
            bits = sign | detail::kFp32PosInfBits;
        } else {
            bits = sign | 0x7FC00000U | (mant16 << 13U);
        }
    } else {
        bits = sign | ((exp16 + 112U) << 23U) | (mant16 << 13U);
    }
    return detail::bits_to_float(bits);
}

// ---- Platform-dispatched FP32 <-> FP16 RNE conversion ----

[[nodiscard]] STRIX_GDP_FP16_FI std::uint16_t fp32_to_fp16_rne(
    float f, bool clamp_overflow = false) noexcept {
#if defined(__CUDA_ARCH__)
    if (clamp_overflow) {
        const std::uint32_t bits = detail::float_to_bits(f);
        const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
        if (abs_bits >= detail::kFp32OverflowThresholdRneBits &&
            abs_bits < detail::kFp32PosInfBits) {
            return static_cast<std::uint16_t>(((bits >> 16U) & 0x8000U) | kFp16MaxFiniteBits);
        }
    }
    return static_cast<std::uint16_t>(__half_as_ushort(__float2half_rn(f)));
#elif defined(__HIP_DEVICE_COMPILE__)
    if (clamp_overflow) {
        const std::uint32_t bits = detail::float_to_bits(f);
        const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
        if (abs_bits >= detail::kFp32OverflowThresholdRneBits &&
            abs_bits < detail::kFp32PosInfBits) {
            return static_cast<std::uint16_t>(((bits >> 16U) & 0x8000U) | kFp16MaxFiniteBits);
        }
    }
    const _Float16 h = static_cast<_Float16>(f);
    std::uint16_t out = 0U;
    STRIX_GDP_FP16_COPY(&out, &h, sizeof(out));
    return out;
#else
    return fp32_to_fp16_rne_cpu(f, clamp_overflow);
#endif
}

[[nodiscard]] STRIX_GDP_FP16_FI float fp16_to_fp32(std::uint16_t h) noexcept {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
#elif defined(__HIP_DEVICE_COMPILE__)
    _Float16 hv = static_cast<_Float16>(0.0F);
    STRIX_GDP_FP16_COPY(&hv, &h, sizeof(hv));
    return static_cast<float>(hv);
#else
    return fp16_to_fp32_cpu(h);
#endif
}

// ---- Paired (half2 / uint32_t) and Quad (64-bit) pack/unpack & load/store helpers ----

struct Fp32Pair {
    float lo = 0.0F;
    float hi = 0.0F;
};

struct Fp32Quad {
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
    float w = 0.0F;
};

// Packed 4x FP16 state chunk (8 bytes vs 16 bytes for float4 -> 2x VRAM & bandwidth reduction,
// matching the 4-element-per-lane layout of `gdp_state_recur_multislot_reg_kernel`).
struct alignas(8) Fp16x4 {
    std::uint32_t lo_pair = 0U;
    std::uint32_t hi_pair = 0U;
};

static_assert(sizeof(Fp16x4) == 8U, "Fp16x4 must be 8 bytes (2x smaller than float4)");
static_assert(sizeof(Fp32Quad) == 16U, "Fp32Quad must be 16 bytes");

[[nodiscard]] STRIX_GDP_FP16_HD constexpr std::uint32_t pack_fp16x2_bits(
    std::uint16_t lo, std::uint16_t hi) noexcept {
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
}

[[nodiscard]] STRIX_GDP_FP16_HD constexpr std::uint16_t unpack_fp16x2_lo(
    std::uint32_t packed) noexcept {
    return static_cast<std::uint16_t>(packed & 0xFFFFU);
}

[[nodiscard]] STRIX_GDP_FP16_HD constexpr std::uint16_t unpack_fp16x2_hi(
    std::uint32_t packed) noexcept {
    return static_cast<std::uint16_t>(packed >> 16U);
}

[[nodiscard]] STRIX_GDP_FP16_FI std::uint32_t pack_fp32x2_to_fp16x2_rne(
    float lo, float hi, bool clamp_overflow = false) noexcept {
#if defined(__CUDA_ARCH__)
    if (!clamp_overflow) {
        const __half2 h2 = __floats2half2_rn(lo, hi);
        std::uint32_t bits = 0U;
        STRIX_GDP_FP16_COPY(&bits, &h2, sizeof(bits));
        return bits;
    }
#endif
    return pack_fp16x2_bits(fp32_to_fp16_rne(lo, clamp_overflow),
                            fp32_to_fp16_rne(hi, clamp_overflow));
}

[[nodiscard]] STRIX_GDP_FP16_FI Fp32Pair unpack_fp16x2_to_fp32x2(std::uint32_t packed) noexcept {
#if defined(__CUDA_ARCH__)
    __half2 h2;
    STRIX_GDP_FP16_COPY(&h2, &packed, sizeof(h2));
    const ::float2 f2 = __half22float2(h2);
    return Fp32Pair{f2.x, f2.y};
#else
    return Fp32Pair{fp16_to_fp32(unpack_fp16x2_lo(packed)),
                    fp16_to_fp32(unpack_fp16x2_hi(packed))};
#endif
}

[[nodiscard]] STRIX_GDP_FP16_FI Fp16x4 pack_fp32x4_to_fp16x4_rne(
    const Fp32Quad& q, bool clamp_overflow = false) noexcept {
    return Fp16x4{pack_fp32x2_to_fp16x2_rne(q.x, q.y, clamp_overflow),
                  pack_fp32x2_to_fp16x2_rne(q.z, q.w, clamp_overflow)};
}

[[nodiscard]] STRIX_GDP_FP16_FI Fp32Quad unpack_fp16x4_to_fp32x4(Fp16x4 packed) noexcept {
    const Fp32Pair lo = unpack_fp16x2_to_fp32x2(packed.lo_pair);
    const Fp32Pair hi = unpack_fp16x2_to_fp32x2(packed.hi_pair);
    return Fp32Quad{lo.lo, lo.hi, hi.lo, hi.hi};
}

// Strict-aliasing-safe 32-bit paired load/store on uint16_t buffers.
[[nodiscard]] STRIX_GDP_FP16_FI std::uint32_t load_fp16x2_bits(
    const std::uint16_t* ptr) noexcept {
    std::uint32_t packed = 0U;
    STRIX_GDP_FP16_COPY(&packed, ptr, sizeof(packed));
    return packed;
}

STRIX_GDP_FP16_FI void store_fp16x2_bits(std::uint16_t* ptr, std::uint32_t packed) noexcept {
    STRIX_GDP_FP16_COPY(ptr, &packed, sizeof(packed));
}

[[nodiscard]] STRIX_GDP_FP16_FI Fp32Pair load_fp16x2_f32(const std::uint16_t* ptr) noexcept {
    return unpack_fp16x2_to_fp32x2(load_fp16x2_bits(ptr));
}

STRIX_GDP_FP16_FI void store_fp16x2_rne(
    std::uint16_t* ptr, float lo, float hi, bool clamp_overflow = false) noexcept {
    store_fp16x2_bits(ptr, pack_fp32x2_to_fp16x2_rne(lo, hi, clamp_overflow));
}

[[nodiscard]] STRIX_GDP_FP16_FI Fp32Pair load_fp16x2_f32(
    const std::uint32_t* pairs, std::size_t pair_index) noexcept {
    return unpack_fp16x2_to_fp32x2(pairs[pair_index]);
}

STRIX_GDP_FP16_FI void store_fp16x2_rne(
    std::uint32_t* pairs,
    std::size_t pair_index,
    float lo,
    float hi,
    bool clamp_overflow = false) noexcept {
    pairs[pair_index] = pack_fp32x2_to_fp16x2_rne(lo, hi, clamp_overflow);
}

// Strict-aliasing-safe 64-bit quad load/store (4 FP16 elements = 8 bytes).
[[nodiscard]] STRIX_GDP_FP16_FI Fp16x4 load_fp16x4_bits(const std::uint16_t* ptr) noexcept {
    Fp16x4 packed{};
    STRIX_GDP_FP16_COPY(static_cast<void*>(&packed), ptr, sizeof(packed));
    return packed;
}

STRIX_GDP_FP16_FI void store_fp16x4_bits(std::uint16_t* ptr, Fp16x4 packed) noexcept {
    STRIX_GDP_FP16_COPY(ptr, &packed, sizeof(packed));
}

[[nodiscard]] STRIX_GDP_FP16_FI Fp32Quad load_fp16x4_f32(const std::uint16_t* ptr) noexcept {
    return unpack_fp16x4_to_fp32x4(load_fp16x4_bits(ptr));
}

STRIX_GDP_FP16_FI void store_fp16x4_rne(
    std::uint16_t* ptr, const Fp32Quad& q, bool clamp_overflow = false) noexcept {
    store_fp16x4_bits(ptr, pack_fp32x4_to_fp16x4_rne(q, clamp_overflow));
}

#if defined(__CUDACC__) || defined(__HIPCC__)

[[nodiscard]] STRIX_GDP_FP16_FI std::uint32_t half2_to_u32(__half2 h2) noexcept {
    std::uint32_t bits = 0U;
    STRIX_GDP_FP16_COPY(&bits, &h2, sizeof(bits));
    return bits;
}

[[nodiscard]] STRIX_GDP_FP16_FI __half2 u32_to_half2(std::uint32_t bits) noexcept {
    __half2 h2;
    STRIX_GDP_FP16_COPY(&h2, &bits, sizeof(h2));
    return h2;
}

[[nodiscard]] STRIX_GDP_FP16_FI ::float2 load_half2_f32(const __half2* ptr) noexcept {
    const Fp32Pair p = unpack_fp16x2_to_fp32x2(half2_to_u32(*ptr));
    return ::make_float2(p.lo, p.hi);
}

STRIX_GDP_FP16_FI void store_half2_rne(
    __half2* ptr, ::float2 v, bool clamp_overflow = false) noexcept {
    *ptr = u32_to_half2(pack_fp32x2_to_fp16x2_rne(v.x, v.y, clamp_overflow));
}

// 64-bit load/store of 2x half2 <-> float4 (direct drop-in for 4-elem/lane GDP kernels).
[[nodiscard]] STRIX_GDP_FP16_FI ::float4 load_half2x2_f32(const __half2* ptr) noexcept {
    Fp16x4 packed{};
    STRIX_GDP_FP16_COPY(&packed, ptr, sizeof(packed));
    const Fp32Quad q = unpack_fp16x4_to_fp32x4(packed);
    return ::make_float4(q.x, q.y, q.z, q.w);
}

STRIX_GDP_FP16_FI void store_half2x2_rne(
    __half2* ptr, ::float4 v, bool clamp_overflow = false) noexcept {
    const Fp16x4 packed =
        pack_fp32x4_to_fp16x4_rne(Fp32Quad{v.x, v.y, v.z, v.w}, clamp_overflow);
    STRIX_GDP_FP16_COPY(ptr, &packed, sizeof(packed));
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

// ---- GDP recurrence step helpers (FP32 accumulate, FP16-RNE store) ----

// Single-element GDP state recurrence step:
//   state_next = RNE_FP16(fmaf(decay, float(state_bits), delta))
[[nodiscard]] STRIX_GDP_FP16_FI std::uint16_t gdp_state_step_fp16_rne(
    std::uint16_t state_bits,
    float decay,
    float delta,
    bool clamp_overflow = false) noexcept {
    const float state_f32 = fp16_to_fp32(state_bits);
    const float next_f32 = detail::fma_f32(decay, state_f32, delta);
    return fp32_to_fp16_rne(next_f32, clamp_overflow);
}

// Paired (2-element, 32-bit) GDP state recurrence step sharing scalar head decay.
[[nodiscard]] STRIX_GDP_FP16_FI std::uint32_t gdp_state_step_fp16x2_rne(
    std::uint32_t state_pair,
    float decay,
    float delta_lo,
    float delta_hi,
    bool clamp_overflow = false) noexcept {
    const Fp32Pair s = unpack_fp16x2_to_fp32x2(state_pair);
    const float next_lo = detail::fma_f32(decay, s.lo, delta_lo);
    const float next_hi = detail::fma_f32(decay, s.hi, delta_hi);
    return pack_fp32x2_to_fp16x2_rne(next_lo, next_hi, clamp_overflow);
}

// Quad (4-element, 64-bit) GDP state recurrence step matching 4-element-per-lane layout.
[[nodiscard]] STRIX_GDP_FP16_FI Fp16x4 gdp_state_step_fp16x4_rne(
    Fp16x4 state_quad,
    float decay,
    const Fp32Quad& delta,
    bool clamp_overflow = false) noexcept {
    const Fp32Quad s = unpack_fp16x4_to_fp32x4(state_quad);
    const Fp32Quad next{
        detail::fma_f32(decay, s.x, delta.x),
        detail::fma_f32(decay, s.y, delta.y),
        detail::fma_f32(decay, s.z, delta.z),
        detail::fma_f32(decay, s.w, delta.w),
    };
    return pack_fp32x4_to_fp16x4_rne(next, clamp_overflow);
}

// Full R-reflection GDP state row recurrence matching `gdp_state_recur_multislot_reg_kernel`:
//   1. Load row `state_row[0..K-1]` from FP16 (paired uint32_t loads) into FP32 registers.
//   2. Decay: `s[i] *= retain`.
//   3. For each reflection r in [0, R):
//        dot = sum_i k_r[i] * s[i]
//        d   = (v_r - dot) * inv_beta[r]
//        s[i] = fmaf(k_r[i], d, s[i])
//   4. Readout: `a = sum_i q[i] * s[i]`.
//   5. Store `s[0..K-1]` back to `state_row` via paired FP16-RNE stores.
// Returns the unscaled attention dot `a` (caller applies `inv_sqrt_k * silu(gate)`).
template <std::size_t K>
[[nodiscard]] STRIX_GDP_FP16_HD inline float gdp_state_row_recur_fp16_rne(
    std::uint16_t* state_row,
    const float* q,
    const float* k_reflections,  // R * K contiguous
    const float* v_reflections,  // R values for this v-channel
    const float* inv_beta,       // R values
    std::size_t reflections,
    float retain,
    bool clamp_overflow = false) noexcept {
    static_assert((K % 2U) == 0U, "GDP state row width K must be even for paired FP16 I/O");

    float s[K];
    for (std::size_t i = 0U; i < K; i += 2U) {
        const Fp32Pair p = load_fp16x2_f32(state_row + i);
        s[i] = p.lo * retain;
        s[i + 1U] = p.hi * retain;
    }

    for (std::size_t r = 0U; r < reflections; ++r) {
        const float* kr = k_reflections + r * K;
        float dot = 0.0F;
        for (std::size_t i = 0U; i < K; ++i) {
            dot = detail::fma_f32(kr[i], s[i], dot);
        }
        const float d = (v_reflections[r] - dot) * inv_beta[r];
        for (std::size_t i = 0U; i < K; ++i) {
            s[i] = detail::fma_f32(kr[i], d, s[i]);
        }
    }

    float a = 0.0F;
    for (std::size_t i = 0U; i < K; i += 2U) {
        a = detail::fma_f32(q[i], s[i], a);
        a = detail::fma_f32(q[i + 1U], s[i + 1U], a);
        store_fp16x2_rne(state_row + i, s[i], s[i + 1U], clamp_overflow);
    }
    return a;
}

}  // namespace strix::core

#undef STRIX_GDP_FP16_HD
#undef STRIX_GDP_FP16_FI
#undef STRIX_GDP_FP16_COPY
