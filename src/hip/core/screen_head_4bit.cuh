#pragma once
// Reusable 4-bit Screened LM Head (RaBitQ-style signed 4-bit packing with per-block
// BF16 scale + rigorous Cauchy-Schwarz residual/amplitude bounds) for Wave32 HIP
// and verifiable CPU reference.
//
// Why 4-bit over 2-bit for exact Q8_0 candidate screening:
//   Each 32-element block stores 16 bytes of offset-binary 4-bit codes (q in [-8, +7],
//   nibble = q + 8) plus one 2-byte BF16 scale (0.5625 bytes/elem vs 0.3125 for 2-bit).
//   Because the quantization step shrinks from max/1 (2-bit) to max/7 (4-bit), the
//   per-row residual R_i = ||w_i - w_hat_i||_2 drops by ~4x-5x. The exact interval
//     L_i = y_hat_i - e_i <= y_i <= U_i = y_hat_i + e_i,
//     e_i = nx * (R_i + gamma(2n) * A_i) * margin + abs_slack
//   tightens proportionally, cutting exact Q8_0 pass-2 candidates by ~4x vs 2-bit
//   while remaining 100% bit-exact for greedy argmax (FP32 identity transform).
//
// Row layout (matches gfx1151 16-byte alignment & 2048-byte bank-conflict rule):
//   [codes: width/2 bytes (width/8 uint32_t words, 8 nibbles/word)]
//   [scales: (width/32)*2 bytes (BF16 scale per 32-element block)]
//   [padding: rounded up to 16 bytes; +16 if row_bytes % 2048 == 0]
//
// Layering:
//   - No model headers, no raw getenv, no atomic spin-waits.
//   - Works as a pure CPU header when compiled without __HIPCC__.
//   - Exposes Wave32 HIP kernels (prep, pass1, ballot-compacted compact) under __HIPCC__.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace strix::hip::core::screen_head_4bit {

inline constexpr unsigned kBlock = 32U;             // elements per scale (matches Q8_0 and Wave32)
inline constexpr unsigned kUnit = 8U;               // elements per uint32_t load (8 nibbles)
inline constexpr unsigned kUnitsPerBlock = 4U;      // kBlock / kUnit
inline constexpr int kBias = 8;                     // offset-binary bias: nibble = q + 8
inline constexpr int kQMin = -8;
inline constexpr int kQMax = 7;
inline constexpr unsigned kCompactThreads = 256U;
inline constexpr unsigned kPass1Waves = 8U;         // 8 Wave32s = 256 threads per block
inline constexpr unsigned kPass2Threads = 512U;     // 16 Wave32s per block for single-CTA pass-2 argmax
inline constexpr unsigned kAllRows = 0xffffffffU;
inline constexpr unsigned kMaxWidth = 8192U;        // x staged in LDS (<= 32 KiB)
inline constexpr float kOverflowGuard = 1.0e37F;

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SH4_HD __host__ __device__ inline
#else
#define STRIX_SH4_HD inline
#endif

// Portable bit casts (safe in C++17/C++20 host and HIP device code).
STRIX_SH4_HD std::uint32_t f2u(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(x);
#else
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

STRIX_SH4_HD float u2f(std::uint32_t u) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float x = 0.0F;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

// Round-to-nearest-even FP32 -> BF16 (exact mirror of strix::weight::scalar_float::bf16_encode).
STRIX_SH4_HD std::uint16_t f32_to_bf16_rn(float x) noexcept {
    const std::uint32_t bits = f2u(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>((bits >> 16U) | 0x40U);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

STRIX_SH4_HD float bf16_to_f32(std::uint16_t b) noexcept {
    return u2f(static_cast<std::uint32_t>(b) << 16U);
}

STRIX_SH4_HD float bf16_round_f32(float x) noexcept {
    return bf16_to_f32(f32_to_bf16_rn(x));
}

// IEEE-754 FP16 -> FP32 (for reading ggml Q8_0 block scales directly).
STRIX_SH4_HD float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    const std::uint32_t exp = (h >> 10U) & 0x1fU;
    const std::uint32_t mant = h & 0x03ffU;
    if (exp == 0U) {
        if (mant == 0U) return u2f(sign);
        // Subnormal: normalize.
        std::uint32_t m = mant;
        std::uint32_t e = 0U;
        while ((m & 0x0400U) == 0U) {
            m <<= 1U;
            ++e;
        }
        m &= 0x03ffU;
        const std::uint32_t f_exp = (127U - 15U - e + 1U) << 23U;
        return u2f(sign | f_exp | (m << 13U));
    }
    if (exp == 0x1fU) {
        return u2f(sign | 0x7f800000U | (mant << 13U));
    }
    const std::uint32_t f_exp = (exp + (127U - 15U)) << 23U;
    return u2f(sign | f_exp | (mant << 13U));
}

// Extract signed 4-bit code q in [-8, +7] from a packed 8-nibble uint32_t word.
STRIX_SH4_HD constexpr int unpack_code_4bit(std::uint32_t word, unsigned lane_in_word) noexcept {
    return static_cast<int>((word >> (4U * lane_in_word)) & 0x0fU) - kBias;
}

// Pack 8 signed 4-bit codes q[0..7] in [-8, +7] into one uint32_t word.
STRIX_SH4_HD constexpr std::uint32_t pack_codes_8(const int q[8]) noexcept {
    std::uint32_t word = 0U;
    for (unsigned j = 0; j < 8U; ++j) {
        word |= (static_cast<std::uint32_t>(q[j] + kBias) & 0x0fU) << (4U * j);
    }
    return word;
}

// Outward float rounding helpers (host + device).
STRIX_SH4_HD float bump_up(float v) noexcept {
    const std::uint32_t b = f2u(v);
    if ((b & 0x7fffffffU) == 0U) return u2f(1U);
    if ((b & 0x7f800000U) == 0x7f800000U) return v;
    return u2f((b & 0x80000000U) != 0U ? b - 1U : b + 1U);
}

STRIX_SH4_HD float bump_down(float v) noexcept {
    const std::uint32_t b = f2u(v);
    if ((b & 0x7fffffffU) == 0U) return u2f(0x80000001U);
    if ((b & 0x7f800000U) == 0x7f800000U) return v;
    return u2f((b & 0x80000000U) != 0U ? b + 1U : b - 1U);
}

inline float up_float(double v) noexcept {
    float f = static_cast<float>(v);
    if (static_cast<double>(f) < v) f = std::nextafter(f, std::numeric_limits<float>::infinity());
    return f;
}

// Layout descriptor (aligned to 16 bytes, avoiding 2048-byte DRAM channel alias on gfx1151).
struct PlaneLayout {
    unsigned width = 0;
    std::size_t scales_offset = 0;  // width / 2 bytes of packed 4-bit codes
    std::size_t row_bytes = 0;      // 16-byte aligned, never multiple of 2048
};

constexpr bool width_supported(unsigned width) noexcept {
    return width != 0U && (width % kBlock == 0U) && width <= kMaxWidth;
}

constexpr PlaneLayout make_layout(unsigned width) noexcept {
    PlaneLayout l{};
    l.width = width;
    l.scales_offset = static_cast<std::size_t>(width) / 2U;
    const std::size_t raw = l.scales_offset + static_cast<std::size_t>(width / kBlock) * 2U;
    l.row_bytes = (raw + 15U) / 16U * 16U;
    if (l.row_bytes % 2048U == 0U) l.row_bytes += 16U;
    return l;
}

// Error-bound scalars matching strix::core::screened_head::Bound layout exactly.
struct Bound {
    float gamma = 0.0F;        // gamma(2n)
    float sum_inflate = 0.0F;  // 1 / (1 - gamma(2n))
    float sum_abs = 0.0F;      // underflow slack for ||x||^2
    float margin = 0.0F;       // 1 + 2^-20
    float abs_slack = 0.0F;    // underflow slack for a logit
    unsigned width = 0;
};

inline Bound make_bound(unsigned width) noexcept {
    constexpr double u = 1.0 / 16777216.0;
    constexpr double tiny = 1.1754943508222875e-38;  // 2^-126
    const double m = 2.0 * static_cast<double>(width) * u;
    const double g = m / (1.0 - m);
    Bound b{};
    b.gamma = up_float(g);
    b.sum_inflate = up_float(1.0 / (1.0 - g));
    b.sum_abs = up_float(4.0 * static_cast<double>(width) * tiny);
    b.margin = 1.0F + 0x1.0p-20F;
    b.abs_slack = up_float(16.0 * static_cast<double>(width) * tiny);
    b.width = width;
    return b;
}

STRIX_SH4_HD float error_bound(float nx, float residual, float amplitude, const Bound& b) noexcept {
    return (nx * (residual + b.gamma * amplitude)) * b.margin + b.abs_slack;
}

// Device-visible state for pass1 -> compact handshake.
struct State {
    float nx = 0.0F;
    unsigned flag = 0U;   // 1 = fallback to full head (non-finite x / overflow / candidate overflow)
    unsigned count = 0U;  // number of candidates written, or kAllRows on fallback
    unsigned lkey = 0U;   // atomicMax key of L* = max_i L_i
};

// Device view of an uploaded 4-bit plane.
struct PlaneView {
    const std::uint8_t* data = nullptr;
    const float* residual = nullptr;
    const float* amplitude = nullptr;
    std::size_t row_bytes = 0;
    std::size_t scales_offset = 0;
    float max_amplitude = 0.0F;
    unsigned rows = 0;
    unsigned width = 0;
};

// Host-owned 4-bit plane with rigorous per-row residual/amplitude metadata.
struct Plane {
    PlaneLayout layout{};
    unsigned rows = 0;
    bool usable = false;
    std::vector<std::uint8_t> data;   // rows * layout.row_bytes
    std::vector<float> residual;      // R_i = ||w_i - w_hat_i||_2 (rounded up)
    std::vector<float> amplitude;     // A_i = ||w_i||_2 + ||w_hat_i||_2 (rounded up)
    float max_amplitude = 0.0F;

    [[nodiscard]] std::size_t bytes() const noexcept {
        return data.size() + (residual.size() + amplitude.size()) * sizeof(float);
    }

    [[nodiscard]] PlaneView view(const std::uint8_t* d_data,
                                 const float* d_residual,
                                 const float* d_amplitude) const noexcept {
        PlaneView v{};
        v.data = d_data;
        v.residual = d_residual;
        v.amplitude = d_amplitude;
        v.row_bytes = layout.row_bytes;
        v.scales_offset = layout.scales_offset;
        v.max_amplitude = max_amplitude;
        v.rows = rows;
        v.width = layout.width;
        return v;
    }
};

// Quantize one 32-element block into 16 bytes of packed 4-bit codes + 1 BF16 scale.
// Accumulates squared norms for exact Cauchy-Schwarz error bounds.
inline void pack_block_4bit(const float* src,
                            std::uint8_t* dst_codes16,
                            std::uint16_t& dst_bf16_scale,
                            double& sum_w2,
                            double& sum_wh2,
                            double& sum_d2) noexcept {
    double mx = 0.0;
    for (unsigned k = 0; k < kBlock; ++k) {
        mx = std::max(mx, std::fabs(static_cast<double>(src[k])));
    }
    const float s = bf16_round_f32(static_cast<float>(mx / static_cast<double>(kQMax)));
    dst_bf16_scale = f32_to_bf16_rn(s);
    const bool valid_scale = (s > 0.0F) && std::isfinite(s);

    std::uint32_t* words = reinterpret_cast<std::uint32_t*>(dst_codes16);
    for (unsigned u = 0; u < kUnitsPerBlock; ++u) {
        int q[8];
        for (unsigned j = 0; j < 8U; ++j) {
            const unsigned k = u * 8U + j;
            int qi = 0;
            if (valid_scale) {
                qi = static_cast<int>(std::lround(static_cast<double>(src[k]) / static_cast<double>(s)));
                qi = std::max(kQMin, std::min(kQMax, qi));
            }
            q[j] = qi;
            const double w = static_cast<double>(src[k]);
            const double wh = static_cast<double>(s) * static_cast<double>(qi);
            sum_w2 += w * w;
            sum_wh2 += wh * wh;
            sum_d2 += (w - wh) * (w - wh);
        }
        words[u] = pack_codes_8(q);
    }
}

// Build a 4-bit plane from any row reader callback: read_row(row_idx, float_buf[width]).
template <class ReadRow>
inline Plane build_plane_rows(unsigned rows, unsigned width, ReadRow&& read_row) {
    Plane plane;
    plane.layout = make_layout(width);
    plane.rows = rows;
    if (!width_supported(width) || rows == 0U) return plane;

    const std::size_t rb = plane.layout.row_bytes;
    plane.data.assign(static_cast<std::size_t>(rows) * rb, std::uint8_t{0});
    plane.residual.assign(rows, 0.0F);
    plane.amplitude.assign(rows, 0.0F);

    std::vector<float> w(width, 0.0F);
    const unsigned nblocks = width / kBlock;
    for (unsigned r = 0; r < rows; ++r) {
        read_row(r, w.data());
        for (unsigned k = 0; k < width; ++k) {
            if (!std::isfinite(w[k])) {
                plane = Plane{};
                plane.layout = make_layout(width);
                plane.rows = rows;
                return plane;
            }
        }
        std::uint8_t* row_ptr = plane.data.data() + static_cast<std::size_t>(r) * rb;
        double sum_w2 = 0.0, sum_wh2 = 0.0, sum_d2 = 0.0;
        for (unsigned b = 0; b < nblocks; ++b) {
            std::uint16_t s_bf16 = 0U;
            pack_block_4bit(
                w.data() + static_cast<std::size_t>(b) * kBlock,
                row_ptr + static_cast<std::size_t>(b) * 16U,
                s_bf16,
                sum_w2, sum_wh2, sum_d2);
            const std::size_t soff = plane.layout.scales_offset + static_cast<std::size_t>(b) * 2U;
            row_ptr[soff] = static_cast<std::uint8_t>(s_bf16 & 0xffU);
            row_ptr[soff + 1U] = static_cast<std::uint8_t>(s_bf16 >> 8U);
        }
        plane.residual[r] = up_float(std::sqrt(sum_d2) * (1.0 + 1.0e-6));
        plane.amplitude[r] = up_float((std::sqrt(sum_w2) + std::sqrt(sum_wh2)) * (1.0 + 1.0e-6));
        plane.max_amplitude = std::max(plane.max_amplitude, plane.amplitude[r]);
    }
    plane.usable = std::isfinite(plane.max_amplitude);
    return plane;
}

inline Plane build_plane_from_f32(const float* weights, unsigned rows, unsigned width) {
    return build_plane_rows(rows, width, [&](unsigned r, float* dst) {
        std::memcpy(dst, weights + static_cast<std::size_t>(r) * width, static_cast<std::size_t>(width) * sizeof(float));
    });
}

inline Plane build_plane_from_bf16(const std::uint16_t* weights, unsigned rows, unsigned width) {
    return build_plane_rows(rows, width, [&](unsigned r, float* dst) {
        const std::uint16_t* src = weights + static_cast<std::size_t>(r) * width;
        for (unsigned k = 0; k < width; ++k) dst[k] = bf16_to_f32(src[k]);
    });
}

// Direct ggml Q8_0 encoder: each 34-byte block has [fp16 d (2B), int8 qs[32] (32B)].
inline Plane build_plane_from_q8_0(const std::uint8_t* q8_data,
                                   std::size_t q8_row_bytes,
                                   unsigned rows,
                                   unsigned width) {
    if (q8_data == nullptr || q8_row_bytes < static_cast<std::size_t>(width / kBlock) * 34U) {
        Plane empty;
        empty.layout = make_layout(width);
        empty.rows = rows;
        return empty;
    }
    const unsigned nblocks = width / kBlock;
    return build_plane_rows(rows, width, [&](unsigned r, float* dst) {
        const std::uint8_t* row = q8_data + static_cast<std::size_t>(r) * q8_row_bytes;
        for (unsigned b = 0; b < nblocks; ++b) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34U;
            const std::uint16_t d_bits =
                static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8U);
            const float d = fp16_to_f32(d_bits);
            const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(blk + 2U);
            for (unsigned k = 0; k < kBlock; ++k) {
                dst[b * kBlock + k] = d * static_cast<float>(qs[k]);
            }
        }
    });
}

// ---- Verifiable CPU Reference ----

inline float inflated_norm_cpu(const float* x, unsigned width, const Bound& b) noexcept {
    float s = 0.0F;
    for (unsigned k = 0; k < width; ++k) {
        s = std::fma(x[k], x[k], s);
    }
    return std::sqrt((s + b.sum_abs) * b.sum_inflate);
}

inline float plane_scale_cpu(const Plane& plane, unsigned row, unsigned block) noexcept {
    const std::uint8_t* p = plane.data.data()
        + static_cast<std::size_t>(row) * plane.layout.row_bytes
        + plane.layout.scales_offset
        + static_cast<std::size_t>(block) * 2U;
    const std::uint16_t bits = static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8U);
    return bf16_to_f32(bits);
}

inline int plane_code_cpu(const Plane& plane, unsigned row, unsigned k) noexcept {
    const std::uint8_t* r = plane.data.data() + static_cast<std::size_t>(row) * plane.layout.row_bytes;
    const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(r);
    return unpack_code_4bit(words[k / kUnit], k % kUnit);
}

inline float dot_row_4bit_cpu(const Plane& plane, unsigned row, const float* x) noexcept {
    const unsigned nblocks = plane.layout.width / kBlock;
    const std::uint8_t* base = plane.data.data() + static_cast<std::size_t>(row) * plane.layout.row_bytes;
    const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(base);
    const std::uint8_t* scales = base + plane.layout.scales_offset;
    float acc = 0.0F;
    for (unsigned b = 0; b < nblocks; ++b) {
        const std::uint16_t sb =
            static_cast<std::uint16_t>(scales[b * 2U]) | (static_cast<std::uint16_t>(scales[b * 2U + 1U]) << 8U);
        const float s = bf16_to_f32(sb);
        float blk_acc = 0.0F;
        for (unsigned u = 0; u < kUnitsPerBlock; ++u) {
            const std::uint32_t w = words[b * kUnitsPerBlock + u];
            const float* xu = x + (b * kBlock + u * kUnit);
            for (unsigned j = 0; j < kUnit; ++j) {
                blk_acc = std::fma(static_cast<float>(unpack_code_4bit(w, j)), xu[j], blk_acc);
            }
        }
        acc = std::fma(s, blk_acc, acc);
    }
    return acc;
}

inline void screen_row_bounds_cpu(const Plane& plane,
                                  unsigned row,
                                  const float* x,
                                  float nx,
                                  const Bound& b,
                                  float& out_yhat,
                                  float& out_lo,
                                  float& out_hi) noexcept {
    out_yhat = dot_row_4bit_cpu(plane, row, x);
    const float e = error_bound(nx, plane.residual[row], plane.amplitude[row], b);
    out_lo = bump_down(out_yhat - e);
    out_hi = bump_up(out_yhat + e);
}

// Reference candidate screening (FP32 identity transform): returns false if fallback is required.
inline bool screen_candidates_cpu(const Plane& plane,
                                  const float* x,
                                  const Bound& b,
                                  std::vector<unsigned>& out_candidates,
                                  float& out_lstar) {
    out_candidates.clear();
    if (!plane.usable || x == nullptr) return false;
    const float nx = inflated_norm_cpu(x, plane.layout.width, b);
    if (!(nx * plane.max_amplitude < kOverflowGuard)) return false;

    std::vector<float> uppers(plane.rows, 0.0F);
    float lstar = -std::numeric_limits<float>::infinity();
    for (unsigned r = 0; r < plane.rows; ++r) {
        float yhat = 0.0F, lo = 0.0F, hi = 0.0F;
        screen_row_bounds_cpu(plane, r, x, nx, b, yhat, lo, hi);
        if (!std::isfinite(lo) || !std::isfinite(hi)) return false;
        uppers[r] = hi;
        if (lo > lstar) lstar = lo;
    }
    out_lstar = lstar;
    for (unsigned r = 0; r < plane.rows; ++r) {
        if (uppers[r] >= lstar) out_candidates.push_back(r);
    }
    return true;
}

// ---- Wave32 HIP Device Kernels ----
#if defined(__HIPCC__)

__device__ __forceinline__ unsigned order_key(float v) {
    const unsigned b = __float_as_uint(v);
    return (b & 0x80000000U) != 0U ? ~b : (b | 0x80000000U);
}

__device__ __forceinline__ float key_value(unsigned k) {
    return __uint_as_float((k & 0x80000000U) != 0U ? (k & 0x7fffffffU) : ~k);
}

__device__ __forceinline__ float wave_sum32(float v) {
    for (unsigned off = 16U; off > 0U; off >>= 1U) {
        v = __fadd_rn(v, __shfl_down(v, static_cast<int>(off), 32));
    }
    return v;
}

static __global__ void __launch_bounds__(256) screen_4bit_prep_kernel(
    const float* __restrict__ x,
    unsigned width,
    Bound bound,
    float max_amplitude,
    State* __restrict__ state) {
    __shared__ float partial[8];
    float s = 0.0F;
    for (unsigned k = threadIdx.x; k < width; k += 256U) {
        s = __fmaf_rn(x[k], x[k], s);
    }
    s = wave_sum32(s);
    if ((threadIdx.x & 31U) == 0U) partial[threadIdx.x >> 5U] = s;
    __syncthreads();
    if (threadIdx.x == 0U) {
        float t = 0.0F;
        for (unsigned w = 0; w < 8U; ++w) t = __fadd_rn(t, partial[w]);
        const float nx = __fsqrt_rn(__fmul_rn(__fadd_rn(t, bound.sum_abs), bound.sum_inflate));
        state->nx = nx;
        state->flag = (__fmul_rn(nx, max_amplitude) < kOverflowGuard) ? 0U : 1U;
        state->count = 0U;
        state->lkey = 0U;
    }
}

// One Wave32 per row, 8 waves per block (256 threads).
// Stages activation vector `x` in shared memory via float4 loads.
static __global__ void __launch_bounds__(256) screen_4bit_pass1_wave32_kernel(
    PlaneView plane,
    const float* __restrict__ x,
    Bound bound,
    State* __restrict__ state,
    float* __restrict__ upper) {
    extern __shared__ float xs[];
    if (state->flag != 0U) return;

    const unsigned wave = threadIdx.x >> 5U;
    const unsigned lane = threadIdx.x & 31U;
    for (unsigned i = threadIdx.x; i < plane.width / 4U; i += blockDim.x) {
        reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
    }
    __syncthreads();

    const float nx = state->nx;
    const unsigned units = plane.width / kUnit;
    const unsigned step = gridDim.x * kPass1Waves;
    float lmax = -__builtin_inff();
    bool bad = false;

    for (unsigned row = blockIdx.x * kPass1Waves + wave; row < plane.rows; row += step) {
        const std::uint8_t* base = plane.data + static_cast<std::size_t>(row) * plane.row_bytes;
        const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(base);
        const std::uint16_t* scales = reinterpret_cast<const std::uint16_t*>(base + plane.scales_offset);

        float acc = 0.0F;
        for (unsigned u = lane; u < units; u += 32U) {
            const std::uint32_t word = words[u];
            const float4 x0 = *reinterpret_cast<const float4*>(xs + kUnit * u);
            const float4 x1 = *reinterpret_cast<const float4*>(xs + kUnit * u + 4U);
            float inner = 0.0F;
            inner = __fmaf_rn(static_cast<float>(unpack_code_4bit(word, 0U)), x0.x, inner);
            inner = __fmaf_rn(static_cast<float>(unpack_code_4bit(word, 1U)), x0.y, inner);
            inner = __fmaf_rn(static_cast<float>(unpack_code_4bit(word, 2U)), x0.z, inner);
            inner = __fmaf_rn(static_cast<float>(unpack_code_4bit(word, 3U)), x0.w, inner);
            inner = __fmaf_rn(static_cast<float>(unpack_code_4bit(word, 4U)), x1.x, inner);
            inner = __fmaf_rn(static_cast<float>(unpack_code_4bit(word, 5U)), x1.y, inner);
            inner = __fmaf_rn(static_cast<float>(unpack_code_4bit(word, 6U)), x1.z, inner);
            inner = __fmaf_rn(static_cast<float>(unpack_code_4bit(word, 7U)), x1.w, inner);
            const float s = bf16_to_f32(scales[u >> 2U]);
            acc = __fmaf_rn(s, inner, acc);
        }

        const float yhat = wave_sum32(acc);
        if (lane == 0U) {
            const float e = error_bound(nx, plane.residual[row], plane.amplitude[row], bound);
            const float hi = bump_up(__fadd_rn(yhat, e));
            const float lo = bump_down(__fsub_rn(yhat, e));
            upper[row] = hi;
            if (!isfinite(hi) || !isfinite(lo)) {
                bad = true;
            } else if (lo > lmax) {
                lmax = lo;
            }
        }
    }

    if (lane == 0U) {
        if (bad) {
            atomicOr(&state->flag, 1U);
        } else if (isfinite(lmax)) {
            atomicMax(&state->lkey, order_key(lmax));
        }
    }
}

// Wave32 ballot-compacted candidate emission: one atomicAdd per wave instead of per thread.
static __global__ void __launch_bounds__(256) screen_4bit_compact_wave32_kernel(
    const float* __restrict__ upper,
    unsigned rows,
    unsigned capacity,
    State* __restrict__ state,
    unsigned* __restrict__ ids) {
    if (state->flag != 0U) {
        if (blockIdx.x == 0U && threadIdx.x == 0U) state->count = kAllRows;
        return;
    }

    const float lstar = key_value(state->lkey);
    const unsigned lane = threadIdx.x & 31U;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    const std::uint32_t lane_mask = (lane == 0U) ? 0U : ((1U << lane) - 1U);

    for (unsigned base = tid - lane; base < rows; base += stride) {
        const unsigned r = base + lane;
        const bool keep = (r < rows) && (upper[r] >= lstar);
        const std::uint64_t mask = __ballot(keep);
        const unsigned n_keep = static_cast<unsigned>(__popcll(mask));
        unsigned offset = 0U;
        if (lane == 0U && n_keep != 0U) {
            offset = atomicAdd(&state->count, n_keep);
        }
        offset = __shfl(static_cast<int>(offset), 0, 32);
        if (keep) {
            const unsigned rank = static_cast<unsigned>(__popcll(mask & static_cast<std::uint64_t>(lane_mask)));
            const unsigned slot = offset + rank;
            if (slot < capacity) {
                ids[slot] = r;
            } else {
                atomicOr(&state->flag, 1U);
            }
        }
    }
}

inline hipError_t enqueue_screen_4bit_pass1_and_compact(
    PlaneView plane,
    Bound bound,
    const float* d_x,
    State* d_state,
    float* d_upper,
    unsigned* d_ids,
    unsigned capacity,
    hipStream_t stream,
    unsigned pass1_blocks = 640U,
    unsigned compact_blocks = 256U) {
    if (d_x == nullptr || d_state == nullptr || d_upper == nullptr || d_ids == nullptr ||
        plane.data == nullptr || !width_supported(plane.width) || plane.rows == 0U || capacity == 0U) {
        return hipErrorInvalidValue;
    }
    const std::size_t shmem = static_cast<std::size_t>(plane.width) * sizeof(float);
    hipLaunchKernelGGL(
        screen_4bit_prep_kernel, dim3(1), dim3(256), 0, stream,
        d_x, plane.width, bound, plane.max_amplitude, d_state);
    hipLaunchKernelGGL(
        screen_4bit_pass1_wave32_kernel, dim3(pass1_blocks), dim3(256), shmem, stream,
        plane, d_x, bound, d_state, d_upper);
    hipLaunchKernelGGL(
        screen_4bit_compact_wave32_kernel, dim3(compact_blocks), dim3(kCompactThreads), 0, stream,
        d_upper, plane.rows, capacity, d_state, d_ids);
    return hipGetLastError();
}

// Pass-2 exact argmax over compacted candidate IDs (or full rows on fallback)
// reading directly from ggml Q8_0 or BF16 weights.
// Stages `x` in LDS (up to kMaxWidth) and coalesces Q8_0 (4 lanes/block = 272B/wave)
// and BF16 (uint4 = 512B/wave) reads while preserving the single-CTA launcher contract.
static __global__ void __launch_bounds__(kPass2Threads) screen_4bit_pass2_argmax_kernel(
    const State* __restrict__ state,
    const unsigned* __restrict__ ids,
    unsigned rows,
    unsigned width,
    const std::uint8_t* __restrict__ q8_data,
    std::size_t q8_row_bytes,
    const std::uint16_t* __restrict__ bf16_data,
    const float* __restrict__ x,
    unsigned* __restrict__ out_token_id,
    float* __restrict__ out_value,
    unsigned* __restrict__ out_bad,
    unsigned* __restrict__ out_used_fallback) {
    extern __shared__ float xs[];
    __shared__ float s_val[32];
    __shared__ unsigned s_id[32];
    const bool full = (state->flag != 0U) || (state->count == kAllRows);
    const unsigned n = full ? rows : state->count;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 5U;
    const unsigned lane = tid & 31U;
    const unsigned n_waves = blockDim.x >> 5U;

    const bool stage_x = (n > 0U) && (width <= kMaxWidth);
    if (stage_x) {
        if ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U && (width & 3U) == 0U) {
            const unsigned n4 = width >> 2U;
            const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
            float4* __restrict__ xs4 = reinterpret_cast<float4*>(xs);
            for (unsigned i = tid; i < n4; i += blockDim.x) {
                xs4[i] = x4[i];
            }
        } else {
            for (unsigned i = tid; i < width; i += blockDim.x) {
                xs[i] = x[i];
            }
        }
        __syncthreads();
    }
    const float* __restrict__ xp = stage_x ? xs : x;
    const bool xp_aligned = stage_x || ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U);
    const bool bf16_aligned = (bf16_data != nullptr) &&
                              ((reinterpret_cast<std::uintptr_t>(bf16_data) & 15U) == 0U) &&
                              ((width & 7U) == 0U);

    float best_v = -__builtin_inff();
    unsigned best_i = 0U;
    bool bad = false;

    for (unsigned idx = wave; idx < n; idx += n_waves) {
        const unsigned r = full ? idx : ids[idx];
        float acc = 0.0F;
        if (q8_data != nullptr) {
            const unsigned nblk = width / kBlock;
            const std::uint8_t* __restrict__ row_p = q8_data + static_cast<std::size_t>(r) * q8_row_bytes;
            const unsigned sub = lane & 3U;
            const unsigned blk_in_wave = lane >> 2U;
            const int scale_src_lane = static_cast<int>(lane & ~3U);
            for (unsigned b0 = 0U; b0 < nblk; b0 += 8U) {
                const unsigned b = b0 + blk_in_wave;
                const bool active = (b < nblk);
                float d = 0.0F;
                if (active && sub == 0U) {
                    const std::uint8_t* __restrict__ blk0 = row_p + static_cast<std::size_t>(b) * 34U;
                    std::uint16_t db = 0U;
                    __builtin_memcpy(&db, blk0, sizeof(db));
                    d = fp16_to_f32(db);
                }
                d = __shfl(d, scale_src_lane, 32);
                if (active) {
                    const std::uint8_t* __restrict__ blk = row_p + static_cast<std::size_t>(b) * 34U;
                    uint2 qv;
                    __builtin_memcpy(&qv, blk + 2U + sub * 8U, sizeof(qv));
                    const float* __restrict__ xb = xp + static_cast<std::size_t>(b) * kBlock + sub * 8U;
                    float4 x0, x1;
                    if (xp_aligned) {
                        x0 = *reinterpret_cast<const float4*>(xb);
                        x1 = *reinterpret_cast<const float4*>(xb + 4U);
                    } else {
                        x0 = make_float4(xb[0], xb[1], xb[2], xb[3]);
                        x1 = make_float4(xb[4], xb[5], xb[6], xb[7]);
                    }
                    float bacc = 0.0F;
                    bacc = __fmaf_rn(static_cast<float>(static_cast<std::int8_t>(qv.x)), x0.x, bacc);
                    bacc = __fmaf_rn(static_cast<float>(static_cast<std::int8_t>(qv.x >> 8U)), x0.y, bacc);
                    bacc = __fmaf_rn(static_cast<float>(static_cast<std::int8_t>(qv.x >> 16U)), x0.z, bacc);
                    bacc = __fmaf_rn(static_cast<float>(static_cast<std::int8_t>(qv.x >> 24U)), x0.w, bacc);
                    bacc = __fmaf_rn(static_cast<float>(static_cast<std::int8_t>(qv.y)), x1.x, bacc);
                    bacc = __fmaf_rn(static_cast<float>(static_cast<std::int8_t>(qv.y >> 8U)), x1.y, bacc);
                    bacc = __fmaf_rn(static_cast<float>(static_cast<std::int8_t>(qv.y >> 16U)), x1.z, bacc);
                    bacc = __fmaf_rn(static_cast<float>(static_cast<std::int8_t>(qv.y >> 24U)), x1.w, bacc);
                    acc = __fmaf_rn(d, bacc, acc);
                }
            }
        } else if (bf16_data != nullptr) {
            const std::uint16_t* __restrict__ row_p = bf16_data + static_cast<std::size_t>(r) * width;
            if (bf16_aligned) {
                const unsigned units = width >> 3U;
                const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(row_p);
                for (unsigned u = lane; u < units; u += 32U) {
                    const uint4 wv = w4[u];
                    const float* __restrict__ xb = xp + static_cast<std::size_t>(u) * 8U;
                    float4 x0, x1;
                    if (xp_aligned) {
                        x0 = *reinterpret_cast<const float4*>(xb);
                        x1 = *reinterpret_cast<const float4*>(xb + 4U);
                    } else {
                        x0 = make_float4(xb[0], xb[1], xb[2], xb[3]);
                        x1 = make_float4(xb[4], xb[5], xb[6], xb[7]);
                    }
                    acc = __fmaf_rn(bf16_to_f32(static_cast<std::uint16_t>(wv.x & 0xffffU)), x0.x, acc);
                    acc = __fmaf_rn(bf16_to_f32(static_cast<std::uint16_t>(wv.x >> 16U)), x0.y, acc);
                    acc = __fmaf_rn(bf16_to_f32(static_cast<std::uint16_t>(wv.y & 0xffffU)), x0.z, acc);
                    acc = __fmaf_rn(bf16_to_f32(static_cast<std::uint16_t>(wv.y >> 16U)), x0.w, acc);
                    acc = __fmaf_rn(bf16_to_f32(static_cast<std::uint16_t>(wv.z & 0xffffU)), x1.x, acc);
                    acc = __fmaf_rn(bf16_to_f32(static_cast<std::uint16_t>(wv.z >> 16U)), x1.y, acc);
                    acc = __fmaf_rn(bf16_to_f32(static_cast<std::uint16_t>(wv.w & 0xffffU)), x1.z, acc);
                    acc = __fmaf_rn(bf16_to_f32(static_cast<std::uint16_t>(wv.w >> 16U)), x1.w, acc);
                }
            } else {
                for (unsigned k = lane; k < width; k += 32U) {
                    acc = __fmaf_rn(bf16_to_f32(row_p[k]), xp[k], acc);
                }
            }
        }
        const float dot = wave_sum32(acc);
        if (lane == 0U) {
            if (!isfinite(dot)) {
                bad = true;
            } else if (dot > best_v || (dot == best_v && r < best_i)) {
                best_v = dot;
                best_i = r;
            }
        }
    }
    if (lane == 0U) {
        s_val[wave] = bad ? __builtin_nanf("") : best_v;
        s_id[wave] = best_i;
    }
    __syncthreads();
    if (tid == 0U) {
        float g_v = -__builtin_inff();
        unsigned g_i = 0U;
        unsigned g_bad = 0U;
        for (unsigned w = 0; w < n_waves; ++w) {
            const float v = s_val[w];
            if (!isfinite(v)) {
                if (isnan(v)) g_bad = 1U;
                continue;
            }
            const unsigned id = s_id[w];
            if (v > g_v || (v == g_v && id < g_i)) {
                g_v = v;
                g_i = id;
            }
        }
        *out_token_id = g_i;
        *out_value = g_v;
        *out_bad = g_bad;
        *out_used_fallback = full ? 1U : 0U;
    }
}

inline hipError_t enqueue_screen_4bit_pass2_argmax(
    const State* d_state,
    const unsigned* d_ids,
    unsigned rows,
    unsigned width,
    const std::uint8_t* q8_data,
    std::size_t q8_row_bytes,
    const std::uint16_t* bf16_data,
    const float* d_x,
    unsigned* out_token_id,
    float* out_value,
    unsigned* out_bad,
    unsigned* out_used_fallback,
    hipStream_t stream) {
    const std::size_t shmem = (width <= kMaxWidth) ? static_cast<std::size_t>(width) * sizeof(float) : 0U;
    hipLaunchKernelGGL(
        screen_4bit_pass2_argmax_kernel, dim3(1), dim3(kPass2Threads), shmem, stream,
        d_state, d_ids, rows, width, q8_data, q8_row_bytes, bf16_data, d_x,
        out_token_id, out_value, out_bad, out_used_fallback);
    return hipGetLastError();
}

#endif  // defined(__HIPCC__)

#undef STRIX_SH4_HD

}  // namespace strix::hip::core::screen_head_4bit
