// Fast CUDA calibrated coder (--cuda-fast) for the H64 pair formats (rot-lut325-h64-pair-v1 and rot-lut275-h64-pair-v1):
//   1. GPU FP64 Reverse-Cholesky factor (fast_calib_build_factor): symmetrise, H64 block-rotate moments on GPU,
//      dead-channel & damp, optional block-64 act_order, FP64 Reverse-Cholesky via cuSOLVER cusolverDnDpotrf + cuBLAS
//      cublasDtrsm, 32-probe Rademacher identity check in FP64, block metrics V_g / M_g in FP64, and downcast to FP32.
//   2. GPU FP32 FFMA row coder (fast_calib_code): cublasSgemm (IEEE FP32 FFMA, CUBLAS_DEFAULT_MATH) for E*H', feedback
//      updates, and sweep updates + FP32 FFMA warp multi-scale seed and descent; final per-row error sums in FP64.
// Compiled with --fmad=true in its own translation unit so the default bit-exact --cuda coder (rot_lut_pair_coder.cu,
// --fmad=false) remains 100% untouched.
// Home: shared (CUDA kernel bodies of the pair formats' host packers).
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/core/rot_lut_pair.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "weight/rot_lut_pack_cuda_device.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strix::weight::rot_lut::cuda_pack {
namespace fast_device {

namespace rp = strix::core::rot_lut_pair;
namespace r325 = strix::core::rot_lut325;
namespace r275 = strix::core::rot_lut275;
namespace r225 = strix::core::rot_lut225;
namespace half = strix::weight::ieee_half;
using device::kDeviceError, device::kNonFinite, device::kOk, device::kOverflow;

inline constexpr unsigned kGroup = rp::kGroup, kPairs = rp::kPairs, kWarp = 32U, kFull = 0xffffffffU;
inline constexpr unsigned kNone = 0xffffffffU;
inline constexpr unsigned kFastWarps = 8U;

template <std::size_t N>
constexpr bool same_levels(const std::array<int, N>& dev, const std::array<std::int8_t, N>& host) {
    for (std::size_t i = 0; i < N; ++i)
        if (dev[i] != host[i]) return false;
    return true;
}

#define STRIX_FAST_R325_X 11, 53, -11, -53, 29, 87, -29, -87, 12, 40, -12, -40, 72, 119, -72, -119
#define STRIX_FAST_R325_Y 34, 35, 12, 13, 89, 124, 60, 64, -34, -35, -12, -13, -89, -124, -60, -64
__constant__ int kFastX325[16]{STRIX_FAST_R325_X};
__constant__ int kFastY325[16]{STRIX_FAST_R325_Y};
static_assert(same_levels<16>({STRIX_FAST_R325_X}, r325::kX) && same_levels<16>({STRIX_FAST_R325_Y}, r325::kY));
#undef STRIX_FAST_R325_X
#undef STRIX_FAST_R325_Y

#define STRIX_FAST_R275_X 17, 19, 21, 39, 54, 58, 106, 109, -17, -19, -21, -39, -54, -58, -106, -109
#define STRIX_FAST_R275_Y 14, 44, 81, 127, 18, 58, 88, 24, -14, -44, -81, -127, -18, -58, -88, -24
__constant__ int kFastX275[16]{STRIX_FAST_R275_X};
__constant__ int kFastY275[16]{STRIX_FAST_R275_Y};
static_assert(same_levels<16>({STRIX_FAST_R275_X}, r275::kX) && same_levels<16>({STRIX_FAST_R275_Y}, r275::kY));
#undef STRIX_FAST_R275_X
#undef STRIX_FAST_R275_Y

#define STRIX_FAST_R225_X 26, 30, 59, 102, -26, -30, -59, -102
#define STRIX_FAST_R225_Y 26, 72, 127, 39, -26, -72, -127, -39
__constant__ int kFastX225[8]{STRIX_FAST_R225_X};
__constant__ int kFastY225[8]{STRIX_FAST_R225_Y};
static_assert(same_levels<8>({STRIX_FAST_R225_X}, r225::kX) && same_levels<8>({STRIX_FAST_R225_Y}, r225::kY));
#undef STRIX_FAST_R225_X
#undef STRIX_FAST_R225_Y

struct Device325Fast {
    static constexpr unsigned kPairCodes = r325::kPairCodes;
    static constexpr float kSeedRms = static_cast<float>(r325::PairCodebook::kSeedRms);
    static constexpr float kSeedPeak = static_cast<float>(r325::PairCodebook::kSeedPeak);
    static constexpr float kSeedFlat = static_cast<float>(r325::PairCodebook::kSeedFlat);
    static constexpr float kSeedTail = static_cast<float>(r325::PairCodebook::kSeedTail);

    __device__ static int level_x(unsigned code) { return kFastX325[code & 15U]; }
    __device__ static int level_y(unsigned code) { return kFastY325[code >> 2U]; }
    __device__ static unsigned with_signs(unsigned code, bool x_neg, bool y_neg) {
        return code | (x_neg ? 2U : 0U) | (y_neg ? 32U : 0U);
    }
    __device__ static unsigned nearest(float a, float b, float scale) {
        unsigned code = 0U;
        float distance = CUDART_INF_F;
#pragma unroll
        for (unsigned c = 0U; c < 4U; ++c) {
            const unsigned ix = 4U * c + static_cast<unsigned>(2.0F * a > scale * static_cast<float>(kFastX325[4U * c] + kFastX325[4U * c + 1U]));
            const unsigned iy = c + 4U * static_cast<unsigned>(2.0F * b > scale * static_cast<float>(kFastY325[c] + kFastY325[c + 4U]));
            const float dx = a - scale * static_cast<float>(kFastX325[ix]);
            const float dy = b - scale * static_cast<float>(kFastY325[iy]);
            const float d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = ix | (iy << 2U);
            }
        }
        return code;
    }
};

struct Device275Fast {
    static constexpr unsigned kPairCodes = r275::kPairCodes;
    static constexpr float kSeedRms = static_cast<float>(r275::PairCodebook::kSeedRms);
    static constexpr float kSeedPeak = static_cast<float>(r275::PairCodebook::kSeedPeak);
    static constexpr float kSeedFlat = static_cast<float>(r275::PairCodebook::kSeedFlat);
    static constexpr float kSeedTail = static_cast<float>(r275::PairCodebook::kSeedTail);

    __device__ static int level_x(unsigned code) { return kFastX275[code & 15U]; }
    __device__ static int level_y(unsigned code) { return kFastY275[(code & 15U) ^ ((code >> 1U) & 8U)]; }
    __device__ static unsigned with_signs(unsigned code, bool x_neg, bool y_neg) {
        return code | (x_neg ? 8U : 0U) | (x_neg != y_neg ? 16U : 0U);
    }
    __device__ static unsigned nearest(float a, float b, float scale) {
        unsigned code = 0U;
        float distance = CUDART_INF_F;
#pragma unroll
        for (unsigned c = 0U; c < 8U; ++c) {
            const float dx = a - scale * static_cast<float>(kFastX275[c]);
            const float dy = b - scale * static_cast<float>(kFastY275[c]);
            const float d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = c;
            }
        }
        return code;
    }
};

struct Device225Fast {
    static constexpr unsigned kPairCodes = r225::kPairCodes;
    static constexpr float kSeedRms = static_cast<float>(r225::PairCodebook::kSeedRms);
    static constexpr float kSeedPeak = static_cast<float>(r225::PairCodebook::kSeedPeak);
    static constexpr float kSeedFlat = static_cast<float>(r225::PairCodebook::kSeedFlat);
    static constexpr float kSeedTail = static_cast<float>(r225::PairCodebook::kSeedTail);

    __device__ static int level_x(unsigned code) { return kFastX225[((code >> 1U) & 4U) | (code & 3U)]; }
    __device__ static int level_y(unsigned code) { return kFastY225[code & 7U]; }
    __device__ static unsigned with_signs(unsigned code, bool x_neg, bool y_neg) {
        return (code & 3U) | (x_neg ? 8U : 0U) | (y_neg ? 4U : 0U);
    }
    __device__ static unsigned nearest(float a, float b, float scale) {
        unsigned code = 0U;
        float distance = CUDART_INF_F;
#pragma unroll
        for (unsigned c = 0U; c < 4U; ++c) {
            const float dx = a - scale * static_cast<float>(kFastX225[c]);
            const float dy = b - scale * static_cast<float>(kFastY225[c]);
            const float d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = c;
            }
        }
        return code;
    }
};

__host__ __device__ constexpr unsigned pair_x(unsigned p) { return 8U * (p / 4U) + p % 4U; }

__device__ inline bool encode_scale(double target, std::uint16_t& bits) {
    std::uint16_t h{};
    if (target > static_cast<double>(half::decode(0x7bf8U)) || !half::encode_finite(static_cast<float>(target), h)) return false;
    bits = static_cast<std::uint16_t>(h & 0x7ff8U);
    if (bits != 0x7bf8U) {
        const auto next = static_cast<std::uint16_t>(bits + 8U);
        const double mid = 0.5 * (static_cast<double>(half::decode(bits)) + static_cast<double>(half::decode(next)));
        if (target > mid || (target == mid && (bits & 8U))) bits = next;
    }
    return true;
}

__device__ inline float scale_value_f32(std::uint16_t bits) { return half::decode(bits) * rp::kUnit; }

template <class T>
__device__ inline void fwht64(T* x) {
#pragma unroll
    for (unsigned stride = 1U; stride < kGroup; stride *= 2U)
#pragma unroll
        for (unsigned base = 0U; base < kGroup; base += 2U * stride)
#pragma unroll
            for (unsigned j = 0U; j < stride; ++j) {
                const T left = x[base + j], right = x[base + j + stride];
                x[base + j] = left + right;
                x[base + j + stride] = left - right;
            }
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) x[i] *= static_cast<T>(0.125);
}

template <class T>
__device__ inline void signs64(T* x) {
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i)
        if (rp::negative(i)) x[i] = -x[i];
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU FP64 Factor kernels.

__global__ void symmetrize_f64(double* h, unsigned k) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < k && j < i) h[std::size_t{j} * k + i] = h[std::size_t{i} * k + j];
}

__global__ void rotate_rows_f64(double* h, unsigned k, unsigned groups) {
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (idx >= std::size_t{k} * groups) return;
    double* row = h + idx * kGroup;
    double x[kGroup];
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) x[i] = row[i];
    signs64(x);
    fwht64(x);
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) row[i] = x[i];
}

// 1 CTA of 64 threads per 64x64 tile: coalesced load/store through shared memory.
__global__ void rotate_cols_f64(double* h, unsigned k, unsigned groups) {
    __shared__ double tile[kGroup][kGroup + 1U];
    const unsigned ti = blockIdx.y, tj = blockIdx.x;
    if (ti >= groups || tj >= groups) return;
    const unsigned c = threadIdx.x;  // 0..63
    const std::size_t r0 = std::size_t{ti} * kGroup, c0 = std::size_t{tj} * kGroup;
    for (unsigned r = 0U; r < kGroup; ++r) tile[r][c] = h[(r0 + r) * k + c0 + c];
    __syncthreads();
    double x[kGroup];
#pragma unroll
    for (unsigned r = 0U; r < kGroup; ++r) x[r] = tile[r][c];
    signs64(x);
    fwht64(x);
#pragma unroll
    for (unsigned r = 0U; r < kGroup; ++r) tile[r][c] = x[r];
    __syncthreads();
    for (unsigned r = 0U; r < kGroup; ++r) h[(r0 + r) * k + c0 + c] = tile[r][c];
}

__global__ void extract_diag_f64(const double* h, unsigned k, double* diag) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) diag[i] = h[std::size_t{i} * k + i];
}

__global__ void apply_damp_f64(double* h, unsigned k, double mean, double damp) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    double& d = h[std::size_t{i} * k + i];
    if (d == 0.0) d = mean;
    d += damp * mean;
}

__global__ void permute_blocks_f64(const double* src, double* dst, const std::uint32_t* order, unsigned k, unsigned groups) {
    const unsigned g2 = blockIdx.x, g1 = blockIdx.y;
    if (g1 >= groups || g2 >= groups) return;
    const std::size_t s1 = std::size_t{order[g1]} * kGroup, s2 = std::size_t{order[g2]} * kGroup;
    const std::size_t d1 = std::size_t{g1} * kGroup, d2 = std::size_t{g2} * kGroup;
    const unsigned c = threadIdx.x;
    for (unsigned r = 0U; r < kGroup; ++r) dst[(d1 + r) * k + d2 + c] = src[(s1 + r) * k + s2 + c];
}

__global__ void reverse_sym_f64(const double* src, double* dst, unsigned k) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < k && j < k) dst[std::size_t{i} * k + j] = src[std::size_t{k - 1U - i} * k + (k - 1U - j)];
}

__global__ void set_identity_f64(double* a, unsigned k) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < k && j < k) a[std::size_t{i} * k + j] = (i == j) ? 1.0 : 0.0;
}

__global__ void reverse_to_upper_f64(const double* linv, double* u, unsigned k) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < k && j < k) u[std::size_t{i} * k + j] = (j >= i) ? linv[std::size_t{k - 1U - i} * k + (k - 1U - j)] : 0.0;
}

// One CTA of 64 threads per group g: computes V_g = U_gg^-1 (upper) and M_g = V_g V_g^T (symmetric) in FP64.
__global__ void compute_block_metrics_f64(const double* u, double* v_out, double* m_out, unsigned k, unsigned groups) {
    __shared__ double us[kGroup][kGroup + 1U];
    const unsigned g = blockIdx.x;
    if (g >= groups) return;
    const unsigned tid = threadIdx.x;  // 0..63
    const double* u_blk = u + std::size_t{g} * kGroup * k + std::size_t{g} * kGroup;
    double* v_blk = v_out + std::size_t{g} * kGroup * kGroup;
    double* m_blk = m_out + std::size_t{g} * kGroup * kGroup;
    for (unsigned r = 0U; r < kGroup; ++r) {
        us[r][tid] = u_blk[std::size_t{r} * k + tid];
        v_blk[r * kGroup + tid] = 0.0;
    }
    __syncthreads();
    // Column j = tid of V_g = U_gg^-1 by back substitution.
    const unsigned j = tid;
    v_blk[j * kGroup + j] = 1.0 / us[j][j];
    for (int i = static_cast<int>(j) - 1; i >= 0; --i) {
        double acc = 0.0;
        for (unsigned p = static_cast<unsigned>(i) + 1U; p <= j; ++p) acc += us[i][p] * v_blk[p * kGroup + j];
        v_blk[static_cast<unsigned>(i) * kGroup + j] = -acc / us[i][i];
    }
    __syncthreads();
    // Row i = tid of M_g = V_g V_g^T.
    const unsigned i = tid;
    for (unsigned c = 0U; c < kGroup; ++c) {
        double acc = 0.0;
        const unsigned start = i > c ? i : c;
        for (unsigned p = start; p < kGroup; ++p) acc += v_blk[i * kGroup + p] * v_blk[c * kGroup + p];
        m_blk[i * kGroup + c] = acc;
    }
}

__global__ void max_abs_diff_f64(const double* a, const double* b, std::size_t n, double* block_max) {
    __shared__ double smem[256];
    const std::size_t tid = threadIdx.x;
    double best = 0.0;
    for (std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + tid; idx < n; idx += std::size_t{gridDim.x} * blockDim.x) {
        const double d = a[idx] - b[idx];
        const double v = isfinite(d) ? fabs(d) : CUDART_INF;
        if (v > best) best = v;
    }
    smem[tid] = best;
    __syncthreads();
    for (unsigned s = 128U; s > 0U; s >>= 1U) {
        if (tid < s && smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        __syncthreads();
    }
    if (tid == 0U) block_max[blockIdx.x] = smem[0];
}

__global__ void cast_f64_to_f32(const double* src, float* dst, std::size_t n) {
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = static_cast<float>(src[idx]);
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU FP32 FFMA Row Coder kernels.

__global__ void rotate_groups_f32(float* w, std::size_t count, int* status) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float x[kGroup];
    float* g = w + index * kGroup;
    bool finite = true;
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) {
        x[i] = g[i];
        finite = finite && isfinite(x[i]);
    }
    signs64(x);
    fwht64(x);
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) {
        finite = finite && isfinite(x[i]);
        g[i] = x[i];
    }
    if (!finite) atomicMax(status, kNonFinite);
}

__global__ void rotate_groups_ordered_f32(const float* src, float* dst, unsigned groups, const std::uint32_t* group_order,
                                          std::size_t count, int* status) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const std::size_t row = index / groups;
    const unsigned g = static_cast<unsigned>(index % groups);
    const unsigned src_g = group_order[g];
    const float* in = src + (row * groups + src_g) * kGroup;
    float* out = dst + index * kGroup;
    float x[kGroup];
    bool finite = true;
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) {
        x[i] = in[i];
        finite = finite && isfinite(x[i]);
    }
    signs64(x);
    fwht64(x);
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) {
        finite = finite && isfinite(x[i]);
        out[i] = x[i];
    }
    if (!finite) atomicMax(status, kNonFinite);
}

__global__ void unpermute_codes_fast(const std::uint8_t* src_codes, const std::uint16_t* src_scales, std::uint8_t* dst_codes,
                                     std::uint16_t* dst_scales, unsigned groups, const std::uint32_t* group_order, std::size_t count) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const std::size_t row = index / groups;
    const unsigned g = static_cast<unsigned>(index % groups);
    const std::size_t dst_index = row * groups + group_order[g];
#pragma unroll
    for (unsigned p = 0U; p < kPairs; ++p) dst_codes[dst_index * kPairs + p] = src_codes[index * kPairs + p];
    dst_scales[dst_index] = src_scales[index];
}

struct PackedCodesFast {
    std::uint32_t word[kPairs / 4U];
    std::uint16_t scale;
};

template <class F>
__device__ void refine_f32(const float* x, float target, PackedCodesFast& best, float& error) {
    std::uint16_t previous = 0xffffU;
    for (unsigned iter = 0U; iter < 4U; ++iter) {
        PackedCodesFast trial{};
        if (!encode_scale(static_cast<double>(target), trial.scale) || trial.scale == previous) break;
        previous = trial.scale;
        const float scale = scale_value_f32(trial.scale);
        float dot = 0.0F;
        unsigned norm = 0U;
        for (unsigned i = 0U; i < kGroup; i += 8U) {
            for (unsigned j = 0U; j < 4U; ++j) {
                const float u = x[i + j], v = x[i + j + 4U];
                const float a = fabsf(u), b = fabsf(v);
                const unsigned code = F::nearest(a, b, scale);
                const int lx = F::level_x(code), ly = F::level_y(code);
                norm += static_cast<unsigned>(lx * lx + ly * ly);
                dot += a * static_cast<float>(lx) + b * static_cast<float>(ly);
                trial.word[i / 8U] |= F::with_signs(code, u < 0.0F, v < 0.0F) << (8U * j);
            }
        }
        const float e = scale * (scale * static_cast<float>(norm) - 2.0F * dot);
        if (e < error) {
            error = e;
            best = trial.scale ? trial : PackedCodesFast{};
        }
        target = dot / (static_cast<float>(norm) * rp::kUnit);
    }
}

template <class F>
__global__ void plain_codes_f32(const float* w, std::size_t count, std::uint8_t* codes, std::uint16_t* scales, int* status) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float x[kGroup];
    float energy = 0.0F, peak = 0.0F;
    bool finite = true;
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) {
        const float v = w[index * kGroup + i];
        x[i] = v;
        finite = finite && isfinite(v);
        energy += v * v;
        peak = fmaxf(peak, fabsf(v));
    }
    if (!finite) {
        atomicMax(status, kNonFinite);
        return;
    }
    if (energy == 0.0F) {
#pragma unroll
        for (unsigned p = 0U; p < kPairs; ++p) codes[index * kPairs + p] = 0U;
        scales[index] = 0U;
        return;
    }
    float error = CUDART_INF_F;
    const float rms = sqrtf(energy / static_cast<float>(kGroup));
    PackedCodesFast best{};
    refine_f32<F>(x, rms * F::kSeedRms, best, error);
    refine_f32<F>(x, peak * F::kSeedPeak, best, error);
    refine_f32<F>(x, rms * (peak < 1.5F * rms ? F::kSeedFlat : F::kSeedTail), best, error);
    if (!isfinite(error)) atomicMax(status, kOverflow);
#pragma unroll
    for (unsigned p = 0U; p < kPairs; ++p)
        codes[index * kPairs + p] = static_cast<std::uint8_t>(best.word[p / 4U] >> (8U * (p % 4U)));
    scales[index] = best.scale;
}

template <class F>
__global__ void residual_f32(const float* w, const std::uint8_t* codes, const std::uint16_t* scales, std::size_t count, float* e) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const std::size_t group = index / kGroup;
    const unsigned i = static_cast<unsigned>(index % kGroup), within = i % 8U;
    const unsigned code = codes[group * kPairs + 4U * (i / 8U) + within % 4U];
    const float level = static_cast<float>(within < 4U ? F::level_x(code) : F::level_y(code));
    e[index] = w[index] - scale_value_f32(scales[group]) * level;
}

// Per-row dot product in FP64 from FP32 vectors (one warp per row for coalesced bandwidth).
__global__ void row_dot_f32_f64(const float* a, const float* b, unsigned rows, unsigned k, double* out) {
    const unsigned row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const unsigned lane = threadIdx.x % kWarp;
    if (row >= rows) return;
    const float* x = a + std::size_t{row} * k;
    const float* y = b + std::size_t{row} * k;
    double acc = 0.0;
    for (unsigned j = lane; j < k; j += kWarp) acc += static_cast<double>(x[j]) * static_cast<double>(y[j]);
    for (unsigned off = kWarp / 2U; off > 0U; off >>= 1U) acc += __shfl_down_sync(kFull, acc, static_cast<int>(off));
    if (lane == 0U) out[row] = acc;
}

struct WarpScratchF32 {
    float r[kGroup], g[kGroup], c[kGroup], mc[kGroup];
};

template <class F>
__device__ void refine_warp_f32(float u, float v, unsigned lane, float target, unsigned& code, std::uint16_t& scale, float& error) {
    const float a = fabsf(u), b = fabsf(v);
    std::uint16_t previous = 0xffffU;
    for (unsigned iter = 0U; iter < 4U; ++iter) {
        std::uint16_t bits = 0U;
        if (!encode_scale(static_cast<double>(target), bits) || bits == previous) break;
        previous = bits;
        const float s = scale_value_f32(bits);
        const unsigned near = F::nearest(a, b, s);
        const int lx = F::level_x(near), ly = F::level_y(near);
        const unsigned norm = __reduce_add_sync(kFull, static_cast<unsigned>(lx * lx + ly * ly));
        float dot = a * static_cast<float>(lx) + b * static_cast<float>(ly);
        for (unsigned off = kWarp / 2U; off > 0U; off >>= 1U) dot += __shfl_xor_sync(kFull, dot, static_cast<int>(off));
        const float e = s * (s * static_cast<float>(norm) - 2.0F * dot);
        if (e < error) {
            error = e;
            code = bits ? F::with_signs(near, u < 0.0F, v < 0.0F) : 0U;
            scale = bits;
        }
        target = dot / (static_cast<float>(norm) * rp::kUnit);
    }
}

template <class F>
__device__ int quantize_warp_f32(float u, float v, unsigned lane, unsigned& code, std::uint16_t& scale) {
    float energy = u * u + v * v;
    float peak = fmaxf(fabsf(u), fabsf(v));
    for (unsigned off = kWarp / 2U; off > 0U; off >>= 1U) {
        energy += __shfl_xor_sync(kFull, energy, static_cast<int>(off));
        peak = fmaxf(peak, __shfl_xor_sync(kFull, peak, static_cast<int>(off)));
    }
    code = 0U;
    scale = 0U;
    if (energy == 0.0F) return kOk;
    float error = CUDART_INF_F;
    const float rms = sqrtf(energy / static_cast<float>(kGroup));
    refine_warp_f32<F>(u, v, lane, rms * F::kSeedRms, code, scale, error);
    refine_warp_f32<F>(u, v, lane, peak * F::kSeedPeak, code, scale, error);
    refine_warp_f32<F>(u, v, lane, rms * (peak < 1.5F * rms ? F::kSeedFlat : F::kSeedTail), code, scale, error);
    return isfinite(error) ? kOk : kOverflow;
}

template <class F>
__device__ bool descend_warp_f32(unsigned lane, unsigned& code, std::uint16_t& scale, float& rx, float& ry, float& gx, float& gy,
                                 const float* m, std::size_t ld, bool refit, WarpScratchF32& w) {
    const unsigned ox = pair_x(lane), oy = ox + 4U;
    bool any = false;
    for (unsigned round = 0U; round < 4U; ++round) {
        bool changed = false;
        const float s = scale_value_f32(scale);
        if (s > 0.0F) {
            for (unsigned p = 0U; p < kPairs; ++p) {
                const unsigned ix = pair_x(p), iy = ix + 4U;
                const unsigned current = __shfl_sync(kFull, code, static_cast<int>(p));
                const float gpx = __shfl_sync(kFull, gx, static_cast<int>(p)), gpy = __shfl_sync(kFull, gy, static_cast<int>(p));
                const float lx = static_cast<float>(F::level_x(current)), ly = static_cast<float>(F::level_y(current));
                const float mxx = m[ix * ld + ix], mxy = m[ix * ld + iy], myy = m[iy * ld + iy];
                float best = 0.0F;
                unsigned chosen = kNone;
                for (unsigned c = lane; c < F::kPairCodes; c += kWarp) {
                    const float dx = s * (lx - static_cast<float>(F::level_x(c)));
                    const float dy = s * (ly - static_cast<float>(F::level_y(c)));
                    const float delta = 2.0F * (dx * gpx + dy * gpy) + (dx * dx) * mxx + 2.0F * (dx * dy) * mxy + (dy * dy) * myy;
                    if (delta < best) {
                        best = delta;
                        chosen = c;
                    }
                }
                for (unsigned offset = kWarp / 2U; offset != 0U; offset /= 2U) {
                    const float other = __shfl_xor_sync(kFull, best, static_cast<int>(offset));
                    const unsigned other_code = __shfl_xor_sync(kFull, chosen, static_cast<int>(offset));
                    if (other_code != kNone && (chosen == kNone || other < best || (other == best && other_code < chosen))) {
                        best = other;
                        chosen = other_code;
                    }
                }
                if (chosen == kNone) continue;
                const float dx = s * (lx - static_cast<float>(F::level_x(chosen)));
                const float dy = s * (ly - static_cast<float>(F::level_y(chosen)));
                if (lane == p) {
                    code = chosen;
                    rx += dx;
                    ry += dy;
                }
                gx += dx * m[ix * ld + ox] + dy * m[iy * ld + ox];
                gy += dx * m[ix * ld + oy] + dy * m[iy * ld + oy];
                changed = true;
            }
        }
        if (refit) {
            const float cx = static_cast<float>(F::level_x(code)), cy = static_cast<float>(F::level_y(code));
            w.c[ox] = cx;
            w.c[oy] = cy;
            __syncwarp();
            float mcx = 0.0F, mcy = 0.0F;
            const float* m_ox = m + ox * ld;
            const float* m_oy = m + oy * ld;
            for (unsigned j = 0U; j < kGroup; ++j) {
                const float cj = w.c[j];
                mcx += m_ox[j] * cj;
                mcy += m_oy[j] * cj;
            }
            float cmc = cx * mcx + cy * mcy;
            float cg = cx * gx + cy * gy;
            for (unsigned off = kWarp / 2U; off > 0U; off >>= 1U) {
                cmc += __shfl_xor_sync(kFull, cmc, static_cast<int>(off));
                cg += __shfl_xor_sync(kFull, cg, static_cast<int>(off));
            }
            std::uint16_t bits = 0U;
            if (cmc > 0.0F) {
                const double optimum = static_cast<double>(s) + static_cast<double>(cg) / static_cast<double>(cmc);
                if (optimum > 0.0 && encode_scale(optimum / static_cast<double>(rp::kUnit), bits) && bits != 0U && bits != scale) {
                    const double ds = static_cast<double>(s) - static_cast<double>(scale_value_f32(bits));
                    const double delta = 2.0 * ds * static_cast<double>(cg) + (ds * ds) * static_cast<double>(cmc);
                    if (delta < 0.0) {
                        const float dsf = static_cast<float>(ds);
                        rx += dsf * cx;
                        ry += dsf * cy;
                        gx += dsf * mcx;
                        gy += dsf * mcy;
                        scale = bits;
                        changed = true;
                    }
                }
            }
        }
        any = any || changed;
        if (!changed) break;
    }
    return any;
}

template <class F>
__global__ void __launch_bounds__(kFastWarps* kWarp) feedback_group_f32(const float* t, unsigned k, unsigned rows, unsigned g, unsigned groups,
                                                                        const std::uint8_t* plain_codes_in, const std::uint16_t* plain_scales,
                                                                        std::uint8_t* fed_codes, std::uint16_t* fed_scales, const float* mg,
                                                                        const float* vg, float* ffneg, bool refit, bool last) {
    __shared__ WarpScratchF32 scratch[kFastWarps];
    const unsigned lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const unsigned row = blockIdx.x * kFastWarps + warp;
    if (row >= rows) return;
    WarpScratchF32& w = scratch[warp];
    const unsigned ox = pair_x(lane), oy = ox + 4U;
    const float* target = t + std::size_t{row} * k + std::size_t{g} * kGroup;
    const float tx = target[ox], ty = target[oy];
    const bool finite = __all_sync(kFull, isfinite(tx) && isfinite(ty));
    const std::size_t group = std::size_t{row} * groups + g;
    const float* mg_ox = mg + ox * kGroup;
    const float* mg_oy = mg + oy * kGroup;
    const auto eval_cand = [&](unsigned cand_code, std::uint16_t cand_scale, float& crx, float& cry, float& cgx, float& cgy) {
        const float s = scale_value_f32(cand_scale);
        crx = tx - s * static_cast<float>(F::level_x(cand_code));
        cry = ty - s * static_cast<float>(F::level_y(cand_code));
        w.r[ox] = crx;
        w.r[oy] = cry;
        __syncwarp();
        cgx = 0.0F;
        cgy = 0.0F;
        for (unsigned j = 0U; j < kGroup; ++j) {
            const float rj = w.r[j];
            cgx += mg_ox[j] * rj;
            cgy += mg_oy[j] * rj;
        }
        float loss = crx * cgx + cry * cgy;
        for (unsigned off = kWarp / 2U; off > 0U; off >>= 1U) loss += __shfl_xor_sync(kFull, loss, static_cast<int>(off));
        return loss;
    };
    unsigned code = plain_codes_in[group * kPairs + lane];
    std::uint16_t scale = plain_scales[group];
    float rx = 0.0F, ry = 0.0F, gx = 0.0F, gy = 0.0F;
    float best_loss = eval_cand(code, scale, rx, ry, gx, gy);
    if (finite) {
        std::uint16_t scales[6]{};
        unsigned scale_count = 0U;
        const auto add_scale = [&](std::uint16_t bits) {
            if (bits == 0U) return;
            for (unsigned si = 0U; si < scale_count; ++si)
                if (scales[si] == bits) return;
            if (scale_count < 6U) scales[scale_count++] = bits;
        };
        add_scale(scale);
        unsigned euc_code = 0U;
        std::uint16_t euc_scale = 0U;
        if (quantize_warp_f32<F>(tx, ty, lane, euc_code, euc_scale) == kOk) {
            add_scale(euc_scale);
            float crx = 0.0F, cry = 0.0F, cgx = 0.0F, cgy = 0.0F;
            const float euc_loss = eval_cand(euc_code, euc_scale, crx, cry, cgx, cgy);
            if (euc_loss < best_loss) {
                best_loss = euc_loss;
                code = euc_code;
                scale = euc_scale;
                rx = crx;
                ry = cry;
                gx = cgx;
                gy = cgy;
            }
        }
        const float mxx = mg_ox[ox], mxy = mg_ox[oy], myy = mg_oy[oy];
        float w_energy = mxx * (tx * tx) + myy * (ty * ty);
        float d_sum = mxx + myy;
        for (unsigned off = kWarp / 2U; off > 0U; off >>= 1U) {
            w_energy += __shfl_xor_sync(kFull, w_energy, static_cast<int>(off));
            d_sum += __shfl_xor_sync(kFull, d_sum, static_cast<int>(off));
        }
        if (d_sum > 0.0F && w_energy > 0.0F) {
            constexpr double kFactors[4] = {0.7071067811865476, 0.8408964152537145, 1.0, 1.1892071150027210};
            const double base = sqrt(static_cast<double>(w_energy) / static_cast<double>(d_sum)) * static_cast<double>(F::kSeedRms);
            for (unsigned fi = 0U; fi < 4U; ++fi) {
                std::uint16_t bits = 0U;
                if (encode_scale(base * kFactors[fi], bits)) add_scale(bits);
            }
        }
        for (unsigned si = 0U; si < scale_count; ++si) {
            const std::uint16_t bits = scales[si];
            const float s = scale_value_f32(bits);
            float best_q = CUDART_INF_F;
            unsigned cand_code = 0U;
            for (unsigned c = 0U; c < F::kPairCodes; ++c) {
                const float ex = tx - s * static_cast<float>(F::level_x(c));
                const float ey = ty - s * static_cast<float>(F::level_y(c));
                const float q = (ex * ex) * mxx + 2.0F * (ex * ey) * mxy + (ey * ey) * myy;
                if (q < best_q) {
                    best_q = q;
                    cand_code = c;
                }
            }
            float crx = 0.0F, cry = 0.0F, cgx = 0.0F, cgy = 0.0F;
            const float loss = eval_cand(cand_code, bits, crx, cry, cgx, cgy);
            if (loss < best_loss) {
                best_loss = loss;
                code = cand_code;
                scale = bits;
                rx = crx;
                ry = cry;
                gx = cgx;
                gy = cgy;
            }
        }
    }
    (void)descend_warp_f32<F>(lane, code, scale, rx, ry, gx, gy, mg, kGroup, refit, w);
    fed_codes[group * kPairs + lane] = static_cast<std::uint8_t>(code);
    if (lane == 0U) fed_scales[group] = scale;
    if (last) return;
    w.r[ox] = rx;
    w.r[oy] = ry;
    __syncwarp();
    for (unsigned half_index = 0U; half_index < 2U; ++half_index) {
        const unsigned j = half_index == 0U ? ox : oy;
        float acc = 0.0F;
        for (unsigned i = 0U; i <= j; ++i) acc += w.r[i] * vg[i * kGroup + j];
        ffneg[std::size_t{row} * kGroup + j] = -acc;
    }
}

__global__ void choose_rows_fast(unsigned rows, const double* loss_plain, const double* loss_fed, std::uint8_t* fed) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) fed[row] = loss_fed[row] < loss_plain[row] ? 1U : 0U;
}
__global__ void copy_chosen_f32(std::size_t count, unsigned k, const std::uint8_t* fed, const float* e1, const float* he1, float* e0,
                                float* he0) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count || !fed[index / k]) return;
    e0[index] = e1[index];
    he0[index] = he1[index];
}
__global__ void choose_codes_fast(std::size_t count, unsigned groups, const std::uint8_t* fed, const std::uint8_t* fed_codes,
                                  const std::uint16_t* fed_scales, std::uint8_t* codes, std::uint16_t* scales) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count || !fed[index / groups]) return;
    for (unsigned p = 0U; p < kPairs; ++p) codes[index * kPairs + p] = fed_codes[index * kPairs + p];
    scales[index] = fed_scales[index];
}

template <class F>
__global__ void __launch_bounds__(kFastWarps* kWarp) sweep_group_f32(float* e, const float* he, unsigned k, unsigned rows, unsigned g,
                                                                     unsigned groups, std::uint8_t* codes, std::uint16_t* scales,
                                                                     const float* h, bool refit, const std::uint8_t* active,
                                                                     std::uint8_t* sweep_changed, float* block) {
    __shared__ WarpScratchF32 scratch[kFastWarps];
    const unsigned lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const unsigned row = blockIdx.x * kFastWarps + warp;
    if (row >= rows) return;
    const unsigned ox = pair_x(lane), oy = ox + 4U;
    float* b = block + std::size_t{row} * kGroup;
    if (!active[row]) {
        b[ox] = 0.0F;
        b[oy] = 0.0F;
        return;
    }
    float* er = e + std::size_t{row} * k + std::size_t{g} * kGroup;
    const float* her = he + std::size_t{row} * k + std::size_t{g} * kGroup;
    const float ex = er[ox], ey = er[oy];
    float rx = ex, ry = ey, gx = her[ox], gy = her[oy];
    const std::size_t group = std::size_t{row} * groups + g;
    unsigned code = codes[group * kPairs + lane];
    std::uint16_t scale = scales[group];
    const float* m = h + std::size_t{g} * kGroup * k + std::size_t{g} * kGroup;
    const bool changed = descend_warp_f32<F>(lane, code, scale, rx, ry, gx, gy, m, k, refit, scratch[warp]);
    if (!changed) {
        b[ox] = 0.0F;
        b[oy] = 0.0F;
        return;
    }
    b[ox] = rx - ex;
    b[oy] = ry - ey;
    er[ox] = rx;
    er[oy] = ry;
    codes[group * kPairs + lane] = static_cast<std::uint8_t>(code);
    if (lane == 0U) {
        scales[group] = scale;
        sweep_changed[row] = 1U;
    }
}

__global__ void end_sweep_fast(unsigned rows, std::uint8_t* active, std::uint8_t* sweep_changed) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    active[row] = sweep_changed[row];
    sweep_changed[row] = 0U;
}

__global__ void fill_bytes_fast(std::uint8_t* p, unsigned count, std::uint8_t value) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) p[index] = value;
}

// ---------------------------------------------------------------------------------------------------------------------
// Helpers and session.

inline bool ok(cudaError_t status, const char* what, std::string& detail) {
    if (status == cudaSuccess) return true;
    detail = std::string(what) + ": " + cudaGetErrorString(status);
    return false;
}
inline bool ok_cublas(cublasStatus_t status, const char* what, std::string& detail) {
    if (status == CUBLAS_STATUS_SUCCESS) return true;
    detail = std::string(what) + ": cublas error " + std::to_string(static_cast<int>(status));
    return false;
}
inline bool ok_cusolver(cusolverStatus_t status, const char* what, std::string& detail) {
    if (status == CUSOLVER_STATUS_SUCCESS) return true;
    detail = std::string(what) + ": cusolver error " + std::to_string(static_cast<int>(status));
    return false;
}
inline unsigned blocks(std::size_t count, unsigned per_block) { return static_cast<unsigned>((count + per_block - 1U) / per_block); }

struct Buffer {
    void* p = nullptr;
    std::size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (p) (void)cudaFree(p);
    }
    bool reserve(std::size_t n, std::string& detail) {
        if (n <= bytes) return true;
        if (p) (void)cudaFree(p);
        p = nullptr;
        bytes = 0;
        if (!ok(cudaMalloc(&p, n), "cudaMalloc", detail)) return false;
        bytes = n;
        return true;
    }
    template <class T>
    T* as() const noexcept {
        return static_cast<T*>(p);
    }
};

struct DeviceScope {
    int saved = -1;
    bool enter(int device, std::string& detail) {
        int count = 0;
        if (!ok(cudaGetDeviceCount(&count), "cudaGetDeviceCount", detail)) return false;
        if (device < 0 || device >= count) {
            detail = "device " + std::to_string(device) + " out of range (" + std::to_string(count) + " devices)";
            return false;
        }
        int current = 0;
        if (!ok(cudaGetDevice(&current), "cudaGetDevice", detail)) return false;
        saved = current;
        return ok(cudaSetDevice(device), "cudaSetDevice", detail);
    }
    ~DeviceScope() {
        if (saved >= 0) (void)cudaSetDevice(saved);
    }
};

}  // namespace fast_device

namespace device {

struct FastCalibSession {
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    std::size_t k = 0;
    bool has_group_order = false;
    // FP64 factor build buffers + FP32 resident factor buffers.
    fast_device::Buffer h_f64, u_f64, tmp_f64, v_f64, m_f64, diag_f64, work_f64, dev_info;
    fast_device::Buffer probe_z, probe_w, probe_y, probe_max;
    fast_device::Buffer h_f32, u_f32, v_f32, m_f32, group_order;
    // FP32 row coder working set.
    fast_device::Buffer w_src, w, a0, b0, a1, b1, block, plain_codes, plain_scales, fed_codes, fed_scales, codes, scales, row_values, flags,
        status;
    ~FastCalibSession() {
        if (cusolver) (void)cusolverDnDestroy(cusolver);
        if (cublas) (void)cublasDestroy(cublas);
        if (stream) (void)cudaStreamDestroy(stream);
    }
};

}  // namespace device

namespace fast_device {

template <class F>
int run_calib_fast(device::FastCalibSession& st, const device::CalibRequest& rq, device::CalibResult& out, std::string& detail) {
    const std::size_t k = st.k, groups = k / kGroup;
    const unsigned n = rq.rows;
    const std::size_t per_row = (st.has_group_order ? 2U : 1U) * k * sizeof(float) + 4U * k * sizeof(float) + kGroup * sizeof(float) +
                                3U * groups * (kPairs + sizeof(std::uint16_t)) + 6U * sizeof(double) + 3U;
    const auto slab = static_cast<unsigned>(std::clamp<std::size_t>(rq.max_slab_bytes / per_row, 1U, n));
    const std::size_t cells = std::size_t{slab} * k, slab_groups = std::size_t{slab} * groups;
    if ((st.has_group_order && !st.w_src.reserve(cells * sizeof(float), detail)) || !st.w.reserve(cells * sizeof(float), detail) ||
        !st.a0.reserve(cells * sizeof(float), detail) || !st.b0.reserve(cells * sizeof(float), detail) ||
        !st.a1.reserve(cells * sizeof(float), detail) || !st.b1.reserve(cells * sizeof(float), detail) ||
        !st.block.reserve(std::size_t{slab} * kGroup * sizeof(float), detail) ||
        !st.plain_codes.reserve(slab_groups * kPairs, detail) || !st.plain_scales.reserve(slab_groups * 2U, detail) ||
        !st.fed_codes.reserve(slab_groups * kPairs, detail) || !st.fed_scales.reserve(slab_groups * 2U, detail) ||
        !st.codes.reserve(slab_groups * kPairs, detail) || !st.scales.reserve(slab_groups * 2U, detail) ||
        !st.row_values.reserve(std::size_t{slab} * 6U * sizeof(double), detail) || !st.flags.reserve(std::size_t{slab} * 3U, detail) ||
        !st.status.reserve(2U * sizeof(int), detail))
        return kDeviceError;
    out.slabs = 0;
    out.peak_device_bytes = st.h_f32.bytes + st.u_f32.bytes + st.v_f32.bytes + st.m_f32.bytes + st.group_order.bytes + st.w_src.bytes +
                            st.w.bytes + st.a0.bytes + st.b0.bytes + st.a1.bytes + st.b1.bytes + st.block.bytes + st.plain_codes.bytes +
                            st.plain_scales.bytes + st.fed_codes.bytes + st.fed_scales.bytes + st.codes.bytes + st.scales.bytes +
                            st.row_values.bytes + st.flags.bytes + st.status.bytes;

    cudaStream_t stream = st.stream;
    const auto* h = st.h_f32.as<const float>();
    const auto* u = st.u_f32.as<const float>();
    const auto* v = st.v_f32.as<const float>();
    const auto* m = st.m_f32.as<const float>();
    float* w = st.w.as<float>();
    float* a0 = st.a0.as<float>();
    float* b0 = st.b0.as<float>();
    float* a1 = st.a1.as<float>();
    float* b1 = st.b1.as<float>();
    float* block = st.block.as<float>();
    auto* pc = st.plain_codes.as<std::uint8_t>();
    auto* fc = st.fed_codes.as<std::uint8_t>();
    auto* cc = st.codes.as<std::uint8_t>();
    auto* ps = st.plain_scales.as<std::uint16_t>();
    auto* fs = st.fed_scales.as<std::uint16_t>();
    auto* cs = st.scales.as<std::uint16_t>();
    double* rv = st.row_values.as<double>();
    double* weight_energy = rv;
    double* output_energy = rv + slab;
    double* loss_plain = rv + 2U * std::size_t{slab};
    double* loss_fed = rv + 3U * std::size_t{slab};
    double* output_error = rv + 4U * std::size_t{slab};
    double* weight_error = rv + 5U * std::size_t{slab};
    std::uint8_t* fl = st.flags.as<std::uint8_t>();
    std::uint8_t* fed = fl;
    std::uint8_t* active = fl + slab;
    std::uint8_t* sweep_changed = fl + 2U * std::size_t{slab};
    int* status = st.status.as<int>();
    const auto kk = static_cast<unsigned>(k), gg = static_cast<unsigned>(groups);

    constexpr unsigned kBlock = 128U, kElementBlock = 256U;
    // Row-major C (rows x cols, ldc) = beta * C + alpha * A (rows x depth, lda) * B (depth x cols, ldb).
    const auto sgemm = [&](const float* a, int lda, const float* b, int ldb, float* c, int ldc, int rows, int cols, int depth,
                           float beta) -> bool {
        const float alpha = 1.0F;
        return ok_cublas(cublasSgemm(st.cublas, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, depth, &alpha, b, ldb, a, lda, &beta, c, ldc),
                         "cublasSgemm", detail);
    };
    const auto dot_rows = [&](const float* x, const float* y, unsigned ns_rows, double* dst) {
        constexpr unsigned kWarpsPerDotBlock = 4U;
        row_dot_f32_f64<<<blocks(ns_rows, kWarpsPerDotBlock), kWarpsPerDotBlock * kWarp, 0, stream>>>(x, y, ns_rows, kk, dst);
    };
    const auto launched = [&](const char* what) { return ok(cudaGetLastError(), what, detail); };

    int overflow = kOk;
    for (unsigned first = 0; first < n; first += slab) {
        const unsigned ns = std::min(slab, n - first);
        const std::size_t count = std::size_t{ns} * k, gcount = std::size_t{ns} * groups;
        if (!ok(cudaMemsetAsync(status, 0, 2U * sizeof(int), stream), "cudaMemsetAsync(status)", detail)) return kDeviceError;
        if (st.has_group_order) {
            if (!ok(cudaMemcpyAsync(st.w_src.p, rq.w + std::size_t{first} * k, count * sizeof(float), cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(rows)", detail))
                return kDeviceError;
            rotate_groups_ordered_f32<<<blocks(gcount, kBlock), kBlock, 0, stream>>>(
                st.w_src.as<const float>(), w, gg, st.group_order.as<const std::uint32_t>(), gcount, status);
        } else {
            if (!ok(cudaMemcpyAsync(w, rq.w + std::size_t{first} * k, count * sizeof(float), cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(rows)", detail))
                return kDeviceError;
            rotate_groups_f32<<<blocks(gcount, kBlock), kBlock, 0, stream>>>(w, gcount, status);
        }
        if (overflow != kOk) {
            int rotated_status = kOk;
            if (!launched("rotate stage") ||
                !ok(cudaMemcpyAsync(&rotated_status, status, sizeof(int), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync(status)",
                    detail) ||
                !ok(cudaStreamSynchronize(stream), "fast calibrated coder", detail))
                return kDeviceError;
            if (rotated_status != kOk) return rotated_status;
            continue;
        }
        plain_codes_f32<F><<<blocks(gcount, kBlock), kBlock, 0, stream>>>(w, gcount, pc, ps, status + 1);
        // |w|^2 and w H' w^T.
        if (!sgemm(w, static_cast<int>(k), h, static_cast<int>(k), b0, static_cast<int>(k), static_cast<int>(ns), static_cast<int>(k),
                   static_cast<int>(k), 0.0F))
            return kDeviceError;
        dot_rows(w, w, ns, weight_energy);
        dot_rows(w, b0, ns, output_energy);
        // (P): e, H'e and loss of plain codes.
        residual_f32<F><<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(w, pc, ps, count, a0);
        if (!sgemm(a0, static_cast<int>(k), h, static_cast<int>(k), b0, static_cast<int>(k), static_cast<int>(ns), static_cast<int>(k),
                   static_cast<int>(k), 0.0F))
            return kDeviceError;
        dot_rows(a0, b0, ns, loss_plain);
        if (!launched("plain stage")) return kDeviceError;
        if (!ok(cudaMemcpyAsync(cc, pc, gcount * kPairs, cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync(codes)", detail) ||
            !ok(cudaMemcpyAsync(cs, ps, gcount * 2U, cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync(scales)", detail))
            return kDeviceError;
        if (rq.feedback) {
            if (!ok(cudaMemcpyAsync(a1, w, count * sizeof(float), cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync(t)", detail))
                return kDeviceError;
            for (std::size_t g = 0; g < groups; ++g) {
                const bool last = g + 1U == groups;
                feedback_group_f32<F><<<blocks(ns, kFastWarps), kFastWarps * kWarp, 0, stream>>>(
                    a1, kk, ns, static_cast<unsigned>(g), gg, pc, ps, fc, fs, m + g * kGroup * kGroup, v + g * kGroup * kGroup, block,
                    rq.refit, last);
                if (last) break;
                const std::size_t next = (g + 1U) * kGroup;
                if (!sgemm(block, static_cast<int>(kGroup), u + g * kGroup * k + next, static_cast<int>(k), a1 + next, static_cast<int>(k),
                           static_cast<int>(ns), static_cast<int>(k - next), static_cast<int>(kGroup), 1.0F))
                    return kDeviceError;
            }
            residual_f32<F><<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(w, fc, fs, count, a1);
            if (!sgemm(a1, static_cast<int>(k), h, static_cast<int>(k), b1, static_cast<int>(k), static_cast<int>(ns), static_cast<int>(k),
                       static_cast<int>(k), 0.0F))
                return kDeviceError;
            dot_rows(a1, b1, ns, loss_fed);
            choose_rows_fast<<<blocks(ns, kBlock), kBlock, 0, stream>>>(ns, loss_plain, loss_fed, fed);
            copy_chosen_f32<<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(count, kk, fed, a1, b1, a0, b0);
            choose_codes_fast<<<blocks(gcount, kBlock), kBlock, 0, stream>>>(gcount, gg, fed, fc, fs, cc, cs);
            if (!launched("feedback stage")) return kDeviceError;
        }
        if (rq.sweeps != 0U) {
            fill_bytes_fast<<<blocks(ns, kBlock), kBlock, 0, stream>>>(active, ns, 1U);
            fill_bytes_fast<<<blocks(ns, kBlock), kBlock, 0, stream>>>(sweep_changed, ns, 0U);
            for (unsigned sweep = 0; sweep < rq.sweeps; ++sweep) {
                const bool last_sweep = sweep + 1U == rq.sweeps;
                for (std::size_t g = 0; g < groups; ++g) {
                    sweep_group_f32<F><<<blocks(ns, kFastWarps), kFastWarps * kWarp, 0, stream>>>(
                        a0, b0, kk, ns, static_cast<unsigned>(g), gg, cc, cs, h, rq.refit, active, sweep_changed, block);
                    if (!last_sweep) {
                        if (!sgemm(block, static_cast<int>(kGroup), h + g * kGroup * k, static_cast<int>(k), b0, static_cast<int>(k),
                                   static_cast<int>(ns), static_cast<int>(k), static_cast<int>(kGroup), 1.0F))
                            return kDeviceError;
                    } else if (g + 1U < groups) {
                        const std::size_t next = (g + 1U) * kGroup;
                        if (!sgemm(block, static_cast<int>(kGroup), h + g * kGroup * k + next, static_cast<int>(k), b0 + next,
                                   static_cast<int>(k), static_cast<int>(ns), static_cast<int>(k - next), static_cast<int>(kGroup), 1.0F))
                            return kDeviceError;
                    }
                }
                end_sweep_fast<<<blocks(ns, kBlock), kBlock, 0, stream>>>(ns, active, sweep_changed);
            }
            residual_f32<F><<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(w, cc, cs, count, a0);
            if (!sgemm(a0, static_cast<int>(k), h, static_cast<int>(k), b0, static_cast<int>(k), static_cast<int>(ns), static_cast<int>(k),
                       static_cast<int>(k), 0.0F))
                return kDeviceError;
            if (!launched("sweep stage")) return kDeviceError;
        }
        dot_rows(a0, b0, ns, output_error);
        dot_rows(a0, a0, ns, weight_error);
        const std::uint8_t* out_codes_dev = cc;
        const std::uint16_t* out_scales_dev = cs;
        if (st.has_group_order) {
            unpermute_codes_fast<<<blocks(gcount, kBlock), kBlock, 0, stream>>>(
                cc, cs, fc, fs, gg, st.group_order.as<const std::uint32_t>(), gcount);
            out_codes_dev = fc;
            out_scales_dev = fs;
        }
        if (!launched("final stage")) return kDeviceError;
        const std::size_t at = first;
        const auto down = [&](void* to, const void* from, std::size_t bytes) {
            return ok(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync(results)", detail);
        };
        int codes_status[2]{};
        if (!down(out.codes + at * groups * kPairs, out_codes_dev, gcount * kPairs) ||
            !down(out.scales + at * groups, out_scales_dev, gcount * 2U) ||
            !down(out.weight_error + at, weight_error, ns * sizeof(double)) ||
            !down(out.weight_energy + at, weight_energy, ns * sizeof(double)) ||
            !down(out.output_error + at, output_error, ns * sizeof(double)) ||
            !down(out.output_energy + at, output_energy, ns * sizeof(double)) ||
            !down(out.plain_output_error + at, loss_plain, ns * sizeof(double)) || !down(codes_status, status, sizeof(codes_status)) ||
            !ok(cudaStreamSynchronize(stream), "fast calibrated coder", detail))
            return kDeviceError;
        ++out.slabs;
        if (codes_status[0] != kOk) return codes_status[0];
        if (codes_status[1] != kOk) overflow = codes_status[1];
    }
    return overflow;
}

}  // namespace fast_device

namespace device {

int fast_calib_open(int device_index, FastCalibSession*& session, std::string& detail) {
    session = nullptr;
    fast_device::DeviceScope scope;
    if (!scope.enter(device_index, detail)) return kDeviceError;
    // A runtime context and vendor libraries can work even when our kernels have no image for this GPU.
    cudaFuncAttributes attributes{};
    if (!fast_device::ok(cudaFuncGetAttributes(&attributes, fast_device::symmetrize_f64),
                         "CUDA fast factor kernel (check CUDA_VISIBLE_DEVICES and CMAKE_CUDA_ARCHITECTURES)", detail))
        return kDeviceError;
    auto* s = new FastCalibSession;
    s->device = device_index;
    if (!fast_device::ok(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking), "cudaStreamCreate", detail) ||
        !fast_device::ok_cublas(cublasCreate(&s->cublas), "cublasCreate", detail) ||
        !fast_device::ok_cublas(cublasSetStream(s->cublas, s->stream), "cublasSetStream", detail) ||
        !fast_device::ok_cublas(cublasSetMathMode(s->cublas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode", detail) ||
        !fast_device::ok_cusolver(cusolverDnCreate(&s->cusolver), "cusolverDnCreate", detail) ||
        !fast_device::ok_cusolver(cusolverDnSetStream(s->cusolver, s->stream), "cusolverDnSetStream", detail)) {
        delete s;
        return kDeviceError;
    }
    session = s;
    return kOk;
}

void fast_calib_close(FastCalibSession* session) noexcept {
    if (!session) return;
    int saved = -1;
    if (cudaGetDevice(&saved) == cudaSuccess) (void)cudaSetDevice(session->device);
    delete session;
    if (saved >= 0) (void)cudaSetDevice(saved);
}

int fast_calib_bind_factor(FastCalibSession* s, std::size_t k, const double* h, const double* u, const double* v, const double* m,
                           const std::uint32_t* group_order, std::string& detail) {
    fast_device::DeviceScope scope;
    if (!scope.enter(s->device, detail)) return kDeviceError;
    const std::size_t groups = k / fast_device::kGroup;
    const std::size_t square_f64 = k * k * sizeof(double), blocks_f64 = groups * fast_device::kGroup * fast_device::kGroup * sizeof(double);
    const std::size_t square_f32 = k * k * sizeof(float), blocks_f32 = groups * fast_device::kGroup * fast_device::kGroup * sizeof(float);
    s->k = 0;
    s->has_group_order = false;
    if (!s->h_f64.reserve(square_f64, detail) || !s->u_f64.reserve(square_f64, detail) || !s->v_f64.reserve(blocks_f64, detail) ||
        !s->m_f64.reserve(blocks_f64, detail) || !s->h_f32.reserve(square_f32, detail) || !s->u_f32.reserve(square_f32, detail) ||
        !s->v_f32.reserve(blocks_f32, detail) || !s->m_f32.reserve(blocks_f32, detail) ||
        !fast_device::ok(cudaMemcpyAsync(s->h_f64.p, h, square_f64, cudaMemcpyHostToDevice, s->stream), "cudaMemcpy(h)", detail) ||
        !fast_device::ok(cudaMemcpyAsync(s->u_f64.p, u, square_f64, cudaMemcpyHostToDevice, s->stream), "cudaMemcpy(u)", detail) ||
        !fast_device::ok(cudaMemcpyAsync(s->v_f64.p, v, blocks_f64, cudaMemcpyHostToDevice, s->stream), "cudaMemcpy(v)", detail) ||
        !fast_device::ok(cudaMemcpyAsync(s->m_f64.p, m, blocks_f64, cudaMemcpyHostToDevice, s->stream), "cudaMemcpy(m)", detail))
        return kDeviceError;
    constexpr unsigned kCastBlock = 256U;
    fast_device::cast_f64_to_f32<<<fast_device::blocks(k * k, kCastBlock), kCastBlock, 0, s->stream>>>(
        s->h_f64.as<const double>(), s->h_f32.as<float>(), k * k);
    fast_device::cast_f64_to_f32<<<fast_device::blocks(k * k, kCastBlock), kCastBlock, 0, s->stream>>>(
        s->u_f64.as<const double>(), s->u_f32.as<float>(), k * k);
    const std::size_t blk_elems = groups * fast_device::kGroup * fast_device::kGroup;
    fast_device::cast_f64_to_f32<<<fast_device::blocks(blk_elems, kCastBlock), kCastBlock, 0, s->stream>>>(
        s->v_f64.as<const double>(), s->v_f32.as<float>(), blk_elems);
    fast_device::cast_f64_to_f32<<<fast_device::blocks(blk_elems, kCastBlock), kCastBlock, 0, s->stream>>>(
        s->m_f64.as<const double>(), s->m_f32.as<float>(), blk_elems);
    if (group_order) {
        if (!s->group_order.reserve(groups * sizeof(std::uint32_t), detail) ||
            !fast_device::ok(cudaMemcpyAsync(s->group_order.p, group_order, groups * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                                             s->stream),
                             "cudaMemcpy(group_order)", detail))
            return kDeviceError;
        s->has_group_order = true;
    }
    if (!fast_device::ok(cudaGetLastError(), "fast_calib_bind_factor", detail) ||
        !fast_device::ok(cudaStreamSynchronize(s->stream), "fast_calib_bind_factor", detail))
        return kDeviceError;
    s->k = k;
    return kOk;
}

int fast_calib_build_factor(FastCalibSession* s, std::size_t k, const double* raw_moments_lower, double damp, bool act_order, double bound,
                            double& identity_error, std::string& detail) {
    fast_device::DeviceScope scope;
    if (!scope.enter(s->device, detail)) return kDeviceError;
    const auto kk = static_cast<unsigned>(k);
    const auto gg = static_cast<unsigned>(k / fast_device::kGroup);
    const std::size_t square_f64 = k * k * sizeof(double);
    const std::size_t blk_elems = std::size_t{gg} * fast_device::kGroup * fast_device::kGroup;
    const std::size_t blocks_f64 = blk_elems * sizeof(double);
    const std::size_t square_f32 = k * k * sizeof(float), blocks_f32 = blk_elems * sizeof(float);
    constexpr std::size_t kProbes = 32U;
    s->k = 0;
    s->has_group_order = false;
    identity_error = 0.0;

    int lwork = 0;
    if (!fast_device::ok_cusolver(
            cusolverDnDpotrf_bufferSize(s->cusolver, CUBLAS_FILL_MODE_UPPER, static_cast<int>(k), nullptr, static_cast<int>(k), &lwork),
            "cusolverDnDpotrf_bufferSize", detail))
        return kDeviceError;
    const std::size_t work_bytes = std::max<std::size_t>(1U, static_cast<std::size_t>(lwork)) * sizeof(double);
    const unsigned diff_blocks = std::min<unsigned>(256U, fast_device::blocks(k * kProbes, 256U));
    if (!s->h_f64.reserve(square_f64, detail) || !s->u_f64.reserve(square_f64, detail) || !s->tmp_f64.reserve(square_f64, detail) ||
        !s->v_f64.reserve(blocks_f64, detail) || !s->m_f64.reserve(blocks_f64, detail) || !s->diag_f64.reserve(k * sizeof(double), detail) ||
        !s->work_f64.reserve(work_bytes, detail) || !s->dev_info.reserve(sizeof(int), detail) ||
        !s->probe_z.reserve(k * kProbes * sizeof(double), detail) || !s->probe_w.reserve(k * kProbes * sizeof(double), detail) ||
        !s->probe_y.reserve(k * kProbes * sizeof(double), detail) || !s->probe_max.reserve(diff_blocks * sizeof(double), detail) ||
        !s->h_f32.reserve(square_f32, detail) || !s->u_f32.reserve(square_f32, detail) || !s->v_f32.reserve(blocks_f32, detail) ||
        !s->m_f32.reserve(blocks_f32, detail))
        return kDeviceError;

    // 1. Upload raw source-basis moments (lower triangle filled), symmetrise and H64-rotate on GPU.
    if (!fast_device::ok(cudaMemcpyAsync(s->h_f64.p, raw_moments_lower, square_f64, cudaMemcpyHostToDevice, s->stream),
                         "cudaMemcpy(moments)", detail))
        return kDeviceError;
    const dim3 tile2d(16U, 16U);
    const dim3 grid2d(fast_device::blocks(k, 16U), fast_device::blocks(k, 16U));
    fast_device::symmetrize_f64<<<grid2d, tile2d, 0, s->stream>>>(s->h_f64.as<double>(), kk);
    if (!fast_device::ok(cudaGetLastError(), "symmetrize_f64", detail)) return kDeviceError;
    fast_device::rotate_rows_f64<<<fast_device::blocks(k * gg, 128U), 128U, 0, s->stream>>>(s->h_f64.as<double>(), kk, gg);
    if (!fast_device::ok(cudaGetLastError(), "rotate_rows_f64", detail)) return kDeviceError;
    fast_device::rotate_cols_f64<<<dim3(gg, gg), fast_device::kGroup, 0, s->stream>>>(s->h_f64.as<double>(), kk, gg);
    if (!fast_device::ok(cudaGetLastError(), "rotate_cols_f64", detail)) return kDeviceError;

    // 2. Dead channels, damping, and optional block-64 act_order from rotated diagonal.
    fast_device::extract_diag_f64<<<fast_device::blocks(k, 256U), 256U, 0, s->stream>>>(s->h_f64.as<const double>(), kk,
                                                                                         s->diag_f64.as<double>());
    if (!fast_device::ok(cudaGetLastError(), "extract_diag_f64", detail)) return kDeviceError;
    std::vector<double> diag(k);
    if (!fast_device::ok(cudaMemcpyAsync(diag.data(), s->diag_f64.p, k * sizeof(double), cudaMemcpyDeviceToHost, s->stream),
                         "cudaMemcpy(diag)", detail) ||
        !fast_device::ok(cudaStreamSynchronize(s->stream), "fast_calib_build_factor(diag)", detail))
        return kDeviceError;
    double live_sum = 0.0;
    std::size_t live = 0;
    for (std::size_t i = 0; i < k; ++i)
        if (diag[i] != 0.0) {
            live_sum += diag[i];
            ++live;
        }
    const double mean = live != 0U ? live_sum / static_cast<double>(live) : 1.0;
    fast_device::apply_damp_f64<<<fast_device::blocks(k, 256U), 256U, 0, s->stream>>>(s->h_f64.as<double>(), kk, mean, damp);
    if (!fast_device::ok(cudaGetLastError(), "apply_damp_f64", detail)) return kDeviceError;

    if (act_order) {
        std::vector<double> traces(gg, 0.0);
        for (unsigned b = 0U; b < gg; ++b) {
            double tr = 0.0;
            for (unsigned i = 0U; i < fast_device::kGroup; ++i) tr += diag[std::size_t{b} * fast_device::kGroup + i];
            traces[b] = tr;
        }
        std::vector<std::uint32_t> order(gg);
        for (unsigned b = 0U; b < gg; ++b) order[b] = b;
        std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return traces[a] > traces[b]; });
        bool identity = true;
        for (unsigned g = 0U; g < gg; ++g)
            if (order[g] != g) {
                identity = false;
                break;
            }
        if (!identity) {
            if (!s->group_order.reserve(gg * sizeof(std::uint32_t), detail) ||
                !fast_device::ok(cudaMemcpyAsync(s->group_order.p, order.data(), gg * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                                                 s->stream),
                                 "cudaMemcpy(order)", detail))
                return kDeviceError;
            fast_device::permute_blocks_f64<<<dim3(gg, gg), fast_device::kGroup, 0, s->stream>>>(
                s->h_f64.as<const double>(), s->u_f64.as<double>(), s->group_order.as<const std::uint32_t>(), kk, gg);
            if (!fast_device::ok(cudaGetLastError(), "permute_blocks_f64", detail)) return kDeviceError;
            std::swap(s->h_f64.p, s->u_f64.p);
            std::swap(s->h_f64.bytes, s->u_f64.bytes);
            s->has_group_order = true;
        }
    }

    // 3. FP64 Reverse-Cholesky: P H' P = L~ L~^T, then L~^-1 via cublasDtrsm, then U = P L~^-1 P (upper).
    fast_device::reverse_sym_f64<<<grid2d, tile2d, 0, s->stream>>>(s->h_f64.as<const double>(), s->u_f64.as<double>(), kk);
    if (!fast_device::ok(cudaGetLastError(), "reverse_sym_f64", detail)) return kDeviceError;
    if (!fast_device::ok_cusolver(cusolverDnDpotrf(s->cusolver, CUBLAS_FILL_MODE_UPPER, static_cast<int>(k), s->u_f64.as<double>(),
                                                   static_cast<int>(k), s->work_f64.as<double>(), lwork, s->dev_info.as<int>()),
                                  "cusolverDnDpotrf", detail))
        return kDeviceError;
    int info = 0;
    if (!fast_device::ok(cudaMemcpyAsync(&info, s->dev_info.p, sizeof(int), cudaMemcpyDeviceToHost, s->stream), "cudaMemcpy(devInfo)",
                         detail) ||
        !fast_device::ok(cudaStreamSynchronize(s->stream), "cusolverDnDpotrf", detail))
        return kDeviceError;
    if (info != 0) {
        detail = "gptq: Hessian not positive definite (raise damp)";
        return kNonFinite;
    }
    fast_device::set_identity_f64<<<grid2d, tile2d, 0, s->stream>>>(s->tmp_f64.as<double>(), kk);
    const double one = 1.0, zero = 0.0;
    if (!fast_device::ok_cublas(cublasDtrsm(s->cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                                            static_cast<int>(k), static_cast<int>(k), &one, s->u_f64.as<const double>(),
                                            static_cast<int>(k), s->tmp_f64.as<double>(), static_cast<int>(k)),
                                "cublasDtrsm", detail))
        return kDeviceError;
    fast_device::reverse_to_upper_f64<<<grid2d, tile2d, 0, s->stream>>>(s->tmp_f64.as<const double>(), s->u_f64.as<double>(), kk);

    // 4. Deterministic 32-probe Rademacher identity check: max |U^T (U (H' Z)) - Z| < bound.
    std::vector<double> z_host(k * kProbes);
    std::uint64_t state = 0x517cc1b727220a95ULL ^ static_cast<std::uint64_t>(k);
    for (std::size_t i = 0; i < k; ++i) {
        std::uint64_t x = (state += 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
        x ^= x >> 31U;
        for (std::size_t r = 0; r < kProbes; ++r) z_host[i * kProbes + r] = ((x >> r) & 1ULL) ? 1.0 : -1.0;
    }
    if (!fast_device::ok(cudaMemcpyAsync(s->probe_z.p, z_host.data(), z_host.size() * sizeof(double), cudaMemcpyHostToDevice, s->stream),
                         "cudaMemcpy(probe_z)", detail) ||
        !fast_device::ok_cublas(cublasDgemm(s->cublas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(kProbes), static_cast<int>(k),
                                            static_cast<int>(k), &one, s->probe_z.as<const double>(), static_cast<int>(kProbes),
                                            s->h_f64.as<const double>(), static_cast<int>(k), &zero, s->probe_w.as<double>(),
                                            static_cast<int>(kProbes)),
                                "cublasDgemm(H*Z)", detail) ||
        !fast_device::ok_cublas(cublasDgemm(s->cublas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(kProbes), static_cast<int>(k),
                                            static_cast<int>(k), &one, s->probe_w.as<const double>(), static_cast<int>(kProbes),
                                            s->u_f64.as<const double>(), static_cast<int>(k), &zero, s->probe_y.as<double>(),
                                            static_cast<int>(kProbes)),
                                "cublasDgemm(U*W)", detail) ||
        !fast_device::ok_cublas(cublasDgemm(s->cublas, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(kProbes), static_cast<int>(k),
                                            static_cast<int>(k), &one, s->probe_y.as<const double>(), static_cast<int>(kProbes),
                                            s->u_f64.as<const double>(), static_cast<int>(k), &zero, s->probe_w.as<double>(),
                                            static_cast<int>(kProbes)),
                                "cublasDgemm(Ut*Y)", detail))
        return kDeviceError;
    fast_device::max_abs_diff_f64<<<diff_blocks, 256U, 0, s->stream>>>(s->probe_w.as<const double>(), s->probe_z.as<const double>(),
                                                                       k * kProbes, s->probe_max.as<double>());
    std::vector<double> max_host(diff_blocks);
    if (!fast_device::ok(cudaMemcpyAsync(max_host.data(), s->probe_max.p, diff_blocks * sizeof(double), cudaMemcpyDeviceToHost, s->stream),
                         "cudaMemcpy(probe_max)", detail) ||
        !fast_device::ok(cudaStreamSynchronize(s->stream), "fast_calib_build_factor(check)", detail))
        return kDeviceError;
    identity_error = *std::max_element(max_host.begin(), max_host.end());
    if (!(identity_error < bound)) {
        detail = "rot-lut calib: inverse factor fails |U^T U H - I| < bound (" + std::to_string(identity_error) + "); raise damp";
        return kNonFinite;
    }

    // 5. Block metrics V_g = U_gg^-1 and M_g = V_g V_g^T in FP64, then downcast H', U, V, M to FP32.
    fast_device::compute_block_metrics_f64<<<gg, fast_device::kGroup, 0, s->stream>>>(
        s->u_f64.as<const double>(), s->v_f64.as<double>(), s->m_f64.as<double>(), kk, gg);
    constexpr unsigned kCastBlock = 256U;
    fast_device::cast_f64_to_f32<<<fast_device::blocks(k * k, kCastBlock), kCastBlock, 0, s->stream>>>(
        s->h_f64.as<const double>(), s->h_f32.as<float>(), k * k);
    fast_device::cast_f64_to_f32<<<fast_device::blocks(k * k, kCastBlock), kCastBlock, 0, s->stream>>>(
        s->u_f64.as<const double>(), s->u_f32.as<float>(), k * k);
    fast_device::cast_f64_to_f32<<<fast_device::blocks(blk_elems, kCastBlock), kCastBlock, 0, s->stream>>>(
        s->v_f64.as<const double>(), s->v_f32.as<float>(), blk_elems);
    fast_device::cast_f64_to_f32<<<fast_device::blocks(blk_elems, kCastBlock), kCastBlock, 0, s->stream>>>(
        s->m_f64.as<const double>(), s->m_f32.as<float>(), blk_elems);
    if (!fast_device::ok(cudaGetLastError(), "fast_calib_build_factor(cast)", detail) ||
        !fast_device::ok(cudaStreamSynchronize(s->stream), "fast_calib_build_factor", detail))
        return kDeviceError;
    s->k = k;
    return kOk;
}

int fast_calib_code(FastCalibSession* s, PairFormat format, const CalibRequest& request, CalibResult& out, std::string& detail) {
    fast_device::DeviceScope scope;
    if (!scope.enter(s->device, detail)) return kDeviceError;
    if (s->k == 0U) {
        detail = "no factor bound";
        return kDeviceError;
    }
    switch (format) {
    case PairFormat::rot_lut325: return fast_device::run_calib_fast<fast_device::Device325Fast>(*s, request, out, detail);
    case PairFormat::rot_lut275: return fast_device::run_calib_fast<fast_device::Device275Fast>(*s, request, out, detail);
    case PairFormat::rot_lut225: return fast_device::run_calib_fast<fast_device::Device225Fast>(*s, request, out, detail);
    }
    detail = "unknown pair format";
    return kDeviceError;
}

}  // namespace device
}  // namespace strix::weight::rot_lut::cuda_pack
