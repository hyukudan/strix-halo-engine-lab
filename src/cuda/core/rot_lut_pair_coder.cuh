#pragma once
// Device bodies of the CUDA coders of the H64 pair formats (strix/core/rot_lut_pair.hpp), shared by every format and
// instantiated by a device format trait F (src/cuda/core/rot_lut_pair_coder.cu: Device325, Device275):
//   kPairCodes, kTileBytes, kScaleOffset, kMagic, kSeedRms, kSeedPeak, kSeedFlat, kSeedTail
//   level_x(code), level_y(code), nearest(a, b, scale), with_signs(code, x_negative, y_negative)   (__device__)
//   store(tile, lane, codes)                                                                     (__device__)
// They are bitwise ports of the host bodies (src/core/rot_lut_pair_body.hpp, the plain search and pack) and of the
// calibrated row coder (strix/weight/host_rot_lut_pair_calib.hpp), compiled with --fmad=false: every product and sum
// is rounded where the host rounds it, and every sum that reaches a decision keeps the host's order:
//   - a sum over 64 or k terms runs in one thread in ascending order (the residual, the losses, the metric products);
//   - the k x k products (E H', the feedback E U and the sweep updates) are gemm_ordered: each output is one thread's
//     accumulator over ascending k with a separate multiply and add, which is the host's loop (H' is exactly symmetric,
//     so (E H')[r][i] = sum_j e[j] H'[j][i] is the host's sum_j H'[i][j] e[j] term by term);
//   - the eager feedback t_F -= (r V) U_BF of the host reaches each t[j] in ascending (group, row of U) order, which is
//     the order of one gemm_ordered launch per group;
//   - the descent of a group is one warp per row: lane p owns pair p; the 64 code trials of a pair are spread over
//     the lanes and the warp argmin keeps the least change and, on ties, the lowest code (the host's first);
//   - a failing plain group is reported as the host reports the first one in [row, group] order: the least of
//     (group index << 2 | status) over the failing groups of every slab (64-bit atomicMin).
// The calibrated coder advances every row of a slab one group at a time, so the rows share the factor through L2.
// Home: shared (CUDA kernel bodies of the pair formats' host packers).
#include "strix/core/rot_lut_pair.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "weight/rot_lut_pack_cuda_device.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strix::weight::rot_lut::cuda_pack::pair_device {

namespace rp = strix::core::rot_lut_pair;
namespace half = strix::weight::ieee_half;
using device::kDeviceError, device::kNonFinite, device::kOk, device::kOverflow;

inline constexpr unsigned kGroup = rp::kGroup, kPairs = rp::kPairs, kWarp = 32U, kFull = 0xffffffffU;
inline constexpr unsigned kNone = 0xffffffffU;
inline constexpr unsigned long long kNoFailure = ~0ULL;

// One group as its pair codes in group order and its scale bits (rot_lut_pair::Pairs).
struct Codes {
    std::uint8_t code[kPairs];
    std::uint16_t scale;
};

// Coefficient of the first coordinate of pair p (the second is 4 further).
__host__ __device__ constexpr unsigned pair_x(unsigned p) { return 8U * (p / 4U) + p % 4U; }

// rot_lut_pair::encode_scale.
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

// The decoder's FP32 group scale, widened (pair_calib::detail::scale_value).
__device__ inline double scale_value(std::uint16_t bits) { return static_cast<double>(half::decode(bits) * rp::kUnit); }

// core/hadamard_reference.hpp: ascending stride, then times 1/sqrt(64) = 0.125 (exact).
__device__ inline void fwht64(float* x) {
#pragma unroll
    for (unsigned stride = 1U; stride < kGroup; stride *= 2U)
#pragma unroll
        for (unsigned base = 0U; base < kGroup; base += 2U * stride)
#pragma unroll
            for (unsigned j = 0U; j < stride; ++j) {
                const float left = x[base + j], right = x[base + j + stride];
                x[base + j] = left + right;
                x[base + j + stride] = left - right;
            }
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) x[i] *= 0.125F;
}

__device__ inline void signs(float* x) {
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i)
        if (rp::negative(i)) x[i] = -x[i];
}

// ---------------------------------------------------------------------------------------------------------------------
// Plain search (Body::Fit::refine and quantize_rotated), one thread per group.

// The codes of a trial four to a word (pair p in byte p % 4 of word p / 4): a third of the registers of a byte array.
struct PackedCodes {
    std::uint32_t word[kPairs / 4U];
    std::uint16_t scale;
};

template <class F>
__device__ void refine(const float* x, double target, PackedCodes& best, double& error) {
    std::uint16_t previous = 0xffffU;
    for (unsigned iter = 0U; iter < 4U; ++iter) {
        PackedCodes trial{};
        if (!encode_scale(target, trial.scale) || trial.scale == previous) break;
        previous = trial.scale;
        const double scale = scale_value(trial.scale);
        double dot = 0.0;
        unsigned norm = 0U;
        for (unsigned i = 0U; i < kGroup; i += 8U) {
            for (unsigned j = 0U; j < 4U; ++j) {
                const float u = x[i + j], v = x[i + j + 4U];
                const double a = static_cast<double>(fabsf(u)), b = static_cast<double>(fabsf(v));
                const unsigned code = F::nearest(a, b, scale);
                const int lx = F::level_x(code), ly = F::level_y(code);
                norm += static_cast<unsigned>(lx * lx + ly * ly);
                dot += a * lx + b * ly;
                trial.word[i / 8U] |= F::with_signs(code, u < 0.0F, v < 0.0F) << (8U * j);
            }
        }
        const double e = scale * (scale * norm - 2.0 * dot);
        if (e < error) {
            error = e;
            best = trial.scale ? trial : PackedCodes{};
        }
        target = dot / (norm * static_cast<double>(rp::kUnit));
    }
}

// x: one rotated group. `error` starts at +infinity as on the host, so a group whose every seed overflows reports
// kOverflow instead of being coded as zero.
template <class F>
__device__ int quantize_rotated(const float* x, Codes& out) {
    double energy = 0.0, peak = 0.0;
    for (unsigned i = 0U; i < kGroup; ++i) {
        const double v = static_cast<double>(x[i]);
        if (!isfinite(v)) return kNonFinite;
        energy += v * v;
        peak = fmax(peak, fabs(v));
    }
    out = Codes{};
    if (energy == 0.0) return kOk;
    double error = CUDART_INF;
    const double rms = sqrt(energy / kGroup);
    PackedCodes best{};
    refine<F>(x, rms * F::kSeedRms, best, error);
    refine<F>(x, peak * F::kSeedPeak, best, error);
    refine<F>(x, rms * (peak < 1.5 * rms ? F::kSeedFlat : F::kSeedTail), best, error);
#pragma unroll
    for (unsigned p = 0U; p < kPairs; ++p) out.code[p] = static_cast<std::uint8_t>(best.word[p / 4U] >> (8U * (p % 4U)));
    out.scale = best.scale;
    return isfinite(error) ? kOk : kOverflow;
}

// The same search with lane p on pair p (x in shared memory, the same for every lane). The integer norm is exact in
// any order; the FP64 dot product is summed over the pairs in ascending order by every lane.
template <class F>
__device__ void refine_warp(const float* x, unsigned lane, double target, unsigned& code, std::uint16_t& scale, double& error) {
    const unsigned ix = pair_x(lane);
    const float u = x[ix], v = x[ix + 4U];
    const double a = static_cast<double>(fabsf(u)), b = static_cast<double>(fabsf(v));
    std::uint16_t previous = 0xffffU;
    for (unsigned iter = 0U; iter < 4U; ++iter) {
        std::uint16_t bits = 0U;
        if (!encode_scale(target, bits) || bits == previous) break;
        previous = bits;
        const double s = scale_value(bits);
        const unsigned near = F::nearest(a, b, s);
        const int lx = F::level_x(near), ly = F::level_y(near);
        const unsigned norm = __reduce_add_sync(kFull, static_cast<unsigned>(lx * lx + ly * ly));
        const double term = a * lx + b * ly;
        double dot = 0.0;
        for (unsigned q = 0U; q < kWarp; ++q) dot += __shfl_sync(kFull, term, static_cast<int>(q));
        const double e = s * (s * norm - 2.0 * dot);
        if (e < error) {
            error = e;
            code = bits ? F::with_signs(near, u < 0.0F, v < 0.0F) : 0U;
            scale = bits;
        }
        target = dot / (norm * static_cast<double>(rp::kUnit));
    }
}

template <class F>
__device__ int quantize_warp(const float* x, unsigned lane, unsigned& code, std::uint16_t& scale) {
    double energy = 0.0, peak = 0.0;
    for (unsigned i = 0U; i < kGroup; ++i) {
        const double v = static_cast<double>(x[i]);
        if (!isfinite(v)) return kNonFinite;
        energy += v * v;
        peak = fmax(peak, fabs(v));
    }
    code = 0U;
    scale = 0U;
    if (energy == 0.0) return kOk;
    double error = CUDART_INF;
    const double rms = sqrt(energy / kGroup);
    refine_warp<F>(x, lane, rms * F::kSeedRms, code, scale, error);
    refine_warp<F>(x, lane, peak * F::kSeedPeak, code, scale, error);
    refine_warp<F>(x, lane, rms * (peak < 1.5 * rms ? F::kSeedFlat : F::kSeedTail), code, scale, error);
    return isfinite(error) ? kOk : kOverflow;
}

// ---------------------------------------------------------------------------------------------------------------------
// The exact descent of one group (pair_calib::detail::descend), one warp. Lane p holds pair p: its code and the
// residual r and gradient g = M r at the pair's two coefficients. m: the 64 x 64 metric at stride ld (symmetric).
// Scratch: four 64-entry FP64 arrays of this warp. Returns whether anything changed (the host's total < 0).

struct WarpScratch {
    float x[kGroup];
    double r[kGroup], g[kGroup], c[kGroup], mc[kGroup];
};

template <class F>
__device__ bool descend_warp(unsigned lane, unsigned& code, std::uint16_t& scale, double& rx, double& ry, double& gx, double& gy,
                             const double* m, std::size_t ld, bool refit, WarpScratch& w) {
    const unsigned ox = pair_x(lane), oy = ox + 4U;
    bool any = false;
    for (unsigned round = 0U; round < 4U; ++round) {
        bool changed = false;
        const double s = scale_value(scale);
        if (s > 0.0) {
            for (unsigned p = 0U; p < kPairs; ++p) {
                const unsigned ix = pair_x(p), iy = ix + 4U;
                const unsigned current = __shfl_sync(kFull, code, static_cast<int>(p));
                const double gpx = __shfl_sync(kFull, gx, static_cast<int>(p)), gpy = __shfl_sync(kFull, gy, static_cast<int>(p));
                const double lx = F::level_x(current), ly = F::level_y(current);
                const double mxx = m[ix * ld + ix], mxy = m[ix * ld + iy], myy = m[iy * ld + iy];
                double best = 0.0;
                unsigned chosen = kNone;
                for (unsigned c = lane; c < F::kPairCodes; c += kWarp) {
                    const double dx = s * (lx - static_cast<double>(F::level_x(c)));
                    const double dy = s * (ly - static_cast<double>(F::level_y(c)));
                    const double delta = 2.0 * (dx * gpx + dy * gpy) + (dx * dx) * mxx + 2.0 * (dx * dy) * mxy + (dy * dy) * myy;
                    if (delta < best) {
                        best = delta;
                        chosen = c;
                    }
                }
                // The least change; on ties the lowest code (the host's ascending scan keeps the first).
                for (unsigned offset = kWarp / 2U; offset != 0U; offset /= 2U) {
                    const double other = __shfl_xor_sync(kFull, best, static_cast<int>(offset));
                    const unsigned other_code = __shfl_xor_sync(kFull, chosen, static_cast<int>(offset));
                    if (other_code != kNone && (chosen == kNone || other < best || (other == best && other_code < chosen))) {
                        best = other;
                        chosen = other_code;
                    }
                }
                if (chosen == kNone) continue;
                const double dx = s * (lx - static_cast<double>(F::level_x(chosen)));
                const double dy = s * (ly - static_cast<double>(F::level_y(chosen)));
                if (lane == p) {
                    code = chosen;
                    rx += dx;
                    ry += dy;
                }
                // g += dx M[ix] then g += dy M[iy], element by element as the host's two axpy.
                gx += dx * m[ix * ld + ox];
                gy += dx * m[ix * ld + oy];
                gx += dy * m[iy * ld + ox];
                gy += dy * m[iy * ld + oy];
                changed = true;
            }
        }
        if (refit) {
            const double cx = F::level_x(code), cy = F::level_y(code);
            w.c[ox] = cx;
            w.c[oy] = cy;
            w.g[ox] = gx;
            w.g[oy] = gy;
            __syncwarp();
            double mcx = 0.0, mcy = 0.0;
            for (unsigned j = 0U; j < kGroup; ++j) {
                mcx += m[ox * ld + j] * w.c[j];
                mcy += m[oy * ld + j] * w.c[j];
            }
            w.mc[ox] = mcx;
            w.mc[oy] = mcy;
            __syncwarp();
            double cmc = 0.0, cg = 0.0;
            for (unsigned i = 0U; i < kGroup; ++i) {
                cmc += w.c[i] * w.mc[i];
                cg += w.c[i] * w.g[i];
            }
            __syncwarp();
            std::uint16_t bits = 0U;
            if (cmc > 0.0) {
                const double optimum = s + cg / cmc;
                if (optimum > 0.0 && encode_scale(optimum / static_cast<double>(rp::kUnit), bits) && bits != 0U && bits != scale) {
                    const double ds = s - scale_value(bits);
                    const double delta = 2.0 * ds * cg + (ds * ds) * cmc;
                    if (delta < 0.0) {
                        rx += ds * cx;
                        ry += ds * cy;
                        gx += ds * mcx;
                        gy += ds * mcy;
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

// ---------------------------------------------------------------------------------------------------------------------
// Kernels.

// The plain coder: one slab of `slab_rows` rows starting at row `first_row`, a multiple of the tile row span, written to
// the slab's own tiles; the codes of every group also go to codes / scales for group_error. A failing group lowers
// *failure to its (matrix group index << 2 | status).
template <class F>
__global__ void pack_slab(const float* source, unsigned slab_rows, unsigned first_row, unsigned rows, unsigned columns,
                          std::uint8_t* tiles, std::uint8_t* codes, std::uint16_t* scales, unsigned long long* failure) {
    const rp::Shape<F::kTileBytes> shape{rows, columns, 1U};
    const unsigned groups = shape.groups();
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= std::size_t{slab_rows} * groups) return;
    const auto row = static_cast<unsigned>(index / groups), g = static_cast<unsigned>(index % groups);
    const float* src = source + index * kGroup;

    float x[kGroup];
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) x[i] = src[i];
    signs(x);
    fwht64(x);
    Codes group{};
    if (const int s = quantize_rotated<F>(x, group); s != kOk) {
        const auto key = ((static_cast<unsigned long long>(first_row + row) * groups + g) << 2U) | static_cast<unsigned>(s);
        atomicMin(failure, key);
        // The group sums read the codes of every group: a failed one is zero (the whole result is refused).
#pragma unroll
        for (unsigned p = 0U; p < kPairs; ++p) codes[index * kPairs + p] = 0U;
        scales[index] = 0U;
        return;
    }

    const unsigned l = shape.lanes(), n = rp::kLanes / l;
    const std::size_t tile = std::size_t{row / n} * (groups / l) + g / l;
    const unsigned lane = (row % n) * l + g % l;
    std::uint8_t* t = tiles + tile * F::kTileBytes;
    F::store(t, lane, group);
    const unsigned fields[]{F::kMagic, rows, columns, 1U};
    const unsigned value = 2U * group.scale | ((fields[lane / 8U] >> (4U * (lane % 8U))) & 15U);
    t[F::kScaleOffset + 2U * lane] = static_cast<std::uint8_t>(value);
    t[F::kScaleOffset + 2U * lane + 1U] = static_cast<std::uint8_t>(value >> 8U);
#pragma unroll
    for (unsigned p = 0U; p < kPairs; ++p) codes[index * kPairs + p] = group.code[p];
    scales[index] = group.scale;
}

// View::unpack of every coded group (FP32 scale times level, inverse rotation) against its source:
// group_sums[2 * group] = (decoded - w)^2 and w^2 summed over the group's columns in order, FP64.
template <class F>
__global__ void group_error(const float* source, const std::uint8_t* codes, const std::uint16_t* scales, std::size_t count,
                            double* group_sums) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float s = half::decode(scales[index]) * rp::kUnit;
    float x[kGroup];
#pragma unroll
    for (unsigned p = 0U; p < kPairs; ++p) {
        const unsigned code = codes[index * kPairs + p];
        x[pair_x(p)] = s * static_cast<float>(F::level_x(code));
        x[pair_x(p) + 4U] = s * static_cast<float>(F::level_y(code));
    }
    fwht64(x);
    signs(x);
    const float* src = source + index * kGroup;
    double error = 0.0, energy = 0.0;
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) {
        const double w = static_cast<double>(src[i]);
        const double d = static_cast<double>(x[i]) - w;
        error += d * d;
        energy += w * w;
    }
    group_sums[2U * index] = error;
    group_sums[2U * index + 1U] = energy;
}

// Per row: the group sums in group order.
static __global__ void row_group_sums(const double* group_sums, unsigned rows, unsigned groups, double* row_error, double* row_energy) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    double error = 0.0, energy = 0.0;
    const double* sums = group_sums + std::size_t{2U} * row * groups;
    for (unsigned g = 0U; g < groups; ++g) {
        error += sums[2U * g];
        energy += sums[2U * g + 1U];
    }
    row_error[row] = error;
    row_energy[row] = energy;
}

// Source rows -> the pair basis in place (Body::rotate on every group); a non-finite weight or rotation is flagged.
static __global__ void rotate_groups(float* w, std::size_t count, int* status) {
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
    signs(x);
    fwht64(x);
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) {
        finite = finite && isfinite(x[i]);
        g[i] = x[i];
    }
    if (!finite) atomicMax(status, kNonFinite);
}

// Source rows -> rotated & block-64 permuted into solver order (group_order[g] -> g).
static __global__ void rotate_groups_ordered(const float* src, float* dst, unsigned groups, const std::uint32_t* group_order,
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
    signs(x);
    fwht64(x);
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) {
        finite = finite && isfinite(x[i]);
        out[i] = x[i];
    }
    if (!finite) atomicMax(status, kNonFinite);
}

// Solver order [row, g] -> original column order [row, group_order[g]].
static __global__ void unpermute_codes(const std::uint8_t* src_codes, const std::uint16_t* src_scales, std::uint8_t* dst_codes,
                                       std::uint16_t* dst_scales, unsigned groups, const std::uint32_t* group_order,
                                       std::size_t count) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const std::size_t row = index / groups;
    const unsigned g = static_cast<unsigned>(index % groups);
    const std::size_t dst_index = row * groups + group_order[g];
#pragma unroll
    for (unsigned p = 0U; p < kPairs; ++p) dst_codes[dst_index * kPairs + p] = src_codes[index * kPairs + p];
    dst_scales[dst_index] = src_scales[index];
}

// The plain code (P) of every rotated group.
template <class F>
__global__ void plain_codes(const float* w, std::size_t count, std::uint8_t* codes, std::uint16_t* scales, int* status) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float x[kGroup];
#pragma unroll
    for (unsigned i = 0U; i < kGroup; ++i) x[i] = w[index * kGroup + i];
    Codes group{};
    if (const int s = quantize_rotated<F>(x, group); s != kOk) atomicMax(status, s);
#pragma unroll
    for (unsigned p = 0U; p < kPairs; ++p) codes[index * kPairs + p] = group.code[p];
    scales[index] = group.scale;
}

static __global__ void widen(const float* w, std::size_t count, double* out) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index < count) out[index] = static_cast<double>(w[index]);
}

// e = w - s c of every coefficient (the host's residual()).
template <class F>
__global__ void residual(const float* w, const std::uint8_t* codes, const std::uint16_t* scales, std::size_t count, double* e) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const std::size_t group = index / kGroup;
    const unsigned i = static_cast<unsigned>(index % kGroup), within = i % 8U;
    const unsigned code = codes[group * kPairs + 4U * (i / 8U) + within % 4U];
    const double level = within < 4U ? F::level_x(code) : F::level_y(code);
    e[index] = static_cast<double>(w[index]) - scale_value(scales[group]) * level;
}

// out[r] = sum_j a[r][j] b[r][j] in ascending j.
static __global__ void row_dot(const double* a, const double* b, unsigned rows, unsigned k, double* out) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const double* x = a + std::size_t{row} * k;
    const double* y = b + std::size_t{row} * k;
    double acc = 0.0;
    for (unsigned j = 0U; j < k; ++j) acc += x[j] * y[j];
    out[row] = acc;
}

// C (rows x cols, ldc) = (Load ? C : 0) + A (rows x depth, lda) B (depth x cols, ldb); each output is one thread's
// accumulator over ascending depth, a separate multiply and add per term (--fmad=false). Skip: a zero A element adds
// nothing (the host's `if (block[i] != 0.0)`). row_flag (optional): a tile none of whose rows is flagged is left as it
// is. cols % 64 == 0, depth % 16 == 0.
inline constexpr unsigned kTileM = 64U, kTileN = 64U, kTileK = 16U, kGemmThreads = 256U;

template <bool Load, bool Skip>
__global__ void __launch_bounds__(kGemmThreads) gemm_ordered(const double* __restrict__ a, std::size_t lda, const double* __restrict__ b,
                                                             std::size_t ldb, double* __restrict__ c, std::size_t ldc, unsigned rows,
                                                             unsigned depth, const std::uint8_t* __restrict__ row_flag) {
    __shared__ double as[kTileK][kTileM + 1U];
    __shared__ double bs[kTileK][kTileN];
    const unsigned tx = threadIdx.x % 16U, ty = threadIdx.x / 16U;
    const unsigned row0 = blockIdx.y * kTileM, col0 = blockIdx.x * kTileN;
    if (row_flag) {
        const unsigned r = row0 + threadIdx.x;
        const int flagged = threadIdx.x < kTileM && r < rows && row_flag[r] != 0U;
        if (!__syncthreads_or(flagged)) return;
    }
    double acc[4][4];
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        const unsigned r = row0 + ty + 16U * i;
#pragma unroll
        for (unsigned j = 0U; j < 4U; ++j) acc[i][j] = Load && r < rows ? c[std::size_t{r} * ldc + col0 + tx + 16U * j] : 0.0;
    }
    for (unsigned k0 = 0U; k0 < depth; k0 += kTileK) {
#pragma unroll
        for (unsigned q = 0U; q < 4U; ++q) {
            const unsigned index = threadIdx.x + kGemmThreads * q, rr = index / kTileK, kk = index % kTileK, r = row0 + rr;
            as[kk][rr] = r < rows ? a[std::size_t{r} * lda + k0 + kk] : 0.0;
        }
#pragma unroll
        for (unsigned q = 0U; q < 4U; ++q) {
            const unsigned index = threadIdx.x + kGemmThreads * q, kk = index / kTileN, cc = index % kTileN;
            bs[kk][cc] = b[std::size_t{k0 + kk} * ldb + col0 + cc];
        }
        __syncthreads();
#pragma unroll
        for (unsigned kk = 0U; kk < kTileK; ++kk) {
            double av[4], bv[4];
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) av[i] = as[kk][ty + 16U * i];
#pragma unroll
            for (unsigned j = 0U; j < 4U; ++j) bv[j] = bs[kk][tx + 16U * j];
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i)
                if (!Skip || av[i] != 0.0)
#pragma unroll
                    for (unsigned j = 0U; j < 4U; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        const unsigned r = row0 + ty + 16U * i;
        if (r >= rows) continue;
#pragma unroll
        for (unsigned j = 0U; j < 4U; ++j) c[std::size_t{r} * ldc + col0 + tx + 16U * j] = acc[i][j];
    }
}

inline constexpr unsigned kWarpsPerBlock = 4U;

// Feedback (A) at group g of every row: weighted multi-scale seed under M_g (matching pair_calib::detail::seed_feedback_group
// bit for bit), descent under M_g, and unless g is the last group the fed-forward row -(r V_g) into ffneg (rows x 64).
template <class F>
__global__ void __launch_bounds__(kWarpsPerBlock* kWarp) feedback_group(const double* t, unsigned k, unsigned rows, unsigned g, unsigned groups,
                                                                       const std::uint8_t* plain_codes_in, const std::uint16_t* plain_scales,
                                                                       std::uint8_t* fed_codes, std::uint16_t* fed_scales, const double* mg,
                                                                       const double* vg, double* ffneg, bool refit, bool last) {
    __shared__ WarpScratch scratch[kWarpsPerBlock];
    const unsigned lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const unsigned row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= rows) return;
    WarpScratch& w = scratch[warp];
    const unsigned ox = pair_x(lane), oy = ox + 4U;
    const double* target = t + std::size_t{row} * k + std::size_t{g} * kGroup;
    const float x0 = static_cast<float>(target[lane]), x1 = static_cast<float>(target[lane + kWarp]);
    w.x[lane] = x0;
    w.x[lane + kWarp] = x1;
    const bool finite = __all_sync(kFull, isfinite(x0) && isfinite(x1));
    __syncwarp();
    const std::size_t group = std::size_t{row} * groups + g;
    const auto eval_cand = [&](unsigned cand_code, std::uint16_t cand_scale, double& crx, double& cry, double& cgx, double& cgy) {
        const double s = scale_value(cand_scale);
        crx = target[ox] - s * static_cast<double>(F::level_x(cand_code));
        cry = target[oy] - s * static_cast<double>(F::level_y(cand_code));
        w.r[ox] = crx;
        w.r[oy] = cry;
        __syncwarp();
        cgx = 0.0;
        cgy = 0.0;
        for (unsigned j = 0U; j < kGroup; ++j) {
            cgx += mg[ox * kGroup + j] * w.r[j];
            cgy += mg[oy * kGroup + j] * w.r[j];
        }
        w.g[ox] = cgx;
        w.g[oy] = cgy;
        __syncwarp();
        double loss = 0.0;
        for (unsigned i = 0U; i < kGroup; ++i) loss += w.r[i] * w.g[i];
        __syncwarp();
        return loss;
    };
    unsigned code = plain_codes_in[group * kPairs + lane];
    std::uint16_t scale = plain_scales[group];
    double rx = 0.0, ry = 0.0, gx = 0.0, gy = 0.0;
    double best_loss = eval_cand(code, scale, rx, ry, gx, gy);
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
        if (quantize_warp<F>(w.x, lane, euc_code, euc_scale) == kOk) {
            add_scale(euc_scale);
            double crx = 0.0, cry = 0.0, cgx = 0.0, cgy = 0.0;
            const double euc_loss = eval_cand(euc_code, euc_scale, crx, cry, cgx, cgy);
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
        double w_energy = 0.0, d_sum = 0.0;
        for (unsigned i = 0U; i < kGroup; ++i) {
            const double di = mg[i * kGroup + i];
            w_energy += di * (target[i] * target[i]);
            d_sum += di;
        }
        if (d_sum > 0.0 && w_energy > 0.0) {
            constexpr double kFactors[4] = {0.7071067811865476, 0.8408964152537145, 1.0, 1.1892071150027210};
            const double base = sqrt(w_energy / d_sum) * F::kSeedRms;
            for (unsigned fi = 0U; fi < 4U; ++fi) {
                std::uint16_t bits = 0U;
                if (encode_scale(base * kFactors[fi], bits)) add_scale(bits);
            }
        }
        const double tx = target[ox], ty = target[oy];
        const double mxx = mg[ox * kGroup + ox], mxy = mg[ox * kGroup + oy], myy = mg[oy * kGroup + oy];
        for (unsigned si = 0U; si < scale_count; ++si) {
            const std::uint16_t bits = scales[si];
            const double s = scale_value(bits);
            double best_q = CUDART_INF;
            unsigned cand_code = 0U;
            for (unsigned c = 0U; c < F::kPairCodes; ++c) {
                const double ex = tx - s * static_cast<double>(F::level_x(c));
                const double ey = ty - s * static_cast<double>(F::level_y(c));
                const double q = (ex * ex) * mxx + 2.0 * (ex * ey) * mxy + (ey * ey) * myy;
                if (q < best_q) {
                    best_q = q;
                    cand_code = c;
                }
            }
            double crx = 0.0, cry = 0.0, cgx = 0.0, cgy = 0.0;
            const double loss = eval_cand(cand_code, bits, crx, cry, cgx, cgy);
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
    (void)descend_warp<F>(lane, code, scale, rx, ry, gx, gy, mg, kGroup, refit, w);
    fed_codes[group * kPairs + lane] = static_cast<std::uint8_t>(code);
    if (lane == 0U) fed_scales[group] = scale;
    if (last) return;
    w.r[ox] = rx;
    w.r[oy] = ry;
    __syncwarp();
    // fed_forward[j] = sum_{i <= j} r[i] V[i][j] (V upper), stored negated: the update adds (-ff) U.
    for (unsigned half_index = 0U; half_index < 2U; ++half_index) {
        const unsigned j = half_index == 0U ? ox : oy;
        double acc = 0.0;
        for (unsigned i = 0U; i <= j; ++i) acc += w.r[i] * vg[i * kGroup + j];
        ffneg[std::size_t{row} * kGroup + j] = -acc;
    }
}

// Per row: the fed coding where its loss is the lower one (copying its e and H'e), the plain one otherwise.
static __global__ void choose_rows(unsigned rows, const double* loss_plain, const double* loss_fed, std::uint8_t* fed) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) fed[row] = loss_fed[row] < loss_plain[row] ? 1U : 0U;
}
static __global__ void copy_chosen(std::size_t count, unsigned k, const std::uint8_t* fed, const double* e1, const double* he1, double* e0,
                                   double* he0) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count || !fed[index / k]) return;
    e0[index] = e1[index];
    he0[index] = he1[index];
}
static __global__ void choose_codes(std::size_t count, unsigned groups, const std::uint8_t* fed, const std::uint8_t* fed_codes,
                                    const std::uint16_t* fed_scales, std::uint8_t* codes, std::uint16_t* scales) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;  // one per group
    if (index >= count || !fed[index / groups]) return;
    for (unsigned p = 0U; p < kPairs; ++p) codes[index * kPairs + p] = fed_codes[index * kPairs + p];
    scales[index] = fed_scales[index];
}

// Sweep (C) at group g of every active row: the descent under H'_gg from the row's e and H'e; an accepted change
// writes the new e of the group and the change of e (block, rows x 64; zero otherwise) for the H'e update.
template <class F>
__global__ void __launch_bounds__(kWarpsPerBlock* kWarp) sweep_group(double* e, const double* he, unsigned k, unsigned rows, unsigned g,
                                                                    unsigned groups, std::uint8_t* codes, std::uint16_t* scales, const double* h,
                                                                    bool refit, const std::uint8_t* active, std::uint8_t* sweep_changed,
                                                                    std::uint8_t* group_changed, double* block) {
    __shared__ WarpScratch scratch[kWarpsPerBlock];
    const unsigned lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const unsigned row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= rows) return;
    const unsigned ox = pair_x(lane), oy = ox + 4U;
    double* b = block + std::size_t{row} * kGroup;
    if (!active[row]) {
        b[ox] = 0.0;
        b[oy] = 0.0;
        if (lane == 0U) group_changed[row] = 0U;
        return;
    }
    double* er = e + std::size_t{row} * k + std::size_t{g} * kGroup;
    const double* her = he + std::size_t{row} * k + std::size_t{g} * kGroup;
    const double ex = er[ox], ey = er[oy];
    double rx = ex, ry = ey, gx = her[ox], gy = her[oy];
    const std::size_t group = std::size_t{row} * groups + g;
    unsigned code = codes[group * kPairs + lane];
    std::uint16_t scale = scales[group];
    const double* m = h + std::size_t{g} * kGroup * k + std::size_t{g} * kGroup;
    const bool changed = descend_warp<F>(lane, code, scale, rx, ry, gx, gy, m, k, refit, scratch[warp]);
    if (!changed) {
        b[ox] = 0.0;
        b[oy] = 0.0;
        if (lane == 0U) group_changed[row] = 0U;
        return;
    }
    b[ox] = rx - ex;
    b[oy] = ry - ey;
    er[ox] = rx;
    er[oy] = ry;
    codes[group * kPairs + lane] = static_cast<std::uint8_t>(code);
    if (lane == 0U) {
        scales[group] = scale;
        group_changed[row] = 1U;
        sweep_changed[row] = 1U;
    }
}

// After a sweep: a row that changed nothing stops (the host's `if (!changed) break`).
static __global__ void end_sweep(unsigned rows, std::uint8_t* active, std::uint8_t* sweep_changed, std::uint8_t* changed_any) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    active[row] = sweep_changed[row];
    changed_any[row] = static_cast<std::uint8_t>(changed_any[row] | sweep_changed[row]);
    sweep_changed[row] = 0U;
}

static __global__ void fill_bytes(std::uint8_t* p, unsigned count, std::uint8_t value) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) p[index] = value;
}

// ---------------------------------------------------------------------------------------------------------------------
// Host orchestration.

inline bool ok(cudaError_t status, const char* what, std::string& detail) {
    if (status == cudaSuccess) return true;
    detail = std::string(what) + ": " + cudaGetErrorString(status);
    return false;
}

inline unsigned blocks(std::size_t count, unsigned per_block) { return static_cast<unsigned>((count + per_block - 1U) / per_block); }

// A device allocation that grows to the largest request and is reused.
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

// Selects a device for a scope and restores the caller's.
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

// The plain coder of one matrix, slabs of whole tile rows ping-ponged on two streams (stream order makes slab i+2 wait
// for the downloads of slab i on the same buffers).
template <class F>
int run_plain(const device::PlainRequest& rq, device::PlainResult& out, std::string& detail) {
    const rp::Shape<F::kTileBytes> shape{rq.rows, rq.columns, 1U};
    DeviceScope scope;
    if (!scope.enter(rq.device, detail)) return kDeviceError;
    const unsigned groups = shape.groups(), l = shape.lanes(), n = rp::kLanes / l, rows = rq.rows;
    const std::size_t row_bytes = std::size_t{rq.columns} * sizeof(float);
    const std::size_t budget_rows = std::max<std::size_t>(rq.max_chunk_bytes / row_bytes / n, 1U) * n;
    const auto slab_rows = static_cast<unsigned>(std::min<std::size_t>(budget_rows, rows));
    const std::size_t slab_tile_bytes = std::size_t{slab_rows} / n * (groups / l) * F::kTileBytes;
    const std::size_t slab_source_bytes = std::size_t{slab_rows} * row_bytes;
    const std::size_t slab_sum_bytes = std::size_t{slab_rows} * groups * (2U * sizeof(double) + kPairs + sizeof(std::uint16_t));
    const unsigned buffers = slab_rows < rows ? 2U : 1U;

    struct Streams {
        cudaStream_t s[2]{};
        ~Streams() {
            for (auto stream : s)
                if (stream) (void)cudaStreamDestroy(stream);
        }
    } streams;
    Buffer source[2], tiles[2], sums[2], row_sums, failure;
    out.chunks = 0;
    out.peak_device_bytes =
        buffers * (slab_source_bytes + slab_tile_bytes + slab_sum_bytes) + 2U * rows * sizeof(double) + sizeof(unsigned long long);
    for (unsigned i = 0; i < buffers; ++i) {
        if (!ok(cudaStreamCreateWithFlags(&streams.s[i], cudaStreamNonBlocking), "cudaStreamCreate", detail) ||
            !source[i].reserve(slab_source_bytes, detail) || !tiles[i].reserve(slab_tile_bytes, detail) ||
            !sums[i].reserve(slab_sum_bytes, detail))
            return kDeviceError;
    }
    if (!row_sums.reserve(2U * rows * sizeof(double), detail) || !failure.reserve(sizeof(unsigned long long), detail) ||
        !ok(cudaMemset(failure.p, 0xff, sizeof(unsigned long long)), "cudaMemset(failure)", detail))
        return kDeviceError;
    double* row_error = row_sums.as<double>();
    double* row_energy = row_error + rows;

    constexpr unsigned kBlock = 128U;
    std::size_t tile_offset = 0;
    for (unsigned first = 0, i = 0; first < rows; first += slab_rows, ++i) {
        const unsigned b = i % buffers, count_rows = std::min(slab_rows, rows - first);
        const std::size_t source_bytes = std::size_t{count_rows} * row_bytes;
        const std::size_t tile_bytes = std::size_t{count_rows} / n * (groups / l) * F::kTileBytes;
        const std::size_t threads = std::size_t{count_rows} * groups;
        cudaStream_t stream = streams.s[b];
        if (!ok(cudaMemcpyAsync(source[b].p, rq.w + std::size_t{first} * rq.columns, source_bytes, cudaMemcpyHostToDevice, stream),
                "cudaMemcpyAsync(source)", detail))
            return kDeviceError;
        // sums[b]: the group sums, then the slab's codes and scales.
        auto* group_sums = sums[b].as<double>();
        auto* codes = reinterpret_cast<std::uint8_t*>(group_sums + 2U * threads);
        auto* scales = reinterpret_cast<std::uint16_t*>(codes + threads * kPairs);
        pack_slab<F><<<blocks(threads, kBlock), kBlock, 0, stream>>>(source[b].as<const float>(), count_rows, first, rows, rq.columns,
                                                                    tiles[b].as<std::uint8_t>(), codes, scales,
                                                                    failure.as<unsigned long long>());
        group_error<F><<<blocks(threads, kBlock), kBlock, 0, stream>>>(source[b].as<const float>(), codes, scales, threads, group_sums);
        row_group_sums<<<blocks(count_rows, kBlock), kBlock, 0, stream>>>(sums[b].as<const double>(), count_rows, groups,
                                                                         row_error + first, row_energy + first);
        if (!ok(cudaGetLastError(), "pack_slab launch", detail) ||
            !ok(cudaMemcpyAsync(out.payload + tile_offset, tiles[b].p, tile_bytes, cudaMemcpyDeviceToHost, stream),
                "cudaMemcpyAsync(tiles)", detail))
            return kDeviceError;
        tile_offset += tile_bytes;
        ++out.chunks;
    }
    for (unsigned i = 0; i < buffers; ++i)
        if (!ok(cudaStreamSynchronize(streams.s[i]), "pack_slab", detail)) return kDeviceError;
    unsigned long long first_failure = kNoFailure;
    if (!ok(cudaMemcpy(&first_failure, failure.p, sizeof(first_failure), cudaMemcpyDeviceToHost), "cudaMemcpy(failure)", detail))
        return kDeviceError;
    if (first_failure != kNoFailure) return static_cast<int>(first_failure & 3U);
    if (!ok(cudaMemcpy(out.row_error, row_error, rows * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(row sums)", detail) ||
        !ok(cudaMemcpy(out.row_energy, row_energy, rows * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy(row sums)", detail))
        return kDeviceError;
    return kOk;
}

}  // namespace strix::weight::rot_lut::cuda_pack::pair_device

namespace strix::weight::rot_lut::cuda_pack::device {

// The resident factor and the slab working set of the calibrated coder on one device.
struct CalibSession {
    int device = 0;
    cudaStream_t stream = nullptr;
    std::size_t k = 0;
    bool has_group_order = false;
    pair_device::Buffer h, u, v, m, group_order;
    pair_device::Buffer w_src, w, a0, b0, a1, b1, block, plain_codes, plain_scales, fed_codes, fed_scales, codes, scales, row_values, flags,
        status;
    ~CalibSession() {
        if (stream) (void)cudaStreamDestroy(stream);
    }
};

}  // namespace strix::weight::rot_lut::cuda_pack::device

namespace strix::weight::rot_lut::cuda_pack::pair_device {

// The calibrated row coder (pair_calib::code_rows) on the rows of one request, in slabs of rows that each run every
// stage: (P) plain codes; output energy and (P)'s loss; (A) feedback group by group with the fed-forward update of the
// later targets, its loss and the choice per row; (C) the sweeps group by group with the H'e update of the changes;
// the final residual of the rows the sweeps changed. The caller has selected the session's device.
template <class F>
int run_calib(device::CalibSession& st, const device::CalibRequest& rq, device::CalibResult& out, std::string& detail) {
    const std::size_t k = st.k, groups = k / kGroup;
    const unsigned n = rq.rows;
    const std::size_t per_row = (st.has_group_order ? 2U : 1U) * k * sizeof(float) + 4U * k * sizeof(double) + kGroup * sizeof(double) +
                                3U * groups * (kPairs + sizeof(std::uint16_t)) + 6U * sizeof(double) + 5U;
    const auto slab = static_cast<unsigned>(std::clamp<std::size_t>(rq.max_slab_bytes / per_row, 1U, n));
    const std::size_t cells = std::size_t{slab} * k, slab_groups = std::size_t{slab} * groups;
    if ((st.has_group_order && !st.w_src.reserve(cells * sizeof(float), detail)) || !st.w.reserve(cells * sizeof(float), detail) ||
        !st.a0.reserve(cells * sizeof(double), detail) ||
        !st.b0.reserve(cells * sizeof(double), detail) || !st.a1.reserve(cells * sizeof(double), detail) ||
        !st.b1.reserve(cells * sizeof(double), detail) || !st.block.reserve(std::size_t{slab} * kGroup * sizeof(double), detail) ||
        !st.plain_codes.reserve(slab_groups * kPairs, detail) || !st.plain_scales.reserve(slab_groups * 2U, detail) ||
        !st.fed_codes.reserve(slab_groups * kPairs, detail) || !st.fed_scales.reserve(slab_groups * 2U, detail) ||
        !st.codes.reserve(slab_groups * kPairs, detail) || !st.scales.reserve(slab_groups * 2U, detail) ||
        !st.row_values.reserve(std::size_t{slab} * 6U * sizeof(double), detail) || !st.flags.reserve(std::size_t{slab} * 5U, detail) ||
        !st.status.reserve(2U * sizeof(int), detail))
        return kDeviceError;
    out.slabs = 0;
    out.peak_device_bytes = st.h.bytes + st.u.bytes + st.v.bytes + st.m.bytes + st.group_order.bytes + st.w_src.bytes + st.w.bytes +
                            st.a0.bytes + st.b0.bytes + st.a1.bytes + st.b1.bytes + st.block.bytes + st.plain_codes.bytes +
                            st.plain_scales.bytes + st.fed_codes.bytes + st.fed_scales.bytes + st.codes.bytes + st.scales.bytes +
                            st.row_values.bytes + st.flags.bytes + st.status.bytes;

    cudaStream_t stream = st.stream;
    const auto* h = st.h.as<const double>();
    const auto* u = st.u.as<const double>();
    const auto* v = st.v.as<const double>();
    const auto* m = st.m.as<const double>();
    float* w = st.w.as<float>();
    double* a0 = st.a0.as<double>();
    double* b0 = st.b0.as<double>();
    double* a1 = st.a1.as<double>();
    double* b1 = st.b1.as<double>();
    double* block = st.block.as<double>();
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
    std::uint8_t* group_changed = fl + 3U * std::size_t{slab};
    std::uint8_t* changed_any = fl + 4U * std::size_t{slab};
    int* status = st.status.as<int>();
    const auto kk = static_cast<unsigned>(k), gg = static_cast<unsigned>(groups);

    constexpr unsigned kBlock = 128U, kRowBlock = 64U, kElementBlock = 256U;
    // C (ns x cols at stride k) = [C +] A B, B at stride k.
    const auto gemm = [&](auto kernel, const double* a, std::size_t lda, const double* b, double* c, unsigned rows, std::size_t cols,
                          unsigned depth, const std::uint8_t* flag) {
        const dim3 grid(static_cast<unsigned>(cols / kTileN), blocks(rows, kTileM));
        kernel<<<grid, kGemmThreads, 0, stream>>>(a, lda, b, k, c, k, rows, depth, flag);
    };
    const auto launched = [&](const char* what) { return ok(cudaGetLastError(), what, detail); };

    // pair_calib::code_rows refuses a non-finite rotated weight anywhere before it codes a group: after an overflow in
    // one slab, the later slabs are only rotated and checked, so a later non-finite weight still decides.
    int overflow = kOk;
    for (unsigned first = 0; first < n; first += slab) {
        const unsigned ns = std::min(slab, n - first);
        const std::size_t count = std::size_t{ns} * k, gcount = std::size_t{ns} * groups;
        if (!ok(cudaMemsetAsync(status, 0, 2U * sizeof(int), stream), "cudaMemsetAsync(status)", detail)) return kDeviceError;
        if (st.has_group_order) {
            if (!ok(cudaMemcpyAsync(st.w_src.p, rq.w + std::size_t{first} * k, count * sizeof(float), cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(rows)", detail))
                return kDeviceError;
            rotate_groups_ordered<<<blocks(gcount, kBlock), kBlock, 0, stream>>>(
                st.w_src.as<const float>(), w, gg, st.group_order.as<const std::uint32_t>(), gcount, status);
        } else {
            if (!ok(cudaMemcpyAsync(w, rq.w + std::size_t{first} * k, count * sizeof(float), cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(rows)", detail))
                return kDeviceError;
            rotate_groups<<<blocks(gcount, kBlock), kBlock, 0, stream>>>(w, gcount, status);
        }
        if (overflow != kOk) {
            int rotated_status = kOk;
            if (!launched("rotate stage") ||
                !ok(cudaMemcpyAsync(&rotated_status, status, sizeof(int), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync(status)",
                    detail) ||
                !ok(cudaStreamSynchronize(stream), "calibrated coder", detail))
                return kDeviceError;
            if (rotated_status != kOk) return rotated_status;
            continue;
        }
        plain_codes<F><<<blocks(gcount, kBlock), kBlock, 0, stream>>>(w, gcount, pc, ps, status + 1);
        // |w|^2 and w H' w^T of every row.
        widen<<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(w, count, a0);
        gemm(gemm_ordered<false, false>, a0, k, h, b0, ns, k, kk, nullptr);
        row_dot<<<blocks(ns, kRowBlock), kRowBlock, 0, stream>>>(a0, a0, ns, kk, weight_energy);
        row_dot<<<blocks(ns, kRowBlock), kRowBlock, 0, stream>>>(a0, b0, ns, kk, output_energy);
        // (P): e, H'e and the loss of the plain codes.
        residual<F><<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(w, pc, ps, count, a0);
        gemm(gemm_ordered<false, false>, a0, k, h, b0, ns, k, kk, nullptr);
        row_dot<<<blocks(ns, kRowBlock), kRowBlock, 0, stream>>>(a0, b0, ns, kk, loss_plain);
        if (!launched("plain stage")) return kDeviceError;
        if (!ok(cudaMemcpyAsync(cc, pc, gcount * kPairs, cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync(codes)", detail) ||
            !ok(cudaMemcpyAsync(cs, ps, gcount * 2U, cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync(scales)", detail))
            return kDeviceError;
        if (rq.feedback) {
            // (A): t starts at w; group g is coded against t_g, then t_F += (-(r V_g)) U_gF for the later groups.
            widen<<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(w, count, a1);
            for (std::size_t g = 0; g < groups; ++g) {
                const bool last = g + 1U == groups;
                feedback_group<F><<<blocks(ns, kWarpsPerBlock), kWarpsPerBlock * kWarp, 0, stream>>>(
                    a1, kk, ns, static_cast<unsigned>(g), gg, pc, ps, fc, fs, m + g * kGroup * kGroup, v + g * kGroup * kGroup, block,
                    rq.refit, last);
                if (last) break;
                const std::size_t next = (g + 1U) * kGroup;
                gemm(gemm_ordered<true, false>, block, kGroup, u + g * kGroup * k + next, a1 + next, ns, k - next, kGroup, nullptr);
            }
            residual<F><<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(w, fc, fs, count, a1);
            gemm(gemm_ordered<false, false>, a1, k, h, b1, ns, k, kk, nullptr);
            row_dot<<<blocks(ns, kRowBlock), kRowBlock, 0, stream>>>(a1, b1, ns, kk, loss_fed);
            choose_rows<<<blocks(ns, kRowBlock), kRowBlock, 0, stream>>>(ns, loss_plain, loss_fed, fed);
            copy_chosen<<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(count, kk, fed, a1, b1, a0, b0);
            choose_codes<<<blocks(gcount, kBlock), kBlock, 0, stream>>>(gcount, gg, fed, fc, fs, cc, cs);
            if (!launched("feedback stage")) return kDeviceError;
        }
        if (rq.sweeps != 0U) {
            // (C): every row starts active; a sweep that changes nothing in a row ends that row's sweeps.
            fill_bytes<<<blocks(ns, kBlock), kBlock, 0, stream>>>(active, ns, 1U);
            fill_bytes<<<blocks(ns, kBlock), kBlock, 0, stream>>>(sweep_changed, ns, 0U);
            fill_bytes<<<blocks(ns, kBlock), kBlock, 0, stream>>>(changed_any, ns, 0U);
            for (unsigned sweep = 0; sweep < rq.sweeps; ++sweep) {
                const bool last_sweep = sweep + 1U == rq.sweeps;
                for (std::size_t g = 0; g < groups; ++g) {
                    sweep_group<F><<<blocks(ns, kWarpsPerBlock), kWarpsPerBlock * kWarp, 0, stream>>>(
                        a0, b0, kk, ns, static_cast<unsigned>(g), gg, cc, cs, h, rq.refit, active, sweep_changed, group_changed, block);
                    if (!last_sweep) {
                        gemm(gemm_ordered<true, true>, block, kGroup, h + g * kGroup * k, b0, ns, k, kGroup, group_changed);
                    } else if (g + 1U < groups) {
                        const std::size_t next = (g + 1U) * kGroup;
                        gemm(gemm_ordered<true, true>, block, kGroup, h + g * kGroup * k + next, b0 + next, ns, k - next, kGroup,
                             group_changed);
                    }
                }
                end_sweep<<<blocks(ns, kBlock), kBlock, 0, stream>>>(ns, active, sweep_changed, changed_any);
            }
            // The stored codes' own e and H'e; a row no sweep changed keeps its H'e, which is that of its codes.
            residual<F><<<blocks(count, kElementBlock), kElementBlock, 0, stream>>>(w, cc, cs, count, a0);
            gemm(gemm_ordered<false, false>, a0, k, h, b0, ns, k, kk, changed_any);
            if (!launched("sweep stage")) return kDeviceError;
        }
        row_dot<<<blocks(ns, kRowBlock), kRowBlock, 0, stream>>>(a0, b0, ns, kk, output_error);
        row_dot<<<blocks(ns, kRowBlock), kRowBlock, 0, stream>>>(a0, a0, ns, kk, weight_error);
        const std::uint8_t* out_codes_dev = cc;
        const std::uint16_t* out_scales_dev = cs;
        if (st.has_group_order) {
            unpermute_codes<<<blocks(gcount, kBlock), kBlock, 0, stream>>>(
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
            !ok(cudaStreamSynchronize(stream), "calibrated coder", detail))
            return kDeviceError;
        ++out.slabs;
        // The host's order of refusals: a non-finite weight or rotation before any coding.
        if (codes_status[0] != kOk) return codes_status[0];
        if (codes_status[1] != kOk) overflow = codes_status[1];
    }
    return overflow;
}

}  // namespace strix::weight::rot_lut::cuda_pack::pair_device
