#pragma once
// Shared CUDA sm_120a ConvRot INT8 activation quantizer, INT8 IMMA GEMM, and BF16/FP16 MMA linear kernels.

#include "bf16_f16_cvt.cuh"
#include "ptx.cuh"
#include "strix/core/gated_residual.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda::core::convrot_imma_gemm {

using strix::cuda::core::ptx::cp_async16_zfill;
using strix::cuda::core::ptx::cp_async_commit;
using strix::cuda::core::ptx::cp_async_wait;
using strix::cuda::core::ptx::ldsm_x4;
using strix::cuda::core::ptx::mma_bf16;
using strix::cuda::core::ptx::mma_f16;
using strix::cuda::core::ptx::mma_s8_accumulate;
using strix::cuda::core::ptx::smem_addr;

// =================================================================================================
// 1. Exact ConvRot INT8 Activation Quantizer (bitwise match to src/h3/gemm/ref.hpp)
//    Port of src/h3/gemm/kernels.hpp using __shfl_xor_sync instead of AMD DPP.
// =================================================================================================

template <int Mask>
__device__ __forceinline__ int xor_lane_i32(int v) {
    const unsigned team_mask = (threadIdx.x & 16U) ? 0xffff0000U : 0x0000ffffU;
    return __shfl_xor_sync(team_mask, v, Mask, 16);
}

template <int Mask>
__device__ __forceinline__ std::int64_t xor_lane_i64(std::int64_t v) {
    const auto u = static_cast<std::uint64_t>(v);
    const int lo = xor_lane_i32<Mask>(static_cast<int>(u & 0xffffffffU));
    const int hi = xor_lane_i32<Mask>(static_cast<int>(u >> 32U));
    return static_cast<std::int64_t>((static_cast<std::uint64_t>(static_cast<std::uint32_t>(hi)) << 32U) |
                                     static_cast<std::uint32_t>(lo));
}

template <int Mask>
__device__ __forceinline__ void fold_stats(float& amax, int& count) {
    amax = fmaxf(amax, __int_as_float(xor_lane_i32<Mask>(__float_as_int(amax))));
    count += xor_lane_i32<Mask>(count);
}

template <int Step, class T>
__device__ __forceinline__ T cross4(T a) {
    const T p1 = sizeof(T) == 8 ? static_cast<T>(xor_lane_i64<Step>(static_cast<std::int64_t>(a)))
                                : static_cast<T>(xor_lane_i32<Step>(static_cast<int>(a)));
    const T p2 = sizeof(T) == 8 ? static_cast<T>(xor_lane_i64<2 * Step>(static_cast<std::int64_t>(a)))
                                : static_cast<T>(xor_lane_i32<2 * Step>(static_cast<int>(a)));
    const T p3 = sizeof(T) == 8 ? static_cast<T>(xor_lane_i64<3 * Step>(static_cast<std::int64_t>(a)))
                                : static_cast<T>(xor_lane_i32<3 * Step>(static_cast<int>(a)));
    const T s = (a + p1) + (p2 + p3);
    return s - 2 * p3;
}

template <class T>
__device__ __forceinline__ void in4(T* v, unsigned stride) {
#pragma unroll
    for (unsigned base = 0; base < 16U; ++base) {
        if ((base / stride) % 4U) continue;
        const T a0 = v[base], a1 = v[base + stride], a2 = v[base + 2U * stride], a3 = v[base + 3U * stride];
        const T s = (a0 + a1) + (a2 + a3);
        v[base] = s - 2 * a3;
        v[base + stride] = s - 2 * a2;
        v[base + 2U * stride] = s - 2 * a1;
        v[base + 3U * stride] = s - 2 * a0;
    }
}

struct DevBf16Parts {
    int ee;
    std::int64_t sig;
};

__device__ __forceinline__ DevBf16Parts dev_bf16_parts(std::uint16_t b) {
    const int sign = (b >> 15U) ? -1 : 1;
    const int exp = (b >> 7U) & 0xffU;
    const int frac = b & 0x7fU;
    if (exp == 0) {
        return frac == 0 ? DevBf16Parts{1, 0} : DevBf16Parts{1, sign * frac};
    }
    return DevBf16Parts{exp, sign * (128 + frac)};
}

__device__ __forceinline__ std::uint16_t dev_fixed_to_bf16(std::int64_t y, int e2) {
    if (y == 0) return 0;
    const std::uint16_t sign = y < 0 ? 0x8000U : 0U;
    std::uint64_t mag = y < 0 ? static_cast<std::uint64_t>(-y) : static_cast<std::uint64_t>(y);
    const int msb = 63 - __clzll(static_cast<long long>(mag));
    int be = e2 + msb + 127;
    if (be >= 255) return static_cast<std::uint16_t>(sign | 0x7f80U);
    if (be <= 0) {
        const int sh = msb - (7 + be - 1);
        if (sh > 63) return sign;
        if (sh <= 0) {
            const std::uint64_t m = mag << (-sh);
            return static_cast<std::uint16_t>(sign | (m & 0x7fU));
        }
        const std::uint64_t q = mag >> sh;
        const std::uint64_t rem = mag & ((std::uint64_t{1} << sh) - 1U);
        const std::uint64_t half = std::uint64_t{1} << (sh - 1);
        const std::uint64_t m = q + ((rem > half || (rem == half && (q & 1U))) ? 1U : 0U);
        return static_cast<std::uint16_t>(sign | m);
    }
    const int sh = msb - 7;
    std::uint64_t m;
    if (sh <= 0) {
        m = mag << (-sh);
    } else {
        const std::uint64_t q = mag >> sh;
        const std::uint64_t rem = mag & ((std::uint64_t{1} << sh) - 1U);
        const std::uint64_t half = std::uint64_t{1} << (sh - 1);
        m = q + ((rem > half || (rem == half && (q & 1U))) ? 1U : 0U);
    }
    if (m >= 256U) {
        m >>= 1U;
        ++be;
        if (be >= 255) return static_cast<std::uint16_t>(sign | 0x7f80U);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<unsigned>(be) << 7U) | (m & 0x7fU));
}

__device__ __forceinline__ std::uint16_t dev_fixed32_to_bf16(int y, int e2) {
    if (y == 0) return 0;
    const std::uint16_t sign = y < 0 ? 0x8000U : 0U;
    const std::uint32_t mag = y < 0 ? (0U - static_cast<std::uint32_t>(y)) : static_cast<std::uint32_t>(y);
    const int msb = 31 - __clz(mag);
    int be = e2 + msb + 127;
    if (be >= 255) return static_cast<std::uint16_t>(sign | 0x7f80U);
    if (be <= 0) {
        const int sh = msb - (7 + be - 1);
        if (sh > 31) return sign;
        if (sh <= 0) return static_cast<std::uint16_t>(sign | ((mag << (-sh)) & 0x7fU));
        const std::uint32_t q = mag >> sh;
        const std::uint32_t rem = mag & ((1U << sh) - 1U);
        const std::uint32_t half = 1U << (sh - 1);
        const std::uint32_t m = q + ((rem > half || (rem == half && (q & 1U))) ? 1U : 0U);
        return static_cast<std::uint16_t>(sign | m);
    }
    const int sh = msb - 7;
    std::uint32_t m;
    if (sh <= 0) {
        m = mag << (-sh);
    } else {
        const std::uint32_t q = mag >> sh;
        const std::uint32_t rem = mag & ((1U << sh) - 1U);
        const std::uint32_t half = 1U << (sh - 1);
        m = q + ((rem > half || (rem == half && (q & 1U))) ? 1U : 0U);
    }
    if (m >= 256U) {
        m >>= 1U;
        ++be;
        if (be >= 255) return static_cast<std::uint16_t>(sign | 0x7f80U);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<unsigned>(be) << 7U) | (m & 0x7fU));
}

constexpr int kFixShift = 47;
constexpr int kNarrowShift = 15, kNarrowSpan = 15;

template <unsigned Iters>
__global__ __launch_bounds__(512) void convrot_quantize_kernel(
    const std::uint16_t* __restrict__ x, std::uint64_t x_ld,
    std::uint32_t k, std::int8_t* __restrict__ q,
    float* __restrict__ scale, unsigned* __restrict__ flushed) {
    __shared__ uint2 red[32];
    const unsigned t = threadIdx.x, lane = t & 31U, l = t & 15U, team = t >> 4U, teams = blockDim.x >> 4U;
    const std::uint32_t row = blockIdx.x, groups = k / 256U;
    const std::uint16_t* xr = x + static_cast<std::uint64_t>(row) * x_ld;

    std::uint16_t out[Iters][16];
    float amax = 0.0F;
    unsigned nflush = 0;

#pragma unroll
    for (unsigned it = 0; it < Iters; ++it) {
        const std::uint32_t g = team + teams * it;
        if (g >= groups) {
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) out[it][j] = 0;
            continue;
        }
        const uint4 w0 = *reinterpret_cast<const uint4*>(xr + 256U * g + 16U * l);
        const uint4 w1 = *reinterpret_cast<const uint4*>(xr + 256U * g + 16U * l + 8U);
        std::uint16_t in[16];
        in[0] = w0.x & 0xffffU; in[1] = w0.x >> 16U;
        in[2] = w0.y & 0xffffU; in[3] = w0.y >> 16U;
        in[4] = w0.z & 0xffffU; in[5] = w0.z >> 16U;
        in[6] = w0.w & 0xffffU; in[7] = w0.w >> 16U;
        in[8] = w1.x & 0xffffU; in[9] = w1.x >> 16U;
        in[10] = w1.y & 0xffffU; in[11] = w1.y >> 16U;
        in[12] = w1.z & 0xffffU; in[13] = w1.z >> 16U;
        in[14] = w1.w & 0xffffU; in[15] = w1.w >> 16U;

        int emax = 1, emin = 1000;
#pragma unroll
        for (unsigned j = 0; j < 16U; ++j) {
            if (in[j] & 0x7fffU) {
                const int e = dev_bf16_parts(in[j]).ee;
                emax = max(emax, e);
                emin = min(emin, e);
            }
        }
        emax = max(emax, xor_lane_i32<1>(emax));
        emax = max(emax, xor_lane_i32<2>(emax));
        emax = max(emax, xor_lane_i32<4>(emax));
        emax = max(emax, xor_lane_i32<8>(emax));
        emin = min(emin, xor_lane_i32<1>(emin));
        emin = min(emin, xor_lane_i32<2>(emin));
        emin = min(emin, xor_lane_i32<4>(emin));
        emin = min(emin, xor_lane_i32<8>(emin));
        const bool narrow = (emax - emin <= kNarrowSpan);

        bool fl = false;
        if (narrow) {
            int v[16];
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) {
                const DevBf16Parts p = dev_bf16_parts(in[j]);
                v[j] = static_cast<int>(p.sig) * (1 << (p.sig ? p.ee - emax + kNarrowShift : 0));
            }
            in4(v, 1U);
            in4(v, 4U);
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) v[j] = cross4<1>(v[j]);
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) v[j] = cross4<4>(v[j]);
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j)
                out[it][j] = dev_fixed32_to_bf16(v[j], emax - kNarrowShift - 138);
        } else {
            std::int64_t v[16];
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) {
                const DevBf16Parts p = dev_bf16_parts(in[j]);
                const int sh = p.ee - emax + kFixShift;
                fl |= (sh < 0 && p.sig != 0);
                v[j] = sh < 0 ? 0 : p.sig * (std::int64_t{1} << sh);
            }
            in4(v, 1U);
            in4(v, 4U);
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) v[j] = cross4<1>(v[j]);
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j) v[j] = cross4<4>(v[j]);
#pragma unroll
            for (unsigned j = 0; j < 16U; ++j)
                out[it][j] = dev_fixed_to_bf16(v[j], emax - kFixShift - 138);
        }
#pragma unroll
        for (unsigned j = 0; j < 16U; ++j)
            amax = fmaxf(amax, dev_bf16_to_f32(static_cast<std::uint16_t>(out[it][j] & 0x7fffU)));
        int any = static_cast<int>(fl);
        any |= xor_lane_i32<1>(any);
        any |= xor_lane_i32<2>(any);
        any |= xor_lane_i32<4>(any);
        any |= xor_lane_i32<8>(any);
        if (any && l == 0U) ++nflush;
    }

    const unsigned team_mask = (t & 16U) ? 0xffff0000U : 0x0000ffffU;
#pragma unroll
    for (int mask = 8; mask; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(team_mask, amax, mask, 16));
    if ((t & ~31U) + 16U < blockDim.x) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 16, 32));
        nflush += __shfl_xor_sync(0xffffffffU, nflush, 16, 32);
    }
    if (lane == 0U) red[t >> 5U] = make_uint2(__float_as_uint(amax), nflush);
    __syncthreads();

    const unsigned waves = (blockDim.x + 31U) >> 5U;
    const uint2 first = l < waves ? red[l] : make_uint2(0U, 0U);
    const uint2 second = (l + 16U) < waves ? red[l + 16U] : make_uint2(0U, 0U);
    amax = fmaxf(__uint_as_float(first.x), __uint_as_float(second.x));
    int count = static_cast<int>(first.y + second.y);
    fold_stats<1>(amax, count);
    fold_stats<2>(amax, count);
    fold_stats<4>(amax, count);
    fold_stats<8>(amax, count);

    if (flushed && t == 0U && count) atomicAdd(flushed, static_cast<unsigned>(count));
    float s = __fdiv_rn(amax, 127.0F);
    if (!(s >= 1e-30F)) s = 1e-30F;
    float sb = dev_bf16_to_f32(dev_f32_to_bf16_rne(s));
    if (sb == 0.0F) sb = 0x1p-126F;
    if (t == 0U) scale[row] = s;
    const float inv_sb = __fdiv_rn(1.0F, sb);

#pragma unroll
    for (unsigned it = 0; it < Iters; ++it) {
        const std::uint32_t g = team + teams * it;
        if (g >= groups) continue;
        unsigned word[4] = {0U, 0U, 0U, 0U};
#pragma unroll
        for (unsigned j = 0; j < 16U; ++j) {
            const float tq = dev_bf16_to_f32(dev_f32_to_bf16_rne(dev_bf16_to_f32(out[it][j]) * inv_sb));
            const float r = fminf(127.0F, fmaxf(-128.0F, rintf(tq)));
            word[j >> 2U] |= (static_cast<unsigned>(static_cast<int>(r)) & 0xffU) << (8U * (j & 3U));
        }
        *reinterpret_cast<uint4*>(q + static_cast<std::uint64_t>(row) * k + 256U * g + 16U * l) =
            make_uint4(word[0], word[1], word[2], word[3]);
    }
}

// =================================================================================================
// 2. Blackwell sm_120a INT8 IMMA GEMM (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
//    Exact int32 accumulation across full K, exact row*ch scale epilogue, optional fused SwiGLU.
//    Tile 0: BM=128, BN=128, BK=64, 256 threads (2M x 4N), scalar B loads, 2 barriers/stage.
//    Tile 1: BM=128, BN=128, BK=64, 256 threads (2M x 4N), ldsm_x4 B loads, 2 barriers/stage (overlapped cp_async_wait<1>).
//    Tile 2: BM=256, BN=128, BK=64, 512 threads (4M x 4N), ldsm_x4 B loads, 2 barriers/stage (overlapped cp_async_wait<1>), 60 KB dyn smem.
// =================================================================================================

constexpr int kBM = 128, kBN = 128, kBK = 64, kThreads = 256;
constexpr int kBM2 = 256, kBN2 = 128, kThreads2 = 512;
constexpr int kStrideB = 80;  // 64 + 16 bytes padding (16-byte aligned, conflict-free)
constexpr int kStageBytesA = kBM * kStrideB;
constexpr int kStageBytesB = kBN * kStrideB;
constexpr int kStageBytes = kStageBytesA + kStageBytesB;
constexpr int kStageBytes2 = (kBM2 + kBN2) * kStrideB;
constexpr int kDynSmemBytes2 = 2 * kStageBytes2;

template <bool FuseSwiGLU, int BM, int BN, int Threads, bool UseLdsmB, bool SingleBarrier, bool DynamicSmem>
__global__ __launch_bounds__(Threads) void int8_imma_gemm_tile_kernel(
    const std::int8_t* __restrict__ Q, const float* __restrict__ row_scale,
    const std::int8_t* __restrict__ W, const float* __restrict__ ch_scale,
    std::uint32_t M, std::uint32_t N, std::uint32_t K,
    std::uint16_t* __restrict__ Y, const std::uint16_t* __restrict__ silu_table,
    std::uint32_t raster_m) {
    static_assert((BM == 128 && Threads == 256) || (BM == 256 && Threads == 512));
    static_assert(BN == 128);
    constexpr int kStageA = BM * kStrideB;
    constexpr int kStageB = BN * kStrideB;
    constexpr int kStage = kStageA + kStageB;

    unsigned char* smem = nullptr;
    if constexpr (DynamicSmem) {
        extern __shared__ __align__(16) unsigned char dyn_smem[];
        smem = dyn_smem;
    } else {
        __shared__ __align__(16) unsigned char static_smem[2 * kStage];
        smem = static_smem;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    constexpr int kWarpMCount = BM / 64;  // 2 for BM=128, 4 for BM=256
    const int wm = warp & (kWarpMCount - 1);
    const int wn = warp / kWarpMCount;    // 0..3 -> 32 cols each

    const std::uint32_t m_tiles = (M + BM - 1U) / BM;
    const std::uint32_t n_tiles = (N + BN - 1U) / BN;
    const std::uint32_t rm = min((raster_m == 0U) ? 8U : raster_m, max(m_tiles, 1U));
    const std::uint32_t bid = blockIdx.x;
    const std::uint32_t group_tiles = rm * n_tiles;
    const std::uint32_t group_id = bid / group_tiles;
    const std::uint32_t in_group = bid % group_tiles;
    const std::uint32_t first_m = group_id * rm;
    const std::uint32_t group_m = min(m_tiles - first_m, rm);
    const std::uint32_t m_tile = first_m + (in_group % group_m);
    const std::uint32_t n_tile = in_group / group_m;
    const std::uint32_t m0 = m_tile * BM;
    const std::uint32_t n0 = n_tile * BN;
    const std::uint32_t stages = (K + kBK - 1U) / kBK;

    // 4 x m16, 4 x n8 -> 64 int32 accumulators per thread
    std::int32_t acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0;

    // A: BM x 64B = BM*4 uint4; Threads copies 2 uint4 each (128x4=512=256*2, 256x4=1024=512*2).
    // B: BN x 64B = 512 uint4; 256 threads => 2 uint4 each, 512 threads => 1 uint4 each.
    constexpr int kItersA = (BM * 4) / Threads;
    constexpr int kItersB = (BN * 4) / Threads;
    auto load_stage = [&](std::uint32_t s, int buf) {
        unsigned char* base = smem + buf * kStage;
        unsigned char* sA = base;
        unsigned char* sB = base + kStageA;
        const std::uint32_t k0 = s * kBK;
#pragma unroll
        for (int it = 0; it < kItersA; ++it) {
            const int idx = tid + it * Threads;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            const std::uint32_t gm = m0 + r;
            const std::uint32_t gk = k0 + c;
            const bool validA = (gm < M) && (gk < K);
            cp_async16_zfill(smem_addr(sA + r * kStrideB + c),
                             validA ? (Q + static_cast<std::uint64_t>(gm) * K + gk) : Q, validA);
        }
#pragma unroll
        for (int it = 0; it < kItersB; ++it) {
            const int idx = tid + it * Threads;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            const std::uint32_t gn = n0 + r;
            const std::uint32_t gk = k0 + c;
            const bool validB = (gn < N) && (gk < K);
            cp_async16_zfill(smem_addr(sB + r * kStrideB + c),
                             validB ? (W + static_cast<std::uint64_t>(gn) * K + gk) : W, validB);
        }
        cp_async_commit();
    };

    auto compute_stage = [&](int cur) {
        const unsigned char* sA = smem + cur * kStage;
        const unsigned char* sB = sA + kStageA;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {  // 2 x k32 per stage
            const int k_off = ks * 32;
            std::uint32_t a[4][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row_base = wm * 64 + mi * 16;
                const unsigned char* p = sA + (row_base + (lane & 7) + 8 * ((lane >> 3) & 1)) * kStrideB +
                                         k_off + 16 * (lane >> 4);
                unsigned r[4];
                ldsm_x4(r, p);
                a[mi][0] = r[0]; a[mi][1] = r[1]; a[mi][2] = r[2]; a[mi][3] = r[3];
            }
            if constexpr (UseLdsmB) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int b_row = wn * 32 + (np * 2 + (lane >> 4)) * 8 + (lane & 7);
                    const int b_col = k_off + 16 * ((lane >> 3) & 1);
                    unsigned b[4];
                    ldsm_x4(b, sB + b_row * kStrideB + b_col);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        mma_s8_accumulate(a[mi], b[0], b[1], acc[mi][np * 2]);
                        mma_s8_accumulate(a[mi], b[2], b[3], acc[mi][np * 2 + 1]);
                    }
                }
            } else {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int col = wn * 32 + ni * 8 + gid;
                    const unsigned char* bp = sB + col * kStrideB + k_off + tig * 4;
                    const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(bp);
                    const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(bp + 16);
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        mma_s8_accumulate(a[mi], b0, b1, acc[mi][ni]);
                    }
                }
            }
        }
    };

    if (stages > 0) load_stage(0, 0);
    if constexpr (SingleBarrier) {
        for (std::uint32_t s = 0; s < stages; ++s) {
            const int cur = static_cast<int>(s & 1U);
            cp_async_wait<0>();
            __syncthreads();
            if (s + 1U < stages) load_stage(s + 1U, cur ^ 1);
            compute_stage(cur);
        }
    } else {
        for (std::uint32_t s = 0; s < stages; ++s) {
            const int cur = static_cast<int>(s & 1U);
            if (s + 1U < stages) load_stage(s + 1U, cur ^ 1);
            if (s + 1U < stages) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();
            compute_stage(cur);
            __syncthreads();
        }
    }

    // Epilogue: exact float(acc) * (row_scale * ch_scale) -> bf16
    if constexpr (!FuseSwiGLU) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const std::uint32_t r0 = m0 + wm * 64 + mi * 16 + gid;
            const std::uint32_t r1 = r0 + 8;
            const float rs0 = r0 < M ? row_scale[r0] : 0.0F;
            const float rs1 = r1 < M ? row_scale[r1] : 0.0F;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const std::uint32_t c0 = n0 + wn * 32 + ni * 8 + tig * 2;
                const std::uint32_t c1 = c0 + 1;
                if (c0 < N) {
                    const float cs0 = ch_scale[c0];
                    if (r0 < M) Y[static_cast<std::uint64_t>(r0) * N + c0] =
                        dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ni][0]) * (rs0 * cs0));
                    if (r1 < M) Y[static_cast<std::uint64_t>(r1) * N + c0] =
                        dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ni][2]) * (rs1 * cs0));
                }
                if (c1 < N) {
                    const float cs1 = ch_scale[c1];
                    if (r0 < M) Y[static_cast<std::uint64_t>(r0) * N + c1] =
                        dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ni][1]) * (rs0 * cs1));
                    if (r1 < M) Y[static_cast<std::uint64_t>(r1) * N + c1] =
                        dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ni][3]) * (rs1 * cs1));
                }
            }
        }
    } else {
        // Fused SwiGLU epilogue: within each 32-col warp tile,
        // ni=0 (8 cols) is gate for cols [0..7], ni=1 (8 cols) is up for cols [0..7];
        // ni=2 (8 cols) is gate for cols [8..15], ni=3 (8 cols) is up for cols [8..15].
        // (Matches swiglu_permute() layout for 16-col-pair interleaved weights!)
        const std::uint32_t out_n = N / 2U;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const std::uint32_t r0 = m0 + wm * 64 + mi * 16 + gid;
            const std::uint32_t r1 = r0 + 8;
            const float rs0 = r0 < M ? row_scale[r0] : 0.0F;
            const float rs1 = r1 < M ? row_scale[r1] : 0.0F;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int ng = pair * 2;
                const int nu = pair * 2 + 1;
                const std::uint32_t cg0 = n0 + wn * 32 + ng * 8 + tig * 2;
                const std::uint32_t cg1 = cg0 + 1;
                const std::uint32_t cu0 = n0 + wn * 32 + nu * 8 + tig * 2;
                const std::uint32_t cu1 = cu0 + 1;
                const std::uint32_t oc0 = (n0 / 2U) + wn * 16 + pair * 8 + tig * 2;
                const std::uint32_t oc1 = oc0 + 1;
                if (oc0 < out_n) {
                    const float csg0 = ch_scale[cg0], csu0 = ch_scale[cu0];
                    if (r0 < M) {
                        const std::uint16_t g = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ng][0]) * (rs0 * csg0));
                        const std::uint16_t u = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][nu][0]) * (rs0 * csu0));
                        const float sg = dev_bf16_to_f32(silu_table[g]);
                        Y[static_cast<std::uint64_t>(r0) * out_n + oc0] = dev_f32_to_bf16_rne(sg * dev_bf16_to_f32(u));
                    }
                    if (r1 < M) {
                        const std::uint16_t g = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ng][2]) * (rs1 * csg0));
                        const std::uint16_t u = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][nu][2]) * (rs1 * csu0));
                        const float sg = dev_bf16_to_f32(silu_table[g]);
                        Y[static_cast<std::uint64_t>(r1) * out_n + oc0] = dev_f32_to_bf16_rne(sg * dev_bf16_to_f32(u));
                    }
                }
                if (oc1 < out_n) {
                    const float csg1 = ch_scale[cg1], csu1 = ch_scale[cu1];
                    if (r0 < M) {
                        const std::uint16_t g = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ng][1]) * (rs0 * csg1));
                        const std::uint16_t u = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][nu][1]) * (rs0 * csu1));
                        const float sg = dev_bf16_to_f32(silu_table[g]);
                        Y[static_cast<std::uint64_t>(r0) * out_n + oc1] = dev_f32_to_bf16_rne(sg * dev_bf16_to_f32(u));
                    }
                    if (r1 < M) {
                        const std::uint16_t g = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ng][3]) * (rs1 * csg1));
                        const std::uint16_t u = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][nu][3]) * (rs1 * csu1));
                        const float sg = dev_bf16_to_f32(silu_table[g]);
                        Y[static_cast<std::uint64_t>(r1) * out_n + oc1] = dev_f32_to_bf16_rne(sg * dev_bf16_to_f32(u));
                    }
                }
            }
        }
    }
}

template <bool FuseSwiGLU, bool FuseResidual = false>
__global__ __launch_bounds__(kThreads) void int8_imma_gemm_kernel(
    const std::int8_t* __restrict__ Q, const float* __restrict__ row_scale,
    const std::int8_t* __restrict__ W, const float* __restrict__ ch_scale,
    std::uint32_t M, std::uint32_t N, std::uint32_t K,
    std::uint16_t* __restrict__ Y, const std::uint16_t* __restrict__ silu_table,
    std::uint32_t raster_m = 8U, strix::core::GatedResidual residual = {}) {
    static_assert(!(FuseSwiGLU && FuseResidual));
    __shared__ __align__(16) unsigned char smem[2 * kStageBytes];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wm = warp & 1;   // 0..1 -> 64 rows each
    const int wn = warp >> 1;  // 0..3 -> 32 cols each

    const std::uint32_t m_tiles = (M + kBM - 1U) / kBM;
    const std::uint32_t n_tiles = (N + kBN - 1U) / kBN;
    const std::uint32_t rm = min((raster_m == 0U) ? 8U : raster_m, max(m_tiles, 1U));
    const std::uint32_t bid = blockIdx.x;
    const std::uint32_t group_tiles = rm * n_tiles;
    const std::uint32_t group_id = bid / group_tiles;
    const std::uint32_t in_group = bid % group_tiles;
    const std::uint32_t first_m = group_id * rm;
    const std::uint32_t group_m = min(m_tiles - first_m, rm);
    const std::uint32_t m_tile = first_m + (in_group % group_m);
    const std::uint32_t n_tile = in_group / group_m;
    const std::uint32_t m0 = m_tile * kBM;
    const std::uint32_t n0 = n_tile * kBN;
    const std::uint32_t stages = (K + kBK - 1U) / kBK;

    // 4 x m16, 4 x n8 -> 64 int32 accumulators per thread
    std::int32_t acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0;

    auto load_stage = [&](std::uint32_t s, int buf) {
        unsigned char* base = smem + buf * kStageBytes;
        unsigned char* sA = base;
        unsigned char* sB = base + kStageBytesA;
        const std::uint32_t k0 = s * kBK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * kThreads;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            const std::uint32_t gm = m0 + r;
            const std::uint32_t gn = n0 + r;
            const std::uint32_t gk = k0 + c;
            const bool validA = (gm < M) && (gk < K);
            const bool validB = (gn < N) && (gk < K);
            cp_async16_zfill(smem_addr(sA + r * kStrideB + c),
                             validA ? (Q + static_cast<std::uint64_t>(gm) * K + gk) : Q, validA);
            cp_async16_zfill(smem_addr(sB + r * kStrideB + c),
                             validB ? (W + static_cast<std::uint64_t>(gn) * K + gk) : W, validB);
        }
        cp_async_commit();
    };

    if (stages > 0) load_stage(0, 0);
    for (std::uint32_t s = 0; s < stages; ++s) {
        const int cur = static_cast<int>(s & 1U);
        if (s + 1U < stages) load_stage(s + 1U, cur ^ 1);
        if (s + 1U < stages) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        const unsigned char* sA = smem + cur * kStageBytes;
        const unsigned char* sB = sA + kStageBytesA;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 32;
            std::uint32_t a[4][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row_base = wm * 64 + mi * 16;
                const unsigned char* p = sA + (row_base + (lane & 7) + 8 * ((lane >> 3) & 1)) * kStrideB +
                                         k_off + 16 * (lane >> 4);
                unsigned r[4];
                ldsm_x4(r, p);
                a[mi][0] = r[0]; a[mi][1] = r[1]; a[mi][2] = r[2]; a[mi][3] = r[3];
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = wn * 32 + ni * 8 + gid;
                const unsigned char* bp = sB + col * kStrideB + k_off + tig * 4;
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(bp);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(bp + 16);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_s8_accumulate(a[mi], b0, b1, acc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (!FuseSwiGLU) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const std::uint32_t r0 = m0 + wm * 64 + mi * 16 + gid;
            const std::uint32_t r1 = r0 + 8;
            const float rs0 = r0 < M ? row_scale[r0] : 0.0F;
            const float rs1 = r1 < M ? row_scale[r1] : 0.0F;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const std::uint32_t c0 = n0 + wn * 32 + ni * 8 + tig * 2;
                const std::uint32_t c1 = c0 + 1;
                if (c0 < N) {
                    const float cs0 = ch_scale[c0];
                    if (r0 < M) residual.store<FuseResidual>(Y[static_cast<std::uint64_t>(r0) * N + c0],
                        dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ni][0]) * (rs0 * cs0)), r0, c0, N);
                    if (r1 < M) residual.store<FuseResidual>(Y[static_cast<std::uint64_t>(r1) * N + c0],
                        dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ni][2]) * (rs1 * cs0)), r1, c0, N);
                }
                if (c1 < N) {
                    const float cs1 = ch_scale[c1];
                    if (r0 < M) residual.store<FuseResidual>(Y[static_cast<std::uint64_t>(r0) * N + c1],
                        dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ni][1]) * (rs0 * cs1)), r0, c1, N);
                    if (r1 < M) residual.store<FuseResidual>(Y[static_cast<std::uint64_t>(r1) * N + c1],
                        dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ni][3]) * (rs1 * cs1)), r1, c1, N);
                }
            }
        }
    } else {
        const std::uint32_t out_n = N / 2U;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const std::uint32_t r0 = m0 + wm * 64 + mi * 16 + gid;
            const std::uint32_t r1 = r0 + 8;
            const float rs0 = r0 < M ? row_scale[r0] : 0.0F;
            const float rs1 = r1 < M ? row_scale[r1] : 0.0F;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int ng = pair * 2;
                const int nu = pair * 2 + 1;
                const std::uint32_t cg0 = n0 + wn * 32 + ng * 8 + tig * 2;
                const std::uint32_t cg1 = cg0 + 1;
                const std::uint32_t cu0 = n0 + wn * 32 + nu * 8 + tig * 2;
                const std::uint32_t cu1 = cu0 + 1;
                const std::uint32_t oc0 = (n0 / 2U) + wn * 16 + pair * 8 + tig * 2;
                const std::uint32_t oc1 = oc0 + 1;
                if (oc0 < out_n) {
                    const float csg0 = ch_scale[cg0], csu0 = ch_scale[cu0];
                    if (r0 < M) {
                        const std::uint16_t g = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ng][0]) * (rs0 * csg0));
                        const std::uint16_t u = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][nu][0]) * (rs0 * csu0));
                        const float sg = dev_bf16_to_f32(silu_table[g]);
                        Y[static_cast<std::uint64_t>(r0) * out_n + oc0] = dev_f32_to_bf16_rne(sg * dev_bf16_to_f32(u));
                    }
                    if (r1 < M) {
                        const std::uint16_t g = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ng][2]) * (rs1 * csg0));
                        const std::uint16_t u = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][nu][2]) * (rs1 * csu0));
                        const float sg = dev_bf16_to_f32(silu_table[g]);
                        Y[static_cast<std::uint64_t>(r1) * out_n + oc0] = dev_f32_to_bf16_rne(sg * dev_bf16_to_f32(u));
                    }
                }
                if (oc1 < out_n) {
                    const float csg1 = ch_scale[cg1], csu1 = ch_scale[cu1];
                    if (r0 < M) {
                        const std::uint16_t g = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ng][1]) * (rs0 * csg1));
                        const std::uint16_t u = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][nu][1]) * (rs0 * csu1));
                        const float sg = dev_bf16_to_f32(silu_table[g]);
                        Y[static_cast<std::uint64_t>(r0) * out_n + oc1] = dev_f32_to_bf16_rne(sg * dev_bf16_to_f32(u));
                    }
                    if (r1 < M) {
                        const std::uint16_t g = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][ng][3]) * (rs1 * csg1));
                        const std::uint16_t u = dev_f32_to_bf16_rne(static_cast<float>(acc[mi][nu][3]) * (rs1 * csu1));
                        const float sg = dev_bf16_to_f32(silu_table[g]);
                        Y[static_cast<std::uint64_t>(r1) * out_n + oc1] = dev_f32_to_bf16_rne(sg * dev_bf16_to_f32(u));
                    }
                }
            }
        }
    }
}

// =================================================================================================
// 3. Tensor Core BF16 / FP16 Linear (m16n8k16, FP32 accumulate) for Token Refiner & Image VAE
//    Tile: BM=64, BN=64, BK=32, 128 threads (4 warps = 2M x 2N), warp tile 32x32 (2x m16, 4x n8).
// =================================================================================================

constexpr int kFBM = 64, kFBN = 64, kFBK = 32, kFThreads = 128;
constexpr int kFStride = 80;  // 32 * 2 = 64 + 16 bytes padding

template <bool IsFp16>
__global__ __launch_bounds__(kFThreads) void fp16_bf16_mma_linear_kernel(
    const std::uint16_t* __restrict__ X, std::uint32_t M,
    const std::uint16_t* __restrict__ W, const std::uint16_t* __restrict__ B,
    std::uint32_t N, std::uint32_t K, std::uint16_t* __restrict__ Y) {
    __shared__ __align__(16) unsigned char smem[2 * (kFBM + kFBN) * kFStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wm = warp & 1;   // 0..1 -> 32 rows each
    const int wn = warp >> 1;  // 0..1 -> 32 cols each

    const std::uint32_t m0 = blockIdx.y * kFBM;
    const std::uint32_t n0 = blockIdx.x * kFBN;
    const std::uint32_t stages = (K + kFBK - 1U) / kFBK;

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0F;

    auto load_stage = [&](std::uint32_t s, int buf) {
        unsigned char* sA = smem + buf * (kFBM + kFBN) * kFStride;
        unsigned char* sB = sA + kFBM * kFStride;
        const std::uint32_t k0 = s * kFBK;
        // 64 rows x 64 bytes = 256 uint4; 128 threads => 2 uint4 each
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * kFThreads;
            const int r = idx >> 2;
            const int c_el = (idx & 3) << 3;
            const std::uint32_t gm = m0 + r;
            const std::uint32_t gn = n0 + r;
            const std::uint32_t gk = k0 + c_el;
            const bool validA = (gm < M) && (gk < K);
            const bool validB = (gn < N) && (gk < K);
            cp_async16_zfill(smem_addr(sA + r * kFStride + c_el * 2),
                             validA ? (X + static_cast<std::uint64_t>(gm) * K + gk) : X, validA);
            cp_async16_zfill(smem_addr(sB + r * kFStride + c_el * 2),
                             validB ? (W + static_cast<std::uint64_t>(gn) * K + gk) : W, validB);
        }
        cp_async_commit();
    };

    if (stages > 0) load_stage(0, 0);
    for (std::uint32_t s = 0; s < stages; ++s) {
        const int cur = static_cast<int>(s & 1U);
        if (s + 1U < stages) load_stage(s + 1U, cur ^ 1);
        if (s + 1U < stages) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        const unsigned char* sA = smem + cur * (kFBM + kFBN) * kFStride;
        const unsigned char* sB = sA + kFBM * kFStride;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {  // 2 x k16 per stage
            const int kb = ks * 32;  // bytes
            unsigned a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row_base = wm * 32 + mi * 16;
                const unsigned char* p = sA + (row_base + (lane & 7) + 8 * ((lane >> 3) & 1)) * kFStride +
                                         kb + 16 * (lane >> 4);
                ldsm_x4(a[mi], p);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = wn * 32 + ni * 8 + gid;
                const unsigned char* bp = sB + col * kFStride + kb + tig * 4;
                const unsigned b0 = *reinterpret_cast<const unsigned*>(bp);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(bp + 16);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if constexpr (IsFp16) mma_f16(acc[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
                    else mma_bf16(acc[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const std::uint32_t r0 = m0 + wm * 32 + mi * 16 + gid;
        const std::uint32_t r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const std::uint32_t c0 = n0 + wn * 32 + ni * 8 + tig * 2;
            const std::uint32_t c1 = c0 + 1;
            const float b0 = (B && c0 < N) ? (IsFp16 ? dev_f16_to_f32(B[c0]) : dev_bf16_to_f32(B[c0])) : 0.0F;
            const float b1 = (B && c1 < N) ? (IsFp16 ? dev_f16_to_f32(B[c1]) : dev_bf16_to_f32(B[c1])) : 0.0F;
            if (c0 < N) {
                if (r0 < M) Y[static_cast<std::uint64_t>(r0) * N + c0] =
                    IsFp16 ? dev_f32_to_f16_rne(acc[mi][ni][0] + b0) : dev_f32_to_bf16_rne(acc[mi][ni][0] + b0);
                if (r1 < M) Y[static_cast<std::uint64_t>(r1) * N + c0] =
                    IsFp16 ? dev_f32_to_f16_rne(acc[mi][ni][2] + b0) : dev_f32_to_bf16_rne(acc[mi][ni][2] + b0);
            }
            if (c1 < N) {
                if (r0 < M) Y[static_cast<std::uint64_t>(r0) * N + c1] =
                    IsFp16 ? dev_f32_to_f16_rne(acc[mi][ni][1] + b1) : dev_f32_to_bf16_rne(acc[mi][ni][1] + b1);
                if (r1 < M) Y[static_cast<std::uint64_t>(r1) * N + c1] =
                    IsFp16 ? dev_f32_to_f16_rne(acc[mi][ni][3] + b1) : dev_f32_to_bf16_rne(acc[mi][ni][3] + b1);
            }
        }
    }
}

}  // namespace strix::cuda::core::convrot_imma_gemm
