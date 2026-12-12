#pragma once
// Row-major FP16 operand schedules of the shared tile family. The grouped
// raster walks adjacent N tiles, then up to eight M tiles, then the next
// stripe of columns. Groups do not overlap. Only the last M group can be short.
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#define STRIX_TILE_ROWS_HD __host__ __device__
#elif defined(__CUDACC__)
#define STRIX_TILE_ROWS_HD __host__ __device__
#else
#define STRIX_TILE_ROWS_HD
#endif

namespace strix::core::f16_tile_gemm::rows {

struct GroupedRaster {
    static constexpr unsigned height = 8, stripe = 4;
    unsigned x, y;
    static constexpr GroupedRaster grid(unsigned m, unsigned n, bool grouped) {
        return grouped && m > height && n % stripe == 0
            ? GroupedRaster{height * n, 1 + (m - 1) / height} : GroupedRaster{m * n, 1};
    }
    STRIX_TILE_ROWS_HD static constexpr unsigned row(unsigned bx, unsigned by) {
        return by * height + bx / stripe % height;
    }
    STRIX_TILE_ROWS_HD static constexpr unsigned col(unsigned bx) {
        return bx / (height * stripe) * stripe + bx % stripe;
    }
};

#if defined(__HIPCC__)
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

// 16 halves at a 16-byte aligned address (LDS rows are padded to 16-byte multiples, not 32).
__device__ __forceinline__ h16 ld16(const _Float16* p) {
    const u32x4 lo = *reinterpret_cast<const u32x4*>(p), hi = *reinterpret_cast<const u32x4*>(p + 8);
    typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
    return __builtin_bit_cast(h16, u32x8{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w});
}
__device__ __forceinline__ float h(const _Float16 x) { return static_cast<float>(x); }
__device__ __forceinline__ _Float16 r16(const float x) { return static_cast<_Float16>(x); }

// GEMM: C[m][n] = sum_k A[m][k] W[n][k] (+ epilogue), A FP16 [M][K] (row pitch lda), W FP16 [N][K].
// Block 128 x 128, 8 waves (4 x 2) of 32 x 64 (2 x 4 accumulators), K stages of 32 halves, LDS rows padded
// to 40 halves; global loads of stage s + 1 are in registers while stage s is multiplied.
// N % 128 == 0, K % 32 == 0; any M (A rows past the end read the last row, their outputs are not stored).
constexpr unsigned kGBM = 128U, kGBN = 128U, kGBK = 32U, kGPitch = 40U;

template <unsigned Mode>  // 0: C = fp16(acc + b); 1: X = fp16(X + fp16(acc + b) * scale[n]); 2: C = fp16(fp16(acc + b) + R[m][n]) (R = scale, pitch ldc)
__global__ __launch_bounds__(256) void gemm_kernel(const _Float16* __restrict__ A, unsigned lda, const _Float16* __restrict__ W,
                                                   const _Float16* __restrict__ bias, const _Float16* __restrict__ scale,
                                                   _Float16* __restrict__ C, unsigned ldc, unsigned M, [[maybe_unused]] unsigned N, unsigned K) {
    __shared__ __align__(16) _Float16 as[kGBM * kGPitch];
    __shared__ __align__(16) _Float16 bs[kGBN * kGPitch];
    const unsigned t = threadIdx.x, lane = t % 32U, wave = t / 32U;
    const unsigned wm = wave / 2U, wn = wave % 2U;
    const unsigned m0 = blockIdx.y * kGBM, n0 = blockIdx.x * kGBN;
    // staging: thread t loads rows t / 4 and t / 4 + 64, halves 8 (t % 4) .. + 7 of A and of W
    const unsigned srow = t / 4U, scol = 8U * (t % 4U);
    const _Float16* a0 = A + std::size_t(min(m0 + srow, M - 1U)) * lda + scol;
    const _Float16* a1 = A + std::size_t(min(m0 + srow + 64U, M - 1U)) * lda + scol;
    const _Float16* b0 = W + std::size_t(n0 + srow) * K + scol;
    const _Float16* b1 = W + std::size_t(n0 + srow + 64U) * K + scol;
    u32x4 ra0 = *reinterpret_cast<const u32x4*>(a0), ra1 = *reinterpret_cast<const u32x4*>(a1);
    u32x4 rb0 = *reinterpret_cast<const u32x4*>(b0), rb1 = *reinterpret_cast<const u32x4*>(b1);
    f8 acc[2][4];
#pragma unroll
    for (unsigned i = 0; i < 2U; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) acc[i][j] = f8{};
    const unsigned stages = K / kGBK;
    for (unsigned s = 0; s < stages; ++s) {
        *reinterpret_cast<u32x4*>(as + srow * kGPitch + scol) = ra0;
        *reinterpret_cast<u32x4*>(as + (srow + 64U) * kGPitch + scol) = ra1;
        *reinterpret_cast<u32x4*>(bs + srow * kGPitch + scol) = rb0;
        *reinterpret_cast<u32x4*>(bs + (srow + 64U) * kGPitch + scol) = rb1;
        __syncthreads();
        if (s + 1U < stages) {
            const std::size_t o = std::size_t(s + 1U) * kGBK;
            ra0 = *reinterpret_cast<const u32x4*>(a0 + o); ra1 = *reinterpret_cast<const u32x4*>(a1 + o);
            rb0 = *reinterpret_cast<const u32x4*>(b0 + o); rb1 = *reinterpret_cast<const u32x4*>(b1 + o);
        }
#pragma unroll
        for (unsigned kt = 0; kt < 2U; ++kt) {
            h16 bf[4];
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) bf[j] = ld16(bs + (wn * 64U + 16U * j + lane % 16U) * kGPitch + 16U * kt);
#pragma unroll
            for (unsigned i = 0; i < 2U; ++i) {
                const h16 af = ld16(as + (wm * 32U + 16U * i + lane % 16U) * kGPitch + 16U * kt);
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) acc[i][j] = STRIX_HIP_WMMA_F16(af, bf[j], acc[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < 2U; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const unsigned n = n0 + wn * 64U + 16U * j + lane % 16U;
            const float bn = bias ? h(bias[n]) : 0.0F;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned m = m0 + wm * 32U + 16U * i + 2U * e + lane / 16U;
                if (m >= M) continue;
                const float y = acc[i][j][e] + bn;
                _Float16* c = C + std::size_t(m) * ldc + n;
                if constexpr (Mode == 0U) *c = r16(y);
                else if constexpr (Mode == 1U) *c = r16(h(*c) + h(r16(y)) * h(scale[n]));
                else *c = r16(h(r16(y)) + h(scale[std::size_t(m) * ldc + n]));  // Mode 2: + residual matrix
            }
        }
}

// ---------------------------------------------------------------------------------------------------------
// Tiled GEMM (default): the structure of the engine's tuned WMMA tilings - block BM x BN, waves of 64 x 64
// (4 x 4 accumulators, every A and B fragment reused 4x), 32 K halves per stage (64-byte LDS rows, 16-byte chunks
// XOR-swizzled by (row / 2) % 4), two LDS stages with the next stage's global loads in registers while the
// current one is multiplied, one LDS-only barrier per stage. Same operands, same ascending K16 order into one FP32
// accumulator per output as gemm_kernel: the two kernels give the same bits (checked by the GPU test).
// N % BN == 0, K % 64 == 0; any M (rows past the end read the last row, not stored).
__device__ __forceinline__ unsigned swz(unsigned row, unsigned chunk) { return row * 32U + ((chunk ^ ((row / 2U) % 4U)) * 8U); }
// Keep the scheduling boundary of the double-buffered row kernel.
__device__ __forceinline__ void stage_barrier() { __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ u32x4 g16(const _Float16* p) {
    return *reinterpret_cast<const __attribute__((address_space(1))) u32x4*>(reinterpret_cast<std::uintptr_t>(p));
}

template <unsigned BM, unsigned BN, unsigned Mode, bool Conv, class Geometry>
__global__ __launch_bounds__((BM / 64U) * (BN / 64U) * 32U) void gemm_tiled_kernel(const _Float16* __restrict__ A, unsigned lda,
    const _Float16* __restrict__ W, const _Float16* __restrict__ bias, const _Float16* __restrict__ scale, _Float16* __restrict__ C,
    unsigned ldc, unsigned M, [[maybe_unused]] unsigned N, unsigned K, Geometry geo) {
    constexpr unsigned WavesN = BN / 64U, Threads = (BM / 64U) * WavesN * 32U, StageH = (BM + BN) * 32U;
    constexpr unsigned AChunks = BM * 4U / Threads, BChunks = BN * 4U / Threads;
    __shared__ __align__(16) _Float16 lds[2U * StageH];
    const unsigned thread = threadIdx.x, lane = thread % 32U;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(thread / 32U)));
    const unsigned wm = wave / WavesN, wn = wave % WavesN;
    const unsigned tiles_m = (M + BM - 1U) / BM;
    const bool grouped = !Conv && gridDim.y > 1U;
    const unsigned m0 = (grouped ? GroupedRaster::row(blockIdx.x, blockIdx.y) : blockIdx.x % tiles_m) * BM;
    const unsigned n0 = (grouped ? GroupedRaster::col(blockIdx.x) : blockIdx.x / tiles_m) * BN;
    if (grouped && m0 >= M) return;
    unsigned stages = K / 32U;
    asm volatile("" : "+s"(stages));
    std::uint64_t aoff[AChunks], boff[BChunks];
#pragma unroll
    for (unsigned i = 0; i < AChunks; ++i) {
        const unsigned c = thread + Threads * i;
        aoff[i] = std::uint64_t(min(m0 + c / 4U, M - 1U)) * lda + 8U * (c % 4U);
    }
#pragma unroll
    for (unsigned i = 0; i < BChunks; ++i) {
        const unsigned c = thread + Threads * i;
        boff[i] = std::uint64_t(n0 + c / 4U) * K + 8U * (c % 4U);
    }
    u32x4 areg[AChunks], breg[BChunks];
    // implicit-GEMM conv (Conv): row m = (t, oy, ox) of the output frames, column k = tap * C + ci with
    // tap = (kt * k + ky) * k + kx, exactly the im2col column order; 8 consecutive k stay inside one tap (C % 8 == 0)
    int ct[Conv ? AChunks : 1], cy[Conv ? AChunks : 1], cx[Conv ? AChunks : 1];
    if constexpr (Conv) {
#pragma unroll
        for (unsigned i = 0; i < AChunks; ++i) {
            const unsigned c = thread + Threads * i;
            const int m = int(min(m0 + c / 4U, M - 1U)), P = geo.Ho * geo.Wo;
            ct[i] = m / P; cy[i] = (m % P) / geo.Wo; cx[i] = m % geo.Wo;
        }
    }
    const auto fetch = [&](unsigned s) {
#pragma unroll
        for (unsigned i = 0; i < AChunks; ++i) {
            if constexpr (Conv) {
                const int kk = int(32U * s + 8U * ((thread + Threads * i) % 4U));
                const int tap = kk / geo.C, ci = kk % geo.C, kk2 = geo.k * geo.k;
                const int tt = tap / kk2, ky = (tap / geo.k) % geo.k, kx = tap % geo.k;
                const int it = ct[i] * geo.ts + tt - geo.front;
                if (kk >= geo.Kreal || it < 0 || it >= geo.T) { areg[i] = u32x4{0U, 0U, 0U, 0U}; continue; }
                const int pad = geo.ss == 1 ? geo.k / 2 : 0;
                int iy = cy[i] * geo.ss + ky - pad, ix = cx[i] * geo.ss + kx - pad;
                iy = iy < 0 ? -iy : (iy >= geo.H ? 2 * geo.H - 2 - iy : iy);
                ix = ix < 0 ? -ix : (ix >= geo.W ? 2 * geo.W - 2 - ix : ix);
                areg[i] = g16(A + ((std::size_t(it) * geo.H + iy) * geo.W + ix) * geo.C + ci);
            } else {
                areg[i] = g16(A + 32U * s + aoff[i]);
            }
        }
#pragma unroll
        for (unsigned i = 0; i < BChunks; ++i) breg[i] = g16(W + 32U * s + boff[i]);
    };
    const auto store = [&](unsigned buffer) {
        _Float16* as = lds + buffer * StageH;
        _Float16* bs = as + BM * 32U;
#pragma unroll
        for (unsigned i = 0; i < AChunks; ++i) { const unsigned c = thread + Threads * i; *reinterpret_cast<u32x4*>(as + swz(c / 4U, c % 4U)) = areg[i]; }
#pragma unroll
        for (unsigned i = 0; i < BChunks; ++i) { const unsigned c = thread + Threads * i; *reinterpret_cast<u32x4*>(bs + swz(c / 4U, c % 4U)) = breg[i]; }
    };
    const auto frag = [](const _Float16* base, unsigned row, unsigned kt) {
        typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
        const u32x4 lo = *reinterpret_cast<const u32x4*>(base + swz(row, 2U * kt));
        const u32x4 hi = *reinterpret_cast<const u32x4*>(base + swz(row, 2U * kt + 1U));
        return __builtin_bit_cast(h16, u32x8{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w});
    };
    f8 acc[4][4];
#pragma unroll
    for (unsigned t = 0; t < 4U; ++t)
#pragma unroll
        for (unsigned u = 0; u < 4U; ++u) acc[t][u] = f8{};
    const auto compute = [&](unsigned buffer) {
        const _Float16* as = lds + buffer * StageH;
        const _Float16* bs = as + BM * 32U;
#pragma unroll
        for (unsigned kt = 0; kt < 2U; ++kt) {
            h16 b[4];
#pragma unroll
            for (unsigned u = 0; u < 4U; ++u) b[u] = frag(bs, wn * 64U + 16U * u + lane % 16U, kt);
#pragma unroll
            for (unsigned t = 0; t < 4U; ++t) {
                const h16 a = frag(as, wm * 64U + 16U * t + lane % 16U, kt);
#pragma unroll
                for (unsigned u = 0; u < 4U; ++u) acc[t][u] = STRIX_HIP_WMMA_F16(a, b[u], acc[t][u]);
            }
        }
    };
    fetch(0U);
    store(0U);
    stage_barrier();
#pragma unroll 1
    for (unsigned s = 0; s < stages; s += 2U) {  // stages even (K % 64 == 0): even stages buffer 0, odd buffer 1
        fetch(s + 1U);
        compute(0U);
        store(1U);
        stage_barrier();
        const bool more = s + 2U < stages;
        if (more) fetch(s + 2U);
        compute(1U);
        if (more) store(0U);
        stage_barrier();
    }
    if constexpr (Mode == 3U) {
        // fused gated SiLU (weights in swiglu_source_row order): tiles u, u + 1 of a wave = gate, up of 16 columns;
        // g = fp16(fp16(silu(fp16(gate + bg))) * fp16(up + bu)), the same roundings as gemm + swiglu_kernel
#pragma unroll
        for (unsigned t = 0; t < 4U; ++t)
#pragma unroll
            for (unsigned u = 0; u < 4U; u += 2U) {
                const unsigned pg = n0 + wn * 64U + 16U * u + lane % 16U;
                const float bg = h(bias[pg]), bu = h(bias[pg + 16U]);
                const unsigned col = n0 / 2U + wn * 32U + 8U * u + lane % 16U;
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) {
                    const unsigned m = m0 + wm * 64U + 16U * t + 2U * e + lane / 16U;
                    if (m >= M) continue;
                    const float gate = h(r16(acc[t][u][e] + bg)), up = h(r16(acc[t][u + 1U][e] + bu));
                    const float si = h(r16(gate / (1.0F + expf(-gate))));
                    C[std::size_t(m) * ldc + col] = r16(si * up);
                }
            }
        return;
    }
#pragma unroll
    for (unsigned t = 0; t < 4U; ++t)
#pragma unroll
        for (unsigned u = 0; u < 4U; ++u) {
            const unsigned n = n0 + wn * 64U + 16U * u + lane % 16U;
            const float bn = bias ? h(bias[n]) : 0.0F;
            const float sc = Mode == 1U ? h(scale[n]) : 0.0F;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned m = m0 + wm * 64U + 16U * t + 2U * e + lane / 16U;
                if (m >= M) continue;
                const float y = acc[t][u][e] + bn;
                _Float16* c = C + std::size_t(m) * ldc + n;
                if constexpr (Mode == 0U) *c = r16(y);
                else if constexpr (Mode == 1U) *c = r16(h(*c) + h(r16(y)) * sc);
                else *c = r16(h(r16(y)) + h(scale[std::size_t(m) * ldc + n]));  // Mode 2: + residual matrix
            }
        }
}

#endif

}  // namespace strix::core::f16_tile_gemm::rows

#undef STRIX_TILE_ROWS_HD
