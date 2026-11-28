#pragma once

// FP32 FMA row chains over an FP16 chunk-major weight image, with split output columns.
// The same image can also stage FP16 operands for the tall GEMM, a distinct arithmetic policy.
#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#include "core/f16_dense_tall.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::core::fma_rows_chunked {

__device__ __forceinline__ std::uint32_t f2u(float f) { return __builtin_bit_cast(std::uint32_t, f); }
__device__ __forceinline__ float u2f(std::uint32_t u) { return __builtin_bit_cast(float, u); }
__device__ __forceinline__ float h2f(std::uint32_t bits16) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<std::uint16_t>(bits16)));
}
// acc[t] = fmaf(x[t][i], w_i, acc[t]) for the 8 inputs of one chunk, i ascending (dense_t's chain). x rows are at
// constant offsets t * View::input from one wave-uniform pointer (scalar loads, no per-row pointers).
template <unsigned R, class View>
__device__ __forceinline__ void chunk_fma(const uint4& u, const float* __restrict__ x, unsigned i0, float (&acc)[R]) {
    const std::uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const float wf = h2f((j & 1U) != 0U ? wd[j / 2] >> 16U : wd[j / 2] & 0xFFFFU);
#pragma unroll
        for (unsigned t = 0; t < R; ++t) acc[t] = __builtin_fmaf(x[t * View::input + i0 + j], wf, acc[t]);
    }
}
template <class View>
__device__ __forceinline__ void store_out(const View& v, unsigned t, unsigned o, float a) {
    if (o < View::first_width) v.first[static_cast<std::size_t>(t) * View::first_width + o] = a;
    else v.second[static_cast<std::size_t>(t) * View::second_width + (o - View::first_width)] = a;
}
// Chunk c of this lane's output through a raw buffer load: the descriptor is in SGPRs, the lane's 16-byte offset is
// one VGPR for every chunk and the chunk offset an SGPR, so the in-flight loads hold no address registers.
using Rsrc = __amdgpu_buffer_rsrc_t;
template <class View>
__device__ __forceinline__ Rsrc make_rsrc(const _Float16* w) {
    // Raw buffer descriptor for the packed F16 weight image.
    return STRIX_HIP_BUFFER_RSRC(const_cast<_Float16*>(w), 0, static_cast<int>(View::output * View::input * 2), 0x31004000);
}
template <class View>
__device__ __forceinline__ uint4 load_chunk(Rsrc rs, unsigned c, unsigned lane_off) {
    using V4 = unsigned __attribute__((ext_vector_type(4)));
    const V4 r = STRIX_HIP_RAW_LOAD_B128(rs, static_cast<int>(lane_off), static_cast<int>(c * View::output * 16U), 0);
    return make_uint4(r.x, r.y, r.z, r.w);
}

// The same chunk with the activations already in registers (wave-uniform, so SGPRs).
template <unsigned R>
__device__ __forceinline__ void chunk_fma_x(const uint4& u, const float (&xv)[R][8], float (&acc)[R]) {
    const std::uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const float wf = h2f((j & 1U) != 0U ? wd[j / 2] >> 16U : wd[j / 2] & 0xFFFFU);
#pragma unroll
        for (unsigned t = 0; t < R; ++t) acc[t] = __builtin_fmaf(xv[t][j], wf, acc[t]);
    }
}
template <unsigned R>
__device__ __forceinline__ void load_x(const float* __restrict__ x, unsigned rs, unsigned c, float (&xv)[R][8]) {
#pragma unroll
    for (unsigned t = 0; t < R; ++t)
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) xv[t][j] = x[t * rs + c * 8 + j];
}

// Decode: thread = output o, R = rows chains. The weight ring keeps D chunk loads in flight per thread; the
// activations of the next PX chunks (8R floats each, wave-uniform: scalar loads) are prefetched the same way, so a
// chunk never waits for its scalar loads. Slot indices are static (the D loop is unrolled, PX divides D).
// Row split (grid.y > 1): block y runs rows y*R .. y*R+R-1 (a short last group repeats its last row, not stored); the
// extra waves re-read the weights, mostly from L2.
// MODE (diagnostics only, production = 0): 1 = no weight loads (the first chunk's words reused: FMA chain + activation
// loads), 2 = no activation loads either (pure FMA chain), 3 = no FMAs (weight + activation streams, words folded with
// XOR into the outputs).
template <class View, unsigned R, unsigned D, int MODE = 0>
static __global__ __launch_bounds__(32) void proj_decode_kernel(View v) {
    constexpr unsigned PX = R == 1 ? 8U : R == 2 ? 4U : R <= 4 ? 2U : 1U;
    const unsigned o = v.first_out + blockIdx.x * 32 + threadIdx.x;
    const unsigned row0 = blockIdx.y * R, here = v.rows - row0 < R ? v.rows - row0 : R;
    const float* __restrict__ x = v.x + static_cast<std::size_t>(row0) * View::input;
    const unsigned xs = here == R ? View::input : 0U;  // row stride; a short group (R = 2, one row) reads its row twice
    const Rsrc rs = make_rsrc<View>(v.w);
    const unsigned off = o * 16U;
    uint4 ring[D];
#pragma unroll
    for (unsigned d = 0; d < D; ++d) ring[d] = load_chunk<View>(rs, d, off);
    float xb[PX][R][8];
#pragma unroll
    for (unsigned p = 0; p < PX; ++p) load_x<R>(x, xs, p, xb[p]);
    float acc[R];
#pragma unroll
    for (unsigned t = 0; t < R; ++t) acc[t] = 0.0F;
    for (unsigned c0 = 0; c0 < View::chunks; c0 += D) {
#pragma unroll
        for (unsigned d = 0; d < D; ++d) {
            const unsigned c = c0 + d;
            if constexpr (MODE == 3) {
#pragma unroll
                for (unsigned t = 0; t < R; ++t)
                    acc[t] = u2f(f2u(acc[t]) ^ ring[d].x ^ ring[d].y ^ ring[d].z ^ ring[d].w ^ f2u(xb[d % PX][t][0]));
            } else {
                chunk_fma_x<R>(ring[d], xb[d % PX], acc);
            }
            // Refill both windows only after the chunk is consumed (issuing first would keep two copies of every
            // slot; unconditional, so no merge copies); the barriers keep that order and stop the scheduler from
            // hoisting every later chunk's loads.
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (MODE != 1 && MODE != 2) ring[d] = load_chunk<View>(rs, c + D < View::chunks ? c + D : View::chunks - 1, off);
            if constexpr (MODE != 2) load_x<R>(x, xs, c + PX < View::chunks ? c + PX : View::chunks - 1, xb[d % PX]);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (unsigned t = 0; t < R; ++t)
        if (t < here) store_out(v, row0 + t, o, acc[t]);
}

// Decode, 2..8 rows: one block per 32 outputs, 4 waves. All 128 threads load each 16-chunk stage once (8 KB,
// coalesced) into an LDS ring of 4 stages, two stages in flight in registers; wave w runs rows 2w, 2w + 1 of every
// chunk from LDS (lane = output: one 16-byte read, conflict-free). Each output's chain is proj_decode_kernel's.
inline constexpr unsigned kLdsWaves = 4, kStageChunks = 16, kLdsStages = 4;
inline constexpr unsigned kPieces = kStageChunks * 32 / (kLdsWaves * 32);                                      // 4 per thread
template <class View>
static __global__ __launch_bounds__(kLdsWaves * 32) void proj_decode_lds_kernel(View v) {
    constexpr unsigned kStages = View::chunks / kStageChunks;
    __shared__ uint4 ring[kLdsStages][kStageChunks][32];  // 32 KB
    constexpr unsigned PX = 4;                            // activation chunks prefetched (2 rows: 64 SGPRs)
    const unsigned tid = threadIdx.x, lane = tid & 31U, wave = tid >> 5U;
    const unsigned og = blockIdx.x, o = og * 32 + lane;
    const unsigned row0 = wave * 2, here = row0 < v.rows ? (v.rows - row0 < 2 ? v.rows - row0 : 2U) : 0U;
    const float* __restrict__ x = v.x + static_cast<std::size_t>(here != 0 ? row0 : 0U) * View::input;
    const unsigned xs = here == 2 ? View::input : 0U;  // a short pair repeats its row (not stored)
    const Rsrc rs = make_rsrc<View>(v.w);
    auto load_stage = [&](unsigned s, uint4 (&r)[kPieces]) {
        const unsigned st = s < kStages ? s : kStages - 1;  // unconditional (no merge copies); the tail re-reads
#pragma unroll
        for (unsigned k = 0; k < kPieces; ++k) {
            const unsigned p = k * (kLdsWaves * 32) + tid;
            r[k] = load_chunk<View>(rs, st * kStageChunks + p / 32, (og * 32 + p % 32) * 16U);
        }
    };
    auto store_stage = [&](unsigned s, const uint4 (&r)[kPieces]) {
#pragma unroll
        for (unsigned k = 0; k < kPieces; ++k) {
            const unsigned p = k * (kLdsWaves * 32) + tid;
            ring[s % kLdsStages][p / 32][p % 32] = r[k];
        }
    };
    float xb[PX][2][8];
#pragma unroll
    for (unsigned p = 0; p < PX; ++p) load_x<2>(x, xs, p, xb[p]);
    float acc[2] = {0.0F, 0.0F};
    auto compute_stage = [&](unsigned s) {
        if (here == 0) return;  // wave-uniform: this wave only loads
#pragma unroll
        for (unsigned k = 0; k < kStageChunks; ++k) {
            const unsigned c = s * kStageChunks + k;
            chunk_fma_x<2>(ring[s % kLdsStages][k][lane], xb[k % PX], acc);
            __builtin_amdgcn_sched_barrier(0);
            load_x<2>(x, xs, c + PX < View::chunks ? c + PX : View::chunks - 1, xb[k % PX]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };
    uint4 ra[kPieces], rb[kPieces];
    load_stage(0, ra);
    load_stage(1, rb);
    store_stage(0, ra);
    store_stage(1, rb);
    load_stage(2, ra);
    load_stage(3, rb);
    for (unsigned s = 0; s < kStages; s += 2) {
        // Slot (s + 2) % 4 was last read for stage s - 2, finished by every wave before the previous barrier.
        store_stage(s + 2, ra);
        load_stage(s + 4, ra);
        __syncthreads();
        compute_stage(s);
        store_stage(s + 3, rb);
        load_stage(s + 5, rb);
        __syncthreads();
        compute_stage(s + 1);
    }
    for (unsigned t = 0; t < 2; ++t)
        if (t < here) store_out(v, row0 + t, o, acc[t]);
}

// Prefill: block = 32 outputs x 64 tokens (8 waves x 8 token chains per lane); stage = 8 chunks (64 inputs), the
// weight tile (4 KB) loaded once per block, the next stage's piece prefetched into a register.
inline constexpr unsigned kTokPerWave = 8, kWaves = 8, kStage = 8;
template <class View>
static __global__ __launch_bounds__(kWaves * 32) void proj_tiled_kernel(View v) {
    __shared__ uint4 tile[kStage][32];
    const unsigned tid = threadIdx.x, lane = tid & 31U, wave = tid >> 5U;
    const unsigned og = blockIdx.x, o = og * 32 + lane;
    const unsigned t0 = blockIdx.y * (kWaves * kTokPerWave) + wave * kTokPerWave;
    // Rows past v.rows: the wave reads the last 8 valid rows instead (results not stored); needs rows >= 8.
    const unsigned tb = t0 + kTokPerWave <= v.rows ? t0 : v.rows - kTokPerWave;
    const float* __restrict__ xr = v.x + static_cast<std::size_t>(tb) * View::input;
    float acc[kTokPerWave];
#pragma unroll
    for (unsigned t = 0; t < kTokPerWave; ++t) acc[t] = 0.0F;
    const unsigned pk = tid >> 5U, po = tid & 31U;  // this thread's piece of a stage: chunk pk, output og*32+po
    const Rsrc rs = make_rsrc<View>(v.w);
    const unsigned poff = (og * 32 + po) * 16U;
    uint4 next = load_chunk<View>(rs, pk, poff);
    for (unsigned s = 0; s < View::chunks / kStage; ++s) {
        __syncthreads();
        tile[pk][po] = next;
        __syncthreads();
        next = load_chunk<View>(rs, (s + 1 < View::chunks / kStage ? s + 1 : s) * kStage + pk, poff);
#pragma unroll
        for (unsigned k = 0; k < kStage; ++k) {
            chunk_fma<kTokPerWave, View>(tile[k][lane], xr, (s * kStage + k) * 8, acc);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (unsigned t = 0; t < kTokPerWave; ++t)
        if (tb == t0 || tb + t >= t0) store_out(v, tb + t, o, acc[t]);  // a shifted wave stores only rows >= t0
}

// Prefill, slab form (exact, same chains): the block of proj_tiled_kernel with R token chains per lane, and
//   - the wave index made wave-uniform (readfirstlane), so the wave's activations are scalar loads of XW inputs per
//     token (one load per XW MACs) and SGPR operands of the FMAs, instead of one per-lane load per MAC;
//   - the weight stage widened F16 -> F32 once by the thread that stages it (8 conversions per stage and thread, not
//     8 per chunk), double buffered in LDS (2 x 8 KB): one barrier per stage, the next stage is written while slow
//     waves still read the current one.
template <class View, unsigned R, unsigned XW>
static __global__ __launch_bounds__(kWaves * 32) void proj_slab_kernel(View v) {
    using XV = float __attribute__((ext_vector_type(XW)));
    __shared__ float4 slab[2][kStage][2][32];
    const unsigned tid = threadIdx.x, lane = tid & 31U;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 5U)));
    const unsigned og = blockIdx.x, o = og * 32 + lane;
    const unsigned t0 = blockIdx.y * (kWaves * R) + wave * R;
    // Rows past v.rows: the wave reads the last R valid rows instead (results not stored); needs rows >= R.
    const unsigned tb = t0 + R <= v.rows ? t0 : v.rows - R;
    const float* __restrict__ xr = v.x + static_cast<std::size_t>(tb) * View::input;
    float acc[R];
#pragma unroll
    for (unsigned t = 0; t < R; ++t) acc[t] = 0.0F;
    const unsigned pk = tid >> 5U;  // this thread's piece of a stage: chunk pk, output og*32+lane
    const Rsrc rs = make_rsrc<View>(v.w);
    const unsigned poff = o * 16U;
    uint4 next = load_chunk<View>(rs, pk, poff);
    for (unsigned s = 0; s < View::chunks / kStage; ++s) {
        const unsigned b = s & 1U;
        // Buffer b was last read for stage s - 2, finished by every wave before the previous barrier.
        slab[b][pk][0][lane] = make_float4(h2f(next.x & 0xFFFFU), h2f(next.x >> 16U), h2f(next.y & 0xFFFFU), h2f(next.y >> 16U));
        slab[b][pk][1][lane] = make_float4(h2f(next.z & 0xFFFFU), h2f(next.z >> 16U), h2f(next.w & 0xFFFFU), h2f(next.w >> 16U));
        __syncthreads();
        next = load_chunk<View>(rs, (s + 1 < View::chunks / kStage ? s + 1 : s) * kStage + pk, poff);
#pragma unroll
        for (unsigned k = 0; k < kStage; ++k) {
            const float4 w0 = slab[b][k][0][lane], w1 = slab[b][k][1][lane];
            const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float* __restrict__ xc = xr + (s * kStage + k) * 8;
#pragma unroll
            for (unsigned h = 0; h < 8; h += XW) {
                XV xv[R];
#pragma unroll
                for (unsigned t = 0; t < R; ++t) __builtin_memcpy(&xv[t], xc + t * View::input + h, sizeof(XV));
#pragma unroll
                for (unsigned j = 0; j < XW; ++j)
#pragma unroll
                    for (unsigned t = 0; t < R; ++t) acc[t] = __builtin_fmaf(xv[t][j], wf[h + j], acc[t]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < R; ++t)
        if (tb == t0 || tb + t >= t0) store_out(v, tb + t, o, acc[t]);  // a shifted wave stores only rows >= t0
}

// The same packed operands staged directly onto the shared FP16 tall tile.
namespace tall = strix::core::f16_dense_tall;
template <class View>
struct SplitColumns {
    const _Float16* w;
    float* first;
    float* second;
    __device__ __forceinline__ tall::ColumnTile tile(unsigned i) const {
        return i < View::first_width / 16U ? tall::ColumnTile{nullptr, first + 16U * i, View::first_width, true}
                                : tall::ColumnTile{nullptr, second + 16U * (i - View::first_width / 16U), View::second_width, true};
    }
    __device__ __forceinline__ void stage(unsigned tile, unsigned col, unsigned unit, tall::U4* nb) const {
        const auto* p = reinterpret_cast<const unsigned char*>(w) + (static_cast<std::size_t>(2U * unit) * View::output + tile * 16U + col) * 16U;
#pragma unroll
        for (unsigned i = 0; i < 8U; ++i) nb[i] = *(tall::detail::GlobalU4*)(p + static_cast<std::size_t>(i) * View::output * 16U);
    }
};
// CF selects column-fast grid order for the tall tile.
template <class View, bool CF>
struct ColumnOrder : SplitColumns<View> {
    static constexpr bool kColumnFast = CF;
};
template <class View, unsigned TC, bool CF>
static __global__ __launch_bounds__(256) void proj_wmma_kernel(View v) {
    __shared__ tall::Storage<TC> lds;
    tall::core<TC>(v.x, View::input, v.rows, ColumnOrder<View, CF>{{v.w, v.first, v.second}}, lds);
}
// Use pre-rounded, K-tile-major FP16 activations with the same column staging.
template <class View>
static __global__ __launch_bounds__(256) void proj_wmma_x16_kernel(View v, const _Float16* xt) {
    __shared__ tall::Storage<4> lds;
    tall::core<4>(v.x, View::input, v.rows, tall::X16Cols<SplitColumns<View>>{{v.w, v.first, v.second}, xt, v.rows}, lds);
}
// Diagnostics (bench only): mode 1 = every row reads x row (row % 128): the x stream stays in cache (wrong
// outputs); mode 2 = the production kernel with at most 192 VGPRs (8 waves per SIMD: 2 CTAs per CU), same bits.
template <class View>
struct CachedColumns : ColumnOrder<View, true> {
    const unsigned char* xb;
    __device__ __forceinline__ tall::Half16 fragment(unsigned row, unsigned unit) const {
        return tall::detail::row_fragment(tall::detail::uniform(xb), (row % 128U) * View::input * 4U + unit * 64U);
    }
};
template <class View>
static __global__ __launch_bounds__(256) void proj_wmma_xcached_kernel(View v) {
    __shared__ tall::Storage<4> lds;
    tall::core<4>(v.x, View::input, v.rows, CachedColumns<View>{{{v.w, v.first, v.second}}, reinterpret_cast<const unsigned char*>(v.x)}, lds);
}
template <class View>
static __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8))) void proj_wmma_cap_kernel(View v) {
    __shared__ tall::Storage<4> lds;
    tall::core<4>(v.x, View::input, v.rows, ColumnOrder<View, true>{{v.w, v.first, v.second}}, lds);
}

}  // namespace strix::core::fma_rows_chunked
#endif
