#pragma once
// Fused in-LDS W4A16 WMMA kernels for NemoChonk-Flash-422B prefill on gfx1151.
// Reuses shared strix::core::f16_dense_tall::core<TC>, X16Cols, and iu4a16::detail::w16_pair
// directly — zero duplicated WMMA mainloops, zero DRAM BF16 weight dequant churn!
//
// Supported layouts:
//   1. Row-major IU4 g64 SoA (gguf_nano dense format):
//      packed: [n][in/2] bytes (contiguous 32B per K64 group), scale: [n][in/64] FP16 bits.
//   2. Fused GDP6 IU4 g64 SoA:
//      Single launch over concatenated (wq:5120, wk:15360, wv:7680, w_beta:120, w_decay:40,
//      wo_gate:2560) = 30880 rows with fused head-major epilogue straight into qkv/beta/decay/gate.
//   3. Planar & Compact MXFP4+E8M0 routed MoE experts (G=32):
//      Direct in-LDS dequant into FP16 WMMA tiles with fused clamp_relu2 (W1) and
//      fused weighted scatter-add (W2). Zero BF16 weight buffer!

#if defined(__HIPCC__)

#include "strix/hip/legacy_intrinsics.hpp"
#include "core/f16_dense_iu4.hpp"
#include "core/f16_dense_tall.hpp"
#include "core/f16_dense_clamp.hpp"
#include "core/iu4a4_dense.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/moe/ragged_compact.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <type_traits>

namespace strix::nemochonk::flash_w4a16 {

namespace f16t = strix::core::f16_dense_tall;
namespace iu4_detail = strix::core::f16_dense_tall::iu4a16::detail;
using U4 = f16t::U4;
using Half2 = iu4_detail::Half2;
using Half16 = f16t::Half16;
using GlobalU4 = const U4 __attribute__((address_space(1), aligned(16)));

// ============================================================================
// Helper: MXFP4 (E2M1 x 2) and E8M0 decode (branchless, exact)
// ============================================================================
__device__ __forceinline__ float w4_e2m1_2x(std::uint32_t nib) {
    const int mag = int((0x0C08060403020100ULL >> ((nib & 7U) << 3)) & 0xFFU);
    return float((nib & 8U) ? -mag : mag);
}

__device__ __forceinline__ float w4_e8m0_half(std::uint8_t e) {
    return (e == 0U) ? 0.0f : (0.5f * __uint_as_float(std::uint32_t(e) << 23U));
}

__device__ __forceinline__ std::uint16_t w4_e2m1_f16_bits(std::uint32_t nib) {
    static constexpr std::uint16_t kE2m1F16[8] = {
        0x0000U, 0x3800U, 0x3C00U, 0x3E00U, 0x4000U, 0x4200U, 0x4400U, 0x4600U
    };
    return std::uint16_t(kE2m1F16[nib & 7U] | ((nib & 8U) ? 0x8000U : 0U));
}

__device__ __forceinline__ std::uint32_t w4_mxfp4_pair_f16_fast(std::uint32_t word, unsigned byte,
                                                                 Half2 scale2, float sc_f32, bool fast_sc) {
    const std::uint32_t t = word >> (8U * byte);
    if (fast_sc) {
        const std::uint32_t bits = std::uint32_t(w4_e2m1_f16_bits(t & 0xFU)) |
                                   (std::uint32_t(w4_e2m1_f16_bits((t >> 4U) & 0xFU)) << 16U);
        return __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(Half2, bits) * scale2);
    }
    const _Float16 h0 = static_cast<_Float16>(w4_e2m1_2x(t & 0xFU) * sc_f32);
    const _Float16 h1 = static_cast<_Float16>(w4_e2m1_2x((t >> 4U) & 0xFU) * sc_f32);
    return __builtin_bit_cast(std::uint32_t, Half2{h0, h1});
}

__device__ __forceinline__ std::uint32_t w4_mxfp4_pair_f16(std::uint32_t word, unsigned byte, float sc) {
    const std::uint32_t t = word >> (8U * byte);
    const _Float16 h0 = static_cast<_Float16>(w4_e2m1_2x(t & 0xFU) * sc);
    const _Float16 h1 = static_cast<_Float16>(w4_e2m1_2x((t >> 4U) & 0xFU) * sc);
    return __builtin_bit_cast(std::uint32_t, Half2{h0, h1});
}

// ============================================================================
// Helper: F32 -> x16_tiles conversion (matches f16_dense_tall::X16Cols contract)
// x16 layout: (k / 64 * rows + r) * 64 + k % 64
// ============================================================================
template <bool Gather>
__global__ void f32_to_x16_tiles_kernel(const float *__restrict__ x,
                                        const unsigned *__restrict__ tok_idx,
                                        _Float16 *__restrict__ xt,
                                        unsigned rows, unsigned in) {
    const unsigned groups = in >> 6;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned total = rows * groups;
    if (idx >= total) return;
    const unsigned r = idx / groups;
    const unsigned g = idx - r * groups;
    const unsigned src_r = Gather ? tok_idx[r] : r;
    const float *src = x + std::size_t(src_r) * in + (g << 6);
    _Float16 *dst = xt + (std::size_t(g) * rows + r) * 64U;
#pragma unroll
    for (unsigned i = 0; i < 64U; i += 4U) {
        const float4 v = *reinterpret_cast<const float4 *>(src + i);
        dst[i + 0U] = static_cast<_Float16>(v.x);
        dst[i + 1U] = static_cast<_Float16>(v.y);
        dst[i + 2U] = static_cast<_Float16>(v.z);
        dst[i + 3U] = static_cast<_Float16>(v.w);
    }
}

// Gather FP16 row-major activation matrix (e.g. from W1 ClampRelu2F16Store) into x16 tiles.
__global__ void f16_rm_to_x16_tiles_kernel(const _Float16 *__restrict__ x,
                                           _Float16 *__restrict__ xt,
                                           unsigned rows, unsigned in, unsigned in_stride) {
    const unsigned groups = (in + 63U) >> 6;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned total = rows * groups;
    if (idx >= total) return;
    const unsigned r = idx / groups;
    const unsigned g = idx - r * groups;
    const _Float16 *src = x + std::size_t(r) * in_stride + (g << 6);
    _Float16 *dst = xt + (std::size_t(g) * rows + r) * 64U;
    const unsigned base = g << 6;
#pragma unroll
    for (unsigned i = 0; i < 64U; ++i) {
        dst[i] = (base + i < in) ? src[i] : static_cast<_Float16>(0.0f);
    }
}

inline void enqueue_f32_to_x16(const float *x, _Float16 *xt, unsigned rows, unsigned in, hipStream_t stream) {
    const unsigned total = rows * (in >> 6);
    f32_to_x16_tiles_kernel<false><<<(total + 255U) / 256U, 256, 0, stream>>>(x, nullptr, xt, rows, in);
}

inline void enqueue_gather_f32_to_x16(const float *x, const unsigned *tok_idx, _Float16 *xt,
                                      unsigned rows, unsigned in, hipStream_t stream) {
    const unsigned total = rows * (in >> 6);
    f32_to_x16_tiles_kernel<true><<<(total + 255U) / 256U, 256, 0, stream>>>(x, tok_idx, xt, rows, in);
}

// ============================================================================
// Store policies
// ============================================================================
// Build-time experiment pending native identity and timing checks.
struct ClampRelu2Store {
    float *out;
    std::uint32_t count, tile0, stride;
    float clamp;
#if defined(STRIX_HIP_IU4A4_STAGED_CLAMP) && STRIX_HIP_IU4A4_STAGED_CLAMP
    // Both IU4A4 callers use OutCols rooted at out with tile0 == 0.
    static constexpr bool kStagedEpilogue = true;
    __device__ __forceinline__ void put_chunk(const f16t::ColumnTile &ct, unsigned r, unsigned c,
                                              strix::core::iu4a4_dense::detail::F4 v) const {
        const unsigned column = static_cast<unsigned>(ct.y - out) + c;
        f16t::store_clamp_chunk(out + std::size_t(r) * ct.stride, column, count, clamp, v);
    }
#endif
    struct Tile {
        float *y;
        std::uint32_t stride, c, o;
        bool live;
    };
    __device__ __forceinline__ Tile open(unsigned i, const f16t::ColumnTile &ct, unsigned c) const {
        const unsigned o = 16U * (tile0 + i) + c;
        return {f16t::detail::uniform(ct.y), f16t::detail::uni(ct.stride), c, o, o < count};
    }
    __device__ __forceinline__ void put(const Tile &t, unsigned r, float v) const {
        if (t.live) t.y[std::size_t(r) * t.stride + t.c] = f16t::clamp_relu2(v, clamp);
    }
#if defined(STRIX_HIP_VECTOR_CLAMP_STORE) && STRIX_HIP_VECTOR_CLAMP_STORE
    __device__ __forceinline__ void put_fragment(const Tile &t, unsigned row0, unsigned lane,
                                                 unsigned nr, const f16t::Float8 &acc) const {
        f16t::store_clamp_fragment<float, uint4>(out, stride, nr, count, count, t.o,
                                                 row0, lane, clamp, acc, f16t::ClampExchange{});
    }
#endif
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F &&f) { f(*this); }
};

// Writes clamped squared-ReLU directly into x16_tiles layout [in_grp][rows][64]!
// Zero intermediate FP32 buffer and zero f32_to_x16 conversion pass before W2!
struct ClampRelu2X16Store {
    _Float16 *h_x16;
    std::uint32_t rows, count, tile0;
    float clamp;
    struct Tile {
        unsigned o;
        bool live;
    };
    __device__ __forceinline__ Tile open(unsigned i, const f16t::ColumnTile &, unsigned c) const {
        const unsigned o = 16U * (tile0 + i) + c;
        return {o, o < count};
    }
    __device__ __forceinline__ void put(const Tile &t, unsigned r, float v) const {
        if (!t.live) return;
        v = f16t::clamp_relu2(v, clamp);
        const unsigned g = t.o >> 6;
        const unsigned c = t.o & 63U;
        h_x16[(std::size_t(g) * rows + r) * 64U + c] = static_cast<_Float16>(v);
    }
#if defined(STRIX_HIP_VECTOR_CLAMP_STORE) && STRIX_HIP_VECTOR_CLAMP_STORE
    __device__ __forceinline__ void put_fragment(const Tile &t, unsigned row0, unsigned lane,
                                                 unsigned /*nr*/, const f16t::Float8 &acc) const {
        f16t::store_clamp_fragment<_Float16, uint4>(h_x16, 0U, rows, count, count, t.o,
                                                 row0, lane, clamp, acc, f16t::ClampExchange{});
    }
#endif
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F &&f) { f(*this); }
};

// Like ClampRelu2X16Store, but zeros tail columns [alive, alive_pad128) so W2 never reads NaN/Inf.
struct ClampRelu2X16ZeroTailStore {
    _Float16 *h_x16;
    std::uint32_t rows, alive, alive_pad, tile0;
    float clamp;
    struct Tile {
        unsigned o;
        bool in_alive, in_pad;
    };
    __device__ __forceinline__ Tile open(unsigned i, const f16t::ColumnTile &, unsigned c) const {
        const unsigned o = 16U * (tile0 + i) + c;
        return {o, o < alive, o < alive_pad};
    }
    __device__ __forceinline__ void put(const Tile &t, unsigned r, float v) const {
        if (!t.in_pad) return;
        v = t.in_alive ? f16t::clamp_relu2(v, clamp) : 0.0f;
        const unsigned g = t.o >> 6;
        const unsigned c = t.o & 63U;
        h_x16[(std::size_t(g) * rows + r) * 64U + c] = static_cast<_Float16>(v);
    }
#if defined(STRIX_HIP_VECTOR_CLAMP_STORE) && STRIX_HIP_VECTOR_CLAMP_STORE
    __device__ __forceinline__ void put_fragment(const Tile &t, unsigned row0, unsigned lane,
                                                 unsigned /*nr*/, const f16t::Float8 &acc) const {
        f16t::store_clamp_fragment<_Float16, uint4>(h_x16, 0U, rows, alive, alive_pad, t.o,
                                                 row0, lane, clamp, acc, f16t::ClampExchange{});
    }
#endif
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F &&f) { f(*this); }
};

struct WeightedScatterAddStore {
    float *out;
    const unsigned *tok_idx;
    const float *tok_wts;
    std::uint32_t count, tile0, stride;
    float scale;
    struct Tile {
        unsigned o;
        bool live;
    };
    __device__ __forceinline__ Tile open(unsigned i, const f16t::ColumnTile &, unsigned c) const {
        const unsigned o = 16U * (tile0 + i) + c;
        return {o, o < count};
    }
    __device__ __forceinline__ void put(const Tile &t, unsigned r, float v) const {
        if (!t.live) return;
        const unsigned tr = tok_idx[r];
        const float w = tok_wts[r] * scale;
        atomicAdd(&out[std::size_t(tr) * stride + t.o], v * w);
    }
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F &&f) { f(*this); }
};

// Direct head-major GDP6 epilogue: eliminates unpack_gdp6_bf16_batch_kernel completely!
template <unsigned H = 40U>
struct Gdp6Store {
    float *qkv;
    float *beta;
    float *decay;
    float *gate;
    std::uint32_t tile0;
    struct Tile {
        unsigned o;
    };
    __device__ __forceinline__ Tile open(unsigned i, const f16t::ColumnTile &, unsigned c) const {
        return {16U * (tile0 + i) + c};
    }
    __device__ __forceinline__ void put(const Tile &t, unsigned r, float v) const {
        constexpr unsigned kQ = H * 128U, kK = H * 384U, kV = H * 192U, kB = H * 3U, kDec = H;
        const unsigned idx = t.o;
        if (idx < kQ) {
            const unsigned h = idx >> 7U;
            const unsigned ch = idx & 127U;
            qkv[std::size_t(r) * (H * 704U) + h * 704U + ch] = v;
        } else if (idx < kQ + kK) {
            const unsigned j = idx - kQ;
            const unsigned h = j / 384U;
            const unsigned ch = j - h * 384U;
            qkv[std::size_t(r) * (H * 704U) + h * 704U + 128U + ch] = v;
        } else if (idx < kQ + kK + kV) {
            const unsigned j = idx - (kQ + kK);
            const unsigned h = j / 192U;
            const unsigned ch = j - h * 192U;
            qkv[std::size_t(r) * (H * 704U) + h * 704U + 512U + ch] = v;
        } else if (idx < kQ + kK + kV + kB) {
            beta[std::size_t(r) * kB + (idx - (kQ + kK + kV))] = v;
        } else if (idx < kQ + kK + kV + kB + kDec) {
            decay[std::size_t(r) * kDec + (idx - (kQ + kK + kV + kB))] = v;
        } else {
            gate[std::size_t(r) * (H * 64U) + (idx - (kQ + kK + kV + kB + kDec))] = v;
        }
    }
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F &&f) { f(*this); }
};

// ============================================================================
// 1. Row-major IU4 g64 SoA Cols policy (gguf_nano dense format)
// ============================================================================
struct RmIu4View {
    const std::uint8_t *weight;  // [n][in/2] bytes
    const std::uint16_t *scale;  // [n][in/64] FP16 bits
    const float *x;              // [rows][in] FP32 (unused when x16 is passed)
    float *out;                  // [rows][out_stride] FP32
    std::uint32_t in, n, count, rows, out_stride;
    std::uint32_t tile0;
    std::uint32_t accumulate;
};

template <unsigned Waves> struct RmIu4Cols {
    static constexpr unsigned kWaves = Waves;
    RmIu4View v;
    __device__ __forceinline__ f16t::ColumnTile tile(unsigned i) const {
        const unsigned o = 16U * (v.tile0 + i);
        return {nullptr, v.out ? (v.out + o) : nullptr, v.out_stride, o < v.count};
    }
    struct Raw {
        std::uint32_t w[8];
        std::uint32_t s;
    };
    __device__ __forceinline__ static Raw load(const std::uint8_t *weight, const std::uint16_t *scale,
                                               unsigned in, unsigned o, unsigned unit) {
        const unsigned groups_per_row = in >> 6; // in / 64
        const unsigned g = unit >> 2;            // unit / 4
        const std::size_t grp_idx = std::size_t(o) * groups_per_row + g;
        const auto *wp = reinterpret_cast<const U4 *>(weight + grp_idx * 32U);
        const U4 w0 = *wp;
        const U4 w1 = *(wp + 1);
        Raw r;
        r.w[0] = w0[0]; r.w[1] = w0[1]; r.w[2] = w0[2]; r.w[3] = w0[3];
        r.w[4] = w1[0]; r.w[5] = w1[1]; r.w[6] = w1[2]; r.w[7] = w1[3];
        r.s = scale[grp_idx];
        return r;
    }
    __device__ __forceinline__ Raw stage_load(unsigned tile, unsigned col, unsigned unit) const {
        const unsigned o0 = 16U * (v.tile0 + tile) + col;
        const unsigned o = o0 < v.count ? o0 : v.count - 1U;
        return load(v.weight, v.scale, v.in, o, unit);
    }
    __device__ __forceinline__ void stage_decode(const Raw &raw, U4 *nb) const {
        Raw r = raw;
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) asm volatile("" : "+v"(r.w[q]));
        asm volatile("" : "+v"(r.s));
        const Half2 scale2 = __builtin_bit_cast(Half2, r.s | (r.s << 16U));
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) {
            const std::uint32_t b = r.w[q] ^ 0x88888888U;
            U4 h;
#pragma unroll
            for (unsigned p = 0; p < 4U; ++p) h[p] = iu4_detail::w16_pair(b, p, scale2);
            nb[q] = h;
        }
    }
    __device__ __forceinline__ void stage(unsigned tile, unsigned col, unsigned unit, U4 *nb) const {
        stage_decode(stage_load(tile, col, unit), nb);
    }
};

template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void rm_iu4_x16_kernel(RmIu4View v, const _Float16 *xt) {
    __shared__ f16t::Storage<TC> lds;
    f16t::core<TC>(v.x, v.in, v.rows, f16t::X16Cols<RmIu4Cols<Waves>>{{v}, xt, v.rows}, lds,
                   f16t::q8a8::Store{v.count, v.tile0, v.accumulate});
}

template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void rm_iu4_x16_clamp_kernel(RmIu4View v, const _Float16 *xt, float clamp) {
    __shared__ f16t::Storage<TC> lds;
    f16t::core<TC>(v.x, v.in, v.rows, f16t::X16Cols<RmIu4Cols<Waves>>{{v}, xt, v.rows}, lds,
                   ClampRelu2Store{v.out, v.count, v.tile0, v.out_stride, clamp});
}

template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void rm_iu4_x16_clamp_to_x16_kernel(
    RmIu4View v, const _Float16 *xt, _Float16 *h_x16, float clamp) {
    __shared__ f16t::Storage<TC> lds;
    f16t::core<TC>(nullptr, v.in, v.rows, f16t::X16Cols<RmIu4Cols<Waves>>{{v}, xt, v.rows}, lds,
                   ClampRelu2X16Store{h_x16, v.rows, v.count, v.tile0, clamp});
}

inline constexpr unsigned kWmmaDecodeMinRows = 6U;
inline constexpr unsigned kWmmaDecodeMaxRows = 32U;
inline bool use_wmma_decode(unsigned bm) { return bm >= kWmmaDecodeMinRows && bm <= kWmmaDecodeMaxRows; }

inline void enqueue_rm_iu4_x16_clamp_to_x16(RmIu4View v, const _Float16 *xt, _Float16 *h_x16,
                                            hipStream_t stream, float clamp, unsigned waves = 0U) {
    const auto go_tc4 = [&](auto wv) {
        constexpr unsigned W = decltype(wv)::value;
        const unsigned cols = (v.count + 63U) / 64U;
        const unsigned gx = (v.rows + 16U * W - 1U) / (16U * W);
        v.tile0 = 0U;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (rm_iu4_x16_clamp_to_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, v, xt, h_x16, clamp);
    };
    const auto go = [&](auto wv) {
        constexpr unsigned W = decltype(wv)::value;
        const unsigned tiles = (v.count + 15U) / 16U;
        const unsigned gx = (v.rows + 16U * W - 1U) / (16U * W);
        const f16t::Plan pl = f16t::plan(tiles, v.rows, true);
        auto launch_one = [&](auto tc, unsigned cols) {
            constexpr unsigned TC = decltype(tc)::value;
            const dim3 grid(cols, gx);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (rm_iu4_x16_clamp_to_x16_kernel<TC, W>), grid, dim3(32U * W), 0, stream, v, xt, h_x16, clamp);
        };
        v.tile0 = 0U;
        if (pl.full) launch_one(std::integral_constant<unsigned, 16U>{}, pl.full);
        v.tile0 = 16U * pl.full;
        if (pl.tc == 1U) launch_one(std::integral_constant<unsigned, 1U>{}, pl.gy);
        if (pl.tc == 2U) launch_one(std::integral_constant<unsigned, 2U>{}, pl.gy);
        if (pl.tc == 4U) launch_one(std::integral_constant<unsigned, 4U>{}, pl.gy);
    };
    const unsigned pick = (waves == 2U || waves == 4U || waves == 8U || waves == 16U)
        ? waves
        : ((v.rows <= 32U) ? 2U : ((v.rows <= 64U) ? 4U : ((v.rows >= 256U) ? 16U : 8U)));
    if (pick == 2U) go_tc4(std::integral_constant<unsigned, 2U>{});
    else if (pick == 4U) go_tc4(std::integral_constant<unsigned, 4U>{});
    else if (pick == 16U) go(std::integral_constant<unsigned, 16U>{});
    else go(std::integral_constant<unsigned, 8U>{});
}

inline void enqueue_rm_iu4_x16(RmIu4View v, const _Float16 *xt, hipStream_t stream,
                               float clamp = -1.0f, unsigned waves = 0U) {
    const auto go_tc4 = [&](auto wv) {
        constexpr unsigned W = decltype(wv)::value;
        const unsigned cols = (v.count + 63U) / 64U;
        const unsigned gx = (v.rows + 16U * W - 1U) / (16U * W);
        v.tile0 = 0U;
        if (clamp >= 0.0f) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (rm_iu4_x16_clamp_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, v, xt, clamp);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (rm_iu4_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, v, xt);
        }
    };
    const auto go = [&](auto wv) {
        constexpr unsigned W = decltype(wv)::value;
        const unsigned tiles = (v.count + 15U) / 16U;
        const unsigned gx = (v.rows + 16U * W - 1U) / (16U * W);
        const f16t::Plan pl = f16t::plan(tiles, v.rows, true);
        auto launch_one = [&](auto tc, unsigned cols) {
            constexpr unsigned TC = decltype(tc)::value;
            const dim3 grid(cols, gx);
            if (clamp >= 0.0f) {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (rm_iu4_x16_clamp_kernel<TC, W>), grid, dim3(32U * W), 0, stream, v, xt, clamp);
            } else {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (rm_iu4_x16_kernel<TC, W>), grid, dim3(32U * W), 0, stream, v, xt);
            }
        };
        v.tile0 = 0U;
        if (pl.full) launch_one(std::integral_constant<unsigned, 16U>{}, pl.full);
        v.tile0 = 16U * pl.full;
        if (pl.tc == 1U) launch_one(std::integral_constant<unsigned, 1U>{}, pl.gy);
        if (pl.tc == 2U) launch_one(std::integral_constant<unsigned, 2U>{}, pl.gy);
        if (pl.tc == 4U) launch_one(std::integral_constant<unsigned, 4U>{}, pl.gy);
    };
    const unsigned pick = (waves == 2U || waves == 4U || waves == 8U || waves == 16U)
        ? waves
        : ((v.rows <= 32U) ? 2U : ((v.rows <= 64U) ? 4U : ((v.rows >= 256U) ? 16U : 8U)));
    if (pick == 2U) go_tc4(std::integral_constant<unsigned, 2U>{});
    else if (pick == 4U) go_tc4(std::integral_constant<unsigned, 4U>{});
    else if (pick == 16U) go(std::integral_constant<unsigned, 16U>{});
    else go(std::integral_constant<unsigned, 8U>{});
}

// Single-call dense IU4 g64 decode wrapper for BM >= 6 (up to BM = 32):
// converts v.x [rows, in] FP32 -> xt_scratch, then runs TC=4, W=2 WMMA kernel.
inline void enqueue_rm_iu4_decode_wmma(RmIu4View v, _Float16 *xt_scratch,
                                       hipStream_t stream, float clamp = -1.0f) {
    enqueue_f32_to_x16(v.x, xt_scratch, v.rows, v.in, stream);
    const unsigned w = (v.rows <= 32U) ? 2U : ((v.rows <= 64U) ? 4U : 8U);
    enqueue_rm_iu4_x16(v, xt_scratch, stream, clamp, w);
}

// ============================================================================
// 2. Fused GDP6 IU4 g64 SoA Cols policy + kernel
// ============================================================================
struct Gdp6View {
    const std::uint8_t *w[6];
    const std::uint16_t *s[6];
    float *qkv;
    float *beta;
    float *decay;
    float *gate;
    std::uint32_t in, rows, tile0;
    std::uint32_t heads = 40U;
};

template <unsigned Waves, unsigned H = 40U> struct Gdp6Iu4Cols {
    static constexpr unsigned kWaves = Waves;
    static constexpr unsigned kQ = H * 128U;
    static constexpr unsigned kK = H * 384U;
    static constexpr unsigned kV = H * 192U;
    static constexpr unsigned kB = H * 3U;
    static constexpr unsigned kDec = H;
    static constexpr unsigned kTot = H * 772U;
    const std::uint8_t *w_row;
    const std::uint16_t *s_row;
    unsigned tile0;
    __device__ __forceinline__ f16t::ColumnTile tile(unsigned i) const {
        return {nullptr, nullptr, 0U, 16U * (tile0 + i) < kTot};
    }
    // X16Cols is column-fast. Each stager owns the same output column for all K steps.
    template <unsigned TC>
    __device__ __forceinline__ static Gdp6Iu4Cols resolve(const Gdp6View &v) {
        const unsigned o0 = 16U * (v.tile0 + blockIdx.x * TC) + threadIdx.x;
        const unsigned o = o0 < kTot ? o0 : (kTot - 1U);
        unsigned mi = 0, lo = o;
        if (o < kQ) { mi = 0; lo = o; }
        else if (o < kQ + kK) { mi = 1; lo = o - kQ; }
        else if (o < kQ + kK + kV) { mi = 2; lo = o - (kQ + kK); }
        else if (o < kQ + kK + kV + kB) { mi = 3; lo = o - (kQ + kK + kV); }
        else if (o < kQ + kK + kV + kB + kDec) { mi = 4; lo = o - (kQ + kK + kV + kB); }
        else { mi = 5; lo = o - (kQ + kK + kV + kB + kDec); }
        // Select after broadcasting each constant-index base. A wave can span projections.
        const auto *w = f16t::detail::uniform(v.w[0]);
        const auto *s = f16t::detail::uniform(v.s[0]);
#pragma unroll
        for (unsigned i = 1U; i < 6U; ++i) {
            const auto *wi = f16t::detail::uniform(v.w[i]);
            const auto *si = f16t::detail::uniform(v.s[i]);
            w = mi == i ? wi : w;
            s = mi == i ? si : s;
        }
        const std::size_t group = std::size_t(lo) * (v.in >> 6);
        return {w + group * 32U, s + group, v.tile0};
    }
    using Raw = typename RmIu4Cols<Waves>::Raw;
    __device__ __forceinline__ Raw stage_load(unsigned, unsigned, unsigned unit) const {
        return RmIu4Cols<Waves>::load(w_row, s_row, 0U, 0U, unit);
    }
    __device__ __forceinline__ void stage_decode(const Raw &raw, U4 *nb) const {
        Raw r = raw;
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) asm volatile("" : "+v"(r.w[q]));
        asm volatile("" : "+v"(r.s));
        const Half2 scale2 = __builtin_bit_cast(Half2, r.s | (r.s << 16U));
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) {
            const std::uint32_t b = r.w[q] ^ 0x88888888U;
            U4 h;
#pragma unroll
            for (unsigned p = 0; p < 4U; ++p) h[p] = iu4_detail::w16_pair(b, p, scale2);
            nb[q] = h;
        }
    }
    __device__ __forceinline__ void stage(unsigned tile, unsigned col, unsigned unit, U4 *nb) const {
        stage_decode(stage_load(tile, col, unit), nb);
    }
};

template <unsigned TC, unsigned Waves, unsigned H = 40U>
__global__ __launch_bounds__(32 * Waves) void gdp6_iu4_x16_kernel(Gdp6View v, const _Float16 *xt) {
    __shared__ f16t::Storage<TC> lds;
    using Cols = Gdp6Iu4Cols<Waves, H>;
    const auto cols = Cols::template resolve<TC>(v);
    f16t::core<TC>(nullptr, v.in, v.rows, f16t::X16Cols<Cols>{cols, xt, v.rows}, lds,
                   Gdp6Store<H>{v.qkv, v.beta, v.decay, v.gate, v.tile0});
}

inline void enqueue_gdp6_iu4_x16(Gdp6View v, const _Float16 *xt, hipStream_t stream, unsigned waves = 0U) {
    const auto go = [&](auto wv, auto htag) {
        constexpr unsigned W = decltype(wv)::value;
        constexpr unsigned H = decltype(htag)::value;
        constexpr unsigned kTiles = (H * 772U) / 16U;
        const unsigned gx = (v.rows + 16U * W - 1U) / (16U * W);
        const f16t::Plan pl = f16t::plan(kTiles, v.rows, true);
        v.tile0 = 0U;
        if (pl.full) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gdp6_iu4_x16_kernel<16U, W, H>), dim3(pl.full, gx), dim3(32U * W), 0, stream, v, xt);
        }
        v.tile0 = 16U * pl.full;
        if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gdp6_iu4_x16_kernel<1U, W, H>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v, xt);
        if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gdp6_iu4_x16_kernel<2U, W, H>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v, xt);
        if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gdp6_iu4_x16_kernel<4U, W, H>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v, xt);
    };
    const unsigned pick = (waves == 8U || waves == 16U) ? waves : ((v.rows >= 256U) ? 16U : 8U);
    if (v.heads == 20U) {
        if (pick == 16U) go(std::integral_constant<unsigned, 16U>{}, std::integral_constant<unsigned, 20U>{});
        else go(std::integral_constant<unsigned, 8U>{}, std::integral_constant<unsigned, 20U>{});
    } else {
        if (pick == 16U) go(std::integral_constant<unsigned, 16U>{}, std::integral_constant<unsigned, 40U>{});
        else go(std::integral_constant<unsigned, 8U>{}, std::integral_constant<unsigned, 40U>{});
    }
}

// ============================================================================
// 3. Planar MXFP4+E8M0 Cols policy (MoE W1 & W2, zero BF16 dequant!)
// ============================================================================
struct PlanarMxfp4View {
    const std::uint8_t *weight;  // [n][in/2] bytes (G=32 MXFP4)
    const std::uint8_t *scale;   // [n][in/32] E8M0 bytes
    std::uint32_t in, n, count, rows, out_stride;
    std::uint32_t tile0;
};

template <unsigned Waves> struct PlanarMxfp4Cols {
    static constexpr unsigned kWaves = Waves;
    PlanarMxfp4View v;
    __device__ __forceinline__ f16t::ColumnTile tile(unsigned i) const {
        const unsigned o = 16U * (v.tile0 + i);
        return {nullptr, nullptr, v.out_stride, o < v.count};
    }
    struct Raw {
        std::uint32_t w[8];
        std::uint8_t s0, s1;
    };
    __device__ __forceinline__ Raw stage_load(unsigned tile, unsigned col, unsigned unit) const {
        const unsigned o0 = 16U * (v.tile0 + tile) + col;
        const unsigned o = o0 < v.count ? o0 : v.count - 1U;
        const unsigned g64 = unit >> 2;
        const unsigned groups64 = v.in >> 6;
        const std::size_t off64 = std::size_t(o) * groups64 + g64;
        const auto *wp = reinterpret_cast<const U4 *>(v.weight + off64 * 32U);
        const U4 w0 = *wp;
        const U4 w1 = *(wp + 1);
        Raw r;
        r.w[0] = w0[0]; r.w[1] = w0[1]; r.w[2] = w0[2]; r.w[3] = w0[3];
        r.w[4] = w1[0]; r.w[5] = w1[1]; r.w[6] = w1[2]; r.w[7] = w1[3];
        const std::size_t s_off = off64 * 2U;
        r.s0 = v.scale[s_off];
        r.s1 = v.scale[s_off + 1U];
        return r;
    }
    __device__ __forceinline__ void stage_decode(const Raw &raw, U4 *nb) const {
        Raw r = raw;
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) asm volatile("" : "+v"(r.w[q]));
        const bool f0 = (r.s0 >= 115U && r.s0 <= 139U);
        const bool f1 = (r.s1 >= 115U && r.s1 <= 139U);
        if (f0) {
            const std::uint32_t sh0 = std::uint32_t((r.s0 - 112U) << 10U);
            const Half2 s2_0 = __builtin_bit_cast(Half2, sh0 | (sh0 << 16U));
#pragma unroll
            for (unsigned q = 0; q < 4U; ++q) {
                U4 h;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) {
                    const std::uint32_t t = r.w[q] >> (8U * p);
                    const std::uint32_t bits = std::uint32_t(w4_e2m1_f16_bits(t & 0xFU)) |
                                               (std::uint32_t(w4_e2m1_f16_bits((t >> 4U) & 0xFU)) << 16U);
                    h[p] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(Half2, bits) * s2_0);
                }
                nb[q] = h;
            }
        } else {
            const float sc0 = w4_e8m0_half(r.s0);
#pragma unroll
            for (unsigned q = 0; q < 4U; ++q) {
                U4 h;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) h[p] = w4_mxfp4_pair_f16(r.w[q], p, sc0);
                nb[q] = h;
            }
        }
        if (f1) {
            const std::uint32_t sh1 = std::uint32_t((r.s1 - 112U) << 10U);
            const Half2 s2_1 = __builtin_bit_cast(Half2, sh1 | (sh1 << 16U));
#pragma unroll
            for (unsigned q = 4; q < 8U; ++q) {
                U4 h;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) {
                    const std::uint32_t t = r.w[q] >> (8U * p);
                    const std::uint32_t bits = std::uint32_t(w4_e2m1_f16_bits(t & 0xFU)) |
                                               (std::uint32_t(w4_e2m1_f16_bits((t >> 4U) & 0xFU)) << 16U);
                    h[p] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(Half2, bits) * s2_1);
                }
                nb[q] = h;
            }
        } else {
            const float sc1 = w4_e8m0_half(r.s1);
#pragma unroll
            for (unsigned q = 4; q < 8U; ++q) {
                U4 h;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) h[p] = w4_mxfp4_pair_f16(r.w[q], p, sc1);
                nb[q] = h;
            }
        }
    }
    __device__ __forceinline__ void stage(unsigned tile, unsigned col, unsigned unit, U4 *nb) const {
        stage_decode(stage_load(tile, col, unit), nb);
    }
};

template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void planar_w1_x16_kernel(
    PlanarMxfp4View v, const _Float16 *xt, _Float16 *h_x16, float clamp) {
    __shared__ f16t::Storage<TC> lds;
    f16t::core<TC>(nullptr, v.in, v.rows, f16t::X16Cols<PlanarMxfp4Cols<Waves>>{{v}, xt, v.rows}, lds,
                   ClampRelu2X16Store{h_x16, v.rows, v.count, v.tile0, clamp});
}

template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void planar_w2_x16_kernel(
    PlanarMxfp4View v, const _Float16 *xt, float *out,
    const unsigned *tok_idx, const float *tok_wts, float routed_scale) {
    __shared__ f16t::Storage<TC> lds;
    f16t::core<TC>(nullptr, v.in, v.rows, f16t::X16Cols<PlanarMxfp4Cols<Waves>>{{v}, xt, v.rows}, lds,
                   WeightedScatterAddStore{out, tok_idx, tok_wts, v.count, v.tile0, v.out_stride, routed_scale});
}

inline bool smallm_tiles_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_F422_SMALLM_TILES", true, strix::EnvFlagMatch::exact);
    return on;
}

template <class LaunchFn>
inline void dispatch_small_m_tc_waves(const f16t::SmallMTilePlan &pl, LaunchFn &&launch) {
    auto run_waves = [&](auto w_tag) {
        constexpr unsigned W = decltype(w_tag)::value;
        auto run_tc = [&](unsigned tc, unsigned cols, unsigned tile0) {
            if (cols == 0U || tc == 0U) return;
            if constexpr (f16t::legal_cta_geometry(W, 16U)) {
                if (tc == 16U) { launch(std::integral_constant<unsigned, 16U>{}, w_tag, cols, tile0); return; }
            }
            if constexpr (f16t::legal_cta_geometry(W, 8U)) {
                if (tc == 8U) { launch(std::integral_constant<unsigned, 8U>{}, w_tag, cols, tile0); return; }
            }
            if constexpr (f16t::legal_cta_geometry(W, 4U)) {
                if (tc == 4U) { launch(std::integral_constant<unsigned, 4U>{}, w_tag, cols, tile0); return; }
            }
            if constexpr (f16t::legal_cta_geometry(W, 2U)) {
                if (tc == 2U) { launch(std::integral_constant<unsigned, 2U>{}, w_tag, cols, tile0); return; }
            }
            if constexpr (f16t::legal_cta_geometry(W, 1U)) {
                if (tc == 1U) { launch(std::integral_constant<unsigned, 1U>{}, w_tag, cols, tile0); return; }
            }
        };
        run_tc(pl.full_tc, pl.full_blocks, 0U);
        run_tc(pl.tail_tc, pl.tail_blocks, pl.tail_tile0);
    };
    switch (pl.waves) {
        case 1U:  run_waves(std::integral_constant<unsigned, 1U>{});  break;
        case 2U:  run_waves(std::integral_constant<unsigned, 2U>{});  break;
        case 3U:  run_waves(std::integral_constant<unsigned, 3U>{});  break;
        case 4U:  run_waves(std::integral_constant<unsigned, 4U>{});  break;
        case 5U:  run_waves(std::integral_constant<unsigned, 5U>{});  break;
        case 6U:  run_waves(std::integral_constant<unsigned, 6U>{});  break;
        case 16U: run_waves(std::integral_constant<unsigned, 16U>{}); break;
        default:  run_waves(std::integral_constant<unsigned, 8U>{});  break;
    }
}

inline unsigned moe_waves_for(unsigned cnt, bool small_m = smallm_tiles_enabled()) {
    return small_m ? f16t::small_m_waves(cnt) : ((cnt <= 32U) ? 2U : ((cnt <= 64U) ? 4U : 8U));
}

inline void enqueue_planar_moe_w1_w2_x16(
    const std::uint8_t *w1_w, const std::uint8_t *w1_s,
    const std::uint8_t *w2_w, const std::uint8_t *w2_s,
    const _Float16 *z_x16, _Float16 *h_x16, float *moe_mixed,
    const unsigned *tok_idx, const float *tok_wts,
    unsigned cnt, unsigned latent, unsigned hidden,
    float clamp, float routed_scale, hipStream_t stream,
    bool small_m = smallm_tiles_enabled()) {
    if (small_m) {
        {
            const f16t::SmallMTilePlan pl = f16t::plan_small_m(hidden / 16U, cnt);
            dispatch_small_m_tc_waves(pl, [&](auto tc_tag, auto w_tag, unsigned cols, unsigned tile0) {
                constexpr unsigned TC = decltype(tc_tag)::value;
                constexpr unsigned W = decltype(w_tag)::value;
                PlanarMxfp4View v1{w1_w, w1_s, latent, hidden, hidden, cnt, hidden, tile0};
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<TC, W>),
                                     dim3(cols, pl.gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
            });
        }
        {
            const f16t::SmallMTilePlan pl = f16t::plan_small_m(latent / 16U, cnt);
            dispatch_small_m_tc_waves(pl, [&](auto tc_tag, auto w_tag, unsigned cols, unsigned tile0) {
                constexpr unsigned TC = decltype(tc_tag)::value;
                constexpr unsigned W = decltype(w_tag)::value;
                PlanarMxfp4View v2{w2_w, w2_s, hidden, latent, latent, cnt, latent, tile0};
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<TC, W>),
                                     dim3(cols, pl.gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            });
        }
        return;
    }
    // Note: core<TC> requires 32 * W >= 16 * TC stager threads (so TC=16 needs W>=8; W=2,4 use TC=4).
    if (cnt <= 32U) {
        constexpr unsigned W = 2U;
        const unsigned gx = (cnt + 16U * W - 1U) / (16U * W);
        {
            PlanarMxfp4View v1{w1_w, w1_s, latent, hidden, hidden, cnt, hidden, 0U};
            const unsigned cols = (hidden / 16U + 3U) / 4U;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
        }
        {
            PlanarMxfp4View v2{w2_w, w2_s, hidden, latent, latent, cnt, latent, 0U};
            const unsigned cols = (latent / 16U + 3U) / 4U;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
        }
    } else if (cnt <= 64U) {
        constexpr unsigned W = 4U;
        const unsigned gx = (cnt + 16U * W - 1U) / (16U * W);
        {
            PlanarMxfp4View v1{w1_w, w1_s, latent, hidden, hidden, cnt, hidden, 0U};
            const unsigned cols = (hidden / 16U + 3U) / 4U;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
        }
        {
            PlanarMxfp4View v2{w2_w, w2_s, hidden, latent, latent, cnt, latent, 0U};
            const unsigned cols = (latent / 16U + 3U) / 4U;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
        }
    } else if (cnt >= 256U) {
        constexpr unsigned W = 16U;
        const unsigned gx = (cnt + 16U * W - 1U) / (16U * W);
        {
            PlanarMxfp4View v1{w1_w, w1_s, latent, hidden, hidden, cnt, hidden, 0U};
            const f16t::Plan pl = f16t::plan(hidden / 16U, cnt, true);
            v1.tile0 = 0U;
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<16U, W>), dim3(pl.full, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
            v1.tile0 = 16U * pl.full;
            if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<1U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
            if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<2U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
            if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<4U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
        }
        {
            PlanarMxfp4View v2{w2_w, w2_s, hidden, latent, latent, cnt, latent, 0U};
            const f16t::Plan pl = f16t::plan(latent / 16U, cnt, true);
            v2.tile0 = 0U;
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<16U, W>), dim3(pl.full, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            v2.tile0 = 16U * pl.full;
            if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<1U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<2U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<4U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
        }
    } else {
        constexpr unsigned W = 8U;
        const unsigned gx = (cnt + 16U * W - 1U) / (16U * W);
        {
            PlanarMxfp4View v1{w1_w, w1_s, latent, hidden, hidden, cnt, hidden, 0U};
            const f16t::Plan pl = f16t::plan(hidden / 16U, cnt, true);
            v1.tile0 = 0U;
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<16U, W>), dim3(pl.full, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
            v1.tile0 = 16U * pl.full;
            if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<1U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
            if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<2U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
            if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w1_x16_kernel<4U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v1, z_x16, h_x16, clamp);
        }
        {
            PlanarMxfp4View v2{w2_w, w2_s, hidden, latent, latent, cnt, latent, 0U};
            const f16t::Plan pl = f16t::plan(latent / 16U, cnt, true);
            v2.tile0 = 0U;
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<16U, W>), dim3(pl.full, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            v2.tile0 = 16U * pl.full;
            if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<1U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<2U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (planar_w2_x16_kernel<4U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, v2, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
        }
    }
}

// ============================================================================
// 3b. Opt-in on-the-fly rotated IU4A4 (v_wmma_i32_16x16x16_iu4, 118.8 TOPS)
//     for Planar MXFP4+E8M0 routed MoE experts (zero extra persistent VRAM!).
//     Reuses strix::core::iu4a4_rot & strix::core::iu4a4_dense directly.
// ============================================================================
namespace iu4d = strix::core::iu4a4_dense;
namespace iu4r = strix::core::iu4a4_rot;

struct PlanarMxfp4RotSource {
    const std::uint8_t *weight; // [n][in/2] MXFP4 nibbles (lo = even k, hi = odd k)
    const std::uint8_t *scale;  // [n][in/32] E8M0 bytes
    unsigned in;
    __device__ __forceinline__ float requantise(unsigned col, unsigned b, unsigned n, std::uint8_t *dst) const {
        const unsigned k0 = b * iu4r::kBlock;
        const std::uint8_t *w_row = weight + std::size_t(col) * (in >> 1) + (k0 >> 1);
        const std::uint8_t *s_row = scale + std::size_t(col) * (in >> 5) + (k0 >> 5);
        float sc[4];
#pragma unroll
        for (unsigned g = 0; g < 4U; ++g) sc[g] = w4_e8m0_half(s_row[g]);
        const auto value = [&](unsigned i) -> float {
            const std::uint8_t byte = w_row[i >> 1];
            const unsigned nib = (i & 1U) ? (byte >> 4U) : (byte & 0xFU);
            return w4_e2m1_2x(nib) * sc[i >> 5];
        };
        return iu4r::requantise_values(value, b, col, n, dst);
    }
};

// Caller guarantees `scratch` is 256B-aligned and holds >=
//   align256(w1_code + w1_step + w2_code + w2_step + act_z + act_h) bytes.
//   (For kLatent=1536, kHidden=7168, weights total 11.16 MiB — fits easily in d_pf_w_bf16_!)
inline void enqueue_planar_moe_w1_w2_iu4a4(
    const std::uint8_t *w1_w, const std::uint8_t *w1_s,
    const std::uint8_t *w2_w, const std::uint8_t *w2_s,
    const float *z_gather, float *h_f32, float *moe_mixed,
    std::uint8_t *scratch,
    const unsigned *tok_idx, const float *tok_wts,
    unsigned cnt, unsigned latent, unsigned hidden,
    float clamp, float routed_scale, hipStream_t stream) {
    auto align256 = [](std::size_t n) { return (n + 255U) & ~std::size_t{255U}; };
    std::size_t off = 0U;
    auto take = [&](std::size_t bytes) -> std::uint8_t * {
        std::uint8_t *p = scratch + off;
        off += align256(bytes);
        return p;
    };

    auto *w1_codes = take(iu4d::weight_code_bytes(latent, hidden));
    auto *w1_steps = reinterpret_cast<float *>(take(iu4d::weight_step_bytes(latent, hidden)));
    auto *w2_codes = take(iu4d::weight_code_bytes(hidden, latent));
    auto *w2_steps = reinterpret_cast<float *>(take(iu4d::weight_step_bytes(hidden, latent)));

    const iu4d::Act act_z{
        take(iu4d::act_code_bytes(cnt, latent)),
        reinterpret_cast<std::uint32_t *>(take(iu4d::act_u_bytes(cnt, latent))),
        reinterpret_cast<float *>(take(iu4d::act_base_bytes(cnt))),
        cnt, latent,
    };
    const iu4d::Act act_h{
        take(iu4d::act_code_bytes(cnt, hidden)),
        reinterpret_cast<std::uint32_t *>(take(iu4d::act_u_bytes(cnt, hidden))),
        reinterpret_cast<float *>(take(iu4d::act_base_bytes(cnt))),
        cnt, hidden,
    };

    // 1. On-the-fly FWHT-128 requant of W1 and W2 + activation Z
    iu4d::enqueue_requantise_source(PlanarMxfp4RotSource{w1_w, w1_s, latent}, latent, hidden, w1_codes, w1_steps, stream);
    iu4d::enqueue_quantise(z_gather, latent, act_z, stream);
    iu4d::enqueue_requantise_source(PlanarMxfp4RotSource{w2_w, w2_s, hidden}, hidden, latent, w2_codes, w2_steps, stream);

    // 2. W1: v_wmma_i32_16x16x16_iu4 with fused clamp_relu2 epilogue -> h_f32 [cnt, hidden]
    const iu4d::Weights iw1{w1_codes, w1_steps, latent, hidden};
    iu4d::enqueue_gemm(iw1, act_z, iu4d::OutCols{h_f32, hidden, hidden / 16U}, stream,
                       ClampRelu2Store{h_f32, hidden, 0U, hidden, clamp});

    // 3. Quantise activated H [cnt, hidden] -> rotated IU4
    iu4d::enqueue_quantise(h_f32, hidden, act_h, stream);

    // 4. W2: v_wmma_i32_16x16x16_iu4 with fused weighted scatter-add epilogue -> moe_mixed
    const iu4d::Weights iw2{w2_codes, w2_steps, hidden, latent};
    iu4d::enqueue_gemm(iw2, act_h, iu4d::OutCols{nullptr, latent, latent / 16U}, stream,
                       WeightedScatterAddStore{moe_mixed, tok_idx, tok_wts, latent, 0U, latent, routed_scale});
}

// ============================================================================
// 4. Compact MXFP4+E8M0 W1/W2 (zero BF16 dequant!)
// ============================================================================
namespace rc = strix::moe::ragged;

template <unsigned Waves> struct CompactW1Mxfp4Cols {
    static constexpr unsigned kWaves = Waves;
    rc::CompactLayerView view;
    std::uint32_t expert_id, in, count, rows, tile0;
    __device__ __forceinline__ f16t::ColumnTile tile(unsigned i) const {
        const unsigned o = 16U * (tile0 + i);
        return {nullptr, nullptr, 0U, o < count};
    }
    struct Raw {
        std::uint32_t w[8];
        std::uint8_t s0, s1;
    };
    __device__ __forceinline__ Raw stage_load(unsigned tile, unsigned col, unsigned unit) const {
        const rc::ExpertMeta m = view.meta[expert_id];
        const unsigned o0 = 16U * (tile0 + tile) + col;
        const unsigned o = o0 < m.alive_count ? o0 : (m.alive_count ? m.alive_count - 1U : 0U);
        const unsigned g64 = unit >> 2;
        const unsigned groups64 = in >> 6;
        const std::size_t off64 = std::size_t(o) * groups64 + g64;
        const auto *wp = reinterpret_cast<const U4 *>(view.w1_w + m.w1_w_offset + off64 * 32U);
        const U4 w0 = *wp;
        const U4 w1 = *(wp + 1);
        Raw r;
        r.w[0] = w0[0]; r.w[1] = w0[1]; r.w[2] = w0[2]; r.w[3] = w0[3];
        r.w[4] = w1[0]; r.w[5] = w1[1]; r.w[6] = w1[2]; r.w[7] = w1[3];
        const std::size_t s_off = m.w1_s_offset + off64 * 2U;
        r.s0 = view.w1_s[s_off];
        r.s1 = view.w1_s[s_off + 1U];
        return r;
    }
    __device__ __forceinline__ void stage_decode(const Raw &raw, U4 *nb) const {
        Raw r = raw;
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) asm volatile("" : "+v"(r.w[q]));
        const bool f0 = (r.s0 >= 115U && r.s0 <= 139U);
        const bool f1 = (r.s1 >= 115U && r.s1 <= 139U);
        if (f0) {
            const std::uint32_t sh0 = std::uint32_t((r.s0 - 112U) << 10U);
            const Half2 s2_0 = __builtin_bit_cast(Half2, sh0 | (sh0 << 16U));
#pragma unroll
            for (unsigned q = 0; q < 4U; ++q) {
                U4 h;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) {
                    const std::uint32_t t = r.w[q] >> (8U * p);
                    const std::uint32_t bits = std::uint32_t(w4_e2m1_f16_bits(t & 0xFU)) |
                                               (std::uint32_t(w4_e2m1_f16_bits((t >> 4U) & 0xFU)) << 16U);
                    h[p] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(Half2, bits) * s2_0);
                }
                nb[q] = h;
            }
        } else {
            const float sc0 = w4_e8m0_half(r.s0);
#pragma unroll
            for (unsigned q = 0; q < 4U; ++q) {
                U4 h;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) h[p] = w4_mxfp4_pair_f16(r.w[q], p, sc0);
                nb[q] = h;
            }
        }
        if (f1) {
            const std::uint32_t sh1 = std::uint32_t((r.s1 - 112U) << 10U);
            const Half2 s2_1 = __builtin_bit_cast(Half2, sh1 | (sh1 << 16U));
#pragma unroll
            for (unsigned q = 4; q < 8U; ++q) {
                U4 h;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) {
                    const std::uint32_t t = r.w[q] >> (8U * p);
                    const std::uint32_t bits = std::uint32_t(w4_e2m1_f16_bits(t & 0xFU)) |
                                               (std::uint32_t(w4_e2m1_f16_bits((t >> 4U) & 0xFU)) << 16U);
                    h[p] = __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(Half2, bits) * s2_1);
                }
                nb[q] = h;
            }
        } else {
            const float sc1 = w4_e8m0_half(r.s1);
#pragma unroll
            for (unsigned q = 4; q < 8U; ++q) {
                U4 h;
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) h[p] = w4_mxfp4_pair_f16(r.w[q], p, sc1);
                nb[q] = h;
            }
        }
    }
    __device__ __forceinline__ void stage(unsigned tile, unsigned col, unsigned unit, U4 *nb) const {
        stage_decode(stage_load(tile, col, unit), nb);
    }
};

template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void compact_w1_x16_kernel(
    rc::CompactLayerView view, unsigned expert_id, unsigned in, unsigned alive, unsigned alive_pad, unsigned rows, unsigned tile0,
    const _Float16 *xt, _Float16 *h_x16, float clamp) {
    __shared__ f16t::Storage<TC> lds;
    f16t::core<TC>(nullptr, in, rows,
                   f16t::X16Cols<CompactW1Mxfp4Cols<Waves>>{{view, expert_id, in, alive_pad, rows, tile0}, xt, rows},
                   lds, ClampRelu2X16ZeroTailStore{h_x16, rows, alive, alive_pad, tile0, clamp});
}

// Compact W2: padded_in is rounded UP to a multiple of 128 so core<TC>'s in % 128 == 0 holds;
// padding nibbles beyond alive_count are already zero and s_alive_grp is filled monotonically
// through in_pad with alive - 1U, so no tail branch is needed.
// stage_load issues two aligned 16-byte U4 loads; stage_decode uses scalar uni() group checks
// (fast single-scale path when first == last in a sorted 8-nibble word).
template <unsigned Waves, unsigned TC = 1U> struct CompactW2Mxfp4Cols {
    static constexpr unsigned kWaves = Waves;
    std::uint32_t in_pad, count, rows, tile0;
    std::uint32_t row_bytes, s_stride;
    const std::uint8_t *w2_w_base = nullptr;
    const std::uint8_t *w2_s_base = nullptr;
    const std::uint8_t *s_alive_grp = nullptr;
    const std::uint8_t *s_w2_s = nullptr;
    unsigned s_w2_s_cols = 0U;
    __device__ __forceinline__ f16t::ColumnTile tile(unsigned i) const {
        const unsigned o = 16U * (tile0 + i);
        return {nullptr, nullptr, count, o < count};
    }
    struct Raw {
        std::uint32_t w[8];
        std::uint16_t row_idx;
        unsigned k0, o;
    };
    __device__ __forceinline__ Raw stage_load(unsigned tile, unsigned col, unsigned unit) const {
        const unsigned o0 = 16U * (tile0 + tile) + col;
        const unsigned o = o0 < count ? o0 : count - 1U;
        const unsigned k0 = unit * 16U;
        const std::uint8_t *w_row = w2_w_base + std::size_t(o) * row_bytes;
        Raw r;
        r.k0 = k0;
        r.o = o;
        r.row_idx = static_cast<std::uint16_t>(16U * (tile % TC) + col);
#pragma unroll
        for (unsigned b = 0; b < 2U; ++b) {
            const unsigned byte = (k0 >> 1) + 16U * b;
            U4 v{};
            if (byte < row_bytes) v = *reinterpret_cast<const U4 *>(w_row + byte);
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) r.w[4U * b + j] = v[j];
        }
        return r;
    }
    __device__ __forceinline__ void stage_decode(const Raw &raw, U4 *nb) const {
        Raw r = raw;
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) asm volatile("" : "+v"(r.w[q]));
        const std::uint8_t *row_lds = s_w2_s + std::size_t(r.row_idx) * s_w2_s_cols;
        const std::uint8_t *row_glb = w2_s_base + std::size_t(r.o) * s_stride;
        const auto scale = [&](unsigned g) __attribute__((always_inline)) -> float {
            return w4_e8m0_half(g < s_w2_s_cols ? row_lds[g] : __ldg(row_glb + g));
        };
#pragma unroll
        for (unsigned q = 0; q < 8U; ++q) {
            const auto *gp = reinterpret_cast<const std::uint32_t *>(s_alive_grp + r.k0 + 8U * q);
            const std::uint32_t g0 = f16t::detail::uni(gp[0]), g1 = f16t::detail::uni(gp[1]);
            U4 h;
            if ((g0 & 0xFFU) == (g1 >> 24U)) { // sorted groups: first == last means one scale
                const float sc = scale(g0 & 0xFFU);
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) h[p] = w4_mxfp4_pair_f16(r.w[q], p, sc);
            } else {
#pragma unroll
                for (unsigned p = 0; p < 4U; ++p) {
                    const std::uint32_t g = (p < 2U ? g0 : g1) >> (16U * (p & 1U));
                    const std::uint32_t t = r.w[q] >> (8U * p);
                    const _Float16 h0 = static_cast<_Float16>(w4_e2m1_2x(t & 0xFU) * scale(g & 0xFFU));
                    const _Float16 h1 = static_cast<_Float16>(w4_e2m1_2x((t >> 4U) & 0xFU) * scale((g >> 8U) & 0xFFU));
                    h[p] = __builtin_bit_cast(std::uint32_t, Half2{h0, h1});
                }
            }
            nb[q] = h;
        }
    }
    __device__ __forceinline__ void stage(unsigned tile, unsigned col, unsigned unit, U4 *nb) const {
        stage_decode(stage_load(tile, col, unit), nb);
    }
};

template <unsigned TC, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void compact_w2_x16_kernel(
    rc::CompactLayerView view, unsigned expert_id, unsigned in_pad, unsigned latent, unsigned rows, unsigned tile0,
    const _Float16 *xt, float *out, const unsigned *tok_idx, const float *tok_wts, float routed_scale) {
    // RDNA3 LDS budget:
    //   TC = 16: Storage<16> (36,864 B) + s_alive_grp (7,168 B) + s_w2_s (16*16*64  = 16,384 B) = 60,416 B < 64 KiB
    //   TC =  8: Storage<8>  (18,432 B) + s_alive_grp (7,168 B) + s_w2_s (16*8*224  = 28,672 B) = 54,272 B < 64 KiB
    //   TC =  4: Storage<4>  ( 9,216 B) + s_alive_grp (7,168 B) + s_w2_s (16*4*224  = 14,336 B) = 30,720 B < 32 KiB
    //   TC =  2: Storage<2>  ( 4,608 B) + s_alive_grp (7,168 B) + s_w2_s (16*2*224  =  7,168 B) = 18,944 B < 32 KiB
    //   TC =  1: Storage<1>  ( 2,304 B) + s_alive_grp (7,168 B) + s_w2_s (16*1*224  =  3,584 B) = 13,056 B < 32 KiB
    constexpr unsigned kMaxAliveLds = 7168U;
    constexpr unsigned kMaxW2ScaleCols = (TC <= 8U) ? 224U : 64U;
    constexpr unsigned kMaxW2ScalesLds = 16U * TC * kMaxW2ScaleCols;
    static_assert(sizeof(f16t::Storage<TC>) + kMaxAliveLds + kMaxW2ScalesLds <= ((TC <= 4U) ? 32768U : 65536U),
                  "compact_w2_x16_kernel LDS budget exceeded");
    __shared__ f16t::Storage<TC> lds;
    alignas(16) __shared__ std::uint8_t s_alive_grp[kMaxAliveLds];
    __shared__ std::uint8_t s_w2_s[kMaxW2ScalesLds];

    const rc::ExpertMeta m = view.meta[expert_id];
    const unsigned alive = m.alive_count;
    if (alive == 0U) return;
    const unsigned row_bytes = m.padded_count >> 1;
    const unsigned G = view.geom.group_size;
    const unsigned s_stride = view.geom.hidden / G;
    const unsigned lds_s_cols = (s_stride < kMaxW2ScaleCols) ? s_stride : kMaxW2ScaleCols;
    for (unsigned i = threadIdx.x; i < in_pad; i += 32U * Waves) {
        const unsigned k = m.alive_offset + (i < alive ? i : alive - 1U);
        s_alive_grp[i] = view.alive_grp ? view.alive_grp[k] : std::uint8_t(view.alive_idx[k] / G);
    }
    if (lds_s_cols > 0U) {
        const unsigned cblock = f16t::kColumnFast<f16t::X16Cols<CompactW2Mxfp4Cols<Waves, TC>>> ? blockIdx.x : blockIdx.y;
        const unsigned n_rows = 16U * TC;
        const unsigned total = n_rows * lds_s_cols;
        const std::uint8_t *w2s_base = view.w2_s + m.w2_s_offset;
        for (unsigned i = threadIdx.x; i < total; i += 32U * Waves) {
            const unsigned r = i / lds_s_cols;
            const unsigned g = i - r * lds_s_cols;
            const unsigned o0 = 16U * (tile0 + cblock * TC) + r;
            const unsigned o = o0 < latent ? o0 : latent - 1U;
            s_w2_s[i] = w2s_base[std::size_t(o) * s_stride + g];
        }
    }
    __syncthreads();

    f16t::core<TC>(nullptr, in_pad, rows,
                   f16t::X16Cols<CompactW2Mxfp4Cols<Waves, TC>>{
                       {in_pad, latent, rows, tile0,
                        row_bytes, s_stride,
                        view.w2_w + m.w2_w_offset,
                        view.w2_s + m.w2_s_offset,
                        s_alive_grp,
                        s_w2_s,
                        lds_s_cols},
                       xt, rows},
                   lds, WeightedScatterAddStore{out, tok_idx, tok_wts, latent, tile0, latent, routed_scale});
}

inline void enqueue_compact_moe_w1_w2_x16(
    const rc::CompactLayerView &view, unsigned expert_id, unsigned alive,
    const _Float16 *z_x16, _Float16 *h_x16, float *moe_mixed,
    const unsigned *tok_idx, const float *tok_wts,
    unsigned cnt, unsigned latent,
    float clamp, float routed_scale, hipStream_t stream,
    bool small_m = smallm_tiles_enabled()) {
    if (alive == 0U) return;
    const unsigned alive_pad128 = (alive + 127U) & ~127U;
    if (alive_pad128 > 7168U ||
        view.geom.group_size == 0U ||
        (view.geom.hidden / view.geom.group_size) > 256U ||
        (view.geom.align_pad % 32U) != 0U) {
        throw std::invalid_argument(
            "enqueue_compact_moe_w1_w2_x16: requires alive_pad128 <= 7168, "
            "hidden/group_size <= 256, and align_pad % 32 == 0");
    }
    if (small_m) {
        {
            const f16t::SmallMTilePlan pl = f16t::plan_small_m(alive_pad128 / 16U, cnt);
            dispatch_small_m_tc_waves(pl, [&](auto tc_tag, auto w_tag, unsigned cols, unsigned tile0) {
                constexpr unsigned TC = decltype(tc_tag)::value;
                constexpr unsigned W = decltype(w_tag)::value;
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<TC, W>),
                                     dim3(cols, pl.gx), dim3(32U * W), 0, stream,
                                     view, expert_id, latent, alive, alive_pad128, cnt, tile0, z_x16, h_x16, clamp);
            });
        }
        {
            const f16t::SmallMTilePlan pl = f16t::plan_small_m(latent / 16U, cnt);
            dispatch_small_m_tc_waves(pl, [&](auto tc_tag, auto w_tag, unsigned cols, unsigned tile0) {
                constexpr unsigned TC = decltype(tc_tag)::value;
                constexpr unsigned W = decltype(w_tag)::value;
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<TC, W>),
                                     dim3(cols, pl.gx), dim3(32U * W), 0, stream,
                                     view, expert_id, alive_pad128, latent, cnt, tile0, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            });
        }
        return;
    }
    if (cnt <= 32U) {
        constexpr unsigned W = 2U;
        const unsigned gx = (cnt + 16U * W - 1U) / (16U * W);
        {
            const unsigned cols = (alive_pad128 / 16U + 3U) / 4U;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, 0U, z_x16, h_x16, clamp);
        }
        {
            const unsigned cols = (latent / 16U + 3U) / 4U;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, 0U, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
        }
    } else if (cnt <= 64U) {
        constexpr unsigned W = 4U;
        const unsigned gx = (cnt + 16U * W - 1U) / (16U * W);
        {
            const unsigned cols = (alive_pad128 / 16U + 3U) / 4U;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, 0U, z_x16, h_x16, clamp);
        }
        {
            const unsigned cols = (latent / 16U + 3U) / 4U;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<4U, W>), dim3(cols, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, 0U, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
        }
    } else if (cnt >= 256U) {
        constexpr unsigned W = 16U;
        const unsigned gx = (cnt + 16U * W - 1U) / (16U * W);
        {
            const f16t::Plan pl = f16t::plan(alive_pad128 / 16U, cnt, true);
            unsigned tile0 = 0U;
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<16U, W>), dim3(pl.full, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, tile0, z_x16, h_x16, clamp);
            tile0 = 16U * pl.full;
            if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<1U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, tile0, z_x16, h_x16, clamp);
            if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<2U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, tile0, z_x16, h_x16, clamp);
            if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<4U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, tile0, z_x16, h_x16, clamp);
        }
        {
            const f16t::Plan pl = f16t::plan(latent / 16U, cnt, true);
            unsigned tile0 = 0U;
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<16U, W>), dim3(pl.full, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, tile0, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            tile0 = 16U * pl.full;
            if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<1U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, tile0, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<2U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, tile0, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<4U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, tile0, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
        }
    } else {
        constexpr unsigned W = 8U;
        const unsigned gx = (cnt + 16U * W - 1U) / (16U * W);
        {
            const f16t::Plan pl = f16t::plan(alive_pad128 / 16U, cnt, true);
            unsigned tile0 = 0U;
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<16U, W>), dim3(pl.full, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, tile0, z_x16, h_x16, clamp);
            tile0 = 16U * pl.full;
            if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<1U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, tile0, z_x16, h_x16, clamp);
            if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<2U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, tile0, z_x16, h_x16, clamp);
            if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w1_x16_kernel<4U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, latent, alive, alive_pad128, cnt, tile0, z_x16, h_x16, clamp);
        }
        {
            const f16t::Plan pl = f16t::plan(latent / 16U, cnt, true);
            unsigned tile0 = 0U;
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<16U, W>), dim3(pl.full, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, tile0, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            tile0 = 16U * pl.full;
            if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<1U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, tile0, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<2U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, tile0, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
            if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (compact_w2_x16_kernel<4U, W>), dim3(pl.gy, gx), dim3(32U * W), 0, stream, view, expert_id, alive_pad128, latent, cnt, tile0, h_x16, moe_mixed, tok_idx, tok_wts, routed_scale);
        }
    }
}

} // namespace strix::nemochonk::flash_w4a16

#endif // defined(__HIPCC__)
