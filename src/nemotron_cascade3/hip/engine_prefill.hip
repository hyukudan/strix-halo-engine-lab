#include "engine_internal.hpp"

#include "strix/env_flags.hpp"

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
#include "strix/hip/legacy_intrinsics.hpp"
#include "attn_core/dense_flash_prefill.hpp"
#include "moe_core/hip_router_f16_wmma.hpp"
#include "moe_iu4a4_turbo.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strix::nemotron_cascade3::hip_detail {
namespace {

// ============================================================================
// Small-M / General Fallback Multi-Row GEMM (SoA Q8_0 / INT4 / FP16 / BF16)
// ============================================================================

template <bool AIsFp16>
__device__ __forceinline__ float load_a16_as_f32(const std::uint16_t* a_16, std::size_t idx) noexcept {
    if constexpr (AIsFp16) {
        return c3_fp16_to_f32(a_16[idx]);
    } else {
        return c3_bf16_to_f32(a_16[idx]);
    }
}

template <WeightFormat Fmt, GemmEpilogue Epilogue>
__global__ __launch_bounds__(128) void matrix_gemm_small_m_kernel(
    const std::uint16_t* __restrict__ a_16, std::uint32_t a_row_stride,
    const std::uint8_t* __restrict__ w_data, const std::uint16_t* __restrict__ w_scales,
    std::size_t w_row_bytes, std::size_t w_scale_elems,
    float* __restrict__ c_f32, std::uint16_t* __restrict__ c_16,
    std::uint32_t M, std::uint32_t N, std::uint32_t K) {
    constexpr bool kAIsFp16 = (Fmt != WeightFormat::bf16);
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t col = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (col >= N || row >= M) return;

    const std::uint32_t eff_a_stride = (a_row_stride != 0U) ? a_row_stride : K;
    const std::size_t a_row_off = static_cast<std::size_t>(row) * eff_a_stride;
    const std::uint8_t* w_row = w_data + static_cast<std::size_t>(col) * w_row_bytes;
    const std::uint16_t* s_row = w_scales ? (w_scales + static_cast<std::size_t>(col) * w_scale_elems) : nullptr;

    float acc = 0.0f;
    if constexpr (Fmt == WeightFormat::bf16) {
        const auto* wb = reinterpret_cast<const std::uint16_t*>(w_row);
        for (std::uint32_t k = lane; k < K; k += 32U) {
            acc = fmaf(c3_bf16_to_f32(wb[k]), load_a16_as_f32<kAIsFp16>(a_16, a_row_off + k), acc);
        }
    } else if constexpr (Fmt == WeightFormat::fp16) {
        const auto* wh = reinterpret_cast<const std::uint16_t*>(w_row);
        for (std::uint32_t k = lane; k < K; k += 32U) {
            acc = fmaf(c3_fp16_to_f32(wh[k]), load_a16_as_f32<kAIsFp16>(a_16, a_row_off + k), acc);
        }
    } else if constexpr (Fmt == WeightFormat::q8_0) {
        const std::uint32_t num_blocks = K >> 5U;
        for (std::uint32_t blk = 0U; blk < num_blocks; ++blk) {
            const float d = c3_fp16_to_f32(s_row[blk]);
            const auto q = static_cast<std::int8_t>(w_row[blk * 32U + lane]);
            acc = fmaf(d * static_cast<float>(q), load_a16_as_f32<kAIsFp16>(a_16, a_row_off + blk * 32U + lane), acc);
        }
    } else {
        const std::uint32_t num_blocks = K >> 5U;
        for (std::uint32_t blk = 0U; blk < num_blocks; ++blk) {
            const float d = c3_fp16_to_f32(s_row[blk]);
            const std::uint8_t p = w_row[blk * 16U + (lane >> 1U)];
            const int q = ((lane & 1U) == 0U) ? static_cast<int>(p & 0x0FU) : static_cast<int>(p >> 4U);
            acc = fmaf(d * static_cast<float>(q - 8), load_a16_as_f32<kAIsFp16>(a_16, a_row_off + blk * 32U + lane), acc);
        }
    }

    acc = c3_wave32_sum(acc);
    if (lane == 0U) {
        const std::size_t idx = static_cast<std::size_t>(row) * N + col;
        if constexpr (Epilogue == GemmEpilogue::add_inplace) {
            c_f32[idx] += acc;
        } else if constexpr (Epilogue == GemmEpilogue::relu2_to_16) {
            const float r = c3_relu2(acc);
            c_16[idx] = kAIsFp16 ? c3_f32_to_fp16(r) : c3_f32_to_bf16(r);
        } else {
            c_f32[idx] = acc;
        }
    }
}

// ============================================================================
// High-Throughput gfx1151 Wave32 WMMA Tiled GEMM:
//   - BK=64, 128x128, WavesM=2, WavesN=2 (4x4 = 16 tiles/wave = 64 WMMAs/stage,
//     matching shared src/core/f16_dense_tall.hpp):
//     * Unconditional clamped prefetch (zero divergent s_waitcnt vmcnt stalls)
//     * uint32x8 Frag (eliminates gfx1151 true16 repack VALUs)
//     * live_n_tiles column guard (skips dead column WMMAs on N=1856/928/5152)
//     * Zero cross-lane __shfl for Q8_0 / INT4 (1 thread owns full K=64 = 2 blocks)
//   - BK=32 fallback for K % 64 == 32 or small M/tail tiles (32x64, 64x128, 32x128)
//   - Optional RowLayout-dealiased a_row_stride & fused weighted_atomic_add epilogue
// ============================================================================

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)

using Frag32x8 = std::uint32_t __attribute__((ext_vector_type(8), aligned(16)));

__device__ __forceinline__ Frag32x8 load_frag32x8(const std::uint32_t* p) noexcept {
    struct { uint4 l, h; } v{*reinterpret_cast<const uint4*>(p), *reinterpret_cast<const uint4*>(p + 4U)};
    return __builtin_bit_cast(Frag32x8, v);
}

template <::strix::attn_core::tile::Operand O>
__device__ __forceinline__ ::strix::attn_core::tile::Acc mma_u32x8(
    Frag32x8 a, Frag32x8 b, ::strix::attn_core::tile::Acc c) noexcept {
    return ::strix::attn_core::tile::mma<O>(
        __builtin_bit_cast(::strix::attn_core::tile::Frag, a),
        __builtin_bit_cast(::strix::attn_core::tile::Frag, b), c);
}

template <WeightFormat Fmt>
struct StageWReg {
    uint4 b0, b1;
    uint2 q4;
    std::uint32_t scale_bits;
};

template <WeightFormat Fmt>
struct StageWReg64 {
    uint4 q[8];         // bf16/fp16 uses q[0..7], q8_0 uses q[0..3], int4 uses q[0..1]
    std::uint16_t s0;   // scale for k0..k0+31
    std::uint16_t s1;   // scale for k0+32..k0+63
};

template <WeightFormat Fmt>
__device__ __forceinline__ StageWReg64<Fmt> load_w_k64(const std::uint8_t* w_row, const std::uint16_t* s_row,
                                                       std::uint32_t k0) noexcept {
    StageWReg64<Fmt> r{};
    if constexpr (Fmt == WeightFormat::bf16 || Fmt == WeightFormat::fp16) {
        const auto* wp = reinterpret_cast<const uint4*>(w_row + static_cast<std::size_t>(k0) * 2U);
#pragma unroll
        for (std::uint32_t p = 0U; p < 8U; ++p) r.q[p] = wp[p];
    } else if constexpr (Fmt == WeightFormat::q8_0) {
        const auto* wp = reinterpret_cast<const uint4*>(w_row + static_cast<std::size_t>(k0));
#pragma unroll
        for (std::uint32_t p = 0U; p < 4U; ++p) r.q[p] = wp[p];
        const std::uint32_t blk = k0 >> 5U;
        r.s0 = s_row[blk];
        r.s1 = s_row[blk + 1U];
    } else {
        const auto* wp = reinterpret_cast<const uint4*>(w_row + static_cast<std::size_t>(k0 >> 1U));
        r.q[0] = wp[0];
        r.q[1] = wp[1];
        const std::uint32_t blk = k0 >> 5U;
        r.s0 = s_row[blk];
        r.s1 = s_row[blk + 1U];
    }
    return r;
}

template <WeightFormat Fmt>
__device__ __forceinline__ void publish_w_k64(const StageWReg64<Fmt>& raw, std::uint32_t* lds_dst) noexcept {
    if constexpr (Fmt == WeightFormat::bf16 || Fmt == WeightFormat::fp16) {
#pragma unroll
        for (std::uint32_t p = 0U; p < 8U; ++p) {
            *reinterpret_cast<uint4*>(lds_dst + p * 4U) = raw.q[p];
        }
    } else if constexpr (Fmt == WeightFormat::q8_0) {
        const std::uint32_t sc0 = raw.s0;
        const std::uint32_t sc1 = raw.s1;
        const Half2 scale2[2] = {
            __builtin_bit_cast(Half2, sc0 | (sc0 << 16U)),
            __builtin_bit_cast(Half2, sc1 | (sc1 << 16U)),
        };
#pragma unroll
        for (std::uint32_t b = 0U; b < 2U; ++b) {
            const Half2 s2 = scale2[b];
#pragma unroll
            for (std::uint32_t h = 0U; h < 2U; ++h) {
                const uint4 q = raw.q[b * 2U + h];
                const std::uint32_t x0 = q.x ^ 0x80808080U;
                const std::uint32_t x1 = q.y ^ 0x80808080U;
                const std::uint32_t x2 = q.z ^ 0x80808080U;
                const std::uint32_t x3 = q.w ^ 0x80808080U;
                uint4 w0, w1;
                w0.x = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(x0, 0U) * s2);
                w0.y = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(x0, 1U) * s2);
                w0.z = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(x1, 0U) * s2);
                w0.w = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(x1, 1U) * s2);
                w1.x = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(x2, 0U) * s2);
                w1.y = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(x2, 1U) * s2);
                w1.z = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(x3, 0U) * s2);
                w1.w = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(x3, 1U) * s2);
                *reinterpret_cast<uint4*>(lds_dst + (b * 16U + h * 8U)) = w0;
                *reinterpret_cast<uint4*>(lds_dst + (b * 16U + h * 8U + 4U)) = w1;
            }
        }
    } else {
        const std::uint32_t sc0 = raw.s0;
        const std::uint32_t sc1 = raw.s1;
        const Half2 scale2[2] = {
            __builtin_bit_cast(Half2, sc0 | (sc0 << 16U)),
            __builtin_bit_cast(Half2, sc1 | (sc1 << 16U)),
        };
#pragma unroll
        for (std::uint32_t b = 0U; b < 2U; ++b) {
            const Half2 s2 = scale2[b];
            const uint4 q = raw.q[b];
            uint4 w0, w1, w2, w3;
            w0.x = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.x, 0U) * s2);
            w0.y = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.x, 1U) * s2);
            w0.z = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.x, 2U) * s2);
            w0.w = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.x, 3U) * s2);
            w1.x = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.y, 0U) * s2);
            w1.y = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.y, 1U) * s2);
            w1.z = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.y, 2U) * s2);
            w1.w = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.y, 3U) * s2);
            w2.x = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.z, 0U) * s2);
            w2.y = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.z, 1U) * s2);
            w2.z = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.z, 2U) * s2);
            w2.w = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.z, 3U) * s2);
            w3.x = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.w, 0U) * s2);
            w3.y = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.w, 1U) * s2);
            w3.z = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.w, 2U) * s2);
            w3.w = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.w, 3U) * s2);
            *reinterpret_cast<uint4*>(lds_dst + (b * 16U + 0U)) = w0;
            *reinterpret_cast<uint4*>(lds_dst + (b * 16U + 4U)) = w1;
            *reinterpret_cast<uint4*>(lds_dst + (b * 16U + 8U)) = w2;
            *reinterpret_cast<uint4*>(lds_dst + (b * 16U + 12U)) = w3;
        }
    }
}

template <WeightFormat Fmt, std::uint32_t BM, std::uint32_t BN, std::uint32_t WavesM, std::uint32_t WavesN,
          bool IndexedA, GemmEpilogue Epilogue>
__device__ __forceinline__ void wmma_bk64_tile_body(
    const std::uint16_t* __restrict__ a_16, std::uint32_t a_row_stride,
    const std::uint32_t* __restrict__ sorted_tok_idx,
    const float* __restrict__ sorted_weights,
    const std::uint8_t* __restrict__ w_data, const std::uint16_t* __restrict__ w_scales,
    std::size_t w_row_bytes, std::size_t w_scale_elems,
    float* __restrict__ c_f32, std::uint16_t* __restrict__ c_16,
    std::uint32_t r0, std::uint32_t row_cnt, std::uint32_t c0,
    std::uint32_t N, std::uint32_t K) noexcept {
    constexpr std::uint32_t kThreads = (WavesM * WavesN) * 32U;
    constexpr std::uint32_t kRowTiles = BM / (WavesM * 16U);
    constexpr std::uint32_t kColTiles = BN / (WavesN * 16U);
    constexpr std::uint32_t kLdsPitch = 36U;  // 32 dwords (64 halves) + 4 pad dwords = 144 B (bank-conflict free)
    constexpr auto kOp = (Fmt == WeightFormat::bf16) ? ::strix::attn_core::tile::Operand::bf16
                                                     : ::strix::attn_core::tile::Operand::f16;
    static_assert(kThreads == BM && kThreads == BN, "1 thread stages 1 full K=64 row of A and 1 full K=64 col of B");

    __shared__ __align__(16) std::uint32_t a_lds[BM][kLdsPitch];
    __shared__ __align__(16) std::uint32_t b_lds[BN][kLdsPitch];

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t wm = wave % WavesM;
    const std::uint32_t wn = wave / WavesM;

    const std::uint32_t eff_a_stride = (a_row_stride != 0U) ? a_row_stride : K;
    const bool a_valid = (tid < row_cnt);
    const std::uint32_t a_src_row = a_valid ? (IndexedA ? sorted_tok_idx[r0 + tid] : (r0 + tid)) : 0U;
    const std::uint16_t* a_row_ptr = a_16 + static_cast<std::size_t>(a_src_row) * eff_a_stride;

    const std::uint32_t gc = c0 + tid;
    const bool b_valid = (gc < N);
    const std::uint32_t b_safe_gc = b_valid ? gc : 0U;
    const std::uint8_t* w_row_ptr = w_data + static_cast<std::size_t>(b_safe_gc) * w_row_bytes;
    const std::uint16_t* s_row_ptr = (w_scales != nullptr) ? (w_scales + static_cast<std::size_t>(b_safe_gc) * w_scale_elems) : nullptr;

    ::strix::attn_core::tile::Acc acc[kRowTiles][kColTiles];
#pragma unroll
    for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
#pragma unroll
        for (std::uint32_t j = 0U; j < kColTiles; ++j) {
            acc[i][j] = ::strix::attn_core::tile::acc_zero();
        }
    }

    uint4 ra[8];
    StageWReg64<Fmt> rb{};

    auto load_stage = [&](std::uint32_t k0) __attribute__((always_inline)) {
        const auto* ap = reinterpret_cast<const uint4*>(a_row_ptr + k0);
#pragma unroll
        for (std::uint32_t p = 0U; p < 8U; ++p) ra[p] = ap[p];
        rb = load_w_k64<Fmt>(w_row_ptr, s_row_ptr, k0);
    };

    auto publish_stage = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (std::uint32_t p = 0U; p < 8U; ++p) {
            *reinterpret_cast<uint4*>(&a_lds[tid][p * 4U]) = ra[p];
        }
        publish_w_k64<Fmt>(rb, &b_lds[tid][0]);
    };

    const std::uint32_t wave_row0 = wm * (kRowTiles * 16U);
    const std::uint32_t wave_col0 = wn * (kColTiles * 16U);
    const std::uint32_t live_m_tiles =
        (wave_row0 >= row_cnt) ? 0U : (((row_cnt - wave_row0) >= kRowTiles * 16U) ? kRowTiles : ((row_cnt - wave_row0 + 15U) >> 4U));
    const std::uint32_t col_cnt = (c0 < N) ? (((N - c0) < BN) ? (N - c0) : BN) : 0U;
    const std::uint32_t live_n_tiles =
        (wave_col0 >= col_cnt) ? 0U : (((col_cnt - wave_col0) >= kColTiles * 16U) ? kColTiles : ((col_cnt - wave_col0 + 15U) >> 4U));

    load_stage(0U);
    for (std::uint32_t k0 = 0U; k0 < K; k0 += 64U) {
        if (k0 > 0U) __syncthreads();
        publish_stage();
        __syncthreads();
        // Unconditional clamped prefetch eliminates divergent s_waitcnt vmcnt(0) stalls.
        const std::uint32_t k_next = (k0 + 64U < K) ? (k0 + 64U) : k0;
        load_stage(k_next);
        if (live_m_tiles == 0U || live_n_tiles == 0U) continue;

        const std::uint32_t l16 = lane & 15U;
#pragma unroll
        for (std::uint32_t u = 0U; u < 4U; ++u) {
            Frag32x8 fa[kRowTiles];
            Frag32x8 fb[kColTiles];
#pragma unroll
            for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
                if (i < live_m_tiles) {
                    fa[i] = load_frag32x8(&a_lds[wave_row0 + i * 16U + l16][u * 8U]);
                }
            }
#pragma unroll
            for (std::uint32_t j = 0U; j < kColTiles; ++j) {
                if (j < live_n_tiles) {
                    fb[j] = load_frag32x8(&b_lds[wave_col0 + j * 16U + l16][u * 8U]);
                }
            }
#pragma unroll
            for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
                if (i < live_m_tiles) {
#pragma unroll
                    for (std::uint32_t j = 0U; j < kColTiles; ++j) {
                        if (j < live_n_tiles) {
                            acc[i][j] = mma_u32x8<kOp>(fa[i], fb[j], acc[i][j]);
                        }
                    }
                }
            }
        }
    }

    const std::uint32_t half_wave = lane >> 4U;
    const std::uint32_t lane16 = lane & 15U;
#pragma unroll
    for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
        if (i >= live_m_tiles) break;
#pragma unroll
        for (std::uint32_t e = 0U; e < 8U; ++e) {
            const std::uint32_t r_loc = wave_row0 + i * 16U + 2U * e + half_wave;
            if (r_loc >= row_cnt) continue;
            const std::uint32_t r_idx = r0 + r_loc;
            std::size_t dst_row_off = 0U;
            float row_wt = 1.0f;
            if constexpr (Epilogue == GemmEpilogue::weighted_atomic_add) {
                dst_row_off = static_cast<std::size_t>(sorted_tok_idx[r_idx]) * N;
                row_wt = sorted_weights[r_idx];
            } else {
                dst_row_off = static_cast<std::size_t>(r_idx) * N;
            }
#pragma unroll
            for (std::uint32_t j = 0U; j < kColTiles; ++j) {
                if (j >= live_n_tiles) break;
                const std::uint32_t c = c0 + wave_col0 + j * 16U + lane16;
                if (c < N) {
                    const std::size_t dst_idx = dst_row_off + c;
                    const float val = acc[i][j][e];
                    if constexpr (Epilogue == GemmEpilogue::add_inplace) {
                        c_f32[dst_idx] += val;
                    } else if constexpr (Epilogue == GemmEpilogue::weighted_atomic_add) {
                        atomicAdd(&c_f32[dst_idx], val * row_wt);
                    } else if constexpr (Epilogue == GemmEpilogue::relu2_to_16) {
                        const float r = c3_relu2(val);
                        c_16[dst_idx] = (Fmt == WeightFormat::bf16) ? c3_f32_to_bf16(r) : c3_f32_to_fp16(r);
                    } else {
                        c_f32[dst_idx] = val;
                    }
                }
            }
        }
    }
}

template <WeightFormat Fmt>
__device__ __forceinline__ StageWReg<Fmt> load_w_k16(const std::uint8_t* w_row, const std::uint16_t* s_row,
                                                     std::uint32_t k0, std::uint32_t half) noexcept {
    StageWReg<Fmt> r{};
    if constexpr (Fmt == WeightFormat::bf16 || Fmt == WeightFormat::fp16) {
        const auto* wp = reinterpret_cast<const uint4*>(w_row + static_cast<std::size_t>(k0 + half * 16U) * 2U);
        r.b0 = wp[0];
        r.b1 = wp[1];
    } else if constexpr (Fmt == WeightFormat::q8_0) {
        r.b0 = *reinterpret_cast<const uint4*>(w_row + static_cast<std::size_t>(k0 + half * 16U));
        r.scale_bits = (half == 0U) ? static_cast<std::uint32_t>(s_row[k0 >> 5U]) : 0U;
    } else {
        r.q4 = *reinterpret_cast<const uint2*>(w_row + static_cast<std::size_t>((k0 + half * 16U) >> 1U));
        r.scale_bits = (half == 0U) ? static_cast<std::uint32_t>(s_row[k0 >> 5U]) : 0U;
    }
    return r;
}

template <WeightFormat Fmt>
__device__ __forceinline__ void publish_w_k16(const StageWReg<Fmt>& raw, std::uint32_t lane,
                                              std::uint32_t* lds_dst) noexcept {
    if constexpr (Fmt == WeightFormat::bf16 || Fmt == WeightFormat::fp16) {
        *reinterpret_cast<uint4*>(lds_dst) = raw.b0;
        *reinterpret_cast<uint4*>(lds_dst + 4U) = raw.b1;
    } else if constexpr (Fmt == WeightFormat::q8_0) {
        uint4 q = raw.b0;
        std::uint32_t sc = raw.scale_bits;
        asm volatile("" : "+v"(q.x), "+v"(q.y), "+v"(q.z), "+v"(q.w), "+v"(sc));
        const std::uint32_t s_shared = static_cast<std::uint32_t>(__shfl(static_cast<int>(sc), static_cast<int>(lane & ~1U), 32));
        const Half2 scale2 = __builtin_bit_cast(Half2, s_shared | (s_shared << 16U));

        const std::uint32_t b0 = q.x ^ 0x80808080U;
        const std::uint32_t b1 = q.y ^ 0x80808080U;
        const std::uint32_t b2 = q.z ^ 0x80808080U;
        const std::uint32_t b3 = q.w ^ 0x80808080U;
        uint4 w0, w1;
        w0.x = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(b0, 0U) * scale2);
        w0.y = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(b0, 1U) * scale2);
        w0.z = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(b1, 0U) * scale2);
        w0.w = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(b1, 1U) * scale2);
        w1.x = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(b2, 0U) * scale2);
        w1.y = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(b2, 1U) * scale2);
        w1.z = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(b3, 0U) * scale2);
        w1.w = __builtin_bit_cast(std::uint32_t, c3_q8_pair_to_half2(b3, 1U) * scale2);
        *reinterpret_cast<uint4*>(lds_dst) = w0;
        *reinterpret_cast<uint4*>(lds_dst + 4U) = w1;
    } else {
        uint2 q = raw.q4;
        std::uint32_t sc = raw.scale_bits;
        asm volatile("" : "+v"(q.x), "+v"(q.y), "+v"(sc));
        const std::uint32_t s_shared = static_cast<std::uint32_t>(__shfl(static_cast<int>(sc), static_cast<int>(lane & ~1U), 32));
        const Half2 scale2 = __builtin_bit_cast(Half2, s_shared | (s_shared << 16U));

        uint4 w0, w1;
        w0.x = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.x, 0U) * scale2);
        w0.y = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.x, 1U) * scale2);
        w0.z = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.x, 2U) * scale2);
        w0.w = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.x, 3U) * scale2);
        w1.x = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.y, 0U) * scale2);
        w1.y = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.y, 1U) * scale2);
        w1.z = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.y, 2U) * scale2);
        w1.w = __builtin_bit_cast(std::uint32_t, c3_int4_byte_to_half2(q.y, 3U) * scale2);
        *reinterpret_cast<uint4*>(lds_dst) = w0;
        *reinterpret_cast<uint4*>(lds_dst + 4U) = w1;
    }
}

template <WeightFormat Fmt, std::uint32_t BM, std::uint32_t BN, std::uint32_t WavesM, std::uint32_t WavesN,
          bool IndexedA, GemmEpilogue Epilogue>
__device__ __forceinline__ void wmma_bk32_tile_body(
    const std::uint16_t* __restrict__ a_16, std::uint32_t a_row_stride,
    const std::uint32_t* __restrict__ sorted_tok_idx,
    const float* __restrict__ sorted_weights,
    const std::uint8_t* __restrict__ w_data, const std::uint16_t* __restrict__ w_scales,
    std::size_t w_row_bytes, std::size_t w_scale_elems,
    float* __restrict__ c_f32, std::uint16_t* __restrict__ c_16,
    std::uint32_t r0, std::uint32_t row_cnt, std::uint32_t c0,
    std::uint32_t N, std::uint32_t K) noexcept {
    constexpr std::uint32_t kThreads = (WavesM * WavesN) * 32U;
    constexpr std::uint32_t kRowTiles = BM / (WavesM * 16U);
    constexpr std::uint32_t kColTiles = BN / (WavesN * 16U);
    constexpr std::uint32_t kLdsPitch = 20U;  // 16 dwords (32 halves) + 4 pad dwords = 80B (16B aligned, bank-conflict free)
    constexpr auto kOp = (Fmt == WeightFormat::bf16) ? ::strix::attn_core::tile::Operand::bf16
                                                     : ::strix::attn_core::tile::Operand::f16;
    static_assert(kThreads == BN * 2U, "Each thread stages one K16 half of one B column");
    static_assert(BM * 2U <= kThreads, "Threads >= BM * 2 so A fits in one K16 load per active thread");

    __shared__ __align__(16) std::uint32_t a_lds[BM][kLdsPitch];
    __shared__ __align__(16) std::uint32_t b_lds[BN][kLdsPitch];

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t wm = wave % WavesM;
    const std::uint32_t wn = wave / WavesM;

    const std::uint32_t eff_a_stride = (a_row_stride != 0U) ? a_row_stride : K;
    const std::uint32_t ar = tid >> 1U;
    const std::uint32_t half = tid & 1U;
    const bool a_active = (ar < BM);
    const bool a_valid = a_active && (ar < row_cnt);
    const std::uint32_t a_src_row = a_valid ? (IndexedA ? sorted_tok_idx[r0 + ar] : (r0 + ar)) : 0U;
    const std::uint16_t* a_row_ptr = a_16 + static_cast<std::size_t>(a_src_row) * eff_a_stride;

    const std::uint32_t gc = c0 + ar;
    const bool b_valid = (gc < N);
    const std::uint32_t b_safe_gc = b_valid ? gc : 0U;
    const std::uint8_t* w_row_ptr = w_data + static_cast<std::size_t>(b_safe_gc) * w_row_bytes;
    const std::uint16_t* s_row_ptr = (w_scales != nullptr) ? (w_scales + static_cast<std::size_t>(b_safe_gc) * w_scale_elems) : nullptr;

    ::strix::attn_core::tile::Acc acc[kRowTiles][kColTiles];
#pragma unroll
    for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
#pragma unroll
        for (std::uint32_t j = 0U; j < kColTiles; ++j) {
            acc[i][j] = ::strix::attn_core::tile::acc_zero();
        }
    }

    uint4 ra0{0, 0, 0, 0}, ra1{0, 0, 0, 0};
    StageWReg<Fmt> rb{};

    auto load_stage = [&](std::uint32_t k0) __attribute__((always_inline)) {
        const auto* ap = reinterpret_cast<const uint4*>(a_row_ptr + k0 + half * 16U);
        ra0 = ap[0];
        ra1 = ap[1];
        rb = load_w_k16<Fmt>(w_row_ptr, s_row_ptr, k0, half);
    };

    auto publish_stage = [&]() __attribute__((always_inline)) {
        if (a_active) {
            *reinterpret_cast<uint4*>(&a_lds[ar][half * 8U]) = ra0;
            *reinterpret_cast<uint4*>(&a_lds[ar][half * 8U + 4U]) = ra1;
        }
        publish_w_k16<Fmt>(rb, lane, &b_lds[ar][half * 8U]);
    };

    const std::uint32_t wave_row0 = wm * (kRowTiles * 16U);
    const std::uint32_t wave_col0 = wn * (kColTiles * 16U);
    const std::uint32_t live_m_tiles =
        (wave_row0 >= row_cnt) ? 0U : (((row_cnt - wave_row0) >= kRowTiles * 16U) ? kRowTiles : ((row_cnt - wave_row0 + 15U) >> 4U));
    const std::uint32_t col_cnt = (c0 < N) ? (((N - c0) < BN) ? (N - c0) : BN) : 0U;
    const std::uint32_t live_n_tiles =
        (wave_col0 >= col_cnt) ? 0U : (((col_cnt - wave_col0) >= kColTiles * 16U) ? kColTiles : ((col_cnt - wave_col0 + 15U) >> 4U));

    load_stage(0U);
    for (std::uint32_t k0 = 0U; k0 < K; k0 += 32U) {
        if (k0 > 0U) __syncthreads();
        publish_stage();
        __syncthreads();
        const std::uint32_t k_next = (k0 + 32U < K) ? (k0 + 32U) : k0;
        load_stage(k_next);
        if (live_m_tiles == 0U || live_n_tiles == 0U) continue;

        const std::uint32_t l16 = lane & 15U;
#pragma unroll
        for (std::uint32_t u = 0U; u < 2U; ++u) {
            Frag32x8 fa[kRowTiles];
            Frag32x8 fb[kColTiles];
#pragma unroll
            for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
                if (i < live_m_tiles) {
                    fa[i] = load_frag32x8(&a_lds[wave_row0 + i * 16U + l16][u * 8U]);
                }
            }
#pragma unroll
            for (std::uint32_t j = 0U; j < kColTiles; ++j) {
                if (j < live_n_tiles) {
                    fb[j] = load_frag32x8(&b_lds[wave_col0 + j * 16U + l16][u * 8U]);
                }
            }
#pragma unroll
            for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
                if (i < live_m_tiles) {
#pragma unroll
                    for (std::uint32_t j = 0U; j < kColTiles; ++j) {
                        if (j < live_n_tiles) {
                            acc[i][j] = mma_u32x8<kOp>(fa[i], fb[j], acc[i][j]);
                        }
                    }
                }
            }
        }
    }

    const std::uint32_t half_wave = lane >> 4U;
    const std::uint32_t lane16 = lane & 15U;
#pragma unroll
    for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
        if (i >= live_m_tiles) break;
#pragma unroll
        for (std::uint32_t e = 0U; e < 8U; ++e) {
            const std::uint32_t r_loc = wave_row0 + i * 16U + 2U * e + half_wave;
            if (r_loc >= row_cnt) continue;
            const std::uint32_t r_idx = r0 + r_loc;
            std::size_t dst_row_off = 0U;
            float row_wt = 1.0f;
            if constexpr (Epilogue == GemmEpilogue::weighted_atomic_add) {
                dst_row_off = static_cast<std::size_t>(sorted_tok_idx[r_idx]) * N;
                row_wt = sorted_weights[r_idx];
            } else {
                dst_row_off = static_cast<std::size_t>(r_idx) * N;
            }
#pragma unroll
            for (std::uint32_t j = 0U; j < kColTiles; ++j) {
                if (j >= live_n_tiles) break;
                const std::uint32_t c = c0 + wave_col0 + j * 16U + lane16;
                if (c < N) {
                    const std::size_t dst_idx = dst_row_off + c;
                    const float val = acc[i][j][e];
                    if constexpr (Epilogue == GemmEpilogue::add_inplace) {
                        c_f32[dst_idx] += val;
                    } else if constexpr (Epilogue == GemmEpilogue::weighted_atomic_add) {
                        atomicAdd(&c_f32[dst_idx], val * row_wt);
                    } else if constexpr (Epilogue == GemmEpilogue::relu2_to_16) {
                        const float r = c3_relu2(val);
                        c_16[dst_idx] = (Fmt == WeightFormat::bf16) ? c3_f32_to_bf16(r) : c3_f32_to_fp16(r);
                    } else {
                        c_f32[dst_idx] = val;
                    }
                }
            }
        }
    }
}

template <WeightFormat Fmt, std::uint32_t BM, std::uint32_t BN, std::uint32_t WavesM, std::uint32_t WavesN,
          GemmEpilogue Epilogue>
__global__ __launch_bounds__((WavesM * WavesN) * 32U) void dense_wmma_bk64_kernel(
    const std::uint16_t* __restrict__ a_16, std::uint32_t a_row_stride,
    const std::uint8_t* __restrict__ w_data, const std::uint16_t* __restrict__ w_scales,
    std::size_t w_row_bytes, std::size_t w_scale_elems,
    float* __restrict__ c_f32, std::uint16_t* __restrict__ c_16,
    std::uint32_t M, std::uint32_t N, std::uint32_t K) {
    const std::uint32_t r0 = static_cast<std::uint32_t>(blockIdx.y) * BM;
    const std::uint32_t c0 = static_cast<std::uint32_t>(blockIdx.x) * BN;
    if (r0 >= M || c0 >= N) return;
    const std::uint32_t rem = M - r0;
    const std::uint32_t row_cnt = (rem < BM) ? rem : BM;
    wmma_bk64_tile_body<Fmt, BM, BN, WavesM, WavesN, false, Epilogue>(
        a_16, a_row_stride, nullptr, nullptr, w_data, w_scales, w_row_bytes, w_scale_elems,
        c_f32, c_16, r0, row_cnt, c0, N, K);
}

template <WeightFormat Fmt, std::uint32_t BM, std::uint32_t BN, std::uint32_t WavesM, std::uint32_t WavesN,
          GemmEpilogue Epilogue>
__global__ __launch_bounds__((WavesM * WavesN) * 32U) void dense_wmma_bk32_kernel(
    const std::uint16_t* __restrict__ a_16, std::uint32_t a_row_stride,
    const std::uint8_t* __restrict__ w_data, const std::uint16_t* __restrict__ w_scales,
    std::size_t w_row_bytes, std::size_t w_scale_elems,
    float* __restrict__ c_f32, std::uint16_t* __restrict__ c_16,
    std::uint32_t M, std::uint32_t N, std::uint32_t K) {
    const std::uint32_t r0 = static_cast<std::uint32_t>(blockIdx.y) * BM;
    const std::uint32_t c0 = static_cast<std::uint32_t>(blockIdx.x) * BN;
    if (r0 >= M || c0 >= N) return;
    const std::uint32_t rem = M - r0;
    const std::uint32_t row_cnt = (rem < BM) ? rem : BM;
    wmma_bk32_tile_body<Fmt, BM, BN, WavesM, WavesN, false, Epilogue>(
        a_16, a_row_stride, nullptr, nullptr, w_data, w_scales, w_row_bytes, w_scale_elems,
        c_f32, c_16, r0, row_cnt, c0, N, K);
}

// Single-launch Grouped MoE WMMA kernels across ALL owned experts!
template <WeightFormat Fmt, std::uint32_t BM, std::uint32_t BN, std::uint32_t WavesM, std::uint32_t WavesN,
          bool IndexedA, GemmEpilogue Epilogue>
__global__ __launch_bounds__((WavesM * WavesN) * 32U) void moe_grouped_wmma_bk64_kernel(
    const std::uint16_t* __restrict__ a_16,
    const std::uint32_t* __restrict__ sorted_tok_idx,
    const float* __restrict__ sorted_weights,
    const MoeTileDesc* __restrict__ tiles, std::uint32_t num_tiles,
    const std::uint32_t* __restrict__ d_num_tiles,
    const std::uint8_t* __restrict__ bank_data, const std::uint16_t* __restrict__ bank_scales,
    std::size_t expert_bytes, std::size_t expert_scale_elems,
    std::size_t w_row_bytes, std::size_t w_scale_elems,
    float* __restrict__ c_f32, std::uint16_t* __restrict__ c_16,
    std::uint32_t N, std::uint32_t K) {
    const std::uint32_t tile_idx = static_cast<std::uint32_t>(blockIdx.y);
    const std::uint32_t c0 = static_cast<std::uint32_t>(blockIdx.x) * BN;
    const std::uint32_t active_tiles = (d_num_tiles != nullptr) ? d_num_tiles[0] : num_tiles;
    if (tile_idx >= active_tiles || c0 >= N) return;

    const MoeTileDesc td = tiles[tile_idx];
    const std::uint8_t* w_data = bank_data + static_cast<std::size_t>(td.local_expert) * expert_bytes;
    const std::uint16_t* w_scales = bank_scales ? (bank_scales + static_cast<std::size_t>(td.local_expert) * expert_scale_elems) : nullptr;
    wmma_bk64_tile_body<Fmt, BM, BN, WavesM, WavesN, IndexedA, Epilogue>(
        a_16, 0U, sorted_tok_idx, sorted_weights, w_data, w_scales, w_row_bytes, w_scale_elems,
        c_f32, c_16, td.row_off, td.row_cnt, c0, N, K);
}

template <WeightFormat Fmt, std::uint32_t BM, std::uint32_t BN, std::uint32_t WavesM, std::uint32_t WavesN,
          bool IndexedA, GemmEpilogue Epilogue>
__global__ __launch_bounds__((WavesM * WavesN) * 32U) void moe_grouped_wmma_bk32_kernel(
    const std::uint16_t* __restrict__ a_16,
    const std::uint32_t* __restrict__ sorted_tok_idx,
    const float* __restrict__ sorted_weights,
    const MoeTileDesc* __restrict__ tiles, std::uint32_t num_tiles,
    const std::uint32_t* __restrict__ d_num_tiles,
    const std::uint8_t* __restrict__ bank_data, const std::uint16_t* __restrict__ bank_scales,
    std::size_t expert_bytes, std::size_t expert_scale_elems,
    std::size_t w_row_bytes, std::size_t w_scale_elems,
    float* __restrict__ c_f32, std::uint16_t* __restrict__ c_16,
    std::uint32_t N, std::uint32_t K) {
    const std::uint32_t tile_idx = static_cast<std::uint32_t>(blockIdx.y);
    const std::uint32_t c0 = static_cast<std::uint32_t>(blockIdx.x) * BN;
    const std::uint32_t active_tiles = (d_num_tiles != nullptr) ? d_num_tiles[0] : num_tiles;
    if (tile_idx >= active_tiles || c0 >= N) return;

    const MoeTileDesc td = tiles[tile_idx];
    const std::uint8_t* w_data = bank_data + static_cast<std::size_t>(td.local_expert) * expert_bytes;
    const std::uint16_t* w_scales = bank_scales ? (bank_scales + static_cast<std::size_t>(td.local_expert) * expert_scale_elems) : nullptr;
    wmma_bk32_tile_body<Fmt, BM, BN, WavesM, WavesN, IndexedA, Epilogue>(
        a_16, 0U, sorted_tok_idx, sorted_weights, w_data, w_scales, w_row_bytes, w_scale_elems,
        c_f32, c_16, td.row_off, td.row_cnt, c0, N, K);
}
#endif

// Zero-sync Wave32 LDS MoE CSR & split-queue MoeTileDesc builder (eliminates host D2H/H2D & stream sync).
// Supports local_n_experts <= 128 (Cascade-3: 128 in tp_split, 64 in ep_experts).
// When split_tails == true (moe_bm == 128), full 128-row chunks and rem > 64 go to out_tiles_full (BM=128),
// rem in 33..64 go to out_tiles_tail64 (BM=64), and rem in 1..32 go to out_tiles_tail32 (BM=32).
__global__ __launch_bounds__(256) void moe_build_csr_and_tiles_kernel(
    const std::uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    std::uint32_t total_slots, std::uint32_t top_k,
    std::uint32_t expert_begin, std::uint32_t local_n_experts,
    std::uint32_t moe_bm, bool split_tails,
    std::uint32_t* __restrict__ sorted_tok_idx,
    float* __restrict__ sorted_weights,
    std::uint32_t* __restrict__ tok_to_sorted,
    MoeTileDesc* __restrict__ out_tiles_full,
    MoeTileDesc* __restrict__ out_tiles_tail64,
    MoeTileDesc* __restrict__ out_tiles_tail32,
    std::uint32_t* __restrict__ out_num_tiles) {
    constexpr std::uint32_t kMaxLocalExperts = 128U;
    __shared__ std::uint32_t s_counts[kMaxLocalExperts];
    __shared__ std::uint32_t s_offsets[kMaxLocalExperts + 1U];
    __shared__ std::uint32_t s_cursor[kMaxLocalExperts];
    __shared__ std::uint32_t s_full_offsets[kMaxLocalExperts + 1U];
    __shared__ std::uint32_t s_tail64_cnt;
    __shared__ std::uint32_t s_tail32_cnt;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    if (tid < kMaxLocalExperts) s_counts[tid] = 0U;
    if (tid == 0U) {
        s_tail64_cnt = 0U;
        s_tail32_cnt = 0U;
    }
    __syncthreads();

    // 1. Histogram into LDS
    for (std::uint32_t i = tid; i < total_slots; i += 256U) {
        const std::uint32_t ge = topk_ids[i];
        if (ge >= expert_begin && ge < expert_begin + local_n_experts) {
            atomicAdd(&s_counts[ge - expert_begin], 1U);
        }
    }
    __syncthreads();

    // 2. Exclusive prefix sum for slot offsets and full tile offsets (single Wave32)
    if (tid == 0U) {
        std::uint32_t off = 0U;
        std::uint32_t toff = 0U;
        for (std::uint32_t le = 0U; le < local_n_experts; ++le) {
            const std::uint32_t cnt = s_counts[le];
            s_offsets[le] = off;
            s_cursor[le] = off;
            s_full_offsets[le] = toff;
            off += cnt;
            if (split_tails && moe_bm == 128U) {
                const std::uint32_t n_full = cnt >> 7U;
                const std::uint32_t rem = cnt & 127U;
                toff += n_full + ((rem > 64U) ? 1U : 0U);
            } else {
                toff += (cnt + moe_bm - 1U) / moe_bm;
            }
        }
        s_offsets[local_n_experts] = off;
        s_full_offsets[local_n_experts] = toff;
        out_num_tiles[0] = toff;
    }
    __syncthreads();

    // 3. Emit grouped WMMA MoeTileDesc descriptors into full / tail64 / tail32 queues
    for (std::uint32_t le = tid; le < local_n_experts; le += 256U) {
        const std::uint32_t cnt = s_counts[le];
        const std::uint32_t base_off = s_offsets[le];
        std::uint32_t t_idx = s_full_offsets[le];
        if (split_tails && moe_bm == 128U) {
            const std::uint32_t n_full = cnt >> 7U;
            for (std::uint32_t f = 0U; f < n_full; ++f) {
                out_tiles_full[t_idx++] = MoeTileDesc{le, base_off + f * 128U, 128U};
            }
            const std::uint32_t rem = cnt & 127U;
            const std::uint32_t rem_off = base_off + n_full * 128U;
            if (rem > 64U) {
                out_tiles_full[t_idx++] = MoeTileDesc{le, rem_off, rem};
            } else if (rem > 32U) {
                const std::uint32_t dst64 = atomicAdd(&s_tail64_cnt, 1U);
                out_tiles_tail64[dst64] = MoeTileDesc{le, rem_off, rem};
            } else if (rem > 0U) {
                const std::uint32_t dst32 = atomicAdd(&s_tail32_cnt, 1U);
                out_tiles_tail32[dst32] = MoeTileDesc{le, rem_off, rem};
            }
        } else {
            for (std::uint32_t off = 0U; off < cnt; off += moe_bm) {
                const std::uint32_t rem = cnt - off;
                const std::uint32_t tc = (rem < moe_bm) ? rem : moe_bm;
                out_tiles_full[t_idx++] = MoeTileDesc{le, base_off + off, tc};
            }
        }
    }
    __syncthreads();
    if (tid == 0U) {
        out_num_tiles[1] = s_tail64_cnt;
        out_num_tiles[2] = s_tail32_cnt;
    }

    // 4. Scatter sorted_tok_idx, sorted_weights & tok_to_sorted using LDS atomic cursor
    for (std::uint32_t flat = tid; flat < total_slots; flat += 256U) {
        const std::uint32_t ge = topk_ids[flat];
        if (ge >= expert_begin && ge < expert_begin + local_n_experts) {
            const std::uint32_t le = ge - expert_begin;
            const std::uint32_t dst = atomicAdd(&s_cursor[le], 1U);
            sorted_tok_idx[dst] = flat / top_k;
            if (sorted_weights != nullptr) sorted_weights[dst] = topk_weights[flat];
            tok_to_sorted[flat] = dst;
        } else {
            tok_to_sorted[flat] = 0xFFFFFFFFU;
        }
    }
}

// Small-M / fallback grouped MoE kernel (for K % 32 != 0 or mock HIP).
template <WeightFormat Fmt, bool IndexedA, GemmEpilogue Epilogue>
__global__ __launch_bounds__(128) void moe_grouped_small_kernel(
    const std::uint16_t* __restrict__ a_16,
    const std::uint32_t* __restrict__ sorted_tok_idx,
    const float* __restrict__ sorted_weights,
    const MoeTileDesc* __restrict__ tiles, std::uint32_t num_tiles,
    const std::uint32_t* __restrict__ d_num_tiles,
    const std::uint8_t* __restrict__ bank_data, const std::uint16_t* __restrict__ bank_scales,
    std::size_t expert_bytes, std::size_t expert_scale_elems,
    std::size_t w_row_bytes, std::size_t w_scale_elems,
    float* __restrict__ c_f32, std::uint16_t* __restrict__ c_16,
    std::uint32_t N, std::uint32_t K) {
    constexpr bool kAIsFp16 = (Fmt != WeightFormat::bf16);
    const std::uint32_t tile_idx = static_cast<std::uint32_t>(blockIdx.y);
    const std::uint32_t wave = static_cast<std::uint32_t>(threadIdx.x) >> 5U;
    const std::uint32_t lane = static_cast<std::uint32_t>(threadIdx.x) & 31U;
    const std::uint32_t col = static_cast<std::uint32_t>(blockIdx.x) * 4U + wave;
    const std::uint32_t active_tiles = (d_num_tiles != nullptr) ? d_num_tiles[0] : num_tiles;
    if (tile_idx >= active_tiles || col >= N) return;

    const MoeTileDesc td = tiles[tile_idx];
    const std::uint8_t* w_row =
        bank_data + static_cast<std::size_t>(td.local_expert) * expert_bytes + static_cast<std::size_t>(col) * w_row_bytes;
    const std::uint16_t* s_row =
        bank_scales ? (bank_scales + static_cast<std::size_t>(td.local_expert) * expert_scale_elems + static_cast<std::size_t>(col) * w_scale_elems) : nullptr;

    for (std::uint32_t r_loc = 0U; r_loc < td.row_cnt; ++r_loc) {
        const std::uint32_t dst_row = td.row_off + r_loc;
        const std::uint32_t src_row = IndexedA ? sorted_tok_idx[dst_row] : dst_row;
        const std::size_t a_row_off = static_cast<std::size_t>(src_row) * K;

        float acc = 0.0f;
        if constexpr (Fmt == WeightFormat::bf16) {
            const auto* wb = reinterpret_cast<const std::uint16_t*>(w_row);
            for (std::uint32_t k = lane; k < K; k += 32U) {
                acc = fmaf(c3_bf16_to_f32(wb[k]), load_a16_as_f32<kAIsFp16>(a_16, a_row_off + k), acc);
            }
        } else if constexpr (Fmt == WeightFormat::fp16) {
            const auto* wh = reinterpret_cast<const std::uint16_t*>(w_row);
            for (std::uint32_t k = lane; k < K; k += 32U) {
                acc = fmaf(c3_fp16_to_f32(wh[k]), load_a16_as_f32<kAIsFp16>(a_16, a_row_off + k), acc);
            }
        } else if constexpr (Fmt == WeightFormat::q8_0) {
            const std::uint32_t num_blocks = K >> 5U;
            for (std::uint32_t blk = 0U; blk < num_blocks; ++blk) {
                const float d = c3_fp16_to_f32(s_row[blk]);
                const auto q = static_cast<std::int8_t>(w_row[blk * 32U + lane]);
                acc = fmaf(d * static_cast<float>(q), load_a16_as_f32<kAIsFp16>(a_16, a_row_off + blk * 32U + lane), acc);
            }
        } else {
            const std::uint32_t num_blocks = K >> 5U;
            for (std::uint32_t blk = 0U; blk < num_blocks; ++blk) {
                const float d = c3_fp16_to_f32(s_row[blk]);
                const std::uint8_t p = w_row[blk * 16U + (lane >> 1U)];
                const int q = ((lane & 1U) == 0U) ? static_cast<int>(p & 0x0FU) : static_cast<int>(p >> 4U);
                acc = fmaf(d * static_cast<float>(q - 8), load_a16_as_f32<kAIsFp16>(a_16, a_row_off + blk * 32U + lane), acc);
            }
        }
        acc = c3_wave32_sum(acc);
        if (lane == 0U) {
            if constexpr (Epilogue == GemmEpilogue::weighted_atomic_add) {
                const std::uint32_t tok = sorted_tok_idx[dst_row];
                const float wt = sorted_weights[dst_row];
                atomicAdd(&c_f32[static_cast<std::size_t>(tok) * N + col], acc * wt);
            } else {
                const std::size_t idx = static_cast<std::size_t>(dst_row) * N + col;
                if constexpr (Epilogue == GemmEpilogue::relu2_to_16) {
                    const float r = c3_relu2(acc);
                    c_16[idx] = kAIsFp16 ? c3_f32_to_fp16(r) : c3_f32_to_bf16(r);
                } else {
                    c_f32[idx] = acc;
                }
            }
        }
    }
}

template <WeightFormat Fmt, GemmEpilogue Epilogue>
hipError_t dispatch_dense_gemm_typed(const MatrixWeight& w, const std::uint16_t* a_16,
                                     std::uint32_t a_row_stride,
                                     float* c_f32, std::uint16_t* c_16,
                                     std::uint32_t M, hipStream_t stream) {
    const std::uint32_t N = w.out_dim;
    const std::uint32_t K = w.in_dim;
    if (M == 0U || N == 0U) return hipSuccess;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    if ((K & 63U) == 0U && M >= 65U) {
        const dim3 grid((N + 127U) / 128U, (M + 127U) / 128U);
        hipLaunchKernelGGL((dense_wmma_bk64_kernel<Fmt, 128U, 128U, 2U, 2U, Epilogue>),
                           grid, dim3(128U), 0, stream,
                           a_16, a_row_stride, w.data, w.scales, w.row_bytes, w.scale_row_elems, c_f32, c_16, M, N, K);
        return hipGetLastError();
    }
    if ((K & 31U) == 0U) {
        if (M >= 65U) {
            const dim3 grid((N + 127U) / 128U, (M + 127U) / 128U);
            hipLaunchKernelGGL((dense_wmma_bk32_kernel<Fmt, 128U, 128U, 4U, 2U, Epilogue>),
                               grid, dim3(256U), 0, stream,
                               a_16, a_row_stride, w.data, w.scales, w.row_bytes, w.scale_row_elems, c_f32, c_16, M, N, K);
            return hipGetLastError();
        }
        if (M >= 8U) {
            const dim3 grid((N + 63U) / 64U, (M + 31U) / 32U);
            hipLaunchKernelGGL((dense_wmma_bk32_kernel<Fmt, 32U, 64U, 2U, 2U, Epilogue>),
                               grid, dim3(128U), 0, stream,
                               a_16, a_row_stride, w.data, w.scales, w.row_bytes, w.scale_row_elems, c_f32, c_16, M, N, K);
            return hipGetLastError();
        }
    }
#endif
    const dim3 grid((N + 3U) / 4U, M);
    hipLaunchKernelGGL((matrix_gemm_small_m_kernel<Fmt, Epilogue>), grid, dim3(128U), 0, stream,
                       a_16, a_row_stride, w.data, w.scales, w.row_bytes, w.scale_row_elems, c_f32, c_16, M, N, K);
    return hipGetLastError();
}

template <bool IndexedA, GemmEpilogue Epilogue>
hipError_t dispatch_moe_grouped_gemm(const ExpertBankWeight& bank, const std::uint16_t* a_16,
                                     const std::uint32_t* sorted_tok_idx,
                                     const float* sorted_weights,
                                     const MoeTileDesc* d_tiles, std::uint32_t num_tiles,
                                     const std::uint32_t* d_num_tiles,
                                     std::uint32_t tile_bm,
                                     float* c_f32, std::uint16_t* c_16, hipStream_t stream) {
    if (num_tiles == 0U || bank.out_dim == 0U) return hipSuccess;
    const std::uint32_t N = bank.out_dim;
    const std::uint32_t K = bank.in_dim;

    auto launch_fmt = [&]<WeightFormat Fmt>() -> hipError_t {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        if ((K & 63U) == 0U && tile_bm == 128U) {
            const dim3 grid((N + 127U) / 128U, num_tiles);
            hipLaunchKernelGGL((moe_grouped_wmma_bk64_kernel<Fmt, 128U, 128U, 2U, 2U, IndexedA, Epilogue>),
                               grid, dim3(128U), 0, stream,
                               a_16, sorted_tok_idx, sorted_weights, d_tiles, num_tiles, d_num_tiles,
                               bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                               bank.row_bytes, bank.scale_row_elems, c_f32, c_16, N, K);
            return hipGetLastError();
        }
        if ((K & 31U) == 0U) {
            if (tile_bm == 128U) {
                const dim3 grid((N + 127U) / 128U, num_tiles);
                hipLaunchKernelGGL((moe_grouped_wmma_bk32_kernel<Fmt, 128U, 128U, 4U, 2U, IndexedA, Epilogue>),
                                   grid, dim3(256U), 0, stream,
                                   a_16, sorted_tok_idx, sorted_weights, d_tiles, num_tiles, d_num_tiles,
                                   bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                                   bank.row_bytes, bank.scale_row_elems, c_f32, c_16, N, K);
                return hipGetLastError();
            }
            if (tile_bm == 64U) {
                const dim3 grid((N + 127U) / 128U, num_tiles);
                hipLaunchKernelGGL((moe_grouped_wmma_bk32_kernel<Fmt, 64U, 128U, 4U, 2U, IndexedA, Epilogue>),
                                   grid, dim3(256U), 0, stream,
                                   a_16, sorted_tok_idx, sorted_weights, d_tiles, num_tiles, d_num_tiles,
                                   bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                                   bank.row_bytes, bank.scale_row_elems, c_f32, c_16, N, K);
                return hipGetLastError();
            }
            const dim3 grid((N + 127U) / 128U, num_tiles);
            hipLaunchKernelGGL((moe_grouped_wmma_bk32_kernel<Fmt, 32U, 128U, 2U, 4U, IndexedA, Epilogue>),
                               grid, dim3(256U), 0, stream,
                               a_16, sorted_tok_idx, sorted_weights, d_tiles, num_tiles, d_num_tiles,
                               bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                               bank.row_bytes, bank.scale_row_elems, c_f32, c_16, N, K);
            return hipGetLastError();
        }
#else
        (void)tile_bm;
#endif
        const dim3 grid((N + 3U) / 4U, num_tiles);
        hipLaunchKernelGGL((moe_grouped_small_kernel<Fmt, IndexedA, Epilogue>), grid, dim3(128U), 0, stream,
                           a_16, sorted_tok_idx, sorted_weights, d_tiles, num_tiles, d_num_tiles,
                           bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                           bank.row_bytes, bank.scale_row_elems, c_f32, c_16, N, K);
        return hipGetLastError();
    };

    switch (bank.format) {
    case WeightFormat::bf16: return launch_fmt.template operator()<WeightFormat::bf16>();
    case WeightFormat::fp16: return launch_fmt.template operator()<WeightFormat::fp16>();
    case WeightFormat::q8_0: return launch_fmt.template operator()<WeightFormat::q8_0>();
    case WeightFormat::int4: return launch_fmt.template operator()<WeightFormat::int4>();
    }
    return hipErrorInvalidValue;
}

// ============================================================================
// Tiled Exact FP32 Router GEMM (32x128x16 float4-vectorized: single pass over X!)
// ============================================================================

__global__ __launch_bounds__(256) void fp32_router_gemm_tiled_kernel(const float* __restrict__ router_weight,
                                                                     const float* __restrict__ x_f32,
                                                                     float* __restrict__ logits_out,
                                                                     std::uint32_t rows, std::uint32_t n_experts,
                                                                     std::uint32_t hidden) {
    constexpr std::uint32_t kBM = 32U;
    constexpr std::uint32_t kBN = 128U;
    constexpr std::uint32_t kBK = 16U;

    __shared__ __align__(16) float a_lds[kBM][kBK + 1U];
    __shared__ __align__(16) float b_lds[kBN][kBK + 1U];

    const std::uint32_t r0 = static_cast<std::uint32_t>(blockIdx.y) * kBM;
    const std::uint32_t c0 = static_cast<std::uint32_t>(blockIdx.x) * kBN;
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t tr = tid >> 4U;  // 0..15 (2 rows per thread: tr, tr+16)
    const std::uint32_t tc = tid & 15U;  // 0..15 (8 cols per thread: tc + j*16)

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const bool vec4 = ((hidden & 3U) == 0U);
    const std::size_t h4 = hidden >> 2U;
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);
    const float4* w4 = reinterpret_cast<const float4*>(router_weight);

    for (std::uint32_t k0 = 0U; k0 < hidden; k0 += kBK) {
        if (vec4 && k0 + kBK <= hidden) {
            // A: 32x16 = 128 float4s (threads 0..127)
            if (tid < 128U) {
                const std::uint32_t lr = tid >> 2U;
                const std::uint32_t lk4 = tid & 3U;
                const std::uint32_t gr = r0 + lr;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (gr < rows) {
                    v = x4[static_cast<std::size_t>(gr) * h4 + (k0 >> 2U) + lk4];
                }
                const std::uint32_t lk = lk4 << 2U;
                a_lds[lr][lk + 0U] = v.x;
                a_lds[lr][lk + 1U] = v.y;
                a_lds[lr][lk + 2U] = v.z;
                a_lds[lr][lk + 3U] = v.w;
            }
            // B: 128x16 = 512 float4s (2 per thread)
#pragma unroll
            for (std::uint32_t p = 0U; p < 2U; ++p) {
                const std::uint32_t idx = tid + p * 256U;
                const std::uint32_t lc = idx >> 2U;
                const std::uint32_t lk4 = idx & 3U;
                const std::uint32_t gc = c0 + lc;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (gc < n_experts) {
                    v = w4[static_cast<std::size_t>(gc) * h4 + (k0 >> 2U) + lk4];
                }
                const std::uint32_t lk = lk4 << 2U;
                b_lds[lc][lk + 0U] = v.x;
                b_lds[lc][lk + 1U] = v.y;
                b_lds[lc][lk + 2U] = v.z;
                b_lds[lc][lk + 3U] = v.w;
            }
        } else {
            for (std::uint32_t idx = tid; idx < kBM * kBK; idx += 256U) {
                const std::uint32_t lr = idx >> 4U;
                const std::uint32_t lk = idx & 15U;
                const std::uint32_t gr = r0 + lr;
                const std::uint32_t gk = k0 + lk;
                a_lds[lr][lk] = (gr < rows && gk < hidden) ? x_f32[static_cast<std::size_t>(gr) * hidden + gk] : 0.0f;
            }
            for (std::uint32_t idx = tid; idx < kBN * kBK; idx += 256U) {
                const std::uint32_t lc = idx >> 4U;
                const std::uint32_t lk = idx & 15U;
                const std::uint32_t gc = c0 + lc;
                const std::uint32_t gk = k0 + lk;
                b_lds[lc][lk] = (gc < n_experts && gk < hidden) ? router_weight[static_cast<std::size_t>(gc) * hidden + gk] : 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (std::uint32_t k = 0U; k < kBK; ++k) {
            const float a0 = a_lds[tr][k];
            const float a1 = a_lds[tr + 16U][k];
#pragma unroll
            for (std::uint32_t j = 0U; j < 8U; ++j) {
                const float bv = b_lds[tc + j * 16U][k];
                acc0[j] = fmaf(a0, bv, acc0[j]);
                acc1[j] = fmaf(a1, bv, acc1[j]);
            }
        }
        __syncthreads();
    }

    if (r0 + tr < rows) {
        const std::size_t base = static_cast<std::size_t>(r0 + tr) * n_experts + c0;
#pragma unroll
        for (std::uint32_t j = 0U; j < 8U; ++j) {
            if (c0 + tc + j * 16U < n_experts) logits_out[base + tc + j * 16U] = acc0[j];
        }
    }
    if (r0 + tr + 16U < rows) {
        const std::size_t base = static_cast<std::size_t>(r0 + tr + 16U) * n_experts + c0;
#pragma unroll
        for (std::uint32_t j = 0U; j < 8U; ++j) {
            if (c0 + tc + j * 16U < n_experts) logits_out[base + tc + j * 16U] = acc1[j];
        }
    }
}

// ============================================================================
// Attention prefill: QKV unpack + BF16 KV append + shared dense_flash_prefill
// ============================================================================

// Zero-copy QKV KV-append: Q stays in-place inside qkv_f32 (stride = local_qkv_w) for Flash Attention!
__global__ __launch_bounds__(256) void kv_append_from_qkv_batch_kernel(
    const float* __restrict__ qkv_f32,
    std::uint16_t* __restrict__ k_cache, std::uint16_t* __restrict__ v_cache,
    std::uint32_t start_pos, std::uint32_t rows, std::uint32_t local_q_w, std::uint32_t local_kv_w) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (row >= rows) return;
    const std::uint32_t local_qkv_w = local_q_w + 2U * local_kv_w;
    const float* src = qkv_f32 + static_cast<std::size_t>(row) * local_qkv_w;

    const std::uint32_t col = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);
    const std::size_t kv_row_off = static_cast<std::size_t>(start_pos + row) * local_kv_w;
    for (std::uint32_t i = col; i < local_kv_w; i += stride) {
        k_cache[kv_row_off + i] = c3_f32_to_bf16(src[local_q_w + i]);
        v_cache[kv_row_off + i] = c3_f32_to_bf16(src[local_q_w + local_kv_w + i]);
    }
}

__global__ __launch_bounds__(128) void nope_gqa_prefill_generic_kernel(
    const float* __restrict__ q_f32, std::uint32_t q_row_stride,
    const std::uint16_t* __restrict__ k_cache,
    const std::uint16_t* __restrict__ v_cache, std::uint32_t start_pos, std::uint32_t rows,
    std::uint32_t local_q_heads, std::uint32_t local_kv_heads, std::uint32_t head_dim,
    float* __restrict__ out_f32) {
    const std::uint32_t q_h = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (q_h >= local_q_heads || row >= rows) return;

    const std::uint32_t group = local_q_heads / local_kv_heads;
    const std::uint32_t kv_h = q_h / group;
    const std::uint32_t seq_len = start_pos + row + 1U;
    const std::uint32_t local_q_w = local_q_heads * head_dim;
    const std::uint32_t eff_q_stride = (q_row_stride != 0U) ? q_row_stride : local_q_w;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    constexpr std::uint32_t kWaves = 4U;
    constexpr std::uint32_t kMaxHeadDim = 256U;
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t lane = tid & 31U;

    __shared__ float s_m[kWaves];
    __shared__ float s_l[kWaves];
    __shared__ float s_o[kWaves * kMaxHeadDim];

    const float* q_ptr = q_f32 + static_cast<std::size_t>(row) * eff_q_stride + static_cast<std::size_t>(q_h) * head_dim;
    float q_reg[8];
    float o_reg[8];
    const std::uint32_t n_iters = (head_dim + 31U) >> 5U;
    for (std::uint32_t it = 0U; it < n_iters; ++it) {
        const std::uint32_t d = lane + it * 32U;
        q_reg[it] = (d < head_dim) ? q_ptr[d] : 0.0f;
        o_reg[it] = 0.0f;
    }

    float m_val = c3_neg_inf();
    float l_val = 0.0f;
    const std::size_t kv_stride_pos = static_cast<std::size_t>(local_kv_heads) * head_dim;
    const std::size_t kv_head_off = static_cast<std::size_t>(kv_h) * head_dim;

    for (std::uint32_t pos = wave; pos < seq_len; pos += kWaves) {
        const std::uint16_t* k_ptr = k_cache + pos * kv_stride_pos + kv_head_off;
        const std::uint16_t* v_ptr = v_cache + pos * kv_stride_pos + kv_head_off;
        float dot = 0.0f;
        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            if (d < head_dim) dot = fmaf(q_reg[it], c3_bf16_to_f32(k_ptr[d]), dot);
        }
        dot = c3_wave32_sum(dot) * scale;
        const float m_new = fmaxf(m_val, dot);
        const float alpha = isfinite(m_val) ? expf(m_val - m_new) : 0.0f;
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        for (std::uint32_t it = 0U; it < n_iters; ++it) {
            const std::uint32_t d = lane + it * 32U;
            if (d < head_dim) o_reg[it] = fmaf(p, c3_bf16_to_f32(v_ptr[d]), o_reg[it] * alpha);
        }
    }

    if (lane == 0U) {
        s_m[wave] = m_val;
        s_l[wave] = l_val;
    }
    for (std::uint32_t it = 0U; it < n_iters; ++it) {
        const std::uint32_t d = lane + it * 32U;
        if (d < head_dim) s_o[wave * head_dim + d] = o_reg[it];
    }
    __syncthreads();

    float* o_dst = out_f32 + static_cast<std::size_t>(row) * local_q_w + static_cast<std::size_t>(q_h) * head_dim;
    for (std::uint32_t d = tid; d < head_dim; d += static_cast<std::uint32_t>(blockDim.x)) {
        float global_m = c3_neg_inf();
        for (std::uint32_t w = 0U; w < kWaves; ++w) {
            if (s_l[w] > 0.0f) global_m = fmaxf(global_m, s_m[w]);
        }
        float total_l = 0.0f;
        float total_o = 0.0f;
        for (std::uint32_t w = 0U; w < kWaves; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = expf(s_m[w] - global_m);
                total_l += s_l[w] * scale_w;
                total_o += s_o[w * head_dim + d] * scale_w;
            }
        }
        o_dst[d] = total_o / total_l;
    }
}

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
// ============================================================================
// High-Throughput Wave32 BF16 WMMA Mamba-2 Chunked SSD (P=64, N=128, Q=128)
// Accelerates Stage 2 (chunk_state) and Stage 4 (chunk_output) by ~15x on gfx1151!
// ============================================================================

__global__ __launch_bounds__(256) void mamba2_chunk_state_wmma_kernel(
    m2::Mamba2Shape shape, std::uint32_t seq_len,
    const float* __restrict__ x_seq, std::uint32_t x_row_stride,
    const float* __restrict__ b_seq, std::uint32_t b_row_stride,
    const float* __restrict__ dt_chunk, const float* __restrict__ decay_to_end,
    float* __restrict__ chunk_states_out) {
    constexpr std::uint32_t kP = 64U;
    constexpr std::uint32_t kN = 128U;
    constexpr std::uint32_t kQ = 128U;
    constexpr std::uint32_t kPitch = 20U;

    const std::uint32_t h = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.y);
    if (h >= shape.local_heads) return;

    const std::uint32_t g = h / shape.heads_per_group();
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t wp = wave >> 2U;  // 0..1 (32 P-rows/wave)
    const std::uint32_t wn = wave & 3U;   // 0..3 (32 N-cols/wave)

    const std::uint64_t xs = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), x_row_stride);
    const std::uint64_t bs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), b_row_stride);
    const std::uint64_t ch_h_q = (static_cast<std::uint64_t>(ch) * shape.local_heads + h) * kQ;
    const std::uint32_t t0 = ch * kQ;
    const std::uint32_t valid_len = (t0 < seq_len) ? ((seq_len - t0 < kQ) ? (seq_len - t0) : kQ) : 0U;

    __shared__ __align__(16) std::uint16_t s_x[kP][kPitch];
    __shared__ __align__(16) std::uint16_t s_b[kN][kPitch];
    __shared__ float s_w[kQ];

    if (tid < kQ) {
        s_w[tid] = (tid < valid_len) ? (decay_to_end[ch_h_q + tid] * dt_chunk[ch_h_q + tid]) : 0.0f;
    }
    __syncthreads();

    ::strix::attn_core::tile::Acc acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = ::strix::attn_core::tile::acc_zero();
    }

    const std::uint32_t l16 = lane & 15U;
    for (std::uint32_t s0 = 0U; s0 < valid_len; s0 += 16U) {
        const std::uint32_t tile_k = (valid_len - s0 < 16U) ? (valid_len - s0) : 16U;
#pragma unroll
        for (std::uint32_t idx = tid; idx < 16U * kP; idx += 256U) {
            const std::uint32_t si = idx >> 6U;
            const std::uint32_t p = idx & 63U;
            float xv = 0.0f;
            if (si < tile_k) {
                xv = s_w[s0 + si] * x_seq[static_cast<std::uint64_t>(t0 + s0 + si) * xs + static_cast<std::uint64_t>(h) * kP + p];
            }
            s_x[p][si] = c3_f32_to_bf16(xv);
        }
#pragma unroll
        for (std::uint32_t idx = tid; idx < 16U * kN; idx += 256U) {
            const std::uint32_t si = idx >> 7U;
            const std::uint32_t n = idx & 127U;
            float bv = 0.0f;
            if (si < tile_k) {
                bv = b_seq[static_cast<std::uint64_t>(t0 + s0 + si) * bs + static_cast<std::uint64_t>(g) * kN + n];
            }
            s_b[n][si] = c3_f32_to_bf16(bv);
        }
        __syncthreads();

        ::strix::attn_core::tile::Frag fa[2], fb[2];
        fa[0] = ::strix::attn_core::tile::frag32(&s_x[wp * 32U + l16][0]);
        fa[1] = ::strix::attn_core::tile::frag32(&s_x[wp * 32U + 16U + l16][0]);
        fb[0] = ::strix::attn_core::tile::frag32(&s_b[wn * 32U + l16][0]);
        fb[1] = ::strix::attn_core::tile::frag32(&s_b[wn * 32U + 16U + l16][0]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                acc[i][j] = ::strix::attn_core::tile::mma<::strix::attn_core::tile::Operand::bf16>(fa[i], fb[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    const std::uint64_t cs_head_base = (static_cast<std::uint64_t>(ch) * shape.local_heads + h) * kP * kN;
    const std::uint32_t hw = lane >> 4U;
#pragma unroll
    for (std::uint32_t i = 0U; i < 2U; ++i) {
#pragma unroll
        for (std::uint32_t j = 0U; j < 2U; ++j) {
#pragma unroll
            for (std::uint32_t e = 0U; e < 8U; ++e) {
                const std::uint32_t p = wp * 32U + i * 16U + 2U * e + hw;
                const std::uint32_t n = wn * 32U + j * 16U + l16;
                chunk_states_out[cs_head_base + static_cast<std::uint64_t>(p) * kN + n] = acc[i][j][e];
            }
        }
    }
}

// Stage 3.5: Precompute group-shared C[128,128] @ B[128,128]^T ONCE per (group, chunk)
// (8 groups instead of 64 heads = 8x fewer Part-B WMMAs!).
// Grid: (local_groups * 4, num_chunks), Block: 256.
__global__ __launch_bounds__(256) void mamba2_group_cb_wmma_kernel(
    m2::Mamba2Shape shape, std::uint32_t seq_len,
    const float* __restrict__ b_seq, std::uint32_t b_row_stride,
    const float* __restrict__ c_seq, std::uint32_t c_row_stride,
    float* __restrict__ cb_ws_out) {
    constexpr std::uint32_t kN = 128U;
    constexpr std::uint32_t kQ = 128U;
    constexpr std::uint32_t kTileL = 32U;
    constexpr std::uint32_t kLPerChunk = kQ / kTileL;  // 4

    const std::uint32_t wg = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.y);
    const std::uint32_t g = wg / kLPerChunk;
    const std::uint32_t l_tile = wg % kLPerChunk;
    if (g >= shape.local_groups) return;

    const std::uint32_t t0 = ch * kQ;
    const std::uint32_t l0 = l_tile * kTileL;
    if (t0 + l0 >= seq_len) return;

    const std::uint32_t valid_chunk = (seq_len - t0 < kQ) ? (seq_len - t0) : kQ;
    const std::uint32_t rem_l = valid_chunk - l0;
    const std::uint32_t valid_l = (rem_l < kTileL) ? rem_l : kTileL;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t l16 = lane & 15U;
    const std::uint32_t hw = lane >> 4U;
    const std::uint32_t wl = wave >> 2U;  // 0..1 (16 L-rows/wave)
    const std::uint32_t wp = wave & 3U;   // 0..3 (32 N-cols/wave)

    const std::uint64_t bs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), b_row_stride);
    const std::uint64_t cs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), c_row_stride);

    __shared__ __align__(16) std::uint16_t s_C[kTileL][136U];
    __shared__ __align__(16) std::uint16_t s_B[16U][136U];
    __shared__ float s_M_part[4U][kTileL][16U];

#pragma unroll
    for (std::uint32_t idx = tid; idx < kTileL * kN; idx += 256U) {
        const std::uint32_t li = idx >> 7U;
        const std::uint32_t n = idx & 127U;
        float cv = 0.0f;
        if (li < valid_l) {
            cv = c_seq[static_cast<std::uint64_t>(t0 + l0 + li) * cs + static_cast<std::uint64_t>(g) * kN + n];
        }
        s_C[li][n] = c3_f32_to_bf16(cv);
    }
    __syncthreads();

    float* cb_dst = cb_ws_out + ((static_cast<std::size_t>(ch) * shape.local_groups + g) * kQ * kQ);
    const std::uint32_t s_end = l0 + valid_l;
    for (std::uint32_t s0 = 0U; s0 < s_end; s0 += 16U) {
        const std::uint32_t valid_s = (valid_chunk - s0 < 16U) ? (valid_chunk - s0) : 16U;
#pragma unroll
        for (std::uint32_t idx = tid; idx < 16U * kN; idx += 256U) {
            const std::uint32_t si = idx >> 7U;
            const std::uint32_t n = idx & 127U;
            float bv = 0.0f;
            if (si < valid_s) {
                bv = b_seq[static_cast<std::uint64_t>(t0 + s0 + si) * bs + static_cast<std::uint64_t>(g) * kN + n];
            }
            s_B[si][n] = c3_f32_to_bf16(bv);
        }
        __syncthreads();

        ::strix::attn_core::tile::Acc acc_m = ::strix::attn_core::tile::acc_zero();
        const std::uint32_t n_start = wp * 32U;
#pragma unroll
        for (std::uint32_t u = 0U; u < 2U; ++u) {
            const auto fc = ::strix::attn_core::tile::frag32(&s_C[wl * 16U + l16][n_start + u * 16U]);
            const auto fb = ::strix::attn_core::tile::frag32(&s_B[l16][n_start + u * 16U]);
            acc_m = ::strix::attn_core::tile::mma<::strix::attn_core::tile::Operand::bf16>(fc, fb, acc_m);
        }
#pragma unroll
        for (std::uint32_t e = 0U; e < 8U; ++e) {
            s_M_part[wp][wl * 16U + 2U * e + hw][l16] = acc_m[e];
        }
        __syncthreads();

#pragma unroll
        for (std::uint32_t idx = tid; idx < kTileL * 16U; idx += 256U) {
            const std::uint32_t li = idx >> 4U;
            const std::uint32_t si = idx & 15U;
            if (li < valid_l && si < valid_s && (s0 + si) <= (l0 + li)) {
                const float cb = s_M_part[0][li][si] + s_M_part[1][li][si] +
                                 s_M_part[2][li][si] + s_M_part[3][li][si];
                cb_dst[static_cast<std::size_t>(l0 + li) * kQ + (s0 + si)] = cb;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void mamba2_chunk_output_wmma_kernel(
    m2::Mamba2Shape shape, std::uint32_t seq_len,
    const float* __restrict__ x_seq, std::uint32_t x_row_stride,
    const float* __restrict__ c_seq, std::uint32_t c_row_stride,
    const float* __restrict__ cb_ws,
    const float* __restrict__ d_skip, const float* __restrict__ dt_chunk,
    const float* __restrict__ a_cumsum, const float* __restrict__ prev_states,
    float* __restrict__ y_seq_out, std::uint32_t y_row_stride) {
    constexpr std::uint32_t kP = 64U;
    constexpr std::uint32_t kN = 128U;
    constexpr std::uint32_t kQ = 128U;
    constexpr std::uint32_t kTileL = 32U;
    constexpr std::uint32_t kLPerChunk = kQ / kTileL;  // 4

    const std::uint32_t wg = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t ch = static_cast<std::uint32_t>(blockIdx.y);
    const std::uint32_t h = wg / kLPerChunk;
    const std::uint32_t l_tile = wg % kLPerChunk;
    if (h >= shape.local_heads) return;

    const std::uint32_t t0 = ch * kQ;
    const std::uint32_t l0 = l_tile * kTileL;
    if (t0 + l0 >= seq_len) return;

    const std::uint32_t valid_chunk = (seq_len - t0 < kQ) ? (seq_len - t0) : kQ;
    const std::uint32_t rem_l = valid_chunk - l0;
    const std::uint32_t valid_l = (rem_l < kTileL) ? rem_l : kTileL;

    const std::uint32_t g = h / shape.heads_per_group();
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t lane = tid & 31U;
    const std::uint32_t l16 = lane & 15U;
    const std::uint32_t hw = lane >> 4U;
    const std::uint32_t wl = wave >> 2U;  // 0..1 (16 L-rows/wave)
    const std::uint32_t wp = wave & 3U;   // 0..3 (16 P-cols/wave)

    const std::uint64_t xs = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), x_row_stride);
    const std::uint64_t cs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), c_row_stride);
    const std::uint64_t ys = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), y_row_stride);

    const std::uint64_t ch_h_q = (static_cast<std::uint64_t>(ch) * shape.local_heads + h) * kQ;
    const float* a_cs_ptr = a_cumsum + ch_h_q;
    const float* dt_ch_ptr = dt_chunk + ch_h_q;
    const float* cb_group_ptr = cb_ws + ((static_cast<std::size_t>(ch) * shape.local_groups + g) * kQ * kQ);
    const float* S_in_head = prev_states + static_cast<std::uint64_t>(ch) * shape.ssm_state_elements() +
                             static_cast<std::uint64_t>(h) * kP * kN;
    const float D_h = d_skip[h];

    __shared__ __align__(16) std::uint16_t s_C[kTileL][136U];   // 8.5 KiB
    __shared__ float s_acs[kQ];                                 // 0.5 KiB
    __shared__ __align__(16) union {
        std::uint16_t s_S[kP][40U];                             // 5.0 KiB (Part A)
        struct {
            std::uint16_t s_X[kP][20U];                         // 2.5 KiB
            std::uint16_t s_M[kTileL][20U];                     // 1.25 KiB
        } diag;                                                 // 3.75 KiB (Part B - zero s_B / s_M_part!)
    } u_lds;                                                    // Total LDS = 14.0 KiB (down from 25 KiB!)

    if (tid < kQ) s_acs[tid] = a_cs_ptr[tid];
#pragma unroll
    for (std::uint32_t idx = tid; idx < kTileL * kN; idx += 256U) {
        const std::uint32_t li = idx >> 7U;
        const std::uint32_t n = idx & 127U;
        float cv = 0.0f;
        if (li < valid_l) {
            cv = c_seq[static_cast<std::uint64_t>(t0 + l0 + li) * cs + static_cast<std::uint64_t>(g) * kN + n];
        }
        s_C[li][n] = c3_f32_to_bf16(cv);
    }
    __syncthreads();

    // ---- Part A: Off-diagonal state contribution Y_off = exp(a_cumsum[l]) * (C @ S_in^T) + D*x ----
    ::strix::attn_core::tile::Acc acc_y = ::strix::attn_core::tile::acc_zero();
    for (std::uint32_t n0 = 0U; n0 < kN; n0 += 32U) {
#pragma unroll
        for (std::uint32_t idx = tid; idx < kP * 32U; idx += 256U) {
            const std::uint32_t p = idx >> 5U;
            const std::uint32_t ni = idx & 31U;
            u_lds.s_S[p][ni] = c3_f32_to_bf16(S_in_head[static_cast<std::uint64_t>(p) * kN + n0 + ni]);
        }
        __syncthreads();

#pragma unroll
        for (std::uint32_t u = 0U; u < 2U; ++u) {
            const auto fc = ::strix::attn_core::tile::frag32(&s_C[wl * 16U + l16][n0 + u * 16U]);
            const auto fs = ::strix::attn_core::tile::frag32(&u_lds.s_S[wp * 16U + l16][u * 16U]);
            acc_y = ::strix::attn_core::tile::mma<::strix::attn_core::tile::Operand::bf16>(fc, fs, acc_y);
        }
        __syncthreads();
    }

#pragma unroll
    for (std::uint32_t e = 0U; e < 8U; ++e) {
        const std::uint32_t li = wl * 16U + 2U * e + hw;
        const std::uint32_t p = wp * 16U + l16;
        if (li < valid_l) {
            const float decay = expf(s_acs[l0 + li]);
            const float xv = x_seq[static_cast<std::uint64_t>(t0 + l0 + li) * xs + static_cast<std::uint64_t>(h) * kP + p];
            acc_y[e] = acc_y[e] * decay + D_h * xv;
        }
    }

    // ---- Part B: Intra-chunk causal lower-triangular Y_diag += (L * precomputed_CB) @ X_hat ----
    const std::uint32_t s_end = l0 + valid_l;
    for (std::uint32_t s0 = 0U; s0 < s_end; s0 += 16U) {
        const std::uint32_t valid_s = (valid_chunk - s0 < 16U) ? (valid_chunk - s0) : 16U;

#pragma unroll
        for (std::uint32_t idx = tid; idx < 16U * kP; idx += 256U) {
            const std::uint32_t si = idx >> 6U;
            const std::uint32_t p = idx & 63U;
            float xv = 0.0f;
            if (si < valid_s) {
                xv = dt_ch_ptr[s0 + si] *
                     x_seq[static_cast<std::uint64_t>(t0 + s0 + si) * xs + static_cast<std::uint64_t>(h) * kP + p];
            }
            u_lds.diag.s_X[p][si] = c3_f32_to_bf16(xv);
        }
#pragma unroll
        for (std::uint32_t idx = tid; idx < kTileL * 16U; idx += 256U) {
            const std::uint32_t li = idx >> 4U;
            const std::uint32_t si = idx & 15U;
            std::uint16_t m_bf16 = 0U;
            if (li < valid_l && si < valid_s && (s0 + si) <= (l0 + li)) {
                const float cb = cb_group_ptr[static_cast<std::size_t>(l0 + li) * kQ + (s0 + si)];
                const float seg = fminf(0.0f, s_acs[l0 + li] - s_acs[s0 + si]);
                m_bf16 = c3_f32_to_bf16(cb * expf(seg));
            }
            u_lds.diag.s_M[li][si] = m_bf16;
        }
        __syncthreads();

        // Single WMMA: acc_y[16, 16] += M[16, 16] @ X_hat[16, 16]^T
        const auto fm = ::strix::attn_core::tile::frag32(&u_lds.diag.s_M[wl * 16U + l16][0]);
        const auto fx = ::strix::attn_core::tile::frag32(&u_lds.diag.s_X[wp * 16U + l16][0]);
        acc_y = ::strix::attn_core::tile::mma<::strix::attn_core::tile::Operand::bf16>(fm, fx, acc_y);
        __syncthreads();
    }

#pragma unroll
    for (std::uint32_t e = 0U; e < 8U; ++e) {
        const std::uint32_t li = wl * 16U + 2U * e + hw;
        const std::uint32_t p = wp * 16U + l16;
        if (li < valid_l) {
            y_seq_out[static_cast<std::uint64_t>(t0 + l0 + li) * ys + static_cast<std::uint64_t>(h) * kP + p] = acc_y[e];
        }
    }
}

// Fused MambaRMSNormGated emitting FP16/BF16 directly to d_act_16 with RowLayout stride!
// Eliminates d_mamba_out_f32 DRAM write+read AND launch_f32_to_f16 (23 launches/chunk).
template <bool OutIsF16>
__global__ __launch_bounds__(256) void mamba2_rms_norm_gated_to_16_kernel(
    m2::Mamba2Shape shape,
    const float* __restrict__ y_all, std::uint32_t y_row_stride,
    const float* __restrict__ z_all, std::uint32_t z_row_stride,
    const float* __restrict__ norm_weight,
    std::uint16_t* __restrict__ out_16, std::uint32_t out_row_stride) {
    const std::uint32_t g = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (g >= shape.local_groups) return;

    const std::uint32_t d_inner = shape.d_inner();
    const std::uint32_t gsz = shape.group_size();
    const std::uint64_t ys = ::strix::core::causal_conv::effective_row_stride(d_inner, y_row_stride);
    const std::uint64_t zs = ::strix::core::causal_conv::effective_row_stride(d_inner, z_row_stride);
    const std::uint64_t os = (out_row_stride != 0U) ? static_cast<std::uint64_t>(out_row_stride) : static_cast<std::uint64_t>(d_inner);

    const std::uint32_t base = g * gsz;
    const float* y_g = y_all + static_cast<std::uint64_t>(row) * ys + base;
    const float* z_g = z_all + static_cast<std::uint64_t>(row) * zs + base;
    const float* w_g = norm_weight + base;
    std::uint16_t* out_g = out_16 + static_cast<std::uint64_t>(row) * os + base;

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave_id = tid >> 5U;
    const std::uint32_t lane = tid & 31U;

    __shared__ float s_wave_sums[8];
    __shared__ float s_inv_rms;

    if (gsz <= 1024U) {
        float v_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float z_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float local_sq = 0.0f;
#pragma unroll
        for (std::uint32_t it = 0U; it < 4U; ++it) {
            const std::uint32_t j = tid + it * 256U;
            if (j < gsz) {
                const float yv = y_g[j];
                const float zv = z_g[j];
                const float sz = zv / (1.0f + expf(-zv));
                if (!shape.norm_before_gate) {
                    const float v = yv * sz;
                    v_reg[it] = v;
                    local_sq += v * v;
                } else {
                    v_reg[it] = yv;
                    z_reg[it] = sz;
                    local_sq += yv * yv;
                }
            }
        }
        const float w_sum = c3_wave32_sum(local_sq);
        if (lane == 0U) s_wave_sums[wave_id] = w_sum;
        __syncthreads();
        if (tid == 0U) {
            float total = 0.0f;
#pragma unroll
            for (std::uint32_t w = 0U; w < 8U; ++w) total += s_wave_sums[w];
            s_inv_rms = 1.0f / sqrtf(total / static_cast<float>(gsz) + shape.rms_eps);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms;
#pragma unroll
        for (std::uint32_t it = 0U; it < 4U; ++it) {
            const std::uint32_t j = tid + it * 256U;
            if (j < gsz) {
                const float out_v = !shape.norm_before_gate
                    ? (v_reg[it] * inv_rms * w_g[j])
                    : ((v_reg[it] * inv_rms * w_g[j]) * z_reg[it]);
                out_g[j] = OutIsF16 ? c3_f32_to_fp16(out_v) : c3_f32_to_bf16(out_v);
            }
        }
        return;
    }

    // General gsz > 1024 fallback
    float local_sq = 0.0f;
    for (std::uint32_t j = tid; j < gsz; j += 256U) {
        const float yv = y_g[j];
        const float v = !shape.norm_before_gate ? (yv * (z_g[j] / (1.0f + expf(-z_g[j])))) : yv;
        local_sq += v * v;
    }
    const float w_sum = c3_wave32_sum(local_sq);
    if (lane == 0U) s_wave_sums[wave_id] = w_sum;
    __syncthreads();
    if (tid == 0U) {
        float total = 0.0f;
#pragma unroll
        for (std::uint32_t w = 0U; w < 8U; ++w) total += s_wave_sums[w];
        s_inv_rms = 1.0f / sqrtf(total / static_cast<float>(gsz) + shape.rms_eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;
    for (std::uint32_t j = tid; j < gsz; j += 256U) {
        const float yv = y_g[j];
        const float sz = z_g[j] / (1.0f + expf(-z_g[j]));
        const float out_v = !shape.norm_before_gate
            ? (yv * sz * inv_rms * w_g[j])
            : ((yv * inv_rms * w_g[j]) * sz);
        out_g[j] = OutIsF16 ? c3_f32_to_fp16(out_v) : c3_f32_to_bf16(out_v);
    }
}

hipError_t enqueue_mamba2_chunk_prefill_fast(
    const m2::Mamba2Shape& shape, const m2::Mamba2LayerWeightsView& weights,
    std::uint32_t seq_len, float* in_proj_seq,
    const float* conv_state_in, float* conv_state_out,
    const float* ssm_state_in, float* ssm_state_out,
    std::uint16_t* out_16, std::uint32_t out_16_row_stride, bool out_is_f16,
    float* workspace, float* cb_ws, float* xbc_out, float* out_f32, hipStream_t stream) {
    if (shape.head_dim != 64U || shape.state_size != 128U || shape.chunk_size != 128U || seq_len < 16U) {
        return hipErrorNotSupported;
    }

    const m2::Mamba2ChunkWorkspaceLayout layout = m2::make_chunk_workspace_layout(shape, seq_len, true);
    const m2::Mamba2ChunkWorkspaceView ws = m2::Mamba2ChunkWorkspaceView::bind(workspace, layout);
    const m2::ChunkLaunchPlan plan = m2::make_chunk_launch_plan(shape, seq_len);
    const std::uint32_t eff_in_stride = static_cast<std::uint32_t>(shape.effective_in_proj_stride(0U));

    // Stage 0: Conv1d sequence (2D Halo-3 out-of-place when seq_len >= 512 -> 192/96 CTAs instead of 24/12!)
    const bool use_2d_conv = (xbc_out != nullptr) && (seq_len >= m2::kChunkConv2dMinSeqLen);
    const std::uint32_t conv_grid_y = use_2d_conv ? m2::conv_seq_grid_y(seq_len, false) : 1U;
    const std::uint32_t eff_xbc_stride = use_2d_conv ? shape.conv_channels() : eff_in_stride;
    hipLaunchKernelGGL(m2::mamba2_conv1d_sequence_kernel, dim3(plan.conv_grid_x, conv_grid_y, 1U),
                       dim3(m2::kConvBlockThreads, 1U, 1U), 0, stream,
                       shape, seq_len, in_proj_seq + shape.xbc_offset(), eff_in_stride,
                       use_2d_conv ? xbc_out : static_cast<float*>(nullptr),
                       use_2d_conv ? shape.conv_channels() : 0U,
                       conv_state_in, conv_state_out,
                       weights.conv_weight, weights.conv_bias, static_cast<float*>(nullptr));
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    const float* x_src = use_2d_conv ? xbc_out : (in_proj_seq + shape.xbc_offset());
    const float* b_src = x_src + shape.d_inner();
    const float* c_src = b_src + shape.gn();
    const float* dt_src = in_proj_seq + shape.dt_offset();

    // Stage 1: dt discretization + a_cumsum + decay_to_end
    hipLaunchKernelGGL(m2::mamba2_chunk_cumsum_kernel, dim3(shape.local_heads, plan.num_chunks, 1U),
                       dim3(m2::kChunkCumsumThreads, 1U, 1U), 0, stream,
                       shape, seq_len, dt_src, eff_in_stride, weights.dt_bias, weights.a_log,
                       ws.dt_chunk, ws.a_chunk, ws.a_cumsum, ws.decay_to_end);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 2 (WMMA!): Parallel intra-chunk states
    hipLaunchKernelGGL(mamba2_chunk_state_wmma_kernel, dim3(shape.local_heads, plan.num_chunks, 1U),
                       dim3(256U, 1U, 1U), 0, stream,
                       shape, seq_len, x_src, eff_xbc_stride, b_src, eff_xbc_stride,
                       ws.dt_chunk, ws.decay_to_end, ws.chunk_states);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 3: Inter-chunk state scan
    hipLaunchKernelGGL(m2::mamba2_chunk_scan_state_kernel, dim3(plan.state_grid_x, 1U, 1U),
                       dim3(m2::kStepBlockThreads, 1U, 1U), 0, stream,
                       shape, plan.num_chunks, ws.a_cumsum, ssm_state_in, ssm_state_out, ws.chunk_states);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 3.5 (WMMA!): Group-shared C @ B^T (8 groups instead of 64 heads!)
    hipLaunchKernelGGL(mamba2_group_cb_wmma_kernel, dim3(shape.local_groups * 4U, plan.num_chunks, 1U),
                       dim3(256U, 1U, 1U), 0, stream,
                       shape, seq_len, b_src, eff_xbc_stride, c_src, eff_xbc_stride, cb_ws);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 4 (WMMA!): Chunk outputs Y_off + Y_diag + D*x (using precomputed group C @ B^T!)
    hipLaunchKernelGGL(mamba2_chunk_output_wmma_kernel, dim3(shape.local_heads * 4U, plan.num_chunks, 1U),
                       dim3(256U, 1U, 1U), 0, stream,
                       shape, seq_len, x_src, eff_xbc_stride, c_src, eff_xbc_stride, cb_ws,
                       weights.d, ws.dt_chunk, ws.a_cumsum, ws.chunk_states, ws.y_scratch, 0U);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 5: Fused MambaRMSNormGated to FP32 (for IU4 dense out_proj) or directly to FP16/BF16 d_act_16!
    if (out_f32 != nullptr) {
        return m2::enqueue_rms_norm_gated(shape, seq_len, ws.y_scratch, 0U, in_proj_seq + shape.z_offset(),
                                          eff_in_stride, weights.norm_weight, out_f32, 0U, stream);
    }
    if (out_is_f16) {
        hipLaunchKernelGGL((mamba2_rms_norm_gated_to_16_kernel<true>), dim3(shape.local_groups, seq_len, 1U),
                           dim3(256U, 1U, 1U), 0, stream,
                           shape, ws.y_scratch, 0U, in_proj_seq + shape.z_offset(), eff_in_stride,
                           weights.norm_weight, out_16, out_16_row_stride);
    } else {
        hipLaunchKernelGGL((mamba2_rms_norm_gated_to_16_kernel<false>), dim3(shape.local_groups, seq_len, 1U),
                           dim3(256U, 1U, 1U), 0, stream,
                           shape, ws.y_scratch, 0U, in_proj_seq + shape.z_offset(), eff_in_stride,
                           weights.norm_weight, out_16, out_16_row_stride);
    }
    return hipGetLastError();
}

struct Cascade3FlashArgs {
    const float* q;
    float* out;
    unsigned* failure;
    const std::uint16_t* k_cache;
    const std::uint16_t* v_cache;
    unsigned rows;
    unsigned heads;
    unsigned kv_heads;
    unsigned q_stride;
    unsigned pos0;
    unsigned capacity;
};

struct Cascade3FlashPolicy {
    using Args = Cascade3FlashArgs;
    using Shape = ::strix::attn_core::dense::Shape<128U, 16U, 1U, 16U>;
    static constexpr float kScaleLog2 = 0.088388347648318440F * 1.44269504088896341F;
    static constexpr ::strix::attn_core::tile::Operand kOp = ::strix::attn_core::tile::Operand::bf16;
    static constexpr bool kValueRows = true;

    __device__ static bool valid(const Args& a) {
        return a.rows != 0U && a.heads == a.kv_heads * 16U && a.pos0 + a.rows <= a.capacity;
    }
    __host__ __device__ static unsigned rows(const Args& a) { return a.rows; }
    __device__ static unsigned position(const Args& a) { return a.pos0; }
    __device__ static unsigned window(const Args&) { return 0U; }
    __device__ static const float* query(const Args& a, unsigned row, unsigned h) {
        return a.q + static_cast<std::size_t>(row) * a.q_stride + static_cast<std::size_t>(h) * 128U;
    }
    __device__ static float* out(const Args& a, unsigned row, unsigned h) {
        return a.out + (static_cast<std::size_t>(row) * a.heads + h) * 128U;
    }
    __device__ static const std::uint16_t* key(const Args& a, unsigned p, unsigned kvh) {
        return a.k_cache + (static_cast<std::size_t>(p) * a.kv_heads + kvh) * 128U;
    }
    __device__ static const std::uint16_t* value(const Args& a, unsigned p, unsigned kvh) {
        return a.v_cache + (static_cast<std::size_t>(p) * a.kv_heads + kvh) * 128U;
    }
    __device__ static unsigned* failure(const Args& a) { return a.failure; }
};

unsigned flash_splits_for(unsigned rows, unsigned heads, unsigned kv_heads, unsigned context,
                          std::size_t ws_floats) {
    const unsigned groups = ((rows + 15U) / 16U) * kv_heads;
    const unsigned tiles = context / 16U;
    unsigned s = std::max(1U, std::min({8U, (160U + groups - 1U) / groups, tiles / 32U}));
    while (s > 1U && ::strix::attn_core::dense::workspace_floats(rows, heads, 128U, s) > ws_floats) {
        --s;
    }
    return s;
}
#endif

// Vectorized deterministic atomic-free MoE routed gather + weighted sum (+ optional residual add).
__global__ __launch_bounds__(256) void moe_gather_weighted_add_kernel(
    const float* __restrict__ sorted_down_f32, const std::uint32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ topk_weights, float* __restrict__ dst_inout,
    std::uint32_t rows, std::uint32_t top_k, std::uint32_t hidden, bool add_to_dst) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (row >= rows) return;
    const std::size_t base_k = static_cast<std::size_t>(row) * top_k;

    if ((hidden & 3U) == 0U) {
        const std::uint32_t col4 = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
        const std::uint32_t h4 = hidden >> 2U;
        if (col4 >= h4) return;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* sd4 = reinterpret_cast<const float4*>(sorted_down_f32);
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            const std::uint32_t slot = tok_to_sorted[base_k + k];
            if (slot == 0xFFFFFFFFU) continue;
            const float wt = topk_weights[base_k + k];
            const float4 v = sd4[static_cast<std::size_t>(slot) * h4 + col4];
            acc.x = fmaf(wt, v.x, acc.x);
            acc.y = fmaf(wt, v.y, acc.y);
            acc.z = fmaf(wt, v.z, acc.z);
            acc.w = fmaf(wt, v.w, acc.w);
        }
        float4* dst4 = reinterpret_cast<float4*>(dst_inout);
        const std::size_t out_idx = static_cast<std::size_t>(row) * h4 + col4;
        if (add_to_dst) {
            float4 cur = dst4[out_idx];
            cur.x += acc.x;
            cur.y += acc.y;
            cur.z += acc.z;
            cur.w += acc.w;
            dst4[out_idx] = cur;
        } else {
            dst4[out_idx] = acc;
        }
        return;
    }

    const std::uint32_t col = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= hidden) return;
    float acc = 0.0f;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
        const std::uint32_t slot = tok_to_sorted[base_k + k];
        if (slot == 0xFFFFFFFFU) continue;
        const float wt = topk_weights[base_k + k];
        acc = fmaf(wt, sorted_down_f32[static_cast<std::size_t>(slot) * hidden + col], acc);
    }
    const std::size_t out_idx = static_cast<std::size_t>(row) * hidden + col;
    if (add_to_dst) dst_inout[out_idx] += acc;
    else dst_inout[out_idx] = acc;
}

bool profile_enabled() noexcept {
    static const bool on = []() {
        const char* ev = strix::envcfg::lookup_unrecorded("STRIX_C3_PROFILE");
        return ev != nullptr && ev[0] == '1';
    }();
    return on;
}

bool force_host_moe_csr() noexcept {
    static const bool on = []() {
        const char* ev = strix::envcfg::lookup_unrecorded("STRIX_C3_MOE_HOST_CSR");
        return ev != nullptr && ev[0] == '1';
    }();
    return on;
}

bool two_stream_ar_enabled() noexcept {
    static const bool on = []() {
        const char* ev = strix::envcfg::lookup_unrecorded("STRIX_C3_2STREAM_AR");
        if (ev == nullptr || ev[0] == '\0') return true;
        return ev[0] != '0';
    }();
    return on;
}

inline HipNextNormHint make_prefill_next_norm_hint(HipEngine::Impl& impl, std::uint32_t layer_idx,
                                                     std::uint32_t row_off, std::uint32_t rows,
                                                     bool use_f16_act) noexcept {
    HipNextNormHint hint{};
    const Config& c = impl.config;
    if (layer_idx + 1U < c.layers) {
        const LayerDevice& next_ld = impl.layers[layer_idx + 1U];
        const std::size_t off = static_cast<std::size_t>(row_off) * c.hidden;
        hint.norm_weight = next_ld.norm_weight;
        hint.eps = c.rms_eps;
        hint.rows = rows;
        hint.hidden = c.hidden;
        hint.out_f32 = impl.d_normed_f32 + off;
        hint.out_16 = impl.d_normed_16 + off;
        hint.emit_f32 = (next_ld.kind == LayerKind::moe) || !use_f16_act || impl.iu4_dense_turbo_active;
        hint.emit_16 = true;
        hint.out_is_f16 = use_f16_act;
    }
    return hint;
}

template <bool OutIsF16>
__global__ __launch_bounds__(256) void f32_to_16_strided_kernel(
    const float* __restrict__ src, std::uint16_t* __restrict__ dst,
    std::uint32_t rows, std::uint32_t cols, std::uint32_t dst_row_stride) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (row >= rows) return;
    const float* s = src + static_cast<std::size_t>(row) * cols;
    std::uint16_t* d = dst + static_cast<std::size_t>(row) * dst_row_stride;
    for (std::uint32_t col = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
         col < cols; col += static_cast<std::uint32_t>(gridDim.x * blockDim.x)) {
        d[col] = OutIsF16 ? c3_f32_to_fp16(s[col]) : c3_f32_to_bf16(s[col]);
    }
}

inline hipError_t launch_f32_to_16_strided(const float* src, std::uint16_t* dst,
                                           std::uint32_t rows, std::uint32_t cols,
                                           std::uint32_t dst_row_stride, bool out_is_f16,
                                           hipStream_t stream) {
    if (rows == 0U || cols == 0U) return hipSuccess;
    if (dst_row_stride == 0U || dst_row_stride == cols) {
        const std::size_t n = static_cast<std::size_t>(rows) * cols;
        return out_is_f16 ? launch_f32_to_f16(src, dst, n, stream) : launch_f32_to_bf16(src, dst, n, stream);
    }
    const dim3 grid((cols + 255U) / 256U, rows);
    if (out_is_f16) {
        hipLaunchKernelGGL((f32_to_16_strided_kernel<true>), grid, dim3(256U), 0, stream, src, dst, rows, cols, dst_row_stride);
    } else {
        hipLaunchKernelGGL((f32_to_16_strided_kernel<false>), grid, dim3(256U), 0, stream, src, dst, rows, cols, dst_row_stride);
    }
    return hipGetLastError();
}

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
// Opt-in --iu4-dense-turbo helpers: staged 16B add-inplace epilogue & fused ReLU^2 activation map.
struct Iu4StagedAddInplaceStore {
    static constexpr bool kStagedEpilogue = true;
    struct Writer {
        struct State {
            float* col_ptr;
            unsigned stride;
        };
        __device__ __forceinline__ State open(unsigned, const ::strix::core::f16_dense_tall::ColumnTile& ct,
                                              unsigned c) const {
            return State{ct.y + c, ct.stride};
        }
        __device__ __forceinline__ void put(const State& st, unsigned r, float v) const {
            st.col_ptr[std::size_t(r) * st.stride] += v;
        }
        __device__ __forceinline__ void close() const {}
        __device__ __forceinline__ void put_chunk(const ::strix::core::f16_dense_tall::ColumnTile& ct,
                                                  unsigned r, unsigned c,
                                                  ::strix::core::iu4a4_dense::detail::F4 v) const {
            float* const y = ct.y + std::size_t(r) * ct.stride + c;
            if ((reinterpret_cast<std::uintptr_t>(y) & 15U) == 0U) {
                const ::strix::core::iu4a4_dense::detail::F4 cur =
                    *reinterpret_cast<const ::strix::core::iu4a4_dense::detail::F4*>(y);
                *reinterpret_cast<::strix::core::iu4a4_dense::detail::F4*>(y) = cur + v;
            } else {
#pragma unroll
                for (unsigned q = 0; q < 4U; ++q) y[q] += v[q];
            }
        }
    };
    template <class Body>
    __device__ __forceinline__ void run(Body&& body) const {
        Writer w{};
        body(w);
    }
    __device__ __forceinline__ void put_chunk(const ::strix::core::f16_dense_tall::ColumnTile& ct,
                                              unsigned r, unsigned c,
                                              ::strix::core::iu4a4_dense::detail::F4 v) const {
        Writer w{};
        w.put_chunk(ct, r, c, v);
    }
};

struct Iu4Relu2Map {
    __device__ __forceinline__ static float apply(float a, float) {
        const float r = a > 0.0f ? a : 0.0f;
        return r * r;
    }
};

inline void enqueue_iu4_dense_gemm(const TurboDenseWeight& tw,
                                   const ::strix::core::iu4a4_dense::Act& act,
                                   float* out_f32, std::uint32_t out_stride,
                                   bool add_inplace, hipStream_t stream) {
    namespace ad = ::strix::core::iu4a4_dense;
    const ad::Weights w{tw.codes, tw.steps, tw.in_dim, tw.out_dim};
    const ad::OutCols cols{out_f32, out_stride, tw.out_dim / 16U};
    if (add_inplace) {
        ad::enqueue_gemm(w, act, cols, stream, Iu4StagedAddInplaceStore{});
    } else {
        ad::enqueue_gemm(w, act, cols, stream, ad::StagedRawStore{});
    }
}
#endif

void run_prefill_chunk(HipEngine::Impl& impl, std::span<const std::uint32_t> chunk_tokens,
                       std::uint32_t start_pos, bool compute_logits) {
    const Config& c = impl.config;
    const TpGeometry& tp = impl.tp;
    const auto rows = static_cast<std::uint32_t>(chunk_tokens.size());
    const std::uint32_t H = c.hidden;
    const std::uint32_t E = c.n_routed_experts;
    const std::uint32_t K = c.num_experts_per_tok;
    const bool is_tp = (tp.world_size > 1U);
    const bool use_f16_act = format_uses_fp16_act(impl.options.weight_format);
    const bool do_prof = profile_enabled();
    hipStream_t stream = impl.stream;

    double ms_mamba_gemm = 0.0, ms_mamba_ssd = 0.0, ms_attn_gemm = 0.0, ms_attn_flash = 0.0;
    double ms_moe_shared = 0.0, ms_moe_router = 0.0, ms_moe_bucket = 0.0, ms_moe_up = 0.0, ms_moe_down = 0.0, ms_moe_comb = 0.0;
    double ms_ar = 0.0;
    auto prof_sync = [&](double& acc) {
        if (!do_prof) return;
        C3_HIP_CK(hipStreamSynchronize(stream));
        acc += 0.0;
    };
    auto now_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto mark = [&](double& t0, double& bucket) {
        if (!do_prof) return;
        C3_HIP_CK(hipStreamSynchronize(stream));
        const double t1 = now_ms();
        bucket += (t1 - t0);
        t0 = t1;
    };
    (void)prof_sync;

    C3_HIP_CK(hipMemcpyAsync(impl.d_token_ids, chunk_tokens.data(),
                             static_cast<std::size_t>(rows) * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream));
    C3_HIP_CK(launch_embedding_lookup_batch(impl.embeddings, impl.d_token_ids, rows, H, impl.d_h, stream));

    std::vector<std::uint32_t> expert_counts(tp.local_n_experts, 0U);
    std::vector<std::uint32_t> expert_offsets(tp.local_n_experts + 1U, 0U);
    std::vector<std::uint32_t> expert_cursor(tp.local_n_experts, 0U);

    // Choose grouped MoE M-tile height: 128 for >=1536 rows (1-pass expert weights + 31 TFLOPs WMMA),
    // 64 for 769..1535 rows, 32 for <=768 rows.
    const auto choose_moe_bm = [](std::uint32_t n) -> std::uint32_t {
        return (n >= 1536U) ? 128U : ((n > 768U) ? 64U : 32U);
    };

    const bool use_device_csr = !force_host_moe_csr() && (tp.local_n_experts <= 128U) && (impl.d_moe_num_tiles != nullptr);
    const bool use_2stream = is_tp && (tp.world_size == 2U) && (rows >= 2048U) &&
                             two_stream_ar_enabled() && (impl.stream_comm != nullptr);
    const bool prof_1s = do_prof && !use_2stream;
    auto mark_1s = [&](double& t0, double& bucket) {
        if (!prof_1s) return;
        C3_HIP_CK(hipStreamSynchronize(stream));
        const double t1 = now_ms();
        bucket += (t1 - t0);
        t0 = t1;
    };
    (void)mark;

    const double t_2s_start = (do_prof && use_2stream) ? (C3_HIP_CK(hipStreamSynchronize(stream)), now_ms()) : 0.0;

    auto run_layer_compute_and_ar = [&](std::uint32_t l, const LayerDevice& ld,
                                        std::uint32_t row_off, std::uint32_t sub_rows,
                                        std::uint32_t pos_off, bool& norm_done_flag,
                                        int half_idx, bool async_comm, bool& ar_ready_flag) {
        const bool has_next_layer = (l + 1U < c.layers);
        const bool need_f32_norm = (ld.kind == LayerKind::moe) || !use_f16_act || impl.iu4_dense_turbo_active;
        const std::uint32_t moe_bm = choose_moe_bm(sub_rows);
        const std::size_t h_off = static_cast<std::size_t>(row_off) * H;
        float* const h_slice = impl.d_h + h_off;
        float* const partial_slice = impl.d_tp_partial + h_off;
        float* const normed_f32_slice = impl.d_normed_f32 + h_off;
        std::uint16_t* const normed_16_slice = impl.d_normed_16 + h_off;
        double tp0 = prof_1s ? (C3_HIP_CK(hipStreamSynchronize(stream)), now_ms()) : 0.0;

        if (async_comm && ar_ready_flag) {
            C3_HIP_CK(hipStreamWaitEvent(stream, impl.ev_ar_done[half_idx], 0));
        }

        if (!norm_done_flag) {
            C3_HIP_CK(launch_rmsnorm_bf16_gain(h_slice, ld.norm_weight, c.rms_eps, sub_rows, H,
                                               need_f32_norm ? normed_f32_slice : nullptr,
                                               normed_16_slice, use_f16_act, stream, need_f32_norm));
        }
        norm_done_flag = false;

        auto dispatch_ar = [&](std::uint32_t tag_kind) {
            const HipNextNormHint hint = make_prefill_next_norm_hint(impl, l, row_off, sub_rows, use_f16_act);
            if (async_comm) {
                C3_HIP_CK(hipEventRecord(impl.ev_comp_done[half_idx], stream));
                C3_HIP_CK(hipStreamWaitEvent(impl.stream_comm, impl.ev_comp_done[half_idx], 0));
                tp_all_reduce_and_add_slice(impl, row_off, sub_rows, l, tag_kind, has_next_layer,
                                            impl.stream_comm, hint.norm_weight ? &hint : nullptr, &norm_done_flag);
                C3_HIP_CK(hipEventRecord(impl.ev_ar_done[half_idx], impl.stream_comm));
                ar_ready_flag = true;
            } else {
                tp_all_reduce_and_add_slice(impl, row_off, sub_rows, l, tag_kind, has_next_layer,
                                            stream, hint.norm_weight ? &hint : nullptr, &norm_done_flag);
                mark_1s(tp0, ms_ar);
            }
        };

        switch (ld.kind) {
        case LayerKind::mamba2: {
            const std::uint32_t m = ld.kind_index;
            const bool out_f16 = format_uses_fp16_act(ld.mamba.out_proj.format);
            const bool in_iu4 = impl.iu4_dense_turbo_active && ld.mamba.in_proj.turbo.valid();
            const bool out_iu4 = impl.iu4_dense_turbo_active && ld.mamba.out_proj.turbo.valid();
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            if (in_iu4) {
                namespace ad = ::strix::core::iu4a4_dense;
                const ad::Act act{impl.d_dense_a4_codes, impl.d_dense_a4_u, impl.d_dense_a4_base, sub_rows, H};
                ad::enqueue_quantise(normed_f32_slice, H, act, stream);
                enqueue_iu4_dense_gemm(ld.mamba.in_proj.turbo, act, impl.d_mamba_in_proj,
                                       tp.mamba_local.in_proj_width(), false, stream);
                C3_HIP_CK(hipGetLastError());
            } else
#endif
            {
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.mamba.in_proj, normed_16_slice,
                                                  impl.d_mamba_in_proj, nullptr, sub_rows, GemmEpilogue::none, stream));
            }
            mark_1s(tp0, ms_mamba_gemm);

            bool mamba_fused_16 = false;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            const hipError_t m_err = enqueue_mamba2_chunk_prefill_fast(
                tp.mamba_local, ld.mamba.weights_view(), sub_rows, impl.d_mamba_in_proj,
                impl.mamba_conv_states[m], impl.mamba_conv_states[m],
                impl.mamba_ssm_states[m], impl.mamba_ssm_states[m],
                impl.d_act_16, impl.act_16_row_stride, out_f16,
                impl.d_mamba_chunk_ws, impl.d_mamba_cb_ws, impl.d_mamba_xbc_ws,
                out_iu4 ? impl.d_mamba_out_f32 : nullptr, stream);
            if (m_err == hipSuccess) {
                mamba_fused_16 = !out_iu4;
            } else if (m_err != hipErrorNotSupported) {
                C3_HIP_CK(m_err);
            } else {
                C3_HIP_CK(m2::enqueue_chunk_prefill(
                    tp.mamba_local, ld.mamba.weights_view(), sub_rows, impl.d_mamba_in_proj, 0U,
                    impl.mamba_conv_states[m], impl.mamba_conv_states[m],
                    impl.mamba_ssm_states[m], impl.mamba_ssm_states[m],
                    impl.d_mamba_out_f32, 0U, impl.d_mamba_chunk_ws, stream,
                    impl.d_mamba_xbc_ws, 0U));
            }
#else
            m2::host::chunk_prefill(
                tp.mamba_local, ld.mamba.weights_view(), sub_rows, impl.d_mamba_in_proj, 0U,
                impl.mamba_conv_states[m], impl.mamba_conv_states[m],
                impl.mamba_ssm_states[m], impl.mamba_ssm_states[m],
                impl.d_mamba_out_f32, 0U, impl.d_mamba_chunk_ws);
#endif
            mark_1s(tp0, ms_mamba_ssd);

            if (!mamba_fused_16 && !out_iu4) {
                C3_HIP_CK(launch_f32_to_16_strided(impl.d_mamba_out_f32, impl.d_act_16,
                                                   sub_rows, tp.mamba_local.d_inner(),
                                                   impl.act_16_row_stride, out_f16, stream));
            }

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            if (out_iu4) {
                namespace ad = ::strix::core::iu4a4_dense;
                const std::uint32_t d_in = tp.mamba_local.d_inner();
                const ad::Act act{impl.d_dense_a4_codes, impl.d_dense_a4_u, impl.d_dense_a4_base, sub_rows, d_in};
                ad::enqueue_quantise(impl.d_mamba_out_f32, d_in, act, stream);
                enqueue_iu4_dense_gemm(ld.mamba.out_proj.turbo, act, is_tp ? partial_slice : h_slice,
                                       H, !is_tp, stream);
                C3_HIP_CK(hipGetLastError());
                mark_1s(tp0, ms_mamba_gemm);
                if (is_tp) {
                    dispatch_ar(kAllReduceTagMamba);
                }
            } else
#endif
            if (is_tp) {
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.mamba.out_proj, impl.d_act_16,
                                                  partial_slice, nullptr, sub_rows, GemmEpilogue::none, stream,
                                                  impl.act_16_row_stride));
                mark_1s(tp0, ms_mamba_gemm);
                dispatch_ar(kAllReduceTagMamba);
            } else {
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.mamba.out_proj, impl.d_act_16,
                                                  h_slice, nullptr, sub_rows, GemmEpilogue::add_inplace, stream,
                                                  impl.act_16_row_stride));
                mark_1s(tp0, ms_mamba_gemm);
            }
            break;
        }
        case LayerKind::attention: {
            const std::uint32_t a = ld.kind_index;
            const bool qkv_iu4 = impl.iu4_dense_turbo_active && ld.attn.qkv_proj.turbo.valid();
            const bool o_iu4 = impl.iu4_dense_turbo_active && ld.attn.o_proj.turbo.valid();
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            if (qkv_iu4) {
                namespace ad = ::strix::core::iu4a4_dense;
                const ad::Act act{impl.d_dense_a4_codes, impl.d_dense_a4_u, impl.d_dense_a4_base, sub_rows, H};
                ad::enqueue_quantise(normed_f32_slice, H, act, stream);
                enqueue_iu4_dense_gemm(ld.attn.qkv_proj.turbo, act, impl.d_attn_qkv_f32,
                                       tp.local_qkv_w, false, stream);
                C3_HIP_CK(hipGetLastError());
            } else
#endif
            {
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.attn.qkv_proj, normed_16_slice,
                                                  impl.d_attn_qkv_f32, nullptr, sub_rows, GemmEpilogue::none, stream));
            }
            mark_1s(tp0, ms_attn_gemm);

            // Zero-copy KV append: Q stays in-place inside d_attn_qkv_f32 (stride = local_qkv_w)!
            const dim3 unpack_grid((tp.local_kv_w + 255U) / 256U, sub_rows);
            hipLaunchKernelGGL(kv_append_from_qkv_batch_kernel, unpack_grid, dim3(256U), 0, stream,
                               impl.d_attn_qkv_f32,
                               impl.attn_k_caches[a], impl.attn_v_caches[a],
                               pos_off, sub_rows, tp.local_q_w, tp.local_kv_w);
            C3_HIP_CK(hipGetLastError());

            const std::uint32_t gqa = tp.local_q_heads / tp.local_kv_heads;
            bool used_flash = false;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            if (c.head_dim == 128U && gqa == 16U && sub_rows >= 16U) {
                Cascade3FlashArgs fa{};
                fa.q = impl.d_attn_qkv_f32;
                fa.out = impl.d_attn_out_f32;
                fa.failure = impl.d_attn_flash_fail;
                fa.k_cache = impl.attn_k_caches[a];
                fa.v_cache = impl.attn_v_caches[a];
                fa.rows = sub_rows;
                fa.heads = tp.local_q_heads;
                fa.kv_heads = tp.local_kv_heads;
                fa.q_stride = tp.local_qkv_w;
                fa.pos0 = pos_off;
                fa.capacity = tp.kv_cache_positions;
                const unsigned splits = flash_splits_for(sub_rows, tp.local_q_heads, tp.local_kv_heads,
                                                         pos_off + sub_rows, impl.attn_flash_ws_floats);
                C3_HIP_CK((::strix::attn_core::dense::launch<Cascade3FlashPolicy, true>(
                    fa, tp.local_q_heads, stream, splits > 1U ? impl.d_attn_flash_ws : nullptr, splits)));
                used_flash = true;
            }
#else
            (void)gqa;
#endif
            if (!used_flash) {
                const dim3 attn_grid(tp.local_q_heads, sub_rows);
                hipLaunchKernelGGL(nope_gqa_prefill_generic_kernel, attn_grid, dim3(128U), 0, stream,
                                   impl.d_attn_qkv_f32, tp.local_qkv_w,
                                   impl.attn_k_caches[a], impl.attn_v_caches[a],
                                   pos_off, sub_rows, tp.local_q_heads, tp.local_kv_heads, c.head_dim,
                                   impl.d_attn_out_f32);
                C3_HIP_CK(hipGetLastError());
            }
            mark_1s(tp0, ms_attn_flash);

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            if (o_iu4) {
                namespace ad = ::strix::core::iu4a4_dense;
                const ad::Act act{impl.d_dense_a4_codes, impl.d_dense_a4_u, impl.d_dense_a4_base, sub_rows, tp.local_q_w};
                ad::enqueue_quantise(impl.d_attn_out_f32, tp.local_q_w, act, stream);
                enqueue_iu4_dense_gemm(ld.attn.o_proj.turbo, act, is_tp ? partial_slice : h_slice,
                                       H, !is_tp, stream);
                C3_HIP_CK(hipGetLastError());
                mark_1s(tp0, ms_attn_gemm);
                if (is_tp) {
                    dispatch_ar(kAllReduceTagAttn);
                }
            } else
#endif
            {
                C3_HIP_CK(launch_f32_to_16_strided(impl.d_attn_out_f32, impl.d_act_16,
                                                   sub_rows, tp.local_q_w,
                                                   impl.act_16_row_stride,
                                                   format_uses_fp16_act(ld.attn.o_proj.format), stream));

                if (is_tp) {
                    C3_HIP_CK(launch_matrix_gemm_16_a(ld.attn.o_proj, impl.d_act_16,
                                                      partial_slice, nullptr, sub_rows, GemmEpilogue::none, stream,
                                                      impl.act_16_row_stride));
                    mark_1s(tp0, ms_attn_gemm);
                    dispatch_ar(kAllReduceTagAttn);
                } else {
                    C3_HIP_CK(launch_matrix_gemm_16_a(ld.attn.o_proj, impl.d_act_16,
                                                      h_slice, nullptr, sub_rows, GemmEpilogue::add_inplace, stream,
                                                      impl.act_16_row_stride));
                    mark_1s(tp0, ms_attn_gemm);
                }
            }
            break;
        }
        case LayerKind::moe: {
            float* moe_dst = is_tp ? partial_slice : h_slice;
            bool add_routed = !is_tp;

            // 1. Router GEMM (opt-in turbo: FP16 WMMA with exact fallback guard; default: exact FP32 tiled)
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            const bool use_router_wmma =
                (impl.moe_iu4_turbo_active || impl.iu4_dense_turbo_active) &&
                ld.moe.router_weight_f16 != nullptr && impl.d_router_wmma_flags != nullptr &&
                ::strix::moe_core::router_f16_wmma::supported(sub_rows, H, E);
            if (use_router_wmma) {
                ::strix::moe_core::router_f16_wmma::hip::logits(
                    normed_f32_slice, ld.moe.router_weight_f16, ld.moe.router_weight,
                    impl.d_router_logits, sub_rows, H, E, impl.d_router_wmma_flags, stream,
                    impl.d_router_wmma_overflow);
            } else
#endif
            {
                const dim3 r_grid((E + 127U) / 128U, (sub_rows + 31U) / 32U);
                hipLaunchKernelGGL(fp32_router_gemm_tiled_kernel, r_grid, dim3(256U), 0, stream,
                                   ld.moe.router_weight, normed_f32_slice, impl.d_router_logits, sub_rows, E, H);
                C3_HIP_CK(hipGetLastError());
            }

            C3_HIP_CK(launch_moe_router_topk_from_logits(
                impl.d_router_logits, ld.moe.router_bias, sub_rows, E, K,
                c.n_group, c.topk_group, c.norm_topk_prob, c.routed_scaling_factor,
                impl.d_topk_ids, impl.d_topk_weights, stream));
            mark_1s(tp0, ms_moe_router);

            // 2. Shared expert (opt-in iu4-dense-turbo: IU4 WMMA + fused ReLU^2 quant; default: W4A16 fused ReLU^2)
            if (c.n_shared_experts > 0U) {
                const bool sh_iu4 = impl.iu4_dense_turbo_active &&
                                    ld.moe.shared_up.turbo.valid() && ld.moe.shared_down.turbo.valid() &&
                                    impl.d_shared_up_f32 != nullptr;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
                if (sh_iu4) {
                    namespace ad = ::strix::core::iu4a4_dense;
                    const ad::Act act_in{impl.d_dense_a4_codes, impl.d_dense_a4_u, impl.d_dense_a4_base, sub_rows, H};
                    ad::enqueue_quantise(normed_f32_slice, H, act_in, stream);
                    enqueue_iu4_dense_gemm(ld.moe.shared_up.turbo, act_in, impl.d_shared_up_f32,
                                           tp.local_shared_inter, false, stream);
                    const ad::Act act_mid{impl.d_dense_a4_codes, impl.d_dense_a4_u, impl.d_dense_a4_base,
                                          sub_rows, tp.local_shared_inter};
                    ad::enqueue_quantise_map2<Iu4Relu2Map>(impl.d_shared_up_f32, nullptr, tp.local_shared_inter,
                                                          act_mid, stream);
                    enqueue_iu4_dense_gemm(ld.moe.shared_down.turbo, act_mid, moe_dst, H, !is_tp, stream);
                    C3_HIP_CK(hipGetLastError());
                } else
#endif
                {
                    C3_HIP_CK(launch_matrix_gemm_16_a(ld.moe.shared_up, normed_16_slice,
                                                      nullptr, impl.d_shared_act_16, sub_rows,
                                                      GemmEpilogue::relu2_to_16, stream));
                    C3_HIP_CK(launch_matrix_gemm_16_a(ld.moe.shared_down, impl.d_shared_act_16,
                                                      moe_dst, nullptr, sub_rows,
                                                      is_tp ? GemmEpilogue::none : GemmEpilogue::add_inplace, stream));
                }
                add_routed = true;
            }
            mark_1s(tp0, ms_moe_shared);

            // 3. Bucket token-expert pairs and build split full/tail grouped WMMA tile queues
            const std::uint32_t total_slots = sub_rows * K;
            const bool use_iu4_turbo = impl.moe_iu4_turbo_active && ld.moe.turbo_experts.valid();
            const bool split_tails = (moe_bm == 128U) && !impl.moe_legacy_combine && !use_iu4_turbo;
            const bool use_direct_atomic = !impl.moe_legacy_combine && !use_iu4_turbo;
            std::uint32_t num_tiles_full = 0U;
            std::uint32_t num_tiles_tail64 = 0U;
            std::uint32_t num_tiles_tail32 = 0U;
            const std::uint32_t* d_num_full_ptr = nullptr;
            const std::uint32_t* d_num_tail64_ptr = nullptr;
            const std::uint32_t* d_num_tail32_ptr = nullptr;
            if (use_device_csr) {
                hipLaunchKernelGGL(moe_build_csr_and_tiles_kernel, dim3(1U), dim3(256U), 0, stream,
                                   impl.d_topk_ids, impl.d_topk_weights, total_slots, K,
                                   tp.expert_begin, tp.local_n_experts, moe_bm, split_tails,
                                   impl.d_sorted_tok_idx, impl.d_sorted_weights, impl.d_tok_to_sorted,
                                   impl.d_moe_tiles, impl.d_moe_tiles_tail64, impl.d_moe_tiles_tail32,
                                   impl.d_moe_num_tiles);
                C3_HIP_CK(hipGetLastError());
                if (split_tails) {
                    num_tiles_full = (total_slots / 128U) + tp.local_n_experts;
                    num_tiles_tail64 = tp.local_n_experts;
                    num_tiles_tail32 = tp.local_n_experts;
                    d_num_full_ptr = impl.d_moe_num_tiles;
                    d_num_tail64_ptr = impl.d_moe_num_tiles + 1U;
                    d_num_tail32_ptr = impl.d_moe_num_tiles + 2U;
                } else {
                    num_tiles_full = ((total_slots + moe_bm - 1U) / moe_bm) + tp.local_n_experts;
                    d_num_full_ptr = impl.d_moe_num_tiles;
                }
            } else {
                const std::size_t tk_bytes = static_cast<std::size_t>(total_slots) * sizeof(std::uint32_t);
                const std::size_t wt_bytes = static_cast<std::size_t>(total_slots) * sizeof(float);
                std::vector<float> h_topk_weights(use_direct_atomic ? total_slots : 0U);
                C3_HIP_CK(hipMemcpyAsync(impl.h_pinned_topk_ids, impl.d_topk_ids, tk_bytes,
                                         hipMemcpyDeviceToHost, stream));
                if (use_direct_atomic) {
                    C3_HIP_CK(hipMemcpyAsync(h_topk_weights.data(), impl.d_topk_weights, wt_bytes,
                                             hipMemcpyDeviceToHost, stream));
                }
                C3_HIP_CK(hipStreamSynchronize(stream));

                std::fill(expert_counts.begin(), expert_counts.end(), 0U);
                for (std::uint32_t i = 0U; i < total_slots; ++i) {
                    const std::uint32_t ge = impl.h_pinned_topk_ids[i];
                    if (ge >= tp.expert_begin && ge < tp.expert_begin + tp.local_n_experts) {
                        ++expert_counts[ge - tp.expert_begin];
                    }
                }
                expert_offsets[0] = 0U;
                for (std::uint32_t le = 0U; le < tp.local_n_experts; ++le) {
                    const std::uint32_t cnt = expert_counts[le];
                    expert_offsets[le + 1U] = expert_offsets[le] + cnt;
                    expert_cursor[le] = expert_offsets[le];
                    if (split_tails) {
                        const std::uint32_t n_full = cnt >> 7U;
                        for (std::uint32_t f = 0U; f < n_full; ++f) {
                            impl.h_pinned_moe_tiles[num_tiles_full++] = MoeTileDesc{le, expert_offsets[le] + f * 128U, 128U};
                        }
                        const std::uint32_t rem = cnt & 127U;
                        const std::uint32_t rem_off = expert_offsets[le] + n_full * 128U;
                        if (rem > 64U) {
                            impl.h_pinned_moe_tiles[num_tiles_full++] = MoeTileDesc{le, rem_off, rem};
                        } else if (rem > 32U) {
                            impl.h_pinned_moe_tiles_tail64[num_tiles_tail64++] = MoeTileDesc{le, rem_off, rem};
                        } else if (rem > 0U) {
                            impl.h_pinned_moe_tiles_tail32[num_tiles_tail32++] = MoeTileDesc{le, rem_off, rem};
                        }
                    } else {
                        for (std::uint32_t off = 0U; off < cnt; off += moe_bm) {
                            const std::uint32_t tc = std::min<std::uint32_t>(moe_bm, cnt - off);
                            impl.h_pinned_moe_tiles[num_tiles_full++] = MoeTileDesc{le, expert_offsets[le] + off, tc};
                        }
                    }
                }
                const std::uint32_t local_slots = expert_offsets[tp.local_n_experts];

                for (std::uint32_t r = 0U; r < sub_rows; ++r) {
                    for (std::uint32_t k = 0U; k < K; ++k) {
                        const std::uint32_t flat = r * K + k;
                        const std::uint32_t ge = impl.h_pinned_topk_ids[flat];
                        if (ge >= tp.expert_begin && ge < tp.expert_begin + tp.local_n_experts) {
                            const std::uint32_t le = ge - tp.expert_begin;
                            const std::uint32_t dst = expert_cursor[le]++;
                            impl.h_pinned_sorted_tok_idx[dst] = r;
                            if (use_direct_atomic) impl.h_pinned_sorted_weights[dst] = h_topk_weights[flat];
                            impl.h_pinned_tok_to_sorted[flat] = dst;
                        } else {
                            impl.h_pinned_tok_to_sorted[flat] = 0xFFFFFFFFU;
                        }
                    }
                }

                if (local_slots > 0U) {
                    C3_HIP_CK(hipMemcpyAsync(impl.d_sorted_tok_idx, impl.h_pinned_sorted_tok_idx,
                                             static_cast<std::size_t>(local_slots) * sizeof(std::uint32_t),
                                             hipMemcpyHostToDevice, stream));
                    if (use_direct_atomic) {
                        C3_HIP_CK(hipMemcpyAsync(impl.d_sorted_weights, impl.h_pinned_sorted_weights,
                                                 static_cast<std::size_t>(local_slots) * sizeof(float),
                                                 hipMemcpyHostToDevice, stream));
                    }
                    if (num_tiles_full > 0U) {
                        C3_HIP_CK(hipMemcpyAsync(impl.d_moe_tiles, impl.h_pinned_moe_tiles,
                                                 static_cast<std::size_t>(num_tiles_full) * sizeof(MoeTileDesc),
                                                 hipMemcpyHostToDevice, stream));
                    }
                    if (num_tiles_tail64 > 0U) {
                        C3_HIP_CK(hipMemcpyAsync(impl.d_moe_tiles_tail64, impl.h_pinned_moe_tiles_tail64,
                                                 static_cast<std::size_t>(num_tiles_tail64) * sizeof(MoeTileDesc),
                                                 hipMemcpyHostToDevice, stream));
                    }
                    if (num_tiles_tail32 > 0U) {
                        C3_HIP_CK(hipMemcpyAsync(impl.d_moe_tiles_tail32, impl.h_pinned_moe_tiles_tail32,
                                                 static_cast<std::size_t>(num_tiles_tail32) * sizeof(MoeTileDesc),
                                                 hipMemcpyHostToDevice, stream));
                    }
                }
                C3_HIP_CK(hipMemcpyAsync(impl.d_tok_to_sorted, impl.h_pinned_tok_to_sorted, tk_bytes,
                                         hipMemcpyHostToDevice, stream));
            }
            mark_1s(tp0, ms_moe_bucket);

            if (use_direct_atomic && !add_routed) {
                C3_HIP_CK(hipMemsetAsync(moe_dst, 0, static_cast<std::size_t>(sub_rows) * H * sizeof(float), stream));
            }

            if (num_tiles_full > 0U || num_tiles_tail64 > 0U || num_tiles_tail32 > 0U) {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
                if (use_iu4_turbo) {
                    const auto& tb = ld.moe.turbo_experts;
                    ::strix::nemotron_cascade3::moe_iu4a4_turbo::TurboMoeImage img{};
                    img.up_codes = tb.up_codes;
                    img.up_steps = tb.up_steps;
                    img.down_codes = tb.down_codes;
                    img.down_steps = tb.down_steps;
                    img.num_experts = tb.num_experts;
                    img.hidden = tb.hidden;
                    img.inter = tb.inter;
                    img.inter_padded = tb.inter_padded;
                    ::strix::nemotron_cascade3::moe_iu4a4_turbo::TurboMoeWorkspace tws{};
                    tws.base = impl.d_moe_turbo_ws;
                    tws.bytes = impl.moe_turbo_ws_bytes;
                    C3_HIP_CK(::strix::nemotron_cascade3::moe_iu4a4_turbo::launch_cascade3_moe_iu4a4_turbo(
                        img, normed_f32_slice, impl.d_sorted_tok_idx, impl.d_moe_tiles, d_num_full_ptr,
                        sub_rows, total_slots, num_tiles_full, moe_bm, tws, impl.d_moe_down_f32, stream));
                    mark_1s(tp0, ms_moe_up);
                } else
#endif
                {
                    if (num_tiles_full > 0U) {
                        C3_HIP_CK((dispatch_moe_grouped_gemm<true, GemmEpilogue::relu2_to_16>(
                            ld.moe.experts_up, normed_16_slice, impl.d_sorted_tok_idx, nullptr,
                            impl.d_moe_tiles, num_tiles_full, d_num_full_ptr, moe_bm, nullptr, impl.d_moe_act_16, stream)));
                    }
                    if (num_tiles_tail64 > 0U) {
                        C3_HIP_CK((dispatch_moe_grouped_gemm<true, GemmEpilogue::relu2_to_16>(
                            ld.moe.experts_up, normed_16_slice, impl.d_sorted_tok_idx, nullptr,
                            impl.d_moe_tiles_tail64, num_tiles_tail64, d_num_tail64_ptr, 64U, nullptr, impl.d_moe_act_16, stream)));
                    }
                    if (num_tiles_tail32 > 0U) {
                        C3_HIP_CK((dispatch_moe_grouped_gemm<true, GemmEpilogue::relu2_to_16>(
                            ld.moe.experts_up, normed_16_slice, impl.d_sorted_tok_idx, nullptr,
                            impl.d_moe_tiles_tail32, num_tiles_tail32, d_num_tail32_ptr, 32U, nullptr, impl.d_moe_act_16, stream)));
                    }
                    mark_1s(tp0, ms_moe_up);

                    if (use_direct_atomic) {
                        if (num_tiles_full > 0U) {
                            C3_HIP_CK((dispatch_moe_grouped_gemm<false, GemmEpilogue::weighted_atomic_add>(
                                ld.moe.experts_down, impl.d_moe_act_16, impl.d_sorted_tok_idx, impl.d_sorted_weights,
                                impl.d_moe_tiles, num_tiles_full, d_num_full_ptr, moe_bm, moe_dst, nullptr, stream)));
                        }
                        if (num_tiles_tail64 > 0U) {
                            C3_HIP_CK((dispatch_moe_grouped_gemm<false, GemmEpilogue::weighted_atomic_add>(
                                ld.moe.experts_down, impl.d_moe_act_16, impl.d_sorted_tok_idx, impl.d_sorted_weights,
                                impl.d_moe_tiles_tail64, num_tiles_tail64, d_num_tail64_ptr, 64U, moe_dst, nullptr, stream)));
                        }
                        if (num_tiles_tail32 > 0U) {
                            C3_HIP_CK((dispatch_moe_grouped_gemm<false, GemmEpilogue::weighted_atomic_add>(
                                ld.moe.experts_down, impl.d_moe_act_16, impl.d_sorted_tok_idx, impl.d_sorted_weights,
                                impl.d_moe_tiles_tail32, num_tiles_tail32, d_num_tail32_ptr, 32U, moe_dst, nullptr, stream)));
                        }
                    } else {
                        C3_HIP_CK((dispatch_moe_grouped_gemm<false, GemmEpilogue::none>(
                            ld.moe.experts_down, impl.d_moe_act_16, nullptr, nullptr,
                            impl.d_moe_tiles, num_tiles_full, d_num_full_ptr, moe_bm, impl.d_moe_down_f32, nullptr, stream)));
                    }
                    mark_1s(tp0, ms_moe_down);
                }
            }

            if (!use_direct_atomic) {
                const std::uint32_t comb_w = ((H & 3U) == 0U) ? (H >> 2U) : H;
                const dim3 add_grid((comb_w + 255U) / 256U, sub_rows);
                hipLaunchKernelGGL(moe_gather_weighted_add_kernel, add_grid, dim3(256U), 0, stream,
                                   impl.d_moe_down_f32, impl.d_tok_to_sorted, impl.d_topk_weights,
                                   moe_dst, sub_rows, K, H, add_routed);
                C3_HIP_CK(hipGetLastError());
            }
            mark_1s(tp0, ms_moe_comb);

            if (is_tp) {
                dispatch_ar(kAllReduceTagMoe);
            }
            break;
        }
        }
    };

    if (use_2stream) {
        const std::uint32_t r0 = ((rows >> 1U) + 63U) & ~63U;
        const std::uint32_t r1 = rows - r0;
        bool norm_done[2] = {false, false};
        bool ar_ready[2] = {false, false};
        for (std::uint32_t l = 0U; l < c.layers; ++l) {
            const LayerDevice& ld = impl.layers[l];
            run_layer_compute_and_ar(l, ld, 0U, r0, start_pos, norm_done[0], 0, true, ar_ready[0]);
            run_layer_compute_and_ar(l, ld, r0, r1, start_pos + r0, norm_done[1], 1, true, ar_ready[1]);
        }
        if (ar_ready[0]) C3_HIP_CK(hipStreamWaitEvent(stream, impl.ev_ar_done[0], 0));
        if (ar_ready[1]) C3_HIP_CK(hipStreamWaitEvent(stream, impl.ev_ar_done[1], 0));
        if (do_prof && tp.rank == 0U) {
            C3_HIP_CK(hipStreamSynchronize(stream));
            const double tot_2s = now_ms() - t_2s_start;
            std::fprintf(stderr, "[c3-prof-2s rows=%u r0=%u r1=%u] total=%.1f ms\n", rows, r0, r1, tot_2s);
        }
    } else {
        bool norm_done = false;
        bool ar_ready = false;
        for (std::uint32_t l = 0U; l < c.layers; ++l) {
            run_layer_compute_and_ar(l, impl.layers[l], 0U, rows, start_pos, norm_done, 0, false, ar_ready);
        }
    }

    if (prof_1s && tp.rank == 0U) {
        const double tot = ms_mamba_gemm + ms_mamba_ssd + ms_attn_gemm + ms_attn_flash +
                           ms_moe_shared + ms_moe_router + ms_moe_bucket + ms_moe_up + ms_moe_down + ms_moe_comb + ms_ar;
        std::fprintf(stderr,
                     "[c3-prof rows=%u] total=%.1f ms | mamba(gemm=%.1f ssd=%.1f) | attn(gemm=%.1f flash=%.1f) | "
                     "moe(sh=%.1f rtr=%.1f bkt=%.1f up=%.1f dn=%.1f cmb=%.1f) | ar=%.1f\n",
                     rows, tot, ms_mamba_gemm, ms_mamba_ssd, ms_attn_gemm, ms_attn_flash,
                     ms_moe_shared, ms_moe_router, ms_moe_bucket, ms_moe_up, ms_moe_down, ms_moe_comb, ms_ar);
    }

    if (compute_logits) {
        const float* last_h = impl.d_h + static_cast<std::size_t>(rows - 1U) * H;
        const bool lm_f16 = format_uses_fp16_act(impl.lm_head.format);
        C3_HIP_CK(launch_rmsnorm_bf16_gain(last_h, impl.norm_f, c.rms_eps, 1U, H,
                                           impl.d_normed_f32, lm_f16 ? impl.d_normed_f16_lm : nullptr,
                                           true, stream));
        C3_HIP_CK(launch_matrix_gemv(impl.lm_head, impl.d_normed_f32, lm_f16 ? impl.d_normed_f16_lm : nullptr,
                                     impl.d_logits, GemvEpilogue::none, stream));
        if (tp.lm_head_sharded) {
            C3_HIP_CK(launch_argmax_f32(impl.d_logits, tp.local_vocab, tp.vocab_begin,
                                        impl.d_argmax_vals, impl.d_argmax_ids,
                                        nullptr, impl.d_argmax_pair, stream));
            impl.options.exchange_bytes(impl.d_argmax_pair, impl.d_argmax_pair_peer, sizeof(ArgmaxPair),
                                        static_cast<void*>(stream), c.layers, kExchangeTagArgmax);
            C3_HIP_CK(launch_argmax_pair_reduce(impl.d_argmax_pair, impl.d_argmax_pair_peer,
                                                impl.d_out_token, stream));
        } else {
            C3_HIP_CK(launch_argmax_f32(impl.d_logits, c.vocab, 0U,
                                        impl.d_argmax_vals, impl.d_argmax_ids,
                                        impl.d_out_token, nullptr, stream));
        }
    }
}

}  // namespace

hipError_t launch_matrix_gemm_16_a(const MatrixWeight& weight, const std::uint16_t* a_16,
                                   float* c_f32, std::uint16_t* c_16,
                                   std::uint32_t M, GemmEpilogue epilogue, hipStream_t stream,
                                   std::uint32_t a_row_stride) {
    auto dispatch_ep = [&]<GemmEpilogue Ep>() -> hipError_t {
        switch (weight.format) {
        case WeightFormat::bf16: return dispatch_dense_gemm_typed<WeightFormat::bf16, Ep>(weight, a_16, a_row_stride, c_f32, c_16, M, stream);
        case WeightFormat::fp16: return dispatch_dense_gemm_typed<WeightFormat::fp16, Ep>(weight, a_16, a_row_stride, c_f32, c_16, M, stream);
        case WeightFormat::q8_0: return dispatch_dense_gemm_typed<WeightFormat::q8_0, Ep>(weight, a_16, a_row_stride, c_f32, c_16, M, stream);
        case WeightFormat::int4: return dispatch_dense_gemm_typed<WeightFormat::int4, Ep>(weight, a_16, a_row_stride, c_f32, c_16, M, stream);
        }
        return hipErrorInvalidValue;
    };
    switch (epilogue) {
    case GemmEpilogue::none: return dispatch_ep.template operator()<GemmEpilogue::none>();
    case GemmEpilogue::add_inplace: return dispatch_ep.template operator()<GemmEpilogue::add_inplace>();
    case GemmEpilogue::relu2_to_16: return dispatch_ep.template operator()<GemmEpilogue::relu2_to_16>();
    case GemmEpilogue::weighted_atomic_add: return hipErrorInvalidValue;
    }
    return hipErrorInvalidValue;
}

std::uint32_t run_prefill(HipEngine::Impl& impl, std::span<const std::uint32_t> token_ids, bool compute_logits) {
    if (token_ids.empty()) return 0xFFFFFFFFU;
    if (impl.position + token_ids.size() > impl.options.max_positions) {
        throw std::runtime_error("nemotron_cascade3 HIP: prefill exceeded max_positions");
    }
    for (const std::uint32_t tok : token_ids) {
        if (tok >= impl.config.vocab) {
            throw std::out_of_range("nemotron_cascade3 HIP: prefill token_id out of vocab range");
        }
    }

    C3_HIP_CK(hipSetDevice(impl.options.device_index));

    const std::uint32_t max_chunk = std::max(1U, impl.options.max_prefill_chunk);
    std::size_t offset = 0U;
    while (offset < token_ids.size()) {
        const std::size_t n = std::min<std::size_t>(max_chunk, token_ids.size() - offset);
        const bool is_last = (offset + n == token_ids.size());
        run_prefill_chunk(impl, token_ids.subspan(offset, n), impl.position, compute_logits && is_last);
        impl.position += static_cast<std::uint32_t>(n);
        offset += n;
    }

    std::uint32_t next_token = 0xFFFFFFFFU;
    impl.last_step_screened = false;
    if (compute_logits) {
        C3_HIP_CK(hipMemcpyAsync(impl.h_pinned_out_token, impl.d_out_token, sizeof(std::uint32_t),
                                 hipMemcpyDeviceToHost, impl.stream));
        C3_HIP_CK(hipStreamSynchronize(impl.stream));
        next_token = *impl.h_pinned_out_token;
    } else {
        C3_HIP_CK(hipStreamSynchronize(impl.stream));
    }
    return next_token;
}

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
namespace {
struct Int4SoaPaddedSource {
    const std::uint8_t* data;
    const std::uint16_t* scales;
    std::size_t row_bytes;
    std::size_t scale_row_elems;
    unsigned src_in;
    ::strix::core::iu4a4_rot::WeightRule rule;

    __device__ __forceinline__ float requantise(unsigned col, unsigned b, unsigned n, std::uint8_t* dst) const {
        const std::uint8_t* w_row = data + static_cast<std::size_t>(col) * row_bytes;
        const std::uint16_t* s_row = scales + static_cast<std::size_t>(col) * scale_row_elems;
        const auto value = [&](unsigned i) {
            const unsigned k = b * ::strix::core::iu4a4_rot::kBlock + i;
            if (k >= src_in) return 0.0f;
            const float d = c3_fp16_to_f32(s_row[k >> 5U]);
            const std::uint8_t p = w_row[k >> 1U];
            const int q = ((k & 1U) == 0U) ? static_cast<int>(p & 0x0FU) : static_cast<int>(p >> 4U);
            return d * static_cast<float>(q - 8);
        };
        return ::strix::core::iu4a4_rot::requantise_values(value, b, col, n, dst, rule);
    }
};
}  // namespace
#endif

hipError_t launch_requantise_int4_soa_to_turbo(const MatrixWeight& src, std::uint32_t padded_in,
                                               std::uint8_t* dst_codes, float* dst_steps,
                                               hipStream_t stream) {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    if (src.format != WeightFormat::int4 || !src.data || !src.scales || !dst_codes || !dst_steps) {
        return hipErrorInvalidValue;
    }
    const Int4SoaPaddedSource source{
        src.data, src.scales, src.row_bytes, src.scale_row_elems, src.in_dim,
        ::strix::core::iu4a4_rot::WeightRule::amax,
    };
    ::strix::core::iu4a4_dense::enqueue_requantise_source(source, padded_in, src.out_dim, dst_codes, dst_steps, stream);
    return hipGetLastError();
#else
    (void)src;
    (void)padded_in;
    (void)dst_codes;
    (void)dst_steps;
    (void)stream;
    return hipErrorNotSupported;
#endif
}

hipError_t launch_convert_router_f32_to_f16(const float* router_w_f32, std::uint16_t* router_w_f16,
                                            std::size_t count, unsigned* overflow_flag, hipStream_t stream) {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    if (!router_w_f32 || !router_w_f16 || !overflow_flag) {
        return hipErrorInvalidValue;
    }
    ::strix::moe_core::router_f16_wmma::hip::convert_weights(router_w_f32, router_w_f16, count, overflow_flag, stream);
    return hipGetLastError();
#else
    (void)router_w_f32;
    (void)router_w_f16;
    (void)count;
    (void)overflow_flag;
    (void)stream;
    return hipErrorNotSupported;
#endif
}

}  // namespace strix::nemotron_cascade3::hip_detail
