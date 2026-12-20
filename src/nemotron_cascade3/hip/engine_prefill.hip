#include "engine_internal.hpp"

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
#include "strix/hip/legacy_intrinsics.hpp"
#include "attn_core/dense_flash_prefill.hpp"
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
    const std::uint16_t* __restrict__ a_16,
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

    const std::size_t a_row_off = static_cast<std::size_t>(row) * K;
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
// High-Throughput gfx1151 Wave32 WMMA Tiled GEMM (BK=32, Register Prefetch,
// Bank-Conflict-Free LDS, On-the-Fly Packed FP16 Decode for Q8_0 / INT4)
// Supports:
//   - Dense (128x128x32 @ 256 threads / 20 KiB LDS, 32x64x32 @ 128 threads / 7.5 KiB LDS)
//   - Grouped MoE (64x128x32 @ 256 threads / 15 KiB LDS, 32x64x32 @ 128 threads / 7.5 KiB LDS)
//   - Zero-copy indexed A gather (IndexedA=true) & Fused ReLU^2->16-bit epilogue!
// ============================================================================

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)

template <WeightFormat Fmt>
struct StageWReg {
    uint4 b0, b1;
    uint2 q4;
    std::uint32_t scale_bits;
};

template <WeightFormat Fmt>
__device__ __forceinline__ StageWReg<Fmt> load_w_k16(const std::uint8_t* w_row, const std::uint16_t* s_row,
                                                     std::uint32_t k0, std::uint32_t half, bool valid) noexcept {
    StageWReg<Fmt> r{};
    if (!valid) return r;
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
    const std::uint16_t* __restrict__ a_16,
    const std::uint32_t* __restrict__ sorted_tok_idx,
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

    const std::uint32_t ar = tid >> 1U;
    const std::uint32_t half = tid & 1U;
    const bool a_active = (ar < BM);
    const bool a_valid = a_active && (ar < row_cnt);
    const std::uint32_t a_src_row = a_valid ? (IndexedA ? sorted_tok_idx[r0 + ar] : (r0 + ar)) : 0U;
    const std::uint16_t* a_row_ptr = a_valid ? (a_16 + static_cast<std::size_t>(a_src_row) * K) : nullptr;

    const std::uint32_t gc = c0 + ar;
    const bool b_valid = (gc < N);
    const std::uint8_t* w_row_ptr = b_valid ? (w_data + static_cast<std::size_t>(gc) * w_row_bytes) : nullptr;
    const std::uint16_t* s_row_ptr = (b_valid && w_scales != nullptr) ? (w_scales + static_cast<std::size_t>(gc) * w_scale_elems) : nullptr;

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
        if (a_valid) {
            const auto* ap = reinterpret_cast<const uint4*>(a_row_ptr + k0 + half * 16U);
            ra0 = ap[0];
            ra1 = ap[1];
        } else {
            ra0 = uint4{0, 0, 0, 0};
            ra1 = uint4{0, 0, 0, 0};
        }
        rb = load_w_k16<Fmt>(w_row_ptr, s_row_ptr, k0, half, b_valid);
    };

    auto publish_stage = [&]() __attribute__((always_inline)) {
        if (a_active) {
            *reinterpret_cast<uint4*>(&a_lds[ar][half * 8U]) = ra0;
            *reinterpret_cast<uint4*>(&a_lds[ar][half * 8U + 4U]) = ra1;
        }
        publish_w_k16<Fmt>(rb, lane, &b_lds[ar][half * 8U]);
    };

    const std::uint32_t wave_row0 = wm * (kRowTiles * 16U);
    const std::uint32_t live_m_tiles =
        (wave_row0 >= row_cnt) ? 0U : (((row_cnt - wave_row0) >= kRowTiles * 16U) ? kRowTiles : ((row_cnt - wave_row0 + 15U) >> 4U));

    load_stage(0U);
    for (std::uint32_t k0 = 0U; k0 < K; k0 += 32U) {
        if (k0 > 0U) __syncthreads();
        publish_stage();
        __syncthreads();
        if (k0 + 32U < K) load_stage(k0 + 32U);
        if (live_m_tiles == 0U) continue;

        const std::uint32_t l16 = lane & 15U;
#pragma unroll
        for (std::uint32_t u = 0U; u < 2U; ++u) {
            ::strix::attn_core::tile::Frag fa[kRowTiles];
            ::strix::attn_core::tile::Frag fb[kColTiles];
#pragma unroll
            for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
                if (i < live_m_tiles) {
                    fa[i] = ::strix::attn_core::tile::frag32(
                        reinterpret_cast<const std::uint16_t*>(&a_lds[wave_row0 + i * 16U + l16][u * 8U]));
                }
            }
#pragma unroll
            for (std::uint32_t j = 0U; j < kColTiles; ++j) {
                fb[j] = ::strix::attn_core::tile::frag32(
                    reinterpret_cast<const std::uint16_t*>(&b_lds[wn * (kColTiles * 16U) + j * 16U + l16][u * 8U]));
            }
#pragma unroll
            for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
                if (i < live_m_tiles) {
#pragma unroll
                    for (std::uint32_t j = 0U; j < kColTiles; ++j) {
                        acc[i][j] = ::strix::attn_core::tile::mma<kOp>(fa[i], fb[j], acc[i][j]);
                    }
                }
            }
        }
    }

    const std::uint32_t half_wave = lane >> 4U;
    const std::uint32_t lane16 = lane & 15U;
#pragma unroll
    for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
#pragma unroll
        for (std::uint32_t j = 0U; j < kColTiles; ++j) {
#pragma unroll
            for (std::uint32_t e = 0U; e < 8U; ++e) {
                const std::uint32_t r_loc = wm * (kRowTiles * 16U) + i * 16U + 2U * e + half_wave;
                const std::uint32_t c = c0 + wn * (kColTiles * 16U) + j * 16U + lane16;
                if (r_loc < row_cnt && c < N) {
                    const std::size_t dst_idx = static_cast<std::size_t>(r0 + r_loc) * N + c;
                    const float val = acc[i][j][e];
                    if constexpr (Epilogue == GemmEpilogue::add_inplace) {
                        c_f32[dst_idx] += val;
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
__global__ __launch_bounds__((WavesM * WavesN) * 32U) void dense_wmma_bk32_kernel(
    const std::uint16_t* __restrict__ a_16,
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
        a_16, nullptr, w_data, w_scales, w_row_bytes, w_scale_elems, c_f32, c_16, r0, row_cnt, c0, N, K);
}

// Single-launch Grouped MoE WMMA kernel across ALL owned experts!
template <WeightFormat Fmt, std::uint32_t BM, std::uint32_t BN, std::uint32_t WavesM, std::uint32_t WavesN,
          bool IndexedA, GemmEpilogue Epilogue>
__global__ __launch_bounds__((WavesM * WavesN) * 32U) void moe_grouped_wmma_bk32_kernel(
    const std::uint16_t* __restrict__ a_16,
    const std::uint32_t* __restrict__ sorted_tok_idx,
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
        a_16, sorted_tok_idx, w_data, w_scales, w_row_bytes, w_scale_elems, c_f32, c_16,
        td.row_off, td.row_cnt, c0, N, K);
}
#endif

// Zero-sync Wave32 LDS MoE CSR & MoeTileDesc builder (eliminates host D2H/H2D & stream sync per MoE layer).
// Supports local_n_experts <= 128 (Cascade-3: 128 in tp_split, 64 in ep_experts).
__global__ __launch_bounds__(256) void moe_build_csr_and_tiles_kernel(
    const std::uint32_t* __restrict__ topk_ids,
    std::uint32_t total_slots, std::uint32_t top_k,
    std::uint32_t expert_begin, std::uint32_t local_n_experts, std::uint32_t moe_bm,
    std::uint32_t* __restrict__ sorted_tok_idx,
    std::uint32_t* __restrict__ tok_to_sorted,
    MoeTileDesc* __restrict__ out_tiles,
    std::uint32_t* __restrict__ out_num_tiles) {
    constexpr std::uint32_t kMaxLocalExperts = 128U;
    __shared__ std::uint32_t s_counts[kMaxLocalExperts];
    __shared__ std::uint32_t s_offsets[kMaxLocalExperts + 1U];
    __shared__ std::uint32_t s_cursor[kMaxLocalExperts];
    __shared__ std::uint32_t s_tile_offsets[kMaxLocalExperts + 1U];

    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    if (tid < kMaxLocalExperts) s_counts[tid] = 0U;
    __syncthreads();

    // 1. Histogram into LDS
    for (std::uint32_t i = tid; i < total_slots; i += 256U) {
        const std::uint32_t ge = topk_ids[i];
        if (ge >= expert_begin && ge < expert_begin + local_n_experts) {
            atomicAdd(&s_counts[ge - expert_begin], 1U);
        }
    }
    __syncthreads();

    // 2. Exclusive prefix sum for slot offsets and tile offsets (single Wave32)
    if (tid == 0U) {
        std::uint32_t off = 0U;
        std::uint32_t toff = 0U;
        for (std::uint32_t le = 0U; le < local_n_experts; ++le) {
            const std::uint32_t cnt = s_counts[le];
            s_offsets[le] = off;
            s_cursor[le] = off;
            s_tile_offsets[le] = toff;
            off += cnt;
            toff += (cnt + moe_bm - 1U) / moe_bm;
        }
        s_offsets[local_n_experts] = off;
        s_tile_offsets[local_n_experts] = toff;
        out_num_tiles[0] = toff;
    }
    __syncthreads();

    // 3. Emit grouped WMMA MoeTileDesc descriptors in parallel across experts
    for (std::uint32_t le = tid; le < local_n_experts; le += 256U) {
        const std::uint32_t cnt = s_counts[le];
        const std::uint32_t base_off = s_offsets[le];
        std::uint32_t t_idx = s_tile_offsets[le];
        for (std::uint32_t off = 0U; off < cnt; off += moe_bm) {
            const std::uint32_t rem = cnt - off;
            const std::uint32_t tc = (rem < moe_bm) ? rem : moe_bm;
            out_tiles[t_idx++] = MoeTileDesc{le, base_off + off, tc};
        }
    }

    // 4. Scatter sorted_tok_idx & tok_to_sorted using LDS atomic cursor
    for (std::uint32_t flat = tid; flat < total_slots; flat += 256U) {
        const std::uint32_t ge = topk_ids[flat];
        if (ge >= expert_begin && ge < expert_begin + local_n_experts) {
            const std::uint32_t le = ge - expert_begin;
            const std::uint32_t dst = atomicAdd(&s_cursor[le], 1U);
            sorted_tok_idx[dst] = flat / top_k;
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

template <WeightFormat Fmt, GemmEpilogue Epilogue>
hipError_t dispatch_dense_gemm_typed(const MatrixWeight& w, const std::uint16_t* a_16,
                                     float* c_f32, std::uint16_t* c_16,
                                     std::uint32_t M, hipStream_t stream) {
    const std::uint32_t N = w.out_dim;
    const std::uint32_t K = w.in_dim;
    if (M == 0U || N == 0U) return hipSuccess;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
    if ((K & 31U) == 0U) {
        if (M >= 65U) {
            const dim3 grid((N + 127U) / 128U, (M + 127U) / 128U);
            hipLaunchKernelGGL((dense_wmma_bk32_kernel<Fmt, 128U, 128U, 4U, 2U, Epilogue>),
                               grid, dim3(256U), 0, stream,
                               a_16, w.data, w.scales, w.row_bytes, w.scale_row_elems, c_f32, c_16, M, N, K);
            return hipGetLastError();
        }
        if (M >= 8U) {
            const dim3 grid((N + 63U) / 64U, (M + 31U) / 32U);
            hipLaunchKernelGGL((dense_wmma_bk32_kernel<Fmt, 32U, 64U, 2U, 2U, Epilogue>),
                               grid, dim3(128U), 0, stream,
                               a_16, w.data, w.scales, w.row_bytes, w.scale_row_elems, c_f32, c_16, M, N, K);
            return hipGetLastError();
        }
    }
#endif
    const dim3 grid((N + 3U) / 4U, M);
    hipLaunchKernelGGL((matrix_gemm_small_m_kernel<Fmt, Epilogue>), grid, dim3(128U), 0, stream,
                       a_16, w.data, w.scales, w.row_bytes, w.scale_row_elems, c_f32, c_16, M, N, K);
    return hipGetLastError();
}

template <bool IndexedA, GemmEpilogue Epilogue>
hipError_t dispatch_moe_grouped_gemm(const ExpertBankWeight& bank, const std::uint16_t* a_16,
                                     const std::uint32_t* sorted_tok_idx,
                                     const MoeTileDesc* d_tiles, std::uint32_t num_tiles,
                                     const std::uint32_t* d_num_tiles,
                                     std::uint32_t tile_bm,
                                     float* c_f32, std::uint16_t* c_16, hipStream_t stream) {
    if (num_tiles == 0U || bank.out_dim == 0U) return hipSuccess;
    const std::uint32_t N = bank.out_dim;
    const std::uint32_t K = bank.in_dim;

    auto launch_fmt = [&]<WeightFormat Fmt>() -> hipError_t {
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
        if ((K & 31U) == 0U) {
            if (tile_bm == 128U) {
                const dim3 grid((N + 127U) / 128U, num_tiles);
                hipLaunchKernelGGL((moe_grouped_wmma_bk32_kernel<Fmt, 128U, 128U, 4U, 2U, IndexedA, Epilogue>),
                                   grid, dim3(256U), 0, stream,
                                   a_16, sorted_tok_idx, d_tiles, num_tiles, d_num_tiles,
                                   bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                                   bank.row_bytes, bank.scale_row_elems, c_f32, c_16, N, K);
                return hipGetLastError();
            }
            if (tile_bm == 64U) {
                const dim3 grid((N + 127U) / 128U, num_tiles);
                hipLaunchKernelGGL((moe_grouped_wmma_bk32_kernel<Fmt, 64U, 128U, 4U, 2U, IndexedA, Epilogue>),
                                   grid, dim3(256U), 0, stream,
                                   a_16, sorted_tok_idx, d_tiles, num_tiles, d_num_tiles,
                                   bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                                   bank.row_bytes, bank.scale_row_elems, c_f32, c_16, N, K);
                return hipGetLastError();
            }
            const dim3 grid((N + 127U) / 128U, num_tiles);
            hipLaunchKernelGGL((moe_grouped_wmma_bk32_kernel<Fmt, 32U, 128U, 2U, 4U, IndexedA, Epilogue>),
                               grid, dim3(256U), 0, stream,
                               a_16, sorted_tok_idx, d_tiles, num_tiles, d_num_tiles,
                               bank.data, bank.scales, bank.expert_bytes, bank.expert_scale_elems,
                               bank.row_bytes, bank.scale_row_elems, c_f32, c_16, N, K);
            return hipGetLastError();
        }
#else
        (void)tile_bm;
#endif
        const dim3 grid((N + 3U) / 4U, num_tiles);
        hipLaunchKernelGGL((moe_grouped_small_kernel<Fmt, IndexedA, Epilogue>), grid, dim3(128U), 0, stream,
                           a_16, sorted_tok_idx, d_tiles, num_tiles, d_num_tiles,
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

__global__ __launch_bounds__(256) void unpack_qkv_and_kv_append_batch_kernel(
    const float* __restrict__ qkv_f32, float* __restrict__ q_f32,
    std::uint16_t* __restrict__ k_cache, std::uint16_t* __restrict__ v_cache,
    std::uint32_t start_pos, std::uint32_t rows, std::uint32_t local_q_w, std::uint32_t local_kv_w) {
    const std::uint32_t row = static_cast<std::uint32_t>(blockIdx.y);
    if (row >= rows) return;
    const std::uint32_t local_qkv_w = local_q_w + 2U * local_kv_w;
    const float* src = qkv_f32 + static_cast<std::size_t>(row) * local_qkv_w;
    float* q_dst = q_f32 + static_cast<std::size_t>(row) * local_q_w;

    const std::uint32_t col = static_cast<std::uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x * blockDim.x);
    for (std::uint32_t i = col; i < local_q_w; i += stride) {
        q_dst[i] = src[i];
    }
    const std::size_t kv_row_off = static_cast<std::size_t>(start_pos + row) * local_kv_w;
    for (std::uint32_t i = col; i < local_kv_w; i += stride) {
        k_cache[kv_row_off + i] = c3_f32_to_bf16(src[local_q_w + i]);
        v_cache[kv_row_off + i] = c3_f32_to_bf16(src[local_q_w + local_kv_w + i]);
    }
}

__global__ __launch_bounds__(128) void nope_gqa_prefill_generic_kernel(
    const float* __restrict__ q_f32, const std::uint16_t* __restrict__ k_cache,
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
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    constexpr std::uint32_t kWaves = 4U;
    constexpr std::uint32_t kMaxHeadDim = 256U;
    const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
    const std::uint32_t wave = tid >> 5U;
    const std::uint32_t lane = tid & 31U;

    __shared__ float s_m[kWaves];
    __shared__ float s_l[kWaves];
    __shared__ float s_o[kWaves * kMaxHeadDim];

    const float* q_ptr = q_f32 + static_cast<std::size_t>(row) * local_q_w + static_cast<std::size_t>(q_h) * head_dim;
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

__global__ __launch_bounds__(256) void mamba2_chunk_output_wmma_kernel(
    m2::Mamba2Shape shape, std::uint32_t seq_len,
    const float* __restrict__ x_seq, std::uint32_t x_row_stride,
    const float* __restrict__ b_seq, std::uint32_t b_row_stride,
    const float* __restrict__ c_seq, std::uint32_t c_row_stride,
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
    const std::uint64_t bs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), b_row_stride);
    const std::uint64_t cs = ::strix::core::causal_conv::effective_row_stride(shape.gn(), c_row_stride);
    const std::uint64_t ys = ::strix::core::causal_conv::effective_row_stride(shape.d_inner(), y_row_stride);

    const std::uint64_t ch_h_q = (static_cast<std::uint64_t>(ch) * shape.local_heads + h) * kQ;
    const float* a_cs_ptr = a_cumsum + ch_h_q;
    const float* dt_ch_ptr = dt_chunk + ch_h_q;
    const float* S_in_head = prev_states + static_cast<std::uint64_t>(ch) * shape.ssm_state_elements() +
                             static_cast<std::uint64_t>(h) * kP * kN;
    const float D_h = d_skip[h];

    __shared__ __align__(16) std::uint16_t s_C[kTileL][136U];   // 8.5 KiB (resident across all s0!)
    __shared__ float s_acs[kQ];                                 // 0.5 KiB
    __shared__ __align__(16) union {
        std::uint16_t s_S[kP][40U];                             // 5.0 KiB (Part A)
        struct {
            std::uint16_t s_B[16U][136U];                       // 4.25 KiB
            std::uint16_t s_X[kP][20U];                         // 2.5 KiB
            float s_M_part[4U][kTileL][16U];                    // 8.0 KiB
            std::uint16_t s_M[kTileL][20U];                     // 1.25 KiB
        } diag;                                                 // 16.0 KiB (Part B)
    } u_lds;                                                    // Total LDS = 25.0 KiB!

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

    // ---- Part B: Intra-chunk causal lower-triangular Y_diag += (L * (C @ B^T)) @ X_hat ----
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
            u_lds.diag.s_B[si][n] = c3_f32_to_bf16(bv);
        }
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
        __syncthreads();

        // WMMA 1: M[32, 16] = C[32, 128] @ B[16, 128]^T split across 4 P-waves (2 WMMAs/wave!)
        ::strix::attn_core::tile::Acc acc_m = ::strix::attn_core::tile::acc_zero();
        const std::uint32_t n_start = wp * 32U;
#pragma unroll
        for (std::uint32_t u = 0U; u < 2U; ++u) {
            const auto fc = ::strix::attn_core::tile::frag32(&s_C[wl * 16U + l16][n_start + u * 16U]);
            const auto fb = ::strix::attn_core::tile::frag32(&u_lds.diag.s_B[l16][n_start + u * 16U]);
            acc_m = ::strix::attn_core::tile::mma<::strix::attn_core::tile::Operand::bf16>(fc, fb, acc_m);
        }
#pragma unroll
        for (std::uint32_t e = 0U; e < 8U; ++e) {
            u_lds.diag.s_M_part[wp][wl * 16U + 2U * e + hw][l16] = acc_m[e];
        }
        __syncthreads();

        // Reduce 4 partials + O(1) causal decay exp(min(0, a_cumsum[l] - a_cumsum[s])) -> BF16 s_M
#pragma unroll
        for (std::uint32_t idx = tid; idx < kTileL * 16U; idx += 256U) {
            const std::uint32_t li = idx >> 4U;
            const std::uint32_t si = idx & 15U;
            std::uint16_t m_bf16 = 0U;
            if (li < valid_l && si < valid_s && (s0 + si) <= (l0 + li)) {
                const float cb = u_lds.diag.s_M_part[0][li][si] + u_lds.diag.s_M_part[1][li][si] +
                                 u_lds.diag.s_M_part[2][li][si] + u_lds.diag.s_M_part[3][li][si];
                const float seg = fminf(0.0f, s_acs[l0 + li] - s_acs[s0 + si]);
                m_bf16 = c3_f32_to_bf16(cb * expf(seg));
            }
            u_lds.diag.s_M[li][si] = m_bf16;
        }
        __syncthreads();

        // WMMA 2: acc_y[16, 16] += M[16, 16] @ X_hat[16, 16]^T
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

hipError_t enqueue_mamba2_chunk_prefill_fast(
    const m2::Mamba2Shape& shape, const m2::Mamba2LayerWeightsView& weights,
    std::uint32_t seq_len, float* in_proj_seq,
    const float* conv_state_in, float* conv_state_out,
    const float* ssm_state_in, float* ssm_state_out,
    float* out_seq, float* workspace, hipStream_t stream) {
    if (shape.head_dim != 64U || shape.state_size != 128U || shape.chunk_size != 128U || seq_len < 16U) {
        return m2::enqueue_chunk_prefill(shape, weights, seq_len, in_proj_seq, 0U,
                                         conv_state_in, conv_state_out, ssm_state_in, ssm_state_out,
                                         out_seq, 0U, workspace, stream);
    }

    const m2::Mamba2ChunkWorkspaceLayout layout = m2::make_chunk_workspace_layout(shape, seq_len, true);
    const m2::Mamba2ChunkWorkspaceView ws = m2::Mamba2ChunkWorkspaceView::bind(workspace, layout);
    const m2::ChunkLaunchPlan plan = m2::make_chunk_launch_plan(shape, seq_len);
    const std::uint32_t eff_in_stride = static_cast<std::uint32_t>(shape.effective_in_proj_stride(0U));

    // Stage 0: Conv1d sequence
    hipLaunchKernelGGL(m2::mamba2_conv1d_sequence_kernel, dim3(plan.conv_grid_x, 1U, 1U),
                       dim3(m2::kConvBlockThreads, 1U, 1U), 0, stream,
                       shape, seq_len, in_proj_seq + shape.xbc_offset(), eff_in_stride,
                       static_cast<float*>(nullptr), 0U, conv_state_in, conv_state_out,
                       weights.conv_weight, weights.conv_bias, static_cast<float*>(nullptr));
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    const float* x_src = in_proj_seq + shape.xbc_offset();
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
                       shape, seq_len, x_src, eff_in_stride, b_src, eff_in_stride,
                       ws.dt_chunk, ws.decay_to_end, ws.chunk_states);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 3: Inter-chunk state scan
    hipLaunchKernelGGL(m2::mamba2_chunk_scan_state_kernel, dim3(plan.state_grid_x, 1U, 1U),
                       dim3(m2::kStepBlockThreads, 1U, 1U), 0, stream,
                       shape, plan.num_chunks, ws.a_cumsum, ssm_state_in, ssm_state_out, ws.chunk_states);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 4 (WMMA!): Chunk outputs Y_off + Y_diag + D*x
    hipLaunchKernelGGL(mamba2_chunk_output_wmma_kernel, dim3(shape.local_heads * 4U, plan.num_chunks, 1U),
                       dim3(256U, 1U, 1U), 0, stream,
                       shape, seq_len, x_src, eff_in_stride, b_src, eff_in_stride, c_src, eff_in_stride,
                       weights.d, ws.dt_chunk, ws.a_cumsum, ws.chunk_states, ws.y_scratch, 0U);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) return err;

    // Stage 5: Fused MambaRMSNormGated
    return m2::enqueue_rms_norm_gated(shape, seq_len, ws.y_scratch, 0U, in_proj_seq + shape.z_offset(), eff_in_stride,
                                      weights.norm_weight, out_seq, 0U, stream);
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
        return a.q + (static_cast<std::size_t>(row) * a.heads + h) * 128U;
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
    static const bool on = (std::getenv("STRIX_C3_PROFILE") != nullptr && std::getenv("STRIX_C3_PROFILE")[0] == '1');
    return on;
}

bool force_host_moe_csr() noexcept {
    static const bool on = (std::getenv("STRIX_C3_MOE_HOST_CSR") != nullptr && std::getenv("STRIX_C3_MOE_HOST_CSR")[0] == '1');
    return on;
}

inline HipNextNormHint make_prefill_next_norm_hint(HipEngine::Impl& impl, std::uint32_t layer_idx,
                                                     std::uint32_t rows, bool use_f16_act) noexcept {
    HipNextNormHint hint{};
    const Config& c = impl.config;
    if (layer_idx + 1U < c.layers) {
        const LayerDevice& next_ld = impl.layers[layer_idx + 1U];
        hint.norm_weight = next_ld.norm_weight;
        hint.eps = c.rms_eps;
        hint.rows = rows;
        hint.hidden = c.hidden;
        hint.out_f32 = impl.d_normed_f32;
        hint.out_16 = impl.d_normed_16;
        hint.emit_f32 = (next_ld.kind == LayerKind::moe) || !use_f16_act;
        hint.emit_16 = true;
        hint.out_is_f16 = use_f16_act;
    }
    return hint;
}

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
    const std::uint32_t moe_bm = (rows >= 1536U) ? 128U : ((rows > 768U) ? 64U : 32U);

    const bool use_device_csr = !force_host_moe_csr() && (tp.local_n_experts <= 128U) && (impl.d_moe_num_tiles != nullptr);
    bool norm_already_done = false;

    for (std::uint32_t l = 0U; l < c.layers; ++l) {
        const LayerDevice& ld = impl.layers[l];
        const bool has_next_layer = (l + 1U < c.layers);
        const bool need_f32_norm = (ld.kind == LayerKind::moe) || !use_f16_act;
        double tp0 = do_prof ? (C3_HIP_CK(hipStreamSynchronize(stream)), now_ms()) : 0.0;

        if (!norm_already_done) {
            C3_HIP_CK(launch_rmsnorm_bf16_gain(impl.d_h, ld.norm_weight, c.rms_eps, rows, H,
                                               need_f32_norm ? impl.d_normed_f32 : nullptr,
                                               impl.d_normed_16, use_f16_act, stream, need_f32_norm));
        }
        norm_already_done = false;

        switch (ld.kind) {
        case LayerKind::mamba2: {
            const std::uint32_t m = ld.kind_index;
            C3_HIP_CK(launch_matrix_gemm_16_a(ld.mamba.in_proj, impl.d_normed_16,
                                              impl.d_mamba_in_proj, nullptr, rows, GemmEpilogue::none, stream));
            mark(tp0, ms_mamba_gemm);

#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            C3_HIP_CK(enqueue_mamba2_chunk_prefill_fast(
                tp.mamba_local, ld.mamba.weights_view(), rows, impl.d_mamba_in_proj,
                impl.mamba_conv_states[m], impl.mamba_conv_states[m],
                impl.mamba_ssm_states[m], impl.mamba_ssm_states[m],
                impl.d_mamba_out_f32, impl.d_mamba_chunk_ws, stream));
#else
            m2::host::chunk_prefill(
                tp.mamba_local, ld.mamba.weights_view(), rows, impl.d_mamba_in_proj, 0U,
                impl.mamba_conv_states[m], impl.mamba_conv_states[m],
                impl.mamba_ssm_states[m], impl.mamba_ssm_states[m],
                impl.d_mamba_out_f32, 0U, impl.d_mamba_chunk_ws);
#endif
            mark(tp0, ms_mamba_ssd);

            const std::size_t act_elems = static_cast<std::size_t>(rows) * tp.mamba_local.d_inner();
            if (format_uses_fp16_act(ld.mamba.out_proj.format)) {
                C3_HIP_CK(launch_f32_to_f16(impl.d_mamba_out_f32, impl.d_act_16, act_elems, stream));
            } else {
                C3_HIP_CK(launch_f32_to_bf16(impl.d_mamba_out_f32, impl.d_act_16, act_elems, stream));
            }

            if (is_tp) {
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.mamba.out_proj, impl.d_act_16,
                                                  impl.d_tp_partial, nullptr, rows, GemmEpilogue::none, stream));
                mark(tp0, ms_mamba_gemm);
                const HipNextNormHint hint = make_prefill_next_norm_hint(impl, l, rows, use_f16_act);
                tp_all_reduce_and_add(impl, rows, l, kAllReduceTagMamba, has_next_layer,
                                      hint.norm_weight ? &hint : nullptr, &norm_already_done);
                mark(tp0, ms_ar);
            } else {
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.mamba.out_proj, impl.d_act_16,
                                                  impl.d_h, nullptr, rows, GemmEpilogue::add_inplace, stream));
                mark(tp0, ms_mamba_gemm);
            }
            break;
        }
        case LayerKind::attention: {
            const std::uint32_t a = ld.kind_index;
            C3_HIP_CK(launch_matrix_gemm_16_a(ld.attn.qkv_proj, impl.d_normed_16,
                                              impl.d_attn_qkv_f32, nullptr, rows, GemmEpilogue::none, stream));
            mark(tp0, ms_attn_gemm);

            const std::uint32_t max_w = std::max(tp.local_q_w, tp.local_kv_w);
            const dim3 unpack_grid((max_w + 255U) / 256U, rows);
            hipLaunchKernelGGL(unpack_qkv_and_kv_append_batch_kernel, unpack_grid, dim3(256U), 0, stream,
                               impl.d_attn_qkv_f32, impl.d_attn_q_f32,
                               impl.attn_k_caches[a], impl.attn_v_caches[a],
                               start_pos, rows, tp.local_q_w, tp.local_kv_w);
            C3_HIP_CK(hipGetLastError());

            const std::uint32_t gqa = tp.local_q_heads / tp.local_kv_heads;
            bool used_flash = false;
#if defined(__HIPCC__) && !defined(STRIX_C3_MOCK_HIP)
            if (c.head_dim == 128U && gqa == 16U && rows >= 16U) {
                Cascade3FlashArgs fa{};
                fa.q = impl.d_attn_q_f32;
                fa.out = impl.d_attn_out_f32;
                fa.failure = impl.d_attn_flash_fail;
                fa.k_cache = impl.attn_k_caches[a];
                fa.v_cache = impl.attn_v_caches[a];
                fa.rows = rows;
                fa.heads = tp.local_q_heads;
                fa.kv_heads = tp.local_kv_heads;
                fa.pos0 = start_pos;
                fa.capacity = tp.kv_cache_positions;
                const unsigned splits = flash_splits_for(rows, tp.local_q_heads, tp.local_kv_heads,
                                                         start_pos + rows, impl.attn_flash_ws_floats);
                C3_HIP_CK((::strix::attn_core::dense::launch<Cascade3FlashPolicy, true>(
                    fa, tp.local_q_heads, stream, splits > 1U ? impl.d_attn_flash_ws : nullptr, splits)));
                used_flash = true;
            }
#else
            (void)gqa;
#endif
            if (!used_flash) {
                const dim3 attn_grid(tp.local_q_heads, rows);
                hipLaunchKernelGGL(nope_gqa_prefill_generic_kernel, attn_grid, dim3(128U), 0, stream,
                                   impl.d_attn_q_f32, impl.attn_k_caches[a], impl.attn_v_caches[a],
                                   start_pos, rows, tp.local_q_heads, tp.local_kv_heads, c.head_dim,
                                   impl.d_attn_out_f32);
                C3_HIP_CK(hipGetLastError());
            }
            mark(tp0, ms_attn_flash);

            const std::size_t o_elems = static_cast<std::size_t>(rows) * tp.local_q_w;
            if (format_uses_fp16_act(ld.attn.o_proj.format)) {
                C3_HIP_CK(launch_f32_to_f16(impl.d_attn_out_f32, impl.d_act_16, o_elems, stream));
            } else {
                C3_HIP_CK(launch_f32_to_bf16(impl.d_attn_out_f32, impl.d_act_16, o_elems, stream));
            }

            if (is_tp) {
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.attn.o_proj, impl.d_act_16,
                                                  impl.d_tp_partial, nullptr, rows, GemmEpilogue::none, stream));
                mark(tp0, ms_attn_gemm);
                const HipNextNormHint hint = make_prefill_next_norm_hint(impl, l, rows, use_f16_act);
                tp_all_reduce_and_add(impl, rows, l, kAllReduceTagAttn, has_next_layer,
                                      hint.norm_weight ? &hint : nullptr, &norm_already_done);
                mark(tp0, ms_ar);
            } else {
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.attn.o_proj, impl.d_act_16,
                                                  impl.d_h, nullptr, rows, GemmEpilogue::add_inplace, stream));
                mark(tp0, ms_attn_gemm);
            }
            break;
        }
        case LayerKind::moe: {
            float* moe_dst = is_tp ? impl.d_tp_partial : impl.d_h;
            bool add_routed = !is_tp;

            // 1. Exact FP32 tiled router GEMM (32x128 single pass over X) + top-K
            const dim3 r_grid((E + 127U) / 128U, (rows + 31U) / 32U);
            hipLaunchKernelGGL(fp32_router_gemm_tiled_kernel, r_grid, dim3(256U), 0, stream,
                               ld.moe.router_weight, impl.d_normed_f32, impl.d_router_logits, rows, E, H);
            C3_HIP_CK(hipGetLastError());

            C3_HIP_CK(launch_moe_router_topk_from_logits(
                impl.d_router_logits, ld.moe.router_bias, rows, E, K,
                c.n_group, c.topk_group, c.norm_topk_prob, c.routed_scaling_factor,
                impl.d_topk_ids, impl.d_topk_weights, stream));
            mark(tp0, ms_moe_router);

            // 2. Shared expert with FUSED up_proj + ReLU^2 -> 16-bit (eliminates intermediate FP32 write/read!)
            if (c.n_shared_experts > 0U) {
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.moe.shared_up, impl.d_normed_16,
                                                  nullptr, impl.d_shared_act_16, rows,
                                                  GemmEpilogue::relu2_to_16, stream));
                C3_HIP_CK(launch_matrix_gemm_16_a(ld.moe.shared_down, impl.d_shared_act_16,
                                                  moe_dst, nullptr, rows,
                                                  is_tp ? GemmEpilogue::none : GemmEpilogue::add_inplace, stream));
                add_routed = true;
            }
            mark(tp0, ms_moe_shared);

            // 3. Bucket token-expert pairs and build grouped WMMA tile table
            const std::uint32_t total_slots = rows * K;
            std::uint32_t num_tiles = 0U;
            const std::uint32_t* d_num_tiles_ptr = nullptr;
            if (use_device_csr) {
                // Zero-sync Wave32 LDS CSR & MoeTileDesc builder on GPU (zero host sync!)
                hipLaunchKernelGGL(moe_build_csr_and_tiles_kernel, dim3(1U), dim3(256U), 0, stream,
                                   impl.d_topk_ids, total_slots, K,
                                   tp.expert_begin, tp.local_n_experts, moe_bm,
                                   impl.d_sorted_tok_idx, impl.d_tok_to_sorted,
                                   impl.d_moe_tiles, impl.d_moe_num_tiles);
                C3_HIP_CK(hipGetLastError());
                // Tight mathematical upper bound on tile count; excess blocks exit immediately on line 1.
                num_tiles = ((total_slots + moe_bm - 1U) / moe_bm) + tp.local_n_experts;
                d_num_tiles_ptr = impl.d_moe_num_tiles;
            } else {
                const std::size_t tk_bytes = static_cast<std::size_t>(total_slots) * sizeof(std::uint32_t);
                C3_HIP_CK(hipMemcpyAsync(impl.h_pinned_topk_ids, impl.d_topk_ids, tk_bytes,
                                         hipMemcpyDeviceToHost, stream));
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
                    for (std::uint32_t off = 0U; off < cnt; off += moe_bm) {
                        const std::uint32_t tc = std::min<std::uint32_t>(moe_bm, cnt - off);
                        impl.h_pinned_moe_tiles[num_tiles++] = MoeTileDesc{le, expert_offsets[le] + off, tc};
                    }
                }
                const std::uint32_t local_slots = expert_offsets[tp.local_n_experts];

                for (std::uint32_t r = 0U; r < rows; ++r) {
                    for (std::uint32_t k = 0U; k < K; ++k) {
                        const std::uint32_t flat = r * K + k;
                        const std::uint32_t ge = impl.h_pinned_topk_ids[flat];
                        if (ge >= tp.expert_begin && ge < tp.expert_begin + tp.local_n_experts) {
                            const std::uint32_t le = ge - tp.expert_begin;
                            const std::uint32_t dst = expert_cursor[le]++;
                            impl.h_pinned_sorted_tok_idx[dst] = r;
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
                    C3_HIP_CK(hipMemcpyAsync(impl.d_moe_tiles, impl.h_pinned_moe_tiles,
                                             static_cast<std::size_t>(num_tiles) * sizeof(MoeTileDesc),
                                             hipMemcpyHostToDevice, stream));
                }
                C3_HIP_CK(hipMemcpyAsync(impl.d_tok_to_sorted, impl.h_pinned_tok_to_sorted, tk_bytes,
                                         hipMemcpyHostToDevice, stream));
            }
            mark(tp0, ms_moe_bucket);

            if (num_tiles > 0U) {
                // 4. SINGLE-LAUNCH Grouped MoE up_proj + zero-copy indexed A gather + FUSED ReLU^2 -> 16-bit!
                C3_HIP_CK((dispatch_moe_grouped_gemm<true, GemmEpilogue::relu2_to_16>(
                    ld.moe.experts_up, impl.d_normed_16, impl.d_sorted_tok_idx,
                    impl.d_moe_tiles, num_tiles, d_num_tiles_ptr, moe_bm, nullptr, impl.d_moe_act_16, stream)));
                mark(tp0, ms_moe_up);

                // 5. SINGLE-LAUNCH Grouped MoE down_proj!
                C3_HIP_CK((dispatch_moe_grouped_gemm<false, GemmEpilogue::none>(
                    ld.moe.experts_down, impl.d_moe_act_16, nullptr,
                    impl.d_moe_tiles, num_tiles, d_num_tiles_ptr, moe_bm, impl.d_moe_down_f32, nullptr, stream)));
                mark(tp0, ms_moe_down);
            }

            // 6. Vectorized deterministic atomic-free weighted combine (+ residual add)
            const std::uint32_t comb_w = ((H & 3U) == 0U) ? (H >> 2U) : H;
            const dim3 add_grid((comb_w + 255U) / 256U, rows);
            hipLaunchKernelGGL(moe_gather_weighted_add_kernel, add_grid, dim3(256U), 0, stream,
                               impl.d_moe_down_f32, impl.d_tok_to_sorted, impl.d_topk_weights,
                               moe_dst, rows, K, H, add_routed);
            C3_HIP_CK(hipGetLastError());
            mark(tp0, ms_moe_comb);

            if (is_tp) {
                const HipNextNormHint hint = make_prefill_next_norm_hint(impl, l, rows, use_f16_act);
                tp_all_reduce_and_add(impl, rows, l, kAllReduceTagMoe, has_next_layer,
                                      hint.norm_weight ? &hint : nullptr, &norm_already_done);
                mark(tp0, ms_ar);
            }
            break;
        }
        }
    }

    if (do_prof && tp.rank == 0U) {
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
                                   std::uint32_t M, GemmEpilogue epilogue, hipStream_t stream) {
    auto dispatch_ep = [&]<GemmEpilogue Ep>() -> hipError_t {
        switch (weight.format) {
        case WeightFormat::bf16: return dispatch_dense_gemm_typed<WeightFormat::bf16, Ep>(weight, a_16, c_f32, c_16, M, stream);
        case WeightFormat::fp16: return dispatch_dense_gemm_typed<WeightFormat::fp16, Ep>(weight, a_16, c_f32, c_16, M, stream);
        case WeightFormat::q8_0: return dispatch_dense_gemm_typed<WeightFormat::q8_0, Ep>(weight, a_16, c_f32, c_16, M, stream);
        case WeightFormat::int4: return dispatch_dense_gemm_typed<WeightFormat::int4, Ep>(weight, a_16, c_f32, c_16, M, stream);
        }
        return hipErrorInvalidValue;
    };
    switch (epilogue) {
    case GemmEpilogue::none: return dispatch_ep.template operator()<GemmEpilogue::none>();
    case GemmEpilogue::add_inplace: return dispatch_ep.template operator()<GemmEpilogue::add_inplace>();
    case GemmEpilogue::relu2_to_16: return dispatch_ep.template operator()<GemmEpilogue::relu2_to_16>();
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

}  // namespace strix::nemotron_cascade3::hip_detail
