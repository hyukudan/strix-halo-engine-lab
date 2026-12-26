#pragma once
#include "strix/hip/legacy_intrinsics.hpp"
#include "wmma_fragment.hpp"
#include "attn_core/wmma_types.hpp"
#include <cstddef>

namespace strix::core::wmma_lds {
template <::strix::attn_core::tile::Operand O>
__device__ __forceinline__ ::strix::attn_core::tile::Acc mma_u32x8(
    Frag a, Frag b, ::strix::attn_core::tile::Acc c) noexcept {
    return ::strix::attn_core::tile::mma<O>(
        __builtin_bit_cast(::strix::attn_core::tile::Frag, a),
        __builtin_bit_cast(::strix::attn_core::tile::Frag, b), c);
}

// Wave32 dense and indexed tiles. All waves publish before skipping dead tiles.
// Stage callbacks own the operand layout and the final prefetch repeats the last valid panel.
template <unsigned BK, unsigned kRowTiles, unsigned kColTiles, unsigned BN,
          ::strix::attn_core::tile::Operand kOp, auto Epilogue,
          class PanelA, class PanelB, class Load, class Publish, class Encode>
__device__ __forceinline__ void run_tile(
    PanelA& a_lds, PanelB& b_lds, ::strix::attn_core::tile::Acc (&acc)[kRowTiles][kColTiles],
    std::uint32_t lane, std::uint32_t wm, std::uint32_t wn,
    std::uint32_t r0, std::uint32_t row_cnt, std::uint32_t c0, std::uint32_t N, std::uint32_t K,
    const std::uint32_t* sorted_tok_idx, const float* sorted_weights, float* c_f32, std::uint16_t* c_16,
    Load& load_stage, Publish& publish_stage, Encode encode_relu2) noexcept {
    static_assert(BK == 32U || BK == 64U);
    using GemmEpilogue = decltype(Epilogue);
    const std::uint32_t wave_row0 = wm * (kRowTiles * 16U);
    const std::uint32_t wave_col0 = wn * (kColTiles * 16U);
    const std::uint32_t live_m_tiles =
        (wave_row0 >= row_cnt) ? 0U : (((row_cnt - wave_row0) >= kRowTiles * 16U) ? kRowTiles : ((row_cnt - wave_row0 + 15U) >> 4U));
    const std::uint32_t col_cnt = (c0 < N) ? (((N - c0) < BN) ? (N - c0) : BN) : 0U;
    const std::uint32_t live_n_tiles =
        (wave_col0 >= col_cnt) ? 0U : (((col_cnt - wave_col0) >= kColTiles * 16U) ? kColTiles : ((col_cnt - wave_col0 + 15U) >> 4U));

    load_stage(0U);
    for (std::uint32_t k0 = 0U; k0 < K; k0 += BK) {
        if (k0 > 0U) __syncthreads();
        publish_stage();
        __syncthreads();
        const std::uint32_t k_next = (k0 + BK < K) ? (k0 + BK) : k0;
        load_stage(k_next);
        if (live_m_tiles == 0U || live_n_tiles == 0U) continue;

        const std::uint32_t l16 = lane & 15U;
#pragma unroll
        for (std::uint32_t u = 0U; u < BK / 16U; ++u) {
            Frag fa[kRowTiles];
            Frag fb[kColTiles];
#pragma unroll
            for (std::uint32_t i = 0U; i < kRowTiles; ++i) {
                if (i < live_m_tiles) {
                    fa[i] = staged_fragment<uint4>(&a_lds[wave_row0 + i * 16U + l16][u * 8U]);
                }
            }
#pragma unroll
            for (std::uint32_t j = 0U; j < kColTiles; ++j) {
                if (j < live_n_tiles) {
                    fb[j] = staged_fragment<uint4>(&b_lds[wave_col0 + j * 16U + l16][u * 8U]);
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
                        c_16[dst_idx] = encode_relu2(val);
                    } else {
                        c_f32[dst_idx] = val;
                    }
                }
            }
        }
    }
}
}  // namespace strix::core::wmma_lds
