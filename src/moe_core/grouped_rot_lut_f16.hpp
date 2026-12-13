#pragma once
// rot-lut4-g32-v1 / rot-lut6-g32-v1 weight decoder of the grouped FP16 WMMA tile (the decoder trait beside the K-quant
// and GSQ decoders of moe_core/qwen_grouped_tiles.inc and hip_moe_gsq_weights.inc; same fetch / convert interface).
//
// The tile advances K by 64 per step and stages its weight plane in LDS. Per step a thread owns, of its weight row,
// 2 / TPC consecutive K32 groups (strix/moe_rot_lut_prompt_plan.hpp: step_tile, step_group):
//   fetch    per group one 16-byte load of the code nibbles and (lut6) one 8-byte load of the high plane, plus the
//            tile's tier word: global-address loads (they stay in flight across the tile's LDS-only barrier), all
//            4-byte aligned as the format stores them;
//   convert  every stored word through weight::rot_lut::fp16_group_word (byte-select decode, FP32 product by the tier,
//            RNE to FP16): the bits of the format's (tier, code) FP16 table without a gather
//            (tests/rot_lut_fp16_register_tests.cpp: every entry of both widths), eight halves per word in ascending K.
// The level table of the expert is eight words in registers (four used at 4 bits); no LDS table.
// Model-agnostic. Home: shared (HIP MoE core).
#include "moe_core/grouped_f16.hpp"
#include "strix/moe_rot_lut_prompt_plan.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace strix::moe_core {

template <unsigned Bits, unsigned TPC>
struct GroupedRotLutF16 {
    static_assert((Bits == 4U || Bits == 6U) && (TPC == 1U || TPC == 2U));
    using Storage = weight::rot_lut::Storage<Bits>;
    using Table = weight::rot_lut::DeviceTable<Bits>;
    static constexpr unsigned Groups = moe_rot_lut_prompt::kGroupsPerStep / TPC;  // K32 groups of a thread per step
    static constexpr unsigned Chunks = 4U * Groups;                               // 8-half LDS words of a thread per step
    static constexpr unsigned kTableWords = 8U;
    struct Raw {
        uint4 low[Groups]{};
        uint2 high[Groups]{};
        unsigned tiers = 0;
    };

    // The expert's level table from its eight device words (hip_rot_lut::BoundMatrix::tables).
    static __device__ __forceinline__ Table load_table(const std::uint32_t* words) {
        std::uint32_t w[kTableWords];
#pragma unroll
        for (unsigned i = 0; i < kTableWords; ++i) w[i] = words[i];
        Table table;
        __builtin_memcpy(&table, w, sizeof(table));
        return table;
    }
    static_assert(sizeof(Table) <= kTableWords * sizeof(std::uint32_t));

    static __device__ __forceinline__ void fetch(const unsigned char* row, unsigned step, unsigned part, Raw& r) {
        typedef unsigned Word4 __attribute__((ext_vector_type(4), aligned(4)));
        typedef unsigned Word2 __attribute__((ext_vector_type(2), aligned(4)));
        const std::uintptr_t tile = reinterpret_cast<std::uintptr_t>(row) +
            static_cast<std::uintptr_t>(moe_rot_lut_prompt::step_tile(step)) * Storage::tile_bytes;
#pragma unroll
        for (unsigned q = 0; q < Groups; ++q) {
            const unsigned g = moe_rot_lut_prompt::step_group(step, part, q);
            const Word4 low = *reinterpret_cast<const __attribute__((address_space(1))) Word4*>(tile + moe_rot_lut_prompt::low_offset(g));
            r.low[q] = uint4{low.x, low.y, low.z, low.w};
            if constexpr (Bits == 6U) {
                const Word2 high =
                    *reinterpret_cast<const __attribute__((address_space(1))) Word2*>(tile + moe_rot_lut_prompt::high_offset<Bits>(g));
                r.high[q] = uint2{high.x, high.y};
            }
        }
        r.tiers = *reinterpret_cast<const __attribute__((address_space(1))) unsigned*>(tile + Storage::tier_offset);
    }

    // out[4 q + i] = the eight FP16 operands of word i of the thread's q-th group (halves 32 q + 8 i .. of its span).
    static __device__ __forceinline__ void convert(const Raw& r, unsigned step, unsigned part, const Table& table, uint4 (&out)[Chunks]) {
#pragma unroll
        for (unsigned q = 0; q < Groups; ++q) {
            const unsigned tier = moe_rot_lut_prompt::tier_of(r.tiers, moe_rot_lut_prompt::step_group(step, part, q));
            const std::uint32_t low[4]{r.low[q].x, r.low[q].y, r.low[q].z, r.low[q].w};
            const std::uint32_t high[2]{r.high[q].x, r.high[q].y};
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) {
                const auto word = weight::rot_lut::fp16_group_word(low, high, i, tier, table);
                out[4U * q + i] = uint4{word.w[0], word.w[1], word.w[2], word.w[3]};
            }
        }
    }
};

}  // namespace strix::moe_core
