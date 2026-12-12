#pragma once
// The Wave32 integer schedule shared by dense rows, routed projections and grouped experts.
// Each K256 weight tile is read once per pass. A decoded tile is independent of the activation
// and of the lane that owns the running sum.
#include "core/lowprec_hip/iu4r_row_dot.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace strix::core::rot_lut_lane {

namespace fmt = weight::rot_lut;

__device__ __forceinline__ std::uint32_t load_word(const std::uint8_t* p) {
    std::uint32_t w;
    __builtin_memcpy(&w, p, sizeof(w));
    return w;
}

// These tensors are immutable during a dispatch, with a uniform address in the
// wave. Scalar reads leave the vector memory queue available for the code words.
// Raw lane launches may also pass a byte-aligned image. Preserve that case without
// rounding an address down or reading beyond the end of the last tile.
__device__ __forceinline__ std::uint32_t aligned_tiers(const std::uint8_t* p) {
    using ConstU32 = const std::uint32_t __attribute__((address_space(4)));
    std::uint32_t w;
    __builtin_memcpy(&w, (const ConstU32*)__builtin_assume_aligned(p, 4), sizeof(w));
    return w;
}
template <bool Aligned>
__device__ __forceinline__ std::uint32_t load_tiers(const std::uint8_t* p) {
    if constexpr (!Aligned) {
        if ((reinterpret_cast<std::uintptr_t>(p) & 3U) != 0U)
            return static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(load_word(p))));
    }
    return aligned_tiers(p);
}
__device__ __forceinline__ float load_scale(const float* p) {
    using ConstFloat = const float __attribute__((address_space(4)));
    return *(const ConstFloat*)p;
}

template <unsigned Bits>
struct TileWords {
    std::uint32_t low, high, tiers;
};
template <unsigned Bits, bool Aligned = true>
__device__ __forceinline__ TileWords<Bits> load_tile(const std::uint8_t* tile, unsigned lane) {
    TileWords<Bits> w{load_word(tile + 4U * lane), 0U, load_tiers<Aligned>(tile + fmt::Storage<Bits>::tier_offset)};
    if constexpr (Bits == 6U) w.high = load_word(tile + fmt::Lut6Storage::low_bytes + 4U * (lane / 2U));
    return w;
}

struct DecodedTile {
    fmt::LevelWords levels;
    std::uint32_t tier_bits;  // lanes 4g .. 4g+3 hold group g, expanded once for all pairs
};
template <unsigned Bits>
__device__ __forceinline__ DecodedTile decode_tile(const TileWords<Bits>& w, unsigned lane, const fmt::DeviceTable<Bits>& table) {
    const auto tier = fmt::tier_bits((w.tiers >> (lane & 28U)) & 15U);
    if constexpr (Bits == 6U) return {fmt::decode8(w.low, (w.high >> (16U * (lane % 2U))) & 0xffffU, table), tier};
    else return {fmt::decode8(w.low, table), tier};
}
template <unsigned Bits>
__device__ __forceinline__ DecodedTile decode_tile(const std::uint8_t* tile, unsigned lane, const fmt::DeviceTable<Bits>& table) {
    return decode_tile(load_tile<Bits>(tile, lane), lane, table);
}

// All lanes participate, including when a single nonzero lane owns the result.
// Only the two integer additions commute. Each FP32 FMA consumes the previous
// group's rounded result, and fold_tile remains outside this reduction.
__device__ __forceinline__ float tile_dot(const DecodedTile& tile, iu4r_a8::ActivationWords a) {
    int dot = STRIX_HIP_SUDOT4(true, __builtin_bit_cast(int, tile.levels.even), true, __builtin_bit_cast(int, a.even), 0, false);
    dot = STRIX_HIP_SUDOT4(true, __builtin_bit_cast(int, tile.levels.odd), true, __builtin_bit_cast(int, a.odd), dot, false);
    dot += __builtin_amdgcn_mov_dpp(dot, 0xb1, 0xf, 0xf, true);  // quad_perm [1,0,3,2]
    dot += __builtin_amdgcn_mov_dpp(dot, 0x4e, 0xf, 0xf, true);  // quad_perm [2,3,0,1]
    float sum = 0.0F;
#pragma unroll
    for (unsigned g = 0; g < fmt::kGroups; ++g) {
        const int owner = static_cast<int>(4U * g);
        const int group_dot = __builtin_amdgcn_readlane(dot, owner);
        const float tier = __builtin_bit_cast(float, __builtin_amdgcn_readlane(static_cast<int>(tile.tier_bits), owner));
        sum = __builtin_fmaf(tier, static_cast<float>(group_dot), sum);
    }
    // Finish this fold before starting a sibling dot. Otherwise the scheduler sinks
    // the FMAs and keeps up to four full sets of readlane results live (SGPR spills).
    asm volatile("" : "+s"(sum));
    return sum;
}

// Issue each full window in K order before decoding its first tile. Keeping the
// first use outside the queue rotation lets the compiler wait only for that tile,
// even across a down-projection row boundary. The short tail never overreads.
inline constexpr unsigned kAhead = 2U;
template <unsigned Ahead, class Load, class Apply>
__device__ __forceinline__ void pipeline(unsigned count, const Load& load, const Apply& apply) {
    static_assert(Ahead >= 1U && Ahead <= 4U);
    using Entry = decltype(load(0U));
    if (count == 0U) return;
    unsigned b = 0U;
#pragma nounroll
    for (; count - b >= Ahead; b += Ahead) {
        Entry queue[Ahead];
#pragma unroll
        for (unsigned j = 0; j < Ahead; ++j) {
            queue[j] = load(b + j);
            if constexpr (Ahead > 1U) __builtin_amdgcn_sched_barrier(0);
        }
        apply(b, queue[0]);
        if constexpr (Ahead > 1U) {
            __builtin_amdgcn_sched_barrier(0);
            // Constant slots keep the remaining tiles in registers. Reuse one
            // copy of the expert fold across the three remaining slots at depth 4.
#pragma nounroll
            for (unsigned i = 1U; i < Ahead; ++i) {
                apply(b + i, queue[1]);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (unsigned j = 1U; j + 1U < Ahead; ++j) queue[j] = queue[j + 1U];
            }
        }
    }
    if constexpr (Ahead > 1U) {
#pragma nounroll
        for (; b < count; ++b) apply(b, load(b));
    }
}

}  // namespace strix::core::rot_lut_lane
