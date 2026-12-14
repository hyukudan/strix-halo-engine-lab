#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KQUANT_SCALE_INLINE __device__ __forceinline__
#else
#define STRIX_KQUANT_SCALE_INLINE inline
#endif

namespace strix::moe_core {

// Only the 128-row Q4_K gate/up tile with reused headers and the DA16
// completion protocol has a register-cache binding. Preserve every other
// schedule, including the independent packed-weight and route-storage paths.
struct KQuantScaleReuse {
    static constexpr unsigned tune = 82U;

    static constexpr bool eligible(unsigned schedule, bool q4_k, bool compressed_slots, bool other_schedule) {
        return schedule == tune && q4_k && !compressed_slots && !other_schedule;
    }

    static constexpr bool resources(std::uint64_t scratch, int reference_blocks, int candidate_blocks) {
        return scratch == 0U && reference_blocks > 0 && candidate_blocks >= reference_blocks;
    }
};

// The first word of a K256 header carries the same two binary16 scales for
// each of its four consecutive K64 steps. Each lane owns its own scales.
struct KQuantHeaderScales {
    float d{};
    float dm{};

    template<class Widen>
    STRIX_KQUANT_SCALE_INLINE void refresh(unsigned step_in_block, std::uint32_t header, Widen widen) {
        if (step_in_block == 0U) {
            d = widen(static_cast<std::uint16_t>(header));
            dm = widen(static_cast<std::uint16_t>(header >> 16U));
        }
    }
};

} // namespace strix::moe_core

#undef STRIX_KQUANT_SCALE_INLINE
