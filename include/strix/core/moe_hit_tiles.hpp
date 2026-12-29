#pragma once

namespace strix::core {

// Dispatch one deduplicated expert. hits is its mask popcount. The callback
// receives <tile capacity>(first hit ordinal, live hits) in set-bit order.
// Ordinals are local to the expert, not slot IDs. A streaming consumer can
// carry its mask cursor across calls and advance only by the live count.
template <class Visit>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr void dispatch_moe_hit_tiles(unsigned hits, Visit&& visit) {
    unsigned first = 0;
    while (hits > 16U) {
        visit.template operator()<16>(first, 16U);
        first += 16U;
        hits -= 16U;
    }
    if (hits > 8U) {
        visit.template operator()<16>(first, hits);
    } else if (hits > 4U) {
        visit.template operator()<8>(first, hits);
    } else if (hits != 0U) {
        visit.template operator()<4>(first, hits);
    }
}

} // namespace strix::core
