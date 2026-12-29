#pragma once

#include <stdexcept>

namespace strix::moe {

template <int MaskWords>
inline constexpr unsigned dedup_slot_capacity = 64U * MaskWords;

template <int MaskWords>
inline void check_dedup_slots(unsigned slots) {
    static_assert(MaskWords == 4 || MaskWords == 6 || MaskWords == 10);
    if (slots > dedup_slot_capacity<MaskWords>)
        throw std::invalid_argument("Q8 dedup slot count exceeds mask capacity");
}

} // namespace strix::moe
