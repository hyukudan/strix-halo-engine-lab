#pragma once

#include "strix/numeric/bf16_bits.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::core {

// The plain projection supplies its already rounded BF16 result. Each lane owns
// one destination element. Gate rows may be shared or reordered by mod_row.
struct GatedResidual {
    const std::uint32_t* mod_row = nullptr;
    const std::uint16_t* gate = nullptr;

    template <bool Fuse>
#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    inline void store(std::uint16_t& dst, std::uint16_t rounded, std::uint32_t row,
                      std::uint32_t col, std::uint32_t width) const {
        if constexpr (Fuse) {
            using numeric::bf16_bits::bf16_to_float;
            const auto idx = static_cast<std::uint64_t>(mod_row[row]) * width + col;
            dst = weight::scalar_float::bf16_encode(
                bf16_to_float(dst) + bf16_to_float(rounded) * bf16_to_float(gate[idx]));
        } else {
            dst = rounded;
        }
    }
};

}  // namespace strix::core
