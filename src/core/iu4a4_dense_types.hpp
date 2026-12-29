#pragma once

#include <cstddef>
#include <cstdint>

namespace strix::core::iu4a4_dense {

#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr std::size_t step_index(unsigned b, unsigned n, unsigned outputs) {
    return ((std::size_t(b) * (outputs / 16U) + n / 16U) * 2U + (n % 2U)) * 8U + (n % 16U) / 2U;
}

struct Act {  // codes [in/16][mp/16][16][8] bytes (pack_byte(k, m, mp)); u [in/128][mp]; base [mp]
    std::uint8_t* codes;
    std::uint32_t* u;
    float* base;
    unsigned rows, in;
};

}  // namespace strix::core::iu4a4_dense
