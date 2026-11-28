#pragma once

#include <cstddef>
#include <cstdint>

namespace strix::core::fma_rows_chunked {

template <class Half, unsigned Input, unsigned First, unsigned Second>
struct View {
    static constexpr unsigned input = Input;
    static constexpr unsigned first_width = First;
    static constexpr unsigned second_width = Second;
    static constexpr unsigned output = First + Second;
    static constexpr unsigned chunks = Input / 8;
    // Decode rings consume whole chunks; the LDS pipeline consumes pairs of 16-chunk stages.
    static_assert(Input > 0 && Input % 768 == 0);
    static_assert(First > 0 && Second > 0 && First % 32 == 0 && Second % 32 == 0 && output % 64 == 0);

    static constexpr std::size_t weight_offset(unsigned i, unsigned o) {
        return (static_cast<std::size_t>(i / 8) * output + o) * 8 + i % 8;
    }

    const float* x;
    const Half* w;
    float* first;
    float* second;
    std::uint32_t rows;
    std::uint32_t first_out = 0;
};

}  // namespace strix::core::fma_rows_chunked
