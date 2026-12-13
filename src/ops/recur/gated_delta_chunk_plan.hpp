#pragma once

#include <cstdint>

namespace strix::ops::recur::gdn_chunk {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GDN_CHUNK_HD __host__ __device__
#else
#define STRIX_GDN_CHUNK_HD
#endif

// C32 retains the dense T/P image. C64 transfers only causal 16x16 panels,
// in row-panel order, keeping the diagonal panels dense for WMMA.
template <unsigned Rows> struct Geometry {
    static_assert(Rows == 32U || Rows == 64U);
    static constexpr unsigned panels = Rows / 16U;
    static constexpr unsigned causal_panels = panels * (panels + 1U) / 2U;
    static constexpr unsigned matrix_elements = Rows == 32U ? Rows * Rows : causal_panels * 256U;

    STRIX_GDN_CHUNK_HD static constexpr unsigned panel(unsigned row, unsigned col) {
        return row * (row + 1U) / 2U + col;
    }
    STRIX_GDN_CHUNK_HD static constexpr unsigned index(unsigned row, unsigned col) {
        if constexpr (Rows == 32U) return row * Rows + col;
        else return panel(row / 16U, col / 16U) * 256U + (row % 16U) * 16U + col % 16U;
    }
    STRIX_GDN_CHUNK_HD static constexpr unsigned chunks(std::uint32_t count) {
        return count / Rows + (count % Rows != 0U);
    }

    // The scan's FP32 output scratch starts at the first chunk of this span,
    // even when the input rows and the state belong to a much longer call.
    STRIX_GDN_CHUNK_HD static constexpr std::uint64_t span_offset(
        std::uint32_t first_row, std::uint32_t first_chunk, std::uint64_t stride) {
        return std::uint64_t{first_row - first_chunk * Rows} * stride;
    }
    STRIX_GDN_CHUNK_HD static constexpr unsigned output_row(unsigned panel_row, unsigned element, unsigned half_wave) {
        return 16U * panel_row + 2U * element + half_wave;
    }
};

STRIX_GDN_CHUNK_HD constexpr std::uint64_t padded_rows(std::uint32_t count, unsigned rows) {
    return (static_cast<std::uint64_t>(count) + rows - 1U) / rows * rows;
}

#undef STRIX_GDN_CHUNK_HD

}  // namespace strix::ops::recur::gdn_chunk
