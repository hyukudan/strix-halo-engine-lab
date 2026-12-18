#pragma once
// Where a DeepSeek-V4.1 head step leaves the score rows of the vocabulary slices this process computes. One rule for
// the device forward (the rank command line) and the batch forward (the HTTP server), so a reader of either (arg-max,
// sampling, kept logits) finds a row of a slice at the same place for the same head form:
//
//   logits form     logits[row * vocab + id]: the model's own head, a trellis head without HEADOUT, and every one-row
//                   step (a slice is written in place at logits + slice.first);
//   head-rows form  head_rows[slice k][row][id - slice.first], contiguous rows of `slice.count` scores, `row_capacity`
//                   rows reserved per slice: a step of more than one row whose head writes whole row windows (the hybrid
//                   rot-lut overlay head, STRIX_HYBRID_ROT_LUT_PACK, and the trellis head with HEADOUT).
//
// Host only, no device type. Home: DeepSeek-V4.1 family (strix::ds41).
#include "strix/ds41_layer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::ds41 {

// True when a head step of `rows` rows writes the head-rows form.
[[nodiscard]] constexpr bool head_rows_form(bool hybrid_head, bool trellis_headout, std::uint32_t rows) noexcept {
    return (hybrid_head || trellis_headout) && rows > 1U;
}

// Rows of one slice: `offset` elements into the buffer named by `in_head_rows` (head_rows, else logits) and the
// distance between consecutive rows.
struct HeadRowsAt {
    bool in_head_rows = false;
    std::size_t offset = 0, pitch = 0;
    friend constexpr bool operator==(const HeadRowsAt&, const HeadRowsAt&) = default;
};

// Offset in head_rows of slice `k`'s rows (what the head step itself writes to).
[[nodiscard]] constexpr std::size_t head_rows_offset(std::size_t k, std::size_t row_capacity,
                                                     std::uint32_t slice_count) noexcept {
    return k * row_capacity * slice_count;
}

// Physical byte size of the shared `head_rows` buffer: one allocation serves either a bound hybrid rot-lut head or
// trellis HEADOUT (never allocated twice when both are active).
[[nodiscard]] constexpr std::uint64_t head_rows_buffer_bytes(bool hybrid_head, bool trellis_headout,
                                                             std::uint32_t head_slices, std::uint32_t row_capacity,
                                                             std::uint32_t slice_count) noexcept {
    if (!hybrid_head && !trellis_headout) return 0U;
    return std::uint64_t{head_slices} * row_capacity * slice_count * sizeof(float);
}

// Head-rows bytes added solely because a hybrid rot-lut head is bound: zero when trellis HEADOUT already owns the
// physical buffer (or when no hybrid head is bound).
[[nodiscard]] constexpr std::uint64_t extra_hybrid_head_rows_bytes(bool hybrid_head, bool trellis_headout,
                                                                   std::uint32_t head_slices, std::uint32_t row_capacity,
                                                                   std::uint32_t slice_count) noexcept {
    return hybrid_head && !trellis_headout
               ? head_rows_buffer_bytes(true, false, head_slices, row_capacity, slice_count)
               : 0U;
}

// The rows of the slice that starts at vocabulary id `slice_first`. slice_at(k), k < slices: the slices the last
// head step wrote, in the order it wrote them (the owner's hybrid or trellis list); `valid`: that step used the
// head-rows form. A slice the step did not write (the peer rank's, exchanged into logits) and every logits-form step
// read logits.
template <class SliceAt>
[[nodiscard]] constexpr HeadRowsAt head_rows_at(std::size_t slices, SliceAt&& slice_at, bool valid,
                                                std::uint32_t slice_first, std::uint32_t vocab,
                                                std::size_t row_capacity) {
    if (valid)
        for (std::size_t k = 0; k < slices; ++k)
            if (const VocabSlice slice = slice_at(k); slice.first == slice_first)
                return {true, head_rows_offset(k, row_capacity, slice.count), slice.count};
    return {false, slice_first, vocab};
}

// The same over a contiguous list.
[[nodiscard]] constexpr HeadRowsAt head_rows_at(std::span<const VocabSlice> slices, bool valid, std::uint32_t slice_first,
                                                std::uint32_t vocab, std::size_t row_capacity) {
    return head_rows_at(slices.size(), [slices](std::size_t k) { return slices[k]; }, valid, slice_first, vocab,
                        row_capacity);
}

}  // namespace strix::ds41
