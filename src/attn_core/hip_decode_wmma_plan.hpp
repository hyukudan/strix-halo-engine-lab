#pragma once

#include "masks.hpp"
#include "strix/attn/hip_decode_wmma.hpp"

namespace strix::attn_core {

// Single-query admission uses the row's visible span, including on replay.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool hip_decode_wmma_short(unsigned position, unsigned window,
                                     unsigned min_keys = attn::HipDecodeWmma::min_decode_keys) {
    return position - mask::window_lo(position, window) < min_keys - 1U;
}

struct HipDecodeWmmaBatch {
    attn::HipDecodeWmma wmma;
    bool filter_short = false;
};

// The host can omit empty launches when it knows every window in the batch.
// A verify window always uses WMMA; a singleton uses its own visible keys.
template <class ContinuesWindow, class Position>
inline HipDecodeWmmaBatch hip_decode_wmma_batch(attn::HipDecodeWmma wmma, unsigned count, unsigned window,
                                                ContinuesWindow continues_window, Position position) {
    unsigned longest = 0U;
    bool has_short = false;
    for (unsigned first = 0U; first < count;) {
        unsigned rows = 1U;
        while (!wmma.independent_rows && rows < count - first && continues_window(first + rows)) ++rows;
        if (rows == 1U && hip_decode_wmma_short(position(first), window, wmma.short_keys())) has_short = true;
        else if (rows > longest) longest = rows;
        first += rows;
    }
    wmma.enabled = wmma.enabled && longest != 0U;
    wmma.max_window_rows = longest;
    return {wmma, wmma.enabled && has_short};
}

// End an eager launch at a window boundary when the preceding windows
// fit. A window larger than the workspace still makes forward progress.
template <class ContinuesWindow>
inline unsigned hip_decode_wmma_chunk(unsigned capacity, unsigned remaining, ContinuesWindow continues_window) {
    if (remaining <= capacity) return remaining;
    unsigned width = capacity;
    while (width != 0U && continues_window(width)) --width;
    return width != 0U ? width : capacity;
}

// Query columns are (position, head-in-KV-group). Only consecutive
// positions on the same cache can use the same K and V operands.
// Pack: query columns of one tile (BQ32 legacy windows; BQ16 row-invariant windows).
template <unsigned Group, unsigned Pack = attn::HipDecodeWmma::query_pack>
struct HipDecodeWmmaTile {
    static_assert(Group > 0U && Group <= attn::HipDecodeWmma::panel_queries);
    static constexpr unsigned panel_rows = attn::HipDecodeWmma::panel_queries / Group;
    static constexpr unsigned tile_rows = Pack / Group;

#if defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr bool uses_two_panels(unsigned rows) { return rows > panel_rows; }

    template <class ContinuesWindow>
#if defined(__HIPCC__)
    __host__ __device__
#endif
    static constexpr unsigned count(unsigned first, unsigned limit, ContinuesWindow continues_window) {
        if (first >= limit) return 0U;
        // Anchor at the window head so an earlier, independent lane cannot
        // split the window in the middle of a query tile.
        if (first != 0U && continues_window(first)) {
            if (first < tile_rows) return 0U;
            unsigned head = first - 1U;
            while (head != 0U && continues_window(head)) --head;
            if ((first - head) % tile_rows != 0U) return 0U;
        }
        unsigned rows = 1U;
        while (rows < tile_rows && rows < limit - first && continues_window(first + rows)) ++rows;
        return rows;
    }
};

} // namespace strix::attn_core
