#pragma once

#include <cstddef>

namespace strix::nemochonk::flash_fast {
inline constexpr unsigned max_prefill_chunk = 8192;

constexpr bool prefill_rows_fit(std::size_t rows, std::size_t capacity) {
    return rows && rows <= max_prefill_chunk && rows <= capacity;
}

// Each mapped direction holds one payload at a time, even on a split direct link.
constexpr bool prefill_buffers_fit(std::size_t rows, std::size_t scratch_rows,
                                   std::size_t exchange_bytes, std::size_t tp_bytes,
                                   std::size_t ep_bytes) {
    return prefill_rows_fit(rows, scratch_rows) && tp_bytes <= exchange_bytes &&
           ep_bytes <= exchange_bytes;
}

constexpr bool can_overlap_decode(bool enabled, unsigned world, bool comm_ready,
                                  char kind, bool has_moe) {
    return enabled && world > 1 && comm_ready && has_moe && (kind == 'M' || kind == '*');
}
} // namespace strix::nemochonk::flash_fast
