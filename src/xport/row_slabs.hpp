#pragma once
// Consumer-side row slabs of one exchanged message of `rows` rows (host only, no device types).
//
// A slab is a whole number of rows that a consumer may start on before the rest of the message has landed. The sender
// is unchanged (one message, one set of wire chunks); only the receiver publishes one flag per slab as the bytes land.
// The slab size is a multiple of `row_tile` rows so every full tile of the consumer's row kernels is preserved and only
// the original masked tail is partial; a message too short to hold two slabs stays whole (0).
#include <algorithm>
#include <cstddef>
#include <limits>

namespace strix::xport {
inline constexpr unsigned kMaxRowSlabs = 8;

// Bytes of one slab, or 0 for "no slabs" (invalid geometry or fewer than two slabs' worth of rows).
[[nodiscard]] inline std::size_t row_slab_bytes(std::size_t rows, unsigned slabs, std::size_t row_bytes,
                                                std::size_t row_tile = 16) noexcept {
    if (slabs <= 1 || slabs > kMaxRowSlabs || row_bytes == 0 || row_tile == 0 ||
        rows > std::numeric_limits<std::size_t>::max() / row_bytes) return 0;
    // Round up using quotients; never form rows + slabs - 1, or twice a rounded size.
    const std::size_t target = rows / slabs + (rows % slabs != 0);
    const std::size_t tiles = target / row_tile + (target % row_tile != 0);
    if (tiles > (rows / 2U) / row_tile) return 0;
    return tiles * row_tile * row_bytes;
}

// Number of slabs of a message of `bytes` (>= 1) bytes; 1 when slabs are off.
// Saturate unrepresentable counts so callers can reject them rather than see a wrapped small count.
[[nodiscard]] inline unsigned row_slab_count(std::size_t bytes, std::size_t slab_bytes) noexcept {
    if (slab_bytes == 0 || bytes == 0) return 1U;
    const std::size_t count = 1U + (bytes - 1U) / slab_bytes;
    return static_cast<unsigned>(std::min(count, std::size_t{std::numeric_limits<unsigned>::max()}));
}

// After `landed` payload bytes are in the receive slot: the number of NON-FINAL slabs fully landed (>= `published`). The
// final slab is never counted here: its flag waits for the message's trailer / CRC gate.
[[nodiscard]] inline unsigned row_slabs_landed(std::size_t bytes, std::size_t slab_bytes, std::size_t landed,
                                               unsigned published) noexcept {
    if (slab_bytes == 0 || bytes == 0) return published;
    // The last slab is gated separately. Division avoids wrap and a loop over invalid geometry.
    const std::size_t complete = std::min((bytes - 1U) / slab_bytes, landed / slab_bytes);
    return std::max(published, static_cast<unsigned>(std::min(complete, std::size_t{std::numeric_limits<unsigned>::max()})));
}
}  // namespace strix::xport
