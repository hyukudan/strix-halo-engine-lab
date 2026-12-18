#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strix::pair {
// Scheduling admission is independent of model geometry and environment policy.
constexpr bool selected_row_split_admitted(bool requested, bool identity, unsigned runs) {
    return requested && !identity && runs == 1;
}
constexpr std::size_t selected_row_wire_width(std::size_t width, std::uint64_t visible) {
    return visible < width ? static_cast<std::size_t>(visible) : width;
}
constexpr bool selected_row_wire_u16(std::uint64_t capacity) { return capacity <= 65536; }
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SELECTED_HD __host__ __device__
#else
#define STRIX_SELECTED_HD
#endif
template<class Wire> STRIX_SELECTED_HD constexpr Wire selected_row_pack(std::uint32_t value) { return static_cast<Wire>(value); }
template<class Wire> STRIX_SELECTED_HD constexpr std::uint32_t selected_row_unpack(Wire value) { return static_cast<std::uint32_t>(value); }
template<class Wire> STRIX_SELECTED_HD constexpr Wire selected_row_wire_element(std::size_t i,
        const std::uint32_t* tokens, const std::uint32_t* counts, unsigned first, unsigned count,
        unsigned wire_rows, unsigned width, unsigned stride) {
    const std::size_t lists = std::size_t{wire_rows} * width;
    const auto row = static_cast<unsigned>(i < lists ? i / width : i - lists);
    const unsigned n = row < count ? counts[first + row] : 0U;
    return selected_row_pack<Wire>(i < lists ?
        (i % width < n ? tokens[std::size_t{first + row} * stride + i % width] : 0U) : n);
}
#undef STRIX_SELECTED_HD
// Equal-size TP2 messages, including odd tiles and an empty rank-0 singleton.
// Lists retain their row order; the count plane follows the padded list plane.
struct SelectedRowSplit {
    unsigned first, count, peer_first, peer_count, wire_rows;
    std::size_t width;
    constexpr std::size_t list_offset() const { return std::size_t{first} * width; }
    constexpr std::size_t peer_list_offset() const { return std::size_t{peer_first} * width; }
    constexpr std::size_t count_offset() const { return std::size_t{wire_rows} * width; }
    constexpr std::size_t wire_elements() const { return count_offset() + wire_rows; }
};
constexpr SelectedRowSplit selected_row_split(unsigned rows, unsigned rank, std::size_t width) {
    if (rank > 1 || width == 0) throw std::invalid_argument("selected row split: rank/width");
    const unsigned mid = rows / 2, right = rows - mid;
    return rank == 0 ? SelectedRowSplit{0, mid, mid, right, right, width}
                     : SelectedRowSplit{mid, right, 0, mid, right, width};
}
} // namespace strix::pair
