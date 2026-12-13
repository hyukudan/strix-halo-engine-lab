#pragma once

// How one GPU-direct exchange is cut over its rings: pure arithmetic on the message size, the slot size, the
// peer-agreed link weights and min_part. No device, no queue: both ranks evaluate the same function on the same
// agreed inputs, and the host tests evaluate it without either.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::dist {

inline constexpr std::size_t gpu_direct_wire_header_bytes = 64;  // gpu_direct_header_bytes (gpu_direct_copy.hpp)
inline constexpr std::size_t gpu_direct_max_links = 8;
using GpuDirectPartList = std::array<std::pair<std::size_t, std::size_t>, gpu_direct_max_links>;  // {offset, bytes}

// Rings, wire and payload parts of an exchange of `bytes`.
struct GpuDirectGeometry {
    std::size_t bytes = 0, used = 0;
    bool weighted = false;  // the wire parts follow the link weights (otherwise equal parts)
    GpuDirectPartList parts{}, wire{};
    [[nodiscard]] bool same(const GpuDirectGeometry& o) const {
        return bytes == o.bytes && used == o.used && std::equal(wire.begin(), wire.begin() + static_cast<std::ptrdiff_t>(used), o.wire.begin());
    }
};

// Part j of `used` equal parts at 64-byte boundaries: every part but the last is ceil(bytes / used) rounded up
// to 64, so no part exceeds the slot when bytes <= used x slot (the slot is whole frames).
[[nodiscard]] inline std::size_t gpu_direct_part_stride(std::size_t bytes, std::size_t used) {
    return ((bytes + used - 1U) / used + 63U) & ~std::size_t{63};
}
[[nodiscard]] inline std::pair<std::size_t, std::size_t> gpu_direct_equal_part(std::size_t bytes, std::size_t j, std::size_t used) {
    const auto stride = gpu_direct_part_stride(bytes, used);
    const auto begin = std::min(bytes, stride * j), end = j + 1U == used ? bytes : std::min(bytes, stride * (j + 1U));
    return {begin, end - begin};
}

// Weights that ask for unequal parts: every one known (nonzero) and not all the same.
[[nodiscard]] inline bool gpu_direct_weights_differ(std::span<const std::uint32_t> weights) noexcept {
    bool differ = false;
    for (const auto w : weights) {
        if (w == 0U) return false;
        differ |= w != weights[0];
    }
    return differ;
}

// Divide each cable's rate among just its active rings. The common
// multiplier keeps exact ratios for 1..8 shares even for unknown rates
// (equal cable capacity). Independent weights keep the original rules.
[[nodiscard]] inline auto gpu_direct_shares(std::span<const std::uint32_t> rates, std::span<const std::uint32_t> cables) {
    std::array<std::uint32_t, gpu_direct_max_links> out{};
    if (rates.size() != cables.size() || rates.size() > out.size())
        throw std::invalid_argument("gpu-direct: one cable per active ring");
    const bool known = std::find(rates.begin(), rates.end(), 0U) == rates.end();
    const auto scale = std::all_of(rates.begin(), rates.end(), [](auto w) { return w <= UINT32_MAX / 840U; }) ? 840U : 1U;
    for (std::size_t j = 0; j < rates.size(); ++j) {
        const auto shares = cables[j] ? static_cast<unsigned>(std::count(cables.begin(), cables.end(), cables[j])) : 1U;
        out[j] = known ? rates[j] * scale / shares : 840U / shares;
    }
    return out;
}

// `wire` bytes over weights.size() rings in proportion to the weights: part j ends at wire * (w_0 + .. + w_j) / total,
// rounded down to 64 bytes; the last part takes the rest. No cut (the caller keeps the equal parts) when the weights
// do not differ, or when the cut would leave a part empty, larger than a slot, shorter than `floor` bytes, or a last
// part too short for the header and one payload word. The decision depends only on the arguments, which both ranks
// agree on.
[[nodiscard]] inline std::optional<GpuDirectPartList> gpu_direct_weighted_parts(std::size_t wire, std::span<const std::uint32_t> weights,
                                                                                 std::size_t capacity, std::size_t floor) {
    const std::size_t used = weights.size();
    if (used < 2U || used > gpu_direct_max_links || !gpu_direct_weights_differ(weights)) return std::nullopt;
    std::uint64_t total = 0;
    for (const auto w : weights) total += w;
    // floor(wire * through / total) in 64 bits: (wire / total) * through + (wire % total) * through / total, which
    // cannot overflow while total < 2^31. Larger weights (not a link rate in Mb/s) lose their low bits first.
    unsigned shift = 0;
    while ((total >> shift) >= (std::uint64_t{1} << 31U)) ++shift;
    if (shift) {
        total = 0;
        for (const auto w : weights) {
            if ((w >> shift) == 0U) return std::nullopt;
            total += w >> shift;
        }
    }
    GpuDirectPartList out{};
    std::uint64_t through = 0;
    std::size_t begin = 0;
    const std::uint64_t whole = static_cast<std::uint64_t>(wire) / total, rest = static_cast<std::uint64_t>(wire) % total;
    for (std::size_t j = 0; j < used; ++j) {
        through += weights[j] >> shift;
        const std::uint64_t scaled = whole * through + rest * through / total;
        const std::size_t end = j + 1U == used ? wire : static_cast<std::size_t>(scaled) & ~std::size_t{63};
        if (end <= begin || end - begin > capacity || end - begin < floor) return std::nullopt;
        out[j] = {begin, end - begin};
        begin = end;
    }
    if (out[used - 1U].second < gpu_direct_wire_header_bytes + 4U) return std::nullopt;
    return out;
}

// The rule of GpuDirectExchange::start(): the wire message is the payload (zero-padded to whole 4-byte words) followed
// by the 64-byte header; it is split over the first `used` rings at 64-byte boundaries, and the header travels at the
// end of the last part.
//   rings      a requested ring count (the router's; raised to the fewest rings whose slots hold the message), 0: as
//              many rings as give every one at least min_part bytes.
//   weights    one per link in the agreed link order (GpuDirectLink::weight; 0: unknown).
//   weighted   cut the parts in proportion to the weights where gpu_direct_weighted_parts() admits it. A weighted part
//              is never shorter than min_part unless the equal cut of the same message already has a shorter one.
[[nodiscard]] inline GpuDirectGeometry gpu_direct_geometry(std::size_t bytes, unsigned rings, std::span<const std::uint32_t> weights,
                                                           std::size_t capacity, std::size_t min_part, bool weighted,
                                                           std::span<const std::uint32_t> cables = {}) {
    const std::size_t links = weights.size();
    if (links == 0U || links > gpu_direct_max_links || capacity == 0U || min_part == 0U)
        throw std::invalid_argument("gpu-direct geometry: one to eight links, a slot size and a min_part");
    if (!cables.empty() && cables.size() != links) throw std::invalid_argument("gpu-direct: wrong cable count");
    if (bytes > SIZE_MAX - 3U - gpu_direct_wire_header_bytes) throw std::invalid_argument("gpu-direct: wire size overflow");
    GpuDirectGeometry g;
    g.bytes = bytes;
    const std::size_t padded = (bytes + 3U) / 4U * 4U, wire = padded + gpu_direct_wire_header_bytes;
    const std::size_t fit = 1U + (wire - 1U) / capacity;
    std::size_t used = rings ? std::clamp<std::size_t>(std::max<std::size_t>(rings, fit), 1U, links)
                             : std::clamp<std::size_t>(std::max(fit, wire / min_part), 1U, links);
    // The header (and at least one payload byte) must lie wholly in the last part.
    while (used > 1U && gpu_direct_part_stride(wire, used) * (used - 1U) + gpu_direct_wire_header_bytes + 4U > wire) --used;
    g.used = used;
    std::size_t smallest = wire;
    for (std::size_t j = 0; j < used; ++j) {
        g.wire[j] = gpu_direct_equal_part(wire, j, used);
        smallest = std::min(smallest, g.wire[j].second);
    }
    if (weighted) {
        std::array<std::uint32_t, gpu_direct_max_links> shares{};
        if (!cables.empty()) {
            shares = gpu_direct_shares(weights.first(used), cables.first(used));
            weights = shares;
        }
        if (const auto cut = gpu_direct_weighted_parts(wire, weights.first(used), capacity, std::min(min_part, smallest))) {
            g.wire = *cut;
            g.weighted = true;
        }
    }
    for (std::size_t j = 0; j < used; ++j) g.parts[j] = g.wire[j];
    for (std::size_t j = 0; j < used; ++j)
        if (g.wire[j].second == 0U || g.wire[j].second > capacity)
            throw std::logic_error("gpu-direct: part " + std::to_string(j) + " of " + std::to_string(wire) + " wire bytes does not fit a slot");
    g.parts[used - 1U].second -= gpu_direct_wire_header_bytes + (padded - bytes);  // payload bytes of the last part
    return g;
}

}  // namespace strix::dist
