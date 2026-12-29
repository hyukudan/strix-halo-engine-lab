#pragma once

#include "strix/exec/distributed_cohort_scheduler.hpp"
#include "strix/models/magi2/magi2_geometry.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <bit>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace strix::magi2::sharding {

struct Range {
    unsigned begin, end;
    constexpr bool owns(unsigned id) const { return begin <= id && id < end; }
};

struct PP2 {
    static constexpr std::array<Range, 2> blocks{{{0, 20}, {20, 40}}};
    static constexpr unsigned streams = 4;
};

struct EP2 {
    // The router, split/merge slice and all 256 experts stay with each head.
    static constexpr std::array<Range, 2> heads{{{0, 8}, {8, 16}}};
    static constexpr unsigned experts_per_head = 256;
    static constexpr unsigned head_width = 512;
    static constexpr Bytes dispatch_bytes = 0;

    static constexpr unsigned slot(unsigned head, unsigned expert) {
        if (head >= 16 || expert >= experts_per_head)
            throw std::out_of_range("invalid MAGI-2 head or expert");
        return head * experts_per_head + expert;
    }
};
static_assert(16 * EP2::experts_per_head == experts_per_layer);

// Aggregate BF16 payload across both directions, excluding framing.
// A 32-bit padded row count keeps even the largest step within 64 bits.
inline constexpr Bytes hidden = 6144;
inline constexpr Bytes routed_width = 16 * EP2::head_width;
inline constexpr Bytes bf16 = sizeof(std::uint16_t);

constexpr Bytes pp2_bytes(std::uint32_t rows) {
    return bf16 * PP2::streams * hidden * rows;
}
constexpr Bytes pp2_return_bytes(std::uint32_t video, std::uint32_t audio) {
    return bf16 * (48ULL * video + 64ULL * audio);
}
constexpr Bytes replicated_ep2_bytes(std::uint32_t rows) {
    // Each peer sends half the heads before replicated merge.
    return bf16 * moe_layers * routed_width * rows;
}
constexpr Bytes hybrid_ep2_bytes(std::uint32_t rows) {
    // Both peers send full attention and combined FFN partials per block.
    return 2 * bf16 * 40 * 2 * hidden * rows;
}
constexpr Bytes tp2_intermediate_bytes(std::uint32_t rows) {
    return hybrid_ep2_bytes(rows) + 2 * bf16 * moe_layers * routed_width * rows;
}

enum class Phase : std::uint16_t {
    streams = 1, latents, heads, attention, ffn, intermediate
};

// Fixed little-endian wire layout. Rank identifies the sender.
struct PacketHeader {
    static constexpr std::uint32_t signature = 0x3247414d; // MAG2
    std::uint32_t magic = signature;
    std::uint16_t version = 1;
    Phase phase{};
    std::uint32_t step{}, layer{}, chunk{}, rank{};
    Bytes payload_bytes{};
    bool operator==(const PacketHeader&) const = default;
};
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(PacketHeader) == 32 && std::is_trivially_copyable_v<PacketHeader>);

// Build expected from the local schedule before reading any peer payload.
// On false the transport must also signal abort to the other rank.
[[nodiscard]] inline bool accept_header(exec::DistributedCohortScheduler& scheduler,
                                        const PacketHeader& expected,
                                        const PacketHeader& received) {
    if (scheduler.aborted()) return false;
    if (received == expected && received.magic == PacketHeader::signature &&
        received.version == 1 && received.rank < 2 && received.layer < 40 &&
        received.phase >= Phase::streams && received.phase <= Phase::intermediate &&
        received.payload_bytes % bf16 == 0)
        return true;
    scheduler.abort();
    return false;
}

// Non-EXACT versus unsplit projections. EP2 requires an explicit quality gate.
// Exchange rounded BF16 partials, widen for the local add and round once.
inline void combine_partials(std::span<std::uint16_t> local,
                             std::span<const std::uint16_t> peer) {
    if (local.size() != peer.size())
        throw std::invalid_argument("MAGI-2 partial lengths differ");
    using namespace numeric::bf16_bits;
    for (std::size_t i = 0; i < local.size(); ++i)
        local[i] = float_to_bf16(bf16_to_float(local[i]) + bf16_to_float(peer[i]));
}

} // namespace strix::magi2::sharding
