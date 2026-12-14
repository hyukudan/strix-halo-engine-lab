#pragma once

// The decode Channel's zero-copy grant (ChannelOptions::zero_copy, Transport::exchange_direct), kept free of HIP so
// it is tested on every machine (tests/dist_rdma_protocol_tests.cpp).

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strix::xport {

// Physical slot count and ring indexing shared by TX, RX, fold (fx_host_ / folded_) and replay_phase().
// Logical in-flight depth stays `depth`; `direct_slots` adds one spare physical slot to every ring so
// replay capture and worker fold writes stay aligned across wraparound.
constexpr unsigned physical_slot_count(unsigned depth, bool direct_slots) noexcept {
    return depth + (direct_slots ? 1U : 0U);
}

constexpr std::size_t ring_slot_index(std::uint64_t sequence, unsigned slots) noexcept {
    return static_cast<std::size_t>((sequence - 1U) % slots);
}

constexpr unsigned ring_replay_phase(std::uint64_t next, unsigned slots) noexcept {
    return static_cast<unsigned>(next % slots);
}

// Publishing TX `sequence`, this rank lets the peer write its RX slots up to the returned sequence: RX `sequence`
// itself (its slot is free once TX `sequence` is seen, the channel invariant), and every later RX sequence q whose
// physical slot's previous occupant, q - slots, is at or below `released`, the last RX sequence whose consumers
// retired on the channel stream before this publication.
constexpr std::uint64_t zero_copy_grant(std::uint64_t sequence, std::uint64_t released, unsigned slots) noexcept {
    return std::max<std::uint64_t>(sequence, released + slots);
}

} // namespace strix::xport
