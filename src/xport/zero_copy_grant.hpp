#pragma once

// The decode Channel's zero-copy grant (ChannelOptions::zero_copy, Transport::exchange_direct), kept free of HIP so
// it is tested on every machine (tests/dist_rdma_protocol_tests.cpp).

#include <algorithm>
#include <cstdint>

namespace strix::xport {

// Publishing TX `sequence`, this rank lets the peer write its RX slots up to the returned sequence: RX `sequence`
// itself (its slot is free once TX `sequence` is seen, the channel invariant), and every later RX sequence q whose
// physical slot's previous occupant, q - slots, is at or below `released`, the last RX sequence whose consumers
// retired on the channel stream before this publication.
constexpr std::uint64_t zero_copy_grant(std::uint64_t sequence, std::uint64_t released, unsigned slots) noexcept {
    return std::max<std::uint64_t>(sequence, released + slots);
}

} // namespace strix::xport
