#pragma once
// Host-only wire construction, shared by native progress and the bytewise gate.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

namespace strix::xport {
// Control records that already carry their wire identity use the host part of the channel, without a device slot.
class HostChannel {
public:
    template<class Wire, class Record>
    static void exchange_host(Wire&& wire, const Record& local, Record& remote) {
        static_assert(std::is_trivially_copyable_v<Record>);
        wire(std::as_bytes(std::span(&local, 1)), std::as_writable_bytes(std::span(&remote, 1)));
    }
};
// The same payload-plus-record transfer is used by fixed trailers and by the
// last chunk of a bulk message. Both slots reserve room for the record.
template<class Wire>
void exchange_payload_tail(Wire&& wire, const std::byte* tx, std::byte* rx,
                           std::size_t payload_bytes, std::size_t tail_bytes) {
    wire(std::span(tx, payload_bytes + tail_bytes), std::span(rx, payload_bytes + tail_bytes));
}
// A payload CRC may be checked after the payload is published to its consumer (deferred: off the critical path) only
// when the transport already verified every delivered byte (Transport::verifies_delivery). Otherwise the receiver
// checks it before the publication, so no consumer ever reads a payload known to be damaged.
[[nodiscard]] constexpr bool payload_crc_after_publish(bool crc, bool deferred_requested, bool transport_verifies) noexcept {
    return crc && deferred_requested && transport_verifies;
}

// Encode the effective CRC policy even on a short inline frame where
// deferred and previous are both clear. The existing plan field is echoed
// and checked by both peers. No extra bytes or additional control frame.
[[nodiscard]] constexpr std::uint64_t channel_crc_plan(std::uint64_t plan, bool crc, bool deferred) noexcept {
    return plan ^ (!crc ? 0x4352434f46460001ULL : deferred ? 0ULL : 0x435243494e4c0001ULL);
}

// Transport receives exactly payload followed by the engine's trailer, with no added header.
template<class Transport, class Trailer>
void exchange_frame(Transport& transport, std::byte* tx, std::byte* rx,
                    std::size_t bytes, const Trailer& trailer) {
    std::memcpy(tx + bytes, &trailer, sizeof(trailer));
    exchange_payload_tail([&](auto out, auto in) { transport.exchange(out, in); }, tx, rx, bytes, sizeof(Trailer));
}

// Direct coherent payloads have no trailer-sized padding. Exchange the trailer
// separately: never write past the payload into the next owner's live rows.
enum class DirectFramePart { payload, trailer };
template<class Wire, class Trailer>
void exchange_frame_direct(Wire&& wire, const std::byte* tx, std::byte* rx,
                           std::size_t bytes, const Trailer& trailer, Trailer& peer) {
    wire(std::span(tx, bytes), std::span(rx, bytes), DirectFramePart::payload);
    HostChannel::exchange_host([&](auto out, auto in) { wire(out, in, DirectFramePart::trailer); }, trailer, peer);
}

template<class Traits>
[[nodiscard]] typename Traits::Trailer make_trailer(
    const typename Traits::Tag& tag, std::uint64_t epoch, std::uint64_t plan,
    std::uint64_t sequence, std::size_t bytes, std::uint32_t rank,
    bool deferred, std::uint32_t crc, bool previous, std::uint32_t previous_crc) {
    typename Traits::Trailer t;
    t.epoch = epoch;
    t.plan = plan;
    t.sequence = sequence;
    t.step = tag.step;
    t.bytes = static_cast<std::uint32_t>(bytes);
    t.kind = static_cast<std::uint16_t>(tag.kind);
    t.layer = tag.layer;
    t.rank = rank;
    if (deferred) t.flags |= Traits::kDeferred;
    else t.crc32c = crc;
    if (previous) {
        t.flags |= Traits::kPrevious;
        t.prev_crc32c = previous_crc;
    }
    return t;
}
} // namespace strix::xport
