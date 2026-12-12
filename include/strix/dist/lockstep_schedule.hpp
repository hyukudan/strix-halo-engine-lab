#pragma once
// Shared, same-stream pair schedule. Channel owns the host transport for the
// whole pass. Only the Direct rings carry large messages, including each chunk
// of one large message. Neither route hands the host transport to the other.
#include "strix/dist/transport.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::dist::lockstep {

struct Schedule {
    std::size_t capacity;
    std::size_t direct_capacity;  // zero on a Channel-only link
    std::size_t channel_bytes;    // inclusive payload limit, zero keeps Direct

    [[nodiscard]] bool has_channel() const noexcept { return !direct_capacity || channel_bytes; }
    [[nodiscard]] bool direct(std::size_t bytes) const noexcept {
        return direct_capacity && bytes > channel_bytes;
    }

    // Startup only, before lending the host wire to Channel. The effective
    // policy travels as fixed-width words, so peers on different routes still
    // exchange the same record length. No pointer, padding or SDK type on wire.
    struct Policy {
        std::uint64_t rings{}, routes{}, epoch{}, plan{}, crc{}, deferred{}, depth{},
                      publish{}, eager{}, busy{}, jobs{};
    };
    void agree(Transport& wire, unsigned rank, const Policy& p) const {
        using Record = std::array<std::uint64_t, 16>;
        // Version 2 ends preposting at every Channel and pass boundary.
        Record mine{0x4c53505343480002ULL, rank, capacity, direct_capacity, channel_bytes,
                    p.rings, p.routes, p.epoch, p.plan, p.crc, p.deferred, p.depth, p.publish,
                    p.eager, p.busy, p.jobs};
        Record peer{};
        wire.exchange(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
        mine[1] = 1U - rank;
        if (rank > 1 || !capacity || peer != mine)
            throw std::runtime_error("lockstep: peer rank, route, capacity or Channel schedule mismatch");
        if (channel_bytes && (!direct_capacity || wire.name().starts_with("tcp")))
            throw std::invalid_argument("lockstep: a Channel threshold needs host streams and Direct rings");
    }

    // A submitted RX runs against gpu_stall_ms. Neither Channel work nor
    // the gap between passes has a time bound, even for a repeated pass.
    [[nodiscard]] std::size_t next_direct(std::span<const unsigned> pass, std::size_t index, bool /*repeat*/) const {
        if (index >= pass.size()) throw std::out_of_range("lockstep: invalid pass index");
        if (!direct(pass[index]) || index + 1U == pass.size()) return 0;
        const auto next = pass[index + 1U];
        return next <= capacity && direct(next) ? next : 0U;
    }

    template<class Comm, class Channel, class Stream, class Tag>
    void exchange(Comm& comm, Channel* channel, Stream stream, const void* tx, void* rx,
                  std::size_t bytes, std::size_t next_hint, Tag tag) const {
        if (!tx || !rx || !bytes || bytes > capacity || next_hint > capacity)
            throw std::invalid_argument("lockstep: invalid buffers or message size");
        if (direct(bytes)) {
            comm.set_next_direct_hint(direct(next_hint) ? next_hint : 0U);
            comm.exchange(stream, tx, rx, bytes, tag);
        } else {
            if (!channel) throw std::logic_error("lockstep: missing Channel");
            channel->exchange(stream, tx, rx, bytes, tag);
        }
    }
};

} // namespace strix::dist::lockstep
