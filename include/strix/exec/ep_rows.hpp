#pragma once
// Exact expert-slot join of one routed row between two ranks. Host only: the
// link is any ordered dist::Transport (TCP, the USB4 host path, RDMA or the
// in-process pair) and the rounds are the shared two-rank lockstep.
#include "strix/dist/communicator.hpp"
#include "strix/dist/frame_checksum.hpp"
#include "strix/dist/transport.hpp"
#include "strix/pair/lockstep.hpp"

#include <cstddef>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::exec::ep_rows {

// Contiguous expert ownership: rank r of world holds experts / world ids.
struct Slice {
    unsigned first = 0, count = 0;
    [[nodiscard]] constexpr bool owns(unsigned id) const noexcept { return id - first < count; }
    [[nodiscard]] static constexpr Slice of(unsigned experts, unsigned rank, unsigned world = 2) noexcept {
        return {rank * (experts / world), experts / world};
    }
};

// Fixed header, then top_k slots of width FP32 values in route order. A rank
// fills the slots of the routes it owns and zeroes the rest.
struct SlotHeader {
    static constexpr std::uint32_t kMagic = 0x31525345U; // "ESR1"
    std::uint32_t magic = kMagic, rank = 0;
    std::uint64_t round = 0, ack_round = pair::kNoRound;
    std::uint32_t routes = 0; // FNV-1a of the routed ids: both trunks chose the same experts
    std::uint32_t owned = 0;  // bit i: the sender owns route i
    std::uint32_t payload = 0; // CRC-32C of the slots, unused on delivery-verified links
    std::uint32_t checksum = 0; // FNV-1a of the preceding header bytes
};
static_assert(sizeof(SlotHeader) == 40);

// Both ranks run the same replicated trunk and call join() once per routed
// row with the same ids. Every slot comes from its single owner and the
// caller reduces them in route order, so each rank reproduces the bits of a
// process that holds every expert.
class SlotLink {
    dist::Transport &transport_;
    pair::Lockstep rounds_;
    Slice mine_;
    unsigned experts_, top_;
    std::size_t width_;
    std::vector<std::byte> tx_, rx_;
    std::uint32_t dirty_ = 0; // only slots written by this rank can need clearing
    std::uint64_t bytes_ = 0;

    static std::uint32_t seal(const SlotHeader &h) {
        return dist::frame_checksum({reinterpret_cast<const std::uint8_t *>(&h), offsetof(SlotHeader, checksum)});
    }

  public:
    SlotLink(dist::Transport &transport, unsigned rank, unsigned experts, unsigned top_k, std::size_t width)
        : transport_(transport), rounds_(rank), mine_(Slice::of(experts, rank)), experts_(experts), top_(top_k),
          width_(width), tx_(sizeof(SlotHeader) + top_k * width * sizeof(float)), rx_(tx_.size()) {
        if (rank > 1 || !experts || experts % 2 || !top_k || top_k > 32 || top_k > experts || !width)
            throw std::invalid_argument("expert slot link geometry");
    }
    [[nodiscard]] Slice slice() const noexcept { return mine_; }
    [[nodiscard]] std::uint64_t rounds() const noexcept { return rounds_.round(); }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }

    void join(std::span<const unsigned> ids, std::span<float> slots) {
        if (ids.size() != top_ || slots.size() != top_ * width_)
            throw std::invalid_argument("expert slot join shape");
        SlotHeader mine;
        const auto lockstep = rounds_.header();
        mine.rank = lockstep.rank;
        mine.round = lockstep.round;
        mine.ack_round = lockstep.ack_round;
        mine.routes = dist::frame_checksum(
            {reinterpret_cast<const std::uint8_t *>(ids.data()), ids.size_bytes()});
        auto *payload = tx_.data() + sizeof(SlotHeader);
        const std::size_t slot_bytes = width_ * sizeof(float);
        for (unsigned i = 0; i < top_; ++i) {
            if (ids[i] >= experts_)
                throw std::out_of_range("expert slot join id");
            if (mine_.owns(ids[i])) mine.owned |= 1U << i;
        }
        // Validate the entire route before modifying the persistent frame.
        // Never forward unowned device scratch, even after an ownership flip.
        for (unsigned i = 0; i < top_; ++i) {
            if (mine.owned & (1U << i))
                std::memcpy(payload + i * slot_bytes, slots.data() + i * width_, slot_bytes);
            else if (dirty_ & (1U << i))
                std::memset(payload + i * slot_bytes, 0, slot_bytes);
        }
        dirty_ = mine.owned;
        // Both ranks use the same delivery contract. USB4 already verifies
        // each piece before returning it; the receiver skips this CRC too.
        const bool verified = transport_.verifies_delivery();
        if (!verified) mine.payload = dist::crc32c(std::span(tx_).subspan(sizeof(SlotHeader)));
        mine.checksum = seal(mine);
        std::memcpy(tx_.data(), &mine, sizeof(mine));
        transport_.exchange(tx_, rx_);
        bytes_ += tx_.size() + rx_.size();

        SlotHeader peer;
        std::memcpy(&peer, rx_.data(), sizeof(peer));
        if (peer.magic != SlotHeader::kMagic || peer.checksum != seal(peer))
            throw pair::ProtocolError("expert slots: damaged frame header");
        const pair::LockstepHeader theirs_round{peer.round, peer.ack_round, peer.rank};
        rounds_.check(theirs_round);
        if (peer.routes != mine.routes)
            throw pair::ProtocolError("expert slots: the ranks routed different experts in round " +
                                      std::to_string(mine.round));
        const std::uint32_t all = top_ == 32 ? ~0U : (1U << top_) - 1U;
        if ((peer.owned ^ mine.owned) != all)
            throw pair::ProtocolError("expert slots: the ranks disagree on expert ownership");
        if (!verified &&
            peer.payload != dist::crc32c(std::span<const std::byte>(rx_).subspan(sizeof(SlotHeader))))
            throw pair::ProtocolError("expert slots: damaged payload");
        rounds_.accept(theirs_round);
        const auto *theirs = rx_.data() + sizeof(SlotHeader);
        for (unsigned i = 0; i < top_; ++i)
            if (!(mine.owned >> i & 1U))
                std::memcpy(slots.data() + i * width_, theirs + i * slot_bytes, slot_bytes);
    }
};

} // namespace strix::exec::ep_rows
