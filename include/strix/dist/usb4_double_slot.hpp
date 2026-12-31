#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strix::dist {

// Single host owner per channel. Keep the contiguous scratch allocation alive
// and exclusive through drain. The caller observes transport/stream events and
// reports them in order on each stage. No transition waits for another stage.
// Piece numbers start at zero. Fence N certifies completion through piece N-1.
class Usb4DoubleSlot {
public:
    using Sequence = std::uint64_t;
    struct Piece {
        Sequence sequence;
        unsigned slot;
        std::byte* tx;
        std::byte* rx;
        std::size_t bytes;
    };

    Usb4DoubleSlot(std::byte* scratch, std::size_t scratch_bytes, std::size_t capacity,
                   bool single_flight = false)
        : scratch_(scratch), capacity_(capacity), depth_(single_flight ? 1U : 2U) {
        if (!scratch || !capacity || capacity > scratch_bytes / (2U * depth_))
            throw std::invalid_argument("USB4: insufficient slot storage");
    }

    Usb4DoubleSlot(const Usb4DoubleSlot&) = delete;
    Usb4DoubleSlot& operator=(const Usb4DoubleSlot&) = delete;

    [[nodiscard]] bool can_pack() const noexcept {
        return reserved_ - completed_ < depth_ && reserved_ != (std::numeric_limits<Sequence>::max)();
    }
    [[nodiscard]] Sequence completed() const noexcept { return completed_; }
    [[nodiscard]] bool drained() const noexcept { return reserved_ == completed_; }

    [[nodiscard]] Piece begin_pack(Sequence sequence, std::size_t bytes) {
        if (sequence != reserved_ || !can_pack())
            throw std::logic_error("USB4: unexpected sequence or slot still owned");
        if (!bytes || bytes > capacity_) throw std::invalid_argument("USB4: invalid piece size");
        const auto slot = static_cast<unsigned>(sequence % depth_);
        sizes_[slot] = bytes;
        ++reserved_;
        return piece(sequence, slot);
    }

    // Pack event observed and exchange submitted.
    void sent(const Piece& p) { advance(p, sent_, reserved_); }

    // TX and RX finished, peer sequence verified, sum submitted.
    void begin_sum(const Piece& p, Sequence peer_sequence) {
        if (peer_sequence != p.sequence) throw std::logic_error("USB4: peer sequence mismatch");
        advance(p, summing_, sent_);
    }

    // Only the matching sum event can release scratch for another pack.
    void complete(const Piece& p, Sequence fence) {
        if (!fence || fence - 1 != p.sequence) throw std::logic_error("USB4: wrong sum fence");
        advance(p, completed_, summing_);
    }

private:
    [[nodiscard]] Piece piece(Sequence sequence, unsigned slot) const noexcept {
        auto* tx = scratch_ + 2U * slot * capacity_;
        return {sequence, slot, tx, tx + capacity_, sizes_[slot]};
    }

    // Each cursor counts a contiguous prefix. The preceding cursor bounds
    // progress, so a failed check never consumes a piece or frees a slot.
    void advance(const Piece& p, Sequence& cursor, Sequence limit) {
        if (cursor >= limit || p.sequence != cursor)
            throw std::logic_error("USB4: premature, stale or out-of-order transition");
        const auto expected = piece(cursor, static_cast<unsigned>(cursor % depth_));
        if (p.slot != expected.slot || p.tx != expected.tx || p.rx != expected.rx || p.bytes != expected.bytes)
            throw std::logic_error("USB4: slot ownership mismatch");
        ++cursor;
    }

    std::byte* const scratch_;
    const std::size_t capacity_;
    const unsigned depth_;
    std::size_t sizes_[2]{};
    Sequence reserved_ = 0;
    Sequence sent_ = 0;
    Sequence summing_ = 0;
    Sequence completed_ = 0;
};

}  // namespace strix::dist
