#pragma once
// Which positions of the committed post-mix tap plane (src/spec/dflash/post_mix_target.hpp) hold all their taps
// (shared, host). A target computes rows ahead of its committed frontier: a verify window computes 1 + candidates
// rows and commits only the accepted prefix, a tiled prompt block computes every tapped layer of T rows before the
// next layer. The ledger records, per position at or after the committed frontier, which tapped layers have been
// stored; commit_through(end) publishes [committed, end) when each of those positions holds all its taps and drops
// every position after `end` (rows the target computed and did not commit: their next computation stores them again).
//
// Sequence rules:
//   - a tap of a position below the committed frontier rewinds the frontier to it (the plane keeps the positions
//     before it: the target resumed its own sequence there);
//   - a tap of position 0 that the ledger already holds, or any tap of position 0 after a commit, starts a new sequence
//     (restart() is reported: the caller clears its failure word) and reopens a closed ledger;
//   - a position at or past the capacity, a commit over a position that misses a tap, and a commit behind the
//     frontier close the ledger until the next sequence. closed() names the reason; a closed ledger stores nothing.
//
// Windowed plane (commit_through(end, window), serves(anchor, window)): a drafter with a sliding context of `window`
// rows reads only the positions [anchor - window, anchor) of the plane, so a target need not tap every row it
// commits: a tiled prompt block taps its last rows (prefill_tap_rows), a restored prefix taps none. The ledger
// then keeps base(): the lowest position such that every position of [base, committed) holds all its taps. A
// committed position without its taps does not close a windowed ledger; it raises the base, and the plane serves an
// anchor again once the held rows cover its window (serves()). A windowed commit behind the frontier (the target
// resumed its sequence at a restored position without computing a row) rewinds like a tap below the frontier: the
// plane keeps the positions before it. Position 0 keeps its meaning as the sequence start, so a block that begins at
// position 0 always taps that row. A bounded plane retires rows at write time, even when the target subsequently
// rejects those writes. Logical positions never wrap. Only the tap storage and its pending layer masks do.
// Home: shared (strix::spec::dflash).
#include "strix/attn/cache_rows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::spec::dflash {

// Keep a whole *preceding* window plus one full speculative write, including a rejected tail. An unbounded
// attention span, a non-saving layout or an unrepresentable power of two keeps the flat allocation (ring == 0).
[[nodiscard]] constexpr unsigned post_mix_tap_ring(unsigned capacity, unsigned window, unsigned write_rows) noexcept {
    const auto need = std::uint64_t{window} + write_rows;
    if (window == 0U || write_rows == 0U || need >= capacity || need > (1U << 31U)) return 0U;
    const auto slots = attn::cache_rows::window_ring(window, write_rows + 1U);
    return slots < capacity ? slots : 0U;
}

class PostMixTapLedger {
public:
    enum class Capture : std::uint8_t {
        ignore,   // closed or already overwritten: store nothing
        store,    // store the tap
        restart,  // first write of a restarted sequence: clear the failure word, then store the tap
    };

    PostMixTapLedger(unsigned taps, std::uint64_t capacity, unsigned ring = 0U)
        : taps_(taps), capacity_(capacity), ring_(ring) {
        if (taps == 0U || taps > 32U || capacity == 0U)
            throw std::invalid_argument("post-mix tap ledger: 1 to 32 taps and a nonzero capacity");
        all_ = taps == 32U ? ~0U : (1U << taps) - 1U;
        if (ring_ != 0U && (!attn::cache_rows::is_pow2(ring_) || ring_ > capacity))
            throw std::invalid_argument("post-mix tap ledger: invalid ring capacity");
        pending_.resize(ring_);
    }

    // A served request can start at a restored prefix with no tap at position zero. It must not inherit the
    // preceding request's rows, even when the two logical frontiers coincide. Clear the device word on first use.
    void begin_sequence() noexcept {
        rewind_to(0U);
        closed_.clear();
        clear_on_store_ = true;
    }

    // Before the tap of column block `index` at `position` is stored.
    [[nodiscard]] Capture capture(unsigned index, std::uint64_t position) {
        if (index >= taps_) throw std::invalid_argument("post-mix tap ledger: the tap index is outside the plane");
        const auto bit = 1U << index;
        if (position == 0U && (committed_ != 0U || (first_taps_ & bit) != 0U || !closed_.empty())) {
            begin_sequence();
        } else if (!closed_.empty()) {
            return Capture::ignore;
        } else if (position < committed_) {
            rewind_to(position);
        }
        if (position >= capacity_) {
            close("the tap plane capacity is exhausted");
            return Capture::ignore;
        }
        if (position == 0U) first_taps_ |= bit;  // still a sequence marker after slot zero wraps
        if (position >= pending_end_) {
            const auto prior = pending_end_;
            pending_end_ = position + 1U;
            if (ring_ == 0U) {
                pending_.resize(static_cast<std::size_t>(pending_end_ - committed_), 0U);
            } else {
                // Layer-major prompts can jump from row zero straight to the last window. Clear new masks only,
                // bounded by the physical ring, never by the gap. A later layer cannot resurrect a retired row.
                const auto floor = overwrite_floor();
                base_ = std::max(base_, std::min(committed_, floor));
                for (auto p = std::max(prior, floor); p < pending_end_; ++p) pending_[index_of(p)] = 0U;
            }
        }
        if (position < pending_floor()) return Capture::ignore;
        pending_[index_of(position)] |= bit;
        if (!clear_on_store_) return Capture::store;
        clear_on_store_ = false;
        return Capture::restart;
    }

    struct Stores {
        std::uint32_t skip = 0U;  // already retired leading rows
        bool restart = false;
    };

    // Consecutive rows of one layer. The only possible hole is a retired prefix: writes advance by one and the
    // full run fits in distinct slots. Reject invalid launch bounds before changing the pending masks.
    [[nodiscard]] Stores capture_rows(unsigned index, std::uint64_t first, std::uint32_t count) {
        if (!count || (ring_ && count > ring_) || first >= capacity_ || count > capacity_ - first)
            throw std::invalid_argument("post-mix tap ledger: invalid capture run");
        Stores result;
        for (std::uint32_t i = 0U; i < count; ++i) {
            const auto action = capture(index, first + i);
            if (action == Capture::ignore) ++result.skip;
            if (action == Capture::restart) result.restart = true;
        }
        return result;
    }

    // The target committed every position below `end`. False when the ledger is (or becomes) closed.
    bool commit_through(std::uint64_t end) {
        if (!closed_.empty()) return false;
        if (end < committed_) {
            close("the committed frontier moved behind the tap plane");
            return false;
        }
        if (ring_ != 0U) {
            close("a bounded tap plane needs a sliding window");
            return false;
        }
        for (auto i = committed_; i < end; ++i)
            if (!complete(i)) {
                close(i < pending_end_ && pending_[index_of(i)] != 0U ? "a committed position misses a tapped layer"
                                                                      : "a committed position has no taps");
                return false;
            }
        finish(end);
        return true;
    }
    // The windowed commit: every position below `end` is committed, whether or not it was tapped. The positions of
    // [committed, end) that end the range and hold all their taps join the held rows; an untapped or partly tapped
    // position before them raises base() past it. `window` 0 (a drafter that reads the whole context) is the strict
    // commit above. False only when the ledger is (or becomes) closed.
    bool commit_through(std::uint64_t end, std::uint64_t window) {
        if (window == 0U) return commit_through(end);
        if (!closed_.empty()) return false;
        if (end > capacity_ || (ring_ != 0U && window > ring_)) {
            close("the committed window exceeds the tap plane capacity");
            return false;
        }
        if (end < committed_) {
            // The target resumed its own sequence at `end` (a restored prefix): the rows below it stay held.
            rewind_to(end);
            return true;
        }
        auto held = end;
        while (held > committed_ && complete(held - 1U)) --held;
        if (held != committed_) {
            base_ = held;
            ++generation_;  // rows a reader may have taken as held are not
        }
        finish(end);
        return true;
    }
    // A draft anchored at `anchor` reads the plane rows [anchor - window, anchor) (window 0: every row below the
    // anchor): the plane serves it when it is committed exactly to the anchor and holds those rows.
    [[nodiscard]] bool serves(std::uint64_t anchor, std::uint64_t window) const noexcept {
        return closed_.empty() && committed_ == anchor && base_ <= window_floor(anchor, window);
    }
    [[nodiscard]] static constexpr std::uint64_t window_floor(std::uint64_t anchor, std::uint64_t window) noexcept {
        return window != 0U && anchor > window ? anchor - window : 0U;
    }

    // One position, in order (the serial route's per-row commit).
    bool commit(std::uint64_t position) {
        if (!closed_.empty()) return false;
        if (position != committed_) {
            close("a committed position has no taps");
            return false;
        }
        return commit_through(position + 1U);
    }

    void close(const char* reason) {
        if (closed_.empty()) closed_ = reason;
        finish(committed_);
    }

    [[nodiscard]] std::uint64_t committed() const noexcept { return committed_; }
    [[nodiscard]] bool awaiting_store() const noexcept { return clear_on_store_; }
    // The lowest position such that every position of [base, committed) holds all its taps.
    [[nodiscard]] std::uint64_t base() const noexcept { return base_; }
    // Changes whenever a committed row of the plane may have been replaced or dropped: a new sequence, a frontier
    // that rewound, a commit that raised the base. A reader that projected rows of the plane keeps them while the
    // generation it read them under still holds. Ordinary ring rotation retires only older rows and does not
    // invalidate projections of the current window.
    [[nodiscard]] std::uint64_t generation() const noexcept { return generation_; }
    [[nodiscard]] std::uint64_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] const std::string& closed() const noexcept { return closed_; }
    // Positions after the frontier that hold at least one tap (diagnostics and tests).
    [[nodiscard]] std::size_t pending_rows() const noexcept {
        return static_cast<std::size_t>(pending_end_ - pending_floor());
    }
    [[nodiscard]] bool complete(std::uint64_t position) const noexcept {
        return position >= pending_floor() && position < pending_end_ && pending_[index_of(position)] == all_;
    }

private:
    [[nodiscard]] std::uint64_t overwrite_floor() const noexcept {
        return ring_ && pending_end_ > ring_ ? pending_end_ - ring_ : 0U;
    }
    [[nodiscard]] std::uint64_t pending_floor() const noexcept {
        return std::max(committed_, overwrite_floor());
    }
    [[nodiscard]] std::size_t index_of(std::uint64_t position) const noexcept {
        return static_cast<std::size_t>(ring_ ? position & (ring_ - 1U) : position - committed_);
    }
    void finish(std::uint64_t end) noexcept {
        committed_ = pending_end_ = end;
        first_taps_ = 0U;
        if (!ring_) pending_.clear();
    }
    void rewind_to(std::uint64_t end) noexcept {
        finish(end);
        base_ = std::min(base_, end);
        ++generation_;
    }

    unsigned taps_;
    std::uint64_t capacity_;
    unsigned ring_;
    std::uint32_t all_ = 0U, first_taps_ = 0U;
    std::uint64_t committed_ = 0U, base_ = 0U, generation_ = 0U, pending_end_ = 0U;
    bool clear_on_store_ = false;
    std::vector<std::uint32_t> pending_;  // valid only for [pending_floor(), pending_end_)
    std::string closed_;
};

// The rows of one computed block a windowed plane needs: a block of `rows` rows whose row 0 sits at `first_position`
// taps its rows from the returned index on (its last `keep` rows; every row when it has no more), and row 0 as well
// when the block starts the sequence (position 0, PostMixTapLedger's restart). `keep` 0: every row.
// The union over consecutive blocks holds the last `keep` rows before any block end, so a prompt of any length leaves
// the plane serving the anchors after it. When the request supplies a known floor, skip even the row-context
// lookups below it. A tiled prompt has contiguous logical positions, independent of the physical pitch.
struct PrefillTapRows {
    std::uint32_t first = 0U;   // rows [first, rows) are tapped
    bool sequence_start = false;  // row 0 is tapped too (first != 0 and the block starts at position 0)
};
[[nodiscard]] constexpr PrefillTapRows prefill_tap_rows(std::uint64_t first_position, std::uint32_t rows,
                                                        std::uint64_t keep, std::uint64_t floor = 0U) noexcept {
    PrefillTapRows out;
    out.first = keep != 0U && rows > keep ? static_cast<std::uint32_t>(rows - keep) : 0U;
    if (keep && floor > first_position)
        out.first = std::max(out.first, static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, floor - first_position)));
    out.sequence_start = out.first != 0U && first_position == 0U;
    return out;
}

// Stream order of the plane's producers before a drafter read, and whether its failure word must be read again.
// Taps arrive on the target's producer streams; the drafter reads the plane on its own stream. note() records a
// producer that enqueued a tap (or a failure-word clear); order() hands each producer noted since the last order() to
// `wait` once (the caller makes its stream wait for the producer's queued work: a device-side event wait, no host
// stall) and forgets them. A producer that is the reader's own stream is never handed out (stream order holds).
// stale() is true while a tap stored since the last read of the failure word may have changed it; read() marks the
// word read. A word read clean stays clean until the next tap, so a commit that stored nothing needs no readback.
// Home: shared (strix::spec::dflash), host.
template <class Stream>
class PostMixProducerFence {
public:
    explicit PostMixProducerFence(Stream reader) : reader_(reader), writer_(reader) {}

    // All producers share the failure word, including its initial clear on the reader and any sequence
    // restart. Ring slots can also alias before a read. Order writers only on a stream change.
    template <class Wait>
    void order_writer(Stream producer, Wait&& wait) {
        if (writer_ == producer) return;
        wait(writer_);
        writer_ = producer;
    }

    void note(Stream producer) {
        stale_ = true;
        if (producer == reader_) return;
        for (const auto& known : producers_)
            if (known == producer) return;
        producers_.push_back(producer);
    }
    template <class Wait>
    void order(Wait&& wait) {
        for (const auto& producer : producers_) wait(producer);
        producers_.clear();
    }
    [[nodiscard]] bool stale() const noexcept { return stale_; }
    void read() noexcept { stale_ = false; }
    [[nodiscard]] std::size_t pending() const noexcept { return producers_.size(); }

private:
    Stream reader_, writer_;
    std::vector<Stream> producers_;
    bool stale_ = true;  // the word is unread at construction
};

}  // namespace strix::spec::dflash
