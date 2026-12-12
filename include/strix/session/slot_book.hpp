#pragma once
// Backend-neutral bookkeeping of a multi-slot forward (one batch = groups; a group is `rows` consecutive rows of ONE
// slot: 1 = a decode lane, more = a verify / prefill window). Owns what every engine's slot path repeats on the host:
// the slot count, each slot's committed length, the batch's validation (slot range, one group per slot, row budget,
// capacity), the row offset and first position of every group, the pending window and its per-group commit
// (accept[g] rows). A batch may commit a leading prefix of its groups at once (prompt rows, finish_eager) and keep the
// rest as the pending window. The engine keeps its device state (per-slot KV, recurrent state) and kernels; it asks
// the book where each group's rows and positions are and tells it what was committed.
// Home: shared (session).

#include "strix/session/slot_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::session {

// Already ordered rows of a draft round, one contiguous interval per slot.
// Unlike a target window, catch-up rows may be split within a slot. Preserve
// their order and bound both the physical workspace and each slot's row list.
template <class Row, class Run>
void for_each_slot_row_pass(std::span<const Row> rows, std::uint32_t max_rows, std::uint32_t max_window, Run&& run) {
    if (!max_rows || !max_window) throw std::invalid_argument("slot pass: empty row budget");
    while (!rows.empty()) {
        std::size_t n = 1U;
        std::uint32_t consecutive = 1U;
        while (n < rows.size() && n < max_rows) {
            if (rows[n].slot != rows[n - 1U].slot) consecutive = 0U;
            if (consecutive == max_window) break;
            ++consecutive;
            ++n;
        }
        run(rows.first(n));
        rows = rows.subspan(n);
    }
}

class SlotBook {
public:
    struct Group {
        std::uint32_t slot = 0, rows = 0, row0 = 0, pos0 = 0;
    };

    void configure(std::uint32_t slots, std::uint32_t max_positions, std::uint32_t max_rows) {
        if (slots == 0 || max_rows == 0) throw std::invalid_argument("slot book: slots and rows must be >= 1");
        if (!len_.empty()) throw std::logic_error("slot book: already configured");
        len_.assign(slots, 0U);
        cap_ = max_positions;
        max_rows_ = max_rows;
        plan_.reserve(slots);
        next_.reserve(slots);
        pending_.reserve(slots);
    }
    [[nodiscard]] bool configured() const { return !len_.empty(); }
    [[nodiscard]] std::uint32_t slots() const { return static_cast<std::uint32_t>(len_.size()); }
    [[nodiscard]] std::uint32_t max_rows() const { return max_rows_; }
    [[nodiscard]] std::uint32_t committed(std::uint32_t slot) const { return len_.at(check(slot)); }
    // Length 0; a pending window holding the slot is dropped (the engine restores its staged state first).
    void reset(std::uint32_t slot) {
        len_.at(check(slot)) = 0U;
        for (const auto& g : pending_)
            if (g.slot == slot) { pending_.clear(); break; }
    }
    void set_committed(std::uint32_t slot, std::uint32_t len) { len_.at(check(slot)) = len; }

    // Validates a batch and lays it out (rows in group order). Throws before any device work. `row_limit` overrides
    // max_rows for one call (0 = max_rows), e.g. a lone prefill group that may run a wider window.
    // A nonzero group_limit bounds each sequence independently of the aggregate row budget.
    const std::vector<Group>& plan(std::span<const SlotRows> groups, std::uint32_t row_limit = 0,
                                   std::uint32_t group_limit = 0) {
        const std::uint32_t limit = row_limit ? row_limit : max_rows_;
        if (len_.empty()) throw std::logic_error("slot book: configure first");
        if (groups.empty()) throw std::invalid_argument("slot book: empty batch");
        seen_.assign(len_.size(), 0);
        next_.clear();
        std::uint32_t rows = 0;
        for (const auto& group : groups) {
            const auto s = check(group.slot);
            if (seen_[s]) throw std::invalid_argument("slot book: a slot may appear once per batch");
            seen_[s] = 1;
            if (group.rows == 0 || group.rows > limit - rows) throw std::invalid_argument("slot book: rows exceed the batch");
            if (group_limit && group.rows > group_limit) throw std::invalid_argument("slot book: rows exceed the slot window");
            if (std::uint64_t(len_[s]) + group.rows > cap_) throw std::length_error("slot book: slot capacity exceeded");
            next_.push_back({s, group.rows, rows, len_[s]});
            rows += group.rows;
        }
        plan_.swap(next_);
        rows_ = rows;
        return plan_;
    }
    const std::vector<Group>& plan(const SlotRows* groups, std::uint32_t n, std::uint32_t row_limit = 0) {
        return plan(std::span<const SlotRows>(groups, n), row_limit);
    }
    [[nodiscard]] std::uint32_t planned_rows() const { return rows_; }
    [[nodiscard]] const std::vector<Group>& planned() const { return plan_; }

    // After the planned batch ran: the first `eager` groups are committed whole, the rest is the pending window
    // (an earlier pending window is replaced). finish(true) commits every group, finish(false) none.
    void finish_eager(std::size_t eager) {
        if (eager > plan_.size()) throw std::invalid_argument("slot book: eager groups exceed the batch");
        for (std::size_t i = 0; i < eager; ++i) len_[plan_[i].slot] += plan_[i].rows;
        pending_.assign(plan_.begin() + static_cast<std::ptrdiff_t>(eager), plan_.end());
    }
    void finish(bool auto_commit) { finish_eager(auto_commit ? plan_.size() : 0U); }

    [[nodiscard]] const std::vector<Group>& pending() const { return pending_; }
    // Validates accept[g] (0..rows of pending group g); commit() advances the lengths and clears the window.
    void check_accept(std::span<const std::uint32_t> accept) const {
        if (pending_.empty()) throw std::logic_error("slot book: no pending window");
        if (accept.size() != pending_.size()) throw std::invalid_argument("slot book: accept does not match the window");
        for (std::size_t i = 0; i < pending_.size(); ++i)
            if (accept[i] > pending_[i].rows) throw std::invalid_argument("slot book: accept exceeds the window");
    }
    void check_accept(const std::uint32_t* accept) const { check_accept(std::span(accept, pending_.size())); }
    void commit(std::span<const std::uint32_t> accept) {
        check_accept(accept);
        for (std::size_t i = 0; i < pending_.size(); ++i) len_[pending_[i].slot] += accept[i];
        pending_.clear();
    }
    void commit(const std::uint32_t* accept) { commit(std::span(accept, pending_.size())); }
    void discard() { pending_.clear(); }

private:
    [[nodiscard]] std::uint32_t check(std::uint32_t slot) const {
        if (slot >= len_.size()) throw std::out_of_range("slot book: slot out of range");
        return slot;
    }
    std::vector<std::uint32_t> len_;
    std::vector<Group> plan_, next_, pending_;
    std::vector<char> seen_;
    std::uint32_t cap_ = 0, max_rows_ = 0, rows_ = 0;
};

}  // namespace strix::session
