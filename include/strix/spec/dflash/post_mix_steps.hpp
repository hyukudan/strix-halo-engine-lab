#pragma once
// Shared host-side selection for serial rows, verify windows and tiled prefill. The binding supplies the
// mapping from its step and layer to a tap, plus the borrowed row descriptor and the target's row store.
#include "strix/spec/dflash/post_mix_ledger.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::spec::dflash {

// The taps of rows a known-row owner computes (a verify window, a tiled prompt block), shared by both arms. A row
// context that does not have the tapped form is never thrown into the target's execution: the taps stop, the plane
// then misses committed positions, and the drafter waits (its rounds or cycles are the target's own) until the held
// rows cover its context again.
//
// Store: const char* store(std::uint32_t capture_layer, const Context& row), which copies the
// row's first write into the plane; nullptr on success, otherwise the reason the taps stop. It must not throw.
// An optional finish_step() flushes runs before returning control to a producer that can immediately reuse its
// memory. A short cohort, invalid row or exception still ends the step.
template <class Site, class Context, class Store>
class PostMixStepTaps {
public:
    using RowContext = std::function<Context(std::uint32_t)>;

    // capacity: positions of the plane. keep: plane rows before an anchor a draft reads (0: every row).
    PostMixStepTaps(const Site& site, Store store, std::uint64_t capacity, std::uint64_t keep)
        : site_(site), store_(std::move(store)), capacity_(capacity), keep_(keep) {}

    // A prompt of known length: rows below its last `keep` rows (other than the sequence start) are never read by a
    // draft of the request.
    void set_floor(std::uint64_t prompt_rows) noexcept {
        floor_ = keep_ != 0U && prompt_rows > keep_ ? prompt_rows - keep_ : 0U;
    }

    // The target may be a persistent server. Recompute the floor even when the new prompt is shorter.
    void begin_prompt(std::uint64_t prompt_rows) noexcept {
        set_floor(prompt_rows);
        clip_blocks_ = true;
    }

    // One computed row of a tapped step.
    void tap(const Context& c) noexcept {
        const auto before = rows_;
        tap_one(c);
        finish_step(before);
    }
    // Every row of a verify window's tapped step.
    void window(const RowContext& row, std::uint32_t rows) noexcept {
        const auto before = rows_;
        for (std::uint32_t r = 0U; r < rows; ++r)
            if (!tap_row(row, r)) break;
        finish_step(before);
    }
    // A tiled prompt block's tapped step: the rows a later anchor's context can reach (the block's last `keep` rows,
    // and row 0 of a block that starts the sequence, first: it restarts the plane).
    void block(const RowContext& row, std::uint32_t rows) noexcept {
        if (!broken_.empty() || rows == 0U) return;
        Context first;
        if (!context(row, 0U, first) || !tapped(first)) return;
        const auto before = rows_;
        const auto plan = prefill_tap_rows(first.position, rows, keep_, clip_blocks_ ? floor_ : 0U);
        if (plan.first == 0U || plan.sequence_start) tap_one(first);
        for (std::uint32_t r = std::max(plan.first, 1U); r < rows; ++r)
            if (!tap_row(row, r)) break;
        finish_step(before);
    }

    // Empty: every row had the tapped form.
    [[nodiscard]] const std::string& stopped() const noexcept { return broken_; }
    // Rows stored so far (one per tapped layer and position).
    [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }

private:
    void finish_step(std::uint64_t before) noexcept {
        if constexpr (requires { store_.finish_step(); }) {
            if (before == rows_) return;
            try {
                if (const char* reason = store_.finish_step()) stop(reason);
            } catch (const std::exception&) {
                stop("a tap flush failed");
            }
        }
    }

    void tap_one(const Context& c) noexcept {
        if (!broken_.empty()) return;
        try {
            const auto layer = site_.capture_layer(c);
            if (!layer) return;
            if (c.position >= capacity_) return;                  // past the context: never committed
            if (c.position < floor_ && c.position != 0U) return;  // below every context this request drafts from
            if (!site_.writes_tap_row(c)) return stop("a tap-carrying step does not write one row of the tapped form");
            if (const char* reason = store_(*layer, c)) return stop(reason);
            ++rows_;
        } catch (const std::exception&) {
            stop("a tap copy failed");
        }
    }

    [[nodiscard]] bool tapped(const Context& c) const noexcept {
        try {
            return site_.capture_layer(c).has_value();
        } catch (const std::exception&) {
            return false;
        }
    }
    void stop(const char* reason) noexcept {
        try {
            if (broken_.empty()) broken_ = reason;
        } catch (const std::exception&) {
        }
    }
    // False: the row has no context (past the rows of this session: a cohort member) or the context is unreadable.
    [[nodiscard]] bool context(const RowContext& row, std::uint32_t r, Context& out) noexcept {
        try {
            out = row(r);
            return true;
        } catch (const std::invalid_argument&) {
            return false;
        } catch (const std::exception&) {
            stop("a window row context is unreadable");
            return false;
        }
    }
    // False: the step has no further tapped row.
    [[nodiscard]] bool tap_row(const RowContext& row, std::uint32_t r) noexcept {
        if (!broken_.empty()) return false;
        Context c;
        if (!context(row, r, c) || !tapped(c)) return false;  // one step per call: an untapped step has no tapped row
        tap_one(c);
        return true;
    }

    const Site& site_;
    Store store_;
    std::uint64_t capacity_;
    std::uint64_t keep_;
    std::uint64_t floor_ = 0U;
    bool clip_blocks_ = false;
    std::uint64_t rows_ = 0U;
    std::string broken_;
};

}  // namespace strix::spec::dflash
