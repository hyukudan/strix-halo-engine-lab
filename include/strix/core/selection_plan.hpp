#pragma once

// SelectionPlan: pure-CPU, visit-level sparse/indexed attention selection plan for looped models (e.g. GLM-5.4).
//
// In looped sparse/indexed attention models, a subset of physical layers run a full token-selection indexer ("full"
// anchor layers) while intermediate layers ("shared" layers) reuse the selected token indices from the most recent
// preceding anchor in the same segment. Across loop cycles (core pass p > 0), core layers never re-run the indexer:
// every pass > 0 visit reuses the exact owner visit of the same physical layer from pass 0. Coda layers begin a fresh
// anchor segment and never inherit selections from a looped pass.
//
// Header-only and host-only: no HIP/CUDA types.

#include "strix/core/loop_plan.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::core {

class SelectionPlan {
public:
    // Build a SelectionPlan for `plan` given per-physical-layer anchor flags `is_full_anchor`.
    // Throws `std::invalid_argument` if `plan` is invalid, `is_full_anchor.size() != plan.layers`,
    // layer 0 is not a full anchor, or (when looped) the core entry `plan.first` or coda entry
    // `plan.end` (when `plan.end < plan.layers`) is not a full anchor.
    [[nodiscard]] static SelectionPlan build(const LoopPlan& plan, std::span<const bool> is_full_anchor) {
        if (!plan.valid()) {
            throw std::invalid_argument("SelectionPlan::build: invalid LoopPlan");
        }
        if (is_full_anchor.size() != plan.layers) {
            throw std::invalid_argument("SelectionPlan::build: is_full_anchor size must match plan.layers");
        }
        if (!is_full_anchor[0]) {
            throw std::invalid_argument("SelectionPlan::build: physical layer 0 must be a full anchor");
        }
        if (plan.looped()) {
            if (!is_full_anchor[plan.first]) {
                throw std::invalid_argument("SelectionPlan::build: loop core entry layer must be a full anchor");
            }
            if (plan.end < plan.layers && !is_full_anchor[plan.end]) {
                throw std::invalid_argument("SelectionPlan::build: loop coda entry layer must be a full anchor");
            }
        }

        const unsigned total_visits = plan.visits();
        SelectionPlan result;
        result.owner_visit_.resize(total_visits);
        result.reuse_counts_.assign(total_visits, 0U);

        unsigned last_full_ordinal = 0U;
        for (unsigned ordinal = 0U; ordinal < total_visits; ++ordinal) {
            const LayerVisit v = plan.visit(ordinal);
            unsigned owner_ordinal = 0U;
            if (v.pass > 0U) {
                // Core pass p > 0 never runs a full indexer; reuse the owner of (physical_layer, pass 0).
                // For any core layer l in [plan.first, plan.end), its pass-0 visit ordinal is l.
                const unsigned pass0_ordinal = v.physical_layer;
                owner_ordinal = result.owner_visit_[pass0_ordinal];
            } else if (is_full_anchor[v.physical_layer]) {
                owner_ordinal = ordinal;
                last_full_ordinal = ordinal;
                ++result.anchor_count_;
            } else {
                owner_ordinal = last_full_ordinal;
            }
            result.owner_visit_[ordinal] = owner_ordinal;
            ++result.reuse_counts_[owner_ordinal];
        }

        return result;
    }

    // Visit ordinal that computes and owns the indexer selection used by visit `ordinal`.
    [[nodiscard]] unsigned owner(unsigned ordinal) const {
        if (ordinal >= owner_visit_.size()) {
            throw std::out_of_range("SelectionPlan::owner: invalid visit ordinal");
        }
        return owner_visit_[ordinal];
    }

    // True iff visit `ordinal` executes the indexer itself (owns its own selection).
    [[nodiscard]] bool computes_indexer(unsigned ordinal) const {
        return owner(ordinal) == ordinal;
    }

    // Total number of visits that run the indexer across the full schedule.
    [[nodiscard]] unsigned anchor_count() const noexcept {
        return anchor_count_;
    }

    // Total number of visits in the schedule.
    [[nodiscard]] unsigned visits() const noexcept {
        return static_cast<unsigned>(owner_visit_.size());
    }

    // Number of visits (including itself) that consume the selection owned by `anchor_ordinal`.
    // Returns 0 if `anchor_ordinal` is not an anchor visit.
    [[nodiscard]] unsigned reuse_group_size(unsigned anchor_ordinal) const {
        if (anchor_ordinal >= reuse_counts_.size()) {
            throw std::out_of_range("SelectionPlan::reuse_group_size: invalid visit ordinal");
        }
        return reuse_counts_[anchor_ordinal];
    }

    [[nodiscard]] const std::vector<unsigned>& owner_visits() const noexcept {
        return owner_visit_;
    }

private:
    std::vector<unsigned> owner_visit_;
    std::vector<unsigned> reuse_counts_;
    unsigned anchor_count_ = 0U;
};

// Fast-path identity top-k index filler for short sequences.
// When `seq_len <= topk`, writes exact identity indices `0, 1, ..., seq_len - 1` into `out`
// without running indexer scoring and returns `seq_len`.
// When `seq_len > topk`, writes nothing and returns `0` to signal that normal indexer scoring is needed.
[[nodiscard]] constexpr std::uint32_t fill_identity_topk(
    std::uint32_t seq_len,
    std::uint32_t topk,
    std::span<std::uint32_t> out) {
    if (seq_len > topk) {
        return 0U;
    }
    if (out.size() < seq_len) {
        throw std::invalid_argument("fill_identity_topk: output buffer smaller than seq_len");
    }
    for (std::uint32_t i = 0U; i < seq_len; ++i) {
        out[i] = i;
    }
    return seq_len;
}

}  // namespace strix::core
