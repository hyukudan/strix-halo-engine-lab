#pragma once
// Owner-local DSpark contexts of the cohort route.
//
// The shared cohort drafts a slot only on its owner rank (spec::pair_round::slot_drafter_rank), so a rank keeps a
// drafter context (stage rings, position, vocabulary) and kept-row staging only for the slots it owns. This binding
// maps a global slot to the rank's dense context index (spec::pair_round::owned_slot_index) and maintains that
// context from the target's taps; the shared cohort buys and verifies the rows. A slot another rank owns has no
// context here: addressing one is a logic error, never a silent allocation.
//
// Host-only template over the device drafter and its tap staging (ds41::dspark::DeviceDrafter / DeviceTapStaging on
// the device, fakes in the host test).
#include "strix/deepseek41/dspark/ds41_dspark_vocab.hpp"
#include "strix/spec/verify/pair_round.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::deepseek41::serve {

// The slots of one rank's drafter and their rank-local context index.
class OwnedDraftSlots {
public:
    OwnedDraftSlots(std::uint32_t slots, std::uint32_t ranks, std::uint32_t rank)
        : slots_(slots), ranks_(ranks), rank_(rank), count_(spec::pair_round::owned_slot_count(slots, ranks, rank)) {
        if (ranks == 0U || ranks > 2U || rank >= 2U) throw std::invalid_argument("cohort DSpark: one or two drafter ranks");
    }
    [[nodiscard]] std::uint32_t count() const noexcept { return count_; }
    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    [[nodiscard]] bool owns(std::uint32_t slot) const noexcept {
        return slot < slots_ && count_ != 0U && spec::pair_round::slot_drafter_rank(slot, ranks_) == rank_;
    }
    [[nodiscard]] std::uint32_t context(std::uint32_t slot) const {
        if (!owns(slot))
            throw std::logic_error("cohort DSpark: slot " + std::to_string(slot) + " has no drafter context on this rank");
        return spec::pair_round::owned_slot_index(slot, ranks_);
    }

private:
    std::uint32_t slots_, ranks_, rank_, count_;
};

// `Device` and `Taps` hold owned.count() contexts (the caller sizes them: Device::set_sequences, Taps' constructor).
template <class Device, class Taps>
class CohortDraftContexts {
public:
    CohortDraftContexts(Device& device, Taps& taps, const OwnedDraftSlots& owned, std::string vocabulary)
        : device_(device), taps_(taps), owned_(owned), vocabulary_(std::move(vocabulary)), vocab_at_(owned.count()) {
        if (owned_.count() == 0U) throw std::invalid_argument("cohort DSpark: this rank owns no slot");
    }

    [[nodiscard]] const OwnedDraftSlots& owned() const noexcept { return owned_; }
    [[nodiscard]] bool owns(std::uint32_t slot) const noexcept { return owned_.owns(slot); }
    [[nodiscard]] std::uint32_t context(std::uint32_t slot) const { return owned_.context(slot); }

    // A new request in `slot` (also a reused slot): its context restarts at the prompt's frontier with the prefill's
    // last tap rows. `rows`: streams, rows, first (DevicePrefill::DraftSeed).
    template <class Seed>
    void seed(std::uint32_t slot, std::span<const std::uint32_t> history, const Seed& rows, void* stream) {
        const auto at = context(slot);
        device_.select(at);
        device_.reset();
        device_.set_vocabulary(::strix::ds41::dspark::choose_vocabulary(vocabulary_, history).vocabulary);
        vocab_at_[at] = 0U;
        taps_.reset(at);
        const auto keep = std::min<std::uint32_t>(rows.rows, Taps::capacity);
        if (keep != 0U && std::uint64_t{rows.first} + rows.rows != history.size())
            throw std::logic_error("cohort DSpark: prefill tap positions do not reach the slot frontier");
        device_.skip_to(history.size() - keep);
        taps_.stage(at, rows.streams, rows.rows - keep, keep, stream);
        taps_.flush(at);
    }
    // Kept target rows of the slot's last step segment.
    template <class Streams>
    void keep(std::uint32_t slot, const Streams& streams, std::uint32_t first, std::uint32_t count, void* stream) {
        taps_.stage(context(slot), streams, first, count, stream);
    }
    // The context holds every committed row and every id it may draft (history and the anchor); returns its index.
    std::uint32_t prepare_draft(std::uint32_t slot, std::span<const std::uint32_t> history, std::uint32_t anchor) {
        const auto at = context(slot);
        taps_.flush(at);
        device_.select(at);
        if (device_.next() != history.size()) throw std::logic_error("cohort DSpark: tap rows do not reach the slot frontier");
        auto& seen = vocab_at_[at];
        (void)device_.add_vocabulary(history.subspan(seen));
        (void)device_.add_vocabulary(std::span<const std::uint32_t>(&anchor, 1));
        seen = history.size();
        return at;
    }
    auto draft(std::uint32_t slot, std::span<const std::uint32_t> history, std::uint32_t anchor, std::uint32_t depth) {
        (void)prepare_draft(slot, history, anchor);
        return device_.draft(anchor, false, nullptr, depth);
    }

private:
    Device& device_;
    Taps& taps_;
    OwnedDraftSlots owned_;
    std::string vocabulary_;
    std::vector<std::size_t> vocab_at_;
};

}  // namespace strix::deepseek41::serve
