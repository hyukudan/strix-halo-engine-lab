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

// One slot of a draft batch: its committed ids and the anchor it drafts from.
struct DraftLaneView {
    std::uint32_t slot = 0;
    std::span<const std::uint32_t> history;
    std::uint32_t anchor = 0;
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
    // The slots of one draft batch, prepared as a group: every slot's kept rows and new ids are enqueued inside one
    // device preparation group (Taps::flush_group, Device::settle_group) -- one dependency on the target stream and
    // one host wait for the batch, where prepare_draft waits for the target and for the drafter per slot, and again
    // for each vocabulary addition. Each context ends in the state prepare_draft leaves it in (the same rows, the
    // same ids in the same order); contexts[i] is the index of lanes[i]. The group is settled on every path out, so
    // no staged row or leased host buffer is still being read when this returns or throws.
    void prepare_drafts(std::span<const DraftLaneView> lanes, std::span<std::uint32_t> contexts) {
        if (contexts.size() != lanes.size()) throw std::invalid_argument("cohort DSpark: one context per draft lane");
        for (std::size_t i = 0; i < lanes.size(); ++i) {  // before any device work
            contexts[i] = context(lanes[i].slot);
            for (std::size_t j = 0; j < i; ++j)
                if (contexts[j] == contexts[i]) throw std::logic_error("cohort DSpark: a slot drafts once per batch");
        }
        if (lanes.empty()) return;
        struct Settle {
            Device& device;
            ~Settle() {
                if (!device.group_open()) return;
                try {
                    device.settle_group();
                } catch (...) {  // the original error leaves; the group is closed either way
                }
            }
        } settle{device_};
        taps_.flush_group(std::span<const std::uint32_t>(contexts));
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto at = contexts[i];
            const auto history = lanes[i].history;
            device_.select(at);
            if (device_.next() != history.size()) throw std::logic_error("cohort DSpark: tap rows do not reach the slot frontier");
            auto& seen = vocab_at_[at];
            group_ids_.assign(history.begin() + static_cast<std::ptrdiff_t>(seen), history.end());
            group_ids_.push_back(lanes[i].anchor);  // one addition: the new history, then the anchor, as two calls add them
            (void)device_.add_vocabulary(std::span<const std::uint32_t>(group_ids_));
            seen = history.size();
        }
        device_.settle_group();
    }
    auto draft(std::uint32_t slot, std::span<const std::uint32_t> history, std::uint32_t anchor, std::uint32_t depth,
               bool grouped = false) {
        if (grouped) {
            const DraftLaneView lane{slot, history, anchor};
            std::uint32_t at = 0;
            prepare_drafts(std::span(&lane, 1U), std::span(&at, 1U));
        } else {
            (void)prepare_draft(slot, history, anchor);
        }
        return device_.draft(anchor, false, nullptr, depth);
    }

private:
    Device& device_;
    Taps& taps_;
    OwnedDraftSlots owned_;
    std::string vocabulary_;
    std::vector<std::size_t> vocab_at_;
    std::vector<std::uint32_t> group_ids_;
};

}  // namespace strix::deepseek41::serve
