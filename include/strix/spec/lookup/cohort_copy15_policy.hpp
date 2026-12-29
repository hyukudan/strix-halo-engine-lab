#pragma once

#include "strix/spec/lookup/uncoupled_copy.hpp"
#include "strix/spec/verify/block_proposer.hpp"

#include <optional>
#include <vector>

namespace strix::lookup {

// One distinct, idle history per slot. Position is the pending row, end
// exclusive. Remaining counts new outputs, excluding pending.
struct CohortCopySlot {
    UncoupledCopy& copy;
    std::uint32_t pending, position, context_end, remaining;
    std::span<const std::uint32_t> stops{};
};

struct CohortCopyMiss {
    std::size_t slot;
    std::span<std::uint32_t> candidates;
    std::uint32_t count = 0;
};

struct CohortCopyResult {
    std::array<std::uint32_t, 16> rows{};
    std::uint32_t proposed = 0;
    std::uint32_t accepted = 0;
    std::uint32_t next_position = 0;
    bool copied = false;
    std::optional<std::uint32_t> pending;
};

inline constexpr std::uint32_t cohort_copy15_cap = 15U;

[[nodiscard]] inline UncoupledCopyProposal cohort_copy15_propose(
    UncoupledCopy& copy, std::uint32_t pending, std::size_t room, std::span<const std::uint32_t> stops) {
    return copy.propose(pending, static_cast<std::uint32_t>(std::min<std::size_t>(room, cohort_copy15_cap)), stops);
}

// Split-phase cohorts already compact misses and verify the whole batch.
// Mirror only their committed stream (including pending at the tail), so
// trimmed grants, cancelled windows and rejected suffixes need no undo.
inline void cohort_copy15_probe(std::shared_ptr<UncoupledCopy>& history,
                                std::span<const std::uint32_t> stream, std::size_t room,
                                std::span<const std::uint32_t> stops, std::vector<std::uint32_t>& out) {
    // A copied context drafter must rebuild its own index before diverging.
    if (history.use_count() != 1) history = std::make_shared<UncoupledCopy>();
    const auto committed = stream.first(stream.size() - 1U);
    history->append(committed.subspan(static_cast<std::size_t>(history->history().tokens())));
    const auto hit = cohort_copy15_propose(*history, stream.back(), room, stops);
    history->rollback();
    out.assign(hit.tokens.begin(), hit.tokens.begin() + hit.count);
}

// draft fills candidates and count in one compact batch (original slot
// indices). verify writes one target selection per row. restore(i, k)
// selects the snapshot after row k (pending is row zero). On callback
// failure histories stay unchanged; caller must reset device scratch.
// Emit rows[1..accepted], then pending if present.
template<class Draft, class Verify, class Restore>
[[nodiscard]] std::vector<CohortCopyResult> cohort_copy15_round(
    std::span<const CohortCopySlot> slots, Draft&& draft, Verify&& verify, Restore&& restore) {
    std::vector<CohortCopyResult> results(slots.size());
    std::vector<CohortCopyMiss> misses;
    const auto stopped = [](const CohortCopySlot& slot, std::uint32_t token) {
        return std::find(slot.stops.begin(), slot.stops.end(), token) != slot.stops.end();
    };
    try {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& slot = slots[i];
            auto& out = results[i];
            out.next_position = slot.position;
            if (slot.position >= slot.context_end || !slot.remaining || stopped(slot, slot.pending))
                continue;
            out.rows[0] = slot.pending;
            ++out.next_position;
            const auto room = std::min({15U, slot.context_end - out.next_position, slot.remaining});
            if (!room) continue; // Target alone consumes the last context row.
            const auto hit = cohort_copy15_propose(slot.copy, slot.pending, room, slot.stops);
            out.copied = hit.skip_drafter;
            if (out.copied) {
                out.proposed = hit.count;
                std::copy_n(hit.tokens.begin(), hit.count, out.rows.begin() + 1);
            } else {
                misses.push_back({i, std::span(out.rows).subspan(1, room)});
            }
        }
        if (!misses.empty()) draft(std::span(misses));
        for (const auto& miss : misses) {
            if (miss.count > miss.candidates.size()) throw std::logic_error("draft exceeds slot room");
            auto& out = results[miss.slot];
            for (auto token : miss.candidates.first(miss.count)) {
                ++out.proposed;
                if (stopped(slots[miss.slot], token)) break;
            }
        }

        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& slot = slots[i];
            auto& out = results[i];
            if (out.next_position == slot.position) continue;
            const auto rows = std::span<const std::uint32_t>(out.rows).first(out.proposed + 1);
            std::array<std::uint32_t, 16> target{};
            verify(i, rows, std::span(target).first(rows.size()));
            out.accepted = spec::greedy_accepted_prefix(rows.subspan(1), target);
            if (out.accepted < out.proposed) restore(i, out.accepted);
            out.next_position += out.accepted;
            out.pending = target[out.accepted];
        }
    } catch (...) {
        for (std::size_t i = 0; i < slots.size(); ++i)
            if (results[i].copied) slots[i].copy.rollback();
        throw;
    }

    // Publish only after every verifier and restore has succeeded.
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const auto& slot = slots[i];
        auto& out = results[i];
        if (!out.pending) continue;
        if (out.copied)
            out.pending = slot.copy.commit(out.accepted, *out.pending);
        else
            slot.copy.append(std::span(out.rows).first(out.accepted + 1));
        if (out.accepted == slot.remaining || stopped(slot, out.rows[out.accepted]))
            out.pending.reset();
    }
    return results;
}

} // namespace strix::lookup
