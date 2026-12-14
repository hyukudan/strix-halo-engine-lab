#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strix::serve {

inline constexpr unsigned kMaxQueueOvertakes = 8;

// The unit of the starvation bound inside the cohort (CohortConfig::overtake_unit). The admission queue above charges
// a waiting entry once per request admitted ahead of it. The cohort's prompt schedule runs a prompt as several pieces,
// one per step: charging every step made the bound count pieces, so it depended on the piece size. Three 512-row
// light prompts cut into 128-row pieces are 12 steps; they aged a waiting 32K-row prompt past the bound after 8, and
// the third light then waited behind that prompt's whole prefill. `request` charges once per overtaking request;
// `step` is the incumbent charge per step.
enum class OvertakeUnit : std::uint8_t { request, step };

// A unique arrival number of a request (CohortDecoder's lane order); kNoOvertaker = unknown (charge every time).
inline constexpr std::uint64_t kNoOvertaker = ~std::uint64_t{0};

// Charge one overtake to a waiting entry passed over by request `by`. Consecutive charges by one request (the steps
// of its prompt pieces) count once; any other request counts again, so the bound is never looser than one charge
// per overtaking request: a waiting prompt is aged at the first piece of the eighth request that passes it (the
// incumbent step unit ages it at the eighth piece of any request, never later). Returns whether the count grew.
constexpr bool charge_overtake(unsigned& overtakes, std::uint64_t& last_by, std::uint64_t by) noexcept {
    if (by != kNoOvertaker && by == last_by) return false;
    last_by = by;
    ++overtakes;
    return true;
}

enum class QueueSelection { fifo, short_first, long_first };

// Stable prompt-length order, arrival-order ties, and one eight-overtake bound.
// An ineligible aged owner blocks admission rather than losing its starvation bound.
// count limits MiniMax cancellation batches; returning count means no eligible owner.
struct AllWaitingEligible {
    template <class Entry> bool operator()(const Entry&) const { return true; }
};
template <class Container, class Size, class Skips, class Eligible = AllWaitingEligible>
std::size_t select_waiting(Container& entries, QueueSelection selection, Size size, Skips skips,
                         std::size_t count = static_cast<std::size_t>(-1), Eligible eligible = {}) {
    count = std::min(count, entries.size());
    if (count == 0) return 0;
    if (selection == QueueSelection::fifo) return eligible(entries[0]) ? 0 : count;
    std::size_t best = count;
    for (std::size_t i = 0; i < count; ++i) {
        if (skips(entries[i]) >= kMaxQueueOvertakes) {
            if (!eligible(entries[i])) return count;
            best = i;
            break;
        }
        if (!eligible(entries[i])) continue;
        if (best == count || (selection == QueueSelection::long_first
                ? size(entries[i]) > size(entries[best]) : size(entries[i]) < size(entries[best]))) best = i;
    }
    if (best != count)
        for (std::size_t i = 0; i < best; ++i) ++skips(entries[i]);
    return best;
}

// Keep legacy bool callers on the same selector.
template <class Container, class Size, class Skips, class Eligible = AllWaitingEligible>
std::size_t select_waiting(Container& entries, bool short_first, Size size, Skips skips,
                           std::size_t count = static_cast<std::size_t>(-1), Eligible eligible = {}) {
    return select_waiting(entries, short_first ? QueueSelection::short_first : QueueSelection::fifo,
                          size, skips, count, eligible);
}

}  // namespace strix::serve
