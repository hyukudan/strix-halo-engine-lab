#pragma once

#include "strix/spec/lookup/uncoupled_copy.hpp"
#include "strix/spec/verify/block_proposer.hpp"

#include <optional>

namespace strix::nemochonk {

inline constexpr std::uint32_t nano_copy_verify_rows = 16;
inline constexpr lookup::UncoupledCopyConfig nano_copy_config{3, nano_copy_verify_rows - 1};

struct NanoCopyRound {
    bool skip_drafter = false;
    std::uint32_t matched = 0;
    std::uint32_t proposed = 0;
    std::uint32_t accepted = 0;
    std::optional<std::uint32_t> pending;
};

// Call before any MTP work. Seed copy{nano_copy_config} with committed rows
// only. On a miss the ordinary round owns its own commit
// and must append consumed rows to copy. remaining counts new outputs,
// excluding the already emitted pending token. context_end is exclusive.
//
// verify runs target only, filling one selection per input row. Bit i saves
// post-row i GDP state. The final row stays live. On a verifier exception
// the caller must discard/reset device state before reusing the sequence.
template<class Verify, class Restore, class Draft>
[[nodiscard]] NanoCopyRound nano_uncoupled_copy_round(
    lookup::UncoupledCopy& copy, std::uint32_t pending, std::uint32_t& pos,
    std::uint32_t context_end, std::uint32_t remaining, std::span<const std::uint32_t> stops,
    Verify&& verify, Restore&& restore_gdp_snap, Draft&& draft,
    const lookup::CopyViews* views = nullptr) {
    constexpr auto rows = nano_copy_verify_rows;
    const auto stopped = [&](std::uint32_t id) {
        return std::find(stops.begin(), stops.end(), id) != stops.end();
    };
    if (pos >= context_end || !remaining || stopped(pending))
        return {true, 0, 0, 0, std::nullopt};

    const auto room = std::min({rows - 1, context_end - pos - 1, remaining});
    const auto hit = copy.propose(pending, room, stops, views);
    if (!hit.skip_drafter) {
        draft(room);
        return {};
    }

    std::array<std::uint32_t, rows> input{pending}, target{};
    const auto candidates = std::span(hit.tokens).first(hit.count);
    std::copy(candidates.begin(), candidates.end(), input.begin() + 1);
    const auto size = hit.count + 1;
    const auto mask = (std::uint64_t{1} << hit.count) - 1;
    try {
        verify(std::span<const std::uint32_t>(input).first(size), mask, std::span(target).first(size));
        const auto accepted = spec::greedy_accepted_prefix(candidates, target);
        if (accepted < hit.count) restore_gdp_snap(accepted);
        const auto next = copy.commit(accepted, target[accepted]);
        pos += accepted + 1; // Rejected KV is overwritten from this frontier.
        NanoCopyRound result{true, hit.matched, hit.count, accepted, std::nullopt};
        // Emit the accepted prefix followed by pending if present. A stop
        // inside the prefix or exhausted output budget suppresses the bonus.
        if (accepted < remaining && !stopped(input[accepted])) result.pending = next;
        return result;
    } catch (...) {
        copy.rollback();
        throw;
    }
}

} // namespace strix::nemochonk
