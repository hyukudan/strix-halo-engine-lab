#pragma once

#include "strix/spec/lookup/history_copy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace strix::nemochonk::nano_serve::k1 {

using Id = std::uint32_t;
enum class Status { inactive, running, stop, length, context, cancelled };
enum class Source { none, mtp, copy };
enum class Restore { none, after_anchor, before_anchor };

// Position is the next target write. Pending was already emitted and charged
// against the output budget, but has no target KV entry yet.
struct Lane {
    Status status = Status::inactive;
    std::uint32_t position = 0;
    Id pending = 0;
    std::uint32_t remaining = 0;
};

struct Round {
    Lane start;
    std::uint32_t context;
    Source source = Source::none;
    Id draft = 0;

    [[nodiscard]] unsigned rows() const noexcept {
        if (start.status != Status::running) return 0U;
        return source == Source::none ? 1U : 2U;
    }
};

// Supply a prompt-seeded, lane-local ring only when copy is enabled.
// A copy hit replaces the predictor, but still requires warming MTP KV.
// Missing/out-of-vocabulary proposals fall back to a plain target row.
[[nodiscard]] inline Round plan(Lane lane, unsigned context, unsigned vocab,
                                 std::optional<Id> prediction = {},
                                 const lookup::HistoryCopyRing* history = nullptr) {
    Round round{lane, context};
    if (lane.status != Status::running) return round;
    if (!lane.remaining) round.start.status = Status::length;
    else if (lane.position >= context) round.start.status = Status::context;
    else if (lane.remaining >= 2U && context - lane.position >= 2U) {
        if (history) {
            const auto copy = lookup::propose_history_copy(*history, lane.pending, 1U);
            if (copy.count && copy.tokens[0] < vocab) return {lane, context, Source::copy, copy.tokens[0]};
        }
        if (prediction && *prediction < vocab) return {lane, context, Source::mtp, *prediction};
    }
    return round;
}

struct Commit {
    Lane next;
    std::array<Id, 2> output{};
    unsigned keep = 0;
    Restore restore = Restore::none;

    // NanoRunner d_slot_accept selects the last kept hidden row. Skip
    // keep == 0 lanes entirely: the normal GDP snapshot is AFTER row zero.
    [[nodiscard]] unsigned accept_mask() const noexcept { return keep == 2U ? 1U : 0U; }
};

// Resolve once after verification, before publishing any output. Cancellation
// needs a pre-round checkpoint or lane release. Ignore unused target rows.
[[nodiscard]] inline Commit resolve(const Round& round, std::array<Id, 2> target,
                                    Id eos, std::span<const Id> stops = {}, bool cancelled = false) {
    Commit result{round.start};
    auto& lane = result.next;
    if (!round.rows()) return result;
    if (cancelled) {
        lane.status = Status::cancelled;
        result.restore = Restore::before_anchor;
        return result;
    }
    for (unsigned i = 0; i < round.rows(); ++i) {
        const Id id = target[i];
        result.output[result.keep++] = id;
        lane.pending = id;
        ++lane.position;
        --lane.remaining;
        if (id == eos || std::find(stops.begin(), stops.end(), id) != stops.end()) lane.status = Status::stop;
        else if (!lane.remaining) lane.status = Status::length;
        else if (lane.position == round.context) lane.status = Status::context;
        if (lane.status != Status::running || id != round.draft) break;
    }
    if (result.keep < round.rows()) result.restore = Restore::after_anchor;
    return result;
}

// Apply only after device commit succeeds. The newest output stays pending.
inline void commit_history(lookup::HistoryCopyRing& history, const Round& round, const Commit& result) {
    if (result.keep) history.append(round.start.pending);
    if (result.keep == 2U) history.append(round.draft);
}

}  // namespace strix::nemochonk::nano_serve::k1
