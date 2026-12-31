#pragma once

#include "strix/spec/lookup/index.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>

#if defined(__HIPCC__)
#define STRIX_HISTORY_COPY_HD __host__ __device__
#else
#define STRIX_HISTORY_COPY_HD
#endif

namespace strix::lookup {

inline constexpr std::string_view history_copy_identity = "mtp-history-copy-gpu-v1";
inline constexpr std::uint32_t history_copy_capacity = 2048U;
// The separate host CopyChain in copy_views.hpp uses four-token anchors.
inline constexpr std::uint32_t history_copy_anchor = 8U;

// `gpu` names the history-copy drafter (the switch value predates its host evaluation, see propose_history_copy).
enum class HistoryCopyMode { off, gpu };

// Greedy lookup draft is opt-in (STRIX_MTP_HISTORY_COPY=gpu): it only proposes candidates and the target decides every
// emitted token, but no receipt yet shows it winning on a model; a measured win makes it that model's default.
inline constexpr HistoryCopyMode history_copy_default = HistoryCopyMode::off;

inline HistoryCopyMode parse_history_copy_mode(std::string_view value) {
    if (value.empty() || value == "off") return HistoryCopyMode::off;
    if (value == "gpu") return HistoryCopyMode::gpu;
    throw std::invalid_argument("STRIX_MTP_HISTORY_COPY must be off or gpu");
}

enum class HistoryCopyAdmission { off, tier, route, selection, controller, gpu };

// tier_admitted: FAST and TURBO admit the drafter. EXACT declines it until an identity receipt covers its verify
// windows; a tier that reschedules the forward itself (QUALITY loops) declines it.
inline constexpr HistoryCopyAdmission resolve_history_copy(HistoryCopyMode mode, bool tier_admitted,
    bool native_prefix_window, bool greedy = true, bool ordinary_controller = true) noexcept {
    if (mode == HistoryCopyMode::off) return HistoryCopyAdmission::off;
    if (!tier_admitted) return HistoryCopyAdmission::tier;
    if (!native_prefix_window) return HistoryCopyAdmission::route;
    if (!greedy) return HistoryCopyAdmission::selection;
    if (!ordinary_controller) return HistoryCopyAdmission::controller;
    return HistoryCopyAdmission::gpu;
}

struct HistoryCopyProposal {
    std::uint32_t tokens[max_draft]{};
    std::uint32_t count = 0;

    void stop_at(std::span<const std::uint32_t> stops) noexcept {
        for (std::uint32_t row = 0; row < count; ++row) {
            if (std::find(stops.begin(), stops.end(), tokens[row]) != stops.end()) {
                count = row + 1U;
                break;
            }
        }
    }
};

struct HistoryCopyRing {
    std::uint32_t tokens[history_copy_capacity]{};
    std::uint32_t first = 0, size = 0;

    void append(std::uint32_t token) noexcept {
        tokens[(first + size) % history_copy_capacity] = token;
        if (size < history_copy_capacity) ++size;
        else first = (first + 1U) % history_copy_capacity;
    }
    void append(std::span<const std::uint32_t> input) noexcept {
        for (auto token : input.last(std::min<std::size_t>(input.size(), history_copy_capacity))) append(token);
    }
    STRIX_HISTORY_COPY_HD std::uint32_t at(std::uint32_t pos) const noexcept {
        return tokens[(first + pos) % history_copy_capacity];
    }
};

// The pending target selection extends the query only. A source must contain
// the whole anchor and at least one following committed token before the query.
struct HistoryCopyQuery {
    const HistoryCopyRing& history;
    std::uint32_t pending;

    STRIX_HISTORY_COPY_HD std::uint32_t sources() const noexcept {
        return history.size + 1U >= 2U * history_copy_anchor
            ? history.size + 1U - 2U * history_copy_anchor : 0U;
    }
    STRIX_HISTORY_COPY_HD bool matches(std::uint32_t source) const noexcept {
        if (history.at(source + history_copy_anchor - 1U) != pending) return false;
        const auto suffix = history.size + 1U - history_copy_anchor;
        for (std::uint32_t k = 0; k + 1U < history_copy_anchor; ++k)
            if (history.at(source + k) != history.at(suffix + k)) return false;
        return true;
    }
    STRIX_HISTORY_COPY_HD std::uint32_t agrees(std::uint32_t source, std::uint32_t newest,
        std::uint32_t room) const noexcept {
        const auto suffix = history.size + 1U - history_copy_anchor;
        std::uint32_t rows = 0;
        while (rows < room && newest + history_copy_anchor + rows < suffix &&
            history.at(source + history_copy_anchor + rows) == history.at(newest + history_copy_anchor + rows))
            ++rows;
        return rows;
    }
    STRIX_HISTORY_COPY_HD void copy(std::uint32_t newest, std::uint32_t rows, HistoryCopyProposal& out) const noexcept {
        for (std::uint32_t k = 0; k < rows; ++k) out.tokens[k] = history.at(newest + history_copy_anchor + k);
        out.count = rows;
    }
};

// One probe: the newest source whose 8-token anchor ends at `pending`, copied for as many rows (at most room and
// max_draft) as every matching source agrees with it. Evaluated on the host: the ring is host memory and the caller
// branches on the result (copy-first skips the predictor), so a device pass would only add a launch and a stream wait.
[[nodiscard]] inline HistoryCopyProposal propose_history_copy(const HistoryCopyRing& history, std::uint32_t pending,
    std::uint32_t room) noexcept {
    const HistoryCopyQuery query{history, pending};
    HistoryCopyProposal proposal;
    auto newest = query.sources();
    while (newest && !query.matches(newest - 1U)) --newest;
    if (!newest) return proposal;
    room = std::min(room, max_draft);
    for (std::uint32_t source = 0; source < newest && room; ++source)
        if (query.matches(source)) room = query.agrees(source, newest - 1U, room);
    query.copy(newest - 1U, room, proposal);
    return proposal;
}

struct HistoryCopyStats {
    std::uint64_t probes = 0, hits = 0, short_history = 0, no_room = 0, priority = 0;
    std::uint64_t proposed = 0, verified = 0, accepted = 0, cancelled = 0;
    double probe_ms = 0.0;
};

// No speculative token enters the ring. A cycle consumes its initial pending
// token and the verified outputs except the final output, which stays pending.
class HistoryCopyLedger {
public:
    [[nodiscard]] const HistoryCopyStats& stats() const noexcept { return stats_; }
    [[nodiscard]] bool may_probe(const HistoryCopyQuery& query, std::uint32_t room, bool priority) noexcept {
        if (!room) ++stats_.no_room;
        else if (priority) ++stats_.priority;
        else if (!query.sources()) ++stats_.short_history;
        else return true;
        return false;
    }
    void proposed(std::uint32_t rows, double ms) noexcept {
        ++stats_.probes;
        stats_.probe_ms += ms;
        if (rows) ++stats_.hits;
        stats_.proposed += rows;
        rows_ = rows;
    }
    void finish(HistoryCopyRing& history, std::uint32_t pending, std::span<const std::uint32_t> emitted,
        std::uint32_t verified, std::uint32_t accepted) noexcept {
        if (emitted.empty()) {
            cancel();
            return;
        }
        history.append(pending);
        history.append(emitted.first(emitted.size() - 1U));
        stats_.verified += std::min(rows_, verified);
        stats_.accepted += std::min({rows_, verified, accepted});
        rows_ = 0;
    }
    void cancel() noexcept {
        if (rows_) ++stats_.cancelled;
        rows_ = 0;
    }

private:
    HistoryCopyStats stats_;
    std::uint32_t rows_ = 0;
};

} // namespace strix::lookup

#undef STRIX_HISTORY_COPY_HD
