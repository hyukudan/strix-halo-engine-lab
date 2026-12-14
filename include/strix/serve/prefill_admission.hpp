#pragma once

#include "strix/serve/json.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace strix::serve {

// Startup vote payload shared by paired servers. A zero MemAvailable denotes an absent measurement.
struct PrefillRowVote {
    std::uint64_t value = 0;
    std::uint64_t mem_available = 0;

    [[nodiscard]] Json available_gib() const {
        return mem_available == 0U ? Json{} : Json(static_cast<double>(mem_available) / 1073741824.0);
    }
};
static_assert(sizeof(PrefillRowVote) == 16U);

struct PrefillAdmission {
    std::array<PrefillRowVote, 2> ranks{};  // admitted row limit, in rank order
    std::uint64_t requested = 0;
    std::uint64_t admitted = 0;
    std::uint32_t piece_rows = 0;
    bool automatic = false;

    [[nodiscard]] static PrefillAdmission paired(std::uint32_t rank, PrefillRowVote mine, PrefillRowVote peer,
                                                 std::uint64_t requested_rows, std::uint32_t normal_limit) {
        if (rank > 1U || mine.value > UINT32_MAX || peer.value > UINT32_MAX || normal_limit == 0U)
            throw std::invalid_argument("prefill admission: invalid pair vote");
        PrefillAdmission result;
        result.automatic = true;
        result.requested = requested_rows;
        result.ranks[rank] = mine;
        result.ranks[1U - rank] = peer;
        result.admitted = std::min(mine.value, peer.value);
        result.piece_rows = std::min(normal_limit, static_cast<std::uint32_t>(result.admitted));
        return result;
    }

    [[nodiscard]] static PrefillAdmission fixed(std::uint32_t rows) {
        PrefillAdmission result;
        result.requested = result.admitted = result.piece_rows = rows;
        return result;
    }

    void record(Json& out, std::string_view lever) const {
        if (!admitted) return;
        Json plan = Json::object();
        plan.set("automatic", Json(automatic));
        plan.set("requested_rows", Json(requested));
        plan.set("admitted_rows", Json(admitted));
        plan.set("piece_rows", Json(static_cast<std::uint64_t>(piece_rows)));
        if (automatic) {
            Json limits = Json::array();
            Json memory = Json::array();
            for (const auto& vote : ranks) {
                limits.push(Json(vote.value));
                memory.push(vote.available_gib());
            }
            plan.set("rank_rows", std::move(limits));
            plan.set("rank_mem_available_gib", std::move(memory));
        }
        out.set("prefill_admission", std::move(plan));
        record_decline(out, lever);
    }

    void record_decline(Json& out, std::string_view lever) const {
        if (requested <= admitted) return;
        Json decline = Json::object();
        decline.set("lever", Json(lever));
        decline.set("reason", Json("pair-prefill-row-capacity"));
        decline.set("requested_rows", Json(requested));
        decline.set("admitted_rows", Json(admitted));
        Json limiting = Json::array();
        for (std::size_t rank = 0; rank < ranks.size(); ++rank) {
            const auto& vote = ranks[rank];
            if (vote.value >= requested) continue;
            Json row = Json::object();
            row.set("rank", Json(static_cast<std::uint64_t>(rank)));
            row.set("admitted_rows", Json(vote.value));
            row.set("mem_available_gib", vote.available_gib());
            limiting.push(std::move(row));
        }
        decline.set("limiting_ranks", std::move(limiting));
        const auto* prior = out.find("declined_levers");
        Json declined(prior && prior->is_array() ? prior->as_array() : Json::Array{});
        declined.push(std::move(decline));
        out.set("declined_levers", std::move(declined));
    }
};

}  // namespace strix::serve
