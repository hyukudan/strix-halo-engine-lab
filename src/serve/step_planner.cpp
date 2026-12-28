#include "strix/serve/step_planner.hpp"

#include "strix/serve/short_first.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace strix::serve {
namespace {

constexpr std::size_t kNone = static_cast<std::size_t>(-1);

// True when a goes before b among lanes that are not aged. Arrival order breaks every tie.
bool ahead(const StepLane& a, const StepLane& b, const StepLimits& limits) {
    if (limits.prompt_order == PromptOrder::longest) return a.prompt_remaining > b.prompt_remaining;
    if (limits.prompt_order == PromptOrder::shortest) return a.prompt_remaining < b.prompt_remaining;
    const bool sa = a.prompt_remaining <= limits.short_first_rows, sb = b.prompt_remaining <= limits.short_first_rows;
    if (sa != sb) return sa;
    return limits.prompt_order == PromptOrder::short_class_srf && !sa && a.prompt_remaining < b.prompt_remaining;
}

// Position in `arrival` of the lane that runs first, or kNone. The first aged lane wins; if it cannot
// run, nobody does, so its starvation bound holds.
std::size_t head_position(std::span<const StepLane> lanes, const std::vector<std::size_t>& arrival, const StepLimits& limits) {
    if (arrival.empty()) return kNone;
    if (limits.short_first_rows == 0 && limits.prompt_order != PromptOrder::longest) return lanes[arrival[0]].eligible ? 0 : kNone;  // oldest first
    std::size_t best = kNone;
    for (std::size_t p = 0; p < arrival.size(); ++p) {
        const auto& lane = lanes[arrival[p]];
        if (lane.overtakes >= kMaxQueueOvertakes) return lane.eligible ? p : kNone;
        if (!lane.eligible) continue;
        if (best == kNone || ahead(lane, lanes[arrival[best]], limits)) best = p;
    }
    return best;
}

// Rows of one prompt unit. 0 = the family's own unit.
std::uint32_t unit_rows(const StepLimits& limits, bool decoding, double row_ms) {
    const auto units = limits.prompt_units;
    const bool bounded = limits.max_decode_gap_ms > 0.0 && decoding;
    if (!bounded) return units.empty() ? 0U : units.back();
    if (units.empty()) {
        if (!(row_ms > 0.0)) return 0U;
        return static_cast<std::uint32_t>(gap_bounded_rows(limits.max_decode_gap_ms, limits.prompt_pass_fixed_ms, row_ms,
                                                           limits.decode_round_ms, 1U,
                                                           std::numeric_limits<std::uint32_t>::max()));
    }
    // No cost known yet: probe with the smallest unit. No unit fits: the smallest is the closest.
    std::uint32_t pick = units.front();
    if (row_ms > 0.0)
        for (const auto unit : units)  // the forward price, as every overshoot check
            if (gap_pass_ms(limits.prompt_pass_fixed_ms, row_ms, limits.decode_round_ms, unit) <= limits.max_decode_gap_ms)
                pick = std::max(pick, unit);
    return pick;
}

std::uint32_t clamp_rows(std::uint64_t rows) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, std::numeric_limits<std::uint32_t>::max()));
}

}  // namespace

double StepPlanner::publication_age(double since_last_id, double since_first_id, double visible_age) noexcept {
    if (visible_age < 0.0) return std::max(0.0, since_last_id);
    return std::max(0.0, std::isfinite(visible_age) ? visible_age : since_first_id);
}

std::uint32_t StepPlanner::short_pass_rows(std::uint64_t token_room, std::uint64_t physical_rows,
        double slack_ms, double fixed_ms, double row_ms, double extra_member_ms) noexcept {
    // At least two members. The group planner prices every additional
    // member, checks route equivalence and charges bypasses to the age cap.
    const auto cap = clamp_rows(std::min(token_room, physical_rows));
    const auto base = fixed_ms + extra_member_ms;
    if (cap < 2U || !std::isfinite(slack_ms) || !(base + row_ms * 2.0 <= slack_ms)) return 0U;
    if (base + row_ms * cap <= slack_ms) return cap;
    return clamp_rows(gap_bounded_rows(slack_ms, base, row_ms, 0.0, 0U, cap));
}

StepPlan StepPlanner::plan(std::span<const StepLane> lanes, const StepLimits& limits) {
    StepPlan out;
    plan(lanes, limits, out);
    return out;
}

void StepPlanner::plan(std::span<const StepLane> lanes, const StepLimits& limits, StepPlan& out) {
    out.decode_lanes.clear();
    out.prompt.clear();
    out.overtaken.clear();
    out.prompt_before_decode = false;
    share_ = !limits.co_forward && limits.prompt_share > 0.0 ? limits.prompt_share : 0.0;
    fixed_ms_ = limits.prompt_pass_fixed_ms > 0.0 ? limits.prompt_pass_fixed_ms : 0.0;
    planned_rows_ = 0;

    const std::size_t base_cap = limits.co_forward ? limits.rows_per_forward : lanes.size();
    const std::size_t decode_cap = limits.decode_lane_limit == 0U ? base_cap
        : std::min<std::size_t>(base_cap, limits.decode_lane_limit);
    for (const auto& lane : lanes)
        if (!lane.prompt && out.decode_lanes.size() < decode_cap) out.decode_lanes.push_back(lane.lane);
    const bool decoding = !out.decode_lanes.empty();

    auto& arrival = prompt_arrival_;
    arrival.clear();
    for (std::size_t i = 0; i < lanes.size(); ++i)
        if (lanes[i].prompt) arrival.push_back(i);
    if (arrival.empty()) {
        debt_ms_ = 0.0;
        return;
    }
    if (decoding && !limits.co_forward && debt_ms_ > 0.0) return;  // the decoders are owed time
    // Arrival ties keep the input order.
    std::sort(arrival.begin(), arrival.end(), [&](std::size_t a, std::size_t b) {
        return lanes[a].order == lanes[b].order ? a < b : lanes[a].order < lanes[b].order;
    });

    const std::size_t head = head_position(lanes, arrival, limits);
    if (head == kNone) return;

    const double row_ms = observed_rows_ ? observed_ms_ / static_cast<double>(observed_rows_) : limits.prompt_row_ms;
    const std::uint32_t unit = unit_rows(limits, decoding, row_ms);
    const auto lane_rows = [&](const StepLane& lane, std::uint64_t room) {
        std::uint64_t rows = std::min<std::uint64_t>(lane.prompt_remaining, room);
        if (lane.max_prompt_rows != 0) rows = std::min<std::uint64_t>(rows, lane.max_prompt_rows);
        return clamp_rows(rows);
    };

    const auto head_lane = arrival[head];
    if (!limits.co_forward) {
        const auto& lane = lanes[head_lane];
        const std::uint32_t rows = unit == 0 ? 0U : lane_rows(lane, unit);
        out.prompt.push_back({lane.lane, rows});
        out.prompt_before_decode = true;
        planned_rows_ = rows;
    } else {
        // The head first, then the other prompts in arrival order, until the forward is full.
        const bool whole_forward = limits.prompt_units.empty() && unit == 0;
        const auto reserved = std::max<std::size_t>(limits.decode_rows, out.decode_lanes.size());
        const std::uint64_t spare = limits.rows_per_forward > reserved ? limits.rows_per_forward - reserved : 0U;
        std::uint64_t room = limits.prompt_row_budget == 0U ? spare : std::min<std::uint64_t>(spare, limits.prompt_row_budget);
        // Scale the add-on work with unused target capacity. Round up so any
        // positive budget keeps moving the head prompt under sustained decode.
        if (limits.adaptive_prefill && room > 1U)
            room = (room * spare + limits.rows_per_forward - 1U) / limits.rows_per_forward;
        const auto older = [&](std::size_t a, std::size_t b) {
            return lanes[a].order == lanes[b].order ? a < b : lanes[a].order < lanes[b].order;
        };
        auto terminal = limits.terminal_prompts;
        std::size_t youngest = head_lane;
        const auto give = [&](std::size_t index) {
            const auto& lane = lanes[index];
            if (room == 0 || !lane.eligible ||
                (limits.members_per_forward != 0U &&
                 out.decode_lanes.size() + out.prompt.size() >= limits.members_per_forward)) return;
            const auto capacity = lane_rows(lane, whole_forward ? room : std::min<std::uint64_t>(room, unit));
            auto rows = lane.fixed_prompt_rows == 0U ? capacity : lane.fixed_prompt_rows;
            if (rows > capacity && lane.prompt_chunk_remaining != 0U)
                rows = clamp_rows(co_forward_piece_rows(lane.prompt_chunk_remaining, capacity, lane.prompt_cut));
            if (rows > capacity) return;
            if (rows == lane.prompt_remaining && rows != 0U) {
                if (terminal == 0U) {
                    if (lane.fixed_prompt_rows != 0U) return;
                    --rows;  // leave the score-producing row for a later step
                } else {
                    --terminal;
                }
            }
            if (rows == 0U) return;
            out.prompt.push_back({lane.lane, rows});
            room -= rows;
            planned_rows_ += rows;
            if (older(youngest, index)) youngest = index;
        };
        give(head_lane);
        if (limits.prompt_order == PromptOrder::longest) {
            std::stable_sort(arrival.begin(), arrival.end(), [&](std::size_t a, std::size_t b) {
                return ahead(lanes[a], lanes[b], limits);
            });
        }
        for (const auto i : arrival)
            if (i != head_lane) give(i);
        // An older prompt may be outside the chosen path or lack a terminal
        // score. Charge it for the younger grant even after the head ran.
        if (limits.members_per_forward != 0U || limits.prompt_order == PromptOrder::longest) {
            if (!out.prompt.empty())
                for (const auto i : arrival)
                    if (older(i, youngest) && std::ranges::none_of(out.prompt, [&](const auto& grant) {
                            return grant.lane == lanes[i].lane;
                        }))
                        out.overtaken.push_back(lanes[i].lane);
            return;
        }
    }
    if (!out.prompt.empty())
        for (std::size_t p = 0; p < head; ++p) {
            const auto older = lanes[arrival[p]].lane;
            if (!limits.co_forward || std::ranges::none_of(out.prompt, [older](const auto& grant) { return grant.lane == older; }))
                out.overtaken.push_back(older);
        }
}

void StepPlanner::account(double prompt_ms, double decode_ms, double suspended_ms, std::uint64_t prompt_rows) {
    const double own_ms = std::max(0.0, prompt_ms - suspended_ms);
    debt_ms_ += share_ * own_ms;
    debt_ms_ -= decode_ms;
    const std::uint64_t rows = prompt_rows ? prompt_rows : planned_rows_;
    if (prompt_ms > 0.0 && rows != 0) {
        observed_ms_ += std::max(0.0, own_ms - fixed_ms_);
        observed_rows_ += rows;
    }
    if (prompt_ms > 0.0) planned_rows_ = 0;
}

void StepPlanner::reset() { *this = StepPlanner{}; }

}  // namespace strix::serve
