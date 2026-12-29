#pragma once

#include <strix/moe/expert_group_schedule.hpp>
#include <strix/moe/prefill_plan.hpp>
#include <strix/moe/prefill_stream_plan.hpp>
#include <strix/moe/tap_liveness.hpp>

namespace strix::moe {

enum class CoordinatorStatus { invalid, overflow, over_budget, ready };

struct PrefillTapPlan {
    CoordinatorStatus status = CoordinatorStatus::invalid;
    PrefillWindows windows{};
    PrefillScratch scratch{};
    prefill_stream::Plan streams{};
    // Routed is one arena with the internal reuse accounted for by plan_prefill.
    enum Arena { routed, shared, taps, head };
    tap_liveness::Buffer buffers[4]{};
    std::uint64_t required_bytes{}, experts{}, top_k{}, max_rows{};
    PrefillRoute route{};

    // One complete up-projection window or its tail. The device payload
    // budgets unpadded slots. Host spans are caller-owned and disjoint.
    [[nodiscard]] constexpr bool group(
        std::span<const expert_group::Index> ids, std::span<expert_group::Index> counts,
        std::span<expert_group::Bucket> buckets, std::span<expert_group::Index> slots,
        std::span<expert_group::Index> inverse, expert_group::Schedule& schedule) const noexcept {
        if (status != CoordinatorStatus::ready || route != PrefillRoute::grouped_bf16 ||
            counts.size() != experts || ids.empty() || ids.size() % top_k ||
            ids.size() / top_k > max_rows) return false;
        return expert_group::build(ids, counts, buckets, slots, inverse, schedule);
    }
};

// Logical stages: 0 = entire chunk (including the stream join), 1 = head,
// 2 = optional late tap consumer. Head workspace can reuse retired storage.
// The ceiling covers payload only, with the same exclusions as plan_prefill.
[[nodiscard]] constexpr PrefillTapPlan coordinate_prefill(
    PrefillShape shape, PrefillRoute route, prefill_stream::Request request,
    std::uint64_t ceiling, std::uint64_t head_bytes = 0,
    tap_liveness::Stage last_tap_use = 0) noexcept {
    PrefillTapPlan p{};
    p.scratch = plan_prefill(shape, route);
    if (p.scratch.status == PrefillStatus::overflow) {
        p.status = CoordinatorStatus::overflow;
        return p;
    }
    if (p.scratch.status != PrefillStatus::ok) return p;
    p.windows = plan_windows(shape.chunk_window);
    p.route = route;
    p.experts = shape.experts;
    p.top_k = shape.top_k;
    p.max_rows = PrefillWindows::next(0, shape.tokens, p.windows.up_proj).rows;
    if (!shape.tokens) {
        p.status = CoordinatorStatus::ready;
        return p;
    }
    if (!shape.shexp_inter) request.shared_expert = {};
    p.streams = prefill_stream::plan(request);
    if (!p.streams.valid) {
        p.status = CoordinatorStatus::overflow;
        return p;
    }
    using Role = tap_liveness::Role;
    const auto& s = p.scratch;
    p.buffers[p.routed] = {Role::router, 0, 1, s.peak_bytes - s.shared_exp - s.taps};
    p.buffers[p.shared] = {Role::shexp, 0, 1, s.shared_exp};
    p.buffers[p.taps] = {Role::taps, 0, 1, s.taps};
    p.buffers[p.head] = {Role::lm_head, 1, 2, head_bytes};
    if (s.taps && !p.buffers[p.taps].consume(last_tap_use)) return p;
    const auto layout = tap_liveness::pack(p.buffers);
    if (!layout.ok()) {
        p.status = CoordinatorStatus::overflow;
        return p;
    }
    p.required_bytes = layout.peak;
    p.status = layout.peak <= ceiling ? CoordinatorStatus::ready : CoordinatorStatus::over_budget;
    return p;
}

} // namespace strix::moe
