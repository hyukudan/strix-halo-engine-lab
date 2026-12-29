#include <strix/moe/prefill_tap_coordinator.hpp>

#include <algorithm>
#include <array>
#include <cstdio>

using namespace strix::moe;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    using enum CoordinatorStatus;
    using namespace prefill_stream;
    PrefillShape shape{8193, 64, 32, 128, 64, 4, 2, 8192, true, true, PrefillBackend::hip};
    constexpr auto route = PrefillRoute::grouped_bf16;
    Request req{{6, 1, 2, true}, {8, 1, 4, true}, {7, 2, 8, true}, true, 1};
    const auto plan_for = [&](std::uint64_t budget = UINT64_MAX, std::uint64_t head = 0,
                              tap_liveness::Stage last = 0) {
        return coordinate_prefill(shape, route, req, budget, head, last);
    };
    const auto p = plan_for();
    CHECK(p.status == ready && p.windows.router == 4096 && p.max_rows == 2048);
    CHECK(p.streams.window == Window::both && p.streams.edge_count == 2);
    CHECK(p.streams.critical_ticks == 14 && p.streams.edges[1].before == Point::combine);
    req.shared_expert.reads |= 2;
    CHECK(plan_for().streams.window == Window::routed_only);
    CHECK(plan_for().streams.edges[0].after == Point::router_done);
    req.shared_expert.reads |= 8;
    CHECK(plan_for().streams.window == Window::serial && !plan_for().streams.edge_count);
    req.shared_expert.reads = 8;
    CHECK(plan_for().streams.window == Window::router_only);
    CHECK(plan_for().streams.edges[1].before == Point::routed_start);
    req.shared_expert.reads = 1;
    req.event_ticks = 8;
    CHECK(plan_for().streams.window == Window::serial);
    req.event_ticks = 1;

    const auto peak = p.required_bytes;
    CHECK(peak == p.scratch.peak_bytes && p.scratch.taps == 8192 * 64 * 6);
    CHECK(plan_for(peak - 1).status == over_budget);
    auto reuse = plan_for(peak, peak);
    CHECK(reuse.status == ready && tap_liveness::validate(reuse.buffers).ok());
    CHECK(reuse.buffers[reuse.taps].consume(1));
    CHECK(tap_liveness::validate(reuse.buffers).status == tap_liveness::Status::conflict);
    const auto late = plan_for(peak, peak, 1);
    CHECK(late.status == over_budget && late.required_bytes == peak + p.scratch.taps);
    CHECK(tap_liveness::validate(late.buffers).ok());
    CHECK(plan_for(late.required_bytes, peak, 1).status == ready);
    CHECK(plan_for(peak, UINT64_MAX, 1).status == overflow);
    CHECK(plan_for(peak, 0, UINT32_MAX).status == invalid);

    using namespace expert_group;
    Index ids[]{3, 2, 1, 3, 2, 0};
    Index counts[4]{}, slots[6]{}, inverse[6]{};
    Bucket buckets[4]{};
    Schedule s{};
    constexpr std::array<Index, 6> expected{1, 4, 0, 3, 5, 2};
    for (int i = 0; i < 2; ++i) {
        CHECK(p.group(ids, counts, buckets, slots, inverse, s));
        CHECK(verify(ids, s) && std::ranges::equal(s.slots, expected));
    }
    CHECK(!p.group(std::span{ids}.first(5), counts, buckets, slots, inverse, s));
    ids[0] = 4;
    CHECK(!p.group(ids, counts, buckets, slots, inverse, s));
    shape.backend = PrefillBackend::cuda;
    CHECK(plan_for().required_bytes == peak);
    shape.tokens = 0;
    CHECK(plan_for(0).status == ready && !plan_for().streams.edge_count);
    shape.tokens = 2;
    shape.hidden = UINT64_MAX;
    CHECK(plan_for().status == overflow);
    return 0;
}
