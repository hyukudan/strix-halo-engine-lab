#include "strix/moe/prefill_stream_plan.hpp"

#include <cstdio>

namespace {
using namespace strix::moe::prefill_stream;

constexpr auto high = std::uint64_t{1} << 63;
constexpr Request base{{3, 1, 2, true}, {8, 1, high, true}, {7, 3, 4, true}, true, 1};

constexpr bool events(const Plan& p, Point fork, Point join) {
    const auto& f = p.edges[0];
    const auto& j = p.edges[1];
    return p.valid && p.edge_count == 2 &&
           f.record_stream == Stream::primary && f.after == fork &&
           f.wait_stream == Stream::auxiliary && f.before == Point::shared_start &&
           j.record_stream == Stream::auxiliary && j.after == Point::shared_done &&
           j.wait_stream == Stream::primary && j.before == join;
}

constexpr bool serial(const Plan& p) {
    return p.valid && p.window == Window::serial && p.edge_count == 0 &&
           p.serial_ticks == p.critical_ticks && p.speedup == 1.0;
}

constexpr bool check_windows() {
    Request r = base;
    auto p = plan(r);
    if (!events(p, Point::input_ready, Point::combine) || p.window != Window::both ||
        p.serial_ticks != 18 || p.critical_ticks != 11 || p.speedup != 18.0 / 11.0) return false;

    r.router.writes |= high;
    p = plan(r);
    if (!events(p, Point::router_done, Point::combine) || p.window != Window::routed_only ||
        p.router_conflicts != high || p.routed_conflicts || p.critical_ticks != 12) return false;
    r.routed_moe.reads |= high;
    p = plan(r);
    if (!serial(p) || p.routed_conflicts != high) return false;
    r.router = base.router;
    p = plan(r);
    if (!events(p, Point::input_ready, Point::routed_start) ||
        p.window != Window::router_only || p.critical_ticks != 16) return false;
    r.shared_expert = {8, 6, 0, true};
    p = plan(r);
    return serial(p) && p.router_conflicts == 2 && p.routed_conflicts == 4;
}

constexpr bool check_limits() {
    Request r = base;
    r.enable = false;
    if (!serial(plan(r))) return false;
    r = base;
    r.shared_expert.independent = false;
    if (!serial(plan(r))) return false;
    r = base;
    r.event_ticks = 8;
    if (!serial(plan(r))) return false;
    r.event_ticks = ~std::uint64_t{0};
    if (!serial(plan(r))) return false;
    r = base;
    r.router.ticks = 0;
    if (plan(r).window != Window::routed_only) return false;
    r.shared_expert.ticks = 0;
    if (!serial(plan(r))) return false;
    r.router.ticks = ~std::uint64_t{0};
    if (plan(r).valid) return false;
    r.routed_moe.ticks = 0;
    if (!serial(plan(r))) return false;
    r.shared_expert.ticks = 1;
    return !plan(r).valid && serial(plan({}));
}

static_assert(check_windows());
static_assert(check_limits());

// Synthetic prefill fixtures. Scale work by rows and active expert
// assignments. These exercise scheduling arithmetic, not device timings.
constexpr bool shape(unsigned rows, unsigned top_k, bool reuse_router_scratch) {
    Request r = base;
    r.router.ticks = rows;
    r.shared_expert.ticks = 2ULL * rows;
    r.routed_moe.ticks = std::uint64_t{rows} * top_k;
    if (reuse_router_scratch) r.router.writes |= high;
    const auto p = plan(r);
    return p.window == (reuse_router_scratch ? Window::routed_only : Window::both) &&
           p.serial_ticks == (top_k + 3ULL) * rows &&
           p.critical_ticks == (top_k + 1ULL) * rows + 1;
}
static_assert(shape(2048, 8, false));  // CUDA
static_assert(shape(512, 6, true));    // HIP

// Enumerate none/read/write/read+write on one ID and all independence flags.
bool exhaustive() {
    for (unsigned i = 0; i < 512; ++i) {
        Request r = base;
        Stage* stages[] = {&r.router, &r.shared_expert, &r.routed_moe};
        for (unsigned j = 0; j < 3; ++j) {
            const unsigned mode = i >> (2 * j);
            stages[j]->reads = mode & 1U;
            stages[j]->writes = (mode >> 1) & 1U;
            stages[j]->independent = (i & (64U << j)) != 0;
        }
        const auto safe = [i](unsigned shift) {
            const unsigned shared = (i >> 2) & 3U;
            const unsigned other = (i >> shift) & 3U;
            return !shared || !other || (shared == 1 && other == 1);
        };
        const bool a = safe(0) && (i & 192U) == 192U;
        const bool c = safe(4) && (i & 384U) == 384U;
        const auto p = plan(r);
        if (p.router_conflicts != !safe(0) || p.routed_conflicts != !safe(4) ||
            p.window != (a ? (c ? Window::both : Window::router_only)
                           : (c ? Window::routed_only : Window::serial))) {
            std::printf("Failed combination %u\n", i);
            return false;
        }
    }
    return true;
}
}  // namespace

int main() {
    if (!exhaustive()) return 1;
    std::puts("PASS: constexpr cases and 512 access/flag combinations");
}
