#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_MOE_STREAM_HD __host__ __device__
#else
#define STRIX_MOE_STREAM_HD
#endif

namespace strix::moe::prefill_stream {

// Bit i names workspace ID i (0..63) across both streams. Declare every
// access, including temporaries, and give aliases the same ID. Zero means
// no access. A read-modify-write must at least appear in writes.
struct Stage {
    std::uint64_t ticks = 0;
    std::uint64_t reads = 0;
    std::uint64_t writes = 0;
    bool independent = false;  // May execute concurrently with the other branch.
};

struct Request {
    Stage router, shared_expert, routed_moe;
    bool enable = false;
    std::uint64_t event_ticks = 0;  // Total fork + join cost in stage units.
};

enum class Window { serial, router_only, routed_only, both };
enum class Stream { primary, auxiliary };
enum class Point { input_ready, router_done, shared_start, shared_done, routed_start, combine };

struct Edge {
    Stream record_stream;
    Point after;
    Stream wait_stream;
    Point before;
};

struct Plan {
    Window window = Window::serial;
    Edge edges[2]{};  // Fork then join. No events in serial order.
    unsigned edge_count = 0;
    std::uint64_t router_conflicts = 0;
    std::uint64_t routed_conflicts = 0;
    std::uint64_t serial_ticks = 0;
    std::uint64_t critical_ticks = 0;
    double speedup = 1.0;
    bool valid = true;  // False if the serial duration is unrepresentable.
};

[[nodiscard]] STRIX_MOE_STREAM_HD constexpr std::uint64_t conflicts(
    const Stage& a, const Stage& b) noexcept {
    return (a.writes & (b.reads | b.writes)) | (a.reads & b.writes);
}

// Serial order is router -> shared -> routed -> combine. Only shared
// moves to auxiliary. Even a zero-tick stage requires ordering if unsafe.
// The prediction excludes common input/combine work and assumes no contention.
[[nodiscard]] STRIX_MOE_STREAM_HD constexpr Plan plan(const Request& r) noexcept {
    Plan p{};
    const Stage& a = r.router;
    const Stage& b = r.shared_expert;
    const Stage& c = r.routed_moe;
    p.router_conflicts = conflicts(a, b);
    p.routed_conflicts = conflicts(c, b);

    constexpr auto limit = ~std::uint64_t{0};
    if (a.ticks > limit - b.ticks || c.ticks > limit - a.ticks - b.ticks) {
        p.valid = false;
        return p;
    }
    p.serial_ticks = a.ticks + b.ticks + c.ticks;
    p.critical_ticks = p.serial_ticks;
    if (!r.enable || !b.independent) return p;

    const bool router = a.independent && !p.router_conflicts && a.ticks != 0;
    const bool routed = c.independent && !p.routed_conflicts && c.ticks != 0;
    const auto parallel = (router ? a.ticks : 0) + (routed ? c.ticks : 0);
    const auto hidden = parallel < b.ticks ? parallel : b.ticks;
    if (hidden <= r.event_ticks) return p;

    p.window = router ? (routed ? Window::both : Window::router_only) : Window::routed_only;
    p.edges[0] = {Stream::primary, router ? Point::input_ready : Point::router_done,
                  Stream::auxiliary, Point::shared_start};
    p.edges[1] = {Stream::auxiliary, Point::shared_done, Stream::primary,
                  routed ? Point::combine : Point::routed_start};
    p.edge_count = 2;
    p.critical_ticks -= hidden - r.event_ticks;
    p.speedup = static_cast<double>(p.serial_ticks) / static_cast<double>(p.critical_ticks);
    return p;
}

}  // namespace strix::moe::prefill_stream

#undef STRIX_MOE_STREAM_HD
