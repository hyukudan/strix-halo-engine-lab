#include "strix/exec/shortcut_side_queue.hpp"
#include "hip/core/hw_queue_probe.hpp"

#include <array>
#include <stdexcept>
#include <string_view>

namespace {
using strix::exec::ShortcutScratch;
using strix::hip::core::analyze_stream_intervals;
using Queue = strix::exec::ShortcutSideQueue<unsigned, unsigned>;

void check(bool ok) {
    if (!ok) throw std::logic_error("shortcut queue contract violation");
}

// Replay FIFO and event edges as vector clocks. Equal expected clocks prove
// both required dependencies and absence of an extra mixer/routed edge.
using Clock = std::array<unsigned, 2>;
struct Trace {
    const Queue& q;
    const float* input;
    Clock streams[2]{};
    Clock events[2]{};
    unsigned layers = 0;
    unsigned stage = 0;
    bool mixed = false;

    void record(unsigned s, unsigned e) {
        check(s == e && s < 2);
        if (s == 0) {
            check(stage == 0 && !mixed);
            check((streams[0] == Clock{layers * 5, layers * 8}));
        } else {
            check(stage == 6);
        }
        ++streams[s][s];
        events[e] = streams[s];
    }

    void wait(unsigned s, unsigned e) {
        check(s < 2 && e == 1 - s);
        if (s == 1) check((events[e] == Clock{layers * 5 + 1, layers * 8}));
        else check((events[e] == Clock{layers * 5 + 1, layers * 8 + 8}));
        streams[s][e] = events[e][e];
        ++streams[s][s];
    }

    void step(unsigned s, ShortcutScratch a, unsigned expected) {
        check(s == 1 && a.data == q.routed.data && a.bytes == q.routed.bytes);
        check(stage == expected);
        check((streams[s] == Clock{layers * 5 + 1, layers * 8 + 1 + stage}));
        ++stage;
        ++streams[s][s];
    }

    void router(unsigned s, const float* x, ShortcutScratch a) {
        check(x == input);
        step(s, a, 0);
    }
    void latent_down(unsigned s, const float* x, ShortcutScratch a) {
        check(x == input);
        step(s, a, 1);
    }
    void route(unsigned s, ShortcutScratch a) { step(s, a, 2); }
    void experts(unsigned s, ShortcutScratch a) { step(s, a, 3); }
    void combine(unsigned s, ShortcutScratch a) { step(s, a, 4); }
    void latent_up(unsigned s, ShortcutScratch a) { step(s, a, 5); }

    void mixer(unsigned s, ShortcutScratch a) {
        check(s == 0 && a.data == q.mixer.data && !mixed);
        check((streams[s] == Clock{layers * 5 + 1, layers * 8}));
        mixed = true;
        ++streams[s][s];
    }
    void shared_ffn(unsigned s, ShortcutScratch a) {
        check(s == 0 && a.data == q.mixer.data && mixed);
        check((streams[s] == Clock{layers * 5 + 2, layers * 8}));
        ++streams[s][s];
    }
    void hc_write_add(unsigned s, ShortcutScratch a, ShortcutScratch b) {
        check(s == 0 && a.data == q.mixer.data && b.data == q.routed.data);
        check((streams[s] == Clock{layers * 5 + 4, layers * 8 + 8}));
        ++streams[s][s];
        ++layers;
        stage = 0;
        mixed = false;
    }
};
} // namespace

int main() {
    using strix::exec::ShortcutWgpPolicy;
    static_assert(ShortcutWgpPolicy{}.valid(20));
    static_assert(ShortcutWgpPolicy{16}.valid(20));
    static_assert(!ShortcutWgpPolicy{16}.valid(16));

    auto probe = analyze_stream_intervals({1, 2}, {10, 11});
    const auto serial = analyze_stream_intervals({1, 11}, {10, 20});
    check(probe.concurrent && probe.distinct_hw_queues == 2 && probe.max_overlap_cycles == 8);
    check(!serial.concurrent && serial.distinct_hw_queues == 1);
    check(!analyze_stream_intervals({0, 100}, {100, 200}, 0.0).concurrent);
    check(analyze_stream_intervals({0, 85}, {100, 185}).concurrent);
    check(!analyze_stream_intervals({0, 86}, {100, 186}).concurrent);
    const auto backward = analyze_stream_intervals({1258, 1032}, {5, 4});
    check(!backward.concurrent && backward.note.find("backward") != std::string::npos);
    check(!analyze_stream_intervals({1210, 1108}, {32, 5}).concurrent);
    check(!analyze_stream_intervals({0, 1, UINT64_MAX - 2}, {10, 11, 3}).concurrent);
    check(!analyze_stream_intervals({0, 1, 2}, {10, 11, 2}).concurrent);
    check(!analyze_stream_intervals({0, 1, 2}, {10, 11}).concurrent);
    check(!analyze_stream_intervals({0, 1}, {10, 10}, 0.15, 10).concurrent);
    float shortcut[4]{};
    std::byte arena[128]{};
    Queue q{0, 1, 0, 1, {arena, 64}, {arena + 64, 64}};
    for (unsigned t = 1; t <= 4; ++t) {
        Trace trace{q, shortcut};
        for (unsigned l = 0; l < 40; ++l)
            check(q.try_enqueue(1, t, probe, shortcut, trace));
        check(trace.layers == 40);
    }

    Trace idle{q, shortcut};
    check(!q.try_enqueue(1, 1, backward, shortcut, idle));
    check(!q.try_enqueue(1, 1, serial, shortcut, idle));
    check(!q.try_enqueue(2, 1, probe, shortcut, idle));
    check(!q.try_enqueue(1, 0, probe, shortcut, idle));
    check(!q.try_enqueue(1, 5, probe, shortcut, idle));
    auto bad = q;
    bad.side = q.main;
    check(!bad.try_enqueue(1, 1, probe, shortcut, idle));
    bad = q;
    bad.routed_done = q.shortcut_ready;
    check(!bad.try_enqueue(1, 1, probe, shortcut, idle));
    bad = q;
    bad.routed.data = arena + 63;
    check(!bad.try_enqueue(1, 1, probe, shortcut, idle));
    bad.routed = q.mixer;
    check(!bad.try_enqueue(1, 1, probe, shortcut, idle));
    probe.hip_error_code = 1;
    check(!q.try_enqueue(1, 1, probe, shortcut, idle));
    check(idle.streams[0] == Clock{} && idle.streams[1] == Clock{});
}
