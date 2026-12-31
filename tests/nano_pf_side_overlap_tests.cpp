#include "strix/models/nemochonk/nano_pf_side_overlap.hpp"
#include "strix/cuda/core/shortcut_overlap_cuda.cuh"
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {
using Scratch = strix::exec::ShortcutScratch;
void check(bool ok) {
    if (!ok) throw std::logic_error("prefill overlap contract");
}
void configure(const char* value) {
    constexpr auto key = "STRIX_NANO_PF_SIDE_OVERLAP";
#ifdef _WIN32
    check(_putenv_s(key, value) == 0);
#else
    check((*value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
}

std::uint16_t storage[24]{};
Scratch tmp{storage, 16}, act{storage + 8, 8};
std::string trace;
struct Backend {
    using Stream = unsigned;
    using Event = unsigned;
    using Report = strix::cuda::core::ShortcutProbeReport;
    struct Options { bool mask_decode = false; };
    static inline unsigned calls{}, allocations{}, events{}, streams{}, drains{};
    static inline bool fail_event{}, capture{};
    static bool outside_capture(Stream s) { ++calls; return s == 1 && !capture; }
    static bool create_stream(Stream& s, Options o) {
        check(!o.mask_decode);
        ++streams;
        s = 2;
        return true;
    }
    static bool allocate(void*& p, std::size_t n) {
        check(n == 24);
        ++allocations;
        p = storage + 12;
        return true;
    }
    static bool create_event(Event& e) {
        if (fail_event && events == 2) return false;
        e = ++events;
        return true;
    }
    static Report hw_queue_probe(Stream, Stream, Scratch) { return {2, 2, true}; }
    static void record(Stream s, Event e) {
        check(s == (e == 1 ? 1U : 2U));
        trace += " FJL"[e];
    }
    static void wait(Stream s, Event e) {
        check(s == (e == 1 ? 2U : 1U));
        trace += " fjl"[e];
    }
    static void drain(Stream) { ++drains; }
    static void release(void*) { --allocations; }
    static void destroy_event(Event) { --events; }
    static void destroy_stream(Stream) { --streams; }
    static bool clean() { return !events && !allocations && !streams; }
};

struct Ops {
    bool fail{};
    void latent_down(unsigned s, Scratch x) {
        check(s == 2 && x.data == storage + 12 && x.bytes == tmp.bytes);
        check(x.isolated_from(tmp) && x.isolated_from(act));
        trace += 'D';
    }
    void shared_ffn(unsigned s, Scratch x, Scratch y) {
        check(s == 2 && x.data == storage + 12 && y.data == storage + 20);
        check(y.bytes == act.bytes && y.isolated_from(x) && y.isolated_from(tmp) && y.isolated_from(act));
        trace += 'S';
    }
    void router(unsigned s) { check(s == 1); trace += 'R'; }
    void routed_moe(unsigned s) {
        check(s == 1);
        if (fail) throw std::runtime_error("launch");
        trace += 'M';
    }
};
}

int main() {
    // Each letter denotes a launch and each digit its chunk index.
    auto schedule = [](unsigned rows, bool delay) {
        std::string order;
        auto mark = [&](char op, unsigned first, unsigned count) {
            check(first < rows && first % 512U == 0 && count == std::min(512U, rows - first));
            order += op;
            order += std::to_string(first / 512U);
        };
        strix::nemochonk::nano_pf_wy_schedule(rows, 512U, delay,
            [&](unsigned t, unsigned n) { mark('P', t, n); },
            [&](unsigned t, unsigned n) { mark('W', t, n); },
            [&](unsigned t, unsigned n) { mark('S', t, n); });
        return order;
    };
    check(schedule(0, true).empty());
    check(schedule(512, true) == "P0W0S0");
    check(schedule(513, true) == "P0W0P1S0W1S1");
    check(schedule(1536, true) == "P0W0P1S0W1P2S1W2S2");
    check(schedule(1025, false) == "W0S0W1S1W2S2");

    strix::nemochonk::BasicNanoPfSideOverlap<Backend> side;
    Ops ops;
    for (auto value : {"", "0", "10"}) {
        configure(value);
        check(!side.init(1, tmp, act) && !side.try_layer(ops));
        check(!Backend::calls && Backend::clean() && trace.empty());
    }
    configure("1");
    Backend::fail_event = true;
    check(!side.init(1, tmp, act) && Backend::clean() && !side.try_layer(ops));
    Backend::fail_event = false;
    check(side.init(1, tmp, act));
    Backend::capture = true;
    check(!side.try_layer(ops) && trace.empty());
    Backend::capture = false;
    check(side.try_layer(ops) && trace == "FfDLSJRlMj");
    const auto drains = Backend::drains;
    ops.fail = true;
    try {
        (void)side.try_layer(ops);
        return 1;
    } catch (const std::runtime_error&) {
        check(Backend::drains == drains + 2 && Backend::clean() && !side.try_layer(ops));
    }
}
