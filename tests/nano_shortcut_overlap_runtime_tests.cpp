#include "strix/models/nemochonk/nano_shortcut_overlap_runtime.hpp"
#include "strix/cuda/core/shortcut_overlap_cuda.cuh"
#include "strix/hip/core/shortcut_overlap_hip.cuh"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {
using namespace strix::nemochonk::shortcut;
using Scratch = strix::exec::ShortcutScratch;

void check(bool ok) {
    if (!ok) throw std::logic_error("Nano overlap runtime");
}

void configure(const char* value) {
    constexpr auto key = "STRIX_NANO_SHORTCUT_OVERLAP";
#ifdef _WIN32
    check(_putenv_s(key, value) == 0);
#else
    check((*value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
}

struct Backend {
    using Stream = unsigned;
    using Event = unsigned;
    using Report = strix::cuda::core::ShortcutProbeReport;
    struct Options { bool mask_decode = false; };
    static inline SideArena arena;
    static inline bool capture{}, supported{}, concurrent{};
    static inline unsigned creates{}, probes{}, events{}, allocations{}, drains{};
    static inline std::string log;

    static bool outside_capture(Stream s) { return s == 1 && !capture; }
    static bool create_stream(Stream& s, Options o) {
        ++creates;
        check(o.mask_decode);
        if (!supported) return false;
        s = 2;
        return true;
    }
    static bool allocate(void*& p, std::size_t n) {
        check(n == sizeof(arena));
        ++allocations;
        p = &arena;
        return true;
    }
    static bool create_event(Event& e) { e = ++events; return true; }
    static Report hw_queue_probe(Stream main, Stream side, Scratch a) {
        check(main == 1 && side == 2 && a.data == &arena);
        ++probes;
        return {2, concurrent ? 2U : 1U, concurrent};
    }
    static void record(Stream s, Event e) { check(s == e); log += 'R'; }
    static void wait(Stream s, Event e) { check(s + e == 3); log += 'W'; }
    static void drain(Stream) { ++drains; }
    static void destroy_stream(Stream) {}
    static void destroy_event(Event) { --events; }
    static void release(void*) { --allocations; }
};

using Runner = BasicShortcutOverlapRunner<Backend>;
struct Ops : Runner::EventOps {
    bool fail = false;
    void router(unsigned s, const float*, Scratch a) {
        check(s == 2 && a.data == &Backend::arena);
        Backend::log += 'r';
        if (fail) throw std::runtime_error("enqueue");
    }
    void latent_down(unsigned, const float*, Scratch) { Backend::log += 'd'; }
    void route(unsigned, Scratch) { Backend::log += 't'; }
    void experts(unsigned, Scratch) { Backend::log += 'e'; }
    void combine(unsigned, Scratch) { Backend::log += 'c'; }
    void latent_up(unsigned, Scratch) { Backend::log += 'u'; }
    void mixer(unsigned, Scratch) { Backend::log += 'm'; }
    void shared_ffn(unsigned, Scratch) { Backend::log += 's'; }
    void hc_write_add(unsigned, Scratch, Scratch) { Backend::log += 'H'; }
};
} // namespace

int main() {
    float x{};
    std::byte tmp[sizeof(SideArena::x16)]{};
    const Scratch mixer{&x, sizeof(x)}, x16{tmp, sizeof(tmp)};
    Ops ops;
    for (auto value : {"", "0", "1tail", "true", "on", "yes"}) {
        configure(value);
        Runner off;
        check(!off.init(1, mixer, x16));
        check(!off.try_layer(3, 1, 1, &x, ops));
    }
    configure("1");
    const auto mask = Binding{}.mask("gfx1151", 20);
    check(mask.side_wgps == 16 && mask.reserved_wgps == 4);
    check(strix::hip::core::shortcut_cu_mask(mask) ==
          std::vector<std::uint32_t>{0xffffff00U, 0xffU});

    Runner runner;
    Backend::capture = true;
    check(!runner.init(1, mixer, x16) && Backend::creates == 0);
    Backend::capture = false;
    check(!runner.init(1, mixer, x16) && Backend::probes == 0);
    Backend::supported = true;
    check(!runner.init(1, mixer, x16) && runner.probe().distinct_hw_queues == 1);
    check(!runner.try_layer(3, 1, 1, &x, ops));
    check(!Backend::events && !Backend::allocations && Backend::drains == 2);
    Backend::concurrent = true;
    check(runner.init(1, mixer, x16));
    Backend::capture = true;
    check(!runner.try_layer(3, 1, 1, &x, ops));
    Backend::capture = false;
    check(!runner.try_layer(0, 1, 1, &x, ops));
    check(!runner.try_layer(3, 2, 1, &x, ops));
    check(!runner.try_layer(3, 1, 5, &x, ops));
    check(Backend::log.empty());
    for (unsigned tokens : {1U, 4U}) {
        check(runner.try_layer(3, 1, tokens, &x, ops));
        check(Backend::log == "RWrdtecuRmsWH");
        Backend::log.clear();
    }
    check(Backend::probes == 2 && Backend::allocations == 1);
    ops.fail = true;
    try {
        (void)runner.try_layer(3, 1, 1, &x, ops);
        return 1;
    } catch (const std::runtime_error&) {
        check(!runner.ready() && Backend::drains == 4 && Backend::log == "RWr");
        check(!Backend::events && !Backend::allocations);
    }
}
