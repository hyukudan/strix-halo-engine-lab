#include "strix/cuda/core/shortcut_overlap_cuda.cuh"
#include "strix/hip/core/shortcut_overlap_hip.cuh"
#include "strix/models/nemochonk/nano_shortcut_overlap_bind.hpp"

#include <cstdlib>
#include <string>

namespace {
void check(bool value) {
    if (!value) std::abort();
}

using Arena = strix::nemochonk::shortcut::SideArena;
using Scratch = strix::exec::ShortcutScratch;
struct Fake {
    using Stream = int;
    using Event = int;
    using Report = strix::cuda::core::ShortcutProbeReport;
    struct Options {};
    static inline Arena storage{};
    static inline std::string trace;
    static inline unsigned events{};
    static inline bool fail_second{};
    static inline Report result{};

    static bool create_stream(int& s, Options) { s = 2; return true; }
    static bool allocate(void*& p, std::size_t n) {
        check(n == sizeof(storage));
        p = &storage;
        return true;
    }
    static bool create_event(int& e) {
        if (events && fail_second) return false;
        e = static_cast<int>(++events);
        return true;
    }
    static Report hw_queue_probe(int a, int b, Scratch scratch) {
        check(a == 1 && b == 2 && scratch.data == &storage);
        trace += 'P';
        return result;
    }
    static void record(int s, int e) { check(s == e); trace += 'R'; }
    static void wait(int s, int e) { check(s != e); trace += 'W'; }
    static void drain(int s) { trace += s == 2 ? 'S' : 'M'; }
    static void destroy_event(int) { --events; trace += 'E'; }
    static void release(void* p) { check(p == &storage); trace += 'F'; }
    static void destroy_stream(int s) { check(s == 2); trace += 'D'; }
};

using Device = strix::exec::ShortcutOverlapDevice<Fake, Arena>;
struct Ops : Device {
    void router(int, const float*, Scratch) { Fake::trace += 'r'; }
    void latent_down(int, const float*, Scratch) {}
    void route(int, Scratch) {}
    void experts(int, Scratch) {}
    void combine(int, Scratch) {}
    void latent_up(int, Scratch) {}
    void mixer(int, Scratch) { Fake::trace += 'm'; }
    void shared_ffn(int, Scratch) {}
    void hc_write_add(int, Scratch, Scratch) { Fake::trace += 'h'; }
};
} // namespace

int main() {
    using namespace strix;
    using cuda::core::shortcut_intervals;
    check(!shortcut_intervals(0, 100, 86, 186).concurrent);
    check(!shortcut_intervals(0, 0, 0, 100).ok());
    const auto mask = hip::plan_wgp_stream_mask("gfx1151", 20, hip::StreamPhase::decode);
    check(mask.side_wgps == 16);
    check(hip::core::shortcut_cu_mask(mask) == std::vector<std::uint32_t>{0xffffff00U, 0xffU});
    check(hip::core::shortcut_cu_mask({}).empty());

    float shortcut{}, tmp{};
    Scratch mixer{&shortcut, sizeof(shortcut)}, x16{&tmp, sizeof(tmp)};
    {
        Ops ops;
        check(!ops.init(1, mixer, {&Fake::storage, sizeof(Arena)}));
        check(Fake::trace == "SMFD");
        Fake::trace.clear();
        Fake::fail_second = true;
        check(!ops.init(1, mixer, x16));
        check(Fake::trace == "SMEFD");
        Fake::trace.clear();
        Fake::fail_second = false;
        Fake::result = shortcut_intervals(0, 100, 100, 200);
        check(!ops.init(1, mixer, x16) && !ops.ready());
        check(Fake::trace == "PSMEEFD");
        Fake::trace.clear();
        Fake::result = shortcut_intervals(0, 100, 25, 125);
        check(ops.init(1, mixer, x16));
        check(!ops.queue().try_enqueue(2, 1, ops.probe(), &shortcut, ops));
        check(ops.queue().try_enqueue(1, 4, ops.probe(), &shortcut, ops));
        check(Fake::trace == "PRWrRmWh");
    }
    check(Fake::trace == "PRWrRmWhSMEEFD" && !Fake::events);
}
