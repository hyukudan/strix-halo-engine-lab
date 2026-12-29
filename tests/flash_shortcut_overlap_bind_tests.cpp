#include "strix/models/nemochonk/flash_shortcut_overlap_bind.hpp"
#include "hip/core/hw_queue_probe.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {
using namespace strix::nemochonk::flash_shortcut;
using Scratch = strix::exec::ShortcutScratch;
using Queue = strix::exec::ShortcutSideQueue<unsigned, unsigned>;

void check(bool pass) {
    if (!pass) throw std::logic_error("Flash shortcut contract");
}

struct Trace {
    const Queue& q;
    const float* input;
    std::string log;

    void record(unsigned s, unsigned e) {
        check(s == e && s < 2);
        log += s ? 'F' : 'R';
    }
    void wait(unsigned s, unsigned e) {
        check(s < 2 && e == 1 - s);
        log += s ? 'W' : 'J';
    }
    void step(unsigned s, Scratch a, char op) {
        check(s == 1 && a.data == q.routed.data && a.bytes >= sizeof(SideArena));
        log += op;
    }
    void router(unsigned s, const float* x, Scratch a) {
        check(x == input);
        step(s, a, 'r');
    }
    void latent_down(unsigned s, const float* x, Scratch a) {
        check(x == input);
        step(s, a, 'd');
    }
    void route(unsigned s, Scratch a) { step(s, a, 't'); }
    void experts(unsigned s, Scratch a) { step(s, a, 'e'); }
    void combine(unsigned s, Scratch a) { step(s, a, 'c'); }
    void latent_up(unsigned s, Scratch a) { step(s, a, 'u'); }
    void mixer(unsigned s, Scratch a) {
        check(!s && a.data == q.mixer.data);
        log += 'm';
    }
    void shared_ffn(unsigned s, Scratch a) {
        check(!s && a.data == q.mixer.data);
        log += 's';
    }
    void hc_write_add(unsigned s, Scratch a, Scratch b) {
        check(!s && a.data == q.mixer.data && b.data == q.routed.data);
        log += 'H';
    }
};
} // namespace

int main() {
#ifdef _WIN32
    check(_putenv_s("STRIX_FLASH_SHORTCUT_OVERLAP", "") == 0);
#else
    check(unsetenv("STRIX_FLASH_SHORTCUT_OVERLAP") == 0);
#endif
    check(!Binding{}.enabled);
#ifdef _WIN32
    check(_putenv_s("STRIX_FLASH_SHORTCUT_OVERLAP", "1") == 0);
#else
    check(setenv("STRIX_FLASH_SHORTCUT_OVERLAP", "1", 1) == 0);
#endif
    const Binding on{};
    check(on.enabled);
    check(Binding{false}.mask("gfx1151", 20).words.empty());
    const auto mask = on.mask("gfx1151", 20);
    check(mask.side_wgps == 16 && mask.reserved_wgps == 4);
    check(mask.words.size() == 1 && mask.words.front() == 0xffff0U);
    check(strix::exec::ShortcutWgpPolicy{mask.side_wgps}.valid(20));
    check(on.mask("unknown", 20).words.empty());

    static SideArena side;
    static_assert(sizeof(side.x16) == 4 * 5632 * 2);
    static_assert(sizeof(side.act) == 4 * 10 * 7168 * sizeof(float));
    std::byte main_tmp[sizeof(side.x16)]{}, mixer[256]{};
    const Scratch x16{main_tmp, sizeof(main_tmp)};
    Queue q{0, 1, 0, 1, {mixer, sizeof(mixer)}, {&side, sizeof(side)}};
    float input[4 * 5632]{};
    Trace trace{q, input, {}};
    auto probe = strix::hip::core::analyze_stream_intervals({1, 2}, {10, 11});
    const auto attempt = [&](Scratch tmp) {
        return on.try_layer(5, 1, 4, q, tmp, probe, input, trace);
    };
    check(!Binding{false}.try_layer(5, 1, 4, q, x16, probe, input, trace));
    check(!on.try_layer(92, 1, 4, q, x16, probe, input, trace));
    check(!attempt({side.x16, sizeof(side.x16)}));
    check(!attempt({side.up + 1, sizeof(float)}));
    check(!attempt({}));
    check(!on.try_layer(5, 1, 4, q, x16, probe, side.up, trace));
    check(!on.try_layer(5, 2, 1, q, x16, probe, input, trace));
    check(!on.try_layer(5, 1, 5, q, x16, probe, input, trace));
    q.routed.data = side.x16 + 1;
    check(!attempt(x16));
    q.routed.data = &side;
    --q.routed.bytes;
    check(!attempt(x16));
    ++q.routed.bytes;
    const auto original = q.mixer;
    q.mixer = {side.act, sizeof(side.act)};
    check(!attempt(x16));
    q.mixer = original;
    probe.hip_error_code = 1;
    check(!attempt(x16));
    probe.hip_error_code = 0;
    probe.concurrent = false;
    check(!attempt(x16));
    check(trace.log.empty());
    probe.concurrent = true;

    constexpr unsigned producers[] = {
        5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37, 40, 42, 44,
        47, 49, 51, 53, 56, 58, 60, 63, 65, 67, 70, 72, 74, 77, 79, 81, 84, 86};
    static_assert(std::size(producers) == 36 && pattern.size() == 92);
    for (unsigned t = 1; t <= 4; ++t) {
        unsigned count = 0;
        for (unsigned i = 0; i < pattern.size(); ++i) {
            const bool moe = count < std::size(producers) && producers[count] == i;
            check(on.try_layer(i, 1, t, q, x16, probe, input, trace) == moe);
            check(trace.log == (moe ? "RWrdtecuFmsJH" : ""));
            trace.log.clear();
            if (moe) ++count;
        }
        check(count == 36);
    }
}
