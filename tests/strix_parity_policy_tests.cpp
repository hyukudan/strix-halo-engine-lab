#include "strix/serve/strix_parity_policy.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace strix::serve;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// This standalone test changes only its own process environment.
void interleave(const char* value) {
#ifdef _WIN32
    check(_putenv_s("STRIX_BATCH_INTERLEAVE", value) == 0, "cannot set test environment");
#else
    check((*value ? setenv("STRIX_BATCH_INTERLEAVE", value, 1) : unsetenv("STRIX_BATCH_INTERLEAVE")) == 0,
          "cannot set test environment");
#endif
}

void rejects(const StrixParityOptions& options, std::string_view expected) {
    try {
        (void)resolve_strix_parity(options);
    } catch (const std::invalid_argument& error) {
        if (expected == error.what()) return;
        throw std::runtime_error(std::string("unexpected reason: ") + error.what());
    }
    throw std::runtime_error("expected rejection: " + std::string(expected));
}

void defaults(const char* value, bool enabled) {
    interleave(value);
    const auto cli = resolve_strix_parity();
    const auto http = resolve_strix_parity(StrixParityOptions{});
    check(cli == http && cli == StrixParityPolicy{enabled, 8, 16, 16}, "default policy mismatch");
}

void packed() {
    StrixParityOptions o;
    o.slots = 16;
    o.group_rows = 48;
    check(resolve_strix_parity(o).prefill_chunk == 48, "group cap");
    o.group_rows = 128;
    check(resolve_strix_parity(o).prefill_chunk == 64, "prefill cap");
    o.group_rows = 8;
    check(resolve_strix_parity(o).prefill_chunk == 16, "packed floor");
    o.paged_kv = false;
    check(resolve_strix_parity(o).prefill_chunk == 64, "linear window");
    o.prefill_rows = 8;
    check(resolve_strix_parity(o).prefill_chunk == 16, "linear floor");
    o.prefill_rows = 0;
    rejects(o, "--prefill-rows must be positive");
    o.prefill_rows = 64;
    constexpr auto slots = "--slots must be between 1 and min(--packed-rows, 32)";
    o.slots = 0;
    rejects(o, slots);
    o.slots = 17;
    rejects(o, slots);
    o.packed_rows = 64;
    o.slots = 32;
    check(resolve_strix_parity(o).slot_limit == 32, "slot ceiling");
    o.slots = 33;
    rejects(o, slots);
}

void pairs() {
    StrixParityOptions o;
    o.slots = 1;
    o.draft = false;
    o.paged_kv = false;
    o.tp_pair = true;
    constexpr auto rates = "--tp-pair requires --tp-rates G0,G1 without a layer cut";
    rejects(o, rates);
    o.tp_rates = {1, 2};
    check(resolve_strix_parity(o).slot_limit == 1, "native pair capacity");
    const auto valid = o;
    o.tp_pair = false;
    rejects(o, "--tp-rates requires --tp-pair");
    o = valid;
    o.pair_cut = 4;
    rejects(o, rates);
    o = valid;
    o.vision = true;
    rejects(o, "--vision is supported on the single-device packed serve route only");
    o = valid;
    constexpr auto invalid = "--tp-rates requires two positive finite rates in GB/s";
    o.tp_rates = {1};
    rejects(o, invalid);
    o.tp_rates = {0, 1};
    rejects(o, invalid);
    o.tp_rates = {1, std::numeric_limits<double>::infinity()};
    rejects(o, invalid);
    constexpr auto native = "native --tp-pair requires --slots 1 --linear-kv --no-draft "
                            "and the native packed width, without an MTP asset";
    o = valid;
    o.slots = 2;
    rejects(o, native);
    o = valid;
    o.paged_kv = true;
    rejects(o, native);
    o = valid;
    o.draft = true;
    rejects(o, native);
    o = valid;
    o.packed_rows = 32;
    rejects(o, native);
    o = valid;
    o.mtp_asset = true;
    rejects(o, native);
    o.looped = true;
    o.draft = true;
    check(resolve_strix_parity(o).slot_limit == 1, "looped TP permits serial drafts");
    o.vision = true;
    rejects(o, "--vision is supported on the single-device packed serve route only");

    o = {};
    o.pair_cut = 4;
    o.slots = 1;
    constexpr auto layer = "the layer pair needs two or more slots and paged KV";
    rejects(o, layer);
    o.slots = 2;
    check(resolve_strix_parity(o).slots == 2, "layer pair capacity");
    o.paged_kv = false;
    rejects(o, layer);
}
}  // namespace

int main() try {
    defaults("", true);
    defaults("0", false);
    defaults("1", true);
    check(StrixParityOptions{}.draft, "drafts must default on");
    check(batch_interleave(nullptr) && batch_interleave(""), "automatic interleave");
    check(!batch_interleave(nullptr, false) && batch_interleave("1", false), "sequential override");
    check(!batch_interleave("0"), "lockstep opt-out");
    interleave("1tail");
    rejects({}, "STRIX_BATCH_INTERLEAVE must be 0 or 1");
    defaults("", true);
    packed();
    pairs();
    std::cout << "Strix parity policy tests passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
