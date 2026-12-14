// Host tests of the DSpark candidate-chain admission (strix/spec/dspark/markov_cand_gate.hpp): the predicate the device
// kernels and the host share, its equality with the incumbent host decision, the switch, the per-call resolution and the
// draft protocol of the device form (a refused chain writes nothing and is redone with the full chain after the reply),
// which must give the host form's draft in every case. Deterministic, no device.
#include "strix/spec/dspark/markov_cand_gate.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace g = strix::spec::dspark::markov_gate;

namespace {

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

constexpr std::uint32_t kBlock = 5;  // the DS41 drafter's block rows (MiniMax: 7, both <= 8)

// The incumbent host decision of hip_ds41_dspark.hip cand_head: counts = [own block][peer block].
bool incumbent(const std::array<std::uint32_t, 2U * kBlock>& counts, std::uint32_t rows, std::uint32_t C) {
    for (std::uint32_t k = 0; k < rows; ++k)
        if (counts[k] != C || counts[kBlock + k] != C) return false;
    return true;
}

void predicate_basics() {
    constexpr std::uint32_t C = 4096;
    std::array<std::uint32_t, 2U * kBlock> c{};
    c.fill(C);
    expect(g::admitted(c.data(), c.data() + kBlock, kBlock, C), "all rows hold C");
    expect(g::admitted(c.data(), c.data() + kBlock, 0U, C), "nothing chained admits");
    c[3] = g::kRefused;
    expect(!g::admitted(c.data(), c.data() + kBlock, kBlock, C), "own refused row 3");
    expect(g::admitted(c.data(), c.data() + kBlock, 3U, C), "a refused row past the chained rows is not read");
    c.fill(C);
    c[kBlock + 0] = g::kRefused;
    expect(!g::admitted(c.data(), c.data() + kBlock, 1U, C), "peer refused row 0");
    c.fill(C);
    c[1] = C - 1U;
    expect(!g::admitted(c.data(), c.data() + kBlock, kBlock, C), "a short row is refused");
    c.fill(0U);
    expect(!g::admitted(c.data(), c.data() + kBlock, kBlock, 0U), "C = 0 never admits");
    c.fill(g::kRefused);
    expect(!g::admitted(c.data(), c.data() + kBlock, kBlock, g::kRefused), "C = the refusal word never admits");
}

// Every count pattern over {C, refused, C - 1, 0} on both payloads (4^10 patterns) and every depth: the shared predicate
// equals the incumbent host decision.
void predicate_equals_incumbent() {
    constexpr std::uint32_t C = 1024;
    const std::array<std::uint32_t, 4> values = {C, g::kRefused, C - 1U, 0U};
    std::array<std::uint32_t, 2U * kBlock> c{};
    std::uint32_t mismatches = 0, admitted = 0, total = 0;
    for (std::uint32_t code = 0; code < (1U << (2U * 2U * kBlock)); ++code) {
        for (std::uint32_t i = 0; i < 2U * kBlock; ++i) c[i] = values[(code >> (2U * i)) & 3U];
        for (std::uint32_t rows = 1; rows <= kBlock; ++rows) {
            const bool a = g::admitted(c.data(), c.data() + kBlock, rows, C);
            mismatches += a != incumbent(c, rows, C) ? 1U : 0U;
            admitted += a ? 1U : 0U;
            ++total;
        }
    }
    expect(mismatches == 0U, "predicate == incumbent decision on every pattern and depth");
    expect(total == 5U * (1U << 20U), "pattern census");
    // Admitted iff the 2 * rows chained words are all C: sum over rows of 4^(2 * (kBlock - rows)) patterns.
    std::uint32_t want = 0;
    for (std::uint32_t rows = 1; rows <= kBlock; ++rows) want += 1U << (2U * 2U * (kBlock - rows));
    expect(admitted == want, "admitted pattern count");
}

void payload_layout() {
    // ids [rows][C] u32, then counts: the offset hip_ds41_dspark.hip used inline (block_size * C * 4).
    expect(g::payload_counts_offset(4096U, 5U) == 5ULL * 4096ULL * 4ULL, "DS41 counts offset");
    expect(g::payload_counts_offset(1024U, 7U) == 7ULL * 1024ULL * 4ULL, "MiniMax counts offset");
    expect(g::payload_counts_offset(64U * 1024U + 1U, 8U) == 8ULL * (64ULL * 1024ULL + 1ULL) * 4ULL, "no 32-bit wrap");
    static_assert(g::payload_counts_offset(2U, 3U) == 24U);
}

void switch_parse() {
    const char* name = "STRIX_DS41_DSPARK_MARKOV_DEVICE_GATE";
    expect(!g::parse_switch(nullptr, name), "unset = off");
    expect(!g::parse_switch("", name), "empty = off");
    expect(!g::parse_switch("0", name), "0 = off");
    expect(g::parse_switch("1", name), "1 = on");
    for (const char* bad : {"2", "on", "true", "10", " 1", "1 ", "01", "-1"}) {
        bool threw = false;
        try {
            (void)g::parse_switch(bad, name);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, "an invalid value is refused, never switched off silently");
    }
}

void resolution() {
    static_assert(g::resolve(false, true, 1U).form == g::Form::host);
    static_assert(g::resolve(true, true, 1U).form == g::Form::device);
    static_assert(g::resolve(true, false, 1U).form == g::Form::host);
    static_assert(g::resolve(true, true, 2U).form == g::Form::host);
    const auto off = g::resolve(false, true, 1U), full = g::resolve(true, false, 1U), split = g::resolve(true, true, 2U),
               dev = g::resolve(true, true, 1U);
    expect(std::string_view(off.reason) == "off", "reason off");
    expect(std::string_view(full.reason) == "full-chain", "reason full-chain");
    expect(std::string_view(split.reason) == "split-head", "reason split-head");
    expect(std::string_view(dev.reason) == "device", "reason device");
    expect(std::string_view(g::name(g::Form::device)) == "device" && std::string_view(g::name(g::Form::host)) == "host", "form names");
    // The host waits the admission adds inside one call: one per candidate-chain lane in the host form, none on the device.
    for (std::uint32_t lanes : {1U, 2U, 4U, 8U, 16U, 48U}) {
        expect(g::admission_waits(g::Form::host, lanes) == lanes, "host form: one wait per lane");
        expect(g::admission_waits(g::Form::device, lanes) == 0U, "device form: no wait inside the call");
    }
}

// The draft protocol of both forms on a model chain. A "chain" maps the staged block ids to drafted ids; the candidate
// chain and the full chain give different ids (as they may when C is smaller than a half). Host form: decide on the
// host, run one chain. Device form: the gated chain writes only when admitted; after the reply the host tests the
// counts and redoes a refused chain with the full chain. Both must give the same tokens, and a refused chain must leave
// the staged ids intact (the batched pass redoes that lane from them).
struct Lane {
    std::array<std::uint32_t, kBlock + 1U> staged{};
    std::array<std::uint32_t, 2U * kBlock> counts{};
    std::uint32_t depth = kBlock;
};
std::uint32_t cand_pick(std::uint32_t prev, std::uint32_t k) { return (prev * 2654435761U + 17U * k + 1U) % 129280U; }
std::uint32_t full_pick(std::uint32_t prev, std::uint32_t k) { return (prev * 40503U + 31U * k + 7U) % 129280U; }

std::array<std::uint32_t, kBlock + 1U> host_form(const Lane& lane, std::uint32_t C) {
    auto t = lane.staged;
    const bool cand = incumbent(lane.counts, lane.depth, C);
    for (std::uint32_t k = 0; k < lane.depth; ++k) t[k + 1U] = cand ? cand_pick(t[k], k) : full_pick(t[k], k);
    return t;
}
std::array<std::uint32_t, kBlock + 1U> device_form(const Lane& lane, std::uint32_t C, bool& redone, bool& staged_intact) {
    auto t = lane.staged;
    // enqueue: every gated step tests the payload counts on the device; nothing is written when refused
    for (std::uint32_t k = 0; k < lane.depth; ++k)
        if (g::admitted(lane.counts.data(), lane.counts.data() + kBlock, lane.depth, C)) t[k + 1U] = cand_pick(t[k], k);
    staged_intact = t == lane.staged;
    // after the reply's wait: the pinned counts decide whether to redo
    redone = !g::admitted(lane.counts.data(), lane.counts.data() + kBlock, lane.depth, C);
    if (redone)
        for (std::uint32_t k = 0; k < lane.depth; ++k) t[k + 1U] = full_pick(t[k], k);
    return t;
}

void protocol() {
    constexpr std::uint32_t C = 4096, noise = 128799;
    std::uint32_t seed = 12345U, refused = 0, admitted = 0;
    for (std::uint32_t trial = 0; trial < 20000; ++trial) {
        Lane lane;
        seed = seed * 1664525U + 1013904223U;
        lane.staged = {seed % 129280U, noise, noise, noise, noise, 0U};
        lane.depth = 1U + (seed >> 8U) % kBlock;
        lane.counts.fill(C);
        if ((seed >> 16U) % 4U == 0U) lane.counts[(seed >> 20U) % (2U * kBlock)] = g::kRefused;  // a nonfinite logit somewhere
        bool redone = false, intact = false;
        const auto d = device_form(lane, C, redone, intact);
        expect(d == host_form(lane, C), "device form == host form");
        for (const auto id : d) expect(id < 129280U, "every token id inside the vocabulary");
        if (redone) {
            expect(intact, "a refused chain leaves the staged ids intact");
            ++refused;
        } else {
            ++admitted;
        }
    }
    expect(refused > 1000U && admitted > 1000U, "both protocol branches exercised");
}

}  // namespace

int main() {
    predicate_basics();
    predicate_equals_incumbent();
    payload_layout();
    switch_parse();
    resolution();
    protocol();
    if (failures != 0) {
        std::fprintf(stderr, "dspark markov gate tests: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("dspark markov gate tests: OK\n");
    return EXIT_SUCCESS;
}
