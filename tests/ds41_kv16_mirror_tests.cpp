// strix/ds41_kv16_mirror.hpp: the DS41 prefill converts a KV source's compressed entries to their BF16 mirror once
// per (source layer, entry count) instead of once per reading layer, and every flash layer still reads the bytes the
// per-layer conversion would have written.
//
// The model below is the prefill's walk (hip_deepseek41_prefill.hip, Op::attention): a layer that owns a compressed
// cache first writes its entries (its compressor, or the entries received from the peer rank), then every flash layer
// with compressed keys asks for the mirror of its KV source over the sequence's entries so far, then reads it. The
// cache and the mirror are modelled as words; a mirror word is a pure function of the cache word, as the kernel's.
//  1. reuse on == reuse off, word for word, at every reading layer: fresh runs, odd lengths, extends, a group pass
//     (one mirror per member), an imported state, a run abandoned half way and started again, the suffix cone
//     (layers that do not run), flash on a layer range that excludes a source;
//  2. the conversions are one per source and member on a full run (4 of 38 on the released plan);
//  3. negative controls that must differ: no invalidation when the source's cache is written, and a mirror keyed by
//     the entry count alone.
#include "strix/ds41_kv16_mirror.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using strix::ds41::Kv16Mirror;

int failures = 0;
void check(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", why);
    ++failures;
}

constexpr std::uint32_t kLayers = 40;
struct Role { std::uint32_t ratio = 0; std::int32_t kv_source = -1; bool owns_kv = false; };
// the released checkpoint's plan (ds41::attn::released_plan): sources 2, 8, 14, 20; ratio 2 below layer 20, then 1
std::array<Role, kLayers> released_roles() {
    std::array<Role, kLayers> roles{};
    std::int32_t kv = -1;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        roles[l].ratio = l < 2U ? 0U : l < 20U ? 2U : 1U;
        if (l == 2U || l == 8U || l == 14U || l == 20U) kv = static_cast<std::int32_t>(l);
        if (roles[l].ratio == 0U) continue;
        roles[l].kv_source = kv;
        roles[l].owns_kv = kv == static_cast<std::int32_t>(l);
    }
    return roles;
}

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33U;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33U;
    return x;
}
// the BF16 image of a cache word (any pure function of it)
std::uint64_t image(std::uint64_t word) { return mix(word ^ 0x6b7631364d697272ULL); }

enum class Policy { per_layer, reuse, no_invalidation, entries_only };

struct Sequence {
    std::array<std::vector<std::uint64_t>, kLayers> cache;  // the KV sources' entries
    std::vector<std::uint64_t> mirror;
    Kv16Mirror held;
    std::uint32_t held_entries_only = 0xFFFFFFFFU;  // the entries_only control's key
    std::uint32_t rows = 0;
};

struct Run {
    std::uint32_t rows = 0;                  // rows this run adds
    std::uint32_t flash_first = 0, flash_end = kLayers;
    std::uint32_t stop_before = kLayers;     // an abandoned run stops before this layer
    std::array<bool, kLayers> skip{};        // layers whose attention step does not run (never a source's)
};

struct Trace {
    std::vector<std::uint64_t> read;  // every word every flash layer read, in order
    std::uint32_t conversions = 0;
};

void run_once(Sequence& s, const Run& r, Policy policy, std::uint64_t salt, Trace& t) {
    const auto roles = released_roles();
    s.held.invalidate();  // run_from's first statement on the mirrors
    s.held_entries_only = 0xFFFFFFFFU;
    const std::uint32_t total = s.rows + r.rows;
    for (std::uint32_t l = 0; l < kLayers && l < r.stop_before; ++l) {
        if (r.skip[l]) continue;
        const auto& role = roles[l];
        if (role.owns_kv) {
            if (policy != Policy::no_invalidation) s.held.source_written(static_cast<std::int32_t>(l));
            auto& c = s.cache[l];
            c.resize(total / role.ratio);
            for (std::uint32_t e = s.rows / role.ratio; e < c.size(); ++e) c[e] = mix(salt * 131U + l * 65537ULL + e);
        }
        const bool flash = l >= r.flash_first && l < r.flash_end;
        if (!flash || role.ratio == 0U) continue;
        const auto& src = s.cache[static_cast<std::size_t>(role.kv_source)];
        const std::uint32_t entries = total / roles[static_cast<std::size_t>(role.kv_source)].ratio;
        if (entries == 0U) continue;
        bool convert = true;
        if (policy == Policy::entries_only) {
            convert = s.held_entries_only != entries;
            s.held_entries_only = entries;
        } else {
            convert = s.held.claim(role.kv_source, entries, policy != Policy::per_layer);
        }
        if (convert) {
            ++t.conversions;
            if (s.mirror.size() < entries) s.mirror.resize(entries);
            for (std::uint32_t e = 0; e < entries; ++e) s.mirror[e] = image(src[e]);
        }
        for (std::uint32_t e = 0; e < entries; ++e) t.read.push_back(s.mirror[e]);
    }
    if (r.stop_before >= kLayers) s.rows = total;
}

// a scenario: a list of steps on a set of members (a group pass: several; solo: one)
struct Step {
    enum Kind { run, import_state } kind = run;
    Run r;
};
Trace play(const std::vector<Step>& steps, std::uint32_t members, Policy policy) {
    Trace t;
    std::vector<Sequence> seq(members);
    std::uint64_t salt = 1;
    for (const auto& st : steps) {
        ++salt;
        for (std::uint32_t m = 0; m < members; ++m) {
            auto& s = seq[m];
            if (st.kind == Step::import_state) {  // another sequence's entries, at a position that is a multiple of the window
                const auto roles = released_roles();
                s.rows = st.r.rows;
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    if (!roles[l].owns_kv) continue;
                    s.held.source_written(static_cast<std::int32_t>(l));
                    s.cache[l].assign(s.rows / roles[l].ratio, 0U);
                    for (std::uint32_t e = 0; e < s.cache[l].size(); ++e) s.cache[l][e] = mix(salt * 977U + l * 31ULL + e + m);
                }
                continue;
            }
            Run r = st.r;
            r.rows += m * 3U;  // members of different (and odd) lengths
            run_once(s, r, policy, salt * 16U + m, t);
        }
    }
    return t;
}

Step run_step(std::uint32_t rows) {
    Step s;
    s.r.rows = rows;
    return s;
}

void same_bits(const std::vector<Step>& steps, std::uint32_t members, const char* what) {
    const Trace a = play(steps, members, Policy::per_layer), b = play(steps, members, Policy::reuse);
    check(!a.read.empty(), what);
    check(a.read == b.read, what);
    check(b.conversions <= a.conversions, what);
}

}  // namespace

int main() {
    // 2. one conversion per source on a full run of the released plan
    {
        const Trace a = play({run_step(4096U)}, 1U, Policy::per_layer), b = play({run_step(4096U)}, 1U, Policy::reuse);
        check(a.conversions == 38U, "per-layer form: one conversion per layer with compressed keys");
        check(b.conversions == 4U, "reuse: one conversion per KV source");
        check(a.read == b.read, "full run: same mirror words at every layer");
        const Trace g = play({run_step(512U)}, 4U, Policy::reuse);
        check(g.conversions == 16U, "group pass: one conversion per source and member");
    }
    // 1. same words in every scenario
    same_bits({run_step(8U)}, 1U, "one window");
    same_bits({run_step(1U)}, 1U, "one row: ratio-2 sources have no entry yet");
    same_bits({run_step(1027U)}, 1U, "odd length");
    same_bits({run_step(2048U), run_step(513U)}, 1U, "extend with an odd tail");
    same_bits({run_step(2048U), run_step(8U), run_step(8U), run_step(1U)}, 1U, "short extends");
    same_bits({run_step(255U)}, 5U, "group pass, members of different lengths");
    same_bits({run_step(640U), run_step(640U)}, 3U, "two group passes");
    {
        Step imp;
        imp.kind = Step::import_state;
        imp.r.rows = 1024U;
        same_bits({run_step(4096U), imp, run_step(77U)}, 1U, "imported state, then a suffix");
        same_bits({imp, run_step(8U), imp, run_step(8U)}, 1U, "the same prefix imported twice");
    }
    {
        Step half = run_step(900U);
        half.r.stop_before = 17U;  // abandoned inside the third source's layers: the caches hold its entries
        same_bits({half, run_step(900U)}, 1U, "a run started again after an abandoned one");
        same_bits({run_step(512U), half, run_step(300U)}, 1U, "an extend started again");
    }
    {
        Step cone = run_step(3000U);  // the suffix cone / deferral: decoder layers that are not sources do not run
        for (std::uint32_t l = 21U; l < kLayers; l += 2U) cone.r.skip[l] = true;
        same_bits({cone, run_step(40U)}, 1U, "layers that do not run");
        Step range = run_step(1500U);  // flash on layers [9, 31): source 8 and source 2's readers are not flash layers
        range.r.flash_first = 9U;
        range.r.flash_end = 31U;
        same_bits({range, run_step(9U)}, 1U, "flash on a layer range that excludes a source");
        const Trace t = play({range}, 1U, Policy::reuse);
        check(t.conversions == 3U, "sources 8 (first read at layer 9), 14 and 20");
    }
    // 3. the controls
    {
        // a source rewritten after its mirror was taken (inside a run: the run's start invalidates anyway)
        Kv16Mirror a, b;
        const bool first_a = a.claim(2, 64U, true), first_b = b.claim(2, 64U, true);
        a.source_written(2);
        const bool again_a = a.claim(2, 64U, true), again_b = b.claim(2, 64U, true);
        check(first_a && first_b && again_a && !again_b, "a written source must be converted again; without the call it is not");
        const std::vector<Step> extend{run_step(2048U), run_step(2048U)};
        check(play(extend, 1U, Policy::per_layer).read == play(extend, 1U, Policy::no_invalidation).read,
              "each run starts from an invalid mirror");
        const std::vector<Step> two{run_step(4096U)};
        check(play(two, 1U, Policy::per_layer).read != play(two, 1U, Policy::entries_only).read,
              "a mirror keyed by the entry count alone serves source 8's readers source 2's entries");
    }
    {
        Kv16Mirror m;
        check(m.claim(2, 10U, true) && !m.claim(2, 10U, true), "held after a claim");
        check(m.claim(2, 11U, true), "another entry count converts");
        check(m.claim(8, 11U, true), "another source converts");
        check(m.claim(8, 11U, false), "reuse off always converts");
        m.source_written(2);
        check(!m.claim(8, 11U, true), "a write to another source keeps the mirror");
        m.invalidate();
        check(m.source == -1 && m.entries == 0U && m.claim(8, 11U, true), "invalidate");
        Kv16Mirror none;
        check(none.claim(-1, 0U, true), "no source is never held");
    }
    if (failures == 0) std::printf("ds41 kv16 mirror: ok\n");
    return failures == 0 ? 0 : 1;
}
