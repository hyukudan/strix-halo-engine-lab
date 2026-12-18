// Host check of moe_core/exl3_rot_residency.hpp CodesResidency: the codes-scratch reuse rule of exl3_rot::Pass::encode.
// A model of the one scratch (its content = the serial of the layer whose codes it holds, per stream order) runs the call
// sequences an engine issues: a layer-major prefill group (the chunks of one layer back to back), chunk-major order, a
// nested child task between two parent chunks, a stream change, a rebuilt layer, a failed encode. Every pass must read
// its own layer's codes; the number of encodes must be one per (layer, run of the same stream). Negative controls: rules
// that ignore the stream, ignore the layer, or keep the key after a failed encode are caught by the same checker.
#include "moe_core/exl3_rot_residency.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace er = strix::moe_core::exl3_rot;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

struct Call {
    std::uint64_t layer;  // Layer serial
    int stream;           // stream id (models hipStream_t identity)
    bool fail = false;    // the encode enqueue fails (the pass then aborts)
};

// The rule under test, or a deliberately broken one (negative controls).
enum class Rule { shipped, ignore_stream, ignore_layer, keep_after_failure };

struct Model {
    er::CodesResidency held{};
    std::uint64_t scratch = 0;  // whose codes are in the scratch (0 = garbage)
    int scratch_stream = -1;    // the stream that wrote them
    unsigned encodes = 0, wrong_reads = 0, unordered_reads = 0;
    Rule rule = Rule::shipped;
    std::vector<int> streams{0, 1, 2};
    const void* sp(int s) const { return &streams[static_cast<std::size_t>(s)]; }
    bool holds(const Call& c) const {
        switch (rule) {
        case Rule::ignore_stream: return held.layer != 0U && held.layer == c.layer;
        case Rule::ignore_layer: return held.layer != 0U && held.stream == sp(c.stream);
        default: return held.holds(c.layer, sp(c.stream));
        }
    }
    void pass(const Call& c) {  // Pass::encode then the routed read
        if (!holds(c)) {
            if (rule != Rule::keep_after_failure) held.clear();
            if (c.fail) {
                scratch = 0;  // a failed enqueue may have written part of the scratch
                return;       // the pass aborts: no read
            }
            scratch = c.layer;
            scratch_stream = c.stream;
            ++encodes;
            held.hold(c.layer, sp(c.stream));
        }
        if (scratch != c.layer) ++wrong_reads;
        if (scratch_stream != c.stream) ++unordered_reads;  // reads codes another stream wrote: no ordering
    }
};

Model run(const std::vector<Call>& calls, Rule rule = Rule::shipped) {
    Model m;
    m.rule = rule;
    for (const auto& c : calls) m.pass(c);
    return m;
}

std::vector<Call> layer_major(unsigned layers, unsigned chunks, std::uint64_t first, int stream = 0) {
    std::vector<Call> v;
    for (unsigned l = 0; l < layers; ++l)
        for (unsigned c = 0; c < chunks; ++c) v.push_back({first + l, stream});
    return v;
}

// ---- Resident slots (CodesSlots) beside the scratch: the order of exl3_rot::Pass::encode and codes_of, or a broken one.
enum class SlotRule { shipped, find_ignores_stream, keep_slot_after_failure, evict_oldest, read_scratch };
struct SlotModel {
    er::CodesSlots slots{};
    er::CodesResidency held{};
    std::vector<std::uint64_t> slot_codes;  // whose codes each slot buffer holds (0 = garbage)
    std::vector<int> slot_writer;           // the stream that wrote them
    std::uint64_t scratch = 0;
    int scratch_stream = -1;
    unsigned encodes = 0, slot_encodes = 0, wrong_reads = 0, unordered_reads = 0;
    std::vector<unsigned> claim_order;  // evict_oldest: slots in claim order
    SlotRule rule = SlotRule::shipped;
    std::vector<int> streams{0, 1, 2};
    const void* sp(int s) const { return &streams[static_cast<std::size_t>(s)]; }
    explicit SlotModel(unsigned capacity, SlotRule r = SlotRule::shipped) : rule(r) {
        slots.reset(capacity);
        slot_codes.assign(capacity, 0U);
        slot_writer.assign(capacity, -1);
    }
    int find(const Call& c) const {
        if (rule == SlotRule::find_ignores_stream) {
            for (std::size_t i = 0; i < slots.layer.size(); ++i)
                if (slots.layer[i] == c.layer && c.layer != 0U) return static_cast<int>(i);
            return -1;
        }
        return slots.find(c.layer, sp(c.stream));
    }
    int claim(const Call& c) {
        int i = slots.claim(c.layer, sp(c.stream));
        if (i < 0 && rule == SlotRule::evict_oldest && slots.capacity() != 0U) {
            bool slotted = false;
            for (const auto l : slots.layer) slotted = slotted || l == c.layer;
            if (!slotted) {
                const unsigned victim = claim_order.front();
                claim_order.erase(claim_order.begin());
                slots.drop(static_cast<int>(victim));
                i = slots.claim(c.layer, sp(c.stream));
            }
        }
        if (i >= 0) claim_order.push_back(static_cast<unsigned>(i));
        return i;
    }
    void pass(const Call& c) {  // Pass::encode, then Pass::run's read through codes_of
        bool ok = true;
        if (find(c) < 0) {
            if (const int slot = claim(c); slot >= 0) {
                const auto si = static_cast<std::size_t>(slot);
                if (c.fail) {
                    slot_codes[si] = 0U;
                    if (rule != SlotRule::keep_slot_after_failure) slots.drop(slot);
                    ok = false;
                } else {
                    slot_codes[si] = c.layer;
                    slot_writer[si] = c.stream;
                    ++encodes;
                    ++slot_encodes;
                }
            } else if (!held.holds(c.layer, sp(c.stream))) {
                held.clear();
                if (c.fail) {
                    scratch = 0;
                    ok = false;
                } else {
                    scratch = c.layer;
                    scratch_stream = c.stream;
                    ++encodes;
                    held.hold(c.layer, sp(c.stream));
                }
            }
        }
        if (!ok) return;  // the pass aborts
        const int slot = rule == SlotRule::read_scratch ? -1 : find(c);
        const std::uint64_t got = slot >= 0 ? slot_codes[static_cast<std::size_t>(slot)] : scratch;
        const int writer = slot >= 0 ? slot_writer[static_cast<std::size_t>(slot)] : scratch_stream;
        if (got != c.layer) ++wrong_reads;
        if (writer != c.stream) ++unordered_reads;
    }
};
SlotModel run_slots(unsigned capacity, const std::vector<Call>& prime, const std::vector<Call>& calls, SlotRule rule = SlotRule::shipped) {
    SlotModel m(capacity, rule);
    for (const auto& c : prime) m.pass(c);  // the engine primes at load: Pass::encode of the first layers
    m.encodes = 0;
    m.slot_encodes = 0;
    for (const auto& c : calls) m.pass(c);
    return m;
}
std::vector<Call> prompts(unsigned count, unsigned layers, unsigned chunks, std::uint64_t first) {
    std::vector<Call> v;
    for (unsigned p = 0; p < count; ++p)
        for (const auto& c : layer_major(layers, chunks, first)) v.push_back(c);
    return v;
}
}  // namespace

int main() {
    {   // Key rule itself.
        er::CodesResidency r;
        int a = 0, b = 0;
        check(!r.holds(0U, nullptr) && !r.holds(1U, &a), "empty residency holds nothing (serial 0 is never held)");
        r.hold(5U, &a);
        check(r.holds(5U, &a) && !r.holds(5U, &b) && !r.holds(6U, &a) && !r.holds(0U, &a), "holds only (layer, stream)");
        r.hold(0U, &a);
        check(!r.holds(0U, &a), "an unbuilt layer (serial 0) is never reused");
        r.hold(7U, nullptr);
        check(r.holds(7U, nullptr) && !r.holds(7U, &a), "the null (default) stream is a stream like any other");
        r.clear();
        check(!r.holds(7U, nullptr), "clear drops the key");
        const std::uint64_t s1 = er::next_layer_serial(), s2 = er::next_layer_serial();
        check(s1 != 0U && s2 != 0U && s1 != s2, "layer serials are nonzero and distinct");
    }
    {   // MiniMax 8K: one group of 2 chunks, 55 A4 layers; routed bank. Before: 110 encodes; now 55.
        for (unsigned chunks : {1U, 2U, 4U, 8U}) {
            const auto m = run(layer_major(55, chunks, 100));
            check(m.wrong_reads == 0 && m.unordered_reads == 0, "layer-major group reads its own layer's codes");
            check(m.encodes == 55U, "one encode per layer for a group of " + std::to_string(chunks) + " chunks");
        }
    }
    {   // Chunk-major (no group): every pass is a new layer -> encodes every time, still correct.
        std::vector<Call> v;
        for (unsigned c = 0; c < 2; ++c)
            for (unsigned l = 0; l < 5; ++l) v.push_back({200U + l, 0});
        const auto m = run(v);
        check(m.wrong_reads == 0 && m.encodes == 10U, "chunk-major order encodes every pass");
    }
    {   // A nested child task (its own layer) between two parent chunks of layer L: the parent re-encodes.
        const std::vector<Call> v{{300, 0}, {301, 0}, {300, 0}, {300, 0}};
        const auto m = run(v);
        check(m.wrong_reads == 0 && m.encodes == 3U, "a child task between parent chunks forces a re-encode");
    }
    {   // Same layer on another stream: re-encode on that stream (no cross-stream read).
        const std::vector<Call> v{{400, 0}, {400, 1}, {400, 1}, {400, 0}};
        const auto m = run(v);
        check(m.wrong_reads == 0 && m.unordered_reads == 0 && m.encodes == 3U, "a stream change re-encodes");
    }
    {   // A failed encode leaves nothing held: the retry encodes again.
        const std::vector<Call> v{{500, 0}, {501, 0, true}, {500, 0}, {500, 0}};
        const auto m = run(v);
        check(m.wrong_reads == 0 && m.encodes == 2U, "a failed encode is never reused");
    }
    {   // A rebuilt layer (release + build_layer) takes a new serial even if the engine reuses the same slot.
        const std::uint64_t a = er::next_layer_serial(), b = er::next_layer_serial();
        const auto m = run({{a, 0}, {b, 0}});
        check(m.wrong_reads == 0 && m.encodes == 2U && a != b, "a rebuilt layer is a new key");
    }
    // Negative controls: each broken rule must be caught by the checker above on one of these sequences.
    {
        const std::vector<Call> streams{{600, 0}, {600, 1}};
        check(run(streams, Rule::ignore_stream).unordered_reads != 0, "negative control: ignoring the stream is caught");
        const std::vector<Call> layers{{700, 0}, {701, 0}};
        check(run(layers, Rule::ignore_layer).wrong_reads != 0, "negative control: ignoring the layer is caught");
        // A failed encode of another layer clobbers part of the scratch; a rule that keeps the old key reuses garbage.
        const std::vector<Call> fail{{800, 0}, {801, 0, true}, {800, 0}};
        check(run(fail).wrong_reads == 0, "the shipped rule re-encodes after a failed encode");
        check(run(fail, Rule::keep_after_failure).wrong_reads != 0, "negative control: keeping the key after a failed encode is caught");
    }
    // ---- Resident slots (STRIX_MM_W4A4_CACHE_LAYERS through exl3_rot::Pass slots).
    {   // The policy pieces: parse, reserve, slot count, CodesSlots.
        check(er::parse_cache_layers(nullptr).ok && er::parse_cache_layers(nullptr).layers == 0U, "unset = off");
        check(er::parse_cache_layers("").ok && er::parse_cache_layers("").layers == 0U, "empty = off");
        check(er::parse_cache_layers("0").ok && er::parse_cache_layers("0").layers == 0U, "0 = off");
        check(er::parse_cache_layers("24").ok && er::parse_cache_layers("24").layers == 24U, "a count");
        check(er::parse_cache_layers("auto").ok && er::parse_cache_layers("auto").layers == er::kCacheAuto, "auto");
        check(er::parse_cache_layers("4096").ok && !er::parse_cache_layers("4097").ok, "at most kCacheMaxLayers");
        for (const char* bad : {"-1", "1x", "auto2", "Auto", "aut", " 3", "99999999999999999999", "1.5"})
            check(!er::parse_cache_layers(bad).ok, std::string("rejected: ") + bad);
        constexpr std::uint64_t G = std::uint64_t{1} << 30U;
        static_assert(er::cache_reserve_default(124U * G) == 124U * G / 8U, "an eighth of a large device");
        static_assert(er::cache_reserve_default(16U * G) == 4U * G, "at least 4 GiB");
        // MiniMax (hidden 6144, inter 1536 per rank, 128 routed + 1 shared expert): 4-bit codes 3 * 6144 * 1536 / 2 bytes
        // per expert, ~1.83 GB per layer (routed + shared).
        const std::uint64_t layer = 129ULL * 3ULL * 6144ULL * 1536ULL / 2ULL;
        check(er::cache_slots(er::kCacheAuto, 55U, layer, 60U * G, 16U * G) == static_cast<unsigned>((44U * G) / layer),
              "auto fits (free - reserve) / layer");
        check(er::cache_slots(10U, 55U, layer, 60U * G, 16U * G) == 10U, "a request below the fit is kept");
        check(er::cache_slots(er::kCacheAuto, 3U, layer, 600U * G, 16U * G) == 3U, "never more than the candidate layers");
        check(er::cache_slots(20U, 55U, layer, 16U * G, 16U * G) == 0U && er::cache_slots(20U, 55U, layer, 8U * G, 16U * G) == 0U,
              "free at or below the reserve: no slot");
        check(er::cache_slots(0U, 55U, layer, 600U * G, 0U) == 0U && er::cache_slots(5U, 55U, 0U, 600U * G, 0U) == 0U,
              "off / zero bytes: no slot");
        er::CodesSlots sl;
        sl.reset(2U);
        int a = 0, b = 0;
        check(sl.claim(0U, &a) < 0, "serial 0 never takes a slot");
        check(sl.claim(9U, &a) == 0 && sl.find(9U, &a) == 0 && sl.find(9U, &b) < 0, "claim binds (layer, stream)");
        check(sl.claim(9U, &b) < 0, "a slotted layer takes no second slot on another stream");
        check(sl.claim(10U, &a) == 1 && sl.claim(11U, &a) < 0 && sl.used() == 2U, "full: no eviction");
        sl.drop(0);
        check(sl.find(9U, &a) < 0 && sl.used() == 1U && sl.claim(11U, &a) == 0, "a dropped slot is free again");
        sl.drop(-1);
        sl.drop(7);
        check(sl.used() == 2U, "out-of-range drops are ignored");
        sl.reset(0U);
        check(sl.capacity() == 0U && sl.claim(12U, &a) < 0 && sl.find(12U, &a) < 0, "no slots: everything takes the scratch");
    }
    {   // MiniMax: 55 A4 layers, N resident (primed at load), three prompts of 2 chunks (layer-major): the N slotted layers
        // never encode again, the rest encode once per prompt in the scratch, every read is its own layer's codes, ordered.
        for (unsigned n : {0U, 1U, 20U, 54U, 55U, 64U}) {
            std::vector<Call> prime;
            for (unsigned l = 0; l < 55U && l < n; ++l) prime.push_back({1000U + l, 0});
            const auto m = run_slots(n, prime, prompts(3U, 55U, 2U, 1000U));
            const unsigned resident = n < 55U ? n : 55U;
            check(m.wrong_reads == 0 && m.unordered_reads == 0, "slots: every pass reads its own layer's codes, N = " + std::to_string(n));
            // one unslotted layer stays in the scratch across prompts (the slotted layers never touch it)
            const unsigned expect = 55U - resident == 1U ? 1U : 3U * (55U - resident);
            check(m.encodes == expect && m.slot_encodes == 0U,
                  "slots: only the unslotted layers encode, once per prompt, N = " + std::to_string(n));
        }
        // Unprimed: the first prompt fills the slots in its layer order, later prompts reuse them.
        const auto m = run_slots(20U, {}, prompts(2U, 55U, 2U, 2000U));
        check(m.wrong_reads == 0 && m.unordered_reads == 0 && m.encodes == 55U + 35U && m.slot_encodes == 20U, "slots fill on first use, then hold");
    }
    {   // Another stream never reads a slot of stream 0: it takes the scratch (encodes there); stream 0 keeps its slot.
        const auto m = run_slots(1U, {{3000, 0}}, {{3000, 1}, {3000, 1}, {3000, 0}, {3000, 1}});
        check(m.wrong_reads == 0 && m.unordered_reads == 0 && m.encodes == 1U, "slot is per stream; the other stream uses the scratch");
        // A failed slot encode frees the slot: the retry encodes into it again and reads its own codes.
        const auto f = run_slots(1U, {}, {{3100, 0, true}, {3100, 0}, {3100, 0}});
        check(f.wrong_reads == 0 && f.encodes == 1U && f.slot_encodes == 1U, "a failed slot encode holds nothing");
        // A nested child task between slotted parent chunks: the parent never re-encodes.
        const auto n = run_slots(1U, {{3200, 0}}, {{3200, 0}, {3201, 0}, {3200, 0}, {3201, 0}});
        check(n.wrong_reads == 0 && n.encodes == 1U, "a child task between slotted parent chunks costs the child only");
    }
    {   // Negative controls on the slot path.
        check(run_slots(1U, {{4000, 0}}, {{4000, 1}}, SlotRule::find_ignores_stream).unordered_reads != 0,
              "negative control: a slot read from another stream is caught");
        check(run_slots(1U, {}, {{4100, 0, true}, {4100, 0}}, SlotRule::keep_slot_after_failure).wrong_reads != 0,
              "negative control: keeping a slot after a failed encode is caught");
        check(run_slots(2U, {{4200, 0}, {4201, 0}}, {{4200, 0}, {4201, 0}}, SlotRule::read_scratch).wrong_reads != 0,
              "negative control: reading the scratch for a slotted layer is caught");
        // An evicting rule thrashes a layer-major sweep: 20 slots, 55 layers, 2 prompts -> no layer is ever reused.
        const auto two = prompts(2U, 55U, 1U, 4300U);
        const auto pinned = run_slots(20U, {}, two), lru = run_slots(20U, {}, two, SlotRule::evict_oldest);
        check(pinned.encodes == 90U && lru.encodes == 110U && lru.wrong_reads == 0, "negative control: eviction loses every reuse of a sweep");
    }
    std::printf(failures == 0 ? "exl3_rot codes residency host tests: PASS\n" : "exl3_rot codes residency host tests: FAIL\n");
    return failures == 0 ? 0 : 1;
}
