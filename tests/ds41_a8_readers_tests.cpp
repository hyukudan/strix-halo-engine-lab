// strix/ds41_a8_readers.hpp: DS41 decode writes an A8 operand (codes, deltas, sums) only for a reader that takes it.
//
// The model below is one layer's attention walk in DeviceForward / BatchForward (hc site -> q_a, kv -> attention
// combine -> o_a -> o_b) plus the head, over every route combination of the trellis pack. An A8 buffer is modelled as
// the tag of the F32 value it was quantized from (0 = never written); a Q8 site reads the tag of its buffer and must
// find the tag of its F32 input.
//  1. every Q8 reader finds the A8 of its own input, on every combination, with the combine's A8 on and off;
//  2. an A8 is written exactly when a reader takes it: no write with every reader on the trellis pack, one otherwise;
//  3. what the readers find is what the previous rule (always write; o_b's quantize keyed by a flag that stayed set
//     after the first trellis o_a) found, on a walk of several layers whose routes differ per layer;
//  4. the previous rule's redundant passes are counted: the flag made every later Q8 o_b quantize an o_low whose A8
//     o_a had already written;
//  5. negative control: a rule that skips the attention input's A8 when only ONE of q_a / kv is on the pack starves
//     the other.
#include "strix/ds41_a8_readers.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using strix::ds41::A8Edges;
using strix::ds41::A8SiteRoutes;

int failures = 0;
void check(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", why);
    ++failures;
}

struct Buffers {
    std::uint32_t x = 0, o = 0, site = 0;  // tag of the F32 value each A8 buffer holds
};
struct Reads {
    std::uint32_t q_a = 0, kv = 0, o_a = 0, o_b = 0;  // tag found by each Q8 reader (0 = the site is not Q8)
    bool operator==(const Reads&) const = default;
};
struct Counts {
    std::uint32_t x = 0, o = 0, o_low_epilogue = 0, o_low_quantize = 0;
};
enum class Rule { readers, previous, starve_pair };

// One layer. Tags: x = 4 * layer + 1, o = + 2, o_low = + 3.
Reads walk_layer(std::uint32_t layer, const A8SiteRoutes& r, bool attn_a8, Rule rule, Buffers& b, bool& sticky, Counts& n) {
    const std::uint32_t tx = 4U * layer + 1U, to = tx + 1U, tl = tx + 2U;
    A8Edges e = strix::ds41::a8_edges(r);
    if (rule == Rule::previous) e = {true, true, true};
    if (rule == Rule::starve_pair) e.attn_input = !r.q_a_trellis && !r.kv_trellis;
    Reads got;
    if (e.attn_input) { b.x = tx; ++n.x; }                    // the hc site's RMSNorm epilogue
    if (!r.q_a_trellis) got.q_a = b.x;
    if (!r.kv_trellis) got.kv = b.x;
    if (attn_a8 && e.attn_output) { b.o = to; ++n.o; }        // the attention combine's epilogue
    if (r.o_a_trellis) {
        sticky = true;
    } else if (attn_a8) {
        got.o_a = b.o;
        if (e.o_low) { b.site = tl; ++n.o_low_epilogue; }      // o_a's product epilogue
    } else {
        b.site = to;                                            // o_a's own quantize of o (the combine's A8 off)
        got.o_a = b.site;
    }
    if (!r.o_b_trellis) {
        const bool quantize = rule == Rule::previous ? (!attn_a8 || sticky) : strix::ds41::o_b_quantizes(r, attn_a8);
        if (quantize) { b.site = tl; ++n.o_low_quantize; }
        got.o_b = b.site;
    }
    return got;
}

Reads expected(std::uint32_t layer, const A8SiteRoutes& r) {
    const std::uint32_t tx = 4U * layer + 1U;
    Reads w;
    if (!r.q_a_trellis) w.q_a = tx;
    if (!r.kv_trellis) w.kv = tx;
    if (!r.o_a_trellis) w.o_a = tx + 1U;
    if (!r.o_b_trellis) w.o_b = tx + 2U;
    return w;
}

A8SiteRoutes routes(std::uint32_t mask) {
    A8SiteRoutes r;
    r.q_a_trellis = (mask & 1U) != 0U;
    r.kv_trellis = (mask & 2U) != 0U;
    r.o_a_trellis = (mask & 4U) != 0U;
    r.o_b_trellis = (mask & 8U) != 0U;
    return r;
}
}  // namespace

int main() {
    // 1, 2: every combination, one layer
    for (const bool attn_a8 : {true, false})
        for (std::uint32_t mask = 0; mask < 16U; ++mask) {
            const A8SiteRoutes r = routes(mask);
            Buffers b;
            bool sticky = false;
            Counts n;
            const Reads got = walk_layer(3U, r, attn_a8, Rule::readers, b, sticky, n);
            check(got == expected(3U, r), "a Q8 reader found the A8 of another value");
            check(n.x == ((r.q_a_trellis && r.kv_trellis) ? 0U : 1U), "attention input A8: one write iff q_a or kv is Q8");
            check(n.o == ((attn_a8 && !r.o_a_trellis) ? 1U : 0U), "attention output A8: one write iff o_a is Q8");
            const bool ob = !r.o_b_trellis;
            check(n.o_low_epilogue + n.o_low_quantize == (ob ? 1U : 0U), "o_low A8: one write iff o_b is Q8");
            check(n.o_low_epilogue == ((attn_a8 && !r.o_a_trellis && ob) ? 1U : 0U), "o_low A8 from o_a's epilogue");
        }
    // 3, 4: several layers with different routes per layer (a pack that holds o_a for one layer only, mixed q_a / kv)
    {
        const std::array<std::uint32_t, 6> plan = {0U, 4U, 0U, 1U, 15U, 0U};
        for (const bool attn_a8 : {true, false}) {
            Buffers bn, bp;
            bool sn = false, sp = false;
            Counts cn, cp;
            for (std::uint32_t l = 0; l < plan.size(); ++l) {
                const A8SiteRoutes r = routes(plan[l]);
                const Reads now = walk_layer(l, r, attn_a8, Rule::readers, bn, sn, cn);
                const Reads was = walk_layer(l, r, attn_a8, Rule::previous, bp, sp, cp);
                check(now == was && now == expected(l, r), "reads differ from the previous rule");
            }
            check(cn.x == 5U && cp.x == 6U, "attention input A8 writes");
            if (attn_a8) {
                check(cn.o == 4U && cp.o == 6U, "attention output A8 writes");
                // layers 2, 3 and 5 follow the trellis o_a of layer 1: the flag made each quantize o_low again
                check(cn.o_low_quantize == 1U && cp.o_low_quantize == 4U, "o_b quantize passes");
                check(cn.o_low_epilogue == 4U && cp.o_low_epilogue == 4U, "o_a epilogue writes");
            } else {
                check(cn.o == 0U && cp.o == 0U && cn.o_low_quantize == 5U && cp.o_low_quantize == 5U, "combine A8 off: o_b quantizes");
            }
        }
    }
    // 5: the negative control must starve a reader
    {
        Buffers b;
        bool sticky = false;
        Counts n;
        const A8SiteRoutes r = routes(1U);  // q_a on the pack, kv Q8
        check(!(walk_layer(3U, r, true, Rule::starve_pair, b, sticky, n) == expected(3U, r)), "negative control: kv must be starved");
    }
    // the head: the final norm's A8 only for the Q8 head
    check(strix::ds41::head_reads_a8(false, false), "Q8 head reads A8");
    check(!strix::ds41::head_reads_a8(true, false) && !strix::ds41::head_reads_a8(false, true) && !strix::ds41::head_reads_a8(true, true),
          "overlay / trellis head read F32");
    static_assert(strix::ds41::a8_edges({}).attn_input && strix::ds41::a8_edges({}).attn_output && strix::ds41::a8_edges({}).o_low);
    static_assert(!strix::ds41::o_b_quantizes({}, true) && strix::ds41::o_b_quantizes({}, false));
    if (failures == 0) std::printf("ds41 a8 readers: ok\n");
    return failures == 0 ? 0 : 1;
}
