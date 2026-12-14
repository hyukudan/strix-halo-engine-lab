#pragma once
// DS41 decode (DeviceForward / BatchForward): which A8 operands (int8 codes, deltas and sums per 32 values) a layer's
// producers write, decided from the route each reading site resolved to.
//
// A Q8_0 x A8 product reads its input as A8. A site this process runs from the trellis pack (ds41-trellis-k5-v1, after
// the pack's class selection and preparation) reads the F32 rows instead, and so do the overlay's integer head and the
// trellis head. A producer that can emit A8 beside its F32 output (the hyper-connection site's RMSNorm, the attention
// combine, o_a's product epilogue, the final norm) therefore writes it only when a reader of that edge takes A8:
//
//   edge                 producer                         A8 readers
//   attention input x    hc site (attn) / quantize        q_a, kv            (each: unless on the trellis pack)
//   attention output o   attention combine                o_a                (unless on the trellis pack)
//   o_low                o_a product epilogue / quantize  o_b                (unless on the trellis pack)
//   final norm h         hc site (head) / quantize        the Q8 head        (not the overlay's or the trellis head)
//
// The FFN input's A8 always has a reader (the routed experts), so that edge is not listed. Leaving an unread A8 out
// changes no F32 output and no A8 a reader takes: the bits of every run are those of writing it.
#include <cstdint>

namespace strix::ds41 {

// The resolved route of a layer's sites: true = this process runs the site from the trellis pack (F32 input).
struct A8SiteRoutes {
    bool q_a_trellis = false, kv_trellis = false, o_a_trellis = false, o_b_trellis = false;
};

struct A8Edges {
    bool attn_input = false;  // x at the attention site
    bool attn_output = false; // o, from the attention combine
    bool o_low = false;       // o_low, from o_a's product epilogue
};

// What the fused producers write (STRIX_DS41_HC_SITE and STRIX_DS41_ATTN_A8 on, the defaults).
[[nodiscard]] constexpr A8Edges a8_edges(const A8SiteRoutes& r) noexcept {
    A8Edges e;
    e.attn_input = !r.q_a_trellis || !r.kv_trellis;  // one Q8 reader is enough
    e.attn_output = !r.o_a_trellis;
    e.o_low = !r.o_a_trellis && !r.o_b_trellis;      // the epilogue belongs to a Q8 o_a
    return e;
}

// o_b's own quantize pass over o_low: a Q8 o_b whose o_a wrote no A8 (o_a on the trellis pack, or the combine's A8 off).
[[nodiscard]] constexpr bool o_b_quantizes(const A8SiteRoutes& r, bool attn_a8) noexcept {
    return !r.o_b_trellis && (!attn_a8 || r.o_a_trellis);
}

// The final norm's A8: only the Q8 head reads it.
[[nodiscard]] constexpr bool head_reads_a8(bool hybrid_head, bool trellis_head) noexcept { return !hybrid_head && !trellis_head; }

}  // namespace strix::ds41
