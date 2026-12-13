#pragma once
// Head tensor parallelism for a two-rank lockstep target. Backend neutral:
// the HIP recurrence and indexed attention kernels read the same mapping.
// Every rank owns whole heads, so each dot keeps its complete K reduction
// and the reassembled heads equal the one-device heads bit for bit.
#include "strix/dist/lockstep_ep.hpp"
#include "strix/dist/lockstep_hybrid.hpp"

#include <cstdint>
#include <stdexcept>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_HEAD_TP_HD __host__ __device__
#else
#define STRIX_HEAD_TP_HD
#endif

namespace strix::dist::lockstep {

// Gated delta value head owned by `rank` at local position `local`. Value
// head v reads query and key head v % key_heads, so rank r owns key heads
// [r * key_heads / 2, (r + 1) * key_heads / 2) and, in every value band of
// key_heads heads, the value heads that read those keys.
STRIX_HEAD_TP_HD constexpr unsigned gdn_value_head(unsigned local, unsigned key_heads, unsigned rank) noexcept {
    return local + (local / (key_heads / 2U) + rank) * (key_heads / 2U);
}

// Per-layer head counts of the target. A model without one of the mixers
// leaves its counts at zero.
struct HeadTpGeometry {
    unsigned attention_heads = 0, attention_kv_heads = 0;
    unsigned gdn_key_heads = 0, gdn_value_heads = 0;
};

struct HeadTpPlan {
    HeadPartition attention{}, attention_kv{}, gdn_keys{};
    unsigned gdn_values = 0;  // value heads per rank, through gdn_value_head
    unsigned gdn_bands = 0;   // value bands of gdn_key_heads heads
};

// Refuse a geometry whose halves would need a partial reduction or a query
// head that reads the other rank's KV or key head.
constexpr HeadTpPlan plan_head_tp(const HeadTpGeometry& g, unsigned rank) {
    if (rank > 1U) throw std::invalid_argument("head TP needs rank 0 or 1");
    HeadTpPlan p;
    if (g.attention_heads || g.attention_kv_heads) {
        if (!g.attention_kv_heads || g.attention_heads % g.attention_kv_heads || g.attention_kv_heads % 2U)
            throw std::invalid_argument("head TP needs an even number of whole attention KV groups");
        p.attention = split_heads(g.attention_heads, rank);
        p.attention_kv = split_heads(g.attention_kv_heads, rank);
    }
    if (g.gdn_key_heads || g.gdn_value_heads) {
        if (!g.gdn_key_heads || g.gdn_key_heads % 2U || g.gdn_value_heads % g.gdn_key_heads)
            throw std::invalid_argument("head TP needs whole recurrent value bands over an even key count");
        p.gdn_keys = split_heads(g.gdn_key_heads, rank);
        p.gdn_bands = g.gdn_value_heads / g.gdn_key_heads;
        p.gdn_values = g.gdn_value_heads / 2U;
    }
    if (!p.attention.count && !p.gdn_keys.count) throw std::invalid_argument("head TP needs a partitioned mixer");
    return p;
}

// The split indexed attention attends every visible key. The selector of
// an all-visible window returns [0, visible) on both ranks, so the request
// including its final verify window must stay inside the indexer budget.
constexpr bool head_tp_all_visible(std::uint64_t prompt, std::uint64_t generate, std::uint64_t window_rows,
                                   std::uint64_t indexer_budget) noexcept {
    return prompt <= indexer_budget && generate <= indexer_budget - prompt &&
           window_rows <= indexer_budget - prompt - generate;
}

// Exchanges recorded per partitioned mixer step: the head join, plus the
// output column join when the native output projection is split.
constexpr unsigned head_tp_messages(bool heads, bool output_columns) noexcept {
    return heads ? (output_columns ? 2U : 1U) : 0U;
}
} // namespace strix::dist::lockstep
#undef STRIX_HEAD_TP_HD
