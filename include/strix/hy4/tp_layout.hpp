#pragma once
// Hy4-flash binding of exact tensor parallelism over two ranks: where each rank writes its share inside the one-node
// device buffers, so that the shared pair gather (strix/pair/gather_link.hpp: slot[rank] = own share, slot[1 - rank]
// receives the peer's) leaves the one-node layout in place with no join pass.
//   half(n, rank)       rows / heads / vocabulary columns [rank n/2, (rank + 1) n/2): the two slots of a buffer are its
//                       two halves, so the gathered buffer IS the one-node buffer (o by heads, o_proj / FFN / head rows).
//   moe(rank, ...)      one gather per MoE layer of [8 routed slot rows | 768 shared-expert activations] per rank. Rank 0
//                       writes [act0 | raw0], rank 1 [raw1 | act1]: after the swap the 16 slot rows raw0 raw1 are
//                       contiguous (the combine reads all 16 in slot order, as one node) and the activation halves sit
//                       act_pitch elements apart (one 2-row copy into the one-node activation buffer).
// Host only. Home: specific (Hy4 head / slot / shared-expert layout); the gather, its route and the planner are shared.
// Host test: tests/hy4_tp_layout_tests.cpp.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "strix/pair/int8_g256_wire.hpp"
#include "strix/pair/split_plan.hpp"

namespace strix::hy4::tp {

struct Range {
    std::size_t first = 0, count = 0;
};

// Rank `rank` of 2 owns [rank n/2, (rank + 1) n/2) of n units (heads, rows, columns).
[[nodiscard]] inline Range half(std::size_t n, std::uint32_t rank) {
    if (rank > 1U) throw std::invalid_argument("hy4 tp: two ranks");
    if (n == 0U || n % 2U != 0U) throw std::invalid_argument("hy4 tp: a split dimension must be even");
    return {std::size_t{rank} * (n / 2U), n / 2U};
}

struct MoeLayout {
    std::size_t slot = 0;       // elements per rank slot (gather message = slot x 4 bytes)
    std::size_t raw_all = 0;    // first element of the 16 joined slot rows [top_k][latent]
    std::size_t raw_mine = 0;   // where this rank writes its top_k / 2 slot rows
    std::size_t act_mine = 0;   // where this rank writes its shared_ff / 2 activations
    std::size_t act_first = 0;  // activation half 0 (rank 0's) after the gather
    std::size_t act_pitch = 0;  // elements from activation half 0 to half 1
    std::size_t slot_first = 0; // this rank's routed slot index (ids + slot_first)
    std::size_t slots = 0;      // routed slots per rank
};

[[nodiscard]] inline MoeLayout moe(std::uint32_t rank, std::size_t top_k, std::size_t latent, std::size_t shared_ff) {
    const Range k = half(top_k, rank);
    const Range a = half(shared_ff, rank);
    if (latent == 0U) throw std::invalid_argument("hy4 tp: latent width");
    MoeLayout m;
    m.slots = k.count;
    m.slot_first = k.first;
    m.slot = a.count + k.count * latent;
    m.raw_all = a.count;
    m.raw_mine = m.raw_all + k.first * latent;
    m.act_first = 0U;
    m.act_pitch = a.count + top_k * latent;
    m.act_mine = rank == 0U ? 0U : m.act_pitch;
    return m;
}

// Gathers per decode step and the bytes one rank sends per step (o, o_proj rows, FFN, MoE, head).
struct StepCount {
    std::uint32_t gathers = 0;
    std::uint64_t bytes = 0;
};
struct Dims {
    std::uint32_t layers = 0, dense_layers = 0, hidden = 0, vocab = 0, v_head = 0, dense_ff = 0, top_k = 0, latent = 0,
                  shared_ff = 0;
    std::uint64_t heads_sum = 0;  // sum over layers of the attention heads
};
// Dims of a model config (Config of src/hy4/ref: layers, dense[], heads[], hidden, vocab, v_head, dense_ff, top_k,
// latent, shared_ff).
template <class C>
[[nodiscard]] Dims dims_of(const C& c) {
    Dims d;
    d.layers = c.layers;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        d.dense_layers += c.dense[l] != 0U ? 1U : 0U;
        d.heads_sum += c.heads[l];
    }
    d.hidden = c.hidden;
    d.vocab = c.vocab;
    d.v_head = c.v_head;
    d.dense_ff = c.dense_ff;
    d.top_k = c.top_k;
    d.latent = c.latent;
    d.shared_ff = c.shared_ff;
    return d;
}

[[nodiscard]] inline StepCount step_count(const Dims& d);

// One decode pass as shared split stages (strix/pair/split_plan.hpp, priced by pair::split::plan): per layer the
// replicated attention inputs, the head-split attention (join o), o_proj rows (join), then either the dense FFN rows
// (two joins) or the replicated router / latent down, the shared gate/up rows with the routed slots (one join) and the
// replicated latent up / shared down; last the vocabulary rows (join logits). bytes_of(name) = bytes of a loaded tensor
// (0 when absent). The joins are the gathers step() runs: their count equals step_count(dims_of(c)).gathers.
template <class C, class BytesOf>
[[nodiscard]] std::vector<pair::split::Stage> decode_stages(const C& c, BytesOf&& bytes_of) {
    namespace ps = pair::split;
    std::vector<ps::Stage> out;
    const auto blk = [](std::uint32_t l, const char* n) { return "blk." + std::to_string(l) + "." + n; };
    const auto sum = [&](std::uint32_t l, std::initializer_list<const char*> names) {
        double b = 0.0;
        for (const char* n : names) b += static_cast<double>(bytes_of(blk(l, n)));
        return b;
    };
    const auto add = [&](std::string_view name, std::uint32_t l, ps::Axis axis, ps::Join join, std::uint32_t units, double bytes,
                         double join_row) -> ps::Stage& {
        ps::Stage s;
        s.name = name;
        s.layer = l;
        s.axis = axis;
        s.join = join;
        s.units = units;
        s.bytes = bytes;
        s.join_bytes_per_row = join_row;
        out.push_back(s);
        return out.back();
    };
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const std::uint32_t H = c.heads[l];
        add("attn inputs", l, ps::Axis::replicated, ps::Join::none, 1U, sum(l, {"attn_q_a.weight", "attn_kv_a_mqa.weight"}), 0.0);
        add("attn heads", l, ps::Axis::heads, ps::Join::gather, H,
            sum(l, {"attn_gate.weight", "attn_q_b.weight", "attn_k_b.weight", "attn_v_b.weight"}), 4.0 * H * c.v_head);
        add("o_proj rows", l, ps::Axis::columns, ps::Join::gather, c.hidden / 64U, sum(l, {"attn_output.weight"}), 4.0 * c.hidden);
        if (c.dense[l] != 0U) {
            add("ffn gate/up rows", l, ps::Axis::columns, ps::Join::gather, c.dense_ff / 64U, sum(l, {"ffn_gate.weight", "ffn_up.weight"}),
                4.0 * c.dense_ff);
            add("ffn down rows", l, ps::Axis::columns, ps::Join::gather, c.hidden / 64U, sum(l, {"ffn_down.weight"}), 4.0 * c.hidden);
        } else {
            add("router + latent down", l, ps::Axis::replicated, ps::Join::none, 1U,
                sum(l, {"ffn_gate_inp.weight", "ffn_routed_down.weight"}), 0.0);
            add("shared gate/up rows", l, ps::Axis::columns, ps::Join::none, c.shared_ff / 64U,
                sum(l, {"ffn_gate_shexp.weight", "ffn_up_shexp.weight"}), 0.0);
            auto& e = add("routed slots", l, ps::Axis::slots, ps::Join::slots, c.top_k,
                          sum(l, {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) / c.experts, 4.0 * c.latent);
            e.pool = c.experts;
            add("latent up + shared down", l, ps::Axis::replicated, ps::Join::none, 1U,
                sum(l, {"ffn_routed_up.weight", "ffn_down_shexp.weight"}), 0.0);
        }
    }
    add("head rows", c.layers, ps::Axis::vocab, ps::Join::gather, c.vocab / 64U, static_cast<double>(bytes_of(std::string("output.weight"))),
        4.0 * c.vocab);
    return out;
}

[[nodiscard]] inline StepCount step_count(const Dims& d) {
    if (d.dense_layers > d.layers) throw std::invalid_argument("hy4 tp: dense layers");
    StepCount s;
    const std::uint32_t moe_layers = d.layers - d.dense_layers;
    s.gathers = 2U * d.layers + 2U * d.dense_layers + moe_layers + 1U;
    s.bytes = 4U * (d.heads_sum / 2U * d.v_head + std::uint64_t{d.layers} * (d.hidden / 2U) +
                    std::uint64_t{d.dense_layers} * (d.dense_ff / 2U + d.hidden / 2U) +
                    std::uint64_t{moe_layers} * moe(0U, d.top_k, d.latent, d.shared_ff).slot + d.vocab / 2U);
    return s;
}

// ---- TP2 cross-node Engram ordinal sharding (PR-4: Rank 0 -> {0,2,...}, Rank 1 -> {1,3,...}) ----
// Piggybacks each pair (2p, 2p+1) onto the existing FFN TP join at layer engram_layers[p] - 1
// (L0 for {0,1}, L10 for {2,3} on Hy4/Hy4.1 {1,11,21,31}): 0 extra USB4 RTTs, 2x cluster cache
// capacity, 0.5x per-node NVMe IOPS, bitwise EXACT parity vs unsharded TP2.
[[nodiscard]] constexpr std::uint32_t engram_owner_rank(std::uint32_t ordinal) noexcept {
    return ordinal & 1U;
}

[[nodiscard]] constexpr std::uint32_t engram_peer_ordinal(std::uint32_t ordinal) noexcept {
    return ordinal ^ 1U;
}

[[nodiscard]] constexpr std::uint32_t engram_local_ordinal_for_pair(std::uint32_t pair, std::uint32_t rank) noexcept {
    return 2U * pair + (rank & 1U);
}

[[nodiscard]] constexpr std::uint32_t engram_peer_ordinal_for_pair(std::uint32_t pair, std::uint32_t rank) noexcept {
    return 2U * pair + ((rank & 1U) ^ 1U);
}

struct EngramShardPlan {
    bool active = false;
    std::uint32_t rank = 0;
    std::uint32_t total_ordinals = 0;
    std::vector<std::uint32_t> local_ordinals;
    std::vector<std::uint32_t> exchange_layers;  // pair p exchanges (2p, 2p+1) on FFN join of exchange_layers[p]
};

[[nodiscard]] inline EngramShardPlan make_engram_shard_plan(std::span<const std::uint32_t> engram_layers,
                                                            std::uint32_t rank, std::uint32_t world,
                                                            bool enabled) {
    EngramShardPlan plan;
    plan.rank = rank;
    plan.total_ordinals = static_cast<std::uint32_t>(engram_layers.size());
    if (!enabled || world != 2U || rank > 1U || engram_layers.size() < 2U || (engram_layers.size() % 2U) != 0U) {
        return plan;
    }
    if (engram_layers[0] == 0U) return plan;
    const std::size_t pairs = engram_layers.size() / 2U;
    std::vector<std::uint32_t> exchange;
    exchange.reserve(pairs);
    for (std::size_t p = 0; p < pairs; ++p) {
        if (engram_layers[p] == 0U) return plan;
        const std::uint32_t ex_layer = engram_layers[p] - 1U;
        if (ex_layer >= engram_layers[2U * p] || ex_layer >= engram_layers[2U * p + 1U]) return plan;
        if (p != 0U && ex_layer <= exchange.back()) return plan;
        exchange.push_back(ex_layer);
    }
    plan.active = true;
    plan.exchange_layers = std::move(exchange);
    plan.local_ordinals.reserve(pairs);
    for (std::uint32_t p = 0; p < pairs; ++p) {
        plan.local_ordinals.push_back(engram_local_ordinal_for_pair(p, rank));
    }
    return plan;
}

[[nodiscard]] inline int engram_exchange_pair_at_layer(const EngramShardPlan& plan, std::uint32_t layer) noexcept {
    if (!plan.active) return -1;
    for (std::size_t p = 0; p < plan.exchange_layers.size(); ++p) {
        if (plan.exchange_layers[p] == layer) return static_cast<int>(p);
    }
    return -1;
}

// 16-byte aligned piggyback wire layout: [FFN wire payload | pad | raw Engram ordinal bytes | pad].
// Satisfies 2B (BF16), 4B (FP32 / INT8_G256 words), and 16B (float4 / DMA) alignment.
struct PiggybackLayout {
    std::size_t payload_bytes = 0;
    std::size_t engram_offset = 0;
    std::size_t engram_bytes = 0;
    std::size_t slot_bytes = 0;
};

[[nodiscard]] constexpr PiggybackLayout make_piggyback_layout(std::size_t payload_bytes,
                                                              std::size_t engram_bytes) noexcept {
    const std::size_t offset = (payload_bytes + 15U) & ~std::size_t{15U};
    const std::size_t slot = (offset + engram_bytes + 15U) & ~std::size_t{15U};
    return {payload_bytes, offset, engram_bytes, slot};
}

// ---- TP2/EP2 expert-ID sharding (Rank 0 -> [0, experts/2), Rank 1 -> [experts/2, experts)) ----
// Replaces slot-order partitioning (slots 0..top_k/2-1 vs top_k/2..top_k-1) for FAST/TURBO AllReduce:
//   - 0% cross-rank duplicate expert weight reads in R=2..8 expert_rows_union (-1.8 ms @ R=8 on Hy4.1-INT4),
//   - halves per-node resident expert RAM (-36.75 GiB/node, -73.5 GiB cluster RAM on 41L x 512-expert Hy4.1-INT4),
//   - reusable by any 2-rank MoE model with an even expert bank.
struct IdEp2Plan {
    bool active = false;
    std::uint32_t rank = 0;
    std::uint32_t total_experts = 0;
    std::uint32_t expert_first = 0;   // inclusive global expert ID owned by this rank
    std::uint32_t expert_end = 0;     // exclusive global expert ID owned by this rank
    std::uint32_t local_experts = 0;  // expert_end - expert_first (experts/2 when active, total_experts when inactive)

    [[nodiscard]] constexpr std::uint32_t split_expert() const noexcept { return total_experts / 2U; }

    [[nodiscard]] constexpr bool owns(std::uint32_t expert) const noexcept {
        return expert >= expert_first && expert < expert_end;
    }

    [[nodiscard]] inline std::uint32_t owner_rank(std::uint32_t expert) const {
        if (expert >= total_experts) throw std::out_of_range("hy4 id-ep2: expert id out of range");
        if (!active) return 0U;
        return expert < split_expert() ? 0U : 1U;
    }

    [[nodiscard]] inline std::uint32_t local_index(std::uint32_t expert) const {
        if (!owns(expert)) throw std::out_of_range("hy4 id-ep2: expert id not owned by rank");
        return expert - expert_first;
    }

    [[nodiscard]] inline std::uint32_t global_index(std::uint32_t local_expert) const {
        if (local_expert >= local_experts) throw std::out_of_range("hy4 id-ep2: local expert index out of range");
        return expert_first + local_expert;
    }

    [[nodiscard]] inline pair::experts::Residency residency() const {
        if (total_experts == 0U) throw std::invalid_argument("hy4 id-ep2: total_experts must be > 0");
        if (!active) return pair::experts::Residency::from_bounds({0U, total_experts});
        return pair::experts::Residency::from_bounds({0U, split_expert(), total_experts});
    }

    [[nodiscard]] constexpr std::uint64_t resident_bytes_per_rank(std::uint64_t bytes_per_expert,
                                                                  std::uint32_t moe_layers) const noexcept {
        return std::uint64_t{local_experts} * bytes_per_expert * std::uint64_t{moe_layers};
    }

    [[nodiscard]] constexpr std::uint64_t saved_bytes_per_rank(std::uint64_t bytes_per_expert,
                                                               std::uint32_t moe_layers) const noexcept {
        if (!active) return 0U;
        return std::uint64_t{total_experts - local_experts} * bytes_per_expert * std::uint64_t{moe_layers};
    }

    [[nodiscard]] constexpr std::uint64_t cluster_saved_bytes(std::uint64_t bytes_per_expert,
                                                              std::uint32_t moe_layers) const noexcept {
        return 2U * saved_bytes_per_rank(bytes_per_expert, moe_layers);
    }
};

[[nodiscard]] inline IdEp2Plan make_id_ep2_plan(std::uint32_t experts, std::uint32_t rank, std::uint32_t world,
                                                bool enabled = true) {
    IdEp2Plan plan;
    plan.rank = rank;
    plan.total_experts = experts;
    plan.expert_first = 0U;
    plan.expert_end = experts;
    plan.local_experts = experts;
    if (!enabled || world != 2U || rank > 1U || experts < 2U || (experts % 2U) != 0U) {
        return plan;
    }
    const Range r = half(experts, rank);
    plan.active = true;
    plan.expert_first = static_cast<std::uint32_t>(r.first);
    plan.expert_end = static_cast<std::uint32_t>(r.first + r.count);
    plan.local_experts = static_cast<std::uint32_t>(r.count);
    return plan;
}

// Row-major slot indices (`r * top_k + k`) of `ids` ([rows][top_k]) owned by `plan.rank`, preserving slot order.
[[nodiscard]] inline std::vector<std::uint32_t> id_ep2_owned_slots(const IdEp2Plan& plan,
                                                                   std::span<const std::uint32_t> ids,
                                                                   std::uint32_t top_k) {
    if (top_k == 0U || ids.size() % top_k != 0U) {
        throw std::invalid_argument("hy4 id-ep2: ids must be [rows][top_k]");
    }
    std::vector<std::uint32_t> out;
    out.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] >= plan.total_experts) throw std::out_of_range("hy4 id-ep2: expert id out of range");
        if (plan.owns(ids[i])) out.push_back(static_cast<std::uint32_t>(i));
    }
    return out;
}

// Sorted deduplicated global expert IDs touched by `ids` that `plan.rank` owns (expert_rows_union across R=1..8).
// Across Rank 0 and Rank 1, the returned sets are strictly disjoint (0 cross-rank duplicate expert weight reads).
[[nodiscard]] inline std::vector<std::uint32_t> id_ep2_owned_unique_experts(const IdEp2Plan& plan,
                                                                            std::span<const std::uint32_t> ids) {
    std::vector<std::uint32_t> out;
    out.reserve(ids.size());
    for (const std::uint32_t e : ids) {
        if (e >= plan.total_experts) throw std::out_of_range("hy4 id-ep2: expert id out of range");
        if (plan.owns(e)) out.push_back(e);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// ---- Column-split Q8_0 block alignment & 128 -> 85 AllReduce plan (FAST / TURBO) ----
// Megatron column-parallel splits for attn_output, dense ffn_down, and MoE ffn_down_shexp:
// every per-rank input-column half must land on an exact 32-element Q8_0 block boundary (0 re-quantization),
// fusing attn_o + o_proj (2 -> 1), dense ffn_gate/up + ffn_down (2 -> 1), and local routed MoE pre-combine +
// ffn_down_shexp into a single [R, hidden] AllReduce per sub-block (2*L + 1 = 85 collectives on 42L Hy4).
inline constexpr std::size_t kQ8_0BlockElems = 32U;
inline constexpr std::size_t kQ8_0BlockBytes = 34U;  // 2 B FP16 scale + 32 x 1 B int8 quants

struct Q8_0ColSplit {
    std::size_t in_cols = 0;         // full K input dimension
    std::size_t out_rows = 0;        // full N output dimension (e.g. hidden = 3072)
    std::size_t col_first = 0;       // rank's first input column
    std::size_t col_count = 0;       // rank's input columns (in_cols / 2)
    std::size_t block_first = 0;     // rank's first 32-elem Q8_0 block along K
    std::size_t block_count = 0;     // rank's Q8_0 blocks along K (col_count / 32)
    std::size_t total_blocks = 0;    // full row Q8_0 blocks (in_cols / 32)
    std::size_t row_byte_offset = 0; // byte offset of rank's slice within a full Q8_0 row
    std::size_t row_bytes = 0;       // Q8_0 bytes per output row owned by this rank
    std::size_t full_row_bytes = 0;  // Q8_0 bytes per full unsplit output row

    [[nodiscard]] constexpr std::uint64_t shard_bytes() const noexcept {
        return std::uint64_t{out_rows} * std::uint64_t{row_bytes};
    }

    [[nodiscard]] constexpr std::uint64_t full_bytes() const noexcept {
        return std::uint64_t{out_rows} * std::uint64_t{full_row_bytes};
    }
};

[[nodiscard]] inline Q8_0ColSplit q8_0_col_split(std::size_t in_cols, std::size_t out_rows, std::uint32_t rank) {
    if (out_rows == 0U) throw std::invalid_argument("hy4 tp q8_0 col split: out_rows must be > 0");
    const Range cols = half(in_cols, rank);  // validates rank <= 1, in_cols > 0, in_cols % 2 == 0
    if (cols.count == 0U || (cols.count % kQ8_0BlockElems) != 0U) {
        throw std::invalid_argument(
            "hy4 tp q8_0 col split: per-rank input columns must be a positive multiple of 32 (Q8_0 block)");
    }
    Q8_0ColSplit s;
    s.in_cols = in_cols;
    s.out_rows = out_rows;
    s.col_first = cols.first;
    s.col_count = cols.count;
    s.block_first = cols.first / kQ8_0BlockElems;
    s.block_count = cols.count / kQ8_0BlockElems;
    s.total_blocks = in_cols / kQ8_0BlockElems;
    s.row_byte_offset = s.block_first * kQ8_0BlockBytes;
    s.row_bytes = s.block_count * kQ8_0BlockBytes;
    s.full_row_bytes = s.total_blocks * kQ8_0BlockBytes;
    return s;
}

struct AllReduce85LayerPlan {
    std::uint32_t layer = 0;
    bool dense = false;
    Q8_0ColSplit attn_output{};    // [hidden, heads[l] * v_head] split by input columns
    Q8_0ColSplit ffn_down{};       // dense: [hidden, dense_ff]; MoE: ffn_down_shexp [hidden, shared_ff]
};

struct AllReduce85WireBudget {
    std::uint32_t rows = 0;
    std::uint32_t collectives = 0;              // 2*L + 1 (85 on 42L Hy4)
    std::uint32_t hidden_allreduces = 0;        // 2*L (84 on 42L Hy4)
    std::size_t elems_per_allreduce = 0;        // rows * hidden
    std::size_t int8_bytes_per_allreduce = 0;   // exact INT8_G256 payload bytes per [R, hidden] AllReduce
    std::size_t int8_slot_bytes = 0;            // 16B-aligned buffer slot stride for [2][slot] exchange
    std::size_t bf16_bytes_per_allreduce = 0;   // 2 * rows * hidden
    std::size_t head_pick_bytes = 0;            // 8 * rows (greedy split-argmax)
    std::size_t engram_piggyback_bytes = 0;     // optional PR-4 Engram piggyback bytes (0 extra RTTs)
    std::uint64_t int8_total_bytes = 0;         // hidden_allreduces * int8_bytes + head_pick + engram
    std::uint64_t bf16_total_bytes = 0;         // hidden_allreduces * bf16_bytes + head_pick + engram
};

struct AllReduce85Plan {
    bool active = false;
    std::uint32_t rank = 0;
    std::uint32_t layers = 0;
    std::uint32_t dense_layers = 0;
    std::uint32_t moe_layers = 0;
    std::uint32_t hidden = 0;
    std::uint32_t vocab = 0;
    bool hidden_int8_aligned = false;           // hidden % 256 == 0 (zero-padding fast-path on all R >= 1)
    std::uint32_t attn_allreduces = 0;          // L
    std::uint32_t ffn_allreduces = 0;           // L (dense_layers + moe_layers)
    std::uint32_t head_collectives = 0;         // 1 (8 B/row split-argmax)
    std::uint32_t total_collectives = 0;        // 2*L + 1 (85 on Hy4)
    std::uint32_t legacy_e0_gathers = 0;        // 2*L + 2*dense + moe + 1 (128 on Hy4)
    std::uint32_t eliminated_collectives = 0;   // L + dense (43 on Hy4)
    std::uint64_t shexp_saved_bytes_per_rank = 0;
    std::vector<AllReduce85LayerPlan> layer_splits;

    [[nodiscard]] constexpr std::uint32_t hidden_allreduces() const noexcept {
        return attn_allreduces + ffn_allreduces;
    }

    // Exact wire byte budget for `rows` (R=1..8) decode/verify rows + optional 0-RTT Engram piggyback bytes.
    [[nodiscard]] inline AllReduce85WireBudget wire_budget(std::uint32_t rows,
                                                           std::size_t engram_piggyback_bytes = 0U) const {
        if (rows == 0U) throw std::invalid_argument("hy4 allreduce85: rows must be > 0");
        namespace iw = pair::int8_g256_wire;
        AllReduce85WireBudget b;
        b.rows = rows;
        b.collectives = total_collectives;
        b.hidden_allreduces = hidden_allreduces();
        b.elems_per_allreduce = iw::rows_elems(rows, hidden);
        b.int8_bytes_per_allreduce = iw::wire_bytes(b.elems_per_allreduce);
        b.int8_slot_bytes = iw::aligned_slot_bytes(b.elems_per_allreduce);
        b.bf16_bytes_per_allreduce = b.elems_per_allreduce * 2U;
        b.head_pick_bytes = std::size_t{rows} * 8U;
        b.engram_piggyback_bytes = engram_piggyback_bytes;
        b.int8_total_bytes = std::uint64_t{b.hidden_allreduces} * b.int8_bytes_per_allreduce + b.head_pick_bytes +
                             b.engram_piggyback_bytes;
        b.bf16_total_bytes = std::uint64_t{b.hidden_allreduces} * b.bf16_bytes_per_allreduce + b.head_pick_bytes +
                             b.engram_piggyback_bytes;
        return b;
    }
};

[[nodiscard]] inline AllReduce85Plan make_allreduce_85_plan(std::span<const std::uint32_t> heads,
                                                            std::span<const std::uint8_t> dense, std::uint32_t v_head,
                                                            std::uint32_t hidden, std::uint32_t dense_ff,
                                                            std::uint32_t shared_ff, std::uint32_t vocab,
                                                            std::uint32_t rank, std::uint32_t world,
                                                            bool enabled = true) {
    if (heads.empty() || heads.size() != dense.size()) {
        throw std::invalid_argument("hy4 allreduce85: heads and dense spans must be non-empty and equal length");
    }
    if (v_head == 0U || hidden == 0U || vocab == 0U) {
        throw std::invalid_argument("hy4 allreduce85: v_head, hidden, and vocab must be > 0");
    }
    AllReduce85Plan p;
    p.rank = rank;
    p.layers = static_cast<std::uint32_t>(heads.size());
    for (const std::uint8_t d : dense) p.dense_layers += d != 0U ? 1U : 0U;
    p.moe_layers = p.layers - p.dense_layers;
    p.hidden = hidden;
    p.vocab = vocab;
    p.hidden_int8_aligned = (hidden % pair::int8_g256_wire::kGroupElems) == 0U;
    p.legacy_e0_gathers = 2U * p.layers + 2U * p.dense_layers + p.moe_layers + 1U;
    if (!enabled || world != 2U || rank > 1U) {
        return p;
    }
    (void)half(hidden, rank);
    (void)half(vocab, rank);
    p.layer_splits.reserve(p.layers);
    for (std::uint32_t l = 0; l < p.layers; ++l) {
        if (heads[l] == 0U || (heads[l] % 2U) != 0U) {
            throw std::invalid_argument("hy4 allreduce85: attention heads per layer must be positive and even");
        }
        AllReduce85LayerPlan lp;
        lp.layer = l;
        lp.dense = dense[l] != 0U;
        lp.attn_output = q8_0_col_split(std::size_t{heads[l]} * v_head, hidden, rank);
        if (lp.dense) {
            lp.ffn_down = q8_0_col_split(dense_ff, hidden, rank);
        } else {
            lp.ffn_down = q8_0_col_split(shared_ff, hidden, rank);
            p.shexp_saved_bytes_per_rank += lp.ffn_down.shard_bytes();
        }
        p.layer_splits.push_back(lp);
    }
    p.active = true;
    p.attn_allreduces = p.layers;
    p.ffn_allreduces = p.layers;
    p.head_collectives = 1U;
    p.total_collectives = p.attn_allreduces + p.ffn_allreduces + p.head_collectives;
    p.eliminated_collectives = p.legacy_e0_gathers - p.total_collectives;
    return p;
}

template <class C>
[[nodiscard]] AllReduce85Plan make_allreduce_85_plan(const C& c, std::uint32_t rank, std::uint32_t world,
                                                     bool enabled = true) {
    return make_allreduce_85_plan(std::span<const std::uint32_t>(c.heads.data(), c.layers),
                                  std::span<const std::uint8_t>(c.dense.data(), c.layers), c.v_head, c.hidden,
                                  c.dense_ff, c.shared_ff, c.vocab, rank, world, enabled);
}

// FAST/TURBO 85-collective column-split AllReduce + optional ID-sharded EP2 stage description for pair::split::plan().
// Every attn_output, dense ffn_down, and MoE ffn_down_shexp is column-split on exact 32-elem Q8_0 block boundaries;
// routed MoE slots pre-combine locally and fuse with ffn_down_shexp into 1 [R, hidden] AllReduce per layer (2*L + 1 = 85).
template <class C, class BytesOf>
[[nodiscard]] std::vector<pair::split::Stage> decode_stages_allreduce_85(const C& c, BytesOf&& bytes_of,
                                                                         bool id_ep2 = true, bool int8_wire = true) {
    namespace ps = pair::split;
    (void)make_allreduce_85_plan(c, 0U, 2U, true);  // validate all Q8_0 32-elem block splits up front
    const double ar_join_bytes =
        int8_wire ? static_cast<double>(pair::int8_g256_wire::wire_bytes(c.hidden)) : 2.0 * static_cast<double>(c.hidden);
    std::vector<ps::Stage> out;
    const auto blk = [](std::uint32_t l, const char* n) { return "blk." + std::to_string(l) + "." + n; };
    const auto sum = [&](std::uint32_t l, std::initializer_list<const char*> names) {
        double b = 0.0;
        for (const char* n : names) b += static_cast<double>(bytes_of(blk(l, n)));
        return b;
    };
    const auto add = [&](std::string_view name, std::uint32_t l, ps::Axis axis, ps::Join join, std::uint32_t units,
                         double bytes, double join_row) -> ps::Stage& {
        ps::Stage s;
        s.name = name;
        s.layer = l;
        s.axis = axis;
        s.join = join;
        s.units = units;
        s.bytes = bytes;
        s.join_bytes_per_row = join_row;
        out.push_back(s);
        return out.back();
    };
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const std::uint32_t H = c.heads[l];
        add("attn inputs", l, ps::Axis::replicated, ps::Join::none, 1U,
            sum(l, {"attn_q_a.weight", "attn_kv_a_mqa.weight"}), 0.0);
        add("attn heads + o_proj col-split", l, ps::Axis::heads, ps::Join::reduce, H,
            sum(l, {"attn_gate.weight", "attn_q_b.weight", "attn_k_b.weight", "attn_v_b.weight", "attn_output.weight"}),
            ar_join_bytes);
        if (c.dense[l] != 0U) {
            add("ffn gate/up + down col-split", l, ps::Axis::columns, ps::Join::reduce, c.dense_ff / 64U,
                sum(l, {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}), ar_join_bytes);
        } else {
            add("router + latent down", l, ps::Axis::replicated, ps::Join::none, 1U,
                sum(l, {"ffn_gate_inp.weight", "ffn_routed_down.weight"}), 0.0);
            add("shared gate/up + down col-split", l, ps::Axis::columns, ps::Join::none, c.shared_ff / 64U,
                sum(l, {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}), 0.0);
            add("latent up", l, ps::Axis::replicated, ps::Join::none, 1U, sum(l, {"ffn_routed_up.weight"}), 0.0);
            auto& e = add("routed experts + fused allreduce", l, ps::Axis::slots, ps::Join::reduce, c.top_k,
                          sum(l, {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) / c.experts,
                          ar_join_bytes);
            e.pool = c.experts;
            e.resident = id_ep2;
        }
    }
    add("head split-argmax", c.layers, ps::Axis::vocab, ps::Join::pick, c.vocab / 64U,
        static_cast<double>(bytes_of(std::string("output.weight"))), 8.0);
    return out;
}

}  // namespace strix::hy4::tp
