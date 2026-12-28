#pragma once

// Schedule of a batched DSpark draft: several sequence contexts drafted in one forward of the drafter.
//
// A draft of one context runs block_size rows through the three stages and scores `depth` leading rows on the head.
// Rows of different contexts are independent in every stateless operation (hyper-connection sites, norms, A8
// quantization, the Q8_0 projections, the router, the experts, the combine and the head product): each of those
// kernels computes a row from that row's operands only, in the declared order, whatever the launch's row count. The
// batched forward therefore runs those operations once over the rows of every lane of a pass, and keeps per lane only
// what owns per-context state or a per-context domain: the token embedding of the lane's block, the block attention
// over the lane's ring, and the Markov chain over the lane's vocabulary.
//
// What a pass reads once instead of once per lane: the Q8_0 projections of every stage (q_a, q_b, kv, out_b) in
// product launches of product_rows rows, and the head rows of the lanes that share a vocabulary domain. The grouped
// output projection (out_a), the shared expert and the routed experts keep the per-lane slot shape of the single draft
// (one slot per lane and group, at most route_slot_rows entries per routed slot), launched once for the pass.
//
// Exactness: with wide_rows == 0 every product launch of a pass uses the kernel instantiation the single draft uses
// for the same tensor (same_bucket_parts keeps a part's row count in the single draft's row class), so a row's
// arithmetic is the same machine code on the same operands. The head packs rows of several lanes into one launch of
// at most product_rows rows: its row class can differ from the single draft's (a depth-1 draft alone is a one-row
// launch), which relies on the product kernels' row-count independence, the contract the target's verify windows
// already use. wide_rows 16 / 32 moves the projections and the head to the wide-row kernel at that row count.
// The device gate compares every draft's tokens and confidence bits against the serial loop.
//
// Host only: no device dependencies. Used by DeviceDrafter (HIP) and CudaDrafter (CUDA).

#include "strix/deepseek41/dspark/ds41_dspark.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_DS41_DSPARK_BATCH_HD __host__ __device__
#else
#define STRIX_DS41_DSPARK_BATCH_HD
#endif

namespace strix::ds41::dspark::batch {

// Rows of one LDS-staged product launch (hip_ds41_formats.hpp product_max_rows).
inline constexpr std::uint32_t product_rows = 8;
// Entries of one routed-expert slot and the slots of one lane (DeviceDrafter::Impl::route_slot_rows / route_slots).
inline constexpr std::uint32_t route_slot_rows = 4;
inline constexpr std::uint32_t lane_entries = block_size * top_k;
inline constexpr std::uint32_t lane_route_slots = lane_entries + lane_entries / route_slot_rows;
// The hyper-connection mix launch takes at most 256 rows (one thread per row).
inline constexpr std::uint32_t max_pass_lanes = 48;
inline constexpr std::uint32_t default_pass_lanes = 16;
static_assert(max_pass_lanes * block_size <= 256U);
static_assert(block_size > product_rows / 2U && block_size <= product_rows,
              "a single draft's block is in the widest product row class");

// STRIX_DS41_DSPARK_BATCH_1PASS=1: the batched forward (default 0: one draft per context, the incumbent).
// STRIX_DS41_DSPARK_BATCH_LANES=1..48: contexts of one pass (default 16; more contexts take several passes).
// STRIX_DS41_DSPARK_BATCH_WIDE=0|16|32: rows of one wide-row launch of the projections and the head (0: the single
// draft's kernels).
struct Config {
    bool one_pass = false;
    std::uint32_t pass_lanes = default_pass_lanes;
    std::uint32_t wide_rows = 0;
    [[nodiscard]] bool operator==(const Config&) const = default;
};

[[nodiscard]] inline Config parse_config(const char* one_pass, const char* lanes, const char* wide,
                                       bool default_one_pass = false) {
    Config c;
    c.one_pass = default_one_pass;
    const auto text = [](const char* v) { return v != nullptr && *v != '\0'; };
    if (text(one_pass)) {
        const std::string v = one_pass;
        if (v != "0" && v != "1") throw std::invalid_argument("STRIX_DS41_DSPARK_BATCH_1PASS must be 0 or 1");
        c.one_pass = v == "1";
    }
    if (text(lanes)) {
        std::uint32_t n = 0;
        for (const char* p = lanes; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9' || n > max_pass_lanes) throw std::invalid_argument("STRIX_DS41_DSPARK_BATCH_LANES must be 1..48");
            n = n * 10U + static_cast<std::uint32_t>(*p - '0');
        }
        if (n == 0U || n > max_pass_lanes) throw std::invalid_argument("STRIX_DS41_DSPARK_BATCH_LANES must be 1..48");
        c.pass_lanes = n;
    }
    if (text(wide)) {
        const std::string v = wide;
        if (v != "0" && v != "16" && v != "32") throw std::invalid_argument("STRIX_DS41_DSPARK_BATCH_WIDE must be 0, 16 or 32");
        c.wide_rows = v == "0" ? 0U : v == "16" ? 16U : 32U;
    }
    return c;
}

// Shared input to the device bindings. The sequence identifies a saved context.
struct DraftRequest {
    std::uint32_t sequence, token, depth;
};

// What the schedule needs to know of one request: its context's vocabulary domain. Lanes with the same non-empty
// core prefix share core head launches (including shortlist contexts with per-context extra rows, whose extra rows
// are scored into each context's own buffer).
struct LaneRequest {
    std::uint32_t sequence = 0;
    std::uint32_t depth = block_size;
    std::uint32_t core = vocab;
    std::uint32_t extras = 0;
};

// What must hold for the batched forward to stand in for the serial loop.
struct Eligibility {
    std::uint32_t world = 1;      // the split head exchanges per lane unless coop_batch is enabled
    bool device_routes = true;    // STRIX_DS41_DSPARK_GPU_ROUTES=0 builds routes on the host with a sync per lane
    std::uint32_t capacity = 0;   // lanes the device scratch was sized for (0: none allocated)
    bool coop_batch = false;      // world == 2 cooperative EP2+TP2 batched drafting
};

struct Lane {
    std::uint32_t request = 0;   // index in the call's requests
    std::uint32_t sequence = 0;
    std::uint32_t depth = 0;
    std::uint32_t extras = 0;    // this lane's per-context extra vocabulary rows
    std::uint32_t row0 = 0;       // first of its block_size rows in the pass
    std::uint32_t head_row0 = 0;  // first of its depth rows among the pass's head rows
    std::uint32_t group = 0;      // its head group
};

// Lanes whose core head rows are scored by the same launches: rows [row0, row0 + rows) of the pass's head rows,
// logits at float offset logit_offset as [rows][core].
struct HeadGroup {
    std::uint32_t core = 0;
    bool own_extras = false;      // at least one lane in this group has extra ids scored into its context's buffer
    std::uint32_t row0 = 0, rows = 0;
    std::uint64_t logit_offset = 0;
    std::vector<std::uint32_t> lanes;  // indices into Pass::lanes, ascending
};

struct Pass {
    std::vector<Lane> lanes;           // request order
    std::vector<HeadGroup> groups;     // first-lane order
    std::uint32_t rows = 0;            // lanes * block_size
    std::uint32_t head_rows = 0;       // sum of the depths
    // A pass of one lane (the last pass of a call whose lane count is one over a multiple of the pass size) is not a
    // batched forward: the binding runs the single draft for its request, so one lane alone is always the incumbent
    // code, whatever the call's size.
    [[nodiscard]] bool single() const noexcept { return lanes.size() == 1U; }
};

struct Schedule {
    bool batched = false;
    const char* reason = "off";
    std::vector<Pass> passes;
};

[[nodiscard]] inline Schedule plan(std::span<const LaneRequest> requests, const Config& config, const Eligibility& eligible) {
    Schedule s;
    for (const auto& r : requests)
        if (r.depth == 0U || r.depth > block_size || r.core > vocab || r.extras > vocab - r.core || r.core + r.extras == 0U)
            throw std::invalid_argument("ds41 dspark batch plan: request outside the drafter's geometry");
    if (!config.one_pass) return s;
    if (requests.size() < 2U) { s.reason = "single-lane"; return s; }
    // Two requests on one sequence share that context's device state (its extra-id logits, its candidate tables): a
    // pass writes every lane's state before it reads any, so only the serial loop keeps them independent.
    for (std::size_t i = 1; i < requests.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (requests[i].sequence == requests[j].sequence) { s.reason = "duplicate-sequence"; return s; }
    if (eligible.world != 1U && !(eligible.world == 2U && eligible.coop_batch)) { s.reason = "split-head"; return s; }
    if (!eligible.device_routes) { s.reason = "host-routes"; return s; }
    const std::uint32_t per_pass = std::min(config.pass_lanes, eligible.capacity);
    if (per_pass < 2U) { s.reason = "no-batch-scratch"; return s; }
    s.batched = true;
    s.reason = "one-pass";
    for (std::size_t first = 0; first < requests.size(); first += per_pass) {
        const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(per_pass, requests.size() - first));
        Pass p;
        p.rows = count * block_size;
        p.lanes.resize(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto& r = requests[first + i];
            auto& lane = p.lanes[i];
            lane.request = static_cast<std::uint32_t>(first + i);
            lane.sequence = r.sequence;
            lane.depth = r.depth;
            lane.extras = r.extras;
            lane.row0 = i * block_size;
            std::uint32_t g = 0;
            if (r.core != 0U && (eligible.world == 1U || r.extras == 0U))
                while (g < p.groups.size() && (p.groups[g].core != r.core || (eligible.world == 2U && p.groups[g].own_extras))) ++g;
            else
                g = static_cast<std::uint32_t>(p.groups.size());
            if (g == p.groups.size()) {
                p.groups.emplace_back();
                p.groups.back().core = r.core;
            }
            p.groups[g].own_extras = p.groups[g].own_extras || (r.extras != 0U);
            p.groups[g].lanes.push_back(i);
            p.groups[g].rows += r.depth;
            lane.group = g;
        }
        std::uint64_t offset = 0;
        for (auto& g : p.groups) {
            g.row0 = p.head_rows;
            g.logit_offset = offset;
            std::uint32_t row = g.row0;
            for (const auto i : g.lanes) {
                p.lanes[i].head_row0 = row;
                row += p.lanes[i].depth;
            }
            p.head_rows += g.rows;
            offset += std::uint64_t{g.rows} * g.core;
        }
        s.passes.push_back(std::move(p));
    }
    return s;
}

struct RowPart {
    std::uint32_t first = 0, rows = 0;
    [[nodiscard]] bool operator==(const RowPart&) const = default;
};

// rows (a multiple of block_size) in parts of block_size..product_rows rows: every part is in the row class of a
// single draft's block, so a product launch per part uses the single draft's kernel instantiation.
[[nodiscard]] inline std::vector<RowPart> same_bucket_parts(std::uint32_t rows) {
    if (rows == 0U || rows % block_size != 0U) throw std::invalid_argument("ds41 dspark batch plan: rows are whole blocks");
    // the fewest parts, of even size: rows / ceil(rows / product_rows) >= block_size for every whole-block row count
    const std::uint32_t count = (rows + product_rows - 1U) / product_rows, base = rows / count, longer = rows % count;
    std::vector<RowPart> parts;
    std::uint32_t first = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t take = base + (i < longer ? 1U : 0U);
        parts.push_back({first, take});
        first += take;
    }
    return parts;
}

// rows in parts of at most `limit` rows (the head rows of a group, the wide-row launches).
[[nodiscard]] inline std::vector<RowPart> packed_parts(std::uint32_t rows, std::uint32_t limit) {
    if (limit == 0U) throw std::invalid_argument("ds41 dspark batch plan: empty part limit");
    std::vector<RowPart> parts;
    for (std::uint32_t first = 0; first < rows; first += limit) parts.push_back({first, std::min(limit, rows - first)});
    return parts;
}

// Passes over a tensor's weights: the serial loop reads a projection once per lane and the head once per lane.
struct WeightReads {
    std::uint64_t projection = 0;  // per projection tensor (q_a, q_b, kv, out_b) and stage
    std::uint64_t head = 0;        // the core head rows
    [[nodiscard]] bool operator==(const WeightReads&) const = default;
};
[[nodiscard]] inline WeightReads serial_weight_reads(std::span<const LaneRequest> requests) {
    return {requests.size(), requests.size()};
}
[[nodiscard]] inline WeightReads batched_weight_reads(const Schedule& s, const Config& config) {
    WeightReads reads;
    for (const auto& p : s.passes) {
        if (p.single()) {  // the single draft: one read of each, as the serial loop
            ++reads.projection;
            ++reads.head;
            continue;
        }
        reads.projection += config.wide_rows != 0U ? packed_parts(p.rows, config.wide_rows).size() : same_bucket_parts(p.rows).size();
        for (const auto& g : p.groups)
            if (g.core != 0U) reads.head += packed_parts(g.rows, config.wide_rows != 0U ? config.wide_rows : product_rows).size();
    }
    return reads;
}

// Device bytes of the batched forward's scratch for `lanes` lanes per pass (DeviceDrafter::Impl::BatchScratch; keep
// in step with it).
[[nodiscard]] inline std::uint64_t scratch_bytes(std::uint32_t lanes) {
    if (lanes == 0U) return 0U;
    using u64 = std::uint64_t;
    const u64 M = u64{lanes} * block_size, L = lanes, K = top_k;
    u64 e4 = 0, e1 = 0;
    e4 += 2U * M * stream_width;                          // streams, streams2
    e4 += 4U * M * mix_count + M * (mix_count + 1U);      // attn_mix, ffn_mix, pre_mix, identity, mix_scratch
    e4 += 3U * M * hidden;                                // x, xn, y
    e4 += 2U * M * hidden;                                // head x, head xn
    e4 += 2U * M * q_rank + 2U * M * q_width;             // qa, qan, q, o
    e4 += M * o_width;                                    // low
    e4 += 2U * M * head_dim;                              // kv, kv_normed
    e1 += M * entry_bytes;                                // block_entries
    e1 += M * q_width;                                    // codes (the widest quantized operand: o in o_groups rows)
    e4 += 2U * (M * q_width / 32U);                       // deltas, sums
    e4 += M * max_experts + 2U * M * K;                       // scores, route_weights, ids
    e1 += M * K * inter + M * inter;                      // act_codes, shared_codes
    e4 += 2U * (M * K * inter / 32U) + 2U * (M * inter / 32U);
    e4 += M * K * hidden + M * hidden;                    // raw, shared_out
    e4 += L + (L + 1U) + M;                               // shared routes
    e4 += L * o_groups + (L * o_groups + 1U) + M * o_groups;  // out_a routes
    e4 += L * lane_route_slots + (L * lane_route_slots + 1U) + 3U * M * K + M;  // routed routes
    e4 += M * vocab;                                      // logits
    e4 += M * markov_rank + M;                            // markov, confidence
    return 4U * e4 + e1;
}

// The MoE routes of one lane's rows (ids[(row0 + r) * k_top + k]), every index shifted by the lane's base; the one
// route builder of the drafter: the single draft is the lane at row0 = 0, slot0 = 0 (build_routes_kernel), a batched
// pass one lane per block (build_lane_routes_kernel). The union of the lane's experts in ascending id, in slots of at
// most slot_rows entries (an expert with more entries takes several consecutive slots: each entry's product is
// independent of the others, so the results do not change), the lane's slots padded to max_slots with empty ones, so
// launches need no host sync. begins[slot0 .. slot0 + max_slots] are written (the last one is the next lane's first,
// the same value). order[r * k_top + k]: the row's slots in ascending expert id. At most lane_entries selections
// (rows * k_top) and top_k per row.
STRIX_DS41_DSPARK_BATCH_HD inline void build_lane_routes(const std::uint32_t* ids, unsigned row0, unsigned rows, unsigned k_top, unsigned split,
                                                         unsigned slot_rows, unsigned slot0, unsigned max_slots,
                                                         std::uint32_t* experts_out, std::uint32_t* begins, std::uint32_t* rows_out,
                                                         std::uint32_t* slots, std::uint32_t* order, std::uint32_t* low_counts) {
    const unsigned n = rows * k_top, base = row0 * k_top;
    std::uint32_t uniq[lane_entries];
    unsigned count = 0;
    for (unsigned i = 0; i < n; ++i) {
        const std::uint32_t e = ids[base + i];
        unsigned at = 0;
        while (at < count && uniq[at] < e) ++at;
        if (at < count && uniq[at] == e) continue;
        for (unsigned j = count; j > at; --j) uniq[j] = uniq[j - 1U];
        uniq[at] = e;
        ++count;
    }
    unsigned pos = base, slot = slot0;
    begins[slot0] = base;
    for (unsigned j = 0; j < count; ++j) {
        unsigned in_slot = 0;
        for (unsigned i = 0; i < n; ++i)
            if (ids[base + i] == uniq[j]) {
                if (in_slot == slot_rows) {
                    experts_out[slot] = uniq[j];
                    begins[++slot] = pos;
                    in_slot = 0;
                }
                rows_out[pos] = row0 + i / k_top;
                slots[pos] = base + i;
                ++pos;
                ++in_slot;
            }
        experts_out[slot] = uniq[j];
        begins[++slot] = pos;
    }
    for (; slot < slot0 + max_slots; ++slot) {
        experts_out[slot] = 0U;
        begins[slot + 1U] = pos;
    }
    for (unsigned r = row0; r < row0 + rows; ++r) {
        std::uint32_t row_slots[top_k];
        for (unsigned k = 0; k < k_top; ++k) row_slots[k] = r * k_top + k;
        for (unsigned a = 1; a < k_top; ++a)
            for (unsigned b = a; b > 0U && ids[row_slots[b - 1U]] > ids[row_slots[b]]; --b) {
                const std::uint32_t t = row_slots[b];
                row_slots[b] = row_slots[b - 1U];
                row_slots[b - 1U] = t;
            }
        unsigned low = 0;
        for (unsigned k = 0; k < k_top; ++k) {
            order[r * k_top + k] = row_slots[k];
            low += ids[row_slots[k]] < split ? 1U : 0U;
        }
        low_counts[r] = low;
    }
}

// Expert-parallel variant of build_lane_routes: routes only experts in [expert_first, expert_first + expert_count),
// remapping experts_out to local indices [0, expert_count). For each row, stores the local slots in ascending expert
// order in order[r * k_top ..] and their count in local_counts[r], preserving exact low/high summation order.
STRIX_DS41_DSPARK_BATCH_HD inline void build_ep_lane_routes(
    const std::uint32_t* ids, unsigned row0, unsigned rows, unsigned k_top, unsigned expert_first, unsigned expert_count,
    unsigned slot_rows, unsigned slot0, unsigned max_slots, std::uint32_t* experts_out, std::uint32_t* begins,
    std::uint32_t* rows_out, std::uint32_t* slots, std::uint32_t* order, std::uint32_t* local_counts) {
    const unsigned n = rows * k_top, base = row0 * k_top;
    const unsigned expert_end = expert_first + expert_count;
    std::uint64_t seen_lo = 0ULL, seen_hi = 0ULL;
    for (unsigned i = 0; i < n; ++i) {
        const std::uint32_t e = ids[base + i];
        if (e >= expert_first && e < expert_end) {
            const unsigned le = e - expert_first;
            if (le < 64U) seen_lo |= 1ULL << le;
            else seen_hi |= 1ULL << (le - 64U);
        }
    }
    unsigned pos = base, slot = slot0;
    begins[slot0] = base;
    for (unsigned local_e = 0; local_e < expert_count; ++local_e) {
        const bool hit = local_e < 64U ? (((seen_lo >> local_e) & 1ULL) != 0ULL)
                                       : (((seen_hi >> (local_e - 64U)) & 1ULL) != 0ULL);
        if (!hit) continue;
        const std::uint32_t target = expert_first + local_e;
        unsigned in_slot = 0;
        for (unsigned i = 0; i < n; ++i)
            if (ids[base + i] == target) {
                if (in_slot == slot_rows) {
                    experts_out[slot] = local_e;
                    begins[++slot] = pos;
                    in_slot = 0;
                }
                rows_out[pos] = row0 + i / k_top;
                slots[pos] = base + i;
                ++pos;
                ++in_slot;
            }
        experts_out[slot] = local_e;
        begins[++slot] = pos;
    }
    for (; slot < slot0 + max_slots; ++slot) {
        experts_out[slot] = 0U;
        begins[slot + 1U] = pos;
    }
    for (unsigned r = row0; r < row0 + rows; ++r) {
        std::uint32_t row_slots[top_k];
        unsigned lc = 0;
        for (unsigned k = 0; k < k_top; ++k) {
            const std::uint32_t s_id = r * k_top + k;
            const std::uint32_t e = ids[s_id];
            if (e >= expert_first && e < expert_end) row_slots[lc++] = s_id;
        }
        for (unsigned a = 1; a < lc; ++a)
            for (unsigned b = a; b > 0U && ids[row_slots[b - 1U]] > ids[row_slots[b]]; --b) {
                const std::uint32_t t = row_slots[b];
                row_slots[b] = row_slots[b - 1U];
                row_slots[b - 1U] = t;
            }
        for (unsigned k = 0; k < lc; ++k) order[r * k_top + k] = row_slots[k];
        local_counts[r] = lc;
    }
}

// Static route tables of a pass of `lanes` lanes.
struct DenseRoutes {
    std::vector<std::uint32_t> experts, begins, entries;
    std::uint32_t slot_rows = block_size;
};
// The shared expert: one slot per lane (expert 0), its entries the lane's rows.
[[nodiscard]] inline DenseRoutes shared_routes(std::uint32_t lanes) {
    DenseRoutes r;
    r.begins.push_back(0U);
    for (std::uint32_t l = 0; l < lanes; ++l) {
        r.experts.push_back(0U);
        for (std::uint32_t row = 0; row < block_size; ++row) r.entries.push_back(l * block_size + row);
        r.begins.push_back(static_cast<std::uint32_t>(r.entries.size()));
    }
    return r;
}
// The grouped output projection: one slot per (lane, group g) on expert g, entries (row, g) of the lane's rows in
// ascending row (activation row and output row r * o_groups + g, as the single draft).
[[nodiscard]] inline DenseRoutes output_routes(std::uint32_t lanes) {
    DenseRoutes r;
    r.begins.push_back(0U);
    for (std::uint32_t l = 0; l < lanes; ++l)
        for (std::uint32_t g = 0; g < o_groups; ++g) {
            r.experts.push_back(g);
            for (std::uint32_t row = 0; row < block_size; ++row) r.entries.push_back((l * block_size + row) * o_groups + g);
            r.begins.push_back(static_cast<std::uint32_t>(r.entries.size()));
        }
    return r;
}

}  // namespace strix::ds41::dspark::batch
