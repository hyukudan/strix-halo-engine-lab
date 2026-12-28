// Host tests of the batched DSpark draft schedule (ds41_dspark_batch_plan.hpp): configuration, eligibility, pass and
// head-group invariants, the product row parts, the weight-read accounting, the lane route builder against the single
// draft's builder, and the scratch size. No device.
#include "strix/deepseek41/dspark/ds41_dspark_batch_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace batch = strix::ds41::dspark::batch;
using strix::ds41::dspark::block_size;
using strix::ds41::dspark::max_experts;
using strix::ds41::dspark::o_groups;
using strix::ds41::dspark::top_k;
using strix::ds41::dspark::vocab;

int failures = 0;
void expect(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
}
#define EXPECT(x) expect((x), #x, __LINE__)
std::uint32_t draw(std::mt19937& rng, std::uint32_t below) { return static_cast<std::uint32_t>(rng() % below); }
template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void test_config() {
    EXPECT(batch::parse_config(nullptr, nullptr, nullptr) == batch::Config{});
    EXPECT(!batch::Config{}.one_pass);  // the incumbent (one draft per context) is the default
    EXPECT(batch::parse_config("", "", "") == batch::Config{});
    EXPECT(batch::parse_config("1", nullptr, nullptr).one_pass);
    EXPECT(batch::parse_config(nullptr, nullptr, nullptr, true).one_pass);
    EXPECT(batch::parse_config("", nullptr, nullptr, true).one_pass);
    EXPECT(!batch::parse_config("0", nullptr, nullptr, true).one_pass);
    EXPECT(batch::parse_config("1", nullptr, nullptr, true).one_pass);
    EXPECT(!batch::parse_config("0", "32", "16").one_pass);
    EXPECT(batch::parse_config("1", "48", "32") == (batch::Config{true, 48U, 32U}));
    EXPECT(batch::parse_config("1", "1", "0") == (batch::Config{true, 1U, 0U}));
    EXPECT(throws([] { (void)batch::parse_config("2", nullptr, nullptr); }));
    EXPECT(throws([] { (void)batch::parse_config("on", nullptr, nullptr); }));
    EXPECT(throws([] { (void)batch::parse_config("1", "0", nullptr); }));
    EXPECT(throws([] { (void)batch::parse_config("1", "49", nullptr); }));
    EXPECT(throws([] { (void)batch::parse_config("1", "4x", nullptr); }));
    EXPECT(throws([] { (void)batch::parse_config("1", "99999999999999", nullptr); }));
    EXPECT(throws([] { (void)batch::parse_config("1", nullptr, "8"); }));
    EXPECT(throws([] { (void)batch::parse_config("1", nullptr, "64"); }));
}

void test_row_parts() {
    for (std::uint32_t rows = block_size; rows <= batch::max_pass_lanes * block_size; rows += block_size) {
        const auto parts = batch::same_bucket_parts(rows);
        std::uint32_t next = 0;
        for (const auto& p : parts) {
            EXPECT(p.first == next);
            // the single draft's row class: more than half the product rows, at most the product rows
            EXPECT(p.rows >= block_size && p.rows <= batch::product_rows);
            next += p.rows;
        }
        EXPECT(next == rows);
        EXPECT(parts.size() == (rows + batch::product_rows - 1U) / batch::product_rows);
    }
    EXPECT(batch::same_bucket_parts(block_size) == (std::vector<batch::RowPart>{{0U, block_size}}));
    EXPECT(throws([] { (void)batch::same_bucket_parts(0U); }));
    EXPECT(throws([] { (void)batch::same_bucket_parts(block_size + 1U); }));
    for (std::uint32_t rows = 0; rows <= 64U; ++rows)
        for (const std::uint32_t limit : {1U, 8U, 16U, 32U}) {
            const auto parts = batch::packed_parts(rows, limit);
            std::uint32_t next = 0;
            for (const auto& p : parts) {
                EXPECT(p.first == next && p.rows >= 1U && p.rows <= limit);
                next += p.rows;
            }
            EXPECT(next == rows && parts.size() == (rows + limit - 1U) / limit);
        }
    EXPECT(throws([] { (void)batch::packed_parts(8U, 0U); }));
}

std::vector<batch::LaneRequest> uniform(std::uint32_t lanes, std::uint32_t depth, std::uint32_t core = vocab, std::uint32_t extras = 0U) {
    std::vector<batch::LaneRequest> r(lanes);
    for (std::uint32_t i = 0; i < lanes; ++i) r[i] = {i, depth, core, extras};
    return r;
}

// Every invariant the device pass relies on.
void check_schedule(const std::vector<batch::LaneRequest>& requests, const batch::Schedule& s, std::uint32_t per_pass) {
    EXPECT(s.batched);
    std::uint32_t request = 0;
    for (const auto& pass : s.passes) {
        EXPECT(!pass.lanes.empty() && pass.lanes.size() <= per_pass);
        EXPECT(pass.rows == pass.lanes.size() * block_size);
        EXPECT(pass.rows <= 256U);  // the hyper-connection mix launch
        std::uint32_t depth_sum = 0;
        for (std::uint32_t i = 0; i < pass.lanes.size(); ++i) {
            const auto& lane = pass.lanes[i];
            EXPECT(lane.request == request);  // request order, consecutive: the staged rotary rows of a pass are contiguous
            EXPECT(lane.sequence == requests[request].sequence && lane.depth == requests[request].depth);
            EXPECT(lane.row0 == i * block_size);
            EXPECT(lane.group < pass.groups.size());
            depth_sum += lane.depth;
            ++request;
        }
        EXPECT(pass.head_rows == depth_sum && pass.head_rows <= pass.rows);
        // head groups: a partition of the lanes; their rows a partition of [0, head_rows); their logits disjoint
        std::vector<int> lane_seen(pass.lanes.size(), 0);
        std::uint32_t row = 0;
        std::uint64_t offset = 0;
        for (std::uint32_t g = 0; g < pass.groups.size(); ++g) {
            const auto& group = pass.groups[g];
            EXPECT(!group.lanes.empty());
            EXPECT(group.row0 == row && group.logit_offset == offset);
            std::uint32_t group_rows = 0, previous = 0;
            bool any_extras = false;
            for (std::size_t k = 0; k < group.lanes.size(); ++k) {
                const auto i = group.lanes[k];
                EXPECT(k == 0U || i > previous);
                previous = i;
                const auto& lane = pass.lanes[i];
                const auto& r = requests[lane.request];
                EXPECT(lane.group == g);
                EXPECT(lane.extras == r.extras);
                EXPECT(lane.head_row0 == group.row0 + group_rows);
                EXPECT(r.core == group.core);
                any_extras = any_extras || (r.extras != 0U);
                ++lane_seen[i];
                group_rows += lane.depth;
            }
            EXPECT(any_extras == group.own_extras);
            // an empty-core lane never shares a core head launch; non-empty core lanes share one group even with extras
            if (group.core == 0U) EXPECT(group.lanes.size() == 1U);
            EXPECT(group.rows == group_rows);
            row += group.rows;
            offset += std::uint64_t{group.rows} * group.core;
        }
        EXPECT(row == pass.head_rows);
        EXPECT(offset <= std::uint64_t{pass.rows} * vocab);  // inside the pass's logits buffer
        for (const auto seen : lane_seen) EXPECT(seen == 1);
    }
    EXPECT(request == requests.size());
}

void test_plan() {
    const batch::Config on{true, 16U, 0U};
    const batch::Eligibility ok{1U, true, 16U};
    // off: the serial loop, whatever the call
    for (const std::uint32_t lanes : {1U, 2U, 8U, 64U}) {
        const auto s = batch::plan(uniform(lanes, 3U), batch::Config{}, ok);
        EXPECT(!s.batched && s.passes.empty() && std::string(s.reason) == "off");
    }
    // one request is always the single draft
    {
        const auto s = batch::plan(uniform(1U, block_size), on, ok);
        EXPECT(!s.batched && std::string(s.reason) == "single-lane");
    }
    EXPECT(std::string(batch::plan(uniform(4U, 2U), on, batch::Eligibility{2U, true, 16U}).reason) == "split-head");
    {
        const auto coop_s = batch::plan(uniform(4U, 2U), on, batch::Eligibility{2U, true, 16U, true});
        EXPECT(coop_s.batched && std::string(coop_s.reason) == "one-pass" && coop_s.passes.size() == 1U);
    }
    EXPECT(std::string(batch::plan(uniform(4U, 2U), on, batch::Eligibility{1U, false, 16U}).reason) == "host-routes");
    EXPECT(std::string(batch::plan(uniform(4U, 2U), on, batch::Eligibility{1U, true, 0U}).reason) == "no-batch-scratch");
    EXPECT(std::string(batch::plan(uniform(4U, 2U), on, batch::Eligibility{1U, true, 1U}).reason) == "no-batch-scratch");
    EXPECT(!batch::plan(uniform(4U, 2U), batch::Config{true, 1U, 0U}, ok).batched);
    EXPECT(throws([&] { (void)batch::plan(uniform(2U, 0U), on, ok); }));
    EXPECT(throws([&] { (void)batch::plan(uniform(2U, block_size + 1U), on, ok); }));
    EXPECT(throws([&] { (void)batch::plan(uniform(2U, 1U, vocab + 1U), on, ok); }));
    EXPECT(throws([&] { (void)batch::plan(uniform(2U, 1U, vocab, 1U), on, ok); }));
    EXPECT(throws([&] { (void)batch::plan(uniform(2U, 1U, 0U, 0U), on, ok); }));

    // uniform cohorts: every lane count, every depth, several pass sizes and scratch capacities
    for (std::uint32_t lanes = 2; lanes <= 64U; ++lanes)
        for (std::uint32_t depth = 1; depth <= block_size; ++depth)
            for (const std::uint32_t pass_lanes : {2U, 12U, 16U, 48U})
                for (const std::uint32_t capacity : {2U, 16U, 48U}) {
                    const auto requests = uniform(lanes, depth);
                    const auto s = batch::plan(requests, batch::Config{true, pass_lanes, 0U}, batch::Eligibility{1U, true, capacity});
                    const std::uint32_t per_pass = std::min(pass_lanes, capacity);
                    check_schedule(requests, s, per_pass);
                    EXPECT(s.passes.size() == (lanes + per_pass - 1U) / per_pass);
                    for (const auto& pass : s.passes) EXPECT(pass.groups.size() == 1U);  // one domain: one head group
                }

    // mixed domains and depths
    std::mt19937 rng(41U);
    for (int trial = 0; trial < 400; ++trial) {
        const std::uint32_t lanes = 2U + draw(rng, 63U);
        std::vector<batch::LaneRequest> requests(lanes);
        for (std::uint32_t i = 0; i < lanes; ++i) {
            const std::uint32_t kind = draw(rng, 6U);
            const std::uint32_t core = kind == 0U ? 0U : kind == 1U ? 32768U : kind == 2U ? 65536U : vocab;
            const std::uint32_t extras = core == 0U ? 1U + draw(rng, 100U) : (draw(rng, 4U) == 0U && core != vocab ? 1U + draw(rng, 5000U) : 0U);
            requests[i] = {lanes - 1U - i, 1U + draw(rng, block_size), core, extras};  // any order, every sequence once
        }
        const std::uint32_t pass_lanes = 2U + draw(rng, 47U);
        const auto s = batch::plan(requests, batch::Config{true, pass_lanes, 0U}, batch::Eligibility{1U, true, 48U});
        check_schedule(requests, s, pass_lanes);
    }

    // a repeated sequence: two lanes of one context share its device state (extra-id logits), so the call is the
    // serial loop, wherever the repeat is and whatever the domains
    for (const std::uint32_t lanes : {2U, 3U, 17U, 48U})
        for (std::uint32_t repeat = 1; repeat < lanes; repeat += std::max(1U, lanes / 5U)) {
            auto requests = uniform(lanes, 2U, 32768U, repeat % 2U);
            requests[repeat].sequence = requests[repeat / 2U].sequence;
            const auto s = batch::plan(requests, on, batch::Eligibility{1U, true, 48U});
            EXPECT(!s.batched && s.passes.empty() && std::string(s.reason) == "duplicate-sequence");
        }
    EXPECT(std::string(batch::plan(uniform(2U, 2U), on, ok).reason) == "one-pass");

    // a pass left with one lane is marked as the single draft; no other pass is
    for (std::uint32_t lanes = 2; lanes <= 64U; ++lanes)
        for (const std::uint32_t pass_lanes : {2U, 5U, 16U, 48U}) {
            const auto s = batch::plan(uniform(lanes, 3U), batch::Config{true, pass_lanes, 0U}, batch::Eligibility{1U, true, 48U});
            EXPECT(s.batched);
            for (std::size_t i = 0; i < s.passes.size(); ++i)
                EXPECT(s.passes[i].single() == (i + 1U == s.passes.size() && lanes % pass_lanes == 1U));
        }
    {
        const auto s = batch::plan(uniform(17U, block_size), on, ok);  // 16 + 1
        EXPECT(s.passes.size() == 2U && !s.passes[0].single() && s.passes[1].single());
        EXPECT(s.passes[1].lanes.front().request == 16U && s.passes[1].lanes.front().sequence == 16U);
    }
}

void test_weight_reads() {
    // C8, one drafted row per lane, one domain: the head once instead of eight times
    {
        const auto requests = uniform(8U, 1U);
        const batch::Config on{true, 16U, 0U};
        const auto s = batch::plan(requests, on, batch::Eligibility{1U, true, 16U});
        EXPECT(batch::serial_weight_reads(requests) == (batch::WeightReads{8U, 8U}));
        EXPECT(batch::batched_weight_reads(s, on) == (batch::WeightReads{5U, 1U}));  // 40 rows in 5 parts of 8
        const batch::Config wide{true, 16U, 32U};
        EXPECT(batch::batched_weight_reads(batch::plan(requests, wide, batch::Eligibility{1U, true, 16U}), wide) ==
               (batch::WeightReads{2U, 1U}));  // 40 rows in 32 + 8
    }
    // Shortlist cohort (4 lanes sharing 32,768 core rows with distinct per-context dynamic extras):
    // all 4 lanes coalesce into ONE core head group instead of reading the 32K core 4 separate times.
    {
        const std::vector<batch::LaneRequest> requests{
            {0U, 1U, 32768U, 1280U}, {1U, 2U, 32768U, 2048U}, {2U, 1U, 32768U, 4096U}, {3U, 2U, 32768U, 1500U}};
        const batch::Config on{true, 16U, 0U};
        const auto s = batch::plan(requests, on, batch::Eligibility{1U, true, 16U});
        EXPECT(s.batched && s.passes.size() == 1U && s.passes[0].groups.size() == 1U);
        EXPECT(s.passes[0].groups[0].core == 32768U && s.passes[0].groups[0].own_extras &&
               s.passes[0].groups[0].lanes.size() == 4U && s.passes[0].groups[0].rows == 6U);
        EXPECT(batch::batched_weight_reads(s, on).head == 1U);  // 6 rows <= product_rows (8): 1 core head pass!
    }
    // a one-lane pass is the single draft: one read of each, as the serial loop
    {
        const auto requests = uniform(17U, 1U, 0U, 7U);  // extra ids only: no core head rows in the batched pass
        const batch::Config on{true, 16U, 0U};
        const auto reads = batch::batched_weight_reads(batch::plan(requests, on, batch::Eligibility{1U, true, 16U}), on);
        EXPECT(reads == (batch::WeightReads{10U + 1U, 0U + 1U}));  // 80 rows in 10 parts of 8, then the single draft
    }
    // never more passes over a tensor than the serial loop
    for (std::uint32_t lanes = 2; lanes <= 64U; ++lanes)
        for (std::uint32_t depth = 1; depth <= block_size; ++depth)
            for (const std::uint32_t wide_rows : {0U, 16U, 32U}) {
                const auto requests = uniform(lanes, depth);
                const batch::Config on{true, 16U, wide_rows};
                const auto reads = batch::batched_weight_reads(batch::plan(requests, on, batch::Eligibility{1U, true, 16U}), on);
                const auto serial = batch::serial_weight_reads(requests);
                EXPECT(reads.projection <= serial.projection && reads.head <= serial.head);
                EXPECT(reads.projection >= 1U && reads.head >= 1U);
            }
}

// The single draft's route tables, written out independently of batch::build_lane_routes (build_routes_kernel of
// hip_ds41_dspark.hip is that builder at lane base 0; this is the reference both forms are held to).
struct Routes {
    std::vector<std::uint32_t> experts, begins, rows, slots, order, low;
};
Routes single_draft_routes(const std::uint32_t* ids, unsigned rows, unsigned k_top, unsigned split, unsigned slot_rows, unsigned max_slots) {
    Routes out;
    const unsigned n = rows * k_top;
    out.experts.assign(max_slots, 0U);
    out.begins.assign(max_slots + 1U, 0U);
    out.rows.assign(n, 0U);
    out.slots.assign(n, 0U);
    out.order.assign(n, 0U);
    out.low.assign(rows, 0U);
    std::uint32_t uniq[64];
    unsigned count = 0;
    for (unsigned i = 0; i < n; ++i) {
        const std::uint32_t e = ids[i];
        unsigned at = 0;
        while (at < count && uniq[at] < e) ++at;
        if (at < count && uniq[at] == e) continue;
        for (unsigned j = count; j > at; --j) uniq[j] = uniq[j - 1U];
        uniq[at] = e;
        ++count;
    }
    unsigned pos = 0, slot = 0;
    out.begins[0] = 0;
    for (unsigned j = 0; j < count; ++j) {
        unsigned in_slot = 0;
        for (unsigned i = 0; i < n; ++i)
            if (ids[i] == uniq[j]) {
                if (in_slot == slot_rows) {
                    out.experts[slot] = uniq[j];
                    out.begins[++slot] = pos;
                    in_slot = 0;
                }
                out.rows[pos] = i / k_top;
                out.slots[pos] = i;
                ++pos;
                ++in_slot;
            }
        out.experts[slot] = uniq[j];
        out.begins[++slot] = pos;
    }
    for (; slot < max_slots; ++slot) {
        out.experts[slot] = 0U;
        out.begins[slot + 1U] = pos;
    }
    for (unsigned r = 0; r < rows; ++r) {
        std::uint32_t row_slots[16];
        for (unsigned k = 0; k < k_top; ++k) row_slots[k] = r * k_top + k;
        for (unsigned a = 1; a < k_top; ++a)
            for (unsigned b = a; b > 0U && ids[row_slots[b - 1U]] > ids[row_slots[b]]; --b) {
                const std::uint32_t t = row_slots[b];
                row_slots[b] = row_slots[b - 1U];
                row_slots[b - 1U] = t;
            }
        unsigned low = 0;
        for (unsigned k = 0; k < k_top; ++k) {
            out.order[r * k_top + k] = row_slots[k];
            low += ids[row_slots[k]] < split ? 1U : 0U;
        }
        out.low[r] = low;
    }
    return out;
}

void test_lane_routes() {
    std::mt19937 rng(7U);
    const unsigned S = batch::lane_route_slots, n = batch::lane_entries, split = max_experts / 2U;
    for (int trial = 0; trial < 300; ++trial) {
        const unsigned lanes = 1U + draw(rng, batch::max_pass_lanes);
        const unsigned pool = trial % 3 == 0 ? 4U : trial % 3 == 1 ? 24U : max_experts;  // few experts: slots of several entries
        std::vector<std::uint32_t> ids(std::size_t{lanes} * n);
        for (unsigned r = 0; r < lanes * block_size; ++r)
            for (unsigned k = 0; k < top_k; ++k) {
                std::uint32_t e = 0;
                bool again = true;
                while (again) {  // distinct within a row (the router's top-k)
                    e = draw(rng, pool);
                    again = false;
                    for (unsigned j = 0; j < k; ++j) again = again || ids[r * top_k + j] == e;
                }
                ids[r * top_k + k] = e;
            }
        const std::uint32_t poison = 0xdeadbeefU;
        std::vector<std::uint32_t> ex(std::size_t{lanes} * S, poison), begins(std::size_t{lanes} * S + 1U, poison), rows(ids.size(), poison),
            slots(ids.size(), poison), order(ids.size(), poison), low(std::size_t{lanes} * block_size, poison);
        // any lane order: the device runs the lanes concurrently
        std::vector<unsigned> lane_order(lanes);
        for (unsigned l = 0; l < lanes; ++l) lane_order[l] = l;
        std::shuffle(lane_order.begin(), lane_order.end(), rng);
        for (const auto l : lane_order)
            batch::build_lane_routes(ids.data(), l * block_size, block_size, top_k, split, batch::route_slot_rows, l * S, S, ex.data(), begins.data(),
                                     rows.data(), slots.data(), order.data(), low.data());
        for (const auto v : ex) EXPECT(v != poison);
        for (const auto v : begins) EXPECT(v != poison);
        for (const auto v : rows) EXPECT(v != poison);
        for (const auto v : slots) EXPECT(v != poison);
        for (const auto v : order) EXPECT(v != poison);
        for (const auto v : low) EXPECT(v != poison);
        for (unsigned l = 0; l < lanes; ++l) {
            // the single draft's routes of this lane's rows, shifted to the pass's rows and slots
            const auto ref = single_draft_routes(ids.data() + std::size_t{l} * n, block_size, top_k, split, batch::route_slot_rows, S);
            for (unsigned j = 0; j < S; ++j) EXPECT(ex[l * S + j] == ref.experts[j]);
            for (unsigned j = 0; j <= S; ++j) EXPECT(begins[l * S + j] == ref.begins[j] + l * n);
            for (unsigned i = 0; i < n; ++i) {
                EXPECT(rows[l * n + i] == ref.rows[i] + l * block_size);
                EXPECT(slots[l * n + i] == ref.slots[i] + l * n);
                EXPECT(order[l * n + i] == ref.order[i] + l * n);
            }
            for (unsigned r = 0; r < block_size; ++r) EXPECT(low[l * block_size + r] == ref.low[r]);
        }
        // the pass's slots as the window kernels read them: at most route_slot_rows entries each, of the slot's expert,
        // every (row, k) entry exactly once
        std::vector<int> entry_seen(ids.size(), 0);
        for (unsigned j = 0; j < lanes * S; ++j) {
            EXPECT(begins[j] <= begins[j + 1U] && begins[j + 1U] - begins[j] <= batch::route_slot_rows);
            for (std::uint32_t at = begins[j]; at < begins[j + 1U]; ++at) {
                EXPECT(ids[slots[at]] == ex[j]);
                EXPECT(rows[at] == slots[at] / top_k);
                ++entry_seen[slots[at]];
            }
        }
        EXPECT(begins[0] == 0U && begins[std::size_t{lanes} * S] == ids.size());
        for (const auto seen : entry_seen) EXPECT(seen == 1);
    }
}

void test_dense_routes() {
    for (std::uint32_t lanes = 1; lanes <= batch::max_pass_lanes; ++lanes) {
        const auto shared = batch::shared_routes(lanes);
        EXPECT(shared.slot_rows == block_size);
        EXPECT(shared.experts.size() == lanes && shared.begins.size() == lanes + 1U && shared.entries.size() == lanes * block_size);
        for (std::uint32_t l = 0; l < lanes; ++l) {
            EXPECT(shared.experts[l] == 0U && shared.begins[l] == l * block_size && shared.begins[l + 1U] == (l + 1U) * block_size);
            for (std::uint32_t r = 0; r < block_size; ++r) EXPECT(shared.entries[l * block_size + r] == l * block_size + r);
        }
        // the single draft's output table: expert g, entries r * o_groups + g in ascending row
        const auto wo = batch::output_routes(lanes);
        EXPECT(wo.slot_rows == block_size);
        EXPECT(wo.experts.size() == lanes * o_groups && wo.begins.size() == lanes * o_groups + 1U && wo.entries.size() == lanes * o_groups * block_size);
        std::vector<int> seen(wo.entries.size(), 0);
        for (std::uint32_t l = 0; l < lanes; ++l)
            for (std::uint32_t g = 0; g < o_groups; ++g) {
                const std::uint32_t slot = l * o_groups + g;
                EXPECT(wo.experts[slot] == g);
                EXPECT(wo.begins[slot] == slot * block_size && wo.begins[slot + 1U] == (slot + 1U) * block_size);
                for (std::uint32_t r = 0; r < block_size; ++r) {
                    const auto entry = wo.entries[slot * block_size + r];
                    EXPECT(entry == (l * block_size + r) * o_groups + g);
                    ++seen[entry];
                }
            }
        for (const auto s : seen) EXPECT(s == 1);
    }
}

void test_ep_lane_routes() {
    constexpr unsigned rows = block_size, k_top = top_k;
    // Row 0: mixed low+high; Row 1: all low; Row 2: all high; Row 3-4: duplicates across rows.
    std::uint32_t ids[rows * k_top] = {
        90, 5, 64,
        0, 10, 63,
        64, 90, 127,
        63, 5, 127,
        12, 64, 5,
    };
    std::uint32_t full_ex[batch::lane_route_slots]{}, full_beg[batch::lane_route_slots + 1U]{};
    std::uint32_t full_rows[rows * k_top]{}, full_slots[rows * k_top]{}, full_order[rows * k_top]{}, full_low[rows]{};
    batch::build_lane_routes(ids, 0U, rows, k_top, max_experts / 2U, batch::route_slot_rows, 0U, batch::lane_route_slots,
                             full_ex, full_beg, full_rows, full_slots, full_order, full_low);

    std::uint32_t r0_ex[batch::lane_route_slots]{}, r0_beg[batch::lane_route_slots + 1U]{};
    std::uint32_t r0_rows[rows * k_top]{}, r0_slots[rows * k_top]{}, r0_order[rows * k_top]{}, r0_cnt[rows]{};
    batch::build_ep_lane_routes(ids, 0U, rows, k_top, 0U, max_experts / 2U, batch::route_slot_rows, 0U, batch::lane_route_slots,
                                r0_ex, r0_beg, r0_rows, r0_slots, r0_order, r0_cnt);

    std::uint32_t r1_ex[batch::lane_route_slots]{}, r1_beg[batch::lane_route_slots + 1U]{};
    std::uint32_t r1_rows[rows * k_top]{}, r1_slots[rows * k_top]{}, r1_order[rows * k_top]{}, r1_cnt[rows]{};
    batch::build_ep_lane_routes(ids, 0U, rows, k_top, max_experts / 2U, max_experts / 2U, batch::route_slot_rows, 0U, batch::lane_route_slots,
                                r1_ex, r1_beg, r1_rows, r1_slots, r1_order, r1_cnt);

    // Every row's low and high slot order matches build_lane_routes exactly.
    for (unsigned r = 0; r < rows; ++r) {
        EXPECT(r0_cnt[r] == full_low[r]);
        EXPECT(r0_cnt[r] + r1_cnt[r] == k_top);
        for (unsigned k = 0; k < r0_cnt[r]; ++k) EXPECT(r0_order[r * k_top + k] == full_order[r * k_top + k]);
        for (unsigned k = 0; k < r1_cnt[r]; ++k) EXPECT(r1_order[r * k_top + k] == full_order[r * k_top + full_low[r] + k]);
    }
    EXPECT(r0_cnt[1] == k_top && r1_cnt[1] == 0U);
    EXPECT(r0_cnt[2] == 0U && r1_cnt[2] == k_top);
    const unsigned n0 = r0_beg[batch::lane_route_slots], n1 = r1_beg[batch::lane_route_slots];
    EXPECT(n0 + n1 == rows * k_top);
    for (unsigned s = 0; s < batch::lane_route_slots; ++s) {
        EXPECT(r0_ex[s] < max_experts / 2U);
        EXPECT(r1_ex[s] < max_experts / 2U);
    }

    // Batched multi-lane pass (4 lanes = 20 rows): contiguous CSR with zero gaps and exact per-row order.
    constexpr unsigned lanes = 4U, brows = lanes * block_size, bslots = lanes * batch::lane_route_slots;
    std::vector<std::uint32_t> bids(brows * k_top);
    for (unsigned i = 0; i < brows * k_top; ++i) bids[i] = (i * 37U + 11U) % max_experts;
    // Force > route_slot_rows (4) hits on a single expert across lanes to exercise slot splitting.
    for (unsigned r = 0; r < 6U; ++r) bids[r * k_top] = 7U, bids[r * k_top + 1U] = 71U;
    std::vector<std::uint32_t> b0_ex(bslots), b0_beg(bslots + 1U), b0_rows(brows * k_top), b0_slots(brows * k_top),
        b0_ord(brows * k_top), b0_cnt(brows);
    std::vector<std::uint32_t> b1_ex(bslots), b1_beg(bslots + 1U), b1_rows(brows * k_top), b1_slots(brows * k_top),
        b1_ord(brows * k_top), b1_cnt(brows);
    batch::build_ep_lane_routes(bids.data(), 0U, brows, k_top, 0U, max_experts / 2U, batch::route_slot_rows, 0U, bslots,
                                b0_ex.data(), b0_beg.data(), b0_rows.data(), b0_slots.data(), b0_ord.data(), b0_cnt.data());
    batch::build_ep_lane_routes(bids.data(), 0U, brows, k_top, max_experts / 2U, max_experts / 2U, batch::route_slot_rows, 0U, bslots,
                                b1_ex.data(), b1_beg.data(), b1_rows.data(), b1_slots.data(), b1_ord.data(), b1_cnt.data());
    EXPECT(b0_beg[0] == 0U && b1_beg[0] == 0U);
    EXPECT(b0_beg[bslots] + b1_beg[bslots] == brows * k_top);
    for (unsigned s = 0; s < bslots; ++s) {
        EXPECT(b0_beg[s + 1U] >= b0_beg[s] && b0_beg[s + 1U] - b0_beg[s] <= batch::route_slot_rows);
        EXPECT(b1_beg[s + 1U] >= b1_beg[s] && b1_beg[s + 1U] - b1_beg[s] <= batch::route_slot_rows);
        for (unsigned p = b0_beg[s]; p < b0_beg[s + 1U]; ++p) EXPECT(bids[b0_slots[p]] == b0_ex[s]);
        for (unsigned p = b1_beg[s]; p < b1_beg[s + 1U]; ++p) EXPECT(bids[b1_slots[p]] == max_experts / 2U + b1_ex[s]);
    }
    for (unsigned r = 0; r < brows; ++r) {
        EXPECT(b0_cnt[r] + b1_cnt[r] == k_top);
        for (unsigned k = 1; k < b0_cnt[r]; ++k) EXPECT(bids[b0_ord[r * k_top + k - 1U]] <= bids[b0_ord[r * k_top + k]]);
        for (unsigned k = 1; k < b1_cnt[r]; ++k) EXPECT(bids[b1_ord[r * k_top + k - 1U]] <= bids[b1_ord[r * k_top + k]]);
    }
}

void test_scratch() {
    EXPECT(batch::scratch_bytes(0U) == 0U);
    std::uint64_t previous = 0;
    for (std::uint32_t lanes = 1; lanes <= batch::max_pass_lanes; ++lanes) {
        const auto bytes = batch::scratch_bytes(lanes);
        EXPECT(bytes > previous);
        // the logits alone, and no more than 2 MiB per row in all
        EXPECT(bytes >= std::uint64_t{lanes} * block_size * vocab * 4U);
        EXPECT(bytes <= std::uint64_t{lanes} * block_size * (2U << 20U));
        previous = bytes;
    }
    EXPECT(batch::scratch_bytes(batch::default_pass_lanes) < (std::uint64_t{128} << 20U));
    EXPECT(batch::scratch_bytes(batch::max_pass_lanes) < (std::uint64_t{384} << 20U));
}

}  // namespace

int main() {
    test_config();
    test_row_parts();
    test_plan();
    test_weight_reads();
    test_lane_routes();
    test_ep_lane_routes();
    test_dense_routes();
    test_scratch();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("ds41 dspark batch plan tests: ok");
    return 0;
}
