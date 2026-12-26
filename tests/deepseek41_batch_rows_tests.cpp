// Host tests of the deepseek41 BatchForward row planning (deepseek41_batch_rows.hpp): the step's row limit, a round's
// segments in steps (1..64 rows), a step's rows in the launches of the capped sites, the sampled-row mask of a wide step
// and the residency ledger a wide step is admitted against. No device, no model file.
#include "strix/deepseek41_batch_rows.hpp"
#include "strix/ds41_shexp_tp.hpp"
#include "strix/serve/batch_sampling.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace rows = strix::deepseek41::batch_rows;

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
bool same(const char* a, const char* b) { return std::string(a) == b; }

void test_row_limit() {
    // Nothing set: the model's default, whatever it is.
    EXPECT(rows::resolve_row_limit(nullptr, nullptr, 8U).rows == 8U);
    EXPECT(rows::resolve_row_limit(nullptr, nullptr, 16U).rows == 16U);
    EXPECT(same(rows::resolve_row_limit(nullptr, nullptr, 8U).source, "default"));
    EXPECT(rows::resolve_row_limit("", "", 8U).rows == 8U);
    // The incumbent switch keeps its two values and never names a wide step.
    EXPECT(rows::resolve_row_limit(nullptr, "1", 8U).rows == rows::qualified_rows);
    EXPECT(rows::resolve_row_limit(nullptr, "0", 16U).rows == rows::segment_rows);
    EXPECT(same(rows::resolve_row_limit(nullptr, "1", 8U).source, "rows16"));
    EXPECT(rows::resolve_row_limit(nullptr, "2", 8U).rows == 8U);
    EXPECT(rows::resolve_row_limit(nullptr, "11", 8U).rows == 8U);
    EXPECT(!rows::resolve_row_limit(nullptr, "1", 8U).wide());
    // The explicit limit: multiples of the segment up to the physical rows, and it wins.
    for (std::uint32_t n = 1; n <= 99U; ++n) {
        const auto text = std::to_string(n);
        const bool valid = n % rows::segment_rows == 0U && n <= rows::physical_rows;
        EXPECT(rows::parse_rows(text) == (valid ? n : 0U));
        if (!valid) {  // refused, never another limit (not the incumbent switch's, not the default)
            EXPECT(throws([&] { (void)rows::resolve_row_limit(text.c_str(), "1", 8U); }));
            EXPECT(throws([&] { (void)rows::resolve_row_limit(text.c_str(), nullptr, 16U); }));
            continue;
        }
        const auto limit = rows::resolve_row_limit(text.c_str(), "1", 8U);
        EXPECT(limit.rows == n);
        EXPECT(same(limit.source, "rows"));
        EXPECT(limit.wide() == (n > rows::qualified_rows));
    }
    EXPECT(rows::resolve_row_limit("64", "0", 8U).rows == 64U);
    // An unusable value is an error at the read site: an arm of a comparison never runs at a width it did not name.
    for (const char* bad : {"0", "7", "20", "65", "72", "128", "-8", "8x", " 8", "1e2", "064", "sixteen"})
        EXPECT(throws([&] { (void)rows::resolve_row_limit(bad, nullptr, 8U); }));
    static_assert(rows::resolve_row_limit("32", nullptr, 8U).rows == 32U);
    static_assert(rows::resolve_row_limit(nullptr, nullptr, 8U).rows == 8U);
}

// The invariants of a tiling: every segment in exactly one step, in order, no step above the limit, no slot twice in a
// step, and no step that the next segment would still have fitted into.
void check_tiling(const std::vector<rows::Segment>& segments, std::uint32_t limit) {
    const auto steps = rows::tile_steps(segments, limit);
    std::uint32_t next = 0, total = 0;
    for (std::size_t s = 0; s < steps.size(); ++s) {
        const auto& step = steps[s];
        EXPECT(step.first_segment == next);
        EXPECT(step.segments != 0U);
        std::uint32_t sum = 0;
        std::vector<bool> seen(1024U, false);
        for (std::uint32_t i = 0; i < step.segments; ++i) {
            const auto& seg = segments[step.first_segment + i];
            sum += seg.rows;
            EXPECT(!seen[seg.slot]);
            seen[seg.slot] = true;
        }
        EXPECT(sum == step.rows);
        EXPECT(step.rows <= limit);
        next += step.segments;
        total += step.rows;
        if (s + 1U < steps.size()) {  // closed for a reason: the next segment did not fit, or its slot was already here
            const auto& after = segments[next];
            EXPECT(step.rows + after.rows > limit || seen[after.slot]);
        }
    }
    EXPECT(next == segments.size());
    std::uint32_t want = 0;
    for (const auto& seg : segments) want += seg.rows;
    EXPECT(total == want);
}

void test_tiling() {
    // C single-row requests (a decode cohort) at every limit: ceil(C / limit) steps, full but the last.
    for (std::uint32_t limit = rows::segment_rows; limit <= rows::physical_rows; limit += rows::segment_rows)
        for (std::uint32_t c = 1; c <= 64U; ++c) {
            std::vector<rows::Segment> segments;
            for (std::uint32_t i = 0; i < c; ++i) segments.push_back({i, 1U});
            const auto steps = rows::tile_steps(segments, limit);
            EXPECT(steps.size() == rows::steps_for_rows(c, limit));
            for (std::size_t s = 0; s + 1U < steps.size(); ++s) EXPECT(steps[s].rows == limit);
            check_tiling(segments, limit);
        }
    // The micro-passes a wide step removes: 64 rows are 8 steps at 8, 4 at 16, 2 at 32, 1 at 64.
    EXPECT(rows::steps_for_rows(64U, 8U) == 8U);
    EXPECT(rows::steps_for_rows(64U, 16U) == 4U);
    EXPECT(rows::steps_for_rows(64U, 32U) == 2U);
    EXPECT(rows::steps_for_rows(64U, 64U) == 1U);
    EXPECT(rows::steps_for_rows(32U, 16U) == 2U && rows::steps_for_rows(32U, 32U) == 1U);
    EXPECT(rows::steps_for_rows(33U, 32U) == 2U && rows::steps_for_rows(0U, 32U) == 0U && rows::steps_for_rows(5U, 0U) == 0U);
    // Verify windows (segments of 1..8 rows): never split, a step closes only when the next window does not fit.
    std::mt19937 rng(41U);
    for (int trial = 0; trial < 2000; ++trial) {
        const std::uint32_t limit = rows::segment_rows * (1U + draw(rng, 8U));
        const std::uint32_t count = 1U + draw(rng, 64U);
        std::vector<rows::Segment> segments;
        for (std::uint32_t i = 0; i < count; ++i) segments.push_back({i, 1U + draw(rng, rows::segment_rows)});
        check_tiling(segments, limit);
    }
    // Eight full windows fill one 64-row step exactly; a ninth opens the next.
    {
        std::vector<rows::Segment> segments;
        for (std::uint32_t i = 0; i < 9U; ++i) segments.push_back({i, 8U});
        const auto steps = rows::tile_steps(segments, 64U);
        EXPECT(steps.size() == 2U && steps[0] == (rows::StepTile{0U, 8U, 64U}) && steps[1] == (rows::StepTile{8U, 1U, 8U}));
    }
    // A slot holds one run of a step: its second run opens the next step even with room left.
    {
        const std::vector<rows::Segment> segments{{0U, 2U}, {1U, 2U}, {0U, 2U}, {2U, 1U}};
        const auto steps = rows::tile_steps(segments, 64U);
        EXPECT(steps.size() == 2U && steps[0] == (rows::StepTile{0U, 2U, 4U}) && steps[1] == (rows::StepTile{2U, 2U, 3U}));
        check_tiling(segments, 64U);
    }
    EXPECT(rows::tile_steps({}, 16U).empty());
    const std::vector<rows::Segment> wide{{0U, 9U}}, empty{{0U, 0U}}, one{{0U, 1U}};
    EXPECT(throws([&] { (void)rows::tile_steps(wide, 16U); }));
    EXPECT(throws([&] { (void)rows::tile_steps(empty, 16U); }));
    EXPECT(throws([&] { (void)rows::tile_steps(one, 4U); }));
    EXPECT(throws([&] { (void)rows::tile_steps(one, 72U); }));
}

void test_site_parts() {
    for (const std::uint32_t cap : {rows::router_part_rows, rows::site_part_rows})
        for (std::uint32_t r = 0; r <= rows::physical_rows; ++r) {
            const auto parts = rows::site_parts(r, cap);
            EXPECT(parts.count == (r + cap - 1U) / cap);
            std::uint32_t next = 0;
            for (const auto& part : parts) {
                EXPECT(part.first == next && part.rows >= 1U && part.rows <= cap);
                next += part.rows;
            }
            EXPECT(next == r);
            // Every part but the last is full: a row's part is a function of its index alone (row / cap), so the launch
            // that computes it is the same whatever follows it in the step.
            for (std::uint32_t i = 0; i + 1U < parts.count; ++i) EXPECT(parts.part[i].rows == cap);
            // Up to the cap: one part, the launch a narrower step makes (nothing changes at or below 16 rows).
            if (r != 0U && r <= cap) EXPECT(parts.count == 1U && parts.part[0] == (rows::RowPart{0U, r}));
        }
    // A prefix of a wider step has the parts of the narrower step: rows [0, 16) of a 64-row step are the 16-row step.
    const auto p16 = rows::site_parts(16U, rows::site_part_rows), p64 = rows::site_parts(64U, rows::site_part_rows);
    EXPECT(p16.count == 1U && p64.count == 4U && p64.part[0] == p16.part[0]);
    EXPECT(throws([] { (void)rows::site_parts(8U, 0U); }));
    EXPECT(throws([] { (void)rows::site_parts(65U, 16U); }));
    static_assert(rows::site_parts(64U, 16U).count == 4U);
    static_assert(rows::site_parts(40U, 16U).part[2] == rows::RowPart{32U, 8U});
}

void test_sampled_rows() {
    static_assert(rows::sampled_mask_rows == 64U);
    static_assert(rows::sampled_rows_per_step == 64U);
    // The wire mask of a step: every row in 0..63, and at 64 rows the whole 64-bit word.
    for (std::uint32_t r = 0; r < 64U; ++r) {
        EXPECT(rows::wire_row_bit(r) == (std::uint64_t{1} << r));
        EXPECT(rows::wire_all_rows(r) == (std::uint64_t{1} << r) - 1U);
    }
    EXPECT(rows::wire_row_bit(64U) == 0U);
    EXPECT(rows::wire_all_rows(64U) == ~std::uint64_t{0});
    // At or below the qualified rows every mask inside the step is admitted (the incumbent contract).
    for (std::uint32_t r = 1; r <= rows::qualified_rows; ++r) {
        EXPECT(rows::sampled_rows_admitted(rows::wire_all_rows(r), r));
        EXPECT(rows::sampled_rows_admitted(0U, r));
        EXPECT(!rows::sampled_rows_admitted(std::uint64_t{1} << r, r));
    }
    // Wide steps: up to 64 sampled rows across the full 64-bit mask, including indices 32..63.
    EXPECT(rows::sampled_rows_admitted(0xffffU, 64U));
    EXPECT(rows::sampled_rows_admitted(0xffff0000U, 64U));
    EXPECT(rows::sampled_rows_admitted(0xffffffffU, 64U));
    EXPECT(rows::sampled_rows_admitted(std::uint64_t{1} << 32U, 64U));
    EXPECT(rows::sampled_rows_admitted(std::uint64_t{1} << 63U, 64U));
    EXPECT(rows::sampled_rows_admitted(~std::uint64_t{0}, 64U));
    for (std::uint32_t r = 32U; r < 64U; ++r) {
        EXPECT(rows::sampled_rows_admitted(std::uint64_t{1} << r, 64U));
        EXPECT(rows::sampled_rows_admitted(rows::wire_all_rows(r + 1U), r + 1U));
        EXPECT(!rows::sampled_rows_admitted(std::uint64_t{1} << r, r));
    }
    EXPECT(!rows::sampled_rows_admitted(std::uint64_t{1} << 40U, 40U));
    EXPECT(!rows::sampled_rows_admitted(1U, 65U));
    EXPECT(rows::sampled_rows_admitted(0U, 64U));
    // Every limit up to physical_rows (64) is admitted with sampling.
    for (std::uint32_t limit = rows::segment_rows; limit <= rows::physical_rows; limit += rows::segment_rows) {
        EXPECT(rows::sampling_admitted(limit, false));
        EXPECT(rows::sampling_admitted(limit, true) == (limit <= rows::sampled_mask_rows));
        // what that buys: every step such a forward plans has an admitted mask, whichever rows are sampled
        if (rows::sampling_admitted(limit, true)) EXPECT(rows::sampled_rows_admitted(rows::wire_all_rows(limit), limit));
    }
    static_assert(rows::sampling_admitted(16U, true) && rows::sampling_admitted(24U, true) &&
                  rows::sampling_admitted(32U, true) && rows::sampling_admitted(40U, true) &&
                  rows::sampling_admitted(64U, true) && rows::sampling_admitted(64U, false));
    // 64-bit wire mask helper: accepts bits 32 and 63, rejects bit 64; 32-bit helper stays strict at 32.
    {
        strix::serve::SamplingRowMask m32;
        m32.set(0);
        m32.set(32);
        EXPECT(strix::serve::sampling_row_wire_mask64(m32) == ((std::uint64_t{1} << 0U) | (std::uint64_t{1} << 32U)));
        EXPECT(throws([&] { (void)strix::serve::sampling_row_wire_mask(m32); }));

        strix::serve::SamplingRowMask m63;
        m63.set(31);
        m63.set(32);
        m63.set(63);
        const std::uint64_t want63 = (std::uint64_t{1} << 31U) | (std::uint64_t{1} << 32U) | (std::uint64_t{1} << 63U);
        EXPECT(strix::serve::sampling_row_wire_mask64(m63) == want63);

        // Low/high 32-bit split matches set_sampled_mask / sampled_mask control-frame packing.
        const auto lo = static_cast<std::uint32_t>(want63 & 0xffffffffULL);
        const auto hi = static_cast<std::uint32_t>(want63 >> 32U);
        EXPECT((static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32U)) == want63);

        strix::serve::SamplingRowMask m64;
        m64.set(64);
        EXPECT(throws([&] { (void)strix::serve::sampling_row_wire_mask64(m64); }));
    }
}

constexpr std::uint64_t mib = std::uint64_t{1} << 20U;
constexpr std::uint64_t gib = std::uint64_t{1} << 30U;

void test_residency() {
    rows::Residency r;
    EXPECT(r.total() == 0U);
    r.add("weights", 60U * gib);
    r.add("slot-state", 3U * gib);
    r.add("step-arena", 2U * gib);
    EXPECT(r.total() == 65U * gib);
    // Inside, at and over a budget; no budget admits.
    auto v = rows::check_budget(r, rows::RankBudget{74U * gib, "device"});
    EXPECT(v.fits && v.headroom() == 9U * gib && v.excess() == 0U && v.total == 65U * gib && v.budget.bytes == 74U * gib);
    v = rows::check_budget(r, rows::RankBudget{65U * gib, "device"});
    EXPECT(v.fits && v.headroom() == 0U);
    v = rows::check_budget(r, rows::RankBudget{65U * gib - 1U, "override"});
    EXPECT(!v.fits && v.excess() == 1U && v.headroom() == 0U);
    v = rows::check_budget(r, rows::RankBudget{});
    EXPECT(v.fits && v.headroom() == 0U && v.excess() == 0U);
    // The ledger saturates: an absurd owner can never wrap under a budget.
    r.add("absurd", UINT64_MAX - gib);
    EXPECT(r.total() == UINT64_MAX);
    EXPECT(!rows::check_budget(r, rows::RankBudget{74U * gib, "device"}).fits);
    // The refusal names every owner, both figures and where the budget came from.
    rows::Residency small;
    small.add("weights", 10U * mib);
    small.add("held-at-load", 5U * mib);
    const auto text = rows::describe(small, rows::check_budget(small, rows::RankBudget{12U * mib, "override"}));
    EXPECT(text.find("resident 15 MiB") != std::string::npos && text.find("budget 12 MiB (override)") != std::string::npos);
    EXPECT(text.find("weights 10 MiB") != std::string::npos && text.find("held-at-load 5 MiB") != std::string::npos);
    EXPECT(rows::describe(small, rows::check_budget(small, rows::RankBudget{12U * mib, "device"})).find("(device)") != std::string::npos);
    EXPECT(rows::describe(small, rows::check_budget(small, rows::RankBudget{})).find("no budget") != std::string::npos);
}

// The budget is never a compiled figure: the device's own total, or the deployment's explicit one.
void test_budget() {
    EXPECT(!rows::parse_budget_mib(nullptr).has_value());
    EXPECT(!rows::parse_budget_mib("").has_value());
    EXPECT(rows::parse_budget_mib("0") == std::optional<std::uint64_t>{0U});
    EXPECT(rows::parse_budget_mib("75776") == std::optional<std::uint64_t>{75776U});
    EXPECT(rows::parse_budget_mib("1073741824") == std::optional<std::uint64_t>{rows::max_budget_mib});
    for (const char* bad : {"74G", "-1", " 8", "8 ", "1e3", "0x10", "1073741825", "99999999999999999999999", "auto"})
        EXPECT(throws([&] { (void)rows::parse_budget_mib(bad); }));
    // Unset: what the device reports, whatever it is (two devices, two budgets; nothing in between).
    for (const std::uint64_t total : {24U * gib, 96U * gib, 128U * gib}) {
        const auto b = rows::resolve_budget(nullptr, total);
        EXPECT(b.bytes == total && same(b.source, "device"));
        EXPECT(rows::resolve_budget("", total).bytes == total);
    }
    // A device that reports nothing gives no budget, and says so.
    EXPECT(rows::resolve_budget(nullptr, 0U).bytes == 0U && same(rows::resolve_budget(nullptr, 0U).source, "none"));
    // The explicit figure wins over the device, in either direction; 0 switches the budget off.
    auto b = rows::resolve_budget("4096", 96U * gib);
    EXPECT(b.bytes == 4096U * mib && same(b.source, "override"));
    b = rows::resolve_budget("200000", 96U * gib);
    EXPECT(b.bytes == 200000U * mib && same(b.source, "override"));
    b = rows::resolve_budget("0", 96U * gib);
    EXPECT(b.bytes == 0U && same(b.source, "none"));
    EXPECT(throws([&] { (void)rows::resolve_budget("74GiB", 96U * gib); }));  // never the device's figure instead
}

void test_rank_residency() {
    rows::ForwardBytes f;
    f.weights = 62U * gib;
    f.trellis = 1U * gib;
    f.state_per_slot = 48U * mib;
    f.pool = 2U * gib;
    f.workspace = 3U * gib;
    f.slots = 64U;
    const auto own = f.weights + f.trellis + f.state_per_slot * f.slots + f.pool + f.workspace;
    const auto has = [](const rows::Residency& r, const std::string& owner, std::uint64_t bytes) {
        for (const auto& e : r.entries)
            if (e.owner == owner) return e.bytes == bytes;
        return false;
    };
    // Nothing declared beside the forward: the ledger covers the forward and what the device already holds, and its
    // own text says the later owners are missing.
    const auto alone = rows::rank_residency(f, 64U, 2U * gib, rows::Residency{});
    EXPECT(alone.total() == own + 2U * gib);
    EXPECT(has(alone, "weights", f.weights) && has(alone, "trellis", f.trellis) && has(alone, "slot-state", f.state_per_slot * 64U));
    EXPECT(has(alone, "kv-pool", f.pool) && has(alone, "step-arena-64r", f.workspace) && has(alone, "held-at-load", 2U * gib));
    EXPECT(has(alone, "pending-owners-not-declared", 0U));
    const auto alone_text = rows::describe(alone, rows::check_budget(alone, rows::RankBudget{96U * gib, "device"}));
    EXPECT(alone_text.find("pending-owners-not-declared") != std::string::npos && alone_text.find("held-at-load 2048 MiB") != std::string::npos);
    // Declared owners are counted by name, and the marker is gone.
    rows::Residency pending;
    pending.add("drafter", 5U * gib);
    pending.add("device-prefill-scratch", 7U * gib);
    const auto full = rows::rank_residency(f, 32U, 2U * gib, pending);
    EXPECT(full.total() == own + 2U * gib + 12U * gib);
    EXPECT(has(full, "pending:drafter", 5U * gib) && has(full, "pending:device-prefill-scratch", 7U * gib) && has(full, "step-arena-32r", f.workspace));
    EXPECT(!has(full, "pending-owners-not-declared", 0U));
    // The same forward on two devices: admitted where the device has the room, refused where it has not; each owner
    // beside it (held or pending) moves the verdict by exactly its bytes.
    EXPECT(rows::check_budget(full, rows::resolve_budget(nullptr, 96U * gib)).fits);
    EXPECT(!rows::check_budget(full, rows::resolve_budget(nullptr, 64U * gib)).fits);
    const auto at = rows::RankBudget{full.total(), "device"};
    EXPECT(rows::check_budget(full, at).fits);
    EXPECT(!rows::check_budget(rows::rank_residency(f, 32U, 2U * gib + 1U, pending), at).fits);
    pending.add("one-more-byte", 1U);
    EXPECT(!rows::check_budget(rows::rank_residency(f, 32U, 2U * gib, pending), at).fits);

    // Hybrid rot-lut overlay residency: omitted when 0, charged by name when admitted, and refuses budgets below total.
    EXPECT(!has(alone, "hybrid-rot-lut", 0U));
    rows::ForwardBytes with_hybrid = f;
    with_hybrid.hybrid = 507296768ULL;  // DS41 6-bit G32 head resident matrix
    const auto hy_ledger = rows::rank_residency(with_hybrid, 32U, 2U * gib, pending);
    EXPECT(has(hy_ledger, "hybrid-rot-lut", with_hybrid.hybrid));
    EXPECT(hy_ledger.total() == full.total() + 1U + with_hybrid.hybrid);
    const auto hy_budget = rows::RankBudget{hy_ledger.total(), "override"};
    EXPECT(rows::check_budget(hy_ledger, hy_budget).fits);
    EXPECT(!rows::check_budget(hy_ledger, rows::RankBudget{hy_ledger.total() - 1U, "override"}).fits);
}

}  // namespace

int main() {
    test_row_limit();
    // Q8_0 blocks have 32 values and 34 bytes. Both local K windows must
    // cover exactly one physical down row, with no gaps or duplicate blocks.
    for (const auto inter : {2304U, 4096U}) {
        const auto pitch = inter / 32U * 34U;
        const auto gate = 5120U / 32U * 34U;
        const auto full = strix::ds41::shared_weight_window(inter, gate, pitch, false, 1U);
        const auto lo = strix::ds41::shared_weight_window(inter, gate, pitch, true, 0U);
        const auto hi = strix::ds41::shared_weight_window(inter, gate, pitch, true, 1U);
        EXPECT(full.inter == inter && full.gate_up_offset == 0U && full.down_offset == 0U);
        EXPECT(lo.gate_up_offset == 0U && lo.down_offset == 0U && lo.inter + hi.inter == inter);
        EXPECT(hi.gate_up_offset == gate * lo.inter && hi.gate_up_offset + gate * hi.inter == gate * inter);
        EXPECT(hi.down_offset == lo.inter / 32U * 34U && hi.down_offset + hi.inter / 32U * 34U == pitch);
    }
    test_tiling();
    test_site_parts();
    test_sampled_rows();
    test_residency();
    test_budget();
    test_rank_residency();
    if (failures != 0) {
        std::fprintf(stderr, "deepseek41 batch rows tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("deepseek41 batch rows tests: PASS");
    return 0;
}
