// Shortlist LM head of the block drafter (include/strix/spec/dflash/shortlist_head.hpp, the device bodies of
// src/spec/dflash/shortlist_head_kernel.hpp run on the host):
//   - candidate geometry, the hot-rare table (second-chance reuse, pending slots, coverage) and the fallback policy;
//   - the fused score + register top-k + workgroup tournament equals the canonical top-k of the candidates' logits
//     bit for bit (ids, value bits, tie order, padding) for every k, any segmentation, ties, -0 and non-finite rows,
//     and equals the full-vocabulary staged top-k whenever that top-k is covered;
//   - rare-token stress at the 98,304 + 4,096 geometry: 100 consecutive rare ids >= 98,304. An independent model of
//     the head's candidate set counts trapped steps (a shortlist pass taken although the anchor was a miss or the
//     window held two misses) and seen-but-unscoreable ids; the fused head proposes each rare id as its top-1.
#include "spec/dflash/shortlist_head_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <random>
#include <unordered_set>
#include <vector>

namespace {

namespace sl = strix::spec::dflash::shortlist;
namespace row_ops = strix::spec::dflash::row_ops;

int failures = 0;
void expect(bool ok, const char* what, std::uint64_t a = 0U, std::uint64_t b = 0U) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s (%llu %llu)\n", what, static_cast<unsigned long long>(a),
                     static_cast<unsigned long long>(b));
    }
}

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

std::uint16_t to_bf16(float x) { return strix::attn::cache_rows::encode(x); }

sl::Geometry qwen_geometry() {
    sl::Geometry g;
    g.vocab = 248320U;
    g.static_rows = 98304U;  // the row counts are the model's drafter policy: nothing is compiled into the head
    g.dynamic_rows = 4096U;
    g.control[0] = {248044U, 248320U};
    g.control_ranges = 1U;
    return g;
}

void geometry_cases() {
    constexpr sl::Geometry g = [] {
        sl::Geometry out;
        out.vocab = 248320U;
        out.static_rows = 98304U;
        out.dynamic_rows = 4096U;
        out.control[0] = {151643U, 151669U};
        out.control[1] = {248044U, 248320U};
        out.control_ranges = 2U;
        return out;
    }();
    static_assert(g.valid() && g.static_rows == 98304U && g.dynamic_rows == 4096U);
    static_assert(g.control_rows() == 26U + 276U && g.candidates() == 98304U + 302U + 4096U);
    static_assert(g.is_static(0U) && g.is_static(98303U) && !g.is_static(98304U) && g.is_rare(98304U));
    // The packed tail image: the control rows, then the dynamic slots; two contiguous candidate ranges.
    static_assert(g.tail_rows() == 302U + 4096U && g.tail_index(0U) == 302U && g.tail_index(4095U) == 4397U &&
                  g.candidates() == g.static_rows + g.tail_rows());
    // Nothing of a model is compiled in: a geometry with unset row counts is refused.
    static_assert(!sl::Geometry{}.valid());
    {
        sl::Geometry unset;
        unset.vocab = 248320U;
        expect(!unset.valid() && throws([&] { sl::HotRareTable table(unset); }),
               "a geometry with unset static and dynamic rows is refused");
        expect(throws([] { sl::RareMissPressure pressure(sl::PressureConfig{}); }), "an unset miss window is refused");
    }
    static_assert(g.is_control(151643U) && g.is_static(151668U) && !g.is_rare(151668U) && g.is_rare(151669U));
    static_assert(g.is_control(248319U) && !g.is_rare(248320U) && !g.is_static(248320U));
    static_assert(g.control_id(0U) == 151643U && g.control_id(25U) == 151668U && g.control_id(26U) == 248044U &&
                  g.control_id(301U) == 248319U && g.control_id(302U) == sl::kNoToken);

    sl::Geometry bad = g;
    bad.control[0] = {90000U, 90010U};  // inside the static rows
    expect(!bad.valid(), "a control range below the static rows is refused");
    bad = g;
    bad.control[1] = {151660U, 151700U};  // overlaps the first range
    expect(!bad.valid(), "overlapping control ranges are refused");
    bad = g;
    bad.vocab = 98304U;
    expect(!bad.valid(), "a vocabulary with no rare id is refused");
    bad = g;
    bad.dynamic_rows = 0U;
    expect(!bad.valid() && throws([&] { sl::HotRareTable table(bad); }), "an empty dynamic table is refused");
}

void table_cases() {
    sl::Geometry g;
    g.vocab = 2000U;
    g.static_rows = 1000U;
    g.dynamic_rows = 4U;
    g.control[0] = {1990U, 2000U};
    g.control_ranges = 1U;
    sl::HotRareTable table(g);
    std::vector<sl::SlotUpdate> updates;

    expect(table.covers(5U) && table.covers(1995U) && !table.covers(1500U) && !table.covers(2000U),
           "static and control ids are covered, a rare id is not");
    auto seen = table.observe(1500U);
    expect(seen.rare && !seen.covered && seen.inserted && seen.slot == 0U && seen.evicted == sl::kNoToken,
           "a new rare id takes a slot");
    expect(table.present(1500U) && !table.covers(1500U) && !table.synced(),
           "a pending slot is present but not covered");
    expect(table.drain_updates(updates) == 1U && updates.back().slot == 0U && updates.back().token == 1500U &&
           table.synced() && table.covers(1500U), "the drained slot is covered");
    seen = table.observe(1500U);
    expect(seen.rare && seen.covered && !seen.inserted && table.synced(), "a present id is only marked hot");
    expect(!table.observe(7U).rare && !table.observe(1995U).rare && table.size() == 1U,
           "static and control ids take no slot");
    seen = table.observe(2000U);
    expect(!seen.rare && !seen.covered && !seen.inserted && table.size() == 1U && table.synced(),
           "an id outside the vocabulary is never covered and takes no slot");

    for (std::uint32_t id : {1501U, 1502U, 1503U}) (void)table.observe(id);
    updates.clear();
    expect(table.size() == 4U && table.drain_updates(updates) == 3U, "the table fills");
    // Every slot is referenced: the hand clears all four, then takes slot 0.
    seen = table.observe(1600U);
    expect(seen.inserted && seen.slot == 0U && seen.evicted == 1500U && table.evictions() == 1U,
           "second chance evicts the first unreferenced slot");
    expect(!table.present(1500U) && !table.covers(1500U), "an evicted id is not covered, although it was seen");
    expect(!table.covers(1600U), "the reused slot is pending");
    // Mark 1502 hot: the next insertion passes it and takes 1501's slot.
    (void)table.observe(1502U);
    seen = table.observe(1601U);
    expect(seen.slot == 1U && seen.evicted == 1501U, "an unreferenced slot goes before a referenced one");
    seen = table.observe(1602U);
    expect(seen.slot == 3U && seen.evicted == 1503U && table.present(1502U), "the hot id survives one more round");
    // One update per slot with its current id, however many times it changed.
    (void)table.observe(1500U);
    updates.clear();
    const auto drained = table.drain_updates(updates);
    bool distinct = true;
    for (std::size_t i = 0U; i < updates.size(); ++i) {
        expect(table.ids()[updates[i].slot] == updates[i].token, "an update carries the slot's current id");
        for (std::size_t j = i + 1U; j < updates.size(); ++j) distinct = distinct && updates[i].slot != updates[j].slot;
    }
    expect(drained == updates.size() && distinct && table.synced(), "updates are one per slot");

    table.clear();
    expect(table.size() == 0U && !table.present(1600U) && !table.synced(), "clear empties the table");
    updates.clear();
    (void)table.drain_updates(updates);
    expect(std::ranges::all_of(updates, [](const sl::SlotUpdate& u) { return u.token == sl::kNoToken; }),
           "clear empties the device slots");
}

void policy_cases() {
    sl::Geometry g;
    g.vocab = 2000U;
    g.static_rows = 1000U;
    g.dynamic_rows = 8U;
    sl::Head head(g, 2U, {.window = 4U, .window_miss_trigger = 2U});
    std::vector<sl::SlotUpdate> updates;
    const auto sync = [&] { (void)head.table().drain_updates(updates); };

    expect(throws([&] { sl::RareMissPressure bad({.window = 0U, .window_miss_trigger = 2U}); }),
           "an empty miss window is refused");

    const std::array prompt{3U, 1100U, 4U, 1101U};
    head.observe_prompt(0U, prompt);
    auto d = head.decide(0U, 1101U);
    expect(d.head == sl::HeadKind::full && d.reason == sl::FallbackReason::unsynced_image,
           "a pending device image routes to the full head");
    sync();
    d = head.decide(0U, 1101U);
    expect(d.head == sl::HeadKind::shortlist, "a prompt rare id is covered after the gather");
    expect(head.stats().rare_miss_pressure == 0U, "prompt ids count no miss");

    // The round commits a covered id, a seen rare id and a novel rare id.
    const std::array round{5U, 1100U, 1200U};
    head.commit(0U, round);
    expect(head.stats().shortlist_tokens == 3U && head.stats().shortlist_hits == 2U &&
           head.stats().rare_miss_pressure == 1U && head.pressure(0U).anchor_missed(), "the novel id is a miss");
    sync();
    d = head.decide(0U, 1200U);
    expect(d.head == sl::HeadKind::full && d.reason == sl::FallbackReason::uncovered_anchor,
           "an anchor that was a miss takes the full head, although it holds a slot now");
    // The other lane has its own window: the shared table already covers the id.
    expect(head.decide(1U, 1200U).head == sl::HeadKind::shortlist, "pressure is per lane");

    const std::array calm{6U};
    head.commit(0U, calm);
    expect(head.decide(0U, 6U).head == sl::HeadKind::shortlist, "one miss in the window resumes the shortlist");
    const std::array second{1201U, 7U};
    head.commit(0U, second);
    sync();
    d = head.decide(0U, 7U);
    expect(d.head == sl::HeadKind::full && d.reason == sl::FallbackReason::window_misses,
           "two misses in the window hold the full head");
    const std::array aged{8U, 9U, 10U};
    head.commit(0U, aged);
    expect(head.decide(0U, 10U).head == sl::HeadKind::shortlist, "misses age out of the window");
    expect(head.decide(0U, 1999U).reason == sl::FallbackReason::uncovered_anchor,
           "an anchor the table does not hold takes the full head");

    // A cohort pass shares one head: full when any lane needs it.
    const std::array lanes{0U, 1U};
    const std::array calm_anchors{10U, 1200U};
    const std::array rare_anchors{10U, 1998U};
    const auto steps = head.stats();
    expect(head.decide_cohort(lanes, calm_anchors).head == sl::HeadKind::shortlist, "a calm cohort stays shortlist");
    expect(head.stats().shortlist_steps == steps.shortlist_steps + 2U, "both lanes count a shortlist step");
    expect(head.decide_cohort(lanes, rare_anchors).head == sl::HeadKind::full, "one lane's anchor routes the cohort");
    expect(head.stats().shortlist_steps == steps.shortlist_steps + 2U &&
           head.stats().full_steps == steps.full_steps + 2U, "a cohort fallback counts every lane on the full head");

    head.reset_lane(0U);
    expect(!head.pressure(0U).anchor_missed() && head.pressure(0U).window_misses() == 0U, "a lane reset clears it");

    // A lane whose committed ids were not reported holds the full head: counted, and its ids are no shortlist outcome.
    const auto before = head.stats();
    const auto held = head.hold_full(0U);
    expect(held.head == sl::HeadKind::full && held.reason == sl::FallbackReason::unfed &&
           head.stats().full_steps == before.full_steps + 1U && head.stats().fallback_unfed == before.fallback_unfed + 1U &&
           head.stats().shortlist_steps == before.shortlist_steps, "an unfed lane takes the full head");
    const std::array late{11U};
    head.commit(0U, late);
    expect(head.stats().shortlist_tokens == before.shortlist_tokens, "ids after a held pass are not shortlist outcomes");
}

// ---- fused score + top-k ------------------------------------------------------------------------------------------

struct Model {
    sl::Geometry geometry;
    unsigned hidden;
    std::vector<std::uint16_t> table;     // [vocab][hidden]
    std::vector<std::uint16_t> tail_rows;  // [control + dynamic][hidden], the packed tail image
    std::vector<std::uint32_t> tail_ids;

    Model(const sl::Geometry& g, unsigned width, std::uint32_t seed)
        : geometry(g), hidden(width), table(std::size_t{g.vocab} * width),
          tail_rows(std::size_t{g.tail_rows()} * width, std::uint16_t{0x7fc0U}),  // NaN until gathered
          tail_ids(g.tail_rows(), sl::kNoToken) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        for (auto& w : table) w = to_bf16(normal(rng));
        // The control rows are gathered once, when the image is built.
        std::vector<sl::TailUpdate> control;
        sl::control_updates(geometry, control);
        apply(control);
    }

    [[nodiscard]] sl::Image image() const {
        return {geometry, table.data(), tail_rows.data(), tail_ids.data(), hidden};
    }

    // The device gather, element by element.
    void apply(std::span<const sl::TailUpdate> updates) {
        const sl::GatherTailRows body{updates.data(), table.data(), tail_rows.data(), tail_ids.data(), hidden};
        for (std::size_t i = 0U; i < updates.size() * hidden; ++i) body(i);
    }
    void apply(std::span<const sl::SlotUpdate> slots) {
        std::vector<sl::TailUpdate> updates;
        for (const auto& slot : slots) updates.push_back(sl::tail_update(geometry, slot));
        apply(updates);
    }
    void gather(sl::HotRareTable& hot) {
        std::vector<sl::SlotUpdate> updates;
        (void)hot.drain_updates(updates);
        apply(updates);
    }

    [[nodiscard]] float logit(const float* h, std::uint32_t id) const {
        return sl::fma_dot(h, table.data() + std::size_t{id} * hidden, hidden);
    }
};

struct Pair {
    float value;
    std::uint32_t id;
};

// Canonical top-k of the ids `covered` admits, by an independent sort.
std::vector<Pair> brute_top(const Model& m, const float* h, unsigned k, const sl::HotRareTable* hot, bool& bad) {
    std::vector<Pair> all;
    for (std::uint32_t id = 0U; id < m.geometry.vocab; ++id) {
        if (hot != nullptr && !hot->covers(id)) continue;
        const float value = m.logit(h, id);
        if (!row_ops::finite(value)) {
            bad = true;
            continue;
        }
        all.push_back({value, id});
    }
    const auto count = std::min<std::size_t>(k, all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(count), all.end(),
                      [](const Pair& a, const Pair& b) { return row_ops::better(a.value, a.id, b.value, b.id); });
    all.resize(count);
    while (all.size() < k) all.push_back({row_ops::negative_infinity(), 0xffffffffU});
    return all;
}

// The fused path as the device runs it: scan per thread, tournament per workgroup, the segment merge.
template <unsigned K>
std::vector<Pair> fused_top(const Model& m, const std::vector<float>& rows, unsigned row_count, unsigned segments,
                            unsigned& failure) {
    std::vector<float> part_values(std::size_t{row_count} * segments * K), values(std::size_t{row_count} * K);
    std::vector<std::uint32_t> part_ids(part_values.size()), ids(values.size());
    const sl::FusedTop top = sl::fused_top(m.image(), rows.data(), segments, part_values.data(), part_ids.data(),
                                           &failure);
    std::vector<row_ops::RegTopList<K>> lists(sl::FusedTop::threads);
    for (unsigned row = 0U; row < row_count; ++row)
        for (unsigned segment = 0U; segment < segments; ++segment) {
            for (unsigned t = 0U; t < sl::FusedTop::threads; ++t) top.scan(row, segment, t, lists[t]);
            sl::host_tournament(lists.data());
            const auto at = top.out_offset(row, segment, K);
            row_ops::TopOnePass::store(lists[0], part_values.data() + at, part_ids.data() + at);
        }
    const auto merge = top.merge(K, values.data(), ids.data());
    for (unsigned row = 0U; row < row_count; ++row) merge(row);
    std::vector<Pair> out(values.size());
    for (std::size_t i = 0U; i < out.size(); ++i) out[i] = {values[i], ids[i]};
    return out;
}

bool same(const Pair& a, const Pair& b) {
    return a.id == b.id && std::memcmp(&a.value, &b.value, sizeof(float)) == 0;
}

template <unsigned K>
void compare_rows(const Model& m, const sl::HotRareTable& hot, const std::vector<float>& rows, unsigned row_count,
                  unsigned segments, const char* what) {
    unsigned failure = 0U;
    const auto got = fused_top<K>(m, rows, row_count, segments, failure);
    for (unsigned row = 0U; row < row_count; ++row) {
        bool bad = false;
        const auto want = brute_top(m, rows.data() + std::size_t{row} * m.hidden, K, &hot, bad);
        bool equal = true;
        for (unsigned j = 0U; j < K; ++j) equal = equal && same(got[std::size_t{row} * K + j], want[j]);
        expect(equal, what, K, segments);
        if (bad) expect(failure != 0U, "a non-finite candidate logit raises the failure word", K, segments);
    }
}

void fused_top_cases() {
    sl::Geometry g;
    g.vocab = 3000U;
    g.static_rows = 1024U;
    g.dynamic_rows = 64U;
    g.control[0] = {2900U, 2910U};
    g.control_ranges = 1U;
    Model m(g, 24U, 11U);
    sl::HotRareTable hot(g);
    std::mt19937 rng(5U);
    for (unsigned i = 0U; i < 40U; ++i) (void)hot.observe(1024U + static_cast<std::uint32_t>(rng() % 1876U));
    m.gather(hot);
    const auto dynamic_ids = std::span(m.tail_ids).subspan(g.control_rows());
    expect(hot.synced() && std::ranges::count(dynamic_ids, sl::kNoToken) == 64 - static_cast<int>(hot.size()),
           "the gather fills exactly the table's slots");
    for (std::uint32_t slot = 0U; slot < hot.size(); ++slot)
        expect(m.tail_ids[g.tail_index(slot)] == hot.ids()[slot] &&
               std::memcmp(m.tail_rows.data() + std::size_t{g.tail_index(slot)} * m.hidden,
                           m.table.data() + std::size_t{hot.ids()[slot]} * m.hidden,
                           m.hidden * sizeof(std::uint16_t)) == 0, "a gathered row is the id's head row", slot);
    // The tail image leads with the control rows, gathered when the image was built.
    for (std::uint32_t i = 0U; i < g.control_rows(); ++i)
        expect(m.tail_ids[i] == g.control_id(i) &&
               std::memcmp(m.tail_rows.data() + std::size_t{i} * m.hidden,
                           m.table.data() + std::size_t{g.control_id(i)} * m.hidden,
                           m.hidden * sizeof(std::uint16_t)) == 0, "a control row is packed at its tail index", i);
    // Candidate index -> (id, row): the static range in the table, then the tail image, with no other case.
    const sl::Image image = m.image();
    expect(image.id(0U) == 0U && image.row(1023U) == m.table.data() + std::size_t{1023U} * m.hidden &&
           image.id(1024U) == 2900U && image.row(1024U) == m.tail_rows.data() &&
           image.id(1024U + g.tail_index(3U)) == hot.ids()[3] &&
           image.id(g.candidates() - 1U) == sl::kNoToken, "the image is two contiguous candidate ranges");

    // Ties across the three candidate classes and -0: equal rows give equal logits, the lower id leads.
    const std::uint32_t rare_a = hot.ids()[3], rare_b = hot.ids()[9];
    for (unsigned c = 0U; c < m.hidden; ++c) {
        const auto w = m.table[std::size_t{17U} * m.hidden + c];
        for (std::uint32_t id : {700U, 2905U, rare_a, rare_b}) m.table[std::size_t{id} * m.hidden + c] = w;
        m.table[std::size_t{33U} * m.hidden + c] = to_bf16(0.0F);
        m.table[std::size_t{34U} * m.hidden + c] = to_bf16(-0.0F);
    }
    // Regather the edited rows of the tail image: the control row and the two slots.
    const std::array edited{sl::TailUpdate{2905U - 2900U, 2905U}, sl::TailUpdate{g.tail_index(3U), rare_a},
                            sl::TailUpdate{g.tail_index(9U), rare_b}};
    m.apply(std::span<const sl::TailUpdate>(edited));

    constexpr unsigned row_count = 6U;
    std::vector<float> rows(std::size_t{row_count} * m.hidden);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (auto& h : rows) h = normal(rng);
    // Row 1 points at the tied rows, row 2 at a rare id, row 3 is zero (every logit +-0: ids 0 .. k - 1).
    for (unsigned c = 0U; c < m.hidden; ++c) {
        rows[std::size_t{1U} * m.hidden + c] = 4.0F * row_ops::decode_bf16(m.table[std::size_t{17U} * m.hidden + c]);
        rows[std::size_t{2U} * m.hidden + c] =
            4.0F * row_ops::decode_bf16(m.table[std::size_t{hot.ids()[20]} * m.hidden + c]);
        rows[std::size_t{3U} * m.hidden + c] = 0.0F;
    }

    for (unsigned segments : {1U, 2U, 3U, 7U, 16U}) {
        compare_rows<1U>(m, hot, rows, row_count, segments, "fused top-1 == canonical");
        compare_rows<5U>(m, hot, rows, row_count, segments, "fused top-5 == canonical");
        compare_rows<16U>(m, hot, rows, row_count, segments, "fused top-16 == canonical");
    }
    {
        unsigned failure = 0U;
        const auto got = fused_top<16U>(m, rows, row_count, 4U, failure);
        expect(failure == 0U, "finite rows raise nothing");
        const std::array<std::uint32_t, 5U> tied{17U, 700U, std::min(rare_a, rare_b), std::max(rare_a, rare_b), 2905U};
        bool order = true;
        for (unsigned j = 0U; j < 5U; ++j) order = order && got[std::size_t{1U} * 16U + j].id == tied[j];
        expect(order, "tied static, rare and control ids come in id order");
        expect(got[std::size_t{2U} * 16U].id == hot.ids()[20], "a covered rare id is the head's top-1");
        bool zeros = true;
        for (unsigned j = 0U; j < 16U; ++j) zeros = zeros && got[std::size_t{3U} * 16U + j].id == j;
        expect(zeros, "signed zeros tie: the lowest ids");
    }

    // Covered full-vocabulary top-k: the shortlist result equals the staged full-vocabulary top-k (TopChunks +
    // MergeTop over a logit plane of the same statement). Row 2's top-16 holds a rare id.
    for (unsigned row : {0U, 2U}) {
        const float* h = rows.data() + std::size_t{row} * m.hidden;
        std::vector<float> plane(g.vocab);
        for (std::uint32_t id = 0U; id < g.vocab; ++id) plane[id] = m.logit(h, id);
        constexpr unsigned K = 16U;
        std::vector<float> a(std::size_t{row_ops::kTopChunks} * K), b(K);
        std::vector<std::uint32_t> ai(a.size()), bi(K);
        unsigned failure = 0U;
        const row_ops::TopChunks chunks{plane.data(), g.vocab, K, a.data(), ai.data(), &failure};
        for (std::size_t i = 0U; i < row_ops::kTopChunks; ++i) chunks(i);
        row_ops::MergeTop{a.data(), ai.data(), row_ops::kTopChunks, row_ops::kTopChunks, K, b.data(), bi.data()}(0U);
        bool covered = true;
        for (unsigned j = 0U; j < K; ++j) covered = covered && hot.covers(bi[j]);
        if (!covered) {
            // Make the row's uncovered winners hot, as the committed stream would.
            for (unsigned j = 0U; j < K; ++j) (void)hot.observe(bi[j]);
            m.gather(hot);
        }
        std::vector<float> one(h, h + m.hidden);
        const auto got = fused_top<K>(m, one, 1U, 5U, failure);
        bool equal = true;
        for (unsigned j = 0U; j < K; ++j) equal = equal && same(got[j], {b[j], bi[j]});
        expect(equal && failure == 0U, "covered: shortlist top-16 == full-vocabulary top-16, bitwise", row);
    }

    // A non-finite head row among the candidates raises the failure word and never enters.
    for (unsigned c = 0U; c < m.hidden; ++c) m.table[std::size_t{500U} * m.hidden + c] = std::uint16_t{0x7f80U};
    compare_rows<16U>(m, hot, rows, 1U, 3U, "a non-finite row never enters");
    unsigned failure = 0U;
    (void)fused_top<16U>(m, rows, 1U, 3U, failure);
    expect(failure != 0U, "a non-finite row raises the failure word");
}

// ---- rare-token stress ---------------------------------------------------------------------------------------------

// An independent model of what the head can score and of the lane's misses (no shared code with the table).
struct Oracle {
    const sl::Geometry& geometry;
    std::vector<std::uint32_t> slots;          // the device image's slot -> id, as the gather wrote it
    std::unordered_set<std::uint32_t> device;  // rare ids the device image carries
    std::unordered_set<std::uint32_t> seen;    // every id of the prompt or the committed stream ("owner bitmap")
    std::deque<bool> window;                   // the lane's last committed ids: miss flags
    std::size_t window_size;
    bool anchor_miss = false;

    Oracle(const sl::Geometry& g, std::size_t window_ids)
        : geometry(g), slots(g.dynamic_rows, sl::kNoToken), window_size(window_ids) {}

    void gather(const sl::SlotUpdate& update) {
        if (slots[update.slot] != sl::kNoToken) device.erase(slots[update.slot]);
        slots[update.slot] = update.token;
        if (update.token != sl::kNoToken) device.insert(update.token);
    }
    [[nodiscard]] bool covers(std::uint32_t id) const { return geometry.is_static(id) || device.contains(id); }
    [[nodiscard]] bool pressure() const { return anchor_miss || std::ranges::count(window, true) >= 2; }
};

struct StressResult {
    std::uint64_t steps = 0U, shortlist = 0U, full = 0U, trapped = 0U, blind = 0U;
    std::uint64_t shortlist_tokens = 0U, shortlist_hits = 0U, top1 = 0U, top1_checked = 0U;
};

// One token per round (the worst case for the policy: every committed id becomes an anchor). The oracle mirrors the
// table only through the slot updates the head hands out, as the device image does.
StressResult run_stream(sl::Head& head, Oracle& oracle, std::span<const std::uint32_t> stream, std::uint32_t& anchor,
                        Model* model, std::span<const float> hidden_rows) {
    StressResult out;
    std::vector<sl::SlotUpdate> updates;
    for (std::size_t step = 0U; step < stream.size(); ++step) {
        updates.clear();
        (void)head.table().drain_updates(updates);
        for (const auto& update : updates) oracle.gather(update);
        if (model != nullptr && !updates.empty()) model->apply(updates);

        const bool pressure = oracle.pressure() || !oracle.covers(anchor);
        const auto decision = head.decide(0U, anchor);
        ++out.steps;
        const std::uint32_t token = stream[step];
        if (decision.head == sl::HeadKind::shortlist) {
            ++out.shortlist;
            out.trapped += pressure ? 1U : 0U;
            const bool covered = oracle.covers(token);
            ++out.shortlist_tokens;
            out.shortlist_hits += covered ? 1U : 0U;
            out.blind += !covered && oracle.seen.contains(token) ? 1U : 0U;
            if (model != nullptr && !hidden_rows.empty()) {
                // The pass itself: the fused head must propose the rare id the target is about to commit.
                unsigned failure = 0U;
                std::vector<float> row(hidden_rows.begin() + static_cast<std::ptrdiff_t>(step * model->hidden),
                                       hidden_rows.begin() + static_cast<std::ptrdiff_t>((step + 1U) * model->hidden));
                const auto got = fused_top<16U>(*model, row, 1U, 8U, failure);
                ++out.top1_checked;
                out.top1 += got[0].id == token && failure == 0U ? 1U : 0U;
            }
        } else {
            ++out.full;
        }
        const bool miss = !oracle.covers(token);
        oracle.anchor_miss = miss;
        oracle.window.push_back(miss);
        if (oracle.window.size() > oracle.window_size) oracle.window.pop_front();
        oracle.seen.insert(token);
        const std::array committed{token};
        head.commit(0U, committed);
        anchor = token;
    }
    return out;
}

void rare_stress_cases() {
    const sl::Geometry g = qwen_geometry();
    constexpr unsigned kRare = 100U;
    const sl::PressureConfig pressure{.window = 16U, .window_miss_trigger = 2U};  // the model's drafter policy

    // 100 distinct rare identifiers >= 98,304, spread over the rare range.
    std::vector<std::uint32_t> rare(kRare);
    for (unsigned i = 0U; i < kRare; ++i) rare[i] = 98304U + 7U + i * 1493U;
    expect(std::ranges::all_of(rare, [&](std::uint32_t id) { return g.is_rare(id); }), "the stress ids are rare");

    // (1) The identifiers appear in the prompt, then decode emits all 100 consecutively. The fused head runs for
    // every step on a full-size candidate set (98,304 + 276 + 4,096) and must put the rare id first.
    {
        constexpr unsigned hidden = 32U;
        Model model(g, hidden, 99U);
        std::vector<float> hidden_rows(std::size_t{kRare} * hidden);
        // Scaling all random rows equally does not make each row win in
        // its own direction. A larger-norm rare neighbor can still beat it,
        // and normal_distribution is implementation-defined. Use distinct
        // equal-norm sign vectors above every background coefficient. Every
        // competing rare row disagrees in at least one of the first 7 signs.
        static_assert(kRare <= (1U << 7U));
        float magnitude = 1.0F;
        for (const auto w : model.table) {
            const auto abs_weight = std::abs(row_ops::decode_bf16(w));
            if (abs_weight >= magnitude) magnitude = 2.0F * abs_weight;
        }
        for (unsigned i = 0U; i < kRare; ++i)
            for (unsigned c = 0U; c < hidden; ++c) {
                auto& w = model.table[std::size_t{rare[i]} * hidden + c];
                const bool negative = c < 7U ? (i & (1U << c)) != 0U : row_ops::decode_bf16(w) < 0.0F;
                const float sign = negative ? -1.0F : 1.0F;
                hidden_rows[std::size_t{i} * hidden + c] = sign;
                w = to_bf16(sign * magnitude);
            }

        sl::Head head(g, 1U, pressure);
        Oracle oracle(g, pressure.window);
        std::vector<std::uint32_t> prompt;
        for (unsigned i = 0U; i < kRare; ++i) {
            prompt.push_back(1000U + i);
            prompt.push_back(rare[i]);
        }
        prompt.push_back(42U);
        head.observe_prompt(0U, prompt);
        for (const std::uint32_t id : prompt) oracle.seen.insert(id);
        std::uint32_t anchor = prompt.back();
        const auto r = run_stream(head, oracle, rare, anchor, &model, hidden_rows);
        const double rate = static_cast<double>(r.shortlist_hits) / static_cast<double>(r.shortlist_tokens);
        std::printf("rare stress (prompt-seeded): steps=%llu shortlist=%llu full=%llu trapped=%llu blind=%llu "
                    "hit_rate=%.4f top1=%llu/%llu\n", static_cast<unsigned long long>(r.steps),
                    static_cast<unsigned long long>(r.shortlist), static_cast<unsigned long long>(r.full),
                    static_cast<unsigned long long>(r.trapped), static_cast<unsigned long long>(r.blind), rate,
                    static_cast<unsigned long long>(r.top1), static_cast<unsigned long long>(r.top1_checked));
        expect(r.steps == kRare && r.trapped == 0U, "prompt-seeded: 0 trapped steps", r.trapped);
        expect(r.blind == 0U, "prompt-seeded: no seen id the head cannot score", r.blind);
        expect(rate >= 0.98 && head.stats().shortlist_hit_rate() >= 0.98, "prompt-seeded: hit rate >= 98%");
        expect(r.shortlist == kRare && r.full == 0U, "prompt-seeded: every step runs the shortlist head");
        expect(r.top1_checked == kRare && r.top1 == kRare, "prompt-seeded: the fused head proposes every rare id",
               r.top1);
        expect(head.stats().shortlist_hits == r.shortlist_hits && head.stats().shortlist_tokens == r.shortlist_tokens &&
               head.stats().rare_miss_pressure == 0U, "the head's counters match the oracle");
    }

    // (2) Novel identifiers: none of the 100 was seen. The first is an unavoidable miss; every following step must
    // run the full head while the pressure lasts (0 trapped). The steady state (the same identifiers again, twice)
    // runs the shortlist head at >= 98%.
    {
        sl::Head head(g, 1U, pressure);
        Oracle oracle(g, pressure.window);
        std::uint32_t anchor = 42U;
        const auto first = run_stream(head, oracle, rare, anchor, nullptr, {});
        expect(first.trapped == 0U, "novel: 0 trapped steps", first.trapped);
        expect(first.shortlist == 1U && first.full == kRare - 1U, "novel: one miss, then the full head", first.shortlist,
               first.full);
        expect(first.blind == 0U, "novel: no seen id the head cannot score");
        expect(head.stats().rare_miss_pressure == kRare, "novel: every id raised the miss pressure");

        // Calm text lets the window drain, then the identifiers come back.
        std::vector<std::uint32_t> steady;
        for (unsigned i = 0U; i < 2U * pressure.window; ++i) steady.push_back(2000U + i);
        const auto calm = run_stream(head, oracle, steady, anchor, nullptr, {});
        // The window holds only misses: the full head stays until all but one have aged out.
        expect(calm.trapped == 0U && calm.full == pressure.window - 1U && calm.shortlist == pressure.window + 1U,
               "novel: the shortlist resumes once the window has drained", calm.full, calm.shortlist);
        steady.clear();
        for (unsigned pass = 0U; pass < 2U; ++pass) steady.insert(steady.end(), rare.begin(), rare.end());
        const auto again = run_stream(head, oracle, steady, anchor, nullptr, {});
        const double rate = static_cast<double>(again.shortlist_hits) / static_cast<double>(again.shortlist_tokens);
        std::printf("rare stress (novel, then steady state): novel shortlist=%llu full=%llu trapped=%llu | steady "
                    "steps=%llu shortlist=%llu trapped=%llu hit_rate=%.4f\n",
                    static_cast<unsigned long long>(first.shortlist), static_cast<unsigned long long>(first.full),
                    static_cast<unsigned long long>(first.trapped), static_cast<unsigned long long>(again.steps),
                    static_cast<unsigned long long>(again.shortlist), static_cast<unsigned long long>(again.trapped),
                    rate);
        expect(again.trapped == 0U && again.blind == 0U, "steady state: 0 trapped steps");
        expect(again.shortlist == again.steps && rate >= 0.98, "steady state: shortlist hit rate >= 98%");
    }

    // (3) More distinct rare ids than slots: ids fall out of the table although they were seen. The buggy form
    // (seen == known) would stay on the shortlist; here a returning evicted id is a miss and the next pass falls back.
    {
        sl::Head head(g, 1U, pressure);
        Oracle oracle(g, pressure.window);
        std::vector<std::uint32_t> flood;
        for (std::uint32_t i = 0U; i < 6000U; ++i) flood.push_back(100000U + i * 13U);
        std::uint32_t anchor = 42U;
        const auto filled = run_stream(head, oracle, flood, anchor, nullptr, {});
        expect(filled.trapped == 0U && head.table().evictions() == 6000U - g.dynamic_rows,
               "overflow: evictions, 0 trapped steps", filled.trapped, head.table().evictions());
        expect(!head.table().covers(flood[0]) && oracle.seen.contains(flood[0]),
               "overflow: an evicted id was seen and is not covered");

        // Calm text, then evicted ids return one at a time between calm stretches.
        std::vector<std::uint32_t> mixed;
        for (unsigned i = 0U; i < 40U; ++i) mixed.push_back(3000U + i);
        for (unsigned i = 0U; i < 50U; ++i) {
            mixed.push_back(flood[i]);
            for (unsigned j = 0U; j < 40U; ++j) mixed.push_back(4000U + i * 40U + j);
        }
        const auto back = run_stream(head, oracle, mixed, anchor, nullptr, {});
        std::printf("rare stress (overflow): evictions=%llu returning seen-but-evicted ids=%llu trapped=%llu "
                    "full=%llu\n", static_cast<unsigned long long>(head.table().evictions()),
                    static_cast<unsigned long long>(back.blind), static_cast<unsigned long long>(back.trapped),
                    static_cast<unsigned long long>(back.full));
        expect(back.blind == 50U, "overflow: each returning evicted id is seen and unscoreable once", back.blind);
        expect(back.trapped == 0U, "overflow: 0 trapped steps", back.trapped);
        expect(back.full >= 50U, "overflow: each miss routes the next pass to the full head", back.full);
        const double rate = static_cast<double>(back.shortlist_hits) / static_cast<double>(back.shortlist_tokens);
        expect(rate >= 0.97, "overflow: the shortlist still scores the calm text");
    }
}

}  // namespace

int main() {
    geometry_cases();
    table_cases();
    policy_cases();
    fused_top_cases();
    rare_stress_cases();
    if (failures == 0) {
        std::puts("dflash shortlist head: PASS");
        return 0;
    }
    std::fprintf(stderr, "dflash shortlist head: %d failure(s)\n", failures);
    return 1;
}
