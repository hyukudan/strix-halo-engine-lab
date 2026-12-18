// Host test of PackedSlotCohort::set_prompt_passes (strix/serve/packed_slot_cohort.hpp): unset, a prompt shares the
// decode forward's rows and may ride in it (the incumbent geometry); set, a pass of prompts alone takes up to its rows in
// at most its members, a verify forward keeps the row limit and prompts do not ride in decode rounds.
#include "strix/qwen35/hip_engine.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/session/slot_book.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {
namespace sv = strix::serve;
namespace ss = strix::session;

constexpr std::uint32_t kVocab = 997, kRows = 4, kPromptRows = 16;
std::uint32_t pick(std::uint32_t t, std::uint32_t pos) { return (t * 17U + pos * 3U + 1U) % kVocab; }

struct Engine {
    ss::SlotBook book;
    std::uint32_t widest = 0, widest_group = 0;
    std::uint32_t decode_rows = kRows, lone_rows = kPromptRows, group_rows = 0;
    [[nodiscard]] std::uint32_t vocab() const { return kVocab; }
    void configure_slots(std::uint32_t n) { book.configure(n, 4096, decode_rows); }
    void reset_slot(std::uint32_t s) { book.reset(s); }
    void release_slot(std::uint32_t s) { book.set_committed(s, 0); }
    void forward_slots(std::span<const ss::SlotRows> groups, std::span<const std::uint32_t> tokens, std::uint32_t eager,
                       std::span<std::uint32_t> top) {
        const auto limit = eager == groups.size() ? (groups.size() == 1U ? lone_rows : group_rows) : decode_rows;
        const auto& plan = book.plan(groups, limit);
        if (eager == groups.size() && groups.size() > 1U) widest_group = std::max(widest_group, book.planned_rows());
        CHECK(book.planned_rows() == tokens.size() && top.size() == tokens.size());
        widest = std::max(widest, book.planned_rows());
        for (const auto& g : plan)
            for (std::uint32_t r = 0; r < g.rows; ++r) top[g.row0 + r] = pick(tokens[g.row0 + r], g.pos0 + r);
        book.finish_eager(eager);
    }
    void commit_slots(std::span<const std::uint32_t> keep) { book.commit(keep); }
    void read_slot_logits(std::uint32_t, std::span<float> logits) const { std::fill(logits.begin(), logits.end(), 0.0F); }
};

struct NarrowWindows : Engine {
    static constexpr std::uint32_t kMaxSlotWindow = 8U;
};

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void packed_width_survives_wide_decline() {
    constexpr std::array prompts{std::array{1U, 2U}, std::array{3U, 4U}};
    Engine engine;
    engine.group_rows = kRows;
    sv::PackedSlotCohort cohort(engine, 2U, kRows, 4096U);
    cohort.set_prompt_passes(sv::packed_short_prompt_passes(kPromptRows, kRows, 0U, true, false));
    sv::CohortConfig config;
    config.prompt_slice = kPromptRows;
    config.burst_admission = true;
    config.context_draft = false;
    sv::CohortDecoder decoder(cohort, config);
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        sv::CohortRequest request;
        request.id = i;
        request.prompt.assign(prompts[i].begin(), prompts[i].end());
        request.max_tokens = 1U;
        decoder.submit(std::move(request));
    }
    decoder.run();
    CHECK(decoder.prompt_groups() == 1U && engine.widest_group == kRows);
    for (const auto& result : decoder.take_finished()) {
        CHECK(result.error.empty() && result.ids == std::vector<std::uint32_t>{pick(prompts[result.id].back(), 1U)});
    }
}

void grouped_burst_matches_solo() {
    constexpr std::uint32_t kDecodeRows = 16, kLoneRows = 64, kGroupRows = 512;
    constexpr std::array lengths{177U, 203U, 143U, 121U, 206U, 119U, 150U, 115U};
    std::vector<sv::CohortRequest> requests(lengths.size());
    for (std::size_t lane = 0; lane < lengths.size(); ++lane) {
        auto& request = requests[lane];
        request.id = lane + 1U;
        request.max_tokens = 7;
        for (std::uint32_t row = 0; row < lengths[lane]; ++row)
            request.prompt.push_back((row * 13U + static_cast<std::uint32_t>(lane) * 29U) % kVocab);
    }

    const auto run = [&](std::span<const sv::CohortRequest> work, bool grouped) {
        Engine engine;
        engine.decode_rows = kDecodeRows;
        engine.lone_rows = kLoneRows;
        engine.group_rows = grouped ? kGroupRows : 0U;
        sv::PackedSlotCohort<Engine> cohort(engine, 8, kDecodeRows, 4096);
        cohort.set_prompt_passes({.rows = kLoneRows, .members = grouped ? 8U : 1U, .group_rows = engine.group_rows,
                                  .pieces = {1, 0}});
        sv::CohortConfig cfg;
        cfg.prompt_slice = kLoneRows;
        cfg.prompt_slice_decoding = kDecodeRows;
        cfg.prompt_share = 0;
        cfg.context_draft = false;
        cfg.burst_admission = grouped;
        cfg.prompt_group.short_rows = kGroupRows + 1U;
        if (!grouped) cfg.prompt_group.mode = sv::PrefillGroupPolicy::Mode::off;
        sv::CohortDecoder decoder(cohort, cfg);
        for (const auto& request : work) decoder.submit(request);
        decoder.run();
        if (grouped) {
            CHECK(decoder.prompt_groups() >= 2U && decoder.grouped_prompts() == work.size());
            CHECK(engine.widest_group > kLoneRows && engine.widest_group <= kGroupRows);
        } else {
            CHECK(decoder.prompt_groups() == 0U && engine.widest <= kLoneRows);
        }
        auto result = decoder.take_finished();
        CHECK(result.size() == work.size());
        std::ranges::sort(result, {}, &sv::CohortResult::id);
        for (const auto& row : result) CHECK(row.error.empty() && row.first_from_prefill && row.ids.size() == 7U);
        return result;
    };

    const auto grouped = run(requests, true);
    const auto separate = run(requests, false);
    for (std::size_t lane = 0; lane < requests.size(); ++lane) {
        const auto solo = run(std::span(requests).subspan(lane, 1), false);
        CHECK(grouped[lane].id == separate[lane].id && grouped[lane].id == solo[0].id);
        CHECK(grouped[lane].ids == separate[lane].ids && grouped[lane].ids == solo[0].ids);
    }
}

// The lone prompt window of a paged slot engine (strix/qwen35/hip_engine.hpp: resolve_slot_prompt_windows,
// resolve_slot_prompt_rows, resolve_slot_forward; the rules the qwen35 HIP engine and its server run). The engine here
// is a host model of the slot contract: paged K/V (64-row pages grown on demand), a recurrent state, staged verify
// rows, and a row whose value depends on the slot's whole committed history and its own token and position, never on
// the window it ran in (the engine's EXACT wide-window property, measured on the device). Under that property the
// 64-row lone window must leave every byte the 16-row one leaves: ids, K/V pages, page count and recurrent state.
// This binds the window resolution, the route and the scheduler's cuts. It does not run the device arithmetic.
namespace q = strix::qwen35;

struct PagedEngine {
    static constexpr std::uint32_t kPage = 64, kPacked = 16, kNoScore = 0xffffffffU;
    struct Slot {
        std::vector<std::array<std::uint64_t, kPage>> pages;
        std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    };
    struct Staged {
        std::uint32_t slot = 0, pos0 = 0;
        std::vector<std::uint64_t> rows;
    };
    // One finished slot: committed length, pages held, recurrent state and every committed K/V row.
    using Image = std::tuple<std::uint32_t, std::size_t, std::uint64_t, std::vector<std::uint64_t>>;

    PagedEngine(q::SlotPromptWindows windows, bool admitted) : prefill_rows(windows.prefill_rows) {
        // HipEngine::Impl::load: the grouped pass exists only on an admitted model and above the packed width.
        group_rows = admitted && windows.group_rows > kPacked ? windows.group_rows : 0U;
    }
    static std::uint64_t mix(std::uint64_t state, std::uint32_t token, std::uint32_t pos) {
        std::uint64_t z = state + 0x9e3779b97f4a7c15ULL * (std::uint64_t{token} + 1U) + (std::uint64_t{pos} << 32U);
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }
    [[nodiscard]] std::uint32_t vocab() const { return kVocab; }
    [[nodiscard]] std::uint32_t slot_prompt_rows() const {
        return q::resolve_slot_prompt_rows(kPacked, prefill_rows, group_rows, true);
    }
    [[nodiscard]] std::uint32_t slot_group_rows() const { return group_rows; }
    void configure_slots(std::uint32_t n) {
        book.configure(n, 8192, kPacked);
        slots.assign(n, {});
    }
    void capture(std::uint32_t s) {
        const auto len = book.committed(s);
        if (len == 0U) return;
        std::vector<std::uint64_t> rows(len);
        for (std::uint32_t pos = 0; pos < len; ++pos) rows[pos] = slots[s].pages[pos / kPage][pos % kPage];
        images.emplace_back(len, slots[s].pages.size(), slots[s].state, std::move(rows));
    }
    void reset_slot(std::uint32_t s) {
        capture(s);
        book.reset(s);
        slots[s] = {};
    }
    void release_slot(std::uint32_t s) {
        capture(s);
        book.set_committed(s, 0);
        slots[s] = {};
    }
    void write(std::uint32_t s, std::uint32_t pos, std::uint64_t row) {
        auto& slot = slots[s];
        while (slot.pages.size() <= pos / kPage) slot.pages.emplace_back();  // the page table grows with the slot
        slot.pages[pos / kPage][pos % kPage] = row;
        slot.state = row;
    }
    void forward_slots(std::span<const ss::SlotRows> groups, std::span<const std::uint32_t> tokens, std::uint32_t eager,
                       std::span<std::uint32_t> top) {
        const auto route = q::resolve_slot_forward(tokens.size(), kPacked, groups.size(), eager, true);
        CHECK(route != q::SlotForward::lone);  // paged K/V has no session prefill
        const bool grouped = route == q::SlotForward::grouped;
        const auto limit = grouped && groups.size() == 1U ? slot_prompt_rows() : grouped ? slot_group_rows() : kPacked;
        if (tokens.empty() || tokens.size() > limit) throw std::invalid_argument("invalid paged forward");
        const auto& plan = book.plan(groups, limit);
        CHECK(book.planned_rows() == tokens.size() && top.size() == tokens.size());
        ++forwards;
        if (grouped && groups.size() == 1U) {
            ++lone_wide;
            widest_lone = std::max(widest_lone, book.planned_rows());
        }
        widest = std::max(widest, book.planned_rows());
        staged.clear();
        for (std::size_t g = 0; g < plan.size(); ++g) {
            const auto& item = plan[g];
            auto state = slots[item.slot].state;
            Staged window{item.slot, item.pos0, {}};
            for (std::uint32_t r = 0; r < item.rows; ++r) {
                state = mix(state, tokens[item.row0 + r], item.pos0 + r);
                // The grouped pass scores the last row of each member only.
                top[item.row0 + r] = grouped && r + 1U != item.rows ? kNoScore : static_cast<std::uint32_t>(state % kVocab);
                if (g < eager) write(item.slot, item.pos0 + r, state);
                else window.rows.push_back(state);
            }
            if (g >= eager) staged.push_back(std::move(window));
        }
        book.finish_eager(eager);
    }
    void commit_slots(std::span<const std::uint32_t> keep) {
        book.check_accept(keep);
        for (std::size_t g = 0; g < staged.size(); ++g)
            for (std::uint32_t r = 0; r < keep[g]; ++r) write(staged[g].slot, staged[g].pos0 + r, staged[g].rows[r]);
        staged.clear();
        book.commit(keep);
    }
    void read_slot_logits(std::uint32_t, std::span<float> logits) const { std::fill(logits.begin(), logits.end(), 0.0F); }
    std::vector<Image> finish() {
        for (std::uint32_t s = 0; s < slots.size(); ++s) capture(s);
        std::ranges::sort(images);
        return std::move(images);
    }

    ss::SlotBook book;
    std::vector<Slot> slots;
    std::vector<Staged> staged;
    std::vector<Image> images;
    std::uint32_t prefill_rows = 0, group_rows = 0, widest = 0, widest_lone = 0;
    std::size_t forwards = 0, lone_wide = 0;
};

void paged_wide_prefill_matches_packed() {
    constexpr std::uint32_t kPacked = PagedEngine::kPacked, kWide = 64, kGroup = 512;
    // The window resolution of the server and the engine.
    static_assert(q::resolve_slot_prompt_windows(64, 16, 0, true, true).prefill_rows == 64 &&
                  q::resolve_slot_prompt_windows(64, 16, 0, true, true).group_rows == 64);
    static_assert(q::resolve_slot_prompt_windows(64, 16, 512, true, true).group_rows == 512);
    static_assert(q::resolve_slot_prompt_windows(64, 16, 0, true, false).prefill_rows == 16 &&
                  q::resolve_slot_prompt_windows(64, 16, 0, true, false).group_rows == 0);
    static_assert(q::resolve_slot_prompt_windows(16, 16, 0, true, true).group_rows == 0);
    static_assert(q::resolve_slot_prompt_windows(64, 16, 0, false, false).prefill_rows == 64 &&
                  q::resolve_slot_prompt_windows(64, 16, 512, false, true).group_rows == 512);
    static_assert(q::resolve_slot_prompt_rows(16, 64, 64, true) == 64 && q::resolve_slot_prompt_rows(16, 64, 512, true) == 64);
    static_assert(q::resolve_slot_prompt_rows(16, 64, 32, true) == 32);   // never above the admitted grouped pass
    static_assert(q::resolve_slot_prompt_rows(16, 64, 0, true) == 16);    // the engine declined the grouped pass
    static_assert(q::resolve_slot_prompt_rows(16, 16, 512, true) == 16);  // the rollback width
    static_assert(q::resolve_slot_prompt_rows(32, 64, 32, true) == 32);
    static_assert(q::resolve_slot_prompt_rows(16, 64, 0, false) == 64 && q::resolve_slot_prompt_rows(32, 16, 0, false) == 32);
    static_assert(q::resolve_slot_forward(64, 16, 1, 1, true) == q::SlotForward::grouped);
    static_assert(q::resolve_slot_forward(64, 16, 1, 1, false) == q::SlotForward::lone);
    static_assert(q::resolve_slot_forward(64, 16, 3, 3, true) == q::SlotForward::grouped &&
                  q::resolve_slot_forward(64, 16, 3, 3, false) == q::SlotForward::grouped);
    static_assert(q::resolve_slot_forward(16, 16, 1, 1, true) == q::SlotForward::packed &&
                  q::resolve_slot_forward(16, 16, 2, 1, true) == q::SlotForward::packed);

    constexpr std::array lengths{1U, 15U, 16U, 17U, 63U, 64U, 65U, 129U, 200U, 2049U};
    std::vector<sv::CohortRequest> requests(lengths.size());
    for (std::size_t lane = 0; lane < lengths.size(); ++lane) {
        auto& request = requests[lane];
        request.id = lane + 1U;
        request.max_tokens = 9;
        for (std::uint32_t row = 0; row < lengths[lane]; ++row)
            request.prompt.push_back((row * 31U + static_cast<std::uint32_t>(lane) * 53U + 7U) % kVocab);
    }

    struct Outcome {
        std::vector<sv::CohortResult> results;
        std::vector<PagedEngine::Image> images;
        std::uint32_t widest_lone = 0, solo = 0;
        std::size_t forwards = 0, lone_wide = 0;
    };
    // The schedule of apps/hip_qwen35_serve_main.cpp over the fake engine.
    const auto run = [&](std::span<const sv::CohortRequest> work, std::uint32_t slots, bool groups, bool wide_paged,
                         bool admitted) {
        const auto requested = groups && slots > 1U ? kGroup : 0U;
        PagedEngine engine(q::resolve_slot_prompt_windows(kWide, kPacked, requested, true, wide_paged), admitted);
        sv::PackedSlotCohort<PagedEngine> cohort(engine, slots, kPacked, 8192);
        const auto solo = engine.slot_prompt_rows();
        const bool cuttable = solo > kPacked;
        const auto passes = sv::packed_short_prompt_passes(solo, kPacked, engine.slot_group_rows(), groups && slots > 1U,
                                                           false, {cuttable ? 1U : 0U, 0U});
        cohort.set_prompt_passes(passes);
        sv::CohortConfig cfg;
        cfg.prompt_slice = solo;
        cfg.prompt_slice_decoding = cuttable ? kPacked : 0U;
        cfg.prompt_share = 0;
        cfg.context_draft = false;
        cfg.burst_admission = passes.group_rows != 0U;
        cfg.prompt_group.short_rows = kGroup + 1U;
        if (!groups) cfg.prompt_group.mode = sv::PrefillGroupPolicy::Mode::off;
        Outcome out;
        {
            sv::CohortDecoder decoder(cohort, cfg);
            for (const auto& request : work) decoder.submit(request);
            decoder.run();
            out.results = decoder.take_finished();
        }
        CHECK(out.results.size() == work.size());
        std::ranges::sort(out.results, {}, &sv::CohortResult::id);
        for (const auto& row : out.results) CHECK(row.error.empty() && row.ids.size() == 9U);
        out.solo = solo;
        out.widest_lone = engine.widest_lone;
        out.forwards = engine.forwards;
        out.lone_wide = engine.lone_wide;
        out.images = engine.finish();
        return out;
    };
    const auto same = [](const Outcome& a, const Outcome& b) {
        CHECK(a.results.size() == b.results.size() && a.images == b.images);
        for (std::size_t i = 0; i < a.results.size(); ++i)
            CHECK(a.results[i].id == b.results[i].id && a.results[i].ids == b.results[i].ids);
    };

    // One slot, one request at a time: the 64-row window against the 16-row one.
    std::size_t wide_forwards = 0, packed_forwards = 0;
    for (std::size_t lane = 0; lane < requests.size(); ++lane) {
        const auto work = std::span(requests).subspan(lane, 1);
        const auto wide = run(work, 1U, false, true, true);
        const auto packed = run(work, 1U, false, false, true);
        CHECK(wide.solo == kWide && packed.solo == kPacked && packed.lone_wide == 0U && packed.widest_lone == 0U);
        CHECK(wide.images.size() == 1U && std::get<0>(wide.images[0]) == lengths[lane] + 8U);
        CHECK(std::get<1>(wide.images[0]) == (lengths[lane] + 8U + PagedEngine::kPage - 1U) / PagedEngine::kPage);
        if (lengths[lane] > kPacked) {
            CHECK(wide.lone_wide != 0U && wide.widest_lone == std::min(lengths[lane], kWide));
            CHECK(wide.forwards < packed.forwards);
        } else {
            CHECK(wide.lone_wide == 0U && wide.forwards == packed.forwards);
        }
        same(wide, packed);
        wide_forwards += wide.forwards;
        packed_forwards += packed.forwards;
        // An engine that declines the grouped pass (FAST class, a non-IU4 file) keeps the packed geometry.
        const auto declined = run(work, 1U, false, true, false);
        CHECK(declined.solo == kPacked && declined.lone_wide == 0U && declined.forwards == packed.forwards);
        same(declined, packed);
    }
    CHECK(wide_forwards < packed_forwards);

    // Four slots, every request at once: separate prompt passes, and prompt groups with a lone remainder.
    for (const bool groups : {false, true}) {
        const auto wide = run(requests, 4U, groups, true, true);
        const auto packed = run(requests, 4U, groups, false, true);
        CHECK(wide.solo == kWide && packed.solo == kPacked && wide.widest_lone == kWide && packed.lone_wide == 0U);
        CHECK(wide.forwards < packed.forwards && wide.images.size() == requests.size());
        same(wide, packed);
        const auto alone = run(std::span(requests).subspan(9, 1), 1U, false, false, true);
        CHECK(wide.results[9].ids == alone.results[0].ids);
    }
}

}  // namespace

int main() {
    {
        NarrowWindows e;
        e.decode_rows = 16U;
        sv::PackedSlotCohort cohort(e, 3U, 16U, 4096U);
        CHECK(cohort.max_window(0U) == 8U && cohort.rows_per_forward() == 16U);
        CHECK(cohort.forward_prompt_rows().piece(true) == 8U && cohort.forward_prompt_rows().piece(false) == 8U);
        CHECK(cohort.prompt_group_capacity().member_rows == 8U && cohort.prompt_group_capacity().rows == 16U);
        const std::vector<std::uint32_t> ids(9U, 3U);
        std::vector<std::uint32_t> top(9U);
        cohort.prefill(1U, ids, true);  // lone prompt has its own wider path
        const sv::CohortPrompt over[] = {{1U, ids, true}, {0U, std::span(ids).first(1U), true}};
        CHECK(throws([&] { cohort.prefill_group(over); }));
        const sv::CohortPrompt rider[] = {{1U, std::span(ids).first(1U), true}};
        const sv::CohortGroup too_long[] = {{.lane = 2U, .rows = 9U}};
        CHECK(throws([&] { cohort.verify_with_prompts(rider, too_long, ids, top); }));
        CHECK(e.book.committed(1U) == 9U && e.book.pending().empty() && cohort.prefill_top(1U) == pick(3U, 8U));
        const sv::CohortGroup legal[] = {{.lane = 2U, .rows = 8U}, {.lane = 0U, .rows = 1U}};
        cohort.verify(legal, ids, top);
        CHECK(top[7] == pick(3U, 7U) && top[8] == pick(3U, 0U));
        cohort.discard_verify();
        CHECK(e.book.committed(2U) == 0U && e.book.pending().empty());
    }
    Engine engine;
    sv::PackedSlotCohort<Engine> cohort(engine, 3, kRows, 4096);
    CHECK(cohort.forward_prompt_rows().enabled() && cohort.prompt_group_capacity().rows == kRows);
    const std::vector<std::uint32_t> wide(12, 7U), other(5, 9U);
    CHECK(throws([&] { cohort.prefill(0, wide, true); }));                     // default: wider than the forward
    CHECK(throws([&] { cohort.set_prompt_passes({kRows - 1U, 1U, false}); }));  // narrower than the forward
    CHECK(throws([&] { cohort.set_prompt_passes({kPromptRows, 4U, false}); })); // members above the slots
    cohort.set_prompt_passes({kPromptRows, 1U, false});
    CHECK(!cohort.forward_prompt_rows().enabled());
    CHECK(cohort.prompt_group_capacity().rows == kPromptRows && cohort.prompt_group_capacity().members == 1U);
    cohort.prefill(0, wide, true);
    CHECK(engine.widest == 12U && engine.book.committed(0) == 12U && cohort.prefill_top(0) == pick(7U, 11U));
    const sv::CohortPrompt two[] = {{1, other, true}, {2, other, true}};
    CHECK(throws([&] { cohort.prefill_group(two); }));  // one member per prompt pass
    cohort.prefill(1, other, true);
    const sv::CohortGroup groups[] = {{.lane = 0, .rows = 2}, {.lane = 1, .rows = 2}};
    const std::uint32_t ids[] = {1, 2, 3, 4};
    std::uint32_t top[4] = {};
    cohort.verify(groups, ids, top);
    CHECK(top[0] == pick(1U, 12U) && top[1] == pick(2U, 13U) && top[2] == pick(3U, 5U) && top[3] == pick(4U, 6U));
    const std::uint32_t keep[] = {1, 2};
    cohort.commit(keep);
    CHECK(engine.book.committed(0) == 13U && engine.book.committed(1) == 7U);
    const sv::CohortGroup over[] = {{.lane = 0, .rows = 3}, {.lane = 1, .rows = 2}};
    const std::uint32_t five[] = {1, 2, 3, 4, 5};
    std::uint32_t top5[5] = {};
    CHECK(throws([&] { cohort.verify(over, five, top5); }));  // a verify forward keeps the row limit
    {
        Engine rider_engine;
        rider_engine.group_rows = kRows;
        sv::PackedSlotCohort rider_cohort(rider_engine, 2U, kRows, 4096U);
        rider_cohort.set_prompt_passes(sv::packed_short_prompt_passes(kPromptRows, kRows, 0U, false, true));
        constexpr std::array first{10U, 11U}, second{20U, 21U};
        const std::array riders{sv::CohortPrompt{0U, first, true}, sv::CohortPrompt{1U, second, true}};
        CHECK(throws([&] { rider_cohort.prefill_group(riders); }));
        rider_cohort.verify_with_prompts(riders, {}, {}, {});
        CHECK(rider_cohort.prefill_top(0U) == pick(first.back(), 1U));
        CHECK(rider_cohort.prefill_top(1U) == pick(second.back(), 1U));
    }
    packed_width_survives_wide_decline();
    grouped_burst_matches_solo();
    paged_wide_prefill_matches_packed();
    {
        Engine wide_engine;
        wide_engine.decode_rows = wide_engine.lone_rows = wide_engine.group_rows = 32;
        sv::PackedSlotCohort<Engine> wide_cohort(wide_engine, 32, 32, 4096);
        const std::vector<std::uint32_t> prompt_ids(32, 5U);
        wide_cohort.prefill(0, prompt_ids, true);
        CHECK(wide_cohort.prefill_top(0) == pick(5U, 31U));

        // A mixed forward crosses the old 16-row boundary; verify and replay
        // must use the packed offsets while each slot keeps its own position.
        const std::vector<std::uint32_t> new_prompt(15, 4U), verify_ids(17, 8U);
        std::vector<std::uint32_t> verify_top(17);
        const sv::CohortPrompt pp[] = {{.lane = 31, .tokens = new_prompt, .first = true}};
        const sv::CohortGroup vv[] = {{.lane = 0, .rows = 17}};
        wide_cohort.verify_with_prompts(pp, vv, verify_ids, verify_top);
        CHECK(wide_engine.widest == 32U && verify_top.front() == pick(8U, 32U) &&
              verify_top.back() == pick(8U, 48U));
        const std::uint32_t retain[] = {8};
        wide_cohort.commit(retain);
        CHECK(wide_engine.book.committed(0) == 40U && wide_engine.book.committed(31) == 15U);
        wide_cohort.verify_with_prompts(pp, vv, verify_ids, verify_top);
        CHECK(verify_top.front() == pick(8U, 40U));
        wide_cohort.discard_verify();
        CHECK(wide_engine.book.committed(0) == 40U && wide_engine.book.committed(31) == 15U &&
              wide_engine.book.pending().empty());

        const std::vector<std::uint32_t> overflow(33, 1U);
        CHECK(throws([&] { wide_cohort.prefill(0, overflow, false); }));
    }
    // Score-suffix forwarding (C01): when emits_first is false, PackedSlotCohort forwards score_row0 == prompt_rows
    // so the engine skips head/argmax/copy over discarded prompt prefix rows while keeping full decode picks.
    {
        struct SuffixEngine {
            std::uint32_t vocab() const { return kVocab; }
            void configure_slots(std::uint32_t n) { book.configure(n, 4096U, 16U); }
            void reset_slot(std::uint32_t s) { book.reset(s); }
            void release_slot(std::uint32_t) {}
            void forward_slots(std::span<const ss::SlotRows> groups, std::span<const std::uint32_t> tokens,
                               std::uint32_t eager, std::span<std::uint32_t> top, bool want_head,
                               std::uint32_t score_row0) {
                const auto& plan = book.plan(groups, 16U);
                last_want_head = want_head;
                last_score_row0 = score_row0;
                // Poison leading prompt rows so any accidental read fails the check.
                std::ranges::fill(top, 0xDEADBEEFU);
                if (want_head) {
                    for (std::size_t g = 0; g < plan.size(); ++g)
                        for (std::uint32_t r = 0; r < plan[g].rows; ++r) {
                            const auto row = plan[g].row0 + r;
                            if (row >= score_row0) top[row] = pick(tokens[row], plan[g].pos0 + r);
                        }
                }
                book.finish_eager(eager);
            }
            void commit_slots(std::span<const std::uint32_t> keep) { book.commit(keep); }
            ss::SlotBook book;
            bool last_want_head = true;
            std::uint32_t last_score_row0 = 999U;
        } suffix_engine;
        sv::PackedSlotCohort<SuffixEngine> suffix_cohort(suffix_engine, 3U, 16U, 4096U);
        suffix_cohort.set_prompt_passes({.group_rows = 16U, .emits_first = false});
        const std::array p0{10U, 11U, 12U};
        suffix_cohort.prefill(0U, p0, true);
        CHECK(!suffix_engine.last_want_head && suffix_engine.last_score_row0 == 3U);

        const std::array p1{20U, 21U, 22U, 23U};
        const std::array d0{13U, 14U};
        std::array<std::uint32_t, 2> dtop{};
        const sv::CohortPrompt pp[] = {{.lane = 1U, .tokens = p1, .first = true}};
        const sv::CohortGroup gg[] = {{.lane = 0U, .rows = 2U}};
        suffix_cohort.verify_with_prompts(pp, gg, d0, dtop);
        CHECK(suffix_engine.last_want_head && suffix_engine.last_score_row0 == 4U);
        CHECK(dtop[0] == pick(13U, 3U) && dtop[1] == pick(14U, 4U));
        const std::array suffix_keep{2U};
        suffix_cohort.commit(suffix_keep);

        // When emits_first is true, prompt rows still need head scores from row 0.
        suffix_cohort.set_prompt_passes({.group_rows = 16U, .emits_first = true});
        const std::array p2{30U, 31U};
        const std::array d1{15U};
        std::array<std::uint32_t, 1> dtop1{};
        const sv::CohortPrompt pp2[] = {{.lane = 2U, .tokens = p2, .first = true}};
        const sv::CohortGroup gg2[] = {{.lane = 0U, .rows = 1U}};
        suffix_cohort.verify_with_prompts(pp2, gg2, d1, dtop1);
        CHECK(suffix_engine.last_want_head && suffix_engine.last_score_row0 == 0U);
        CHECK(suffix_cohort.prefill_top(2U) == pick(31U, 1U) && dtop1[0] == pick(15U, 5U));
        suffix_cohort.discard_verify();
    }
    std::printf("packed prompt passes tests: PASS\n");
    return 0;
}
