// Host test of PackedSlotCohort::set_prompt_passes (strix/serve/packed_slot_cohort.hpp): unset, a prompt shares the
// decode forward's rows and may ride in it (the incumbent geometry); set, a pass of prompts alone takes up to its rows in
// at most its members, a verify forward keeps the row limit and prompts do not ride in decode rounds.
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/session/slot_book.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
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
    std::printf("packed prompt passes tests: PASS\n");
    return 0;
}
