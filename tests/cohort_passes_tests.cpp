#include "strix/cohort_step_plan.hpp"
#include "strix/exec/graph_submission.hpp"
#include "strix/known_window_cohort.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/cohort_regimes.hpp"
#include "strix/qwen/cohort_regime_seeds.hpp"
#include "strix/serve/pair_forward_graph.hpp"

#include <array>
#include <cstdio>
#include <optional>
#include <vector>

namespace {

using strix::serve::CohortPasses;
using strix::serve::plan_cohort_passes;

int failures = 0;

void check(bool ok, const char* what, unsigned lanes, unsigned cap) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s (lanes %u, cap %u)\n", what, lanes, cap);
        ++failures;
    }
}

constexpr bool splits(CohortPasses plan, unsigned count, unsigned first_rows, unsigned last_rows) {
    return plan.count == count && plan.rows(0U) == first_rows && plan.rows(count - 1U) == last_rows;
}

static_assert(plan_cohort_passes(0U, 16U).count == 0U);
static_assert(splits(plan_cohort_passes(1U, 16U), 1U, 1U, 1U));
static_assert(splits(plan_cohort_passes(16U, 16U), 1U, 16U, 16U));
static_assert(splits(plan_cohort_passes(17U, 16U), 2U, 9U, 8U));
static_assert(splits(plan_cohort_passes(24U, 16U), 2U, 12U, 12U));
static_assert(splits(plan_cohort_passes(32U, 16U), 2U, 16U, 16U));
static_assert(splits(plan_cohort_passes(33U, 16U), 3U, 11U, 11U));
static_assert(splits(plan_cohort_passes(34U, 16U), 3U, 12U, 11U));
static_assert(splits(plan_cohort_passes(40U, 0U), 1U, 40U, 40U));   // no cap: one pass
static_assert(splits(plan_cohort_passes(40U, 64U), 1U, 40U, 40U));  // cap above the cohort: one pass
static_assert(splits(plan_cohort_passes(65535U, 16U), 4096U, 16U, 15U));

// Every plan covers the lanes in order with contiguous passes, no pass exceeds the cap, larger passes come first and
// differ by at most one row, the pass count is the minimum ceil(lanes / cap), and with a cap of at least 3 a cohort
// above the cap never has a pass of one row (cap 2 with an odd cohort cannot avoid one at the minimum count).
void coverage() {
    for (unsigned cap = 0U; cap <= 64U; ++cap) {
        for (unsigned lanes = 1U; lanes <= 512U; ++lanes) {
            const auto plan = plan_cohort_passes(lanes, cap);
            const unsigned limit = cap == 0U ? lanes : cap;
            const unsigned minimum = (lanes + limit - 1U) / limit;
            check(plan.count == minimum, "minimum pass count", lanes, cap);
            unsigned next = 0U;
            for (unsigned pass = 0U; pass < plan.count; ++pass) {
                const auto rows = plan.rows(pass);
                check(plan.first(pass) == next, "contiguous in order", lanes, cap);
                check(rows >= 1U && rows <= limit, "pass within the cap", lanes, cap);
                check(pass == 0U || rows <= plan.rows(pass - 1U), "larger passes first", lanes, cap);
                check(rows + 1U >= plan.rows(0U), "passes differ by at most one row", lanes, cap);
                check(lanes <= limit || limit < 3U || rows >= 2U, "no one-row pass above the cap", lanes, cap);
                next += rows;
            }
            check(next == lanes, "all lanes covered once", lanes, cap);
        }
    }
}

void wide_forward() {
    using strix::serve::run_cohort_passes;
    std::vector<unsigned> tokens(512U), snapshot, picks;
    for (unsigned row = 0; row < tokens.size(); ++row) tokens[row] = row;
    unsigned calls = 0;
    run_cohort_passes(tokens, tokens, 512U, snapshot, picks, [&](unsigned first, unsigned rows, auto ids, auto out) {
        ++calls;
        check(first == 0U && rows == 512U, "64 eight-row windows share one forward", rows, 512U);
        for (unsigned r = 0; r < rows; ++r) out[r] = ids[r] + 1U;
    }, [] { throw std::logic_error("unexpected retirement"); });
    check(calls == 1U && tokens.front() == 1U && tokens.back() == 512U && snapshot.empty(),
          "wide pass publishes all picks after the forward", 512U, 512U);
    bool retired = false;
    try {
        run_cohort_passes(tokens, tokens, 512U, snapshot, picks, [](unsigned, unsigned, auto, auto out) {
            out[0] = 0U;
            throw std::runtime_error("device failure");
        }, [&] { retired = true; });
    } catch (const std::runtime_error&) {}
    check(retired && tokens.front() == 1U, "failed wide pass retires before any pick publishes", 512U, 512U);
}

void fixed_and_verify_tiles() {
    using strix::serve::for_each_row_tile;
    std::vector<std::array<unsigned, 2>> tiles;
    for_each_row_tile(17U, 8U, [&](unsigned first, unsigned count) { tiles.push_back({first, count}); });
    check(tiles == std::vector<std::array<unsigned, 2>>{{0U, 8U}, {8U, 8U}, {16U, 1U}},
          "fixed scratch tiles stay full through the last slice", 17, 8);
    // MiniMax target and draft heads bind this tiler: a block-aligned draft geometry (n % block == 0) yields only
    // full blocks, in ascending row order, so the draft's block-major logits keep their offsets.
    tiles.clear();
    for_each_row_tile(24U, 8U, [&](unsigned first, unsigned count) { tiles.push_back({first, count}); });
    check(tiles == std::vector<std::array<unsigned, 2>>{{0U, 8U}, {8U, 8U}, {16U, 8U}},
          "block-aligned head tiles are all full blocks", 24, 8);

    struct Segment { unsigned slot, n_rep, cur, row0, n; };
    struct Spec {
        unsigned slot, n_rep, cur;
        unsigned *row_flag, *replay_flag;
        const Segment* seg = nullptr;
        unsigned nseg = 0;
    };
    const Segment segments[]{{0, 1, 0, 0, 4}, {8, 2, 1, 4, 7}, {9, 3, 0, 11, 6}};
    unsigned flags[17]{}, replay_flag = 0;
    const Spec spec{0, 1, 0, flags, &replay_flag, segments, 3};
    unsigned visited = 0;
    for_each_row_tile(17U, 8U, &spec, [&](unsigned first, unsigned count, const Spec* view) {
        const auto& segment = segments[visited++];
        check(first == segment.row0 && count == segment.n && view && view->slot == segment.slot &&
                  view->n_rep == segment.n_rep && view->cur == segment.cur &&
                  view->row_flag == flags + first && view->replay_flag == &replay_flag,
              "wide verify preserves each window's replay and flags", 17, 8);
    });
    check(visited == 3U, "all verify windows visited", 17, 8);
    for_each_row_tile(8U, 8U, &spec, [&](unsigned first, unsigned count, const Spec* view) {
        check(first == 0U && count == 8U && view == &spec, "narrow verify keeps the whole descriptor", 8, 8);
    });
}

struct PairGraphFixture {
    using KeyType = unsigned;
    strix::serve::PairForwardRound<unsigned> round{};
    unsigned captures = 0, replays = 0;
    bool installed = false;
    [[nodiscard]] unsigned instantiations() const { return captures; }
    [[nodiscard]] unsigned runs() const { return replays; }

    template <class Record, class Prepare, class Submit>
    bool try_run(unsigned key, int, Record record, Prepare prepare, Submit submit) {
        check(key == 3U, "pair key binds the wire phase", 17, 8);
        const auto ran = strix::exec::submit_graph(!installed,
            [&] { record(round); ++captures; installed = true; return true; },
            [&] { return prepare(round); }, [] {}, [&] { installed = false; });
        if (ran) {
            submit(round);
            ++replays;
        }
        return ran;
    }
};

struct PairExchangeFixture {
    bool prepare_ok = true, fail_submit = false;
    unsigned failed_rounds = 0;
    [[nodiscard]] std::optional<unsigned> forward_replay_phase(int) const { return 3U; }
    [[nodiscard]] unsigned reduction_messages(unsigned rows) const { return rows == 17U ? 3U : 0U; }
    template <class Work>
    void record_forward(unsigned& wire, unsigned messages, Work work) {
        wire = messages;
        work();
    }
    [[nodiscard]] bool prepare_forward(unsigned wire, unsigned messages) const {
        check(wire == 13U && messages == wire, "pair wire counts two reductions per layer plus head", 17, 8);
        return prepare_ok;
    }
    void submit_forward(unsigned wire, unsigned reductions) const {
        check(wire == 13U && reductions == 4U, "pair submit advances the reduction cursor", 17, 8);
        if (fail_submit) throw std::runtime_error("transport submit failed");
    }
    void fail_forward() { ++failed_rounds; }
};

void pair_forward_capture() {
    using namespace strix::serve;
    PairGraphFixture graph;
    PairExchangeFixture exchange;
    float buffer[2]{};
    auto* a = &buffer[0];
    auto* b = &buffer[1];
    unsigned layer = 9U;
    std::uint64_t publications = 10U;
    bool recording = false, fail_record = false;
    unsigned ready_calls = 0, heads = 0;
    const DecodeGraphStats stats{"fixture", 0};
    const auto run = [&](ForwardGraphDiagnostics diagnostics) {
        return run_pair_forward(graph, exchange, 0, diagnostics, {17U, 2U, true, false},
            {a, b, layer, publications}, stats,
            [&] { ++ready_calls; return true; },
            [](unsigned& key, unsigned phase) { key = phase; return true; },
            [&](bool active) { recording = active; },
            [&] {
                std::swap(a, b);
                layer = 42U;
                publications += 2U;
                if (fail_record) throw std::runtime_error("graph record failed");
            }, [&] {
                check(recording, "pair head is recorded inside the trunk graph", 17, 8);
                ++heads;
            });
    };
    check(!run({.null_site = true}) && ready_calls == 0U, "diagnostics block capture before touching resources", 17, 8);
    if (!forward_graphs_enabled()) return;

    fail_record = true;
    bool threw = false;
    try { (void)run({}); } catch (const std::runtime_error&) { threw = true; }
    check(threw && !recording && a == &buffer[0] && b == &buffer[1] && layer == 9U &&
              publications == 10U && exchange.failed_rounds == 0U,
          "recording exception restores state before wire prepare", 17, 8);
    fail_record = false;
    exchange.prepare_ok = false;
    check(!run({}) && !recording && a == &buffer[0] && b == &buffer[1] && layer == 9U && publications == 10U,
          "wire refusal leaves the cursor for eager fallback", 17, 8);
    exchange.prepare_ok = true;
    check(run({}) && layer == 1U && publications == 12U && heads == 2U,
          "replay advances the cursor and accounts publications once", 17, 8);
    exchange.fail_submit = true;
    threw = false;
    try { (void)run({}); } catch (const std::runtime_error&) { threw = true; }
    check(threw && exchange.failed_rounds == 1U && publications == 12U && heads == 2U,
          "a failure after wire preparation retires that wire round", 17, 8);
}

void chunk_coverage() {
    using strix::serve::plan_cohort_chunk_passes;
    // An eight-lane chunk can share its narrower operators. Two such chunks
    // share one wide operator, with the last two lanes in another pass.
    const std::size_t chunks[] = {8, 8, 2};
    const std::size_t passes[] = {2, 1};
    const auto plan = plan_cohort_chunk_passes(chunks, passes, 18);
    check(plan.size() == 2U, "two physical passes", 18, 16);
    if (plan.size() == 2U) {
        check(plan[0].first_member == 0U && plan[0].members == 16U && plan[0].first_chunk == 0U && plan[0].chunks == 2U,
              "two chunks share one forward", 18, 16);
        check(plan[1].first_member == 16U && plan[1].members == 2U && plan[1].first_chunk == 2U && plan[1].chunks == 1U,
              "tail pass starts at the next member", 18, 16);
    }
    const auto one = plan_cohort_chunk_passes(chunks, {}, 18);
    check(one.size() == 1U && one.front().members == 18U && one.front().chunks == 3U,
          "implicit single forward", 18, 0);
    const auto rejects = [](std::span<const std::size_t> sizes, std::span<const std::size_t> caps, std::size_t members) {
        try { static_cast<void>(plan_cohort_chunk_passes(sizes, caps, members)); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(rejects(chunks, std::array<std::size_t, 1>{2}, 18), "missing chunks", 18, 16);
    check(rejects(chunks, std::array<std::size_t, 1>{4}, 18), "extra chunks", 18, 16);
    check(rejects(chunks, std::array<std::size_t, 2>{0, 3}, 18), "empty pass", 18, 16);
    check(rejects(std::array<std::size_t, 2>{18, 0}, {}, 18), "empty chunk", 18, 16);
    check(rejects(chunks, passes, 17), "extra members", 17, 16);
    check(rejects(chunks, passes, 19), "missing members", 19, 16);
}

void served_regimes() {
    using strix::serve::CohortRegime;
    using strix::serve::CohortRegimes;
    const auto forced = CohortRegimes::resolve("on", {});
    for (unsigned width = 0; width <= 65U; ++width) {
        const auto expected = width == 0U || width > 64U ? CohortRegime::incumbent
            : width <= 8U ? CohortRegime::speculative : width <= 24U ? CohortRegime::batched : CohortRegime::wide;
        check(forced.select(width) == expected, "forced width chooses the intended regime", width, 64);
    }
    const auto measured = CohortRegimes::resolve("auto", "4:102:83,8:90:80,9:91:96,16:89:89,17:104:90,64:106:74");
    check(measured.select(4) == CohortRegime::speculative && measured.select(8) == CohortRegime::speculative,
          "measured speculative wins", 8, 64);
    check(measured.select(5) == CohortRegime::incumbent && measured.select(9) == CohortRegime::incumbent &&
              measured.select(16) == CohortRegime::incumbent, "missing, slower and tied widths keep the incumbent", 16, 64);
    check(measured.select(17) == CohortRegime::batched && measured.select(64) == CohortRegime::wide,
          "measured widths choose their own band", 64, 64);
    check(CohortRegimes::resolve("auto", "9:95:70").select(9) == CohortRegime::batched, "measured batching wins", 9, 64);
    check(CohortRegimes::resolve("auto", {}).select(8) == CohortRegime::incumbent &&
              CohortRegimes::resolve({}, "8:95:70").select(8) == CohortRegime::incumbent,
          "no calibration and no opt-in both preserve the incumbent", 8, 64);
    using strix::profile::Name;
    constexpr std::string_view costs = "1:9:1,exact/8:101:100,fast/8:89:89,fast/12:90:80,turbo/64:80:78";
    const auto exact = CohortRegimes::resolve({}, costs, Name::standard);
    const auto fast = CohortRegimes::resolve({}, costs, Name::fast);
    const auto turbo = CohortRegimes::resolve({}, costs, Name::turbo);
    check(exact.select(1U) == CohortRegime::incumbent && exact.select(8U) == CohortRegime::speculative &&
              exact.select(12U) == CohortRegime::incumbent, "implicit auto needs a matching tier and any strict win", 8, 64);
    check(fast.select(8U) == CohortRegime::incumbent && fast.select(12U) == CohortRegime::batched &&
              turbo.select(64U) == CohortRegime::wide && turbo.select(12U) == CohortRegime::incumbent,
          "tier-scoped defaults preserve ties and unmatched widths", 64, 64);
    check(CohortRegimes::resolve("off", costs, Name::standard).select(8U) == CohortRegime::incumbent,
          "explicit off restores the incumbent", 8, 64);
    check(CohortRegimes::resolve("auto", "exact/8:10:10,8:10:1").select(8U) == CohortRegime::incumbent &&
              CohortRegimes::resolve("auto", "8:10:1,exact/8:10:10").select(8U) == CohortRegime::incumbent,
          "tier evidence takes precedence in either input order", 8, 64);
    for (const auto* invalid : {"8:1", "8:2:0", "8:-2:1", "8:2:1,", "8:2:1,8:3:2",
                               "65:2:1", "0:2:1", "8:2:18446744073709551616", "8:2:1:0",
                               "unknown/8:2:1", "fast/8:2:1,fast/8:3:1"}) {
        bool rejected = false;
        try { static_cast<void>(CohortRegimes::resolve("auto", invalid)); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "reject malformed, duplicate or unrepresentable cost", 0, 64);
    }

    // Seeding hook and precedence (strix/qwen/cohort_regime_seeds.hpp):
    static_assert(strix::qwen::normalize_gpu_arch("gfx1151:sramecc-:xnack-") == "gfx1151");
    static_assert(strix::qwen::normalize_gpu_arch("gfx1151") == "gfx1151");
    static_assert(strix::qwen::default_cohort_regime_costs(
        strix::model_data::qwen4_35b_a3b::name, "gfx1151").empty());
    static_assert(strix::qwen::default_cohort_regime_costs(
        strix::model_data::qwen4_35b_a3b::name, "gfx1100").empty());
    static_assert(strix::qwen::default_cohort_regime_costs("other-model", "gfx1151").empty());

    const auto qwen4 = strix::model_data::qwen4_35b_a3b::name;
    const auto unseeded = strix::qwen::resolve_cohort_regimes(
        false, qwen4, Name::standard, {}, {}, "gfx1151:sramecc-:xnack-");
    check(unseeded.mode == "auto" && unseeded.costs_source == "empty" && !unseeded.regimes.enabled() &&
              unseeded.regimes.select(8U) == CohortRegime::incumbent &&
              strix::qwen::format_cohort_regime_summary(unseeded.regimes) ==
                  "C4=incumbent,C8=incumbent,C16=incumbent,C32=incumbent,C64=incumbent",
          "unseeded default fails closed to incumbent", 8, 64);

    const strix::qwen::CohortRegimeSeed synthetic_seed{
        "exact/8:100:80,fast/16:95:75,turbo/64:90:70", "seeded:gfx1151"};
    const auto seeded_exact = strix::qwen::resolve_cohort_regimes(
        false, qwen4, Name::standard, {}, {}, "gfx1151", synthetic_seed);
    check(seeded_exact.mode == "auto" && seeded_exact.costs_source == "seeded:gfx1151" &&
              seeded_exact.regimes.enabled() &&
              seeded_exact.regimes.select(8U) == CohortRegime::speculative &&
              seeded_exact.regimes.select(16U) == CohortRegime::incumbent &&
              strix::qwen::format_cohort_regime_summary(seeded_exact.regimes) ==
                  "C4=incumbent,C8=speculative,C16=incumbent,C32=incumbent,C64=incumbent",
          "seed hook selects tier-matched widths under implicit auto", 8, 64);

    const auto seeded_fast = strix::qwen::resolve_cohort_regimes(
        false, qwen4, Name::fast, {}, {}, "gfx1151", synthetic_seed);
    check(seeded_fast.costs_source == "seeded:gfx1151" &&
              seeded_fast.regimes.select(16U) == CohortRegime::batched &&
              seeded_fast.regimes.select(8U) == CohortRegime::incumbent,
          "seed hook isolates fast tier from exact tier", 16, 64);

    const auto env_override = strix::qwen::resolve_cohort_regimes(
        false, qwen4, Name::standard, {}, "exact/16:100:80", "gfx1151", synthetic_seed);
    check(env_override.mode == "auto" && env_override.costs_source == "env" &&
              env_override.regimes.select(16U) == CohortRegime::batched &&
              env_override.regimes.select(8U) == CohortRegime::incumbent,
          "explicit env costs override architecture seed", 16, 64);

    const auto off_override = strix::qwen::resolve_cohort_regimes(
        false, qwen4, Name::standard, "off", "exact/8:100:80", "gfx1151", synthetic_seed);
    check(off_override.mode == "off" && off_override.costs_source == "off" && !off_override.regimes.enabled(),
          "explicit off overrides both env and seed", 8, 64);

    const auto baseline_off = strix::qwen::resolve_cohort_regimes(
        true, qwen4, Name::standard, "on", "exact/8:100:80", "gfx1151", synthetic_seed);
    check(baseline_off.mode == "off" && baseline_off.costs_source == "off" && !baseline_off.regimes.enabled(),
          "baseline forces incumbent regardless of env or seed", 8, 64);

    const auto quality_off = strix::qwen::resolve_cohort_regimes(
        false, qwen4, Name::quality, "on", "exact/8:100:80", "gfx1151", synthetic_seed);
    check(quality_off.mode == "off" && quality_off.costs_source == "off" && !quality_off.regimes.enabled(),
          "quality tier forces incumbent", 8, 64);

    const auto forced_on = strix::qwen::resolve_cohort_regimes(
        false, qwen4, Name::turbo, "on", {}, "gfx1151", synthetic_seed);
    check(forced_on.mode == "on" && forced_on.costs_source == "on" && forced_on.regimes.enabled() &&
              forced_on.regimes.select(64U) == CohortRegime::wide,
          "explicit on forces qualification mode", 64, 64);

    bool invalid_mode_rejected = false;
    try {
        static_cast<void>(strix::qwen::resolve_cohort_regimes(false, qwen4, Name::standard, "bogus", {}, "gfx1151"));
    } catch (const std::invalid_argument&) {
        invalid_mode_rejected = true;
    }
    check(invalid_mode_rejected, "resolve_cohort_regimes rejects invalid mode", 0, 64);

    strix::serve::SmallCohortProposalPrice small;
    check(small.depth(7U) == 3U && small.depth(2U) == 2U, "small cohort prices only available depths", 6, 48);
    for (unsigned depth = 3U; depth <= 7U; ++depth) {
        small.observe(depth, depth == 5U ? 1.0 : 2.0);
        small.observe(depth, depth == 5U ? 1.0 : 2.0);
    }
    check(small.depth(7U) == 5U && small.depth(4U) == 3U, "small cohort picks the best observed depth within its cap", 6, 48);

    strix::serve::CohortRegimePlanner live;
    check(live.depth(CohortRegime::speculative, 4U, 3U, 1.0) == 3U,
          "C4 keeps its initial depth", 4, 48);
    check(live.depth(CohortRegime::speculative, 8U, 3U, 1.0) == 1U,
          "C8 starts with the R2 owner", 8, 48);
    for (unsigned sample = 0; sample < 2U; ++sample)
        live.observe(CohortRegime::speculative, 8U, 1U, 10.0);
    check(live.depth(CohortRegime::speculative, 8U, 3U, 1.0) == 2U,
          "C8 tries two proposals when R4 fits", 8, 48);
    for (unsigned sample = 0; sample < 2U; ++sample) {
        live.observe(CohortRegime::speculative, 8U, 2U, 9.99);
        live.observe(CohortRegime::speculative, 8U, 3U, 11.0);
    }
    check(live.depth(CohortRegime::speculative, 8U, 3U, 1.0) == 2U &&
              live.depth(CohortRegime::speculative, 8U, 1U, 1.0) == 1U &&
              live.depth(CohortRegime::speculative, 7U, 3U, 1.0) == 1U,
          "strict C8 winner respects cap and does not train C7", 8, 48);

    strix::serve::BatchedProposalPrice medium;
    check(medium.depth(2U) == 0U, "medium pricer starts with plain", 12, 48);
    for (unsigned sample = 0; sample < 2U; ++sample) medium.observe(0U, 10.0);
    check(medium.depth(2U) == 1U, "medium pricer tries one proposal", 12, 48);
    for (unsigned sample = 0; sample < 2U; ++sample) medium.observe(1U, 9.99);
    check(medium.depth(2U) == 2U, "medium pricer tries the second available proposal", 12, 48);
    for (unsigned sample = 0; sample < 2U; ++sample) medium.observe(2U, 12.0);
    check(medium.depth(2U) == 1U, "medium pricer keeps a strict win over plain without a minimum gain", 12, 48);

    strix::serve::WideCohortAcceptance wide;
    check(wide.depth(0.45) == 1U && wide.depth(0.44) == 0U, "wide acceptance threshold is inclusive", 64, 128);
    for (unsigned round = 2U; round < strix::serve::WideLivePrice::first_backoff; ++round)
        check(wide.depth(0.44) == 0U, "plain stays in effect during the acceptance backoff", 64, 64);
    check(wide.depth(0.44) == 1U && wide.depth(0.46) == 1U, "same-width acceptance can recover after a probe", 64, 128);
}

void wide_operator_tiles() {
    using strix::serve::plan_cohort_operator_tiles;
    const std::size_t chunks[]{8, 8, 8, 8, 8, 8, 8, 8};
    const std::uint32_t rows[]{16, 16, 16, 16, 16, 16, 16, 16};
    const auto tiles = plan_cohort_operator_tiles(chunks, rows, 64, 32);
    check(tiles.size() == 4U, "C64 uses four bounded operator tiles inside one traversal", 64, 32);
    for (std::size_t i = 0; i < tiles.size(); ++i)
        check(tiles[i].first_chunk == i * 2U && tiles[i].chunks == 2U &&
                  tiles[i].first_member == i * 16U && tiles[i].members == 16U,
              "each C64 tile retains whole chunks in lane order", 64, 32);
    const auto tail = plan_cohort_operator_tiles(std::array<std::size_t, 3>{8, 8, 1},
                                                 std::array<std::uint32_t, 3>{16, 16, 2}, 17, 32);
    check(tail.size() == 2U && tail.back().first_member == 16U && tail.back().members == 1U,
          "C17 submits its tail in the same traversal", 17, 32);
    bool rejected = false;
    try { static_cast<void>(plan_cohort_operator_tiles(chunks, rows, 64, 15)); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "a chunk above the launcher's row capacity is refused", 64, 15);
}

// The pre-widening row split (<= 32 rows), kept as the golden for the narrow band.
std::array<strix::CohortRowLaunch, 3> narrow_row_split(std::size_t count) {
    std::array<strix::CohortRowLaunch, 3> plan{};
    if (count == 15U || count == 31U) {
        plan[0] = {0U, count + 1U};
        return plan;
    }
    std::size_t offset = 0, launch = 0;
    while (count != 0U) {
        const std::size_t rows = count >= 32U ? 32U : count >= 16U ? 16U : count >= 8U ? 8U : count;
        plan[launch++] = {offset, rows};
        offset += rows;
        count -= rows;
    }
    return plan;
}

void wide_band_tiles() {
    using strix::cohort_width_limits;
    using strix::serve::plan_cohort_operator_tiles;
    check(strix::kCohortOperatorMaxSessions == 64U && strix::kCohortOperatorMaxRows == 128U,
          "operators accept the full logical band", 64, 128);
    check(cohort_width_limits(16).joint_rows == 32U && cohort_width_limits(1).joint_rows == 32U,
          "the narrow band keeps its 32-row tiles", 16, 32);
    check(cohort_width_limits(64).joint_rows == 128U && cohort_width_limits(64).max_sessions == 64U,
          "C64 admits 128 joint rows", 64, 128);
    // C64 / R128: one tile covering every chunk and member.
    const std::size_t chunks[]{8, 8, 8, 8, 8, 8, 8, 8};
    const std::uint32_t rows[]{16, 16, 16, 16, 16, 16, 16, 16};
    const auto one = plan_cohort_operator_tiles(chunks, rows, 64, cohort_width_limits(64).joint_rows);
    check(one.size() == 1U && one[0].first_chunk == 0U && one[0].chunks == 8U && one[0].first_member == 0U &&
              one[0].members == 64U,
          "C64 runs one wide pass", 64, 128);
    // C32 / R64: one tile.
    const auto c32 = plan_cohort_operator_tiles(std::span(chunks).first(4), std::span(rows).first(4), 32,
                                                cohort_width_limits(32).joint_rows);
    check(c32.size() == 1U && c32[0].members == 32U, "C32 runs one wide pass", 32, 64);
    // <= 16 sessions: the pre-widening plans (32-row operator tiles), as literal goldens.
    struct NarrowGolden { std::uint32_t rows[2]; std::size_t tiles; };
    const NarrowGolden narrow[]{{{16, 16}, 1U}, {{16, 8}, 1U}, {{32, 32}, 2U}, {{2, 30}, 1U}, {{31, 1}, 1U}, {{17, 16}, 2U}};
    for (const auto& g : narrow) {
        const std::size_t sizes[]{8, 8};
        const auto band = plan_cohort_operator_tiles(sizes, g.rows, 16, cohort_width_limits(16).joint_rows);
        bool same = band.size() == g.tiles;
        for (std::size_t i = 0; same && i < band.size(); ++i)
            same = band[i].first_chunk == (g.tiles == 1U ? 0U : i) && band[i].chunks == (g.tiles == 1U ? 2U : 1U) &&
                   band[i].first_member == (g.tiles == 1U ? 0U : i * 8U) && band[i].members == (g.tiles == 1U ? 16U : 8U);
        check(same, "a <= 16-session plan matches the 32-row operator golden", 16, 32);
    }
    bool narrow_refused = false;
    try {
        static_cast<void>(plan_cohort_operator_tiles(std::array<std::size_t, 1>{16}, std::array<std::uint32_t, 1>{33},
                                                     16, cohort_width_limits(16).joint_rows));
    } catch (const std::invalid_argument&) { narrow_refused = true; }
    check(narrow_refused, "a 16-session chunk above 32 rows is still refused", 16, 32);
    // Row split: identical to the narrow rule up to 32 rows; above it full 32-row launches then the narrow tail.
    for (std::size_t count = 0; count <= 32U; ++count) {
        const auto wide = strix::cohort_row_split(count);
        const auto old = narrow_row_split(count);
        bool same = wide[3].rows == 0U && wide[4].rows == 0U && wide[5].rows == 0U;
        for (std::size_t i = 0; same && i < old.size(); ++i)
            same = wide[i].offset == old[i].offset && wide[i].rows == old[i].rows;
        check(same, "the row split is unchanged up to 32 rows", static_cast<unsigned>(count), 32);
    }
    for (std::size_t count = 33; count <= 128U; ++count) {
        const auto plan = strix::cohort_row_split(count);
        const auto full = (count - 1U) / 32U;
        const auto tail = narrow_row_split(count - full * 32U);
        bool ok = true;
        for (std::size_t i = 0; i < full; ++i) ok = ok && plan[i].offset == i * 32U && plan[i].rows == 32U;
        for (std::size_t i = 0; i < tail.size(); ++i)
            ok = ok && plan[full + i].rows == tail[i].rows &&
                 (tail[i].rows == 0U || plan[full + i].offset == full * 32U + tail[i].offset);
        std::size_t end = 0;
        for (const auto& l : plan) if (l.rows) end = l.offset + l.rows;
        ok = ok && end >= count && end <= 128U && end - count <= 1U;
        check(ok, "wide row split: full 32-row launches then the narrow tail", static_cast<unsigned>(count), 128);
    }
    bool rejected = false;
    try { static_cast<void>(strix::cohort_row_split(129)); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "the row split refuses more than 128 rows", 129, 128);
}

void active_row_coverage() {
    using strix::serve::CohortRowPrefix;
    using strix::serve::plan_cohort_row_order;
    std::array<CohortRowPrefix, 16> windows{};
    for (std::size_t member = 0; member < windows.size(); ++member)
        windows[member] = {2, 1U + (member % 2U)};
    const auto plan = plan_cohort_row_order(windows);
    check(plan.rows.size() == 32U && plan.active == 24U, "active union excludes eight padded routes", 16, 16);
    std::array<std::array<unsigned, 2>, 16> seen{};
    for (std::size_t i = 0; i < plan.rows.size(); ++i) {
        const auto [member, row] = plan.rows[i];
        ++seen.at(member).at(row);
        check((i < plan.active) == (row < windows[member].active), "active rows before padding", 16, 16);
        if (i != 0U && i != plan.active) {
            const auto prev = plan.rows[i - 1U];
            check(prev.member < member || (prev.member == member && prev.row < row), "keep order within each prefix", 16, 16);
        }
    }
    for (const auto& rows : seen)
        check(rows[0] == 1U && rows[1] == 1U, "every destination included once", 16, 16);
    bool rejected = false;
    try { static_cast<void>(plan_cohort_row_order(std::array{CohortRowPrefix{2, 3}})); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "reject invalid prefix", 16, 16);
}

void test_exact_routed_union_row_sources() {
    constexpr unsigned lanes = 8U;
    std::array<strix::serve::CohortRowPrefix, lanes> windows{};
    std::array<strix::ExecutionMemoryBinding, lanes> scratch{};
    std::array<strix::ExecutionRuntimeResources, lanes> resources{};
    std::array<strix::SessionStateMemoryBinding, lanes> states{};
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        const auto width = lane % 2U == 0U ? 2U : 4U;
        windows[lane] = {width, width - 1U};
        scratch[lane].execution_identity = width;
        resources[lane].scratch = &scratch[lane];
    }
    const auto order = strix::serve::plan_cohort_row_order(windows);
    std::vector<strix::ExecutionDispatchContext> rows;
    for (const auto [lane, index] : order.rows) {
        auto& row = rows.emplace_back();
        row.execution_identity = scratch[lane].execution_identity;
        row.position = 10U * lane + index;
        row.resources = &resources[lane];
        row.session_state_memory = &states[lane];
    }
    check(order.active == 16U && rows.size() == 24U, "mixed C8 physical and active rows", lanes, 24U);
    check(!strix::known_window_row_source_follows(rows, 1U), "single windows reject foreign sources", lanes, 24U);

    const strix::KnownWindowCohortScope cohort;
    for (std::size_t row = 0; row < rows.size(); ++row)
        check(strix::known_window_row_source_follows(rows, row), "EXACT union admits distinct window sources", lanes, 24U);

    // Packed rows 1 and 2 are consecutive active rows of the R4 lane.
    const auto valid = rows[2];
    rows[2].execution_identity = rows.front().execution_identity;
    check(!strix::known_window_row_source_follows(rows, 2U), "reject a foreign identity within a lane", lanes, 24U);
    rows[2] = valid;
    rows[2].resources = rows.front().resources;
    check(!strix::known_window_row_source_follows(rows, 2U), "reject foreign scratch within a lane", lanes, 24U);
    rows[2] = valid;
    ++rows[2].position;
    check(!strix::known_window_row_source_follows(rows, 2U), "reject a position gap within a lane", lanes, 24U);
}

}  // namespace

int main() {
    coverage();
    wide_forward();
    fixed_and_verify_tiles();
    pair_forward_capture();
    chunk_coverage();
    active_row_coverage();
    test_exact_routed_union_row_sources();
    served_regimes();
    wide_operator_tiles();
    wide_band_tiles();
    if (failures) {
        std::fprintf(stderr, "cohort passes tests: %d failures\n", failures);
        return 1;
    }
    std::printf("cohort passes tests: PASS\n");
    return 0;
}
