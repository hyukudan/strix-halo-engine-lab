// FixedKvCohort: a resident decoder with preallocated KV slots bound to the greedy cohort contract.
// Invariants: geometry refusal, one decode row per lane forwarded in window order, final logits of a sampled
// lane read from its row of the pending window (never another lane's, never after commit or its release), decoders
// without logits stay greedy-only, an emits-first decoder serves the first id and final scores of its own last
// prefill call until the next call or the lane's release, and commit needs a pending verify window. A decoder with
// per-slot verify windows serves one drafted lane per verify (the kept prefix committed, a released lane's window
// discarded), and a cohort that drafts through it under the live-lane rule emits the ids of one-row decode.
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/phase_program_identity.hpp"
#include "strix/spec/block/block_drafter.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using strix::serve::CohortGroup;
using strix::serve::FixedKvCohort;

namespace {

int failures = 0;

void check(bool value, const std::string& label) {
    if (!value) {
        std::fprintf(stderr, "FAIL %s\n", label.c_str());
        ++failures;
    }
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// Greedy-only decoder: top[row] = 1000 * lane + token, records every call.
struct GreedyDecoder {
    std::uint32_t allocated = 0;
    std::vector<std::uint32_t> prefilled;
    std::vector<std::uint32_t> last_slots;
    void allocate_slots(std::uint32_t lanes) { allocated = lanes; }
    void prefill_slot(std::uint32_t lane, std::span<const std::uint32_t>, bool first) {
        prefilled.push_back(lane * 2U + (first ? 1U : 0U));
    }
    void decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        last_slots.assign(slots.begin(), slots.end());
        for (std::size_t row = 0; row < slots.size(); ++row) top[row] = 1000U * slots[row] + tokens[row];
    }
};

// The shared HTTP bridge resolves supplied rows on each independent slot and each prompt slice.
struct SpliceDecoder : GreedyDecoder {
    static constexpr unsigned embed_width() { return 3U; }
    struct Piece { unsigned lane; bool first, final; std::vector<std::uint32_t> ids; std::vector<std::uint16_t> rows; };
    std::vector<Piece> pieces;
    bool fail_splice = false;
    unsigned prefill_slot_spliced(unsigned lane, std::span<const unsigned> ids, bool first, bool final,
                                  const strix::session::EmbedSplice& splice) {
        if (fail_splice) throw std::runtime_error("injected splice failure");
        Piece piece{lane, first, final, {ids.begin(), ids.end()}, {}};
        for (const auto& segment : splice.segments)
            piece.rows.insert(piece.rows.end(), segment.data, segment.data + segment.rows * splice.width);
        pieces.push_back(std::move(piece));
        return 0U;
    }
};

void test_embedding_rows() {
    using namespace strix;
    session::EmbedInterner interner;
    session::EmbedRows rows;
    rows.digest[0] = 9U;
    rows.rows = 2U;
    rows.width = 3U;
    rows.real_token_id = 7U;
    rows.data = {1U, 2U, 3U, 4U, 5U, 6U};
    const auto lease = interner.intern(std::move(rows));
    const auto ids = lease.ids();
    auto table = std::make_shared<const session::EmbedTable>(std::vector{lease});
    auto decoder = std::make_unique<SpliceDecoder>();
    auto* observed = decoder.get();
    FixedKvCohort<SpliceDecoder> backend(std::move(decoder), 64U, 2U, 2U);
    check(backend.supports_embed_rows(), "spliced decoder advertises supplied rows");
    backend.bind_lane_embeds(1U, table);
    const std::array first{5U, ids[0]};
    const std::array second{ids[1], 6U};
    backend.prefill_request(1U, first, true, {4U, 8U, false});
    check(backend.max_window(1U) == 1U && !backend.lane_speculation_ready(1U),
          "partial image prefill keeps its supplied-row guard");
    observed->fail_splice = true;
    check(throws([&] { backend.prefill_request(1U, second, false, {4U, 8U, true}); }) &&
              backend.max_window(1U) == 1U, "failed final image prefill retains the table");
    observed->fail_splice = false;
    backend.prefill_request(1U, second, false, {4U, 8U, true});
    check(observed->pieces.size() == 2U && observed->pieces[0].lane == 1U && observed->pieces[0].first &&
              !observed->pieces[0].final && !observed->pieces[1].first && observed->pieces[1].final,
          "supplied rows preserve slot and slice boundaries");
    check(observed->pieces[0].ids == std::vector<unsigned>({5U, 7U}) &&
              observed->pieces[1].ids == std::vector<unsigned>({7U, 6U}) &&
              observed->pieces[0].rows == std::vector<std::uint16_t>({1U, 2U, 3U}) &&
              observed->pieces[1].rows == std::vector<std::uint16_t>({4U, 5U, 6U}),
          "virtual rows resolve to the right payload across chunk boundaries");
    backend.prefill(1U, std::array{1U, 2U}, false);
    check(observed->pieces.size() == 2U && observed->prefilled == std::vector<unsigned>({2U}),
          "completed image prefill drops its table before the request is released");
    observed->prefilled.clear();
    backend.prefill(0U, std::array{1U, 2U}, true);
    check(observed->prefilled == std::vector<unsigned>({1U}), "text lane retains its existing call");
    auto wrong = std::make_shared<const session::EmbedTable>();
    backend.bind_lane_embeds(0U, wrong);
    check(throws([&] { backend.prefill(0U, first, true); }), "unbound virtual handle refuses before decoder work");
    backend.release(1U);
    backend.release(0U);
    check(backend.co_forward_prompt_eligible({}) == false, "plain backend remains without co-forward");
    backend.prefill(1U, std::array{1U, 2U}, true);
    check(observed->pieces.size() == 2U, "released lane drops its table before text reuse");
    FixedKvCohort<GreedyDecoder> plain(std::make_unique<GreedyDecoder>(), 64U, 2U, 2U);
    check(!plain.supports_embed_rows() && throws([&] { plain.bind_lane_embeds(0U, table); }),
          "a decoder without splicing refuses supplied rows");
}

// Sampling-capable decoder: row r of the last window holds logits {r, lane, r, lane}.
struct LogitsDecoder : GreedyDecoder {
    bool supported = true;
    [[nodiscard]] bool final_logits_supported() const { return supported; }
    [[nodiscard]] std::uint32_t logit_width() const { return 4U; }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        const auto lane = static_cast<float>(last_slots.at(row));
        const auto r = static_cast<float>(row);
        out[0] = r;
        out[1] = lane;
        out[2] = r;
        out[3] = lane;
    }
};

struct CoForwardDecoder : LogitsDecoder {
    unsigned calls = 0;
    bool fail = false, decode_first = false;
    std::vector<std::uint32_t> order, kept;
    std::size_t staged = 0;

    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool) {
        last_slots = {lane};
        return tokens.back();
    }
    [[nodiscard]] strix::serve::ForwardPromptRows co_forward_limits() const {
        return {.rows = 8U, .prompt_rows = 64U, .co_forward_rows = 8U, .members = 3U, .decode_windows = false,
                .unified_verify_rows = 6U, .unified_window_rows = 3U, .decode_first = decode_first};
    }
    [[nodiscard]] bool co_forward_prompt_eligible(const strix::serve::CohortPrefillScope&) const { return true; }
    void forward_slots_with_prompts(std::span<const strix::serve::CohortForwardMember> members,
                                    std::span<std::uint32_t> top, std::size_t staged_members) {
        ++calls;
        if (fail) throw std::runtime_error("injected resident error");
        staged = staged_members;
        last_slots.clear();
        order.clear();
        std::size_t scored = 0;
        for (const auto& member : members) {
            order.push_back(member.lane);
            for (const auto id : member.tokens.last(member.scores)) {
                last_slots.push_back(member.lane);
                top[scored++] = id;
            }
        }
    }
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return 6U; }
    [[nodiscard]] std::uint32_t max_slot_window() const { return 3U; }
    [[nodiscard]] bool samples_windows_in_round() const { return true; }
    void sample_slot_windows(std::span<strix::serve::CohortSampleWindow> requests, bool mixed) {
        check(mixed, "co-forward sampling uses the compact mixed score image");
        for (auto& sample : requests) sample.result = {1U, {last_slots.at(sample.lane)}};
    }
    void stage_slot_rows(std::span<const strix::session::SlotRows>, std::span<const std::uint32_t>,
                         std::span<std::uint32_t>) {
        throw std::logic_error("unexpected separate verify pass");
    }
    void commit_slot_rows(std::span<const strix::session::SlotRows> lanes, std::span<const std::uint32_t>,
                          std::span<const std::uint32_t> keep) {
        check(lanes.size() == staged, "co-forward commit only includes decode windows");
        kept.assign(keep.begin(), keep.end());
        staged = 0;
    }
};

// A phase-sensitive decoder with byte-addressable state and score rows.
// A total-row-based or wrong-phase dispatch changes the modeled payloads.
struct PhaseProgramDecoder : LogitsDecoder {
    struct State {
        std::array<std::uint32_t, 4> kv{};
        std::array<std::uint32_t, 2> history{};
        friend bool operator==(const State&, const State&) = default;
    };
    std::array<State, 4> states{};
    std::vector<std::array<float, 4>> scores;
    unsigned prompt_groups = 0;
    std::uint64_t prompt_scope_rows = 0;
    bool co_forward = true;

    [[nodiscard]] strix::serve::ForwardPromptRows co_forward_limits() const {
        if (!co_forward) return {};
        return {.rows = 72U, .lane_rows = 64U, .prompt_rows = 256U, .co_forward_rows = 74U,
                .members = 4U, .phase_programs = true};
    }
    [[nodiscard]] bool co_forward_prompt_eligible(const strix::serve::CohortPrefillScope&) const { return true; }
    [[nodiscard]] bool can_group_co_forward_piece(std::size_t rows) const { return rows > 16U; }
    [[nodiscard]] strix::serve::PrefillGroupCapacity prefill_group_capacity() const {
        return {.members = 3U, .rows = 72U, .member_rows = 64U, .max_rows_per_pass = 72U, .max_members_per_pass = 3U};
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t, std::uint64_t positions = 0U) const {
        return positions > 100U ? 1U : 0U;
    }
    void prefill_group_first(std::span<const strix::serve::CohortPrompt> chunks, std::span<unsigned> top) {
        prefill_group_chunks(chunks, top);
    }
    unsigned append(unsigned lane, unsigned id, unsigned phase) {
        auto& state = states.at(lane);
        const auto row = state.kv[3]++;
        state.kv[row % 3U] = phase * 1234U + id + row;
        state.history[0] = state.history[1];
        state.history[1] = state.kv[row % 3U];
        return state.history[1] ^ state.history[0];
    }
    unsigned prefill_slot_piece(unsigned lane, std::span<const unsigned> tokens, bool first, bool final) {
        if (first) states.at(lane) = {};
        unsigned pick = 0U;
        for (const auto id : tokens) pick = append(lane, id, 2U);
        if (final) scores.push_back({static_cast<float>(pick), -0.0F, static_cast<float>(prompt_scope_rows), 2.0F});
        return pick;
    }
    unsigned prefill_slot_first(unsigned lane, std::span<const unsigned> tokens, bool first) {
        scores.clear();
        return prefill_slot_piece(lane, tokens, first, true);
    }
    void prefill_group_chunks(std::span<const strix::serve::CohortPrompt> chunks, std::span<unsigned> top) {
        ++prompt_groups;
        scores.clear();
        unsigned row = 0U;
        for (const auto& member : chunks) {
            const auto pick = prefill_slot_piece(member.lane, member.tokens, member.first, member.final);
            if (member.final) top[row++] = pick;
        }
    }
    void decode_slots(std::span<const unsigned> slots, std::span<const unsigned> tokens, std::span<unsigned> top) {
        scores.clear();
        for (std::size_t row = 0; row < slots.size(); ++row) {
            top[row] = append(slots[row], tokens[row], 1U);
            scores.push_back({static_cast<float>(top[row]), 0.0F, 0.0F, 1.0F});
        }
    }
    void read_slot_logits(unsigned row, std::span<float> out) const { std::ranges::copy(scores.at(row), out.begin()); }
};

void test_phase_programs() {
    using strix::serve::CohortPrompt;
    enum class Path { solo, mixed, packed };
    const auto run = [](Path path) {
        auto decoder = std::make_unique<PhaseProgramDecoder>();
        auto& engine = *decoder;
        engine.co_forward = path == Path::mixed;
        FixedKvCohort<PhaseProgramDecoder> cohort(std::move(decoder), 128U, 4U, 4U,
            [](auto& resident, const auto& scope, bool) {
                resident.prompt_scope_rows = scope.prompt_rows;
                resident.scores.clear();
            });
        std::array<unsigned, 32> a{}, b{};
        a.fill(5U);
        b.fill(7U);
        const unsigned short_prompt[] = {13U, 17U};
        const unsigned anchor[] = {101U, 102U}, initial_pending[] = {103U};
        cohort.prefill(0U, anchor, true);
        const CohortGroup groups[] = {{0U, 1U, true}};
        const unsigned keep[] = {1U};
        unsigned top[1] = {};
        std::vector<std::uint32_t> bytes;
        const auto copy = [&](unsigned lane, unsigned pick) {
            bytes.push_back(pick);
            for (const auto v : cohort.read_final_logits(lane)) bytes.push_back(std::bit_cast<std::uint32_t>(v));
        };
        for (const bool first : {true, false}) {
            const CohortPrompt prompts[] = {
                {2U, b, first, 80U, !first, 64U, true},
                {1U, a, first, 80U, !first, 64U, true},
                {3U, short_prompt, true, 80U, true, 2U, true}};
            const auto work = first ? std::span(prompts).first(2U) : std::span<const CohortPrompt>(prompts);
            const unsigned pending[] = {first ? initial_pending[0] : top[0]};
            if (path == Path::mixed) {
                cohort.verify_with_prompts(work, groups, pending, top);
                for (const auto& member : work)
                    if (member.final) copy(member.lane, cohort.prefill_top(member.lane));
                check(cohort.verify_work().physical_rows == (first ? 65U : 67U), "both phase widths are counted");
            } else {
                std::size_t packed = 0U;
                if (path == Path::packed) {
                    if (first) {
                        auto mismatched = std::array{work[0], work[1]};
                        mismatched[1].positions = 101U;
                        check(cohort.packable_prompt_prefix(mismatched) == 1U,
                              "members of a packed pass must use the same scoped prompt route");
                    }
                    packed = cohort.packable_prompt_prefix(work);
                    check(packed == 2U, "tight pieces stay outside the packed prefill pass");
                    cohort.prefill_packed_prompts(work.first(packed));
                    check(cohort.verify_work().passes == 1U && cohort.verify_work().physical_rows == 64U,
                          "two prompt chunks use one physical prefill pass");
                    for (const auto& member : work.first(packed))
                        if (member.final) copy(member.lane, cohort.prefill_top(member.lane));
                }
                for (const auto& member : work.subspan(packed)) {
                    cohort.prefill_request(member.lane, member.tokens, member.first,
                        {member.prompt_rows, member.positions, member.final});
                    if (member.final) copy(member.lane, cohort.prefill_top(member.lane));
                }
                cohort.verify(groups, pending, top);
            }
            copy(0U, top[0]);
            cohort.commit(keep);
        }
        check(engine.prompt_groups == (path == Path::solo ? 0U : 2U), "only compatible long chunks share prompt work");
        return std::pair{engine.states, bytes};
    };
    const auto solo = run(Path::solo);
    check(solo == run(Path::mixed) && solo == run(Path::packed),
          "mixed, packed and solo phase programs preserve per-lane logits, picks, KV and history");
}

void test_co_forward() {
    auto decoder = std::make_unique<CoForwardDecoder>();
    auto& engine = *decoder;
    FixedKvCohort<CoForwardDecoder> cohort(std::move(decoder), 64U, 3U, 3U, {}, 6U);  // a round holds two ragged verify windows
    const std::uint32_t chunk[] = {7U, 8U, 9U}, pending[] = {10U};
    const strix::serve::CohortPrompt prompts[] = {{2U, chunk, true, 0U, false}, {0U, chunk, true}};
    const CohortGroup groups[] = {{1U, 1U}};
    std::uint32_t top[1] = {};
    cohort.verify_with_prompts(prompts, groups, pending, top);
    check(engine.calls == 1U && cohort.verify_work().physical_rows == 7U && top[0] == 10U,
          "the fixed cohort uses one wider native forward");
    check(cohort.prefill_top(0U) == 9U && cohort.read_final_logits(0U)[1] == 0.0F &&
          cohort.read_final_logits(1U)[1] == 1.0F && throws([&] { (void)cohort.prefill_top(2U); }),
          "only final prompts have picks and prompt/decode logits stay in lane order");
    const std::uint32_t discard[] = {0U};
    cohort.release(0U);
    cohort.commit_or_abort(discard);
    check(throws([&] { (void)cohort.read_final_logits(1U); }), "the decode score window closes with commit");

    engine.fail = true;
    check(throws([&] { cohort.verify_with_prompts(prompts, groups, pending, top); }) &&
          throws([&] { cohort.commit_or_abort(discard); }), "a failed native pass leaves no pending commit");
    engine.fail = false;
    cohort.verify_with_prompts(prompts, {}, {}, {});
    check(cohort.prefill_top(0U) == 9U && throws([&] { cohort.commit({}); }),
          "a prompt-only forward exposes its scores without opening a decode window");

    engine.decode_first = true;
    const std::uint32_t window[] = {11U, 12U, 19U, 20U, 21U};
    const CohortGroup draft[] = {{1U, 2U, true}, {2U, 3U, true}};
    std::uint32_t verify_top[5] = {};
    cohort.verify_with_prompts(std::span(prompts).last(1U), draft, window, verify_top);
    check(engine.order == std::vector<std::uint32_t>({1U, 2U, 0U}) && engine.staged == 2U &&
          std::ranges::equal(verify_top, window) && cohort.verify_work().physical_rows == 8U,
          "verify rows precede the prompt chunk in one resident pass");
    check(cohort.read_final_logits(0U)[0] == 5.0F && cohort.read_final_logits(1U)[0] == 1.0F &&
          cohort.read_final_logits(2U)[0] == 4.0F, "decode-first offsets preserve terminal prompt and verify logits");
    strix::serve::CohortSampleWindow samples[] = {
        {2U, nullptr, 5U, std::span(window).last(2U), {}, {}},
        {1U, nullptr, 5U, std::span(window).subspan(1U, 1U), {}, {}}};
    cohort.sample_windows(samples);
    check(samples[0].result.keep == 1U && samples[0].result.last.token == 2U &&
          samples[1].result.keep == 1U && samples[1].result.last.token == 1U,
          "co-forward sampled windows map ragged offsets independent of request order");
    const std::uint32_t keep[] = {1U, 2U};
    cohort.commit(keep);
    check(engine.kept == std::vector<std::uint32_t>({1U, 2U}) && engine.staged == 0U,
          "co-forward commits partial verify windows independently of its prompt");
    cohort.verify_with_prompts(std::span(prompts).last(1U), draft, window, verify_top);
    cohort.discard_verify();
    check(engine.kept == std::vector<std::uint32_t>({0U, 0U}) && engine.staged == 0U,
          "discard rolls back only the staged verify windows");
}

void test_geometry() {
    check(throws([] { FixedKvCohort<GreedyDecoder>(nullptr, 64U, 4U, 2U); }), "null decoder refused");
    check(throws([] { FixedKvCohort<GreedyDecoder>(std::make_unique<GreedyDecoder>(), 0U, 4U, 2U); }),
          "zero context refused");
    check(throws([] { FixedKvCohort<GreedyDecoder>(std::make_unique<GreedyDecoder>(), 64U, 4U, 0U); }),
          "zero lanes refused");
    check(throws([] { FixedKvCohort<GreedyDecoder>(std::make_unique<GreedyDecoder>(), 64U, 2U, 3U); }),
          "lanes above rows refused");
    auto decoder = std::make_unique<GreedyDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<GreedyDecoder> cohort(std::move(decoder), 64U, 4U, 3U);
    check(raw->allocated == 3U, "slots allocated once for every lane");
    check(cohort.lanes() == 3U && cohort.rows_per_forward() == 4U && cohort.max_positions() == 64U,
          "geometry reported");
}

// Lazy lanes: the startup calibration backed lanes and bound their drafter contexts; settling returns both.
struct LazyEvictDecoder : GreedyDecoder {
    std::vector<bool> backed;
    unsigned discards = 0U, evicts = 0U;
    bool staged = false;
    void discard_decode_advance() { ++discards; }
    [[nodiscard]] bool startup_slot_evictable(unsigned slot) const {
        return !staged && slot != 0U && slot < backed.size() && backed[slot];
    }
    unsigned evict_startup_slots() {
        ++evicts;
        if (staged) return 0U;
        unsigned evicted = 0U;
        for (std::size_t slot = 1U; slot < backed.size(); ++slot)
            if (backed[slot]) {
                backed[slot] = false;
                ++evicted;
            }
        return evicted;
    }
};

struct ReleaseRecordingBinding : strix::serve::FixedKvLaneBinding {
    std::vector<std::uint32_t> released;
    strix::spec::ChainDrafter* chain_drafter(std::uint32_t, std::uint32_t, std::uint64_t) override { return nullptr; }
    [[nodiscard]] bool ready(std::uint32_t) const override { return false; }
    void release_round_draft_lane(std::uint32_t lane) override { released.push_back(lane); }
};

void test_settle_releases_startup_drafter_lanes() {
    auto decoder = std::make_unique<LazyEvictDecoder>();
    auto* raw = decoder.get();
    raw->backed = {true, true, false, true};
    FixedKvCohort<LazyEvictDecoder> cohort(std::move(decoder), 64U, 4U, 4U);
    auto binding = std::make_unique<ReleaseRecordingBinding>();
    auto* lanes = binding.get();
    cohort.bind_lanes(std::move(binding));
    check(cohort.settle_startup_lanes() == 2U && raw->evicts == 1U, "startup lanes evicted once");
    check(lanes->released == std::vector<std::uint32_t>{1U, 3U}, "drafter contexts of the evicted lanes released");
    check(raw->discards != 0U, "the lookahead is discarded before the drafter lanes are released");
    lanes->released.clear();
    check(cohort.settle_startup_lanes() == 0U && lanes->released.empty(), "nothing grown: nothing released");
    raw->backed = {true, true, true, true};
    raw->staged = true;
    check(cohort.settle_startup_lanes() == 0U && lanes->released.empty(),
          "a staged window keeps lanes and drafter contexts together");
}

struct SharedScratchDecoder : GreedyDecoder {
    std::array<std::uint32_t, 3> state{};
    std::array<std::uint32_t, 2> scratch{};
    bool ready = true, fail = false, emits_first = false;
    unsigned starts = 0, polls = 0;

    [[nodiscard]] bool prefill_emits_first() const { return emits_first; }
    [[nodiscard]] std::size_t prefill_scratch_capacity() const { return scratch.size(); }
    [[nodiscard]] std::size_t prefill_scratch_rows(std::size_t tokens) const { return tokens; }
    [[nodiscard]] bool prefill_scratch_ready() {
        ++polls;
        return ready;
    }
    void prefill_slot(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
        ++starts;
        if (!ready) throw std::logic_error("scratch overwritten before its fence");
        if (tokens.empty() || tokens.size() > scratch.size()) throw std::logic_error("invalid fake scratch extent");
        std::ranges::copy(tokens, scratch.begin());
        if (fail) {
            ready = false;
            throw std::runtime_error("prefill failed after submission");
        }
        state.at(lane) = (first ? 0U : state.at(lane)) + scratch[tokens.size() - 1U];
    }
    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
        prefill_slot(lane, tokens, first);
        return state.at(lane);
    }
    std::uint32_t prefill_slot_piece(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first, bool final) {
        const auto top = prefill_slot_first(lane, tokens, first);
        return final ? top : 0U;
    }
    [[nodiscard]] strix::serve::PrefillGroupCapacity prefill_group_capacity() const {
        return {3U, 6U, 2U};
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t) const { return 0U; }
    void prefill_group_first(std::span<const std::uint32_t> lanes,
                             std::span<const std::span<const std::uint32_t>> prompts,
                             std::span<std::uint32_t> tops) {
        for (std::size_t i = 0; i < lanes.size(); ++i) tops[i] = prefill_slot_first(lanes[i], prompts[i], true);
    }
};

void test_shared_prefill_arena() {
    auto decoder = std::make_unique<SharedScratchDecoder>();
    auto& engine = *decoder;
    unsigned policies = 0;
    FixedKvCohort<SharedScratchDecoder> cohort(std::move(decoder), 64U, 3U, 3U,
        [&policies](auto&, const auto&, bool) { ++policies; });
    const std::uint32_t a[] = {7U, 8U}, b[] = {9U}, oversize[] = {1U, 2U, 3U};
    cohort.prefill(0U, a, true);
    cohort.prefill(1U, b, true);
    check(engine.state == std::array<std::uint32_t, 3>{8U, 9U, 0U} && engine.polls == 0U,
          "success reuses one scratch without another fence check and preserves each lane's state");

    engine.fail = true;
    check(throws([&] { cohort.prefill(0U, a, false); }), "failed prefill may leave a submission in flight");
    check(throws([&] { cohort.prefill(1U, oversize, true); }) && engine.polls == 0U && policies == 3U,
          "over-capacity reservation does not touch the fence, policy or scratch");
    check(!throws([&] { cohort.release(1U); }) && engine.polls == 0U, "unrelated lane can retire immediately");
    check(throws([&] { cohort.release(0U); }), "in-flight borrower cannot retire");
    check(throws([&] { cohort.prefill(1U, b, true); }) && engine.starts == 3U,
          "another lane cannot overwrite scratch before completion");
    const CohortGroup group[] = {{1U, 1U}};
    std::uint32_t top[1] = {};
    check(throws([&] { cohort.verify(group, b, top); }) && engine.last_slots.empty(),
          "decode sharing the storage also observes the fence");
    engine.ready = true;
    engine.fail = false;
    cohort.release(0U);
    cohort.prefill(0U, b, true);
    check(engine.state == std::array<std::uint32_t, 3>{9U, 9U, 0U} && policies == 4U,
          "completed fence allows slot retirement and reuse without changing another lane");
}

void test_prefill_arena_fence_error() {
    bool fence_error = true;
    strix::session::PrefillArena arena(2U, 2U, [&fence_error] {
        if (fence_error) throw std::runtime_error("fake fence error");
        return true;
    });
    const std::uint32_t a[] = {0U}, b[] = {1U};
    {
        auto lease = arena.try_acquire(a, 2U);
        auto borrower = std::move(lease);
        check(borrower.has_value() && !arena.try_acquire(b, 1U) && !arena.can_retire(0U),
              "moving a live lease keeps its arena and lane reserved");
    }
    check(throws([&] { (void)arena.try_acquire(b, 1U); }) && throws([&] { (void)arena.can_retire(0U); }),
          "a throwing fence leaves the reservation and its lane pinned");
    fence_error = false;
    check(arena.can_retire(0U) && arena.try_acquire(b, 1U), "retry reclaims the arena after the fence completes");
}

void test_group_prefill_arena() {
    auto decoder = std::make_unique<SharedScratchDecoder>();
    auto& engine = *decoder;
    engine.emits_first = true;
    FixedKvCohort<SharedScratchDecoder> cohort(std::move(decoder), 64U, 3U, 3U);
    const std::uint32_t a[] = {7U, 8U}, b[] = {9U};
    strix::serve::CohortPrefillScope scope{3U};
    scope.final = false;
    cohort.prefill_request(0U, a, true, scope);
    cohort.prefill(0U, b, false);
    check(cohort.prefill_top(0U) == 17U && engine.polls == 0U, "nonfinal piece releases its completed lease");

    const strix::serve::CohortPrompt members[] = {{0U, a, true}, {2U, b, true}};
    engine.fail = true;
    check(throws([&] { cohort.prefill_group(members); }), "group failure leaves its arena fenced");
    check(throws([&] { cohort.release(2U); }) && throws([&] { cohort.release(0U); }) &&
          !throws([&] { cohort.release(1U); }), "fence pins all prompt group members, including undispatched ones");
    engine.ready = true;
    engine.fail = false;
    cohort.release(2U);
    cohort.release(0U);
    cohort.prefill_group(members);
    check(cohort.prefill_top(0U) == 8U && cohort.prefill_top(2U) == 9U,
          "group exceeding one pass reuses scratch and its members keep separate results");
}

void test_greedy_window() {
    auto decoder = std::make_unique<GreedyDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<GreedyDecoder> cohort(std::move(decoder), 64U, 4U, 4U);
    const std::uint32_t prompt[] = {7U, 8U};
    cohort.prefill(2U, prompt, true);
    cohort.prefill(2U, prompt, false);
    check(raw->prefilled == std::vector<std::uint32_t>{5U, 4U}, "prefill forwards lane and first flag");

    // Window order is the group order, not lane order.
    const CohortGroup groups[] = {{3U, 1U}, {0U, 1U}, {2U, 1U}};
    const std::uint32_t tokens[] = {11U, 12U, 13U};
    std::uint32_t top[3] = {};
    cohort.verify(groups, tokens, top);
    check(raw->last_slots == std::vector<std::uint32_t>{3U, 0U, 2U}, "decode slots in group order");
    check(top[0] == 3011U && top[1] == 12U && top[2] == 2013U, "top ids per row");
    check(!cohort.supports_final_logits(), "greedy-only decoder declines final logits");
    const std::uint32_t keep_short[] = {1U, 1U};
    check(throws([&] { cohort.commit(keep_short); }), "keep count != window refused");
    const std::uint32_t keep_zero[] = {1U, 0U, 1U};
    check(throws([&] { cohort.commit(keep_zero); }), "dropping a guaranteed row refused");
    const std::uint32_t keep_ok[] = {1U, 1U, 1U};
    check(!throws([&] { cohort.commit(keep_ok); }), "keep one row per lane accepted");
    check(throws([&] { cohort.commit(keep_ok); }), "a second commit of the same window refused");

    const CohortGroup multi[] = {{1U, 2U}};
    const std::uint32_t two[] = {1U, 2U};
    std::uint32_t top2[2] = {};
    check(throws([&] { cohort.verify(multi, two, top2); }), "multi-row group refused");
}

void test_sampled_logits() {
    auto decoder = std::make_unique<LogitsDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<LogitsDecoder> cohort(std::move(decoder), 64U, 4U, 4U);
    check(cohort.supports_final_logits(), "logits decoder serves sampled lanes");
    const CohortGroup groups[] = {{2U, 1U}, {0U, 1U}};
    const std::uint32_t tokens[] = {1U, 2U};
    std::uint32_t top[2] = {};
    cohort.verify(groups, tokens, top);
    const auto lane0 = cohort.read_final_logits(0U);
    check(lane0.size() == 4U && lane0[0] == 1.0F && lane0[1] == 0.0F, "lane 0 reads its own row (row 1)");
    const auto lane2 = cohort.read_final_logits(2U);
    check(lane2.size() == 4U && lane2[0] == 0.0F && lane2[1] == 2.0F, "lane 2 reads its own row (row 0)");
    check(throws([&] { (void)cohort.read_final_logits(3U); }), "lane outside the window refused");
    // a released lane's row is withdrawn; the other rows stay readable and the window still commits whole
    cohort.release(2U);
    check(throws([&] { (void)cohort.read_final_logits(2U); }), "released lane's row refused");
    check(cohort.read_final_logits(0U)[1] == 0.0F, "other lane still reads its row after a release");
    const std::uint32_t keep[] = {1U, 1U};
    check(!throws([&] { cohort.commit(keep); }), "window with a released row commits whole");
    check(throws([&] { (void)cohort.read_final_logits(0U); }), "no row readable after commit");
    raw->supported = false;
    check(!cohort.supports_final_logits(), "decoder may decline at run time");
}

// Decoder that takes the window's score-read requirement (CohortGroup::reads_scores of any lane).
struct ScoreReadDecoder : LogitsDecoder {
    std::vector<int> reads;  // per decode_slots call: 1 = some lane reads its final scores
    void decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top, bool reads_scores) {
        reads.push_back(reads_scores ? 1 : 0);
        LogitsDecoder::decode_slots(slots, tokens, top);
    }
};

void test_score_reads() {
    auto decoder = std::make_unique<ScoreReadDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<ScoreReadDecoder> cohort(std::move(decoder), 64U, 4U, 4U);
    const std::uint32_t tokens[] = {1U, 2U};
    const std::uint32_t keep[] = {1U, 1U};
    std::uint32_t top[2] = {};
    const CohortGroup greedy[] = {{2U, 1U, false}, {0U, 1U, false}};
    cohort.verify(greedy, tokens, top);
    cohort.commit(keep);
    const CohortGroup mixed[] = {{2U, 1U, false}, {0U, 1U, true}};
    cohort.verify(mixed, tokens, top);
    check(cohort.read_final_logits(0U)[1] == 0.0F, "the sampled lane reads its row");
    cohort.commit(keep);
    check(raw->reads == std::vector<int>{0, 1}, "decode_slots learns whether any lane of the window reads scores");
    check(top[0] == 2001U && top[1] == 2U, "the score-read form returns the same picks");
}

// A score-aware decoder that withholds the scores of a window passed as unread (its reads return NaN), as a pick-only
// form would: a caller that names no requirement ({lane, rows}) must still read exact scores.
struct WithholdingDecoder : LogitsDecoder {
    bool withheld = false;
    void decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top, bool reads_scores) {
        withheld = !reads_scores;
        LogitsDecoder::decode_slots(slots, tokens, top);
    }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        LogitsDecoder::read_slot_logits(row, out);
        if (withheld) std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
    }
};

void test_unannotated_groups_read() {
    auto decoder = std::make_unique<WithholdingDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<WithholdingDecoder> cohort(std::move(decoder), 64U, 4U, 4U);
    const std::uint32_t tokens[] = {1U, 2U};
    const std::uint32_t keep[] = {1U, 1U};
    std::uint32_t top[2] = {};
    const CohortGroup legacy[] = {{2U, 1U}, {0U, 1U}};
    cohort.verify(legacy, tokens, top);
    check(!raw->withheld, "a group that names no requirement is read (default reads_scores)");
    const auto lane0 = cohort.read_final_logits(0U);
    check(!std::isnan(lane0[0]) && lane0[0] == 1.0F && lane0[1] == 0.0F, "the unannotated caller reads exact scores");
    cohort.commit(keep);
    const CohortGroup none[] = {{2U, 1U, false}, {0U, 1U, false}};
    cohort.verify(none, tokens, top);
    check(raw->withheld, "only an explicit no-consumer window may take the pick form");
    cohort.commit(keep);
}

// Emits-first decoder: each prefill call returns id 7000 + 10 * lane + rows; its final scores are row 0 of the window
// (LogitsDecoder: {0, lane, 0, lane}).
struct EmitsDecoder : LogitsDecoder {
    std::vector<std::uint32_t> first_rows;
    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
        prefilled.push_back(lane * 2U + (first ? 1U : 0U));
        first_rows.push_back(static_cast<std::uint32_t>(tokens.size()));
        last_slots.assign(1U, lane);
        return 7000U + 10U * lane + static_cast<std::uint32_t>(tokens.size());
    }
};
// Emits-first without final logits: greedy ids only.
struct EmitsGreedyDecoder : GreedyDecoder {
    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool) {
        return 7000U + 10U * lane + static_cast<std::uint32_t>(tokens.size());
    }
};

// The lane reads its whole prompt by prefill; the first id and the final scores are the prefill call's own and are
// valid until the next backend call. A decoder without the hook keeps the decode-row contract.
void test_prefill_emits_first() {
    FixedKvCohort<GreedyDecoder> plain(std::make_unique<GreedyDecoder>(), 64U, 4U, 2U);
    check(!plain.prefill_emits_first(), "decoder without prefill_slot_first keeps the decode-row first id");
    check(throws([&] { (void)plain.prefill_top(0U); }), "plain cohort has no prefill_top");

    auto decoder = std::make_unique<EmitsDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<EmitsDecoder> cohort(std::move(decoder), 64U, 4U, 4U);
    check(cohort.prefill_emits_first(), "decoder with prefill_slot_first emits the first id");
    const std::uint32_t prompt[] = {5U, 6U, 7U};
    cohort.prefill(1U, prompt, true);
    check(raw->prefilled.size() == 1U && raw->prefilled[0] == 3U && raw->first_rows.size() == 1U &&
              raw->first_rows[0] == 3U,
          "whole prompt reaches prefill_slot_first with first = true");
    check(cohort.prefill_top(1U) == 7013U, "first id = the prefill's own");
    const auto scores = cohort.read_final_logits(1U);
    check(scores.size() == 4U && scores[0] == 0.0F && scores[1] == 1.0F, "final logits = the prefill's row 0");
    check(throws([&] { (void)cohort.prefill_top(2U); }), "first id of a lane not just prefilled refused");
    const std::uint32_t keep_one[] = {1U};
    check(throws([&] { cohort.commit(keep_one); }), "commit right after a prefill refused (no verify pending)");

    // release withdraws the first id and the score row; the reused lane then serves only its new prefill
    cohort.release(1U);
    check(throws([&] { (void)cohort.prefill_top(1U); }), "released lane's first id refused");
    check(throws([&] { (void)cohort.read_final_logits(1U); }), "released lane's final logits refused");
    cohort.prefill(1U, std::span<const std::uint32_t>(prompt).first(1), true);
    check(cohort.prefill_top(1U) == 7011U, "reused lane serves its new prefill's first id");

    // a decode window invalidates the prefill's first id; a later prefill invalidates the window rows
    const CohortGroup groups[] = {{2U, 1U}, {1U, 1U}};
    const std::uint32_t tokens[] = {4U, 4U};
    std::uint32_t top[2] = {};
    cohort.verify(groups, tokens, top);
    check(throws([&] { (void)cohort.prefill_top(1U); }), "first id not readable after a decode window");
    const auto window = cohort.read_final_logits(1U);
    check(window.size() == 4U && window[0] == 1.0F && window[1] == 1.0F, "window row read after the decode window");
    cohort.prefill(3U, std::span<const std::uint32_t>(prompt).first(2), true);
    check(throws([&] { (void)cohort.read_final_logits(1U); }), "window rows not readable after a prefill call");
    check(cohort.prefill_top(3U) == 7032U, "second lane's own first id");

    FixedKvCohort<EmitsGreedyDecoder> greedy(std::make_unique<EmitsGreedyDecoder>(), 64U, 4U, 2U);
    greedy.prefill(0U, prompt, true);
    check(greedy.prefill_emits_first() && greedy.prefill_top(0U) == 7003U && !greedy.supports_final_logits(),
          "greedy-only emits-first decoder");
}

// A decoder with both prefill calls declares its serving identity at run time: the incumbent prefill_slot route
// (first id from the decode row) or the emits-first route; the cohort serves that one only.
struct SelectDecoder : EmitsDecoder {
    bool emits = false;
    [[nodiscard]] bool prefill_emits_first() const { return emits; }
};
void test_prefill_route_selected() {
    const std::uint32_t prompt[] = {5U, 6U, 7U};
    for (const bool emits : {false, true}) {
        auto decoder = std::make_unique<SelectDecoder>();
        decoder->emits = emits;
        auto* raw = decoder.get();
        FixedKvCohort<SelectDecoder> cohort(std::move(decoder), 64U, 4U, 2U);
        cohort.prefill(1U, prompt, true);
        check(cohort.prefill_emits_first() == emits, "selected route: the decoder's identity is the cohort's");
        check(raw->prefilled.size() == 1U && raw->prefilled[0] == 3U && raw->first_rows.size() == (emits ? 1U : 0U),
              "selected route: the prompt reaches the selected prefill call only");
        if (emits) check(cohort.prefill_top(1U) == 7013U, "selected emits-first route: the prefill's own first id");
        else check(throws([&] { (void)cohort.prefill_top(1U); }), "selected incumbent route: no prefill first id");
    }
}

// A decoder that also groups whole prompts (prefill_group_first, prefill_group_capacity, prefill_route_class): the
// cohort forwards its capacity and route class, runs the members as ONE decoder call, serves each member's first id and
// final scores row (its position among the members) until the next backend call or its release.
struct GroupDecoder : EmitsDecoder {
    unsigned group_calls = 0;
    std::vector<std::uint32_t> group_slots;
    [[nodiscard]] strix::serve::PrefillGroupCapacity prefill_group_capacity() const {
        strix::serve::PrefillGroupCapacity capacity;
        capacity.members = 16U;
        capacity.passes = 3U;
        capacity.rejected_class_mask = 1U;
        return capacity;
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const { return rows <= 16U ? 1U : 0U; }
    void prefill_group_first(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                             std::span<std::uint32_t> firsts) {
        ++group_calls;
        group_slots.assign(slots.begin(), slots.end());
        last_slots.assign(slots.begin(), slots.end());  // score row r = member r
        for (std::size_t m = 0; m < slots.size(); ++m) {
            prefilled.push_back(slots[m] * 2U + 1U);
            firsts[m] = 9000U + 10U * slots[m] + static_cast<std::uint32_t>(prompts[m].size());
        }
    }
};

void test_prompt_group() {
    // a decoder without the group hooks: no grouping (members 1), the default solo loop
    {
        FixedKvCohort<EmitsDecoder> plain(std::make_unique<EmitsDecoder>(), 64U, 8U, 8U);
        check(plain.prompt_group_capacity().members == 1U && plain.prompt_group_capacity().passes == 1U &&
                  plain.prompt_route_class(40U) == 0U,
              "no group hooks: capacity members 1, one pass, route class 0");
        const std::uint32_t a[] = {1U, 2U, 3U}, b[] = {4U, 5U};
        const strix::serve::CohortPrompt members[] = {{0U, a, true}, {1U, b, true}};
        plain.prefill_group(members);
        check(plain.prefill_top(1U) == 7012U && throws([&] { (void)plain.prefill_top(0U); }),
              "no group hooks: the solo loop leaves the last member's first id");
    }
    auto decoder = std::make_unique<GroupDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<GroupDecoder> cohort(std::move(decoder), 64U, 8U, 4U);
    const auto capacity = cohort.prompt_group_capacity();
    check(capacity.members == 4U && capacity.passes == 3U && capacity.rejected_class_mask == 1U,
          "group capacity: the decoder's, members clamped to the lanes");
    check(cohort.prompt_route_class(10U) == 1U && cohort.prompt_route_class(40U) == 0U, "group route class: the decoder's");
    std::vector<std::uint32_t> p0(40U, 1U), p1(21U, 2U), p2(30U, 3U);
    const strix::serve::CohortPrompt members[] = {{2U, p0, true}, {0U, p1, true}, {3U, p2, true}};
    cohort.prefill_group(members);
    check(raw->group_calls == 1U && raw->group_slots == std::vector<std::uint32_t>({2U, 0U, 3U}),
          "the members reach the decoder as ONE call, in order");
    check(cohort.prefill_top(2U) == 9060U && cohort.prefill_top(0U) == 9021U && cohort.prefill_top(3U) == 9060U,
          "each member's first id");
    check(cohort.prefill_top(3U) == 9060U && throws([&] { (void)cohort.prefill_top(1U); }),
          "a lane outside the group has no first id");
    const auto scores = cohort.read_final_logits(0U);
    check(scores.size() == 4U && scores[0] == 1.0F && scores[1] == 0.0F, "member scores = its row among the members");
    const auto last = cohort.read_final_logits(3U);
    check(last[0] == 2.0F && last[1] == 3.0F, "the third member reads score row 2");
    cohort.release(0U);
    check(throws([&] { (void)cohort.prefill_top(0U); }) && cohort.prefill_top(2U) == 9060U,
          "release withdraws one member only");
    const strix::serve::CohortPrompt restart[] = {{2U, p0, false}, {3U, p2, true}};
    check(throws([&] { cohort.prefill_group(restart); }), "a member that does not start its prompt is refused");
    cohort.prefill_group(members);
    const CohortGroup groups[] = {{2U, 1U}};
    const std::uint32_t tokens[] = {4U};
    std::uint32_t top[1] = {};
    cohort.verify(groups, tokens, top);
    check(throws([&] { (void)cohort.prefill_top(2U); }), "a decode window withdraws the group's first ids");
    cohort.prefill_group(members);
    cohort.prefill(1U, std::span<const std::uint32_t>(p1), true);
    check(throws([&] { (void)cohort.prefill_top(2U); }) && cohort.prefill_top(1U) == 7031U,
          "a solo prefill withdraws the group's first ids");
}

// A decoder with per-slot verify windows over a deterministic model: the greedy id after a row is a function of the
// slot's committed history and the row's token (so drafting cannot change ids unless a window commits a row the model
// did not pick). It records every window and refuses a second staged window (one checkpoint workspace).
struct WindowDecoder : GreedyDecoder {
    std::vector<std::vector<std::uint32_t>> history;
    std::vector<std::uint32_t> staged;  // per slot: staged rows, 0 = none
    std::uint32_t windows = 0, window_rows = 0, discarded = 0, max_live_with_window = 0;
    std::uint32_t live_slots = 0;
    std::vector<std::vector<std::uint32_t>> stage_tokens;
    static std::uint32_t model(const std::vector<std::uint32_t>& h) {
        // a period-6 cycle broken by the history length every 17 rows: n-gram drafts hit, some miss
        const auto n = static_cast<std::uint32_t>(h.size());
        const std::uint32_t last = h.empty() ? 0U : h.back();
        return n % 17U == 0U ? (last * 7U + 3U) % 41U : (last + 5U) % 41U % 6U + 30U;
    }
    void allocate_slots(std::uint32_t lanes) {
        GreedyDecoder::allocate_slots(lanes);
        history.assign(lanes, {});
        staged.assign(lanes, 0U);
        stage_tokens.assign(lanes, {});
    }
    void prefill_slot(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
        if (staged.at(lane) != 0U) throw std::logic_error("prefill over a staged window");
        if (first) history[lane].clear();
        history[lane].insert(history[lane].end(), tokens.begin(), tokens.end());
    }
    bool fail_decode = false;  // the one-row pass throws (a device fault after the window was staged)
    void decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        if (fail_decode) throw std::runtime_error("one-row pass failed");
        last_slots.assign(slots.begin(), slots.end());
        for (std::size_t row = 0; row < slots.size(); ++row) {
            if (staged.at(slots[row]) != 0U) throw std::logic_error("one-row decode over a staged window");
            history[slots[row]].push_back(tokens[row]);
            top[row] = model(history[slots[row]]);
        }
    }
    [[nodiscard]] std::uint32_t max_slot_window() const { return 4U; }
    void stage_slot_window(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
        if (std::ranges::any_of(staged, [](std::uint32_t r) { return r != 0U; }))
            throw std::logic_error("two staged windows");
        if (tokens.size() < 2U || tokens.size() > max_slot_window() || top.size() != tokens.size())
            throw std::logic_error("bad window");
        auto h = history.at(slot);
        for (std::size_t row = 0; row < tokens.size(); ++row) {
            h.push_back(tokens[row]);
            top[row] = model(h);
        }
        staged[slot] = static_cast<std::uint32_t>(tokens.size());
        stage_tokens[slot].assign(tokens.begin(), tokens.end());
        ++windows;
        window_rows += staged[slot];
        max_live_with_window = std::max(max_live_with_window, live_slots);
    }
    void commit_slot_window(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint32_t keep) {
        if (staged.at(slot) == 0U || keep > staged[slot] || tokens.size() != staged[slot] ||
            !std::ranges::equal(tokens, stage_tokens[slot]))
            throw std::logic_error("bad window commit");
        if (keep == 0U) ++discarded;
        history[slot].insert(history[slot].end(), tokens.begin(), tokens.begin() + keep);
        staged[slot] = 0U;
    }
};

// A window decoder whose window shares its checkpoint with the one-row appends: windows run alone.
struct AloneWindowDecoder : WindowDecoder {
    [[nodiscard]] bool slot_window_alone() const { return true; }
};

void test_window_prewarm_budget() {
    struct Decoder : GreedyDecoder {
        std::vector<bool> attempts;
        std::uint64_t expanded_bytes = 0U, primary_bytes = 0U, resident_bytes = 0U;
        bool enabled = true;
        [[nodiscard]] bool window_programs() const { return enabled; }
        [[nodiscard]] bool multi_slot_window_programs() const { return true; }
        [[nodiscard]] std::uint64_t window_program_bytes() const { return resident_bytes; }
        void set_window_programs(bool on) {
            enabled = on;
            if (!on) resident_bytes = 0U;
        }
        unsigned prewarm_window_programs(bool allow_fallback, bool extra_slots) {
            check(allow_fallback && enabled && resident_bytes == 0U, "window warmup must start with an empty cache");
            attempts.push_back(extra_slots);
            resident_bytes = extra_slots ? expanded_bytes : primary_bytes;
            return extra_slots ? 8U : 4U;
        }
    };
    struct Memory { std::uint64_t free, total; };
    constexpr std::uint64_t admission_free = 550U;
    constexpr std::uint64_t ready_free = 150U;
    const auto test = [&](std::uint64_t expanded_bytes, std::uint64_t primary_bytes,
                          unsigned captures, std::uint64_t retained_bytes, std::vector<bool> attempts) {
        auto decoder = std::make_unique<Decoder>();
        auto* raw = decoder.get();
        raw->expanded_bytes = expanded_bytes;
        raw->primary_bytes = primary_bytes;
        FixedKvCohort<Decoder> cohort(std::move(decoder), 64U, 4U, 4U);
        Memory memory{ready_free, 1000U};
        const auto result = cohort.prepare_window_programs({0U, 0U, 4U}, Memory{admission_free, 1000U}, {100U, 0U}, memory, [&] {
            return Memory{ready_free - raw->resident_bytes, memory.total};
        });
        check(result.captures == captures && (result.decline == nullptr) == (captures != 0U),
              "window warmup retained the wrong budgeted set");
        check(raw->attempts == attempts && raw->resident_bytes == retained_bytes &&
              memory.free == ready_free - retained_bytes && cohort.lanes() == 4U,
              "window warmup retry failed to release memory or preserve capacity");
    };
    test(50U, 20U, 8U, 50U, {true});
    test(120U, 20U, 4U, 20U, {true, false});
    test(120U, 110U, 0U, 0U, {true, false});
}

void test_cohort_prewarm_budget() {
    struct Decoder : GreedyDecoder {
        strix::exec::CohortProgramPolicy policy{.stable_decode_epilogue = true};
        unsigned attempts = 0U;
        std::uint64_t retained = 0U;
        [[nodiscard]] const auto& cohort_programs() const { return policy; }
        strix::exec::CohortProgramPreparation prewarm_cohort_programs(
            unsigned lanes, const std::function<bool(std::uint64_t)>& fits) {
            check(lanes == 4U, "warm capture ran before slot admission");
            ++attempts;
            check(fits(0U) && fits(49U) && !fits(51U), "warm capture did not charge existing verify graphs");
            retained = 49U;
            return {.buckets = {1U, 2U}, .count = 2U, .bytes = retained, .ms = 0.1,
                    .decline = "resident slot or prefix capacity"};
        }
    };
    struct Memory { std::uint64_t free, total; };
    auto decoder = std::make_unique<Decoder>();
    auto* raw = decoder.get();
    FixedKvCohort<Decoder> cohort(std::move(decoder), 64U, 4U, 4U);
    Memory memory{100U, 1000U};
    const auto read_memory = [&] { return Memory{100U - raw->retained, 1000U}; };
    cohort.prepare_cohort_programs({0U, 0U, 4U}, 556U, {100U, 0U}, 50U, memory, read_memory);
    check(raw->attempts == 1U && memory.free == 51U && cohort.lanes() == 4U, "cohort warm budget shrank the slots");
    raw->policy.stable_decode_epilogue = false;
    cohort.prepare_cohort_programs({0U, 0U, 4U}, 556U, {100U, 0U}, 50U, memory, read_memory);
    check(raw->attempts == 1U, "incumbent decoder tried to warm the opt-in programs");
}

// STRIX_SERVE_WIDE_MIXED_GRAPHS prewarm: the mixed warm is charged after the cohort bytes, runs on every slot, and
// extends the cohort receipt only when the decoder engages it (nullopt = flag off = incumbent receipt).
void test_mixed_prewarm_receipt() {
    struct Mixed {
        std::vector<std::uint32_t> buckets;
        unsigned captures = 0U;
        double ms = 0.0;
        const char* reason = "none";
    };
    struct Decoder : GreedyDecoder {
        strix::exec::CohortProgramPolicy policy{.stable_decode_epilogue = true};
        bool engaged = true;
        unsigned mixed_attempts = 0U;
        [[nodiscard]] const auto& cohort_programs() const { return policy; }
        strix::exec::CohortProgramPreparation prewarm_cohort_programs(unsigned, const std::function<bool(std::uint64_t)>&) {
            return {.buckets = {1U, 2U, 4U}, .count = 3U, .bytes = 20U, .ms = 0.1};
        }
        std::optional<Mixed> prewarm_mixed_programs(unsigned lanes, const std::function<bool(std::uint64_t)>& fits) {
            ++mixed_attempts;
            check(lanes == 4U, "mixed warm did not span every slot");
            check(fits(29U) && !fits(31U), "mixed warm was not charged after the cohort and window bytes");
            if (!engaged) return std::nullopt;
            return Mixed{.buckets = {16U, 32U}, .captures = 2U, .ms = 1.5, .reason = "none"};
        }
    };
    struct Memory { std::uint64_t free, total; };
    const auto receipt = [](bool engaged) {
        auto decoder = std::make_unique<Decoder>();
        decoder->engaged = engaged;
        auto* raw = decoder.get();
        FixedKvCohort<Decoder> cohort(std::move(decoder), 64U, 4U, 4U);
        Memory memory{100U, 1000U};
        std::ostringstream err;
        auto* old = std::cerr.rdbuf(err.rdbuf());
        cohort.prepare_cohort_programs({0U, 0U, 4U}, 556U, {100U, 0U}, 50U, memory, [] { return Memory{80U, 1000U}; });
        std::cerr.rdbuf(old);
        check(raw->mixed_attempts == 1U, "mixed warm did not run once after the cohort warm");
        const auto text = err.str();
        const auto line = text.substr(text.find("strix-resident-cohort-prewarm/v1"));
        return line.substr(0U, line.find('\n') + 1U);
    };
    const auto on = receipt(true);
    check(on.ends_with(" mixed_buckets=16,32 mixed_captures=2 mixed_ms=1.5 mixed_reason=none\n"),
          "mixed prewarm receipt fields missing");
    const auto off = receipt(false);
    check(off.find("mixed_") == std::string::npos && off.ends_with("\n"), "flag-off receipt changed");
}

struct ScoredWindowDecoder : WindowDecoder {
    std::vector<std::uint32_t> window_picks;
    [[nodiscard]] bool final_logits_supported() const { return true; }
    [[nodiscard]] std::uint32_t logit_width() const { return 1U; }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        out.front() = static_cast<float>(model(history.at(last_slots.at(row))));
    }
    void read_slot_window_logits(std::uint32_t, std::uint32_t row, std::span<float> out) const {
        out.front() = static_cast<float>(window_picks.at(row));
    }
    void stage_slot_window(std::uint32_t lane, std::span<const std::uint32_t> tokens,
                           std::span<std::uint32_t> top, bool scores = false) {
        WindowDecoder::stage_slot_window(lane, tokens, top);
        check(scores, "classic window retains its score image");
        window_picks.assign(top.begin(), top.end());
    }
    [[nodiscard]] bool samples_windows_in_round() const { return true; }
    void sample_slot_windows(std::span<strix::serve::CohortSampleWindow> requests, bool mixed) {
        check(!mixed && requests.size() == 1U && requests.front().lane == 0U,
              "classic sampler receives only the staged window at offset zero");
        requests.front().result = {1U, {window_picks.front()}};
    }
};

void test_classic_window_and_companion_scores() {
    FixedKvCohort<ScoredWindowDecoder> cohort(std::make_unique<ScoredWindowDecoder>(), 64U, 4U, 2U);
    const std::uint32_t prompt[] = {30U};
    cohort.prefill(0U, prompt, true);
    cohort.prefill(1U, prompt, true);
    const CohortGroup groups[] = {{0U, 1U, true}, {1U, 2U, true}};
    const std::uint32_t tokens[] = {40U, 41U, 42U};
    std::uint32_t top[3] = {};
    cohort.verify(groups, tokens, top);
    strix::serve::CohortSampleWindow samples[] = {
        {0U, nullptr, 1U, {}, {}, {}}, {1U, nullptr, 1U, std::span(tokens).last(1U), {}, {}}
    };
    cohort.sample_windows(samples);
    check(samples[0].result.keep == 0U && cohort.read_final_logits(0U).front() == static_cast<float>(top[0]),
          "classic companion scores stay available to the one-row decision");
    check(samples[1].result.keep == 1U && samples[1].result.last.token == top[1],
          "classic window sampling uses its own score image");
    const std::uint32_t keep[] = {1U, 1U};
    cohort.commit(keep);
}

std::vector<std::uint32_t> solo_ids(const strix::serve::CohortRequest& request) {
    std::vector<std::uint32_t> h(request.prompt.begin(), request.prompt.end());
    std::vector<std::uint32_t> ids;
    while (ids.size() < request.max_tokens) {
        const auto next = WindowDecoder::model(h);
        ids.push_back(next);
        if (std::ranges::find(request.stop, next) != request.stop.end()) break;
        h.push_back(next);
    }
    return ids;
}

struct WindowRun {
    std::vector<std::vector<std::uint32_t>> ids;
    std::uint64_t drafted = 0, accepted = 0;
    std::uint32_t windows = 0, max_live_with_window = 0;
};

WindowRun run_windows(std::uint32_t max_draft, std::vector<std::uint32_t> by_live, bool staggered,
                      std::uint32_t stop = 9999U, std::uint32_t context = 512U) {
    using strix::serve::CohortConfig;
    using strix::serve::CohortDecoder;
    using strix::serve::CohortRequest;
    auto decoder = std::make_unique<WindowDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<WindowDecoder> cohort(std::move(decoder), context, 4U, 4U);
    CohortConfig config;
    config.context_draft = max_draft != 0U;
    config.max_draft = max_draft;
    config.max_draft_by_live = std::move(by_live);
    config.prompt_slice = 16U;
    config.prior = {40.0, 10.0, 1.0, 0.0};
    CohortDecoder scheduler(cohort, config);
    std::vector<CohortRequest> requests;
    for (std::uint32_t i = 0; i < 3U; ++i) {
        CohortRequest r;
        r.id = i + 1U;
        r.prompt = {31U + i, 32U, 33U, 34U, 35U, 30U + i};
        r.max_tokens = context == 512U ? 60U + 10U * i : context - 6U;  // a short context: prompt + ids fill it
        if (stop != 9999U || i == 2U) r.stop = {stop};  // a given stop applies to every request
        requests.push_back(r);
    }
    const auto count_live = [&] { raw->live_slots = scheduler.live(); };
    scheduler.submit(requests[0]);
    if (!staggered) {
        scheduler.submit(requests[1]);
        scheduler.submit(requests[2]);
    }
    // (staggered: keep stepping until the last arrival, even if an early stop left the cohort idle)
    for (int step = 0; step < 400 && (!scheduler.idle() || (staggered && step <= 40)); ++step) {
        count_live();
        scheduler.step();
        // the second and third requests arrive while the first one drafts alone
        if (staggered && step == 12) scheduler.submit(requests[1]);
        if (staggered && step == 40) scheduler.submit(requests[2]);
    }
    WindowRun out;
    auto results = scheduler.take_finished();
    out.ids.resize(requests.size());
    for (const auto& r : results) {
        check(r.error.empty(), "windows: no request error");
        out.ids.at(r.id - 1U) = r.ids;
        out.drafted += r.drafted;
        out.accepted += r.accepted;
    }
    for (const auto& q : requests) check(out.ids.at(q.id - 1U) == solo_ids(q), "windows: ids == the solo run");
    out.windows = raw->windows;
    out.max_live_with_window = raw->max_live_with_window;
    return out;
}

// FixedKvCohort::bind_lanes: an engine's lone-lane pieces answer the cohort's lane hooks (no binding: the defaults).
// The drafter proposes the target's own next ids for the lane it was started on (a perfect drafter where its context
// is complete), then a wrong id on every third proposal, so windows keep part of a draft.
struct OracleDrafter final : strix::spec::ChainDrafter {
    std::vector<std::uint32_t> h;
    std::uint32_t drafts = 0;
    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        auto t = h;
        t.insert(t.end(), prefix.begin(), prefix.end());
        out.clear();
        for (std::uint32_t i = 0; i < k; ++i) {
            const auto next = (drafts + i) % 3U == 2U ? 7U : WindowDecoder::model(t);
            out.push_back(next);
            t.push_back(next);
        }
        ++drafts;
    }
    void accept(std::span<const std::uint32_t> emitted) override { h.insert(h.end(), emitted.begin(), emitted.end()); }
};

struct LaneBinding final : strix::serve::FixedKvLaneBinding {
    WindowDecoder& decoder;
    OracleDrafter drafter;
    std::vector<std::uint32_t> asked;  // lanes whose drafter was asked
    std::uint32_t ready_lane = 0;      // the lane whose drafter inputs are complete (the engine's slot-0 taps)
    bool tuned = false;
    bool round_enabled = false;
    std::vector<std::uint32_t> draft_slots;
    std::vector<strix::serve::CohortProposal> proposals;
    explicit LaneBinding(WindowDecoder& d) : decoder(d) {}
    strix::spec::ChainDrafter* chain_drafter(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        asked.push_back(lane);
        drafter.h = decoder.history.at(lane);  // the committed rows (position of them) and the pending anchor
        check(drafter.h.size() == position, "lane binding: the drafter starts at the lane's committed position");
        drafter.h.push_back(anchor);
        return &drafter;
    }
    void tune(strix::spec::BlockConfig&) const override { const_cast<LaneBinding*>(this)->tuned = true; }
    bool ready(std::uint32_t lane) const override { return lane == ready_lane; }
    bool round_drafts() const override { return round_enabled; }
    bool proposes_in_round() const override { return round_enabled; }
    void admit_round_draft_lane(std::uint32_t lane) override { draft_slots.push_back(lane); }
    std::vector<unsigned> reserves;
    void prepare_round_drafts(unsigned slots) override { reserves.push_back(slots); }
    bool round_draft_ready(std::uint32_t lane, std::uint64_t position) const override {
        return position != 0U && std::ranges::find(draft_slots, lane) != draft_slots.end();
    }
    void propose_round(std::span<const strix::serve::CohortProposal> lanes) override {
        proposals.assign(lanes.begin(), lanes.end());
    }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& ids,
                 std::vector<double>& probability) override {
        for (const auto& entry : proposals) {
            if (entry.lane != lane) continue;
            ids.assign(room, entry.pending);
            probability.assign(room, 1.0);
        }
    }
};

void test_lane_binding() {
    using strix::serve::CohortConfig;
    using strix::serve::CohortDecoder;
    using strix::serve::CohortRequest;
    const auto request = [](std::uint64_t id, std::uint32_t max_tokens) {
        CohortRequest r;
        r.id = id;
        r.prompt = {31U + static_cast<std::uint32_t>(id), 32U, 33U, 34U, 35U, 36U};
        r.max_tokens = max_tokens;
        return r;
    };
    const auto make = [](WindowDecoder*& raw, LaneBinding*& bound, bool bind) {
        auto decoder = std::make_unique<WindowDecoder>();
        raw = decoder.get();
        auto cohort = std::make_unique<FixedKvCohort<WindowDecoder>>(std::move(decoder), 512U, 4U, 4U);
        bound = nullptr;
        if (bind) {
            auto binding = std::make_unique<LaneBinding>(*raw);
            bound = binding.get();
            cohort->bind_lanes(std::move(binding));
        }
        return cohort;
    };
    CohortConfig config;
    config.prompt_slice = 16U;
    config.lane_speculation.enabled = true;
    config.lane_speculation.max_rows = 4U;
    {
        WindowDecoder* raw = nullptr;
        LaneBinding* bound = nullptr;
        auto cohort = make(raw, bound, true);
        check(!cohort->device_drafts() && !cohort->proposes_in_round(), "lane binding: round proposals are opt-in");
        cohort->prepare_round_drafts();
        check(bound->reserves.empty(), "lane binding: no startup draft reserve without round proposals");
        bound->round_enabled = true;
        cohort->prepare_round_drafts();
        check(bound->reserves == std::vector<unsigned>{cohort->lanes()} && bound->draft_slots.empty(),
              "lane binding: startup reserves exactly the selected service's slots, before any admission");
        const strix::serve::CohortProposal lanes[] = {{2U, 1U, 17U, 19U, 23U}, {1U, 2U, 27U, 29U, 31U}};
        check(cohort->device_drafts() && cohort->proposes_in_round(), "lane binding: enabled binding supplies round proposals");
        cohort->admit_round_draft_lane(2U);
        check(cohort->round_draft_ready(2U, 19U) && !cohort->round_draft_ready(1U, 29U),
              "lane binding: readiness uses the slot admitted by the same binding");
        cohort->propose_round(lanes);
        check(bound->proposals.size() == 2U && bound->proposals[1].generation == 27U &&
              bound->proposals[1].position == 29U, "lane binding: round preserves lane metadata");
        std::vector<std::uint32_t> ids;
        std::vector<double> probability;
        cohort->propose(1U, 2U, ids, probability);
        check(ids == std::vector<std::uint32_t>{31U, 31U} && probability == std::vector<double>{1.0, 1.0},
              "lane binding: proposes the requested lane's rows");
        cohort->propose(2U, 1U, ids, probability);
        check(ids == std::vector<std::uint32_t>{23U}, "lane binding: adjacent lane uses its own proposal");
    }
    {
        // No binding: the hooks' defaults (ready, no model drafter): a lone lane speculates from the copy source alone.
        WindowDecoder* raw = nullptr;
        LaneBinding* bound = nullptr;
        auto cohort = make(raw, bound, false);
        check(cohort->lane_chain_drafter(0U, 1U, 1U) == nullptr && cohort->lane_speculation_ready(3U),
              "lane binding: unbound hooks keep their defaults");
        CohortDecoder scheduler(*cohort, config);
        const auto r = request(1U, 40U);
        scheduler.submit(r);
        for (int step = 0; step < 200 && !scheduler.idle(); ++step) scheduler.step();
        const auto done = scheduler.take_finished();
        check(done.size() == 1U && done[0].ids == solo_ids(r), "lane binding: unbound lone lane ids == solo");
    }
    {
        // Bound: lane 0 drafts with the engine's drafter (windows accept part of its drafts); ids equal the solo run.
        WindowDecoder* raw = nullptr;
        LaneBinding* bound = nullptr;
        auto cohort = make(raw, bound, true);
        CohortDecoder scheduler(*cohort, config);
        const auto r = request(1U, 60U);
        scheduler.submit(r);
        for (int step = 0; step < 200 && !scheduler.idle(); ++step) scheduler.step();
        const auto done = scheduler.take_finished();
        check(done.size() == 1U && done[0].ids == solo_ids(r), "lane binding: lane 0 ids == solo");
        check(!bound->asked.empty() && bound->asked.front() == 0U && bound->drafter.drafts > 0U && bound->tuned,
              "lane binding: lane 0's drafter is asked, tuned and drafts");
        check(raw->windows > 0U && done[0].accepted > 0U, "lane binding: windows keep drafted rows");
    }
    {
        // A request on another lane finishes while lane 0 speculates alone afterwards; a lane that is not ready (its
        // inputs incomplete: not the engine's tap lane) never gets the drafter. Ids of both equal their solo runs.
        WindowDecoder* raw = nullptr;
        LaneBinding* bound = nullptr;
        auto cohort = make(raw, bound, true);
        CohortDecoder scheduler(*cohort, config);
        const auto a = request(1U, 50U), b = request(2U, 8U);
        scheduler.submit(a);
        scheduler.submit(b);
        for (int step = 0; step < 300 && !scheduler.idle(); ++step) scheduler.step();
        auto done = scheduler.take_finished();
        std::ranges::sort(done, {}, &strix::serve::CohortResult::id);
        check(done.size() == 2U && done[0].ids == solo_ids(a) && done[1].ids == solo_ids(b),
              "lane binding: survivor and finished request ids == solo");
        check(std::ranges::all_of(bound->asked, [](std::uint32_t lane) { return lane == 0U; }),
              "lane binding: only the ready lane's drafter is asked");
    }
    {
        // Cancellation mid-run while lane 0 speculates: the request ends cancelled at a step boundary, no window left
        // staged on the decoder.
        WindowDecoder* raw = nullptr;
        LaneBinding* bound = nullptr;
        auto cohort = make(raw, bound, true);
        CohortDecoder scheduler(*cohort, config);
        auto r = request(1U, 200U);
        bool cancel = false;
        r.cancelled = [&] { return cancel; };
        scheduler.submit(r);
        for (int step = 0; step < 300 && !scheduler.idle(); ++step) {
            scheduler.step();
            if (raw->windows >= 3U) cancel = true;
        }
        const auto done = scheduler.take_finished();
        check(done.size() == 1U && done[0].cancelled && done[0].ids.size() < 200U,
              "lane binding: cancelled mid-run while speculating");
        const auto& ids = done[0].ids;
        const auto solo = solo_ids(r);
        check(std::equal(ids.begin(), ids.end(), solo.begin()), "lane binding: cancelled ids are a prefix of solo");
        check(std::ranges::all_of(raw->staged, [](std::uint32_t s) { return s == 0U; }),
              "lane binding: no window left staged after the cancellation");
    }
    {
        // The served measurement sequence (a short warm-up, then the same prompt twice, one request at a time, all on
        // lane 0) and a lone lane on a lane that is not ready: every request's receipt (CohortResult::lane_speculation,
        // also the server's strix-lane-spec line) says whether the model drafter ran, and why not.
        WindowDecoder* raw = nullptr;
        LaneBinding* bound = nullptr;
        auto cohort = make(raw, bound, true);
        auto logged = config;
        logged.lane_speculation.log = true;
        CohortDecoder scheduler(*cohort, logged);
        const auto has = [](const std::string& s, const char* part) { return s.find(part) != std::string::npos; };
        for (const auto& [id, tokens] : {std::pair{1U, 8U}, std::pair{2U, 60U}, std::pair{3U, 60U}}) {
            auto r = request(1U, tokens);
            r.id = id;
            scheduler.submit(r);
            for (int step = 0; step < 300 && !scheduler.idle(); ++step) scheduler.step();
            const auto done = scheduler.take_finished();
            check(done.size() == 1U && done[0].ids == solo_ids(r), "lane receipt: sequential request ids == solo");
            const auto& receipt = done[0].lane_speculation;
            check(has(receipt, "\"lane\":0,") && has(receipt, "\"chained\":true") &&
                      has(receipt, "\"lookup_only\":false") && has(receipt, "\"ready_false\":0,") &&
                      has(receipt, "\"chain_starts\":1,") && has(receipt, "\"suspends\":0,"),
                  "lane receipt: lane 0 drafts with the engine's drafter on every request");
            // (how many passes the model drafts is the arbiter's choice on the wall clock: not asserted here)
        }
        // Two at once: the short one (lane 0) ends, the long one speculates alone on lane 1 (not ready): lookup-only.
        auto a = request(4U, 6U), b = request(5U, 40U);
        scheduler.submit(a);
        scheduler.submit(b);
        for (int step = 0; step < 300 && !scheduler.idle(); ++step) scheduler.step();
        auto done = scheduler.take_finished();
        std::ranges::sort(done, {}, &strix::serve::CohortResult::id);
        check(done.size() == 2U && done[0].ids == solo_ids(a) && done[1].ids == solo_ids(b),
              "lane receipt: pair ids == solo");
        const auto& lone = done[1].lane_speculation;
        check(has(lone, "\"lane\":1,") && has(lone, "\"chained\":false") && has(lone, "\"lookup_only\":true") &&
                  has(lone, "\"ready_false\":1,") && has(lone, "\"chain_starts\":0,") &&
                  has(lone, "\"model\":{\"passes\":0,"),
              "lane receipt: a lone lane that is not ready drafts lookup-only and says why");
        check(scheduler.lane_speculation_ready_false() == 1U && scheduler.lane_speculation_lookup_only() == 1U,
              "lane receipt: the decoder's totals count the refusal");
    }
}

void test_verify_windows() {
    using strix::serve::CohortConfig;
    using strix::serve::max_draft_for_live;
    CohortConfig table;
    table.max_draft = 7U;
    check(max_draft_for_live(table, 1U) == 7U && max_draft_for_live(table, 8U) == 7U, "by-live: empty table");
    table.max_draft_by_live = {7U, 4U, 0U};
    check(max_draft_for_live(table, 0U) == 7U && max_draft_for_live(table, 1U) == 7U &&
              max_draft_for_live(table, 2U) == 4U && max_draft_for_live(table, 3U) == 0U &&
              max_draft_for_live(table, 9U) == 0U,
          "by-live: entry n - 1, the last entry beyond the table");
    table.max_draft = 3U;
    check(max_draft_for_live(table, 1U) == 3U, "by-live: max_draft still caps the table");

    // Plain decoders keep one row per lane: their window bound is one row and a drafted group is refused.
    FixedKvCohort<GreedyDecoder> plain(std::make_unique<GreedyDecoder>(), 64U, 4U, 2U);
    check(plain.max_window(0U) == 1U, "plain decoder: one-row windows");
    {
        const CohortGroup groups[] = {{0U, 2U}};
        const std::uint32_t tokens[] = {1U, 2U};
        std::uint32_t top[2] = {};
        check(throws([&] { plain.verify(groups, tokens, top); }), "plain decoder: a drafted group is refused");
    }

    // Window decoder, direct calls: one window beside one-row lanes, picks in token order, keep bounds.
    auto decoder = std::make_unique<WindowDecoder>();
    auto* raw = decoder.get();
    // Logical round rows (5 below: a 3-row window beside two single rows) are bounded by rows_per_round, not by the
    // physical pass width.
    FixedKvCohort<WindowDecoder> cohort(std::move(decoder), 64U, 4U, 3U, {}, 8U);
    check(cohort.max_window(0U) == 4U, "window decoder: its window bound");
    const std::uint32_t p0[] = {30U, 31U}, p1[] = {32U}, p2[] = {33U};
    cohort.prefill(0U, p0, true);
    cohort.prefill(1U, p1, true);
    cohort.prefill(2U, p2, true);
    {
        const CohortGroup groups[] = {{1U, 1U}, {0U, 3U, false}, {2U, 1U}};
        const std::uint32_t tokens[] = {40U, 41U, 42U, 43U, 44U};
        std::uint32_t top[5] = {};
        cohort.verify(groups, tokens, top);
        auto h0 = std::vector<std::uint32_t>{30U, 31U, 41U};
        const auto w0 = WindowDecoder::model(h0);
        check(top[1] == w0 && raw->windows == 1U && raw->staged[0] == 3U, "window: staged on its slot, row 0 pick");
        check(top[0] == WindowDecoder::model({32U, 40U}) && top[4] == WindowDecoder::model({33U, 44U}),
              "window: one-row lanes' picks land at their token index");
        check(raw->last_slots == std::vector<std::uint32_t>({1U, 2U}), "window: one-row lanes run as one pass");
        const std::uint32_t bad[] = {1U, 5U, 1U};
        check(throws([&] { cohort.commit(bad); }), "window: keep above its rows refused");
        const std::uint32_t keep[] = {1U, 2U, 1U};
        cohort.commit(keep);
        check(raw->staged[0] == 0U && raw->history[0] == std::vector<std::uint32_t>({30U, 31U, 41U, 42U}),
              "window: the kept prefix is committed");
    }
    {
        const CohortGroup two[] = {{0U, 2U, false}, {1U, 2U, false}};
        const std::uint32_t tokens[] = {1U, 2U, 3U, 4U};
        std::uint32_t top[4] = {};
        check(throws([&] { cohort.verify(two, tokens, top); }), "window: two windows in one verify refused");
    }
    {
        const CohortGroup groups[] = {{2U, 2U, false}};
        const std::uint32_t tokens[] = {50U, 51U};
        std::uint32_t top[2] = {};
        cohort.verify(groups, tokens, top);
        cohort.release(2U);
        const std::uint32_t keep[] = {2U};
        cohort.commit(keep);
        check(raw->discarded == 1U && raw->staged[2] == 0U, "window: a released lane's window is discarded");
    }
    {
        // A score-reading drafted group is refused before staging: a window writes picks, not readable scores.
        const CohortGroup read[] = {{0U, 2U, true}};
        const std::uint32_t tokens[] = {60U, 61U};
        std::uint32_t top[2] = {};
        const auto before = raw->windows;
        check(throws([&] { cohort.verify(read, tokens, top); }) && raw->windows == before && raw->staged[0] == 0U,
              "window: a score-reading window refused before any staging");
    }
    {
        // Release then reuse on a nonzero slot with no commit in between: the prefill of the reused slot discards the
        // staged window first (the decoder refuses a prefill over a staged window).
        const CohortGroup groups[] = {{2U, 3U, false}};
        const std::uint32_t tokens[] = {52U, 53U, 54U};
        std::uint32_t top[3] = {};
        cohort.verify(groups, tokens, top);
        cohort.release(2U);
        const std::uint32_t reuse[] = {35U, 36U};
        check(!throws([&] { cohort.prefill(2U, reuse, true); }), "window: release then reuse needs no commit");
        check(raw->discarded == 2U && raw->staged[2] == 0U && raw->history[2] == std::vector<std::uint32_t>({35U, 36U}),
              "window: the reused slot's staged window was discarded, its new prompt is the history");
    }
    {
        // A verify that never got its commit: the next verify discards the window before staging another.
        const auto h0 = raw->history[0];
        const CohortGroup groups[] = {{0U, 2U, false}};
        const std::uint32_t a[] = {55U, 56U}, b[] = {57U, 58U};
        std::uint32_t top[2] = {};
        cohort.verify(groups, a, top);
        check(!throws([&] { cohort.verify(groups, b, top); }) && raw->discarded == 3U,
              "window: an uncommitted window is discarded by the next verify");
        const std::uint32_t keep[] = {1U};
        cohort.commit(keep);
        auto want = h0;
        want.push_back(57U);
        check(raw->history[0] == want, "window: only the committed window reaches the history");
    }
    {
        // Mixed verify whose one-row companion pass throws after the window was staged: the window is unwound, the
        // history is unchanged and the cohort serves the next verify.
        auto throwing = std::make_unique<WindowDecoder>();
        auto* t = throwing.get();
        FixedKvCohort<WindowDecoder> mixed(std::move(throwing), 64U, 4U, 2U);
        const std::uint32_t q0[] = {30U}, q1[] = {31U};
        mixed.prefill(0U, q0, true);
        mixed.prefill(1U, q1, true);
        t->fail_decode = true;
        const CohortGroup groups[] = {{0U, 3U, false}, {1U, 1U}};
        const std::uint32_t tokens[] = {40U, 41U, 42U, 43U};
        std::uint32_t top[4] = {};
        check(throws([&] { mixed.verify(groups, tokens, top); }), "window: the companion pass throws");
        check(t->windows == 1U && t->discarded == 1U && t->staged[0] == 0U &&
                  t->history[0] == std::vector<std::uint32_t>({30U}),
              "window: a failed mixed verify unwinds its staged window");
        const std::uint32_t keep[] = {1U, 1U};
        check(throws([&] { mixed.commit(keep); }), "window: a failed verify cannot be committed");
        t->fail_decode = false;
        mixed.verify(groups, tokens, top);
        mixed.commit(keep);
        check(t->history[0] == std::vector<std::uint32_t>({30U, 40U}) &&
                  t->history[1] == std::vector<std::uint32_t>({31U, 43U}),
              "window: the cohort serves the next verify after the unwind");
    }
    {
        // A decoder that runs windows alone: a mixed verify is refused before any staging, a lone window runs.
        auto alone = std::make_unique<AloneWindowDecoder>();
        auto* a = alone.get();
        FixedKvCohort<AloneWindowDecoder> cohort_alone(std::move(alone), 64U, 4U, 2U);
        const std::uint32_t q0[] = {30U}, q1[] = {31U};
        cohort_alone.prefill(0U, q0, true);
        cohort_alone.prefill(1U, q1, true);
        const CohortGroup mixed[] = {{0U, 3U, false}, {1U, 1U}};
        const std::uint32_t tokens[] = {40U, 41U, 42U, 43U};
        std::uint32_t top[4] = {};
        check(throws([&] { cohort_alone.verify(mixed, tokens, top); }) && a->windows == 0U && a->last_slots.empty(),
              "window alone: a mixed verify refused before any work");
        const CohortGroup lone[] = {{0U, 3U, false}};
        cohort_alone.verify(lone, std::span<const std::uint32_t>(tokens).first(3), std::span<std::uint32_t>(top).first(3));
        const std::uint32_t keep[] = {2U};
        cohort_alone.commit(keep);
        check(a->windows == 1U && a->history[0] == std::vector<std::uint32_t>({30U, 40U, 41U}),
              "window alone: a lone window runs and commits");
    }

    // Whole cohort: context drafts through windows give the ids of one-row decode, and the {4, 0} rule keeps every
    // window to a lone live lane (a prompt arriving ends drafting at the next round).
    const auto off = run_windows(0U, {}, true);
    check(off.windows == 0U && off.drafted == 0U, "cohort off: no window");
    const auto on = run_windows(4U, {4U, 0U}, true);
    check(on.ids == off.ids, "cohort: ids with windows == ids without");
    check(on.windows > 0U && on.accepted > 0U, "cohort: windows ran and kept drafts");
    check(on.max_live_with_window <= 1U, "cohort {4, 0}: windows only while one lane is live");
    const auto together = run_windows(4U, {4U, 0U}, false);
    check(together.ids == off.ids, "cohort: simultaneous arrivals keep the ids");
    // Reachable stop ids (each one ends every request; some fall inside an accepted window prefix): delivery stops at
    // the stop id exactly as the solo run does, with windows on.
    std::uint64_t stop_accepted = 0;
    for (const std::uint32_t stop : {30U, 31U, 32U, 33U, 34U, 35U, 15U, 2U}) {
        const auto s = run_windows(4U, {4U, 0U}, true, stop);  // run_windows checks ids == the solo run
        stop_accepted += s.accepted;
    }
    check(stop_accepted > 0U, "cohort stops: windows kept drafts while stops were armed");
    // The final context row: prompt (6) + 42 ids fill a 48-position context exactly; windows near the end are
    // capped by the remaining positions and the ids equal the one-row run.
    const auto ctx_off = run_windows(0U, {}, true, 9999U, 48U);
    const auto ctx_on = run_windows(4U, {4U, 0U}, true, 9999U, 48U);
    check(ctx_on.ids == ctx_off.ids && ctx_on.windows > 0U, "cohort at the context end: ids with windows == without");
    bool capped = true;
    for (const auto& ids : ctx_off.ids) capped = capped && ids.size() == 42U;
    check(capped, "cohort at the context end: every request reaches the last position");
    std::printf("verify windows: off windows %u; on windows %u drafted %llu accepted %llu\n", off.windows, on.windows,
                static_cast<unsigned long long>(on.drafted), static_cast<unsigned long long>(on.accepted));
}

}  // namespace

// A decoder that admits a prefill tail: the cohort reports it, a decoder without the accessor reports none.
struct TailDecoder : GreedyDecoder {
    [[nodiscard]] std::uint32_t prefill_tail_rows() const noexcept { return 1024U; }
};

void test_prompt_tail() {
    using strix::serve::prompt_slice_rows;
    FixedKvCohort<TailDecoder> tail(std::make_unique<TailDecoder>(), 64U, 4U, 2U);
    FixedKvCohort<GreedyDecoder> plain(std::make_unique<GreedyDecoder>(), 64U, 4U, 2U);
    check(tail.prompt_tail_rows() == 1024U && plain.prompt_tail_rows() == 0U, "tail rows forwarded from the decoder");
    static_assert(prompt_slice_rows(8192U, 8192U, 8235U, 1024U) == 8235U);  // 8192 + 43 -> one pass
    static_assert(prompt_slice_rows(8192U, 8192U, 9216U, 1024U) == 9216U);  // remainder == tail
    static_assert(prompt_slice_rows(8192U, 8192U, 9300U, 1024U) == 8192U);  // remainder > tail: exact slice
    static_assert(prompt_slice_rows(8192U, 8192U, 8235U, 0U) == 8192U);     // no tail: greedy slices
    static_assert(prompt_slice_rows(4096U, 8192U, 8235U, 1024U) == 4096U);  // the planner granted a part: unchanged
    static_assert(prompt_slice_rows(8192U, 8192U, 100U, 1024U) == 100U);    // short prompt: all of it
}

// The mixed pass (FixedKvCohort over a decoder with stage_slot_rows / commit_slot_rows): every drafted lane and every
// greedy one-row lane of a verify in ONE staged decoder pass, each lane kept or rolled back on its own.
struct MixedDecoder : WindowDecoder {
    std::uint32_t passes = 0, decode_passes = 0, max_windows_in_pass = 0, max_rows_in_pass = 0, decode_beside_stage = 0;
    std::uint32_t mixed_cap = 12U;
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return mixed_cap; }
    void decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        ++decode_passes;
        if (std::ranges::any_of(staged, [](std::uint32_t r) { return r != 0U; })) ++decode_beside_stage;
        WindowDecoder::decode_slots(slots, tokens, top);
    }
    void stage_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top) {
        if (std::ranges::any_of(staged, [](std::uint32_t r) { return r != 0U; }))
            throw std::logic_error("mixed pass over staged rows");
        std::size_t total = 0;
        for (const auto& lane : lanes) total += lane.rows;
        if (total != tokens.size() || top.size() != tokens.size() || total > max_mixed_rows())
            throw std::logic_error("bad mixed pass");
        std::size_t at = 0;
        std::uint32_t windows_here = 0;
        for (const auto& lane : lanes) {
            if (lane.rows == 0U || lane.rows > max_slot_window() || staged.at(lane.slot) != 0U)
                throw std::logic_error("bad mixed lane");
            auto h = history.at(lane.slot);  // the lane's committed state only: rows of other lanes never enter
            for (std::uint32_t r = 0; r < lane.rows; ++r) {
                h.push_back(tokens[at + r]);
                top[at + r] = model(h);
            }
            staged[lane.slot] = lane.rows;
            stage_tokens[lane.slot].assign(tokens.begin() + static_cast<std::ptrdiff_t>(at),
                                           tokens.begin() + static_cast<std::ptrdiff_t>(at + lane.rows));
            if (lane.rows > 1U) {
                ++windows_here;
                ++windows;
                window_rows += lane.rows;
            }
            at += lane.rows;
        }
        ++passes;
        max_windows_in_pass = std::max(max_windows_in_pass, windows_here);
        max_rows_in_pass = std::max(max_rows_in_pass, static_cast<std::uint32_t>(total));
        max_live_with_window = std::max(max_live_with_window, live_slots);
    }
    void commit_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep) {
        if (keep.size() != lanes.size()) throw std::logic_error("bad mixed commit");
        std::size_t at = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto slot = lanes[i].slot;
            const auto rows = tokens.subspan(at, lanes[i].rows);
            if (staged.at(slot) != lanes[i].rows || keep[i] > lanes[i].rows ||
                !std::ranges::equal(rows, stage_tokens[slot]))
                throw std::logic_error("bad mixed lane commit");
            if (keep[i] == 0U) ++discarded;
            history[slot].insert(history[slot].end(), rows.begin(), rows.begin() + keep[i]);
            staged[slot] = 0U;
            at += lanes[i].rows;
        }
    }
};

struct MixedRun {
    std::vector<std::vector<std::uint32_t>> ids;
    std::uint64_t drafted = 0, accepted = 0;
    std::uint32_t passes = 0, decode_passes = 0, max_windows_in_pass = 0, max_rows_in_pass = 0, decode_beside_stage = 0;
};

struct MixedScoreDecoder : MixedDecoder {
    [[nodiscard]] bool mixed_slot_scores_supported() const { return true; }
    [[nodiscard]] bool final_logits_supported() const { return true; }
    [[nodiscard]] std::uint32_t logit_width() const { return 1U; }
    void read_slot_logits(std::uint32_t row, std::span<float> output) const {
        output.front() = static_cast<float>(scores.at(row));
    }
    void stage_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, bool reads_scores = false) {
        MixedDecoder::stage_slot_rows(lanes, tokens, top);
        scores.clear();
        if (reads_scores) scores.assign(top.begin(), top.end());
    }
    std::vector<std::uint32_t> scores;
};

void test_mixed_scores() {
    auto decoder = std::make_unique<MixedScoreDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<MixedScoreDecoder> cohort(std::move(decoder), 64U, 12U, 4U);
    for (std::uint32_t lane = 0; lane < 4U; ++lane) {
        const std::uint32_t prompt[] = {31U + lane, 32U, 33U};
        cohort.prefill(lane, prompt, true);
    }
    const auto before = raw->history;
    const CohortGroup groups[] = {{3U, 3U, false}, {2U, 1U, true}, {1U, 2U, false}, {0U, 1U, true}};
    const std::uint32_t tokens[] = {30U, 35U, 34U, 41U, 31U, 32U, 53U};
    std::uint32_t top[7] = {};
    cohort.verify(groups, tokens, top);
    check(raw->passes == 1U && raw->decode_passes == 0U && raw->max_rows_in_pass == 7U,
          "mixed scores: every active lane in one pass");
    check(cohort.read_final_logits(2U).front() == static_cast<float>(top[3]) &&
          cohort.read_final_logits(0U).front() == static_cast<float>(top[6]),
          "mixed scores: a sampled lane reads its physical row after ragged windows");
    check(throws([&] { (void)cohort.read_final_logits(3U); }), "mixed scores: draft windows have no score consumer");
    cohort.release(1U);
    const std::uint32_t keep[] = {2U, 1U, 2U, 1U};
    cohort.commit(keep);
    check(raw->history[3].size() == before[3].size() + 2U && raw->history[2].back() == 41U &&
          raw->history[1] == before[1] && raw->history[0].back() == 53U,
          "mixed scores: keep or discard each slot independently");
    check(throws([&] { (void)cohort.read_final_logits(2U); }), "mixed scores: commit withdraws scores");
}

struct RequestScoreDecoder : MixedScoreDecoder {
    std::vector<std::uint8_t> decode_readers, verify_readers;

    void decode_slots_with_score_readers(std::span<const std::uint32_t> slots,
        std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top,
        std::span<const std::uint8_t> readers) {
        decode_readers.assign(readers.begin(), readers.end());
        MixedDecoder::decode_slots(slots, tokens, top);
    }

    void stage_slot_rows_with_score_readers(std::span<const strix::serve::SlotRows> lanes,
        std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top,
        std::span<const std::uint8_t> readers, std::span<const std::span<const std::uint32_t>>,
        std::span<std::uint32_t>) {
        verify_readers.assign(readers.begin(), readers.end());
        MixedScoreDecoder::stage_slot_rows(lanes, tokens, top, true);
    }
};

void test_request_score_readers() {
    auto owner = std::make_unique<RequestScoreDecoder>();
    auto& decoder = *owner;
    FixedKvCohort<RequestScoreDecoder> cohort(std::move(owner), 64U, 12U, 3U);
    for (unsigned lane = 0U; lane < 3U; ++lane) {
        constexpr std::array prompt{31U, 32U, 33U};
        cohort.prefill(lane, prompt, true);
    }
    const std::array keep{1U, 1U, 1U};
    const std::array singles{CohortGroup{2U, 1U, false}, CohortGroup{0U, 1U, true}, CohortGroup{1U, 1U, false}};
    std::array<unsigned, 3> top{};
    const std::array tokens{41U, 42U, 43U};
    cohort.verify(singles, tokens, top);
    check(decoder.decode_readers == std::vector<std::uint8_t>{0, 1, 0}, "decode carries the reader at its request position");
    cohort.commit(keep);

    const std::array mixed{CohortGroup{1U, 2U, false}, CohortGroup{2U, 1U, false}, CohortGroup{0U, 1U, true}};
    const std::array verify_tokens{51U, 52U, 53U, 54U};
    std::array<unsigned, 4> picks{};
    cohort.verify(mixed, verify_tokens, picks);
    check(decoder.verify_readers == std::vector<std::uint8_t>{0, 0, 1} &&
          cohort.read_final_logits(0U).front() == static_cast<float>(picks[3]),
          "mixed verify preserves both per-request readers and their packed row offsets");
    cohort.commit(keep);

    const std::array greedy{CohortGroup{1U, 1U, false}, CohortGroup{0U, 1U, false}, CohortGroup{2U, 1U, false}};
    cohort.verify(greedy, tokens, top);
    check(decoder.decode_readers == std::vector<std::uint8_t>{0, 0, 0}, "the next round carries only its own readers");
    cohort.commit(keep);
}

struct RetainedScoreDecoder : MixedScoreDecoder {
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return 4U; }
    [[nodiscard]] std::uint32_t max_mixed_round_rows() const { return 12U; }
    [[nodiscard]] std::uint32_t max_mixed_score_rows() const { return 12U; }
    [[nodiscard]] bool mixed_window_sampling_enabled() const { return true; }
    [[nodiscard]] bool samples_windows_in_round() const { return true; }
    std::uint32_t sample_slot_window_row(std::uint32_t, std::uint32_t, strix::TokenSampler&, std::uint64_t) {
        throw std::logic_error("unexpected single-window sampling");
    }
    void sample_slot_windows(std::span<strix::serve::CohortSampleWindow> requests, bool mixed) {
        check(mixed, "retained scores: score buffer comes from the mixed round");
        for (auto& sample : requests) sample.result = {1U, {scores.at(sample.lane)}};
    }
};

void test_retained_scores() {
    auto decoder = std::make_unique<RetainedScoreDecoder>();
    FixedKvCohort<RetainedScoreDecoder> cohort(std::move(decoder), 64U, 4U, 4U, {}, 12U);
    check(cohort.max_batch_verify_rows() == 4U && cohort.max_scored_verify_rows() == 12U,
          "the score image can hold more rows than one physical pass");
    for (std::uint32_t lane = 0; lane < 4U; ++lane) {
        const std::uint32_t prompt[] = {31U + lane, 32U, 33U};
        cohort.prefill(lane, prompt, true);
    }
    const CohortGroup groups[] = {{3U, 3U, true}, {2U, 1U, true}, {1U, 2U, false}, {0U, 1U, true}};
    const std::uint32_t tokens[] = {30U, 35U, 34U, 41U, 31U, 32U, 53U};
    std::uint32_t top[7] = {};
    cohort.verify(groups, tokens, top);
    using strix::serve::CohortSampleWindow;
    CohortSampleWindow samples[] = {{0U, nullptr, 1U, {}, {}, {}}, {3U, nullptr, 1U, std::span(tokens).subspan(1U, 2U), {}, {}},
                                    {2U, nullptr, 1U, {}, {}, {}}};
    cohort.sample_windows(samples);
    check(samples[0].result.last.token == top[6] && samples[1].result.last.token == top[0] &&
          samples[2].result.last.token == top[3], "retained scores: windows map to packed offsets in any sample order");
    const std::uint32_t kept[] = {1U, 1U, 2U, 1U};
    cohort.commit(kept);
}

struct SelectiveScoreDecoder : RetainedScoreDecoder {
    std::uint32_t score_rows = 2U;
    [[nodiscard]] std::uint32_t max_mixed_score_rows() const { return score_rows; }
    using RetainedScoreDecoder::stage_slot_rows;
    void stage_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, std::span<const CohortGroup> groups) {
        check(lanes.size() == groups.size() && std::ranges::any_of(groups, &CohortGroup::reads_scores),
              "selective scores cover all staged groups");
        RetainedScoreDecoder::stage_slot_rows(lanes, tokens, top, true);
    }
    void decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        MixedDecoder::decode_slots(slots, tokens, top);
        scores.assign(top.begin(), top.end());
    }
};

void test_selective_scored_verify() {
    auto decoder = std::make_unique<SelectiveScoreDecoder>();
    auto& engine = *decoder;
    FixedKvCohort<SelectiveScoreDecoder> cohort(std::move(decoder), 64U, 4U, 3U, {}, 12U);
    const std::uint32_t prompt[] = {30U};
    for (std::uint32_t lane = 0; lane < 3U; ++lane) cohort.prefill(lane, prompt, true);
    const CohortGroup anchors[] = {{2U, 1U, true}, {0U, 1U, true}, {1U, 1U, true}};
    const std::uint32_t pending[] = {31U, 32U, 33U};
    std::uint32_t picked[3] = {};
    cohort.verify(anchors, pending, picked);
    check(engine.passes == 0U && engine.decode_passes == 1U, "score overflow uses only the anchor decode");
    check(cohort.read_final_logits(2U).front() == static_cast<float>(picked[0]),
          "score overflow publishes the anchor decode's scores");
    const std::uint32_t all[] = {1U, 1U, 1U};
    cohort.commit(all);

    const auto histories = engine.history;
    const CohortGroup groups[] = {{0U, 3U, false}, {2U, 1U, true}};
    const std::uint32_t tokens[] = {34U, 35U, 36U, 37U};
    std::uint32_t separate[4] = {}, together[4] = {};
    cohort.verify(groups, tokens, separate);
    check(engine.passes == 1U && engine.decode_passes == 2U,
          "unretained anchor scores use the companion decode");
    check(cohort.read_final_logits(2U).front() == static_cast<float>(separate[3]),
          "the companion decode publishes the scored anchor");
    const std::uint32_t keep[] = {2U, 1U};
    cohort.commit(keep);
    const auto committed = engine.history;

    engine.history = histories;
    engine.score_rows = 4U;
    cohort.verify(groups, tokens, together);
    check(engine.passes == 2U && engine.decode_passes == 2U,
          "retained anchor scores and draft rows share one forward");
    check(std::ranges::equal(separate, together) &&
          cohort.read_final_logits(2U).front() == static_cast<float>(together[3]),
          "the mixed score pass has identical picks and anchor score");
    cohort.commit(keep);
    check(engine.history == committed, "the mixed score pass commits the same per-lane prefixes");
}

MixedRun run_mixed(std::uint32_t lanes, std::uint32_t rows, std::uint32_t max_draft,
                   std::vector<std::uint32_t> by_live, bool priced = false) {
    using strix::serve::CohortConfig;
    using strix::serve::CohortDecoder;
    using strix::serve::CohortRequest;
    auto decoder = std::make_unique<MixedDecoder>();
    auto* raw = decoder.get();
    raw->mixed_cap = rows;
    FixedKvCohort<MixedDecoder> cohort(std::move(decoder), 512U, rows, lanes);
    check(cohort.max_batch_verify_rows() == rows && cohort.max_window(0U) == 4U, "mixed: row bound and window bound");
    CohortConfig config;
    config.context_draft = max_draft != 0U;
    config.max_draft = max_draft;
    config.max_draft_by_live = std::move(by_live);
    config.prompt_slice = 16U;
    config.price_mixed_rows = priced;
    config.prior = {40.0, 1.0, 1.0, 0.0};  // a draft row is cheap against the pass: the planner drafts every lane
    config.learn_cost = false;
    CohortDecoder scheduler(cohort, config);
    // Round arms and the draft premium gate read round walls: a fixed clock keeps this run off the host's scheduling.
    scheduler.set_fake_clock(0.001);
    std::vector<CohortRequest> requests;
    for (std::uint32_t i = 0; i < lanes; ++i) {
        CohortRequest r;
        r.id = i + 1U;
        r.prompt = {31U + i, 32U, 33U, 34U, 35U, 30U + i % 6U};
        r.max_tokens = 50U + 7U * i;
        requests.push_back(r);
        scheduler.submit(r);
    }
    for (int step = 0; step < 600 && !scheduler.idle(); ++step) {
        raw->live_slots = scheduler.live();
        scheduler.step();
    }
    MixedRun out;
    out.ids.resize(requests.size());
    for (const auto& r : scheduler.take_finished()) {
        check(r.error.empty(), "mixed: no request error");
        out.ids.at(r.id - 1U) = r.ids;
        out.drafted += r.drafted;
        out.accepted += r.accepted;
    }
    for (const auto& q : requests) check(out.ids.at(q.id - 1U) == solo_ids(q), "mixed: ids per lane == the solo run");
    out.passes = raw->passes;
    out.decode_passes = raw->decode_passes;
    out.max_windows_in_pass = raw->max_windows_in_pass;
    out.max_rows_in_pass = raw->max_rows_in_pass;
    out.decode_beside_stage = raw->decode_beside_stage;
    return out;
}

// The mixed cohort switches are opt-in: unset, rounds, program and row pricing are all off.
void test_mixed_switches_default_off() {
    for (const char* name : {"STRIX_SERVE_MIXED_ROUNDS", "STRIX_INKLING_MIXED_PROGRAM", "STRIX_SERVE_MIXED_ROW_COST"}) {
#if defined(_WIN32)
        _putenv_s(name, "");
#else
        unsetenv(name);
#endif
    }
    check(!strix::serve::mixed_rounds_enabled(), "mixed rounds are off by default");
    check(!strix::serve::mixed_program_enabled(), "the mixed cohort program is off by default");
    check(!strix::serve::mixed_row_cost_enabled(), "mixed-row pricing is off by default");
}

void test_mixed_pass() {
    // Direct contract: two drafted lanes and a greedy one-row lane in one staged pass; a one-row lane that reads
    // scores runs after it (decode_slots); each lane commits its own prefix; a released lane's rows are discarded.
    {
        auto decoder = std::make_unique<MixedDecoder>();
        auto* raw = decoder.get();
        FixedKvCohort<MixedDecoder> cohort(std::move(decoder), 64U, 12U, 4U);
        for (std::uint32_t lane = 0; lane < 4U; ++lane) {
            const std::uint32_t prompt[] = {31U + lane, 32U, 33U};
            cohort.prefill(lane, prompt, true);
        }
        const auto base = raw->history;
        const CohortGroup groups[] = {{0U, 3U, false}, {1U, 1U, true}, {2U, 1U, false}, {3U, 4U, false}};
        const std::uint32_t tokens[] = {30U, 35U, 34U, 30U, 31U, 32U, 33U, 34U, 35U};
        std::uint32_t top[9] = {};
        cohort.verify(groups, tokens, top);
        check(raw->passes == 1U && raw->decode_passes == 1U && raw->last_slots == std::vector<std::uint32_t>{1U},
              "mixed: one staged pass, the score-reading lane alone in decode_slots after it");
        check(raw->staged[0] == 3U && raw->staged[1] == 0U && raw->staged[2] == 1U && raw->staged[3] == 4U,
              "mixed: windows and greedy one-row lanes staged per slot");
        auto h0 = base[0];
        for (std::size_t r = 0; r < 3U; ++r) {
            h0.push_back(tokens[r]);
            check(top[r] == MixedDecoder::model(h0), "mixed: lane 0 picks == its lone window");
        }
        auto h3 = base[3];
        for (std::size_t r = 0; r < 4U; ++r) {
            h3.push_back(tokens[5U + r]);
            check(top[5U + r] == MixedDecoder::model(h3), "mixed: lane 3 picks == its lone window");
        }
        const std::uint32_t over[] = {4U, 1U, 1U, 1U};
        check(throws([&] { cohort.commit(over); }), "mixed: a keep beyond the window refused");
        cohort.release(3U);
        const std::uint32_t keep[] = {2U, 1U, 1U, 3U};
        cohort.commit(keep);
        check(raw->history[0].size() == base[0].size() + 2U && raw->history[1].size() == base[1].size() + 1U &&
                  raw->history[2].size() == base[2].size() + 1U && raw->history[3].size() == base[3].size(),
              "mixed: per-lane prefixes kept, the released lane's rows discarded");
        check(std::ranges::all_of(raw->staged, [](std::uint32_t r) { return r == 0U; }), "mixed: nothing stays staged");
        // An uncommitted mixed pass is discarded before the next backend work (every lane's rows dropped).
        const auto before = raw->history;
        const CohortGroup again[] = {{0U, 2U, false}, {2U, 2U, false}};
        const std::uint32_t t2[] = {30U, 31U, 30U, 31U};
        std::uint32_t top2[4] = {};
        cohort.verify(again, t2, top2);
        const std::uint32_t prompt[] = {40U};
        cohort.prefill(1U, prompt, false);
        check(raw->history[0] == before[0] && raw->history[2] == before[2], "mixed: an abandoned pass is discarded");
        // One-row verifies keep the incumbent decode_slots pass (no staging).
        const auto passes = raw->passes;
        const CohortGroup ones[] = {{0U, 1U, false}, {2U, 1U, false}};
        const std::uint32_t t3[] = {30U, 31U};
        std::uint32_t top3[2] = {};
        cohort.verify(ones, t3, top3);
        const std::uint32_t k3[] = {1U, 1U};
        cohort.commit(k3);
        check(raw->passes == passes, "mixed: a one-row verify does not stage");
        // Beyond the decoder's mixed bound: refused before any work.
        raw->mixed_cap = 3U;
        check(throws([&] { cohort.verify(again, t2, top2); }) && raw->passes == passes,
              "mixed: a pass beyond max_mixed_rows refused");
    }
    // End to end: every live lane drafts (by-live table empty) and the verify of all lanes is one pass per round;
    // ids per lane equal the solo run at 2, 4 and 8 lanes.
    for (const std::uint32_t lanes : {2U, 4U, 8U}) {
        const auto run = run_mixed(lanes, 4U * lanes, 3U, {});
        check(run.drafted > 0U && run.accepted > 0U, "mixed: lanes drafted and kept drafts");
        check(run.max_windows_in_pass >= 2U, "mixed: several lanes' windows verified in one pass");
        check(run.max_rows_in_pass <= 4U * lanes, "mixed: a pass within the row bound");
        check(run.decode_beside_stage == 0U, "mixed: greedy lanes never run a second pass in a round");
        std::printf("mixed lanes %u: passes %u decode passes %u max windows/pass %u max rows/pass %u drafted %llu "
                    "accepted %llu\n", lanes, run.passes, run.decode_passes, run.max_windows_in_pass,
                    run.max_rows_in_pass, static_cast<unsigned long long>(run.drafted),
                    static_cast<unsigned long long>(run.accepted));
    }
    // The live-lane table still caps drafts: {3, 0} keeps the incumbent one-drafting-lane rule.
    const auto capped = run_mixed(4U, 16U, 3U, {3U, 0U});
    check(capped.max_windows_in_pass <= 1U, "mixed: the by-live table caps drafting lanes");
    // Pricing buys rows inside the live-width policy and the packed capacity; it never reopens a declined depth.
    const auto priced = run_mixed(4U, 16U, 3U, {3U, 3U}, true);
    check(priced.ids == capped.ids && priced.max_windows_in_pass >= 2U,
          "mixed priced: drafts across the lanes the live-width table admits with identical IDs");
    const auto priced_capped = run_mixed(4U, 16U, 3U, {3U, 0U}, true);
    check(priced_capped.ids == capped.ids && priced_capped.max_windows_in_pass <= 1U,
          "mixed priced: pricing keeps the live-width table cap");
}


// Optional slot hooks: a window decoder that also drafts on the device, retains prefixes, groups prompts, samples on
// the device and takes per-request words. Every call is recorded.
struct HookDecoder : WindowDecoder {
    std::vector<std::uint32_t> released, captured, bound, controls, grouped;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> proposed;  // slot, room
    std::uint64_t restore_rows = 0;
    bool drafter_loaded = true;
    void release_slot(std::uint32_t slot) {
        if (staged.at(slot) != 0U) throw std::logic_error("release under a staged window");
        released.push_back(slot);
    }
    [[nodiscard]] bool device_drafts() const { return drafter_loaded; }
    void propose_slot(std::uint32_t slot, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability) {
        if (std::ranges::any_of(staged, [](std::uint32_t r) { return r != 0U; }))
            throw std::logic_error("propose over a staged window");
        proposed.emplace_back(slot, room);
        tokens.assign(room, 30U + slot);
        probability.assign(room, 0.5);
    }
    std::uint64_t restore_slot(std::uint32_t slot, std::span<const std::uint32_t> prompt) {
        const auto rows = std::min<std::uint64_t>(restore_rows, prompt.size());
        history.at(slot).assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(rows));
        return rows;
    }
    void capture_slot(std::uint32_t slot, std::span<const std::uint32_t> committed) {
        captured.push_back(slot * 100U + static_cast<std::uint32_t>(committed.size()));
    }
    [[nodiscard]] strix::serve::PrefillGroupCapacity prefill_group_capacity() const {
        strix::serve::PrefillGroupCapacity c;
        c.members = 3U;
        c.rows = 96U;
        return c;
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const { return rows > 64U ? 2U : 1U; }
    void prefill_slots(std::span<const strix::serve::CohortPrompt> members) {
        for (const auto& m : members) {
            prefill_slot(m.lane, m.tokens, m.first);
            grouped.push_back(m.lane);
        }
    }
    [[nodiscard]] bool samples_on_device() const { return true; }
    std::uint32_t sample_slot_row(std::uint32_t row, strix::TokenSampler&, std::uint64_t position) {
        return 500U + 10U * row + static_cast<std::uint32_t>(position);
    }
    void bind_slot(std::uint32_t slot, std::uint64_t id, std::span<const std::uint32_t> traits) {
        bound.push_back(slot * 1000U + static_cast<std::uint32_t>(id) * 10U + static_cast<std::uint32_t>(traits.size()));
    }
    void control(std::span<const std::uint32_t> words) { controls.insert(controls.end(), words.begin(), words.end()); }
};

// The round forms: one drafter pass for the round's lanes and the round's sampled rows in one call.
struct RoundHookDecoder : HookDecoder {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> round;  // slot, room of the last propose_slots
    std::vector<std::uint32_t> sampled_rows;
    bool in_round = true;
    void propose_slots(std::span<const strix::serve::CohortProposal> lanes) {
        if (std::ranges::any_of(staged, [](std::uint32_t r) { return r != 0U; }))
            throw std::logic_error("round proposal over a staged window");
        round.clear();
        for (const auto& p : lanes) round.emplace_back(p.lane, p.room);
    }
    [[nodiscard]] bool samples_in_round() const { return in_round; }
    void sample_slot_rows(std::span<strix::serve::CohortSample> rows) {
        for (auto& s : rows) {
            sampled_rows.push_back(s.lane);
            s.token = sample_slot_row(s.lane, *s.sampler, s.position);
        }
    }
};

// Prompt rows keep their role inside a mixed verify: FixedKvCohort hands the decoder the staged lanes that hold kept
// prompt-window rows (CohortGroup::prompt_window) for that staging call only, so a backend can route prompt rows as in
// a standalone prompt chunk while the generated rows of the same pass keep the verify route.
struct PromptRoleDecoder : MixedDecoder {
    std::vector<std::uint32_t> roles;                     // slots currently marked as prompt windows
    std::vector<std::vector<std::uint32_t>> stage_roles;  // roles seen by each staging call
    std::uint32_t marks = 0, clears = 0;
    void begin_prompt_window(unsigned slot) { history.at(slot).clear(); }
    void mark_prompt_windows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint8_t> marked) {
        roles.clear();
        if (lanes.empty()) {
            ++clears;
            return;
        }
        ++marks;
        if (marked.size() != lanes.size()) throw std::logic_error("prompt roles do not match the lanes");
        for (std::size_t i = 0; i < lanes.size(); ++i)
            if (marked[i] != 0U) roles.push_back(lanes[i].slot);
    }
    void stage_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top) {
        stage_roles.push_back(roles);
        MixedDecoder::stage_slot_rows(lanes, tokens, top);
    }
};

void test_prompt_window_roles() {
    auto decoder = std::make_unique<PromptRoleDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<PromptRoleDecoder> cohort(std::move(decoder), 64U, 12U, 4U);
    for (std::uint32_t lane = 0; lane < 3U; ++lane) {
        const std::uint32_t prompt[] = {31U + lane, 32U, 33U};
        cohort.prefill(lane, prompt, true);
    }
    check(cohort.begin_prompt_window(3U), "prompt roles: the decoder accepts a prompt window");
    // Two drafted lanes and a greedy one-row lane, then the kept prompt window of lane 3 (staged after them).
    CohortGroup groups[] = {{0U, 3U, false}, {1U, 1U, false}, {2U, 2U, false}, {3U, 4U, false}};
    groups[3].prompt_window = true;
    const std::uint32_t tokens[] = {30U, 35U, 34U, 30U, 31U, 32U, 40U, 41U, 42U, 43U};
    std::uint32_t top[10] = {};
    cohort.verify(groups, tokens, top);
    check(raw->passes == 1U && raw->stage_roles.size() == 1U &&
              raw->stage_roles.front() == std::vector<std::uint32_t>{3U},
          "prompt roles: only the prompt-window lane is marked when the pass is staged");
    check(raw->marks == 1U && raw->clears == 1U && raw->roles.empty(), "prompt roles: cleared after the staging call");
    const std::uint32_t keep[] = {1U, 1U, 1U, 4U};
    cohort.commit(keep);
    // A verify without a prompt window never marks roles (the default route, mixed windows off).
    const CohortGroup plain[] = {{0U, 2U, false}, {1U, 1U, false}};
    const std::uint32_t plain_tokens[] = {30U, 35U, 34U};
    std::uint32_t plain_top[3] = {};
    cohort.verify(plain, plain_tokens, plain_top);
    check(raw->passes == 2U && raw->stage_roles.back().empty() && raw->marks == 1U && raw->clears == 1U,
          "prompt roles: a verify without a prompt window leaves the roles untouched");
    const std::uint32_t plain_keep[] = {1U, 1U};
    cohort.commit(plain_keep);
}

// Supplied embedding rows decline the prompt-window route for their own lane only: a text lane admitted beside an
// image lane keeps the window the scheduler certified from max_window(lane).
struct PromptRoleSpliceDecoder : PromptRoleDecoder {
    static constexpr unsigned embed_width() { return 3U; }
    unsigned prefill_slot_spliced(unsigned lane, std::span<const unsigned> ids, bool first, bool,
                                  const strix::session::EmbedSplice&) {
        prefill_slot(lane, ids, first);
        return 0U;
    }
};

void test_prompt_window_beside_embedding_lane() {
    using namespace strix;
    session::EmbedInterner interner;
    session::EmbedRows rows;
    rows.digest[0] = 11U;
    rows.rows = 1U;
    rows.width = 3U;
    rows.real_token_id = 7U;
    rows.data = {1U, 2U, 3U};
    const auto lease = interner.intern(std::move(rows));
    auto table = std::make_shared<const session::EmbedTable>(std::vector{lease});
    auto decoder = std::make_unique<PromptRoleSpliceDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<PromptRoleSpliceDecoder> cohort(std::move(decoder), 64U, 12U, 4U);
    check(cohort.supports_embed_rows() && cohort.supports_prompt_windows(),
          "embedding lane: the decoder serves supplied rows and prompt windows");
    cohort.bind_lane_embeds(1U, table);
    for (std::uint32_t lane = 0; lane < 3U; ++lane) {
        const std::uint32_t prompt[] = {31U + lane, 32U, 33U};
        cohort.prefill_request(lane, prompt, true, {6U, 8U, lane != 1U});
    }
    check(cohort.supports_prompt_windows(), "embedding lane: the backend keeps its prompt-window capability");
    check(cohort.max_window(1U) == 1U && !cohort.begin_prompt_window(1U),
          "embedding lane: the image lane itself declines a prompt window");
    check(cohort.max_window(3U) == 4U && cohort.begin_prompt_window(3U),
          "embedding lane: a text lane beside it keeps its certified prompt window");
    // The round of test_prompt_window_roles, with the image lane on one target row.
    CohortGroup groups[] = {{0U, 3U, false}, {1U, 1U, false}, {2U, 2U, false}, {3U, 4U, false}};
    groups[3].prompt_window = true;
    const std::uint32_t tokens[] = {30U, 35U, 34U, 30U, 31U, 32U, 40U, 41U, 42U, 43U};
    std::uint32_t top[10] = {};
    cohort.verify(groups, tokens, top);
    check(raw->passes == 1U && raw->stage_roles.size() == 1U &&
              raw->stage_roles.front() == std::vector<std::uint32_t>{3U},
          "embedding lane: the text lane's prompt window is staged beside the image lane");
    const std::uint32_t keep[] = {1U, 1U, 1U, 4U};
    cohort.commit(keep);
    const auto image_ids = lease.ids();
    cohort.prefill_request(1U, image_ids, false, {6U, 8U, true});
    check(cohort.max_window(1U) == 4U && cohort.begin_prompt_window(1U),
          "embedding lane: completed image prefill restores prompt windows before release");
}

void test_round_slot_hooks() {
    // Without the round hooks: CohortBackend defaults (no round sampling; the default sample_round = sample_final).
    {
        FixedKvCohort<HookDecoder> plain(std::make_unique<HookDecoder>(), 64U, 8U, 3U);
        check(!plain.samples_in_round(), "no sample_slot_rows: no round sampling");
    }
    auto decoder = std::make_unique<RoundHookDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<RoundHookDecoder> cohort(std::move(decoder), 64U, 8U, 3U);
    const strix::serve::CohortProposal asks[] = {{2U, 3U}, {0U, 1U}};
    const CohortGroup window[] = {{1U, 3U, false}, {0U, 1U}};
    const std::uint32_t window_tokens[] = {50U, 51U, 52U, 53U};
    std::uint32_t window_top[4] = {};
    cohort.verify(window, window_tokens, window_top);
    cohort.propose_round(asks);
    check(raw->discarded == 1U, "a round proposal discards an unresolved staged window first");
    check(raw->round == std::vector<std::pair<std::uint32_t, std::uint32_t>>{{2U, 3U}, {0U, 1U}},
          "propose_round forwards every (slot, room) in order");

    // Round sampling: entries name the lanes; the decoder sees the score rows of the pending window.
    const CohortGroup ones[] = {{1U, 1U}, {0U, 1U}};
    const std::uint32_t one_tokens[] = {40U, 41U};
    std::uint32_t one_top[2] = {};
    cohort.verify(ones, one_tokens, one_top);
    strix::TokenSamplingPolicy policy;
    policy.temperature = 0.7f;
    strix::TokenSampler a(policy, strix::TokenSamplerOptions{}), b(policy, strix::TokenSamplerOptions{});
    check(cohort.samples_in_round(), "sample_slot_rows: round sampling");
    strix::serve::CohortSample samples[] = {{0U, &a, 3U, 0U}, {1U, &b, 4U, 0U}};
    cohort.sample_round(samples);
    check(raw->sampled_rows == std::vector<std::uint32_t>{1U, 0U}, "the decoder samples the lanes' window rows");
    check(samples[0].token == cohort.sample_final(0U, a, 3U) && samples[1].token == cohort.sample_final(1U, b, 4U),
          "each entry's id is sample_final's");
    strix::serve::CohortSample outside[] = {{2U, &a, 3U, 0U}};
    check(throws([&] { cohort.sample_round(outside); }), "a lane outside the window is refused");
    const std::uint32_t keep_ones[] = {1U, 1U};
    cohort.commit(keep_ones);
    raw->in_round = false;
    check(!cohort.samples_in_round(), "the decoder may decline round sampling at run time");
}

// Emits-first decoder offering the group pass: grouping stays off on that route.
struct EmitsGroupDecoder : EmitsGreedyDecoder {
    [[nodiscard]] strix::serve::PrefillGroupCapacity prefill_group_capacity() const {
        strix::serve::PrefillGroupCapacity c;
        c.members = 4U;
        return c;
    }
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t) const { return 1U; }
    void prefill_slots(std::span<const strix::serve::CohortPrompt>) {}
};

void test_optional_slot_hooks() {
    // A decoder without the hooks keeps every CohortBackend default.
    {
        FixedKvCohort<GreedyDecoder> plain(std::make_unique<GreedyDecoder>(), 64U, 4U, 2U);
        const std::uint32_t prompt[] = {1U, 2U, 3U};
        check(!plain.device_drafts(), "no propose_slot: no device drafts");
        check(plain.restore(0U, prompt) == 0U, "no restore_slot: nothing restored");
        check(plain.prompt_group_capacity().members < 2U, "no prefill_slots: no grouping");
        check(!plain.samples_on_device(), "no sample_slot_row: host sampling");
        check(!throws([&] { plain.release(1U); }), "release without release_slot is bookkeeping only");
    }
    auto decoder = std::make_unique<HookDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<HookDecoder> cohort(std::move(decoder), 64U, 8U, 3U);
    const std::uint32_t prompt[] = {31U, 32U, 33U, 34U};

    // Retained prefixes: the decoder's rows, never the whole prompt (the last row is a prefill call's).
    raw->restore_rows = 2U;
    check(cohort.restore(0U, prompt) == 2U, "restore returns the decoder's rows");
    raw->restore_rows = 4U;
    check(throws([&] { (void)cohort.restore(0U, prompt); }), "a restore of the whole prompt is refused");
    const std::uint32_t committed[] = {1U, 2U, 3U, 4U, 5U};
    cohort.capture(2U, committed);
    check(raw->captured == std::vector<std::uint32_t>{205U}, "capture forwards the slot and its committed ids");

    // Per-request words and control messages.
    const std::uint32_t traits[] = {9U, 9U};
    cohort.bind_lane(1U, 4U, traits);
    const std::uint32_t words[] = {77U, 78U};
    cohort.control(words);
    check(raw->bound == std::vector<std::uint32_t>{1042U}, "bind_lane forwards slot, request id and traits");
    check(raw->controls == std::vector<std::uint32_t>{77U, 78U}, "control forwards the words");

    // Grouped prompts on the plain prefill route.
    check(cohort.prompt_group_capacity().members == 3U && cohort.prompt_group_capacity().rows == 96U,
          "group capacity is the decoder's");
    check(cohort.prompt_route_class(100U) == 2U && cohort.prompt_route_class(10U) == 1U, "route class is the decoder's");
    const strix::serve::CohortPrompt members[] = {{0U, std::span(prompt).first(2), true},
                                                  {1U, std::span(prompt).first(3), true}};
    cohort.prefill_group(members);
    check(raw->grouped == std::vector<std::uint32_t>{0U, 1U}, "one group pass over the members");
    check(raw->history[1] == std::vector<std::uint32_t>{31U, 32U, 33U}, "a member's state is its prompt");

    // Device drafts, and the run-time decline.
    check(cohort.device_drafts(), "propose_slot: device drafts");
    std::vector<std::uint32_t> drafts;
    std::vector<double> probability;
    cohort.propose(1U, 3U, drafts, probability);
    check(raw->proposed.size() == 1U && raw->proposed[0] == std::pair<std::uint32_t, std::uint32_t>{1U, 3U} &&
              drafts == std::vector<std::uint32_t>(3U, 31U) && probability.size() == 3U,
          "propose forwards slot and room, returns the decoder's drafts");
    raw->drafter_loaded = false;
    check(!cohort.device_drafts(), "a decoder without a loaded drafter declines device drafts");
    raw->drafter_loaded = true;

    // Device sampling reads the lane's row of the pending one-row window.
    const CohortGroup ones[] = {{1U, 1U}, {0U, 1U}};
    const std::uint32_t one_tokens[] = {40U, 41U};
    std::uint32_t one_top[2] = {};
    cohort.verify(ones, one_tokens, one_top);
    strix::TokenSamplingPolicy policy;
    policy.temperature = 0.7f;
    strix::TokenSampler sampler(policy, strix::TokenSamplerOptions{});
    check(cohort.samples_on_device(), "sample_slot_row: device sampling");
    check(cohort.sample_final(0U, sampler, 3U) == 513U, "sample_final samples the lane's row");
    check(throws([&] { (void)cohort.sample_final(2U, sampler, 3U); }), "a lane outside the window is refused");
    const std::uint32_t keep_ones[] = {1U, 1U};
    cohort.commit(keep_ones);

    // A release while a window is staged reaches the decoder only after the stage is resolved.
    const CohortGroup window[] = {{1U, 3U, false}, {0U, 1U}};
    const std::uint32_t window_tokens[] = {50U, 51U, 52U, 53U};
    std::uint32_t window_top[4] = {};
    cohort.verify(window, window_tokens, window_top);
    cohort.release(1U);
    check(raw->released.empty(), "release deferred while the lane's window is staged");
    const std::uint32_t keep_window[] = {2U, 1U};
    cohort.commit(keep_window);
    check(raw->released == std::vector<std::uint32_t>{1U}, "the deferred release follows the commit");
    check(raw->discarded == 1U, "the released lane's window was discarded, not kept");
    cohort.release(2U);
    check(raw->released == std::vector<std::uint32_t>{1U, 2U}, "with nothing staged a release is immediate");

    // A hook that may touch device state resolves a staged window first (as a prefill does).
    cohort.verify(window, window_tokens, window_top);
    cohort.propose(0U, 1U, drafts, probability);
    check(raw->discarded == 2U, "propose discards an unresolved staged window first");
    check(throws([&] { cohort.commit(keep_window); }), "no commit after the window was discarded");

    // Reading the already-bound weight identity preserves tentative state.
    cohort.bind_fixed_request_weights("sp4t");
    cohort.verify(window, window_tokens, window_top);
    check(std::string_view(cohort.request_weight_route(1U, 1U)) == "sp4t" && raw->discarded == 2U,
          "fixed weight route reports its image without discarding the staged window");
    cohort.commit(keep_window);

    cohort.bind_request_weights([](auto&, const auto&) { return "live"; }, true);
    cohort.verify(window, window_tokens, window_top);
    check(std::string_view(cohort.request_weight_route(1U, 1U)) == "live" && raw->discarded == 3U,
          "mutable weight route still retires the staged window before rebinding");

    // Emits-first: the group pass is not offered.
    FixedKvCohort<EmitsGroupDecoder> emits(std::make_unique<EmitsGroupDecoder>(), 64U, 4U, 2U);
    check(emits.prompt_group_capacity().members < 2U, "emits-first route: no grouped prompts");
    check(throws([&] { emits.prefill_group(members); }), "emits-first route: a group pass is refused");
}

void test_generation_and_split_capacity() {
    auto decoder = std::make_unique<LogitsDecoder>();
    auto* raw = decoder.get();
    FixedKvCohort<LogitsDecoder> cohort(std::move(decoder), 64U, 32U, 64U, {}, 64U);
    check(raw->allocated == 64U && cohort.rows_per_forward() == 32U && cohort.rows_per_round() == 64U,
          "physical pass and resident slots are independent");
    CohortGroup group{63U, 1U, true, 1U, 62U, 0U};
    const std::uint32_t token[] = {7U};
    std::uint32_t top[1] = {};
    const std::uint32_t one[] = {1U}, none[] = {0U};
    cohort.verify(std::span(&group, 1U), token, top);
    check(cohort.read_final_logits(63U)[1] == 63.0F, "highest logical slot can read its scores");
    check(throws([&] { cohort.commit(none); }), "legacy commit requires the anchor");
    cohort.commit_or_abort(none);
    cohort.release(63U);
    check(throws([&] { cohort.verify(std::span(&group, 1U), token, top); }), "retired generation refused");
    group.generation = 2U;
    cohort.verify(std::span(&group, 1U), token, top);
    cohort.commit(one);

    cohort.release(63U);
    cohort.prefill(63U, token, true);
    group.generation = 1U;  // a new scheduler starts its sequence numbering over
    cohort.verify(std::span(&group, 1U), token, top);
    cohort.commit(one);
}

// Generic phase programs on a decoder WITHOUT the co-forward trait (FixedKvCohort::set_phase_program): the step equals
// its programs called one by one, the first id of a prompt finished in the step survives the verify pass, and a
// released lane keeps no reply.
struct GenericFirstDecoder : GreedyDecoder {
    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool) {
        last_slots = {lane};
        return 500U + lane * 7U + tokens.back();
    }
};

void fixed_kv_generic_phase_programs() {
    const auto make = [] {
        auto cohort = std::make_unique<FixedKvCohort<GenericFirstDecoder>>(std::make_unique<GenericFirstDecoder>(), 64U,
                                                                           4U, 3U);
        cohort->set_phase_program({.enabled = true});
        const std::array<std::uint32_t, 2> seed{4U, 9U};
        cohort->prefill(0U, seed, true);
        (void)cohort->prefill_top(0U);
        const std::array<CohortGroup, 1> groups{{{0U, 1U}}};
        const std::array<std::uint32_t, 1> tokens{9U};
        std::array<std::uint32_t, 1> top{};
        cohort->verify(groups, tokens, top);
        cohort->commit(std::array<std::uint32_t, 1>{1U});
        return cohort;
    };
    auto solo = make(), step = make();
    check(step->forward_prompt_rows().phase_programs, "fixed KV generic: the phase program sets the step limits");
    const std::array<std::uint32_t, 3> prompt{3U, 1U, 4U};
    const std::array<strix::serve::CohortPrompt, 1> prompts{{{1U, prompt, true, 64U, true, 3U}}};
    const std::array<CohortGroup, 1> groups{{{0U, 1U}}};
    const std::array<std::uint32_t, 1> tokens{5U};
    const auto identity = strix::serve::phase_program_identity(*solo, *step, prompts, groups, tokens);
    check(identity.equal() && identity.step_firsts == std::vector<std::uint32_t>{500U + 7U + 4U},
          "fixed KV generic: step == solo programs, first id kept over the verify pass");
    check(step->prefill_top(1U) == 511U, "fixed KV generic: the kept first id serves before commit");
    step->commit(std::array<std::uint32_t, 1>{1U});
    step->release(1U);
    check(throws([&] { (void)step->prefill_top(1U); }), "fixed KV generic: a released lane keeps no reply");
    auto off = std::make_unique<FixedKvCohort<GenericFirstDecoder>>(std::make_unique<GenericFirstDecoder>(), 64U, 4U, 3U);
    check(!off->forward_prompt_rows().enabled() && !off->co_forward_prompt_eligible({}),
          "fixed KV generic: no phase program, no co-forward");
}

void fixed_kv_phase_programs_without_prefill_pick() {
    FixedKvCohort<GreedyDecoder> solo(std::make_unique<GreedyDecoder>(), 64U, 4U, 3U);
    auto engine = std::make_unique<GreedyDecoder>();
    auto* raw = engine.get();
    FixedKvCohort<GreedyDecoder> step(std::move(engine), 64U, 4U, 3U);
    step.set_phase_program({.enabled = true});
    check(step.forward_prompt_rows().phase_programs && !step.prefill_emits_first(),
          "fixed KV generic: plain prefill binds without changing its first-id contract");

    const std::array<std::uint32_t, 2> prompt{3U, 1U};
    const std::array<strix::serve::CohortPrompt, 1> prompts{{{1U, prompt, true, 64U, true, 3U}}};
    const std::array<CohortGroup, 1> anchor{{{0U, 1U}}};
    const std::array<std::uint32_t, 1> input{5U};
    std::array<std::uint32_t, 1> solo_top{}, step_top{};
    const std::array<std::uint32_t, 1> keep{1U};
    solo.prefill(1U, prompt, true);
    solo.verify(anchor, input, solo_top);
    step.verify_with_prompts(prompts, anchor, input, step_top);
    check(raw->prefilled == std::vector<std::uint32_t>{3U} && solo_top == step_top,
          "fixed KV generic: plain prompt and anchor use their solo entries");
    check(throws([&] { (void)step.prefill_top(1U); }), "fixed KV generic: plain prefill publishes no first id");
    solo.commit(keep);
    step.commit(keep);

    const std::array<CohortGroup, 1> first_decode{{{1U, 1U}}};
    const std::array<std::uint32_t, 1> last_prompt{4U};
    solo.verify(first_decode, last_prompt, solo_top);
    step.verify(first_decode, last_prompt, step_top);
    check(solo_top == step_top, "fixed KV generic: the last prompt token still supplies the first decode row");
    solo.commit(keep);
    step.commit(keep);
}

void test_fork_slot_and_shared_prefix() {
    using strix::serve::CohortConfig;
    using strix::serve::CohortDecoder;
    using strix::serve::CohortPrefixImage;
    using strix::serve::CohortRequest;
    using strix::serve::CohortBackend;
    using strix::session::RankState;

    auto next_id = [](const std::vector<std::uint32_t>& kv) -> std::uint32_t {
        std::uint32_t h = 2166136261U;
        for (const auto t : kv) {
            h ^= t + 17U;
            h *= 16777619U;
        }
        return (h % 97U) + 1U;
    };

    // 1. Direct decoder fork_slot + FixedKvCohort::fork_slot guards & fail-closed behavior.
    {
        struct ForkSlotDecoder {
            std::vector<std::vector<std::uint32_t>> slots;
            bool fork_enabled = true;
            unsigned fork_calls = 0;
            std::uint64_t prefill_rows = 0;
            std::function<std::uint32_t(const std::vector<std::uint32_t>&)> step;
            void allocate_slots(std::uint32_t lanes) { slots.assign(lanes, {}); }
            void prefill_slot(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
                if (first) slots.at(lane).clear();
                slots.at(lane).insert(slots.at(lane).end(), tokens.begin(), tokens.end());
                prefill_rows += tokens.size();
            }
            void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> tokens,
                              std::span<std::uint32_t> top) {
                for (std::size_t i = 0; i < lanes.size(); ++i) {
                    auto& kv = slots.at(lanes[i]);
                    kv.push_back(tokens[i]);
                    top[i] = step(kv);
                }
            }
            [[nodiscard]] bool supports_fork_slot() const { return fork_enabled; }
            bool fork_slot(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) {
                ++fork_calls;
                if (src >= slots.size() || dst >= slots.size() || slots[src].size() != rows) return false;
                slots[dst] = slots[src];
                return true;
            }
        };
        auto dec = std::make_unique<ForkSlotDecoder>();
        dec->step = next_id;
        auto* raw = dec.get();
        FixedKvCohort<ForkSlotDecoder> cohort(std::move(dec), 32U, 8U, 4U);
        check(cohort.supports_lane_fork(), "direct fork_slot: advertises supports_lane_fork");
        cohort.prefill(0U, std::array<std::uint32_t, 4>{1U, 2U, 3U, 4U}, true);

        // Bounds / capacity / state guards must fail closed without touching the decoder.
        check(!cohort.fork_slot(0U, 0U, 4U), "direct fork_slot: self-fork refused");
        check(!cohort.fork_slot(4U, 1U, 4U), "direct fork_slot: out-of-range src refused");
        check(!cohort.fork_slot(0U, 4U, 4U), "direct fork_slot: out-of-range dst refused");
        check(!cohort.fork_slot(0U, 1U, 0U), "direct fork_slot: zero rows refused");
        check(!cohort.fork_slot(0U, 1U, 32U), "direct fork_slot: rows >= context refused");
        check(raw->fork_calls == 0U, "direct fork_slot: guards fail closed before decoder call");

        raw->fork_enabled = false;
        check(!cohort.supports_lane_fork(), "direct fork_slot: supports_fork_slot()==false reflected");
        check(!cohort.fork_slot(0U, 1U, 4U) && raw->fork_calls == 0U,
              "direct fork_slot: disabled fork fails closed");

        raw->fork_enabled = true;
        check(!cohort.fork_slot(0U, 1U, 3U) && raw->fork_calls == 1U,
              "direct fork_slot: mismatched frontier fails closed");
        check(cohort.fork_slot(0U, 1U, 4U) && raw->fork_calls == 2U,
              "direct fork_slot: valid fork succeeds");
        check(raw->slots[1] == raw->slots[0], "direct fork_slot: destination slot holds shared KV prefix");
    }

    // 2. CoW paged-prefix fallback (capture_slot_prefix + restore_slot_prefix) under CohortDecoder.
    {
        struct CowImage final : CohortPrefixImage {
            std::shared_ptr<const std::vector<std::uint32_t>> shared_pages;
            std::uint64_t rows = 0;
        };
        struct PagedPrefixForkDecoder {
            std::vector<std::shared_ptr<const std::vector<std::uint32_t>>> cow_prefix;
            std::vector<std::vector<std::uint32_t>> suffix;
            std::uint32_t block_rows = 4U;
            unsigned captures = 0;
            unsigned restores = 0;
            std::uint64_t prefill_rows = 0;
            std::function<std::uint32_t(const std::vector<std::uint32_t>&)> step;
            void allocate_slots(std::uint32_t lanes) {
                cow_prefix.assign(lanes, {});
                suffix.assign(lanes, {});
            }
            [[nodiscard]] std::uint32_t paged_kv_block_rows() const { return block_rows; }
            std::vector<std::uint32_t> materialize(std::uint32_t lane) const {
                std::vector<std::uint32_t> full;
                if (cow_prefix.at(lane)) full = *cow_prefix[lane];
                full.insert(full.end(), suffix.at(lane).begin(), suffix.at(lane).end());
                return full;
            }
            void prefill_slot(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
                if (first) {
                    cow_prefix.at(lane).reset();
                    suffix.at(lane).clear();
                }
                suffix.at(lane).insert(suffix.at(lane).end(), tokens.begin(), tokens.end());
                prefill_rows += tokens.size();
            }
            void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> tokens,
                              std::span<std::uint32_t> top) {
                for (std::size_t i = 0; i < lanes.size(); ++i) {
                    suffix.at(lanes[i]).push_back(tokens[i]);
                    top[i] = step(materialize(lanes[i]));
                }
            }
            [[nodiscard]] std::unique_ptr<const CohortPrefixImage> capture_slot_prefix(
                std::uint32_t lane, std::uint64_t rows) {
                if (block_rows == 0U || rows == 0U || rows % block_rows != 0U) return {};
                const auto full = materialize(lane);
                if (full.size() != rows) return {};
                ++captures;
                auto img = std::make_unique<CowImage>();
                if (!cow_prefix[lane] || cow_prefix[lane]->size() != rows) {
                    cow_prefix[lane] = std::make_shared<const std::vector<std::uint32_t>>(full);
                    suffix[lane].clear();
                }
                img->shared_pages = cow_prefix[lane];
                img->rows = rows;
                return img;
            }
            bool restore_slot_prefix(std::uint32_t lane, std::uint64_t rows, const CohortPrefixImage& saved) {
                const auto* img = dynamic_cast<const CowImage*>(&saved);
                if (!img || img->rows != rows || !img->shared_pages) return false;
                ++restores;
                cow_prefix.at(lane) = img->shared_pages;
                suffix.at(lane).clear();
                return true;
            }
        };

        auto dec = std::make_unique<PagedPrefixForkDecoder>();
        dec->step = next_id;
        auto* raw = dec.get();
        FixedKvCohort<PagedPrefixForkDecoder> backend(std::move(dec), 64U, 8U, 4U);
        check(backend.supports_lane_fork(), "paged-prefix fork: advertises supports_lane_fork");
        raw->block_rows = 0U;
        check(!backend.supports_lane_fork(), "paged-prefix fork: disabled when paged_kv_block_rows()==0");
        raw->block_rows = 4U;

        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 64U;
        CohortDecoder scheduler(backend, cfg);
        auto boundary = std::make_shared<const std::size_t>(5U);  // aligns down to block_rows=4
        std::vector<std::vector<std::uint32_t>> reference;
        for (unsigned i = 0; i < 4U; ++i) {
            CohortRequest req;
            req.id = i + 1U;
            req.prompt = {10U, 20U, 30U, 40U, 50U, i + 1U, 99U};
            req.max_tokens = 6U;
            auto solo_dec = std::make_unique<PagedPrefixForkDecoder>();
            solo_dec->step = next_id;
            FixedKvCohort<PagedPrefixForkDecoder> solo_backend(std::move(solo_dec), 64U, 8U, 1U);
            CohortDecoder solo(solo_backend, cfg);
            solo.submit(req);
            solo.run();
            reference.push_back(solo.take_finished().at(0).ids);
            req.fork_frontier = boundary;
            scheduler.submit(req);
        }
        scheduler.run();
        const auto results = scheduler.take_finished();
        check(results.size() == 4U, "paged-prefix fork: all 4 siblings complete");
        check(raw->captures == 3U && raw->restores == 3U,
              "paged-prefix fork: 3 siblings fork via CoW paged prefix helper");
        // Leader prefills 6 rows (prompt.size()-1); each of 3 siblings prefills only 2 suffix rows (6 - 4).
        check(raw->prefill_rows == 6U + 3U * 2U,
              "paged-prefix fork: zero redundant prefill of 4 shared prefix rows (" +
                  std::to_string(raw->prefill_rows) + ")");
        for (const auto& r : results) {
            check(r.error.empty() && r.ids == reference.at(r.id - 1U),
                  "paged-prefix fork: sibling output ids match solo");
        }
        // CoW sharing: all 4 slots hold the exact same shared_ptr buffer for the 4-row prefix.
        check(raw->cow_prefix[0] != nullptr && raw->cow_prefix[1] == raw->cow_prefix[0] &&
                  raw->cow_prefix[2] == raw->cow_prefix[0] && raw->cow_prefix[3] == raw->cow_prefix[0],
              "paged-prefix fork: all siblings share CoW prefix buffer");
        // Unaligned direct fork fails closed.
        check(!backend.fork_slot(0U, 1U, 3U), "paged-prefix fork: unaligned rows fail closed");
    }

    // 3. Lane-state fallback (capture_slot_state + restore_slot_state) under CohortDecoder.
    {
        struct LaneStateForkDecoder {
            std::vector<std::vector<std::uint32_t>> slots;
            bool state_supported = true;
            bool throw_runtime_on_capture = false;
            bool throw_bad_alloc_on_capture = false;
            bool throw_device_oom_on_capture = false;
            std::uint64_t prefill_rows = 0;
            unsigned captures = 0;
            unsigned restores = 0;
            std::function<std::uint32_t(const std::vector<std::uint32_t>&)> step;
            void allocate_slots(std::uint32_t lanes) { slots.assign(lanes, {}); }
            void prefill_slot(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
                if (first) slots.at(lane).clear();
                slots.at(lane).insert(slots.at(lane).end(), tokens.begin(), tokens.end());
                prefill_rows += tokens.size();
            }
            void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> tokens,
                              std::span<std::uint32_t> top) {
                for (std::size_t i = 0; i < lanes.size(); ++i) {
                    auto& kv = slots.at(lanes[i]);
                    kv.push_back(tokens[i]);
                    top[i] = step(kv);
                }
            }
            [[nodiscard]] bool slot_state_supported() const { return state_supported; }
            [[nodiscard]] bool decode_rows_reusable() const { return false; }
            [[nodiscard]] RankState capture_slot_state(std::uint32_t lane, std::uint64_t rows,
                                                       CohortBackend::LaneStatePurpose) {
                if (throw_bad_alloc_on_capture)
                    throw std::bad_alloc();
                if (throw_device_oom_on_capture)
                    throw strix::DeviceAllocationError("device malloc: out of memory", 2);
                if (throw_runtime_on_capture)
                    throw std::runtime_error("backend capture state unavailable");
                if (slots.at(lane).size() != rows)
                    throw std::invalid_argument("lane state frontier mismatch");
                ++captures;
                auto copy = std::make_shared<std::vector<std::uint32_t>>(slots[lane]);
                return {copy, copy->size() * sizeof(std::uint32_t)};
            }
            [[nodiscard]] bool restore_slot_state(std::uint32_t lane, const RankState& state, std::uint64_t rows) {
                const auto* copy = static_cast<const std::vector<std::uint32_t>*>(state.owner.get());
                if (!copy || copy->size() != rows) return false;
                ++restores;
                slots.at(lane) = *copy;
                return true;
            }
        };

        auto dec = std::make_unique<LaneStateForkDecoder>();
        dec->step = next_id;
        auto* raw = dec.get();
        FixedKvCohort<LaneStateForkDecoder> backend(std::move(dec), 64U, 8U, 3U);
        check(backend.supports_lane_fork(), "lane-state fork: advertises supports_lane_fork");
        raw->state_supported = false;
        check(!backend.supports_lane_fork(), "lane-state fork: disabled when slot_state_supported()==false");
        raw->state_supported = true;

        CohortConfig cfg;
        cfg.context_draft = false;
        cfg.prompt_slice = 64U;
        CohortDecoder scheduler(backend, cfg);
        auto boundary = std::make_shared<const std::size_t>(4U);
        std::vector<std::vector<std::uint32_t>> reference;
        for (unsigned i = 0; i < 3U; ++i) {
            CohortRequest req;
            req.id = i + 1U;
            req.prompt = {5U, 6U, 7U, 8U, i + 10U, 42U};
            req.max_tokens = 5U;
            auto solo_dec = std::make_unique<LaneStateForkDecoder>();
            solo_dec->step = next_id;
            FixedKvCohort<LaneStateForkDecoder> solo_backend(std::move(solo_dec), 64U, 8U, 1U);
            CohortDecoder solo(solo_backend, cfg);
            solo.submit(req);
            solo.run();
            reference.push_back(solo.take_finished().at(0).ids);
            req.fork_frontier = boundary;
            scheduler.submit(req);
        }
        scheduler.run();
        const auto results = scheduler.take_finished();
        check(results.size() == 3U && raw->captures == 2U && raw->restores == 2U,
              "lane-state fork: 2 siblings fork from leader");
        // Leader prefills 5 rows; 2 siblings prefill 1 suffix row each.
        check(raw->prefill_rows == 5U + 2U * 1U,
              "lane-state fork: zero redundant prefill of shared prefix (" +
                  std::to_string(raw->prefill_rows) + ")");
        for (const auto& r : results) {
            check(r.error.empty() && r.ids == reference.at(r.id - 1U),
                  "lane-state fork: sibling output ids match solo");
        }
        // Incompatible frontier throws std::invalid_argument inside capture_slot_state -> fails closed.
        check(!backend.fork_slot(0U, 1U, 2U), "lane-state fork: mismatched frontier fails closed");

        // Backend std::runtime_error (e.g. Ernie/DS41) inside capture_slot_state must also fail closed
        // and let CohortDecoder fall back to cold prefill instead of failing the follower request.
        raw->throw_runtime_on_capture = true;
        check(!backend.fork_slot(0U, 1U, 4U), "lane-state fork: std::runtime_error fails closed");
        raw->throw_runtime_on_capture = false;
        // Host std::bad_alloc and DeviceAllocationError (device OOM) must propagate, never silently swallow.
        raw->throw_bad_alloc_on_capture = true;
        bool caught_bad_alloc = false;
        try { (void)backend.fork_slot(0U, 1U, 4U); } catch (const std::bad_alloc&) { caught_bad_alloc = true; }
        check(caught_bad_alloc, "lane-state fork: std::bad_alloc propagates");
        raw->throw_bad_alloc_on_capture = false;
        raw->throw_device_oom_on_capture = true;
        bool caught_device_oom = false;
        try { (void)backend.fork_slot(0U, 1U, 4U); } catch (const strix::DeviceAllocationError&) { caught_device_oom = true; }
        check(caught_device_oom, "lane-state fork: DeviceAllocationError propagates");
        raw->throw_device_oom_on_capture = false;
        raw->throw_runtime_on_capture = true;
        auto boundary2 = std::make_shared<const std::size_t>(4U);
        for (unsigned i = 0; i < 2U; ++i) {
            CohortRequest req;
            req.id = 100U + i;
            req.prompt = {5U, 6U, 7U, 8U, i + 10U, 42U};
            req.max_tokens = 5U;
            req.fork_frontier = boundary2;
            scheduler.submit(req);
        }
        scheduler.run();
        const auto fallback_results = scheduler.take_finished();
        check(fallback_results.size() == 2U, "lane-state fork runtime_error: both siblings complete");
        for (const auto& r : fallback_results) {
            check(r.error.empty() && r.ids == reference.at(r.id - 100U),
                  "lane-state fork runtime_error: cold fallback matches solo without error");
        }
        raw->throw_runtime_on_capture = false;
    }
}

int main() {
    test_fork_slot_and_shared_prefix();
    fixed_kv_generic_phase_programs();
    fixed_kv_phase_programs_without_prefill_pick();
    test_settle_releases_startup_drafter_lanes();
    test_prefill_arena_fence_error();
    test_shared_prefill_arena();
    test_group_prefill_arena();
    test_generation_and_split_capacity();
    test_optional_slot_hooks();
    test_round_slot_hooks();
    test_prompt_tail();
    test_geometry();
    test_co_forward();
    test_phase_programs();
    test_greedy_window();
    test_sampled_logits();
    test_score_reads();
    test_unannotated_groups_read();
    test_embedding_rows();
    test_prefill_emits_first();
    test_prefill_route_selected();
    test_prompt_group();
    test_verify_windows();
    test_window_prewarm_budget();
    test_cohort_prewarm_budget();
    test_mixed_prewarm_receipt();
    test_classic_window_and_companion_scores();
    test_lane_binding();
    test_mixed_switches_default_off();
    test_prompt_window_roles();
    test_prompt_window_beside_embedding_lane();
    test_mixed_pass();
    test_mixed_scores();
    test_request_score_readers();
    test_retained_scores();
    test_selective_scored_verify();
    if (failures != 0) {
        std::fprintf(stderr, "fixed-kv-cohort: %d failures\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("fixed-kv-cohort: PASS\n");
    return EXIT_SUCCESS;
}
