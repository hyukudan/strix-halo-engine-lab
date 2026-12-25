// Host-only tests for the shared KV home of a cohort (strix/serve/cohort_lane_store.hpp) over a fake engine whose
// lane state is its committed context. Invariant: a request that restores a retained prefix, a progress checkpoint or a
// named complete turn emits exactly the ids of its cold solo run and prefills only the rows it did not restore; a
// declined restore leaves the lane fresh, a throwing one fails only that request; without a home the decoder makes
// the round-1 backend calls (restore / capture) and never touches lane state.
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/http_client.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/lane_state_file.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include "strix/serve/conversation_lane_cache.hpp"
#include "strix/serve/prefix_route_hash.hpp"
#include "strix/serve/replica_proxy.hpp"
#include "strix/serve/replica_router.hpp"
#include "strix/session/checkpoint_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace strix::serve;
namespace session = strix::session;

namespace {

int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

constexpr std::uint32_t kVocab = 31;

std::uint32_t next_id(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const auto parity = static_cast<std::uint32_t>(ctx.size() % 2U);  // the position enters: a wrong row count shows
    return (a * 7U + 3U + parity * (a % 3U)) % kVocab;
}

std::vector<std::uint32_t> solo(const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens,
                                const std::vector<std::uint32_t>& stop = {}) {
    std::vector<std::uint32_t> ctx = prompt, out;
    while (out.size() < max_tokens) {
        const std::uint32_t t = next_id(ctx);
        out.push_back(t);
        ctx.push_back(t);
        if (std::find(stop.begin(), stop.end(), t) != stop.end()) break;
    }
    return out;
}

using Rows = std::vector<std::uint32_t>;

class LaneBackend final : public CohortBackend {
public:
    explicit LaneBackend(std::uint32_t lanes) : ctx_(lanes) {}
    std::uint32_t lanes() const override { return static_cast<std::uint32_t>(ctx_.size()); }
    std::uint32_t rows_per_forward() const override { return 16; }
    std::uint32_t max_positions() const override { return 300000; }
    bool prefill_emits_first() const override { return whole; }
    bool supports_final_logits() const override { return whole; }
    PromptLeafPlan prompt_leaf_plan() const override { return {generation, kVocab}; }
    std::uint32_t prefill_top(std::uint32_t lane) override {
        ++top_reads;
        return next_id(ctx_.at(lane));
    }
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        ++score_reads;
        Rows state = ctx_.at(lane);
        for (const auto& [slot, rows] : window_)
            if (slot == lane) state.insert(state.end(), rows.begin(), rows.end());
        scores_.assign(kVocab, -0.5F);
        scores_[next_id(state)] = 0.125F;
        return scores_;
    }
    bool whole = false;
    std::uint64_t generation = 1U, top_reads = 0, score_reads = 0;
    std::vector<float> scores_;
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(window_.empty(), "prefill with an open window");
        if (first) check(ctx_.at(lane).empty(), "a first prefill into a used lane");
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
        prompt_rows += tokens.size();
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(window_.empty(), "verify with an open window");
        std::size_t base = 0;
        for (const auto& g : groups) {
            Rows c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c);
            }
            window_.push_back({g.lane, Rows(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                            tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            base += g.rows;
        }
    }
    void commit(std::span<const std::uint32_t> accept) override {
        check(accept.size() == window_.size(), "one keep count per group");
        for (std::size_t g = 0; g < window_.size(); ++g) {
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + accept[g]);
        }
        window_.clear();
    }
    void release(std::uint32_t lane) override { ctx_.at(lane).clear(); }
    // round-1 retained prefixes: counted only (the decoder with a home must never call them)
    std::uint64_t restore(std::uint32_t, std::span<const std::uint32_t>) override {
        ++own_restores;
        return 0;
    }
    void capture(std::uint32_t, std::span<const std::uint32_t>) override { ++own_captures; }
    // lane state: the committed context itself
    bool lane_state_supported() const override { return true; }
    session::RankState capture_lane(std::uint32_t lane, std::uint64_t rows, LaneStatePurpose purpose) override {
        check(window_.empty(), "lane capture with an open window");
        if (fail_capture) throw std::runtime_error("capture failed");
        const auto limit = purpose == LaneStatePurpose::prompt ? reuse_limit : UINT64_MAX;
        const auto expected = std::min<std::uint64_t>(ctx_.at(lane).size(), limit);
        check(rows == expected || (alignment > 1U && rows < expected),
              "capture covers the compatible committed rows or a certified positional prefix");
        ++captures[static_cast<std::uint32_t>(purpose)];
        auto copy = std::make_shared<const Rows>(ctx_[lane].begin(),
                                                  ctx_[lane].begin() + static_cast<std::ptrdiff_t>(rows));
        return {copy, copy->size() * sizeof(std::uint32_t)};
    }
    bool restore_lane(std::uint32_t lane, const session::RankState& state, std::uint64_t rows) override {
        check(ctx_.at(lane).empty(), "restore into a used lane");
        if (decline) return false;
        if (fail) throw std::runtime_error("device copy failed");
        const auto& rows_kept = *static_cast<const Rows*>(state.owner.get());
        check(rows <= rows_kept.size(), "restored rows within the snapshot's rows");
        ctx_[lane].assign(rows_kept.begin(), rows_kept.begin() + static_cast<std::ptrdiff_t>(rows));
        ++restores;
        return true;
    }
    bool decode_rows_reusable() const override { return reusable; }
    std::uint64_t alignment = 1U, prefilled = 0U;
    std::uint64_t lane_restore_alignment() const override { return alignment; }
    std::uint64_t lane_prefill_rows(const session::RankState&) const override { return prefilled; }
    std::uint64_t lane_reuse_limit(std::uint32_t) const override { return reuse_limit; }
    std::uint64_t reuse_limit = UINT64_MAX;
    // lane state files: the rows as little-endian words in the shared file body
    bool lane_state_files() const override { return true; }
    bool lane_state_files_async_safe() const override { return async_save_safe; }
    void save_lane_state(const session::RankState& state, const std::string& file) override {
        if (on_save_lane_state) on_save_lane_state(file);
        const auto& rows = *static_cast<const Rows*>(state.owner.get());
        std::vector<std::uint8_t> bytes(rows.size() * sizeof(std::uint32_t));
        if (!rows.empty()) std::memcpy(bytes.data(), rows.data(), bytes.size());
        lane_state_file::write(file, "fake-lane-rows-v1", bytes);
        saves.fetch_add(1, std::memory_order_relaxed);
        if (fail_save) throw std::runtime_error("device read-back failed");  // after the share reached the disk
    }
    std::optional<std::vector<LaneStateFileDigest>> save_lane_state_digested(
        const session::RankState& state, const std::string& file) override {
        if (!use_digested_io) return CohortBackend::save_lane_state_digested(state, file);
        if (on_save_lane_state) on_save_lane_state(file);
        const auto& rows = *static_cast<const Rows*>(state.owner.get());
        std::vector<std::uint8_t> bytes(rows.size() * sizeof(std::uint32_t));
        if (!rows.empty()) std::memcpy(bytes.data(), rows.data(), bytes.size());
        const auto d = lane_state_file::write_digested(file, "fake-lane-rows-v1", bytes);
        saves.fetch_add(1, std::memory_order_relaxed);
        if (fail_save) throw std::runtime_error("device read-back failed");
        return std::vector<LaneStateFileDigest>{{file, d.bytes, d.fnv}};
    }
    session::RankState load_lane_state(const std::string& file) override {
        if (on_load_lane_state) on_load_lane_state(file);
        const auto bytes = lane_state_file::read(file, "fake-lane-rows-v1");
        if (on_after_load_lane_state) on_after_load_lane_state(file);
        auto rows = std::make_shared<Rows>(bytes.size() / sizeof(std::uint32_t));
        if (!bytes.empty()) std::memcpy(rows->data(), bytes.data(), bytes.size());
        ++loads;
        const auto reported_bytes = load_bytes_override != 0U ? load_bytes_override : static_cast<std::uint64_t>(bytes.size());
        return {std::shared_ptr<const Rows>(std::move(rows)), reported_bytes};
    }
    bool load_lane_state_verified(
        const std::string& file, std::span<const LaneStateFileDigest> expected, session::RankState& out) override {
        if (!use_digested_io || expected.size() != 1U || expected.front().path != file) return false;
        if (on_load_lane_state) on_load_lane_state(file);
        const auto bytes = lane_state_file::read_verified(
            file, "fake-lane-rows-v1", expected.front().bytes, expected.front().fnv);
        if (on_after_load_lane_state) on_after_load_lane_state(file);
        auto rows = std::make_shared<Rows>(bytes.size() / sizeof(std::uint32_t));
        if (!bytes.empty()) std::memcpy(rows->data(), bytes.data(), bytes.size());
        ++loads;
        const auto reported_bytes = load_bytes_override != 0U ? load_bytes_override : static_cast<std::uint64_t>(bytes.size());
        out = session::RankState{std::shared_ptr<const Rows>(std::move(rows)), reported_bytes};
        return true;
    }
    std::atomic<int> saves{0};
    int loads = 0;
    bool fail_save = false;
    bool async_save_safe = true;
    bool use_digested_io = true;
    std::uint64_t load_bytes_override = 0U;
    std::function<void(const std::string&)> on_save_lane_state;
    std::function<void(const std::string&)> on_load_lane_state;
    std::function<void(const std::string&)> on_after_load_lane_state;
    std::mutex discard_mutex;
    std::vector<std::pair<std::string, std::string>> discarded;
    void discard_lane_state_generation(const std::string& directory, std::string_view gen) override {
        std::lock_guard<std::mutex> lock(discard_mutex);
        discarded.emplace_back(directory, std::string(gen));
    }

    bool reusable = false, decline = false, fail = false, fail_capture = false;
    std::uint64_t prompt_rows = 0, own_restores = 0, own_captures = 0, restores = 0;
    std::map<std::uint32_t, std::uint64_t> captures;

private:
    std::vector<Rows> ctx_;
    std::vector<std::pair<std::uint32_t, Rows>> window_;
};

CohortRequest request(std::uint64_t id, Rows prompt, std::uint32_t max_tokens) {
    CohortRequest r;
    r.id = id;
    r.prompt = std::move(prompt);
    r.max_tokens = max_tokens;
    return r;
}

Rows prompt_of(std::uint32_t len, std::uint32_t seed) {
    Rows p;
    for (std::uint32_t k = 0; k < len; ++k) p.push_back((seed * 13U + k * 5U + 1U) % kVocab);
    return p;
}

CohortResult run_one(CohortDecoder& dec, CohortRequest r) {
    const auto id = r.id;
    dec.submit(std::move(r));
    dec.run();
    for (auto& res : dec.take_finished())
        if (res.id == id) return res;
    throw std::runtime_error("request did not finish");
}

CohortRetention retention(bool turns) {
    CohortRetention ret;
    ret.identity = {"fake-model", "exact", "fake-lane-rows-v1", 1};
    ret.policy.max_entries = 8;
    ret.policy.max_bytes = 1U << 20;
    ret.policy.completed_turns = turns;
    return ret;
}

CohortConfig config(CohortLaneHome* home) {
    CohortConfig cfg;
    cfg.prompt_slice = 8;
    cfg.context_draft = false;
    cfg.lane_home = home;
    return cfg;
}

void test_positional_prefix() {
    CohortPrefillPrefix prefix;
    Rows tokens(8193U, 17U);
    prefix.reset(8192U, 3U);
    prefix.capture(tokens, 4096U);
    for (unsigned n : {1U, 4095U, 4096U, 4097U, 8192U, 8193U}) {
        const auto prompt = std::span(tokens).first(n);
        check(prefix.match(prompt, 4096U, 3U, false) == (n - 1U) / 4096U * 4096U, "leave a prompt anchor");
    }
    check(!prefix.match(tokens, 4096U, 4U, false) && !prefix.match(tokens, 4096U, 3U, true) &&
          !prefix.match(tokens, 0U, 3U, false), "different regime, required taps and disabled reuse all miss");
    tokens[5120] = 4U;
    check(prefix.match(tokens, 4096U, 3U, false) == 4096U, "divergent suffix cuts at the last complete chunk");
    prefix.reset(4095U, 3U);
    check(!prefix.match(tokens, 4096U, 3U, false), "new occupant invalidates resident ids");
    prefix.capture(tokens, 4096U);
    check(!prefix.match(tokens, 4096U, 3U, false), "decode cannot finish an aligned prefill chunk");
}

void test_fixed_prefill_budget() {
    const auto p = prompt_of(11U, 3U);
    // Eight aligned rows, four bytes of state and four of token index per row.
    for (const auto budget : {63U, 64U}) {
        LaneBackend be(1);
        be.alignment = 8U;
        auto ret = retention(false);
        ret.fixed_prefill_row_bytes = sizeof(std::uint32_t);
        ret.policy.max_bytes = budget;
        CohortLaneStore home(be, ret);
        auto first = request(1U, p, 2U);
        check(home.admit(0U, first) == 0U, "fresh positional lane");
        be.prefill(0U, p, true);
        home.prompt_read(0U, first, std::span(p).first(7U));
        check(be.captures.empty(), "no host export below the restore alignment");
        home.prompt_read(0U, first, p);
        home.retire(0U, first, p, true);
        be.release(0U);
        check(be.captures.empty() == (budget < 64U), "oversize prompt refused before exporting any state");
        check(home.stats().bytes == (budget == 64U ? 64U : 0U), "charge only the aligned prefix and its ids");
        check(home.admit(0U, request(2U, p, 2U)) == (budget == 64U ? 8U : 0U), "aligned prefix replay");
    }
    // A turn with a very large declared capacity and a small actual payload.
    // Even a full token match may include rows written by decode.
    LaneBackend be(1);
    be.alignment = 4U;
    be.prefilled = 7U;
    auto ret = retention(true);
    ret.fixed_prefill_row_bytes = sizeof(std::uint32_t);
    CohortLaneStore home(be, ret);
    auto turn = std::make_shared<CohortTurn>();
    turn->metadata = {"bounded", "chat", "one-node", ""};
    turn->max_state_bytes = 1ULL << 32U;
    auto first = request(1U, Rows(p.begin(), p.begin() + 7), 2U);
    first.turn = turn;
    check(!home.admit(0U, first), "first named request is cold");
    be.prefill(0U, std::span(p).first(8U), true);
    home.retire(0U, first, std::span(p).first(8U), true);
    be.release(0U);
    check(home.stats().turn_admitted == 1U, "named turn charged for occupied rows");
    auto next = request(2U, p, 2U);
    next.turn = turn;
    check(home.admit(0U, next) == 4U, "matching decoded tail cannot hide an earlier legal prefill");
}

void test_prompt_leaf_replay() {
    LaneBackend backend(2);
    backend.whole = true;
    auto policy = retention(false);
    policy.policy.max_bytes = 16U << 20;
    CohortLaneStore home(backend, policy);
    auto cfg = config(&home);
    cfg.prompt_leaf_replay = true;
    cfg.prompt_slice = 8192;
    CohortDecoder decoder(backend, cfg);
    auto r = request(1, prompt_of(262144, 9), 4);
    r.cache_conversation = "tenant";
    const auto cold = run_one(decoder, r);
    check(cold.ids == solo(r.prompt, 4) && !cold.restored && home.stats().leaves_kept == 1,
          "whole: cold state and row published together");
    const auto reads = backend.score_reads;
    const auto tops = backend.top_reads;
    backend.scores_.assign(kVocab, 1000.0F);
    r.id++;
    const auto warm = run_one(decoder, r);
    check(warm.ids == cold.ids && warm.restored == r.prompt.size() && warm.leaf_replayed &&
          backend.prompt_rows == r.prompt.size(), "whole: no redundant forward or final prompt token");
    check(backend.score_reads == reads && backend.top_reads == tops, "whole: no stale backend scratch reads");
    r.retain = false;
    r.id++;
    r.sampling.temperature = 2.0F;
    r.sampling.seed = 123U;
    const auto sampled = run_one(decoder, r);
    r.reuse = false;
    r.id++;
    const auto control = run_one(decoder, r);
    check(sampled.leaf_replayed && !control.restored && sampled.ids == control.ids &&
          sampled.ids != cold.ids, "whole: current seeded decision and continuation match cold");
    r.reuse = true;
    r.sampling = {};
    auto miss = [&](CohortRequest changed, const char* label) {
        changed.id = ++r.id;
        const auto result = run_one(decoder, changed);
        check(!result.restored && !result.leaf_replayed && result.ids == solo(changed.prompt, 4), label);
    };
    auto changed = r;
    changed.prompt[12345] ^= 1U;
    miss(changed, "whole: literal middle token mismatch");
    changed = r;
    changed.prompt.back() ^= 1U;
    miss(changed, "whole: last token mismatch");
    changed = r;
    changed.cache_conversation = "other";
    miss(changed, "whole: scope mismatch");
    changed = r;
    changed.cache_template += "2";
    miss(changed, "whole: rendering mismatch");
    changed = r;
    changed.prompt_scores = true;
    miss(changed, "whole: prompt scoring needs fresh rows");
    backend.decline = true;
    miss(r, "whole: backend refusal starts cold");
    backend.decline = false;
    ++backend.generation;
    miss(r, "whole: changed plan epoch");
    --backend.generation;
    r.stop = {cold.ids.front()};
    r.id++;
    const auto stopped = run_one(decoder, r);
    check(stopped.leaf_replayed && stopped.ids.size() == 1 && stopped.finish == "stop",
          "whole: current stop policy applies on the cached first row");
    r.stop.clear();
    r.max_tokens = 1;
    auto other = request(++r.id, prompt_of(8192, 1), 1);
    const auto expected = run_one(decoder, other);
    other.id = ++r.id;
    ++r.id;
    decoder.submit(other);
    decoder.submit(r);
    decoder.run();
    const auto both = decoder.take_finished();
    check(both.size() == 2, "whole: simultaneous hits");
    for (const auto& result : both)
        check(result.leaf_replayed && result.ids.front() ==
              (result.id == other.id ? expected.ids.front() : cold.ids.front()),
              "whole: independent rows over slot turnover");
}
void test_no_home_is_round_one() {
    LaneBackend be(2);
    CohortDecoder dec(be, config(nullptr));
    const auto p = prompt_of(20, 1);
    auto r = run_one(dec, request(1, p, 6));
    check(r.error.empty() && r.ids == solo(p, 6), "no home: ids == solo");
    check(be.own_restores == 1 && be.own_captures == 1, "no home: the backend's own restore / capture, once each");
    check(be.captures.empty() && be.restores == 0, "no home: lane state untouched");
}

void test_prompt_checkpoint(bool reusable) {
    const std::string name = std::string("prompt mode (decode rows ") + (reusable ? "reusable" : "not reusable") + ")";
    LaneBackend be(2);
    be.reusable = reusable;
    CohortLaneStore home(be, retention(false));
    CohortDecoder dec(be, config(&home));
    const auto p = prompt_of(20, 2);
    auto a = run_one(dec, request(1, p, 6));
    check(a.error.empty() && a.ids == solo(p, 6) && a.restored == 0, name + ": first request == solo, cold");
    check(home.stats().checkpoints == 1, name + ": one progress checkpoint at the prompt boundary");
    check(home.stats().terminal_kept == (reusable ? 1U : 0U), name + ": prompt + reply kept only when reusable");
    check(be.own_restores == 0 && be.own_captures == 0, name + ": the backend's own prefix store is never used");
    // the follow-up: the first prompt, its reply, a new user turn
    Rows next = p;
    next.insert(next.end(), a.ids.begin(), a.ids.end());
    for (std::uint32_t k = 0; k < 5; ++k) next.push_back((k * 3U + 2U) % kVocab);
    const auto rows_before = be.prompt_rows;
    auto b = run_one(dec, request(2, next, 7));
    const std::uint64_t expect = reusable ? p.size() + a.ids.size() - 1U : p.size() - 1U;
    check(b.error.empty() && b.ids == solo(next, 7), name + ": restored request == solo");
    check(b.restored == expect, name + ": the longest retained prefix was restored");
    check(be.prompt_rows - rows_before == next.size() - 1U - b.restored, name + ": only the new rows were prefilled");
    check(home.stats().hits == 1 && home.stats().restored_rows == expect, name + ": hit accounting");
    // reuse off starts cold; retain off keeps nothing
    auto c = request(3, next, 7);
    c.reuse = false;
    c.retain = false;
    const auto entries = home.stats().entries;
    const auto checkpoints = home.stats().checkpoints;
    auto cr = run_one(dec, c);
    check(cr.restored == 0 && cr.ids == solo(next, 7), name + ": reuse off is cold, ids == solo");
    check(home.stats().entries == entries && home.stats().checkpoints == checkpoints, name + ": retain off keeps nothing");
}

void test_phase_bound() {
    LaneBackend backend(1);
    backend.reusable = true;
    backend.reuse_limit = 22U;
    CohortLaneStore home(backend, retention(false));
    CohortDecoder decoder(backend, config(&home));
    auto prompt = prompt_of(20, 2);
    const auto first = run_one(decoder, request(1U, prompt, 7U));
    check(first.error.empty() && first.ids == solo(prompt, 7), "cold run before phase-limited capture");
    prompt.insert(prompt.end(), first.ids.begin(), first.ids.end());
    prompt.push_back(4U);
    backend.reuse_limit = UINT64_MAX;
    const auto next = run_one(decoder, request(2U, prompt, 5U));
    check(next.error.empty() && next.restored == 22U && next.ids == solo(prompt, 5),
          "the token index and lane image end at the same phase-compatible row");
}

void test_prefixes_with_named_turns() {
    LaneBackend backend(2);
    backend.reusable = true;
    auto policy = retention(true);
    policy.prefixes_with_turns = true;
    CohortLaneStore home(backend, policy);
    CohortDecoder decoder(backend, config(&home));
    auto turn = std::make_shared<CohortTurn>();
    turn->metadata = {"c1", "chat-v1", "pair", ""};
    turn->max_state_bytes = 1U << 16;
    const auto prompt = prompt_of(18, 3);
    auto named = request(1, prompt, 6);
    named.turn = turn;
    const auto first = run_one(decoder, named);
    auto follow = prompt;
    follow.insert(follow.end(), first.ids.begin(), first.ids.end());
    follow.push_back(5U);
    const auto plain = run_one(decoder, request(2, follow, 5));
    check(plain.restored == 0 && plain.ids == solo(follow, 5), "named snapshots stay private");
    follow.push_back(6U);
    named = request(3, follow, 5);
    named.turn = turn;
    const auto next = run_one(decoder, named);
    check(next.restored > 0 && next.ids == solo(follow, 5) && home.stats().turn_hits == 1,
          "named continuation reuses its own turn");
    auto ordinary = follow;
    ordinary.push_back(7U);
    const auto reused = run_one(decoder, request(4, ordinary, 5));
    check(reused.restored > 0 && reused.ids == solo(ordinary, 5), "ordinary prefixes share the bounded turn store");
}

void test_named_turns() {
    LaneBackend be(2);
    be.reusable = true;
    CohortLaneStore home(be, retention(true));
    CohortDecoder dec(be, config(&home));
    const auto turn = [](const char* conversation) {
        auto t = std::make_shared<CohortTurn>();
        t->metadata = {conversation, "chat-v1", "one-node", ""};
        t->max_state_bytes = 1U << 16;
        return std::shared_ptr<const CohortTurn>(t);
    };
    const auto p = prompt_of(18, 3);
    auto first = request(1, p, 6);
    first.turn = turn("c1");
    auto a = run_one(dec, first);
    check(a.error.empty() && a.ids == solo(p, 6), "turns: first turn == solo");
    check(home.stats().turn_admitted == 1 && home.stats().checkpoints == 0, "turns: one sealed turn, no prompt entries");
    Rows next = p;
    next.insert(next.end(), a.ids.begin(), a.ids.end());
    for (std::uint32_t k = 0; k < 4; ++k) next.push_back((k * 7U + 5U) % kVocab);
    check(home.named(next, *turn("c1")) != nullptr && home.named(next, *turn("c2")) == nullptr,
          "turns: a named lookup sees only its own conversation");
    // another conversation, then an ordinary request: neither restores the turn
    auto other = request(2, next, 5);
    other.turn = turn("c2");
    auto o = run_one(dec, other);
    check(o.restored == 0 && o.ids == solo(next, 5), "turns: another conversation starts cold");
    auto plain = run_one(dec, request(3, next, 5));
    check(plain.restored == 0 && plain.ids == solo(next, 5), "turns: an unnamed request starts cold");
    // the same conversation continues from its whole committed turn
    auto second = request(4, next, 5);
    second.turn = turn("c1");
    const auto rows_before = be.prompt_rows;
    auto b = run_one(dec, second);
    check(b.error.empty() && b.ids == solo(next, 5), "turns: continued turn == solo");
    check(b.restored == p.size() + a.ids.size() - 1U, "turns: the whole committed turn was restored");
    check(be.prompt_rows - rows_before == next.size() - 1U - b.restored, "turns: only the new user rows were prefilled");
    check(home.stats().turn_hits == 1, "turns: one named hit");
    // a turn without reusable decode rows is never kept
    LaneBackend strict(1);
    CohortLaneStore strict_home(strict, retention(true));
    CohortDecoder strict_dec(strict, config(&strict_home));
    auto s = request(1, p, 6);
    s.turn = turn("c1");
    (void)run_one(strict_dec, s);
    check(strict_home.stats().turn_admitted == 0 && strict_home.stats().entries == 0,
          "turns: no turn kept when decode rows are not prefill rows");
}

void test_restore_declined_and_failed() {
    LaneBackend be(1);
    CohortLaneStore home(be, retention(false));
    CohortDecoder dec(be, config(&home));
    const auto p = prompt_of(16, 4);
    (void)run_one(dec, request(1, p, 4));
    Rows next = p;
    next.push_back(9);
    next.push_back(10);
    be.decline = true;
    auto d = run_one(dec, request(2, next, 4));
    check(d.error.empty() && d.restored == 0 && d.ids == solo(next, 4), "declined restore: cold, ids == solo");
    check(home.stats().restore_declined == 1, "declined restore: counted");
    be.decline = false;
    be.fail = true;
    auto f = run_one(dec, request(3, next, 4));
    check(!f.error.empty() && f.error.find("restore failed") != std::string::npos, "throwing restore: the request fails");
    check(home.stats().restore_failed == 1, "throwing restore: counted");
    be.fail = false;
    auto g = run_one(dec, request(4, next, 4));
    // the declined request's own progress checkpoint (next minus its last token) is the longest retained prefix now
    check(g.error.empty() && g.restored == next.size() - 1U && g.ids == solo(next, 4),
          "after a failed restore the lane and its lease are fresh again");
}

void test_home_refuses_backend_without_state() {
    class Plain final : public CohortBackend {
    public:
        std::uint32_t lanes() const override { return 1; }
        std::uint32_t rows_per_forward() const override { return 4; }
        std::uint32_t max_positions() const override { return 64; }
        void prefill(std::uint32_t, std::span<const std::uint32_t>, bool) override {}
        void verify(std::span<const CohortGroup>, std::span<const std::uint32_t>, std::span<std::uint32_t>) override {}
        void commit(std::span<const std::uint32_t>) override {}
        void release(std::uint32_t) override {}
    } plain;
    bool refused = false;
    try {
        CohortLaneStore home(plain, retention(false));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "a backend without lane state refuses a retention");
}

void drain_owner(SessionRuntime& runtime, GenerationQueue& queue) {
    for (unsigned step = 0; step < 200; ++step) {
        const auto snapshot = queue.snapshot();
        if (snapshot.running == 0 && snapshot.queued == 0) return;
        runtime.step(false);
    }
    throw std::runtime_error("cohort session failed to finish bounded host work");
}

std::vector<std::uint32_t> finished(const std::shared_ptr<GenerationTicket>& ticket, std::string& error) {
    bool done = false;
    auto ids = ticket->wait(std::chrono::milliseconds(0), done, false);
    check(done, "ticket was not completed");
    error = ticket->error();
    return ids;
}

void test_session_named() {
    LaneBackend be(2);
    be.reusable = true;
    GenerationQueue queue;
    CohortConfig cfg = config(nullptr);
    cfg.prompt_share = 0.0;
    CohortSessionHooks hooks;
    hooks.retention = retention(true);
    hooks.turn = [](const GenerationJob& job) -> std::shared_ptr<const CohortTurn> {
        if (job.session_id.empty()) return {};
        auto t = std::make_shared<CohortTurn>();
        t->metadata = {job.session_id, "chat-v1", "one-node", ""};
        t->max_state_bytes = 1U << 16;
        return t;
    };
    CohortSession sess(queue, be, cfg, hooks);
    check(sess.lane_store() != nullptr, "session: the home exists with a known identity");
    auto& runtime = sess.runtime();
    GenerationJob first;
    first.prompt = prompt_of(14, 5);
    first.max_tokens = 5;
    first.session_id = "s1";
    auto a = queue.submit(first);
    drain_owner(runtime, queue);
    std::string error;
    const auto a_ids = finished(a, error);
    check(error.empty() && a_ids == solo(first.prompt, 5), "session: named first turn == solo");
    GenerationJob second = first;
    second.prompt.insert(second.prompt.end(), a_ids.begin(), a_ids.end());
    second.prompt.push_back(4);
    second.prompt.push_back(8);
    auto b = queue.submit(second);
    drain_owner(runtime, queue);
    const auto b_ids = finished(b, error);
    check(error.empty() && b_ids == solo(second.prompt, 5), "session: continued named turn == solo");
    check(sess.lane_store()->stats().turn_hits == 1, "session: the second turn restored the first");
    // a follow-up that re-renders the previous reply (it shares the previous prompt, not the reply) restores the
    // rows it shares with the kept turn, and its ids still equal the solo run
    GenerationJob third = first;
    third.prompt.push_back(9);
    third.prompt.insert(third.prompt.end(), a_ids.begin(), a_ids.end());
    third.prompt.push_back(4);
    auto c = queue.submit(third);
    drain_owner(runtime, queue);
    const auto c_ids = finished(c, error);
    check(error.empty() && c_ids == solo(third.prompt, 5), "session: a re-rendered follow-up == solo");
    check(sess.lane_store()->stats().turn_hits == 2, "session: the re-rendered follow-up restored the shared rows");
    // without a turn hook a named job keeps the runtime's refusal
    LaneBackend plain_be(1);
    GenerationQueue plain_queue;
    CohortSession plain(plain_queue, plain_be, config(nullptr));
    check(plain.lane_store() == nullptr, "session: no retention, no home");
    auto refused = plain_queue.submit(first);
    drain_owner(plain.runtime(), plain_queue);
    const auto refused_ids = finished(refused, error);
    check(refused_ids.empty() && !error.empty(), "session: a named job is refused without a turn hook");
}

// The one generation directory of a saved session (a save removes the generations it replaced).
std::filesystem::path generation_of(const std::string& dir) {
    std::filesystem::path found;
    unsigned count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
        if (entry.is_directory() && entry.path().filename().string().rfind("gen-", 0) == 0U) {
            found = entry.path();
            ++count;
        }
    check(count == 1U, "files: one generation directory beside the manifest (" + std::to_string(count) + ")");
    return found;
}

// Disk tier: a turn kept by one home is saved, a fresh home (a new process) loads it, and the follow-up restores it:
// ids == solo, and a corrupt turn file or another conversation is refused.
void test_turn_files() {
    const auto dir = (std::filesystem::temp_directory_path() / "strix-cohort-lane-files-test").string();
    std::filesystem::remove_all(dir);
    auto turn_of = [](const GenerationJob& job) -> std::shared_ptr<const CohortTurn> {
        if (job.session_id.empty()) return {};
        auto t = std::make_shared<CohortTurn>();
        t->metadata = {job.session_id, "chat-v1", "one-node", ""};
        t->max_state_bytes = 1U << 16;
        return t;
    };
    CohortConfig cfg = config(nullptr);
    cfg.prompt_share = 0.0;
    GenerationJob first;
    first.prompt = prompt_of(14, 5);
    first.max_tokens = 5;
    first.session_id = "disk";
    std::vector<std::uint32_t> a_ids;
    std::string error;
    {
        LaneBackend be(2);
        be.reusable = true;
        GenerationQueue queue;
        CohortSessionHooks hooks;
        hooks.retention = retention(true);
        hooks.turn = turn_of;
        CohortSession sess(queue, be, cfg, hooks);
        auto a = queue.submit(first);
        drain_owner(sess.runtime(), queue);
        a_ids = finished(a, error);
        CohortTurn turn;
        turn.metadata = {"disk", "chat-v1", "one-node", ""};
        turn.max_state_bytes = 1U << 16;
        check(sess.lane_store()->save_turn(turn, dir), "files: the kept turn is saved");
        check(be.saves == 1, "files: the backend wrote its share");
        CohortTurn other = turn;
        other.metadata.conversation = "none";
        check(!sess.lane_store()->save_turn(other, dir + "-x"), "files: no turn of another conversation to save");
    }
    LaneBackend be(2);
    be.reusable = true;
    GenerationQueue queue;
    CohortSessionHooks hooks;
    hooks.retention = retention(true);
    hooks.turn = turn_of;
    CohortSession sess(queue, be, cfg, hooks);
    CohortTurn turn;
    turn.metadata = {"disk", "chat-v1", "one-node", ""};
    turn.max_state_bytes = 1U << 16;
    CohortTurn wrong = turn;
    wrong.metadata.template_id = "chat-v2";
    bool refused = false;
    try {
        (void)sess.lane_store()->load_turn(wrong, dir);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    check(refused, "files: a turn saved under other metadata is refused");
    check(sess.lane_store()->load_turn(turn, dir), "files: the saved turn loads into a fresh home");
    check(be.loads == 1, "files: the backend read its share");
    GenerationJob second = first;
    second.prompt.insert(second.prompt.end(), a_ids.begin(), a_ids.end());
    second.prompt.push_back(4);
    auto b = queue.submit(second);
    drain_owner(sess.runtime(), queue);
    const auto b_ids = finished(b, error);
    check(error.empty() && b_ids == solo(second.prompt, 5), "files: the follow-up of a loaded turn == solo");
    check(sess.lane_store()->stats().turn_hits == 1, "files: the follow-up restored the loaded turn");
    {   // a corrupt lane file: the load throws and admits nothing
        const auto lane = (generation_of(dir) / "lane").string();
        std::vector<std::uint8_t> raw;
        session::checkpoint_io::read(lane, raw, session::checkpoint_io::DirectIo::buffered, false);
        raw[raw.size() / 2U] ^= 0x5AU;
        session::checkpoint_io::atomic_write(lane, std::as_bytes(std::span(raw)));
        LaneBackend be2(2);
        be2.reusable = true;
        GenerationQueue q2;
        CohortSession s2(q2, be2, cfg, hooks);
        bool corrupt = false;
        try {
            (void)s2.lane_store()->load_turn(turn, dir);
        } catch (const std::runtime_error&) {
            corrupt = true;
        }
        check(corrupt && s2.lane_store()->stats().entries == 0U, "files: a corrupt share is refused, nothing admitted");
    }
    std::filesystem::remove_all(dir);
}

// A saved turn is one generation: its tokens, its lane state and its attachments are published together by one
// manifest replacement. Turn B saved over turn A either fails and leaves A whole, or succeeds and leaves B whole; a
// lane state, a turn file or an attachment of another generation under the published manifest is refused.
void test_turn_generations() {
    namespace fs = std::filesystem;
    namespace io = session::checkpoint_io;
    const auto dir = (fs::temp_directory_path() / "strix-cohort-lane-generation-test").string();
    const auto aside = fs::temp_directory_path() / "strix-cohort-lane-generation-aside";
    fs::remove_all(dir);
    fs::remove_all(aside);
    auto turn_of = [](const GenerationJob& job) -> std::shared_ptr<const CohortTurn> {
        if (job.session_id.empty()) return {};
        auto t = std::make_shared<CohortTurn>();
        t->metadata = {job.session_id, "chat-v1", "one-node", ""};
        t->max_state_bytes = 1U << 16;
        return t;
    };
    CohortConfig cfg = config(nullptr);
    cfg.prompt_share = 0.0;
    CohortSessionHooks hooks;
    hooks.retention = retention(true);
    hooks.turn = turn_of;
    CohortTurn turn;
    turn.metadata = {"gen", "chat-v1", "one-node", ""};
    turn.max_state_bytes = 1U << 16;
    // What a home keeps for the conversation: the turn's tokens, the lane rows saved with them and the attachment.
    struct Kept {
        Rows tokens, lane;
        std::string note;
        bool operator==(const Kept&) const = default;
    };
    const auto kept_of = [&](const CohortLaneStore& home, const Rows& probe) {
        Kept kept;
        if (const auto snap = home.named(probe, turn)) {
            kept.tokens = snap->state.tokens;
            kept.lane = *static_cast<const Rows*>(snap->state.ranks.front().owner.get());
        }
        return kept;
    };
    const auto note = [](const std::string& text) {
        CohortTurnAttachment attachment{"note", {}};
        for (const char c : text) attachment.bytes.push_back(static_cast<std::byte>(c));
        return attachment;
    };
    struct Process {  // one home with its backend, as a process holds them
        LaneBackend be{2};
        GenerationQueue queue;
        std::unique_ptr<CohortSession> sess;
        Process(const CohortConfig& c, const CohortSessionHooks& h) {
            be.reusable = true;
            sess = std::make_unique<CohortSession>(queue, be, c, h);
        }
    };
    GenerationJob first;
    first.prompt = prompt_of(14, 5);
    first.max_tokens = 5;
    first.session_id = "gen";
    std::string error;
    Process only_a(cfg, hooks), both(cfg, hooks);
    Rows a_ids;
    for (auto* process : {&only_a, &both}) {
        auto ticket = process->queue.submit(first);
        drain_owner(process->sess->runtime(), process->queue);
        a_ids = finished(ticket, error);
    }
    GenerationJob second = first;
    second.prompt.insert(second.prompt.end(), a_ids.begin(), a_ids.end());
    second.prompt.push_back(4);
    second.prompt.push_back(8);
    Rows probe = second.prompt;  // the conversation past both turns: it finds whichever turn a home holds
    {
        auto ticket = both.queue.submit(second);
        drain_owner(both.sess->runtime(), both.queue);
        const auto b_ids = finished(ticket, error);
        probe.insert(probe.end(), b_ids.begin(), b_ids.end());
        probe.push_back(9);
    }
    Kept a = kept_of(*only_a.sess->lane_store(), probe), b = kept_of(*both.sess->lane_store(), probe);
    a.note = "turn A";
    b.note = "turn B";
    check(!a.tokens.empty() && !a.lane.empty() && b.tokens.size() > a.tokens.size() && b.lane.size() > a.lane.size(),
          "generations: two different kept turns of one conversation");
    const auto save_a = [&] {
        const auto attachment = note(a.note);
        return only_a.sess->lane_store()->save_turn(turn, dir, std::span(&attachment, 1U));
    };
    const auto save_b = [&] {
        const auto attachment = note(b.note);
        return both.sess->lane_store()->save_turn(turn, dir, std::span(&attachment, 1U));
    };
    // A new process loads the directory: what it holds afterwards, or nothing and `refused` when the load throws.
    const auto load = [&](bool& refused) {
        Process fresh(cfg, hooks);
        std::vector<CohortTurnAttachment> attachments;
        refused = false;
        try {
            if (!fresh.sess->lane_store()->load_turn(turn, dir, &attachments)) return Kept{};
        } catch (const std::runtime_error&) {
            refused = true;
            check(fresh.sess->lane_store()->stats().entries == 0U, "generations: a refused load admits nothing");
            return Kept{};
        }
        Kept kept = kept_of(*fresh.sess->lane_store(), probe);
        if (attachments.size() == 1U && attachments.front().name == "note")
            for (const auto byte : attachments.front().bytes) kept.note.push_back(static_cast<char>(byte));
        return kept;
    };
    bool refused = false;
    check(save_a() && load(refused) == a && !refused, "generations: turn A saved and loaded with its lane state and attachment");

    // The backend fails after its share of B reached the disk: A is still the published turn.
    both.be.fail_save = true;
    bool threw = false;
    try {
        (void)save_b();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    both.be.fail_save = false;
    check(threw && load(refused) == a && !refused, "generations: a backend failure while saving B leaves A whole");
    (void)generation_of(dir);  // and the abandoned generation is gone

    // Every filesystem step of saving B fails once, at each of its occurrences: a new process then loads A whole or B
    // whole, never one turn's tokens with the other's lane state, and B only when its manifest was published.
    unsigned kept_a = 0, kept_b = 0, completed = 0;
    for (const auto op : {io::Operation::create, io::Operation::write, io::Operation::sync, io::Operation::replace,
                          io::Operation::directory_sync}) {
        for (unsigned skip = 0; skip < 64U; ++skip) {
            check(save_a(), "generations: A published again");
            io::faults() = {};
            io::faults().fail = op;
            io::faults().skip = skip;
            threw = false;
            try {
                (void)save_b();
            } catch (const std::exception&) {
                threw = true;
            }
            io::faults() = {};
            const Kept got = load(refused);
            const std::string at = " (operation " + std::to_string(static_cast<int>(op)) + ", occurrence " + std::to_string(skip) + ")";
            check(!refused && (got == a || got == b), "generations: an interrupted save leaves one whole turn" + at);
            if (!threw) {
                check(got == b, "generations: a completed save publishes B" + at);
                ++completed;
                break;
            }
            // Only a failure after the manifest replacement (the directory sync behind it) may leave B published.
            if (op != io::Operation::directory_sync) check(got == a, "generations: a failed save of B leaves A" + at);
            ++(got == a ? kept_a : kept_b);
        }
    }
    check(completed == 5U && kept_a >= 5U, "generations: every operation failed at least once and then completed (" +
                                              std::to_string(kept_a) + " kept A, " + std::to_string(kept_b) + " kept B)");

    // Files of generation A under the manifest of generation B: each one is refused, and B loads again once its own
    // file is back.
    check(save_a(), "generations: A published for the exchange");
    fs::create_directories(aside);
    for (const char* name : {"lane", "turn", "attachment.note"}) fs::copy_file(generation_of(dir) / name, aside / name);
    check(save_b() && load(refused) == b && !refused, "generations: B replaces A");
    const auto published = generation_of(dir);  // A's generation was removed with the publication
    for (const char* name : {"lane", "turn", "attachment.note"}) {
        const auto own = aside / (std::string("b-") + name);
        fs::copy_file(published / name, own);
        fs::copy_file(aside / name, published / name, fs::copy_options::overwrite_existing);
        check(load(refused) == Kept{} && refused, std::string("generations: A's ") + name + " under B's manifest is refused");
        fs::copy_file(own, published / name, fs::copy_options::overwrite_existing);
    }
    check(load(refused) == b && !refused, "generations: B loads again with its own files");
    {   // a file the manifest records is missing
        fs::rename(published / "attachment.note", aside / "moved");
        check(load(refused) == Kept{} && refused, "generations: a missing file of the generation is refused");
        fs::rename(aside / "moved", published / "attachment.note");
    }
    {   // a directory saved before generations (turn and lane side by side, no manifest) cannot be matched
        const auto legacy = (fs::temp_directory_path() / "strix-cohort-lane-generation-legacy").string();
        fs::remove_all(legacy);
        fs::create_directories(legacy);
        fs::copy_file(aside / "lane", fs::path(legacy) / "lane");
        fs::copy_file(aside / "turn", fs::path(legacy) / "turn");
        Process fresh(cfg, hooks);
        std::string why;
        try {
            (void)fresh.sess->lane_store()->load_turn(turn, legacy);
        } catch (const std::runtime_error& ex) {
            why = ex.what();
        }
        check(why.find("manifest") != std::string::npos && fresh.sess->lane_store()->stats().entries == 0U,
              "generations: a session saved without a manifest is refused by name (" + why + ")");
        fs::remove_all(legacy);
    }
    {   // an attachment name is a plain name: nothing is written for a bad one, B stays published
        const CohortTurnAttachment bad{"../note", {}};
        bool invalid = false;
        try {
            (void)both.sess->lane_store()->save_turn(turn, dir, std::span(&bad, 1U));
        } catch (const std::invalid_argument&) {
            invalid = true;
        }
        check(invalid && load(refused) == b && !refused, "generations: an attachment path is refused, B untouched");
    }
    fs::remove_all(dir);
    fs::remove_all(aside);
}

// The session command line on the shared trunk: prompt -> generate -> save (process 1); load -> suffix -> generate
// (process 2) emits the ids of the cold run of the whole conversation, restoring the saved turn; the never-saved control
// writes the same ids.
void test_session_cli() {
    namespace fs = std::filesystem;
    const auto base = fs::temp_directory_path() / "strix-cohort-cli-test";
    fs::remove_all(base);
    fs::create_directories(base);
    const auto write_u32 = [](const fs::path& path, const std::vector<std::uint32_t>& ids) {
        std::vector<std::uint8_t> bytes(ids.size() * 4U);
        for (std::size_t i = 0; i < ids.size(); ++i)
            for (unsigned b = 0; b < 4U; ++b) bytes[i * 4U + b] = static_cast<std::uint8_t>(ids[i] >> (8U * b));
        session::checkpoint_io::atomic_write(path, std::as_bytes(std::span(bytes)));
    };
    const auto prompt = prompt_of(14, 5);
    const std::vector<std::uint32_t> suffix{4, 8, 9};
    write_u32(base / "prompt.u32", prompt);
    write_u32(base / "suffix.u32", suffix);
    auto turn_of = [](const std::string& id) -> std::shared_ptr<const CohortTurn> {
        auto t = std::make_shared<CohortTurn>();
        t->metadata = {id, "chat-v1", "one-node", ""};
        t->max_state_bytes = 1U << 16;
        return t;
    };
    auto job_turn = [turn_of](const GenerationJob& job) -> std::shared_ptr<const CohortTurn> {
        return job.session_id.empty() ? nullptr : turn_of(job.session_id);
    };
    CohortConfig cfg = config(nullptr);
    cfg.prompt_share = 0.0;
    CohortCliOptions o;
    o.id = "cli";
    o.generate = 5;
    o.suffix_generate = 6;
    std::vector<std::uint32_t> history;
    {
        LaneBackend be(2);
        be.reusable = true;
        GenerationQueue queue;
        CohortSessionHooks hooks;
        hooks.retention = retention(true);
        hooks.turn = job_turn;
        CohortSession sess(queue, be, cfg, hooks);
        auto first = o;
        first.prompt = (base / "prompt.u32").string();
        first.save = (base / "saved").string();
        const auto r = run_cohort_cli(sess, queue, first, turn_of);
        history = r.history;
        auto expect = prompt;
        const auto ids = solo(prompt, 5);
        expect.insert(expect.end(), ids.begin(), ids.end());
        check(history == expect, "cli: the first turn == solo, saved with its history");
    }
    LaneBackend be(2);
    be.reusable = true;
    GenerationQueue queue;
    CohortSessionHooks hooks;
    hooks.retention = retention(true);
    hooks.turn = job_turn;
    CohortSession sess(queue, be, cfg, hooks);
    auto second = o;
    second.load = (base / "saved").string();
    second.suffix = (base / "suffix.u32").string();
    second.output = (base / "out").string();
    const auto r = run_cohort_cli(sess, queue, second, turn_of);
    auto whole = history;
    whole.insert(whole.end(), suffix.begin(), suffix.end());
    check(r.history == history, "cli: the loaded history == the saved one");
    check(r.suffix_ids == solo(whole, 6), "cli: the loaded continuation == the cold run of the conversation");
    check(r.restored == history.size() - 1U, "cli: the continuation restored the saved turn (" + std::to_string(r.restored) + ")");
    check(read_token_file((base / "out.u32").string()) == r.suffix_ids && fs::exists(base / "out.fnv64"),
          "cli: the output files hold the continuation");
    {   // Another session saved into the same directory. Interrupted, it leaves the first session whole: its history
        // with its own turn and lane state. Completed, the first session's id no longer loads from there.
        const auto other_prompt = prompt_of(11, 9);
        write_u32(base / "other.u32", other_prompt);
        auto other = o;
        other.id = "cli-other";
        other.prompt = (base / "other.u32").string();
        other.save = (base / "saved").string();
        const auto reload = [&](std::string& why) {
            LaneBackend be3(2);
            be3.reusable = true;
            GenerationQueue q3;
            CohortSession s3(q3, be3, cfg, hooks);
            auto again = o;
            again.load = (base / "saved").string();
            why.clear();
            try {
                return run_cohort_cli(s3, q3, again, turn_of).history;
            } catch (const std::runtime_error& ex) {
                why = ex.what();
                return std::vector<std::uint32_t>{};
            }
        };
        const auto save_other = [&] {
            LaneBackend be3(2);
            be3.reusable = true;
            GenerationQueue q3;
            CohortSession s3(q3, be3, cfg, hooks);
            (void)run_cohort_cli(s3, q3, other, turn_of);
        };
        session::checkpoint_io::faults() = {};
        session::checkpoint_io::faults().fail = session::checkpoint_io::Operation::replace;
        session::checkpoint_io::faults().skip = 2;  // the lane share and the turn are written, the history is not
        bool interrupted = false;
        try {
            save_other();
        } catch (const std::exception&) {
            interrupted = true;
        }
        session::checkpoint_io::faults() = {};
        std::string why;
        check(interrupted && reload(why) == history && why.empty(),
              "cli: a save of another session that fails leaves the saved session and its history whole (" + why + ")");
        save_other();
        check(reload(why).empty() && !why.empty(), "cli: a session replaced by another one is refused under its old id");
    }
    auto control = o;
    control.prompt = (base / "prompt.u32").string();
    control.suffix = (base / "suffix.u32").string();
    control.control_output = (base / "control").string();
    const auto c = run_cohort_cli(sess, queue, control, turn_of);
    check(c.control_ids == r.suffix_ids, "cli: the never-saved control == the loaded continuation");
    fs::remove_all(base);
}

void test_stable_prefix_root_checkpoint() {
    LaneBackend be(2);
    be.alignment = 4U;
    GenerationQueue queue;
    CohortConfig cfg = config(nullptr);
    cfg.prompt_share = 0.0;
    CohortSessionHooks hooks;
    hooks.retention = retention(false);
    hooks.scheduler_admin = true;
    hooks.scheduler_metrics = true;
    CohortSession sess(queue, be, cfg, hooks);
    check(sess.lane_store() != nullptr, "stable_prefix: lane store active");

    // Two chats share the same 8-token system prompt (stable_prefix=8) with different user messages.
    const Rows sys = {1, 2, 3, 4, 5, 6, 7, 8};
    Rows prompt_a = sys;
    for (std::uint32_t t : {10U, 11U, 12U, 13U, 14U, 15U}) prompt_a.push_back(t);
    Rows prompt_b = sys;
    for (std::uint32_t t : {20U, 21U, 22U, 23U, 24U, 25U}) prompt_b.push_back(t);
    Rows prompt_c = sys;
    for (std::uint32_t t : {30U, 31U, 32U, 33U, 34U, 35U}) prompt_c.push_back(t);
    Rows prompt_d = {91U, 92U, 93U, 94U, 95U, 96U, 97U, 98U, 99U, 100U};

    GenerationJob job_a;
    job_a.prompt = prompt_a;
    job_a.stable_prefix = 8U;
    job_a.max_tokens = 4;
    auto ticket_a = queue.submit(job_a);
    drain_owner(sess.runtime(), queue);
    std::string error;
    const auto ids_a = finished(ticket_a, error);
    check(error.empty() && ids_a == solo(prompt_a, 4), "stable_prefix: chat A ids == solo");
    check(ticket_a->stats().cached_tokens == 0U, "stable_prefix: chat A starts cold");

    GenerationJob job_b;
    job_b.prompt = prompt_b;
    job_b.stable_prefix = 8U;
    job_b.max_tokens = 4;
    auto ticket_b = queue.submit(job_b);
    drain_owner(sess.runtime(), queue);
    const auto ids_b = finished(ticket_b, error);
    check(error.empty() && ids_b == solo(prompt_b, 4), "stable_prefix: chat B ids == solo");
    check(ticket_b->stats().cached_tokens == 8U,
          "stable_prefix: chat B restored the shared system-prompt root checkpoint");

    // Declined restore increments restore_declined and miss_declined.
    be.decline = true;
    GenerationJob job_c;
    job_c.prompt = prompt_c;
    job_c.stable_prefix = 8U;
    job_c.max_tokens = 4;
    auto ticket_c = queue.submit(job_c);
    drain_owner(sess.runtime(), queue);
    const auto ids_c = finished(ticket_c, error);
    check(error.empty() && ids_c == solo(prompt_c, 4) && ticket_c->stats().cached_tokens == 0U,
          "stable_prefix: declined restore runs cold");
    be.decline = false;

    // Capture failure increments capture_failed and miss_no_match on a distinct prompt.
    be.fail_capture = true;
    GenerationJob job_d;
    job_d.prompt = prompt_d;
    job_d.stable_prefix = 4U;
    job_d.max_tokens = 4;
    auto ticket_d = queue.submit(job_d);
    drain_owner(sess.runtime(), queue);
    const auto ids_d = finished(ticket_d, error);
    check(error.empty() && ids_d == solo(prompt_d, 4), "stable_prefix: capture failure does not fail request");
    be.fail_capture = false;

    const auto cs = sess.cache_stats();
    check(cs.hits == 1U && cs.restored_rows == 8U, "stable_prefix: cache_stats hit/restored_rows");
    check(cs.restore_declined == 1U && cs.miss_declined == 1U, "stable_prefix: cache_stats restore_declined");
    check(cs.miss_no_match == 2U && cs.misses == 3U, "stable_prefix: cache_stats miss_no_match");
    check(cs.capture_failed >= 1U, "stable_prefix: cache_stats capture_failed");
}

void test_conversation_lane_cache_stats() {
    class CheckpointBackend final : public CohortBackend {
    public:
        std::uint32_t lanes() const override { return 1; }
        std::uint32_t rows_per_forward() const override { return 4; }
        std::uint32_t max_positions() const override { return 64; }
        void prefill(std::uint32_t, std::span<const std::uint32_t>, bool) override {}
        void verify(std::span<const CohortGroup>, std::span<const std::uint32_t>, std::span<std::uint32_t>) override {}
        void commit(std::span<const std::uint32_t>) override {}
        void release(std::uint32_t) override {}
        std::uint64_t lane_checkpoint_bytes(std::uint32_t, std::uint64_t rows) override { return rows * 4U; }
        std::vector<std::uint8_t> capture_lane_checkpoint(std::uint32_t, std::uint64_t rows) override {
            if (throw_capture) throw std::runtime_error("capture boom");
            if (short_capture) return {1U};
            return std::vector<std::uint8_t>(static_cast<std::size_t>(rows * 4U), 7U);
        }
        bool restore_lane_checkpoint(std::uint32_t, std::uint64_t, std::span<const std::uint8_t>) override {
            if (throw_restore) throw std::runtime_error("restore boom");
            return !decline_restore;
        }
        bool throw_capture = false, short_capture = false, decline_restore = false, throw_restore = false;
    } be;

    ConversationLaneCache cache(be, 1U << 16, 4U, ConversationLaneCache::Storage::lane);
    CohortRequest req;
    req.prompt = {1, 2, 3, 4, 5, 6};

    // 1. No-match miss.
    check(cache.admit(0, req) == 0U, "conv cache: cold miss");
    // 2. Ineligible miss (reuse = false).
    req.reuse = false;
    check(cache.admit(0, req) == 0U, "conv cache: reuse=false miss");
    req.reuse = true;
    // 3. Capture failures (short payload, then exception).
    be.short_capture = true;
    cache.prefill_checkpoint(0, req, std::span(req.prompt).first(4U));
    be.short_capture = false;
    be.throw_capture = true;
    cache.prefill_checkpoint(0, req, std::span(req.prompt).first(4U));
    be.throw_capture = false;
    // 4. Good capture, then hit.
    cache.prefill_checkpoint(0, req, std::span(req.prompt).first(4U));
    cache.retire(0, req, req.prompt, true);
    check(cache.admit(0, req) == 4U, "conv cache: warm hit");
    cache.retire(0, req, req.prompt, true);
    // 5. Declined restore.
    be.decline_restore = true;
    check(cache.admit(0, req) == 0U, "conv cache: declined restore");
    be.decline_restore = false;
    // Re-capture and test throwing restore.
    cache.prefill_checkpoint(0, req, std::span(req.prompt).first(4U));
    cache.retire(0, req, req.prompt, true);
    be.throw_restore = true;
    check(cache.admit(0, req) == 0U, "conv cache: failed restore");
    be.throw_restore = false;

    const auto s = cache.cache_stats();
    check(s.hits == 1U && s.restored_rows == 4U, "conv cache: hits/restored_rows");
    check(s.capture_failed == 2U, "conv cache: capture_failed == 2");
    check(s.restore_declined == 1U && s.miss_declined == 1U, "conv cache: restore_declined == 1");
    check(s.restore_failed == 1U && s.miss_failed == 1U, "conv cache: restore_failed == 1");
    check(s.miss_no_match == 1U && s.miss_ineligible == 1U && s.misses == 4U, "conv cache: miss reasons");
}

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;
    ScopedEnv(const char* k, const char* value) : key(k) {
        if (const char* cur = strix::envcfg::lookup_unrecorded(k)) {
            had_old = true;
            old_val = cur;
        }
        set(value);
    }
    ~ScopedEnv() { set(had_old ? old_val.c_str() : nullptr); }
    void set(const char* value) const {
#ifdef _WIN32
        _putenv_s(key.c_str(), value ? value : "");
#else
        if (value) ::setenv(key.c_str(), value, 1);
        else ::unsetenv(key.c_str());
#endif
    }
};

void test_disk_root_persistence() {
    namespace fs = std::filesystem;
    const auto dir = (fs::temp_directory_path() / "strix-cohort-disk-root-test").string();
    fs::remove_all(dir);

    const Rows sys = {1, 2, 3, 4, 5, 6, 7, 8};
    Rows prompt_a = sys;
    for (std::uint32_t t : {10U, 11U, 12U, 13U, 14U, 15U}) prompt_a.push_back(t);
    Rows prompt_b = sys;
    for (std::uint32_t t : {20U, 21U, 22U, 23U, 24U, 25U}) prompt_b.push_back(t);
    Rows prompt_c = sys;
    for (std::uint32_t t : {30U, 31U, 32U, 33U, 34U, 35U}) prompt_c.push_back(t);
    Rows unnamed = {17U, 18U, 19U, 20U, 21U, 22U, 23U, 24U, 25U, 26U};

    const auto make_hooks = [&](const std::string& model_name) {
        CohortSessionHooks hooks;
        hooks.retention = retention(false);
        hooks.retention.identity.model = model_name;
        hooks.retention.disk_root_dir = dir;
        return hooks;
    };
    CohortConfig cfg = config(nullptr);
    cfg.prompt_share = 0.0;
    std::string error;

    // 1. Default STRIX_SERVE_DISK_ROOT_CACHE=0 (unset and explicit "0") writes nothing.
    for (const char* flag : {static_cast<const char*>(nullptr), "0"}) {
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", flag);
        LaneBackend be(2);
        be.alignment = 4U;
        GenerationQueue queue;
        CohortSession sess(queue, be, cfg, make_hooks("fake-model"));
        GenerationJob job;
        job.prompt = prompt_a;
        job.stable_prefix = 8U;
        job.max_tokens = 4;
        auto t1 = queue.submit(job);
        drain_owner(sess.runtime(), queue);
        check(finished(t1, error) == solo(prompt_a, 4) && error.empty(), "disk root off: stable_prefix job == solo");
        GenerationJob plain;
        plain.prompt = unnamed;
        plain.max_tokens = 4;
        auto t2 = queue.submit(plain);
        drain_owner(sess.runtime(), queue);
        check(finished(t2, error) == solo(unnamed, 4) && error.empty(), "disk root off: unnamed job == solo");
        check(sess.lane_store()->stats().disk_roots_saved == 0U && be.saves == 0 && !fs::exists(dir),
              "disk root off: nothing written to disk");
    }

    // 2. Opt-in STRIX_SERVE_DISK_ROOT_CACHE=1: instance 1 saves root, fresh instance 2 reloads it.
    fs::path saved_root_dir;
    {
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");
        LaneBackend be1(2);
        be1.alignment = 4U;
        GenerationQueue q1;
        CohortSession s1(q1, be1, cfg, make_hooks("fake-model"));
        GenerationJob job_a;
        job_a.prompt = prompt_a;
        job_a.stable_prefix = 8U;
        job_a.max_tokens = 4;
        auto ta = q1.submit(job_a);
        drain_owner(s1.runtime(), q1);
        s1.lane_store()->flush_disk_roots();
        check(finished(ta, error) == solo(prompt_a, 4) && error.empty() && ta->stats().cached_tokens == 0U,
              "disk root on: instance 1 cold run == solo");
        check(s1.lane_store()->stats().disk_roots_saved == 1U && be1.saves == 1,
              "disk root on: instance 1 persisted the stable_prefix root");

        // Unnamed prompt (stable_prefix=0) must NOT write another disk root.
        GenerationJob plain;
        plain.prompt = unnamed;
        plain.max_tokens = 4;
        auto tp = q1.submit(plain);
        drain_owner(s1.runtime(), q1);
        s1.lane_store()->flush_disk_roots();
        check(finished(tp, error) == solo(unnamed, 4) && error.empty(), "disk root on: unnamed prompt == solo");
        check(s1.lane_store()->stats().disk_roots_saved == 1U && be1.saves == 1,
              "disk root on: unnamed prompt writes nothing to disk");
    }
    unsigned root_dir_count = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_directory() && entry.path().filename().string().rfind("root-", 0) == 0U) {
            saved_root_dir = entry.path();
            ++root_dir_count;
        }
    }
    check(root_dir_count == 1U, "disk root on: exactly one root-* directory persisted");

    // Fresh instance 2 (simulating server restart) reloads the root and gets a hit on chat B.
    {
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");
        LaneBackend be2(2);
        be2.alignment = 4U;
        GenerationQueue q2;
        CohortSession s2(q2, be2, cfg, make_hooks("fake-model"));
        GenerationJob job_b;
        job_b.prompt = prompt_b;
        job_b.stable_prefix = 8U;
        job_b.max_tokens = 4;
        auto tb = q2.submit(job_b);
        drain_owner(s2.runtime(), q2);
        check(finished(tb, error) == solo(prompt_b, 4) && error.empty(), "disk root reload: chat B == solo");
        check(tb->stats().cached_tokens == 8U, "disk root reload: chat B restored 8 root rows after restart");
        check(s2.lane_store()->stats().disk_roots_loaded == 1U && be2.loads == 1,
              "disk root reload: loaded once from disk");
        check(be2.prompt_rows == prompt_b.size() - 1U - 8U,
              "disk root reload: prefilled only non-root suffix rows");

        // Follow-up chat C in instance 2 hits RAM without reloading from disk.
        GenerationJob job_c;
        job_c.prompt = prompt_c;
        job_c.stable_prefix = 8U;
        job_c.max_tokens = 4;
        auto tc = q2.submit(job_c);
        drain_owner(s2.runtime(), q2);
        check(finished(tc, error) == solo(prompt_c, 4) && error.empty() && tc->stats().cached_tokens == 8U,
              "disk root reload: chat C hits RAM cache");
        check(be2.loads == 1, "disk root reload: chat C did not re-read disk");
    }

    // 3. Identity mismatch is rejected cleanly without crash (both different hash and swapped manifest).
    {
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");
        // 3a: Different identity computes a different directory hash -> clean miss.
        LaneBackend be3(2);
        be3.alignment = 4U;
        GenerationQueue q3;
        CohortSession s3(q3, be3, cfg, make_hooks("other-model"));
        GenerationJob job_b;
        job_b.prompt = prompt_b;
        job_b.stable_prefix = 8U;
        job_b.max_tokens = 4;
        auto tb = q3.submit(job_b);
        drain_owner(s3.runtime(), q3);
        s3.lane_store()->flush_disk_roots();
        check(finished(tb, error) == solo(prompt_b, 4) && error.empty() && tb->stats().cached_tokens == 0U,
              "disk root identity mismatch: different model does not load fake-model root");
        check(be3.loads == 0 && s3.lane_store()->stats().disk_roots_loaded == 0U,
              "disk root identity mismatch: zero loads");

        // Find other-model's root dir and overwrite it with fake-model's files to test manifest layout verification.
        fs::path other_root_dir;
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.is_directory() && entry.path() != saved_root_dir &&
                entry.path().filename().string().rfind("root-", 0) == 0U) {
                other_root_dir = entry.path();
                break;
            }
        }
        check(!other_root_dir.empty(), "disk root identity mismatch: other-model root directory exists");
        fs::remove_all(other_root_dir);
        fs::copy(saved_root_dir, other_root_dir, fs::copy_options::recursive);

        LaneBackend be4(2);
        be4.alignment = 4U;
        GenerationQueue q4;
        CohortSession s4(q4, be4, cfg, make_hooks("other-model"));
        auto tb2 = q4.submit(job_b);
        drain_owner(s4.runtime(), q4);
        check(finished(tb2, error) == solo(prompt_b, 4) && error.empty() && tb2->stats().cached_tokens == 0U,
              "disk root swapped identity: manifest layout mismatch runs cold cleanly");
        check(s4.lane_store()->stats().disk_roots_rejected == 1U && be4.loads == 0,
              "disk root swapped identity: rejected before backend load");
    }

    // 3c. Transient I/O failure or in-progress directory without manifest must NOT delete entry_dir.
    {
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");
        LaneBackend be_io(2);
        be_io.alignment = 4U;
        CohortRetention ret = retention(false);
        ret.disk_root_dir = dir;
        CohortLaneStore home_io(be_io, ret);
        CohortRequest req = request(1U, prompt_b, 4U);
        req.stable_prefix = 8U;
        req.retain = false;

        session::checkpoint_io::faults().fail = session::checkpoint_io::Operation::read;
        check(home_io.admit(0U, req) == 0U, "disk root transient IO fault: admit misses cleanly");
        session::checkpoint_io::faults() = {};
        check(fs::exists(saved_root_dir), "disk root transient IO fault: valid directory preserved");
        check(home_io.stats().disk_roots_rejected == 0U, "disk root transient IO fault: not counted as corrupt");

        // Subsequent load without fault still succeeds from the preserved directory.
        check(home_io.admit(0U, req) == 8U, "disk root after transient IO fault: reload succeeds");
        check(home_io.stats().disk_roots_loaded == 1U, "disk root after transient IO fault: loaded once");

        // Contended exclusive per-root lock must degrade immediately to a clean cache miss without blocking or deleting.
        {
            const std::string lock_name = "." + saved_root_dir.filename().string() + ".lock";
            const session::checkpoint_io::DirectoryLock held_lock(
                dir, session::checkpoint_io::LockMode::blocking, lock_name);
            LaneBackend be_busy(2);
            be_busy.alignment = 4U;
            CohortRetention ret_busy = retention(false);
            ret_busy.disk_root_dir = dir;
            CohortLaneStore home_busy(be_busy, ret_busy);
            check(home_busy.admit(0U, req) == 0U, "disk root lock busy: admit misses cleanly without blocking");
            check(be_busy.loads == 0 && home_busy.stats().disk_roots_loaded == 0U &&
                      home_busy.stats().disk_roots_rejected == 0U,
                  "disk root lock busy: zero loads and not counted as corrupt");
            check(fs::exists(saved_root_dir), "disk root lock busy: valid directory preserved");
        }
        // Concurrent shared reader lock must NOT block another read-only disk-root load.
        {
            const std::string lock_name = "." + saved_root_dir.filename().string() + ".lock";
            const session::checkpoint_io::DirectoryLock shared_reader(
                dir, session::checkpoint_io::LockMode::nonblocking, lock_name,
                session::checkpoint_io::LockRange::platform_default,
                session::checkpoint_io::LockAccess::shared);
            LaneBackend be_shared(2);
            be_shared.alignment = 4U;
            CohortRetention ret_shared = retention(false);
            ret_shared.disk_root_dir = dir;
            CohortLaneStore home_shared(be_shared, ret_shared);
            check(home_shared.admit(0U, req) == 8U && home_shared.stats().disk_roots_loaded == 1U,
                  "disk root shared reader: concurrent read-only load succeeds");
        }
        {
            LaneBackend be_after(2);
            be_after.alignment = 4U;
            CohortRetention ret_after = retention(false);
            ret_after.disk_root_dir = dir;
            CohortLaneStore home_after(be_after, ret_after);
            check(home_after.admit(0U, req) == 8U && home_after.stats().disk_roots_loaded == 1U,
                  "disk root after lock release: reload succeeds");
        }

        // Simulated in-progress directory (no manifest yet) must not be deleted on load.
        const auto wip_base = (fs::temp_directory_path() / "strix-cohort-disk-root-wip-test").string();
        fs::remove_all(wip_base);
        const Rows wip_prompt = {71U, 72U, 73U, 74U, 75U, 76U, 77U, 78U, 79U, 80U};
        auto wip_hooks = make_hooks("fake-model");
        wip_hooks.retention.disk_root_dir = wip_base;
        LaneBackend be_wip_save(2);
        be_wip_save.alignment = 4U;
        GenerationQueue q_wip;
        CohortSession s_wip(q_wip, be_wip_save, cfg, wip_hooks);
        GenerationJob j_wip;
        j_wip.prompt = wip_prompt;
        j_wip.stable_prefix = 8U;
        j_wip.max_tokens = 2;
        auto t_wip = q_wip.submit(j_wip);
        drain_owner(s_wip.runtime(), q_wip);
        s_wip.lane_store()->flush_disk_roots();
        (void)finished(t_wip, error);
        fs::path wip_dir;
        for (const auto& entry : fs::directory_iterator(wip_base)) {
            if (entry.is_directory() && entry.path().filename().string().rfind("root-", 0) == 0U) {
                wip_dir = entry.path();
                break;
            }
        }
        check(!wip_dir.empty(), "disk root wip: root directory created");
        fs::remove(wip_dir / "manifest");
        LaneBackend be_wip_load(2);
        be_wip_load.alignment = 4U;
        CohortRetention ret_wip = retention(false);
        ret_wip.disk_root_dir = wip_base;
        CohortLaneStore home_wip(be_wip_load, ret_wip);
        CohortRequest wip_req = request(2U, wip_prompt, 4U);
        wip_req.stable_prefix = 8U;
        wip_req.retain = false;
        check(home_wip.admit(0U, wip_req) == 0U, "disk root wip: missing manifest misses cleanly");
        check(fs::exists(wip_dir), "disk root wip: missing manifest does not delete in-progress directory");
        check(home_wip.stats().disk_roots_rejected == 0U, "disk root wip: missing manifest not counted as corrupt");
        fs::remove_all(wip_base);
    }

    // 3d. prompt_leaf_replay (key != nullptr) must NOT reload unscoped disk roots on every request.
    {
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");
        LaneBackend be_leaf(2);
        be_leaf.alignment = 4U;
        CohortRetention ret = retention(false);
        ret.disk_root_dir = dir;
        CohortLaneStore home_leaf(be_leaf, ret);
        CohortRequest req = request(1U, prompt_b, 4U);
        req.stable_prefix = 8U;
        session::PromptLeafKey leaf_key;
        leaf_key.scope = "scope-a";
        leaf_key.template_id = "rendered-ids-v1";
        leaf_key.topology = "tp1";
        leaf_key.producer = "fixed-prompt-v1";
        leaf_key.generation = 1U;
        leaf_key.vocabulary = 32U;
        std::shared_ptr<const session::PromptLeaf> leaf;
        check(home_leaf.admit_with_leaf(0U, req, leaf_key, leaf) == 0U && !leaf,
              "disk root leaf replay: unscoped disk root is not loaded for leaf-scoped lookup");
        check(be_leaf.loads == 0 && home_leaf.stats().disk_roots_loaded == 0U,
              "disk root leaf replay: zero disk loads");
    }

    // 3e. burst_prefix_align > lane_restore_alignment still saves & reloads disk root consistently,
    //     and ephemeral_prefix checkpoints in RAM without persisting a disk root.
    {
        const auto align_dir = (fs::temp_directory_path() / "strix-cohort-disk-root-align-test").string();
        fs::remove_all(align_dir);
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");
        CohortConfig cfg_align = cfg;
        cfg_align.burst_prefix_rows = 64U;
        cfg_align.burst_prefix_align = 64U;
        auto make_align_hooks = [&] {
            CohortSessionHooks hooks;
            hooks.retention = retention(false);
            hooks.retention.identity.model = "align-model";
            hooks.retention.disk_root_dir = align_dir;
            return hooks;
        };
        LaneBackend be_a1(2);
        be_a1.alignment = 1U;
        GenerationQueue q_a1;
        CohortSession s_a1(q_a1, be_a1, cfg_align, make_align_hooks());
        GenerationJob j_a1;
        j_a1.prompt = prompt_a;
        j_a1.stable_prefix = 8U;
        j_a1.ephemeral_prefix = 12U;
        j_a1.max_tokens = 4;
        auto t_a1 = q_a1.submit(j_a1);
        drain_owner(s_a1.runtime(), q_a1);
        s_a1.lane_store()->flush_disk_roots();
        check(finished(t_a1, error) == solo(prompt_a, 4) && error.empty(),
              "disk root burst_prefix_align: cold run == solo");
        check(s_a1.lane_store()->stats().disk_roots_saved == 1U && be_a1.saves == 1,
              "disk root burst_prefix_align: saved stable_prefix=8 despite burst_prefix_align=64 and skipped ephemeral_prefix");

        // Follow-up in same instance diverging at token index 12 hits ephemeral_prefix=12 in RAM!
        Rows prompt_eph = prompt_a;
        prompt_eph[12] = 999U;
        GenerationJob j_eph;
        j_eph.prompt = prompt_eph;
        j_eph.stable_prefix = 8U;
        j_eph.max_tokens = 4;
        auto t_eph = q_a1.submit(j_eph);
        drain_owner(s_a1.runtime(), q_a1);
        check(finished(t_eph, error) == solo(prompt_eph, 4) && error.empty() && t_eph->stats().cached_tokens == 12U,
              "ephemeral_prefix: follow-up hits RAM checkpoint at 12 rows");

        // Fresh instance reloads ONLY the 8-token disk root (ephemeral_prefix=12 was never persisted to disk).
        LaneBackend be_a2(2);
        be_a2.alignment = 1U;
        GenerationQueue q_a2;
        CohortSession s_a2(q_a2, be_a2, cfg_align, make_align_hooks());
        GenerationJob j_a2;
        j_a2.prompt = prompt_b;
        j_a2.stable_prefix = 8U;
        j_a2.max_tokens = 4;
        auto t_a2 = q_a2.submit(j_a2);
        drain_owner(s_a2.runtime(), q_a2);
        check(finished(t_a2, error) == solo(prompt_b, 4) && error.empty() && t_a2->stats().cached_tokens == 8U,
              "disk root burst_prefix_align: fresh instance reloads 8-row disk root");
        check(s_a2.lane_store()->stats().disk_roots_loaded == 1U,
              "disk root burst_prefix_align: loaded once from disk");
        fs::remove_all(align_dir);
    }

    // 4. Corrupted lane bytes are rejected fail-closed without crash and corrupt dir is deleted.
    {
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");
        const auto lane_file = (generation_of(saved_root_dir.string()) / "lane").string();
        std::vector<std::uint8_t> raw;
        session::checkpoint_io::read(lane_file, raw, session::checkpoint_io::DirectIo::buffered, false);
        raw[raw.size() / 2U] ^= 0x5AU;
        session::checkpoint_io::atomic_write(lane_file, std::as_bytes(std::span(raw)));

        LaneBackend be5(2);
        be5.alignment = 4U;
        CohortRetention ret = retention(false);
        ret.disk_root_dir = dir;
        CohortLaneStore home5(be5, ret);
        CohortRequest req = request(1U, prompt_b, 4U);
        req.stable_prefix = 8U;
        req.retain = false;  // do not re-save so we can verify fail-closed deletion
        check(home5.admit(0U, req) == 0U, "disk root corrupt: admit misses cleanly without throwing");
        check(home5.stats().disk_roots_rejected == 1U && home5.stats().disk_roots_loaded == 0U && be5.loads == 0,
              "disk root corrupt: checksum rejected before backend load");
        check(!fs::exists(saved_root_dir), "disk root corrupt: fail-closed removed corrupted root directory");
    }

    fs::remove_all(dir);
}

void test_disk_root_fault_containment() {
    namespace fs = std::filesystem;
    namespace io = session::checkpoint_io;
    const auto dir = (fs::temp_directory_path() / "strix-cohort-disk-root-containment-test").string();
    fs::remove_all(dir);
    ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");

    const Rows sys = {1, 2, 3, 4, 5, 6, 7, 8};
    Rows prompt_a = sys;
    for (std::uint32_t t : {10U, 11U, 12U, 13U, 14U, 15U}) prompt_a.push_back(t);
    Rows prompt_b = sys;
    for (std::uint32_t t : {20U, 21U, 22U, 23U, 24U, 25U}) prompt_b.push_back(t);

    const auto make_hooks = [&](std::uint64_t fixed_row_bytes = 0U) {
        CohortSessionHooks hooks;
        hooks.retention = retention(false);
        hooks.retention.disk_root_dir = dir;
        hooks.retention.fixed_prefill_row_bytes = fixed_row_bytes;
        return hooks;
    };
    CohortConfig cfg = config(nullptr);
    cfg.prompt_share = 0.0;
    std::string error;

    // 1. Seed a valid root on disk.
    {
        LaneBackend be(2);
        be.alignment = 4U;
        GenerationQueue q;
        CohortSession s(q, be, cfg, make_hooks());
        GenerationJob j;
        j.prompt = prompt_a;
        j.stable_prefix = 8U;
        j.max_tokens = 4;
        auto t = q.submit(j);
        drain_owner(s.runtime(), q);
        s.lane_store()->flush_disk_roots();
        check(finished(t, error) == solo(prompt_a, 4) && error.empty(), "disk root containment: seed == solo");
        check(s.lane_store()->stats().disk_roots_saved == 1U && be.saves == 1, "disk root containment: seeded once");
    }
    fs::path saved_root_dir;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_directory() && entry.path().filename().string().rfind("root-", 0) == 0U) {
            saved_root_dir = entry.path();
            break;
        }
    }
    check(!saved_root_dir.empty(), "disk root containment: root directory exists");
    const auto gen1 = generation_of(saved_root_dir.string());
    const std::string lock_name = "." + saved_root_dir.filename().string() + ".lock";

    // 2. Held shared lock must NOT block save_disk_root (same thread would deadlock if blocking!).
    {
        const io::DirectoryLock shared_lock(dir, io::LockMode::nonblocking, lock_name,
                                            io::LockRange::platform_default, io::LockAccess::shared);
        LaneBackend be(2);
        be.alignment = 4U;
        CohortRetention ret = retention(false);
        ret.disk_root_dir = dir;
        CohortLaneStore home(be, ret);
        CohortRequest req = request(1U, prompt_b, 4U);
        req.stable_prefix = 8U;
        req.reuse = false;
        req.retain = true;
        check(home.admit(0U, req) == 0U, "disk root shared lock save: cold admit");
        be.prefill(0U, std::span(prompt_b).first(8U), true);
        home.prompt_read(0U, req, std::span(prompt_b).first(8U));
        home.flush_disk_roots();
        home.retire(0U, req, prompt_b, true);
        be.release(0U);
        check(be.saves == 0 && home.stats().disk_roots_saved == 0U,
              "disk root shared lock save: skipped immediately without blocking");
        check(generation_of(saved_root_dir.string()) == gen1,
              "disk root shared lock save: published generation untouched");
    }

    // 3. Valid identical already-published root skips redundant rewrite (e.g., after RAM eviction).
    {
        LaneBackend be(2);
        be.alignment = 4U;
        CohortRetention ret = retention(false);
        ret.disk_root_dir = dir;
        CohortLaneStore home(be, ret);
        CohortRequest req = request(2U, prompt_b, 4U);
        req.stable_prefix = 8U;
        req.reuse = false;  // bypasses load so RAM is cold while disk already holds the identical valid root
        req.retain = true;
        check(home.admit(0U, req) == 0U, "disk root identical skip: cold admit");
        be.prefill(0U, std::span(prompt_b).first(8U), true);
        home.prompt_read(0U, req, std::span(prompt_b).first(8U));
        home.flush_disk_roots();
        home.retire(0U, req, prompt_b, true);
        be.release(0U);
        check(be.saves == 0 && home.stats().disk_roots_saved == 0U,
              "disk root identical skip: skipped rewriting valid published root");
        check(generation_of(saved_root_dir.string()) == gen1,
              "disk root identical skip: existing generation preserved");
    }

    // 4. After a declined restore of a disk-loaded root, save_disk_root MUST NOT skip (repairs disk root).
    {
        LaneBackend be(2);
        be.alignment = 4U;
        be.decline = true;  // forces peer/backend refusal on restore of disk-loaded snapshot
        GenerationQueue q;
        CohortSession s(q, be, cfg, make_hooks());
        GenerationJob j;
        j.prompt = prompt_b;
        j.stable_prefix = 8U;
        j.max_tokens = 4;
        auto t = q.submit(j);
        drain_owner(s.runtime(), q);
        s.lane_store()->flush_disk_roots();
        check(finished(t, error) == solo(prompt_b, 4) && error.empty() && t->stats().cached_tokens == 0U,
              "disk root declined repair: runs cold with solo ids");
        check(s.lane_store()->stats().disk_roots_saved == 1U && be.saves == 1,
              "disk root declined repair: did not skip save after declined disk restore");
        check(generation_of(saved_root_dir.string()) != gen1,
              "disk root declined repair: published a repaired generation");
    }

    // 5. Corrupt cleanup must re-read manifest under exclusive lock and preserve a concurrently republished root.
    {
        const auto repub_dir = (fs::temp_directory_path() / "strix-cohort-disk-root-repub-test").string();
        const auto stage_dir = (fs::temp_directory_path() / "strix-cohort-disk-root-repub-stage").string();
        fs::remove_all(repub_dir);
        fs::remove_all(stage_dir);

        // Create G1 in repub_dir and G2 in stage_dir (both valid fixed-row roots for the same prompt).
        for (const auto* target : {&repub_dir, &stage_dir}) {
            LaneBackend be(2);
            be.alignment = 4U;
            CohortRetention ret = retention(false);
            ret.disk_root_dir = *target;
            ret.fixed_prefill_row_bytes = sizeof(std::uint32_t);
            CohortLaneStore home(be, ret);
            CohortRequest req = request(1U, prompt_a, 4U);
            req.stable_prefix = 8U;
            check(home.admit(0U, req) == 0U, "repub setup: cold admit");
            be.prefill(0U, std::span(prompt_a).first(8U), true);
            home.prompt_read(0U, req, std::span(prompt_a).first(8U));
            home.flush_disk_roots();
            home.retire(0U, req, prompt_a, true);
            be.release(0U);
        }
        fs::path root1, root2;
        for (const auto& entry : fs::directory_iterator(repub_dir))
            if (entry.is_directory() && entry.path().filename().string().rfind("root-", 0) == 0U) root1 = entry.path();
        for (const auto& entry : fs::directory_iterator(stage_dir))
            if (entry.is_directory() && entry.path().filename().string().rfind("root-", 0) == 0U) root2 = entry.path();
        check(!root1.empty() && !root2.empty() && root1.filename() == root2.filename(),
              "repub setup: matching root hashes");
        const auto g1 = generation_of(root1.string());
        const auto g2 = generation_of(root2.string());
        check(g1.filename() != g2.filename(), "repub setup: distinct generations");

        // Trigger CorruptGenerationError on G1 while a concurrent republish swaps G2 + manifest into root1.
        LaneBackend be_race(2);
        be_race.alignment = 4U;
        be_race.load_bytes_override = 16U;  // wrong fixed-size byte count -> CorruptGenerationError after reading G1
        be_race.on_after_load_lane_state = [&](const std::string&) {
            fs::copy(g2, root1 / g2.filename(), fs::copy_options::recursive);
            fs::copy_file(root2 / "manifest", root1 / "manifest", fs::copy_options::overwrite_existing);
            fs::remove_all(g1);
        };
        CohortRetention ret_race = retention(false);
        ret_race.disk_root_dir = repub_dir;
        ret_race.fixed_prefill_row_bytes = sizeof(std::uint32_t);
        CohortLaneStore home_race(be_race, ret_race);
        CohortRequest req = request(2U, prompt_b, 4U);
        req.stable_prefix = 8U;
        req.retain = false;
        check(home_race.admit(0U, req) == 0U && home_race.stats().disk_roots_rejected == 1U,
              "repub cleanup: G1 rejected as corrupt");
        check(fs::exists(root1) && generation_of(root1.string()).filename() == g2.filename(),
              "repub cleanup: concurrently republished G2 was preserved");

        // Reloading G2 cleanly succeeds.
        LaneBackend be_ok(2);
        be_ok.alignment = 4U;
        CohortLaneStore home_ok(be_ok, ret_race);
        check(home_ok.admit(0U, req) == 8U && home_ok.stats().disk_roots_loaded == 1U,
              "repub cleanup: preserved G2 loads cleanly");

        // Control: when generation is unchanged under exclusive lock, corrupt root IS deleted and peer discard notified.
        LaneBackend be_unchanged(2);
        be_unchanged.alignment = 4U;
        be_unchanged.load_bytes_override = 16U;
        CohortLaneStore home_unchanged(be_unchanged, ret_race);
        check(home_unchanged.admit(0U, req) == 0U && home_unchanged.stats().disk_roots_rejected == 1U,
              "repub cleanup control: unchanged G2 rejected");
        check(!fs::exists(root1), "repub cleanup control: unchanged corrupt root directory deleted");
        check(be_unchanged.discarded.size() == 1U && fs::path(be_unchanged.discarded.front().first) == root1 &&
                  be_unchanged.discarded.front().second.empty(),
              "repub cleanup control: notified peer discard for deleted corrupt root");

        fs::remove_all(repub_dir);
        fs::remove_all(stage_dir);
    }

    // 5b. C2: When restoring a disk-loaded root throws, purge it from RAM and mark for repair before rethrowing.
    {
        const auto gen_before = generation_of(saved_root_dir.string());
        LaneBackend be_throw(2);
        be_throw.alignment = 4U;
        be_throw.fail = true;  // restore_lane throws
        CohortRetention ret_throw = retention(false);
        ret_throw.disk_root_dir = dir;
        CohortLaneStore home_throw(be_throw, ret_throw);
        CohortRequest req = request(1U, prompt_b, 4U);
        req.stable_prefix = 8U;
        bool threw = false;
        try {
            (void)home_throw.admit(0U, req);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "disk root throw repair: admit rethrew restore failure");
        check(home_throw.stats().restore_failed == 1U && home_throw.stats().entries == 0U,
              "disk root throw repair: poisoned disk root purged from RAM");
        home_throw.retire(0U, req, {}, false);
        be_throw.release(0U);

        // Next request (with backend healthy) runs cold instead of hitting poisoned RAM and repairs disk root.
        be_throw.fail = false;
        CohortRequest req2 = request(2U, prompt_b, 4U);
        req2.stable_prefix = 8U;
        req2.reuse = false;  // bypass reload to verify repair flag prevents identical-root skip on save
        req2.retain = true;
        check(home_throw.admit(0U, req2) == 0U, "disk root throw repair: next request runs cold");
        be_throw.prefill(0U, std::span(prompt_b).first(8U), true);
        home_throw.prompt_read(0U, req2, std::span(prompt_b).first(8U));
        home_throw.flush_disk_roots();
        home_throw.retire(0U, req2, prompt_b, true);
        be_throw.release(0U);
        check(home_throw.stats().disk_roots_saved == 1U && be_throw.saves == 1 &&
                  generation_of(saved_root_dir.string()) != gen_before,
              "disk root throw repair: marked for repair and republished new generation");
    }

    // 5c. C1: Abandoned save after save_lane_state notifies peer discard with the abandoned generation token.
    {
        const auto ab_dir = (fs::temp_directory_path() / "strix-cohort-abandon-discard-test").string();
        fs::remove_all(ab_dir);
        LaneBackend be_ab(2);
        be_ab.alignment = 4U;
        be_ab.async_save_safe = false;  // thread-local checkpoint_io::faults() targets synchronous save path
        CohortRetention ret_ab = retention(false);
        ret_ab.disk_root_dir = ab_dir;
        CohortLaneStore home_ab(be_ab, ret_ab);
        CohortRequest req = request(1U, prompt_a, 4U);
        req.stable_prefix = 8U;
        check(home_ab.admit(0U, req) == 0U, "abandon discard: cold admit");
        be_ab.prefill(0U, std::span(prompt_a).first(8U), true);
        // 1st replace = lane_state_file::write succeeds; 2nd replace = turn file fails -> Abandon fires peer discard.
        io::faults() = {};
        io::faults().fail = io::Operation::replace;
        io::faults().skip = 1;
        home_ab.prompt_read(0U, req, std::span(prompt_a).first(8U));
        io::faults() = {};
        home_ab.retire(0U, req, prompt_a, true);
        be_ab.release(0U);
        check(be_ab.saves == 1 && home_ab.stats().disk_roots_saved == 0U,
              "abandon discard: lane saved locally before turn write failed");
        check(be_ab.discarded.size() == 1U && !be_ab.discarded.front().second.empty(),
              "abandon discard: peer discard notified with abandoned generation token");
        fs::remove_all(ab_dir);
    }

    // 6. load_turn retries once when manifest generation changes concurrently mid-load.
    {
        const auto turn_dir = (fs::temp_directory_path() / "strix-cohort-load-turn-retry-test").string();
        fs::remove_all(turn_dir);
        auto turn_of = [](const GenerationJob& job) -> std::shared_ptr<const CohortTurn> {
            if (job.session_id.empty()) return {};
            auto t = std::make_shared<CohortTurn>();
            t->metadata = {job.session_id, "chat-v1", "one-node", ""};
            t->max_state_bytes = 1U << 16;
            return t;
        };
        CohortSessionHooks turn_hooks;
        turn_hooks.retention = retention(true);
        turn_hooks.turn = turn_of;
        CohortTurn turn;
        turn.metadata = {"retry-conv", "chat-v1", "one-node", ""};
        turn.max_state_bytes = 1U << 16;

        GenerationJob j1;
        j1.prompt = prompt_a;
        j1.max_tokens = 4;
        j1.session_id = "retry-conv";

        LaneBackend be_a(2), be_b(2);
        be_a.reusable = be_b.reusable = true;
        GenerationQueue q_a, q_b;
        CohortSession s_a(q_a, be_a, cfg, turn_hooks), s_b(q_b, be_b, cfg, turn_hooks);
        auto ta = q_a.submit(j1);
        drain_owner(s_a.runtime(), q_a);
        const auto a_ids = finished(ta, error);

        auto tb1 = q_b.submit(j1);
        drain_owner(s_b.runtime(), q_b);
        (void)finished(tb1, error);
        GenerationJob j2 = j1;
        j2.prompt.insert(j2.prompt.end(), a_ids.begin(), a_ids.end());
        j2.prompt.push_back(4U);
        auto tb2 = q_b.submit(j2);
        drain_owner(s_b.runtime(), q_b);
        const auto b_ids = finished(tb2, error);

        const CohortTurnAttachment att_a{"note", {std::byte{'A'}}};
        const CohortTurnAttachment att_b{"note", {std::byte{'B'}}};
        check(s_a.lane_store()->save_turn(turn, turn_dir, std::span(&att_a, 1U)),
              "load_turn retry: turn A published");

        LaneBackend be_loader(2);
        be_loader.reusable = true;
        int hook_calls = 0;
        be_loader.on_load_lane_state = [&](const std::string&) {
            if (++hook_calls == 1) {
                // Concurrently publish turn B and remove turn A's generation right before reading A's lane file.
                check(s_b.lane_store()->save_turn(turn, turn_dir, std::span(&att_b, 1U)),
                      "load_turn retry: concurrent save of turn B succeeded");
            }
        };
        GenerationQueue q_loader;
        CohortSession s_loader(q_loader, be_loader, cfg, turn_hooks);
        std::vector<CohortTurnAttachment> loaded_att;
        check(s_loader.lane_store()->load_turn(turn, turn_dir, &loaded_att),
              "load_turn retry: retried once after concurrent generation change and succeeded");
        check(hook_calls == 2, "load_turn retry: invoked backend load on both attempts");
        check(loaded_att.size() == 1U && loaded_att.front().bytes == att_b.bytes,
              "load_turn retry: loaded turn B's attachment");
        GenerationJob j3 = j2;
        j3.prompt.insert(j3.prompt.end(), b_ids.begin(), b_ids.end());
        j3.prompt.push_back(7U);
        auto tc = q_loader.submit(j3);
        drain_owner(s_loader.runtime(), q_loader);
        const auto c_ids = finished(tc, error);
        check(error.empty() && c_ids == solo(j3.prompt, 4) && s_loader.lane_store()->stats().turn_hits == 1U,
              "load_turn retry: loaded turn B restored cleanly with solo ids");
        fs::remove_all(turn_dir);
    }

    fs::remove_all(dir);
}

void test_aligned_capture_with_stable_prefix() {
    // 1. aligned_capture_boundary uses prompt_rows = prompt.size() - (whole ? 0 : 1).
    {
        LaneBackend be(2);
        be.alignment = 4U;
        CohortLaneStore home(be, retention(false));

        // !whole: prompt.size()==12 -> prompt_rows==11 -> aligned boundary is 8 (not 0!).
        CohortRequest r12 = request(1U, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 4U);
        check(home.aligned_capture_boundary(r12, 0U) == 8U,
              "aligned_capture_boundary(!whole): prompt.size()==12 aligns prompt_rows=11 to 8");

        // !whole: prompt.size()==13 -> prompt_rows==12 (already aligned) -> boundary is 0 (no double capture).
        CohortRequest r13 = request(2U, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}, 4U);
        check(home.aligned_capture_boundary(r13, 0U) == 0U,
              "aligned_capture_boundary(!whole): prompt.size()==13 has prompt_rows=12 aligned, returns 0");
    }

    // 2. Chat with stable_prefix=8 and unaligned prompt (14 tokens, prompt_rows=13, align=4)
    //    captures BOTH the 8-token system root AND the 12-token aligned prompt boundary.
    {
        LaneBackend be(2);
        be.alignment = 4U;
        GenerationQueue queue;
        CohortConfig cfg = config(nullptr);
        cfg.prompt_share = 0.0;
        CohortSessionHooks hooks;
        hooks.retention = retention(false);
        CohortSession sess(queue, be, cfg, hooks);

        const Rows sys = {1, 2, 3, 4, 5, 6, 7, 8};
        Rows turn1 = sys;
        for (std::uint32_t t : {10U, 11U, 12U, 13U, 14U, 15U}) turn1.push_back(t);  // 14 tokens, prompt_rows=13

        GenerationJob j1;
        j1.prompt = turn1;
        j1.stable_prefix = 8U;
        j1.max_tokens = 4;
        auto t1 = queue.submit(j1);
        drain_owner(sess.runtime(), queue);
        std::string error;
        check(finished(t1, error) == solo(turn1, 4) && error.empty(), "stable+aligned: turn1 == solo");
        check(sess.lane_store()->stats().checkpoints == 2U,
              "stable+aligned: turn1 captured both stable_prefix=8 and aligned boundary=12");

        // Follow-up turn extending turn1 hits the 12-token aligned checkpoint!
        Rows turn2 = turn1;
        turn2.insert(turn2.end(), {16U, 17U, 18U});
        GenerationJob j2;
        j2.prompt = turn2;
        j2.stable_prefix = 8U;
        j2.max_tokens = 4;
        auto t2 = queue.submit(j2);
        drain_owner(sess.runtime(), queue);
        check(finished(t2, error) == solo(turn2, 4) && error.empty() && t2->stats().cached_tokens == 12U,
              "stable+aligned: turn2 restores 12-row aligned boundary");

        // Different chat with same system prompt hits the 8-token stable_prefix root!
        Rows other = sys;
        for (std::uint32_t t : {50U, 51U, 52U, 53U}) other.push_back(t);
        GenerationJob j3;
        j3.prompt = other;
        j3.stable_prefix = 8U;
        j3.max_tokens = 4;
        auto t3 = queue.submit(j3);
        drain_owner(sess.runtime(), queue);
        check(finished(t3, error) == solo(other, 4) && error.empty() && t3->stats().cached_tokens == 8U,
              "stable+aligned: other chat restores 8-row system prompt root");
    }
}

void test_disk_root_pr4_hardening() {
    namespace fs = std::filesystem;
    namespace io = session::checkpoint_io;
    namespace image_io = session::state_image;
    const auto base = fs::temp_directory_path() / "strix-cohort-disk-root-pr4-test";
    fs::remove_all(base);

    // 1. Async background writer: slow/queued saves do not block prompt_read; shutdown drops queued saves and finishes only the active one.
    {
        const auto dir = (base / "async-shutdown").string();
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool first_started = false;
        bool release_saves = false;
        int entered_saves = 0;

        LaneBackend be(2);
        be.alignment = 4U;
        be.async_save_safe = true;
        be.on_save_lane_state = [&](const std::string&) {
            std::unique_lock<std::mutex> lock(gate_mu);
            ++entered_saves;
            first_started = true;
            gate_cv.notify_all();
            gate_cv.wait(lock, [&] { return release_saves; });
        };

        const Rows r1 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const Rows r2 = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        const Rows r3 = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

        std::thread releaser;
        {
            CohortRetention ret = retention(false);
            ret.disk_root_dir = dir;
            CohortLaneStore home(be, ret);

            const auto enqueue_root = [&](std::uint64_t id, const Rows& p) {
                CohortRequest req = request(id, p, 2U);
                req.stable_prefix = 8U;
                req.reuse = false;
                check(home.admit(0U, req) == 0U, "async shutdown: cold admit");
                be.prefill(0U, std::span(p).first(8U), true);
                home.prompt_read(0U, req, std::span(p).first(8U));
                home.retire(0U, req, p, true);
                be.release(0U);
            };

            enqueue_root(1U, r1);
            // Wait until the background writer has entered save #1 (proving prompt_read returned before save completed).
            {
                std::unique_lock<std::mutex> lock(gate_mu);
                const bool started = gate_cv.wait_for(lock, std::chrono::seconds(5), [&] { return first_started; });
                check(started, "async shutdown: background writer started save #1 while prompt_read already returned");
            }
            check(be.saves.load(std::memory_order_relaxed) == 0,
                  "async shutdown: save #1 still blocked in background while owner thread continues");

            // Queue saves #2 and #3 while save #1 is still blocked!
            enqueue_root(2U, r2);
            enqueue_root(3U, r3);
            check(be.saves.load(std::memory_order_relaxed) == 0,
                  "async shutdown: queued saves #2 and #3 did not block owner thread");

            // Release the gate asynchronously after a short pause while ~CohortLaneStore() is stopping.
            releaser = std::thread([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                {
                    std::lock_guard<std::mutex> lock(gate_mu);
                    release_saves = true;
                }
                gate_cv.notify_all();
            });
        }  // ~CohortLaneStore() MUST drop queued saves #2/#3 and finish only active save #1!
        releaser.join();

        check(be.saves.load(std::memory_order_relaxed) == 1 && entered_saves == 1,
              "async shutdown: destructor finished only the active save and dropped queued saves");
        unsigned root_dirs = 0U;
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.is_directory() && entry.path().filename().string().rfind("root-", 0) == 0U) {
                check(fs::exists(entry.path() / "manifest"), "async shutdown: active root has published manifest");
                ++root_dirs;
            }
        }
        check(root_dirs == 1U, "async shutdown: only the active root directory published");

        // Fresh store reloads active root r1 and misses dropped r2/r3.
        LaneBackend be_load(2);
        be_load.alignment = 4U;
        CohortRetention ret_load = retention(false);
        ret_load.disk_root_dir = dir;
        CohortLaneStore home_load(be_load, ret_load);
        {
            CohortRequest req = request(10U, r1, 2U);
            req.stable_prefix = 8U;
            req.retain = false;
            check(home_load.admit(0U, req) == 8U, "async shutdown: fresh store reloads active root r1");
            home_load.retire(0U, req, {}, false);
            be_load.release(0U);
        }
        for (const auto* p : {&r2, &r3}) {
            CohortRequest req = request(11U, *p, 2U);
            req.stable_prefix = 8U;
            req.retain = false;
            check(home_load.admit(0U, req) == 0U, "async shutdown: dropped queued roots were not written");
            home_load.retire(0U, req, {}, false);
            be_load.release(0U);
        }
        check(home_load.stats().disk_roots_loaded == 1U, "async shutdown: reloaded only the 1 active root");
    }

    // 1b. Async pending byte cap bounds queued snapshots alongside the 16-count cap; flush_disk_roots drains accepted jobs.
    {
        const auto dir = (base / "async-byte-cap").string();
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool first_started = false;
        bool release_saves = false;

        LaneBackend be(2);
        be.alignment = 4U;
        be.async_save_safe = true;
        be.on_save_lane_state = [&](const std::string&) {
            std::unique_lock<std::mutex> lock(gate_mu);
            first_started = true;
            gate_cv.notify_all();
            gate_cv.wait(lock, [&] { return release_saves; });
        };

        const Rows r1 = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        const Rows r2 = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30};
        const Rows r3 = {31, 32, 33, 34, 35, 36, 37, 38, 39, 40};

        CohortRetention ret = retention(false);
        ret.disk_root_dir = dir;
        // Each 8-token snapshot is 32 B rank payload + 32 B token ids = 64 B.
        // Cap pending queue at 96 B so at most 1 queued snapshot fits while save #1 is active.
        ret.disk_root_max_pending_bytes = 96U;
        CohortLaneStore home(be, ret);

        const auto enqueue_root = [&](std::uint64_t id, const Rows& p) {
            CohortRequest req = request(id, p, 2U);
            req.stable_prefix = 8U;
            req.reuse = false;
            check(home.admit(0U, req) == 0U, "async byte cap: cold admit");
            be.prefill(0U, std::span(p).first(8U), true);
            home.prompt_read(0U, req, std::span(p).first(8U));
            home.retire(0U, req, p, true);
            be.release(0U);
        };

        enqueue_root(1U, r1);
        {
            std::unique_lock<std::mutex> lock(gate_mu);
            check(gate_cv.wait_for(lock, std::chrono::seconds(5), [&] { return first_started; }),
                  "async byte cap: save #1 active");
        }
        enqueue_root(2U, r2);  // queued (64 B <= 96 B)
        enqueue_root(3U, r3);  // dropped (64 + 64 = 128 B > 96 B)

        {
            std::lock_guard<std::mutex> lock(gate_mu);
            release_saves = true;
        }
        gate_cv.notify_all();
        home.flush_disk_roots();

        check(be.saves.load(std::memory_order_relaxed) == 2 && home.stats().disk_roots_saved == 2U,
              "async byte cap: active save #1 + in-budget save #2 flushed, over-budget save #3 dropped");
    }

    // 2. Byte quota / GC: STRIX_SERVE_DISK_ROOT_MAX_MB validation, oldest-first eviction, and busy-lock skip.
    {
        const auto dir = (base / "quota-gc").string();
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");

        // Invalid STRIX_SERVE_DISK_ROOT_MAX_MB values must throw std::invalid_argument.
        for (const char* bad : {"0", "abc", "-5"}) {
            ScopedEnv bad_max("STRIX_SERVE_DISK_ROOT_MAX_MB", bad);
            LaneBackend be_bad(1);
            CohortRetention ret_bad = retention(false);
            ret_bad.disk_root_dir = dir;
            bool threw = false;
            try {
                CohortLaneStore home_bad(be_bad, ret_bad);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, std::string("quota gc: invalid STRIX_SERVE_DISK_ROOT_MAX_MB=") + bad + " throws");
        }

        const auto list_roots = [&](const std::string& d) {
            std::vector<fs::path> out;
            if (!fs::exists(d)) return out;
            for (const auto& entry : fs::directory_iterator(d)) {
                if (entry.is_directory() && entry.path().filename().string().rfind("root-", 0) == 0U)
                    out.push_back(entry.path());
            }
            return out;
        };
        const auto dir_size = [](const fs::path& p) {
            std::uint64_t total = 0;
            for (const auto& entry : fs::recursive_directory_iterator(p)) {
                if (entry.is_regular_file()) total += entry.file_size();
            }
            return total;
        };

        // Seed root A (oldest) and root B (middle) with generous quota first to measure exact per-root bytes.
        const Rows pA = prompt_of(132U, 1U);
        const Rows pB = prompt_of(132U, 2U);
        const Rows pC = prompt_of(132U, 3U);
        const Rows pD = prompt_of(132U, 4U);
        fs::path rootA, rootB;
        std::uint64_t single_root_bytes = 0;
        {
            LaneBackend be(1);
            be.alignment = 4U;
            CohortRetention ret = retention(false);
            ret.disk_root_dir = dir;
            CohortLaneStore home(be, ret);
            auto save_one = [&](std::uint64_t id, const Rows& p) {
                CohortRequest req = request(id, p, 2U);
                req.stable_prefix = 128U;
                req.reuse = false;
                check(home.admit(0U, req) == 0U, "quota gc seed: cold admit");
                be.prefill(0U, std::span(p).first(128U), true);
                home.prompt_read(0U, req, std::span(p).first(128U));
                home.flush_disk_roots();
                home.retire(0U, req, p, true);
                be.release(0U);
            };
            save_one(1U, pA);
            auto roots = list_roots(dir);
            check(roots.size() == 1U, "quota gc: root A created");
            rootA = roots.front();
            single_root_bytes = dir_size(rootA);
            save_one(2U, pB);
            roots = list_roots(dir);
            check(roots.size() == 2U, "quota gc: root B created");
            for (const auto& r : roots) if (r != rootA) rootB = r;
        }
        // Set deterministic mtimes: rootA oldest (-120s), rootB middle (-60s).
        const auto now_ft = fs::file_time_type::clock::now();
        fs::last_write_time(rootA / "manifest", now_ft - std::chrono::seconds(120));
        fs::last_write_time(rootB / "manifest", now_ft - std::chrono::seconds(60));

        // 2a. Quota allows ~2 roots: saving root C while rootA is locked (shared reader) must SKIP rootA
        //     without blocking and evict rootB instead!
        fs::path rootC;
        {
            const std::string lock_a = "." + rootA.filename().string() + ".lock";
            const io::DirectoryLock busy_reader_a(dir, io::LockMode::nonblocking, lock_a,
                                                  io::LockRange::platform_default, io::LockAccess::shared);
            LaneBackend be(1);
            be.alignment = 4U;
            CohortRetention ret = retention(false);
            ret.disk_root_dir = dir;
            ret.disk_root_max_bytes = single_root_bytes * 2U + 64U;
            CohortLaneStore home(be, ret);
            CohortRequest req = request(3U, pC, 2U);
            req.stable_prefix = 128U;
            req.reuse = false;
            check(home.admit(0U, req) == 0U, "quota gc busy skip: cold admit C");
            be.prefill(0U, std::span(pC).first(128U), true);
            home.prompt_read(0U, req, std::span(pC).first(128U));
            home.flush_disk_roots();
            home.retire(0U, req, pC, true);
            be.release(0U);
            check(home.stats().disk_roots_saved == 1U && home.stats().disk_roots_evicted == 1U,
                  "quota gc busy skip: saved C and evicted 1 unlocked root");
            check(fs::exists(rootA), "quota gc busy skip: locked oldest root A was preserved");
            check(!fs::exists(rootB), "quota gc busy skip: unlocked next-oldest root B was evicted");
            check(fs::exists(fs::path(dir) / ("." + rootB.filename().string() + ".lock")),
                  "quota gc busy skip: persistent lock file was NOT unlinked");
            for (const auto& r : list_roots(dir)) if (r != rootA) rootC = r;
            check(!rootC.empty() && fs::exists(rootC / "manifest"), "quota gc busy skip: newest root C preserved");
        }

        // 2b. Once rootA's lock is released, saving root D evicts rootA (oldest) cleanly!
        fs::last_write_time(rootA / "manifest", now_ft - std::chrono::seconds(120));
        fs::last_write_time(rootC / "manifest", now_ft - std::chrono::seconds(30));
        {
            LaneBackend be(1);
            be.alignment = 4U;
            CohortRetention ret = retention(false);
            ret.disk_root_dir = dir;
            ret.disk_root_max_bytes = single_root_bytes * 2U + 64U;
            CohortLaneStore home(be, ret);
            CohortRequest req = request(4U, pD, 2U);
            req.stable_prefix = 128U;
            req.reuse = false;
            check(home.admit(0U, req) == 0U, "quota gc oldest: cold admit D");
            be.prefill(0U, std::span(pD).first(128U), true);
            home.prompt_read(0U, req, std::span(pD).first(128U));
            home.flush_disk_roots();
            home.retire(0U, req, pD, true);
            be.release(0U);
            check(home.stats().disk_roots_evicted == 1U, "quota gc oldest: evicted 1 oldest root");
            check(!fs::exists(rootA), "quota gc oldest: unlocked oldest root A was evicted");
            check(fs::exists(rootC) && list_roots(dir).size() == 2U,
                  "quota gc oldest: root C and root D remain within quota");
        }

        // 2c. STRIX_SERVE_DISK_ROOT_MAX_MB=1 env var enforces a 1 MiB byte quota without programmatic override.
        {
            const auto env_dir = (base / "quota-env-mb").string();
            ScopedEnv max_mb("STRIX_SERVE_DISK_ROOT_MAX_MB", "1");
            // 160k tokens * 4 bytes = 640 KiB lane + 640 KiB turn > 1 MiB for 2 roots (~640 KiB each > 1 MiB combined).
            const Rows big1 = prompt_of(90000U, 11U);  // ~720 KiB total per root (360 KiB lane + 360 KiB turn)
            const Rows big2 = prompt_of(90000U, 12U);
            LaneBackend be(1);
            be.alignment = 4U;
            CohortRetention ret = retention(false);
            ret.policy.max_bytes = 16U << 20;
            ret.disk_root_dir = env_dir;
            CohortLaneStore home(be, ret);
            auto save_big = [&](std::uint64_t id, const Rows& p) {
                CohortRequest req = request(id, p, 2U);
                req.stable_prefix = 88000U;
                req.reuse = false;
                check(home.admit(0U, req) == 0U, "quota env mb: cold admit");
                be.prefill(0U, std::span(p).first(88000U), true);
                home.prompt_read(0U, req, std::span(p).first(88000U));
                home.flush_disk_roots();
                home.retire(0U, req, p, true);
                be.release(0U);
            };
            save_big(1U, big1);
            const auto first_roots = list_roots(env_dir);
            check(first_roots.size() == 1U, "quota env mb: first ~700 KiB root fits in 1 MiB");
            fs::last_write_time(first_roots.front() / "manifest", now_ft - std::chrono::seconds(60));
            save_big(2U, big2);
            check(home.stats().disk_roots_evicted == 1U && list_roots(env_dir).size() == 1U &&
                      !fs::exists(first_roots.front()),
                  "quota env mb: STRIX_SERVE_DISK_ROOT_MAX_MB=1 evicted oldest root when total exceeded 1 MiB");
        }
    }

    // 3. Single-pass digest: bit-identical format, cross-compat with legacy digest_file, single read on load, fail-closed corrupt.
    {
        const auto dir_fast = (base / "single-pass-fast").string();
        const auto dir_legacy = (base / "single-pass-legacy").string();
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");

        // Verify encode_digested produces byte-identical bytes and exact whole-file FNV-64 as state_image::encode + fnv64.
        std::vector<std::uint8_t> sample(200000U);
        for (std::size_t i = 0; i < sample.size(); ++i) sample[i] = static_cast<std::uint8_t>((i * 37U + 13U) & 0xFFU);
        std::uint64_t fast_fnv = 0;
        const auto fast_encoded = lane_state_file::encode_digested("compat-layout-v1", sample, &fast_fnv);
        image_io::Image legacy_img;
        legacy_img.layout = "compat-layout-v1";
        legacy_img.regions.push_back({"lane", std::vector<std::byte>(sample.size())});
        std::memcpy(legacy_img.regions[0].bytes.data(), sample.data(), sample.size());
        const auto legacy_encoded = image_io::encode(legacy_img);
        check(fast_encoded == legacy_encoded, "single-pass encode: byte-for-byte identical to state_image::encode");
        check(fast_fnv == image_io::fnv64(fast_encoded), "single-pass encode: whole-file FNV-64 matches full scan");
        std::uint64_t decoded_fnv = 0;
        const auto decoded = lane_state_file::decode_verified(fast_encoded, "compat-layout-v1", fast_fnv, &decoded_fnv);
        check(decoded == sample && decoded_fnv == fast_fnv,
              "single-pass decode: payload and whole-file FNV-64 match exactly");

        // Cross-compatibility: save with digested path, load with legacy path, and vice versa.
        const Rows p = prompt_of(32U, 7U);
        const auto save_root = [&](const std::string& d, bool digested) {
            LaneBackend be(1);
            be.alignment = 4U;
            be.use_digested_io = digested;
            CohortRetention ret = retention(false);
            ret.disk_root_dir = d;
            CohortLaneStore home(be, ret);
            CohortRequest req = request(1U, p, 2U);
            req.stable_prefix = 16U;
            check(home.admit(0U, req) == 0U, "single-pass cross: cold admit");
            be.prefill(0U, std::span(p).first(16U), true);
            home.prompt_read(0U, req, std::span(p).first(16U));
            home.flush_disk_roots();
            home.retire(0U, req, p, true);
            be.release(0U);
            check(home.stats().disk_roots_saved == 1U, "single-pass cross: saved");
        };
        save_root(dir_fast, true);
        save_root(dir_legacy, false);

        for (const auto& [d, load_digested, label] : std::vector<std::tuple<std::string, bool, const char*>>{
                 {dir_fast, false, "single-pass saved -> legacy loaded"},
                 {dir_legacy, true, "legacy saved -> single-pass loaded"},
                 {dir_fast, true, "single-pass saved -> single-pass loaded"}}) {
            LaneBackend be(1);
            be.alignment = 4U;
            be.use_digested_io = load_digested;
            CohortRetention ret = retention(false);
            ret.disk_root_dir = d;
            CohortLaneStore home(be, ret);
            CohortRequest req = request(2U, p, 2U);
            req.stable_prefix = 16U;
            req.retain = false;
            check(home.admit(0U, req) == 16U && home.stats().disk_roots_loaded == 1U && be.loads == 1, label);
            home.retire(0U, req, {}, false);
            be.release(0U);
        }

        // Corrupt lane bytes under single-pass load_lane_state_verified must fail-closed before backend load.
        fs::path root_fast;
        for (const auto& entry : fs::directory_iterator(dir_fast))
            if (entry.is_directory() && entry.path().filename().string().rfind("root-", 0) == 0U) root_fast = entry.path();
        const auto lane_path = (generation_of(root_fast.string()) / "lane").string();
        std::vector<std::uint8_t> raw;
        io::read(lane_path, raw, io::DirectIo::buffered, false);
        raw[raw.size() / 2U] ^= 0xA5U;
        io::atomic_write(lane_path, std::as_bytes(std::span(raw)));
        {
            LaneBackend be_bad(1);
            be_bad.alignment = 4U;
            be_bad.use_digested_io = true;
            CohortRetention ret = retention(false);
            ret.disk_root_dir = dir_fast;
            CohortLaneStore home_bad(be_bad, ret);
            CohortRequest req = request(3U, p, 2U);
            req.stable_prefix = 16U;
            req.retain = false;
            check(home_bad.admit(0U, req) == 0U && home_bad.stats().disk_roots_rejected == 1U && be_bad.loads == 0 &&
                      !fs::exists(root_fast),
                  "single-pass corrupt: checksum mismatch rejected fail-closed and corrupt root deleted");
        }
    }

    // 4. S3: deep disk root beats shallow RAM hit, deeper RAM hit beats disk without IO, and disk miss keeps shallow RAM hit.
    {
        const auto dir = (base / "s3-deep-beats-shallow").string();
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");

        const Rows deep_prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        const Rows shallow_prompt = {1, 2, 3, 4, 25, 26, 27, 28};  // shares first 4 tokens only
        const Rows deep_b = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 21, 22, 23, 24, 25, 26, 27, 28};
        const Rows deep_c = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 29, 30, 2, 3};
        const Rows missing_deep = {1, 2, 3, 4, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26};

        // Seed a 12-row disk root for deep_prompt[0..12].
        {
            LaneBackend be(1);
            be.alignment = 4U;
            CohortRetention ret = retention(false);
            ret.disk_root_dir = dir;
            CohortLaneStore home(be, ret);
            CohortDecoder dec(be, config(&home));
            auto r = request(1U, deep_prompt, 4U);
            r.stable_prefix = 12U;
            const auto res = run_one(dec, r);
            home.flush_disk_roots();
            check(res.error.empty() && res.ids == solo(deep_prompt, 4) && home.stats().disk_roots_saved == 1U,
                  "s3 seed: 12-row disk root saved");
        }

        // Fresh instance: populate a 4-row shallow RAM checkpoint first, then issue a request with stable_prefix=12.
        {
            LaneBackend be(1);
            be.alignment = 4U;
            CohortRetention ret = retention(false);
            ret.disk_root_dir = dir;
            CohortLaneStore home(be, ret);
            // Manually capture a 4-row shallow prefix in RAM.
            CohortRequest shallow_req = request(1U, shallow_prompt, 2U);
            check(home.admit(0U, shallow_req) == 0U, "s3 shallow setup: cold admit");
            be.prefill(0U, std::span(shallow_prompt).first(4U), true);
            home.prompt_read(0U, shallow_req, std::span(shallow_prompt).first(4U));
            home.retire(0U, shallow_req, shallow_prompt, true);
            be.release(0U);

            // Confirm missing_deep (no 12-row root on disk) falls back to the 4-row shallow RAM hit!
            CohortDecoder dec(be, config(&home));
            auto r_miss_disk = request(2U, missing_deep, 4U);
            r_miss_disk.stable_prefix = 12U;
            r_miss_disk.retain = false;
            const auto res_miss = run_one(dec, r_miss_disk);
            check(res_miss.error.empty() && res_miss.ids == solo(missing_deep, 4) && res_miss.restored == 4U &&
                      home.stats().disk_roots_loaded == 0U,
                  "s3 disk miss: preserves 4-row shallow RAM hit");

            // Now issue deep_b (matches 12-row disk root > 4-row RAM hit): MUST load 12-row deep disk root!
            auto r_deep = request(3U, deep_b, 4U);
            r_deep.stable_prefix = 12U;
            const auto res_deep = run_one(dec, r_deep);
            check(res_deep.error.empty() && res_deep.ids == solo(deep_b, 4) && res_deep.restored == 12U &&
                      home.stats().disk_roots_loaded == 1U && be.loads == 1,
                  "s3 deep disk beats shallow RAM: restored 12-row disk root over 4-row RAM hit");

            // Populate a 16-row RAM checkpoint, then issue deep_c (stable_prefix=12): RAM 16 >= disk 12 -> zero disk load!
            auto r_16 = request(4U, deep_prompt, 4U);
            r_16.stable_prefix = 12U;
            (void)run_one(dec, r_16);  // aligns 19 prompt rows to 16-row RAM checkpoint!
            auto r_deep_c = request(5U, deep_c, 4U);
            r_deep_c.stable_prefix = 12U;
            r_deep_c.retain = false;
            const auto res_c = run_one(dec, r_deep_c);
            check(res_c.error.empty() && res_c.ids == solo(deep_c, 4) && res_c.restored == 16U && be.loads == 1,
                  "s3 deeper RAM beats disk: restored 16-row RAM hit without re-reading disk");
        }
    }

    // 5. Leaf replay with disk root: scoped save/reload, RAM hit after first load, strict scope & generation isolation.
    {
        const auto dir = (base / "leaf-with-disk-root").string();
        ScopedEnv env("STRIX_SERVE_DISK_ROOT_CACHE", "1");

        const Rows sys = {1, 2, 3, 4, 5, 6, 7, 8};
        Rows pA = sys, pB = sys, pC = sys;
        for (std::uint32_t t : {10U, 11U, 12U, 13U, 14U, 15U}) pA.push_back(t);
        for (std::uint32_t t : {20U, 21U, 22U, 23U, 24U, 25U}) pB.push_back(t);
        for (std::uint32_t t : {29U, 28U, 27U, 26U, 25U, 24U}) pC.push_back(t);

        const auto make_leaf_req = [](std::uint64_t id, Rows p, const char* conv) {
            auto r = request(id, std::move(p), 4U);
            r.stable_prefix = 8U;
            r.cache_conversation = conv;
            r.cache_template = "chat-v1";
            return r;
        };

        // Instance 1: cold run with prompt_leaf_replay=true saves scoped disk root + RAM leaf.
        {
            LaneBackend be1(2);
            be1.whole = true;
            be1.alignment = 4U;
            CohortRetention ret = retention(false);
            ret.policy.max_bytes = 16U << 20;
            ret.disk_root_dir = dir;
            CohortLaneStore home1(be1, ret);
            auto cfg1 = config(&home1);
            cfg1.prompt_leaf_replay = true;
            CohortDecoder dec1(be1, cfg1);

            const auto cold = run_one(dec1, make_leaf_req(1U, pA, "tenant-a"));
            home1.flush_disk_roots();
            check(cold.error.empty() && cold.ids == solo(pA, 4) && cold.restored == 0U && !cold.leaf_replayed,
                  "leaf+disk inst1: cold run == solo");
            check(home1.stats().disk_roots_saved == 1U && home1.stats().leaves_kept == 1U,
                  "leaf+disk inst1: saved scoped disk root and RAM leaf");

            // Exact repeat hits RAM leaf directly.
            const auto leaf_hit = run_one(dec1, make_leaf_req(2U, pA, "tenant-a"));
            check(leaf_hit.error.empty() && leaf_hit.ids == cold.ids && leaf_hit.leaf_replayed &&
                      leaf_hit.restored == pA.size(),
                  "leaf+disk inst1: exact repeat hits RAM leaf");
        }

        // Instance 2 (restart): reloads scoped disk root for tenant-a, caches in RAM for follow-ups, isolates tenant-b & generation.
        {
            LaneBackend be2(2);
            be2.whole = true;
            be2.alignment = 4U;
            CohortRetention ret = retention(false);
            ret.policy.max_bytes = 16U << 20;
            ret.disk_root_dir = dir;
            CohortLaneStore home2(be2, ret);
            auto cfg2 = config(&home2);
            cfg2.prompt_leaf_replay = true;
            CohortDecoder dec2(be2, cfg2);

            // Different suffix, same scope ("tenant-a"): reloads 8-row scoped disk root!
            const auto warm_b = run_one(dec2, make_leaf_req(1U, pB, "tenant-a"));
            check(warm_b.error.empty() && warm_b.ids == solo(pB, 4) && warm_b.restored == 8U && !warm_b.leaf_replayed,
                  "leaf+disk inst2: reloaded 8-row scoped disk root without stale leaf logits");
            check(home2.stats().disk_roots_loaded == 1U && be2.loads == 1,
                  "leaf+disk inst2: loaded once from disk");

            // Third prompt, same scope ("tenant-a"): MUST hit RAM (0 extra disk reads)!
            const auto warm_c = run_one(dec2, make_leaf_req(2U, pC, "tenant-a"));
            check(warm_c.error.empty() && warm_c.ids == solo(pC, 4) && warm_c.restored == 8U && !warm_c.leaf_replayed,
                  "leaf+disk inst2: follow-up hits scoped RAM root");
            check(home2.stats().disk_roots_loaded == 1U && be2.loads == 1,
                  "leaf+disk inst2: zero redundant disk reloads on follow-up leaf requests");

            // Exact repeat of pB hits RAM leaf!
            const auto leaf_b = run_one(dec2, make_leaf_req(3U, pB, "tenant-a"));
            check(leaf_b.error.empty() && leaf_b.ids == warm_b.ids && leaf_b.leaf_replayed &&
                      leaf_b.restored == pB.size(),
                  "leaf+disk inst2: exact repeat after disk-root restore hits RAM leaf");

            // Different scope ("tenant-b") MUST miss both RAM and disk!
            const auto other_scope = run_one(dec2, make_leaf_req(4U, pB, "tenant-b"));
            home2.flush_disk_roots();
            check(other_scope.error.empty() && other_scope.ids == solo(pB, 4) && other_scope.restored == 0U &&
                      !other_scope.leaf_replayed,
                  "leaf+disk inst2: different scope misses tenant-a RAM and disk root");
            check(home2.stats().disk_roots_saved == 1U,
                  "leaf+disk inst2: tenant-b saved its own separate scoped disk root");

            // Changed plan epoch (++generation) MUST miss both RAM and disk!
            ++be2.generation;
            const auto other_gen = run_one(dec2, make_leaf_req(5U, pB, "tenant-a"));
            check(other_gen.error.empty() && other_gen.ids == solo(pB, 4) && other_gen.restored == 0U &&
                      !other_gen.leaf_replayed,
                  "leaf+disk inst2: changed plan generation misses both RAM and disk root");
        }
    }

    fs::remove_all(base);
}

void test_prefix_cache_eviction_tracking() {
    struct CaptureWriter final : HttpResponseWriter {
        int status = 0;
        std::string body;
        void send(int s, std::string_view, std::string_view b,
                  const std::vector<std::pair<std::string, std::string>>& = {}) override {
            status = s;
            body.assign(b);
        }
        bool begin_stream(int s, std::string_view,
                          const std::vector<std::pair<std::string, std::string>>& = {}) override {
            status = s;
            return true;
        }
        bool write(std::string_view chunk) override {
            body.append(chunk);
            return true;
        }
        void end_stream() override {}
        bool client_gone() const override { return false; }
    };

    // 1. CohortSession without retention leaves ApiConfig::prefix_cache_provider unset (backwards-compatible).
    {
        LaneBackend be(2);
        GenerationQueue q(4);
        CohortSession plain(q, be, config(nullptr));
        ApiConfig cfg;
        plain.configure_api(cfg);
        check(!cfg.prefix_cache_provider, "configure_api leaves prefix_cache_provider unset when retention is off");
        check(!plain.prefix_cache_eviction_status().has_value(),
              "CohortSession::prefix_cache_eviction_status is nullopt when retention is off");
        q.shutdown();
    }

    // 2. CohortSession with retention automatically binds ApiConfig::prefix_cache_provider,
    //    and real CohortLaneStore LRU / manual evictions flow through ApiService GET /api/status.
    {
        LaneBackend be(2);
        be.reusable = false;  // 1 prompt checkpoint per request
        GenerationQueue q(4);
        CohortConfig cfg = config(nullptr);
        cfg.prompt_share = 0.0;
        CohortSessionHooks hooks;
        hooks.retention = retention(false);
        hooks.retention.policy.max_entries = 2;
        hooks.retention.policy.max_bytes = 1U << 20;
        CohortSession sess(q, be, cfg, hooks);
        check(sess.lane_store() != nullptr, "eviction tracking: CohortSession created CohortLaneStore");

        // Respects an explicit caller-supplied provider.
        {
            ApiConfig custom;
            bool custom_called = false;
            custom.prefix_cache_provider = [&]() -> std::optional<PrefixCacheEvictionStatus> {
                custom_called = true;
                return PrefixCacheEvictionStatus{};
            };
            sess.configure_api(custom);
            (void)custom.prefix_cache_provider();
            check(custom_called, "configure_api preserves caller-supplied prefix_cache_provider");
        }

        ApiConfig api_cfg;
        api_cfg.model_id = "evict-unit";
        sess.configure_api(api_cfg);
        check(static_cast<bool>(api_cfg.prefix_cache_provider),
              "configure_api automatically binds prefix_cache_provider from CohortLaneStore");

        ApiService api(api_cfg, std::shared_ptr<const BpeTokenizer>{}, q, 1024, false);
        api.set_state("ready");

        auto fetch_status = [&]() -> std::optional<ReplicaState> {
            HttpRequest req;
            req.method = "GET";
            req.path = "/api/status";
            CaptureWriter w;
            api.handle(req, w);
            check(w.status == 200, "eviction tracking: GET /api/status returned 200");
            return replica_state_from_status(w.body);
        };

        auto st0 = fetch_status();
        check(st0 && st0->healthy && st0->prefix_eviction_epoch == 0U &&
                  st0->evicted_prefix_chains.empty() && !st0->prefix_full_invalidation,
              "initial /api/status publishes eviction_epoch=0 and empty eviction lists");

        auto submit_prompt = [&](std::vector<std::uint32_t> prompt, std::vector<std::uint64_t> chains) {
            GenerationJob job;
            job.prompt = std::move(prompt);
            job.max_tokens = 2;
            job.prefix_route_chains = std::move(chains);
            job.prefix_route_chains_tracked = true;
            auto ticket = q.submit(job);
            drain_owner(sess.runtime(), q);
            std::string err;
            (void)finished(ticket, err);
            check(err.empty(), "eviction tracking: generation finished without error");
        };

        const auto pA = prompt_of(12, 1);
        const auto pB = prompt_of(12, 7);
        const auto pC = prompt_of(12, 13);
        const std::vector<std::uint64_t> chainsA{0x1111222233334444ULL, 0x5555666677778888ULL};
        const std::vector<std::uint64_t> chainsB{0x9999aaaabbbbccccULL, 0xddddeeeeffff0001ULL};
        const std::vector<std::uint64_t> chainsC{0x2222333344445555ULL};

        submit_prompt(pA, chainsA);
        submit_prompt(pB, chainsB);
        check(sess.lane_store()->stats().entries == 2U, "cache holds 2 entries before LRU eviction");
        check(sess.lane_store()->prefix_cache_eviction_status().eviction_epoch == 0U,
              "eviction_epoch remains 0 before any eviction");

        // Admitting pC exceeds max_entries=2 and triggers real PrefixStateCache LRU eviction of pA.
        submit_prompt(pC, chainsC);
        const auto ev1 = sess.lane_store()->prefix_cache_eviction_status();
        check(ev1.eviction_epoch == 1U, "real LRU eviction bumps eviction_epoch to 1");
        check(!ev1.full_invalidation, "single LRU eviction does not set full_invalidation");
        check(ev1.evicted_chains == chainsA, "LRU eviction emits exact route chains of evicted prompt A");
        check(ev1.evicted_digests.size() == 1U && ev1.evicted_digests.front().size() == 16U,
              "LRU eviction emits 16-char hex digest of evicted prompt A");

        auto st1 = fetch_status();
        check(st1 && st1->prefix_eviction_epoch == 1U && !st1->prefix_full_invalidation,
              "ApiService /api/status publishes eviction_epoch=1");
        check(std::ranges::find(st1->evicted_prefix_chains, chainsA[0]) != st1->evicted_prefix_chains.end() &&
                  std::ranges::find(st1->evicted_prefix_chains, chainsA[1]) != st1->evicted_prefix_chains.end(),
              "replica_state_from_status parses evicted route chains from ApiService /api/status");

        // Manual purge of pB advances eviction_epoch to 2 with pB's chains.
        const auto purged = sess.lane_store()->purge_prefixes(pB);
        check(purged == 1U, "purge_prefixes removes matching prompt B entry");
        const auto ev2 = sess.lane_store()->prefix_cache_eviction_status();
        check(ev2.eviction_epoch == 2U && !ev2.full_invalidation && ev2.evicted_chains == chainsB,
              "manual purge_prefixes bumps eviction_epoch to 2 with prompt B chains");

        // Manual full invalidation drops remaining pC and sets full_invalidation=true.
        const auto dropped = sess.lane_store()->invalidate_prefix_cache();
        check(dropped == 1U, "invalidate_prefix_cache drops remaining entry");
        const auto ev3 = sess.lane_store()->prefix_cache_eviction_status();
        check(ev3.eviction_epoch == 3U && ev3.full_invalidation &&
                  ev3.evicted_chains.empty() && ev3.evicted_digests.empty(),
              "invalidate_prefix_cache bumps eviction_epoch to 3 with full_invalidation=true");

        // Calling invalidate_prefix_cache when already empty is a no-op.
        check(sess.lane_store()->invalidate_prefix_cache() == 0U &&
                  sess.lane_store()->prefix_cache_eviction_status().eviction_epoch == 3U,
              "invalidate_prefix_cache on empty store does not bump eviction_epoch");

        // Bounded cap overflow sets full_invalidation=true and caps evicted_chains at kMaxEvictedChains.
        std::vector<std::uint64_t> huge_chains;
        huge_chains.reserve(CohortLaneStore::kMaxEvictedChains + 8U);
        for (std::size_t i = 0; i < CohortLaneStore::kMaxEvictedChains + 8U; ++i)
            huge_chains.push_back(0x10000ULL + i);
        submit_prompt(pA, huge_chains);
        submit_prompt(pB, chainsB);
        submit_prompt(pC, chainsC);  // evicts pA with > kMaxEvictedChains chains
        const auto ev4 = sess.lane_store()->prefix_cache_eviction_status();
        check(ev4.eviction_epoch == 4U && ev4.full_invalidation &&
                  ev4.evicted_chains.size() == CohortLaneStore::kMaxEvictedChains,
              "eviction exceeding kMaxEvictedChains bounds vector and sets full_invalidation=true");

        q.shutdown();
    }
}

void test_prefix_eviction_end_to_end_proxy_forget() {
    // Full production pipeline:
    // ReplicaProxy -> Worker 0 (HttpServer + ApiService + CohortSession + CohortLaneStore, max_entries=2)
    // Real LRU eviction on Worker 0 -> GET /api/status (via automatic CohortSession::configure_api
    // prefix_cache_provider) -> ReplicaProxy::sync_prefix_evictions() -> ReplicaRouter::forget_prefix().
    struct TestTokenizer final : ApiTokenizer {
        std::vector<std::uint32_t> encode(std::string_view s, bool) const override {
            std::vector<std::uint32_t> out;
            out.reserve(s.size() + 2U);
            for (unsigned char c : s) {
                if (c == 'A') out.push_back(1U);
                else if (c == 'B') out.push_back(2U);
                else if (c == 'C') out.push_back(3U);
                else out.push_back(4U + static_cast<std::uint32_t>(c % 25U));
            }
            if (out.size() < 4U) out.resize(4U, 5U);
            return out;
        }
        std::string decode(std::span<const std::uint32_t> ids, bool) const override {
            std::string out;
            out.reserve(ids.size());
            for (const auto id : ids) out.push_back(static_cast<char>('a' + (id % 26U)));
            return out;
        }
        std::string token_bytes(std::uint32_t id) const override {
            return std::string(1U, static_cast<char>('a' + (id % 26U)));
        }
        std::size_t vocab_size() const override { return kVocab; }
        std::uint32_t find(std::string_view) const override { return UINT32_MAX; }
    };

    struct LoopbackServer {
        explicit LoopbackServer(HttpHandler handler) {
            HttpServerConfig cfg;
            cfg.port = 0;
            server = std::make_unique<HttpServer>(cfg, std::move(handler));
            server->listen();
            port = server->port();
            thread = std::thread([this] { server->serve(); });
        }
        ~LoopbackServer() {
            if (server) server->stop();
            if (thread.joinable()) thread.join();
        }
        std::unique_ptr<HttpServer> server;
        std::uint16_t port = 0;
        std::thread thread;
    };

    struct StubWorker {
        std::string worker_id;
        std::string exec_id;
        std::atomic<std::uint64_t> busy{0};
        std::unique_ptr<LoopbackServer> served;

        StubWorker(std::string wid, std::string eid) : worker_id(std::move(wid)), exec_id(std::move(eid)) {
            served = std::make_unique<LoopbackServer>([this](const HttpRequest& q, HttpResponseWriter& r) {
                if (q.path == "/api/status") {
                    const std::string body =
                        "{\"state\":\"ready\",\"model\":\"cohort-e2e\",\"worker_instance_id\":\"" + worker_id +
                        "\",\"execution_identity\":\"" + exec_id +
                        "\",\"capacity\":{\"slots_total\":4,\"slots_busy\":" + std::to_string(busy.load()) +
                        ",\"queue_depth\":0}}";
                    r.send(200, "application/json", body);
                    return;
                }
                std::vector<std::pair<std::string, std::string>> headers;
                if (!q.header(kExpectWorkerHeader).empty())
                    headers.emplace_back(std::string(kAdmittedWorkerHeader), worker_id);
                r.send(200, "application/json",
                       "{\"id\":\"stub\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,"
                       "\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"length\"}]}",
                       headers);
            });
        }
    };

    const std::string exec_id = "cohort-evict|fast|n3|0";
    LaneBackend be0(2);
    be0.reusable = false;  // 1 prompt cache entry per request
    GenerationQueue q0(16);
    CohortConfig ccfg0 = config(nullptr);
    ccfg0.prompt_share = 0.0;
    CohortSessionHooks hooks0;
    hooks0.retention = retention(false);
    hooks0.retention.policy.max_entries = 2;
    hooks0.retention.policy.max_bytes = 4U << 20;
    hooks0.arrival_gather = std::chrono::microseconds{0};
    CohortSession sess0(q0, be0, ccfg0, hooks0);

    std::atomic<std::uint64_t> w0_busy{0};
    ApiConfig api_cfg0;
    api_cfg0.model_id = "cohort-e2e";
    api_cfg0.default_max_tokens = 2;
    api_cfg0.default_thinking = false;
    api_cfg0.sse_keepalive_seconds = 0.0;
    api_cfg0.sse_progress_seconds = 0.0;
    api_cfg0.chat_renderer = [](const ChatTemplateInput& in) {
        std::string out;
        if (in.messages.is_array()) {
            for (const auto& m : in.messages.as_array()) {
                if (const auto* c = m.find("content"); c && c->is_string()) out += c->as_string();
            }
        }
        return out;
    };
    api_cfg0.deployment.execution_identity = [&] { return exec_id; };
    api_cfg0.deployment.capacity_provider = [&] {
        return ServeCapacity{4U, w0_busy.load(), std::nullopt, 0U};
    };
    // Automatic production wiring: CohortSession::configure_api binds prefix_cache_provider!
    sess0.configure_api(api_cfg0);
    check(static_cast<bool>(api_cfg0.prefix_cache_provider),
          "e2e: CohortSession::configure_api automatically wired prefix_cache_provider");

    auto tok0 = std::make_shared<TestTokenizer>();
    ApiService api0(api_cfg0, ApiTokenizerBinding(tok0), q0, 4096, false);
    api0.set_state("ready");
    std::thread owner_thread([&] { sess0.runtime().run(); });

    LoopbackServer w0_server([&](const HttpRequest& q, HttpResponseWriter& r) { api0.handle(q, r); });
    StubWorker w1("stub-worker-1", exec_id);
    StubWorker w2("stub-worker-2", exec_id);

    ReplicaProxyConfig pcfg;
    pcfg.replicas = {{"127.0.0.1", w0_server.port}, {"127.0.0.1", w1.served->port}, {"127.0.0.1", w2.served->port}};
    pcfg.block_bytes = 64;
    pcfg.affinity_entries = 256;
    pcfg.work = WorkPolicy::count;
    pcfg.idle_peer_guard = false;
    ReplicaProxy proxy(pcfg);
    proxy.admit_distinct_workers();
    LoopbackServer front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

    auto post_chat = [&](std::uint16_t port, const std::string& body) {
        HttpClientRequest req;
        req.host = "127.0.0.1";
        req.port = port;
        req.method = "POST";
        req.target = "/v1/chat/completions";
        req.body = body;
        req.headers = {{"Content-Type", "application/json"}};
        req.connect_timeout_ms = 5000;
        req.idle_timeout_ms = 10000;
        std::string reply;
        return http_fetch(req, reply);
    };

    const std::string body_a = "{\"model\":\"cohort-e2e\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"" +
                               std::string(260, 'A') + "\"}]}";
    const std::string body_b = "{\"model\":\"cohort-e2e\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"" +
                               std::string(260, 'B') + "\"}]}";
    const std::string body_c = "{\"model\":\"cohort-e2e\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"" +
                               std::string(260, 'C') + "\"}]}";

    // Seed Prompt A and Prompt B onto real Worker 0 (fills 2/2 entries in CohortLaneStore).
    w0_busy = 0; w1.busy = 3; w2.busy = 3;
    proxy.refresh();
    auto r = post_chat(front.port, body_a);
    check(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0",
          "e2e: warmup prompt A placed on real CohortSession worker 0");
    r = post_chat(front.port, body_b);
    check(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0",
          "e2e: warmup prompt B placed on real CohortSession worker 0");
    check(sess0.lane_store()->stats().entries == 2U &&
              sess0.lane_store()->prefix_cache_eviction_status().eviction_epoch == 0U,
          "e2e: real CohortLaneStore holds 2 entries with eviction_epoch=0");

    // Make worker 0 slightly busier than idle workers 1 & 2: both A and B stick to worker 0.
    w0_busy = 1; w1.busy = 0; w2.busy = 0;
    proxy.refresh();
    r = post_chat(front.port, body_a);
    check(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0",
          "e2e: before eviction, prompt A sticks to worker 0");
    r = post_chat(front.port, body_b);
    check(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0",
          "e2e: before eviction, prompt B sticks to worker 0 (making prompt A LRU)");

    // Route Prompt C onto real Worker 0 -> triggers real CohortLaneStore LRU eviction of Prompt A!
    w0_busy = 0; w1.busy = 3; w2.busy = 3;
    proxy.refresh();
    r = post_chat(front.port, body_c);
    check(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0",
          "e2e: prompt C routed to worker 0 triggers real LRU eviction");

    const auto ev = sess0.lane_store()->prefix_cache_eviction_status();
    check(ev.eviction_epoch == 1U && !ev.full_invalidation && !ev.evicted_chains.empty() && !ev.evicted_digests.empty(),
          "e2e: real LRU eviction bumped eviction_epoch=1 and populated evicted chains + digest");

    // Refresh ReplicaProxy: fetches GET /api/status from Worker 0's ApiService -> sync_prefix_evictions -> forget_prefix!
    w0_busy = 1; w1.busy = 0; w2.busy = 0;
    proxy.refresh();
    const auto pstatus = proxy.status();
    const auto& row0 = pstatus.find("replicas")->as_array()[0];
    check(row0.find("prefix_eviction_epoch")->as_int() == 1 &&
              row0.find("prefix_evictions_synced")->as_int() == 1,
          "e2e: ReplicaProxy synced eviction_epoch=1 from real ApiService /api/status");

    // Prompt A MUST no longer stick to busy Worker 0; Prompt B MUST still stick to Worker 0!
    r = post_chat(front.port, body_a);
    check(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") != "0",
          "e2e: after real CohortLaneStore LRU eviction, prompt A stops sticking to busy worker 0");
    r = post_chat(front.port, body_b);
    check(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0",
          "e2e: targeted forget_prefix leaves un-evicted prompt B sticky on worker 0");

    // Manual full invalidation on Worker 0 drops Prompt B stickiness too.
    check(sess0.lane_store()->invalidate_prefix_cache() >= 1U, "e2e: manual invalidate_prefix_cache drops remaining cache");
    proxy.refresh();
    const auto pstatus2 = proxy.status();
    const auto& row0_2 = pstatus2.find("replicas")->as_array()[0];
    check(row0_2.find("prefix_eviction_epoch")->as_int() == 2 &&
              row0_2.find("prefix_evictions_synced")->as_int() == 2,
          "e2e: ReplicaProxy synced full invalidation epoch=2 from real ApiService /api/status");
    r = post_chat(front.port, body_b);
    check(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") != "0",
          "e2e: after full invalidation, prompt B also stops sticking to busy worker 0");

    // Clean teardown: stop HTTP servers first so no requests enter queue during runtime shutdown.
    front.server->stop();
    w0_server.server->stop();
    sess0.runtime().shutdown();
    q0.shutdown();
    if (owner_thread.joinable()) owner_thread.join();
}

void test_prefix_eviction_audit_regressions() {
    // 1. Overflow-safe prefix route block hashing (SIZE_MAX block_bytes must not wrap).
    {
        std::size_t visited = 0U;
        for_each_prefix_route_block("hello world prefix", std::numeric_limits<std::size_t>::max(),
                                    [&](std::uint64_t) {
                                        ++visited;
                                        return true;
                                    });
        check(visited == 0U, "for_each_prefix_route_block: SIZE_MAX block_bytes visits 0 blocks without overflow");
        check(prefix_route_chain_hashes("hello world prefix", std::numeric_limits<std::size_t>::max()).empty(),
              "prefix_route_chain_hashes: SIZE_MAX block_bytes returns empty");
    }

    // 2. x-strix-prefix-block-bytes out-of-bounds rejection (< 16 or > 1<<20) +
    //    raw incoming HTTP JSON body hashing on /v1/responses matching route_request_from_http.
    {
        struct CaptureTokenizer final : ApiTokenizer {
            std::vector<std::uint32_t> encode(std::string_view s, bool) const override {
                std::vector<std::uint32_t> out;
                out.reserve(std::max<std::size_t>(s.size(), 4U));
                for (unsigned char c : s) out.push_back(1U + static_cast<std::uint32_t>(c % 25U));
                if (out.size() < 4U) out.resize(4U, 5U);
                return out;
            }
            std::string decode(std::span<const std::uint32_t> ids, bool) const override {
                return std::string(ids.size(), 'x');
            }
            std::string token_bytes(std::uint32_t) const override { return "x"; }
            std::size_t vocab_size() const override { return kVocab; }
            std::uint32_t find(std::string_view) const override { return UINT32_MAX; }
        };
        struct CaptureWriter final : HttpResponseWriter {
            int status = 0;
            std::string body;
            void send(int s, std::string_view, std::string_view b,
                      const std::vector<std::pair<std::string, std::string>>& = {}) override {
                status = s;
                body.assign(b);
            }
            bool begin_stream(int s, std::string_view,
                              const std::vector<std::pair<std::string, std::string>>& = {}) override {
                status = s;
                return true;
            }
            bool write(std::string_view chunk) override {
                body.append(chunk);
                return true;
            }
            void end_stream() override {}
            bool client_gone() const override { return false; }
        };

        GenerationQueue q(8);
        ApiConfig api_cfg;
        api_cfg.model_id = "audit-unit";
        api_cfg.default_max_tokens = 1;
        api_cfg.default_thinking = false;
        api_cfg.sse_keepalive_seconds = 0.0;
        api_cfg.sse_progress_seconds = 0.0;
        api_cfg.chat_renderer = [](const ChatTemplateInput& in) {
            std::string out;
            if (in.messages.is_array()) {
                for (const auto& m : in.messages.as_array()) {
                    if (const auto* c = m.find("content"); c && c->is_string()) out += c->as_string();
                }
            }
            return out;
        };
        auto tok = std::make_shared<CaptureTokenizer>();
        ApiService api(api_cfg, ApiTokenizerBinding(tok), q, 8192, false);
        api.set_state("ready");

        auto capture_submitted_chains = [&](std::string path, std::string raw_body,
                                            std::vector<std::pair<std::string, std::string>> headers) {
            std::vector<std::uint64_t> captured;
            std::thread worker([&] {
                auto pending = q.take(true);
                if (pending) {
                    captured = pending->job.prefix_route_chains;
                    const std::uint32_t tok_id = 1U;
                    (void)pending->ticket->publish(std::span(&tok_id, 1U));
                    GenerationStats st;
                    st.prompt_tokens = pending->job.prompt.size();
                    st.generated_tokens = 1U;
                    q.finish(*pending, st);
                }
            });
            HttpRequest req;
            req.method = "POST";
            req.path = std::move(path);
            req.body = std::move(raw_body);
            req.headers = std::move(headers);
            CaptureWriter w;
            api.handle(req, w);
            worker.join();
            check(w.status == 200, "audit api request succeeded: " + req.path);
            return captured;
        };

        const std::string long_chat =
            "{\"model\":\"audit-unit\",\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"" +
            std::string(1300, 'A') + "\"}]}";
        const auto expected_default =
            prefix_route_chains_from_json(parse_json(long_chat), long_chat, kDefaultPrefixRouteBlockBytes);
        const auto expected_64 =
            prefix_route_chains_from_json(parse_json(long_chat), long_chat, 64U);
        check(expected_default.size() == 1U && expected_64.size() > 10U,
              "sanity: default 1024B yields 1 chain and 64B yields >10 chains");

        // Out-of-bounds below minimum (1 < 16) falls back to kDefaultPrefixRouteBlockBytes (1024).
        const auto chains_too_small = capture_submitted_chains(
            "/v1/chat/completions", long_chat, {{std::string(kPrefixBlockBytesHeader), "1"}});
        check(chains_too_small == expected_default,
              "x-strix-prefix-block-bytes=1 (<16) is rejected and falls back to 1024");

        // Out-of-bounds above maximum (1048577 > 1<<20) falls back to kDefaultPrefixRouteBlockBytes (1024).
        const auto chains_too_large = capture_submitted_chains(
            "/v1/chat/completions", long_chat, {{std::string(kPrefixBlockBytesHeader), "1048577"}});
        check(chains_too_large == expected_default,
              "x-strix-prefix-block-bytes=1048577 (>1<<20) is rejected and falls back to 1024");

        // In-bounds value (64) is honored.
        const auto chains_valid = capture_submitted_chains(
            "/v1/chat/completions", long_chat, {{std::string(kPrefixBlockBytesHeader), "64"}});
        check(chains_valid == expected_64,
              "x-strix-prefix-block-bytes=64 (in [16, 1<<20]) is honored");

        // /v1/responses translates instructions+input into messages internally, but prefix route
        // chains MUST be hashed from the raw incoming HTTP JSON body to match route_request_from_http.
        const std::string responses_body =
            "{\"model\":\"audit-unit\",\"max_output_tokens\":1,\"instructions\":\"" + std::string(120, 'S') +
            "\",\"input\":\"" + std::string(200, 'U') + "\"}";
        RouteKeyStorage router_storage;
        const auto router_req = route_request_from_http("/v1/responses", "", responses_body, router_storage);
        const auto expected_responses =
            prefix_route_chain_hashes(router_req.prompt_bytes, 64U, kMaxPrefixRouteChainsPerRequest);
        const auto worker_responses = capture_submitted_chains(
            "/v1/responses", responses_body, {{std::string(kPrefixBlockBytesHeader), "64"}});
        check(!expected_responses.empty() && worker_responses == expected_responses,
              "/v1/responses worker chains match ReplicaRouter::route_request_from_http identically");

        q.shutdown();
    }

    // 3. Resident restore-throw eviction telemetry + resident hit partial/non-retained eviction telemetry.
    {
        struct ResidentThrowBackend final : CohortBackend {
            std::vector<std::uint32_t> resident_tokens;
            bool throw_on_restore = false;
            std::uint32_t lanes() const override { return 1U; }
            std::uint32_t rows_per_forward() const override { return 16U; }
            std::uint32_t max_positions() const override { return 1024U; }
            void prefill(std::uint32_t, std::span<const std::uint32_t>, bool) override {}
            void verify(std::span<const CohortGroup>, std::span<const std::uint32_t>,
                        std::span<std::uint32_t>) override {}
            void commit(std::span<const std::uint32_t>) override {}
            void release(std::uint32_t) override {}
            std::uint64_t resident_prefix_rows(std::uint32_t, std::span<const std::uint32_t> prompt,
                                               std::span<const std::uint32_t>) const noexcept override {
                const auto limit = std::min(resident_tokens.size(), prompt.size());
                std::size_t matched = 0U;
                while (matched < limit && resident_tokens[matched] == prompt[matched]) ++matched;
                return matched;
            }
            std::uint64_t restore(std::uint32_t, std::span<const std::uint32_t> prompt) override {
                if (throw_on_restore) throw std::runtime_error("resident restore failed");
                const auto limit = std::min(resident_tokens.size(), prompt.size() - 1U);
                std::size_t matched = 0U;
                while (matched < limit && resident_tokens[matched] == prompt[matched]) ++matched;
                return matched;
            }
            void capture(std::uint32_t, std::span<const std::uint32_t> committed) override {
                resident_tokens.assign(committed.begin(), committed.end());
            }
        };

        ResidentThrowBackend be;
        CohortRetention ret;
        ret.identity = {"resident-audit", "fast", "rows", 1U};
        ret.policy.enabled = true;
        ret.policy.store = true;
        ret.resident = CohortRetention::Resident::prompt;
        CohortLaneStore store(be, ret);

        auto make_req = [](std::vector<std::uint32_t> prompt, std::vector<std::uint64_t> chains, bool retain = true) {
            CohortRequest r;
            r.prompt = std::move(prompt);
            r.max_tokens = 2U;
            r.reuse = true;
            r.retain = retain;
            r.prefix_route_chains = std::move(chains);
            r.prefix_route_chains_tracked = true;
            return r;
        };

        // 3a: backend_.restore() throws -> prev_resident's chains must be reported immediately.
        const auto req_a = make_req({1, 2, 3, 4, 5, 6}, {0xAA01ULL, 0xAA02ULL});
        check(store.admit(0U, req_a) == 0U, "resident audit: cold admit A");
        store.retire(0U, req_a, req_a.prompt, true);
        check(store.prefix_cache_eviction_status().eviction_epoch == 0U,
              "resident audit: no eviction after initial capture");

        be.throw_on_restore = true;
        bool threw = false;
        try {
            (void)store.admit(0U, req_a);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        be.throw_on_restore = false;
        check(threw, "resident audit: backend_.restore() threw as expected");
        const auto ev_throw = store.prefix_cache_eviction_status();
        check(ev_throw.eviction_epoch == 1U && !ev_throw.full_invalidation &&
                  ev_throw.evicted_chains == std::vector<std::uint64_t>{0xAA01ULL, 0xAA02ULL},
              "resident audit: restore() throw reports prev_resident chains via record_resident_eviction");

        // 3b: resident hit + non-retained request -> prev_resident's chains reported at retire().
        const auto req_b = make_req({10, 11, 12, 13, 14, 15}, {0xBB01ULL, 0xBB02ULL}, true);
        check(store.admit(0U, req_b) == 0U, "resident audit: cold admit B");
        store.retire(0U, req_b, req_b.prompt, true);
        const auto req_b_nostore = make_req({10, 11, 12, 13, 14, 15, 16}, {0xBB01ULL, 0xBB02ULL}, false);
        check(store.admit(0U, req_b_nostore) == 6U, "resident audit: resident hit for non-retained B2");
        store.retire(0U, req_b_nostore, req_b_nostore.prompt, true);
        const auto ev_nostore = store.prefix_cache_eviction_status();
        check(ev_nostore.eviction_epoch == 2U && !ev_nostore.full_invalidation &&
                  ev_nostore.evicted_chains == std::vector<std::uint64_t>{0xBB01ULL, 0xBB02ULL},
              "resident audit: non-retained resident hit reports evicted prev_resident chains");

        // 3c: resident partial hit + retained diverging suffix -> reports only overwritten chain,
        //     then full continuation hit -> zero spurious eviction.
        const auto req_c = make_req({20, 21, 22, 23, 24, 25}, {0xCC01ULL, 0xCC02ULL}, true);
        check(store.admit(0U, req_c) == 0U, "resident audit: cold admit C");
        store.retire(0U, req_c, req_c.prompt, true);
        const auto req_c_partial = make_req({20, 21, 22, 99, 98, 97}, {0xCC01ULL, 0xDD02ULL}, true);
        check(store.admit(0U, req_c_partial) == 3U, "resident audit: partial hit restores 3 shared rows");
        store.retire(0U, req_c_partial, req_c_partial.prompt, true);
        const auto ev_partial = store.prefix_cache_eviction_status();
        check(ev_partial.eviction_epoch == 3U && !ev_partial.full_invalidation &&
                  ev_partial.evicted_chains == std::vector<std::uint64_t>{0xCC02ULL},
              "resident audit: partial resident hit reports overwritten chain 0xCC02 without evicting shared 0xCC01");

        const auto req_c_ext = make_req({20, 21, 22, 99, 98, 97, 50, 51}, {0xCC01ULL, 0xDD02ULL, 0xEE03ULL}, true);
        check(store.admit(0U, req_c_ext) == 6U, "resident audit: full continuation hit restores 6 rows");
        store.retire(0U, req_c_ext, req_c_ext.prompt, true);
        check(store.prefix_cache_eviction_status().eviction_epoch == 3U,
              "resident audit: full continuation retaining all previous chains does not emit spurious eviction");
    }
}

} // namespace

int main() {
    try {
        test_positional_prefix();
        test_fixed_prefill_budget();
        test_prompt_leaf_replay();
        test_no_home_is_round_one();
        test_prompt_checkpoint(false);
        test_prompt_checkpoint(true);
        test_phase_bound();
        test_named_turns();
    test_prefixes_with_named_turns();
        test_restore_declined_and_failed();
        test_home_refuses_backend_without_state();
        test_session_named();
        test_turn_files();
        test_turn_generations();
        test_session_cli();
        test_stable_prefix_root_checkpoint();
        test_conversation_lane_cache_stats();
        test_disk_root_persistence();
        test_disk_root_fault_containment();
        test_aligned_capture_with_stable_prefix();
        test_disk_root_pr4_hardening();
        test_prefix_cache_eviction_tracking();
        test_prefix_eviction_end_to_end_proxy_forget();
        test_prefix_eviction_audit_regressions();
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: unexpected exception: " << ex.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort lane store tests: PASS\n";
    return 0;
}
