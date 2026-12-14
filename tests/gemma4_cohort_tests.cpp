// Gemma 4 cohort route: Gemma4CohortDecoder bound to the shared CohortDecoder through FixedKvCohort, over a fake
// engine::Backend whose outputs depend on every committed row of a stream, on the route that wrote each prompt row
// (prefill_rows vs forward_rows, when the backend's prefill arithmetic differs from decode) and, for a banded backend,
// on the lane count its stream was bound with. Invariants: at 1/2/4/8 concurrent requests every lane's ids == the same
// request run alone through the Coordinator (greedy, seeded sampling, drafted), the prompt splits and the decode rows
// are the solo run's, the drafter sees every committed row once in order, and the shared decoder issues the same rows.
#include "gemma4/engine/cohort_decoder.hpp"
#include "gemma4/prefill/prefill.hpp"
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/greedy_row_selection.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace engine = strix::gemma4::engine;
using strix::gemma4::ForwardResult;
using strix::gemma4::HiddenDemand;
using strix::gemma4::KvTxn;
using strix::gemma4::ModelConfig;
using strix::gemma4::RowPlan;

int failures = 0;
void check(bool ok, const std::string& label) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", label.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kVocab = 64, kHidden = 4, kContext = 320;

struct Row {
    std::uint32_t token = 0;
    std::uint32_t tag = 0;  // 1: written by prefill_rows of a backend whose prefill arithmetic differs from decode
};

std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    return h * 1099511628211ULL;
}

class FakeState;
class FakeTxn final : public KvTxn {
public:
    FakeTxn(FakeState& state, std::uint64_t base) : state_(state), base_(base) {}
    [[nodiscard]] std::uint64_t frontier() const override { return base_; }
    void reserve_rows(std::size_t) override {}
    void commit(std::size_t prefix) override;
    std::vector<Row> overlay;
    FakeState& state() { return state_; }

private:
    FakeState& state_;
    std::uint64_t base_;
    bool done_ = false;
};

class FakeState final : public engine::StreamState {
public:
    static inline std::uint64_t forks = 0;
    explicit FakeState(bool banded) : banded_(banded) {}
    std::unique_ptr<KvTxn> begin() override { return std::make_unique<FakeTxn>(*this, rows.size()); }
    [[nodiscard]] std::uint64_t frontier() const override { return rows.size(); }
    [[nodiscard]] std::string digest() const override {
        std::uint64_t h = 1469598103934665603ULL;
        for (const auto& r : rows) h = mix(mix(h, r.token), r.tag);
        return std::to_string(h);
    }
    [[nodiscard]] std::unique_ptr<engine::StreamState> fork(std::uint32_t) const override {
        ++forks;
        auto copy = std::make_unique<FakeState>(banded_);
        copy->rows = rows;
        copy->form = form;
        return copy;
    }
    void bind_request(std::uint32_t, std::uint32_t lanes) override { form = banded_ && lanes > 1U ? 1U : 0U; }
    // As the device's default route: the accounting gate withholds retained_bytes() (the Coordinator's caches keep
    // their estimate), and the cohort's prefix retention charges the physical payload through its own accessor.
    [[nodiscard]] std::optional<std::uint64_t> retained_bytes() const override { return std::nullopt; }
    [[nodiscard]] std::optional<std::uint64_t> payload_bytes() const override { return rows.size() * sizeof(Row); }
    std::vector<Row> rows;
    std::uint32_t form = 0;

private:
    bool banded_;
};

void FakeTxn::commit(std::size_t prefix) {
    if (done_ || state_.rows.size() != base_ || prefix > overlay.size())
        throw std::logic_error("fake transaction: invalid commit");
    state_.rows.insert(state_.rows.end(), overlay.begin(), overlay.begin() + static_cast<std::ptrdiff_t>(prefix));
    done_ = true;
}

// The greedy pick of a row is peak(token, position, K) (+1 on a history hash), K from the prefill route of the history
// and the bound form; logits fall off around the peak with a history-dependent ripple (sampled lanes see all of it).
struct RowOut {
    std::vector<float> logits, taps, hidden;
};
RowOut evaluate(const FakeState& state, const std::vector<Row>& overlay, const Row& row) {
    std::uint64_t h = 1469598103934665603ULL;
    std::uint32_t tagged = 0;
    const auto visit = [&](const Row& r) {
        h = mix(mix(h, r.token), r.tag);
        tagged += r.tag;
    };
    for (const auto& r : state.rows) visit(r);
    for (const auto& r : overlay) visit(r);
    visit(row);
    const auto position = state.rows.size() + overlay.size();
    const std::uint32_t k = (tagged * 13U + state.form * 29U) % kVocab;
    const auto peak = static_cast<std::uint32_t>((row.token * 7U + position * 3U + k + (h % 5U == 0U ? 1U : 0U)) % kVocab);
    RowOut out;
    out.logits.resize(kVocab);
    for (std::uint32_t v = 0; v < kVocab; ++v) {
        const std::uint32_t d = v > peak ? v - peak : peak - v;
        const std::uint32_t dist = std::min(d, kVocab - d);
        const auto ripple = static_cast<float>(mix(h, v) % 1000U) / 5000.0F;  // [0, 0.2)
        out.logits[v] = -0.25F * static_cast<float>(dist) + ripple;
    }
    out.taps.assign(5U * kHidden, 0.0F);
    out.taps[0] = static_cast<float>(k);
    for (std::size_t i = 1; i < out.taps.size(); ++i) out.taps[i] = static_cast<float>(mix(h, i) % 97U);
    out.hidden.assign(kHidden, static_cast<float>(h % 89U));
    return out;
}

class FakeBackend final : public engine::Backend {
public:
    FakeBackend(std::size_t chunk, bool matches, bool banded) : chunk_(chunk), matches_(matches), banded_(banded) {
        config_.vocab = kVocab;
        config_.hidden = kHidden;
        config_.max_positions = std::max(kContext, static_cast<std::uint32_t>(4U * chunk));
    }
    [[nodiscard]] std::size_t prefill_chunk_rows() const override { return chunk_; }
    bool defer_hidden = false;
    [[nodiscard]] bool defer_prefill_draft_hidden() const override { return defer_hidden; }
    [[nodiscard]] bool prefill_matches_decode() const override { return matches_; }
    bool prefill_batch_supported() const override {
        return !experimental_prefill || strix::serve::prefill_group_auto_requested();
    }
    std::uint32_t prefill_batch_class(std::size_t rows, HiddenDemand hidden) const override {
        if (experimental_prefill && hidden != HiddenDemand::none) return 0U;
        return Backend::prefill_batch_class(rows, hidden);
    }
    engine::PrefillRows prefill_rows(KvTxn& transaction, std::span<const std::uint32_t> tokens, HiddenDemand hidden,
                                     strix::spec::TapRequest taps) override {
        auto& tx = dynamic_cast<FakeTxn&>(transaction);
        ++prefill_calls;
        prefill_rows_total += tokens.size();
        engine::PrefillRows out;
        out.tap_width = 5U * kHidden;
        for (const auto token : tokens) {
            const Row row{token, matches_ ? 0U : 1U};
            auto r = evaluate(tx.state(), tx.overlay, row);
            tx.overlay.push_back(row);
            if (taps != strix::spec::TapRequest::none) out.taps.insert(out.taps.end(), r.taps.begin(), r.taps.end());
            if (hidden != HiddenDemand::none) out.hidden.insert(out.hidden.end(), r.hidden.begin(), r.hidden.end());
        }
        if (taps == strix::spec::TapRequest::resident) {
            if (scratch.empty()) scratch.resize(chunk_ * out.tap_width);
            auto* start = scratch.data() + scratch_offset;
            std::copy(out.taps.begin(), out.taps.end(), start);
            out.device_taps = {start, tokens.size(), out.tap_width, this, &config_};
            out.taps.clear();
            out.levers |= strix::gemma4::prefill::lever_device_finite;
        }
        return out;
    }
    bool decline_batch = false;
    std::vector<float> scratch;
    std::size_t scratch_offset = 0;
    std::vector<engine::PrefillRows> prefill_rows_batch(std::span<const engine::PrefillItem> items, HiddenDemand hidden,
                                                        strix::spec::TapRequest taps) override {
        ++batch_calls;
        if (decline_batch) return {};
        std::vector<engine::PrefillRows> out;
        if (taps == strix::spec::TapRequest::resident) scratch.resize(items.size() * chunk_ * 5U * kHidden);
        for (const auto& item : items) {
            out.push_back(prefill_rows(*item.transaction, item.tokens, hidden, taps));
            scratch_offset += item.tokens.size() * 5U * kHidden;
        }
        scratch_offset = 0;
        prefill_calls -= items.size() - 1U;  // one call for the whole batch
        return out;
    }
    ForwardResult forward_rows(std::span<const RowPlan> rows) override {
        if (rows.empty() || rows.size() > 8U) throw std::invalid_argument("fake forward: 1..8 rows");
        ++forward_calls;
        forward_rows_total += rows.size();
        ForwardResult out;
        out.rows = rows.size();
        out.vocab = kVocab;
        out.tap_width = 5U * kHidden;
        out.logits.resize(rows.size() * kVocab);
        out.taps.resize(rows.size() * out.tap_width);
        out.hidden.resize(rows.size() * kHidden);
        for (const auto& plan : rows) {
            auto& tx = dynamic_cast<FakeTxn&>(*plan.transaction);
            if (plan.position != tx.frontier() + tx.overlay.size()) throw std::logic_error("fake forward: row position");
            const Row row{plan.token, 0U};
            auto r = evaluate(tx.state(), tx.overlay, row);
            tx.overlay.push_back(row);
            std::copy(r.logits.begin(), r.logits.end(), out.logits.begin() + static_cast<std::ptrdiff_t>(plan.output_row * kVocab));
            std::copy(r.taps.begin(), r.taps.end(), out.taps.begin() + static_cast<std::ptrdiff_t>(plan.output_row * out.tap_width));
            std::copy(r.hidden.begin(), r.hidden.end(), out.hidden.begin() + static_cast<std::ptrdiff_t>(plan.output_row * kHidden));
        }
        return out;
    }
    [[nodiscard]] std::uint64_t prefix_payload_floor(std::uint32_t rows) const override {
        return rows * sizeof(Row);
    }
    std::unique_ptr<engine::StreamState> create_stream() override { return std::make_unique<FakeState>(banded_); }
    [[nodiscard]] const ModelConfig& config() const override { return config_; }
    [[nodiscard]] strix::serve::Json identity() const override {
        return strix::serve::Json(strix::serve::Json::Object{{"backend", strix::serve::Json("fake")}});
    }
    bool experimental_prefill = false;
    void reset_counts() { forward_calls = forward_rows_total = prefill_calls = prefill_rows_total = batch_calls = 0; }
    std::uint64_t forward_calls = 0, forward_rows_total = 0, prefill_calls = 0, prefill_rows_total = 0, batch_calls = 0;

private:
    ModelConfig config_;
    std::size_t chunk_;
    bool matches_, banded_;
};

// A drafter that knows the target's rule but not the history-hash bump: mostly right. It checks the staging protocol:
// every committed row exactly once, in position order, published before the next proposal.
struct DraftLog {
    std::uint64_t errors = 0, proposals = 0, rows = 0;
    std::uint32_t queued = 0, peak = 0, seeded = 0;
    bool fail_finish = false;
    bool capture = false, resident = false;
    std::size_t device_rows = 0;
    std::vector<float> prompt_taps, prompt_hidden;
    std::vector<std::uint32_t> prompt_ids;
    std::vector<std::uint64_t> prompt_positions;
};
class FakeDraft final : public engine::DraftSession {
public:
    explicit FakeDraft(DraftLog& log, HiddenDemand hidden = HiddenDemand::none, bool async = false,
                       bool seedable = false)
        : log_(log), hidden_(hidden), async_(async), seedable_(seedable) {}
    // A restored prefix: tokens = the committed rows and the token after them, hidden = the last row's (on demand).
    [[nodiscard]] bool can_seed_prompt() const override { return seedable_; }
    bool seed(std::span<const std::uint32_t> tokens, std::span<const float> hidden) override {
        if (!seedable_) return false;
        if (tokens.empty() || !staged_.empty() || published_ != 0U) ++log_.errors;
        if ((hidden_ != HiddenDemand::none) != (hidden.size() == kHidden)) ++log_.errors;
        published_ = tokens.size() - 1U;
        ++log_.seeded;
        return true;
    }
    bool multi_stream_candidate() const override { return async_; }
    bool enqueue_proposal(const strix::serve::CohortProposal& lane) override {
        if (!async_) return false;
        if (queued_) throw std::logic_error("fake draft already queued");
        queued_ = lane;
        log_.peak = std::max(log_.peak, ++log_.queued);
        return true;
    }
    RoundProposal finish_proposal() override {
        if (std::exchange(log_.fail_finish, false)) throw std::runtime_error("injected draft readback failure");
        const auto lane = queued_.value();
        queued_.reset();
        --log_.queued;
        return {{propose_window(lane.pending, lane.position, lane.room), lane.room, lane.room, false}, 1.0};
    }
    HiddenDemand hidden_demand() const override { return hidden_; }
    strix::spec::TapRequest prompt_taps() const override {
        return log_.resident ? strix::spec::TapRequest::resident : strix::spec::TapRequest::host;
    }
    void stage_prompt(const strix::spec::PromptGroup& group) override {
        auto taps = group.taps;
        if (group.device) {
            if (!log_.resident || !group.taps.empty() || !group.device.valid() ||
                group.device.rows != group.next.size() || group.device.width != 5U * kHidden) ++log_.errors;
            log_.device_rows += group.device.rows;
            taps = {group.device.data, group.device.rows * group.device.width};
        }
        if (log_.capture) {
            log_.prompt_taps.insert(log_.prompt_taps.end(), taps.begin(), taps.end());
            log_.prompt_hidden.insert(log_.prompt_hidden.end(), group.hidden.begin(), group.hidden.end());
            log_.prompt_ids.insert(log_.prompt_ids.end(), group.next.begin(), group.next.end());
            log_.prompt_positions.insert(log_.prompt_positions.end(), group.positions.begin(), group.positions.end());
        }
        stage_rows(taps, group.hidden, group.next, group.positions);
    }
    std::array<std::uint32_t, 7> propose(std::uint32_t anchor, std::uint64_t position) override {
        return propose_window(anchor, position, 7U);
    }
    std::array<std::uint32_t, 7> propose_window(std::uint32_t anchor, std::uint64_t position, std::uint32_t) override {
        ++log_.proposals;
        if (position != published_ || !staged_.empty()) ++log_.errors;
        std::array<std::uint32_t, 7> out{};
        std::uint32_t token = anchor;
        for (std::uint32_t d = 0; d < 7U; ++d) {
            token = static_cast<std::uint32_t>((token * 7U + (position + d) * 3U + k_) % kVocab);
            out[d] = token;
        }
        return out;
    }
    void stage_rows(std::span<const float> taps, std::span<const float>, std::span<const std::uint32_t> next,
                    std::span<const std::uint64_t> positions) override {
        if (taps.size() != positions.size() * 5U * kHidden || next.size() != positions.size()) ++log_.errors;
        for (std::size_t i = 0; i < positions.size(); ++i) {
            if (positions[i] != published_ + staged_.size()) ++log_.errors;
            staged_.push_back(positions[i]);
        }
        if (!taps.empty()) k_ = static_cast<std::uint32_t>(taps[taps.size() - 5U * kHidden]);
    }
    void publish() override {
        published_ += staged_.size();
        log_.rows += staged_.size();
        staged_.clear();
    }
    void discard() noexcept override {
        staged_.clear();
        if (queued_) {
            --log_.queued;
            queued_.reset();
        }
    }
    void append(std::span<const float>, std::span<const std::uint64_t>) override {}

private:
    DraftLog& log_;
    HiddenDemand hidden_;
    bool async_ = false, seedable_ = false;
    std::optional<strix::serve::CohortProposal> queued_;
    std::vector<std::uint64_t> staged_;
    std::uint64_t published_ = 0;
    std::uint32_t k_ = 0;
};

struct Case {
    std::vector<std::uint32_t> prompt;
    std::uint32_t max_tokens = 24;
    float temperature = 0.0F;
    std::uint64_t seed = 0;
};

std::vector<Case> cases(std::uint32_t n, bool sampled_mix) {
    // Lengths cover: forward-only prompts (<= 9 tokens), one-chunk prompts, a chunk plus a prefill_rows remainder, a
    // chunk plus a <= 8-row forward tail, several chunks.
    const std::uint32_t lengths[] = {5, 12, 17, 26, 25, 40, 9, 50};
    std::vector<Case> out;
    for (std::uint32_t i = 0; i < n; ++i) {
        Case c;
        for (std::uint32_t t = 0; t < lengths[i % 8U]; ++t) c.prompt.push_back((t * 11U + i * 5U + 3U) % (kVocab - 2U) + 2U);
        c.max_tokens = 16U + 3U * i;
        if (sampled_mix && i % 2U == 1U) {
            c.temperature = 0.8F;
            c.seed = 100U + i;
        }
        out.push_back(c);
    }
    return out;
}

engine::Request incumbent_request(const Case& c, const std::vector<std::uint32_t>& stops) {
    engine::Request r;
    r.prompt = c.prompt;
    r.max_tokens = c.max_tokens;
    r.stop_ids = stops;
    r.sampling.temperature = c.temperature;
    r.sampling.seed = c.seed;
    r.sampling.request_identity = 7U;
    r.dflash = engine::DraftMode::automatic;
    return r;
}

// The request alone through the Coordinator (the private path's scheduler).
std::vector<std::uint32_t> solo(FakeBackend& backend, const engine::DraftFactory& drafts, const Case& c,
                                const std::vector<std::uint32_t>& stops) {
    engine::Coordinator coordinator(backend, drafts);
    coordinator.submit(incumbent_request(c, stops));
    coordinator.run();
    const auto& r = coordinator.result(0);
    if (!r.error.empty()) {
        std::fprintf(stderr, "solo error: %s\n", r.error.c_str());
        ++failures;
    }
    return r.ids;
}

struct CohortRun {
    std::vector<std::vector<std::uint32_t>> ids;
    std::uint64_t drafted = 0, accepted = 0, grouped = 0;
    std::uint64_t split_passes = 0;     // decoder passes issued as more than one native frame
    std::uint32_t max_frame_rows = 0;
    std::vector<std::string> errors;
};
CohortRun cohort(FakeBackend& backend, const engine::DraftFactory& drafts, const std::vector<Case>& requests,
                 const std::vector<std::uint32_t>& stops, std::uint32_t decoding_rows = 64U) {
    auto decoder = std::make_unique<engine::Gemma4CohortDecoder>(backend, drafts);
    const auto* adapter = decoder.get();
    auto config = engine::cohort_config(backend, *decoder, decoding_rows);
    engine::Gemma4Cohort lanes(std::move(decoder), kContext, engine::Gemma4CohortDecoder::kFrameRows,
                               static_cast<std::uint32_t>(std::max<std::size_t>(requests.size(), 1U)), {},
                               engine::Gemma4CohortDecoder::kPassRows);
    strix::serve::CohortDecoder shared(lanes, config);
    shared.set_fake_clock(1.0);
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& c = requests[i];
        strix::serve::CohortRequest q;
        q.id = i + 1U;
        q.prompt = c.prompt;
        q.max_tokens = c.max_tokens;
        q.stop = stops;
        q.sampling.temperature = c.temperature;
        q.sampling.seed = c.seed;
        q.sampler_options.request_identity = 7U;
        q.traits = engine::cohort_traits(c.prompt, c.max_tokens, c.temperature > 0.0F, engine::DraftMode::automatic);
        shared.submit(std::move(q));
    }
    shared.run();
    CohortRun out;
    out.ids.resize(requests.size());
    out.errors.resize(requests.size());
    for (auto& r : shared.take_finished()) {
        out.ids.at(r.id - 1U) = r.ids;
        out.errors.at(r.id - 1U) = r.error;
        out.drafted += r.drafted;
        out.accepted += r.accepted;
    }
    out.grouped = shared.grouped_prompts();
    out.split_passes = adapter->calls().split_passes;
    out.max_frame_rows = adapter->calls().max_frame_rows;
    return out;
}

void compare(const std::string& label, FakeBackend& backend, const engine::DraftFactory& drafts,
             const std::vector<Case>& requests, const std::vector<std::uint32_t>& stops, CohortRun* keep = nullptr,
             std::uint32_t decoding_rows = 64U) {
    std::vector<std::vector<std::uint32_t>> expected;
    for (const auto& c : requests) expected.push_back(solo(backend, drafts, c, stops));
    const auto run = cohort(backend, drafts, requests, stops, decoding_rows);
    for (std::size_t i = 0; i < requests.size(); ++i) {
        check(run.errors[i].empty(), label + ": lane " + std::to_string(i) + " error " + run.errors[i]);
        check(!expected[i].empty() && run.ids[i] == expected[i],
              label + ": lane " + std::to_string(i) + " ids == its solo Coordinator run");
    }
    if (keep) *keep = run;
}

void test_greedy_and_sampled() {
    for (const bool matches : {false, true}) {
        for (const std::size_t chunk : {std::size_t{16}, std::size_t{0}}) {
            FakeBackend backend(chunk, matches, false);
            for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
                const auto label = std::string("chunk ") + std::to_string(chunk) + (matches ? " matches" : " differs") +
                                   " N=" + std::to_string(n);
                compare(label + " greedy", backend, {}, cases(n, false), {});
                compare(label + " greedy+sampled", backend, {}, cases(n, true), {});
                compare(label + " stop", backend, {}, cases(n, false), {5U, 9U});
            }
        }
    }
}

// Bounded prompt pieces beside decoding lanes (prefill rows == decode rows): the cut never changes ids.
void test_pieces() {
    FakeBackend backend(64U, true, false);
    auto requests = cases(4, true);
    for (auto& c : requests)
        for (std::uint32_t t = 0; t < 120U; ++t) c.prompt.push_back((t * 13U + 1U) % (kVocab - 2U) + 2U);
    requests[0].prompt.resize(6);  // a short prompt decodes while the long ones are cut into pieces
    compare("pieces N=4", backend, {}, requests, {}, nullptr, 32U);
}

void test_drafted() {
    FakeBackend backend(16U, false, false);
    DraftLog log;
    const engine::DraftFactory drafts = [&log] { return std::make_unique<FakeDraft>(log); };
    for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
        CohortRun run;
        compare("drafted N=" + std::to_string(n), backend, drafts, cases(n, false), {}, &run);
        if (n == 1U) check(run.drafted > 0U && run.accepted > 0U, "drafted N=1: the lone lane verifies drafts");
        compare("drafted+sampled N=" + std::to_string(n), backend, drafts, cases(n, true), {});
    }
    check(log.errors == 0U, "drafter: every committed row staged once, in order, before the next proposal");
    check(log.proposals > 0U && log.rows > 0U, "drafter used");
}

// A backend whose decode form depends on the lane count bound with the stream: the cohort route binds the solo regime.
void test_solo_regime() {
    FakeBackend backend(16U, false, true);
    for (const std::uint32_t n : {2U, 4U, 8U}) compare("banded N=" + std::to_string(n), backend, {}, cases(n, false), {});
    // The incumbent binds the live lane count: reported, not asserted (the cohort route is the fix).
    engine::Coordinator incumbent(backend);
    const auto requests = cases(4, false);
    for (const auto& c : requests) incumbent.submit(incumbent_request(c, {}));
    incumbent.run();
    std::size_t differ = 0;
    for (std::size_t i = 0; i < requests.size(); ++i)
        differ += incumbent.result(i).ids != solo(backend, {}, requests[i], {}) ? 1U : 0U;
    std::printf("banded backend, incumbent Coordinator N=4: %zu of 4 lanes differ from their solo run\n", differ);
}

// Same work: the cohort route issues the incumbent's rows (prompt rows by the same route, one decode row per token).
void test_work() {
    FakeBackend backend(16U, false, false);
    const auto requests = cases(8, false);
    backend.reset_counts();
    engine::Coordinator incumbent(backend);
    for (const auto& c : requests) incumbent.submit(incumbent_request(c, {}));
    incumbent.run();
    struct Counts {
        std::uint64_t forward_calls, forward_rows_total, prefill_calls, prefill_rows_total, batch_calls;
    };
    const Counts inc{backend.forward_calls, backend.forward_rows_total, backend.prefill_calls, backend.prefill_rows_total,
                     backend.batch_calls};
    backend.reset_counts();
    CohortRun run = cohort(backend, {}, requests, {});
    std::printf("N=8 plain: incumbent forward %llu passes / %llu rows, prefill %llu calls / %llu rows (%llu batched); "
                "cohort forward %llu / %llu, prefill %llu / %llu (%llu batched, %llu grouped prompts)\n",
                static_cast<unsigned long long>(inc.forward_calls), static_cast<unsigned long long>(inc.forward_rows_total),
                static_cast<unsigned long long>(inc.prefill_calls), static_cast<unsigned long long>(inc.prefill_rows_total),
                static_cast<unsigned long long>(inc.batch_calls), static_cast<unsigned long long>(backend.forward_calls),
                static_cast<unsigned long long>(backend.forward_rows_total),
                static_cast<unsigned long long>(backend.prefill_calls),
                static_cast<unsigned long long>(backend.prefill_rows_total),
                static_cast<unsigned long long>(backend.batch_calls), static_cast<unsigned long long>(run.grouped));
    check(inc.prefill_rows_total == backend.prefill_rows_total, "same prompt rows through prefill_rows");
    check(inc.forward_rows_total == backend.forward_rows_total, "same rows through forward_rows");
    // these prompts are longer than one chunk (148 rows / 8 at chunk 16): neither route can join them in one call
    check((run.grouped > 0U) == (inc.batch_calls > 0U), "prompts are grouped exactly when the Coordinator batches them");
}

void test_resident_prefill() {
    // Equal lengths with different prompt data expose an expired solo view
    // when the backend refuses a joined call and reuses the same workspace.
    auto requests = cases(4U, false);
    requests.erase(requests.begin(), requests.begin() + 2);
    requests[1].prompt.resize(requests[0].prompt.size());
    for (bool grouped : {false, true}) {
        for (bool fallback : {false, true}) {
            if (!grouped && fallback) continue;
            const auto run = [&](bool resident) {
                FakeBackend backend(64U, false, false);
                backend.decline_batch = fallback;
                DraftLog log;
                log.capture = true;
                log.resident = resident;
                const engine::DraftFactory draft = [&] { return std::make_unique<FakeDraft>(log, HiddenDemand::all_rows); };
                std::vector<std::vector<std::uint32_t>> ids;
                if (grouped) {
                    const auto result = cohort(backend, draft, requests, {});
                    check(backend.batch_calls != 0U, "exercise joined prefill");
                    for (const auto& error : result.errors) check(error.empty(), "resident prefill succeeds");
                    ids = result.ids;
                } else {
                    // Automatic depth uses elapsed cost. Fix the proposal schedule
                    // while comparing the two tap transports byte for byte.
                    for (const auto& request : requests) {
                        auto selected = incumbent_request(request, {});
                        selected.dflash = engine::DraftMode::on;
                        engine::Coordinator coordinator(backend, draft);
                        coordinator.submit(std::move(selected));
                        coordinator.run();
                        check(coordinator.result(0).ids.size() == request.max_tokens, "resident solo completion");
                        ids.push_back(coordinator.result(0).ids);
                    }
                }
                const auto rows = requests.size() * (requests.front().prompt.size() - 1U);
                check(log.errors == 0U && log.prompt_ids.size() == rows && log.prompt_taps.size() == 5U * kHidden * rows &&
                      log.prompt_hidden.size() == kHidden * rows && log.device_rows == (resident ? rows : 0U),
                      "all borrowed groups consumed exactly once");
                return std::tuple{ids, log.prompt_ids, log.prompt_positions, log.prompt_taps, log.prompt_hidden,
                                  log.proposals, log.rows};
            };
            const auto host = run(false);
            const auto device = run(true);
            const std::string label = fallback ? "fallback" : grouped ? "joined" : "solo";
            check(std::get<0>(host) == std::get<0>(device), label + ": generated ids agree");
            check(std::get<1>(host) == std::get<1>(device), label + ": prompt anchors agree");
            check(std::get<2>(host) == std::get<2>(device), label + ": prompt positions agree");
            check(std::get<3>(host) == std::get<3>(device), label + ": tap rows agree");
            check(std::get<4>(host) == std::get<4>(device), label + ": hidden rows agree");
            check(std::get<5>(host) == std::get<5>(device), label + ": proposal counts agree");
            check(std::get<6>(host) == std::get<6>(device), label + ": published row counts agree");
        }
    }
}

void test_opt_in_prefill() {
    constexpr auto setting = "STRIX_SERVE_PREFILL_GROUP";
    std::string saved;
    if (const auto* current = std::getenv(setting)) saved = current;
    const auto set = [](const char* value) {
#ifdef _WIN32
        return _putenv_s(setting, value ? value : "");
#else
        return value ? setenv(setting, value, 1) : unsetenv(setting);
#endif
    };
    FakeBackend backend(64U, false, false);
    backend.experimental_prefill = true;
    const auto requests = cases(4U, false);
    const auto run = [&](const char* value, const engine::DraftFactory& drafts = {}) {
        check(set(value) == 0, "set Gemma4 group mode");
        backend.reset_counts();
        engine::Coordinator coordinator(backend, drafts);
        for (const auto& c : requests) coordinator.submit(incumbent_request(c, {}));
        coordinator.run();
        std::vector<std::vector<std::uint32_t>> ids;
        for (std::size_t i = 0U; i < requests.size(); ++i) {
            check(coordinator.result(i).error.empty(), "Gemma4 group mode completes each request");
            ids.push_back(coordinator.result(i).ids);
        }
        return std::tuple{ids, backend.prefill_rows_total, backend.forward_rows_total,
                          backend.prefill_calls, backend.batch_calls};
    };
    const auto baseline = run(nullptr);
    check(run("0") == baseline && run("1") == baseline, "Gemma4 unset, off and alias keep identical calls and IDs");
    const auto grouped = run("auto");
    check(std::get<4>(grouped) > 0U && std::get<3>(grouped) < std::get<3>(baseline) &&
          std::get<0>(grouped) == std::get<0>(baseline) && std::get<1>(grouped) == std::get<1>(baseline),
          "Gemma4 auto groups compatible chunks with the same per-request IDs and prompt rows");
    auto previous_hook = std::exchange(engine::prompt_prefill_hook, {
        [](std::span<const std::uint32_t>) { return true; }, {}, [] { return false; }});
    check(run("auto") == baseline, "Gemma4 pair prompt hook keeps solo geometry");
    engine::prompt_prefill_hook = std::move(previous_hook);

    DraftLog log;
    const engine::DraftFactory drafts = [&log] { return std::make_unique<FakeDraft>(log, HiddenDemand::all_rows); };
    const auto group_hidden = run("auto", drafts);
    check(group_hidden == run("0", drafts), "Gemma4 retains the drafter's hidden rows on solo passes");
    check(set("auto") == 0, "opt in on the Gemma4 shared cohort route");
    backend.reset_counts();
    const auto cohort_grouped = cohort(backend, {}, requests, {});
    check(backend.batch_calls != 0U && cohort_grouped.ids == std::get<0>(baseline),
          "Gemma4 shared cohort groups compatible prompts");
    backend.reset_counts();
    const auto cohort_hidden = cohort(backend, drafts, requests, {});
    check(backend.batch_calls == 0U && cohort_hidden.ids == std::get<0>(group_hidden),
          "Gemma4 shared cohort sends hidden demand to the original solo route");
    check(set(saved.empty() ? nullptr : saved.c_str()) == 0, "restore Gemma4 group mode");
}

void test_round_proposals() {
    using strix::serve::CohortProposal;
    FakeBackend backend(16U, false, false);
    DraftLog log;
    const engine::DraftFactory drafts = [&] { return std::make_unique<FakeDraft>(log, HiddenDemand::none, true); };
    engine::Gemma4CohortDecoder decoder(backend, drafts, 2U);
    decoder.allocate_slots(2U);
    const std::array prompt{3U, 4U, 5U};
    const auto traits = engine::cohort_traits(prompt, 8U, false, engine::DraftMode::automatic);
    for (std::uint32_t lane = 0; lane < 2U; ++lane) {
        decoder.bind_slot(lane, lane + 1U, traits);
        decoder.prefill_slot(lane, std::span(prompt).first(2), true);
    }
    const std::array offers{CohortProposal{0U, 5U, 1U, 2U, prompt.back()}, CohortProposal{1U, 3U, 2U, 2U, prompt.back()}};
    try {
        log.fail_finish = true;
        decoder.propose_slots(offers);
        check(false, "queued draft readback reports its failure");
    } catch (const std::runtime_error&) {
        check(log.queued == 0U, "failed draft readback drains every lane before retry");
    }
    decoder.propose_slots(offers);
    check(log.peak == 2U && log.queued == 0U, "two drafts are submitted before collection");
    std::vector<std::uint32_t> tokens;
    std::vector<double> probabilities;
    for (const auto& offer : offers) {
        decoder.propose_slot(offer.lane, offer.room, tokens, probabilities);
        check(tokens.size() == 2U, "cached proposal honors the configured draft cap");
    }
    check(log.proposals == 2U && log.errors == 0U, "cached offers do not redraft the same committed frontier");

    for (const auto live : {2U, 4U, 8U})
        compare("queued-draft identity N=" + std::to_string(live), backend, drafts, cases(live, false), {5U, 9U});
}

// The pass ceiling: a pass holds 32 rows as consecutive native frames of at most 8 (the fake backend refuses a wider
// frame, as the device does), so 9..32 lanes decode together and every lane's ids == its solo Coordinator run.
void test_wide_pass() {
    using engine::Gemma4CohortDecoder;
    check(Gemma4CohortDecoder::kFrameRows == 8U && Gemma4CohortDecoder::kPassRows == 32U,
          "a pass of 32 rows over native frames of 8");
    for (const bool matches : {false, true}) {
        FakeBackend backend(16U, matches, false);
        for (const std::uint32_t n : {9U, 12U, 16U, 32U}) {
            const auto label = std::string("wide pass") + (matches ? " matches" : " differs") + " N=" + std::to_string(n);
            compare(label + " greedy", backend, {}, cases(n, false), {});
            compare(label + " greedy+sampled", backend, {}, cases(n, true), {});
            compare(label + " stop", backend, {}, cases(n, false), {5U, 9U});
        }
    }
    FakeBackend backend(16U, false, false);
    Gemma4CohortDecoder decoder(backend);
    bool refused = false;
    try {
        decoder.allocate_slots(Gemma4CohortDecoder::kPassRows + 1U);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "a 33rd slot is refused");
    constexpr std::uint32_t lanes = 20U;
    decoder.allocate_slots(lanes);
    const std::array prompt{3U, 4U, 5U};
    std::vector<std::uint32_t> slots, tokens(lanes, prompt.back()), top(lanes), alone(lanes);
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        decoder.bind_slot(lane, lane + 1U, engine::cohort_traits(prompt, 8U, true, engine::DraftMode::off));
        decoder.prefill_slot(lane, std::span(prompt).first(2), true);
        slots.push_back(lane);
    }
    const auto before = decoder.calls();
    decoder.decode_slots(slots, tokens, top, true);
    const auto& after = decoder.calls();
    check(after.forward - before.forward == 3U && after.forward_rows - before.forward_rows == lanes &&
              after.split_passes - before.split_passes == 1U && after.max_frame_rows == Gemma4CohortDecoder::kFrameRows,
          "20 decode rows are three native frames of at most 8 rows");
    std::vector<float> wide(kVocab), lone(kVocab);
    // Every lane holds the same rows: each frame row equals the row of a lane decoded alone.
    Gemma4CohortDecoder single(backend);
    single.allocate_slots(1U);
    single.bind_slot(0U, 1U, engine::cohort_traits(prompt, 8U, true, engine::DraftMode::off));
    single.prefill_slot(0U, std::span(prompt).first(2), true);
    single.decode_slots(std::span(slots).first(1), std::span(tokens).first(1), std::span(alone).first(1), true);
    single.read_slot_logits(0U, lone);
    bool same = true;
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        decoder.read_slot_logits(lane, wide);
        same = same && top[lane] == alone[0] && wide == lone;
    }
    check(same, "the score row and pick of every frame row equal the lone row");
}

// Split verify (default, STRIX_SERVE_MIXED_SINGLE_PASS=0): eight decoding lanes keep draft rows.
// The explicit single-frame switch restores the old bound. Ids never depend on it.
void test_split_verify() {
    constexpr auto setting = "STRIX_SERVE_MIXED_SINGLE_PASS";
    std::string saved;
    if (const auto* current = std::getenv(setting)) saved = current;
    const auto set = [](const char* value) {
#ifdef _WIN32
        return _putenv_s(setting, value ? value : "");
#else
        return value ? setenv(setting, value, 1) : unsetenv(setting);
#endif
    };
    FakeBackend backend(16U, false, false);
    DraftLog log;
    const engine::DraftFactory drafts = [&] { return std::make_unique<FakeDraft>(log, HiddenDemand::none, true); };
    check(set(nullptr) == 0 && engine::cohort_verify_pass() == strix::serve::MixedVerifyPass::split,
          "unset: a drafted round may span native frames");
    check(set("1") == 0, "select the single-frame control");
    CohortRun one_frame;
    compare("one-frame round N=8", backend, drafts, cases(8U, false), {}, &one_frame);
    check(one_frame.split_passes == 0U && one_frame.max_frame_rows <= 8U, "one frame: a drafted round never splits");
    check(set("1") == 0 && engine::cohort_verify_pass() == strix::serve::MixedVerifyPass::single, "1 names the one-frame round");
    check(set("0") == 0 && engine::cohort_verify_pass() == strix::serve::MixedVerifyPass::split, "0 admits the split round");
    for (const std::uint32_t n : {4U, 8U, 12U, 16U}) {
        CohortRun split;
        compare("split round N=" + std::to_string(n), backend, drafts, cases(n, false), {5U, 9U}, &split);
        if (n == 8U) {
            compare("split round N=8 no stop", backend, drafts, cases(n, false), {}, &split);
            check(split.split_passes > 0U && split.max_frame_rows <= 8U && split.drafted > one_frame.drafted &&
                      split.accepted > 0U,
                  "split round: eight lanes keep draft rows over several native frames");
        }
        compare("split round sampled mix N=" + std::to_string(n), backend, drafts, cases(n, true), {});
    }
    check(log.errors == 0U, "split round: every committed row staged once, in order");
    check(set(saved.empty() ? nullptr : saved.c_str()) == 0, "restore the verify placement");
}

// The prompt prefix cache of the cohort route (restore_slot / capture_slot): a finished request's rows are retained
// and a later prompt that extends them starts from the copy. Only where prefill rows equal decode rows; ids are the
// solo run's with the cache on, off, declined or evicted.
struct Turns {
    std::vector<std::vector<std::uint32_t>> ids;
    std::vector<std::uint64_t> restored;
    engine::Gemma4CohortDecoder::PrefixStats stats;
};
Turns turns(FakeBackend& backend, const engine::DraftFactory& drafts, const std::vector<Case>& requests,
            const engine::Gemma4CohortDecoder::PrefixPolicy& policy, bool chain) {
    auto decoder = std::make_unique<engine::Gemma4CohortDecoder>(backend, drafts);
    decoder->set_prefix_policy(policy);
    const auto* adapter = decoder.get();
    auto config = engine::cohort_config(backend, *decoder, 64U);
    engine::Gemma4Cohort lanes(std::move(decoder), kContext, engine::Gemma4CohortDecoder::kFrameRows, 2U, {},
                               engine::Gemma4CohortDecoder::kPassRows);
    strix::serve::CohortDecoder shared(lanes, config);
    shared.set_fake_clock(1.0);
    Turns out;
    std::vector<std::uint32_t> history;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        auto c = requests[i];
        if (chain) {  // the next turn: everything so far, then this request's tokens
            history.insert(history.end(), c.prompt.begin(), c.prompt.end());
            c.prompt = history;
        }
        strix::serve::CohortRequest q;
        q.id = i + 1U;
        q.prompt = c.prompt;
        q.max_tokens = c.max_tokens;
        q.sampler_options.request_identity = 7U;
        q.traits = engine::cohort_traits(c.prompt, c.max_tokens, false, engine::DraftMode::automatic);
        shared.submit(std::move(q));
        shared.run();
        auto finished = shared.take_finished();
        check(finished.size() == 1U && finished.front().error.empty(), "turn " + std::to_string(i) + " finishes");
        if (finished.size() != 1U) return out;
        check(finished.front().ids == solo(backend, drafts, c, {}), "turn " + std::to_string(i) + " ids == its solo run");
        out.restored.push_back(finished.front().restored);
        out.ids.push_back(finished.front().ids);
        if (chain) history.insert(history.end(), out.ids.back().begin(), out.ids.back().end());
    }
    out.stats = adapter->prefix_stats();
    return out;
}

void test_checkpoint_liveness() {
    namespace windows = strix::session::prompt_windows;
    constexpr std::size_t chunk = 1024U;
    static_assert(!windows::last_aligned_checkpoint(0U, 2U, chunk));
    static_assert(!windows::last_aligned_checkpoint(chunk, chunk, chunk));
    static_assert(!windows::last_aligned_checkpoint(chunk, 2U * chunk + 1U, chunk));
    static_assert(!windows::last_aligned_checkpoint(chunk, chunk + 1U, 0U));
    for (const auto length : {1025U, 1026U, 2049U, 2050U}) {
        FakeBackend backend(chunk, false, false);
        backend.defer_hidden = true;
        DraftLog log;
        log.capture = true;
        const engine::DraftFactory draft = [&] {
            return std::make_unique<FakeDraft>(log, HiddenDemand::last_committed, false, true);
        };
        engine::Request request;
        request.max_tokens = 8U;
        request.stop_ids.clear();
        for (std::uint32_t t = 0; t < length; ++t) request.prompt.push_back(t % kVocab);
        request.retain_prompt_prefix = true;
        engine::Coordinator cold(backend, draft);
        cold.submit(request);
        const auto boundary = (length - 1U) / chunk * chunk;
        for (std::size_t end = chunk; end <= boundary; end += chunk) {
            (void)cold.step();
            if (end < boundary) check(!cold.snapshot(0), "dead intermediate hidden stays deferred");
        }
        const auto prefix = cold.snapshot(0);
        check(prefix && prefix->tokens.size() == boundary && prefix->prefill_written &&
              prefix->hidden.size() == kHidden && prefix->hidden == log.prompt_hidden,
              "last aligned checkpoint owns exactly the hidden row needed to seed");
        cold.run();
        engine::Coordinator warm(backend, draft);
        warm.submit(request, prefix);
        warm.run();
        check(cold.result(0).ids.size() == request.max_tokens && warm.result(0).cached_tokens == boundary &&
              cold.result(0).ids == warm.result(0).ids && cold.result(0).digest == warm.result(0).digest &&
              log.errors == 0U && log.seeded == 1U, "warm and cold generation match across the scalar tail");
        const auto forks = FakeState::forks;
        engine::Coordinator incompatible(backend, [&] {
            return std::make_unique<FakeDraft>(log, HiddenDemand::last_committed);
        });
        incompatible.submit(request, prefix);
        check(FakeState::forks == forks && incompatible.result(0).prefix_decline &&
              !incompatible.result(0).cached_tokens, "unsupported draft seed declined before copying KV");
        incompatible.run();
        check(incompatible.result(0).ids == cold.result(0).ids, "declining a seed preserves cold output");
        if (length == 1026U) {
            request.retain_prompt_prefix = false;
            engine::Coordinator uncached(backend, draft);
            uncached.submit(request);
            (void)uncached.step();
            check(!uncached.snapshot(0), "uncached request defers its hidden before a scalar tail");
            uncached.run();
            check(uncached.result(0).ids == cold.result(0).ids && uncached.result(0).digest == cold.result(0).digest,
                  "retaining a hidden checkpoint changes no target bytes");
        }
    }
}

void test_prefix_cache() {
    using Policy = engine::Gemma4CohortDecoder::PrefixPolicy;
    const Policy on{true, 16U, 1U << 20U};
    std::vector<Case> requests = cases(4U, false);
    for (auto& c : requests) c.max_tokens = 12U;
    for (const std::size_t chunk : {std::size_t{16}, std::size_t{0}}) {
        const auto label = "prefix chunk " + std::to_string(chunk);
        {   // prefill rows == decode rows: every later turn starts from the retained rows of the turn before
            FakeBackend backend(chunk, true, false);
            const auto run = turns(backend, {}, requests, on, true);
            check(run.restored.size() == 4U && run.restored[0] == 0U && run.restored[1] != 0U &&
                      run.restored[2] > run.restored[1] && run.restored[3] > run.restored[2],
                  label + ": each turn restores the rows of the turn before");
            check(run.stats.captured == 4U && run.stats.restored == 3U && run.stats.declined == 0U &&
                      run.stats.restored_rows == run.restored[1] + run.restored[2] + run.restored[3],
                  label + ": the stats state what was kept and reused");
            const auto unrelated = turns(backend, {}, requests, on, false);
            check(unrelated.stats.restored == 0U && unrelated.stats.captured == 4U,
                  label + ": a prompt that does not extend a retained one restores nothing");
            const auto off = turns(backend, {}, requests, Policy{}, true);
            check(off.stats.captured == 0U && off.stats.restored == 0U && off.ids == run.ids,
                  label + ": off keeps nothing and emits the same ids");
            const auto forks = FakeState::forks;
            const auto tiny = turns(backend, {}, requests, Policy{true, 16U, 8U}, true);
            check(FakeState::forks == forks, label + ": excess metadata declined before KV fork");
            check(tiny.stats.entries == 0U && tiny.stats.restored == 0U && tiny.ids == run.ids,
                  label + ": a state over the byte budget is not kept");
            // Metadata fits both budgets. The physical K/V charge makes the first
            // budget one byte short, and the second admits exactly one copy.
            const auto total = run.restored.at(1) * (sizeof(std::uint32_t) + sizeof(Row));
            const auto short_one = turns(backend, {}, {requests.front()}, Policy{true, 1U, total - 1U}, false);
            check(FakeState::forks == forks && short_one.stats.captured == 0U,
                  label + ": decline a known excess KV payload before copying");
            const auto fits = turns(backend, {}, {requests.front()}, Policy{true, 1U, total}, false);
            check(FakeState::forks == forks + 1U && fits.stats.captured == 1U && fits.ids == short_one.ids,
                  label + ": exact budget admits one copy with unchanged output");
            const auto one = turns(backend, {}, requests, Policy{true, 1U, 1U << 20U}, true);
            check(one.stats.entries == 1U && one.stats.restored == 3U && one.ids == run.ids,
                  label + ": one entry is enough for a chain of turns");
        }
        {   // prefill arithmetic differs from decode: decode rows never stand in for prompt rows
            FakeBackend backend(chunk, false, false);
            const auto run = turns(backend, {}, requests, on, true);
            check(run.stats.captured == 0U && run.stats.restored == 0U && run.stats.entries == 0U,
                  label + ": a backend whose prefill differs from decode retains nothing");
        }
        for (const auto hidden : {HiddenDemand::none, HiddenDemand::last_committed}) {
            FakeBackend backend(chunk, true, false);
            DraftLog log;
            const engine::DraftFactory seedable = [&] { return std::make_unique<FakeDraft>(log, hidden, false, true); };
            const auto run = turns(backend, seedable, requests, on, true);
            check(run.stats.restored == 3U && log.seeded == 3U && log.errors == 0U,
                  label + ": a seeded drafter continues from the restored rows");
            DraftLog plain_log;
            const engine::DraftFactory unseedable = [&] { return std::make_unique<FakeDraft>(plain_log, hidden); };
            const auto forks = FakeState::forks;
            const auto declined = turns(backend, unseedable, requests, on, true);
            check(FakeState::forks == forks + declined.stats.captured, label + ": no restore fork for an unseedable draft");
            check(declined.stats.restored == 0U && declined.stats.declined == 3U && plain_log.errors == 0U &&
                      declined.ids == run.ids,
                  label + ": a drafter that cannot be seeded starts from row 0");
        }
    }
}

// Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO; shared co_forward_policy.hpp): the cohort binds the generic
// phase program. Off (unset, or EXACT) binds nothing.
void test_co_forward() {
    namespace pf = strix::profile;
    const auto lookup = [](const char* value) {
        return pf::Lookup([value](const char* key) -> const char* {
            return std::string_view(key) == strix::serve::kCoForwardControl ? value : nullptr;
        });
    };
    const auto bound = [&](pf::Name tier, const char* value, std::uint32_t lanes_count) {
        FakeBackend backend(16U, true, false);
        auto decoder = std::make_unique<engine::Gemma4CohortDecoder>(backend, engine::DraftFactory{});
        engine::Gemma4Cohort lanes(std::move(decoder), kContext, engine::Gemma4CohortDecoder::kFrameRows, lanes_count, {},
                                   engine::Gemma4CohortDecoder::kPassRows);
        const auto phase = strix::serve::co_forward_phase_program(tier, {}, lookup(value));
        lanes.set_phase_program(phase);
        return std::pair{phase.enabled, lanes.forward_prompt_rows().phase_programs};
    };
    check(bound(pf::Name::fast, nullptr, 4U) == std::pair{false, false}, "co-forward: unset binds nothing");
    check(bound(pf::Name::fast, "0", 4U) == std::pair{false, false}, "co-forward: 0 binds nothing");
    check(bound(pf::Name::standard, "1", 4U) == std::pair{false, false}, "co-forward: EXACT refuses the bit-changing step");
    check(bound(pf::Name::fast, "1", 4U) == std::pair{true, true}, "co-forward: FAST binds the phase program");
    check(bound(pf::Name::turbo, "1", 32U) == std::pair{true, true}, "co-forward: TURBO binds the phase program");
    check(bound(pf::Name::fast, "1", 1U) == std::pair{true, false}, "co-forward: one lane has no step to share");
}

void test_traits() {
    const std::array scores{-0.0F, 0.0F, -1.0F};
    check(strix::serve::select_greedy_row(3U, scores) == 0U &&
          strix::serve::select_greedy_row(3U, {}, 2U) == 2U, "shared target selection preserves ties and device winners");
    const std::uint32_t prompt[] = {3U, 4U, 5U};
    const auto words = engine::cohort_traits(prompt, 9U, true, engine::DraftMode::off);
    check(words.size() == 6U && words[0] == engine::kCohortTraitsTag && words[1] == 9U && words[2] == 1U && words[5] == 5U,
          "traits layout");
    FakeBackend backend(16U, false, false);
    engine::Gemma4CohortDecoder decoder(backend);
    decoder.allocate_slots(2U);
    bool refused = false;
    try {
        decoder.prefill_slot(0U, prompt, true);
    } catch (const std::logic_error&) {
        refused = true;
    }
    check(refused, "a slot without request traits refuses to start");
}

}  // namespace

int main() {
    test_traits();
    test_greedy_and_sampled();
    test_pieces();
    test_drafted();
    test_round_proposals();
    test_wide_pass();
    test_split_verify();
    test_checkpoint_liveness();
    test_prefix_cache();
    test_co_forward();
    test_solo_regime();
    test_work();
    test_resident_prefill();
    test_opt_in_prefill();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("gemma4 cohort tests passed\n");
    return 0;
}
