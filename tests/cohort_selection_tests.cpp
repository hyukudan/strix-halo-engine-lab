// Host-only selection through the real cohort planner, verifier and commit path.
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/job_sampling.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
namespace sv = strix::serve;
using Ids = std::vector<std::uint32_t>;
using Row = std::array<float, 8>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Equal peaks, positive and negative logits, and a dependence on the exact pending token and row.
Row scores(std::uint32_t input, std::size_t position) {
    Row row{3.5F, 3.5F, 3.0F, 2.75F, 2.625F, -0.5F, -0.25F, -2.0F};
    row[(input + position) % 5U] += 0.75F;
    return row;
}

// The proposer replays a script with deliberate mismatches. Target scores only depend on committed
// inputs and the actual verify rows. Reading even one row past the first rejection or EOS fails.
struct Backend final : sv::CohortBackend {
    Ids proposals, committed, next, selected;
    std::vector<Row> rows;
    std::size_t reads = 0, prompt = 0, max_rows = 0, mismatch = 2;
    bool host_windows = true, fail_commit = false;
    std::uint32_t lanes() const override { return 1; }
    std::uint32_t rows_per_forward() const override { return 16; }
    std::uint32_t max_batch_verify_rows() const override { return 16; }
    std::uint32_t max_positions() const override { return 4096; }
    bool prefill_emits_first() const override { return true; }
    bool supports_final_logits() const override { return true; }
    bool reads_window_rows() const override { return true; }
    bool reads_host_window_rows() const override { return host_windows; }
    bool device_drafts() const override { return !proposals.empty(); }
    void prefill(std::uint32_t, std::span<const std::uint32_t> tokens, bool first) override {
        if (first) committed.clear();
        committed.insert(committed.end(), tokens.begin(), tokens.end());
        prompt = committed.size();
        rows = {scores(committed.back(), prompt)};
        reads = 0;
    }
    void propose(const sv::CohortProposal& lane, Ids& tokens, std::vector<double>& probability) override {
        const auto start = committed.size() - prompt + 1U;
        for (std::size_t i = 0; i < lane.room; ++i) {
            const auto token = proposals.at(start + i);
            tokens.push_back(i == mismatch ? (token + 1U) % 8U : token);
            probability.push_back(1.0);
        }
    }
    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(groups.size() == 1 && groups.front().reads_scores && groups.front().output == sv::CohortOutput::scores,
              "host policy lost its score rows");
        check(next.empty() && (selected.empty() || tokens.front() == selected.back()), "wrong pending input");
        next.assign(tokens.begin(), tokens.end());
        max_rows = std::max(max_rows, next.size());
        rows.clear();
        reads = 0;
        for (std::size_t r = 0; r < next.size(); ++r) {
            rows.push_back(scores(next[r], committed.size() + r + 1U));
            top[r] = sv::select_greedy_row(8, rows.back());
        }
    }
    std::span<const float> read_final_logits(std::uint32_t) override {
        check(rows.size() == 1 && reads == 0, "final logits used for a window");
        ++reads;
        return rows.back();
    }
    std::span<const float> read_row_logits(std::uint32_t, std::uint32_t row) override {
        check(host_windows && row == reads, "non-causal score read");
        ++reads;
        return rows.at(row);
    }
    bool selected_commit_pending() const override { return true; }
    void commit(std::span<const std::uint32_t>) override { throw std::logic_error("missing selected successor"); }
    void commit_selected(std::span<const std::uint32_t> keep, std::span<const std::uint32_t> terminal) override {
        check(keep.size() == 1 && keep[0] == reads && reads <= next.size(), "read beyond the committed prefix");
        if (fail_commit) throw std::runtime_error("injected commit failure");
        committed.insert(committed.end(), next.begin(), next.begin() + keep[0]);
        selected.push_back(terminal[0]);
        next.clear();
    }
    void discard_verify() override { next.clear(); }
    void release(std::uint32_t) override { check(next.empty(), "unresolved verify at release"); }
};

sv::CohortConfig schedule(bool drafts) {
    sv::CohortConfig config;
    config.max_draft = drafts ? 7U : 0U;
    config.context_draft = drafts;
    config.learn_cost = false;
    config.prior = {1000.0, 0.0, 0.0, 0.0, 0.0, {}};
    return config;
}

void parity(const sv::LogitTransform& transform, bool sampled) {
    const Ids prompt{0, 1, 0, 6, 5, 6, 0};
    const sv::SamplingParameters sampling{sampled ? 0.7 : 0.0, 0.95, 4, 0.0, 391U, true};
    strix::TokenSamplerOptions options;
    options.acceptance = strix::SampledAcceptance::coupled;
    options.trace_rng = true;
    // Independent serial policy: no window transaction or overlay, one accepted id per history update.
    const auto sampler = sv::make_job_sampler(sampling, options);
    strix::TokenPenaltyHistory history(transform.penalties(), prompt);
    Ids reference;
    for (std::size_t i = 0; i < 53U; ++i) {
        const auto position = prompt.size() + i;
        auto row = scores(i ? reference.back() : prompt.back(), position);
        history.apply(row);
        for (const auto& [id, bias] : transform.bias) row.at(id) += static_cast<float>(bias);
        reference.push_back(sampler ? sampler->decide(row, position, nullptr).token : sv::select_greedy_row(8, row));
        history.accept(reference.back());
    }
    const auto run = [&](bool drafts, bool readable, unsigned mismatch, bool stop, bool fail, bool sampled_drafts = true) {
        Backend backend;
        backend.host_windows = readable;
        backend.proposals = reference;
        backend.mismatch = mismatch;
        backend.fail_commit = fail;
        const auto draws = sv::make_job_sampler(sampling, options);
        auto selection = std::make_shared<sv::LogitTransformSelection>(transform, prompt, draws);
        sv::CohortRequest request;
        request.prompt = prompt;
        request.max_tokens = static_cast<std::uint32_t>(reference.size());
        request.selection = selection;
        request.selection_reads_logits = true;
        Ids expected = reference;
        if (stop) {
            const auto eos = std::ranges::find_if(reference, [&](auto id) { return id != reference.front(); });
            check(eos != reference.end(), "stop fixture has no second id");
            request.stop = {*eos};
            expected.resize(static_cast<std::size_t>(eos - reference.begin()) + 1U);
        }
        auto config = schedule(drafts);
        config.sampled_drafts = sampled_drafts;
        sv::CohortDecoder decoder(backend, config);
        decoder.submit(std::move(request));
        decoder.run();
        const auto results = decoder.take_finished();
        check(results.size() == 1, "selection lost its completion");
        const auto& result = results.front();
        if (fail) {
            check(result.error.find("injected commit failure") != std::string::npos, "commit failure did not propagate");
            expected.resize(1);  // only the prefill choice was published
        } else {
            check(result.error.empty() && result.ids == expected, "verified ids differ from serial penalties");
            Ids state = prompt;
            state.insert(state.end(), expected.begin(), expected.end() - 1);
            check(backend.committed == state && !backend.selected.empty() && backend.selected.back() == expected.back(),
                  "wrong model frontier");
            if (draws && !stop) check(draws->rng_digest() == sampler->rng_digest(), "sampler positions differ");
            if (!drafts || !readable || (sampled && !sampled_drafts))
                check(result.drafted == 0 && backend.max_rows == 1, "serial fallback drafted");
            else {
                check(backend.max_rows >= 4 && result.drafted > 0, "no multi-row window was verified");
                if (!stop && mismatch != 0U) check(result.accepted > 0, "no draft accepted");
                if (mismatch == 0U) check(result.accepted == 0, "accepted a rejected proposal");
                if (stop) check(result.finish == "stop", "EOS ignored in a window");
            }
        }
        strix::TokenCounts counts;
        for (auto id : expected) ++counts[id];
        check(selection->selected() == expected.size() && selection->reply_counts() == counts, "wrong reply counts");
        if (draws) check(draws->stats().plain == expected.size(), "uncommitted sampler draws were counted");
    };
    run(false, true, 0, false, false);
    run(true, false, 0, false, false);
    run(true, true, 1, false, false, false);
    for (unsigned mismatch = 0; mismatch <= 7; ++mismatch) run(true, true, mismatch, false, false);
    run(true, true, 7, true, false);
    run(true, true, 3, false, true);
}

// Start the closure in one window, finish it in another, then sample the answer. A dropped
// attempt must not consume any of the budget, forced controls, penalty counts or sampler draws.
void budget_window(bool penalized) {
    const Ids prompt{0, 1, 0, 6, 5, 6, 0};
    auto spec = std::make_shared<sv::ConstraintSpec>();
    spec->starts_in_reasoning = true;
    spec->end_thinking_id = 5U;
    spec->eos_ids = {7};
    spec->thinking = sv::ThinkingPolicy{3, 5, 3, {5, 6, 6}};
    if (penalized) {
        spec->transform = {1.5, 0.375, 1.25, {}};
        spec->prompt_ids = prompt;
    }
    const sv::SamplingParameters sampling{0.7, 0.95, 4, 0.0, 1031U, true};
    strix::TokenSamplerOptions options;
    options.trace_rng = true;
    const auto reference = sv::make_job_sampler(sampling, options);
    const auto draws = sv::make_job_sampler(sampling, options);
    sv::LogitTransformSelection selection(spec, prompt.size(), draws);
    strix::TokenPenaltyHistory history(spec->transform.penalties(), prompt);
    std::vector<Row> rows;
    Ids expected;
    for (std::size_t i = 0; i < 12; ++i) {
        auto row = scores(i ? expected.back() : prompt.back(), prompt.size() + i);
        if (i >= 6) { row[5] = 4.0F; row[6] = 4.0F; }
        if (i == 11) row[7] = 100.0F;
        rows.push_back(row);
        history.apply(row);
        const auto id = i >= 3 && i < 6 ? spec->thinking->closure_ids[i - 3]
                                        : reference->decide(row, prompt.size() + i, nullptr).token;
        expected.push_back(id);
        history.accept(id);
    }
    const auto stage = [&](std::size_t begin, std::size_t end) {
        selection.reset();
        for (auto i = begin; i < end; ++i)
            check(selection.select(rows[i]) == expected[i], "budgeted row differs from serial policy");
        return selection.seal();
    };
    stage(0, 2)->publish();
    auto dropped = stage(2, 6);
    auto prefix = stage(2, 4);
    dropped->publish();
    const auto before = selection.verdict("cancelled", false);
    check(before.reasoning_tokens == 2 && before.forced_ids.empty() && before.reason == "cancelled" &&
          draws->stats().plain == 2 && selection.selected() == 2, "discarded closure became visible");
    prefix->publish();
    const auto halfway = selection.verdict("length", false);
    check(halfway.reasoning_tokens == 3 && halfway.forced_ids == Ids{5} && halfway.phase == "reasoning" &&
          !halfway.accepting && draws->stats().plain == 3, "partial closure ended reasoning early");
    stage(4, rows.size())->publish();
    const auto done = selection.verdict("stop", false, true);
    check(done.status == "complete" && done.phase == "answer" && done.closure == "forced" &&
          done.reasoning_tokens == 3 && done.forced_ids == spec->thinking->closure_ids, "incorrect budget verdict");
    strix::TokenCounts counts;
    for (const auto id : expected) ++counts[id];
    check(selection.reply_counts() == counts && draws->stats().plain == 9, "forced control count or sampler mismatch");

    // Trace an uninterrupted execution to check absolute positions, including controls that skip draws.
    const auto traced = sv::make_job_sampler(sampling, options);
    sv::LogitTransformSelection uninterrupted(spec, prompt.size(), traced);
    uninterrupted.reset();
    for (const auto& row : rows) (void)uninterrupted.select(row);
    uninterrupted.seal()->publish();
    check(reference->rng_digest().has_value() && traced->rng_digest() == reference->rng_digest(),
          "thinking budget sampled at a different absolute position");
}
}  // namespace

int main() try {
    for (bool sampled : {false, true}) {
        parity({1.5, 0, 1, {}}, sampled);
        parity({0, 0.625, 1, {}}, sampled);
        parity({0, 0, 1.375, {}}, sampled);
        parity({1.5, 0.4375, 1.25, {{6, 3.25}, {2, -0.375}}}, sampled);
    }
    budget_window(false);
    budget_window(true);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
