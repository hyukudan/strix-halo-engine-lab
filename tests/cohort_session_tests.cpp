#include "strix/serve/cohort_session.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/session/checkpoint_io.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sv = strix::serve;
namespace ex = strix::exec;
namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
// A broken contract inside the fake backend ends the test: thrown, the session would turn it into a request error.
void backend_contract(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "fake backend contract broken: " << message << '\n';
        std::abort();
    }
}

// The fake owns real per-lane contexts; the session, queue, leases and
// publication path are the production implementations under test.
class Backend final : public sv::CohortBackend {
public:
    explicit Backend(std::uint32_t slots = 2U, std::uint32_t pass_rows = 2U)
        : contexts(slots), retained(slots), pass_rows_(pass_rows) {}
    [[nodiscard]] ex::RouteCounters startup_route_counters() const noexcept override {
        ex::RouteCounters counts;
        if (record_routes) counts.graphs[static_cast<std::size_t>(ex::GraphRoute::window)].captures = 2U;
        return counts;
    }
    std::uint32_t lanes() const override { return static_cast<std::uint32_t>(contexts.size()); }
    std::uint32_t rows_per_forward() const override { return pass_rows_; }
    std::uint32_t rows_per_round() const override { return lanes(); }
    std::uint32_t max_positions() const override { return 32; }
    sv::PromptPieceRule prompt_piece_rule() const override { return {1U, 0U}; }
    sv::PrefillGroupCapacity prompt_group_capacity() const override {
        return group_prefill ? sv::PrefillGroupCapacity{.members = lanes(), .rows = std::max(32U, 4U * lanes()),
                                                       .reason = "fixture-group"}
                             : CohortBackend::prompt_group_capacity();
    }
    void prefill_group(std::span<const sv::CohortPrompt> members) override {
        backend_contract(group_prefill && members.size() <= lanes(), "unavailable group pass ran");
        ++group_calls;
        for (const auto& member : members) prefill(member.lane, member.tokens, member.first);
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> ids, bool first) override {
        backend_contract(pending.empty(), "prefill overlaps an uncommitted batch");
        auto& context = contexts.at(lane);
        if (first) { context.clear(); ++starts; }
        context.insert(context.end(), ids.begin(), ids.end());
        prefill_rows += ids.size();
    }
    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> ids,
                std::span<std::uint32_t> top) override {
        backend_contract(pending.empty(), "verify overlaps an uncommitted batch");
        if (record_routes) {
            if (!graph_installed_) {
                const ex::GraphRouteScope route(ex::GraphRoute::cohort);
                const ex::GraphRecording recording;
                ex::record_fusion_site(ex::FusionSite::lane_conv_add);
                graph_.installed(recording);
                graph_installed_ = true;
            }
            graph_.launched();
            ex::record_window_decline(ex::WindowDecline::unsupported);
            ex::record_advance_use(ex::AdvanceRoute::plain);
        }
        max_groups = std::max(max_groups, groups.size());
        backend_contract(groups.size() == ids.size() && ids.size() == top.size(), "batch shape mismatch");
        const auto passes = sv::plan_cohort_passes(static_cast<unsigned>(groups.size()), pass_rows_);
        max_passes = std::max(max_passes, passes.count);
        for (unsigned pass = 0; pass < passes.count; ++pass) {
            const auto first = passes.first(pass);
            for (unsigned row = first; row < first + passes.rows(pass); ++row) {
                const auto& group = groups[row];
                backend_contract(group.rows == 1, "greedy fixture unexpectedly drafts");
                auto context = contexts.at(group.lane);
                context.push_back(ids[row]);
                top[row] = next(context);
                pending.push_back({group.lane, ids[row]});
            }
        }
    }
    void commit(std::span<const std::uint32_t> keep) override {
        backend_contract(keep.size() == pending.size(), "commit shape mismatch");
        for (std::size_t i = 0; i < keep.size(); ++i) {
            backend_contract(keep[i] == 1, "greedy fixture did not commit its anchor");
            contexts.at(pending[i].first).push_back(pending[i].second);
        }
        pending.clear();
    }
    bool supports_final_logits() const override { return sampled; }
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        backend_contract(sampled && std::ranges::any_of(pending, [lane](const auto& row) { return row.first == lane; }),
              "logits read outside a sampled lane");
        ++logit_reads;
        return logits;
    }
    void release(std::uint32_t lane) override { contexts.at(lane).clear(); ++releases; }
    std::uint64_t resident_prefix_rows(std::uint32_t lane, std::span<const std::uint32_t> prompt,
                                       std::span<const std::uint32_t>) const noexcept override {
        if (!retain || prompt.empty()) return 0;
        const auto& kept = retained[lane];
        const auto match = std::ranges::mismatch(kept, prompt.first(prompt.size() - 1U));
        return static_cast<std::uint64_t>(match.in1 - kept.begin());
    }
    std::uint64_t restore(std::uint32_t lane, std::span<const std::uint32_t> prompt) override {
        const auto rows = resident_prefix_rows(lane, prompt, {});
        retained.at(lane).clear();
        const auto prefix = prompt.first(static_cast<std::size_t>(rows));
        contexts.at(lane).assign(prefix.begin(), prefix.end());
        return rows;
    }
    void capture(std::uint32_t lane, std::span<const std::uint32_t> rows) override {
        if (retain) retained.at(lane).assign(rows.begin(), rows.end());
    }
    void bind_lane(std::uint32_t, std::uint64_t, std::span<const std::uint32_t> words) override {
        bound.emplace_back(words.begin(), words.end());
    }
    std::vector<std::vector<std::uint32_t>> bound;
    static std::uint32_t next(std::span<const std::uint32_t> context) {
        std::uint32_t value = 7;
        for (const auto id : context) value = (value * 5U + id) % 97U;
        return value;
    }
    std::vector<std::vector<std::uint32_t>> contexts, retained;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pending;
    std::size_t max_groups = 0, starts = 0, releases = 0, prefill_rows = 0, logit_reads = 0;
    bool sampled = false, retain = false, group_prefill = false, record_routes = false;
    std::uint32_t group_calls = 0;
    unsigned max_passes = 0;
    std::array<float, 3> logits{-4.0F, 3.0F, 2.0F};
private:
    std::uint32_t pass_rows_;
    ex::GraphRouteCounter graph_;
    bool graph_installed_ = false;
};

sv::GenerationJob job(std::vector<std::uint32_t> prompt, std::uint32_t count = 4) {
    sv::GenerationJob result;
    result.prompt = std::move(prompt);
    result.max_tokens = count;
    return result;
}
std::vector<std::uint32_t> solo(const sv::GenerationJob& request) {
    auto context = request.prompt;
    std::vector<std::uint32_t> result;
    for (std::uint32_t i = 0; i < request.max_tokens; ++i) {
        const auto id = Backend::next(context);
        result.push_back(id);
        context.push_back(id);
        if (std::ranges::find(request.stop_tokens, id) != request.stop_tokens.end()) break;
    }
    return result;
}
void drain_owner(sv::SessionRuntime& runtime, sv::GenerationQueue& queue) {
    for (unsigned step = 0; step < 100; ++step) {
        const auto snapshot = queue.snapshot();
        if (snapshot.running == 0 && snapshot.queued == 0) return;
        runtime.step(false);
    }
    throw std::runtime_error("cohort session failed to finish bounded host work");
}
std::vector<std::uint32_t> drain(const std::shared_ptr<sv::GenerationTicket>& ticket) {
    bool done = false;
    auto ids = ticket->wait(std::chrono::milliseconds(0), done, false);
    check(done, "ticket was not completed");
    check(ticket->error().empty(), "unexpected request error");
    return ids;
}

void exercise_wide_session() {
    constexpr unsigned pass_rows = 16U;
    for (const unsigned width : {16U, 32U, 64U}) {
        Backend backend(width, pass_rows);
        backend.group_prefill = true;
        sv::GenerationQueue queue(width);
        sv::CohortConfig config;
        config.context_draft = false;
        config.prompt_slice = 4U * width;
        config.prompt_group.max_members = width;
        sv::CohortSession session(queue, backend, config);
        session.set_fake_clock(1.0);

        std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
        std::vector<std::vector<std::uint32_t>> expected;
        for (unsigned lane = 0; lane < width; ++lane) {
            const auto request = job({lane, 11U, 13U}, 4U + lane % 3U);
            expected.push_back(solo(request));
            auto ticket = queue.submit(request);
            check(ticket != nullptr, "queue refused a request within the cohort capacity");
            tickets.push_back(std::move(ticket));
        }
        session.runtime().step(false);
        check(session.runtime().live() == width, "full-width burst did not admit every request");
        drain_owner(session.runtime(), queue);
        check(backend.group_calls != 0U && backend.max_groups == width && backend.max_passes == width / pass_rows,
              "wide session did not exercise a full round and all its physical passes");
        for (unsigned lane = 0; lane < width; ++lane) {
            check(drain(tickets[lane]) == expected[lane], "wide cohort IDs differed from solo");
            check(tickets[lane]->stats().finish == "length", "wide cohort did not finish normally");
        }
        check(queue.snapshot().completed == width && backend.releases == width, "wide cohort leaked a request or slot");
    }
}

void exercise_session() {
    Backend backend;
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.prompt_share = 0.0;  // prompts never wait on decode debt (no wall-clock input): the grouping is deterministic
    config.context_draft = false;
    config.prompt_slice = 32;
    sv::CohortSession session(queue, backend, config);
    // The host fixture must not price prompt/decode debt using runner scheduling latency.
    session.set_fake_clock(1.0);
    auto& runtime = session.runtime();

    auto a_job = job({11, 12, 13}, 8);
    auto b_job = job({21, 22, 23}, 5);
    std::vector<std::uint32_t> a_stream;
    const auto a_expected = solo(a_job), b_expected = solo(b_job);
    auto a = queue.submit(a_job), b = queue.submit(b_job);
    check(a && b, "queue refused two requests within capacity");
    runtime.step(false);
    check(a->wait_admission(std::chrono::milliseconds(0)) &&
          b->wait_admission(std::chrono::milliseconds(0)) && runtime.live() == 2,
          "session did not admit concurrent requests");
    for (unsigned step = 0; (a_stream.empty() || backend.max_groups < 2) && step < 10; ++step) {
        bool done = false;
        const auto chunk = a->wait(std::chrono::milliseconds(0), done, false);
        a_stream.insert(a_stream.end(), chunk.begin(), chunk.end());
        if (done) {
            std::cerr << "step " << step << ": error '" << a->error() << "', finish " << a->stats().finish << ", streamed "
                      << a_stream.size() << ", max_groups " << backend.max_groups << '\n';
        }
        check(!done, "stream finished before cancellation could be exercised");
        if (a_stream.empty() || backend.max_groups < 2) runtime.step(false);
    }
    check(!a_stream.empty() && a_stream.size() < a_expected.size(), "stream did not publish before completion");
    a->cancel();
    drain_owner(runtime, queue);
    auto a_ids = a_stream;
    const auto rest = drain(a);
    a_ids.insert(a_ids.end(), rest.begin(), rest.end());
    const auto b_ids = drain(b);
    check(a_ids.size() >= a_stream.size() && a_ids.size() <= a_expected.size() &&
          std::equal(a_stream.begin(), a_stream.end(), a_ids.begin()) &&
          std::equal(a_ids.begin(), a_ids.end(), a_expected.begin()),
          "cancelled stream differs from its solo prefix");
    check(a->stats().finish == "cancelled" && a->stats().generated_tokens == a_ids.size(),
          "cancelled ticket did not retain its emitted prefix/accounting");
    check(b_ids == b_expected && b->stats().finish == "length", "cancellation changed its concurrent peer");
    check(backend.max_groups == 2 && backend.releases == 2, "requests did not batch or release their lanes");
    check(runtime.live() == 0 && runtime.cache_entries() == 0, "session retained a request or prefix");

    // Same prompt after retirement must be fully prefetched, not restored from
    // a retained prefix or stale physical lane. A different prompt uses it too.
    const auto old_rows = backend.prefill_rows;
    auto repeat_job = job({11, 12, 13}, 3);
    repeat_job.stable_prefix = 2;
    auto different_job = job({41, 42}, 3);
    auto repeat = queue.submit(repeat_job), different = queue.submit(different_job);
    drain_owner(runtime, queue);
    check(drain(repeat) == solo(repeat_job) && drain(different) == solo(different_job), "lane reuse leaked context");
    check(backend.prefill_rows - old_rows == repeat_job.prompt.size() + different_job.prompt.size() - 2U,
          "reused requests skipped prompt rows");
    check(repeat->stats().cached_tokens == 0 && different->stats().cached_tokens == 0 &&
          runtime.cache_entries() == 0 && runtime.cache_stats().hits == 0,
          "request-only session advertised prefix reuse");
    check(backend.starts == 4 && backend.releases == 4, "reused lanes did not reset and retire");

    auto stop_job = job({31, 32}, 7);
    stop_job.stop_tokens = {Backend::next(stop_job.prompt)};
    auto stop = queue.submit(stop_job);
    drain_owner(runtime, queue);
    check(drain(stop) == solo(stop_job) && stop->stats().finish == "stop", "stop termination was lost");
    // Receipts carry the lane's service split on the decoder clock (they read 0 before): prefill_ms is part of the
    // first-token time, decode_ms is non-negative.
    const auto split = stop->stats();
    check(split.first_token_ms && split.prefill_ms >= 0.0 && split.prefill_ms <= *split.first_token_ms + 1e-9 &&
          split.decode_ms >= 0.0, "cohort receipt prefill_ms / decode_ms");

    // Admission rejects sampled work before it reaches the greedy backend;
    // refusal must release the reservation so a later valid job can run.
    auto sampled = job({3, 4});
    sampled.sampling.temperature = 1;
    const auto before_reject = backend.starts;
    auto refused = queue.submit(sampled);
    drain_owner(runtime, queue);
    bool done = false;
    const auto refused_ids = refused->wait(std::chrono::milliseconds(0), done, false);
    check(refused_ids.empty() && done &&
          refused->error().find("temperature") != std::string::npos,
          "unsupported sampling was not refused as an admission error");
    check(backend.starts == before_reject, "refused sampled job touched physical state");
    auto valid_job = job({3, 4}, 2);
    auto valid = queue.submit(valid_job);
    drain_owner(runtime, queue);
    check(drain(valid) == solo(valid_job) && runtime.live() == 0, "admission refusal leaked a lease");
}
// The receipt split on a controlled decoder clock: every clock read advances 1 ms. The decoder's own event times
// (submit, first id, done) reach the finished hook; the receipt must report prefill_ms = first - submit and
// decode_ms = done - first, summing to done - submit. The prompt is read in one-row slices and decodes few ids, so
// the two intervals differ and a swapped or duplicated split fails.
void exercise_receipt_split() {
    Backend backend;
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.prompt_share = 0.0;  // prompts never wait on decode debt (no wall-clock input): the grouping is deterministic
    config.context_draft = false;
    config.prompt_slice = 1;
    double submit = -1.0, first = -1.0, done = -1.0;
    sv::CohortSessionHooks hooks;
    hooks.finished = [&](const sv::GenerationJob&, const sv::CohortResult& result) {
        submit = result.submit_ms;
        first = result.first_ms;
        done = result.done_ms;
    };
    sv::CohortSession session(queue, backend, config, std::move(hooks));
    session.set_fake_clock(1.0);
    auto& runtime = session.runtime();
    auto work = job({41, 42, 43, 44, 45, 46, 47, 48}, 2);
    auto ticket = queue.submit(work);
    drain_owner(runtime, queue);
    check(drain(ticket) == solo(work), "fake-clock request changed its ids");
    const auto stats = ticket->stats();
    check(submit >= 0.0 && first > submit && done > first, "controlled clock: event times not captured in order");
    check(first - submit != done - first, "controlled clock: test setup needs unequal prefill and decode intervals");
    check(stats.prefill_ms == first - submit, "controlled clock: prefill_ms != first - submit");
    check(stats.decode_ms == done - first, "controlled clock: decode_ms != done - first");
    check(stats.prefill_ms + stats.decode_ms == done - submit, "controlled clock: split does not sum to done - submit");
}

void exercise_sampling() {
    Backend backend;
    backend.sampled = true;
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.prompt_share = 0.0;  // prompts never wait on decode debt (no wall-clock input): the grouping is deterministic
    config.context_draft = false;
    sv::CohortSession session(queue, backend, config);
    // Keep the mixed-width sampling check independent of wall-clock prompt debt.
    session.set_fake_clock(1.0);
    auto& runtime = session.runtime();
    sv::ApiConfig api;
    api.sampling_policy = "sampling-v1";
    session.configure_api(api);
    check(api.sampling_policy == "sampling-v1", "sampling backend lost the HTTP policy");
    Backend greedy_backend;
    sv::GenerationQueue greedy_queue;
    sv::CohortSession greedy_session(greedy_queue, greedy_backend, config);
    auto greedy_api = api;
    greedy_session.configure_api(greedy_api);
    check(greedy_api.sampling_policy == "reject", "unsupported backend advertised sampling");
    check(api.engine_sampling_filters.temperature && api.engine_sampling_filters.seed &&
          api.engine_sampling_filters.top_k && api.engine_sampling_filters.top_p && api.engine_sampling_filters.min_p,
          "sampling backend did not advertise its executed filters");

    auto request = job({3, 4}, 5);
    request.sampling.temperature = 1.0;
    request.sampling.top_k = 1;
    request.sampling.top_p = 0.8;
    request.sampling.min_p = 0.1;
    request.sampling.seed = 544;
    request.sampling.seeded = true;
    const auto lone = queue.submit(request);
    drain_owner(runtime, queue);
    const auto expected = drain(lone);
    check(expected == std::vector<std::uint32_t>(request.max_tokens, 1U) && expected != solo(request),
          "sampled request took the greedy route or ignored top-k");
    const auto lone_stats = lone->stats();
    const auto receipt = std::ranges::find_if(lone_stats.engine_extra,
        [](const auto& pair) { return pair.first == "sampling_receipt"; });
    check(lone_stats.sampling == "sampling-v1" && receipt != lone_stats.engine_extra.end() &&
          receipt->second.find("\"seed\":544") != std::string::npos &&
          receipt->second.find("\"drafts\":0") != std::string::npos,
          "sampled result omitted the effective policy receipt");

    request.max_tokens = 24;
    request.sampling.top_k = 2;
    request.sampling.top_p = 1.0;
    const auto stochastic_start = backend.logit_reads;
    const auto stochastic = queue.submit(request);
    drain_owner(runtime, queue);
    const auto seeded = drain(stochastic);
    check(seeded.size() == request.max_tokens && std::ranges::find(seeded, 1U) != seeded.end() &&
          std::ranges::find(seeded, 2U) != seeded.end(), "seeded fixture did not draw both supported tokens");

    const auto greedy_job = job({9, 7}, request.max_tokens);
    const auto greedy = queue.submit(greedy_job);
    const auto mixed = queue.submit(request);
    drain_owner(runtime, queue);
    check(drain(mixed) == seeded && drain(greedy) == solo(greedy_job) &&
          greedy->stats().sampling == "greedy" && backend.max_groups == 2 &&
          backend.logit_reads - stochastic_start == 2U * request.max_tokens,
          "seeded sampling changed by cohort width or read the greedy lane");

    ++request.sampling.seed;
    const auto other_seed = queue.submit(request);
    drain_owner(runtime, queue);
    check(drain(other_seed) != seeded, "a different seed did not change the stochastic continuation");

    request.sampling.temperature = 1e-100;
    const auto refused = queue.submit(request);
    drain_owner(runtime, queue);
    bool done = false;
    check(refused->wait(std::chrono::milliseconds(0), done, false).empty() && done &&
          refused->error().find("temperature") != std::string::npos,
          "positive temperature rounded to zero and ran greedy");
    check(refused->stats().error_status == 400, "a sampling refusal did not carry HTTP 400");
}
void exercise_hooks() {
    Backend backend;
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.prompt_share = 0.0;  // prompts never wait on decode debt (no wall-clock input): the grouping is deterministic
    config.context_draft = false;
    sv::CohortSessionHooks hooks;
    std::size_t prepared = 0, finished = 0;
    std::vector<std::string> finishes;
    std::uint32_t seen_identity = 0;
    hooks.prepare = [&](const sv::GenerationJob& request_job, sv::CohortRequest& request) {
        ++prepared;
        if (request_job.prompt.front() == 99U) throw std::invalid_argument("engine refused the prompt");
        if (request_job.prompt.front() == 31U) request.stop.push_back(Backend::next(request_job.prompt));
        if (request_job.prompt.front() == 5U) request.context_tokens = 4U;
        request.sampler_options.request_identity = 7U;
        seen_identity = static_cast<std::uint32_t>(request.sampler_options.request_identity);
        request.traits = {request_job.prompt.front(), 2U};
    };
    hooks.finished = [&](const sv::GenerationJob& request_job, const sv::CohortResult& result) {
        ++finished;
        check(result.ids.size() <= request_job.max_tokens, "finished hook saw more ids than requested");
        finishes.emplace_back(result.finish);
    };
    sv::CohortSession session(queue, backend, config, hooks);
    auto& runtime = session.runtime();

    // An engine default stop id added by prepare ends the request and reports stop.
    auto stop_job = job({31, 32}, 7);
    const auto stop = queue.submit(stop_job);
    drain_owner(runtime, queue);
    auto stop_expected = stop_job;
    stop_expected.stop_tokens = {Backend::next(stop_job.prompt)};
    check(drain(stop) == solo(stop_expected) && stop->stats().finish == "stop" && seen_identity == 7U,
          "prepare did not reach the request");
    check(!backend.bound.empty() && backend.bound.back() == std::vector<std::uint32_t>({31U, 2U}),
          "prepare traits did not reach the backend");

    // The context ceiling ends the request as context; a tie with max_tokens is length.
    auto context_job = job({5, 6}, 10);
    const auto context = queue.submit(context_job);
    drain_owner(runtime, queue);
    auto context_expected = context_job;
    context_expected.max_tokens = 4;
    check(drain(context) == solo(context_expected) && context->stats().finish == "context",
          "context ceiling did not finish as context");
    context_job.max_tokens = 4;
    const auto tie = queue.submit(context_job);
    drain_owner(runtime, queue);
    check(drain(tie) == solo(context_job) && tie->stats().finish == "length", "a tie with max_tokens was not length");

    // prepare refusing a job refuses it like validate and leaks nothing.
    const auto starts = backend.starts;
    const auto refused = queue.submit(job({99, 1}));
    drain_owner(runtime, queue);
    bool done = false;
    check(refused->wait(std::chrono::milliseconds(0), done, false).empty() && done &&
          refused->error().find("engine refused") != std::string::npos && backend.starts == starts,
          "prepare refusal did not refuse the job");
    // a prepare refusal is a request error: HTTP 400 with the invalid_request code, not the execution-failure default
    check(refused->stats().error_status == 400 && refused->stats().error_code == "invalid_request",
          "prepare refusal did not carry HTTP 400");
    const auto valid_job = job({3, 4}, 2);
    const auto valid = queue.submit(valid_job);
    drain_owner(runtime, queue);
    check(drain(valid) == solo(valid_job) && runtime.live() == 0, "prepare refusal leaked a lease");

    check(prepared == 5U && finished == 4U && finishes == std::vector<std::string>({"stop", "context", "length", "length"}),
          "finished hook was not called once per finished request");
}
void exercise_idle_and_annotate() {
    {   // an idle callback never makes step(false) block: two consecutive calls on an empty queue return promptly
        Backend backend;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.prompt_share = 0.0;  // prompts never wait on decode debt (no wall-clock input): the grouping is deterministic
        config.context_draft = false;
        sv::CohortSessionHooks hooks;
        int beats = 0;
        hooks.idle = [&] { ++beats; };
        hooks.idle_interval = std::chrono::milliseconds(1000);
        sv::CohortSession session(queue, backend, config, hooks);
        for (int i = 0; i < 2; ++i) {
            const auto start = std::chrono::steady_clock::now();
            session.runtime().step(false);
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            check(ms < 200.0, "step(false) with an idle callback blocked on an empty queue");
        }
        check(beats >= 1, "idle callback was not called");
    }
    {   // annotate sees the sampling receipt and populated stats; the published stats keep the receipt
        Backend backend;
        backend.sampled = true;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.prompt_share = 0.0;  // prompts never wait on decode debt (no wall-clock input): the grouping is deterministic
        config.context_draft = false;
        sv::CohortSessionHooks hooks;
        bool called = false, saw = false;
        hooks.annotate = [&](const sv::GenerationJob&, const sv::CohortResult& result, sv::GenerationStats& stats) {
            called = true;
            saw = !result.sampling_receipt.empty() && stats.generated_tokens == result.ids.size() &&
                  stats.generated_tokens != 0U && !stats.sampling.empty() &&
                  std::ranges::any_of(stats.engine_extra, [&](const auto& pair) {
                      return pair.first == "sampling_receipt" && pair.second == result.sampling_receipt; });
        };
        sv::CohortSession session(queue, backend, config, hooks);
        auto request = job({3, 4}, 5);
        request.sampling.temperature = 1.0;
        request.sampling.top_k = 1;
        request.sampling.seed = 544;
        request.sampling.seeded = true;
        const auto ticket = queue.submit(request);
        drain_owner(session.runtime(), queue);
        drain(ticket);
        check(called && saw, "annotate did not see the sampling receipt alongside populated stats");
    }
}

void exercise_graph_route_accounting() {
    ex::RouteCounters counts;
    const ex::RouteCounterScope owner(&counts);
    ex::GraphRouteCounter graph;
    {
        const ex::GraphRecording failed;
        ex::record_fusion_site(ex::FusionSite::read_norm, 9U);
    }
    {
        const ex::GraphRouteScope route(ex::GraphRoute::window);
        const ex::GraphRecording recording;
        ex::record_fusion_site(ex::FusionSite::read_norm, 2U);
        graph.installed(recording);
    }
    graph.launched();
    graph.launched();
    ex::record_fusion_site(ex::FusionSite::read_norm, 3U);
    ex::record_window_admission();
    const auto& window = counts.graphs[static_cast<std::size_t>(ex::GraphRoute::window)];
    check(window.captures == 1U && window.launches == 2U && window.replays == 1U &&
          counts.fusion[static_cast<std::size_t>(ex::FusionSite::read_norm)] == 7U && counts.windows_admitted == 1U,
          "graph fusion counted recording work or lost a replay");
    ex::GraphRouteCounter joined;
    {
        const ex::GraphRouteScope route(ex::GraphRoute::speculative_full_step);
        const ex::GraphRecording recording;
        graph.launched();
        joined.installed(recording);
    }
    joined.launched();
    check(window.launches == 2U && counts.fusion[static_cast<std::size_t>(ex::FusionSite::read_norm)] == 9U,
          "a graph included in a capture must count its fused work through the containing graph");
}

void exercise_scheduler() {
    Backend backend;
    backend.record_routes = true;
    backend.retain = true;
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.context_draft = false;
    config.prompt_share = 0;
    config.prompt_slice = 8U;
    config.prompt_slice_decoding = 4U;
    std::vector<sv::CohortTimelineEvent> events;
    config.timeline = [&](const sv::CohortTimelineEvent& event) {
        events.push_back(event);
        if (event.kind == "decode") throw std::runtime_error("diagnostic sink failed");
    };
    sv::CohortSessionHooks hooks;
    hooks.scheduler_admin = hooks.scheduler_metrics = true;
    bool annotated = false;
    hooks.annotate = [&](const sv::GenerationJob& request, const sv::CohortResult& result, sv::GenerationStats& stats) {
        if (request.prompt.front() != 20U || request.prompt.size() != 4U) return;
        annotated = result.lane == 1U && stats.cached_tokens == 2U &&
                    std::ranges::any_of(stats.engine_extra, [](const auto& field) {
                        return field.first == "cohort_scheduler" &&
                               sv::parse_json(field.second).find("restored_rows")->as_int() == 2;
                    });
    };
    sv::CohortSession session(queue, backend, config, hooks);
    session.set_fake_clock(0.1);
    sv::ApiConfig api;
    api.api_key = "test-key";
    api.route_data = [](const sv::HttpRequest& req) -> std::optional<sv::Json> {
        if (req.path == "/test") return sv::Json("original route");
        return std::nullopt;
    };
    api.metrics_extra = [] { return std::string("existing_metric 1"); };
    session.configure_api(api);
    sv::ApiService service(api, std::shared_ptr<const sv::BpeTokenizer>{}, queue, 32, false);
    struct Writer final : sv::HttpResponseWriter {
        int status = 0;
        std::string body;
        void send(int code, std::string_view, std::string_view data,
                  const std::vector<std::pair<std::string, std::string>>&) override { status = code; body = data; }
        bool begin_stream(int, std::string_view, const std::vector<std::pair<std::string, std::string>>&) override {
            return false;
        }
        bool write(std::string_view) override { return false; }
        void end_stream() override {}
        bool client_gone() const override { return false; }
    };
    const auto http = [&](std::string method, std::string path, std::string body = {}, bool auth = true) {
        sv::HttpRequest req;
        req.method = std::move(method);
        req.path = req.target = std::move(path);
        req.body = std::move(body);
        if (auth) req.headers.emplace_back("authorization", "Bearer test-key");
        Writer writer;
        service.handle(req, writer);
        return writer;
    };
    check(http("GET", "/admin/sched", {}, false).status == 401, "scheduler admin bypassed authentication");
    check(http("GET", "/test").body == "\"original route\"", "scheduler setup replaced another route");
    check(http("GET", "/stats", {}, false).status == 401, "route stats bypassed authentication");
    const auto initial_stats = http("GET", "/stats");
    const auto initial_payload = sv::parse_json(initial_stats.body);
    const auto* initial_routes = initial_payload.find("route_counters");
    check(initial_stats.status == 200 && (initial_routes != nullptr) == ex::route_counters_enabled(),
          "route stats endpoint ignored the switch");
    if (initial_routes) {
        check(initial_routes->find("schema")->as_string() == "strix-route-counters/v1" &&
              initial_routes->find("finished_requests")->as_int() == 0 &&
              initial_routes->find("graphs")->find("window")->find("captures")->as_int() == 2,
              "route stats omitted startup counters");
    }
    auto a = queue.submit(job({10, 11, 12}, 1));
    auto b = queue.submit(job({20, 21, 22}, 1));
    drain_owner(session.runtime(), queue);
    drain(a);
    drain(b);
    const auto follow = job({20, 21, 30, 31}, 2);
    const auto warm = queue.submit(follow);
    drain_owner(session.runtime(), queue);
    check(drain(warm) == solo(follow) && annotated, "prefix hit did not select lane 1 or reach annotate");
    const auto after_warm = sv::parse_json(http("GET", "/stats").body);
    if (const auto* routes = after_warm.find("route_counters")) {
        const auto* graph = routes->find("graphs")->find("cohort");
        const auto launches = graph->find("launches")->as_int();
        check(routes->find("finished_requests")->as_int() == 3 && launches > 1 &&
              graph->find("captures")->as_int() == 1 && graph->find("replays")->as_int() == launches - 1 &&
              routes->find("fusion_sites")->find("lane_conv_add")->as_int() == launches &&
              routes->find("window_declines")->find("unsupported")->as_int() == launches &&
              routes->find("advance_used")->find("plain")->as_int() == launches,
              "request-boundary stats lost or double-counted work");
    }

    const auto cold = queue.submit(job({1, 2, 3}, 6));
    session.runtime().step(false);
    cold->cancel();
    drain_owner(session.runtime(), queue);
    drain(cold);
    check(events.size() >= 4U && events.front().kind == "admit" && events.back().kind == "cancel",
          "scheduler timeline omitted admission or cancellation");
    const auto own_events = [&](std::string_view kind) {
        return std::ranges::count_if(events, [&](const auto& event) {
            return event.request == 3U && event.lane == 1U && event.kind == kind;
        });
    };
    check(own_events("admit") == 1 && own_events("prefill") == 1 && own_events("decode") == 2 &&
          own_events("finish") == 1, "timeline omitted a warm request phase");
    for (std::size_t i = 0; i < events.size(); ++i)
        check(events[i].sequence == i + 1U && events[i].duration_ms >= 0.0, "invalid timeline ordering or duration");
    const auto row = sv::parse_json(sv::cohort_timeline_json(events.front()).dump());
    check(row.find("event")->as_string() == "strix-cohort-timeline" && row.find("request")->as_int() == 1 &&
          row.find("kind")->as_string() == "admit", "invalid timeline JSON shape");

    const auto get = http("GET", "/admin/sched");
    const auto admin = sv::parse_json(get.body);
    check(get.status == 200 && admin.find("schema")->as_string() == "strix-cohort-scheduler-v1" &&
          admin.find("slots")->as_int() == 2 && admin.find("epoch")->as_int() == 0 &&
          admin.find("counters")->find("step_rows")->as_int() > 0 &&
          admin.find("counters")->find("units")->as_int() > 0, "invalid scheduler JSON shape or counters");
    check(http("POST", "/admin/sched", R"({"reset_counters":1})").status == 400 &&
          http("PUT", "/admin/sched").status == 405, "scheduler accepted an invalid update");
    const auto reset = sv::parse_json(http("POST", "/admin/sched", R"({"reset_counters":true})").body);
    check(reset.find("epoch")->as_int() == 1 && reset.find("counters")->find("steps")->as_int() == 0,
          "scheduler did not reset at the published boundary");
    const auto metrics = http("GET", "/metrics");
    check(metrics.status == 200 && metrics.body.find("existing_metric 1\n# HELP") != std::string::npos &&
          metrics.body.find("strix_cohort_decode_rows_total 0\n") == std::string::npos &&
          metrics.body.find("# TYPE strix_cohort_decode_rows_total counter") != std::string::npos,
          "shared metrics were lost or reset with the admin counters");
    const auto pending = sv::parse_json(http("POST", "/admin/sched", R"({"gap_ms":10})").body);
    check(pending.find("epoch")->as_int() == 2 && pending.find("gap_ms")->as_double() == 10.0 &&
          pending.find("effective_gap_ms")->as_double() == 0.0, "HTTP thread applied a gap update directly");
    auto next = queue.submit(job({7, 8, 9}, 1));
    drain_owner(session.runtime(), queue);
    drain(next);
    const auto applied = sv::parse_json(http("GET", "/admin/sched").body);
    check(applied.find("effective_gap_ms")->as_double() == 10.0 &&
          applied.find("counters")->find("steps")->as_int() > 0, "owner did not apply the published scheduler policy");
}

// Source compatibility of the round-2 header: a braced fourth argument selects the hooks overload (not ambiguous), a
// validate callable alone still binds, and positional CohortResult initialisers keep their field order.
void exercise_compatibility() {
    Backend backend;
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.prompt_share = 0.0;  // prompts never wait on decode debt (no wall-clock input): the grouping is deterministic
    config.context_draft = false;
    sv::CohortSession braced(queue, backend, config, {});
    std::size_t validated = 0;
    Backend other;
    sv::GenerationQueue other_queue;
    sv::CohortSession with_validate(other_queue, other, config,
                                    [&validated](const sv::GenerationJob&) { ++validated; });
    const auto ran_job = job({4, 5}, 2);
    const auto ran = other_queue.submit(ran_job);
    drain_owner(with_validate.runtime(), other_queue);
    check(drain(ran) == solo(ran_job) && validated == 1U, "a validate callable alone did not bind");
    // every leading field positionally (the -Wextra build requires the full list); finish keeps its default
    const sv::CohortResult positional{9U, {1U, 2U}, "", 3U, true, 0.0, 0.0, 0.0, 0U, 0U, 0U, false, "greedy", ""};
    check(positional.restored == 3U && positional.first_from_prefill && positional.finish == "error",
          "positional CohortResult initialiser changed meaning");
    (void)braced;
}
} // namespace

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// Arrival gather (CohortSessionHooks::arrival_gather): a request that reaches an idle cohort a few ms after another is
// admitted in the same turn (one prompt group); off (0), the first turn starts the first request alone; with every
// slot taken the turn never waits; the ids of both requests are their solo ids either way. The shared default is on
// (kArrivalGather, every engine on the session); STRIX_SERVE_ARRIVAL_GATHER_MS replaces the engine's value (0 = off).
// Arms: 0 = engine 400 ms, 1 = engine 0, 2 = default hooks + env 400, 3 = engine 400 + env 0.
void exercise_group_capabilities() {
    for (const bool native_group : {false, true}) {
        for (const bool enabled : {false, true}) {
            Backend backend;
            backend.group_prefill = native_group;
            sv::GenerationQueue queue;
            sv::CohortConfig config;
            config.prompt_slice = 32;
            config.context_draft = false;
            if (!enabled) config.prompt_group.mode = sv::PrefillGroupPolicy::Mode::off;
            const bool grouped = native_group && enabled;
            sv::CohortSessionHooks hooks;
            hooks.scheduler_admin = true;
            sv::CohortSession session(queue, backend, config, hooks);
            sv::ApiConfig api;
            session.configure_api(api);
            auto value = sv::Json::object();
            api.capabilities_extra(value);
            const auto* group = value.find("prefill_group");
            check(value.find("scheduler")->as_string() == "cohort" && value.find("arrival_gather_us")->as_int() == 15000,
                  "cohort capabilities omitted the shared scheduler or gather policy");
            check(group && group->find("effective")->as_bool() == grouped &&
                      group->find("max_members")->as_int() == (grouped ? 2 : 1), "group receipt disagrees with binding");
            const auto first = job({11, 12, 13}, 3), second = job({21, 22}, 3);
            const auto a = queue.submit(first), b = queue.submit(second);
            drain_owner(session.runtime(), queue);
            check(backend.group_calls == (grouped ? 1U : 0U), "shared session did not honor the group receipt");
            sv::HttpRequest request;
            request.method = "GET";
            request.path = "/admin/sched";
            const auto stats = api.route_data(request);
            check(stats && stats->find("counters")->find("grouped_prompts")->as_int() == (grouped ? 2 : 0),
                  "scheduler did not count the executed group members");
            check(drain(a) == solo(first) && drain(b) == solo(second), "grouped session changed per-request ids");
        }
    }
}

void exercise_arrival_gather() {
    {
        const sv::CohortSessionHooks defaults;
        check(defaults.arrival_gather == sv::CohortSessionHooks::kArrivalGather &&
                  sv::CohortSessionHooks::kArrivalGather == std::chrono::milliseconds(15),
              "the shared arrival gather default is not 15 ms");
    }
    for (const int arm : {0, 1, 2, 3}) {
        const bool on = arm == 0 || arm == 2;
        set_env("STRIX_SERVE_ARRIVAL_GATHER_MS", arm == 2 ? "400" : arm == 3 ? "0" : "");
        Backend backend;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.prompt_share = 0.0;
        config.context_draft = false;
        config.prompt_slice = 32;
        sv::CohortSessionHooks hooks;
        if (arm == 0 || arm == 3) hooks.arrival_gather = std::chrono::milliseconds(400);
        if (arm == 1) hooks.arrival_gather = std::chrono::microseconds::zero();
        sv::CohortSession session(queue, backend, config, hooks);
        set_env("STRIX_SERVE_ARRIVAL_GATHER_MS", "");
        const auto a_job = job({11, 12, 13}, 6), b_job = job({21, 22}, 5);
        const auto a = queue.submit(a_job);
        std::shared_ptr<sv::GenerationTicket> b;
        std::thread late([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(on ? 20 : 150));
            b = queue.submit(b_job);
        });
        session.runtime().step(false);
        const auto first_live = session.runtime().live();
        late.join();
        check(first_live == (on ? 2U : 1U), on ? "arrival gather did not admit the late request in the first turn"
                                               : "without arrival gather the first turn waited for a late request");
        drain_owner(session.runtime(), queue);
        check(drain(a) == solo(a_job) && drain(b) == solo(b_job), "arrival gather changed a request's ids");
    }
    {   // every slot taken: the turn starts at once
        Backend backend;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.prompt_share = 0.0;
        config.context_draft = false;
        sv::CohortSessionHooks hooks;
        hooks.arrival_gather = std::chrono::milliseconds(2000);
        sv::CohortSession session(queue, backend, config, hooks);
        const auto a = queue.submit(job({1, 2}, 3)), b = queue.submit(job({3, 4}, 3));
        const auto start = std::chrono::steady_clock::now();
        session.runtime().step(false);
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        check(ms < 1000.0, "arrival gather waited with every slot taken");
        drain_owner(session.runtime(), queue);
        drain(a);
        drain(b);
    }
}

void exercise_token_cli() {
    Backend backend;
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.context_draft = false;
    sv::CohortSession session(queue, backend, config);
    const auto path = std::filesystem::temp_directory_path() /
        ("strix-token-cli-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        const std::filesystem::path& path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    const std::array<std::uint8_t, 12> bytes{11, 0, 0, 0, 12, 0, 0, 0, 13, 0, 0, 0};
    strix::session::checkpoint_io::atomic_write(path.string(), std::as_bytes(std::span(bytes)));
    const auto ref = solo(job({11, 12, 13}, 6));
    const auto receipt = sv::run_token_cli(session.runtime(), queue, path.string(), 6U, {});
    const auto& ids = receipt.find("token_ids")->as_array();
    check(ids.size() == ref.size(), "token CLI returns the full ID list");
    for (std::size_t i = 0; i < ids.size(); ++i)
        check(ids[i].as_int() == ref[i], "token CLI uses the served target");
    check(receipt.find("finish_reason")->as_string() == "length", "token CLI preserves the finish reason");
}

int main() {
    try {
        exercise_session();
        exercise_wide_session();
        exercise_token_cli();
        exercise_receipt_split();
        exercise_sampling();
        exercise_hooks();
        exercise_idle_and_annotate();
        exercise_graph_route_accounting();
        exercise_scheduler();
        exercise_group_capabilities();
        exercise_arrival_gather();
        exercise_compatibility();
        std::cout << "cohort session: concurrent streams, cancellation, reuse, stop and no-prefix policy PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
