#include "strix/device/gate.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/cohort_host_timing.hpp"
#include "strix/serve/group_member_outcomes.hpp"
#include "strix/serve/step_budget.hpp"
#include "strix/session/checkpoint_io.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "../apps/cohort_bench.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// Test-only allocation fault injection: when cohort_test_fail_after >= 0, the allocation it counts down to throws
// std::bad_alloc once (0 = the next allocation on this thread).
thread_local int cohort_test_fail_after = -1;
thread_local bool cohort_test_fired = false;  // set when the countdown threw
thread_local bool cohort_test_fail_rest = false;  // once fired, every later allocation fails too (until disarmed)
void* operator new(std::size_t bytes) {
    if (cohort_test_fail_rest && cohort_test_fired) throw std::bad_alloc();
    if (cohort_test_fail_after >= 0 && cohort_test_fail_after-- == 0) {
        cohort_test_fired = true;
        throw std::bad_alloc();
    }
    if (auto* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
// Out of line, so the compiler does not pair an inlined free() with a visible operator new (mismatched-new-delete).
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void cohort_test_free(void* p) noexcept { std::free(p); }
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { cohort_test_free(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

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
        : contexts(slots), retained(slots), lane_receipt(slots, 0U), pass_rows_(pass_rows) {}
    [[nodiscard]] ex::RouteCounters startup_route_counters() const noexcept override {
        ex::RouteCounters counts;
        if (record_routes) counts.graphs[static_cast<std::size_t>(ex::GraphRoute::window)].captures = 2U;
        return counts;
    }
    std::uint32_t lanes() const override { return static_cast<std::uint32_t>(contexts.size()); }
    std::uint32_t rows_per_forward() const override { return pass_rows_; }
    std::uint32_t rows_per_round() const override { return lanes(); }
    std::uint32_t max_positions() const override { return reject_startup ? 4096U : 32U; }
    sv::PhaseProgram program{};
    sv::PhaseProgram phase_program() const override { return program; }
    std::uint32_t max_window(std::uint32_t) const override { return reject_startup ? pass_rows_ : 1U; }
    sv::PromptPieceRule prompt_piece_rule() const override { return {1U, 0U}; }
    sv::PrefillGroupCapacity prompt_group_capacity() const override {
        return group_prefill ? sv::PrefillGroupCapacity{.members = lanes(), .rows = std::max(32U, 4U * lanes()),
                                                       .reason = "fixture-group"}
                             : CohortBackend::prompt_group_capacity();
    }
    void prefill_group(std::span<const sv::CohortPrompt> members) override {
        if (disarm) cohort_test_fail_after = -1;
        backend_contract(group_prefill && members.size() <= lanes(), "unavailable group pass ran");
        ++group_calls;
        for (const auto& member : members) prefill(member.lane, member.tokens, member.first);
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> ids, bool first) override {
        if (disarm) cohort_test_fail_after = -1;
        backend_contract(pending.empty(), "prefill overlaps an uncommitted batch");
        if (reject_startup && ids.size() > 32U) {
            ++startup_attempts;
            throw std::invalid_argument("startup rehearsal rejected by fixture");
        }
        auto& context = contexts.at(lane);
        if (first) { context.clear(); ++starts; if (!ids.empty()) lane_receipt.at(lane) = ids.front(); }
        context.insert(context.end(), ids.begin(), ids.end());
        prefill_rows += ids.size();
    }
    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> ids,
                std::span<std::uint32_t> top) override {
        if (disarm) cohort_test_fail_after = -1;
        backend_contract(pending.empty(), "verify overlaps an uncommitted batch");
        if (record_routes) {
            if (!graph_installed_) {
                const ex::GraphRouteScope route(ex::GraphRoute::decode_full_step);
                const ex::GraphRecording recording;
                ex::record_fusion_site(ex::FusionSite::lane_conv_add);
                graph_.installed(recording);
                graph_installed_ = true;
            }
            graph_.launched();
            ex::record_window_decline(ex::WindowDecline::unsupported);
            ex::record_full_step_decline(ex::FullStepDecline::binding_mismatch);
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
    void release(std::uint32_t lane) override {
        contexts.at(lane).clear();
        ++releases;
        if (arm_release >= 0) {  // the lane is free from here: the countdown covers retirement, drain and delivery
            cohort_test_fired = false;
            cohort_test_fail_after = arm_release;
            arm_release = -1;
        }
    }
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
    // A per-lane receipt the next request on the lane replaces (the HIP runner's per-lane result): its first prompt id.
    std::vector<std::uint32_t> lane_receipt;
    int arm_release = -1;  // >= 0: the next release() arms the allocation countdown with this N
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pending;
    std::size_t max_groups = 0, starts = 0, releases = 0, prefill_rows = 0, logit_reads = 0;
    bool sampled = false, retain = false, group_prefill = false, record_routes = false;
    bool reject_startup = false;
    bool disarm = false;  // the first execution call ends an armed allocation fault window (admission tests)
    std::uint32_t group_calls = 0, startup_attempts = 0;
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

void exercise_startup_owner() {
    for (const bool exact : {false, true}) {
        Backend backend(1U, 8U);
        backend.reject_startup = true;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.exact_schedule = exact;
        config.context_draft = false;
        config.prompt_slice = 64U;
        config.lane_speculation.enabled = true;
        config.lane_speculation.startup_depth_calibration =
            sv::lane_depth_calibration(65536U, "host-fixture", strix::device::Visible{}, {}, "owner");
        const auto expected = exact ? 0U : 1U;
        sv::CohortSessionHooks hooks;
        hooks.prepare = [&](const sv::GenerationJob&, sv::CohortRequest&) {
            check(backend.startup_attempts == expected && backend.releases >= expected,
                  "owner retires the startup lane before preparing the first request");
        };
        sv::CohortSession session(queue, backend, config, std::move(hooks));
        check(backend.startup_attempts == expected && backend.releases >= expected,
              "session completes startup calibration before the listener");
        for (unsigned repeat = 0U; repeat < 2U; ++repeat) {
            const auto request = job({11U, 12U, 13U}, 1U);
            auto ticket = queue.submit(request);
            check(ticket != nullptr, "queue accepted the first request");
            drain_owner(session.runtime(), queue);
            check(drain(ticket) == solo(request), "startup fallback preserves the requested target ID");
        }
        check(backend.startup_attempts == expected, "owner tries startup calibration once in FAST and skips in EXACT");
    }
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

// live_requests (the request-lifecycle device policy hook, e.g. the dispatch keepalive lease): a lone request is
// reported live (1) before its steps and never more, and the session reports 0 once the last request finished. The
// hook never changes the ids.
void exercise_live_requests() {
    for (const unsigned n : {1U, 2U}) {
        Backend backend;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.prompt_share = 0.0;
        config.context_draft = false;
        config.prompt_slice = 1;
        std::vector<std::size_t> reported;
        sv::CohortSessionHooks hooks;
        hooks.live_requests = [&](std::size_t live) { reported.push_back(live); };
        sv::CohortSession session(queue, backend, config, std::move(hooks));
        auto& runtime = session.runtime();
        session.set_fake_clock(1.0);
        std::vector<sv::GenerationJob> works;
        std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
        for (unsigned i = 0; i < n; ++i) works.push_back(job({41U + i, 42, 43, 44}, 3));
        for (const auto& w : works) tickets.push_back(queue.submit(w));
        drain_owner(runtime, queue);
        for (unsigned i = 0; i < n; ++i) check(drain(tickets[i]) == solo(works[i]), "live_requests hook changed ids");
        check(!reported.empty() && reported.back() == 0U, "live_requests reports 0 after the last request finished");
        check(std::find(reported.begin(), reported.end(), std::size_t{1}) != reported.end(),
              "live_requests reports a live request while it runs");
        if (n == 1U)
            check(std::all_of(reported.begin(), reported.end(), [](std::size_t v) { return v <= 1U; }),
                  "a lone request is the C1 regime throughout");
    }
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
// A request whose only selection policy is its logit transform (penalties, logit_bias) is executed by the session
// through the shared selection when the backend reads final logits: greedy or sampled, with the terminal verdict.
void exercise_logit_transforms() {
    Backend backend;
    backend.sampled = true;  // final logits {-4, 3, 2}: unpenalized, id 1 repeats forever
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.prompt_share = 0.0;
    config.context_draft = false;
    std::vector<bool> demand;
    sv::CohortSessionHooks hooks;
    hooks.prepare = [&](const sv::GenerationJob& job, sv::CohortRequest& request) {
        check(!request.selection && request.prompt == job.prompt && request.stop == job.stop_tokens &&
              request.max_tokens == job.max_tokens, "generation fields unavailable before wire setup");
        demand.push_back(request.selection_reads_logits);
        request.traits = {31U};
    };
    hooks.finalize_scores = [](sv::CohortOutput output, auto& traits) {
        traits.push_back(static_cast<std::uint32_t>(output));
    };
    sv::CohortSession session(queue, backend, config, hooks);
    session.set_fake_clock(1.0);
    auto& runtime = session.runtime();
    sv::ApiConfig api;
    api.sampling_policy = "sampling-v1";
    session.configure_api(api);
    check(runtime.capabilities().logit_transforms && api.engine_sampled_transforms,
          "a logits-reading cohort did not advertise the shared logit transforms");
    check(!runtime.capabilities().thinking_budget && !api.engine_sampled_thinking_budget,
          "a transform-only owner advertised thinking budgets without a binding");

    const auto penalty = [](double presence, double frequency, double repetition) {
        sv::LogitTransform transform;
        transform.presence = presence;
        transform.frequency = frequency;
        transform.repetition = repetition;
        return transform;
    };
    const auto transformed = [](std::vector<std::uint32_t> prompt, std::uint32_t count, sv::LogitTransform transform) {
        auto request = job(std::move(prompt), count);
        auto spec = std::make_shared<sv::ConstraintSpec>();
        spec->transform = std::move(transform);
        spec->prompt_ids = request.prompt;
        request.constraint = std::move(spec);
        return request;
    };
    const auto run = [&](const sv::GenerationJob& request) {
        const auto before = backend.bound.size();
        const auto ticket = queue.submit(request);
        drain_owner(runtime, queue);
        const auto expected = request.constraint ? sv::CohortOutput::scores :
                              request.sampling.temperature > 0 ? sv::CohortOutput::sampled : sv::CohortOutput::greedy;
        check(backend.bound.size() == before + 1U &&
                  backend.bound.back() == std::vector<std::uint32_t>{31U, static_cast<std::uint32_t>(expected)},
              "finalize the effective consumer after prepare and before binding");
        return ticket;
    };

    // Neutral fields never reach the engine as a constraint (the API omits it); the plain greedy route is untouched.
    const auto plain = job({0, 2}, 5);
    check(drain(run(plain)) == solo(plain), "the unpenalized greedy route changed");

    const auto presence = run(transformed({0, 2}, 5, penalty(1.5, 0.0, 1.0)));
    check(demand == std::vector<bool>{false, true}, "shared score demand must precede owner preparation");
    check(drain(presence) == std::vector<std::uint32_t>{1, 2, 1, 1, 1}, "presence 1.5 did not move greedy off the repeated id");
    const auto verdict = presence->stats().constraint;
    check(verdict && verdict->status == "incomplete" && verdict->reason == "max_output_tokens" &&
          verdict->execution == "serial-host" && verdict->profile_rows == 5U && presence->stats().sampling == "greedy",
          "a transform request omitted its terminal verdict");
    check(drain(run(transformed({0, 2}, 6, penalty(0.0, 0.6, 1.0)))) == std::vector<std::uint32_t>{1, 1, 2, 1, 2, 1},
          "frequency 0.6 did not spread the greedy picks");
    // Repetition counts prompt ids: id 1 in the prompt loses the first pick.
    check(drain(run(transformed({0, 1}, 4, penalty(0.0, 0.0, 2.0)))) == std::vector<std::uint32_t>{2, 1, 1, 1},
          "repetition 2.0 ignored the prompt or the reply");
    sv::LogitTransform biased;
    biased.bias = {{2U, 1.5}};
    check(drain(run(transformed({0, 2}, 3, biased))) == std::vector<std::uint32_t>{2, 2, 2}, "logit_bias was not applied");

    // A stop id selected from the transformed row ends the request with a complete verdict.
    auto stopping = transformed({0, 2}, 5, penalty(1.5, 0.0, 1.0));
    stopping.stop_tokens = {2U};
    const auto stopped = run(stopping);
    const auto stopped_ids = drain(stopped);
    check(!stopped_ids.empty() && stopped_ids.front() == 1U && stopped_ids.size() <= 2U &&
          stopped->stats().constraint && stopped->stats().constraint->status == "complete",
          "a stop id selected under penalties did not end the request");

    // Beside an unpenalized request of the same cohort: each keeps its own tokens.
    const auto beside = job({9, 7}, 6);
    const auto greedy = queue.submit(beside);
    const auto mixed = queue.submit(transformed({0, 2}, 6, penalty(0.0, 0.6, 1.0)));
    drain_owner(runtime, queue);
    check(drain(greedy) == solo(beside) && !greedy->stats().constraint &&
          drain(mixed) == std::vector<std::uint32_t>{1, 1, 2, 1, 2, 1},
          "a penalized request changed with cohort width or leaked into its neighbour");

    // Sampled: a transform without effect draws the tokens of the plain sampled request (same seed, same absolute
    // positions); a penalty moves the draws off the repeated id; the seed reproduces them.
    auto sampled_plain = job({0, 2}, 24);
    sampled_plain.sampling.temperature = 0.5;
    sampled_plain.sampling.seed = 77;
    sampled_plain.sampling.seeded = true;
    const auto reference = drain(run(sampled_plain));
    const auto sampled = [&](sv::LogitTransform transform) {
        auto request = transformed({0, 2}, 24, std::move(transform));
        request.sampling = sampled_plain.sampling;
        return request;
    };
    sv::LogitTransform inert;
    inert.bias = {{0U, 0.0}};
    const auto inert_ticket = run(sampled(inert));
    check(drain(inert_ticket) == reference && inert_ticket->stats().sampling == "sampling-v1",
          "an inert transform changed the sampled tokens or lost the sampling policy");
    const auto penalized = drain(run(sampled(penalty(0.0, 1.0, 1.0))));
    check(std::ranges::count(penalized, 1U) < std::ranges::count(reference, 1U) && penalized != reference &&
          penalized == drain(run(sampled(penalty(0.0, 1.0, 1.0)))),
          "a sampled penalty did not move the draws off the repeated id reproducibly");

    // A row the transform cannot serve fails that request alone.
    sv::LogitTransform outside;
    outside.bias = {{50U, 1.0}};
    const auto refused = run(transformed({0, 2}, 3, outside));
    bool done = false;
    check(refused->wait(std::chrono::milliseconds(0), done, false).empty() && done && !refused->error().empty() &&
          refused->stats().constraint && refused->stats().constraint->status == "failed",
          "a transform outside the vocabulary did not fail its request");
    check(drain(run(plain)) == solo(plain), "a failed transform request damaged the lane");

    // A backend without final logits cannot apply a transform: the capability is off and the request is refused.
    Backend blind;
    sv::GenerationQueue blind_queue;
    sv::CohortSessionHooks blind_hooks;
    blind_hooks.shared_thinking_budget = true;
    sv::CohortSession blind_session(blind_queue, blind, config, std::move(blind_hooks));
    sv::ApiConfig blind_api;
    blind_api.sampling_policy = "sampling-v1";
    blind_session.configure_api(blind_api);
    check(!blind_session.runtime().capabilities().logit_transforms && !blind_api.engine_sampled_transforms,
          "a backend without final logits advertised logit transforms");
    check(!blind_api.engine_thinking_budget && !blind_api.engine_sampled_thinking_budget,
          "a backend without final logits advertised host thinking budgets");
    const auto unserved = blind_queue.submit(transformed({0, 2}, 3, penalty(1.0, 0.0, 1.0)));
    drain_owner(blind_session.runtime(), blind_queue);
    done = false;
    check(unserved->wait(std::chrono::milliseconds(0), done, false).empty() && done &&
          unserved->error().find("selection policy") != std::string::npos,
          "a transform request ran on a backend that cannot apply it");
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

// Every allocation from a finished request's finished hook on fails in turn (N = 0, 1, ...; one-shot): its stats, the
// owner's annotate, the shared completion and the ticket. The request ends exactly once, with its full completion or
// with the failure reserved at admission (HTTP 500, fixed nonempty error), never as a success without its receipt and
// never lost. An injected failure may escape the step only after the request has ended (later step bookkeeping).
void exercise_completion_allocation_failures() {
    for (int n = 0;; ++n) {
        Backend backend;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.prompt_share = 0.0;
        config.context_draft = false;
        sv::CohortSessionHooks hooks;
        unsigned finished_hooks = 0;
        hooks.finished = [&](const sv::GenerationJob&, const sv::CohortResult&) {
            if (finished_hooks++ == 0) cohort_test_fail_after = n;
        };
        hooks.annotate = [](const sv::GenerationJob&, const sv::CohortResult&, sv::GenerationStats& stats) {
            stats.engine_extra.emplace_back("owner_receipt", std::string(48, 'r'));  // an owner receipt that allocates
        };
        sv::CohortSession session(queue, backend, config, hooks);
        const auto ticket = queue.submit(job({3, 4}, 5));
        bool escaped = false;
        try { drain_owner(session.runtime(), queue); } catch (const std::bad_alloc&) { escaped = true; }
        const bool injected = cohort_test_fail_after == -1 && finished_hooks != 0;
        cohort_test_fail_after = -1;
        check(finished_hooks == 1U, "completion allocation failure: the request finished once");
        bool done = false;
        (void)ticket->wait(std::chrono::milliseconds(0), done, false);
        check(done, escaped ? "completion allocation failure: an allocation failure escaped before the request ended"
                            : "completion allocation failure: a finished request's ticket was lost");
        const auto stats = ticket->stats();
        const auto error = ticket->error();
        const bool receipt = std::ranges::any_of(stats.engine_extra, [](const auto& e) { return e.first == "owner_receipt"; });
        check(error.empty() ? receipt && stats.generated_tokens != 0U
                            : error == sv::unavailable_completion_receipt && stats.error_status == 500 &&
                                  stats.finish == "execution_failure",
              "completion allocation failure: a request ended without its receipt or not as the reserved failure");
        if (!injected) break;
        check(n < 10000, "completion allocation failure: the loop did not terminate");
    }
}

// cx-revcache11 #1: every allocation of a request's admission fails in turn (N = 0, 1, ...; one-shot), from the end of
// its reservation (the countdown is armed by its prompt tail) to the decoder's first execution call, while another
// request is live: the request's copy, the owner's prepare, the lane, its reserved completion, its callbacks, the
// admission event and the decoder's queue. The failing request ends exactly once (its full result, or a failure with a
// nonempty error), the owner's per-request state is withdrawn, no exception leaves the owner's step, the live peer
// finishes with its solo ids and a later request is admitted and finishes with its solo ids.
void exercise_admission_allocation_failures() {
    struct ArmingTail final : sv::PromptTail {
        int n;
        explicit ArmingTail(int fail) : n(fail) {}
        bool take(std::vector<std::uint32_t>&, bool) override {
            cohort_test_fired = false;
            cohort_test_fail_after = n;
            return true;
        }
    };
    for (int n = -1;; ++n) {  // n = -1: the reference run, without a fault
        check(n < 10000, "admission allocation failure: the loop did not terminate");
        Backend backend;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.prompt_share = 0.0;
        config.context_draft = false;
        sv::CohortSessionHooks hooks;
        std::vector<std::uint64_t> prepared, withdrawn, annotated;
        prepared.reserve(16);
        withdrawn.reserve(16);
        annotated.reserve(16);
        hooks.prepare = [&](const sv::GenerationJob&, sv::CohortRequest& request) {
            const std::string record(40, 'p');  // an owner's per-request record that allocates
            prepared.push_back(request.id);
        };
        hooks.withdraw = [&](std::uint64_t id) { withdrawn.push_back(id); };
        hooks.annotate = [&](const sv::GenerationJob&, const sv::CohortResult& result, sv::GenerationStats&) {
            annotated.push_back(result.id);
        };
        sv::CohortSession session(queue, backend, config, hooks);
        auto& runtime = session.runtime();
        {   // steady state: the decoder's per-step scratch has served two lanes (execution, not this request's admission)
            const auto w1 = queue.submit(job({1, 2}, 3)), w2 = queue.submit(job({2, 1}, 3));
            drain_owner(runtime, queue);
            check(!drain(w1).empty() && !drain(w2).empty(), "admission allocation failure: warm-up");
        }
        const auto a_job = job({3, 4}, 8);
        const auto a = queue.submit(a_job);
        runtime.step(false);
        runtime.step(false);  // the peer is decoding: its first id is out, the next step starts with a backend call
        check(runtime.live() == 1U, "admission allocation failure: the peer is live");  // (wait() would consume its ids)
        auto b_job = job({5, 6, 9}, 4);
        b_job.on_admitted = [] { const std::string event(40, 'a'); };  // an admission event that allocates
        const auto b_solo = solo(b_job);
        b_job.prompt_tail = std::make_shared<ArmingTail>(n);
        const auto b = queue.submit(b_job);
        backend.disarm = true;
        bool escaped = false;
        try { drain_owner(runtime, queue); } catch (const std::bad_alloc&) { escaped = true; }
        const bool fired = cohort_test_fired;
        cohort_test_fail_after = -1;
        cohort_test_fired = false;
        backend.disarm = false;
        if (escaped) std::cerr << "admission allocation failure at N=" << n << std::endl;
        check(!escaped, "admission allocation failure: an allocation failure left the owner's step");
        bool a_end = false, b_done = false;
        const auto a_ids = a->wait(std::chrono::milliseconds(0), a_end, false);
        const auto b_ids = b->wait(std::chrono::milliseconds(0), b_done, false);
        if (!a_end || !a->error().empty() || a_ids != solo(a_job))
            std::cerr << "admission allocation failure at N=" << n << ": peer done " << a_end << " error '" << a->error()
                      << "' ids " << a_ids.size() << "/" << solo(a_job).size() << " request done " << b_done << " error '"
                      << b->error() << "' finish " << a->stats().finish << std::endl;
        check(a_end && a->error().empty() && a_ids == solo(a_job), "admission allocation failure: the live peer changed or stopped");
        check(b_done, "admission allocation failure: the request was lost");
        const auto b_error = b->error();
        if (b_error.empty()) {
            if (b_ids != b_solo)
                std::cerr << "admission allocation failure at N=" << n << ": ids " << b_ids.size() << "/" << b_solo.size()
                          << " finish " << b->stats().finish << std::endl;
            check(b_ids == b_solo, "admission allocation failure: a request ended as a success without its ids");
        } else {
            check(b_ids.empty(), "admission allocation failure: a failed admission published ids");
        }
        // What the owner's prepare stored is released once the request has ended: withdrawn, or consumed by annotate.
        constexpr std::uint64_t b_id = 4U;  // the warm-up requests are 1 and 2, A is 3, B is 4
        const auto released = [&](std::uint64_t id) {
            return std::ranges::find(withdrawn, id) != withdrawn.end() || std::ranges::find(annotated, id) != annotated.end();
        };
        if (std::ranges::find(prepared, b_id) != prepared.end() && !released(b_id)) {
            std::cerr << "admission allocation failure at N=" << n << ": error '" << b_error << "'\n";
            check(false, "admission allocation failure: the owner's per-request state was not released");
        }
        const auto c_job = job({7, 8}, 3);
        const auto c = queue.submit(c_job);
        drain_owner(runtime, queue);
        check(drain(c) == solo(c_job) && runtime.live() == 0U,
              "admission allocation failure: a later request was not admitted or did not finish");
        if (n >= 0 && !fired) {
            std::cout << "cohort admission allocation loop: " << n << " allocations failed in turn" << std::endl;
            break;
        }
    }
}

// cx-revcache12: every allocation from an arming point fails in turn (N = 0, 1, ...), one-shot and persistent (every
// later allocation of that turn fails too). Two arming points: the release of a finished request's lane (the rest of the
// retirement, the completion drain and the delivery), and the publication of its final id (the publication itself, the
// whole retirement from its start: receipts, committed ids, capture, then release, drain and delivery). The owner's
// annotate reads the lane's receipt by lane index, as the HIP hook does. The request is delivered in the turn that
// released its lane (before any admission can reuse the lane), exactly once, with its own receipt (and its own ids) or a
// named failure; a later request reuses the lane with its own receipt and ids, and no logical lease is left.
void exercise_retirement_drain_allocation_failures() {
    for (const bool at_publish : {false, true})
    for (const bool persistent : {false, true}) {
        for (int n = -1;; ++n) {  // n = -1: the reference run, without a fault
            check(n < 10000, "retirement drain allocation failure: the loop did not terminate");
            Backend backend;
            sv::GenerationQueue queue;
            sv::CohortConfig config;
            config.prompt_share = 0.0;
            config.context_draft = false;
            sv::CohortSessionHooks hooks;
            std::array<unsigned, 8> finished_calls{};
            hooks.finished = [&](const sv::GenerationJob&, const sv::CohortResult& result) {
                if (result.id < finished_calls.size()) ++finished_calls[result.id];
            };
            hooks.annotate = [&](const sv::GenerationJob&, const sv::CohortResult& result, sv::GenerationStats& stats) {
                if (result.lane != UINT32_MAX)
                    stats.engine_extra.emplace_back("lane_receipt", std::to_string(backend.lane_receipt.at(result.lane)));
            };
            sv::CohortSession session(queue, backend, config, hooks);
            auto& runtime = session.runtime();
            {   // steady state: the decoder's per-step scratch has served two lanes
                const auto w1 = queue.submit(job({1, 2}, 3)), w2 = queue.submit(job({2, 1}, 3));
                drain_owner(runtime, queue);
                check(!drain(w1).empty() && !drain(w2).empty(), "retirement drain allocation failure: warm-up");
            }
            const auto receipt_of = [](const std::shared_ptr<sv::GenerationTicket>& ticket) {
                for (const auto& [key, value] : ticket->stats().engine_extra)
                    if (key == "lane_receipt") return value;
                return std::string();
            };
            auto a_job = job({31, 4}, 3);
            std::size_t a_published = 0;
            if (at_publish) {  // arms when the final id reaches the owner's output, before the ticket and the retirement
                a_job.output = std::make_shared<sv::GenerationOutput>();
                a_job.output->consume_tokens = [&a_published, n, max = a_job.max_tokens](std::span<const std::uint32_t> ids) {
                    a_published += ids.size();
                    if (a_published >= max && n >= 0) {
                        cohort_test_fired = false;
                        cohort_test_fail_after = n;
                    }
                    return true;
                };
            }
            const auto a = queue.submit(a_job);
            if (!at_publish) backend.arm_release = n;
            cohort_test_fail_rest = persistent;
            bool escaped = false, released = false;
            for (unsigned turn = 0; turn < 100 && !released; ++turn) {
                const auto before = backend.releases;
                try { runtime.step(false); } catch (const std::bad_alloc&) { escaped = true; }
                released = backend.releases != before;
                if (escaped) break;
            }
            const bool fired = cohort_test_fired;
            cohort_test_fail_after = -1;
            cohort_test_fired = false;
            cohort_test_fail_rest = false;
            backend.arm_release = -1;
            if (escaped)
                std::cerr << "retirement drain allocation failure at N=" << n << " persistent=" << persistent
                          << " at_publish=" << at_publish << std::endl;
            check(!escaped, "retirement drain allocation failure: an allocation failure left the owner's step");
            check(released, "retirement drain allocation failure: the request's lane was not released");
            bool a_done = false;
            const auto a_ids = a->wait(std::chrono::milliseconds(0), a_done, false);
            if (!a_done) std::cerr << "retirement drain allocation failure at N=" << n << " persistent=" << persistent << std::endl;
            check(a_done, "retirement drain allocation failure: a request was not delivered in the turn that released its lane");
            constexpr std::uint64_t a_id = 3U, b_id = 4U;  // the warm-up requests are 1 and 2
            const auto b_job = job({57, 6, 9}, 3);
            const auto b = queue.submit(b_job);
            drain_owner(runtime, queue);
            check(finished_calls[a_id] == 1U && finished_calls[b_id] == 1U,
                  "retirement drain allocation failure: a request did not finish exactly once");
            if (a->error().empty()) {
                if (receipt_of(a) != "31")
                    std::cerr << "retirement drain allocation failure at N=" << n << ": receipt '" << receipt_of(a) << "'" << std::endl;
                check(receipt_of(a) == "31" && a_ids == solo(a_job),
                      "retirement drain allocation failure: a request ended with another request's receipt or ids");
            } else if (!at_publish) {
                check(a->error() == sv::unavailable_completion_receipt && a->stats().error_status == 500,
                      "retirement drain allocation failure: a failed completion was not the reserved failure");
            }  // from the publication on, a failure may also be the publication's own recorded (nonempty) failure
            check(drain(b) == solo(b_job) && receipt_of(b) == "57",
                  "retirement drain allocation failure: the lane's next request lost its own receipt or ids");
            check(runtime.live() == 0U, "retirement drain allocation failure: a logical lease was left");
            if (n >= 0 && !fired) {
                std::cout << "cohort retirement drain allocation loop (" << (at_publish ? "from the final publication" : "from the release")
                          << ", " << (persistent ? "persistent" : "one-shot") << "): " << n << " allocations failed in turn"
                          << std::endl;
                break;
            }
        }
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
    {
        const ex::GraphRouteScope route(ex::GraphRoute::cohort);
        graph.launched();
        check(window.launches == 2U, "shared replay charged to the recording route");
        const ex::GraphCaptureWatch watch;
        const ex::BorrowedRouteCounters borrowed;
        bool restored = false;
        std::thread worker([&] {
            borrowed.run([] {
                ex::GraphRouteCounter segment;
                {
                    const ex::GraphRecording recording;
                    segment.installed(recording);
                }
                segment.launched();
                segment.launched();
            });
            restored = ex::current_graph_route() == ex::GraphRoute::untracked;
        });
        worker.join();
        const auto receipt = sv::route_counters_json(counts, 1U);
        const auto* cohort = receipt.find("graphs")->find("cohort");
        check(restored && watch.captured() && cohort->find("captures")->as_double() == 1.0 &&
              cohort->find("replays")->as_double() == 2.0, "worker graph attribution and scope restoration");
    }
    ex::GraphRouteCounter joined;
    {
        const ex::GraphRouteScope route(ex::GraphRoute::speculative_full_step);
        const ex::GraphRecording recording;
        graph.launched();
        joined.installed(recording);
    }
    joined.launched();
    check(window.launches == 2U && counts.fusion[static_cast<std::size_t>(ex::FusionSite::read_norm)] == 11U,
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
        const auto* graph = routes->find("graphs")->find("decode_full_step");
        const auto launches = graph->find("launches")->as_int();
        check(routes->find("finished_requests")->as_int() == 3 && launches > 1 &&
              graph->find("captures")->as_int() == 1 && graph->find("replays")->as_int() == launches - 1 &&
              routes->find("fusion_sites")->find("lane_conv_add")->as_int() == launches &&
              routes->find("window_declines")->find("unsupported")->as_int() == launches &&
              routes->find("hip_full_step_declines")->find("binding_mismatch")->as_int() == launches &&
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
          admin.find("counters")->find("units")->as_int() > 0 &&
          admin.find("cache") != nullptr &&
          admin.find("cache")->find("capture_failed") != nullptr &&
          admin.find("cache")->find("restore_declined") != nullptr &&
          admin.find("cache")->find("miss_reasons") != nullptr &&
          admin.find("cache")->find("miss_reasons")->find("no_match") != nullptr &&
          admin.find("cache")->find("miss_reasons")->find("restore_declined") != nullptr,
          "invalid scheduler JSON shape or counters");
    check(http("POST", "/admin/sched", R"({"reset_counters":1})").status == 400 &&
          http("PUT", "/admin/sched").status == 405, "scheduler accepted an invalid update");
    const auto reset = sv::parse_json(http("POST", "/admin/sched", R"({"reset_counters":true})").body);
    check(reset.find("epoch")->as_int() == 1 && reset.find("counters")->find("steps")->as_int() == 0,
          "scheduler did not reset at the published boundary");
    const auto metrics = http("GET", "/metrics");
    check(metrics.status == 200 && metrics.body.find("existing_metric 1\n# HELP") != std::string::npos &&
          metrics.body.find("strix_cohort_decode_rows_total 0\n") == std::string::npos &&
          metrics.body.find("# TYPE strix_cohort_decode_rows_total counter") != std::string::npos &&
          metrics.body.find("strix_cohort_cache_capture_failed_total 0\n") != std::string::npos &&
          metrics.body.find("strix_cohort_cache_restore_declined_total 0\n") != std::string::npos &&
          metrics.body.find("strix_cohort_cache_miss_no_match_total 0\n") != std::string::npos &&
          metrics.body.find("strix_cohort_cache_miss_declined_total 0\n") != std::string::npos,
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

void exercise_phase_admission() {
    for (const bool scheduled : {false, true}) {
        for (const auto limit : {0U, 17U, 128U}) {
            Backend backend;
            backend.program = {.enabled = true, .piece_rows = 4U, .prompt_rows = limit};
            sv::GenerationQueue queue;
            sv::CohortConfig config;
            config.forward_prompts = scheduled;
            sv::CohortSession session(queue, backend, config, {});
            sv::ApiConfig api;
            session.configure_api(api);
            const auto expected = scheduled ? (limit == 17U ? 17U : backend.max_positions()) : 0U;
            check(api.deployment.phase_prompt_rows == expected, "phase admission exceeded effective limits");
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
    // Lone-request skip (CohortSessionHooks::arrival_gather_lone_skip): with the front end's open connections bound
    // (serve_session) and none beyond the live and queued requests, the first turn starts at once; a spare connection,
    // the switch STRIX_SERVE_ARRIVAL_GATHER_LONE=0 or no bound count keep the gather. Ids are the solo ids in every arm.
    // Arms: 0 = one open connection (skip), 1 = two open (gather), 2 = one open + switch off (gather), 3 = unbound.
    for (const int arm : {0, 1, 2, 3}) {
        const bool skip = arm == 0;
        set_env("STRIX_SERVE_ARRIVAL_GATHER_LONE", arm == 2 ? "0" : "");
        Backend backend;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.prompt_share = 0.0;
        config.context_draft = false;
        config.prompt_slice = 32;
        sv::CohortSessionHooks hooks;
        hooks.arrival_gather = std::chrono::milliseconds(400);
        sv::CohortSession session(queue, backend, config, hooks);
        set_env("STRIX_SERVE_ARRIVAL_GATHER_LONE", "");
        sv::ApiConfig api;
        session.configure_api(api);
        auto value = sv::Json::object();
        api.capabilities_extra(value);
        check(value.find("arrival_gather_lone_skip")->as_bool() == (arm != 2),
              "capabilities disagree with the lone-request gather switch");
        std::atomic<unsigned> open{arm == 1 ? 2U : 1U};
        if (arm != 3) session.runtime().bind_open_connections([&open] { return open.load(); });
        check(session.runtime().open_connections().has_value() == (arm != 3), "open connection binding not reported");
        const auto a_job = job({11, 12, 13}, 6), b_job = job({21, 22}, 5);
        const auto a = queue.submit(a_job);
        std::shared_ptr<sv::GenerationTicket> b;
        std::thread late([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(skip ? 150 : 20));
            open.store(2U);
            b = queue.submit(b_job);
        });
        const auto start = std::chrono::steady_clock::now();
        session.runtime().step(false);
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const auto first_live = session.runtime().live();
        late.join();
        check(first_live == (skip ? 1U : 2U), skip ? "a lone request waited for the arrival gather"
                                                   : "the gather was skipped although another client could submit");
        if (skip) check(ms < 140.0, "a lone request's first turn waited");
        drain_owner(session.runtime(), queue);
        check(drain(a) == solo(a_job) && drain(b) == solo(b_job), "lone-request gather skip changed a request's ids");
        session.runtime().bind_open_connections({});
        check(!session.runtime().open_connections(), "open connection binding not cleared");
    }
    {   // An owner-control wakeup carries no generation work.
        Backend backend;
        backend.group_prefill = true;
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.prompt_slice = 32;
        config.context_draft = false;
        sv::CohortSessionHooks hooks;
        hooks.arrival_gather = std::chrono::milliseconds(400);
        sv::CohortSession session(queue, backend, config, hooks);
        const auto first = job({11, 12, 13}, 3), second = job({21, 22}, 3);
        const auto a = queue.submit(first);
        std::shared_ptr<sv::GenerationTicket> b;
        std::promise<void> control_seen;
        auto after_control = control_seen.get_future();
        queue.set_idle_control([&] { control_seen.set_value(); });
        queue.wake_control();
        std::thread late([&] {
            after_control.wait_for(std::chrono::seconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            b = queue.submit(second);
        });
        session.runtime().step(false);
        late.join();
        check(backend.group_calls == 1U, "a control-only wake ended the gather before the next request");
        drain_owner(session.runtime(), queue);
        check(drain(a) == solo(first) && drain(b) == solo(second), "control wake changed gathered request ids");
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

void exercise_staged_ticket() {
    sv::GenerationTicket ticket;
    bool done = false;
    const std::array<std::uint32_t, 3> start{1U, 2U, 3U};
    check(ticket.publish_decode(4U, start), "raw ticket accepted");
    check(ticket.wait_admission(std::chrono::milliseconds(0)), "raw ticket wakes admission waiter");
    check(ticket.progress() == sv::GenerationProgress{sv::GenerationPhase::decode, 4U, 0U, 4U},
          "raw IDs and progress published together");
    std::vector<std::uint32_t> expected(start.begin(), start.end());
    for (std::uint32_t id = 4U; id <= 25U; ++id) {
        check(ticket.publish_decode(4U, std::span(&id, 1U)), "slow raw reader accepted");
        expected.push_back(id);
    }
    const std::uint32_t final = 26U;
    ticket.cancel();
    check(!ticket.publish(std::span(&final, 1U)), "raw ticket still reports cancellation");
    expected.push_back(final);
    ticket.finish({});
    check(ticket.wait(std::chrono::milliseconds(0), done) == expected && done,
          "inline, spill and terminal bits preserve order");
}

void exercise_output_callback() {
    Backend backend;
    sv::GenerationQueue queue;
    sv::CohortConfig config;
    config.context_draft = false;
    sv::CohortSession session(queue, backend, config);
    auto request = job({11U, 12U}, 10U);
    const auto expected = solo(request);
    request.output = std::make_shared<sv::GenerationOutput>();
    unsigned calls = 0;
    request.output->consume_tokens = [&](std::span<const std::uint32_t> ids) {
        check(ids.size() == 1U && ids.front() == expected.at(calls), "family callback sees committed IDs");
        return ++calls < 3U;
    };
    const auto ticket = queue.submit(std::move(request));
    drain_owner(session.runtime(), queue);
    check(drain(ticket) == std::vector(expected.begin(), expected.begin() + 3) && calls == 3U,
          "family callback can stop a cohort request");
}

class BenchmarkBackend final : public sv::CohortBackend {
public:
    explicit BenchmarkBackend(std::uint32_t width) : width_(width), first_picks_(width) {}
    std::uint32_t lanes() const override { return width_; }
    std::uint32_t rows_per_forward() const override { return width_; }
    std::uint32_t max_positions() const override { return 8192; }
    bool prefill_emits_first() const override { return true; }
    sv::PrefillGroupCapacity prompt_group_capacity() const override {
        return {.members = width_, .rows = 2U * width_, .reason = "benchmark"};
    }
    void prefill_group(std::span<const sv::CohortPrompt> members) override {
        for (const auto& member : members) prefill(member.lane, member.tokens, member.first);
    }
    std::uint32_t prefill_top(std::uint32_t lane) override { return first_picks_.at(lane); }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> ids, bool) override {
        first_picks_.at(lane) = (5U * ids.back() + 7U) % 251U;
    }
    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> ids,
                std::span<std::uint32_t> top) override {
        check(groups.size() == width_, "benchmark keeps its steady width");
        for (std::size_t k = 0; k < groups.size(); ++k) top[k] = (5U * ids[k] + 7U) % 251U;
    }
    void commit(std::span<const std::uint32_t>) override {}
    void release(std::uint32_t) override {}
private:
    std::uint32_t width_;
    std::vector<std::uint32_t> first_picks_;
};

void exercise_cohort_workload() {
    namespace cb = strix::apps::cohort_bench;
    const auto parse = [](std::vector<std::string> args, cb::CapacityArgs caps) {
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(s.data());
        return cb::parse(static_cast<int>(argv.size()), argv.data(),
                         [](const auto&, const auto&) { return false; }, caps);
    };
    const auto args = parse({"bench", "--workload", "mixed", "--conc", "1,,2", "--max-tokens", "3",
                             "--draft", "off,pinned-lane", "--lanes", "1", "--prefill-rows", "32",
                             "--seed", "0", "--top-k", "5"}, cb::CapacityArgs::lanes);
    const auto requests = cb::requests(args);
    check(args.lanes == 1 && args.prefill_rows == 32 && args.max_concurrency() == 2 &&
          args.drafts == std::vector<std::string>{"off", "pinned-lane"} && requests.size() == 2,
          "packed cohort argument projection");
    const auto digest = [](const auto& ids) {
        std::uint64_t value = 14695981039346656037ULL;
        for (const auto id : ids) value = (value ^ id) * 1099511628211ULL;
        return value;
    };
    check(requests[0].prompt.size() == 177 && requests[0].prompt[160] == 198 &&
          digest(requests[0].prompt) == 0x0dd2e10d480521a8ULL &&
          digest(requests[1].prompt) == 0x002e4212007c6875ULL && cb::longest_prompt(requests) == 203 &&
          requests[1].sampling.top_k == 5 && requests[1].sampling.seed == 0,
          "cohort mixed prompts and sampling");
    for (const auto* option : {"--lanes", "--prefill-rows"}) {
        try { (void)parse({"bench", option, "1"}, cb::CapacityArgs::automatic); }
        catch (const std::invalid_argument& e) {
            check(std::string("unknown argument ") + option == e.what(), "wrong capacity diagnostic");
            continue;
        }
        throw std::runtime_error("automatic capacity accepted a packed-only flag");
    }

    struct Binding {
        BenchmarkBackend backend{1};
        bool draft = true, rounds = false;
        sv::CohortBackend& cohort() { return backend; }
        Binding& drafts() { return *this; }
        void set_drafting(bool value) { draft = value; }
        void set_round_drafts(bool value) { rounds = value; }
    } backend;
    unsigned configurations = 0;
    const cb::ArmPolicy policy{[&] { ++configurations; return sv::CohortConfig{}; }, true};
    const auto result = cb::run_arm(backend, requests, 1, false, args.prior, policy);
    check(!backend.draft && backend.rounds && configurations == 1 && result.tokens == 3 &&
          result.ids.at(0).size() == 3 && result.ids.at(0).front() == (5U * requests[0].prompt.back() + 7U) % 251U,
          "cohort solo reference uses the configured backend");
}

void benchmark_steps() {
    using Clock = std::chrono::steady_clock;
    constexpr unsigned steps = 768;
    for (const std::uint32_t width : {8U, 32U, 64U}) {
        BenchmarkBackend backend(width);
        sv::GenerationQueue queue;
        sv::CohortConfig config;
        config.context_draft = false;
        config.max_draft = 0U;
        config.prompt_slice = 4U * width;
        config.prompt_group.max_members = width;
        config.exact_schedule = true;
        sv::CohortSessionHooks hooks;
        hooks.arrival_gather = std::chrono::microseconds::zero();
        sv::CohortSession session(queue, backend, config, hooks);
        std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
        for (std::uint32_t k = 0; k < width; ++k)
            tickets.push_back(queue.submit(job({101U, k}, steps + 1U)));
        session.runtime().step(false);
        check(session.runtime().live() == width, "benchmark admitted its full width");
        // Grouped prefill publishes the first pick. Drain it before the timed steady decode.
        std::vector<std::uint32_t> previous(width);
        for (std::size_t k = 0; k < tickets.size(); ++k) {
            bool done = false;
            const auto warm = tickets[k]->wait(std::chrono::milliseconds(0), done);
            check(warm.size() == 1U && !done, "benchmark warmup width");
            previous[k] = warm.front();
        }
        Clock::duration owner{};
        std::uint64_t digest = 0;
        for (unsigned step = 0; step < steps; ++step) {
            const auto begin = Clock::now();
            session.runtime().step(false);
            if (step + 1U < steps) owner += Clock::now() - begin;
            for (std::size_t k = 0; k < tickets.size(); ++k) {
                bool done = false;
                const auto ids = tickets[k]->wait(std::chrono::milliseconds(0), done);
                previous[k] = (5U * previous[k] + 7U) % 251U;
                check(ids.size() == 1U && ids.front() == previous[k] && done == (step + 1U == steps),
                      "benchmark ID, ordering and finish parity");
                digest = 1099511628211ULL * digest + ids.front();
            }
        }
        std::cout << "lanes=" << width << " steps=" << steps - 1U << " host_ms_per_step="
                  << std::chrono::duration<double, std::milli>(owner).count() / (steps - 1U)
                  << " digest=" << digest << " pipeline=" << sv::host_pipeline_enabled() << '\n';
    }
}

// STRIX_SERVE_STEP_BUDGET aggregate: host intervals per bucket, inter-turn gap, wait hook only inside a step scope.
// STRIX_SERVE_STEP_BUDGET_GRAPH: one replay of a marked graph is charged mark to mark (the first mark's stage), the
// launch prefix to `graph`, the tail to the last stage; unavailable gaps are not charged; the line gains dev.g.* only
// when a marked replay, an overwrite or an unmarked capture happened.
void exercise_graph_stage_charge() {
    using S = sv::StepStage;
    sv::StepBudget budget(1U);
    check(budget.line().find("dev.g.") == std::string::npos, "graph marks: no dev.g fields without marked replays");
    const std::array stages{S::controller, S::attention, S::moe, S::head};
    const std::array<float, 5> gaps{0.25F, 1.0F, 2.0F, 8.0F, 0.5F};
    auto& device = budget.device();
    sv::charge_graph_replay(device, stages, gaps);
    const auto at = [&](S s) { return device.graph_ms[static_cast<std::size_t>(s)]; };
    check(at(S::graph) == 0.25 && at(S::controller) == 1.0 && at(S::attention) == 2.0 && at(S::moe) == 8.0 &&
          at(S::head) == 0.5 && device.graph_replays == 1U, "graph marks: gaps charged to the opening mark's stage");
    const std::array<float, 5> partial{-1.0F, 1.0F, -1.0F, 8.0F, -1.0F};
    sv::charge_graph_replay(device, stages, partial);
    check(at(S::graph) == 0.25 && at(S::controller) == 2.0 && at(S::attention) == 2.0 && at(S::moe) == 16.0 &&
          at(S::head) == 0.5 && device.graph_replays == 2U, "graph marks: unavailable gaps are skipped");
    const std::array<float, 3> wrong{1.0F, 1.0F, 1.0F};
    sv::charge_graph_replay(device, stages, wrong);
    check(device.graph_replays == 2U, "graph marks: a gap list of the wrong size is refused");
    device.steps = 2U;
    device.graph_overwritten = 1U;
    const auto text = budget.line();
    check(text.find(" dev.g.moe_us=8000.0") != std::string::npos &&
          text.find(" dev.g.graph_us=125.0") != std::string::npos &&
          text.find(" dev.g.replays=2 dev.g.overwritten=1 dev.g.unmarked=0") != std::string::npos,
          "graph marks: per-step dev.g fields");
    check(text.find(" dev.moe_us=0.0") != std::string::npos, "graph marks: the outer stage sums stay separate");
}

void exercise_step_budget() {
    sv::StepBudget budget(3U);
    const auto row = [](std::int64_t t0, std::uint64_t prompt_rows) {
        sv::CohortHostStep s;
        s.turn_start = t0;
        s.step_start = t0 + 100;
        s.admission_end = t0 + 300;
        s.proposal_start = t0 + 300;
        s.proposal_end = t0 + 400;
        s.plan_end = t0 + 450;
        s.verify_start = t0 + 450;
        s.first_submit = t0 + 500;
        s.verify_end = t0 + 2500;
        s.readback_ns = 1500;
        s.decision_end = t0 + 2600;
        s.commit_end = t0 + 2700;
        s.output_start = t0 + 2700;
        s.output_end = t0 + 2900;
        s.step_end = t0 + 2950;
        s.turn_end = t0 + 3000;
        s.prompt_rows = prompt_rows;
        s.rows = 64U;
        s.lanes = 64U;
        return s;
    };
    budget.add(row(1000, 0U));
    budget.add(row(5000, 0U));
    budget.add(row(9000, 0U));  // the third row flushes the window (every = 3)
    check(budget.bucket(false).steps == 0U, "step budget: window cleared after its line");
    budget.add(row(13000, 0U));
    budget.add(row(17000, 8U));
    const auto& d = budget.bucket(false);
    const auto& p = budget.bucket(true);
    using B = sv::StepBudgetBucket;
    check(d.steps == 1U && p.steps == 1U, "step budget: prompt and decode steps in separate buckets");
    check(d.ns[B::inter_turn] == 1000 && p.ns[B::inter_turn] == 1000, "step budget: gap from the previous turn end");
    check(d.ns[B::submit_lead] == 50 && d.ns[B::verify_host] == 2000 && d.ns[B::wait] == 1500 &&
          d.ns[B::output] == 200 && d.ns[B::finish] == 50 && d.ns[B::turn] == 3000, "step budget: host intervals");
    const auto text = budget.line();
    check(text.find("decode.verify_host_us=2.0") != std::string::npos && text.find("prompt.steps=1") != std::string::npos,
          "step budget: line fields");
    budget.idle_turn();
    budget.flush();
    budget.add(row(30000, 0U));
    check(budget.bucket(false).ns[B::inter_turn] == 0, "step budget: an idle turn restarts the gap");
    int idle = 0;
    budget.hooks() = {&idle, [](void* c) { ++*static_cast<int*>(c); }, nullptr};
    { const sv::CohortHostTimingScope::ReplyWait outside; }
    {
        const sv::StepBudget::Scope scope(&budget);
        check(sv::StepBudget::active() == &budget && budget.step_id() == 1U, "step budget: scope names the step");
        { const sv::CohortHostTimingScope::ReplyWait inside; }
    }
    { const sv::CohortHostTimingScope::ReplyWait after; }
    check(idle == 1 && sv::StepBudget::active() == nullptr && sv::StepWaitHook::mark == nullptr,
          "step budget: the wait hook runs only inside a step");
    exercise_graph_stage_charge();
}

// rf_pfcuda2: a forming one-pass burst widens its quiet window with the admitted count; a lone request keeps the base.
static_assert(strix::serve::burst_gather_quiet(std::chrono::microseconds{15000}, 0U, std::chrono::microseconds{300000}).count() == 15000);
static_assert(strix::serve::burst_gather_quiet(std::chrono::microseconds{15000}, 1U, std::chrono::microseconds{300000}).count() == 15000);
static_assert(strix::serve::burst_gather_quiet(std::chrono::microseconds{15000}, 2U, std::chrono::microseconds{300000}).count() == 30000);
static_assert(strix::serve::burst_gather_quiet(std::chrono::microseconds{15000}, 8U, std::chrono::microseconds{300000}).count() == 120000);
static_assert(strix::serve::burst_gather_quiet(std::chrono::microseconds{15000}, 64U, std::chrono::microseconds{300000}).count() == 300000);
static_assert(strix::serve::burst_gather_quiet(std::chrono::microseconds{15000}, 4U, std::chrono::microseconds{10000}).count() == 15000);
static_assert(strix::serve::burst_gather_quiet(std::chrono::microseconds{0}, 4U, std::chrono::microseconds{300000}).count() == 0);

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--bench-host-step") {
            benchmark_steps();
            return 0;
        }
        exercise_cohort_workload();
        exercise_staged_ticket();
        exercise_output_callback();
        exercise_session();
        exercise_startup_owner();
        exercise_wide_session();
        exercise_token_cli();
        exercise_receipt_split();
    exercise_live_requests();
        exercise_sampling();
        exercise_logit_transforms();
        exercise_hooks();
        exercise_idle_and_annotate();
        exercise_completion_allocation_failures();
        exercise_admission_allocation_failures();
        exercise_retirement_drain_allocation_failures();
        {
            strix::serve::GenerationTicket ticket;
            ticket.request_visibility();
            check(ticket.visible_age_ms() < 0, "non-streaming tickets have no visible deadline");
            ticket.track_visibility();
            check(ticket.visible_age_ms() == std::numeric_limits<double>::infinity(),
                  "buffered output waits for a successful delta");
            ticket.visible_delta();
            const auto age = ticket.visible_age_ms();
            check(age >= 0 && age < std::numeric_limits<double>::infinity(), "streaming delta opens deadline");
        }
        exercise_graph_route_accounting();
        exercise_scheduler();
        exercise_group_capabilities();
        exercise_phase_admission();
        exercise_arrival_gather();
        exercise_compatibility();
        exercise_step_budget();
        {
            sv::GenerationJob src = job({10, 11, 12, 13, 14}, 4);
            src.stable_prefix = 3U;
            sv::CohortRequest dst;
            sv::bind_cohort_generation(src, dst);
            check(dst.stable_prefix == 3U && dst.prompt == src.prompt,
                  "bind_cohort_generation did not propagate stable_prefix");
        }
        std::cout << "cohort session: concurrent streams, cancellation, reuse, stop and no-prefix policy PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
