#include "strix/env_flags.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/replica_proxy.hpp"
#include "strix/serve/skeleton_orchestrator.hpp"
#include "strix/token_sampling.hpp"
#include "../src/serve/thinking_loop_guard.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#else
#include <unistd.h>
#include <fcntl.h>
#endif

using namespace strix::serve;
using namespace std::chrono_literals;
namespace {
using Ids = std::vector<std::uint32_t>;
void check(bool ok, const char* msg = "skeleton test failed") {
    if (!ok) { std::cerr << "FAIL: " << msg << "\n"; throw std::runtime_error(msg); }
}
std::string extra_value(const GenerationStats& stats, std::string_view key) {
    const auto it = std::find_if(stats.engine_extra.begin(), stats.engine_extra.end(),
        [key](const auto& field) { return field.first == key; });
    return it == stats.engine_extra.end() ? std::string{} : it->second;
}
struct Bytes final : ApiTokenizer {
    Ids encode(std::string_view s, bool) const override { return {s.begin(), s.end()}; }
    std::string decode(std::span<const std::uint32_t> ids, bool) const override { return {ids.begin(), ids.end()}; }
    std::string token_bytes(std::uint32_t id) const override { return {static_cast<char>(id)}; }
    std::size_t vocab_size() const override { return 256; }
    std::uint32_t find(std::string_view) const override { return '!'; }
};
// Models control-token <think> (254) and </think> (255) stripped when skip_control=true.
struct ControlThinkTokenizer final : ApiTokenizer {
    static constexpr std::uint32_t kOpen = 254;
    static constexpr std::uint32_t kClose = 255;
    Ids encode(std::string_view s, bool) const override { return {s.begin(), s.end()}; }
    std::string decode(std::span<const std::uint32_t> ids, bool skip_control) const override {
        std::string out;
        for (const auto id : ids) {
            if (id == kOpen || id == kClose) {
                if (!skip_control) out += (id == kOpen ? "<think>" : "</think>");
                continue;
            }
            out.push_back(static_cast<char>(id));
        }
        return out;
    }
    std::string token_bytes(std::uint32_t id) const override {
        if (id == kOpen) return "<think>";
        if (id == kClose) return "</think>";
        return {static_cast<char>(id)};
    }
    std::size_t vocab_size() const override { return 256; }
    std::uint32_t find(std::string_view s) const override {
        if (s == "<think>") return kOpen;
        if (s == "</think>") return kClose;
        return UINT32_MAX;
    }
};
void cycle(unsigned k, bool cancel, unsigned cap = 512, unsigned req_max = 1200) {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = req_max;
    request.stop_tokens = {0};
    request.sampling.temperature = 0.7;
    request.sampling.top_p = 0.9;
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 16, "!"};
    runner.planner_max_tokens = cap;
    std::jthread worker([&] { runner.run(request, parent, "test"); });
    auto plan = queue.take(true).value();
    // B2: planner must always run greedy.
    check(plan.job.sampling.temperature == 0.0 && plan.job.sampling.top_p == 1.0, "planner must be greedy");
    // Planner hint must never contain literal <think> / </think> control tags (glm4 encodes them as special tokens).
    const auto plan_prompt_text = tokenizer.decode(plan.job.prompt, false);
    check(plan_prompt_text.find("<think>") == std::string::npos &&
          plan_prompt_text.find("</think>") == std::string::npos,
          "planner hint must not contain think tags");
    // When reasoning_end is set, the hint must not instruct the model to skip reasoning.
    check(plan_prompt_text.find("without reasoning") == std::string::npos,
          "thinking planner hint must not say without reasoning");
    // B11: default planner cap (512) = clamp(max_tokens / 4, 48, 256); explicit overrides apply up to max_tokens / 2.
    const auto expected_cap = (cap == 512U)
        ? std::min(std::clamp<unsigned>(req_max / 4U, 48U, 256U), req_max / 2U)
        : std::min(cap, req_max / 2U);
    check(plan.job.max_tokens == expected_cap, "unexpected planner max_tokens cap");
    std::string outline = "T!";
    std::string body;
    for (unsigned i = 0; i < k; ++i) body += std::to_string(i + 1) + ". topic" + std::to_string(i) + "\n";
    outline += body;
    if (cap == 1) outline += "2. second\n";
    outline.resize(std::min<std::size_t>(outline.size(), plan.job.max_tokens));
    plan.job.on_tokens(tokenizer.encode(outline, false));
    GenerationStats part;
    part.prefill_ms = 2.5;
    part.decode_ms = 1000000;
    part.cached_tokens = 3;
    part.cycles = 4;
    part.proposed = 6;
    part.accepted = 5;
    GenerationStats planner_part = part;
    planner_part.cached_tokens = 0; // Cold planner: children restoring planner prefix must not inflate cached_tokens.
    queue.finish(plan, planner_part);
    const unsigned expected_branches = (k == 1) ? 1U : std::min(k, SkeletonOrchestrator::kDefaultMaxSections);
    std::vector<TakenJob> jobs;
    auto total = outline.size();
    for (unsigned i = 0; i < expected_branches; ++i) {
        auto& job = jobs.emplace_back(queue.take(true).value()).job;
        if (k == 1) check(job.prompt == request.prompt && !job.fork_frontier, "fallback must run raw prompt");
        else {
            const auto n = plan.job.prompt.size();
            check(n > request.prompt.size() && job.fork_frontier == jobs.front().job.fork_frontier, "fork_frontier mismatch");
            // B4: sections always see thought AND full outline.
            const auto outline_bytes = outline.size() - 2;
            check(*job.fork_frontier == n + 2 + outline_bytes, "fork_frontier must include full outline");
            check(job.prompt.at(n) == 'T' && job.prompt.at(n + 1) == '!', "missing thought prefix");
            check(std::equal(outline.begin() + 2, outline.end(), job.prompt.begin() + n + 2), "missing outline in section prefix");
            check(std::equal(plan.job.prompt.begin(), plan.job.prompt.end(), job.prompt.begin()), "missing planner prompt");
            // B5: minimum section budget >= 128.
            check(job.max_tokens >= SkeletonOrchestrator::kMinSectionTokens, "section budget below minimum");
            total += job.max_tokens;
        }
    }
    if (cancel) {
        parent.cancel();
        worker.join();
        for (auto& job : jobs) {
            check(job.ticket->cancelled(), "child must be cancelled");
            queue.finish(job, {});
        }
        check(parent.stats().finish == "cancelled", "parent finish must be cancelled");
        return;
    }
    for (auto i = expected_branches; i > 0; --i) {
        auto& job = jobs[i - 1];
        job.job.on_tokens(Ids{i, 0});
        queue.finish(job, part);
    }
    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    check(done && parent.error().empty(), "parent should finish cleanly");
    if (k == 1) {
        check(ids == Ids{1, 0}, "fallback ids mismatch");
        check(!extra_value(parent.stats(), "skeleton_fallback_reason").empty(), "missing fallback reason");
        check(!extra_value(parent.stats(), "skeleton_planner_ms").empty(), "missing planner_ms on fallback");
    } else {
        check(total == request.max_tokens && ids.size() == expected_branches + 2 && ids[0] == 'T' && ids[1] == '!', "output ids mismatch");
        for (unsigned i = 0; i < expected_branches; ++i) check(ids[2 + i] == i + 1, "branch order mismatch");
        const auto stats = parent.stats();
        // B10: cached_tokens uses planner's own cached_tokens (clamped to prompt_tokens), never children's restored prefix.
        check(stats.prefill_ms == (expected_branches + 1) * 2.5, "prefill_ms mismatch");
        check(stats.cached_tokens == 0, "cold planner must report cached_tokens == 0");
        check(extra_value(stats, "skeleton_branch_cached_tokens") == std::to_string(expected_branches * 3U),
              "cold planner must still report summed branch cached_tokens");
        check(extra_value(stats, "skeleton_planner_cached_tokens").empty(),
              "cold planner must omit zero skeleton_planner_cached_tokens");
        check(stats.cycles == (expected_branches + 1) * 4 && stats.proposed == (expected_branches + 1) * 6 && stats.accepted == (expected_branches + 1) * 5, "spec stats mismatch");
        check(stats.decode_ms > 0 && stats.decode_ms < part.decode_ms, "decode_ms mismatch");
        check(extra_value(stats, "skeleton_branches") == std::to_string(expected_branches), "skeleton_branches mismatch");
        check(!extra_value(stats, "skeleton_planner_ms").empty(), "skeleton_planner_ms missing");
    }
}

void test_budget_reduction_and_fallback() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 320; // After planner spends ~30 tokens, ~290 left -> only 2 sections fit at >=128.
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 8, ""};
    std::jthread worker([&] { runner.run(request, parent, "budget-test"); });
    auto plan = queue.take(true).value();
    const auto plan_prompt_text = tokenizer.decode(plan.job.prompt, false);
    check(plan_prompt_text.find("<think>") == std::string::npos &&
          plan_prompt_text.find("</think>") == std::string::npos,
          "non-thinking planner hint must not contain think tags");
    check(plan_prompt_text.find("without reasoning") != std::string::npos,
          "non-thinking planner hint should discourage reasoning");
    const std::string outline = R"(["Alpha","Beta","Gamma","Delta"])";
    plan.job.on_tokens(tokenizer.encode(outline, false));
    queue.finish(plan, {});
    std::vector<TakenJob> jobs;
    jobs.emplace_back(queue.take(true).value());
    jobs.emplace_back(queue.take(true).value());
    check(!queue.take(false).has_value(), "should reduce to 2 sections for budget");
    for (unsigned i = 0; i < 2; ++i) {
        check(jobs[i].job.max_tokens >= SkeletonOrchestrator::kMinSectionTokens, "reduced section below min budget");
        jobs[i].job.on_tokens(Ids{static_cast<std::uint32_t>(i + 1), 0});
        queue.finish(jobs[i], {});
    }
    worker.join();
    check(parent.error().empty() && extra_value(parent.stats(), "skeleton_branches") == "2", "expected 2 reduced branches");
    check(extra_value(parent.stats(), "skeleton_planned_branches") == "4", "expected skeleton_planned_branches=4");
}

void test_fail_fast_before_planner() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 256; // < 2 * 128 + 1 -> must skip planner immediately
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 8, ""};
    std::jthread worker([&] { runner.run(request, parent, "fail-fast-budget"); });
    auto job = queue.take(true).value();
    check(job.job.prompt == request.prompt && !job.job.fork_frontier, "must fall back directly without planner");
    job.job.on_tokens(Ids{'O', 'K'});
    queue.finish(job, {});
    worker.join();
    check(parent.error().empty() && extra_value(parent.stats(), "skeleton_fallback_reason") == "budget",
          "expected budget fallback reason");
}

void test_section_retry_once() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 512;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    std::jthread worker([&] { runner.run(request, parent, "retry-test"); });
    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["One","Two"])", false));
    queue.finish(plan, {});
    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    // Fail branch 0 once with no emitted tokens -> orchestrator should retry it once.
    queue.finish(b0, {}, "transient failure");
    auto b0_retry = queue.take(true).value();
    b0_retry.job.on_tokens(Ids{'A', 0});
    queue.finish(b0_retry, {});
    b1.job.on_tokens(Ids{'B', 0});
    queue.finish(b1, {});
    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    check(done && parent.error().empty() && ids == Ids{'A', 'B'}, "single retry should succeed");
}

void test_section_retry_exhausted() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 512;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    std::jthread worker([&] { runner.run(request, parent, "retry-fail"); });
    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["One","Two"])", false));
    queue.finish(plan, {});
    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    queue.finish(b0, {}, "first failure");
    auto b0_retry = queue.take(true).value();
    queue.finish(b0_retry, {}, "second failure");
    worker.join();
    queue.finish(b1, {});
    check(parent.error() == "second failure", "second failure should fail parent");
}

void test_section_empty_retry_once() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 512;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    std::jthread worker([&] { runner.run(request, parent, "empty-retry-test"); });
    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["One","Two"])", false));
    queue.finish(plan, {});
    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    // Simulate immediate EOS on branch 0 -> 0 tokens after stop stripping.
    b0.job.on_tokens(Ids{0});
    queue.finish(b0, {});
    auto b0_retry = queue.take(true).value();
    check(!b0_retry.job.fork_frontier, "empty retry must run without sibling fork_frontier");
    const auto seed = tokenizer.encode("\n## One\n", false);
    check(b0_retry.job.prompt.size() == b0.job.prompt.size() + seed.size() &&
          std::equal(seed.begin(), seed.end(), b0_retry.job.prompt.end() - seed.size()),
          "empty retry prompt must end with heading seed");
    check(b0_retry.job.max_tokens + seed.size() == b0.job.max_tokens,
          "empty retry must subtract heading seed from max_tokens");
    b0_retry.job.on_tokens(Ids{'A', 0});
    queue.finish(b0_retry, {});
    b1.job.on_tokens(Ids{'B', 0});
    queue.finish(b1, {});
    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    auto expected = seed;
    expected.push_back('A');
    expected.push_back('B');
    check(done && parent.error().empty() && ids == expected, "single empty retry should emit seeded heading before body");
}

void test_section_empty_retry_exhausted() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 512;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    std::jthread worker([&] { runner.run(request, parent, "empty-retry-exhausted"); });
    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["One","Two"])", false));
    queue.finish(plan, {});
    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    queue.finish(b0, {});
    auto b0_retry = queue.take(true).value();
    check(!b0_retry.job.fork_frontier, "empty retry must clear fork_frontier");
    const auto seed = tokenizer.encode("\n## One\n", false);
    check(b0_retry.job.prompt.size() == b0.job.prompt.size() + seed.size() &&
          std::equal(seed.begin(), seed.end(), b0_retry.job.prompt.end() - seed.size()),
          "exhausted empty retry prompt must end with heading seed");
    queue.finish(b0_retry, {});
    b1.job.on_tokens(Ids{'B', 0});
    queue.finish(b1, {});
    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    check(done && parent.error().empty() && ids == Ids{'B'}, "exhausted empty retry must not emit orphan heading");
    check(!queue.take(false).has_value(), "empty retry must run at most once");
}

void test_section_empty_retry_draining() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 512;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    std::jthread worker([&] { runner.run(request, parent, "empty-retry-drain"); });
    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["One","Two"])", false));
    queue.finish(plan, {});
    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    queue.begin_drain();
    // Optional empty retry must not abort the already-accepted request during drain.
    b0.job.on_tokens(Ids{0});
    queue.finish(b0, {});
    b1.job.on_tokens(Ids{'B', 0});
    queue.finish(b1, {});
    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    check(done && parent.error().empty() && ids == Ids{'B'}, "draining empty retry must close empty without aborting parent");
}

void test_section_empty_retry_error() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 512;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    std::jthread worker([&] { runner.run(request, parent, "empty-retry-error"); });
    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["One","Two"])", false));
    queue.finish(plan, {});
    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    b0.job.on_tokens(Ids{0});
    queue.finish(b0, {});
    auto b0_retry = queue.take(true).value();
    check(!b0_retry.job.fork_frontier, "empty retry must run without sibling fork_frontier");
    const auto seed = tokenizer.encode("\n## One\n", false);
    check(b0_retry.job.prompt.size() == b0.job.prompt.size() + seed.size() &&
          std::equal(seed.begin(), seed.end(), b0_retry.job.prompt.end() - seed.size()),
          "errored empty retry prompt must end with heading seed");
    queue.finish(b0_retry, {}, "retry backend error");
    b1.job.on_tokens(Ids{'B', 0});
    queue.finish(b1, {});
    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    check(done && parent.error().empty() && ids == Ids{'B'}, "errored empty retry must not emit orphan heading");
}

void test_overload_status() {
    GenerationQueue queue;
    queue.begin_drain();
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 512;
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    runner.run(request, parent, "drain-test");
    check(parent.stats().error_status == 503, "draining queue must return 503");

    GenerationQueue full(1);
    check(full.submit(request) != nullptr, "fill bounded queue");
    GenerationTicket parent2;
    SkeletonOrchestrator runner2{full, tokenizer, 4096, 4, ""};
    runner2.run(request, parent2, "full-test");
    check(parent2.stats().error_status == 429, "full queue must return 429");
    full.shutdown();
}

void test_control_token_think_stripped_when_reasoning_end_empty() {
    GenerationQueue queue;
    ControlThinkTokenizer tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 512;
    request.stop_tokens = {0};
    // Empty reasoning_end: control <think>/</think> must still be seen by parse_outline().
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    std::jthread worker([&] { runner.run(request, parent, "ctrl-think"); });
    auto plan = queue.take(true).value();
    Ids ids{ControlThinkTokenizer::kOpen};
    const std::string thought = "Draft with [bad] {noise}!";
    ids.insert(ids.end(), thought.begin(), thought.end());
    ids.push_back(ControlThinkTokenizer::kClose);
    const std::string json = R"(["Alpha","Beta"])";
    ids.insert(ids.end(), json.begin(), json.end());
    plan.job.on_tokens(ids);
    queue.finish(plan, {});
    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    b0.job.on_tokens(Ids{'A', 0});
    b1.job.on_tokens(Ids{'B', 0});
    queue.finish(b0, {});
    queue.finish(b1, {});
    worker.join();
    check(parent.error().empty() && extra_value(parent.stats(), "skeleton_branches") == "2",
          "control-token <think>...</think> should be stripped when reasoning_end is empty");
}

void test_mode_hint_and_planner_declined() {
    auto run_hint = [](SkeletonMode mode, std::string_view planner_output, std::string_view expected_reason) {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 512;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
        runner.mode = mode;
        std::jthread worker([&] { runner.run(request, parent, "mode-test"); });
        auto plan = queue.take(true).value();
        const auto hint = tokenizer.decode(plan.job.prompt, false);
        const bool has_decline_clause = hint.find(", or [] for a sequential task") != std::string::npos;
        if (mode == SkeletonMode::on)
            check(!has_decline_clause, "skeleton:on planner hint must omit [] decline clause");
        else
            check(has_decline_clause, "skeleton:auto planner hint must keep [] decline clause");
        plan.job.on_tokens(tokenizer.encode(planner_output, false));
        queue.finish(plan, {});
        auto fallback = queue.take(true).value();
        check(fallback.job.prompt == request.prompt && !fallback.job.fork_frontier, "fallback must run raw prompt");
        fallback.job.on_tokens(Ids{'O', 'K'});
        queue.finish(fallback, {});
        worker.join();
        check(parent.error().empty() && extra_value(parent.stats(), "skeleton_fallback_reason") == expected_reason,
              "unexpected fallback reason");
    };
    run_hint(SkeletonMode::on, "```json\n[]\n```", "planner_declined");
    run_hint(SkeletonMode::automatic, "```json\n[]\n```", "planner_declined");
    run_hint(SkeletonMode::automatic, R"({"mode":"sequential"})", "planner_declined");
    run_hint(SkeletonMode::on, "[bad", "planner_parse_failed");
}

void test_refill_and_order_with_slots_below_sections() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 2048;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 2, ""};
    check(runner.max_sections == 0, "default max_sections must be 0 (auto)");
    runner.max_sections = 6;
    std::jthread worker([&] { runner.run(request, parent, "refill-order"); });

    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["S1","S2","S3","S4","S5","S6"])", false));
    queue.finish(plan, {});

    // Initial wave must launch at most slots=2 tickets.
    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    check(!queue.take(false).has_value(), "initial wave must not exceed slots=2");

    // Finish branch 1 before branch 0 (out-of-order completion).
    b1.job.on_tokens(Ids{'B', 0});
    queue.finish(b1, {});
    // Freed slot must immediately refill with branch 2 (still <= 2 in flight).
    auto b2 = queue.take(true).value();
    check(!queue.take(false).has_value(), "refill after b1 must not exceed slots=2");

    // Finish branch 2, refill with branch 3.
    b2.job.on_tokens(Ids{'C', 0});
    queue.finish(b2, {});
    auto b3 = queue.take(true).value();
    check(!queue.take(false).has_value(), "refill after b2 must not exceed slots=2");

    // Finish branch 0, refill with branch 4.
    b0.job.on_tokens(Ids{'A', 0});
    queue.finish(b0, {});
    auto b4 = queue.take(true).value();
    check(!queue.take(false).has_value(), "refill after b0 must not exceed slots=2");

    // Finish branch 4, refill with branch 5.
    b4.job.on_tokens(Ids{'E', 0});
    queue.finish(b4, {});
    auto b5 = queue.take(true).value();
    check(!queue.take(false).has_value(), "refill after b4 must not exceed slots=2");

    // Finish branch 5 then branch 3.
    b5.job.on_tokens(Ids{'F', 0});
    queue.finish(b5, {});
    b3.job.on_tokens(Ids{'D', 0});
    queue.finish(b3, {});

    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    check(done && parent.error().empty(), "refill run should finish cleanly");
    check(ids == Ids{'A', 'B', 'C', 'D', 'E', 'F'}, "refill output order must stay strictly preserved");
    check(extra_value(parent.stats(), "skeleton_branches") == "6", "expected 6 refilled branches");
}

void test_refill_cancel_cleans_active_tickets() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 2048;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 2, ""};
    runner.max_sections = 6;
    std::jthread worker([&] { runner.run(request, parent, "refill-cancel"); });

    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["S1","S2","S3","S4","S5","S6"])", false));
    queue.finish(plan, {});

    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    check(!queue.take(false).has_value(), "initial wave must not exceed slots=2");

    // Finish b0 so b2 is refilled into the freed slot, leaving b1 and b2 active.
    b0.job.on_tokens(Ids{'A', 0});
    queue.finish(b0, {});
    auto b2 = queue.take(true).value();
    check(!queue.take(false).has_value(), "refill must keep at most slots=2 active");

    parent.cancel();
    worker.join();
    check(b1.ticket->cancelled() && b2.ticket->cancelled(), "active refill tickets must be cancelled");
    queue.finish(b1, {});
    queue.finish(b2, {});
    check(!queue.take(false).has_value(), "cancelled refill must not submit pending sections");
    check(parent.stats().finish == "cancelled", "parent finish must be cancelled");
}

void test_explicit_max_sections_8_with_slots_2() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 2048;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 2, ""};
    runner.max_sections = 8; // Explicit 8 must work even when slots=2.
    std::jthread worker([&] { runner.run(request, parent, "refill-8"); });

    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["1","2","3","4","5","6","7","8"])", false));
    queue.finish(plan, {});

    std::vector<TakenJob> active;
    active.emplace_back(queue.take(true).value());
    active.emplace_back(queue.take(true).value());
    check(!queue.take(false).has_value(), "initial wave must not exceed slots=2");
    for (unsigned idx = 0; idx < 8; ++idx) {
        auto job = std::move(active.front());
        active.erase(active.begin());
        job.job.on_tokens(Ids{static_cast<std::uint32_t>('1' + idx), 0});
        queue.finish(job, {});
        if (idx < 6) {
            active.emplace_back(queue.take(true).value());
            check(!queue.take(false).has_value(), "refill must not exceed slots=2");
        }
    }
    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    check(done && parent.error().empty(), "explicit max_sections=8 run should succeed");
    check(ids == Ids{'1', '2', '3', '4', '5', '6', '7', '8'}, "explicit max_sections=8 order mismatch");
    check(extra_value(parent.stats(), "skeleton_branches") == "8", "expected 8 branches");
}

void test_refill_queue_full_retries() {
    GenerationQueue queue(2);
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 1024;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 2, ""};
    runner.max_sections = 3;
    std::jthread worker([&] { runner.run(request, parent, "refill-retry"); });

    auto plan = queue.take(true).value();
    plan.job.on_tokens(tokenizer.encode(R"(["A","B","C"])", false));
    queue.finish(plan, {});

    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    // Fill both queue slots with unrelated jobs before finishing b0 so refill gets nullptr once.
    GenerationJob filler;
    filler.prompt = {'X'};
    filler.max_tokens = 8;
    auto f0 = queue.submit(filler);
    auto f1 = queue.submit(filler);
    check(f0 && f1, "fill bounded queue");

    b0.job.on_tokens(Ids{'A', 0});
    queue.finish(b0, {});
    std::this_thread::sleep_for(25ms);
    // Drain the fillers so the orchestrator's pending section C can refill cleanly.
    auto tf0 = queue.take(true).value();
    auto tf1 = queue.take(true).value();
    queue.finish(tf0, {});
    queue.finish(tf1, {});

    auto b2 = queue.take(true).value();
    b2.job.on_tokens(Ids{'C', 0});
    queue.finish(b2, {});
    b1.job.on_tokens(Ids{'B', 0});
    queue.finish(b1, {});

    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    check(done && parent.error().empty(), "queue-full refill should retry and succeed");
    check(ids == Ids{'A', 'B', 'C'}, "queue-full refill order mismatch");
}

void test_plan_v2_seq_early_cancel_fallback() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 1024;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    runner.mode = SkeletonMode::automatic;
    runner.plan_v2 = true;
    std::jthread worker([&] { runner.run(request, parent, "v2-seq"); });

    auto plan = queue.take(true).value();
    const auto hint = tokenizer.decode(plan.job.prompt, false);
    check(hint.find("Do not answer yet.") != std::string::npos, "v2 planner must use v2 prompt");
    check(hint.find("SEQ ") != std::string::npos, "v2 auto mode must allow SEQ");
    // Stream SEQ early; orchestrator must cancel planner ticket before queue.finish().
    plan.job.on_tokens(tokenizer.encode("SEQ\n", false));
    bool cancelled = false;
    for (int i = 0; i < 200; ++i) {
        if (plan.ticket->cancelled()) { cancelled = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    check(cancelled, "v2 SEQ must cancel planner ticket early");
    queue.finish(plan, {});

    auto fallback = queue.take(true).value();
    check(fallback.job.prompt == request.prompt && !fallback.job.fork_frontier, "v2 SEQ fallback must run raw prompt");
    fallback.job.on_tokens(Ids{'O', 'K', 0});
    queue.finish(fallback, {});
    worker.join();
    check(parent.error().empty(), "v2 SEQ fallback must succeed");
    check(extra_value(parent.stats(), "skeleton_fallback_reason") == "planner_declined",
          "v2 SEQ fallback reason must be planner_declined");
}

void test_plan_v2_list_weighted_and_exact_opening() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 1200;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    runner.mode = SkeletonMode::on;
    runner.plan_v2 = true;
    std::jthread worker([&] { runner.run(request, parent, "v2-list"); });

    auto plan = queue.take(true).value();
    const std::string list_plan =
        "LIST\n"
        "=Use metric units.\n"
        "1|### First item\n"
        "4|### Second item\n"
        "END\n";
    plan.job.on_tokens(tokenizer.encode(list_plan, false));
    bool cancelled = false;
    for (int i = 0; i < 200; ++i) {
        if (plan.ticket->cancelled()) { cancelled = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    check(cancelled, "v2 LIST must cancel planner ticket on END");
    queue.finish(plan, {});

    auto b0 = queue.take(true).value();
    auto b1 = queue.take(true).value();
    check(b1.job.max_tokens > b0.job.max_tokens * 2U, "v2 LIST must apply weighted budgets (4x vs 1x)");
    // Trigger empty retry on b0 -> seed must be exact opening ("### First item"), NO hardcoded "## ".
    b0.job.on_tokens(Ids{0});
    queue.finish(b0, {});
    auto b0_retry = queue.take(true).value();
    const auto exact_seed = tokenizer.encode("\n### First item\n", false);
    const auto retry_prompt_str = tokenizer.decode(b0_retry.job.prompt, false);
    check(retry_prompt_str.ends_with("\n### First item\n"), "v2 LIST empty retry must use exact opening");
    check(retry_prompt_str.find("## ###") == std::string::npos, "v2 LIST empty retry must not prepend '## '");

    b0_retry.job.on_tokens(tokenizer.encode("Body1", false));
    queue.finish(b0_retry, {});
    b1.job.on_tokens(tokenizer.encode("Body2", false));
    queue.finish(b1, {});
    worker.join();

    bool done = false;
    auto ids = parent.wait(1ms, done);
    const auto out = tokenizer.decode(ids, true);
    check(done && parent.error().empty(), "v2 LIST should succeed");
    check(out == "\n### First item\nBody1Body2", "v2 LIST output mismatch");
    check(extra_value(parent.stats(), "skeleton_plan_class") == "sections",
          "v2 LIST must record skeleton_plan_class=sections");
    check(extra_value(parent.stats(), "skeleton_branches") == "2", "expected 2 v2 LIST branches");
}

void test_plan_v2_code_html_stitch_and_retry() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'H'};
    request.max_tokens = 1200;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    runner.mode = SkeletonMode::on;
    runner.plan_v2 = true;
    std::jthread worker([&] { runner.run(request, parent, "v2-code"); });

    auto plan = queue.take(true).value();
    const std::string code_plan =
        "CODE\n"
        "=Keep it minimal.\n"
        "@@FILE index.html\n"
        "<!DOCTYPE html>\n"
        "<html><head><style>\n"
        "@@UNIT css|1|Basic body styles\n"
        "</style></head><body>\n"
        "@@UNIT js|2|Render greeting\n"
        "</body></html>\n"
        "END\n";
    plan.job.on_tokens(tokenizer.encode(code_plan, false));
    bool cancelled = false;
    for (int i = 0; i < 200; ++i) {
        if (plan.ticket->cancelled()) { cancelled = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    check(cancelled, "v2 CODE must cancel planner ticket on END");
    queue.finish(plan, {});

    // LPT dispatch order for CODE: js (size=2) is dispatched BEFORE css (size=1).
    auto u_js = queue.take(true).value();
    auto u_css = queue.take(true).value();
    check(u_js.job.max_tokens > u_css.job.max_tokens, "v2 CODE must apply weighted budgets and dispatch largest first");
    const auto u_js_prompt = tokenizer.decode(u_js.job.prompt, false);
    const auto u_css_prompt = tokenizer.decode(u_css.job.prompt, false);
    check(u_js_prompt.find("Implement ONLY unit js") != std::string::npos, "largest unit js must be dispatched first");
    check(u_css_prompt.find("Implement ONLY unit css") != std::string::npos, "smaller unit css must be dispatched second");
    check(u_css_prompt.ends_with("Output only the complete code for this unit, starting immediately with no preamble and no reasoning.\n```\n"),
          "v2 CODE branch prompt must end with seeded opening fence");
    check(u_js_prompt.ends_with("\n```\n"), "v2 CODE branch js prompt must end with seeded opening fence");
    // Return invalid code unit (leftover @@UNIT) for css -> must retry once WITHOUT "## " heading seed,
    // with a non-identical corrective reminder BEFORE the seeded opening fence.
    u_css.job.on_tokens(tokenizer.encode("@@UNIT bad\n```", false));
    queue.finish(u_css, {});
    auto u_css_retry = queue.take(true).value();
    check(!u_css_retry.job.fork_frontier, "v2 CODE retry must clear fork_frontier");
    const auto u_css_retry_prompt = tokenizer.decode(u_css_retry.job.prompt, false);
    check(u_css_retry.job.prompt != u_css.job.prompt, "v2 CODE retry prompt must differ from first attempt");
    check(u_css_retry_prompt.find("\n## ") == std::string::npos, "v2 CODE retry must not add '## ' heading seed");
    check(u_css_retry_prompt.find("Previous attempt was invalid.") != std::string::npos,
          "v2 CODE retry prompt must include corrective reminder");
    check(u_css_retry_prompt.ends_with("@@UNIT/@@FILE markers.\n```\n"),
          "v2 CODE retry prompt must place corrective reminder right before seeded opening fence");
    std::this_thread::sleep_for(15ms);
    u_css_retry.job.on_tokens(tokenizer.encode("body { margin: 0; }\n```", false));
    queue.finish(u_css_retry, {});

    u_js.job.on_tokens(tokenizer.encode("<script>console.log('hi');</script>\n```", false));
    queue.finish(u_js, {});
    worker.join();

    bool done = false;
    auto ids = parent.wait(1ms, done);
    const auto out = tokenizer.decode(ids, true);
    check(done && parent.error().empty(), "v2 CODE should succeed");
    check(out.find("<!DOCTYPE html>") != std::string::npos, "v2 CODE output missing DOCTYPE");
    check(out.find("</html>") != std::string::npos, "v2 CODE output missing </html>");
    check(out.find("body { margin: 0; }") != std::string::npos, "v2 CODE output missing css unit");
    check(out.find("<script>console.log('hi');</script>") != std::string::npos, "v2 CODE output missing js unit");
    check(out.find("@@UNIT") == std::string::npos && out.find("@@FILE") == std::string::npos,
          "v2 CODE output must not contain @@UNIT/@@FILE markers");
    check(out.find("## ") == std::string::npos, "v2 CODE output must not contain '## ' heading seeds");
    check(out.find("```") == std::string::npos, "v2 CODE output must strip code fences");
    check(parent.stats().decode_ms >= 10.0, "v2 CODE decode_ms must reflect branch execution loop, not emit time");
    check(extra_value(parent.stats(), "skeleton_plan_class") == "contract",
          "v2 CODE must record skeleton_plan_class=contract");
    check(extra_value(parent.stats(), "skeleton_branches") == "2", "expected 2 v2 CODE branches");
}

void test_plan_v2_code_unclosed_trailing_and_length() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'C'};
    request.max_tokens = 1200;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
    runner.mode = SkeletonMode::on;
    runner.plan_v2 = true;
    std::jthread worker([&] { runner.run(request, parent, "v2-code-edge"); });

    auto plan = queue.take(true).value();
    const std::string code_plan =
        "CODE\n"
        "@@FILE app.js\n"
        "@@UNIT a|1|Helper A\n"
        "@@UNIT b|1|Helper B\n"
        "@@UNIT c|1|Helper C\n"
        "END\n";
    plan.job.on_tokens(tokenizer.encode(code_plan, false));
    bool cancelled = false;
    for (int i = 0; i < 200; ++i) {
        if (plan.ticket->cancelled()) { cancelled = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    check(cancelled, "v2 CODE edge must cancel planner ticket on END");
    queue.finish(plan, {});

    auto u0 = queue.take(true).value();
    auto u1 = queue.take(true).value();
    auto u2 = queue.take(true).value();
    // (a) valid code ending cleanly without a closing fence (finish == "stop").
    u0.job.on_tokens(tokenizer.encode("function a() { return 1; }\n", false));
    GenerationStats stop_stats;
    stop_stats.finish = "stop";
    queue.finish(u0, stop_stats);
    // (b) valid code + closing fence + trailing prose sentence (finish == "stop").
    u1.job.on_tokens(tokenizer.encode("function b() { return 2; }\n```\nHope this helps!\n", false));
    queue.finish(u1, stop_stats);
    // (c) budget-truncated partial code (finish == "length") must be kept without retry.
    u2.job.on_tokens(tokenizer.encode("function c() {\n  const x = ", false));
    GenerationStats len_stats;
    len_stats.finish = "length";
    queue.finish(u2, len_stats);

    // None of the three should trigger a retry.
    check(!queue.take(false).has_value(), "clean/trailing/length CODE units must not retry");
    worker.join();

    bool done = false;
    auto ids = parent.wait(1ms, done);
    const auto out = tokenizer.decode(ids, true);
    check(done && parent.error().empty(), "v2 CODE edge cases should succeed");
    check(out.find("function a() { return 1; }") != std::string::npos, "missing unit a without closing fence");
    check(out.find("function b() { return 2; }") != std::string::npos, "missing unit b before trailing prose");
    check(out.find("Hope this helps!") == std::string::npos, "trailing prose after closing fence must be dropped");
    check(out.find("function c() {") != std::string::npos, "length-truncated partial unit c must be kept");
    check(out.find("```") == std::string::npos, "no fence markers should remain in stitched CODE output");
}

struct DummyHistory final : strix::SamplingHistory {
    std::shared_ptr<strix::SamplingHistory> fresh(unsigned) const override {
        return std::make_shared<DummyHistory>();
    }
    void commit(std::uint32_t) noexcept override {}
    strix::LogitPatch patch() const noexcept override { return {}; }
    std::unique_ptr<strix::SamplingHistory> preview() const override {
        return std::make_unique<DummyHistory>();
    }
};

void test_plan_v2_code_no_thinking_leak_and_headroom() {
    GenerationQueue queue;
    ControlThinkTokenizer tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'P', ControlThinkTokenizer::kOpen};
    request.max_tokens = 4096;
    request.stop_tokens = {0};
    request.sampling.history = std::make_shared<DummyHistory>();
    SkeletonOrchestrator runner{queue, tokenizer, 16384, 4, "</think>"};
    runner.mode = SkeletonMode::on;
    runner.plan_v2 = true;
    std::jthread worker([&] { runner.run(request, parent, "v2-code-think"); });

    auto plan = queue.take(true).value();
    Ids plan_ids = tokenizer.encode("plan thought", false);
    plan_ids.push_back(ControlThinkTokenizer::kClose);
    const auto plan_body = tokenizer.encode(
        "CODE\n"
        "@@FILE pagoda.html\n"
        "<html><script>\n"
        "@@UNIT boot|1|Boot routine\n"
        "@@UNIT draw|2|Draw routine\n"
        "@@UNIT audio|1|Audio routine\n"
        "END\n", false);
    plan_ids.insert(plan_ids.end(), plan_body.begin(), plan_body.end());
    plan.job.on_tokens(plan_ids);
    bool cancelled = false;
    for (int i = 0; i < 200; ++i) {
        if (plan.ticket->cancelled()) { cancelled = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    check(cancelled, "v2 CODE think test must cancel planner on END");
    queue.finish(plan, {});

    // LPT dispatch order for CODE: draw (size=2) first, then boot (size=1), then audio (size=1).
    auto u1 = queue.take(true).value();
    auto u0 = queue.take(true).value();
    auto u2 = queue.take(true).value();
    check(tokenizer.decode(u1.job.prompt, false).find("Implement ONLY unit draw") != std::string::npos &&
          tokenizer.decode(u0.job.prompt, false).find("Implement ONLY unit boot") != std::string::npos &&
          tokenizer.decode(u2.job.prompt, false).find("Implement ONLY unit audio") != std::string::npos,
          "v2 CODE LPT order should dispatch draw(2), boot(1), audio(1)");
    // 1. CODE workers must clear sampling.history, inject reasoning_end token before fence, and forbid deliberation.
    check(!u0.job.sampling.history && !u1.job.sampling.history && !u2.job.sampling.history,
          "v2 CODE workers must run with sampling.history cleared");
    const auto u0_prompt = tokenizer.decode(u0.job.prompt, false);
    check(u0_prompt.find("Do not deliberate") != std::string::npos,
          "v2 CODE worker prompt must explicitly forbid deliberation");
    check(u0_prompt.ends_with("</think>\n```\n"),
          "v2 CODE worker prompt must inject reasoning_end token before seeded fence");
    // 2. Per-branch max_tokens headroom: weighted 1:2:1 out of ~3950 budget -> base u0 ~864, boosted u0 ~1728 > 1400,
    //    u1 > u0, and all bounded by remaining budget.
    check(u0.job.max_tokens > 1400U, "v2 CODE worker should get 2x budget headroom");
    check(u1.job.max_tokens > u0.job.max_tokens, "v2 CODE headroom must preserve weighted ordering");
    check(u1.job.max_tokens <= request.max_tokens - plan_ids.size(), "v2 CODE worker budget must stay <= remaining budget");

    GenerationStats stop_stats;
    stop_stats.finish = "stop";
    // 3a. Control-token <think>...</think> followed by fenced code: skip_control=true must NOT leak thinking prose!
    Ids u0_ids;
    u0_ids.push_back(ControlThinkTokenizer::kOpen);
    const auto leak_prose = tokenizer.encode("Wait - let me re-plan boot.", false);
    u0_ids.insert(u0_ids.end(), leak_prose.begin(), leak_prose.end());
    u0_ids.push_back(ControlThinkTokenizer::kClose);
    const auto u0_code = tokenizer.encode("\n```js\nfunction boot() { return 1; }\n```\n", false);
    u0_ids.insert(u0_ids.end(), u0_code.begin(), u0_code.end());
    u0.job.on_tokens(u0_ids);
    queue.finish(u0, stop_stats);

    // 3b. Prose preamble before opening ```js fence: must drop preamble and keep code inside ```js ... ```!
    u1.job.on_tokens(tokenizer.encode(
        "Wait - the user asked for the whole file, let me write draw.\n"
        "```js\nfunction draw() { return 2; }\n```\nDone!\n", false));
    queue.finish(u1, stop_stats);

    // 3c. Unclosed control-token <think> with finish="length": must NOT keep as partial code; must retry!
    Ids u2_bad;
    u2_bad.push_back(ControlThinkTokenizer::kOpen);
    const auto u2_think = tokenizer.encode("Wait - still thinking about audio...", false);
    u2_bad.insert(u2_bad.end(), u2_think.begin(), u2_think.end());
    u2.job.on_tokens(u2_bad);
    GenerationStats len_stats;
    len_stats.finish = "length";
    queue.finish(u2, len_stats);

    auto u2_retry = queue.take(true).value();
    check(!u2_retry.job.sampling.history, "v2 CODE retry must also keep sampling.history cleared");
    const auto u2_retry_prompt = tokenizer.decode(u2_retry.job.prompt, false);
    check(u2_retry.job.prompt != u2.job.prompt, "v2 CODE thinking retry prompt must differ from initial attempt");
    check(u2_retry_prompt.find("Previous attempt was invalid.") != std::string::npos &&
          u2_retry_prompt.ends_with("@@UNIT/@@FILE markers.\n</think>\n```\n"),
          "v2 CODE thinking retry must insert corrective reminder before </think> + opening fence");
    u2_retry.job.on_tokens(tokenizer.encode("function audio() { return 3; }\n```", false));
    queue.finish(u2_retry, stop_stats);

    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    const auto out = tokenizer.decode(ids, true);
    check(done && parent.error().empty(), "v2 CODE think test should succeed");
    check(out.find("function boot() { return 1; }") != std::string::npos, "missing boot unit after control </think>");
    check(out.find("function draw() { return 2; }") != std::string::npos, "missing draw unit after preamble + ```js");
    check(out.find("function audio() { return 3; }") != std::string::npos, "missing retried audio unit");
    check(out.find("Wait -") == std::string::npos, "leaked thinking prose must not appear in stitched CODE output");
    check(out.find("Done!") == std::string::npos, "trailing prose must not appear in stitched CODE output");
    check(out.find("```") == std::string::npos, "no fence markers should remain in stitched CODE output");
}

void test_plan_v2_code_compact_prefix_and_length_fence() {
    GenerationQueue queue;
    ControlThinkTokenizer tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'U', 'S', 'E', 'R', ControlThinkTokenizer::kOpen};
    request.max_tokens = 4096;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 16384, 4, "</think>"};
    runner.mode = SkeletonMode::on;
    runner.plan_v2 = true;
    std::jthread worker([&] { runner.run(request, parent, "v2-code-compact"); });

    auto plan = queue.take(true).value();
    std::string long_thought(600, 't');
    long_thought = "PLANNER_DELIBERATION_" + long_thought;
    Ids plan_ids = tokenizer.encode(long_thought, false);
    plan_ids.push_back(ControlThinkTokenizer::kClose);
    const auto plan_body = tokenizer.encode(
        "CODE\n"
        "=Single-file WebGL2 app\n"
        "@@FILE index.html\n"
        "<!DOCTYPE html>\n<html>\n"
        "@@UNIT html_css|10|Canvas #c and styles\n"
        "@@UNIT gl_core|12|initGL(canvas) -> gl\n"
        "@@UNIT shaders_mesh|12|buildShaders(gl) -> prog\n"
        "</body></html>\n"
        "END\n", false);
    plan_ids.insert(plan_ids.end(), plan_body.begin(), plan_body.end());
    plan.job.on_tokens(plan_ids);
    bool cancelled = false;
    for (int i = 0; i < 200; ++i) {
        if (plan.ticket->cancelled()) { cancelled = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    check(cancelled, "v2 CODE compact test must cancel planner on END");
    queue.finish(plan, {});

    // LPT dispatch order for CODE: gl_core(12), shaders_mesh(12), html_css(10).
    auto u1 = queue.take(true).value();
    auto u2 = queue.take(true).value();
    auto u0 = queue.take(true).value();
    check(tokenizer.decode(u1.job.prompt, false).find("Implement ONLY unit gl_core") != std::string::npos &&
          tokenizer.decode(u2.job.prompt, false).find("Implement ONLY unit shaders_mesh") != std::string::npos &&
          tokenizer.decode(u0.job.prompt, false).find("Implement ONLY unit html_css") != std::string::npos,
          "v2 CODE compact test LPT order should dispatch gl_core(12), shaders_mesh(12), html_css(10)");
    check(u0.job.fork_frontier && u0.job.fork_frontier == u1.job.fork_frontier && u1.job.fork_frontier == u2.job.fork_frontier,
          "compact CODE workers must share fork_frontier");
    const auto u0_prompt = tokenizer.decode(u0.job.prompt, false);
    check(u0_prompt.find("Do not answer yet.") == std::string::npos,
          "CODE worker prefix must omit planner meta-instructions");
    check(u0_prompt.find("PLANNER_DELIBERATION_") == std::string::npos,
          "CODE worker prefix must omit planner thinking monologue");
    check(u0_prompt.find("@@UNIT") == std::string::npos && u0_prompt.find("@@FILE") == std::string::npos,
          "CODE worker prefix must omit raw @@UNIT/@@FILE markers");
    check(u0_prompt.find("Single-file WebGL2 app") != std::string::npos,
          "CODE worker prefix must keep shared decisions");
    check(u0_prompt.find("gl_core: initGL(canvas) -> gl") != std::string::npos,
          "CODE worker prefix must keep sibling unit signatures");
    check(u0_prompt.find("Do not emit closing wrapper tags") != std::string::npos,
          "HTML non-final unit suffix should warn against premature closing wrapper tags");

    GenerationStats stop_stats;
    stop_stats.finish = "stop";
    GenerationStats len_stats;
    len_stats.finish = "length";

    // u0: emits premature </body></html> despite reminder -> stitcher must strip it so siblings stay inside HTML.
    u0.job.on_tokens(tokenizer.encode("<head><style>body{margin:0}</style></head><body><canvas id=\"c\"></canvas></body></html>\n```", false));
    queue.finish(u0, stop_stats);

    // u1: emits redundant leading bare ``` without closing fence and hits finish="length" -> must keep without retry!
    u1.job.on_tokens(tokenizer.encode("```\nfunction initGL(c) { return c.getContext('webgl2');", false));
    queue.finish(u1, len_stats);

    // u2: emits valid code then spills into truncated final-line @@UNI marker on finish="length" -> trim and keep without retry!
    u2.job.on_tokens(tokenizer.encode("function buildShaders(gl) { return 1; }\n@@UNI", false));
    queue.finish(u2, len_stats);

    check(!queue.take(false).has_value(), "length-truncated valid CODE units must not trigger bogus retries");
    worker.join();

    bool done = false;
    auto ids = parent.wait(1ms, done);
    const auto out = tokenizer.decode(ids, true);
    check(done && parent.error().empty(), "v2 CODE compact test should succeed");
    const auto pos_gl = out.find("function initGL(c)");
    const auto pos_sh = out.find("function buildShaders(gl)");
    const auto pos_close = out.find("</html>");
    check(pos_gl != std::string::npos, "leading bare fence + length unit must be preserved");
    check(pos_sh != std::string::npos, "length unit before truncated @@UNI spillover must be preserved");
    check(out.find("@@UNI") == std::string::npos, "truncated @@UNI marker must be trimmed");
    check(pos_close != std::string::npos && pos_gl < pos_close && pos_sh < pos_close,
          "sibling units must appear before closing </html>");
}

void test_plan_v2_code_stop_bare_fence_and_prose_spillover_retry() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'R'};
    request.max_tokens = 2048;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, ""};
    runner.mode = SkeletonMode::on;
    runner.plan_v2 = true;
    std::jthread worker([&] { runner.run(request, parent, "v2-code-retries"); });

    auto plan = queue.take(true).value();
    const std::string code_plan =
        "CODE\n"
        "@@FILE app.html\n"
        "<!DOCTYPE html><html><body><script>\n"
        "@@UNIT a|10|Helper A\n"
        "@@UNIT b|10|Helper B\n"
        "</script></body></html>\n"
        "END\n";
    plan.job.on_tokens(tokenizer.encode(code_plan, false));
    bool cancelled = false;
    for (int i = 0; i < 200; ++i) {
        if (plan.ticket->cancelled()) { cancelled = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    check(cancelled, "v2 CODE retries test must cancel planner on END");
    queue.finish(plan, {});

    auto u0 = queue.take(true).value();
    auto u1 = queue.take(true).value();
    // P2-4: trailing shell closes </script>, so worker suffix must mention </script>.
    const auto u0_prompt = tokenizer.decode(u0.job.prompt, false);
    check(u0_prompt.find("</script>, </body>, or </html>") != std::string::npos,
          "HTML worker suffix must mention </script> when later shell closes it");

    GenerationStats stop_stats;
    stop_stats.finish = "stop";
    GenerationStats len_stats;
    len_stats.finish = "length";

    // P1-2: leading bare ``` + prose on finish="stop" MUST yield empty body and trigger retry!
    u0.job.on_tokens(tokenizer.encode("```\nThe unit is already covered in the shell.", false));
    queue.finish(u0, stop_stats);
    auto u0_retry = queue.take(true).value();
    u0_retry.job.on_tokens(tokenizer.encode("function a() { return 1; }\n```", false));
    queue.finish(u0_retry, stop_stats);

    // P2-1: prose before @@UNIT on finish="length" (no code punctuation) MUST NOT pass validation -> must retry!
    u1.job.on_tokens(tokenizer.encode("Here is the unit:\n@@UNIT extra|5|oops", false));
    queue.finish(u1, len_stats);
    auto u1_retry = queue.take(true).value();
    u1_retry.job.on_tokens(tokenizer.encode("function b() { return 2; }\n```", false));
    queue.finish(u1_retry, stop_stats);

    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    const auto out = tokenizer.decode(ids, true);
    check(done && parent.error().empty(), "v2 CODE retries test should succeed");
    check(out.find("function a() { return 1; }") != std::string::npos, "retried unit a missing");
    check(out.find("function b() { return 2; }") != std::string::npos, "retried unit b missing");
    check(out.find("The unit is already covered") == std::string::npos, "stop bare-fence prose must not leak");
    check(out.find("Here is the unit:") == std::string::npos, "prose before @@UNIT must not leak");
}
struct ScopedStderrCapture {
    std::filesystem::path tmp_path;
    int saved_fd = -1;
    ScopedStderrCapture() {
        tmp_path = std::filesystem::temp_directory_path() /
            ("strix_sot_stderr_" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()) + ".log");
        std::fflush(stderr);
#ifdef _WIN32
        saved_fd = _dup(2);
        const int fd = _open(tmp_path.string().c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC, 0600);
        if (fd >= 0) {
            _dup2(fd, 2);
            _close(fd);
        }
#else
        saved_fd = dup(2);
        const int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd >= 0) {
            dup2(fd, 2);
            close(fd);
        }
#endif
    }
    std::string stop_and_read() {
        if (saved_fd >= 0) {
            std::fflush(stderr);
#ifdef _WIN32
            _dup2(saved_fd, 2);
            _close(saved_fd);
#else
            dup2(saved_fd, 2);
            close(saved_fd);
#endif
            saved_fd = -1;
        }
        std::ifstream in(tmp_path, std::ios::binary);
        std::ostringstream ss;
        ss << in.rdbuf();
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return ss.str();
    }
    ~ScopedStderrCapture() {
        if (saved_fd >= 0) (void)stop_and_read();
    }
};

struct RecordingHistory final : strix::SamplingHistory {
    std::shared_ptr<unsigned> last_fresh_limit;
    explicit RecordingHistory(std::shared_ptr<unsigned> rec) : last_fresh_limit(std::move(rec)) {}
    std::shared_ptr<strix::SamplingHistory> fresh(unsigned limit) const override {
        if (last_fresh_limit) *last_fresh_limit = limit;
        return std::make_shared<RecordingHistory>(last_fresh_limit);
    }
    void commit(std::uint32_t) noexcept override {}
    strix::LogitPatch patch() const noexcept override { return {}; }
    std::unique_ptr<strix::SamplingHistory> preview() const override {
        return std::make_unique<RecordingHistory>(last_fresh_limit);
    }
};

// Custom BPE tokenizer testing single-token and multi-token verdict sequences.
struct MockBpeVerdictTokenizer final : ApiTokenizer {
    static constexpr std::uint32_t kClose = 500;
    static constexpr std::uint32_t kNl = 501;
    static constexpr std::uint32_t kSeq = 502;
    static constexpr std::uint32_t kList = 503;
    static constexpr std::uint32_t kCode = 504;
    static constexpr std::uint32_t kSingleSeq = 505;
    static constexpr std::uint32_t kSingleList = 506;
    static constexpr std::uint32_t kSingleCode = 507;
    bool single_token = false;
    explicit MockBpeVerdictTokenizer(bool single) : single_token(single) {}

    Ids encode(std::string_view s, bool) const override {
        if (single_token) {
            if (s == "\nSEQ\n") return {kSingleSeq};
            if (s == "\nLIST\n") return {kSingleList};
            if (s == "\nCODE\n") return {kSingleCode};
        } else {
            if (s == "\nSEQ\n") return {kNl, kSeq, kNl};
            if (s == "\nLIST\n") return {kNl, kList, kNl};
            if (s == "\nCODE\n") return {kNl, kCode, kNl};
        }
        return {s.begin(), s.end()};
    }
    std::string decode(std::span<const std::uint32_t> ids, bool skip_control) const override {
        std::string out;
        for (const auto id : ids) {
            if (id == kClose) {
                if (!skip_control) out += "</think>";
            } else if (id == kNl) out += "\n";
            else if (id == kSeq) out += "SEQ";
            else if (id == kList) out += "LIST";
            else if (id == kCode) out += "CODE";
            else if (id == kSingleSeq) out += "\nSEQ\n";
            else if (id == kSingleList) out += "\nLIST\n";
            else if (id == kSingleCode) out += "\nCODE\n";
            else out.push_back(static_cast<char>(id));
        }
        return out;
    }
    std::string token_bytes(std::uint32_t id) const override {
        if (id == kClose) return "</think>";
        if (id == kNl) return "\n";
        if (id == kSeq) return "SEQ";
        if (id == kList) return "LIST";
        if (id == kCode) return "CODE";
        if (id == kSingleSeq) return "\nSEQ\n";
        if (id == kSingleList) return "\nLIST\n";
        if (id == kSingleCode) return "\nCODE\n";
        return {static_cast<char>(id)};
    }
    std::size_t vocab_size() const override { return 600; }
    std::uint32_t find(std::string_view s) const override {
        if (s == "</think>") return kClose;
        return UINT32_MAX;
    }
};

bool patch_has_entry(const strix::LogitPatch& p, std::uint32_t tok, float delta) {
    for (unsigned i = 0; i < p.size; ++i) {
        if (p.entries[i].token == tok && p.entries[i].delta == delta) return true;
    }
    return false;
}

void test_roi1_planner_cap_2048_and_telemetry() {
    // 1. Verify fresh() receives min(planner_job.max_tokens, 2048U) == 2048U when planner_max_tokens == 4096U.
    {
        GenerationQueue queue;
        ControlThinkTokenizer tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 16384; // default v2 planner cap -> 4096U
        request.stop_tokens = {0};
        auto rec = std::make_shared<unsigned>(0);
        request.sampling.history = std::make_shared<RecordingHistory>(rec);
        SkeletonOrchestrator runner{queue, tokenizer, 32768, 4, "</think>"};
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        std::jthread worker([&] { runner.run(request, parent, "cap-2048"); });

        auto plan = queue.take(true).value();
        check(plan.job.max_tokens == 4096U, "v2 planner max_tokens should reach 4096U");
        check(*rec == 2048U, "v2 planner thinking history fresh() cap must be 2048U");
        parent.cancel();
        queue.finish(plan, {});
        worker.join();
    }

    // 2. Verify ThinkingLoopGuard gets 1536 thinking budget (75% of 2048U) and strix-sot-planner/v1 logs
    //    thought_tokens, outline_tokens, and closure_reason on BOTH success and failure.
    {
        ScopedStderrCapture cap;
        // 2a. Success with budget closure at 1536 thinking tokens.
        {
            GenerationQueue queue;
            ControlThinkTokenizer tokenizer;
            GenerationTicket parent;
            GenerationJob request;
            request.prompt = {'Q'};
            request.max_tokens = 16384;
            request.stop_tokens = {0};
            request.sampling.history = std::make_shared<ThinkingLoopGuard>(
                ControlThinkTokenizer::kClose, 4096U, std::make_shared<LoopMetrics>());
            std::shared_ptr<strix::SamplingHistory> published;
            SkeletonOrchestrator runner{queue, tokenizer, 32768, 4, "</think>"};
            runner.mode = SkeletonMode::on;
            runner.plan_v2 = true;
            runner.published_history = &published;
            std::jthread worker([&] { runner.run(request, parent, "tel-ok"); });

            auto plan = queue.take(true).value();
            check(plan.job.sampling.history != nullptr, "planner must have VerdictTrieHistory");
            check(published != nullptr && published != plan.job.sampling.history,
                  "published_history must be inner ThinkingLoopGuard, not VerdictTrieHistory");
            auto* guard = dynamic_cast<ThinkingLoopGuard*>(published.get());
            check(guard != nullptr, "published_history must cast to ThinkingLoopGuard");

            // Feed 1536 non-repeating tokens (distinct pairs so loop detectors don't trip before 1536).
            Ids thought_ids;
            thought_ids.reserve(1537);
            for (unsigned t = 0; t < 1536; ++t) {
                const std::uint32_t tok = static_cast<std::uint32_t>((t * 7U + (t / 29U) * 13U) % 200U + 32U);
                if (t == 800) {
                    // Must NOT be forced at the old 768 budget!
                    check(plan.job.sampling.history->patch().force == UINT32_MAX,
                          "2048U cap must not force </think> at 800 tokens (old 768 cap)");
                }
                plan.job.sampling.history->commit(tok);
                thought_ids.push_back(tok);
            }
            check(plan.job.sampling.history->patch().force == ControlThinkTokenizer::kClose,
                  "2048U cap must force </think> at 1536 thinking tokens");
            plan.job.sampling.history->commit(ControlThinkTokenizer::kClose);
            thought_ids.push_back(ControlThinkTokenizer::kClose);
            check(std::string_view(guard->closure_reason()) == "budget",
                  "inner ThinkingLoopGuard closure_reason must be budget");

            const std::string body =
                "\nCODE\n@@FILE a.js\n@@UNIT u0|10|func a\n@@UNIT u1|10|func b\nEND\n";
            const auto body_ids = tokenizer.encode(body, false);
            for (auto id : body_ids) plan.job.sampling.history->commit(id);
            Ids all_ids = thought_ids;
            all_ids.insert(all_ids.end(), body_ids.begin(), body_ids.end());
            plan.job.on_tokens(all_ids);
            for (int i = 0; i < 200 && !plan.ticket->cancelled(); ++i) std::this_thread::sleep_for(2ms);
            queue.finish(plan, {});

            auto b0 = queue.take(true).value();
            auto b1 = queue.take(true).value();
            b0.job.on_tokens(tokenizer.encode("function a() { return 1; }\n```", false));
            b1.job.on_tokens(tokenizer.encode("function b() { return 2; }\n```", false));
            queue.finish(b0, {});
            queue.finish(b1, {});
            worker.join();
            check(parent.error().empty(), "telemetry ok run must succeed");
        }

        // 2b. Failure (planner_parse_failed) with natural closure.
        {
            GenerationQueue queue;
            ControlThinkTokenizer tokenizer;
            GenerationTicket parent;
            GenerationJob request;
            request.prompt = {'Q'};
            request.max_tokens = 1024;
            request.stop_tokens = {0};
            request.sampling.history = std::make_shared<ThinkingLoopGuard>(
                ControlThinkTokenizer::kClose, 4096U, std::make_shared<LoopMetrics>());
            SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, "</think>"};
            runner.mode = SkeletonMode::on;
            runner.plan_v2 = true;
            std::jthread worker([&] { runner.run(request, parent, "tel-fail"); });

            auto plan = queue.take(true).value();
            Ids ids = tokenizer.encode("hi", false);
            ids.push_back(ControlThinkTokenizer::kClose);
            const auto bad = tokenizer.encode("\nGARBAGE\n", false);
            ids.insert(ids.end(), bad.begin(), bad.end());
            for (auto id : ids) plan.job.sampling.history->commit(id);
            plan.job.on_tokens(ids);
            for (int i = 0; i < 200 && !plan.ticket->cancelled(); ++i) std::this_thread::sleep_for(2ms);
            queue.finish(plan, {});

            auto fb = queue.take(true).value();
            fb.job.on_tokens(Ids{'O', 'K', 0});
            queue.finish(fb, {});
            worker.join();
        }

        const std::string logs = cap.stop_and_read();
        check(logs.find("strix-sot-planner/v1 reason=ok req=tel-ok") != std::string::npos,
              "strix-sot-planner/v1 must log on success");
        check(logs.find("thought_tokens=1537 outline_tokens=") != std::string::npos &&
              logs.find("closure_reason=budget") != std::string::npos,
              "success telemetry must include thought_tokens, outline_tokens, and closure_reason=budget");
        check(logs.find("strix-sot-planner/v1 reason=planner_parse_failed req=tel-fail") != std::string::npos &&
              logs.find("thought_tokens=3 outline_tokens=9 closure_reason=natural") != std::string::npos,
              "failure telemetry must include thought_tokens, outline_tokens, and closure_reason=natural");
    }
}

void test_roi2_eos_spillover_salvage_and_prose_rejected() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'S'};
    request.max_tokens = 2048;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, ""};
    runner.mode = SkeletonMode::on;
    runner.plan_v2 = true;
    std::jthread worker([&] { runner.run(request, parent, "eos-spill"); });

    auto plan = queue.take(true).value();
    const std::string code_plan =
        "CODE\n"
        "@@FILE app.js\n"
        "@@UNIT a|10|Helper A\n"
        "@@UNIT b|10|Helper B\n"
        "@@UNIT c|10|Helper C\n"
        "END\n";
    plan.job.on_tokens(tokenizer.encode(code_plan, false));
    for (int i = 0; i < 200 && !plan.ticket->cancelled(); ++i) std::this_thread::sleep_for(2ms);
    queue.finish(plan, {});

    auto u0 = queue.take(true).value();
    auto u1 = queue.take(true).value();
    auto u2 = queue.take(true).value();

    GenerationStats stop_stats;
    stop_stats.finish = "stop";

    // u0: valid code + @@UNIT spillover on EOS ("stop") -> salvaged in 0 retries!
    u0.job.on_tokens(tokenizer.encode("function a() { return 1; }\n@@UNIT b|10|spilled\nfunction b() {}", false));
    queue.finish(u0, stop_stats);

    // u1: valid code + @@FILE spillover on EOS ("stop") -> salvaged in 0 retries!
    u1.job.on_tokens(tokenizer.encode("function b() { return 2; }\n@@FILE other.js\nconst z = 9;", false));
    queue.finish(u1, stop_stats);

    // u2: prose before @@UNIT on EOS ("stop", NO code punctuation) -> MUST STILL BE REJECTED and retried!
    u2.job.on_tokens(tokenizer.encode("Here is the code for unit c:\n@@UNIT extra|5|oops", false));
    queue.finish(u2, stop_stats);

    // Only u2 should retry; u0 and u1 must NOT retry!
    auto u2_retry = queue.take(true).value();
    check(tokenizer.decode(u2_retry.job.prompt, false).find("Implement ONLY unit c") != std::string::npos,
          "only prose-before-marker unit c must retry; valid EOS spillover units a and b must have 0 retries");
    check(u2_retry.job.prompt != u2.job.prompt, "retried unit c must have modified suffix");
    check(!queue.take(false).has_value(), "no extra retries expected");

    u2_retry.job.on_tokens(tokenizer.encode("function c() { return 3; }\n```", false));
    queue.finish(u2_retry, stop_stats);

    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    const auto out = tokenizer.decode(ids, true);
    check(done && parent.error().empty(), "EOS spillover test must succeed");
    check(out.find("function a() { return 1; }") != std::string::npos, "salvaged unit a missing");
    check(out.find("function b() { return 2; }") != std::string::npos, "salvaged unit b missing");
    check(out.find("function c() { return 3; }") != std::string::npos, "retried unit c missing");
    check(out.find("@@UNIT") == std::string::npos && out.find("@@FILE") == std::string::npos,
          "spilled @@UNIT/@@FILE markers must be stripped");
    check(out.find("const z = 9;") == std::string::npos, "trailing spilled file content must be stripped");
    check(out.find("Here is the code for unit c:") == std::string::npos, "prose before marker must not leak");
}

void test_roi3_verdict_trie_history() {
    // 1. Multi-token BPE with ThinkingLoopGuard (mode == automatic vs mode == on):
    //    single-child force, multi-child +100.0f exclusive patch, preview() clone, published_history is inner guard.
    for (const bool allow_seq : {true, false}) {
        GenerationQueue queue;
        MockBpeVerdictTokenizer tokenizer(false);
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 2048;
        request.stop_tokens = {0};
        // Default ThinkGuardPolicy has answer_tail=false, so inner->preview() returns nullptr after </think>!
        request.sampling.history = std::make_shared<ThinkingLoopGuard>(
            MockBpeVerdictTokenizer::kClose, 1024U, std::make_shared<LoopMetrics>());
        std::shared_ptr<strix::SamplingHistory> published;
        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, "</think>"};
        runner.mode = allow_seq ? SkeletonMode::automatic : SkeletonMode::on;
        runner.plan_v2 = true;
        runner.published_history = &published;
        std::jthread worker([&] { runner.run(request, parent, "trie-multi"); });

        auto plan = queue.take(true).value();
        auto h = plan.job.sampling.history;
        check(h != nullptr, "planner must attach VerdictTrieHistory");
        check(published != nullptr && published != h &&
              dynamic_cast<const ThinkingLoopGuard*>(published.get()) != nullptr,
              "published_history must be inner ThinkingLoopGuard, never VerdictTrieHistory");

        // Inside thinking: patch delegates to inner (empty initially).
        const auto p_think = h->patch();
        check(p_think.force == UINT32_MAX && p_think.size == 0, "before </think>, trie must not patch");

        // preview() while inside thinking returns cloned wrapper that crosses </think> independently.
        auto pre_think = h->preview();
        check(pre_think != nullptr, "preview() while awaiting </think> must return non-null clone");
        pre_think->commit(MockBpeVerdictTokenizer::kClose);
        const auto p_pre_root = pre_think->patch();
        check(p_pre_root.force == MockBpeVerdictTokenizer::kNl && p_pre_root.size == 0,
              "cloned preview after </think> must force single-child newline");
        // Original history must remain untouched (still awaiting </think>).
        check(h->patch().force == UINT32_MAX && h->patch().size == 0,
              "preview() mutations must not affect real VerdictTrieHistory");

        // Commit </think> on real history: inner ThinkingLoopGuard closes (live()==false, inner->preview()==nullptr).
        h->commit(MockBpeVerdictTokenizer::kClose);
        check(published->preview() == nullptr, "inner ThinkingLoopGuard preview() should be nullptr when closed with tail==0");
        // VerdictTrieHistory::preview() MUST STILL return a non-null clone while verdict is pending!
        auto pre_after_close = h->preview();
        check(pre_after_close != nullptr, "VerdictTrieHistory::preview() must never be nullptr while verdict is pending");

        // Node 0: single child kNl -> exclusive force patch.
        const auto p0 = h->patch();
        check(p0.force == MockBpeVerdictTokenizer::kNl && p0.size == 0,
              "single-child trie node must return exclusive force patch");
        h->commit(MockBpeVerdictTokenizer::kNl);

        // Node 1: multi-child -> exclusive +100.0f patch (SEQ included iff allow_seq).
        const auto p1 = h->patch();
        check(p1.force == UINT32_MAX, "multi-child trie node must not set force");
        check(p1.size == (allow_seq ? 3U : 2U), "multi-child patch size must match allowed verdict count");
        check(patch_has_entry(p1, MockBpeVerdictTokenizer::kList, 100.0F), "LIST must get +100.0f");
        check(patch_has_entry(p1, MockBpeVerdictTokenizer::kCode, 100.0F), "CODE must get +100.0f");
        check(patch_has_entry(p1, MockBpeVerdictTokenizer::kSeq, 100.0F) == allow_seq,
              "SEQ must be present iff mode != SkeletonMode::on");

        // Commit CODE -> Node has single child kNl -> force kNl.
        h->commit(MockBpeVerdictTokenizer::kCode);
        const auto p2 = h->patch();
        check(p2.force == MockBpeVerdictTokenizer::kNl && p2.size == 0,
              "post-CODE trie node must force trailing newline");
        h->commit(MockBpeVerdictTokenizer::kNl);

        // Trie completed -> delegates patch() and preview() back to inner ThinkingLoopGuard!
        const auto p_done = h->patch();
        check(p_done.force == UINT32_MAX && p_done.size == 0, "completed trie must delegate patch() back to inner");
        check(h->preview() == nullptr, "completed trie must delegate preview() back to inner");

        parent.cancel();
        queue.finish(plan, {});
        worker.join();
    }

    // 2. Single-token BPE with non-thinking model (reasoning_end == "", request.sampling.history == nullptr):
    //    trie starts immediately on token 0!
    {
        GenerationQueue queue;
        MockBpeVerdictTokenizer tokenizer(true);
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 2048;
        request.stop_tokens = {0};
        std::shared_ptr<strix::SamplingHistory> published = std::make_shared<DummyHistory>();
        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, ""};
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        runner.published_history = &published;
        std::jthread worker([&] { runner.run(request, parent, "trie-single-nothink"); });

        auto plan = queue.take(true).value();
        check(published == nullptr, "published_history must be nullptr when inner history is nullptr");
        auto h = plan.job.sampling.history;
        check(h != nullptr, "non-thinking v2 planner must still attach VerdictTrieHistory");
        auto pre = h->preview();
        check(pre != nullptr, "non-thinking VerdictTrieHistory::preview() must be non-null while pending");
        const auto p0 = h->patch();
        check(p0.force == UINT32_MAX && p0.size == 2U, "single-token BPE with mode=on must bias 2 tokens on token 0");
        check(patch_has_entry(p0, MockBpeVerdictTokenizer::kSingleList, 100.0F) &&
              patch_has_entry(p0, MockBpeVerdictTokenizer::kSingleCode, 100.0F) &&
              !patch_has_entry(p0, MockBpeVerdictTokenizer::kSingleSeq, 100.0F),
              "single-token BPE with mode=on must bias LIST/CODE and exclude SEQ");
        h->commit(MockBpeVerdictTokenizer::kSingleCode);
        const auto p1 = h->patch();
        check(p1.force == UINT32_MAX && p1.size == 0, "single-token trie must complete after 1 token");
        check(h->preview() == nullptr, "completed trie with null inner must return nullptr preview()");

        parent.cancel();
        queue.finish(plan, {});
        worker.join();
    }

    // 3. P1-2: when engine_samples == false (greedy-only backend that cannot read final logits, e.g. Nemochonk Nano),
    //    VerdictTrieHistory MUST NOT be attached and planner_job.sampling.history must stay nullptr!
    for (const std::string& close_marker : {std::string{}, std::string{"</think>"}}) {
        GenerationQueue queue;
        MockBpeVerdictTokenizer tokenizer(false);
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 2048;
        request.stop_tokens = {0};
        std::shared_ptr<strix::SamplingHistory> published = std::make_shared<DummyHistory>();
        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, close_marker};
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        runner.engine_samples = false;
        runner.published_history = &published;
        std::jthread worker([&] { runner.run(request, parent, "trie-no-logits"); });

        auto plan = queue.take(true).value();
        check(plan.job.sampling.history == nullptr,
              "when engine_samples == false, VerdictTrieHistory must not be attached and history must remain nullptr");
        check(published == nullptr, "published_history must remain nullptr when engine_samples == false");
        parent.cancel();
        queue.finish(plan, {});
        worker.join();
    }
}

void test_p1_eos_prose_header_retry_and_stop_bare_at() {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'D'};
    request.max_tokens = 4096;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 16384, 4, ""};
    runner.mode = SkeletonMode::on;
    runner.plan_v2 = true;
    std::jthread worker([&] { runner.run(request, parent, "p1-eos-prose"); });

    auto plan = queue.take(true).value();
    const std::string code_plan =
        "CODE\n"
        "@@FILE mesh.js\n"
        "@@UNIT draw|10|Draw mesh\n"
        "@@UNIT same|10|Same unit spill\n"
        "@@UNIT literal_at|10|Literal @@ tail\n"
        "END\n";
    plan.job.on_tokens(tokenizer.encode(code_plan, false));
    for (int i = 0; i < 200 && !plan.ticket->cancelled(); ++i) std::this_thread::sleep_for(2ms);
    queue.finish(plan, {});

    auto u_draw = queue.take(true).value();
    auto u_same = queue.take(true).value();
    auto u_at = queue.take(true).value();

    GenerationStats stop_stats;
    stop_stats.finish = "stop";

    // P1-1 exact regression: prose header with '(' before current unit's own @@UNIT marker MUST trigger retry!
    u_draw.job.on_tokens(tokenizer.encode(
        "Implementing drawMesh(gl, mesh):\n@@UNIT draw|10|...\nfunction drawMesh(gl, mesh) { return gl; }", false));
    queue.finish(u_draw, stop_stats);

    auto u_draw_retry = queue.take(true).value();
    check(tokenizer.decode(u_draw_retry.job.prompt, false).find("Implement ONLY unit draw") != std::string::npos,
          "prose header before current unit @@UNIT draw must trigger retry on first attempt");
    u_draw_retry.job.on_tokens(tokenizer.encode("function drawMesh(gl, mesh) { return gl; }\n```", false));
    queue.finish(u_draw_retry, stop_stats);

    // Same-unit marker after real code on stop: retries on attempt 1, then salvages if still spilling on attempt 2.
    u_same.job.on_tokens(tokenizer.encode("function helper() { return 1; }\n@@UNIT same|10|repeat", false));
    queue.finish(u_same, stop_stats);
    auto u_same_retry = queue.take(true).value();
    check(tokenizer.decode(u_same_retry.job.prompt, false).find("Implement ONLY unit same") != std::string::npos,
          "same-unit @@UNIT spillover on stop must retry on attempt 1");
    u_same_retry.job.on_tokens(tokenizer.encode("function helper() { return 1; }\n@@UNIT same|10|repeat", false));
    queue.finish(u_same_retry, stop_stats);

    // P2 #1: legitimate last line of '@@' on stop must NOT be silently trimmed (0 retries, preserved intact).
    u_at.job.on_tokens(tokenizer.encode("const sep = `line1\n@@`;\n// trailing marker:\n@@", false));
    queue.finish(u_at, stop_stats);

    check(!queue.take(false).has_value(), "no unexpected retries expected");
    worker.join();

    bool done = false;
    const auto out = tokenizer.decode(parent.wait(1ms, done), true);
    check(done && parent.error().empty(), "P1 EOS prose/same-unit/literal-at test must succeed");
    check(out.find("function drawMesh(gl, mesh) { return gl; }") != std::string::npos,
          "retried drawMesh function must be present");
    check(out.find("Implementing drawMesh(gl, mesh):") == std::string::npos,
          "prose header before @@UNIT draw must not be salvaged");
    check(out.find("function helper() { return 1; }") != std::string::npos,
          "post-retry salvage of same-unit spillover with real code must preserve helper()");
    check(out.find("// trailing marker:\n@@") != std::string::npos,
          "legitimate trailing @@ line on stop must not be trimmed");
}

void test_roi4_lpt_dispatch_code_and_list() {
    // 1. CODE with slots=2 and 4 units of sizes a=4, b=18, c=12, d=18:
    //    Dispatch order MUST be b(18), d(18) in initial wave, then c(12), then a(4).
    //    Stitched output MUST preserve original file order a, b, c, d!
    {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'L'};
        request.max_tokens = 4096;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 16384, 2, ""};
        runner.max_sections = 4;
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        std::jthread worker([&] { runner.run(request, parent, "lpt-code"); });

        auto plan = queue.take(true).value();
        const std::string code_plan =
            "CODE\n"
            "@@FILE order.js\n"
            "@@UNIT a|4|Small A\n"
            "@@UNIT b|18|Huge B\n"
            "@@UNIT c|12|Mid C\n"
            "@@UNIT d|18|Huge D\n"
            "END\n";
        plan.job.on_tokens(tokenizer.encode(code_plan, false));
        for (int i = 0; i < 200 && !plan.ticket->cancelled(); ++i) std::this_thread::sleep_for(2ms);
        queue.finish(plan, {});

        auto t0 = queue.take(true).value();
        auto t1 = queue.take(true).value();
        check(!queue.take(false).has_value(), "LPT CODE initial wave must respect slots=2");
        check(tokenizer.decode(t0.job.prompt, false).find("Implement ONLY unit b") != std::string::npos,
              "LPT CODE 1st dispatch must be unit b (size=18, tie-broken before d)");
        check(tokenizer.decode(t1.job.prompt, false).find("Implement ONLY unit d") != std::string::npos,
              "LPT CODE 2nd dispatch must be unit d (size=18)");

        t0.job.on_tokens(tokenizer.encode("const B = 2;\n```", false));
        queue.finish(t0, {});
        auto t2 = queue.take(true).value();
        check(tokenizer.decode(t2.job.prompt, false).find("Implement ONLY unit c") != std::string::npos,
              "LPT CODE 3rd dispatch must be unit c (size=12)");

        t1.job.on_tokens(tokenizer.encode("const D = 4;\n```", false));
        queue.finish(t1, {});
        auto t3 = queue.take(true).value();
        check(tokenizer.decode(t3.job.prompt, false).find("Implement ONLY unit a") != std::string::npos,
              "LPT CODE 4th dispatch must be unit a (size=4)");

        t2.job.on_tokens(tokenizer.encode("const C = 3;\n```", false));
        queue.finish(t2, {});
        t3.job.on_tokens(tokenizer.encode("const A = 1;\n```", false));
        queue.finish(t3, {});

        worker.join();
        bool done = false;
        const auto out = tokenizer.decode(parent.wait(1ms, done), true);
        check(done && parent.error().empty(), "LPT CODE run must succeed");
        const auto pa = out.find("const A = 1;");
        const auto pb = out.find("const B = 2;");
        const auto pc = out.find("const C = 3;");
        const auto pd = out.find("const D = 4;");
        check(pa != std::string::npos && pb != std::string::npos &&
              pc != std::string::npos && pd != std::string::npos &&
              pa < pb && pb < pc && pc < pd,
              "LPT CODE stitched output must preserve original unit order a, b, c, d");
    }

    // 2. LIST with slots=2 and 4 units of sizes 2, 5, 14, 9:
    //    Branch 0 (size=2) MUST stay FIRST for TTFT; remaining 1..3 sorted descending -> 2(14), 3(9), 1(5).
    {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'L'};
        request.max_tokens = 4096;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 16384, 2, ""};
        runner.max_sections = 4;
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        std::jthread worker([&] { runner.run(request, parent, "lpt-list"); });

        auto plan = queue.take(true).value();
        const std::string list_plan =
            "LIST\n"
            "2|## Zero\n"
            "5|## One\n"
            "14|## Two\n"
            "9|## Three\n"
            "END\n";
        plan.job.on_tokens(tokenizer.encode(list_plan, false));
        for (int i = 0; i < 200 && !plan.ticket->cancelled(); ++i) std::this_thread::sleep_for(2ms);
        queue.finish(plan, {});

        auto t0 = queue.take(true).value();
        auto t1 = queue.take(true).value();
        check(!queue.take(false).has_value(), "LPT LIST initial wave must respect slots=2");
        check(tokenizer.decode(t0.job.prompt, false).find("## Zero") != std::string::npos,
              "LPT LIST must keep branch 0 first for TTFT");
        check(tokenizer.decode(t1.job.prompt, false).find("## Two") != std::string::npos,
              "LPT LIST 2nd dispatch must be largest remaining branch (Two, size=14)");

        t0.job.on_tokens(tokenizer.encode("Z0", false));
        queue.finish(t0, {});
        auto t2 = queue.take(true).value();
        check(tokenizer.decode(t2.job.prompt, false).find("## Three") != std::string::npos,
              "LPT LIST 3rd dispatch must be Three (size=9)");

        t1.job.on_tokens(tokenizer.encode("T2", false));
        queue.finish(t1, {});
        auto t3 = queue.take(true).value();
        check(tokenizer.decode(t3.job.prompt, false).find("## One") != std::string::npos,
              "LPT LIST 4th dispatch must be One (size=5)");

        t2.job.on_tokens(tokenizer.encode("T3", false));
        queue.finish(t2, {});
        t3.job.on_tokens(tokenizer.encode("O1", false));
        queue.finish(t3, {});

        worker.join();
        bool done = false;
        const auto out = tokenizer.decode(parent.wait(1ms, done), true);
        check(done && parent.error().empty(), "LPT LIST run must succeed");
        check(out == "Z0O1T2T3", "LPT LIST streamed output must preserve original order 0,1,2,3");
    }
}

void test_plan_class_verdict_trie_mismatch_and_clock() {
    // 1. Fixed plan_class (code / list) builds a single-path VerdictTrie where every step forces.
    for (const PlanClassHint hint : {PlanClassHint::code, PlanClassHint::list}) {
        const std::uint32_t expected_tok =
            (hint == PlanClassHint::code) ? MockBpeVerdictTokenizer::kCode : MockBpeVerdictTokenizer::kList;
        GenerationQueue queue;
        MockBpeVerdictTokenizer tokenizer(false);
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 2048;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, "</think>"};
        runner.mode = SkeletonMode::automatic; // Even with mode=auto, fixed plan_class forces only that verdict.
        runner.plan_v2 = true;
        runner.plan_class = hint;
        std::jthread worker([&] { runner.run(request, parent, "plan-class-trie"); });

        auto plan = queue.take(true).value();
        auto h = plan.job.sampling.history;
        check(h != nullptr, "fixed plan_class must attach VerdictTrieHistory");
        h->commit(MockBpeVerdictTokenizer::kClose);

        const auto p0 = h->patch();
        check(p0.force == MockBpeVerdictTokenizer::kNl && p0.size == 0,
              "fixed plan_class must force leading newline");
        h->commit(MockBpeVerdictTokenizer::kNl);

        const auto p1 = h->patch();
        check(p1.force == expected_tok && p1.size == 0,
              "fixed plan_class must force the requested verdict token with single-child force");
        h->commit(expected_tok);

        const auto p2 = h->patch();
        check(p2.force == MockBpeVerdictTokenizer::kNl && p2.size == 0,
              "fixed plan_class must force trailing newline");
        h->commit(MockBpeVerdictTokenizer::kNl);

        const auto p_done = h->patch();
        check(p_done.force == UINT32_MAX && p_done.size == 0,
              "fixed plan_class trie must complete after trailing newline");

        parent.cancel();
        queue.finish(plan, {});
        worker.join();
    }

    // 2. Fallback to C=1 when parsed PlanClass disagrees with requested plan_class (e.g. engine_samples=false).
    for (const PlanClassHint hint : {PlanClassHint::code, PlanClassHint::list}) {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'P'};
        request.max_tokens = 1024;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, ""};
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        runner.engine_samples = false;
        runner.plan_class = hint;
        std::jthread worker([&] { runner.run(request, parent, "plan-class-mismatch"); });

        auto plan = queue.take(true).value();
        const std::string wrong_plan = (hint == PlanClassHint::code)
            ? "LIST\n4|Part A\n4|Part B\nEND\n"
            : "CODE\n@@FILE a.js\n@@UNIT u1|4|fn a()\n@@UNIT u2|4|fn b()\nEND\n";
        plan.ticket->publish_decode(plan.job.prompt.size(), tokenizer.encode(wrong_plan, false));
        queue.finish(plan, {});

        // Expect fallback to single C=1 request.
        auto fallback = queue.take(true).value();
        check(fallback.job.prompt == request.prompt, "mismatch fallback must submit original C=1 request");
        fallback.ticket->publish_decode(fallback.job.prompt.size(), tokenizer.encode("SINGLE_OK", false));
        queue.finish(fallback, {});
        worker.join();

        bool done = false;
        const auto out = tokenizer.decode(parent.wait(1ms, done), true);
        check(done && parent.error().empty(), "mismatch fallback must succeed");
        check(out == "SINGLE_OK", "mismatch fallback must stream C=1 output");
        const auto st = parent.stats();
        const auto it = std::find_if(st.engine_extra.begin(), st.engine_extra.end(),
                                     [](const auto& kv) { return kv.first == "skeleton_fallback_reason"; });
        check(it != st.engine_extra.end() && it->second == "plan_class_mismatch",
              "mismatch fallback must record skeleton_fallback_reason=plan_class_mismatch");
    }

    // 3. Unified decode_ms clock across LIST and CODE: both measure from planner_first_token, not first_emit.
    for (const bool is_code : {false, true}) {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'T'};
        request.max_tokens = 2048;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, "!"};
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        runner.engine_samples = false;
        std::jthread worker([&] { runner.run(request, parent, is_code ? "clock-code" : "clock-list"); });

        auto plan = queue.take(true).value();
        // Emit first planner thinking token, then sleep 45ms before finishing planner.
        plan.ticket->publish_decode(plan.job.prompt.size(), tokenizer.encode("thinking...", false));
        std::this_thread::sleep_for(45ms);
        const std::string plan_body = is_code
            ? "!\nCODE\n@@FILE app.js\n@@UNIT a|4|fn a()\n@@UNIT b|4|fn b()\nEND\n"
            : "!\nLIST\n4|Part 1\n4|Part 2\nEND\n";
        plan.ticket->publish_decode(plan.job.prompt.size(), tokenizer.encode(plan_body, false));
        queue.finish(plan, {});

        // Complete both branches immediately (< 5ms).
        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        const std::string body0 = is_code ? "function a() { return 1; }\n```" : "Part 1\nAlpha";
        const std::string body1 = is_code ? "function b() { return 2; }\n```" : "Part 2\nBeta";
        b0.ticket->publish_decode(b0.job.prompt.size(), tokenizer.encode(body0, false));
        queue.finish(b0, {});
        b1.ticket->publish_decode(b1.job.prompt.size(), tokenizer.encode(body1, false));
        queue.finish(b1, {});
        worker.join();

        bool done = false;
        (void)parent.wait(1ms, done);
        check(done && parent.error().empty(), "unified clock test run must succeed");
        const auto st = parent.stats();
        check(st.decode_ms >= 35.0,
              is_code ? "CODE decode_ms must include planner time from planner_first_token"
                      : "LIST decode_ms must include planner time from planner_first_token");
    }
}

void test_remote_planner_code_and_fallback() {
    // 1. Remote planner returns valid CODE plan -> local planner is NOT called,
    //    planner_model is passed through verbatim, CODE branches run and stitch cleanly.
    {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Build a minimal HTML page", false);
        request.max_tokens = 2048;
        request.stop_tokens = {0};

        std::string seen_url;
        std::string seen_model;
        std::string seen_user;
        std::string seen_planner_prompt;
        std::uint32_t seen_cap = 0;
        int remote_calls = 0;

        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, ""};
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        runner.plan_class = PlanClassHint::code;
        runner.planner_url = "http://192.168.1.50:8080/v1/chat/completions";
        runner.planner_model = "qwen3-coder-30b-a3b";
        runner.remote_planner = [&](std::string_view url,
                                    std::string_view model,
                                    std::string_view user_prompt,
                                    std::string_view planner_prompt,
                                    std::uint32_t max_tokens) -> RemotePlanReply {
            ++remote_calls;
            seen_url = std::string(url);
            seen_model = std::string(model);
            seen_user = std::string(user_prompt);
            seen_planner_prompt = std::string(planner_prompt);
            seen_cap = max_tokens;
            RemotePlanReply r;
            r.ok = true;
            r.tokens = 42;
            r.elapsed_ms = 12.5;
            r.content =
                "CODE\n"
                "=Keep it minimal.\n"
                "@@FILE index.html\n"
                "<!DOCTYPE html>\n<html><head><style>\n"
                "@@UNIT css|1|Basic styles\n"
                "</style></head><body>\n"
                "@@UNIT js|2|Render greeting\n"
                "</body></html>\n"
                "END\n";
            return r;
        };

        std::jthread worker([&] { runner.run(request, parent, "remote-code-ok"); });

        // First jobs taken from the queue MUST be the two CODE branches (no local planner submitted!).
        auto b_js = queue.take(true).value();
        auto b_css = queue.take(true).value();
        check(!queue.take(false).has_value(), "remote planner must not submit a local planner job");
        const auto p_js = tokenizer.decode(b_js.job.prompt, false);
        const auto p_css = tokenizer.decode(b_css.job.prompt, false);
        check(p_js.find("Implement ONLY unit js") != std::string::npos,
              "first dispatched job must be unit js (LPT order)");
        check(p_css.find("Implement ONLY unit css") != std::string::npos,
              "second dispatched job must be unit css (LPT order)");
        check(p_js.find("Do not answer yet.") == std::string::npos,
              "local planner prompt must not be submitted when remote succeeds");

        b_js.job.on_tokens(tokenizer.encode("document.body.textContent = 'hi';\n```", false));
        queue.finish(b_js, {});
        b_css.job.on_tokens(tokenizer.encode("body { margin: 0; }\n```", false));
        queue.finish(b_css, {});
        worker.join();

        bool done = false;
        const auto out = tokenizer.decode(parent.wait(1ms, done), true);
        check(done && parent.error().empty(), "remote CODE plan must succeed cleanly");
        check(remote_calls == 1, "remote_planner must be called once");
        check(seen_url == "http://192.168.1.50:8080/v1/chat/completions", "planner_url mismatch");
        check(seen_model == "qwen3-coder-30b-a3b", "planner_model must be passed through verbatim");
        check(seen_user == "Build a minimal HTML page", "user_prompt mismatch");
        check(seen_planner_prompt.find("CODE") != std::string::npos, "planner_prompt must contain v2 prompt");
        check(seen_cap > 0, "planner max_tokens cap must be positive");
        check(out.find("body { margin: 0; }") != std::string::npos &&
              out.find("document.body.textContent = 'hi';") != std::string::npos,
              "stitched output must contain both CODE unit bodies");
        check(extra_value(parent.stats(), "skeleton_plan_class") == "contract",
              "remote CODE plan must record skeleton_plan_class=contract");
        check(extra_value(parent.stats(), "skeleton_branches") == "2",
              "remote CODE plan must record 2 branches");
    }

    // 2. Remote planner returns error, invalid plan, or plan_class mismatch ->
    //    cleanly falls back to local planner without failing the request.
    for (const int mode_case : {0, 1, 2}) {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Write two helpers", false);
        request.max_tokens = 2048;
        request.stop_tokens = {0};

        int remote_calls = 0;
        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, ""};
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        runner.plan_class = PlanClassHint::code;
        runner.planner_url = "http://192.168.1.50:8080/v1/chat/completions";
        runner.planner_model = "remote-fallback-model";
        runner.remote_planner = [&](std::string_view,
                                    std::string_view model,
                                    std::string_view,
                                    std::string_view,
                                    std::uint32_t) -> RemotePlanReply {
            ++remote_calls;
            check(model == "remote-fallback-model", "planner_model must be passed on fallback cases too");
            RemotePlanReply r;
            if (mode_case == 0) {
                r.ok = false;
                r.error = "connection_refused";
            } else if (mode_case == 1) {
                r.ok = true;
                r.tokens = 5;
                r.content = "GARBAGE_NOT_A_PLAN";
            } else {
                r.ok = true;
                r.tokens = 15;
                r.content = "LIST\n1|Part A\n1|Part B\nEND\n"; // mismatch vs PlanClassHint::code
            }
            return r;
        };

        std::jthread worker([&] { runner.run(request, parent, "remote-fallback"); });

        // Local planner MUST be submitted as fallback.
        auto local_plan = queue.take(true).value();
        const auto local_prompt = tokenizer.decode(local_plan.job.prompt, false);
        check(local_prompt.find("Do not answer yet.") != std::string::npos,
              "fallback must invoke local v2 planner");
        local_plan.job.on_tokens(tokenizer.encode(
            "CODE\n@@FILE app.js\n@@UNIT a|2|Helper A\n@@UNIT b|1|Helper B\nEND\n", false));
        queue.finish(local_plan, {});

        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        b0.job.on_tokens(tokenizer.encode("function a() { return 1; }\n```", false));
        queue.finish(b0, {});
        b1.job.on_tokens(tokenizer.encode("function b() { return 2; }\n```", false));
        queue.finish(b1, {});
        worker.join();

        bool done = false;
        const auto out = tokenizer.decode(parent.wait(1ms, done), true);
        check(done && parent.error().empty(), "remote fallback to local planner must succeed");
        check(remote_calls == 1, "remote_planner must be attempted once before local fallback");
        check(out.find("function a()") != std::string::npos &&
              out.find("function b()") != std::string::npos,
              "local fallback must produce stitched CODE output");
    }
}
} // namespace

void test_family_context_and_output_isolation() {
    struct SafeContext final : GenerationContext {
        int tag = 42;
        bool skeleton_safe() const noexcept override { return true; }
    };
    // 1) Parallel branches: child jobs clear job.output and preserve job.family_context;
    //    parent output->consume_tokens sees ONLY final emitted tokens (thought + ordered branches).
    {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        auto ctx = std::make_shared<SafeContext>();
        auto out = std::make_shared<GenerationOutput>();
        out->skeleton_safe = true;
        Ids consumed;
        out->consume_tokens = [&](std::span<const std::uint32_t> ids) {
            consumed.insert(consumed.end(), ids.begin(), ids.end());
            return true;
        };
        parent.attach_output(out);
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 512;
        request.stop_tokens = {0};
        request.family_context = ctx;
        request.output = out;
        SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, "!"};
        std::jthread worker([&] { runner.run(request, parent, "ctx-iso"); });
        auto plan = queue.take(true).value();
        check(!plan.job.output, "planner child must clear job.output");
        check(plan.job.family_context == ctx, "planner child must preserve skeleton_safe family_context");
        const auto make_stats = [](std::size_t prompt, std::size_t gen) {
            GenerationStats s;
            s.prompt_tokens = prompt;
            s.generated_tokens = gen;
            s.finish = "stop";
            return s;
        };
        plan.job.on_tokens(tokenizer.encode("T![\"A\",\"B\"]", false));
        queue.finish(plan, make_stats(plan.job.prompt.size(), 11));
        std::vector<TakenJob> children;
        for (int i = 0; i < 2; ++i) {
            auto c = queue.take(true).value();
            check(!c.job.output, "branch child must clear job.output");
            check(c.job.family_context == ctx, "branch child must preserve skeleton_safe family_context");
            children.push_back(std::move(c));
        }
        // Finish branch 1 before branch 0 to verify ordered delivery to output->consume_tokens.
        children[1].job.on_tokens(Ids{'2', 0});
        queue.finish(children[1], make_stats(children[1].job.prompt.size(), 2));
        children[0].job.on_tokens(Ids{'1', 0});
        queue.finish(children[0], make_stats(children[0].job.prompt.size(), 2));
        worker.join();
        bool done = false;
        const auto emitted = parent.wait(100ms, done);
        check(done && parent.error().empty(), "ctx-iso parent must finish cleanly");
        check(emitted == (Ids{'T', '!', '1', '2'}), "ctx-iso emitted ids mismatch");
        check(consumed == emitted, "output->consume_tokens must see exact emitted ids and never planner outline");
    }
    // 2) Single-job fallback: fallback child clears job.output so consume_tokens is invoked once.
    {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        auto ctx = std::make_shared<SafeContext>();
        auto out = std::make_shared<GenerationOutput>();
        out->skeleton_safe = true;
        Ids consumed;
        out->consume_tokens = [&](std::span<const std::uint32_t> ids) {
            consumed.insert(consumed.end(), ids.begin(), ids.end());
            return true;
        };
        parent.attach_output(out);
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 512;
        request.stop_tokens = {0};
        request.family_context = ctx;
        request.output = out;
        SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, "!", nullptr, 512, SkeletonMode::automatic};
        std::jthread worker([&] { runner.run(request, parent, "ctx-fb"); });
        auto plan = queue.take(true).value();
        check(!plan.job.output && plan.job.family_context == ctx, "fallback planner child isolation");
        const auto make_stats = [](std::size_t prompt, std::size_t gen) {
            GenerationStats s;
            s.prompt_tokens = prompt;
            s.generated_tokens = gen;
            s.finish = "stop";
            return s;
        };
        plan.job.on_tokens(tokenizer.encode("T![]", false));
        queue.finish(plan, make_stats(plan.job.prompt.size(), 4));
        auto fb = queue.take(true).value();
        check(!fb.job.output, "fallback child must clear job.output");
        check(fb.job.family_context == ctx, "fallback child must preserve family_context");
        fb.job.on_tokens(Ids{'O', 'K'});
        queue.finish(fb, make_stats(fb.job.prompt.size(), 2));
        worker.join();
        bool done = false;
        const auto emitted = parent.wait(100ms, done);
        check(done && parent.error().empty(), "fallback parent must finish cleanly");
        check(emitted == (Ids{'O', 'K'}), "fallback emitted ids mismatch");
        check(consumed == emitted, "fallback consume_tokens must run exactly once");
    }
}

void test_stable_prefix_and_cached_tokens_aggregation() {
    // 1. Local warm planner + warm branches: planner and branches preserve caller's
    //    stable_prefix (for cross-request disk-root reuse) and carry ephemeral_prefix
    //    == request.prompt.size() (for RAM-only intra-request sharing); parent stats
    //    keep planner hit clamped to prompt_tokens while engine_extra aggregates branch cache hits.
    {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("System prompt + user question about two topics", false);
        const auto expected_prefix = static_cast<std::uint32_t>(request.prompt.size());
        request.stable_prefix = 6; // Caller's system+tools prefix must stay intact for disk-root reuse.
        request.max_tokens = 1024;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, ""};
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        runner.plan_class = PlanClassHint::code;

        std::jthread worker([&] { runner.run(request, parent, "cache-local-warm"); });

        auto plan = queue.take(true).value();
        check(plan.job.stable_prefix == 6U,
              "planner must preserve caller stable_prefix (not overwrite with unique user prompt)");
        check(plan.job.ephemeral_prefix == expected_prefix,
              "planner must receive ephemeral_prefix == request.prompt.size()");
        const std::string code_plan =
            "CODE\n"
            "=Keep minimal.\n"
            "@@FILE index.html\n"
            "<html><style>\n"
            "@@UNIT css|1|Styles\n"
            "</style><script>\n"
            "@@UNIT js|2|Script\n"
            "</script></html>\n"
            "END\n";
        plan.job.on_tokens(tokenizer.encode(code_plan, false));
        GenerationStats planner_stats;
        planner_stats.prompt_tokens = plan.job.prompt.size();
        planner_stats.cached_tokens = expected_prefix + 4; // Larger than request.prompt -> parent clamps to prompt_tokens.
        planner_stats.finish = "stop";
        queue.finish(plan, planner_stats);

        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        check(b0.job.stable_prefix == 6U && b1.job.stable_prefix == 6U,
              "CODE branches must preserve caller stable_prefix");
        check(b0.job.ephemeral_prefix == expected_prefix,
              "first CODE branch must receive ephemeral_prefix == request.prompt.size()");
        check(b1.job.ephemeral_prefix == expected_prefix,
              "second CODE branch must receive ephemeral_prefix == request.prompt.size()");

        b0.job.on_tokens(tokenizer.encode("console.log('ok');\n```", false));
        GenerationStats b0_stats;
        b0_stats.prompt_tokens = b0.job.prompt.size();
        b0_stats.cached_tokens = 40;
        b0_stats.finish = "stop";
        queue.finish(b0, b0_stats);

        b1.job.on_tokens(tokenizer.encode("body { color: #111; }\n```", false));
        GenerationStats b1_stats;
        b1_stats.prompt_tokens = b1.job.prompt.size();
        b1_stats.cached_tokens = 55;
        b1_stats.finish = "stop";
        queue.finish(b1, b1_stats);

        worker.join();
        bool done = false;
        (void)parent.wait(1ms, done);
        check(done && parent.error().empty(), "warm local CODE plan must succeed");
        const auto st = parent.stats();
        check(st.cached_tokens == expected_prefix,
              "parent cached_tokens must clamp warm planner hit to prompt_tokens");
        check(extra_value(st, "skeleton_planner_cached_tokens") == std::to_string(expected_prefix + 4U),
              "skeleton_planner_cached_tokens must record raw planner cache hit");
        check(extra_value(st, "skeleton_branch_cached_tokens") == "95",
              "skeleton_branch_cached_tokens must sum all completed branch cache hits");
    }

    // 2. Remote planner (no local planner job) + warm branches:
    //    parent cached_tokens reflects branch cache hit (clamped to prompt_tokens)
    //    and engine_extra sums branch cache hits; retry preserves stable_prefix.
    {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Build a minimal dashboard", false);
        const auto expected_prefix = static_cast<std::uint32_t>(request.prompt.size());
        request.max_tokens = 1024;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, ""};
        runner.mode = SkeletonMode::on;
        runner.plan_v2 = true;
        runner.plan_class = PlanClassHint::code;
        runner.planner_url = "http://127.0.0.1:8080/v1/chat/completions";
        runner.planner_model = "remote-planner";
        runner.remote_planner = [&](std::string_view, std::string_view, std::string_view,
                                    std::string_view, std::uint32_t) {
            RemotePlanReply r;
            r.ok = true;
            r.tokens = 20;
            r.elapsed_ms = 5.0;
            r.content =
                "CODE\n"
                "=Minimal.\n"
                "@@FILE app.html\n"
                "<style>\n@@UNIT css|1|Styles\n</style>\n"
                "<script>\n@@UNIT js|2|Logic\n</script>\n"
                "END\n";
            return r;
        };

        std::jthread worker([&] { runner.run(request, parent, "cache-remote-warm"); });

        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        check(b0.job.stable_prefix == 0U && b1.job.stable_prefix == 0U,
              "remote-planned branches must not synthesize disk-root stable_prefix");
        check(b0.job.ephemeral_prefix == expected_prefix && b1.job.ephemeral_prefix == expected_prefix,
              "remote-planned branches must receive ephemeral_prefix == request.prompt.size()");

        // Transient error on b0 triggers retry; retried job must preserve stable_prefix and ephemeral_prefix.
        queue.finish(b0, {}, "transient");
        auto b0_retry = queue.take(true).value();
        check(b0_retry.job.stable_prefix == 0U && b0_retry.job.ephemeral_prefix == expected_prefix,
              "retried branch must preserve stable_prefix and ephemeral_prefix");

        b0_retry.job.on_tokens(tokenizer.encode("const x = 1;\n```", false));
        GenerationStats s0;
        s0.cached_tokens = 18;
        s0.finish = "stop";
        queue.finish(b0_retry, s0);

        b1.job.on_tokens(tokenizer.encode("body { margin: 0; }\n```", false));
        GenerationStats s1;
        s1.cached_tokens = 22;
        s1.finish = "stop";
        queue.finish(b1, s1);

        worker.join();
        bool done = false;
        (void)parent.wait(1ms, done);
        check(done && parent.error().empty(), "remote warm CODE plan must succeed");
        const auto st = parent.stats();
        check(st.cached_tokens == 22,
              "remote-planned parent cached_tokens must reflect max branch hit clamped to prompt_tokens");
        check(extra_value(st, "skeleton_branch_cached_tokens") == "40",
              "remote-planned skeleton_branch_cached_tokens must sum completed branch hits");
        check(extra_value(st, "skeleton_planner_cached_tokens").empty(),
              "remote-planned request must omit skeleton_planner_cached_tokens");
    }

    // 3. Zero branch cache hits: backwards compatibility (cached_tokens == 0, extra omitted).
    {
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare two concepts", false);
        request.max_tokens = 512;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
        std::jthread worker([&] { runner.run(request, parent, "cache-zero-compat"); });

        auto plan = queue.take(true).value();
        check(plan.job.stable_prefix == 0U && plan.job.ephemeral_prefix == request.prompt.size(),
              "v1 planner must keep stable_prefix=0 and set ephemeral_prefix == request.prompt.size()");
        plan.job.on_tokens(tokenizer.encode(R"(["Alpha","Beta"])", false));
        queue.finish(plan, {});

        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        check(b0.job.stable_prefix == 0U && b1.job.stable_prefix == 0U &&
                  b0.job.ephemeral_prefix == request.prompt.size() &&
                  b1.job.ephemeral_prefix == request.prompt.size(),
              "v1 branches must keep stable_prefix=0 and set ephemeral_prefix == request.prompt.size()");
        b0.job.on_tokens(Ids{'A', 0});
        queue.finish(b0, {});
        b1.job.on_tokens(Ids{'B', 0});
        queue.finish(b1, {});

        worker.join();
        bool done = false;
        (void)parent.wait(1ms, done);
        check(done && parent.error().empty(), "zero-cache v1 plan must succeed");
        const auto st = parent.stats();
        check(st.cached_tokens == 0, "zero-cache request must report cached_tokens == 0");
        check(extra_value(st, "skeleton_branch_cached_tokens").empty(),
              "zero branch cache hits must omit skeleton_branch_cached_tokens");
        check(extra_value(st, "skeleton_planner_cached_tokens").empty(),
              "zero planner cache hits must omit skeleton_planner_cached_tokens");
    }
}

void test_sot_v2_scale_up_plumbing() {
    struct ScopedEnv {
        std::string name;
        bool had = false;
        std::string prev;
        static void assign(const char* k, const char* v) {
#ifdef _WIN32
            ::_putenv_s(k, v ? v : "");
#else
            if (v) ::setenv(k, v, 1);
            else ::unsetenv(k);
#endif
        }
        ScopedEnv(const char* k, const char* v) : name(k) {
            if (const char* cur = strix::envcfg::lookup_unrecorded(k)) {
                had = true;
                prev = cur;
            }
            assign(k, v);
        }
        ~ScopedEnv() { assign(name.c_str(), had ? prev.c_str() : nullptr); }
    };

    // 1. Default max sections and STRIX_SOT_MAX_SECTIONS env var bounds.
    {
        const ScopedEnv clear("STRIX_SOT_MAX_SECTIONS", nullptr);
        check(SkeletonOrchestrator::configured_default_max_sections() == SkeletonOrchestrator::kDefaultMaxSections,
              "default max sections should be kDefaultMaxSections (8) when unset");
    }
    {
        const ScopedEnv set24("STRIX_SOT_MAX_SECTIONS", "24");
        check(SkeletonOrchestrator::configured_default_max_sections() == 24U,
              "STRIX_SOT_MAX_SECTIONS=24 should resolve to 24");
    }
    {
        const ScopedEnv set32("STRIX_SOT_MAX_SECTIONS", "32");
        check(SkeletonOrchestrator::configured_default_max_sections() == 32U,
              "STRIX_SOT_MAX_SECTIONS=32 should resolve to 32");
    }
    for (const char* bad : {"1", "33", "abc"}) {
        const ScopedEnv bad_env("STRIX_SOT_MAX_SECTIONS", bad);
        bool threw = false;
        try {
            (void)SkeletonOrchestrator::configured_default_max_sections();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "invalid STRIX_SOT_MAX_SECTIONS should throw");
    }

    // 2. End-to-end auto scale-up via STRIX_SOT_MAX_SECTIONS=24 with slots=32.
    {
        const ScopedEnv set24("STRIX_SOT_MAX_SECTIONS", "24");
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 8192;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 32768, 32, ""};
        runner.plan_v2 = true;
        runner.mode = SkeletonMode::on;
        runner.plan_class = PlanClassHint::list;
        std::jthread worker([&] { runner.run(request, parent, "scale-24"); });
        auto plan = queue.take(true).value();
        const std::string prompt_text = tokenizer.decode(plan.job.prompt, false);
        check(prompt_text.find("2 to 24 lines") != std::string::npos,
              "STRIX_SOT_MAX_SECTIONS=24 should propagate 24 to v2 LIST planner prompt");
        std::string outline = "LIST\n";
        for (int i = 0; i < 24; ++i) {
            outline += "1|Part " + std::to_string(i + 1) + "\n";
        }
        outline += "END\n";
        plan.job.on_tokens(tokenizer.encode(outline, false));
        queue.finish(plan, {});
        for (int i = 0; i < 24; ++i) {
            auto branch = queue.take(true).value();
            branch.job.on_tokens(tokenizer.encode("X", false));
            queue.finish(branch, {});
        }
        bool done = false;
        Ids out;
        while (!done) {
            auto ids = parent.wait(100ms, done);
            out.insert(out.end(), ids.begin(), ids.end());
        }
        worker.join();
        check(parent.error().empty() && out.size() == 24U,
              "24-unit auto scale-up should emit all 24 branches");
    }

    // 3. resolve_max_shell_bytes auto-scaling and explicit / env overrides.
    {
        const ScopedEnv clear("STRIX_SOT_MAX_SHELL_BYTES", nullptr);
        check(SkeletonOrchestrator::resolve_max_shell_bytes(0, 4) == kDefaultMaxShellBytes,
              "<=8 units auto max_shell_bytes should stay kDefaultMaxShellBytes (1536)");
        check(SkeletonOrchestrator::resolve_max_shell_bytes(0, 16) == 4096U,
              "16 units auto max_shell_bytes should scale to 4096");
        check(SkeletonOrchestrator::resolve_max_shell_bytes(0, 32) == 8192U,
              "32 units auto max_shell_bytes should scale to 8192");
        check(SkeletonOrchestrator::resolve_max_shell_bytes(0, 128) == kMaxShellBytesCap,
              "auto max_shell_bytes should cap at kMaxShellBytesCap");
        check(SkeletonOrchestrator::resolve_max_shell_bytes(6000, 4) == 6000U,
              "explicit max_shell_bytes should override default");
        check(SkeletonOrchestrator::resolve_max_shell_bytes(999999, 4) == kMaxShellBytesCap,
              "explicit max_shell_bytes should clamp at kMaxShellBytesCap");
    }
    {
        const ScopedEnv set_shell("STRIX_SOT_MAX_SHELL_BYTES", "4096");
        check(SkeletonOrchestrator::resolve_max_shell_bytes(0, 4) == 4096U,
              "STRIX_SOT_MAX_SHELL_BYTES=4096 should override auto");
    }

    // 4. End-to-end CODE contract preserves >1536B shell when runner.max_shell_bytes=4096.
    {
        const ScopedEnv clear("STRIX_SOT_MAX_SHELL_BYTES", nullptr);
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = {'Q'};
        request.max_tokens = 4096;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 16384, 4, ""};
        runner.plan_v2 = true;
        runner.mode = SkeletonMode::on;
        runner.plan_class = PlanClassHint::code;
        runner.max_shell_bytes = 4096;
        std::jthread worker([&] { runner.run(request, parent, "shell-4096"); });
        auto plan = queue.take(true).value();
        std::string large_shell = "CODE\n@@FILE app.js\n";
        for (int i = 0; i < 40; ++i) {
            large_shell += "const CONST_LINE_" + std::to_string(i) + " = '0123456789abcdef0123456789abcdef';\n";
        }
        large_shell += "const TAIL_MARKER = 42;\n";
        large_shell += "@@UNIT u1|4|fn1()\n@@UNIT u2|4|fn2()\nEND\n";
        plan.job.on_tokens(tokenizer.encode(large_shell, false));
        queue.finish(plan, {});
        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        const std::string p0 = tokenizer.decode(b0.job.prompt, false);
        check(p0.find("const TAIL_MARKER = 42;") != std::string::npos,
              "configured max_shell_bytes=4096 should preserve shell beyond 1536 bytes");
        b0.job.on_tokens(tokenizer.encode("function fn1() { return 1; }\n```", false));
        b1.job.on_tokens(tokenizer.encode("function fn2() { return 2; }\n```", false));
        queue.finish(b0, {});
        queue.finish(b1, {});
        bool done = false;
        while (!done) (void)parent.wait(100ms, done);
        worker.join();
        check(parent.error().empty(), "large-shell CODE run should succeed");
    }
}

void test_sot_v2_tail_anti_collapse() {
    struct ScopedEnv {
        std::string name;
        bool had = false;
        std::string prev;
        static void assign(const char* k, const char* v) {
#ifdef _WIN32
            ::_putenv_s(k, v ? v : "");
#else
            if (v) ::setenv(k, v, 1);
            else ::unsetenv(k);
#endif
        }
        ScopedEnv(const char* k, const char* v) : name(k) {
            if (const char* cur = strix::envcfg::lookup_unrecorded(k)) {
                had = true;
                prev = cur;
            }
            assign(k, v);
        }
        ~ScopedEnv() { assign(name.c_str(), had ? prev.c_str() : nullptr); }
    };

    // 1. Default STRIX_SOT_CONTRACT_HEADROOM_PCT is 200 (conservative 2x) and honors valid overrides.
    {
        const ScopedEnv clear("STRIX_SOT_CONTRACT_HEADROOM_PCT", nullptr);
        check(SkeletonOrchestrator::configured_contract_headroom_pct() == 200U,
              "default STRIX_SOT_CONTRACT_HEADROOM_PCT should be 200");
    }
    {
        const ScopedEnv set125("STRIX_SOT_CONTRACT_HEADROOM_PCT", "125");
        check(SkeletonOrchestrator::configured_contract_headroom_pct() == 125U,
              "STRIX_SOT_CONTRACT_HEADROOM_PCT=125 should resolve to 125");
    }
    for (const char* bad : {"50", "99", "401", "abc"}) {
        const ScopedEnv bad_env("STRIX_SOT_CONTRACT_HEADROOM_PCT", bad);
        bool threw = false;
        try {
            (void)SkeletonOrchestrator::configured_contract_headroom_pct();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "out-of-range STRIX_SOT_CONTRACT_HEADROOM_PCT should throw");
    }

    // 2. End-to-end CODE contract run with STRIX_SOT_CONTRACT_HEADROOM_PCT=125 bounds straggler max_tokens
    //    and records skeleton_tail_ms when draining the final branch.
    {
        const ScopedEnv set125("STRIX_SOT_CONTRACT_HEADROOM_PCT", "125");
        Bytes tokenizer;
        GenerationQueue queue(8);
        SkeletonOrchestrator sot{queue, tokenizer, 8192, 4, ""};
        sot.mode = SkeletonMode::on;
        sot.plan_v2 = true;
        sot.plan_class = PlanClassHint::code;
        GenerationJob req;
        req.prompt = tokenizer.encode("Write two small JS helpers.", false);
        req.max_tokens = 1200;
        GenerationTicket parent;
        std::thread worker([&] { sot.run(req, parent, "tail-cap-125"); });

        auto plan = queue.take(true).value();
        const std::string plan_text =
            "CODE\n@@FILE app.js\n@@UNIT u1|4|fn1()\n@@UNIT u2|4|fn2()\nEND\n";
        plan.job.on_tokens(tokenizer.encode(plan_text, false));
        queue.finish(plan, {});

        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        // Budget after planner (~60 tok) is ~1140; equal split ~570 per unit.
        // At 125%, max_tokens should be ceil(570 * 125 / 100) ~= 713, strictly below the 200% (~1140) cap.
        check(b0.job.max_tokens < 800 && b1.job.max_tokens < 800,
              "STRIX_SOT_CONTRACT_HEADROOM_PCT=125 should bound contract unit max_tokens below 2x");
        b0.job.on_tokens(tokenizer.encode("function fn1() { return 1; }\n```", false));
        queue.finish(b0, {});
        std::this_thread::sleep_for(5ms);
        b1.job.on_tokens(tokenizer.encode("function fn2() { return 2; }\n```", false));
        queue.finish(b1, {});

        bool done = false;
        while (!done) (void)parent.wait(100ms, done);
        worker.join();
        check(parent.error().empty(), "tail anti-collapse CODE run should succeed");
        const auto tail_ms_str = extra_value(parent.stats(), "skeleton_tail_ms");
        check(!tail_ms_str.empty() && std::stod(tail_ms_str) > 0.0,
              "tail anti-collapse CODE run should record positive skeleton_tail_ms");
    }
}

void test_sot_v2_planner_latency_cut() {
    struct ScopedEnv {
        std::string name;
        bool had = false;
        std::string prev;
        static void assign(const char* k, const char* v) {
#ifdef _WIN32
            ::_putenv_s(k, v ? v : "");
#else
            if (v) ::setenv(k, v, 1);
            else ::unsetenv(k);
#endif
        }
        ScopedEnv(const char* k, const char* v) : name(k) {
            if (const char* cur = strix::envcfg::lookup_unrecorded(k)) {
                had = true;
                prev = cur;
            }
            assign(k, v);
        }
        ~ScopedEnv() { assign(name.c_str(), had ? prev.c_str() : nullptr); }
    };

    // 1. Invalid env var values fail loudly.
    {
        const ScopedEnv bad_think("STRIX_SOT_PLANNER_THINK_MAX_TOKENS", "5000");
        const ScopedEnv clear_stream("STRIX_SOT_STREAM_DISPATCH", nullptr);
        GenerationQueue queue;
        ControlThinkTokenizer tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare A and B", false);
        request.max_tokens = 1024;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, "</think>"};
        runner.plan_v2 = true;
        runner.mode = SkeletonMode::on;
        runner.run(request, parent, "bad-think-cap");
        check(!parent.error().empty(), "out-of-range STRIX_SOT_PLANNER_THINK_MAX_TOKENS must fail");
    }
    {
        const ScopedEnv clear_think("STRIX_SOT_PLANNER_THINK_MAX_TOKENS", nullptr);
        const ScopedEnv bad_stream("STRIX_SOT_STREAM_DISPATCH", "maybe");
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare A and B", false);
        request.max_tokens = 1024;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
        runner.plan_v2 = true;
        runner.mode = SkeletonMode::on;
        runner.run(request, parent, "bad-stream-flag");
        check(!parent.error().empty(), "invalid STRIX_SOT_STREAM_DISPATCH must fail");
    }

    // 2. STRIX_SOT_PLANNER_THINK_MAX_TOKENS=0: pre-closes thinking in planner prompt,
    // engages VerdictTrieHistory immediately on token 0, emits </think> before content,
    // and keeps LIST branch prefix identical to planner_job.prompt + outline.
    {
        const ScopedEnv no_think("STRIX_SOT_PLANNER_THINK_MAX_TOKENS", "0");
        const ScopedEnv no_stream("STRIX_SOT_STREAM_DISPATCH", nullptr);
        GenerationQueue queue;
        ControlThinkTokenizer tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare A and B", false);
        request.max_tokens = 1024;
        request.stop_tokens = {0};
        auto metrics = std::make_shared<LoopMetrics>();
        request.sampling.history = std::make_shared<ThinkingLoopGuard>(
            ControlThinkTokenizer::kClose, 256U, metrics);
        std::shared_ptr<strix::SamplingHistory> published;
        SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, "</think>", &published};
        runner.plan_v2 = true;
        runner.mode = SkeletonMode::on;
        runner.plan_class = PlanClassHint::list;

        std::jthread worker([&] { runner.run(request, parent, "planner-think-off"); });
        auto plan = queue.take(true).value();
        check(!plan.job.prompt.empty() && plan.job.prompt.back() == ControlThinkTokenizer::kClose,
              "think_max=0 must seed reasoning_end token at end of planner prompt");
        check(plan.job.sampling.history != nullptr, "think_max=0 must still attach VerdictTrieHistory");
        // Token 0 patch must immediately guide toward "\nLIST\n" (force '\n') without awaiting </think>.
        const auto p0 = plan.job.sampling.history->patch();
        check(p0.force == static_cast<std::uint32_t>('\n'),
              "think_max=0 VerdictTrieHistory must activate immediately on token 0");
        const std::string outline = "\nLIST\n1|Alpha\n1|Beta\nEND\n";
        const auto outline_ids = tokenizer.encode(outline, false);
        plan.job.on_tokens(outline_ids);
        queue.finish(plan, {});

        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        // LIST shared prefix must start with planner_job.prompt + outline_ids (exact KV prefix match).
        Ids expected_prefix = plan.job.prompt;
        expected_prefix.insert(expected_prefix.end(), outline_ids.begin(), outline_ids.end());
        check(b0.job.fork_frontier && *b0.job.fork_frontier == expected_prefix.size() &&
                  b0.job.prompt.size() > expected_prefix.size() &&
                  std::equal(expected_prefix.begin(), expected_prefix.end(), b0.job.prompt.begin()),
              "think_max=0 LIST branch prefix must match planner_job.prompt + outline");
        b0.job.on_tokens(tokenizer.encode("A-body", false));
        b1.job.on_tokens(tokenizer.encode("B-body", false));
        queue.finish(b0, {});
        queue.finish(b1, {});
        worker.join();
        bool done = false;
        const auto out = parent.wait(1ms, done);
        check(done && parent.error().empty(), "think_max=0 run must succeed");
        check(!out.empty() && out.front() == ControlThinkTokenizer::kClose,
              "think_max=0 must emit reasoning_end marker before branch output");
        const auto emitted_text = tokenizer.decode(out, true);
        check(emitted_text == "A-bodyB-body", "think_max=0 emitted content mismatch");
        check(extra_value(parent.stats(), "skeleton_early_dispatched").empty(),
              "stream_dispatch unset must not report skeleton_early_dispatched");
    }

    // 3. STRIX_SOT_PLANNER_THINK_MAX_TOKENS=3: forces reasoning_end after 3 thinking tokens,
    // preserves state across preview(), and then enters VerdictTrieHistory.
    {
        const ScopedEnv cap_think("STRIX_SOT_PLANNER_THINK_MAX_TOKENS", "3");
        const ScopedEnv no_stream("STRIX_SOT_STREAM_DISPATCH", nullptr);
        GenerationQueue queue;
        ControlThinkTokenizer tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare A and B", false);
        request.max_tokens = 1024;
        request.stop_tokens = {0};
        // Intentionally leave request.sampling.history null to verify cap works standalone too.
        SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, "</think>"};
        runner.plan_v2 = true;
        runner.mode = SkeletonMode::on;
        runner.plan_class = PlanClassHint::list;

        std::jthread worker([&] { runner.run(request, parent, "planner-think-cap3"); });
        auto plan = queue.take(true).value();
        check(!plan.job.prompt.empty() && plan.job.prompt.back() != ControlThinkTokenizer::kClose,
              "think_max=3 must not pre-close reasoning in prompt");
        auto hist = plan.job.sampling.history;
        check(hist != nullptr, "think_max=3 must install VerdictTrieHistory");
        for (int i = 0; i < 3; ++i) {
            check(hist->patch().force == UINT32_MAX, "think_max=3 must not force before cap");
            hist->commit(static_cast<std::uint32_t>('a' + i));
        }
        check(hist->patch().force == ControlThinkTokenizer::kClose,
              "think_max=3 must force reasoning_end exactly at cap");
        // preview() must preserve think_cap_ and think_tokens_.
        auto pv = hist->preview();
        check(pv && pv->patch().force == ControlThinkTokenizer::kClose,
              "think_max=3 preview() must preserve forced close state");
        hist->commit(ControlThinkTokenizer::kClose);
        check(hist->patch().force == static_cast<std::uint32_t>('\n'),
              "after forced close, VerdictTrieHistory must guide verdict token");

        Ids plan_out = {'a', 'b', 'c', ControlThinkTokenizer::kClose};
        const auto rest = tokenizer.encode("\nLIST\n1|One\n1|Two\nEND\n", false);
        plan_out.insert(plan_out.end(), rest.begin(), rest.end());
        plan.job.on_tokens(plan_out);
        queue.finish(plan, {});

        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        b0.job.on_tokens(tokenizer.encode("1", false));
        b1.job.on_tokens(tokenizer.encode("2", false));
        queue.finish(b0, {});
        queue.finish(b1, {});
        worker.join();
        check(parent.error().empty(), "think_max=3 run must succeed");
    }

    // 4. STRIX_SOT_STREAM_DISPATCH=1: dispatches LIST branches before END while reserving 1 slot
    // for the active planner, keeps total budgets within request.max_tokens, and streams in order.
    {
        const ScopedEnv clear_think("STRIX_SOT_PLANNER_THINK_MAX_TOKENS", nullptr);
        const ScopedEnv stream_on("STRIX_SOT_STREAM_DISPATCH", "1");
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 3 systems", false);
        request.max_tokens = 1024;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 4096, 3, ""};
        runner.plan_v2 = true;
        runner.mode = SkeletonMode::on;
        runner.plan_class = PlanClassHint::list;

        std::jthread worker([&] { runner.run(request, parent, "stream-dispatch-ok"); });
        auto plan = queue.take(true).value();
        // Stream header + decision + unit 0 WITHOUT END.
        plan.job.on_tokens(tokenizer.encode("LIST\n=Stay concise\n1|Part 1\n", false));
        // Branch 0 must arrive in the queue BEFORE END is emitted!
        auto b0 = queue.take(true).value();
        const std::string b0_prompt = tokenizer.decode(b0.job.prompt, false);
        check(b0_prompt.find("Part 1") != std::string::npos &&
                  b0_prompt.find("Stay concise") != std::string::npos,
              "early-dispatched branch 0 must carry opening and decisions");
        // Stream unit 1 and unit 2 WITHOUT END. With slots=3, max early inflight = slots - 1 = 2.
        plan.job.on_tokens(tokenizer.encode("1|Part 2\n1|Part 3\n", false));
        auto b1 = queue.take(true).value();
        check(tokenizer.decode(b1.job.prompt, false).find("Part 2") != std::string::npos,
              "early-dispatched branch 1 must arrive before END");
        // Give orchestrator a moment and verify branch 2 was NOT dispatched before END (planner holds slot 3).
        std::this_thread::sleep_for(25ms);
        check(!queue.take(false).has_value(),
              "stream dispatch must reserve 1 slot for the running planner (max slots-1 early)");
        // Early branches can already finish generating while planner is still running!
        b1.job.on_tokens(tokenizer.encode("[B1]", false));
        queue.finish(b1, {});
        b0.job.on_tokens(tokenizer.encode("[B0]", false));
        queue.finish(b0, {});
        // Now planner emits END.
        plan.job.on_tokens(tokenizer.encode("END\n", false));
        queue.finish(plan, {});

        // Branch 2 is dispatched post-END.
        auto b2 = queue.take(true).value();
        check(tokenizer.decode(b2.job.prompt, false).find("Part 3") != std::string::npos,
              "remaining branch 2 must be dispatched after END");
        const std::size_t spent = std::string("LIST\n=Stay concise\n1|Part 1\n1|Part 2\n1|Part 3\nEND\n").size();
        check(b0.job.max_tokens + b1.job.max_tokens + b2.job.max_tokens <= request.max_tokens - spent,
              "early + post-END branch budgets must never exceed remaining request budget");
        // Ensure tail regime spans measurable wall time after early branches drain.
        std::this_thread::sleep_for(5ms);
        b2.job.on_tokens(tokenizer.encode("[B2]", false));
        queue.finish(b2, {});

        worker.join();
        bool done = false;
        const auto out = parent.wait(1ms, done);
        check(done && parent.error().empty(), "stream-dispatched run must succeed");
        check(tokenizer.decode(out, false) == "[B0][B1][B2]",
              "stream-dispatched branches must still emit in strict index order");
        check(extra_value(parent.stats(), "skeleton_early_dispatched") == "2",
              "expected skeleton_early_dispatched=2");
        const std::string tail_ms_str = extra_value(parent.stats(), "skeleton_tail_ms");
        check(!tail_ms_str.empty() && std::stod(tail_ms_str) > 0.0,
              "expected skeleton_tail_ms > 0 when early_dispatched > 0");
    }

    // 5. STRIX_SOT_STREAM_DISPATCH=1 fallback safety: if planner fails after early-dispatching
    // branch 0, branch 0 is cancelled cleanly and single() fallback runs with zero leaked output.
    {
        const ScopedEnv clear_think("STRIX_SOT_PLANNER_THINK_MAX_TOKENS", nullptr);
        const ScopedEnv stream_on("STRIX_SOT_STREAM_DISPATCH", "1");
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare two items", false);
        request.max_tokens = 1024;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 4096, 4, ""};
        runner.plan_v2 = true;
        runner.mode = SkeletonMode::on;
        runner.plan_class = PlanClassHint::list;

        std::jthread worker([&] { runner.run(request, parent, "stream-dispatch-fallback"); });
        auto plan = queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("LIST\n1|Alpha\n", false));
        auto b0 = queue.take(true).value();
        // Planner now emits invalid line (missing '|').
        plan.job.on_tokens(tokenizer.encode("broken line without separator\n", false));
        queue.finish(plan, {});

        // Fallback single() job arrives; early branch 0 must have been cancelled.
        auto fallback = queue.take(true).value();
        check(b0.ticket->cancelled(), "early branch must be cancelled on planner parse failure");
        queue.finish(b0, {});
        check(fallback.job.prompt == request.prompt && !fallback.job.fork_frontier,
              "fallback must run original raw prompt");
        fallback.job.on_tokens(tokenizer.encode("FALLBACK", false));
        queue.finish(fallback, {});

        worker.join();
        bool done = false;
        const auto out = parent.wait(1ms, done);
        check(done && parent.error().empty() && tokenizer.decode(out, false) == "FALLBACK",
              "fallback output must not contain leaked early branch tokens");
        check(extra_value(parent.stats(), "skeleton_fallback_reason") == "planner_parse_failed",
              "expected planner_parse_failed fallback reason");
    }

    // 6. STRIX_SOT_STREAM_DISPATCH=1 with CODE plan: must NOT early-dispatch before END so all
    // CODE units see the complete shared contract.
    {
        const ScopedEnv clear_think("STRIX_SOT_PLANNER_THINK_MAX_TOKENS", nullptr);
        const ScopedEnv stream_on("STRIX_SOT_STREAM_DISPATCH", "1");
        GenerationQueue queue;
        Bytes tokenizer;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Write app.js", false);
        request.max_tokens = 2048;
        request.stop_tokens = {0};
        SkeletonOrchestrator runner{queue, tokenizer, 8192, 4, ""};
        runner.plan_v2 = true;
        runner.mode = SkeletonMode::on;
        runner.plan_class = PlanClassHint::code;

        std::jthread worker([&] { runner.run(request, parent, "stream-dispatch-code-safe"); });
        auto plan = queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("CODE\n@@FILE app.js\n@@UNIT u1|1|fn1()\n", false));
        std::this_thread::sleep_for(25ms);
        check(!queue.take(false).has_value(),
              "CODE plan must NOT early-dispatch before END");
        plan.job.on_tokens(tokenizer.encode("@@UNIT u2|1|fn2()\nEND\n", false));
        queue.finish(plan, {});

        auto b0 = queue.take(true).value();
        auto b1 = queue.take(true).value();
        check(tokenizer.decode(b0.job.prompt, false).find("fn2()") != std::string::npos,
              "CODE branch 0 must see complete shared contract including u2");
        b0.job.on_tokens(tokenizer.encode("function fn1() { return 1; }\n```", false));
        b1.job.on_tokens(tokenizer.encode("function fn2() { return 2; }\n```", false));
        queue.finish(b0, {});
        queue.finish(b1, {});
        worker.join();
        check(parent.error().empty() && extra_value(parent.stats(), "skeleton_early_dispatched").empty(),
              "CODE plan must complete cleanly with zero early dispatches");
    }
}

void test_cluster_fanout_dp2() {
    Bytes tokenizer;

    // 1. Single complex prompt with 4 branches fanned out across 2 simulated DP2 workers
    //    (worker 0 gets 2 branches, worker 1 gets 2 branches) via ReplicaRouter +
    //    make_cluster_branch_dispatch, finished deliberately out of order and reassembled
    //    in exact branch order by OrderedBranchStreamer.
    {
        GenerationQueue planner_queue;
        GenerationQueue worker_queues[2];
        ReplicaRouterOptions router_opts;
        router_opts.slot_cap = true;
        ReplicaRouter router(2, router_opts);

        std::vector<ReplicaState> states(2);
        for (std::size_t r = 0; r < 2; ++r) {
            states[r].healthy = true;
            states[r].capacity.slots_total = 4;
            states[r].worker_instance_id = "dp2-worker-" + std::to_string(r);
        }

        std::mutex dispatch_mu;
        std::array<std::size_t, 2> worker_counts{0, 0};
        std::array<std::size_t, 4> branch_to_worker{kNoReplica, kNoReplica, kNoReplica, kNoReplica};

        ClusterBranchDispatchOptions dispatch_opts;
        dispatch_opts.router = &router;
        dispatch_opts.states_provider = [&] { return states; };
        dispatch_opts.local_queue = &planner_queue;
        dispatch_opts.worker_dispatch = [&](std::size_t replica, std::size_t branch_idx, GenerationJob job)
            -> std::shared_ptr<GenerationTicket> {
            {
                const std::lock_guard lock(dispatch_mu);
                ++worker_counts[replica];
                if (branch_idx < branch_to_worker.size()) branch_to_worker[branch_idx] = replica;
            }
            return worker_queues[replica].submit(std::move(job));
        };

        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 4 distributed consensus protocols in detail.", false);
        request.max_tokens = 1200;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{planner_queue, tokenizer, 8192, 4, "!"};
        runner.branch_dispatch = make_cluster_branch_dispatch(std::move(dispatch_opts));

        std::jthread orchestrator([&] { runner.run(request, parent, "dp2-fanout"); });

        // Planner runs locally on planner_queue and emits 4 sections.
        auto plan = planner_queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("T!1. Alpha\n2. Beta\n3. Gamma\n4. Delta\n", false));
        planner_queue.finish(plan, {});

        // Collect all 4 branch jobs from the 2 DP2 worker queues.
        std::array<std::optional<TakenJob>, 4> taken_by_branch;
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t k = 0; k < 2; ++k) {
                auto job = worker_queues[r].take(true).value();
                const auto prompt_text = tokenizer.decode(job.job.prompt, false);
                std::size_t b = 4;
                if (prompt_text.find("section 1 (Alpha)") != std::string::npos) b = 0;
                else if (prompt_text.find("section 2 (Beta)") != std::string::npos) b = 1;
                else if (prompt_text.find("section 3 (Gamma)") != std::string::npos) b = 2;
                else if (prompt_text.find("section 4 (Delta)") != std::string::npos) b = 3;
                check(b < 4 && !taken_by_branch[b].has_value(), "DP2 branch must map uniquely to section 0..3");
                taken_by_branch[b] = std::move(job);
            }
        }
        check(worker_counts[0] == 2U && worker_counts[1] == 2U,
              "DP2 fan-out must distribute 4 branches 2+2 across worker 0 and worker 1");
        check(!planner_queue.has_queued_work(),
              "local planner queue must not receive branches when DP2 cluster fan-out is active");
        check(router.inflight(0) == 2U && router.inflight(1) == 2U,
              "ReplicaRouter must track 2 inflight branches on each DP2 worker");

        // Finish branches deliberately out of order (3 -> 1 -> 2 -> 0) in streamed chunks.
        const std::array<std::size_t, 4> finish_order{3, 1, 2, 0};
        for (const std::size_t b : finish_order) {
            const std::size_t r = branch_to_worker[b];
            auto& taken = *taken_by_branch[b];
            taken.job.on_tokens(tokenizer.encode("[B" + std::to_string(b) + ":a]", false));
            taken.job.on_tokens(tokenizer.encode("[B" + std::to_string(b) + ":b]", false));
            GenerationStats st;
            st.finish = "stop";
            worker_queues[r].finish(taken, st);
        }

        Ids output;
        bool done = false;
        while (!done) {
            auto ids = parent.wait(50ms, done);
            output.insert(output.end(), ids.begin(), ids.end());
        }
        orchestrator.join();

        check(parent.error().empty(), "DP2 cluster fan-out must complete without error");
        check(extra_value(parent.stats(), "skeleton_branches") == "4", "expected 4 skeleton branches");
        check(tokenizer.decode(output, false) == "T![B0:a][B0:b][B1:a][B1:b][B2:a][B2:b][B3:a][B3:b]",
              "OrderedBranchStreamer must reassemble DP2 out-of-order branches in exact order");
        check(router.inflight(0) == 0U && router.inflight(1) == 0U,
              "ReplicaRouter must release all branch slots after completion");
    }

    // 2. Cancellation propagates cleanly to ALL 4 in-flight DP2 branches across both workers
    //    and releases all ReplicaRouter inflight slots.
    {
        GenerationQueue planner_queue;
        GenerationQueue worker_queues[2];
        ReplicaRouterOptions router_opts;
        router_opts.slot_cap = true;
        ReplicaRouter router(2, router_opts);

        std::vector<ReplicaState> states(2);
        for (std::size_t r = 0; r < 2; ++r) {
            states[r].healthy = true;
            states[r].capacity.slots_total = 4;
            states[r].worker_instance_id = "dp2-cancel-" + std::to_string(r);
        }

        std::mutex mu;
        std::array<std::size_t, 2> worker_counts{0, 0};
        std::vector<std::shared_ptr<GenerationTicket>> dispatched_tickets;

        ClusterBranchDispatchOptions dispatch_opts;
        dispatch_opts.router = &router;
        dispatch_opts.states_provider = [&] { return states; };
        dispatch_opts.local_queue = &planner_queue;
        dispatch_opts.worker_dispatch = [&](std::size_t replica, std::size_t, GenerationJob job)
            -> std::shared_ptr<GenerationTicket> {
            // Publish the count before take() can observe the queued job.
            const std::lock_guard lock(mu);
            ++worker_counts[replica];
            auto t = worker_queues[replica].submit(std::move(job));
            dispatched_tickets.push_back(t);
            return t;
        };

        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 4 storage engines.", false);
        request.max_tokens = 1200;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{planner_queue, tokenizer, 8192, 4, "!"};
        runner.branch_dispatch = make_cluster_branch_dispatch(std::move(dispatch_opts));

        std::jthread orchestrator([&] { runner.run(request, parent, "dp2-cancel"); });

        auto plan = planner_queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("T!1. A\n2. B\n3. C\n4. D\n", false));
        planner_queue.finish(plan, {});

        std::vector<std::pair<std::size_t, TakenJob>> inflight;
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t k = 0; k < 2; ++k) {
                inflight.emplace_back(r, worker_queues[r].take(true).value());
            }
        }
        check(worker_counts[0] == 2U && worker_counts[1] == 2U,
              "cancel test must have 2 branches in flight on each DP2 worker");
        check(router.inflight(0) == 2U && router.inflight(1) == 2U,
              "router must hold 2 inflight slots per worker before cancel");

        // Stream a partial token on one branch, then cancel the parent ticket.
        inflight[0].second.job.on_tokens(tokenizer.encode("partial", false));
        parent.cancel();

        bool done = false;
        while (!done) (void)parent.wait(50ms, done, false);
        orchestrator.join();

        check(parent.stats().finish == "cancelled", "cancelled parent must report finish=cancelled");
        check(dispatched_tickets.size() == 4U, "all 4 branch tickets must be tracked");
        for (const auto& t : dispatched_tickets) {
            check(t && t->cancelled(), "cancellation must propagate to every in-flight DP2 branch");
        }
        for (auto& [r, taken] : inflight) {
            GenerationStats st;
            st.finish = "cancelled";
            worker_queues[r].finish(taken, st);
        }
        check(router.inflight(0) == 0U && router.inflight(1) == 0U,
              "ReplicaRouter must release all slots after cancellation");
    }

    // 3. Single-node fallback in make_cluster_branch_dispatch (< 2 healthy workers falls back to local_queue).
    {
        GenerationQueue local_queue;
        ReplicaRouter router(2);
        std::vector<ReplicaState> states(2);
        states[0].healthy = true;
        states[0].capacity.slots_total = 4;
        states[1].healthy = false; // Only 1 healthy worker -> single-node fallback.
        states[1].capacity.slots_total = 4;

        std::atomic<std::size_t> remote_calls{0};
        ClusterBranchDispatchOptions dispatch_opts;
        dispatch_opts.router = &router;
        dispatch_opts.states_provider = [&] { return states; };
        dispatch_opts.local_queue = &local_queue;
        dispatch_opts.worker_dispatch = [&](std::size_t, std::size_t, GenerationJob) -> std::shared_ptr<GenerationTicket> {
            ++remote_calls;
            return nullptr;
        };

        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 4 frameworks.", false);
        request.max_tokens = 1200;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{local_queue, tokenizer, 8192, 4, ""};
        runner.branch_dispatch = make_cluster_branch_dispatch(std::move(dispatch_opts));

        std::jthread orchestrator([&] { runner.run(request, parent, "single-node-fallback"); });

        auto plan = local_queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("1. One\n2. Two\n3. Three\n4. Four\n", false));
        local_queue.finish(plan, {});

        std::vector<TakenJob> branches;
        for (std::size_t i = 0; i < 4; ++i) branches.push_back(local_queue.take(true).value());
        check(remote_calls.load() == 0U, "single-node fallback must not invoke remote worker_dispatch");
        for (std::size_t i = 4; i > 0; --i) {
            branches[i - 1].job.on_tokens(tokenizer.encode("<" + std::to_string(i - 1) + ">", false));
            local_queue.finish(branches[i - 1], {});
        }

        Ids output;
        bool done = false;
        while (!done) {
            auto ids = parent.wait(50ms, done);
            output.insert(output.end(), ids.begin(), ids.end());
        }
        orchestrator.join();
        check(parent.error().empty(), "single-node fallback must succeed");
        check(tokenizer.decode(output, false) == "<0><1><2><3>",
              "single-node fallback must reassemble in exact branch order");
    }

    // 4. Unset branch_dispatch callback preserves exact existing local GenerationQueue path.
    {
        GenerationQueue local_queue;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 4 languages.", false);
        request.max_tokens = 1200;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{local_queue, tokenizer, 8192, 4, ""};
        check(!runner.branch_dispatch, "branch_dispatch must default to unset");

        std::jthread orchestrator([&] { runner.run(request, parent, "local-default"); });

        auto plan = local_queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("1. Rust\n2. C++\n3. Go\n4. Zig\n", false));
        local_queue.finish(plan, {});

        std::vector<TakenJob> branches;
        for (std::size_t i = 0; i < 4; ++i) {
            auto taken = local_queue.take(true).value();
            check(taken.job.fork_frontier != nullptr, "local GenerationQueue path must preserve fork_frontier");
            branches.push_back(std::move(taken));
        }
        for (std::size_t i = 0; i < 4; ++i) {
            const std::size_t idx = 3 - i;
            branches[idx].job.on_tokens(tokenizer.encode("L" + std::to_string(idx), false));
            local_queue.finish(branches[idx], {});
        }

        Ids output;
        bool done = false;
        while (!done) {
            auto ids = parent.wait(50ms, done);
            output.insert(output.end(), ids.begin(), ids.end());
        }
        orchestrator.join();
        check(parent.error().empty() && tokenizer.decode(output, false) == "L0L1L2L3",
              "unset branch_dispatch must preserve exact local GenerationQueue path");
    }

    // 5. ApiService wiring: ApiConfig::skeleton_branch_dispatch + skeleton_cluster_slots=4
    //    (even when local http_slots=1) fans out 4 branches 2+2 across DP2 workers via
    //    POST /v1/chat/completions and reassembles in exact order.
    {
        GenerationQueue local_queue;
        GenerationQueue worker_queues[2];
        ReplicaRouterOptions router_opts;
        router_opts.slot_cap = true;
        ReplicaRouter router(2, router_opts);

        std::vector<ReplicaState> states(2);
        for (std::size_t r = 0; r < 2; ++r) {
            states[r].healthy = true;
            states[r].capacity.slots_total = 4;
            states[r].worker_instance_id = "api-dp2-" + std::to_string(r);
        }

        std::mutex mu;
        std::array<std::size_t, 2> worker_counts{0, 0};
        std::array<std::size_t, 4> branch_to_worker{kNoReplica, kNoReplica, kNoReplica, kNoReplica};

        ClusterBranchDispatchOptions dispatch_opts;
        dispatch_opts.router = &router;
        dispatch_opts.states_provider = [&] { return states; };
        dispatch_opts.local_queue = &local_queue;
        dispatch_opts.worker_dispatch = [&](std::size_t replica, std::size_t branch_idx, GenerationJob job)
            -> std::shared_ptr<GenerationTicket> {
            {
                const std::lock_guard lock(mu);
                ++worker_counts[replica];
                if (branch_idx < branch_to_worker.size()) branch_to_worker[branch_idx] = replica;
            }
            return worker_queues[replica].submit(std::move(job));
        };

        ApiConfig cfg;
        cfg.http_slots = 1;
        cfg.default_thinking = false;
        cfg.skeleton_cluster_slots = 4;
        cfg.skeleton_branch_dispatch = make_cluster_branch_dispatch(std::move(dispatch_opts));
        cfg.stop_tokens = {0};

        auto tok_ptr = std::make_shared<Bytes>();
        ApiService service(std::move(cfg), ApiTokenizerBinding(tok_ptr), local_queue, 8192, false);

        struct CaptureWriter final : HttpResponseWriter {
            int status = 0;
            std::string body;
            void send(int s, std::string_view, std::string_view b,
                      const std::vector<std::pair<std::string, std::string>>&) override { status = s; body = b; }
            bool begin_stream(int s, std::string_view,
                              const std::vector<std::pair<std::string, std::string>>&) override { status = s; return true; }
            bool write(std::string_view b) override { body += b; return true; }
            void end_stream() override {}
            bool client_gone() const override { return false; }
        } writer;

        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.target = req.path;
        req.body = R"({"model":"any-model","messages":[{"role":"user","content":"Compare 4 engines"}],"max_tokens":1200,"strix":{"skeleton":"on"}})";

        std::jthread http_call([&] { service.handle(req, writer); });

        auto plan = local_queue.take(true).value();
        plan.job.on_tokens(tok_ptr->encode("1. Alpha\n2. Beta\n3. Gamma\n4. Delta\n", false));
        local_queue.finish(plan, {});

        std::array<std::optional<TakenJob>, 4> taken;
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t k = 0; k < 2; ++k) {
                auto job = worker_queues[r].take(true).value();
                const auto text = tok_ptr->decode(job.job.prompt, false);
                std::size_t b = 4;
                if (text.find("section 1 (Alpha)") != std::string::npos) b = 0;
                else if (text.find("section 2 (Beta)") != std::string::npos) b = 1;
                else if (text.find("section 3 (Gamma)") != std::string::npos) b = 2;
                else if (text.find("section 4 (Delta)") != std::string::npos) b = 3;
                check(b < 4 && !taken[b].has_value(), "ApiService DP2 branch must map uniquely to 0..3");
                taken[b] = std::move(job);
            }
        }
        check(worker_counts[0] == 2U && worker_counts[1] == 2U,
              "ApiService cluster fan-out must distribute 4 branches 2+2 across DP2 workers");
        for (const std::size_t b : std::array<std::size_t, 4>{3, 2, 1, 0}) {
            auto& t = *taken[b];
            t.job.on_tokens(tok_ptr->encode("<S" + std::to_string(b) + ">", false));
            GenerationStats st;
            st.finish = "stop";
            worker_queues[branch_to_worker[b]].finish(t, st);
        }
        http_call.join();
        check(writer.status == 200, "ApiService DP2 Skeleton chat request must return HTTP 200");
        const Json resp = parse_json(writer.body);
        const std::string content = resp.find("choices")->as_array().front().find("message")->find("content")->as_string();
        check(content == "<S0><S1><S2><S3>",
              "ApiService DP2 Skeleton response must be reassembled in exact branch order");
        check(router.inflight(0) == 0U && router.inflight(1) == 0U,
              "ApiService DP2 cluster fan-out must release all router slots");
    }
}

void test_cluster_retry_branch_slot_cap() {
    Bytes tokenizer;

    // P2 #2: retry_branch with slots == healthy_slots == 4 and slot_cap = true must release
    // the finished branch ticket's PlacementLease BEFORE dispatching the replacement so neither
    // error retries (required=true -> false 429) nor empty retries (required=false -> dropped) fail.
    for (const bool test_empty_retry : {false, true}) {
        GenerationQueue planner_queue;
        GenerationQueue worker_queues[2];
        ReplicaRouterOptions router_opts;
        router_opts.slot_cap = true;
        ReplicaRouter router(2, router_opts);

        std::vector<ReplicaState> states(2);
        for (std::size_t r = 0; r < 2; ++r) {
            states[r].healthy = true;
            states[r].capacity.slots_total = 2; // 2 + 2 == 4 == SkeletonOrchestrator::slots
            states[r].worker_instance_id = "slotcap-" + std::to_string(r);
        }

        std::mutex mu;
        std::array<std::size_t, 4> branch_to_worker{kNoReplica, kNoReplica, kNoReplica, kNoReplica};
        std::atomic<int> dispatch_calls{0};

        ClusterBranchDispatchOptions dispatch_opts;
        dispatch_opts.router = &router;
        dispatch_opts.states_provider = [&] { return states; };
        dispatch_opts.local_queue = &planner_queue;
        dispatch_opts.worker_dispatch = [&](std::size_t replica, std::size_t branch_idx, GenerationJob job)
            -> std::shared_ptr<GenerationTicket> {
            ++dispatch_calls;
            {
                const std::lock_guard lock(mu);
                if (branch_idx < branch_to_worker.size()) branch_to_worker[branch_idx] = replica;
            }
            return worker_queues[replica].submit(std::move(job));
        };

        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 4 schedulers.", false);
        request.max_tokens = 1200;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{planner_queue, tokenizer, 8192, 4, ""};
        runner.branch_dispatch = make_cluster_branch_dispatch(std::move(dispatch_opts));

        std::jthread orchestrator([&] {
            runner.run(request, parent, test_empty_retry ? "slotcap-empty-retry" : "slotcap-err-retry");
        });

        auto plan = planner_queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("1. Alpha\n2. Beta\n3. Gamma\n4. Delta\n", false));
        planner_queue.finish(plan, {});

        std::array<std::optional<TakenJob>, 4> taken;
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t k = 0; k < 2; ++k) {
                auto job = worker_queues[r].take(true).value();
                const auto text = tokenizer.decode(job.job.prompt, false);
                std::size_t b = 4;
                if (text.find("section 1 (Alpha)") != std::string::npos) b = 0;
                else if (text.find("section 2 (Beta)") != std::string::npos) b = 1;
                else if (text.find("section 3 (Gamma)") != std::string::npos) b = 2;
                else if (text.find("section 4 (Delta)") != std::string::npos) b = 3;
                check(b < 4 && !taken[b].has_value(), "slot-cap retry test branch must map uniquely to 0..3");
                taken[b] = std::move(job);
            }
        }
        check(router.inflight(0) == 2U && router.inflight(1) == 2U,
              "all 4/4 slots must be saturated before triggering retry_branch");

        // Trigger retry on branch 0 while branches 1, 2, 3 remain in flight (all other slots occupied).
        const std::size_t r0 = branch_to_worker[0];
        if (test_empty_retry) {
            taken[0]->job.on_tokens(Ids{0});
            worker_queues[r0].finish(*taken[0], {});
        } else {
            worker_queues[r0].finish(*taken[0], {}, "transient worker error");
        }

        // Wait for the retried branch 0 job to arrive on whichever worker has the freed slot.
        std::optional<TakenJob> retry_job;
        std::size_t retry_replica = kNoReplica;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!retry_job && std::chrono::steady_clock::now() < deadline) {
            for (std::size_t r = 0; r < 2; ++r) {
                if (auto got = worker_queues[r].take(false)) {
                    retry_job = std::move(got);
                    retry_replica = r;
                    break;
                }
            }
            if (!retry_job) std::this_thread::sleep_for(2ms);
        }
        check(retry_job.has_value(),
              test_empty_retry
                  ? "empty retry_branch under slot_cap=true must not be silently dropped"
                  : "error retry_branch under slot_cap=true must succeed without false 429 queue_full");
        check(dispatch_calls.load() == 5, "expected 4 initial dispatches + 1 retry dispatch");
        check(router.inflight(0) + router.inflight(1) == 4U,
              "all 4 slots should be occupied again while retried branch 0 and siblings run");

        // Complete the retried branch 0 and sibling branches 1..3.
        retry_job->job.on_tokens(tokenizer.encode("[B0:retried]", false));
        worker_queues[retry_replica].finish(*retry_job, {});
        for (std::size_t b = 1; b < 4; ++b) {
            taken[b]->job.on_tokens(tokenizer.encode("[B" + std::to_string(b) + "]", false));
            worker_queues[branch_to_worker[b]].finish(*taken[b], {});
        }

        Ids output;
        bool done = false;
        while (!done) {
            auto ids = parent.wait(50ms, done);
            output.insert(output.end(), ids.begin(), ids.end());
        }
        orchestrator.join();
        check(parent.error().empty() && parent.stats().error_status == 0,
              "slot_cap retry_branch run must complete without error or 429");
        const std::string out_text = tokenizer.decode(output, false);
        check(out_text.find("[B0:retried]") != std::string::npos &&
              out_text.find("[B1][B2][B3]") != std::string::npos,
              "slot_cap retry_branch output must include retried branch 0 and siblings in order");
        check(router.inflight(0) == 0U && router.inflight(1) == 0U,
              "ReplicaRouter must release all slots after slot_cap retry_branch");
    }
}

int main() {
    using S = SkeletonOrchestrator;
    check(S::parse_outline(R"({"points":[{"title":"a"},{"title":"b"}]})").size() == 2);
    check(S::parse_outline(R"(["a","b"])").size() == 2);
    check(S::parse_outline("```json\n[\"a\",\"b\"]\n```").size() == 2, "markdown fence parse");
    check(S::parse_outline("Sure, here is the outline:\n[\"a\",\"b\",\"c\"]\nDone.").size() == 3, "prose-wrapped JSON");
    check(S::parse_outline("[\"a\",\"b\"]\nDone.").size() == 2, "trailing prose after JSON array");
    check(S::parse_outline("- first\n- second\n* third").size() == 3, "bullet list parse");
    check(S::parse_outline("**1.** Alpha\n**2.** Beta\n**3**. Gamma").size() == 3, "bold numbered parse");
    const auto bold_wrapped = S::parse_outline("**1. Alpha**\n**2. Beta**");
    check(bold_wrapped.size() == 2 && bold_wrapped[0] == "Alpha" && bold_wrapped[1] == "Beta", "strip trailing **");
    const auto cited = S::parse_outline("1. Item [1]\n2. Other");
    check(cited.size() == 2 && cited[0] == "Item [1]" && cited[1] == "Other", "ignore bracketed [1] in numbered list");
    // Thinking-wrapped JSON outlines (closed think tags, bracket noise inside think, markdown fence after </think>).
    const auto think_wrapped = S::parse_outline(
        "<think>Compare [1] and {draft} first.</think>\n[\"Paxos\",\"Raft\",\"PBFT\"]");
    check(think_wrapped.size() == 3 && think_wrapped[0] == "Paxos" && think_wrapped[2] == "PBFT",
          "thinking-wrapped JSON outline");
    const auto implicit_think = S::parse_outline(
        "Reasoning with [note] inside.</think>\n```json\n[\"Zab\",\"Tendermint\"]\n```");
    check(implicit_think.size() == 2 && implicit_think[0] == "Zab" && implicit_think[1] == "Tendermint",
          "implicit-open think tag with fenced JSON");
    const auto multi_think = S::parse_outline(
        "<think>first [x]</think>\n<think>second [y]</think>\n[\"A\",\"B\"]");
    check(multi_think.size() == 2 && multi_think[0] == "A" && multi_think[1] == "B",
          "multiple think blocks before JSON");
    // Truncated/unclosed <think> blocks must return empty instead of parsing partial reasoning.
    check(S::parse_outline("<think>Let me list:\n- Paxos\n- Raft\n- PBFT").empty(),
          "truncated think with bullets must fail");
    check(S::parse_outline("<think>[\"Paxos\",\"Raft\"]").empty(),
          "unclosed think with JSON must fail");
    check(S::parse_outline("<think>ok</think>[\"A\",\"B\"]<think>trailing").empty(),
          "trailing unclosed think must fail");
    // <thinking> / </thinking> tags handled identically.
    const auto alt_think = S::parse_outline(
        "<thinking>Draft [1] note.</thinking>\n[\"Alpha\",\"Beta\"]");
    check(alt_think.size() == 2 && alt_think[0] == "Alpha" && alt_think[1] == "Beta",
          "thinking tag variant JSON outline");
    check(S::parse_outline("<thinking>- Alpha\n- Beta").empty(),
          "unclosed <thinking> tag must fail");
    // Excess titles trimmed to max_sections (default 8) instead of returning empty.
    check(S::parse_outline(R"(["1","2","3","4","5","6","7","8","9","10"])").size() == 8, "trim to default 8");
    check(S::parse_outline("1. a\n2) a").empty() && S::parse_outline("[bad").empty());
    check(!S::should_parallelize(SkeletonMode::off, "compare", 512));
    check(S::should_parallelize(SkeletonMode::automatic, "Compare 4 countries", 512));
    check(!S::should_parallelize(SkeletonMode::automatic, "FANOUT", 256));
    check(!S::should_parallelize(SkeletonMode::automatic, "translate list step by step", 512));
    Ids visible;
    OrderedBranchStreamer stream(3, [&](auto ids) {
        visible.insert(visible.end(), ids.begin(), ids.end());
        return true;
    });
    check(stream.push(2, Ids{4}, true) && stream.push(1, Ids{2}, false) && visible.empty());
    check(stream.push(0, Ids{1}, false) && visible == Ids{1});
    check(stream.push(0, {}, true) && visible == Ids{1, 2});
    check(stream.push(1, Ids{3}, true) && visible == Ids{1, 2, 3, 4});
    GenerationQueue bounded(2);
    check(bounded.submit_group(std::vector<GenerationJob>(3)).empty() && !bounded.take(false));
    check(bounded.submit_group(std::vector<GenerationJob>(2)).size() == 2);
    bounded.shutdown();
    cycle(1, false);
    cycle(1, false, 1); // No room for the reasoning end marker.
    cycle(16, false);   // Trimmed to default max 8 sections.
    for (unsigned k = 4; k <= 8; ++k) cycle(k, false);
    cycle(4, true);
    cycle(6, false, 512, 1024); // Default cap gives 256 tokens at max_tokens=1024 (6 x 128 section budget remains).
    cycle(4, false, 300, 1200); // Explicit planner_max_tokens override (>256) respected up to max_tokens / 2.
    test_budget_reduction_and_fallback();
    test_fail_fast_before_planner();
    test_section_retry_once();
    test_section_retry_exhausted();
    test_section_empty_retry_once();
    test_section_empty_retry_exhausted();
    test_section_empty_retry_draining();
    test_section_empty_retry_error();
    test_overload_status();
    test_control_token_think_stripped_when_reasoning_end_empty();
    test_mode_hint_and_planner_declined();
    test_refill_and_order_with_slots_below_sections();
    test_refill_cancel_cleans_active_tickets();
    test_explicit_max_sections_8_with_slots_2();
    test_refill_queue_full_retries();
    test_plan_v2_seq_early_cancel_fallback();
    test_plan_v2_list_weighted_and_exact_opening();
    test_plan_v2_code_html_stitch_and_retry();
    test_plan_v2_code_unclosed_trailing_and_length();
    test_plan_v2_code_no_thinking_leak_and_headroom();
    test_plan_v2_code_compact_prefix_and_length_fence();
    test_plan_v2_code_stop_bare_fence_and_prose_spillover_retry();
    test_roi1_planner_cap_2048_and_telemetry();
    test_roi2_eos_spillover_salvage_and_prose_rejected();
    test_roi3_verdict_trie_history();
    test_p1_eos_prose_header_retry_and_stop_bare_at();
    test_roi4_lpt_dispatch_code_and_list();
    test_plan_class_verdict_trie_mismatch_and_clock();
    test_remote_planner_code_and_fallback();
    test_family_context_and_output_isolation();
    test_stable_prefix_and_cached_tokens_aggregation();
    test_sot_v2_scale_up_plumbing();
    test_sot_v2_tail_anti_collapse();
    test_sot_v2_planner_latency_cut();
    test_cluster_fanout_dp2();
    test_cluster_retry_branch_slot_cap();
    std::cout << "PASS skeleton\n";
}
