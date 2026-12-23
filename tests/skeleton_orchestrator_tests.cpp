#include "strix/serve/skeleton_orchestrator.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <iostream>
#include <thread>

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

    auto u0 = queue.take(true).value();
    auto u1 = queue.take(true).value();
    check(u1.job.max_tokens > u0.job.max_tokens, "v2 CODE must apply weighted budgets");
    const auto u0_prompt = tokenizer.decode(u0.job.prompt, false);
    const auto u1_prompt = tokenizer.decode(u1.job.prompt, false);
    check(u0_prompt.ends_with("Output only the complete code for this unit, starting immediately with no preamble and no reasoning.\n```\n"),
          "v2 CODE branch prompt must end with seeded opening fence");
    check(u1_prompt.ends_with("\n```\n"), "v2 CODE branch u1 prompt must end with seeded opening fence");
    // Return invalid code unit (leftover @@UNIT) for u0 -> must retry once WITHOUT "## " heading seed,
    // and keep the same seeded opening fence suffix.
    u0.job.on_tokens(tokenizer.encode("@@UNIT bad\n```", false));
    queue.finish(u0, {});
    auto u0_retry = queue.take(true).value();
    check(!u0_retry.job.fork_frontier, "v2 CODE retry must clear fork_frontier");
    const auto u0_retry_prompt = tokenizer.decode(u0_retry.job.prompt, false);
    check(u0_retry_prompt.find("\n## ") == std::string::npos, "v2 CODE retry must not add '## ' heading seed");
    check(u0_retry_prompt.ends_with("Output only the complete code for this unit, starting immediately with no preamble and no reasoning.\n```\n"),
          "v2 CODE retry prompt must keep seeded opening fence");
    std::this_thread::sleep_for(15ms);
    u0_retry.job.on_tokens(tokenizer.encode("body { margin: 0; }\n```", false));
    queue.finish(u0_retry, {});

    u1.job.on_tokens(tokenizer.encode("<script>console.log('hi');</script>\n```", false));
    queue.finish(u1, {});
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

    auto u0 = queue.take(true).value();
    auto u1 = queue.take(true).value();
    auto u2 = queue.take(true).value();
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

    auto u0 = queue.take(true).value();
    auto u1 = queue.take(true).value();
    auto u2 = queue.take(true).value();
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
} // namespace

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
    std::cout << "PASS skeleton\n";
}
