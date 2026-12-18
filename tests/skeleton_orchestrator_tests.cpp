#include "strix/serve/skeleton_orchestrator.hpp"

#include <iostream>
#include <thread>

using namespace strix::serve;
using namespace std::chrono_literals;
namespace {
using Ids = std::vector<std::uint32_t>;
void check(bool ok) {
    if (!ok) throw std::runtime_error("skeleton test failed");
}
struct Bytes final : ApiTokenizer {
    Ids encode(std::string_view s, bool) const override { return {s.begin(), s.end()}; }
    std::string decode(std::span<const std::uint32_t> ids, bool) const override { return {ids.begin(), ids.end()}; }
    std::string token_bytes(std::uint32_t id) const override { return {static_cast<char>(id)}; }
    std::size_t vocab_size() const override { return 256; }
    std::uint32_t find(std::string_view) const override { return '!'; }
};
void cycle(unsigned k, bool cancel, unsigned cap = 512) {
    GenerationQueue queue;
    Bytes tokenizer;
    GenerationTicket parent;
    GenerationJob request;
    request.prompt = {'Q'};
    request.max_tokens = 512;
    request.stop_tokens = {0};
    SkeletonOrchestrator runner{queue, tokenizer, 1024, 16, "!"};
    runner.planner_max_tokens = cap;
    std::jthread worker([&] { runner.run(request, parent, "test"); });
    auto plan = queue.take(true).value();
    std::string outline = "T!";
    for (unsigned i = 0; i < k; ++i) outline += std::to_string(i + 1) + ". topic" + std::to_string(i) + "\n";
    if (cap == 1) outline += "2. second\n";
    check(plan.job.max_tokens == std::min(cap, 256U));
    outline.resize(std::min<std::size_t>(outline.size(), plan.job.max_tokens));
    plan.job.on_tokens(tokenizer.encode(outline, false));
    GenerationStats part;
    part.prefill_ms = 2.5;
    part.decode_ms = 1000000;
    part.cached_tokens = 3;
    part.cycles = 4;
    part.proposed = 6;
    part.accepted = 5;
    queue.finish(plan, part);
    std::vector<TakenJob> jobs;
    auto total = outline.size();
    for (unsigned i = 0; i < k; ++i) {
        auto& job = jobs.emplace_back(queue.take(true).value()).job;
        if (k == 1) check(job.prompt == request.prompt && !job.fork_frontier);
        else {
            const auto n = plan.job.prompt.size();
            check(n > request.prompt.size() && job.fork_frontier == jobs.front().job.fork_frontier &&
                  *job.fork_frontier == n + 2);
            check(job.prompt.at(n) == 'T' && job.prompt.at(n + 1) == '!');
            check(std::equal(plan.job.prompt.begin(), plan.job.prompt.end(), job.prompt.begin()));
            total += job.max_tokens;
        }
    }
    if (cancel) {
        parent.cancel();
        worker.join();
        for (auto& job : jobs) {
            check(job.ticket->cancelled());
            queue.finish(job, {});
        }
        check(parent.stats().finish == "cancelled");
        return;
    }
    for (auto i = k; i > 0; --i) {
        auto& job = jobs[i - 1];
        job.job.on_tokens(Ids{i, 0});
        queue.finish(job, part);
    }
    worker.join();
    bool done = false;
    auto ids = parent.wait(1ms, done);
    check(done && parent.error().empty());
    if (k == 1) check(ids == Ids{1, 0});
    else {
        check(total == request.max_tokens && ids.size() == k + 2 && ids[0] == 'T' && ids[1] == '!');
        for (unsigned i = 0; i < k; ++i) check(ids[2 + i] == i + 1);
        const auto stats = parent.stats();
        check(stats.prefill_ms == (k + 1) * 2.5 && stats.cached_tokens == (k + 1) * 3);
        check(stats.cycles == (k + 1) * 4 && stats.proposed == (k + 1) * 6 && stats.accepted == (k + 1) * 5);
        check(stats.decode_ms > 0 && stats.decode_ms < part.decode_ms);
        check(stats.engine_extra.at(0).second == std::to_string(k));
    }
}
} // namespace

int main() {
    using S = SkeletonOrchestrator;
    check(S::parse_outline(R"({"points":[{"title":"a"},{"title":"b"}]})").size() == 2);
    check(S::parse_outline(R"(["a","b"])").size() == 2);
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
    cycle(16, false);
    for (unsigned k = 4; k <= 8; ++k) cycle(k, false);
    cycle(4, true);
    std::cout << "PASS skeleton\n";
}
