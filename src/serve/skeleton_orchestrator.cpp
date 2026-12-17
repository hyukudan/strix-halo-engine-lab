#include "strix/serve/skeleton_orchestrator.hpp"
#include "strix/session/parallel_job.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>

namespace strix::serve {

OrderedBranchStreamer::OrderedBranchStreamer(std::size_t branches, Sink sink)
    : branches_(branches), sink_(std::move(sink)) {}

bool OrderedBranchStreamer::push(std::size_t i, std::span<const std::uint32_t> ids, bool finished) {
    if (cancelled_) return false;
    auto& branch = branches_.at(i);
    if (branch.done) throw std::logic_error("branch already closed");
    branch.done = finished;
    if (i != current_) {
        branch.pending.insert(branch.pending.end(), ids.begin(), ids.end());
        return true;
    }
    while (true) {
        if (!ids.empty() && !sink_(ids)) {
            cancelled_ = true;
            return false;
        }
        auto& head = branches_[current_];
        head.pending.clear();
        if (!head.done || ++current_ == branches_.size()) return true;
        ids = branches_[current_].pending;
    }
}

bool SkeletonOrchestrator::should_parallelize(SkeletonMode mode, std::string_view prompt, std::uint32_t budget) {
    if (mode == SkeletonMode::off || budget < 4) return false;
    if (mode == SkeletonMode::on) return true;
    if (budget < 128) return false;
    std::string text(prompt);
    for (auto& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (auto word : {"step by step", "paso a paso", "one sentence", "una frase", "translate", "traduce"})
        if (text.find(word) != text.npos) return false;
    for (auto word : {"compare", "compara", "sections", "secciones", "pros and cons", "ventajas", "enumer",
                      "list ", "lista ", "overview", "code review", "\n2."})
        if (text.find(word) != text.npos) return true;
    return false;
}

std::vector<std::string> SkeletonOrchestrator::parse_outline(std::string_view text) {
    std::vector<std::string> titles;
    const auto add = [&](std::string_view title) {
        const auto start = title.find_first_not_of(" \t\r\n");
        if (start == title.npos) return;
        title = title.substr(start, title.find_last_not_of(" \t\r\n") - start + 1);
        if (title.size() <= 512 && std::find(titles.begin(), titles.end(), title) == titles.end())
            titles.emplace_back(title);
    };
    text.remove_prefix(std::min(text.size(), text.find_first_not_of(" \t\r\n")));
    if (text.starts_with('{') || text.starts_with('[')) {
        try {
            const auto root = parse_json_unique(text);
            if (const auto* mode = root.find("mode"); mode && (!mode->is_string() || mode->as_string() != "parallel"))
                return {};
            const auto* points = root.is_array() ? &root : root.find("points");
            if (!points || !points->is_array()) return {};
            for (const auto& point : points->as_array()) {
                const auto* title = point.is_string() ? &point : point.find("title");
                if (title && title->is_string()) add(title->as_string());
            }
        } catch (const JsonError&) { return {}; }
    } else {
        while (!text.empty()) {
            auto line = text.substr(0, text.find('\n'));
            text.remove_prefix(std::min(text.size(), line.size() + 1));
            line.remove_prefix(std::min(line.size(), line.find_first_not_of(" \t")));
            unsigned number = 0;
            const auto end = line.data() + line.size();
            const auto [ptr, error] = std::from_chars(line.data(), end, number);
            if (error == std::errc{} && number && ptr != end && (*ptr == '.' || *ptr == ')'))
                add(std::string_view(ptr + 1, end));
        }
    }
    if (titles.size() < 2 || titles.size() > 16) return {};
    return titles;
}

namespace {
using Ids = std::vector<std::uint32_t>;
using Ticket = std::shared_ptr<GenerationTicket>;
using namespace std::chrono_literals;

struct Children {
    std::vector<Ticket> tickets;
    ~Children() {
        for (auto& ticket : tickets) if (ticket) ticket->cancel();
    }
    void submit(GenerationQueue& queue, GenerationJob job) {
        auto ticket = queue.submit(std::move(job));
        if (!ticket) throw std::runtime_error("skeleton queue unavailable");
        tickets.push_back(std::move(ticket));
    }
};

session::TokenReference reference(const Ids& ids) {
    return {session::TokenBuffer(ids), 0, ids.size()};
}
} // namespace

void SkeletonOrchestrator::run(const GenerationJob& request, GenerationTicket& parent, std::string request_id) const {
    const auto start = std::chrono::steady_clock::now();
    Children children;
    children.tickets.reserve(16);
    GenerationStats stats;
    auto first_emit = start;
    const auto accumulate = [&](const GenerationStats& part) {
        stats.prefill_ms += part.prefill_ms;
        stats.cached_tokens += part.cached_tokens;
        stats.cycles += part.cycles;
        stats.proposed += part.proposed;
        stats.accepted += part.accepted;
    };
    const auto emit = [&](std::span<const std::uint32_t> ids) {
        if (!stats.generated_tokens) first_emit = std::chrono::steady_clock::now();
        if (!parent.publish_decode(request.prompt.size(), ids)) return false;
        stats.generated_tokens += ids.size();
        return true;
    };
    const auto single = [&](GenerationJob job, Ids* outline) {
        if (job.sampling.history) job.sampling.history = job.sampling.history->fresh(job.max_tokens);
        // The planner owns the published thought unless a single-job fallback replaces it.
        if (published_history) *published_history = job.sampling.history;
        children.submit(queue, std::move(job));
        auto& ticket = children.tickets.back();
        bool done = false;
        while (!done && !parent.cancelled()) {
            auto ids = ticket->wait(20ms, done);
            if (outline) outline->insert(outline->end(), ids.begin(), ids.end());
            else if (!ids.empty() && !emit(ids)) return;
        }
        if (parent.cancelled()) return;
        if (!ticket->error().empty()) throw std::runtime_error(ticket->error());
        if (outline) accumulate(ticket->stats());
        else stats = ticket->stats();
        children.tickets.clear();
    };
    const auto execute = [&] {
        const auto k = std::min(slots, 16U);
        if (k < 2 || request.max_tokens < 4) return single(request, nullptr);
        auto planner = request;
        const auto hint = tokenizer.encode("\nPlan the answer in the user's language. Return only a JSON array of 2 to " +
            std::to_string(k) + " independent section titles, or [] for a sequential task.\n", false);
        planner.prompt.insert(planner.prompt.end(), hint.begin(), hint.end());
        planner.max_tokens = std::min(planner_max_tokens, request.max_tokens / 2);
        if (!planner.max_tokens || planner.prompt.size() + planner.max_tokens > context) return single(request, nullptr);
        Ids outline;
        single(planner, &outline);
        if (parent.cancelled()) return;
        const auto stop = [&](auto id) {
            return std::find(request.stop_tokens.begin(), request.stop_tokens.end(), id) != request.stop_tokens.end();
        };
        const auto spent = outline.size();
        if (!outline.empty() && stop(outline.back())) outline.pop_back();
        Ids thought;
        if (!reasoning_end.empty()) {
            const auto marker = tokenizer.find(reasoning_end);
            const auto it = std::find(outline.begin(), outline.end(), marker);
            if (it == outline.end() || marker >= tokenizer.vocab_size()) return single(request, nullptr);
            thought.assign(outline.begin(), it + 1);
            outline.erase(outline.begin(), it + 1);
        }
        const auto titles = parse_outline(tokenizer.decode(outline, true));
        if (titles.empty() || titles.size() > k || spent + titles.size() > request.max_tokens)
            return single(request, nullptr);

        Ids prefix = std::move(planner.prompt);
        prefix.insert(prefix.end(), thought.begin(), thought.end());
        if (thought.empty()) prefix.insert(prefix.end(), outline.begin(), outline.end());
        session::ParallelJob plan;
        plan.request_id = request_id.empty() ? "skeleton" : request_id;
        plan.prefix = reference(prefix);
        const auto count = static_cast<std::uint32_t>(titles.size());
        const auto budget = request.max_tokens - static_cast<std::uint32_t>(spent);
        plan.policy = {budget, count};
        for (std::uint32_t i = 0; i < count; ++i) {
            auto id = std::to_string(i + 1);
            auto suffix = tokenizer.encode("\nWrite only section " + id + " (" + titles[i] +
                "), starting with a newline and its heading. Answer directly without further reasoning.\n", false);
            const auto limit = budget / count + (i < budget % count ? 1U : 0U);
            if (suffix.empty() || prefix.size() + suffix.size() + limit > context) return single(request, nullptr);
            plan.points.push_back({id, {titles[i], 1, limit, {}}, reference(suffix)});
            plan.merge.point_order.push_back(id);
        }
        session::validate_job(plan);
        const auto frontier = std::make_shared<const std::size_t>(plan.prefix.length);
        std::vector<GenerationJob> branches;
        branches.reserve(count);
        for (const auto& point : plan.points) {
            auto child = request;
            child.prompt = prefix;
            const auto suffix = point.suffix.tokens();
            child.prompt.insert(child.prompt.end(), suffix.begin(), suffix.end());
            child.max_tokens = point.contract.max_tokens;
            if (child.sampling.history) {
                child.sampling.history = child.sampling.history->fresh(child.max_tokens);
                // The shared prefix already ends reasoning. Sections generate answer text.
                if (!thought.empty()) child.sampling.history->commit(thought.back());
            }
            child.fork_frontier = frontier;
            branches.push_back(std::move(child));
        }
        if (parent.cancelled()) return;
        children.tickets = queue.submit_group(std::move(branches));
        if (children.tickets.empty()) return single(request, nullptr);
        if (!thought.empty() && !emit(thought)) return;
        OrderedBranchStreamer stream(count, emit);
        stats.prompt_tokens = request.prompt.size();
        stats.finish = "stop";
        for (auto left = count; left && !parent.cancelled();) {
            bool waited = false;
            for (std::size_t i = 0; i < count; ++i) {
                auto& ticket = children.tickets[i];
                if (!ticket) continue;
                bool done = false;
                auto ids = ticket->wait(waited ? 0ms : 5ms, done);
                waited = true;
                if (done && !ticket->error().empty()) throw std::runtime_error(ticket->error());
                ids.erase(std::find_if(ids.begin(), ids.end(), stop), ids.end());
                if (!stream.push(i, ids, done)) return;
                if (done) {
                    const auto child = ticket->stats();
                    accumulate(child);
                    if (child.finish != "stop") stats.finish = child.finish;
                    stats.sampling = child.sampling;
                    ticket.reset();
                    --left;
                }
            }
        }
        const auto end = std::chrono::steady_clock::now();
        if (stats.generated_tokens)
            stats.decode_ms = std::chrono::duration<double, std::milli>(end - first_emit).count();
        const auto seconds = std::chrono::duration<double>(end - start).count();
        stats.engine_extra.emplace_back("skeleton_branches", std::to_string(count));
        stats.engine_extra.emplace_back("effective_wall_tps",
            std::to_string(seconds > 0 ? static_cast<double>(stats.generated_tokens) / seconds : 0.0));
    };
    try {
        execute();
        if (parent.cancelled()) stats.finish = "cancelled";
        parent.finish(std::move(stats));
    } catch (const std::exception& e) {
        parent.finish(std::move(stats), e.what());
    }
}

} // namespace strix::serve
