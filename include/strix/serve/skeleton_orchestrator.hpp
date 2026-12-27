#pragma once

#include "strix/serve/engine.hpp"
#include "strix/serve/skeleton_plan.hpp"
#include "strix/serve/tokenizer.hpp"

namespace strix::serve {

enum class SkeletonMode { off, automatic, on };

struct RemotePlanReply {
    bool ok = false;
    std::string content;
    std::string error;
    std::uint32_t tokens = 0;
    double elapsed_ms = 0.0;
};

using RemotePlannerFn = std::function<RemotePlanReply(
    std::string_view url,
    std::string_view model,
    std::string_view user_prompt,
    std::string_view planner_prompt,
    std::uint32_t max_tokens)>;

// Optional branch dispatcher for SkeletonOrchestrator (e.g., DP2/DPN cluster fan-out via
// ReplicaRouter/ReplicaProxy). Must return a live GenerationTicket that streams tokens and
// honors cancel(), or nullptr when saturated/unavailable. Unset = exact local GenerationQueue path.
using BranchDispatchFn = std::function<std::shared_ptr<GenerationTicket>(
    std::size_t branch_index,
    GenerationJob job)>;

// Single consumer of multiple independently produced ticket streams.
class OrderedBranchStreamer {
public:
    using Sink = std::function<bool(std::span<const std::uint32_t>)>;
    OrderedBranchStreamer(std::size_t branches, Sink sink);
    bool push(std::size_t branch, std::span<const std::uint32_t> ids, bool finished);
private:
    struct Branch {
        std::vector<std::uint32_t> pending;
        bool done = false;
    };
    std::vector<Branch> branches_;
    Sink sink_;
    std::size_t current_ = 0;
    bool cancelled_ = false;
};

struct SkeletonOrchestrator {
    GenerationQueue& queue;
    const ApiTokenizer& tokenizer;
    std::uint64_t context;
    std::uint32_t slots;
    std::string reasoning_end; // empty for non-thinking prompts
    // Written by the worker before parent.finish(). The caller reads only after draining.
    std::shared_ptr<SamplingHistory>* published_history = nullptr;
    std::uint32_t planner_max_tokens = 512;
    SkeletonMode mode = SkeletonMode::automatic;
    static constexpr std::uint32_t kDefaultMaxSections = 8;
    static constexpr std::uint32_t kMaxAutoSections = 32;
    static constexpr std::uint32_t kMaxRequestUnits = 32;
    static constexpr std::uint32_t kMaxBudgetSections = 64;
    static constexpr std::uint32_t kMinSectionTokens = 128;
    std::size_t max_sections = 0; // 0 = auto (min(slots, configured_default_max_sections()))
    bool plan_v2 = false;
    bool engine_samples = true; // false on greedy-only backends that cannot read final logits / apply SamplingHistory
    PlanClassHint plan_class = PlanClassHint::auto_select;
    std::string planner_url = {};
    std::string planner_model = {};
    RemotePlannerFn remote_planner = {};
    std::size_t max_shell_bytes = 0; // 0 = auto (STRIX_SOT_MAX_SHELL_BYTES or scaled from kDefaultMaxShellBytes)
    BranchDispatchFn branch_dispatch = {}; // unset = local GenerationQueue (exact incumbent behavior)
    static constexpr std::uint32_t kDefaultContractHeadroomPct = 200;
    static constexpr std::uint32_t kMinContractHeadroomPct = 100;
    static constexpr std::uint32_t kMaxContractHeadroomPct = 400;
    static std::uint32_t configured_default_max_sections();
    static std::uint32_t configured_contract_headroom_pct();
    static std::size_t resolve_max_shell_bytes(std::size_t configured, std::size_t unit_count);
    static bool should_parallelize(SkeletonMode mode, std::string_view prompt, std::uint32_t budget);
    static std::vector<std::string> parse_outline(std::string_view text, std::size_t max_sections = kDefaultMaxSections);
    // Runs outside the engine owner thread. The caller owns and drains the parent ticket.
    void run(const GenerationJob& request, GenerationTicket& parent, std::string request_id) const;
};

} // namespace strix::serve
