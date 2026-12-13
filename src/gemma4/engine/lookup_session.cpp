// Gemma's draft context adapter. The committed target rows drive both arms.
#include "lookup.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace strix::gemma4::engine::lookup {
namespace {

spec::ProposerConfig proposer_config(const LookupConfig& config) {
    return {config.index, config.min_length};
}

spec::ArbiterConfig arbiter_config(const LookupConfig& config) {
    spec::ArbiterConfig result;
    result.min_lookup_evidence = config.evidence;
    return result;
}

spec::ArmSelectorConfig selector_config(const LookupConfig& config) {
    spec::ArmSelectorConfig result;
    result.switch_in = std::max(result.switch_in, config.margin);
    return result;
}

class HybridSession final : public DraftSession {
public:
    HybridSession(const std::vector<DraftArm>& models, const LookupConfig& config)
        : config_(config), proposer_(proposer_config(config)),
          arbiter_(arbiter_config(config)), selector_(selector_config(config)) {
        for (const auto& model : models) {
            if (auto draft = model.factory()) {
                drafts_.push_back(std::move(draft));
                selector_.add(model.name);
            }
        }
        if (config_.enabled) copy_arm_ = selector_.add("lookup", 0.0, [this](std::uint64_t, std::uint32_t) {
            return drafts_.empty() || lookup_depth_ > 0;
        });
    }

    std::array<std::uint32_t, 7> propose(std::uint32_t anchor, std::uint64_t position) override {
        return propose_admitted(anchor, position, max_draft, true).tokens;
    }
    std::array<std::uint32_t, 7> propose_window(std::uint32_t anchor, std::uint64_t position, std::uint32_t k) override {
        return propose_admitted(anchor, position, k, true).tokens;
    }
    Confident propose_admitted(std::uint32_t anchor, std::uint64_t position, std::uint32_t k,
                               bool forced) override {
        if (!drafts_.empty() && forced) return drafts_.front()->propose_admitted(anchor, position, k, true);
        if (selector_.size() == 0) return {};
        return choose(anchor, position, k, nullptr, forced);
    }
    // The cohort's family proposal keeps the primary arm's own multipliers and asynchronous submission.
    bool enqueue_proposal(const strix::serve::CohortProposal& lane) override {
        return !drafts_.empty() && drafts_.front()->enqueue_proposal(lane);
    }
    bool enqueue_model_proposal(const strix::serve::CohortProposal& lane) override {
        return !drafts_.empty() && drafts_.front()->enqueue_model_proposal(lane);
    }
    RoundProposal finish_proposal() override {
        return drafts_.front()->finish_proposal();
    }
    void attach(StreamState& state) override {
        for (auto& draft : drafts_) draft->attach(state);
    }
    [[nodiscard]] HiddenDemand hidden_demand() const override {
        auto demand = HiddenDemand::none;
        for (const auto& draft : drafts_) demand = std::max(demand, draft->hidden_demand());
        return demand;
    }
    [[nodiscard]] bool wants_taps() const override {
        return std::ranges::any_of(drafts_, [](const auto& draft) { return draft->wants_taps(); });
    }
    [[nodiscard]] spec::TapRequest prompt_taps() const override {
        auto result = spec::TapRequest::none;
        for (const auto& draft : drafts_) result = merge(result, draft->prompt_taps());
        return result;
    }
    void stage_prompt(const spec::PromptGroup& group) override {
        for (auto& draft : drafts_) draft->stage_prompt(group);
        remember(group.next, group.positions);
    }
    [[nodiscard]] bool multi_stream_candidate() const override {
        return config_.enabled ||
            std::ranges::any_of(drafts_, [](const auto& draft) { return draft->multi_stream_candidate(); });
    }
    [[nodiscard]] bool confidence_capable() const override { return selector_.size() != 0; }
    [[nodiscard]] ConfidenceConfig resolve_confidence(const ConfidenceConfig& config) const override {
        for (const auto& draft : drafts_)
            if (draft->confidence_capable()) return draft->resolve_confidence(config);
        return config;
    }
    Confident propose_confident(std::uint32_t anchor, std::uint64_t position, std::uint32_t k,
                                const ConfidenceConfig& config) override {
        return choose(anchor, position, k, &config, false);
    }

    void stage_rows(std::span<const float> taps, std::span<const float> hidden,
                    std::span<const std::uint32_t> next, std::span<const std::uint64_t> positions) override {
        for (auto& draft : drafts_) draft->stage_rows(taps, hidden, next, positions);
        remember(next, positions);
    }
    void remember(std::span<const std::uint32_t> next, std::span<const std::uint64_t> positions) {
        staged_.assign(next.begin(), next.end());
        if (!positions.empty()) staged_position_ = positions.front() + 1;
    }
    [[nodiscard]] bool can_seed_prompt() const override { return std::ranges::all_of(drafts_, [](const auto& draft) { return draft->can_seed_prompt(); }); }
    bool seed(std::span<const std::uint32_t> tokens, std::span<const float> hidden) override {
        for (auto& draft : drafts_)
            if (!draft->seed(tokens, hidden)) return false;
        if (config_.enabled && !tokens.empty()) feed(tokens, 0);
        return true;
    }
    void append(std::span<const float> taps, std::span<const std::uint64_t> positions) override {
        for (auto& draft : drafts_) draft->append(taps, positions);
    }
    void publish() override {
        for (auto& draft : drafts_) draft->publish();
        if (!staged_.empty()) {
            if (pass_) {
                const auto ms = std::max(0.0, selector_.now_ms() - pass_->start_ms);
                const auto is_copy = pass_->arm == copy_arm_ && pass_->window != 0;
                const auto source = is_copy ? spec::Source::lookup :
                    pass_->window ? spec::Source::model : spec::Source::serial;
                const auto accepted = static_cast<std::uint32_t>(spec::greedy_matching_prefix(
                    std::span(pass_->tokens).first(pass_->window), staged_));
                const spec::Outcome outcome{source, proposal_.bucket(), pass_->window, accepted, pass_->window + 1,
                    std::max(0.0, ms - pass_->draft_ms), pass_->draft_ms, pass_->position};
                arbiter_.observe(outcome, staged_);
                stats_.record(outcome, static_cast<std::uint32_t>(staged_.size()));
                selector_.end_pass(pass_->arm, staged_, ms);
                if (is_copy) {
                    ++lookup_cycles_;
                    lookup_proposed_ += pass_->window;
                    lookup_accepted_ += accepted;
                }
            }
            if (config_.enabled) feed(staged_, staged_position_);
        }
        staged_.clear();
        pass_.reset();
    }
    void discard() noexcept override {
        staged_.clear();
        pass_.reset();
        arbiter_.reset_pending();
        for (auto& draft : drafts_) draft->discard();
    }
    void report(strix::serve::Json& receipt) const override {
        for (const auto& draft : drafts_) draft->report(receipt);
        const auto selected = spec::selector_receipt(selector_);
        receipt.set("draft_selector", selected);
        if (!config_.enabled) return;
        auto detail = config_.json();
        detail.set("cycles", lookup_cycles_);
        detail.set("proposed", lookup_proposed_);
        detail.set("accepted", lookup_accepted_);
        detail.set("index_tokens", proposer_.tokens());
        detail.set("index_bytes", static_cast<std::uint64_t>(proposer_.bytes()));
        detail.set("selector", selected);
        receipt.set("prompt_lookup", detail);
        auto stats = stats_;
        stats.index_bytes = proposer_.bytes();
        receipt.set("spec_stats", strix::serve::parse_json(stats.json()));
    }

private:
    struct Pass {
        std::size_t arm;
        std::uint64_t position;
        double start_ms;
        double draft_ms;
        std::uint32_t window;
        std::array<std::uint32_t, max_draft> tokens;
    };

    Confident choose(std::uint32_t anchor, std::uint64_t position, std::uint32_t k,
                     const ConfidenceConfig* confidence, bool forced) {
        const double start = selector_.now_ms();
        proposal_.tokens.clear();
        proposal_.match_length = 0;
        proposal_.resumed = false;
        if (config_.enabled && last_ && last_->first == position && last_->second == anchor) {
            proposer_.propose(proposal_, {}, std::min(k, max_draft));
            stats_.lookup_time((selector_.now_ms() - start) * 1000.0);
        }
        spec::StepInput input;
        input.lookup = &proposal_;
        input.context = position;
        input.max_rows = k + 1;
        const auto decision = arbiter_.decide(input);
        lookup_depth_ = forced ? static_cast<std::uint32_t>(proposal_.tokens.size()) :
            decision.source == spec::Source::lookup ? decision.k : 0U;
        const auto arm = selector_.begin_pass(position, input.max_rows);
        Confident out{{}, 0, 0, false};
        double draft_ms = 0.0;
        if (arm == copy_arm_) {
            std::copy_n(proposal_.tokens.begin(), lookup_depth_, out.tokens.begin());
            out.window = out.drafted = lookup_depth_;
        } else {
            const double draft_start = selector_.now_ms();
            auto& draft = *drafts_[arm];
            out = confidence && draft.confidence_capable() ?
                draft.propose_confident(anchor, position, k, *confidence) :
                draft.propose_admitted(anchor, position, k, false);
            draft_ms = selector_.now_ms() - draft_start;
        }
        if (out.window > out.drafted || out.drafted > k) throw std::logic_error("invalid drafter window");
        pass_.emplace(Pass{arm, position, start, draft_ms, out.window, out.tokens});
        return out;
    }
    void feed(std::span<const std::uint32_t> tokens, std::uint64_t position) {
        if (last_ && last_->first + 1 != position) {
            proposer_ = spec::ContextProposer(proposer_config(config_));
            arbiter_.reset_pending();
        }
        proposer_.commit(tokens);
        last_.emplace(position + tokens.size() - 1, tokens.back());
    }

    std::vector<std::unique_ptr<DraftSession>> drafts_;
    LookupConfig config_;
    spec::ContextProposer proposer_;
    spec::Arbiter arbiter_;
    spec::ArmSelector selector_;
    spec::SpecStats stats_;
    spec::Proposal proposal_;
    std::size_t copy_arm_ = spec::ArmSelector::kNone;
    std::uint32_t lookup_depth_ = 0;
    std::optional<Pass> pass_;
    std::vector<std::uint32_t> staged_;
    std::uint64_t staged_position_ = 0;
    std::optional<std::pair<std::uint64_t, std::uint32_t>> last_;
    std::uint64_t lookup_cycles_ = 0, lookup_proposed_ = 0, lookup_accepted_ = 0;
};

} // namespace

LookupConfig LookupConfig::from_environment() {
    LookupConfig c;
    const auto* v = strix::envcfg::lookup_unrecorded("STRIX_G4_LOOKUP");
    const std::string mode = v ? v : "";
    if (mode == "0" || mode == "off") {
        c.enabled = false;
        return c;
    }
    if (!mode.empty() && mode != "auto" && mode != "1" && mode != "on")
        throw std::invalid_argument("STRIX_G4_LOOKUP must be auto, 1/on or 0/off");
    c.min_length = std::uint32_t(strix::env_number<double>("STRIX_G4_LOOKUP_MIN", c.min_length, 1, 16));
    c.margin = strix::env_number<double>("STRIX_G4_LOOKUP_MARGIN", c.margin, 1, 2);
    c.index.capacity = std::uint32_t(strix::env_number<double>("STRIX_G4_LOOKUP_TOKENS", c.index.capacity, 64, double(1U << 22)));
    return c;
}

strix::serve::Json LookupConfig::json() const {
    return strix::serve::Json(strix::serve::Json::Object{{"enabled", enabled}, {"min_length", std::uint64_t(min_length)},
        {"margin", margin}, {"evidence", std::uint64_t(evidence)}, {"capacity", std::uint64_t(index.capacity)}});
}

DraftFactory arm_factory(std::vector<DraftArm> models, LookupConfig config) {
    return [models = std::move(models), config] {
        return std::make_unique<HybridSession>(models, config);
    };
}

DraftFactory hybrid_factory(DraftFactory inner, LookupConfig config, std::string model_arm) {
    std::vector<DraftArm> models;
    if (inner) models.push_back({std::move(model_arm), std::move(inner)});
    return arm_factory(std::move(models), config);
}

} // namespace strix::gemma4::engine::lookup
