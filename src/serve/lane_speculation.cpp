// Lone-lane speculation of the shared cohort decoder (strix/serve/lane_speculation.hpp).
#include "strix/serve/lane_speculation.hpp"

#include "strix/spec/block_setup.hpp"
#include "strix/spec/greedy_prefix.hpp"

#include <algorithm>
#include <stdexcept>

namespace strix::serve {

LaneSpeculator::Linear::Linear(const Config& config, spec::ChainDrafter* model)
    : selector_([&] {
          spec::ArmSelectorConfig policy;
          policy.clock_ms = config.clock_ms;
          return policy;
      }()) {
    spec::BlockSetup setup;
    setup.max_rows = config.rows;
    setup.tune = [&](spec::BlockConfig& c) {
        c.copy = config.copy;
        c.proposer.index.capacity = config.lookup_tokens;
        c.clock_ms = config.clock_ms;
    };
    auto& lookup = spec::make_block_drafter(lookup_, setup);
    const auto add_lookup = [&] { selector_.add(lookup, config.copy ? "lookup" : "serial"); };
    if (!model || !config.prefer_model) add_lookup();
    if (model) {
        setup.tune = [&](spec::BlockConfig& c) {
            c.copy = false;
            c.chain_max_k = config.model_depth;
            c.clock_ms = config.clock_ms;
        };
        setup.chain = [model](spec::BlockConfig&) { return model; };
        selector_.add(spec::make_block_drafter(model_, setup), std::string(config.model_name), 0.0,
                      [this](std::uint64_t, std::uint32_t rows) { return model_ready_ && rows > 1; });
        if (config.prefer_model) add_lookup();
    }
}

void LaneSpeculator::Linear::start(std::span<const std::uint32_t> prompt, std::uint32_t anchor) {
    selector_.commit(prompt);
    selector_.commit(std::span(&anchor, 1));
    anchor_ = anchor;
}

std::span<const std::uint32_t> LaneSpeculator::Linear::prepare(const spec::StepParams& params, bool model_ready) {
    if (!rows_.empty() || params.max_rows == 0 || params.remaining == 0 || params.tree_rows != 0)
        throw std::logic_error("linear lane: invalid prepare");
    model_ready_ = model_ready;
    context_ = params.context;
    arm_ = selector_.begin_pass(context_, std::min(params.max_rows, params.remaining));
    started_ms_ = selector_.now_ms();
    block_ = selector_.drafter(arm_).next(params);
    rows_.push_back(anchor_);
    rows_.insert(rows_.end(), block_.drafts.begin(), block_.drafts.end());
    return rows_;
}

spec::StepRecord LaneSpeculator::Linear::finish(std::span<const std::uint32_t> greedy,
                                              std::span<const std::uint32_t> stops, double verify_ms,
                                              std::vector<std::uint32_t>& emitted) {
    if (rows_.empty() || greedy.size() != rows_.size())
        throw std::logic_error("linear lane: wrong verify row count");
    const auto accepted = static_cast<std::uint32_t>(spec::greedy_matching_prefix(block_.drafts, greedy, stops));
    const auto kept = greedy.first(accepted + 1);
    selector_.drafter(arm_).observe(block_, accepted, verify_ms, kept, context_);
    selector_.end_pass(arm_, kept, selector_.now_ms() - started_ms_);
    anchor_ = kept.back();
    emitted.assign(kept.begin(), kept.end());
    rows_.clear();
    spec::StepRecord record;
    record.source = block_.source;
    record.rows = block_.rows();
    record.proposed = static_cast<std::uint32_t>(block_.drafts.size());
    record.accepted = accepted;
    record.copy = block_.copy;
    record.ext = block_.ext;
    record.emitted = accepted + 1;
    record.verify_ms = verify_ms;
    record.draft_ms = block_.draft_ms;
    return record;
}

void CohortLaneTarget::verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) {
    if (tokens.empty()) throw std::logic_error("cohort lane target: a verify needs the anchor row");
    if (rows_ != 0U) throw std::logic_error("cohort lane target: verify over an uncommitted window");
    const CohortGroup group{lane_, static_cast<std::uint32_t>(tokens.size()), false};
    greedy.assign(tokens.size(), 0U);
    backend_.verify(std::span<const CohortGroup>(&group, 1U), tokens, greedy);
    rows_ = group.rows;
}

void CohortLaneTarget::commit(std::uint32_t k) {
    if (rows_ == 0U || k < 1U || k > rows_) throw std::logic_error("cohort lane target: commit outside the verified window");
    const std::uint32_t keep[1] = {k};
    backend_.commit(keep);
    rows_ = 0;
}

void LaneSpeculator::Chain::attach(spec::ChainDrafter* target) {
    engine_ = target;
    if (engine_ && rule_) engine_->set_row_rule(*rule_);
}

void LaneSpeculator::Chain::set_row_rule(const spec::RowRule& rule) {
    rule_ = rule;
    if (engine_) engine_->set_row_rule(rule);
}

void LaneSpeculator::Chain::set_first_position(std::uint64_t position) {
    if (engine_) engine_->set_first_position(position);
}

void LaneSpeculator::Chain::draft(std::span<const std::uint32_t> prefix, std::uint32_t k,
                                  std::vector<std::uint32_t>& out) {
    if (!engine_) throw std::logic_error("lane speculator: chain draft without a model drafter");
    engine_->draft(prefix, k, out);
}

bool LaneSpeculator::Chain::draft_prelaunch(std::span<const std::uint32_t> prefix, std::uint32_t k,
                                            std::vector<std::uint32_t>& out, const spec::PrelaunchFn& launch) {
    if (!engine_) throw std::logic_error("lane speculator: chain draft without a model drafter");
    return engine_->draft_prelaunch(prefix, k, out, launch);
}

void LaneSpeculator::Chain::accept(std::span<const std::uint32_t> emitted) {
    if (engine_) engine_->accept(emitted);
}

std::span<const std::uint32_t> LaneSpeculator::Chain::runner_ups() const {
    return engine_ ? engine_->runner_ups() : std::span<const std::uint32_t>();
}

std::span<const float> LaneSpeculator::Chain::runner_up_gaps() const {
    return engine_ ? engine_->runner_up_gaps() : std::span<const float>();
}

void LaneSpeculator::Chain::accept_path(std::span<const std::uint32_t> emitted, std::span<const std::uint32_t> rows) {
    if (engine_) engine_->accept_path(emitted, rows);
}

namespace {
// The cohort's block setup: the engine's tuning and seeds, the configured probe-loss keys, learned prices (the
// command line's auto mode without a persisted cost table), greedy rows.
spec::BlockSetup lane_setup(const CohortBackend& backend, const CohortConfig::LaneSpeculation& config,
                            std::uint32_t max_rows, spec::ChainDrafter* chain) {
    spec::BlockSetup setup;
    setup.max_rows = max_rows;
    setup.probe_loss = config.probe_loss;
    setup.tune = [&backend](spec::BlockConfig& c) { backend.tune_lane_speculation(c); };
    setup.chain = [chain](spec::BlockConfig&) { return chain; };
    setup.seed = [&backend](spec::BlockDrafter& d) { backend.seed_lane_speculation(d); };
    return setup;
}
}  // namespace

std::uint32_t validate_lane_speculation(const CohortBackend& backend, const CohortConfig::LaneSpeculation& config) {
    if (config.max_live == 0U) throw std::invalid_argument("cohort decoder: lane speculation needs max_live >= 1");
    if (config.max_rows < 2U) throw std::invalid_argument("cohort decoder: lane speculation needs max_rows >= 2");
    const std::uint32_t rows = std::max(std::min(config.max_rows, backend.rows_per_forward()), 1U);
    std::optional<spec::BlockDrafter> probe;
    (void)spec::make_block_drafter(probe, lane_setup(backend, config, rows, nullptr));
    return rows;
}

LaneSpeculator::LaneSpeculator(CohortBackend& backend, std::uint32_t lane, const CohortConfig::LaneSpeculation& config,
                               std::uint32_t max_rows)
    : backend_(backend), lane_(lane), config_(config), max_rows_(max_rows), target_(backend, lane) {}

bool LaneSpeculator::chained() const noexcept {
    if (selector_) return std::ranges::any_of(arms_, [](const auto& arm) { return arm->chain.engine() != nullptr; });
    return chain_.engine() != nullptr;
}

const spec::BlockDrafter& LaneSpeculator::drafter() const {
    if (selector_) return selector_->drafter(selector_->active());
    if (!drafter_) throw std::logic_error("lane speculator: not started");
    return *drafter_;
}

std::vector<const spec::BlockDrafter*> LaneSpeculator::drafters() const {
    std::vector<const spec::BlockDrafter*> all;
    if (drafter_) all.push_back(&*drafter_);
    for (const auto& arm : arms_) all.push_back(&*arm->drafter);
    return all;
}

void LaneSpeculator::reset() {
    speculator_.reset();
    selector_.reset();
    arms_.clear();
    drafter_.reset();
    seen_ = 0;
}

void LaneSpeculator::build(bool with_chain) {
    reset();
    (void)spec::make_block_drafter(drafter_, lane_setup(backend_, config_, max_rows_, with_chain ? &chain_ : nullptr));
    speculator_.emplace(*drafter_, target_);
}

void LaneSpeculator::build_arms(const std::vector<spec::ChainArm>& offered) {
    reset();
    // The selector runs on the lane drafters' clock (the engine's tuning; default steady_clock, as the command line's).
    spec::BlockConfig tuned;
    backend_.tune_lane_speculation(tuned);
    spec::ArmSelectorConfig policy;
    policy.clock_ms = tuned.clock_ms;
    selector_.emplace(std::move(policy));
    for (const auto& offer : offered) {
        auto& arm = *arms_.emplace_back(std::make_unique<Arm>());
        arm.name = offer.name;
        arm.has_chain = offer.chain != nullptr;
        arm.chain.attach(offer.chain);
        auto* const chain = arm.has_chain ? &arm.chain : nullptr;
        auto setup = lane_setup(backend_, config_, max_rows_, chain);
        spec::bind_chain_arm(setup, offer, chain);
        (void)spec::make_block_drafter(arm.drafter, setup);
        (void)selector_->add(*arm.drafter, offer.name, offer.probe_min_tokens, offer.available, offer.wins_ties,
                             offer.probe_max_tokens);
    }
    speculator_.emplace(*selector_, target_);
}

bool LaneSpeculator::same_arms(const std::vector<spec::ChainArm>& offered) const {
    if (offered.size() != arms_.size()) return false;
    for (std::size_t a = 0; a < offered.size(); ++a)
        if (offered[a].name != arms_[a]->name || (offered[a].chain != nullptr) != arms_[a]->has_chain) return false;
    return true;
}

void LaneSpeculator::start(std::uint32_t anchor, std::span<const std::uint32_t> stream) {
    if (stream.empty() || stream.back() != anchor)
        throw std::invalid_argument("lane speculator: the stream must end with the anchor");
    if (target_.open()) throw std::logic_error("lane speculator: start over an uncommitted window");
    const std::uint64_t position = stream.size() - 1U;  // committed positions; the anchor is the next row
    // The engine's model drafter, restarted at (anchor, position) when its inputs for the lane are complete.
    const auto restart = [&]() -> spec::ChainDrafter* {
        if (!backend_.lane_speculation_ready(lane_)) {
            ++ready_refusals_;
            return nullptr;
        }
        spec::ChainDrafter* const engine = backend_.lane_chain_drafter(lane_, anchor, position);
        if (!engine) ++chain_refusals_;
        return engine;
    };
    if (!started()) {
        if (!backend_.lane_speculation_ready(lane_)) {
            lookup_only_ = true;
            ++ready_refusals_;
        }
        // Two or more arms: the shared selector (the command line's rule: fewer arms = the single drafter).
        auto offered = lookup_only_ ? std::vector<spec::ChainArm>{} : backend_.lane_chain_arms(lane_, anchor, position);
        if (offered.size() >= 2U) {
            build_arms(offered);
            ++chain_starts_;
        } else {
            spec::ChainDrafter* const engine =
                lookup_only_ ? nullptr : backend_.lane_chain_drafter(lane_, anchor, position);
            if (!lookup_only_ && !engine) ++chain_refusals_;
            chain_.attach(engine);
            if (engine) ++chain_starts_;
            build(engine != nullptr);
        }
    } else if (selector_) {
        std::vector<spec::ChainArm> offered;
        if (!backend_.lane_speculation_ready(lane_)) {
            ++ready_refusals_;
        } else {
            offered = backend_.lane_chain_arms(lane_, anchor, position);
            if (!same_arms(offered)) {
                ++chain_refusals_;
                offered.clear();
            }
        }
        if (!offered.empty()) {
            for (std::size_t a = 0; a < offered.size(); ++a) arms_[a]->chain.attach(offered[a].chain);
            ++chain_starts_;
        } else {
            // The arms' chains are fixed at construction: a lookup-only lane gets one drafter without a chain (the
            // lookup index is rebuilt from the whole stream below).
            lookup_only_ = true;
            chain_.attach(nullptr);
            build(false);
        }
    } else if (chain_.engine() != nullptr) {
        if (spec::ChainDrafter* const engine = restart()) {
            chain_.attach(engine);
            ++chain_starts_;
        } else {
            // The BlockDrafter's chain is fixed at construction: a lookup-only lane gets a drafter without one (the
            // lookup index is rebuilt from the whole stream below).
            lookup_only_ = true;
            chain_.attach(nullptr);
            build(false);
        }
    }
    if (seen_ > stream.size()) throw std::logic_error("lane speculator: the stream is shorter than the one it saw");
    const auto unseen = stream.subspan(static_cast<std::size_t>(seen_));
    if (selector_)
        selector_->commit(unseen);
    else
        drafter_->commit(unseen);
    seen_ = stream.size();
    speculator_->start(anchor);
    active_ = true;
}

spec::StepRecord LaneSpeculator::step(std::vector<std::uint32_t>& out, const spec::StepParams& params) {
    if (!active_ || !speculator_) throw std::logic_error("lane speculator: step while not active");
    const std::size_t before = out.size();
    const auto record = speculator_->step(out, params);
    seen_ += out.size() - before;  // the drafter committed the emitted ids (the last one is the new anchor)
    return record;
}

}  // namespace strix::serve
