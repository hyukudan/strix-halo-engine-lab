#pragma once

// Burst depth selector of a speculative decode route: the resident width planner (width_planner.hpp: three burst
// gears B in {4, 8, 16} with hysteresis, and the logistic-survival Dinkelbach cut of the verify width) bound to a
// route's verify launches. Home: shared (strix::spec::dflash), host, backend-neutral. It serves a block drafter (one
// pass drafts B - 1 proposals) and a chained drafter (the chain stops at B - 1 predictor steps) alike.
//
// EXACT in the emitted ids: proposal and scheduling policy only. The target verifier decides every emitted token.
//
// One round of a lane:
//   draft_limit(slot, limit)   before drafting: proposals the lane drafts, min(limit, B - 1). B is the lane's gear,
//                              bounded by the model's largest block and by the route's widest verify launch.
//   verify_drafts(slot, ...)   after drafting: the leading drafts worth verifying, the d in 0..drafted that maximises
//                              expected tokens / predicted round time (LogisticSurvivalModel over p1, p2 and the step;
//                              OnlineStepCostModel over the route's launch widths). Until one verify launch has been
//                              measured the cost table is only a declared shape, so the cut is not applied.
//   observe_round(slot, ...)   after the verify: the emitted count moves the gear, the measured times feed the costs.
//
// Nothing of one model or one machine is compiled in. BurstDepthPolicy is the model's drafter policy
// ([drafter.policy.burst] of the model specification, burst_depth_policy() reads it); BurstDepthRoute is what the
// route admits (its verify launch widths). The cost shape is relative: the first measured launch scales it.

#include "strix/model_description.hpp"
#include "strix/spec/dflash/survival_receipt.hpp"
#include "strix/spec/dflash/width_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::spec::dflash {

inline constexpr std::string_view burst_depth_identity = "burst-depth-b4-b8-b16-dinkelbach-v1";
inline constexpr std::string_view burst_feedback_identity = "mtp-burst-survival-feedback@1";

// Admission of the selector on a decode route. It is a draft schedule, so it follows the rule of the opt-in draft
// sources: FAST and TURBO admit it; EXACT and baseline runs decline it; a route without the greedy verify window, a
// sampled selection, a controller that owns the chain cut and a model without a declared policy decline it.
enum class BurstDepthAdmission : std::uint8_t { off, tier, route, selection, controller, policy, on };
[[nodiscard]] constexpr const char* burst_depth_admission_name(BurstDepthAdmission admission) noexcept {
    switch (admission) {
        case BurstDepthAdmission::off: return "off";
        case BurstDepthAdmission::tier: return "tier";
        case BurstDepthAdmission::route: return "route";
        case BurstDepthAdmission::selection: return "selection";
        case BurstDepthAdmission::controller: return "controller";
        case BurstDepthAdmission::policy: return "policy";
        case BurstDepthAdmission::on: return "on";
    }
    return "off";
}
[[nodiscard]] constexpr BurstDepthAdmission resolve_burst_depth(bool requested, bool tier_admitted,
    bool native_prefix_window, bool greedy, bool ordinary_controller, bool model_declares) noexcept {
    if (!requested) return BurstDepthAdmission::off;
    if (!tier_admitted) return BurstDepthAdmission::tier;
    if (!native_prefix_window) return BurstDepthAdmission::route;
    if (!greedy) return BurstDepthAdmission::selection;
    if (!ordinary_controller) return BurstDepthAdmission::controller;
    if (!model_declares) return BurstDepthAdmission::policy;
    return BurstDepthAdmission::on;
}

// The model's drafter policy. No field has a usable default: an unset policy is refused.
struct BurstDepthPolicy {
    std::uint32_t max_block = 0U;             // largest gear the model's drafter is trained for (4, 8 or 16)
    BurstHysteresisConfig burst{};
    double tail_step_slope = 0.0;             // LogisticSurvivalModel: extra log-odds decay per step past 2
    std::uint32_t context_block_tokens = 0U;  // tokens per context block of the cost table
    double cost_ema_alpha = 0.0;
    std::vector<std::uint32_t> cost_ctx_anchors;  // context blocks, strictly ascending
    // Relative cost shape of one verify launch: base (one row, empty context), per further row, per context block;
    // then the drafter pass and the fixed round overhead until they are measured.
    double shape_base = 0.0, shape_per_row = 0.0, shape_per_ctx_block = 0.0, shape_draft = 0.0, shape_overhead = 0.0;
};

// What the route admits.
struct BurstDepthRoute {
    std::uint32_t lanes = 1U;
    std::vector<std::uint32_t> verify_widths;  // rows of the verify launches a lane can take, ascending (1 = serial)
    std::uint32_t max_total_rows = 0U;         // verify rows of one cohort round (0: lanes x the widest launch)
    bool survival_feedback = false;            // opt-in, solo cost-model cycles only
};

// The verifier can evaluate a different tail than the one the chain proposed. Only the leading predictor
// rows that still belong to this pass can label its forecasts. An absent observation conveys no evidence.
struct BurstObservation {
    std::uint32_t verified = 0U, accepted = 0U;
    std::size_t predictor_rows = 0U;
};

namespace detail {
template <class T>
[[nodiscard]] inline const T& burst_field(const model_description::Value::Table& table, std::string_view key) {
    if (const auto it = table.find(key); it != table.end())
        if (const auto* value = std::get_if<T>(&it->second.data)) return *value;
    throw std::invalid_argument("drafter.policy.burst: missing or mistyped field " + std::string(key));
}
[[nodiscard]] inline double burst_number(const model_description::Value::Table& table, std::string_view key) {
    if (const auto it = table.find(key); it != table.end()) {
        if (const auto* value = std::get_if<double>(&it->second.data)) return *value;
        if (const auto* whole = std::get_if<std::int64_t>(&it->second.data)) return static_cast<double>(*whole);
    }
    throw std::invalid_argument("drafter.policy.burst: missing or mistyped field " + std::string(key));
}
[[nodiscard]] inline std::uint32_t burst_count(const model_description::Value::Table& table, std::string_view key) {
    const auto value = burst_field<std::int64_t>(table, key);
    if (value < 0 || value > 0x7fffffffLL)
        throw std::invalid_argument("drafter.policy.burst: field out of range " + std::string(key));
    return static_cast<std::uint32_t>(value);
}
}  // namespace detail

// [drafter.policy.burst] of a model specification; nullopt when the model declares none.
[[nodiscard]] inline std::optional<BurstDepthPolicy> burst_depth_policy(const model_description::ModelDescription& model) {
    const auto* value = model.find("drafter.policy.burst");
    if (value == nullptr) return std::nullopt;
    const auto* row = std::get_if<model_description::Value::Table>(&value->data);
    if (row == nullptr) throw std::invalid_argument("drafter.policy.burst is not a table");
    BurstDepthPolicy policy;
    policy.max_block = detail::burst_count(*row, "max_block");
    policy.burst.b8_to_b16_promote = detail::burst_count(*row, "b8_to_b16_promote");
    policy.burst.b16_hold_min = detail::burst_count(*row, "b16_hold_min");
    policy.burst.b4_enter_ema = detail::burst_number(*row, "b4_enter_ema");
    policy.burst.b4_recover_min = detail::burst_count(*row, "b4_recover_min");
    policy.burst.ema_alpha = detail::burst_number(*row, "ema_alpha");
    policy.burst.initial_ema = detail::burst_number(*row, "initial_ema");
    policy.tail_step_slope = detail::burst_number(*row, "tail_step_slope");
    policy.context_block_tokens = detail::burst_count(*row, "context_block_tokens");
    policy.cost_ema_alpha = detail::burst_number(*row, "cost_ema_alpha");
    for (const auto& anchor : detail::burst_field<model_description::Value::Array>(*row, "cost_ctx_anchors")) {
        const auto* blocks = std::get_if<std::int64_t>(&anchor.data);
        if (blocks == nullptr || *blocks < 0 || *blocks > 0x7fffffffLL)
            throw std::invalid_argument("drafter.policy.burst: cost_ctx_anchors holds context block counts");
        policy.cost_ctx_anchors.push_back(static_cast<std::uint32_t>(*blocks));
    }
    const auto& shape = detail::burst_field<model_description::Value::Array>(*row, "cost_shape");
    if (shape.size() != 5U)
        throw std::invalid_argument("drafter.policy.burst: cost_shape is [base, per_row, per_ctx_block, draft, overhead]");
    double* const fields[5] = {&policy.shape_base, &policy.shape_per_row, &policy.shape_per_ctx_block, &policy.shape_draft,
        &policy.shape_overhead};
    for (std::size_t i = 0; i < 5U; ++i) {
        if (const auto* real = std::get_if<double>(&shape[i].data)) *fields[i] = *real;
        else if (const auto* whole = std::get_if<std::int64_t>(&shape[i].data)) *fields[i] = static_cast<double>(*whole);
        else throw std::invalid_argument("drafter.policy.burst: cost_shape holds numbers");
    }
    return policy;
}
[[nodiscard]] inline std::optional<BurstDepthPolicy> burst_depth_policy(std::string_view declaration) {
    if (declaration.empty()) return std::nullopt;
    return burst_depth_policy(model_description::parse(declaration));
}

// The same policy from a model's generated constants (include/strix/model_data/<ident>.hpp, [drafter.policy.burst]):
// STRIX_MODEL_BURST_DEPTH_POLICY(strix::model_data::<ident>) is what an engine binds; every model binds it the same way.
struct BurstDepthPolicyData {
    std::int64_t max_block, b8_to_b16_promote, b16_hold_min, b4_recover_min, context_block_tokens;
    double b4_enter_ema, ema_alpha, initial_ema, tail_step_slope, cost_ema_alpha;
    std::span<const std::int64_t> cost_ctx_anchors;
    std::span<const double> cost_shape;  // [base, per_row, per_ctx_block, draft, overhead]
};
[[nodiscard]] inline BurstDepthPolicy burst_depth_policy(const BurstDepthPolicyData& data) {
    const auto count = [](std::int64_t value) {
        if (value < 0 || value > 0x7fffffffLL) throw std::invalid_argument("drafter.policy.burst: field out of range");
        return static_cast<std::uint32_t>(value);
    };
    if (data.cost_shape.size() != 5U)
        throw std::invalid_argument("drafter.policy.burst: cost_shape is [base, per_row, per_ctx_block, draft, overhead]");
    BurstDepthPolicy policy;
    policy.max_block = count(data.max_block);
    policy.burst.b8_to_b16_promote = count(data.b8_to_b16_promote);
    policy.burst.b16_hold_min = count(data.b16_hold_min);
    policy.burst.b4_enter_ema = data.b4_enter_ema;
    policy.burst.b4_recover_min = count(data.b4_recover_min);
    policy.burst.ema_alpha = data.ema_alpha;
    policy.burst.initial_ema = data.initial_ema;
    policy.tail_step_slope = data.tail_step_slope;
    policy.context_block_tokens = count(data.context_block_tokens);
    policy.cost_ema_alpha = data.cost_ema_alpha;
    for (const auto anchor : data.cost_ctx_anchors) policy.cost_ctx_anchors.push_back(count(anchor));
    policy.shape_base = data.cost_shape[0];
    policy.shape_per_row = data.cost_shape[1];
    policy.shape_per_ctx_block = data.cost_shape[2];
    policy.shape_draft = data.cost_shape[3];
    policy.shape_overhead = data.cost_shape[4];
    return policy;
}
#define STRIX_MODEL_BURST_DEPTH_POLICY(MODEL)                                                                          \
    ::strix::spec::dflash::burst_depth_policy(::strix::spec::dflash::BurstDepthPolicyData{                             \
        MODEL::drafter::policy::burst::max_block, MODEL::drafter::policy::burst::b8_to_b16_promote,                    \
        MODEL::drafter::policy::burst::b16_hold_min, MODEL::drafter::policy::burst::b4_recover_min,                    \
        MODEL::drafter::policy::burst::context_block_tokens, MODEL::drafter::policy::burst::b4_enter_ema,              \
        MODEL::drafter::policy::burst::ema_alpha, MODEL::drafter::policy::burst::initial_ema,                          \
        MODEL::drafter::policy::burst::tail_step_slope, MODEL::drafter::policy::burst::cost_ema_alpha,                 \
        MODEL::drafter::policy::burst::cost_ctx_anchors, MODEL::drafter::policy::burst::cost_shape})

// Rows of the block the route can run: the model's largest gear, bounded by the route's widest verify launch.
[[nodiscard]] inline std::uint32_t burst_route_block(const BurstDepthPolicy& policy, const BurstDepthRoute& route) {
    const std::uint32_t widest = route.verify_widths.empty() ? 0U : route.verify_widths.back();
    return std::min({policy.max_block, widest, kVerifyOptMaxBlock});
}

// The planner configuration of a policy on a route. Throws std::invalid_argument naming what is unset.
[[nodiscard]] inline WidthPlannerConfig burst_planner_config(const BurstDepthPolicy& policy, const BurstDepthRoute& route) {
    if (policy.max_block != 4U && policy.max_block != 8U && policy.max_block != 16U)
        throw std::invalid_argument("burst depth: max_block must be 4, 8 or 16");
    if (route.lanes == 0U || route.verify_widths.empty())
        throw std::invalid_argument("burst depth: the route admits no verify launch");
    for (std::size_t i = 0; i < route.verify_widths.size(); ++i)
        if (route.verify_widths[i] == 0U || (i != 0U && route.verify_widths[i] <= route.verify_widths[i - 1U]))
            throw std::invalid_argument("burst depth: verify widths must be strictly ascending and positive");
    if (route.verify_widths.size() > OnlineStepCostModel::kMaxWidthBuckets ||
        policy.cost_ctx_anchors.size() > OnlineStepCostModel::kMaxCtxAnchors || policy.cost_ctx_anchors.empty())
        throw std::invalid_argument("burst depth: too many verify widths or context anchors, or no anchor");
    WidthPlannerConfig config;
    config.block = burst_route_block(policy, route);
    if (config.block < 2U) throw std::invalid_argument("burst depth: the route verifies no draft row");
    config.lanes = route.lanes;
    config.solo_verify_rows = config.block;
    const std::uint64_t cohort_rows = route.max_total_rows != 0U
        ? route.max_total_rows : std::uint64_t{route.lanes} * route.verify_widths.back();
    config.max_total_rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(cohort_rows, 0x7fffffffU));
    config.context_block_tokens = policy.context_block_tokens;
    config.burst = policy.burst;
    // The micro-tree is not bound by a chain route (it needs a tree verify launch); the thresholds only have to be a
    // valid configuration: a branch would need at least `block` free rows, which no priced launch leaves.
    config.micro_tree.max_total_rows = config.block;
    config.micro_tree.min_free_rows = config.block;
    config.micro_tree.max_branch_rows = config.block;
    config.micro_tree.max_log_margin = 1.0;
    config.micro_tree.min_top2_mass = 1.0;
    config.cost.ema_alpha = policy.cost_ema_alpha;
    config.cost.width_bucket_count = route.verify_widths.size();
    std::copy(route.verify_widths.begin(), route.verify_widths.end(), config.cost.width_buckets.begin());
    config.cost.ctx_anchor_count = policy.cost_ctx_anchors.size();
    std::copy(policy.cost_ctx_anchors.begin(), policy.cost_ctx_anchors.end(), config.cost.ctx_anchors.begin());
    config.cost.shape_base_ms = policy.shape_base;
    config.cost.shape_per_row_ms = policy.shape_per_row;
    config.cost.shape_per_ctx_block_ms = policy.shape_per_ctx_block;
    config.cost.draft_ms = policy.shape_draft;
    config.cost.overhead_ms = policy.shape_overhead;
    config.survival.tail_step_slope = policy.tail_step_slope;
    return config;
}

struct BurstDepthStats {
    std::uint64_t rounds = 0;
    std::uint64_t gear_rounds[3]{};          // rounds drafted in B4, B8, B16
    std::uint64_t promotions = 0, demotions = 0;
    std::uint64_t limited = 0;               // rounds whose draft limit the gear lowered
    std::uint64_t cuts = 0, drafts_cut = 0;  // rounds the Dinkelbach cut shortened / drafts it removed
    std::uint64_t uncalibrated = 0;          // rounds the cut was skipped for want of a measured launch
    std::uint64_t drafted = 0, kept = 0, emitted = 0;
};

class BurstDepthSelector {
public:
    BurstDepthSelector(const BurstDepthPolicy& policy, const BurstDepthRoute& route)
        : planner_(burst_planner_config(policy, route)), model_block_(policy.max_block),
          feedback_(route.survival_feedback ? route.lanes : 0U) {}

    [[nodiscard]] const ResidentWidthPlanner& planner() const noexcept { return planner_; }
    [[nodiscard]] const BurstDepthStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const DraftSurvivalCalibration* feedback(std::uint32_t slot) const {
        return feedback_.empty() ? nullptr : &feedback_.at(slot).model;
    }
    // Rows of the widest block this route runs; below the model's block when the route's verify launch is narrower.
    [[nodiscard]] std::uint32_t route_block() const noexcept { return planner_.config().block; }
    [[nodiscard]] std::uint32_t model_block() const noexcept { return model_block_; }
    [[nodiscard]] std::uint32_t gear_block(std::uint32_t slot) const { return planner_.gear_block(slot); }
    [[nodiscard]] bool calibrated() const noexcept { return planner_.optimizer().cost_model().calibrated(); }

    // Proposals the lane drafts this round.
    [[nodiscard]] std::uint32_t draft_limit(std::uint32_t slot, std::uint32_t limit) {
        const std::uint32_t depth = planner_.draft_depth(slot);
        if (!feedback_.empty()) feedback_[slot].kept = 0U;  // a previous uncommitted cycle is abandoned
        ++stats_.gear_rounds[gear_index(planner_.gear(slot).gear())];
        if (depth < limit) ++stats_.limited;
        return std::min(limit, depth);
    }

    // Leading drafts of the lane worth verifying. p1: the drafter's probability of each draft; p2: the runner-up's
    // (empty: unknown, the planner bounds it). `position`: the lane's anchor position (context length).
    [[nodiscard]] std::uint32_t verify_drafts(std::uint32_t slot, std::span<const float> p1, std::span<const float> p2,
        std::uint32_t position) {
        const auto drafted = static_cast<std::uint32_t>(p1.size());
        stats_.drafted += drafted;
        auto* lane = feedback_.empty() ? nullptr : &feedback_.at(slot);
        if (lane) lane->kept = 0U;
        if (drafted == 0U) return 0U;
        if (p2.size() != p1.size()) p2 = {};
        if (!calibrated()) {
            if (lane) {
                (void)planner_.plan_solo(slot, p1, p2, position, &lane->model);
                lane->kept = drafted;  // collect evidence, never apply a cut before measuring a verify launch
            }
            ++stats_.uncalibrated;
            stats_.kept += drafted;
            return drafted;
        }
        last_ = planner_.plan_solo(slot, p1, p2, position, lane ? &lane->model : nullptr);
        const std::uint32_t kept = std::min(last_.width.draft_count, drafted);
        if (lane) lane->kept = kept;
        if (kept < drafted) {
            ++stats_.cuts;
            stats_.drafts_cut += drafted - kept;
        }
        stats_.kept += kept;
        return kept;
    }
    // The plan of the last calibrated verify_drafts() (diagnostics).
    [[nodiscard]] const SoloWidthPlan& last_plan() const noexcept { return last_; }

    // Joint cut of a cohort round (C <= 8 lanes solve jointly; wider cohorts keep their drafted depth under the
    // row budget). Not applied by a route that has no measured cohort launch: check calibrated() first.
    [[nodiscard]] CohortWidthPlan verify_cohort(std::span<const CohortLaneView> lanes) const {
        return planner_.plan_cohort(lanes);
    }

    // The lane's completed round. emitted: tokens the round emitted (the target's own token and every accepted draft);
    // verify_rows: rows of the verify launch (0: not measured); the times are host wall ms (negative: not measured).
    void observe_round(std::uint32_t slot, std::uint32_t emitted, std::uint32_t verify_rows, std::uint32_t position,
        double verify_ms, double draft_ms, BurstObservation observation = {}) {
        const std::uint32_t before = planner_.gear(slot).block_size();
        if (!feedback_.empty()) {
            auto& lane = feedback_[slot];
            const auto kept = std::exchange(lane.kept, 0U);
            if (kept && observation.accepted <= observation.verified) {
                const auto n = static_cast<std::uint32_t>(std::min<std::size_t>(
                    std::min(kept, observation.verified), observation.predictor_rows));
                lane.model.observe(position, n, std::min(n, observation.accepted), emitted);
            }
        }
        const std::uint32_t after = planner_gear_after(slot, emitted);
        if (after > before) ++stats_.promotions;
        else if (after < before) ++stats_.demotions;
        ++stats_.rounds;
        stats_.emitted += std::max(emitted, 1U);
        if (verify_rows != 0U && verify_ms > 0.0) planner_.observe_verify_ms(verify_rows, position, verify_ms);
        if (draft_ms >= 0.0) planner_.observe_draft_ms(draft_ms);
    }
    void reset_lane(std::uint32_t slot) {
        planner_.reset_lane(slot);
        if (!feedback_.empty()) {
            feedback_[slot].model.reset();
            feedback_[slot].kept = 0U;
        }
    }

    // One line for the startup witness and receipts.
    [[nodiscard]] std::string describe() const {
        const auto& burst = planner_.config().burst;
        return "identity=" + std::string(burst_depth_identity) + " model_block=" + std::to_string(model_block_) +
               " route_block=" + std::to_string(route_block()) + " lanes=" + std::to_string(planner_.config().lanes) +
               " promote=" + std::to_string(burst.b8_to_b16_promote) + " hold=" + std::to_string(burst.b16_hold_min) +
               " b4_recover=" + std::to_string(burst.b4_recover_min);
    }
    [[nodiscard]] std::string receipt() const {
        const auto n = [](std::uint64_t value) { return std::to_string(value); };
        const auto& s = stats_;
        auto out = "{\"identity\":\"" + std::string(burst_depth_identity) + "\",\"model_block\":" + n(model_block_) +
               ",\"route_block\":" + n(route_block()) + ",\"rounds\":" + n(s.rounds) + ",\"b4_rounds\":" +
               n(s.gear_rounds[0]) + ",\"b8_rounds\":" + n(s.gear_rounds[1]) + ",\"b16_rounds\":" + n(s.gear_rounds[2]) +
               ",\"promotions\":" + n(s.promotions) + ",\"demotions\":" + n(s.demotions) + ",\"limited\":" + n(s.limited) +
               ",\"cuts\":" + n(s.cuts) + ",\"drafts_cut\":" + n(s.drafts_cut) + ",\"uncalibrated\":" +
               n(s.uncalibrated) + ",\"drafted\":" + n(s.drafted) + ",\"kept\":" + n(s.kept) + ",\"emitted\":" +
               n(s.emitted) + ",\"calibrated\":" + (calibrated() ? "true" : "false");
        if (!feedback_.empty()) {
            out += ",\"survival_feedback\":{\"identity\":\"" + std::string(burst_feedback_identity) + "\",\"lanes\":[";
            for (std::size_t j = 0U; j < feedback_.size(); ++j) {
                if (j) out += ',';
                out += "{" + survival_evidence_fields(feedback_[j].model.stats()) + "}";
            }
            out += "]}";
        }
        return out + "}";
    }

private:
    [[nodiscard]] static constexpr std::size_t gear_index(BurstGear gear) noexcept {
        return gear == BurstGear::b4 ? 0U : gear == BurstGear::b8 ? 1U : 2U;
    }
    // The gear after the round, as its unbounded block size (so a route-bounded B16 still counts as a promotion).
    [[nodiscard]] std::uint32_t planner_gear_after(std::uint32_t slot, std::uint32_t emitted) {
        static_cast<void>(planner_.observe_round(slot, emitted));
        return planner_.gear(slot).block_size();
    }

    ResidentWidthPlanner planner_;
    std::uint32_t model_block_ = 0U;
    SoloWidthPlan last_{};
    BurstDepthStats stats_;
    struct LaneFeedback {
        DraftSurvivalCalibration model{DraftSurvivalCalibration::default_keep};
        std::uint32_t kept = 0U;
    };
    std::vector<LaneFeedback> feedback_;
};

}  // namespace strix::spec::dflash
