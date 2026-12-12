#pragma once

// Width planning of the resident block drafter: strix::spec::VerifyWidthOptimizer (verify_width_optimizer.hpp) bound
// to the drafter's lanes. Home: shared (strix::spec::dflash), host, backend-neutral.
//
// EXACT: proposal and scheduling policy only. The target verifier decides every emitted token, so no plan changes an
// output id.
//
// One round of a lane:
//   1. draft_depth(slot): the lane's burst gear B in {4, 8, 16} (AsymmetricBurstController), bounded by the drafter's
//      block, gives the proposals to draft, B - 1. head_depths() gives the cohort's per-lane head rows under the row
//      budget: only these rows are packed for the head (row_ops::PackRaggedHeadRows).
//   2. The pass returns each proposal's selector probability p1 (and the runner-up's p2 when the reply carries it).
//   3. plan_solo() cuts one lane's verify width with the 15-slot Dinkelbach and plans the free-tile micro-tree;
//      plan_cohort() cuts every lane jointly (rag-packed d_i, C = 1..8).
//   4. observe_round() moves the lane's gear from the round's accepted count; observe_*_ms() feed the cost model.
//
// Nothing of one model or one machine is compiled in: WidthPlannerConfig has no usable default. The burst thresholds
// and the micro-tree thresholds come from the model's drafter policy, the cost shape from a load-time calibration and
// the row caps from the route; an unset or inverted configuration is refused (the burst hold threshold is never above
// its promote threshold, so a steady accepted count settles on one gear).
//
// A reply that carries only p1 leaves p2 unknown. The planner then uses the largest runner-up the pick admits,
// p2 = min(p1, 1 - p1), and marks the plan `p2_bounded`: the margin term of the survival model is a bound there, not
// a measurement, and the micro-tree (which needs a measured runner-up) is not planned.

#include "strix/spec/verify_width_optimizer.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec::dflash {

// No field has a usable default: an unset configuration is refused.
struct WidthPlannerConfig {
    std::uint32_t block = 0U;                 // the drafter's block rows (>= 2); a lane drafts at most block - 1
    std::uint32_t lanes = 0U;                 // lane slots (>= 1)
    std::uint32_t max_total_rows = 0U;        // verify rows of one cohort round (>= 1)
    std::uint32_t solo_verify_rows = 0U;      // widest solo verify launch of the route, anchor included (>= 1)
    std::uint32_t context_block_tokens = 0U;  // tokens per context block of the cost model (>= 1)
    BurstHysteresisConfig burst{};            // model drafter policy; hold <= promote or the planner refuses it
    MicroTreeConfig micro_tree{};             // model drafter policy
    OnlineStepCostModel::Config cost{};       // load-time calibration shape
    LogisticSurvivalModel survival{};
};

struct SoloWidthPlan {
    std::uint32_t gear_block = 8U;   // B of the lane's gear, bounded by the drafter's block
    std::uint32_t drafted = 0U;      // proposals the pass returned
    bool p2_bounded = false;         // p2 was not supplied: min(p1, 1 - p1)
    SoloWidthDecision width{};       // verify rows = 1 + width.draft_count
    MicroTreePlan tree{};            // inactive unless p2 was measured and a pivot qualifies
};

struct CohortLaneView {
    std::uint32_t slot = 0U;
    std::uint32_t position = 0U;        // the lane's anchor position (context length)
    std::span<const float> p1{};        // per drafted proposal
    std::span<const float> p2{};        // empty: unknown
};

struct CohortWidthPlan {
    bool joint = false;                  // the joint Dinkelbach ran (C <= kVerifyOptMaxCohortLanes)
    bool p2_bounded = false;
    std::uint32_t lanes = 0U;
    std::uint32_t total_verify_rows = 0U;  // C + sum of lane_drafts
    CohortWidthDecision width{};
    std::vector<std::uint32_t> lane_drafts;  // verify drafts d_i per lane, in the views' order
};

class ResidentWidthPlanner {
public:
    explicit ResidentWidthPlanner(const WidthPlannerConfig& config)
        : config_(checked(config)),
          optimizer_(OnlineStepCostModel(config.cost), config.survival, config.micro_tree),
          gears_(config.lanes, AsymmetricBurstController(config.burst)) {}

    [[nodiscard]] const WidthPlannerConfig& config() const noexcept { return config_; }
    [[nodiscard]] VerifyWidthOptimizer& optimizer() noexcept { return optimizer_; }
    [[nodiscard]] const VerifyWidthOptimizer& optimizer() const noexcept { return optimizer_; }
    [[nodiscard]] const AsymmetricBurstController& gear(std::uint32_t slot) const { return gears_.at(slot); }

    // B of the lane's next pass: its gear, bounded by the drafter's block.
    [[nodiscard]] std::uint32_t gear_block(std::uint32_t slot) const {
        return std::min(gears_.at(slot).block_size(), config_.block);
    }
    // Proposals the lane's next pass drafts.
    [[nodiscard]] std::uint32_t draft_depth(std::uint32_t slot) const { return gear_block(slot) - 1U; }

    // Head rows per lane of one cohort pass: each lane's draft_depth, lowered from the deepest lanes down until the
    // round fits the verify row budget (sum of 1 + depth <= max_total_rows). Returns the packed head rows.
    std::uint32_t head_depths(std::span<const std::uint32_t> slots, std::span<std::uint32_t> depths) const {
        if (slots.size() != depths.size() || slots.empty() || slots.size() > config_.max_total_rows)
            throw std::invalid_argument("DFlash width planner: invalid cohort for head depths");
        std::uint32_t total = 0U;
        for (std::size_t i = 0U; i < slots.size(); ++i) total += depths[i] = draft_depth(slots[i]);
        const auto budget = config_.max_total_rows - static_cast<std::uint32_t>(slots.size());
        while (total > budget) {
            // The deepest lane gives up one row; ties go to the later lane, so the order is fixed.
            std::size_t deepest = 0U;
            for (std::size_t i = 1U; i < depths.size(); ++i)
                if (depths[i] >= depths[deepest]) deepest = i;
            --depths[deepest];
            --total;
        }
        return total;
    }

    // Drafts a solo round of the lane may verify: its gear and the route's solo verify rows, less the anchor.
    [[nodiscard]] std::uint32_t solo_draft_cap(std::uint32_t slot) const {
        return std::min(gear_block(slot), config_.solo_verify_rows) - 1U;
    }

    // Solo verify width from the pass's own proposal probabilities, bounded by solo_draft_cap(slot).
    [[nodiscard]] SoloWidthPlan plan_solo(std::uint32_t slot, std::span<const float> p1, std::span<const float> p2,
                                          std::uint32_t position, DraftSurvivalCalibration* feedback = nullptr) const {
        SoloWidthPlan out;
        out.gear_block = gear_block(slot);
        const auto candidates = make_candidates(p1, p2, solo_draft_cap(slot), out.p2_bounded);
        out.drafted = candidates.count;
        const auto forecast = feedback ? feedback->begin_pass(optimizer_.survival_model(), candidates, position)
                                       : std::span<const double>{};
        out.width = optimizer_.optimize_solo(candidates, context_blocks(position), -1.0, forecast);
        out.tree = out.p2_bounded ? chain_only(out.width.draft_count)
                                  : optimizer_.plan_solo_micro_tree(candidates, out.width.draft_count);
        return out;
    }

    // Joint verify widths of a cohort. More lanes than the joint solver admits keep their drafted depth, bounded by
    // the row budget as head_depths bounds it.
    [[nodiscard]] CohortWidthPlan plan_cohort(std::span<const CohortLaneView> lanes) const {
        if (lanes.empty() || lanes.size() > config_.max_total_rows)
            throw std::invalid_argument("DFlash width planner: invalid cohort");
        CohortWidthPlan out;
        out.lanes = static_cast<std::uint32_t>(lanes.size());
        out.lane_drafts.resize(lanes.size());
        std::uint32_t position = 0U;
        for (const auto& lane : lanes) {
            (void)gears_.at(lane.slot);
            position = std::max(position, lane.position);
        }
        if (lanes.size() > kVerifyOptMaxCohortLanes) {
            std::uint32_t total = 0U;
            for (std::size_t i = 0U; i < lanes.size(); ++i)
                total += out.lane_drafts[i] = std::min<std::uint32_t>(
                    static_cast<std::uint32_t>(lanes[i].p1.size()), config_.block - 1U);
            const auto budget = config_.max_total_rows - out.lanes;
            while (total > budget) {
                std::size_t deepest = 0U;
                for (std::size_t i = 1U; i < lanes.size(); ++i)
                    if (out.lane_drafts[i] >= out.lane_drafts[deepest]) deepest = i;
                --out.lane_drafts[deepest];
                --total;
            }
            out.total_verify_rows = out.lanes + total;
            return out;
        }
        std::array<LaneDraftCandidates, kVerifyOptMaxCohortLanes> candidates{};
        for (std::size_t i = 0U; i < lanes.size(); ++i) {
            bool bounded = false;
            candidates[i] = make_candidates(lanes[i].p1, lanes[i].p2, config_.block - 1U, bounded);
            out.p2_bounded = out.p2_bounded || bounded;
        }
        // The longest context prices the round: every lane's verify rows share the launch.
        out.width = optimizer_.optimize_cohort(std::span(candidates).first(lanes.size()), context_blocks(position),
                                               std::min(config_.max_total_rows, kVerifyOptMaxTotalRows));
        out.joint = true;
        out.total_verify_rows = out.width.total_verify_rows;
        for (std::size_t i = 0U; i < lanes.size(); ++i) out.lane_drafts[i] = out.width.lane_drafts[i];
        return out;
    }

    // The lane's completed round: accepted = the round's emitted tokens (the target's own token and every accepted
    // draft, >= 1). Returns B of the lane's next pass.
    std::uint32_t observe_round(std::uint32_t slot, std::uint32_t accepted) {
        (void)gears_.at(slot).observe_round(std::max(accepted, 1U));
        return gear_block(slot);
    }
    void observe_verify_ms(std::uint32_t rows, std::uint32_t position, double ms) noexcept {
        optimizer_.cost_model().observe_verify_ms(rows, context_blocks(position), ms);
    }
    void observe_draft_ms(double ms) noexcept { optimizer_.cost_model().observe_draft_ms(ms); }
    void reset_lane(std::uint32_t slot) { gears_.at(slot).reset(); }

    [[nodiscard]] std::uint32_t context_blocks(std::uint32_t position) const noexcept {
        return position / config_.context_block_tokens;
    }

    [[nodiscard]] static LaneDraftCandidates make_candidates(std::span<const float> p1, std::span<const float> p2,
                                                             std::uint32_t max_drafts, bool& p2_bounded) {
        if (!p2.empty() && p2.size() != p1.size())
            throw std::invalid_argument("DFlash width planner: p1 and p2 differ in length");
        LaneDraftCandidates out;
        out.count = static_cast<std::uint32_t>(std::min<std::size_t>(p1.size(), kVerifyOptMaxDepth));
        out.max_admitted = std::min(max_drafts, kVerifyOptMaxDepth);
        p2_bounded = p2.empty();
        for (std::uint32_t j = 0U; j < out.count; ++j) {
            const float top = clamp01(p1[j]);
            out.p1[j] = top;
            // No two candidates outweigh the whole: a runner-up is at most the pick and at most the rest.
            out.p2[j] = std::min(p2.empty() ? 1.0F : clamp01(p2[j]), std::min(top, 1.0F - top));
        }
        return out;
    }

private:
    [[nodiscard]] static const WidthPlannerConfig& checked(const WidthPlannerConfig& config) {
        if (config.block < 2U || config.lanes == 0U || config.context_block_tokens == 0U ||
            config.max_total_rows == 0U || config.solo_verify_rows == 0U)
            throw std::invalid_argument("DFlash width planner: unset or invalid configuration");
        return config;
    }
    [[nodiscard]] static float clamp01(float value) noexcept {
        return value >= 0.0F ? (value <= 1.0F ? value : 1.0F) : 0.0F;  // NaN -> 0
    }
    // The verified chain with no branch (parent_row of row r is r - 1).
    [[nodiscard]] MicroTreePlan chain_only(std::uint32_t drafts) const noexcept {
        LaneDraftCandidates chain;  // zero probabilities: no step qualifies as a pivot
        chain.count = std::min(drafts, kVerifyOptMaxDepth);
        return optimizer_.plan_solo_micro_tree(chain, drafts);
    }

    WidthPlannerConfig config_;
    VerifyWidthOptimizer optimizer_;
    std::vector<AsymmetricBurstController> gears_;
};

}  // namespace strix::spec::dflash
