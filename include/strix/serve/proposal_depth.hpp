#pragma once

#include "strix/env_flags.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/spec/batch_verify_planner.hpp"
#include "strix/spec/draft/fixed_depth.hpp"
#include "strix/spec/draft/dual_sam_policy.hpp"

#include <algorithm>
#include <array>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strix::serve {

// Physical rows include the pending anchor. Confidence can further shorten
// the window, but can never widen a grant or the target's admitted capacity.
[[nodiscard]] constexpr std::uint32_t sam_verify_limit(std::uint32_t granted,
                                                        const spec::SamConfig& config) noexcept {
    return config.enabled() ? std::min({granted, config.max_verify_rows, spec::kSamMaxDraft}) : granted;
}

[[nodiscard]] constexpr std::uint32_t padded_verify_width(std::uint32_t active, std::uint32_t capacity) noexcept;

[[nodiscard]] inline bool dynamic_draft_depth_enabled(bool default_on = true) {
    return envcfg::flag("STRIX_SERVE_DYNAMIC_DRAFT_DEPTH", default_on);
}

[[nodiscard]] inline bool resident_round_inputs_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_RESIDENT_ROUND_INPUTS", true, EnvFlagMatch::exact);
    return enabled;
}

// Resident offers share one physical forward. Reserve every anchor before
// testing whether the already-priced draft grants fit that forward.
[[nodiscard]] constexpr bool resident_round_fits(std::span<const std::uint32_t> rooms,
                                                  std::uint32_t physical_rows) noexcept {
    if (rooms.size() > physical_rows) return false;
    auto spare = physical_rows - static_cast<std::uint32_t>(rooms.size());
    for (const auto depth : rooms) {
        if (depth > spare) return false;
        spare -= depth;
    }
    return true;
}

// A pending proposal is an upper bound. The scheduler can spend a prefix
// of it this step while the drafter plans the full requested K for the next.
[[nodiscard]] constexpr std::uint32_t resident_proposal_depth(std::uint32_t requested,
                                                              std::uint32_t prepared) noexcept {
    return std::min(requested, prepared);
}

struct ProposalDepthLane {
    std::span<const double> tried;
    std::span<const double> kept;
    std::uint32_t last_depth = 0;
};

[[nodiscard]] inline double proposal_depth_acceptance(const ProposalDepthLane& lane, std::size_t depth,
                                                      double prior, double weight) noexcept {
    return depth < lane.tried.size() ? (lane.kept[depth] + weight * prior) / (lane.tried[depth] + weight) : prior;
}

// Keep the incumbent probes until every eligible lane has a first-row observation.
// CycleCost indexes verify walls by rows - 1. Mixed prices fold the marginal
// verify cost into draft_row_ms, so use the base draft rate with measured walls.
[[nodiscard]] inline bool plan_ragged_verify(std::span<std::uint32_t> rooms,
                                              std::span<const ProposalDepthLane> lanes,
                                              std::uint32_t spare, const CycleCost& cost,
                                              double draft_ms, double prior, double weight,
                                              std::uint64_t round) {
    const auto n = rooms.size();
    if (n < 2U || n > 16U || lanes.size() != n || spare == 0U) return false;
    std::array<spec::BatchVerifyLane, 16> inputs{};
    std::size_t available = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!rooms[i]) continue;
        if (lanes[i].tried.empty() || lanes[i].tried.front() == 0.0) return false;
        const double p = proposal_depth_acceptance(lanes[i], 0U, prior, std::max(1.0, weight));
        inputs[i] = {p, 1.0, true, rooms[i]};
        available += rooms[i];
    }
    if (!available) return false;
    const auto cap = n + std::min<std::size_t>(available, spare);
    std::vector<double> curve(cap + 1U);
    const auto measured = cost.measured_verify_ms;
    const auto marginal = std::max(0.0, cost.draft_row_ms - draft_ms);
    for (auto rows = n; rows <= cap; ++rows) {
        const double wall = rows <= measured.size() && measured[rows - 1U] > 0.0
            ? measured[rows - 1U]
            : cost.fixed_ms + cost.lane_ms * static_cast<double>(n) + cost.row_ms * static_cast<double>(rows)
                + marginal * static_cast<double>(rows - n);
        curve[rows] = wall + (rows == n ? 0.0 : cost.draft_fixed_ms);
    }
    auto plan = spec::BatchVerifyPlanner::plan(std::span(inputs).first(n), spare, cap,
                                                      {draft_ms, curve, true});
    if (plan.round_ms == 0.0) return false;
    // Match the priced planner's rotating retry. At capacity, move a row
    // from the deepest grant so the probe never displaces an anchor.
    const auto cadence = std::max<std::size_t>(1U, 16U / n);
    const auto probe = (round / cadence) % n;
    if (round % cadence == 0U && rooms[probe] && !lanes[probe].last_depth && !plan.depths[probe]) {
        if (plan.verify_rows == cap) --*std::max_element(plan.depths.begin(), plan.depths.end());
        plan.depths[probe] = 1U;
    }
    for (std::size_t i = 0; i < n; ++i) rooms[i] = static_cast<std::uint32_t>(plan.depths[i]);
    return true;
}

struct ProposalPrefixEstimate {
    std::uint32_t depth = 0;
    double accepted = 0.0;
};

// Stop at the first consistently poor prefix. Unobserved tails can still
// enter a priced round, but a lane that keeps rejecting its first draft
// consumes only its anchor until the next request.
[[nodiscard]] inline ProposalPrefixEstimate measured_proposal_prefix(const ProposalDepthLane& lane, std::uint32_t room,
                                                                      double prior, double weight) noexcept {
    ProposalPrefixEstimate prefix;
    double measured = 1.0, estimated = 1.0;
    while (prefix.depth < room) {
        const auto d = prefix.depth;
        if (d < lane.tried.size() && lane.tried[d] >= 2.0) {
            measured *= lane.kept[d] / lane.tried[d];
            if (measured < 0.25) break;
        }
        estimated *= proposal_depth_acceptance(lane, d, prior, weight);
        prefix.accepted += estimated;
        ++prefix.depth;
    }
    return prefix;
}

// Fixed-K depth of one lane: min(room, K) rows, untrimmed, when the lane's estimated accepted prefix at that depth
// reaches min_accept (0 admits every lane); depth 0 when the switch is off or the lane is not admitted, and the
// lane then keeps the incumbent priced depth. A function of the lane's own tried/kept counts only: it never
// depends on how many lanes are live, and emitted ids never depend on depth (greedy verify keeps target tokens).
[[nodiscard]] inline ProposalPrefixEstimate fixed_lane_prefix(const ProposalDepthLane& lane, std::uint32_t room,
                                                              std::uint32_t fixed, double min_accept, double prior,
                                                              double weight) noexcept {
    ProposalPrefixEstimate prefix;
    const auto depth = std::min(room, fixed);
    if (depth == 0U) return prefix;
    double estimated = 1.0;
    for (std::uint32_t d = 0; d < depth; ++d) {
        estimated *= proposal_depth_acceptance(lane, d, prior, weight);
        prefix.accepted += estimated;
    }
    if (prefix.accepted < min_accept) return {};
    prefix.depth = depth;
    return prefix;
}

// Next depth of the served candidate ladder (1, 2, 4, ... or every depth when calibrated), with the fixed depth
// always offered when it lies inside the ladder's range.
[[nodiscard]] constexpr std::uint32_t next_candidate_depth(std::uint32_t depth, std::uint32_t max_room, bool every,
                                                           std::uint32_t fixed) noexcept {
    const auto next = depth + (every ? 1U : std::min(depth, max_room - depth));
    return fixed > depth && fixed < next ? fixed : next;
}

// The prefix a served round drafts for one lane: the admitted fixed-K prefix, else the trimmed measured prefix.
[[nodiscard]] inline ProposalPrefixEstimate served_proposal_prefix(const ProposalDepthLane& lane, std::uint32_t room,
                                                                   double prior, double weight, std::uint32_t fixed,
                                                                   double min_accept) noexcept {
    if (const auto f = fixed_lane_prefix(lane, room, fixed, min_accept, prior, weight); f.depth != 0U) return f;
    return measured_proposal_prefix(lane, room, prior, weight);
}

// Each lane's acceptance is conditional on reaching that depth. Keep the
// history responsive to changes in the request without aging unobserved tails.
inline void observe_proposal_depth(double& tried, double& kept, bool accepted, bool after_plain) noexcept {
    if (after_plain && accepted && tried > 1.0) {
        kept /= tried;
        tried = 1.0;
    } else if (tried >= 16.0) {
        tried *= 0.5;
        kept *= 0.5;
    }
    tried += 1.0;
    kept += accepted ? 1.0 : 0.0;
}

// A resident verify pass never splits a lane's window. Uniform windows
// have an exact packing count. For ragged windows, a closed next-fit pass
// has fewer free rows than the largest window. Price that bound even when
// another order would pack better.
[[nodiscard]] constexpr std::uint32_t round_verify_pass_bound(
    std::uint32_t width, const spec::MeasuredRoundDepth::Shape& shape, std::uint32_t physical) noexcept {
    if (width == 0U || physical <= shape.depth) return 0U;
    const auto rows = width + shape.draft_rows;
    if (rows <= physical) return 1U;
    const auto window = shape.depth + 1U;
    const bool uniform = shape.draft_lanes == width && shape.draft_rows == std::uint64_t{width} * shape.depth;
    const auto per_pass = uniform ? physical / window : physical - shape.depth;
    return 1U + ((uniform ? width : rows) - 1U) / per_pass;
}

// Price the physical row classes of a uniform split. For ragged splits
// the pass bound also bounds padding at one full bucket per pass.
[[nodiscard]] constexpr std::uint32_t round_verify_physical_rows(
    std::uint32_t width, const spec::MeasuredRoundDepth::Shape& shape,
    std::uint32_t capacity, std::uint32_t passes) noexcept {
    if (passes == 0U) return 0U;
    if (passes == 1U) return padded_verify_width(width + shape.draft_rows, capacity);
    if (shape.draft_lanes != width || shape.draft_rows != std::uint64_t{width} * shape.depth)
        return passes * capacity;
    const auto window = shape.depth + 1U;
    const auto lanes_per_pass = capacity / window;
    const auto tail = width - (passes - 1U) * lanes_per_pass;
    return (passes - 1U) * padded_verify_width(lanes_per_pass * window, capacity) +
        padded_verify_width(tail * window, capacity);
}

// `ms` is the steady round: every lane reuses the block prepared by the
// previous round. `foreground_ms` is the same round entered from a plain
// round, where every lane drafts in the foreground (0 = not measured).
struct RoundWorkQuote {
    std::uint32_t depth, verify_rows, verify_passes;
    double ms;
    double foreground_ms = 0.0;
};

// `foreground_share` is the part of the one-time foreground surcharge this
// round pays: foreground lanes / width / amortising rounds, in [0, 1].
struct MeasuredRoundWorkBand {
    double plain_ms = 0.0;
    std::span<const RoundWorkQuote> drafts{};
    double foreground_share = 0.0;
};

// Steady price plus the share of the foreground surcharge actually incurred.
[[nodiscard]] inline double round_work_quote_ms(const RoundWorkQuote& quote, double foreground_share) noexcept {
    const double share = foreground_share > 0.0 ? (foreground_share < 1.0 ? foreground_share : 1.0) : 0.0;
    const double surcharge = quote.foreground_ms > quote.ms ? quote.foreground_ms - quote.ms : 0.0;
    return quote.ms + surcharge * share;
}

// Rounds over which a lane that enters the wide schedule now repays its
// foreground draft: remaining tokens over expected tokens per round, 1..16.
[[nodiscard]] inline double foreground_amortising_rounds(double remaining_tokens, double tokens_per_round) noexcept {
    if (!(tokens_per_round > 0.0) || !(remaining_tokens > 0.0)) return 1.0;
    const double rounds = remaining_tokens / tokens_per_round;
    return rounds < 1.0 ? 1.0 : rounds > 16.0 ? 16.0 : rounds;
}

[[nodiscard]] inline double plain_round_work_ms(const CycleCost& prior, std::uint32_t width,
                                                 std::uint32_t passes) noexcept {
    return prior.fixed_ms * passes + (prior.row_ms + prior.lane_ms) * width;
}

// Served wide rounds per (mean-context class, bucket). Once both sides have
// samples they replace the startup quote, and a K declined by price is
// retried with backoff (two rounds: the foreground entry, then one steady
// round that is observed), so a plain decision cannot latch for the lifetime.
struct WideLivePrice {
    static constexpr unsigned first_backoff = 8U, max_backoff = 64U, min_samples = 2U;
    double plain_ms = 0.0, steady_ms = 0.0;
    unsigned plain_samples = 0U, steady_samples = 0U;
    unsigned declined = 0U, backoff = first_backoff, probe_rounds = 0U;
    // While K keeps winning, plain is re-measured every `period` won
    // rounds by two plain rounds; only the second is a price (the first still
    // pays the prior K round's successor draft).
    static constexpr unsigned default_refresh_period = 256U;
    unsigned since_plain = 0U, refresh_rounds = 0U;
    bool after_draft = false;

    // Every served wide round, in order. `priced` = the round is a clean
    // price sample (decode turn, no capture, steady or plain).
    void observe_round(bool drafted, double ms, bool priced) noexcept {
        if (priced && (drafted || !after_draft)) observe(drafted, ms);
        after_draft = drafted;
        if (!drafted) since_plain = 0U;
    }
    // Called on a won K round; true = run this round plain instead.
    [[nodiscard]] bool plain_refresh_due(unsigned period = default_refresh_period) noexcept {
        if (refresh_rounds != 0U) {
            --refresh_rounds;
            return true;
        }
        if (++since_plain < period) return false;
        since_plain = 0U;
        refresh_rounds = 1U;
        return true;
    }
    // Served prices replace the startup quote only on both sides at once:
    // the same statistic (served mean) at the same live width.
    [[nodiscard]] bool priced() const noexcept { return priced_plain() && priced_steady(); }

    void observe(bool drafted, double ms) noexcept {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        auto& mean = drafted ? steady_ms : plain_ms;
        auto& samples = drafted ? steady_samples : plain_samples;
        // Running mean for the first samples, then an EWMA (alpha 1/4).
        mean = samples == 0U ? ms : mean + (ms - mean) / static_cast<double>(std::min(samples + 1U, 4U));
        if (samples < std::numeric_limits<unsigned>::max()) ++samples;
    }
    [[nodiscard]] bool priced_plain() const noexcept { return plain_samples >= min_samples; }
    [[nodiscard]] bool priced_steady() const noexcept { return steady_samples >= min_samples; }
    void won() noexcept {
        declined = probe_rounds = 0U;
        backoff = first_backoff;
    }
    // Called on a declined round; true = run K anyway (a probe).
    [[nodiscard]] bool probe_due() noexcept {
        if (probe_rounds != 0U) {
            --probe_rounds;
            return true;
        }
        if (++declined < backoff) return false;
        declined = 0U;
        backoff = std::min(backoff * 2U, max_backoff);
        probe_rounds = 1U;
        return true;
    }
};

// Wide-verify route arbiter (STRIX_SERVE_WIDE_ARBITER = 1, default 0). The wide round and the incumbent narrow
// priced round of the same key (context class, live width) compete on realized yield: committed ids per decode ms
// of clean served rounds. The wide price alone compares K against plain only, so a width whose narrow priced depth
// beats both used to lose to "wide wins against plain" (rf_refaudit SPEC item 1). Order: wide until it has
// min_samples, then narrow until it has min_samples, then the higher yield serves and the other route is re-measured
// by probe_rounds rounds every probe_period served rounds. The first round after a route switch pays the previous
// route's tail (successor draft) and is not a sample. Emitted ids never depend on the route: wide admission requires
// the fixed (width-independent) arithmetic both routes run; only the rows per round change.
struct WideRouteArbiter {
    // A probe yields probe_rounds - 1 samples (its first round is a switch round): 3 keeps two per period.
    static constexpr unsigned min_samples = 2U, default_probe_period = 64U, probe_rounds = 3U;
    std::array<double, 2> yield{};       // [narrow, wide] committed ids per ms
    std::array<unsigned, 2> samples{};
    unsigned served = 0U, probing = 0U;
    bool have_last = false, last_wide = false;

    // The route of this round; called once per eligible round.
    [[nodiscard]] bool take_wide(unsigned period = default_probe_period) noexcept {
        if (samples[1] < min_samples) return true;
        if (samples[0] < min_samples) return false;
        const bool best = yield[1] >= yield[0];
        if (probing != 0U) {
            --probing;
            return !best;
        }
        if (++served >= std::max(period, 2U * probe_rounds)) {
            served = 0U;
            probing = probe_rounds - 1U;
            return !best;
        }
        return best;
    }
    // Every eligible served round, in order. `clean` = a decode turn without capture, prompt rows or riders.
    void observe(bool wide, double ids, double ms, bool clean) noexcept {
        const bool switched = have_last && last_wide != wide;
        have_last = true;
        last_wide = wide;
        if (switched || !clean || !(ids > 0.0) || !(ms > 0.0) || !std::isfinite(ms)) return;
        const auto route = static_cast<std::size_t>(wide);
        const double y = ids / ms;
        auto& mean = yield[route];
        auto& n = samples[route];
        // Running mean for the first samples, then an EWMA (alpha 1/4), as WideLivePrice.
        mean = n == 0U ? y : mean + (y - mean) / static_cast<double>(std::min(n + 1U, 4U));
        if (n < std::numeric_limits<unsigned>::max()) ++n;
    }
    [[nodiscard]] bool settled() const noexcept { return samples[0] >= min_samples && samples[1] >= min_samples; }
};

// Price deterministic work with the configured coefficients. The marginal
// cost of a speculative verify row can differ from that of a plain anchor.
// Planned and previously executed physical rows bound the target work.
// A measured band prices the entire cycle, including proposal and commit.
[[nodiscard]] inline spec::MeasuredRoundDepth::Choice choose_round_work(
    const spec::RoundWorkHistory& history, const CycleCost& prior,
    std::uint32_t width, std::uint32_t plain_passes,
    std::span<const spec::MeasuredRoundDepth::Candidate> candidates, bool retry, double verify_row_ms = 0.0,
    const MeasuredRoundWorkBand* measured = nullptr, std::uint32_t fixed_depth = spec::draft::fixed_depth(),
    bool fixed_priced = spec::draft::fixed_depth_priced()) {
    const auto anchors = static_cast<double>(width);
    const double plain = measured ? measured->plain_ms : plain_round_work_ms(prior, width, plain_passes);
    spec::MeasuredRoundDepth::Choice best{{}, false, plain, anchors};
    if (!(plain > 0.0)) return best;
    // Fixed-K rounds take the deepest offered shape within K, whatever its price. Priced (fixed_priced): the
    // fixed shape is offered by the caller's ladder and competes on the same price as every other depth.
    std::uint32_t fixed = 0U;
    if (const auto forced = spec::draft::forced_fixed_depth(fixed_depth, fixed_priced); forced != 0U)
        for (const auto& candidate : candidates)
            if (candidate.verify_passes != 0U && candidate.shape.depth <= forced)
                fixed = std::max(fixed, candidate.shape.depth);
    auto probe = best;
    for (const auto& candidate : candidates) {
        if (candidate.verify_passes == 0U) continue;
        const auto& shape = candidate.shape;
        if (fixed != 0U && shape.depth != fixed) continue;
        const auto quote = history.quote(shape);
        const auto passes = std::max(candidate.verify_passes, quote.verify_passes);
        const auto physical_rows = std::max({width + shape.draft_rows, candidate.verify_rows,
            candidate.verify_rows != 0U || verify_row_ms > 0.0 || measured ? quote.verify_rows : 0U});
        double cost;
        if (measured) {
            const auto price = std::ranges::find(measured->drafts, shape.depth, &RoundWorkQuote::depth);
            if (price == measured->drafts.end() || physical_rows > price->verify_rows ||
                passes > price->verify_passes) continue;
            cost = round_work_quote_ms(*price, measured->foreground_share);
        } else {
            const auto extra_row_ms = verify_row_ms > 0.0 ? verify_row_ms : prior.row_ms;
            const double row_cost = verify_row_ms > 0.0
                ? prior.row_ms * anchors + extra_row_ms * (physical_rows - width)
                : prior.row_ms * physical_rows;
            cost = prior.fixed_ms * passes + prior.lane_ms * anchors +
                row_cost + prior.draft_fixed_ms + prior.draft_row_ms * shape.draft_rows;
        }
        if (fixed != 0U && cost > 0.0)
            return {shape, false, cost, candidate.expected, plain * candidate.expected / (anchors * cost)};
        if (!(cost > 0.0) || !(plain * candidate.expected > anchors * cost)) continue;
        const double local = candidate.expected - anchors;
        // Two prior rounds keep very short previous periods from dominating
        // the acceptance already seen by this request.
        const double expected = anchors + std::min(local, (static_cast<double>(quote.accepted) + 2.0 * local) /
                                                          (static_cast<double>(quote.rounds) + 2.0));
        const double gain = plain * expected / (anchors * cost);
        if (gain > best.gain) best = {shape, false, cost, expected, gain};
        const double local_gain = plain * candidate.expected / (anchors * cost);
        if (retry && quote.rounds != 0U && local_gain > probe.gain)
            probe = {shape, true, cost, candidate.expected, local_gain};
    }
    return best.shape.depth == 0U && probe.probe ? probe : best;
}

// Price the complete target round over all active anchors before invoking
// the drafter. Reuse the same prefix solver that prices actual verify rows.
class ProposalDepthPlanner {
public:
    void plan(std::span<std::uint32_t> rooms, std::span<const ProposalDepthLane> lanes,
              std::uint32_t spare, std::uint64_t round, const CycleCost& cost,
              double prior, double prior_weight, std::uint32_t fixed_depth = spec::draft::fixed_depth(),
              double fixed_min_accept = 0.0) {
        if (rooms.empty()) return;
        if (fixed_depth != 0U) {
            // Fixed-K rounds: every admitted lane drafts min(K, room) rows untrimmed, a lane below the admission
            // keeps its measured prefix, both while the forward has spare rows, in the same rotating order the
            // priced planner uses.
            const auto first = round % rooms.size();
            const auto weight = std::max(1.0, prior_weight);
            auto unreserved = spare;
            for (std::size_t at = 0; at < rooms.size(); ++at) {
                const auto i = (first + at) % rooms.size();
                auto& room = rooms[i];
                room = std::min(served_proposal_prefix(lanes[i], room, prior, weight, fixed_depth, fixed_min_accept).depth,
                                unreserved);
                unreserved -= room;
            }
            return;
        }
        std::size_t entries = 0;
        for (const auto room : rooms) entries += std::size_t{room} + 1U;
        probabilities_.resize(entries);
        demands_.resize(rooms.size());
        const auto cadence = std::max<std::size_t>(1U, 16U / rooms.size());
        const auto probe = (round / cadence) % rooms.size();
        const auto weight = std::max(1.0, prior_weight);
        std::size_t offset = 0;
        auto unreserved = spare;
        for (std::size_t at = 0; at < rooms.size(); ++at) {
            const auto i = (probe + at) % rooms.size();
            const auto room = rooms[i];
            const auto& lane = lanes[i];
            auto probs = std::span(probabilities_).subspan(offset, std::size_t{room} + 1U);
            probs[0] = 1.0F;
            for (std::uint32_t d = 0; d < room; ++d)
                probs[d + 1U] = static_cast<float>(proposal_depth_acceptance(lane, d, prior, weight));
            offset += probs.size();
            // A rotating probe buys the next unmeasured prefix when the
            // current estimates would otherwise keep a lane shallow.
            const auto retry = i == probe && round % cadence == 0U ? lane.last_depth + 1U : 0U;
            // Give cold lanes a short warm-up while their first draft succeeds.
            const bool warm = !lane.tried.empty() && lane.tried[0] < 4.0 && lane.tried[0] == lane.kept[0];
            const auto required = std::min({room, unreserved, std::max(retry, warm ? 1U : 0U)});
            unreserved -= required;
            demands_[i] = {.lane = static_cast<std::uint32_t>(i), .remaining_tokens = room + 1U,
                .min_rows = required + 1U, .max_rows = room + 1U, .accept = probs};
        }
        RowLimits limits;
        limits.rows_per_forward = static_cast<std::uint32_t>(rooms.size()) + spare;
        const auto& rows = planner_.plan(demands_, cost, limits, prior).rows;
        for (std::size_t i = 0; i < rooms.size(); ++i) rooms[i] = rows[i] - 1U;
    }

private:
    RowPlanner planner_;
    std::vector<LaneDemand> demands_;
    std::vector<float> probabilities_;
};

[[nodiscard]] inline bool dense_verify_buckets_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_DENSE_VERIFY_BUCKETS", true);
    return enabled;
}

// Only bindings that mask padding and preserve per-row arithmetic use this ladder.
[[nodiscard]] constexpr std::uint32_t padded_verify_width(std::uint32_t active, std::uint32_t capacity) noexcept {
    constexpr std::array widths{1U, 2U, 4U, 8U, 16U, 32U, 48U, 64U, 96U, 128U,
                                192U, 256U, 384U, 512U, 768U, exec::kCohortTableMaxRows};
    capacity = std::min(capacity, exec::kCohortTableMaxRows);
    if (active == 0U || active > capacity) return 0U;
    const auto bucket = *std::lower_bound(widths.begin(), widths.end(), active);
    // At a non-class capacity, keep the same unpadded replay as other cohort forwards.
    return bucket <= capacity ? bucket : active;
}

}  // namespace strix::serve
