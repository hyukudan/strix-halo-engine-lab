#pragma once
// Backend-neutral verify-width policy for up to 15 draft slots (VerifyWidthOptimizer).
//
// Proposal and scheduling policy only: the target verifier decides every emitted token, so no
// choice made here can change an output bit. A binding supplies the route's admitted widths.
//
// One source for the survival model: strix::spec::MtpDraftSchedule (mtp_draft_cut.hpp) owns the
// logistic coefficients and the clamp / logit / sigmoid / margin helpers. LogisticSurvivalModel
// calls them; it adds only an optional per-step decay for slots beyond the schedule's own depth.
//
// Nothing of one model or one machine is compiled in. Every cost, threshold and bucket table is a
// Config field without a default: the model specification supplies thresholds, the capability
// table supplies the launch widths, a load-time calibration supplies the cost shape.
//
// Components
//   1. OnlineStepCostModel: EMA of T_verify(width bucket, context blocks). A cell that was never
//      measured predicts the configured shape times the scale learned from the cells that were.
//   2. LogisticSurvivalModel: MtpDraftSchedule::survival with an optional tail decay.
//   3. AsymmetricBurstController: three gears B in {4, 8, 16} with hysteresis. The hold threshold
//      of a gear is never above the threshold that promotes into it, so a steady acceptance count
//      settles on one gear.
//   4. VerifyWidthOptimizer:
//        - solo span: best draft count d in 0..15 for E(d) / T_round(1 + d)
//        - cohort: variable per-lane draft counts for C = 1..8 lanes at one total width
//        - solo micro-tree: a short alternate branch in rows the priced width bucket leaves unused
//      "Best" means the maximum of the expected-tokens / predicted-time ratio under the supplied
//      survival model and cost table, found by enumerating every admitted width.

#include "strix/exec/descriptor.hpp"
#include "strix/spec/mtp/mtp_draft_cut.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace strix::spec {

inline constexpr std::uint32_t kVerifyOptMaxDepth = 15U;
inline constexpr std::uint32_t kVerifyOptMaxBlock = kVerifyOptMaxDepth + 1U;  // 16 rows (1 anchor + 15 drafts)
inline constexpr std::uint32_t kVerifyOptMaxCohortLanes = 8U;
inline constexpr std::uint32_t kVerifyOptMaxTotalRows = 64U;

// Survival predictor over top-1 probability, top-1 / top-2 log-margin and step. The arithmetic and
// its coefficients are MtpDraftSchedule::survival; `bias` starts at the schedule's own value.
struct LogisticSurvivalModel {
    double bias = MtpDraftSchedule{}.bias;
    // Extra log-odds decay per step for step >= 3 (the schedule itself is flat from step 2 on).
    double tail_step_slope = 0.0;

    // Natural log-margin log(p1 / p2), as the schedule clamps it.
    [[nodiscard]] static double log_margin(float p1, float p2) { return MtpDraftSchedule::margin(p1, p2); }

    // A probability that is not a number predicts no survival, so a bad draft row sorts last
    // and never reaches a comparison as NaN.
    [[nodiscard]] double step_survival(std::uint32_t step, float p1, float p2) const {
        if (std::isnan(p1) || std::isnan(p2)) return 0.0;
        const double decay = step > 2U ? tail_step_slope * static_cast<double>(step - 2U) : 0.0;
        const double value = MtpDraftSchedule::survival(bias - decay, step, p1, p2);
        return std::isfinite(value) ? value : 0.0;
    }
};

// Online EMA step-cost calibrator for T_verify(width bucket, context blocks).
// Width buckets are the verify widths a launch can take (from the capability table); each bucket
// keeps a piecewise-linear curve over context-block anchors.
//
// Unmeasured cells: Config carries a cost *shape* (base, per row, per context block) from a
// load-time calibration. Every measurement also updates one scale = measured / shape, and a cell
// with no sample of its own predicts shape x scale. One slow sample therefore moves every
// unmeasured width with it, instead of leaving them at the configured figure.
class OnlineStepCostModel {
public:
    static constexpr std::size_t kMaxWidthBuckets = 12U;
    static constexpr std::size_t kMaxCtxAnchors = 6U;

    // No field has a usable default: an unset Config is rejected.
    struct Config {
        double ema_alpha = 0.0;                 // (0, 1]
        std::size_t width_bucket_count = 0U;
        std::array<std::uint32_t, kMaxWidthBuckets> width_buckets{};  // strictly ascending, > 0
        std::size_t ctx_anchor_count = 0U;
        std::array<std::uint32_t, kMaxCtxAnchors> ctx_anchors{};      // strictly ascending, caller-defined blocks
        double shape_base_ms = 0.0;             // > 0: one-row verify at context 0
        double shape_per_row_ms = 0.0;          // >= 0
        double shape_per_ctx_block_ms = 0.0;    // >= 0
        double draft_ms = 0.0;                  // >= 0: drafter cost until measured
        double overhead_ms = 0.0;               // >= 0: fixed non-verify round cost until measured
    };

    explicit OnlineStepCostModel(const Config& cfg) : cfg_(cfg) {
        if (!(cfg_.ema_alpha > 0.0 && cfg_.ema_alpha <= 1.0) || cfg_.width_bucket_count == 0U ||
            cfg_.width_bucket_count > kMaxWidthBuckets || cfg_.ctx_anchor_count == 0U ||
            cfg_.ctx_anchor_count > kMaxCtxAnchors || !(cfg_.shape_base_ms > 0.0) ||
            !std::isfinite(cfg_.shape_base_ms) || !(cfg_.shape_per_row_ms >= 0.0) ||
            !std::isfinite(cfg_.shape_per_row_ms) || !(cfg_.shape_per_ctx_block_ms >= 0.0) ||
            !std::isfinite(cfg_.shape_per_ctx_block_ms) || !(cfg_.draft_ms >= 0.0) ||
            !std::isfinite(cfg_.draft_ms) || !(cfg_.overhead_ms >= 0.0) || !std::isfinite(cfg_.overhead_ms)) {
            throw std::invalid_argument("verify width optimizer: OnlineStepCostModel config is unset or invalid");
        }
        for (std::size_t i = 0; i < cfg_.width_bucket_count; ++i) {
            if (cfg_.width_buckets[i] == 0U ||
                (i > 0U && cfg_.width_buckets[i] <= cfg_.width_buckets[i - 1U])) {
                throw std::invalid_argument("verify width optimizer: width_buckets must be strictly ascending > 0");
            }
        }
        for (std::size_t c = 1U; c < cfg_.ctx_anchor_count; ++c) {
            if (cfg_.ctx_anchors[c] <= cfg_.ctx_anchors[c - 1U]) {
                throw std::invalid_argument("verify width optimizer: ctx_anchors must be strictly ascending");
            }
        }
        reset();
    }

    // Forget every measurement: all cells return to shape x 1.
    void reset() noexcept {
        draft_ema_ms_ = cfg_.draft_ms;
        draft_samples_ = 0ULL;
        overhead_ema_ms_ = cfg_.overhead_ms;
        overhead_samples_ = 0ULL;
        scale_ = 1.0;
        scale_samples_ = 0ULL;
        for (auto& row : verify_ema_ms_) row.fill(0.0);
        for (auto& row : verify_samples_) row.fill(0ULL);
    }

    // Load-time calibrated value for one cell. Counts as that cell's first measurement.
    void seed_verify_ms(std::uint32_t width_rows, std::uint32_t ctx_blocks, double ms) {
        if (width_rows == 0U || !(ms > 0.0) || !std::isfinite(ms))
            throw std::invalid_argument("verify width optimizer: seeded verify ms must be positive and finite");
        const std::size_t wi = bucket_index(width_rows);
        const std::size_t ci = nearest_ctx_anchor(ctx_blocks);
        verify_ema_ms_[wi][ci] = ms;
        verify_samples_[wi][ci] = 1ULL;
        update_scale(ms / shape_ms(wi, static_cast<double>(cfg_.ctx_anchors[ci])));
    }

    // Online EMA update from one measured verify launch. Between two context anchors both are
    // updated in proportion to the interpolation weights.
    void observe_verify_ms(std::uint32_t width_rows, std::uint32_t ctx_blocks, double observed_ms) noexcept {
        if (width_rows == 0U || !(observed_ms > 0.0) || !std::isfinite(observed_ms)) return;
        const std::size_t wi = bucket_index(width_rows);
        update_scale(observed_ms / shape_ms(wi, static_cast<double>(ctx_blocks)));
        const auto [lo, hi, frac] = ctx_bracket(ctx_blocks);
        if (lo == hi || frac <= 0.0) {
            update_cell(wi, lo, observed_ms, cfg_.ema_alpha);
            return;
        }
        if (frac >= 1.0) {
            update_cell(wi, hi, observed_ms, cfg_.ema_alpha);
            return;
        }
        update_cell(wi, lo, observed_ms, cfg_.ema_alpha * (1.0 - frac));
        update_cell(wi, hi, observed_ms, cfg_.ema_alpha * frac);
    }

    void observe_draft_ms(double observed_ms) noexcept {
        if (!(observed_ms >= 0.0) || !std::isfinite(observed_ms)) return;
        draft_ema_ms_ = draft_samples_ == 0ULL
                            ? observed_ms
                            : (1.0 - cfg_.ema_alpha) * draft_ema_ms_ + cfg_.ema_alpha * observed_ms;
        ++draft_samples_;
    }

    void observe_overhead_ms(double observed_ms) noexcept {
        if (!(observed_ms >= 0.0) || !std::isfinite(observed_ms)) return;
        overhead_ema_ms_ = overhead_samples_ == 0ULL
                               ? observed_ms
                               : (1.0 - cfg_.ema_alpha) * overhead_ema_ms_ + cfg_.ema_alpha * observed_ms;
        ++overhead_samples_;
    }

    // Smallest admitted width bucket >= rows (the largest bucket when rows exceeds them all).
    [[nodiscard]] std::uint32_t bucket_for_rows(std::uint32_t rows) const noexcept {
        return cfg_.width_buckets[bucket_index(rows)];
    }

    // Piecewise-linear prediction of T_verify(bucket(rows), ctx_blocks).
    [[nodiscard]] double predict_verify_ms(std::uint32_t rows, std::uint32_t ctx_blocks) const noexcept {
        const std::size_t wi = bucket_index(rows);
        if (cfg_.ctx_anchor_count == 1U || ctx_blocks <= cfg_.ctx_anchors[0]) return cell_ms(wi, 0U);
        const std::size_t last = cfg_.ctx_anchor_count - 1U;
        if (ctx_blocks >= cfg_.ctx_anchors[last]) {
            // Beyond the top anchor: extend the top segment's slope (never negative).
            const double x0 = static_cast<double>(cfg_.ctx_anchors[last - 1U]);
            const double x1 = static_cast<double>(cfg_.ctx_anchors[last]);
            const double y0 = cell_ms(wi, last - 1U);
            const double y1 = cell_ms(wi, last);
            const double slope = std::max(0.0, (y1 - y0) / (x1 - x0));
            return y1 + slope * (static_cast<double>(ctx_blocks) - x1);
        }
        const auto [lo, hi, frac] = ctx_bracket(ctx_blocks);
        return cell_ms(wi, lo) * (1.0 - frac) + cell_ms(wi, hi) * frac;
    }

    [[nodiscard]] double predict_round_ms(std::uint32_t verify_rows, std::uint32_t ctx_blocks,
                                          double extra_draft_ms = -1.0) const noexcept {
        const double draft_ms = extra_draft_ms >= 0.0 ? extra_draft_ms : draft_ema_ms_;
        return predict_verify_ms(verify_rows, ctx_blocks) + draft_ms + overhead_ema_ms_;
    }

    [[nodiscard]] double draft_ema_ms() const noexcept { return draft_ema_ms_; }
    [[nodiscard]] double overhead_ema_ms() const noexcept { return overhead_ema_ms_; }
    [[nodiscard]] std::uint64_t verify_samples(std::uint32_t width_rows, std::uint32_t ctx_blocks) const noexcept {
        return verify_samples_[bucket_index(width_rows)][nearest_ctx_anchor(ctx_blocks)];
    }
    // Measured / shape ratio applied to unmeasured cells (1 until the first measurement).
    [[nodiscard]] double shape_scale() const noexcept { return scale_; }
    // True once any verify cell was seeded or observed. A binding enables the optimizer only then.
    [[nodiscard]] bool calibrated() const noexcept { return scale_samples_ != 0ULL; }
    [[nodiscard]] const Config& config() const noexcept { return cfg_; }

private:
    struct Bracket {
        std::size_t lo;
        std::size_t hi;
        double frac;
    };

    [[nodiscard]] std::size_t bucket_index(std::uint32_t rows) const noexcept {
        for (std::size_t i = 0; i < cfg_.width_bucket_count; ++i) {
            if (rows <= cfg_.width_buckets[i]) return i;
        }
        return cfg_.width_bucket_count - 1U;
    }

    [[nodiscard]] std::size_t nearest_ctx_anchor(std::uint32_t ctx_blocks) const noexcept {
        std::size_t best = 0U;
        std::uint64_t best_dist = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t i = 0; i < cfg_.ctx_anchor_count; ++i) {
            const auto a = cfg_.ctx_anchors[i];
            const std::uint64_t d = ctx_blocks >= a ? (ctx_blocks - a) : (a - ctx_blocks);
            if (d < best_dist) {
                best_dist = d;
                best = i;
            }
        }
        return best;
    }

    [[nodiscard]] Bracket ctx_bracket(std::uint32_t ctx_blocks) const noexcept {
        if (cfg_.ctx_anchor_count == 1U || ctx_blocks <= cfg_.ctx_anchors[0]) return {0U, 0U, 0.0};
        const std::size_t last = cfg_.ctx_anchor_count - 1U;
        if (ctx_blocks >= cfg_.ctx_anchors[last]) return {last, last, 1.0};
        for (std::size_t i = 0; i < last; ++i) {
            const auto a0 = cfg_.ctx_anchors[i];
            const auto a1 = cfg_.ctx_anchors[i + 1U];
            if (ctx_blocks >= a0 && ctx_blocks <= a1) {
                const double frac = static_cast<double>(ctx_blocks - a0) / static_cast<double>(a1 - a0);
                return {i, i + 1U, frac};
            }
        }
        return {last, last, 1.0};
    }

    [[nodiscard]] double shape_ms(std::size_t wi, double ctx) const noexcept {
        return cfg_.shape_base_ms + cfg_.shape_per_row_ms * (static_cast<double>(cfg_.width_buckets[wi]) - 1.0) +
               cfg_.shape_per_ctx_block_ms * ctx;
    }

    [[nodiscard]] double cell_ms(std::size_t wi, std::size_t ci) const noexcept {
        return verify_samples_[wi][ci] != 0ULL
                   ? verify_ema_ms_[wi][ci]
                   : shape_ms(wi, static_cast<double>(cfg_.ctx_anchors[ci])) * scale_;
    }

    void update_scale(double ratio) noexcept {
        if (!(ratio > 0.0) || !std::isfinite(ratio)) return;
        scale_ = scale_samples_ == 0ULL ? ratio : (1.0 - cfg_.ema_alpha) * scale_ + cfg_.ema_alpha * ratio;
        ++scale_samples_;
    }

    void update_cell(std::size_t wi, std::size_t ci, double observed_ms, double alpha) noexcept {
        verify_ema_ms_[wi][ci] = verify_samples_[wi][ci] == 0ULL
                                     ? observed_ms
                                     : (1.0 - alpha) * verify_ema_ms_[wi][ci] + alpha * observed_ms;
        ++verify_samples_[wi][ci];
    }

    Config cfg_{};
    std::array<std::array<double, kMaxCtxAnchors>, kMaxWidthBuckets> verify_ema_ms_{};
    std::array<std::array<std::uint64_t, kMaxCtxAnchors>, kMaxWidthBuckets> verify_samples_{};
    double scale_ = 1.0;
    std::uint64_t scale_samples_ = 0ULL;
    double draft_ema_ms_ = 0.0;
    std::uint64_t draft_samples_ = 0ULL;
    double overhead_ema_ms_ = 0.0;
    std::uint64_t overhead_samples_ = 0ULL;
};

// Three-gear burst controller for block sizes B in {4, 8, 16}, driven by r_prev = tokens accepted
// in the completed round (anchor included).
//   B8  -> B16  when r_prev >= b8_to_b16_promote
//   B16 -> B8   when r_prev <  b16_hold_min          (b16_hold_min <= b8_to_b16_promote)
//   B8/B16 -> B4 when EMA(r_prev) < b4_enter_ema and r_prev < b4_recover_min
//   B4  -> B8   when r_prev >= b4_recover_min
// Because the hold threshold is not above the promote threshold, the value that promotes into B16
// also holds it: no steady r_prev alternates between two gears. A config with the thresholds the
// other way round is rejected.
enum class BurstGear : std::uint32_t {
    b4 = 4U,
    b8 = 8U,
    b16 = 16U,
};

// Thresholds come from the model's drafter policy. No field has a usable default.
struct BurstHysteresisConfig {
    std::uint32_t b8_to_b16_promote = 0U;  // r_prev >= this promotes B8 -> B16
    std::uint32_t b16_hold_min = 0U;       // r_prev >= this holds B16; must be <= b8_to_b16_promote
    double b4_enter_ema = 0.0;             // EMA(r_prev) below this (with a short round) enters B4
    std::uint32_t b4_recover_min = 0U;     // r_prev >= this recovers B4 -> B8; must be <= b16_hold_min
    double ema_alpha = 0.0;                // (0, 1]
    double initial_ema = 0.0;              // EMA before the first round; must be >= b4_enter_ema
};

class AsymmetricBurstController {
public:
    explicit AsymmetricBurstController(const BurstHysteresisConfig& cfg)
        : cfg_(cfg), gear_(BurstGear::b8), ema_accepted_(cfg.initial_ema) {
        if (!(cfg_.ema_alpha > 0.0 && cfg_.ema_alpha <= 1.0) || cfg_.b8_to_b16_promote == 0U ||
            cfg_.b16_hold_min == 0U || cfg_.b4_recover_min == 0U || !(cfg_.b4_enter_ema > 0.0) ||
            !std::isfinite(cfg_.b4_enter_ema) || !std::isfinite(cfg_.initial_ema)) {
            throw std::invalid_argument("verify width optimizer: BurstHysteresisConfig is unset or invalid");
        }
        if (cfg_.b16_hold_min > cfg_.b8_to_b16_promote) {
            throw std::invalid_argument(
                "verify width optimizer: b16_hold_min must be <= b8_to_b16_promote (inverted hysteresis oscillates)");
        }
        if (cfg_.b4_recover_min > cfg_.b16_hold_min || cfg_.initial_ema < cfg_.b4_enter_ema) {
            throw std::invalid_argument(
                "verify width optimizer: need b4_recover_min <= b16_hold_min and initial_ema >= b4_enter_ema");
        }
    }

    // r_prev: tokens accepted in the completed round (anchor + accepted drafts, >= 1).
    BurstGear observe_round(std::uint32_t r_prev) noexcept {
        ema_accepted_ = (1.0 - cfg_.ema_alpha) * ema_accepted_ + cfg_.ema_alpha * static_cast<double>(r_prev);
        ++rounds_;

        const bool spike = ema_accepted_ < cfg_.b4_enter_ema && r_prev < cfg_.b4_recover_min;
        switch (gear_) {
        case BurstGear::b4:
            if (r_prev >= cfg_.b4_recover_min) {
                gear_ = BurstGear::b8;
                // Recovery lifts the EMA to the entry level so one short round does not drop straight back.
                if (ema_accepted_ < cfg_.b4_enter_ema) ema_accepted_ = cfg_.b4_enter_ema;
            }
            break;
        case BurstGear::b8:
            if (spike) {
                gear_ = BurstGear::b4;
            } else if (r_prev >= cfg_.b8_to_b16_promote) {
                gear_ = BurstGear::b16;
            }
            break;
        case BurstGear::b16:
            if (spike) {
                gear_ = BurstGear::b4;
            } else if (r_prev < cfg_.b16_hold_min) {
                gear_ = BurstGear::b8;
            }
            break;
        }
        return gear_;
    }

    void reset(BurstGear initial = BurstGear::b8) noexcept {
        gear_ = initial;
        ema_accepted_ = cfg_.initial_ema;
        rounds_ = 0ULL;
    }

    [[nodiscard]] BurstGear gear() const noexcept { return gear_; }
    [[nodiscard]] std::uint32_t block_size() const noexcept { return static_cast<std::uint32_t>(gear_); }
    [[nodiscard]] std::uint32_t max_drafts() const noexcept { return block_size() - 1U; }
    [[nodiscard]] double ema_accepted() const noexcept { return ema_accepted_; }
    [[nodiscard]] std::uint64_t rounds() const noexcept { return rounds_; }
    [[nodiscard]] const BurstHysteresisConfig& config() const noexcept { return cfg_; }

private:
    BurstHysteresisConfig cfg_{};
    BurstGear gear_ = BurstGear::b8;
    double ema_accepted_ = 0.0;
    std::uint64_t rounds_ = 0ULL;
};

// Candidate draft probabilities for one lane (up to 15 draft positions).
struct LaneDraftCandidates {
    std::uint32_t count = 0U;  // number of candidate draft positions in 0..15
    std::array<float, kVerifyOptMaxDepth> p1{};
    std::array<float, kVerifyOptMaxDepth> p2{};
    std::uint32_t max_admitted = kVerifyOptMaxDepth;  // per-lane cap from the route's admission
};

// Request-local calibration for one proposal source. The selector scores are conditional on the path through
// the proposal. Only the leading matches and the first observed mismatch are trials. Predictions at a given
// depth are corrected by the odds of recent matches divided by the odds the unadjusted logistic model predicted
// on those *same* rows. One success and one failure of prior mass on both sides shrink the correction to one.
// This retains the current pass's confidence instead of replacing it by a rate independent of the input.
class DraftSurvivalCalibration {
public:
    static constexpr double default_keep = 0.75;

    explicit DraftSurvivalCalibration(double keep) : keep_(keep) {
        if (!(keep > 0.0 && keep <= 1.0)) throw std::invalid_argument("invalid survival retention");
    }

    // Lifetime evidence uses raw counts. The decayed bins below govern only the next prediction.
    // A round that verifies a short prefix provides no denominator for depths it never reaches.
    struct Depth {
        std::uint64_t reached = 0U, accepted = 0U, adjusted = 0U;
        double prior_sum = 0.0, forecast_sum = 0.0, prior_squared_error = 0.0, squared_error = 0.0;
    };
    struct Stats {
        std::uint64_t passes = 0U, reached = 0U, accepted = 0U;
        double prior_squared_error = 0.0, squared_error = 0.0;
        std::array<Depth, kVerifyOptMaxDepth> by_depth{};
    };
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    // Lifetime counters remain available for the receipt. No predictive state survives the request.
    void reset() noexcept {
        bins_ = {};
        count_ = next_ = 0U;
    }

    // Save all predictions, including the part of a pass a narrower verify window may carry forward.
    [[nodiscard]] std::span<const double> begin_pass(const LogisticSurvivalModel& model,
                                                     const LaneDraftCandidates& candidates,
                                                     std::uint64_t position) {
        ++stats_.passes;
        position_ = position;
        next_ = 0U;
        count_ = std::min(candidates.count, kVerifyOptMaxDepth);
        for (std::uint32_t j = 0U; j < count_; ++j) {
            prior_[j] = model.step_survival(j, candidates.p1[j], candidates.p2[j]);
            forecast_[j] = bins_[j].adjust(prior_[j]);
        }
        return std::span(forecast_).first(count_);
    }

    // The owner of a verify launch uses the very same conditional probabilities as the pass's width cut.
    // Keep its incumbent estimate if there is no corresponding prediction (e.g. beyond the supported depth).
    void apply(std::uint64_t position, std::uint32_t first, std::span<double> acceptance) const noexcept {
        if (!matches(position) || first != next_) return;
        std::copy_n(forecast_.data() + first, std::min<std::size_t>(acceptance.size(), count_ - first),
                    acceptance.data());
    }

    void observe(std::uint64_t position, std::uint32_t verified, std::uint32_t accepted,
                 std::size_t emitted) noexcept {
        if (!matches(position) || !emitted || !verified || accepted > verified) {
            count_ = 0U;
            return;
        }
        const auto n = std::min<std::size_t>({count_ - next_, verified, emitted, std::uint64_t{accepted} + 1U});
        for (auto& b : bins_) {
            b.total *= keep_;
            b.hits *= keep_;
            b.expected *= keep_;
        }
        for (std::uint32_t k = 0U; k < n; ++k) {
            const auto j = next_ + k;
            const double hit = k < accepted ? 1.0 : 0.0;
            auto& bin = bins_[j];
            bin.total += 1.0;
            bin.hits += hit;
            bin.expected += prior_[j];
            ++stats_.reached;
            stats_.accepted += k < accepted ? 1U : 0U;
            const auto prior_error = (prior_[j] - hit) * (prior_[j] - hit);
            const auto error = (forecast_[j] - hit) * (forecast_[j] - hit);
            stats_.prior_squared_error += prior_error;
            stats_.squared_error += error;
            auto& depth = stats_.by_depth[j];
            ++depth.reached;
            depth.accepted += k < accepted ? 1U : 0U;
            depth.adjusted += forecast_[j] != prior_[j] ? 1U : 0U;
            depth.prior_sum += prior_[j];
            depth.forecast_sum += forecast_[j];
            depth.prior_squared_error += prior_error;
            depth.squared_error += error;
        }
        // A carried pass skips its newly committed anchor. It was never tested as a draft row.
        if (accepted == verified && verified < count_ - next_ && emitted == std::size_t{verified} + 1U)
            next_ += verified + 1U;
        else
            count_ = 0U;
    }

private:
    struct Bin {
        double total = 0.0, hits = 0.0, expected = 0.0;
        [[nodiscard]] double adjust(double p) const noexcept {
            if (hits == expected) return p;
            const double yes = p * (1.0 + hits) * (1.0 + total - expected);
            const double no = (1.0 - p) * (1.0 + expected) * (1.0 + total - hits);
            return yes / (yes + no);
        }
    };
    [[nodiscard]] bool matches(std::uint64_t position) const noexcept {
        return next_ < count_ && position >= position_ && position - position_ == next_;
    }
    double keep_;
    std::array<Bin, kVerifyOptMaxDepth> bins_{};
    std::array<double, kVerifyOptMaxDepth> prior_{}, forecast_{};
    std::uint64_t position_ = 0U;
    std::uint32_t count_ = 0U, next_ = 0U;
    Stats stats_;
};

// Solo-span width decision.
struct SoloWidthDecision {
    std::uint32_t draft_count = 0U;      // chosen drafts d in 0..15
    std::uint32_t verify_rows = 1U;      // 1 + d
    double expected_tokens = 1.0;        // 1 + sum_{j<d} S_j
    double predicted_round_ms = 0.0;     // T_round(1 + d, ctx_blocks)
    double tokens_per_ms = 0.0;          // expected_tokens / predicted_round_ms
    std::array<double, kVerifyOptMaxDepth> step_survival{};
    std::array<double, kVerifyOptMaxDepth> cumulative_survival{};
};

// Cohort width decision across C = 1..8 lanes.
struct CohortWidthDecision {
    std::uint32_t lanes = 0U;             // C
    std::uint32_t total_verify_rows = 0U; // launch width M = C + total_drafts + padding_rows
    std::uint32_t total_drafts = 0U;      // sum_i d_i
    std::uint32_t padding_rows = 0U;      // rows of an allowed width that no draft fills
    bool width_admitted = true;           // false: no allowed width fits [C, max_total_rows]; anchors only
    double expected_tokens = 0.0;         // C + sum_{i, j<d_i} S_{i,j}
    double predicted_round_ms = 0.0;      // T_round(M, ctx_blocks)
    double tokens_per_ms = 0.0;
    std::array<std::uint32_t, kVerifyOptMaxCohortLanes> lane_drafts{};  // per-lane d_i
};

// Solo micro-tree thresholds, from the model's drafter policy. No field has a usable default.
// The rows a branch may use are those the cost model's width bucket already pays for, so the
// branch is free under the same table that prices the round.
struct MicroTreeConfig {
    std::uint32_t max_total_rows = 0U;    // widest solo verify launch, 1..16
    std::uint32_t min_free_rows = 0U;     // free rows needed to branch, >= 1
    std::uint32_t max_branch_rows = 0U;   // longest alternate branch, >= min_free_rows
    double max_log_margin = 0.0;          // pivot needs log(p1 / p2) below this
    double min_top2_mass = 0.0;           // pivot needs p1 + p2 above this
};

struct MicroTreePlan {
    bool active = false;
    std::uint32_t main_rows = 1U;         // w = 1 + draft_count
    std::uint32_t priced_rows = 1U;       // width bucket that prices w (capped at max_total_rows)
    std::uint32_t free_rows = 0U;         // priced_rows - main_rows
    std::uint32_t pivot_step = 0U;        // draft step where the branch forks
    std::uint32_t branch_rows = 0U;       // 0 if inactive, else min_free_rows..max_branch_rows
    std::uint32_t total_rows = 1U;        // main_rows + branch_rows (<= priced_rows)
    double pivot_log_margin = 0.0;
    double pivot_top2_mass = 0.0;
    // Row parents in exec::StepRow::parent form: an earlier row index, or exec::kStepNoParent.
    std::array<std::uint32_t, kVerifyOptMaxBlock> parent_row{};
};

class VerifyWidthOptimizer {
public:
    VerifyWidthOptimizer(OnlineStepCostModel cost_model, const LogisticSurvivalModel& survival,
                         const MicroTreeConfig& micro_tree)
        : cost_(std::move(cost_model)), survival_(survival), micro_tree_(micro_tree) {
        if (micro_tree_.max_total_rows == 0U || micro_tree_.max_total_rows > kVerifyOptMaxBlock ||
            micro_tree_.min_free_rows == 0U || micro_tree_.max_branch_rows < micro_tree_.min_free_rows ||
            !(micro_tree_.max_log_margin > 0.0) || !(micro_tree_.min_top2_mass > 0.0) ||
            !std::isfinite(survival_.bias) || !(survival_.tail_step_slope >= 0.0)) {
            throw std::invalid_argument("verify width optimizer: MicroTreeConfig or survival model is unset or invalid");
        }
    }

    // 1. Solo span (C = 1): the draft count d in 0..limit with the largest E(d) / T_round(1 + d).
    //    Ties keep the smaller d.
    [[nodiscard]] SoloWidthDecision optimize_solo(const LaneDraftCandidates& cand, std::uint32_t ctx_blocks,
                                                  double extra_draft_ms = -1.0,
                                                  std::span<const double> conditional = {}) const {
        const std::uint32_t limit = std::min({cand.count, cand.max_admitted, kVerifyOptMaxDepth});
        if (!conditional.empty() && conditional.size() < limit)
            throw std::invalid_argument("verify width optimizer: missing conditional probabilities");
        SoloWidthDecision out;

        double expected = 1.0;
        double cum = 1.0;
        out.predicted_round_ms = cost_.predict_round_ms(1U, ctx_blocks, extra_draft_ms);
        out.tokens_per_ms = expected / out.predicted_round_ms;
        for (std::uint32_t j = 0; j < limit; ++j) {
            const double p_s = conditional.empty() ? survival_.step_survival(j, cand.p1[j], cand.p2[j]) : conditional[j];
            if (!(p_s >= 0.0 && p_s <= 1.0))
                throw std::invalid_argument("verify width optimizer: invalid conditional probability");
            cum *= p_s;
            out.step_survival[j] = p_s;
            out.cumulative_survival[j] = cum;
            expected += cum;
            const double ms = cost_.predict_round_ms(j + 2U, ctx_blocks, extra_draft_ms);
            const double rate = expected / ms;
            if (rate > out.tokens_per_ms) {
                out.draft_count = j + 1U;
                out.verify_rows = j + 2U;
                out.expected_tokens = expected;
                out.predicted_round_ms = ms;
                out.tokens_per_ms = rate;
            }
        }
        return out;
    }

    // 2. Cohort (C = 1..8 lanes, variable d_i).
    //    Every candidate slot (lane i, depth j) carries S_{i,j} = prod_{k<=j} s_i(k). Within a lane
    //    S is non-increasing in j, so the D largest slots overall always form per-lane prefixes and
    //    are the best choice of D drafts. The decision enumerates every admitted launch width and
    //    keeps the largest (C + sum S) / T_round(M); ties keep the narrower launch.
    //    allowed_total_rows, when not empty, restricts the launch width M to those values. A width
    //    with more rows than there are draft candidates is launched with padding rows and priced
    //    at its full width. When no allowed width lies in [C, max_total_rows] the decision is
    //    anchors only with width_admitted = false.
    [[nodiscard]] CohortWidthDecision optimize_cohort(
        std::span<const LaneDraftCandidates> lanes, std::uint32_t ctx_blocks,
        std::uint32_t max_total_rows = kVerifyOptMaxTotalRows,
        std::span<const std::uint32_t> allowed_total_rows = {},
        double extra_draft_ms = -1.0) const {
        if (lanes.empty() || lanes.size() > kVerifyOptMaxCohortLanes)
            throw std::invalid_argument("verify width optimizer: cohort lane count must be in 1..8");
        const auto c_lanes = static_cast<std::uint32_t>(lanes.size());
        if (max_total_rows < c_lanes || max_total_rows > kVerifyOptMaxTotalRows)
            throw std::invalid_argument("verify width optimizer: invalid max_total_rows for cohort");

        struct MarginalSlot {
            double survival;
            std::uint8_t lane;
            std::uint8_t depth;
        };
        std::array<MarginalSlot, kVerifyOptMaxCohortLanes * kVerifyOptMaxDepth> pool{};
        std::size_t pool_size = 0U;

        for (std::uint32_t i = 0; i < c_lanes; ++i) {
            const auto& lc = lanes[i];
            const std::uint32_t limit = std::min({lc.count, lc.max_admitted, kVerifyOptMaxDepth});
            double cum = 1.0;
            for (std::uint32_t j = 0; j < limit; ++j) {
                // step_survival is finite in [0, 1], so cum is: the comparator below is a strict weak order.
                cum *= survival_.step_survival(j, lc.p1[j], lc.p2[j]);
                pool[pool_size++] = {cum, static_cast<std::uint8_t>(i), static_cast<std::uint8_t>(j)};
            }
        }

        // Descending by S; ties by (depth, lane) so a lane's shallower slot always sorts first.
        std::sort(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(pool_size),
                  [](const MarginalSlot& a, const MarginalSlot& b) {
                      if (a.survival != b.survival) return a.survival > b.survival;
                      if (a.depth != b.depth) return a.depth < b.depth;
                      return a.lane < b.lane;
                  });

        const std::uint32_t max_drafts =
            std::min(static_cast<std::uint32_t>(pool_size), max_total_rows - c_lanes);
        std::array<double, kVerifyOptMaxTotalRows + 1U> expected{};
        expected[0] = static_cast<double>(c_lanes);
        for (std::uint32_t d = 1U; d <= max_drafts; ++d) expected[d] = expected[d - 1U] + pool[d - 1U].survival;

        CohortWidthDecision out;
        out.lanes = c_lanes;
        bool have = false;
        const auto consider = [&](std::uint32_t width) {
            const std::uint32_t drafts = std::min(width - c_lanes, max_drafts);
            const double ms = cost_.predict_round_ms(width, ctx_blocks, extra_draft_ms);
            const double rate = expected[drafts] / ms;
            if (have && !(rate > out.tokens_per_ms)) return;
            have = true;
            out.total_verify_rows = width;
            out.total_drafts = drafts;
            out.padding_rows = width - c_lanes - drafts;
            out.expected_tokens = expected[drafts];
            out.predicted_round_ms = ms;
            out.tokens_per_ms = rate;
        };
        if (allowed_total_rows.empty()) {
            for (std::uint32_t d = 0U; d <= max_drafts; ++d) consider(c_lanes + d);
        } else {
            // Ascending width order whatever the caller's order, so ties keep the narrower launch.
            for (std::uint32_t width = c_lanes; width <= max_total_rows; ++width) {
                if (std::find(allowed_total_rows.begin(), allowed_total_rows.end(), width) !=
                    allowed_total_rows.end())
                    consider(width);
            }
            if (!have) {
                consider(c_lanes);
                out.width_admitted = false;
            }
        }
        for (std::uint32_t r = 0U; r < out.total_drafts; ++r) ++out.lane_drafts[pool[r].lane];
        return out;
    }

    // 3. Solo micro-tree. When the width bucket that prices w = 1 + drafts has at least
    //    min_free_rows rows beyond w, an alternate branch of up to max_branch_rows rows forks at
    //    the eligible pivot with the smallest top-1 / top-2 log-margin
    //    (log(p1 / p2) < max_log_margin and p1 + p2 > min_top2_mass).
    [[nodiscard]] MicroTreePlan plan_solo_micro_tree(const LaneDraftCandidates& cand,
                                                     std::uint32_t solo_draft_count) const noexcept {
        const std::uint32_t clamped_drafts = std::min({solo_draft_count, cand.count, kVerifyOptMaxDepth});
        const std::uint32_t w = 1U + clamped_drafts;

        MicroTreePlan plan;
        plan.main_rows = w;
        plan.priced_rows = std::max(w, std::min(cost_.bucket_for_rows(w), micro_tree_.max_total_rows));
        plan.free_rows = plan.priced_rows - w;
        plan.total_rows = w;
        plan.parent_row.fill(exec::kStepNoParent);
        for (std::uint32_t r = 1U; r < w; ++r) plan.parent_row[r] = r - 1U;

        if (w > micro_tree_.max_total_rows || plan.free_rows < micro_tree_.min_free_rows || clamped_drafts == 0U)
            return plan;

        bool found = false;
        std::uint32_t best_pivot = 0U;
        double best_margin = std::numeric_limits<double>::infinity();
        double best_mass = 0.0;
        for (std::uint32_t j = 0U; j < clamped_drafts; ++j) {
            const float p1 = cand.p1[j];
            const float p2 = cand.p2[j];
            if (!(p1 > 0.0F) || !(p2 > 0.0F) || p2 > p1) continue;  // also rejects NaN
            const double mass = static_cast<double>(p1) + static_cast<double>(p2);
            const double margin = LogisticSurvivalModel::log_margin(p1, p2);
            if (margin < micro_tree_.max_log_margin && mass > micro_tree_.min_top2_mass &&
                (!found || margin < best_margin - 1e-12)) {
                found = true;
                best_pivot = j;
                best_margin = margin;
                best_mass = mass;
            }
        }
        if (!found) return plan;

        plan.active = true;
        plan.pivot_step = best_pivot;
        plan.branch_rows = std::min(plan.free_rows, micro_tree_.max_branch_rows);
        plan.total_rows = w + plan.branch_rows;
        plan.pivot_log_margin = best_margin;
        plan.pivot_top2_mass = best_mass;

        // The first branch row forks from the row that predicted pivot_step (row == pivot_step).
        plan.parent_row[w] = best_pivot;
        for (std::uint32_t k = 1U; k < plan.branch_rows; ++k) plan.parent_row[w + k] = w + k - 1U;
        return plan;
    }

    [[nodiscard]] OnlineStepCostModel& cost_model() noexcept { return cost_; }
    [[nodiscard]] const OnlineStepCostModel& cost_model() const noexcept { return cost_; }
    [[nodiscard]] const LogisticSurvivalModel& survival_model() const noexcept { return survival_; }
    [[nodiscard]] const MicroTreeConfig& micro_tree_config() const noexcept { return micro_tree_; }

private:
    OnlineStepCostModel cost_;
    LogisticSurvivalModel survival_;
    MicroTreeConfig micro_tree_;
};

}  // namespace strix::spec
