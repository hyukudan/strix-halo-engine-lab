#pragma once
// A block drafter as the external proposal source of a greedy verify window (spec::BlockProposer,
// strix/spec/verify/block_proposer.hpp). Shared, host, backend-neutral: the drafter is reached through a small
// operations type, so the HIP post-mix drafter (src/spec/dflash/post_mix_drafter.hip) and a host test bind the same
// controller.
//
// Drafter operations (`Ops`):
//   bool commit_through(std::uint64_t end)     the target committed every position below `end`; false: no draft can be
//                                              read from the plane (closed(), unhealthy taps)
//   std::string closed()                       why commit_through refused (empty while it serves)
//   void restart(std::uint32_t anchor, std::uint64_t position)   the drafter's sequence starts again at the anchor
//   void draft(std::uint32_t depth, std::vector<std::uint32_t>& out)   at most `depth` ids after the anchor
//   void accept(std::span<const std::uint32_t> emitted)          the ids the target published after the anchor; the
//                                              last one is the next anchor (ChainDrafter::accept)
//   std::uint32_t max_depth()                  ids one draft can hold (block - 1)
// Optional operations (bound when the type has them):
//   void begin_sequence() noexcept             invalidate request-owned tap history before a fresh or restored prompt
//   void draft(depth, ids, DraftSurvivalCalibration*)   the pass prices and records live forecasts when non-null
//   void committed_ids(std::uint64_t position, std::span<const std::uint32_t> ids)
//                                              the ids every committed cycle published from `position` on, this
//                                              source's cycles and the others, in stream order and before accept()
//                                              (a head that follows the token stream, e.g. the shortlist head)
//   void round(const spec::BlockCycle& cycle, double cycle_ms)
//                                              a cycle this source drafted: the host wall from the end of its
//                                              proposal to the commit (the verify window and its bookkeeping), for a
//                                              width planner's cost model
//
// Synchronisation. The drafter follows the target only through cycles it drafted: a cycle it drafted and that
// committed from its anchor advances it by accept(); any other cycle (the owner's own drafts, a refused or failed
// cycle, a frontier that moved by itself) leaves it out of step, and its next proposal restarts it at the then
// pending id. A proposal is never made from a plane that does not reach the anchor: then the cycle is the owner's.
//
// Adaptive width (BlockAdaptation, block-width-adapt-v1; off unless the binding enables it). Three host rules on top
// of the synchronisation above, none of which can change an emitted id:
//   - acceptance that follows the text: the per-row counts forget (acceptance_keep per round) and a row nobody reached
//     lately falls back to the pooled rate of the rows that were, so the window owner's width choice
//     (MtpMinPWindowController, external rows) moves within a few rounds of the text changing;
//   - burst gears: the lane's gear B in {4, 8, 16} (AsymmetricBurstController, the model's [drafter.policy.burst])
//     bounds the ids one pass proposes to B - 1, further bounded by the drafter's block and by the depth the route
//     asks for (its widest verify window). A route whose widest window has 8 rows drafts B16 as B8;
//   - source arbitration (SourceArbiter): the wall time from commit to commit prices this source's rounds and the
//     owner's own rounds (tokens per ms, EMA). After a few rounds of its own the source leaves the owner a short probe;
//     the faster arm then keeps the cycles and the other is probed again at a doubling interval. A text the block
//     drafter follows badly is therefore decoded by the owner's drafts instead of by wide, mostly rejected windows.
//
// Pass carry (BlockAdaptation::carry, block-pass-carry-v1; off unless the binding enables it, and only with the gears).
// The gear bounds the ids of one drafter pass and the route bounds the ids of one verify window; where the gear is
// wider than the route's window (B16 on a route whose widest window has 8 rows) the pass drafts the gear's ids, the
// window takes the route's and the rest waits. The rest is offered to the next cycle, with no drafter pass, only
// when the window verified and accepted every id it was given and the target's own next id is the id the pass
// drafted at that row: then the waiting ids are exactly what the pass proposed after the new pending id. Any other
// outcome (a rejected or unevaluated row, another id, a foreign, declined or abandoned cycle, a restart) drops them
// and the next cycle drafts again. One B16 pass therefore serves up to two 8-row windows: 16 ids for one pass.
//
// EXACT: a proposal only sets how many rows a verify window commits; the emitted ids are the target's selections.
// Home: shared (strix::spec::dflash).
#include "strix/spec/dflash/survival_receipt.hpp"
#include "strix/spec/verify/predictable_depth.hpp"
#include "strix/spec/window_rate.hpp"
#include "strix/token_sampling_device.hpp"
#include "strix/spec/verify_width_optimizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::spec::dflash {

// One compact reply per row. The selector edge plane is [row][predecessor][candidate].
// Store the same integer intervals used for the draw, in increasing token order.
struct ExactSelectorRow {
    ExactDistribution::Entry entries[16];
    unsigned count, token;

    [[nodiscard]] ExactDistribution law() const {
        if (!count || count > 16) throw std::invalid_argument("invalid selector support");
        return ExactDistribution(std::vector<ExactDistribution::Entry>(entries, entries + count));
    }
};

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline bool sample_selector_path(const float* edges, const unsigned* ids, unsigned rows, unsigned k,
                                 unsigned vocabulary, double temperature, std::uint64_t key,
                                 std::uint64_t first, ExactSelectorRow* out,
                                 unsigned* sorted, double* probabilities) {
    if (!rows || !k || k > 16 || first > UINT64_MAX - (rows - 1U)) return false;
    constexpr auto scale = ExactDistribution::denominator;
    unsigned previous = 0;
    for (unsigned i = 0; i < rows; ++i) {
        const auto offset = std::size_t{i} * k;
        ResidentTokenDraft scratch{};
        // Use the shared stable normalization and id validation. Only the integer draw below
        // selects the predecessor for the next row.
        if (sample_compact_draft_row(edges + (offset + previous) * k, ids + offset, k, vocabulary,
                                     temperature, false, 0.0, first + i, sorted, probabilities, scratch) == k)
            return false;
        const auto ticket = speculation_rng_detail::draw_bits(key, first + i,
            SpeculationRandomDrawClass::draft_proposal) % scale;
        auto& row = out[i];
        row.count = 0;
        unsigned low = 0;
        double cdf = 0;
        for (unsigned j = 0; j < k; ++j) {
            cdf += scratch.distribution.probabilities[j];
            const unsigned high = j + 1 == k ? scale : static_cast<unsigned>(cdf * scale + 0.5);
            if (high == low) continue;
            row.entries[row.count++] = {scratch.distribution.tokens[j], high - low};
            if (low <= ticket && ticket < high) row.token = scratch.distribution.tokens[j];
            low = high;
        }
        previous = 0;
        while (previous < k && ids[offset + previous] != row.token) ++previous;
        if (previous == k) return false;
    }
    return true;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline bool sample_selector_path(const float* edges, const unsigned* ids, unsigned rows, unsigned k,
                                 unsigned vocabulary, double temperature, std::uint64_t key,
                                 std::uint64_t first, ExactSelectorRow* out) {
    unsigned sorted[16];
    double probabilities[16];
    return sample_selector_path(edges, ids, rows, k, vocabulary, temperature, key, first,
                                out, sorted, probabilities);
}

// The device may compute a longer suffix. Admit each row from its conditional law
// before consulting that row's draw. Never recycle sampled suffixes across passes.
class ExactBlockWindow {
    AcceptanceCalibration calibration_;
    std::vector<DraftFeatures> features_;
    double temperature_;

public:
    explicit ExactBlockWindow(double temperature) : temperature_(temperature) {}

    BlockProposal plan(std::span<const ExactSelectorRow> rows, std::uint64_t first,
                       double base_ms, double slope_ms) {
        features_.clear();
        LinearWindow window(base_ms, slope_ms, temperature_);
        std::vector<ExactDistribution> laws;
        for (const auto& row : rows) {
            auto law = row.law();
            DraftFeatures f{};
            for (const auto entry : law.support()) {
                const double p = double(entry.mass) / ExactDistribution::denominator;
                f.confidence = std::max(f.confidence, p);
                f.entropy -= p * std::log2(p) / 4.0;
            }
            f.entropy = std::min(1.0, f.entropy);
            if (!window.admit(calibration_, f)) break;
            if (!law.mass(row.token)) throw std::invalid_argument("selector token outside support");
            features_.push_back(f);
            laws.push_back(std::move(law));
        }
        auto proposal = PredictableDepthPolicy(laws.size()).propose(first,
            [&](auto prefix) { return std::move(laws[prefix.size()]); },
            [&](auto pos, auto, auto, auto) { return rows[pos - first].token; });
        for (std::size_t i = 0; i < features_.size(); ++i)
            proposal.acceptance[i] = calibration_.predict(temperature_, i, features_[i]);
        return proposal;
    }

    void observe(std::size_t verified, std::size_t accepted) {
        if (verified > features_.size()) throw std::invalid_argument("unplanned verify rows");
        calibration_.observe(temperature_, std::span(features_).first(verified), accepted);
        features_.clear();
    }
};


struct BlockProposalStats {
    std::uint64_t rounds = 0U;        // cycles this source drafted and the target committed
    std::uint64_t proposed = 0U;      // ids proposed in those cycles
    std::uint64_t verified = 0U;      // of them, rows the window evaluated
    std::uint64_t accepted = 0U;      // of them, rows the target accepted
    std::uint64_t emitted = 0U;       // ids those cycles published (accepted + 1 per round, less at a stop)
    std::uint64_t restarts = 0U;      // sequence restarts (first proposal included)
    std::uint64_t declined = 0U;      // cycles left to the owner's drafts
    std::uint64_t foreign = 0U;       // committed cycles this source did not draft
    std::vector<std::uint64_t> accepted_histogram;  // [accepted] -> rounds, 0 .. max depth
    std::string closed;               // the last reason a proposal was declined (empty: none)
    bool failed = false;              // the drafter threw: no further proposal
    // Adaptive width (BlockAdaptation); all zero when it is off.
    bool adaptive = false;
    std::uint64_t gear_rounds[3]{};   // B4 / B8 / B16 passes; a shortened B16 pass counts as B8
    std::uint64_t gear_limited = 0U;  // proposals the gear shortened below the route's depth
    std::uint64_t yielded = 0U;       // cycles the arbiter left to the owner's drafts (also counted in `declined`)
    std::uint64_t switches = 0U;      // arbiter decisions that moved the cycles to the other arm
    std::uint64_t probes = 0U;        // probes of the arm that does not hold the cycles
    // Pass carry (BlockAdaptation::carry); zero when it is off.
    bool carry = false;
    std::uint64_t carried = 0U;       // cycles served from the ids a previous pass drafted past its window (no pass)
    std::uint64_t carried_ids = 0U;   // ids proposed in those cycles (also counted in `proposed`)
    std::uint64_t carry_dropped = 0U; // passes whose waiting ids were dropped before a cycle took them all
    double block_tokens_per_ms = 0.0, owner_tokens_per_ms = 0.0;  // the arbiter's estimates (0: not measured)
    std::string_view arm = "block";   // the arm that holds the cycles

    [[nodiscard]] double tokens_per_round() const noexcept {
        return rounds == 0U ? 0.0 : static_cast<double>(emitted) / static_cast<double>(rounds);
    }
    [[nodiscard]] std::string json() const {
        std::string out = "{\"rounds\":" + std::to_string(rounds) + ",\"proposed\":" + std::to_string(proposed) +
            ",\"verified\":" + std::to_string(verified) + ",\"accepted\":" + std::to_string(accepted) +
            ",\"emitted\":" + std::to_string(emitted) + ",\"restarts\":" + std::to_string(restarts) +
            ",\"declined\":" + std::to_string(declined) + ",\"foreign\":" + std::to_string(foreign) +
            ",\"accepted_histogram\":[";
        for (std::size_t i = 0U; i < accepted_histogram.size(); ++i)
            out += (i ? "," : "") + std::to_string(accepted_histogram[i]);
        char number[64];
        std::snprintf(number, sizeof number, "%.4f", tokens_per_round());
        out += std::string("],\"tokens_per_round\":") + number + ",\"failed\":" + (failed ? "true" : "false") +
               ",\"closed\":\"" + closed + "\"";
        if (adaptive) {
            char rates[96];
            std::snprintf(rates, sizeof rates, "\"block_tokens_per_ms\":%.5f,\"owner_tokens_per_ms\":%.5f",
                          block_tokens_per_ms, owner_tokens_per_ms);
            out += ",\"adaptive\":{\"gear_rounds\":[" + std::to_string(gear_rounds[0]) + "," +
                   std::to_string(gear_rounds[1]) + "," + std::to_string(gear_rounds[2]) + "],\"gear_limited\":" +
                   std::to_string(gear_limited) + ",\"arm\":\"" + std::string(arm) + "\",\"yielded\":" +
                   std::to_string(yielded) + ",\"switches\":" + std::to_string(switches) + ",\"probes\":" +
                   std::to_string(probes) + "," + rates;
            if (carry)
                out += ",\"carry\":{\"cycles\":" + std::to_string(carried) + ",\"ids\":" +
                       std::to_string(carried_ids) + ",\"dropped\":" + std::to_string(carry_dropped) + "}";
            out += "}";
        }
        out += "}";
        return out;
    }
};

// Per-row acceptance of the proposals, conditional on the earlier rows accepted: the window owner sizes its window
// with it (external rows). Starts at `prior` with `weight` pseudo-rows per row.
// keep < 1: every observed round first scales the counts by `keep`, so the estimate follows the recent rounds (about
// 1 / (1 - keep) of them). pooled: a row's pseudo-rows carry the pooled rate of every reached row instead of the
// fixed prior, so the rows behind a row that keeps failing (never reached, hence never counted) are not priced at
// the prior: the expected length of a window follows the observed geometric rate.
class RowAcceptance {
public:
    RowAcceptance(std::uint32_t rows, double prior = 0.6, double weight = 2.0, double keep = 1.0, bool pooled = false)
        : reached_(rows, 0.0), accepted_(rows, 0.0), prior_(prior), weight_(weight),
          keep_(keep > 0.0 && keep < 1.0 ? keep : 1.0), pooled_(pooled) {}
    [[nodiscard]] double at(std::uint32_t row) const noexcept {
        const double base = pooled_ ? pooled() : prior_;
        if (row >= reached_.size()) return base;
        return (accepted_[row] + base * weight_) / (reached_[row] + weight_);
    }
    // The rate over every reached row, with the prior's pseudo-rows.
    [[nodiscard]] double pooled() const noexcept {
        return (sum_accepted_ + prior_ * weight_) / (sum_reached_ + weight_);
    }
    void reset() noexcept {
        std::fill(reached_.begin(), reached_.end(), 0.0);
        std::fill(accepted_.begin(), accepted_.end(), 0.0);
        sum_reached_ = sum_accepted_ = 0.0;
    }
    // `verified` rows were evaluated and the leading `accepted` of them matched. `first`: the row of the pass the
    // first evaluated row was drafted at (0 unless the cycle carried the ids a pass drafted past its window).
    void observe(std::uint32_t verified, std::uint32_t accepted, std::uint32_t first = 0U) noexcept {
        if (keep_ < 1.0) {
            for (std::size_t j = 0U; j < reached_.size(); ++j) {
                reached_[j] *= keep_;
                accepted_[j] *= keep_;
            }
            sum_reached_ *= keep_;
            sum_accepted_ *= keep_;
        }
        const auto begin = std::min<std::size_t>(first, reached_.size());
        const auto rows = std::min<std::size_t>(std::size_t{first} + verified, reached_.size());
        for (std::size_t j = begin; j < rows; ++j) {
            reached_[j] += 1.0;
            sum_reached_ += 1.0;
            if (j - begin < accepted) {
                accepted_[j] += 1.0;
                sum_accepted_ += 1.0;
            } else {
                break;  // later rows were not conditioned on an accepted predecessor
            }
        }
    }

private:
    std::vector<double> reached_, accepted_;
    double prior_, weight_, keep_;
    bool pooled_;
    double sum_reached_ = 0.0, sum_accepted_ = 0.0;
};

inline constexpr std::string_view block_width_adapt_identity = "block-width-adapt-v1";
inline constexpr std::string_view block_pass_carry_identity = "block-pass-carry-v1";

// Adaptive width of a block proposal source (see the header). Off by default: a controller built without it keeps
// the fixed prior, the route's depth and every cycle. The thresholds are scheduling constants of the shared
// controller, not of one model or machine: they count rounds and compare two measured rates.
struct BlockAdaptation {
    bool enabled = false;
    // The model's burst gears ([drafter.policy.burst]); unset: the proposals keep the depth the route asks for.
    std::optional<BurstHysteresisConfig> burst;
    std::uint32_t max_block = kVerifyOptMaxBlock;  // largest block the verify route admits
    std::uint32_t pass_max_block = 0U;  // largest drafter/model pass block; 0 inherits max_block (carry only)
    double acceptance_keep = DraftSurvivalCalibration::default_keep;  // RowAcceptance keep
    bool arbitrate = true;           // SourceArbiter
    double rate_alpha = 0.34;        // EMA of an arm's tokens and ms per cycle
    std::uint32_t warm_rounds = 3U;  // rounds of this source before the owner's first probe
    std::uint32_t probe_rounds = 4U; // cycles of a probe; the first one after a switch is not timed
    std::uint32_t hold_rounds = 24U; // cycles the faster arm keeps before the other is probed again
    std::uint32_t hold_max = 192U;   // the interval doubles up to this while the probe keeps losing
    double margin = 1.05;            // the owner's arm takes the cycles only when it is this much faster
    // Pass carry (see the header): one pass drafts the gear's ids and the ids past the route's window wait for the
    // next cycle. Needs `enabled` and `burst`; off: a pass drafts what one window takes, as before.
    bool carry = false;
    bool survival_feedback = false;  // use the pass's calibrated conditional probabilities at both width decisions
};

// Which draft source runs the cycles of a lane: this block source or the window owner's own drafts. Both arms are
// priced by what they delivered: emitted ids over the wall time from the previous commit to the cycle's commit.
class SourceArbiter {
public:
    enum class Mode : std::uint8_t { block, owner_probe, owner, block_probe };

    explicit SourceArbiter(const BlockAdaptation& config)
        : alpha_(config.rate_alpha > 0.0 && config.rate_alpha <= 1.0 ? config.rate_alpha : 0.34),
          warm_(std::max(config.warm_rounds, 1U)), probe_(std::max(config.probe_rounds, 2U)),
          hold_base_(std::max(config.hold_rounds, 1U)), hold_max_(std::max(config.hold_max, config.hold_rounds)),
          margin_(config.margin >= 1.0 ? config.margin : 1.0), hold_(hold_base_) {}

    [[nodiscard]] Mode mode() const noexcept { return mode_; }
    // The block source drafts the next cycle.
    [[nodiscard]] bool block_turn() const noexcept { return mode_ == Mode::block || mode_ == Mode::block_probe; }
    [[nodiscard]] double block_rate() const noexcept { return block_.rate(); }
    [[nodiscard]] double owner_rate() const noexcept { return owner_.rate(); }
    [[nodiscard]] std::uint64_t switches() const noexcept { return switches_; }
    [[nodiscard]] std::uint64_t probes() const noexcept { return probes_; }

    // One committed cycle. ours: the block source drafted it; emitted: ids it published; ms: wall time since the
    // previous commit of the same sequence (<= 0: not timed).
    void observe(bool ours, std::size_t emitted, double ms) noexcept {
        if (emitted == 0U) return;
        const bool timed = ms > 0.0 && std::isfinite(ms) && untimed_ == 0U;
        if (untimed_ != 0U) --untimed_;
        if (timed) (ours ? block_ : owner_).add(static_cast<double>(emitted), ms, alpha_);
        switch (mode_) {
            case Mode::block:
                if (!ours) return;  // a cycle the source could not serve is no judgement of it
                if (++block_rounds_ < warm_) return;
                if (!owner_probed_) return enter(Mode::owner_probe, probe_);
                if (block_.samples != 0U && owner_.samples != 0U && owner_.rate() > margin_ * block_.rate()) {
                    ++switches_;
                    hold_ = hold_base_;
                    return enter(Mode::owner, hold_);
                }
                if (++held_ >= hold_) return enter(Mode::owner_probe, probe_);
                return;
            case Mode::owner_probe:
                if (--left_ != 0U) return;
                if (owner_.samples != 0U && block_.samples != 0U && owner_.rate() > margin_ * block_.rate()) {
                    ++switches_;
                    hold_ = hold_base_;
                    return enter(Mode::owner, hold_);
                }
                hold_ = std::min<std::uint64_t>(hold_ * 2U, hold_max_);
                return enter(Mode::block, 0U);
            case Mode::owner:
                if (--left_ != 0U) return;
                return enter(Mode::block_probe, probe_);
            case Mode::block_probe:
                if (--left_ != 0U) return;
                if (block_.samples != 0U && block_.rate() * margin_ >= owner_.rate()) {
                    ++switches_;
                    hold_ = hold_base_;
                    return enter(Mode::block, 0U);
                }
                hold_ = std::min<std::uint64_t>(hold_ * 2U, hold_max_);
                return enter(Mode::owner, hold_);
        }
    }
    // Another sequence (the next request of a served lane, or the one after an abandoned cycle): its text is
    // judged afresh, block source first.
    void restart() noexcept {
        mode_ = Mode::block;
        block_ = owner_ = Arm{};
        block_rounds_ = left_ = held_ = 0U;
        hold_ = hold_base_;
        untimed_ = 0U;
        owner_probed_ = false;
    }

    [[nodiscard]] static constexpr std::string_view mode_name(Mode mode) noexcept {
        switch (mode) {
            case Mode::block: return "block";
            case Mode::owner_probe: return "owner-probe";
            case Mode::owner: return "owner";
            case Mode::block_probe: return "block-probe";
        }
        return "block";
    }

private:
    struct Arm {
        double tokens = 0.0, ms = 0.0;
        std::uint64_t samples = 0U;
        void add(double emitted, double wall, double alpha) noexcept {
            tokens = samples ? tokens + alpha * (emitted - tokens) : emitted;
            ms = samples ? ms + alpha * (wall - ms) : wall;
            ++samples;
        }
        [[nodiscard]] double rate() const noexcept { return samples && ms > 0.0 ? tokens / ms : 0.0; }
    };
    void enter(Mode mode, std::uint64_t cycles) noexcept {
        // A probe measures its arm afresh, and the first cycle after any change of arm carries the other arm's
        // tail (the drafter's restart, the owner's cold chain): it is not a sample.
        if (mode == Mode::owner_probe) {
            owner_ = Arm{};
            owner_probed_ = true;
        }
        if (mode == Mode::block_probe) block_ = Arm{};
        if (mode == Mode::owner_probe || mode == Mode::block_probe) ++probes_;
        const bool was_block = block_turn();
        mode_ = mode;
        left_ = cycles;
        held_ = 0U;
        if (was_block != block_turn()) untimed_ = 1U;
    }

    double alpha_;
    std::uint64_t warm_, probe_, hold_base_, hold_max_;
    double margin_;
    Mode mode_ = Mode::block;
    Arm block_, owner_;
    std::uint64_t block_rounds_ = 0U, left_ = 0U, held_ = 0U, hold_, switches_ = 0U, probes_ = 0U;
    std::uint32_t untimed_ = 0U;
    bool owner_probed_ = false;
};

template <class Ops>
class BlockProposalController final : public spec::BlockProposer {
public:
    explicit BlockProposalController(Ops ops, const BlockAdaptation& adaptation = {})
        : ops_(std::move(ops)), adaptation_(adaptation),
          rows_(ops_.max_depth(), 0.6, 2.0, adaptation.enabled ? adaptation.acceptance_keep : 1.0, adaptation.enabled) {
        stats_.accepted_histogram.assign(std::size_t{ops_.max_depth()} + 1U, 0U);
        stats_.adaptive = adaptation_.enabled;
        if constexpr (requires(Ops& source, std::vector<std::uint32_t>& ids, DraftSurvivalCalibration* feedback) {
                          source.draft(1U, ids, feedback);
                      }) {
            if (adaptation_.enabled && adaptation_.survival_feedback) feedback_.emplace(adaptation_.acceptance_keep);
        }
        if (adaptation_.enabled && adaptation_.burst) gear_.emplace(*adaptation_.burst);
        carry_ = gear_.has_value() && adaptation_.carry;
        stats_.carry = carry_;
        if (adaptation_.enabled && adaptation_.arbitrate) arbiter_.emplace(adaptation_);
    }

    // The wall clock of the arbiter's cycle samples in ms (tests supply their own).
    void set_clock(std::function<double()> now_ms) { now_ms_ = std::move(now_ms); }
    [[nodiscard]] const SourceArbiter* arbiter() const noexcept { return arbiter_ ? &*arbiter_ : nullptr; }
    // B of the lane's gear, bounded by the pass when carrying, otherwise by the verify route (0: no gear).
    [[nodiscard]] std::uint32_t gear_block() const noexcept {
        return carry_ ? pass_block() : window_block();
    }
    [[nodiscard]] std::uint32_t window_block() const noexcept {
        return gear_ ? std::min(gear_->block_size(), std::max(adaptation_.max_block, 2U)) : 0U;
    }
    [[nodiscard]] std::uint32_t pass_block() const noexcept {
        const auto limit = carry_ && adaptation_.pass_max_block != 0U
            ? adaptation_.pass_max_block : adaptation_.max_block;
        return gear_ ? std::min(gear_->block_size(), std::max(limit, 2U)) : 0U;
    }
    [[nodiscard]] const RowAcceptance& row_acceptance() const noexcept { return rows_; }
    [[nodiscard]] const DraftSurvivalCalibration* feedback() const noexcept { return feedback_ ? &*feedback_ : nullptr; }
    // Ids of the last pass that wait for the next cycle (0: none; the next cycle drafts).
    [[nodiscard]] std::size_t carry_waiting() const noexcept { return tail_armed_ ? tail_.size() : 0U; }

    void set_relative_row_cost(double slope) noexcept override {
        if constexpr (requires { ops_.relative_row_cost = slope; }) ops_.relative_row_cost = slope;
    }

    bool sampling(double temperature, std::uint64_t key, bool selected = false) override {
        // The outer selector already owns competition. Rejection sampling must
        // never change its proposal source in response to wall-clock jitter.
        external_choice_ = selected || temperature > 0;
        if constexpr (requires { ops_.sampling(temperature, key); }) {
            if (temperature > 0) drop_carry();
            return ops_.sampling(temperature, key);
        }
        return temperature == 0;
    }

    void propose(std::uint32_t pending, std::uint64_t position, std::uint32_t depth,
                 spec::BlockProposal& out) override {
        out.clear();
        drafted_ = false;
        if (stats_.failed || depth == 0U) {
            drop_carry();
            return decline({});
        }
        // Reset before arbitration and depth selection: a new request must not inherit the previous
        // request's owner arm, B4 gear or acceptance history even for its first proposal. The owner states a new
        // request (begin_sequence) and an abandoned one (abandoned); the position test covers an owner that does not.
        if (adaptation_.enabled && timed_ && position != last_end_) restart_adaptation();
        bool gear_limited = false;
        // The owner's arm holds the cycles (or is being probed): its own drafts run this one.
        if (!external_choice_ && arbiter_ && !arbiter_->block_turn()) {
            drop_carry();
            ++stats_.yielded;
            return decline({});
        }
        // The gear bounds the pass: B - 1 ids, inside the drafter's block and the route's depth. With the pass carry
        // the route's depth bounds the window only: the pass keeps the gear's ids and the rest waits (below).
        std::uint32_t pass = depth;
        if (gear_) {
            const auto bound = pass_block() - 1U;
            const auto window_bound = window_block() - 1U;
            gear_limited = window_bound < std::min(depth, ops_.max_depth());
            depth = std::min(depth, window_bound);
            pass = carry_ ? std::max(depth, std::min(bound, ops_.max_depth())) : depth;
        }
        // The ids the previous pass drafted after this pending id: the cycle's candidates, with no pass. The drafter
        // is in step (the previous commit accepted through this position) and reads nothing here.
        if (tail_armed_ && !tail_.empty() && synced_ && anchor_ == position && tail_position_ == position &&
            tail_pending_ == pending) {
            const auto count = std::min<std::size_t>(depth, tail_.size());
            out.tokens.assign(tail_.begin(), tail_.begin() + static_cast<std::ptrdiff_t>(count));
            tail_.erase(tail_.begin(), tail_.begin() + static_cast<std::ptrdiff_t>(count));
            tail_armed_ = false;  // armed again by this cycle's commit, when ids still wait
            row_base_ = tail_row_;
            price(position, out);
            ++stats_.carried;
            stats_.carried_ids += count;
            drafted_ = true;
            drafted_rows_ = static_cast<std::uint32_t>(count);
            proposed_at_ = std::chrono::steady_clock::now();
            return;
        }
        drop_carry();
        row_base_ = 0U;
        try {
            if (!ops_.commit_through(position)) return decline(ops_.closed());
            if (!synced_ || anchor_ != position) {
                ops_.restart(pending, position);
                ++stats_.restarts;
                synced_ = true;
                anchor_ = position;
            }
            const auto count = std::min(pass, ops_.max_depth());
            if constexpr (requires { ops_.draft_exact(count, position + 1U); }) {
                // A sampled pass owns its laws and calibrated prices. Never put its
                // suffix into the id-only greedy carry.
                const auto limit = std::min(depth, count);
                bool exact = true;
                if constexpr (requires { ops_.sampled(); }) {
                    exact = ops_.sampled();
                    if (!exact) ops_.draft(count, out.tokens, feedback_ ? &*feedback_ : nullptr);
                }
                if (exact) {
                    out = ops_.draft_exact(limit, position + 1U);
                    if (out.tokens.size() > limit || out.q.size() != out.tokens.size() ||
                        out.acceptance.size() != out.tokens.size())
                        return fail("unaligned sampled block", out);
                    for (std::size_t j = 0; j < out.tokens.size(); ++j)
                        if (!out.q[j].mass(out.tokens[j])) return fail("invalid sampled token", out);
                }
            } else if constexpr (requires { ops_.draft(count, out.tokens, static_cast<DraftSurvivalCalibration*>(nullptr)); })
                ops_.draft(count, out.tokens, feedback_ ? &*feedback_ : nullptr);
            else
                ops_.draft(count, out.tokens);
        } catch (const std::exception& error) {
            return fail(error.what(), out);
        } catch (...) {
            return fail("the drafter failed", out);
        }
        if (out.tokens.size() > pass) out.tokens.resize(pass);
        if (out.tokens.empty()) return decline("the drafter proposed nothing");
        // The ids past the window wait: the first of them is the id the pass expects as the next pending id.
        if (out.tokens.size() > depth) {
            tail_.assign(out.tokens.begin() + static_cast<std::ptrdiff_t>(depth), out.tokens.end());
            out.tokens.resize(depth);
        }
        if (gear_) {
            const auto drafted = std::min(pass, ops_.max_depth());
            ++stats_.gear_rounds[gear_->gear() == BurstGear::b4 ? 0U : drafted >= 15U ? 2U : 1U];
            if (gear_limited) ++stats_.gear_limited;
        }
        if (out.q.empty()) price(position, out);
        drafted_ = true;
        drafted_rows_ = static_cast<std::uint32_t>(out.tokens.size());
        proposed_at_ = std::chrono::steady_clock::now();
    }

    void committed(const spec::BlockCycle& cycle) override {
        const bool ours = drafted_ && cycle.proposed;
        drafted_ = false;
        observe_arms(cycle, ours);
        report_ids(cycle);
        if (ours) report_round(cycle);
        if (!ours) {
            ++stats_.foreign;
            synced_ = false;
            drop_carry();
            return;
        }
        ++stats_.rounds;
        stats_.proposed += drafted_rows_;
        stats_.verified += cycle.verified;
        stats_.accepted += cycle.accepted;
        stats_.emitted += cycle.emitted.size();
        ++stats_.accepted_histogram[std::min<std::size_t>(cycle.accepted, stats_.accepted_histogram.size() - 1U)];
        rows_.observe(cycle.verified, cycle.accepted, row_base_);
        if (feedback_)
            feedback_->observe(cycle.position, cycle.verified, cycle.accepted, cycle.emitted.size());
        if (gear_ && !cycle.emitted.empty())
            (void)gear_->observe_round(static_cast<std::uint32_t>(std::min<std::size_t>(cycle.emitted.size(), 0xffffU)));
        if (!synced_ || anchor_ != cycle.position || cycle.emitted.empty()) {
            synced_ = false;
            drop_carry();
            return;
        }
        const auto end = cycle.position + cycle.emitted.size();
        try {
            if (!ops_.commit_through(end)) {
                stats_.closed = ops_.closed();
                synced_ = false;
                drop_carry();
                return;
            }
            ops_.accept(cycle.emitted);
            anchor_ = end;
        } catch (const std::exception& error) {
            stats_.failed = true;
            stats_.closed = error.what();
            synced_ = false;
            drop_carry();
            return;
        } catch (...) {
            stats_.failed = true;
            stats_.closed = "the drafter failed";
            synced_ = false;
            drop_carry();
            return;
        }
        arm_carry(cycle, end);
    }

    // The owner's request ends with an abandoned cycle (a failed cycle, a refused selection), so the next proposal
    // belongs to another sequence wherever it starts: the arm, the gear and the acceptance are forgotten here, not
    // left to the position test of propose(), which an abandoned cycle (no commit to compare against) cannot arm.
    void abandoned() noexcept override {
        drop_carry();
        drafted_ = false;
        synced_ = false;
        timed_ = false;
        if (adaptation_.enabled) restart_adaptation();
    }

    // Another request on this lane (spec::BlockProposer::begin_sequence): the drafter restarts at its first
    // proposal and the adaptive width starts from its configured prior, also when the request begins at the
    // position the previous one ended.
    void begin_sequence() noexcept override {
        drafted_ = false;
        synced_ = false;
        timed_ = false;
        if (adaptation_.enabled) restart_adaptation();
        if constexpr (requires { { ops_.begin_sequence() } noexcept; }) ops_.begin_sequence();
    }

    [[nodiscard]] const BlockProposalStats& stats() const noexcept { return stats_; }
    [[nodiscard]] Ops& ops() noexcept { return ops_; }

private:
    void price(std::uint64_t position, spec::BlockProposal& out) const {
        out.acceptance.resize(out.tokens.size());
        for (std::uint32_t j = 0U; j < out.tokens.size(); ++j) out.acceptance[j] = rows_.at(row_base_ + j);
        if (feedback_) feedback_->apply(position, row_base_, out.acceptance);
    }

    // The waiting ids of the last pass are no longer what a pass would propose after the pending id.
    void drop_carry() noexcept {
        if (!tail_.empty()) ++stats_.carry_dropped;
        tail_.clear();
        tail_armed_ = false;
    }
    // After a cycle of this source committed and the drafter accepted through `end`: the ids the pass drafted past
    // the window stay candidates only when the window verified and accepted every id it was given, published the
    // target's next id as well, and that id is the one the pass drafted at that row. The row is then consumed as the
    // pending id and the ids after it wait for the next cycle.
    void arm_carry(const spec::BlockCycle& cycle, std::uint64_t end) noexcept {
        tail_armed_ = false;
        if (tail_.empty()) return;
        if (cycle.verified != drafted_rows_ || cycle.accepted != drafted_rows_ ||
            cycle.emitted.size() != std::size_t{drafted_rows_} + 1U || cycle.emitted.back() != tail_.front() ||
            tail_.size() < 2U)
            return drop_carry();
        tail_.erase(tail_.begin());
        tail_row_ = row_base_ + drafted_rows_ + 1U;
        tail_position_ = end;
        tail_pending_ = cycle.emitted.back();
        tail_armed_ = true;
    }
    void restart_adaptation() noexcept {
        drop_carry();
        if (gear_) gear_->reset();
        if (arbiter_) {
            arbiter_->restart();
            stats_.block_tokens_per_ms = stats_.owner_tokens_per_ms = 0.0;
            stats_.arm = SourceArbiter::mode_name(arbiter_->mode());
        }
        // Reuse the allocated row storage; no allocation in this noexcept path.
        rows_.reset();
        if (feedback_) feedback_->reset();
        timed_ = false;
    }
    // The arbiter's sample of a committed cycle: the wall time since the previous commit, when that commit ended
    // where this cycle began (the same sequence, nothing in between).
    // A cycle that does not begin where the previous commit ended belongs to another sequence (the next request of
    // a served lane): its text is judged afresh, so the gear returns to B8 and the arbiter to the block source.
    void observe_arms(const spec::BlockCycle& cycle, bool ours) noexcept {
        const bool followed = timed_;
        const bool continued = followed && cycle.position == last_end_;
        if (adaptation_.enabled && followed && !continued) restart_adaptation();
        timed_ = !cycle.emitted.empty();
        last_end_ = cycle.position + cycle.emitted.size();
        if (external_choice_ || !arbiter_) return;
        double now = 0.0;
        try {
            now = now_ms_ ? now_ms_()
                          : std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
        } catch (...) {
            timed_ = false;
            return;
        }
        const double ms = continued ? now - last_ms_ : -1.0;
        last_ms_ = now;
        arbiter_->observe(ours, cycle.emitted.size(), ms);
        stats_.switches = arbiter_->switches();
        stats_.probes = arbiter_->probes();
        stats_.block_tokens_per_ms = arbiter_->block_rate();
        stats_.owner_tokens_per_ms = arbiter_->owner_rate();
        stats_.arm = SourceArbiter::mode_name(arbiter_->mode());
    }
    // The optional operations. A failure of one never reaches the target's cycle: it stops this source.
    void report_ids(const spec::BlockCycle& cycle) noexcept {
        if constexpr (requires(Ops& ops) { ops.committed_ids(cycle.position, cycle.emitted); }) {
            if (stats_.failed || cycle.emitted.empty()) return;
            try {
                ops_.committed_ids(cycle.position, cycle.emitted);
            } catch (...) {
                stats_.failed = true;
                stats_.closed = "the drafter failed";
                synced_ = false;
            }
        }
    }
    void report_round(const spec::BlockCycle& cycle) noexcept {
        if constexpr (requires(Ops& ops) { ops.round(cycle, 0.0); }) {
            if (stats_.failed) return;
            try {
                ops_.round(cycle, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                           proposed_at_).count());
            } catch (...) {
                stats_.failed = true;
                stats_.closed = "the drafter failed";
                synced_ = false;
            }
        }
    }
    void decline(const std::string& reason) {
        ++stats_.declined;
        if (!reason.empty()) stats_.closed = reason;
        synced_ = synced_ && reason.empty();
    }
    void fail(const char* reason, spec::BlockProposal& out) {
        out.clear();
        drop_carry();
        stats_.failed = true;
        stats_.closed = reason;
        synced_ = false;
        ++stats_.declined;
    }

    Ops ops_;
    BlockAdaptation adaptation_;
    RowAcceptance rows_;
    std::optional<DraftSurvivalCalibration> feedback_;
    std::optional<AsymmetricBurstController> gear_;
    bool external_choice_ = false;
    std::optional<SourceArbiter> arbiter_;
    std::function<double()> now_ms_;
    bool timed_ = false;
    double last_ms_ = 0.0;
    std::uint64_t last_end_ = 0U;
    BlockProposalStats stats_;
    bool synced_ = false, drafted_ = false;
    std::uint64_t anchor_ = 0U;
    std::uint32_t drafted_rows_ = 0U;
    std::chrono::steady_clock::time_point proposed_at_{};
    // Pass carry: the ids of the last pass past its window. Armed: tail_ follows `tail_pending_` at `tail_position_`
    // and its first id was drafted at row `tail_row_` of the pass. row_base_: the pass row of this cycle's first id.
    bool carry_ = false, tail_armed_ = false;
    std::vector<std::uint32_t> tail_;
    std::uint64_t tail_position_ = 0U;
    std::uint32_t tail_pending_ = 0U, tail_row_ = 0U, row_base_ = 0U;
};

}  // namespace strix::spec::dflash
