#pragma once
#include "strix/spec/mtp/mtp_draft_cut.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace strix {
// A paired verify owner determines the peer's exchange size. Neither local
// timings nor a persisted cost prior may change its width or choose serial.
[[nodiscard]] constexpr bool mtp_timing_independent_schedule(
    bool paired, bool sampling, bool sample_timing_schedule) noexcept {
    return paired || (sampling && !sample_timing_schedule);
}

// Shared tier admission for the experimental, separately priced min-p controller.
[[nodiscard]] constexpr bool mtp_priced_minp(bool turbo, bool baseline, std::string_view controller) noexcept {
    return turbo && !baseline && controller == "priced-minp";
}
// Seeded min-p (request-local relative cost prior, separately priced draft steps; active only for a request that starts
// below 512 positions, hip_mtp_window_verifier.hip): the FAST/TURBO adaptive default. Measured on Qwen4 Q4_K C1 en-prose
// 256 tokens, ids equal: FAST -1.9 % (3/3 rounds), TURBO -3.1 % (2/2); 2K unchanged (not engaged). An unset control
// selects it; STRIX_MTP_CONTROLLER=min-p restores the incumbent and any other named controller wins.
[[nodiscard]] constexpr bool mtp_seeded_minp(bool fast_or_turbo, bool baseline, std::string_view controller) noexcept {
    return fast_or_turbo && !baseline && (controller.empty() || controller == "seeded-minp");
}
// Adaptive verify width of an external block proposal (STRIX_DFLASH_WIDTH_ADAPT, default on; 0 restores the probe
// of every unmeasured width and the ranking by each owner's own samples). Read once per process.
[[nodiscard]] bool mtp_external_width_adapt_default();
// Pass carry of an external block proposal source (STRIX_DFLASH_PASS_CARRY, default off): a drafter pass wider than
// the route's widest verify window keeps its remaining ids for the next cycle (strix/spec/dflash/block_proposal.hpp).
[[nodiscard]] bool mtp_external_pass_carry_default();
// Cost estimate of one window owner (or of a serial row per emitted token), from cycle wall-time samples.
// legacy: EMA (alpha 0.25), each sample capped at twice the estimate; the first sample sets it.
// robust: the last 8 samples; with fewer than 3 the minimum (a provisional estimate a single slow sample cannot
// inflate), then their median (one outlier never moves it).
class MtpWindowCostEstimate {
public:
    enum class Model {legacy,robust};
    explicit MtpWindowCostEstimate(Model model=Model::robust):model_(model) {}
    void add(double ms);
    [[nodiscard]] double value() const noexcept {return value_;}
    [[nodiscard]] std::uint64_t samples() const noexcept {return samples_;}
    // Robust model: fewer than 3 samples, the estimate is provisional.
    [[nodiscard]] bool provisional() const noexcept {return samples_<3U;}
private:
    Model model_;
    double value_=0.0;
    std::uint64_t samples_=0;
    std::array<double,8> recent_{};
};

// The D-022 window controller (min-p cut, per-bin acceptance calibration, owner chosen by expected tokens per
// estimated ms). Host-only and deterministic given its inputs, so the verifier and the tests share it.
// With the robust cost model it also re-probes: an owner whose estimate is provisional, or implausible (above
// a larger owner's), and that has gone `reprobe_cycles` choices unused is chosen once more when it fits; each
// probe doubles that owner's interval, so probes stay O(log cycles).
// Robust model: an owner whose estimate rests on one timed sample (that sample is its provisional minimum) is
// treated like an unmeasured owner: drafting may continue to reach it and, as the cap, it is chosen once more.
// Its second sample lets the minimum discard one slow first sample, so that sample cannot rule the owner out
// for the rest of the request (at most one extra window per owner and cost reset).
class MtpMinPWindowController {
public:
    static constexpr std::size_t serial=static_cast<std::size_t>(-1);
    struct OwnerStats {std::uint32_t rows=0;std::uint64_t cycles=0;double cycle_ms=0.0;std::uint64_t probes=0;};
    // Persisted cost of one option: rows 1 = serial (ms per emitted token), else an owner (ms per cycle).
    struct CostPrior {std::uint32_t rows=0;double ms=0.0;std::uint64_t samples=0;};
    // timing_independent: the window schedule must not depend on measured times (sampled verification):
    // always draft to the cut, and choose the smallest owner covering the confident drafts.
    MtpMinPWindowController(std::vector<std::uint32_t> owner_rows,float min_probability,
        MtpWindowCostEstimate::Model model=MtpWindowCostEstimate::Model::robust,std::uint64_t reprobe_cycles=64,
        bool timing_independent=false,bool price_draft=false,bool seed_short_prompt_costs=false);
    // Whether one more draft can still pay off (see HipMtpWindowVerifier::worth_drafting).
    [[nodiscard]] bool worth_drafting(std::span<const float> p,
        std::uint32_t max_draft_steps=spec::MtpDraftSchedule::max_depth) const;
    [[nodiscard]] spec::MtpDraftSchedule draft_schedule(std::uint32_t max_draft_steps=spec::MtpDraftSchedule::max_depth) const;
    // Owner index (ascending rows) or `serial`; fits[o] != 0 when owner o is admissible this cycle.
    [[nodiscard]] std::size_t choose(std::span<const float> p,std::size_t candidates,std::span<const std::uint8_t> fits,double paid_draft_ms=0.0);
    void calibrate(std::span<const float> p,std::size_t accepted_drafts,std::size_t verified_rows);
    // Candidate rows from `first` on come from another proposal source (context n-grams) with these
    // acceptance estimates: they size the window like draft rows, never enter the calibration.
    // block_pass: every candidate of the cycle comes from one pass of an external block source (a block drafter),
    // which is what the adaptive width below prices; a copy span from row 0 is not one.
    void set_external_rows(std::size_t first,std::span<const double> acceptance,bool block_pass=false);
    void clear_external_rows() noexcept {external_first_=serial;external_.clear();external_pass_=false;}
    // A cycle whose candidates all come from one external block pass (external rows from row 0, block_pass). With the adaptive
    // width on, choose() ranks the owners the proposal can fill by expected tokens per ms, where the expected tokens
    // are the source's own per-row acceptance and the ms of an owner is:
    //   its own estimate once it holds a clean sample (two samples under the seeded costs, whose first sample
    //   carries the window's first touch; one otherwise: an owner's untimed first window absorbs it);
    //   else the line through the clean owners around it (the nearest two on one side when it lies outside them);
    //   else, with one clean owner, that owner's cost scaled by a row share of external_row_share per row.
    // While no owner holds a clean sample the row share alone ranks them (only the ratio of two costs matters).
    // The first external_warm_cycles such cycles of a session take the widest owner the proposal fills: the source's
    // acceptance is still its prior, and a wide window is what measures the later rows. From then on a narrower or
    // wider owner is taken when its rate, at its inferred cost, beats the others, and its own samples then replace
    // the inference. No owner is probed for its own sake, so a text the source follows keeps its widest window from
    // the first cycle, and a text it follows badly is cut on the third.
    static constexpr double external_row_share=0.10;
    static constexpr std::uint64_t external_warm_cycles=2;
    void set_external_adaptive(bool enabled) noexcept {external_adaptive_=enabled;}
    [[nodiscard]] bool external_adaptive() const noexcept {return external_adaptive_;}
    // Depth-1 (k = 0 -> R2 verify) confidence threshold; defaults to min_probability.
    void set_depth1_min_probability(float p);
    [[nodiscard]] float depth1_min_probability() const noexcept {return depth1_min_probability_;}
    // Wall time from the previous verified cycle to the end of this one (owner or `serial`, emitted > 0).
    // An owner's first window pays one-time admission and first touch: it is not a sample.
    void observe(std::size_t owner,std::size_t emitted,double ms,
        std::uint32_t draft_steps=0,double draft_ms=0.0);
    // A new request starts with the configured prior, not a previous workload's
    // acceptance bins, cycle costs or exploration history.
    void begin_session();
    bool set_price_draft_steps(bool enabled,bool seed_short_prompt_costs=false);
    [[nodiscard]] bool seeds_short_prompt_costs() const noexcept {return seed_short_prompt_costs_;}
    // Bootstrap prior from a persisted cost table (controller input only: it changes which owner the cost model
    // ranks first). It is kept apart from the measured samples and adds no sample weight: an option's prior is its
    // cost only while that option has no timed sample of its own (an owner's untimed first window included), and
    // every prior still in use expires `prior_cycles` observed cycles after seeding. Warm-up, acceptance
    // calibration and re-probe state are untouched. Unknown rows and non-positive or non-finite costs are ignored.
    static constexpr std::uint64_t prior_cycles=4;
    void seed_costs(std::span<const CostPrior> priors);
    // Prior-backed options (no own sample, prior not expired).
    [[nodiscard]] std::size_t active_priors() const noexcept;
    // Measured estimates with at least `min_samples` samples, serial first.
    [[nodiscard]] std::vector<CostPrior> measured_costs(std::uint64_t min_samples=3) const;
    // Drops every cost estimate and prior; acceptance calibration, owner warm-up and probe intervals stay.
    void reset_costs();
    // No choice, sample or calibration yet (priors do not count).
    [[nodiscard]] bool fresh() const noexcept;
    // Serial first (rows 1), then the owners; cycles = own samples, cycle_ms = the estimate in use (prior while unmeasured).
    [[nodiscard]] std::vector<OwnerStats> owner_stats() const;
    [[nodiscard]] MtpWindowCostEstimate::Model model() const noexcept {return model_;}
private:
    struct Owner {
        std::uint32_t rows=0;MtpWindowCostEstimate cost;bool warmed=false;
        std::uint64_t last_used=0,interval=0,probes=0;
        double prior=0.0; // bootstrap prior (0 = none), never a sample
    };
    // Own samples first, else an unexpired prior.
    [[nodiscard]] static bool known(const MtpWindowCostEstimate& c,double prior) noexcept {return c.samples() || prior>0.0;}
    [[nodiscard]] static double cost(const MtpWindowCostEstimate& c,double prior) noexcept {return c.samples()?c.value():prior;}
    [[nodiscard]] double short_prompt_cost_scale() const noexcept;
    // Seeded owners: the cost this request's timed widths predict for `owner` (the line through the two widest timed
    // owners below it, or between the nearest timed owners below and above it; slope >= 0), 0 without two of them.
    [[nodiscard]] double measured_width_cost(const Owner& owner) const noexcept;
    [[nodiscard]] double owner_cost(const Owner&) const noexcept;
    [[nodiscard]] double acceptance(float p) const;
    [[nodiscard]] double expected_tokens(std::uint32_t rows,std::span<const float> p) const;
    [[nodiscard]] bool implausible(const Owner&) const;
    // Robust model, exactly one timed sample: the estimate is that sample alone.
    [[nodiscard]] bool single_sample(const Owner& o) const noexcept {
        return !seed_short_prompt_costs_ && model_==MtpWindowCostEstimate::Model::robust && o.cost.samples()==1U;}
    // External block cycles (see set_external_adaptive).
    [[nodiscard]] bool external_clean(const Owner& o) const noexcept {
        return o.cost.samples()>=(seed_short_prompt_costs_?2U:1U);}
    [[nodiscard]] double external_cost(std::size_t owner) const noexcept;
    [[nodiscard]] std::size_t choose_external(std::span<const float> p,std::size_t cap,std::span<const std::uint8_t> fits) const;
    std::vector<Owner> owners_;
    MtpWindowCostEstimate serial_,draft_step_;
    double serial_prior_=0.0;
    std::uint64_t prior_age_=0; // observed cycles since the priors were seeded
    MtpWindowCostEstimate::Model model_;
    float min_probability_;
    float depth1_min_probability_;
    bool timing_independent_=false,price_draft_=false,seed_short_prompt_costs_=false;
    bool external_adaptive_=mtp_external_width_adapt_default(),external_pass_=false;
    std::uint64_t external_cycles_=0; // external block cycles this session has chosen for
    std::uint64_t reprobe_cycles_,choices_=0;
    std::array<double,10> tested_{},accepted_{};
    std::size_t external_first_=serial;
    std::vector<double> external_;
};
} // namespace strix
