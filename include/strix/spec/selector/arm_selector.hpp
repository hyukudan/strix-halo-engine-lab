#pragma once
// Per-regime choice between the drafters (arms) of one decode: for example a bundled multi-token head (MTP, cheap per
// draft, wins on low acceptance) and a block drafter (one forward for any depth, wins only when deep drafts are
// accepted). Each arm is a complete BlockDrafter (its own Arbiter, chain wall and acceptance model, so serial / copy
// / chain / hybrid stay priced per arm); the selector picks the arm of every pass from its MEASURED rate (emitted
// tokens / pass wall, decayed) and keeps the idle arms in step through BlockDrafter::follow (stream + chain accept,
// no drafting). Scheduling only: the verify decides every emitted id, so ids equal those of any single arm.
//
// Policy (realised rates select the incumbent):
// - arm 0 starts (the incumbent). An arm with no measurement is probed once after `first_probe` passes;
// - a probe runs the arm for up to `probe_passes` passes; it ends early once its realised net (tokens x the active arm's
//   ms per token - pass walls) is below -probe_stop active passes; at the end it replaces the active arm only when its
//   rate beats the active rate by `switch_in` (hysteresis); an inconclusive probe (rate within probe_band below that bar)
//   of an arm that wins ties (below) runs on up to probe_passes_max passes before it decides (6 passes of text carry +-15 % noise, more than the few %
//   between two good drafters; measured code workload: a 6-pass block probe at 0.94x the bundled rate, 1.03x over the run);
// - a measured arm is probed again every `probe_every` passes (doubled after each losing probe, up to `probe_max`)
//   while the probe ledger (sum of the probes' realised losses) stays <= probe_loss x the decode's wall;
//   the optional cold interval caps the wait after an incomplete probe or after replacing a lightly measured arm;
// - regime change: when the active rate falls below `drop` x another arm's last measured rate, that arm is probed now;
// - probe_min_tokens (per arm): probe it only while the active arm emits at least this many tokens per pass. A block
//   drafter whose forward costs ~B chain steps can only pay where ~B drafts are accepted; the adapter declares it;
// - probe_max_tokens (per arm): probe it only while the active arm emits at most this many tokens per pass (the mirror
//   gate: a bundled head, cheap per draft, can only pay where the active block drafter's deep drafts are rejected; a
//   block arm that leads at depth is not interrupted by probes of an arm that cannot win there); default: no ceiling;
// - wins_ties (per arm): at the end of an inconclusive episode (rate within probe_band of the bar after probe_passes_max)
//   the probed arm takes over when it declares wins_ties and its rate is at least (1 - tie_band) x the active rate (a
//   genuine tie; an arm measured a few % slower never takes over by the tie rule): the adapter states, from device
//   receipts, that wherever its gate opens this arm wins by a margin the probe cannot resolve (default false: the
//   incumbent keeps a tie);
// - available (per arm, optional): whether the arm can draft a pass at (context, rows) (a drafter with a context limit).
//   An unavailable arm is neither run nor probed; when the active one becomes unavailable the first available arm in
//   preference order takes over (a fallback, counted apart from switches);
// - fast exit (every engine): `exit_after` own passes in a row of at most one token (every draft rejected, or nothing
//   drafted) end a probe of any arm at once (as lost), and send an active arm other than the base arm (set_base, default
//   arm 0; the cheap fallback) back to the base when it is losing: its rate below the base arm's measured rate, or, the
//   base not measured yet, under exit_tokens per pass on average. Its probe interval doubles (counted in exits()). A
//   losing drafter costs at most exit_after passes instead of a whole episode or decay window; 0 disables;
// - retirement (every engine, distinct from the fast exit): an arm other than the base arm is retired for the rest of the
//   request after `retire_after` fast exits, when its `expired(context)` predicate (on_retire) says it can never draft
//   again (e.g. past a drafter's ring positions), or by retire(). A retired arm is never run or probed again; its
//   `retired` callback fires once (the engine stops feeding that drafter: taps, observers, rings).

#include "strix/spec/cost/miss_budget_controller.hpp"
#include "strix/spec/block/block_drafter.hpp"
#include "strix/spec/selector/chain_arm.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strix::spec {

// Per stream, remember actual decisions to verify only the anchor after a priced offer.
// A deferred offer does not count as a new decision. A bought draft ends the streak.
class PlainDraftSkip {
public:
    void observe(bool plain) noexcept {
        streak_ = plain ? std::min(streak_ + 1U, 3U) : 0U;
        remaining_ = streak_;
    }
    [[nodiscard]] bool defer() noexcept {
        if (remaining_ == 0U) return false;
        --remaining_;
        return true;
    }

private:
    std::uint32_t streak_ = 0;
    std::uint32_t remaining_ = 0;
};

// Compare admissible prefixes in increasing depth. At equal rates the incumbent
// wins, so callers can retain the shallowest total and their lane tie order.
struct PricedDepth {
    std::size_t depth = 0;
    double tokens = 0.0;
    double ms = 0.0;

    void consider(std::size_t candidate, double expected, double price) noexcept {
        if (ms == 0.0 || expected * ms > tokens * price)
            *this = {candidate, expected, price};
    }
};

struct ArmSelectorConfig {
    double decay = 0.94;             // per own pass: tokens / ms / passes of an arm (memory ~16 passes)
    double switch_in = 1.01;         // a probed arm takes over only when its rate beats the active one by this factor
    std::uint32_t first_probe = 8;   // decode passes before the first probe of an unmeasured arm
    std::uint32_t probe_every = 48;  // passes since an arm last ran before it is probed again
    std::uint32_t probe_max = 768;   // ceiling of the doubled interval
    std::uint32_t probe_passes = 6;  // probe episode length before its first decision
    std::uint32_t probe_passes_max = 18;  // an inconclusive episode (rate within probe_band of the bar) runs on to this
    double probe_band = 0.10;
    double tie_band = 0.02;          // a wins_ties arm takes an inconclusive episode only at >= (1 - tie_band) x the active rate
    double probe_stop = 1.5;         // early end: realised net loss above this many active passes
    double probe_loss = 0.01;        // periodic probes wait while the probe ledger > probe_loss x decode wall
    double drop = 0.80;              // active rate < drop x an arm's last rate: probe that arm now
    std::uint32_t retire_after = 2;  // fast exits of one arm before it is retired for the request (0: never)
    std::uint32_t exit_after = 3;
    double exit_tokens = 1.5;        // fast exit of the active arm while the base is unmeasured: below this many tokens a pass    // fast exit: consecutive own passes of <= 1 token that send a non-base arm back to arm 0
    std::function<double()> clock_ms;  // wall clock in ms (default steady_clock); tests inject a virtual clock
    bool quiesce_retired = false;    // stop forwarding committed text to permanently retired drafters
    // Discard an arm's first measurements when estimating its warm rate. They still
    // count as work and debit the probe budget. 0 preserves the recorded policy.
    std::uint32_t warmup_passes = 0;
    // A probe episode measures the probed arm drafting (Arbiter::set_probe on its drafter for the episode): its arbiter
    // does not answer serial while a drafting window is legal, so a cold or barred arbiter cannot turn the episode into
    // plain passes (the plain rate is the same for every arm) that also count as dry passes toward exit / retirement.
    // false preserves the recorded policy (the model TOML's [drafter.policy] probe_drafts row turns it on).
    bool probe_drafts = false;
    // Before ejecting a cold arm or stopping a probe on a streak, require this many warm observations.
    std::uint32_t min_arm_passes = 0;
    // A base arm producing only anchor rows for this many passes rechecks the drafter on this cadence.
    // The usual wall ledger and exponential backoff still apply while the base is producing proposals.
    std::uint32_t reprobe_plain_every = 0;
    // When nonzero, revisit a demoted arm with at most this many warm observations, or a challenger whose
    // probe ended before probe_passes. These rechecks spend the ordinary wall ledger.
    std::uint32_t cold_reprobe_every = 0;
    // Before probing an arm with a declared minimum-token gate, check what its seeded model windows can earn.
    bool price_model_probes = false;
    // For timed synchronous block passes, charge idle-arm follow to the arm
    // that ran the pass. Callers with an explicit duration own their boundary.
    bool price_follower_wall = false;
    // Frozen-price singleton policy. A challenger is sampled at its best
    // depth after this many committed tokens without an offer.
    std::uint32_t steady_probe_tokens = 0;
    bool steady_probe_regret = false;  // frozen singleton prices debit expected time lost to the incumbent
    bool steady_plain_floor = false;  // settle paid work against the same number of plain tokens
    // Floor allowance in plain tokens: the balance may fall this far below
    // zero before the floor closes (0 = the first deficit closes it). A
    // one-way close at the first deficit kept a whole request plain after
    // one low-acceptance opening.
    double steady_plain_floor_allowance_tokens = 16.0;
    // A closed floor reopens after this many plain tokens (0 = never) with
    // the allowance plus recheck_share plain tokens of credit per token waited.
    std::uint32_t steady_plain_floor_recheck_tokens = 64U;
    static constexpr double steady_plain_floor_recheck_share = 1.0 / 16.0;
};

[[nodiscard]] bool continuous_draft_probes_enabled();
void bind_served_chain_arm_pricing(ArmSelectorConfig&, bool admitted, bool probe_drafts);

struct ArmStats {
    std::string name;
    std::uint64_t passes = 0, tokens = 0, probes = 0, probe_passes = 0, wins = 0;
    double ms = 0.0;  // wall of this arm's passes
};

// A resolved configuration owns its prices. The stage times can overlap;
// width and arm choices are priced on the complete wall per emitted token.
struct ResidentArmRegime {
    std::uint64_t numeric_identity = 0, draft_identity = 0, sampler_identity = 0;
    std::uint32_t context_band = 0, occupancy = 1;
    bool captured = false, cold = false;
    bool operator==(const ResidentArmRegime&) const = default;
};

struct ResidentArmStages {
    double draft = 0.0, taps = 0.0, descriptor = 0.0, verify = 0.0, sampler = 0.0, commit = 0.0, copy = 0.0, wait = 0.0;
};

struct ResidentArmWindow {
    std::uint32_t width = 0;
    std::uint32_t proposed = 0, accepted = 0;
    double wall_ms = 0.0;
    ResidentArmStages stages;
};

struct ResidentArmWindowStats {
    std::uint64_t passes = 0, tokens = 0, proposed = 0, accepted = 0;
    std::array<std::uint64_t, 7> rejects{};
    double wall_ms = 0.0;
    ResidentArmStages stages;
};

class ArmSelector {
public:
    static constexpr std::size_t kNone = ~std::size_t{0};
    explicit ArmSelector(ArmSelectorConfig config = {});
    // Arms in preference order (arm 0 starts); not owned. Returns the arm index.
    using Available = std::function<bool(std::uint64_t context, std::uint32_t rows)>;
    // Adapters that publish committed rows to every arm themselves use the same scheduling policy.
    // Call begin_pass/end_pass for their verified windows. BlockSpeculator requires a BlockDrafter per arm.
    std::size_t add(std::string name, double probe_min_tokens = 0.0, Available available = {},
                    bool wins_ties = false, double probe_max_tokens = std::numeric_limits<double>::infinity());
    std::size_t add(BlockDrafter& arm, std::string name, double probe_min_tokens = 0.0, Available available = {},
                    bool wins_ties = false,
                    double probe_max_tokens = std::numeric_limits<double>::infinity());
    void set_row_rule(const RowRule& rule);
    // Offers are in registration order. A bound pair picks the model drafter (block or sidecar) at every committed
    // frontier; the other arms (lookup, plain) keep the measured policy with its probes and exits
    // (STRIX_SPEC_ADAPTIVE_DRAFT_MEASURED=0: the bound pair takes every pass, the incumbent policy).
    void bind_context_drafters(const AdaptiveDraftPolicy&, std::span<const ChainArm> offers);
    // Retirement hooks of an arm (index != 0): `retired` fires once when it is retired; `expired(context)` true = it can
    // never draft again in this request (retired at the next pass).
    using Retired = std::function<void()>;
    using Expired = std::function<bool(std::uint64_t context)>;
    void on_retire(std::size_t arm, Retired retired, Expired expired = {});
    void retire(std::size_t arm);  // permanent for this selector (request); the base arm cannot be retired
    // The base arm (default 0): the cheap fallback that fast exits hand back to and that is never retired. It may differ
    // from arm 0 (the arm that starts), e.g. a block drafter that starts with a lookup base.
    void set_base(std::size_t arm);
    [[nodiscard]] std::size_t base() const { return base_; }
    [[nodiscard]] bool retired(std::size_t arm) const { return arms_.at(arm).retired; }
    [[nodiscard]] std::uint64_t retirements() const { return retirements_; }
    // Stream tokens committed outside the passes (prompt, anchor): every arm.
    void commit(std::span<const std::uint32_t> tokens);
    // The arm that drafts the next pass at `context` committed positions with up to `rows` verify rows (may open a probe
    // episode). Arm 0 must stay available (it is the fallback when no arm reports room).
    [[nodiscard]] std::size_t begin_pass(std::uint64_t context = 0, std::uint32_t rows = ~0U);
    struct SteadyPass {
        std::size_t arm;
        BlockDrafter::Plan plan;
    };
    [[nodiscard]] std::optional<SteadyPass> begin_steady_pass(const StepParams& params);
    // After the pass of `arm`: emitted = accepted drafts + next token, pass_ms = its whole wall (draft, verify, commit);
    // a positive modeled_ms prices the selector while pass_ms still feeds telemetry.
    // path = the accepted tree path (empty: linear). The other arms follow the stream.
    void end_pass(std::size_t arm, std::span<const std::uint32_t> emitted, double pass_ms,
                  std::span<const std::uint32_t> path = {}, bool proposed = true, double modeled_ms = 0.0);
    // Externally scheduled arms have no drafter to follow the stream.
    // For a compute-only estimate add the exposed file service once.
    // Measured end_pass_count walls already include synchronous waits.
    void end_compute_pass(std::size_t arm, std::size_t emitted, double compute_ms, MissSample io) {
        end_pass_count(arm, emitted, std::max(0.0, compute_ms) + io.cost_ms());
    }
    void end_pass_count(std::size_t arm, std::size_t emitted, double pass_ms);
    void end_timed_pass(std::size_t arm, std::span<const std::uint32_t> emitted, double started_ms,
                        std::span<const std::uint32_t> path, bool proposed, double modeled_ms = 0.0);
    void end_resident_pass(std::size_t arm, const ResidentArmRegime&, const ResidentArmWindow&,
                           std::span<const std::uint32_t> emitted);
    [[nodiscard]] const ResidentArmWindowStats* resident_window_stats(
        std::size_t arm, const ResidentArmRegime&, std::uint32_t width) const noexcept;
    [[nodiscard]] std::uint32_t best_resident_width(
        std::size_t arm, const ResidentArmRegime&, std::uint32_t room) const noexcept;
    [[nodiscard]] BlockDrafter& drafter(std::size_t arm) const;
    [[nodiscard]] std::size_t size() const { return arms_.size(); }
    [[nodiscard]] std::size_t active() const { return active_; }
    [[nodiscard]] std::size_t probing() const { return probing_; }
    [[nodiscard]] double now_ms() const;
    [[nodiscard]] const ArmStats& stats(std::size_t arm) const { return arms_.at(arm).stats; }
    // Decayed rate of an arm (tokens per measured or modeled ms; 0 = no sample).
    [[nodiscard]] double rate(std::size_t arm) const;
    [[nodiscard]] std::uint64_t switches() const { return switches_; }
    [[nodiscard]] std::uint64_t fallbacks() const { return fallbacks_; }
    [[nodiscard]] std::uint64_t exits() const { return exits_; }  // fast exits (probe or active arm back to arm 0)
    // The steady selector charges frozen expected regret. Other selectors book realized probe losses.
    [[nodiscard]] double probe_ledger_ms() const { return ledger_; }
    [[nodiscard]] bool plain_floor_reached() const { return steady_plain_floor_reached_; }
    // A closed floor holds at this committed context until its recheck.
    [[nodiscard]] bool plain_floor_holds(std::uint64_t context) const {
        return steady_plain_floor_reached_ && (cfg_.steady_plain_floor_recheck_tokens == 0U ||
            context < steady_plain_floor_context_ + cfg_.steady_plain_floor_recheck_tokens);
    }
    [[nodiscard]] double plain_savings_ms() const { return steady_plain_savings_ms_; }
    [[nodiscard]] const ArmSelectorConfig& config() const { return cfg_; }

private:
    struct Arm {
        struct Prices {
            ResidentArmRegime regime;
            std::array<ResidentArmWindowStats, 4> widths{};
        };
        BlockDrafter* drafter = nullptr;
        double min_tokens = 0.0;
        double max_tokens = std::numeric_limits<double>::infinity();
        Available available;
        bool wins_ties = false;
        double tok = 0.0, ms = 0.0, n = 0.0;  // decayed sums of own passes
        std::uint64_t last = 0;               // decode pass index of its last pass or cold demotion
        std::uint32_t interval = 0;
        std::uint32_t dry = 0;                // consecutive own passes that emitted <= 1 token
        std::uint32_t plain = 0;  // consecutive known anchor-only passes
        std::uint32_t exits = 0;              // fast exits of this arm
        bool cold_backoff = false;
        bool retired = false;
        std::optional<std::uint64_t> last_offer;
        std::uint32_t empty_retry_tokens = 0;
        Retired on_retired;
        Expired expired;
        ArmStats stats;
        std::vector<Prices> prices;
    };
    void start_probe(std::size_t arm);
    bool schedule_cold_reprobe(Arm& arm, bool incomplete);
    void back_off(Arm& arm, bool incomplete);
    void set_probing(std::size_t arm);  // probing_ = arm (kNone: no episode), with ArmSelectorConfig::probe_drafts
    void validate_pass(std::size_t arm) const;
    void follow_pass(std::size_t arm, std::span<const std::uint32_t> emitted, std::span<const std::uint32_t> path);
    void account_pass(std::size_t arm, std::size_t emitted, double wall_ms, bool proposed, double modeled_ms);
    void expire_arms(std::uint64_t context);
    [[nodiscard]] bool available(std::size_t arm, std::uint64_t context, std::uint32_t rows) const;
    // Context drafters: the model drafter the bound pair picks at this frontier (kNone: no pair or no room), whether an
    // arm is the pair's other drafter, and the arm a losing pass hands back to (the base, or the picked drafter in place
    // of an excluded base).
    [[nodiscard]] bool context_forced() const noexcept { return context_draft_.enabled() && !context_measured_; }
    [[nodiscard]] std::size_t context_arm(std::uint64_t context, std::uint32_t rows) const;
    [[nodiscard]] bool context_excluded(std::size_t arm, std::uint64_t context, std::uint32_t rows) const;
    [[nodiscard]] std::size_t handback_arm(std::uint64_t context, std::uint32_t rows) const;
    void take_context_arm(std::uint64_t context, std::uint32_t rows);
    ArmSelectorConfig cfg_;
    AdaptiveDraftPolicy context_draft_;
    std::size_t context_block_ = kNone, context_sidecar_ = kNone;
    bool context_measured_ = true;
    std::uint64_t pass_context_ = 0;
    std::uint32_t pass_rows_ = ~0U;
    std::vector<Arm> arms_;
    std::size_t active_ = 0, probing_ = kNone, base_ = 0;
    std::uint64_t pass_ = 0, switches_ = 0, fallbacks_ = 0, exits_ = 0, retirements_ = 0;
    std::uint32_t ep_n_ = 0;
    double ep_net_ = 0.0, run_ms_ = 0.0, ledger_ = 0.0;
    std::vector<BlockDrafter::Plan> steady_plans_;
    std::optional<std::uint64_t> steady_start_;
    std::uint64_t steady_context_ = 0;
    std::optional<Decision> steady_offer_;
    double steady_probe_credit_ms_ = 0.0, steady_incumbent_ms_per_token_ = 0.0;
    double steady_plain_savings_ms_ = 0.0;
    bool steady_plain_floor_reached_ = false;
    std::uint64_t steady_plain_floor_context_ = 0;
    void close_plain_floor(std::uint64_t context) {
        steady_plain_floor_reached_ = true;
        steady_plain_floor_context_ = context;
    }
};

// Adapter for a verifier that owns all three proposal sources and publishes
// committed rows itself. Only call begin on rounds where all arms have room.
class GreedyArmSelector {
public:
    enum Arm : std::size_t { mtp, block, plain };
    enum class Pricing { measured, deterministic };
    using Costs = std::array<double, 3>;
    static constexpr Costs default_costs{2.0, 3.0, 1.0};
    explicit GreedyArmSelector(Pricing pricing, Costs costs = default_costs)
        : pricing_(pricing), costs_(costs), selector_(policy()) {
        selector_.add("mtp");
        selector_.add("block");
        selector_.add("plain");
        selector_.set_base(plain);
    }
    [[nodiscard]] Arm begin() {
        return static_cast<Arm>(selector_.begin_pass());
    }
    void finish(Arm arm, std::span<const std::uint32_t> emitted, double wall_ms,
                double marginal_cost = 0.0) {
        // Frozen relative work units: one target pass plus a short predictor
        // chain or a wider block pass. No device timings enter this prior.
        const double price = pricing_ == Pricing::deterministic ? costs_[arm] + marginal_cost : 0.0;
        selector_.end_pass(arm, emitted, std::max(wall_ms, 1e-9), {}, arm != plain, price);
    }
    [[nodiscard]] const ArmSelector& selector() const noexcept { return selector_; }

private:
    static ArmSelectorConfig policy() {
        ArmSelectorConfig c;
        c.decay = 0.65;
        c.switch_in = 1.06;
        c.first_probe = 3;
        c.probe_passes = c.probe_passes_max = 2;
        c.probe_every = 16;
        c.probe_max = 32;
        // Bound exploration by cadence alone. A loss ledger, retirement or
        // repeated immediate drop probes can starve the last registered arm.
        c.probe_loss = 1.0;
        c.drop = std::numeric_limits<double>::min();
        c.exit_after = c.retire_after = 0;
        return c;
    }
    Pricing pricing_;
    Costs costs_;
    ArmSelector selector_;
};

// "strix-speculation-selector/v1 arms N | NAME passes P tokens T probes Q ms M ...[ | active NAME]": the selector's
// receipt (passes / tokens / probes / wall per arm), printed alike by the command line and the served lane.
[[nodiscard]] std::string selector_receipt(const ArmSelector& selector);

}  // namespace strix::spec
