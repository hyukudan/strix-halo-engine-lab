#pragma once

// Greedy speculative decoding with the DSpark drafter, independent of how the target runs.
//
// The target is seen one committed row at a time: step(token) feeds the token at the next position
// and returns its greedy next token, and main_hidden() gives the drafter's input row of that step
// (main_hidden_row of the inputs of the drafter's three target layers). A draft window is verified
// row by row: the target is stepped with t, then with each draft only while the previous draft
// equalled the target's greedy token, so a rejected draft is never fed and the target needs no
// rollback. With a window runtime (rows t, d_1..d_k in one pass) the accepted prefix is the same
// (verify_greedy); this driver is the reference of the protocol and the on/off token test.
//
// Flags (window_policy_from_env):
//   STRIX_DS41_DSPARK=1                 speculative decoding with the drafter (off: target-only)
//   STRIX_DS41_DSPARK_WINDOW=fixed:N    verify the first N drafts (0..5, default 5)
//   STRIX_DS41_DSPARK_WINDOW=auto[:c0,..,c5]  choose_drafts on the confidence head with the window
//                                       costs c_k (time of a k + 1 row window plus the draft step)
//   STRIX_DS41_DSPARK_CHAIN2=0|1|2      chained 2-block windows (chain_policy_from_env; default 0 = off, the incumbent)

#include "strix/deepseek41/dspark/ds41_dspark.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_context.hpp"
#include "strix/spec/chain_window.hpp"
#include "strix/spec/marginal_miss_cutter.hpp"
#include "strix/spec/expert_window.hpp"
#include "strix/spec/hybrid_proposer.hpp"
#include <string_view>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <span>
#include <string>
#include <vector>

namespace strix::ds41::dspark {

class SpeculativeTarget {
public:
    virtual ~SpeculativeTarget() = default;
    virtual std::uint32_t step(std::uint32_t token) = 0;
    // The drafter's input row of the last step (main_width values).
    virtual void main_hidden(std::span<float> out) const = 0;
};

class Drafter {
public:
    virtual ~Drafter() = default;
    // Appends committed rows (main_hidden [rows][main_width]) at the next positions.
    virtual void append(std::span<const float> main_hidden, std::uint32_t rows) = 0;
    virtual Draft draft(std::uint32_t token) = 0;
    virtual Draft draft_prefix(std::uint32_t token, std::uint32_t) { return draft(token); }
    // Context tokens (prompt, committed tokens) for a restricted draft vocabulary; ignored by default.
    virtual void add_context(std::span<const std::uint32_t> ids) { (void)ids; }
    // Chained windows (STRIX_DS41_DSPARK_CHAIN2): enable_chain(context) returns whether this drafter can draft a second
    // block with that context (and prepares e.g. the block-1 tail capture); draft_next_block(token, context) is block 2
    // of the window whose block 1 was the last draft(): from `token` (block 1's last draft) at positions
    // next() + 5 .. next() + 9. Neither may change the appended (committed) context.
    virtual bool enable_chain(ChainContext context) { (void)context; return false; }
    virtual Draft draft_next_block(std::uint32_t token, ChainContext context) {
        (void)token;
        (void)context;
        throw std::logic_error("this DSpark drafter has no chained block");
    }
};

// The host reference drafter (ds41_dspark.hpp): bitwise the device drafter's tokens.
class HostDrafter final : public Drafter {
public:
    explicit HostDrafter(const Weights& weights, Vocab vocabulary = {}) : weights_(weights), vocabulary_(std::move(vocabulary)) {}
    void append(std::span<const float> main_hidden, std::uint32_t rows) override;
    Draft draft(std::uint32_t token) override;
    Draft draft_prefix(std::uint32_t token, std::uint32_t rows) override;
    void add_context(std::span<const std::uint32_t> ids) override;
    bool enable_chain(ChainContext context) override;
    Draft draft_next_block(std::uint32_t token, ChainContext context) override;
    [[nodiscard]] const State& state() const noexcept { return state_; }

private:
    const Weights& weights_;
    Vocab vocabulary_;
    State state_;
    bool capture_tail_ = false;  // ChainContext::tail: draft() keeps block 1's per-stage entries
    BlockTail tail_;
};

// Survival controller: P(d_i correct | d_1..d_{i-1} correct) per depth i, calibrated online from the
// confidence head (8 confidence bins per depth, Beta(1, 1)-smoothed hit counts, learned only from
// positions whose earlier drafts were all correct); the window maximizes E[tokens] / cost[k] with
// E = 1 + sum_{j <= k} prod_{i <= j} P_i. Every 16th window verifies all five drafts (exploration).
// It only chooses how many drafts the target verifies; the tokens stay the target's greedy tokens.
class SurvivalController {
public:
    static constexpr std::uint32_t bins = 8;
    explicit SurvivalController(std::array<float, block_size + 1U> cost) : cost_(cost) {}
    [[nodiscard]] std::uint32_t choose(const Draft& d);
    void observe(const Draft& d, std::uint32_t verified, std::uint32_t accepted);
    [[nodiscard]] float probability(std::uint32_t depth, float confidence) const;
    [[nodiscard]] static std::uint32_t bin(float confidence);
    // Cost of verifying k drafts (a k + 1 row window plus the draft step), e.g. measured online.
    void set_cost(std::uint32_t k, float cost) { cost_.at(k) = cost; }

private:
    std::array<float, block_size + 1U> cost_;
    std::array<std::array<std::uint32_t, bins>, block_size> seen_{}, hits_{};
    std::uint64_t windows_ = 0;
};

// Window controller (STRIX_DS41_DSPARK_WINDOW=controller): whether to draft at all and how many drafts the target
// verifies, from MEASURED costs and calibrated survival. Deterministic in its inputs, so both ranks reach the same
// decisions when they share the cost table (rank 0 measures, a packet carries it); it never changes tokens.
//  - Costs (seconds): verify[R] = mean time of an R-row window (R = 1 is a single step), draft = mean draft step,
//    extra = mean append + control per drafted window. An unmeasured R is interpolated between measured sizes, or
//    extrapolated from the two largest measured ones (with only R1 measured: +15 % of R1 per row).
//  - Survival: P(d_j ok | d_<j ok) per depth j and confidence bin; each of the 40 cells is shrunk towards the bin's
//    curve pooled over all depths (4 pseudo-observations), so sparse cells borrow evidence.
//  - choose(): k maximising E_k / (draft + verify[k + 1] + extra), E_k = 1 + sum_j prod_{i<=j} p_i (k = 0 included).
//  - draft_next(): drafts when the best window by the pooled depth rates (accumulated hits / seen) beats a single
//    step, 1 / verify[1]. One exploration scheme: the first windows sweep k = 5, 4, 3, 2, 1 once (every size gets a
//    measured cost); afterwards every 16th decision explores: a drafted window when single steps lead, else the
//    window size with the fewest cost samples.
// Explicit pair S2 prior, expert:GBps (decimal bandwidth per rank).
[[nodiscard]] spec::ExpertWindow expert_window(std::string_view mode);

class WindowController {
public:
    static constexpr std::uint32_t bins = 8, max_rows = block_size + 1U, explore_every = 16;
    static constexpr std::size_t context_bins = 5;
    static_assert(bins == 8 && block_size == 5 && max_rows + 1U == 7);
    using Costs = ControllerSnapshot::Costs;
    using Snapshot = ControllerSnapshot;
    [[nodiscard]] Snapshot export_state() const { return {costs_, seen_, hits_, decisions_, sweep_, explore_}; }
    void import_state(const Snapshot& s) {
        s.validate();
        costs_ = s.costs; seen_ = s.seen; hits_ = s.hits;
        decisions_ = s.decisions; sweep_ = s.sweep; explore_ = s.explore;
        context_bins_ = {};
        context_ = 0;
    }
    void set_expert_window(spec::ExpertWindow price) { expert_ = price; }
    [[nodiscard]] double expert_bytes_per_second() const { return expert_.bytes_per_second; }
    void set_costs(const Costs& costs) {
        costs_ = costs;
        context_bins_ = {};
    }
    [[nodiscard]] const Costs& costs() const noexcept { return costs_; }
    // Context-aware verify cost bins (matching strix::spec::context_bin: < 2K, 2K-8K, 8K-32K, 32K-128K, >= 128K).
    // Default context is 0 (bin 0, backed by costs_), preserving existing behavior when callers do not supply context.
    [[nodiscard]] static std::size_t context_bin(std::uint64_t positions);
    void set_context(std::uint64_t positions) noexcept { context_ = positions; }
    [[nodiscard]] std::uint64_t context() const noexcept { return context_; }
    void observe_verify(unsigned rows, double seconds, bool captured = false,
                        std::uint64_t context = ~std::uint64_t{0});
    [[nodiscard]] spec::HybridArbiter::Prices hybrid_prices(const Draft& draft, unsigned depth) const;
    void observe_native_io(std::span<const double> hits, std::uint64_t bytes, std::uint64_t promoted,
                           std::uint64_t wait_ns);
    void set_native_io(std::span<const double> hit_rates, double nvme_gbps);
    [[nodiscard]] unsigned incremental_limit(const spec::IncrementalStop&, unsigned limit) const;
    [[nodiscard]] bool draft_next();
    [[nodiscard]] std::uint32_t choose(const Draft& d, unsigned limit = block_size);
    void observe(const Draft& d, std::uint32_t verified, std::uint32_t accepted);
    // Keep an admitted neural prefix only if it pays for the launch against a single target step.
    [[nodiscard]] std::uint32_t hybrid_depth(const Draft& draft, std::uint32_t limit) const;
    [[nodiscard]] std::uint32_t safe_drafts(const Draft& draft, std::uint32_t drafts,
                                            double verify_seconds, double wait_per_row) const;
    [[nodiscard]] double verify_cost(std::uint32_t rows) const;
    [[nodiscard]] double verify_cost(std::uint32_t rows, std::uint64_t context) const;
    [[nodiscard]] std::uint32_t verify_samples(std::uint32_t rows, std::uint64_t context) const;
    [[nodiscard]] double probability(std::uint32_t depth, float confidence) const;
    [[nodiscard]] double pooled(std::uint32_t depth) const;
    [[nodiscard]] double window_rate(std::uint32_t drafts, const std::array<double, block_size>& p) const;
    // Survival table: hit / seen counts per depth and confidence bin. A stored table (read_survival_table) warm-starts
    // a run or a chat (no cold Beta(1, 1) cells at the start of every chat); the counts a run adds take over
    // as they grow. The sweep and the cost samples are untouched. Only window sizes depend on it, never tokens.
    struct Table {
        std::array<std::array<std::uint32_t, bins>, block_size> seen{}, hits{};
    };
    [[nodiscard]] Table table() const;
    void set_table(const Table& table);
    // Seeded start (measured: the sweep and the exploration windows of a cold controller cost more than they
    // learn when the costs are known): skip_sweep() drops the initial R6..R2 sweep, set_explore_every(n) explores every
    // n-th decision (0 = never; default explore_every). Window sizes only, never tokens.
    void skip_sweep() noexcept { sweep_ = block_size; }
    void set_explore_every(std::uint32_t n) noexcept { explore_every_ = n; }

private:
    struct VerifyBin {
        std::array<float, max_rows + 1U> verify{};
        std::array<std::uint32_t, max_rows + 1U> samples{};
    };
    [[nodiscard]] double fitted_verify_cost(std::uint32_t rows) const;
    [[nodiscard]] double fitted_verify_cost(std::uint32_t rows, std::uint64_t context) const;
    spec::ExpertWindow expert_;
    Costs costs_;
    std::array<VerifyBin, context_bins - 1U> context_bins_{};  // bins 1..context_bins-1; bin 0 lives in costs_
    std::uint64_t context_ = 0;
    std::array<std::array<std::uint32_t, bins>, block_size> seen_{}, hits_{};
    std::uint64_t decisions_ = 0;
    std::uint32_t sweep_ = 0;
    std::uint32_t explore_every_ = explore_every;
    bool explore_ = false;
};

// Batch window controller (DSpark inside BatchForward, N > 1): one plan per step for every decoding request of the
// step, in two stages, from MEASURED costs. Deterministic in its inputs; it never changes tokens.
//  - Step cost model (seconds): plain[n] = a step of n requests with one row each (measured: the BatchForward step
//    of n segments), every extra window row adds `row`, every request that drafts adds `draft` (one drafter call per
//    request), and a step with drafts adds `extra` per request (append of its rows to its drafting context, commit).
//    Rows of prompts read in the same step are outside the plan (they do not depend on it).
//  - Stage 1, before drafting (no confidences yet): which requests draft, from each request's own survival per depth
//    (its verified windows, shrunk towards the rates pooled over every request with 8 pseudo-observations). The
//    choice maximises the step's expected tokens per second under the row budget; the all-plain plan is included.
//  - Stage 2, after drafting (the drafter calls are paid): each drafted request's rows (1..6) from its drafts'
//    confidences (P(d_j ok | d_<j ok) per depth x confidence bin pooled over requests, shrunk as in
//    WindowController), under the same row budget.
//  - Exploration: every 16th plan drafts one request that has room (round-robin; stage 2 still decides its rows), so
//    drafting costs and survival keep being measured while plain steps lead.
//  The search over row vectors is exhaustive up to 4 requests, else a local search (+1 / -1 / move one row) from
//  every uniform start; both include the all-plain plan.
class BatchWindowController {
public:
    static constexpr std::uint32_t max_requests = 8, max_window = block_size + 1U, explore_every = 16;
    struct Costs {
        std::array<float, max_requests + 1U> plain{};  // [n], 0 = not measured
        float row = 0.0F, draft = 0.0F, extra = 0.0F;  // row / draft 0 = not measured (defaults: see step_cost)
        // drafters running in parallel (the two ranks): n drafting requests cost ceil(n / drafters) drafts plus
        // `round` (the exchanges of a split draft round)
        std::uint32_t drafters = 1;
        float round = 0.0F;
        // one drafting request drafted by both ranks together (its exchanges included), instead of draft + round; 0 = none
        float coop = 0.0F;
    };
    explicit BatchWindowController(std::uint32_t slots);
    void set_expert_window(spec::ExpertWindow price) { expert_ = price; }
    void set_costs(const Costs& costs) { costs_ = costs; }
    [[nodiscard]] const Costs& costs() const noexcept { return costs_; }
    // A new request in `slot`: its own survival history is forgotten.
    void reset(std::uint32_t slot);
    // Stage 1: for the decoding requests `slots` (at most limit[i] rows each, >= 1) and `budget` rows in total
    // (>= slots.size()), which ones draft.
    [[nodiscard]] std::vector<bool> plan_drafts(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> limit, std::uint32_t budget);
    // Stage 2: rows per request (1 = its token only) given which ones drafted and their drafts (others ignored).
    [[nodiscard]] std::vector<std::uint32_t> choose_rows(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> limit,
                                                         std::uint32_t budget, const std::vector<bool>& drafted, std::span<const Draft> drafts) const;
    // After the step: a drafted request verified `verified` drafts and accepted `accepted` of them.
    void observe(std::uint32_t slot, const Draft& d, std::uint32_t verified, std::uint32_t accepted);
    // Modelled step time of a plan (rows per request; `drafting` requests called the drafter).
    [[nodiscard]] double step_cost(std::span<const std::uint32_t> rows, std::uint32_t drafting) const;
    [[nodiscard]] double plain_cost(std::uint32_t n) const;
    [[nodiscard]] double probability(std::uint32_t depth, float confidence) const;
    [[nodiscard]] double slot_survival(std::uint32_t slot, std::uint32_t depth) const;
    using BinTable = std::array<std::array<std::uint32_t, WindowController::bins>, block_size>;
    // A measured prior for the pooled depth x confidence table (pseudo-observations added to seen / hits): with true
    // row prices stage 2 rarely verifies low-confidence drafts, so their cells would stay at the unseen default and
    // never be learned (the exploration trap; design notes).
    void seed(const BinTable& seen, const BinTable& hits);
    // Stage 2 with the request's own evidence: P(depth) = (its hits + w * pooled) / (its verified + w); 0 = off.
    void set_request_weight(double w) noexcept { request_weight_ = w; }
    void seed_serving_prior();

private:
    // the best rows per request for expected tokens expected[i][R - 1] under the budget; the step pays `drafting`
    // drafter calls (drafting < 0: one per request with more than one row)
    [[nodiscard]] std::vector<std::uint32_t> search(const std::vector<std::vector<double>>& expected, std::span<const std::uint32_t> limit,
                                                    std::uint32_t budget, int drafting) const;
    spec::ExpertWindow expert_;
    Costs costs_;
    std::array<std::array<std::uint32_t, WindowController::bins>, block_size> seen_{}, hits_{};  // pooled, by confidence
    std::vector<std::array<std::uint32_t, block_size>> slot_seen_, slot_hits_;
    std::uint64_t plans_ = 0;
    double request_weight_ = 0.0;
};

// Survival tables as text: the line "ds41-dspark-survival-v1 bins 8", then one line per depth j = 1..5:
// "d<j>" followed by the 8 seen counts and the 8 hit counts (decimal). read: with cap > 0 each depth's counts are scaled
// down (rounded to nearest) so that its seen counts sum to at most cap, hits <= seen kept. Throws on a malformed file.
[[nodiscard]] WindowController::Table read_survival_table(const std::string& path, std::uint32_t cap = 0);
// The default warm-start table built into the binary: the node DSpark probe prior,
// scaled to `cap` observations per depth like read_survival_table.
[[nodiscard]] WindowController::Table builtin_survival_table(std::uint32_t cap = 64);
void write_survival_table(const std::string& path, const WindowController::Table& table);

struct WindowPolicy {
    bool automatic = false;
    std::uint32_t drafts = block_size;                  // fixed window
    std::array<float, block_size + 1U> cost{1.0F, 1.15F, 1.3F, 1.45F, 1.6F, 1.75F};
    std::shared_ptr<SurvivalController> survival;       // STRIX_DS41_DSPARK_WINDOW=survival[:c0,..,c5]
    std::shared_ptr<WindowController> controller;       // STRIX_DS41_DSPARK_WINDOW=controller
    spec::IncrementalStop incremental_stop{};
    bool hybrid_proposer = false;
    [[nodiscard]] std::uint32_t choose(const Draft& d) const;
    void observe(const Draft& d, std::uint32_t verified, std::uint32_t accepted) const;
};
[[nodiscard]] bool dspark_enabled_from_env();
[[nodiscard]] WindowPolicy window_policy_from_env();

// Chained 2-block windows (K <= 10 drafts, an 11-row verify), opt-in. Never changes tokens: every draft is verified
// greedily in the same target pass, rejected rows roll back, only committed rows are appended to the drafter.
//   STRIX_DS41_DSPARK_CHAIN2=0           off (default): no second block, bit for bit and cost for cost the incumbent
//   STRIX_DS41_DSPARK_CHAIN2=1           confidence-gated: when the window policy chose all 5 drafts of block 1 and
//                                        prod sigmoid(c_0..c_4) >= MIN_SURV, draft block 2 and choose k in [5, cap]
//                                        by choose_chain_drafts on the chain cost table
//   STRIX_DS41_DSPARK_CHAIN2=2           forced: block 2 on every drafted window, k = cap (acceptance calibration)
//   STRIX_DS41_DSPARK_CHAIN2_MIN_SURV=P  the gate's survival threshold, (0, 1], default 0.6
//   STRIX_DS41_DSPARK_CHAIN2_CTX=ring|tail  block 2's context (ds41_dspark.hpp ChainContext), default ring
//   STRIX_DS41_DSPARK_CHAIN2_COSTS=v1,..,v11[,draft]  verify ms of 1..11 row windows and the draft ms (default: the
//                                        prediction below); 0 = not measured (interpolated, or extrapolated with the
//                                        slope of the two largest measured sizes), v1 must be measured
//   cap = min(10, the verify route's max rows - 1, rows left).
struct ChainPolicy {
    spec::chain::Policy policy;
    ChainContext context = ChainContext::ring;
    std::uint32_t max_drafts = chain_drafts;
    // cost[k] (ms) = blocks_for(k) drafts + verify(k + 1 rows)
    std::array<float, chain_drafts + 1U> cost{};
    [[nodiscard]] bool on() const noexcept { return policy.mode != spec::chain::Mode::off; }
};
// The default cost curve (PREDICTION, not a receipt): verify R1 36.7 ms + 3.2 ms per row to R6 = 52.70 ms (the
// measured pair R6), then +1.5 ms per row to R11 (60.2 ms); one draft 10.4 ms (the measured cand draft).
[[nodiscard]] spec::chain::VerifyCurve default_chain_curve();
[[nodiscard]] std::array<float, chain_drafts + 1U> chain_costs(const spec::chain::VerifyCurve& curve);
[[nodiscard]] ChainPolicy chain_policy_from_env();

// Rows of the target's verify window a DSpark rank builds its forward for (DeviceForwardOptions::window_rows; 0 = the
// forward's default 8-row window, the incumbent layout byte for byte). A chained window needs chain_drafts + 1 = 11
// rows, an explicit bench / oracle size `widest` its own; anything above default_rows takes wide_rows (16, the widest
// window the forward admits). requested (--window-rows, 0 = automatic) names it instead and must cover the need.
inline constexpr std::uint32_t verify_default_rows = 8, verify_wide_rows = 16;
[[nodiscard]] constexpr std::uint32_t verify_window_rows(bool chaining, std::uint32_t widest, std::uint32_t requested) {
    const std::uint32_t need = std::max(chaining ? chain_drafts + 1U : 1U, widest);
    if (need > verify_wide_rows) throw std::invalid_argument("DSpark verify window: at most 16 rows");
    if (requested != 0U) {
        if (requested < verify_default_rows || requested > verify_wide_rows)
            throw std::invalid_argument("--window-rows 8..16 (0 = automatic)");
        if (requested < need) throw std::invalid_argument("--window-rows below the rows this run verifies (a chained window needs 11)");
        return requested == verify_default_rows ? 0U : requested;
    }
    return need > verify_default_rows ? verify_wide_rows : 0U;
}

struct SpeculativeStats {
    std::uint32_t windows = 0, verified = 0, accepted = 0, target_steps = 0;
    std::array<std::uint32_t, block_size> accepted_at_depth{}; // windows whose drafts 1..j+1 were all accepted
    std::array<std::uint32_t, block_size> verified_at_depth{}; // windows that verified at least j+1 drafts
    std::array<std::uint32_t, block_size> reached_at_depth{};  // windows that verified draft j+1 after j correct drafts
    double draft_seconds = 0.0, target_seconds = 0.0;
    // chained windows (STRIX_DS41_DSPARK_CHAIN2): windows with a second block, and per depth 1..10 of those windows
    std::uint32_t chain_windows = 0, chain_accepted = 0;
    std::array<std::uint32_t, chain_drafts> chain_reached{}, chain_hit{};
};

// Target-only greedy decoding: feeds the prompt, then `count` generated tokens are returned.
[[nodiscard]] std::vector<std::uint32_t> generate_greedy(SpeculativeTarget& target, std::span<const std::uint32_t> prompt,
                                                         std::uint32_t count);
// Speculative greedy decoding; returns the same tokens as generate_greedy. chain (optional, off when null or mode 0):
// chained 2-block windows of up to chain->max_drafts drafts.
[[nodiscard]] std::vector<std::uint32_t> generate_speculative(SpeculativeTarget& target, Drafter& drafter,
                                                              std::span<const std::uint32_t> prompt, std::uint32_t count,
                                                              const WindowPolicy& policy, SpeculativeStats* stats = nullptr,
                                                              const ChainPolicy* chain = nullptr);

} // namespace strix::ds41::dspark
