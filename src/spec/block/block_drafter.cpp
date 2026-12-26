#include "strix/spec/block/block_drafter.hpp"

#include "strix/env_flags.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/draft/draft_depth.hpp"
#include "strix/spec/draft/fixed_depth.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace strix::spec {

namespace {
constexpr std::uint32_t chain_steps_cap = 96;  // table size: copy prefix + extension steps

ArbiterConfig arbiter_config(const BlockConfig& c) {
    ArbiterConfig a = c.arbiter;
    if (c.fixed_costs) a.learn_costs = false;
    return a;
}
}

BlockDrafter::BlockDrafter(BlockConfig config, ChainDrafter* chain)
    : config_(std::move(config)), chain_(chain), arbiter_(arbiter_config(config_)),
      chain_ms_(chain_steps_cap + 1, 0.0), chain_w_(chain_steps_cap + 1, 0.0), warm_sum_(chain_steps_cap + 1, 0.0),
      wall_n_(chain_steps_cap + 1, 0U), step_ms_(config_.chain_seed_step_ms) {
    if (config_.max_block < 1 || config_.max_block > config_.arbiter.windows.back())
        throw std::invalid_argument("block drafter: max_block must be within the arbiter windows");
    if (config_.chain_max_k < 1 || config_.chain_max_k > ext_.size())
        throw std::invalid_argument("block drafter: chain_max_k in 1..16");
    if (!config_.fixed_chain_ms.empty() &&
        (!config_.fixed_costs || config_.fixed_chain_ms.size() < config_.chain_max_k ||
         std::ranges::any_of(config_.fixed_chain_ms, [](double ms) { return !std::isfinite(ms) || ms <= 0.0; })))
        throw std::invalid_argument("block drafter: fixed chain prices must cover all draft depths");
    auto& sam = config_.proposer.dual_sam;
    sam.mode = config_.force_lookup ? SamMode::off : resolve_sam_mode(sam.mode);
    if (sam.enabled()) {
        config_.copy = true;
        config_.hybrid = false;  // alternate whole windows, never feed a suffix prefix to a block drafter
        config_.siblings = false;
        config_.max_block = std::min(config_.max_block, sam.max_verify_rows);
        proposal_.tokens.reserve(kSamMaxDraft);
        if (sam.mode == SamMode::standalone) chain_ = nullptr;
    }
    if (config_.copy) proposer_.emplace(config_.proposer);
    if (!config_.clock_ms) config_.clock_ms = [] {
        using clock = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
    };
}

double BlockDrafter::now_ms() const { return config_.clock_ms(); }

void BlockDrafter::commit(std::span<const std::uint32_t> tokens, const SamPromptPtr& shared_prompt) {
    if (proposer_) proposer_->commit(tokens, shared_prompt);
    if (!config_.suffix_tail.enabled || tokens.empty()) return;
    if (!suffix_sam_) {
        const SamLimits limits{};
        SamPromptPtr prefix = shared_prompt;
        auto reused = sam_prefix_size(prefix, tokens, limits.prompt_states);
        if (!reused) {
            prefix = make_sam_prompt(tokens, limits.prompt_states);
            reused = tokens.size();
        }
        suffix_sam_.emplace(std::move(prefix), limits.generation_states);
        tokens = tokens.subspan(reused);
    }
    if (!tokens.empty()) suffix_sam_->commit(tokens);
}

void BlockDrafter::set_row_rule(const RowRule& rule) {
    if (sampled_ != rule.sampled()) {
        arbiter_.reset_observations();  // keeps the verify seed table: the observations are what the rule owns
        adaptive_acceptance_ = {};
        if (proposer_) proposer_->reset_confidence();
        ext_ = {};
        sib_q_ = {};
        gap_q_ = {};
        gain_pred_ = gain_real_ = 0.0;
        lin_wall_ = {};
        tree_wall_ = {};
        sur_ = {};
        stats_.restart_warm();  // persisted warm verify walls belong to one row rule (record_verify_costs reads them)
        // Chain walls: the observations (EWMA, slope, warm samples) restart with the rule; the seed table (the declared
        // prior walls) is not an observation, so it is replayed in its original order and prices the new rule exactly as
        // it priced the old one (the verify seeds above are kept the same way).
        std::fill(chain_w_.begin(), chain_w_.end(), 0.0);
        std::fill(chain_ms_.begin(), chain_ms_.end(), 0.0);
        std::fill(warm_sum_.begin(), warm_sum_.end(), 0.0);
        std::fill(wall_n_.begin(), wall_n_.end(), 0U);
        chain_seeded_ = false;
        step_learned_ = false;
        step_ms_ = config_.chain_seed_step_ms;
        run_tok_ = run_ms_ = 0.0;
        sampled_ = rule.sampled();
        for (const auto& [steps, ms] : chain_seed_log_) {
            fold_chain_ms(steps, ms);
            chain_seeded_ = true;
        }
    }
    if (chain_) chain_->set_row_rule(rule);
}

double BlockDrafter::chain_ms(std::uint32_t steps) const {
    steps = std::clamp<std::uint32_t>(steps, 1, chain_steps_cap);
    if (steps <= config_.fixed_chain_ms.size()) return config_.fixed_chain_ms[steps - 1U];
    const bool frozen_chain =
        config_.fixed_costs && (!config_.learn_chain_costs || config_.frozen_prices || !config_.fixed_chain_ms.empty());
    if (frozen_chain && !chain_seeded_)
        return config_.chain_seed_flush_ms + config_.chain_seed_step_ms * double(steps - 1);
    if (chain_w_[steps] > 0.0) return chain_ms_[steps];
    // Parallel block drafters have flush >> step (flat block cost + tiny per-slot chain cost); extrapolate additively
    // from the first measured depth rather than scaling proportionally like a serial MTP chain.
    const bool additive = step_learned_ || config_.chain_seed_flush_ms > config_.chain_seed_step_ms;
    for (std::uint32_t j = steps - 1; j >= 1; --j)
        if (chain_w_[j] > 0.0)
            return additive ? chain_ms_[j] + step_ms_ * double(steps - j) : chain_ms_[j] * double(steps) / double(j);
    for (std::uint32_t j = steps + 1; j <= chain_steps_cap; ++j)
        if (chain_w_[j] > 0.0)
            return additive ? std::max(step_ms_, chain_ms_[j] - step_ms_ * double(j - steps)) : chain_ms_[j] * double(steps) / double(j);
    return config_.chain_seed_flush_ms + step_ms_ * double(steps - 1);
}

void BlockDrafter::learn_chain_ms(std::uint32_t steps, double ms) {
    steps = std::clamp<std::uint32_t>(steps, 1, chain_steps_cap);
    if (!(ms > 0.0) || !std::isfinite(ms)) return;
    const bool warm = wall_n_[steps]++ > 0U;
    if (warm) warm_sum_[steps] += ms;
    const bool learn_chain = !config_.fixed_costs ||
        (config_.learn_chain_costs && !config_.frozen_prices && config_.fixed_chain_ms.empty());
    const bool skip_cold = arbiter_.config().regime_acceptance ||
                           ((config_.fixed_costs || config_.parallel_chain) && config_.learn_chain_costs);
    if (learn_chain && (warm || !skip_cold)) fold_chain_ms(steps, ms);
}

void BlockDrafter::seed_chain_ms(std::uint32_t steps, double ms) {
    steps = std::clamp<std::uint32_t>(steps, 1, chain_steps_cap);
    if (!(ms > 0.0) || !std::isfinite(ms)) return;
    fold_chain_ms(steps, ms);
    chain_seeded_ = true;
    chain_seed_log_.emplace_back(steps, ms);
}

BlockDrafter::ChainWall BlockDrafter::measured_chain_ms(std::uint32_t steps) const {
    if (steps < 1 || steps > chain_steps_cap || wall_n_[steps] < 2U) return {};
    return {warm_sum_[steps] / double(wall_n_[steps] - 1U), wall_n_[steps] - 1U};
}

void BlockDrafter::fold_chain_ms(std::uint32_t steps, double ms) {
    // marginal step cost from the nearest other measured depth
    for (std::uint32_t d = 1; d < chain_steps_cap; ++d) {
        const std::uint32_t lo = steps > d ? steps - d : 0, hi = steps + d;
        std::uint32_t o = 0;
        if (lo >= 1 && chain_w_[lo] > 0.0) o = lo;
        else if (hi <= chain_steps_cap && chain_w_[hi] > 0.0) o = hi;
        if (o) {
            const double s = (ms - chain_ms_[o]) / (double(steps) - double(o));
            if (s > 0.01 || arbiter_.config().regime_acceptance || config_.learn_chain_costs) {
                const double slope = std::max(s, 0.0);
                step_ms_ = step_learned_ ? 0.5 * step_ms_ + 0.5 * slope : slope;
                step_learned_ = true;
            }
            break;
        }
        if (lo < 1 && hi > chain_steps_cap) break;
    }
    auto& w = chain_w_[steps];
    chain_ms_[steps] = w > 0.0 ? (chain_ms_[steps] * w + ms) / (w + 1.0) : ms;
    w = std::min(w + 1.0, 8.0);
}

static bool stops_at(std::uint32_t token, std::optional<std::uint32_t> eos,
                     std::span<const std::uint32_t> stop_tokens) {
    return token == eos || std::ranges::find(stop_tokens, token) != stop_tokens.end();
}

BlockDrafter::Plan BlockDrafter::plan(const StepParams& params, bool price_draft_arm) {
    Plan plan;
    auto& b = plan.block;
    if (params.remaining == 0 || params.max_rows == 0) {
        b.decision = Decision{Source::serial, 0, 0, false, 0.0, 0.0, false};
        return plan;
    }
    const auto max_rows = config_.adaptive_draft.verify_rows(std::min(params.max_rows, config_.max_block),
                                                             params.live_lanes, adaptive_acceptance_);
    const bool sam = config_.proposer.dual_sam.enabled();
    const auto proposal_rows = sam ? std::min(max_rows, params.remaining) : config_.max_block;
    if (proposer_) proposer_->propose(proposal_, {}, proposal_rows ? proposal_rows - 1U : 0U);
    else proposal_.tokens.clear();
    StepInput in;
    in.lookup = config_.copy ? &proposal_ : nullptr;
    const bool suffix_first = sam && proposer_->sam_route() != SamRoute::model;
    const bool use_chain = !suffix_first && chain_ && config_.chain &&
        (config_.fixed_model_depth || price_draft_arm || !chain_->defer_draft());
    in.model_max_k = use_chain ? std::min(config_.chain_max_k, config_.max_block - 1) : 0;
    if (in.model_max_k > 0) {
        model_ms_.resize(in.model_max_k);
        for (std::uint32_t k = 1; k <= in.model_max_k; ++k) model_ms_[k - 1] = chain_ms(k);
        in.model_draft_ms = model_ms_;
    }
    in.remaining = params.remaining;
    in.max_rows = max_rows;
    in.context = params.context;
    in.force_lookup = config_.force_lookup || suffix_first;
    in.live_lanes = params.live_lanes;
    in.content = params.content;
    in.price_draft_arm = price_draft_arm;
    b.decision = arbiter_.decide(in);
    const auto fixed = config_.fixed_model_depth ? config_.fixed_model_depth : draft::forced_fixed_depth();
    if (fixed != 0U && use_chain) {
        // Priced fixed depth: decide() above already priced every model depth up to its widest window, K included.
        // Fixed-K round: the model drafts K rows every round (no arbiter depth, no lookup preference).
        const auto k = draft::fixed_depth_k(fixed, {.max_block = config_.max_block, .max_rows = max_rows,
            .remaining = params.remaining, .chain_max_k = config_.chain_max_k});
        const auto& windows = config_.arbiter.windows;
        // The verify window must fit the rows this lane holds; otherwise the arbiter's decision stands.
        if (const auto window = std::ranges::lower_bound(windows, k + 1U);
            k != 0U && window != windows.end() && *window <= max_rows)
            b.decision = Decision{Source::model, k, *window, *window > k + 1U, b.decision.expected_tokens,
                                  arbiter_.verify_ms(*window, params.context) + chain_ms(k), false};
    }
    const auto& d = b.decision;
    b.source = d.source;
    if (d.source == Source::serial || d.k == 0) {
        b.source = Source::serial;
        return plan;
    }
    if (d.source == Source::lookup) {
        b.copy = d.k;
        b.bucket = std::min(proposal_.bucket(), lookup_buckets - 1);
        if (sam) {
            b.drafts.swap(proposal_.tokens);
            b.drafts.resize(d.k);
            return plan;
        }
        b.drafts.assign(proposal_.tokens.begin(), proposal_.tokens.begin() + std::ptrdiff_t(d.k));
        // Hybrid: the copy proposal ended (or was truncated by the Arbiter) below the window;
        // extend it with the chain when that pays.
        const std::uint32_t n = d.k;
        const auto limit = draft_depth_for_lanes(config_.arbiter.max_draft_by_live, params.live_lanes,
                                                 params.remaining - 1U);
        const std::uint32_t by_block = config_.max_block - 1 > n ? config_.max_block - 1 - n : 0U;
        const std::uint32_t ext_cap = use_chain ? chain_->max_extension(n, config_.chain_max_k) : 0U;
        const std::uint32_t room = std::min({ext_cap, by_block, limit > n ? limit - n : 0U,
                                             max_rows - 1 > n ? max_rows - 1 - n : 0U});
        if (config_.hybrid && use_chain && room > 0) {
            double full = 1.0;
            for (std::uint32_t j = 1; j <= n; ++j) full *= arbiter_.survival(Source::lookup, b.bucket, j);
            const double base = d.expected_tokens / std::max(d.expected_ms, 1e-9);
            double best = base * config_.hybrid_switch_in, surv = 1.0, gain = 0.0;
            std::uint32_t pick = 0;
            const double v0 = arbiter_.verify_ms(n + 1, params.context);
            for (std::uint32_t m = 1; m <= room; ++m) {
                const auto& e = ext_[m - 1];
                const double s = arbiter_.survival(Source::model, 0, m);
                surv *= (e[0] + 2.0 * s) / (e[0] + e[1] + 2.0);
                gain += full * surv;
                const double ms = d.expected_ms + (arbiter_.verify_ms(n + m + 1, params.context) - v0) +
                                  chain_ms(config_.parallel_chain ? m : n + m);
                const double score = (d.expected_tokens + gain) / std::max(ms, 1e-9);
                if (score > best) {
                    best = score;
                    pick = m;
                }
            }
            plan.chain_depth = pick;
        }
    } else {
        plan.chain_depth = d.k;
        // Causal hybrid (copy prefix + model continuation): even when a short copy match cannot
        // beat a full-depth model block alone, placing the proven copy prefix in block[1..n] and
        // drafting m novel tokens after it can beat the pure-model block.
        const auto& lk = arbiter_.last_arms()[std::size_t(Source::lookup)];
        if (config_.hybrid && use_chain && !sam && fixed == 0U && !proposal_.tokens.empty() &&
            arbiter_.last_arm_scores()[std::size_t(Source::lookup)] > 0.0 && lk.k > 0U &&
            lk.k <= proposal_.tokens.size()) {
            const std::uint32_t n = lk.k;
            const auto limit = draft_depth_for_lanes(config_.arbiter.max_draft_by_live, params.live_lanes,
                                                     params.remaining - 1U);
            const std::uint32_t by_block = config_.max_block - 1U > n ? config_.max_block - 1U - n : 0U;
            const std::uint32_t ext_cap = chain_->max_extension(n, config_.chain_max_k);
            const std::uint32_t room = std::min({ext_cap, by_block, limit > n ? limit - n : 0U,
                                                 max_rows - 1U > n ? max_rows - 1U - n : 0U});
            if (room > 0U) {
                const std::uint32_t bucket = std::min(proposal_.bucket(), lookup_buckets - 1U);
                double copy_e = 1.0, full = 1.0;
                for (std::uint32_t j = 1U; j <= n; ++j) {
                    full *= arbiter_.survival(Source::lookup, bucket, j);
                    copy_e += full;
                }
                const double base = d.expected_tokens / std::max(d.expected_ms, 1e-9);
                double best = base * config_.hybrid_switch_in, surv = 1.0, gain = 0.0;
                std::uint32_t pick = 0U;
                for (std::uint32_t m = 1U; m <= room; ++m) {
                    const auto& e = ext_[m - 1U];
                    const double s = arbiter_.survival(Source::model, 0U, m);
                    surv *= (e[0] + 2.0 * s) / (e[0] + e[1] + 2.0);
                    gain += full * surv;
                    const double ms = arbiter_.verify_ms(n + m + 1U, params.context) +
                                      arbiter_.lookup_ms(n) + chain_ms(config_.parallel_chain ? m : n + m);
                    const double score = (copy_e + gain) / std::max(ms, 1e-9);
                    if (score > best) {
                        best = score;
                        pick = m;
                    }
                }
                if (pick > 0U) {
                    b.source = Source::lookup;
                    b.copy = n;
                    b.bucket = bucket;
                    b.drafts.assign(proposal_.tokens.begin(), proposal_.tokens.begin() + std::ptrdiff_t(n));
                    plan.chain_depth = pick;
                }
            }
        }
    }
    return plan;
}

ChainDrafter& BlockDrafter::prepare_chain(const Plan& plan, const StepParams& params) {
    if (!config_.fixed_model_depth) {
        const double serial = 1.0 / std::max(arbiter_.verify_ms(1U, params.context), 1e-9);
        ChainPrice price{chain_ms(plan.chain_depth), std::max(serial, run_ms_ > 0.0 ? run_tok_ / run_ms_ : 0.0)};
        for (std::uint32_t j = 1; j <= plan.block.copy; ++j)
            price.prefix_survival *= arbiter_.survival(Source::lookup, plan.block.bucket, j);
        chain_->price_verify(arbiter_, params.context, price);
    }
    return *chain_;
}

double BlockDrafter::modeled_pass_ms(const Block& block, std::uint64_t context) const {
    if (arbiter_.config().fixed_verify_ms.empty()) return 0.0;
    const auto verify = arbiter_.verify_ms(block.rows(), context);
    const auto extra = block.decision.expected_ms - arbiter_.verify_ms(block.decision.rows, context);
    return verify + std::max(0.0, extra);
}

Block BlockDrafter::complete(Plan&& plan, const StepParams& params, bool trim_stop) {
    auto& b = plan.block;
    if (plan.chain_depth != 0U) {
        b.draft_ms = plan.chain_wall_ms;
        learn_chain_ms(config_.parallel_chain ? plan.chain_depth : b.copy + plan.chain_depth, b.draft_ms);
        b.ext = static_cast<std::uint32_t>(std::min<std::size_t>(plan.chain_depth, plan.chain_ids.size()));
        b.drafts.insert(b.drafts.end(), plan.chain_ids.begin(), plan.chain_ids.begin() + b.ext);
        b.model_trimmed = config_.parallel_chain && b.ext < plan.chain_depth;
        if (b.drafts.empty()) b.source = Source::serial;
        else take_runner_ups(b, b.copy, b.ext);
    }
    // Post-chain O(1) incremental DualSam suffix-tail extension (skipped when pre-launched: trim_stop == false).
    // RowRule uses coupled target draws for all sampled rows, including deterministic copies.
    if (config_.suffix_tail.enabled && suffix_sam_ && trim_stop && b.ext != 0U && !b.drafts.empty()) {
        const auto lane_cap = 1U + draft_depth_for_lanes(
            config_.arbiter.max_draft_by_live, params.live_lanes,
            params.remaining > 0U ? params.remaining - 1U : 0U);
        const auto max_rows = std::min({params.max_rows, params.remaining, config_.max_block,
                                        config_.arbiter.windows.back(), kSamMaxDraft, lane_cap});
        if (b.drafts.size() + 1U < max_rows) {
            std::array<double, kSamMaxDraft + 1U> costs{};
            for (std::uint32_t r = 1U; r <= max_rows; ++r)
                costs[r] = b.draft_ms + arbiter_.verify_ms(r, params.context);
            double surv = 1.0, exp_tok = 1.0;
            for (std::uint32_t d = 1U; d <= b.drafts.size(); ++d) {
                surv *= std::clamp(survival(b, d), 0.0, 1.0);
                exp_tok += surv;
            }
            if (surv > 0.0) {
                SuffixTailPolicy policy{std::span<const double>(costs.data(), std::size_t{max_rows} + 1U)};
                policy.survival = surv;
                policy.expected = std::max(1.0, exp_tok);
                policy.prior = config_.suffix_tail.prior;
                policy.max_total_rows = max_rows;
                policy.min_match = config_.suffix_tail.min_match;
                policy.wide_match = config_.suffix_tail.wide_match;
                const auto added = append_suffix_tail(*suffix_sam_, b.drafts, policy);
                if (added != 0U) {
                    b.suffix_tail = added;
                    if (!b.alts.empty()) b.alts.resize(b.drafts.size(), kNoToken);
                    if (!b.alt_gap.empty()) b.alt_gap.resize(b.drafts.size(), -1.0f);
                }
            }
        }
    }
    // If this linear proposal reaches a stop token, the target either
    // diverges earlier or stops at that token. It needs the row that selects
    // the stop, but never the rows that consume it or follow it.
    if (trim_stop && params.tree_rows == 0 && (params.eos || !params.stop_tokens.empty())) {
        const auto stop = std::ranges::find_if(b.drafts, [&](auto token) {
            return stops_at(token, params.eos, params.stop_tokens);
        });
        const auto kept = static_cast<std::uint32_t>(stop - b.drafts.begin());
        if (stop != b.drafts.end()) {
            b.drafts.resize(kept);
            b.copy = std::min(b.copy, kept);
            b.ext = std::min(b.ext, kept - b.copy);
            b.suffix_tail = kept - b.copy - b.ext;
        }
    }
    if (b.source != Source::serial) place_siblings(b, params);
    return std::move(b);
}

Block BlockDrafter::next(const StepParams& params, const PrelaunchFn* launch) {
    return run(plan(params), params, launch);
}

Block BlockDrafter::run(Plan&& proposed, const StepParams& params, const PrelaunchFn* launch) {
    if (proposed.chain_depth != 0U) {
        const double t0 = now_ms();
        if (sampled_) chain_->set_first_position(params.context + 1U);
        const auto prefix = std::span<const std::uint32_t>(proposed.block.drafts);
        if (launch == nullptr || !chain_->draft_prelaunch(prefix, proposed.chain_depth, proposed.chain_ids, *launch))
            prepare_chain(proposed, params).draft(prefix, proposed.chain_depth, proposed.chain_ids);
        proposed.chain_wall_ms = now_ms() - t0;
    }
    return complete(std::move(proposed), params, launch == nullptr);
}

double BlockDrafter::survival(const Block& block, std::uint32_t depth) const {
    if (depth <= block.copy) return arbiter_.survival(Source::lookup, block.bucket, depth);
    const auto m = depth - block.copy;
    const double prior = arbiter_.survival(Source::model, 0, m);
    if (block.copy == 0U) return prior;
    const auto& e = ext_.at(m - 1U);
    return (e[0] + 2.0 * prior) / (e[0] + e[1] + 2.0);
}

void BlockDrafter::take_runner_ups(Block& b, std::uint32_t first, std::uint32_t n) const {
    if (!chain_ || n == 0) return;
    const auto ru = chain_->runner_ups();  // aligned with the chain's last `out` (n positions from drafts[first])
    if (ru.empty()) return;
    b.alts.resize(b.drafts.size(), kNoToken);
    for (std::uint32_t j = 0; j < n && j < ru.size() && first + j < b.drafts.size(); ++j)
        b.alts[first + j] = ru[j] != b.drafts[first + j] ? ru[j] : kNoToken;
    const auto gp = chain_->runner_up_gaps();  // aligned with ru when present
    if (gp.size() != ru.size()) return;
    b.alt_gap.resize(b.drafts.size(), -1.0f);
    for (std::uint32_t j = 0; j < n && j < gp.size() && first + j < b.drafts.size(); ++j)
        b.alt_gap[first + j] = b.alts[first + j] != kNoToken ? gp[j] : -1.0f;
}

// q at main depth `depth`: the per-depth Beta estimate, scaled by the lift of the drafter's logit-gap bucket (the bucket's
// hit rate over the hit rate of every gap-known trial, shrunk toward 1 by kappa pseudo-trials).
double BlockDrafter::sibling_q(std::uint32_t depth, float gap) const {
    const auto& p = config_.sibling_prior;
    double qd = p[0] / (p[0] + p[1]);
    if (depth >= 1 && depth <= sib_q_.size()) {
        const auto& h = sib_q_[depth - 1];
        qd = (h[0] + p[0]) / (h[0] + h[1] + p[0] + p[1]);
    }
    const int gb = sibling_gap_bucket(gap);
    if (gb < 0) return qd;
    double hits = 0.0, trials = 0.0;
    for (const auto& g : gap_q_) {
        hits += g[0];
        trials += g[0] + g[1];
    }
    if (!(hits > 0.0)) return qd;
    const double pbar = hits / trials, kap = config_.sibling_gap_kappa;
    const auto& h = gap_q_[std::size_t(gb)];
    const double lift = (h[0] + kap * pbar) / ((h[0] + h[1] + kap) * pbar);
    return std::min(1.0, qd * lift);
}

void BlockDrafter::learn_wall(WallBin& b, double ms, bool skip_first) {
    ++b.seen;
    if (skip_first && b.seen == 1) return;  // first window of a shape: one-off graph capture / first touch
    const double n = double(skip_first ? b.seen - 1 : b.seen);
    b.ms += (ms - b.ms) / std::min(n, 16.0);
}

// Monotone in rows over the measured bins: a window is never priced below a measured narrower one of the same kind (so a
// measured row-tile step prices every wider shape before it is tried; tree windows also never below the linear price).
double BlockDrafter::lin_price(std::uint32_t rows, std::uint64_t context) const {
    double floor = 0.0;
    for (std::uint32_t r = 1; r < rows && r < lin_wall_.size(); ++r)
        if (lin_wall_[r].seen >= 2) floor = std::max(floor, lin_wall_[r].ms);
    if (rows < lin_wall_.size() && lin_wall_[rows].seen >= 2) return std::max(floor, lin_wall_[rows].ms);
    return std::max(floor, arbiter_.verify_ms(rows, context));
}

double BlockDrafter::tree_price(std::uint32_t rows, std::uint64_t context) const {
    double floor = lin_price(rows, context);
    for (std::uint32_t r = 1; r < rows && r < tree_wall_.size(); ++r)
        if (tree_wall_[r].seen >= 2) floor = std::max(floor, tree_wall_[r].ms);
    if (rows < tree_wall_.size() && tree_wall_[rows].seen >= 2) return std::max(floor, tree_wall_[rows].ms);
    return std::max(floor, lin_price(rows, context) + std::max(0.0, sur_.ms));
}

// Cost rule (header comment): candidates by expected gain g_j = q_j R_{j-1} (1 - s_j), best first; the placed set is the
// prefix of m candidates that maximises the block's tokens per ms (E + G_m) / (T + P_m), P_m = tree_price(k + 1 + m) -
// lin_price(k + 1) (measured walls, so a per-window surcharge and step-shaped row costs are priced as they are), and only
// if it beats the linear block (m = 0) and buys its tokens no dearer than serial decode (an exploratory block below the
// serial rate must not buy rows that only lift it toward serial). E, T = the Arbiter's expected tokens / ms of the block
// with its verify part at the measured linear wall.
void BlockDrafter::place_siblings(Block& b, const StepParams& params) const {
    const auto k = std::uint32_t(b.drafts.size());
    if (!config_.siblings || params.tree_rows == 0 || b.alts.size() != k || k == 0) return;
    // Frozen prices carry no tree price (a table holds linear walls): the measured tree walls, the surcharge and the run's
    // recent rate below come from this run's clock, so a purchase would not be a function of the table and the history.
    if (config_.frozen_prices) return;
    const std::uint32_t cap = std::min(params.max_rows, params.tree_rows);
    struct Cand { double gain; std::uint32_t j; };
    std::vector<Cand> cand;
    double reach = 1.0;  // R_{j-1}: the main path survives to depth j - 1
    for (std::uint32_t j = 1; j <= k; ++j) {
        double s;
        if (b.source == Source::lookup && j <= b.copy) s = arbiter_.survival(Source::lookup, b.bucket, j);
        else s = arbiter_.survival(Source::model, 0, b.source == Source::lookup ? j - b.copy : j);
        const float gap = j - 1 < b.alt_gap.size() ? b.alt_gap[j - 1] : -1.0f;
        if (b.alts[j - 1] != kNoToken) cand.push_back({sibling_q(j, gap) * reach * (1.0 - s), j});
        reach *= s;
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& x, const Cand& y) { return x.gain > y.gain; });
    const std::uint32_t chain_rows = k + 1;
    const double lin = lin_price(chain_rows, params.context);
    // Value of a ms: the run's measured tokens per ms (a sibling set pays only if its tokens per ms beat what the run makes
    // anyway; a block's own rate is the wrong bar when the block is below the run's average), never below serial decode.
    // Before any measurement: the block's expected rate with its verify part at the measured linear wall.
    const double tokens0 = std::max(b.decision.expected_tokens, 1.0);
    const double ms0 = std::max(b.decision.expected_ms - arbiter_.verify_ms(chain_rows, params.context) + lin, std::max(lin, 1e-9));
    const double serial_rate = 1.0 / std::max(lin_price(1, params.context), 1e-9);
    const double rate = std::max(run_ms_ > 0.0 ? run_tok_ / run_ms_ : tokens0 / ms0, serial_rate);
    const double calib = (gain_real_ + 4.0) / (gain_pred_ + 4.0);  // measured: taken siblings per predicted token
    double best_net = 0.0, gain = 0.0, best_gain = 0.0;
    std::size_t best_m = 0;
    for (std::size_t m = 1; m <= cand.size(); ++m) {
        const auto rows = chain_rows + std::uint32_t(m);
        if (rows > cap || !(cand[m - 1].gain > 0.0)) break;
        gain += cand[m - 1].gain;
        const double price = std::max(0.0, tree_price(rows, params.context) - lin);
        // tokens the set adds beyond what its ms make at the run's rate; the price carries a 25 % risk margin (q, survival
        // and the walls are estimates: the host model lost up to 1.9 % on high-q sets placed at net ~0 without it)
        const double net = calib * gain - 1.25 * rate * price;
        if (net > best_net) {
            best_net = net;
            best_m = m;
            best_gain = gain;
        }
    }
    if (best_m == 0) return;
    b.sib_gain = best_gain;
    b.sib.assign(k, 0);
    for (std::size_t m = 0; m < best_m; ++m) {
        b.sib[cand[m].j - 1] = 1;
        ++b.siblings;
    }
}

void Block::tree_rows(std::uint32_t anchor, TreeRows& out) const {
    out.tokens.assign(1, anchor);
    out.parent.assign(1, -1);
    out.node.assign(1, 0);
    out.depth.assign(1, 0);
    std::int32_t last_main = 0;
    for (std::uint32_t j = 0; j < drafts.size(); ++j) {
        if (j < sib.size() && sib[j]) {  // leaf sibling first: the chain node's parent stays the last non-leaf row
            out.tokens.push_back(alts[j]);
            out.parent.push_back(last_main);
            out.node.push_back(-std::int32_t(j + 1));
            out.depth.push_back(j + 1);
        }
        out.tokens.push_back(drafts[j]);
        out.parent.push_back(last_main);
        out.node.push_back(std::int32_t(j + 1));
        out.depth.push_back(j + 1);
        last_main = std::int32_t(out.tokens.size() - 1);
    }
}

static TreeAccept accept_tree_stops(const TreeRows& rows, std::span<const std::uint32_t> greedy,
                                    std::optional<std::uint32_t> eos, std::span<const std::uint32_t> stop_tokens) {
    if (greedy.size() != rows.tokens.size()) throw std::runtime_error("accept_tree: greedy rows != tree rows");
    TreeAccept a;
    a.path.assign(1, 0);
    std::uint32_t cur = 0;
    for (;;) {
        const std::uint32_t g = greedy[cur];
        std::int32_t next = -1;
        for (std::uint32_t r = cur + 1; r < rows.tokens.size(); ++r)
            if (rows.parent[r] == std::int32_t(cur) && rows.tokens[r] == g && (next < 0 || rows.node[r] > 0)) next = std::int32_t(r);
        if (next < 0 || stops_at(g, eos, stop_tokens)) break;
        cur = std::uint32_t(next);
        a.path.push_back(cur);
        a.emitted.push_back(rows.tokens[cur]);
        if (rows.node[cur] > 0) ++a.main;
        else a.sibling = true;
    }
    a.emitted.push_back(greedy[cur]);
    return a;
}

TreeAccept accept_tree(const TreeRows& rows, std::span<const std::uint32_t> greedy,
                       std::optional<std::uint32_t> eos) {
    return accept_tree_stops(rows, greedy, eos, {});
}

void BlockDrafter::observe(const Block& b, std::uint32_t accepted, double verify_ms,
                           std::span<const std::uint32_t> emitted, std::uint64_t context,
                           std::span<const std::uint32_t> path) {
    Outcome o;
    o.source = b.source;
    o.bucket = b.bucket;
    o.proposed = b.source == Source::lookup ? b.copy : static_cast<std::uint32_t>(b.drafts.size()) - b.suffix_tail;
    o.accepted = std::min(accepted, o.proposed);
    // The verifier can emit a matching stop token without committing its row.
    // It is not a rejected proposal for acceptance calibration.
    const bool censored = accepted < b.drafts.size() && accepted < emitted.size() &&
                          b.drafts[accepted] == emitted[accepted];
    o.prefix_censored = (censored && accepted < o.proposed) ||
                        (b.model_trimmed && accepted >= b.copy + b.ext);
    if (config_.proposer.dual_sam.enabled())
        proposer_->observe_sam(censored ? o.accepted : b.copy, std::min(o.accepted, b.copy));
    o.rows = b.rows();
    o.verify_ms = verify_ms;
    o.draft_ms = b.draft_ms;
    o.tree = b.siblings != 0;
    o.context = context;
    if (b.hybrid()) {
        ++hybrid_blocks;
        hybrid_ext_proposed += b.ext;
        if (accepted >= b.copy)
            for (std::uint32_t j = 1; j <= b.ext && j <= ext_.size(); ++j) {
                if (accepted >= b.copy + j) {
                    ext_[j - 1][0] += 1.0;
                    ++hybrid_ext_accepted;
                } else {
                    if (!censored) ext_[j - 1][1] += 1.0;
                    break;
                }
            }
    }
    // Runner-up probe: at a rejection of main depth a + 1, emitted[a] is the target's token there (the correction, or the
    // sibling the tree took). Learned whether or not the sibling row was placed.
    const auto main_k = std::uint32_t(b.drafts.size());
    if (!censored && b.alts.size() == main_k && accepted < main_k && b.alts[accepted] != kNoToken && accepted < emitted.size()) {
        const bool hit = emitted[accepted] == b.alts[accepted];
        if (accepted < sib_q_.size()) {
            sib_q_[accepted][hit ? 0 : 1] += 1.0;
            ++stats_.sibling_trials[accepted];
            stats_.sibling_hits[accepted] += hit;
        }
        if (const int gb = sibling_gap_bucket(accepted < b.alt_gap.size() ? b.alt_gap[accepted] : -1.0f); gb >= 0) {
            gap_q_[std::size_t(gb)][hit ? 0 : 1] += 1.0;
            ++stats_.sibling_gap_trials[std::size_t(gb)];
            stats_.sibling_gap_hits[std::size_t(gb)] += hit;
        }
        if (hit && accepted < b.sib.size() && b.sib[accepted]) ++stats_.sibling_taken;
    }
    stats_.sibling_rows += b.siblings;
    // Measured walls for sibling pricing (place_siblings). A tree window's wall never enters the Arbiter's linear cost
    // bins (it carries the tree surcharge); its acceptance does.
    Outcome oa = o;
    if (verify_ms > 0.0) {
        run_tok_ = run_tok_ * 0.98 + double(emitted.size());
        run_ms_ = run_ms_ * 0.98 + verify_ms + o.draft_ms;
    }
    if (const std::uint32_t rows = b.rows(); verify_ms > 0.0 && rows < lin_wall_.size()) {
        if (b.siblings == 0) {
            learn_wall(lin_wall_[rows], verify_ms, true);
        } else {
            oa.verify_ms = 0.0;
            ++stats_.tree_windows;
            gain_pred_ += b.sib_gain;
            gain_real_ += emitted.size() == std::size_t(accepted) + 2 ? 1.0 : 0.0;  // main + sibling + next: taken
            const bool first = tree_wall_[rows].seen == 0;
            learn_wall(tree_wall_[rows], verify_ms, true);
            if (!first) {
                const double lin = lin_price(rows, context);
                const double res = std::clamp(verify_ms - lin, -0.5 * lin, 0.5 * lin);
                learn_wall(sur_, res, false);
                stats_.tree_surcharge_ms = sur_.ms;
            }
        }
    }
    stats_.record(o, std::uint32_t(emitted.size()));
    if (config_.adaptive_draft.enabled())
        adaptive_acceptance_.observe(static_cast<std::uint32_t>(b.drafts.size()), accepted);
    arbiter_.observe(oa, emitted);
    // Keep tree surcharges and identifiable long-context KV costs out of the base curve.
    if (fit_verify_ && !b.siblings && verify_ms > 0.0 && std::isfinite(verify_ms) &&
        !arbiter_.kv_identified(context))
        fit_verify_(arbiter_, b.rows(), verify_ms);
    stats_.cost_fit = arbiter_.cost_fit();  // printed in strix-spec-stats (context cost mode and coefficients)
    stats_.has_cost_fit = true;
    commit(emitted);
    if (chain_) {
        if (path.empty()) chain_->accept(emitted);
        else chain_->accept_path(emitted, path);
    }
}

void BlockDrafter::follow(std::span<const std::uint32_t> emitted, std::span<const std::uint32_t> path,
                          bool price_draft_arm) {
    if (price_draft_arm) arbiter_.follow_committed(emitted);
    else arbiter_.reset_pending();
    commit(emitted);
    if (chain_) {
        if (path.empty()) chain_->accept(emitted);
        else chain_->accept_path(emitted, path);
    }
}

namespace {
void put_u32(std::vector<unsigned char>& b, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<unsigned char>((v >> (8 * i)) & 0xFFU));
}
void put_u64(std::vector<unsigned char>& b, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<unsigned char>((v >> (8 * i)) & 0xFFU));
}
void put_f32(std::vector<unsigned char>& b, double v) {
    const auto f = static_cast<float>(v);
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    put_u32(b, u);
}
}  // namespace

RoundTraceWriter::RoundTraceWriter(const std::string& path, std::string_view label) {
    file_ = std::fopen(path.c_str(), "wb");
    if (!file_) throw std::runtime_error("round trace: cannot open " + path);
    buf_ = {'S', 'R', 'T', '1'};
    put_u32(buf_, 1);
    put_u32(buf_, std::uint32_t(label.size()));
    buf_.insert(buf_.end(), label.begin(), label.end());
    std::fwrite(buf_.data(), 1, buf_.size(), file_);
}

RoundTraceWriter::~RoundTraceWriter() {
    if (file_) std::fclose(file_);
}

void RoundTraceWriter::round(const RoundRecord& r) {
    buf_ = {'R', 'R', 'E', 'C'};
    put_u64(buf_, r.context);
    for (const std::uint32_t v : {r.anchor, r.k, r.rows, r.accepted, r.copy, r.ext}) put_u32(buf_, v);
    put_u32(buf_, std::uint32_t(r.source));  // u8 source + 3 zero bytes (little endian)
    put_f32(buf_, r.verify_ms);
    put_f32(buf_, r.draft_ms);
    for (const std::uint32_t v : r.drafts) put_u32(buf_, v);
    for (const std::uint32_t v : r.greedy) put_u32(buf_, v);
    if (std::fwrite(buf_.data(), 1, buf_.size(), file_) != buf_.size()) throw std::runtime_error("round trace: write failed");
    ++records_;
}

BlockSpeculator::BlockSpeculator(ArmSelector& arms, VerifyTarget& target, const RowRule& rule)
    : drafter_(&arms.drafter(arms.active())), arms_(&arms), target_(target) {
    set_row_rule(rule);
}

void BlockSpeculator::set_row_rule(const RowRule& rule) {
    if (arms_) arms_->set_row_rule(rule);
    else drafter_->set_row_rule(rule);
    target_.set_row_rule(rule);
    row_rule_ = rule;
    if (drafter_->sam_mode() != SamMode::off) {
        rows_.reserve(kSamMaxDraft);
        greedy_.reserve(kSamMaxDraft);
    }
}

void BlockSpeculator::report_all_on(std::ostream& out) const {
    if (!prelaunch_ || prelaunched_ != 0 || steps_ == 0) return;
    static const bool once = (report_prelaunch_all_on(prelaunch_, steps_, prelaunched_, sampled_steps_, tree_steps_, out), true);
    (void)once;
}

void BlockSpeculator::set_wide_copy(std::uint32_t rows, std::span<const std::uint32_t> prompt) {
    if (rows == 1) throw std::invalid_argument("wide copy needs an anchor and at least one candidate");
    wide_copy_rows_ = rows;
    wide_copy_.reset();
    if (rows == 0 || drafter_->sam_mode() != SamMode::off) return;
    MtpContextDraftConfig config;
    config.copy_edit = true;
    wide_copy_.emplace(mtp_context_observe_config(config));
    wide_copy_->reset(prompt);
}

std::size_t BlockSpeculator::select(const StepParams& params) {
    if (!arms_) return 0U;
    const std::size_t arm = arms_->begin_pass(params.context, params.max_rows);
    drafter_ = &arms_->drafter(arm);
    return arm;
}

BlockSpeculator::Offer BlockSpeculator::offer(const StepParams& params) {
    if ((row_rule_.sampled() && drafter_->sam_mode() == SamMode::off) ||
        params.tree_rows != 0U || params.remaining == 0U || params.max_rows == 0U)
        throw std::logic_error("block speculator: a shared offer requires an admitted linear window");
    const auto arm = select(params);
    return {drafter_->plan(params), params, arm};
}

ChainDrafter& BlockSpeculator::prepare_chain(const Offer& offer) {
    auto& chain = drafter_->prepare_chain(offer.plan, offer.params);
    if (row_rule_.sampled()) chain.set_first_position(offer.params.context + 1U);
    return chain;
}

Block BlockSpeculator::complete(Offer& offer) {
    return drafter_->complete(std::move(offer.plan), offer.params);
}

double BlockSpeculator::survival(const Block& block, std::uint32_t depth) const {
    return drafter_->survival(block, depth);
}

StepRecord BlockSpeculator::settle(const Offer& offer, Block&& block, std::span<const std::uint32_t> greedy,
                                  std::uint32_t keep, double verify_ms) {
    if (greedy.empty() || greedy.size() > block.rows() || keep == 0U || keep > greedy.size())
        throw std::logic_error("block speculator: shared result outside the offered window");
    if (drafter_->sam_mode() != SamMode::off &&
        keep > greedy_verified_rows(block.drafts, greedy, greedy.size(), offer.params.stop_tokens))
        throw std::logic_error("block speculator: result extends past a rejected or stopped draft");
    if (greedy.size() < block.rows()) {
        block.drafts.resize(greedy.size() - 1U);
        block.copy = std::min(block.copy, static_cast<std::uint32_t>(block.drafts.size()));
        block.ext = std::min(block.ext, static_cast<std::uint32_t>(block.drafts.size()) - block.copy);
        block.suffix_tail = static_cast<std::uint32_t>(block.drafts.size()) - block.copy - block.ext;
        if (block.drafts.empty()) block.source = Source::serial;
    }
    const auto emitted = greedy.first(keep);
    ++steps_;
    drafter_->observe(block, keep - 1U, verify_ms, emitted, offer.params.context);
    if (arms_) arms_->end_pass(offer.arm, emitted, block.draft_ms + verify_ms, {}, !block.drafts.empty(),
                              drafter_->modeled_pass_ms(block, offer.params.context));
    return record(block, offer.params.context, keep - 1U, verify_ms, greedy, emitted);
}

StepRecord BlockSpeculator::step(std::vector<std::uint32_t>& out, const StepParams& params) {
    StepRecord r;
    if (params.remaining == 0 || params.max_rows == 0) return r;
    const bool sampled = row_rule_.sampled();
    const bool serial_sampled = sampled && !target_.supports_row_rule(true);
    if (sampled) target_.set_first_position(params.context + 1);
    StepParams p = params;
    p.tree_rows = serial_sampled ? 0 : target_.tree_rows();
    const bool trace_arms = arms_ && [] {
        static const bool enabled = envcfg::flag("STRIX_SPEC_ARM_TRACE", false, EnvFlagMatch::exact);
        return enabled;
    }();
    // Include host planning in the fixed-price route's wall receipt.
    const bool price_arms = arms_ && arms_->config().steady_probe_tokens != 0U && !sampled && !wide_copy_;
    const double planning_t0 = price_arms ? arms_->now_ms() : 0.0;
    auto steady = price_arms ? arms_->begin_steady_pass(p) : std::nullopt;
    const auto arm = steady ? steady->arm : select(p);
    if (steady) drafter_ = &arms_->drafter(arm);
    const double pass_t0 = steady ? planning_t0 : arms_ ? arms_->now_ms() : 0.0;
    // Verify pre-launch: the target enqueues the verify of [anchor, host prefix, device drafts] inside the chain call,
    // before the drafted ids are read back (the host launch overlaps the GPU draft). launched_rows = its row count.
    // A tree target (p.tree_rows > 0) is not pre-launched: the drafter places sibling rows only after the chain ids are
    // read (Block::siblings is decided in drafter_.next after the prelaunch callback), so an enqueued linear verify could
    // not carry them. Both features stay available; a target that reports tree rows takes the read-then-verify order.
    std::size_t launched_rows = 0;
    const PrelaunchFn launch = [&](std::span<const std::uint32_t> prefix, const DraftFeed& feed) {
        host_rows_.assign(1, anchor_);
        host_rows_.insert(host_rows_.end(), prefix.begin(), prefix.end());
        if (target_.verify_launch_fed(host_rows_, feed)) launched_rows = host_rows_.size() + feed.k;
    };
    // Pre-launch currently carries engine-owned argmax ids. Sampled verification uses the host row hook.
    Block block;
    if (wide_copy_ && !sampled && p.live_lanes == 1 &&
        wide_copy_rows_ <= std::min(p.remaining, p.max_rows)) {
        block.drafts = wide_copy_->propose_wide(anchor_, wide_copy_rows_ - 1);
    }
    const bool wide = !block.drafts.empty();
    if (wide) {
        block.copy = wide_copy_rows_ - 1;
        block.source = Source::lookup;
        Proposal identity;
        identity.match_length = wide_copy_->wide_match_length();
        block.bucket = identity.bucket();
        block.decision = Decision{Source::lookup, block.copy, wide_copy_rows_};
    } else {
        if (wide_copy_) {
            std::vector<double> acceptance;
            (void)wide_copy_->begin_cycle_view(anchor_, {}, 0, sampled ? 0 : MtpContextDraftConfig{}.max_rows, acceptance);
            wide_copy_->discard_selection();
        }
        if (!serial_sampled) {
            const auto* feed = (prelaunch_ && !sampled && p.tree_rows == 0) ? &launch : nullptr;
            block = steady ? drafter_->run(std::move(steady->plan), p, feed) : drafter_->next(p, feed);
        }
    }
    if (block.decision.rows == 0) {
        if (launched_rows != 0) throw std::logic_error("block speculator: verify pre-launched for an empty block");
        return r;
    }
    ++steps_;
    if (sampled) ++sampled_steps_;
    if (p.tree_rows != 0) ++tree_steps_;
    std::uint32_t accepted = 0;
    std::vector<std::uint32_t> tree_emitted;
    std::span<const std::uint32_t> emitted;
    double verify_ms = 0.0;
    const auto finish_arm = [&](std::span<const std::uint32_t> path) {
        if (!arms_) return;
        const bool probe = trace_arms && arms_->probing() == arm;
        const auto modeled_ms = drafter_->modeled_pass_ms(block, p.context);
        arms_->end_timed_pass(arm, emitted, pass_t0, path, !block.drafts.empty(), modeled_ms);
        if (trace_arms) {
            const auto expected = steady && block.drafts.empty() ? 1.0 : block.decision.expected_tokens;
            const auto price = steady && block.drafts.empty() ? drafter_->arbiter().seeded_verify_ms(1U, p.context)
                                                               : block.decision.expected_ms;
            std::fprintf(stderr, "strix-chained-arm-pass/v1 arm=%s context=%llu room=%u rows=%u proposed=%zu "
                "accepted=%u emitted=%zu probe=%u source=%u draft_wall_ms=%.4f verify_commit_wall_ms=%.4f wall_ms=%.4f "
                "offered=%u modeled_ms=%.4f steady=%u expected_tokens=%.4f price_ms=%.4f\n",
                arms_->stats(arm).name.c_str(), static_cast<unsigned long long>(p.context), p.max_rows, block.rows(),
                block.drafts.size(), accepted, emitted.size(), probe ? 1U : 0U, static_cast<unsigned>(block.source),
                block.draft_ms, verify_ms, arms_->now_ms() - pass_t0, block.decision.k, modeled_ms,
                steady ? 1U : 0U, expected, price);
        }
    };
    if (block.siblings == 0) {  // linear block: the original rows and commit, bitwise
        rows_.assign(1, anchor_);
        rows_.insert(rows_.end(), block.drafts.begin(), block.drafts.end());
        const double t0 = drafter_->now_ms();
        if (serial_sampled) {
            const auto logits = target_.verify_serial_logits(anchor_);
            if (logits.empty()) throw std::logic_error("block speculator: sampled serial decode requires target host logits");
            greedy_.assign(1, row_rule_.row_token(logits, params.context + 1));
        } else if (launched_rows != 0) {
            if (launched_rows != rows_.size()) throw std::logic_error("block speculator: pre-launched verify has the wrong row count");
            target_.verify_collect(rows_, greedy_);
            ++prelaunched_;
        } else {
            target_.verify(rows_, greedy_);
        }
        if (greedy_.size() != rows_.size()) throw std::runtime_error("block speculator: target returned the wrong row count");
        auto matches = greedy_matching_prefix(block.drafts, greedy_);
        if (p.eos || !p.stop_tokens.empty()) {
            const auto prefix = std::span(greedy_).first(matches);
            const auto stop = std::ranges::find_if(prefix, [&](auto token) { return stops_at(token, p.eos, p.stop_tokens); });
            matches = static_cast<std::size_t>(stop - prefix.begin());
        }
        accepted = static_cast<std::uint32_t>(matches);
        target_.commit(accepted + 1);
        verify_ms = drafter_->now_ms() - t0;
        // The accepted drafts are equal to the target picks by construction.
        emitted = std::span(greedy_).first(accepted + 1U);
        drafter_->observe(block, accepted, verify_ms, emitted, params.context);
        finish_arm({});
    } else {
        if (launched_rows != 0) throw std::logic_error("block speculator: verify pre-launched for a tree block");
        block.tree_rows(anchor_, tree_);
        const double t0 = drafter_->now_ms();
        target_.verify_tree(tree_, greedy_);
        if (greedy_.size() != tree_.tokens.size()) throw std::runtime_error("block speculator: target returned the wrong row count");
        auto acc = accept_tree_stops(tree_, greedy_, p.eos, p.stop_tokens);
        target_.commit_path(acc.path);
        verify_ms = drafter_->now_ms() - t0;
        accepted = acc.main;
        tree_emitted = std::move(acc.emitted);
        emitted = tree_emitted;
        r.sibling_taken = acc.sibling;
        drafter_->observe(block, accepted, verify_ms, emitted, params.context, acc.path);
        finish_arm(acc.path);
    }
    if (wide_copy_) wide_copy_->finish_cycle(emitted, wide ? block.copy : 0, wide ? accepted : 0);
    r = record(block, params.context, accepted, verify_ms, greedy_, emitted, r.sibling_taken);
    out.insert(out.end(), emitted.begin(), emitted.end());
    return r;
}

StepRecord BlockSpeculator::record(Block& block, std::uint64_t context, std::uint32_t accepted,
                                  double verify_ms, std::span<const std::uint32_t> greedy,
                                  std::span<const std::uint32_t> emitted, bool sibling_taken) {
    StepRecord r;
    r.sibling_taken = sibling_taken;
    r.siblings = block.siblings;
    if (sink_) {
        RoundRecord rec;
        rec.context = context;
        rec.source = block.source;
        rec.anchor = anchor_;
        rec.k = std::uint32_t(block.drafts.size());
        rec.rows = block.rows();
        rec.accepted = accepted;
        rec.copy = block.copy;
        rec.ext = block.ext;
        rec.verify_ms = verify_ms;
        rec.draft_ms = block.draft_ms;
        rec.drafts = block.drafts;
        rec.greedy = greedy;
        rec.emitted = emitted;
        sink_->round(rec);
    }
    anchor_ = emitted.back();
    r.source = block.source;
    r.rows = block.rows();
    r.proposed = std::uint32_t(block.drafts.size());
    r.accepted = accepted;
    r.copy = block.copy;
    r.ext = block.ext;
    r.emitted = std::uint32_t(emitted.size());
    r.verify_ms = verify_ms;
    r.draft_ms = block.draft_ms;
    drafter_->recycle_copy(block);
    return r;
}

}  // namespace strix::spec
