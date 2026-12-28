#include "strix/spec/selector/arm_selector.hpp"
#include "strix/env_flags.hpp"

#include <array>
#include <bit>
#include <cmath>

#include <algorithm>
#include <chrono>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace strix::spec {

namespace {

bool model_probe_pays(const BlockDrafter& drafter, std::uint64_t context, std::uint32_t rows, double incumbent_rate) {
    const auto& arbiter = drafter.arbiter();
    const auto& windows = arbiter.config().windows;
    const auto end = std::ranges::upper_bound(windows, rows);
    if (end == windows.begin() || *std::prev(end) == 1U) return false;
    const auto available = *std::prev(end) - 1U;
    const auto max_k = arbiter.config().fixed_verify_ms.empty() ? available : std::min(available, drafter.chain_max_k());
    if (max_k == 0U) return false;
    std::array<double, max_proposal + 1U> tokens{};
    if (!arbiter.model_probe_prefix(std::span(tokens).first(max_k + 1U))) return true;

    // Price each draft depth at its actual (possibly padded) verify width.
    // Missing absolute prices leave the incumbent exploration policy in charge.
    std::uint32_t k = 1U;
    for (auto width = std::next(windows.begin()); width != end; ++width) {
        const auto verify = arbiter.seeded_verify_ms(*width, context);
        if (!(verify > 0.0) || !std::isfinite(verify)) return true;
        for (; k < *width && k <= max_k; ++k) {
            const auto draft = drafter.chain_cost_ms(k);
            if (!(draft >= 0.0) || !std::isfinite(draft) || tokens[k] > incumbent_rate * (verify + draft))
                return true;
        }
    }
    return false;
}

}  // namespace

bool continuous_draft_probes_enabled() {
    return envcfg::flag("STRIX_SPEC_CONTINUOUS_DRAFT_PROBES", true, EnvFlagMatch::exact);
}

void bind_served_chain_arm_pricing(ArmSelectorConfig& config, bool admitted, bool probe_drafts) {
    if (admitted && envcfg::flag("STRIX_SERVE_CHAIN_ARM_PRICING", true, EnvFlagMatch::exact)) {
        config.probe_drafts = probe_drafts;
        config.price_follower_wall = true;
    }
    if (admitted && envcfg::flag("STRIX_SERVE_CHAIN_STEADY_ARMS", true, EnvFlagMatch::exact))
        config.steady_probe_tokens = 128U;
}

ArmSelector::ArmSelector(ArmSelectorConfig config) : cfg_(std::move(config)) {
    cfg_.quiesce_retired = envcfg::flag("STRIX_SPEC_QUIESCE_RETIRED", cfg_.quiesce_retired,
                                        EnvFlagMatch::exact);
    cfg_.warmup_passes = envcfg::number("STRIX_SPEC_ARM_WARMUP", cfg_.warmup_passes);
    cfg_.cold_reprobe_every = envcfg::number("STRIX_SPEC_ARM_COLD_REPROBE", cfg_.cold_reprobe_every);
    cfg_.price_model_probes = envcfg::flag("STRIX_SPEC_ARM_PRICE_PROBES", cfg_.price_model_probes, EnvFlagMatch::exact);
    if (!(cfg_.decay > 0.0 && cfg_.decay <= 1.0)) throw std::invalid_argument("ArmSelector: decay outside (0, 1]");
    if (!(cfg_.switch_in >= 1.0)) throw std::invalid_argument("ArmSelector: switch_in below 1");
    if (cfg_.probe_passes == 0U || cfg_.probe_passes_max < cfg_.probe_passes || cfg_.probe_every == 0U ||
        cfg_.probe_max < cfg_.probe_every || cfg_.min_arm_passes > cfg_.probe_passes ||
        !(cfg_.probe_band >= 0.0 && cfg_.probe_band < 1.0))
        throw std::invalid_argument("ArmSelector: probe passes / interval");
    if (!(cfg_.probe_stop > 0.0) || !(cfg_.probe_loss >= 0.0) || !(cfg_.drop > 0.0 && cfg_.drop <= 1.0))
        throw std::invalid_argument("ArmSelector: probe_stop / probe_loss / drop");
    if (!(cfg_.tie_band >= 0.0 && cfg_.tie_band < 1.0)) throw std::invalid_argument("ArmSelector: tie_band outside [0, 1)");
    if (!cfg_.clock_ms)
        cfg_.clock_ms = [] {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
}

std::size_t ArmSelector::add(BlockDrafter& arm, std::string name, double probe_min_tokens, Available available,
                             bool wins_ties, double probe_max_tokens) {
    const auto index = add(std::move(name), probe_min_tokens, std::move(available), wins_ties, probe_max_tokens);
    arms_[index].drafter = &arm;
    return index;
}

std::size_t ArmSelector::add(std::string name, double probe_min_tokens, Available available,
                             bool wins_ties, double probe_max_tokens) {
    if (!(probe_min_tokens >= 0.0)) throw std::invalid_argument("ArmSelector: probe_min_tokens below 0");
    if (!(probe_max_tokens >= probe_min_tokens))
        throw std::invalid_argument("ArmSelector: probe_max_tokens below probe_min_tokens");
    Arm a;
    a.min_tokens = probe_min_tokens;
    a.max_tokens = probe_max_tokens;
    a.available = std::move(available);
    a.wins_ties = wins_ties;
    a.interval = cfg_.probe_every;
    a.stats.name = std::move(name);
    arms_.push_back(std::move(a));
    return arms_.size() - 1;
}

BlockDrafter& ArmSelector::drafter(std::size_t arm) const {
    auto* drafter = arms_.at(arm).drafter;
    if (!drafter) throw std::logic_error("ArmSelector: arm is scheduled by the caller");
    return *drafter;
}

void ArmSelector::bind_context_drafters(const AdaptiveDraftPolicy& policy, std::span<const ChainArm> offers) {
    if (!policy.enabled()) return;
    if (offers.size() != arms_.size()) throw std::logic_error("ArmSelector: drafter offers do not match registered arms");
    for (std::size_t i = 0; i < offers.size(); ++i) {
        if (offers[i].kind == DraftArmKind::block) context_block_ = i;
        if (offers[i].kind == DraftArmKind::sidecar) context_sidecar_ = i;
    }
    if (context_block_ != kNone && context_sidecar_ != kNone) context_draft_ = policy;
    context_measured_ = envcfg::flag("STRIX_SPEC_ADAPTIVE_DRAFT_MEASURED", true, EnvFlagMatch::exact);
}

std::size_t ArmSelector::context_arm(std::uint64_t context, std::uint32_t rows) const {
    if (!context_draft_.enabled()) return kNone;
    const auto kind = context_draft_.arm(context, available(context_block_, context, rows),
                                         available(context_sidecar_, context, rows));
    return kind == DraftArmKind::block ? context_block_ : kind == DraftArmKind::sidecar ? context_sidecar_ : kNone;
}

bool ArmSelector::context_excluded(std::size_t arm, std::uint64_t context, std::uint32_t rows) const {
    return context_draft_.enabled() && context_measured_ && (arm == context_block_ || arm == context_sidecar_) &&
        arm != context_arm(context, rows);
}

std::size_t ArmSelector::handback_arm(std::uint64_t context, std::uint32_t rows) const {
    if (!context_excluded(base_, context, rows)) return base_;
    const auto picked = context_arm(context, rows);
    return picked != kNone ? picked : base_;
}

// The picked model drafter takes the place of the pair's other drafter as the incumbent (lookup and plain untouched).
void ArmSelector::take_context_arm(std::uint64_t context, std::uint32_t rows) {
    if (!context_excluded(active_, context, rows)) return;
    const auto picked = context_arm(context, rows);
    if (picked == kNone) return;
    active_ = picked;
    ++switches_;
    ++arms_[picked].stats.wins;
}

void ArmSelector::set_row_rule(const RowRule& rule) {
    for (auto& a : arms_) if (a.drafter) a.drafter->set_row_rule(rule);
}

void ArmSelector::on_retire(std::size_t arm, Retired retired, Expired expired) {
    if (arm >= arms_.size()) throw std::out_of_range("ArmSelector: retirement hooks of a missing arm");
    arms_[arm].on_retired = std::move(retired);
    arms_[arm].expired = std::move(expired);
}

void ArmSelector::set_base(std::size_t arm) {
    if (arm >= arms_.size()) throw std::out_of_range("ArmSelector: base arm index");
    base_ = arm;
}

void ArmSelector::retire(std::size_t arm) {
    if (arm == base_ || arm >= arms_.size()) throw std::out_of_range("ArmSelector: retirement of the base arm or a missing arm");
    auto& a = arms_[arm];
    if (a.retired) return;
    a.retired = true;
    ++retirements_;
    if (probing_ == arm) set_probing(kNone);
    if (active_ == arm) active_ = base_;
    if (a.on_retired) a.on_retired();
}

void ArmSelector::commit(std::span<const std::uint32_t> tokens) {
    SamPromptPtr prompt;
    for (auto& a : arms_) {
        if (!a.drafter || (cfg_.quiesce_retired && a.retired)) continue;
        a.drafter->commit(tokens, prompt);
        if (!prompt) prompt = a.drafter->sam_prompt();
    }
}

double ArmSelector::now_ms() const { return cfg_.clock_ms(); }

double ArmSelector::rate(std::size_t arm) const {
    const auto& a = arms_.at(arm);
    return a.ms > 0.0 ? a.tok / a.ms : 0.0;
}

void ArmSelector::start_probe(std::size_t arm) {
    auto& b = arms_[arm];
    b.dry = 0;
    b.tok = b.ms = b.n = 0.0;  // the episode measures the arm afresh (its last rate may be another regime's)
    ++b.stats.probes;
    set_probing(arm);
    ep_n_ = 0;
    ep_net_ = 0.0;
}

bool ArmSelector::schedule_cold_reprobe(Arm& arm, bool incomplete) {
    arm.cold_backoff = incomplete && cfg_.cold_reprobe_every != 0U;
    if (!arm.cold_backoff) return false;
    arm.interval = std::min(cfg_.cold_reprobe_every, cfg_.probe_every);
    arm.last = pass_;
    return true;
}

void ArmSelector::back_off(Arm& arm, bool incomplete) {
    if (!schedule_cold_reprobe(arm, incomplete)) {
        arm.interval = std::max(arm.interval, cfg_.probe_every);
        arm.interval += std::min(arm.interval, cfg_.probe_max - arm.interval);
    }
}

void ArmSelector::set_probing(std::size_t arm) {
    const auto mark = [&](bool on) {
        if (cfg_.probe_drafts && probing_ != kNone && arms_[probing_].drafter) arms_[probing_].drafter->set_probe(on);
    };
    mark(false);
    probing_ = arm;
    mark(true);
}

void ArmSelector::expire_arms(std::uint64_t context) {
    if (arms_.empty()) throw std::logic_error("ArmSelector: no arms");
    for (std::size_t j = 0; j < arms_.size(); ++j)
        if (j != base_ && !arms_[j].retired && arms_[j].expired && arms_[j].expired(context)) retire(j);
}

bool ArmSelector::available(std::size_t arm, std::uint64_t context, std::uint32_t rows) const {
    const auto& candidate = arms_[arm];
    return !candidate.retired && (!candidate.available || candidate.available(context, rows));
}

std::optional<ArmSelector::SteadyPass> ArmSelector::begin_steady_pass(const StepParams& params) {
    if (context_forced() || cfg_.steady_probe_tokens == 0U || arms_.empty() || (arms_.size() == 1U && !cfg_.steady_plain_floor) ||
        params.live_lanes != 1U || params.tree_rows != 0U ||
        std::ranges::any_of(arms_, [](const Arm& arm) {
            return !arm.drafter || arm.drafter->arbiter().config().fixed_verify_ms.empty();
        }))
        return std::nullopt;

    expire_arms(params.context);
    set_probing(kNone);
    if (!steady_start_) {
        steady_start_ = params.context;
        // The configured base is the first incumbent of a calibrated request (probe regret or plain floor).
        if (cfg_.steady_probe_regret || cfg_.steady_plain_floor) active_ = base_;
    }
    const auto age = [&](const Arm& arm) {
        const auto last = arm.last_offer.value_or(*steady_start_);
        return params.context >= last ? params.context - last : 0U;
    };
    const auto room = std::min(params.max_rows, params.remaining);
    pass_context_ = params.context;
    pass_rows_ = room;
    take_context_arm(params.context, room);
    const auto plain_ms = drafter(base_).arbiter().seeded_verify_ms(1U, params.context);
    BlockDrafter::Plan plain;
    plain.block.decision.expected_ms = plain_ms;
    const double plain_allowance_ms = plain_ms * cfg_.steady_plain_floor_allowance_tokens;
    if (steady_plain_floor_reached_ && !plain_floor_holds(params.context)) {
        // Reopen with the allowance and a bounded share of the plain wait.
        const auto waited = static_cast<double>(params.context - steady_plain_floor_context_);
        steady_plain_floor_reached_ = false;
        steady_plain_savings_ms_ = std::max(steady_plain_savings_ms_, -plain_allowance_ms) +
            plain_ms * waited * ArmSelectorConfig::steady_plain_floor_recheck_share;
    }
    if (steady_plain_floor_reached_) {
        steady_context_ = params.context;
        steady_offer_ = plain.block.decision;
        return SteadyPass{base_, std::move(plain)};
    }
    auto best = kNone;
    double best_rate = 1.0 / plain_ms;
    steady_plans_.resize(arms_.size());
    // Evaluate the incumbent first so equal modeled rates retain it. Every
    // plan is host-only. Execute the chosen plan at the same priced depth.
    for (std::size_t offset = 0; offset < arms_.size(); ++offset) {
        const auto index = (active_ + offset) % arms_.size();
        auto& plan = steady_plans_[index];
        plan = {};
        const auto& arm = arms_[index];
        if (room < 2U || !available(index, params.context, room) || context_excluded(index, params.context, room) ||
            (arm.empty_retry_tokens != 0U && age(arm) < arm.empty_retry_tokens)) continue;
        plan = arm.drafter->plan(params, true);
        const auto& decision = plan.block.decision;
        if (decision.k == 0U) continue;
        const auto score = decision.expected_tokens / decision.expected_ms;
        // A calibrated challenger needs a margin over the incumbent. Its
        // incumbent still loses immediately when its rate falls below plain.
        const auto threshold = (cfg_.steady_probe_regret || cfg_.steady_plain_floor) && index != active_
                                   ? best_rate * cfg_.switch_in
                                   : best_rate;
        if (arm.empty_retry_tokens == 0U && score > threshold) {
            best_rate = score;
            best = index;
        }
    }

    auto probe = kNone;
    std::uint64_t oldest = 0;
    double probe_debit = 0.0;
    steady_incumbent_ms_per_token_ = 1.0 / best_rate;
    const auto incumbent_tokens = best == kNone ? 1.0 : steady_plans_[best].block.decision.expected_tokens;
    for (std::size_t index = 0; index < arms_.size(); ++index) {
        if (index == best || steady_plans_[index].block.decision.k == 0U) continue;
        const auto& arm = arms_[index];
        if (incumbent_tokens < arm.min_tokens || incumbent_tokens > arm.max_tokens) continue;
        const auto& offer = steady_plans_[index].block.decision;
        // A scheduled recheck may only spend savings already earned against
        // plain. Budget for an immediate rejection, which emits one token.
        if (cfg_.steady_plain_floor && offer.expected_ms - plain_ms > steady_plain_savings_ms_ + plain_allowance_ms)
            continue;
        const auto elapsed = age(arm);
        auto interval = arm.empty_retry_tokens == 0U ? cfg_.steady_probe_tokens : arm.empty_retry_tokens;
        double debit = 0.0;
        if (cfg_.steady_probe_regret) {
            const double replacement_ms = offer.expected_tokens * steady_incumbent_ms_per_token_;
            debit = std::max(replacement_ms * cfg_.probe_loss, offer.expected_ms - replacement_ms);
            if (cfg_.probe_loss <= 0.0 || debit > steady_probe_credit_ms_) continue;
            // Small modeled losses can be sampled sooner. A challenger with
            // a wide rate deficit must earn its own regret at the incumbent rate.
            interval = arm.empty_retry_tokens == 0U ? std::max(1U, cfg_.steady_probe_tokens / 4U) : interval;
            if (debit > static_cast<double>(elapsed) * steady_incumbent_ms_per_token_ * cfg_.probe_loss) continue;
        }
        if (elapsed >= interval && elapsed > oldest) {
            probe = index;
            oldest = elapsed;
            probe_debit = debit;
        }
    }
    const auto incumbent = best == kNone ? base_ : best;
    if (incumbent != active_) {
        active_ = incumbent;
        ++switches_;
        ++arms_[active_].stats.wins;
    }
    if (probe != kNone) {
        probing_ = probe;
        steady_probe_credit_ms_ -= probe_debit;
        ledger_ += probe_debit;
        ++arms_[probe].stats.probes;
    }
    // A real K=0 decision hands control back to ordinary decode. Merely
    // reaching the last legal token is not evidence against drafting.
    if (cfg_.steady_plain_floor && best == kNone && probe == kNone && room > 1U)
        close_plain_floor(params.context);
    const auto selected = probe == kNone ? incumbent : probe;
    auto plan = best == kNone && probe == kNone ? std::move(plain) : std::move(steady_plans_[selected]);
    steady_context_ = params.context;
    steady_offer_ = plan.block.decision;
    return SteadyPass{selected, std::move(plan)};
}

std::size_t ArmSelector::begin_pass(std::uint64_t context, std::uint32_t rows) {
    expire_arms(context);
    pass_context_ = context;
    pass_rows_ = rows;
    // Under a measured context pair the pair's other model drafter is out of this frontier's candidates.
    const auto room = [&](std::size_t j) { return available(j, context, rows) && !context_excluded(j, context, rows); };
    if (context_forced()) {
        const auto kind = context_draft_.arm(context, available(context_block_, context, rows),
                                             available(context_sidecar_, context, rows));
        if (kind != DraftArmKind::other) {
            const auto next = kind == DraftArmKind::block ? context_block_ : context_sidecar_;
            if (next != active_) {
                active_ = next;
                ++switches_;
                ++arms_[next].stats.wins;
            }
            return active_;
        }
    }
    take_context_arm(context, rows);
    if (probing_ != kNone) {
        if (room(probing_)) return probing_;
        set_probing(kNone);  // the episode ends without a decision (its arm ran out of room)
    }
    if (!room(active_)) {
        std::size_t j = 0;
        while (j < arms_.size() && !room(j)) ++j;
        active_ = j < arms_.size() ? j : 0;
        ++fallbacks_;
    }
    const auto& a = arms_[active_];
    if (arms_.size() == 1 || !(a.ms > 0.0 && a.n > 0.0)) return active_;
    const double a_rate = a.tok / a.ms;
    const double a_tokens = a.tok / a.n;  // tokens per pass of the active arm (its regime signal)
    for (std::size_t j = 0; j < arms_.size(); ++j) {
        if (j == active_) continue;
        const auto& b = arms_[j];
        if (a_tokens < b.min_tokens || a_tokens > b.max_tokens || !room(j)) continue;
        const auto elapsed = pass_ - b.last;
        const bool plain_base = cfg_.reprobe_plain_every != 0U && active_ == base_ &&
            a.plain >= cfg_.reprobe_plain_every && elapsed >= cfg_.reprobe_plain_every;
        const bool due = plain_base || (elapsed >= b.interval && ledger_ <= cfg_.probe_loss * run_ms_);
        bool go = false;
        if (b.cold_backoff) {
            go = due;
        } else if (b.ms > 0.0) {
            go = a_rate < cfg_.drop * (b.tok / b.ms) || due;
        } else if (cfg_.warmup_passes == 0U || b.stats.probes == 0U) {
            go = pass_ >= cfg_.first_probe;
        } else {
            // A cold probe can exhaust its budget before recording a warm sample.
            go = due;
        }
        if (go && (!cfg_.price_model_probes || !b.drafter || b.min_tokens == 0.0 ||
                   model_probe_pays(*b.drafter, context, rows, a_rate))) {
            start_probe(j);
            return j;
        }
    }
    return active_;
}

void ArmSelector::end_pass(std::size_t arm, std::span<const std::uint32_t> emitted, double pass_ms,
                           std::span<const std::uint32_t> path, bool proposed, double modeled_ms) {
    follow_pass(arm, emitted, path);
    account_pass(arm, emitted.size(), pass_ms, proposed, modeled_ms);
}

void ArmSelector::end_timed_pass(std::size_t arm, std::span<const std::uint32_t> emitted, double started_ms,
                                 std::span<const std::uint32_t> path, bool proposed, double modeled_ms) {
    if (!cfg_.price_follower_wall) {
        end_pass(arm, emitted, now_ms() - started_ms, path, proposed, modeled_ms);
        return;
    }
    follow_pass(arm, emitted, path);
    account_pass(arm, emitted.size(), now_ms() - started_ms, proposed, modeled_ms);
}

void ArmSelector::follow_pass(std::size_t arm, std::span<const std::uint32_t> emitted,
                              std::span<const std::uint32_t> path) {
    validate_pass(arm);
    if (steady_plain_floor_reached_) return;
    for (std::size_t j = 0; j < arms_.size(); ++j) {
        auto& other = arms_[j];
        if (j != arm && other.drafter && !(cfg_.quiesce_retired && other.retired))
            other.drafter->follow(emitted, path, steady_offer_.has_value());
    }
}

void ArmSelector::end_pass_count(std::size_t arm, std::size_t emitted, double pass_ms) {
    validate_pass(arm);
    account_pass(arm, emitted, pass_ms, true, 0.0);
}

void ArmSelector::validate_pass(std::size_t arm) const {
    if (arm >= arms_.size()) throw std::out_of_range("ArmSelector: arm index");
    if (arm != active_ && arm != probing_) throw std::logic_error("ArmSelector: pass of an arm that was not picked");
}

void ArmSelector::account_pass(std::size_t arm, std::size_t emitted, double wall_ms, bool proposed, double modeled_ms) {
    wall_ms = std::max(wall_ms, 0.0);
    const double pass_ms = modeled_ms > 0.0 ? modeled_ms : wall_ms;
    const auto n = static_cast<double>(emitted);
    ++pass_;
    auto& x = arms_[arm];
    const bool warm_sample = x.stats.passes >= cfg_.warmup_passes;
    x.last = pass_;
    ++x.stats.passes;
    x.stats.tokens += emitted;
    x.stats.ms += wall_ms;
    if (steady_offer_) {
        const auto plain_ms = drafter(base_).arbiter().seeded_verify_ms(1U, steady_context_);
        if (cfg_.steady_probe_regret && arm != probing_) {
            steady_probe_credit_ms_ = std::min(plain_ms, steady_probe_credit_ms_ +
                cfg_.probe_loss * steady_incumbent_ms_per_token_ * n);
        }
        if (steady_offer_->k != 0U) {
            if (cfg_.steady_plain_floor) {
                // Pay for the offer even when it came back empty. Only verified
                // output can cover that cost. The crossing pass is the sole
                // unpaid round, and plain never replenishes its balance.
                const auto paid_ms = modeled_ms > 0.0 ? modeled_ms : steady_offer_->expected_ms;
                steady_plain_savings_ms_ += plain_ms * n - paid_ms;
                const double allowance_ms = plain_ms * cfg_.steady_plain_floor_allowance_tokens;
                if (steady_plain_savings_ms_ < -allowance_ms - plain_ms * 1e-9) {
                    close_plain_floor(steady_context_ + emitted);
                    const auto handback = handback_arm(steady_context_, pass_rows_);
                    if (active_ != handback) {
                        active_ = handback;
                        ++switches_;
                        ++arms_[handback].stats.wins;
                    }
                }
            }
            x.last_offer = steady_context_ + emitted;
            if (proposed) {
                x.empty_retry_tokens = 0U;
            } else {
                ++exits_;
                // A dry incumbent gives up the next pass but may recover as the
                // text advances. A losing challenger spends its regular budget.
                auto& retry = x.empty_retry_tokens;
                if (retry == 0U) retry = arm == probing_ ? cfg_.steady_probe_tokens : 1U;
                else retry += std::min(retry, cfg_.steady_probe_tokens - retry);
            }
        }
        x.tok = proposed ? steady_offer_->expected_tokens : 1.0;
        x.ms = proposed ? steady_offer_->expected_ms : drafter(arm).arbiter().seeded_verify_ms(1U, steady_context_);
        x.n = 1.0;
        if (arm == probing_) ++x.stats.probe_passes;
        probing_ = kNone;
        steady_offer_.reset();
        return;
    }
    run_ms_ += pass_ms;
    if (warm_sample) {
        x.tok = x.tok * cfg_.decay + n;
        x.ms = x.ms * cfg_.decay + pass_ms;
        x.n = x.n * cfg_.decay + 1.0;
    }
    x.dry = emitted <= 1U ? x.dry + 1U : 0U;
    if (proposed) x.plain = 0U;
    else if (x.plain < cfg_.reprobe_plain_every) ++x.plain;
    const auto warm_passes = x.stats.passes > cfg_.warmup_passes ? x.stats.passes - cfg_.warmup_passes : 0U;
    const bool enough = (arm == probing_ ? ep_n_ + (warm_sample ? 1U : 0U) : warm_passes) >= cfg_.min_arm_passes;
    // fast exit of a losing non-base arm: exit_after own passes in a row emitted <= 1 token
    // A probe (of any arm, the base included) ends at once; the active arm leaves only when it is losing: below the
    // base arm's measured rate, or (base not measured yet) under exit_tokens per pass on average (a block drafter that
    // still emits ~2 tokens a pass where it drafts keeps paying, its dry streaks are noise).
    const auto& base = arms_[base_];
    const bool losing = base.ms > 0.0 && base.n > 0.0
        ? (warm_sample ? x.tok / x.ms : (pass_ms > 0.0 ? n / pass_ms : 0.0)) < base.tok / base.ms
        : (warm_sample ? x.tok / x.n : n) < cfg_.exit_tokens;
    const auto handback = handback_arm(pass_context_, pass_rows_);
    const bool can_handback = arm != base_ && available(handback, pass_context_, pass_rows_);
    const bool exit = !context_forced() && enough && cfg_.exit_after != 0U && x.dry >= cfg_.exit_after &&
                      (arm == probing_ || (can_handback && losing));
    const auto leave = [&](bool incomplete) {
        x.dry = 0;
        back_off(x, incomplete);
        ++exits_;
        if (arm != base_ && cfg_.retire_after != 0U && ++x.exits >= cfg_.retire_after) retire(arm);
    };
    if (exit && arm != probing_) {
        leave(warm_passes <= cfg_.cold_reprobe_every);
        active_ = handback;
        return;
    }
    if (arm != probing_) return;
    ++x.stats.probe_passes;
    const auto& a = arms_[active_];
    const double ms_per_token = a.tok > 0.0 ? a.ms / a.tok : 0.0;
    const double net = n * ms_per_token - pass_ms;
    ep_net_ += net;
    if (net < 0.0) ledger_ -= net;
    if (warm_sample) ++ep_n_;
    if (exit) {  // the probe ends as lost (its losses are in the ledger)
        leave(ep_n_ < cfg_.probe_passes);
        set_probing(kNone);
        return;
    }
    const double a_pass = a.n > 0.0 ? a.ms / a.n : 0.0;
    const bool lost = enough && ep_net_ < -cfg_.probe_stop * a_pass;
    if (ep_n_ < cfg_.probe_passes && !lost) return;
    const double rb = x.ms > 0.0 ? x.tok / x.ms : 0.0;
    const double ra = a.ms > 0.0 ? a.tok / a.ms : 0.0;
    // inconclusive (only an arm that wins ties measures on: for the others a tie keeps the incumbent anyway)
    const bool open = x.wins_ties && !lost && rb <= cfg_.switch_in * ra && rb >= (1.0 - cfg_.probe_band) * cfg_.switch_in * ra;
    if (open && ep_n_ < cfg_.probe_passes_max) return;  // inconclusive: measure on
    // wins_ties takes an inconclusive episode only as a genuine tie: not measurably slower than the active arm (rate at
    // least (1 - tie_band) x the active rate); an arm a few % slower keeps losing however long its episode measured.
    const bool tie = open && rb >= (1.0 - cfg_.tie_band) * ra;
    if (!lost && (rb > cfg_.switch_in * ra || tie)) {
        auto& old = arms_[active_];
        const auto old_warm = old.stats.passes > cfg_.warmup_passes ? old.stats.passes - cfg_.warmup_passes : 0U;
        if (!schedule_cold_reprobe(old, old_warm <= cfg_.cold_reprobe_every)) old.interval = cfg_.probe_every;
        x.interval = cfg_.probe_every;
        x.cold_backoff = false;
        active_ = arm;
        ++switches_;
        ++x.stats.wins;
    } else {
        back_off(x, ep_n_ < cfg_.probe_passes);
    }
    set_probing(kNone);
}

void ArmSelector::end_resident_pass(std::size_t arm, const ResidentArmRegime& regime, const ResidentArmWindow& window,
                                   std::span<const std::uint32_t> emitted) {
    const auto width = window.width;
    const auto stage_fields = std::array{&ResidentArmStages::draft, &ResidentArmStages::taps, &ResidentArmStages::descriptor,
        &ResidentArmStages::verify, &ResidentArmStages::sampler, &ResidentArmStages::commit, &ResidentArmStages::copy,
        &ResidentArmStages::wait};
    if (!std::has_single_bit(width) || width > 8U || window.proposed >= width || window.accepted > window.proposed ||
        emitted.empty() || emitted.size() > window.proposed + 1U || emitted.size() < window.accepted ||
        emitted.size() > window.accepted + 1U || !std::isfinite(window.wall_ms) || window.wall_ms <= 0.0 ||
        std::ranges::any_of(stage_fields, [&](auto field) {
            const auto ms = window.stages.*field;
            return !std::isfinite(ms) || ms < 0.0;
        }))
        throw std::invalid_argument("ArmSelector: invalid resident pass observation");

    auto& prices = arms_.at(arm).prices;
    auto found = std::ranges::find(prices, regime, &Arm::Prices::regime);
    if (found == prices.end()) {
        prices.push_back({regime, {}});
        found = prices.end() - 1;
    }
    end_pass(arm, emitted, window.wall_ms);
    auto& stats = found->widths[static_cast<std::size_t>(std::countr_zero(width))];
    ++stats.passes;
    stats.tokens += emitted.size();
    stats.proposed += window.proposed;
    stats.accepted += window.accepted;
    stats.wall_ms += window.wall_ms;
    if (window.accepted < window.proposed && emitted.size() == window.accepted + 1U)
        ++stats.rejects[window.accepted];
    for (const auto field : stage_fields) stats.stages.*field += window.stages.*field;
}

const ResidentArmWindowStats* ArmSelector::resident_window_stats(
    std::size_t arm, const ResidentArmRegime& regime, std::uint32_t width) const noexcept {
    if (arm >= arms_.size() || !std::has_single_bit(width) || width > 8U) return nullptr;
    const auto& prices = arms_[arm].prices;
    const auto found = std::ranges::find(prices, regime, &Arm::Prices::regime);
    if (found == prices.end()) return nullptr;
    const auto& stats = found->widths[static_cast<std::size_t>(std::countr_zero(width))];
    return stats.passes == 0U ? nullptr : &stats;
}

std::uint32_t ArmSelector::best_resident_width(
    std::size_t arm, const ResidentArmRegime& regime, std::uint32_t room) const noexcept {
    if (room == 0U) return 0U;
    const auto* serial = resident_window_stats(arm, regime, 1U);
    if (!serial) return 1U;
    auto best = 1U;
    auto rate = static_cast<double>(serial->tokens) / serial->wall_ms;
    for (std::uint32_t width = 2U; width <= 8U && width <= room; width *= 2U) {
        const auto* stats = resident_window_stats(arm, regime, width);
        if (!stats) continue;
        const auto candidate = static_cast<double>(stats->tokens) / stats->wall_ms;
        if (candidate > rate) {
            rate = candidate;
            best = width;
        }
    }
    return best;
}

std::string selector_receipt(const ArmSelector& selector) {
    std::ostringstream receipt;
    receipt << "strix-speculation-selector/v1 arms " << selector.size();
    for (std::size_t a = 0; a < selector.size(); ++a) {
        const auto& st = selector.stats(a);
        receipt << " | " << st.name << " passes " << st.passes << " tokens " << st.tokens << " probes " << st.probes
                << " ms " << static_cast<std::uint64_t>(st.ms);
    }
    if (selector.config().steady_probe_regret) receipt << " | expected_probe_regret_ms " << selector.probe_ledger_ms();
    if (selector.config().steady_plain_floor)
        receipt << " | plain_floor " << (selector.plain_floor_reached() ? "reached" : "open")
                << " savings_ms " << selector.plain_savings_ms();
    if (selector.active() < selector.size()) receipt << " | active " << selector.stats(selector.active()).name;
    return receipt.str();
}

}  // namespace strix::spec
