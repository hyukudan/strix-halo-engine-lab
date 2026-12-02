// Shared multi-request decoder (strix/serve/cohort_decode.hpp).
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/conversation_lane_cache.hpp"
#include "strix/spec/draft_depth.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/spec/greedy_prefix.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/lane_speculation.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/spec/lane/propose_round.hpp"

#include "strix/serve/short_first.hpp"
#include "strix/session/kv.hpp"
#include "strix/token_sampling_device.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace strix::serve {

std::span<const float> CohortBackend::read_final_logits(std::uint32_t) {
    throw std::logic_error("temperature: this cohort backend cannot read final logits");
}

std::uint32_t CohortBackend::sample_final(std::uint32_t, TokenSampler&, std::uint64_t) {
    throw std::logic_error("temperature: this cohort backend does not sample on the device");
}

std::span<const float> CohortBackend::read_row_logits(std::uint32_t, std::uint32_t) {
    throw std::logic_error("sampled drafts: this cohort backend cannot read window rows");
}

std::uint32_t CohortBackend::sample_row(std::uint32_t, std::uint32_t, TokenSampler&, std::uint64_t) {
    throw std::logic_error("sampled drafts: this cohort backend cannot sample window rows on the device");
}

void CohortBackend::sample_round(std::span<CohortSample> lanes) {
    for (auto& s : lanes) {
        if (s.sampler == nullptr) throw std::logic_error("cohort backend: a round sample without its sampler");
        s.token = sample_final(s.lane, *s.sampler, s.position);
    }
}

void CohortBackend::draft_chains(std::span<const CohortChainDraft> jobs) {
    for (const auto& job : jobs) {
        const double start = job.clock.now_ms();
        job.chain.draft(job.prefix, job.depth, job.ids);
        job.wall_ms = job.clock.now_ms() - start;
    }
}

void CohortBackend::propose(std::uint32_t, std::uint32_t, std::vector<std::uint32_t>& tokens,
                            std::vector<double>& probability) {
    tokens.clear();
    probability.clear();
}

std::uint64_t CohortBackend::restore(std::uint32_t, std::span<const std::uint32_t>) { return 0; }

void CohortBackend::capture(std::uint32_t, std::span<const std::uint32_t>) {}

session::RankState CohortBackend::capture_lane(std::uint32_t, std::uint64_t, LaneStatePurpose) {
    throw std::logic_error("lane state: this cohort backend cannot capture a lane");
}

bool CohortBackend::restore_lane(std::uint32_t, const session::RankState&, std::uint64_t) { return false; }

void CohortBackend::save_lane_state(const session::RankState&, const std::string&) {
    throw std::logic_error("lane state: this cohort backend writes no lane state files");
}

session::RankState CohortBackend::load_lane_state(const std::string&) {
    throw std::logic_error("lane state: this cohort backend reads no lane state files");
}

PrefillGroupCapacity CohortBackend::prompt_group_capacity() const {
    PrefillGroupCapacity capacity;
    capacity.members = 1;  // no grouping
    capacity.reason = "backend-has-no-group-pass";
    return capacity;
}

std::uint32_t CohortBackend::prompt_route_class(std::uint64_t) const { return 0; }

std::uint32_t CohortBackend::prefill_top(std::uint32_t) {
    throw std::logic_error("cohort backend: prefill_top without prefill_emits_first");
}

std::uint32_t CohortBackend::max_window(std::uint32_t) const { return std::numeric_limits<std::uint32_t>::max(); }

void CohortBackend::bind_lane(std::uint32_t, std::uint64_t, std::span<const std::uint32_t>) {}

void CohortBackend::bind_sampler(std::uint32_t, const std::shared_ptr<TokenSampler>&) {}

bool CohortBackend::bind_selection(std::uint32_t, std::uint64_t, const std::shared_ptr<MtpSelectionTransaction>&) {
    return false;
}

CohortBackend::PassSelection CohortBackend::pass_selection(std::uint32_t) {
    throw std::logic_error("cohort backend: pass_selection without bind_selection");
}

void CohortBackend::control(std::span<const std::uint32_t>) {}

namespace {
// Draft premium gate (CohortDecoder::RoundRegime): on by default, STRIX_SERVE_DRAFT_PREMIUM=0 is the off switch.
bool draft_premium_enabled() {
    static const bool on = envcfg::flag("STRIX_SERVE_DRAFT_PREMIUM", true);
    return on;
}
constexpr std::uint32_t kDraftPremiumReprobe = 64;
// Round-arm regime of a decoding lane count (mixed_why): one regime per width band (2, 3, 4-5, 6-7, 8-11, 12-15, ...:
// two bands per power of two), so the ramp widths of an admission or drain share their neighbours' measurement instead
// of each probing its own selector. STRIX_SERVE_ROUND_BANDS=0 keeps one regime per exact count.
std::size_t round_regime_index(std::size_t lanes) {
    static const bool bands = envcfg::flag("STRIX_SERVE_ROUND_BANDS", true);
    if (!bands || lanes < 2U) return lanes;
    std::size_t width = 0;
    for (std::size_t v = lanes; v != 0U; v >>= 1U) ++width;
    return width * 2U + ((lanes >> (width - 2U)) & 1U);
}
constexpr std::uint32_t kColdLookups = 8, kColdProbe = 16;
bool cold_lookup_enabled() {
    static const bool on = envcfg::flag("STRIX_SERVE_COLD_LOOKUP", true);
    return on;
}  // every 64th gated round runs its drafts (premium re-measured)
// Cleanup while a contract violation (std::logic_error) is in flight: the lanes are retired either way, and a backend
// release failure inside the cleanup is dropped so that the contract error is the one rethrown.
template <class Cleanup>
void cleanup_keeping_contract_error(Cleanup&& cleanup) noexcept {
    try {
        cleanup();
    } catch (...) {
    }
}

// The most ids a request runs to: max_tokens, or the engine's context ceiling when that is lower.
std::uint64_t token_limit(const CohortRequest& r) {
    return r.context_tokens != 0 ? std::min(r.max_tokens, r.context_tokens) : r.max_tokens;
}
// The sampled id of a lane's final row: on the device when the backend samples there, else the host sampler over
// the row's final logits. Both record one decision in the sampler.
std::uint32_t sample_lane(CohortBackend& backend, std::uint32_t lane, TokenSampler& sampler, std::uint64_t position) {
    if (backend.samples_policy_on_device(sampler.policy())) return backend.sample_final(lane, sampler, position);
    return sampler.decide(backend.read_final_logits(lane), position, nullptr).token;
}
// The sampled id of row `row` of a lane's window (sampled drafts): decided as without a draft at its position.
std::uint32_t sample_window_row(CohortBackend& backend, std::uint32_t lane, std::uint32_t row, TokenSampler& sampler,
                                std::uint64_t position) {
    if (backend.samples_policy_on_device(sampler.policy())) return backend.sample_row(lane, row, sampler, position);
    return sampler.decide(backend.read_row_logits(lane, row), position, nullptr).token;
}

bool can_sample_round_drafts(const CohortBackend& backend, SampledAcceptance acceptance) {
    // A drafter can become ready only after the request binds its slot and prefills.
    return backend.reads_window_rows() &&
        (acceptance == SampledAcceptance::coupled || !backend.samples_on_device() || backend.samples_rejection_windows());
}

TokenDecision reject_or_sample_round_draft(CohortBackend& backend, std::uint32_t lane, std::uint32_t row,
    TokenSampler& sampler, std::uint64_t position, const std::uint32_t* draft) {
    const auto logits = backend.read_row_logits(lane, row);
    if (!draft) return sampler.decide(logits, position, nullptr);
    // The round API offers a chosen ID, independent of the target draws.
    // The confidence accompanying the ID is only for scheduling.
    constexpr double mass = 1.0;
    const TokenDraft proposal{position, *draft,
        make_token_distribution_from_probabilities(std::span(draft, 1U), std::span(&mass, 1U)), {}};
    return sampler.decide(logits, position, &proposal);
}
// The lane's counters of one request (CohortResult::lane_speculation): integers and booleans only.
struct LaneSpecCounts {
    std::uint64_t steps = 0, suspends = 0, resumes = 0;
};
std::string lane_speculation_receipt(const LaneSpeculator& sp, std::uint32_t lane, const LaneSpecCounts& counts) {
    // Every drafter's own passes (one drafter, or one per arm under the selector: an idle arm follows without passes).
    const auto& arbiter = sp.drafter().arbiter();
    std::uint64_t passes = 0, emitted = 0;
    for (const auto* d : sp.drafters()) {
        passes += d->stats().passes;
        emitted += d->stats().emitted;
    }
    const auto u = [](std::uint64_t v) { return std::to_string(v); };
    const auto b = [](bool v) { return std::string(v ? "true" : "false"); };
    const auto source = [&](spec::Source s) {
        const auto k = static_cast<std::size_t>(s);
        std::uint64_t n = 0, proposed = 0, accepted = 0;
        for (const auto* d : sp.drafters()) {
            n += d->stats().source_passes[k];
            proposed += d->stats().source_proposed[k];
            accepted += d->stats().source_accepted[k];
        }
        return "{\"passes\":" + u(n) + ",\"proposed\":" + u(proposed) + ",\"accepted\":" + u(accepted) + "}";
    };
    const auto* selector = sp.selector();
    const std::string arms = selector ? ",\"arms\":" + u(selector->size()) + ",\"switches\":" + u(selector->switches()) +
                                            ",\"selector\":\"" + spec::selector_receipt(*selector) + "\""
                                      : std::string();
    return "{\"lane\":" + u(lane) + ",\"steps\":" + u(counts.steps) + ",\"suspends\":" + u(counts.suspends) +
           ",\"resumes\":" + u(counts.resumes) + ",\"chained\":" + b(sp.chained()) + ",\"lookup_only\":" +
           b(sp.lookup_only()) + ",\"chain_starts\":" + u(sp.chain_starts()) + ",\"ready_false\":" +
           u(sp.ready_refusals()) + ",\"chain_null\":" + u(sp.chain_refusals()) + arms + ",\"passes\":" + u(passes) +
           ",\"emitted\":" + u(emitted) + ",\"model\":" + source(spec::Source::model) + ",\"lookup\":" +
           source(spec::Source::lookup) + ",\"serial\":" + source(spec::Source::serial) + ",\"episode_open\":" +
           b(arbiter.episode_open()) + ",\"episode_closed_loss\":" + b(arbiter.episode_loss_ms() >= 0.0) + "}";
}
const char* lane_cost_mode(LaneCostPolicy policy) {
    switch (policy) {
        case LaneCostPolicy::legacy: return "legacy";
        case LaneCostPolicy::measured: return "measured";
        case LaneCostPolicy::off: return "off";
        case LaneCostPolicy::exact: return "exact";
        case LaneCostPolicy::unqualified: return "unqualified";
    }
    return "unknown";
}
}  // namespace

void CohortBackend::prefill_group(std::span<const CohortPrompt> members) {
    for (const auto& m : members) prefill(m.lane, m.tokens, m.first);
}

void CohortBackend::verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                                        std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
    for (const auto& m : prompts) prefill(m.lane, m.tokens, m.first);
    if (!groups.empty()) verify(groups, tokens, top);
}

struct CohortDecoder::Lane {
    CohortRequest request;
    CohortResult result;
    std::uint64_t order = 0;
    std::uint64_t prompt_read = 0;  // prompt rows appended to the lane (the last prompt token is the first decode row)
    std::uint64_t position = 0;     // committed positions
    std::uint32_t pending = 0;      // next decode input
    unsigned overtakes = 0;
    double waited_ms = 0;
    std::uint64_t bytes = 0;
    std::unique_ptr<MtpContextDraft> drafter;
    bool draft_prompt_indexed = false;
    void index_draft_prompt() {
        // begin_cycle appends the pending row, which the split route holds back from prefill.
        const std::span<const std::uint32_t> prompt(request.prompt);
        drafter->reset(prompt.first(prompt.size() - (whole ? 0U : 1U)));
        draft_prompt_indexed = true;
    }
    // Cold context lookups (mixed_why): consecutive cycles whose lookup proposed nothing; at kColdLookups the lane
    // only observes (room 0: no index walk) except every kColdProbe-th step. STRIX_SERVE_COLD_LOOKUP=0 is the off switch.
    std::uint32_t empty_lookups = 0;
    std::shared_ptr<TokenSampler> sampler;  // a sampled request's sampler (shared with the backend: bind_sampler)
    bool sampled_drafts = false;  // a sampled lane that takes device drafts (CohortConfig::sampled_drafts)
    bool pass_selects = false;    // the backend runs the lane's selection inside its forwards (bind_selection)
    // Lone-lane speculation (CohortConfig::lane_speculation): the lane's speculator, made at its first speculator step
    // and kept for the request (suspended while the lane takes the round), and the ids it emitted that the context
    // drafter has not seen yet (fed to it when the lane takes the round again), after the pending token spec_anchor.
    std::unique_ptr<LaneSpeculator> speculator;
    std::vector<std::uint32_t> spec_unseen;
    std::uint32_t spec_anchor = 0;
    bool spec_lookup_only = false;  // counted in lane_speculation_lookup_only
    std::uint64_t spec_steps = 0, spec_suspends = 0, spec_resumes = 0;  // this request's (CohortResult::lane_speculation)
    std::uint64_t resident_draft_steps = 0U;
    std::vector<double> tried, kept;  // kept histogram per draft row index: rows the target verified / kept
    std::uint32_t last_draft_depth = 0U;
    std::uint64_t prompt_start = 0;   // prompt rows restored at admission (a group member starts from 0 only)
    bool decoded = false;             // a decode pass ran since the prompt finished (burst follow-up group rule)
    bool whole = false;               // the backend's prefill reads the whole prompt and emits the first id
    bool first_due = false;           // whole prompt restored: the first id is due from the restored last row
    bool riding = false;              // the prompt is served inside decode forwards (CohortConfig::forward_prompts)
    std::uint64_t prefix_checked_at = 0U;
    bool home_read = false;           // the shared KV home saw the lane's prompt boundary (CohortLaneHome::prompt_read)
    // CohortConfig::burst_prefix_rows: the shared boundary a waiting request restores (0 = none) and whether the lane
    // reached it (checkpoint handed to the home, or the lane read past it in one pass).
    std::uint64_t share_at = 0;
    bool share_done = false;
    struct PromptReplay {
        std::size_t rows;
        CohortPrefillScope scope;
    };
    std::vector<PromptReplay> prompt_replay;

    // Bounded slices (prompt_slice_decoding): the rows [region_start, region_end) the unbounded schedule passes in one
    // call and the end of the backend chunk being read (prompt_read units).
    std::uint64_t region_start = 0, region_end = 0, chunk_end = 0;
    [[nodiscard]] std::uint64_t prompt_left() const {
        return request.prompt.size() - (whole ? 0U : 1U) - prompt_read;
    }
    [[nodiscard]] bool needs_prefix_checkpoint() const {
        return !share_done && prompt_read < share_at;
    }
};

// One regime of CohortConfig::round_arms: the selector of rounds with the same decoding lane count.
struct CohortDecoder::RoundRegime {
    struct MixedCosts {
        std::vector<double> verify_ms;
        double row_ms = -1.0;

        void observe(std::uint32_t rows, std::uint32_t lanes, double ms) {
            if (!(ms > 0.0) || !std::isfinite(ms)) return;
            if (verify_ms.size() < rows) verify_ms.resize(rows);
            auto& wall = verify_ms[rows - 1U];
            wall = wall > 0.0 ? wall + 0.25 * (ms - wall) : ms;
            const double plain = verify_ms[lanes - 1U];
            if (rows > lanes && plain > 0.0) {
                const double extra_ms = std::max(0.0, ms - plain) / static_cast<double>(rows - lanes);
                row_ms = row_ms >= 0.0 ? row_ms + 0.25 * (extra_ms - row_ms) : extra_ms;
            }
        }
    };
    explicit RoundRegime(const spec::ArmSelectorConfig& config) : selector(config) {}
    spec::ArmSelector selector;
    std::size_t kind[3] = {spec::ArmSelector::kNone, spec::ArmSelector::kNone, spec::ArmSelector::kNone};
    // Draft premium (mixed_why): the measured wall of this regime's plain rounds (no draft row) and drafted rounds
    // (draft rows verified in the backend's multi-row pass, which may run a different, slower route than the plain
    // round, e.g. eager instead of a captured graph). A round buys its draft rows only when their expected extra tokens,
    // priced at the plain round's ms per token, pay for the premium (drafted - plain); every reprobe-th stripped round
    // runs drafted anyway so the premium follows the backend. Scheduling only: ids stay the target's (EXACT holds).
    double plain_ms = 0.0, drafted_ms = 0.0;
    // The arm selector shares neighbouring occupancies; the physical width
    // prices are specific to the exact lane count and context band.
    std::map<std::pair<std::size_t, std::size_t>, MixedCosts> mixed_costs;
    std::uint32_t plain_n = 0, drafted_n = 0, stripped_run = 0;
};

// One regime of LaneSpeculation::select_by_live: the selector of steps with the same live lane count.
struct CohortDecoder::LaneRegime {
    explicit LaneRegime(const CohortConfig::LaneSpeculation& config) : selector(config.selector) {
        if (config.batch_verify && !config.plain_incumbent) {
            lanes = selector.add("lanes");
            round = selector.add("round");
        } else {
            round = selector.add("round");
            lanes = selector.add("lanes");
        }
    }
    spec::ArmSelector selector;
    std::size_t round = spec::ArmSelector::kNone, lanes = spec::ArmSelector::kNone;
};

std::string CohortDecoder::lane_select_receipt(std::uint32_t live) const {
    if (live >= lane_regimes_.size() || !lane_regimes_[live]) return {};
    return spec::selector_receipt(lane_regimes_[live]->selector);
}

std::string CohortDecoder::round_arms_receipt(std::uint32_t lanes) const {
    const auto index = round_regime_index(lanes);
    if (index >= round_regimes_.size() || !round_regimes_[index]) return {};
    return spec::selector_receipt(round_regimes_[index]->selector);
}

struct CohortDecoder::StepScratch {
    const bool lazy_context_draft = env_flag_default_on("STRIX_SERVE_LAZY_CONTEXT_DRAFT");
    struct PreparedDecode {
        CohortGroup group;
        CohortSample sample;
        std::uint64_t step = 0;
        std::uint64_t emitted = 0;
        std::uint64_t remaining = 0;
        std::uint64_t room_positions = 0;
    };
    struct DecodeLane {
        const PreparedDecode* prepared = nullptr;
        std::vector<std::uint32_t> drafts, chosen;
        std::vector<float> accept;
        std::optional<spec::BlockSpeculator::Offer> offer;
        spec::Block offered_block;
        std::string refused;
        std::size_t device_rows = 0;  // leading device-draft rows (context rows follow them)
    };
    struct Receipts {
        std::vector<std::unique_ptr<MtpSelectionReceipt>>& storage;
        ~Receipts() { storage.clear(); }
    };

    explicit StepScratch(std::size_t lanes, bool supports_overlap)
        : lookahead(supports_overlap && env_flag_default_on("STRIX_SERVE_ASYNC_DECODE") ? lanes : 0U), decode(lanes) {}

    std::vector<std::pair<Lane*, std::string>> done;
    std::vector<std::uint32_t> decode_ids;  // the lanes that take the round (not a speculator step)
    std::vector<StepLane> step_lanes;
    StepPlan plan;
    bool decode_due_after_prefill = false;
    std::vector<std::uint64_t> group;
    std::vector<std::uint32_t> others;
    std::vector<GroupCandidate> candidates;
    std::vector<CohortPrompt> members;
    std::vector<Lane*> run;
    std::vector<char> ride;              // per lane: its prompt rides in this step's decode forward
    std::vector<CohortPrompt> riders;    // the prompt pieces of this step's decode forward
    std::vector<Lane*> rider_run;        // their lanes
    // The current bank stays readable through decision while the GPU callback fills the next one.
    std::vector<std::array<PreparedDecode, 2>> lookahead;
    std::vector<DecodeLane> decode;
    std::vector<LaneDemand> demands;
    std::vector<std::uint32_t> device;
    std::vector<double> device_p, acc, device_acc;
    std::vector<CohortSampleWindow> sample_windows;
    std::vector<std::uint32_t> sampled_windows, commit_terminal;
    std::vector<std::uint32_t> rooms, bounded_rooms;       // each decoding lane's draft room this round
    std::vector<ProposalDepthLane> proposal_depth_lanes;
    ProposalDepthPlanner proposal_depth;
    // Exact decoding width, context band, verify budgets and depth limit.
    std::map<std::tuple<std::size_t, std::size_t, std::uint32_t, std::uint32_t, std::uint32_t>, spec::RoundDepth> draft_depths;
    std::vector<std::uint32_t> round_emitted;  // round arms: one entry per id the round emitted
    std::vector<CohortChainDraft> chain_jobs;
    std::vector<CohortProposal> proposals;  // the round's device proposal (CohortBackend::propose_round)
    std::vector<CohortSample> samples;      // the round's sampled lanes (CohortBackend::sample_round)
    std::vector<std::uint32_t> sampled;     // per decoding lane: index into samples + 1 (0 = not a round sample)
    std::vector<std::span<const std::uint32_t>> stops;
    std::vector<std::uint32_t> greedy_keep, resident_usable;
    RowPlanner row_planner;
    NativeLaneDecoder native_lane;
    std::unique_ptr<NativeLaneDraftPolicy> native_draft;
    std::vector<std::unique_ptr<MtpSelectionReceipt>> receipts;
};

std::uint32_t lane_speculation_max_live(std::uint32_t configured) {
    return envcfg::number<std::uint32_t>("STRIX_SERVE_LANE_SPEC_MAX_LIVE", configured, 1U, 4096U);
}

std::uint32_t lane_spec_regime_max_live() { return lane_speculation_max_live(kLaneSpecRegimeMaxLive); }

bool lane_spec_switch(const char* setting, bool drafts_available) {
    return envcfg::flag(setting, drafts_available);
}

bool lane_spec_by_regime(const char* setting) {
    const char* value = envcfg::text(setting);
    return value == nullptr || *value == '\0';
}

void apply_lane_spec_regime(CohortConfig& config) {
    const auto regime = lane_spec_regime_max_live();
    config.lane_speculation.max_live = std::min(config.lane_speculation.max_live, regime);
    if (config.max_draft != 0U) cap_draft_by_live(config.max_draft_by_live, regime, config.max_draft);
}

void cap_draft_by_live(std::vector<std::uint32_t>& by_live, std::uint32_t max_live, std::uint32_t cap) {
    if (max_live == 0U) throw std::invalid_argument("lane speculation regime: max_live must be at least 1");
    if (by_live.empty()) by_live.assign(max_live, cap);
    else by_live.resize(max_live, by_live.back());  // the last entry covered the widths it now spells out
    by_live.push_back(0U);
}

bool unified_token_budget_enabled(bool enabled_by_default) {
    return envcfg::flag("STRIX_SERVE_UNIFIED_TOKEN_BUDGET", enabled_by_default);
}

CohortDecoder::CohortDecoder(CohortBackend& backend, CohortConfig config) : backend_(backend), config_(std::move(config)) {
    config_.prompt_order = static_cast<PromptOrder>(envcfg::choice(
        "STRIX_SERVE_PROMPT_ORDER", {"short-class", "shortest", "longest"}, static_cast<int>(config_.prompt_order)));
    config_.prompt_group.route_lookahead = envcfg::number<std::uint32_t>("STRIX_SERVE_PREFILL_ROUTE_LOOKAHEAD",
        config_.prompt_group.route_lookahead, 0U, 64U);
    // Each running lane holds one certain row in the logical round.
    config_.unified_token_budget = unified_token_budget_enabled(config_.unified_token_budget);
    mixed_prompt_admission_ = config_.unified_token_budget &&
        envcfg::flag("STRIX_SERVE_MIXED_PROMPT_ADMISSION", true, EnvFlagMatch::exact);
    config_.adaptive_prefill = config_.unified_token_budget && config_.adaptive_prefill &&
        envcfg::flag("STRIX_SERVE_ADAPTIVE_PREFILL", true, EnvFlagMatch::exact);
    const auto limits = resolve_cohort_step_limits(config_.unified_token_budget,
        {config_.max_num_batched_tokens, config_.max_num_seqs});
    config_.max_num_batched_tokens = limits.tokens;
    config_.max_num_seqs = limits.sequences;
    const auto n = limits.slots(std::min(backend_.lanes(), backend_.rows_per_round()));
    if (!std::isfinite(config_.admission_max_wait_ms) || config_.admission_max_wait_ms < 0.0)
        throw std::invalid_argument("cohort decoder: admission age must be finite and nonnegative");
    if (n == 0) throw std::invalid_argument("cohort decoder: backend has no lanes");
    if (config_.position_page_rows == 0U)
        throw std::invalid_argument("cohort decoder: page row count must be positive");
    validate_prompt_pieces(config_, backend_.prompt_piece_rule(),
                           config_.prompt_slice_decoding != 0U ? backend_.prompt_call_chunk(config_.prompt_slice) : 0U);
    // STRIX_SERVE_LANE_SPEC_MAX_LIVE=<n>: lane speculation only while at most n lanes are live (unset keeps the
    // engine's value). The A/B switch of the measured regime; scheduling only, the ids stay the target's choice.
    auto& lane_spec = config_.lane_speculation;
    if (lane_spec.cost_policy == LaneCostPolicy::measured && config_.exact_schedule)
        lane_spec.cost_policy = LaneCostPolicy::exact;
    if (lane_spec.cost_policy != LaneCostPolicy::legacy && lane_spec.cost_policy != LaneCostPolicy::measured)
        lane_spec.max_live = 1U;
    if (const auto live = lane_spec.cost_policy == LaneCostPolicy::legacy
            ? lane_speculation_max_live(lane_spec.max_live) : lane_spec.max_live;
        live != lane_spec.max_live) {
        config_.lane_speculation.max_live = live;
        std::fprintf(stderr, "cohort decoder: lane speculation max_live %u (STRIX_SERVE_LANE_SPEC_MAX_LIVE)\n", live);
    }
    if (config_.lane_speculation.enabled) lane_spec_rows_ = validate_lane_speculation(backend_, config_.lane_speculation);
    if (lane_spec.model_only || lane_spec.cost_policy != LaneCostPolicy::legacy) config_.context_draft = false;
    if (lane_spec.cost_policy != LaneCostPolicy::legacy) {
        std::fprintf(stderr, "strix-lane-cost/v1 mode=%s max_live=%u max_window_rows=%u max_pass_rows=%u\n",
                     lane_cost_mode(lane_spec.cost_policy), lane_spec.max_live,
                     lane_spec_rows_, backend_.max_batch_verify_rows());
    }
    // the engine's burst admission data, or the A/B switch (0 = off, 1 = on); scheduling only
    config_.burst_admission =
        env_number<unsigned>("STRIX_SERVE_BURST_ADMISSION", config_.burst_admission ? 1U : 0U, 0U, 1U) != 0U;
    // the engine's burst prefix sharing data, or the A/B switch (0 = off; rows otherwise); scheduling only
    config_.burst_prefix_rows = env_number<std::uint32_t>("STRIX_SERVE_BURST_PREFIX_ROWS", config_.burst_prefix_rows, 0U,
                                                          std::numeric_limits<std::uint32_t>::max());
    if (config_.burst_prefix_rows != 0U && config_.burst_prefix_align == 0U) config_.burst_prefix_align = 1U;
    // EXACT: no schedule choice from measured wall time (CohortConfig::exact_schedule). Cleared before the A/B
    // switches below, so an explicit =1 still forces a selector for a measurement.
    if (config_.exact_schedule) {
        config_.lane_speculation.select_by_live = false;
        config_.adaptive_draft_depth = false;
        config_.price_mixed_rows = false;
    }
    // the engine's select-by-live data, or the A/B switch (0 = off, 1 = on); scheduling only
    config_.lane_speculation.select_by_live =
        env_number<unsigned>("STRIX_SERVE_LANE_SELECT_BY_LIVE", config_.lane_speculation.select_by_live ? 1U : 0U, 0U,
                             1U) != 0U;
    const auto uniform_verify = env_number<unsigned>("STRIX_SERVE_UNIFORM_VERIFY_WINDOWS",
        config_.uniform_verify_windows ? 1U : 0U, 0U, 1U);
    config_.uniform_verify_windows = uniform_verify != 0U && backend_.max_batch_verify_rows() > 1U;
    config_.adaptive_draft_depth = envcfg::flag("STRIX_SERVE_ADAPTIVE_DRAFT_DEPTH", config_.adaptive_draft_depth);
    if (config_.deterministic_mixed_rounds) {
        // A wall-clock choice can change the physical target pass and thereby
        // the next ID. Keep the admitted draft arm and price rows from the
        // fixed prior. Acceptance can still adjust each lane's draft depth.
        config_.lane_speculation.select_by_live = false;
        config_.adaptive_draft_depth = false;
        config_.price_mixed_rows = false;
        config_.round_arms.enabled = false;
        config_.learn_cost = false;
    }
    config_.dynamic_draft_depth = dynamic_draft_depth_enabled(config_.dynamic_draft_depth);
    config_.resident_drafts_with_lookup = config_.resident_drafts_with_lookup &&
        envcfg::flag("STRIX_SERVE_RESIDENT_DRAFT_OVER_LOOKUP", true, EnvFlagMatch::exact);
    config_.device_greedy_prefix = envcfg::flag("STRIX_SERVE_DEVICE_GREEDY_PREFIX",
        config_.device_greedy_prefix || backend_.prefers_device_greedy_prefix());
    const bool live_weights = backend_.live_decode_weight_routes();
    const bool stable_prompt_kv = backend_.supports_decode_independent_prompt_kv();
    if (!config_.lane_home && envcfg::flag("STRIX_SERVE_KV_PREEMPTION", true, EnvFlagMatch::exact)) {
        if (!live_weights && backend_.supports_kv_recompute()) kv_replay_ = KvReplay::full;
        else if (stable_prompt_kv) kv_replay_ = KvReplay::prompt;
    }
    if (!config_.lane_home && (!live_weights || stable_prompt_kv) && paged_prefix_enabled() &&
        backend_.paged_kv_block_rows() == attn::kv_grouped_rows::prefix_page_rows &&
        config_.prompt_slice % attn::kv_grouped_rows::prefix_page_rows == 0U) {
        if (const auto bytes = backend_.paged_prefix_budget(); bytes != 0U)
            paged_prefix_home_ = std::make_unique<ConversationLaneCache>(
                backend_, bytes, config_.prompt_slice, ConversationLaneCache::Storage::paged);
    }
    lanes_.resize(n);
    step_scratch_ = std::make_unique<StepScratch>(n, backend_.supports_decode_overlap());
    if (config_.make_native_draft_policy) step_scratch_->native_draft = config_.make_native_draft_policy();
}

void validate_prompt_pieces(const CohortConfig& config, PromptPieceRule rule, std::uint64_t slice_first_chunk) {
    if (const std::uint32_t busy = config.prompt_slice_decoding; busy != 0U) {
        if (!rule.cuttable())
            throw std::invalid_argument("cohort decoder: bounded prompt slices need the backend's piece rule");
        if (busy >= config.prompt_slice)
            throw std::invalid_argument("cohort decoder: the decoding slice must be smaller than the prompt slice");
        if (std::uint64_t{busy} / rule.align * rule.align <= 2ULL * rule.short_rows + rule.align)
            throw std::invalid_argument("cohort decoder: the decoding slice is too short for the backend's piece rule");
        if (slice_first_chunk != config.prompt_slice)
            throw std::invalid_argument("cohort decoder: bounded prompt slices need the prompt slice to be one backend chunk");
    }
    if (!std::isfinite(config.prompt_gap_ms) || !std::isfinite(config.prompt_pass_fixed_ms) ||
        config.prompt_gap_ms < 0.0 || config.prompt_pass_fixed_ms < 0.0)
        throw std::invalid_argument("cohort decoder: the prompt gap and pass cost must be finite and nonnegative");
    if (!std::isfinite(config.prompt_share) || config.prompt_share < 0.0)
        throw std::invalid_argument("cohort decoder: the prompt share must be finite and nonnegative");
    if (config.prompt_gap_ms > 0.0 && config.prompt_slice_decoding == 0U)
        throw std::invalid_argument("cohort decoder: gap-bounded pieces need prompt_slice_decoding (the first piece)");
}

CohortDecoder::~CohortDecoder() = default;

void bind_mixed_service(CohortConfig& config, MixedServicePieces pieces, PromptPieceRule rule, std::uint64_t chunk) {
    config.prompt_slice_decoding = mixed_service_piece_rows(pieces, rule, chunk);
    if (config.prompt_slice_decoding != 0U) config.prompt_share = pieces.prompt_share;
    config.prompt_share = env_number<double>("STRIX_SERVE_PROMPT_SHARE", config.prompt_share, 0.0, 1.0e6);
    config.trace_steps = config.trace_steps || env_flag_default_off("STRIX_SERVE_STEP_TRACE");
}

std::uint64_t CohortDecoder::piece_rows(Lane& l, std::uint64_t want, std::uint32_t full_slice, bool bounded,
                                        bool priced, bool& over) {
    over = false;
    const std::uint64_t left = l.prompt_left();
    if (l.prompt_read >= l.region_end) {
        // A region starts: the rows the unbounded schedule passes in ONE call from here, and its first backend chunk.
        const std::uint64_t region = prompt_slice_rows(full_slice, full_slice, left, backend_.prompt_tail_rows());
        const std::uint64_t first = backend_.prompt_call_chunk(region);
        if (first == 0U || first > region) throw std::logic_error("cohort decoder: backend chunk outside its call");
        // piece_rows tracks at most two chunks per call (the slice and a remainder the backend runs on its own)
        if (const std::uint64_t second = region - first; second != 0U && backend_.prompt_call_chunk(second) != second)
            throw std::logic_error("cohort decoder: a prefill call of more than two backend chunks");
        l.region_start = l.prompt_read;
        l.region_end = l.prompt_read + region;
        l.chunk_end = l.prompt_read + first;
    } else if (l.prompt_read >= l.chunk_end) {
        l.chunk_end = l.region_end;  // the region's second chunk (a remainder the backend runs on its own)
    }
    if (priced) {
        // A priced grant (gap pieces beside a decoding lane) bounds the ACTUAL chunk: the largest bit-safe cut within
        // the grant, an absorbed tail included (64 + 8 under 64 -> 64, then 8); only when no cut fits, the smallest
        // bit-safe piece, recorded as an overshoot. The chunk's own end is a cut point, so a piece is ONE backend pass.
        const PromptPieceChoice c = prompt_piece_within(l.chunk_end - l.prompt_read, want, backend_.prompt_piece_rule());
        over = c.over;
        return c.rows;
    }
    if (l.prompt_read == l.region_start && want >= std::min<std::uint64_t>(left, full_slice))
        // the unbounded call itself; beside a decoding lane only its first chunk: the grant priced one backend pass,
        // and the remainder (a chunk the backend runs on its own) is the next call, after a decode round
        return (bounded ? l.chunk_end : l.region_end) - l.prompt_read;
    return prompt_piece_rows(l.chunk_end - l.prompt_read, want, full_slice, backend_.prompt_piece_rule());
}

double CohortDecoder::now_ms() {
    if (fake_clock_ms_ > 0) return fake_now_ += fake_clock_ms_;
    using Clock = std::chrono::steady_clock;
    static const auto origin = Clock::now();
    return std::chrono::duration<double, std::milli>(Clock::now() - origin).count();
}

std::optional<std::uint64_t> CohortDecoder::reserved_bytes(const CohortRequest& r) const {
    const bool may_draft = !token_sampling_enabled(r.sampling) ||
        (config_.sampled_drafts && (can_sample_round_drafts(backend_, r.sampler_options.acceptance) ||
                                   (config_.lane_speculation.enabled && backend_.resident_draft_available(true))));
    const std::uint64_t positions = r.prompt.size() + token_limit(r) + 1U + (may_draft ? config_.max_draft : 0U);
    if (config_.position_page_bytes != 0U)
        return cohort_lane_bytes(positions, config_.position_page_rows, config_.position_page_bytes, config_.lane_bytes);
    return cohort_lane_bytes(positions, 1U, config_.position_bytes, config_.lane_bytes);
}

void CohortDecoder::submit(CohortRequest request) {
    Waiting w;
    w.submit_ms = now_ms();
    w.order = order_++;
    std::string error;
    if (backend_.prefill_emits_first() ? request.prompt.empty() : request.prompt.size() < 2)
        error = backend_.prefill_emits_first() ? "prompt needs at least 1 token" : "prompt needs at least 2 tokens";
    else if (request.max_tokens == 0) error = "max_tokens must be at least 1";
    else if (request.context_tokens != 0 &&
             (request.prompt.size() > backend_.max_positions() ||  // the ceiling's last id is never a row
              request.context_tokens - 1U > backend_.max_positions() - request.prompt.size()))
        error = "context ceiling longer than a lane";
    else if (request.context_tokens == 0 &&
             (request.max_tokens > backend_.max_positions() ||
              request.prompt.size() > backend_.max_positions() - request.max_tokens)) error = "request longer than a lane";
    else if (request.sampling.temperature != 0.0F) {
        try {
            validate_token_sampling_policy(request.sampling);
            if (!backend_.supports_final_logits() && !backend_.samples_policy_on_device(request.sampling))
                error = "temperature: this cohort backend cannot read final logits";
        } catch (const std::invalid_argument& ex) {
            error = ex.what();
        }
    }
    if (error.empty() && request.selection) {
        if (token_sampling_enabled(request.sampling)) error = "selection: sampled requests with a selection policy are not served by the cohort";
        else if (request.selection_reads_logits && !backend_.supports_final_logits())
            error = "selection: this cohort backend cannot read final logits";
    }
    if (error.empty() && config_.memory_budget != 0U) {
        const auto bytes = reserved_bytes(request);
        if (!bytes || *bytes > config_.memory_budget) error = "request exceeds the memory budget";
        else w.bytes = *bytes;
    }
    if (!error.empty()) {
        CohortResult r;
        r.id = request.id;
        r.error = std::move(error);
        r.submit_ms = r.done_ms = w.submit_ms;
        finished_.push_back(std::move(r));
        return;
    }
    w.request = std::move(request);
    waiting_.push_back(std::move(w));
}

void CohortDecoder::control(std::span<const std::uint32_t> words) { backend_.control(words); }

std::uint32_t max_draft_for_live(const CohortConfig& config, std::uint32_t live) noexcept {
    return spec::draft_depth_for_lanes(config.max_draft_by_live, live, config.max_draft);
}

bool CohortDecoder::idle() const noexcept { return waiting_.empty() && live() == 0; }

std::uint32_t CohortDecoder::live() const noexcept {
    std::uint32_t n = 0;
    for (const auto& l : lanes_) n += l ? 1U : 0U;
    return n;
}

std::vector<CohortResult> CohortDecoder::take_finished() { return std::exchange(finished_, {}); }

void CohortDecoder::timeline(std::string_view kind, const Lane& lane, std::uint64_t rows, double start_ms,
                             double duration_ms) noexcept {
    if (!config_.timeline) return;
    try {
        config_.timeline({kind, ++timeline_sequence_, lane.request.id, steps_, lane.result.lane, rows,
                          start_ms, duration_ms});
    } catch (...) {} // diagnostics cannot fail a request
}

double CohortDecoder::timeline_now_ms() {
    if (!config_.timeline) return 0.0;
    return fake_clock_ms_ > 0.0 ? fake_now_ : now_ms();
}

bool CohortDecoder::burst_prefix_wait(const CohortRequest& request) {
    if (paged_prefix_home_) {
        // The producer uses its ordinary prefill plan. If it passes the
        // checkpoint in a larger pass, the follower is released cold.
        for (const auto& lane : lanes_) {
            if (!lane || lane->prompt_left() == 0U || lane->prompt_read >= config_.prompt_slice) continue;
            if (paged_prefix_home_->common_checkpoint(request, lane->request) != 0U)
                return !paged_prefix_home_->has_paged_prefix(request);
        }
        return false;
    }
    // the cut is a piece end of the unbounded schedule only (bounded slices keep their own chunk bookkeeping)
    if (config_.burst_prefix_rows == 0U || config_.lane_home == nullptr || config_.prompt_slice_decoding != 0U ||
        !request.reuse || request.turn || request.prompt.size() < 2U)
        return false;
    const std::uint64_t align = std::max<std::uint32_t>(config_.burst_prefix_align, 1U);
    const auto& p = request.prompt;
    for (auto& slot : lanes_) {
        if (!slot) continue;
        Lane& l = *slot;
        if (l.share_done || l.riding || !l.request.retain || l.request.turn) continue;
        const auto& q = l.request.prompt;
        // the rows both prompts share, leaving each its last prompt token, cut down to the alignment
        const std::size_t limit = std::min(p.size(), q.size()) - 1U;
        std::size_t shared = 0;
        while (shared < limit && p[shared] == q[shared]) ++shared;
        const std::uint64_t boundary = shared / align * align;
        if (boundary < config_.burst_prefix_rows || boundary <= l.prompt_start) continue;
        if (l.share_at == 0U) {
            if (l.prompt_read > boundary) continue;  // read past it already: nothing to hand over
            l.share_at = boundary;
        }
        if (boundary >= l.share_at) return true;  // its checkpoint at share_at matches this prompt
    }
    return false;
}

bool CohortDecoder::preempt_waiter(bool slots_full) {
    if (kv_replay_ == KvReplay::none || waiting_.empty()) return false;
    const auto& head = waiting_.front();
    const auto free_bytes = config_.memory_budget == 0U ? head.bytes : config_.memory_budget - used_bytes_;
    const auto need = head.bytes > free_bytes ? head.bytes - free_bytes : 0U;
    const bool aged = head.skips >= kMaxQueueOvertakes ||
        (config_.admission_max_wait_ms > 0.0 && now_ms() - head.submit_ms >= config_.admission_max_wait_ms);
    if (need == 0U && (!slots_full || !aged)) return false;

    std::vector<std::uint32_t> victims;
    for (std::uint32_t slot = 0U; slot < lanes_.size(); ++slot) {
        const auto* lane = lanes_[slot].get();
        // A decode suffix may span multiple weight images. Only evict a
        // prompt-only lane if the backend cannot replay the whole suffix.
        if (lane && lane->order > head.order && lane->prompt_start == 0U && lane->prompt_read > 0U &&
            !lane->sampler && !lane->request.selection && !lane->request.turn && !lane->riding &&
            (kv_replay_ == KvReplay::full || (lane->position == lane->prompt_read && lane->request.traits.empty())))
            victims.push_back(slot);
    }
    // Older requests can displace younger ones. The same two requests
    // cannot evict each other, and a slot or the whole byte deficit must fit.
    std::ranges::sort(victims, [&](std::uint32_t a, std::uint32_t b) {
        const auto& left = *lanes_[a];
        const auto& right = *lanes_[b];
        return left.position == right.position ? left.order > right.order : left.position < right.position;
    });
    std::uint64_t released = 0U;
    std::size_t count = 0U;
    while (count < victims.size() && (released < need || (slots_full && count == 0U)))
        released += lanes_[victims[count++]]->bytes;
    if (count == 0U || released < need) return false;

    for (const auto slot : std::span(victims).first(count)) {
        auto& lane = *lanes_[slot];
        waiting_.emplace_back();
        try {
            if (lane.speculator) lane.speculator->suspend();
            lane.speculator.reset();  // its backend slot is part of the binding
            backend_.release(slot);
        } catch (...) {
            waiting_.pop_back();
            throw;
        }
        auto& paused = waiting_.back();
        timeline("preempt", lane, lane.position, timeline_now_ms());
        paused.request = std::move(lane.request);
        paused.order = lane.order;
        paused.bytes = lane.bytes;
        paused.submit_ms = lane.result.submit_ms;
        used_bytes_ -= lane.bytes;
        ++preemptions_;
        if (config_.trace_steps)
            std::fprintf(stderr, "cohort preempt request=%llu slot=%u rows=%llu\n",
                         static_cast<unsigned long long>(lane.result.id), slot,
                         static_cast<unsigned long long>(lane.position));
        paused.suspended = std::move(lanes_[slot]);
    }
    waiting_.front().preemption_granted = true;
    return true;
}

void CohortDecoder::recompute_lane(std::uint32_t slot, Lane& lane) {
    const auto prompt = std::span<const std::uint32_t>(lane.request.prompt);
    std::size_t position = 0U;
    for (const auto& piece : lane.prompt_replay) {
        backend_.prefill_request(slot, prompt.subspan(position, piece.rows), position == 0U, piece.scope);
        position += piece.rows;
    }
    if (position != lane.prompt_read)
        throw std::logic_error("cohort decoder: incomplete prompt replay");
    if (lane.whole && !lane.result.ids.empty() && backend_.prefill_top(slot) != lane.result.ids.front())
        throw std::runtime_error("cohort decoder: recomputed prefill ID differs from the delivered ID");

    const auto emitted = std::span<const std::uint32_t>(lane.result.ids);
    const auto token = [&](std::size_t row) {
        return row < prompt.size() ? prompt[row] : emitted[row - prompt.size()];
    };
    if (lane.position < position || (lane.position > position &&
        lane.position >= prompt.size() && lane.position - prompt.size() >= emitted.size()))
        throw std::logic_error("cohort decoder: incomplete decode replay");
    const bool chunked = envcfg::flag("STRIX_SERVE_CHUNKED_KV_RECOMPUTE", true, EnvFlagMatch::exact);
    const auto limits = CohortStepLimits{config_.max_num_batched_tokens, config_.max_num_seqs};
    const auto capacity = chunked ? limits.rows(std::min(backend_.rows_per_forward(), backend_.max_window(slot))) : 1U;
    const auto width = static_cast<std::size_t>(std::max(capacity, 1U));
    std::vector<std::uint32_t> input(std::min(width, static_cast<std::size_t>(lane.position - position)));
    std::vector<std::uint32_t> picks(input.size());
    // The prompt pieces retain their original numerical route. Refill the known decode suffix
    // through the target window, keeping the pending input just outside the committed frontier.
    while (position < lane.position) {
        const auto count = std::min(input.size(), static_cast<std::size_t>(lane.position - position));
        const auto keep = static_cast<std::uint32_t>(count);
        for (std::size_t row = 0; row < count; ++row) input[row] = token(position + row);
        const CohortGroup group{slot, keep, false, lane.order + 1U, position, 0U, CohortOutput::greedy};
        backend_.verify(std::span(&group, 1U), std::span(input).first(count), std::span(picks).first(count));
        for (std::size_t row = 0; row < count; ++row) {
            if (picks[row] != token(position + row + 1U)) {
                backend_.discard_verify();
                throw std::runtime_error("cohort decoder: recomputed decode ID differs from the delivered ID");
            }
        }
        backend_.commit(std::span(&keep, 1U));
        position += count;
    }
    recomputed_kv_rows_ += position;
    if (config_.trace_steps)
        std::fprintf(stderr, "cohort recompute request=%llu slot=%u rows=%zu\n",
                     static_cast<unsigned long long>(lane.request.id), slot, position);
    timeline("recompute", lane, position, timeline_now_ms());
}

// Join at the step boundary using the configured queue policy, while a lane is free and the
// reserved bytes fit. An aged request that does not fit blocks younger ones (no starvation by smaller requests).
void CohortDecoder::admit() {
    std::erase_if(waiting_, [&](const Waiting& w) {
        if (!w.request.cancelled || !w.request.cancelled()) return false;
        CohortResult r = w.suspended ? std::move(w.suspended->result) : CohortResult{};
        r.id = w.request.id;
        r.submit_ms = w.submit_ms;
        r.done_ms = now_ms();
        r.cancelled = true;
        r.finish = "cancelled";
        finished_.push_back(std::move(r));
        return true;
    });
    while (!waiting_.empty()) {
        auto free = std::find_if(lanes_.begin(), lanes_.end(), [](const auto& l) { return !l; });
        if (free == lanes_.end()) {
            if (preempt_waiter(true)) continue;
            return;
        }
        const auto fits = [&](Waiting& w) {
            if (!w.suspended && burst_prefix_wait(w.request)) {
                if (!w.share_wait) ++burst_prefix_waits_;
                w.share_wait = true;
                return false;
            }
            return config_.memory_budget == 0U || w.bytes <= config_.memory_budget - used_bytes_;
        };
        const auto policy = waiting_.front().preemption_granted ||
            (config_.admission_max_wait_ms > 0.0 && now_ms() - waiting_.front().submit_ms >= config_.admission_max_wait_ms)
            ? QueueSelection::fifo : config_.admission;
        const std::size_t pick = select_waiting(
            waiting_, policy, [](const Waiting& w) { return w.request.prompt.size(); },
            [](Waiting& w) -> unsigned& { return w.skips; }, waiting_.size(), fits);
        if (pick >= waiting_.size()) {
            ++admission_blocked_;
            if (preempt_waiter(false)) continue;
            return;
        }
        const bool resumed = waiting_[pick].suspended != nullptr;
        auto lane = resumed ? std::move(waiting_[pick].suspended) : std::make_unique<Lane>();
        Waiting w = std::move(waiting_[pick]);
        waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(pick));
        lane->request = std::move(w.request);
        const auto& request = lane->request;
        if (!resumed && (request.reuse || config_.lane_home)) {
            std::pair<std::uint64_t, unsigned> best{};
            for (auto slot = free; slot != lanes_.end(); ++slot) {
                if (*slot) continue;
                const auto index = static_cast<std::uint32_t>(slot - lanes_.begin());
                const auto rows = !request.reuse ? 0U : config_.lane_home
                    ? config_.lane_home->resident_prefix_rows(index, request)
                    : backend_.resident_prefix_rows(index, request.prompt, request.traits);
                const auto priority = config_.lane_home ? config_.lane_home->idle_lane_priority(index) : 0U;
                const auto rank = std::pair{rows, priority};
                if (rank > best) {
                    best = rank;
                    free = slot;
                }
            }
        }
        lane->order = w.order;
        lane->result.id = lane->request.id;
        lane->result.submit_ms = w.submit_ms;
        lane->bytes = w.bytes;
        lane->whole = backend_.prefill_emits_first();
        const bool lazy_draft = step_scratch_->lazy_context_draft;
        if (!resumed && token_sampling_enabled(lane->request.sampling)) {
            // A stable request identity makes an explicit seed replayable across lane assignments (the request's
            // options carry it: the default identity, or the one the engine's own job sampler would have drawn).
            lane->sampler = std::make_shared<TokenSampler>(lane->request.sampling, lane->request.sampler_options);
            lane->result.sampling = "sampling-v1";
            if (config_.sampled_drafts && can_sample_round_drafts(backend_, lane->sampler->options().acceptance)) {
                lane->sampled_drafts = true;
            }
        }
        if (!resumed && (!lane->sampler || lane->sampled_drafts) && (!lazy_draft || token_limit(lane->request) > 1U) &&
            (config_.context_draft || backend_.device_drafts() || lane->sampled_drafts ||
             (config_.dynamic_draft_depth && config_.lane_speculation.batch_verify))) {
            if (config_.context_draft) {
                lane->drafter = std::make_unique<MtpContextDraft>(config_.draft);
                if (!lazy_draft) lane->index_draft_prompt();
            }
            lane->tried.assign(config_.max_draft, 0.0);
            lane->kept.assign(config_.max_draft, 0.0);
        }
        Lane& l = *lane;
        const auto index = static_cast<std::uint32_t>(free - lanes_.begin());
        l.result.lane = index;
        const double admission_start = timeline_now_ms();
        used_bytes_ += lane->bytes;
        *free = std::move(lane);
        peak_live_ = std::max(peak_live_, live());
        // From here the lane is published: a backend or callback failure retires it as a failed request (finish:
        // budget returned, lane released) instead of leaving it half-initialised in its slot.
        try {
        // the engine's per-request words reach the backend (every rank under ReplicatedCohort) before any prompt row;
        // a request without traits makes no bind call, so plain requests make exactly the round-1 backend calls
        if (!l.request.traits.empty()) backend_.bind_lane(index, l.request.id, l.request.traits);
        if (l.sampler) backend_.bind_sampler(index, l.sampler);
        if (l.request.selection && !l.request.selection_reads_logits)
            l.pass_selects = backend_.bind_selection(index, l.request.id, l.request.selection);
        l.result.weight_extent = l.request.prompt.size() + token_limit(l.request);
        if (!backend_.live_decode_weight_routes())
            l.result.weight_route =
                backend_.request_weight_route_scoped(index, {l.request.prompt.size(), l.result.weight_extent});
        // With a shared KV home every admitted lane opens there (it decides reuse); without one, the round-1 calls.
        if (resumed) {
            recompute_lane(index, l);
        } else if (config_.lane_home != nullptr || l.request.reuse) {
            // A retained prefix replaces the first prompt rows; the last prompt token stays the first decode row.
            const auto& p = l.request.prompt;
            std::uint64_t restored = 0U;
            if (config_.lane_home) {
                restored = config_.lane_home->admit(index, l.request);
            } else {
                if (paged_prefix_home_) restored = paged_prefix_home_->admit(index, l.request);
                if (restored == 0U) restored = backend_.restore(index, p);
            }
            // a whole-prompt backend may restore the whole prompt: its first id then comes from the restored last row
            if (restored > p.size() - (l.whole ? 0U : 1U))
                throw std::logic_error("cohort decoder: restore returned more rows than the lane may restore");
            l.prompt_read = l.prompt_start = l.position = l.result.restored = restored;
            if (config_.lane_home)
                l.result.restored_reply = config_.lane_home->restored_reply_rows(index);
            if (restored != 0 && l.request.prefilled) l.request.prefilled(restored);
            if (l.whole && l.prompt_left() == 0) l.first_due = true;
            else if (l.prompt_left() == 0) l.pending = p.back();
        }
        timeline("admit", l, l.result.restored, admission_start, timeline_now_ms() - admission_start);
        } catch (const std::logic_error& ex) {  // a contract violation stays fatal, after the lane is retired
            timeline("admit", l, l.result.restored, admission_start, timeline_now_ms() - admission_start);
            cleanup_keeping_contract_error([&] { finish(l, std::string("admit: ") + ex.what()); });
            throw;
        } catch (const std::exception& ex) {
            timeline("admit", l, l.result.restored, admission_start, timeline_now_ms() - admission_start);
            finish(l, std::string("admit: ") + ex.what());
        }
    }
}

void CohortDecoder::fail_lanes(std::span<Lane* const> lanes, const std::string& error) {
    std::exception_ptr release_error;
    for (Lane* lane : lanes) {
        try {
            finish(*lane, error);  // frees the lane and returns its budget before the backend release
        } catch (...) {
            if (!release_error) release_error = std::current_exception();
        }
    }
    if (release_error) std::rethrow_exception(release_error);
}

void CohortDecoder::finish(Lane& lane, std::string error) {
    lane.result.error = std::move(error);
    {
        const auto& r = lane.request;
        const auto& ids = lane.result.ids;
        if (!lane.result.error.empty()) lane.result.finish = "error";
        else if (lane.result.cancelled) lane.result.finish = "cancelled";
        else if (!ids.empty() && std::find(r.stop.begin(), r.stop.end(), ids.back()) != r.stop.end())
            lane.result.finish = "stop";
        else if (ids.size() >= r.max_tokens) lane.result.finish = "length";  // a tie with the ceiling is "length"
        else lane.result.finish = r.context_tokens != 0 && ids.size() >= r.context_tokens ? "context" : "length";
    }
    lane.result.done_ms = now_ms();
    if (lane.result.weight_route != nullptr) {
        std::fprintf(stderr, "strix-request-weights {\"id\":%llu,\"positions\":%llu,\"effective\":\"%s\",\"wall_ms\":%.3f}\n",
                     static_cast<unsigned long long>(lane.result.id),
                     static_cast<unsigned long long>(lane.result.weight_extent), lane.result.weight_route,
                     lane.result.done_ms - lane.result.submit_ms);
    }
    timeline(lane.result.cancelled ? "cancel" : "finish", lane, lane.result.ids.size(), lane.result.done_ms);
    if (lane.sampler) lane.result.sampling_receipt = job_sampling_receipt(*lane.sampler);
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        if (lanes_[i].get() != &lane) continue;
        if (lane.resident_draft_steps != 0U) {
            lane.result.lane_speculation = "{\"route\":\"resident\",\"steps\":" +
                std::to_string(lane.resident_draft_steps) + ",\"drafted\":" + std::to_string(lane.result.drafted) +
                ",\"accepted\":" + std::to_string(lane.result.accepted) + "}";
        } else if (lane.speculator && lane.speculator->started()) {
            lane.result.lane_speculation = lane_speculation_receipt(*lane.speculator, static_cast<std::uint32_t>(i),
                                                                    {lane.spec_steps, lane.spec_suspends, lane.spec_resumes});
            if (config_.lane_speculation.log) {
                std::string line = lane.result.lane_speculation;
                line.pop_back();  // the closing brace: the drafter's stats and the decoder's totals follow
                std::fprintf(stderr,
                             "strix-lane-spec %s,\"totals\":{\"steps\":%llu,\"suspends\":%llu,\"resumes\":%llu,"
                             "\"lookup_only_lanes\":%llu,\"ready_false\":%llu},\"stats\":%s}\n",
                             line.c_str(), static_cast<unsigned long long>(lane_spec_steps_),
                             static_cast<unsigned long long>(lane_spec_suspends_),
                             static_cast<unsigned long long>(lane_spec_resumes_),
                             static_cast<unsigned long long>(lane_spec_lookup_only_),
                             static_cast<unsigned long long>(lane_spec_ready_false_),
                             lane.speculator->drafter().stats().json().c_str());
                std::fflush(stderr);
            }
        }
        used_bytes_ -= lane.bytes;
        // prefix capture is optional: its failure must never keep the lane from retiring
        try {
        if (config_.lane_home != nullptr) {
            // every admitted lane leaves its home (failed / cancelled ones too); the home reads reuse / retain itself
            std::vector<std::uint32_t> committed = lane.request.prompt;
            committed.insert(committed.end(), lane.result.ids.begin(), lane.result.ids.end());
            committed.resize(static_cast<std::size_t>(std::min<std::uint64_t>(committed.size(), lane.position)));
            config_.lane_home->retire(static_cast<std::uint32_t>(i), lane.request, committed,
                                      lane.result.error.empty() && !lane.result.cancelled && !lane.result.ids.empty());
        } else if (lane.request.retain && lane.result.error.empty() && !lane.result.cancelled &&
                   !lane.result.ids.empty()) {
            // committed inputs: the prompt (its last token was the first decode row), then every emitted id that a
            // later row consumed; ids cut at a stop are all consumed, so prompt ++ ids is cut at `position`.
            std::vector<std::uint32_t> committed = lane.request.prompt;
            committed.insert(committed.end(), lane.result.ids.begin(), lane.result.ids.end());
            committed.resize(static_cast<std::size_t>(std::min<std::uint64_t>(committed.size(), lane.position)));
            backend_.capture(static_cast<std::uint32_t>(i), committed);
        }
        } catch (const std::exception& ex) {
            if (config_.lane_home) config_.lane_home->forget_resident(static_cast<std::uint32_t>(i));
            std::cerr << "cohort decoder: prefix capture failed (" << ex.what() << "); lane retired without it\n";
        }
        finished_.push_back(std::move(lane.result));
        try {
            backend_.release(static_cast<std::uint32_t>(i));
        } catch (...) {
            if (config_.lane_home) config_.lane_home->forget_resident(static_cast<std::uint32_t>(i));
            lanes_[i].reset();
            throw;
        }
        lanes_[i].reset();
        return;
    }
}

CycleCost CohortDecoder::cost() const { return fitted_cost(sums_, config_, live()); }

void CohortDecoder::set_prompt_gap_ms(double gap_ms) {
    if (!std::isfinite(gap_ms) || gap_ms < 0.0 || (gap_ms > 0.0 && config_.prompt_slice_decoding == 0U))
        throw std::invalid_argument("cohort decoder: a positive finite gap needs a configured prompt piece");
    config_.prompt_gap_ms = gap_ms;
}

CycleCost CohortDecoder::fitted_cost(const CycleLedger::FitSums& sums, const CohortConfig& config, std::uint32_t lanes) {
    if (!config.learn_cost || sums.n < static_cast<double>(std::max(config.fit_min_steps, 2U))) return config.prior;
    const auto f = CycleLedger::fit(sums);
    if (f.terms < 2 || !(f.row_ms > 0.0)) return config.prior;
    double fixed = f.fixed_ms, lane = f.lane_ms;
    if (lane < 0.0) fixed += lane * static_cast<double>(lanes), lane = 0.0;
    if (!(fixed > 0.0)) return config.prior;
    return {fixed, f.row_ms, lane, config.prior.draft_row_ms, config.prior.draft_fixed_ms};
}

void CohortDecoder::observe_cost(std::uint32_t rows, std::uint32_t lanes, double ms) {
    const double r = rows, l = lanes;
    sums_.n += 1.0;
    sums_.r += r, sums_.l += l, sums_.rr += r * r, sums_.rl += r * l, sums_.ll += l * l;
    sums_.y += ms, sums_.ry += r * ms, sums_.ly += l * ms, sums_.yy += ms * ms;
}

void CohortDecoder::step(std::uint64_t external_queued) {
    using Clock = std::chrono::steady_clock;
    const bool receipt_on = cycle_receipt_enabled();
    const auto stamp = [timed = receipt_on || config_.trace_steps] {
        return timed ? Clock::now() : Clock::time_point{};
    };
    const auto millis = [](auto duration) { return std::chrono::duration<double, std::milli>(duration).count(); };
    const auto admission_begin = stamp();
    const auto blocked_before = admission_blocked_;
    // Both standalone and mixed prefills publish after the step's transaction.
    // A follower admitted here can use the producer's pages in this same step.
    if (paged_prefix_home_) {
        for (std::size_t i = 0; i < lanes_.size(); ++i) {
            auto* lane = lanes_[i].get();
            if (!lane || lane->position != lane->prompt_read || lane->prompt_read <= lane->prompt_start ||
                lane->prefix_checked_at == lane->prompt_read) continue;
            lane->prefix_checked_at = lane->prompt_read;
            paged_prefix_home_->prefill_checkpoint(static_cast<std::uint32_t>(i), lane->request,
                std::span(lane->request.prompt).first(static_cast<std::size_t>(lane->prompt_read)));
        }
    }
    admit();
    const auto admission_ms = millis(stamp() - admission_begin);
    for (auto& lane : lanes_) {
        if (lane && lane->request.cancelled && lane->request.cancelled()) {
            lane->result.cancelled = true;
            finish(*lane);
        }
    }
    if (live() == 0) return;
    // The shared KV home's prompt boundary (CohortLaneHome::prompt_read): every prompt row read, no decode row committed
    // (position == prompt_read), once per request and only when rows beyond the restored ones were read. Asked right
    // after a prompt pass and, for prompts that rode a decode forward, at the next step's start (after its commit).
    const auto home_boundary = [&](std::size_t index) {
        if (config_.lane_home == nullptr) return;
        Lane* l = lanes_[index].get();
        if (l == nullptr || l->home_read || l->prompt_left() != 0 || l->position != l->prompt_read) return;
        l->home_read = true;
        if (l->prompt_read == l->prompt_start) return;
        config_.lane_home->prompt_read(
            static_cast<std::uint32_t>(index), l->request,
            std::span<const std::uint32_t>(l->request.prompt.data(), static_cast<std::size_t>(l->prompt_read)));
    };
    for (std::size_t i = 0; i < lanes_.size(); ++i) home_boundary(i);
    // CohortConfig::burst_prefix_rows: a lane at its shared boundary (every row before it read, none after) hands the
    // home a checkpoint there; a lane past it, riding, or done with its prompt hands nothing (the waiting requests are
    // then admitted and look up whatever the home holds).
    const auto share_boundary = [&](std::size_t index) {
        Lane* l = lanes_[index].get();
        if (l == nullptr || l->share_at == 0U || l->share_done) return;
        if (l->prompt_read < l->share_at && !l->riding && l->prompt_left() != 0) return;
        l->share_done = true;
        if (l->prompt_read != l->share_at || l->position != l->prompt_read || config_.lane_home == nullptr) return;
        config_.lane_home->prompt_read(
            static_cast<std::uint32_t>(index), l->request,
            std::span<const std::uint32_t>(l->request.prompt.data(), static_cast<std::size_t>(l->share_at)));
        ++burst_prefix_checkpoints_;
    };
    for (std::size_t i = 0; i < lanes_.size(); ++i) share_boundary(i);
    auto& round = *step_scratch_;
    ++steps_;
    const double step_start_ms = config_.trace_steps ? now_ms() : 0.0;

    CycleReceipt receipt;
    receipt.admitted = live();
    std::uint32_t prefill_emitted = 0;
    // Appends a lane's emitted ids through max_tokens / stop and publishes them; true = the request ends here.
    const auto deliver = [&](Lane& l, std::span<const std::uint32_t> emitted,
                             std::optional<std::uint32_t> decode_slot = std::nullopt) {
        l.pending = emitted.back();
        if (l.result.ids.empty()) l.result.first_ms = now_ms();
        const auto before = l.result.ids.size();
        bool end = false;
        for (const auto id : emitted) {
            l.result.ids.push_back(id);
            if (l.result.ids.size() >= token_limit(l.request) ||
                std::find(l.request.stop.begin(), l.request.stop.end(), id) != l.request.stop.end()) {
                end = true;
                break;
            }
        }
        if (receipt_on) {
            const auto ids = std::span<const std::uint32_t>(l.result.ids).subspan(before);
            receipt.emitted += static_cast<std::uint32_t>(ids.size());
            if (decode_slot)
                receipt.record_slot(*decode_slot, l.position, ids, l.sampler ? l.sampler->rng_digest() : std::nullopt);
        }
        if (l.request.publish && !l.request.publish(emitted.first(l.result.ids.size() - before))) {
            l.result.cancelled = true;
            end = true;
        }
        return end;
    };
    // A whole-prompt lane whose prefill just ended: its first id comes from the prefill's last row (the selection
    // policy, the sampler on its final logits, or its greedy id). The id is not committed: it is the lane's pending row.
    auto& first_done = round.done;
    first_done.clear();
    const auto emit_first = [&](std::uint32_t index) {
        Lane& l = *lanes_[index];
        if (!l.whole || l.prompt_left() != 0) {
            if (l.prompt_left() == 0) l.pending = l.request.prompt.back();
            return;
        }
        l.result.first_from_prefill = true;
        std::uint32_t id = 0;
        if (l.pass_selects) {
            id = backend_.prefill_top(index);  // selected and committed by the backend's prompt (bind_selection)
        } else if (auto& selection = l.request.selection) {
            try {
                selection->reset();
                std::unique_ptr<MtpSelectionReceipt> selection_receipt;
                if (l.request.selection_reads_logits) {
                    id = selection->select(backend_.read_final_logits(index));
                    selection_receipt = selection->seal();
                } else {
                    const std::uint32_t top[1] = {backend_.prefill_top(index)};
                    selection->expect(std::span<const std::uint32_t>());
                    auto window = select_greedy_window(*selection, std::span<const std::uint32_t>(),
                                                       std::span<const std::uint32_t>(top));
                    if (window.ids.empty()) throw MtpSelectionError("the policy selected no first token");
                    id = window.ids.front();
                    selection_receipt = std::move(window.receipt);
                }
                if (selection_receipt) selection_receipt->publish();  // the prompt is committed: the selection state follows it
            } catch (const MtpSelectionError& error) {
                selection->discard();
                first_done.emplace_back(&l, std::string("selection: ") + error.what());
                return;
            }
        } else if (l.sampler) {
            id = sample_lane(backend_, index, *l.sampler, l.position);
        } else {
            id = backend_.prefill_top(index);
        }
        const std::uint32_t one[1] = {id};
        if (receipt_on) ++prefill_emitted;
        if (deliver(l, std::span<const std::uint32_t>(one))) first_done.emplace_back(&l, std::string());
    };
    // Whole prompts restored at admission: no prefill runs, the first id is due now (before the plan, so a lane that
    // ends on its first id never reaches the decode round).
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        if (!lanes_[i] || !lanes_[i]->first_due) continue;
        lanes_[i]->first_due = false;
        emit_first(static_cast<std::uint32_t>(i));
    }
    for (auto& [l, error] : first_done) finish(*l, std::move(error));
    first_done.clear();

    // 0. Prompts inside the decode forward (CohortConfig::forward_prompts): while a lane decodes, a fresh prompt within
    // the backend's ForwardPromptRows rides in the decode round's forward; once riding, it rides to its end (its cuts
    // stay within the backend's limits). Riding lanes take no part in the prompt service below.
    const bool grouping = config_.prompt_group.groups();
    auto capacity = grouping ? backend_.prompt_group_capacity() : PrefillGroupCapacity{};
    if (config_.prompt_group_one_pass) {
        capacity.passes = 1U;
        capacity.burst_rows = 0U;
    }
    const bool burst_window = capacity.burst_rows != 0U && capacity.members >= 2U;
    const bool group_before_ride = burst_window && config_.burst_admission &&
        std::none_of(lanes_.begin(), lanes_.end(), [](const auto& lane) {
            return lane && lane->prompt_left() == 0 && lane->decoded;
        });
    const ForwardPromptRows fwd = config_.forward_prompts && !config_.uniform_verify_windows
        ? backend_.forward_prompt_rows() : ForwardPromptRows{};
    const auto step_token_cap = config_.max_num_batched_tokens == 0U
        ? std::numeric_limits<std::uint32_t>::max() : config_.max_num_batched_tokens;
    const auto mixed_budget = std::min(fwd.co_forward_rows, step_token_cap);
    const bool chunked_capable = fwd.enabled() && mixed_budget != 0U;
    const auto active_lanes = chunked_capable ? live() : 0U;
    const auto mixed_prompt_eligible = [&](const Lane& lane) {
        return (!mixed_prompt_admission_ || lane.riding || lane.prompt_read == lane.prompt_start) &&
            !lane.needs_prefix_checkpoint() && lane.prompt_left() <= fwd.prompt_rows &&
            backend_.co_forward_prompt_eligible({lane.request.prompt.size(), lane.result.weight_extent, false,
                                                 active_lanes});
    };
    const bool finishing_mixed_prompt = config_.unified_token_budget && active_lanes == 1U &&
        std::ranges::any_of(lanes_, [](const auto& lane) { return lane && lane->riding && lane->prompt_left() != 0U; });
    bool chunked_step = chunked_capable && (active_lanes > 1U || finishing_mixed_prompt) &&
        !backend_.live_decode_weight_routes() && config_.prompt_gap_ms == 0.0 && config_.lane_home == nullptr;
    bool mixed_full = false;
    if (chunked_step && mixed_prompt_admission_) {
        const auto decoders = static_cast<std::size_t>(std::ranges::count_if(lanes_, [](const auto& lane) {
            return lane && lane->prompt_left() == 0U;
        }));
        mixed_full = decoders >= mixed_budget || (fwd.members != 0U && decoders >= fwd.members);
        chunked_step = !mixed_full;
    } else if (chunked_step) {
        chunked_step = active_lanes <= mixed_budget && (fwd.members == 0U || active_lanes <= fwd.members) &&
            std::ranges::all_of(lanes_, [&](const auto& lane) {
                return !lane || lane->prompt_left() == 0U || mixed_prompt_eligible(*lane);
            });
    }
    auto& ride = round.ride;
    ride.assign(lanes_.size(), 0);
    if (mixed_full) {
        for (std::size_t i = 0; i < lanes_.size(); ++i) {
            const auto& lane = lanes_[i];
            if (lane && lane->riding && lane->prompt_left() != 0U && mixed_prompt_eligible(*lane))
                ride[i] = 1U;
        }
    }
    bool any_ride = false;
    if (fwd.enabled() && !chunked_capable) {
        const bool decoder_live = std::any_of(lanes_.begin(), lanes_.end(), [](const auto& l) { return l && l->prompt_left() == 0; });
        for (std::size_t i = 0; i < lanes_.size(); ++i) {
            const auto& l = lanes_[i];
            if (!l || l->prompt_left() == 0) continue;
            const auto rows = l->prompt_left();
            const bool fresh = l->prompt_read == l->prompt_start && rows <= fwd.prompt_rows && !l->needs_prefix_checkpoint();
            const bool group_candidate = group_before_ride && fresh && l->prompt_start == 0 &&
                rows <= capacity.burst_rows && rows <= capacity.member_rows && rows < config_.prompt_group.short_rows;
            ride[i] = l->riding || (decoder_live && fresh && !group_candidate) ? 1 : 0;
            any_ride = any_ride || ride[i] != 0;
        }
    }

    // 1. Prompt service: decode first, one bounded slice of the chosen prompt (short-first with aging, prompt debt).
    auto& step_lanes = round.step_lanes;
    step_lanes.clear();
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        const auto& l = lanes_[i];
        if (!l || ride[i] != 0) continue;
        StepLane s;
        s.lane = static_cast<std::uint32_t>(i);
        s.prompt = l->prompt_left() > 0;
        s.prompt_remaining = l->prompt_left();
        s.order = l->order;
        s.overtakes = l->overtakes;
        if (s.prompt && chunked_step) {
            s.max_prompt_rows = fwd.piece(l->prompt_read == 0U);
            s.eligible = !mixed_prompt_admission_ || mixed_prompt_eligible(*l);
        }
        step_lanes.push_back(s);
    }
    // Regime: with a decoding lane the prompt grant is the decoding slice (prompt_slice_decoding), else the full slice.
    const std::uint32_t full_slice = std::max(config_.prompt_slice, 1U);
    const bool bounded_regime = config_.prompt_slice_decoding != 0U &&
        std::any_of(step_lanes.begin(), step_lanes.end(), [](const StepLane& s) { return !s.prompt; });
    std::uint32_t busy = config_.prompt_slice_decoding;
    const bool gap_bounded = bounded_regime && config_.prompt_gap_ms > 0.0;
    // the rows one pass may hold under the target, unfloored: grouped company never takes a pass past it; a floored
    // grant above it is an overshoot, as is any dispatched pass priced above the target. Before a row cost is learned
    // the price of a pass is bounded below by its fixed cost and the last decode round (row cost 0): when that bound
    // alone exceeds the target no company joins and the head pass is recorded as an overshoot.
    const double row_ms_bound = last_row_ms_ > 0.0 ? last_row_ms_ : 0.0;
    std::uint64_t gap_room = std::numeric_limits<std::uint64_t>::max();
    if (gap_bounded) {
        busy = static_cast<std::uint32_t>(gap_bounded_rows(config_.prompt_gap_ms, config_.prompt_pass_fixed_ms,
                                                           last_row_ms_, last_decode_ms_, busy, full_slice));
        if (row_ms_bound > 0.0)
            gap_room = gap_bounded_rows(config_.prompt_gap_ms, config_.prompt_pass_fixed_ms, row_ms_bound,
                                        last_decode_ms_, 0U, full_slice);
        else if (gap_pass_ms(config_.prompt_pass_fixed_ms, 0.0, last_decode_ms_, 0U) > config_.prompt_gap_ms)
            gap_room = 0U;
    }
    const auto account_gap = [&](std::uint64_t rows, bool over) {  // the ONE overshoot record of both dispatch paths
        if (!gap_bounded) return;
        const double predicted = gap_pass_ms(config_.prompt_pass_fixed_ms, row_ms_bound, last_decode_ms_, rows);
        if (over || predicted > config_.prompt_gap_ms) {
            ++gap_overshoots_;
            gap_overshoot_ms_ = std::max(gap_overshoot_ms_, predicted - config_.prompt_gap_ms);
        }
    };
    const std::uint32_t units[1] = {bounded_regime ? busy : full_slice};
    StepLimits limits;
    limits.co_forward = chunked_step;
    limits.rows_per_forward = mixed_budget;
    // Keep progress under sustained draft demand. The first grant is provisional:
    // only one prompt row is reserved before buying drafts. The forward's actual
    // prompt chunks are selected after the verify widths are known.
    bool fill_after_verify = config_.unified_token_budget && chunked_step &&
        (fwd.decode_windows || fwd.unified_verify_rows != 0U) &&
        std::ranges::any_of(step_lanes, [](const StepLane& lane) { return !lane.prompt; });
    limits.adaptive_prefill = config_.adaptive_prefill;
    if (mixed_prompt_admission_) limits.members_per_forward = fwd.members != 0U ? fwd.members : active_lanes;
    limits.prompt_row_budget = fill_after_verify ? 1U : fwd.rows;
    if (!chunked_step) limits.prompt_units = units;
    limits.prompt_share = config_.prompt_share;
    limits.short_first_rows = config_.short_first_rows;
    limits.prompt_order = config_.prompt_order;
    auto& plan = round.plan;
    planner_.plan(step_lanes, limits, plan);
    if (mixed_prompt_admission_ && chunked_step && plan.prompt.empty() &&
        std::ranges::any_of(step_lanes, &StepLane::prompt)) {
        // Aged or exclusively separate prompts get a normal prefill unit.
        // Leave already-started mixed prompts on their established route.
        chunked_step = fill_after_verify = limits.co_forward = false;
        limits.prompt_units = units;
        std::erase_if(step_lanes, [&](const StepLane& entry) {
            if (!entry.prompt || !entry.eligible || !lanes_[entry.lane]->riding) return false;
            ride[entry.lane] = 1U;  // also excludes the lane from a standalone prefill group
            return true;
        });
        for (auto& entry : step_lanes) {
            entry.eligible = true;
            entry.max_prompt_rows = 0U;
        }
        planner_.plan(step_lanes, limits, plan);
    }
    // If an indivisible prefill used the anchors' budget, serve the decoders
    // before scheduling another separate prefill. A mixed forward can pay it too.
    const bool decode_due = std::exchange(round.decode_due_after_prefill, false) && !chunked_step &&
        !plan.decode_lanes.empty();
    if (decode_due) plan.prompt.clear();
    if (!fill_after_verify && !decode_due)
        for (const auto l : plan.overtaken) ++lanes_[l]->overtakes;
    auto& riders = round.riders;
    auto& rider_run = round.rider_run;
    riders.clear();
    rider_run.clear();
    std::uint32_t rider_rows = 0;
    const auto add_rider = [&](std::uint32_t slot, std::uint32_t count) {
        Lane& l = *lanes_[slot];
        riders.push_back({slot, std::span(l.request.prompt).subspan(static_cast<std::size_t>(l.prompt_read), count),
                          l.prompt_read == 0U, l.result.weight_extent, count == l.prompt_left()});
        rider_run.push_back(&l);
        rider_rows += count;
    };
    if (chunked_step) {
        for (const auto& grant : plan.prompt) add_rider(grant.lane, grant.rows);
        plan.prompt.clear();
        any_ride = !riders.empty();
    }
    double prompt_ms = 0;
    std::uint64_t prompt_rows = 0;
    const bool token_limited = config_.max_num_batched_tokens != 0U;
    const auto prompt_room = token_limited ? step_token_cap - static_cast<std::uint32_t>(plan.decode_lanes.size())
                                          : step_token_cap;
    // Grouped prompts: when the planner's head is a whole short prompt, other whole short prompts that arrived after
    // it may share its pass (plan_prefill_group: arrival order, one route class, at most one slice of rows).
    auto& group = round.group;
    group.clear();
    // Burst follow-up: lanes that hold only their prefill's first id (no decode pass ran yet) do not make the burst wait on
    // the priced gap or the decoders' debt: with a multi-pass group capacity the waiting whole prompts of the burst run as
    // one group work, so all lanes then decode together. Once any lane has run a decode pass the plan is the planner's.
    const bool lane_decoding = std::any_of(step_lanes.begin(), step_lanes.end(), [](const StepLane& entry) { return !entry.prompt; });
    const bool burst_follow = lane_decoding && std::all_of(step_lanes.begin(), step_lanes.end(), [&](const StepLane& entry) {
        return entry.prompt || !lanes_[entry.lane]->decoded;
    });
    bool injected = false;  // the planner held the prompts for the decoders' debt: the oldest waiting prompt heads the group
    if (!chunked_step && !decode_due && burst_follow && plan.prompt.empty() &&
        (capacity.passes > 1U || (burst_window && config_.burst_admission))) {
        std::int64_t oldest = -1;
        for (std::size_t i = 0; i < lanes_.size(); ++i) {
            const auto& c = lanes_[i];
            if (c && ride[i] == 0 && c->prompt_start == 0 && c->prompt_read == 0 && c->prompt_left() > 0 &&
                (oldest < 0 || c->order < lanes_[static_cast<std::size_t>(oldest)]->order))
                oldest = static_cast<std::int64_t>(i);
        }
        if (oldest >= 0) {
            plan.prompt.push_back({static_cast<std::uint32_t>(oldest), 0U});
            injected = true;
        }
    }
    if (!plan.prompt.empty() && grouping) {
        const std::uint32_t head = plan.prompt.front().lane;
        const Lane& h = *lanes_[head];
        // the planner runs the head's whole prompt this step (its entry = the rows it gives the head, 0 = one unit);
        // the group may fill the rest of one slice unit
        const bool prefill_burst = !lane_decoding || burst_follow;
        const bool wide = capacity.passes > 1U && prefill_burst;
        const auto group_window = burst_window && (!lane_decoding || (burst_follow && config_.burst_admission))
            ? capacity.burst_rows : 0U;
        const std::uint64_t head_rows = group_window != 0U ? group_window : burst_follow && wide ? full_slice
            : plan.prompt.front().rows ? plan.prompt.front().rows : units[0];
        // company fills at most one unit, and under a priced gap never past the unfloored room (the head itself runs
        // even when it alone exceeds it: a floor overshoot, recorded below)
        // (a backend that runs the group as several sub-passes, capacity.passes, offers more rows while no lane decodes: the
        // whole burst of waiting prompts then starts decoding together)
        const std::uint64_t passes = wide ? capacity.passes : 1U;
        const std::uint64_t wanted = group_window != 0U ? group_window : burst_follow && wide
            ? std::uint64_t{full_slice} * passes : std::min<std::uint64_t>(units[0] * passes, gap_room);
        const auto want = token_limited ? std::min<std::uint64_t>(wanted, prompt_room) : wanted;
        const bool head_first = wide || group_window != 0U;
        // A whole-prompt group cannot capture a state at an intermediate boundary. Let the ordinary slice stop there
        // so requests already waiting for the checkpoint can restore it in the next admission round.
        if (capacity.members >= 2U && (config_.group_sampled_prompts || !h.sampler) && !h.needs_prefix_checkpoint() && h.prompt_start == 0 && h.prompt_read == 0 &&
            h.prompt_left() <= head_rows && (!token_limited || h.prompt_left() <= want)) {
            auto& others = round.others;
            others.clear();
            for (std::size_t i = 0; i < lanes_.size(); ++i) {
                const auto& c = lanes_[i];
                // A prefill burst also takes waiting prompts older than the head (the planner's short-first pick):
                // they are served earlier, never later, than they would be alone
                if (c && i != head && (config_.group_sampled_prompts || !c->sampler) && ride[i] == 0 &&
                    c->prompt_start == 0 && c->prompt_read == 0 && c->prompt_left() > 0 &&
                    (head_first || c->order > h.order))
                    others.push_back(static_cast<std::uint32_t>(i));
            }
            std::sort(others.begin(), others.end(), [&](auto a, auto b) { return lanes_[a]->order < lanes_[b]->order; });
            auto& candidates = round.candidates;
            candidates.clear();
            std::uint64_t offered = 0;
            const auto offer = [&](std::uint32_t i) {
                const std::uint64_t rows = lanes_[i]->prompt_left();
                GroupCandidate c;
                c.id = i;
                c.rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, std::numeric_limits<std::uint32_t>::max()));
                c.arrival_seq = head_first ? offered++ : lanes_[i]->order;  // the head first, then oldest first
                c.route_class = backend_.prompt_route_class_scoped(rows, lanes_[i]->result.weight_extent);
                c.overtakes = lanes_[i]->overtakes;
                candidates.push_back(c);
            };
            offer(head);
            for (const auto i : others) {
                if (lanes_[i]->needs_prefix_checkpoint()) break;
                offer(i);
            }
            PrefillGroupPolicy policy = config_.prompt_group;
            policy.max_rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(policy.max_rows, want));
            plan_prefill_group(candidates, policy, PrefillGroupCost{}, std::numeric_limits<double>::infinity(),
                               capacity, group);
            if (policy.route_lookahead != 0U) {
                // Charge a waiting prompt once per group that actually bypasses it.
                std::size_t next_member = 1;
                for (std::size_t i = 1; i < candidates.size() && next_member < group.size(); ++i) {
                    const auto id = candidates[i].id;
                    if (id == group[next_member]) ++next_member;
                    else ++lanes_[id]->overtakes;
                }
            }
        }
    }
    if (injected && group.size() <= 1U) plan.prompt.clear();  // no company: the planner's hold stands
    // A backend failure of a prompt pass fails the lanes of that pass, as a failed verify does, and ends this step (no
    // first id is pending yet); a contract violation (std::logic_error) stays fatal after the cleanup.
    const auto fail_prompt = [&](auto indices, const std::exception& ex) {
        auto& failed = round.run;
        failed.clear();
        for (const auto i : indices) failed.push_back(lanes_[static_cast<std::size_t>(i)].get());
        fail_lanes(failed, std::string("prefill: ") + ex.what());
    };
    if (group.size() > 1) {
        auto& members = round.members;
        members.clear();
        for (const auto i : group) {
            const Lane& m = *lanes_[static_cast<std::size_t>(i)];
            members.push_back({static_cast<std::uint32_t>(i),
                               std::span<const std::uint32_t>(m.request.prompt.data(), m.prompt_left()), true,
                               m.result.weight_extent});
            prompt_rows += m.prompt_left();
        }
        account_gap(prompt_rows, false);
        prompt_rows = 0;
        const double t0 = now_ms();
        try {
            backend_.prefill_group(members);
        } catch (const std::exception& ex) {
            if (dynamic_cast<const std::logic_error*>(&ex) != nullptr) {
                cleanup_keeping_contract_error([&] { fail_prompt(std::span<const std::uint64_t>(group), ex); });
                throw;
            }
            fail_prompt(std::span<const std::uint64_t>(group), ex);
            return;
        }
        prompt_ms = now_ms() - t0;
        prompt_ms_ += prompt_ms;
        ++prefill_passes_;
        ++prompt_groups_;
        grouped_prompts_ += group.size();
        for (const auto i : group) {
            Lane& m = *lanes_[static_cast<std::size_t>(i)];
            const std::uint64_t rows = m.prompt_left();
            if (kv_replay_ != KvReplay::none) m.prompt_replay.push_back({static_cast<std::size_t>(rows),
                {m.request.prompt.size(), m.result.weight_extent, true}});
            prompt_rows += rows;
            prefill_rows_ += rows;
            timeline("prefill", m, rows, t0, prompt_ms);
            m.prompt_read += rows;
            m.position += rows;
            if (m.request.prefilled) m.request.prefilled(m.prompt_read);
            home_boundary(static_cast<std::size_t>(i));
            share_boundary(static_cast<std::size_t>(i));  // a group pass reads past any shared boundary
        }
        for (const auto i : group) emit_first(static_cast<std::uint32_t>(i));
    } else if (!plan.prompt.empty()) {
        Lane& l = *lanes_[plan.prompt.front().lane];
        const std::uint64_t want = plan.prompt.front().rows ? plan.prompt.front().rows : units[0];
        bool over = false;  // no bit-safe cut fits the priced grant: the smallest bit-safe piece runs
        prompt_rows = config_.prompt_slice_decoding == 0U
            ? prompt_slice_rows(want, units[0], l.prompt_left(), backend_.prompt_tail_rows())
            : piece_rows(l, want, full_slice, bounded_regime, gap_bounded, over);
        // A shared-prefix boundary already chose this call's exact size. A
        // budget cut may only subdivide a call whose original geometry is known.
        const bool prefix_cut = config_.prompt_slice_decoding == 0U && l.share_at != 0U && !l.share_done &&
            l.prompt_read < l.share_at && l.prompt_read + prompt_rows > l.share_at;
        if (prefix_cut) {
            prompt_rows = l.share_at - l.prompt_read;
        } else if (token_limited && backend_.prompt_piece_rule().cuttable() &&
                   (prompt_rows > prompt_room || (config_.prompt_slice_decoding == 0U && l.prompt_read < l.region_end))) {
            prompt_rows = piece_rows(l, std::min<std::uint64_t>(want, prompt_room), full_slice, bounded_regime, true, over);
        }
        if (token_limited && prompt_rows > step_token_cap && config_.trace_steps)
            std::fprintf(stderr, "cohort token budget: standalone prefill rows=%llu cap=%u\n",
                         static_cast<unsigned long long>(prompt_rows), step_token_cap);
        account_gap(prompt_rows, over);  // a piece the target cannot hold (the floor, a piece above the grant)
        // a call of ONE backend pass (a chunk or a piece of one) prices the next piece; a region of two chunks (alone,
        // 8192 + 16) carries two fixed costs and is not a sample
        const bool one_pass = config_.prompt_slice_decoding == 0U || l.prompt_read + prompt_rows <= l.chunk_end;
        const double t0 = now_ms();
        try {
            backend_.prefill_request(plan.prompt.front().lane,
                                     std::span<const std::uint32_t>(l.request.prompt.data() + l.prompt_read, prompt_rows),
                                     l.prompt_read == 0,
                                     {l.request.prompt.size(), l.result.weight_extent, prompt_rows == l.prompt_left()});
        } catch (const std::exception& ex) {
            const std::uint32_t one[1] = {plan.prompt.front().lane};
            if (dynamic_cast<const std::logic_error*>(&ex) != nullptr) {
                cleanup_keeping_contract_error([&] { fail_prompt(std::span<const std::uint32_t>(one), ex); });
                throw;
            }
            fail_prompt(std::span<const std::uint32_t>(one), ex);
            return;
        }
        prompt_ms = now_ms() - t0;
        prompt_ms_ += prompt_ms;
        ++prefill_passes_;
        prefill_rows_ += prompt_rows;
        timeline("prefill", l, prompt_rows, t0, prompt_ms);
        // The gap's row cost is learned from passes of at least the decoding floor only: a shorter pass (a lone short
        // prompt, a remainder) is dominated by the fixed cost it is priced with and under-prices the next piece (gfx1151:
        // a ~280-row lane prompt priced the first piece of an 8K prompt at ~2 s against a 1000 ms target).
        if (one_pass && prompt_rows != 0U && prompt_rows >= std::max<std::uint64_t>(config_.prompt_slice_decoding, 1U))
            last_row_ms_ = std::max(0.0, prompt_ms - config_.prompt_pass_fixed_ms) / static_cast<double>(prompt_rows);
        if (kv_replay_ != KvReplay::none && !l.riding) l.prompt_replay.push_back({static_cast<std::size_t>(prompt_rows),
            {l.request.prompt.size(), l.result.weight_extent, prompt_rows == l.prompt_left()}});
        l.prompt_read += prompt_rows;
        l.position += prompt_rows;
        if (config_.lane_home)
            config_.lane_home->prefill_checkpoint(plan.prompt.front().lane, l.request,
                std::span(l.request.prompt).first(static_cast<std::size_t>(l.prompt_read)));
        if (l.request.prefilled) l.request.prefilled(l.prompt_read);
        home_boundary(plan.prompt.front().lane);
        share_boundary(plan.prompt.front().lane);
        emit_first(plan.prompt.front().lane);
    }
    for (auto& [l, error] : first_done) finish(*l, std::move(error));
    // Burst admission (CohortConfig::burst_admission): a prompt pass ran while every decoding lane still holds only its
    // first id, and either it completed a prompt (that lane joins the next round) or another whole prompt waits in a
    // lane: no decode round this step, so the burst's lanes take their first decode round together.
    if (config_.burst_admission && burst_follow && (group.size() > 1U || !plan.prompt.empty())) {
        const Lane* head = plan.prompt.empty() ? nullptr : lanes_[plan.prompt.front().lane].get();
        bool hold = group.size() > 1U || (head != nullptr && head->prompt_left() == 0U);
        for (std::size_t i = 0; i < lanes_.size() && !hold; ++i) {
            const auto& c = lanes_[i];
            hold = c && ride[i] == 0 && c->prompt_read == 0 && c->prompt_left() > 0;
        }
        if (hold) plan.decode_lanes.clear();
    }

    const auto decode_tokens = !token_limited ? step_token_cap :
        step_token_cap - static_cast<std::uint32_t>(std::min<std::uint64_t>(step_token_cap, prompt_rows));
    if (decode_tokens < plan.decode_lanes.size()) {
        round.decode_due_after_prefill = true;
        plan.decode_lanes.clear();
    }

    // 2. Lone-lane speculation (CohortConfig::lane_speculation): while at most max_live requests are live, a greedy
    // decoding lane runs one speculator step (one verify + commit of its own) instead of the round; the ids go through
    // the round's delivery. A lane that takes the round again suspends its speculator (kept: learned walls and
    // acceptance) and its context drafter first reads the ids the speculator emitted. Ends are applied after the round.
    auto& done = round.done;  // speculator ends first, then the round's (applied after the round)
    done.clear();
    auto& decode_ids = round.decode_ids;  // the lanes of the round
    decode_ids.clear();
    double spec_ms = 0;
    std::size_t spec_lanes = 0;
    std::uint32_t spec_physical = 0;
    const auto decode_begin = stamp();
    const auto live_lanes = live();
    if (backend_.live_decode_weight_routes() && !plan.decode_lanes.empty()) {
        const auto first = plan.decode_lanes.front();
        const auto& lane = *lanes_[first];
        const bool solo = live_lanes == 1U;
        const bool by_width = backend_.live_decode_weight_widths();
        CohortPrefillScope scope{lane.request.prompt.size(), lane.result.weight_extent, true, live_lanes};
        if (by_width && plan.decode_lanes.size() > 1U) {
            scope.min_decode_positions = scope.max_decode_positions = scope.positions;
            for (const auto i : plan.decode_lanes) {
                const auto positions = lanes_[i]->result.weight_extent;
                scope.min_decode_positions = std::min(scope.min_decode_positions, positions);
                scope.max_decode_positions = std::max(scope.max_decode_positions, positions);
            }
        }
        const WeightTurn turn{solo ? lane.order : std::uint64_t{0}, solo || by_width ? live_lanes : 2U,
                              scope.min_decode_positions, scope.max_decode_positions};
        if (weight_turn_ != turn) {
            try {
                weight_turn_route_ = backend_.request_weight_route_scoped(first, scope);
            } catch (const std::exception& ex) {
                weight_turn_.reset();
                auto& failed = round.run;
                failed.clear();
                for (const auto i : plan.decode_lanes) failed.push_back(lanes_[i].get());
                const auto cleanup = [&] { fail_lanes(failed, std::string("decode weights: ") + ex.what()); };
                if (dynamic_cast<const std::logic_error*>(&ex) != nullptr) {
                    cleanup_keeping_contract_error(cleanup);
                    throw;
                }
                cleanup();
                return;
            }
            weight_turn_ = turn;
            if (by_width && weight_turn_route_ != nullptr)
                std::fprintf(stderr, "strix-cohort-decode-weights/v1 live_lanes=%u decode_lanes=%zu route=%s\n",
                             live_lanes, plan.decode_lanes.size(), weight_turn_route_);
        }
        for (const auto i : plan.decode_lanes) {
            auto& route = lanes_[i]->result.weight_route;
            if (route == nullptr) route = weight_turn_route_;
            else if (weight_turn_route_ != nullptr && std::string_view(route) != weight_turn_route_) route = "mixed";
        }
    }
    const auto& lane_speculation = config_.lane_speculation;
    const bool co_forward = chunked_step && any_ride;
    const bool mixed_windows = co_forward &&
        (fwd.decode_windows || (config_.unified_token_budget && fwd.unified_verify_rows != 0U));
    bool speculate = lane_speculation.enabled && live_lanes <= lane_speculation.max_live;
    // A surviving lane may still have a native round drafter after the
    // other requests drain, even when it has no solo drafter binding.
    const bool ordinary_batch_policy = lane_speculation.enabled && lane_speculation.batch_verify &&
        (live_lanes > 1U || (plan.decode_lanes.size() == 1U && backend_.device_drafts() &&
                             !backend_.lane_speculation_ready(plan.decode_lanes.front())));
    // A prompt rider and a legacy lane verify cannot share a forward. Use the
    // same proposal and commit path as a batched arm when the backend admits
    // mixed windows and the lanes use greedy target decisions.
    const auto co_forward_lane_speculation = [] {
        static const bool enabled = envcfg::flag("STRIX_SERVE_CO_FORWARD_LANE_SPECULATION", false, EnvFlagMatch::exact);
        return enabled;
    };
    const auto greedy_lane = [&](std::uint32_t id) {
        const auto& lane = *lanes_[id];
        return !lane.sampler && !lane.request.selection;
    };
    const bool mixed_lane_policy = !ordinary_batch_policy && speculate && config_.unified_token_budget &&
        mixed_windows && !plan.decode_lanes.empty() && co_forward_lane_speculation() &&
        (!lane_speculation.model_only || backend_.device_drafts()) &&
        std::ranges::all_of(plan.decode_lanes, greedy_lane);
    const bool batch_policy = ordinary_batch_policy || mixed_lane_policy;
    const bool cost_controlled = live_lanes > 1U && lane_speculation.cost_policy != LaneCostPolicy::legacy;
    const bool adaptive_geometry = config_.adaptive_draft_depth && !any_ride && !config_.uniform_verify_windows &&
        plan.decode_lanes.size() >= spec::kAdaptiveDraftMinLanes && backend_.max_batch_verify_rows() > 1U &&
        std::ranges::all_of(plan.decode_lanes, greedy_lane);
    std::uint32_t joint_rows = 0U;
    if (mixed_lane_policy) {
        joint_rows = std::min({backend_.rows_per_round(), decode_tokens, mixed_budget - rider_rows,
                               fwd.unified_verify_rows == 0U ? mixed_budget : fwd.unified_verify_rows});
    } else if (ordinary_batch_policy) {
        joint_rows = std::min({backend_.rows_per_round(), backend_.max_round_verify_rows(), decode_tokens});
        if (lane_speculation.verify_pass != MixedVerifyPass::split) {
            const auto physical_rows = backend_.max_batch_verify_rows();
            const auto decoding = plan.decode_lanes.size();
            const bool full_pass = physical_rows > 1U && physical_rows <= decoding;
            const bool split_greedy = speculate && lane_speculation.verify_pass == MixedVerifyPass::prefer_single &&
                full_pass && joint_rows > decoding && !any_ride && backend_.device_drafts() &&
                std::ranges::all_of(plan.decode_lanes, greedy_lane);
            if (!split_greedy) joint_rows = std::min(joint_rows, physical_rows);
        }
    }
    const bool batch_available = (!any_ride || (config_.unified_token_budget && mixed_windows)) && !plan.decode_lanes.empty() &&
                                 joint_rows > plan.decode_lanes.size();
    if (batch_policy) speculate = speculate && batch_available;
    else if (co_forward) speculate = false;
    const char* lane_cost_reason = nullptr;
    if (cost_controlled) {
        // Price native batches on idle, greedy decode rounds alone. The
        // physical pass must hold the anchors and at least one full draft layer.
        const auto width = plan.decode_lanes.size();
        if (lane_speculation.cost_policy != LaneCostPolicy::measured)
            lane_cost_reason = lane_cost_mode(lane_speculation.cost_policy);
        else if (live_lanes > lane_speculation.max_live) lane_cost_reason = "live-limit";
        else if (width < 2U || any_ride || prompt_rows != 0U || !std::ranges::all_of(plan.decode_lanes, greedy_lane))
            lane_cost_reason = "ineligible-round";
        else if (!ordinary_batch_policy || !backend_.device_drafts() || !backend_.proposes_in_round())
            lane_cost_reason = "no-batched-drafter";
        else if (!batch_available || std::min(joint_rows, backend_.max_batch_verify_rows()) / width < 2U)
            lane_cost_reason = "verify-pass-budget";
        speculate = speculate && lane_cost_reason == nullptr;
    }
    // Batched arms compare the same decoding width. Prompt-only slots still
    // count against admission but do not change the target's row geometry.
    const auto lane_select_width = batch_policy ? static_cast<std::uint32_t>(plan.decode_lanes.size()) : live_lanes;
    LaneRegime* lane_regime = nullptr;
    std::size_t lane_arm = spec::ArmSelector::kNone;
    std::size_t step_emitted = 0;  // ids emitted by this step's decode (speculator steps and round)
    if (speculate && !cost_controlled && lane_speculation.select_by_live && lane_select_width >= 2U &&
        !(batch_policy && adaptive_geometry)) {
        if (lane_regimes_.size() <= lane_select_width) lane_regimes_.resize(lane_select_width + 1U);
        auto& slot = lane_regimes_[lane_select_width];
        if (!slot) slot = std::make_unique<LaneRegime>(lane_speculation);
        lane_regime = slot.get();
        if (prompt_rows == 0U && !any_ride) lane_arm = lane_regime->selector.begin_pass(0, ~0U);
        const std::size_t arm = lane_arm != spec::ArmSelector::kNone ? lane_arm : lane_regime->selector.active();
        speculate = arm == lane_regime->lanes;
        ++lane_select_steps_[speculate ? 1 : 0];
    }
    const auto end_lane_select = [&](double ms) {
        if (lane_arm == spec::ArmSelector::kNone) return;
        round.round_emitted.assign(step_emitted, 0U);  // the selector reads the count (its arms follow no stream)
        lane_regime->selector.end_pass(lane_arm, round.round_emitted, ms);
        lane_arm = spec::ArmSelector::kNone;
    };
    const bool batch_speculate = batch_policy && speculate;
    // A native round drafter already supplies a batch through propose_round.
    // Other backends collect the persistent lane speculators' model jobs here.
    const bool block_offers = batch_speculate && !backend_.device_drafts();
    const auto start_speculator = [&](Lane& l, std::uint32_t id) -> LaneSpeculator& {
        auto& sp = l.speculator;
        if (!sp) sp = std::make_unique<LaneSpeculator>(backend_, id, config_.lane_speculation, lane_spec_rows_, l.sampler.get());
        if (!sp->active()) {
            // the stream is the prompt then the emitted ids; its last token is the pending one (not committed)
            std::vector<std::uint32_t> stream = l.request.prompt;
            stream.insert(stream.end(), l.result.ids.begin(), l.result.ids.end());
            if (stream.size() != l.position + 1U || stream.back() != l.pending)
                throw std::logic_error("cohort decoder: lane speculation out of step with the lane");
            const bool resume = sp->started();
            const std::uint64_t refused = sp->ready_refusals();
            sp->start(l.pending, stream);
            lane_spec_ready_false_ += sp->ready_refusals() - refused;
            if (resume) {
                ++lane_spec_resumes_;
                ++l.spec_resumes;
            }
            if (sp->lookup_only() && !l.spec_lookup_only) {
                l.spec_lookup_only = true;
                ++lane_spec_lookup_only_;
            }
        }
        return *sp;
    };
    auto spec_rows = speculate ? 1U + spec::draft_depth_for_lanes(
        lane_speculation.max_draft_by_live, live_lanes, lane_speculation.max_rows - 1U) : 0U;
    if (speculate && !batch_policy && !plan.decode_lanes.empty())
        spec_rows = std::min(spec_rows, decode_tokens / static_cast<std::uint32_t>(plan.decode_lanes.size()));
    const bool resident_scope = speculate && !batch_policy && live_lanes == 1U && !any_ride;
    const bool native_scope = live_lanes == 1U && !any_ride &&
        resolve_decode_route(config_.decode_route, live_lanes) == DecodeRoute::native;
    const auto native_rows = native_scope ? std::min(decode_tokens, backend_.rows_per_forward()) : 0U;
    for (const auto id : plan.decode_lanes) {
        Lane& l = *lanes_[id];
        l.decoded = true;  // a decode pass (round or speculator step) runs for it in this step
        const bool greedy = !l.sampler && !l.request.selection;
        const bool coupled_window = l.sampled_drafts && l.sampler && l.sampler->coupled();
        if (block_offers && (greedy || (coupled_window && backend_.reads_mixed_window_rows()))) {
            decode_ids.push_back(id);
            continue;
        }
        const bool try_resident = resident_scope && (!l.sampler || config_.sampled_drafts) &&
            backend_.resident_draft_available(l.sampler != nullptr);
        const bool use_native = native_scope && !l.request.selection && native_rows != 0U &&
            (greedy || (l.sampler && l.sampler->coupled() && backend_.samples_policy_on_device(l.sampler->policy())));
        if (use_native || (speculate && !batch_policy && !l.request.selection &&
                           (greedy || try_resident || coupled_window))) {
            const double s0 = now_ms();
            const std::uint64_t left = token_limit(l.request) - l.result.ids.size();
            const std::uint64_t room_pos = backend_.max_positions() - l.position;
            const std::uint64_t window = std::max<std::uint32_t>(backend_.max_window(id), 1U);
            const auto available = use_native ? native_rows : std::min(lane_spec_rows_, spec_rows);
            const auto room = static_cast<std::uint32_t>(std::min({left, room_pos, window, std::uint64_t{available}}));
            exec::ResidentDraftVerifyOutput native{};
            if (!use_native && try_resident && room > 1U) {
                try {
                    native = backend_.resident_draft_step(id, l.pending, l.position, room, l.request.stop, l.sampler.get());
                } catch (const std::runtime_error& ex) {
                    done.emplace_back(&l, std::string("resident draft: ") + ex.what());
                    continue;
                }
            }
            if (use_native || native.keep != 0U || (!lane_speculation.model_only && (greedy || coupled_window))) {
                spec::StepRecord record{};
                std::vector<std::uint32_t> legacy_ids;
                std::span<const std::uint32_t> out;
                if (use_native) {
                    if (l.speculator && l.speculator->active()) l.speculator->suspend();
                    try {
                        auto* draft_policy = !l.sampler || l.sampled_drafts ? round.native_draft.get() : nullptr;
                        record = round.native_lane.step(backend_, draft_policy,
                            {l.order, l.position, id, l.pending, room, l.request.stop, l.sampler.get()});
                    } catch (const std::runtime_error& ex) {
                        done.emplace_back(&l, std::string("native lane decode: ") + ex.what());
                        continue;
                    }
                    out = round.native_lane.emitted();
                    ++l.result.native_steps;
                } else if (native.keep != 0U) {
                    if (native.status != exec::ResidentDraftVerifyStatus::committed || native.keep > room ||
                        native.proposed >= room || native.proposed >= exec::kResidentDraftVerifyRows ||
                        native.keep > exec::kResidentDraftVerifyRows || native.frontier != l.position + native.keep)
                        throw std::logic_error("cohort decoder: invalid resident draft publication");
                    if (l.speculator && l.speculator->active()) l.speculator->suspend();
                    record.rows = native.proposed + 1U;
                    record.accepted = native.accepted;
                    record.emitted = native.keep;
                    out = std::span(native.ids).first(native.keep);
                    ++l.resident_draft_steps;
                } else {
                    auto& sp = start_speculator(l, id);
                    spec::StepParams params;
                    params.remaining = params.max_rows = room;
                    params.context = l.position;
                    params.live_lanes = live_lanes;
                    params.stop_tokens = l.request.stop;
                    record = sp.step(legacy_ids, params);
                    out = legacy_ids;
                }
                if (record.emitted == 0U || out.empty() || out.size() > room)
                    throw std::logic_error("cohort decoder: lane speculation produced an invalid window");
                if (!use_native) {
                    ++lane_spec_steps_;
                    ++l.spec_steps;
                }
                rows_ += record.rows;
                spec_physical += record.rows;
                if (receipt_on)
                    for (std::uint32_t depth = 1; depth < record.rows; ++depth) receipt.add_draft_depth(depth);
                l.result.steps += 1;
                l.result.drafted += record.rows - 1U;
                l.result.accepted += record.accepted;
                l.position += out.size();
                step_emitted += out.size();
                if (l.drafter) {
                    if (l.spec_unseen.empty()) l.spec_anchor = l.pending;
                    l.spec_unseen.insert(l.spec_unseen.end(), out.begin(), out.end());
                }
                if (deliver(l, out, id)) done.emplace_back(&l, std::string());
                const double elapsed = now_ms() - s0;
                spec_ms += elapsed;
                ++decode_passes_;
                timeline("decode", l, record.rows, s0, elapsed);
                ++spec_lanes;
                continue;
            }
        }
        if (l.speculator && l.speculator->active()) {
            l.speculator->suspend();
            ++lane_spec_suspends_;
            ++l.spec_suspends;
        }
        // Seed only at the first context-draft round, before replaying any intervening lone-lane outputs.
        if (l.drafter && !l.draft_prompt_indexed) l.index_draft_prompt();
        if (!l.spec_unseen.empty()) {
            if (l.drafter) {
                // one observe-only cycle: the context drafter's context follows the lane (pending, then the ids)
                std::vector<double> unused;
                (void)l.drafter->begin_cycle(l.spec_anchor, std::span<const std::uint32_t>(), 0U, 0U, unused,
                                             config_.min_p);
                l.drafter->finish_cycle(l.spec_unseen);
            }
            l.spec_unseen.clear();
        }
        decode_ids.push_back(id);
    }
    if (spec_lanes != 0U) decode_ms_ += spec_ms;

    // 3. Decode round: every decoding lane holds its certain row; draft rows are bought by plan_rows.
    const double t0 = now_ms();
    auto& run = round.run;
    run.clear();
    for (const auto id : decode_ids) run.push_back(lanes_[id].get());
    // Legacy riding fills the forward after the lane plan. Chunked service already got its grants from StepPlanner.
    if (any_ride && !co_forward) {
        const std::uint32_t forward_rows = backend_.rows_per_forward();
        const auto cap = std::min(forward_rows, decode_tokens - spec_physical);
        std::uint64_t room = std::min<std::uint64_t>(fwd.rows, cap > run.size() ? cap - run.size() : 0U);
        auto& candidates = round.others;
        candidates.clear();
        for (std::size_t i = 0; i < lanes_.size(); ++i)
            if (ride[i] != 0) candidates.push_back(static_cast<std::uint32_t>(i));
        std::sort(candidates.begin(), candidates.end(), [&](auto a, auto b) { return lanes_[a]->order < lanes_[b]->order; });
        for (const auto slot : candidates) {
            const Lane& l = *lanes_[slot];
            const auto take = static_cast<std::uint32_t>(std::min<std::uint64_t>({fwd.piece(l.prompt_read == 0U),
                                                                                l.prompt_left(), room}));
            if (take == 0U) continue;
            add_rider(slot, take);
            room -= take;
        }
    }
    // After the forward: the riders' rows are committed (prefill semantics), then their first ids (emit_first).
    const auto advance_riders = [&](double start_ms, double duration_ms) {
        for (const auto& m : riders) {
            Lane& l = *lanes_[m.lane];
            l.riding = true;
            // Legacy chunk bookkeeping describes the separate route's next unbroken call.
            if (co_forward) l.region_end = l.chunk_end = 0U;
            l.prompt_read += m.tokens.size();
            l.position += m.tokens.size();
            timeline("prefill", l, m.tokens.size(), start_ms, duration_ms);
            if (l.request.prefilled) l.request.prefilled(l.prompt_read);
        }
        forward_prompt_rows_ += rider_rows;
        prefill_rows_ += rider_rows;
        ++forward_prompt_passes_;
        for (const auto& m : riders) emit_first(m.lane);
    };
    // trace_steps: one line per step, after its accounting (debt_ms is the decode still owed after this step).
    CohortVerifyWork work;
    double row_plan_ms = 0.0;
    const auto write_receipt = [&](std::uint32_t lanes, std::uint32_t useful, double decision_ms, double commit_ms) {
        if (!receipt_on) return;
        const auto end = stamp();
        receipt.lanes = lanes;
        receipt.set_rows(useful + (work.physical_rows > useful - spec_physical
            ? work.physical_rows - (useful - spec_physical) : 0U), useful);
        receipt.emitted -= prefill_emitted;
        receipt.prompt_unit_ran = prompt_rows != 0U || rider_rows != 0U;
        receipt.total_ms = millis(end - decode_begin);
        receipt.host_ms = std::max(0.0, receipt.total_ms - receipt.draft_ms - receipt.verify_ms);
        receipt.begin_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(decode_begin.time_since_epoch()).count();
        receipt.end_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();
        std::fprintf(stderr,
                     "%s admission_ms=%.6f prompt_ms=%.6f prompt_rows=%llu spec_ms=%.6f decision_ms=%.6f "
                     "commit_ms=%.6f row_plan_ms=%.6f queue_depth=%llu capacity_blocks=%llu physical_cap=%u graph_captures=%u "
                     "graph_replays=%u eager_passes=%u pass_rows=%u h2d_bytes=%llu d2h_bytes=%llu d2d_bytes=%llu\n",
                     format_cycle_receipt(receipt, steps_).c_str(), admission_ms, prompt_ms,
                     static_cast<unsigned long long>(prompt_rows), spec_ms, decision_ms, commit_ms, row_plan_ms,
                     static_cast<unsigned long long>(external_queued + waiting_.size()),
                     static_cast<unsigned long long>(admission_blocked_ - blocked_before),
                     co_forward ? mixed_budget : backend_.rows_per_forward(), work.captures, work.replays, work.eager, work.max_pass_rows, static_cast<unsigned long long>(work.h2d_bytes),
                     static_cast<unsigned long long>(work.d2h_bytes), static_cast<unsigned long long>(work.d2d_bytes));
    };
    const auto trace = [&](std::size_t decode_lanes, double decode_ms) {
        if (decode_lanes != 0U)
            backend_.trace_decode_round(steps_, run.empty() ? CohortVerifyWork{} : work, spec_lanes, spec_physical);
        if (!config_.trace_steps) return;
        const double end = now_ms();
        std::size_t waiting = 0;
        for (const auto& s : step_lanes) waiting += s.prompt ? 1U : 0U;
        std::fprintf(stderr,
                     "cohort-trace step %llu start_ms %.3f idle_ms %.3f prompt_rows %llu prompt_ms %.3f decode_lanes %zu "
                     "decode_ms %.3f step_ms %.3f prompts_waiting %zu debt_ms %.3f mixed_prompt_rows %u grouped_members %zu mixed_prompt_members %zu\n",
                     static_cast<unsigned long long>(steps_), step_start_ms,
                     last_step_end_ms_ > 0.0 ? step_start_ms - last_step_end_ms_ : 0.0,
                     static_cast<unsigned long long>(prompt_rows), prompt_ms, decode_lanes, decode_ms,
                     end - step_start_ms, waiting, planner_.debt_ms(), rider_rows, group.size() > 1U ? group.size() : 0U, riders.size());
        last_step_end_ms_ = end;
    };
    if (run.empty() && !riders.empty()) {  // a prompt-only batch, or legacy riders beside lone-lane speculation
        const double r0 = now_ms();
        try {
            backend_.verify_with_prompts(riders, {}, {}, {});
            const double ms = now_ms() - r0;
            prompt_ms += ms;
            prompt_ms_ += ms;
            prompt_rows += rider_rows;
            if (co_forward) {
                ++prefill_passes_;
                work = backend_.verify_work();
            }
            advance_riders(r0, ms);
        } catch (const std::exception& ex) {
            const auto fail = [&] {
                std::erase_if(done, [&](const auto& entry) { return std::ranges::find(rider_run, entry.first) != rider_run.end(); });
                fail_lanes(rider_run, std::string("prefill: ") + ex.what());
                for (auto& [l, error] : done) finish(*l, std::move(error));
                done.clear();
            };
            if (dynamic_cast<const std::logic_error*>(&ex) != nullptr) {
                cleanup_keeping_contract_error(fail);
                throw;
            }
            fail();
            return;
        }
    }
    if (run.empty()) {
        end_lane_select(spec_ms);
        planner_.account(prompt_ms, spec_ms, 0.0, prompt_rows);
        trace(spec_lanes, spec_ms);
        receipt.forwards = static_cast<std::uint32_t>(spec_lanes) + (co_forward ? std::max(1U, work.passes) : 0U);
        write_receipt(static_cast<std::uint32_t>(spec_lanes), spec_physical + (co_forward ? rider_rows : 0U), 0.0, 0.0);
        for (auto& [l, error] : done) finish(*l, std::move(error));
        return;
    }
    const std::size_t n = run.size();
    const auto decode_cap = decode_tokens - spec_physical;
    const auto native_verify_rows = adaptive_geometry
        ? std::min({backend_.rows_per_round(), backend_.max_round_verify_rows(), decode_cap}) : 0U;
    const bool priced_depth = cost_controlled && batch_speculate;
    const bool adaptive = priced_depth || (!cost_controlled && adaptive_geometry && riders.empty() &&
        (batch_speculate || (!batch_policy && !speculate && native_verify_rows > n &&
                             backend_.device_drafts() && backend_.proposes_in_round())));
    auto& demands = round.demands;
    demands.resize(n);
    const auto draft_begin = stamp();
    const bool price_mixed = !cost_controlled && !adaptive && config_.price_mixed_rows && n > 1U && riders.empty();
    const double proposal_begin_ms = price_mixed ? now_ms() : 0.0;
    const auto ordinary_rows = co_forward ? mixed_budget
        : batch_speculate ? joint_rows : adaptive ? native_verify_rows : std::min(backend_.rows_per_round(), decode_cap);
    const auto samples_draft_window = [&](const Lane* lane) {
        return lane->sampled_drafts &&
            (!batch_speculate || !config_.batch_coupled_drafts_only || lane->sampler->coupled());
    };
    const auto scored_rows = backend_.max_scored_verify_rows();
    // A native co-forward has a separate compact score budget, below.
    const bool retain_mixed_scores = co_forward || scored_rows == 0U || n < scored_rows;
    const auto backend_rows = !co_forward && scored_rows != 0U && retain_mixed_scores && n > 1U &&
        max_draft_for_live(config_, live_lanes) != 0U && std::ranges::any_of(run, samples_draft_window)
        ? std::min(scored_rows, ordinary_rows) : ordinary_rows;
    const auto batch_rows = config_.uniform_verify_windows
        ? std::min(backend_rows, backend_.max_batch_verify_rows()) : 0U;
    const bool uniform = batch_rows >= n;
    // Pricing decides which rows to buy within the admitted geometry. It cannot
    // reopen a depth that the live-width policy declined or that no pass can fit.
    const auto width = static_cast<std::uint32_t>(n);
    auto verify_budget = uniform ? batch_rows : backend_rows - rider_rows;
    if (co_forward && config_.unified_token_budget) verify_budget = std::min(verify_budget, backend_.rows_per_round());
    if (co_forward && config_.unified_token_budget && fwd.unified_verify_rows != 0U) {
        if (mixed_prompt_admission_) {
            // The one-row provisional grant guarantees progress for the head.
            // Reserve a score only if that grant would complete its prompt.
            const auto terminal = riders.front().final ? 1U : 0U;
            const auto safe = std::max(fwd.unified_verify_rows, width + terminal);
            verify_budget = std::min(verify_budget, safe - terminal);
        } else {
            const auto cap = std::max(fwd.unified_verify_rows, active_lanes);
            verify_budget = std::min(verify_budget, cap - (active_lanes - width));
        }
    }
    const auto spare = verify_budget > width ? verify_budget - width : 0U;
    // The adaptive policy reserves the anchors itself and buys depth within
    // the same spare rows, so it starts from the configured maximum.
    auto draft_cap = std::min(adaptive && !priced_depth ? config_.max_draft : max_draft_for_live(config_, live_lanes), spare);
    if (mixed_lane_policy && batch_speculate) {
        // A lane-only policy can have zero ordinary round depth. Its own
        // depth remains bounded by the unified verify grant.
        const auto lane_cap = std::min(spec_rows, lane_spec_rows_) - 1U;
        if (config_.max_draft == 0U) draft_cap = spare;
        draft_cap = std::min({draft_cap, lane_cap, joint_rows - width});
    } else if (batch_policy || cost_controlled) {
        draft_cap = batch_speculate
            ? std::min({draft_cap, spec_rows - 1U, joint_rows - static_cast<std::uint32_t>(n)}) : 0U;
    }
    if (co_forward && !mixed_windows) draft_cap = 0U;
    if (uniform) draft_cap = std::min(draft_cap, batch_rows / static_cast<std::uint32_t>(n) - 1U);
    const auto physical = backend_.max_batch_verify_rows();
    spec::RoundDepth* depth_policy = nullptr;
    spec::RoundDepth::Choice depth_choice{};
    std::uint32_t priced_cap = 0U;
    if (adaptive) {
        // One anchor per lane is reserved before buying any drafts. A partial
        // layer spends at most the remaining budget, in rotating lane order.
        const auto cap = std::min({draft_cap, physical - 1U, spare / width + (spare % width != 0U)});
        const auto single = std::min(cap, physical > width ? physical / width - 1U : 0U);
        std::uint64_t context = 0U;
        for (const Lane* lane : run) context = std::max(context, lane->position);
        if (priced_depth) {
            priced_cap = std::min(single, spare / width);
            auto legal_depth = priced_cap;
            for (std::size_t k = 0; k < n; ++k) {
                const auto& lane = *run[k];
                legal_depth = spec::round_proposal_room({token_limit(lane.request) - lane.result.ids.size(),
                    backend_.max_positions() - lane.position - 1U, backend_.max_window(decode_ids[k]),
                    legal_depth, false});
            }
            if (legal_depth == 0U) {
                lane_cost_reason = "no-full-window";
            } else {
                const auto key = std::tuple{n, spec::context_bin(context), verify_budget, physical, priced_cap};
                depth_policy = &round.draft_depths.try_emplace(key, priced_cap, priced_cap).first->second;
                // One observation per candidate before selection. Losing
                // depths stay off in this regime without periodic trial rounds.
                depth_choice = depth_policy->choose(true, 1.0, legal_depth, false);
                lane_cost_reason = depth_choice.probe ? "probe" : depth_choice.depth == 0U ? "plain-wins" : "draft-wins";
            }
        } else {
            const auto key = std::tuple{n, spec::context_bin(context), verify_budget, physical, cap};
            depth_policy = &round.draft_depths.try_emplace(key, cap, single).first->second;
            depth_choice = depth_policy->choose(prompt_rows == 0U);
        }
        draft_cap = depth_choice.depth;
    }
    // Round arms (CohortConfig::round_arms): 0 = drafts (device + context), 1 = context only, 2 = off.
    const bool device_on = backend_.device_drafts();
    bool any_context = false;
    for (const Lane* l : run) any_context = any_context || l->drafter != nullptr;
    std::size_t round_kind = 0, round_arm = spec::ArmSelector::kNone;
    RoundRegime* regime = nullptr;
    RoundRegime::MixedCosts* mixed_costs = nullptr;
    // The batch selector owns these two arms. A nested source selector can
    // turn its draft probe into a plain round or switch its incumbent midway.
    const bool select_arm = !cost_controlled && !adaptive && config_.round_arms.enabled &&
                            n >= std::max(config_.round_arms.min_lanes, 2U) &&
                            !(batch_policy && lane_speculation.select_by_live);
    const bool observe_plain = price_mixed && batch_available;
    if ((observe_plain || ((price_mixed || select_arm) && draft_cap != 0U)) && (device_on || any_context)) {
        const auto regime_index = round_regime_index(n);
        if (round_regimes_.size() <= regime_index) round_regimes_.resize(regime_index + 1U);
        auto& slot = round_regimes_[regime_index];
        if (!slot) {
            slot = std::make_unique<RoundRegime>(config_.round_arms.selector);
            slot->kind[0] = slot->selector.add("drafts");
            if (device_on && any_context) slot->kind[1] = slot->selector.add("context");
            slot->kind[2] = slot->selector.add("off");
        }
        regime = slot.get();
        if (price_mixed && config_.learn_cost) {
            std::uint64_t context = 0;
            for (const Lane* l : run) context = std::max(context, l->position);
            mixed_costs = &regime->mixed_costs[{n, spec::context_bin(context)}];
        }
        // a round of host-scale cost (below min_round_ms) is noise, not a measured rate: the active arm runs it
        if (select_arm && riders.empty() && last_decode_ms_ >= config_.round_arms.min_round_ms)
            round_arm = regime->selector.begin_pass(0, ~0U);
        const std::size_t arm = round_arm != spec::ArmSelector::kNone ? round_arm : regime->selector.active();
        for (std::size_t k = 0; k < 3; ++k)
            if (regime->kind[k] == arm) round_kind = k;
        if (select_arm) ++round_arm_rounds_[round_kind];
        if (round_kind == 2U) draft_cap = 0U;
    }
    const bool drafts_on_device = device_on && round_kind == 0U;
    auto& device = round.device;
    auto& device_p = round.device_p;
    auto& acc = round.acc;
    auto& device_acc = round.device_acc;
    // Each lane's draft room, first for every lane: a drafter that serves the round's lanes in one pass gets them all
    // at once (CohortBackend::propose_round) before the per-lane proposals below.
    auto& rooms = round.rooms;
    auto& proposals = round.proposals;
    rooms.resize(n);
    proposals.clear();
    const auto max_positions = backend_.max_positions();
    const auto plan_bank = static_cast<std::size_t>(steps_ & 1U);
    std::size_t lookahead_hits = 0U;
    for (std::size_t k = 0; k < n; ++k) {
        const Lane& l = *run[k];
        auto& prepared = round.decode[k].prepared;
        prepared = nullptr;
        if (!round.lookahead.empty()) {
            const auto& next = round.lookahead[decode_ids[k]][plan_bank];
            if (next.step == steps_ && next.group.generation == l.order + 1U &&
                next.group.position == l.position && next.emitted == l.result.ids.size() &&
                next.sample.sampler == l.sampler.get()) {
                prepared = &next;
                ++lookahead_hits;
            }
        }
        const std::uint64_t left = prepared ? prepared->remaining : token_limit(l.request) - l.result.ids.size();
        const std::uint64_t room_pos = prepared ? prepared->room_positions : max_positions - l.position - 1U;
        const bool score_window = samples_draft_window(&l) && (n == 1U ||
            (retain_mixed_scores && backend_.reads_mixed_window_rows()));
        const bool one_row = (l.request.selection && (l.request.selection_reads_logits || batch_speculate)) ||
                             (l.sampler && !score_window);
        auto window = backend_.max_window(decode_ids[k]);
        if (co_forward && config_.unified_token_budget && fwd.unified_window_rows != 0U)
            window = std::min(window, fwd.unified_window_rows);
        const auto window_cap = batch_speculate && !mixed_lane_policy
            ? std::min(window, backend_.max_batch_verify_rows()) : window;
        rooms[k] = spec::round_proposal_room({left, room_pos, window_cap, draft_cap, one_row});
    }
    const bool cap_round_proposals = drafts_on_device && backend_.proposes_in_round() &&
        (price_mixed || (co_forward && config_.unified_token_budget));
    const bool dynamic_depth_available = config_.dynamic_draft_depth && !uniform && draft_cap != 0U &&
        backend_.max_batch_verify_rows() > 1U &&
        (drafts_on_device || block_offers) &&
        std::ranges::all_of(run, [](const Lane* lane) { return !lane->sampler || lane->sampler->coupled(); });
    const bool dynamic_depth = dynamic_depth_available && !priced_depth;
    const auto base_row_cost = fitted_cost(sums_, config_, width);
    const auto mixed_row_cost = [&](double proposal_ms) {
        const auto verify_prices = mixed_costs ? std::span<const double>(mixed_costs->verify_ms)
                                              : std::span<const double>{};
        const double plain_ms = n <= verify_prices.size() && verify_prices[n - 1U] > 0.0
            ? verify_prices[n - 1U]
            : base_row_cost.fixed_ms + (base_row_cost.row_ms + base_row_cost.lane_ms) * static_cast<double>(n);
        const double row_ms = mixed_costs && mixed_costs->row_ms >= 0.0 ? mixed_costs->row_ms
            : config_.prior.row_ms + config_.prior.draft_row_ms;
        return CycleCost{plain_ms, 0.0, 0.0, row_ms, proposal_ms + config_.prior.draft_fixed_ms, verify_prices};
    };
    if (dynamic_depth) {
        auto& lanes = round.proposal_depth_lanes;
        lanes.clear();
        for (const Lane* lane : run) lanes.push_back({lane->tried, lane->kept, lane->last_draft_depth});
        const auto cost = price_mixed ? mixed_row_cost(0.0) : base_row_cost;
        round.proposal_depth.plan(rooms, lanes, spare, decode_passes_, cost, config_.accept_prior, config_.accept_weight);
    } else if (adaptive || batch_speculate || cap_round_proposals) {
        spec::cap_round_proposal_rooms(rooms, round.bounded_rooms, spare, decode_passes_ % n);
    }
    if (drafts_on_device) {
        for (std::size_t k = 0; k < n; ++k) {
            const Lane& l = *run[k];
            if (rooms[k] == 0U || (l.sampler && !l.sampled_drafts)) continue;
            proposals.push_back({decode_ids[k], rooms[k], l.order + 1U, l.position, l.pending,
                l.sampler ? CohortOutput::sampled : CohortOutput::greedy, l.sampler.get()});
        }
    }
    auto& chain_jobs = round.chain_jobs;
    chain_jobs.clear();
    const auto reserve_resident = [&] {
        const auto stop_ids = std::accumulate(run.begin(), run.end(), std::size_t{0},
            [](std::size_t count, const Lane* lane) { return count + lane->request.stop.size(); });
        return backend_.reserve_resident_round(proposals, stop_ids);
    };
    const bool has_sampler = std::ranges::any_of(run, [](const Lane* lane) { return lane->sampler != nullptr; });
    const auto resident_eligible = [&](std::size_t k) {
        const auto& lane = *run[k];
        if (lane.request.selection || (!has_sampler && lane.drafter && !config_.resident_drafts_with_lookup)) return false;
        if (!lane.sampler) return true;
        return lane.sampled_drafts && lane.sampler->coupled() && !lane.sampler->rng_digest() &&
            lane.sampler->options().force_reject_row == TokenSamplerOptions::forced_rejection_off &&
            device_draft_sampling_enabled(lane.sampler->policy()) && rooms[k] < spec::sampled_window_max_rows &&
            lane.request.stop.size() <= spec::sampled_window_max_stops;
    };
    const bool resident_drafts = dynamic_depth_available && config_.device_greedy_prefix && n > 1U && !proposals.empty() &&
        !co_forward && !block_offers && resident_round_inputs_enabled() &&
        resident_round_fits(rooms, physical) &&
        (!has_sampler || (backend_.supports_resident_sampled() && backend_.samples_windows_in_round() &&
            std::ranges::any_of(proposals, [](const auto& proposal) { return proposal.sampler != nullptr; }) &&
            envcfg::flag("STRIX_SERVE_RESIDENT_SAMPLED_DRAFTS", true))) &&
        std::ranges::all_of(std::views::iota(std::size_t{0}, n), resident_eligible) && reserve_resident();
    const bool resident_sampled = resident_drafts && has_sampler;
    if (resident_drafts) {
        std::size_t offer = 0;
        for (std::size_t k = 0; k < n; ++k) {
            if (rooms[k] == 0U) continue;
            const auto& reserved = proposals[offer++];
            if (reserved.lane != decode_ids[k] || reserved.room > rooms[k])
                throw std::logic_error("cohort backend expanded or reordered a resident proposal grant");
            rooms[k] = reserved.room;
        }
    }
    const auto prepare_drafts = [&] {
        for (std::size_t k = 0; block_offers && k < n; ++k) {
            auto& temp = round.decode[k];
            temp.offer.reset();
            if ((run[k]->sampler && (!run[k]->sampled_drafts || !run[k]->sampler->coupled() ||
                                     !backend_.reads_mixed_window_rows())) ||
                run[k]->request.selection) continue;
            Lane& l = *run[k];
            if (l.speculator && l.speculator->active() && l.speculator->chained() &&
                !backend_.lane_speculation_ready(decode_ids[k])) {
                l.speculator->suspend();
                ++lane_spec_suspends_;
                ++l.spec_suspends;
            }
            auto& sp = start_speculator(l, decode_ids[k]);
            spec::StepParams params;
            params.remaining = params.max_rows = rooms[k] + 1U;
            params.context = l.position;
            params.live_lanes = live_lanes;
            params.stop_tokens = l.request.stop;
            temp.offer.emplace(sp.offer(params));
            if (temp.offer->plan.chain_depth != 0U) chain_jobs.push_back(sp.chain_job(*temp.offer));
        }
        if (!chain_jobs.empty()) backend_.draft_chains(chain_jobs);
        if (!resident_drafts && !proposals.empty()) backend_.propose_round(proposals);
    };
    if (batch_speculate) {
        const auto fail_drafts = [&](const std::exception& ex) {
            fail_lanes(std::span<Lane* const>(run.data(), n), std::string("draft: ") + ex.what());
        };
        try {
            prepare_drafts();
        } catch (const std::logic_error& ex) {
            cleanup_keeping_contract_error([&] { fail_drafts(ex); });
            throw;
        } catch (const std::exception& ex) {
            fail_drafts(ex);
            return;
        }
    } else {
        prepare_drafts();
    }

    for (std::size_t k = 0; k < n; ++k) {
        Lane& l = *run[k];
        auto& temp = round.decode[k];
        if (!block_offers) temp.offer.reset();
        auto& drafts = temp.drafts;
        auto& accept = temp.accept;
        auto& device_rows = temp.device_rows;
        drafts.clear();
        accept.clear();
        device_rows = 0;
        const std::uint64_t left = token_limit(l.request) - l.result.ids.size();
        const std::size_t room = rooms[k];
        acc.clear();
        device.clear();
        device_p.clear();
        const auto* probabilities = &acc;
        if (resident_drafts) {
            // Placeholder IDs are valid tokens for a safe anchor-only
            // fallback. The target replaces the admitted prefix on device.
            drafts.assign(room, l.pending);
            acc.assign(room, config_.accept_prior);
            device_rows = room;
            if (l.drafter) {
                // Keep the lookup context current for any later foreground
                // round. The resident target consumes only the model proposal.
                std::vector<double> unused;
                (void)l.drafter->begin_cycle_view(l.pending, {}, 0U, 0U, unused, config_.min_p);
            }
        } else if (temp.offer) {
            temp.offered_block = l.speculator->complete(*temp.offer, acc);
            drafts = temp.offered_block.drafts;
        } else {
            if (drafts_on_device && (!l.sampler || l.sampled_drafts) && room != 0) {
                backend_.propose({decode_ids[k], static_cast<std::uint32_t>(room), l.order + 1U,
                                  l.position, l.pending, l.sampler ? CohortOutput::sampled : CohortOutput::greedy},
                                 device, device_p);
                if (device.size() > room) device.resize(room);
            }
            device_acc.resize(device.size());
            double device_expected = 0.0, chain_p = 1.0;
            for (std::size_t d = 0; d < device.size(); ++d) {
                const double p = d < device_p.size() && std::isfinite(device_p[d]) ? std::clamp(device_p[d], 0.0, 1.0)
                                                                                   : config_.accept_prior;
                device_acc[d] = p;
                device_expected += chain_p *= p;
            }
            if (l.drafter) {
                // room 0 still observes the pending token once (the drafter's context follows the lane). A device proposal
                // is the confident prefix: the context drafter continues it, or replaces it with a long exact copy span
                // expected to deliver more rows.
                const auto replaced = l.drafter->stats().replaced_cycles;
                const bool cold = cold_lookup_enabled() && l.empty_lookups >= kColdLookups && device.empty() &&
                                  (l.empty_lookups - kColdLookups) % kColdProbe != 0U;
                const auto context = l.drafter->begin_cycle_view(l.pending, device, device.size(), cold ? 0U : room, acc,
                                                                config_.min_p,
                                                                device.empty() ? -1.0 : device_expected);
                if (room != 0U) l.empty_lookups = context.empty() ? l.empty_lookups + 1U : 0U;
                if (device.empty() || l.drafter->stats().replaced_cycles != replaced) {
                    drafts.assign(context.begin(), context.end());
                } else {
                    drafts = device;
                    drafts.insert(drafts.end(), context.begin(), context.end());
                    device_acc.insert(device_acc.end(), acc.begin(), acc.end());
                    probabilities = &device_acc;
                    device_rows = device.size();
                }
            } else if (!device.empty()) {
                drafts = device;
                probabilities = &device_acc;
                device_rows = device.size();
            }
        }
        if (drafts.size() > room) drafts.resize(room);
        device_rows = std::min(device_rows, drafts.size());
        accept.push_back(1.0F);
        const double w = temp.offer ? 0.0 : config_.accept_weight;
        for (std::size_t d = 0; d < drafts.size(); ++d) {
            const double claim = d < probabilities->size() ? (*probabilities)[d] : config_.accept_prior;
            const double p = w > 0.0 && d < l.tried.size() ? (l.kept[d] + w * claim) / (l.tried[d] + w) : claim;
            accept.push_back(static_cast<float>(p));
        }
        // drain rate: tokens per step the lane realized so far, this step's full offer counted as one more step
        // (a lane that is not paced realizes what it is offered, so the slowest lane's rate is its potential)
        double chain = 1.0, expected = 1.0;  // the pending row is certain
        for (std::size_t d = 1; d < accept.size(); ++d) expected += chain *= static_cast<double>(accept[d]);
        demands[k].rate = (static_cast<double>(l.result.ids.size()) + expected) / static_cast<double>(l.result.steps + 1U);
        demands[k].lane = decode_ids[k];
        demands[k].remaining_tokens = static_cast<std::uint32_t>(left);
        demands[k].min_rows = 1;
        demands[k].max_rows = 1U + static_cast<std::uint32_t>(drafts.size());
        if (adaptive || dynamic_depth) demands[k].min_rows = demands[k].max_rows;
        demands[k].accept = accept;
        demands[k].waited_ms = l.waited_ms;
    }
    // Draft premium gate (RoundRegime::plain_ms / drafted_ms; STRIX_SERVE_DRAFT_PREMIUM=0 is the off switch).
    if (!dynamic_depth && !price_mixed && regime != nullptr && draft_premium_enabled() && riders.empty()) {
        double extra = 0.0;
        bool any = false;
        for (std::size_t k = 0; k < n; ++k) {
            if (demands[k].max_rows <= 1U) continue;
            any = true;
            double chain = 1.0;
            for (std::size_t d = 1; d < demands[k].accept.size(); ++d) extra += chain *= static_cast<double>(demands[k].accept[d]);
        }
        if (any && regime->plain_n >= 2U && regime->drafted_n >= 1U) {
            // the regime keeps walls per decoding lane (a band mixes lane counts)
            const double per_token = regime->plain_ms;
            const double premium = (regime->drafted_ms - regime->plain_ms) * static_cast<double>(n);
            if (extra * per_token < premium && regime->stripped_run + 1U < kDraftPremiumReprobe) {
                ++regime->stripped_run;
                if (++premium_stripped_rounds_ == 1U || premium_stripped_rounds_ % 256U == 0U)
                    std::fprintf(stderr, "cohort draft-premium stripped=%llu lanes=%zu plain_ms=%.3f drafted_ms=%.3f extra=%.3f\n",
                                 static_cast<unsigned long long>(premium_stripped_rounds_), n, regime->plain_ms,
                                 regime->drafted_ms, extra);
                for (std::size_t k = 0; k < n; ++k) {
                    demands[k].max_rows = 1U;
                    demands[k].accept = demands[k].accept.first(1U);
                }
            } else {
                regime->stripped_run = 0;
            }
        }
    }
    RowLimits row_limits;
    row_limits.rows_per_forward = verify_budget;
    if (!adaptive && !dynamic_depth && config_.verify_first_device_draft && row_limits.rows_per_forward / 2U >= n) {
        for (std::size_t k = 0; k < n; ++k)
            if (round.decode[k].device_rows != 0U && demands[k].max_rows > 1U) demands[k].min_rows = 2U;
    }
    row_limits.uniform_windows = uniform;
    row_limits.drain = waiting_.empty() && external_queued == 0U;
    const double proposal_ms = price_mixed ? now_ms() - proposal_begin_ms : 0.0;
    // Let pricing see the measured proposal cost once there is an actual offer.
    const auto row_cost = price_mixed ? mixed_row_cost(proposal_ms) : base_row_cost;
    const auto plan_begin = stamp();
    const RowPlan& rp = round.row_planner.plan(demands, row_cost, row_limits, config_.accept_prior);
    const auto plan_end = stamp();
    row_plan_ms = millis(plan_end - plan_begin);
    receipt.draft_ms = millis(plan_end - draft_begin);
    auto scratch = std::exchange(verification_, {});
    auto& [groups, tokens, top, keep] = scratch;
    groups.resize(n);
    tokens.clear();
    for (std::size_t k = 0; k < n; ++k) {
        const std::uint32_t rows = std::min(rp.rows.at(k), demands[k].max_rows);
        if (rows == 0) throw std::logic_error("cohort decoder: a running lane was parked (lanes > rows of a forward)");
        const Lane& l = *run[k];
        if (const auto* prepared = round.decode[k].prepared) {
            groups[k] = prepared->group;
        } else {
            const bool reads_scores = l.request.selection ? l.request.selection_reads_logits : l.sampler != nullptr;
            groups[k] = {demands[k].lane, 1U, reads_scores, l.order + 1U, l.position, 0U,
                         l.sampler ? CohortOutput::sampled : reads_scores ? CohortOutput::scores : CohortOutput::greedy};
        }
        groups[k].rows = rows;
        groups[k].offset = static_cast<std::uint32_t>(tokens.size());
        if (receipt_on)
            for (std::uint32_t depth = 1; depth < rows; ++depth) receipt.add_draft_depth(depth);
        tokens.push_back(run[k]->pending);
        const auto& drafts = round.decode[k].drafts;
        tokens.insert(tokens.end(), drafts.begin(), drafts.begin() + (rows - 1U));
    }
    if (co_forward && fill_after_verify) {
        limits.decode_rows = static_cast<std::uint32_t>(tokens.size());
        limits.prompt_row_budget = fwd.rows;
        if (mixed_prompt_admission_ && tokens.size() > n && fwd.unified_verify_rows != 0U)
            limits.terminal_prompts = fwd.unified_verify_rows - limits.decode_rows;
        planner_.plan(step_lanes, limits, plan);
        for (const auto l : plan.overtaken) ++lanes_[l]->overtakes;
        riders.clear();
        rider_run.clear();
        rider_rows = 0U;
        for (const auto& grant : plan.prompt) add_rider(grant.lane, grant.rows);
    }
    std::size_t base = 0;
    for (std::size_t k = 0; k < n; ++k) {
        if (auto& selection = run[k]->request.selection; selection && !run[k]->pass_selects) {
            // one attempt per step; the hint lets the policy prepare the rows' masks while the device runs
            selection->reset();
            selection->expect(std::span<const std::uint32_t>(tokens.data() + base + 1U, groups[k].rows - 1U));
        }
        base += groups[k].rows;
    }
    top.assign(tokens.size(), 0U);
    // A backend failure of the verify or commit fails every lane of this forward (selections discarded, lanes
    // released, budget returned) and leaves the decoder usable; the next step starts clean. Every lane is retired even
    // when a backend release throws (each finish() frees its lane first); the first such error is rethrown once.
    const auto fail_forward = [&](const char* what, const std::exception& ex) {
        for (std::size_t k = 0; k < n; ++k)
            if (auto& selection = run[k]->request.selection) selection->discard();
        verification_ = std::move(scratch);
        cleanup_keeping_contract_error([&] { backend_.discard_verify(); });
        std::erase_if(done, [&](const auto& entry) { return std::ranges::find(rider_run, entry.first) != rider_run.end(); });
        run.insert(run.end(), rider_run.begin(), rider_run.end());
        fail_lanes(run, std::string(what) + ": " + ex.what());
        // Lanes that already finished in this step's speculator pass are not in `run`: finish them as well.
        for (auto& [l, error] : done) finish(*l, std::move(error));
        done.clear();
    };
    const auto verify_begin = stamp();
    const double verify_started_ms = block_offers ? now_ms() : 0.0;
    bool device_prefixes = false;
    auto prepare_next = [&]() noexcept {
        // A single row can advance by one if the lane survives commit. The ID,
        // stop/cancel decision and final group ordering are all bound later.
        for (std::size_t k = 0; k < n; ++k) {
            const auto& input = groups[k];
            const auto& l = *run[k];
            const auto emitted = l.result.ids.size() + 1U;
            const auto limit = token_limit(l.request);
            const auto position = input.position + 1U;
            if (input.rows != 1U || emitted >= limit || position >= max_positions) continue;
            auto& next = round.lookahead[input.lane][plan_bank ^ 1U];
            next.group = input;
            next.group.position = position;
            next.sample = {input.lane, l.sampler.get(), position + 1U, 0U, input.generation};
            next.step = steps_ + 1U;
            next.emitted = emitted;
            next.remaining = limit - emitted;
            next.room_positions = max_positions - position - 1U;
        }
    };
    const bool advance_greedy = decode_advance_enabled() && !round.lookahead.empty() &&
        riders.empty() && waiting_.empty() && external_queued == 0U && tokens.size() == n &&
        (!backend_.live_decode_weight_routes() || backend_.incumbent_decode_weight_route()) &&
        std::ranges::none_of(lanes_, [](const auto& lane) { return lane && (lane->prompt_left() || lane->first_due); }) &&
        std::ranges::all_of(run, [&](const Lane* lane) {
            return !lane->sampler && !lane->request.selection && !lane->speculator && !lane->drafter &&
                lane->result.ids.size() + 1U < token_limit(lane->request) && lane->position + 1U < max_positions;
        });
    DecodeOverlap overlap(prepare_next, advance_greedy);
    try {
        auto forward = [&] {
            if (resident_drafts) {
                round.stops.clear();
                for (const Lane* lane : run) round.stops.push_back(lane->request.stop);
                round.greedy_keep.assign(n, 0U);
                round.resident_usable.assign(n, 1U);
                if (resident_sampled)
                    backend_.verify_resident_sampled(groups, tokens, top, round.stops, round.resident_usable);
                else
                    backend_.verify_resident_greedy(groups, tokens, top, round.stops, round.greedy_keep, round.resident_usable);
                if (std::ranges::any_of(std::views::iota(std::size_t{0}, n), [&](std::size_t k) {
                        return round.resident_usable[k] == 0U || round.resident_usable[k] > groups[k].rows ||
                            (!resident_sampled &&
                                (round.greedy_keep[k] == 0U || round.greedy_keep[k] > round.resident_usable[k]));
                    })) throw std::logic_error("cohort backend: invalid resident proposal prefix");
                device_prefixes = !resident_sampled;
            } else if (riders.empty()) {
                if (config_.device_greedy_prefix && n > 1U && tokens.size() > n &&
                    std::ranges::none_of(run, [](const Lane* lane) { return lane->sampler || lane->request.selection; })) {
                    round.stops.clear();
                    for (const Lane* lane : run) round.stops.push_back(lane->request.stop);
                    round.greedy_keep.assign(n, 0U);
                    device_prefixes = backend_.verify_greedy_prefixes(groups, tokens, top, round.stops, round.greedy_keep);
                }
                if (!device_prefixes) backend_.verify(groups, tokens, top);
            } else {
                backend_.verify_with_prompts(riders, groups, tokens, top);
            }
        };
        if (round.lookahead.empty()) forward();
        else backend_.with_decode_overlap(overlap, std::ref(forward));
        receipt.verify_ms = millis(stamp() - verify_begin);
        if (riders.empty() || co_forward) work = backend_.verify_work();
        if (!riders.empty()) advance_riders(t0, config_.timeline ? timeline_now_ms() - t0 : 0.0);
    } catch (const std::logic_error& ex) {  // contract violations stay fatal after the cleanup
        cleanup_keeping_contract_error([&] { fail_forward("verify", ex); });
        throw;
    } catch (const std::exception& ex) {
        fail_forward("verify", ex);
        return;
    }
    const auto decision_begin = stamp();
    const auto usable_rows = [&](std::size_t k) {
        return resident_sampled ? round.resident_usable[k] : groups[k].rows;
    };
    const bool can_abort = backend_.aborts_verify_lanes();
    const auto cancel = [&](Lane& l) {
        if (can_abort && !l.result.cancelled && l.request.cancelled && l.request.cancelled())
            l.result.cancelled = true;
        return l.result.cancelled;
    };
    auto& receipts = round.receipts;
    const StepScratch::Receipts clear_receipts{receipts};
    try {
        receipts.resize(n);
        keep.assign(n, 0U);
        auto& sample_windows = round.sample_windows;
        auto& sampled_windows = round.sampled_windows;
        sample_windows.clear();
        sampled_windows.clear();
        static const bool batch_sampled_windows = envcfg::flag("STRIX_SERVE_BATCH_SAMPLED_WINDOWS", true);
        const bool scored_commit = backend_.selected_commit_pending();
        const auto eligible_sample = [&](std::size_t k) { return (scored_commit || groups[k].rows > 1U) && run[k]->sampler; };
        if ((batch_sampled_windows || scored_commit || resident_sampled) && backend_.samples_windows_in_round() &&
            std::ranges::any_of(std::views::iota(std::size_t{0}, n), eligible_sample)) {
            sampled_windows.resize(n);
            base = 0;
            for (std::size_t k = 0; k < n; ++k) {
                Lane& l = *run[k];
                const auto rows = usable_rows(k);
                if (rows <= spec::sampled_window_max_rows && l.sampler && !l.sampler->rng_digest() &&
                    !l.request.selection && l.request.stop.size() <= spec::sampled_window_max_stops && !cancel(l)) {
                    sample_windows.push_back({groups[k].lane, &*l.sampler, l.position + 1U,
                        std::span<const std::uint32_t>(tokens).subspan(base + 1U, rows - 1U), l.request.stop, {}});
                    sampled_windows[k] = static_cast<std::uint32_t>(sample_windows.size());
                }
                base += groups[k].rows;
            }
            if (!sample_windows.empty()) {
                std::size_t sample_passes = 0;
                if (batch_sampled_windows) {
                    static const bool batch_wide_sampled_windows =
                        envcfg::flag("STRIX_SERVE_BATCH_SAMPLED_WINDOWS_WIDE", false, EnvFlagMatch::exact);
                    auto pending = std::span(sample_windows);
                    if (batch_wide_sampled_windows && !resident_sampled && !scored_commit &&
                        std::ranges::all_of(sample_windows, [&](const CohortSampleWindow& sample) {
                            return sample.sampler->coupled() &&
                                sample.sampler->options().force_reject_row == TokenSamplerOptions::forced_rejection_off &&
                                backend_.samples_policy_on_device(sample.sampler->policy());
                        })) {
                        // Keep a window intact. The shared CUDA and HIP sampler
                        // can consume this many score rows in one submission.
                        // A host rejection sampler keeps its existing draws.
                        std::size_t count = 0, rows = 0;
                        for (const auto& sample : sample_windows) {
                            const auto next = sample.drafts.size() + 1U;
                            if (rows + next > spec::sampled_window_batch_max_rows) {
                                backend_.sample_windows(pending.first(count));
                                pending = pending.subspan(count);
                                ++sample_passes;
                                count = rows = 0;
                            }
                            ++count;
                            rows += next;
                        }
                    }
                    backend_.sample_windows(pending);
                    ++sample_passes;
                } else {
                    // The scored commit route keeps the device policy in the
                    // A/B reference arm and submits one window at a time.
                    for (auto& sample : sample_windows) backend_.sample_windows(std::span(&sample, 1U));
                    sample_passes = sample_windows.size();
                }
                if (config_.trace_steps) {
                    const auto settled = std::ranges::count_if(sample_windows, [](const auto& w) { return w.result.keep != 0U; });
                    std::fprintf(stderr, "cohort sampled windows lanes=%zu settled=%zu mode=%s passes=%zu\n",
                                 sample_windows.size(), static_cast<std::size_t>(settled),
                                 batch_sampled_windows ? "batch" : "one", sample_passes);
                }
            }
        }
        const auto window_result = [&](std::size_t k) -> const CohortSampleWindow* {
            if (sampled_windows.empty() || sampled_windows[k] == 0U) return nullptr;
            const auto& sample = sample_windows[sampled_windows[k] - 1U];
            return sample.result.keep != 0U ? &sample : nullptr;
        };
        // A separate one-row sampler is needed only for lanes the window submission did not settle.
        auto& samples = round.samples;
        auto& sampled = round.sampled;
        samples.clear();
        sampled.assign(n, 0U);
        if (backend_.samples_in_round()) {
            for (std::size_t k = 0; k < n; ++k) {
                Lane& l = *run[k];
                if (groups[k].rows != 1U || window_result(k) || cancel(l) || l.request.selection || !l.sampler ||
                    !backend_.samples_policy_on_device(l.sampler->policy())) continue;
                if (const auto* prepared = round.decode[k].prepared) samples.push_back(prepared->sample);
                else samples.push_back({groups[k].lane, l.sampler.get(), l.position + 1U, 0U, groups[k].generation});
                sampled[k] = static_cast<std::uint32_t>(samples.size());
            }
            if (!samples.empty()) backend_.sample_round(samples);
        }
        base = 0;
        for (std::size_t k = 0; k < n; ++k) {
            Lane& l = *run[k];
            const auto physical_rows = groups[k].rows;
            const auto rows = usable_rows(k);
            auto& picked = round.decode[k];
            auto& chosen = picked.chosen;  // the ids each lane emits this step
            picked.refused.clear();
            if (cancel(l)) {
                base += physical_rows;
                continue;
            }
            if (l.pass_selects) {
                // the backend's forward selected the window (bind_selection): its decided prefix, or its refusal
                const auto pass = backend_.pass_selection(groups[k].lane);
                if (pass.rows > rows) throw std::logic_error("cohort backend: a pass selection beyond its window");
                if (pass.rows == 0U) {
                    picked.refused = "selection: " + (pass.refusal.empty() ? std::string("the policy selected no token") : pass.refusal);
                    chosen.clear();
                } else {
                    chosen.assign(top.begin() + static_cast<std::ptrdiff_t>(base),
                                  top.begin() + static_cast<std::ptrdiff_t>(base + pass.rows));
                }
                keep[k] = std::max(can_abort ? 0U : 1U, static_cast<std::uint32_t>(chosen.size()));
            } else if (auto& selection = l.request.selection) {
                try {
                    if (l.request.selection_reads_logits) {
                        chosen = {selection->select(backend_.read_final_logits(groups[k].lane))};
                        receipts[k] = selection->seal();
                    } else {
                        const auto drafts = std::span(tokens).subspan(base + 1U, rows - 1U);
                        auto prefix = walk_mtp_selection(drafts, rows, demands[k].remaining_tokens, l.request.stop,
                            [&](std::size_t row) {
                                if (const auto id = selection->select_known(top[base + row], 0U)) return *id;
                                throw MtpSelectionError("greedy window: row " + std::to_string(row) +
                                    " needs host logits; this engine replies with each row's argmax only");
                            });
                        if (prefix.selection_failure) throw MtpSelectionError(*prefix.selection_failure);
                        chosen = std::move(prefix.selected_ids);
                        receipts[k] = selection->seal();
                    }
                } catch (const MtpSelectionError& error) {
                    selection->discard();
                    picked.refused = std::string("selection: ") + error.what();
                    chosen.clear();
                }
                keep[k] = std::max(can_abort ? 0U : 1U, static_cast<std::uint32_t>(chosen.size()));
            } else {
                std::uint32_t a = 1;  // the pending row is always kept; each draft row equal to the target's choice is too
                if (auto& sampler = l.sampler) {
                    if (const auto* sample = window_result(k)) {
                        const auto& result = sample->result;
                        a = result.keep;
                        if (a > rows) throw std::logic_error("cohort backend: sampled prefix exceeds its window");
                        if (!sampler->coupled())
                            for (std::uint32_t r = 1; r < rows; ++r) sampler->count_draft();
                        for (std::uint32_t r = 0; r + 1U < a; ++r) {
                            top[base + r] = sample->drafts[r];
                            sampler->count(TokenDecision{sample->drafts[r], !sampler->coupled(), !sampler->coupled()});
                        }
                        top[base + a - 1U] = result.last.token;
                        sampler->count(result.last);
                    } else if (rows == 1U) {
                        if (sampled[k] != 0U) top[base] = samples[sampled[k] - 1U].token;
                        else if (physical_rows != 1U)
                            top[base] = backend_.sample_row(groups[k].lane, 0U, *sampler, l.position + 1U);
                        else top[base] = sample_lane(backend_, groups[k].lane, *sampler, l.position + 1U);
                    } else if (!sampler->coupled()) {
                        for (std::uint32_t r = 1; r < rows; ++r) sampler->count_draft();
                        for (a = 0U; a < rows;) {
                            const auto* draft = a + 1U < rows ? &tokens[base + a + 1U] : nullptr;
                            const auto decision = reject_or_sample_round_draft(backend_, groups[k].lane, a, *sampler,
                                l.position + 1U + a, draft);
                            top[base + a] = decision.token;
                            ++a;
                            if (!decision.accepted || std::ranges::find(l.request.stop, decision.token) != l.request.stop.end())
                                break;
                        }
                    } else if (scored_commit &&
                               sampler->options().force_reject_row != TokenSamplerOptions::forced_rejection_off) {
                        std::vector<TokenDraft> drafts;
                        drafts.reserve(rows - 1U);
                        for (std::uint32_t r = 1U; r < rows; ++r) {
                            drafts.push_back({l.position + r, tokens[base + r], {}, {}});
                            sampler->count_draft();
                        }
                        const auto decisions = sampler->decide_rows(rows, l.position + 1U, drafts, l.request.stop,
                            [&](std::uint32_t row) { return backend_.read_row_logits(groups[k].lane, row); });
                        a = static_cast<std::uint32_t>(decisions.size());
                        for (std::uint32_t r = 0; r < a; ++r) top[base + r] = decisions[r].token;
                    } else {
                        // Sampled drafts (coupled): row r is decided as without a draft at its position, so a draft row is
                        // kept while it equals the id before it; rows after a rejection or a stop id are not decided.
                        const auto inputs = std::span<const std::uint32_t>(tokens).subspan(base, rows);
                        const auto picks = std::span(top).subspan(base, rows);
                        if (!sampler->rng_digest() && backend_.sample_window(groups[k].lane, *sampler, l.position + 1U, picks)) {
                            a = greedy_window_keep(inputs, picks, l.request.stop);
                            for (const auto token : picks.first(a)) sampler->count(TokenDecision{token});
                        } else {
                            a = 0;
                            do {
                                picks[a] = sample_window_row(backend_, groups[k].lane, a, *sampler, l.position + 1U + a);
                                ++a;
                            } while (a < rows && inputs[a] == picks[a - 1U] &&
                                     std::ranges::find(l.request.stop, picks[a - 1U]) == l.request.stop.end());
                        }
                    }
                } else if (device_prefixes) {
                    a = round.greedy_keep[k];
                    if (a == 0U || a > rows) throw std::logic_error("cohort backend: invalid greedy prefix length");
                } else {
                    a = greedy_window_keep(std::span<const std::uint32_t>(tokens).subspan(base, rows),
                                           std::span<const std::uint32_t>(top).subspan(base, rows), l.request.stop);
                }
                keep[k] = a;
                chosen.assign(top.begin() + static_cast<std::ptrdiff_t>(base),
                              top.begin() + static_cast<std::ptrdiff_t>(base + a));
            }
            base += physical_rows;
        }
        if (can_abort) {
            for (std::size_t k = 0; k < n; ++k) {
                if (!cancel(*run[k])) continue;
                keep[k] = 0U;
                receipts[k].reset();
                if (auto& selection = run[k]->request.selection) selection->discard();
            }
        }
    } catch (const std::logic_error& ex) {
        cleanup_keeping_contract_error([&] { fail_forward("decision", ex); });
        throw;
    } catch (const std::exception& ex) {
        fail_forward("decision", ex);
        return;
    }
    const auto commit_begin = stamp();
    const double decision_ms = millis(commit_begin - decision_begin);
    try {
        if (backend_.selected_commit_pending()) {
            auto& terminal = round.commit_terminal;
            terminal.assign(n, 0U);
            std::size_t offset = 0;
            for (std::size_t k = 0; k < n; ++k) {
                if (keep[k] != 0U) terminal[k] = top[offset + keep[k] - 1U];
                offset += groups[k].rows;
            }
            backend_.commit_selected(keep, terminal);
        } else {
            backend_.commit_or_abort(keep);
        }
    } catch (const std::logic_error& ex) {  // contract violations stay fatal after the cleanup
        cleanup_keeping_contract_error([&] { fail_forward("commit", ex); });
        throw;
    } catch (const std::exception& ex) {
        fail_forward("commit", ex);
        return;
    }
    const double commit_ms = millis(stamp() - commit_begin);
    if (config_.trace_steps && !round.lookahead.empty()) {
        std::fprintf(stderr, "cohort-trace overlap step=%llu prepared=%u reused=%zu\n",
                     static_cast<unsigned long long>(steps_), overlap.prepared() ? 1U : 0U, lookahead_hits);
    }
    const auto settle_offers = [&] {
        if (!block_offers) return;
        // The cohort prices the complete forward. Charge each offer a share of
        // verify and commit, without counting the same wall once for each lane.
        const double shared_ms = (now_ms() - verify_started_ms) / static_cast<double>(n);
        std::size_t offset = 0;
        for (std::size_t k = 0; k < n; ++k) {
            auto& temp = round.decode[k];
            if (temp.offer && keep[k] != 0U) {
                Lane& l = *run[k];
                const auto greedy = std::span<const std::uint32_t>(top).subspan(offset, groups[k].rows);
                (void)l.speculator->settle(*temp.offer, std::move(temp.offered_block), greedy, keep[k], shared_ms);
                ++l.spec_steps;
                ++lane_spec_steps_;
            }
            offset += groups[k].rows;
        }
    };
    try {
        settle_offers();
    } catch (const std::logic_error& ex) {
        cleanup_keeping_contract_error([&] { fail_forward("settle", ex); });
        throw;
    } catch (const std::exception& ex) {
        fail_forward("settle", ex);
        return;
    }
    for (auto& selection_receipt : receipts)
        if (selection_receipt) selection_receipt->publish();  // the model prefix is committed: the selection state follows it
    const double decode_ms = now_ms() - t0;
    decode_ms_ += decode_ms;
    ++decode_passes_;
    std::uint32_t total_rows = 0;
    for (const auto& g : groups) total_rows += g.rows;
    rows_ += total_rows;
    total_rows += rider_rows;  // the forward's rows: its prompt rows are priced as rows (the row cost fit)
    // A round that captured a graph prices the capture, not the rows (mixed_why): out of the row fit and the regime walls.
    const bool captured = riders.empty() && work.captures != 0U;
    const bool drafted = total_rows > static_cast<std::uint32_t>(n);
    const double target_ms = std::max(0.0, decode_ms - proposal_ms);
    // A plain capture overstates the incumbent's recurring wall. Charge a
    // drafted capture to its probe so an expensive arm cannot keep probing.
    if (depth_policy && (!captured || (priced_depth && draft_cap != 0U)) &&
        prompt_rows == 0U && std::ranges::find(keep, 0U) == keep.end() &&
        (priced_depth || draft_cap == 0U || std::ranges::any_of(rooms, [](auto room) { return room != 0U; }))) {
        const auto accepted = std::accumulate(keep.begin(), keep.end(), 0.0) - static_cast<double>(n);
        depth_policy->observe(draft_cap, accepted / static_cast<double>(n), decode_ms);
    }
    if (cost_controlled && (receipt_on || config_.trace_steps)) {
        const auto accepted = std::accumulate(keep.begin(), keep.end(), std::uint64_t{0},
            [](std::uint64_t sum, auto kept) { return sum + (kept == 0U ? 0U : kept - 1U); });
        const double plain_ms = depth_policy ? depth_policy->choose(false, 1.0, 0U).ms : 0.0;
        std::fprintf(stderr,
                     "strix-lane-cost/v1 step=%llu live=%u width=%zu depth=%u cap=%u verify_budget=%u "
                     "pass_limit=%u logical_rows=%u max_pass_rows=%u passes=%u accepted=%llu "
                     "cycle_ms=%.3f plain_ms=%.3f priced_ms=%.3f gain=%.3f reason=%s\n",
                     static_cast<unsigned long long>(steps_), live_lanes, n, draft_cap, priced_cap, verify_budget,
                     physical, total_rows, work.max_pass_rows, std::max(1U, work.passes),
                     static_cast<unsigned long long>(accepted), decode_ms, plain_ms, depth_choice.ms,
                     depth_choice.gain, lane_cost_reason);
    }
    if (!co_forward && !captured && (!(config_.price_mixed_rows || adaptive) || (riders.empty() && !drafted)))
        observe_cost(total_rows, static_cast<std::uint32_t>(n), target_ms);
    if (regime != nullptr && riders.empty() && !captured) {
        const double per_lane = target_ms / static_cast<double>(n);
        if (mixed_costs) mixed_costs->observe(total_rows, static_cast<std::uint32_t>(n), target_ms);
        if (!price_mixed) {
            double& ema = drafted ? regime->drafted_ms : regime->plain_ms;
            std::uint32_t& count = drafted ? regime->drafted_n : regime->plain_n;
            ema = count == 0U ? per_lane : ema + 0.25 * (per_lane - ema);
            ++count;
        }
    }
    if (price_mixed && config_.trace_steps && regime != nullptr)
        std::fprintf(stderr, "cohort mixed cost lanes=%zu rows=%u plain_ms=%.3f proposal_ms=%.3f row_ms=%.3f captures=%u\n",
                     n, total_rows, row_cost.fixed_ms, proposal_ms, row_cost.draft_row_ms, work.captures);
    if (round_arm != spec::ArmSelector::kNone) {
        std::size_t emitted_ids = 0;
        for (std::size_t k = 0; k < n; ++k) emitted_ids += round.decode[k].chosen.size();
        round.round_emitted.assign(emitted_ids, 0U);  // the selector reads the count (its arms follow no stream)
        regime->selector.end_pass(round_arm, round.round_emitted, decode_ms);
    }
    // last_decode_ms_ prices the decode round a prompt pass waits beside (the gap bound). A round that carried draft
    // rows is priced without them (the fitted row cost per draft row): a prompt arriving raises the live lanes and the
    // next round runs under the by-live draft cap, so a lone lane's long window must not shrink the next prompt's
    // grant. A round without drafts is recorded as measured, as in a cohort that never drafts.
    const std::uint32_t draft_rows = total_rows - static_cast<std::uint32_t>(n);
    if (!co_forward) last_decode_ms_ = price_mixed ? (drafted ? row_cost.fixed_ms : target_ms) : draft_rows == 0U
        ? decode_ms
        : std::max(0.0, decode_ms - static_cast<double>(draft_rows) *
                                        fitted_cost(sums_, config_, static_cast<std::uint32_t>(n)).row_ms);
    planner_.account(prompt_ms, decode_ms + spec_ms, 0.0, prompt_rows);
    trace(n + spec_lanes, decode_ms + spec_ms);
    if (lane_arm != spec::ArmSelector::kNone) {
        for (std::size_t k = 0; k < n; ++k) step_emitted += round.decode[k].chosen.size();
        end_lane_select(decode_ms + spec_ms);
    }
    if (config_.trace_steps && (batch_policy || price_mixed || adaptive || dynamic_depth)) {
        const auto committed = std::accumulate(keep.begin(), keep.end(), 0U);
        std::fprintf(stderr,
                     "cohort lane round step=%llu lanes=%zu batch=%u budget=%u depth=%u adaptive=%u dynamic=%u "
                     "resident_inputs=%u draft_jobs=%zu passes=%u rows=%u logical_rows=%u max_pass_rows=%u committed=%u "
                     "draft_ms=%.3f verify_ms=%.3f decision_ms=%.3f commit_ms=%.3f scheduler_step=%llu\n",
                     static_cast<unsigned long long>(decode_passes_), n, batch_speculate ? 1U : 0U, verify_budget,
                     draft_cap, adaptive ? 1U : 0U, dynamic_depth ? 1U : 0U, resident_drafts ? 1U : 0U,
                     proposals.size() + chain_jobs.size(), std::max(1U, work.passes),
                     work.physical_rows != 0U ? work.physical_rows : total_rows, total_rows,
                     work.max_pass_rows, committed, receipt.draft_ms, receipt.verify_ms, decision_ms, commit_ms,
                     static_cast<unsigned long long>(steps_));
        for (std::size_t k = 0; k < n; ++k) {
            std::fprintf(stderr,
                         "cohort lane slot=%u generation=%llu room=%u offered=%zu model_prefix=%zu "
                         "verified=%u accepted=%u\n",
                         groups[k].lane, static_cast<unsigned long long>(groups[k].generation), rooms[k],
                         round.decode[k].drafts.size(), round.decode[k].device_rows,
                         (resident_drafts ? round.resident_usable[k] : groups[k].rows) - 1U, keep[k] > 0U ? keep[k] - 1U : 0U);
        }
    }
    if (config_.trace_steps) {  // the row plan's calibration: offered / bought rows, expected vs kept ids, priced ms
        std::uint32_t offered = 0, kept = 0;
        for (std::size_t k = 0; k < n; ++k) offered += demands[k].max_rows, kept += keep[k];
        const CycleCost priced = fitted_cost(sums_, config_, static_cast<std::uint32_t>(n));
        std::fprintf(stderr,
                     "cohort-trace round lanes %zu offered %u rows %u expected %.3f kept %u ms %.3f fixed_ms %.2f "
                     "row_ms %.3f lane_ms %.3f\n",
                     n, offered, total_rows, rp.expected_tokens, kept, decode_ms, priced.fixed_ms, priced.row_ms,
                     priced.lane_ms);
    }

    for (std::size_t k = 0; k < n; ++k) {
        Lane& l = *run[k];
        timeline("decode", l, groups[k].rows, t0, decode_ms);
        auto& picked = round.decode[k];
        if (l.result.cancelled) {
            done.emplace_back(&l, std::string());
            continue;
        }
        if (!picked.refused.empty()) {
            done.emplace_back(&l, std::move(picked.refused));
            continue;
        }
        const std::span<const std::uint32_t> emitted(picked.chosen);
        if (l.drafter && picked.offer) {
            if (l.spec_unseen.empty()) l.spec_anchor = l.pending;
            l.spec_unseen.insert(l.spec_unseen.end(), emitted.begin(), emitted.end());
        } else if (l.drafter) {
            // the context drafter's own rows follow the device rows of the window
            const std::size_t off = picked.device_rows, delivered_rows = groups[k].rows - 1U, hit_rows = keep[k] - 1U;
            l.drafter->finish_cycle(emitted, delivered_rows > off ? delivered_rows - off : 0U,
                                    hit_rows > off ? hit_rows - off : 0U);
        }
        // kept histogram: verified draft rows up to the first rejection; an offer the plan did not buy still tells
        // whether its first row was the target's next token
        const std::uint32_t delivered = (resident_drafts ? round.resident_usable[k] : groups[k].rows) - 1U;
        const std::uint32_t hits = keep[k] - 1U;
        if (!l.tried.empty()) {
            const auto observe = [&](std::uint32_t depth, bool accepted) {
                if (dynamic_depth) {
                    observe_proposal_depth(l.tried[depth], l.kept[depth], accepted, l.last_draft_depth == 0U);
                } else {
                    ++l.tried[depth];
                    l.kept[depth] += accepted ? 1.0 : 0.0;
                }
            };
            for (std::uint32_t r = 0; r < hits; ++r) observe(r, true);
            if (hits < delivered) observe(hits, false);
            if (!resident_drafts && delivered == 0U && !picked.drafts.empty())
                observe(0U, picked.drafts[0] == emitted[0]);
        }
        l.last_draft_depth = delivered;
        l.result.steps += 1;
        l.result.drafted += delivered;
        l.result.accepted += keep[k] - 1U;
        l.position += keep[k];
        if (deliver(l, emitted, groups[k].lane)) done.emplace_back(&l, std::string());
    }
    receipt.forwards = static_cast<std::uint32_t>(spec_lanes) + std::max(1U, work.passes);
    write_receipt(static_cast<std::uint32_t>(n + spec_lanes), total_rows - (co_forward ? 0U : rider_rows) + spec_physical,
                  decision_ms, commit_ms);
    verification_ = std::move(scratch);
    for (auto& [l, error] : done) finish(*l, std::move(error));
}

void CohortDecoder::run() {
    while (!idle()) step();
}

}  // namespace strix::serve
