// Shared multi-request decoder (strix/serve/cohort_decode.hpp).
#include "cycle_host_usage.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_burst_scheduler.hpp"
#include "strix/serve/group_member_outcomes.hpp"
#include "strix/serve/greedy_row_selection.hpp"
#include "strix/device_allocation_error.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/conversation_lane_cache.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/spec/draft/draft_depth.hpp"
#include "strix/spec/lane/draft_width.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/spec/lane/lane_speculation.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/serve/tail_round_depth.hpp"
#include "strix/serve/round_class_price.hpp"
#include "strix/serve/resident_lane_pool.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/session/staged_commit_counters.hpp"
#include "strix/serve/speculation_grant.hpp"
#include "strix/serve/speculative_replay.hpp"
#include "strix/serve/startup_phases.hpp"
#include "strix/serve/startup_warmup.hpp"
#include "strix/spec/lane/propose_round.hpp"
#include "strix/spec/verify/resident_escape.hpp"
#include "strix/spec/round_receipt.hpp"

#include "strix/serve/short_first.hpp"
#include "strix/session/kv.hpp"
#include "strix/token_sampling_device.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <new>
#include <numeric>
#include <optional>
#include <ranges>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <bit>
#include <utility>

namespace strix::serve {

struct CohortRoundCosts {
    using Width = std::pair<std::string, std::uint32_t>;
    std::map<Width, spec::MeasuredRoundWidth> measured;
    std::map<std::tuple<Width, std::size_t, std::uint32_t, std::uint32_t>, spec::RoundWorkHistory> work;
    bool new_work = false;

    void publish() {
        if (!std::exchange(new_work, false)) return;
        for (auto& [key, history] : work) history.publish();
    }
};

namespace {

struct RoundWorkCalibration {
    std::uint32_t first_width = 0U, last_width = 0U;
    CycleCost prior;
    double verify_row_ms = 0.0;
};

constexpr std::uint32_t max_round_work_width = 64U, max_calibration_depth = 7U, round_price_samples = 2U;
constexpr unsigned wide_price_samples = 4U, wide_foreground_samples = 2U;
// Back-to-back alone window passes before one wide round (bounds the decode lanes' wait; the rest goes next step).
constexpr std::size_t kWideWindowPassesMax = 16U;
constexpr std::array wide_context_ends{128U, 512U, 2048U};
// Class 0 seeds short enough that four plain/foreground/steady sweeps fit
// before the generated context leaves the class (16 + 16 warm + 4 x 18 < 128).
constexpr std::array wide_context_seeds{16U, 256U, 1024U};

// Won wide K rounds between two plain re-measurement rounds. The ids gate
// sets 2 to alternate K and plain on every bucket (startup receipt).
unsigned wide_plain_refresh_rounds() {
    static const auto rounds = envcfg::number<unsigned>("STRIX_SERVE_WIDE_PLAIN_REFRESH",
        WideLivePrice::default_refresh_period, 2U, 1U << 20U);
    return rounds;
}

unsigned wide_route_probe_period() {
    static const auto rounds = envcfg::number<unsigned>("STRIX_SERVE_WIDE_ARBITER_PROBE",
        WideRouteArbiter::default_probe_period, 2U * WideRouteArbiter::probe_rounds, 1U << 20U);
    return rounds;
}

std::size_t wide_context_class(std::uint64_t position) {
    return static_cast<std::size_t>(std::ranges::upper_bound(wide_context_ends, position) - wide_context_ends.begin());
}

struct StartupWorkPrices {
    double plain_ms = 0.0;
    unsigned plain_rows = 0U, plain_passes = 0U;
    std::vector<RoundWorkQuote> drafts;
};

using StartupWorkTable = std::map<std::uint32_t, StartupWorkPrices>;

struct StartupRoundSample {
    std::uint32_t width = 0U, depth = 0U;
    std::uint32_t physical_rows = 0U, passes = 0U;
    std::size_t context_band = 0U;
    double ms = 0.0, draft_ms = 0.0, verify_ms = 0.0;
    bool fused_draft = false;
    // Lanes whose commit kept a strict prefix of their window (0 < keep < rows). An untaped window replays those
    // kept rows per lane inside the cycle: commit_ms = ms - draft_ms - verify_ms tells whether it did.
    std::uint32_t partial_lanes = 0U;
};

struct StartupRoundTrial {
    std::uint32_t width, depth = 0U;
    StartupRoundSample sample;
    bool work_pricing = false;
    bool wide_ready = false;
    // Which padded-replay sub-condition the last wide trial round missed.
    const char* wide_detail = "no-wide-trial-round";
};

StartupWorkTable read_startup_work_prices(const CostTableCache& cache, std::span<const std::uint32_t> widths,
                                          WideVerifyPlan wide) {
    const auto saved = CostTableCache::read_file(cache.file(), cache.key());
    if (saved.status != CostTableLoad::loaded) return {};
    StartupWorkTable table;
    // Wide tables also carry "f." entries: the same round entered from a
    // plain round, where every lane drafts in the foreground.
    std::map<std::pair<std::uint32_t, std::uint32_t>, double> foreground;
    for (const auto& [name, price] : saved.entries) {
        const bool foreground_entry = wide.rows != 0U && name.starts_with("f.");
        if ((!foreground_entry && !name.starts_with("r.")) ||
            price.samples < (foreground_entry ? wide_foreground_samples
                             : wide.rows != 0U ? wide_price_samples : round_price_samples)) return {};
        std::string_view fields(name);
        fields.remove_prefix(2U);
        std::array<std::uint32_t, 4> shape{};
        for (std::size_t i = 0U; i < shape.size(); ++i) {
            const auto separator = fields.find('.');
            const bool last = i + 1U == shape.size();
            if ((separator == std::string_view::npos) != last) return {};
            const auto part = fields.substr(0U, separator);
            if (part.empty()) return {};
            const auto end = part.data() + part.size();
            const auto result = std::from_chars(part.data(), end, shape[i]);
            if (result.ec != std::errc{} || result.ptr != end) return {};
            if (!last) fields.remove_prefix(separator + 1U);
        }
        const auto [width, depth, rows, passes] = shape;
        if (std::ranges::find(widths, width) == widths.end() || depth > max_calibration_depth ||
            rows < width * (depth + 1U) || passes == 0U || passes > width) return {};
        const auto bucket = wide.lane_bucket(width);
        if (wide.rows != 0U && (bucket == 0U || (depth != 0U && (rows != bucket || passes != 1U)))) return {};
        if (foreground_entry) {
            if (depth == 0U || !(price.ms > 0.0) || !foreground.emplace(std::pair{bucket, depth}, price.ms).second)
                return {};
            continue;
        }
        auto& band = table[bucket != 0U ? bucket : width];
        if (depth == 0U) {
            if (band.plain_ms != 0.0) return {};
            band.plain_ms = price.ms;
            band.plain_rows = rows;
            band.plain_passes = passes;
        } else {
            if (std::ranges::find(band.drafts, depth, &RoundWorkQuote::depth) != band.drafts.end()) return {};
            band.drafts.push_back({depth, rows, passes, price.ms, 0.0});
        }
    }
    if (std::ranges::any_of(table, [](const auto& entry) { return entry.second.plain_ms == 0.0; })) return {};
    if (wide.rows != 0U && (table.size() != widths.size() || foreground.size() != table.size() ||
        std::ranges::any_of(table, [](const auto& entry) { return entry.second.drafts.size() != 1U; }))) return {};
    for (const auto& [shape, ms] : foreground) {
        const auto band = table.find(shape.first);
        if (band == table.end() || band->second.drafts.front().depth != shape.second) return {};
        band->second.drafts.front().foreground_ms = ms;
    }
    return table;
}

MeasuredRoundWorkBand find_startup_work_band(const StartupWorkTable& table, std::uint32_t width) {
    const auto upper = table.lower_bound(width);
    if (upper == table.end()) return {};
    if (upper->first == width) return {upper->second.plain_ms, upper->second.drafts};
    if (upper == table.begin()) return {};
    // Inside a width band, credit the cheaper of the two measured plain
    // rounds and charge the upper width's draft and target cycle.
    return {std::min(std::prev(upper)->second.plain_ms, upper->second.plain_ms), upper->second.drafts};
}

// Device/route measurements are supplied at load. Read once per decoder so
// requests cannot change their price by racing a timing sample.
std::vector<RoundWorkCalibration> load_round_work_calibration() {
    constexpr char setting[] = "STRIX_SERVE_ROUND_WORK_COST";
    const char* raw = envcfg::text(setting);
    std::string_view input = raw ? raw : "";
    std::vector<RoundWorkCalibration> bands;
    if (input.empty() || input == "0") return bands;
    const auto invalid = [] {
        return std::invalid_argument("STRIX_SERVE_ROUND_WORK_COST: expected ordered width bands "
            "first,last,fixed_ms,anchor_ms,verify_row_ms,draft_fixed_ms,draft_row_ms separated by ':'");
    };
    const auto read = [&](auto& value, char delimiter) {
        const auto* end = input.data() + input.size();
        const auto [next, ec] = std::from_chars(input.data(), end, value);
        if (ec != std::errc{} || (next == end ? delimiter != ':' : *next != delimiter)) throw invalid();
        input.remove_prefix(static_cast<std::size_t>(next - input.data()));
        if (next != end) {
            input.remove_prefix(1U);
            if (input.empty()) throw invalid();
        }
    };
    while (!input.empty()) {
        RoundWorkCalibration band;
        read(band.first_width, ',');
        read(band.last_width, ',');
        read(band.prior.fixed_ms, ',');
        read(band.prior.row_ms, ',');
        read(band.verify_row_ms, ',');
        read(band.prior.draft_fixed_ms, ',');
        read(band.prior.draft_row_ms, ':');
        const std::array costs{band.prior.fixed_ms, band.prior.row_ms, band.verify_row_ms,
                               band.prior.draft_fixed_ms, band.prior.draft_row_ms};
        if (band.first_width < 2U || band.last_width < band.first_width ||
            (!bands.empty() && band.first_width <= bands.back().last_width) ||
            !(band.verify_row_ms > 0.0) || !(band.prior.fixed_ms + band.prior.row_ms > 0.0) ||
            !std::ranges::all_of(costs, [](double ms) { return std::isfinite(ms) && ms >= 0.0; })) throw invalid();
        bands.push_back(band);
    }
    return bands;
}

} // namespace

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

bool CohortBackend::bind_selection(std::uint32_t, std::uint64_t, const std::shared_ptr<MtpSelectionTransaction>&,
                                   std::span<const std::uint32_t>) {
    return false;
}

CohortBackend::PassSelection CohortBackend::pass_selection(std::uint32_t) {
    throw std::logic_error("cohort backend: pass_selection without bind_selection");
}

void CohortBackend::control(std::span<const std::uint32_t>) {}

namespace {
// Draft premium gate (CohortDecoder::RoundRegime, CohortConfig::draft_premium): ON by default (the incumbent) in every
// regime. The gate strips ALL lanes of a round to one row when band walls (which mix lane counts) price the drafted
// round above the plain one, and a stripped regime re-probes every kDraftPremiumReprobe rounds. A withdrawal needs
// matched served receipts per regime and family. STRIX_SERVE_DRAFT_PREMIUM=0 switches it off (resolved in the
// constructor): every decoding lane then keeps its drafts and the row planner is the one pricer of verify rows.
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
    const auto mode = sp.drafter().sam_mode();
    const auto sam = mode == spec::SamMode::off ? std::string{} :
        ",\"drafter\":\"" + std::string(spec::sam_mode_name(mode)) + "\"";
    const std::string arms = selector ? ",\"arms\":" + u(selector->size()) + ",\"switches\":" + u(selector->switches()) +
                                            ",\"selector\":\"" + spec::selector_receipt(*selector) + "\""
                                      : std::string();
    return "{\"lane\":" + u(lane) + ",\"steps\":" + u(counts.steps) + ",\"suspends\":" + u(counts.suspends) +
           ",\"resumes\":" + u(counts.resumes) + ",\"chained\":" + b(sp.chained()) + ",\"lookup_only\":" +
           b(sp.lookup_only()) + ",\"chain_starts\":" + u(sp.chain_starts()) + ",\"ready_false\":" +
           u(sp.ready_refusals()) + ",\"chain_null\":" + u(sp.chain_refusals()) + arms + sam +
           (sp.uses_startup_prices() ? ",\"evidence\":\"request\"" : "") + ",\"passes\":" + u(passes) +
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

void CohortBackend::prefill_packed_prompts(std::span<const CohortPrompt>) {
    throw std::logic_error("cohort backend: no packed prompt pass");
}

void CohortBackend::verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                                        std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
    if (phase_program().enabled) {
        run_phase_programs(prompts, groups, tokens, top);
        return;
    }
    for (const auto& m : prompts) prefill(m.lane, m.tokens, m.first);
    if (!groups.empty()) verify(groups, tokens, top);
}

void CohortBackend::run_phase_programs(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                                       std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
    phase_replies_.clear();
    if (!prompts.empty()) forward_prompt_rows().validate_combined_rows(prompts, tokens.size());
    const bool emits_first = prefill_emits_first();
    for (const auto& m : prompts) {
        prefill_request(m.lane, m.tokens, m.first,
                        CohortPrefillScope{m.prompt_rows != 0U ? m.prompt_rows : m.tokens.size(), m.positions, m.final});
        if (!m.final || !emits_first) continue;
        CohortPhaseReply reply{m.lane, prefill_top(m.lane), {}};
        if (m.reads_scores && supports_final_logits()) {
            const auto scores = read_final_logits(m.lane);
            reply.logits.assign(scores.begin(), scores.end());
        }
        phase_replies_.push_back(std::move(reply));
    }
    if (!groups.empty()) verify(groups, tokens, top);
}

struct CohortDecoder::Lane {
    CohortRequest request;
    CohortResult result;
    std::string failure_reserve;  // the request's failure text, reserved at submit (Waiting::failure_reserve)
    unsigned failure_requeues = 0U;  // failed passes this request was requeued after (Waiting::failure_requeues)
    std::uint64_t order = 0;
    std::uint64_t prompt_read = 0;  // prompt rows appended to the lane (the last prompt token is the first decode row)
    std::uint64_t position = 0;     // committed positions
    std::uint32_t pending = 0;      // next decode input
    unsigned overtakes = 0;
    std::uint64_t overtaken_by = kNoOvertaker;  // order of the request that last charged `overtakes`
    double waited_ms = 0;
    double last_emit_ms = -1.0;  // no decode deadline before this lane publishes its first output
    std::uint64_t bytes = 0;
    std::unique_ptr<MtpContextDraft> drafter;
    bool draft_prompt_indexed = false;
    bool round_draft_bound = false;
    [[nodiscard]] std::vector<std::uint32_t> draft_prompt() const {
        auto tokens = request.prompt;
        if (request.embeds) {
            // Draft histories contain vocabulary IDs, never process-local image handles. The target's
            // prompt and leases stay intact for replay; its image prefix is already represented by KV.
            for (auto& token : tokens) {
                if (!session::is_embed_id(token)) continue;
                const auto* rows = request.embeds->find(session::embed_handle(token));
                if (!rows) throw std::logic_error("cohort decoder: unbound image row in draft history");
                token = rows->real_token_id;
            }
        }
        return tokens;
    }
    void index_draft_prompt() {
        // begin_cycle appends the pending row, which the split route holds back from prefill.
        const auto text_prompt = request.embeds ? draft_prompt() : std::vector<std::uint32_t>{};
        const std::span<const std::uint32_t> prompt(request.embeds ? text_prompt : request.prompt);
        drafter->reset(prompt.first(prompt.size() - (whole ? 0U : 1U)));
        draft_prompt_indexed = true;
    }
    // Cold context lookups (mixed_why): consecutive cycles whose lookup proposed nothing; at kColdLookups the lane
    // only observes (room 0: no index walk) except every kColdProbe-th step. STRIX_SERVE_COLD_LOOKUP=0 is the off switch.
    std::uint32_t empty_lookups = 0;
    std::shared_ptr<TokenSampler> sampler;  // a sampled request's sampler (shared with the backend: bind_sampler)
    bool sampled_drafts = false;  // a sampled lane that takes device drafts (CohortConfig::sampled_drafts)
    spec::DraftAcceptance adaptive_acceptance;
    SlotDraftGateState slot_draft_gate;
    spec::ResidentEscape resident_escape;  // FAST/TURBO resident vs chain route (STRIX_SERVE_RESIDENT_ESCAPE)
    bool pass_selects = false;    // the backend runs the lane's selection inside its forwards (bind_selection)
    // Lone-lane speculation (CohortConfig::lane_speculation): the lane's speculator, made at its first speculator step
    // and kept for the request (suspended while the lane takes the round), and the ids it emitted that the context
    // drafter has not seen yet (fed to it when the lane takes the round again), after the pending token spec_anchor.
    std::unique_ptr<LaneSpeculator> speculator;
    std::unique_ptr<LaneSpeculator> alternate_speculator;  // preserve the other route's request evidence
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
    // The row is leased through this lane's first decision. Another lane can
    // restore or prefill in between, overwriting the backend's score scratch.
    std::shared_ptr<const session::PromptLeaf> replay;
    std::unique_ptr<session::PromptLeafKey> leaf_key;
    void bind_leaf(const CohortBackend& backend) {
        if (!whole || pass_selects || request.turn || request.embeds || !request.traits.empty() ||
            (sampler && backend.samples_policy_on_device(request.sampling)) ||
            request.prompt_scores || request.cache_template.empty() || !backend.supports_final_logits() ||
            (backend.live_decode_weight_routes() && !backend.supports_decode_independent_prompt_kv())) return;
        const auto plan = backend.prompt_leaf_plan();
        if (!plan.generation || !plan.vocabulary || !plan.topology) return;
        leaf_key = std::make_unique<session::PromptLeafKey>(session::PromptLeafKey{
            request.cache_conversation, request.cache_template, plan.topology,
            result.weight_route ? result.weight_route : "fixed-prompt-v1", plan.generation, plan.vocabulary,
            backend.prompt_route_class_scoped(request.prompt.size(), result.weight_extent)});
    }
    bool prefill_deferred_for_gap = false;
    bool riding = false;              // the prompt is served inside decode forwards (CohortConfig::forward_prompts)
    bool wide_warm = false;           // the last decode turn left a prepared wide block (no foreground draft next)
    bool windowed = false;            // the prompt is served as kept verify windows (CohortConfig::mixed_windows)
    bool window_decided = false;      // the route was chosen at the lane's first step (never revisited)
    std::uint64_t prefix_checked_at = 0U;
    bool home_read = false;           // the shared KV home saw the lane's prompt boundary (CohortLaneHome::prompt_read)
    // CohortConfig::burst_prefix_rows / stable_prefix / ephemeral_prefix / aligned_capture_boundary:
    // the next shared boundary a waiting request or follow-up restores (0 = none), whether the lane reached it,
    // and up to three strictly later queued interior marks (so system-prompt roots, ephemeral boundaries,
    // burst boundaries, and aligned prompt boundaries never suppress one another).
    std::uint64_t share_at = 0;
    bool share_done = false;
    bool share_aligned = false;
    struct ShareMark {
        std::uint64_t at = 0;
        bool aligned = false;
    };
    std::array<ShareMark, 3> share_next{};
    std::uint8_t share_next_count = 0;
    void enqueue_share_mark(std::uint64_t at, bool aligned) noexcept {
        if (at == 0U) return;
        if (share_at == 0U) {
            share_at = at;
            share_aligned = aligned;
            share_done = false;
            return;
        }
        if (at == share_at) {
            if (!aligned) share_aligned = false;
            return;
        }
        if (at < share_at) {
            const ShareMark displaced{share_at, share_aligned};
            share_at = at;
            share_aligned = aligned;
            enqueue_share_mark(displaced.at, displaced.aligned);
            return;
        }
        for (std::uint8_t i = 0U; i < share_next_count; ++i) {
            if (share_next[i].at == at) {
                if (!aligned) share_next[i].aligned = false;
                return;
            }
        }
        if (share_next_count >= share_next.size()) return;
        std::uint8_t pos = share_next_count;
        while (pos > 0U && share_next[pos - 1U].at > at) {
            share_next[pos] = share_next[pos - 1U];
            --pos;
        }
        share_next[pos] = {at, aligned};
        ++share_next_count;
    }
    void advance_share_mark() noexcept {
        while (share_next_count != 0U) {
            const ShareMark next = share_next[0];
            for (std::uint8_t i = 1U; i < share_next_count; ++i) share_next[i - 1U] = share_next[i];
            --share_next_count;
            if (next.at > prompt_read) {
                share_at = next.at;
                share_aligned = next.aligned;
                share_done = false;
                return;
            }
        }
        share_done = true;
    }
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

namespace {

// The overtaker of the prompts a step passes over: the youngest request among the lanes it grants (their unique
// arrival order), kNoOvertaker when it grants none. `id` maps an element of `grants` to its lane index.
template <class LanePtrs, class Grants, class Id>
std::uint64_t youngest_grant(const LanePtrs& lanes, const Grants& grants, Id id) {
    std::uint64_t by = kNoOvertaker;
    for (const auto& grant : grants) {
        const auto& lane = lanes[static_cast<std::size_t>(id(grant))];
        if (lane && (by == kNoOvertaker || lane->order > by)) by = lane->order;
    }
    return by;
}

// The younger of two overtakers (kNoOvertaker = none).
constexpr std::uint64_t younger(std::uint64_t a, std::uint64_t b) noexcept {
    return a == kNoOvertaker ? b : b == kNoOvertaker ? a : std::max(a, b);
}

// One overtake of `lane` by request `by` in the configured unit (short_first.hpp charge_overtake; `step` = the
// incumbent charge per step).
template <class Lane>
void charge_lane_overtake(Lane& lane, OvertakeUnit unit, std::uint64_t by) {
    (void)charge_overtake(lane.overtakes, lane.overtaken_by, unit == OvertakeUnit::request ? by : kNoOvertaker);
}

}  // namespace

// One regime of CohortConfig::round_arms: the selector of rounds with the same decoding lane count.
struct CohortDecoder::RoundRegime {
    struct MixedCosts {
        // Indexed by the planner's logical rows. Each observed wall includes
        // the actual padded or split verify launch for that logical shape.
        std::vector<double> verify_ms;
        double row_ms = -1.0;
        double proposal_ms = -1.0;
        std::uint32_t rounds = 0;

        [[nodiscard]] CycleCost cost(std::size_t lanes, const CycleCost& prior) const {
            const double plain = lanes <= verify_ms.size() && verify_ms[lanes - 1U] > 0.0
                ? verify_ms[lanes - 1U] : prior.fixed_ms + (prior.row_ms + prior.lane_ms) * static_cast<double>(lanes);
            const double extra = row_ms >= 0.0 ? row_ms : prior.row_ms + prior.draft_row_ms;
            return {plain, 0.0, 0.0, extra, proposal_ms >= 0.0 ? proposal_ms : prior.draft_fixed_ms, verify_ms};
        }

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

        void observe_proposal(double ms) {
            if (ms > 0.0 && std::isfinite(ms))
                proposal_ms = proposal_ms >= 0.0 ? proposal_ms + 0.25 * (ms - proposal_ms) : ms;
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
    // Keep prices across requests with the same decode width, context band
    // and launch limits. Avoid a tree lookup while the current regime holds.
    using MixedKey = std::tuple<std::size_t, std::size_t, std::uint32_t, std::uint32_t>;
    std::map<MixedKey, MixedCosts> mixed_costs;
    std::optional<MixedKey> last_mixed_key;
    MixedCosts* last_mixed_costs = nullptr;
    MixedCosts& prices(MixedKey key, std::span<const double> seed) {
        if (last_mixed_key != key) {
            const auto [it, inserted] = mixed_costs.try_emplace(key);
            if (inserted) it->second.verify_ms.assign(seed.begin(), seed.end());
            last_mixed_costs = &it->second;
            last_mixed_key = key;
        }
        return *last_mixed_costs;
    }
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

// strix-spec-commit/v1: served commit counters (staged_commit_counters.hpp) and the floor guards' decisions.
constexpr std::uint64_t kSpecCommitReceiptSteps = 64U;
static void print_spec_commit_receipt(std::uint64_t steps, const std::map<SpeculationFloorKey, SpeculationFloorGuard>& guards,
                                      bool per_key = false) {
    const auto& commits = ::strix::session::staged_commit_counters();
    std::uint64_t floored = 0U, probes = 0U, suspended = 0U, suspensions = 0U, dropped = 0U, inherited = 0U, blind = 0U;
    for (const auto& [key, guard] : guards) {
        floored += guard.floored_rounds();
        probes += guard.probe_rounds();
        suspended += guard.suspended_rounds();
        suspensions += guard.suspensions();
        dropped += guard.dropped_plain();
        inherited += guard.inherited() ? 1U : 0U;
        blind += guard.blind_pauses();
        // Per key (width x band) at shutdown: a ragged drain shows which widths were suspended or paused.
        if (per_key)
            std::fprintf(stderr, "strix-spec-floor-key/v1 width=%u band=%u floored=%llu probes=%llu suspended=%llu "
                "suspensions=%llu blind_pauses=%llu plain_samples=%u floor_samples=%u inherited=%d permitted=%d\n",
                key.width, key.band, static_cast<unsigned long long>(guard.floored_rounds()),
                static_cast<unsigned long long>(guard.probe_rounds()),
                static_cast<unsigned long long>(guard.suspended_rounds()),
                static_cast<unsigned long long>(guard.suspensions()),
                static_cast<unsigned long long>(guard.blind_pauses()), guard.plain_samples(), guard.floor_samples(),
                guard.inherited() ? 1 : 0, guard.permitted() ? 1 : 0);
    }
    std::fprintf(stderr, "strix-spec-commit/v1 steps=%llu full=%llu taped=%llu replayed=%llu rejected=%llu "
        "resident_taped=%llu replay_host_ms=%.3f floored=%llu floor_probes=%llu floor_suspended=%llu suspensions=%llu "
        "plain_dropped=%llu keys=%zu inherited=%llu blind_pauses=%llu\n",
        static_cast<unsigned long long>(steps),
        static_cast<unsigned long long>(commits.full.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(commits.taped.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(commits.replayed.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(commits.rejected.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(commits.resident_taped.load(std::memory_order_relaxed)),
        static_cast<double>(commits.replay_ns.load(std::memory_order_relaxed)) * 1.0e-6,
        static_cast<unsigned long long>(floored), static_cast<unsigned long long>(probes),
        static_cast<unsigned long long>(suspended), static_cast<unsigned long long>(suspensions),
        static_cast<unsigned long long>(dropped), guards.size(), static_cast<unsigned long long>(inherited),
        static_cast<unsigned long long>(blind));
}

struct CohortDecoder::StepScratch {
    const bool host_pipeline = host_pipeline_enabled();
    std::set<std::string, std::less<>> reported_group_refusals;
    bool reported_draft_regime_refusal = false;
    const bool lazy_context_draft = env_flag_default_on("STRIX_SERVE_LAZY_CONTEXT_DRAFT");
    StartupRoundTrial* startup_trial = nullptr;
    bool startup_pricing = false;
    bool speculation_floor = false;  // FAST/TURBO: a priced plain drafts at the floor (speculation_grant.hpp)
    std::map<SpeculationFloorKey, SpeculationFloorGuard> floor_guards;  // live exit of the floor, per width x band
    std::uint64_t floor_receipt_steps = 0U;
    bool floor_prev_drafted = false;  // the previous batched round drafted: its successor draft lands in the next one
    bool round_work_pricing = false;
    bool pending_round_work = false, pending_wide_work = false, startup_calibrated = false, replay_warmed = false;
    bool pending_depth_table = true;
    bool lazy_first_wave_reported = false;  // strix-lazy-memory/v1 phase=first-wave printed once
    std::map<std::pair<std::uint32_t, std::size_t>, spec::MeasuredRoundDepth> startup_costs;
    WideVerifyPlan wide_verify;
    // STRIX_SERVE_FIXED_ROUND=shape: the last printed shape decision (width, reason), so the receipt prints on change.
    std::uint32_t shape_width = 0U;
    const char* shape_reason = nullptr;
    std::vector<FixedRoundLane> shape_lanes;
    StartupWorkTable startup_work_prices;
    std::array<StartupWorkTable, wide_context_ends.size()> wide_work_prices;
    std::map<std::pair<std::size_t, std::uint32_t>, WideLivePrice> wide_live;
    // STRIX_SERVE_WIDE_ARBITER: wide vs narrow route by realized yield, same key as wide_live.
    std::map<std::pair<std::size_t, std::uint32_t>, WideRouteArbiter> wide_route;
    std::size_t startup_work_context = 0U;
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
        std::uint64_t prepared_delta = 0;
        std::vector<std::uint32_t> drafts, chosen;
        std::vector<float> accept;
        std::optional<spec::BlockSpeculator::Offer> offer;
        spec::Block offered_block;
        std::string refused;
        std::size_t device_rows = 0;  // leading device-draft rows (context rows follow them)
        bool copy_first = false;      // unanimous lookup copy won before device drafting
        std::vector<double> copy_acc;
    };
    struct Receipts {
        std::vector<std::unique_ptr<MtpSelectionReceipt>>& storage;
        ~Receipts() { storage.clear(); }
    };

    explicit StepScratch(std::size_t lanes, bool supports_overlap)
        : lookahead(supports_overlap && env_flag_default_on("STRIX_SERVE_ASYNC_DECODE") ? lanes : 0U), decode(lanes) {}

    std::vector<std::pair<Lane*, std::string>> done;
    std::vector<std::uint32_t> decode_ids;  // the lanes that take the round (not a speculator step)
    std::vector<std::uint32_t> lane_ids;    // reused across serial lane passes
    std::vector<StepLane> step_lanes;
    std::uint32_t next_decode_lane = 0U;
    StepPlan plan;
    bool decode_due_after_prefill = false;
    std::optional<std::uint64_t> grouped_burst_through;  // legacy admission fence
    std::uint32_t held_prefill_rows = 0U;  // one cold pass already spent from this iteration
    std::uint64_t drained_prefill_rows = 0U;  // prefill drain: prompt rows served since the last decode round
    std::vector<std::uint64_t> group;
    std::vector<std::uint32_t> others;
    std::vector<GroupCandidate> candidates;
    std::vector<CohortPrompt> members;
    std::vector<Lane*> run;
    std::vector<char> ride;              // per lane: its prompt rides in this step's decode forward
    std::vector<CohortPrompt> riders;    // the prompt pieces of this step's decode forward
    struct Windows {                     // prompt windows of this step (CohortConfig::mixed_windows)
        std::vector<MixedWindowCandidate> candidates, sorted;
        std::vector<MixedWindowGrant> grants;
        std::vector<CohortGroup> groups;
        std::vector<std::uint32_t> tokens, top, keep, terminal;
        std::vector<Lane*> failed;
    } windows;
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
    SlotDraftGate slot_draft_gate;
    std::vector<SlotDraftGateState*> slot_gate_states;
    std::vector<SlotDraftSource> slot_gate_sources;
    std::vector<std::uint8_t> slot_gate_reprobes;
    std::vector<std::uint8_t> slot_gate_warmup;
    // Post-draft priced rounds: the depth class drafted, priced before the drafter (round_class_price.hpp).
    RoundClassPrices class_prices;
    std::vector<WindowPrice> window_prices;
    std::vector<RoundClassLane> class_lanes;
    // Tail rounds of the fixed served depth (tail_round_depth.hpp): live walls by (width, pass rows), the
    // round's startup quotes and lane views.
    TailRoundPrices tail_prices;
    std::vector<TailQuote> tail_quotes;
    std::vector<ProposalDepthLane> tail_lanes;
    // Exact decoding width, context band, verify budgets and depth limit.
    using DepthKey = std::tuple<std::size_t, std::size_t, std::uint32_t, std::uint32_t, std::uint32_t>;
    std::map<DepthKey, spec::RoundDepth> draft_depths;
    std::optional<DepthKey> last_depth_key;
    spec::RoundDepth* last_depth_policy = nullptr;
    std::vector<spec::RoundLaneReceipt> spec_receipts;
    std::vector<spec::MeasuredRoundDepth::Candidate> depth_candidates;
    std::vector<RoundWorkCalibration> round_work_calibration;
    std::vector<CohortChainDraft> chain_jobs;
    std::vector<::strix::session::SlotRows> chain_windows;  // STRIX_SERVE_ROUND_CHAIN: the windows a resident chained grant would verify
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

std::uint32_t lookup_draft_max_live(std::uint32_t configured) {
    return envcfg::number<std::uint32_t>("STRIX_SERVE_LOOKUP_MAX_LIVE", configured, 0U, 4096U);
}

bool lane_spec_switch(const char* setting, bool drafts_available) {
    return envcfg::flag(setting, drafts_available);
}

bool lane_spec_by_regime(const char* setting) {
    const char* value = envcfg::text(setting);
    return value == nullptr || *value == '\0';
}

bool bind_lane_spec_opt_in(const char* alias, const char* unavailable) {
    constexpr auto common = "STRIX_SERVE_LANE_SPEC";
    const auto* value = envcfg::lookup_unrecorded(common);
    const bool explicit_common = value != nullptr && *value != '\0';
    const bool requested = explicit_common ? envcfg::parse_flag(value, false) : unavailable == nullptr
        ? lane_spec_switch(alias, false) : envcfg::parse_flag(envcfg::lookup_unrecorded(alias), false);
    if (!requested) return false;
    if (unavailable == nullptr) return true;
    profile::record_decline({explicit_common ? common : alias, "on", "off", profile::DeclineOrigin::backend,
        {}, unavailable}, std::cerr);
    return false;
}

void apply_lane_spec_regime(CohortConfig& config, std::uint32_t max_live) {
    const auto regime = lane_speculation_max_live(max_live);
    config.lane_speculation.max_live = std::min(config.lane_speculation.max_live, regime);
    const auto lookup_max = config.context_draft ? lookup_draft_max_live() : 0U;
    if (lookup_max > regime) {
        config.device_draft_max_live =
            config.device_draft_max_live != 0U ? std::min(config.device_draft_max_live, regime) : regime;
        if (config.max_draft != 0U) cap_draft_by_live(config.max_draft_by_live, lookup_max, config.max_draft);
    } else if (config.max_draft != 0U) {
        cap_draft_by_live(config.max_draft_by_live, regime, config.max_draft);
    }
}

void bind_adaptive_verify_table(CohortConfig& config) {
    auto& policy = config.lane_speculation.adaptive_draft;
    if (!policy.enabled()) return;
    const auto& lanes = config.lane_speculation;
    if (lanes.batch_verify && config.max_draft != 0U)
        policy.bind_verify_table(config.max_draft_by_live, config.max_draft);
    else
        policy.bind_verify_table(lanes.max_draft_by_live, lanes.max_rows > 0U ? lanes.max_rows - 1U : 0U);
}

ServedMixedRounds resolve_served_mixed_rounds(const char* family_setting, const char* proposer_setting) {
    constexpr auto control = "STRIX_SERVE_MIXED_ROUNDS";
    const bool incumbent = lane_spec_by_regime(control);
    const bool requested = !incumbent && lane_spec_switch(control, false);
    return {.enabled = incumbent ? lane_spec_switch(family_setting, false) : requested,
            .requested = requested,
            .price_rows = mixed_row_cost_enabled(),
            .batch_proposals = envcfg::flag(proposer_setting, false, EnvFlagMatch::exact),
            .proposer_switch = proposer_setting};
}

bool bind_served_mixed_rounds(CohortConfig& config, ServedMixedRounds policy, std::uint32_t slots,
                              bool exact, const char* round_refusal, const char* proposal_refusal) {
    constexpr auto mixed_control = "STRIX_SERVE_MIXED_ROUNDS";
    const auto decline = [&](const char* lever, const char* reason) {
        profile::record_decline({lever, "1", "0", profile::DeclineOrigin::backend,
            profile::decline_regime("decode", config.prompt_slice, slots), reason}, std::cerr);
    };
    if (policy.requested && round_refusal == nullptr) {
        if (slots < 2U) round_refusal = "one-slot";
        else if (!config.lane_speculation.enabled || config.max_draft == 0U) round_refusal = "drafts-disabled";
    }
    if (!policy.requested || round_refusal != nullptr) {
        if (policy.requested) decline(mixed_control, round_refusal);
        const auto* reason = policy.requested ? round_refusal : "mixed-rounds-off";
        if (policy.price_rows) decline("STRIX_SERVE_MIXED_ROW_COST", reason);
        if (policy.batch_proposals) decline(policy.proposer_switch, reason);
        return false;
    }
    config.lane_speculation.max_live = slots;
    config.lane_speculation.batch_verify = true;
    apply_lane_spec_regime(config);
    config.price_mixed_rows = policy.price_rows && !exact;
    if (policy.price_rows && exact) decline("STRIX_SERVE_MIXED_ROW_COST", "exact-schedule");
    if (policy.batch_proposals && proposal_refusal != nullptr)
        decline(policy.proposer_switch, proposal_refusal);
    const bool batched = policy.batch_proposals && proposal_refusal == nullptr;
    std::fprintf(stderr, "strix-served-mixed-rounds/v1 max_live=%u max_draft=%u pricing=%u batch_proposals=%u\n",
                 config.lane_speculation.max_live, config.max_draft, static_cast<unsigned>(config.price_mixed_rows),
                 static_cast<unsigned>(batched));
    return batched;
}

void bind_lane_spec_regime(CohortConfig& config, std::uint32_t measured_max_live, const char* unavailable) {
    constexpr auto setting = "STRIX_SERVE_LANE_SPEC_REGIME";
    if (!envcfg::parse_flag(envcfg::lookup_unrecorded(setting), false)) return;
    if (unavailable != nullptr) {
        profile::record_decline({setting, "on", "off", profile::DeclineOrigin::backend, {}, unavailable}, std::cerr);
        return;
    }
    apply_lane_spec_regime(config, measured_max_live);
    config.draft_regime_max_live = lane_speculation_max_live(measured_max_live);
    std::fprintf(stderr, "strix-lane-spec-regime/v1 max_live=%u\n", config.draft_regime_max_live);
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

bool cohort_schedule_calibration_enabled(bool exact_schedule) {
    return !exact_schedule && envcfg::flag("STRIX_SERVE_SCHEDULE_CALIBRATION", false, EnvFlagMatch::exact);
}

static std::optional<RollingPrefillCost> resolve_rolling_prefill_cost(std::optional<RollingPrefillCost> configured) {
    constexpr auto name = "STRIX_SERVE_ROLLING_PREFILL_COST";
    if (const char* value = envcfg::text(name); value != nullptr && *value != '\0') {
        std::istringstream input(value);
        input.imbue(std::locale::classic());
        RollingPrefillCost cost;
        if (!(input >> cost.prefill.a_ms >> cost.prefill.b_ms >> cost.prefill.member_ms
                    >> cost.decode_fixed_ms >> cost.decode_lane_ms) || !(input >> std::ws).eof())
            throw std::invalid_argument(std::string(name) + " needs five space-separated costs in ms");
        configured = cost;
    }
    if (configured) {
        const auto& c = *configured;
        const double terms[] = {c.prefill.a_ms, c.prefill.b_ms, c.prefill.member_ms, c.decode_fixed_ms, c.decode_lane_ms};
        if (std::ranges::any_of(terms, [](double ms) { return !std::isfinite(ms) || ms < 0.0; }) ||
            !(c.prefill.ms(1U) > 0.0) || !(c.decode_ms(1U) > 0.0) ||
            !std::isfinite(c.prefill.ms(UINT32_MAX, UINT32_MAX) + c.decode_ms(UINT32_MAX)))
            throw std::invalid_argument("rolling prefill needs finite, nonnegative costs and positive pass and decode prices");
    }
    return configured;
}

static std::uint32_t rolling_arena_rows(const PrefillGroupCapacity& pass, const PrefillGroupPolicy& policy) {
    if (!policy.groups() || pass.members < 2U) return 0U;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>({pass.rows, pass.burst_rows, policy.max_rows}));
}

CohortDecoder::CohortDecoder(CohortBackend& backend, CohortConfig config)
    : CohortDecoder(backend, std::move(config), false) {}

CohortDecoder::CohortDecoder(CohortBackend& backend, CohortConfig config, bool defer_startup_calibration)
    : backend_(backend), config_(std::move(config)) {
    lag_gate_ = LaggedCommitGate(config_.lagged_commit);
    // Draft premium gate: on by default (CohortConfig::draft_premium, the incumbent); =0 switches it off, =1 forces it on.
    config_.draft_premium = envcfg::flag("STRIX_SERVE_DRAFT_PREMIUM", config_.draft_premium);
    config_.prompt_leaf_replay = envcfg::flag("STRIX_SERVE_PROMPT_LEAF", config_.prompt_leaf_replay,
                                              EnvFlagMatch::exact);
    if (config_.lane_speculation.adaptive_draft.enabled()) {
        bind_adaptive_verify_table(config_);
        std::fprintf(stderr, "%s\n", config_.lane_speculation.adaptive_draft.table_receipt().c_str());
    }
    config_.prompt_order = static_cast<PromptOrder>(envcfg::choice(
        "STRIX_SERVE_PROMPT_ORDER", {"short-class", "shortest", "longest", "short-class-srf"},
        static_cast<int>(config_.prompt_order)));
    config_.prompt_gap_ms = envcfg::number<double>(
        "STRIX_SERVE_PROMPT_GAP_MS", config_.prompt_gap_ms, 0.0, std::numeric_limits<double>::max());
    config_.overtake_unit = static_cast<OvertakeUnit>(envcfg::choice(
        "STRIX_SERVE_OVERTAKE_UNIT", {"request", "step"}, static_cast<int>(config_.overtake_unit)));
    config_.prompt_group.route_lookahead = envcfg::number<std::uint32_t>("STRIX_SERVE_PREFILL_ROUTE_LOOKAHEAD",
        config_.prompt_group.route_lookahead, 0U, 64U);
    config_.kv_lookahead_rows = envcfg::number<std::uint32_t>("STRIX_SERVE_KV_LOOKAHEAD_ROWS",
        config_.kv_lookahead_rows, 0U, std::numeric_limits<std::uint32_t>::max());
    {
        // Failure requeue (CohortConfig::failure_requeue_limit): retry a failed pass's not-yet-emitting requests.
        constexpr auto requeue_option = "STRIX_SERVE_FAILURE_REQUEUE";
        const bool lazy = backend_.lazy_resident_lanes();
        const char* origin = config_.failure_requeue_limit ? "config" : envcfg::text(requeue_option) ? "env" : "default";
        failure_requeue_limit_ = config_.failure_requeue_limit
            ? *config_.failure_requeue_limit
            : envcfg::number<unsigned>(requeue_option, lazy ? 2U : 0U, 0U, 16U);
        std::fprintf(stderr, "strix-serve-requeue/v1 limit=%u origin=%s lazy=%u\n", failure_requeue_limit_, origin,
                     lazy ? 1U : 0U);
    }
    // Each running lane holds one certain row in the logical round.
    config_.unified_token_budget = unified_token_budget_enabled(config_.unified_token_budget);
    if (config_.unified_token_budget) {
        constexpr auto rolling_option = "STRIX_SERVE_ROLLING_PREFILL";
        const char* requested = envcfg::lookup_unrecorded(rolling_option);
        config_.rolling_prefill = envcfg::parse_flag(requested, config_.rolling_prefill, EnvFlagMatch::exact);
        if (config_.rolling_prefill) {
            config_.rolling_prefill_cost = resolve_rolling_prefill_cost(config_.rolling_prefill_cost);
            if (!config_.rolling_prefill_cost && !envcfg::parse_flag(requested, false, EnvFlagMatch::exact)) {
                profile::record_decline({rolling_option, "on", "off", profile::DeclineOrigin::load, {},
                                         "default rolling prefill requires frozen costs"}, std::cerr);
                config_.rolling_prefill = false;
            }
        }
        envcfg::record(rolling_option, requested, config_.rolling_prefill ? "1" : "0");
    } else config_.rolling_prefill = false;
    config_.visible_prefill = envcfg::flag("STRIX_SERVE_VISIBLE_PREFILL", config_.visible_prefill,
                                           EnvFlagMatch::exact) && config_.rolling_prefill && config_.rolling_prefill_cost;
    if (config_.rolling_prefill && config_.max_num_batched_tokens == 0U)
        config_.max_num_batched_tokens = 8192U;
    {
        // The serve program's data (STRIX_SERVE_DECODING_GROUP_ROWS, bound by the CUDA TURBO wide program); EXACT
        // keeps one slice per group beside decoding lanes, and rolling prefill owns its own arena.
        constexpr auto option = "STRIX_SERVE_DECODING_GROUP_ROWS";
        const auto rows = envcfg::number<std::uint32_t>(option, config_.decoding_group_rows, 0U,
                                                         std::numeric_limits<std::uint32_t>::max());
        config_.decoding_group_rows = config_.exact_schedule || config_.rolling_prefill ? 0U : rows;
        if (rows != 0U)
            std::fprintf(stderr, "strix-decoding-group/v1 rows=%u reason=%s\n", config_.decoding_group_rows,
                         config_.exact_schedule ? "exact" : config_.rolling_prefill ? "rolling-prefill" : "bound");
    }
    {
        // The serve program's data (STRIX_SERVE_PREFILL_DRAIN, bound by the CUDA TURBO wide program); EXACT keeps
        // one prompt pass per decode round.
        constexpr auto drain_option = "STRIX_SERVE_PREFILL_DRAIN";
        const auto drain = envcfg::number<std::uint32_t>(drain_option, config_.prefill_drain_tokens, 0U,
                                                          std::numeric_limits<std::uint32_t>::max());
        config_.prefill_drain_tokens = config_.exact_schedule || config_.rolling_prefill ? 0U : drain;
        if (drain != 0U)
            std::fprintf(stderr, "strix-prefill-drain/v1 tokens=%u reason=%s\n", config_.prefill_drain_tokens,
                         config_.exact_schedule ? "exact" : config_.rolling_prefill ? "rolling-prefill" : "bound");
    }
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
    if (config_.draft.copy_probe && config_.draft.copy_probe_cap) {
        std::string caps;
        for (std::uint32_t width = 1; width <= n; ++width) {
            const auto cap = std::min({config_.draft.copy_probe_cap, max_draft_for_live(config_, width),
                                       backend_.rows_per_round() - width});
            if (width > 1U) caps += ',';
            caps += std::to_string(width) + "=" + std::to_string(cap);
        }
        std::fprintf(stderr, "cohort max_copy_by_live %s\n", caps.c_str());
    }
    if (config_.position_page_rows == 0U)
        throw std::invalid_argument("cohort decoder: page row count must be positive");
    validate_prompt_pieces(config_, backend_.prompt_piece_rule(),
                           config_.prompt_slice_decoding != 0U ? backend_.prompt_call_chunk(config_.prompt_slice) : 0U);
    // STRIX_SERVE_LANE_SPEC_MAX_LIVE=<n>: lane speculation only while at most n lanes are live (unset keeps the
    // engine's value). The A/B switch of the measured regime; scheduling only, the ids stay the target's choice.
    auto& lane_spec = config_.lane_speculation;
    auto& sam = lane_spec.dual_sam;
    sam.mode = spec::resolve_sam_mode(sam.mode);
    if (sam.enabled()) {
        // An explicit host drafter can use an existing context-only grant.
        // Preserve target-only bindings and the target's physical limits.
        if (!lane_spec.enabled && config_.context_draft && config_.max_draft != 0U) {
            lane_spec.enabled = true;
            lane_spec.max_rows = std::min(lane_spec.max_rows, 1U + std::min(config_.max_draft, spec::kSamMaxDraft - 1U));
        }
        if (lane_spec.enabled) {
            lane_spec.model_only = false;
            lane_spec.round_proposer = false;
            lane_spec.startup_depth_costs.reset();
            lane_spec.startup_depth_calibration.reset();
            config_.context_draft = false;  // the lane owns the only host index
        } else {
            sam.mode = spec::SamMode::off;
        }
    }
    if (lane_spec.cost_policy == LaneCostPolicy::measured && config_.exact_schedule)
        lane_spec.cost_policy = LaneCostPolicy::exact;
    if (config_.exact_schedule) lane_spec.round_proposer = false;
    if (const auto live = lane_spec.cost_policy == LaneCostPolicy::legacy
            ? lane_speculation_max_live(lane_spec.max_live) : lane_spec.max_live;
        live != lane_spec.max_live) {
        config_.lane_speculation.max_live = live;
        std::fprintf(stderr, "cohort decoder: lane speculation max_live %u (STRIX_SERVE_LANE_SPEC_MAX_LIVE)\n", live);
    }
    if (config_.lane_speculation.enabled) lane_spec_rows_ = validate_lane_speculation(backend_, config_.lane_speculation);
    // EXACT keeps the model-only contract. FAST/TURBO keep the cohort lookup so a
    // runtime resident refusal reaches the same fallback as an admission refusal.
    if (lane_spec.model_only && config_.exact_schedule) config_.context_draft = false;
    resident_escape_ = lane_spec.model_only && !config_.exact_schedule && spec::resident_escape_enabled();
    if (lane_spec.model_only)
        std::fprintf(stderr, "strix-resident-escape/v1 mode=%s window=%llu warm=%u margin=%.2f\n",
                     resident_escape_ ? "on" : "off",
                     static_cast<unsigned long long>(spec::ResidentEscape::kFirstWindow),
                     spec::ResidentEscape::kWarmSteps, spec::ResidentEscape::kMargin);
    if (lane_spec.cost_policy != LaneCostPolicy::legacy) {
        std::fprintf(stderr, "strix-lane-cost/v1 mode=%s max_live=%u max_window_rows=%u max_pass_rows=%u\n",
                     lane_cost_mode(lane_spec.cost_policy), lane_spec.max_live,
                     lane_spec_rows_, backend_.max_batch_verify_rows());
    }
    // A provisional executor window can opt in through an explicit grouping request.
    const auto& group_policy = config_.prompt_group;
    const auto capacity = group_policy.groups() ? backend_.prompt_group_capacity()
                                                : PrefillGroupCapacity::refused("policy-solo");
    const bool requested = group_policy.requested_grouping();
    const bool burst_default = config_.burst_admission ||
        (requested && capacity.burst_requires_group_request && capacity.burst_rows != 0U);
    config_.burst_admission =
        env_number<unsigned>("STRIX_SERVE_BURST_ADMISSION", burst_default ? 1U : 0U, 0U, 1U) != 0U;
    const auto group = capacity.for_schedule(config_.prompt_group_one_pass, config_.burst_admission || config_.rolling_prefill,
                                             requested, group_policy.max_rows);
    if (requested || group_policy.explicit_mode ||
        (group_policy.groups() && (group.members != 1U || group.burst_rows != 0U)))
        report_prefill_group(group_policy, group, n, config_.burst_admission && group.burst_rows != 0U && n > 1U);
    if (env_flag_default_off("STRIX_SERVE_BURST_ADMISSION") && (group.burst_rows == 0U || n < 2U))
        profile::record_decline({"STRIX_SERVE_BURST_ADMISSION", "1", "0", profile::DeclineOrigin::backend,
            profile::decline_regime("prefill", config_.prompt_slice, static_cast<std::uint32_t>(n)),
            n < 2U ? "one-slot" : group.members < 2U ? group.reason : "no-burst-window"}, std::cerr);
    if (const char* why = capacity.burst_refusal(config_.burst_admission, requested, group_policy.max_rows))
        report_prefill_group_refusal(why);
    if (config_.rolling_prefill) {
        const auto pass = group.single_pass();
        const auto arena_rows = n >= 2U ? rolling_arena_rows(pass, group_policy) : 0U;
        if (const auto& c = config_.rolling_prefill_cost) {
            const auto occupied_slice = config_.prompt_slice_decoding != 0U ? config_.prompt_slice_decoding
                                                                            : std::max(config_.prompt_slice, 1U);
            const auto rows = limits.rows(std::max(arena_rows, occupied_slice));
            const auto members = group_policy.groups()
                ? std::max<std::uint64_t>(1U, std::min<std::uint64_t>({pass.members, group_policy.max_members, n})) : 1U;
            rolling_prefill_gap_ms_ = c->prefill.ms(rows, members) + c->decode_ms(n);
        }
        const auto cold_passes = arena_rows != 0U && config_.burst_admission && group.burst_requires_admission &&
            config_.prompt_gap_ms == 0.0 && config_.rolling_prefill_cost ? 2U : 1U;
        std::fprintf(stderr, "strix-rolling-prefill/v1 tokens=%u cold_passes=%u arena_rows=%u pass_rows=%llu "
                     "pass_members=%llu gap_ms=%.3f pricing=%s\n", config_.max_num_batched_tokens, cold_passes, arena_rows,
                     static_cast<unsigned long long>(pass.rows), static_cast<unsigned long long>(pass.members),
                     config_.prompt_gap_ms > 0.0 ? config_.prompt_gap_ms : rolling_prefill_gap_ms_,
                     config_.rolling_prefill_cost ? "frozen"
                         : config_.prompt_gap_ms > 0.0 ? "observed" : "one-pass");
        if (const auto& c = config_.rolling_prefill_cost)
            std::fprintf(stderr, "strix-rolling-prefill-cost/v1 prefill_fixed_ms=%.6g row_ms=%.6g member_ms=%.6g "
                         "decode_fixed_ms=%.6g decode_lane_ms=%.6g\n", c->prefill.a_ms, c->prefill.b_ms, c->prefill.member_ms,
                         c->decode_fixed_ms, c->decode_lane_ms);
    }
    // the engine's one-pass burst data, or the A/B switch; one load-time identity line (the burst's widest pass)
    config_.burst_one_pass =
        env_number<unsigned>("STRIX_SERVE_BURST_ONE_PASS", config_.burst_one_pass ? 1U : 0U, 0U, 1U) != 0U;
    {
        const auto widened = group_policy.widened_for_burst(group);
        // Rolling prefill owns admission (the one-pass branch requires !rolling): the lever is inert, say so.
        const bool certified = group_policy.groups() && group.members >= 2U && group.max_members_per_pass >= 2U &&
            group.max_rows_per_pass >= 2U && n >= 2U && !config_.rolling_prefill;
        const auto members = certified ? std::min<std::uint64_t>({group.members, widened.max_members, n}) : 1U;
        const auto rows = certified ? std::min<std::uint64_t>(group.rows, widened.max_rows) : 0U;
        std::fprintf(stderr, "strix-burst-one-pass/v1 on=%u members=%llu rows=%llu reason=%s\n",
                     static_cast<unsigned>(config_.burst_one_pass && certified), static_cast<unsigned long long>(members),
                     static_cast<unsigned long long>(rows),
                     !config_.burst_one_pass ? "off" : config_.rolling_prefill ? "rolling-prefill"
                     : !group_policy.groups() ? "policy-solo" : n < 2U ? "one-slot"
                     : group.members < 2U ? (group.reason ? group.reason : "backend-has-no-group-pass")
                     : !certified ? "no-one-pass-capacity" : "certified-one-pass");
        if (!certified) config_.burst_one_pass = false;
    }
    // the engine's burst prefix sharing data, or the A/B switch (0 = off; rows otherwise); scheduling only.
    // Outside explicit backend configuration (e.g. DS41), enable a safe default when lane_home supports shared prompt
    // checkpoints and the backend supports lane state capture/restore (STRIX_SERVE_BURST_PREFIX=0 disables it).
    const bool burst_prefix_flag = envcfg::strict_flag("STRIX_SERVE_BURST_PREFIX", true);
    if (!burst_prefix_flag) {
        config_.burst_prefix_rows = 0U;
    } else if (config_.burst_prefix_rows == 0U && config_.burst_prefix_auto &&
               config_.lane_home != nullptr && config_.lane_home->supports_prompt_checkpoints() &&
               backend_.lane_state_supported()) {
        const std::uint64_t align = std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
        const std::uint64_t rows = std::max<std::uint64_t>(align, CohortConfig::kDefaultBurstPrefixRows);
        config_.burst_prefix_rows = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(rows, std::numeric_limits<std::uint32_t>::max()));
        if (config_.burst_prefix_align == 0U) {
            config_.burst_prefix_align = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(align, std::numeric_limits<std::uint32_t>::max()));
        }
    }
    config_.burst_prefix_rows = env_number<std::uint32_t>("STRIX_SERVE_BURST_PREFIX_ROWS", config_.burst_prefix_rows, 0U,
                                                          std::numeric_limits<std::uint32_t>::max());
    if (config_.burst_prefix_rows != 0U) {
        const std::uint64_t min_align = backend_.lane_state_supported()
                                            ? std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U)
                                            : 1U;
        if (config_.burst_prefix_align < min_align) {
            config_.burst_prefix_align = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(min_align, std::numeric_limits<std::uint32_t>::max()));
        }
    }
    // Apply the diagnostic controls before the EXACT and qualification guards.
    config_.lane_speculation.select_by_live =
        env_number<unsigned>("STRIX_SERVE_LANE_SELECT_BY_LIVE", config_.lane_speculation.select_by_live ? 1U : 0U, 0U,
                             1U) != 0U;
    const auto uniform_verify = env_number<unsigned>("STRIX_SERVE_UNIFORM_VERIFY_WINDOWS",
        config_.uniform_verify_windows ? 1U : 0U, 0U, 1U);
    config_.uniform_verify_windows = uniform_verify != 0U && backend_.max_batch_verify_rows() > 1U;
    config_.adaptive_draft_depth = envcfg::flag("STRIX_SERVE_ADAPTIVE_DRAFT_DEPTH", config_.adaptive_draft_depth);
    const bool bound_mixed_arithmetic = config_.deterministic_mixed_rounds && !config_.exact_schedule;
    if (bound_mixed_arithmetic) {
        config_.deterministic_mixed_rounds = envcfg::flag("STRIX_SERVE_DETERMINISTIC_MIXED_ROUNDS",
            config_.round_calibration_vocabulary == 0U, EnvFlagMatch::exact);
    }
    // The wide/narrow route arbiter decides by wall clock, so it needs routes whose ids agree: refused unless the
    // engine bound deterministic mixed arithmetic and the backend's mixed arithmetic does not follow the row count.
    const char* const wide_route_reason = !envcfg::flag("STRIX_SERVE_WIDE_ARBITER", config_.wide_route_arbiter,
                                                        EnvFlagMatch::exact) ? "off"
        : !bound_mixed_arithmetic ? "mixed-arithmetic-unbound"
        : config_.width_dependent_mixed_arithmetic ? "width-dependent-mixed-arithmetic"
        : "bound-mixed-arithmetic";
    const bool wide_route_requested = std::string_view(wide_route_reason) != "off";
    config_.wide_route_arbiter = std::string_view(wide_route_reason) == "bound-mixed-arithmetic";
    config_.wide_selection_anchors = envcfg::flag("STRIX_SERVE_WIDE_SELECTION_ANCHOR", config_.wide_selection_anchors,
                                                  EnvFlagMatch::exact);
    calibrate_schedules_ = config_.qualified_schedules && !config_.deterministic_mixed_rounds &&
        cohort_schedule_calibration_enabled(config_.exact_schedule);
    // FAST/TURBO: the fixed cohort plan follows the engine's per-backend binding (CohortConfig::fixed_cohort_plan),
    // STRIX_SERVE_FIXED_COHORT_PLAN=1/0 overrides it. An engaged table without a matching row keeps every width
    // above one at one target row per lane, i.e. speculation off at C>1 for the named drafter. The verify arithmetic
    // is bound and fixed in these tiers, so the ids do not depend on the plan: it is a performance gate; without it
    // the price and the speculation floor decide the depth. EXACT keeps the table its engine requested.
    if (!config_.exact_schedule && config_.qualified_schedules) {
        const bool fixed_plan = fixed_cohort_plan_requested(config_.fixed_cohort_plan);
        if (static std::atomic<bool> plan_receipt{false}; n > 1U && !plan_receipt.exchange(true))
            std::fprintf(stderr, "strix-fixed-cohort-plan/v1 on=%u engine=%u source=%s\n", fixed_plan ? 1U : 0U,
                         config_.fixed_cohort_plan ? 1U : 0U,
                         envcfg::text("STRIX_SERVE_FIXED_COHORT_PLAN") ? "env" : "engine");
        if (!fixed_plan) {
            config_.qualified_schedules.reset();
            calibrate_schedules_ = false;
        }
    }
    if (config_.qualified_schedules) {
        use_qualified_schedules_ = envcfg::flag("STRIX_SERVE_QUALIFIED_SCHEDULE", true, EnvFlagMatch::exact);
        auto& schedules = *config_.qualified_schedules;
        if (config_.exact_schedule || calibrate_schedules_ || !use_qualified_schedules_) schedules.clear();
        std::erase_if(schedules, [n](const QualifiedCohortSchedule& s) {
            return s.lanes < 2U || s.lanes > n || s.verify_rows < s.lanes || s.physical_rows == 0U ||
                s.id.empty() || s.id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.@")
                    != std::string::npos || !(s.speculate || s.draft_cap || s.mixed_cost) ||
                !std::isfinite(s.ab_gain) || !std::isfinite(s.ba_gain) || !(s.ab_gain > 1.0 && s.ba_gain > 1.0);
        });
        std::ranges::stable_sort(schedules, [](const auto& a, const auto& b) {
            if (a.lanes != b.lanes) return a.lanes < b.lanes;
            const auto worst_a = std::min(a.ab_gain, a.ba_gain), worst_b = std::min(b.ab_gain, b.ba_gain);
            if (worst_a != worst_b) return worst_a > worst_b;
            const auto best_a = std::max(a.ab_gain, a.ba_gain), best_b = std::max(b.ab_gain, b.ba_gain);
            return best_a == best_b ? a.id < b.id : best_a > best_b;
        });
        schedule_receipts_.resize(static_cast<std::size_t>(n) + 1U);
    }
    if (config_.exact_schedule || config_.deterministic_mixed_rounds ||
        (config_.qualified_schedules && !calibrate_schedules_)) {
        // Measured choices may change the physical target pass. Freeze them
        // before any round runs. Acceptance can still set each lane's depth.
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
    config_.pack_prompt_chunks = envcfg::flag("STRIX_SERVE_PACK_PROMPT_CHUNKS", config_.pack_prompt_chunks,
                                             EnvFlagMatch::exact);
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
    // Prompt windows: one load-time identity line. The window is the backend's per-lane verify window; the route
    // needs a backend that resets a lane for windows and runs several lanes' windows in one verify.
    config_.mixed_windows =
        env_number<unsigned>("STRIX_SERVE_MIXED_WINDOWS", config_.mixed_windows ? 1U : 0U, 0U, 1U) != 0U;
    config_.mixed_window_prompt_rows = env_number<std::uint64_t>("STRIX_SERVE_MIXED_PROMPT_ROWS",
        config_.mixed_window_prompt_rows, 1U, std::numeric_limits<std::uint32_t>::max());
    {
        const auto window = backend_.lanes() != 0U ? std::min(backend_.max_window(0U), backend_.max_batch_verify_rows()) : 0U;
        const char* reason = !config_.mixed_windows ? "off"
            : !backend_.supports_prompt_windows() ? "backend-has-no-prompt-window"
            : window < 2U ? "no-batch-verify-window"
            : config_.uniform_verify_windows ? "uniform-verify-windows"
            : config_.lane_home != nullptr ? "lane-home"
            : backend_.live_decode_weight_routes() ? "live-decode-weight-routes"
            // EXACT: the window route replaces the prefill program; without a bitwise receipt it stays declined.
            : config_.exact_schedule ? "exact-route"
            // TURBO on a width-kind mixed pass: a window's KV and first id would follow the live row count.
            : config_.width_dependent_mixed_arithmetic ? "width-dependent-mixed-arithmetic"
            : "certified-windows";
        const bool on = std::string_view(reason) == "certified-windows";
        if (on) {
            prompt_windows_ = {window, config_.mixed_window_prompt_rows};
            // One mixed path: the windows replace the phase-program co-forward.
            if (config_.forward_prompts) {
                config_.forward_prompts = false;
                std::fprintf(stderr, "strix-mixed-windows/v1 replaces=forward-prompts\n");
            }
        } else {
            config_.mixed_windows = false;
        }
        std::fprintf(stderr, "strix-mixed-windows/v1 on=%u window_rows=%u prompt_rows=%llu pass_rows=%u reason=%s\n",
                     on ? 1U : 0U, on ? window : 0U, static_cast<unsigned long long>(config_.mixed_window_prompt_rows),
                     backend_.max_batch_verify_rows(), reason);
    }
    lanes_.resize(n);
    step_scratch_ = std::make_unique<StepScratch>(n, backend_.supports_decode_overlap());
    // Explicit drafters can supply a legacy batch without implementing the
    // managed proposer contract. Price the path that actually runs.
    const bool mixed_drafter = lane_spec.batch_verify && backend_.max_batch_verify_rows() > 1U &&
        backend_.device_drafts();
    step_scratch_->speculation_floor = speculation_floor_enabled(config_.speculation_floor, config_.exact_schedule);
    if (static std::atomic<bool> floor_receipt{false}; n > 1U && lane_spec.batch_verify && !floor_receipt.exchange(true))
        std::fprintf(stderr, "strix-spec-floor/v2 on=%u engine=%u depth=%u exact=%u fixed_plan=%u cost_policy=%s "
                     "guard_min_floor=%u guard_probe_every=%u guard_suspend=%u..%u guard_margin=%.2f wide=measured\n",
                     step_scratch_->speculation_floor ? 1U : 0U, config_.speculation_floor ? 1U : 0U,
                     kSpeculationFloorDepth, config_.exact_schedule ? 1U : 0U,
                     config_.qualified_schedules ? 1U : 0U, lane_cost_mode(lane_spec.cost_policy),
                     SpeculationFloorGuard::kMinFloorSamples, SpeculationFloorGuard::kPlainProbeRounds,
                     SpeculationFloorGuard::kSuspendRounds, SpeculationFloorGuard::kMaxSuspendRounds,
                     SpeculationFloorGuard::kLossMargin);
    if (!config_.exact_schedule && config_.deterministic_mixed_rounds && mixed_drafter)
        step_scratch_->round_work_calibration = load_round_work_calibration();
    if (!config_.exact_schedule && lane_spec.round_proposer && mixed_drafter && !live_weights)
        step_scratch_->wide_verify = backend_.wide_verify_plan();
    const bool wide_verify = step_scratch_->wide_verify.rows != 0U;
    step_scratch_->round_work_pricing = config_.calibrated_round_work && !config_.exact_schedule &&
        config_.deterministic_mixed_rounds && n > 1U && mixed_drafter && lane_spec.round_proposer &&
        envcfg::flag("STRIX_SERVE_ROUND_WORK_PRICING", true, EnvFlagMatch::exact);
    constexpr char startup_setting[] = "STRIX_SERVE_ROUND_STARTUP_CALIBRATION";
    const char* raw = envcfg::text(startup_setting);
    const bool plain_only = raw && std::string_view(raw) == "plain";
    const bool wide_pricing = wide_verify && n > 1U && config_.round_calibration_vocabulary != 0U &&
        !plain_only && envcfg::flag(startup_setting, true, EnvFlagMatch::exact);
    step_scratch_->pending_wide_work = wide_pricing;
    step_scratch_->pending_round_work = step_scratch_->round_work_pricing && !live_weights &&
        step_scratch_->round_work_calibration.empty() && lane_spec.startup_depth_calibration != nullptr;
    // Deterministic rounds take work prices only from the frozen startup cost table (keep_first): the first process
    // measures once and every later process reads the same quotes. Without a table every process would re-time the
    // passes and pick depths (verify rows) from its own clock, so the lever declines instead of measuring.
    if (step_scratch_->pending_round_work && !frozen_round_work_table()) {
        step_scratch_->round_work_pricing = false;
        step_scratch_->pending_round_work = false;
        profile::record_decline({"STRIX_SERVE_ROUND_WORK_PRICING", "1", "0", profile::DeclineOrigin::backend,
            profile::decline_regime("decode", config_.prompt_slice, n), "no-frozen-cost-table"}, std::cerr);
    }
    if (wide_verify && config_.round_calibration_vocabulary != 0U)
        std::fprintf(stderr, "strix-wide-verify/v1 bucket_max=%u pricing=%s plain_refresh=%u\n",
                     step_scratch_->wide_verify.rows,
                     wide_pricing ? "startup" : "plain", wide_plain_refresh_rounds());
    if (wide_verify)
        std::fprintf(stderr, "strix-wide-arbiter/v1 enabled=%u reason=%s probe_period=%u probe_rounds=%u "
                     "min_samples=%u key=context_class,width statistic=committed_ids_per_decode_ms\n",
                     config_.wide_route_arbiter ? 1U : 0U, wide_route_reason, wide_route_probe_period(),
                     WideRouteArbiter::probe_rounds, WideRouteArbiter::min_samples);
    if (wide_verify && wide_route_requested && !config_.wide_route_arbiter)
        profile::record_decline({"STRIX_SERVE_WIDE_ARBITER", "1", "0", profile::DeclineOrigin::backend,
            profile::decline_regime("decode", config_.prompt_slice, n), wide_route_reason}, std::cerr);
    if (bound_mixed_arithmetic && !wide_verify) {
        step_scratch_->startup_pricing = !config_.deterministic_mixed_rounds && n > 1U &&
            config_.round_calibration_vocabulary != 0U &&
            (plain_only || envcfg::flag(startup_setting, true, EnvFlagMatch::exact));
        std::fprintf(stderr, "strix-mixed-rounds/v1 deterministic=%u pricing=%s\n",
            config_.deterministic_mixed_rounds ? 1U : 0U, step_scratch_->startup_pricing ? (plain_only ? "plain" : "startup") :
            config_.deterministic_mixed_rounds ? "work" : "wall");
        if (step_scratch_->startup_pricing && !plain_only && mixed_drafter && !live_weights) {
            measure_startup("round_calibration", [&] { calibrate_startup_rounds(); });
            settle_lazy_startup();
        }
    }
    if (config_.make_native_draft_policy) step_scratch_->native_draft = config_.make_native_draft_policy();
    if (config_.exact_schedule) {
        lane_spec.startup_depth_calibration.reset();
        lane_spec.startup_depth_costs.reset();
    }
    if (!defer_startup_calibration) {
        if (step_scratch_->pending_wide_work) calibrate_startup();
        else {
            warm_speculative_replay();
            calibrate_startup_depth();
        }
    }
}

void CohortDecoder::warm_speculative_replay() {
    // Trial decoders run with round_calibration_vocabulary 0 and skip this.
    const auto vocabulary = config_.round_calibration_vocabulary;
    if (vocabulary == 0U || config_.exact_schedule || !backend_.device_drafts() || !idle() ||
        !speculative_replay_requested() || !speculative_replay_warm() ||
        std::exchange(step_scratch_->replay_warmed, true)) return;
    measure_startup("speculative_replay_warm", [&] {
        auto scratch_config = config_;
        scratch_config.round_calibration_vocabulary = 0U;
        scratch_config.calibrated_round_work = false;
        scratch_config.wide_verify_calibration.reset();
        scratch_config.lane_speculation.startup_depth_calibration.reset();
        CohortDecoder trial(backend_, scratch_config);
        trial.run_receipt_on_ = false;  // a startup trial is not a served burst
        CohortRequest request;
        request.id = 1U;
        request.prompt = startup_warmup_prompt(16U, vocabulary, 0U);
        request.max_tokens = 2U + 2U * (1U + WideVerifyPlan::max_drafts);
        request.retain = request.reuse = false;
        request.retain_resident_reply = false;
        trial.submit(std::move(request));
        speculative_replay_startup_flag() = true;
        try {
            trial.run();
        } catch (...) {
            speculative_replay_startup_flag() = false;
            throw;
        }
        speculative_replay_startup_flag() = false;
        const auto results = trial.take_finished();
        std::fprintf(stderr, "strix-speculative-replay-startup/v1 requests=%zu error=%s\n", results.size(),
                     results.empty() ? "unfinished" : results.front().error.empty() ? "none" : "request");
    });
}

void CohortDecoder::calibrate_startup_depth() {
    auto& lane_spec = config_.lane_speculation;
    if (!lane_spec.startup_depth_calibration || !idle() ||
        !std::exchange(step_scratch_->pending_depth_table, false)) return;
    calibrate_lane_depth(backend_, lane_spec, lane_spec_rows_, config_.prompt_slice);
}

void CohortDecoder::calibrate_startup() {
    // All tables are published at startup. An incomplete ladder stays
    // incomplete for this decoder's lifetime.
    if (!idle() || std::exchange(step_scratch_->startup_calibrated, true)) return;
    // Captured before any timed trial: a first capture inside a trial would be priced as work.
    warm_speculative_replay();
    calibrate_startup_depth();
    if (step_scratch_->pending_round_work) {
        if (!step_scratch_->startup_trial && backend_.lazy_resident_lanes()) backend_.report_lane_memory("ready");
        measure_startup("round_work_calibration", [&] { calibrate_startup_rounds(true); });
    }
    if (step_scratch_->pending_wide_work)
        measure_startup("wide_verify_calibration", [&] {
            const auto classes = FixedSpecRound::shape_guard() ? std::size_t{1} : wide_context_seeds.size();
            for (std::size_t length = 0; length < classes; ++length)
                calibrate_startup_rounds(true, length);
        });
    // Both pricings are done: return the lanes they grew (a lazy backend only).
    if (step_scratch_->pending_round_work || step_scratch_->pending_wide_work) settle_lazy_startup();
    config_.lane_speculation.startup_depth_calibration.reset();
    config_.wide_verify_calibration.reset();
}

void validate_prompt_pieces(const CohortConfig& config, PromptPieceRule rule, std::uint64_t slice_first_chunk) {
    if (const std::uint32_t busy = config.prompt_slice_decoding; busy != 0U) {
        if (!rule.cuttable())
            throw std::invalid_argument("cohort decoder: bounded prompt slices need the backend's piece rule");
        if (busy >= config.prompt_slice)
            throw std::invalid_argument("cohort decoder: the decoding slice must be smaller than the prompt slice");
        // With no short form every nonempty tail is legal, even after a single aligned unit.
        if (rule.short_rows == 0U ? busy < rule.align
                                  : std::uint64_t{busy} / rule.align * rule.align <= 2ULL * rule.short_rows + rule.align)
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

CohortDecoder::~CohortDecoder() {
    cycle_log_.flush();
    if (adaptive_ledger_.rounds != 0U) std::fprintf(stderr, "%s\n", adaptive_ledger_.line().c_str());
    // The floor's commit receipt once more at shutdown (a short cell may never reach the periodic one).
    if (step_scratch_ && step_scratch_->speculation_floor && step_scratch_->floor_receipt_steps != 0U)
        print_spec_commit_receipt(step_scratch_->floor_receipt_steps, step_scratch_->floor_guards, true);
    // The lever's activity receipt (prompt windows): rows and pieces served, merged into a decode verify or alone.
    if (prompt_windows_.enabled())
        std::fprintf(stderr, "strix-mixed-windows/v1 summary rows=%llu pieces=%llu merged_steps=%llu alone_steps=%llu "
                             "drafted_steps=%llu held_steps=%llu nofit_steps=%llu retried=%llu\n",
                     static_cast<unsigned long long>(window_rows_), static_cast<unsigned long long>(window_pieces_),
                     static_cast<unsigned long long>(window_merged_), static_cast<unsigned long long>(window_alone_),
                     static_cast<unsigned long long>(window_drafted_), static_cast<unsigned long long>(window_held_),
                     static_cast<unsigned long long>(window_nofit_), static_cast<unsigned long long>(window_retried_));
}

std::uint32_t CohortDecoder::release_idle_lanes() {
    if (step_scratch_->startup_trial || !backend_.lazy_resident_lanes()) return 0U;
    const auto due = backend_.next_idle_release();
    const auto now = std::chrono::steady_clock::now();
    if (!due || *due > now || now < idle_release_retry_) return 0U;
    const auto retry_later = [&] { idle_release_retry_ = now + std::chrono::seconds(1); };  // never spin the owner
    std::uint32_t released = 0U;
    try {
        released = backend_.release_idle_lanes(now);
    } catch (const std::runtime_error& ex) {
        // Optional work: a lane that cannot be returned stays backed (no request is affected).
        retry_later();
        std::fprintf(stderr, "strix-lazy-lanes/v1 event=idle-release-failed error=%s\n", ex.what());
        return 0U;
    }
    if (released == 0U) retry_later();
    if (released != 0U) {
        std::fprintf(stderr, "strix-lazy-lanes/v1 event=idle-release released=%u live=%zu\n", released,
                     static_cast<std::size_t>(live()));
        backend_.report_lane_memory("idle-release");
    }
    return released;
}

std::optional<std::chrono::steady_clock::time_point> CohortDecoder::idle_release_due() const {
    if (step_scratch_->startup_trial || !backend_.lazy_resident_lanes()) return std::nullopt;
    const auto due = backend_.next_idle_release();
    return due ? std::optional{std::max(*due, idle_release_retry_)} : std::nullopt;
}

void CohortDecoder::settle_lazy_startup() {
    // Lazy resident lanes price every width on real lanes like eager ones (the same ladder and cache, so the same
    // tables and ids), then return the lanes the calibration grew: memory follows real demand from here on.
    if (step_scratch_->startup_trial || !backend_.lazy_resident_lanes()) return;
    const auto evicted = backend_.settle_startup_lanes();
    std::fprintf(stderr, "strix-lazy-lanes/v1 event=startup-calibrated evicted=%u\n", evicted);
    backend_.report_lane_memory("startup-calibrated");
}

bool CohortDecoder::frozen_round_work_table() const {
    const auto* input = config_.lane_speculation.startup_depth_calibration.get();
    return input && !input->key.device.empty() && cost_table_directory_from_env().has_value() &&
        !cost_table_executable_identity().empty();
}

void CohortDecoder::calibrate_startup_rounds(bool work_pricing, std::optional<std::size_t> wide_class) {
    // Measure the production forward and its commit with synthetic prompts.
    // The sample's acceptance and request state never enter the live owner.
    const bool wide_pricing = wide_class.has_value();
    const bool warm_ladder = wide_class == 0U;
    const auto wide = wide_pricing ? step_scratch_->wide_verify : WideVerifyPlan{};
    const auto min_samples = wide_pricing ? wide_price_samples : round_price_samples;
    const auto physical = wide.rows != 0U ? wide.rows : backend_.max_batch_verify_rows();
    const auto logical = std::min({backend_.rows_per_round(), backend_.max_round_verify_rows(),
        config_.max_num_batched_tokens == 0U ? UINT32_MAX : config_.max_num_batched_tokens});
    const auto max_width = static_cast<std::uint32_t>(std::min<std::size_t>(
        {lanes_.size(), config_.lane_speculation.max_live, max_round_work_width,
         wide.rows == 0U ? max_round_work_width : std::bit_floor(std::min(logical, wide.rows)) / WideVerifyPlan::lane_rows}));
    const auto positions = backend_.max_positions();
    if (positions < 8U || max_width < 2U) return;
    const auto prompt_cap = positions - 6U;
    const auto prompt_rows = wide_pricing
        ? std::min(wide_context_seeds[*wide_class], positions > 40U ? positions - 40U : 2U)
        : envcfg::number<std::uint32_t>("STRIX_SERVE_ROUND_CALIBRATION_CONTEXT",
            std::min(128U, prompt_cap), 2U, prompt_cap);
    if (wide_pricing && wide_context_class(prompt_rows) != *wide_class) return;
    const auto* input = !work_pricing ? nullptr : wide.rows != 0U ? config_.wide_verify_calibration.get()
        : config_.lane_speculation.startup_depth_calibration.get();
    const auto vocabulary = input ? input->vocabulary : config_.round_calibration_vocabulary;
    if (vocabulary < 4U) return;
    auto scratch_config = config_;
    scratch_config.round_calibration_vocabulary = 0U;
    scratch_config.calibrated_round_work = false;
    scratch_config.wide_verify_calibration.reset();
    if (work_pricing) scratch_config.lane_speculation.startup_depth_calibration.reset();
    scratch_config.deterministic_mixed_rounds = false;
    scratch_config.round_arms.enabled = false;
    scratch_config.learn_cost = false;
    scratch_config.price_mixed_rows = false;
    scratch_config.lane_home = nullptr;
    scratch_config.timeline = {};
    scratch_config.make_native_draft_policy = {};
    if (wide_pricing) scratch_config.forward_prompts = false;

    // Sample the width ladder and the admitted endpoint. Keep startup work
    // bounded independently of slot capacity.
    std::vector<std::uint32_t> widths;
    for (std::uint32_t width = 2U; width < max_width; width *= 2U) widths.push_back(width);
    widths.push_back(max_width);

    std::optional<CostTableCache> cache;
    if (input && !input->key.device.empty()) {
        if (auto directory = cost_table_directory_from_env()) {
            auto key = input->key;
            key.binary = cost_table_executable_identity();
            if (!key.binary.empty()) {
                key.policy = cost_table_policy_identity(key.policy +
                    (wide.rows != 0U ? ";round-wide-verify-v4;slots=" : ";round-work-v2;slots=") +
                    std::to_string(lanes_.size()) +
                    ";width=" + std::to_string(max_width) + ";prompt=" + std::to_string(prompt_rows) +
                    ";slice=" + std::to_string(config_.prompt_slice) + ";positions=" + std::to_string(positions) +
                    ";verify=" + std::to_string(physical) + ";" + std::to_string(logical) +
                    ";" + std::to_string(backend_.rows_per_forward()) + ";" + std::to_string(backend_.max_window(0U)) +
                    ";draft=" + std::to_string(config_.max_draft) + ";pass=" +
                    std::to_string(static_cast<unsigned>(config_.lane_speculation.verify_pass)));
                if (wide_pricing)
                    key.policy = cost_table_policy_identity(key.policy + ";tap-rows=" + std::to_string(wide.tap_rows));
                cache.emplace(std::move(*directory), std::move(key), CostTableOptions{.recheck_fraction = 0.0,
                    .keep_first = true, .keep_first_min_samples = min_samples});
            }
        }
    }
    const auto price_key = [&](unsigned width) { return wide.rows == 0U ? width : wide.lane_bucket(width); };
    auto& work_prices = wide_pricing ? step_scratch_->wide_work_prices[*wide_class] : step_scratch_->startup_work_prices;
    const auto work_context = spec::context_bin(prompt_rows);
    if (!wide_pricing) step_scratch_->startup_work_context = work_context;
    bool cached = false;
    if (cache) {
        auto saved = read_startup_work_prices(*cache, widths, wide);
        if (!saved.empty()) {
            work_prices = std::move(saved);
            cached = true;
        }
    }
    const auto trial_prompt_rows = warm_ladder && cached ? std::min(prompt_rows, 4U) : prompt_rows;
    const auto report_work_prices = [&](const char* source) {
        std::fprintf(stderr, "strix-round-work-calibration/v1 source=%s widths=%zu context=%u max_lanes=%u max_bucket=%u\n",
                     source, work_prices.size(), prompt_rows, max_width, wide.lane_bucket(max_width));
        for (const auto& [width, band] : work_prices)
            for (const auto& quote : band.drafts)
                std::fprintf(stderr, "strix-round-work-price/v1 width=%u bucket_key=%u depth=%u rows=%u passes=%u "
                    "plain_ms=%.3f cycle_ms=%.3f context=%u samples_required=%u\n", wide_pricing ? width / WideVerifyPlan::lane_rows : width,
                    wide_pricing ? width : 0U, quote.depth, quote.verify_rows,
                    quote.verify_passes, band.plain_ms, quote.ms, prompt_rows, min_samples);
    };
    if (cached && !warm_ladder) {
        report_work_prices("cache");
        return;
    }
    using Clock = std::chrono::steady_clock;
    auto remaining = wide_pricing && FixedSpecRound::shape_guard() ? Clock::duration::zero()
        : std::chrono::duration_cast<Clock::duration>(std::chrono::milliseconds(
            envcfg::number<unsigned>("STRIX_SERVE_ROUND_WORK_CALIBRATION_MS", 12000U, 1U, 30000U)));
    auto deadline = work_pricing && !warm_ladder ? Clock::now() + remaining : Clock::time_point::max();
    const auto expired = [&] { return work_pricing && Clock::now() >= deadline; };
    // Lazy lanes: back exactly the lanes the next priced width uses, immediately before its trial, and move the
    // deadline by the growth time, so growth (allocation, directory publish, window captures) is never charged to
    // the clock. The transient peak is the widest width actually priced (not every admitted lane); the same widths
    // are priced as eager, so the tables and ids are unchanged. Best effort: lanes that do not fit grow later inside
    // the trial, as before. settle_lazy_startup returns them all afterwards.
    std::uint32_t ladder_backed = 1U;
    const auto grow_ladder = [&](std::uint32_t width) {
        if (!backend_.lazy_resident_lanes() || width <= ladder_backed) return;
        const auto grow_start = Clock::now();
        width = std::min<std::uint32_t>(width, static_cast<std::uint32_t>(lanes_.size()));
        std::vector<std::uint32_t> ladder_lanes(width);
        std::iota(ladder_lanes.begin(), ladder_lanes.end(), 0U);
        std::uint32_t grown = 0U;
        try {
            for (std::uint32_t round = 0U; round < width; ++round) {
                const auto wave = backend_.grow_lanes(ladder_lanes, width);
                if (wave == 0U) break;
                grown += wave;
            }
        } catch (const std::runtime_error& ex) {
            std::fprintf(stderr, "strix-lazy-lanes/v1 event=calibration-grow-failed width=%u error=%s\n", width,
                         ex.what());
        }
        ladder_backed = width;
        const auto spent = Clock::now() - grow_start;
        if (work_pricing && deadline != Clock::time_point::max())
            deadline += std::chrono::duration_cast<Clock::duration>(spent);
        std::fprintf(stderr, "strix-lazy-lanes/v1 event=calibration-grow width=%u grown=%u ms=%.1f\n", width, grown,
                     std::chrono::duration<double, std::milli>(spent).count());
    };
    const auto depth_cap = [&](std::uint32_t width) {
        const auto draft_limit = work_pricing ? config_.max_draft : max_draft_for_live(config_, width);
        return std::min({spec::round_depth_limit(width, logical, physical),
            draft_limit, std::max(backend_.max_window(0U), 1U) - 1U, WideVerifyPlan::max_drafts});
    };
    auto sample_widths = widths;
    // The shortest-context ladder captures every bucket, widest first. A
    // longer class prices narrow first: its synthetic prompts grow with the
    // width, and a width whose predicted prefill misses the deadline (and all
    // wider ones) stays unpriced, which the live policy treats as a K grant.
    if (warm_ladder) std::ranges::reverse(sample_widths);
    const bool narrow_first = wide_pricing && !warm_ladder;
    double prefill_ms_per_row = 0.0;
    for (const auto width : sample_widths) {
        if (warm_ladder) deadline = Clock::time_point::max();
        else if (expired()) break;
        const auto cap = depth_cap(width);
        if (work_pricing && cap == 0U) continue;
        const auto key = price_key(width);
        const bool quote_needed = !wide_pricing || (remaining > Clock::duration::zero() && !work_prices.contains(key));
        std::vector<std::uint32_t> arms{0U};
        if (wide_pricing) arms.push_back(cap);
        else for (const auto depth : {1U, 2U, 4U, cap})
            if (depth <= cap && depth > arms.back()) arms.push_back(depth);
        const std::uint32_t sweeps = wide_pricing ? 2U * wide_price_samples : 4U;
        // A wide sweep is plain (drains the prior K successor), plain (kept),
        // foreground K, steady K.
        const auto outputs = 2U + sweeps * (wide_pricing ? 2U + 2U * (1U + cap)
            : std::accumulate(arms.begin(), arms.end(), 0U,
                [](std::uint32_t count, std::uint32_t depth) { return count + 1U + depth; }));
        const auto warm_outputs = wide_pricing ? 2U * (cap + 1U) : 0U;
        if (!wide_pricing && outputs > positions - prompt_rows) continue;
        if (wide_pricing && cap + 2U > positions - prompt_rows) {
            std::fprintf(stderr, "strix-wide-verify-warmup/v1 bucket=%u lanes=%u result=short-context\n", key, width);
            continue;
        }
        grow_ladder(width);
        const auto trial_outputs = std::min(outputs + warm_outputs, positions - prompt_rows);
        if (narrow_first && quote_needed && prefill_ms_per_row > 0.0) {
            const auto predicted = std::chrono::duration<double, std::milli>(
                prefill_ms_per_row * static_cast<double>(std::uint64_t{width} * trial_prompt_rows));
            if (Clock::now() + std::chrono::duration_cast<Clock::duration>(predicted) >= deadline) {
                std::fprintf(stderr, "strix-wide-verify-warmup/v1 bucket=%u lanes=%u result=prefill-budget "
                    "predicted_prefill_ms=%.1f context=%u\n", key, width, predicted.count(), prompt_rows);
                break;
            }
        }
        StartupRoundTrial probe{width, 0U, {}, work_pricing};
        auto quote_started = Clock::time_point{};
        bool cancel = false;
        CohortDecoder trial(backend_, scratch_config);
        trial.run_receipt_on_ = false;  // a startup trial is not a served burst
        trial.step_scratch_->startup_trial = &probe;
        trial.step_scratch_->wide_verify = wide;
        trial.config_.lane_speculation.select_by_live = false;
        trial.config_.adaptive_draft_depth = false;
        std::vector<StartupRoundSample> prices(arms.size());
        std::vector<unsigned> counts(arms.size());
        // Wide K is quoted twice: steady (every lane reuses its prepared
        // block, prices[1]) and entered from a plain round (every lane
        // drafts in the foreground plus one cold lane, below).
        StartupRoundSample foreground_price;
        unsigned foreground_count = 0U;
        const unsigned required = min_samples;
        const auto complete_samples = [&] {
            return wide_pricing && foreground_count >= wide_foreground_samples &&
                std::ranges::all_of(counts, [&](unsigned count) { return count >= required; });
        };
        const auto cleanup = [&] {
            cancel = true;
            trial.run();
            return trial.take_finished();
        };
        try {
            for (std::uint32_t lane = 0U; lane < width; ++lane) {
                CohortRequest request;
                request.id = lane + 1U;
                request.prompt = startup_warmup_prompt(trial_prompt_rows, vocabulary, lane);
                request.max_tokens = trial_outputs;
                request.retain = request.reuse = false;
                request.retain_resident_reply = false;
                request.cancelled = [&] { return cancel; };
                trial.submit(std::move(request));
            }
            const auto still_prefilling = [&] {
                return std::ranges::any_of(trial.lanes_, [](const auto& lane) {
                    return lane && (lane->prompt_left() != 0U || lane->first_due);
                });
            };
            // The shortest-context ladder warms every admitted bucket.
            // A broken prompt route cannot keep the owner in startup.
            const auto max_prefill_turns = std::uint64_t{width} * (trial_prompt_rows + 2U);
            const auto prefill_started = Clock::now();
            do {
                trial.step();
            } while (trial.steps() < max_prefill_turns && (warm_ladder || !expired()) &&
                     trial.live() == width && still_prefilling());
            if (narrow_first && !still_prefilling() && trial_prompt_rows != 0U)
                prefill_ms_per_row = std::max(prefill_ms_per_row,
                    std::chrono::duration<double, std::milli>(Clock::now() - prefill_started).count() /
                    static_cast<double>(std::uint64_t{width} * trial_prompt_rows));
            if (wide_pricing && !expired() && trial.live() == width && !still_prefilling()) {
                probe.depth = cap;
                probe.wide_detail = "no-wide-trial-round";
                for (unsigned warm = 0U; warm < 2U && trial.live() == width && (!expired() || warm_ladder); ++warm)
                    trial.step();
                std::fprintf(stderr, "strix-wide-verify-warmup/v1 bucket=%u lanes=%u result=%s detail=%s\n",
                             key, width, probe.wide_ready ? "ready" : "unavailable",
                             probe.wide_ready ? "none" : probe.wide_detail);
                if (!probe.wide_ready)
                    WideVerifyPlan::decline("startup replay capture unavailable", "bucket=" + std::to_string(key));
                if (warm_ladder) {
                    quote_started = Clock::now();
                    deadline = quote_started + remaining;
                }
            }
            if (quote_needed && wide_pricing && probe.wide_ready) {
                // plain after K (unrecorded: it still pays the prior steady
                // round's successor draft), plain after plain (kept),
                // foreground K (after plain, one lane forced cold), steady K.
                for (std::uint32_t turn = 0U; turn < 4U * sweeps && !expired() && !complete_samples() &&
                     trial.live() == width; ++turn) {
                    const auto step = turn % 4U;
                    const auto phase = step == 0U ? 0U : step - 1U;
                    probe.depth = phase == 0U ? 0U : cap;
                    if (phase == 1U) backend_.admit_round_draft_lane((turn / 4U) % width);
                    probe.sample = {};
                    exec::GraphCaptureWatch capture;
                    trial.step();
                    const auto& sample = probe.sample;
                    if (step == 0U || capture.captured() || sample.width != width || sample.depth != probe.depth ||
                        !(sample.ms > 0.0) || !std::isfinite(sample.ms) || sample.context_band != *wide_class)
                        continue;
                    auto& price = phase == 1U ? foreground_price : prices[phase == 0U ? 0U : 1U];
                    auto& count = phase == 1U ? foreground_count : counts[phase == 0U ? 0U : 1U];
                    if (count != 0U && (sample.physical_rows != price.physical_rows || sample.passes != price.passes))
                        continue;
                    // Plain and steady keep their best round (the same
                    // statistic on both sides of the comparison); the
                    // foreground surcharge keeps its worst round.
                    if (count++ == 0U || (phase == 1U ? sample.ms > price.ms : sample.ms < price.ms))
                        price = sample;
                }
            } else if (quote_needed && !wide_pricing) {
                // A width is one stage and runs whole: the budget is read only before a width starts, so every
                // published quote holds the same sweep count (no wall-clock-dependent partial quotes).
                for (std::uint32_t sweep = 0U; sweep < sweeps && !complete_samples() && trial.live() == width;
                     ++sweep) {
                    for (std::size_t i = 0U; i < arms.size() && !complete_samples() && trial.live() == width; ++i) {
                        const auto arm = sweep % 2U == 0U ? i : arms.size() - i - 1U;
                        probe.depth = arms[arm];
                        probe.sample = {};
                        exec::GraphCaptureWatch capture;
                        trial.step();
                        const auto& sample = probe.sample;
                        if (sweep == 0U || capture.captured() || sample.width != width ||
                            sample.depth != probe.depth || !(sample.ms > 0.0) || !std::isfinite(sample.ms))
                            continue;
                        if (counts[arm] != 0U && ((sample.context_band != prices[arm].context_band) ||
                            (work_pricing && (sample.physical_rows != prices[arm].physical_rows ||
                                              sample.passes != prices[arm].passes)))) continue;
                        // Every arm keeps its best warm round (plain MIN against draft MAX priced the drafts
                        // out at every width); the wide quote above uses the same statistic.
                        auto& price = prices[arm];
                        if (counts[arm]++ == 0U || keeps_round_price(sample.ms, price.ms)) price = sample;
                    }
                }
            }
        } catch (...) {
            cleanup_keeping_contract_error([&] { (void)cleanup(); });
            throw;
        }
        if (wide_pricing && quote_needed && quote_started != Clock::time_point{})
            remaining = std::max(Clock::duration::zero(), remaining - (Clock::now() - quote_started));
        const auto results = cleanup();
        if (wide_pricing && (!probe.wide_ready || results.size() != width ||
            std::ranges::any_of(results, [](const auto& result) { return !result.error.empty(); }))) {
            work_prices.erase(key);
            continue;
        }
        if (counts.front() < min_samples || results.size() != width ||
            (wide_pricing && (counts.back() < min_samples || foreground_count < wide_foreground_samples)) ||
            (work_pricing && !wide_pricing && prices.front().context_band != work_context) ||
            std::ranges::any_of(results, [](const auto& result) { return !result.error.empty(); })) continue;
        for (std::size_t i = 0U; i < prices.size(); ++i) {
            const auto& sample = prices[i];
            if (counts[i] < min_samples ||
                (!wide_pricing && sample.context_band != prices.front().context_band)) continue;
            const auto k = arms[i];
            const auto offered = width * k;
            if (work_pricing) {
                auto& band = work_prices[key];
                const double ms = k == 0U ? std::max(0.001, std::floor(sample.ms * 1000.0) / 1000.0)
                                          : std::ceil(sample.ms * 1000.0) / 1000.0;
                if (k == 0U) {
                    band.plain_ms = ms;
                    band.plain_rows = sample.physical_rows;
                    band.plain_passes = sample.passes;
                } else {
                    const double foreground_ms = wide_pricing
                        ? std::max(ms, std::ceil(foreground_price.ms * 1000.0) / 1000.0) : 0.0;
                    band.drafts.push_back({k, sample.physical_rows, sample.passes, ms, foreground_ms});
                    if (wide_pricing)
                        std::fprintf(stderr, "strix-wide-price/v2 bucket=%u lanes=%u depth=%u context=%u "
                            "plain_ms=%.3f steady_ms=%.3f foreground_ms=%.3f steady_samples=%u foreground_samples=%u\n",
                            key, width, k, prompt_rows, band.plain_ms, ms, foreground_ms, counts[i], foreground_count);
                }
                if (cache && !wide_pricing) cache->record("r." + std::to_string(width) + "." + std::to_string(k) + "." +
                    std::to_string(sample.physical_rows) + "." + std::to_string(sample.passes), {ms, counts[i]});
            } else {
                auto& cost = step_scratch_->startup_costs[{width, prices.front().context_band}];
                cost.observe(k == 0U ? spec::MeasuredRoundDepth::Shape{} :
                    spec::MeasuredRoundDepth::Shape{k, width, offered}, sample.ms, width + offered);
            }
            std::fprintf(stderr, "strix-round-calibration/v1 width=%u context_band=%zu depth=%u samples=%u "
                "cycle_ms=%.3f draft_ms=%.3f verify_ms=%.3f commit_ms=%.3f partial_lanes=%u rows=%u passes=%u "
                "fused_draft=%u\n",
                width, sample.context_band, k, counts[i], sample.ms, sample.draft_ms, sample.verify_ms,
                std::max(0.0, sample.ms - sample.draft_ms - sample.verify_ms), sample.partial_lanes,
                sample.physical_rows, sample.passes, sample.fused_draft ? 1U : 0U);
        }
    }
    if (!work_pricing) return;
    if (wide_pricing) {
        const bool complete = work_prices.size() == widths.size();
        if (complete && cache && !cached) {
            for (const auto width : widths) {
                const auto& band = work_prices.at(price_key(width));
                const auto& quote = band.drafts.front();
                const auto prefix = "r." + std::to_string(width);
                cache->record(prefix + ".0." + std::to_string(band.plain_rows) + "." +
                    std::to_string(band.plain_passes), {band.plain_ms, min_samples});
                cache->record(prefix + "." + std::to_string(quote.depth) + "." + std::to_string(quote.verify_rows) +
                    "." + std::to_string(quote.verify_passes), {quote.ms, min_samples});
                cache->record("f." + std::to_string(width) + "." + std::to_string(quote.depth) + "." +
                    std::to_string(quote.verify_rows) + "." + std::to_string(quote.verify_passes),
                    {quote.foreground_ms, wide_foreground_samples});
            }
            if (cache->store()) {
                auto saved = read_startup_work_prices(*cache, widths, wide);
                if (!saved.empty()) work_prices = std::move(saved);
            }
        }
        report_work_prices(complete ? (cached ? "cache" : "device") :
            remaining == Clock::duration::zero() ? "partial-budget" : "partial-unpriced");
    } else {
        if (cache && cache->store()) {
            if (auto saved = read_startup_work_prices(*cache, widths, wide); !saved.empty()) work_prices = std::move(saved);
        }
        report_work_prices(work_prices.empty() ? (expired() ? "budget" : "unpriced") : "device");
    }
}

void bind_mixed_service(CohortConfig& config, MixedServicePieces pieces, PromptPieceRule rule, std::uint64_t chunk) {
    if (env_number<unsigned>("STRIX_SERVE_PROMPT_PIECES", 1U, 0U, 1U) == 0U) pieces.piece_rows = 0U;
    config.prompt_slice_decoding = mixed_service_piece_rows(pieces, rule, chunk);
    if (config.prompt_slice_decoding != 0U) config.prompt_share = pieces.prompt_share;
    config.prompt_share = env_number<double>("STRIX_SERVE_PROMPT_SHARE", config.prompt_share, 0.0, 1.0e6);
    config.trace_steps = config.trace_steps || env_flag_default_off("STRIX_SERVE_STEP_TRACE");
}

void bind_solo_prefill(CohortConfig& config, const SoloPrefill& policy) {
    const auto slice = std::min<std::uint64_t>(std::max<std::uint64_t>(policy.prompt_slice(), 1U), UINT32_MAX);
    config.prompt_slice = static_cast<std::uint32_t>(slice);
    config.prompt_slice_decoding = 0U;
    if (policy.binds())
        bind_mixed_service(config, {policy.interleave_rows, config.prompt_share}, policy.piece_rule(), slice);
}

std::uint64_t CohortDecoder::piece_rows(Lane& l, std::uint64_t want, std::uint32_t full_slice, bool bounded,
                                        bool priced, bool& over, bool fixed) {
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
    if (fixed) return co_forward_piece_rows(l.chunk_end - l.prompt_read, want, backend_.prompt_piece_rule());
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

std::array<std::uint64_t, 2> CohortDecoder::wide_route_samples() const {
    std::array<std::uint64_t, 2> total{};
    if (step_scratch_)
        for (const auto& [key, route] : step_scratch_->wide_route)
            for (std::size_t i = 0; i < total.size(); ++i) total[i] += route.samples[i];
    return total;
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
    const auto committed = token_limit(r);
    const auto margin = 1U + std::uint64_t{config_.kv_lookahead_rows} + (may_draft ? config_.max_draft : 0U);
    if (committed > UINT64_MAX - margin || r.prompt.size() > UINT64_MAX - committed - margin) return std::nullopt;
    const auto positions = r.prompt.size() + committed + margin;
    if (config_.position_page_bytes != 0U)
        return cohort_lane_bytes(positions, config_.position_page_rows, config_.position_page_bytes, config_.lane_bytes);
    return cohort_lane_bytes(positions, 1U, config_.position_bytes, config_.lane_bytes);
}

void CohortDecoder::submit(CohortRequest request) {
    // Direct cohort callers can supply history without going through job_sampling_policy.
    if (request.sampling_history && !request.selection && request.sampling.temperature == 0.F)
        request.sampling = guarded_greedy_policy();
    // Runtime prefix/snapshot stores do not own embedding leases. Supplied rows live with this request only;
    // reusing token-only checkpoint keys across an interner epoch would alias another image.
    if (request.embeds) request.reuse = request.retain = request.retain_resident_reply = false;
    // Admission allocates everything this request's completion needs: room for its result (finished_ keeps the
    // capacity, take_finished) and in the drain buffer (drain_finished swaps the two, so both hold the outstanding
    // count), and its failure text. An allocation failure here throws before anything is queued.
    const auto outstanding = finished_.size() + waiting_.size() + static_cast<std::size_t>(live()) + 1U;
    finished_.reserve(outstanding);
    drained_.reserve(outstanding);
    Waiting w;
    w.failure_reserve = reserve_failure_text();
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
        std::fprintf(stderr, "strix-request-error/v1 id=%llu stage=submit error=%s\n",
                     static_cast<unsigned long long>(request.id), error.c_str());
        CohortResult r;
        r.id = request.id;
        r.error = std::move(error);
        r.submit_ms = r.done_ms = w.submit_ms;
        finished_.push_back(std::move(r));
        return;
    }
    w.request = std::move(request);
    waiting_.push_back(std::move(w));
    if (run_receipt_on_ && cycle_receipt_enabled())
        run_window_.request(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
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

std::vector<CohortResult> CohortDecoder::take_finished() {
    std::vector<CohortResult> out;
    if (finished_.empty()) return out;
    out.reserve(finished_.size());  // std::bad_alloc: nothing moved, the results stay queued
    std::move(finished_.begin(), finished_.end(), std::back_inserter(out));
    finished_.clear();  // keeps the capacity reserved at submit
    return out;
}

std::span<CohortResult> CohortDecoder::drain_finished() noexcept {
    // Both buffers were reserved at submit to at least every request outstanding since (the count grows only there;
    // a requeue moves a lane back to waiting_), so after the swap finished_ still has room for every completion.
    drained_.clear();
    finished_.swap(drained_);
    return {drained_.data(), drained_.size()};
}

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
    if (request.fork_frontier && request.reuse) {
        const bool native_fork = backend_.supports_lane_fork();
        const bool checkpoint_home = config_.lane_home != nullptr && config_.burst_prefix_rows != 0U;
        if (native_fork || (checkpoint_home && !request.turn)) {
            const std::uint64_t align = native_fork
                ? std::max<std::uint64_t>(backend_.lane_restore_alignment(),
                                          std::max<std::uint64_t>(backend_.paged_kv_block_rows(), 1U))
                : std::max<std::uint32_t>(config_.burst_prefix_align, 1U);
            const std::uint64_t n = (static_cast<std::uint64_t>(*request.fork_frontier) / align) * align;
            if (n != 0U) {
                for (auto& lane : lanes_) {
                    if (!lane || lane->request.fork_frontier != request.fork_frontier || lane->riding ||
                        lane->share_done || lane->prompt_read >= n || n >= request.prompt.size() ||
                        n >= lane->request.prompt.size() || lane->windowed) continue;
                    if (!native_fork && (!lane->request.retain || lane->request.turn)) continue;
                    if (!native_fork && (lane->share_at == 0U || lane->share_aligned) && config_.prompt_slice_decoding != 0U &&
                        lane->prompt_read > lane->prompt_start) continue;
                    if (lane->share_at == 0U || lane->share_aligned) {
                        const std::uint64_t prev_aligned = lane->share_aligned ? lane->share_at : 0U;
                        lane->share_at = n;
                        lane->share_aligned = false;
                        if (prev_aligned > n) lane->enqueue_share_mark(prev_aligned, true);
                    }
                    if (lane->share_at == n) return true;
                }
            }
            if (native_fork) return false;
        }
    }
    if (paged_prefix_home_) {
        // The producer uses its ordinary prefill plan. If it passes the
        // checkpoint in a larger pass, the follower is released cold.
        for (const auto& lane : lanes_) {
            if (!lane || lane->windowed || lane->prompt_left() == 0U || lane->prompt_read >= config_.prompt_slice) continue;
            if (paged_prefix_home_->common_checkpoint(request, lane->request) != 0U)
                return !paged_prefix_home_->has_paged_prefix(request);
        }
        return false;
    }
    // the cut is a piece end of the unbounded schedule: under bounded slices a producer runs the unbounded schedule's
    // calls until its checkpoint (the prompt call below), so only a producer that has not started its prompt is chosen
    if (config_.burst_prefix_rows == 0U || config_.lane_home == nullptr || !request.reuse || request.turn || request.prompt.size() < 2U)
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
        if (l.share_at == 0U || l.share_aligned) {
            if (l.prompt_read > boundary) continue;  // read past it already: nothing to hand over
            if (config_.prompt_slice_decoding != 0U && l.prompt_read > l.prompt_start) continue;  // pieces already cut
            const std::uint64_t prev_aligned = l.share_aligned ? l.share_at : 0U;
            l.share_at = boundary;
            l.share_aligned = false;
            if (prev_aligned > boundary) l.enqueue_share_mark(prev_aligned, true);
        } else if (boundary > l.share_at && l.prompt_read <= boundary &&
                   (config_.prompt_slice_decoding == 0U || l.prompt_read <= l.prompt_start)) {
            l.enqueue_share_mark(boundary, false);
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

    const bool phase_programs = backend_.forward_prompt_rows().phase_programs;
    std::vector<std::uint32_t> victims;
    for (std::uint32_t slot = 0U; slot < lanes_.size(); ++slot) {
        const auto* lane = lanes_[slot].get();
        // A decode suffix may span multiple weight images. Only evict a
        // prompt-only lane if the backend cannot replay the whole suffix.
        if (lane && lane->order > head.order && lane->prompt_start == 0U && lane->prompt_read > 0U &&
            !lane->sampler && !lane->request.selection && !lane->request.turn && (!lane->riding || phase_programs) &&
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
            lane.alternate_speculator.reset();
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
        paused.failure_requeues = lane.failure_requeues;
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
    if (lane.windowed) {
        // A window-route prompt replays as the same kept windows (its bits are its lone windows').
        std::vector<std::uint32_t> picks;
        std::uint32_t last = 0U;
        while (position < lane.prompt_read) {
            const std::uint32_t rows = prompt_windows_.piece(position, prompt.size());
            if (rows == 0U) throw std::logic_error("cohort decoder: prompt window replay past the prompt");
            if (position == 0U && !backend_.begin_prompt_window(slot))
                throw std::runtime_error("cohort decoder: the backend declined a prompt window replay");
            const CohortGroup group{slot, rows, false, lane.order + 1U, position, 0U, CohortOutput::greedy, 0U, true};
            picks.assign(rows, 0U);
            backend_.verify(std::span(&group, 1U), prompt.subspan(position, rows), picks);
            last = picks.back();
            if (backend_.selected_commit_pending()) {
                // A staged backend's next input: the next prompt row, or the first id the lane already delivered.
                const bool last_piece = position + rows == prompt.size();
                const std::uint32_t terminal = !last_piece ? prompt[position + rows]
                    : lane.result.ids.empty() ? last : lane.result.ids.front();
                backend_.commit_selected(std::span(&rows, 1U), std::span(&terminal, 1U));
            } else {
                backend_.commit(std::span(&rows, 1U));
            }
            position += rows;
        }
        if (position != lane.prompt_read)
            throw std::logic_error("cohort decoder: incomplete prompt replay");
        if (lane.whole && !lane.result.ids.empty() && position == prompt.size() && last != lane.result.ids.front())
            throw std::runtime_error("cohort decoder: recomputed prefill ID differs from the delivered ID");
    } else {
        for (const auto& piece : lane.prompt_replay) {
            backend_.prefill_request(slot, prompt.subspan(position, piece.rows), position == 0U, piece.scope);
            position += piece.rows;
        }
        if (position != lane.prompt_read)
            throw std::logic_error("cohort decoder: incomplete prompt replay");
        if (lane.whole && !lane.result.ids.empty() && backend_.prefill_top(slot) != lane.result.ids.front())
            throw std::runtime_error("cohort decoder: recomputed prefill ID differs from the delivered ID");
    }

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
        complete_request(std::move(r));
        return true;
    });
    const bool lazy_lanes = backend_.lazy_resident_lanes();
    // A failed pass requeued its requests: install what a background allocation prepared before they run again, so
    // the retry does not overlap that allocator (one allocator at a time, as the owner's own growth already waits).
    if (std::exchange(settle_before_admit_, false) && !waiting_.empty()) {
        const auto settled = settle_background_lanes();
        std::fprintf(stderr, "strix-lazy-lanes/v1 event=requeue-settle installed=%u live=%zu\n", settled,
                     static_cast<std::size_t>(live()));
    }
    if (lazy_lanes && !waiting_.empty()) {
        std::vector<std::uint32_t> free_lanes;
        for (std::size_t i = 0U; i < lanes_.size(); ++i)
            if (open_lane(i)) free_lanes.push_back(static_cast<std::uint32_t>(i));
        // Best effort: a wave that fails (any runtime error: capacity, allocation, capture, directory copy) only
        // leaves lanes unbacked; prepare_lane below decides each request alone. Logic errors stay fatal.
        try {
            const auto grown = backend_.grow_lanes(free_lanes, static_cast<std::uint32_t>(waiting_.size()));
            if (grown != 0U && !step_scratch_->startup_trial &&
                !std::exchange(step_scratch_->lazy_first_wave_reported, true))
                backend_.report_lane_memory("first-wave");
        } catch (const std::runtime_error& ex) {
            ++lazy_lane_declines_;
            std::fprintf(stderr, "strix-lazy-lanes/v1 event=grow-failed live=%zu error=%s\n",
                         static_cast<std::size_t>(live()), ex.what());
        }
    }
    while (!waiting_.empty()) {
        auto free = lanes_.begin();
        while (free != lanes_.end() && !open_lane(static_cast<std::size_t>(free - lanes_.begin()))) ++free;
        if (free == lanes_.end()) {
            if (live() == 0U && fail_waiting_without_lanes()) return;
            if (preempt_waiter(true)) continue;
            return;
        }
        const auto fits = [&](Waiting& w) {
            if (!w.suspended && burst_prefix_wait(w.request)) {
                if (!w.share_wait) ++burst_prefix_waits_;
                w.share_wait = true;
                return false;
            }
            return (config_.memory_budget == 0U || w.bytes <= config_.memory_budget - used_bytes_) &&
                (!config_.request_fits || config_.request_fits(w.request));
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
        bool ranked = false;
        if (!resumed && (waiting_[pick].request.reuse || config_.lane_home)) {
            const auto& request = waiting_[pick].request;
            std::pair<std::uint64_t, unsigned> best{};
            for (auto slot = free; slot != lanes_.end(); ++slot) {
                const auto index = static_cast<std::uint32_t>(slot - lanes_.begin());
                if (!open_lane(index)) continue;
                const auto rows = !request.reuse ? 0U : config_.lane_home
                    ? config_.lane_home->resident_prefix_rows(index, request)
                    : backend_.resident_prefix_rows(index, request.prompt, request.traits);
                const auto priority = config_.lane_home ? config_.lane_home->idle_lane_priority(index) : 0U;
                const auto rank = std::pair{rows, priority};
                if (rank > best) {
                    best = rank;
                    free = slot;
                    ranked = true;
                }
            }
        }
        // Deferred lazy growth: with no prefix/home preference, a free lane that already holds its memory first.
        const auto backed_first = [&] {
            return first_backed_free_lane(
                static_cast<std::uint32_t>(lanes_.size()), [&](std::uint32_t i) { return open_lane(i); },
                [&](std::uint32_t i) { return backend_.lane_backed(i); });
        };
        const bool prefer_backed =
            lazy_lanes && !ranked && !step_scratch_->startup_trial && backend_.prefer_backed_lanes();
        if (prefer_backed) {
            if (const auto lane = backed_first()) free = lanes_.begin() + static_cast<std::ptrdiff_t>(*lane);
        }
        // Lazy resident lanes: back the chosen lane before its request leaves the queue (the reference admits a
        // request only after its blocks are allocated). A lane that does not fit never reaches a forward, so a
        // failure is this request's alone: it waits for a finishing lane, or fails if nothing runs to free memory.
        if (lazy_lanes) {
            auto index = static_cast<std::uint32_t>(free - lanes_.begin());
            // The backfill worker is still preparing this lane: wait queued while anything runs (the live lanes keep
            // decoding; the next steps install the lanes as they finish). With nothing live, or in a startup pricing
            // trial, prepare below waits for the batch as before.
            if (live() != 0U && !step_scratch_->startup_trial && backend_.lane_pending(index)) {
                // Polling the pending lane can install another completed lane from the same wave.
                const auto ready = prefer_backed ? backed_first() : std::nullopt;
                if (!ready || !backend_.lane_backed(*ready)) {
                    ++lazy_lane_pending_;
                    return;
                }
                index = *ready;
                free = lanes_.begin() + static_cast<std::ptrdiff_t>(index);
            }
            std::string declined;
            const auto prepare = [&] {
                declined.clear();
                try {
                    backend_.prepare_lane(index);
                } catch (const std::runtime_error& ex) {
                    // Capacity, allocation and any other runtime failure of this lane's preparation (capture, graph,
                    // directory copy) decline this request only; logic errors stay fatal.
                    declined = ex.what();
                    if (declined.empty()) declined = "lane preparation failed";
                }
            };
            prepare();
            if (!declined.empty()) {
                // Idle release leaves gaps: a free lane that is already backed needs no memory, use it first.
                for (auto other = lanes_.begin(); other != lanes_.end(); ++other) {
                    const auto candidate = static_cast<std::uint32_t>(other - lanes_.begin());
                    if (*other || candidate == index || !backend_.lane_backed(candidate)) continue;
                    free = other;
                    index = candidate;
                    prepare();
                    break;
                }
            }
            if (!declined.empty()) {
                ++lazy_lane_declines_;
                const bool requeue = live() != 0U;
                // Retried every step while waiting: log the 1st, 2nd, 4th, 8th... and every real failure.
                if (!requeue || std::has_single_bit(lazy_lane_declines_))
                    std::fprintf(stderr, "strix-lazy-lanes/v1 event=prepare-refused lane=%u live=%zu action=%s\n",
                             index, static_cast<std::size_t>(live()), requeue ? "requeue" : "fail");
                if (requeue) {
                    ++admission_blocked_;
                    return;
                }
                // Nothing runs, but a background allocation may still hold lanes it prepared: install them and admit
                // again (they need no memory) before this request is refused.
                if (settle_background_lanes() != 0U) {
                    ++admission_blocked_;
                    continue;
                }
                std::fprintf(stderr, "strix-request-error/v1 id=%llu stage=admit error=%s\n",
                             static_cast<unsigned long long>(waiting_[pick].request.id), declined.c_str());
                Waiting refused = std::move(waiting_[pick]);
                waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(pick));
                CohortResult r = refused.suspended ? std::move(refused.suspended->result) : CohortResult{};
                r.id = refused.request.id;
                r.submit_ms = refused.submit_ms;
                r.done_ms = now_ms();
                try { r.error = "admit: " + declined; }
                catch (const std::bad_alloc&) { serve::record_failure(r.error, refused.failure_reserve, "admit: lane refused"); }
                r.finish = "error";
                complete_request(std::move(r));
                continue;
            }
        }
        // A request without host memory for its lane, sampler or drafter ends here as a named failure (the text
        // reserved at its submission); the decoder and its live lanes continue.
        const auto refuse_out_of_memory = [&](CohortResult&& r, std::string& reserve, std::string_view why) {
            r.done_ms = now_ms();
            r.error.clear();
            serve::record_failure(r.error, reserve, why);
            r.finish = "error";
            complete_request(std::move(r));
        };
        std::unique_ptr<Lane> lane;
        if (resumed) lane = std::move(waiting_[pick].suspended);
        else {
            try { lane = std::make_unique<Lane>(); }
            catch (const std::bad_alloc&) {
                Waiting refused = std::move(waiting_[pick]);
                waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(pick));
                CohortResult r;
                r.id = refused.request.id;
                r.submit_ms = refused.submit_ms;
                refuse_out_of_memory(std::move(r), refused.failure_reserve, "admit: no host memory for the lane");
                continue;
            }
        }
        lane->wide_warm = false;  // a joined or resumed lane drafts its first wide block in the foreground
        Waiting w = std::move(waiting_[pick]);
        waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(pick));
        lane->request = std::move(w.request);
        if (!resumed) lane->failure_reserve = std::move(w.failure_reserve);
        lane->order = w.order;
        lane->failure_requeues = w.failure_requeues;
        lane->result.id = lane->request.id;
        lane->result.submit_ms = w.submit_ms;
        lane->bytes = w.bytes;
        lane->whole = backend_.prefill_emits_first();
        const bool lazy_draft = step_scratch_->lazy_context_draft;
        try {
        if (!resumed && token_sampling_enabled(lane->request.sampling)) {
            // A stable request identity makes an explicit seed replayable across lane assignments (the request's
            // options carry it: the default identity, or the one the engine's own job sampler would have drawn).
            lane->sampler = std::make_shared<TokenSampler>(lane->request.sampling, lane->request.sampler_options);
            lane->sampler->history = lane->request.sampling_history;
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
        } catch (const std::bad_alloc&) {
            // only a fresh lane allocates here: its result holds only its identity
            refuse_out_of_memory(std::move(lane->result), lane->failure_reserve,
                                 "admit: no host memory for the request's sampler or drafter");
            continue;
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
        if (!resumed && step_scratch_->host_pipeline) {
            try { l.result.ids.reserve(static_cast<std::size_t>(token_limit(l.request))); }
            catch (const std::bad_alloc&) {}  // the existing incremental vector can still serve this request
        }
        if (!l.request.traits.empty()) backend_.bind_lane(index, l.request.id, l.request.traits);
        if (l.request.embeds) backend_.bind_lane_embeds(index, l.request.embeds);
        else if (backend_.supports_embed_rows()) backend_.bind_lane_embeds(index, {});
        if (!l.request.cache_conversation.empty())
            backend_.bind_cache_conversation(index, l.request.cache_conversation, l.request.retain);
        if (l.sampler) backend_.bind_sampler(index, l.sampler);
        if (l.request.selection && l.request.selection_reads_logits) backend_.bind_score_selection(index);
        l.round_draft_bound = false;
        if (!l.request.embeds && config_.lane_speculation.round_proposer && !config_.deterministic_mixed_rounds &&
            !config_.admission_first_drafts && !step_scratch_->startup_pricing && !step_scratch_->startup_trial && !l.request.selection &&
            (!l.sampler || l.sampled_drafts) && token_limit(l.request) > 1U) {
            backend_.admit_round_draft_lane(index);
            l.speculator = std::make_unique<LaneSpeculator>(
                backend_, index, config_.lane_speculation, lane_spec_rows_, l.sampler.get());
        }
        if (l.request.selection && !l.request.selection_reads_logits)
            l.pass_selects = backend_.bind_selection(index, l.request.id, l.request.selection, l.request.stop);
        l.result.weight_extent = l.request.prompt.size() + token_limit(l.request);
        if (!backend_.live_decode_weight_routes())
            l.result.weight_route =
                backend_.request_weight_route_scoped(index, {l.request.prompt.size(), l.result.weight_extent});
        auto* home = config_.lane_home ? config_.lane_home : paged_prefix_home_.get();
        if (config_.prompt_leaf_replay && home && !resumed && !step_scratch_->startup_trial &&
            (l.request.reuse || l.request.retain))
            l.bind_leaf(backend_);
        // With a shared KV home every admitted lane opens there (it decides reuse); without one, the round-1 calls.
        if (resumed) {
            recompute_lane(index, l);
        } else if (config_.lane_home != nullptr || l.request.reuse) {
            const auto& p = l.request.prompt;
            std::uint64_t restored = 0U;
            if (home) {
                restored = l.leaf_key ? home->admit_with_leaf(index, l.request, *l.leaf_key, l.replay)
                                      : home->admit(index, l.request);
                if (l.leaf_key && ((restored == p.size()) != bool(l.replay) ||
                    (l.replay && !l.replay->matches(*l.leaf_key, restored))))
                    throw std::logic_error("cohort decoder: mismatched prompt leaf");
                l.result.leaf_replayed = bool(l.replay);
            }
            if (!restored && l.request.fork_frontier && !l.request.prompt_scores && backend_.supports_lane_fork()) {
                const std::uint64_t align = std::max<std::uint64_t>(
                    backend_.lane_restore_alignment(),
                    std::max<std::uint64_t>(backend_.paged_kv_block_rows(), 1U));
                const auto n = (static_cast<std::uint64_t>(*l.request.fork_frontier) / align) * align;
                for (std::uint32_t src = 0; src < lanes_.size(); ++src) {
                    const auto& peer = lanes_[src];
                    if (src == index || !peer || peer->request.fork_frontier != l.request.fork_frontier ||
                        !n || peer->position != n || peer->prompt_read != n || peer->riding ||
                        n >= p.size() || n >= peer->request.prompt.size() ||
                        !std::equal(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(n), peer->request.prompt.begin()))
                        continue;
                    try {
                        if (backend_.fork_lane_from(src, index, n)) {
                            restored = n;
                            break;
                        }
                    } catch (const std::bad_alloc& ex) {
                        std::fprintf(stderr,
                            "strix: optional lane fork (%u -> %u, %llu rows) out of host memory (%s); falling back to cold prefill\n",
                            src, static_cast<unsigned>(index), static_cast<unsigned long long>(n), ex.what());
                        break;
                    } catch (const DeviceAllocationError& ex) {
                        std::fprintf(stderr,
                            "strix: optional lane fork (%u -> %u, %llu rows) out of device memory (%s); falling back to cold prefill\n",
                            src, static_cast<unsigned>(index), static_cast<unsigned long long>(n), ex.what());
                        break;
                    }
                }
            }
            if (!config_.lane_home && restored == 0U && !l.request.prompt_scores) restored = backend_.restore(index, p);
            // a whole-prompt backend may restore the whole prompt: its first id then comes from the restored last row
            if (restored > p.size() - (l.whole ? 0U : 1U))
                throw std::logic_error("cohort decoder: restore returned more rows than the lane may restore");
            l.prompt_read = l.prompt_start = l.position = l.result.restored = restored;
            if (config_.lane_home != nullptr && config_.lane_home->supports_root_checkpoint() &&
                l.request.retain && !l.request.turn && !l.request.prompt_scores && !l.request.fork_frontier) {
                const std::uint64_t align = std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
                const std::uint64_t prompt_rows_total = p.size() - (l.whole ? 0U : 1U);
                if (l.request.stable_prefix != 0U) {
                    const std::uint64_t root = (static_cast<std::uint64_t>(l.request.stable_prefix) / align) * align;
                    if (root > l.prompt_start && root < prompt_rows_total && root < p.size())
                        l.enqueue_share_mark(root, false);
                }
                if (l.request.ephemeral_prefix != 0U) {
                    const std::uint64_t eph = (static_cast<std::uint64_t>(l.request.ephemeral_prefix) / align) * align;
                    if (eph > l.prompt_start && eph < prompt_rows_total && eph < p.size())
                        l.enqueue_share_mark(eph, false);
                }
            }
            if (config_.lane_home != nullptr) {
                if (const auto boundary = config_.lane_home->aligned_capture_boundary(l.request, l.prompt_start); boundary != 0U) {
                    l.enqueue_share_mark(boundary, true);
                }
            }
            if (config_.lane_home)
                l.result.restored_reply = config_.lane_home->restored_reply_rows(index);
            if (restored != 0 && l.request.prefilled) l.request.prefilled(restored);
            if (l.whole && l.prompt_left() == 0) l.first_due = true;
            else if (l.prompt_left() == 0) l.pending = p.back();
        }
        timeline("admit", l, l.result.restored, admission_start, timeline_now_ms() - admission_start);
        } catch (const std::logic_error& ex) {  // a contract violation stays fatal, after the lane is retired
            timeline("admit", l, l.result.restored, admission_start, timeline_now_ms() - admission_start);
            cleanup_keeping_contract_error([&] { finish(l, lane_failure(l, "admit", ex.what())); });
            throw;
        } catch (const std::exception& ex) {
            timeline("admit", l, l.result.restored, admission_start, timeline_now_ms() - admission_start);
            finish(l, lane_failure(l, "admit", ex.what()));
        }
    }
}

bool CohortDecoder::open_lane(std::size_t index) const {
    return !lanes_[index] && !backend_.lane_retired(static_cast<std::uint32_t>(index));
}

bool CohortDecoder::fail_waiting_without_lanes() {
    if (lanes_.empty() || waiting_.empty()) return false;
    for (std::size_t i = 0U; i < lanes_.size(); ++i)
        if (!backend_.lane_retired(static_cast<std::uint32_t>(i))) return false;
    for (auto& w : waiting_) {
        CohortResult r = w.suspended ? std::move(w.suspended->result) : CohortResult{};
        r.id = w.request.id;
        r.submit_ms = w.submit_ms;
        r.done_ms = now_ms();
        serve::record_failure(r.error, w.suspended ? w.suspended->failure_reserve : w.failure_reserve,
                              "admit: no usable lane (every lane is retired)");
        r.finish = "error";
        complete_request(std::move(r));
    }
    waiting_.clear();
    return true;
}

bool retryable_failure(const std::exception& ex) noexcept {
    return dynamic_cast<const DeviceAllocationError*>(&ex) != nullptr ||
           dynamic_cast<const ResidentKvCapacityError*>(&ex) != nullptr;
}

std::string CohortDecoder::lane_failure(Lane& lane, std::string_view stage, std::string_view what) noexcept {
    std::string error;
    try {
        error.reserve(stage.size() + 2U + what.size());
        error.append(stage).append(": ").append(what);
    } catch (const std::bad_alloc&) {
        error.clear();
        serve::record_failure(error, lane.failure_reserve, stage);
    }
    return error;
}

void CohortDecoder::fail_lanes(std::span<Lane* const> lanes, std::string_view stage, std::string_view what,
                               bool retryable) {
    std::exception_ptr release_error;
    for (Lane* lane : lanes) {
        auto error = lane_failure(*lane, stage, what);
        try {
            // A request that emitted nothing yet is retried from its first row (bounded) when its failure is a memory
            // refusal; any other ends here and the client gets the error.
            if (retryable && requeue_failed_lane(*lane, error)) continue;
            finish(*lane, std::move(error));  // frees the lane and returns its budget before the backend release
        } catch (...) {
            if (!release_error) release_error = std::current_exception();
        }
    }
    if (release_error) std::rethrow_exception(release_error);
}

bool CohortDecoder::requeue_failed_lane(Lane& lane, std::string_view error) {
    // Only a request with nothing delivered: its retry recomputes it from its first row like any admission, so no id
    // that already left the server is computed twice. Startup trials keep failing (their caller owns the outcome).
    if (failure_requeue_limit_ == 0U || lane.failure_requeues >= failure_requeue_limit_ || !lane.result.ids.empty() ||
        lane.result.cancelled || step_scratch_->startup_trial)
        return false;
    const auto slot = std::ranges::find_if(lanes_, [&](const auto& l) { return l.get() == &lane; });
    if (slot == lanes_.end()) return false;
    const auto index = static_cast<std::uint32_t>(slot - lanes_.begin());
    // The queue entry is allocated before anything of the lane moves: without memory for it the lane is not requeued
    // (its caller finishes it as failed).
    const auto at = std::ranges::find_if(waiting_, [&](const Waiting& w) { return w.order > lane.order; });
    std::deque<Waiting>::iterator retry;
    try { retry = waiting_.emplace(at); } catch (const std::bad_alloc&) { return false; }
    std::fprintf(stderr, "strix-request-requeue/v1 id=%llu lane=%u attempt=%u limit=%u live=%zu error=%.*s\n",
                 static_cast<unsigned long long>(lane.result.id), index, lane.failure_requeues + 1U,
                 failure_requeue_limit_, static_cast<std::size_t>(live()), static_cast<int>(error.size()), error.data());
    timeline("requeue", lane, lane.position, timeline_now_ms());
    try {
        if (config_.lane_home != nullptr) {
            // every admitted lane leaves its home (failed ones too); nothing of this one is reusable
            std::vector<std::uint32_t> committed = lane.request.prompt;
            committed.resize(static_cast<std::size_t>(std::min<std::uint64_t>(committed.size(), lane.position)));
            config_.lane_home->retire(index, lane.request, committed, false);
        }
    } catch (const std::exception& ex) {
        if (config_.lane_home) config_.lane_home->forget_resident(index);
        std::cerr << "cohort decoder: lane home retire failed (" << ex.what() << "); lane requeued without it\n";
    }
    used_bytes_ -= lane.bytes;
    // Back at its arrival place: ahead of every request that arrived after it.
    retry->request = std::move(lane.request);
    retry->order = lane.order;
    retry->submit_ms = lane.result.submit_ms;
    retry->bytes = lane.bytes;
    retry->failure_requeues = lane.failure_requeues + 1U;
    retry->failure_reserve = std::move(lane.failure_reserve);
    ++failure_requeues_;
    settle_before_admit_ = true;  // the retry runs with one allocator (admit settles a background allocation)
    try {
        backend_.release(index);
    } catch (...) {
        if (config_.lane_home) config_.lane_home->forget_resident(index);
        lanes_[index].reset();
        throw;
    }
    lanes_[index].reset();
    return true;
}

std::uint32_t CohortDecoder::settle_background_lanes() {
    if (step_scratch_->startup_trial || !backend_.lazy_resident_lanes()) return 0U;
    try {
        return backend_.settle_background_lanes();
    } catch (const std::runtime_error& ex) {
        std::fprintf(stderr, "strix-lazy-lanes/v1 event=settle-failed error=%s\n", ex.what());
        return 0U;
    }
}

void CohortDecoder::complete_request(CohortResult&& result) {
    finished_.push_back(std::move(result));
    if (run_window_.open()) {
        const auto& completed = finished_.back();
        try {
            std::fprintf(stderr, "strix-serve-request/v1 %s\n",
                         format_request_receipt(completed.id, completed.finish, completed.ids).c_str());
        } catch (...) {
            // Receipt formatting is optional and must never prevent lane retirement.
        }
    }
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
    if (!lane.result.error.empty())  // a failed request is never silent (the API answers it with its error status)
        std::fprintf(stderr, "strix-request-error/v1 id=%llu stage=lane ids=%zu requeues=%u live=%zu error=%s\n",
                     static_cast<unsigned long long>(lane.result.id), lane.result.ids.size(), lane.failure_requeues,
                     static_cast<std::size_t>(live()), lane.result.error.c_str());
    if (lane.result.weight_route != nullptr) {
        std::fprintf(stderr, "strix-request-weights {\"id\":%llu,\"positions\":%llu,\"effective\":\"%s\",\"wall_ms\":%.3f}\n",
                     static_cast<unsigned long long>(lane.result.id),
                     static_cast<unsigned long long>(lane.result.weight_extent), lane.result.weight_route,
                     lane.result.done_ms - lane.result.submit_ms);
    }
    timeline(lane.result.cancelled ? "cancel" : "finish", lane, lane.result.ids.size(), lane.result.done_ms);
    // Optional receipts: without host memory for one the request is marked (CohortResult::receipt_incomplete) and its
    // lane still retires; its owner ends it with the failure reserved at admission.
    try {
        if (lane.sampler) lane.result.sampling_receipt = job_sampling_receipt(*lane.sampler);
    } catch (const std::bad_alloc&) {
        lane.result.receipt_incomplete = true;
    }
    if (resident_escape_) {
        const auto& esc = lane.resident_escape;
        std::fprintf(stderr, "strix-resident-escape/v1 request=%llu escapes=%u refusals=%u resident_tok_ms=%.4f "
                     "chain_tok_ms=%.4f\n", static_cast<unsigned long long>(lane.request.id), esc.escapes(),
                     esc.refusals(), esc.resident_rate(), esc.chain_rate());
    }
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        if (lanes_[i].get() != &lane) continue;
        try {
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
        } catch (const std::bad_alloc&) {
            lane.result.receipt_incomplete = true;  // see the sampling receipt above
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
            // The paged home keeps a certified decode end (ConversationLaneCache::retire); it never throws.
            if (paged_prefix_home_)
                paged_prefix_home_->retire(static_cast<std::uint32_t>(i), lane.request, committed, true);
            backend_.capture(static_cast<std::uint32_t>(i), committed);
        }
        } catch (const std::exception& ex) {
            if (config_.lane_home) config_.lane_home->forget_resident(static_cast<std::uint32_t>(i));
            std::cerr << "cohort decoder: prefix capture failed (" << ex.what() << "); lane retired without it\n";
        }
        complete_request(std::move(lane.result));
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

bool CohortDecoder::emit_ids(Lane& l, std::span<const std::uint32_t> emitted, std::size_t& before,
                             std::size_t& published) {
    l.pending = emitted.back();
    if (l.result.ids.empty()) l.result.first_ms = now_ms();
    before = l.result.ids.size();
    published = 0U;
    bool end = false;
    for (const auto id : emitted) {
        l.result.ids.push_back(id);
        if (l.result.ids.size() >= token_limit(l.request) ||
            std::find(l.request.stop.begin(), l.request.stop.end(), id) != l.request.stop.end()) {
            end = true;
            break;
        }
    }
    if (l.request.publish) {
        const auto ids = emitted.first(l.result.ids.size() - before);
        published = ids.size();
        if (!l.request.publish(ids)) {
            l.result.cancelled = true;
            end = true;
        }
    }
    if (config_.rolling_prefill && config_.rolling_prefill_cost && !end) l.last_emit_ms = now_ms();
    return end;
}

CohortDecoder::Lane* CohortDecoder::lagged_lane(const CohortGroup& group) const {
    if (group.lane >= lanes_.size()) return nullptr;
    Lane* lane = lanes_[group.lane].get();
    if (!lane || lane->order + 1U != group.generation || lane->result.cancelled) return nullptr;
    // A lane that ended in an earlier lagged round: its later windows are cancelled (keep 0).
    return std::ranges::find(lag_ended_, lane) == lag_ended_.end() ? lane : nullptr;
}

void CohortDecoder::fence_ownership() {
    while (lag_queued_ != 0U) finish_lagged_round();
}

static ForwardPromptRows scheduled_prompt_rows(const CohortConfig& config, const CohortBackend& backend) {
    return config.forward_prompts && !config.uniform_verify_windows ? backend.forward_prompt_rows() : ForwardPromptRows{};
}

static bool uses_phase_programs(const ForwardPromptRows& rows, const CohortConfig& config, const CohortBackend& backend) {
    return rows.phase_programs && rows.enabled() && config.lane_home == nullptr && !backend.live_decode_weight_routes();
}

std::uint32_t CohortDecoder::phase_prompt_limit() const {
    const auto rows = scheduled_prompt_rows(config_, backend_);
    // Advertise a bound only if there is at least one row for an arrival
    // even beside a full complement of incumbent lanes.
    if (lanes_.size() < 2 || !uses_phase_programs(rows, config_, backend_) ||
        paged_prefix_home_ != nullptr || backend_.may_restore_prefix() ||
        rows.co_forward_rows < lanes_.size() || (rows.members && rows.members < lanes_.size()) ||
        (config_.max_num_batched_tokens && config_.max_num_batched_tokens < lanes_.size())) return 0;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(rows.prompt_rows, backend_.max_positions()));
}

void CohortDecoder::flush_lagged_round(std::uint64_t external_queued) {
    if (lag_queued_ == 0U) return;
    const auto& r = lag_rounds_[lag_queue_[0]];
    const auto max_positions = backend_.max_positions();
    LagRoundView view;
    // Lone-lane speculation runs its own verify forwards: none may start while a round is unread.
    view.covered = backend_.lags_resident_greedy() && !config_.lane_speculation.enabled;
    view.membership_changes = !waiting_.empty() || external_queued != 0U;
    view.rollback = backend_.aborts_verify_lanes();
    view.plan_by_band = backend_.plans_by_context_band();
    std::size_t members = 0U;
    for (const auto& group : r.groups) {
        const Lane* l = lagged_lane(group);
        if (l == nullptr) continue;
        ++members;
        // A cancellation is read with the round before it, as on the synchronous path.
        if (l->request.cancelled && l->request.cancelled()) view.error = true;
        view.stop_tokens = view.stop_tokens || !l->request.stop.empty();
        // Committed view after the unread round: its rows are an upper bound of what it commits.
        const auto committed = l->result.ids.size() + group.rows;
        const auto limit = token_limit(l->request);
        const auto at = l->position + group.rows + 1U;
        const auto left = std::min<std::uint64_t>(limit > committed ? limit - committed : 0U,
                                                  max_positions > at ? max_positions - at : 0U);
        view.min_tokens_left = std::min(view.min_tokens_left, static_cast<unsigned>(std::min<std::uint64_t>(left, ~0U)));
        view.window_rows = std::max(view.window_rows, backend_.max_window(group.lane));
        view.plan_last_key = std::max(view.plan_last_key,
                                      static_cast<unsigned>(std::min<std::uint64_t>(l->position, ~0U)));
    }
    // A live lane outside the unread round (a prompt, a restored first id) changes the next round's membership.
    if (members != live()) view.membership_changes = true;
    const auto block = lag_gate_.decide(view);
    if (block == LagBlock::none) return;
    if (++lag_blocks_[static_cast<unsigned>(block)] == 1U)
        std::fprintf(stderr, "strix-spec-lagged-commit/v1 block=%s lanes=%zu read=flush\n", lag_block_name(block),
                     r.groups.size());
    fence_ownership();
}

void CohortDecoder::finish_lagged_round() {
    if (lag_queued_ == 0U) throw std::logic_error("lagged commit: no round in flight");
    auto& r = lag_rounds_[lag_queue_[0]];
    lag_queue_[0] = lag_queue_[1];
    --lag_queued_;
    const auto n = r.groups.size();
    std::vector<Lane*> members(n, nullptr);
    for (std::size_t k = 0; k < n; ++k) members[k] = lagged_lane(r.groups[k]);
    // Drops every unread round (this one and the queued one) and fails their live lanes; lanes that already ended in
    // an earlier lagged round finish with their ids.
    const auto fail = [&](const std::exception& ex) {
        std::vector<Lane*> live_members;
        const auto add = [&](const CohortGroup& group) {
            Lane* l = lagged_lane(group);
            if (l != nullptr && std::ranges::find(live_members, l) == live_members.end()) live_members.push_back(l);
        };
        for (const auto& group : r.groups) add(group);
        for (unsigned q = 0; q < lag_queued_; ++q)
            for (const auto& group : lag_rounds_[lag_queue_[q]].groups) add(group);
        lag_queued_ = 0U;
        lag_gate_.drop_unread();
        cleanup_keeping_contract_error([&] { backend_.discard_verify(); });
        fail_lanes(live_members, "verify", ex.what(), retryable_failure(ex));
        finish_lagged_ended();
    };
    try {
        backend_.collect_resident_greedy(r.ticket);
        (void)lag_gate_.consumed(r.ticket.waited);
        const auto anchors = backend_.resident_round_anchors(r.ticket);
        if (!anchors.empty() && anchors.size() != 2U * n)
            throw std::logic_error("cohort backend: one anchor pair per lagged group");
        // Device-resolved start: the placeholders of the round's rows are replaced by the inputs the device used.
        if (const auto inputs = backend_.resident_round_inputs(r.ticket); !inputs.empty()) {
            if (inputs.size() != r.tokens.size())
                throw std::logic_error("cohort backend: one resolved input per lagged row");
            std::size_t at = 0U;
            for (std::size_t k = 0; k < n; ++k) {
                const auto rows = inputs.subspan(at, r.groups[k].rows);
                if (members[k] != nullptr &&
                    (std::ranges::find(rows, kLagPlaceholderId) != rows.end() || rows[0] != members[k]->pending))
                    throw std::logic_error("lagged commit: a resolved input is a placeholder or misses the anchor");
                at += r.groups[k].rows;
            }
            std::ranges::copy(inputs, r.tokens.begin());
        }
        r.commit.assign(n, 0U);
        for (std::size_t k = 0; k < n; ++k) {
            if (r.usable[k] == 0U || r.usable[k] > r.groups[k].rows || r.keep[k] > r.usable[k])
                throw std::logic_error("cohort backend: invalid resident proposal prefix");
            Lane* l = members[k];
            // Ended since the round was enqueued: its window is cancelled (keep 0); the device may have dropped it.
            if (l == nullptr) continue;
            if (r.keep[k] == 0U) throw std::logic_error("cohort backend: invalid resident proposal prefix");
            // Device-positioned lag: the round started at the head's start + its device keep, which the host learned
            // when it committed the head (l->position already moved by that keep). The anchor must name it.
            if (!anchors.empty() && (anchors[2U * k] != l->position || anchors[2U * k + 1U] != l->pending))
                throw std::logic_error("lagged commit: the device anchor (" + std::to_string(anchors[2U * k]) + ", " +
                    std::to_string(anchors[2U * k + 1U]) + ") differs from the committed lane (" +
                    std::to_string(l->position) + ", " + std::to_string(l->pending) + ")");
            r.commit[k] = r.keep[k];
        }
        backend_.commit_or_abort(r.commit);
    } catch (const std::logic_error& ex) {
        // A broken contract (anchor mismatch, invalid prefix): no unread round stays queued behind it.
        fail(ex);
        throw;
    } catch (const std::exception& ex) {
        fail(ex);
        return;
    }
    ++decode_passes_;
    std::vector<Lane*> ended;
    std::size_t base = 0U;
    for (std::size_t k = 0; k < n; ++k) {
        const auto rows = r.groups[k].rows;
        Lane* l = members[k];
        const auto kept = r.commit[k];
        if (l != nullptr && kept != 0U) {
            const auto emitted = std::span<const std::uint32_t>(r.top).subspan(base, kept);
            l->last_draft_depth = r.usable[k] - 1U;
            l->result.steps += 1;
            l->result.drafted += r.usable[k] - 1U;
            l->result.accepted += kept - 1U;
            l->position += kept;
            std::size_t before = 0U, published = 0U;
            if (emit_ids(*l, emitted, before, published)) ended.push_back(l);
        }
        rows_ += rows;
        base += rows;
    }
    // A lane that ended here and is a member of a queued round in flight is not released (retired, captured) while
    // the device still writes that round: it is held in lag_ended_ (its window there is cancelled, keep 0), the queued
    // rounds are read, and it is finished after them.
    bool held = false;
    for (Lane* l : ended) {
        bool queued = false;
        for (unsigned q = 0; q < lag_queued_ && !queued; ++q)
            queued = std::ranges::any_of(lag_rounds_[lag_queue_[q]].groups,
                                         [&](const CohortGroup& group) { return lagged_lane(group) == l; });
        if (queued) {
            lag_ended_.push_back(l);
            held = true;
        } else {
            finish(*l);
        }
    }
    if (held)
        while (lag_queued_ != 0U) finish_lagged_round();
    if (lag_queued_ == 0U) finish_lagged_ended();
}

void CohortDecoder::finish_lagged_ended() {
    auto held = std::move(lag_ended_);
    lag_ended_.clear();
    for (Lane* l : held) finish(*l);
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

void CohortDecoder::step(std::uint64_t external_queued, CohortHostStep* timing) {
    const CohortHostTimingScope timing_scope(timing);
    if (timing) timing->step_start = CohortHostStep::now();
    using Clock = std::chrono::steady_clock;
    flush_lagged_round(external_queued);  // STRIX_SPEC_LAGGED_COMMIT: no round in flight unless a lagging backend ran one
    (void)release_idle_lanes();  // between forwards: no lane of this step has been admitted or run yet
    // Lazy lanes: install a finished background backfill and start the next wave under load (allocation off the
    // owner thread, so a wider burst does not allocate its lanes inside itself). Never during startup pricing.
    if (!step_scratch_->startup_trial && backend_.lazy_resident_lanes())
        backend_.backfill_lanes(static_cast<std::uint32_t>(live()));
    const bool receipt_on = cycle_receipt_enabled();
    const bool spec_receipt_on = spec::round_receipt_enabled();
    auto* const startup_trial = step_scratch_->startup_trial;
    // The busy window closes on the step that leaves the decoder idle: one "serve run" line per burst.
    const auto close_run = [this, receipt_on]() noexcept {
        if (!receipt_on || !idle()) return;
        const auto end = Clock::now();
        cycle_log_.flush();
        if (!run_window_.open()) return;
        try {
            auto run = run_window_.close(std::chrono::duration_cast<std::chrono::nanoseconds>(
                end.time_since_epoch()).count());
            run.steady_basis = "step_wall";
            const auto identity = "tail_rounds=" + std::to_string(tail_rounds_) +
                " tail_trimmed=" + std::to_string(tail_trimmed_) + " digest_bound=0";
            tail_rounds_ = tail_trimmed_ = 0U;
            std::fprintf(stderr, "%s\n", format_run_receipt(run, identity).c_str());
            // The backend's per-window counters (e.g. the round chain), printed while the process is alive: a
            // server stopped by a signal never reaches its destructors' closing receipts.
            if (const auto extra = backend_.run_window_receipt(); !extra.empty())
                std::fprintf(stderr, "%s\n", extra.c_str());
        } catch (...) {
        }
    };
    struct RunCloser {
        const decltype(close_run)& close;
        ~RunCloser() { close(); }
    } const run_closer{close_run};
    const auto clock_stamp = [&] {
        if (fake_clock_ms_ > 0.0)
            return Clock::time_point(std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double, std::milli>(fake_now_)));
        return Clock::now();
    };
    const auto stamp = [&, timed = receipt_on || spec_receipt_on || config_.trace_steps || startup_trial != nullptr] {
        return timed ? clock_stamp() : Clock::time_point{};
    };
    const auto millis = [](auto duration) { return std::chrono::duration<double, std::milli>(duration).count(); };
    const auto admission_begin = stamp();
    const auto blocked_before = admission_blocked_;
    // Both standalone and mixed prefills publish after the step's transaction.
    // A follower admitted here can use the producer's pages in this same step.
    if (paged_prefix_home_) {
        for (std::size_t i = 0; i < lanes_.size(); ++i) {
            auto* lane = lanes_[i].get();
            if (!lane || lane->windowed || lane->position != lane->prompt_read || lane->prompt_read <= lane->prompt_start ||
                lane->prefix_checked_at == lane->prompt_read) continue;
            lane->prefix_checked_at = lane->prompt_read;
            paged_prefix_home_->prefill_checkpoint(static_cast<std::uint32_t>(i), lane->request,
                std::span(lane->request.prompt).first(static_cast<std::size_t>(lane->prompt_read)));
        }
    }
    // Publish deterministic work and acceptance only at an idle boundary.
    if (live() == 0 && backend_.round_costs_) backend_.round_costs_->publish();
    admit();
    const auto admission_ms = millis(stamp() - admission_begin);
    if (timing) timing->admission_end = CohortHostStep::now();
    for (auto& lane : lanes_) {
        if (lane && lane->request.cancelled && lane->request.cancelled()) {
            lane->result.cancelled = true;
            finish(*lane);
        }
    }
    if (live() == 0) {
        step_scratch_->held_prefill_rows = 0U;
        return;
    }
    // The shared KV home's prompt boundary (CohortLaneHome::prompt_read): every prompt row read, no decode row committed
    // (position == prompt_read), once per request and only when rows beyond the restored ones were read. Asked right
    // after a prompt pass and, for prompts that rode a decode forward, at the next step's start (after its commit).
    const auto home_boundary = [&](std::size_t index, bool fresh_scores = false) {
        auto* home = config_.lane_home ? config_.lane_home : paged_prefix_home_.get();
        if (!home) return;
        Lane* l = lanes_[index].get();
        if (l == nullptr || l->home_read || l->prompt_left() != 0 || l->position != l->prompt_read) return;
        l->home_read = true;
        if (l->prompt_read == l->prompt_start) return;
        const auto slot = static_cast<std::uint32_t>(index);
        const auto committed = std::span(l->request.prompt).first(static_cast<std::size_t>(l->prompt_read));
        // Deferred/mixed boundaries have no live score guarantee. Read the
        // immediate prefill row before any state capture can recycle scratch.
        if (fresh_scores && l->leaf_key && l->request.retain &&
            (!l->request.cancelled || !l->request.cancelled())) {
            const auto plan = backend_.prompt_leaf_plan();
            if (plan.generation == l->leaf_key->generation && plan.vocabulary == l->leaf_key->vocabulary) {
                try {
                    const auto top = backend_.prefill_top(slot);
                    const auto scores = backend_.read_final_logits(slot);
                    if (auto leaf = session::PromptLeaf::seal(*l->leaf_key, committed, scores);
                        leaf && select_greedy_row(plan.vocabulary, leaf->logits) == top) {
                        home->prompt_leaf(slot, l->request, committed, std::move(leaf));
                        return;
                    }
                } catch (const std::bad_alloc&) {
                    // Optional retention must not reduce working capacity.
                }
            }
        }
        home->prompt_read(slot, l->request, committed);
    };
    for (std::size_t i = 0; i < lanes_.size(); ++i) home_boundary(i);
    // CohortConfig::burst_prefix_rows: a lane at its shared boundary (every row before it read, none after) hands the
    // home a checkpoint there; a lane past it, riding, or done with its prompt hands nothing (the waiting requests are
    // then admitted and look up whatever the home holds).
    const auto share_boundary = [&](std::size_t index) {
        Lane* l = lanes_[index].get();
        if (l == nullptr || l->share_at == 0U || l->share_done) return;
        if (l->prompt_read < l->share_at && !l->riding && l->prompt_left() != 0) return;
        const auto captured_at = l->share_at;
        const bool was_aligned = l->share_aligned;
        if (l->prompt_read == captured_at && l->position == l->prompt_read && config_.lane_home != nullptr) {
            config_.lane_home->prompt_read(
                static_cast<std::uint32_t>(index), l->request,
                std::span<const std::uint32_t>(l->request.prompt.data(), static_cast<std::size_t>(captured_at)));
            if (!was_aligned) ++burst_prefix_checkpoints_;
        }
        if (!l->riding && l->prompt_left() != 0) l->advance_share_mark();
        else {
            l->share_next_count = 0U;
            l->share_done = true;
        }
    };
    for (std::size_t i = 0; i < lanes_.size(); ++i) share_boundary(i);
    auto& round = *step_scratch_;
    ++steps_;
    if (timing) timing->step = steps_;
    const double step_start_ms = config_.trace_steps ? now_ms() : 0.0;

    CycleReceipt receipt;
    receipt.admitted = live();
    std::uint32_t prefill_emitted = 0;
    // Appends a lane's emitted ids through max_tokens / stop and publishes them; true = the request ends here.
    const auto deliver = [&](Lane& l, std::span<const std::uint32_t> emitted,
                             std::optional<std::uint32_t> decode_slot = std::nullopt) {
        std::size_t before = 0U, published = 0U;
        const bool end = emit_ids(l, emitted, before, published);
        if (receipt_on) {
            const auto ids = std::span<const std::uint32_t>(l.result.ids).subspan(before);
            receipt.emitted += static_cast<std::uint32_t>(ids.size());
            if (decode_slot)
                receipt.record_slot(*decode_slot, l.position, ids, l.sampler ? l.sampler->rng_digest() : std::nullopt);
        }
        if (timing && l.request.publish) {
            timing->published += published;
            ++timing->output_calls;
        }
        return end;
    };
    // A whole-prompt lane whose prefill just ended: its first id comes from the prefill's last row (the selection
    // policy, the sampler on its final logits, or its greedy id). The id is not committed: it is the lane's pending row.
    auto& first_done = round.done;
    first_done.clear();
    // known / known_logits: the first id and final logits a phase-program step kept (CohortBackend::phase_reply).
    const auto emit_first = [&](std::uint32_t index, std::optional<std::uint32_t> known = std::nullopt,
                                std::span<const float> known_logits = {}) {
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
                    id = selection->select(known_logits.empty() ? backend_.read_final_logits(index) : known_logits);
                    selection_receipt = selection->seal();
                } else {
                    const std::uint32_t top[1] = {known ? *known : backend_.prefill_top(index)};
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
            id = l.replay ? l.sampler->decide(l.replay->logits, l.position, nullptr).token
                          : sample_lane(backend_, index, *l.sampler, l.position);
        } else {
            id = known ? *known : backend_.prefill_top(index);  // a window route's first id is its last row's pick
        }
        const std::uint32_t one[1] = {id};
        if (receipt_on) ++prefill_emitted;
        if (deliver(l, std::span<const std::uint32_t>(one))) first_done.emplace_back(&l, std::string());
    };
    // Whole prompts restored at admission: no prefill runs, the first id is due now (before the plan, so a lane that
    // ends on its first id never reaches the decode round).
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        if (!lanes_[i] || !lanes_[i]->first_due) continue;
        auto& lane = *lanes_[i];
        lane.first_due = false;
        if (lane.replay) {
            emit_first(static_cast<std::uint32_t>(i),
                       select_greedy_row(lane.replay->key.vocabulary, lane.replay->logits), lane.replay->logits);
            lane.replay.reset();
        } else {
            emit_first(static_cast<std::uint32_t>(i));
        }
    }
    for (auto& [l, error] : first_done) finish(*l, std::move(error));
    first_done.clear();

    // 0. Prompts inside the decode forward (CohortConfig::forward_prompts): while a lane decodes, a fresh prompt within
    // the backend's ForwardPromptRows rides in the decode round's forward; once riding, it rides to its end (its cuts
    // stay within the backend's limits). Riding lanes take no part in the prompt service below.
    const bool rolling = config_.rolling_prefill;
    const auto prefill_rows_at_service = prefill_rows_;  // prefill drain: the rows this step's prompt service adds
    const bool grouping = config_.prompt_group.groups();
    const auto offered_capacity = grouping ? backend_.prompt_group_capacity()
        .for_schedule(config_.prompt_group_one_pass, config_.burst_admission || rolling,
                      config_.prompt_group.requested_grouping(), config_.prompt_group.max_rows) : PrefillGroupCapacity{};
    const auto capacity = rolling ? offered_capacity.single_pass() : offered_capacity;
    const auto arena_rows = rolling_arena_rows(capacity, config_.prompt_group);
    const bool burst_window = rolling ? arena_rows != 0U : grouping && capacity.burst_rows != 0U && capacity.members >= 2U;
    const bool group_before_ride = burst_window && config_.burst_admission &&
        std::none_of(lanes_.begin(), lanes_.end(), [](const auto& lane) {
            return lane && lane->prompt_left() == 0 && lane->decoded;
        });
    const bool cold_burst = group_before_ride && capacity.burst_requires_admission;
    if (!cold_burst || rolling) round.grouped_burst_through.reset();
    const ForwardPromptRows fwd = scheduled_prompt_rows(config_, backend_);
    const auto step_token_cap = config_.max_num_batched_tokens == 0U
        ? std::numeric_limits<std::uint32_t>::max() : config_.max_num_batched_tokens;
    const bool token_limited = config_.max_num_batched_tokens != 0U;
    const auto held_rows = std::exchange(round.held_prefill_rows, 0U);
    const auto iteration_room = step_token_cap - std::min(step_token_cap, held_rows);
    const auto mixed_budget = std::min(fwd.co_forward_rows, iteration_room);
    const bool phase_programs = uses_phase_programs(fwd, config_, backend_);
    const bool chunked_capable = fwd.enabled() && mixed_budget != 0U;
    const auto active_lanes = chunked_capable ? live() : 0U;
    const auto mixed_prompt_eligible = [&](const Lane& lane) {
        if (lane.request.embeds) return false;
        // A phase-program piece is a solo prefill call: a lane whose last prompt token is its first decode row
        // (no prefill_emits_first) rides as well, its first id coming from the decode program as solo.
        if (phase_programs && ((!lane.whole && backend_.prefill_emits_first()) || lane.sampler || lane.pass_selects ||
                               lane.prompt_start != 0U))
            return false;
        return (phase_programs || !mixed_prompt_admission_ || lane.riding || lane.prompt_read == lane.prompt_start) &&
            !lane.needs_prefix_checkpoint() && lane.prompt_left() <= fwd.prompt_rows &&
            backend_.co_forward_prompt_eligible({lane.request.prompt.size(), lane.result.weight_extent, false,
                                                 active_lanes});
    };
    const bool finishing_mixed_prompt = config_.unified_token_budget && active_lanes == 1U &&
        std::ranges::any_of(lanes_, [](const auto& lane) { return lane && lane->riding && lane->prompt_left() != 0U; });
    bool chunked_step = chunked_capable && (active_lanes > 1U || finishing_mixed_prompt) &&
        !backend_.live_decode_weight_routes() && (phase_programs || config_.prompt_gap_ms == 0.0) &&
        config_.lane_home == nullptr;
    if (phase_programs && std::ranges::none_of(lanes_, [](const auto& lane) {
            return lane && lane->prompt_left() == 0U;
        })) chunked_step = false;
    bool mixed_full = false;
    if (chunked_step && (mixed_prompt_admission_ || phase_programs)) {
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
            if (!phase_programs && lane && lane->riding && lane->prompt_left() != 0U && mixed_prompt_eligible(*lane))
                ride[i] = 1U;
        }
    }
    bool any_ride = false;
    if (fwd.enabled() && !chunked_capable && !fwd.phase_programs) {
        const bool decoder_live = std::any_of(lanes_.begin(), lanes_.end(), [](const auto& l) { return l && l->prompt_left() == 0; });
        for (std::size_t i = 0; i < lanes_.size(); ++i) {
            const auto& l = lanes_[i];
            if (!l || l->prompt_left() == 0) continue;
            const auto rows = l->prompt_left();
            const bool fresh = !l->request.embeds && l->prompt_read == l->prompt_start && rows <= fwd.prompt_rows && !l->needs_prefix_checkpoint();
            const bool group_candidate = group_before_ride && fresh && l->prompt_start == 0 &&
                rows <= (rolling ? arena_rows : capacity.burst_rows) &&
                rows <= capacity.member_rows && rows < config_.prompt_group.short_rows;
            ride[i] = l->riding || (decoder_live && fresh && !group_candidate) ? 1 : 0;
            any_ride = any_ride || ride[i] != 0;
        }
    }

    // Prompt windows: the route is chosen once, at the lane's first step, from the request alone (its length, greedy
    // output, cold whole prompt), never from the live width. Window lanes take no part in the prompt service below.
    bool windows_waiting = false;
    if (prompt_windows_.enabled()) {
        for (std::size_t i = 0; i < lanes_.size(); ++i) {
            if (!lanes_[i]) continue;
            Lane& l = *lanes_[i];
            if (!l.window_decided) {
                l.window_decided = true;
                l.windowed = l.whole && !l.sampler && !l.request.selection && !l.pass_selects && !l.riding &&
                    l.prompt_start == 0U && l.prompt_read == 0U && !l.needs_prefix_checkpoint() &&
                    prompt_windows_.routes(l.request.prompt.size()) &&
                    backend_.max_window(static_cast<std::uint32_t>(i)) >= prompt_windows_.window_rows;
            }
            if (l.windowed && l.prompt_left() != 0U) {
                ride[i] = 1;
                windows_waiting = true;
            }
        }
    }

    // 1. Prompt service: decode first, one bounded slice of the chosen prompt (short-first with aging, prompt debt).
    const std::uint32_t full_slice = std::max(config_.prompt_slice, 1U);
    const auto phase_piece = [&](Lane& lane) {
        const auto target = config_.prompt_slice_decoding == 0U ? full_slice : config_.prompt_slice_decoding;
        bool over = false;
        return piece_rows(lane, std::min({target, fwd.piece(lane.prompt_read == 0U), step_token_cap}),
                          full_slice, false, false, over, true);
    };
    const bool wide_seeding = startup_trial && round.wide_verify.rows != 0U &&
        std::ranges::any_of(lanes_, [](const auto& lane) { return lane && lane->prompt_left() != 0U; });
    auto& step_lanes = round.step_lanes;
    step_lanes.clear();
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        const auto& l = lanes_[i];
        if (!l || ride[i] != 0 || (wide_seeding && l->prompt_left() == 0U)) continue;
        StepLane s;
        s.lane = static_cast<std::uint32_t>(i);
        s.prompt = l->prompt_left() > 0;
        s.prompt_remaining = l->prompt_left();
        s.order = l->order;
        s.overtakes = l->overtakes;
        if (s.prompt && chunked_step) {
            s.max_prompt_rows = fwd.piece(l->prompt_read == 0U);
            s.eligible = (!mixed_prompt_admission_ && !phase_programs) || mixed_prompt_eligible(*l);
            if (phase_programs && s.eligible) {
                const auto rows = phase_piece(*l);
                s.eligible = s.max_prompt_rows != 0U;
                s.fixed_prompt_rows = static_cast<std::uint32_t>(rows);
                s.prompt_chunk_remaining = l->chunk_end - l->prompt_read;
                s.prompt_cut = backend_.prompt_piece_rule();
            }
        }
        step_lanes.push_back(s);
    }
    if (config_.decode_lanes_per_step != 0U) {
        const auto first = std::ranges::lower_bound(step_lanes, round.next_decode_lane, {}, &StepLane::lane);
        std::rotate(step_lanes.begin(), first, step_lanes.end());
    }
    // Whole-prompt burst admission: while burst_admission is on and every ready lane still holds only its prefill's
    // first id (no decode pass ran yet), co-arrived prompts waiting to join — including >burst_rows / >piece_rows
    // prompts — prefill with the full slice before the first decode round starts.
    const bool whole_burst_admission = !rolling && config_.burst_admission && !chunked_step &&
        config_.prompt_share == 0.0 && config_.prompt_gap_ms == 0.0 &&
        std::ranges::any_of(step_lanes, [](const StepLane& s) { return !s.prompt; }) &&
        std::ranges::all_of(step_lanes, [&](const StepLane& s) {
            return s.prompt || !lanes_[s.lane]->decoded;
        }) &&
        std::ranges::any_of(step_lanes, [&](const StepLane& s) {
            return s.prompt && (!cold_burst || !round.grouped_burst_through ||
                                lanes_[s.lane]->order <= *round.grouped_burst_through);
        });
    // Regime: with a decoding lane the prompt grant is the decoding slice (prompt_slice_decoding), else the full slice.
    const bool bounded_regime = config_.prompt_slice_decoding != 0U && !whole_burst_admission &&
        std::any_of(step_lanes.begin(), step_lanes.end(), [](const StepLane& s) { return !s.prompt; });
    std::uint32_t busy = config_.prompt_slice_decoding;
    const bool gap_bounded = bounded_regime && config_.prompt_gap_ms > 0.0;
    const auto* frozen = rolling && config_.rolling_prefill_cost ? &*config_.rolling_prefill_cost : nullptr;
    double gap_target = 0.0;
    double elapsed_since_emit = 0.0;
    double decode_price = 0.0;
    if (frozen && std::ranges::any_of(step_lanes, &StepLane::prompt)) {
        std::size_t decoders = 0U;
        double oldest_emit = std::numeric_limits<double>::infinity();
        const auto boundary = config_.visible_prefill ? now_ms() : 0.0;
        for (const auto& entry : step_lanes) {
            if (entry.prompt) continue;
            ++decoders;
            const auto last = lanes_[entry.lane]->last_emit_ms;
            if (last < 0.0) continue;
            const auto& lane = *lanes_[entry.lane];
            if (config_.visible_prefill && lane.request.visible_age_ms) {
                const double age = StepPlanner::publication_age(boundary - last, boundary - lane.result.first_ms,
                                                                lane.request.visible_age_ms());
                oldest_emit = std::min(oldest_emit, boundary - age);
            } else oldest_emit = std::min(oldest_emit, last);
        }
        decode_price = frozen->decode_ms(decoders);
        if (config_.visible_prefill) decode_price = std::max(decode_price, last_decode_ms_);
        if (std::isfinite(oldest_emit)) {
            elapsed_since_emit = (config_.visible_prefill ? boundary : now_ms()) - oldest_emit;
            // The target stays fixed across arrivals. Reserve the cost of the
            // round planned at this boundary.
            gap_target = gap_bounded ? config_.prompt_gap_ms : rolling_prefill_gap_ms_;
        } else if (gap_bounded) {
            // A split-prefill lane still needs its first output. Keep explicit
            // gap pricing while waiting for its first publication timestamp.
            gap_target = config_.prompt_gap_ms;
        }
    }
    const double prefill_ms_left = gap_target > 0.0 ? gap_target - elapsed_since_emit - decode_price
                                                   : std::numeric_limits<double>::infinity();
    // the rows one pass may hold under the target, unfloored: grouped company never takes a pass past it; a floored
    // grant above it is an overshoot, as is any dispatched pass priced above the target. Before a row cost is learned
    // the price of a pass is bounded below by its fixed cost and the last decode round (row cost 0): when that bound
    // alone exceeds the target no company joins and the head pass is recorded as an overshoot.
    const double row_ms_bound = last_row_ms_ > 0.0 ? last_row_ms_ : 0.0;
    std::uint64_t gap_room = std::numeric_limits<std::uint64_t>::max();
    if (gap_target > 0.0) {
        const auto cost = frozen->prefill;
        gap_room = cost.ms(0U) > prefill_ms_left ? 0U : cost.ms(full_slice) <= prefill_ms_left ? full_slice
            : gap_bounded_rows(prefill_ms_left, cost.a_ms, cost.b_ms, 0.0, 0U, full_slice);
        if (gap_bounded) busy = static_cast<std::uint32_t>(std::max<std::uint64_t>(busy, gap_room));
    } else if (gap_bounded) {
        busy = static_cast<std::uint32_t>(gap_bounded_rows(config_.prompt_gap_ms, config_.prompt_pass_fixed_ms,
                                                           last_row_ms_, last_decode_ms_, busy, full_slice));
        if (row_ms_bound > 0.0)
            gap_room = gap_bounded_rows(config_.prompt_gap_ms, config_.prompt_pass_fixed_ms, row_ms_bound,
                                        last_decode_ms_, 0U, full_slice);
        else if (gap_pass_ms(config_.prompt_pass_fixed_ms, 0.0, last_decode_ms_, 0U) > config_.prompt_gap_ms)
            gap_room = 0U;
    }
    const auto account_gap = [&](std::uint64_t rows, bool over, std::size_t members = 1U) {
        if (!gap_bounded && gap_target == 0.0) return;
        const double target = gap_target > 0.0 ? gap_target : config_.prompt_gap_ms;
        const double predicted = gap_target > 0.0 ? frozen->prefill.ms(rows, members) + decode_price + elapsed_since_emit
            : gap_pass_ms(config_.prompt_pass_fixed_ms, row_ms_bound, last_decode_ms_, rows);
        if ((over && gap_target == 0.0) || predicted > target) {
            ++gap_overshoots_;
            gap_overshoot_ms_ = std::max(gap_overshoot_ms_, predicted - target);
        }
    };
    const std::uint32_t units[1] = {bounded_regime ? busy : full_slice};
    StepLimits limits;
    limits.co_forward = chunked_step;
    limits.rows_per_forward = mixed_budget;
    limits.decode_lane_limit = config_.decode_lanes_per_step;
    // Keep progress under sustained draft demand. The first grant is provisional:
    // only one prompt row is reserved before buying drafts. The forward's actual
    // prompt chunks are selected after the verify widths are known.
    bool fill_after_verify = !phase_programs && config_.unified_token_budget && chunked_step &&
        (fwd.decode_windows || fwd.unified_verify_rows != 0U) &&
        std::ranges::any_of(step_lanes, [](const StepLane& lane) { return !lane.prompt; });
    limits.adaptive_prefill = !phase_programs && config_.adaptive_prefill;
    if (mixed_prompt_admission_ || phase_programs) limits.members_per_forward = fwd.members != 0U ? fwd.members : active_lanes;
    limits.prompt_row_budget = fill_after_verify ? 1U : fwd.rows;
    if (phase_programs && chunked_step && (gap_bounded || gap_target > 0.0)) {
        // Pricing can defer a piece. The separate route in this case uses the
        // same piece boundary and the existing indivisible-pass accounting.
        // Without a priced prefill curve, let the ordinary path measure a
        // piece. Once priced, allow at most one prompt pass against the gap.
        const bool priced = gap_target > 0.0 || row_ms_bound > 0.0;
        for (auto& entry : step_lanes)
            if (entry.prompt && (!priced || gap_room == 0U)) entry.eligible = false;
        limits.members_per_forward = std::min(limits.members_per_forward, static_cast<std::uint32_t>(
            1 + std::ranges::count_if(step_lanes, [](const StepLane& entry) { return !entry.prompt; })));
        if (gap_room != 0U) limits.prompt_row_budget = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(limits.prompt_row_budget, gap_room));
    }
    if (!chunked_step) limits.prompt_units = units;
    limits.prompt_share = rolling && !gap_bounded ? 0.0 : config_.prompt_share;
    limits.short_first_rows = config_.short_first_rows;
    limits.prompt_order = config_.prompt_order;
    auto& plan = round.plan;
    planner_.plan(step_lanes, limits, plan);
    if ((mixed_prompt_admission_ || phase_programs) && chunked_step && plan.prompt.empty() &&
        std::ranges::any_of(step_lanes, &StepLane::prompt)) {
        // Aged or exclusively separate prompts get a normal prefill unit.
        // Leave already-started mixed prompts on their established route.
        chunked_step = fill_after_verify = limits.co_forward = false;
        limits.prompt_units = units;
        std::erase_if(step_lanes, [&](const StepLane& entry) {
            if (phase_programs || !entry.prompt || !entry.eligible || !lanes_[entry.lane]->riding) return false;
            ride[entry.lane] = 1U;  // also excludes the lane from a standalone prefill group
            return true;
        });
        for (auto& entry : step_lanes) {
            entry.eligible = true;
            entry.max_prompt_rows = entry.fixed_prompt_rows = 0U;
        }
        planner_.plan(step_lanes, limits, plan);
    }
    // If an indivisible prefill used the anchors' budget, serve the decoders
    // before scheduling another separate prefill. A mixed forward can pay it too.
    const bool decode_due = std::exchange(round.decode_due_after_prefill, false) && !chunked_step &&
        !plan.decode_lanes.empty();
    if (decode_due) plan.prompt.clear();
    const bool lane_decoding = !plan.decode_lanes.empty();
    if (!lane_decoding) round.grouped_burst_through.reset();
    const bool burst_follow = lane_decoding && std::ranges::all_of(step_lanes, [&](const StepLane& entry) {
        return entry.prompt || !lanes_[entry.lane]->decoded;
    });
    const bool cold_burst_follow = !rolling && cold_burst && burst_follow;
    const auto in_burst = [&](const Lane& lane) {
        return !cold_burst_follow || !round.grouped_burst_through || lane.order <= *round.grouped_burst_through;
    };
    bool injected = false;
    if (!rolling && !chunked_step && !decode_due && burst_follow && (cold_burst_follow || plan.prompt.empty()) &&
        (capacity.passes > 1U || (burst_window && config_.burst_admission) || whole_burst_admission)) {
        // The cold row window keeps admission order independently of decode
        // debt. Only lanes admitted when its first group ran may extend it.
        std::optional<std::uint32_t> oldest;
        for (const auto& entry : step_lanes) {
            const auto& lane = *lanes_[entry.lane];
            if (entry.prompt && in_burst(lane) && lane.prompt_start == 0U && lane.prompt_read == 0U &&
                (!oldest || lane.order < lanes_[*oldest]->order))
                oldest = entry.lane;
        }
        if (!oldest && whole_burst_admission) {
            for (const auto& entry : step_lanes) {
                const auto& lane = *lanes_[entry.lane];
                if (entry.prompt && in_burst(lane) && (!oldest || lane.order < lanes_[*oldest]->order))
                    oldest = entry.lane;
            }
        }
        if (cold_burst_follow) {
            plan.prompt.clear();
            plan.overtaken.clear();
        }
        if (oldest) {
            plan.prompt.push_back({*oldest, 0U});
            injected = true;
        }
    }
    if (!rolling && !fill_after_verify && !decode_due) {
        const auto by = youngest_grant(lanes_, plan.prompt, [](const auto& grant) { return grant.lane; });
        for (const auto l : plan.overtaken) charge_lane_overtake(*lanes_[l], config_.overtake_unit, by);
    }
    auto& riders = round.riders;
    auto& rider_run = round.rider_run;
    riders.clear();
    rider_run.clear();
    std::uint32_t rider_rows = 0;
    const auto add_rider = [&](std::uint32_t slot, std::uint32_t count) {
        Lane& l = *lanes_[slot];
        riders.push_back({slot, std::span(l.request.prompt).subspan(static_cast<std::size_t>(l.prompt_read), count),
                          l.prompt_read == 0U, l.result.weight_extent, count == l.prompt_left(),
                          l.request.prompt.size(), l.request.selection && l.request.selection_reads_logits});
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
    const auto anchor_rows = static_cast<std::uint32_t>(plan.decode_lanes.size());
    const auto prompt_room = token_limited && (rolling || !cold_burst || chunked_step)
        ? iteration_room - std::min(iteration_room, anchor_rows) : iteration_room;
    std::uint64_t waiting_prompt_rows = 0U;
    if (rolling || config_.trace_steps)
        for (const auto& entry : step_lanes) waiting_prompt_rows += entry.prompt_remaining;
    const bool rolling_cold = frozen && cold_burst && config_.prompt_gap_ms == 0.0 && !lane_decoding;
    const bool can_widen = rolling && burst_window && !gap_bounded &&
        (!lane_decoding || (frozen && arena_rows > units[0]));
    bool rolling_wide = false;
    std::uint64_t head_eligible_rows = 0U;
    const char* prefill_reason = decode_due ? "decode-due" : "no-prompt";
    auto& group = round.group;
    auto& members = round.members;
    group.clear();
    members.clear();
    bool burst_tail = false;
    bool burst_pass = false;  // this step's group is a one-pass burst (CohortConfig::burst_one_pass)
    bool packed_chunks = false;
    if (config_.pack_prompt_chunks && !lane_decoding && !plan.prompt.empty() && !windows_waiting &&
        config_.lane_home == nullptr && !backend_.live_decode_weight_routes() && !startup_trial) {
        const auto physical = capacity.single_pass();
        const auto policy = config_.prompt_group.widened_for_burst(physical);
        auto room = std::min<std::uint64_t>({physical.rows, policy.max_rows, prompt_room});
        const auto slots = std::min(physical.members, std::uint64_t{policy.max_members});
        const auto offer = [&](std::uint32_t slot) {
            Lane& l = *lanes_[slot];
            if (!l.whole || l.sampler || l.request.selection || l.pass_selects || l.prompt_start != 0U ||
                l.needs_prefix_checkpoint()) return false;
            // Pick the same next piece as standalone prefill; room decides admission, never its boundary.
            const bool fixed = phase_programs && mixed_prompt_eligible(l);
            if (!fixed && (l.riding || l.prompt_read < l.region_end)) return false;
            const auto rows = fixed ? phase_piece(l)
                : prompt_slice_rows(full_slice, full_slice, l.prompt_left(), backend_.prompt_tail_rows());
            if (rows == 0U || rows > room || rows > physical.member_rows ||
                (policy.explicit_short_rows && rows >= policy.short_rows) ||
                (!fixed && backend_.prompt_call_chunk(rows) != rows)) return false;
            members.push_back({slot, std::span(l.request.prompt).subspan(static_cast<std::size_t>(l.prompt_read),
                                                                       static_cast<std::size_t>(rows)),
                               l.prompt_read == 0U, l.result.weight_extent, rows == l.prompt_left(),
                               l.request.prompt.size()});
            members.back().cancelled = &l.request.cancelled;
            room -= rows;
            return true;
        };
        const auto head = plan.prompt.front().lane;
        if (slots >= 2U && offer(head)) {
            auto& others = round.others;
            others.clear();
            for (const auto& entry : step_lanes)
                if (entry.prompt && entry.lane != head && in_burst(*lanes_[entry.lane])) others.push_back(entry.lane);
            std::ranges::sort(others, {}, [&](std::uint32_t slot) { return lanes_[slot]->order; });
            for (const auto slot : others)
                if (members.size() >= slots || !offer(slot)) break;
            if (members.size() > 1U) {
                const auto count = backend_.packable_prompt_prefix(members);
                if (count > members.size()) throw std::logic_error("cohort decoder: invalid packed prompt prefix");
                if (count >= 2U) {
                    members.resize(count);
                    for (const auto& member : members) group.push_back(member.lane);
                    packed_chunks = true;
                }
            }
        }
        if (!packed_chunks) members.clear();
    }
    if (!packed_chunks && !plan.prompt.empty() && grouping) {
        const std::uint32_t head = plan.prompt.front().lane;
        Lane& h = *lanes_[head];
        const auto whole_piece = [&](Lane& lane) {
            return !phase_programs || !mixed_prompt_eligible(lane) || phase_piece(lane) == lane.prompt_left();
        };
        // Groups beside decoding lanes (CohortConfig::decoding_group_rows): the burst's passes and members while
        // lanes decode, bounded by the program's row budget; unpriced steps only (no gap target).
        const bool decoding_group = config_.decoding_group_rows != 0U && lane_decoding && !burst_follow && !rolling &&
            !gap_bounded && gap_target == 0.0 && !startup_trial;
        const bool prefill_burst = !lane_decoding || burst_follow || decoding_group;
        const bool wide = !rolling && capacity.passes > 1U && prefill_burst;
        const auto short_rows = config_.visible_prefill && lane_decoding && gap_target > 0.0
            ? StepPlanner::short_pass_rows(prompt_room, capacity.rows, prefill_ms_left,
                frozen->prefill.a_ms, frozen->prefill.b_ms, frozen->prefill.member_ms) : 0U;
        const auto group_window = short_rows ? short_rows : rolling ? (can_widen ? arena_rows : 0U)
            : burst_window && (!lane_decoding || (burst_follow && config_.burst_admission)) ? capacity.burst_rows : 0U;
        const auto unit = plan.prompt.front().rows ? plan.prompt.front().rows : units[0];
        const std::uint64_t head_rows = group_window != 0U ? group_window : burst_follow && wide ? full_slice : unit;
        // Beyond the one-pass window the legacy executor may offer several
        // physical passes. Beside decode the ordinary group uses one slice; a decoding group
        // (decoding_group_rows) takes the passes like a burst. A failed group fails all its members, as a
        // multi-pass cold burst does (only the one-pass burst narrows and retries).
        const std::uint64_t passes = wide ? capacity.passes : 1U;
        const std::uint64_t wanted = group_window != 0U ? group_window : burst_follow && wide
            ? std::uint64_t{full_slice} * passes : decoding_group
            ? capacity.decoding_group_rows(units[0], config_.decoding_group_rows)
            : std::min<std::uint64_t>(units[0] * passes, gap_room);
        const auto want = token_limited ? std::min<std::uint64_t>(wanted, prompt_room) : wanted;
        // One-pass burst: nothing decodes, so the group may fill one certified physical pass with every waiting prompt.
        const bool one_pass_burst = config_.burst_one_pass && !rolling && !lane_decoding && !std::exchange(burst_narrow_, false);
        const bool head_first = wide || group_window != 0U || one_pass_burst;
        // A whole-prompt group cannot capture a state at an intermediate boundary. Let the ordinary slice stop there
        // so requests already waiting for the checkpoint can restore it in the next admission round.
        const char* head_refusal = nullptr;
        if (capacity.members < 2U) head_refusal = capacity.reason ? capacity.reason : "backend-has-no-group-pass";
        else if (!config_.group_sampled_prompts && h.sampler) head_refusal = "sampled-prefill-group";
        else if (h.needs_prefix_checkpoint()) head_refusal = "prefill-prefix-checkpoint";
        else if (h.prompt_start != 0U || h.prompt_read != 0U) head_refusal = "non-cold-prefill";
        else if (h.prompt_left() > head_rows || (token_limited && h.prompt_left() > want))
            head_refusal = h.prompt_left() >= config_.prompt_group.short_rows ? "short-row-limit" : "group-head-row-budget";
        else if (!whole_piece(h)) head_refusal = "partial-prefill-piece";
        if (head_refusal == nullptr) {
            auto& others = round.others;
            others.clear();
            for (std::size_t i = 0; i < lanes_.size(); ++i) {
                const auto& c = lanes_[i];
                // A prefill burst also takes waiting prompts older than the head (the planner's short-first pick):
                // they are served earlier, never later, than they would be alone
                if (c && i != head && (config_.group_sampled_prompts || !c->sampler) && ride[i] == 0 && in_burst(*c) &&
                    c->prompt_start == 0 && c->prompt_read == 0 && c->prompt_left() > 0 &&
                    (head_first || c->order > h.order) && whole_piece(*c))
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
                c.image_rows = bool(lanes_[i]->request.embeds);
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
            const auto first = candidates.front();
            if (can_widen && prefill_group_member_refusal(first, config_.prompt_group, capacity) == nullptr) {
                for (const auto& c : candidates) {
                    if (c.route_class == first.route_class && c.rows <= want &&
                        capacity.window_count(c.rows) <= capacity.windows &&
                        capacity.local_count(c.rows, c.route_class) <= capacity.local_rows &&
                        prefill_group_member_refusal(c, config_.prompt_group, capacity) == nullptr)
                        head_eligible_rows += c.rows;
                }
                rolling_wide = !lane_decoding || head_eligible_rows > units[0];
            }
            if (rolling && head_first && !rolling_wide) {
                // A thin head class keeps ordinary admission order even when
                // there is a large backlog in other classes.
                std::erase_if(candidates, [&](const GroupCandidate& c) {
                    return c.id != head && lanes_[c.id]->order < h.order;
                });
            }
            PrefillGroupPolicy policy =
                (one_pass_burst || short_rows) ? config_.prompt_group.widened_for_burst(capacity) : config_.prompt_group;
            if (decoding_group && wide) {
                if (!policy.explicit_members)
                    policy.max_members = std::max(policy.max_members, static_cast<std::uint32_t>(
                        std::min<std::uint64_t>(capacity.members, PrefillGroupPolicy::kBurstMaxMembers)));
                policy.route_lookahead = std::max(policy.route_lookahead, PrefillGroupPolicy::kBurstRouteLookahead);
            }
            const auto group_room = rolling && !rolling_wide && !short_rows ? std::min<std::uint64_t>(want, units[0]) : want;
            policy.max_rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(policy.max_rows, group_room));
            constexpr std::uint32_t kPackingLookahead = 4U;
            if (const char* why = plan_prefill_group(candidates, policy, frozen ? frozen->prefill : PrefillGroupCost{},
                    prefill_ms_left, capacity, group,
                    rolling || one_pass_burst || (decoding_group && wide) ? kPackingLookahead : 0U);
                why != nullptr && candidates.size() > 1U && round.reported_group_refusals.emplace(why).second)
                report_prefill_group_refusal(why, config_.prompt_group.requested_grouping());
            // A final member can lack company after packing a burst into physical
            // passes. Finish a whole eligible prompt from the same admitted burst.
            burst_tail = group.size() == 1U && group_window != 0U && cold_burst &&
                ((rolling && rolling_wide && first.rows <= full_slice && backend_.prompt_call_chunk(first.rows) == first.rows &&
                  (!frozen || frozen->prefill.ms(first.rows) <= prefill_ms_left)) ||
                 (round.grouped_burst_through && h.order <= *round.grouped_burst_through)) &&
                h.whole && first.rows < policy.short_rows && first.rows <= policy.max_rows &&
                first.rows <= capacity.member_rows && capacity.accepts(first.route_class);
            if (burst_tail) plan.prompt.front().rows = first.rows;
            burst_pass = one_pass_burst && group.size() > 1U;
            if (policy.route_lookahead != 0U || rolling || one_pass_burst) {
                // Charge a waiting prompt once per group that actually bypasses it.
                const auto by = youngest_grant(lanes_, group, [](const auto member) { return member; });
                std::size_t next_member = 1;
                for (std::size_t i = 1; i < candidates.size() && next_member < group.size(); ++i) {
                    const auto id = candidates[i].id;
                    if (id == group[next_member]) ++next_member;
                    else if (!rolling || std::ranges::find(plan.overtaken, id) == plan.overtaken.end())
                        charge_lane_overtake(*lanes_[id], config_.overtake_unit, by);
                }
            }
        } else if (capacity.members >= 2U && config_.prompt_group.requested_grouping() &&
                   !round.reported_group_refusals.contains(head_refusal) &&
                   std::ranges::any_of(lanes_, [&](const auto& lane) {
                       return lane && lane.get() != &h && lane->prompt_left() != 0U;
                   })) {
            round.reported_group_refusals.emplace(head_refusal);
            report_prefill_group_refusal(head_refusal);
        }
    }
    if (injected && !whole_burst_admission && group.size() <= 1U && !burst_tail) plan.prompt.clear();
    // A backend failure of a prompt pass fails the lanes of that pass, as a failed verify does, and ends this step (no
    // first id is pending yet); a contract violation (std::logic_error) stays fatal after the cleanup.
    const auto fail_prompt = [&](auto indices, const std::exception& ex) {
        auto& failed = round.run;
        failed.clear();
        for (const auto i : indices) failed.push_back(lanes_[static_cast<std::size_t>(i)].get());
        fail_lanes(failed, "prefill", ex.what(), retryable_failure(ex));
    };
    if (group.size() > 1) {
        prefill_reason = packed_chunks ? "packed-chunks" : rolling_cold ? "rolling-cold" : rolling_wide ? "backlog-arena"
                                              : burst_pass ? "burst-one-pass" : "group-slice";
        if (!packed_chunks) {
            for (const auto i : group) {
                const Lane& m = *lanes_[static_cast<std::size_t>(i)];
                members.push_back({static_cast<std::uint32_t>(i),
                                   std::span<const std::uint32_t>(m.request.prompt.data(), m.prompt_left()), true,
                                   m.result.weight_extent});
                members.back().cancelled = &m.request.cancelled;
            }
        }
        for (const auto& member : members) prompt_rows += member.tokens.size();
        // The lever's activity receipt: one line per cold burst (one per idle -> busy transition).
        if (burst_pass)
            std::fprintf(stderr, "strix-burst-one-pass/v1 dispatch members=%zu rows=%llu waiting=%zu\n", group.size(),
                         static_cast<unsigned long long>(prompt_rows),
                         static_cast<std::size_t>(std::ranges::count_if(lanes_, [](const auto& lane) {
                             return lane && lane->prompt_left() != 0U;
                         })) - group.size());
        account_gap(prompt_rows, false, group.size());
        prompt_rows = 0;
        const double t0 = now_ms();
        try {
            if (packed_chunks) backend_.prefill_packed_prompts(members);
            else backend_.prefill_group(members);
        } catch (const std::exception& ex) {
            if (dynamic_cast<const std::logic_error*>(&ex) != nullptr) {
                cleanup_keeping_contract_error([&] { fail_prompt(std::span<const std::uint64_t>(group), ex); });
                throw;
            }
            if (burst_pass && group.size() > PrefillGroupPolicy::kDefaultMaxMembers) {
                // Blast radius: no member is failed for a wide pass; the next plan forms ordinary groups (each
                // whole prompt restarts with first = true), whose failure then fails only its own members.
                burst_narrow_ = true;
                ++burst_retries_;
                std::fprintf(stderr, "strix-burst-one-pass/v1 retry members=%zu reason=%s\n", group.size(), ex.what());
                return;
            }
            fail_prompt(std::span<const std::uint64_t>(group), ex);
            if (rolling && lane_decoding) round.decode_due_after_prefill = true;
            return;
        }
        prompt_ms = now_ms() - t0;
        if (!rolling && cold_burst && !round.grouped_burst_through) {
            const auto newest = std::ranges::max_element(step_lanes, {}, &StepLane::order);
            round.grouped_burst_through = newest->order;
        }
        prompt_ms_ += prompt_ms;
        ++prefill_passes_;
        ++prompt_groups_;
        grouped_prompts_ += group.size();
        for (const auto& member : members) {
            Lane& m = *lanes_[member.lane];
            // A request cancelled during the pass (the backend may have abandoned its lane): it ends here as
            // cancelled, with no prompt bookkeeping and no first id; the other members continue.
            if (m.request.cancelled && m.request.cancelled()) {
                m.result.cancelled = true;
                first_done.emplace_back(&m, std::string());
                continue;
            }
            const std::uint64_t rows = member.tokens.size();
            if (kv_replay_ != KvReplay::none) m.prompt_replay.push_back({static_cast<std::size_t>(rows),
                {m.request.prompt.size(), m.result.weight_extent, member.final}});
            prompt_rows += rows;
            prefill_rows_ += rows;
            timeline("prefill", m, rows, t0, prompt_ms);
            m.prompt_read += rows;
            m.position += rows;
            if (m.request.prefilled) m.request.prefilled(m.prompt_read);
            home_boundary(member.lane, true);
            share_boundary(member.lane);
        }
        for (const auto& member : members)
            if (member.final && !lanes_[member.lane]->result.cancelled) emit_first(member.lane);
    }
    if (group.size() <= 1U && !plan.prompt.empty()) {
        Lane& l = *lanes_[plan.prompt.front().lane];
        const bool cuttable = (token_limited || can_widen) && backend_.prompt_piece_rule().cuttable();
        const bool arena_piece = can_widen && lane_decoding && !burst_tail && cuttable &&
            !l.needs_prefix_checkpoint() && l.prompt_left() > units[0];
        const std::uint64_t ordinary_want = plan.prompt.front().rows ? plan.prompt.front().rows : units[0];
        const std::uint64_t want = arena_piece ? std::min(arena_rows, full_slice) : ordinary_want;
        bool over = false;  // no bit-safe cut fits the priced grant: the smallest bit-safe piece runs
        prompt_rows = burst_tail ? want : config_.prompt_slice_decoding == 0U
            ? prompt_slice_rows(want, units[0], l.prompt_left(), backend_.prompt_tail_rows())
            : piece_rows(l, want, full_slice, bounded_regime, gap_bounded, over);
        // A shared-prefix boundary already chose this call's exact size. A
        // budget cut may only subdivide a call whose original geometry is known.
        // Bounded slices: until its checkpoint the lane runs the unbounded schedule's calls, the one that crosses it
        // cut there, so the checkpoint state is the one the unbounded schedule hands over.
        const bool bounded_prefix = config_.prompt_slice_decoding != 0U && !burst_tail && l.share_at != 0U &&
            !l.share_done && l.prompt_read < l.share_at;
        const bool prefix_cut = bounded_prefix || (config_.prompt_slice_decoding == 0U && l.share_at != 0U &&
            !l.share_done && l.prompt_read < l.share_at && l.prompt_read + prompt_rows > l.share_at);
        if (phase_programs && mixed_prompt_eligible(l)) {
            prompt_rows = phase_piece(l);
            over = gap_bounded && prompt_rows > gap_room;
        } else if (bounded_prefix) {
            prompt_rows = std::min<std::uint64_t>(
                prompt_slice_rows(ordinary_want, units[0], l.prompt_left(), backend_.prompt_tail_rows()),
                l.share_at - l.prompt_read);
            l.region_end = l.chunk_end = l.prompt_read + prompt_rows;  // a new region starts after this call
        } else if (prefix_cut) {
            prompt_rows = l.share_at - l.prompt_read;
        } else if (arena_piece || (gap_target > 0.0 && cuttable && !burst_tail) ||
                   (token_limited && cuttable && (!rolling || !burst_tail) &&
                   (prompt_rows > prompt_room || (config_.prompt_slice_decoding == 0U &&
                       (l.prompt_read < l.region_end || (rolling && lane_decoding)))))) {
            const auto room = gap_target > 0.0 ? std::min<std::uint64_t>(prompt_room, gap_room) : prompt_room;
            prompt_rows = piece_rows(l, std::min(want, room),
                                     full_slice, bounded_regime, true, over);
        }
        // A bit-safe piece that cannot share an already open iteration
        // waits for a new budget. A fresh iteration can run an indivisible
        // piece by itself and owe the next turn to decode.
        if (held_rows != 0U && lane_decoding && prompt_rows > prompt_room) {
            prompt_rows = 0U;
            prefill_reason = "decode-due";
        }
        if (prompt_rows != 0U && gap_target > 0.0 && frozen->prefill.ms(prompt_rows) > prefill_ms_left &&
            !l.prefill_deferred_for_gap) {
            // Refresh the deadline once. If even the smallest legal piece is
            // still too expensive, run it next turn and record the overshoot.
            l.prefill_deferred_for_gap = true;
            prompt_rows = 0U;
            prefill_reason = "decode-deadline";
        }
        if (prompt_rows != 0U) {
            l.prefill_deferred_for_gap = false;
            prefill_reason = token_limited && prompt_rows > prompt_room ? "indivisible-piece"
                : rolling && burst_tail ? "rolling-cold-tail" : arena_piece ? "backlog-piece" : "prompt-slice";
            account_gap(prompt_rows, over);  // a piece the target cannot hold (the floor, a piece above the grant)
            // a call of ONE backend pass (a chunk or a piece of one) prices the next piece; a region of two chunks (alone,
            // 8192 + 16) carries two fixed costs and is not a sample
            const bool one_pass = config_.prompt_slice_decoding == 0U || l.prompt_read + prompt_rows <= l.chunk_end;
            const double t0 = now_ms();
            try {
                backend_.prefill_request(plan.prompt.front().lane,
                                         std::span<const std::uint32_t>(l.request.prompt.data() + l.prompt_read, prompt_rows),
                                         l.prompt_read == 0,
                                         CohortPrefillScope{.prompt_rows = l.request.prompt.size(),
                                                            .positions = l.result.weight_extent,
                                                            .final = prompt_rows == l.prompt_left(),
                                                            .prompt = l.request.prompt,
                                                            .checkpoint = l.share_at != 0U && !l.share_done &&
                                                                l.prompt_read + prompt_rows == l.share_at,
                                                            .checkpoint_ahead = l.share_at != 0U && !l.share_done &&
                                                                l.prompt_read + prompt_rows < l.share_at,
                                                            .cancelled = &l.request.cancelled});
            } catch (const std::exception& ex) {
                const std::uint32_t one[1] = {plan.prompt.front().lane};
                if (dynamic_cast<const std::logic_error*>(&ex) != nullptr) {
                    cleanup_keeping_contract_error([&] { fail_prompt(std::span<const std::uint32_t>(one), ex); });
                    throw;
                }
                fail_prompt(std::span<const std::uint32_t>(one), ex);
                if (rolling && lane_decoding) round.decode_due_after_prefill = true;
                return;
            }
            prompt_ms = now_ms() - t0;
            prompt_ms_ += prompt_ms;
            ++prefill_passes_;
            // A request cancelled during the pass (the backend may have abandoned its prefill): end here as cancelled
            // with no prompt bookkeeping and no first id, as in the grouped prefill path above.
            if (l.request.cancelled && l.request.cancelled()) {
                l.result.cancelled = true;
                first_done.emplace_back(&l, std::string());
                prompt_rows = 0U;
            } else {
                prefill_rows_ += prompt_rows;
                timeline("prefill", l, prompt_rows, t0, prompt_ms);
                // The gap's row cost is learned from passes of at least the decoding floor only: a shorter pass (a lone short
                // prompt, a remainder) is dominated by the fixed cost it is priced with and under-prices the next piece (gfx1151:
                // a ~280-row lane prompt priced the first piece of an 8K prompt at ~2 s against a 1000 ms target).
                if (one_pass && prompt_rows != 0U && prompt_rows >= std::max<std::uint64_t>(config_.prompt_slice_decoding, 1U))
                    last_row_ms_ = std::max(0.0, prompt_ms - config_.prompt_pass_fixed_ms) / static_cast<double>(prompt_rows);
                if (kv_replay_ != KvReplay::none && (!l.riding || phase_programs)) l.prompt_replay.push_back({static_cast<std::size_t>(prompt_rows),
                    {l.request.prompt.size(), l.result.weight_extent, prompt_rows == l.prompt_left()}});
                l.prompt_read += prompt_rows;
                l.position += prompt_rows;
                if (config_.lane_home)
                    config_.lane_home->prefill_checkpoint(plan.prompt.front().lane, l.request,
                        std::span(l.request.prompt).first(static_cast<std::size_t>(l.prompt_read)));
                if (l.request.prefilled) l.request.prefilled(l.prompt_read);
                home_boundary(plan.prompt.front().lane, true);
                share_boundary(plan.prompt.front().lane);
                emit_first(plan.prompt.front().lane);
            }
        }
    }
    if (rolling && !fill_after_verify && !decode_due && (prompt_rows != 0U || chunked_step)) {
        const auto by = younger(youngest_grant(lanes_, plan.prompt, [](const auto& grant) { return grant.lane; }),
                                youngest_grant(lanes_, group, [](const auto member) { return member; }));
        for (const auto i : plan.overtaken)
            if (std::ranges::find(group, i) == group.end()) charge_lane_overtake(*lanes_[i], config_.overtake_unit, by);
    }
    for (auto& [l, error] : first_done) finish(*l, std::move(error));
    // Burst admission (CohortConfig::burst_admission): a prompt pass ran while every decoding lane still holds only its
    // first id, and either it completed a prompt (that lane joins the next round) or another whole prompt waits in a
    // lane: no decode round this step, so the burst's lanes take their first decode round together.
    if (!rolling && config_.burst_admission && burst_follow && (group.size() > 1U || !plan.prompt.empty())) {
        const Lane* head = plan.prompt.empty() ? nullptr : lanes_[plan.prompt.front().lane].get();
        bool hold = group.size() > 1U || (head != nullptr && head->prompt_left() == 0U);
        for (std::size_t i = 0; i < lanes_.size() && !hold; ++i) {
            const auto& c = lanes_[i];
            hold = c && ride[i] == 0 && in_burst(*c) &&
                (whole_burst_admission ? prompt_rows != 0U && c->prompt_left() > 0U
                                       : c->prompt_read == 0U && c->prompt_left() > 0U);
        }
        if (hold) plan.decode_lanes.clear();
    }

    // Spend at most one cold pass before the turn that pays decode. Reserve
    // all potential anchors, since additional lanes can join at that boundary.
    // The row and pass bounds are independent of observed runtime.
    if (rolling_cold && held_rows == 0U && prompt_rows != 0U && (group.size() > 1U || burst_tail) &&
        (!token_limited || prompt_rows <= step_token_cap - lanes_.size()) &&
        std::ranges::any_of(lanes_, [](const auto& lane) { return lane && lane->prompt_left() == 0U; })) {
        round.held_prefill_rows = static_cast<std::uint32_t>(prompt_rows);
        plan.decode_lanes.clear();
    }
    auto decode_tokens = !token_limited ? step_token_cap :
        iteration_room - static_cast<std::uint32_t>(std::min<std::uint64_t>(iteration_room, prompt_rows));
    if (config_.decode_lanes_per_step != 0U)
        decode_tokens = std::min(decode_tokens, config_.decode_lanes_per_step);
    if (decode_tokens < plan.decode_lanes.size()) {
        round.decode_due_after_prefill = true;
        plan.decode_lanes.clear();
    }
    // Prefill drain (CohortConfig::prefill_drain_tokens): a separate prompt pass ran this step and another admitted
    // prompt waits that still fits the iteration's token budget: hold the decode round, so the next step serves that
    // prompt before the decoders run. Every held step serves prompt rows, so the hold ends within the budget.
    if (config_.prefill_drain_tokens != 0U && !plan.decode_lanes.empty() && !chunked_step && !rolling &&
        !gap_bounded && gap_target == 0.0 && !startup_trial) {
        const auto served = prefill_rows_ - prefill_rows_at_service;
        if (served != 0U) {
            round.drained_prefill_rows += served;
            const auto budget = std::uint64_t{config_.prefill_drain_tokens};
            const auto left = round.drained_prefill_rows < budget ? budget - round.drained_prefill_rows : 0U;
            bool fits = false;
            for (std::size_t i = 0; i < lanes_.size() && !fits; ++i) {
                const auto& c = lanes_[i];
                fits = c && ride[i] == 0 && c->prompt_left() != 0U &&
                    std::min<std::uint64_t>(c->prompt_left(), full_slice) <= left;
            }
            if (fits) plan.decode_lanes.clear();
        }
    }
    if (!plan.decode_lanes.empty()) round.drained_prefill_rows = 0U;
    if (!plan.decode_lanes.empty()) {
        round.grouped_burst_through.reset();
        if (config_.decode_lanes_per_step != 0U) round.next_decode_lane = plan.decode_lanes.back() + 1U;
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
    const auto usage_begin = receipt_on ? sample_cycle_host_usage() : CycleHostUsage{};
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
                const auto cleanup = [&] {
                    fail_lanes(failed, "decode weights", ex.what(), retryable_failure(ex));
                };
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
    const bool sam_lane = lane_speculation.dual_sam.enabled();
    const bool co_forward = chunked_step && any_ride;
    const bool mixed_windows = co_forward &&
        (fwd.decode_windows || (config_.unified_token_budget && fwd.unified_verify_rows != 0U));
    const bool round_proposer = lane_speculation.round_proposer;
    const bool draft_regime_refused = config_.draft_regime_max_live != 0U && live_lanes > config_.draft_regime_max_live;
    if (draft_regime_refused && !plan.decode_lanes.empty() && !round.reported_draft_regime_refusal) {
        profile::record_decline({"STRIX_SERVE_LANE_SPEC_REGIME", "draft", "plain", profile::DeclineOrigin::request,
            profile::decline_regime("decode", 0U, live_lanes), "live-width-above-measured-crossover"}, std::cerr);
        round.reported_draft_regime_refusal = true;
    }
    bool speculate = !draft_regime_refused && lane_speculation.enabled &&
                     (round_proposer || live_lanes <= lane_speculation.max_live);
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
    const auto wide_drafter = [&](const Lane& lane) {
        return !lane_speculation.adaptive_draft.enabled() || lane.sampler || backend_.wide_draft_eligible(lane.position);
    };
    const bool shaped = FixedSpecRound::shape_guard();
    const auto fixed_room = [&](const Lane& lane, std::uint32_t slot) {
        return spec::round_proposal_room({
            token_limit(lane.request) - lane.result.ids.size(), backend_.max_positions() - lane.position - 1U,
            backend_.max_window(slot), std::min(config_.max_draft, round.wide_verify.draft_room(lane.position)),
            lane.sampler != nullptr || lane.request.selection != nullptr});
    };
    const auto planned_wide_bucket = round.wide_verify.lane_bucket(static_cast<unsigned>(plan.decode_lanes.size()));
    const bool wide_score_storage = planned_wide_bucket != 0U && backend_.supports_final_logits() &&
        backend_.max_batch_verify_rows() >= planned_wide_bucket;
    // A selection lane (constraint, penalty, bias, logprobs) decides every row on the host, so it takes no resident
    // draft. It rides the wide round as a one-row anchor, as a sampled lane does, and the other lanes keep their
    // drafted wide target. A policy that reads logits needs the wide score storage. A selection the backend runs
    // inside its own forwards (bind_selection) keeps the narrow round. Off: STRIX_SERVE_WIDE_SELECTION_ANCHOR=0.
    const auto wide_selection_anchor = [&](const Lane& lane) {
        return config_.wide_selection_anchors && !lane.pass_selects && !lane.sampler &&
            (!lane.request.selection_reads_logits || wide_score_storage);
    };
    // The anchors need a drafted neighbour: a round of selection lanes alone keeps its narrow plan.
    const auto wide_selection_lanes = [&](const auto& round_lanes, const auto& lane_of) {
        bool drafted = false;
        for (const auto& member : round_lanes) {
            const Lane& lane = lane_of(member);
            if (!lane.request.selection) drafted = drafted || !lane.sampler;
            else if (!wide_selection_anchor(lane)) return false;
        }
        return drafted;
    };
    const bool planned_selection_anchors =
        std::ranges::any_of(plan.decode_lanes, [&](std::uint32_t slot) { return lanes_[slot]->request.selection != nullptr; });
    // A prompt piece that is not co-forwarded runs as its own prefill forward
    // before (or after) the decode round, so the decoding lanes keep their
    // wide round and their prepared blocks on prefill turns.
    const bool planned_wide = !sam_lane && planned_wide_bucket != 0U && (prompt_rows == 0U || !co_forward) && !any_ride &&
        (!planned_selection_anchors ||
            wide_selection_lanes(plan.decode_lanes, [&](std::uint32_t slot) -> const Lane& { return *lanes_[slot]; })) &&
        std::ranges::all_of(plan.decode_lanes, [&](std::uint32_t slot) {
            const auto& lane = *lanes_[slot];
            return (!lane.sampler || wide_score_storage) && wide_drafter(lane) &&
                (!shaped || fixed_room(lane, slot) == FixedSpecRound::depth);
        });
    const bool pure_decode = prompt_rows == 0U && !any_ride && live_lanes == plan.decode_lanes.size() && live_lanes != 0U;
    const auto* schedule = [&]() -> const QualifiedCohortSchedule* {
        if (!config_.qualified_schedules || config_.qualified_schedules->empty() || !pure_decode ||
            lane_speculation.cost_policy != LaneCostPolicy::legacy) return nullptr;
        const auto entries = std::ranges::equal_range(*config_.qualified_schedules, live_lanes, {},
                                                      &QualifiedCohortSchedule::lanes);
        if (entries.empty() || !std::ranges::all_of(plan.decode_lanes, greedy_lane)) return nullptr;
        std::uint64_t context = 0;
        for (const auto id : plan.decode_lanes) context = std::max(context, lanes_[id]->position);
        const auto band = spec::context_bin(context);
        const auto budget = std::min({backend_.rows_per_round(), backend_.max_round_verify_rows(), decode_tokens});
        const auto physical = backend_.max_batch_verify_rows();
        const auto found = std::ranges::find_if(entries, [&](const auto& s) {
            return s.context_band == band && s.verify_rows == budget && s.physical_rows == physical;
        });
        return found == entries.end() ? nullptr : &*found;
    }();
    const bool measuring = live_lanes > 1U && (calibrate_schedules_ ||
        lane_speculation.cost_policy == LaneCostPolicy::measured);
    // The fixed plan keeps one target row per live lane at cohort widths.
    // Wider windows require a qualified plan or an active measurement policy.
    const bool fixed_cohort = config_.qualified_schedules && live_lanes > 1U && !schedule && !measuring;
    if (fixed_cohort) speculate = false;
    const bool mixed_lane_policy = !ordinary_batch_policy && speculate && config_.unified_token_budget &&
        mixed_windows && !plan.decode_lanes.empty() && co_forward_lane_speculation() &&
        (!lane_speculation.model_only || backend_.device_drafts()) &&
        std::ranges::all_of(plan.decode_lanes, greedy_lane);
    const bool batch_policy = ordinary_batch_policy || mixed_lane_policy;
    const bool cost_controlled = live_lanes > 1U && lane_speculation.cost_policy != LaneCostPolicy::legacy;
    // Prompt service and the decode round share the target. Even a draft
    // that wins per token may lengthen the turn before the next prefill.
    // Inspect the remaining work after standalone prefill, so a completed
    // burst can draft immediately.
    // Admission first holds every draft path, not only the batched round.
    const bool admission_first = round_proposer && config_.admission_first_drafts;
    // A prompt served by windows rides the drafted forward itself (running rows first, the window fills the rest), so
    // it never holds the other lanes' drafts; only a prompt that takes the prefill program does.
    const bool hold_round_drafts = round_proposer && !planned_wide &&
        (admission_first || (config_.deterministic_mixed_rounds && batch_policy)) &&
        ((external_queued != 0U && !prompt_windows_.enabled()) ||
            std::ranges::any_of(waiting_, [&](const Waiting& w) {
                return prompt_windows_.holds_drafts(prompt_windows_.routes(w.request.prompt.size()));
            }) ||
            std::ranges::any_of(lanes_, [&](const auto& lane) {
                return lane && lane->prompt_left() != 0U && prompt_windows_.holds_drafts(lane->windowed);
            }));
    if (windows_waiting && hold_round_drafts) ++window_held_;
    const bool adaptive_geometry = !draft_regime_refused && !hold_round_drafts && config_.adaptive_draft_depth &&
        !step_scratch_->startup_pricing &&
        !any_ride && !config_.uniform_verify_windows &&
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
                (round_proposer || full_pass) && joint_rows > decoding && !any_ride && backend_.device_drafts() &&
                std::ranges::all_of(plan.decode_lanes, greedy_lane);
            if (!split_greedy) joint_rows = std::min(joint_rows, physical_rows);
        }
        if (!any_ride)
            joint_rows = backend_.limit_verify_rows(static_cast<std::uint32_t>(plan.decode_lanes.size()), joint_rows);
    }
    const bool batch_available = (!any_ride || (config_.unified_token_budget && mixed_windows)) && !plan.decode_lanes.empty() &&
                                 joint_rows > plan.decode_lanes.size();
    if (batch_policy) speculate = speculate && batch_available && !hold_round_drafts;
    else if (co_forward || hold_round_drafts) speculate = false;
    const char* lane_cost_reason = nullptr;
    if (cost_controlled) {
        // Calibrate on idle, greedy decode rounds.
        const auto width = plan.decode_lanes.size();
        if (lane_speculation.cost_policy != LaneCostPolicy::measured)
            lane_cost_reason = lane_cost_mode(lane_speculation.cost_policy);
        else if (hold_round_drafts)
            lane_cost_reason = "prompt-admission";
        else if (!round_proposer && live_lanes > lane_speculation.max_live) lane_cost_reason = "live-limit";
        else if (width < 2U || (!round_proposer && (any_ride || prompt_rows != 0U)) ||
                 (!planned_wide && !std::ranges::all_of(plan.decode_lanes, greedy_lane)))
            lane_cost_reason = "ineligible-round";
        else if (!ordinary_batch_policy || !backend_.device_drafts() || !backend_.proposes_in_round())
            lane_cost_reason = "no-batched-drafter";
        else if (!batch_available || spec::round_depth_limit(static_cast<std::uint32_t>(width),
                 round_proposer ? joint_rows : std::min(joint_rows, backend_.max_batch_verify_rows()),
                 backend_.max_batch_verify_rows()) == 0U)
            lane_cost_reason = "verify-pass-budget";
        speculate = speculate && lane_cost_reason == nullptr;
    }
    if (schedule && schedule->speculate) speculate = speculate && *schedule->speculate;
    if (!schedule_receipts_.empty() && pure_decode) {
        const auto* reason = schedule ? "offline-ab-ba-win"
            : config_.exact_schedule ? "exact"
            : live_lanes == 1U ? "singleton"
            : measuring ? "explicit-calibration"
            : !use_qualified_schedules_ ? "table-off"
            : lane_cost_reason ? lane_cost_reason
            : config_.qualified_schedules->empty() ? "no-qualified-receipt" : "no-matching-regime";
        const ScheduleReceipt selected{schedule, reason, speculate};
        auto& last = schedule_receipts_[live_lanes];
        if (last != selected || config_.trace_steps) {
            last = selected;
            std::fprintf(stderr,
                         "strix-cohort-schedule/v1 width=%u mode=%s plan=%s reason=%s lane_speculation=%s "
                         "verify_rows=%u physical_rows=%u\n",
                         live_lanes, schedule ? "qualified" : measuring ? "calibration" : "fixed",
                         schedule ? schedule->id.c_str() : measuring ? "live-cost" : "incumbent", reason,
                         speculate ? "allowed" : "plain",
                         std::min({backend_.rows_per_round(), backend_.max_round_verify_rows(), decode_tokens}),
                         backend_.max_batch_verify_rows());
        }
    }
    // Batched arms compare the same decoding width. Prompt-only slots still
    // count against admission but do not change the target's row geometry.
    const auto lane_select_width = batch_policy ? static_cast<std::uint32_t>(plan.decode_lanes.size()) : live_lanes;
    if (step_scratch_->startup_pricing && !batch_policy && lane_select_width > 1U) speculate = false;
    LaneRegime* lane_regime = nullptr;
    std::size_t lane_arm = spec::ArmSelector::kNone;
    std::size_t step_emitted = 0;  // ids emitted by this step's decode (speculator steps and round)
    // Under the speculation floor the live wall clock does not switch a batched width to plain either (lone-lane
    // chains without a batched verify keep their selector: that refusal is structural, not a price).
    if (speculate && !cost_controlled && !step_scratch_->startup_pricing &&
        !(step_scratch_->speculation_floor && batch_policy) &&
        lane_speculation.select_by_live && lane_select_width >= 2U &&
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
        lane_regime->selector.end_pass_count(lane_arm, step_emitted, ms);
        lane_arm = spec::ArmSelector::kNone;
    };
    // Supplied rows need solo target prefill, including native cycles that bypass max_window(). Once the
    // prefix is in KV, its lane and concurrent text lanes can use ordinary text decode and speculation.
    const bool supplied_rows = std::ranges::any_of(plan.decode_lanes, [&](auto id) {
        const auto& lane = *lanes_[id];
        return lane.request.embeds && (lane.prompt_left() != 0U || session::is_embed_id(lane.pending));
    });
    speculate = speculate && !supplied_rows;
    const bool batch_speculate = batch_policy && speculate;
    // A native round drafter already supplies a batch through propose_round.
    // Other backends collect the persistent lane speculators' model jobs here.
    const bool block_offers = batch_speculate && (sam_lane || !backend_.device_drafts());
    const auto start_speculator = [&](Lane& l, std::uint32_t id, bool scalar = false) -> LaneSpeculator& {
        auto& sp = l.speculator;
        const bool startup = scalar && !l.sampler && lane_speculation.startup_depth_costs != nullptr;
        if (sp && startup != sp->uses_startup_prices()) {
            sp->suspend();
            sp.swap(l.alternate_speculator);
        }
        // Only the immutable price table comes from the cohort. The lookup
        // index, acceptance history and probe credit belong to this request.
        if (!sp) sp = std::make_unique<LaneSpeculator>(
            backend_, id, lane_speculation, lane_spec_rows_, l.sampler.get(), startup);
        if (!sp->active()) {
            // the stream is the prompt then the emitted ids; its last token is the pending one (not committed)
            std::vector<std::uint32_t> stream = l.draft_prompt();
            stream.insert(stream.end(), l.result.ids.begin(), l.result.ids.end());
            if (stream.size() != l.position + 1U || stream.back() != l.pending)
                throw std::logic_error("cohort decoder: lane speculation out of step with the lane");
            const bool resume = sp->started();
            const std::uint64_t refused = sp->ready_refusals();
            sp->start(l.pending, stream, stream.size() - l.result.ids.size());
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
        lane_speculation.max_draft_by_live, round_proposer ? lane_select_width : live_lanes,
        lane_speculation.max_rows - 1U) : 0U;
    if (speculate && !batch_policy && !plan.decode_lanes.empty())
        spec_rows = std::min(spec_rows, decode_tokens / static_cast<std::uint32_t>(plan.decode_lanes.size()));
    const bool resident_scope = !sam_lane && speculate && !batch_policy && live_lanes == 1U && !any_ride;
    // A lone lane with nothing riding its step: the backend's own single-request cycle (native_cycle), and on the
    // native route the shared native lane.
    const bool lone_scope = !sam_lane && !supplied_rows && live_lanes == 1U && !any_ride && !(admission_first && hold_round_drafts);
    const bool native_scope = lone_scope && resolve_decode_route(config_.decode_route, live_lanes) == DecodeRoute::native;
    const auto native_rows = native_scope ? std::min(decode_tokens, backend_.rows_per_forward()) : 0U;
    bool scalar_plain_round = false;
    for (const auto id : plan.decode_lanes) {
        Lane& l = *lanes_[id];
        l.decoded = true;  // a decode pass (round or speculator step) runs for it in this step
        const bool greedy = !l.sampler && !l.request.selection;
        const bool sampled_window = l.sampled_drafts && l.sampler && (l.sampler->coupled() || sam_lane);
        if (block_offers && (greedy || (sampled_window && backend_.reads_mixed_window_rows()))) {
            decode_ids.push_back(id);
            continue;
        }
        const bool try_resident = resident_scope && (!l.sampler || config_.sampled_drafts) &&
            (!resident_escape_ || l.resident_escape.allows(l.position)) &&
            backend_.resident_draft_available(l.sampler != nullptr);
        // A backend that owns a single-request cycle runs the lone greedy lane through it on every route: the served
        // lane and the engine's single-request command then execute one decode loop (CohortBackend::native_cycle).
        const bool own_cycle = lone_scope && greedy && !l.request.selection && decode_tokens != 0U &&
            backend_.native_cycle_available(id);
        const bool use_native = own_cycle || (native_scope && !l.request.selection && native_rows != 0U &&
            (greedy || (l.sampler && l.sampler->coupled() && backend_.samples_policy_on_device(l.sampler->policy()))));
        // The calibrated singleton can hand back to ordinary decode at a
        // commit boundary, including after a temporary change in occupancy.
        const bool scalar_floor = resident_scope && greedy && lane_speculation.arm_selector.steady_plain_floor &&
            ((!try_resident && !lane_speculation.startup_depth_costs) ||
             (l.speculator && l.speculator->plain_floor_holds(l.position)) ||
             (l.alternate_speculator && l.alternate_speculator->plain_floor_holds(l.position)));
        scalar_plain_round |= scalar_floor && !use_native;
        if (use_native || (speculate && !batch_policy && !scalar_floor && !l.request.selection &&
                           (greedy || try_resident || sampled_window))) {
            const double s0 = now_ms();
            const std::uint64_t left = token_limit(l.request) - l.result.ids.size();
            const std::uint64_t room_pos = backend_.max_positions() - l.position;
            // The own cycle bounds its window itself (its verifier's owners); only the token room limits it here.
            const std::uint64_t window = own_cycle ? std::uint64_t{decode_tokens}
                                                   : std::max<std::uint32_t>(backend_.max_window(id), 1U);
            const auto available = own_cycle ? decode_tokens : use_native ? native_rows : std::min(lane_spec_rows_, spec_rows);
            auto room = static_cast<std::uint32_t>(std::min({left, room_pos, window, std::uint64_t{available}}));
            // A forced fixed depth (STRIX_SPEC_FIXED_DEPTH) turns every trim off; the acceptance cap is one of them.
            if (!use_native && !l.request.selection && spec::draft::forced_fixed_depth() == 0U)
                room = lane_speculation.adaptive_draft.verify_rows(room, live_lanes, l.adaptive_acceptance,
                                                                   &adaptive_ledger_);
            exec::ResidentDraftVerifyOutput native{};
            if (!use_native && try_resident && room > 1U) {
                try {
                    native = backend_.resident_draft_step(id, l.pending, l.position, room, l.request.stop, l.sampler.get());
                } catch (const std::runtime_error& ex) {
                    done.emplace_back(&l, std::string("resident draft: ") + ex.what());
                    continue;
                }
                if (resident_escape_ && native.keep == 0U) l.resident_escape.refused(l.position);
            }
            // The production resident policy governs the preferred path. A
            // refused transaction may still use the validated chain or lookup.
            const bool chain_fallback = (greedy || sampled_window) &&
                (!lane_speculation.model_only || (!config_.exact_schedule && room > 1U));
            if (use_native || native.keep != 0U || chain_fallback) {
                spec::StepRecord record{};
                auto& legacy_ids = round.lane_ids;
                legacy_ids.clear();
                std::span<const std::uint32_t> out;
                if (own_cycle) {
                    if (l.speculator && l.speculator->active()) l.speculator->suspend();
                    try {
                        const auto cycle = backend_.native_cycle(id, l.pending, l.position, room, l.request.stop, legacy_ids);
                        if (cycle.rows == 0U || cycle.accepted >= cycle.rows || cycle.proposed < cycle.accepted)
                            throw std::logic_error("cohort decoder: invalid native cycle record");
                        record.rows = cycle.rows;
                        record.proposed = cycle.proposed;
                        record.accepted = cycle.accepted;
                        record.emitted = static_cast<std::uint32_t>(legacy_ids.size());
                        record.draft_ms = cycle.draft_ms;
                        record.verify_ms = cycle.verify_ms;
                        record.source = cycle.proposed != 0U ? spec::Source::model : spec::Source::serial;
                    } catch (const std::runtime_error& ex) {
                        done.emplace_back(&l, std::string("native cycle: ") + ex.what());
                        continue;
                    }
                    out = legacy_ids;
                    ++l.result.native_steps;
                } else if (use_native) {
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
                    auto& sp = start_speculator(l, id, live_lanes == 1U && !any_ride);
                    spec::StepParams params;
                    params.remaining = params.max_rows = room;
                    params.context = l.position;
                    params.live_lanes = live_lanes;
                    params.stop_tokens = l.request.stop;
                    const spec::ChainDraftWidthScope draft_width(live_lanes);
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
                if (!l.request.selection && lane_speculation.adaptive_draft.enabled())
                    l.adaptive_acceptance.observe(record.rows - 1U, record.accepted);
                l.result.drafted += record.rows - 1U;
                l.result.accepted += record.accepted;
                const auto position = l.position;
                const auto emitted_before = l.result.ids.size();
                l.position += out.size();
                step_emitted += out.size();
                if (l.drafter) {
                    if (l.spec_unseen.empty()) l.spec_anchor = l.pending;
                    l.spec_unseen.insert(l.spec_unseen.end(), out.begin(), out.end());
                }
                if (deliver(l, out, id)) done.emplace_back(&l, std::string());
                const double elapsed = now_ms() - s0;
                if (spec_receipt_on) {
                    const spec::RoundLaneReceipt lane{id, l.order + 1U, position,
                        native.keep != 0U ? native.proposed : record.proposed, record.rows - 1U,
                        record.accepted, static_cast<std::uint32_t>(l.result.ids.size() - emitted_before)};
                    const bool timed_solo = native.keep == 0U;
                    spec::write_round_receipt({.step = steps_, .route = "solo", .lanes = std::span(&lane, 1U),
                        .passes = 1U, .physical_rows = record.rows, .pass_rows = record.rows,
                        .draft_ms = timed_solo ? std::optional(record.draft_ms) : std::nullopt,
                        .verify_ms = timed_solo ? std::optional(record.verify_ms) : std::nullopt,
                        .accept_repair_ms = {}, .host_ms = {}, .total_ms = elapsed,
                        .prompt = prompt_rows != 0U,
                        .device = timed_solo ? std::nullopt : backend_.resident_round_device_times()});
                }
                spec_ms += elapsed;
                if (resident_escape_ && !use_native) {
                    const auto emitted = static_cast<std::uint32_t>(l.result.ids.size() - emitted_before);
                    if (native.keep != 0U) {
                        if (l.resident_escape.observe_resident(l.position, emitted, elapsed)) ++resident_escapes_;
                    } else {
                        l.resident_escape.observe_chain(emitted, elapsed);
                    }
                }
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

    // Prompt windows of this step: WAITING fills the rows RUNNING left (plan_mixed_windows), staged as kept greedy
    // windows after the decode groups of the same verify. A lane whose piece starts its prompt is reset first.
    auto& wnd = round.windows;
    wnd.grants.clear();
    const auto plan_windows = [&](std::uint64_t room, std::uint64_t groups) {
        wnd.candidates.clear();
        for (std::size_t i = 0; i < lanes_.size(); ++i) {
            const auto& l = lanes_[i];
            if (l && l->windowed && l->prompt_left() != 0U && ride[i] != 0)
                wnd.candidates.push_back({static_cast<std::uint32_t>(i), l->order, l->prompt_read, l->request.prompt.size()});
        }
        return plan_mixed_windows(wnd.candidates, prompt_windows_, room, groups, wnd.sorted, wnd.grants);
    };
    const auto stage_windows = [&](std::vector<CohortGroup>& groups, std::vector<std::uint32_t>& tokens) {
        for (const auto& g : wnd.grants) {
            const Lane& l = *lanes_[g.lane];
            if (g.first && !backend_.begin_prompt_window(g.lane))
                throw std::logic_error("cohort decoder: the backend declined a prompt window it certified");
            groups.push_back({g.lane, g.rows, false, l.order + 1U, l.position, static_cast<std::uint32_t>(tokens.size()),
                              CohortOutput::greedy, 0U, true});
            const auto prompt = std::span<const std::uint32_t>(l.request.prompt).subspan(
                static_cast<std::size_t>(l.prompt_read), g.rows);
            tokens.insert(tokens.end(), prompt.begin(), prompt.end());
        }
    };
    // keep = every row; the terminal (a staged backend's next input) is the first id or the next prompt row.
    const auto window_keep = [&](std::vector<std::uint32_t>& keep, std::vector<std::uint32_t>* terminal,
                                 std::span<const std::uint32_t> top, std::size_t base) {
        for (const auto& g : wnd.grants) {
            keep.push_back(g.rows);
            if (terminal) {
                const Lane& l = *lanes_[g.lane];
                terminal->push_back(g.final ? top[base + g.rows - 1U]
                                            : l.request.prompt[static_cast<std::size_t>(l.prompt_read) + g.rows]);
            }
            base += g.rows;
        }
    };
    const auto advance_windows = [&](std::span<const std::uint32_t> top, std::size_t base, double start_ms, double ms) {
        for (const auto& g : wnd.grants) {
            Lane& l = *lanes_[g.lane];
            l.prompt_read += g.rows;
            l.position += g.rows;
            timeline("prefill", l, g.rows, start_ms, ms);
            if (l.request.prefilled) l.request.prefilled(l.prompt_read);
            window_rows_ += g.rows;
            prefill_rows_ += g.rows;
            ++window_pieces_;
            const auto last = top[base + g.rows - 1U];
            base += g.rows;
            if (g.final) emit_first(g.lane, last);
        }
    };
    // The windows in a verify of their own: no lane decodes this step, or its round cannot carry kept windows
    // (device-proposed drafts). Same pieces and bits as merged ones. A backend failure fails the windows' lanes only.
    double windows_alone_ms = 0.0;   // walls of the alone window verifies of this step (never decode time)
    bool windows_alone_done = false;
    bool windows_alone_ran = false;  // an alone window verify ran (or failed) this step: no price sample, no warm block
    const auto serve_window_pass = [&]() -> bool {
        windows_alone_done = true;
        const auto room = std::min<std::uint64_t>(backend_.max_round_verify_rows(), step_token_cap);
        if (plan_windows(room, backend_.lanes()) == 0U) return false;
        windows_alone_ran = true;
        wnd.groups.clear();
        wnd.tokens.clear();
        const double w0 = now_ms();
        try {
            stage_windows(wnd.groups, wnd.tokens);
            wnd.top.assign(wnd.tokens.size(), 0U);
            backend_.verify(wnd.groups, wnd.tokens, wnd.top);
            wnd.keep.clear();
            wnd.terminal.clear();
            const bool selected = backend_.selected_commit_pending();
            window_keep(wnd.keep, selected ? &wnd.terminal : nullptr, wnd.top, 0U);
            if (selected) backend_.commit_selected(wnd.keep, wnd.terminal);
            else backend_.commit(wnd.keep);
        } catch (const std::exception& ex) {
            wnd.failed.clear();
            for (const auto& g : wnd.grants) wnd.failed.push_back(lanes_[g.lane].get());
            wnd.grants.clear();
            const auto fail = [&] {
                cleanup_keeping_contract_error([&] { backend_.discard_verify(); });
                fail_lanes(wnd.failed, "prefill", ex.what(), retryable_failure(ex));
            };
            if (dynamic_cast<const std::logic_error*>(&ex) != nullptr) {
                cleanup_keeping_contract_error(fail);
                throw;
            }
            fail();
            windows_alone_ms += now_ms() - w0;
            return false;
        }
        const double ms = now_ms() - w0;
        prompt_ms += ms;
        prompt_ms_ += ms;
        windows_alone_ms += ms;
        ++window_alone_;
        advance_windows(wnd.top, 0U, w0, ms);
        wnd.grants.clear();
        return true;
    };
    const auto serve_windows_alone = [&] { (void)serve_window_pass(); };

    // A planned wide round keeps its padded bucket for the decode lanes: the step's windows run first, alone, outside
    // the round's wall (as the prefill program did), so the wide prices and the windows' bits are both unchanged.
    // An alone verify drops the decode lanes' prepared wide continuation (the backend discards its decode advance
    // before a window), so the waiting prompts are served whole here, back to back (same pieces, same room per pass,
    // so the same bits): one lost continuation per refill instead of one per piece-step. The decode lanes then draft
    // their block in the foreground of this round, and are counted so.
    if (windows_waiting && planned_wide && !decode_ids.empty()) {
        for (std::size_t pass = 0; pass < kWideWindowPassesMax && serve_window_pass(); ++pass) {
        }
        if (windows_alone_ran)
            for (const auto id : decode_ids) lanes_[id]->wide_warm = false;
    }
    // 3. Decode round: every decoding lane holds its certain row; draft rows are bought by plan_rows.
    const double t0 = now_ms();
    const double alone_before_round_ms = windows_alone_ms;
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
            if (co_forward && !phase_programs) l.region_end = l.chunk_end = 0U;
            if (phase_programs && kv_replay_ != KvReplay::none)
                l.prompt_replay.push_back({m.tokens.size(), {m.prompt_rows, m.positions, m.final}});
            l.prompt_read += m.tokens.size();
            l.position += m.tokens.size();
            timeline("prefill", l, m.tokens.size(), start_ms, duration_ms);
            if (l.request.prefilled) l.request.prefilled(l.prompt_read);
        }
        forward_prompt_rows_ += rider_rows;
        prefill_rows_ += rider_rows;
        ++forward_prompt_passes_;
        for (const auto& m : riders) {
            const CohortPhaseReply* reply = phase_programs ? backend_.phase_reply(m.lane) : nullptr;
            if (reply) emit_first(m.lane, reply->pick, reply->logits);
            else emit_first(m.lane);
        }
    };
    // trace_steps: one line per step, after its accounting (debt_ms is the decode still owed after this step).
    CohortVerifyWork work;
    double row_plan_ms = 0.0;
    const auto write_receipt = [&](std::uint32_t lanes, std::uint32_t useful, double decision_ms, double commit_ms) {
        if (!receipt_on) return;
        const auto end = stamp();
        const auto usage = cycle_host_usage_delta(usage_begin, sample_cycle_host_usage());
        receipt.lanes = lanes;
        receipt.set_rows(useful + (work.physical_rows > useful - spec_physical
            ? work.physical_rows - (useful - spec_physical) : 0U), useful);
        receipt.emitted -= prefill_emitted;
        receipt.prompt_unit_ran = prompt_rows != 0U || rider_rows != 0U;
        receipt.total_ms = millis(end - decode_begin);
        receipt.host_ms = std::max(0.0, receipt.total_ms - receipt.draft_ms - receipt.verify_ms);
        // The device's accept/repair phase is inside the verify wall interval.
        // The remaining non-overlapping measured host intervals are subtracted here.
        const double unaccounted_ms = receipt.host_ms - decision_ms - commit_ms - row_plan_ms;
        receipt.begin_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(decode_begin.time_since_epoch()).count();
        receipt.end_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();
        if (run_window_.open()) {
            // The whole step (its prompt units, drafts, verify, commit and host work) is one interval of the window.
            const auto step_begin = std::chrono::duration_cast<std::chrono::nanoseconds>(
                admission_begin.time_since_epoch()).count();
            const auto emitted = static_cast<std::uint64_t>(receipt.emitted) + prefill_emitted;
            const auto prompt = static_cast<std::uint32_t>(prompt_rows + rider_rows);
            run_window_.planned_step(step_begin, receipt.end_ns,
                                     RunStepWork{receipt.physical_rows, prompt, lanes, work.captures}, emitted);
        }
        cycle_log_.append(
                     "%s admission_ms=%.6f prompt_ms=%.6f prompt_rows=%llu spec_ms=%.6f decision_ms=%.6f "
                     "commit_ms=%.6f row_plan_ms=%.6f queue_depth=%llu capacity_blocks=%llu physical_cap=%u graph_captures=%u "
                     "graph_replays=%u eager_passes=%u pass_rows=%u h2d_bytes=%llu d2h_bytes=%llu d2d_bytes=%llu "
                     "unaccounted_ms=%.6f majflt=%lld minflt=%lld nivcsw=%lld "
                     "process_page_faults=%lld thread_context_switches=%lld\n",
                     format_cycle_receipt(receipt, steps_).c_str(), admission_ms, prompt_ms,
                     static_cast<unsigned long long>(prompt_rows), spec_ms, decision_ms, commit_ms, row_plan_ms,
                     static_cast<unsigned long long>(external_queued + waiting_.size()),
                     static_cast<unsigned long long>(admission_blocked_ - blocked_before),
                     co_forward ? mixed_budget : backend_.rows_per_forward(), work.captures, work.replays, work.eager, work.max_pass_rows, static_cast<unsigned long long>(work.h2d_bytes),
                     static_cast<unsigned long long>(work.d2h_bytes), static_cast<unsigned long long>(work.d2d_bytes),
                     unaccounted_ms, usage.majflt, usage.minflt, usage.nivcsw,
                     usage.process_page_faults, usage.thread_context_switches);
        if (config_.trace_steps) cycle_log_.flush();
    };
    const auto trace_wide_turn = [&](std::size_t decode_lanes, unsigned rows, const char* result) {
        if (round.wide_verify.rows == 0U || decode_lanes < 2U || !speculative_replay_trace()) return;
        const auto bucket = WideVerifyPlan{WideVerifyPlan::max_rows}.lane_bucket(static_cast<unsigned>(decode_lanes));
        std::fprintf(stderr,
            "strix-speculative-replay/v1 route=speculative_wide_round width=%u rows=%u lanes=%zu epoch=%llu "
            "result=%s foreground=%u prepared_miss=%u startup=%u turn=%llu\n",
            bucket, rows, decode_lanes, static_cast<unsigned long long>(serve::launch_epoch()), result,
            unsigned{work.round_foreground}, unsigned{work.round_frontier_miss},
            unsigned{startup_trial != nullptr}, static_cast<unsigned long long>(steps_));
    };
    const auto trace = [&](std::size_t decode_lanes, double decode_ms) {
        if (timing) {
            timing->lanes = decode_lanes;
            timing->native_lanes = spec_lanes;
            timing->prompt_rows = prompt_rows + rider_rows;
        }
        if (decode_lanes != 0U)
            backend_.trace_decode_round(steps_, run.empty() ? CohortVerifyWork{} : work, spec_lanes, spec_physical);
        if (!config_.trace_steps) return;
        const double end = now_ms();
        std::size_t waiting = 0;
        for (const auto& s : step_lanes) waiting += s.prompt ? 1U : 0U;
        std::fprintf(stderr,
                     "cohort-trace step %llu start_ms %.3f idle_ms %.3f prompt_rows %llu prompt_ms %.3f decode_lanes %zu "
                     "decode_ms %.3f step_ms %.3f prompts_waiting %zu debt_ms %.3f mixed_prompt_rows %u grouped_members %zu mixed_prompt_members %zu "
                     "prefill_calls_total %llu waiting_prompt_rows %llu prefill_reason %s token_room %u held_prefill_rows %u "
                     "head_eligible_rows %llu gap_target_ms %.3f elapsed_since_emit_ms %.3f\n",
                     static_cast<unsigned long long>(steps_), step_start_ms,
                     last_step_end_ms_ > 0.0 ? step_start_ms - last_step_end_ms_ : 0.0,
                     static_cast<unsigned long long>(prompt_rows), prompt_ms, decode_lanes, decode_ms,
                     end - step_start_ms, waiting, planner_.debt_ms(), rider_rows, group.size() > 1U ? group.size() : 0U, riders.size(),
                     static_cast<unsigned long long>(prefill_passes_),
                     static_cast<unsigned long long>(waiting_prompt_rows),
                     riders.empty() ? prefill_reason : "co-forward", prompt_room, held_rows,
                     static_cast<unsigned long long>(head_eligible_rows),
                     gap_bounded ? config_.prompt_gap_ms : gap_target, elapsed_since_emit);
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
                fail_lanes(rider_run, "prefill", ex.what(), retryable_failure(ex));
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
    if (run.empty() && windows_waiting && !windows_alone_done) serve_windows_alone();
    if (run.empty()) {
        end_lane_select(spec_ms);
        planner_.account(prompt_ms, spec_ms, 0.0, prompt_rows);
        trace(spec_lanes, spec_ms);
        trace_wide_turn(spec_lanes, spec_physical, "plain:split");
        receipt.forwards = static_cast<std::uint32_t>(spec_lanes) + (co_forward ? std::max(1U, work.passes) : 0U);
        write_receipt(static_cast<std::uint32_t>(spec_lanes), spec_physical + (co_forward ? rider_rows : 0U), 0.0, 0.0);
        for (auto& [l, error] : done) finish(*l, std::move(error));
        return;
    }
    const std::size_t n = run.size();
    const auto width = static_cast<std::uint32_t>(n);
    const auto wide_bucket = round.wide_verify.lane_bucket(width);
    const bool has_sampler = std::ranges::any_of(run, [](const Lane* lane) { return lane->sampler != nullptr; });
    const bool wide_scores = !has_sampler || wide_score_storage;
    const bool selection_anchors =
        std::ranges::any_of(run, [](const Lane* lane) { return lane->request.selection != nullptr; });
    const bool wide_eligible = wide_bucket != 0U && (prompt_rows == 0U || !co_forward) && riders.empty() && wide_scores &&
        (!selection_anchors || wide_selection_lanes(run, [](const Lane* lane) -> const Lane& { return *lane; })) &&
        std::ranges::all_of(run, [&](const Lane* lane) { return wide_drafter(*lane); });
    // STRIX_SERVE_WIDE_ARBITER: an eligible round takes the wide route only while its realized yield is at least the
    // narrow route's at this key; startup trials keep the incumbent (wide whenever eligible).
    // Context class of the wide keys (mean lane position): the route arbiter and the wide live price share it.
    std::size_t wide_context = wide_context_ends.size();
    if (wide_eligible) {
        std::uint64_t context_sum = 0U;
        for (const Lane* lane : run) context_sum += lane->position;
        wide_context = wide_context_class(context_sum / n);
    }
    WideRouteArbiter* wide_route = nullptr;
    if (wide_eligible && !startup_trial && config_.wide_route_arbiter)
        wide_route = &round.wide_route[{wide_context, width}];
    // Shape needs full-depth live lanes. Check the structural rooms before
    // choosing wide so short tails keep the ordinary depth planner.
    bool shape_whole = true;
    if (wide_eligible && shaped) {
        auto& shape_lanes = round.shape_lanes;
        shape_lanes.clear();
        for (std::size_t k = 0; k < n; ++k)
            shape_lanes.push_back({decode_ids[k], fixed_room(*run[k], decode_ids[k]), true});
        const auto shape = FixedSpecRound::capture(shape_lanes, {.plan_rows = round.wide_verify.rows,
            .verify_budget = batch_speculate ? joint_rows : 0U,
            .physical_rows = backend_.max_batch_verify_rows(), .resident_drafts = true, .full_depth = true});
        shape_whole = shape.valid();
        if (round.shape_width != width || round.shape_reason != shape.reason) {
            round.shape_width = width;
            round.shape_reason = shape.reason;
            std::fprintf(stderr, "%s\n", FixedSpecRound::shape_receipt(shape, width).c_str());
        }
    }
    const bool wide_round = wide_eligible && shape_whole &&
        (wide_route == nullptr || wide_route->take_wide(wide_route_probe_period()));
    const bool startup_policy = (round.startup_pricing || (wide_round && !startup_trial)) && width > 1U;
    std::size_t startup_context_band = 0U;
    spec::MeasuredRoundDepth* startup_cost = nullptr;
    const bool settled_cohort = startup_policy && external_queued == 0U && waiting_.empty() &&
        std::ranges::none_of(lanes_, [](const auto& lane) { return lane && lane->prompt_left() != 0U; });
    if ((settled_cohort || startup_trial) && prompt_rows == 0U && riders.empty() &&
        std::ranges::all_of(run, [](const Lane* lane) { return !lane->sampler && !lane->request.selection; })) {
        const auto context = (*std::ranges::max_element(run, {}, [](const Lane* lane) { return lane->position; }))->position;
        startup_context_band = spec::context_bin(context);
        const auto found = round.startup_costs.find({width, startup_context_band});
        if (found != round.startup_costs.end()) startup_cost = &found->second;
    }
    const auto decode_cap = decode_tokens - spec_physical;
    const auto native_verify_rows = adaptive_geometry
        ? backend_.limit_verify_rows(static_cast<std::uint32_t>(n),
            std::min({backend_.rows_per_round(), backend_.max_round_verify_rows(), decode_cap})) : 0U;
    const bool priced_depth = cost_controlled && batch_speculate;
    const bool model_round = round_proposer && (priced_depth || (startup_trial && startup_trial->work_pricing));
    const auto& calibration = round.round_work_calibration;
    const auto band = std::ranges::lower_bound(calibration, n, {}, &RoundWorkCalibration::last_width);
    const bool calibrated_round = band != calibration.end() && band->first_width <= n && ordinary_batch_policy &&
        batch_speculate && backend_.max_batch_verify_rows() > 1U && !any_ride && riders.empty() &&
        std::ranges::all_of(run, [](const Lane* lane) {
            return !lane->sampler && !lane->request.selection;
        });
    const bool physical_work = round.round_work_pricing && width >= 2U && width <= max_round_work_width;
    const bool frozen_work = physical_work && !calibrated_round;
    const bool full_round_price = !startup_trial && (model_round || calibrated_round || startup_policy);
    const bool adaptive = !startup_trial && (startup_policy || priced_depth || calibrated_round ||
        (!cost_controlled && adaptive_geometry && riders.empty() &&
        (batch_speculate || (!batch_policy && !speculate && native_verify_rows > n &&
                             backend_.device_drafts() && backend_.proposes_in_round()))));
    auto& demands = round.demands;
    demands.resize(n);
    const auto draft_begin = stamp();
    if (timing) timing->proposal_start = CohortHostStep::now();
    const bool calibrate_mixed = !cost_controlled && !adaptive && config_.price_mixed_rows && n > 1U && riders.empty();
    const bool price_mixed = calibrate_mixed || (!cost_controlled && schedule && schedule->mixed_cost);
    const auto ordinary_rows = co_forward ? mixed_budget
        : batch_speculate ? joint_rows : adaptive && !startup_policy ? native_verify_rows
                                                                    : std::min(backend_.rows_per_round(), decode_cap);
    const auto samples_draft_window = [&](const Lane* lane) {
        return lane->sampled_drafts &&
            (!batch_speculate || !config_.batch_coupled_drafts_only || lane->sampler->coupled());
    };
    const auto scored_rows = backend_.max_scored_verify_rows();
    // A native co-forward has a separate compact score budget, below.
    const bool resident_mixed_scores = co_forward && !phase_programs;
    const bool retain_mixed_scores = resident_mixed_scores || scored_rows == 0U || n < scored_rows;
    const auto backend_rows = !wide_round && !co_forward && scored_rows != 0U && retain_mixed_scores && n > 1U &&
        max_draft_for_live(config_, live_lanes) != 0U && std::ranges::any_of(run, samples_draft_window)
        ? std::min(scored_rows, ordinary_rows) : ordinary_rows;
    const auto batch_rows = config_.uniform_verify_windows
        ? std::min(backend_rows, backend_.max_batch_verify_rows()) : 0U;
    const bool uniform = batch_rows >= n;
    // Pricing decides which rows to buy within the admitted geometry. It cannot
    // reopen a depth that the live-width policy declined or that no pass can fit.
    auto verify_budget = uniform ? batch_rows : backend_rows - std::min(backend_rows, rider_rows);
    if (co_forward && phase_programs) verify_budget = std::min(verify_budget, decode_cap);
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
    if (phase_programs && co_forward && scored_rows >= width && std::ranges::any_of(run, samples_draft_window))
        verify_budget = std::min(verify_budget, scored_rows);
    if (!co_forward || phase_programs) verify_budget = backend_.limit_verify_rows(width, verify_budget);
    const auto regime_lanes = (startup_trial || co_forward || !riders.empty()) ? std::span<const std::uint32_t>{}
        : std::span<const std::uint32_t>(decode_ids);
    verify_budget = backend_.decode_round_rows(regime_lanes, verify_budget);
    verify_budget = config_.slot_draft_gate.limit_rows(std::max(live_lanes, width), width, verify_budget);
    const auto spare = verify_budget > width ? verify_budget - width : 0U;
    // The adaptive policy reserves the anchors itself and buys depth within
    // the same spare rows, so it starts from the configured maximum.
    // STRIX_SERVE_FIXED_DEPTH: every live lane is offered K; only structural limits cap it (no live-width table).
    const bool fixed_serve = FixedServeDepth::applies(
        FixedServeDepth::active(static_cast<std::uint32_t>(width), config_.fixed_depth_rows), startup_trial != nullptr,
        wide_round, adaptive, batch_speculate, static_cast<std::uint32_t>(width), config_.exact_schedule);
    auto draft_cap = std::min((adaptive && !full_round_price && !priced_depth) || model_round || fixed_serve
        ? config_.max_draft : std::min(config_.max_draft, backend_.draft_cap_by_width(regime_lanes,
            max_draft_for_live(config_, live_lanes))), spare);
    if (wide_round && batch_speculate)
        draft_cap = std::min({config_.max_draft, WideVerifyPlan::max_drafts, spare});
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
    if (scalar_plain_round || fixed_cohort || (co_forward && !mixed_windows) || (admission_first && hold_round_drafts))
        draft_cap = 0U;
    if (uniform) draft_cap = std::min(draft_cap, batch_rows / static_cast<std::uint32_t>(n) - 1U);
    if (schedule && schedule->draft_cap) draft_cap = std::min(draft_cap, *schedule->draft_cap);
    const auto physical = backend_.max_batch_verify_rows();
    if (startup_trial) {
        draft_cap = width == startup_trial->width && batch_speculate && prompt_rows == 0U && riders.empty()
            ? std::min({draft_cap, startup_trial->depth, spec::round_depth_limit(width, verify_budget, physical)}) : 0U;
    }
    draft_cap = std::min(draft_cap, backend_.bind_decode_round(regime_lanes, draft_cap, spare));
    const bool bound_depth = backend_.uses_bound_decode_depth();
    // The structural cap is final here; a price below may only pick a depth, or plain under the live loss guard
    // (speculation_grant.hpp). Wide rounds keep their measured wide decision: never floored.
    const auto fixed_cap = fixed_serve
        ? FixedServeDepth::offer(draft_cap, spec::round_depth_limit(width, verify_budget, physical)) : 0U;
    const auto spec_floor = speculation_floor({.enabled = step_scratch_->speculation_floor,
        .exact_schedule = config_.exact_schedule, .startup_trial = startup_trial != nullptr,
        .width = static_cast<std::uint32_t>(width), .cap = wide_round ? 0U : draft_cap});
    bool spec_floored = false;
    bool floor_priced_shape = false;  // the floored shape is a priced candidate (learned under its own key)
    std::optional<SpeculationFloorGuard::Decision> floor_decision;
    SpeculationFloorGuard* floor_guard = nullptr;
    std::uint32_t floor_band = 0U;
    // One guard decision per round, taken only where a price chose plain and the floor could draft. The key is the
    // live width and the context band; a plain probe is asked only of a round that can give a plain sample.
    const auto floor_grants = [&]() {
        if (spec_floor == 0U) return false;
        if (!floor_decision) {
            const auto context = (*std::ranges::max_element(run, {}, [](const Lane* lane) { return lane->position; }))->position;
            floor_band = static_cast<std::uint32_t>(spec::context_bin(context));
            floor_guard = &speculation_floor_guard(round.floor_guards, {.width = width, .band = floor_band});
            floor_decision = floor_guard->decide(prompt_rows == 0U && riders.empty() && !windows_alone_ran && !windows_waiting);
        }
        return *floor_decision == SpeculationFloorGuard::Decision::floor;
    };
    spec::RoundDepth* depth_policy = nullptr;
    spec::RoundDepth::Choice depth_choice{};
    spec::MeasuredRoundWidth* measured_width = nullptr;
    spec::MeasuredRoundDepth* measured_depth = nullptr;
    spec::RoundWorkHistory* round_work = nullptr;
    MeasuredRoundWorkBand work_band;
    // The class is that of the MEAN lane context (the attention work is the
    // sum of the contexts), so one long lane does not reprice the cohort.
    // Past the last class end it is the last class + 1 (live prices only).
    // An unpriced bucket uses the nearest priced class, lower first; with no
    // quote at all the round keeps the reference policy (K granted) and the
    // live price below learns from it.
    if (!wide_round) wide_context = wide_context_ends.size();
    bool wide_priced = false;
    if (wide_round) {
        const auto classes = round.wide_work_prices.size();
        const auto top = std::min(wide_context, classes - 1U);
        for (std::size_t distance = 0U; distance < classes && !wide_priced; ++distance) {
            for (const bool lower : {true, false}) {
                if (wide_priced || (lower ? distance > top : distance == 0U || top + distance >= classes)) continue;
                const auto& prices = round.wide_work_prices[lower ? top - distance : top + distance];
                const auto quote = prices.find(wide_bucket);
                if (quote == prices.end()) continue;
                work_band = {quote->second.plain_ms, quote->second.drafts, 0.0};
                wide_priced = true;
            }
        }
    }
    spec::MeasuredRoundDepth::Choice measured_choice{};
    std::uint32_t priced_cap = 0U;
    if (fixed_serve) {
        // The reference rule: no cost gate, no floor, no chooser. The rooms below apply the per-lane limits.
        priced_cap = fixed_cap;
        draft_cap = fixed_cap;
        lane_cost_reason = "fixed-depth";
    } else if (adaptive) {
        // One anchor per lane is reserved before buying any drafts. A partial
        // layer spends at most the remaining budget, in rotating lane order.
        const auto cap = std::min({draft_cap, physical - 1U, spare / width + (spare % width != 0U)});
        const auto single = std::min(cap, physical > width ? physical / width - 1U : 0U);
        std::uint64_t context = 0U;
        for (const Lane* lane : run) context = std::max(context, lane->position);
        if (startup_policy) {
            priced_cap = std::min(draft_cap, spec::round_depth_limit(width, verify_budget, physical));
            lane_cost_reason = startup_cost || work_band.plain_ms > 0.0 ? "startup-plain" : "startup-unpriced";
            if (batch_speculate && !wide_round) measured_depth = startup_cost;
        } else if (full_round_price) {
            // Calibrated rounds can buy ragged prefixes. Each candidate is
            // checked against the aggregate row budget before it is priced.
            const auto limit = calibrated_round ? physical - 1U : spec::round_depth_limit(width, verify_budget, physical);
            priced_cap = std::min(draft_cap, limit);
            if (!any_ride && riders.empty()) {
                if (!backend_.round_costs_)
                    backend_.round_costs_ = std::make_shared<CohortRoundCosts>();
                const CohortRoundCosts::Width key{weight_turn_route_ ? weight_turn_route_ : "", width};
                const auto bin = spec::context_bin(context);
                if (config_.deterministic_mixed_rounds) {
                    round_work = &backend_.round_costs_->work[{key, bin, physical, verify_budget}];
                    if (frozen_work && bin == round.startup_work_context)
                        work_band = find_startup_work_band(round.startup_work_prices, width);
                } else {
                    measured_width = &backend_.round_costs_->measured[key];
                    measured_depth = &measured_width->contexts[bin];
                }
            }
        } else if (priced_depth) {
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
                depth_choice = depth_policy->choose(prompt_rows == 0U && !any_ride, 1.0, legal_depth, false);
                lane_cost_reason = depth_choice.probe ? "probe" : depth_choice.depth == 0U ? "plain-wins" : "draft-wins";
            }
        } else if (cap != 0U) {
            const StepScratch::DepthKey key{n, spec::context_bin(context), verify_budget, physical, cap};
            if (round.last_depth_key != key) {
                round.last_depth_policy = &round.draft_depths.try_emplace(key, cap, single).first->second;
                round.last_depth_key = key;
            }
            depth_policy = round.last_depth_policy;
            depth_choice = config_.qualified_schedules ? depth_policy->choose_cached(prompt_rows == 0U)
                                                       : depth_policy->choose(prompt_rows == 0U);
        }
        // A priced plain drafts at the floor (and is observed as that depth); a probe runs as asked (the plain arm
        // must be measured, or no deeper depth is ever priced against it); no room stays plain.
        if (!full_round_price && depth_policy && floors_depth_choice(depth_choice.depth, depth_choice.probe, spec_floor) &&
            floor_grants()) {
            depth_choice = {.depth = spec_floor};
            spec_floored = true;
        }
        // A full-round price without a quote (queued arrivals, prefill turns, an unsampled width or context band)
        // drafts at the floor depth instead of staying plain; the rooms below keep every structural limit.
        const bool round_priced = measured_depth || round_work || wide_round || work_band.plain_ms > 0.0;
        draft_cap = full_round_price ? (round_priced ? priced_cap
                                        : priced_cap != 0U && floor_grants() ? std::min(priced_cap, spec_floor) : 0U)
                                     : depth_choice.depth;
    } else if (spec_floor != 0U && batch_policy && !cost_controlled && draft_cap != 0U) {
        // An unpriced batched width (a legacy policy below kAdaptiveDraftMinLanes lanes) drafts at its structural cap.
        // The floor keeps both live selectors off for it (lane select above, round arms below), so the floor guard is
        // its live exit: a granted round is a floored sample at that depth, a plain probe or a suspension runs plain.
        if (floor_grants()) spec_floored = true;
        else draft_cap = 0U;
    }
    // Round arms (CohortConfig::round_arms): 0 = drafts (device + context), 1 = context only, 2 = off.
    const bool device_on = !block_offers && lane_speculation.dual_sam.mode != spec::SamMode::standalone &&
                           backend_.device_drafts();
    bool any_context = false;
    for (const Lane* l : run) any_context = any_context || l->drafter != nullptr;
    std::size_t round_kind = 0, round_arm = spec::ArmSelector::kNone;
    RoundRegime* regime = nullptr;
    RoundRegime::MixedCosts* mixed_costs = nullptr;
    // The batch selector owns these two arms. A nested source selector can
    // turn its draft probe into a plain round or switch its incumbent midway.
    // Under the speculation floor the live wall clock does not pick the "off" arm either.
    const bool select_arm = !cost_controlled && !adaptive && !schedule && config_.round_arms.enabled &&
                            n >= std::max(config_.round_arms.min_lanes, 2U) &&
                            !(batch_policy && lane_speculation.select_by_live) && spec_floor == 0U;
    const bool observe_plain = calibrate_mixed && batch_available;
    if ((observe_plain || ((calibrate_mixed || select_arm) && draft_cap != 0U)) && (device_on || any_context)) {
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
        if (calibrate_mixed && config_.learn_cost) {
            std::uint64_t context = 0;
            for (const Lane* l : run) context = std::max(context, l->position);
            mixed_costs = &regime->prices({n, spec::context_bin(context), verify_budget, physical},
                                          config_.prior.measured_verify_ms);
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
    const bool device_draft_allowed = config_.device_draft_max_live == 0U || live_lanes <= config_.device_draft_max_live;
    const bool drafts_on_device = device_on && round_kind == 0U && device_draft_allowed;
    const bool balance = config_.balance_verify_windows && balanced_width(n) && riders.empty() && !prompt_rows;
    if (balance) {
        if (round.window_prices.size() <= n) round.window_prices.resize(n + 1U);
        if (drafts_on_device && draft_cap) {
            const bool fresh = std::any_of(run.begin(), run.end(), [](const auto* l) { return l->result.ids.size() == 1U; });
            draft_cap = round.window_prices[n].admit(n, uniform ? batch_rows : backend_rows, fresh) ? 1U : 0U;
        }
    }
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
    // A surviving nonzero slot can still use the batched drafter with one
    // decoder left. Bind it at its first grant as in a managed wide round.
    const bool lazy_round_binding = round_proposer &&
        (config_.deterministic_mixed_rounds || admission_first || round.startup_pricing || startup_trial || wide_round) &&
        batch_speculate && (model_round || n == 1U);
    const bool prepare_windows = round.host_pipeline;
    std::size_t lookahead_hits = 0U;
    for (std::size_t k = 0; k < n; ++k) {
        const Lane& l = *run[k];
        auto& temporary = round.decode[k];
        temporary.prepared = nullptr;
        temporary.prepared_delta = 0;
        if (!round.lookahead.empty()) {
            const auto& next = round.lookahead[decode_ids[k]][plan_bank];
            const auto emitted = l.result.ids.size();
            if (next.step == steps_ && next.group.generation == l.order + 1U && emitted >= next.emitted &&
                next.sample.sampler == l.sampler.get()) {
                const auto delta = emitted - next.emitted;
                if (delta < next.group.rows && delta <= next.remaining && delta <= next.room_positions &&
                    l.position == next.group.position + delta) {
                    temporary.prepared = &next;
                    temporary.prepared_delta = delta;
                    ++lookahead_hits;
                }
            }
        }
        const auto* prepared = temporary.prepared;
        const std::uint64_t left = prepared ? prepared->remaining - temporary.prepared_delta
                                            : token_limit(l.request) - l.result.ids.size();
        const std::uint64_t room_pos = prepared ? prepared->room_positions - temporary.prepared_delta
                                                : max_positions - l.position - 1U;
        const bool score_window = samples_draft_window(&l) && (n == 1U ||
            (retain_mixed_scores && backend_.reads_mixed_window_rows()));
        // A host policy owns its draw. Only the ordinary round supplies its draft ids and readable
        // score rows. Keep final-row-only backends and the separate batch speculator on one row.
        const bool selection_window = !batch_speculate &&
            (!l.request.selection_reads_logits ||
                (backend_.reads_host_window_rows() && (n == 1U || backend_.reads_mixed_window_rows()) &&
                 (scored_rows == 0U || verify_budget <= scored_rows)));
        const bool one_row = (l.request.selection && (!selection_window ||
                                  (!config_.sampled_drafts && l.request.selection->sampled()) || wide_round)) ||
                             (l.sampler && (wide_round || !score_window));
        auto window = backend_.max_window(decode_ids[k]);
        if (co_forward && config_.unified_token_budget && fwd.unified_window_rows != 0U)
            window = std::min(window, fwd.unified_window_rows);
        const auto window_cap = batch_speculate && !mixed_lane_policy
            ? std::min(window, backend_.max_batch_verify_rows()) : window;
        const bool ready = lazy_round_binding || !round_proposer || !batch_speculate || draft_cap == 0U ||
            backend_.round_draft_ready(decode_ids[k], l.position);
        rooms[k] = spec::round_proposal_room({left, room_pos, window_cap, draft_cap, one_row || !ready});
        // A startup trial measures its requested shape. Apply request-level
        // acceptance caps only when spending a quote on live text.
        // A forced fixed depth keeps its K rows (trim=off), so the acceptance cap does not shrink it either; nor does
        // an explicitly requested fixed served round (STRIX_SERVE_FIXED_DEPTH "1" or a program band). The engine's
        // own band keeps the trim it was measured with. A fixed wide round (STRIX_SERVE_FIXED_ROUND) pays its padded
        // bucket whole, so its lanes keep the full depth too (FixedSpecRound::keeps_full_depth), as does a shaped wide round.
        if (!bound_depth && !startup_trial && !(wide_round && shaped) && !FixedServeDepth::bypasses_trim(fixed_serve) &&
            !FixedSpecRound::keeps_full_depth(wide_round) && !l.request.selection &&
            spec::draft::forced_fixed_depth() == 0U)
            rooms[k] = lane_speculation.adaptive_draft.depth(rooms[k], live_lanes, l.adaptive_acceptance,
                                                             &adaptive_ledger_);
        if (wide_round) rooms[k] = std::min(rooms[k], round.wide_verify.draft_room(l.position));
    }
    const auto& work_prior = calibrated_round ? band->prior : config_.prior;
    double work_plain_ms = 0.0;
    const char* wide_reason = nullptr;
    // Fixed-K rounds (STRIX_SPEC_FIXED_DEPTH, default off): K is offered as a candidate and chosen whenever one lane
    // is admitted (its own estimated kept prefix at K >= STRIX_SPEC_FIXED_DEPTH_MIN_ACCEPT); admitted lanes draft
    // min(room, K) rows untrimmed, the others keep their measured prefix. Wide rounds keep their priced band.
    const auto fixed_k = spec::draft::fixed_depth();
    const double fixed_min = fixed_k != 0U ? spec::draft::fixed_depth_min_accept() : 0.0;
    std::uint32_t fixed_round = 0U;
    // Admission reads rooms[k] before the draft cap clamps it; the planner re-evaluates the rooms afterwards.
    if (fixed_k != 0U && !wide_round)
        for (std::size_t k = 0; k < n && fixed_round == 0U; ++k)
            if (fixed_lane_prefix({run[k]->tried, run[k]->kept}, rooms[k], fixed_k, fixed_min, config_.accept_prior,
                                  std::max(1.0, config_.accept_weight)).depth != 0U)
                fixed_round = fixed_k;
    // Priced fixed depth (STRIX_SPEC_FIXED_DEPTH_PRICED): K stays offered (candidate ladder) but no chooser forces it.
    const auto forced_round = spec::draft::forced_fixed_depth(fixed_round, spec::draft::fixed_depth_priced());
    if (full_round_price && !fixed_serve) {
        const bool idle_width = measured_width && prompt_rows == 0U;
        if (idle_width) measured_width->probes.advance();
        const bool probe = idle_width && measured_width->probe_ready();
        const double prior_weight = std::max(1.0, config_.accept_weight);
        auto& candidates = round.depth_candidates;
        candidates.clear();
        // STRIX_SERVE_FIXED_ROUND: the full depth for every lane every round, whatever the startup quote says.
        const bool fixed_wide_round = wide_round && FixedSpecRound::active();
        if (wide_round) {
            const auto* quote = fixed_wide_round || work_band.drafts.empty() ? nullptr : &work_band.drafts.front();
            const auto depth = quote ? quote->depth : std::min(draft_cap, WideVerifyPlan::max_drafts);
            if (depth != 0U && (!quote || (quote->verify_rows == wide_bucket && quote->verify_passes == 1U))) {
                for (auto& room : rooms) room = std::min(room, depth);
                spec::cap_round_proposal_rooms(rooms, round.bounded_rooms, spare, decode_passes_ % n);
                spec::MeasuredRoundDepth::Candidate candidate{{depth, 0U, 0U}, static_cast<double>(width), 1U, wide_bucket};
                for (std::size_t k = 0; k < n; ++k) {
                    const auto& lane = *run[k];
                    const auto room = rooms[k];
                    candidate.shape.draft_lanes += room != 0U;
                    candidate.shape.draft_rows += room;
                    candidate.expected += measured_proposal_prefix({lane.tried, lane.kept}, room,
                        config_.accept_prior, prior_weight).accepted;
                }
                if (candidate.shape.draft_rows != 0U) candidates.push_back(candidate);
            }
        } else if (!wide_round && ((round_work && (!frozen_work || !work_band.drafts.empty())) ||
            (measured_depth && measured_depth->plain_ms() > 0.0 && (probe || measured_depth->has_draft_prices())))) {
            const auto max_room = *std::ranges::max_element(rooms);
            for (std::uint32_t depth = 1U; depth <= max_room;
                 depth = next_candidate_depth(depth, max_room, calibrated_round || startup_policy, fixed_round)) {
                spec::MeasuredRoundDepth::Candidate candidate{{}, static_cast<double>(width)};
                constexpr std::uint64_t acceptance_scale = 1U << 20U;
                std::uint64_t accepted_units = 0U;
                for (std::size_t k = 0; k < n; ++k) {
                    const auto& lane = *run[k];
                    const auto prefix = served_proposal_prefix({lane.tried, lane.kept}, std::min(rooms[k], depth),
                        config_.accept_prior, prior_weight, depth == fixed_round ? fixed_round : 0U, fixed_min);
                    candidate.shape.depth = std::max(candidate.shape.depth, prefix.depth);
                    candidate.shape.draft_lanes += prefix.depth > 0U ? 1U : 0U;
                    candidate.shape.draft_rows += prefix.depth;
                    if (round_work) {
                        accepted_units += static_cast<std::uint64_t>(prefix.accepted * acceptance_scale + 0.5);
                    } else {
                        candidate.expected += prefix.accepted;
                    }
                }
                if (round_work) {
                    if (calibrated_round && candidate.shape.draft_rows > spare) break;
                    candidate.expected += static_cast<double>(accepted_units) / acceptance_scale;
                    candidate.verify_passes = round_verify_pass_bound(width, candidate.shape, physical);
                    if (physical_work)
                        candidate.verify_rows = round_verify_physical_rows(width, candidate.shape, physical,
                                                                          candidate.verify_passes);
                }
                if (candidate.shape.depth != 0U &&
                    (candidates.empty() || candidates.back().shape != candidate.shape ||
                     candidates.back().verify_passes != candidate.verify_passes ||
                     candidates.back().verify_rows != candidate.verify_rows))
                    candidates.push_back(candidate);
                if (depth == max_room) break;
            }
        }
        if (wide_round) {
            // Steady price + the foreground surcharge for the lanes that will
            // draft in the foreground, spread over the rounds that repay it.
            // Served rounds replace either side of the startup quote. With no
            // quote K is granted; a declined K is retried with backoff.
            auto& live = round.wide_live[{wide_context, width}];
            work_plain_ms = live.priced() ? live.plain_ms : work_band.plain_ms;
            if (!candidates.empty()) {
                const auto& candidate = candidates.front();
                std::array<RoundWorkQuote, 1> quote{wide_priced ? work_band.drafts.front()
                    : RoundWorkQuote{candidate.shape.depth, wide_bucket, 1U, 0.0, 0.0}};
                if (live.priced()) quote.front().ms = live.steady_ms;
                std::uint32_t foreground_lanes = 0U;
                double remaining_tokens = 0.0;
                for (std::size_t k = 0; k < n; ++k) {
                    foreground_lanes += rooms[k] != 0U && !run[k]->wide_warm;
                    remaining_tokens += static_cast<double>(token_limit(run[k]->request) - run[k]->result.ids.size());
                }
                const double horizon = foreground_amortising_rounds(remaining_tokens / width, candidate.expected / width);
                const MeasuredRoundWorkBand priced{work_plain_ms, quote,
                    static_cast<double>(foreground_lanes) / width / horizon};
                if (fixed_wide_round) {
                    measured_choice = {candidate.shape, false, 0.0, candidate.expected};
                    wide_reason = "wide-fixed";
                } else if (!(work_plain_ms > 0.0) || !(quote.front().ms > 0.0)) {
                    measured_choice = {candidate.shape, false, 0.0, candidate.expected};
                    wide_reason = "wide-default";
                } else {
                    measured_choice = choose_round_work({}, work_prior, width, 1U, candidates, false, 0.0, &priced, 0U);
                    if (measured_choice.shape.depth != 0U) {
                        live.won();
                        wide_reason = "wide-wins";
                    } else if (live.probe_due()) {
                        measured_choice = {candidate.shape, true,
                            round_work_quote_ms(quote.front(), priced.foreground_share), candidate.expected};
                        wide_reason = "wide-probe";
                    } else wide_reason = "wide-plain";
                }
                // A granted K (priced or default) re-measures plain now and then.
                // Wide rounds are never floored (their measured decision stands), so the refresh always runs.
                if (!fixed_wide_round && measured_choice.shape.depth != 0U && !measured_choice.probe &&
                    live.plain_refresh_due(wide_plain_refresh_rounds())) {
                    measured_choice = {};
                    wide_reason = "wide-plain-refresh";
                }
                if (speculative_replay_trace())
                    std::fprintf(stderr, "strix-wide-price/v2 decision=%s bucket=%u lanes=%u class=%zu priced=%u "
                        "plain_ms=%.3f steady_ms=%.3f foreground_ms=%.3f foreground_lanes=%u horizon=%.2f "
                        "expected=%.2f live_plain=%u live_steady=%u\n", wide_reason, wide_bucket, width, wide_context,
                        unsigned{wide_priced}, work_plain_ms, quote.front().ms, quote.front().foreground_ms,
                        foreground_lanes, horizon, candidate.expected, live.plain_samples, live.steady_samples);
            }
        } else if (round_work) {
            const auto passes = plan_cohort_passes(width, backend_.decode_rows_per_forward(regime_lanes)).count;
            work_plain_ms = frozen_work ? work_band.plain_ms : plain_round_work_ms(work_prior, width, passes);
            measured_choice = choose_round_work(*round_work, work_prior, width, passes, candidates,
                !calibrated_round && !frozen_work && prompt_rows == 0U && round_work->advance_probe(),
                calibrated_round ? band->verify_row_ms : 0.0, frozen_work ? &work_band : nullptr, fixed_round);
        } else if (measured_depth) {
            measured_choice = measured_depth->choose(width, candidates, probe);
            if (measured_choice.probe) measured_width->probes.start();
        }
        // A priced plain drafts at the floor: the smallest priced candidate (wide: the padded bucket's K, whose rows
        // are paid either way), else the floor depth; every lane with room drafts, without the acceptance trim.
        // The one plain round that measures a regime's plain price first stays plain: without it no deeper depth
        // could ever be priced against plain.
        const bool measures_plain = measured_depth && measured_depth->plain_ms() == 0.0;
        if (measured_choice.shape.depth == 0U && spec_floor != 0U && !measured_choice.probe && !measures_plain &&
            floor_grants()) {
            if (!candidates.empty()) {
                measured_choice = {candidates.front().shape, false, 0.0, candidates.front().expected};
                floor_priced_shape = true;
            } else {
                std::uint32_t lanes = 0U, rows = 0U;
                for (std::size_t k = 0; k < n; ++k) {
                    const auto room = std::min(rooms[k], spec_floor);
                    lanes += room != 0U ? 1U : 0U;
                    rows += room;
                }
                if (rows != 0U) measured_choice.shape = {spec_floor, lanes, rows};
            }
            spec_floored = measured_choice.shape.depth != 0U;
        }
        draft_cap = measured_choice.shape.depth;
        for (std::size_t k = 0; k < n; ++k) {
            const auto& lane = *run[k];
            rooms[k] = wide_round || spec_floored ? std::min(rooms[k], draft_cap)
                : served_proposal_prefix({lane.tried, lane.kept}, std::min(rooms[k], draft_cap), config_.accept_prior,
                                         prior_weight, draft_cap == fixed_round ? fixed_round : 0U, fixed_min).depth;
        }
        // The floored shape is the one the rooms run (the priced candidate was trimmed by acceptance, the rooms are
        // not): a round is learned under a priced key only when the two agree.
        if (spec_floored) {
            spec::MeasuredRoundDepth::Shape ran{};
            for (std::size_t k = 0; k < n; ++k) {
                ran.depth = std::max(ran.depth, rooms[k]);
                ran.draft_lanes += rooms[k] != 0U ? 1U : 0U;
                ran.draft_rows += rooms[k];
            }
            floor_priced_shape = floor_priced_shape && ran == measured_choice.shape;
            measured_choice.shape = ran;
            draft_cap = ran.depth;
            spec_floored = ran.depth != 0U;
        }
        if (round_work) {
            lane_cost_reason = frozen_work && work_plain_ms == 0.0 ? "work-unpriced" :
                measured_choice.probe ? "work-retry" : draft_cap != 0U ? "work-wins" : "work-plain";
        } else if (wide_reason) {
            lane_cost_reason = wide_reason;
        } else if (startup_policy) {
            if (draft_cap != 0U) lane_cost_reason = "startup-draft-wins";
        } else if (!measured_depth) lane_cost_reason = "prompt-rider";
        else if (measured_choice.probe) lane_cost_reason = "probe";
        else if (draft_cap != 0U) lane_cost_reason = "draft-wins";
        else if (measured_width->draft_phase_limited) lane_cost_reason = "draft-phase-limit";
        else if (measured_depth->plain_ms() == 0.0) lane_cost_reason = "measure-plain";
        else if (measured_choice.probe_price_limited) lane_cost_reason = "probe-price-limit";
        else lane_cost_reason = probe ? "plain-wins" : "probe-backoff";
    }
    if (spec_floored) lane_cost_reason = "spec-floor";
    else if (floor_decision) lane_cost_reason = floor_decision_reason(*floor_decision);
    const bool cap_round_proposals = drafts_on_device && backend_.proposes_in_round() &&
        (price_mixed || (co_forward && config_.unified_token_budget));
    const bool dynamic_depth_available = config_.dynamic_draft_depth && !uniform && draft_cap != 0U &&
        backend_.max_batch_verify_rows() > 1U &&
        (drafts_on_device || block_offers) &&
        (wide_round || std::ranges::all_of(run, [](const Lane* lane) { return !lane->sampler || lane->sampler->coupled(); }));
    const bool dynamic_depth = dynamic_depth_available && !priced_depth && !startup_policy && !startup_trial &&
        !fixed_serve;
    // A round that buys its verify rows after drafting (none of the pricers above own its depth) drafts only the
    // depth class priced here from the lanes' accepted prefixes and measured round walls, and verifies every drafted
    // row: no draft is computed to be dropped, no lane window pays a larger owner for a partial depth
    // (round_class_price.hpp). Pure greedy decode rounds with a choice of depth only; off: STRIX_SERVE_ROUND_CLASS_PRICE=0.
    std::optional<RoundClassPrices::Choice> class_choice;
    std::size_t class_band = 0U;
    const bool post_draft_priced = !dynamic_depth && !adaptive && !full_round_price && !fixed_serve && !wide_round &&
        !uniform && !startup_trial && !startup_policy && !price_mixed && !schedule && !bound_depth && fixed_k == 0U &&
        spec::draft::forced_fixed_depth() == 0U;
    const bool pure_greedy_decode = drafts_on_device && !block_offers && !co_forward && !any_ride && riders.empty() &&
        prompt_rows == 0U && !windows_waiting && std::ranges::all_of(run, [](const Lane* lane) {
            return !lane->sampler && !lane->request.selection && !lane->drafter;
        });
    if (config_.round_class_price && round_class_price_enabled() && !config_.exact_schedule && post_draft_priced &&
        pure_greedy_decode && n >= 2U && draft_cap >= 2U && *std::ranges::max_element(rooms) >= 2U) {
        auto& lanes = round.class_lanes;
        lanes.clear();
        std::uint64_t context = 0U;
        for (std::size_t k = 0; k < n; ++k) {
            lanes.push_back({run[k]->tried, run[k]->kept, rooms[k]});
            context = std::max(context, run[k]->position);
        }
        class_band = spec::context_bin(context);
        class_choice = round.class_prices.choose(width, class_band, lanes, config_.accept_prior,
                                                 std::max(1.0, config_.accept_weight));
        for (auto& room : rooms) room = std::min(room, class_choice->depth);
        draft_cap = std::min(draft_cap, class_choice->depth);
        lane_cost_reason = class_choice->reason;
    }
    const auto base_row_cost = fitted_cost(sums_, config_, width);
    auto row_cost = base_row_cost;
    if (schedule && schedule->mixed_cost) row_cost = *schedule->mixed_cost;
    else if (mixed_costs) row_cost = mixed_costs->cost(n, base_row_cost);
    else if (calibrate_mixed) {
        const double plain = base_row_cost.fixed_ms + (base_row_cost.row_ms + base_row_cost.lane_ms) * width;
        row_cost = {plain, 0.0, 0.0, config_.prior.row_ms + config_.prior.draft_row_ms,
                    config_.prior.draft_fixed_ms, base_row_cost.measured_verify_ms};
    }
    for (std::size_t k = 0; k < n; ++k) {
        round.decode[k].copy_first = false;
        round.decode[k].copy_acc.clear();
    }
    const auto lane_copy_eligible = [&](std::size_t k) {
        const Lane& l = *run[k];
        if (!l.drafter || l.sampler || l.request.selection || rooms[k] == 0U) return false;
        const bool cold = cold_lookup_enabled() && l.empty_lookups >= kColdLookups &&
                          (l.empty_lookups - kColdLookups) % kColdProbe != 0U;
        return !cold;
    };
    std::size_t active_copy_lanes = 0U, copy_hits = 0U;
    bool probed_copy_first = false;
    const auto probe_copy_first = [&] {
        probed_copy_first = true;
        active_copy_lanes = 0U;
        copy_hits = 0U;
        for (std::size_t k = 0; k < n; ++k) {
            const auto room = rooms[k];
            if (room == 0U) continue;
            ++active_copy_lanes;
            if (!lane_copy_eligible(k)) continue;
            Lane& l = *run[k];
            double mtp_expected = 0.0, chain_p = 1.0;
            const double w = config_.accept_weight;
            for (std::uint32_t d = 0; d < room; ++d) {
                const double p = w > 0.0 && d < l.tried.size()
                    ? (l.kept[d] + w * config_.accept_prior) / (l.tried[d] + w)
                    : config_.accept_prior;
                mtp_expected += chain_p *= p;
            }
            auto& temp = round.decode[k];
            const auto copy = l.drafter->begin_copy_cycle_view(l.pending, room, temp.copy_acc, config_.min_p,
                                                               mtp_expected, l.request.stop);
            if (!copy.empty()) {
                temp.copy_first = true;
                temp.drafts.assign(copy.begin(), copy.end());
                ++copy_hits;
            }
        }
    };
    const bool apply_slot_gate = config_.slot_draft_gate.enabled && !startup_trial && !wide_round && !fixed_serve &&
                                 forced_round == 0U && draft_cap != 0U && width >= config_.slot_draft_gate.min_lanes;
    round.slot_gate_reprobes.assign(n, std::uint8_t{0U});
    round.slot_gate_warmup.assign(n, std::uint8_t{0U});
    if (apply_slot_gate) {
        if (config_.slot_draft_gate.source_aware && drafts_on_device && !model_round && !block_offers) {
            probe_copy_first();
        }
        round.slot_gate_states.resize(n);
        round.slot_gate_sources.assign(n, SlotDraftSource::device_draft);
        for (std::size_t k = 0; k < n; ++k) {
            round.slot_gate_states[k] = &run[k]->slot_draft_gate;
            const SlotDraftSource src = config_.slot_draft_gate.source_aware && !block_offers &&
                    (round.decode[k].copy_first ||
                     (!drafts_on_device && run[k]->drafter != nullptr && !run[k]->sampler && !run[k]->request.selection))
                ? SlotDraftSource::lookup
                : SlotDraftSource::device_draft;
            round.slot_gate_sources[k] = src;
            if (rooms[k] != 0U && run[k]->slot_draft_gate.warming_up(config_.slot_draft_gate, src))
                round.slot_gate_warmup[k] = 1U;
        }
        SlotDraftGateLiveCost live_cost;
        if (mixed_costs != nullptr) {
            if (n != 0U && n <= mixed_costs->verify_ms.size() && mixed_costs->verify_ms[n - 1U] > 0.0)
                live_cost.plain_ms = mixed_costs->verify_ms[n - 1U];
            live_cost.extra_row_ms = mixed_costs->row_ms;
            live_cost.proposal_ms = mixed_costs->proposal_ms;
        }
        const bool use_measured = !config_.exact_schedule && !config_.deterministic_mixed_rounds;
        const auto gate_price = resolve_slot_draft_gate_price(config_.slot_draft_gate, width, row_cost, live_cost,
                                                              use_measured);
        const auto gated = config_.slot_draft_gate.source_aware
            ? round.slot_draft_gate.apply(config_.slot_draft_gate, width, rooms, round.slot_gate_states,
                                          gate_price, round.slot_gate_reprobes, round.slot_gate_sources)
            : round.slot_draft_gate.apply(config_.slot_draft_gate, width, rooms, round.slot_gate_states,
                                          gate_price, round.slot_gate_reprobes);
        slot_gate_admitted_ += gated.admitted;
        slot_gate_gated_ += gated.gated;
        slot_gate_reprobes_ += gated.reprobes;
        if (probed_copy_first) {
            active_copy_lanes = 0U;
            copy_hits = 0U;
            for (std::size_t k = 0; k < n; ++k) {
                auto& temp = round.decode[k];
                if (rooms[k] == 0U) {
                    if (temp.copy_first) {
                        run[k]->drafter->discard_copy_selection();
                        temp.copy_first = false;
                        temp.drafts.clear();
                        temp.copy_acc.clear();
                    }
                    continue;
                }
                ++active_copy_lanes;
                if (temp.copy_first) ++copy_hits;
            }
        }
    }
    if (dynamic_depth) {
        auto& lanes = round.proposal_depth_lanes;
        lanes.clear();
        for (const Lane* lane : run) lanes.push_back({lane->tried, lane->kept, lane->last_draft_depth});
        const bool ragged = config_.ragged_verify && !config_.exact_schedule && !config_.deterministic_mixed_rounds &&
            !forced_round && !fixed_k && !bound_depth && !wide_round && !full_round_price && !spec_floored &&
            !co_forward && riders.empty() && prompt_rows == 0U && !schedule &&
            std::ranges::all_of(run, [](const Lane* lane) { return !lane->sampler && !lane->request.selection; }) &&
            plan_ragged_verify(rooms, lanes, spare, row_cost, base_row_cost.draft_row_ms,
                               config_.accept_prior, config_.accept_weight, decode_passes_);
        if (!ragged)
            round.proposal_depth.plan(rooms, lanes, spare, decode_passes_, row_cost, config_.accept_prior,
                                      config_.accept_weight, forced_round, fixed_min);
        else
            lane_cost_reason = "ragged-verify";
        if (apply_slot_gate) {
            std::uint32_t used_draft_rows = 0U;
            for (const auto r : rooms) used_draft_rows += r;
            for (std::size_t k = 0; k < n && used_draft_rows < spare; ++k) {
                if ((round.slot_gate_reprobes[k] != 0U || round.slot_gate_warmup[k] != 0U) && rooms[k] == 0U) {
                    rooms[k] = 1U;
                    ++used_draft_rows;
                }
            }
        }
    } else if (adaptive || batch_speculate || cap_round_proposals) {
        spec::cap_round_proposal_rooms(rooms, round.bounded_rooms, spare, decode_passes_ % n);
    }
    if (probed_copy_first) {
        active_copy_lanes = 0U;
        copy_hits = 0U;
        for (std::size_t k = 0; k < n; ++k) {
            auto& temp = round.decode[k];
            if (rooms[k] == 0U) {
                if (temp.copy_first) {
                    run[k]->drafter->discard_copy_selection();
                    temp.copy_first = false;
                    temp.drafts.clear();
                    temp.copy_acc.clear();
                }
                continue;
            }
            ++active_copy_lanes;
            if (temp.copy_first) ++copy_hits;
        }
    }
    // Tail round of the fixed depth: the survivors draft the one depth with the best expected tokens per measured
    // round ms (tail_round_depth.hpp); the fixed cap stays the incumbent. Never EXACT (fixed_serve excludes it).
    if (fixed_serve && !uniform && tail_round_depth_enabled() && tail_round(width, fixed_cap, physical) &&
        std::ranges::none_of(run, [](const Lane* lane) { return lane->sampler != nullptr; })) {
        round.tail_quotes.clear();
        if (const auto quoted = round.startup_work_prices.find(width); quoted != round.startup_work_prices.end())
            for (const auto& quote : quoted->second.drafts)
                if (quote.verify_passes == 1U) round.tail_quotes.push_back({quote.verify_rows, quote.ms});
        round.tail_lanes.clear();
        for (const Lane* lane : run) round.tail_lanes.push_back({lane->tried, lane->kept, lane->last_draft_depth});
        const TailRoundPricer pricer{&round.tail_prices, round.tail_quotes, width};
        const auto tail = choose_tail_round_depth(rooms, round.tail_lanes, fixed_cap, pricer, config_.accept_prior,
                                                  config_.accept_weight);
        if (tail.depth != 0U) ++tail_rounds_;
        if (tail.depth != 0U && tail.depth < tail.incumbent) {
            for (auto& room : rooms) room = std::min(room, tail.depth);
            draft_cap = std::min(draft_cap, tail.depth);
            lane_cost_reason = "fixed-depth-tail";
            ++tail_trimmed_;
        }
    }
    const auto grant_proposals = [&] {
        if (!drafts_on_device) return;
        for (std::size_t k = 0; k < n; ++k) {
            auto& lane = *run[k];
            if (rooms[k] == 0U || round.decode[k].copy_first || (lane.sampler && !lane.sampled_drafts)) continue;
            if (lazy_round_binding) {
                if (!lane.round_draft_bound) {
                    backend_.admit_round_draft_lane(decode_ids[k]);
                    lane.round_draft_bound = true;
                }
            }
            if ((lazy_round_binding || wide_round) && !backend_.round_draft_ready(decode_ids[k], lane.position)) {
                rooms[k] = 0U;
                continue;
            }
            proposals.push_back({decode_ids[k], rooms[k], lane.order + 1U, lane.position, lane.pending,
                lane.sampler ? CohortOutput::sampled : CohortOutput::greedy, lane.sampler.get()});
        }
    };
    if (!lazy_round_binding || wide_round) grant_proposals();
    auto& chain_jobs = round.chain_jobs;
    chain_jobs.clear();
    const auto reserve_resident = [&] {
        const auto stop_ids = std::accumulate(run.begin(), run.end(), std::size_t{0},
            [](std::size_t count, const Lane* lane) { return count + lane->request.stop.size(); });
        return backend_.reserve_resident_round(proposals, stop_ids);
    };
    const auto resident_eligible = [&](std::size_t k) {
        const auto& lane = *run[k];
        if ((!has_sampler || wide_round) && lane.drafter && !config_.resident_drafts_with_lookup) return false;
        // A wide round admitted its selection lanes as one-row anchors (rooms[k] == 0): they hold no proposal.
        if (lane.request.selection) return wide_round && rooms[k] == 0U;
        if (!lane.sampler || wide_round) return true;
        return lane.sampled_drafts && lane.sampler->coupled() && !lane.sampler->rng_digest() &&
            lane.sampler->options().force_reject_row == TokenSamplerOptions::forced_rejection_off &&
            device_draft_sampling_enabled(lane.sampler->policy()) && rooms[k] < spec::sampled_window_max_rows &&
            lane.request.stop.size() <= spec::sampled_window_max_stops;
    };
    // Managed drafts run after admission and return before the target starts.
    // The resident path can produce draft inputs inside the verify graph.
    const bool windows_to_merge = windows_waiting && !windows_alone_done && !wide_round;
    // STRIX_SERVE_ROUND_CHAIN: a managed fixed-depth round has no price to wait for; once its shape is settled the
    // proposer chains it with device-resident proposals (no draft readback, no host-built verify rows).
    const auto chains_resident = [&] {
        if (!fixed_serve || wide_round || !model_round || n < 2U) return false;
        auto& windows = round.chain_windows;
        windows.clear();
        for (std::size_t k = 0; k < n; ++k)
            windows.push_back({decode_ids[k], static_cast<std::uint32_t>(rooms[k] + 1U)});
        return backend_.chains_resident_round(windows);
    };
    // Probe unanimous long-anchor lookup copies for eligible lanes. When every active lane in a resident-capable
    // cohort hits copy-first, pre-empt reserve_resident() so the device drafter (e.g. DFlash2) is skipped completely.
    bool unanimous_copy_first = false;
    if (drafts_on_device && !model_round && !block_offers && !proposals.empty() && n > 1U &&
        config_.resident_drafts_with_lookup) {
        bool all_eligible = true;
        bool any_active = false;
        for (std::size_t k = 0; k < n; ++k) {
            if (rooms[k] == 0U) continue;
            any_active = true;
            if (!lane_copy_eligible(k)) {
                all_eligible = false;
                break;
            }
        }
        if (any_active && all_eligible) {
            if (!probed_copy_first) probe_copy_first();
            if (active_copy_lanes != 0U && copy_hits == active_copy_lanes) {
                unanimous_copy_first = true;
                proposals.clear();
            }
        }
    }
    const bool resident_drafts = (!model_round || wide_round || chains_resident()) && dynamic_depth_available &&
        config_.device_greedy_prefix &&
        n > 1U && !proposals.empty() && !windows_to_merge &&
        !(config_.slot_draft_gate.source_aware && probed_copy_first && copy_hits != 0U) &&
        !co_forward && !block_offers && resident_round_inputs_enabled() &&
        resident_round_fits(rooms, physical) &&
        (!has_sampler || wide_round || (backend_.supports_resident_sampled() && backend_.samples_windows_in_round() &&
            std::ranges::any_of(proposals, [](const auto& proposal) { return proposal.sampler != nullptr; }) &&
            envcfg::flag("STRIX_SERVE_RESIDENT_SAMPLED_DRAFTS", true))) &&
        std::ranges::all_of(std::views::iota(std::size_t{0}, n), resident_eligible) && reserve_resident();
    if (probed_copy_first && resident_drafts) {
        for (std::size_t k = 0; k < n; ++k) {
            auto& temp = round.decode[k];
            if (!temp.copy_first) continue;
            run[k]->drafter->discard_copy_selection();
            temp.copy_first = false;
            temp.drafts.clear();
            temp.copy_acc.clear();
        }
        copy_hits = 0U;
    }
    const bool resident_sampled = resident_drafts && has_sampler && !wide_round;
    // A lane leaves this turn with a prepared wide block only if it drafts
    // resident in a wide round now (grant kept, rooms[k] != 0); any other
    // decode turn ends its prepared block. An eager round clears it below.
    for (std::size_t k = 0; k < n; ++k)
        run[k]->wide_warm = wide_round && draft_cap != 0U && rooms[k] != 0U && resident_drafts;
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
    if (wide_round && !resident_drafts && !unanimous_copy_first) {
        proposals.clear();
        std::ranges::fill(rooms, 0U);
    }
    // Check unanimous long-anchor lookup copies BEFORE invoking the device drafter (propose_round / propose)
    // so lanes already satisfied by a stronger context copy do not pay a device drafter forward.
    // Excluded: active resident rounds, forced model rounds, block speculator offers, sampled lanes, and selection policies.
    bool any_copy_first = false;
    if (drafts_on_device && !resident_drafts && !model_round && !block_offers) {
        if (!probed_copy_first) probe_copy_first();
        if (copy_hits != 0U) {
            any_copy_first = true;
            for (std::size_t k = 0; k < n; ++k)
                if (round.decode[k].copy_first) run[k]->empty_lookups = 0U;
            // Dense multi-slot round proposers keep copy_first lanes in proposals when any non-copy lane
            // still needs a device draft; copy_first lanes still keep their copy draft without calling
            // propose(). When every active lane hits copy_first, erase all so propose_round is skipped.
            const bool keep_for_round = backend_.propose_round_requires_all_active() && copy_hits < active_copy_lanes;
            if (!proposals.empty() && !keep_for_round) {
                std::erase_if(proposals, [&](const CohortProposal& proposal) {
                    for (std::size_t k = 0; k < n; ++k)
                        if (decode_ids[k] == proposal.lane) return round.decode[k].copy_first;
                    return false;
                });
            }
        }
    }
    const auto prepare_drafts = [&] {
        for (std::size_t k = 0; block_offers && k < n; ++k) {
            auto& temp = round.decode[k];
            temp.offer.reset();
            if ((run[k]->sampler && (!run[k]->sampled_drafts || (!sam_lane && !run[k]->sampler->coupled()) ||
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
        if (lazy_round_binding && !wide_round) grant_proposals();
        if (!resident_drafts && !proposals.empty()) backend_.propose_round(proposals);
    };
    // A few initial samples warm the regime. Regular updates reuse the
    // natural round boundary and do not read a device timer or wait for it.
    const auto sample_mixed = mixed_costs && prompt_rows == 0U &&
        (mixed_costs->rounds < 8U || mixed_costs->rounds % 8U == 0U);
    const auto sample_proposal = sample_mixed && !resident_drafts && !any_copy_first &&
        std::ranges::any_of(rooms, [](auto room) { return room != 0U; });
    const double proposal_begin_ms = sample_proposal ? now_ms() : 0.0;
    const bool time_model_round = startup_trial || (startup_policy && draft_cap != 0U) ||
        (model_round && (!round_work || receipt_on || config_.trace_steps));
    std::optional<exec::GraphCaptureWatch> draft_capture;
    const bool expect_draft = round_work || startup_trial || startup_policy ? draft_cap != 0U : !proposals.empty();
    if (time_model_round && expect_draft) draft_capture.emplace();
    const double measured_draft_begin = draft_capture ? now_ms() : 0.0;
    if (batch_speculate) {
        const auto fail_drafts = [&](const std::exception& ex) {
            fail_lanes(std::span<Lane* const>(run.data(), n), "draft", ex.what(),
                       retryable_failure(ex));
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
        if (!temp.copy_first) drafts.clear();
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
        } else if (temp.copy_first) {
            probabilities = &temp.copy_acc;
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
            if (l.drafter && model_round) {
                // Price the selected model by itself while keeping the
                // singleton lookup context current for a later handover.
                std::vector<double> unused;
                (void)l.drafter->begin_cycle_view(l.pending, {}, 0U, 0U, unused, config_.min_p);
            } else if (l.drafter) {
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
            }
            if ((!l.drafter || model_round) && !device.empty()) {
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
            // Lookup rows already carry the context drafter's own learned probabilities.
            const bool lookup = device_on && d >= device_rows;
            const double p = !lookup && w > 0.0 && d < l.tried.size()
                ? (l.kept[d] + w * claim) / (l.tried[d] + w) : claim;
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
        if (bound_depth || adaptive || dynamic_depth || startup_trial || class_choice)
            demands[k].min_rows = demands[k].max_rows;
        demands[k].accept = accept;
        demands[k].waited_ms = l.waited_ms;
    }
    const bool captured_draft = draft_capture && draft_capture->captured();
    if (draft_capture) receipt.draft_ms = now_ms() - measured_draft_begin;
    draft_capture.reset();
    // Draft premium gate (RoundRegime::plain_ms / drafted_ms): on by default (CohortConfig::draft_premium).
    if (!dynamic_depth && !class_choice && !price_mixed && regime != nullptr && config_.draft_premium && riders.empty()) {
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
    // RUNNING first, but one window stays unbought while a prompt waits (no starvation under draft demand).
    const bool merge_windows = windows_to_merge && !resident_drafts && riders.empty();
    row_limits.rows_per_forward = verify_budget - prompt_windows_.reserve(merge_windows, verify_budget,
                                                                          static_cast<std::uint32_t>(n));
    if (!adaptive && !dynamic_depth && !class_choice && config_.verify_first_device_draft &&
        row_limits.rows_per_forward / 2U >= n) {
        for (std::size_t k = 0; k < n; ++k)
            if (round.decode[k].device_rows != 0U && demands[k].max_rows > 1U) demands[k].min_rows = 2U;
    }
    if (apply_slot_gate && !dynamic_depth) {
        for (std::size_t k = 0; k < n; ++k)
            if (round.slot_gate_reprobes[k] != 0U && demands[k].max_rows > 1U) demands[k].min_rows = 2U;
    }
    row_limits.uniform_windows = uniform;
    row_limits.drain = waiting_.empty() && external_queued == 0U;
    const double proposal_ms = sample_proposal ? now_ms() - proposal_begin_ms : 0.0;
    // The proposal is already paid by either verify choice. The cached price
    // applies before drafting, when the planner can still avoid that work.
    if (price_mixed && !resident_drafts) row_cost.draft_fixed_ms = 0.0;
    if (timing) timing->proposal_end = CohortHostStep::now();
    const auto plan_begin = stamp();
    const RowPlan& rp = round.row_planner.plan(demands, row_cost, row_limits, config_.accept_prior);
    const auto plan_end = stamp();
    if (timing) timing->plan_end = CohortHostStep::now();
    row_plan_ms = millis(plan_end - plan_begin);
    if (!model_round) receipt.draft_ms = millis(plan_end - draft_begin);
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
            groups[k].position = l.position;
        } else {
            const auto output = l.request.resolved_output();
            groups[k] = {demands[k].lane, 1U, output != CohortOutput::greedy, l.order + 1U, l.position, 0U, output};
        }
        groups[k].rows = rows;
        if (timing && groups[k].reads_scores) ++timing->score_lanes;
        groups[k].offset = static_cast<std::uint32_t>(tokens.size());
        groups[k].live_lanes = config_.bind_verify_live_lanes ? live_lanes : 0U;
        if (receipt_on)
            for (std::uint32_t depth = 1; depth < rows; ++depth) receipt.add_draft_depth(depth);
        tokens.push_back(run[k]->pending);
        const auto& drafts = round.decode[k].drafts;
        tokens.insert(tokens.end(), drafts.begin(), drafts.begin() + (rows - 1U));
    }
    // WAITING fills the rest of the same forward: the verify budget left after the running rows.
    const std::size_t window_base = tokens.size();
    bool windows_merged = false;
    if (merge_windows) {
        const auto round_rows = std::min<std::uint64_t>(verify_budget, step_token_cap);
        const std::uint64_t lanes_left = backend_.lanes() > n ? backend_.lanes() - n : 0U;
        if (round_rows > tokens.size() && plan_windows(round_rows - tokens.size(), lanes_left) != 0U) {
            const bool round_drafted = window_base > n;
            stage_windows(groups, tokens);
            ++window_merged_;
            windows_merged = true;
            if (round_drafted) ++window_drafted_;
        } else {
            ++window_nofit_;  // the running rows left no window: progress comes from an alone verify
        }
    }
    // Every waiting window advances every step: alone when it could not ride the round (no spare rows, a wide or
    // resident round, a rider forward). Its wall is prompt time, subtracted from the round below.
    if (windows_waiting && !windows_merged && !windows_alone_done) serve_windows_alone();
    if (co_forward && fill_after_verify) {
        limits.decode_rows = static_cast<std::uint32_t>(tokens.size());
        limits.prompt_row_budget = fwd.rows;
        if (mixed_prompt_admission_ && tokens.size() > n && fwd.unified_verify_rows != 0U)
            limits.terminal_prompts = fwd.unified_verify_rows - std::min(fwd.unified_verify_rows, limits.decode_rows);
        planner_.plan(step_lanes, limits, plan);
        const auto by = youngest_grant(lanes_, plan.prompt, [](const auto& grant) { return grant.lane; });
        for (const auto l : plan.overtaken) charge_lane_overtake(*lanes_[l], config_.overtake_unit, by);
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
    // A phase-program step publishes its riders between its two programs (forward below).
    bool riders_published = false;
    CohortVerifyWork rider_work{};
    const auto fail_forward = [&](const char* what, const std::exception& ex) {
        for (std::size_t k = 0; k < n; ++k)
            if (auto& selection = run[k]->request.selection) selection->discard();
        verification_ = std::move(scratch);
        cleanup_keeping_contract_error([&] { backend_.discard_verify(); });
        // Riders published before the decode program failed keep their committed pieces and published ids: they stay
        // live (one that ended on its first id finishes with `done`); only the decode lanes fail with the round.
        if (!riders_published) {
            std::erase_if(done, [&](const auto& entry) { return std::ranges::find(rider_run, entry.first) != rider_run.end(); });
            run.insert(run.end(), rider_run.begin(), rider_run.end());
        }
        for (const auto& g : wnd.grants) run.push_back(lanes_[g.lane].get());
        wnd.grants.clear();
        fail_lanes(run, what, ex.what(), retryable_failure(ex));
        // Lanes that already finished in this step's speculator pass are not in `run`: finish them as well.
        for (auto& [l, error] : done) finish(*l, std::move(error));
        done.clear();
    };
    const auto verify_stamp = [&] { return time_model_round ? clock_stamp() : stamp(); };
    const auto verify_begin = verify_stamp();
    Clock::duration publish_time{};
    if (timing) {
        timing->verify_start = CohortHostStep::now();
        timing->rows = tokens.size();
        timing->draft_jobs = proposals.size() + chain_jobs.size();
        timing->reused = lookahead_hits;
    }
    const double verify_started_ms = block_offers ? now_ms() : 0.0;
    bool device_prefixes = false;
    auto prepare_next = [&]() noexcept {
        // Prepare the next minimum frontier and the stable lane metadata.
        // On verify windows the selected prefix advances that frontier by
        // a delta checked at reuse. IDs, stops and membership are resolved after commit.
        for (std::size_t k = 0; k < n; ++k) {
            const auto& input = groups[k];
            const auto& l = *run[k];
            const auto emitted = l.result.ids.size() + 1U;
            const auto limit = token_limit(l.request);
            const auto position = input.position + 1U;
            if ((!prepare_windows && input.rows != 1U) || emitted >= limit || position >= max_positions) continue;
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
    // STRIX_SPEC_LAGGED_COMMIT with a lagging backend: a resident greedy round of plain greedy lanes is enqueued before
    // the round still in flight is read; that one is then read, decided and committed (finish_lagged_round) and this
    // step ends. The new round's groups carry this step's committed view; the backend reads positions and anchors from
    // its device-advanced state, checked at commit. A round that cannot lag while one is in flight is not submitted:
    // the in-flight round is read and the next step plans again from the committed lanes.
    if (lag_gate_.enabled() && (lag_queued_ != 0U || backend_.lags_resident_greedy())) {
        const bool lag_shape = backend_.lags_resident_greedy() && backend_.aborts_verify_lanes() &&
            !config_.lane_speculation.enabled && resident_drafts &&
            !resident_sampled && riders.empty() && wnd.grants.empty() && !windows_merged && round.lookahead.empty() &&
            done.empty() && std::ranges::all_of(run, [](const Lane* lane) {
                return !lane->sampler && !lane->request.selection && !lane->speculator && !lane->drafter &&
                    !lane->pass_selects;
            });
        LagBlock block = LagBlock::uncovered;
        if (lag_shape) {
            LagRoundView view;
            view.covered = true;
            view.membership_changes = !waiting_.empty() || external_queued != 0U;
            view.rollback = true;
            view.plan_by_band = backend_.plans_by_context_band();
            for (std::size_t k = 0; k < n; ++k) {
                const Lane& l = *run[k];
                view.stop_tokens = view.stop_tokens || !l.request.stop.empty();
                // Rows of this lane still in flight: an upper bound of what they commit before this round.
                std::uint64_t inflight = 0U;
                for (unsigned q = 0; q < lag_queued_; ++q)
                    for (const auto& member : lag_rounds_[lag_queue_[q]].groups)
                        if (member.lane == groups[k].lane && member.generation == groups[k].generation)
                            inflight += member.rows;
                const auto committed = l.result.ids.size() + inflight;
                const auto limit = token_limit(l.request);
                const auto at = l.position + inflight + 1U;
                const auto left = std::min<std::uint64_t>(limit > committed ? limit - committed : 0U,
                                                          max_positions > at ? max_positions - at : 0U);
                view.min_tokens_left = std::min(view.min_tokens_left,
                                                static_cast<unsigned>(std::min<std::uint64_t>(left, ~0U)));
                view.window_rows = std::max(view.window_rows, groups[k].rows);
                view.plan_last_key = std::max(view.plan_last_key,
                    static_cast<unsigned>(std::min<std::uint64_t>(groups[k].position, ~0U)));
            }
            block = lag_gate_.decide(view);
        }
        if (block != LagBlock::none && lag_queued_ != 0U) {
            if (++lag_blocks_[static_cast<unsigned>(block)] == 1U)
                std::fprintf(stderr, "strix-spec-lagged-commit/v1 block=%s lanes=%zu read=replan\n",
                             lag_block_name(block), n);
            verification_ = std::move(scratch);
            while (lag_queued_ != 0U) finish_lagged_round();
            return;
        }
        if (block == LagBlock::none) {
            const auto slot = lag_gate_.enqueued();
            auto& next = lag_rounds_[slot];
            next.groups.assign(groups.begin(), groups.end());
            // Device-resolved start: behind an unread round the host view of every row is stale; the rows carry
            // placeholders (rows fixed by the plan) and the device resolves them from the unread round's keep.
            if (lag_queued_ != 0U && backend_.resolves_lag_start())
                next.tokens.assign(tokens.size(), kLagPlaceholderId);
            else next.tokens.assign(tokens.begin(), tokens.end());
            next.top.assign(tokens.size(), 0U);
            next.keep.assign(n, 0U);
            next.usable.assign(n, 1U);
            next.stop_ids.resize(n);
            next.stops.resize(n);
            for (std::size_t k = 0; k < n; ++k) {
                next.stop_ids[k] = run[k]->request.stop;
                next.stops[k] = next.stop_ids[k];
            }
            lag_queue_[lag_queued_++] = slot;
            try {
                next.ticket = backend_.submit_resident_greedy(next.groups, next.tokens, next.top, next.stops, next.keep,
                                                              next.usable);
            } catch (const std::exception& ex) {
                // The unread round's lanes are this round's lanes (membership is fixed while a round lags): drop every
                // unread round and fail them; a broken contract is rethrown with nothing queued.
                lag_queued_ = 0U;
                lag_gate_.drop_unread();
                verification_ = std::move(scratch);
                cleanup_keeping_contract_error([&] { backend_.discard_verify(); });
                const std::vector<Lane*> failed(run.begin(), run.end());
                fail_lanes(failed, "verify", ex.what(), retryable_failure(ex));
                finish_lagged_ended();
                if (dynamic_cast<const std::logic_error*>(&ex) != nullptr) throw;
                return;
            }
            verification_ = std::move(scratch);
            if (lag_queued_ > 1U) finish_lagged_round();
            return;
        }
    }
    DecodeOverlap overlap(prepare_next, advance_greedy, timing);
    if (timing) timing->advance_allowed = advance_greedy;
    try {
        auto forward = [&] {
            if (resident_drafts) {
                round.stops.clear();
                for (const Lane* lane : run) round.stops.push_back(lane->request.stop);
                round.greedy_keep.assign(n, 0U);
                round.resident_usable.assign(n, 1U);
                if (resident_sampled)
                    backend_.verify_resident_sampled(groups, tokens, top, round.stops, round.resident_usable);
                else {
                    // STRIX_SPEC_LAGGED_COMMIT: the gate names why this round is read before the next one is enqueued.
                    // Every blocking case reads it now (the synchronous round); the lagged stretch needs a backend
                    // that enqueues from device-resident inputs before the host commit (lags_resident_greedy).
                    if (lag_gate_.enabled()) {
                        LagRoundView view;
                        view.covered = backend_.lags_resident_greedy();
                        view.membership_changes = !waiting_.empty() || external_queued != 0U;
                        view.stop_tokens = std::ranges::any_of(run, [](const Lane* lane) { return !lane->request.stop.empty(); });
                        view.rollback = backend_.aborts_verify_lanes();
                        view.plan_by_band = backend_.plans_by_context_band();
                        for (std::size_t k = 0; k < n; ++k) {
                            const auto emitted = run[k]->result.ids.size() + 1U;
                            const auto limit = token_limit(run[k]->request);
                            view.min_tokens_left = std::min(view.min_tokens_left,
                                static_cast<unsigned>(std::min<std::size_t>(limit > emitted ? limit - emitted : 0U, ~0U)));
                            view.window_rows = std::max(view.window_rows, groups[k].rows);
                view.plan_last_key = std::max(view.plan_last_key,
                    static_cast<unsigned>(std::min<std::uint64_t>(groups[k].position, ~0U)));
                        }
                        const auto block = lag_gate_.decide(view);
                        if (++lag_blocks_[static_cast<unsigned>(block)] == 1U)
                            std::fprintf(stderr, "strix-spec-lagged-commit/v1 block=%s lanes=%zu read=sync\n",
                                         lag_block_name(block), n);
                    }
                    auto ticket = backend_.submit_resident_greedy(groups, tokens, top, round.stops, round.greedy_keep,
                                                                  round.resident_usable);
                    backend_.collect_resident_greedy(ticket);
                    if (lag_gate_.enabled()) {
                        (void)lag_gate_.enqueued();
                        (void)lag_gate_.consumed(ticket.waited);
                    }
                }
                if (std::ranges::any_of(std::views::iota(std::size_t{0}, n), [&](std::size_t k) {
                        return round.resident_usable[k] == 0U || round.resident_usable[k] > groups[k].rows ||
                            (!resident_sampled &&
                                (round.greedy_keep[k] == 0U || round.greedy_keep[k] > round.resident_usable[k]));
                    })) throw std::logic_error("cohort backend: invalid resident proposal prefix");
                device_prefixes = !resident_sampled;
            } else if (riders.empty() || (phase_programs && !backend_.admits_staged_programs(riders, groups, tokens.size()))) {
                // Phase programs run the prompt pieces and the decode rows as two programs in this order (the
                // prompt program never reads a decode lane). The finished prompts' first ids are published between
                // them, so the decode program is not on their first-token path; the device work and its order are
                // those of verify_with_prompts, so every row keeps its bits. A retried forward does not run the
                // published pieces again.
                if (!riders.empty() && !riders_published) {
                    fwd.validate_combined_rows(riders, tokens.size());
                    backend_.verify_with_prompts(riders, {}, {}, {});
                    rider_work = backend_.verify_work();
                    riders_published = true;
                    const auto publish_begin = verify_stamp();
                    advance_riders(t0, config_.timeline ? timeline_now_ms() - t0 : 0.0);
                    publish_time = verify_stamp() - publish_begin;
                }
                if (config_.device_greedy_prefix && n > 1U && tokens.size() > n && wnd.grants.empty() &&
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
        // Both the plain and the overlapped forward (the served route whenever the backend overlaps decode) fail
        // the same way: the windows are this forward's new demand (fresh pages, reset lanes), they fail alone, as
        // a failed prefill would, and the running lanes retry their own rows once without the overlap (a missed
        // continuation is only a lookahead miss: the next step checks its step stamp before reuse).
        try {
            if (round.lookahead.empty())
                forward();
            else
                backend_.with_decode_overlap(overlap, std::ref(forward));
        } catch (const std::logic_error&) {
            throw;
        } catch (const std::exception& ex) {
            if (wnd.grants.empty()) throw;
            cleanup_keeping_contract_error([&] { backend_.discard_verify(); });
            wnd.failed.clear();
            for (const auto& g : wnd.grants) wnd.failed.push_back(lanes_[g.lane].get());
            wnd.grants.clear();
            groups.resize(n);
            tokens.resize(window_base);
            top.assign(tokens.size(), 0U);
            device_prefixes = false;
            fail_lanes(wnd.failed, "prefill", ex.what(), retryable_failure(ex));
            ++window_retried_;
            forward();
        }
        receipt.verify_ms = millis(verify_stamp() - verify_begin - publish_time);
        if (riders.empty() || co_forward) work = backend_.verify_work();
        if (riders_published) {  // the prompt program's passes belong to this step's work
            work.physical_rows += rider_work.physical_rows;
            work.max_pass_rows = std::max(work.max_pass_rows, rider_work.max_pass_rows);
            work.passes += rider_work.passes;
            work.eager += rider_work.eager;
            work.captures += rider_work.captures;
            work.replays += rider_work.replays;
            work.h2d_bytes += rider_work.h2d_bytes;
            work.d2h_bytes += rider_work.d2h_bytes;
            work.d2d_bytes += rider_work.d2d_bytes;
        }
        if (timing) {
            timing->verify_end = CohortHostStep::now();
            timing->passes = work.passes;
            timing->replays = work.replays;
            timing->captures = work.captures;
            timing->h2d_bytes = work.h2d_bytes;
            timing->d2h_bytes = work.d2h_bytes;
            timing->prepared = overlap.prepared();
        }
        if (!riders.empty() && !riders_published) advance_riders(t0, config_.timeline ? timeline_now_ms() - t0 : 0.0);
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
                if (const auto* prepared = round.decode[k].prepared) {
                    auto sample = prepared->sample;
                    sample.position = l.position + 1U;
                    samples.push_back(sample);
                } else {
                    samples.push_back({groups[k].lane, l.sampler.get(), l.position + 1U, 0U, groups[k].generation});
                }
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
                    if (l.request.selection_reads_logits && rows == 1U) {
                        chosen = {selection->select(backend_.read_final_logits(groups[k].lane))};
                    } else {
                        const auto drafts = std::span(tokens).subspan(base + 1U, rows - 1U);
                        auto prefix = walk_mtp_selection(drafts, rows, demands[k].remaining_tokens, l.request.stop,
                            [&](std::size_t row) {
                                if (l.request.selection_reads_logits)
                                    return selection->select(backend_.read_row_logits(groups[k].lane,
                                                                                     static_cast<std::uint32_t>(row)));
                                if (const auto id = selection->select_known(top[base + row], 0U)) return *id;
                                throw MtpSelectionError("greedy window: row " + std::to_string(row) +
                                    " needs host logits; this engine replies with each row's argmax only");
                            });
                        if (prefix.selection_failure) throw MtpSelectionError(*prefix.selection_failure);
                        chosen = std::move(prefix.selected_ids);
                    }
                    receipts[k] = selection->seal();
                    // A staged backend needs the policy's successor, including a replacement on rejection.
                    if (!chosen.empty()) top[base + chosen.size() - 1U] = chosen.back();
                } catch (const MtpSelectionError& error) {
                    selection->discard();
                    picked.refused = std::string("selection: ") + error.what();
                    chosen.clear();
                }
                keep[k] = std::max(can_abort ? 0U : 1U, static_cast<std::uint32_t>(chosen.size()));
            } else {
                std::uint32_t a = 1;  // the pending row is always kept; each draft row equal to the target's choice is too
                if (auto& sampler = l.sampler) {
                    if (const auto decided = backend_.decided_sample_rows(groups[k].lane); !decided.empty()) {
                        a = static_cast<std::uint32_t>(std::min<std::size_t>(rows, decided.size()));
                        std::copy_n(decided.begin(), a, top.begin() + static_cast<std::ptrdiff_t>(base));
                    } else if (const auto* sample = window_result(k)) {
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
    if (timing) timing->decision_end = CohortHostStep::now();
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
            keep.resize(n);
            window_keep(keep, &terminal, top, window_base);
            backend_.commit_selected(keep, terminal);
        } else {
            keep.resize(n);
            window_keep(keep, nullptr, top, window_base);
            backend_.commit_or_abort(keep);
        }
        if (wide_round && startup_trial && resident_drafts) backend_.finish_wide_verify_calibration();
    } catch (const std::logic_error& ex) {  // contract violations stay fatal after the cleanup
        cleanup_keeping_contract_error([&] { fail_forward("commit", ex); });
        throw;
    } catch (const std::exception& ex) {
        fail_forward("commit", ex);
        return;
    }
    // The merged windows are committed: their rows are the lanes' prompt rows; a final piece emits its first id.
    if (!wnd.grants.empty()) {
        advance_windows(top, window_base, now_ms() - receipt.verify_ms, receipt.verify_ms);
        wnd.grants.clear();
    }
    const double commit_ms = millis(stamp() - commit_begin);
    if (timing) timing->commit_end = CohortHostStep::now();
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
    const double decode_ms = now_ms() - t0 - (windows_alone_ms - alone_before_round_ms);
    // A round beside prompt windows (merged rows, or an alone window verify inside its wall) is no price sample.
    // Includes the alone verifies before a wide round: they discarded that round's prepared continuation, so its
    // wall carries a foreground draft that a clean wide price must not learn.
    const bool window_step = windows_merged || windows_alone_ran;
    decode_ms_ += decode_ms;
    ++decode_passes_;
    std::uint32_t total_rows = 0;
    for (std::size_t k = 0; k < n; ++k) total_rows += groups[k].rows;
    rows_ += total_rows;
    // the forward's rows: its prompt rows (riders or merged windows) are priced as rows (the row cost fit)
    const auto window_round_rows = static_cast<std::uint32_t>(tokens.size() - window_base);
    total_rows += rider_rows + window_round_rows;
    // A round that captured a graph prices the capture, not the rows (mixed_why): out of the row fit and the regime walls.
    const bool captured = riders.empty() && work.captures != 0U;
    const bool drafted = total_rows - window_round_rows > static_cast<std::uint32_t>(n);
    if (balance && !captured && !window_step) {
        std::size_t emitted = 0;
        for (std::size_t k = 0; k < n; ++k) emitted += round.decode[k].chosen.size();
        round.window_prices[n].observe(drafted, decode_ms * 0.001, emitted);
    }
    const double target_ms = std::max(0.0, decode_ms - proposal_ms);
    if (class_choice) {
        if (captured || window_step) {
            if (class_choice->probe) round.class_prices.unprobe(width, class_band, class_choice->depth);
        } else {
            round.class_prices.observe(width, class_band, class_choice->depth, decode_ms);
        }
    }
    if (round.wide_verify.rows != 0U && n + spec_lanes >= 2U) {
        const auto* reason = spec_lanes != 0U ? "plain:split" :
            work.wide_result ? work.wide_result :
            wide_bucket == 0U ? "plain:bucket-unavailable" :
            (prompt_rows != 0U && co_forward) || !riders.empty() ? "plain:prompt" :
            !wide_scores ? "plain:score-capacity" :
            wide_eligible && !shape_whole ? round.shape_reason :
            wide_eligible && !wide_round ? "narrow:arbiter" : !wide_round ? "plain:selection" :
            draft_cap == 0U ? (lane_cost_reason ? lane_cost_reason : "plain:no-grant") :
            !resident_drafts ? "plain:resident-admission" : "plain:no-wide-submit";
        trace_wide_turn(n + spec_lanes, total_rows + spec_physical, reason);
    }
    const bool padded_replay = wide_round && resident_drafts && work.round_readbacks != 0U && work.eager == 0U &&
        work.passes == 1U && work.physical_rows == wide_bucket;
    // Served prices: a plain wide-eligible round, or a replayed steady K
    // round in which no lane drafted in the foreground. Captures, foreground
    // entries and repaired frontiers are not steady prices.
    // Prefill turns are excluded: the synchronous prompt work lets the prior
    // successor draft finish outside decode_ms. Keys are the live width.
    if (wide_round && draft_cap != 0U && !padded_replay)
        for (std::size_t k = 0; k < n; ++k) run[k]->wide_warm = false;
    if (wide_round && !startup_trial) {
        const bool clean = !captured && !captured_draft && riders.empty() && prompt_rows == 0U && !window_step;
        const bool wide_drafted = draft_cap != 0U;
        round.wide_live[{wide_context, width}].observe_round(wide_drafted, decode_ms, clean &&
            (!wide_drafted || (padded_replay && work.replays != 0U && !work.round_foreground && !work.round_frontier_miss)));
    }
    if (wide_route != nullptr) {
        std::size_t committed = 0U;
        for (std::size_t k = 0; k < n; ++k) committed += round.decode[k].chosen.size();
        wide_route->observe(wide_round, static_cast<double>(committed), decode_ms,
            !captured && !captured_draft && riders.empty() && prompt_rows == 0U && !window_step);
    }
    if (startup_trial && padded_replay && (work.captures != 0U || work.replays != 0U))
        startup_trial->wide_ready = true;
    else if (startup_trial && wide_bucket != 0U)
        startup_trial->wide_detail = !wide_round ? "not-wide-round" : !resident_drafts ? "resident-drafts-unavailable"
            : work.wide_result && !padded_replay ? work.wide_result
            : work.round_readbacks == 0U ? "no-round-readback" : work.eager != 0U ? "eager-pass"
            : work.passes != 1U ? "multi-pass" : work.physical_rows != wide_bucket ? "bucket-mismatch"
            : "no-capture-no-replay";
    if (startup_trial && width == startup_trial->width && prompt_rows == 0U && riders.empty() && !captured && !window_step &&
        (!startup_trial->work_pricing || (work.physical_rows >= total_rows && work.passes != 0U)) &&
        !captured_draft && (!wide_round || startup_trial->depth == 0U ||
            (padded_replay && work.replays != 0U && !work.round_frontier_miss)) &&
        std::ranges::all_of(groups, [&](const auto& member) {
            return member.rows == startup_trial->depth + 1U;
        })) {
        startup_trial->sample = {width, startup_trial->depth,
            work.physical_rows != 0U ? work.physical_rows : total_rows, std::max(work.passes, 1U),
            wide_round ? wide_context : startup_context_band, decode_ms, receipt.draft_ms, receipt.verify_ms, resident_drafts,
            partial_commit_lanes(keep, groups)};
    }
    // A floored round whose shape was not priced (adaptive depth floor, unquoted round, trimmed candidate) is not a
    // sample of any priced arm; the depth policy and the floor guard observe it below.
    const bool unpriced_floor = spec_floored && !floor_priced_shape;
    if (startup_cost && !wide_round && !fixed_serve && config_.learn_cost && !captured && !captured_draft && !window_step &&
        !unpriced_floor && std::ranges::find(keep, 0U) == keep.end()) {
        // Charge an attempted draft even if the native drafter returned
        // fewer rows. Learn calibrated arms and full-width shapes priced at a
        // covering quote (their first round records their own quote); no blind probes.
        const auto committed = std::accumulate(keep.begin(), keep.end(), 0.0);
        startup_cost->observe(measured_choice.shape, decode_ms, committed);
    }
    // Managed depths price recurring work after graph capture. A declined
    // offer still costs its draft attempt and commits only the plain anchors.
    if (measured_width && measured_depth && !captured_draft && prompt_rows == 0U && riders.empty() && !window_step &&
        !unpriced_floor && std::ranges::find(keep, 0U) == keep.end()) {
        const double committed = std::accumulate(keep.begin(), keep.end(), 0.0);
        measured_width->observe(*measured_depth, width, measured_choice, decode_ms,
                                committed, receipt.draft_ms, captured);
    }
    if (round_work && drafted && prompt_rows == 0U && !window_step &&
        total_rows - width == measured_choice.shape.draft_rows && std::ranges::find(keep, 0U) == keep.end()) {
        const auto committed = std::accumulate(keep.begin(), keep.end(), 0U);
        round_work->observe(measured_choice.shape, committed - width, work.passes, work.physical_rows);
        backend_.round_costs_->new_work = true;
    }
    // A settled unpriced depth needs no more observations.
    if (depth_policy && (priced_depth || !depth_policy->settled()) &&
        (!captured || (priced_depth && draft_cap != 0U)) &&
        prompt_rows == 0U && riders.empty() && !window_step && std::ranges::find(keep, 0U) == keep.end() &&
        (priced_depth || draft_cap == 0U || std::ranges::any_of(rooms, [](auto room) { return room != 0U; }))) {
        const auto accepted = std::accumulate(keep.begin(), keep.end(), 0.0) - static_cast<double>(n);
        depth_policy->observe(draft_cap, accepted / static_cast<double>(n), decode_ms);
    }
    // The floor's live exit: clean rounds of a width whose price chose plain are timed per committed token, floored
    // and plain alike (served tok/s of the width with and without the floor). A losing width suspends the floor.
    if (floor_guard && prompt_rows == 0U && riders.empty() && !captured && !captured_draft && !window_step &&
        std::ranges::find(keep, 0U) == keep.end()) {
        const double committed = std::accumulate(keep.begin(), keep.end(), 0.0);
        if (spec_floored) {
            if (floor_guard->observe_floor(decode_ms, committed))
                std::fprintf(stderr, "strix-spec-floor-exit/v1 width=%zu band=%u plain_ms_per_token=%.4f "
                    "floor_ms_per_token_last=%.4f suspensions=%llu floored=%llu probes=%llu\n", n, floor_band,
                    floor_guard->plain_ms_per_token(), decode_ms / committed,
                    static_cast<unsigned long long>(floor_guard->suspensions()),
                    static_cast<unsigned long long>(floor_guard->floored_rounds()),
                    static_cast<unsigned long long>(floor_guard->probe_rounds()));
        } else if (draft_cap == 0U) {
            floor_guard->observe_plain(decode_ms, committed, round.floor_prev_drafted);
        }
    }
    if (n > 1U) round.floor_prev_drafted = draft_cap != 0U;
    // Live wall of a clean fixed round by (width, pass rows): the tail rule's measured price (steady rounds anchor it).
    if (fixed_serve && n > 1U && prompt_rows == 0U && riders.empty() && !captured && !captured_draft && !window_step &&
        work.passes == 1U && std::ranges::find(keep, 0U) == keep.end())
        round.tail_prices.observe(width, total_rows - window_round_rows, work.physical_rows, decode_ms);
    // Served commit receipt: how the windows were committed (full / taped prefix / replayed prefix, resident tape
    // publications included) and the floor's decisions, every 64 batched steps of an engine that binds the floor and
    // once more at shutdown.
    if (step_scratch_->speculation_floor && n > 1U &&
        (++round.floor_receipt_steps % kSpecCommitReceiptSteps) == 0U)
        print_spec_commit_receipt(round.floor_receipt_steps, round.floor_guards);
    if ((cost_controlled || calibrated_round || startup_policy) && (receipt_on || config_.trace_steps)) {
        const auto accepted = std::accumulate(keep.begin(), keep.end(), std::uint64_t{0},
            [](std::uint64_t sum, auto kept) { return sum + (kept == 0U ? 0U : kept - 1U); });
        const double plain_ms = wide_round || round_work ? work_plain_ms : startup_cost ? startup_cost->plain_ms()
            : measured_depth ? measured_depth->plain_ms()
            : depth_policy ? depth_policy->choose(false, 1.0, 0U).ms : 0.0;
        const double priced_ms = full_round_price ? measured_choice.ms : depth_choice.ms;
        const double expected = full_round_price ? measured_choice.expected : 0.0;
        cycle_log_.append(
                     "strix-lane-cost/v1 step=%llu live=%u width=%zu depth=%u cap=%u verify_budget=%u "
                     "pass_limit=%u logical_rows=%u max_pass_rows=%u passes=%u accepted=%llu "
                     "cycle_ms=%.3f plain_ms=%.3f priced_ms=%.3f gain=%.3f "
                     "expected_committed=%.3f plain_ms_per_token=%.3f priced_ms_per_token=%.3f reason=%s price_source=%s "
                     "physical_rows=%u verify_row_ms=%.6f\n",
                     static_cast<unsigned long long>(steps_), live_lanes, n, draft_cap, priced_cap, verify_budget,
                     physical, total_rows, work.max_pass_rows, std::max(1U, work.passes),
                     static_cast<unsigned long long>(accepted), decode_ms, plain_ms, priced_ms,
                     full_round_price ? measured_choice.gain : depth_choice.gain, expected,
                     plain_ms / static_cast<double>(width), expected > 0.0 ? priced_ms / expected : 0.0,
                     lane_cost_reason, wide_round ? "wide-bucket-startup" : startup_policy ? "startup" :
                        calibrated_round ? "work-calibrated" : round_work && frozen_work ? "work-startup" :
                        round_work ? "work-prior" : "wall",
                     work.physical_rows, calibrated_round ? band->verify_row_ms : 0.0);
        if (config_.trace_steps) cycle_log_.flush();
    }
    if (!co_forward && !captured && !window_step && (!price_mixed || sample_mixed) &&
        (!(config_.price_mixed_rows || adaptive) || (riders.empty() && !drafted)))
        observe_cost(total_rows, static_cast<std::uint32_t>(n), target_ms);
    if (mixed_costs && prompt_rows == 0U && !captured && !window_step) {
        ++mixed_costs->rounds;
        if (sample_mixed && !resident_drafts) {
            mixed_costs->observe(total_rows, width, target_ms);
            if (sample_proposal) mixed_costs->observe_proposal(proposal_ms);
        }
    }
    if (regime != nullptr && riders.empty() && !captured && !window_step) {
        const double per_lane = target_ms / static_cast<double>(n);
        if (!price_mixed) {
            double& ema = drafted ? regime->drafted_ms : regime->plain_ms;
            std::uint32_t& count = drafted ? regime->drafted_n : regime->plain_n;
            ema = count == 0U ? per_lane : ema + 0.25 * (per_lane - ema);
            ++count;
        }
    }
    if (price_mixed && config_.trace_steps)
        std::fprintf(stderr, "cohort mixed cost lanes=%zu rows=%u plain_ms=%.3f proposal_ms=%.3f row_ms=%.3f captures=%u "
                             "proposal_sampled=%u\n", n, total_rows, row_cost.fixed_ms, proposal_ms,
                     row_cost.draft_row_ms, work.captures, sample_proposal ? 1U : 0U);
    if (round_arm != spec::ArmSelector::kNone) {
        std::size_t emitted_ids = 0;
        for (std::size_t k = 0; k < n; ++k) emitted_ids += round.decode[k].chosen.size();
        regime->selector.end_pass_count(round_arm, emitted_ids, decode_ms);
    }
    // last_decode_ms_ prices the decode round a prompt pass waits beside (the gap bound). A round that carried draft
    // rows is priced without them (the fitted row cost per draft row): a prompt arriving raises the live lanes and the
    // next round runs under the by-live draft cap, so a lone lane's long window must not shrink the next prompt's
    // grant. A round without drafts is recorded as measured, as in a cohort that never drafts.
    const std::uint32_t draft_rows = total_rows - window_round_rows - static_cast<std::uint32_t>(n);
    if (!co_forward) last_decode_ms_ = price_mixed ? (drafted || !sample_mixed ? row_cost.fixed_ms : target_ms) : draft_rows == 0U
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
        const auto draft_jobs = proposals.size() + chain_jobs.size();
        std::fprintf(stderr,
                     "cohort lane round step=%llu lanes=%zu batch=%zu budget=%u depth=%u adaptive=%u dynamic=%u "
                     "resident_inputs=%u draft_jobs=%zu passes=%u rows=%u logical_rows=%u max_pass_rows=%u committed=%u "
                     "draft_ms=%.3f verify_ms=%.3f decision_ms=%.3f commit_ms=%.3f scheduler_step=%llu "
                     "host_ms=%.3f captures=%u replays=%u eager=%u draft_capture=%u\n",
                     static_cast<unsigned long long>(decode_passes_), n, draft_jobs, verify_budget,
                     draft_cap, adaptive ? 1U : 0U, dynamic_depth ? 1U : 0U, resident_drafts ? 1U : 0U,
                     draft_jobs, std::max(1U, work.passes),
                     work.physical_rows != 0U ? work.physical_rows : total_rows, total_rows,
                     work.max_pass_rows, committed, receipt.draft_ms, receipt.verify_ms, decision_ms, commit_ms,
                     static_cast<unsigned long long>(steps_), std::max(0.0, decode_ms - receipt.draft_ms - receipt.verify_ms),
                     work.captures, work.replays, work.eager, static_cast<unsigned>(captured_draft));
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

    auto& spec_receipts = round.spec_receipts;
    if (spec_receipt_on) spec_receipts.clear();
    if (timing) timing->output_start = CohortHostStep::now();
    for (std::size_t k = 0; k < n; ++k) {
        Lane& l = *run[k];
        spec::RoundLaneReceipt* lane_receipt = nullptr;
        if (spec_receipt_on) {
            spec_receipts.push_back({groups[k].lane, groups[k].generation, groups[k].position,
                static_cast<std::uint32_t>(round.decode[k].drafts.size()),
                (resident_drafts ? round.resident_usable[k] : groups[k].rows) - 1U,
                keep[k] > 0U ? keep[k] - 1U : 0U, 0U});
            lane_receipt = &spec_receipts.back();
        }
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
            const std::size_t ngram_delivered = delivered_rows > off ? delivered_rows - off : 0U;
            const std::size_t ngram_hits = hit_rows > off ? hit_rows - off : 0U;
            l.drafter->finish_cycle(emitted, ngram_delivered, ngram_hits);
            l.result.ngram_rows += ngram_delivered;
            l.result.ngram_accepted += ngram_hits;
        }
        // kept histogram: verified draft rows up to the first rejection; an offer the plan did not buy still tells
        // whether its first row was the target's next token
        const std::uint32_t delivered = (resident_drafts ? round.resident_usable[k] : groups[k].rows) - 1U;
        const std::uint32_t hits = keep[k] - 1U;
        if (!l.tried.empty()) {
            const auto observe = [&](std::uint32_t depth, bool accepted) {
                // Only the leading device prefix trains the device planner.
                // The context drafter scores its own suffix in finish_cycle.
                if (device_on && depth >= picked.device_rows) return;
                if (dynamic_depth || full_round_price) {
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
        if (!l.request.selection && lane_speculation.adaptive_draft.enabled())
            l.adaptive_acceptance.observe(delivered, hits);
        if (config_.slot_draft_gate.enabled) {
            const SlotDraftSource source = (picked.device_rows > 0U || resident_drafts || picked.offer.has_value())
                ? SlotDraftSource::device_draft
                : SlotDraftSource::lookup;
            if (delivered > 0U) {
                l.slot_draft_gate.observe(hits > 0U, config_.slot_draft_gate, source);
            } else if (!resident_drafts && !picked.drafts.empty()) {
                l.slot_draft_gate.observe(picked.drafts[0] == emitted[0], config_.slot_draft_gate, source);
            }
        }
        l.last_draft_depth = device_on
            ? std::min(delivered, static_cast<std::uint32_t>(picked.device_rows)) : delivered;
        l.result.steps += 1;
        l.result.drafted += delivered;
        l.result.accepted += keep[k] - 1U;
        l.position += keep[k];
        const auto emitted_before = l.result.ids.size();
        if (deliver(l, emitted, groups[k].lane)) done.emplace_back(&l, std::string());
        if (lane_receipt) lane_receipt->emitted = static_cast<std::uint32_t>(l.result.ids.size() - emitted_before);
    }
    if (spec_receipt_on) {
        const double wall = millis(stamp() - draft_begin);
        const auto& device_times = work.round_device;
        const double draft_ms = receipt.draft_ms + (device_times ? device_times->draft_ms : 0.0);
        const double verify_ms = device_times ? device_times->verify_ms : receipt.verify_ms;
        const double accept_ms = decision_ms + commit_ms + (device_times ? device_times->accept_repair_ms : 0.0);
        spec::write_round_receipt({.step = steps_, .route = work.round_readbacks != 0U ? "chained" : resident_drafts ? "resident" : "cohort",
            .lanes = spec_receipts, .passes = work.passes, .physical_rows = work.physical_rows,
            .pass_rows = work.max_pass_rows, .draft_ms = draft_ms, .verify_ms = verify_ms,
            .accept_repair_ms = accept_ms, .host_ms = std::max(0.0, wall - draft_ms - verify_ms - accept_ms),
            .total_ms = wall, .prompt = prompt_rows != 0U || rider_rows != 0U, .captured = captured,
            .readbacks = work.round_readbacks, .draft_lanes = work.round_draft_lanes, .replays = work.replays,
            .device = work.round_device});
    }
    if (timing) timing->output_end = CohortHostStep::now();
    receipt.forwards = static_cast<std::uint32_t>(spec_lanes) + std::max(1U, work.passes);
    write_receipt(static_cast<std::uint32_t>(n + spec_lanes), total_rows - (co_forward ? 0U : rider_rows) + spec_physical,
                  decision_ms, commit_ms);
    verification_ = std::move(scratch);
    for (auto& [l, error] : done) finish(*l, std::move(error));
}

CohortCacheStats CohortDecoder::cache_stats() const noexcept {
    if (config_.lane_home != nullptr) return config_.lane_home->cache_stats();
    if (paged_prefix_home_) return paged_prefix_home_->cache_stats();
    return {};
}

void CohortDecoder::run() {
    while (!idle()) step();
}

}  // namespace strix::serve
