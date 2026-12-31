#include "strix/serve/cohort_session.hpp"
#include "strix/serve/cache_retention.hpp"
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/cohort_host_timing.hpp"
#include "strix/serve/step_budget.hpp"
#include "strix/serve/step_family_timer.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/spec_lagged_commit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <locale>
#include <new>
#include <span>
#include <sstream>

namespace strix::serve {

void bind_cohort_generation(const GenerationJob& job, CohortRequest& request) {
    request.prompt = job.prompt;
    request.fork_frontier = job.fork_frontier;
    request.stable_prefix = job.stable_prefix;
    request.ephemeral_prefix = job.ephemeral_prefix;
    request.max_tokens = job.max_tokens;
    request.stop = job.stop_tokens;
    request.sampling = job_sampling_policy(job.sampling);
    request.sampling_history = job.sampling.history;
    request.prefix_route_chains = job.prefix_route_chains;
    request.prefix_route_chains_tracked = job.prefix_route_chains_tracked;
}

namespace {

session::Hooks request_lease_hooks() {
    session::Hooks hooks;
    hooks.initialize = hooks.reset = hooks.release = [](session::KvHandle) {};
    hooks.view = hooks.capture = [](session::KvHandle, std::uint32_t) -> session::RankState {
        throw std::logic_error("cohort physical KV is owned by the backend");
    };
    hooks.restore = [](session::KvHandle, std::uint32_t, const session::RankState&) {
        throw std::logic_error("cohort restore is unavailable");
    };
    hooks.truncate = [](session::KvHandle, std::uint32_t, std::uint64_t) {
        throw std::logic_error("cohort truncate is unavailable");
    };
    return hooks;
}

std::unique_ptr<CohortLaneStore> lane_home(CohortBackend& backend, const CohortRetention& retention) {
    if (!retention.identity.known()) return {};
    return std::make_unique<CohortLaneStore>(backend, retention);
}

CohortConfig with_home(CohortConfig config, CohortLaneStore* home) {
    if (home != nullptr) config.lane_home = home;
    return config;
}

constexpr auto graph_names = std::to_array({"plain", "cohort", "cohort_wide", "mixed", "window", "draft",
    "draft_lanes", "draft_staged_lanes", "speculative_round", "speculative_target", "speculative_continuation",
    "speculative_full_step", "resident_verify", "resident_lookahead", "resident_preview",
    "decode_full_step", "resident_full_step", "speculative_host_full_step"});
constexpr auto window_decline_names = std::to_array({"no_binding", "replay_off", "row_mismatch", "unsupported", "unavailable"});
constexpr auto fusion_names = std::to_array({"read_norm", "read_norm_queries", "scalar_conv_add", "lane_conv_add"});
constexpr auto advance_names = std::to_array({"plain", "solo_verify", "mixed_verify"});
static_assert(graph_names.size() == static_cast<std::size_t>(exec::GraphRoute::count));
static_assert(window_decline_names.size() == static_cast<std::size_t>(exec::WindowDecline::count));
static_assert(fusion_names.size() == static_cast<std::size_t>(exec::FusionSite::count));
static_assert(advance_names.size() == static_cast<std::size_t>(exec::AdvanceRoute::count));
constexpr const char* route_counter_schema = "strix-route-counters/v1";

Json named_counts(const auto& names, const auto& values) {
    Json::Object counts;
    counts.reserve(names.size());
    for (std::size_t i = 0U; i < names.size(); ++i) counts.emplace_back(names[i], Json(values[i]));
    return Json(std::move(counts));
}

} // namespace

Json route_counters_json(const exec::RouteCounters& counts, std::uint64_t finished_requests) {
    Json::Object graphs;
    graphs.reserve(graph_names.size());
    for (std::size_t i = 0U; i < graph_names.size(); ++i) {
        const auto& graph = counts.graphs[i];
        graphs.emplace_back(graph_names[i], Json(Json::Object{{"captures", Json(graph.captures)},
            {"launches", Json(graph.launches)}, {"replays", Json(graph.replays)},
            {"pointer_resets", Json(graph.pointer_resets)},
            {"evictions", Json(graph.evictions)}, {"recaptures", Json(graph.recaptures)}}));
    }
    return Json(Json::Object{
        {"schema", Json(route_counter_schema)}, {"finished_requests", Json(finished_requests)},
        {"graphs", Json(std::move(graphs))}, {"window_admissions", Json(counts.windows_admitted)},
        {"window_declines", named_counts(window_decline_names, counts.window_declines)},
        {"hip_full_step_declines", named_counts(exec::full_step_decline_names, counts.full_step_declines)},
        {"fusion_sites", named_counts(fusion_names, counts.fusion)},
        {"advance_used", named_counts(advance_names, counts.advance_used)},
    });
}

struct CohortSession::HostTiming {
    std::array<CohortHostStep, 512> rows{};
    std::size_t used = 0, dropped = 0;
    // STRIX_SERVE_STEP_BUDGET: aggregated lines, every step counted (no row limit).
    std::unique_ptr<StepBudget> budget;
    CohortHostStep budget_row{};

    void flush() {
        if (budget) budget->flush();
        for (std::size_t i = 0; i < used; ++i) {
            const auto& r = rows[i];
            const auto ns = [](std::int64_t value) { return static_cast<long long>(value); };
            const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
            // STRIX_SPEC_LAGGED_COMMIT only: off, the line stays byte-identical to the one before the switch.
            char spec[128] = "";
            if (spec_lagged_commit_enabled())
                std::snprintf(spec, sizeof spec, " spec_rounds=%u spec_fence_waits_per_round=%.3f", r.spec_rounds,
                    r.spec_rounds ? static_cast<double>(r.spec_fence_waits) / static_cast<double>(r.spec_rounds) : 0.0);
            std::fprintf(stderr,
                "strix-cohort-host/v1 step=%llu lanes=%zu rows=%zu score_lanes=%zu native_lanes=%zu "
                "prompt_rows=%llu admitted=%zu finished=%u "
                "turn_start_ns=%lld step_start_ns=%lld admission_end_ns=%lld proposal_start_ns=%lld "
                "proposal_end_ns=%lld plan_end_ns=%lld verify_start_ns=%lld first_submit_ns=%lld "
                "verify_end_ns=%lld decision_end_ns=%lld commit_end_ns=%lld output_start_ns=%lld "
                "output_end_ns=%lld step_end_ns=%lld turn_end_ns=%lld readback_ns=%lld waits=%u mailbox_waits=%u "
                "draft_jobs=%zu prepared=%u reused=%zu advance_allowed=%u published=%zu output_calls=%zu "
                "passes=%u replays=%u captures=%u h2d_bytes=%llu d2h_bytes=%llu pipeline=%u%s\n",
                count(r.step), r.lanes, r.rows, r.score_lanes, r.native_lanes, count(r.prompt_rows), r.admitted, r.finished,
                ns(r.turn_start), ns(r.step_start), ns(r.admission_end), ns(r.proposal_start), ns(r.proposal_end),
                ns(r.plan_end), ns(r.verify_start), ns(r.first_submit), ns(r.verify_end), ns(r.decision_end),
                ns(r.commit_end), ns(r.output_start), ns(r.output_end), ns(r.step_end), ns(r.turn_end),
                ns(r.readback_ns), r.waits, r.mailbox_waits, r.draft_jobs, unsigned{r.prepared}, r.reused,
                unsigned{r.advance_allowed}, r.published, r.output_calls, r.passes, r.replays, r.captures, count(r.h2d_bytes), count(r.d2h_bytes),
                unsigned{host_pipeline_enabled()}, spec);
        }
        if (dropped) std::fprintf(stderr, "strix-cohort-host/v1 dropped=%zu\n", dropped);
        used = dropped = 0;
    }
};

CohortSession::~CohortSession() {
    if (host_timing_) host_timing_->flush();
}

CohortSession::CohortSession(GenerationQueue& queue, CohortBackend& backend, CohortConfig config,
                             CohortSessionHooks session_hooks)
    : queue_(queue), backend_(backend), owner_(std::move(session_hooks)), slots_(std::min(backend.lanes(), backend.rows_per_round())),
      queue_selection_(config.memory_budget == 0U ? config.admission : QueueSelection::fifo),
      queue_max_wait_ms_(config.admission_max_wait_ms),
      prompt_slice_(config.prompt_slice), prompt_slice_decoding_(config.prompt_slice_decoding),
      prompt_group_(config.prompt_group),
      home_(lane_home(backend, owner_.retention)),
      cohort_(backend, with_home(std::move(config), home_.get()), /*defer_startup_calibration=*/true),
      store_(slots_, 1U, request_lease_hooks()),
      route_counters_(exec::route_counters_enabled() ? backend.startup_route_counters() : exec::RouteCounters{}),
      route_snapshot_{route_counters_},
      runtime_(queue, *this, store_, {.enabled = false, .store = false}, [&] {
          SessionHooks hooks;
          hooks.disable_native_cache = true;
          hooks.control_turn = [this](SessionRuntime& owner) { turn(owner); };
          hooks.validate = owner_.validate;
          // Named sessions: admitted only when the engine keeps them (a home and its turn hook) and names this one.
          if (home_ && owner_.turn) hooks.validate_session = [this](const GenerationJob& job) {
              if (!owner_.turn(job)) throw std::invalid_argument("session: this engine keeps no state for this session");
          };
          return hooks;
      }()), requested_gap_ms_(cohort_.prompt_gap_ms()), applied_gap_ms_(requested_gap_ms_) {
    if (static_cast<bool>(owner_.ownership_pending) != static_cast<bool>(owner_.service_ownership))
        throw std::invalid_argument("cohort session: incomplete ownership hooks");
    // the shared arrival gather (CohortSessionHooks::kArrivalGather or the engine's value), or the A/B switch in ms
    if (const long ms = env_number<long>("STRIX_SERVE_ARRIVAL_GATHER_MS", -1L, 0L, 1000L); ms >= 0L)
        owner_.arrival_gather = std::chrono::milliseconds(ms);
    if (owner_.arrival_gather < std::chrono::microseconds::zero())
        throw std::invalid_argument("cohort session arrival gather must not be negative");
    if (const long ms = env_number<long>("STRIX_SERVE_ARRIVAL_GATHER_MAX_MS", -1L, 0L, 1000L); ms >= 0L)
        owner_.arrival_gather_max = std::chrono::milliseconds(ms);
    if (!envcfg::flag("STRIX_SERVE_ARRIVAL_GATHER_LONE", true)) owner_.arrival_gather_lone_skip = false;
    if (cohort_.burst_one_pass())
        std::fprintf(stderr, "strix-burst-gather/v1 gather_us=%lld max_us=%lld grows=%u\n",
                     static_cast<long long>(owner_.arrival_gather.count()),
                     static_cast<long long>(owner_.arrival_gather_max.count()),
                     static_cast<unsigned>(owner_.arrival_gather_max > owner_.arrival_gather));
    if (owner_.idle && owner_.idle_interval <= std::chrono::milliseconds::zero())
        throw std::invalid_argument("cohort session idle interval must be positive");
    cohort_.calibrate_startup();
}

session::Capabilities CohortSession::caps() const {
    session::Capabilities capability;
    capability.max_context = backend_.max_positions();
    capability.max_slots = slots_;
    capability.max_batch = std::min(slots_, backend_.rows_per_forward());
    capability.batch_decode = slots_ > 1U;
    const bool samples = backend_.supports_final_logits() || backend_.samples_on_device();
    capability.temperature = capability.top_k = capability.top_p = capability.min_p = capability.seed = samples;
    capability.constraints = owner_.constraints;
    capability.thinking_budget = owner_.thinking_budget || shared_thinking_budget();
    capability.logprobs = owner_.logprobs;
    capability.logit_transforms = owner_.logit_transforms || shared_logit_transforms();
    capability.embed_rows = owner_.embed_rows;
    capability.owner_control = true;
    return capability;
}

// The owner's prepare reads the job's table (CohortSessionHooks::embed_rows); the lane keeps nothing of it here.
void CohortSession::bind_embeds(session::KvHandle&, std::shared_ptr<const session::EmbedTable> table) {
    if (table && !owner_.embed_rows) throw std::invalid_argument("engine does not support embedding rows");
}

bool CohortSession::shared_logit_transforms() const {
    return !owner_.logit_transforms && backend_.supports_final_logits();
}

bool CohortSession::shared_thinking_budget() const {
    return owner_.shared_thinking_budget && !owner_.thinking_budget && shared_logit_transforms();
}

void CohortSession::configure_api(ApiConfig& config) const {
    runtime_.configure_api(config);
    // The shared transform selection samples from the transformed row itself (LogitTransformSelection).
    if (shared_logit_transforms()) {
        config.engine_sampled_transforms = true;
        if (shared_thinking_budget()) config.engine_sampled_thinking_budget = true;
        if (config.constraint_execution_routes.empty()) {
            if (cohort_.host_selection_windows()) config.constraint_execution_routes.emplace_back("mtp-host");
            config.constraint_execution_routes.emplace_back("serial-host");
        }
    }
    config.http_slots = slots_;
    config.deployment.phase_prompt_rows =
        !config.deployment.cluster || co_forward_tier(config.deployment.cluster->worker.tier)
            ? cohort_.phase_prompt_limit() : 0;
    const auto sampling = config.capabilities_extra;
    const auto capacity = backend_.prompt_group_capacity();
    const auto members = std::min<std::uint64_t>({slots_, prompt_group_.max_members, capacity.members});
    const auto rows = std::min<std::uint64_t>(prompt_group_.max_rows, capacity.rows);
    const bool groups = prompt_group_.groups() && members >= 2U && rows >= 2U &&
                        capacity.member_rows != 0U && capacity.windows >= 2U &&
                        capacity.window_rows != 0U && capacity.local_rows >= 2U;
    Json prefill = Json::object();
    // Capture the loaded geometry on the owner thread. The backend may later refuse a specific prompt's route.
    prefill.set("requested", prompt_group_.name());
    prefill.set("effective", groups);
    prefill.set("max_members", groups ? members : std::uint64_t{1});
    prefill.set("max_rows", rows);
    prefill.set("short_rows", std::uint64_t{prompt_group_.short_rows});
    prefill.set("rejected_class_mask", std::uint64_t{capacity.rejected_class_mask});
    prefill.set("reason", !prompt_group_.groups() ? "policy-off" : slots_ < 2U ? "one-slot" : capacity.reason);
    config.capabilities_extra = [sampling, slots = slots_, physical = backend_.rows_per_forward(),
                                 round = backend_.rows_per_round(), selection = queue_selection_,
                                 gather = owner_.arrival_gather, lone_skip = owner_.arrival_gather_lone_skip,
                                 prefill = std::move(prefill)](Json& value) {
        if (sampling) sampling(value);
        value.set("scheduler", "cohort");
        value.set("host_pipeline", Json(host_pipeline_enabled()));
        value.set("arrival_gather_us", static_cast<std::uint64_t>(slots > 1U ? gather.count() : 0));
        value.set("arrival_gather_lone_skip", Json(slots > 1U && gather.count() > 0 && lone_skip));
        value.set("prefill_group", prefill);
        value.set("batch_decode", Json(slots > 1U));
        value.set("decode_slots", Json(static_cast<std::uint64_t>(slots)));
        value.set("decode_physical_rows", Json(static_cast<std::uint64_t>(physical)));
        value.set("decode_round_rows", Json(static_cast<std::uint64_t>(round)));
        value.set("queue_admission", Json(std::string(selection == QueueSelection::fifo ? "fifo"
            : selection == QueueSelection::short_first ? "shortest" : "longest")));
    };
    config.route_data = [this, previous = std::move(config.route_data)](const HttpRequest& request) -> std::optional<Json> {
        if (request.method == "GET" && request.path == "/stats") return route_stats();
        if (owner_.scheduler_admin && request.path == "/admin/sched") return scheduler_admin(request);
        return previous ? previous(request) : std::nullopt;
    };
    if (home_ && !config.prefix_cache_provider) {
        config.prefix_cache_provider = home_->make_prefix_cache_provider();
    }
    if (owner_.scheduler_metrics) {
        if (config.metrics_data) {
            config.metrics_data = [this, previous = std::move(config.metrics_data)](const QueueSnapshot& queue) {
                auto lines = previous(queue);
                if (!lines.empty() && lines.back() != '\n') lines += '\n';
                return lines + scheduler_metrics();
            };
        } else {
            config.metrics_extra = [this, previous = std::move(config.metrics_extra)] {
                auto lines = previous ? previous() : std::string{};
                if (!lines.empty() && lines.back() != '\n') lines += '\n';
                return lines + scheduler_metrics();
            };
        }
    }
}

Json cohort_timeline_json(const CohortTimelineEvent& event) {
    Json row = Json::object();
    row.set("event", Json("strix-cohort-timeline"));
    row.set("kind", Json(event.kind));
    row.set("op", Json(event.sequence));
    row.set("request", Json(event.request));
    row.set("step", Json(event.step));
    row.set("lane", Json(static_cast<std::uint64_t>(event.lane)));
    row.set("rows", Json(event.rows));
    row.set("start_ms", Json(event.start_ms));
    row.set("duration_ms", Json(event.duration_ms));
    return row;
}

CohortSession::SchedulerCounters CohortSession::SchedulerCounters::since(const SchedulerCounters& base) const noexcept {
    const CohortCacheStats cache_delta{
        .entries = cache.entries,
        .bytes = cache.bytes,
        .hits = cache.hits - base.cache.hits,
        .misses = cache.misses - base.cache.misses,
        .restored_rows = cache.restored_rows - base.cache.restored_rows,
        .capture_failed = cache.capture_failed - base.cache.capture_failed,
        .restore_declined = cache.restore_declined - base.cache.restore_declined,
        .restore_failed = cache.restore_failed - base.cache.restore_failed,
        .miss_no_match = cache.miss_no_match - base.cache.miss_no_match,
        .miss_ineligible = cache.miss_ineligible - base.cache.miss_ineligible,
        .miss_declined = cache.miss_declined - base.cache.miss_declined,
        .miss_failed = cache.miss_failed - base.cache.miss_failed,
    };
    return {steps - base.steps, decode_passes - base.decode_passes, step_rows - base.step_rows, units - base.units,
            prompt_rows - base.prompt_rows, mixed_prefill_passes - base.mixed_prefill_passes,
            prompt_groups - base.prompt_groups, grouped_prompts - base.grouped_prompts,
            gap_overshoots - base.gap_overshoots, step_s - base.step_s, prefill_s - base.prefill_s, cache_delta};
}

CohortCacheStats CohortSession::cache_stats() const noexcept {
    const std::lock_guard lock(scheduler_mutex_);
    return scheduler_.cache;
}

void CohortSession::publish_scheduler() {
    const std::lock_guard lock(scheduler_mutex_);
    scheduler_ = {cohort_.steps(), cohort_.decode_passes(), cohort_.physical_rows(), cohort_.prefill_passes(),
                  cohort_.prefill_rows(), cohort_.forward_prompt_passes(), cohort_.prompt_groups(),
                  cohort_.grouped_prompts(), cohort_.gap_overshoots(),
                  cohort_.decode_ms() / 1000.0, cohort_.prompt_ms() / 1000.0, cohort_.cache_stats()};
    applied_gap_ms_ = cohort_.prompt_gap_ms();
}

void CohortSession::apply_scheduler() {
    const std::lock_guard lock(scheduler_mutex_);
    if (requested_gap_ms_ != applied_gap_ms_) cohort_.set_prompt_gap_ms(requested_gap_ms_);
}

Json CohortSession::scheduler_admin(const HttpRequest& request) const {
    bool reset = false;
    std::optional<double> gap;
    if (request.method == "POST") {
        const auto body = parse_request_json(request.body);
        if (!body.is_object()) throw std::invalid_argument("scheduler update must be an object");
        for (const auto& [key, value] : body.as_object()) {
            if (key == "reset_counters") {
                if (!value.is_bool()) throw std::invalid_argument("reset_counters must be a boolean");
                reset = value.as_bool();
            } else if (key == "gap_ms") {
                if (!value.is_number()) throw std::invalid_argument("gap_ms must be a number");
                gap = value.as_double();
                if (!std::isfinite(*gap) || *gap < 0.0 || (*gap > 0.0 && prompt_slice_decoding_ == 0U))
                    throw std::invalid_argument("gap_ms must be finite and nonnegative, and needs a prompt piece when positive");
            } else {
                throw std::invalid_argument("unsupported scheduler field: " + key);
            }
        }
    } else if (request.method != "GET") {
        throw ApiRouteError(405, "scheduler route accepts GET and POST");
    }
    SchedulerCounters counts;
    std::uint64_t epoch;
    double requested_gap, applied_gap;
    {
        const std::lock_guard lock(scheduler_mutex_);
        if (reset) scheduler_baseline_ = scheduler_;
        if (gap) requested_gap_ms_ = *gap;
        if (reset || gap) ++scheduler_epoch_;
        counts = scheduler_.since(scheduler_baseline_);
        epoch = scheduler_epoch_;
        requested_gap = requested_gap_ms_;
        applied_gap = applied_gap_ms_;
    }
    Json result = Json::object();
    result.set("schema", Json("strix-cohort-scheduler-v1"));
    result.set("sched", Json("cohort"));
    result.set("effective_sched", Json("cohort"));
    result.set("slots", Json(static_cast<std::uint64_t>(slots_)));
    result.set("prompt_slice", Json(static_cast<std::uint64_t>(prompt_slice_)));
    result.set("gap_ms", Json(requested_gap));
    result.set("effective_gap_ms", Json(applied_gap));
    result.set("burst_admission", Json(cohort_.burst_admission()));
    result.set("epoch", Json(epoch));
    Json counters = Json::object();
    counters.set("steps", Json(counts.steps));
    counters.set("decode_passes", Json(counts.decode_passes));
    counters.set("step_rows", Json(counts.step_rows));
    counters.set("units", Json(counts.units));
    counters.set("prompt_rows", Json(counts.prompt_rows));
    counters.set("mixed_prefill_passes", Json(counts.mixed_prefill_passes));
    counters.set("prompt_groups", Json(counts.prompt_groups));
    counters.set("grouped_prompts", Json(counts.grouped_prompts));
    counters.set("gap_overshoots", Json(counts.gap_overshoots));
    counters.set("step_s", Json(counts.step_s));
    counters.set("prefill_s", Json(counts.prefill_s));
    result.set("counters", std::move(counters));
    Json cache = Json::object();
    cache.set("entries", Json(counts.cache.entries));
    cache.set("bytes", Json(counts.cache.bytes));
    cache.set("hits", Json(counts.cache.hits));
    cache.set("misses", Json(counts.cache.misses));
    cache.set("restored_rows", Json(counts.cache.restored_rows));
    cache.set("capture_failed", Json(counts.cache.capture_failed));
    cache.set("restore_declined", Json(counts.cache.restore_declined));
    cache.set("restore_failed", Json(counts.cache.restore_failed));
    Json miss_reasons = Json::object();
    miss_reasons.set("no_match", Json(counts.cache.miss_no_match));
    miss_reasons.set("ineligible", Json(counts.cache.miss_ineligible));
    miss_reasons.set("restore_declined", Json(counts.cache.miss_declined));
    miss_reasons.set("restore_failed", Json(counts.cache.miss_failed));
    cache.set("miss_reasons", std::move(miss_reasons));
    result.set("cache", std::move(cache));
    return result;
}

std::string CohortSession::scheduler_metrics() const {
    SchedulerCounters counts;
    {
        const std::lock_guard lock(scheduler_mutex_);
        counts = scheduler_;
    }
    std::ostringstream lines;
    lines.imbue(std::locale::classic());
    const auto counter = [&](const char* name, const char* help, auto value) {
        lines << "# HELP " << name << ' ' << help << "\n# TYPE " << name << " counter\n" << name << ' ' << value << '\n';
    };
    counter("strix_cohort_scheduler_steps_total", "Cohort scheduler steps.", counts.steps);
    counter("strix_cohort_decode_passes_total", "Completed cohort decode passes.", counts.decode_passes);
    counter("strix_cohort_decode_rows_total", "Rows evaluated in cohort decode passes.", counts.step_rows);
    counter("strix_cohort_prefill_passes_total", "Standalone cohort prefill passes.", counts.units);
    counter("strix_cohort_prefill_rows_total", "Cohort prefill rows, including mixed passes.", counts.prompt_rows);
    counter("strix_cohort_prompt_groups_total", "Completed grouped prompt dispatches.", counts.prompt_groups);
    counter("strix_cohort_grouped_prompts_total", "Prompts in completed group dispatches.", counts.grouped_prompts);
    counter("strix_cohort_decode_seconds_total", "Time spent in cohort decode passes.", counts.step_s);
    counter("strix_cohort_prefill_seconds_total", "Time spent serving prompts outside decode passes.", counts.prefill_s);
    counter("strix_cohort_cache_hits_total", "Cohort prefix cache hits.", counts.cache.hits);
    counter("strix_cohort_cache_misses_total", "Cohort prefix cache misses.", counts.cache.misses);
    counter("strix_cohort_cache_restored_rows_total", "Prompt rows restored from cohort prefix cache.", counts.cache.restored_rows);
    counter("strix_cohort_cache_capture_failed_total", "Cohort prefix cache capture failures.", counts.cache.capture_failed);
    counter("strix_cohort_cache_restore_declined_total", "Cohort prefix cache restores declined by backend.", counts.cache.restore_declined);
    counter("strix_cohort_cache_restore_failed_total", "Cohort prefix cache restores failed with an error.", counts.cache.restore_failed);
    counter("strix_cohort_cache_miss_no_match_total", "Cohort prefix cache misses with no matching prefix.", counts.cache.miss_no_match);
    counter("strix_cohort_cache_miss_ineligible_total", "Cohort prefix cache misses for ineligible requests.", counts.cache.miss_ineligible);
    counter("strix_cohort_cache_miss_declined_total", "Cohort prefix cache misses caused by declined restores.", counts.cache.miss_declined);
    counter("strix_cohort_cache_miss_failed_total", "Cohort prefix cache misses caused by failed restores.", counts.cache.miss_failed);
    return lines.str();
}

void CohortSession::publish_route_counters(std::size_t finished) {
    RouteSnapshot snapshot;
    {
        const std::lock_guard lock(route_snapshot_mutex_);
        route_snapshot_.counts = route_counters_;
        route_snapshot_.finished_requests += finished;
        snapshot = route_snapshot_;
    }
    const auto body = route_counters_json(snapshot.counts, snapshot.finished_requests).dump();
    std::fprintf(stderr, "%s %s\n", route_counter_schema, body.c_str());
}

Json CohortSession::route_stats() const {
    if (!exec::route_counters_enabled()) return Json::object();
    RouteSnapshot snapshot;
    {
        const std::lock_guard lock(route_snapshot_mutex_);
        snapshot = route_snapshot_;
    }
    return Json(Json::Object{{"route_counters", route_counters_json(snapshot.counts, snapshot.finished_requests)}});
}

void CohortSession::prefill(std::span<const std::uint32_t>, session::KvHandle&) {
    throw std::logic_error("cohort session requires its shared owner");
}

session::StepResult CohortSession::decode(session::KvHandle&, const session::SamplerState&) {
    throw std::logic_error("cohort session requires its shared owner");
}

void CohortSession::turn(SessionRuntime& owner) {
    CohortHostStep* timing = nullptr;
    const bool row_timing = host_step_timing_enabled();
    const auto budget_steps = step_budget_steps();
    if (row_timing || budget_steps != 0U) {
        if (!host_timing_) host_timing_ = std::make_unique<HostTiming>();
        if (budget_steps != 0U && !host_timing_->budget) host_timing_->budget = std::make_unique<StepBudget>(budget_steps);
        if (row_timing && host_timing_->used < host_timing_->rows.size())
            timing = &host_timing_->rows[host_timing_->used];
        else if (host_timing_->budget)
            timing = &host_timing_->budget_row;
        if (timing) {
            *timing = {};
            timing->turn_start = CohortHostStep::now();
        }
    }
    StepBudget* const budget = host_timing_ ? host_timing_->budget.get() : nullptr;
    const bool count_routes = exec::route_counters_enabled();
    const exec::RouteCounterScope count(count_routes ? &route_counters_ : nullptr);
    // With an idle hook the owner never blocks in the queue: it waits at most idle_interval below.
    if (owner_.ownership_pending && owner_.ownership_pending()) {
        cohort_.fence_ownership();
        owner_.service_ownership(cohort_.live());
    }
    const bool from_idle = cohort_.idle();
    // Lazy lanes held idle: never block past the next idle-release instant (the wait below is bounded by it).
    bool wait = from_idle && !owner_.idle && !cohort_.idle_release_due() && !cohort_.has_finished();
    // Ends an admitted request that never reached the decoder with its reserved failure completion (no allocation).
    const auto end_reserved = [&owner](ReservedCompletion<GenerationStats>& reserve, session::KvHandle handle,
                                       const auto& withdraw) {
        withdraw();
        reserve.used = true;
        owner.complete_native(handle, std::move(reserve.stats), std::move(reserve.error));
    };
    const auto admit = [&] {
        while (owner.live() < slots_ && owner.reserve_ordered(wait, queue_selection_, queue_max_wait_ms_)) {
            wait = false;
            const auto& job = owner.reservation()->job;
            const auto id = ++next_request_;
            // An owner's prepare may have stored per-request state: dropped on every refusal and admission failure.
            // Cleanup never escapes (a throwing withdraw leaves only the owner's own record behind).
            const auto withdraw = [this, id]() noexcept {
                if (owner_.withdraw) try { owner_.withdraw(id); } catch (...) {}
            };
            // Everything the request needs is allocated before it holds a lane: the request, and its map node with
            // the failure completion reserved for it (inserted once the request is submitted, without allocating).
            // An allocation failure here refuses only this request, without allocating (the runtime's admission
            // reserve); the owner and its live requests continue.
            decltype(requests_)::node_type entry;
            CohortRequest request;
            session::KvHandle handle;
            try {
                {
                    decltype(requests_) staged;
                    staged.try_emplace(id);
                    entry = staged.extract(staged.begin());
                }
                if (job.cluster_lease.guard && !job.cluster_lease)
                    throw std::runtime_error("cluster ownership expired before admission");
                request.id = id;
                bind_cohort_generation(job, request);
                request.retain = CacheWrites{job.cache_retention}.allowed();  // reuse stays the backend's (no_store keeps reads)
                request.cache_conversation = job.cache_conversation;
                if (cohort_.visible_prefill()) {
                    auto ticket = owner.reservation()->ticket;
                    ticket->request_visibility();
                    request.visible_age_ms = [ticket = std::move(ticket)] { return ticket->visible_age_ms(); };
                }
                if (job.sampling.temperature > 0.0 && !token_sampling_enabled(request.sampling))
                    throw std::invalid_argument("temperature is too small to sample with");
                if (home_ && owner_.turn) request.turn = owner_.turn(job);
                // A transform needs the full target row, including the first
                // prompt decision. Resolve demand before any rank builds its
                // traits, but construct the transaction after sampler setup.
                const auto* spec = job.constraint.get();
                const bool shared_transform = spec && !spec->program && !spec->logprobs && shared_logit_transforms() &&
                                              (spec->thinking ? shared_thinking_budget() : spec->transform.active());
                request.selection_reads_logits = shared_transform;
                if (owner_.prepare) owner_.prepare(job, request);
                if (spec && !request.selection) {
                    // JSON programs, scores and owner-specific policies still need an owner selection.
                    if (!shared_transform)
                        throw std::invalid_argument("selection: the engine did not bind this request's selection policy");
                    entry.mapped().selection = std::make_shared<LogitTransformSelection>(
                        job.constraint, request.prompt.size(), make_job_sampler(job.sampling, request.sampler_options));
                    request.selection = entry.mapped().selection;
                    request.selection_reads_logits = true;
                    request.sampling = {};  // the selection owns every draw, including on a drafted window
                }
                const auto output = request.resolved_output();
                if (output == CohortOutput::scores && !backend_.supports_final_logits())
                    throw std::invalid_argument("selection: this cohort backend cannot read final logits");
                if (owner_.finalize_scores) owner_.finalize_scores(output, request.traits);
                handle = owner.activate(0, true).state;
            } catch (const std::invalid_argument& error) {
                // a request error (sampling, an owner prepare refusal): HTTP 400, not the execution-failure default
                withdraw();
                try {
                    GenerationStats refused;
                    refused.error_status = 400;
                    refused.error_code = "invalid_request";
                    owner.refuse(std::move(refused), error.what());
                } catch (const std::bad_alloc&) {
                    owner.refuse_unavailable();  // the refusal text cannot be built: still a failure, never lost
                }
                continue;
            } catch (const std::bad_alloc&) {
                withdraw();
                owner.refuse_unavailable();
                continue;
            } catch (...) {
                withdraw();
                throw;
            }
            entry.mapped().handle = handle;
            // The lane is live. A failure from here to submission (the request's callbacks, its raw output, the
            // admission event, the decoder's queue) ends this request alone with the completion reserved above,
            // which needs no allocation; the decoder never saw it (submit is all-or-nothing) and the node is never
            // inserted. A failure other than an allocation is rethrown after the request has ended (owner defect).
            try {
                const auto prompt_size = static_cast<std::uint64_t>(request.prompt.size());
                request.prefilled = [&owner, handle, prompt_size](std::uint64_t rows) {
                    owner.publish_progress(handle, {GenerationPhase::prefill, rows, 0U, prompt_size});
                };
                const auto raw = host_pipeline_enabled() ? std::optional(owner.bind_raw_output(handle)) : std::nullopt;
                if (raw && *raw) {
                    request.cancelled = [output = *raw] { return output.cancelled(); };
                    request.publish = [output = *raw, prompt_size](std::span<const std::uint32_t> ids) {
                        return output.publish(prompt_size, ids);
                    };
                } else {
                    request.cancelled = [&owner, handle] { return owner.ticket_cancelled(handle); };
                    request.publish = [&owner, handle, prompt_size](std::span<const std::uint32_t> ids) {
                        owner.publish_progress(handle, {GenerationPhase::decode, prompt_size, 0U, prompt_size});
                        return owner.publish(handle, ids);
                    };
                }
                owner.notify_admitted(handle);
                cohort_.submit(std::move(request));
            } catch (const std::bad_alloc&) {
                end_reserved(entry.mapped().reserve, handle, withdraw);
                continue;
            } catch (...) {
                end_reserved(entry.mapped().reserve, handle, withdraw);
                throw;
            }
            requests_.insert(std::move(entry));
            if (timing) ++timing->admitted;
        }
    };
    admit();
    // A control wakeup or a refused request can leave every free slot
    // unchanged. Keep collecting until the deadline or capacity. A one-pass
    // burst restarts the window on each admitted arrival, up to its cap.
    bool gather = from_idle && !cohort_.idle() && owner_.arrival_gather.count() > 0 && owner.live() < slots_;
    if (gather && owner_.arrival_gather_lone_skip) {
        // No open client connection beyond the live and queued requests: nobody can submit inside the window.
        if (const auto open = owner.open_connections();
            open && *open <= static_cast<std::uint64_t>(owner.live()) + queue_.snapshot().queued) {
            gather = false;
            if (++lone_gather_skips_ == 1U || lone_gather_skips_ % 256U == 0U)
                std::fprintf(stderr, "strix-arrival-gather/v1 lone_skip=%llu open=%u live=%zu\n",
                             static_cast<unsigned long long>(lone_gather_skips_), *open, owner.live());
        }
    }
    if (gather) {
        const auto start = std::chrono::steady_clock::now();
        const bool grows = cohort_.burst_one_pass() && owner_.arrival_gather_max > owner_.arrival_gather;
        const auto cap = start + (grows ? owner_.arrival_gather_max : owner_.arrival_gather);
        // A forming burst (2+ admitted) widens its quiet window with the admitted count (burst_gather_quiet).
        const auto quiet = [&] {
            return grows ? burst_gather_quiet(owner_.arrival_gather, owner.live(), owner_.arrival_gather_max)
                         : owner_.arrival_gather;
        };
        auto deadline = std::min(cap, start + quiet());
        while (owner.live() < slots_ && !owner.stopping() && std::chrono::steady_clock::now() < deadline) {
            const auto before = owner.live();
            queue_.wait_for_work_until(deadline);
            admit();
            if (grows && owner.live() > before) deadline = std::min(cap, std::chrono::steady_clock::now() + quiet());
        }
        if (grows && cycle_receipt_enabled())
            std::fprintf(stderr, "strix-burst-gather/v1 gathered=%zu waited_us=%lld\n", owner.live(),
                         static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - start).count()));
    }
    if (owner_.live_requests) owner_.live_requests(owner.live());
    const bool ran_step = !cohort_.idle();
    if (ran_step) {
        if (owner_.scheduler_admin) apply_scheduler();
        const auto waiting = cycle_receipt_enabled() ? queue_.snapshot().queued : (queue_.has_queued_work() ? 1U : 0U);
        step_family_round_begin();  // STRIX_STEP_FAMILY_TIMER (a static load when off)
        if (budget) {
            const StepBudget::Scope budget_scope(budget);
            cohort_.step(waiting, timing);
            budget->end_step();  // the step's last device mark
        } else {
            cohort_.step(waiting, timing);
        }
        step_family_round_end();
        if (timing) timing->step_end = CohortHostStep::now();
        if (owner_.scheduler_admin || owner_.scheduler_metrics || home_) publish_scheduler();
    } else if (owner_.idle && owner.live() == 0 && !owner.reservation()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_idle_ >= owner_.idle_interval) {
            owner_.idle();
            last_idle_ = std::chrono::steady_clock::now();
        } else if (owner.blocking_turn()) {  // step(false) never blocks
            queue_.wait_for_work_until(last_idle_ + owner_.idle_interval);
        }
    }
    // An idle server returns the lanes whose hold expired (lazy lanes; the busy path does it inside step()).
    if (cohort_.idle() && owner.live() == 0 && !owner.reservation()) {
        if (const auto due = cohort_.idle_release_due()) {
            if (*due <= std::chrono::steady_clock::now()) (void)cohort_.release_idle_lanes();
            else if (!owner_.idle && owner.blocking_turn()) queue_.wait_for_work_until(*due);
        }
    }
    // The finished results are drained in the turn whose step released their lanes, before the next admission can give
    // such a lane to another request: an owner's annotate reads the lane's own receipt (the HIP runner's per-lane
    // result). The drain allocates nothing (storage reserved at submit) and cannot fail.
    const std::span<CohortResult> finished = cohort_.drain_finished();
    // Publish before completing the tickets, so a client can immediately poll /stats.
    // (Optional diagnostics: without host memory for them the drained results are still delivered below.)
    if (count_routes && !finished.empty()) try { publish_route_counters(finished.size()); } catch (const std::bad_alloc&) {}
    const auto build_completion = [&](const GenerationJob& job, const auto& taken, const CohortResult& result,
                                      GenerationStats& stats) {
        // A receipt the decoder could not build: the request ends with its reserved failure (deliver_completion).
        if (result.receipt_incomplete) throw std::bad_alloc();
        stats.prompt_tokens = job.prompt.size();
        stats.generated_tokens = result.ids.size();
        stats.cycles = result.steps;
        stats.proposed = result.drafted;
        stats.accepted = result.accepted;
        stats.ngram_rows = result.ngram_rows;
        stats.ngram_accepted = result.ngram_accepted;
        stats.sampling = result.sampling;
        stats.cached_tokens = result.restored;
        if (!result.sampling_receipt.empty())
            stats.engine_extra.emplace_back("sampling_receipt", result.sampling_receipt);  // copy: annotate still reads it from the result
        if (!result.lane_speculation.empty())
            stats.engine_extra.emplace_back("lane_speculation", result.lane_speculation);
        if (!result.ids.empty()) {
            const std::chrono::duration<double, std::milli> queued = taken.started - taken.submitted;
            stats.first_token_ms = queued.count() + result.first_ms - result.submit_ms;
            // The lane's service split on the decoder clock: submit -> first id (prompt service, interleaved with the
            // other lanes' steps) and first id -> done. Without them every cohort receipt read 0.
            stats.prefill_ms = result.first_ms - result.submit_ms;
            stats.decode_ms = result.done_ms > result.first_ms ? result.done_ms - result.first_ms : 0.0;
        }
        stats.finish = result.cancelled ? "cancelled" : result.finish == "context" ? "context" :
            ((result.finish == "stop" || (!result.ids.empty() &&
                std::ranges::find(job.stop_tokens, result.ids.back()) != job.stop_tokens.end()))
                ? "stop" : "length");
        if (owner_.scheduler_metrics && result.lane != UINT32_MAX) {
            Json metrics = Json::object();
            metrics.set("lane", Json(static_cast<std::uint64_t>(result.lane)));
            metrics.set("steps", Json(static_cast<std::uint64_t>(result.steps)));
            if (result.native_steps != 0U)
                metrics.set("native_steps", Json(static_cast<std::uint64_t>(result.native_steps)));
            metrics.set("restored_rows", Json(result.restored));
            metrics.set("leaf_replayed", Json(result.leaf_replayed));
            metrics.set("restored_reply_rows", Json(result.restored_reply));
            stats.engine_extra.emplace_back("cohort_scheduler", metrics.dump());
        }
        if (const auto admitted = requests_.find(result.id); admitted != requests_.end() && admitted->second.selection) {
            const auto& selection = *admitted->second.selection;
            if (selection.sampled()) stats.sampling = "sampling-v1";
            stats.constraint = selection.verdict(stats.finish, !result.error.empty(), result.drafted != 0U);
        }
        if (owner_.annotate) owner_.annotate(job, result, stats);
    };
    // Every finished request ends exactly once. Its completion is built in isolation: an allocation failure while
    // building it (stats, metrics, the owner's annotate) ends it with the failure reserved at admission, and a failure of
    // one request's hooks or completion never skips the later ones; the first such failure is rethrown after the last.
    std::exception_ptr first_failure;
    for (auto& result : finished) {
        const auto admitted = requests_.find(result.id);
        if (admitted == requests_.end()) {  // a broken contract: recorded, the later results are still delivered
            if (!first_failure) {
                try { throw std::logic_error("cohort result for an unknown request"); }
                catch (...) { first_failure = std::current_exception(); }
            }
            continue;
        }
        const auto handle = admitted->second.handle;
        const auto& taken = owner.inspect(handle);
        const auto& job = taken.job;
        try {
            if (owner_.finished) owner_.finished(job, result);
        } catch (...) {
            if (!first_failure) first_failure = std::current_exception();
        }
        try {
            const bool built = deliver_completion(admitted->second.reserve, [&](GenerationStats& stats, std::string& error) {
                build_completion(job, taken, result, stats);
                error = std::move(result.error);
            }, [&](GenerationStats stats, std::string error) {
                owner.complete_native(handle, std::move(stats), std::move(error));
            });
            // Ended with its reserved failure: the owner's annotate may not have run, so what its prepare stored is
            // dropped like any other refused request's (withdraw is a no-op for a record annotate already consumed).
            if (!built && owner_.withdraw) try { owner_.withdraw(result.id); } catch (...) {}
        } catch (...) {
            if (!first_failure) first_failure = std::current_exception();
        }
        requests_.erase(admitted);
    }
    const auto delivered = finished.size();
    cohort_.release_drained();  // the delivered results' ids and receipts (the span is not used past this point)
    if (first_failure) std::rethrow_exception(first_failure);
    if (host_timing_) {
        if (timing && timing->step_start != 0) {
            timing->finished = static_cast<unsigned>(delivered);
            timing->turn_end = CohortHostStep::now();
            if (budget) budget->add(*timing);
            if (timing != &host_timing_->budget_row) ++host_timing_->used;
        } else if (!timing && ran_step) {
            ++host_timing_->dropped;
        } else if (!ran_step && budget) {
            budget->idle_turn();
        }
        if (cohort_.idle()) host_timing_->flush();
    }
    if (owner_.live_requests) owner_.live_requests(owner.live());
}

} // namespace strix::serve
