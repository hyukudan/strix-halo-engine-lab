#pragma once

#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/serve/group_member_outcomes.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include "strix/serve/session_runtime.hpp"

#include <chrono>
#include <functional>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

namespace strix::serve {

// Common receipt for serial serving owners, including non-cohort workers.
Json route_counters_json(const exec::RouteCounters& counts, std::uint64_t finished_requests);

// Map the generation fields of a fresh lane, without changing its ownership,
// sampler acceptance policy, callbacks or cache settings.
void bind_cohort_generation(const GenerationJob& job, CohortRequest& request);

// Binds a CohortBackend to the shared HTTP session owner. The backend owns
// physical lane state. The runtime holds request leases and publishes tokens.
// This adapter serves request-only cohorts (greedy, or sampled when the backend reads final logits); retained
// prefixes are the backend's own (CohortBackend::restore / capture; no_store requests are not captured).
// Owner hooks of an engine bound to the cohort. Each is optional; none set = the plain request-only session.
struct CohortSessionHooks {
    std::function<void(const GenerationJob&)> validate;
    // The shared transform's selection_reads_logits demand is set before this
    // hook builds wire traits. The actual sampler uses the hook's final options.
    // May add default stops, sampler_options or context_tokens. Throwing
    // std::invalid_argument refuses the job like validate.
    std::function<void(const GenerationJob&, CohortRequest&)> prepare;
    // Called once per finished request with its result, before the runtime publishes the end.
    std::function<void(const GenerationJob&, const CohortResult&)> finished;
    // (Appended last: positional initialisers of the leading fields stay valid.)
    // Idle work of a pair engine (a heartbeat to the follower rank, e.g. ReplicatedCohort::keepalive): when set, the
    // owner never blocks in the queue while the cohort is idle; it waits for work at most idle_interval and calls idle()
    // whenever nothing runs and at least idle_interval has passed since the previous call. Unset: the owner blocks in
    // the queue while idle (the round-1 behaviour).
    std::function<void()> idle;
    std::chrono::milliseconds idle_interval{1000};
    // Called once per finished request after the shared stats are filled (finish reason included), before the end
    // is published: the owner adds what only it knows, e.g. the constraint verdict of a selection it built in
    // prepare (stats.constraint), or engine receipts (stats.engine_extra). Unset: the shared stats are published.
    std::function<void(const GenerationJob&, const CohortResult&, GenerationStats&)> annotate;
    // A request refused after prepare ran (it never reaches annotate): the owner drops what prepare stored for it.
    // Also called once for a request that ended with its reserved failure completion, whether or not annotate ran
    // (idempotent: dropping a record annotate already consumed does nothing).
    std::function<void(std::uint64_t)> withdraw;
    // Shared KV home (serve/cohort_lane_store.hpp): retained prompt prefixes, progress checkpoints and complete-turn
    // snapshots in the session layer's store, through the backend's lane state. identity unknown (the default) = off:
    // the backend's own restore / capture, as before. A backend without lane state refuses a known identity.
    CohortRetention retention{};
    // The named session of a job (complete-turn metadata and its byte bound); null = an ordinary request. When set, a
    // job naming a session (session / session_id) is admitted only if this returns its turn; unset, such jobs keep the
    // runtime's blanket refusal.
    std::function<std::shared_ptr<const CohortTurn>(const GenerationJob&)> turn;
    // Bind the authenticated scheduler route and shared request/Prometheus metrics when selected by the server.
    bool scheduler_admin = false;
    bool scheduler_metrics = false;
    // When the first request reaches an idle cohort, collect more arrivals
    // until this duration elapses or all slots fill. Active cohorts admit at
    // step boundaries. STRIX_SERVE_ARRIVAL_GATHER_MS=N (0..1000) overrides
    // the configured duration, including 0 to start immediately.
    static constexpr std::chrono::microseconds kArrivalGather{15000};
    std::chrono::microseconds arrival_gather{kArrivalGather};
    // With a one-pass burst (CohortConfig::burst_one_pass) the gather is a quiet window: each arrival it admits
    // restarts it, up to this total from the first arrival (the measured useful gather, 300 ms) or all slots
    // full. A lone request still waits only arrival_gather. STRIX_SERVE_ARRIVAL_GATHER_MAX_MS=N (0..1000) overrides
    // it; a cap at or below arrival_gather keeps the fixed window.
    static constexpr std::chrono::microseconds kBurstArrivalGatherMax{300000};
    std::chrono::microseconds arrival_gather_max{kBurstArrivalGatherMax};
    // Lone-request gather skip: when the front end reports its open client connections (SessionRuntime::
    // open_connections, bound by serve_session) and none is beyond the live and queued requests, no other client can
    // submit inside the window, so a request reaching the idle cohort starts at once instead of waiting arrival_gather
    // (a served C1 request: 15 ms). A burst client opens its connections before it sends, and an idle kept-alive
    // connection counts too, so both keep the gather. Unreported connections keep it as well.
    // STRIX_SERVE_ARRIVAL_GATHER_LONE=0 restores the fixed wait. Scheduling only: each request's ids equal its lone run.
    bool arrival_gather_lone_skip = true;
    // Output selections the owner builds in prepare (CohortRequest::selection): response_format programs, thinking
    // budgets, logprobs, logit transforms. The session advertises them to the shared admission (session::Capabilities)
    // only when set; default false: such jobs are refused before prepare, as before.
    // Logit transforms (penalties, logit_bias) are the exception: with logit_transforms unset, a backend that reads
    // final logits serves a request whose only selection policy is its transform through the shared
    // LogitTransformSelection (greedy or sampled, row by row over the reachable prefix of each window). Set
    // logit_transforms only for an owner that builds the transform's selection itself in prepare.
    bool constraints = false;
    bool thinking_budget = false;
    bool logprobs = false;
    bool logit_transforms = false;
    // Image jobs (GenerationJob::embeds): the owner resolves the job's table itself in prepare (its request fields and
    // engine state); the session advertises Capabilities::embed_rows and admits the table. Default false: refused.
    bool embed_rows = false;
    // The number of live requests, reported on the owner thread before each cohort step and at the end of every turn
    // (after finished requests left). A request-lifecycle device policy binds here, e.g. the dispatch keepalive lease
    // held while exactly one request is live (strix/device/dispatch_keepalive_lifecycle.hpp), never armed per step.
    // Unset: nothing is reported (scheduling and bits unchanged either way).
    std::function<void(std::size_t)> live_requests;
    // Optional ownership mailbox. Service runs on the forward owner after
    // committed decisions and before the next admission, including at idle.
    std::function<bool()> ownership_pending{};
    std::function<void(std::uint32_t)> service_ownership{};
    // Translate the resolved consumer into engine words after owner and shared
    // selections are built, before activation, prefix lookup or lane binding.
    std::function<void(CohortOutput, std::vector<std::uint32_t>& traits)> finalize_scores{};
    // Opt into the session's greedy and sampled thinking-budget-v1 selection, including transforms.
    // The API checks the loaded tokenizer and stop tokens before advertising or accepting it.
    bool shared_thinking_budget = false;
};

// The quiet window of a one-pass burst gather after `admitted` requests (the reference V1 scheduler takes every
// arrival of a step; a client burst reaches the server spread over HTTP accept and tokenization): one base window
// per admitted request, so a burst that is clearly forming (2+ admitted) waits longer for its tail, bounded by the
// gather cap. A lone request (admitted <= 1) keeps the base window: C1 latency is unchanged.
[[nodiscard]] constexpr std::chrono::microseconds burst_gather_quiet(std::chrono::microseconds base, std::size_t admitted,
                                                                     std::chrono::microseconds cap) noexcept {
    if (admitted <= 1U || base.count() <= 0) return base;
    const auto room = cap.count() / base.count();
    const auto scale = static_cast<long long>(admitted) < room ? static_cast<long long>(admitted) : room;
    return scale > 1 ? std::chrono::microseconds(base.count() * scale) : base;
}

[[nodiscard]] Json cohort_timeline_json(const CohortTimelineEvent&);

class CohortSession final : private session::Engine {
public:
    CohortSession(GenerationQueue&, CohortBackend&, CohortConfig, CohortSessionHooks = {});
    // A validate callable alone (the round-1 form). A template, so a braced `{}` fourth argument selects the hooks
    // overload above instead of being ambiguous between the two.
    template <class Validate>
        requires(!std::is_same_v<std::remove_cvref_t<Validate>, CohortSessionHooks> &&
                 std::is_constructible_v<std::function<void(const GenerationJob&)>, Validate>)
    CohortSession(GenerationQueue& queue, CohortBackend& backend, CohortConfig config, Validate&& validate)
        : CohortSession(queue, backend, std::move(config),
                        validate_hooks(std::function<void(const GenerationJob&)>(std::forward<Validate>(validate)))) {}
    ~CohortSession() override;
    SessionRuntime& runtime() { return runtime_; }
    // Test hook: the decoder clock advances a fixed step (ms) per read instead of the wall clock; 0 = wall clock.
    void set_fake_clock(double ms_per_read) noexcept { cohort_.set_fake_clock(ms_per_read); }
    void configure_api(ApiConfig&) const;
    // The shared KV home (null = retention off). Owner-thread reads only (stats between turns, named lookups).
    [[nodiscard]] CohortLaneStore* lane_store() noexcept { return home_.get(); }
    [[nodiscard]] std::optional<PrefixCacheEvictionStatus> prefix_cache_eviction_status() const {
        return home_ ? std::optional<PrefixCacheEvictionStatus>(home_->prefix_cache_eviction_status()) : std::nullopt;
    }
    [[nodiscard]] CohortCacheStats cache_stats() const noexcept;

private:
    static CohortSessionHooks validate_hooks(std::function<void(const GenerationJob&)> validate) {
        CohortSessionHooks hooks;
        hooks.validate = std::move(validate);
        return hooks;
    }
    session::Capabilities caps() const override;
    void bind_embeds(session::KvHandle&, std::shared_ptr<const session::EmbedTable> table) override;
    profile::ExecutionReceipt receipt() const override { return {}; }
    void prefill(std::span<const std::uint32_t>, session::KvHandle&) override;
    session::StepResult decode(session::KvHandle&, const session::SamplerState&) override;
    void turn(SessionRuntime&);
    void apply_scheduler();
    void publish_scheduler();
    void publish_route_counters(std::size_t finished);
    [[nodiscard]] Json route_stats() const;
    [[nodiscard]] Json scheduler_admin(const HttpRequest&) const;
    [[nodiscard]] std::string scheduler_metrics() const;

    GenerationQueue& queue_;
    CohortBackend& backend_;
    CohortSessionHooks owner_;
    std::uint32_t slots_;
    QueueSelection queue_selection_;
    double queue_max_wait_ms_;
    const std::uint32_t prompt_slice_;
    const std::uint32_t prompt_slice_decoding_;
    const PrefillGroupPolicy prompt_group_;
    std::unique_ptr<CohortLaneStore> home_;  // before cohort_: the decoder borrows it (CohortConfig::lane_home)
    CohortDecoder cohort_;
    session::KvStore store_;
    // Written by the serial owner, copied only at completion boundaries.
    struct RouteSnapshot {
        exec::RouteCounters counts;
        std::uint64_t finished_requests = 0;
    };
    exec::RouteCounters route_counters_;
    mutable std::mutex route_snapshot_mutex_;
    RouteSnapshot route_snapshot_;
    SessionRuntime runtime_;
    struct HostTiming;
    std::unique_ptr<HostTiming> host_timing_;
    // Each admitted request: its owner handle and the failure completion reserved at admission, which ends it once
    // without allocating when its completion cannot be built (serve::deliver_completion).
    struct Admitted {
        session::KvHandle handle;
        ReservedCompletion<GenerationStats> reserve;
        std::shared_ptr<LogitTransformSelection> selection{};  // shared row selection, if any
    };
    // The session itself executes these policies when the backend reads final logits.
    [[nodiscard]] bool shared_logit_transforms() const;
    [[nodiscard]] bool shared_thinking_budget() const;
    std::map<std::uint64_t, Admitted> requests_;
    std::uint64_t next_request_ = 0;
    std::chrono::steady_clock::time_point last_idle_{};
    std::uint64_t lone_gather_skips_ = 0;  // owner thread: idle starts that skipped the gather (no other connection)
    struct SchedulerCounters {
        std::uint64_t steps = 0, decode_passes = 0, step_rows = 0, units = 0, prompt_rows = 0;
        std::uint64_t mixed_prefill_passes = 0, prompt_groups = 0, grouped_prompts = 0, gap_overshoots = 0;
        double step_s = 0, prefill_s = 0;
        CohortCacheStats cache{};
        [[nodiscard]] SchedulerCounters since(const SchedulerCounters&) const noexcept;
    };
    mutable std::mutex scheduler_mutex_;
    SchedulerCounters scheduler_;
    mutable SchedulerCounters scheduler_baseline_;
    mutable std::uint64_t scheduler_epoch_ = 0;
    mutable double requested_gap_ms_;
    double applied_gap_ms_;
};

} // namespace strix::serve
