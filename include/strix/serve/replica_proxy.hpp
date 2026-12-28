#pragma once

// Front end glue of the two-replica router: reads each replica's status route, asks ReplicaRouter where a request
// goes and passes the request and its response through unchanged. Model-agnostic: response bytes are never changed.
// With the priced policy it reads the SSE framing of generation streams to time their token events.

#include "strix/serve/http_client.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/replica_router.hpp"
#include "strix/serve/skeleton_orchestrator.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix::serve {

struct ReplicaEndpoint {
    std::string host;
    std::uint16_t port = 0;
};
// "host:port" or "http://host:port[/]". URI IPv6 zones use "%25"; bare socket hosts use "%".
[[nodiscard]] std::optional<ReplicaEndpoint> parse_replica_endpoint(std::string_view text);
// Reject unresolved endpoints and overlaps between their resolved TCP destinations.
void require_distinct_replicas(const std::vector<ReplicaEndpoint>& replicas);

struct ReplicaProxyConfig {
    std::vector<ReplicaEndpoint> replicas;
    std::string status_target = "/api/status";
    int connect_timeout_ms = 2000;
    int status_timeout_ms = 2000;
    // Longest silence accepted from a replica on a forwarded request. optimal sets 60 s; explicit 0 = no limit.
    int idle_timeout_ms = 0;
    std::size_t affinity_entries = 4096;
    std::size_t block_bytes = 1024;
    // count = requests in flight; tokens = outstanding token estimates; priced = milliseconds from the prefill
    // and decode ledgers and the live speed estimators. The CLI's default optimal preset enables priced, the
    // idle-peer guard and the slot cap. Direct construction retains the incumbent settings below.
    WorkPolicy work = WorkPolicy::count;
    bool pair = false;  // use the pair capacity tie-break and report the active serving form
    // Opt-in heterogeneous routing (e.g. CUDA + HIP replicas): allow differing execution_identity across independent
    // workers while still requiring distinct worker_instance_id, matching model (when published), and identical
    // non-empty execution_identity within any lockstep/TP cluster group. Default false preserves fail-closed identical
    // execution_identity admission.
    bool allow_heterogeneous = false;
    // KV bytes reserved per estimated token at placement. 0 (default) = no KV is reserved, unless
    // kv_from_workers adopts the value the workers publish in their status capacity (`kv_bytes_per_token`).
    std::uint64_t kv_bytes_per_token = 0;
    bool kv_from_workers = false;  // enabled by optimal; a non-zero kv_bytes_per_token wins
    // With kv_from_workers: adopt the published value only while every healthy worker publishes both
    // `kv_bytes_per_token` and `kv_bytes_free`; otherwise reserve nothing, so a worker that publishes no KV is never
    // excluded by the credit (the `--preset optimal` KV form, strix/serve/router_options.hpp).
    bool kv_require_every_worker = false;
    // Name of the policy preset the switches above came from (the CLI defaults to "optimal"), reported by
    // GET /router/status. Reporting only: the switches themselves decide placement.
    std::string policy_preset = "incumbent";
    bool idle_peer_guard = false;  // an idle replica takes a request from a busy replica that holds its prefix
    bool slot_cap = false;         // never forward more generation requests to a worker than its slots_total
    bool session_escape_when_full = false; // escape a full pinned holder to an idle peer for full-prompt requests
    // Idle-peer guard: shortest matched prefix (estimated tokens) a busy holder keeps. 0 = by block size: one block
    // with the priced policy, whose cost comparison decides; 16 blocks with the others, which have no other test.
    std::uint64_t guard_min_prefix_tokens = ReplicaRouterOptions::kGuardPrefixAuto;
    // Priced policy: the holder keeps the request while what it costs there beyond the decode both replicas would
    // pay (prefill ahead of it, its unmatched prompt, the cohort term) is below this times the idle peer's.
    double guard_cost_ratio = 0.85;
    // Decode slowdown per request already decoding on a replica (priced policy). A device property: 0 unless the
    // deployment states it.
    double cohort_dilation = 0.0;
    std::uint32_t estimator_warmup_samples = 1;     // samples discarded after a start, a replacement, a recovery
    std::uint32_t estimator_stale_placements = 32;  // placements after which an unsampled estimate is retried; 0 = never
    // Requests that may wait for a slot when every worker is at its cap. kAutoMaxQueued = four times the healthy
    // workers' slots; 0 = no queue (a saturated placement is answered 503 at once).
    static constexpr std::size_t kAutoMaxQueued = static_cast<std::size_t>(-1);
    std::size_t max_queued = kAutoMaxQueued;
    int queue_timeout_ms = 180000;     // longest wait for a slot; then 503 with Retry-After
    // Shortest prompt first; each waited ms counts as this many fewer tokens. A short prompt's head start is bounded
    // by half of queue_timeout_ms.
    double queue_aging_tokens_per_ms = 8.0;
    std::optional<ClusterPolicy> cluster{};
};

class ReplicaProxy;

// Non-blocking RAII reservation lease holding two idle replicas for decoupled ring_prefill.
// Acquired atomically via ReplicaProxy::try_acquire_ring_lease(); releases both replicas on
// completion, cancellation, error, or scope exit (or releases the peer early via release_peer()).
class RingLeaseGuard {
public:
    RingLeaseGuard() noexcept = default;
    RingLeaseGuard(const RingLeaseGuard&) = delete;
    RingLeaseGuard& operator=(const RingLeaseGuard&) = delete;
    RingLeaseGuard(RingLeaseGuard&& other) noexcept;
    RingLeaseGuard& operator=(RingLeaseGuard&& other) noexcept;
    ~RingLeaseGuard();

    [[nodiscard]] explicit operator bool() const noexcept { return active(); }
    [[nodiscard]] bool active() const noexcept { return proxy_ != nullptr && held_mask_ != 0U; }
    [[nodiscard]] bool holds_primary() const noexcept {
        return proxy_ != nullptr && primary_ < 64U && ((held_mask_ >> primary_) & 1U) != 0U;
    }
    [[nodiscard]] bool holds_peer() const noexcept {
        return proxy_ != nullptr && peer_ < 64U && ((held_mask_ >> peer_) & 1U) != 0U;
    }
    [[nodiscard]] std::size_t primary() const noexcept { return primary_; }
    [[nodiscard]] std::size_t peer() const noexcept { return peer_; }
    [[nodiscard]] std::uint64_t primary_generation() const noexcept { return primary_generation_; }
    [[nodiscard]] std::uint64_t peer_generation() const noexcept { return peer_generation_; }
    [[nodiscard]] std::uint64_t held_mask() const noexcept { return held_mask_; }

    // Releases only the peer node (e.g., when ring prefill finishes and decode stays on primary).
    // Idempotent; returns true if the peer was held and released by this call.
    bool release_peer() noexcept;
    // Releases all remaining held nodes (primary and peer). Idempotent.
    void release() noexcept;

private:
    friend class ReplicaProxy;
    RingLeaseGuard(ReplicaProxy* proxy, std::size_t primary, std::size_t peer,
                   std::uint64_t primary_gen, std::uint64_t peer_gen) noexcept;

    ReplicaProxy* proxy_ = nullptr;
    std::size_t primary_ = kNoReplica;
    std::size_t peer_ = kNoReplica;
    std::uint64_t primary_generation_ = 0;
    std::uint64_t peer_generation_ = 0;
    std::uint64_t held_mask_ = 0;
};

class ReplicaProxy {
public:
    explicit ReplicaProxy(ReplicaProxyConfig config);

    // Before serving a policy-validated placement, verify a distinct worker instance per endpoint and
    // pin the socket address that reported it. Throws if any endpoint cannot establish its own identity.
    void admit_distinct_workers();

    // Reads every replica's status route once (blocking, at most status_timeout_ms each). A replica that stops
    // answering, or reports failed/draining, is skipped until a later refresh sees it healthy again; a replica that
    // was healthy and is not any more loses its recorded sessions and prefixes (it may have restarted).
    void refresh();

    // HttpHandler body. Routes owned by the router: GET/HEAD /, /dashboard, /metrics (router-native Prometheus
    // series; scrape workers directly for worker strix_* metrics), /router/status, /status, /health and /v1/health.
    // A session delete (DELETE /v1/sessions/<id>) is sent to every healthy replica: a session that moved while its
    // holder was away, or that an earlier router placed elsewhere, can exist on more than one worker. The answer
    // relayed is a success when any replica deleted it (the holder's first), else the holder's, else the first;
    // `X-Strix-Fanout` carries the number of replicas that answered. A session command a replica answers with
    // success binds the session to it; no other control request binds or moves a session.
    // Everything else is forwarded to one replica. Only generation requests hold a worker slot: with the slot cap on
    // and every worker at its cap a generation waits for a completion (bounded by max_queued and queue_timeout_ms,
    // then 503 with Retry-After), behind the requests already waiting; control requests are forwarded at once. A
    // request is sent again to another replica only when no byte of it left this host (connection refused); after
    // that a failure is answered with 502, never with a second attempt. With the priced policy the first token event
    // of an SSE generation stream moves its request from the router's prefill ledger to decode and feeds the
    // time-to-first-token estimator, and a completed stream feeds the per-event estimator. Comment frames and the
    // events a worker sends before prefill ends are not token events. A generation that is not an SSE stream holds
    // its slot, stays in the prefill ledger until it completes and gives no sample (`unmeasured_generations`).
    void handle(const HttpRequest& request, HttpResponseWriter& response);

    [[nodiscard]] std::vector<ReplicaState> states() const;
    [[nodiscard]] Json status() const;
    [[nodiscard]] std::string metrics() const;
    // Total generation slots across currently healthy replicas (for sizing SkeletonOrchestrator::slots).
    [[nodiscard]] std::uint32_t healthy_slots() const;
    // Cluster-wide skeleton slot capacity when >= 2 replicas are healthy, or 0 when degraded to
    // single-node (< 2 healthy replicas) so ApiConfig::skeleton_cluster_slots_provider falls back
    // cleanly to local http_slots.
    [[nodiscard]] std::uint32_t skeleton_cluster_slots() const;
    // Non-blocking atomic 2-node reservation for decoupled ring_prefill. Succeeds only when both
    // `primary` and `peer` are distinct, healthy, idle, and not already ring-leased; otherwise
    // returns an inactive RingLeaseGuard without blocking or partial reservation.
    [[nodiscard]] RingLeaseGuard try_acquire_ring_lease(std::size_t primary, std::size_t peer);
    // Bitmask of replicas currently held by active RingLeaseGuard reservations.
    [[nodiscard]] std::uint64_t ring_leased_mask() const noexcept;
    // Builds a SkeletonOrchestrator::BranchDispatchFn that fans out independent branches across
    // healthy DP2/DPN replicas over HTTP (/v1/completions with exact token IDs, SSE streaming,
    // strix.skeleton="off", and socket-close cancellation). Falls back to local_queue when fewer
    // than 2 replicas are healthy (single-node mode).
    [[nodiscard]] BranchDispatchFn make_skeleton_branch_dispatch(
        const ApiTokenizer& tokenizer,
        GenerationQueue* local_queue = nullptr,
        std::size_t local_replica = kNoReplica);

private:
    friend class RingLeaseGuard;
    void release_ring_lease_bits(std::uint64_t mask) noexcept;
    struct Counters {
        std::uint64_t forwarded = 0, failed = 0, by_session = 0, by_prefix = 0, by_load = 0, refused = 0, unverified = 0;
        std::uint64_t by_fanout = 0;   // session deletes sent here as one of every healthy replica
        std::uint64_t prefix_evictions_synced = 0; // /api/status prefix_cache eviction epoch syncs applied
    };
    struct Placed {
        std::size_t replica = kNoReplica;
        std::uint64_t generation = 0;
        RouteReason reason = RouteReason::none;
        std::string expect_worker;
        std::string expect_execution;
        std::string ownership, group, peer;
        ClusterExecutionMode mode = ClusterExecutionMode::count;
        bool stale = false;   // a queued attempt whose turn ended before it could place (capacity changed)
    };
    void forward(const HttpRequest& request, HttpResponseWriter& response);
    void delete_session(const HttpRequest& request, HttpResponseWriter& response, std::string_view session);
    // The request as it leaves for `replica`: hop-by-hop headers dropped, dispatch-time admission headers added.
    [[nodiscard]] HttpClientRequest outgoing(const HttpRequest& request, std::size_t replica,
        const std::string& expect_worker, const std::string& expect_execution) const;
    // A worker that refused or did not verify a placement, or failed after the request left: out of rotation until
    // the next status sweep admits it again. No-op when the slot's worker or health changed since `generation`.
    // Caller holds mutex_; returns whether the quarantine was applied.
    bool quarantine(std::size_t replica, std::uint64_t generation);
    // `turn`: the admission queue's turn of a waiting request. Its placement happens only while that turn is current.
    Placed place(RouteRequest& route, std::uint64_t excluded, std::optional<std::uint64_t> turn = {},
                 AdmissionDrain* drain = nullptr);
    void capacity_changed();  // caller holds mutex_: wakes the admission queue in step with the change
    // Caller holds mutex_: detect prefix_cache eviction epoch changes on a live worker and drop stale prefix affinity.
    void sync_prefix_evictions(std::size_t replica, const ReplicaState& prev, const ReplicaState& next);
    [[nodiscard]] std::uint64_t kv_bytes_per_token() const;  // caller holds mutex_
    ReplicaState probe(std::size_t replica, const std::string& connect_host) const;

    ReplicaProxyConfig config_;
    ReplicaRouter router_;
    mutable std::mutex mutex_;
    std::vector<std::string> connect_hosts_; // populated once by policy admission, before serving
    std::string admitted_execution_;         // the workers' common execution_identity (empty: not published or heterogeneous)
    std::string admitted_model_;             // the workers' common model_id when heterogeneous admission saw one
    struct AdmittedGroupRole {
        std::string group;
        std::uint32_t rank = 0;
        std::string execution_identity;
    };
    std::vector<AdmittedGroupRole> admitted_roles_; // exact per-replica (group, rank, exec) pinned at admission
    bool has_admitted_group_ = false;
    std::uint64_t status_sweep_ = 0;
    std::vector<ReplicaState> states_;
    std::vector<std::uint64_t> generations_; // advances when a slot's worker or availability changes
    std::vector<Counters> counters_;
    AdmissionQueue queue_;
    std::array<std::uint64_t, static_cast<std::size_t>(ClusterExecutionMode::count)> acknowledged_{};
    std::uint64_t ownership_declines_ = 0;
    std::uint64_t ring_leased_mask_ = 0;
    std::atomic<std::uint64_t> retried_{0}, unplaced_{0}, queued_total_{0}, queue_timeouts_{0}, queue_rejected_{0},
        unmeasured_{0};
};

// Executes one Skeleton-of-Thought branch job on the cluster worker selected by ReplicaRouter.
// Must return a live GenerationTicket (streaming tokens and honoring cancel()), or nullptr if
// that worker cannot accept the branch.
using ClusterWorkerDispatchFn = std::function<std::shared_ptr<GenerationTicket>(
    std::size_t replica,
    std::size_t branch_index,
    GenerationJob job)>;

struct ClusterBranchDispatchOptions {
    // Cluster placement router (non-owning; must outlive the returned BranchDispatchFn).
    ReplicaRouter* router = nullptr;
    // Current per-replica health/capacity snapshot matching router->replicas().
    std::function<std::vector<ReplicaState>()> states_provider;
    // Dispatches a branch to the replica chosen by ReplicaRouter.
    ClusterWorkerDispatchFn worker_dispatch;
    // Optional local queue used as automatic fallback on single-node (< 2 healthy workers)
    // or when local_replica is selected.
    GenerationQueue* local_queue = nullptr;
    // Optional replica index corresponding to this local process (kNoReplica = none).
    std::size_t local_replica = kNoReplica;
    // Optional external mutex synchronizing router->place() / finished() (e.g. ReplicaProxy::mutex_).
    std::mutex* router_mutex = nullptr;
    // Optional notification called under router_mutex after router->finished() releases a slot.
    std::function<void()> on_capacity_changed;
    // Optional bitmask provider of replicas currently held by an exclusive ring lease.
    // Invoked under router_mutex when router_mutex is set.
    std::function<std::uint64_t()> leased_mask_provider;
};

// Builds a SkeletonOrchestrator::BranchDispatchFn that distributes branches across all healthy
// DP2/DPN workers via ReplicaRouter, releases each router slot cleanly on branch completion or
// cancellation, and automatically falls back to local_queue on a single-node deployment.
[[nodiscard]] BranchDispatchFn make_cluster_branch_dispatch(ClusterBranchDispatchOptions options);

} // namespace strix::serve
