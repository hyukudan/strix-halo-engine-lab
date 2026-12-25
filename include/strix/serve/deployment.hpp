#pragma once

#include "strix/serve/adaptive_cluster.hpp"
#include "strix/serve/engine.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/json.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace strix::serve {

struct ServeCapacity {
    std::uint64_t slots_total = 0, slots_busy = 0;
    // Unknown is null, never an invented amount of allocatable KV memory.
    std::optional<std::uint64_t> kv_bytes_free;
    std::uint64_t queue_depth = 0;
    // The layout of the KV store kv_bytes_free counts: the bytes one context position takes in it and its size.
    // A replica router that reserves KV per estimated token reads them (strix-router --kv-bytes-per-token worker).
    // 0 = not published. The status carries them only beside a kv_bytes_free: a credit per token without a free
    // amount to spend it against would make every placement look too large.
    std::uint64_t kv_bytes_per_token = 0, kv_bytes_total = 0;
    // Included in slots_busy and already deducted from kv_bytes_free.
    // These counts and the epoch must come from the same capacity snapshot.
    std::uint64_t shadow_slots = 0, shadow_kv_bytes = 0, shadow_epoch = 0;
};

// Reports only the KV allocations of usable, materialized slots. Lazy growth is not a KV credit.
[[nodiscard]] inline ServeCapacity fixed_slot_capacity(std::uint64_t slots, std::uint64_t running,
    std::uint64_t queued, std::optional<std::uint64_t> kv_bytes_per_slot) {
    ServeCapacity capacity{slots, running, std::nullopt, queued};
    const auto idle = slots > running ? slots - running : 0U;
    if (kv_bytes_per_slot && (idle == 0U || *kv_bytes_per_slot <= UINT64_MAX / idle))
        capacity.kv_bytes_free = idle * *kv_bytes_per_slot;
    return capacity;
}

// A worker whose slots share one KV pool of `pool_positions` positions in `pool_bytes` bytes: the pool's free bytes
// and its layout. The bytes per position are rounded up (and include the pool's own slack), so the credit a router
// reserves for a token is never below what the token takes. A pool without positions publishes no layout.
[[nodiscard]] inline ServeCapacity pooled_kv_capacity(std::uint64_t slots, std::uint64_t running, std::uint64_t queued,
    std::uint64_t pool_free_bytes, std::uint64_t pool_bytes, std::uint64_t pool_positions) {
    ServeCapacity capacity{slots, running, pool_free_bytes, queued};
    if (pool_positions != 0U && pool_bytes != 0U) {
        capacity.kv_bytes_per_token = pool_bytes / pool_positions + (pool_bytes % pool_positions != 0U ? 1U : 0U);
        capacity.kv_bytes_total = pool_bytes;
    }
    return capacity;
}

// Only a service that coordinates both physical owners binds this contract.
// Acquire verifies the live peer incarnation, reserves capacity on all needed
// ranks and waits for publication of the requested ownership. Empty = decline
// before dispatch. The returned guard lives through cancellation and cleanup.
struct ClusterBinding {
    ClusterWorker worker;
    std::function<ClusterLease(bool joint, std::string_view peer, const HttpRequest&)> acquire;
    std::function<Json()> status{};
};

struct DeviceMemoryStatus {
    std::uint64_t device_total_bytes = 0;
    std::optional<std::uint64_t> device_free_bytes;
    std::optional<std::uint64_t> device_used_bytes;
    std::uint64_t weights_bytes = 0;
    std::uint64_t kv_state_bytes = 0;
    std::uint64_t workspace_bytes = 0;
    std::optional<bool> unified_memory;
};

struct SpeculationStatus {
    bool enabled = false;
    std::string kind;     // "mtp" | "dspark" | "dflash2" | "dfly2" | "lookup" | "multi"
    std::string profile;
    std::uint64_t cycles = 0;
    std::uint64_t proposed = 0;
    std::uint64_t accepted = 0;
};

struct TransportStatus {
    std::uint32_t world = 1;
    std::uint32_t rank = 0;
    std::string mode;
    std::string link;
    std::optional<bool> peer_responsive;
    std::uint64_t exchanges = 0;
    std::uint64_t bytes_sent = 0;
    std::optional<double> mean_exchange_us;
};

[[nodiscard]] std::string profile_from_execution_identity(std::string_view identity);

// Bind Plan::to_json() and Plan::hash() without depending on deployment resolver types.
// Install before serving; callbacks must be safe on concurrent HTTP threads.
struct DeploymentCallbacks {
    std::function<std::string()> deployment_json;
    std::function<std::string()> deployment_id;
    std::function<ServeCapacity()> capacity_provider;
    // Identity of what a request executes (pack, tier, numerical profile, levers). A replica router admits only
    // workers with equal values, so a request returns the same tokens whichever replica serves it.
    std::function<std::string()> execution_identity;
    std::optional<ClusterBinding> cluster{};
    std::uint32_t phase_prompt_rows = 0; // bound co-forward limit, zero when unavailable
};

// The execution identity of a worker for families that do not compose their own (DeploymentCallbacks above):
// "strix-worker-v1|family|weights|tier|levers". `family` is the registry family key, `weights` a stable digest of the
// loaded weights that the family already computes (its manifest or pack content identity), `tier` the resolved profile
// name and `levers` the family's text of every other value that changes tokens (KV storage, drafter, route, rank
// layout, sampling defaults). Equal text on two workers of one build means equal tokens for the same request.
// family, weights and tier must be non-empty and free of '|'; levers is the free tail. std::invalid_argument otherwise.
[[nodiscard]] std::string worker_execution_identity(std::string_view family, std::string_view weights,
    std::string_view tier, std::string_view levers);
// Installs worker_execution_identity() as callbacks.execution_identity unless the engine already set one. The text is
// composed once, here, so a malformed part fails at startup and never on a status probe.
void bind_worker_execution_identity(DeploymentCallbacks& callbacks, std::string_view family, std::string_view weights,
    std::string_view tier, std::string_view levers);

// Keep direct backend requests in the same drain accounting without changing generation counters.
class QueueExternalWork {
public:
    explicit QueueExternalWork(GenerationQueue& queue) : queue_(queue.try_begin_external_work() ? &queue : nullptr) {}
    ~QueueExternalWork() { if (queue_) queue_->finish_external_work(); }
    explicit operator bool() const { return queue_ != nullptr; }
    QueueExternalWork(const QueueExternalWork&) = delete;
    QueueExternalWork& operator=(const QueueExternalWork&) = delete;
private:
    GenerationQueue* queue_;
};

// Dispatch-time admission (replica router). The router names the worker instance and the execution it admitted on
// the request that carries the work; a worker that is not that instance, or no longer executes that identity (a
// restart or replacement at the same socket between status sweeps), refuses with 409 and kRefusalHeader before any
// work starts, so the router can quarantine it and place the request elsewhere.
inline constexpr std::string_view kExpectWorkerHeader = "x-strix-expect-worker";
inline constexpr std::string_view kExpectExecutionHeader = "x-strix-expect-execution";
inline constexpr std::string_view kPrefixBlockBytesHeader = "x-strix-prefix-block-bytes";
inline constexpr std::string_view kRefusalHeader = "x-strix-refusal";
inline constexpr std::string_view kRefusalWorkerIdentity = "worker-identity";
inline constexpr std::string_view kRefusalClusterOwnership = "cluster-ownership";
// A worker that checked the expectations above and accepted the placement names its instance on the response head, so
// the router relays only work an admitted worker verified (a legacy worker at the same socket ignores the expectation
// headers and never sends this one).
inline constexpr std::string_view kAdmittedWorkerHeader = "x-strix-admitted-worker";
inline constexpr std::string_view kClusterOwnershipHeader = "x-strix-cluster-ownership";
inline constexpr std::string_view kClusterPeerHeader = "x-strix-cluster-peer";
inline constexpr std::string_view kClusterGroupHeader = "x-strix-cluster-group";
inline constexpr std::string_view kAdmittedEpochHeader = "x-strix-admitted-epoch";
inline constexpr std::string_view kAdmittedOwnershipHeader = "x-strix-admitted-ownership";
[[nodiscard]] bool generation_route(const HttpRequest& request);
bool refuse_unavailable_ownership(const HttpRequest& request, HttpResponseWriter& response,
    const DeploymentCallbacks& callbacks, ClusterLease& lease);
// This process's worker instance (random per process, published as worker_instance_id on the status).
[[nodiscard]] const std::string& worker_instance_id();
// Empty when the request may run on the worker `instance` executing `execution`; otherwise the reason for the 409.
[[nodiscard]] std::string dispatch_identity_refusal(const HttpRequest& request, std::string_view instance,
    std::string_view execution);
void send_dispatch_refusal(HttpResponseWriter& response, std::string_view why);
// Sends the 409 and returns true on a mismatch. Call after authorization, before any route that starts work.
bool refuse_unexpected_worker(const HttpRequest& request, HttpResponseWriter& response, const DeploymentCallbacks& callbacks);

void deployment_health(Json& health, const DeploymentCallbacks& callbacks);
void deployment_status(Json& status, const DeploymentCallbacks& callbacks,
    const GenerationQueue& queue, std::uint64_t slots_total);
// Call after the server's authorization check. Does not terminate or cancel running work.
bool handle_deployment_route(const HttpRequest& request, HttpResponseWriter& response,
    GenerationQueue& queue, const DeploymentCallbacks& callbacks,
    const std::function<void()>& on_drain = {});

} // namespace strix::serve
