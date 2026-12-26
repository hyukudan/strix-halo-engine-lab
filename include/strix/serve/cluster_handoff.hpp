#pragma once

#include "strix/dist/transport.hpp"
#include "strix/pair/lockstep.hpp"
#include "strix/serve/adaptive_cluster.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace strix::serve {

struct DeploymentCallbacks;
struct HttpRequest;

// Physical ownership is distinct from a routing recommendation. Only the
// forward owner can change it. Other threads may request a switch and must
// wait for the binding's publication before using the released device.
enum class ClusterOwnership : std::uint32_t { joint, local, failed, closed };

// Issued by the binding from the admitted execution and state plans for
// this rank. An absent component must be attested as requiring no peer.
struct ClusterReplicaPlan {
    std::uint64_t execution = 0, layout = 0;
    bool whole_weights = false, whole_kv = false, whole_recurrent = false;
    [[nodiscard]] bool complete() const noexcept {
        return execution && layout && whole_weights && whole_kv && whole_recurrent;
    }
};

// Maximum per-lane checkpoints carried in a single multi-lane handoff vote.
inline constexpr std::uint32_t kMaxClusterHandoffLanes = 1024U;

struct ClusterCheckpoint {
    std::uint64_t request = 0;
    std::uint64_t frontier = 0;      // number of committed positions
    std::uint64_t execution = 0;     // model, numerics, profile and draft contract
    std::uint64_t layout = 0;        // fully resident local weights and compatible state layout
    std::uint64_t state = 0;         // canonical KV, recurrent, conv and auxiliary state
    std::uint64_t continuation = 0;  // next input, sampling, RNG and drafter frontier
    std::uint32_t lanes = 0;         // 0 = idle boundary, 1 = one active lane (v1 single-lane or per-lane entry)
    std::uint32_t lane = 0;          // physical lane/slot index for per-lane checkpoints (0 in v1 single-lane)
    bool operator==(const ClusterCheckpoint&) const = default;

    // Zero denotes a missing receipt. Idle has no per-request payload.
    [[nodiscard]] bool complete() const noexcept {
        if (!execution || !layout) return false;
        if (lanes == 0) return !request && !frontier && !state && !continuation && lane == 0;
        return lanes == 1 && request && frontier && state && continuation;
    }
};

struct ClusterHandoffHooks {
    // Drain graph replay, device sends and delayed commits, check sticky errors,
    // then describe the actual installed state. Empty = not ready, e.g. a
    // pending verify, incomplete prompt, stale peer or occupied local worker.
    std::function<std::optional<ClusterCheckpoint>(ClusterOwnership)> quiesce;
    // Prepare the selected graph and ownership, keeping its launch gate closed.
    std::function<void(ClusterOwnership, std::uint64_t)> stage;
    // All fallible publication work belongs in stage. The final store/wake
    // runs under the mailbox lock and must never re-enter the coordinator.
    void* context = nullptr;
    void (*publish)(void*, ClusterOwnership, std::uint64_t) noexcept = nullptr;
    // Abort the link and wake all admission waiters. Never continue one-sided.
    std::function<void()> abort;
    // Multi-lane v2 quiesce: returns one complete per-lane checkpoint per active
    // lane (empty vector or a single idle checkpoint when idle; std::nullopt =
    // not ready). When bound, enables zero-copy multi-lane splits (live >= 2)
    // without draining to live <= 1. Takes precedence over quiesce if both are set.
    std::function<std::optional<std::vector<ClusterCheckpoint>>(ClusterOwnership)> quiesce_lanes;
};

struct ClusterRejoin {
    std::uint64_t remaining = 0; // conservative lower estimate of useful decode
    double restore_ms = 0;      // catch-up, quiescence and idle-capacity cost
    bool peer_idle = false;
    bool dwell_elapsed = false;
    std::uint64_t member_mask = 0; // optional clique mask for tp_cliques / worker_local_ms lookup
};

[[nodiscard]] bool cluster_rejoin_worthwhile(const ClusterPolicy& policy, const ClusterRejoin& query);

class ClusterHandoff {
public:
    using Exchange = std::function<void(std::span<const std::byte>, std::span<std::byte>)>;
    // generation is the common nonzero incarnation agreed when the pair opens.
    // The bound transport outlives the coordinator and its admission leases.
    ClusterHandoff(std::uint32_t rank, std::uint64_t generation, ClusterReplicaPlan plan,
                   dist::Transport& link, ClusterHandoffHooks hooks);
    [[nodiscard]] bool bound_to(const dist::Transport& link) const noexcept { return &link == &link_; }
    [[nodiscard]] ClusterOwnership ownership() const noexcept {
        const auto current = ownership_.load();
        return current != ClusterOwnership::closed && link_.failure_recorded() ? ClusterOwnership::failed : current;
    }
    [[nodiscard]] bool valid(ClusterOwnership role, std::uint64_t epoch) const noexcept {
        return ownership() == role && epoch_.load() == epoch;
    }
    [[nodiscard]] std::uint64_t epoch() const noexcept { return epoch_.load(); }
    [[nodiscard]] std::chrono::milliseconds heartbeat_interval() const noexcept {
        return std::chrono::milliseconds(heartbeat_ms_.load());
    }
    [[nodiscard]] std::uint32_t rank() const noexcept { return control_.rank(); }
    [[nodiscard]] bool supports_multi_lane() const noexcept { return static_cast<bool>(hooks_.quiesce_lanes); }
    [[nodiscard]] Json status() const;

    // Admission threads on the leader. A remote admission forwards its intent
    // here via its binding's independent control path, never on the step wire.
    // Install the owner's queue wake before starting admission. Identical
    // concurrent requests coalesce onto the active generation; conflicting
    // targets serialize until the in-flight transition finishes. A timeout
    // cancels an untaken request once no waiters remain. A vote in flight
    // finishes under the link's deadline without being abandoned. A busy split
    // may retry at the next complete step while any waiter remains before timeout.
    void set_owner_wake(std::function<void()> wake);
    bool request(ClusterOwnership target, std::chrono::milliseconds timeout);
    bool wait_for(ClusterOwnership target, std::chrono::milliseconds timeout);
    // The pair's stop record retires admission on both ranks without aborting
    // an orderly shutdown. Never grant a lease after its owner has stopped.
    void close() noexcept;
    void fail() noexcept;
    [[nodiscard]] bool pending() const noexcept { return pending_.load(); }
    // Forward owner. The supplied call serializes the vote on its step wire.
    void service(const std::function<bool(ClusterOwnership)>& apply);

    // Owner threads on both ranks, between complete steps only. A decline keeps
    // the previous ownership. A protocol or device error poisons the binding.
    // Two fixed SwitchFrame exchanges on v1 single-lane/idle success, plus one
    // bounded per-lane checkpoint vector exchange in phase 0 for multi-lane or
    // non-zero-slot checkpoints. Never copies KV/state.
    // The leader supplies its exact live-lane count, independent of the graph
    // adapter's view. The follower has no scheduler for the leader's lanes.
    bool transition(ClusterOwnership target, const Exchange& exchange,
                    std::optional<std::uint32_t> live = {});

private:
    friend struct ClusterLocalLease;
    pair::Lockstep control_;
    const std::uint64_t generation_;
    const ClusterReplicaPlan plan_;
    dist::Transport& link_;
    ClusterHandoffHooks hooks_;
    void commit(ClusterOwnership target, std::uint64_t epoch) noexcept;
    std::atomic<std::uint32_t> heartbeat_ms_{0};
    std::atomic<ClusterOwnership> ownership_{ClusterOwnership::joint};
    std::atomic<std::uint64_t> epoch_{0}, splits_{0}, joins_{0}, declined_{0}, exchanges_{0}, control_tx_bytes_{0};
    struct RequestState {
        std::uint64_t generation = 0;
        ClusterOwnership target = ClusterOwnership::joint;
        std::size_t waiters = 0;
        bool done = false;
        bool accepted = false;
    };
    mutable std::mutex mailbox_;
    std::function<void()> wake_owner_;
    std::condition_variable done_;
    std::atomic<bool> pending_{false};
    bool applying_ = false;
    std::uint64_t request_generation_ = 0;
    std::shared_ptr<RequestState> active_request_;
    // Interlock the independent queue with the entire join, including the
    // interval between quiescence and publication of the new role.
    bool joining_ = false;
    std::atomic<std::uint64_t> local_leases_{0};
};

// Bound once per peer incarnation. Reserve must check the actual request's
// layout, numerical route, context, KV and all required slots. A pending
// reservation holds capacity, never permission to launch. The follower's
// request_split uses an independent control path to the leader's request().
struct ClusterAdmission {
    std::string peer_instance;
    std::chrono::milliseconds timeout{};
    std::function<std::shared_ptr<void>(ClusterOwnership, const HttpRequest&)> reserve;
    std::function<bool(std::chrono::milliseconds)> request_split{};
};

void bind_cluster_admission(DeploymentCallbacks& deployment, ClusterWorker worker,
                            std::shared_ptr<ClusterHandoff> handoff, ClusterAdmission admission);

} // namespace strix::serve
