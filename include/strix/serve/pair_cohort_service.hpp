#pragma once

#include "strix/pair/handshake.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "strix/serve/run.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <mutex>
#include <span>
#include <thread>
#include <utility>

namespace strix::serve {

// Common HTTP owner for a model whose forward is collective across two ranks.
// The engine provides its local CohortBackend and opens the transport it uses
// inside each forward. Control and forward traffic may share the ordered link.
class PairCohortService final : public SessionService {
public:
    template <class Tokenizer>
    PairCohortService(CohortBackend& backend, dist::Transport& link, CohortConfig scheduling,
                      CohortSessionHooks hooks, ReplicaOptions options, ApiConfig api,
                      Tokenizer tokenizer, std::size_t max_queue,
                      std::function<bool()> stopping = {}, std::shared_ptr<void> owner = {})
        : owner_(std::move(owner)), has_handoff_(static_cast<bool>(options.handoff)),
          replica_(backend, link, with_lane_budget(std::move(options), hooks)), queue_(max_queue),
          session_(queue_, replica_, std::move(scheduling), with_heartbeat(std::move(hooks))),
          api_(configure(std::move(api)), std::move(tokenizer), queue_, backend.max_positions(),
               backend.supports_final_logits() || backend.samples_on_device()),
          stopping_(std::move(stopping)) {}

    SessionRuntime& runtime() override { return session_.runtime(); }
    bool stop_requested() const noexcept override { return stopping_ && stopping_(); }
    void stopped() override { replica_.close(); }
    std::optional<int> startup() override { return startup_; }
    void configure_listener(HttpServerConfig& http) const override {
        http.max_connections = std::max(http.max_connections, 2U * replica_.lanes());
    }
    void handle(const HttpRequest& request, HttpResponseWriter& response) override {
        api_.handle(request, response);
    }
    [[nodiscard]] Json generate_tokens(const std::string& prompt, std::uint32_t generate,
                                      std::span<const std::uint32_t> stops) {
        auto receipt = run_token_cli(runtime(), queue_, prompt, generate, stops);
        replica_.close();
        startup_ = 0;
        return receipt;
    }

    // Rank 0's view of the pair's lane states: rank 1's reported shares, evictions and declined installs.
    [[nodiscard]] ReplicaLaneStats lane_state_stats() const noexcept { return replica_.lane_state_stats(); }

private:
    // The home's byte bound (the engine's retention setting on rank 0) is the pair's lane state budget: rank 0
    // announces it and rank 1 bounds its own shares with it, so the setting needs to be given on rank 0 only and the
    // ranks cannot disagree. An engine that set ReplicaOptions::lane_state_budget_bytes itself keeps its value.
    [[nodiscard]] static ReplicaOptions with_lane_budget(ReplicaOptions options, const CohortSessionHooks& hooks) {
        const auto bytes = hooks.retention.policy.max_bytes;
        if (options.lane_state_budget_bytes == 0U && hooks.retention.identity.known() && bytes != UINT64_MAX)
            options.lane_state_budget_bytes = bytes;
        return options;
    }

    CohortSessionHooks with_heartbeat(CohortSessionHooks hooks) {
        if (has_handoff_) replica_.bind_handoff(hooks, queue_);
        hooks.idle = [this, idle = std::move(hooks.idle)] {
            replica_.keepalive();
            if (idle) idle();
        };
        return hooks;
    }

    ApiConfig configure(ApiConfig api) {
        session_.configure_api(api);
        api.capabilities_extra = [describe = std::move(api.capabilities_extra)](Json& out) {
            if (describe) describe(out);
            out.set("ranks", Json(2));
        };
        return api;
    }

    std::shared_ptr<void> owner_;
    bool has_handoff_ = false;
    ReplicatedCohort replica_;
    GenerationQueue queue_;
    CohortSession session_;
    ApiService api_;
    std::function<bool()> stopping_;
    std::optional<int> startup_;
};

class PairCohortFollower final : public SessionService {
public:
    PairCohortFollower(CohortBackend& backend, dist::Transport& link, ReplicaOptions options,
                       std::shared_ptr<void> owner)
        : owner_(std::move(owner)), backend_(backend), link_(link), options_(std::move(options)) {}

    ServiceRole role() const noexcept override { return ServiceRole::follower; }
    int follow() override {
        (void)follow_cohort(backend_, link_, options_);
        return 0;
    }
    SessionRuntime& runtime() override { throw std::logic_error("the follower has no HTTP runtime"); }
    void handle(const HttpRequest&, HttpResponseWriter&) override {
        throw std::logic_error("the follower has no HTTP listener");
    }

private:
    std::shared_ptr<void> owner_;
    CohortBackend& backend_;
    dist::Transport& link_;
    ReplicaOptions options_;
};

// Dual-role rank 1 HTTP owner for a detachable pair (ClusterHandoff): runs follow_cohort() on
// joint_backend in a background thread while serving independent local requests on local_backend
// through the shared HTTP listener, strictly fenced by ClusterHandoff and deployment.cpp ownership checks.
class PairCohortDualFollower final : public SessionService {
public:
    template <class Tokenizer>
    PairCohortDualFollower(CohortBackend& joint_backend, CohortBackend& local_backend,
                           dist::Transport& link, CohortConfig local_scheduling,
                           CohortSessionHooks local_hooks, ReplicaOptions replica_options,
                           ApiConfig api, Tokenizer tokenizer, std::size_t max_queue,
                           std::function<bool()> stopping = {}, std::shared_ptr<void> owner = {})
        : owner_(std::move(owner)), joint_backend_(joint_backend), local_backend_(local_backend),
          link_(link), replica_options_(std::move(replica_options)), queue_(max_queue),
          session_(queue_, local_backend_, std::move(local_scheduling), std::move(local_hooks)),
          api_(configure(std::move(api)), std::move(tokenizer), queue_, local_backend_.max_positions(),
               local_backend_.supports_final_logits() || local_backend_.samples_on_device()),
          stopping_(std::move(stopping)) {
        if (!replica_options_.handoff || replica_options_.handoff->rank() != 1U)
            throw std::invalid_argument("dual-role follower requires rank 1 ClusterHandoff");
        follower_thread_ = std::thread([this] {
            try {
                (void)follow_cohort(joint_backend_, link_, replica_options_);
            } catch (...) {
                if (!local_abort_.load(std::memory_order_acquire)) {
                    const std::lock_guard lock(follower_error_mutex_);
                    follower_error_ = std::current_exception();
                }
                if (replica_options_.handoff) replica_options_.handoff->fail();
            }
            follower_done_.store(true, std::memory_order_release);
            queue_.shutdown();
        });
    }

    ~PairCohortDualFollower() override { join_follower(true); }
    PairCohortDualFollower(const PairCohortDualFollower&) = delete;
    PairCohortDualFollower& operator=(const PairCohortDualFollower&) = delete;

    ServiceRole role() const noexcept override { return ServiceRole::leader; }
    SessionRuntime& runtime() override { return session_.runtime(); }
    bool stop_requested() const noexcept override {
        return follower_done_.load(std::memory_order_acquire) || (stopping_ && stopping_());
    }
    void shutdown() noexcept override { join_follower(!follower_done_.load(std::memory_order_acquire)); }
    void failed() noexcept override { join_follower(true); }
    void stopped() override {
        join_follower(!follower_done_.load(std::memory_order_acquire));
        std::exception_ptr error;
        {
            const std::lock_guard lock(follower_error_mutex_);
            error = std::exchange(follower_error_, nullptr);
        }
        if (error) std::rethrow_exception(error);
    }
    void configure_listener(HttpServerConfig& http) const override {
        http.max_connections = std::max(http.max_connections, std::max<std::uint32_t>(4U, 2U * local_backend_.lanes()));
    }
    void handle(const HttpRequest& request, HttpResponseWriter& response) override {
        api_.handle(request, response);
    }

private:
    ApiConfig configure(ApiConfig api) {
        session_.configure_api(api);
        api.capabilities_extra = [describe = std::move(api.capabilities_extra)](Json& out) {
            if (describe) describe(out);
            out.set("ranks", Json(2));
        };
        return api;
    }

    void join_follower(bool abort_link_first) noexcept {
        if (abort_link_first && !follower_done_.load(std::memory_order_acquire)) {
            local_abort_.store(true, std::memory_order_release);
            if (replica_options_.handoff) replica_options_.handoff->fail();
            try { link_.abort("dual-role follower stopped"); } catch (...) {}
        }
        if (follower_thread_.joinable()) follower_thread_.join();
    }

    std::shared_ptr<void> owner_;
    CohortBackend& joint_backend_;
    CohortBackend& local_backend_;
    dist::Transport& link_;
    ReplicaOptions replica_options_;
    GenerationQueue queue_;
    CohortSession session_;
    ApiService api_;
    std::function<bool()> stopping_;
    std::atomic<bool> follower_done_{false};
    std::atomic<bool> local_abort_{false};
    std::mutex follower_error_mutex_;
    std::exception_ptr follower_error_;
    std::thread follower_thread_;
};

// Both ranks enter after model load, before serving or following. Require a
// multi-lane model forward and exchange the model and scheduling contract.
[[nodiscard]] inline pair::PairHello agree_pair_cohort(CohortBackend& backend, dist::Transport& link, pair::PairHello hello) {
    auto abort = dist::PairAbortOnUnwind(&link, hello.rank);
    if (!link.supports_peer_abort() || backend.lanes() < 2U)
        throw std::invalid_argument("pair serving requires peer abort and at least two model lanes");
    hello.slots = backend.lanes();
    hello.max_rows = backend.rows_per_forward();
    hello.context = backend.max_positions();
    hello.transport_capabilities = (hello.transport_capabilities & 0x7fffffffU) |
                                   (link.verifies_delivery() ? 0x80000000U : 0U);
    return pair::exchange_hello(hello, [&](auto out, auto in) { link.exchange(out, in); });
}

// Called by both ranks after the shape handshake, before the follower enters its loop.
[[nodiscard]] inline PrefillGroupAgreement agree_pair_prefill_group(dist::Transport& link,
    const PrefillGroupPolicy& policy, const PrefillGroupCapacity& capacity) {
    const auto mine = prefill_group_words(policy, capacity);
    std::array<std::uint64_t, kPrefillGroupWords> peer{};
    link.exchange(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
    auto agreed = agree_prefill_group(policy, capacity, peer);
    if (policy.groups() && !agreed.policy.groups()) agreed.capacity.reason = "peer-prefill-group-off";
    return agreed;
}

template <class Engine, class Drafts>
[[nodiscard]] PrefillGroupPolicy bind_pair_packed_prompts(PackedSlotCohort<Engine, Drafts>& backend,
    dist::Transport& link, const PrefillGroupPolicy& policy, PackedPromptPasses passes) {
    backend.set_prompt_passes(passes);
    auto agreed = agree_pair_prefill_group(link, policy, backend.prompt_group_capacity());
    if (!agreed.policy.groups() || agreed.capacity.members < 2U || agreed.policy.max_rows < 2U) {
        passes.members = 1U;
        passes.group_rows = 0U;
        passes.group_reason = agreed.capacity.reason;
        backend.set_prompt_passes(passes);
    }
    agreed.policy.mode = policy.mode;  // report the local request while the backend enforces the agreement
    return agreed.policy;
}

inline void bind_pair_turns(CohortSessionHooks& hooks, ApiConfig& api, std::string topology,
                            std::string template_id, std::uint64_t max_state_bytes) {
    if (!hooks.retention.identity.known() || max_state_bytes == 0U)
        throw std::invalid_argument("named pair sessions require bounded lane retention");
    hooks.retention.policy.completed_turns = true;
    hooks.retention.prefixes_with_turns = true;
    hooks.turn = [topology = std::move(topology), template_id = std::move(template_id), max_state_bytes]
        (const GenerationJob& job) -> std::shared_ptr<const CohortTurn> {
        const auto& id = job.session_id.empty() ? job.session : job.session_id;
        if (id.empty()) return {};
        return std::make_shared<CohortTurn>(CohortTurn{{id, template_id, topology, {}}, max_state_bytes});
    };
    api.sessions_enabled = true;
}

}  // namespace strix::serve
