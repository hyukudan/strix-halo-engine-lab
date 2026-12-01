#pragma once

#include "strix/pair/handshake.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/cohort_session_cli.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "strix/serve/run.hpp"

#include <algorithm>
#include <array>
#include <span>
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
        : owner_(std::move(owner)), replica_(backend, link, std::move(options)), queue_(max_queue),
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

private:
    CohortSessionHooks with_heartbeat(CohortSessionHooks hooks) {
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
