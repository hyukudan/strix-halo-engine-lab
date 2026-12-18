#include "strix/serve/deployment.hpp"

#include <cstdio>
#include <random>
#include <stdexcept>

namespace strix::serve {

std::string profile_from_execution_identity(std::string_view identity) {
    constexpr std::string_view prefix = "strix-worker-v1|";
    if (!identity.starts_with(prefix)) return {};
    auto rest = identity.substr(prefix.size());
    for (int part = 0; part < 2; ++part) {
        const auto sep = rest.find('|');
        if (sep == std::string_view::npos) return {};
        rest.remove_prefix(sep + 1U);
    }
    const auto sep = rest.find('|');
    const auto tier = sep == std::string_view::npos ? rest : rest.substr(0, sep);
    return std::string(tier);
}

std::string worker_execution_identity(std::string_view family, std::string_view weights, std::string_view tier,
    std::string_view levers) {
    const auto part = [](std::string_view value, const char* name) {
        if (value.empty() || value.find('|') != std::string_view::npos)
            throw std::invalid_argument(std::string("worker execution identity: ") + name + " must be non-empty without '|'");
        return value;
    };
    std::string out = "strix-worker-v1|";
    out.append(part(family, "family")).append("|").append(part(weights, "weights")).append("|");
    out.append(part(tier, "tier")).append("|").append(levers);
    return out;
}

void bind_worker_execution_identity(DeploymentCallbacks& callbacks, std::string_view family, std::string_view weights,
    std::string_view tier, std::string_view levers) {
    if (callbacks.execution_identity) return;
    callbacks.execution_identity = [text = worker_execution_identity(family, weights, tier, levers)] { return text; };
}

const std::string& worker_instance_id() {
    // Shared by every listener in this process, including custom API status providers.
    static const std::string instance = [] {
        std::random_device entropy;
        char id[33]{};
        std::snprintf(id, sizeof(id), "%08x%08x%08x%08x", static_cast<unsigned>(entropy()),
            static_cast<unsigned>(entropy()), static_cast<unsigned>(entropy()), static_cast<unsigned>(entropy()));
        return std::string(id);
    }();
    return instance;
}

std::string dispatch_identity_refusal(const HttpRequest& request, std::string_view instance, std::string_view execution) {
    const auto worker = request.header(kExpectWorkerHeader);
    const auto expected = request.header(kExpectExecutionHeader);
    if (!worker.empty() && worker != instance)
        return "this worker is not the admitted worker instance (replaced since admission)";
    if (!expected.empty() && expected != execution)
        return "this worker executes a different execution_identity than the router admitted";
    return {};
}

static void dispatch_refusal(HttpResponseWriter& response, std::string_view why, std::string_view kind) {
    Json error = Json::object();
    error.set("type", Json("conflict_error"));
    error.set("message", Json(why));
    Json out = Json::object();
    out.set("error", std::move(error));
    response.send(409, "application/json", out.dump(), {{std::string(kRefusalHeader), std::string(kind)}});
}

void send_dispatch_refusal(HttpResponseWriter& response, std::string_view why) {
    dispatch_refusal(response, why, kRefusalWorkerIdentity);
}

bool refuse_unexpected_worker(const HttpRequest& request, HttpResponseWriter& response,
    const DeploymentCallbacks& callbacks) {
    if (request.header(kExpectWorkerHeader).empty() && request.header(kExpectExecutionHeader).empty()) return false;
    const auto execution = callbacks.execution_identity ? callbacks.execution_identity() : std::string{};
    const auto why = dispatch_identity_refusal(request, worker_instance_id(), execution);
    if (why.empty()) {
        response.add_response_header(std::string(kAdmittedWorkerHeader), worker_instance_id());
        return false;
    }
    send_dispatch_refusal(response, why);
    return true;
}

// The proxy's slot ledger and the worker's ownership gate must cover the same routes.
bool generation_route(const HttpRequest& request) {
    if (request.method != "POST") return false;
    const std::string_view path = request.path;
    return path == "/v1/chat/completions" || path == "/v1/completions" || path == "/v1/responses" ||
           path == "/v1/messages" || path == "/api/chat" || path == "/api/generate" ||
           (path.starts_with("/v1/sessions/") && path.ends_with("/generate"));
}

bool refuse_unavailable_ownership(const HttpRequest& request, HttpResponseWriter& response,
    const DeploymentCallbacks& callbacks, ClusterLease& lease) {
    const auto intent = request.header(kClusterOwnershipHeader);
    const auto peer = request.header(kClusterPeerHeader);
    const auto group = request.header(kClusterGroupHeader);
    if (intent.empty() && peer.empty() && group.empty() && (!callbacks.cluster || !generation_route(request)))
        return false;
    const bool joint = intent == "joint";
    if (callbacks.cluster && callbacks.cluster->acquire && generation_route(request) &&
        !request.header(kExpectWorkerHeader).empty() && !request.header(kExpectExecutionHeader).empty() &&
        !peer.empty() && peer != worker_instance_id() && !group.empty() && group == callbacks.cluster->worker.group &&
        (intent == "local" || (joint && callbacks.cluster->worker.rank == 0 &&
            callbacks.cluster->worker.lockstep_slots && callbacks.cluster->worker.can_split &&
            (callbacks.cluster->worker.tier != profile::Name::standard || callbacks.cluster->worker.exact)))) {
        lease = callbacks.cluster->acquire(joint, peer, request);
        if (lease) {
            response.add_response_header(std::string(kAdmittedEpochHeader), std::to_string(lease.epoch));
            response.add_response_header(std::string(kAdmittedOwnershipHeader), std::string(intent));
            return false;
        }
        dispatch_refusal(response, "rank reservation declined before execution", kRefusalClusterOwnership);
        return true;
    }
    send_dispatch_refusal(response, "cluster ownership unavailable for this worker and peer");
    return true;
}

void deployment_health(Json& health, const DeploymentCallbacks& callbacks) {
    if (callbacks.deployment_id) health.set("deployment_id", Json(callbacks.deployment_id()));
}

void deployment_status(Json& status, const DeploymentCallbacks& callbacks,
    const GenerationQueue& queue, std::uint64_t slots_total) {
    const auto q = queue.snapshot();
    const auto c = callbacks.capacity_provider ? callbacks.capacity_provider()
        : ServeCapacity{slots_total, q.running, std::nullopt, q.queued};
    Json capacity = Json::object();
    capacity.set("slots_total", Json(c.slots_total));
    capacity.set("slots_busy", Json(c.slots_busy));
    capacity.set("kv_bytes_free", c.kv_bytes_free ? Json(*c.kv_bytes_free) : Json());
    capacity.set("queue_depth", Json(c.queue_depth));
    if (c.kv_bytes_free && c.kv_bytes_per_token != 0U) {
        capacity.set("kv_bytes_per_token", Json(c.kv_bytes_per_token));
        if (c.kv_bytes_total != 0U) capacity.set("kv_bytes_total", Json(c.kv_bytes_total));
    }
    status.set("capacity", std::move(capacity));
    status.set("worker_instance_id", Json(worker_instance_id()));
    if (callbacks.execution_identity) {
        const auto identity = callbacks.execution_identity();
        status.set("execution_identity", Json(identity));
        if (!status.find("profile")) {
            if (const auto tier = profile_from_execution_identity(identity); !tier.empty())
                status.set("profile", Json(tier));
        }
    }
    if (callbacks.phase_prompt_rows) status.set("phase_prompt_rows", std::uint64_t{callbacks.phase_prompt_rows});
    if (callbacks.cluster && callbacks.cluster->acquire && callbacks.execution_identity) {
        status.set("cluster", cluster_worker_json(callbacks.cluster->worker));
        if (callbacks.cluster->status) {
            auto physical = callbacks.cluster->status();
            if (c.shadow_slots || c.shadow_kv_bytes) {
                physical.set("shadow_slots", c.shadow_slots);
                physical.set("shadow_kv_bytes", c.shadow_kv_bytes);
                physical.set("shadow_epoch", c.shadow_epoch);
            }
            status.set("cluster_status", std::move(physical));
        }
    }
    if (queue.draining()) {
        const auto* state = status.find("state");
        if (!state || !state->is_string() || state->as_string() != "failed") status.set("state", Json("draining"));
        status.set("drained", Json(queue.drained()));
    }
}

bool handle_deployment_route(const HttpRequest& request, HttpResponseWriter& response,
    GenerationQueue& queue, const DeploymentCallbacks& callbacks, const std::function<void()>& on_drain) {
    if (request.method == "GET" && request.path == "/v1/deployment") {
        const auto body = callbacks.deployment_json ? callbacks.deployment_json() : std::string{};
        response.send(body.empty() ? 404 : 200, "application/json",
            body.empty() ? "{\"error\":{\"type\":\"not_found_error\",\"message\":\"no active deployment\"}}" : body);
        return true;
    }
    if (request.method == "POST" && request.path == "/admin/drain") {
        // Linearizes against submit under the queue lock; repeat requests are harmless.
        if (queue.begin_drain() && on_drain) on_drain();
        Json out = Json::object(); out.set("status", Json("draining"));
        out.set("drained", Json(queue.drained()));
        response.send(200, "application/json", out.dump());
        return true;
    }
    return false;
}

} // namespace strix::serve
