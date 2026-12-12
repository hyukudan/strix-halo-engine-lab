// Host-only deployment tests using the serving harness's recording writer and real ApiService.
#include "strix/serve/api.hpp"
#include "strix/serve/replica_router.hpp"
#include <stdexcept>
#include "strix/deepseek41_batch_forward.hpp"
#include <map>
#include <array>
#include <iostream>
#include <vector>
using namespace strix::serve;
namespace {
int failures = 0;
void check(bool value, const char* label) {
    if (!value) { ++failures; std::cerr << "FAIL: " << label << '\n'; }
}
const Json& at(const Json& j, const char* key) {
    const auto* value = j.find(key);
    if (!value) throw std::runtime_error(std::string("missing ") + key);
    return *value;
}
struct Writer final : HttpResponseWriter {
    int status = 0;
    std::string body;
    void send(int code, std::string_view, std::string_view text,
        const std::vector<std::pair<std::string, std::string>>&) override { status = code; body = text; }
    bool begin_stream(int, std::string_view, const std::vector<std::pair<std::string, std::string>>&) override { return false; }
    bool write(std::string_view) override { return false; }
    void end_stream() override {}
    bool client_gone() const override { return false; }
};
Writer get(ApiService& api, const char* path = "/health", const char* token = nullptr) {
    HttpRequest request; request.method = "GET"; request.path = path;
    if (token) request.headers.emplace_back("authorization", std::string("Bearer ") + token);
    Writer out; api.handle(request, out); return out;
}
void kv_pool_tests() {
    using namespace strix::deepseek41;
    struct Role { bool owns_kv; unsigned ratio; };
    const std::array<Role,3> roles{{{true,1},{true,2},{false,0}}};
    std::map<std::uint64_t,std::uint64_t> free{{0,32},{64,16}};
    constexpr std::uint64_t entry=352; // fixture KV + index row, independent of model assets
    const auto total=batch_pool_storage_bytes(80,roles,3,entry);
    const auto fragmented=batch_pool_free_bytes(free,roles,3,entry);
    check(fragmented==72*entry && fragmented<total,"free bytes sum all arena holes across KV-source layers");
    free.erase(0);
    check(batch_pool_free_bytes(free,roles,3,entry)==24*entry,"reserve subtracts actual compressed ownership");
    free.clear();
    check(batch_pool_free_bytes(free,roles,3,entry)==0,"exhausted pool is zero rather than null");
    free.emplace(0,80);
    check(batch_pool_free_bytes(free,roles,3,entry)==total,"release/coalescing restores complete arena bytes");
    GenerationQueue queue;
    ApiConfig config;
    config.deployment.capacity_provider=[&] { return ServeCapacity{4,0,batch_pool_free_bytes(free,roles,3,entry),0}; };
    ApiService api(config,{},queue,8192,false);
    check(at(at(parse_json(get(api,"/api/status").body),"capacity"),"kv_bytes_free").as_int()==static_cast<std::int64_t>(total),
          "allocator byte snapshot reaches HTTP capacity");
    queue.shutdown();
}
void deployment_tests() {
    GenerationQueue queue;
    ApiConfig config; config.http_slots = 3; config.api_key = "test-key";
    ApiService absent(config, {}, queue, 8192, false);
    check(get(absent, "/v1/deployment", "test-key").status == 404, "deployment absent is 404");
    check(!parse_json(get(absent).body).find("deployment_id"), "legacy health omits absent deployment");
    const std::string plan = "{ \"schema\": \"strix-deployment-v1\", \"context\": 8192 }";
    config.deployment.deployment_json = [&] { return plan; };
    config.deployment.deployment_id = [] { return "0123456789abcdef"; };
    config.deployment.capacity_provider = [] { return ServeCapacity{3, 2, 123456789012ULL, 4}; };
    unsigned notified = 0;
    config.on_drain = [&] { ++notified; };
    ApiService api(config, {}, queue, 8192, false);
    check(get(api, "/v1/deployment").status == 401, "deployment respects authentication");
    const auto deployment = get(api, "/v1/deployment", "test-key");
    check(deployment.status == 200 && deployment.body == plan, "deployment returns exact engine JSON bytes");
    for (const char* path : {"/health", "/v1/health"})
        check(at(parse_json(get(api, path).body), "deployment_id").as_string() == "0123456789abcdef", "health deployment identity");
    auto record = std::make_shared<ServeHealthRecord>(); record->context_tokens = 8192;
    config.health_record = record;
    ApiService enriched(config, {}, queue, 8192, false);
    check(at(parse_json(get(enriched).body), "deployment_id").as_string() == "0123456789abcdef", "enriched health deployment identity");
    const auto status = parse_json(get(api, "/api/status").body);
    const auto& c = at(status, "capacity");
    check(at(c, "slots_total").as_int() == 3 && at(c, "slots_busy").as_int() == 2 &&
        at(c, "kv_bytes_free").as_int() == 123456789012LL && at(c, "queue_depth").as_int() == 4,
        "capacity is supplied by callback without changing values");
    auto first = queue.submit({}), second = queue.submit({});
    auto running = queue.take(false);
    check(first && second && running && queue.snapshot().running == 1, "accepted work before drain");
    HttpRequest request; request.method = "POST"; request.path = "/admin/drain";
    Writer denied; api.handle(request, denied);
    check(denied.status == 401 && !queue.draining(), "unauthorized drain has no effect");
    request.headers.emplace_back("authorization", "Bearer test-key");
    Writer started; api.handle(request, started);
    check(started.status == 200 && !at(parse_json(started.body), "drained").as_bool(), "drain reports in-flight work");
    check(!queue.submit({}) && !queue.stopping(), "drain closes admission without stopping owner");
    check(queue.snapshot().queued == 1 && queue.snapshot().running == 1, "drain preserves queued and running jobs");
    check(get(api).status == 503 && get(enriched).status == 503, "both health renderers report draining");
    Writer repeat; api.handle(request, repeat);
    check(notified == 1 && repeat.status == 200, "drain notification is idempotent");
    queue.finish(*running, {});
    auto waiting = queue.take(false);
    check(bool(waiting), "accepted queued job still runs");
    queue.finish(*waiting, {});
    Writer finished; api.handle(request, finished);
    bool first_done = false, second_done = false;
    (void)first->wait(std::chrono::milliseconds(0), first_done);
    (void)second->wait(std::chrono::milliseconds(0), second_done);
    check(at(parse_json(finished.body), "drained").as_bool() && first_done && second_done, "drained only after completion");
    check(at(parse_json(get(api, "/api/status").body), "drained").as_bool(), "status reports drained");
    GenerationQueue plain_queue;
    ApiService plain({}, {}, plain_queue, 8192, false);
    Writer default_drain; HttpRequest plain_request; plain_request.method = "POST"; plain_request.path = "/admin/drain";
    plain.handle(plain_request, default_drain);
    check(default_drain.status == 200 && plain_queue.draining(), "drain exists without engine hook");
    check(at(at(parse_json(get(plain, "/api/status").body), "capacity"), "kv_bytes_free").is_null(), "unmeasured KV remains unknown");
    GenerationQueue external;
    {
        QueueExternalWork work(external);
        check(bool(work) && external.begin_drain() && !external.drained(), "direct backend work keeps drain pending");
        QueueExternalWork refused(external);
        check(!refused && external.snapshot().running == 0, "direct work refuses admission without changing generation counters");
    }
    check(external.drained(), "direct backend completion releases drain");
    queue.shutdown(); plain_queue.shutdown();
}

// A worker that declares status_slots and binds the shared execution identity is admitted by the replica router.
void worker_identity_tests() {
    const auto text = worker_execution_identity("glm", "abc123", "fast", "kv=bf16|mtp=1");
    check(text == "strix-worker-v1|glm|abc123|fast|kv=bf16|mtp=1", "worker identity text is the documented v1 form");
    for (const auto bad : {std::array<const char*, 3>{"", "w", "t"}, {"f", "", "t"}, {"f", "w", ""}, {"f|x", "w", "t"},
                           {"f", "w|x", "t"}, {"f", "w", "t|x"}}) {
        bool threw = false;
        try { (void)worker_execution_identity(bad[0], bad[1], bad[2], ""); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "empty or '|' in a fixed part is refused");
    }
    DeploymentCallbacks own;
    own.execution_identity = [] { return std::string("engine-own"); };
    bind_worker_execution_identity(own, "glm", "abc123", "fast", "");
    check(own.execution_identity() == "engine-own", "an engine's own identity is kept");

    GenerationQueue queue;
    ApiConfig config;
    config.status_slots = 2;  // http_slots stays 0: no slot headers, capacity still published
    bind_worker_execution_identity(config.deployment, "hy4", "abc123", "exact", "slots=2");
    ApiService api(config, {}, queue, 8192, false);
    const auto body = get(api, "/api/status").body;
    const auto state = replica_state_from_status(body);
    check(state && state->healthy && state->capacity.slots_total == 2, "status_slots reaches the default status route");
    check(state && state->execution_identity == "strix-worker-v1|hy4|abc123|exact|slots=2",
          "bound identity reaches the router's status view");
    queue.shutdown();
}

void ownership_tests() {
    GenerationQueue queue;
    ApiConfig config;
    config.status_slots = 2;
    config.deployment.execution_identity = [] { return "fixture"; };
    config.deployment.phase_prompt_rows = 512;
    std::weak_ptr<void> held;
    int calls = 0;
    const ClusterWorker worker{"group", 0, 2, strix::profile::Name::fast, false, true};
    config.deployment.cluster = ClusterBinding{worker, [&](bool joint, std::string_view peer, const HttpRequest&) {
        ++calls;
        if (!joint || peer != "peer") return ClusterLease{};
        std::shared_ptr<void> guard = std::make_shared<int>(0);
        held = guard;
        return ClusterLease{guard};
    }};
    config.deployment.cluster->status = [] { return Json::Object{{"ownership", "joint"}, {"epoch", 0}}; };
    auto follower = config.deployment;
    follower.cluster->worker.rank = 1;
    follower.capacity_provider = [] {
        ServeCapacity capacity{2, 1, 64, 0};
        capacity.shadow_slots = 1;
        capacity.shadow_kv_bytes = 64;
        return capacity;
    };
    Json snapshot = Json::object();
    deployment_status(snapshot, follower, queue, 2);
    const auto peer_state = replica_state_from_status(snapshot.dump(), true);
    check(peer_state && peer_state->capacity.shadow_slots == 1 && peer_state->capacity.shadow_kv_bytes == 64 &&
          peer_state->capacity.slots_busy == 1 && peer_state->capacity.kv_bytes_free == 64, "shadow capacity lost");
    auto physical = *snapshot.find("cluster_status");
    physical.set("epoch", 1);
    snapshot.set("cluster_status", std::move(physical));
    check(!replica_state_from_status(snapshot.dump(), true), "stale shadow accepted");
    config.engine_routes = [&](const HttpRequest&, HttpResponseWriter& response) {
        check(!held.expired(), "ownership released before execution");
        response.send(200, "application/json", "{}");
        return true;
    };
    ApiService api(config, {}, queue, 8192, false);
    auto state = replica_state_from_status(get(api, "/api/status").body, true);
    check(state && state->cluster.group == "group" && state->phase_prompt_rows == 512 && state->cluster.lockstep_slots == 2,
          "ownership publication");
    const auto post = [&](ApiService& service, const std::string& peer, bool pinned) {
        HttpRequest request;
        request.method = "POST";
        request.path = "/v1/completions";
        request.headers.emplace_back(kClusterOwnershipHeader, "joint");
        request.headers.emplace_back(kClusterGroupHeader, "group");
        request.headers.emplace_back(kClusterPeerHeader, peer);
        if (pinned) {
            request.headers.emplace_back(kExpectWorkerHeader, worker_instance_id());
            request.headers.emplace_back(kExpectExecutionHeader, "fixture");
        }
        Writer response;
        service.handle(request, response);
        return response.status;
    };
    check(post(api, "peer", false) == 409 && !calls, "missing identity pins accepted");
    check(post(api, "stale", true) == 409 && calls == 1, "stale peer accepted");
    check(post(api, "peer", true) == 200 && calls == 2 && held.expired(), "lease release");
    config.deployment.cluster->worker.tier = strix::profile::Name::standard;
    ApiService exact(config, {}, queue, 8192, false);
    check(post(exact, "peer", true) == 409 && calls == 2, "non-exact joint requested for exact");
    config.deployment.cluster.reset();
    ApiService plain(config, {}, queue, 8192, false);
    check(post(plain, "peer", true) == 409 && !parse_json(get(plain, "/api/status").body).find("cluster"),
          "unbound worker advertised cluster capability");
    queue.shutdown();
}

// The worker publishes the layout of its KV store beside the free amount, and a router that reserves KV per token
// (strix-router --kv-bytes-per-token worker) reads exactly what the worker wrote.
void published_kv_layout_tests() {
    // 1000 pooled positions in 352500 bytes: 352.5 bytes per position, published rounded up.
    const auto pooled = pooled_kv_capacity(4, 1, 2, 70000, 352500, 1000);
    check(pooled.slots_total == 4 && pooled.slots_busy == 1 && pooled.queue_depth == 2 && pooled.kv_bytes_free == 70000U &&
          pooled.kv_bytes_per_token == 353 && pooled.kv_bytes_total == 352500, "pool layout: bytes per position rounded up");
    check(pooled_kv_capacity(4, 0, 0, 0, 352000, 1000).kv_bytes_per_token == 352, "an exact quotient is not rounded");
    const auto empty = pooled_kv_capacity(4, 0, 0, 0, 0, 0);
    check(empty.kv_bytes_free == 0U && empty.kv_bytes_per_token == 0 && empty.kv_bytes_total == 0,
          "a pool without positions publishes no layout");

    GenerationQueue queue;
    ApiConfig config;
    config.deployment.capacity_provider = [] { return pooled_kv_capacity(4, 1, 0, 70000, 352500, 1000); };
    ApiService api(config, {}, queue, 8192, false);
    const auto body = get(api, "/api/status").body;
    const auto parsed = parse_json(body);
    const auto& c = at(parsed, "capacity");
    check(at(c, "kv_bytes_per_token").as_int() == 353 && at(c, "kv_bytes_total").as_int() == 352500 &&
          at(c, "kv_bytes_free").as_int() == 70000, "the status capacity carries the KV layout");
    const auto state = replica_state_from_status(body);
    check(state && state->healthy && state->kv_bytes_per_token == 353 && state->kv_bytes_total == 352500 &&
          state->capacity.kv_bytes_free == 70000U, "the router reads the published layout from the worker's own status");

    // The router's credit from that status: 100 tokens fit the 70000 free bytes, 300 do not.
    if (state) {
        ReplicaRouter router(1);
        const std::vector<ReplicaState> states{*state};
        RouteRequest fits, too_large;
        fits.estimated_tokens = 100;
        fits.kv_bytes_required = fits.estimated_tokens * state->kv_bytes_per_token;
        too_large.estimated_tokens = 300;
        too_large.kv_bytes_required = too_large.estimated_tokens * state->kv_bytes_per_token;
        check(router.place(too_large, states) == kNoReplica, "a request above the published free KV is not placed");
        check(router.place(fits, states) == 0, "a request within it is");
        check(router.place(fits, states) == kNoReplica, "and its reservation counts against the next one");
    }

    // A worker without a KV credit publishes no layout: a credit per token with nothing to spend it against would
    // refuse every placement of a router that adopted it.
    ApiConfig bare;
    bare.deployment.capacity_provider = [] {
        ServeCapacity capacity{4, 0, std::nullopt, 0};
        capacity.kv_bytes_per_token = 353;
        capacity.kv_bytes_total = 352500;
        return capacity;
    };
    ApiService unpublished(bare, {}, queue, 8192, false);
    const auto bare_status = parse_json(get(unpublished, "/api/status").body);
    const auto& u = at(bare_status, "capacity");
    check(at(u, "kv_bytes_free").is_null() && !u.find("kv_bytes_per_token") && !u.find("kv_bytes_total"),
          "no layout without a free amount");
    GenerationQueue plain_queue;
    ApiService plain({}, {}, plain_queue, 8192, false);
    const auto plain_status = parse_json(get(plain, "/api/status").body);
    const auto& d = at(plain_status, "capacity");
    check(!d.find("kv_bytes_per_token") && !d.find("kv_bytes_total"), "the default status is unchanged");
    queue.shutdown(); plain_queue.shutdown();
}

} // namespace
int main() try {
    kv_pool_tests(); deployment_tests(); worker_identity_tests(); published_kv_layout_tests(); ownership_tests();
    std::cout << "deployment failures: " << failures << '\n';
    return failures ? 1 : 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
}
