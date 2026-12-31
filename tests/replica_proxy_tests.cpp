// Loopback test of the replica front end: two fake replicas and the router, all on HttpServer, driven by the
// blocking HTTP client. Checks SSE pass-through, cancel propagation, and that a request is never sent twice.

#include "strix/serve/api.hpp"
#include "strix/serve/http_client.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/replica_proxy.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <net/if.h>
#endif
#ifdef _MSC_VER
#include <crtdbg.h>
#include <cstdlib>
#endif

namespace {
enum class ProxyPausePoint { before_placement, before_connect_failure, copy_metadata };
std::atomic<bool> fail_metadata{false};
struct ProxyPause {
    ProxyPausePoint point;
    std::barrier<> reached{2}, resume{2};
};
std::atomic<ProxyPause*> active_pause{nullptr};

void pause_forward(ProxyPausePoint point) {
    if (point == ProxyPausePoint::copy_metadata && fail_metadata.exchange(false)) throw std::bad_alloc();
    auto* pause = active_pause.load();
    if (pause && point == pause->point && active_pause.compare_exchange_strong(pause, nullptr)) {
        pause->reached.arrive_and_wait();
        pause->resume.arrive_and_wait();
    }
}
} // namespace

// Build the shared proxy here so the barriers don't need hooks in the serving binary.
#define STRIX_REPLICA_PROXY_TEST_PAUSE(point) pause_forward(ProxyPausePoint::point)
#include "../src/serve/replica_proxy.cpp"
#undef STRIX_REPLICA_PROXY_TEST_PAUSE

namespace {
using namespace strix::serve;
using namespace std::chrono_literals;

void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

void rejects_alias(std::string_view first, std::string_view second) {
    const auto a = parse_replica_endpoint(first), b = parse_replica_endpoint(second);
    require(a && b, "alias fixture parses both endpoints");
    try { require_distinct_replicas({*a, *b}); }
    catch (const std::invalid_argument& e) {
        require(std::string_view(e.what()).find("distinct worker") != std::string_view::npos, e.what());
        return;
    }
    throw std::runtime_error("duplicate socket accepted: " + std::string(first) + " / " + std::string(second));
}

void scoped_alias() {
#ifdef __linux__
    const auto index = if_nametoindex("lo");
    require(index != 0, "loopback interface has an index");
    rejects_alias("[fe80::1%lo]:18196", "[fe80::1%" + std::to_string(index) + "]:18196");
#else
    rejects_alias("[fe80::1%1]:18196", "[fe80::1%01]:18196");
#endif
}

void scoped_uri() {
    const auto uri = parse_replica_endpoint("http://[fe80::1%25eth%30]:18196/");
    const auto bare = parse_replica_endpoint("[fe80::1%251]:18196");
    const auto uri_numeric = parse_replica_endpoint("http://[fe80::1%251]:18196");
    require(uri && uri->host == "fe80::1%eth0", "URI zone is decoded in the client dial host");
    require(bare && bare->host == "fe80::1%251" && uri_numeric && uri_numeric->host == "fe80::1%1",
        "bare numeric scope and escaped URI scope have different dial hosts");
    require(!parse_replica_endpoint("http://[fe80::1%25]:18196") &&
            !parse_replica_endpoint("http://[fe80::1%25eth%00]:18196"), "malformed URI zones are refused");
}

bool wait_until(const std::atomic<bool>& flag, std::chrono::milliseconds limit = 10s) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!flag.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(5ms);
    return flag.load();
}

void distinct_numeric_scopes() {
    const auto bare = parse_replica_endpoint("[fe80::1%251]:18196");
    const auto uri = parse_replica_endpoint("http://[fe80::1%251]:18196");
    require(bare && uri, "numeric scope endpoints parse");
    require_distinct_replicas({*bare, *uri});
}

// Completion chunks that carry output, as a worker streams them: each one is a token event.
const std::string kEventA = "data: {\"choices\":[{\"index\":0,\"text\":\"a\",\"finish_reason\":null}]}\n\n";
const std::string kEventB = "data: {\"choices\":[{\"index\":0,\"text\":\"b\",\"finish_reason\":null}]}\n\n";
const std::string kDone = "data: [DONE]\n\n";

// A running HttpServer on a free loopback port.
struct Served {
    explicit Served(HttpHandler handler, std::uint16_t listen_port = 0) {
        HttpServerConfig config;
        config.port = listen_port;
        server = std::make_unique<HttpServer>(config, std::move(handler));
        server->listen();
        port = server->port();
        thread = std::thread([this] { server->serve(); });
    }
    ~Served() { stop(); }
    void stop() {
        if (!server) return;
        server->stop();
        if (thread.joinable()) thread.join();
        server.reset();
    }
    std::unique_ptr<HttpServer> server;
    std::thread thread;
    std::uint16_t port = 0;
};

struct FakeReplica {
    std::string name;
    std::atomic<int> generations{0};
    std::atomic<int> busy{0};
    std::atomic<int> refusals{0};
    std::atomic<bool> release_second{false};  // set by the test once the first event reached the client
    std::atomic<bool> saw_client_gone{false};
    std::atomic<bool> draining{false};
    std::atomic<bool> legacy{false};  // an older worker build: ignores the expectation headers, never names itself
    std::atomic<const char*> worker_id{nullptr};
    std::atomic<const char*> model{nullptr};
    std::atomic<const char*> execution{nullptr};
    std::atomic<const char*> api_key{nullptr};  // set: requests without "Bearer <key>" get 401 before the worker guard
    std::atomic<int> slots_total{4};
    std::atomic<long long> kv_free{-1};        // -1: null (unknown)
    std::atomic<long long> kv_per_token{0};    // > 0: published in the status capacity
    std::atomic<long long> context_tokens{0};  // > 0: published by /v1/models
    // > 0: the status is written by the worker's own status writer (deployment_status) from a KV pool of
    // `pool_positions` positions in `pool_bytes` bytes, kv_free of them free.
    std::atomic<long long> pool_bytes{0}, pool_positions{0};
    // POST /v1/completions: `paced_events` SSE events `pace_ms` apart; the stream stays open while `hold` is set.
    std::atomic<bool> pace_after_first_ack{false};
    std::atomic<int> paced_events{6}, pace_ms{4};
    std::atomic<bool> hold{false};
    std::atomic<int> active{0}, peak{0};
    // Measure generation occupancy. Once the final chunk is visible, the
    // proxy may reuse this slot before the HTTP handler returns.
    struct ActiveGeneration {
        FakeReplica& worker;
        bool live = true;
        explicit ActiveGeneration(FakeReplica& owner) : worker(owner) {
            const int now = ++worker.active;
            auto& high = worker.peak;
            for (int seen = high.load(); now > seen && !high.compare_exchange_weak(seen, now);) {}
        }
        ~ActiveGeneration() { if (live) --worker.active; }
        void finish(HttpResponseWriter& r) {
            --worker.active;
            live = false;
            r.end_stream();
        }
    };
    // POST /v1/responses, /v1/messages and (with `preamble`) /v1/completions and /v1/chat/completions answer as
    // api.cpp does: the first event right after the headers, then `: progress` and `: keepalive` comments while the
    // prompt prefills (at least `prefill_ms`, and while `hold_prefill` is set), then `paced_events` token events.
    std::atomic<bool> preamble{false}, hold_prefill{false};
    std::atomic<int> prefill_ms{0};
    std::atomic<int> models_served{0};
    // Set: the worker keeps named sessions as a real one does. A chat completion with X-Session-Id creates the
    // session, POST /v1/sessions/<id>/resume and DELETE /v1/sessions/<id> answer 404 for a session it does not hold.
    std::atomic<bool> track_sessions{false};
    std::mutex sessions_mutex;
    std::set<std::string> sessions;
    std::atomic<int> session_deletes{0};
    bool holds(const std::string& id) {
        const std::lock_guard lock(sessions_mutex);
        return sessions.contains(id);
    }
    std::mutex order_mutex;
    std::vector<std::string> order;   // X-Tag of every /v1/completions request, in the order the worker took them
    std::string last_auth;
    // Optional additive /api/status `prefix_cache` eviction telemetry.
    std::mutex prefix_cache_mutex;
    bool publish_prefix_cache = false;
    std::uint64_t prefix_eviction_epoch = 0;
    std::vector<std::uint64_t> evicted_chains;
    std::vector<std::string> evicted_digests;
    bool prefix_full_invalidation = false;
    Served served;

    explicit FakeReplica(std::string id) : name(std::move(id)), served([this](const HttpRequest& q, HttpResponseWriter& r) { handle(q, r); }) {}

    void worker_stream(const HttpRequest& q, HttpResponseWriter& r);

    void handle(const HttpRequest& q, HttpResponseWriter& r) {
        if (q.method == "GET" && q.path == "/api/status" && pool_positions.load() > 0) {
            strix::serve::DeploymentCallbacks callbacks;
            callbacks.capacity_provider = [this] {
                return strix::serve::pooled_kv_capacity(static_cast<std::uint64_t>(slots_total.load()),
                    static_cast<std::uint64_t>(busy.load()), 0U, static_cast<std::uint64_t>(kv_free.load()),
                    static_cast<std::uint64_t>(pool_bytes.load()), static_cast<std::uint64_t>(pool_positions.load()));
            };
            strix::serve::GenerationQueue queue;
            Json status = Json::object();
            status.set("state", Json("ready"));
            strix::serve::deployment_status(status, callbacks, queue, 0);
            queue.shutdown();
            // One process hosts every fake worker: each one names its own instance, as separate processes would.
            status.set("worker_instance_id", Json(worker_id.load() ? worker_id.load() : name.c_str()));
            r.send(200, "application/json", status.dump());
            return;
        }
        if (q.method == "GET" && q.path == "/api/status") {
            const auto* id = worker_id.load();
            const auto* mdl = model.load();
            std::string prefix_cache_fragment;
            {
                const std::lock_guard lock(prefix_cache_mutex);
                if (publish_prefix_cache || prefix_eviction_epoch != 0U || !evicted_chains.empty() ||
                    !evicted_digests.empty() || prefix_full_invalidation) {
                    Json pc = Json::object();
                    pc.set("eviction_epoch", Json(prefix_eviction_epoch));
                    Json chains = Json::array();
                    for (const std::uint64_t h : evicted_chains) chains.push(Json(h));
                    pc.set("evicted_chains", std::move(chains));
                    Json digests = Json::array();
                    for (const auto& d : evicted_digests) digests.push(Json(d));
                    pc.set("evicted_digests", std::move(digests));
                    if (prefix_full_invalidation) pc.set("full_invalidation", Json(true));
                    prefix_cache_fragment = ",\"prefix_cache\":" + pc.dump();
                }
            }
            r.send(200, "application/json", std::string("{\"state\":\"") + (draining ? "draining" : "ready")
                + (id ? std::string("\",\"worker_instance_id\":\"") + id : "")
                + (mdl ? std::string("\",\"model\":\"") + mdl : "")
                + (execution.load() ? std::string("\",\"execution_identity\":\"") + execution.load() : "")
                + "\",\"capacity\":{\"slots_total\":" + std::to_string(slots_total.load())
                + ",\"slots_busy\":" + std::to_string(busy.load())
                + ",\"kv_bytes_free\":" + (kv_free.load() < 0 ? std::string("null") : std::to_string(kv_free.load()))
                + (kv_per_token.load() > 0 ? ",\"kv_bytes_per_token\":" + std::to_string(kv_per_token.load()) : std::string())
                + ",\"queue_depth\":0}" + prefix_cache_fragment + "}");
            return;
        }
        if (q.method == "GET" && q.path == "/v1/models") {
            ++models_served;
            r.send(200, "application/json", context_tokens.load() > 0
                ? "{\"data\":[{\"id\":\"" + name + "\",\"context_length\":" + std::to_string(context_tokens.load()) + "}]}"
                : "{\"data\":[\"" + name + "\"]}");
            return;
        }
        if (!track_sessions && q.method == "DELETE" && q.path.starts_with("/v1/sessions/")) { r.send(200, "application/json", "{\"deleted\":\"" + name + "\"}"); return; }
        // Authentication first, as api.cpp checks the key before the worker guard (no admission header on a 401).
        if (const auto* key = api_key.load(); key && q.header("authorization") != std::string("Bearer ") + key) {
            r.send(401, "application/json", "{\"error\":\"unauthorized\"}");
            return;
        }
        // The shared worker guard, as api.cpp runs it before any work route.
        const auto* id = worker_id.load();
        const auto* exec = execution.load();
        if (!legacy) {
            if (const auto why = strix::serve::dispatch_identity_refusal(q, id ? id : "", exec ? exec : ""); !why.empty()) {
                ++refusals;
                strix::serve::send_dispatch_refusal(r, why);
                return;
            }
            if (!q.header(strix::serve::kExpectWorkerHeader).empty())
                r.add_response_header(std::string(strix::serve::kAdmittedWorkerHeader), id ? id : "");
        }
        if (track_sessions && q.path.starts_with("/v1/sessions/")) {
            auto session = q.path.substr(13);
            const bool command = session.ends_with("/resume");
            if (command) session.resize(session.size() - 7U);
            const std::lock_guard lock(sessions_mutex);
            if (q.method == "DELETE") ++session_deletes;
            const bool known = q.method == "DELETE" ? sessions.erase(session) != 0U : command && sessions.contains(session);
            if (known) r.send(200, "application/json", "{\"session\":\"" + session + "\",\"replica\":\"" + name + "\"}");
            else r.send(404, "application/json", "{\"error\":{\"code\":\"session_not_found\",\"replica\":\"" + name + "\"}}");
            return;
        }
        if (track_sessions && q.path == "/v1/chat/completions")
            if (const auto session = q.header("x-session-id"); !session.empty()) {
                const std::lock_guard lock(sessions_mutex);
                sessions.insert(session);
            }
        ++generations;
        last_auth = q.header("authorization");
        if (q.path == "/v1/responses" || q.path == "/v1/messages" ||
            (preamble && (q.path == "/v1/completions" || q.path == "/v1/chat/completions"))) {
            worker_stream(q, r);
            return;
        }
        if (q.path == "/v1/chat/completions") {
            if (q.body.find("\"stream\":true") == std::string::npos) {
                r.send(200, "application/json", "{\"replica\":\"" + name + "\",\"echo\":" + std::to_string(q.body.size()) + "}",
                    {{"X-Request-Id", "req-" + name}});
                return;
            }
            if (!r.begin_stream(200, "text/event-stream")) return;
            (void)r.write(kEventA);
            // The second event is held back until the client has the first: a proxy that buffered would deadlock here.
            (void)wait_until(release_second);
            (void)r.write(kEventB);
            (void)r.write(kDone);
            r.end_stream();
            return;
        }
        if (q.path == "/v1/completions") {
            if (const auto tag = q.header("x-tag"); !tag.empty()) {
                const std::lock_guard lock(order_mutex);
                order.emplace_back(tag);
            }
            ActiveGeneration turn(*this);
            if (!r.begin_stream(200, "text/event-stream")) return;
            for (int i = 0; i < paced_events.load(); ++i) {
                if (i == 1 && pace_after_first_ack && !wait_until(release_second)) return;
                if (i != 0) std::this_thread::sleep_for(std::chrono::milliseconds(pace_ms.load()));
                if (!r.write(kEventA)) return;
            }
            const auto deadline = std::chrono::steady_clock::now() + 20s;
            while (hold.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(2ms);
            (void)r.write(kDone);
            turn.finish(r);
            return;
        }
        if (q.path == "/endless") {
            if (!r.begin_stream(200, "text/event-stream")) return;
            const auto deadline = std::chrono::steady_clock::now() + 10s;
            while (std::chrono::steady_clock::now() < deadline) {
                if (!r.write(kEventA)) { saw_client_gone = true; return; }
                std::this_thread::sleep_for(10ms);
            }
            r.end_stream();
            return;
        }
        if (q.path == "/cut") {
            // A stream that dies after its first event: no terminator, no end of the chunked body.
            if (!r.begin_stream(200, "text/event-stream")) return;
            (void)r.write(kEventA);
            throw std::runtime_error("replica died mid-stream");
        }
        if (q.path == "/fail") { r.send(500, "application/json", "{\"error\":\"" + name + "\"}"); return; }
        r.send(404, "application/json", "{}");
    }
};

// The stream shapes of src/serve/api.cpp: what is on the wire before the first token is not output.
void FakeReplica::worker_stream(const HttpRequest& q, HttpResponseWriter& r) {
    ActiveGeneration turn(*this);
    if (!r.begin_stream(200, "text/event-stream")) return;
    std::string first, token, last;
    if (q.path == "/v1/responses") {
        first = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"status\":\"in_progress\"}}\n\n"
                "event: response.in_progress\ndata: {\"type\":\"response.in_progress\"}\n\n";
        token = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n\n";
        last = "event: response.completed\ndata: {\"type\":\"response.completed\"}\n\n";
    } else if (q.path == "/v1/messages") {
        first = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"content\":[]}}\n\n";
        token = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"x\"}}\n\n";
        last = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n"
               "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    } else if (q.path == "/v1/completions") {
        first = "data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":null}],\"strix\":{\"policy\":\"p\"}}\n\n";
        token = kEventA;
        last = "data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}],\"usage\":{}}\n\n" + kDone;
    } else {
        first = "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
        token = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n";
        last = "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" + kDone;
    }
    if (!r.write(first)) return;
    const auto began = std::chrono::steady_clock::now();
    const auto limit = began + 20s;
    for (int tick = 0;; ++tick) {
        const auto at = std::chrono::steady_clock::now();
        if (at >= limit || (!hold_prefill.load() && at - began >= std::chrono::milliseconds(prefill_ms.load()))) break;
        if (!r.write(tick % 2 == 0 ? ": progress {\"phase\":\"prefill\",\"prefilled_tokens\":" + std::to_string(64 * tick) +
                                       ",\"cached_tokens\":0,\"total_tokens\":1000}\n\n"
                                   : std::string(": keepalive\n\n"))) return;
        std::this_thread::sleep_for(5ms);
    }
    for (int i = 0; i < paced_events.load(); ++i) {
        if (i != 0) std::this_thread::sleep_for(std::chrono::milliseconds(pace_ms.load()));
        if (!r.write(token)) return;
        // A decode-phase comment between two tokens is not a token either.
        if (i == 0 && !r.write(": progress {\"phase\":\"decode\",\"prefilled_tokens\":1000,\"cached_tokens\":0,\"total_tokens\":1000}\n\n")) return;
    }
    while (hold.load() && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(2ms);
    (void)r.write(last);
    turn.finish(r);
}

HttpClientRequest to(std::uint16_t port, std::string method, std::string target, std::string_view body = {}) {
    HttpClientRequest q;
    q.port = port;
    q.method = std::move(method);
    q.target = std::move(target);
    q.body = body;
    q.idle_timeout_ms = 20000;
    return q;
}

template<class Action>
HttpClientResult forward_while_paused(const HttpClientRequest& request, ProxyPausePoint point, Action action) {
    ProxyPause pause{point};
    active_pause.store(&pause);
    auto forwarded = std::async(std::launch::async, [&] {
        std::string body;
        return http_fetch(request, body);
    });
    pause.reached.arrive_and_wait();
    try { action(); }
    catch (...) { pause.resume.arrive_and_wait(); throw; }
    pause.resume.arrive_and_wait();
    return forwarded.get();
}

void quarantine_during_placement() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.block_bytes = 64;
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

    const std::string prefix(128, 'p');
    auto q = to(front.port, "POST", "/v1/chat/completions", prefix);
    q.headers = {{"X-Session-Id", "quarantine-session"}};
    std::string body;
    const auto seed = http_fetch(q, body);
    require(seed.ok && seed.head.header("x-strix-replica") == "0", "seed both affinities on A");

    const auto blocked = forward_while_paused(q, ProxyPausePoint::before_placement, [&] {
        b.worker_id = a.worker_id.load();
        proxy.refresh();
        const auto states = proxy.states();
        require(!states[0].healthy && !states[1].healthy, "poll published duplicate quarantine");
    });
    const auto deliveries = a.generations.load() + b.generations.load();

    b.worker_id = "second";
    a.busy = 1;
    proxy.refresh();
    const auto prefix_route = http_fetch(to(front.port, "POST", q.target, prefix), body);
    q.body = "{}";
    const auto session_route = http_fetch(q, body);
    const auto prefix_replica = prefix_route.head.header("x-strix-replica");
    const auto session_replica = session_route.head.header("x-strix-replica");
    if (!blocked.ok || blocked.head.status != 503 || deliveries != 1 || !prefix_route.ok || !session_route.ok
        || prefix_replica != "1" || session_replica != "1")
        throw std::runtime_error("quarantine placement: status=" + std::to_string(blocked.head.status)
            + " deliveries=" + std::to_string(deliveries) + " recovered prefix replica=" + prefix_replica
            + " session replica=" + session_replica);
}

void late_connect_failure() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    std::unique_ptr<Served> recovered;
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    a.served.stop();

    const auto q = to(front.port, "POST", "/v1/chat/completions", "{}");
    const auto retried = forward_while_paused(q, ProxyPausePoint::before_connect_failure, [&] {
        recovered = std::make_unique<Served>([&](const HttpRequest& request, HttpResponseWriter& response) {
            a.handle(request, response);
        }, a.served.port);
        // A traverses quarantine and recovery with the same ID. Comparing IDs alone would miss this.
        b.worker_id = a.worker_id.load();
        proxy.refresh();
        require(!proxy.states()[0].healthy, "original worker entered quarantine");
        b.worker_id = "second";
        proxy.refresh();
        require(proxy.states()[0].healthy, "original worker recovered before failure publication");
    });
    require(retried.ok && retried.head.header("x-strix-replica") == "1", "unsent request retries on B");
    require(a.generations == 0 && b.generations == 1, "only the retry reached a worker");
    require(proxy.states()[0].healthy, "stale connect failure marked recovered worker unhealthy");
    const auto status = proxy.status();
    const auto& a_status = status.find("replicas")->as_array()[0];
    require(a_status.find("failed")->as_double() == 0, "stale connect failure counted against recovered worker");
}

enum class AffinityFailure { connect, response, replacement };

void unpinned_affinity_invalidation(AffinityFailure failure) {
    FakeReplica a("A"), b("B");
    if (failure == AffinityFailure::replacement) a.worker_id = "first";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.block_bytes = 64;
    ReplicaProxy proxy(config);
    proxy.refresh();
    std::unique_ptr<Served> recovered;
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

    const std::string prefix(128, 'p');
    auto q = to(front.port, "POST", "/v1/chat/completions", prefix);
    q.headers = {{"X-Session-Id", "legacy-session"}};
    std::string body;
    const auto seed = http_fetch(q, body);
    require(seed.ok && seed.head.status == 200 && seed.head.header("x-strix-replica") == "0",
        "seed both unpinned affinities on A");

    if (failure == AffinityFailure::connect) {
        a.served.stop();
        const auto retried = http_fetch(to(front.port, "POST", q.target, "{}"), body);
        require(retried.ok && retried.head.status == 200 && retried.head.header("x-strix-replica") == "1"
            && !proxy.states()[0].healthy && a.generations == 1 && b.generations == 1,
            "current connect failure marks A unhealthy and retries an unrelated request on B");
        recovered = std::make_unique<Served>([&](const HttpRequest& request, HttpResponseWriter& response) {
            a.handle(request, response);
        }, a.served.port);
    } else if (failure == AffinityFailure::response) {
        const auto cut = http_fetch(to(front.port, "POST", "/cut", "{}"), body);
        require(!cut.ok && cut.head.status == 200 && cut.head.header("x-strix-replica") == "0"
            && body == kEventA && !proxy.states()[0].healthy && a.generations == 2 && b.generations == 0,
            "current response failure is truncated and marks A unhealthy without replaying the request");
        a.served.stop();
        recovered = std::make_unique<Served>([&](const HttpRequest& request, HttpResponseWriter& response) {
            a.handle(request, response);
        }, a.served.port);
    } else {
        a.worker_id = "replacement";
    }
    a.busy = 1;
    proxy.refresh();
    const auto states = proxy.states();
    require(states[0].healthy && states[1].healthy && states[0].capacity.slots_busy == 1
        && states[1].capacity.slots_busy == 0, "both replicas healthy and B has lower reported load");

    // A one-slot difference still allows a prefix hit. Probe each affinity independently.
    const auto prefix_route = http_fetch(to(front.port, "POST", q.target, prefix), body);
    q.body = "{}";
    const auto session_route = http_fetch(q, body);
    const auto prefix_replica = prefix_route.head.header("x-strix-replica");
    const auto session_replica = session_route.head.header("x-strix-replica");
    if (!prefix_route.ok || prefix_route.head.status != 200 || !session_route.ok || session_route.head.status != 200
        || prefix_replica != "1" || session_replica != "1")
        throw std::runtime_error(std::string("unpinned affinity survived worker failure or replacement")
            + ": prefix replica=" + prefix_replica + " session replica=" + session_replica);
}

void client_basics(FakeReplica& a) {
    std::string body;
    auto r = http_fetch(to(a.served.port, "GET", "/api/status"), body);
    require(r.ok && r.head.status == 200 && r.request_sent && r.stage == HttpClientStage::done, "client: plain GET");
    require(body.find("\"slots_total\":4") != std::string::npos && r.body_bytes == body.size(), "client: Content-Length body");
    require(r.head.header("content-type") == "application/json", "client: header lookup");

    // Nothing listens on a port that was just released: the failure is reported before any byte is sent.
    std::uint16_t dead = 0;
    { Served gone([](const HttpRequest&, HttpResponseWriter& w) { w.send(200, "text/plain", "x"); }); dead = gone.port; }
    auto q = to(dead, "POST", "/x", "payload");
    q.connect_timeout_ms = 1500;
    r = http_fetch(q, body);
    require(!r.ok && !r.request_sent && r.stage == HttpClientStage::connect && !r.error.empty(), "client: refused connect");

    // A sink abort closes the connection and is reported as cancelled.
    HttpClientSink sink;
    sink.on_data = [](std::string_view) { return false; };
    r = http_exchange(to(a.served.port, "GET", "/v1/models"), sink);
    require(!r.ok && r.cancelled && r.request_sent && r.stage == HttpClientStage::body, "client: sink abort");
}

template<class Action>
void refuses_admission(Action action, std::string_view expected, const char* message) {
    try { action(); }
    catch (const std::invalid_argument& e) {
        if (std::string_view(e.what()).find(expected) != std::string_view::npos) return;
        throw std::runtime_error(std::string(message) + ": " + e.what());
    }
    throw std::runtime_error(std::string(message) + ": admitted");
}

// Two workers with different packs, tiers, numerics or levers can return different tokens for one request: the
// admission requires one execution identity, and a replaced worker with another identity is not routable.
void execution_admission() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.pair = true;
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "did not report execution_identity",
        "a pair launch needs the execution identity");
    config.pair = false;
    ReplicaProxy legacy(config);
    legacy.admit_distinct_workers();
    require(legacy.states()[0].healthy && legacy.states()[1].healthy, "workers without identities keep legacy admission");
    a.execution = "pack1|fast|n1|0";
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "did not report execution_identity",
        "one published identity binds every worker");
    b.execution = "pack1|exact|n1|0";
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "execution_identity differs",
        "different tiers refused");
    b.execution = a.execution.load();
    config.pair = true;
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy, "equal identities admitted");
    require(proxy.status().find("execution_identity")->as_string() == "pack1|fast|n1|0", "status names the identity");
    b.worker_id = "replacement";
    b.execution = "pack2|fast|n1|0";
    proxy.refresh();
    require(proxy.states()[0].healthy && !proxy.states()[1].healthy, "a replacement with another pack is not routable");
    b.execution = a.execution.load();
    proxy.refresh();
    require(proxy.states()[1].healthy, "a replacement with the admitted identity is routable");
}

// Dispatch-time admission (cx-pairrev2 HIGH 3): a worker replaced at the admitted socket after the last status sweep
// (other instance, other execution) refuses the placed request before any work; the router quarantines it and the
// request runs on the admitted worker, without waiting for refresh().
void dispatch_admission() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    a.execution = "pack1|exact|n1|0|req1";
    b.execution = "pack1|exact|n1|0|req1";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.pair = true;
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    const auto post = [&] {
        HttpClientRequest q;
        q.host = "127.0.0.1"; q.port = front.port; q.method = "POST"; q.target = "/v1/chat/completions";
        q.body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        q.headers.emplace_back("x-strix-expect-worker", "forged");  // a client cannot pin or bypass the check
        std::string body;
        const auto r = http_fetch(q, body);
        return std::make_pair(r, body);
    };
    // Restart between selection and dispatch: B is the least loaded worker, but another process now answers there.
    a.busy = 2;
    proxy.refresh();  // the last sweep before the restart: B admitted and least loaded
    require(proxy.states()[1].healthy && proxy.states()[0].capacity.slots_busy == 2, "sweep sees A busy");
    b.worker_id = "restarted";
    auto [r1, body1] = post();
    require(r1.ok && r1.head.status == 200 && body1.find("\"replica\":\"A\"") != std::string::npos,
        "a replaced worker refuses the placement and the request runs on the admitted worker");
    require(b.refusals == 1 && b.generations == 0, "the replaced worker ran nothing");
    require(!proxy.states()[1].healthy, "the refusing worker is quarantined before the next status sweep");
    require(proxy.status().find("replicas")->as_array()[1].find("refused_at_dispatch")->as_int() == 1,
        "status counts the dispatch refusal");
    // Initial policy mismatch: same instance, but the execution (request contract) changed after admission.
    b.worker_id = "second";
    proxy.refresh();
    require(proxy.states()[1].healthy, "the admitted instance is routable again");
    b.execution = "pack1|exact|n1|0|req2";
    auto [r2, body2] = post();
    require(r2.ok && r2.head.status == 200 && body2.find("\"replica\":\"A\"") != std::string::npos,
        "a worker whose execution changed refuses before work");
    require(b.refusals == 2 && b.generations == 0, "no work on a worker with another request contract");
    // Both refuse: the client gets 503, never a response from a different execution.
    a.execution = "pack9|exact|n1|0|req1";
    a.busy = 0;
    proxy.refresh();
    auto [r3, body3] = post();
    require(r3.ok && r3.head.status == 503 && a.generations == 2, "no admitted worker left: 503, nothing executed");
}

// cx-pairrev3 HIGH 3: an older worker build at the admitted socket (same published instance and execution) ignores the
// expectation headers. Its answer is never relayed: the router quarantines it and places the request on a worker
// that verified the dispatch.
void legacy_worker_not_relayed() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    a.execution = "pack1|exact|n1|0|req1";
    b.execution = "pack1|exact|n1|0|req1";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.pair = true;
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    const auto post = [&] {
        HttpClientRequest q;
        q.host = "127.0.0.1"; q.port = front.port; q.method = "POST"; q.target = "/v1/chat/completions";
        q.body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        std::string body;
        const auto r = http_fetch(q, body);
        return std::make_pair(r, body);
    };
    auto [r0, body0] = post();
    require(r0.ok && r0.head.status == 200 && r0.head.header(strix::serve::kAdmittedWorkerHeader).empty() == false,
        "a verifying worker names itself on the head");
    a.busy = 2;
    proxy.refresh();
    b.legacy = true;
    const int before = b.generations.load();
    auto [r1, body1] = post();
    require(r1.ok && r1.head.status == 200 && body1.find("\"replica\":\"A\"") != std::string::npos,
        "an unverified answer is not relayed; the request runs on the verifying worker");
    require(b.generations.load() == before + 1 && b.refusals == 0, "the legacy worker ignored the expectations");
    require(!proxy.states()[1].healthy, "the unverified worker is quarantined");
    require(proxy.status().find("replicas")->as_array()[1].find("unverified_at_dispatch")->as_int() == 1,
        "status counts the unverified dispatch");
}

// An admitted worker that rejects the client's key answers 401 before its dispatch check (no admission header): the
// proxy relays that status and keeps the worker healthy (no quarantine, no retry to exhaustion).
void auth_error_relayed() {
    FakeReplica a("A"), b("B");
    a.worker_id = "first";
    b.worker_id = "second";
    a.execution = b.execution = "pack1|exact|n1|0|req1";
    a.api_key = b.api_key = "k1";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.pair = true;
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    HttpClientRequest q;
    q.host = "127.0.0.1"; q.port = front.port; q.method = "POST"; q.target = "/v1/chat/completions";
    q.body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    q.headers = {{"Authorization", "Bearer wrong"}};
    std::string body;
    const auto r = http_fetch(q, body);
    require(r.ok && r.head.status == 401, "an authentication failure keeps its status through the proxy");
    require(proxy.states()[0].healthy && proxy.states()[1].healthy, "an auth failure does not quarantine an admitted worker");
    const auto rows = proxy.status().find("replicas")->as_array();
    require(rows[0].find("unverified_at_dispatch")->as_int() == 0 && rows[1].find("unverified_at_dispatch")->as_int() == 0,
        "an auth failure is not an unverified dispatch");
    q.headers = {{"Authorization", "Bearer k1"}};
    const auto ok = http_fetch(q, body);
    require(ok.ok && ok.head.status == 200 && !ok.head.header(strix::serve::kAdmittedWorkerHeader).empty(),
        "the right key is served by a verifying worker");
}

// ---- Work-aware front end: live estimators, slot-cap admission queue, worker-published KV ----

Json router_status(std::uint16_t front_port) {
    std::string body;
    const auto r = http_fetch(to(front_port, "GET", "/router/status"), body);
    require(r.ok && r.head.status == 200, "router status");
    return parse_json(body);
}

double number(const Json& object, const char* key) {
    const Json* value = object.find(key);
    require(value && value->is_number(), key);
    return value->as_double();
}

template<class Condition>
bool eventually(Condition&& condition, std::chrono::milliseconds limit = 10s) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < deadline) {
        if (condition()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return condition();
}

void adaptive_dispatch() {
    std::atomic<bool> release{false}, missing_ack{false};
    std::atomic<bool> deny_joint{false}, deny_local{false}, changed_group{false};
    std::atomic<int> joint{0}, local{0}, active{0};
    auto endpoint = [&](unsigned rank) {
        return [&, rank](const HttpRequest& q, HttpResponseWriter& r) {
            const auto id = std::to_string(rank);
            DeploymentCallbacks callbacks;
            callbacks.execution_identity = [] { return "fixture"; };
            const ClusterWorker worker{changed_group ? "different" : "leased", rank, 4,
                                       strix::profile::Name::standard, true, true};
            if (q.path == "/api/status") {
                Json status = Json::Object{{"worker_instance_id", id}, {"execution_identity", "fixture"},
                    {"capacity", Json::Object{{"slots_total", 4}, {"kv_bytes_free", 64}}}, {"cluster", cluster_worker_json(worker)},
                    {"cluster_status", Json::Object{{"ownership", "joint"}, {"epoch", 9}, {"extra", "ignored"}}}};
                r.send(200, "application/json", status.dump());
                return;
            }
            if (const auto why = dispatch_identity_refusal(q, id, "fixture"); !why.empty()) {
                send_dispatch_refusal(r, why);
                return;
            }
            r.add_response_header(std::string(kAdmittedWorkerHeader), id);
            if (missing_ack) {
                ++joint;
                r.send(200, "application/json", "{}");
                return;
            }
            callbacks.cluster = ClusterBinding{worker, [&](bool paired, std::string_view peer, const HttpRequest&) {
                if (peer != std::to_string(1U - rank)) return ClusterLease{};
                if (paired ? deny_joint.load() : deny_local.load()) return ClusterLease{};
                ++active;
                if (paired) ++joint;
                else ++local;
                return ClusterLease{std::shared_ptr<void>(&active, [&](void*) { --active; }), paired ? 9U : 10U};
            }};
            ClusterLease lease;
            if (refuse_unavailable_ownership(q, r, callbacks, lease)) return;
            if (rank == 0) (void)eventually([&] { return release.load(); }, 5s);
            r.send(200, "application/json", "{}");
        };
    };
    Served a(endpoint(0)), b(endpoint(1));
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.port}, {"127.0.0.1", b.port}};
    config.work = WorkPolicy::priced;
    config.slot_cap = true;
    ClusterPolicy policy;
    policy.execution_identity = "other";
    policy.curve = {{10, 12}, {7, 11}};
    policy.prefill_ms_per_ktok = 100;
    policy.long_prefill_tokens = 4096;
    policy.rejoin_dwell_ms = 0;
    config.kv_bytes_per_token = 1;
    config.cluster = policy;
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "calibration", "stale price admitted");
    config.cluster->execution_identity = "fixture";
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    changed_group = true;
    proxy.refresh();
    require(!proxy.states()[0].healthy && !proxy.states()[1].healthy, "new group silently replaced the admitted one");
    changed_group = false;
    proxy.refresh();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy &&
            number(proxy.status(), "status_sweep") == 3, "missing group recovery");
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) {
        try { proxy.handle(q, r); }
        catch (const std::bad_alloc&) { r.send(500, "text/plain", "allocation failure"); }
    });
    const auto post = [&](std::uint16_t port = 0) {
        HttpClientRequest q;
        q.host = "127.0.0.1"; q.port = port ? port : front.port; q.method = "POST"; q.target = "/v1/completions";
        q.body = R"({"prompt":"abc","max_tokens":32})";
        for (auto header : {kClusterGroupHeader, kClusterPeerHeader, kClusterOwnershipHeader})
            q.headers.emplace_back(header, "forged");
        std::string body;
        return http_fetch(q, body);
    };
    fail_metadata = true;
    require(post().head.status == 500, "metadata failure was not injected");
    const auto rollback = proxy.status();
    for (const auto& row : rollback.find("replicas")->as_array())
        require(!number(row, "inflight") && !number(row, "prefill_tokens_inflight"), "failed placement leaked capacity");
    // Only one request fits the KV credit. The next joint grant proves it was returned on both workers.
    int status = 0;
    std::thread first([&] {
        const auto result = post();
        if (result.head.header("x-strix-cluster-mode") == "lockstep_pair") status = result.head.status;
    });
    const bool paired = eventually([&] { return joint.load() == 1; }, 5s);
    const auto second = post();
    release = true;
    first.join();
    require(paired && status == 200 && second.head.status == 200 &&
        second.head.header("x-strix-cluster-mode") == "replicated_dp" && second.head.header("x-strix-replica") == "1",
        "C1 joint to C2 peer dispatch");
    require(local == 1 && eventually([&] { return active.load() == 0; }), "ownership lease leak");
    const auto stats = *proxy.status().find("adaptive_cluster");
    const auto& ack = *stats.find("acknowledged");
    require(number(ack, "lockstep_pair") == 1 && number(ack, "replicated_dp") == 1 && number(stats, "changes") == 1,
        "adaptive acknowledgements or transitions");
    const auto physical = *proxy.status().find("replicas")->as_array().front().find("cluster_status");
    require(number(physical, "epoch") == 9 && !physical.find("extra"), "unfiltered or missing ownership telemetry");
    deny_joint = true;
    const auto fallback = post();
    require(fallback.head.status == 200 && fallback.head.header("x-strix-cluster-mode") == "local_single" &&
        joint == 1 && local == 2, "pre-work joint refusal did not fall back once");
    deny_local = true;
    require(post().head.status == 503 && joint == 1 && local == 2 &&
            number(*proxy.status().find("adaptive_cluster"), "ownership_declines") == 3,
        "pre-work local refusal retried or marked a peer unhealthy");
    deny_joint = deny_local = false;
    missing_ack = true;
    require(post().head.status == 502 && joint == 2 && local == 2, "unverified ownership replayed");
    require(number(*proxy.status().find("adaptive_cluster")->find("acknowledged"), "lockstep_pair") == 1,
        "missing ownership ACK counted as success");

    // At width four the pair wins again. All four admissions must price
    // the same waiting burst even though two staggered jobs would split.
    missing_ack = false;
    release = false;
    config.kv_bytes_per_token = 0;
    config.cluster->curve = {{10, 12, 14, 16}, {7, 11, 13, 9}};
    config.cluster->arrival_gather_ms = 250;
    ReplicaProxy gathered(config);
    gathered.admit_distinct_workers();
    Served batch([&](const HttpRequest& q, HttpResponseWriter& r) { gathered.handle(q, r); });
    std::vector<std::future<HttpClientResult>> replies;
    for (int i = 0; i < 4; ++i)
        replies.emplace_back(std::async(std::launch::async, [&] { return post(batch.port); }));
    const bool whole = eventually([&] { return joint.load() == 6; }, 4s);
    release = true;
    for (auto& reply : replies) {
        const auto result = reply.get();
        require(result.head.status == 200 && result.head.header("x-strix-cluster-mode") == "lockstep_pair",
                "burst did not dispatch jointly");
    }
    const auto receipt = *gathered.status().find("adaptive_cluster");
    require(whole && number(receipt, "changes") == 0 &&
            number(*receipt.find("acknowledged"), "lockstep_pair") == 4, "queued burst changed modes");

    // Opus #3: planner may emit asymmetric_dp_with_prefill_offload under prefill pressure,
    // but the proxy wire reports the actually executed mode ("replicated_dp") until P/D offload is wired.
    release = false;
    config.cluster->arrival_gather_ms = 0;
    config.cluster->long_prefill_tokens = 16;
    config.cluster->curve = {{10, 12}, {7, 11}};
    ReplicaProxy pd_proxy(config);
    pd_proxy.admit_distinct_workers();
    Served pd_front([&](const HttpRequest& q, HttpResponseWriter& r) { pd_proxy.handle(q, r); });
    const auto post_body = [&](std::uint16_t port, std::string body) {
        HttpClientRequest q;
        q.host = "127.0.0.1"; q.port = port; q.method = "POST"; q.target = "/v1/completions";
        q.body = std::move(body);
        std::string reply;
        return http_fetch(q, reply);
    };
    const int joint_before = joint.load();
    int first_status = 0;
    std::thread pd_first([&] {
        const auto res = post_body(pd_front.port, R"({"prompt":"abc","max_tokens":32})");
        first_status = res.head.status;
    });
    require(eventually([&] { return joint.load() == joint_before + 1; }, 5s), "Opus #3: first request did not enter pair");
    const std::string long_prompt = R"({"prompt":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],"max_tokens":32})";
    const auto pd_second = post_body(pd_front.port, long_prompt);
    release = true;
    pd_first.join();
    require(first_status == 200 && pd_second.head.status == 200 &&
            pd_second.head.header("x-strix-cluster-mode") == "replicated_dp",
            "Opus #3: proxy wire must report replicated_dp instead of unwired asymmetric_dp_with_prefill_offload");
    const auto pd_stats = *pd_proxy.status().find("adaptive_cluster");
    require(number(*pd_stats.find("decisions"), "asymmetric_dp_with_prefill_offload") >= 1 &&
            number(*pd_stats.find("acknowledged"), "asymmetric_dp_with_prefill_offload") == 0 &&
            number(*pd_stats.find("acknowledged"), "replicated_dp") >= 1,
            "Opus #3: planner keeps asymmetric_dp_with_prefill_offload decision while wire acknowledges replicated_dp");
}

// The three policies that have no device qualification yet, switched on together; every sample is taken (no
// estimator warm-up) so one stream is enough to see an estimate.
ReplicaProxyConfig opted_in(const FakeReplica& a, const FakeReplica& b) {
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.work = WorkPolicy::priced;
    config.idle_peer_guard = true;
    config.slot_cap = true;
    config.estimator_warmup_samples = 0;
    return config;
}

// Opt-in heterogeneous routing (--allow-heterogeneous): default remains fail-closed on differing execution_identity;
// when opted in, differing execution_identity (e.g. CUDA + HIP) is admitted with matching model + distinct worker
// instances, X-Strix-Expect-Execution is omitted while X-Strix-Expect-Worker stays pinned, and WorkPolicy::priced
// measures and routes across both replicas.
void heterogeneous_admission() {
    FakeReplica rtx("RTX"), strix("STRIX");
    rtx.worker_id = "rtx-1";
    strix.worker_id = "strix-1";
    rtx.model = "qwen3.8";
    strix.model = "qwen3.8";
    rtx.execution = "strix-worker-v1|qwen3.8|cuda-pack|exact|backend=cuda-a8";
    strix.execution = "strix-worker-v1|qwen3.8|hip-pack|exact|backend=hip";

    ReplicaProxyConfig default_cfg = opted_in(rtx, strix);
    require(!default_cfg.allow_heterogeneous, "allow_heterogeneous defaults strictly to false");
    refuses_admission([&] { ReplicaProxy(default_cfg).admit_distinct_workers(); }, "execution_identity differs",
        "default refuses differing execution_identity");

    // Compatible with adaptive cluster when allow_heterogeneous is opted in.
    {
        ReplicaProxyConfig hetero_cluster = default_cfg;
        hetero_cluster.allow_heterogeneous = true;
        ClusterPolicy policy;
        policy.execution_identity = "fixture";
        policy.curve = {{10, 12}, {7, 11}};
        policy.prefill_ms_per_ktok = 100;
        policy.long_prefill_tokens = 4096;
        hetero_cluster.cluster = policy;
        ReplicaProxy hproxy(hetero_cluster);
        hproxy.admit_distinct_workers();
        require(hproxy.states()[0].healthy && hproxy.states()[1].healthy,
            "allow_heterogeneous admits adaptive cluster with matching model");
    }

    // Mismatched or missing model is refused when any worker publishes model.
    ReplicaProxyConfig hetero = default_cfg;
    hetero.allow_heterogeneous = true;
    strix.model = "deepseek-v4.1";
    refuses_admission([&] { ReplicaProxy(hetero).admit_distinct_workers(); }, "model differs",
        "heterogeneous refuses mismatched model");
    strix.model = nullptr;
    refuses_admission([&] { ReplicaProxy(hetero).admit_distinct_workers(); }, "did not report model",
        "heterogeneous refuses missing model when peer publishes it");
    strix.model = "qwen3.8";

    // Matching model + distinct worker_instance_id + differing execution_identity is admitted.
    ReplicaProxy proxy(hetero);
    proxy.admit_distinct_workers();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy, "heterogeneous replicas admitted");
    auto st = proxy.status();
    require(st.find("allow_heterogeneous")->as_bool(), "status reports allow_heterogeneous=true");
    require(!st.find("execution_identity"), "heterogeneous omits single top-level execution_identity");
    require(st.find("model")->as_string() == "qwen3.8", "status reports admitted model");
    require(st.find("replicas")->as_array()[0].find("execution_identity")->as_string() == rtx.execution.load() &&
            st.find("replicas")->as_array()[1].find("execution_identity")->as_string() == strix.execution.load(),
            "per-replica execution_identity preserved in status");

    // WorkPolicy::priced measures both heterogeneous replicas and routes cleanly without X-Strix-Expect-Execution
    // refusing them, while still pinning X-Strix-Expect-Worker.
    rtx.prefill_ms = 2;
    rtx.pace_ms = 2;
    rtx.paced_events = 6;
    strix.prefill_ms = 40;
    strix.pace_ms = 25;
    strix.paced_events = 6;
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    // Warm both replicas cleanly (no hold skewing EWMA): first lands on RTX (replica 0), then with RTX busy
    // the second lands on Strix (replica 1).
    {
        const std::string prompt_a = "{\"prompt\":\"" + std::string(2048, 'a') + "\",\"max_tokens\":32,\"stream\":true}";
        std::string body_rtx;
        const auto first = http_fetch(to(front.port, "POST", "/v1/completions", prompt_a), body_rtx);
        require(first.ok && first.head.status == 200 && body_rtx.ends_with(kDone) &&
                first.head.header("x-strix-replica") == "0", "first heterogeneous SSE succeeded on RTX");

        rtx.busy = rtx.slots_total.load();
        proxy.refresh();
        const std::string prompt_b = "{\"prompt\":\"" + std::string(2048, 'b') + "\",\"max_tokens\":32,\"stream\":true}";
        std::string body_strix;
        const auto second = http_fetch(to(front.port, "POST", "/v1/completions", prompt_b), body_strix);
        require(second.ok && second.head.status == 200 && body_strix.ends_with(kDone) &&
                second.head.header("x-strix-replica") == "1", "second heterogeneous SSE succeeded on Strix");
        require(rtx.refusals == 0 && strix.refusals == 0, "no execution_identity refusal on heterogeneous dispatch");

        rtx.busy = 0;
        proxy.refresh();
    }
    st = proxy.status();
    const double rtx_ms = number(st.find("replicas")->as_array()[0], "ewma_ms_per_token");
    const double strix_ms = number(st.find("replicas")->as_array()[1], "ewma_ms_per_token");
    require(rtx_ms > 0.0 && strix_ms > 0.0 && rtx_ms < strix_ms,
        "priced estimator distinguishes faster RTX from slower Strix");

    // Next fresh-prompt request should prefer the faster RTX replica by live priced cost.
    {
        const std::string fresh = "{\"prompt\":\"" + std::string(2048, 'z') + "\",\"max_tokens\":64,\"stream\":true}";
        std::string body;
        const auto res = http_fetch(to(front.port, "POST", "/v1/completions", fresh), body);
        require(res.ok && res.head.status == 200 && res.head.header("x-strix-replica") == "0",
            "priced routing prefers faster heterogeneous replica");
    }

    // Per-replica X-Strix-Expect-Worker pinning still quarantines a replaced worker instance at dispatch time.
    rtx.worker_id = "rtx-restarted";
    {
        const std::string fresh2 = "{\"prompt\":\"" + std::string(2048, 'q') + "\",\"max_tokens\":16,\"stream\":true}";
        std::string body;
        const auto res = http_fetch(to(front.port, "POST", "/v1/completions", fresh2), body);
        require(res.ok && res.head.status == 200 && res.head.header("x-strix-replica") == "1",
            "replaced heterogeneous worker refused by X-Strix-Expect-Worker and failed over to peer");
        require(rtx.refusals == 1 && !proxy.states()[0].healthy, "replaced worker quarantined");
    }

    // On refresh, a replacement serving a different model is refused; restoring model makes it healthy again.
    rtx.model = "other-model";
    proxy.refresh();
    require(!proxy.states()[0].healthy && proxy.states()[1].healthy,
        "heterogeneous replacement with different model is not routable");
    rtx.model = "qwen3.8";
    proxy.refresh();
    require(proxy.states()[0].healthy, "heterogeneous replacement with admitted model is routable");
}

// P1-1, P2-2, P3-1: Heterogeneous grouped adaptive cluster (2x grouped + 1x standalone, plus standalone-at-0 gather).
// Verifies per-group execution_identity admission, X-Strix-Expect-Execution dispatch (no 409 quarantine on joint/local),
// follower (group, rank) immutability, unhealthy standalone isolation, and arrival_gather_ms when replica 0 is standalone.
void heterogeneous_grouped_cluster() {
    struct NodeState {
        std::string id;
        std::atomic<const char*> model{"qwen3.8"};
        std::atomic<const char*> exec{"strix-hip-128g"};
        std::atomic<const char*> group{"usb4-pair"};
        std::atomic<unsigned> rank{0};
        std::atomic<bool> grouped{true};
        std::atomic<bool> draining{false};
        std::atomic<bool> release{false};
        std::atomic<int> joint{0}, local{0}, refusals{0}, saw_exec_header{0};
        std::atomic<int> standalone_hits{0};
    };
    std::array<NodeState, 3> nodes;
    nodes[0].id = "node-0"; nodes[0].exec = "strix-hip-128g"; nodes[0].rank = 0; nodes[0].grouped = true;
    nodes[1].id = "node-1"; nodes[1].exec = "strix-hip-128g"; nodes[1].rank = 1; nodes[1].grouped = true;
    nodes[2].id = "node-2"; nodes[2].exec = "strix-hip-64g";  nodes[2].rank = 0; nodes[2].grouped = false;
    nodes[2].group = "";

    auto make_endpoint = [&](std::size_t idx) {
        return [&, idx](const HttpRequest& q, HttpResponseWriter& r) {
            auto& n = nodes[idx];
            const char* mdl = n.model.load();
            const char* ex = n.exec.load();
            const bool is_grp = n.grouped.load();
            const ClusterWorker worker{is_grp ? n.group.load() : "", n.rank.load(), 4,
                                       strix::profile::Name::standard, true, true};
            if (q.path == "/api/status") {
                Json status = Json::Object{{"state", n.draining ? "draining" : "ready"},
                    {"worker_instance_id", n.id},
                    {"capacity", Json::Object{{"slots_total", is_grp ? 4 : 2}, {"kv_bytes_free", 65536}}}};
                if (mdl && *mdl) status.set("model", Json(mdl));
                if (ex && *ex) status.set("execution_identity", Json(ex));
                if (is_grp) {
                    status.set("cluster", cluster_worker_json(worker));
                    status.set("cluster_status", Json::Object{{"ownership", "joint"}, {"epoch", 7}});
                }
                r.send(200, "application/json", status.dump());
                return;
            }
            if (!q.header(kExpectExecutionHeader).empty()) ++n.saw_exec_header;
            if (const auto why = dispatch_identity_refusal(q, n.id, ex ? ex : ""); !why.empty()) {
                ++n.refusals;
                send_dispatch_refusal(r, why);
                return;
            }
            r.add_response_header(std::string(kAdmittedWorkerHeader), n.id);
            if (is_grp) {
                DeploymentCallbacks callbacks;
                callbacks.execution_identity = [ex] { return std::string(ex ? ex : ""); };
                const std::string expected_peer = idx == 0 ? nodes[1].id : nodes[0].id;
                callbacks.cluster = ClusterBinding{worker, [&](bool paired, std::string_view peer, const HttpRequest&) {
                    if (peer != expected_peer) return ClusterLease{};
                    if (paired) ++n.joint;
                    else ++n.local;
                    return ClusterLease{std::shared_ptr<void>(&n, [](void*) {}), paired ? 7U : 8U};
                }};
                ClusterLease lease;
                if (refuse_unavailable_ownership(q, r, callbacks, lease)) {
                    ++n.refusals;
                    return;
                }
                if (n.rank.load() == 0 && !n.release.load()) (void)eventually([&] { return n.release.load(); }, 5s);
            } else {
                ++n.standalone_hits;
            }
            r.send(200, "application/json", "{\"node\":" + std::to_string(idx) + "}");
        };
    };

    Served s0(make_endpoint(0)), s1(make_endpoint(1)), s2(make_endpoint(2));
    ClusterPolicy policy;
    policy.execution_identity = "fixture-policy";
    policy.curve.local_ms = {10, 12, 14, 16};
    policy.curve.lockstep_ms = {6.5, 11, 13, 16};
    policy.curve.worker_local_ms = {
        {10, 12, 14, 16},
        {10, 12, 14, 16},
        {16, 20},
    };
    policy.curve.tp_cliques = {
        {0b011ULL, {6.5, 11, 13, 16}},
        {0b111ULL, {9.8, 14, 16, 19}},
    };
    policy.prefill_ms_per_ktok = 100;
    policy.long_prefill_tokens = 4096;
    policy.rejoin_dwell_ms = 0;

    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", s0.port}, {"127.0.0.1", s1.port}, {"127.0.0.1", s2.port}};
    config.work = WorkPolicy::priced;
    config.slot_cap = true;
    config.allow_heterogeneous = true;
    config.cluster = policy;

    // P1-1 admission checks: mismatched group execution_identity, empty execution_identity, missing model all refused.
    nodes[1].exec = "strix-hip-64g";
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "execution_identity differs",
        "mismatched group execution_identity refused under allow_heterogeneous && cluster");
    nodes[1].exec = "strix-hip-128g";

    nodes[2].exec = "";
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "did not report execution_identity",
        "missing execution_identity refused under allow_heterogeneous && cluster");
    nodes[2].exec = "strix-hip-64g";

    nodes[0].model = "";
    nodes[1].model = "";
    nodes[2].model = "";
    refuses_admission([&] { ReplicaProxy(config).admit_distinct_workers(); }, "did not report model",
        "missing model refused under allow_heterogeneous && cluster");
    nodes[0].model = nodes[1].model = nodes[2].model = "qwen3.8";

    // Valid heterogeneous grouped admission: 2x grouped (strix-hip-128g) + 1x standalone (strix-hip-64g).
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy && proxy.states()[2].healthy,
        "2x grouped + 1x standalone admitted");
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    const auto post = [&](std::uint16_t port, std::string body = R"({"prompt":"abc","max_tokens":32})") {
        HttpClientRequest q;
        q.host = "127.0.0.1"; q.port = port; q.method = "POST"; q.target = "/v1/completions";
        q.body = std::move(body);
        std::string resp;
        return http_fetch(q, resp);
    };

    // C=1 dispatches "joint" to leader 0 with X-Strix-Expect-Execution; concurrent C=2 dispatches "local" to follower 1.
    int first_status = 0;
    std::string first_mode;
    std::thread t1([&] {
        const auto res = post(front.port);
        first_status = res.head.status;
        first_mode = res.head.header("x-strix-cluster-mode");
    });
    require(eventually([&] { return nodes[0].joint.load() == 1; }, 5s), "C=1 joint reached grouped leader 0");
    const auto second = post(front.port);
    nodes[0].release = true;
    t1.join();
    require(first_status == 200 && first_mode == "lockstep_pair",
        "grouped heterogeneous C=1 joint succeeded without 409 quarantine");
    require(second.ok && second.head.status == 200 &&
            second.head.header("x-strix-cluster-mode") == "replicated_dp" &&
            second.head.header("x-strix-replica") == "1",
        "grouped heterogeneous C=2 local succeeded on follower 1 without 409 quarantine");
    require(nodes[0].saw_exec_header >= 1 && nodes[1].saw_exec_header >= 1 &&
            nodes[0].refusals == 0 && nodes[1].refusals == 0 && nodes[2].refusals == 0,
        "X-Strix-Expect-Execution sent and zero 409 refusals on grouped heterogeneous cluster");
    require(proxy.states()[0].healthy && proxy.states()[1].healthy && proxy.states()[2].healthy,
        "no worker quarantined after grouped heterogeneous dispatch");

    // P2-2(c): Unhealthy standalone worker does NOT mark healthy TP group {0,1} unhealthy.
    nodes[2].draining = true;
    proxy.refresh();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy && !proxy.states()[2].healthy,
        "unhealthy standalone worker must not mark healthy TP group unhealthy");
    nodes[2].draining = false;
    proxy.refresh();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy && proxy.states()[2].healthy,
        "standalone worker recovers cleanly");

    // P2-2(b): Follower rank or group mutation marks the group unhealthy while leaving standalone healthy.
    nodes[1].rank = 0;
    proxy.refresh();
    require(!proxy.states()[0].healthy && !proxy.states()[1].healthy && proxy.states()[2].healthy,
        "follower rank change must quarantine group without affecting standalone");
    nodes[1].rank = 1;
    proxy.refresh();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy && proxy.states()[2].healthy,
        "group recovers after follower rank restored");

    // Also dispatch a request onto standalone worker 2 (while group {0,1} is down via group change) and verify exec header.
    nodes[1].group = "changed";
    proxy.refresh();
    require(!proxy.states()[0].healthy && !proxy.states()[1].healthy && proxy.states()[2].healthy,
        "follower group mutation quarantines group while standalone stays healthy");
    const auto solo = post(front.port);
    require(solo.ok && solo.head.status == 200 && solo.head.header("x-strix-replica") == "2" &&
            nodes[2].saw_exec_header >= 1 && nodes[2].standalone_hits >= 1 && nodes[2].refusals == 0,
        "standalone worker serves cleanly with X-Strix-Expect-Execution when group is down");
    nodes[1].group = "usb4-pair";
    proxy.refresh();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy && proxy.states()[2].healthy,
        "group recovers after follower group restored");

    // P2-2(a): Standalone at replica 0 + admitted group at replicas {1, 2} still activates arrival_gather_ms!
    {
        nodes[0].release = false;
        nodes[0].joint = 0;
        nodes[1].joint = 0;
        ReplicaProxyConfig rev_cfg = config;
        // Put standalone (s2) at replica 0, and grouped pair (s0=rank 0, s1=rank 1) at replicas 1 and 2.
        rev_cfg.replicas = {{"127.0.0.1", s2.port}, {"127.0.0.1", s0.port}, {"127.0.0.1", s1.port}};
        rev_cfg.cluster->curve.worker_local_ms = {
            {16, 20},
            {10, 12, 14, 16},
            {10, 12, 14, 16},
        };
        rev_cfg.cluster->curve.lockstep_ms = {6.5, 11, 13, 5.0};
        rev_cfg.cluster->curve.tp_cliques = {
            {0b110ULL, {6.5, 11, 13, 5.0}}, // group at {1, 2} wins at width 4
        };
        rev_cfg.cluster->arrival_gather_ms = 250;
        ReplicaProxy gathered(rev_cfg);
        gathered.admit_distinct_workers();
        require(gathered.states()[0].healthy && gathered.states()[1].healthy && gathered.states()[2].healthy,
            "standalone-at-0 + grouped-{1,2} admitted");
        // Mark standalone replica 0 draining: healthy group {1,2} must remain healthy and still gather!
        nodes[2].draining = true;
        gathered.refresh();
        require(!gathered.states()[0].healthy && gathered.states()[1].healthy && gathered.states()[2].healthy,
            "unhealthy standalone at replica 0 must not mark group {1,2} unhealthy");
        Served batch([&](const HttpRequest& q, HttpResponseWriter& r) { gathered.handle(q, r); });
        std::vector<std::future<HttpClientResult>> replies;
        for (int i = 0; i < 4; ++i)
            replies.emplace_back(std::async(std::launch::async, [&] { return post(batch.port); }));
        const bool all_joint = eventually([&] { return nodes[0].joint.load() == 4; }, 4s);
        nodes[0].release = true;
        for (auto& reply : replies) {
            const auto res = reply.get();
            require(res.ok && res.head.status == 200 &&
                    res.head.header("x-strix-cluster-mode") == "lockstep_pair" &&
                    res.head.header("x-strix-replica") == "1",
                "standalone-at-0 gather burst did not dispatch jointly onto group {1,2} leader at replica 1");
        }
        const auto receipt = *gathered.status().find("adaptive_cluster");
        require(all_joint && number(receipt, "changes") == 0 &&
                number(*receipt.find("acknowledged"), "lockstep_pair") == 4,
            "standalone-at-0 arrival_gather_ms failed to gather 4-request burst");
        nodes[2].draining = false;
    }
}

// Pre-receipt discipline: a router started without policy switches runs the incumbent placement.
void incumbent_defaults() {
    FakeReplica a("A"), b("B");
    ReplicaProxyConfig config;
    require(config.work == WorkPolicy::count && !config.idle_peer_guard && !config.slot_cap &&
            config.cohort_dilation == 0.0, "the unqualified policies are opt-in and carry no device constant");
    const ReplicaRouterOptions options;
    require(options.work == WorkPolicy::count && !options.idle_peer_guard && !options.slot_cap &&
            options.cohort_dilation == 0.0, "the router's own defaults are the incumbent policy");
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    ReplicaProxy proxy(config);
    proxy.refresh();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    auto status = router_status(front.port);
    require(status.find("work_policy")->as_string() == "count" && !status.find("work_aware") &&
            !status.find("slot_cap")->as_bool() && !status.find("idle_peer_guard")->as_bool() &&
            number(status, "cohort_dilation") == 0.0 && status.find("estimator_source")->as_string() == "off" &&
            status.find("policy_preset")->as_string() == "incumbent" &&
            status.find("kv_reservation")->as_string() == "off",
        "status reports the incumbent policy");
    // No slot cap: a third concurrent generation is forwarded past two one-slot workers, as before.
    a.slots_total = b.slots_total = 1;
    a.hold = b.hold = true;
    proxy.refresh();
    const std::string prompt = "{\"prompt\":\"" + std::string(256, 'd') + "\",\"max_tokens\":16,\"stream\":true}";
    std::vector<std::future<HttpClientResult>> streams;
    for (int i = 0; i < 3; ++i)
        streams.push_back(std::async(std::launch::async, [&] {
            std::string ignored;
            return http_fetch(to(front.port, "POST", "/v1/completions", prompt), ignored);
        }));
    require(eventually([&] { return a.active + b.active == 3; }), "default: no slot cap, no admission queue");
    status = router_status(front.port);
    require(number(status, "queued") == 0.0 && number(status, "queued_total") == 0.0, "nothing waits by default");
    // And no estimator runs: the stream is passed through without being read.
    a.hold = b.hold = false;
    for (auto& s : streams) require(s.get().ok, "default streams complete");
    status = router_status(front.port);
    for (const auto& row : status.find("replicas")->as_array())
        require(number(row, "ewma_ms_per_token") == 0.0 && number(row, "ewma_prefill_ms_per_ktok") == 0.0,
            "the default policy measures nothing");
    config.work = WorkPolicy::tokens;
    require(ReplicaProxy(config).status().find("work_policy")->as_string() == "tokens" &&
            ReplicaProxy(config).status().find("work_aware")->as_bool(), "--work-aware keeps its token-sum meaning");
}

// The estimators that placement reads were never written: every completed stream now feeds them.
void live_estimators() {
    FakeReplica a("A"), b("B");
    const auto config = opted_in(a, b);
    ReplicaProxy proxy(config);
    proxy.refresh();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    auto status = router_status(front.port);
    require(status.find("work_aware")->as_bool() && status.find("work_policy")->as_string() == "priced" &&
            status.find("slot_cap")->as_bool() && status.find("idle_peer_guard")->as_bool() &&
            status.find("estimator_source")->as_string() == "sse-token-events", "status reports the opted-in policies");
    for (const auto& row : status.find("replicas")->as_array())
        require(number(row, "ewma_ms_per_token") == 0.0 && number(row, "ewma_prefill_ms_per_ktok") == 0.0,
            "unmeasured before the first completion");

    const std::string prompt = "{\"prompt\":\"" + std::string(4000, 'w') + "\",\"max_tokens\":64,\"stream\":true}";
    std::string body;
    // Start pacing only after the proxy has observed event one. Otherwise a delayed
    // reader can receive several events together and shorten the measured interval.
    a.pace_after_first_ack = b.pace_after_first_ack = true;
    HttpClientSink sink;
    sink.on_data = [&](std::string_view data) {
        body.append(data);
        if (body == kEventA) a.release_second = b.release_second = true;
        return true;
    };
    const auto first = http_exchange(to(front.port, "POST", "/v1/completions", prompt), sink);
    a.pace_after_first_ack = b.pace_after_first_ack = false;
    require(first.ok && first.head.status == 200 && body.ends_with(kDone), "paced stream passes through");
    const auto replica = static_cast<std::size_t>(std::stoul(first.head.header("x-strix-replica")));
    status = router_status(front.port);
    const auto& row = status.find("replicas")->as_array()[replica];
    // Six token events four milliseconds apart (the terminator is not one): at least 3 ms per event whatever the
    // scheduler does.
    require(number(row, "ewma_ms_per_token") >= 3.0 && number(row, "ewma_ms_per_token") < 2000.0,
        "per-token estimator updated on completion");
    require(number(row, "ewma_prefill_ms_per_ktok") > 0.0, "time-to-first-token estimator updated at the first event");
    require(number(row, "prefill_tokens_inflight") == 0.0 && number(row, "decode_slots_inflight") == 0.0 &&
            number(row, "inflight") == 0.0, "both ledgers are empty after completion");
    const auto& idle = status.find("replicas")->as_array()[1U - replica];
    require(number(idle, "ewma_ms_per_token") == 0.0, "the replica that served nothing stays unmeasured");
    proxy.refresh();
    require(proxy.states()[replica].ewma_ms_per_token >= 3.0 && proxy.states()[replica].ewma_prefill_ms_per_ktok > 0.0,
        "a status sweep carries the live estimators into the replica state");

    // While a stream is open its prompt has left prefill and it holds one decode slot.
    a.hold = b.hold = true;
    auto open = std::async(std::launch::async, [&] {
        std::string ignored;
        return http_fetch(to(front.port, "POST", "/v1/completions", prompt), ignored);
    });
    require(eventually([&] {
        std::uint64_t slots = 0, prefilling = 0;
        const auto open_status = router_status(front.port);
        for (const auto& r : open_status.find("replicas")->as_array()) {
            slots += static_cast<std::uint64_t>(number(r, "decode_slots_inflight"));
            prefilling += static_cast<std::uint64_t>(number(r, "prefill_tokens_inflight"));
        }
        return slots == 1 && prefilling == 0 && a.active + b.active == 1;
    }), "an open stream: one decode slot, no prefill tokens");
    a.hold = b.hold = false;
    require(open.get().ok, "held stream completes");

    // A non-generation route and a failed stream give no sample.
    const auto before = number(router_status(front.port).find("replicas")->as_array()[replica], "ewma_ms_per_token");
    (void)http_fetch(to(front.port, "GET", "/v1/models"), body);
    require(number(router_status(front.port).find("replicas")->as_array()[replica], "ewma_ms_per_token") == before,
        "only generation streams are measured");
    // A generation that is not an SSE stream has no token boundaries: no sample, counted as unmeasured.
    require(number(router_status(front.port), "unmeasured_generations") == 0.0, "every SSE stream was measured");
    const auto plain = http_fetch(to(front.port, "POST", "/v1/chat/completions", "{\"messages\":[]}"), body);
    status = router_status(front.port);
    require(plain.ok && plain.head.status == 200 && number(status, "unmeasured_generations") == 1.0,
        "a non-streaming generation is counted as unmeasured");
    double samples = 0.0;
    for (const auto& r : status.find("replicas")->as_array()) samples += number(r, "ewma_ms_per_token");
    require(samples == before, "a body delivered in pieces is not a per-token sample");
}

// The classifier that decides what a token event is, on the frames src/serve/api.cpp writes.
void sse_token_events() {
    const auto count = [](std::string_view body, std::size_t piece = std::string_view::npos) {
        SseTokenEvents events;
        std::uint64_t fed = 0;
        for (std::size_t at = 0; at < body.size(); at += std::min(piece, body.size() - at))
            fed += events.feed(body.substr(at, piece));
        require(fed == events.tokens(), "feed() returns what tokens() accumulates");
        return events.tokens();
    };
    const std::string progress = ": progress {\"phase\":\"prefill\",\"prefilled_tokens\":512,\"cached_tokens\":0,\"total_tokens\":4096}\n\n";
    const std::string keepalive = ": keepalive\n\n";
    require(count(progress + keepalive + progress) == 0, "comment frames are not events");
    require(count(": progress {\"phase\":\"decode\"}\n\n") == 0, "a decode-phase comment is not a token");
    // /v1/completions with receipts: empty first chunk, text chunks, terminal chunk, [DONE].
    const std::string empty_first = "data: {\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":null}],\"strix\":{\"x\":1}}\n\n";
    const std::string terminal = "data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":2}}\n\n";
    require(count(empty_first) == 0 && count(terminal + kDone) == 0, "empty chunks and [DONE] are not tokens");
    const std::string completion = empty_first + progress + keepalive + kEventA + progress + kEventB + terminal + kDone;
    require(count(completion) == 2, "/v1/completions: two text chunks");
    for (const std::size_t piece : {std::size_t{1}, std::size_t{2}, std::size_t{7}, std::size_t{64}})
        require(count(completion, piece) == 2, "the count does not depend on how the body is cut into pieces");
    // /v1/chat/completions: role chunk, content, reasoning, a tool call, finish.
    const auto chat = [](const std::string& delta, const char* finish = "null") {
        return "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":" + delta +
               ",\"logprobs\":null,\"finish_reason\":" + finish + "}]}\n\n";
    };
    require(count(chat("{\"role\":\"assistant\",\"content\":\"\"}")) == 0, "the role chunk is not a token");
    require(count(chat("{\"content\":\"hi\"}")) == 1 && count(chat("{\"reasoning_content\":\"hm\"}")) == 1 &&
            count(chat("{\"tool_calls\":[{\"index\":0}]}")) == 1 && count(chat("{\"tool_calls\":[]}")) == 0 &&
            count(chat("{\"role\":\"assistant\",\"content\":\"hi\"}")) == 1, "chat chunks with output");
    require(count(chat("{}", "\"stop\"")) == 0, "the finish chunk is not a token");
    // /v1/responses and /v1/messages: named events.
    const auto named = [](const char* name) { return std::string("event: ") + name + "\ndata: {\"type\":\"x\",\"delta\":\"t\"}\n\n"; };
    for (const char* name : {"response.created", "response.in_progress", "response.output_item.added",
             "response.content_part.added", "response.output_text.done", "response.completed", "message_start",
             "content_block_start", "content_block_stop", "message_delta", "message_stop", "ping"})
        require(count(named(name)) == 0, name);
    for (const char* name : {"response.output_text.delta", "response.reasoning_text.delta",
             "response.function_call_arguments.delta", "content_block_delta"})
        require(count(named(name)) == 1, name);
    // Framing: CRLF lines, a data field split over lines, no space after the colon, a frame without data.
    require(count("data:{\"choices\":[{\"text\":\"a\"}]}\r\n\r\n") == 1, "CRLF and no space after the colon");
    require(count("data: {\"choices\":\ndata: [{\"text\":\"a\"}]}\n\n") == 1, "a data field over two lines");
    require(count("event: response.output_text.delta\n\n") == 0, "a frame without data is not an event");
    require(count("data: not json\n\n") == 0 && count("data: {\"choices\":7}\n\n") == 0 &&
            count("data: [\"choices\"]\n\n") == 0, "anything else is not a token");
    require(count(kEventA.substr(0, kEventA.size() - 1)) == 0, "an unterminated frame is not counted");
    // An oversized frame is skipped and the next one is classified again.
    const std::string huge = "data: {\"choices\":[{\"text\":\"" + std::string(SseTokenEvents::kMaxFrameBytes + 16U, 'h') + "\"}]}\n\n";
    require(count(huge) == 0 && count(huge + kEventA, 4096) == 1, "an oversized frame is passed over");
}

// P1 of the review: a real worker writes its first event right after the headers and `: progress` / `: keepalive`
// comments while it prefills. None of that is the first token: the prompt stays in the prefill ledger, the
// time-to-first-token sample spans the prefill, and the per-token sample counts token events only.
void prefill_comments_are_not_tokens() {
    for (const char* path : {"/v1/responses", "/v1/messages", "/v1/completions", "/v1/chat/completions"}) {
        FakeReplica a("A"), b("B");
        a.preamble = b.preamble = true;
        a.hold_prefill = b.hold_prefill = true;
        a.paced_events = b.paced_events = 5;
        a.pace_ms = b.pace_ms = 20;
        ReplicaProxy proxy(opted_in(a, b));
        proxy.refresh();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
        // 4000 prompt bytes: about 1000 prompt tokens.
        const std::string field = std::string_view(path) == "/v1/completions" ? "prompt" : "input";
        const std::string request = "{\"" + field + "\":\"" + std::string(4000, 'w') + "\",\"max_tokens\":64,\"stream\":true}";
        std::mutex seen_mutex;
        std::string seen;
        const auto began = std::chrono::steady_clock::now();
        auto stream = std::async(std::launch::async, [&] {
            HttpClientSink sink;
            sink.on_data = [&](std::string_view data) {
                const std::lock_guard lock(seen_mutex);
                seen.append(data);
                return true;
            };
            return http_exchange(to(front.port, "POST", path, request), sink);
        });
        // The client already holds the worker's first event, three progress comments and a keepalive.
        require(eventually([&] {
            const std::lock_guard lock(seen_mutex);
            std::size_t comments = 0;
            for (auto at = seen.find(": progress"); at != std::string::npos; at = seen.find(": progress", at + 1)) ++comments;
            return comments >= 3 && seen.find(": keepalive") != std::string::npos &&
                   (seen.starts_with("event: ") || seen.starts_with("data: "));
        }), "the worker's preamble and prefill comments reach the client");
        std::this_thread::sleep_for(150ms);
        auto status = router_status(front.port);
        std::uint64_t prefilling = 0, slots = 0;
        double estimates = 0.0;
        for (const auto& row : status.find("replicas")->as_array()) {
            prefilling += static_cast<std::uint64_t>(number(row, "prefill_tokens_inflight"));
            slots += static_cast<std::uint64_t>(number(row, "decode_slots_inflight"));
            estimates += number(row, "ewma_prefill_ms_per_ktok") + number(row, "ewma_ms_per_token");
        }
        if (prefilling < 900 || slots != 1 || estimates != 0.0)
            throw std::runtime_error(std::string(path) + ": bytes before the first token moved the request out of prefill"
                " (prefill_tokens_inflight=" + std::to_string(prefilling) + ", samples=" + std::to_string(estimates) + ")");
        const double held_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        a.hold_prefill = b.hold_prefill = false;
        const auto result = stream.get();
        require(result.ok && result.head.status == 200, "the stream completes");
        const auto replica = static_cast<std::size_t>(std::stoul(result.head.header("x-strix-replica")));
        status = router_status(front.port);
        const auto& row = status.find("replicas")->as_array()[replica];
        const double ttft = number(row, "ewma_prefill_ms_per_ktok"), per_token = number(row, "ewma_ms_per_token");
        // About one kilotoken of prompt: the sample is the time to the first token event, which the test held back
        // for held_ms. (Dispatch came after `began`, so allow the request's own start-up.)
        if (!(ttft >= 0.6 * held_ms && ttft < 60000.0))
            throw std::runtime_error(std::string(path) + ": time to first token " + std::to_string(ttft) +
                                     " ms/ktok does not span the prefill of " + std::to_string(held_ms) + " ms");
        // Five token events 20 ms apart: four intervals of at least 20 ms. A count that included the preamble and
        // the comments, or a span that started at the first byte, would be far outside this.
        if (!(per_token >= 19.0 && per_token < 0.25 * held_ms + 60.0))
            throw std::runtime_error(std::string(path) + ": per-token estimate " + std::to_string(per_token) +
                                     " ms is not the pace of the token events");
        require(number(row, "prefill_tokens_inflight") == 0.0 && number(row, "inflight") == 0.0 &&
                number(status, "unmeasured_generations") == 0.0, "ledgers are empty and the stream was measured");
        std::string body;
        {
            const std::lock_guard lock(seen_mutex);
            body = seen;
        }
        require(body.find(": progress {\"phase\":\"decode\"") != std::string::npos && body.find(": keepalive\n\n") != std::string::npos,
            "comment frames pass through unchanged");
    }
}

// Two one-slot workers: the third concurrent request waits for a completion instead of overbooking a worker.
void slot_cap_queue() {
    FakeReplica a("A"), b("B");
    a.slots_total = b.slots_total = 1;
    a.hold = b.hold = true;
    const std::string prompt = "{\"prompt\":\"" + std::string(256, 's') + "\",\"max_tokens\":16,\"stream\":true}";
    const auto stream = [&](std::uint16_t port) {
        return std::async(std::launch::async, [&, port] {
            std::string body;
            auto result = http_fetch(to(port, "POST", "/v1/completions", prompt), body);
            return std::pair(result, body);
        });
    };
    {
        auto config = opted_in(a, b);
        config.block_bytes = 64;
        ReplicaProxy proxy(config);
        proxy.refresh();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
        auto one = stream(front.port), two = stream(front.port);
        require(eventually([&] { return a.active == 1 && b.active == 1; }),
            "a shared-prefix pair of requests lands 1-vs-1, never 2-vs-0");
        auto three = stream(front.port);
        require(eventually([&] { return number(router_status(front.port), "queued") == 1.0; }),
            "the third request waits in the admission queue");
        require(a.peak == 1 && b.peak == 1 && a.generations + b.generations == 2,
            "no worker ever holds more requests than its slots");
        // Control requests hold no slot: with every slot taken and a request waiting they are forwarded at once,
        // and they do not take the slot the waiter is waiting for.
        {
            std::string answer;
            const auto began = std::chrono::steady_clock::now();
            const auto models = http_fetch(to(front.port, "GET", "/v1/models"), answer);
            require(models.ok && models.head.status == 200 && answer.find("\"data\"") != std::string::npos,
                "GET /v1/models is answered while every generation slot is busy");
            auto forget = to(front.port, "DELETE", "/v1/sessions/conv-1");
            const auto deleted = http_fetch(forget, answer);
            require(deleted.ok && deleted.head.status == 200 && answer.find("\"deleted\"") != std::string::npos,
                "a session delete is answered while every generation slot is busy");
            require(std::chrono::steady_clock::now() - began < 5s, "control requests do not wait for a slot");
            const auto during = router_status(front.port);
            double inflight = 0.0;
            for (const auto& row : during.find("replicas")->as_array()) inflight += number(row, "inflight");
            require(a.models_served + b.models_served == 1 && number(during, "queued") == 1.0 &&
                    number(during, "queued_total") == 0.0 && number(during, "queue_rejected") == 0.0 &&
                    number(during, "unplaced") == 0.0 && inflight == 2.0,
                "control requests are outside the slot cap and the admission queue");
        }
        // The status poll must not admit it either: both workers still report every slot taken by this router.
        proxy.refresh();
        std::this_thread::sleep_for(50ms);
        require(a.generations + b.generations == 2 && number(router_status(front.port), "queued") == 1.0,
            "a sweep without a completion admits nothing");
        a.hold = false;
        const auto third = three.get();
        require(third.first.ok && third.first.head.status == 200 && third.second.ends_with(kDone) &&
                third.first.head.header("x-strix-replica") == "0", "the waiter takes the slot that freed");
        b.hold = false;
        require(one.get().first.ok && two.get().first.ok, "held streams complete");
        const auto status = router_status(front.port);
        require(a.peak == 1 && b.peak == 1 && number(status, "queued") == 0.0 && number(status, "queued_total") == 1.0 &&
                number(status, "queue_timeouts") == 0.0 && number(status, "unplaced") == 0.0, "queue counters");
    }
    // Bounded: a wait that runs out is a clean 503 with Retry-After, and the worker was never overbooked.
    a.hold = b.hold = true;
    a.peak = b.peak = 0;
    {
        auto config = opted_in(a, b);
        config.queue_timeout_ms = 150;
        ReplicaProxy proxy(config);
        proxy.refresh();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
        auto one = stream(front.port), two = stream(front.port);
        require(eventually([&] { return a.active == 1 && b.active == 1; }), "both slots taken");
        const auto began = std::chrono::steady_clock::now();
        const auto late = stream(front.port).get();
        require(late.first.ok && late.first.head.status == 503 && late.first.head.header("retry-after") == "1" &&
                late.second.find("admission timeout") != std::string::npos &&
                std::chrono::steady_clock::now() - began >= 150ms, "queue timeout: 503 with Retry-After");
        require(a.peak == 1 && b.peak == 1, "the timed-out request reached no worker");
        const auto status = router_status(front.port);
        require(number(status, "queue_timeouts") == 1.0 && number(status, "unplaced") == 1.0, "timeout counters");
        a.hold = b.hold = false;
        require(one.get().first.ok && two.get().first.ok, "held streams complete");
    }
    // max_queued = 0: no queue, the saturated request is refused at once. slot_cap = false: the previous behaviour.
    a.hold = b.hold = true;
    a.peak = b.peak = 0;
    {
        auto config = opted_in(a, b);
        config.max_queued = 0;
        ReplicaProxy proxy(config);
        proxy.refresh();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
        auto one = stream(front.port), two = stream(front.port);
        require(eventually([&] { return a.active == 1 && b.active == 1; }), "both slots taken");
        const auto refused = stream(front.port).get();
        std::string models;
        require(http_fetch(to(front.port, "GET", "/v1/models"), models).head.status == 200,
            "no queue and no free slot: a control request is still forwarded");
        require(refused.first.head.status == 503 && refused.second.find("queue is full") != std::string::npos &&
                number(router_status(front.port), "queue_rejected") == 1.0 &&
                number(router_status(front.port), "queued_total") == 0.0,
            "queue disabled: 503 at once, and a refused request never counted as queued");

        ReplicaProxyConfig open_config = config;
        open_config.slot_cap = false;
        ReplicaProxy open_proxy(open_config);
        open_proxy.refresh();
        Served open_front([&](const HttpRequest& q, HttpResponseWriter& r) { open_proxy.handle(q, r); });
        auto extra = stream(open_front.port);
        require(eventually([&] { return a.active + b.active == 3; }), "slot cap off forwards past slots_total");
        a.hold = b.hold = false;
        require(one.get().first.ok && two.get().first.ok && extra.get().first.ok, "held streams complete");
    }
}

// P4 of the review: requests of equal length are served in arrival order. A request that arrives while others wait
// joins the queue behind them; it is not placed directly.
void queue_keeps_arrival_order() {
    FakeReplica a("A"), b("B");
    a.slots_total = b.slots_total = 1;
    a.hold = b.hold = true;
    a.paced_events = b.paced_events = 1;
    auto config = opted_in(a, b);
    ReplicaProxy proxy(config);
    proxy.refresh();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    const std::string prompt = "{\"prompt\":\"" + std::string(256, 'o') + "\",\"max_tokens\":16,\"stream\":true}";
    const auto stream = [&](std::string tag) {
        return std::async(std::launch::async, [&, tag] {
            auto q = to(front.port, "POST", "/v1/completions", prompt);
            q.headers = {{"X-Tag", tag}};
            std::string body;
            return http_fetch(q, body);
        });
    };
    std::vector<std::future<HttpClientResult>> running;
    running.push_back(stream("h0"));
    running.push_back(stream("h1"));
    require(eventually([&] { return a.active == 1 && b.active == 1; }), "both slots taken");
    const std::vector<std::string> waiters{"w0", "w1", "w2", "w3", "w4", "w5"};
    for (std::size_t i = 0; i < waiters.size(); ++i) {
        running.push_back(stream(waiters[i]));
        require(eventually([&] { return number(router_status(front.port), "queued") == static_cast<double>(i + 1U); }),
            "each arrival joins the queue");
        std::this_thread::sleep_for(3ms);   // distinct arrival times
    }
    // Slots now turn over quickly: each completion admits exactly the request that waited longest.
    a.hold = b.hold = false;
    for (auto& r : running) require(r.get().ok, "queued stream completes");
    std::vector<std::string> served;
    for (auto* worker : {&a, &b}) {
        const std::lock_guard lock(worker->order_mutex);
        // Per worker the order is the admission order of the requests that landed there.
        std::vector<std::string> mine;
        for (const auto& tag : worker->order) if (tag.starts_with("w")) mine.push_back(tag);
        if (!std::is_sorted(mine.begin(), mine.end())) {
            std::string seen;
            for (const auto& tag : worker->order) seen += tag + " ";
            throw std::runtime_error("worker " + worker->name + " served a later arrival before an earlier one: " + seen);
        }
        served.insert(served.end(), mine.begin(), mine.end());
    }
    const auto status = router_status(front.port);
    require(served.size() == waiters.size() && number(status, "queued_total") == 6.0 && number(status, "queued") == 0.0 &&
            a.peak == 1 && b.peak == 1, "every waiter was admitted once, inside the cap");
}

// The KV credit per token comes from the workers' status only when the deployment opts in
// (--kv-bytes-per-token worker); a number stays the explicit override; by default nothing is reserved.
void worker_published_kv() {
    FakeReplica a("A"), b("B");
    a.kv_per_token = b.kv_per_token = 100;
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    {
        // Default: a published layout is reported per replica and reserves nothing, however little KV is free.
        a.kv_free = 0;
        b.kv_free = 0;
        ReplicaProxy incumbent(config);
        incumbent.refresh();
        require(incumbent.states()[0].kv_bytes_per_token == 100, "status carries the published layout by default too");
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { incumbent.handle(q, r); });
        const auto status = router_status(front.port);
        require(status.find("kv_bytes_per_token") == nullptr && status.find("kv_bytes_per_token_source") == nullptr,
                "a published value is not adopted without the opt-in");
        std::string body;
        const auto r = http_fetch(to(front.port, "POST", "/v1/completions",
            "{\"prompt\":\"" + std::string(2000, 'k') + "\",\"max_tokens\":4000000000,\"stream\":true}"), body);
        require(r.ok && r.head.status == 200, "no KV reservation by default: a large max_tokens is still placed");
    }
    a.kv_free = 10'000;       // room for 100 tokens
    b.kv_free = 10'000'000;
    config.kv_from_workers = true;
    ReplicaProxy proxy(config);
    proxy.refresh();
    require(proxy.states()[0].kv_bytes_per_token == 100, "status carries the published layout");
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    auto status = router_status(front.port);
    require(number(status, "kv_bytes_per_token") == 100.0 &&
            status.find("kv_bytes_per_token_source")->as_string() == "worker", "router adopts the workers' value");
    const std::string prompt = "{\"prompt\":\"" + std::string(2000, 'k') + "\",\"max_tokens\":64,\"stream\":true}";
    std::string body;
    for (int i = 0; i < 3; ++i) {
        const auto r = http_fetch(to(front.port, "POST", "/v1/completions", prompt), body);
        require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "1",
            "a request that needs more KV than a worker has free never lands on it");
    }
    b.kv_free = 0;
    proxy.refresh();
    const auto none = http_fetch(to(front.port, "POST", "/v1/completions", prompt), body);
    require(none.head.status == 503 && body.find("KV capacity") != std::string::npos, "no worker has the KV: 503");

    config.kv_bytes_per_token = 1;
    ReplicaProxy pinned(config);
    pinned.refresh();
    status = pinned.status();
    require(number(status, "kv_bytes_per_token") == 1.0 &&
            status.find("kv_bytes_per_token_source")->as_string() == "config", "the explicit value wins");

    // End to end with the worker's own status writer: two workers with a KV pool of 1000 positions in 352500 bytes
    // (353 bytes per position, rounded up). The request below is about 560 estimated tokens, about 198 KB of KV.
    FakeReplica c("C"), d("D");
    c.pool_bytes = d.pool_bytes = 352500;
    c.pool_positions = d.pool_positions = 1000;
    c.worker_id = "worker-c";
    d.worker_id = "worker-d";
    c.kv_free = 100000;      // too little
    d.kv_free = 352500;
    ReplicaProxyConfig pooled;
    pooled.replicas = {{"127.0.0.1", c.served.port}, {"127.0.0.1", d.served.port}};
    pooled.kv_from_workers = true;
    ReplicaProxy pool_proxy(pooled);
    pool_proxy.refresh();
    require(pool_proxy.states()[0].healthy && pool_proxy.states()[0].kv_bytes_per_token == 353 &&
            pool_proxy.states()[0].kv_bytes_total == 352500 && pool_proxy.states()[0].capacity.kv_bytes_free == 100000U,
        "the router reads the layout the worker's status writer published");
    Served pool_front([&](const HttpRequest& q, HttpResponseWriter& r) { pool_proxy.handle(q, r); });
    status = router_status(pool_front.port);
    require(number(status, "kv_bytes_per_token") == 353.0 &&
            status.find("kv_bytes_per_token_source")->as_string() == "worker", "and adopts it as the KV credit per token");
    for (int i = 0; i < 2; ++i) {
        const auto r = http_fetch(to(pool_front.port, "POST", "/v1/completions", prompt), body);
        require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "1",
            "the published credit keeps the request off the worker whose pool is too full");
    }
    d.kv_free = 50000;
    pool_proxy.refresh();
    const auto full = http_fetch(to(pool_front.port, "POST", "/v1/completions", prompt), body);
    require(full.head.status == 503 && body.find("KV capacity") != std::string::npos, "both pools too full: 503");

    // A worker clamps oversized output budgets. Do the same for its credit, both with published context and
    // with only a KV pool. Repeat after changing context while a request is live to catch leaked reservations.
    d.kv_free = 0;
    c.kv_free = 200000;
    c.context_tokens = 500;
    pool_proxy.refresh();
    require(pool_proxy.states()[0].context_tokens == 500U, "proxy reads context from the model list");
    const std::string huge = R"({"prompt":"hi","max_tokens":65536,"stream":true})";
    c.hold = true;
    auto running = std::async(std::launch::async, [&] {
        std::string answer;
        return http_fetch(to(pool_front.port, "POST", "/v1/completions", huge), answer);
    });
    const bool active = eventually([&] { return c.active == 1; });
    c.context_tokens = 400;
    pool_proxy.refresh();
    const auto blocked = http_fetch(to(pool_front.port, "POST", "/v1/completions", huge), body);
    c.hold = false;
    const auto completed = running.get();
    require(active && blocked.head.status == 503 && completed.ok && completed.head.status == 200,
            "context-clamped credit still reserves KV against concurrent requests");
    const auto again = http_fetch(to(pool_front.port, "POST", "/v1/completions", huge), body);
    require(again.ok && again.head.status == 200, "completion releases the original credit after context changes");
    c.context_tokens = 0;
    c.kv_free = 352500;
    pool_proxy.refresh();
    const auto fallback = http_fetch(to(pool_front.port, "POST", "/v1/completions", huge), body);
    require(fallback.ok && fallback.head.status == 200, "pool-derived ceiling admits a worker-clamped output budget");

    const std::string image = R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,)"
        + std::string(2U << 20U, 'A') + R"("}}]}],"max_tokens":64})";
    // One image is priced at kRouteMediaTokenEstimate rows (about 860 rows with the text and the output budget): below
    // the free credit here, while the encoded bytes would clamp to the whole pool (998 rows) and be refused.
    c.kv_free = 320000;
    pool_proxy.refresh();
    const auto media = http_fetch(to(pool_front.port, "POST", "/v1/chat/completions", image), body);
    require(media.ok && media.head.status == 200, "inline image bytes do not exhaust the text KV credit");
}

// The `--preset optimal` KV form: the published credit is adopted only while every healthy worker publishes a layout
// and its free KV, so a worker that publishes neither is never excluded by a credit it cannot be checked against.
void preset_published_kv() {
    FakeReplica a("A"), b("B");
    a.kv_per_token = 100;
    a.kv_free = 10'000;            // room for 100 tokens: too little for the request below
    b.kv_per_token = 0;            // publishes no layout
    b.kv_free = -1;                // and no free KV
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.kv_from_workers = true;
    config.kv_require_every_worker = true;
    config.policy_preset = "optimal";
    ReplicaProxy proxy(config);
    proxy.refresh();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    auto status = router_status(front.port);
    require(status.find("kv_bytes_per_token") == nullptr &&
            status.find("kv_reservation")->as_string() == "worker-if-every-worker-publishes" &&
            status.find("policy_preset")->as_string() == "optimal",
        "one worker without a published layout: no credit is adopted");
    const std::string prompt = "{\"prompt\":\"" + std::string(2000, 'k') + "\",\"max_tokens\":64,\"stream\":true}";
    std::string body;
    for (int i = 0; i < 2; ++i) {
        const auto r = http_fetch(to(front.port, "POST", "/v1/completions", prompt), body);
        require(r.ok && r.head.status == 200, "without an adopted credit every worker stays placeable");
    }
    // Every worker publishes: the credit is adopted and the request avoids the worker without room.
    b.kv_per_token = 100;
    b.kv_free = 10'000'000;
    proxy.refresh();
    status = router_status(front.port);
    require(number(status, "kv_bytes_per_token") == 100.0 &&
            status.find("kv_bytes_per_token_source")->as_string() == "worker", "every worker publishes: adopted");
    for (int i = 0; i < 3; ++i) {
        const auto r = http_fetch(to(front.port, "POST", "/v1/completions", prompt), body);
        require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "1",
            "the adopted credit keeps the request off the worker without room");
    }
}

// A session can exist on more than one worker (it moved while its holder was away). Its delete reaches every
// healthy replica; a session command binds a session only where it succeeded; a command for a session a worker does
// not hold binds nothing.
void session_delete_fanout() {
    FakeReplica a("A"), b("B");
    a.track_sessions = b.track_sessions = true;
    a.worker_id = "worker-a";
    b.worker_id = "worker-b";
    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    ReplicaProxy proxy(config);
    proxy.admit_distinct_workers();   // dispatch-time admission is on: every forwarded request is verified
    proxy.refresh();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    std::string body;
    const std::string plain = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    const auto generate = [&](const char* session) {
        auto q = to(front.port, "POST", "/v1/chat/completions", plain);
        q.headers = {{"X-Session-Id", session}};
        const auto r = http_fetch(q, body);
        require(r.ok && r.head.status == 200, "session generation");
        return r.head.header("x-strix-replica");
    };
    const auto direct = [&](FakeReplica& worker, std::string method, const std::string& target) {
        std::string answer;
        const auto r = http_fetch(to(worker.served.port, std::move(method), target), answer);
        require(r.ok, "direct worker request");
        return r.head.status;
    };

    // The session starts on B, then moves to A while B is away. B comes back still holding its copy.
    a.busy = 2; b.busy = 0;
    proxy.refresh();
    require(generate("conv-9") == "1" && b.holds("conv-9") && !a.holds("conv-9"), "the session starts on replica 1");
    b.draining = true;
    proxy.refresh();
    require(generate("conv-9") == "0" && a.holds("conv-9"), "its holder is away: the session moves to replica 0");
    b.draining = false;
    a.busy = 0;
    proxy.refresh();
    require(a.holds("conv-9") && b.holds("conv-9") && proxy.states()[0].healthy && proxy.states()[1].healthy,
        "after the move the session exists on both workers");

    auto r = http_fetch(to(front.port, "DELETE", "/v1/sessions/conv-9"), body);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-fanout") == "2" &&
            r.head.header("x-strix-replica") == "0" && body.find("\"replica\":\"A\"") != std::string::npos,
        "the delete is answered by the holder and reached both replicas");
    require(!a.holds("conv-9") && !b.holds("conv-9") && a.session_deletes == 1 && b.session_deletes == 1,
        "the session is gone from every healthy replica, not only from the one the router chose");
    require(direct(a, "POST", "/v1/sessions/conv-9/resume") == 404 && direct(b, "POST", "/v1/sessions/conv-9/resume") == 404,
        "each replica, asked directly, no longer knows the session");
    require(proxy.states()[0].healthy && proxy.states()[1].healthy, "a verified fan-out quarantines nobody");
    r = http_fetch(to(front.port, "DELETE", "/v1/sessions/conv-9"), body);
    require(r.ok && r.head.status == 404 && r.head.header("x-strix-fanout") == "2",
        "a delete of a session no replica holds is the workers' 404");
    auto status = router_status(front.port);
    for (const auto& row : status.find("replicas")->as_array())
        require(number(row, "by_fanout") == 2.0 && number(row, "unverified_at_dispatch") == 0.0, "fan-out is counted per replica");
    // The binding went with the session: its next request is placed like a new one.
    a.busy = 3; b.busy = 0;
    proxy.refresh();
    require(generate("conv-9") == "1", "a deleted session is not pinned to its former replica");

    // A session only B holds (a router that restarted knows nothing about it). A command sent to the replica that
    // does not hold it is answered 404 and binds nothing; the generation that follows is placed by load.
    {
        const std::lock_guard lock(b.sessions_mutex);
        b.sessions.insert("parked");
    }
    a.busy = 0; b.busy = 3;
    proxy.refresh();
    r = http_fetch(to(front.port, "POST", "/v1/sessions/parked/resume", "{}"), body);
    require(r.ok && r.head.status == 404 && r.head.header("x-strix-replica") == "0", "the command reached the replica without the session");
    a.busy = 3; b.busy = 0;
    proxy.refresh();
    r = http_fetch(to(front.port, "POST", "/v1/sessions/parked/resume", "{}"), body);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "1",
        "a 404 from a control request left no binding behind: the command is placed again, by load");
    // The command that succeeded bound the session: its generation returns to B whatever the load.
    a.busy = 0; b.busy = 3;
    proxy.refresh();
    require(generate("parked") == "1", "a session command that succeeded binds the session to its replica");

    // One replica away: the delete reaches the healthy one and says how many answered.
    require(generate("solo") == "0", "a new session on the idle replica");
    b.draining = true;
    proxy.refresh();
    r = http_fetch(to(front.port, "DELETE", "/v1/sessions/solo"), body);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-fanout") == "1" && !a.holds("solo"),
        "with one healthy replica the delete goes to that one");
    a.draining = true;
    proxy.refresh();
    r = http_fetch(to(front.port, "DELETE", "/v1/sessions/solo"), body);
    require(r.ok && r.head.status == 503, "no healthy replica: the delete is refused, not dropped");
}

void run() {
    FakeReplica a("A"), b("B");
    client_basics(a);

    ReplicaProxyConfig config;
    config.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
    config.block_bytes = 64;
    config.connect_timeout_ms = 1500;
    ReplicaProxy proxy(config);
    require(proxy.states()[0].healthy == false, "replicas are unhealthy until the first status read");
    proxy.refresh();
    require(proxy.states()[0].healthy && proxy.states()[1].healthy, "both replicas healthy");
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });
    std::string body;

    // Router-owned routes.
    auto r = http_fetch(to(front.port, "GET", "/health"), body);
    require(r.ok && r.head.status == 200 && body.find("\"replicas_healthy\":2") != std::string::npos, "router health");

    // Non-stream request: same status, type, body and headers as the replica sends; credentials pass through.
    const std::string plain = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    auto q = to(front.port, "POST", "/v1/chat/completions", plain);
    q.headers = {{"Content-Type", "application/json"}, {"Authorization", "Bearer k"}};
    r = http_fetch(q, body);
    require(r.ok && r.head.status == 200 && body == "{\"replica\":\"A\",\"echo\":" + std::to_string(plain.size()) + "}", "plain body passes through");
    require(r.head.header("content-type") == "application/json" && r.head.header("x-request-id") == "req-A"
        && r.head.header("x-strix-replica") == "0" && r.head.header("content-length") == std::to_string(body.size()),
        "plain headers pass through");
    require(a.last_auth == "Bearer k" && a.generations == 1 && b.generations == 0, "request reached exactly one replica");

    // SSE: events arrive one by one, bytes unchanged.
    const std::string stream = "{\"model\":\"m\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    std::string events;
    std::vector<std::size_t> pieces;
    HttpClientSink sink;
    std::string seen_type;
    sink.on_head = [&](const HttpClientHead& head) { seen_type = head.header("content-type"); return true; };
    sink.on_data = [&](std::string_view data) {
        events.append(data);
        pieces.push_back(data.size());
        if (events == kEventA) { a.release_second = true; b.release_second = true; }
        return true;
    };
    r = http_exchange(to(front.port, "POST", "/v1/chat/completions", stream), sink);
    require(r.ok && r.head.status == 200 && seen_type == "text/event-stream", "SSE head");
    require(events == kEventA + kEventB + kDone, "SSE bytes unchanged");
    require(pieces.size() >= 2 && pieces.front() == kEventA.size(), "first SSE event was delivered before the second was produced");
    require(a.generations + b.generations == 2, "one generation per request");

    // Cancel: the client leaves mid-stream, the replica sees its own client go away.
    int taken = 0;
    HttpClientSink leaving;
    leaving.on_data = [&](std::string_view) { return ++taken < 3; };
    r = http_exchange(to(front.port, "POST", "/endless", "{}"), leaving);
    require(r.cancelled && !r.ok, "client aborted the stream");
    require(wait_until(a.saw_client_gone) || wait_until(b.saw_client_gone, 1ms), "cancel reached the replica");

    // No duplicate after a failure once the request was sent: a cut stream and a 500 are both final.
    int before_a = a.generations, before_b = b.generations;
    events.clear();
    HttpClientSink collect;
    collect.on_data = [&](std::string_view data) { events.append(data); return true; };
    r = http_exchange(to(front.port, "POST", "/cut", "{}"), collect);
    require(!r.ok && r.head.status == 200 && events == kEventA, "cut stream delivers what the replica sent and nothing else");
    require((a.generations - before_a) + (b.generations - before_b) == 1, "cut stream is not replayed on the other replica");
    before_a = a.generations; before_b = b.generations;
    r = http_fetch(to(front.port, "POST", "/fail", "{}"), body);
    require(r.ok && r.head.status == 500 && (body == "{\"error\":\"A\"}" || body == "{\"error\":\"B\"}"), "replica error passes through");
    require((a.generations - before_a) + (b.generations - before_b) == 1, "a failed request is not retried");

    // Session stickiness through the front end: the same session returns to its replica whatever the load.
    b.busy = 0; a.busy = 2;
    proxy.refresh();
    q = to(front.port, "POST", "/v1/chat/completions", plain);
    q.headers = {{"X-Session-Id", "conv-7"}};
    r = http_fetch(q, body);
    require(r.ok && r.head.header("x-strix-replica") == "1", "new session placed on the less busy replica");
    a.busy = 0; b.busy = 3;
    proxy.refresh();
    r = http_fetch(q, body);
    require(r.ok && r.head.header("x-strix-replica") == "1", "session stays on its replica");
    r = http_fetch(to(front.port, "GET", "/v1/models"), body);
    require(r.ok && body == "{\"data\":[\"A\"]}", "unkeyed request goes to the less busy replica");

    // Draining replica takes nothing new.
    b.busy = 0; a.busy = 0; a.draining = true;
    proxy.refresh();
    require(!proxy.states()[0].healthy && proxy.states()[1].healthy, "draining replica is skipped");
    r = http_fetch(to(front.port, "GET", "/v1/models"), body);
    require(r.ok && body == "{\"data\":[\"B\"]}", "request avoids the draining replica");
    a.draining = false;
    proxy.refresh();

    // Replica gone between two status reads: nothing was sent to it, so the request moves to the other one.
    b.busy = 3;
    proxy.refresh();
    before_b = b.generations;
    a.served.stop();
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", plain), body);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "1", "refused connection moves to the other replica");
    require(b.generations - before_b == 1, "moved request ran once");
    require(!proxy.states()[0].healthy, "refusing replica is marked unhealthy at once");
    r = http_fetch(to(front.port, "GET", "/router/status"), body);
    require(r.ok && body.find("\"retried_before_send\":1") != std::string::npos, "router status counts the move");

    // No replica left: 503, nothing invented.
    b.served.stop();
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", plain), body);
    require(r.ok && r.head.status == 503 && body.find("no healthy replica") != std::string::npos, "no replica: 503");
    proxy.refresh();
    r = http_fetch(to(front.port, "GET", "/health"), body);
    require(r.ok && r.head.status == 503, "router health reports no replica");

    require(parse_replica_endpoint("http://node-b:8080/") && parse_replica_endpoint("http://node-b:8080/")->port == 8080
        && parse_replica_endpoint("10.0.0.2:9000")->host == "10.0.0.2", "endpoint parsing");
    require(!parse_replica_endpoint("node-b") && !parse_replica_endpoint("node-b:0") && !parse_replica_endpoint("node-b:99999")
        && !parse_replica_endpoint(":80") && !parse_replica_endpoint("http://a/b:80"), "malformed endpoints rejected");
    require_distinct_replicas({{"127.0.0.1", 18196}, {"127.0.0.1", 18197}, {"127.0.0.2", 18196}});
    for (const auto& [first, second] : {
            std::pair{"127.0.0.1:18196", "http://127.0.0.1:18196/"},
            std::pair{"http://[::1]:18196", "http://[0:0:0:0:0:0:0:1]:18196"},
            std::pair{"[::1]:18196", "http://[0000:0::0001]:18196/"},
            std::pair{"[2001:DB8::A]:18196", "[2001:db8:0:0:0:0:0:a]:18196"},
            std::pair{"127.0.0.1:18196", "http://[::ffff:127.0.0.1]:18196"},
            std::pair{"http://[::ffff:7f00:1]:18196", "127.0.0.1:18196"}})
        rejects_alias(first, second);
#ifndef _WIN32
    rejects_alias("127.0.0.1:18196", "127.1:18196");
    rejects_alias("10.0.0.2:18196", "0x0a.0.0.02:18196");
#endif
}

} // namespace

namespace {
// N=3 ReplicaProxy prefix-cache eviction epoch sync test:
// After LRU eviction on worker 0 publishes an advanced eviction_epoch + evicted block chains/digests
// in /api/status, ReplicaProxy automatically invokes ReplicaRouter::forget_prefix for worker 0 so
// the router stops forcing false prefix stickiness to worker 0.
void prefix_eviction_epoch_sync_n3() {
    FakeReplica w0("W0"), w1("W1"), w2("W2");
    w0.worker_id = "worker-0"; w1.worker_id = "worker-1"; w2.worker_id = "worker-2";
    w0.execution = "pack|fast|n3|0"; w1.execution = "pack|fast|n3|0"; w2.execution = "pack|fast|n3|0";
    w0.publish_prefix_cache = w1.publish_prefix_cache = w2.publish_prefix_cache = true;

    ReplicaProxyConfig cfg;
    cfg.replicas = {{"127.0.0.1", w0.served.port}, {"127.0.0.1", w1.served.port}, {"127.0.0.1", w2.served.port}};
    cfg.block_bytes = 64;
    cfg.affinity_entries = 256;
    cfg.work = WorkPolicy::count;
    cfg.idle_peer_guard = false;
    ReplicaProxy proxy(cfg);
    proxy.admit_distinct_workers();
    Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

    const std::string body_a = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"" +
                               std::string(320, 'A') + "\"}]}";
    const std::string body_b = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"" +
                               std::string(320, 'B') + "\"}]}";

    // Seed both prompt A and prompt B on worker 0 by making workers 1 & 2 look busy during warmup.
    w0.busy = 0; w1.busy = 3; w2.busy = 3;
    proxy.refresh();
    std::string reply;
    auto r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_a), reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0", "warmup prompt A placed on worker 0");
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_b), reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0", "warmup prompt B placed on worker 0");

    // Also bind a named session on worker 0 to prove eviction sync preserves sessions.
    auto sq = to(front.port, "POST", "/v1/chat/completions", "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    sq.headers = {{"X-Session-Id", "sticky-sess-0"}};
    r = http_fetch(sq, reply);
    require(r.ok && r.head.header("x-strix-replica") == "0", "named session pinned on worker 0");

    // Now make worker 0 slightly busier (+1 slot) than idle workers 1 & 2.
    // Before eviction, prefix stickiness MUST hold both prompt A and prompt B on worker 0.
    w0.busy = 1; w1.busy = 0; w2.busy = 0;
    proxy.refresh();
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_a), reply);
    require(r.ok && r.head.header("x-strix-replica") == "0", "before eviction, prompt A sticks to worker 0");
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_b), reply);
    require(r.ok && r.head.header("x-strix-replica") == "0", "before eviction, prompt B sticks to worker 0");

    // Compute exact block chain hashes for prompt A (matching ReplicaRouter's block_bytes=64).
    RouteKeyStorage key_storage;
    const auto route_a = route_request_from_http("/v1/chat/completions", {}, body_a, key_storage);
    ReplicaRouter hasher(3, ReplicaRouterOptions{.affinity_entries = 256, .block_bytes = 64});
    const auto chains_a = hasher.prefix_chain_hashes(route_a.prompt_bytes);
    require(chains_a.size() >= 4U, "prompt A spans multiple routing blocks");

    // Simulate LRU eviction of prompt A on worker 0: advance eviction_epoch 0 -> 1 with prompt A's block chains.
    {
        const std::lock_guard lock(w0.prefix_cache_mutex);
        w0.prefix_eviction_epoch = 1;
        w0.evicted_chains = chains_a;
    }
    proxy.refresh();

    const auto st1 = proxy.status();
    const auto& row0 = st1.find("replicas")->as_array()[0];
    require(row0.find("prefix_eviction_epoch")->as_int() == 1 &&
            row0.find("prefix_evictions_synced")->as_int() == 1,
            "proxy status records synced prefix eviction epoch on worker 0");

    // Prompt A must NO LONGER stick to busy worker 0 — it rebalances to idle worker 1 or 2!
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_a), reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") != "0",
            "after worker 0 LRU eviction, prompt A stops forcing false stickiness to worker 0");

    // Unrelated hot prompt B on worker 0 MUST remain sticky to worker 0.
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_b), reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0",
            "targeted eviction of prompt A leaves prompt B sticky on worker 0");

    // Polling again at the same epoch (1) must be a no-op (does not increment synced counter or drop new caches).
    proxy.refresh();
    require(proxy.status().find("replicas")->as_array()[0].find("prefix_evictions_synced")->as_int() == 1,
            "unchanged eviction_epoch does not re-apply eviction");

    // Now simulate epoch advance 1 -> 2 with full_invalidation (empty digests / bulk eviction):
    // worker 0 drops prompt B stickiness too, while keeping named session pinned on worker 0.
    {
        const std::lock_guard lock(w0.prefix_cache_mutex);
        w0.prefix_eviction_epoch = 2;
        w0.evicted_chains.clear();
        w0.prefix_full_invalidation = true;
    }
    proxy.refresh();
    require(proxy.status().find("replicas")->as_array()[0].find("prefix_evictions_synced")->as_int() == 2,
            "second eviction epoch advance synced");
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_b), reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") != "0",
            "full invalidation drops prompt B stickiness on worker 0");
    // Named session must still route to worker 0 despite prefix eviction.
    w0.busy = 2; w1.busy = 0; w2.busy = 0;
    proxy.refresh();
    r = http_fetch(sq, reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0",
            "prefix eviction sync preserves active named session binding on worker 0");

    // Epoch jump > 1 (missed intermediate eviction epoch): treat as full_invalidation so no
    // intermediate evicted prefix stays falsely sticky even when full_invalidation is false and
    // evicted_chains only names an unrelated prompt.
    const std::string body_c = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"" +
                               std::string(320, 'C') + "\"}]}";
    w0.busy = 0; w1.busy = 3; w2.busy = 3;
    proxy.refresh();
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_c), reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0", "warmup prompt C placed on worker 0");
    w0.busy = 1; w1.busy = 0; w2.busy = 0;
    proxy.refresh();
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_c), reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0", "before epoch jump, prompt C sticks to worker 0");
    {
        const std::lock_guard lock(w0.prefix_cache_mutex);
        w0.prefix_eviction_epoch = 4; // jump 2 -> 4 (missed epoch 3)
        w0.prefix_full_invalidation = false;
        w0.evicted_chains = chains_a; // unrelated to prompt C
    }
    proxy.refresh();
    require(proxy.status().find("replicas")->as_array()[0].find("prefix_evictions_synced")->as_int() == 3,
            "epoch jump > 1 synced");
    r = http_fetch(to(front.port, "POST", "/v1/chat/completions", body_c), reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") != "0",
            "epoch jump > 1 triggers full invalidation and drops prompt C stickiness on worker 0");
    r = http_fetch(sq, reply);
    require(r.ok && r.head.status == 200 && r.head.header("x-strix-replica") == "0",
            "epoch jump > 1 full invalidation preserves active named session binding on worker 0");

    // Verify ApiService /api/status serialization via ApiConfig::prefix_cache_provider round-trips
    // cleanly through replica_state_from_status (both unset = omitted, and set = exact 64-bit chains + digests).
    {
        GenerationQueue api_q(4);
        ApiConfig base_cfg;
        base_cfg.model_id = "pc-api-test";
        base_cfg.http_slots = 4;
        ApiService base_api(base_cfg, std::shared_ptr<const BpeTokenizer>{}, api_q, 1024, false);
        base_api.set_state("ready");
        struct CaptureWriter final : HttpResponseWriter {
            int status = 0;
            std::string body;
            void send(int s, std::string_view, std::string_view b, const std::vector<std::pair<std::string, std::string>>& = {}) override {
                status = s; body.assign(b);
            }
            bool begin_stream(int s, std::string_view, const std::vector<std::pair<std::string, std::string>>& = {}) override { status = s; return true; }
            bool write(std::string_view chunk) override { body.append(chunk); return true; }
            void end_stream() override {}
            bool client_gone() const override { return false; }
        };
        HttpRequest req;
        req.method = "GET";
        req.path = "/api/status";
        CaptureWriter w_unset;
        base_api.handle(req, w_unset);
        require(w_unset.status == 200 && parse_json(w_unset.body).find("prefix_cache") == nullptr,
                "ApiService omits prefix_cache when prefix_cache_provider is unset");

        ApiConfig pc_cfg = base_cfg;
        pc_cfg.prefix_cache_provider = [&]() -> std::optional<PrefixCacheEvictionStatus> {
            PrefixCacheEvictionStatus s;
            s.eviction_epoch = 9;
            s.evicted_chains = chains_a;
            s.evicted_digests = {"0123456789abcdef"};
            return s;
        };
        ApiService pc_api(pc_cfg, std::shared_ptr<const BpeTokenizer>{}, api_q, 1024, false);
        pc_api.set_state("ready");
        CaptureWriter w_set;
        pc_api.handle(req, w_set);
        require(w_set.status == 200, "ApiService /api/status with prefix_cache_provider returns 200");
        const auto parsed = replica_state_from_status(w_set.body);
        require(parsed && parsed->healthy && parsed->prefix_eviction_epoch == 9U && !parsed->prefix_full_invalidation,
                "replica_state_from_status parses ApiService prefix_cache epoch");
        require(parsed->evicted_prefix_chains.size() == chains_a.size() + 1U &&
                parsed->evicted_prefix_chains.front() == chains_a.front() &&
                parsed->evicted_prefix_chains.back() == 0x0123456789ABCDEFULL,
                "replica_state_from_status preserves exact 64-bit chains and hex digests from ApiService");
        api_q.shutdown();
    }
}
void skeleton_cluster_fanout_http() {
    struct ByteTok final : ApiTokenizer {
        std::vector<std::uint32_t> encode(std::string_view s, bool) const override { return {s.begin(), s.end()}; }
        std::string decode(std::span<const std::uint32_t> ids, bool) const override { return {ids.begin(), ids.end()}; }
        std::string token_bytes(std::uint32_t id) const override { return {static_cast<char>(id)}; }
        std::size_t vocab_size() const override { return 256; }
        std::uint32_t find(std::string_view) const override { return UINT32_MAX; }
    } tokenizer;

    auto branch_index_from_body = [&](std::string_view body_str) -> int {
        const Json body = parse_json(body_str);
        const auto* strix = body.find("strix");
        require(strix && strix->is_object() && strix->find("skeleton") &&
                strix->find("skeleton")->as_string() == "off",
                "remote branch request must disable recursive skeleton planning");
        const auto* prompt = body.find("prompt");
        require(prompt && prompt->is_array() && !prompt->as_array().empty(),
                "remote branch request must send token-ID prompt array");
        std::vector<std::uint32_t> ids;
        for (const auto& v : prompt->as_array()) ids.push_back(static_cast<std::uint32_t>(v.as_int()));
        const std::string text = tokenizer.decode(ids, false);
        if (text.find("section 1 (Alpha)") != std::string::npos) return 0;
        if (text.find("section 2 (Beta)") != std::string::npos) return 1;
        if (text.find("section 3 (Gamma)") != std::string::npos) return 2;
        if (text.find("section 4 (Delta)") != std::string::npos) return 3;
        return -1;
    };

    std::atomic<int> worker_hits[2]{{0}, {0}};
    std::atomic<int> arrived{0};
    std::atomic<bool> release_workers{false};
    std::atomic<bool> slow_cancel_mode{false};
    std::atomic<bool> sse_error_mode{false};
    std::atomic<bool> refuse_w0_identity{false};
    std::atomic<int> cancel_observed{0};

    auto make_worker = [&](int id) {
        return [&, id](const HttpRequest& req, HttpResponseWriter& res) {
            if (req.path == "/api/status") {
                res.send(200, "application/json",
                    "{\"state\":\"ready\",\"worker_instance_id\":\"sot-dp2-" + std::to_string(id) + "\","
                    "\"capacity\":{\"slots_total\":4,\"slots_busy\":0,\"queue_depth\":0}}");
                return;
            }
            if (req.path == "/v1/completions") {
                if (id == 0 && refuse_w0_identity.load()) {
                    send_dispatch_refusal(res, "worker_instance_id differs");
                    return;
                }
                const int b = branch_index_from_body(req.body);
                require(b >= 0 && b < 4, "recognized section branch prompt");
                worker_hits[id].fetch_add(1);
                arrived.fetch_add(1);
                res.begin_stream(200, "text/event-stream",
                    {{std::string(kAdmittedWorkerHeader), "sot-dp2-" + std::to_string(id)}});
                if (sse_error_mode.load()) {
                    res.write("data: {\"error\":{\"message\":\"boom\"}}\n\n");
                    res.write("data: [DONE]\n\n");
                    res.end_stream();
                    return;
                }
                if (slow_cancel_mode.load()) {
                    const auto deadline = std::chrono::steady_clock::now() + 5s;
                    while (!res.client_gone() && std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::sleep_for(10ms);
                    }
                    if (res.client_gone()) cancel_observed.fetch_add(1);
                    return;
                }
                const auto deadline = std::chrono::steady_clock::now() + 5s;
                while (!release_workers.load() && std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(5ms);
                }
                // Make worker 1 respond faster than worker 0 to exercise out-of-order reassembly.
                if (id == 0) std::this_thread::sleep_for(30ms);
                const std::string tag = "[W" + std::to_string(id) + ":B" + std::to_string(b) + "]";
                res.write("data: {\"choices\":[{\"index\":0,\"text\":\"" + tag + "\",\"finish_reason\":null}]}\n\n");
                res.write("data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n");
                res.write("data: [DONE]\n\n");
                res.end_stream();
                return;
            }
            res.send(404, "application/json", "{}");
        };
    };

    Served w0(make_worker(0)), w1(make_worker(1));
    ReplicaProxyConfig cfg;
    cfg.replicas = {{"127.0.0.1", w0.port}, {"127.0.0.1", w1.port}};
    cfg.slot_cap = true;
    ReplicaProxy proxy(cfg);
    proxy.admit_distinct_workers();
    require(proxy.healthy_slots() == 8U, "healthy_slots must sum both DP2 workers");

    // 1. 4-branch DP2 HTTP fan-out -> 2 branches per worker, exact ordered reassembly.
    {
        GenerationQueue local_queue;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 4 topics.", false);
        request.max_tokens = 1200;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{local_queue, tokenizer, 8192, 4, ""};
        runner.branch_dispatch = proxy.make_skeleton_branch_dispatch(tokenizer, &local_queue);

        std::jthread orchestrator([&] { runner.run(request, parent, "http-dp2"); });
        auto plan = local_queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("1. Alpha\n2. Beta\n3. Gamma\n4. Delta\n", false));
        local_queue.finish(plan, {});

        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (arrived.load() < 4 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(5ms);
        }
        require(arrived.load() == 4, "all 4 branches must reach DP2 HTTP workers concurrently");
        require(worker_hits[0].load() == 2 && worker_hits[1].load() == 2,
                "DP2 HTTP fan-out must place 2 branches on worker 0 and 2 on worker 1");
        release_workers.store(true);

        std::vector<std::uint32_t> out;
        bool done = false;
        const auto done_deadline = std::chrono::steady_clock::now() + 30s;
        while (!done) {
            auto ids = parent.wait(50ms, done);
            out.insert(out.end(), ids.begin(), ids.end());
            if (!done && std::chrono::steady_clock::now() >= done_deadline) {
                parent.cancel();
                orchestrator.join();
                require(false, "HTTP DP2 fan-out timed out waiting for completion");
            }
        }
        orchestrator.join();
        require(parent.error().empty(), "HTTP DP2 fan-out must succeed without error");
        const std::string assembled = tokenizer.decode(out, false);
        const auto p0 = assembled.find(":B0]");
        const auto p1 = assembled.find(":B1]");
        const auto p2 = assembled.find(":B2]");
        const auto p3 = assembled.find(":B3]");
        require(p0 != std::string::npos && p1 != std::string::npos && p2 != std::string::npos &&
                p3 != std::string::npos && p0 < p1 && p1 < p2 && p2 < p3,
                "HTTP DP2 branches must be reassembled in exact branch order B0 < B1 < B2 < B3");
        const auto st = proxy.status();
        const auto& reps = st.find("replicas")->as_array();
        require(reps[0].find("inflight")->as_int() == 0 && reps[1].find("inflight")->as_int() == 0,
                "proxy must release all inflight branch slots after HTTP fan-out");
    }

    // 2. Cancellation propagation closes all 4 in-flight HTTP streams cleanly.
    {
        worker_hits[0].store(0);
        worker_hits[1].store(0);
        arrived.store(0);
        cancel_observed.store(0);
        slow_cancel_mode.store(true);

        GenerationQueue local_queue;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 4 slow topics.", false);
        request.max_tokens = 1200;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{local_queue, tokenizer, 8192, 4, ""};
        runner.branch_dispatch = proxy.make_skeleton_branch_dispatch(tokenizer, &local_queue);

        std::jthread orchestrator([&] { runner.run(request, parent, "http-dp2-cancel"); });
        auto plan = local_queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("1. Alpha\n2. Beta\n3. Gamma\n4. Delta\n", false));
        local_queue.finish(plan, {});

        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (arrived.load() < 4 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(5ms);
        }
        require(arrived.load() == 4, "all 4 slow branches must be in flight before cancel");
        parent.cancel();

        bool done = false;
        while (!done) (void)parent.wait(50ms, done, false);
        orchestrator.join();
        require(parent.stats().finish == "cancelled", "cancelled HTTP DP2 fan-out must report cancelled");
        const auto cancel_deadline = std::chrono::steady_clock::now() + 5s;
        while (cancel_observed.load() < 4 && std::chrono::steady_clock::now() < cancel_deadline) {
            std::this_thread::sleep_for(10ms);
        }
        require(cancel_observed.load() == 4, "socket close must propagate cancellation to all 4 remote workers");
        const auto st = proxy.status();
        const auto& reps = st.find("replicas")->as_array();
        require(reps[0].find("inflight")->as_int() == 0 && reps[1].find("inflight")->as_int() == 0,
                "proxy must release all inflight branch slots after cancel");
    }

    // 3. P1 #1: In-band HTTP 200 SSE {"error":{"message":"boom"}} finishes branch with real error
    //    (NOT "stop") and increments counters_[replica].failed.
    {
        slow_cancel_mode.store(false);
        release_workers.store(true);
        sse_error_mode.store(true);
        const auto before_st = proxy.status();
        const auto& before_reps = before_st.find("replicas")->as_array();
        const auto failed_before = before_reps[0].find("failed")->as_int() + before_reps[1].find("failed")->as_int();

        auto dispatch = proxy.make_skeleton_branch_dispatch(tokenizer);
        GenerationJob job;
        job.prompt = tokenizer.encode("section 1 (Alpha)", false);
        job.max_tokens = 128;
        auto ticket = dispatch(0, std::move(job));
        require(ticket != nullptr, "branch dispatch must return live ticket for SSE error test");
        bool done = false;
        while (!done) (void)ticket->wait(50ms, done);
        require(!ticket->error().empty() && ticket->error().find("boom") != std::string::npos,
                "in-band HTTP 200 SSE error frame must finish branch with real error message");
        require(ticket->stats().finish != "stop",
                "in-band HTTP 200 SSE error frame must not silently report finish=stop");
        ticket.reset();

        const auto after_st = proxy.status();
        const auto& after_reps = after_st.find("replicas")->as_array();
        const auto failed_after = after_reps[0].find("failed")->as_int() + after_reps[1].find("failed")->as_int();
        require(failed_after == failed_before + 1,
                "in-band HTTP 200 SSE error frame must increment replica failed counter");
        require(after_reps[0].find("inflight")->as_int() == 0 && after_reps[1].find("inflight")->as_int() == 0,
                "proxy must release inflight branch slot after SSE error");
        sse_error_mode.store(false);
    }

    // 4. P2 #3a: Pre-emission 409 worker identity refusal quarantines the bad replica and fails over
    //    cleanly inside the branch worker thread to the healthy peer.
    {
        worker_hits[0].store(0);
        worker_hits[1].store(0);
        arrived.store(0);
        release_workers.store(true);
        refuse_w0_identity.store(true);

        GenerationQueue local_queue;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 4 topics after 409.", false);
        request.max_tokens = 1200;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{local_queue, tokenizer, 8192, 4, ""};
        runner.branch_dispatch = proxy.make_skeleton_branch_dispatch(tokenizer);

        std::jthread orchestrator([&] { runner.run(request, parent, "http-dp2-409-failover"); });
        auto plan = local_queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("1. Alpha\n2. Beta\n3. Gamma\n4. Delta\n", false));
        local_queue.finish(plan, {});

        std::vector<std::uint32_t> out;
        bool done = false;
        const auto deadline = std::chrono::steady_clock::now() + 30s;
        while (!done) {
            auto ids = parent.wait(50ms, done);
            out.insert(out.end(), ids.begin(), ids.end());
            if (!done && std::chrono::steady_clock::now() >= deadline) {
                parent.cancel();
                orchestrator.join();
                require(false, "connect-refusal failover timed out waiting for completion");
            }
        }
        orchestrator.join();
        require(parent.error().empty(), "pre-emission 409 refusal must fail over cleanly to healthy peer");
        const std::string assembled = tokenizer.decode(out, false);
        const auto p0 = assembled.find("[W1:B0]");
        const auto p1 = assembled.find("[W1:B1]");
        const auto p2 = assembled.find("[W1:B2]");
        const auto p3 = assembled.find("[W1:B3]");
        require(p0 != std::string::npos && p1 != std::string::npos && p2 != std::string::npos &&
                p3 != std::string::npos && p0 < p1 && p1 < p2 && p2 < p3,
                "409 failover must serve all 4 branches from healthy peer W1 in exact order");
        require(!proxy.states()[0].healthy && proxy.states()[1].healthy,
                "409 identity refusal must quarantine the refusing replica");
        const auto st = proxy.status();
        const auto& reps = st.find("replicas")->as_array();
        require(reps[0].find("refused_at_dispatch")->as_int() >= 1 &&
                st.find("retried_before_send")->as_int() >= 1,
                "409 refusal must record refused_at_dispatch and retried_before_send");
        require(reps[0].find("inflight")->as_int() == 0 && reps[1].find("inflight")->as_int() == 0,
                "proxy must release all inflight slots after 409 failover");
        refuse_w0_identity.store(false);
    }

    // 5. P2 #3b: Pre-emission connect refusal (dead replica) quarantines the dead replica and fails
    //    over cleanly to the healthy peer.
    {
        proxy.refresh();
        require(proxy.states()[0].healthy && proxy.states()[1].healthy,
                "both workers healthy before connect-refusal failover test");
        const auto retried_before = proxy.status().find("retried_before_send")->as_int();
        const auto w0_failed_before = proxy.status().find("replicas")->as_array()[0].find("failed")->as_int();
        w0.stop();

        worker_hits[0].store(0);
        worker_hits[1].store(0);
        arrived.store(0);
        release_workers.store(true);

        GenerationQueue local_queue;
        GenerationTicket parent;
        GenerationJob request;
        request.prompt = tokenizer.encode("Compare 4 topics after connect refusal.", false);
        request.max_tokens = 1200;
        request.stop_tokens = {0};

        SkeletonOrchestrator runner{local_queue, tokenizer, 8192, 4, ""};
        runner.branch_dispatch = proxy.make_skeleton_branch_dispatch(tokenizer);

        std::jthread orchestrator([&] { runner.run(request, parent, "http-dp2-connect-failover"); });
        auto plan = local_queue.take(true).value();
        plan.job.on_tokens(tokenizer.encode("1. Alpha\n2. Beta\n3. Gamma\n4. Delta\n", false));
        local_queue.finish(plan, {});

        std::vector<std::uint32_t> out;
        bool done = false;
        const auto deadline = std::chrono::steady_clock::now() + 30s;
        while (!done) {
            auto ids = parent.wait(50ms, done);
            out.insert(out.end(), ids.begin(), ids.end());
            if (!done && std::chrono::steady_clock::now() >= deadline) {
                parent.cancel();
                orchestrator.join();
                require(false, "connect-refusal failover timed out waiting for completion");
            }
        }
        orchestrator.join();
        require(parent.error().empty(), "pre-emission connect refusal must fail over cleanly to healthy peer");
        const std::string assembled = tokenizer.decode(out, false);
        const auto p0 = assembled.find("[W1:B0]");
        const auto p1 = assembled.find("[W1:B1]");
        const auto p2 = assembled.find("[W1:B2]");
        const auto p3 = assembled.find("[W1:B3]");
        require(p0 != std::string::npos && p1 != std::string::npos && p2 != std::string::npos &&
                p3 != std::string::npos && p0 < p1 && p1 < p2 && p2 < p3,
                "connect-refusal failover must serve all 4 branches from healthy peer W1 in exact order");
        require(!proxy.states()[0].healthy && proxy.states()[1].healthy,
                "connect refusal must quarantine dead replica W0");
        const auto st = proxy.status();
        const auto& reps = st.find("replicas")->as_array();
        require(reps[0].find("failed")->as_int() >= w0_failed_before + 1 &&
                st.find("retried_before_send")->as_int() >= retried_before + 1,
                "connect refusal must count failure and retried_before_send");
        require(reps[0].find("inflight")->as_int() == 0 && reps[1].find("inflight")->as_int() == 0,
                "proxy must release all inflight slots after connect-refusal failover");
    }

    // 6. P2 #3c: Grouped adaptive cluster branch verifies X-Strix-Admitted-Ownership == "local",
    //    failing closed and quarantining the replica if violated.
    {
        auto make_grouped = [&](unsigned rank) {
            return [rank](const HttpRequest& req, HttpResponseWriter& res) {
                const std::string id = "sot-grp-" + std::to_string(rank);
                const ClusterWorker worker{"sot-grp", rank, 4, strix::profile::Name::standard, true, true};
                if (req.path == "/api/status") {
                    Json status = Json::Object{
                        {"state", "ready"},
                        {"worker_instance_id", id},
                        {"execution_identity", "sot-grp-exec"},
                        {"capacity", Json::Object{{"slots_total", 4}, {"slots_busy", 0}, {"queue_depth", 0}}},
                        {"cluster", cluster_worker_json(worker)},
                        {"cluster_status", Json::Object{{"ownership", "local"}, {"epoch", 1}}}
                    };
                    res.send(200, "application/json", status.dump());
                    return;
                }
                if (req.path == "/v1/completions") {
                    // Return HTTP 200 with valid worker header, but WRONG ownership header ("joint" != "local").
                    res.begin_stream(200, "text/event-stream", {
                        {std::string(kAdmittedWorkerHeader), id},
                        {std::string(kAdmittedOwnershipHeader), "joint"}
                    });
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"should-not-emit\",\"finish_reason\":\"stop\"}]}\n\n");
                    res.write("data: [DONE]\n\n");
                    res.end_stream();
                    return;
                }
                res.send(404, "application/json", "{}");
            };
        };
        Served g0(make_grouped(0)), g1(make_grouped(1));
        ReplicaProxyConfig gcfg;
        gcfg.replicas = {{"127.0.0.1", g0.port}, {"127.0.0.1", g1.port}};
        gcfg.work = WorkPolicy::priced;
        gcfg.slot_cap = true;
        ClusterPolicy policy;
        policy.execution_identity = "sot-grp-exec";
        policy.curve = {{10, 12}, {7, 11}};
        policy.prefill_ms_per_ktok = 100;
        policy.long_prefill_tokens = 4096;
        policy.rejoin_dwell_ms = 0;
        gcfg.cluster = policy;

        ReplicaProxy gproxy(gcfg);
        gproxy.admit_distinct_workers();
        require(gproxy.states()[0].healthy && gproxy.states()[1].healthy,
                "grouped workers admitted before ownership-header verification test");

        auto dispatch = gproxy.make_skeleton_branch_dispatch(tokenizer);
        GenerationJob job;
        job.prompt = tokenizer.encode("section 1 (Alpha)", false);
        job.max_tokens = 64;
        auto ticket = dispatch(0, std::move(job));
        require(ticket != nullptr, "grouped branch dispatch must return ticket");
        std::vector<std::uint32_t> leaked;
        bool done = false;
        while (!done) {
            auto ids = ticket->wait(50ms, done);
            leaked.insert(leaked.end(), ids.begin(), ids.end());
        }
        require(leaked.empty(), "unverified ownership response must fail closed before emitting tokens");
        require(!ticket->error().empty() && ticket->error().find("ownership") != std::string::npos,
                "wrong X-Strix-Admitted-Ownership on HTTP 200 must fail closed with ownership error");
        require(ticket->stats().finish == "error",
                "unverified ownership must report finish=error (not cancelled/stop)");
        ticket.reset();

        const auto gstates = gproxy.states();
        require(!gstates[0].healthy || !gstates[1].healthy,
                "unverified ownership header must quarantine the violating replica");
        const auto gst = gproxy.status();
        const auto& greps = gst.find("replicas")->as_array();
        const auto unverified_sum = greps[0].find("unverified_at_dispatch")->as_int() +
                                    greps[1].find("unverified_at_dispatch")->as_int();
        require(unverified_sum == 1, "unverified ownership must increment unverified_at_dispatch");
        require(greps[0].find("inflight")->as_int() == 0 && greps[1].find("inflight")->as_int() == 0,
                "grouped proxy must release inflight slot after unverified ownership failure");
    }
}

void ring_lease_guard_tests() {
    // 1. 3-node non-blocking atomic 2-node RingLeaseGuard: exclusivity, isolation, early peer release,
    //    move semantics, exception/cancel RAII release, and multi-threaded deadlock-freedom.
    {
        FakeReplica w0("W0"), w1("W1"), w2("W2");
        w0.worker_id = "ring-0"; w1.worker_id = "ring-1"; w2.worker_id = "ring-2";
        ReplicaProxyConfig cfg;
        cfg.replicas = {{"127.0.0.1", w0.served.port}, {"127.0.0.1", w1.served.port}, {"127.0.0.1", w2.served.port}};
        cfg.slot_cap = true;
        ReplicaProxy proxy(cfg);
        proxy.admit_distinct_workers();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

        // Invalid pairs are rejected without side effects.
        require(!proxy.try_acquire_ring_lease(0, 0).active(), "same-node ring lease must fail");
        require(!proxy.try_acquire_ring_lease(0, 99).active(), "out-of-bounds ring lease must fail");
        require(proxy.ring_leased_mask() == 0U, "failed acquire must not mutate ring_leased_mask");

        {
            auto g1 = proxy.try_acquire_ring_lease(0, 1);
            require(g1 && g1.holds_primary() && g1.holds_peer() && g1.primary() == 0U && g1.peer() == 1U,
                    "idle pair (0,1) must acquire ring lease atomically");
            require(proxy.ring_leased_mask() == 0b011ULL, "ring_leased_mask must hold bits 0 and 1");

            // Overlapping non-blocking tries immediately decline without partial reservation.
            require(!proxy.try_acquire_ring_lease(0, 1), "duplicate (0,1) lease must decline non-blocking");
            require(!proxy.try_acquire_ring_lease(1, 0), "reversed (1,0) lease must decline non-blocking");
            require(!proxy.try_acquire_ring_lease(1, 2), "overlapping (1,2) lease must decline without reserving 2");
            require(proxy.ring_leased_mask() == 0b011ULL, "failed overlapping acquire must not reserve node 2");

            // Live generation traffic must skip ring-leased {0,1} and route to idle node 2.
            std::string body;
            const auto gen = http_fetch(to(front.port, "POST", "/v1/chat/completions",
                R"({"model":"m","messages":[{"role":"user","content":"hi"}]})"), body);
            require(gen.ok && gen.head.status == 200 && gen.head.header("x-strix-replica") == "2",
                    "generation request must avoid ring-leased {0,1} and route to idle node 2");

            // Move semantics preserve ownership cleanly.
            RingLeaseGuard g2 = std::move(g1);
            require(!g1.active() && g2.active() && proxy.ring_leased_mask() == 0b011ULL,
                    "moving RingLeaseGuard must transfer ownership without releasing");

            // Early release_peer() frees peer 1 while keeping primary 0 leased.
            require(g2.release_peer() && !g2.holds_peer() && g2.holds_primary(),
                    "release_peer must release only peer 1");
            require(!g2.release_peer(), "release_peer must be idempotent");
            require(proxy.ring_leased_mask() == 0b001ULL, "ring_leased_mask must retain only primary 0");

            // Peer 1 is now free to form a lease with idle node 2!
            auto g3 = proxy.try_acquire_ring_lease(1, 2);
            require(g3 && proxy.ring_leased_mask() == 0b111ULL,
                    "released peer 1 must be immediately re-leasable with node 2");
        }
        // Scope exit releases all guards cleanly.
        require(proxy.ring_leased_mask() == 0U, "RAII destruction must release all ring lease bits");

        // Exception unwind releases both nodes cleanly.
        try {
            auto g_err = proxy.try_acquire_ring_lease(0, 1);
            require(g_err && proxy.ring_leased_mask() == 0b011ULL, "lease active before throw");
            throw std::runtime_error("simulated ring prefill error");
        } catch (const std::runtime_error&) {
            require(proxy.ring_leased_mask() == 0U, "exception unwind must release both ring-leased nodes");
        }

        // Busy node check: non-zero reported busy slots decline atomically.
        w1.busy = 1;
        proxy.refresh();
        require(!proxy.try_acquire_ring_lease(0, 1) && proxy.ring_leased_mask() == 0U,
                "busy peer must decline ring lease without reserving primary");
        w1.busy = 0;
        proxy.refresh();

        // Multi-threaded opposite-order contention: (0,1) vs (1,0) — non-blocking, zero deadlock.
        std::atomic<int> acquired_a{0}, acquired_b{0}, live_leases{0};
        std::atomic<bool> overlap_seen{false};
        auto contend = [&](std::size_t first, std::size_t second, std::atomic<int>& counter) {
            for (int i = 0; i < 200; ++i) {
                auto guard = proxy.try_acquire_ring_lease(first, second);
                if (guard) {
                    if (live_leases.fetch_add(1) != 0) overlap_seen.store(true);
                    counter.fetch_add(1);
                    std::this_thread::yield();
                    live_leases.fetch_sub(1);
                }
            }
        };
        std::thread t0(contend, 0, 1, std::ref(acquired_a));
        std::thread t1(contend, 1, 0, std::ref(acquired_b));
        t0.join();
        t1.join();
        require(!overlap_seen.load() && acquired_a.load() + acquired_b.load() > 0 && proxy.ring_leased_mask() == 0U,
                "concurrent opposite-order try_acquire_ring_lease must be mutually exclusive and deadlock-free");
    }

    // 2. 2-node AdmissionQueue integration: generation request parks while both nodes are ring-leased
    //    and wakes immediately on RingLeaseGuard::release().
    {
        FakeReplica a("A"), b("B");
        a.worker_id = "ring2-a"; b.worker_id = "ring2-b";
        ReplicaProxyConfig cfg;
        cfg.replicas = {{"127.0.0.1", a.served.port}, {"127.0.0.1", b.served.port}};
        cfg.slot_cap = true;
        cfg.queue_timeout_ms = 5000;
        ReplicaProxy proxy(cfg);
        proxy.admit_distinct_workers();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

        auto lease = proxy.try_acquire_ring_lease(0, 1);
        require(lease && proxy.ring_leased_mask() == 0b11ULL, "2-node ring lease acquired");

        auto pending = std::async(std::launch::async, [&] {
            std::string body;
            return http_fetch(to(front.port, "POST", "/v1/chat/completions",
                R"({"model":"m","messages":[{"role":"user","content":"wake"}]})"), body);
        });
        require(eventually([&] { return proxy.status().find("queued")->as_int() == 1; }),
                "request must park in admission queue while both nodes hold ring lease");
        lease.release();
        const auto res = pending.get();
        require(res.ok && res.head.status == 200 && proxy.ring_leased_mask() == 0U,
                "releasing RingLeaseGuard must wake queued request and let it complete");
    }

    // 3. Carbon 1bdf4366 P1 + P3: Grouped 2-node ClusterWorker pair after release_peer() keeps primary
    //    candidate==true (never poisoning broken_group_mask) so released peer is immediately routable
    //    for local DP traffic, and arrival_gather_ms is NOT triggered while primary is ring-leased.
    {
        std::atomic<int> hits[2]{0, 0};
        std::mutex own_mu;
        std::string last_ownership[2];
        auto make_grouped = [&](unsigned rank) {
            return [&, rank](const HttpRequest& q, HttpResponseWriter& r) {
                const std::string id = "ring-grp-" + std::to_string(rank);
                const ClusterWorker worker{"ring-grp", rank, 4, strix::profile::Name::standard, true, true};
                if (q.path == "/api/status") {
                    Json status = Json::Object{
                        {"state", "ready"},
                        {"worker_instance_id", id},
                        {"execution_identity", "ring-grp-exec"},
                        {"capacity", Json::Object{{"slots_total", 4}, {"slots_busy", 0}, {"queue_depth", 0}}},
                        {"cluster", cluster_worker_json(worker)},
                        {"cluster_status", Json::Object{{"ownership", "local"}, {"epoch", 1}}}
                    };
                    r.send(200, "application/json", status.dump());
                    return;
                }
                if (const auto why = dispatch_identity_refusal(q, id, "ring-grp-exec"); !why.empty()) {
                    send_dispatch_refusal(r, why);
                    return;
                }
                r.add_response_header(std::string(kAdmittedWorkerHeader), id);
                const std::string req_own = std::string(q.header(kClusterOwnershipHeader));
                {
                    const std::lock_guard lock(own_mu);
                    last_ownership[rank] = req_own;
                }
                ++hits[rank];
                r.add_response_header(std::string(kAdmittedOwnershipHeader), req_own.empty() ? "local" : req_own);
                r.add_response_header(std::string(kAdmittedEpochHeader), "1");
                r.send(200, "application/json", "{\"rank\":" + std::to_string(rank) + "}");
            };
        };
        Served g0(make_grouped(0)), g1(make_grouped(1));
        ReplicaProxyConfig cfg;
        cfg.replicas = {{"127.0.0.1", g0.port}, {"127.0.0.1", g1.port}};
        cfg.work = WorkPolicy::priced;
        cfg.slot_cap = true;
        cfg.queue_timeout_ms = 5000;
        ClusterPolicy policy;
        policy.execution_identity = "ring-grp-exec";
        policy.curve = {{10, 12}, {7, 11}};
        policy.prefill_ms_per_ktok = 100;
        policy.long_prefill_tokens = 4096;
        policy.rejoin_dwell_ms = 0;
        policy.arrival_gather_ms = 600; // P3 guard: must NOT stall 600ms while primary 0 is ring-leased!
        cfg.cluster = policy;

        ReplicaProxy proxy(cfg);
        proxy.admit_distinct_workers();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

        auto lease = proxy.try_acquire_ring_lease(0, 1);
        require(lease && proxy.ring_leased_mask() == 0b11ULL, "grouped pair ring lease acquired");
        require(lease.release_peer() && proxy.ring_leased_mask() == 0b01ULL,
                "release_peer must free grouped peer 1 while keeping primary 0 ring-leased");

        const auto t0 = std::chrono::steady_clock::now();
        std::string body;
        const auto res = http_fetch(to(front.port, "POST", "/v1/completions",
            R"({"prompt":"short prompt","max_tokens":16})"), body);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        require(res.ok && res.head.status == 200,
                "grouped pair after release_peer() must immediately route new traffic to released peer (not 503)");
        require(res.head.header("x-strix-replica") == "1",
                "released grouped peer 1 must serve traffic while primary 0 remains ring-leased");
        require(res.head.header("x-strix-cluster-mode") == "replicated_dp",
                "released grouped peer 1 must execute in replicated_dp mode while primary 0 is ring-leased");
        require(hits[0].load() == 0 && hits[1].load() == 1,
                "ring-leased primary 0 must receive zero requests while peer 1 serves");
        {
            const std::lock_guard lock(own_mu);
            require(last_ownership[1] == "local",
                    "released grouped peer 1 must receive local ownership intent");
        }
        require(elapsed_ms < 300,
                "arrival_gather_ms must not trigger while primary 0 is ring-leased (P3)");
        lease.release();
        require(proxy.ring_leased_mask() == 0U, "grouped ring lease released cleanly");
    }

    // 4. Carbon 1bdf4366 P2 #2: Stateful delta session pinned to temporarily ring-leased holder must
    //    return RouteReason::saturated (wait in AdmissionQueue) instead of re-binding off holder to peer!
    {
        std::atomic<int> hits[2]{0, 0};
        auto make_session_worker = [&](int id) {
            return [&, id](const HttpRequest& q, HttpResponseWriter& r) {
                const std::string wid = "ring-sess-" + std::to_string(id);
                if (q.path == "/api/status") {
                    r.send(200, "application/json",
                        "{\"state\":\"ready\",\"worker_instance_id\":\"" + wid + "\","
                        "\"capacity\":{\"slots_total\":4,\"slots_busy\":0,\"queue_depth\":0}}");
                    return;
                }
                if (const auto why = dispatch_identity_refusal(q, wid, ""); !why.empty()) {
                    send_dispatch_refusal(r, why);
                    return;
                }
                r.add_response_header(std::string(kAdmittedWorkerHeader), wid);
                ++hits[id];
                r.send(200, "application/json", "{\"replica\":" + std::to_string(id) + "}");
            };
        };
        Served s0(make_session_worker(0)), s1(make_session_worker(1));
        ReplicaProxyConfig cfg;
        cfg.replicas = {{"127.0.0.1", s0.port}, {"127.0.0.1", s1.port}};
        cfg.slot_cap = true;
        cfg.session_escape_when_full = true; // even with escape enabled, delta /v1/sessions/<id>/generate must NOT escape!
        cfg.queue_timeout_ms = 5000;
        ReplicaProxy proxy(cfg);
        proxy.admit_distinct_workers();
        Served front([&](const HttpRequest& q, HttpResponseWriter& r) { proxy.handle(q, r); });

        // First turn binds stateful session "delta-ring-1" to holder.
        std::string body1;
        const auto first = http_fetch(to(front.port, "POST", "/v1/sessions/delta-ring-1/generate",
            R"({"prompt":"turn-1","max_tokens":16})"), body1);
        require(first.ok && first.head.status == 200, "initial stateful session turn must succeed");
        const std::size_t holder = first.head.header("x-strix-replica") == "1" ? 1U : 0U;
        const std::size_t peer = 1U - holder;
        const int peer_hits_before = hits[peer].load();

        // Ring-lease (holder, peer), then release peer so holder is ring-leased while peer is completely idle.
        auto lease = proxy.try_acquire_ring_lease(holder, peer);
        require(lease && lease.release_peer(), "holder leased while peer released and idle");
        require(proxy.ring_leased_mask() == (1ULL << holder), "only holder must remain ring-leased");

        // Second delta turn on the same session MUST wait (saturated) in AdmissionQueue, NOT re-bind to idle peer!
        auto second_fut = std::async(std::launch::async, [&] {
            std::string body2;
            return http_fetch(to(front.port, "POST", "/v1/sessions/delta-ring-1/generate",
                R"({"prompt":"turn-2","max_tokens":16})"), body2);
        });
        require(eventually([&] { return proxy.status().find("queued")->as_int() == 1; }),
                "stateful delta session pinned to ring-leased holder must park as saturated in AdmissionQueue");
        require(hits[peer].load() == peer_hits_before,
                "stateful delta session must NOT re-bind onto idle peer while holder is ring-leased");

        // Release holder's ring lease -> queued session wakes and runs on its original pinned holder!
        lease.release();
        const auto second = second_fut.get();
        require(second.ok && second.head.status == 200,
                "stateful delta session must succeed once holder ring lease releases");
        require(second.head.header("x-strix-replica") == std::to_string(holder),
                "stateful delta session must stay pinned to holder and never re-bind to peer");
        require(hits[peer].load() == peer_hits_before,
                "idle peer must never receive the pinned stateful delta session");
    }

    // 5. Carbon 1bdf4366 P2 #1: make_skeleton_branch_dispatch with local_replica ring-leased must
    //    never submit work onto local_queue (both in normal DP2 placement and in healthy_count < 2 fallback).
    {
        struct ByteTok final : ApiTokenizer {
            std::vector<std::uint32_t> encode(std::string_view s, bool) const override { return {s.begin(), s.end()}; }
            std::string decode(std::span<const std::uint32_t> ids, bool) const override { return {ids.begin(), ids.end()}; }
            std::string token_bytes(std::uint32_t id) const override { return {static_cast<char>(id)}; }
            std::size_t vocab_size() const override { return 256; }
            std::uint32_t find(std::string_view) const override { return UINT32_MAX; }
        } tokenizer;

        std::atomic<int> http_hits[2]{0, 0};
        auto make_sot_worker = [&](int id) {
            return [&, id](const HttpRequest& req, HttpResponseWriter& res) {
                const std::string wid = "ring-sot-" + std::to_string(id);
                if (req.path == "/api/status") {
                    res.send(200, "application/json",
                        "{\"state\":\"ready\",\"worker_instance_id\":\"" + wid + "\","
                        "\"capacity\":{\"slots_total\":4,\"slots_busy\":0,\"queue_depth\":0}}");
                    return;
                }
                if (req.path == "/v1/completions") {
                    ++http_hits[id];
                    res.begin_stream(200, "text/event-stream",
                        {{std::string(kAdmittedWorkerHeader), wid}});
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"[W" + std::to_string(id) + "]\",\"finish_reason\":null}]}\n\n");
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n");
                    res.write("data: [DONE]\n\n");
                    res.end_stream();
                    return;
                }
                res.send(404, "application/json", "{}");
            };
        };

        Served w0(make_sot_worker(0)), w1(make_sot_worker(1));
        ReplicaProxyConfig cfg;
        cfg.replicas = {{"127.0.0.1", w0.port}, {"127.0.0.1", w1.port}};
        cfg.slot_cap = true;
        ReplicaProxy proxy(cfg);
        proxy.admit_distinct_workers();

        GenerationQueue local_queue(4);
        auto dispatch = proxy.make_skeleton_branch_dispatch(tokenizer, &local_queue, /*local_replica=*/0);

        // 5a: Lease (0, 1), release peer 1 -> local_replica 0 is ring-leased, peer 1 is free -> routes to W1, never local_queue!
        auto lease = proxy.try_acquire_ring_lease(0, 1);
        require(lease && lease.release_peer() && proxy.ring_leased_mask() == 0b01ULL,
                "local_replica 0 ring-leased while peer 1 free");
        {
            GenerationJob job;
            job.prompt = tokenizer.encode("branch A", false);
            job.max_tokens = 32;
            auto ticket = dispatch(0, std::move(job));
            require(ticket != nullptr, "dispatch must route branch to free peer W1 when local_replica 0 is leased");
            std::vector<std::uint32_t> out;
            bool done = false;
            while (!done) {
                auto ids = ticket->wait(50ms, done);
                out.insert(out.end(), ids.begin(), ids.end());
            }
            require(ticket->error().empty() && tokenizer.decode(out, false).find("[W1]") != std::string::npos,
                    "branch must execute on remote peer W1 when local_replica 0 is ring-leased");
            require(!local_queue.has_queued_work() && http_hits[0].load() == 0 && http_hits[1].load() == 1,
                    "ring-leased local_replica 0 must never receive local_queue or HTTP work");
        }
        lease.release();

        // 5b: Both 0 and 1 ring-leased -> dispatch must return nullptr and NEVER touch local_queue!
        auto lease_both = proxy.try_acquire_ring_lease(0, 1);
        require(lease_both && proxy.ring_leased_mask() == 0b11ULL, "both replicas ring-leased");
        {
            GenerationJob job;
            job.prompt = tokenizer.encode("branch B", false);
            job.max_tokens = 32;
            auto ticket = dispatch(1, std::move(job));
            require(ticket == nullptr, "dispatch must decline when all replicas including local_replica are ring-leased");
            require(!local_queue.has_queued_work(),
                    "local_queue must never receive work while local_replica 0 is ring-leased");
        }

        // 5c: Stop W1 and refresh so healthy_count == 1 (< 2) while local_replica 0 is STILL ring-leased!
        //     The healthy_count < 2 single-node fallback MUST refuse and never submit onto local_queue!
        w1.stop();
        proxy.refresh();
        require(proxy.states()[0].healthy && !proxy.states()[1].healthy,
                "healthy_count dropped to 1 while local_replica 0 remains ring-leased");
        {
            GenerationJob job;
            job.prompt = tokenizer.encode("branch C", false);
            job.max_tokens = 32;
            auto ticket = dispatch(2, std::move(job));
            require(ticket == nullptr,
                    "healthy_count < 2 fallback must decline while local_replica 0 is ring-leased");
            require(!local_queue.has_queued_work(),
                    "healthy_count < 2 fallback must never submit onto ring-leased local_replica");
        }

        // Release lease -> now local_replica 0 is free and healthy_count == 1 -> local_queue fallback works!
        lease_both.release();
        {
            GenerationJob job;
            job.prompt = tokenizer.encode("branch D", false);
            job.max_tokens = 32;
            auto ticket = dispatch(3, std::move(job));
            require(ticket != nullptr && local_queue.has_queued_work(),
                    "after ring lease release, single-node fallback submits cleanly to local_queue");
            auto taken = local_queue.take(true).value();
            local_queue.finish(taken, {});
        }
        local_queue.shutdown();
    }
}

void skeleton_p3_fixes() {
    struct ByteTok final : ApiTokenizer {
        std::vector<std::uint32_t> encode(std::string_view s, bool) const override { return {s.begin(), s.end()}; }
        std::string decode(std::span<const std::uint32_t> ids, bool) const override { return {ids.begin(), ids.end()}; }
        std::string token_bytes(std::uint32_t id) const override { return {static_cast<char>(id)}; }
        std::size_t vocab_size() const override { return 256; }
        std::uint32_t find(std::string_view) const override { return UINT32_MAX; }
    } tokenizer;

    auto branch_index_from_body = [&](std::string_view body_str) -> int {
        const Json body = parse_json(body_str);
        const auto* prompt = body.find("prompt");
        if (!prompt || !prompt->is_array()) return -1;
        std::vector<std::uint32_t> ids;
        for (const auto& v : prompt->as_array()) ids.push_back(static_cast<std::uint32_t>(v.as_int()));
        const std::string text = tokenizer.decode(ids, false);
        if (text.find("section 1 (Alpha)") != std::string::npos) return 0;
        if (text.find("section 2 (Beta)") != std::string::npos) return 1;
        if (text.find("section 3 (Gamma)") != std::string::npos) return 2;
        if (text.find("section 4 (Delta)") != std::string::npos) return 3;
        return -1;
    };

    // 1. Carbon 4569c99a P3 #2: Multi-hop DP3 in-thread pre-emission failover (W0 -> W1 -> W2).
    {
        std::atomic<bool> refuse_w0{false};
        auto make_dp3 = [&](int id) {
            return [&, id](const HttpRequest& req, HttpResponseWriter& res) {
                if (req.path == "/api/status") {
                    res.send(200, "application/json",
                        "{\"state\":\"ready\",\"worker_instance_id\":\"dp3-" + std::to_string(id) + "\","
                        "\"capacity\":{\"slots_total\":4,\"slots_busy\":0,\"queue_depth\":0}}");
                    return;
                }
                if (req.path == "/v1/completions") {
                    if (id == 0 && refuse_w0.load()) {
                        send_dispatch_refusal(res, "worker_instance_id differs");
                        return;
                    }
                    const int b = branch_index_from_body(req.body);
                    require(b >= 0 && b < 4, "DP3 recognized section branch");
                    res.begin_stream(200, "text/event-stream",
                        {{std::string(kAdmittedWorkerHeader), "dp3-" + std::to_string(id)}});
                    const std::string tag = "[W" + std::to_string(id) + ":B" + std::to_string(b) + "]";
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"" + tag + "\",\"finish_reason\":null}]}\n\n");
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n");
                    res.write("data: [DONE]\n\n");
                    res.end_stream();
                    return;
                }
                res.send(404, "application/json", "{}");
            };
        };

        Served w0(make_dp3(0)), w1(make_dp3(1)), w2(make_dp3(2));
        ReplicaProxyConfig cfg;
        cfg.replicas = {{"127.0.0.1", w0.port}, {"127.0.0.1", w1.port}, {"127.0.0.1", w2.port}};
        cfg.slot_cap = true;
        ReplicaProxy proxy(cfg);
        proxy.admit_distinct_workers();
        require(proxy.skeleton_cluster_slots() == 12U, "DP3 skeleton_cluster_slots must sum all 3 healthy replicas");

        // Fail W0 with 409 identity refusal AND stop W1 (connect refusal) so branches starting on W0
        // must hop W0 -> W1 -> W2 (2 failover hops inside the branch thread).
        refuse_w0.store(true);
        w1.stop();

        auto dispatch = proxy.make_skeleton_branch_dispatch(tokenizer);
        GenerationJob job;
        job.prompt = tokenizer.encode("section 1 (Alpha)", false);
        job.max_tokens = 64;
        auto ticket = dispatch(0, std::move(job));
        require(ticket != nullptr, "DP3 branch dispatch must return ticket");
        std::vector<std::uint32_t> out;
        bool done = false;
        while (!done) {
            auto ids = ticket->wait(50ms, done);
            out.insert(out.end(), ids.begin(), ids.end());
        }
        require(ticket->error().empty(), "multi-hop DP3 failover (W0->W1->W2) must succeed without error");
        require(tokenizer.decode(out, false).find("[W2:B0]") != std::string::npos,
                "multi-hop DP3 failover must deliver branch from healthy W2");
        ticket.reset();

        const auto st = proxy.states();
        require(!st[0].healthy && !st[1].healthy && st[2].healthy,
                "DP3 multi-hop failover must quarantine failed W0 and W1 while keeping W2 healthy");
        const auto pst = proxy.status();
        const auto& reps = pst.find("replicas")->as_array();
        require(pst.find("retried_before_send")->as_int() >= 2,
                "DP3 multi-hop failover must record at least 2 in-thread retries");
        require(reps[0].find("inflight")->as_int() == 0 &&
                reps[1].find("inflight")->as_int() == 0 &&
                reps[2].find("inflight")->as_int() == 0,
                "DP3 multi-hop failover must release all intermediate and final router slots");
        require(proxy.skeleton_cluster_slots() == 0U,
                "skeleton_cluster_slots must degrade to 0 when healthy replicas drop below 2");
    }

    // 2. Carbon 4569c99a P3 #1: Verified 409 kRefusalClusterOwnership on grouped rank must NOT quarantine
    //    the rank (transient local decline) and fails over cleanly to a healthy standalone replica,
    //    whereas unverified/spoofed 409 MUST quarantine the violating replica.
    {
        std::atomic<bool> decline_g0_verified{true};
        std::atomic<bool> decline_g0_spoofed{false};
        auto make_grouped = [&](unsigned rank) {
            return [&, rank](const HttpRequest& req, HttpResponseWriter& res) {
                const std::string id = "sot-own-" + std::to_string(rank);
                const ClusterWorker worker{"sot-own-grp", rank, 4, strix::profile::Name::standard, true, true};
                if (req.path == "/api/status") {
                    Json status = Json::Object{
                        {"state", "ready"},
                        {"worker_instance_id", id},
                        {"execution_identity", "sot-own-exec"},
                        {"capacity", Json::Object{{"slots_total", 4}, {"slots_busy", 0}, {"queue_depth", 0}}},
                        {"cluster", cluster_worker_json(worker)},
                        {"cluster_status", Json::Object{{"ownership", "local"}, {"epoch", 1}}}
                    };
                    res.send(200, "application/json", status.dump());
                    return;
                }
                if (req.path == "/v1/completions") {
                    if (rank == 0 && decline_g0_verified.load()) {
                        res.send(409, "application/json", "{\"error\":{\"message\":\"transient local decline\"}}", {
                            {std::string(kRefusalHeader), std::string(kRefusalClusterOwnership)},
                            {std::string(kAdmittedWorkerHeader), id}
                        });
                        return;
                    }
                    if (rank == 0 && decline_g0_spoofed.load()) {
                        res.send(409, "application/json", "{\"error\":{\"message\":\"spoofed decline\"}}", {
                            {std::string(kRefusalHeader), std::string(kRefusalClusterOwnership)},
                            {std::string(kAdmittedWorkerHeader), "wrong-worker-id"}
                        });
                        return;
                    }
                    res.begin_stream(200, "text/event-stream", {
                        {std::string(kAdmittedWorkerHeader), id},
                        {std::string(kAdmittedOwnershipHeader), "local"}
                    });
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"[G" + std::to_string(rank) + "]\",\"finish_reason\":null}]}\n\n");
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n");
                    res.write("data: [DONE]\n\n");
                    res.end_stream();
                    return;
                }
                res.send(404, "application/json", "{}");
            };
        };
        auto make_standalone = []() {
            return [](const HttpRequest& req, HttpResponseWriter& res) {
                const std::string id = "sot-own-standalone";
                if (req.path == "/api/status") {
                    Json status = Json::Object{
                        {"state", "ready"},
                        {"worker_instance_id", id},
                        {"execution_identity", "sot-own-exec"},
                        {"capacity", Json::Object{{"slots_total", 4}, {"slots_busy", 0}, {"queue_depth", 0}}}
                    };
                    res.send(200, "application/json", status.dump());
                    return;
                }
                if (req.path == "/v1/completions") {
                    res.begin_stream(200, "text/event-stream", {
                        {std::string(kAdmittedWorkerHeader), id}
                    });
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"[S2]\",\"finish_reason\":null}]}\n\n");
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n");
                    res.write("data: [DONE]\n\n");
                    res.end_stream();
                    return;
                }
                res.send(404, "application/json", "{}");
            };
        };

        Served g0(make_grouped(0)), g1(make_grouped(1)), s2(make_standalone());
        ReplicaProxyConfig gcfg;
        gcfg.replicas = {{"127.0.0.1", g0.port}, {"127.0.0.1", g1.port}, {"127.0.0.1", s2.port}};
        gcfg.work = WorkPolicy::priced;
        gcfg.slot_cap = true;
        ClusterPolicy policy;
        policy.execution_identity = "sot-own-exec";
        policy.curve.local_ms = {10, 12, 14, 16};
        policy.curve.worker_local_ms = {
            {10, 12, 14, 16},
            {14, 16, 18, 20},
            {16, 18, 20, 22},
        };
        policy.curve.tp_cliques = {{0b011ULL, {7, 11, 13, 16}}};
        policy.prefill_ms_per_ktok = 100;
        policy.long_prefill_tokens = 4096;
        policy.rejoin_dwell_ms = 0;
        gcfg.cluster = policy;

        ReplicaProxy gproxy(gcfg);
        gproxy.admit_distinct_workers();

        auto dispatch = gproxy.make_skeleton_branch_dispatch(tokenizer);
        {
            // G0 is the fastest local worker (10 ms), so dispatch lands on G0 first, receives verified
            // transient ownership 409, keeps G0 healthy, and fails over cleanly to standalone S2!
            GenerationJob job;
            job.prompt = tokenizer.encode("section 1 (Alpha)", false);
            job.max_tokens = 64;
            auto ticket = dispatch(0, std::move(job));
            require(ticket != nullptr, "transient ownership test dispatch returned ticket");
            std::vector<std::uint32_t> out;
            bool done = false;
            while (!done) {
                auto ids = ticket->wait(50ms, done);
                out.insert(out.end(), ids.begin(), ids.end());
            }
            require(ticket->error().empty() && tokenizer.decode(out, false).find("[S2]") != std::string::npos,
                    "verified transient ownership 409 on G0 must fail over cleanly to standalone S2");
            ticket.reset();

            const auto gst = gproxy.states();
            require(gst[0].healthy && gst[1].healthy && gst[2].healthy,
                    "verified transient ownership 409 must NOT quarantine rank 0");
            const auto status_j = gproxy.status();
            const auto& reps = status_j.find("replicas")->as_array();
            require(status_j.find("adaptive_cluster")->find("ownership_declines")->as_int() >= 1 &&
                    reps[0].find("refused_at_dispatch")->as_int() == 0,
                    "verified transient ownership 409 must count ownership_declines without refused_at_dispatch");
            require(reps[0].find("inflight")->as_int() == 0 &&
                    reps[1].find("inflight")->as_int() == 0 &&
                    reps[2].find("inflight")->as_int() == 0,
                    "transient ownership 409 failover must release all inflight slots");
        }

        // Once G0's transient condition clears, it is immediately usable without needing refresh().
        decline_g0_verified.store(false);
        {
            GenerationJob job;
            job.prompt = tokenizer.encode("section 1 (Alpha)", false);
            job.max_tokens = 64;
            auto ticket = dispatch(0, std::move(job));
            require(ticket != nullptr, "post-transient dispatch returned ticket");
            std::vector<std::uint32_t> out;
            bool done = false;
            while (!done) {
                auto ids = ticket->wait(50ms, done);
                out.insert(out.end(), ids.begin(), ids.end());
            }
            require(ticket->error().empty() && tokenizer.decode(out, false).find("[G0]") != std::string::npos,
                    "non-quarantined rank 0 must serve traffic immediately once transient ownership decline clears");
            ticket.reset();
        }

        // Now send a spoofed/unverified ownership 409 from G0 -> MUST quarantine G0 and fail over to S2!
        decline_g0_spoofed.store(true);
        {
            GenerationJob job;
            job.prompt = tokenizer.encode("section 1 (Alpha)", false);
            job.max_tokens = 64;
            auto ticket = dispatch(0, std::move(job));
            require(ticket != nullptr, "spoofed ownership test dispatched branch");
            std::vector<std::uint32_t> out;
            bool done = false;
            while (!done) {
                auto ids = ticket->wait(50ms, done);
                out.insert(out.end(), ids.begin(), ids.end());
            }
            require(ticket->error().empty() && tokenizer.decode(out, false).find("[S2]") != std::string::npos,
                    "spoofed ownership 409 on G0 must fail over cleanly to S2");
            ticket.reset();

            const auto gst = gproxy.states();
            require(!gst[0].healthy && gst[2].healthy,
                    "unverified/spoofed ownership 409 must quarantine rank 0");
            const auto status_j = gproxy.status();
            const auto& reps = status_j.find("replicas")->as_array();
            require(reps[0].find("refused_at_dispatch")->as_int() >= 1,
                    "unverified/spoofed ownership 409 must count refused_at_dispatch");
        }
    }

    // 3. Carbon 63e7616a P3 #4: Dynamic skeleton_cluster_slots degradation via ApiConfig::skeleton_cluster_slots_provider.
    {
        auto make_worker = [&](int id) {
            return [&, id](const HttpRequest& req, HttpResponseWriter& res) {
                if (req.path == "/api/status") {
                    res.send(200, "application/json",
                        "{\"state\":\"ready\",\"worker_instance_id\":\"dyn-sot-" + std::to_string(id) + "\","
                        "\"capacity\":{\"slots_total\":4,\"slots_busy\":0,\"queue_depth\":0}}");
                    return;
                }
                if (req.path == "/v1/completions") {
                    const int b = branch_index_from_body(req.body);
                    res.begin_stream(200, "text/event-stream",
                        {{std::string(kAdmittedWorkerHeader), "dyn-sot-" + std::to_string(id)}});
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"[D" + std::to_string(id) + ":B" +
                              std::to_string(b) + "]\",\"finish_reason\":null}]}\n\n");
                    res.write("data: {\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n");
                    res.write("data: [DONE]\n\n");
                    res.end_stream();
                    return;
                }
                res.send(404, "application/json", "{}");
            };
        };

        Served d0(make_worker(0)), d1(make_worker(1));
        ReplicaProxyConfig cfg;
        cfg.replicas = {{"127.0.0.1", d0.port}, {"127.0.0.1", d1.port}};
        cfg.slot_cap = true;
        ReplicaProxy proxy(cfg);
        proxy.admit_distinct_workers();
        require(proxy.skeleton_cluster_slots() == 8U, "2 healthy replicas expose 8 cluster skeleton slots");

        GenerationQueue local_queue(4);
        auto tok_ptr = std::make_shared<ByteTok>();
        ApiConfig api_cfg;
        api_cfg.http_slots = 1; // local node alone has only 1 slot (< 2 -> declines Skeleton)
        api_cfg.default_thinking = false;
        api_cfg.stop_tokens = {0};
        api_cfg.skeleton_branch_dispatch = proxy.make_skeleton_branch_dispatch(*tok_ptr, &local_queue);
        api_cfg.skeleton_cluster_slots_provider = [&proxy] { return proxy.skeleton_cluster_slots(); };
        ApiService api(std::move(api_cfg), ApiTokenizerBinding(tok_ptr), local_queue, 8192, false);
        api.set_state("ready");

        struct CaptureWriter final : HttpResponseWriter {
            int status = 0;
            std::string body;
            void send(int s, std::string_view, std::string_view b,
                      const std::vector<std::pair<std::string, std::string>>& = {}) override { status = s; body = b; }
            bool begin_stream(int s, std::string_view,
                              const std::vector<std::pair<std::string, std::string>>& = {}) override { status = s; return true; }
            bool write(std::string_view b) override { body += b; return true; }
            void end_stream() override {}
            bool client_gone() const override { return false; }
        };

        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.target = req.path;
        req.body = R"({"model":"any-model","messages":[{"role":"user","content":"Compare 2 engines"}],"max_tokens":1200,"strix":{"skeleton":"on"}})";

        // Phase 1: 2 healthy replicas -> provider returns 8 > http_slots(1) -> Skeleton runs!
        {
            CaptureWriter writer;
            std::jthread call([&] { api.handle(req, writer); });
            auto plan = local_queue.take(true).value();
            plan.job.on_tokens(tok_ptr->encode("1. Alpha\n2. Beta\n", false));
            local_queue.finish(plan, {});
            call.join();
            require(writer.status == 200, "2-replica dynamic skeleton_cluster_slots request must return 200");
            const Json reply = parse_json(writer.body);
            const auto* strix = reply.find("strix");
            const auto* skel = strix ? strix->find("skeleton") : nullptr;
            require(skel && skel->find("effective") && skel->find("effective")->as_string() == "on" &&
                    skel->find("reason") && skel->find("reason")->as_string() == "parallel",
                    "with 2 healthy replicas, dynamic skeleton_cluster_slots_provider must enable parallel skeleton");
        }

        // Phase 2: Stop d0 and refresh -> healthy_replicas == 1 (< 2) -> provider returns 0 ->
        // effective_skeleton_slots degrades to local http_slots (1) -> Skeleton declines with reason="slots"!
        d0.stop();
        proxy.refresh();
        require(proxy.healthy_slots() == 4U && proxy.skeleton_cluster_slots() == 0U,
                "single-node degradation must report skeleton_cluster_slots == 0");
        {
            CaptureWriter writer;
            std::jthread call([&] { api.handle(req, writer); });
            auto plain_job = local_queue.take(true).value();
            plain_job.job.on_tokens(tok_ptr->encode("direct local answer", false));
            local_queue.finish(plain_job, {});
            call.join();
            require(writer.status == 200, "degraded single-node request must still return 200");
            const Json reply = parse_json(writer.body);
            const auto* strix = reply.find("strix");
            const auto* skel = strix ? strix->find("skeleton") : nullptr;
            require(skel && skel->find("effective") && skel->find("effective")->as_string() == "off" &&
                    skel->find("reason") && skel->find("reason")->as_string() == "slots",
                    "with < 2 healthy replicas, dynamic skeleton_cluster_slots_provider must decline with reason=slots");
        }

        // Phase 3: Static skeleton_cluster_slots remains backwards-compatible when provider is unset.
        {
            ApiConfig static_cfg;
            static_cfg.http_slots = 1;
            static_cfg.default_thinking = false;
            static_cfg.stop_tokens = {0};
            static_cfg.skeleton_cluster_slots = 4;
            static_cfg.skeleton_branch_dispatch = [&](std::size_t, GenerationJob job) {
                return local_queue.submit(std::move(job));
            };
            ApiService static_api(std::move(static_cfg), ApiTokenizerBinding(tok_ptr), local_queue, 8192, false);
            static_api.set_state("ready");
            CaptureWriter writer;
            std::jthread call([&] { static_api.handle(req, writer); });
            auto plan = local_queue.take(true).value();
            plan.job.on_tokens(tok_ptr->encode("1. Alpha\n2. Beta\n", false));
            local_queue.finish(plan, {});
            for (int i = 0; i < 2; ++i) {
                auto b = local_queue.take(true).value();
                b.job.on_tokens(tok_ptr->encode("ok", false));
                local_queue.finish(b, {});
            }
            call.join();
            require(writer.status == 200, "static skeleton_cluster_slots backwards-compat must return 200");
            const Json reply = parse_json(writer.body);
            const auto* skel = reply.find("strix")->find("skeleton");
            require(skel && skel->find("effective") && skel->find("effective")->as_string() == "on" &&
                    skel->find("reason") && skel->find("reason")->as_string() == "parallel",
                    "static skeleton_cluster_slots must remain backwards-compatible when provider is unset");
        }
        local_queue.shutdown();
    }
}

} // namespace

int main(int argc, char** argv) {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
    try {
        const auto selected = argc == 2 ? std::string_view(argv[1]) : std::string_view{};
        if (argc > 2 || (argc == 2 && selected != "scoped-alias" && selected != "scoped-uri" &&
            selected != "named-alias" && selected != "numeric-scopes" && selected != "quarantine-placement" &&
            selected != "late-connect-failure" && selected != "unpinned-recovery" && selected != "unpinned-replacement" &&
            selected != "unpinned-response" && selected != "execution-admission" && selected != "dispatch-admission" &&
            selected != "legacy-worker" && selected != "auth-error" && selected != "live-estimators" &&
            selected != "slot-cap-queue" && selected != "published-kv" && selected != "incumbent-defaults" &&
            selected != "sse-token-events" && selected != "prefill-comments" && selected != "queue-order" &&
            selected != "session-fanout" && selected != "preset-kv" && selected != "adaptive" &&
            selected != "heterogeneous-admission" && selected != "heterogeneous-grouped" &&
            selected != "prefix-eviction-sync" && selected != "skeleton-fanout" &&
            selected != "ring-lease" && selected != "skeleton-p3"))
            throw std::invalid_argument("unknown replica proxy test selector");
        if (selected.empty() || selected == "scoped-alias") scoped_alias();
        if (selected.empty() || selected == "scoped-uri") scoped_uri();
        if (selected.empty() || selected == "named-alias") rejects_alias("localhost:18196", "127.0.0.1:18196");
        if (selected.empty() || selected == "numeric-scopes") distinct_numeric_scopes();
        if (selected.empty() || selected == "quarantine-placement") quarantine_during_placement();
        if (selected.empty() || selected == "late-connect-failure") late_connect_failure();
        if (selected.empty() || selected == "unpinned-recovery") unpinned_affinity_invalidation(AffinityFailure::connect);
        if (selected.empty() || selected == "unpinned-replacement") unpinned_affinity_invalidation(AffinityFailure::replacement);
        if (selected.empty() || selected == "unpinned-response") unpinned_affinity_invalidation(AffinityFailure::response);
        if (selected.empty() || selected == "execution-admission") execution_admission();
        if (selected.empty() || selected == "heterogeneous-admission") heterogeneous_admission();
        if (selected.empty() || selected == "heterogeneous-grouped") heterogeneous_grouped_cluster();
        if (selected.empty() || selected == "prefix-eviction-sync") prefix_eviction_epoch_sync_n3();
        if (selected.empty() || selected == "adaptive") adaptive_dispatch();
        if (selected.empty() || selected == "dispatch-admission") dispatch_admission();
        if (selected.empty() || selected == "legacy-worker") legacy_worker_not_relayed();
        if (selected.empty() || selected == "auth-error") auth_error_relayed();
        if (selected.empty() || selected == "incumbent-defaults") incumbent_defaults();
        if (selected.empty() || selected == "sse-token-events") sse_token_events();
        if (selected.empty() || selected == "prefill-comments") prefill_comments_are_not_tokens();
        if (selected.empty() || selected == "live-estimators") live_estimators();
        if (selected.empty() || selected == "queue-order") queue_keeps_arrival_order();
        if (selected.empty() || selected == "slot-cap-queue") slot_cap_queue();
        if (selected.empty() || selected == "published-kv") worker_published_kv();
        if (selected.empty() || selected == "preset-kv") preset_published_kv();
        if (selected.empty() || selected == "session-fanout") session_delete_fanout();
        if (selected.empty() || selected == "skeleton-fanout") skeleton_cluster_fanout_http();
        if (selected.empty() || selected == "ring-lease") ring_lease_guard_tests();
        if (selected.empty() || selected == "skeleton-p3") skeleton_p3_fixes();
        if (selected.empty()) run();
    } catch (const std::exception& e) {
        std::cerr << "replica_proxy_tests: " << e.what() << "\n";
        return 1;
    }
    std::cout << "replica_proxy_tests: ok\n";
    return 0;
}
