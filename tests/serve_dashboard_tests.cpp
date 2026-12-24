// Embedded web dashboard (GET /, GET /dashboard, GET /status) in ApiService and ReplicaProxy (host-only).
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/dashboard_bench_js.hpp"
#include "strix/serve/dashboard_html.hpp"
#include "strix/serve/replica_proxy.hpp"

#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace strix::serve;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Sink final : HttpResponseWriter {
    int status = 0;
    std::string content_type;
    std::string body;
    std::vector<std::pair<std::string, std::string>> headers;

    void send(int s, std::string_view type, std::string_view b,
              const std::vector<std::pair<std::string, std::string>>& h = {}) override {
        status = s;
        content_type = std::string(type);
        body = std::string(b);
        headers = h;
    }
    bool begin_stream(int, std::string_view, const std::vector<std::pair<std::string, std::string>>&) override { return false; }
    bool write(std::string_view) override { return false; }
    void end_stream() override {}
    [[nodiscard]] bool client_gone() const override { return false; }
};

std::shared_ptr<const BpeTokenizer> tiny_tokenizer() {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        int cp = b;
        const bool direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if (!direct) cp = 256 + extra++;
        std::string s;
        if (cp < 0x80) s.push_back(static_cast<char>(cp));
        else {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        tokens.push_back(std::move(s));
        types.push_back(1);
    }
    for (const char* sp : {"<|endoftext|>", "<|im_start|>", "<|im_end|>"}) {
        tokens.emplace_back(sp);
        types.push_back(3);
    }
    return BpeTokenizer::from_parts(std::move(tokens), std::move(types), {}, "qwen35");
}

void verify_dashboard_reply(const Sink& s, const std::string& label) {
    check(s.status == 200, label + ": HTTP 200 (got " + std::to_string(s.status) + ")");
    check(s.content_type == "text/html; charset=utf-8", label + ": content-type text/html; charset=utf-8 (got " + s.content_type + ")");
    check(!s.body.empty() && s.body.size() < 30U * 1024U, label + ": body non-empty and < 30 KiB (" + std::to_string(s.body.size()) + ")");
    check(s.body == dashboard_html(), label + ": body matches embedded dashboard_html()");
    check(s.body.find("<!doctype html>") != std::string::npos, label + ": HTML5 doctype");
    check(s.body.find("<title>Strix Dashboard</title>") != std::string::npos, label + ": dashboard title");
    check(s.body.find("/api/status?detail=1") != std::string::npos, label + ": polls worker status");
    check(s.body.find("/router/status") != std::string::npos, label + ": polls router status");
    check(s.body.find("http://") == std::string::npos && s.body.find("https://") == std::string::npos,
          label + ": zero external URLs / CDN references");
}

void verify_bench_js_reply(const Sink& s, const std::string& label) {
    check(s.status == 200, label + ": HTTP 200 (got " + std::to_string(s.status) + ")");
    check(s.content_type == "application/javascript; charset=utf-8",
          label + ": content-type application/javascript; charset=utf-8 (got " + s.content_type + ")");
    check(!s.body.empty() && s.body.size() < 64U * 1024U,
          label + ": body non-empty and < 64 KiB (" + std::to_string(s.body.size()) + ")");
    check(s.body == dashboard_bench_js(), label + ": body matches embedded dashboard_bench_js()");
    check(s.body.find("http://") == std::string::npos && s.body.find("https://") == std::string::npos,
          label + ": zero external URLs / CDN references");
    check(s.body.find("sessionStorage") != std::string::npos && s.body.find("localStorage") == std::string::npos,
          label + ": persists token only in sessionStorage");
    check(s.body.find("python -m tools.bench.web.server --port 8099") != std::string::npos &&
          s.body.find("python tools/bench/web/server.py") == std::string::npos,
          label + ": shows module launch instructions when offline");
    check(s.body.find("X-Bench-Token") == std::string::npos &&
          s.body.find("h['Authorization']='Bearer '") != std::string::npos,
          label + ": uses Authorization Bearer consistently without X-Bench-Token");
    check(s.body.find("bench_token") != std::string::npos && s.body.find("p.has('token')") != std::string::npos,
          label + ": accepts aligned bench_token and token URL fragments");
    check(s.body.find("parseLoopbackHost") != std::string::npos &&
          s.body.find("127.0.0.1") != std::string::npos &&
          s.body.find("localhost") != std::string::npos &&
          s.body.find("[::1]") != std::string::npos &&
          s.body.find("sessionStorage.removeItem('strix_bench_token')") != std::string::npos,
          label + ": restricts bench_host to loopback and clears token on host change/rejection");
    check(s.body.find("verdict:'raw delta'") != std::string::npos &&
          s.body.find("verdict:better?") == std::string::npos,
          label + ": labels unpaired compare delta as raw delta without fabricated verdict");
    check(s.body.find("n < 100") != std::string::npos, label + ": handles null p95 as n < 100");
    check(s.body.find("setBenchBusy") != std::string::npos, label + ": pauses dashboard polling while active");
    check(s.body.find("svgBarIqr") != std::string::npos && s.body.find("svgScatter") != std::string::npos &&
          s.body.find("svgConcurrency") != std::string::npos && s.body.find("svgAbDelta") != std::string::npos,
          label + ": includes zero-dep SVG chart builders");
    check(s.body.find("E(name)") != std::string::npos && s.body.find("E(nm)") != std::string::npos,
          label + ": escapes user-controlled run names");
}

}  // namespace

int main() try {
    const auto tok = tiny_tokenizer();

    // 1. ApiService: GET /, GET /dashboard, GET /status, GET /api/status (also with api_key configured)
    {
        GenerationQueue queue;
        ApiConfig config;
        config.model_id = "dash-model";
        config.engine_description = "host-dashboard-test";
        config.api_key = "secret-key";
        ApiService api(config, tok, queue, 8192, false);

        for (const char* path : {"/", "/dashboard"}) {
            HttpRequest req;
            req.method = "GET";
            req.path = path;
            Sink sink;
            api.handle(req, sink);
            verify_dashboard_reply(sink, std::string("ApiService GET ") + path);
        }

        // Lazy-loaded Benchmark JS asset: GET returns 200 with JS MIME; POST returns 405
        {
            HttpRequest req;
            req.method = "GET";
            req.path = "/dashboard/bench.js";
            Sink sink;
            api.handle(req, sink);
            verify_bench_js_reply(sink, "ApiService GET /dashboard/bench.js");
        }
        {
            HttpRequest req;
            req.method = "POST";
            req.path = "/dashboard/bench.js";
            req.headers = {{"authorization", "Bearer secret-key"}};
            Sink sink;
            api.handle(req, sink);
            check(sink.status == 405, "ApiService POST /dashboard/bench.js returns 405 (got " + std::to_string(sink.status) + ")");
        }

        // /api/status remains intact and /status is a JSON alias
        for (const char* path : {"/api/status", "/status"}) {
            HttpRequest req;
            req.method = "GET";
            req.path = path;
            Sink sink;
            api.handle(req, sink);
            check(sink.status == 200, std::string("ApiService GET ") + path + " status 200");
            check(sink.content_type == "application/json", std::string("ApiService GET ") + path + " application/json");
            const auto doc = parse_json(sink.body);
            check(doc.find("schema") && doc.find("schema")->as_string() == "strix-serve-status-v1",
                  std::string("ApiService GET ") + path + " schema");
            check(doc.find("model") && doc.find("model")->as_string() == "dash-model",
                  std::string("ApiService GET ") + path + " model");
        }

        // Unknown routes still return 404 (with valid auth)
        {
            HttpRequest req;
            req.method = "GET";
            req.path = "/does-not-exist";
            req.headers = {{"authorization", "Bearer secret-key"}};
            Sink sink;
            api.handle(req, sink);
            check(sink.status == 404, "ApiService unknown GET still returns 404");
        }
        queue.shutdown();
    }

    // 2. ReplicaProxy: GET /, GET /dashboard, GET /status, GET /router/status
    {
        ReplicaProxyConfig cfg;
        cfg.replicas = {{"127.0.0.1", 18081}, {"127.0.0.1", 18082}};
        cfg.policy_preset = "optimal";
        ReplicaProxy proxy(cfg);

        for (const char* path : {"/", "/dashboard"}) {
            HttpRequest req;
            req.method = "GET";
            req.path = path;
            Sink sink;
            proxy.handle(req, sink);
            verify_dashboard_reply(sink, std::string("ReplicaProxy GET ") + path);
            bool has_xfo = false, has_xcto = false, has_rp = false;
            for (const auto& [k, v] : sink.headers) {
                if (k == "X-Frame-Options" && v == "DENY") has_xfo = true;
                if (k == "X-Content-Type-Options" && v == "nosniff") has_xcto = true;
                if (k == "Referrer-Policy" && v == "no-referrer") has_rp = true;
            }
            check(has_xfo && has_xcto && has_rp,
                  std::string("ReplicaProxy GET ") + path + " sets security headers");
        }

        // Router serves GET /dashboard/bench.js with security headers and rejects POST with 405
        {
            HttpRequest req;
            req.method = "GET";
            req.path = "/dashboard/bench.js";
            Sink sink;
            proxy.handle(req, sink);
            verify_bench_js_reply(sink, "ReplicaProxy GET /dashboard/bench.js");
            bool has_xfo = false, has_xcto = false, has_rp = false;
            for (const auto& [k, v] : sink.headers) {
                if (k == "X-Frame-Options" && v == "DENY") has_xfo = true;
                if (k == "X-Content-Type-Options" && v == "nosniff") has_xcto = true;
                if (k == "Referrer-Policy" && v == "no-referrer") has_rp = true;
            }
            check(has_xfo && has_xcto && has_rp, "ReplicaProxy GET /dashboard/bench.js sets security headers");
        }
        {
            HttpRequest req;
            req.method = "POST";
            req.path = "/dashboard/bench.js";
            Sink sink;
            proxy.handle(req, sink);
            check(sink.status == 405, "ReplicaProxy POST /dashboard/bench.js returns 405 (got " + std::to_string(sink.status) + ")");
        }

        // Dashboard SPA includes P0/P1 controls: Thinking view, Stop button, document.hidden pause, TPOT/live tok/s
        {
            const auto html = dashboard_html();
            check(html.find("id=\"cx\"") != std::string_view::npos && html.find("AbortController") != std::string_view::npos,
                  "dashboard includes Stop button with AbortController");
            check(html.find("reasoning_content") != std::string_view::npos && html.find("id=\"cd\"") != std::string_view::npos,
                  "dashboard renders reasoning/thinking stream");
            check(html.find("document.hidden") != std::string_view::npos && html.find("visibilitychange") != std::string_view::npos,
                  "dashboard pauses polling when tab is hidden");
            check(html.find("TPOT ") != std::string_view::npos && html.find("'last · TPOT ") != std::string_view::npos,
                  "dashboard displays honest last-request TPOT");
            check(html.find("'live'") == std::string_view::npos,
                  "dashboard does not mislabel completion-delta as live throughput");
            check(html.find("id=\"tm-ben\"") != std::string_view::npos && html.find("/dashboard/bench.js") != std::string_view::npos,
                  "dashboard includes Benchmark tab with lazy bench.js loader");
            check(html.find("setBenchBusy") != std::string_view::npos,
                  "dashboard exposes polling-pause hook for active benchmarks");
        }

        // Router-native Prometheus metrics on GET/HEAD /metrics
        for (const char* method : {"GET", "HEAD"}) {
            HttpRequest req;
            req.method = method;
            req.path = "/metrics";
            Sink sink;
            proxy.handle(req, sink);
            check(sink.status == 200, std::string("ReplicaProxy ") + method + " /metrics status 200");
            check(sink.content_type == "text/plain; version=0.0.4; charset=utf-8",
                  std::string("ReplicaProxy ") + method + " /metrics Prometheus content-type");
            check(sink.body.find("strix_router_replicas 2") != std::string::npos,
                  std::string("ReplicaProxy ") + method + " /metrics replicas");
            check(sink.body.find("strix_router_replicas_healthy 0") != std::string::npos,
                  std::string("ReplicaProxy ") + method + " /metrics replicas_healthy");
            check(sink.body.find("strix_router_replica_healthy{replica=\"0\",endpoint=\"127.0.0.1:18081\"} 0") != std::string::npos,
                  std::string("ReplicaProxy ") + method + " /metrics per-replica label 0");
            check(sink.body.find("strix_router_replica_healthy{replica=\"1\",endpoint=\"127.0.0.1:18082\"} 0") != std::string::npos,
                  std::string("ReplicaProxy ") + method + " /metrics per-replica label 1");
            check(sink.body.find("strix_router_replica_slots{replica=\"0\",endpoint=\"127.0.0.1:18081\"} 0") != std::string::npos,
                  std::string("ReplicaProxy ") + method + " /metrics per-replica slots gauge");
            check(sink.body.find("strix_router_queued_requests_total 0") != std::string::npos,
                  std::string("ReplicaProxy ") + method + " /metrics queued_requests_total");
            check(sink.body.find("strix_router_queue_waiting 0") != std::string::npos,
                  std::string("ReplicaProxy ") + method + " /metrics queue_waiting");
        }

        for (const char* path : {"/router/status", "/status"}) {
            HttpRequest req;
            req.method = "GET";
            req.path = path;
            Sink sink;
            proxy.handle(req, sink);
            check(sink.status == 200, std::string("ReplicaProxy GET ") + path + " status 200");
            check(sink.content_type == "application/json", std::string("ReplicaProxy GET ") + path + " application/json");
            const auto doc = parse_json(sink.body);
            check(doc.find("replicas") && doc.find("replicas")->is_array() && doc.find("replicas")->size() == 2U,
                  std::string("ReplicaProxy GET ") + path + " replicas array");
        }
    }

    // 3. P0.2 normalized status fields, always-on TTFT/latency histograms, and Ollama memory bytes
    {
        observe_disarm();
        GenerationQueue queue;
        ApiConfig config;
        config.model_id = "norm-model";
        config.profile_name = "fast";
        config.reference_class = "EXACT";
        config.stop_tokens = {tok->find("<|im_end|>")};
        config.device_memory_provider = [] {
            DeviceMemoryStatus m;
            m.device_total_bytes = 128ULL * 1024ULL * 1024ULL * 1024ULL;
            m.device_free_bytes = 96ULL * 1024ULL * 1024ULL * 1024ULL;
            m.weights_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
            m.kv_state_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
            m.workspace_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
            m.unified_memory = true;
            return std::optional<DeviceMemoryStatus>(m);
        };
        config.speculation_provider = [] {
            SpeculationStatus sp;
            sp.enabled = true;
            sp.kind = "dspark";
            sp.profile = "fast";
            sp.cycles = 10;
            sp.proposed = 40;
            sp.accepted = 30;
            return std::optional<SpeculationStatus>(sp);
        };
        config.transport_provider = [] {
            TransportStatus tr;
            tr.world = 2;
            tr.rank = 0;
            tr.mode = "tp2";
            tr.link = "usb4gpu";
            tr.peer_responsive = true;
            tr.exchanges = 128;
            tr.bytes_sent = 65536;
            tr.mean_exchange_us = 42.5;
            return std::optional<TransportStatus>(tr);
        };
        ApiService api(config, tok, queue, 8192, false);

        // Run one generation completely unarmed: latency histograms + first_token_ms must populate without observe_arm.
        std::thread worker([&] {
            auto taken = queue.take(true);
            if (!taken) return;
            auto ids = tok->encode("hi", false);
            ids.push_back(tok->find("<|im_end|>"));
            (void)taken->job.on_tokens(ids);
            GenerationStats st;
            st.prompt_tokens = taken->job.prompt.size();
            st.generated_tokens = ids.size();
            st.prefill_ms = 5.0;
            st.decode_ms = 20.0;
            st.first_token_ms = 12.5;
            st.cycles = 2;
            st.proposed = 4;
            st.accepted = 3;
            st.finish = "stop";
            queue.finish(*taken, st);
        });

        HttpRequest post;
        post.method = "POST";
        post.path = "/v1/completions";
        post.body = R"({"prompt":"Hello","max_tokens":4})";
        Sink post_sink;
        api.handle(post, post_sink);
        worker.join();
        check(post_sink.status == 200, "P0.2 unarmed completion succeeded");
        check(!observe_armed(), "P0.2 completion did not arm instrumentation");

        HttpRequest st_req;
        st_req.method = "GET";
        st_req.path = "/api/status";
        Sink st_sink;
        api.handle(st_req, st_sink);
        const auto doc = parse_json(st_sink.body);
        check(doc.find("profile") && doc.find("profile")->as_string() == "fast", "P0.2 status profile");
        check(doc.find("reference_class") && doc.find("reference_class")->as_string() == "EXACT", "P0.2 reference_class");
        check(doc.find("latency") && doc.find("latency")->find("ttft_seconds") &&
              doc.find("latency")->find("ttft_seconds")->find("count")->as_int() == 1,
              "P0.2 unarmed always-on latency.ttft_seconds histogram populated");
        check(doc.find("latency")->find("decode_tokens_per_second") &&
              doc.find("latency")->find("decode_tokens_per_second")->find("count")->as_int() == 1,
              "P0.2 unarmed always-on latency.decode_tokens_per_second histogram populated");
        const auto& rec = doc.find("requests")->as_array().at(0);
        check(rec.find("first_token_ms") && rec.find("first_token_ms")->as_double() == 12.5,
              "P0.2 unarmed ring record keeps engine first_token_ms");
        check(rec.find("mtp_cycles")->as_int() == 2 && rec.find("mtp_proposed")->as_int() == 4 &&
              rec.find("mtp_accepted")->as_int() == 3,
              "P0.2 legacy mtp_* aliases preserved");
        const auto* mem = doc.find("memory");
        check(mem && mem->find("device_total_bytes")->as_int() == static_cast<std::int64_t>(128ULL << 30) &&
              mem->find("device_used_bytes")->as_int() == static_cast<std::int64_t>(32ULL << 30) &&
              mem->find("unified_memory")->as_bool(),
              "P0.2 canonical memory block");
        const auto* spec = doc.find("speculation");
        check(spec && spec->find("enabled")->as_bool() && spec->find("kind")->as_string() == "dspark" &&
              spec->find("acceptance_rate")->as_double() == 0.75,
              "P0.2 canonical speculation block");
        const auto* tr = doc.find("transport");
        check(tr && tr->find("world")->as_int() == 2 && tr->find("link")->as_string() == "usb4gpu" &&
              tr->find("peer_responsive")->as_bool() && tr->find("mean_exchange_us")->as_double() == 42.5,
              "P0.2 canonical transport block");

        // Ollama /api/tags and /api/ps reflect real device memory bytes from device_memory_provider
        HttpRequest tags_req;
        tags_req.method = "GET";
        tags_req.path = "/api/tags";
        Sink tags_sink;
        api.handle(tags_req, tags_sink);
        const auto tags_doc = parse_json(tags_sink.body);
        check(tags_doc.find("models")->as_array().at(0).find("size")->as_int() == static_cast<std::int64_t>(24ULL << 30),
              "P0.2 ollama /api/tags size from device_memory_provider");

        HttpRequest ps_req;
        ps_req.method = "GET";
        ps_req.path = "/api/ps";
        Sink ps_sink;
        api.handle(ps_req, ps_sink);
        const auto ps_doc = parse_json(ps_sink.body);
        check(ps_doc.find("models")->as_array().at(0).find("size_vram")->as_int() == static_cast<std::int64_t>(30ULL << 30),
              "P0.2 ollama /api/ps size_vram from device_memory_provider");

        // Execution identity auto-populates profile when profile_name is empty
        ApiConfig id_cfg;
        id_cfg.model_id = "id-model";
        bind_worker_execution_identity(id_cfg.deployment, "hy4", "sha", "turbo", "kv=bf16");
        ApiService id_api(id_cfg, tok, queue, 4096, false);
        Sink id_sink;
        id_api.handle(st_req, id_sink);
        const auto id_doc = parse_json(id_sink.body);
        check(id_doc.find("profile") && id_doc.find("profile")->as_string() == "turbo",
              "P0.2 profile inferred from execution_identity");

        queue.shutdown();
    }

    // 6. GET /v1/effective-config: authenticated, combines envcfg::registered() and levers::published()
    {
        (void)strix::envcfg::flag("STRIX_TEST_EFFECTIVE_CFG_FLAG", true);
        strix::levers::publish("STRIX_TEST_EFFECTIVE_CFG_LEVER", "1", strix::levers::Source::resolver);

        GenerationQueue queue;
        ApiConfig cfg;
        cfg.model_id = "effective-cfg-model";
        cfg.api_key = "top-secret-key";
        ApiService api(cfg, tiny_tokenizer(), queue, 4096, false);

        // Missing API key -> 401
        {
            HttpRequest req;
            req.method = "GET";
            req.path = "/v1/effective-config";
            Sink sink;
            api.handle(req, sink);
            check(sink.status == 401, "effective-config rejects missing API key with 401");
        }
        // Wrong API key -> 401
        {
            HttpRequest req;
            req.method = "GET";
            req.path = "/v1/effective-config";
            req.headers.emplace_back("authorization", "Bearer wrong-key");
            Sink sink;
            api.handle(req, sink);
            check(sink.status == 401, "effective-config rejects wrong API key with 401");
        }
        // Valid Bearer API key -> 200 with combined envcfg + levers JSON
        {
            HttpRequest req;
            req.method = "GET";
            req.path = "/v1/effective-config";
            req.headers.emplace_back("authorization", "Bearer top-secret-key");
            Sink sink;
            api.handle(req, sink);
            check(sink.status == 200, "effective-config returns 200 with Bearer auth");
            check(sink.content_type == "application/json", "effective-config returns application/json");
            const auto doc = parse_json(sink.body);
            check(doc.find("object") && doc.find("object")->as_string() == "strix.effective_config",
                  "effective-config object field");
            check(doc.find("version") && doc.find("version")->as_int() == 1,
                  "effective-config version field");
            const auto* env_obj = doc.find("env");
            const auto* flag_row = env_obj ? env_obj->find("STRIX_TEST_EFFECTIVE_CFG_FLAG") : nullptr;
            check(flag_row && flag_row->find("value") && flag_row->find("value")->as_string() == "1",
                  "effective-config exposes registered envcfg flag");
            const auto* levers_obj = doc.find("levers");
            const auto* lever_row = levers_obj ? levers_obj->find("STRIX_TEST_EFFECTIVE_CFG_LEVER") : nullptr;
            check(lever_row && lever_row->find("value") && lever_row->find("value")->as_string() == "1" &&
                      lever_row->find("source") && lever_row->find("source")->as_string() == "resolver",
                  "effective-config exposes published lever");
            const auto* eff_obj = doc.find("effective");
            check(eff_obj && eff_obj->find("STRIX_TEST_EFFECTIVE_CFG_FLAG") &&
                      eff_obj->find("STRIX_TEST_EFFECTIVE_CFG_FLAG")->as_string() == "1" &&
                      eff_obj->find("STRIX_TEST_EFFECTIVE_CFG_LEVER") &&
                      eff_obj->find("STRIX_TEST_EFFECTIVE_CFG_LEVER")->as_string() == "1",
                  "effective-config effective map combines envcfg and levers");
        }
        // Valid x-api-key header -> 200
        {
            HttpRequest req;
            req.method = "GET";
            req.path = "/v1/effective-config";
            req.headers.emplace_back("x-api-key", "top-secret-key");
            Sink sink;
            api.handle(req, sink);
            check(sink.status == 200, "effective-config accepts x-api-key header");
        }
        // POST -> 405
        {
            HttpRequest req;
            req.method = "POST";
            req.path = "/v1/effective-config";
            req.headers.emplace_back("authorization", "Bearer top-secret-key");
            req.body = "{}";
            Sink sink;
            api.handle(req, sink);
            check(sink.status == 405, "effective-config rejects POST with 405");
        }
        queue.shutdown();
    }

    std::cout << "serve dashboard tests: failures=" << failures << '\n';
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << "serve dashboard tests: " << e.what() << '\n';
    return 1;
}
