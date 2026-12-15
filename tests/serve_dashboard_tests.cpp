// Embedded web dashboard (GET /, GET /dashboard, GET /status) in ApiService and ReplicaProxy (host-only).
#include "strix/serve/api.hpp"
#include "strix/serve/dashboard_html.hpp"
#include "strix/serve/replica_proxy.hpp"

#include <iostream>
#include <string>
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

    std::cout << "serve dashboard tests: failures=" << failures << '\n';
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << "serve dashboard tests: " << e.what() << '\n';
    return 1;
}
