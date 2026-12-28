#include "strix/serve/remote_planner.hpp"
#include "strix/serve/json.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

using namespace strix::serve;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        throw std::runtime_error(msg);
    }
}

void test_is_safe_planner_url() {
    // Valid http:// and https:// LAN IPs, hostnames, IPv6, and paths.
    check(is_safe_planner_url("http://192.168.1.50:8080/v1/chat/completions"), "valid IPv4 http URL");
    check(is_safe_planner_url("http://10.0.0.12:8000/v1/chat/completions"), "valid 10.x LAN IP");
    check(is_safe_planner_url("https://rtx-pro-6000.local:8443/v1/chat/completions"), "valid https hostname URL");
    check(is_safe_planner_url("http://localhost:11434/v1/chat/completions"), "valid localhost URL");
    check(is_safe_planner_url("http://[::1]:8080/v1/chat/completions"), "valid IPv6 literal URL");
    check(is_safe_planner_url("https://planner.internal/v1/chat/completions"), "valid https default port");

    // Reject non-http(s) schemes.
    check(!is_safe_planner_url(""), "reject empty URL");
    check(!is_safe_planner_url("file:///etc/passwd"), "reject file:// scheme");
    check(!is_safe_planner_url("ftp://192.168.1.50/v1"), "reject ftp:// scheme");
    check(!is_safe_planner_url("gopher://127.0.0.1:70/"), "reject gopher:// scheme");
    check(!is_safe_planner_url("HTTP://127.0.0.1:8080/v1"), "reject uppercase scheme");

    // Reject empty or malformed hosts / userinfo.
    check(!is_safe_planner_url("http://"), "reject empty host");
    check(!is_safe_planner_url("https:///v1/chat/completions"), "reject missing host before path");
    check(!is_safe_planner_url("http://:8080/v1/chat/completions"), "reject empty host with port");
    check(!is_safe_planner_url("http://[]/v1/chat/completions"), "reject empty IPv6 brackets");
    check(!is_safe_planner_url("http://user:pass@127.0.0.1:8080/v1"), "reject userinfo");
    check(!is_safe_planner_url("http://127.0.0.1:abc/v1"), "reject non-numeric port");
    check(!is_safe_planner_url("http://127.0.0.1:/v1"), "reject empty port after colon");

    // Reject whitespace, control chars, and shell metacharacters.
    check(!is_safe_planner_url("http://127.0.0.1:8080/v1 chat"), "reject space");
    check(!is_safe_planner_url("http://127.0.0.1:8080/v1\n"), "reject newline");
    check(!is_safe_planner_url("http://127.0.0.1:8080/v1\t"), "reject tab");
    check(!is_safe_planner_url("http://127.0.0.1:8080/v1;id"), "reject semicolon");
    check(!is_safe_planner_url("http://127.0.0.1:8080/v1|cat"), "reject pipe");
    check(!is_safe_planner_url("http://127.0.0.1:8080/v1&id"), "reject ampersand");
    check(!is_safe_planner_url("http://127.0.0.1:8080/$(whoami)"), "reject command substitution");
    check(!is_safe_planner_url("http://127.0.0.1:8080/`id`"), "reject backticks");
    check(!is_safe_planner_url("http://127.0.0.1:8080/\"quoted\""), "reject double quotes");
    check(!is_safe_planner_url("http://127.0.0.1:8080/'quoted'"), "reject single quotes");
    check(!is_safe_planner_url("http://127.0.0.1:8080/a\\b"), "reject backslash");
    check(!is_safe_planner_url("http://127.0.0.1:8080/a>b"), "reject redirect");
    check(!is_safe_planner_url("http://127.0.0.1:8080/a*b"), "reject glob");
}

void test_loopback_and_api_planner_url_validation() {
    // Loopback URLs accepted by is_loopback_planner_url
    check(is_loopback_planner_url("http://127.0.0.1:8080/v1/chat/completions"), "127.0.0.1 loopback");
    check(is_loopback_planner_url("http://127.255.0.1:8080/v1/chat/completions"), "127.x.y.z loopback");
    check(is_loopback_planner_url("http://localhost:8080/v1/chat/completions"), "localhost loopback");
    check(is_loopback_planner_url("http://LOCALHOST:8080/v1/chat/completions"), "LOCALHOST loopback");
    check(is_loopback_planner_url("http://[::1]:8080/v1/chat/completions"), "IPv6 ::1 loopback");
    check(is_loopback_planner_url("http://[0:0:0:0:0:0:0:1]:8080/v1/chat/completions"), "IPv6 full ::1 loopback");

    // Non-loopback / SSRF / ambiguous tricks rejected by is_loopback_planner_url
    check(!is_loopback_planner_url("http://192.168.1.50:8080/v1/chat/completions"), "LAN IP not loopback");
    check(!is_loopback_planner_url("http://169.254.169.254/latest/meta-data"), "link-local metadata not loopback");
    check(!is_loopback_planner_url("http://0.0.0.0:8080/v1/chat/completions"), "0.0.0.0 not loopback");
    check(!is_loopback_planner_url("http://127.1:8080/v1/chat/completions"), "short IPv4 not loopback");
    check(!is_loopback_planner_url("http://0177.0.0.1:8080/v1/chat/completions"), "octal IPv4 not loopback");
    check(!is_loopback_planner_url("http://127.0.0.01:8080/v1/chat/completions"), "leading zero octet not loopback");
    check(!is_loopback_planner_url("http://127.0.0.1.evil.com:8080/v1"), "spoofed IPv4 suffix not loopback");
    check(!is_loopback_planner_url("http://localhost.evil.com:8080/v1"), "spoofed localhost suffix not loopback");
    check(!is_loopback_planner_url("http://[fe80::1]:8080/v1"), "IPv6 link-local not loopback");

    // validate_api_planner_url: loopback http:// allowed by default
    check(validate_api_planner_url("http://127.0.0.1:8080/v1/chat/completions").empty(), "loopback http valid");
    check(validate_api_planner_url("http://localhost:11434/v1/chat/completions").empty(), "localhost http valid");
    check(validate_api_planner_url("http://[::1]:8080/v1/chat/completions").empty(), "ipv6 loopback http valid");

    // Reject https:// explicitly (even on loopback or with allow_remote=true)
    {
        const std::string err = validate_api_planner_url("https://127.0.0.1:8443/v1/chat/completions", true);
        check(!err.empty() && err.find("https://") != std::string::npos, "reject https:// with explicit message");
    }

    // Reject invalid schemes / unsafe chars / bad ports
    check(!validate_api_planner_url("file:///etc/passwd", true).empty(), "reject file://");
    check(!validate_api_planner_url("http://127.0.0.1:99999/v1/chat/completions", true).empty(), "reject port > 65535");
    check(!validate_api_planner_url("http://127.0.0.1:0/v1/chat/completions", true).empty(), "reject port 0");
    check(!validate_api_planner_url("http://127.0.0.1:8080/v1;id", true).empty(), "reject shell metachar");

    // SSRF guard: non-loopback rejected unless allow_remote or matching configured_planner_url
    {
        const std::string lan = "http://192.168.1.50:8080/v1/chat/completions";
        const std::string err = validate_api_planner_url(lan, false, {});
        check(!err.empty() && err.find("loopback") != std::string::npos &&
              err.find("STRIX_ALLOW_REMOTE_PLANNER=1") != std::string::npos &&
              err.find("STRIX_PLANNER_URL") != std::string::npos &&
              err.find("--allow-remote-planner") == std::string::npos &&
              err.find("--planner-url") == std::string::npos,
              "non-loopback rejected without opt-in and names env controls without DS41-only CLI flags");
        check(validate_api_planner_url(lan, true, {}).empty(), "non-loopback allowed with allow_remote=true");
        check(validate_api_planner_url(lan, false, lan).empty(), "non-loopback allowed when matching configured URL");
        check(!validate_api_planner_url(lan, false, "http://192.168.1.99:8080/v1/chat/completions").empty(),
              "non-loopback rejected when configured URL differs");
    }
}

void test_build_request_json() {
    RemotePlannerConfig cfg;
    cfg.url = "http://192.168.1.50:8080/v1/chat/completions";
    cfg.model = "qwen4-35b-a3b";
    cfg.max_tokens = 2048;
    cfg.timeout_ms = 45000;

    const std::string body = build_remote_planner_request_json(
        cfg,
        "Build a \"hello\"\nworld module",
        "Emit strix-sot-plan/v2 (SEQ/LIST/CODE ... END) only.");

    const Json parsed = parse_json(body);
    check(parsed.is_object(), "request root must be object");

    const Json* model = parsed.find("model");
    check(model && model->is_string() && model->as_string() == "qwen4-35b-a3b", "model matches");

    const Json* max_tokens = parsed.find("max_tokens");
    check(max_tokens && max_tokens->is_number() && max_tokens->as_int() == 2048, "max_tokens matches");

    const Json* temp = parsed.find("temperature");
    check(temp && temp->is_number() && std::abs(temp->as_double() - 0.0) < 1e-9, "temperature is 0.0");

    const Json* stream = parsed.find("stream");
    check(stream && stream->is_bool() && !stream->as_bool(), "stream is false");

    const Json* messages = parsed.find("messages");
    check(messages && messages->is_array() && messages->as_array().size() == 2, "2 messages (system + user)");
    const auto& msgs = messages->as_array();
    check(msgs[0].find("role")->as_string() == "system", "first message role is system");
    check(msgs[0].find("content")->as_string() == "Emit strix-sot-plan/v2 (SEQ/LIST/CODE ... END) only.", "system content matches");
    check(msgs[1].find("role")->as_string() == "user", "second message role is user");
    check(msgs[1].find("content")->as_string() == "Build a \"hello\"\nworld module", "user content escaped & roundtripped");

    // Empty planner_prompt should omit the system message.
    const std::string body_no_sys = build_remote_planner_request_json(cfg, "Only user prompt", "");
    const Json parsed_no_sys = parse_json(body_no_sys);
    const Json* msgs_no_sys = parsed_no_sys.find("messages");
    check(msgs_no_sys && msgs_no_sys->is_array() && msgs_no_sys->as_array().size() == 1, "1 message when planner_prompt empty");
    check(msgs_no_sys->as_array()[0].find("role")->as_string() == "user", "single message role is user");
}

void test_parse_response() {
    // 1. Valid CODE plan
    {
        const std::string resp =
            R"({"id":"chatcmpl-1","choices":[{"index":0,"message":{"role":"assistant","content":"CODE: @@FILE src/a.cpp\nCODE: @@FILE src/b.cpp\nEND"}}],"usage":{"prompt_tokens":120,"completion_tokens":42}})";
        const RemotePlannerResult res = parse_remote_planner_response(resp);
        check(res.ok, "CODE response ok");
        check(res.error.empty(), "CODE response no error");
        check(res.content == "CODE: @@FILE src/a.cpp\nCODE: @@FILE src/b.cpp\nEND", "CODE content matches");
        check(res.completion_tokens == 42, "CODE completion_tokens matches");
    }

    // 2. Valid LIST plan
    {
        const std::string resp =
            R"({"choices":[{"message":{"content":"LIST: Item one\nLIST: Item two\nEND"}}],"usage":{"completion_tokens":19}})";
        const RemotePlannerResult res = parse_remote_planner_response(resp);
        check(res.ok, "LIST response ok");
        check(res.content == "LIST: Item one\nLIST: Item two\nEND", "LIST content matches");
        check(res.completion_tokens == 19, "LIST completion_tokens matches");
    }

    // 3. Valid SEQ plan without usage block
    {
        const std::string resp =
            R"({"choices":[{"message":{"content":"SEQ: Step 1\nEND"}}]})";
        const RemotePlannerResult res = parse_remote_planner_response(resp);
        check(res.ok, "SEQ response ok without usage");
        check(res.content == "SEQ: Step 1\nEND", "SEQ content matches");
        check(res.completion_tokens == 0, "SEQ completion_tokens defaults to 0");
    }

    // 4. API error object
    {
        const std::string resp =
            R"({"error":{"message":"model 'missing' not found","type":"invalid_request_error","code":404}})";
        const RemotePlannerResult res = parse_remote_planner_response(resp);
        check(!res.ok, "API error object not ok");
        check(res.error.find("model 'missing' not found") != std::string::npos, "API error message extracted");
    }

    // 5. Malformed JSON
    {
        const RemotePlannerResult res = parse_remote_planner_response("{not valid json");
        check(!res.ok, "malformed JSON not ok");
        check(res.error.find("invalid JSON") != std::string::npos, "malformed JSON error reported");
    }

    // 6. Empty response / missing choices / empty content
    {
        const RemotePlannerResult empty_resp = parse_remote_planner_response("");
        check(!empty_resp.ok, "empty response not ok");

        const RemotePlannerResult no_choices = parse_remote_planner_response(R"({"choices":[]})");
        check(!no_choices.ok, "empty choices not ok");

        const RemotePlannerResult empty_content = parse_remote_planner_response(R"({"choices":[{"message":{"content":""}}]})");
        check(!empty_content.ok, "empty content not ok");
        check(empty_content.error.find("empty content") != std::string::npos, "empty content error message");
    }
}

void test_call_remote_planner_mock() {
    RemotePlannerConfig cfg;
    cfg.url = "http://192.168.1.60:8080/v1/chat/completions";
    cfg.model = "nemochonk-nano-95b";
    cfg.max_tokens = 1024;
    cfg.timeout_ms = 30000;

    // 1. Success path with mock HttpPostFn
    {
        std::string captured_url;
        std::string captured_body;
        std::uint32_t captured_timeout = 0;

        HttpPostFn mock_ok = [&](std::string_view url, std::string_view body, std::uint32_t timeout_ms,
                                 std::string& response, std::string& error) -> bool {
            captured_url = std::string(url);
            captured_body = std::string(body);
            captured_timeout = timeout_ms;
            error.clear();
            response = R"({"choices":[{"message":{"content":"CODE: @@FILE main.py\nEND"}}],"usage":{"completion_tokens":11}})";
            return true;
        };

        const RemotePlannerResult res = call_remote_planner(cfg, "Write main.py", "Plan only", mock_ok);
        check(res.ok, "mock success ok");
        check(res.content == "CODE: @@FILE main.py\nEND", "mock success content");
        check(res.completion_tokens == 11, "mock success tokens");
        check(res.elapsed_ms >= 0.0, "elapsed_ms non-negative");
        check(captured_url == cfg.url, "captured URL matches");
        check(captured_timeout == 30000, "captured timeout matches");
        const Json req = parse_json(captured_body);
        check(req.find("model")->as_string() == "nemochonk-nano-95b", "captured request model matches");
    }

    // 2. HTTP error path
    {
        HttpPostFn mock_http_err = [](std::string_view, std::string_view, std::uint32_t,
                                      std::string& response, std::string& error) -> bool {
            response = R"({"error":{"message":"backend overloaded"}})";
            error = "curl failed with exit code 22: HTTP 503";
            return false;
        };

        const RemotePlannerResult res = call_remote_planner(cfg, "Write main.py", "Plan only", mock_http_err);
        check(!res.ok, "mock HTTP error not ok");
        check(res.error.find("HTTP 503") != std::string::npos, "HTTP error includes transport error");
        check(res.error.find("backend overloaded") != std::string::npos, "HTTP error includes API error body");
    }

    // 3. Empty content path
    {
        HttpPostFn mock_empty = [](std::string_view, std::string_view, std::uint32_t,
                                   std::string& response, std::string& error) -> bool {
            error.clear();
            response = R"({"choices":[{"message":{"content":""}}],"usage":{"completion_tokens":0}})";
            return true;
        };

        const RemotePlannerResult res = call_remote_planner(cfg, "Write main.py", "Plan only", mock_empty);
        check(!res.ok, "mock empty content not ok");
        check(res.error.find("empty content") != std::string::npos, "empty content error reported");
    }

    // 4. Unsafe URL rejected before calling transport
    {
        bool called = false;
        HttpPostFn should_not_run = [&](std::string_view, std::string_view, std::uint32_t,
                                        std::string&, std::string&) -> bool {
            called = true;
            return true;
        };
        RemotePlannerConfig bad_cfg = cfg;
        bad_cfg.url = "file:///etc/passwd";
        const RemotePlannerResult res = call_remote_planner(bad_cfg, "Write main.py", "Plan only", should_not_run);
        check(!res.ok, "unsafe URL fails");
        check(!called, "transport not invoked on unsafe URL");
    }
}

#if defined(_WIN32)
using TestSocket = SOCKET;
constexpr TestSocket kInvalidTestSocket = INVALID_SOCKET;
void close_test_socket(TestSocket s) { closesocket(s); }
bool init_test_sockets() {
    static const bool ok = [] { WSADATA d{}; return WSAStartup(MAKEWORD(2, 2), &d) == 0; }();
    return ok;
}
#else
using TestSocket = int;
constexpr TestSocket kInvalidTestSocket = -1;
void close_test_socket(TestSocket s) { ::close(s); }
bool init_test_sockets() { return true; }
#endif

struct OneShotHttpServer {
    TestSocket listen_fd = kInvalidTestSocket;
    std::uint16_t port = 0;
    std::thread worker;
    std::string received_request;
    std::atomic<bool> stop_sleep{false};

    OneShotHttpServer(std::string raw_response, int delay_ms = 0) {
        check(init_test_sockets(), "init test sockets");
        listen_fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        check(listen_fd != kInvalidTestSocket, "create listen socket");

        int reuse = 1;
        (void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        check(::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0, "bind loopback");
        check(::listen(listen_fd, 4) == 0, "listen loopback");

        socklen_t len = sizeof(addr);
        check(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0, "getsockname");
        port = ntohs(addr.sin_port);

        worker = std::thread([this, resp = std::move(raw_response), delay_ms]() {
            TestSocket client = ::accept(listen_fd, nullptr, nullptr);
            if (client == kInvalidTestSocket) return;

            std::string req;
            char buf[4096];
            std::size_t header_end = std::string::npos;
            std::size_t content_len = 0;
            for (;;) {
                const auto n = ::recv(client, buf, sizeof(buf), 0);
                if (n <= 0) break;
                req.append(buf, static_cast<std::size_t>(n));
                if (header_end == std::string::npos) {
                    header_end = req.find("\r\n\r\n");
                    if (header_end != std::string::npos) {
                        const std::string hdrs = req.substr(0, header_end);
                        const auto pos = hdrs.find("Content-Length:");
                        if (pos != std::string::npos) {
                            content_len = static_cast<std::size_t>(std::stoul(hdrs.substr(pos + 15)));
                        }
                    }
                }
                if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) {
                    break;
                }
            }
            received_request = std::move(req);

            if (delay_ms > 0) {
                const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(delay_ms);
                while (!stop_sleep.load() && std::chrono::steady_clock::now() < until) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
            if (!resp.empty()) {
                std::size_t sent = 0;
                while (sent < resp.size()) {
                    const auto n = ::send(client, resp.data() + sent, static_cast<int>(resp.size() - sent), 0);
                    if (n <= 0) break;
                    sent += static_cast<std::size_t>(n);
                }
            }
            close_test_socket(client);
        });
    }

    ~OneShotHttpServer() {
        stop_sleep.store(true);
        if (listen_fd != kInvalidTestSocket) {
            close_test_socket(listen_fd);
            listen_fd = kInvalidTestSocket;
        }
        if (worker.joinable()) worker.join();
    }
};

void test_default_inprocess_http_transport() {
    // 1. https:// returns explicit diagnostic without spawning any subprocess
    {
        RemotePlannerConfig cfg;
        cfg.url = "https://127.0.0.1:8443/v1/chat/completions";
        cfg.model = "qwen4-35b";
        cfg.timeout_ms = 2000;
        const RemotePlannerResult res = call_remote_planner(cfg, "Hello", "Plan");
        check(!res.ok, "https:// rejected by default in-process HTTP client");
        check(res.error.find("https://") != std::string::npos, "https:// error mentions https://");
        check(res.error.find("TLS") != std::string::npos, "https:// error mentions TLS");
    }

    // 2. Out-of-range port rejected cleanly
    {
        RemotePlannerConfig cfg;
        cfg.url = "http://127.0.0.1:99999/v1/chat/completions";
        cfg.model = "qwen4-35b";
        cfg.timeout_ms = 2000;
        const RemotePlannerResult res = call_remote_planner(cfg, "Hello", "Plan");
        check(!res.ok, "out-of-range port rejected");
        check(res.error.find("port") != std::string::npos, "invalid port error reported");
    }

    // 3. Real loopback 200 OK exchange
    {
        const std::string body =
            R"({"choices":[{"message":{"content":"CODE: @@FILE app.cpp\nEND"}}],"usage":{"completion_tokens":17}})";
        const std::string raw =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body;
        OneShotHttpServer srv(raw);

        RemotePlannerConfig cfg;
        cfg.url = "http://127.0.0.1:" + std::to_string(srv.port) + "/v1/chat/completions";
        cfg.model = "qwen4-35b";
        cfg.max_tokens = 512;
        cfg.timeout_ms = 5000;

        const RemotePlannerResult res = call_remote_planner(cfg, "Build app.cpp", "Plan only");
        srv.worker.join();

        check(res.ok, "loopback 200 OK succeeds");
        check(res.content == "CODE: @@FILE app.cpp\nEND", "loopback 200 content matches");
        check(res.completion_tokens == 17, "loopback 200 completion_tokens matches");
        check(srv.received_request.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"), "loopback POST target");
        check(srv.received_request.find("Content-Type: application/json\r\n") != std::string::npos, "Content-Type header sent");
        const auto sep = srv.received_request.find("\r\n\r\n");
        check(sep != std::string::npos, "request has header/body separator");
        const Json req_json = parse_json(srv.received_request.substr(sep + 4));
        check(req_json.find("model")->as_string() == "qwen4-35b", "loopback request model matches");
    }

    // 4. Real loopback 503 with API error JSON body
    {
        const std::string body = R"({"error":{"message":"planner busy"}})";
        const std::string raw =
            "HTTP/1.1 503 Service Unavailable\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body;
        OneShotHttpServer srv(raw);

        RemotePlannerConfig cfg;
        cfg.url = "http://127.0.0.1:" + std::to_string(srv.port) + "/v1/chat/completions";
        cfg.model = "qwen4-35b";
        cfg.timeout_ms = 5000;

        const RemotePlannerResult res = call_remote_planner(cfg, "Build app.cpp", "Plan only");
        srv.worker.join();

        check(!res.ok, "loopback 503 fails");
        check(res.error.find("HTTP 503") != std::string::npos, "loopback 503 status reported");
        check(res.error.find("planner busy") != std::string::npos, "loopback 503 API error extracted");
    }

    // 5. Real loopback timeout enforcement
    {
        OneShotHttpServer srv("", /*delay_ms=*/3000);

        RemotePlannerConfig cfg;
        cfg.url = "http://127.0.0.1:" + std::to_string(srv.port) + "/v1/chat/completions";
        cfg.model = "qwen4-35b";
        cfg.timeout_ms = 250;

        const RemotePlannerResult res = call_remote_planner(cfg, "Build app.cpp", "Plan only");
        srv.stop_sleep.store(true);
        srv.worker.join();

        check(!res.ok, "loopback timeout fails");
        check(res.error.find("timed out") != std::string::npos, "loopback timeout error message");
    }
}

} // namespace

int main() {
    test_is_safe_planner_url();
    test_loopback_and_api_planner_url_validation();
    test_build_request_json();
    test_parse_response();
    test_call_remote_planner_mock();
    test_default_inprocess_http_transport();
    std::cout << "remote_planner_tests: ALL PASSED\n";
    return 0;
}
