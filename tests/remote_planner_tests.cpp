#include "strix/serve/remote_planner.hpp"
#include "strix/serve/json.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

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

} // namespace

int main() {
    test_is_safe_planner_url();
    test_build_request_json();
    test_parse_response();
    test_call_remote_planner_mock();
    std::cout << "remote_planner_tests: ALL PASSED\n";
    return 0;
}
