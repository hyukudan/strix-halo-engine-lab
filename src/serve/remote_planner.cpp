#include "strix/serve/remote_planner.hpp"
#include "strix/serve/http_client.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {
namespace {

bool parse_planner_http_url(
    std::string_view url,
    std::string& host,
    std::uint16_t& port,
    std::string& target,
    std::string& error) {
    const std::size_t hash = url.find('#');
    if (hash != std::string_view::npos) {
        url = url.substr(0, hash);
    }

    std::string normalized(url);
    constexpr std::size_t kHttpSchemeLen = 7; // "http://"
    const std::size_t first_slash = normalized.find('/', kHttpSchemeLen);
    const std::size_t first_query = normalized.find('?', kHttpSchemeLen);
    if (first_query != std::string::npos &&
        (first_slash == std::string::npos || first_query < first_slash)) {
        normalized.insert(first_query, 1, '/');
    }

    HttpUrl parsed;
    try {
        parsed = parse_http_url(normalized);
    } catch (const std::invalid_argument& e) {
        error = std::string("invalid remote planner URL: ") + e.what();
        return false;
    }

    std::uint32_t port_num = 0;
    const auto [ptr, ec] = std::from_chars(
        parsed.port.data(), parsed.port.data() + parsed.port.size(), port_num);
    if (ec != std::errc{} || ptr != parsed.port.data() + parsed.port.size() ||
        port_num == 0 || port_num > 65535u) {
        error = "invalid port in remote planner URL";
        return false;
    }

    host = std::move(parsed.host);
    port = static_cast<std::uint16_t>(port_num);
    target = parsed.path.empty() ? std::string("/") : std::move(parsed.path);
    return true;
}

bool default_http_post(
    std::string_view url,
    std::string_view body,
    std::uint32_t timeout_ms,
    std::string& response,
    std::string& error) {
    response.clear();
    error.clear();

    if (!is_safe_planner_url(url)) {
        error = "refusing unsafe remote planner URL";
        return false;
    }
    if (url.starts_with("https://")) {
        error = "remote planner default HTTP client does not support https:// (TLS); "
                "use an http:// endpoint or provide a custom HttpPostFn";
        return false;
    }

    HttpClientRequest req;
    if (!parse_planner_http_url(url, req.host, req.port, req.target, error)) {
        return false;
    }

    const std::uint32_t effective_timeout_ms = timeout_ms > 0 ? timeout_ms : 60000u;
    const int max_int = (std::numeric_limits<int>::max)();
    const int clamped_timeout_ms = static_cast<int>(
        std::min<std::uint32_t>(effective_timeout_ms, static_cast<std::uint32_t>(max_int)));

    req.method = "POST";
    req.headers = {
        {"Content-Type", "application/json"},
        {"Accept", "application/json"},
    };
    req.body = body;
    req.connect_timeout_ms = std::min(clamped_timeout_ms, 10000);
    req.idle_timeout_ms = clamped_timeout_ms;

    constexpr std::uint64_t kMaxResponseBytes = 16ULL << 20U;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(effective_timeout_ms);
    bool timed_out = false;
    bool body_too_large = false;

    HttpClientSink sink;
    sink.on_data = [&](std::string_view chunk) {
        if (response.size() + chunk.size() > kMaxResponseBytes) {
            body_too_large = true;
            return false;
        }
        response.append(chunk);
        return true;
    };
    sink.cancelled = [&]() {
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            return true;
        }
        return false;
    };

    const HttpClientResult http_res = http_exchange(req, sink);
    if (!http_res.ok) {
        if (timed_out) {
            error = "remote planner HTTP request timed out";
        } else if (body_too_large) {
            error = "remote planner HTTP response exceeded size limit";
        } else if (!http_res.error.empty()) {
            error = "remote planner HTTP request failed: " + http_res.error;
        } else {
            error = "remote planner HTTP request failed";
        }
        return false;
    }

    if (http_res.head.status < 200 || http_res.head.status >= 300) {
        error = "remote planner HTTP " + std::to_string(http_res.head.status);
        return false;
    }
    return true;
}

std::string extract_api_error(const Json& err_val) {
    if (err_val.is_string()) {
        return err_val.as_string();
    }
    if (err_val.is_object()) {
        if (const Json* msg = err_val.find("message"); msg && msg->is_string() && !msg->as_string().empty()) {
            return msg->as_string();
        }
        if (const Json* type = err_val.find("type"); type && type->is_string() && !type->as_string().empty()) {
            return type->as_string();
        }
    }
    return err_val.dump();
}

} // namespace

bool is_safe_planner_url(std::string_view url) noexcept {
    std::string_view rest;
    if (url.starts_with("https://")) {
        rest = url.substr(8);
    } else if (url.starts_with("http://")) {
        rest = url.substr(7);
    } else {
        return false;
    }
    if (rest.empty()) return false;

    // Extract authority before path/query/fragment.
    const std::size_t auth_end = rest.find_first_of("/?#");
    const std::string_view authority = auth_end == std::string_view::npos ? rest : rest.substr(0, auth_end);
    if (authority.empty()) return false;

    // Reject userinfo '@' and empty host forms such as ":8080" or "[]".
    if (authority.find('@') != std::string_view::npos) return false;
    if (authority.front() == '[') {
        const std::size_t close_bracket = authority.find(']');
        if (close_bracket == std::string_view::npos || close_bracket <= 1) return false;
        const std::string_view after_bracket = authority.substr(close_bracket + 1);
        if (!after_bracket.empty()) {
            if (after_bracket.front() != ':' || after_bracket.size() == 1) return false;
            for (std::size_t i = 1; i < after_bracket.size(); ++i) {
                if (after_bracket[i] < '0' || after_bracket[i] > '9') return false;
            }
        }
    } else {
        const std::size_t colon = authority.find(':');
        const std::string_view host = colon == std::string_view::npos ? authority : authority.substr(0, colon);
        if (host.empty()) return false;
        if (colon != std::string_view::npos) {
            const std::string_view port = authority.substr(colon + 1);
            if (port.empty()) return false;
            for (char c : port) {
                if (c < '0' || c > '9') return false;
            }
        }
    }

    for (char ch : url) {
        const auto c = static_cast<unsigned char>(ch);
        if (c <= 0x20u || c >= 0x7fu) return false;
        switch (static_cast<char>(c)) {
            case ';':
            case '|':
            case '&':
            case '`':
            case '$':
            case '<':
            case '>':
            case '(':
            case ')':
            case '{':
            case '}':
            case '\'':
            case '"':
            case '\\':
            case '*':
            case '!':
            case '^':
                return false;
            default:
                break;
        }
    }
    return true;
}

namespace {

bool is_loopback_ipv4(std::string_view host) noexcept {
    std::size_t pos = 0;
    for (int octet_idx = 0; octet_idx < 4; ++octet_idx) {
        if (pos >= host.size()) return false;
        const std::size_t dot = host.find('.', pos);
        if ((octet_idx < 3 && dot == std::string_view::npos) ||
            (octet_idx == 3 && dot != std::string_view::npos)) {
            return false;
        }
        const std::string_view part = dot == std::string_view::npos
            ? host.substr(pos)
            : host.substr(pos, dot - pos);
        if (part.empty() || part.size() > 3) return false;
        // Reject leading zeros (e.g. octal forms like 0177.0.0.1).
        if (part.size() > 1 && part.front() == '0') return false;
        std::uint32_t val = 0;
        for (char c : part) {
            if (c < '0' || c > '9') return false;
            val = val * 10u + static_cast<std::uint32_t>(c - '0');
        }
        if (val > 255u) return false;
        if (octet_idx == 0 && val != 127u) return false;
        pos = dot == std::string_view::npos ? host.size() : dot + 1;
    }
    return true;
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

} // namespace

bool is_loopback_planner_url(std::string_view url) noexcept {
    if (!is_safe_planner_url(url)) return false;
    const std::string_view rest = url.starts_with("https://") ? url.substr(8) : url.substr(7);
    const std::size_t auth_end = rest.find_first_of("/?#");
    const std::string_view authority = auth_end == std::string_view::npos ? rest : rest.substr(0, auth_end);
    if (authority.empty()) return false;

    if (authority.front() == '[') {
        const std::size_t close_bracket = authority.find(']');
        if (close_bracket == std::string_view::npos || close_bracket <= 1) return false;
        const std::string_view host = authority.substr(1, close_bracket - 1);
        return host == "::1" || host == "0:0:0:0:0:0:0:1";
    }

    const std::size_t colon = authority.find(':');
    const std::string_view host = colon == std::string_view::npos ? authority : authority.substr(0, colon);
    return ascii_iequals(host, "localhost") || is_loopback_ipv4(host);
}

std::string validate_api_planner_url(
    std::string_view url,
    bool allow_remote,
    std::string_view configured_planner_url) {
    if (url.empty()) {
        return "expected non-empty string";
    }
    if (url.starts_with("https://")) {
        return "remote planner default HTTP client does not support https:// (TLS); use an http:// endpoint";
    }
    if (!is_safe_planner_url(url)) {
        return "invalid or unsafe planner_url; expected a valid http:// URL";
    }
    std::string host;
    std::uint16_t port = 0;
    std::string target;
    std::string parse_err;
    if (!parse_planner_http_url(url, host, port, target, parse_err)) {
        return parse_err;
    }
    if (!allow_remote &&
        (configured_planner_url.empty() || url != configured_planner_url) &&
        !is_loopback_planner_url(url)) {
        return "non-loopback planner_url requires explicit server-side opt-in "
               "(STRIX_ALLOW_REMOTE_PLANNER=1 / allow_remote_planner) "
               "or a matching configured planner_url (STRIX_PLANNER_URL)";
    }
    return {};
}

std::string build_remote_planner_request_json(
    const RemotePlannerConfig& cfg,
    std::string_view user_prompt,
    std::string_view planner_prompt) {
    Json messages = Json::array();
    if (!planner_prompt.empty()) {
        Json sys_msg = Json::object();
        sys_msg.set("role", "system");
        sys_msg.set("content", planner_prompt);
        messages.push(std::move(sys_msg));
    }
    {
        Json user_msg = Json::object();
        user_msg.set("role", "user");
        user_msg.set("content", user_prompt);
        messages.push(std::move(user_msg));
    }

    Json root = Json::object();
    root.set("model", cfg.model);
    root.set("messages", std::move(messages));
    root.set("max_tokens", static_cast<std::uint64_t>(cfg.max_tokens));
    root.set("temperature", Json::number_text("0.0"));
    root.set("stream", false);
    return root.dump();
}

RemotePlannerResult parse_remote_planner_response(std::string_view response_json) {
    RemotePlannerResult res;
    if (response_json.empty()) {
        res.error = "empty remote planner response";
        return res;
    }

    Json root;
    try {
        root = parse_request_json(response_json);
    } catch (const std::exception& e) {
        res.error = std::string("invalid JSON in remote planner response: ") + e.what();
        return res;
    }

    if (!root.is_object()) {
        res.error = "remote planner response must be a JSON object";
        return res;
    }

    if (const Json* err_val = root.find("error"); err_val && !err_val->is_null()) {
        res.error = "remote planner API error: " + extract_api_error(*err_val);
        return res;
    }

    if (const Json* usage = root.find("usage"); usage && usage->is_object()) {
        if (const Json* comp = usage->find("completion_tokens"); comp && comp->is_number()) {
            try {
                const std::int64_t v = comp->as_int();
                if (v >= 0 && v <= static_cast<std::int64_t>((std::numeric_limits<std::uint32_t>::max)())) {
                    res.completion_tokens = static_cast<std::uint32_t>(v);
                }
            } catch (const std::exception&) {
                // Ignore non-integer completion_tokens cleanly.
            }
        }
    }

    const Json* choices = root.find("choices");
    if (!choices || !choices->is_array() || choices->as_array().empty()) {
        res.error = "remote planner response missing non-empty 'choices' array";
        return res;
    }

    const Json& first = choices->as_array().front();
    if (!first.is_object()) {
        res.error = "remote planner response choices[0] is not an object";
        return res;
    }

    const Json* message = first.find("message");
    if (!message || !message->is_object()) {
        res.error = "remote planner response choices[0] missing 'message' object";
        return res;
    }

    const Json* content = message->find("content");
    if (!content || !content->is_string()) {
        res.error = "remote planner response choices[0].message missing string 'content'";
        return res;
    }

    if (content->as_string().empty()) {
        res.error = "remote planner returned empty content";
        return res;
    }

    res.content = content->as_string();
    res.ok = true;
    return res;
}

RemotePlannerResult call_remote_planner(
    const RemotePlannerConfig& cfg,
    std::string_view user_prompt,
    std::string_view planner_prompt,
    const HttpPostFn& post_fn) {
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [t0](RemotePlannerResult res) {
        const auto t1 = std::chrono::steady_clock::now();
        res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    };

    RemotePlannerResult res;
    if (!is_safe_planner_url(cfg.url)) {
        res.error = "unsafe or invalid remote planner URL: '" + cfg.url + "'";
        return finish(std::move(res));
    }

    const std::string request_body = build_remote_planner_request_json(cfg, user_prompt, planner_prompt);
    const HttpPostFn transport = post_fn ? post_fn : HttpPostFn(default_http_post);

    std::string response_body;
    std::string transport_error;
    const bool posted = transport(cfg.url, request_body, cfg.timeout_ms, response_body, transport_error);
    if (!posted) {
        res.error = transport_error.empty() ? "remote planner HTTP request failed" : transport_error;
        if (!response_body.empty()) {
            const RemotePlannerResult parsed_err = parse_remote_planner_response(response_body);
            if (!parsed_err.ok && !parsed_err.error.empty() &&
                res.error.find(parsed_err.error) == std::string::npos) {
                res.error.append(" (");
                res.error.append(parsed_err.error);
                res.error.push_back(')');
            }
        }
        return finish(std::move(res));
    }

    res = parse_remote_planner_response(response_body);
    return finish(std::move(res));
}

} // namespace strix::serve
