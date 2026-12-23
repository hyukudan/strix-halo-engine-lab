#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace strix::serve {

struct RemotePlannerConfig {
    std::string url;
    std::string model;
    std::uint32_t max_tokens = 4096;
    std::uint32_t timeout_ms = 60000;
};

struct RemotePlannerResult {
    bool ok = false;
    std::string content;
    std::string error;
    std::uint32_t completion_tokens = 0;
    double elapsed_ms = 0.0;
};

using HttpPostFn = std::function<bool(
    std::string_view url,
    std::string_view body,
    std::uint32_t timeout_ms,
    std::string& response,
    std::string& error)>;

// Validates that url uses strictly http:// or https://, has a non-empty host,
// and contains no whitespace, control characters, or shell metacharacters.
[[nodiscard]] bool is_safe_planner_url(std::string_view url) noexcept;

// Builds an OpenAI-compatible /v1/chat/completions JSON request body for the remote planner.
[[nodiscard]] std::string build_remote_planner_request_json(
    const RemotePlannerConfig& cfg,
    std::string_view user_prompt,
    std::string_view planner_prompt);

// Parses an OpenAI-compatible /v1/chat/completions JSON response body.
[[nodiscard]] RemotePlannerResult parse_remote_planner_response(std::string_view response_json);

// Calls the remote planner endpoint (using post_fn when provided, or the default in-process HTTP client).
[[nodiscard]] RemotePlannerResult call_remote_planner(
    const RemotePlannerConfig& cfg,
    std::string_view user_prompt,
    std::string_view planner_prompt,
    const HttpPostFn& post_fn = {});

} // namespace strix::serve
