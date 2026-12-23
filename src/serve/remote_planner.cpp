#include "strix/serve/remote_planner.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace strix::serve {
namespace {

namespace fs = std::filesystem;

std::string trim_ascii(std::string_view s) {
    std::size_t begin = 0;
    while (begin < s.size() && (s[begin] == ' ' || s[begin] == '\t' || s[begin] == '\r' || s[begin] == '\n')) {
        ++begin;
    }
    std::size_t end = s.size();
    while (end > begin && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return std::string(s.substr(begin, end - begin));
}

struct TempFileGuard {
    fs::path path;
    TempFileGuard() = default;
    explicit TempFileGuard(fs::path p) : path(std::move(p)) {}
    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove(path, ec);
        }
    }
};

std::uint64_t current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
    return static_cast<std::uint64_t>(getpid());
#endif
}

fs::path make_temp_path(std::string_view tag, std::string& error) {
    static std::atomic<std::uint64_t> counter{0};
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec);
    if (ec) {
        error = "failed to resolve temp directory: " + ec.message();
        return {};
    }
    const auto seq = counter.fetch_add(1, std::memory_order_relaxed);
    const auto ticks = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    std::string filename = "strix-remote-planner-";
    filename.append(std::to_string(current_pid()));
    filename.push_back('-');
    filename.append(std::to_string(ticks));
    filename.push_back('-');
    filename.append(std::to_string(seq));
    filename.push_back('-');
    filename.append(tag);
    filename.append(".tmp");
    return dir / filename;
}

bool write_binary_file(const fs::path& path, std::string_view data, std::string& error) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        error = "failed to open temp request file for writing";
        return false;
    }
    if (!data.empty()) {
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
    if (!out.good()) {
        error = "failed to write remote planner request body";
        return false;
    }
    return true;
}

std::string read_file_best_effort(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

#if defined(_WIN32)
std::wstring quote_win32_arg(std::wstring_view arg) {
    std::wstring result(1, L'"');
    std::size_t slashes = 0;
    for (const wchar_t ch : arg) {
        if (ch == L'\\') {
            ++slashes;
            continue;
        }
        result.append(ch == L'"' ? 2 * slashes + 1 : slashes, L'\\');
        slashes = 0;
        result.push_back(ch);
    }
    result.append(2 * slashes, L'\\');
    result.push_back(L'"');
    return result;
}

bool utf8_to_wide(std::string_view input, std::wstring& out) {
    if (input.empty()) {
        out.clear();
        return true;
    }
    const int needed = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, input.data(), static_cast<int>(input.size()), nullptr, 0);
    if (needed <= 0) return false;
    out.resize(static_cast<std::size_t>(needed));
    const int written = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, input.data(), static_cast<int>(input.size()), out.data(), needed);
    return written == needed;
}

bool find_curl_executable(std::wstring& out_path) {
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        const DWORD len = SearchPathW(nullptr, L"curl.exe", nullptr, static_cast<DWORD>(buf.size()), buf.data(), nullptr);
        if (len == 0) return false;
        if (len < buf.size()) {
            buf.resize(len);
            out_path = std::move(buf);
            return true;
        }
        buf.resize(static_cast<std::size_t>(len) + 1);
    }
}
#endif

bool default_curl_http_post(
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

    TempFileGuard req_file(make_temp_path("req", error));
    if (req_file.path.empty()) return false;
    TempFileGuard resp_file(make_temp_path("resp", error));
    if (resp_file.path.empty()) return false;
    TempFileGuard err_file(make_temp_path("err", error));
    if (err_file.path.empty()) return false;

    if (!write_binary_file(req_file.path, body, error)) return false;

    const std::uint32_t max_time_s = timeout_ms > 0
        ? std::max<std::uint32_t>(1u, (timeout_ms + 999u) / 1000u)
        : 60u;
    const std::uint32_t connect_timeout_s = std::min<std::uint32_t>(10u, max_time_s);

#if defined(_WIN32)
    std::wstring curl_path;
    if (!find_curl_executable(curl_path)) {
        error = "curl.exe not found on PATH";
        return false;
    }
    std::wstring wurl;
    if (!utf8_to_wide(url, wurl)) {
        error = "remote planner URL is not valid UTF-8";
        return false;
    }
    std::vector<std::wstring> args = {
        L"--silent",
        L"--show-error",
        L"--fail-with-body",
        L"--request",
        L"POST",
        L"--header",
        L"Content-Type: application/json",
        L"--connect-timeout",
        std::to_wstring(connect_timeout_s),
        L"--max-time",
        std::to_wstring(max_time_s),
        L"--data-binary",
        L"@" + req_file.path.wstring(),
        L"--output",
        resp_file.path.wstring(),
        L"--stderr",
        err_file.path.wstring(),
        L"--",
        wurl,
    };

    std::wstring cmdline = quote_win32_arg(curl_path);
    for (const auto& a : args) {
        cmdline.push_back(L' ');
        cmdline.append(quote_win32_arg(a));
    }
    cmdline.push_back(L'\0');

    STARTUPINFOW startup{};
    startup.cb = static_cast<DWORD>(sizeof(startup));
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(
            curl_path.c_str(), cmdline.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
            nullptr, nullptr, &startup, &child)) {
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            error = "curl.exe not found on PATH";
        } else {
            error = "failed to launch curl.exe (Win32 error " + std::to_string(err) + ")";
        }
        return false;
    }
    CloseHandle(child.hThread);

    const DWORD wait_timeout_ms = timeout_ms > 0
        ? (timeout_ms <= (std::numeric_limits<DWORD>::max)() - 5000u ? static_cast<DWORD>(timeout_ms + 5000u) : INFINITE)
        : INFINITE;
    const DWORD wait_rc = WaitForSingleObject(child.hProcess, wait_timeout_ms);
    if (wait_rc == WAIT_TIMEOUT) {
        TerminateProcess(child.hProcess, 1);
        WaitForSingleObject(child.hProcess, 1000);
        CloseHandle(child.hProcess);
        error = "remote planner curl.exe timed out";
        return false;
    }
    DWORD exit_code = 0;
    const bool got_code = (wait_rc == WAIT_OBJECT_0) && GetExitCodeProcess(child.hProcess, &exit_code);
    const DWORD wait_err = got_code ? 0 : GetLastError();
    CloseHandle(child.hProcess);
    if (!got_code) {
        error = "failed waiting for curl.exe (Win32 error " + std::to_string(wait_err) + ")";
        return false;
    }

    response = read_file_best_effort(resp_file.path);
    const std::string stderr_text = trim_ascii(read_file_best_effort(err_file.path));
    if (exit_code == 0) {
        return true;
    }
    error = "curl.exe failed with exit code " + std::to_string(exit_code);
    if (!stderr_text.empty()) {
        error.append(": ");
        error.append(stderr_text);
    }
    return false;
#else
    int err_pipe[2] = {-1, -1};
    if (pipe(err_pipe) != 0) {
        error = std::string("failed to create pipe for curl: ") + std::strerror(errno);
        return false;
    }
    (void)fcntl(err_pipe[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(err_pipe[1], F_SETFD, FD_CLOEXEC);

    std::vector<std::string> storage = {
        "curl",
        "--silent",
        "--show-error",
        "--fail-with-body",
        "--request",
        "POST",
        "--header",
        "Content-Type: application/json",
        "--connect-timeout",
        std::to_string(connect_timeout_s),
        "--max-time",
        std::to_string(max_time_s),
        "--data-binary",
        "@" + req_file.path.string(),
        "--output",
        resp_file.path.string(),
        "--stderr",
        err_file.path.string(),
        "--",
        std::string(url),
    };

    std::vector<char*> argv;
    argv.reserve(storage.size() + 1);
    for (auto& s : storage) argv.push_back(s.data());
    argv.push_back(nullptr);

    const pid_t pid = fork();
    if (pid < 0) {
        const int err = errno;
        close(err_pipe[0]);
        close(err_pipe[1]);
        error = std::string("failed to fork for curl: ") + std::strerror(err);
        return false;
    }
    if (pid == 0) {
        close(err_pipe[0]);
        execvp("curl", argv.data());
        const int err = errno;
        const auto ignored = write(err_pipe[1], &err, sizeof(err));
        (void)ignored;
        close(err_pipe[1]);
        _exit(127);
    }

    close(err_pipe[1]);
    int child_errno = 0;
    ssize_t nread = 0;
    do {
        nread = read(err_pipe[0], &child_errno, sizeof(child_errno));
    } while (nread < 0 && errno == EINTR);
    close(err_pipe[0]);

    int status = 0;
    pid_t waited = -1;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);

    if (nread == static_cast<ssize_t>(sizeof(child_errno)) && child_errno != 0) {
        if (child_errno == ENOENT || child_errno == EACCES) {
            error = "curl not found on PATH";
        } else {
            error = std::string("failed to launch curl: ") + std::strerror(child_errno);
        }
        return false;
    }
    if (waited < 0) {
        error = std::string("failed waiting for curl: ") + std::strerror(errno);
        return false;
    }

    response = read_file_best_effort(resp_file.path);
    const std::string stderr_text = trim_ascii(read_file_best_effort(err_file.path));
    if (WIFEXITED(status)) {
        const int exit_code = WEXITSTATUS(status);
        if (exit_code == 0) {
            return true;
        }
        error = "curl failed with exit code " + std::to_string(exit_code);
        if (!stderr_text.empty()) {
            error.append(": ");
            error.append(stderr_text);
        }
        return false;
    }
    if (WIFSIGNALED(status)) {
        error = "curl terminated by signal " + std::to_string(WTERMSIG(status));
        return false;
    }
    error = "curl ended abnormally";
    return false;
#endif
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

    for (unsigned char c : url) {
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
    const HttpPostFn transport = post_fn ? post_fn : HttpPostFn(default_curl_http_post);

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
