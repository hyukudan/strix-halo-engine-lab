#pragma once

// Minimal blocking HTTP/1.1 client: one request per connection (Connection: close), response body delivered as it
// arrives (Content-Length, chunked or read-to-close), so a Server-Sent-Events stream passes through event by event.
// No TLS, no redirects, no connection reuse.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::serve {

struct HttpClientRequest {
    std::string host = "127.0.0.1";
    std::uint16_t port = 80;
    std::string method = "GET", target = "/";
    // Host, Content-Length and Connection are written by the client; do not pass them.
    std::vector<std::pair<std::string, std::string>> headers;
    std::string_view body;
    int connect_timeout_ms = 3000;
    // Longest silence accepted from the server while waiting for the head or for body bytes. 0 = no limit
    // (a generation may think for a long time before its first token).
    int idle_timeout_ms = 0;
    std::uint64_t max_head_bytes = 64ULL << 10U;
    // Optional numeric socket destination. The HTTP Host still uses host.
    std::string connect_host;
};

struct HttpClientHead {
    int status = 0;
    std::vector<std::pair<std::string, std::string>> headers; // names lower-cased
    [[nodiscard]] std::string header(std::string_view name) const;
};

struct HttpClientSink {
    // Called once, before any body byte. Return false to abort the exchange.
    std::function<bool(const HttpClientHead&)> on_head;
    // Decoded body bytes (chunk framing removed), in arrival order. Return false to abort.
    std::function<bool(std::string_view)> on_data;
    // Polled at least every 100 ms while waiting on the socket. Return true to abort: the connection is closed,
    // which is how a cancel reaches the server.
    std::function<bool()> cancelled;
};

enum class HttpClientStage : std::uint8_t { connect, send, head, body, done };

struct HttpClientResult {
    bool ok = false;                 // the full response was received and delivered
    bool cancelled = false;          // aborted by the sink
    HttpClientStage stage = HttpClientStage::connect; // where the exchange stopped (done when ok)
    // False only when no byte of the request left this host: the only case in which the request may be sent again
    // without risking a second execution.
    bool request_sent = false;
    HttpClientHead head;             // valid once stage > head
    std::uint64_t body_bytes = 0;
    std::string error;               // empty when ok
};

// Numeric TCP destinations in dial order, including the numeric IPv6 scope when present.
// IPv4-mapped addresses compare as IPv4. Empty when the host cannot be resolved.
[[nodiscard]] std::vector<std::string> resolve_http_hosts(const std::string& host, std::uint16_t port);

[[nodiscard]] HttpClientResult http_exchange(const HttpClientRequest& request, const HttpClientSink& sink);

// Whole-body convenience for small control requests (status routes). `body` is capped at max_body_bytes.
[[nodiscard]] HttpClientResult http_fetch(const HttpClientRequest& request, std::string& body,
    std::uint64_t max_body_bytes = 4ULL << 20U);

// "http://host[:port][/path]" (IPv6 hosts in brackets). Throws std::invalid_argument on another scheme or no host.
struct HttpUrl {
    std::string host, port = "80", path = "/";
};
[[nodiscard]] HttpUrl parse_http_url(const std::string& url);

// A blocking client bound to one origin that keeps its connection open between requests (HTTP/1.1 keep-alive),
// for bulk transfers that issue many requests (the RTX state hand-off). When the server closes the connection
// (Connection: close, no Content-Length, EOF) the next request reconnects; a request whose send fails, or whose
// reply finds the connection closed, on a REUSED connection is sent once more on a fresh one. timeout_s bounds each
// socket wait. Large send/receive buffers (8 MiB best-effort), TCP_NODELAY. Not thread safe: one client per thread.
class HttpKeepAliveClient {
public:
    using Headers = std::vector<std::pair<std::string, std::string>>;
    HttpKeepAliveClient(const std::string& origin, int timeout_s);
    ~HttpKeepAliveClient();
    HttpKeepAliveClient(const HttpKeepAliveClient&) = delete;
    HttpKeepAliveClient& operator=(const HttpKeepAliveClient&) = delete;
    // Returns (status, reply body). Throws std::runtime_error on a transport failure.
    std::pair<int, std::string> request(const std::string& method, const std::string& path, const Headers& headers,
        std::string_view body, std::size_t max_reply = std::size_t{64} << 20U);
    std::pair<int, std::string> get(const std::string& path, const Headers& headers = {}) {
        return request("GET", path, headers, {});
    }
    std::pair<int, std::string> post(const std::string& path, const Headers& headers, std::string_view body) {
        return request("POST", path, headers, body);
    }

private:
    void drop();
    HttpUrl origin_;
    int timeout_s_;
    std::uintptr_t socket_;
    bool open_ = false;
    std::string carry_;
};

} // namespace strix::serve
