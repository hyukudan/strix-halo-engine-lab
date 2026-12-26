// strix::serve::HttpKeepAliveClient over loopback (POSIX & Winsock): requests reuse one connection, a Connection: close
// reply makes the next request reconnect, and a connection the server dropped silently is retried once on a fresh one.
#include "strix/serve/http_client.hpp"
#include "strix/serve/http_wire.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

#ifdef _WIN32
using Sock = SOCKET;
constexpr Sock kNoSock = INVALID_SOCKET;
void close_sock(Sock s) { closesocket(s); }
void init_sockets() {
    static const bool ok = [] { WSADATA d; return WSAStartup(MAKEWORD(2, 2), &d) == 0; }();
    if (!ok) { std::fprintf(stderr, "FAIL: WSAStartup\n"); std::exit(1); }
}
#else
using Sock = int;
constexpr Sock kNoSock = -1;
void close_sock(Sock s) { ::close(s); }
void init_sockets() {}
#endif

void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

struct Listener {
    Sock fd = kNoSock;
    int port = 0;
    Listener() {
        init_sockets();
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        require(fd != kNoSock, "socket");
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        require(::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0, "bind");
        require(::listen(fd, 4) == 0, "listen");
        socklen_t n = sizeof(a);
        require(::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &n) == 0, "getsockname");
        port = ntohs(a.sin_port);
    }
    ~Listener() { close_sock(fd); }
};

// Serves `replies` requests per accepted connection (a plan entry per connection); `close_last` answers the last
// one of a connection with Connection: close, otherwise the connection is dropped without notice after it.
void serve(Listener& l, std::vector<int> plan, bool close_last, std::atomic<int>& accepted, std::vector<std::string>& seen) {
    for (const int replies : plan) {
        const Sock s = ::accept(l.fd, nullptr, nullptr);
        ++accepted;
        std::string carry;
        for (int i = 0; i < replies; ++i) {
            strix::serve::HttpWireMessage m;
            if (!strix::serve::wire_read_message(s, m, 2U << 20U, false, carry).empty()) break;
            seen.push_back(m.start + "|" + std::to_string(m.body.size()) + "|" + m.body.substr(0, 16));
            const bool last = i + 1 == replies;
            const std::string body = "r" + std::to_string(seen.size());
            const std::string head = std::string("HTTP/1.1 200 OK\r\nContent-Length: ") + std::to_string(body.size()) +
                (last && close_last ? "\r\nConnection: close" : "\r\nConnection: keep-alive") + "\r\n\r\n";
            strix::serve::wire_send_all(s, head.data(), head.size());
            strix::serve::wire_send_all(s, body.data(), body.size());
        }
        close_sock(s);
    }
}

void test_reuse_and_close() {
    Listener l;
    std::atomic<int> accepted{0};
    std::vector<std::string> seen;
    std::thread server([&] { serve(l, {3, 1}, true, accepted, seen); });
    strix::serve::HttpKeepAliveClient c("http://127.0.0.1:" + std::to_string(l.port), 10);
    for (int i = 1; i <= 4; ++i) {
        const auto [status, body] = c.post("/x", {{"Content-Type", "text/plain"}}, "b" + std::to_string(i));
        require(status == 200, "status 200");
        require(body == "r" + std::to_string(i), "reply body in order");
    }
    server.join();
    require(accepted == 2, "three requests on one connection, the fourth after Connection: close on a new one");
    require(seen.size() == 4 && seen[0] == "POST /x HTTP/1.1|2|b1" && seen[3] == "POST /x HTTP/1.1|2|b4", "request lines and bodies");
}

void test_bulk_post_reuse() {
    Listener l;
    std::atomic<int> accepted{0};
    std::vector<std::string> seen;
    std::thread server([&] { serve(l, {3}, true, accepted, seen); });
    strix::serve::HttpKeepAliveClient c("http://127.0.0.1:" + std::to_string(l.port), 10);
    // Mix small coalesced control body (<= 64 KiB) and large bulk state chunks (> 64 KiB) on one persistent socket.
    const std::string small_body = "{\"begin\":true}";
    const std::string bulk_body(256U << 10U, 'Z');
    const auto r1 = c.post("/begin", {{"Content-Type", "application/json"}}, small_body);
    const auto r2 = c.post("/chunk", {{"Content-Type", "application/octet-stream"}}, bulk_body);
    const auto r3 = c.post("/commit", {{"Content-Type", "application/json"}}, "{}");
    server.join();
    require(accepted == 1, "control + bulk chunk + commit reused one TCP connection");
    require(r1.first == 200 && r2.first == 200 && r3.first == 200, "all bulk keep-alive POSTs succeeded");
    require(seen.size() == 3 && seen[1] == "POST /chunk HTTP/1.1|262144|ZZZZZZZZZZZZZZZZ", "bulk body intact");
}

void test_silent_drop_retry() {
    Listener l;
    std::atomic<int> accepted{0};
    std::vector<std::string> seen;
    std::thread server([&] { serve(l, {1, 1}, false, accepted, seen); });
    strix::serve::HttpKeepAliveClient c("http://127.0.0.1:" + std::to_string(l.port), 10);
    require(c.get("/a").second == "r1", "first reply");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the server has closed the connection
    const auto [status, body] = c.get("/b");
    require(status == 200 && body == "r2", "retried once on a fresh connection");
    server.join();
    require(accepted == 2, "reconnected once");
}

void test_timeout_does_not_resend_post() {
    Listener l;
    std::atomic<int> accepted{0};
    std::atomic<int> posts{0};
    std::atomic<bool> release_server{false};
    std::thread server([&] {
        const Sock s = ::accept(l.fd, nullptr, nullptr);
        ++accepted;
        std::string carry;
        // Request 1: warm up the keep-alive connection.
        {
            strix::serve::HttpWireMessage m;
            require(strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty(), "read warm-up POST");
            ++posts;
            const std::string body = "ok1";
            const std::string head = "HTTP/1.1 200 OK\r\nContent-Length: " + std::to_string(body.size()) +
                "\r\nConnection: keep-alive\r\n\r\n";
            strix::serve::wire_send_all(s, head.data(), head.size());
            strix::serve::wire_send_all(s, body.data(), body.size());
        }
        // Request 2: read POST on the reused keep-alive socket, then stall past SO_RCVTIMEO (1 s).
        {
            strix::serve::HttpWireMessage m;
            require(strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty(), "read slow POST");
            ++posts;
            while (!release_server.load()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        close_sock(s);
    });

    strix::serve::HttpKeepAliveClient c("http://127.0.0.1:" + std::to_string(l.port), 1);
    const auto r1 = c.post("/v1/prefill", {{"Content-Type", "application/json"}}, R"({"seq":1})");
    require(r1.first == 200 && r1.second == "ok1", "first POST warms keep-alive socket");

    bool threw_timeout = false;
    try {
        (void)c.post("/v1/prefill", {{"Content-Type", "application/json"}}, R"({"seq":2})");
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        threw_timeout = msg.find("request timed out") != std::string::npos;
    }
    release_server.store(true);
    server.join();
    require(threw_timeout, "receive timeout reported as request timed out");
    require(accepted.load() == 1, "receive timeout must NOT reconnect");
    require(posts.load() == 2, "receive timeout must NOT duplicate POST");
}

void test_reset_retries_but_truncated_headers_do_not() {
    // 1) Peer sends TCP RST after idle keep-alive reply (before any byte of reply 2): client retries once.
    {
        Listener l;
        std::atomic<int> accepted{0};
        std::thread server([&] {
            const Sock s1 = ::accept(l.fd, nullptr, nullptr);
            ++accepted;
            std::string carry;
            strix::serve::HttpWireMessage m;
            require(strix::serve::wire_read_message(s1, m, 1U << 20U, false, carry).empty(), "read req 1");
            const std::string rep1 = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nr1";
            strix::serve::wire_send_all(s1, rep1.data(), rep1.size());
            // Wait briefly for client to read reply 1, then abortive close (RST).
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            linger lin{1, 0};
            (void)::setsockopt(s1, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&lin), sizeof(lin));
            close_sock(s1);

            const Sock s2 = ::accept(l.fd, nullptr, nullptr);
            ++accepted;
            carry.clear();
            strix::serve::HttpWireMessage m2;
            require(strix::serve::wire_read_message(s2, m2, 1U << 20U, false, carry).empty(), "read retried req 2");
            const std::string rep2 = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nr2";
            strix::serve::wire_send_all(s2, rep2.data(), rep2.size());
            close_sock(s2);
        });
        strix::serve::HttpKeepAliveClient c("http://127.0.0.1:" + std::to_string(l.port), 5);
        require(c.post("/x", {}, "1").second == "r1", "first reply on keep-alive");
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        const auto r2 = c.post("/x", {}, "2");
        server.join();
        require(r2.first == 200 && r2.second == "r2" && accepted.load() == 2,
            "idle reset before any reply byte retries once on fresh connection");
    }

    // 2) Partial reply headers then EOF on reused socket: must NOT resend.
    {
        Listener l;
        std::atomic<int> accepted{0};
        std::thread server([&] {
            const Sock s = ::accept(l.fd, nullptr, nullptr);
            ++accepted;
            std::string carry;
            strix::serve::HttpWireMessage m;
            require(strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty(), "read warm-up");
            const std::string rep1 = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nr1";
            strix::serve::wire_send_all(s, rep1.data(), rep1.size());
            strix::serve::HttpWireMessage m2;
            require(strix::serve::wire_read_message(s, m2, 1U << 20U, false, carry).empty(), "read req 2");
            const std::string partial = "HTTP/1.1 200";
            strix::serve::wire_send_all(s, partial.data(), partial.size());
            close_sock(s);
        });
        strix::serve::HttpKeepAliveClient c("http://127.0.0.1:" + std::to_string(l.port), 5);
        require(c.post("/x", {}, "1").second == "r1", "warm-up succeeded");
        bool threw_truncated = false;
        try {
            (void)c.post("/x", {}, "2");
        } catch (const std::exception& e) {
            threw_truncated = std::string(e.what()).find("truncated headers") != std::string::npos;
        }
        server.join();
        require(threw_truncated && accepted.load() == 1, "partial headers before EOF never resends");
    }
}

void test_parse_http_url_rejects_control_chars() {
    const std::vector<std::string> bad_urls{
        "http://127.0.0.1:8080/ok\r\nX-Injected: 1",
        "http://127.0.0.1:8080/ok\n",
        "http://127.0.0.1\r\n:8080/ok",
        "http://127.0.0.1:8080/with space",
        std::string("http://127.0.0.1:8080/nul\0path", 30),
        "http://[::1]junk:8080/",
        "http://127.0.0.1:99999/ok",
        "http://127.0.0.1:0/ok",
        "http://user@127.0.0.1:8080/ok",
    };
    for (const auto& u : bad_urls) {
        bool threw = false;
        try {
            (void)strix::serve::parse_http_url(u);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "parse_http_url must reject control chars / malformed authority");
    }
    const auto ok = strix::serve::parse_http_url("http://[::1]:8090/v1/prefill");
    require(ok.host == "::1" && ok.port == "8090" && ok.path == "/v1/prefill", "valid IPv6 URL parsed");
}

}  // namespace

int main() {
    test_reuse_and_close();
    test_bulk_post_reuse();
    test_silent_drop_retry();
    test_timeout_does_not_resend_post();
    test_reset_retries_but_truncated_headers_do_not();
    test_parse_http_url_rejects_control_chars();
    std::printf("serve http keep-alive tests passed\n");
    return 0;
}
