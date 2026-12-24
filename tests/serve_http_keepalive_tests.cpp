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

}  // namespace

int main() {
    test_reuse_and_close();
    test_bulk_post_reuse();
    test_silent_drop_retry();
    std::printf("serve http keep-alive tests passed\n");
    return 0;
}
