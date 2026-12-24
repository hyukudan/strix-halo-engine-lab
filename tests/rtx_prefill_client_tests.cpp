// Host loopback tests for strix::serve::RtxPrefillClient (--rtx-prefill URL):
// default OFF, threshold/cached-prefix gating, block-boundary alignment, keep-alive connection reuse,
// route="local" decline handling, and fail-safe local fallback when unreachable or returning non-200.
#include "strix/serve/rtx_prefill_client.hpp"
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

void test_default_off_and_alignment() {
    strix::serve::RtxPrefillOffloadConfig cfg;
    strix::serve::RtxPrefillClient off(cfg);
    require(!off.enabled(), "default config is strictly OFF");
    const std::vector<std::uint32_t> prompt(4096, 7U);
    require(!off.try_prefill(prompt, prompt.size()), "OFF client never attempts network I/O");
    require(off.offloaded() == 0U && off.fallbacks() == 0U, "OFF counters remain zero");

    // Alignment trims small unaligned tails (<= 256) so position = tokens - 1 hits block_rows.
    require(strix::serve::RtxPrefillClient::choose_offload_tokens(4097, 2048) == 4097, "already aligned");
    require(strix::serve::RtxPrefillClient::choose_offload_tokens(4100, 2048) == 4097, "small remainder trimmed to block boundary");
    require(strix::serve::RtxPrefillClient::choose_offload_tokens(5000, 2048) == 5000, "large remainder not trimmed");
    require(strix::serve::RtxPrefillClient::choose_offload_tokens(32768, 128) == 32641, "128-row class grid aligned");
}

void test_offload_keepalive_and_local_decline() {
    Listener l;
    std::atomic<int> accepted{0};
    std::vector<std::string> bodies;
    std::thread server([&] {
        const Sock s = ::accept(l.fd, nullptr, nullptr);
        ++accepted;
        std::string carry;
        const std::vector<std::pair<int, std::string>> replies{
            {200, R"({"position":16,"manifest_sha256":"abc"})"},
            {200, R"({"route":"local","reason":"below-handoff-min-prompt-tokens"})"},
            {503, R"({"error":"queue full"})"},
        };
        for (const auto& [status, reply] : replies) {
            strix::serve::HttpWireMessage m;
            if (!strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty()) break;
            bodies.push_back(m.start + "|" + m.body);
            const std::string head = "HTTP/1.1 " + std::to_string(status) + " OK\r\nContent-Length: " +
                std::to_string(reply.size()) + "\r\nConnection: keep-alive\r\n\r\n";
            strix::serve::wire_send_all(s, head.data(), head.size());
            strix::serve::wire_send_all(s, reply.data(), reply.size());
        }
        close_sock(s);
    });

    strix::serve::RtxPrefillOffloadConfig cfg;
    cfg.url = "http://127.0.0.1:" + std::to_string(l.port);
    cfg.min_tokens = 16;
    cfg.timeout_s = 10;
    cfg.codec = "bp-v1";
    strix::serve::RtxPrefillClient client(cfg);
    client.set_default_handoff_origin("0.0.0.0", 8080, "/admin/rtx-import");
    require(client.handoff_url() == "http://127.0.0.1:8080/admin/rtx-import", "default handoff URL maps 0.0.0.0 -> 127.0.0.1");

    const std::vector<std::uint32_t> prompt(20, 42U);
    // Below min_tokens (e.g. Turn 2+ cache hit left only 4 uncached tokens): skips network entirely!
    require(!client.try_prefill(prompt, 4U), "uncached < min_tokens skips RTX");

    // 1) Normal offload with block alignment (block=16, 20 tokens -> pos 19 -> trimmed to 17 tokens -> pos 16).
    std::string err;
    require(client.try_prefill(prompt, 20U, 256U, 16U, &err) && err.empty(), "offload succeeded on HTTP 200");
    require(client.offloaded() == 1U, "offloaded counter incremented");

    // 2) Service declines with route="local": clean local fallback (not counted as transport failure).
    require(!client.try_prefill(prompt, 20U), "route=local returns false for local prefill");
    require(client.local_declines() == 1U && client.fallbacks() == 0U, "local decline accounted separately");

    // 3) HTTP 503 busy: fail-safe fallback to local prefill, never throws.
    require(!client.try_prefill(prompt, 20U, std::nullopt, 0U, &err) && err == "HTTP 503", "HTTP 503 falls back cleanly");
    require(client.fallbacks() == 1U, "fallback counter incremented");

    server.join();
    require(accepted == 1, "all 3 /v1/prefill requests reused ONE keep-alive TCP connection");
    require(bodies.size() == 3, "server received all 3 requests");
    const auto sep = bodies[0].find('|');
    require(bodies[0].substr(0, sep) == "POST /v1/prefill HTTP/1.1", "default target is /v1/prefill");
    const auto parsed = strix::serve::parse_json(bodies[0].substr(sep + 1U));
    require(parsed.find("tokens")->as_array().size() == 17U, "aligned offload sent 17 tokens (pos 16)");
    require(parsed.find("handoff")->as_string() == "http://127.0.0.1:8080/admin/rtx-import", "handoff URL sent");
    require(parsed.find("handoff_codec")->as_string() == "bp-v1", "codec forwarded");
    require(parsed.find("reserve_tokens")->as_int() == 256, "reserve_tokens forwarded");
}

void test_unreachable_fallback() {
    // Bind and immediately close an ephemeral port so connect() fails fast with ECONNREFUSED.
    int dead_port = 0;
    {
        Listener tmp;
        dead_port = tmp.port;
    }
    strix::serve::RtxPrefillOffloadConfig cfg;
    cfg.url = "http://127.0.0.1:" + std::to_string(dead_port);
    cfg.min_tokens = 8;
    cfg.timeout_s = 2;
    cfg.handoff_url = "http://127.0.0.1:8080/admin/import-state";
    strix::serve::RtxPrefillClient client(cfg);
    const std::vector<std::uint32_t> prompt(16, 1U);
    std::string err;
    require(!client.try_prefill(prompt, prompt.size(), std::nullopt, 0U, &err), "unreachable RTX falls back cleanly");
    require(!err.empty() && client.fallbacks() == 1U && client.offloaded() == 0U, "unreachable fallback recorded");
}

}  // namespace

int main() {
    test_default_off_and_alignment();
    test_offload_keepalive_and_local_decline();
    test_unreachable_fallback();
    std::printf("rtx prefill client tests passed\n");
    return 0;
}
