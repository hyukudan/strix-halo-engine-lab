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

void test_remote_rtx_refuses_loopback_default_handoff() {
    const auto expect_refused = [](const std::string& rtx_url, const std::string& bind_addr) {
        strix::serve::RtxPrefillOffloadConfig cfg;
        cfg.url = rtx_url;
        strix::serve::RtxPrefillClient client(cfg);
        bool threw = false;
        try {
            client.set_default_handoff_origin(bind_addr, 8080, "/admin/rtx-import");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "remote RTX with defaulted handoff must refuse loopback/wildcard bind");
        bool static_threw = false;
        try {
            strix::serve::RtxPrefillClient::validate_handoff_for_bind(rtx_url, "", bind_addr, "/admin/rtx-import");
        } catch (const std::invalid_argument&) {
            static_threw = true;
        }
        require(static_threw, "static validate_handoff_for_bind must refuse loopback/wildcard bind");
    };

    for (const auto& rtx : {"http://192.168.1.50:8090", "http://rtx-host.lan:8090", "http://[2001:db8::5]:8090"}) {
        for (const auto& bind : {"", "0.0.0.0", "::", "[::]", "127.0.0.1", "localhost", "::1", "[::1]"}) {
            expect_refused(rtx, bind);
        }
    }

    // Remote RTX with explicit non-loopback bind is allowed.
    {
        strix::serve::RtxPrefillOffloadConfig cfg;
        cfg.url = "http://192.168.1.50:8090";
        strix::serve::RtxPrefillClient client(cfg);
        client.set_default_handoff_origin("192.168.1.10", 8080, "/admin/rtx-import");
        require(client.handoff_url() == "http://192.168.1.10:8080/admin/rtx-import",
            "remote RTX with non-loopback bind derives reachable handoff URL");
    }

    // Remote RTX with explicit --rtx-prefill-handoff + wildcard bind is allowed.
    {
        strix::serve::RtxPrefillOffloadConfig cfg;
        cfg.url = "http://192.168.1.50:8090";
        cfg.handoff_url = "http://192.168.1.10:8080/admin/rtx-import";
        strix::serve::RtxPrefillClient client(cfg);
        client.set_default_handoff_origin("0.0.0.0", 8080, "/admin/rtx-import");
        require(client.handoff_url() == "http://192.168.1.10:8080/admin/rtx-import",
            "explicit handoff URL preserved under wildcard bind");
    }

    // Loopback RTX with wildcard/loopback bind is allowed.
    for (const auto& rtx : {"http://127.0.0.1:8090", "http://localhost:8090", "http://[::1]:8090"}) {
        strix::serve::RtxPrefillOffloadConfig cfg;
        cfg.url = rtx;
        strix::serve::RtxPrefillClient client(cfg);
        client.set_default_handoff_origin("0.0.0.0", 8080, "/admin/rtx-import");
        require(client.handoff_url() == "http://127.0.0.1:8080/admin/rtx-import",
            "loopback RTX allows wildcard default handoff");
    }
}

void test_bounded_inflight_and_cooldown() {
    // 1) Hanging remote prefill: concurrent request gets immediate non-blocking local fallback ("busy").
    {
        Listener l;
        std::atomic<bool> in_handler{false};
        std::atomic<bool> release{false};
        std::thread server([&] {
            const Sock s = ::accept(l.fd, nullptr, nullptr);
            std::string carry;
            strix::serve::HttpWireMessage m;
            if (strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty()) {
                in_handler.store(true);
                while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                const std::string reply = R"({"position":16})";
                const std::string head = "HTTP/1.1 200 OK\r\nContent-Length: " + std::to_string(reply.size()) +
                    "\r\nConnection: close\r\n\r\n";
                strix::serve::wire_send_all(s, head.data(), head.size());
                strix::serve::wire_send_all(s, reply.data(), reply.size());
            }
            close_sock(s);
        });

        strix::serve::RtxPrefillOffloadConfig cfg;
        cfg.url = "http://127.0.0.1:" + std::to_string(l.port);
        cfg.min_tokens = 8;
        cfg.timeout_s = 10;
        cfg.max_in_flight = 1;
        cfg.failure_cooldown_ms = 200;
        cfg.handoff_url = "http://127.0.0.1:8080/admin/rtx-import";
        strix::serve::RtxPrefillClient client(cfg);
        const std::vector<std::uint32_t> prompt(16, 3U);

        std::atomic<bool> first_ok{false};
        std::thread req1([&] { first_ok.store(client.try_prefill(prompt, prompt.size())); });
        while (!in_handler.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));

        const auto t0 = std::chrono::steady_clock::now();
        std::string err2;
        const bool ok2 = client.try_prefill(prompt, prompt.size(), std::nullopt, 0U, &err2);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        release.store(true);
        req1.join();
        server.join();

        require(!ok2 && err2 == "busy" && client.busy_skips() == 1U,
            "second concurrent request immediately falls back when in_flight == max_in_flight");
        require(elapsed_ms < 500, "try-acquire did not block waiting for in-flight request");
        require(first_ok.load() && client.offloaded() == 1U, "in-flight request completed normally");
    }

    // 2) Failure cool-down: after a 503 failure, immediate next attempt skips network; after cool-down it retries.
    {
        Listener l;
        std::atomic<int> handled{0};
        std::thread server([&] {
            const Sock s = ::accept(l.fd, nullptr, nullptr);
            std::string carry;
            for (int status : {503, 200}) {
                strix::serve::HttpWireMessage m;
                if (!strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty()) break;
                ++handled;
                const std::string reply = status == 200 ? R"({"position":16})" : R"({"error":"busy"})";
                const std::string head = "HTTP/1.1 " + std::to_string(status) + " X\r\nContent-Length: " +
                    std::to_string(reply.size()) + "\r\nConnection: keep-alive\r\n\r\n";
                strix::serve::wire_send_all(s, head.data(), head.size());
                strix::serve::wire_send_all(s, reply.data(), reply.size());
            }
            close_sock(s);
        });

        strix::serve::RtxPrefillOffloadConfig cfg;
        cfg.url = "http://127.0.0.1:" + std::to_string(l.port);
        cfg.min_tokens = 8;
        cfg.timeout_s = 5;
        cfg.failure_cooldown_ms = 150;
        cfg.handoff_url = "http://127.0.0.1:8080/admin/rtx-import";
        strix::serve::RtxPrefillClient client(cfg);
        const std::vector<std::uint32_t> prompt(16, 5U);

        std::string err;
        require(!client.try_prefill(prompt, prompt.size(), std::nullopt, 0U, &err) && err == "HTTP 503",
            "first call observes HTTP 503");
        require(!client.try_prefill(prompt, prompt.size(), std::nullopt, 0U, &err) && err == "cooldown",
            "immediate call during cool-down skips network");
        require(client.cooldown_skips() == 1U && handled.load() == 1, "cool-down skipped without hitting server");

        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        require(client.try_prefill(prompt, prompt.size(), std::nullopt, 0U, &err) && err.empty(),
            "after cool-down expires, offload succeeds");
        server.join();
        require(handled.load() == 2 && client.offloaded() == 1U, "server saw 2 calls total (503 then 200)");
    }
}

void test_v2_default_protocol_and_auto_v1_fallback() {
    // 1) Default v2 handoff path sends /admin/import-state/v2 + handoff_protocol="v2".
    {
        Listener l;
        std::vector<std::string> bodies;
        std::thread server([&] {
            const Sock s = ::accept(l.fd, nullptr, nullptr);
            std::string carry;
            strix::serve::HttpWireMessage m;
            if (strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty()) {
                bodies.push_back(m.body);
                const std::string reply = R"({"position":16,"v2":{"acknowledged_payload_bytes":1024}})";
                const std::string head = "HTTP/1.1 200 OK\r\nContent-Length: " + std::to_string(reply.size()) +
                    "\r\nConnection: keep-alive\r\n\r\n";
                strix::serve::wire_send_all(s, head.data(), head.size());
                strix::serve::wire_send_all(s, reply.data(), reply.size());
            }
            close_sock(s);
        });

        strix::serve::RtxPrefillOffloadConfig cfg;
        cfg.url = "http://127.0.0.1:" + std::to_string(l.port);
        cfg.min_tokens = 8;
        cfg.timeout_s = 10;
        cfg.handoff_protocol = "v2";
        cfg.auto_v1_fallback = true;
        strix::serve::RtxPrefillClient client(cfg);
        client.set_default_handoff_origin("0.0.0.0", 8080, "/admin/import-state/v2");
        require(client.handoff_url() == "http://127.0.0.1:8080/admin/import-state/v2",
            "default DS41 handoff targets /admin/import-state/v2");
        require(client.handoff_protocol() == "v2", "default DS41 protocol is v2");

        const std::vector<std::uint32_t> prompt(16, 9U);
        std::string err;
        require(client.try_prefill(prompt, prompt.size(), 512U, 0U, &err) && err.empty(), "v2 offload succeeded");
        require(client.offloaded() == 1U && client.v1_fallbacks() == 0U && client.fallbacks() == 0U,
            "v2 offload counters clean");
        server.join();

        require(bodies.size() == 1U, "server saw 1 v2 request");
        const auto parsed = strix::serve::parse_json(bodies[0]);
        require(parsed.find("handoff")->as_string() == "http://127.0.0.1:8080/admin/import-state/v2",
            "handoff URL is /admin/import-state/v2");
        require(parsed.find("handoff_protocol")->as_string() == "v2", "handoff_protocol=v2 sent");
    }

    // 2) Automatic v1 fallback: v1-only remote answers 502 "handoff: import-state answered HTTP 404";
    // client automatically downgrades to /admin/import-state, retries on v1, and latches v1 for subsequent calls.
    {
        Listener l;
        std::vector<std::string> bodies;
        std::thread server([&] {
            const Sock s = ::accept(l.fd, nullptr, nullptr);
            std::string carry;
            const std::vector<std::pair<int, std::string>> replies{
                {502, R"({"error":"handoff: import-state answered HTTP 404"})"},
                {200, R"({"position":16,"sha256":"v1ok"})"},
                {200, R"({"position":16,"sha256":"v1ok2"})"},
            };
            for (const auto& [status, reply] : replies) {
                strix::serve::HttpWireMessage m;
                if (!strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty()) break;
                bodies.push_back(m.body);
                const std::string head = "HTTP/1.1 " + std::to_string(status) + " X\r\nContent-Length: " +
                    std::to_string(reply.size()) + "\r\nConnection: keep-alive\r\n\r\n";
                strix::serve::wire_send_all(s, head.data(), head.size());
                strix::serve::wire_send_all(s, reply.data(), reply.size());
            }
            close_sock(s);
        });

        strix::serve::RtxPrefillOffloadConfig cfg;
        cfg.url = "http://127.0.0.1:" + std::to_string(l.port);
        cfg.min_tokens = 8;
        cfg.timeout_s = 10;
        cfg.handoff_protocol = "v2";
        cfg.auto_v1_fallback = true;
        strix::serve::RtxPrefillClient client(cfg);
        client.set_default_handoff_origin("127.0.0.1", 8080, "/admin/import-state/v2");

        const std::vector<std::uint32_t> prompt(16, 11U);
        std::string err;
        require(client.try_prefill(prompt, prompt.size(), 256U, 0U, &err) && err.empty(),
            "auto v1 fallback recovers cleanly without local fallback");
        require(client.handoff_url() == "http://127.0.0.1:8080/admin/import-state",
            "handoff URL latched to v1 after auto fallback");
        require(client.handoff_protocol().empty(), "handoff_protocol cleared after v1 latch");
        require(client.v1_fallbacks() == 1U && client.offloaded() == 1U && client.fallbacks() == 0U,
            "v1 fallback accounted without triggering transport fallback");

        // Second request goes straight to v1 without probing v2 again.
        require(client.try_prefill(prompt, prompt.size(), 256U, 0U, &err) && err.empty(),
            "subsequent request succeeds directly on latched v1");
        require(client.v1_fallbacks() == 1U && client.offloaded() == 2U, "v1 latch avoids repeated v2 failures");
        server.join();

        require(bodies.size() == 3U, "server saw v2 probe + v1 retry + direct v1 second request");
        const auto req0 = strix::serve::parse_json(bodies[0]);
        const auto req1 = strix::serve::parse_json(bodies[1]);
        const auto req2 = strix::serve::parse_json(bodies[2]);
        require(req0.find("handoff")->as_string() == "http://127.0.0.1:8080/admin/import-state/v2" &&
                    req0.find("handoff_protocol")->as_string() == "v2", "first attempt used v2");
        require(req1.find("handoff")->as_string() == "http://127.0.0.1:8080/admin/import-state" &&
                    req1.find("handoff_protocol") == nullptr, "retry downgraded cleanly to v1");
        require(req2.find("handoff")->as_string() == "http://127.0.0.1:8080/admin/import-state" &&
                    req2.find("handoff_protocol") == nullptr, "latched second request went straight to v1");
    }

    // 3) Downstream v2 errors ("v2 handoff: ...") or 503 busy MUST NOT downgrade v2 to v1.
    {
        Listener l;
        std::atomic<int> seen{0};
        std::thread server([&] {
            const Sock s = ::accept(l.fd, nullptr, nullptr);
            std::string carry;
            const std::vector<std::pair<int, std::string>> replies{
                {502, R"({"error":"v2 handoff: v2 commit HTTP 503: no free slot"})"},
                {502, R"({"error":"v2 handoff: v2 begin HTTP 409: effective model identity differs"})"},
            };
            for (const auto& [status, reply] : replies) {
                strix::serve::HttpWireMessage m;
                if (!strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty()) break;
                ++seen;
                const std::string head = "HTTP/1.1 " + std::to_string(status) + " Bad Gateway\r\nContent-Length: " +
                    std::to_string(reply.size()) + "\r\nConnection: keep-alive\r\n\r\n";
                strix::serve::wire_send_all(s, head.data(), head.size());
                strix::serve::wire_send_all(s, reply.data(), reply.size());
            }
            close_sock(s);
        });

        strix::serve::RtxPrefillOffloadConfig cfg;
        cfg.url = "http://127.0.0.1:" + std::to_string(l.port);
        cfg.min_tokens = 8;
        cfg.timeout_s = 10;
        cfg.failure_cooldown_ms = 0;
        cfg.handoff_protocol = "v2";
        cfg.auto_v1_fallback = true;
        strix::serve::RtxPrefillClient client(cfg);
        client.set_default_handoff_origin("127.0.0.1", 8080, "/admin/import-state/v2");

        const std::vector<std::uint32_t> prompt(16, 13U);
        std::string err;
        require(!client.try_prefill(prompt, prompt.size(), std::nullopt, 0U, &err) && err == "HTTP 502",
            "downstream v2 503 error returns local fallback without v1 downgrade");
        require(!client.try_prefill(prompt, prompt.size(), std::nullopt, 0U, &err) && err == "HTTP 502",
            "downstream v2 identity mismatch returns local fallback without v1 downgrade");
        server.join();
        require(seen.load() == 2 && client.v1_fallbacks() == 0U && client.fallbacks() == 2U,
            "v2-capable errors never downgraded to v1");
        require(client.handoff_url() == "http://127.0.0.1:8080/admin/import-state/v2" &&
                    client.handoff_protocol() == "v2",
            "handoff remains v2 after downstream v2 errors");
    }
}

}  // namespace

int main() {
    test_default_off_and_alignment();
    test_offload_keepalive_and_local_decline();
    test_unreachable_fallback();
    test_remote_rtx_refuses_loopback_default_handoff();
    test_bounded_inflight_and_cooldown();
    test_v2_default_protocol_and_auto_v1_fallback();
    std::printf("rtx prefill client tests passed\n");
    return 0;
}
