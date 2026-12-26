#include "strix/dist/communicator.hpp"
#include "strix/dist/stream_socket.hpp"
#include "strix/pair/pipe.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        return false;
    }
    return true;
}

std::uint16_t pick_loopback_port() {
    strix::dist::StreamListener probe("127.0.0.1", 0, "dist_tcp_test_probe");
    return probe.port();
}

std::pair<std::unique_ptr<strix::dist::Transport>, std::unique_ptr<strix::dist::Transport>>
open_loopback_tcp_pair(std::chrono::milliseconds timeout) {
    const std::uint16_t port = pick_loopback_port();
    auto listener = std::async(std::launch::async, [port, timeout] {
        return strix::dist::tcp_listen(port, timeout);
    });
    auto client = strix::dist::tcp_connect("127.0.0.1", port, timeout);
    auto server = listener.get();
    return {std::move(server), std::move(client)};
}

bool test_crc32c() {
    const char* known = "123456789";
    const auto got = strix::dist::crc32c(
        {reinterpret_cast<const std::byte*>(known), std::strlen(known)});
    if (!check(got == 0xe3069283U, "crc32c(\"123456789\") == 0xe3069283")) return false;
    const auto empty = strix::dist::crc32c({});
    return check(empty == 0U, "crc32c(empty) == 0");
}

bool test_memory_pair() {
    auto [a, b] = strix::dist::memory_pair();
    if (!check(a && b, "memory_pair returns two transports")) return false;
    if (!check(a->name() == "memory" && b->name() == "memory", "memory_pair name")) return false;
    if (!check(a->in_process() && a->verifies_delivery(), "memory_pair capabilities")) return false;

    std::array<std::byte, 32> tx_a{}, rx_a{}, tx_b{}, rx_b{};
    for (std::size_t i = 0; i < tx_a.size(); ++i) {
        tx_a[i] = static_cast<std::byte>(i + 1U);
        tx_b[i] = static_cast<std::byte>(0xf0U - i);
    }

    std::thread peer([&] { b->exchange(tx_b, rx_b); });
    a->exchange(tx_a, rx_a);
    peer.join();

    if (!check(rx_a == tx_b, "rank 0 received rank 1 payload")) return false;
    if (!check(rx_b == tx_a, "rank 1 received rank 0 payload")) return false;
    return true;
}

bool test_usb4_topology_receipt() {
    strix::dist::Usb4Topology topo;
    topo.local_host = "node0";
    topo.remote_host = "node1";
    topo.remote_unique_id = "uid-42";
    topo.min_part_bytes = 4096U;
    strix::dist::Usb4StreamPair sp;
    sp.key = "0-2.0/data0";
    sp.device = "/dev/tbstream0";
    sp.xdomain = "0-2";
    sp.domain = 0;
    sp.usb4_port = 2;
    sp.link_gbps = 40.0;
    sp.remote_device = 1;
    sp.remote_index = 0;
    sp.measured_gbps = 32.5;
    sp.weight = 1;
    topo.streams.push_back(sp);

    const std::string r = topo.receipt();
    if (!check(r.find("node0 <-> node1") != std::string::npos, "receipt has hosts")) return false;
    if (!check(r.find("1 stream(s) on 1 cable(s)") != std::string::npos, "receipt has counts")) return false;
    if (!check(r.find("/dev/tbstream0") != std::string::npos, "receipt has device")) return false;
    return true;
}

bool test_tcp_loopback_send_recv_and_exchange() {
    using namespace std::chrono_literals;
    auto [server, client] = open_loopback_tcp_pair(5s);
    if (!check(server && client, "tcp loopback returns two transports")) return false;
    if (!check(server->name() == "tcp" && client->name() == "tcp", "tcp transport name")) return false;
    if (!check(server->control_timeout() == 5s && client->control_timeout() == 5s, "tcp control_timeout")) return false;
    if (!check(server->supports_peer_abort() && client->supports_peer_abort(), "tcp supports_peer_abort")) return false;
    if (!check(!server->in_process() && !client->in_process(), "tcp is out-of-process")) return false;
    if (!check(!server->verifies_delivery() && !client->verifies_delivery(), "tcp preserves verifies_delivery=false")) return false;

    // Small one-way send/receive in both directions (exercises TCP_NODELAY latency & framing).
    for (const std::size_t sz : {std::size_t{1}, std::size_t{37}, std::size_t{4096}}) {
        std::vector<std::byte> tx(sz), rx(sz);
        for (std::size_t i = 0; i < sz; ++i) tx[i] = static_cast<std::byte>((i * 31U + sz) & 0xffU);
        std::thread recv_t([&] { client->receive(rx); });
        server->send(tx);
        recv_t.join();
        if (!check(rx == tx, "tcp server->client send/receive matches")) return false;

        std::vector<std::byte> back(sz);
        std::thread recv_s([&] { server->receive(back); });
        client->send(rx);
        recv_s.join();
        if (!check(back == tx, "tcp client->server send/receive matches")) return false;
    }

    // Large simultaneous full-duplex exchange (4 MiB each way > OS socket buffers) + SeamCrc/crc32c parity.
    constexpr std::size_t kBulkBytes = 4U << 20U;
    std::vector<std::byte> tx_s(kBulkBytes), rx_s(kBulkBytes), tx_c(kBulkBytes), rx_c(kBulkBytes);
    for (std::size_t i = 0; i < kBulkBytes; ++i) {
        tx_s[i] = static_cast<std::byte>((i * 131U + 7U) & 0xffU);
        tx_c[i] = static_cast<std::byte>((i * 251U + 19U) & 0xffU);
    }
    const std::uint32_t expected_crc_s = strix::dist::crc32c(tx_s);
    const std::uint32_t expected_crc_c = strix::dist::crc32c(tx_c);

    for (int round = 0; round < 2; ++round) {
        std::thread peer([&] { client->exchange(tx_c, rx_c); });
        server->exchange(tx_s, rx_s);
        peer.join();
        if (!check(strix::dist::crc32c(rx_c) == expected_crc_s && rx_c == tx_s,
                   "tcp full-duplex bulk exchange server->client matches")) return false;
        if (!check(strix::dist::crc32c(rx_s) == expected_crc_c && rx_s == tx_c,
                   "tcp full-duplex bulk exchange client->server matches")) return false;
        strix::pair::SeamCrc seam;
        seam.update(std::span<const std::byte>(rx_c).subspan(0, kBulkBytes / 2U));
        seam.append(strix::dist::crc32c(std::span<const std::byte>(rx_c).subspan(kBulkBytes / 2U)),
                    kBulkBytes - kBulkBytes / 2U);
        if (!check(seam.value() == expected_crc_s, "SeamCrc parity over tcp payload")) return false;
    }
    return true;
}

bool test_tcp_loopback_peer_and_local_abort() {
    using namespace std::chrono_literals;
    // 1. Peer abort wakes a blocked receiver immediately (before the 5s socket timeout).
    {
        auto [server, client] = open_loopback_tcp_pair(5s);
        std::promise<void> started;
        auto started_f = started.get_future();
        auto recv_f = std::async(std::launch::async, [&] {
            std::byte b{};
            started.set_value();
            try {
                client->receive({&b, 1});
                return std::string{};
            } catch (const std::exception& e) {
                return std::string(e.what());
            }
        });
        started_f.wait();
        std::this_thread::sleep_for(30ms);
        const auto t0 = std::chrono::steady_clock::now();
        server->abort("peer test abort");
        const bool ready = recv_f.wait_for(2s) == std::future_status::ready;
        const auto elapsed = std::chrono::steady_clock::now() - t0;
        if (!check(ready && elapsed < 2s, "tcp peer abort wakes blocked receive promptly")) return false;
        const std::string err = recv_f.get();
        if (!check(!err.empty() && err.find("timed out") == std::string::npos,
                   "tcp peer abort produces non-timeout link error")) return false;
        if (!check(client->failure_recorded(), "tcp peer abort records transport failure")) return false;
    }

    // 2. Local abort wakes a blocked receive on the same transport promptly and rejects later calls.
    {
        auto [server, client] = open_loopback_tcp_pair(5s);
        std::promise<void> started;
        auto started_f = started.get_future();
        auto recv_f = std::async(std::launch::async, [&] {
            std::byte b{};
            started.set_value();
            try {
                client->receive({&b, 1});
                return std::string{};
            } catch (const std::exception& e) {
                return std::string(e.what());
            }
        });
        started_f.wait();
        std::this_thread::sleep_for(30ms);
        const auto t0 = std::chrono::steady_clock::now();
        client->abort("local test abort");
        const bool ready = recv_f.wait_for(2s) == std::future_status::ready;
        const auto elapsed = std::chrono::steady_clock::now() - t0;
        if (!check(ready && elapsed < 2s, "tcp local abort wakes blocked receive promptly")) return false;
        const std::string err = recv_f.get();
        if (!check(!err.empty() && err.find("timed out") == std::string::npos,
                   "tcp local abort produces non-timeout error")) return false;

        bool post_abort_failed = false;
        try {
            std::byte b{};
            client->send({&b, 1});
        } catch (const std::exception&) {
            post_abort_failed = true;
        }
        if (!check(post_abort_failed, "tcp send after local abort fails immediately")) return false;
        (void)server;
    }
    return true;
}

bool test_tcp_timeouts() {
    using namespace std::chrono_literals;
    // Listen timeout with no peer.
    {
        const std::uint16_t port = pick_loopback_port();
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        try {
            (void)strix::dist::tcp_listen(port, 150ms);
        } catch (const std::exception& e) {
            err = e.what();
        }
        const auto elapsed = std::chrono::steady_clock::now() - t0;
        if (!check(!err.empty() && err.find("no peer connected") != std::string::npos,
                   "tcp_listen times out cleanly when no peer connects")) return false;
        if (!check(elapsed < 2s, "tcp_listen timeout stays bounded")) return false;
    }

    // Connect timeout against an unused loopback port.
    {
        const std::uint16_t port = pick_loopback_port();
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        try {
            (void)strix::dist::tcp_connect("127.0.0.1", port, 250ms);
        } catch (const std::exception& e) {
            err = e.what();
        }
        const auto elapsed = std::chrono::steady_clock::now() - t0;
        if (!check(!err.empty() && err.find("cannot connect to 127.0.0.1") != std::string::npos,
                   "tcp_connect fails cleanly when no listener is bound")) return false;
        if (!check(elapsed < 2s, "tcp_connect timeout stays bounded on Windows/POSIX")) return false;
    }
    return true;
}

bool test_tcp_handshake_and_exclusive_bind() {
    using namespace std::chrono_literals;
    // 1. Abandoned connect and bogus probe do not consume tcp_listen's accept; the real tcp_connect still succeeds.
    {
        const std::uint16_t port = pick_loopback_port();
        const std::string addr = "127.0.0.1:" + std::to_string(port);
        auto listener = std::async(std::launch::async, [port] {
            return strix::dist::tcp_listen(port, 5s);
        });
        // Connect and immediately close (abandoned connect race).
        {
            const auto abandoned = strix::dist::stream_connect(addr, 3s, "abandoned-probe");
            strix::dist::StreamSocket s(abandoned, 1s, strix::dist::StreamTuning{"abandoned-probe"});
        }
        // Connect, send invalid handshake bytes, and close.
        {
            const auto bogus = strix::dist::stream_connect(addr, 3s, "bogus-probe");
            strix::dist::StreamSocket s(bogus, 1s, strix::dist::StreamTuning{"bogus-probe"});
            const std::array<std::uint8_t, 8> junk{'G', 'E', 'T', ' ', '/', ' ', 'H', 'T'};
            const std::array<std::span<const std::uint8_t>, 1> parts{junk};
            s.write_gather(parts);
        }
        // Real tcp_connect must still succeed and pass payloads cleanly.
        auto client = strix::dist::tcp_connect("127.0.0.1", port, 5s);
        auto server = listener.get();
        if (!check(server && client, "tcp_listen survives abandoned/bogus peers and accepts real tcp_connect"))
            return false;
        std::array<std::byte, 16> tx{}, rx{};
        for (std::size_t i = 0; i < tx.size(); ++i) tx[i] = static_cast<std::byte>(0xa0U + i);
        std::thread recv_t([&] { client->receive(rx); });
        server->send(tx);
        recv_t.join();
        if (!check(rx == tx, "payload after stray-peer recovery matches")) return false;
    }

#if defined(_WIN32)
    // 2. Windows SO_EXCLUSIVEADDRUSE prevents a second listener from hijacking an already-bound port.
    {
        strix::dist::StreamListener first("127.0.0.1", 0, "excl-first");
        bool second_stream_failed = false;
        try {
            strix::dist::StreamListener second("127.0.0.1", first.port(), "excl-second");
        } catch (const std::exception&) {
            second_stream_failed = true;
        }
        if (!check(second_stream_failed, "Windows StreamListener SO_EXCLUSIVEADDRUSE blocks duplicate bind"))
            return false;

        bool second_tcp_failed = false;
        try {
            (void)strix::dist::tcp_listen(first.port(), 200ms);
        } catch (const std::exception&) {
            second_tcp_failed = true;
        }
        if (!check(second_tcp_failed, "Windows tcp_listen SO_EXCLUSIVEADDRUSE blocks duplicate bind"))
            return false;
    }
#endif
    return true;
}

} // namespace

int main() {
    if (!test_crc32c()) return 1;
    if (!test_memory_pair()) return 1;
    if (!test_usb4_topology_receipt()) return 1;
    if (!test_tcp_loopback_send_recv_and_exchange()) return 1;
    if (!test_tcp_loopback_peer_and_local_abort()) return 1;
    if (!test_tcp_timeouts()) return 1;
    if (!test_tcp_handshake_and_exclusive_bind()) return 1;
    std::cout << "dist host transport tests passed\n";
    return 0;
}
