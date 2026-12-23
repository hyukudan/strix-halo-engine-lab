#include "strix/dist/communicator.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        return false;
    }
    return true;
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

} // namespace

int main() {
    if (!test_crc32c()) return 1;
    if (!test_memory_pair()) return 1;
    if (!test_usb4_topology_receipt()) return 1;
    std::cout << "dist host transport tests passed\n";
    return 0;
}
