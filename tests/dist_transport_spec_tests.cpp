#include "strix/dist/link_layout.hpp"
#include "strix/dist/transport_spec.hpp"
#include <iostream>

namespace {
void require(bool ok) { if (!ok) throw std::runtime_error("transport parser contract"); }
void rejects(const std::string& text, strix::dist::TransportSpellings spellings) {
    bool caught = false;
    try { (void)strix::dist::parse_transport(text, spellings); }
    catch (const std::invalid_argument&) { caught = true; }
    require(caught);
}
}
int main() try {
    using namespace strix::dist;
    require(resolve_device_route({}) == "table");
    require(device_route_identity({}) == device_route_identity("table"));
    require(device_route_identity("auto") != device_route_identity("table"));
    require(device_route_identity("gpu_table") != device_route_identity("table"));
    require(device_route_identity("65536:host,inf:gpu:2") != device_route_identity("65536:host,inf:gpu:1"));
    // Default route table builder: preserves exact incumbent string and supports safe A/B overrides.
    require(build_default_route_table(true, 16U << 20U, 2U) == "65536:host,1048576:gpu:2,16777216:host,inf:mix:2:35");
    require(build_default_route_table(true, 4U << 20U, 4U) == "65536:host,1048576:gpu:2,4194304:host,inf:mix:4:35");
    require(build_default_route_table(true, 1U << 20U, 2U) == "65536:host,1048576:gpu:2,inf:mix:2:35");
    require(build_default_route_table(true, 32768U, 2U) == "32768:gpu:1,262144:gpu:2,inf:gpu:2");
    require(build_default_route_table(false, 16U << 20U, 4U) == "32768:gpu:1,262144:gpu:2,inf:gpu:4");
    require(build_default_route_table(true, 16U << 20U, 2U, {0U, "gpu"}) == "32768:gpu:1,262144:gpu:2,inf:gpu:2");
    require(build_default_route_table(true, 16U << 20U, 2U, {0U, "host"}) == "32768:gpu:1,1048576:gpu:2,16777216:host,inf:mix:2:35");
    require(build_default_route_table(true, 16U << 20U, 2U, {0U, "mix"}) == "32768:gpu:1,1048576:gpu:2,inf:mix:2:35");
    require(build_default_route_table(true, 16U << 20U, 2U, {65536U, "gpu"}) == "65536:host,1048576:gpu:2,inf:gpu:2");
    require(build_default_route_table(true, 16U << 20U, 2U, {65536U, "mix"}) == "65536:host,1048576:gpu:2,inf:mix:2:35");
    require(build_default_route_table(true, 16U << 20U, 2U, {4096U, "gpu"}) == "4096:host,1048576:gpu:2,inf:gpu:2");
    require(build_default_route_table(true, 16U << 20U, 2U, {1048576U, "gpu"}) == "1048576:host,inf:gpu:2");
    require(build_default_route_table(true, 16U << 20U, 2U, {1048576U, "host"}) == "16777216:host,inf:mix:2:35");
    {
        bool bad_large = false;
        try { (void)parse_default_route_large_path("invalid"); } catch (const std::invalid_argument&) { bad_large = true; }
        require(bad_large);
        bool bad_host_max = false;
        try { (void)build_default_route_table(true, 16U << 20U, 2U, {1048577U, "host"}); } catch (const std::invalid_argument&) { bad_host_max = true; }
        require(bad_host_max);
    }
    // One dialect for every pair binary: both spellings of each USB4 kind, TCP endpoints and device lists.
    const auto dialect = pair_transport;
    for (const char* host : {"usb4auto", "usb4-auto"})
        require(parse_transport(host, dialect).kind == TransportKind::usb4_auto);
    for (const char* gpu : {"usb4gpu", "usb4-gpu"})
        require(parse_transport(gpu, dialect).kind == TransportKind::usb4_gpu);
    // Negotiation names the route in the caller's canonical spelling, whichever spelling was requested.
    for (const char* gpu : {"usb4gpu", "usb4-gpu"}) {
        require(negotiated_transport(gpu, false) == "usb4auto");
        require(negotiated_transport(gpu, true) == "usb4gpu");
    }
    require(negotiated_transport("usb4-auto:ignored", false) == "usb4auto");
    // MiniMax's route names.
    require(negotiated_transport("usb4-gpu", false, "usb4-auto", "usb4gpu") == "usb4-auto");
    require(negotiated_transport("usb4auto", true, "usb4-auto", "usb4gpu") == "usb4-auto");
    require(negotiated_transport("usb4-gpu", true, "usb4-auto", "usb4gpu") == "usb4gpu");
    require(negotiated_transport("tcp-listen:29872", false) == "tcp-listen:29872");
    const auto listen = parse_transport("tcp-listen:29872", dialect);
    require(listen.kind == TransportKind::tcp_listen && listen.port == 29872);
    const auto connect = parse_transport("tcp-connect:peer:29872", dialect);
    require(connect.kind == TransportKind::tcp_connect && connect.host == "peer" && connect.port == 29872);
    rejects("TCP-listen:29872", dialect);
    rejects("tcp-listen:", dialect);
    rejects("tcp-connect:peer:bad", dialect);
    // The RoCEv2 endpoints: same shape as TCP, its own kind (the route key must not collide with a TCP one).
    const auto rdma_listen = parse_transport("rdma-listen:17500", dialect);
    require(rdma_listen.kind == TransportKind::rdma_listen && rdma_listen.port == 17500);
    const auto rdma_connect = parse_transport("rdma-connect:peer:17500", dialect);
    require(rdma_connect.kind == TransportKind::rdma_connect && rdma_connect.host == "peer" &&
            rdma_connect.port == 17500);
    require(negotiated_transport("rdma-listen:17500", false) == "rdma-listen:17500");
    rejects("RDMA-listen:17500", dialect);
    rejects("rdma-listen:", dialect);
    rejects("rdma-connect:peer:bad", dialect);
    rejects("rdma-connect:peer", dialect);
    rejects("usb4_gpu_auto", dialect); // manifest mapping remains an app concern
    // The former kind/rest split, including ignored USB4 suffixes and the stoul/narrowing TCP behavior.
    require(parse_transport("usb4-auto:ignored", dialect).kind == TransportKind::usb4_auto);
    require(parse_transport("tcp-listen:65537suffix", dialect).port == 1);
    const auto devices = parse_transport("usb4:a,,b,", dialect);
    require(devices.kind == TransportKind::usb4_host && devices.devices == std::vector<std::string>({"a", "", "b"}));
    // A restricted dialect (no TCP, no RDMA, no device list, no suffix) still rejects what it does not admit.
    const TransportSpellings strict{.tcp = false, .devices = false, .usb_suffix = false, .rdma = false};
    require(parse_transport("usb4-auto", strict).kind == TransportKind::usb4_auto);
    require(parse_transport("usb4-gpu", strict).kind == TransportKind::usb4_gpu);
    rejects("tcp-listen:29872", strict);
    rejects("rdma-listen:17500", strict);
    rejects("usb4:a", strict);
    rejects("usb4auto:ignored", strict);
    rejects("usb4gpu:ignored", strict);
    // Link layout keys: the measured pair layouts are named by cables x host streams per cable x link rate.
    struct Stream { std::string xdomain; double link_gbps; };
    const std::vector<Stream> layout1{{"a", 40.0}, {"b", 40.0}, {"a", 40.0}, {"b", 40.0}};  // data0+data1 host, 2 cables
    const std::vector<Stream> layout2bq{{"a", 40.0}, {"b", 40.0}};                          // data0 host, data1 gpu_direct
    require(classify_link(layout1, false).key() == "usb4-host-2x2x40");
    require(classify_link(layout2bq, false).key() == "usb4-host-2x1x40");
    require(classify_link(layout2bq, true).key() == "usb4-host-2x1x40+direct");
    require(classify_link(std::vector<Stream>{{"a", 40.0}, {"a", 40.0}, {"b", 40.0}}, false).key() == "unknown");  // uneven
    const auto mixed = classify_link(std::vector<Stream>{{"a", 40.0}, {"b", 20.0}}, false);
    require(mixed.key() == "unknown" && !mixed.known());                                // mixed rate stays unqualified
    require(mixed.cable_gbps == std::vector<unsigned>({20U, 40U}));
    require(mixed.describe() == "unknown (mixed-rate 20+40 Gb/s, 1 stream/cable)");
    const auto mixed_same_cable = classify_link(std::vector<Stream>{{"a", 40.0}, {"a", 20.0}}, false);
    require(mixed_same_cable.key() == "unknown" && !mixed_same_cable.known());
    require(mixed_same_cable.cable_gbps == std::vector<unsigned>({20U, 40U}));
    require(mixed_same_cable.describe() == "unknown (mixed-rate 20+40 Gb/s, 2 stream/cable)");
    require(classify_link(std::vector<Stream>{{"", 40.0}, {"b", 40.0}}, false).key() == "unknown");                // no XDomain
    require(classify_link(std::vector<Stream>{}, false).key() == "unknown");
    constexpr std::string_view measured[] = {"usb4-host-2x2x40", "usb4-host-2x1x40"};
    require(measured_layout(classify_link(layout1, false), measured));
    require(measured_layout(classify_link(layout2bq, false), measured));
    require(!measured_layout(classify_link(layout2bq, true), measured));
    require(!measured_layout(classify_link(std::vector<Stream>{{"a", 40.0}}, false), measured));
    require(classify_rdma_link(25U, false).key() == "rdma-host-25");
    require(classify_rdma_link(25U, true).key() == "rdma-host-25+direct");
    require(classify_rdma_link(100U, false).key() == "rdma-host-100");
    require(classify_rdma_link(100U, true).key() == "rdma-host-100+direct");
    require(classify_rdma_link(0U, false).key() == "unknown");
    require(classify_rdma_link(0U, true).key() == "unknown");
    require(LinkLayout{2U, 2U, 40U, false, LinkKind::none}.key() == "unknown");
    require(!LinkLayout{2U, 2U, 40U, false, LinkKind::none}.known());
    constexpr std::string_view measured_rdma[] = {"usb4-host-2x2x40", "rdma-host-25+direct"};
    require(measured_layout(classify_rdma_link(25U, true), measured_rdma));
    require(!measured_layout(classify_rdma_link(25U, false), measured_rdma));
    require(!measured_layout(classify_rdma_link(100U, true), measured_rdma));
    std::cout << "PASS: one pair dialect, TCP and RDMA endpoints, USB4 devices, aliases, rejection contracts and link layout keys\n";
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
