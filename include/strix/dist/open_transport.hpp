#pragma once
// The single TCP/RDMA/USB4 opener. The host transport always owns control/small
// messages; a device exchange is returned separately for the size router.
// Pair binaries call open_pair(); Communicator(group, host, direct, max_bytes) accepts a null direct (host path).
#include "strix/dist/transport_spec.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/dist/link_layout.hpp"
#include "strix/env_flags.hpp"

#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace strix::dist {
struct OpenTransportOptions {
    TransportSpellings spellings = pair_transport;
    Usb4AutoOptions usb;
    bool replay_coherent = false;
    unsigned direct_limit = 0; // zero keeps the full negotiated GPU-direct set
};
struct OpenedTransport {
    std::unique_ptr<Transport> host;
    std::unique_ptr<DeviceExchange> direct;
    std::string receipt;
    Usb4Topology usb4_topology;  // negotiated host streams, empty for TCP or an explicit device list
    LinkLayout link_layout;      // negotiated pair link layout (USB4 or RDMA); unknown for TCP / explicit lists
};
inline OpenedTransport open_transport(const std::string& spec, const OpenTransportOptions& options) {
    const auto parsed = parse_transport(spec, options.spellings);
    OpenedTransport result;
    switch (parsed.kind) {
    case TransportKind::tcp_listen: result.host = tcp_listen(parsed.port, options.usb.timeout); return result;
    case TransportKind::tcp_connect: result.host = tcp_connect(parsed.host, parsed.port, options.usb.timeout); return result;
    case TransportKind::rdma_listen:
    case TransportKind::rdma_connect: {
        result.host = parsed.kind == TransportKind::rdma_listen ? rdma_listen(parsed.port, options.usb.timeout)
                                                                : rdma_connect(parsed.host, parsed.port, options.usb.timeout);
        // GPU-direct exchanges beside the host transport, for the size router (both ranks, same setting).
        // STRIX_RDMA_GPU_DIRECT unset or empty: attempted, and a pair that cannot (both ranks decline together) keeps
        // the host path with a receipt line; "0": off; any other value (1): required (a decline fails the open).
        const char* want = envcfg::text("STRIX_RDMA_GPU_DIRECT");
        const bool set = want != nullptr && *want != '\0';
        const bool required = set && envcfg::parse_flag(want, true);
        if (!set || required) {
            std::string direct_receipt;
            try {
                result.direct = rdma_gpu_direct(*result.host, rdma_gpu_direct_setup_from_env(), &direct_receipt);
                result.receipt = direct_receipt;
            } catch (const std::exception& e) {
                if (required || std::string(e.what()).find("declined") == std::string::npos) throw;
                result.receipt = std::string("rdma gpu-direct unavailable (") + e.what() + "): host path only";
            }
        }
        result.link_layout = classify_rdma_link(result.host->link_gbps(), result.direct != nullptr);
        return result;
    }
    case TransportKind::usb4_host: result.host = usb4_host(parsed.devices); return result;
    case TransportKind::usb4_auto:
    case TransportKind::usb4_gpu: break;
    }
    result.host = usb4_host_auto(options.usb, &result.usb4_topology);
    result.receipt = result.usb4_topology.receipt();
    if (parsed.kind == TransportKind::usb4_gpu) {
        // The host handshake identifies the global peer. Ring setup then runs over that established link.
        auto usb = options.usb;
        usb.rank = options.usb.link_rank();
        if (usb.peer != unspecified_peer) usb.peer = 1U - usb.rank;
        std::string why, direct_receipt;
        if (usb4_gpu_direct_streams(usb, *result.host, &why) == 0U)
            result.receipt += "; gpu-direct unavailable (" + why + "): host path only";
        else {
            GpuDirectSetup setup;
            setup.replay_coherent = options.replay_coherent;
            if (options.direct_limit && options.direct_limit < setup.max_streams)
                setup.max_streams = options.direct_limit;
            result.direct = usb4_gpu_direct(usb, result.usb4_topology, *result.host, setup, &direct_receipt);
            result.receipt += "; usb4 " + direct_receipt;
        }
    }
    result.link_layout = classify_link(result.usb4_topology.streams, result.direct != nullptr);
    return result;
}

// Opens one declared edge. For USB4, options.usb.layout/exclude select that edge's streams.
inline OpenedTransport open_peer(const std::string& spec, Group group, OpenTransportOptions options = {}) {
    if (!group.valid_link()) throw std::invalid_argument("dist transport: invalid peer group");
    options.usb.rank = group.rank;
    options.usb.peer = group.world == 2U ? unspecified_peer : group.peer_rank();
    options.usb.transport_capabilities = group.transport_capabilities;
    return open_transport(spec, options);
}

struct PairOptions {
    std::chrono::milliseconds timeout{std::chrono::seconds(180)};  // connect / first-stream wait
    std::uint16_t transport_capabilities = all_transport_capabilities;
    bool print_receipt = false;  // "usb4 topology: <receipt>" on stderr
    bool replay_coherent = false;
};
// Opens one rank of a two-rank pair. The caller may use opened.host for startup handshakes before it hands the result
// to the Communicator.
inline OpenedTransport open_pair(const std::string& spec, std::uint32_t rank, const PairOptions& pair = {}) {
    OpenTransportOptions options;
    options.usb.rank = rank;
    options.usb.timeout = pair.timeout;
    options.replay_coherent = pair.replay_coherent;
    options.usb.transport_capabilities = pair.transport_capabilities;
    auto opened = open_transport(spec, options);
    if (pair.print_receipt && !opened.receipt.empty()) std::fprintf(stderr, "usb4 topology: %s\n", opened.receipt.c_str());
    return opened;
}
} // namespace strix::dist
