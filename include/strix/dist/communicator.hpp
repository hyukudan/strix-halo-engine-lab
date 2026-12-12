#pragma once
#include "strix/dist/exchange_direction.hpp"
#include "strix/dist/staged_ready.hpp"
#include "strix/dist/transport_caps.hpp"
#include "strix/dist/host_wait.hpp"
#include "strix/dist/transport.hpp"

// One communicator per link in a distributed group: whole-message transport and device-buffer exchange.
//
// Wire format: a message is its payload followed by a 128-byte trailer, so the trailer is the last
// thing to arrive; its sequence number tells a receiver (or, later, a device poll on the receive window)
// that the payload before it is complete, and a mismatch in epoch, plan, rank, tag, sequence, size or
// CRC-32C fails the exchange. Message sizes always come from data both ranks already share (routes, rows,
// plan); no shape metadata travels.
//
// Synchronization contract (also for every future backend): the bytes of a device buffer leave only
// after the producing work is complete as seen by the CPU, and a receive buffer is reused only after the
// work reading it is complete as seen by the CPU. Implicit device-side fences are not relied on: memory
// written by HIP kernels publishes none to the DMA engines.

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace strix::dist {

class DeviceExchange; // gpu_direct.hpp

inline constexpr std::uint64_t trailer_magic = 0x31544c5254534944ULL; // "DISTRLT1"

struct Trailer {
    std::uint64_t magic = trailer_magic;
    std::uint64_t epoch = 0;
    std::uint64_t plan = 0;
    std::uint64_t sequence = 0;
    std::uint64_t request = 0;
    std::uint64_t bytes = 0;
    std::uint32_t rank = 0;
    std::uint32_t tag = 0;
    std::uint32_t layer = 0;
    std::uint32_t crc32c = 0;
    std::uint64_t staged_ns = 0; // sender's wall clock when the payload was staged (for clock-aligned traces)
    // STRIX_DIST_CRC_DEFER=1: the CRC of the sender's previous message when that one went with crc32c = 0
    // (flags & trailer_crc_deferred); carried_sequence is its sequence + 1, 0 when nothing is carried.
    std::uint64_t carried_sequence = 0;
    std::uint32_t carried_crc32c = 0;
    std::uint32_t flags = 0;
    std::uint64_t reserved[5] = {};
};
static_assert(sizeof(Trailer) == 128);
inline constexpr std::uint32_t trailer_crc_deferred = 1U; // this message's CRC travels in the next trailer
inline constexpr std::uint32_t trailer_host_control = 2U; // sent by exchange_host() (carries and checks like exchange())

// CRC-32C (Castagnoli) of the payload; SSE4.2 when available. STRIX_DIST_CRC_PARALLEL=1
// selects vector folding when supported, otherwise three independent chains on
// large inputs; both preserve the identical 32 bits.
[[nodiscard]] std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept;

[[nodiscard]] std::pair<std::unique_ptr<Transport>, std::unique_ptr<Transport>> memory_pair();
// TCP with TCP_NODELAY; the listener accepts one peer. Timeouts bound the connection setup and every
// later blocking send or receive.
[[nodiscard]] std::unique_ptr<Transport> tcp_listen(std::uint16_t port, std::chrono::milliseconds timeout);
[[nodiscard]] std::unique_ptr<Transport> tcp_connect(const std::string& host, std::uint16_t port, std::chrono::milliseconds timeout);
// RoCEv2 (RDMA) host transport: one RC queue pair per rank over the pair link, opened on the same spellings as TCP
// (rdma-listen:P / rdma-connect:H:P). The control descriptor stays a TCP socket (QP info exchange, RTS barrier,
// peer-death detection). Built when CMake finds the rdma-core headers and libibverbs (STRIX_USE_RDMA_TRANSPORT, Linux);
// otherwise both throw std::invalid_argument at open and the other transports are unaffected.
[[nodiscard]] std::unique_ptr<Transport> rdma_listen(std::uint16_t port, std::chrono::milliseconds timeout);
[[nodiscard]] std::unique_ptr<Transport> rdma_connect(const std::string& host, std::uint16_t port, std::chrono::milliseconds timeout);
// Host path of USB4 streams: `devices` are stream device files, opened read-write (both ranks list the
// paired streams in the same order). A message is split over the streams at 64-byte boundaries, in
// proportion to integer weights (equal when none are given; the trailer ends up in the last part); each
// stream has a persistent thread that writes its part and reads the peer's part of the same message.
// Diagnostic injection in the next retained data piece of the first host stream.
enum class Usb4IntegrityFault : std::uint8_t { bad_crc, lost_piece };
void arm_usb4_integrity_fault(Transport& transport, Usb4IntegrityFault fault);
[[nodiscard]] bool usb4_integrity_fault_pending(Transport& transport);

[[nodiscard]] std::unique_ptr<Transport> usb4_host(const std::vector<std::string>& devices,
                                                   const std::vector<std::uint32_t>& weights = {});
// The same transport over descriptors that are already open (the streams of a finished pairing, or socket
// pairs in tests); it owns and closes them. Messages shorter than `min_part` bytes per stream use fewer
// streams; a transfer without progress for `timeout` fails the transport.
[[nodiscard]] std::unique_ptr<Transport> usb4_host_descriptors(std::vector<int> fds, std::vector<std::string> names,
                                                               std::vector<std::uint32_t> weights, std::size_t min_part,
                                                               std::chrono::milliseconds timeout);

// Automatic pairing of every live USB4 stream between the two ranks (any cabling: straight or crossed,
// any number of cables, 20 or 40 Gb/s links).
//   1. Candidates: the stream entries of the layout file (keys "<service>/<stream>", e.g. "0-2.0/data0",
//      with "device"); a stream is opened only if the layout does not mark it unattached or unopenable
//      and its service is present in /sys/bus/thunderbolt/devices (a peer is attached on that port).
//      Link speed, lanes and the peer host come from sysfs; the layout's v2 fields are used when present.
//   2. Handshake on every opened stream (repeated until answered): protocol version, rank, process
//      nonce, local stream index and device number, host name; then an acknowledgement echoing the
//      peer's nonce and stream index, which proves both directions. Streams that stay silent or answer
//      one way only are closed and reported; streams answered by a different peer process or the same
//      rank fail the pairing.
//   3. The accepted pairs are ordered by rank 0's stream index; streams of one cable (one XDomain) are
//      grouped, and each cable's throughput is measured with a short exchange on all its streams.
//   4. Rank 0 sends the plan (stream order and integer striping weights, proportional to the measured
//      cable throughput and shared equally among the cable's streams); rank 1 checks it against its own
//      pairing and echoes it. Rank 0's environment can replace the weights (STRIX_DIST_USB4_WEIGHTS=W0,W1,...),
//      re-measure them with every cable at once (STRIX_DIST_USB4_CALIBRATE=joint, two rounds) and set the
//      streams per message size (STRIX_DIST_USB4_STREAMS=UP_TO:N,...); the plan carries all of it to rank 1.
// The detected topology is returned in `topology` (and its receipt() is the log line).
inline constexpr std::uint32_t unspecified_peer = ~std::uint32_t{0};

struct Usb4AutoOptions {
    std::uint32_t rank = 0;
    std::string layout;                          // empty: $STRIX_DIST_USB4_LAYOUT or /run/usb4stream-layout.json
    std::string sysfs = "/sys/bus/thunderbolt/devices";
    // Streams never to open (device files or layout keys); $STRIX_DIST_USB4_EXCLUDE (comma-separated) adds to it.
    std::vector<std::string> exclude;
    std::chrono::milliseconds timeout{60000};    // for the peer to appear on its first stream
    std::chrono::milliseconds grace{5000};       // for the remaining streams once one stream is paired
    std::size_t probe_bytes = std::size_t{16} << 20U; // per cable and direction; 0: weights from the link speed
    // Messages shorter than this per stream use fewer streams (rank 0's value, carried in the plan; 0 = always all;
    // $STRIX_DIST_USB4_MIN_PART overrides).
    std::size_t min_part_bytes = 0;
    // A transfer that makes no progress for this long fails the transport ($STRIX_DIST_USB4_TIMEOUT_MS overrides).
    std::chrono::milliseconds io_timeout{120000};
    // Exact set agreed by both ranks in the existing startup handshake.
    std::uint16_t transport_capabilities = all_transport_capabilities;
    // Global peer for this link. Keep the candidate streams scoped to the link through layout/exclude.
    // Omitting the peer keeps the original pair handshake.
    std::uint32_t peer = unspecified_peer;
    [[nodiscard]] std::uint32_t peer_rank() const noexcept { return peer == unspecified_peer ? 1U - rank : peer; }
    [[nodiscard]] std::uint32_t link_rank() const noexcept { return rank < peer_rank() ? 0U : 1U; }
};
struct Usb4StreamPair {
    std::string key;           // layout key of the local stream
    std::string device;        // local device file
    std::string xdomain;       // local XDomain (one per cable)
    std::string cable;         // the layout's cable label, if any
    std::int32_t domain = -1;
    std::int32_t usb4_port = -1;
    double link_gbps = 0.0;    // raw link rate, min of both directions
    std::uint32_t rank0_index = 0;
    std::int32_t remote_device = -1; // the peer's tbstream number
    std::uint32_t remote_index = 0;
    double measured_gbps = 0.0; // the cable's exchange throughput, one direction
    std::uint32_t weight = 0;
};
struct Usb4Topology {
    std::string local_host, remote_host, remote_unique_id;
    std::vector<Usb4StreamPair> streams;  // in striping order
    std::vector<std::string> rejected;    // candidates not used, with the reason
    std::size_t min_part_bytes = 0;
    [[nodiscard]] std::string receipt() const;
};
[[nodiscard]] std::unique_ptr<Transport> usb4_host_auto(const Usb4AutoOptions& options, Usb4Topology* topology = nullptr);
// The layout's streams as seen now: attached means its service is present in sysfs; gpu_direct means its
// configfs `gpu_direct` reads 1 (such streams are left to the GPU-direct path: see gpu_direct.hpp).
struct Usb4LayoutStream {
    std::string key, service, stream, device, configfs, xdomain;
    bool attached = false, gpu_direct = false;
};
[[nodiscard]] std::vector<Usb4LayoutStream> usb4_layout_streams(const Usb4AutoOptions& options);

// Device-memory transport (the zero-copy path of a USB4 stream with device buffers). Planned interface:
// windows are registered once; submit(window, bytes) may be called only after the CPU has seen the
// producer complete, and repost(window) only after the CPU has seen every reader of that window
// complete; completion of a receive is the trailer at the end of the window carrying the expected
// sequence. Not implemented yet.
class DirectTransport {
public:
    virtual ~DirectTransport() = default;
    virtual std::uint32_t register_window(void* device, std::size_t bytes) = 0;
    virtual void submit(std::uint32_t window, std::size_t bytes) = 0;
    virtual void repost(std::uint32_t window) = 0;
    virtual bool received(std::uint32_t window, std::uint64_t sequence) = 0;
};

struct Group {
    std::uint32_t rank = 0;
    std::uint32_t world = 2;
    std::uint64_t epoch = 0;
    std::uint64_t plan = 0;
    std::uint16_t transport_capabilities = all_transport_capabilities;
    // Global rank at the other end of this communicator. Legacy two-rank callers infer the peer.
    std::uint32_t peer = unspecified_peer;
    [[nodiscard]] std::uint32_t peer_rank() const noexcept {
        return peer == unspecified_peer && world == 2U && rank < world ? 1U - rank : peer;
    }
    [[nodiscard]] bool valid_link() const noexcept {
        return rank < world && peer_rank() < world && peer_rank() != rank;
    }
    // Link protocols (calibration authority and failure notices) still have just two endpoints.
    [[nodiscard]] std::uint32_t link_rank() const noexcept { return rank < peer_rank() ? 0U : 1U; }
};
struct Tag {
    std::uint32_t kind = 0;
    std::uint32_t layer = 0;
    std::uint64_t request = 0;
};
enum class TagKind : std::uint32_t { half_sum = 1, raw_slots = 2, argmax = 3, control = 4, engram_rows = 5 };

struct CommunicatorStats {
    std::uint64_t exchanges = 0;
    std::uint64_t bytes_sent = 0;
    double seconds = 0.0;  // wall time inside exchange()
    double stage = 0.0;    // device to pinned host copy, with the CPU wait for it and the producer
    double wire = 0.0;     // transport exchange, including the wait for the peer
    double check = 0.0;    // trailer and CRC checks, and the host to device copy being enqueued
    double overlap = 0.0;  // between start() returning and finish() being called (work enqueued meanwhile)
    double host_reuse_wait = 0.0; // ordinary pinned receive staging, caller wait
    double pipeline_reuse_wait = 0.0; // chunked receive staging, caller or worker wait
    double finish_wait = 0.0; // inside finish(), waiting for the progress thread
    std::chrono::steady_clock::time_point last_entry{};
    std::chrono::steady_clock::time_point last_staged{};   // payload staged, sending starts
    std::chrono::steady_clock::time_point last_received{}; // peer message complete
};

// Where a message of up to `up_to` bytes goes: the device exchange (GPU-direct) on `rings` rings (0: the engine's
// rule), or the host path. Routes are ordered by `up_to`; the last one covers every size. A mixed route
// (`host_percent` > 0, direct) sends the first host_percent % of the bytes (rounded down to 64 B, at most max_bytes)
// over the host path and the rest over the device exchange, both at once; each part lands at its own offset of the
// receive buffer, so the bytes delivered are the same as on either path alone.
struct Route {
    std::size_t up_to = 0;
    bool direct = true;
    unsigned rings = 0;
    unsigned host_percent = 0;
};
// The row of `routes` a message of `bytes` takes (the first whose up_to covers it, else the last). The table must not
// be empty. Communicator::route() and every reader of a route table (receipts, link policies) resolve through this.
[[nodiscard]] constexpr std::size_t route_index(std::span<const Route> routes, std::size_t bytes) noexcept {
    for (std::size_t i = 0; i < routes.size(); ++i)
        if (bytes <= routes[i].up_to) return i;
    return routes.size() - 1U;
}
// How the bytes of a route travel: the host transport, the device exchange, or a host head with a device tail.
enum class RoutePath : std::uint8_t { host = 0, device = 1, mixed = 2 };
[[nodiscard]] constexpr RoutePath route_path(const Route& route) noexcept {
    return !route.direct ? RoutePath::host : route.host_percent ? RoutePath::mixed : RoutePath::device;
}
[[nodiscard]] constexpr const char* route_path_name(RoutePath path) noexcept {
    return path == RoutePath::host ? "host" : path == RoutePath::device ? "gpu" : "mix";
}

class Communicator;

} // namespace strix::dist
