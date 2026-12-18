// The RoCEv2 (RDMA) host transport: one reliable-connected queue pair per rank over the pair link, opened by the
// same --transport spellings as TCP (rdma-listen:P / rdma-connect:H:P). It is for pairs linked by RoCE v2
// NICs: the message bytes move NIC-to-NIC (no kernel stack, no socket copies), while the TCP descriptor
// stays open as the control and liveness channel (QP info exchange, RTS barrier, peer-death detection).
//
// Wire protocol (one message = one RDMA WRITE WITH IMMEDIATE; the immediate carries the message sequence in its
// low 30 bits and the path in its top two: bit 31 = the registered big slot, bit 30 = zero-copy, neither = a window
// slot; rp::host_imm in dist_rdma_protocol.hpp):
//   sender, big path (every send(), and an exchange message too large for the window): copy the message into its
//             registered TX slot, post WRITE_WITH_IMM (wr_id = the sequence) on the send worker, wait the send
//             completion;
//   receiver: the immediate consumes one pre-posted receive token; every completion drained from the receive
//             queue goes through one dispatcher, whichever wait drained it: it checks the status, re-posts one
//             token, checks the always-on sequence against this rank's own 64-bit count of peer messages, and
//             queues the arrival — nothing is dropped. A big-path message is copied out of the registered RX slot
//             and acknowledged at once; a window message's data stays in its slot;
//   sender, big path continued: waits the acknowledgement before the TX slot may be reused (the peer may still be
//             copying the last message out of its RX slot), so at most one message is in flight per direction;
//   sender, window path (an exchange message of at most one window slot): posted from the calling thread — no
//             worker handoff, no acknowledgement. Before copying into TX slot k % N the sender waits the send
//             completion of message k-N (the reuse guard); every window write is signaled and its completion is
//             reaped lazily. A message at most as large as the driver's inline limit rides in the WQE, with no
//             slot and no guard needed.
// The receive queue is a pool of interchangeable token WQEs (a constant 16), all pointing at a scratch tail past
// the RX slot: either arrival may consume any token, and the acknowledgement's one byte must never land in a
// message slot. Every consumed completion re-posts one token at once, so the pool never runs dry — a token missing
// at the moment the peer's write lands would cost a millisecond-scale RNR retry (min_rnr_timer). 16 covers the
// in-flight bound (at most a couple of window messages, one registered-slot message and one acknowledgement per
// direction) many times over, and stays under the receive-queue depth.
//
// The control-descriptor handshake (RdmaInfo) is version 2: alongside the queue pair's parameters it carries the
// message-window configuration (a per direction bank of registered slots, STRIX_RDMA_WINDOW_SLOTS x
// STRIX_RDMA_WINDOW_MIB; 0 slots disables it). Both ranks must agree on it; a mismatch fails at open by name.
//
// The queue pair is set up the standard way: RESET -> INIT -> RTR -> RTS, the smaller of
// the two ports' active MTUs, GRH traffic class 0, retry_cnt 7, rnr_retry 7 (infinite: the wait loops above carry
// their own deadline), ACK timeout STRIX_RDMA_QP_TIMEOUT (default 14).
//
// Built against the machine's infiniband/verbs.h and libibverbs when CMake finds them (STRIX_USE_RDMA_TRANSPORT,
// default ON); without them this file compiles to stubs that fail at open, and TCP and USB4 are unaffected. The
// GID is chosen by address, never by a hardcoded index: RoCE v2 GID indices renumber when addresses change
// (STRIX_RDMA_DEV / STRIX_RDMA_GID_INDEX / STRIX_RDMA_SGID_IP override the choice).
//
// Waits spin on the completion queue for STRIX_RDMA_SPIN_US (default 10 us; 0 = block at once), then block on the
// completion channel until the NIC raises a completion event (no CPU while waiting); see wait_for. Waits for a
// message above STRIX_RDMA_SPIN_MAX_KIB (default 1024; 0 = spin at every size) block at once.

#if STRIX_HAVE_RDMA

#include "strix/dist/communicator.hpp"
#include "strix/dist/gpu_direct.hpp"

#include "strix/dist/transport.hpp"
#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"
#include "dist_rdma_protocol.hpp"

#include <sys/socket.h>
#include <sys/types.h>

#include <netinet/in.h>
#include <netinet/tcp.h>

#include <infiniband/verbs.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace strix::dist {
namespace rp = rdma_protocol;  // the wire rules, tested without hardware (tests/dist_rdma_protocol_tests.cpp)
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("dist transport: " + what); }

// Classifying a receive-queue completion. The queue is a FIFO: the next arrival consumes whichever receive WQE is
// at its head, so the two kinds of arrival (the peer's message WRITE WITH IMMEDIATE and its one-byte acknowledgement
// SEND) consume WQEs in arrival order, not in post order — the work request id says nothing about what arrived. Only
// the opcode does: a received RDMA WRITE WITH IMMEDIATE completes as IBV_WC_RECV_RDMA_WITH_IMM (the byte count and
// the immediate ride along), a plain SEND as IBV_WC_RECV.

std::string wc_status_text(int status) { return ibv_wc_status_str(static_cast<ibv_wc_status>(status)); }


// ---- device and GID selection ----------------------------------------------------------------------------------------

// The RoCE v2 GIDs of one device, from sysfs: the index, the 16 GID bytes and the type ("RoCE v2" or "RoCE v1").
// The type decides: a GID whose index moved under a renumbering must not be taken for
// RoCE v2 because its address matches.
std::vector<rp::GidEntry> read_gids(const std::string& device) {
    std::vector<rp::GidEntry> gids;
    const std::string base = "/sys/class/infiniband/" + device + "/ports/1/";
    for (int index = 0; index < 256; ++index) {
        std::FILE* raw = std::fopen((base + "gids/" + std::to_string(index)).c_str(), "r");
        if (!raw) break;
        char text[80] = {};
        const bool has = std::fgets(text, sizeof(text), raw) != nullptr;
        std::fclose(raw);
        if (!has) break;
        const std::optional<rp::Gid> gid = rp::parse_sysfs_gid(text);
        if (!gid) continue;
        std::string type;
        raw = std::fopen((base + "gid_attrs/types/" + std::to_string(index)).c_str(), "r");
        if (raw) {
            if (std::fgets(text, sizeof(text), raw)) {
                type = text;
                while (!type.empty() && (type.back() == '\n' || type.back() == '\r')) type.pop_back();
            }
            std::fclose(raw);
        }
        gids.push_back(rp::GidEntry{index, *gid, type});
    }
    return gids;
}

rp::Gid ipv4_mapped(const std::string& address) {
    const std::optional<rp::Gid> gid = rp::ipv4_mapped_gid(address);
    if (!gid) fail("STRIX_RDMA_SGID_IP is not an IPv4 address");
    return *gid;
}

// This rank's device, GID index and GID: STRIX_RDMA_DEV picks the device (else the one whose RoCE v2 GID table
// holds the address this rank's control connection came in on, STRIX_RDMA_SGID_IP overriding it), and
// STRIX_RDMA_GID_INDEX pins the index within it (else the matching one). GID indices renumber when addresses
// change, so nothing is hardcoded here.
struct RdmaEndpoint {
    std::string device;
    int gid_index = -1;
    ibv_gid gid{};
};

RdmaEndpoint find_endpoint(const std::string& control_local_ip) {
    const char* forced_device_env = envcfg::text("STRIX_RDMA_DEV");
    const char* forced_ip_env = envcfg::text("STRIX_RDMA_SGID_IP");
    std::string want_ip = forced_ip_env && *forced_ip_env ? forced_ip_env : control_local_ip;
    if (want_ip.empty()) fail("no local address for the RDMA GID match: set STRIX_RDMA_SGID_IP or STRIX_RDMA_DEV");
    // -1 (unset) = the index whose GID matches the address.
    const int forced_index = envcfg::number<int>("STRIX_RDMA_GID_INDEX", -1, -1, 255);

    int count = 0;
    ibv_device** devices = ibv_get_device_list(&count);
    if (!devices) fail("ibv_get_device_list failed (no RDMA devices?)");
    std::vector<std::string> names;
    for (int i = 0; i < count; ++i) names.emplace_back(ibv_get_device_name(devices[i]));
    ibv_free_device_list(devices);
    if (names.empty()) fail("no RDMA devices found");

    const rp::Gid want = ipv4_mapped(want_ip);
    std::vector<std::string> considered;
    for (const std::string& name : names) {
        if (forced_device_env && *forced_device_env && name != forced_device_env) continue;
        considered.push_back(name);
        const std::vector<rp::GidEntry> table = read_gids(name);
        if (const std::optional<std::size_t> pick = rp::pick_gid(table, want, forced_index)) {
            RdmaEndpoint endpoint{name, table[*pick].index, {}};
            std::memcpy(endpoint.gid.raw, table[*pick].gid.data(), sizeof(endpoint.gid.raw));
            return endpoint;
        }
    }
    std::string why = "no RoCE v2 GID for " + want_ip;
    if (forced_device_env && *forced_device_env) why += " on " + std::string(forced_device_env);
    why += " (devices: ";
    for (std::size_t i = 0; i < considered.size(); ++i) why += (i ? ", " : "") + considered[i];
    why += ")";
    fail(why);
}

// ---- the transport --------------------------------------------------------------------------------------------------

constexpr std::uint64_t token_wr_id = 0;  // every pre-posted receive is an interchangeable token: the opcode classifies an arrival, never the WQE's id
constexpr std::uint32_t info_magic = 0x314d4452;  // "RDM1"
constexpr std::uint32_t info_version = 3;  // 2: the message-window fields; 3: the zero-copy setting
constexpr std::uint32_t recv_sge_bytes = 64;      // a small SGE keeps a posted receive to one ring slot
constexpr std::uint32_t send_depth = 64;
constexpr std::uint32_t recv_depth = 64;
// The receive-token pool: a constant, not N+4. The in-flight bound is a couple of window messages plus at most one
// registered-slot message and one acknowledgement per direction, independent of the window size.
constexpr std::uint32_t token_pool = 16;
static_assert(token_pool <= recv_depth);
constexpr std::uint32_t cq_depth = 512;
constexpr std::size_t default_slot_bytes = 256UL * 1024UL * 1024UL;  // STRIX_RDMA_SLOT_MIB

// What the two ranks tell each other over the control descriptor before the queue pairs meet.
// The immediate of every message write: rp::host_imm (dist_rdma_protocol.hpp).

struct RdmaInfo {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t qpn;
    std::uint32_t psn;
    std::uint8_t gid[16];
    std::uint32_t active_mtu;
    std::uint64_t slot_bytes;
    std::uint64_t rx_base;  // the peer's receive slot: where this rank's writes land
    std::uint32_t rx_rkey;  // the peer's receive-slot key
    std::uint64_t window_base;       // the peer's window base; 0 when the window is disabled
    std::uint32_t window_rkey;       // the peer's window key
    std::uint64_t window_slot_bytes; // one window slot; 0 when the window is disabled
    std::uint32_t window_slots;      // window slot count; 0 = disabled
    std::uint32_t direct_enabled;    // STRIX_RDMA_DIRECT: register_direct is collective, so both ranks must agree
    std::uint32_t pad;
};
static_assert(sizeof(RdmaInfo) == 104);

// One job at a time, one thread: the exchange's send half (the receive half runs on the calling thread, as in
// TcpTransport). The job publishes its exception for exchange() to rethrow after the wait.
class Sender final {
public:
    Sender() : thread_([this] { run(); }) {}
    ~Sender() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    Sender(const Sender&) = delete;
    Sender& operator=(const Sender&) = delete;
    void post(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopped_) throw std::logic_error("dist: RDMA sender is retired");
            job_ = std::move(job);
            idle_ = false;
            error_ = nullptr;
        }
        cv_.notify_all();
    }
    bool wait_until(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!idle_) {
            if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) return false;
        }
        return true;
    }
    // The debug invariant behind one-thread-at-a-time send-CQ reaping: do_exchange joins the worker before it
    // returns, so the worker is idle whenever the caller runs a window exchange.
    bool idle() {
        std::lock_guard<std::mutex> lock(mutex_);
        return idle_;
    }
    std::exception_ptr take_error() {
        std::lock_guard<std::mutex> lock(mutex_);
        return error_;
    }

private:
    void run() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return !idle_ || stopped_; });
                if (stopped_) return;
                job = std::move(job_);
                job_ = nullptr;
            }
            try {
                job();
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                error_ = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                idle_ = true;
            }
            cv_.notify_all();
        }
    }
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::exception_ptr error_;
    bool idle_ = true;
    bool stopped_ = false;
};

// One entry of the receive pending queue: a message the dispatcher consumed and (on the big path) copied and
// acknowledged, waiting for the caller that expects it. The window path's data stays in its slot; only the
// big path's copy rides here.
struct PendingMessage {
    std::uint64_t sequence = 0;
    std::uint32_t bytes = 0;
    bool big_path = false;        // true: the data is in stash; false: it stays in its window slot
    std::vector<std::byte> stash; // the big-path copy (the old stash_message semantics)
    bool direct = false;          // zero-copy: the data is already in the caller's registered receive buffer
};

class RdmaGpuDirect;

class RdmaTransport final : public Transport {
    friend class RdmaGpuDirect;  // a GPU-direct exchange shares this transport's device, protection domain and endpoint
    // A zero-copy registered pair (register_direct): this rank's regions, the peer's RX region and grant word.
    struct DirectRegion {
        bool active = false;
        const std::byte* tx = nullptr;
        std::size_t tx_bytes = 0;
        std::byte* rx = nullptr;
        std::size_t rx_bytes = 0;
        ibv_mr* tx_mr = nullptr;
        ibv_mr* rx_mr = nullptr;
        std::uint64_t last_write = 0;  // the sequence of the last write posted from tx (unregister_direct waits for it)
        std::uint64_t peer_rx = 0;
        std::uint32_t peer_rx_rkey = 0;
        std::uint64_t peer_grant_addr = 0;
        std::uint32_t peer_grant_rkey = 0;
        std::uint64_t grant_sent = 0;  // the last grant this rank wrote to the peer
    };

public:
    RdmaTransport(int control_fd, std::chrono::milliseconds timeout, RdmaEndpoint endpoint, std::size_t slot_bytes,
                  std::uint32_t window_slots, std::uint64_t window_slot_bytes)
        : control_fd_(control_fd),
          timeout_(timeout),
          endpoint_(std::move(endpoint)),
          slot_bytes_(slot_bytes),
          window_slots_(window_slots),
          window_slot_bytes_(window_slot_bytes) {
        if (window_slots_ != 0 && window_slot_bytes_ > slot_bytes_)
            fail("the RDMA window slot (" + std::to_string(window_slot_bytes_) +
                 " bytes) exceeds the RDMA slot (" + std::to_string(slot_bytes_) +
                 "): lower STRIX_RDMA_WINDOW_MIB or raise STRIX_RDMA_SLOT_MIB");
        // The transport owns the control descriptor from here: a failed open (memlock, a handshake mismatch, a peer
        // that went away) releases it and everything taken so far, so a caller that falls back loses nothing.
        try {
            tx_ = allocate(slot_bytes);
            rx_ = allocate(slot_bytes + recv_sge_bytes);  // the message slot plus the scratch tail the receive WQEs use
            if (window_slots_ != 0) {
                window_tx_ = allocate(static_cast<std::size_t>(window_slots_) * window_slot_bytes_);
                window_rx_ = allocate(static_cast<std::size_t>(window_slots_) * window_slot_bytes_);
            }
            open_queue_pair();
            connect_with_peer();  // QP info over the control descriptor, RTR/RTS, receive tokens posted, barrier
        } catch (...) {
            teardown();
            ::close(control_fd_);
            std::free(tx_);
            std::free(rx_);
            std::free(window_tx_);
            std::free(window_rx_);
            throw;
        }
    }
    ~RdmaTransport() override {
        if (direct_sent_.load() != 0 || direct_fallback_.load() != 0 || direct_received_.load() != 0)
            std::fprintf(stderr, "rdma: zero-copy sent %llu fallback %llu received %llu (of %llu messages sent); "
                         "send-completion waits %llu, mean %.2f us\n",
                         static_cast<unsigned long long>(direct_sent_.load()),
                         static_cast<unsigned long long>(direct_fallback_.load()),
                         static_cast<unsigned long long>(direct_received_.load()),
                         static_cast<unsigned long long>(sent_.load()),
                         static_cast<unsigned long long>(direct_send_waits_.load()),
                         direct_send_waits_.load() ? static_cast<double>(direct_send_wait_ns_.load()) / 1e3 /
                                                         static_cast<double>(direct_send_waits_.load()) : 0.0);
        sender_.reset();
        teardown();
        ::close(control_fd_);
        std::free(tx_);
        std::free(rx_);
        std::free(window_tx_);
        std::free(window_rx_);
    }

    void send(std::span<const std::byte> message) override {
        std::size_t offset = 0;
        do {
            const std::size_t chunk_len = rp::big_chunk_bytes(message.size() - offset, slot_bytes_);
            const auto chunk = message.subspan(offset, chunk_len);
            const std::uint64_t sequence = ++sent_;
            // STRIX_RDMA_INJECT=skip-sequence=<n> (test fault): never post; the peer's receive of this message
            // then times out by name (bounded, no hang).
            if (injected_skip_ != 0 && sequence == injected_skip_) return;
            post_write(sequence, chunk);
            wait_send_completion(sequence, chunk_len);
            wait_acknowledgement(sequence, chunk_len);
            offset += chunk_len;
        } while (offset < message.size());
    }

    // The single receive dispatcher: every completion drained from recv_cq_, whichever caller drained it
    // (receive(), receive_window_message(), wait_acknowledgement(), do_exchange_chunked(), or the non-blocking
    // check in exchange_direct() — there is no recv_cq_ poll outside these paths). It classifies by opcode (the queue is a FIFO: the consumed token's id says nothing about which
    // arrival it was), checks the status, re-posts one token, checks the always-on sequence against this rank's
    // own 64-bit count of peer messages, and queues the arrival. Nothing is dropped: a second message in the same
    // CQ batch is queued like the first. The path comes from the immediate's path bits, never from the size — a
    // small send() lands in the big slot, and a window message never does.
    void on_recv_wc(const ibv_wc& wc) {
        if (wc.status != IBV_WC_SUCCESS) connection_failed("receive completion: " + wc_status_text(wc.status));
        post_one_receive(token_wr_id, scratch(), recv_sge_bytes, rx_mr_->lkey);  // tokens carry no data
        if (wc.opcode == IBV_WC_RECV) {  // a plain SEND: the peer's acknowledgement (the big path only)
            if (wc.byte_len != 1)
                connection_failed("a " + std::to_string(wc.byte_len) + "-byte completion is neither an "
                                  "acknowledgement nor a message");
            // The ack carries no sequence: it acknowledges the one big-path message this rank has outstanding
            // (at most one — the big path is synchronous: send() and do_exchange complete before the next
            // message). Record it as the acked point rather than counting acks: under mixed window/big-path
            // traffic the big-path sequences are a sparse subset of the shared counter, so an ack count no
            // longer equals a message count, and wait_acknowledgement's "acked_ >= sequence" (v1's, kept
            // verbatim) would never be met. With the window disabled every message is big-path and the acked
            // point equals the old count exactly.
            acked_.store(outstanding_large_.load(), std::memory_order_seq_cst);
            note_peer_response();
            return;
        }
        // WRITE_WITH_IMM: the message. The immediate carries the sequence in its low 30 bits and the path in its
        // top two (rp::host_imm). The sequence check is always on: any ordering or slot-reuse violation fails here
        // by name, and the trailer's own sequence check above the transport is the second line of defense.
        const std::uint64_t expected = ++received_;
        if (!rp::host_sequence_matches(wc.imm_data, expected))
            connection_failed("sequence mismatch: this rank expects message " + std::to_string(expected) +
                              ", the peer's completion carries " + std::to_string(wc.imm_data & rp::kImmSequence));
        if (rp::host_path(wc.imm_data) == rp::HostPath::direct) {  // zero-copy: the peer's NIC wrote the data into the caller's own buffer
            if (!direct_active())
                connection_failed("a direct message arrived but this rank has no registered region");
            pending_queue_.push_back(PendingMessage{expected, wc.byte_len, false, {}, true});
            ++direct_received_;
            ++queued_;
            note_peer_response();
            return;
        }
        if (rp::host_path(wc.imm_data) == rp::HostPath::big) {  // big path: copy out of the RX slot and acknowledge at once
            if (wc.byte_len > slot_bytes_)
                connection_failed("a " + std::to_string(wc.byte_len) + "-byte message exceeds the RDMA slot");
            PendingMessage m;
            m.sequence = expected;
            m.bytes = wc.byte_len;
            m.big_path = true;
            m.stash.resize(wc.byte_len);
            std::memcpy(m.stash.data(), rx_, wc.byte_len);  // the peer may reuse the slot as soon as this ack lands
            post_acknowledgement();
            pending_queue_.push_back(std::move(m));
        } else {  // window path: the data stays in its slot (slot = sequence % N on the full 64-bit value)
            if (window_slots_ == 0)
                connection_failed("a window-path message arrived but this rank has no window");
            if (wc.byte_len > window_slot_bytes_)
                connection_failed("a " + std::to_string(wc.byte_len) + "-byte message exceeds the window slot");
            pending_queue_.push_back(PendingMessage{expected, wc.byte_len, false, {}});
        }
        ++queued_;
        note_peer_response();
    }

    // Pop the queue head for `sequence`, checking the path (when the window is required) and the size, and copy
    // the message (or big-path chunk) into the caller's span. Returns bytes placed into `message`.
    std::size_t take_pending(std::span<std::byte> message, std::uint64_t sequence, bool require_window,
                             bool allow_chunk = false, bool continuation = false) {
        if (pending_queue_.empty() || pending_queue_.front().sequence != sequence)
            connection_failed("the receive queue does not hold message " + std::to_string(sequence));
        if (require_window && pending_queue_.front().big_path)
            connection_failed("expected message " + std::to_string(sequence) + " on the window, the peer sent it "
                              "on the big path");
        const PendingMessage m = std::move(pending_queue_.front());
        pending_queue_.pop_front();
        --queued_;
        if (continuation && !m.big_path)
            connection_failed("message " + std::to_string(sequence) +
                              " arrived on a non-big path in the middle of a chunked receive");
        const bool size_ok = allow_chunk
                                 ? rp::is_valid_big_chunk(m.big_path, m.bytes, message.size(), slot_bytes_, continuation)
                                 : (m.bytes == message.size());
        if (!size_ok)
            connection_failed("the peer sent " + std::to_string(m.bytes) + " bytes, this rank expected " +
                              std::to_string(message.size()));
        if (m.direct) {
            // The peer's NIC wrote it at the offset of this rank's own buffer (symmetric layouts); a buffer outside
            // every registered RX region cannot have received it.
            if (!in_direct_rx(message))
                connection_failed("message " + std::to_string(sequence) + " arrived zero-copy, but this rank's "
                                  "receive buffer is outside its registered region");
        } else if (m.big_path) {
            std::memcpy(message.data(), m.stash.data(), m.bytes);
        } else {
            const std::uint64_t slot = sequence % window_slots_;
            std::memcpy(message.data(),
                        static_cast<std::byte*>(window_rx_) + slot * window_slot_bytes_, m.bytes);
        }
        ++consumed_;
        note_peer_response();
        return m.bytes;
    }

    // The next peer message, on either path: it may already be queued (it arrived while this rank waited for
    // something else), so check the head before waiting. Oversized big-path messages (> slot_bytes_) arrive as
    // consecutive slot_bytes_-sized chunks and are reassembled into `message`.
    void receive(std::span<std::byte> message) override {
        std::size_t offset = 0;
        do {
            const auto remaining = message.subspan(offset);
            const std::uint64_t expected = consumed_.load(std::memory_order_relaxed) + 1;
            if (pending_queue_.empty() || pending_queue_.front().sequence != expected)
                wait_for(recv_cq_, recv_channel_, [this, expected](const ibv_wc& wc) {
                    on_recv_wc(wc);
                    return !pending_queue_.empty() && pending_queue_.front().sequence == expected;
                }, "receive", spin_for(remaining.size()));
            offset += take_pending(remaining, expected, false, message.size() > slot_bytes_, offset != 0);
        } while (offset < message.size());
    }

    // The window path's receive half: wait for the peer's next message (numbered by this rank's count of the peer's
    // messages, as in receive(): after a one-way send() the two ranks' send counts differ) on the window path, then
    // copy it out of its slot. No acknowledgement is posted: the window's correctness rests on the slot-reuse chain
    // (the peer posts message k+N only after N-2 of our exchanges have returned), and the always-on sequence check
    // turns any violation into a named failure.
    void receive_window_message(std::span<std::byte> message) {
        const std::uint64_t expected = consumed_.load(std::memory_order_relaxed) + 1;
        if (pending_queue_.empty() || pending_queue_.front().sequence != expected)
            wait_for(recv_cq_, recv_channel_, [this, expected](const ibv_wc& wc) {
                on_recv_wc(wc);
                return !pending_queue_.empty() && pending_queue_.front().sequence == expected;
            }, "receive", spin_for(message.size()));
        (void)take_pending(message, expected, true, false);
    }

    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override { do_exchange(out, in, nullptr, nullptr); }

    // The big path posts the write to the send worker before on_wire runs, so a caller that computes something
    // over `out` while the bytes move (the communicator's deferred CRC) gets that overlap for free: on_wire reads
    // `out`, and the worker's copy of it is a concurrent reader, never a writer. The window path copies into its
    // TX slot and posts before on_wire runs, then overlaps the wire time — the larger part — the same way. Either
    // way on_wire may read `out`; nothing writes it. Same bytes, same order, same integrity.
    void exchange_overlapped(std::span<const std::byte> out, std::span<std::byte> in, void (*on_wire)(void*),
                             void* context) override {
        do_exchange(out, in, on_wire, context);
    }

    // exchange_eager keeps the base default (exchange): every RDMA exchange already moves on the persistent send
    // worker plus the calling thread — there are no per-message threads for a latency-bound caller to bypass.

    void do_exchange(std::span<const std::byte> out, std::span<std::byte> in, void (*on_wire)(void*), void* context) {
        const std::uint64_t sequence = ++sent_;
        // STRIX_RDMA_INJECT=skip-sequence=<n> (test fault, off by default): this rank never posts message n.
        // The rest of the exchange still runs, so the failure surfaces by name and bounded: the peer's
        // always-on sequence check fails when our next message arrives (a window message), or this rank's own
        // waits time out (a big-path message, whose acknowledgement can never come).
        if (injected_skip_ != 0 && sequence == injected_skip_) {
            std::exception_ptr error;
            try {
                receive(in);  // the peer's message n still arrives and is consumed
                if (window_slots_ == 0 || out.size() > window_slot_bytes_) wait_acknowledgement(sequence);
            } catch (...) {
                error = std::current_exception();
                abort("RDMA injected skip");
            }
            if (error) std::rethrow_exception(error);
            return;
        }
        // Which messages take the window: exchange messages of at most one window slot. Both ranks derive sizes
        // from shared data and the handshake checks the window configuration, so the choice is symmetric. send()
        // never takes the window: its contract is full synchronous completion, and the receiver does not infer
        // the path from the size (the immediate carries it).
        if (out.size() > slot_bytes_ || in.size() > slot_bytes_) {
            do_exchange_chunked(sequence, out, in, on_wire, context);
            return;
        }
        if (window_slots_ != 0 && out.size() <= window_slot_bytes_) {
            do_exchange_window(sequence, out, in, on_wire, context);
            return;
        }
        worker_owns_send_cq_ = true;  // until the worker is joined below: only it reaps the send queue
        sender_->post([this, out, sequence] {
            post_write(sequence, out);
            wait_send_completion(sequence, out.size());
        });
        if (on_wire != nullptr) on_wire(context);  // overlaps the write in flight; see exchange_overlapped
        std::exception_ptr error;
        try {
            receive(in);
            wait_acknowledgement(sequence, out.size());
        } catch (...) {
            error = std::current_exception();
            abort("RDMA exchange failed");
        }
        if (!sender_->wait_until(std::chrono::steady_clock::now() + timeout_)) {
            abort_pair({pair::Failure::unknown_rank, pair::FailureReason::deadline}, "RDMA send worker timed out");
            throw std::runtime_error("dist transport: RDMA send worker timed out");
        }
        worker_owns_send_cq_ = false;
        // The worker's own failure (a slot overrun, a post error) is the root cause: with the write never posted
        // the peer receives nothing, and a bare receive timeout would hide it.
        if (std::exception_ptr worker_error = sender_->take_error()) std::rethrow_exception(worker_error);
        if (error) std::rethrow_exception(error);
    }

    // Oversized big-path exchange (out.size() > slot_bytes_ or in.size() > slot_bytes_): sends `out` in consecutive
    // slot_bytes_-sized chunks (one outstanding at a time, advancing on each peer ack) while receiving `in`
    // concurrently (either as big-path chunks or as a single zero-copy direct write from the peer).
    void do_exchange_chunked(std::uint64_t first_sequence, std::span<const std::byte> out, std::span<std::byte> in,
                             void (*on_wire)(void*), void* context) {
        std::size_t tx_offset = 0;
        std::size_t rx_offset = 0;
        bool tx_in_flight = false;
        std::uint64_t tx_seq = first_sequence;
        bool first_tx = true;
        bool rx_done = false;
        bool worker_timed_out = false;

        auto post_next_tx = [&] {
            const std::size_t chunk_len = rp::big_chunk_bytes(out.size() - tx_offset, slot_bytes_);
            const auto chunk = out.subspan(tx_offset, chunk_len);
            tx_seq = first_tx ? first_sequence : ++sent_;
            first_tx = false;
            tx_offset += chunk_len;
            worker_owns_send_cq_ = true;
            tx_in_flight = true;
            sender_->post([this, chunk, tx_seq] {
                try {
                    post_write(tx_seq, chunk);
                    wait_send_completion(tx_seq, chunk.size());
                } catch (...) {
                    abort("RDMA chunked send failed");
                    throw;
                }
            });
        };

        std::exception_ptr error;
        try {
            post_next_tx();
            if (on_wire != nullptr) on_wire(context);
            while (tx_in_flight || tx_offset < out.size() || !rx_done) {
                while (!rx_done) {
                    const std::uint64_t expected = consumed_.load(std::memory_order_relaxed) + 1;
                    if (pending_queue_.empty() || pending_queue_.front().sequence != expected) break;
                    const auto remaining = in.subspan(rx_offset);
                    rx_offset += take_pending(remaining, expected, false, in.size() > slot_bytes_, rx_offset != 0);
                    if (rx_offset >= in.size()) rx_done = true;
                }
                if (tx_in_flight && acked_.load() >= tx_seq) {
                    if (!sender_->wait_until(std::chrono::steady_clock::now() + timeout_)) {
                        worker_timed_out = true;
                        tx_in_flight = false;
                        abort_pair({pair::Failure::unknown_rank, pair::FailureReason::deadline},
                                   "RDMA send worker timed out");
                        throw std::runtime_error("dist transport: RDMA send worker timed out");
                    }
                    worker_owns_send_cq_ = false;
                    tx_in_flight = false;
                    if (std::exception_ptr worker_error = sender_->take_error()) std::rethrow_exception(worker_error);
                    outstanding_large_.store(0, std::memory_order_seq_cst);
                    if (tx_offset < out.size()) post_next_tx();
                    continue;
                }
                if (!tx_in_flight && rx_done) break;
                const std::uint64_t expected_rx = consumed_.load(std::memory_order_relaxed) + 1;
                (void)wait_for(
                    recv_cq_, recv_channel_,
                    [this, tx_in_flight, tx_seq, rx_done, expected_rx](const ibv_wc& wc) {
                        on_recv_wc(wc);
                        const bool ack_ready = tx_in_flight && acked_.load() >= tx_seq;
                        const bool rx_ready =
                            !rx_done && !pending_queue_.empty() && pending_queue_.front().sequence == expected_rx;
                        return ack_ready || rx_ready;
                    },
                    "exchange_chunked", std::chrono::microseconds(0));
            }
        } catch (...) {
            error = std::current_exception();
            abort("RDMA chunked exchange failed");
        }
        if (tx_in_flight && !worker_timed_out) {
            if (!sender_->wait_until(std::chrono::steady_clock::now() + timeout_)) {
                abort_pair({pair::Failure::unknown_rank, pair::FailureReason::deadline}, "RDMA send worker timed out");
                if (error) std::rethrow_exception(error);  // the root cause, not the worker timeout it led to
                throw std::runtime_error("dist transport: RDMA send worker timed out");
            }
            worker_owns_send_cq_ = false;
            outstanding_large_.store(0, std::memory_order_seq_cst);
        }
        if (std::exception_ptr worker_error = sender_->take_error()) std::rethrow_exception(worker_error);
        if (error) std::rethrow_exception(error);
    }

    // The window path, posted from the calling thread: no worker handoff (the worker is idle whenever a window
    // exchange runs — do_exchange joins it before returning — so send-CQ reaping stays on one thread at a time),
    // and no acknowledgement: the slot-reuse chain bounds the in-flight messages, and the receiver's always-on
    // sequence check turns any ordering or slot-reuse violation into a named failure.
    void do_exchange_window(std::uint64_t sequence, std::span<const std::byte> out, std::span<std::byte> in,
                            void (*on_wire)(void*), void* context) {
        assert(sender_->idle() && "the send worker must be idle during a window exchange");
        std::exception_ptr error;
        try {
            // TX-slot reuse guard: the send completion of the last message that used slot sequence % N must be
            // reaped before copying into it again. Messages 1..N have no previous user of their slot. An inline
            // write needs no guard (the data rides in the WQE, no slot), but running it unconditionally keeps one
            // code path; those completions are normally reaped long ago.
            if (sequence > window_slots_ &&
                reaped_through_.load(std::memory_order_relaxed) < sequence - window_slots_) {
                reap_send_completions();  // lazy, non-blocking
                if (reaped_through_.load(std::memory_order_relaxed) < sequence - window_slots_)
                    wait_for(send_cq_, send_channel_,
                             [this, sequence](const ibv_wc& wc) {  // a flush error fails by name here, not at the
                                 reap_wc(wc);                      // deadline: the guard's wait ends on any error
                                 return reaped_through_.load(std::memory_order_relaxed) >= sequence - window_slots_;
                             },
                             "window send-slot reuse", spin_for(out.size()));
            }
            assert(sequence <= window_slots_ ||
                   reaped_through_.load(std::memory_order_relaxed) >= sequence - window_slots_);
            const std::uint64_t slot = sequence % window_slots_;
            const std::uint64_t remote = peer_window_base_ + slot * window_slot_bytes_;
            const std::uint32_t imm = rp::host_imm(sequence, rp::HostPath::window);
            bytes_sent_ += out.size();
            if (out.size() <= static_cast<std::size_t>(inline_limit_)) {
                // Inline: the driver copies the data into the WQE at post time; no slot, no copy.
                post_write(sequence, out.data(), out.size(), remote, peer_window_rkey_, window_tx_mr_->lkey, imm);
            } else {
                auto* slot_ptr = static_cast<std::byte*>(window_tx_) + slot * window_slot_bytes_;
                std::memcpy(slot_ptr, out.data(), out.size());
                post_write(sequence, slot_ptr, out.size(), remote, peer_window_rkey_, window_tx_mr_->lkey, imm);
            }
            ++window_posted_;
            reap_send_completions();                   // lazy, non-blocking reap
            if (on_wire != nullptr) on_wire(context);  // runs while the bytes are on the wire (after the TX copy)
            receive_window_message(in);                // no ack: the window replaces the ack leg
        } catch (...) {
            error = std::current_exception();
            abort("RDMA window exchange failed");  // the peer may be waiting: end it at once, root cause below
        }
        if (error) std::rethrow_exception(error);
    }

    // Zero-copy registered regions (design: Phase 1b). Registration is collective: both ranks swap what they
    // registered over this transport and agree, or both decline.
    int register_direct(std::span<const std::byte> tx, std::span<std::byte> rx) override {
        struct Info {
            std::uint32_t magic, ok, slot, rx_rkey;
            std::uint64_t rx_base, rx_bytes, tx_bytes, grant_addr;
            std::uint32_t grant_rkey, pad;
        };
        static_assert(sizeof(Info) == 56);
        int slot = -1;
        for (int i = 0; i < kDirectRegions; ++i)
            if (!direct_[static_cast<std::size_t>(i)].active) { slot = i; break; }
        DirectRegion r;
        bool ok = direct_enabled_ && slot >= 0 && !tx.empty() && !rx.empty() && inline_limit_ >= 8;
        const char* failed_call = "";
        int failed_errno = 0;
        // The grant page and its registration are a pair (rp::acquire_registered): a registration that fails frees the
        // page too, so a later attempt registers again instead of finding a page and assuming its registration.
        if (ok && !rp::acquire_registered(
                      grant_page_, grant_mr_,
                      [] {
                          auto* page = static_cast<std::uint64_t*>(allocate(4096));
                          std::memset(page, 0, 4096);
                          return page;
                      },
                      [&](std::uint64_t* page) {
                          ibv_mr* mr = ibv_reg_mr(pd_, page, 4096, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
                          if (mr == nullptr) failed_errno = errno;
                          return mr;
                      },
                      [](std::uint64_t* page) { std::free(page); })) {
            ok = false;
            failed_call = "grant";
        }
        // Until both ranks agreed, the two registrations below belong to this attempt: a pair that declines, and an
        // agreement exchange that throws (a failed transport), release them.
        rp::Rollback attempt([&r] {
            if (r.tx_mr) (void)ibv_dereg_mr(r.tx_mr);
            if (r.rx_mr) (void)ibv_dereg_mr(r.rx_mr);
            r.tx_mr = r.rx_mr = nullptr;
        });
        if (ok) {
            // LOCAL_WRITE on the send region too: some providers refuse a zero-access user MR.
            r.tx_mr = ibv_reg_mr(pd_, const_cast<std::byte*>(tx.data()), tx.size(), IBV_ACCESS_LOCAL_WRITE);
            if (r.tx_mr == nullptr) { failed_call = "tx"; failed_errno = errno; }
            r.rx_mr = ibv_reg_mr(pd_, rx.data(), rx.size(), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            if (r.rx_mr == nullptr && failed_errno == 0) { failed_call = "rx"; failed_errno = errno; }
            ok = r.tx_mr != nullptr && r.rx_mr != nullptr;
        }
        if (ok) __atomic_store_n(&grant_page_[slot], std::uint64_t{0}, __ATOMIC_RELEASE);  // before the peer learns it
        Info mine{kDirectMagic, ok ? 1U : 0U, static_cast<std::uint32_t>(slot), ok ? r.rx_mr->rkey : 0U,
                  static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(rx.data())), rx.size(), tx.size(),
                  ok ? static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(grant_page_ + slot)) : 0U,
                  ok ? grant_mr_->rkey : 0U, 0U};
        Info peer{};
        exchange(std::as_bytes(std::span(&mine, 1)), std::as_writable_bytes(std::span(&peer, 1)));
        const bool agreed = ok && peer.magic == kDirectMagic && peer.ok == 1U && peer.slot == mine.slot &&
                            peer.rx_bytes == rx.size() && peer.tx_bytes == tx.size();
        if (!agreed) {  // `attempt` releases the registrations on the way out
            if (*failed_call)
                std::fprintf(stderr, "rdma: zero-copy %s registration failed: %s (tx %p + %zu: %s, rx %p + %zu: %s)\n",
                             failed_call, std::strerror(failed_errno), static_cast<const void*>(tx.data()), tx.size(),
                             r.tx_mr ? "ok" : "failed", static_cast<void*>(rx.data()), rx.size(), r.rx_mr ? "ok" : "failed");
            const char* const reason =
                !direct_enabled_ ? "STRIX_RDMA_DIRECT=0" : slot < 0 ? "no free region" :
                inline_limit_ < 8 ? "no inline grant" : tx.empty() || rx.empty() ? "the caller declined" :
                !ok ? "registration failed" :
                peer.ok != 1U ? "the peer declined" : "the peer's regions differ";
            strix::profile::record_decline(
                {"STRIX_RDMA_DIRECT", "1", "0", strix::profile::DeclineOrigin::backend, "rdma-zero-copy", reason},
                std::cerr);
            std::fprintf(stderr, "rdma: zero-copy region declined (%s; this rank %s, peer %s)\n",
                         reason, ok ? "ready" : "not ready", peer.ok == 1U ? "ready" : "not ready");
            return -1;
        }
        attempt.commit();
        r.active = true;
        r.tx = tx.data();
        r.tx_bytes = tx.size();
        r.rx = rx.data();
        r.rx_bytes = rx.size();
        r.peer_rx = peer.rx_base;
        r.peer_rx_rkey = peer.rx_rkey;
        r.peer_grant_addr = peer.grant_addr;
        r.peer_grant_rkey = peer.grant_rkey;
        direct_[static_cast<std::size_t>(slot)] = r;
        std::fprintf(stderr, "rdma: zero-copy region %d registered (tx %zu bytes, rx %zu bytes)\n", slot, tx.size(), rx.size());
        return slot;
    }
    [[nodiscard]] bool direct_capable() const noexcept override { return direct_enabled_; }
    void unregister_direct(int id) override {
        if (id < 0 || id >= kDirectRegions) return;
        auto& r = direct_[static_cast<std::size_t>(id)];
        if (!r.active) return;
        // A caller that orders its own reuse (reuse_ordered) did not wait for its last write's send completion: the
        // NIC may still be reading tx (or resending it). Deregistering under it would fail that write and the queue
        // pair with it, so wait for it first, unless the transport has already failed.
        if (!aborted_.load() && reaped_through_.load(std::memory_order_relaxed) < r.last_write) {
            try {
                (void)wait_for(send_cq_, send_channel_, [this, last = r.last_write](const ibv_wc& wc) {
                    reap_wc(wc);
                    return reaped_through_.load(std::memory_order_relaxed) >= last;
                }, "unregister_direct");
            } catch (...) {
                // A failed transport sends nothing more; the region can go.
            }
        }
        if (r.tx_mr) (void)ibv_dereg_mr(r.tx_mr);
        if (r.rx_mr) (void)ibv_dereg_mr(r.rx_mr);
        r = DirectRegion{};
    }
    void exchange_direct(std::span<const std::byte> out, std::span<std::byte> in, std::uint64_t sequence,
                         std::uint64_t grant, bool reuse_ordered = false) override {
        const int id = direct_pair(out, in);
        // Below STRIX_RDMA_DIRECT_MIN_BYTES there is little copy to save and the grant costs a WQE: both ranks see
        // the same size, so both skip the grant and the direct write for it.
        if (id < 0 || out.size() < direct_min_bytes_) {
            do_exchange(out, in, nullptr, nullptr);
            return;
        }
        auto& r = direct_[static_cast<std::size_t>(id)];
        std::exception_ptr error;
        try {
            // 1. This rank's grant, before any data of this exchange: RC orders it ahead of everything posted later.
            if (grant > r.grant_sent) {
                post_grant(r, grant);
                r.grant_sent = grant;
            }
        } catch (...) {
            error = std::current_exception();
            abort("RDMA grant failed");
        }
        if (error) std::rethrow_exception(error);
        // 2. Direct only with the peer's grant for this message (its NIC wrote it into this rank's grant word, ahead
        // of the peer's earlier data this rank has already received). Without it: the ordinary path, never an error.
        std::uint64_t peer_grant = __atomic_load_n(&grant_page_[id], __ATOMIC_ACQUIRE);
        if (peer_grant < sequence && direct_wait_.count() > 0) {
            // A peer entering this exchange a few microseconds later grants it then: spin up to direct_wait_.
            const auto until = std::chrono::steady_clock::now() + direct_wait_;
            do {
                cpu_relax();
                peer_grant = __atomic_load_n(&grant_page_[id], __ATOMIC_ACQUIRE);
            } while (peer_grant < sequence && std::chrono::steady_clock::now() < until);
            // For large transfers (> window_slot_bytes) where this rank already granted the peer, falling back to
            // the synchronous big path costs multiple large host memcpys plus an ack round trip while we would wait
            // for the peer anyway. Park in short low-CPU sleeps until the peer's grant lands.
            const long large_wait_ms =
                rp::large_direct_grant_wait_ms(static_cast<long>(direct_large_wait_.count()),
                                               static_cast<long>(direct_wait_.count()),
                                               static_cast<long>(timeout_.count()));
            if (peer_grant < sequence && large_wait_ms > 0 &&
                rp::should_wait_large_direct_grant(out.size(), in.size(), window_slot_bytes_, r.grant_sent, sequence)) {
                const auto cap = std::chrono::milliseconds(large_wait_ms);
                const auto big_until = std::chrono::steady_clock::now() + cap;
                const std::uint64_t expected_rx = consumed_.load(std::memory_order_relaxed) + 1;
                try {
                    ibv_wc wcs[8] = {};
                    while (peer_grant < sequence && std::chrono::steady_clock::now() < big_until) {
                        if (aborted_.load()) connection_failed("the transport was aborted");
                        check_control(0);
                        // RC orders the peer's grant RDMA_WRITE ahead of its data RDMA_WRITE_WITH_IMM.
                        // Draining recv_cq_ non-blockingly both ACKs any peer big-path chunk promptly and
                        // proves the peer did not grant this exchange if expected_rx has already landed.
                        const int n = ibv_poll_cq(recv_cq_, 8, wcs);
                        if (n < 0) connection_failed("ibv_poll_cq failed");
                        for (int i = 0; i < n; ++i) on_recv_wc(wcs[i]);
                        peer_grant = __atomic_load_n(&grant_page_[id], __ATOMIC_ACQUIRE);
                        if (peer_grant >= sequence) break;
                        if (!pending_queue_.empty() && pending_queue_.front().sequence == expected_rx) break;
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                        peer_grant = __atomic_load_n(&grant_page_[id], __ATOMIC_ACQUIRE);
                    }
                } catch (...) {
                    error = std::current_exception();
                    abort("RDMA direct grant wait failed");
                }
                if (error) std::rethrow_exception(error);
            }
        }
        if (peer_grant < sequence || out.size() != in.size()) {
            ++direct_fallback_;
            do_exchange(out, in, nullptr, nullptr);
            return;
        }
        const std::uint64_t seq = ++sent_;
        try {
            reap_send_completions();  // lazy, non-blocking: earlier writes this call did not wait for
            const auto offset = static_cast<std::uint64_t>(in.data() - r.rx);
            bytes_sent_ += out.size();
            if (injected_skip_ == 0 || seq != injected_skip_)
                post_write(seq, out.data(), out.size(), r.peer_rx + offset, r.peer_rx_rkey, r.tx_mr->lkey,
                           rp::host_imm(seq, rp::HostPath::direct));
            r.last_write = seq;
            ++direct_sent_;
            receive(in);  // the peer's message, on whichever path the peer took
            // 3. The NIC reads the caller's `out` until this write completes: wait for it before returning, unless the
            // caller orders the reuse of `out` itself (reuse_ordered).
            if (!reuse_ordered && reaped_through_.load(std::memory_order_relaxed) < seq &&
                (injected_skip_ == 0 || seq != injected_skip_)) {
                const auto w0 = std::chrono::steady_clock::now();
                (void)wait_for(send_cq_, send_channel_, [this, seq](const ibv_wc& wc) {
                    reap_wc(wc);
                    return reaped_through_.load(std::memory_order_relaxed) >= seq;
                }, "direct send completion", spin_for(out.size()));
                direct_send_wait_ns_ += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - w0).count());
                ++direct_send_waits_;
            }
        } catch (...) {
            error = std::current_exception();
            abort("RDMA direct exchange failed");
        }
        if (error) std::rethrow_exception(error);
    }

    [[nodiscard]] std::string name() const override { return "rdma"; }
    [[nodiscard]] unsigned link_gbps() const noexcept override { return link_gbps_; }
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }

    void abort(const std::string&) override {
        const bool first = !aborted_.exchange(true);
        if (first && qp_) {
            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_ERR;
            (void)ibv_modify_qp(qp_, &attr, IBV_QP_STATE);  // flush what is posted; the wait loops see it fail
        }
        (void)::shutdown(control_fd_, SHUT_RDWR);  // wake the peer's waits through its control descriptor
    }

    [[nodiscard]] std::string state() const override {
        std::string s = "rdma " + endpoint_.device + " gid-index " + std::to_string(endpoint_.gid_index) + " qpn " +
                        std::to_string(qpn_) + " sent " + std::to_string(sent_.load()) + " acked " +
                        std::to_string(acked_.load()) + " bytes " + std::to_string(bytes_sent_.load());
        if (window_slots_ != 0)
            s += " window " + std::to_string(window_slots_) + "x" +
                 std::to_string(window_slot_bytes_ / (1024UL * 1024UL)) + "MiB tokens " +
                 std::to_string(token_pool) + " posted " + std::to_string(window_posted_.load()) +
                 " reaped-through " + std::to_string(reaped_through_.load());
        else
            s += " window off";
        s += " received " + std::to_string(received_.load()) + " queue " + std::to_string(queued_.load());
        if (direct_active() || direct_sent_.load() != 0 || direct_fallback_.load() != 0)
            s += " direct sent " + std::to_string(direct_sent_.load()) + " fallback " +
                 std::to_string(direct_fallback_.load()) + " received " + std::to_string(direct_received_.load());
        return s;
    }

private:
    static void* allocate(std::size_t bytes) {
        void* memory = nullptr;
        if (::posix_memalign(&memory, 4096, bytes) != 0) fail("cannot allocate the RDMA slots (memlock?)");
        return memory;
    }
    // Zero-copy helpers.
    static bool direct_from_env() { return envcfg::flag("STRIX_RDMA_DIRECT", true); }
    // STRIX_RDMA_DIRECT_WAIT_US (default 5, 0 = none): how long exchange_direct waits for a missing grant.
    // STRIX_RDMA_DIRECT_MIN_BYTES (default 32768): smaller messages keep the ordinary path.
    static std::size_t direct_min_from_env() {
        return envcfg::number<std::size_t>("STRIX_RDMA_DIRECT_MIN_BYTES", 32768, 0, std::size_t{1} << 30);
    }
    static std::chrono::microseconds direct_wait_from_env() {
        return std::chrono::microseconds(envcfg::number<long>("STRIX_RDMA_DIRECT_WAIT_US", 5, 0, 1000));
    }
    bool direct_active() const noexcept {
        for (const auto& r : direct_) if (r.active) return true;
        return false;
    }
    // The registered pair holding both spans (out in its TX region, in in its RX region), or -1.
    int direct_pair(std::span<const std::byte> out, std::span<std::byte> in) const noexcept {
        for (int i = 0; i < kDirectRegions; ++i) {
            const auto& r = direct_[static_cast<std::size_t>(i)];
            if (!r.active) continue;
            if (out.data() >= r.tx && out.data() + out.size() <= r.tx + r.tx_bytes && in.data() >= r.rx &&
                in.data() + in.size() <= r.rx + r.rx_bytes)
                return i;
        }
        return -1;
    }
    bool in_direct_rx(std::span<std::byte> in) const noexcept {
        for (const auto& r : direct_)
            if (r.active && in.data() >= r.rx && in.data() + in.size() <= r.rx + r.rx_bytes) return true;
        return false;
    }
    // The grant: 8 bytes, inline (the WQE carries the value), unsignaled (the next signaled write retires it).
    void post_grant(const DirectRegion& r, std::uint64_t grant) {
        ibv_sge sge{static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(&grant)), 8, 0};
        ibv_send_wr wr{};
        wr.wr_id = 0;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_INLINE;
        wr.wr.rdma.remote_addr = r.peer_grant_addr;
        wr.wr.rdma.rkey = r.peer_grant_rkey;
        ibv_send_wr* bad = nullptr;
        std::lock_guard<std::mutex> lock(qp_mutex_);
        if (ibv_post_send(qp_, &wr, &bad) != 0) connection_failed("ibv_post_send (grant) failed");
    }
    // The tail of the registered RX region the receive WQEs point at: either arrival may consume either WQE, and a
    // one-byte acknowledgement landing here must never disturb a message being copied out of the slot in front of it.
    void* scratch() {
        return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(rx_) + slot_bytes_);
    }

    void open_queue_pair() {
        int count = 0;
        ibv_device** devices = ibv_get_device_list(&count);
        if (!devices) fail("ibv_get_device_list failed");
        ibv_device* found = nullptr;
        for (int i = 0; i < count && !found; ++i)
            if (endpoint_.device == ibv_get_device_name(devices[i])) found = devices[i];
        ibv_free_device_list(devices);
        if (!found) fail("RDMA device " + endpoint_.device + " is gone");
        context_ = ibv_open_device(found);
        if (!context_) fail("cannot open RDMA device " + endpoint_.device);

        ibv_port_attr port{};
        if (ibv_query_port(context_, 1, &port) != 0) fail("ibv_query_port failed on " + endpoint_.device);
        if (port.state != IBV_PORT_ACTIVE) fail("RDMA device " + endpoint_.device + " port 1 is not active");
        active_mtu_ = port.active_mtu;
        link_gbps_ = rp::rdma_port_link_gbps(port.active_width, port.active_speed);

        pd_ = ibv_alloc_pd(context_);
        if (!pd_) fail("ibv_alloc_pd failed");
        // One completion channel per queue: each queue has a single waiter at a time (the send worker waits on the send
        // queue, the calling thread on the receive queue), so an event never has to be shared between threads. The
        // channel descriptors are non-blocking: wait_for reads events only after poll() reported them.
        send_channel_ = ibv_create_comp_channel(context_);
        if (!send_channel_) fail("ibv_create_comp_channel (send) failed");
        recv_channel_ = ibv_create_comp_channel(context_);
        if (!recv_channel_) fail("ibv_create_comp_channel (receive) failed");
        make_nonblocking(send_channel_->fd);
        make_nonblocking(recv_channel_->fd);
        send_cq_ = ibv_create_cq(context_, static_cast<int>(cq_depth), nullptr, send_channel_, 0);
        if (!send_cq_) fail("ibv_create_cq (send) failed");
        recv_cq_ = ibv_create_cq(context_, static_cast<int>(cq_depth), nullptr, recv_channel_, 0);
        if (!recv_cq_) fail("ibv_create_cq (receive) failed");
        tx_mr_ = ibv_reg_mr(pd_, tx_, slot_bytes_, IBV_ACCESS_LOCAL_WRITE);
        if (!tx_mr_) fail(std::string("ibv_reg_mr over the ") + std::to_string(slot_bytes_) +
                          "-byte TX slot failed (errno " + std::to_string(errno) + "; memlock?)");
        rx_mr_ = ibv_reg_mr(pd_, rx_, slot_bytes_ + recv_sge_bytes,
                            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!rx_mr_) fail(std::string("ibv_reg_mr over the ") + std::to_string(slot_bytes_ + recv_sge_bytes) +
                          "-byte RX slot failed (errno " + std::to_string(errno) + "; memlock?)");
        if (window_slots_ != 0) {
            const std::size_t window_bytes = static_cast<std::size_t>(window_slots_) * window_slot_bytes_;
            window_tx_mr_ = ibv_reg_mr(pd_, window_tx_, window_bytes, IBV_ACCESS_LOCAL_WRITE);
            if (!window_tx_mr_)
                fail(std::string("ibv_reg_mr over the ") + std::to_string(window_bytes) +
                     "-byte TX window failed (errno " + std::to_string(errno) + "; memlock?)");
            window_rx_mr_ = ibv_reg_mr(pd_, window_rx_, window_bytes,
                                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            if (!window_rx_mr_)
                fail(std::string("ibv_reg_mr over the ") + std::to_string(window_bytes) +
                     "-byte RX window failed (errno " + std::to_string(errno) + "; memlock?)");
        }

        ibv_qp_init_attr init{};
        init.send_cq = send_cq_;
        init.recv_cq = recv_cq_;
        init.cap = ibv_qp_cap{send_depth, recv_depth, 1, 1, static_cast<std::uint32_t>(inline_request_)};
        init.qp_type = IBV_QPT_RC;
        qp_ = ibv_create_qp(pd_, &init);
        if (!qp_) fail("ibv_create_qp failed");
        inline_limit_ = init.cap.max_inline_data;  // the driver reports what it granted (>= the request, or 0)
        qpn_ = qp_->qp_num;
        psn_ = (qpn_ * 2654435761U) & 0xffffffU;

        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = 1;
        attr.pkey_index = 0;
        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(qp_, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0)
            fail("ibv_modify_qp RESET->INIT failed");
    }

    // The peer's RdmaInfo arrives over the control descriptor (both ranks send before they read), the queue pairs
    // meet (INIT -> RTR -> RTS), and a barrier confirms both are in RTS before either rank writes.
    void connect_with_peer() {
        RdmaInfo mine{};
        mine.magic = info_magic;
        mine.version = info_version;
        mine.qpn = qpn_;
        mine.psn = psn_;
        std::memcpy(mine.gid, endpoint_.gid.raw, sizeof(mine.gid));
        mine.active_mtu = static_cast<std::uint32_t>(active_mtu_);
        mine.slot_bytes = slot_bytes_;
        mine.rx_base = reinterpret_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(rx_));
        mine.rx_rkey = rx_mr_->rkey;
        mine.window_base = window_slots_ != 0
                               ? reinterpret_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(window_rx_))
                               : 0;
        mine.window_rkey = window_rx_mr_ != nullptr ? window_rx_mr_->rkey : 0;
        mine.window_slot_bytes = window_slot_bytes_;
        mine.window_slots = window_slots_;
        mine.direct_enabled = direct_enabled_ ? 1U : 0U;
        RdmaInfo theirs{};
        write_all(&mine, sizeof(mine));
        read_all(&theirs, sizeof(theirs));
        if (theirs.magic != info_magic) fail("the peer is not an RDMA rank");
        const std::string mismatch =
            rp::host_config_mismatch(rp::HostConfig{info_version, slot_bytes_, window_slots_, window_slot_bytes_, direct_enabled_ ? 1U : 0U},
                                     rp::HostConfig{theirs.version, theirs.slot_bytes, theirs.window_slots, theirs.window_slot_bytes,
                                                    theirs.direct_enabled});
        if (!mismatch.empty()) fail(mismatch);
        peer_rx_base_ = theirs.rx_base;
        peer_rx_rkey_ = theirs.rx_rkey;
        peer_window_base_ = theirs.window_base;
        peer_window_rkey_ = theirs.window_rkey;
        const int mtu = std::min(active_mtu_, static_cast<int>(theirs.active_mtu));
        if (mtu < 1 || mtu > 5) fail("bad RDMA path MTU (" + std::to_string(active_mtu_) + " vs " +
                                     std::to_string(theirs.active_mtu) + ")");

        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<ibv_mtu>(mtu);
        attr.dest_qp_num = theirs.qpn;
        attr.rq_psn = theirs.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.grh.dgid = ibv_gid{};
        std::memcpy(attr.ah_attr.grh.dgid.raw, theirs.gid, sizeof(theirs.gid));
        attr.ah_attr.grh.sgid_index = static_cast<std::uint8_t>(endpoint_.gid_index);
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        if (ibv_modify_qp(qp_, &attr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                               IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0)
            fail("ibv_modify_qp INIT->RTR failed");

        attr = ibv_qp_attr{};
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = qp_timeout();
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;  // infinite: the wait loops carry the deadline
        attr.sq_psn = psn_;
        attr.max_rd_atomic = 1;
        if (ibv_modify_qp(qp_, &attr,
                           IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                               IBV_QP_MAX_QP_RD_ATOMIC) != 0)
            fail("ibv_modify_qp RTR->RTS failed");

        // Post the receive tokens before the ready barrier: with the barrier first, the peer's first write
        // could land while this rank's receive queue was still empty — one RNR NAK retry per open (observed
        // in the T7 parity runs: responder out_of_buffer +1, requester rnr_nak_retry_err +1, steady state
        // flat). The tokens carry no data, and the barrier still guarantees both queue pairs are in RTS
        // before either rank writes.
        post_receives();

        write_all("rdma1", 5);
        char barrier[5] = {};
        read_all(barrier, 5);
        if (std::memcmp(barrier, "rdma1", 5) != 0) fail("the peer did not confirm the RDMA barrier");
    }

    // How long a wait spins before it blocks on the completion channel: STRIX_RDMA_SPIN_US, default 10 us, 0 = block at once.
    static std::chrono::microseconds spin_window() {
        return std::chrono::microseconds(envcfg::number<long>("STRIX_RDMA_SPIN_US", 10, 0, 1000000));
    }

    // How many payload bytes a work request may carry inside the WQE itself (IBV_SEND_INLINE): the NIC then skips the
    // DMA read of the payload. STRIX_RDMA_INLINE_BYTES, default 256, 0 = never inline; the driver may grant less.
    static int inline_bytes() {
        return envcfg::number<int>("STRIX_RDMA_INLINE_BYTES", 256, 0, 1024);
    }

    // STRIX_RDMA_INJECT: test-only fault injection, off by default. A comma-separated list of named faults; the
    // one implemented is skip-sequence=<n>: this rank never posts message n (the counter still advances), so
    // "a deliberately skipped sequence fails by name" is testable on hardware — the peer's always-on sequence
    // check fails when our next message arrives, and a big-path message times out this rank's own waits by
    // name. An invalid spec fails at open by name.
    static std::uint64_t inject_skip_sequence() {
        const char* raw = envcfg::text("STRIX_RDMA_INJECT");
        if (raw == nullptr || *raw == '\0') return 0;
        std::uint64_t skip = 0;
        const std::string spec(raw);
        std::size_t pos = 0;
        while (pos <= spec.size()) {
            const std::size_t comma = spec.find(',', pos);
            const std::string fault = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            pos = comma == std::string::npos ? spec.size() + 1 : comma + 1;
            if (fault.empty() || fault == "gpu-decline") continue;  // gpu-decline: RdmaGpuDirect reads it
            const std::string prefix = "skip-sequence=";
            if (fault.rfind(prefix, 0) != 0) fail("STRIX_RDMA_INJECT: unknown fault \"" + fault + "\"");
            const std::string value = fault.substr(prefix.size());
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(value.c_str(), &end, 10);
            if (value.empty() || end == nullptr || *end != '\0' || parsed == 0ULL)
                fail("STRIX_RDMA_INJECT: skip-sequence needs a positive integer, got \"" + value + "\"");
            skip = static_cast<std::uint64_t>(parsed);
        }
        return skip;
    }

    static void make_nonblocking(int fd) {
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) fail("cannot make the completion channel non-blocking");
    }

    static void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    static std::uint8_t qp_timeout() {
        // The local ACK timeout exponent: 4.096 us x 2^n per attempt.
        return static_cast<std::uint8_t>(envcfg::number<int>("STRIX_RDMA_QP_TIMEOUT", 14, 0, 31));
    }

    void post_receives() {
        // The token pool: interchangeable receive WQEs, all at the scratch tail. Every consumed completion re-posts
        // one token (the receive paths below), so the pool is kept full by construction; a missing token would cost
        // the peer's next write a millisecond-scale RNR retry.
        for (std::uint32_t i = 0; i < token_pool; ++i)
            post_one_receive(token_wr_id, scratch(), recv_sge_bytes, rx_mr_->lkey);
    }
    void post_one_receive(std::uint64_t wr_id, void* buffer, std::uint32_t bytes, std::uint32_t lkey) {
        ibv_sge sge{static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(buffer)), bytes, lkey};
        ibv_recv_wr wr{};
        wr.wr_id = wr_id;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        ibv_recv_wr* bad = nullptr;
        std::lock_guard<std::mutex> lock(qp_mutex_);
        const int rc = ibv_post_recv(qp_, &wr, &bad);
        if (rc != 0) fail("ibv_post_recv failed");
    }

    // One posted write: the data at `source` (a registered buffer — or, for an inline write, any readable memory:
    // the driver copies it into the WQE at post time), to the peer's `remote_addr` under `remote_rkey`, carrying
    // `imm` (rp::host_imm: the sequence in the low 30 bits, the path in the top two). Signaled: the window's reuse guard needs
    // the completion of every window write.
    void post_write(std::uint64_t sequence, const void* source, std::size_t bytes, std::uint64_t remote_addr,
                    std::uint32_t remote_rkey, std::uint32_t lkey, std::uint32_t imm) {
        ibv_sge sge{static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(source)),
                     static_cast<std::uint32_t>(bytes), lkey};
        ibv_send_wr wr{};
        wr.wr_id = sequence;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED | (bytes <= static_cast<std::size_t>(inline_limit_) ? IBV_SEND_INLINE : 0);
        wr.imm_data = imm;
        wr.wr.rdma.remote_addr = remote_addr;
        wr.wr.rdma.rkey = remote_rkey;
        ibv_send_wr* bad = nullptr;
        std::lock_guard<std::mutex> lock(qp_mutex_);
        const int rc = ibv_post_send(qp_, &wr, &bad);
        if (rc != 0) connection_failed("ibv_post_send (write) failed");
    }

    // The big path: copy into the registered TX slot and write to the peer's RX slot; the immediate marks the
    // big path (bit 31). Every send() and every oversized exchange message goes here, at every size; a message
    // larger than the slot arrives here as consecutive slot-sized chunks (rp::big_chunk_bytes).
    void post_write(std::uint64_t sequence, std::span<const std::byte> message) {
        if (message.size() > slot_bytes_)
            fail("internal: a big-path chunk of " + std::to_string(message.size()) + " bytes exceeds the RDMA slot (" +
                 std::to_string(slot_bytes_) + "); callers split larger messages into slot-sized chunks");
        // This message is now the one awaiting its acknowledgement (the dispatcher records it as the acked
        // point when the peer's ack lands). Set before the post: the peer can only acknowledge after it
        // receives the write. The big path is synchronous, so none may be outstanding: wait_acknowledgement
        // cleared the previous one before this exchange returned.
        assert(outstanding_large_.load(std::memory_order_seq_cst) == 0 &&
               "a big-path message is already awaiting its acknowledgement");
        outstanding_large_.store(sequence, std::memory_order_seq_cst);
        std::memcpy(tx_, message.data(), message.size());
        bytes_sent_ += message.size();
        post_write(sequence, tx_, message.size(), peer_rx_base_, peer_rx_rkey_, tx_mr_->lkey,
                   rp::host_imm(sequence, rp::HostPath::big));
    }

    // The one-byte acknowledgement of a big-path message. Unsignaled, except one in kAckSignalEvery: an unsignaled
    // WQE leaves the send queue only behind a later signaled one, and a rank that only receives (one-way send()s
    // from the peer) posts no write, so without these its send queue fills at send_depth acknowledgements. wr_id 0
    // is never a write's sequence: reap_wc and the send-completion waits pass over it. The send queue is reaped here
    // unless the send worker owns it (a big-path exchange in flight, whose own waits reap it).
    void post_acknowledgement() {
        ibv_sge sge{static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(tx_)), 1, tx_mr_->lkey};
        ibv_send_wr wr{};
        wr.wr_id = 0;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        const bool signal = ++acks_since_signal_ >= kAckSignalEvery;
        if (signal) acks_since_signal_ = 0;
        wr.send_flags = (inline_limit_ >= 1 ? static_cast<unsigned>(IBV_SEND_INLINE) : 0U) |
                        (signal ? static_cast<unsigned>(IBV_SEND_SIGNALED) : 0U);
        ibv_send_wr* bad = nullptr;
        {
            std::lock_guard<std::mutex> lock(qp_mutex_);
            const int rc = ibv_post_send(qp_, &wr, &bad);
            if (rc != 0) connection_failed("ibv_post_send (acknowledge) failed");
        }
        if (!worker_owns_send_cq_) reap_send_completions();
    }

    // One wait loop for every blocking wait: wait for a completion on `cq`, and keep watching the control descriptor
    // so a peer that aborts or dies ends the wait at once (as on TCP). Returns the work completion the predicate
    // accepted.
    //
    // The wait has two phases. For the first spin_window_ it spins on the completion queue: an exchange between the
    // ranks usually completes within tens of microseconds. After that it blocks until the NIC raises a completion
    // event, so a long wait (the peer computing, an idle server) costs no CPU. It used to sleep between polls, but a
    // sleep that short is not honoured on Linux: with the default 50 us timer slack, sleep_for(1 us) took about 55 us,
    // which put a flat ~55 us floor under every exchange (measured: 57 us for 64 bytes against 1.2 us for the raw
    // RDMA write). An event wake-up costs about 3 us over polling on the same hardware (perftest ib_send_lat).
    //
    // Blocking: arm the queue (ibv_req_notify_cq), poll it once more (a completion that landed between the last
    // poll and the arming raises no event), then poll() the completion channel together with the control descriptor.
    // The poll() timeout only bounds how late the deadline and an abort are noticed (abort() also shuts the control
    // descriptor down and flushes the queue pair, which wakes the wait at once); it is never used to pace the wait,
    // because on this platform a poll() timeout can overshoot by milliseconds (observed: 64 us returning after 16 ms).
    // Each queue has one waiter at a time, so one event channel per queue suffices. STRIX_RDMA_SPIN_US=0 blocks at once.
    [[nodiscard]] std::chrono::microseconds spin_for(std::size_t bytes) const noexcept {
        return std::chrono::microseconds(rp::effective_spin_us(spin_window_.count(), bytes, spin_max_bytes_));
    }

    template <typename Done>
    ibv_wc wait_for(ibv_cq* cq, ibv_comp_channel* channel, Done done, const char* what = "wait") {
        return wait_for(cq, channel, std::move(done), what, spin_window_);
    }

    template <typename Done>
    ibv_wc wait_for(ibv_cq* cq, ibv_comp_channel* channel, Done done, const char* what,
                    std::chrono::microseconds spin) {
        ibv_wc wcs[8] = {};
        ibv_wc accepted{};
        const auto begin = std::chrono::steady_clock::now();
        const auto deadline = begin + timeout_;
        const auto spin_end = begin + spin;
        unsigned passes = 0;
        for (;;) {
            if (aborted_.load()) connection_failed("the transport was aborted");
            if (drain(cq, wcs, done, accepted)) return accepted;
            auto now = std::chrono::steady_clock::now();
            if (now < spin_end) {
                if ((++passes & 63U) != 0U) {  // a cheap pass: the completion queue only
                    cpu_relax();
                    continue;
                }
                check_control(0);
                if (now > deadline) wait_timed_out(what);
                continue;
            }
            if (ibv_req_notify_cq(cq, 0) != 0) connection_failed("ibv_req_notify_cq failed");
            if (drain(cq, wcs, done, accepted)) return accepted;  // closes the arm-versus-arrival race
            now = std::chrono::steady_clock::now();
            if (now > deadline) wait_timed_out(what);
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count() + 1;
            pollfd fds[2] = {{channel->fd, POLLIN, 0}, {control_fd_, POLLIN, 0}};
            const int ready = ::poll(fds, 2, static_cast<int>(std::min<long long>(left, 20)));
            if (ready < 0 && errno != EINTR) connection_failed(std::string("poll failed: ") + std::strerror(errno));
            if (fds[0].revents & POLLIN) {
                // Every event must be acknowledged before the queue is destroyed; the channel is non-blocking, so the
                // loop ends when none is left.
                ibv_cq* event_cq = nullptr;
                void* event_context = nullptr;
                while (ibv_get_cq_event(channel, &event_cq, &event_context) == 0) ibv_ack_cq_events(event_cq, 1);
            }
            if (fds[1].revents != 0) check_control(fds[1].revents);
        }
    }

    // Polls `cq` once and hands the whole batch to the predicate. Every completion ibv_poll_cq returned is removed
    // from the queue ring, and the predicate carries side effects (counting an acknowledgement, stashing a message),
    // so it must see every one; the first accepted completion is kept and reported after the batch is drained.
    template <typename Done>
    bool drain(ibv_cq* cq, ibv_wc* wcs, Done& done, ibv_wc& accepted) {
        const int n = ibv_poll_cq(cq, 8, wcs);
        if (n < 0) connection_failed("ibv_poll_cq failed");
        bool got = false;
        for (int i = 0; i < n; ++i) {
            const bool is_match = done(wcs[i]);  // done() carries side effects: it must see every WC
            if (is_match && !got) {
                accepted = wcs[i];
                got = true;
            }
        }
        return got;
    }

    // Peer-liveness: a peer that aborts or dies closes the control descriptor. `revents` is what an earlier poll()
    // reported; 0 asks for a fresh non-blocking look.
    void check_control(short revents) {
        if (revents == 0) {
            pollfd p{control_fd_, POLLIN, 0};
            (void)::poll(&p, 1, 0);
            revents = p.revents;
        }
        if (revents & (POLLERR | POLLHUP | POLLNVAL)) connection_failed("the peer closed the control channel");
        if (revents & POLLIN) {
            // Non-blocking: the calling thread's waits and the GPU-direct progress thread may both have seen POLLIN,
            // and the one that finds the descriptor drained must not block in the read.
            char probe[16];
            const ssize_t n = ::recv(control_fd_, probe, sizeof(probe), MSG_DONTWAIT);
            if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
                connection_failed("the peer closed the control channel");
        }
    }

    [[noreturn]] void wait_timed_out(const char* what) {
        connection_failed(std::string(what) + ": the RDMA wait timed out after " + std::to_string(timeout_.count()) +
                          " ms");
    }

    // One send completion: check the status (a flush error fails by name here, at the thread that drains the
    // send CQ, not at some later deadline) and fold the wr_id — the sequence of the write it retires — into
    // reaped_through_. Completions on one QP retire in post order, so the maximum is the reaped-through point.
    // One thread drains the send CQ at a time (the worker for big-path messages, the caller for window ones;
    // do_exchange joins the worker before it returns), so the fold needs no lock.
    void reap_wc(const ibv_wc& wc) {
        if (wc.status != IBV_WC_SUCCESS) connection_failed("send completion: " + wc_status_text(wc.status));
        if (wc.wr_id > reaped_through_.load(std::memory_order_relaxed))
            reaped_through_.store(wc.wr_id, std::memory_order_relaxed);
    }
    // Lazy, non-blocking reap: fold whatever send completions have landed into reaped_through_.
    void reap_send_completions() {
        ibv_wc wcs[8] = {};
        const int n = ibv_poll_cq(send_cq_, 8, wcs);
        if (n < 0) connection_failed("ibv_poll_cq failed");
        for (int i = 0; i < n; ++i) reap_wc(wcs[i]);
    }

    void wait_send_completion(std::uint64_t sequence, std::size_t bytes = 0) {
        // reap_wc checks every completion's status and folds each write's sequence into reaped_through_ (writes
        // complete in post order); the wait ends once this write's completion is in, whoever reaped it.
        if (reaped_through_.load(std::memory_order_relaxed) >= sequence) return;
        (void)wait_for(send_cq_, send_channel_, [this, sequence](const ibv_wc& candidate) {
            reap_wc(candidate);
            return reaped_through_.load(std::memory_order_relaxed) >= sequence;
        }, "wait_send_completion", spin_for(bytes));
    }

    void wait_acknowledgement(std::uint64_t sequence, std::size_t bytes = 0) {
        if (acked_.load() < sequence)  // the ack may have landed while a receive drained it
            wait_for(recv_cq_, recv_channel_, [this, sequence](const ibv_wc& wc) {
                on_recv_wc(wc);  // the peer's next message may arrive in the same batch: queue it, never drop it
                return acked_.load() >= sequence;
            }, "wait_acknowledgement", spin_for(bytes));
        outstanding_large_.store(0, std::memory_order_seq_cst);  // acknowledged; none outstanding now
    }

    [[noreturn]] void connection_failed(const std::string& why) {
        record_failure({pair::Failure::unknown_rank, pair::FailureReason::link});
        fail(why);
    }

    void write_all(const void* data, std::size_t bytes) {
        const std::byte* cursor = static_cast<const std::byte*>(data);
        while (bytes > 0) {
            const auto n = ::send(control_fd_, cursor, bytes, MSG_NOSIGNAL);
            if (n <= 0) connection_failed(std::string("the control channel write failed: ") + std::strerror(errno));
            cursor += static_cast<std::size_t>(n);
            bytes -= static_cast<std::size_t>(n);
        }
    }
    void read_all(void* data, std::size_t bytes) {
        auto* cursor = static_cast<std::byte*>(data);
        while (bytes > 0) {
            const auto n = ::recv(control_fd_, cursor, bytes, 0);
            if (n == 0) connection_failed("the peer closed the control channel");
            if (n < 0) connection_failed(std::string("the control channel read failed: ") + std::strerror(errno));
            cursor += static_cast<std::size_t>(n);
            bytes -= static_cast<std::size_t>(n);
        }
    }

    void teardown() {
        if (qp_) (void)ibv_destroy_qp(qp_);
        for (auto& r : direct_) {
            if (r.tx_mr) (void)ibv_dereg_mr(r.tx_mr);
            if (r.rx_mr) (void)ibv_dereg_mr(r.rx_mr);
            r = DirectRegion{};
        }
        if (grant_mr_) (void)ibv_dereg_mr(grant_mr_);
        grant_mr_ = nullptr;
        std::free(grant_page_);
        grant_page_ = nullptr;
        if (window_rx_mr_) (void)ibv_dereg_mr(window_rx_mr_);
        if (window_tx_mr_) (void)ibv_dereg_mr(window_tx_mr_);
        if (rx_mr_) (void)ibv_dereg_mr(rx_mr_);
        if (tx_mr_) (void)ibv_dereg_mr(tx_mr_);
        if (recv_cq_) (void)ibv_destroy_cq(recv_cq_);
        if (send_cq_) (void)ibv_destroy_cq(send_cq_);
        if (recv_channel_) (void)ibv_destroy_comp_channel(recv_channel_);
        if (send_channel_) (void)ibv_destroy_comp_channel(send_channel_);
        if (pd_) (void)ibv_dealloc_pd(pd_);
        if (context_) (void)ibv_close_device(context_);
        qp_ = nullptr;
        window_rx_mr_ = nullptr;
        window_tx_mr_ = nullptr;
        rx_mr_ = nullptr;
        tx_mr_ = nullptr;
        recv_cq_ = nullptr;
        send_cq_ = nullptr;
        recv_channel_ = nullptr;
        send_channel_ = nullptr;
        pd_ = nullptr;
        context_ = nullptr;
    }

    int control_fd_;
    std::chrono::milliseconds timeout_;
    std::chrono::microseconds spin_window_ = spin_window();
    std::size_t spin_max_bytes_ = rp::spin_max_bytes_from_env();  // STRIX_RDMA_SPIN_MAX_KIB; 0 = spin at every size
    int inline_request_ = inline_bytes();
    std::uint64_t injected_skip_ = inject_skip_sequence();  // STRIX_RDMA_INJECT=skip-sequence=<n>; 0 = off
    std::uint32_t inline_limit_ = 0;
    RdmaEndpoint endpoint_;
    std::size_t slot_bytes_;
    std::uint32_t window_slots_ = 0;       // 0 = the message window is disabled (STRIX_RDMA_WINDOW_MIB=0)
    std::uint64_t window_slot_bytes_ = 0;  // one window slot in bytes; 0 when disabled
    void* tx_ = nullptr;
    void* rx_ = nullptr;
    void* window_tx_ = nullptr;  // the TX window bank: window_slots_ slots of window_slot_bytes_ bytes
    void* window_rx_ = nullptr;  // the RX window bank the peer writes into
    ibv_context* context_ = nullptr;
    ibv_pd* pd_ = nullptr;
    ibv_comp_channel* send_channel_ = nullptr;
    ibv_comp_channel* recv_channel_ = nullptr;
    ibv_cq* send_cq_ = nullptr;
    ibv_cq* recv_cq_ = nullptr;
    ibv_mr* tx_mr_ = nullptr;
    ibv_mr* rx_mr_ = nullptr;
    ibv_mr* window_tx_mr_ = nullptr;
    ibv_mr* window_rx_mr_ = nullptr;
    ibv_qp* qp_ = nullptr;
    std::uint32_t qpn_ = 0;
    std::uint32_t psn_ = 0;
    int active_mtu_ = 0;
    unsigned link_gbps_ = 0;
    std::uint64_t peer_rx_base_ = 0;
    std::uint32_t peer_rx_rkey_ = 0;
    std::uint64_t peer_window_base_ = 0;  // the peer's RX window bank; 0 when the window is disabled
    std::uint32_t peer_window_rkey_ = 0;
    std::mutex qp_mutex_;
    std::atomic<std::uint64_t> sent_{0};
    std::atomic<std::uint64_t> acked_{0};
    std::atomic<std::uint64_t> bytes_sent_{0};
    std::atomic<std::uint64_t> reaped_through_{0};  // send completions reaped through (a wr_id = sequence)
    std::atomic<std::uint64_t> window_posted_{0};   // window-path messages posted (state())
    std::atomic<std::uint64_t> outstanding_large_{0};  // the big-path message awaiting its ack; 0 = none
    std::atomic<bool> aborted_{false};
    // The receive pending queue: every arrival the dispatcher queued, waiting for the caller that expects it.
    // Only the calling thread touches the queue (every recv_cq_ wait runs on it); the counters mirror it for
    // state(), which other threads read.
    std::deque<PendingMessage> pending_queue_;
    std::atomic<std::uint64_t> received_{0};  // this rank's count of peer messages arrived (the sequence check)
    std::atomic<std::uint64_t> consumed_{0};  // the count handed to callers (receive()/receive_window_message())
    std::atomic<std::uint32_t> queued_{0};    // pending_queue_.size(), mirrored for state()
    std::unique_ptr<Sender> sender_ = std::make_unique<Sender>();
    // Calling thread only: set while the send worker runs a big-path write (it reaps the send queue then).
    bool worker_owns_send_cq_ = false;
    static constexpr std::uint32_t kAckSignalEvery = send_depth / 4;
    std::uint32_t acks_since_signal_ = 0;  // receive dispatcher (calling thread)
    // Zero-copy registered regions (register_direct). Touched by the caller of exchange_direct/register_direct
    // (one thread at a time, as every exchange), the dispatcher (direct_active, in_direct_rx) and teardown.
    static constexpr int kDirectRegions = 8;
    static constexpr std::uint32_t kDirectMagic = 0x5a43524dU;  // "MRCZ"
    std::array<DirectRegion, kDirectRegions> direct_{};
    std::uint64_t* grant_page_ = nullptr;  // word i: the peer's latest grant for region i (written by the peer's NIC)
    ibv_mr* grant_mr_ = nullptr;
    bool direct_enabled_ = direct_from_env();
    std::chrono::microseconds direct_wait_ = direct_wait_from_env();
    // STRIX_RDMA_DIRECT_LARGE_WAIT_MS (default 50, 0 = off): the large same-size exchange's grant wait.
    std::chrono::milliseconds direct_large_wait_{rp::direct_large_wait_ms_from_env()};
    std::size_t direct_min_bytes_ = direct_min_from_env();
    std::atomic<std::uint64_t> direct_sent_{0};
    std::atomic<std::uint64_t> direct_fallback_{0};
    std::atomic<std::uint64_t> direct_received_{0};
    std::atomic<std::uint64_t> direct_send_waits_{0};    // zero-copy sends whose completion was not yet reaped
    std::atomic<std::uint64_t> direct_send_wait_ns_{0};  // time those waits took
};

// GPU-direct exchanges over RDMA (DeviceExchange): device buffer to device buffer, no host copy of the payload.
// Per rank, a TX and an RX arena of `depth` slots in device memory, registered with the NIC through dma-buf at the
// GPU address (the address every SGE uses and the peer is told: a dma-buf MR's address space is its iova). Its own RC
// queue pair beside the host transport's, connected over that transport with both ranks at the same point, so device
// and host messages never share sequence numbers. One exchange s (1-based, both ranks in the same order and sizes):
//   start  (caller's stream): wait until TX slot (s - 1) % depth has been sent (tx_done >= s - depth: the progress
//          thread writes tx_done as it reaps send completions), device copy of `local` into the slot, an event.
//   progress thread: once that event is complete (the CPU witness that the slot holds the data: dma-buf
//          registrations do not track HIP work) and the peer has granted s (its RX slot is free), write a 64-byte
//          identity header inline into the peer's header ring, then the payload, the sequence as immediate, into the
//          peer's RX slot. When the peer's write for s has landed, check its header against this rank's own
//          exchange s (sequence, size, plan, request, tag, layer) and publish rx_flag = s.
//   finish (caller's stream): wait for rx_flag >= s, device copy of the RX slot into `remote`, an event. When the
//          progress thread sees that event complete, the slot is free again and it grants the peer s + depth (an
//          8-byte inline write into the peer's grant word; RC orders it ahead of this rank's later writes).
// Integrity: RoCE's per-packet ICRC and RC delivery (in order, retransmitted), plus the identity header; no payload
// CRC. Failure: an error status or a deadline (no progress within the timeout) poisons the exchange: rx_flag and
// tx_done jump to ~0 so every stream wait ends, the host transport is aborted so the peer's waits end, and failure()
// names the cause; start() and finish() throw from then on.
// Cancellation (DeviceCancellation): signal_cancel poisons the exchange the same way from any thread and frees
// nothing; retire_cancelled joins the progress thread. The arenas, the registrations and the queue pair stay until
// the destructor, so a caller still inside start() or finish() reads live storage.
class RdmaGpuDirect final : public DeviceExchange, public DeviceCancellation {
public:
    using Header = rp::GpuHeader;
    static constexpr std::uint32_t kInfoMagic = 0x44475244U;               // "DRGD"
    static constexpr std::uint32_t kInfoVersion = 2;  // 2: the part size
    static constexpr std::size_t kEvents = 256;     // per-sequence events: the host may run ahead of the device
    static constexpr std::size_t kGrantOffset = 3840;  // inbox page: headers at [0, depth * 64), the grant word here

    RdmaGpuDirect(RdmaTransport& host, RdmaGpuDirectSetup setup) : host_(host), setup_(setup) {
        if (setup_.depth < 2 || setup_.depth > 32) throw std::invalid_argument("rdma gpu-direct: depth must be 2..32");
        if (setup_.slot_bytes == 0) throw std::invalid_argument("rdma gpu-direct: zero slot size");
        stride_ = (setup_.slot_bytes + 4095) & ~std::size_t{4095};
        arena_bytes_ = (stride_ * setup_.depth + (std::size_t{2} << 20) - 1) & ~((std::size_t{2} << 20) - 1);
        // Local preparation can fail on one rank only (no dma-buf export, no registration): both ranks still swap
        // their readiness, and either both connect or both decline, so neither waits for a peer that gave up.
        std::string local_failure;
        try {
            setup_device();
            setup_queue_pair();
        } catch (const std::exception& e) {
            local_failure = e.what();
        }
        try {
            connect(local_failure);
        } catch (...) {
            release();
            throw;
        }
        try {
            thread_.start([this] { run(); });
        } catch (...) {
            release();
            throw;
        }
    }
    ~RdmaGpuDirect() override {
        if (tx_direct_count_ != 0 || tx_copy_count_ != 0)
            std::fprintf(stderr, "rdma gpu-direct: sends from the caller's buffer %llu, through the TX slot %llu (%zu registered regions, %llu evicted)\n",
                         static_cast<unsigned long long>(tx_direct_count_), static_cast<unsigned long long>(tx_copy_count_),
                         tx_regions_.size(), static_cast<unsigned long long>(tx_regions_.evictions()));
        stop_and_join();  // a no-op after retire_cancelled()
        release();
    }

    // Phase 1, any thread: no new exchange starts (start() and finish() throw), every stream wait and wait_retired()
    // ends, the host transport is aborted so the peer's waits end, and the progress thread leaves its loop. Nothing
    // is freed.
    void signal_cancel(const char* reason) noexcept override {
        try {
            fail(std::string("cancelled: ") + (reason != nullptr && *reason != '\0' ? reason : "no reason given"));
        } catch (...) {
            fail_flags();  // no memory for the text: the waits still end
        }
    }
    // Phase 2: the progress thread has ended when this returns, so it posts nothing more and queries no caller event.
    // Storage stays until the destructor. Nothing to retire unless the exchange was cancelled or has failed.
    void retire_cancelled() noexcept override {
        if (!failed_.load(std::memory_order_acquire)) return;
        stop_and_join();
    }

    [[nodiscard]] std::size_t capacity() const noexcept override { return setup_.slot_bytes; }
    [[nodiscard]] std::string name() const override { return "rdma-gpu-direct"; }
    [[nodiscard]] std::string receipt() const {
        return "rdma gpu-direct: " + host_.endpoint_.device + ", depth " + std::to_string(setup_.depth) + ", slot " +
               std::to_string(setup_.slot_bytes) + " bytes, dma-buf arenas " + std::to_string(arena_bytes_ >> 20) +
               " MiB per direction, parts " + (setup_.part_bytes ? std::to_string(setup_.part_bytes >> 10U) + " KiB" : std::string("off")) +
               ", qpn " + std::to_string(qp_->qp_num);
    }
    [[nodiscard]] std::string failure() const override {
        std::lock_guard lock(failure_mutex_);
        return failure_;
    }
    [[nodiscard]] DeviceExchangeStats stats() const override {
        std::lock_guard lock(stats_mutex_);
        return stats_;
    }

    void start(hipStream_t stream, const void* local, std::size_t bytes, const ExchangeIdentity& identity) override {
        throw_if_failed();
        if (bytes == 0 || bytes > setup_.slot_bytes || local == nullptr)
            throw std::invalid_argument("rdma gpu-direct: exchange of " + std::to_string(bytes) + " bytes (capacity " +
                                        std::to_string(setup_.slot_bytes) + ", both directions)");
        const std::uint64_t s = ++started_;
        // The event ring: the host may enqueue ahead of the device, but not by more than kEvents exchanges. Entry
        // (s - 1) % kEvents is reused only once exchange s - kEvents has retired (its copy-out done on the device and
        // its slot granted back): its events and bookkeeping are no longer read.
        if (s > kEvents) wait_retired(s - kEvents);
        Job job{s, bytes, Header{rp::kGpuHeaderMagic, s, bytes, identity.plan, identity.request, identity.tag, identity.layer, {0, 0}}};
        // Send straight from the caller's buffer when its allocation is registered (or registrable): no TX-slot copy.
        // The NIC reads it once the producer event says it is complete; finish() keeps the stream from reusing it
        // until the send completed. Otherwise the copy into TX slot (s - 1) % depth, as before.
        // Below STRIX_RDMA_GPU_TX_DIRECT_MIN_BYTES the slot copy is cheaper than the buffer lookup and the wait for the
        // send completion that a send from the caller's buffer costs (measured: 64 B / 20 KB +4% when sent directly).
        if (const TxRegion* region = tx_direct_ && bytes >= tx_direct_min_ ? tx_region(local, bytes, s) : nullptr) {
            job.tx_addr = static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(local));
            job.tx_lkey = region->handle->lkey;
            tx_from_caller_[(s - 1) % kEvents] = 1;
            ++tx_direct_count_;
        } else {
            auto* slot = tx_dev_ + ((s - 1) % setup_.depth) * stride_;
            if (s > setup_.depth)
                check(hipStreamWaitValue64(stream, flags_dev_ + kTxDone, s - setup_.depth, hipStreamWaitValueGte, ~std::uint64_t{0}),
                      "TX slot reuse wait");
            check(hipMemcpyAsync(slot, local, bytes, hipMemcpyDeviceToDevice, stream), "producer copy");
            tx_from_caller_[(s - 1) % kEvents] = 0;
            ++tx_copy_count_;
        }
        check(hipEventRecord(producer_[(s - 1) % kEvents], stream), "producer event");
        bytes_[(s - 1) % kEvents] = bytes;
        // Pipelining (STRIX_RDMA_GPU_PART_KIB): the message moves as `parts` writes; both ranks count parts the same way.
        const std::uint32_t parts = part_count(bytes);
        job.parts = parts;
        parts_base_[(s - 1) % kEvents] = parts_started_;
        parts_started_ += parts;
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back(job);
        }
        cv_.notify_all();
    }
    void finish(hipStream_t stream, void* remote) override {
        throw_if_failed();
        const std::uint64_t s = ++finished_;
        if (s > started_) throw std::logic_error("rdma gpu-direct: finish() without start()");
        const std::size_t bytes = bytes_[(s - 1) % kEvents];
        const std::uint32_t parts = part_count(bytes);
        auto* const slot = rx_dev_ + ((s - 1) % setup_.depth) * stride_;
        if (parts > 1) {
            // Each part is copied out as soon as it lands, while the later parts are still on the wire. The progress
            // thread publishes a message's last part only after its header check, so later work stays behind it.
            const std::uint64_t base = parts_base_[(s - 1) % kEvents];
            for (std::uint32_t i = 0; i < parts; ++i) {
                const std::size_t part = part_size(bytes), at = static_cast<std::size_t>(i) * part;
                check(hipStreamWaitValue64(stream, flags_dev_ + kRxParts, base + i + 1, hipStreamWaitValueGte, ~std::uint64_t{0}), "RX part wait");
                if (remote != nullptr)
                    check(hipMemcpyAsync(static_cast<std::byte*>(remote) + at, slot + at, std::min(part, bytes - at),
                                         hipMemcpyDeviceToDevice, stream), "consumer part copy");
            }
            // No separate wait for the header check: the last part is published only once the check has passed.
        } else {
            check(hipStreamWaitValue64(stream, flags_dev_ + kRxFlag, s, hipStreamWaitValueGte, ~std::uint64_t{0}), "RX wait");
            if (remote != nullptr)
                check(hipMemcpyAsync(remote, slot, bytes, hipMemcpyDeviceToDevice, stream), "consumer copy");
        }
        check(hipEventRecord(consumer_[(s - 1) % kEvents], stream), "consumer event");
        // Sent from the caller's buffer: later work on this stream may overwrite it only once the NIC has read it.
        if (tx_from_caller_[(s - 1) % kEvents] != 0)
            check(hipStreamWaitValue64(stream, flags_dev_ + kTxDone, s, hipStreamWaitValueGte, ~std::uint64_t{0}), "caller buffer reuse wait");
        {
            std::lock_guard lock(mutex_);
            consumers_.push_back(s);
        }
        cv_.notify_all();
    }

private:
    struct Job {
        std::uint64_t sequence = 0;
        std::size_t bytes = 0;
        Header header{};
        std::uint64_t tx_addr = 0;  // nonzero: send from this caller address (registered region), else from the TX slot
        std::uint32_t tx_lkey = 0;
        std::uint32_t parts = 1;
    };
    // Pipelining (rp::gpu_part_size): both ranks compute the parts from the same size and STRIX_RDMA_GPU_PART_KIB.
    [[nodiscard]] std::size_t part_size(std::size_t bytes) const noexcept { return rp::gpu_part_size(bytes, setup_.part_bytes); }
    [[nodiscard]] std::uint32_t part_count(std::size_t bytes) const noexcept { return rp::gpu_part_count(bytes, setup_.part_bytes); }
    // A caller allocation registered for direct sends, keyed by its range and HIP buffer id (a freed and reallocated
    // range gets a new id, so a stale registration is never used). Caller thread only. The cache is bounded
    // (rp::SendRegionCache): at kTxRegions entries the least recently used one whose sends have completed is
    // deregistered, so a caller that sends from ever new allocations does not keep an ever growing set of them pinned.
    // `failed`: not exportable or not registrable, the copy path without retrying.
    static constexpr std::size_t kTxRegions = 64;
    using TxRegion = rp::SendRegionCache<ibv_mr*>::Entry;
    const TxRegion* tx_region(const void* local, std::size_t bytes, std::uint64_t sequence) {
        hipDeviceptr_t base = nullptr;
        std::size_t size = 0;
        unsigned long long id = 0;
        auto* ptr = const_cast<void*>(local);
        if (hipMemGetAddressRange(&base, &size, ptr) != hipSuccess || base == nullptr) return nullptr;
        if (hipPointerGetAttribute(&id, HIP_POINTER_ATTRIBUTE_BUFFER_ID, ptr) != hipSuccess) return nullptr;
        const auto b = reinterpret_cast<std::uintptr_t>(base);
        if (reinterpret_cast<std::uintptr_t>(local) + bytes > b + size) return nullptr;
        const auto release = [](ibv_mr* mr) { (void)ibv_dereg_mr(mr); };
        if (TxRegion* hit = tx_regions_.find(b, size, id)) {
            if (hit->failed) return nullptr;
            hit->last_send = sequence;
            return hit;
        }
        // A new allocation: any registration overlapping it belongs to a freed buffer (its sends are done: finish()
        // kept its stream behind them). Release it, so the freed pages are not kept pinned.
        tx_regions_.drop_overlapping(b, size, release);
        // Room for it: a region may go once the NIC has read its last send, which tx_done states (the progress thread
        // publishes it as it reaps send completions; a failed exchange publishes the top value: nothing is in flight).
        const std::uint64_t sent_through = std::atomic_ref<std::uint64_t>(flags_host_[kTxDone]).load(std::memory_order_acquire);
        TxRegion* found = tx_regions_.admit(b, size, id, sent_through, release);
        if (found == nullptr) return nullptr;  // every cached region has a send in flight: this exchange takes the slot copy
        int fd = -1;
        if (hipMemGetHandleForAddressRange(&fd, base, size, hipMemRangeHandleTypeDmaBufFd, 0) != hipSuccess) return nullptr;
        ibv_mr* const mr = ibv_reg_dmabuf_mr(host_.pd_, 0, size, static_cast<std::uint64_t>(b), fd, IBV_ACCESS_LOCAL_WRITE);
        ::close(fd);
        if (mr == nullptr) return nullptr;
        found->handle = mr;
        found->failed = false;
        found->last_send = sequence;
        return found;
    }
    struct Info {
        std::uint32_t magic, version, ok, qpn, psn;
        std::uint8_t gid[16];
        std::uint32_t mtu, depth;
        std::uint64_t stride, slot_bytes, rx_base;
        std::uint32_t rx_rkey, inbox_rkey;
        std::uint64_t inbox_base, part_bytes;
    };
    static constexpr std::size_t kRxFlag = 0, kTxDone = 8, kRxParts = 16;  // u64 indices in the host-mapped flag page

    static void check(hipError_t e, const char* what) {
        if (e != hipSuccess) throw std::runtime_error(std::string("rdma gpu-direct: ") + what + ": " + hipGetErrorString(e));
    }
    void throw_if_failed() const {
        if (failed_.load(std::memory_order_acquire)) throw std::runtime_error("rdma gpu-direct: " + failure());
    }

    // STRIX_RDMA_INJECT=gpu-decline (test fault, one rank): this rank's local GPU-direct setup fails, so the collective
    // decline (both ranks give up together, the pair keeps the host path) is testable on hardware that supports it.
    static bool inject_decline() {
        const char* raw = envcfg::text("STRIX_RDMA_INJECT");
        return raw != nullptr && std::string(",") .append(raw).append(",").find(",gpu-decline,") != std::string::npos;
    }
    void setup_device() {
        if (inject_decline()) throw std::runtime_error("injected local failure (STRIX_RDMA_INJECT=gpu-decline)");
        check(hipMalloc(reinterpret_cast<void**>(&tx_dev_), arena_bytes_), "TX arena");
        check(hipMalloc(reinterpret_cast<void**>(&rx_dev_), arena_bytes_), "RX arena");
        check(hipMemset(tx_dev_, 0, arena_bytes_), "TX arena");
        check(hipMemset(rx_dev_, 0, arena_bytes_), "RX arena");
        const auto reg = [&](std::byte* base, int access, const char* what) {
            int fd = -1;
            const hipError_t e = hipMemGetHandleForAddressRange(&fd, base, arena_bytes_, hipMemRangeHandleTypeDmaBufFd, 0);
            if (e != hipSuccess) throw std::runtime_error(std::string("rdma gpu-direct: dma-buf export of the ") + what +
                                                          " arena failed: " + hipGetErrorString(e));
            // iova = the GPU address: the SGEs and the peer use the same address the arena has on the device.
            ibv_mr* mr = ibv_reg_dmabuf_mr(host_.pd_, 0, arena_bytes_, static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(base)),
                                           fd, access);
            const int err = errno;
            ::close(fd);
            if (mr == nullptr) throw std::runtime_error(std::string("rdma gpu-direct: ibv_reg_dmabuf_mr over the ") + what +
                                                        " arena failed: " + std::strerror(err));
            return mr;
        };
        tx_mr_ = reg(tx_dev_, IBV_ACCESS_LOCAL_WRITE, "TX");
        rx_mr_ = reg(rx_dev_, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE, "RX");
        if (::posix_memalign(reinterpret_cast<void**>(&inbox_), 4096, 4096) != 0) throw std::runtime_error("rdma gpu-direct: inbox");
        std::memset(inbox_, 0, 4096);
        inbox_mr_ = ibv_reg_mr(host_.pd_, inbox_, 4096, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (inbox_mr_ == nullptr) throw std::runtime_error("rdma gpu-direct: inbox registration failed");
        check(hipHostMalloc(reinterpret_cast<void**>(&flags_host_), 4096, hipHostMallocMapped | hipHostMallocCoherent), "flags");
        check(hipHostGetDevicePointer(reinterpret_cast<void**>(&flags_dev_), flags_host_, 0), "flags");
        std::memset(flags_host_, 0, 4096);
        for (std::size_t i = 0; i < kEvents; ++i) {
            check(hipEventCreateWithFlags(&producer_[i], hipEventDisableTiming), "producer events");
            check(hipEventCreateWithFlags(&consumer_[i], hipEventDisableTiming), "consumer events");
        }
    }
    void setup_queue_pair() {
        const rp::GpuQueueDepths queues = rp::gpu_queue_depths(setup_.depth);
        recv_depth_ = queues.receive;
        send_cq_ = ibv_create_cq(host_.context_, static_cast<int>(queues.completion), nullptr, nullptr, 0);
        recv_cq_ = ibv_create_cq(host_.context_, static_cast<int>(queues.completion), nullptr, nullptr, 0);
        if (send_cq_ == nullptr || recv_cq_ == nullptr) throw std::runtime_error("rdma gpu-direct: ibv_create_cq failed");
        ibv_qp_init_attr init{};
        init.send_cq = send_cq_;
        init.recv_cq = recv_cq_;
        init.cap = ibv_qp_cap{queues.send, queues.receive, 1, 1, 128};  // every granted slot's parts in flight
        init.qp_type = IBV_QPT_RC;
        qp_ = ibv_create_qp(host_.pd_, &init);
        if (qp_ == nullptr) throw std::runtime_error("rdma gpu-direct: ibv_create_qp failed");
        if (init.cap.max_inline_data < sizeof(Header)) throw std::runtime_error("rdma gpu-direct: no 64-byte inline writes");
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = 1;
        attr.pkey_index = 0;
        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(qp_, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0)
            throw std::runtime_error("rdma gpu-direct: ibv_modify_qp RESET->INIT failed");
    }
    void connect(const std::string& local_failure) {
        Info mine{};
        mine.magic = kInfoMagic;
        mine.version = kInfoVersion;
        mine.ok = local_failure.empty() ? 1U : 0U;
        if (!local_failure.empty()) {
            Info theirs{};
            host_.exchange(std::as_bytes(std::span(&mine, 1)), std::as_writable_bytes(std::span(&theirs, 1)));
            throw std::runtime_error("rdma gpu-direct declined on this rank: " + local_failure);
        }
        mine.qpn = qp_->qp_num;
        mine.psn = (qp_->qp_num * 2654435761U) & 0xffffffU;
        std::memcpy(mine.gid, host_.endpoint_.gid.raw, sizeof(mine.gid));
        mine.mtu = static_cast<std::uint32_t>(host_.active_mtu_);
        mine.depth = setup_.depth;
        mine.stride = stride_;
        mine.slot_bytes = setup_.slot_bytes;
        mine.part_bytes = setup_.part_bytes;
        mine.rx_base = static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(rx_dev_));
        mine.rx_rkey = rx_mr_->rkey;
        mine.inbox_rkey = inbox_mr_->rkey;
        mine.inbox_base = static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(inbox_));
        Info theirs{};
        host_.exchange(std::as_bytes(std::span(&mine, 1)), std::as_writable_bytes(std::span(&theirs, 1)));
        if (theirs.magic != kInfoMagic || theirs.version != kInfoVersion)
            throw std::runtime_error("rdma gpu-direct: the peer did not set up the same GPU-direct exchange");
        if (theirs.ok != 1U) throw std::runtime_error("rdma gpu-direct declined: the peer could not set it up (see its log)");
        const std::string mismatch = rp::gpu_config_mismatch(rp::GpuConfig{mine.depth, mine.slot_bytes, mine.stride, mine.part_bytes},
                                                             rp::GpuConfig{theirs.depth, theirs.slot_bytes, theirs.stride, theirs.part_bytes});
        if (!mismatch.empty()) throw std::runtime_error(mismatch);
        peer_rx_ = theirs.rx_base;
        peer_rx_rkey_ = theirs.rx_rkey;
        peer_inbox_ = theirs.inbox_base;
        peer_inbox_rkey_ = theirs.inbox_rkey;
        const int mtu = std::min(static_cast<int>(mine.mtu), static_cast<int>(theirs.mtu));
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<ibv_mtu>(mtu);
        attr.dest_qp_num = theirs.qpn;
        attr.rq_psn = theirs.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        std::memcpy(attr.ah_attr.grh.dgid.raw, theirs.gid, sizeof(theirs.gid));
        attr.ah_attr.grh.sgid_index = static_cast<std::uint8_t>(host_.endpoint_.gid_index);
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        if (ibv_modify_qp(qp_, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0)
            throw std::runtime_error("rdma gpu-direct: ibv_modify_qp INIT->RTR failed");
        attr = ibv_qp_attr{};
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = RdmaTransport::qp_timeout();
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = mine.psn;
        attr.max_rd_atomic = 1;
        if (ibv_modify_qp(qp_, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                          IBV_QP_MAX_QP_RD_ATOMIC) != 0)
            throw std::runtime_error("rdma gpu-direct: ibv_modify_qp RTR->RTS failed");
        for (std::uint32_t i = 0; i < recv_depth_; ++i) post_receive();
        // Barrier: both queue pairs in RTS, receives posted, before either rank writes (its first grant included).
        std::uint64_t token = kInfoMagic, peer_token = 0;
        host_.exchange(std::as_bytes(std::span(&token, 1)), std::as_writable_bytes(std::span(&peer_token, 1)));
        if (peer_token != kInfoMagic) throw std::runtime_error("rdma gpu-direct: the peer did not confirm the barrier");
        post_grant(setup_.depth);  // the RX slots of exchanges 1..depth are free
    }

    void post_receive() {
        ibv_recv_wr wr{};
        wr.wr_id = 1;
        wr.num_sge = 0;  // WRITE_WITH_IMM: the data lands by address; the receive only carries the completion
        ibv_recv_wr* bad = nullptr;
        if (ibv_post_recv(qp_, &wr, &bad) != 0) throw std::runtime_error("rdma gpu-direct: ibv_post_recv failed");
    }
    void post_inline(const void* data, std::uint32_t bytes, std::uint64_t remote, std::uint32_t rkey) {
        ibv_sge sge{static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(data)), bytes, 0};
        ibv_send_wr wr{};
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_INLINE;  // unsignaled: the next signaled write retires it
        wr.wr.rdma.remote_addr = remote;
        wr.wr.rdma.rkey = rkey;
        ibv_send_wr* bad = nullptr;
        if (ibv_post_send(qp_, &wr, &bad) != 0) throw std::runtime_error("rdma gpu-direct: ibv_post_send (inline) failed");
    }
    void post_grant(std::uint64_t grant) {
        post_inline(&grant, 8, peer_inbox_ + kGrantOffset, peer_inbox_rkey_);
        grant_sent_ = grant;
    }
    // The payload as `parts` writes, each with the immediate (sequence low 24 bits << 8 | last << 7 | part); only the
    // last is signaled (its completion retires the others) and carries the sequence as wr_id.
    void post_payload(std::uint64_t s, std::size_t bytes, std::uint64_t tx_addr, std::uint32_t tx_lkey, std::uint32_t parts) {
        const std::size_t offset = ((s - 1) % setup_.depth) * stride_;
        const std::uint64_t source = tx_addr != 0 ? tx_addr : static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(tx_dev_ + offset));
        const std::size_t part = parts > 1 ? part_size(bytes) : bytes;
        for (std::uint32_t i = 0; i < parts; ++i) {
            const std::size_t at = static_cast<std::size_t>(i) * part;
            const bool last = i + 1 == parts;
            ibv_sge sge{source + at, static_cast<std::uint32_t>(last ? bytes - at : part), tx_addr != 0 ? tx_lkey : tx_mr_->lkey};
            ibv_send_wr wr{};
            wr.wr_id = last ? s : 0;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            wr.send_flags = last ? IBV_SEND_SIGNALED : 0;
            wr.imm_data = rp::gpu_imm(s, i, last);
            wr.wr.rdma.remote_addr = peer_rx_ + offset + at;
            wr.wr.rdma.rkey = peer_rx_rkey_;
            ibv_send_wr* bad = nullptr;
            if (ibv_post_send(qp_, &wr, &bad) != 0) throw std::runtime_error("rdma gpu-direct: ibv_post_send (payload) failed");
        }
    }

    void wait_retired(std::uint64_t through) {
        std::unique_lock lock(mutex_);
        const auto deadline = std::chrono::steady_clock::now() + setup_.timeout;
        const bool reached = cv_.wait_until(lock, deadline, [&] {
            return retired_.load(std::memory_order_acquire) >= through || failed_.load(std::memory_order_acquire);
        });
        if (!reached)
            throw std::runtime_error("rdma gpu-direct: the host ran " + std::to_string(kEvents) + " exchanges ahead of the device");
        lock.unlock();
        throw_if_failed();
    }

    void fail(const std::string& why) noexcept {
        bool first = false;
        {
            std::lock_guard lock(failure_mutex_);
            if (failure_.empty()) { failure_ = why; first = true; }
        }
        fail_flags();
        if (first) {
            std::fprintf(stderr, "rdma gpu-direct: %s\n", why.c_str());
            try { host_.abort("rdma gpu-direct: " + why); } catch (...) {}
        }
        cv_.notify_all();
    }

    // Poisons the exchange without a cause text: failed_, then the stream-visible words at their top value. The
    // progress thread publishes with raise_flag as well, so a word poisoned here is never lowered again.
    void fail_flags() noexcept {
        failed_.store(true, std::memory_order_release);
        if (flags_host_ != nullptr) {
            rp::raise_flag(flags_host_[kRxFlag], rp::kGpuFlagPoison);
            rp::raise_flag(flags_host_[kTxDone], rp::kGpuFlagPoison);
            rp::raise_flag(flags_host_[kRxParts], rp::kGpuFlagPoison);
        }
        cv_.notify_all();
    }
    // Ends the progress thread and joins it, once (rp::JoinOnce): the destructor and retire_cancelled() share it.
    void stop_and_join() noexcept {
        (void)thread_.join([this] {
            {
                const std::lock_guard lock(mutex_);
                stop_ = true;
            }
            cv_.notify_all();
        });
    }

    // The progress thread: one exchange at a time in sequence order, with receive and send completions, consumer
    // events and grants serviced on every pass. Spins while anything is outstanding, sleeps when idle.
    void run() {
        Job cur{};
        bool have = false, posted = false;
        auto since = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point popped{}, submitted{};
        try {
            for (;;) {
                // Cancelled or failed from another thread (signal_cancel): post and query nothing more.
                if (failed_.load(std::memory_order_acquire)) break;
                bool did = false;
                ibv_wc wcs[16];
                // Arrivals: the peer's payload writes, in order (RC); each consumed one receive.
                int n = ibv_poll_cq(recv_cq_, 16, wcs);
                if (n < 0) throw std::runtime_error("ibv_poll_cq (receive) failed");
                for (int i = 0; i < n; ++i) {
                    if (wcs[i].status != IBV_WC_SUCCESS) throw std::runtime_error(std::string("receive completion: ") + ibv_wc_status_str(wcs[i].status));
                    post_receive();
                    const std::uint64_t expected = arrived_ + 1;
                    const rp::GpuImm imm = rp::gpu_imm_fields(wcs[i].imm_data);
                    if (!rp::gpu_imm_expected(wcs[i].imm_data, expected, arrived_part_))
                        throw std::runtime_error("sequence mismatch: this rank expects part " + std::to_string(arrived_part_) +
                                                 " of the peer's exchange " + std::to_string(expected) + ", the completion carries part " +
                                                 std::to_string(imm.part) + " of " + std::to_string(imm.sequence24));
                    parts_.arrived(imm.last);  // a last part stays unpublished until its message's header check
                    if (imm.last) {
                        arrived_ = expected;
                        arrived_part_ = 0;
                    } else {
                        ++arrived_part_;
                    }
                    publish_parts();  // finish() copies the published parts out now
                    did = true;
                }
                // Send completions: TX slots free again.
                n = ibv_poll_cq(send_cq_, 16, wcs);
                if (n < 0) throw std::runtime_error("ibv_poll_cq (send) failed");
                for (int i = 0; i < n; ++i) {
                    if (wcs[i].status != IBV_WC_SUCCESS) throw std::runtime_error(std::string("send completion: ") + ibv_wc_status_str(wcs[i].status));
                    if (wcs[i].wr_id > tx_done_) {
                        tx_done_ = wcs[i].wr_id;
                        rp::raise_flag(flags_host_[kTxDone], tx_done_);
                    }
                    did = true;
                }
                // Consumer copies done: their RX slots are free; grant the peer the slots' next use.
                {
                    std::unique_lock lock(mutex_);
                    while (!consumers_.empty()) {
                        const std::uint64_t c = consumers_.front();
                        lock.unlock();
                        const hipError_t q = hipEventQuery(consumer_[(c - 1) % kEvents]);
                        lock.lock();
                        if (q == hipErrorNotReady) break;
                        if (q != hipSuccess) throw std::runtime_error(std::string("consumer event: ") + hipGetErrorString(q));
                        consumers_.pop_front();
                        retired_.store(c, std::memory_order_release);
                        cv_.notify_all();  // wait_retired()
                        if (c + setup_.depth > grant_sent_) post_grant(c + setup_.depth);
                        did = true;
                    }
                    if (!have && !jobs_.empty()) {
                        cur = jobs_.front();
                        jobs_.pop_front();
                        have = true;
                        posted = false;
                        popped = since = std::chrono::steady_clock::now();
                    }
                }
                if (have) {
                    const std::uint64_t s = cur.sequence;
                    if (!posted) {
                        const std::uint64_t peer_grant = __atomic_load_n(reinterpret_cast<std::uint64_t*>(inbox_ + kGrantOffset), __ATOMIC_ACQUIRE);
                        if (peer_grant >= s) {
                            const hipError_t q = hipEventQuery(producer_[(s - 1) % kEvents]);
                            if (q == hipSuccess) {
                                post_inline(&cur.header, sizeof(Header), peer_inbox_ + ((s - 1) % setup_.depth) * sizeof(Header), peer_inbox_rkey_);
                                post_payload(s, cur.bytes, cur.tx_addr, cur.tx_lkey, cur.parts);
                                posted = true;
                                submitted = since = std::chrono::steady_clock::now();
                                did = true;
                            } else if (q != hipErrorNotReady) {
                                throw std::runtime_error(std::string("producer event: ") + hipGetErrorString(q));
                            }
                        }
                    }
                    if (posted && arrived_ >= s) {
                        Header peer{};
                        std::memcpy(&peer, inbox_ + ((s - 1) % setup_.depth) * sizeof(Header), sizeof(Header));
                        if (!rp::same_exchange(peer, cur.header))
                            throw std::runtime_error("the peer's exchange " + std::to_string(s) + " differs (peer: sequence " +
                                                     std::to_string(peer.sequence) + ", " + std::to_string(peer.bytes) + " bytes, tag " +
                                                     std::to_string(peer.tag) + ", layer " + std::to_string(peer.layer) + "; this rank: " +
                                                     std::to_string(cur.bytes) + " bytes, tag " + std::to_string(cur.header.tag) +
                                                     ", layer " + std::to_string(cur.header.layer) + ")");
                        if (!parts_.checked()) throw std::runtime_error("internal: a header check without an arrived message");
                        publish_parts();  // header checked: its last part may be published
                        rp::raise_flag(flags_host_[kRxFlag], s);
                        const auto now = std::chrono::steady_clock::now();
                        {
                            std::lock_guard lock(stats_mutex_);
                            ++stats_.exchanges;
                            stats_.bytes += cur.bytes;
                            stats_.bytes_tx += cur.bytes;
                            stats_.bytes_rx += cur.bytes;
                            stats_.producer_wait += std::chrono::duration<double>(submitted - popped).count();
                            stats_.rx_wait += std::chrono::duration<double>(now - submitted).count();
                        }
                        published_.store(s, std::memory_order_release);
                        cv_.notify_all();
                        have = false;
                        did = true;
                    }
                    // A peer that dies closes the host transport's control descriptor: notice it within ~1 ms,
                    // as the host transport's own waits do, instead of at the deadline.
                    if (!did && ++idle_passes_ % 4096U == 0U) host_.check_control(0);
                    if (!did && std::chrono::steady_clock::now() - since > setup_.timeout)
                        throw std::runtime_error("no progress on exchange " + std::to_string(s) + " within " +
                                                 std::to_string(setup_.timeout.count()) + " ms (" +
                                                 (posted ? "waiting for the peer's data" : "waiting for the producer copy or the peer's grant") + ")");
                }
                if (did) continue;
                std::unique_lock lock(mutex_);
                if (stop_) break;
                const bool outstanding = have || !consumers_.empty() || tx_done_ < started_.load() || arrived_ < finished_.load();
                if (outstanding) {
                    lock.unlock();
                    RdmaTransport::cpu_relax();
                } else {
                    cv_.wait_for(lock, std::chrono::milliseconds(1));
                }
            }
        } catch (const std::exception& e) {
            fail(e.what());
        }
    }

    void release() noexcept {
        if (qp_) (void)ibv_destroy_qp(qp_);
        tx_regions_.clear([](ibv_mr* mr) { (void)ibv_dereg_mr(mr); });
        if (send_cq_) (void)ibv_destroy_cq(send_cq_);
        if (recv_cq_) (void)ibv_destroy_cq(recv_cq_);
        if (tx_mr_) (void)ibv_dereg_mr(tx_mr_);
        if (rx_mr_) (void)ibv_dereg_mr(rx_mr_);
        if (inbox_mr_) (void)ibv_dereg_mr(inbox_mr_);
        qp_ = nullptr; send_cq_ = recv_cq_ = nullptr; tx_mr_ = rx_mr_ = inbox_mr_ = nullptr;
        std::free(inbox_);
        inbox_ = nullptr;
        for (auto& e : producer_) if (e) (void)hipEventDestroy(e);
        for (auto& e : consumer_) if (e) (void)hipEventDestroy(e);
        producer_.fill(nullptr);
        consumer_.fill(nullptr);
        if (flags_host_) (void)hipHostFree(flags_host_);
        flags_host_ = nullptr;
        if (tx_dev_) (void)hipFree(tx_dev_);
        if (rx_dev_) (void)hipFree(rx_dev_);
        tx_dev_ = rx_dev_ = nullptr;
    }

    std::uint32_t recv_depth_ = 0;  // rp::gpu_queue_depths: >= depth x kGpuMaxParts arrivals in flight
    RdmaTransport& host_;
    RdmaGpuDirectSetup setup_;
    std::size_t stride_ = 0, arena_bytes_ = 0;
    std::byte* tx_dev_ = nullptr;
    std::byte* rx_dev_ = nullptr;
    ibv_mr* tx_mr_ = nullptr;
    ibv_mr* rx_mr_ = nullptr;
    std::byte* inbox_ = nullptr;   // the peer's headers [0, depth * 64) and its grant word at kGrantOffset
    ibv_mr* inbox_mr_ = nullptr;
    std::uint64_t* flags_host_ = nullptr;  // [kRxFlag] rx_flag, [kTxDone] tx_done: host-mapped, the streams wait on them
    std::uint64_t* flags_dev_ = nullptr;
    std::array<hipEvent_t, kEvents> producer_{}, consumer_{};
    std::array<std::size_t, kEvents> bytes_{};
    std::array<unsigned char, kEvents> tx_from_caller_{};
    std::array<std::uint64_t, kEvents> parts_base_{};  // per sequence: parts of all earlier exchanges (caller thread)
    std::uint64_t parts_started_ = 0;  // per sequence: sent from the caller's buffer (finish waits tx_done)
    rp::SendRegionCache<ibv_mr*> tx_regions_{kTxRegions};
    bool tx_direct_ = envcfg::flag("STRIX_RDMA_GPU_TX_DIRECT", true);
    std::size_t tx_direct_min_ = envcfg::number<std::size_t>("STRIX_RDMA_GPU_TX_DIRECT_MIN_BYTES", 131072, 0, std::size_t{1} << 30);
    std::uint64_t tx_direct_count_ = 0, tx_copy_count_ = 0;  // caller thread
    ibv_cq* send_cq_ = nullptr;
    ibv_cq* recv_cq_ = nullptr;
    ibv_qp* qp_ = nullptr;
    std::uint64_t peer_rx_ = 0, peer_inbox_ = 0;
    std::uint32_t peer_rx_rkey_ = 0, peer_inbox_rkey_ = 0;
    // Caller side.
    std::atomic<std::uint64_t> started_{0}, finished_{0};
    // Progress thread.
    std::uint64_t arrived_ = 0, tx_done_ = 0, grant_sent_ = 0, idle_passes_ = 0;
    std::uint32_t arrived_part_ = 0;
    rp::GpuPartCount parts_;  // arrived parts; a message's last part counts as published only after its header check
    std::uint64_t parts_published_ = 0;
    void publish_parts() noexcept {
        const std::uint64_t cap = parts_.published();
        if (cap > parts_published_) {
            parts_published_ = cap;
            rp::raise_flag(flags_host_[kRxParts], cap);
        }
    }
    std::atomic<std::uint64_t> published_{0};
    std::atomic<std::uint64_t> retired_{0};  // the last exchange whose copy-out completed (its ring entry is free)
    rp::JoinOnce thread_;  // the progress thread: joined by retire_cancelled() or the destructor, whichever is first
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::deque<std::uint64_t> consumers_;
    bool stop_ = false;
    std::atomic<bool> failed_{false};
    mutable std::mutex failure_mutex_;
    std::string failure_;
    mutable std::mutex stats_mutex_;
    DeviceExchangeStats stats_{};
};

} // namespace

// STRIX_RDMA_SLOT_MIB: the registered big-path slot size (default 256 MiB). Messages larger than the slot are
// split across consecutive slot-sized big-path chunks automatically.
std::size_t slot_bytes_from_env() {
    // At most 2 GiB: one message is one work request, whose length is 32-bit and capped at 2 GiB by the NICs.
    const auto mib = envcfg::number<std::size_t>("STRIX_RDMA_SLOT_MIB", default_slot_bytes >> 20U, 1, 2048);
    return mib * 1024UL * 1024UL;
}

// The message window: STRIX_RDMA_WINDOW_MIB is one slot's size in MiB (0 disables the window: every message then
// takes the registered-slot path, exactly as version 1), STRIX_RDMA_WINDOW_SLOTS the slot count. Env can differ
// per rank, so the handshake checks the configuration and a mismatch fails at open by name.
struct WindowConfig {
    std::uint32_t slots = 0;       // 0 = disabled
    std::uint64_t slot_bytes = 0;  // 0 = disabled
};
WindowConfig window_from_env() {
    const auto mib = envcfg::number<std::size_t>("STRIX_RDMA_WINDOW_MIB", 4, 0, 256);
    const auto slots = envcfg::number<int>("STRIX_RDMA_WINDOW_SLOTS", 4, 2, 16);
    if (mib == 0) return {};
    return WindowConfig{static_cast<std::uint32_t>(slots), mib * 1024UL * 1024UL};
}

std::unique_ptr<Transport> rdma_listen(std::uint16_t port, std::chrono::milliseconds timeout) {
    const int server = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server < 0) fail("socket failed");
    const int one = 1;
    ::setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons(port);
    if (::bind(server, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
        ::listen(server, 1) != 0) {
        ::close(server);
        fail(std::string("bind/listen failed: ") + std::strerror(errno));
    }
    pollfd p{server, POLLIN, 0};
    if (::poll(&p, 1, static_cast<int>(timeout.count())) <= 0) {
        ::close(server);
        fail("no peer connected before the timeout");
    }
    const int fd = ::accept(server, nullptr, nullptr);
    ::close(server);
    if (fd < 0) fail("accept failed");

    sockaddr_in local{};
    socklen_t local_len = sizeof(local);
    std::string local_ip;
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &local_len) == 0) {
        char text[INET_ADDRSTRLEN] = {};
        if (::inet_ntop(AF_INET, &local.sin_addr, text, sizeof(text)) == nullptr) text[0] = '\0';
        local_ip = text;
    }

    // Until the transport takes it, the descriptor is ours to close on a failure.
    WindowConfig window{};
    RdmaEndpoint endpoint;
    std::size_t slot_bytes = 0;
    try {
        window = window_from_env();
        endpoint = find_endpoint(local_ip);
        slot_bytes = slot_bytes_from_env();
    } catch (...) {
        ::close(fd);
        throw;
    }
    return std::make_unique<RdmaTransport>(fd, timeout, std::move(endpoint), slot_bytes, window.slots, window.slot_bytes);
}

std::unique_ptr<Transport> rdma_connect(const std::string& host, std::uint16_t port, std::chrono::milliseconds timeout) {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* found = nullptr;
    if (::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &found) != 0 || !found)
        fail("cannot resolve " + host);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    int fd = -1;
    while (true) {
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd >= 0 && ::connect(fd, found->ai_addr, found->ai_addrlen) == 0) break;
        if (fd >= 0) ::close(fd);
        if (std::chrono::steady_clock::now() > deadline) {
            ::freeaddrinfo(found);
            fail("cannot connect to " + host);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ::freeaddrinfo(found);

    sockaddr_in local{};
    socklen_t local_len = sizeof(local);
    std::string local_ip;
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &local_len) == 0) {
        char text[INET_ADDRSTRLEN] = {};
        if (::inet_ntop(AF_INET, &local.sin_addr, text, sizeof(text)) == nullptr) text[0] = '\0';
        local_ip = text;
    }

    // Until the transport takes it, the descriptor is ours to close on a failure.
    WindowConfig window{};
    RdmaEndpoint endpoint;
    std::size_t slot_bytes = 0;
    try {
        window = window_from_env();
        endpoint = find_endpoint(local_ip);
        slot_bytes = slot_bytes_from_env();
    } catch (...) {
        ::close(fd);
        throw;
    }
    return std::make_unique<RdmaTransport>(fd, timeout, std::move(endpoint), slot_bytes, window.slots, window.slot_bytes);
}

std::unique_ptr<DeviceExchange> rdma_gpu_direct(Transport& host, RdmaGpuDirectSetup setup, std::string* receipt) {
    auto* rdma = dynamic_cast<RdmaTransport*>(&host);
    if (rdma == nullptr) throw std::invalid_argument("rdma gpu-direct: the host transport is not RDMA (" + host.name() + ")");
    auto exchange = std::make_unique<RdmaGpuDirect>(*rdma, setup);
    if (receipt != nullptr) *receipt = exchange->receipt();
    return exchange;
}

RdmaGpuDirectSetup rdma_gpu_direct_setup_from_env() {
    RdmaGpuDirectSetup setup;
    setup.depth = envcfg::number<std::uint32_t>("STRIX_RDMA_GPU_DEPTH", setup.depth, 2, 32);
    setup.slot_bytes = envcfg::number<std::size_t>("STRIX_RDMA_GPU_SLOT_MIB", setup.slot_bytes >> 20U, 1, 1024) << 20U;
    setup.part_bytes = envcfg::number<std::size_t>("STRIX_RDMA_GPU_PART_KIB", setup.part_bytes >> 10U, 0, 1U << 20U) << 10U;
    return setup;
}

} // namespace strix::dist

#else // STRIX_HAVE_RDMA=0: the spellings parse everywhere; opening fails here (rdma-core headers/library were not found at build time).

#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <span>
#include <string>

#include "strix/dist/communicator.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/dist/transport.hpp"

namespace strix::dist {
namespace {
[[noreturn]] void unavailable() {
    throw std::invalid_argument("this build has no RDMA transport: it needs Linux, the rdma-core headers and libibverbs at "
                                "build time (CMake option STRIX_USE_RDMA_TRANSPORT)");
}
} // namespace
std::unique_ptr<Transport> rdma_listen(std::uint16_t, std::chrono::milliseconds) { unavailable(); }
std::unique_ptr<Transport> rdma_connect(const std::string&, std::uint16_t, std::chrono::milliseconds) { unavailable(); }
std::unique_ptr<DeviceExchange> rdma_gpu_direct(Transport&, RdmaGpuDirectSetup, std::string*) { unavailable(); }
RdmaGpuDirectSetup rdma_gpu_direct_setup_from_env() { return {}; }
} // namespace strix::dist

#endif
