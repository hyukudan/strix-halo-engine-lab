// The RoCEv2 (RDMA) host transport: one reliable-connected queue pair per rank over the pair link, opened by the
// same --transport spellings as TCP (rdma-listen:P / rdma-connect:H:P). It is for pairs linked by RoCE v2
// NICs: the message bytes move NIC-to-NIC (no kernel stack, no socket copies), while the TCP descriptor
// stays open as the control and liveness channel (QP info exchange, RTS barrier, peer-death detection).
//
// Wire protocol (one message = one RDMA WRITE WITH IMMEDIATE into the peer's receive slot):
//   sender:   copy the message into its registered TX slot, post WRITE_WITH_IMM (imm = the message sequence,
//             wr_id = the same), wait the send completion;
//   receiver: the immediate consumes one pre-posted receive WQE; completions are classified by opcode (a received
//             RDMA WRITE WITH IMMEDIATE is the message, a plain SEND the one-byte acknowledgement — the queue is a
//             FIFO, so the consumed WQE's id says nothing about which arrival it was); the message is copied out of
//             the registered RX slot into the caller's span and the acknowledgement is SEND back. A message that
//             arrives while the rank waits for something else is copied into a pending buffer and acknowledged at
//             once, so it is never lost;
//   sender:   waits the acknowledgement before the TX slot may be reused (the peer may still be copying the last
//             message out of its RX slot), so at most one message is in flight per direction.
// Both pre-posted receive WQEs point at a scratch tail past the RX slot: either arrival may consume either WQE, and
// the acknowledgement's one byte must never land in the message slot. The message WQE is re-posted at once, when the
// message completion is taken: the acknowledgement is the backpressure — the peer may not send its next message
// until this rank acknowledges the current one, and the acknowledgement follows the copy — so an eagerly re-posted
// WQE can never be consumed before the copy is done, while a WQE missing at the moment the peer's write lands would
// cost a millisecond-scale RNR retry (min_rnr_timer).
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
// completion channel until the NIC raises a completion event (no CPU while waiting); see wait_for.

#if STRIX_HAVE_RDMA

#include "strix/dist/communicator.hpp"

#include "strix/dist/transport.hpp"
#include "strix/env_flags.hpp"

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
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace strix::dist {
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
std::vector<std::tuple<int, ibv_gid, std::string>> read_gids(const std::string& device) {
    std::vector<std::tuple<int, ibv_gid, std::string>> gids;
    const std::string base = "/sys/class/infiniband/" + device + "/ports/1/";
    for (int index = 0; index < 256; ++index) {
        std::FILE* raw = std::fopen((base + "gids/" + std::to_string(index)).c_str(), "r");
        if (!raw) break;
        char text[80] = {};
        const bool has = std::fgets(text, sizeof(text), raw) != nullptr;
        std::fclose(raw);
        if (!has) break;
        ibv_gid gid{};
        unsigned int words[8] = {};
        if (std::sscanf(text, "%4x:%4x:%4x:%4x:%4x:%4x:%4x:%4x", &words[0], &words[1], &words[2], &words[3], &words[4],
                        &words[5], &words[6], &words[7]) != 8)
            continue;
        for (int word = 0; word < 8; ++word) {
            gid.raw[word * 2] = static_cast<std::uint8_t>((words[word] >> 8) & 0xffU);
            gid.raw[word * 2 + 1] = static_cast<std::uint8_t>(words[word] & 0xffU);
        }
        std::string type;
        raw = std::fopen((base + "gid_attrs/types/" + std::to_string(index)).c_str(), "r");
        if (raw) {
            if (std::fgets(text, sizeof(text), raw)) {
                type = text;
                while (!type.empty() && (type.back() == '\n' || type.back() == '\r')) type.pop_back();
            }
            std::fclose(raw);
        }
        gids.emplace_back(index, gid, type);
    }
    return gids;
}

ibv_gid ipv4_mapped(const std::string& address) {
    ibv_gid gid{};
    gid.raw[10] = 0xffU;
    gid.raw[11] = 0xffU;
    in_addr parsed{};
    if (::inet_pton(AF_INET, address.c_str(), &parsed) != 1) fail("STRIX_RDMA_SGID_IP is not an IPv4 address");
    std::memcpy(&gid.raw[12], &parsed.s_addr, 4);  // network order already
    return gid;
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

    const ibv_gid want = ipv4_mapped(want_ip);
    std::vector<std::string> considered;
    for (const std::string& name : names) {
        if (forced_device_env && *forced_device_env && name != forced_device_env) continue;
        considered.push_back(name);
        for (const auto& [index, gid, type] : read_gids(name)) {
            if (type.empty()) continue;
            if (type != "RoCE v2") continue;
            if (forced_index >= 0) {
                if (index == forced_index) return RdmaEndpoint{name, index, gid};
                continue;
            }
            if (std::memcmp(gid.raw, want.raw, sizeof(gid.raw)) != 0) continue;
            return RdmaEndpoint{name, index, gid};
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

constexpr std::uint64_t imm_wr_id = 1;  // the pre-posted receive the message's immediate consumes
constexpr std::uint64_t ack_wr_id = 2;  // the pre-posted receive the peer's acknowledgement consumes
constexpr std::uint32_t info_magic = 0x314d4452;  // "RDM1"
constexpr std::uint32_t info_version = 1;
constexpr std::uint32_t recv_sge_bytes = 64;      // a small SGE keeps a posted receive to one ring slot
constexpr std::uint32_t send_depth = 64;
constexpr std::uint32_t recv_depth = 64;
constexpr std::uint32_t cq_depth = 512;
constexpr std::size_t default_slot_bytes = 256UL * 1024UL * 1024UL;  // STRIX_RDMA_SLOT_MIB

// What the two ranks tell each other over the control descriptor before the queue pairs meet.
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
};
static_assert(sizeof(RdmaInfo) == 64);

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

class RdmaTransport final : public Transport {
public:
    RdmaTransport(int control_fd, std::chrono::milliseconds timeout, RdmaEndpoint endpoint, std::size_t slot_bytes)
        : control_fd_(control_fd), timeout_(timeout), endpoint_(std::move(endpoint)), slot_bytes_(slot_bytes) {
        tx_ = allocate(slot_bytes);
        rx_ = allocate(slot_bytes + recv_sge_bytes);  // the message slot plus the scratch tail the receive WQEs use
        open_queue_pair();
        connect_with_peer();  // QP info over the control descriptor, RTR/RTS, barrier
        post_receives();
    }
    ~RdmaTransport() override {
        sender_.reset();
        teardown();
        ::close(control_fd_);
        std::free(tx_);
        std::free(rx_);
    }

    void send(std::span<const std::byte> message) override {
        const std::uint64_t sequence = ++sent_;
        post_write(sequence, message);
        wait_send_completion(sequence);
        wait_acknowledgement(sequence);
    }

    void receive(std::span<std::byte> message) override {
        if (!pending_.empty()) {
            // A message that arrived while this rank waited for something else (stash_message): hand it over now.
            if (message.size() != pending_.size())
                connection_failed("the peer sent " + std::to_string(pending_.size()) + " bytes, this rank expected " +
                                  std::to_string(message.size()));
            std::memcpy(message.data(), pending_.data(), message.size());
            pending_.clear();
            note_peer_response();
            return;
        }
        post_receive_slot();  // the peer's next WRITE waits (RNR retry) until this rank is ready for it
        const ibv_wc wc = wait_for(recv_cq_, recv_channel_, [this](const ibv_wc& candidate) {
            if (candidate.status != IBV_WC_SUCCESS)
                connection_failed("receive completion: " + wc_status_text(candidate.status));
            if (candidate.opcode == IBV_WC_RECV) {  // a plain SEND: the peer's acknowledgement
                if (candidate.byte_len != 1)
                    connection_failed("a " + std::to_string(candidate.byte_len) + "-byte completion is neither an "
                                      "acknowledgement nor a message");
                handle_ack();
                return false;
            }
            return candidate.opcode == IBV_WC_RECV_RDMA_WITH_IMM;  // a write with immediate: the message
        }, "receive");
        if (wc.status != IBV_WC_SUCCESS) connection_failed("receive completion: " + wc_status_text(wc.status));
        if (wc.byte_len != message.size())
            connection_failed("the peer sent " + std::to_string(wc.byte_len) + " bytes, this rank expected " +
                              std::to_string(message.size()));
        // Re-post the message WQE at once: the acknowledgement below is the only thing gating the peer's next
        // write (it may not send again until this one is acknowledged, and the acknowledgement follows the copy),
        // so an eagerly re-posted WQE cannot be consumed before the copy is done.
        post_one_receive(imm_wr_id, scratch(), recv_sge_bytes, rx_mr_->lkey);
        std::memcpy(message.data(), rx_, message.size());
        receive_posted_ = true;
        note_peer_response();
        post_acknowledgement(wc.imm_data);
    }

    // A message arrived while this rank was waiting for something else — typically the peer's next round trip is
    // already in flight. Copy it out of the slot now (the peer may reuse the slot as soon as this rank
    // acknowledges), acknowledge at once, and hand the copy to the next receive().
    void stash_message(const ibv_wc& wc) {
        if (!pending_.empty()) connection_failed("a second message arrived before receive() took the first");
        pending_.resize(wc.byte_len);
        std::memcpy(pending_.data(), rx_, wc.byte_len);
        post_one_receive(imm_wr_id, scratch(), recv_sge_bytes, rx_mr_->lkey);  // eager, as in receive()
        receive_posted_ = true;
        note_peer_response();
        post_acknowledgement(wc.imm_data);
    }

    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override { do_exchange(out, in, nullptr, nullptr); }

    // The write is posted to the send worker before on_wire runs, so a caller that computes something over `out`
    // while the bytes move (the communicator's deferred CRC) gets that overlap for free: on_wire reads `out`, and
    // the worker's copy of it is a concurrent reader, never a writer. Same bytes, same order, same integrity.
    void exchange_overlapped(std::span<const std::byte> out, std::span<std::byte> in, void (*on_wire)(void*),
                             void* context) override {
        do_exchange(out, in, on_wire, context);
    }

    // exchange_eager keeps the base default (exchange): every RDMA exchange already moves on the persistent send
    // worker plus the calling thread — there are no per-message threads for a latency-bound caller to bypass.

    void do_exchange(std::span<const std::byte> out, std::span<std::byte> in, void (*on_wire)(void*), void* context) {
        const std::uint64_t sequence = ++sent_;
        sender_->post([this, out, sequence] {
            post_write(sequence, out);
            wait_send_completion(sequence);
        });
        if (on_wire != nullptr) on_wire(context);  // overlaps the write in flight; see exchange_overlapped
        std::exception_ptr error;
        try {
            receive(in);
            wait_acknowledgement(sequence);
        } catch (...) {
            error = std::current_exception();
            abort("RDMA exchange failed");
        }
        if (!sender_->wait_until(std::chrono::steady_clock::now() + timeout_)) {
            abort_pair({pair::Failure::unknown_rank, pair::FailureReason::deadline}, "RDMA send worker timed out");
            throw std::runtime_error("dist transport: RDMA send worker timed out");
        }
        // The worker's own failure (a slot overrun, a post error) is the root cause: with the write never posted
        // the peer receives nothing, and a bare receive timeout would hide it.
        if (std::exception_ptr worker_error = sender_->take_error()) std::rethrow_exception(worker_error);
        if (error) std::rethrow_exception(error);
    }

    [[nodiscard]] std::string name() const override { return "rdma"; }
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
        return "rdma " + endpoint_.device + " gid-index " + std::to_string(endpoint_.gid_index) + " qpn " +
               std::to_string(qpn_) + " sent " + std::to_string(sent_.load()) + " acked " +
               std::to_string(acked_.load()) + " bytes " + std::to_string(bytes_sent_.load());
    }

private:
    static void* allocate(std::size_t bytes) {
        void* memory = nullptr;
        if (::posix_memalign(&memory, 4096, bytes) != 0) fail("cannot allocate the RDMA slots (memlock?)");
        return memory;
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
        RdmaInfo theirs{};
        write_all(&mine, sizeof(mine));
        read_all(&theirs, sizeof(theirs));
        if (theirs.magic != info_magic || theirs.version != info_version) fail("the peer is not an RDMA rank");
        if (theirs.slot_bytes != slot_bytes_)
            fail("RDMA slot mismatch: this rank " + std::to_string(slot_bytes_) + " bytes, the peer " +
                 std::to_string(theirs.slot_bytes));
        peer_rx_base_ = theirs.rx_base;
        peer_rx_rkey_ = theirs.rx_rkey;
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
        post_one_receive(imm_wr_id, scratch(), recv_sge_bytes, rx_mr_->lkey);
        post_one_receive(ack_wr_id, scratch(), recv_sge_bytes, rx_mr_->lkey);
        receive_posted_ = true;
    }
    // Safety net: the eager re-post in receive()/stash_message() keeps a message WQE posted at all times, so this
    // only fires if the queue is ever found without one (the acknowledgement gating makes that harmless: the peer's
    // write would take an RNR retry until the WQE appears).
    void post_receive_slot() {
        if (receive_posted_) return;
        post_one_receive(imm_wr_id, scratch(), recv_sge_bytes, rx_mr_->lkey);
        receive_posted_ = true;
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
    void handle_ack() {
        ++acked_;
        note_peer_response();
        post_one_receive(ack_wr_id, scratch(), recv_sge_bytes, rx_mr_->lkey);
    }

    void post_write(std::uint64_t sequence, std::span<const std::byte> message) {
        if (message.size() > slot_bytes_)
            fail("message of " + std::to_string(message.size()) + " bytes exceeds the RDMA slot (" +
                 std::to_string(slot_bytes_) + "): raise STRIX_RDMA_SLOT_MIB or lower the exchange rows");
        std::memcpy(tx_, message.data(), message.size());
        bytes_sent_ += message.size();
        ibv_sge sge{static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(tx_)),
                     static_cast<std::uint32_t>(message.size()), tx_mr_->lkey};
        ibv_send_wr wr{};
        wr.wr_id = sequence;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED | (message.size() <= inline_limit_ ? IBV_SEND_INLINE : 0);
        wr.imm_data = static_cast<std::uint32_t>(sequence & 0xffffffffU);
        wr.wr.rdma.remote_addr = peer_rx_base_;
        wr.wr.rdma.rkey = peer_rx_rkey_;
        ibv_send_wr* bad = nullptr;
        std::lock_guard<std::mutex> lock(qp_mutex_);
        const int rc = ibv_post_send(qp_, &wr, &bad);
        if (rc != 0) connection_failed("ibv_post_send (write) failed");
    }

    void post_acknowledgement(std::uint32_t acknowledged_sequence) {
        ibv_sge sge{static_cast<std::uint64_t>(reinterpret_cast<uintptr_t>(tx_)), 1, tx_mr_->lkey};
        ibv_send_wr wr{};
        wr.wr_id = acknowledged_sequence;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;  // unsignaled: the next write's completion retires it
        if (inline_limit_ >= 1) wr.send_flags = IBV_SEND_INLINE;  // one byte: carried in the WQE
        ibv_send_wr* bad = nullptr;
        std::lock_guard<std::mutex> lock(qp_mutex_);
        const int rc = ibv_post_send(qp_, &wr, &bad);
        if (rc != 0) connection_failed("ibv_post_send (acknowledge) failed");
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
    template <typename Done>
    ibv_wc wait_for(ibv_cq* cq, ibv_comp_channel* channel, Done done, const char* what = "wait") {
        ibv_wc wcs[8] = {};
        ibv_wc accepted{};
        const auto begin = std::chrono::steady_clock::now();
        const auto deadline = begin + timeout_;
        const auto spin_end = begin + spin_window_;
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
            char probe[16];
            if (::read(control_fd_, probe, sizeof(probe)) <= 0) connection_failed("the peer closed the control channel");
        }
    }

    [[noreturn]] void wait_timed_out(const char* what) {
        connection_failed(std::string(what) + ": the RDMA wait timed out after " + std::to_string(timeout_.count()) +
                          " ms");
    }

    void wait_send_completion(std::uint64_t sequence) {
        const ibv_wc wc = wait_for(send_cq_, send_channel_, [sequence](const ibv_wc& candidate) {
            return candidate.wr_id == sequence;  // every write is signaled; an ack retires with the next write
        }, "wait_send_completion");
        if (wc.status != IBV_WC_SUCCESS) connection_failed("send completion: " + wc_status_text(wc.status));
    }

    void wait_acknowledgement(std::uint64_t sequence) {
        if (acked_.load() >= sequence) return;  // the ack may have landed while receive() drained it
        wait_for(recv_cq_, recv_channel_, [this, sequence](const ibv_wc& candidate) {
            if (candidate.status != IBV_WC_SUCCESS)
                connection_failed("receive completion: " + wc_status_text(candidate.status));
            if (candidate.opcode == IBV_WC_RECV) {  // a plain SEND: the acknowledgement this wait is for
                if (candidate.byte_len != 1)
                    connection_failed("a " + std::to_string(candidate.byte_len) + "-byte completion is neither an "
                                      "acknowledgement nor a message");
                handle_ack();
            } else if (candidate.opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                stash_message(candidate);  // the peer's next message is already in flight; never lose it
            }
            return acked_.load() >= sequence;
        }, "wait_acknowledgement");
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
        if (rx_mr_) (void)ibv_dereg_mr(rx_mr_);
        if (tx_mr_) (void)ibv_dereg_mr(tx_mr_);
        if (recv_cq_) (void)ibv_destroy_cq(recv_cq_);
        if (send_cq_) (void)ibv_destroy_cq(send_cq_);
        if (recv_channel_) (void)ibv_destroy_comp_channel(recv_channel_);
        if (send_channel_) (void)ibv_destroy_comp_channel(send_channel_);
        if (pd_) (void)ibv_dealloc_pd(pd_);
        if (context_) (void)ibv_close_device(context_);
        qp_ = nullptr;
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
    int inline_request_ = inline_bytes();
    std::uint32_t inline_limit_ = 0;
    RdmaEndpoint endpoint_;
    std::size_t slot_bytes_;
    void* tx_ = nullptr;
    void* rx_ = nullptr;
    ibv_context* context_ = nullptr;
    ibv_pd* pd_ = nullptr;
    ibv_comp_channel* send_channel_ = nullptr;
    ibv_comp_channel* recv_channel_ = nullptr;
    ibv_cq* send_cq_ = nullptr;
    ibv_cq* recv_cq_ = nullptr;
    ibv_mr* tx_mr_ = nullptr;
    ibv_mr* rx_mr_ = nullptr;
    ibv_qp* qp_ = nullptr;
    std::uint32_t qpn_ = 0;
    std::uint32_t psn_ = 0;
    int active_mtu_ = 0;
    std::uint64_t peer_rx_base_ = 0;
    std::uint32_t peer_rx_rkey_ = 0;
    std::mutex qp_mutex_;
    std::atomic<std::uint64_t> sent_{0};
    std::atomic<std::uint64_t> acked_{0};
    std::atomic<std::uint64_t> bytes_sent_{0};
    std::atomic<bool> aborted_{false};
    std::atomic<bool> receive_posted_{false};
    std::vector<std::byte> pending_;  // a message consumed outside receive(), copied out and acknowledged already
    std::unique_ptr<Sender> sender_ = std::make_unique<Sender>();
};

} // namespace

// STRIX_RDMA_SLOT_MIB: the registered message window, which must hold the largest single message (default 256 MiB).
// A larger message fails at send with an error naming this setting.
std::size_t slot_bytes_from_env() {
    const auto mib = envcfg::number<std::size_t>("STRIX_RDMA_SLOT_MIB", default_slot_bytes >> 20U, 1, 1024UL * 1024UL);
    return mib * 1024UL * 1024UL;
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

    auto transport = std::make_unique<RdmaTransport>(fd, timeout, find_endpoint(local_ip), slot_bytes_from_env());
    return transport;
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

    auto transport = std::make_unique<RdmaTransport>(fd, timeout, find_endpoint(local_ip), slot_bytes_from_env());
    return transport;
}

} // namespace strix::dist

#else // STRIX_HAVE_RDMA=0: the spellings parse everywhere; opening fails here (rdma-core headers/library were not found at build time).

#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include "strix/dist/communicator.hpp"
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
} // namespace strix::dist

#endif
