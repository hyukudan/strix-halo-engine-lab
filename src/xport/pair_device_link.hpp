#pragma once
// The link of a two-stage pair pipe (strix/pair/pipe.hpp): ordered control bytes on the host transport and, when a
// device exchange is open, seam pieces moved device snapshot to device snapshot. Each piece moves one way; the tags
// carry the sending direction and one sequence per direction (strix/pair/seam_tag.hpp), so a link may route pieces
// both ways and the link-rank-0 -> 1 direction keeps its single-sequence tags.
//
// Control (headers, piece CRCs, whole-frame CRC, consumption ACK) keeps its order and bytes. A piece above the eager
// size goes through dist::Communicator on every route (a mixed route's host head too): the sender posts no
// receive and the receiver no transmit, the receiver checks the identity and checksum (in-band on the GPU for the
// device part, the trailer for a host part), and no early receive is posted, so no scratch
// payload ever travels in the unused direction. With device CRC the staging computes the seam CRC-32C on the device
// at both ends. With host CRC, an eligible one-way host send uses the communicator's pinned copy for both checks.
// The communicator's route table (STRIX_DIST_ROUTE; the default table sends sizes from 1 MiB up to its host capacity,
// here one full seam piece, over the host path) decides which path a routed piece takes. The device exchange counts
// only its own share, so the receipt also states the pieces and bytes per path (strix/pair/piece_routes.hpp): zero
// device bytes next to host-route pieces is the table's choice, not a link that failed to engage.
//   STRIX_PAIR_LINK_ONE_WAY=0     the symmetric exchange (a full-size scratch payload in the unused direction); this
//                                 is only this rank's REQUEST: the ranks agree the mode at the wire-mode exchange or
//                                 at agree_link() (wire_mode.hpp: one-way only when both allow it) and the link uses
//                                 the agreed mode
//   STRIX_PAIR_LINK_DEVICE_CRC=0  host CRC of each routed piece (the sender copies it to the host, the receiver reads
//                                 it back). A request too: the device CRC runs only when both ranks allow it, else
//                                 both compute the host CRC of a routed piece (and the seam keeps its CRC)
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/piece_routes.hpp"
#include "strix/pair/pipe.hpp"
#include "strix/pair/seam_tag.hpp"
#include "strix/pair/wire_mode.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace strix::pair {
class DeviceLink {
public:
    // Pieces of this size or less stay on the host transport.
    static constexpr std::size_t eager_bytes = 65536U;
    // `plan`: the communicator's group plan word (both ranks the same); `label`: stderr prefix of the receipts.
    DeviceLink(unsigned rank, std::uint64_t plan, dist::OpenedTransport opened, std::string label)
        : DeviceLink(dist::Group{rank, 2U, 0U, plan}, std::move(opened), std::move(label)) {}
    // One pipe edge in a larger group, with global rank and peer in the device envelope.
    DeviceLink(dist::Group group, dist::OpenedTransport opened, std::string label)
        : label_(std::move(label)), tags_(group.valid_link() ? group.link_rank() : 0U) {
        if (!group.valid_link() || !opened.host) throw std::invalid_argument("pair link: invalid link");
        if (!opened.receipt.empty()) std::fprintf(stderr, "%s transport: %s\n", label_.c_str(), opened.receipt.c_str());
        if (!opened.direct) {
            host_ = std::move(opened.host);
            std::fprintf(stderr, "%s transport routes: host-only\n", label_.c_str());
            return;
        }
        check(hipGetDevice(&device_));
        // Create before handing ownership to the communicator; all storage
        // outlives its queued copies, including failure teardown.
        check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
        try {
            comm_ = std::make_unique<dist::Communicator>(group, std::move(opened.host), std::move(opened.direct), seam_piece_bytes);
        } catch (...) { (void)hipStreamDestroy(stream_); throw; }
        std::fprintf(stderr, "%s transport routes: %s; seam pieces %s, %s CRC; a full %zu-byte seam piece takes the %s route\n",
            label_.c_str(), comm_->route_text().c_str(), one_way_ ? "one-way" : "symmetric", device_crc_ ? "device" : "host",
            seam_piece_bytes, dist::route_path_name(piece_route(comm_->routes(), seam_piece_bytes)));
    }
    // A link that is already open (a deployment handshake exchanged its facts on it): host path only.
    DeviceLink(std::unique_ptr<dist::Transport> link, std::string label) : label_(std::move(label)), host_(std::move(link)) {
        if (!host_) throw std::invalid_argument("pair prefill: empty deployment link");
        std::fprintf(stderr, "%s transport routes: host-only (deployment link)\n", label_.c_str());
    }
    ~DeviceLink() {
        if (comm_) { (void)hipSetDevice(device_); comm_->retire_cancelled(); }
        if (stream_) (void)hipStreamSynchronize(stream_);
        comm_.reset();
        if (stream_) (void)hipStreamDestroy(stream_);
        if (scratch_) (void)hipFree(scratch_);
    }
    DeviceLink(const DeviceLink&) = delete;
    DeviceLink& operator=(const DeviceLink&) = delete;
    void send(std::span<const std::byte> data) { transport().send(data); }
    void receive(std::span<std::byte> data) { transport().receive(data); }
    // Use the host channel before a pipe starts consuming its control stream.
    void exchange_control(std::span<const std::byte> out, std::span<std::byte> in) { transport().exchange(out, in); }
    // Phase 1 of cancellation: poison and wake only. The pipe worker may still be inside the communicator; the storage is
    // retired by retire() after the pipe joined (finish() or the destructor).
    void abort(const std::string& why) { if (comm_) comm_->signal_cancel(why); else host_->abort(why); }
    // Phase 2: after every thread that used this link joined. Idempotent.
    void retire() noexcept { if (comm_) comm_->retire_cancelled(); }
    // This rank's transfer-mode request for the wire-mode agreement, and the agreed mode (set before any worker starts).
    [[nodiscard]] TransferMode requested_transfer() const noexcept {
        return !comm_ ? TransferMode::host_only : one_way_ ? TransferMode::one_way : TransferMode::symmetric;
    }
    // This rank's device-CRC request (STRIX_PAIR_LINK_DEVICE_CRC); meaningful only with a device route.
    [[nodiscard]] bool requested_device_crc() const noexcept { return comm_ && device_crc_; }
    // The agreed link facts, before any worker starts: transfer mode, where a routed piece's CRC is computed, and
    // whether the seam may elide its second host CRC.
    void use_agreement(const LinkAgreement& agreed) {
        if ((agreed.transfer == TransferMode::host_only) != !comm_) throw std::logic_error("pair link: agreed transfer mode does not match the route");
        if (comm_) one_way_ = agreed.transfer == TransferMode::one_way;
        device_crc_ = comm_ && agreed.device_crc;
        agreed_crc_elided_ = agreed.crc_elided;
    }
    // Agreed seam CRC elision (set by agree_link() / use_agreement(); false until agreed).
    [[nodiscard]] bool crc_elided() const noexcept { return agreed_crc_elided_; }
    // Every byte of send() / receive() is checked below this link (dist::Transport::verifies_delivery, the usb4
    // integrity links): a pipe on it skips its own host piece CRC (PipeOptions::delivery_verified).
    [[nodiscard]] bool verifies_delivery() { return transport().verifies_delivery(); }
    // A pair session without a WireMode descriptor agrees the same link facts once, at the same program point on both
    // ranks, before any pipe (wire_mode.hpp agree_link): the link stores the agreed transfer mode, device CRC and seam
    // CRC elision (crc_elided()). Never the local STRIX_PAIR_LINK_ONE_WAY / verifies_delivery() alone.
    LinkAgreement agree_link() {
        const auto agreed = pair::agree_link(LinkOffer{requested_transfer(), verifies_delivery(), requested_device_crc()},
            [this](std::span<const std::byte> out, std::span<std::byte> in) { exchange_control(out, in); });
        use_agreement(agreed);
        return agreed;
    }
    // After the pipe joined: retires what the device route still holds and prints the link's byte receipt.
    void finish() {
        if (!comm_) return;
        comm_->retire_cancelled();
        check(hipSetDevice(device_));
        check(hipStreamSynchronize(stream_));
        comm_->release_transport(nullptr);
        comm_->check_exchanges();
        const auto* direct = comm_->device_exchange();
        const auto stats = direct ? direct->stats() : dist::DeviceExchangeStats{};
        // pieces / one-way / device-*-bytes: the device exchange's own operations. The *-route-* fields: every routed
        // piece by the path its size took in the route table.
        std::fprintf(stderr, "%s link: pieces=%llu one-way=%llu device-tx-bytes=%llu device-rx-bytes=%llu prepost-misses=%llu %s\n",
            label_.c_str(), static_cast<unsigned long long>(stats.exchanges), static_cast<unsigned long long>(stats.one_way),
            static_cast<unsigned long long>(stats.bytes_tx), static_cast<unsigned long long>(stats.bytes_rx),
            static_cast<unsigned long long>(stats.prepost_misses), routed_.text().c_str());
    }
    // The size rule of piece(): which pieces this link moves itself.
    [[nodiscard]] bool routes(std::size_t bytes) const noexcept { return comm_ && bytes > eager_bytes; }
    // Bind after link agreement. The host-only optimization is disjoint
    // from device CRC, mixed transfers and symmetric exchanges.
    void bind_staging(PipeStaging& staging) {
        staging.route_device([this](std::size_t bytes) { return device_crc_ && routes(bytes); });
        if (!one_way_ || device_crc_ || !comm_) return;
        staging.offer_crc_send(
            [this](std::size_t bytes) { return routes(bytes) && comm_->host_routed(bytes); },
            [this](void* device, std::size_t bytes) {
                check(hipSetDevice(device_));
                const auto crc = comm_->send_crc_prefixed(stream_, device, bytes, tags_.next(true));
                comm_->check_exchanges();
                routed_.add(dist::RoutePath::host, bytes);
                return crc;
            });
    }
    // Pipe::TransferPiece: moves one staged piece (true) or leaves it to send()/receive() (false).
    bool piece(bool sending, PipeStaging& staging, std::size_t offset, std::size_t bytes) {
        if (!routes(bytes)) return false;
        void* device = staging.device_piece(offset);
        if (!device) throw std::logic_error("pair prefill routed transfer requires device staging on both ranks");
        check(hipSetDevice(device_));
        routed_.add(piece_route(comm_->routes(), bytes), bytes);
        const dist::Tag tag = tags_.next(sending);
        if (one_way_ && comm_->transfer(stream_, sending, device, bytes, tag)) {
            // The sender does not wait: its snapshot is immutable until the consumption ACK and the receiver's GPU
            // checks the frame. The receiver completes the gather before the CRC and before the slot is reused.
            if (!sending) check(hipStreamSynchronize(stream_));
        } else {
            // Symmetric fallback (STRIX_PAIR_LINK_ONE_WAY=0, or a device engine without a one-way form): scratch in the
            // unused direction. Its early receive is retired once, after the pipe joins (finish()). Every route of
            // transfer() (host, device, mixed head + tail) is one way, so the default path never gets here.
            if (!scratch_) {
                check(hipMalloc(&scratch_, seam_piece_bytes));
                check(hipMemset(scratch_, 0, seam_piece_bytes));
            }
            comm_->exchange(nullptr, sending ? device : scratch_, sending ? scratch_ : device, bytes, tag);
            check(hipStreamSynchronize(nullptr));
        }
        comm_->check_exchanges();
        if (!sending && !staging.device_routed(offset, bytes)) staging.read_device_piece(offset, bytes);
        return true;
    }
private:
    std::string label_;
    int device_ = 0;
    void* scratch_ = nullptr;      // symmetric fallback only, allocated on first use
    hipStream_t stream_ = nullptr; // one-way transfers: the scatter (sender) or gather (receiver) of each piece
    bool one_way_ = envcfg::flag("STRIX_PAIR_LINK_ONE_WAY", true);
    bool device_crc_ = envcfg::flag("STRIX_PAIR_LINK_DEVICE_CRC", true);
    bool agreed_crc_elided_ = false;
    std::unique_ptr<dist::Transport> host_;
    std::unique_ptr<dist::Communicator> comm_;
    SeamTags tags_{0U};
    PieceRouteCounts routed_;      // routed pieces by route-table path (the receipt of finish())
    dist::Transport& transport() { return comm_ ? comm_->transport() : *host_; }
    static void check(hipError_t status) {
        if (status != hipSuccess) throw std::runtime_error(std::string("pair link: ") + hipGetErrorString(status));
    }
};
} // namespace strix::pair
