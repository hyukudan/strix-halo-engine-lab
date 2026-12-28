#pragma once

#include "strix/dist/communicator.hpp"
#include "strix/dist/mesh.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::dist {

// Each declared link owns its communicator and its own wire sequence. A line or ring can use link()
// for point-to-point traffic. Collectives support both full meshes and degree-2 1D rings (world >= 2);
// incomplete topologies without a mesh or ring fail before issuing any wire traffic.
enum class CollectiveTopology : std::uint8_t { none = 0, full_mesh = 1, ring_1d = 2 };

template<class Link>
class BasicPeerSet {
public:
    BasicPeerSet(std::uint32_t rank, std::uint32_t world, std::vector<std::unique_ptr<Link>> links)
        : rank_(rank), world_(world) {
        if (rank >= world) throw std::invalid_argument("dist peers: rank outside world");
        links_.resize(world);
        for (auto& link : links) {
            if (!link) throw std::invalid_argument("dist peers: empty link");
            const auto& group = link->group();
            if (!group.valid_link() || group.rank != rank || group.world != world)
                throw std::invalid_argument("dist peers: mismatched group");
            auto& slot = links_[group.peer_rank()];
            if (slot) throw std::invalid_argument("dist peers: duplicate link");
            slot = std::move(link);
        }
    }

    [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; }
    [[nodiscard]] std::uint32_t world() const noexcept { return world_; }
    [[nodiscard]] bool has_link(std::uint32_t peer) const noexcept { return peer < world_ && links_[peer] != nullptr; }
    [[nodiscard]] bool has_full_mesh() const noexcept {
        for (std::uint32_t p = 0; p < world_; ++p)
            if (p != rank_ && !links_[p]) return false;
        return true;
    }
    [[nodiscard]] bool has_ring() const noexcept {
        if (world_ <= 1U) return true;
        if (world_ == 2U) return has_link(1U - rank_);
        return has_link((rank_ + world_ - 1U) % world_) && has_link((rank_ + 1U) % world_);
    }
    [[nodiscard]] CollectiveTopology collective_topology() const noexcept {
        if (has_full_mesh()) return CollectiveTopology::full_mesh;
        if (has_ring()) return CollectiveTopology::ring_1d;
        return CollectiveTopology::none;
    }
    [[nodiscard]] Link& link(std::uint32_t peer) const {
        if (peer >= world_ || !links_[peer])
            throw std::invalid_argument("dist peers: no direct link to rank " + std::to_string(peer));
        return *links_[peer];
    }

    // Explicit bidirectional 1D ring all-gather over (rank - 1) mod world and (rank + 1) mod world.
    // Produces the identical rank-ordered slots[0..world-1] image as full-mesh all_gather() in
    // world - 1 stream-ordered exchanges per rank, preserving untouched slot padding [bytes..stride).
    template<class Stream>
    void all_gather_ring(Stream stream, void* slots, std::size_t stride, std::size_t bytes, const Tag& tag) {
        try {
            if (bytes > stride || stride > (std::numeric_limits<std::size_t>::max)() / world_ || (bytes && !slots))
                throw std::invalid_argument("dist peers: invalid gather slots");
            if (world_ <= 1U) return;
            const auto check_peer = [&](std::uint32_t peer) {
                if (bytes > link(peer).max_bytes()) throw std::invalid_argument("dist peers: gather exceeds link capacity");
            };
            if (world_ == 2U) {
                check_peer(1U - rank_);
            } else {
                check_peer((rank_ + world_ - 1U) % world_);
                check_peer((rank_ + 1U) % world_);
            }
            if (bytes == 0U) return;
            auto* base = static_cast<std::byte*>(slots);
            for (const auto& step : ring_all_gather_schedule(rank_, world_)) {
                link(step.peer).exchange(stream, base + stride * step.send_slot, base + stride * step.recv_slot, bytes, tag);
            }
        } catch (...) {
            cancel_pending("dist peers: ring gather failed");
            throw;
        }
    }

    // slot[rank] contains the local payload. All other slots are filled on stream, in global rank
    // order, with exactly bytes per slot. The caller owns world * stride bytes through stream completion.
    // Uses full mesh or 1D ring according to STRIX_DIST_COLLECTIVE_TOPOLOGY (default: auto).
    template<class Stream>
    void all_gather(Stream stream, void* slots, std::size_t stride, std::size_t bytes, const Tag& tag) {
        // Check the whole local topology before issuing traffic. A mismatched shape or link failure
        // is fatal to the collective and must wake the other ranks' pending exchanges.
        try {
            if (bytes > stride || stride > (std::numeric_limits<std::size_t>::max)() / world_ || (bytes && !slots))
                throw std::invalid_argument("dist peers: invalid gather slots");
            const auto policy = collective_topology_policy();
            const bool full_mesh = has_full_mesh();
            const bool ring = has_ring();
            const bool use_ring = world_ >= 3U && (policy == CollectiveTopologyPolicy::ring ||
                                                   (policy == CollectiveTopologyPolicy::auto_select && !full_mesh && ring));
            if (use_ring) {
                if (!ring) throw std::invalid_argument("dist peers: missing ring neighbor link");
                all_gather_ring(stream, slots, stride, bytes, tag);
                return;
            }
            for_each_peer(rank_, world_, [&](std::uint32_t peer) {
                if (bytes > link(peer).max_bytes()) throw std::invalid_argument("dist peers: gather exceeds link capacity");
            });
            if (bytes == 0U) return;
            auto* base = static_cast<std::byte*>(slots);
            const void* mine = base + stride * rank_;
            for_each_peer(rank_, world_, [&](std::uint32_t peer) {
                link(peer).exchange(stream, mine, base + stride * peer, bytes, tag);
            });
        } catch (...) {
            cancel_pending("dist peers: gather failed");
            throw;
        }
    }

    void cancel_pending(const std::string& reason) noexcept {
        for (const auto& link : links_)
            if (link) link->cancel_pending(reason);
    }

    // After the collective stream has completed, surface device-side transport errors on every link.
    void check_exchanges() const {
        for (const auto& link : links_)
            if (link) link->check_exchanges();
    }

private:
    std::uint32_t rank_;
    std::uint32_t world_;
    std::vector<std::unique_ptr<Link>> links_;
};

using PeerSet = BasicPeerSet<Communicator>;

} // namespace strix::dist
