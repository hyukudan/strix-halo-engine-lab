#pragma once
// Host collectives over N ranks (model- and vendor-agnostic): ordered all-gather and ordered all-reduce built from
// pairwise symmetric exchanges, one per peer. Used for small host records (device facts, plan hashes, partial sums
// of host reductions). PeerSet uses the same schedule for device buffers.
// - Schedule: every rank exchanges with its peers in ascending rank order. Each rank then walks the pairs that touch it
//   in the global lexicographic order of pairs (min, max), so the globally smallest pending pair is the next exchange of
//   both of its ranks and blocking (rendezvous) exchanges cannot deadlock for any N.
// - Order: all_reduce_ordered folds ((p0 + p1) + p2) + ... in rank order on every rank, so every rank holds the same
//   bits; at N == 2 that is p0 + p1, the pair routes' fold.
// - N == 2: exactly one exchange of the own record with the peer (the pair wire, unchanged).
// Home: shared (host shared). Bound by: deploy facts exchange (strix/deploy/binding.hpp exchange_facts).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "strix/dist/transport.hpp"
#include "strix/env_flags.hpp"

namespace strix::dist {
// Symmetric exchange with one peer: sends `out`, receives the peer's record of the same size into `in`.
using PeerExchange = std::function<void(std::uint32_t peer, std::span<const std::byte> out, std::span<std::byte> in)>;

// Collective routing policy for world >= 3 (STRIX_DIST_COLLECTIVE_TOPOLOGY):
//   auto (default): uses full mesh when all direct links exist, or 1D ring when only ring-neighbor links exist.
//   ring:           forces bidirectional 1D ring routing over (rank - 1) mod N and (rank + 1) mod N.
//   mesh:           forces full-mesh all-to-all routing (rollback flag to disable 1D ring routing).
enum class CollectiveTopologyPolicy : std::uint8_t { auto_select = 0, ring = 1, mesh = 2 };

[[nodiscard]] inline CollectiveTopologyPolicy collective_topology_policy() {
    const char* raw = strix::envcfg::text("STRIX_DIST_COLLECTIVE_TOPOLOGY");
    if (raw == nullptr || raw[0] == '\0' || std::string_view(raw) == "auto") return CollectiveTopologyPolicy::auto_select;
    if (std::string_view(raw) == "ring") return CollectiveTopologyPolicy::ring;
    if (std::string_view(raw) == "mesh") return CollectiveTopologyPolicy::mesh;
    throw std::invalid_argument(std::string("STRIX_DIST_COLLECTIVE_TOPOLOGY=") + raw + ": expected auto, ring or mesh");
}

template<class Exchange>
void for_each_peer(std::uint32_t rank, std::uint32_t world, Exchange&& exchange) {
    for (std::uint32_t peer = 0; peer < world; ++peer)
        if (peer != rank) exchange(peer);
}

// One bidirectional step of a deadlock-free 1D ring all-gather over N >= 2 ranks.
// Uses only ring-neighbor edges ((rank - 1) mod N and (rank + 1) mod N) in a valid
// 2-phase (even N) or 3-phase (odd N) edge coloring, executing exactly N - 1 exchanges
// per rank with zero redundant slot traffic. Reversing the schedule yields the exact
// transpose (bidirectional 1D ring reduce-scatter).
struct RingStep {
    std::uint32_t peer = 0;
    std::uint32_t send_slot = 0;
    std::uint32_t recv_slot = 0;
};

[[nodiscard]] inline std::vector<RingStep> ring_all_gather_schedule(std::uint32_t rank, std::uint32_t world) {
    if (world == 0U || rank >= world)
        throw std::invalid_argument("ring: rank " + std::to_string(rank) + " outside world " + std::to_string(world));
    std::vector<RingStep> steps;
    if (world == 1U) return steps;
    if (world == 2U) {
        const std::uint32_t peer = 1U - rank;
        steps.push_back({peer, rank, peer});
        return steps;
    }
    steps.reserve(world - 1U);
    const std::uint32_t left = (rank + world - 1U) % world;
    const std::uint32_t right = (rank + 1U) % world;
    const auto add_right = [&](std::uint32_t s) {
        const std::uint32_t send_slot = (rank + world - (s % world)) % world;
        const std::uint32_t recv_slot = (right + s) % world;
        steps.push_back({right, send_slot, recv_slot});
    };
    const auto add_left = [&](std::uint32_t s) {
        const std::uint32_t send_slot = (rank + s) % world;
        const std::uint32_t recv_slot = (left + world - (s % world)) % world;
        steps.push_back({left, send_slot, recv_slot});
    };
    const std::uint32_t full_steps = (world - 1U) / 2U;
    const bool even_world = (world % 2U) == 0U;
    for (std::uint32_t s = 0; s < full_steps; ++s) {
        if (even_world) {
            if ((rank & 1U) == 0U) {
                add_right(s);
                add_left(s);
            } else {
                add_left(s);
                add_right(s);
            }
        } else {
            if (rank == 0U) {
                add_right(s);
                add_left(s);
            } else if (rank == world - 1U) {
                add_left(s);
                add_right(s);
            } else if ((rank & 1U) == 0U) {
                add_right(s);
                add_left(s);
            } else {
                add_left(s);
                add_right(s);
            }
        }
    }
    if (even_world) {
        // Half-step on even edges (0,1), (2,3), ... fills each rank's opposite slot (rank + world/2) % world.
        const std::uint32_t s = full_steps;
        if ((rank & 1U) == 0U) add_right(s);
        else add_left(s);
    }
    return steps;
}

template<class Add>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline float fold_rank_order(const float* first, std::size_t stride, std::uint32_t world, Add add) {
    float sum = *first;
    for (std::uint32_t rank = 1; rank < world; ++rank) sum = add(sum, first[rank * stride]);
    return sum;
}

// `all` holds world records of mine.size() bytes in rank order; all[rank] receives a copy of `mine`.
inline void all_gather(std::uint32_t rank, std::uint32_t world, std::span<const std::byte> mine, std::span<std::byte> all,
                       const PeerExchange& exchange) {
    if (world == 0U || rank >= world) throw std::invalid_argument("mesh: rank " + std::to_string(rank) + " outside world " + std::to_string(world));
    const auto size = mine.size();
    if (all.size() != size * world) throw std::invalid_argument("mesh: gather buffer is not world x record bytes");
    if (size != 0U) std::memcpy(all.data() + size * rank, mine.data(), size);
    for_each_peer(rank, world, [&](std::uint32_t peer) { exchange(peer, mine, all.subspan(size * peer, size)); });
}

// 1D ring all-gather over world >= 1 ranks using only ring-neighbor links ((rank +/- 1) mod world).
// Produces the identical rank-ordered `all` buffer as all_gather() in exactly world - 1 exchanges per rank.
inline void all_gather_ring(std::uint32_t rank, std::uint32_t world, std::span<const std::byte> mine, std::span<std::byte> all,
                            const PeerExchange& exchange) {
    if (world == 0U || rank >= world) throw std::invalid_argument("ring: rank " + std::to_string(rank) + " outside world " + std::to_string(world));
    const auto size = mine.size();
    if (all.size() != size * world) throw std::invalid_argument("ring: gather buffer is not world x record bytes");
    if (size != 0U) std::memcpy(all.data() + size * rank, mine.data(), size);
    if (world <= 1U || size == 0U) return;
    for (const auto& step : ring_all_gather_schedule(rank, world)) {
        exchange(step.peer,
                 std::span<const std::byte>(all.data() + size * step.send_slot, size),
                 all.subspan(size * step.recv_slot, size));
    }
}

// Every rank ends with the same values: the rank-ordered left fold of the world partials.
inline void all_reduce_ordered(std::uint32_t rank, std::uint32_t world, std::span<float> values, const PeerExchange& exchange) {
    std::vector<float> partials(values.size() * world);
    all_gather(rank, world, std::as_bytes(values), std::as_writable_bytes(std::span<float>(partials)), exchange);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = fold_rank_order(partials.data() + i, values.size(), world, std::plus<float>{});
}

// Exact rank-ordered left fold over a 1D ring (bitwise identical to all_reduce_ordered).
inline void all_reduce_ordered_ring(std::uint32_t rank, std::uint32_t world, std::span<float> values, const PeerExchange& exchange) {
    std::vector<float> partials(values.size() * world);
    all_gather_ring(rank, world, std::as_bytes(values), std::as_writable_bytes(std::span<float>(partials)), exchange);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = fold_rank_order(partials.data() + i, values.size(), world, std::plus<float>{});
}

// Bandwidth-optimal bidirectional 1D ring all-reduce (reduce-scatter + all-gather):
// moves 2 * (world - 1) / world * B bytes per rank over ring-neighbor links only.
// Every rank ends with identical bits (each chunk is reduced on its owner rank and broadcast).
inline void all_reduce_ring_chunked(std::uint32_t rank, std::uint32_t world, std::span<float> values, const PeerExchange& exchange) {
    if (world == 0U || rank >= world) throw std::invalid_argument("ring: rank " + std::to_string(rank) + " outside world " + std::to_string(world));
    if (world == 1U || values.empty()) return;
    if (values.size() < world) {
        all_reduce_ordered_ring(rank, world, values, exchange);
        return;
    }
    const std::size_t chunk_elems = (values.size() + world - 1U) / world;
    std::vector<float> padded(chunk_elems * world, 0.0F);
    std::memcpy(padded.data(), values.data(), values.size() * sizeof(float));
    std::vector<float> recv_buf(chunk_elems, 0.0F);
    const auto steps = ring_all_gather_schedule(rank, world);
    // Phase 1: Bidirectional ring reduce-scatter (exact reverse of all-gather schedule).
    for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
        const auto& step = *it;
        const auto* send_ptr = padded.data() + chunk_elems * step.recv_slot;
        exchange(step.peer,
                 std::as_bytes(std::span<const float>(send_ptr, chunk_elems)),
                 std::as_writable_bytes(std::span<float>(recv_buf)));
        auto* acc = padded.data() + chunk_elems * step.send_slot;
        for (std::size_t i = 0; i < chunk_elems; ++i) acc[i] += recv_buf[i];
    }
    // Phase 2: Bidirectional ring all-gather of each rank's fully reduced chunk `rank`.
    for (const auto& step : steps) {
        const auto* send_ptr = padded.data() + chunk_elems * step.send_slot;
        auto* dst_ptr = padded.data() + chunk_elems * step.recv_slot;
        exchange(step.peer,
                 std::as_bytes(std::span<const float>(send_ptr, chunk_elems)),
                 std::as_writable_bytes(std::span<float>(dst_ptr, chunk_elems)));
    }
    std::memcpy(values.data(), padded.data(), values.size() * sizeof(float));
}

// PeerExchange over one Transport per peer (peers[r]: the transport joining this rank to rank r; the own slot is
// ignored). A peer without a transport is refused by name: a topology whose collectives need a relay is not a mesh.
inline PeerExchange mesh_exchange(std::vector<Transport*> peers) {
    return [peers = std::move(peers)](std::uint32_t peer, std::span<const std::byte> out, std::span<std::byte> in) {
        if (peer >= peers.size() || peers[peer] == nullptr)
            throw std::invalid_argument("mesh: no direct link to rank " + std::to_string(peer) + " (collectives need a full mesh)");
        peers[peer]->exchange(out, in);
    };
}

// Topology-aware host all-gather over a per-rank Transport table: automatically uses 1D ring when only
// ring-neighbor transports are present (or when STRIX_DIST_COLLECTIVE_TOPOLOGY=ring), or full mesh
// when all direct links exist (and STRIX_DIST_COLLECTIVE_TOPOLOGY=mesh forces full mesh).
inline void all_gather_auto(std::uint32_t rank, std::uint32_t world, std::span<const std::byte> mine,
                            std::span<std::byte> all, std::span<Transport* const> peers) {
    if (world == 0U || rank >= world) throw std::invalid_argument("dist: rank " + std::to_string(rank) + " outside world " + std::to_string(world));
    if (peers.size() < world) throw std::invalid_argument("dist: peer transport table smaller than world");
    bool full_mesh = true;
    for (std::uint32_t p = 0; p < world; ++p)
        if (p != rank && peers[p] == nullptr) full_mesh = false;
    const bool has_ring = world <= 1U ||
        (world == 2U ? peers[1U - rank] != nullptr
                     : peers[(rank + world - 1U) % world] != nullptr && peers[(rank + 1U) % world] != nullptr);
    const auto policy = collective_topology_policy();
    const bool use_ring = world >= 3U && (policy == CollectiveTopologyPolicy::ring ||
                                          (policy == CollectiveTopologyPolicy::auto_select && !full_mesh && has_ring));
    if (use_ring && !has_ring)
        throw std::invalid_argument("ring: missing direct link to ring neighbor");
    if (!use_ring && !full_mesh)
        throw std::invalid_argument("dist: incomplete topology (need a full mesh or a 1D ring)");
    const auto ex = mesh_exchange(std::vector<Transport*>(peers.begin(), peers.end()));
    if (use_ring) all_gather_ring(rank, world, mine, all, ex);
    else all_gather(rank, world, mine, all, ex);
}
} // namespace strix::dist
