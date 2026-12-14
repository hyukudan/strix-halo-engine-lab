#pragma once
// The one deployment binding shared by every engine adapter: checked byte
// arithmetic, pin queries, inspection inventory binding, rank-ordered live
// device-fact exchange and canonical plan-hash agreement. Host transport only;
// every call here runs before any device owner is constructed.
#include "strix/deploy/plan.hpp"
#include "strix/device/process_topology.hpp"
#include "strix/dist/mesh.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::deploy {

inline std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    if (b > UINT64_MAX - a) throw std::overflow_error("deployment byte sum overflow");
    return a + b;
}
inline std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::overflow_error("deployment byte product overflow");
    return a * b;
}
inline std::uint64_t aligned(std::uint64_t n, std::uint64_t a) {
    if (!a) throw std::invalid_argument("deployment alignment must be nonzero");
    return checked_mul(checked_add(n, a - 1) / a, a);
}

// True when the TOML explicitly selected this key (bare or memory.-qualified);
// adapters keep implicit CLI defaults for everything else.
inline bool pinned(const Spec& s, const std::string& name) {
    return s.pins.contains(name) || s.pins.contains("memory." + name);
}

// A planning snapshot of the same observations for partition and deployment.
// Never mutate the process declaration or publish rank-local facts as peer facts.
struct RankedInventory {
    device::Topology topology;
    std::vector<DeviceFacts> devices;
};
[[nodiscard]] RankedInventory bind_topology(const device::Topology& topology, std::vector<DeviceFacts> devices,
                                             std::optional<unsigned> only_rank = {});

inline std::vector<DeviceFacts> apply_rank_budgets(std::vector<DeviceFacts> devices,
                                                   std::optional<unsigned> only_rank = {}) {
    const auto* topology = device::resolved_process_topology();
    if (!topology || !device::topology_declared()) return devices;
    return bind_topology(*topology, std::move(devices), only_rank).devices;
}

// Inspection: the orchestrator-supplied inventory with this rank's entry replaced
// by the fresh local observation. Never invents a peer.
inline std::vector<DeviceFacts> inspection_devices(const Spec& spec, unsigned rank, const DeviceFacts& local) {
    auto devices = spec.devices;
    if (devices.empty()) return apply_rank_budgets({local}, rank);
    if (rank >= devices.size()) throw std::invalid_argument("deployment: rank outside supplied inventory");
    devices[rank] = local;
    return apply_rank_budgets(std::move(devices));
}

inline void require_plan(const Plan& plan) {
    if (plan.refused) throw std::runtime_error("deployment refused: " + plan.refusal +
        (plan.reasons.empty() ? "" : "; " + plan.reasons.back()));
}

// Symmetric host exchange: send `out`, receive the peer's same-sized buffer into `in`.
using Exchange = std::function<void(std::span<const std::byte> out, std::span<std::byte> in)>;

// Fresh rank-ordered observations. Wire fields deliberately exclude private
// observation paths (drm_device) and optional GTT/VRAM detail.
namespace detail {
struct FactsWire {
    std::uint64_t magic, rank, version, cu, total, free, unified;
    std::array<char, 64> gfx, source;
};
inline constexpr std::uint64_t facts_magic = 0x53544445504c3034ULL;
inline FactsWire encode_facts(unsigned rank, const DeviceFacts& local) {
    FactsWire mine{};
    mine.magic = facts_magic; mine.rank = rank;
    mine.version = local.gfx_target_version; mine.cu = local.cu_count;
    mine.total = local.mem_total_bytes; mine.free = local.mem_free_bytes; mine.unified = local.unified;
    if (local.gfx_target.size() >= mine.gfx.size() || local.source.size() >= mine.source.size())
        throw std::invalid_argument("deployment: observation string exceeds wire limit");
    std::copy(local.gfx_target.begin(), local.gfx_target.end(), mine.gfx.begin());
    std::copy(local.source.begin(), local.source.end(), mine.source.begin());
    return mine;
}
inline DeviceFacts decode_facts(const FactsWire& peer, unsigned expected_rank) {
    if (peer.magic != facts_magic || peer.rank != expected_rank || peer.cu > UINT32_MAX || peer.unified > 1 ||
        peer.gfx.back() || peer.source.back()) throw std::runtime_error("deployment: incompatible peer facts");
    DeviceFacts remote;
    remote.gfx_target = peer.gfx.data(); remote.source = peer.source.data();
    remote.gfx_target_version = peer.version; remote.cu_count = static_cast<std::uint32_t>(peer.cu);
    remote.mem_total_bytes = peer.total; remote.mem_free_bytes = peer.free; remote.unified = peer.unified != 0;
    return remote;
}
} // namespace detail

// N ranks: every rank sends its record to every peer (dist/mesh.hpp schedule: peers in ascending rank order, deadlock
// free) and ends with the same rank-ordered facts. `exchange(peer, out, in)` swaps one record with rank `peer`.
inline std::vector<DeviceFacts> exchange_facts(unsigned rank, unsigned world, const DeviceFacts& local,
                                               const dist::PeerExchange& exchange) {
    if (world == 0U || rank >= world) throw std::invalid_argument("deployment: rank outside the declared world");
    const auto mine = detail::encode_facts(rank, local);
    std::vector<detail::FactsWire> all(world);
    dist::all_gather(rank, world, std::as_bytes(std::span(&mine, 1)), std::as_writable_bytes(std::span(all)), exchange);
    std::vector<DeviceFacts> devices(world);
    for (unsigned r = 0; r < world; ++r) devices[r] = r == rank ? local : detail::decode_facts(all[r], r);
    return apply_rank_budgets(std::move(devices));
}

// Two ranks over the pair's symmetric Exchange: the N = 2 form of exchange_facts (one exchange of one record).
inline std::vector<DeviceFacts> exchange_pair_facts(unsigned rank, const DeviceFacts& local, const Exchange& exchange) {
    if (rank > 1) throw std::invalid_argument("deployment: pair rank must be 0 or 1");
    return exchange_facts(rank, 2U, local, [&](std::uint32_t, std::span<const std::byte> out, std::span<std::byte> in) {
        exchange(out, in);
    });
}

// Both ranks must have resolved the same canonical plan. Refusal is left to require_plan.
inline void agree_plan(const Plan& plan, const Exchange& exchange) {
    std::array<char, 16> own{}, other{};
    const auto id = plan.hash();
    if (id.size() > own.size()) throw std::logic_error("deployment: plan id exceeds wire size");
    std::copy(id.begin(), id.end(), own.begin());
    exchange(std::as_bytes(std::span(own)), std::as_writable_bytes(std::span(other)));
    if (own != other) throw std::runtime_error("deployment: peer plan hash mismatch");
}

// Live pair resolution: exchange facts, resolve the same inventory on both ranks, agree.
inline Plan resolve_pair(const Spec& spec, const FootprintProvider& provider,
                         unsigned rank, const DeviceFacts& local, const Exchange& exchange) {
    auto plan = resolve(spec, exchange_pair_facts(rank, local, exchange), provider);
    agree_plan(plan, exchange);
    return plan;
}

} // namespace strix::deploy
