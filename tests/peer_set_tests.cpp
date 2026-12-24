#include "strix/dist/peer_set.hpp"
#include "strix/pair/gather_link.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <mutex>
#include <thread>

namespace {
namespace dist = strix::dist;

struct Message {
    dist::Tag tag;
    std::vector<std::byte> bytes;
};
struct Wire {
    std::array<std::deque<Message>, 2> incoming;
    std::mutex mutex;
    std::condition_variable ready;
    bool cancelled = false;
};

struct LoopLink {
    dist::Group identity;
    std::shared_ptr<Wire> wire;
    std::atomic<unsigned>* exchanges = nullptr;
    const dist::Group& group() const noexcept { return identity; }
    std::size_t max_bytes() const noexcept { return 64U; }
    void exchange(void*, const void* mine, void* peer, std::size_t bytes, dist::Tag tag) {
        if (exchanges) exchanges->fetch_add(1U, std::memory_order_relaxed);
        const auto side = identity.link_rank();
        const auto* src = static_cast<const std::byte*>(mine);
        std::unique_lock lock(wire->mutex);
        wire->incoming[1U - side].push_back({tag, {src, src + bytes}});
        wire->ready.notify_all();
        auto& pending = wire->incoming[side];
        if (!wire->ready.wait_for(lock, std::chrono::seconds(5), [&] { return wire->cancelled || !pending.empty(); }) ||
            wire->cancelled) throw std::runtime_error("loopback did not complete");
        const auto& received = pending.front();
        if (received.tag.request != tag.request || received.tag.kind != tag.kind || received.bytes.size() != bytes)
            throw std::runtime_error("loopback frame differs");
        std::memcpy(peer, received.bytes.data(), bytes);
        pending.pop_front();
    }
    void cancel_pending(const std::string&) noexcept {
        std::lock_guard lock(wire->mutex);
        wire->cancelled = true;
        wire->ready.notify_all();
    }
    void check_exchanges() const {}
};

struct HostOps {
    using Stream = void*;
    static Stream stream(void* s) { return s; }
    static dist::Tag tag(std::uint64_t call) { return {std::uint32_t(dist::TagKind::raw_slots), 0U, call}; }
    static void sync(Stream) {}
    static void fold(Stream, const float* slots, std::size_t stride, std::size_t count, std::uint32_t world, float* out) {
        for (std::size_t i = 0; i < count; ++i)
            out[i] = dist::fold_rank_order(slots + i, stride, world, std::plus<float>{});
    }
};

using Peers = dist::BasicPeerSet<LoopLink>;
using Gather = strix::pair::MeshGatherLink<HostOps, Peers>;
using Links = std::vector<std::unique_ptr<LoopLink>>;

dist::Group group(std::uint32_t rank, std::uint32_t world, std::uint32_t peer) {
    dist::Group value{rank, world};
    value.peer = peer;
    return value;
}

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void loopback(std::uint32_t world) {
    std::vector<Links> links(world);
    for (std::uint32_t a = 0; a < world; ++a) {
        for (auto b = world - 1U; b > a; --b) {
            auto wire = std::make_shared<Wire>();
            links[a].push_back(std::make_unique<LoopLink>(LoopLink{group(a, world, b), wire}));
            links[b].push_back(std::make_unique<LoopLink>(LoopLink{group(b, world, a), wire}));
        }
    }
    constexpr std::array<std::uint32_t, 4> bits{0x80000000U, 0x7fc00125U, 0x00000001U, 0xff800000U};
    constexpr std::array<float, 4> partials{0x1p25F, 1.0F, -0x1p25F, 3.0F};
    std::vector<std::exception_ptr> failed(world);
    std::vector<std::jthread> workers;
    for (std::uint32_t rank = 0; rank < world; ++rank) {
        workers.emplace_back([&, rank] {
            try {
                Peers peers(rank, world, std::move(links[rank]));
                Gather gather(peers);
                std::vector<std::uint32_t> slots(world * 2U, 0xfeedfaceU);
                slots[rank * 2U] = bits[rank];
                Gather::fn(&gather, nullptr, slots.data(), 2U * sizeof(bits[0]), sizeof(bits[0]));
                for (std::uint32_t peer = 0; peer < world; ++peer) {
                    check(slots[peer * 2U] == bits[peer], "gather differs bitwise from the single-rank image");
                    check(slots[peer * 2U + 1U] == 0xfeedfaceU, "gather touched slot padding");
                }

                std::vector<float> rows(world * 2U);
                rows[rank * 2U] = partials[rank];
                auto* out = rows.data() + rank * 2U;
                gather.reduce(nullptr, rows.data(), 2U * sizeof(float), 1U, out);
                const float expected = world < 3U ? partials[0] : world == 3U ? 0.0F : 3.0F;
                check(std::bit_cast<std::uint32_t>(*out) == std::bit_cast<std::uint32_t>(expected), "FP32 left fold differs");
                gather.finish(nullptr);
            } catch (...) { failed[rank] = std::current_exception(); }
        });
    }
    for (auto& worker : workers) worker.join();
    for (const auto& error : failed)
        if (error) std::rethrow_exception(error);
}

void admission() {
    Links links;
    auto wire = std::make_shared<Wire>();
    links.push_back(std::make_unique<LoopLink>(LoopLink{group(2U, 4U, 3U), wire}));
    Peers sparse(2U, 4U, std::move(links));
    check(sparse.link(3U).group().rank == 2U, "sparse set preserves declared edge");
    check(dist::Group{1U, 2U}.peer_rank() == 0U, "legacy group infers its peer");
    check(!dist::Group{1U, 3U}.valid_link(), "N-rank link needs a declared peer");
    std::array<std::byte, 4> slots{};
    bool refused = false;
    try { sparse.all_gather(nullptr, slots.data(), 1U, 1U, {}); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused && wire->cancelled && wire->incoming[0].empty() && wire->incoming[1].empty(),
          "incomplete mesh must fail before wire traffic");
}
void ring_loopback(std::uint32_t world, const char* topology_env = nullptr) {
    if (topology_env) {
#ifdef _WIN32
        _putenv_s("STRIX_DIST_COLLECTIVE_TOPOLOGY", topology_env);
#else
        ::setenv("STRIX_DIST_COLLECTIVE_TOPOLOGY", topology_env, 1);
#endif
    } else {
#ifdef _WIN32
        _putenv_s("STRIX_DIST_COLLECTIVE_TOPOLOGY", "");
#else
        ::unsetenv("STRIX_DIST_COLLECTIVE_TOPOLOGY");
#endif
    }
    // Build a strict degree-2 1D ring (only edges (r, (r+1)%world), NO diagonal/chord edges).
    std::vector<Links> links(world);
    std::vector<std::atomic<unsigned>> counts(world);
    for (auto& c : counts) c.store(0U);
    if (world == 2U) {
        auto wire = std::make_shared<Wire>();
        links[0].push_back(std::make_unique<LoopLink>(LoopLink{group(0U, 2U, 1U), wire, &counts[0]}));
        links[1].push_back(std::make_unique<LoopLink>(LoopLink{group(1U, 2U, 0U), wire, &counts[1]}));
    } else if (world >= 3U) {
        for (std::uint32_t a = 0; a < world; ++a) {
            const std::uint32_t b = (a + 1U) % world;
            auto wire = std::make_shared<Wire>();
            links[a].push_back(std::make_unique<LoopLink>(LoopLink{group(a, world, b), wire, &counts[a]}));
            links[b].push_back(std::make_unique<LoopLink>(LoopLink{group(b, world, a), wire, &counts[b]}));
        }
    }
    constexpr std::array<std::uint32_t, 6> bits{0x80000000U, 0x7fc00125U, 0x00000001U, 0xff800000U, 0x3f800001U, 0xdeadbeefU};
    constexpr std::array<float, 6> partials{0x1p25F, 1.0F, -0x1p25F, 3.0F, 0.25F, -2.5F};
    std::vector<std::exception_ptr> failed(world);
    std::vector<std::jthread> workers;
    for (std::uint32_t rank = 0; rank < world; ++rank) {
        workers.emplace_back([&, rank] {
            try {
                Peers peers(rank, world, std::move(links[rank]));
                check(peers.has_ring(), "ring topology not recognized");
                if (world >= 4U) {
                    check(!peers.has_full_mesh() && peers.collective_topology() == dist::CollectiveTopology::ring_1d,
                          "4+ ring misclassified as full mesh");
                }
                Gather gather(peers);
                std::vector<std::uint32_t> slots(world * 2U, 0xfeedfaceU);
                slots[rank * 2U] = bits[rank];
                Gather::fn(&gather, nullptr, slots.data(), 2U * sizeof(bits[0]), sizeof(bits[0]));
                for (std::uint32_t peer = 0; peer < world; ++peer) {
                    check(slots[peer * 2U] == bits[peer], "ring gather differs bitwise from source");
                    check(slots[peer * 2U + 1U] == 0xfeedfaceU, "ring gather touched slot padding");
                }

                std::vector<float> rows(world * 2U);
                rows[rank * 2U] = partials[rank];
                auto* out = rows.data() + rank * 2U;
                gather.reduce(nullptr, rows.data(), 2U * sizeof(float), 1U, out);
                float expected = partials[0];
                for (std::uint32_t k = 1; k < world; ++k) expected += partials[k];
                check(std::bit_cast<std::uint32_t>(*out) == std::bit_cast<std::uint32_t>(expected),
                      "ring FP32 left fold differs");
                gather.finish(nullptr);
            } catch (...) { failed[rank] = std::current_exception(); }
        });
    }
    for (auto& worker : workers) worker.join();
    for (const auto& error : failed)
        if (error) std::rethrow_exception(error);
    for (std::uint32_t rank = 0; rank < world; ++rank)
        check(counts[rank].load() == 2U * (world - 1U), "ring collective exceeded exact N-1 exchanges per rank");
}

void ring_rollback_policy() {
    // Rollback flag STRIX_DIST_COLLECTIVE_TOPOLOGY=mesh must refuse a 4-node degree-2 ring before wire traffic.
    Links links;
    auto w_left = std::make_shared<Wire>();
    auto w_right = std::make_shared<Wire>();
    links.push_back(std::make_unique<LoopLink>(LoopLink{group(1U, 4U, 0U), w_left}));
    links.push_back(std::make_unique<LoopLink>(LoopLink{group(1U, 4U, 2U), w_right}));
    Peers ring_node(1U, 4U, std::move(links));
    check(ring_node.has_ring() && !ring_node.has_full_mesh(), "ring node topology");
#ifdef _WIN32
    _putenv_s("STRIX_DIST_COLLECTIVE_TOPOLOGY", "mesh");
#else
    ::setenv("STRIX_DIST_COLLECTIVE_TOPOLOGY", "mesh", 1);
#endif
    std::array<std::byte, 4> slots{};
    bool refused = false;
    try { ring_node.all_gather(nullptr, slots.data(), 1U, 1U, {}); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused && w_left->cancelled && w_right->cancelled && w_left->incoming[0].empty() && w_right->incoming[0].empty(),
          "mesh rollback must refuse degree-2 ring before wire traffic");
#ifdef _WIN32
    _putenv_s("STRIX_DIST_COLLECTIVE_TOPOLOGY", "bogus");
#else
    ::setenv("STRIX_DIST_COLLECTIVE_TOPOLOGY", "bogus", 1);
#endif
    refused = false;
    try { ring_node.all_gather(nullptr, slots.data(), 1U, 1U, {}); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused, "invalid STRIX_DIST_COLLECTIVE_TOPOLOGY must be refused");
#ifdef _WIN32
    _putenv_s("STRIX_DIST_COLLECTIVE_TOPOLOGY", "");
#else
    ::unsetenv("STRIX_DIST_COLLECTIVE_TOPOLOGY");
#endif
}
}  // namespace

int main() {
    try {
        admission();
        for (const auto world : {1U, 2U, 3U, 4U}) loopback(world);
        for (const auto world : {2U, 3U, 4U, 5U, 6U}) ring_loopback(world);
        ring_loopback(4U, "ring");
        ring_rollback_policy();
        std::cout << "peer set tests: mesh (1..4) and 1D ring (2..6) passed\n";
    } catch (const std::exception& error) {
        std::cerr << "peer set tests: " << error.what() << '\n';
        return 1;
    }
}
