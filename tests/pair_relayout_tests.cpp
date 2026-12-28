// strix/pair/relayout.hpp: after the exchange every rank holds every layer's state equal to the owner's bytes (the
// non-owner's stale bytes are replaced, the owner's own bytes are untouched); a header disagreement makes both ranks
// throw before any payload moves; the plan follows StageMap::owns.
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "strix/pair/relayout.hpp"

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
}

// Ordered in-memory duplex link: q[r] carries bytes from rank r to rank 1 - r.
struct Wire {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::byte> q[2];
    bool aborted = false;
    strix::pair::relayout::Link link(unsigned rank) {
        strix::pair::relayout::Link l;
        l.send = [this, rank](std::span<const std::byte> b) {
            std::lock_guard<std::mutex> g(m);
            q[rank].insert(q[rank].end(), b.begin(), b.end());
            cv.notify_all();
        };
        l.receive = [this, rank](std::span<std::byte> b) {
            std::unique_lock<std::mutex> g(m);
            auto& in = q[1U - rank];
            for (auto& x : b) {
                cv.wait(g, [&] { return aborted || !in.empty(); });
                if (in.empty()) throw std::runtime_error("wire aborted");
                x = in.front();
                in.pop_front();
            }
        };
        l.abort = [this](const std::string&) {
            std::lock_guard<std::mutex> g(m);
            aborted = true;
            cv.notify_all();
        };
        return l;
    }
};

std::byte truth(std::uint32_t layer, std::size_t i) { return static_cast<std::byte>((layer * 131U + i * 7U + 3U) & 0xFFU); }

struct Rank {
    std::vector<std::vector<std::byte>> state;  // per layer
    strix::pair::relayout::Stats stats;
    std::string error;
};

// Each rank: owned layers hold the truth, the others stale 0xEE bytes; sizes(rank, layer) = that rank's byte count.
template <class Sizes>
void run(const strix::pair::StageMap& map, std::uint64_t id0, std::uint64_t id1, Sizes&& sizes, Rank (&r)[2]) {
    Wire w;
    std::thread th[2];
    for (unsigned k = 0; k < 2U; ++k) {
        r[k].state.assign(map.layers(), {});
        for (std::uint32_t l = 0; l < map.layers(); ++l) {
            r[k].state[l].assign(static_cast<std::size_t>(sizes(k, l)), std::byte{0xEE});
            if (map.owns(k, l))
                for (std::size_t i = 0; i < r[k].state[l].size(); ++i) r[k].state[l][i] = truth(l, i);
        }
    }
    for (unsigned k = 0; k < 2U; ++k)
        th[k] = std::thread([&, k] {
            try {
                const auto p = strix::pair::relayout::plan(map, k, [&](std::uint32_t l) { return sizes(k, l); });
                strix::pair::relayout::Io io;
                io.save = [&](std::uint32_t l, std::span<std::byte> out) {
                    if (out.size() != r[k].state[l].size()) throw std::runtime_error("save size");
                    std::memcpy(out.data(), r[k].state[l].data(), out.size());
                };
                io.load = [&](std::uint32_t l, std::span<const std::byte> in) {
                    if (in.size() != r[k].state[l].size()) throw std::runtime_error("load size");
                    std::memcpy(r[k].state[l].data(), in.data(), in.size());
                };
                r[k].stats = strix::pair::relayout::exchange(map, k, k == 0U ? id0 : id1, p, w.link(k), io);
            } catch (const std::exception& e) {
                r[k].error = e.what();
                w.link(k).abort(e.what());
            }
        });
    for (auto& t : th) t.join();
}

void test_moves_every_layer(const char* text) {
    const auto map = strix::pair::StageMap::parse(text, 42U);
    const auto sizes = [](unsigned, std::uint32_t l) -> std::uint64_t { return l % 5U == 3U ? 0U : 1000U + 37U * l; };
    Rank r[2];
    run(map, 77U, 77U, sizes, r);
    const std::string tag = std::string("map ") + text;
    expect(r[0].error.empty() && r[1].error.empty(), tag + ": no error (" + r[0].error + " / " + r[1].error + ")");
    for (unsigned k = 0; k < 2U; ++k)
        for (std::uint32_t l = 0; l < map.layers(); ++l) {
            bool same = true;
            for (std::size_t i = 0; i < r[k].state[l].size(); ++i) same = same && r[k].state[l][i] == truth(l, i);
            expect(same, tag + ": rank " + std::to_string(k) + " layer " + std::to_string(l) + " holds the owner's bytes");
        }
    expect(r[0].stats.sent == r[1].stats.received && r[1].stats.sent == r[0].stats.received, tag + ": byte counts agree");
    const auto p0 = strix::pair::relayout::plan(map, 0U, [&](std::uint32_t l) { return sizes(0U, l); });
    for (const auto l : p0.send) expect(map.owns(0U, l), tag + ": rank 0 sends only its layers");
    for (const auto l : p0.receive) expect(map.owns(1U, l), tag + ": rank 0 receives only rank 1's layers");
    expect(p0.send.size() + p0.receive.size() + 8U == map.layers(), tag + ": stateless layers are skipped");
}

void test_identity_refused() {
    const auto map = strix::pair::StageMap::parse("0,7,14,21,28,35,42", 42U);
    Rank r[2];
    run(map, 1U, 2U, [](unsigned, std::uint32_t l) -> std::uint64_t { return 64U + l; }, r);
    expect(!r[0].error.empty() && !r[1].error.empty(), "identity mismatch: both ranks throw");
    expect(r[0].stats.received == 0U && r[1].stats.received == 0U, "identity mismatch: no payload moved");
    bool stale = true;
    for (std::uint32_t l = 0; l < map.layers(); ++l)
        if (!map.owns(0U, l)) stale = stale && r[0].state[l][0] == std::byte{0xEE};
    expect(stale, "identity mismatch: rank 0's non-owned layers untouched");
}

void test_bytes_refused() {
    const auto map = strix::pair::StageMap::parse("0,21,42", 42U);
    Rank r[2];
    // rank 1 counts one more position in layer 30 (another prompt length / cache layout): refused before the payload
    run(map, 5U, 5U, [](unsigned k, std::uint32_t l) -> std::uint64_t { return 256U + (k == 1U && l == 30U ? 8U : 0U); }, r);
    expect(!r[0].error.empty() && !r[1].error.empty(), "byte mismatch: both ranks throw");
    expect(r[0].stats.received == 0U && r[1].stats.received == 0U, "byte mismatch: no payload moved");
}

// Ordered in-memory directed ring link for arbitrary world >= 2:
// q[r] carries bytes from rank r to (r + 1) % world; rank r receives from q[(r + world - 1) % world].
struct RingWire {
    unsigned world = 2U;
    std::mutex m;
    std::condition_variable cv;
    std::vector<std::deque<std::byte>> q;
    bool aborted = false;
    explicit RingWire(unsigned w) : world(w), q(w) {}
    strix::pair::relayout::Link link(unsigned rank) {
        strix::pair::relayout::Link l;
        l.send = [this, rank](std::span<const std::byte> b) {
            std::lock_guard<std::mutex> g(m);
            if (aborted) throw std::runtime_error("ring wire aborted");
            q[rank].insert(q[rank].end(), b.begin(), b.end());
            cv.notify_all();
        };
        l.receive = [this, rank](std::span<std::byte> b) {
            std::unique_lock<std::mutex> g(m);
            auto& in = q[(rank + world - 1U) % world];
            for (auto& x : b) {
                cv.wait(g, [&] { return aborted || !in.empty(); });
                if (in.empty()) throw std::runtime_error("ring wire aborted");
                x = in.front();
                in.pop_front();
            }
        };
        l.abort = [this](const std::string&) {
            std::lock_guard<std::mutex> g(m);
            aborted = true;
            cv.notify_all();
        };
        return l;
    }
};

template <class Sizes>
void run_world(const strix::pair::StageMap& map, const std::vector<std::uint64_t>& ids, Sizes&& sizes,
               std::vector<Rank>& r) {
    const unsigned world = map.world;
    RingWire w(world);
    r.assign(world, {});
    for (unsigned k = 0; k < world; ++k) {
        r[k].state.assign(map.layers(), {});
        for (std::uint32_t l = 0; l < map.layers(); ++l) {
            r[k].state[l].assign(static_cast<std::size_t>(sizes(k, l)), std::byte{0xEE});
            if (map.owns(k, l))
                for (std::size_t i = 0; i < r[k].state[l].size(); ++i) r[k].state[l][i] = truth(l, i);
        }
    }
    std::vector<std::thread> th;
    th.reserve(world);
    for (unsigned k = 0; k < world; ++k)
        th.emplace_back([&, k] {
            try {
                const auto p = strix::pair::relayout::plan(map, k, [&](std::uint32_t l) { return sizes(k, l); });
                strix::pair::relayout::Io io;
                io.save = [&](std::uint32_t l, std::span<std::byte> out) {
                    if (out.size() != r[k].state[l].size()) throw std::runtime_error("save size");
                    std::memcpy(out.data(), r[k].state[l].data(), out.size());
                };
                io.load = [&](std::uint32_t l, std::span<const std::byte> in) {
                    if (in.size() != r[k].state[l].size()) throw std::runtime_error("load size");
                    std::memcpy(r[k].state[l].data(), in.data(), in.size());
                };
                r[k].stats = strix::pair::relayout::exchange(map, k, ids[k], p, w.link(k), io);
            } catch (const std::exception& e) {
                r[k].error = e.what();
                w.link(k).abort(e.what());
            }
        });
    for (auto& t : th) t.join();
}

void test_moves_every_layer_world(unsigned world, const char* text, std::uint32_t layers) {
    const auto map = strix::pair::StageMap::parse(text, layers, world);
    const auto sizes = [](unsigned, std::uint32_t l) -> std::uint64_t { return l % 5U == 3U ? 0U : 1000U + 37U * l; };
    std::vector<std::uint64_t> ids(world, 77ULL + world);
    std::vector<Rank> r;
    run_world(map, ids, sizes, r);
    const std::string tag = "W=" + std::to_string(world) + " map " + text;
    for (unsigned k = 0; k < world; ++k) {
        expect(r[k].error.empty(), tag + " rank " + std::to_string(k) + ": no error (" + r[k].error + ")");
        for (std::uint32_t l = 0; l < map.layers(); ++l) {
            bool same = true;
            for (std::size_t i = 0; i < r[k].state[l].size(); ++i) same = same && r[k].state[l][i] == truth(l, i);
            expect(same, tag + ": rank " + std::to_string(k) + " layer " + std::to_string(l) + " holds the owner's bytes");
        }
        const auto pk = strix::pair::relayout::plan(map, k, [&](std::uint32_t l) { return sizes(k, l); });
        expect(r[k].stats.received == pk.receive_bytes, tag + ": rank " + std::to_string(k) + " received == plan.receive_bytes");
        expect(r[k].stats.sent == r[(k + 1U) % world].stats.received,
               tag + ": edge " + std::to_string(k) + "->" + std::to_string((k + 1U) % world) + " sent == received");
        for (const auto l : pk.send) expect(map.owns(k, l), tag + ": rank " + std::to_string(k) + " sends only its layers");
        for (const auto l : pk.receive) expect(!map.owns(k, l), tag + ": rank " + std::to_string(k) + " receives only non-owned layers");
    }
}

void test_world_refusals(unsigned world) {
    const auto map = strix::pair::uniform_stage_map(24U, 2U, world);
    // Identity mismatch on last rank: all ranks throw before moving any payload
    {
        std::vector<std::uint64_t> ids(world, 11ULL);
        ids.back() = 22ULL;
        std::vector<Rank> r;
        run_world(map, ids, [](unsigned, std::uint32_t l) -> std::uint64_t { return 64U + l; }, r);
        for (unsigned k = 0; k < world; ++k) {
            expect(!r[k].error.empty(), "W=" + std::to_string(world) + " identity mismatch: rank " + std::to_string(k) + " throws");
            expect(r[k].stats.received == 0U, "W=" + std::to_string(world) + " identity mismatch: no payload moved");
            bool stale = true;
            for (std::uint32_t l = 0; l < map.layers(); ++l)
                if (!map.owns(k, l)) stale = stale && r[k].state[l][0] == std::byte{0xEE};
            expect(stale, "W=" + std::to_string(world) + " identity mismatch: non-owned layers untouched");
        }
    }
    // Byte count mismatch on rank 1: all ranks throw before moving any payload
    {
        std::vector<std::uint64_t> ids(world, 33ULL);
        std::vector<Rank> r;
        run_world(map, ids, [](unsigned k, std::uint32_t l) -> std::uint64_t { return 128U + (k == 1U && l == 17U ? 16U : 0U); }, r);
        for (unsigned k = 0; k < world; ++k) {
            expect(!r[k].error.empty(), "W=" + std::to_string(world) + " byte mismatch: rank " + std::to_string(k) + " throws");
            expect(r[k].stats.received == 0U, "W=" + std::to_string(world) + " byte mismatch: no payload moved");
        }
    }
    // Invalid rank refused by plan()
    bool threw = false;
    try {
        (void)strix::pair::relayout::plan(map, world, [](std::uint32_t) -> std::uint64_t { return 64U; });
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "W=" + std::to_string(world) + " plan refuses rank >= world");
}

}  // namespace

int main() {
    test_moves_every_layer("0,7,14,21,28,35,42");
    test_moves_every_layer("0,21,42");
    test_identity_refused();
    test_bytes_refused();
    // Generalized StageMap relayout for world = 2, 3, 4 (v = 1 and v = 2 interleaved stages)
    test_moves_every_layer_world(2U, "0,21,42", 42U);
    test_moves_every_layer_world(3U, "0,14,28,42", 42U);
    test_moves_every_layer_world(3U, "0,7,14,21,28,35,42", 42U);
    test_moves_every_layer_world(4U, "0,10,20,30,40", 40U);
    test_moves_every_layer_world(4U, "0,5,10,15,20,25,30,35,40", 40U);
    // map_digest distinguishes same cuts with different world (6 stages: W=2 v=3 vs W=3 v=2)
    expect(strix::pair::relayout::map_digest(strix::pair::StageMap::parse("0,7,14,21,28,35,42", 42U, 2U)) !=
               strix::pair::relayout::map_digest(strix::pair::StageMap::parse("0,7,14,21,28,35,42", 42U, 3U)),
           "map_digest distinguishes world on identical cuts");
    test_world_refusals(3U);
    test_world_refusals(4U);
    using strix::pair::relayout::stage_prime_wins;
    expect(!stage_prime_wins(1U, 2048U) && stage_prime_wins(2U, 2048U) && stage_prime_wins(4U, 1024U), "route rule: two full windows");
    expect(stage_prime_wins(8U, 256U) && !stage_prime_wins(6U, 16U) && !stage_prime_wins(9U, 248U),
           "route rule: measured from 256-row windows on, smaller windows stay one-node");
    if (failures != 0) {
        std::fprintf(stderr, "pair relayout tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("pair relayout tests: PASS\n");
    return 0;
}
