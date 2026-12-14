// Host tests of the fused GPU-direct replay pair (include/strix/dist/gpu_direct_pair_plan.hpp).
//
// The plan: the workgroup count is the incumbent replay rule, and the fused form is admitted only without work between
// the two directions, with disjoint source and destination and a co-resident grid. The exchange: a host model of the
// replay scatter and gather (the grid-stride of 16-byte groups per workgroup and part, the in-band checksum of
// gpu_direct_mix), run once as two launches and once fused with workgroups in arbitrary orders. The received message,
// the TX slots and the checksums are bit-identical; the launch count per exchange drops from two to one.
#include "strix/dist/gpu_direct_pair_plan.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using strix::dist::GpuDirectPairPlan;
using strix::dist::gpu_direct_copy_max_blocks;
using strix::dist::gpu_direct_copy_threads;
using strix::dist::gpu_direct_mix;
using strix::dist::gpu_direct_pair_plan;
using strix::dist::gpu_direct_ranges_overlap;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The incumbent enqueue_direct_pair rule: one workgroup per 16 * 256 bytes of the largest part, 1..256.
std::size_t incumbent_blocks(std::size_t largest) {
    return std::clamp<std::size_t>((largest + 16U * gpu_direct_copy_threads - 1U) / (16U * gpu_direct_copy_threads), 1U,
                                   gpu_direct_copy_max_blocks);
}

void test_plan_rule() {
    for (const std::size_t largest : {std::size_t{16}, std::size_t{4096}, std::size_t{4112}, std::size_t{24576},
                                      std::size_t{98304}, std::size_t{1} << 20U, std::size_t{8} << 20U}) {
        for (const unsigned parts : {1U, 2U, 4U, 8U}) {
            const auto label = std::to_string(largest) + " B x " + std::to_string(parts);
            const auto incumbent = gpu_direct_pair_plan(largest, parts, false, false, 0U);
            expect(incumbent.blocks == incumbent_blocks(largest) && incumbent.launches == 2U,
                   label + ": lever off keeps the incumbent grid and two launches");
            const auto fits = incumbent.workgroups(parts) <= 40U;
            const auto on = gpu_direct_pair_plan(largest, parts, false, false, 40U);
            expect(on.blocks == incumbent.blocks, label + ": fusion never changes the grid");
            expect(on.fused() == fits, label + ": fused exactly when the grid is co-resident");
            expect(!gpu_direct_pair_plan(largest, parts, true, false, 40U).fused(), label + ": independent work keeps two launches");
            expect(!gpu_direct_pair_plan(largest, parts, false, true, 40U).fused(), label + ": overlapping buffers keep two launches");
        }
    }
    expect(!gpu_direct_pair_plan(4096U, 0U, false, false, 40U).fused(), "no parts: not fused");
    alignas(16) std::array<unsigned char, 256> buffer{};
    expect(gpu_direct_ranges_overlap(buffer.data(), buffer.data() + 64, 128U), "overlap detected");
    expect(!gpu_direct_ranges_overlap(buffer.data(), buffer.data() + 128, 128U), "adjacent ranges are disjoint");
    expect(!gpu_direct_ranges_overlap(buffer.data(), buffer.data(), 0U), "empty ranges are disjoint");
    static_assert(gpu_direct_pair_plan(98304U / 4U, 4U, false, false, 40U).fused(), "Qwen4 R8 join (96 KB, 4 rings) fuses on 40 CUs");
}

struct Parts {
    unsigned count = 0;
    std::array<std::size_t, 8> offset{}, bytes{};
};
Parts cut(std::size_t bytes, unsigned rings) {
    Parts p;
    p.count = rings;
    const std::size_t stride = ((bytes + rings - 1U) / rings + 63U) / 64U * 64U;
    std::size_t at = 0;
    for (unsigned j = 0; j < rings && at < bytes; ++j) {
        p.offset[j] = at;
        p.bytes[j] = std::min(stride, bytes - at);
        at += p.bytes[j];
        p.count = j + 1U;
    }
    return p;
}

// One workgroup's share of one direction, as exchange_body<Scatter, true, true, true>: groups g = x * 256 + t,
// stepping by the grid, copied and mixed at word index offset / 4 + 4g.
unsigned long long run_block(const Parts& parts, unsigned blocks, unsigned x, unsigned j, bool scatter,
                             std::vector<std::uint32_t>& message, std::vector<std::vector<std::uint32_t>>& slots) {
    unsigned long long sum = 0;
    if (j >= parts.count) return 0;
    const std::size_t first = parts.offset[j] / 4U, groups = parts.bytes[j] / 16U;
    for (unsigned t = 0; t < gpu_direct_copy_threads; ++t)
        for (std::size_t g = std::size_t{x} * gpu_direct_copy_threads + t; g < groups; g += std::size_t{blocks} * gpu_direct_copy_threads)
            for (unsigned k = 0; k < 4U; ++k) {
                auto& from = scatter ? message[first + 4U * g + k] : slots[j][4U * g + k];
                auto& to = scatter ? slots[j][4U * g + k] : message[first + 4U * g + k];
                to = from;
                sum += gpu_direct_mix(to, first + 4U * g + k);
            }
    return sum;
}

struct Result {
    std::vector<std::uint32_t> received;
    std::vector<std::vector<std::uint32_t>> tx;
    unsigned long long sent_sum = 0, received_sum = 0;
    unsigned launches = 0;
    bool operator==(const Result& o) const {
        return received == o.received && tx == o.tx && sent_sum == o.sent_sum && received_sum == o.received_sum;
    }
};

// `peer` is what the other rank's DMA has placed in this rank's RX slots by the time the flag is raised. In the fused
// form a workgroup's gather may run before another workgroup's scatter (the RX flag does not wait for this rank's TX).
Result exchange(const std::vector<std::uint32_t>& source, const std::vector<std::uint32_t>& peer, unsigned rings,
                bool fused, std::uint32_t seed) {
    const std::size_t bytes = source.size() * 4U;
    const auto parts = cut(bytes, rings);
    std::size_t largest = 0;
    for (unsigned j = 0; j < parts.count; ++j) largest = std::max(largest, parts.bytes[j]);
    const auto plan = gpu_direct_pair_plan(largest, parts.count, false, false, fused ? 1024U : 0U);
    Result r;
    r.launches = plan.launches;
    std::vector<std::uint32_t> message = source;
    r.received.assign(source.size(), 0xDEADBEEFU);
    r.tx.assign(parts.count, std::vector<std::uint32_t>(64U * 1024U, 0U));
    std::vector<std::vector<std::uint32_t>> rx(parts.count, std::vector<std::uint32_t>(64U * 1024U, 0U));
    for (unsigned j = 0; j < parts.count; ++j)
        std::copy_n(peer.begin() + static_cast<std::ptrdiff_t>(parts.offset[j] / 4U), parts.bytes[j] / 4U, rx[j].begin());
    struct Step { unsigned x, j; bool scatter; };
    std::vector<Step> steps;
    for (const bool scatter : {true, false})
        for (unsigned j = 0; j < parts.count; ++j)
            for (unsigned x = 0; x < plan.blocks; ++x) steps.push_back({x, j, scatter});
    if (plan.fused()) {
        // Any order in which each workgroup scatters before it gathers.
        std::mt19937 rng(seed);
        std::shuffle(steps.begin(), steps.end(), rng);
        std::vector<char> scattered(std::size_t{plan.blocks} * parts.count, 0);
        std::vector<Step> ordered;
        std::vector<Step> waiting;
        for (const auto& s : steps) {
            const auto id = std::size_t{s.j} * plan.blocks + s.x;
            if (s.scatter) {
                ordered.push_back(s);
                scattered[id] = 1;
                for (auto it = waiting.begin(); it != waiting.end();)
                    if (it->j == s.j && it->x == s.x) { ordered.push_back(*it); it = waiting.erase(it); } else ++it;
            } else if (scattered[id]) ordered.push_back(s);
            else waiting.push_back(s);
        }
        steps = ordered;
    }
    for (const auto& s : steps) {
        if (s.scatter) r.sent_sum += run_block(parts, plan.blocks, s.x, s.j, true, message, r.tx);
        else r.received_sum += run_block(parts, plan.blocks, s.x, s.j, false, r.received, rx);
    }
    return r;
}

std::vector<std::uint32_t> pattern(std::size_t words, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::uint32_t> v(words);
    for (auto& w : v) w = static_cast<std::uint32_t>(rng());
    return v;
}

unsigned long long reference_sum(const std::vector<std::uint32_t>& m) {
    unsigned long long sum = 0;
    for (std::size_t i = 0; i < m.size(); ++i) sum += gpu_direct_mix(m[i], i);
    return sum;
}

void test_bit_identity() {
    // Qwen4 lockstep R4/R8 joins and expert wires: 20-96 KB, 64-byte multiples, 1-4 rings.
    for (const std::size_t bytes : {std::size_t{20480}, std::size_t{32768}, std::size_t{65536}, std::size_t{98304}, std::size_t{196608}}) {
        for (const unsigned rings : {1U, 2U, 4U}) {
            const auto label = std::to_string(bytes) + " B / " + std::to_string(rings) + " rings";
            const auto local = pattern(bytes / 4U, static_cast<std::uint32_t>(bytes + rings));
            const auto peer = pattern(bytes / 4U, static_cast<std::uint32_t>(bytes * 3U + rings));
            const auto split = exchange(local, peer, rings, false, 0U);
            expect(split.launches == 2U && split.received == peer, label + ": two-launch form delivers the peer's message");
            expect(split.sent_sum == reference_sum(local) && split.received_sum == reference_sum(peer),
                   label + ": checksums match the whole-message mix");
            for (std::uint32_t seed = 1; seed <= 8U; ++seed) {
                const auto fused = exchange(local, peer, rings, true, seed);
                expect(fused.launches == 1U, label + ": one launch per exchange");
                expect(fused == split, label + ": fused order " + std::to_string(seed) + " is bit-identical (message, TX slots, checksums)");
            }
        }
    }
}

void test_window_launch_count() {
    // One Qwen4 R8 verify window with --lockstep-output-columns: 40 head joins + 40 output joins (no independent
    // work), 40 MoE exchanges overlapping the shared expert, 1 head exchange; 4 rings, 40 compute units.
    struct Exchange { std::size_t bytes; bool independent; unsigned count; };
    const Exchange window[] = {{65536U, false, 40U}, {32768U, false, 40U}, {98304U, true, 40U}, {20480U, false, 1U}};
    unsigned incumbent = 0, fused = 0;
    for (const auto& e : window) {
        const auto parts = cut(e.bytes, 4U);
        incumbent += e.count * gpu_direct_pair_plan(parts.bytes[0], parts.count, e.independent, false, 0U).launches;
        fused += e.count * gpu_direct_pair_plan(parts.bytes[0], parts.count, e.independent, false, 40U).launches;
    }
    expect(incumbent == 242U && fused == 161U, "window: 242 -> 161 exchange launches (" + std::to_string(incumbent) + " -> " + std::to_string(fused) + ")");
}
}  // namespace

int main() {
    test_plan_rule();
    test_bit_identity();
    test_window_launch_count();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("dist gpu-direct pair plan tests: OK");
    return 0;
}
