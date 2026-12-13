// Host tests of the GPU-direct part geometry (include/strix/dist/gpu_direct_parts.hpp): the rule
// GpuDirectExchange::geometry() applies to every exchange, evaluated without a device or a queue. Both ranks cut a
// message with this function from the same agreed inputs, so every property here holds on both ends of the cables.
#include "strix/dist/gpu_direct_parts.hpp"

#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace {
using strix::dist::GpuDirectGeometry;
using strix::dist::gpu_direct_geometry;
using strix::dist::gpu_direct_weighted_parts;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}
constexpr std::size_t header = strix::dist::gpu_direct_wire_header_bytes;
std::size_t wire_of(std::size_t bytes) { return (bytes + 3U) / 4U * 4U + header; }

// What every geometry must satisfy whatever the cut: the wire parts tile [0, wire) in order at 64-byte boundaries,
// each fits a slot, the last one holds the header and at least one payload word, and the payload parts are the wire
// parts with the header and the padding taken off the last.
void check_invariants(const GpuDirectGeometry& g, std::size_t bytes, std::size_t capacity, const std::string& label) {
    const std::size_t wire = wire_of(bytes), padded = wire - header;
    expect(g.bytes == bytes && g.used >= 1U && g.used <= strix::dist::gpu_direct_max_links, label + ": ring count");
    std::size_t at = 0, payload = 0;
    bool ok = true;
    for (std::size_t j = 0; j < g.used; ++j) {
        ok = ok && g.wire[j].first == at && g.wire[j].second > 0U && g.wire[j].second <= capacity && g.wire[j].first % 64U == 0U;
        ok = ok && g.parts[j].first == g.wire[j].first;
        if (j + 1U < g.used) ok = ok && g.wire[j].second % 64U == 0U && g.parts[j].second == g.wire[j].second;
        at += g.wire[j].second;
        payload += g.parts[j].second;
    }
    expect(ok && at == wire, label + ": the wire parts tile the message at 64-byte boundaries and fit their slots");
    expect(g.wire[g.used - 1U].second >= header + 4U || padded == 0U, label + ": the last part holds the header and a payload word");
    expect(payload == bytes, label + ": the payload parts sum to the message (" + std::to_string(payload) + " of " + std::to_string(bytes) + ")");
}

void test_equal_parts_are_the_incumbent() {
    // Without the opt-in, weights never change the cut: the same parts as with no weights at all.
    const std::vector<std::uint32_t> none{0U, 0U, 0U, 0U}, mixed{40000U, 20000U, 40000U, 20000U};
    for (const std::size_t bytes : {std::size_t{1}, std::size_t{4093}, std::size_t{65536}, std::size_t{1048577}, (std::size_t{6} << 20U) + 3U}) {
        const auto a = gpu_direct_geometry(bytes, 0U, none, std::size_t{2} << 20U, 4096U, false);
        const auto b = gpu_direct_geometry(bytes, 0U, mixed, std::size_t{2} << 20U, 4096U, false);
        const auto c = gpu_direct_geometry(bytes, 0U, none, std::size_t{2} << 20U, 4096U, true);  // opt-in, rates unknown
        expect(a.same(b) && a.same(c) && !a.weighted && !b.weighted && !c.weighted, "equal parts without the opt-in or without rates, " + std::to_string(bytes) + " B");
        check_invariants(a, bytes, std::size_t{2} << 20U, "equal " + std::to_string(bytes));
        // The equal rule itself: every part but the last is ceil(wire / used) rounded up to 64.
        const std::size_t wire = wire_of(bytes);
        for (std::size_t j = 0; j + 1U < a.used; ++j)
            expect(a.wire[j].second == (((wire + a.used - 1U) / a.used + 63U) & ~std::size_t{63}), "equal stride, part " + std::to_string(j));
    }
}

void test_gen3_gen2() {
    // Two cables at 40 and 20 Gb/s, one ring each: the faster cable carries two thirds.
    const std::vector<std::uint32_t> two{40000U, 20000U};
    const std::size_t capacity = std::size_t{4} << 20U;
    for (const std::size_t bytes : {std::size_t{3} << 20U, (std::size_t{3} << 20U) + 1U, (std::size_t{3} << 20U) + 2U, (std::size_t{3} << 20U) + 3U,
                                    std::size_t{1048577}, std::size_t{999999}, std::size_t{65537}, std::size_t{12345}}) {
        const auto g = gpu_direct_geometry(bytes, 0U, two, capacity, 4096U, true);
        const std::string label = "40/20 " + std::to_string(bytes) + " B";
        check_invariants(g, bytes, capacity, label);
        const std::size_t wire = wire_of(bytes);
        expect(g.used == 2U && g.weighted, label + ": two rings, weighted");
        expect(g.wire[0].second == ((wire * 2U / 3U) & ~std::size_t{63}), label + ": the fast cable's part is floor64(2/3 wire), got " + std::to_string(g.wire[0].second));
        expect(g.wire[0].second > g.wire[1].second, label + ": the faster cable carries the larger part");
    }
    // Asymmetric the other way round (the slow cable first in the agreed order) and four rings on two cables.
    const std::vector<std::uint32_t> reversed{20000U, 40000U}, four{40000U, 20000U, 40000U, 20000U};
    {
        const std::size_t bytes = (std::size_t{5} << 20U) + 7U, wire = wire_of(bytes);
        const auto g = gpu_direct_geometry(bytes, 0U, reversed, capacity, 4096U, true);
        check_invariants(g, bytes, capacity, "20/40");
        expect(g.weighted && g.wire[0].second == ((wire / 3U) & ~std::size_t{63}) && g.wire[1].second > g.wire[0].second, "20/40: one third first");
        const auto h = gpu_direct_geometry(bytes, 0U, four, capacity, 4096U, true);
        check_invariants(h, bytes, capacity, "40/20/40/20");
        expect(h.used == 4U && h.weighted, "40/20/40/20: four rings, weighted");
        expect(h.wire[0].second == ((wire / 3U) & ~std::size_t{63}) && h.wire[1].first == h.wire[0].second, "40/20/40/20: ring 0 takes one third");
        expect(h.wire[1].first + h.wire[1].second == ((wire / 2U) & ~std::size_t{63}), "40/20/40/20: the first cable pair ends at half");
        expect(h.wire[0].second > h.wire[1].second && h.wire[2].second > h.wire[1].second, "40/20/40/20: Gen3 rings carry more than Gen2 rings");
    }
    // A requested ring count (the router's): the first `rings` links of the agreed order, weighted among themselves.
    {
        const std::size_t bytes = std::size_t{2} << 20U, wire = wire_of(bytes);
        const auto g = gpu_direct_geometry(bytes, 2U, four, capacity, 4096U, true);
        check_invariants(g, bytes, capacity, "40/20/40/20 on two rings");
        expect(g.used == 2U && g.weighted && g.wire[0].second == ((wire * 2U / 3U) & ~std::size_t{63}), "two requested rings use the first two weights");
        const auto one = gpu_direct_geometry(bytes, 1U, four, capacity, 4096U, true);
        expect(one.used == 1U && !one.weighted && one.wire[0].second == wire, "one requested ring: the whole message");
    }
}

void test_one_cable_fallback() {
    const std::size_t capacity = std::size_t{4} << 20U;
    // One link: nothing to weigh.
    const std::vector<std::uint32_t> single{40000U};
    for (const std::size_t bytes : {std::size_t{1}, std::size_t{4097}, std::size_t{1048579}}) {
        const auto g = gpu_direct_geometry(bytes, 0U, single, capacity, 4096U, true);
        check_invariants(g, bytes, capacity, "one link " + std::to_string(bytes));
        expect(g.used == 1U && !g.weighted && g.wire[0] == std::pair<std::size_t, std::size_t>(0U, wire_of(bytes)), "one link carries the whole message");
    }
    // Two rings of one cable (equal rates): equal parts, exactly the cut without weights.
    const std::vector<std::uint32_t> same{40000U, 40000U}, none{0U, 0U};
    for (const std::size_t bytes : {std::size_t{65536}, std::size_t{1048579}, (std::size_t{7} << 20U) + 1U}) {
        const auto g = gpu_direct_geometry(bytes, 0U, same, capacity, 4096U, true);
        expect(!g.weighted && g.same(gpu_direct_geometry(bytes, 0U, none, capacity, 4096U, false)), "one cable, two rings: equal parts, " + std::to_string(bytes));
    }
    // A message too small for two rings uses one, whatever the weights.
    const std::vector<std::uint32_t> two{40000U, 20000U};
    const auto small = gpu_direct_geometry(5000U, 0U, two, capacity, 4096U, true);
    expect(small.used == 1U && !small.weighted, "a message below 2 x min_part stays on the first ring");
    // A rate unknown on one cable: equal parts.
    const std::vector<std::uint32_t> unknown{40000U, 0U};
    const auto u = gpu_direct_geometry(std::size_t{1} << 20U, 0U, unknown, capacity, 4096U, true);
    expect(u.used == 2U && !u.weighted && u.same(gpu_direct_geometry(std::size_t{1} << 20U, 0U, none, capacity, 4096U, false)), "an unknown rate keeps equal parts");
}

void test_fallbacks() {
    const std::vector<std::uint32_t> two{40000U, 20000U};
    // Slot overflow: the fast part of a nearly full message would exceed its slot; the equal parts fit and are kept.
    {
        const std::size_t capacity = std::size_t{1} << 20U, bytes = (std::size_t{2} << 20U) - 4096U;
        const auto g = gpu_direct_geometry(bytes, 0U, two, capacity, 4096U, true);
        check_invariants(g, bytes, capacity, "slot overflow");
        expect(g.used == 2U && !g.weighted, "a weighted part larger than a slot keeps the equal parts");
        expect(!gpu_direct_weighted_parts(wire_of(bytes), two, capacity, 0U).has_value(), "weighted_parts refuses a part above the slot");
    }
    // min_part: a steep ratio would leave the slow ring under min_part although the equal parts are above it.
    {
        const std::vector<std::uint32_t> steep{40000U, 1000U};
        const std::size_t capacity = std::size_t{4} << 20U, bytes = 20000U;
        const auto g = gpu_direct_geometry(bytes, 0U, steep, capacity, 4096U, true);
        check_invariants(g, bytes, capacity, "min_part");
        expect(g.used == 2U && !g.weighted, "a weighted part under min_part keeps the equal parts");
        // The same ratio on a message whose slow part clears min_part is cut by weight.
        const auto big = gpu_direct_geometry(std::size_t{1} << 20U, 0U, steep, capacity, 4096U, true);
        check_invariants(big, std::size_t{1} << 20U, capacity, "min_part (large)");
        expect(big.weighted && big.wire[1].second >= 4096U, "a slow part above min_part is admitted");
    }
    // A last part too short for the header and one payload word: refused.
    {
        const std::vector<std::uint32_t> steep{1000000U, 1U};
        expect(!gpu_direct_weighted_parts(8192U, steep, std::size_t{1} << 20U, 0U).has_value(), "weighted_parts refuses a last part without room for the header");
        const auto g = gpu_direct_geometry(8192U - 64U, 2U, steep, std::size_t{1} << 20U, 4096U, true);
        check_invariants(g, 8192U - 64U, std::size_t{1} << 20U, "short last part");
        expect(!g.weighted, "a short last part keeps the equal parts");
    }
    // An empty part (64-byte floor of a tiny share): refused.
    {
        const std::vector<std::uint32_t> tiny{1U, 100000U};
        expect(!gpu_direct_weighted_parts(4096U, tiny, std::size_t{1} << 20U, 0U).has_value(), "weighted_parts refuses an empty part");
    }
    // Weights that are not link rates (above 2^31 in total) do not overflow: the cut is still two thirds.
    {
        const std::vector<std::uint32_t> huge{4000000000U, 2000000000U};
        const std::size_t wire = std::size_t{3} << 20U;
        const auto cut = gpu_direct_weighted_parts(wire, huge, std::size_t{4} << 20U, 0U);
        expect(cut.has_value() && (*cut)[0].second == ((wire * 2U / 3U) & ~std::size_t{63}) && (*cut)[0].second + (*cut)[1].second == wire, "large weights keep their ratio");
    }
    // Bad arguments are refused by name instead of dividing by zero.
    bool threw = false;
    try { (void)gpu_direct_geometry(4096U, 0U, two, 0U, 4096U, true); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "a zero slot size is refused");
}

void test_odd_sizes_sweep() {
    // Every byte count around word, 64-byte and slot edges, on mixed-rate layouts: invariants hold, and the weighted
    // cut (when admitted) is within one 64-byte step per boundary of the exact proportion.
    const std::size_t capacity = std::size_t{256} << 10U;
    const std::vector<std::vector<std::uint32_t>> layouts{{40000U, 20000U}, {20000U, 40000U}, {40000U, 20000U, 40000U, 20000U}, {40000U, 40000U, 20000U},
                                                           {10000U, 20000U, 40000U}};
    std::size_t weighted = 0, total = 0;
    for (const auto& weights : layouts) {
        std::vector<std::size_t> sizes;
        for (std::size_t b = 1; b <= 300U; ++b) sizes.push_back(b);
        for (const std::size_t base : {std::size_t{4096}, std::size_t{8192}, std::size_t{65536}, capacity, 2U * capacity, capacity * weights.size() - 4096U})
            for (std::size_t d = 0; d <= 130U; ++d) {
                if (base + d - 65U >= 1U) sizes.push_back(base + d - 65U);
            }
        for (const auto bytes : sizes) {
            if (wire_of(bytes) > capacity * weights.size()) continue;  // does not fit the slot set at all
            for (const unsigned rings : {0U, static_cast<unsigned>(weights.size())}) {
                const auto g = gpu_direct_geometry(bytes, rings, weights, capacity, 4096U, true);
                const std::string label = std::to_string(weights.size()) + " links, " + std::to_string(bytes) + " B, rings " + std::to_string(rings);
                check_invariants(g, bytes, capacity, label);
                ++total;
                if (!g.weighted) continue;
                ++weighted;
                std::uint64_t used_sum = 0, through = 0;
                for (std::size_t j = 0; j < g.used; ++j) used_sum += weights[j];
                bool near = true;
                for (std::size_t j = 0; j + 1U < g.used; ++j) {
                    through += weights[j];
                    const std::uint64_t exact = static_cast<std::uint64_t>(wire_of(bytes)) * through / used_sum;
                    const std::uint64_t end = g.wire[j].first + g.wire[j].second;
                    near = near && end <= exact && exact - end < 64U;
                }
                expect(near, label + ": weighted boundaries are the 64-byte floor of the exact proportion");
                // Both ranks: the same inputs give the same cut (the function is pure).
                expect(g.same(gpu_direct_geometry(bytes, rings, weights, capacity, 4096U, true)), label + ": deterministic");
            }
        }
    }
    expect(weighted > 1000U && total > weighted, "the sweep exercised weighted and equal cuts (" + std::to_string(weighted) + " of " + std::to_string(total) + ")");
    std::printf("  odd-size sweep: %zu geometries, %zu weighted\n", total, weighted);
}
}  // namespace

int main() {
    {
        constexpr std::array<std::uint32_t, 4> rates{40000, 40000, 40000, 40000}, cables{1, 2, 1, 2}, unknown{};
        constexpr std::size_t bytes = 65536 - 64;
        const auto two = gpu_direct_geometry(bytes, 2, rates, 65536, 4096, true, cables);
        const auto three = gpu_direct_geometry(bytes, 3, rates, 65536, 4096, true, cables);
        const auto four = gpu_direct_geometry(bytes, 4, rates, 65536, 4096, true, cables);
        expect(!two.weighted && two.wire[0].second == 32768, "each active cable gets half on two rings");
        expect(three.weighted && three.wire[0].second == 16384 && three.wire[1].second == 32768 &&
               three.wire[2].second == 16384, "only the two sharing rings divide their cable's half");
        expect(!four.weighted && four.wire[3].second == 16384, "two active pairs get equal parts");
        expect(three.same(gpu_direct_geometry(bytes, 3, unknown, 65536, 4096, true, cables)), "no rate data, equal cable shares");
        expect(!gpu_direct_geometry(bytes, 3, rates, 65536, 4096, false, cables).weighted, "equal-ring override");
        constexpr std::array<std::uint32_t, 3> mixed{40000, 20000, 40000}, sharing{4, 9, 4};
        expect(!gpu_direct_geometry(bytes, 3, mixed, 65536, 4096, true, sharing).weighted,
               "two streams on a double-rate cable and one on a single-rate cable");
    }
    test_equal_parts_are_the_incumbent();
    test_gen3_gen2();
    test_one_cable_fallback();
    test_fallbacks();
    test_odd_sizes_sweep();
    if (failures) {
        std::fprintf(stderr, "dist gpu-direct parts: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("dist gpu-direct parts tests: PASS\n");
    return 0;
}
