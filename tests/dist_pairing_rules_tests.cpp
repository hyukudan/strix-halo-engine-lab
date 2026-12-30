// Host tests of the pure pairing and route-calibration rules (src/dist_pairing_rules.hpp): the cable order of the
// striping plan, the cable-rate ceiling of calibrated weights, the declared load of STRIX_DIST_ROUTE=auto_loaded and
// the route-table message. No stream and no device are needed.
#include "dist_pairing_rules.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
namespace rules = strix::dist::rules;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}
template <class F> bool refuses(F&& call, const char* text) {
    try {
        call();
    } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find(text) != std::string::npos;
    }
    return false;
}

void test_cable_order() {
    using Order = std::vector<std::size_t>;
    // Two cables, 20 then 40 Gb/s, two streams each (rank 0's index order): the 40 Gb/s cable's streams come first.
    const std::vector<std::string> cable{"slow", "slow", "fast", "fast"};
    expect(rules::fastest_cable_first(cable, std::vector<double>{20.0, 20.0, 40.0, 40.0}) == Order({2U, 3U, 0U, 1U}), "40/20: the faster cable first, streams in order");
    // Already fastest first: unchanged.
    expect(rules::fastest_cable_first(cable, std::vector<double>{40.0, 40.0, 20.0, 20.0}) == Order({0U, 1U, 2U, 3U}), "20/40 reversed input: unchanged");
    // Equal rates keep the index order.
    expect(rules::fastest_cable_first(cable, std::vector<double>{40.0, 40.0, 40.0, 40.0}) == Order({0U, 1U, 2U, 3U}), "equal rates keep the index order");
    // An unknown rate (0) sorts last and keeps its order among unknowns.
    const std::vector<std::string> three{"a", "b", "c"};
    expect(rules::fastest_cable_first(three, std::vector<double>{0.0, 20.0, 0.0}) == Order({1U, 0U, 2U}), "an unknown rate goes behind a known one");
    expect(rules::fastest_cable_first(three, std::vector<double>{0.0, 0.0, 0.0}) == Order({0U, 1U, 2U}), "all unknown: unchanged");
    // A single cable: unchanged; interleaved streams of two cables stay grouped by their cable's best rate.
    expect(rules::fastest_cable_first(std::vector<std::string>{"x", "x"}, std::vector<double>{40.0, 40.0}) == Order({0U, 1U}), "one cable: unchanged");
    const std::vector<std::string> mixed{"slow", "fast", "slow", "fast"};
    expect(rules::fastest_cable_first(mixed, std::vector<double>{20.0, 40.0, 20.0, 40.0}) == Order({1U, 3U, 0U, 2U}), "interleaved streams: fast cable's streams first");
    // A cable's rate is the highest its streams report (one stream without a reading).
    expect(rules::fastest_cable_first(mixed, std::vector<double>{20.0, 0.0, 20.0, 40.0}) == Order({1U, 3U, 0U, 2U}), "a cable's rate is its best stream's");
    expect(rules::fastest_cable_first({}, {}).empty(), "no streams: empty");
    expect(refuses([] { (void)rules::fastest_cable_first(std::vector<std::string>{"a"}, std::vector<double>{}); }, "one rate per stream"), "mismatched sizes are refused");
}

void test_cable_ceiling() {
    const std::vector<std::string> cable{"g3", "g2", "g3", "g2"};  // striping order: one stream of each cable in turn
    const std::vector<double> gbps{40.0, 20.0, 40.0, 20.0};
    // Off (0): weights untouched whatever they are.
    {
        std::vector<std::uint32_t> w{30000U, 15000U, 30000U, 15000U};
        const auto before = w;
        rules::apply_cable_ceiling(w, cable, gbps, 0U);
        expect(w == before, "ceiling 0: off");
    }
    // 40/20 with both cables measured above 930 per mille of their rate: each is scaled to its ceiling, ratio 2:1.
    {
        std::vector<std::uint32_t> w{20000U, 11000U, 20000U, 11000U};  // 40000 on g3 (cap 37200), 22000 on g2 (cap 18600)
        rules::apply_cable_ceiling(w, cable, gbps, 930U);
        expect(w[0] == 18600U && w[2] == 18600U && w[1] == 9300U && w[3] == 9300U, "40/20 above the ceiling: scaled to 37200 / 18600");
    }
    // Only the cable above its ceiling changes; shares inside the cable keep their proportion.
    {
        std::vector<std::uint32_t> w{30000U, 6000U, 10000U, 9000U};  // g3: 40000 > 37200; g2: 15000 <= 18600
        rules::apply_cable_ceiling(w, cable, gbps, 930U);
        expect(w[1] == 6000U && w[3] == 9000U, "a cable under its ceiling keeps its weights");
        expect(w[0] == 27900U && w[2] == 9300U, "a cable above its ceiling is scaled in proportion (27900 / 9300)");
    }
    // Exactly at the ceiling: untouched.
    {
        std::vector<std::uint32_t> w{18600U, 9300U, 18600U, 9300U};
        const auto before = w;
        rules::apply_cable_ceiling(w, cable, gbps, 930U);
        expect(w == before, "at the ceiling: unchanged");
    }
    // Unknown link rate: what was measured stays.
    {
        std::vector<std::uint32_t> w{50000U, 50000U};
        rules::apply_cable_ceiling(w, std::vector<std::string>{"a", "b"}, std::vector<double>{0.0, 20.0}, 930U);
        expect(w[0] == 50000U && w[1] == 18600U, "an unknown rate is not capped; a known one is");
    }
    // A single cable, equal rates on two cables, and a weight that never drops to 0.
    {
        std::vector<std::uint32_t> one{25000U, 25000U};
        rules::apply_cable_ceiling(one, std::vector<std::string>{"x", "x"}, std::vector<double>{40.0, 40.0}, 930U);
        expect(one[0] == 18600U && one[1] == 18600U, "a single cable is capped as a whole");
        std::vector<std::uint32_t> equal{45000U, 45000U};
        rules::apply_cable_ceiling(equal, std::vector<std::string>{"a", "b"}, std::vector<double>{40.0, 40.0}, 930U);
        expect(equal[0] == 37200U && equal[1] == 37200U, "equal rates: equal ceilings");
        std::vector<std::uint32_t> skew{1U, 4000000U};
        rules::apply_cable_ceiling(skew, std::vector<std::string>{"x", "x"}, std::vector<double>{1.0, 1.0}, 500U);
        expect(skew[0] == 1U && skew[1] <= 500U, "a scaled weight stays at least 1");
    }
    // Another declared ceiling (per mille is the operator's, not a constant of the code).
    {
        std::vector<std::uint32_t> w{40000U};
        rules::apply_cable_ceiling(w, std::vector<std::string>{"x"}, std::vector<double>{40.0}, 800U);
        expect(w[0] == 32000U, "ceiling 800 per mille of 40 Gb/s");
    }
    expect(refuses([] {
        std::vector<std::uint32_t> w{1U};
        rules::apply_cable_ceiling(w, std::vector<std::string>{"a", "b"}, std::vector<double>{1.0, 1.0}, 930U);
    }, "one cable and rate per weight"), "mismatched sizes are refused");
}

void test_symmetric_link_weights() {
    // Symmetric 20 Gb/s probe readings (W13-259 Run A, W13-258, Run C) are equalized to 50/50.
    {
        std::vector<std::uint32_t> w{10407U, 10612U};
        expect(rules::equalize_symmetric_link_weights(w, std::vector<std::string>{"0-2", "1-2"}, std::vector<double>{20.0, 20.0}),
               "Run A symmetric 20 Gb/s weights equalized");
        expect(w[0] == 10510U && w[1] == 10510U, "Run A equalized values");
    }
    {
        std::vector<std::uint32_t> w{11805U, 9397U};
        expect(rules::equalize_symmetric_link_weights(w, std::vector<std::string>{"0-2", "1-2"}, std::vector<double>{20.0, 20.0}),
               "W13-258 symmetric 20 Gb/s weights equalized");
        expect(w[0] == 10601U && w[1] == 10601U, "W13-258 equalized values");
    }
    {
        std::vector<std::uint32_t> w{12960U, 7040U};
        expect(rules::equalize_symmetric_link_weights(w, std::vector<std::string>{"0-2", "1-2"}, std::vector<double>{20.0, 20.0}),
               "Run C noisy 64.8/35.2 split equalized");
        expect(w[0] == 10000U && w[1] == 10000U, "Run C equalized values");
    }
    // Asymmetric links (20 vs 40 Gb/s), unknown link rate, severely degraded cable (>2x), and single cable stay unchanged.
    {
        std::vector<std::uint32_t> w{10000U, 18000U};
        const auto before = w;
        expect(!rules::equalize_symmetric_link_weights(w, std::vector<std::string>{"0-2", "1-2"}, std::vector<double>{20.0, 40.0}),
               "asymmetric links unchanged");
        expect(w == before, "asymmetric weights untouched");
    }
    {
        std::vector<std::uint32_t> w{10000U, 11000U};
        const auto before = w;
        expect(!rules::equalize_symmetric_link_weights(w, std::vector<std::string>{"0-2", "1-2"}, std::vector<double>{0.0, 20.0}),
               "unknown link rate unchanged");
        expect(w == before, "unknown rate weights untouched");
    }
    {
        std::vector<std::uint32_t> w{10000U, 4000U};
        const auto before = w;
        expect(!rules::equalize_symmetric_link_weights(w, std::vector<std::string>{"0-2", "1-2"}, std::vector<double>{20.0, 20.0}),
               "degraded cable (>2x spread) unchanged");
        expect(w == before, "degraded cable weights untouched");
    }
    {
        std::vector<std::uint32_t> w{9000U, 11000U};
        const auto before = w;
        expect(!rules::equalize_symmetric_link_weights(w, std::vector<std::string>{"0-2", "0-2"}, std::vector<double>{20.0, 20.0}),
               "single cable unchanged");
        expect(w == before, "single cable weights untouched");
    }
    // Multi-stream symmetric cables equalize per-cable totals.
    {
        std::vector<std::uint32_t> w{6000U, 6000U, 8000U};
        expect(rules::equalize_symmetric_link_weights(w, std::vector<std::string>{"0-2", "0-2", "1-2"}, std::vector<double>{20.0, 20.0, 20.0}),
               "multi-stream symmetric cables equalized");
        expect(w[0] == 5000U && w[1] == 5000U && w[2] == 10000U, "multi-stream equal cable totals");
    }
    expect(refuses([] {
        std::vector<std::uint32_t> w{1U};
        (void)rules::equalize_symmetric_link_weights(w, std::vector<std::string>{"a", "b"}, std::vector<double>{20.0, 20.0});
    }, "one cable and rate per weight"), "symmetric link weights mismatched sizes are refused");
}

void test_route_load() {
    const auto load = rules::parse_route_load("ring=128M,passes=32,blocks=24,gap_us=200,gap_up_to=163840");
    expect(load.ring_bytes == (std::uint64_t{128} << 20U) && load.passes == 32U && load.blocks == 24U && load.gap_us == 200U && load.gap_up_to == 163840U,
           "a full declaration parses");
    expect(load.text() == "ring=134217728,passes=32,blocks=24,gap_us=200,gap_up_to=163840", "canonical text: " + load.text());
    // Key order and suffixes do not matter to the canonical text both ranks compare.
    expect(rules::parse_route_load("gap_up_to=160K,blocks=24,ring=134217728,gap_us=200,passes=32") == load, "another spelling of the same regime is the same regime");
    expect(rules::parse_route_load(load.text()) == load, "the canonical text parses back");
    expect(!(rules::parse_route_load("ring=64M,passes=32,blocks=24,gap_us=200,gap_up_to=163840") == load), "another ring is another regime");
    expect(rules::parse_route_load("ring=1G,passes=1,blocks=1,gap_us=0,gap_up_to=0").gap_up_to == 0U, "no gap is a valid regime");
    expect(refuses([] { (void)rules::parse_route_load(""); }, "every key is required"), "empty: refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=128M,passes=32,blocks=24,gap_us=200"); }, "every key is required"), "a missing key is refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=128M,ring=1M,passes=32,blocks=24,gap_us=200,gap_up_to=1"); }, "repeated key"), "a repeated key is refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=128M,passes=32,blocks=24,gap_us=200,gap_up_to=1,x=2"); }, "unknown key"), "an unknown key is refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=128Q,passes=32,blocks=24,gap_us=200,gap_up_to=1"); }, "not a number"), "a bad suffix is refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=-1,passes=32,blocks=24,gap_us=200,gap_up_to=1"); }, "not a number"), "a negative is refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=100,passes=32,blocks=24,gap_us=200,gap_up_to=1"); }, "ring:"), "a ring below a page is refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=4100,passes=32,blocks=24,gap_us=200,gap_up_to=1"); }, "ring:"), "a ring that is not whole 16-byte groups is refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=128M,passes=0,blocks=24,gap_us=200,gap_up_to=1"); }, "passes:"), "zero passes are refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=128M,passes=1,blocks=0,gap_us=200,gap_up_to=1"); }, "blocks:"), "zero workgroups are refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=128M,passes=1,blocks=5000000000,gap_us=200,gap_up_to=1"); }, "too large"), "an oversized count is refused");
    expect(refuses([] { (void)rules::parse_route_load("ring=128M,passes,blocks=1,gap_us=200,gap_up_to=1"); }, "missing '='"), "a bare key is refused");
}

void test_route_table_message() {
    const std::string table = "64:host,1024:host,4096:gpu:1,inf:gpu:2";
    // Plain auto: the table alone (what a rank of the incumbent sends and expects).
    expect(rules::route_table_message("auto", table) == table, "auto sends the table alone");
    const auto plain = rules::parse_route_table_message(table);
    expect(plain.mode == "auto" && plain.table == table, "a bare table is an auto calibration");
    // Loaded: the mode and its regime travel with the table, and a rank that calibrated otherwise sees the difference.
    const auto load = rules::parse_route_load("ring=128M,passes=32,blocks=24,gap_us=200,gap_up_to=163840");
    const std::string mode = "auto_loaded " + load.text();
    const auto message = rules::route_table_message(mode, table);
    const auto parsed = rules::parse_route_table_message(message);
    expect(parsed.mode == mode && parsed.table == table, "a loaded calibration states its mode and regime: " + message);
    expect(parsed.mode != plain.mode, "auto against auto_loaded differ");
    const auto other = rules::parse_route_table_message(
        rules::route_table_message("auto_loaded " + rules::parse_route_load("ring=64M,passes=32,blocks=24,gap_us=200,gap_up_to=163840").text(), table));
    expect(other.mode != parsed.mode && other.table == parsed.table, "two regimes differ even when their tables agree");
    expect(message.size() < 1024U, "the message fits the fixed-size exchange");
}

// A calibrated table as (upper bound, host) bands, the way the communicator reads it: the last band is open ended.
struct Band {
    std::size_t up_to = 0;
    bool host = false;
    std::string text;
};
std::vector<Band> bands_of(const std::string& table) {
    std::vector<Band> bands;
    for (std::size_t at = 0; at <= table.size();) {
        const auto comma = std::min(table.find(',', at), table.size());
        Band band;
        band.text = table.substr(at, comma - at);
        const auto colon = band.text.find(':');
        const auto bound = band.text.substr(0, colon);
        band.up_to = bound == "inf" ? SIZE_MAX : static_cast<std::size_t>(std::stoull(bound));
        band.host = band.text.compare(colon + 1U, 4U, "host") == 0;
        bands.push_back(band);
        at = comma + 1U;
    }
    return bands;
}
// The communicator's own validation of a calibrated table: sizes increase, the table is open ended, and no host band
// reaches past the host capacity.
bool admitted(const std::string& table, std::size_t max_bytes) {
    const auto bands = bands_of(table);
    if (bands.empty() || bands.back().up_to != SIZE_MAX) return false;
    for (std::size_t i = 0; i < bands.size(); ++i) {
        if (i != 0U && bands[i].up_to <= bands[i - 1U].up_to) return false;
        if (bands[i].host && bands[i].up_to > max_bytes) return false;
    }
    return true;
}

void test_calibrated_route_table() {
    constexpr std::size_t mib = std::size_t{1} << 20U;
    // The calibration grid's tail: 524288, 2 MiB and 8 MiB (the last point is the open band).
    const auto picks = [&](bool host_at_2, bool host_at_8) {
        return std::vector<rules::RoutePick>{{65536U, false, 0U}, {524288U, true, 2U}, {2U * mib, !host_at_2, 1U}, {8U * mib, !host_at_8, 2U}};
    };
    // The host path wins the largest point and its capacity is exactly that point: a finite host band, a device tail.
    auto table = rules::calibrated_route_table(picks(false, true), 8U * mib);
    expect(table == "65536:host,524288:gpu:2,2097152:gpu:1,8388608:host,inf:gpu", "host wins at 8 MiB, capacity 8 MiB: " + table);
    expect(admitted(table, 8U * mib), "that table passes the host-capacity validation");
    // A larger capacity: the host band runs to the capacity, not to infinity.
    table = rules::calibrated_route_table(picks(true, true), 64U * mib);
    expect(table == "65536:host,524288:gpu:2,2097152:host,67108864:host,inf:gpu", "host wins at 8 MiB, capacity 64 MiB: " + table);
    expect(admitted(table, 64U * mib) && bands_of(table).back().text == "inf:gpu", "the open band is the device exchange");
    // A capacity below the largest point: the host path is no candidate there, so the device exchange holds the tail.
    table = rules::calibrated_route_table(picks(true, false), 4U * mib);
    expect(table == "65536:host,524288:gpu:2,2097152:host,inf:gpu:2", "capacity 4 MiB: " + table);
    expect(admitted(table, 4U * mib), "a host band below the capacity is admitted");
    expect(refuses([&] { (void)rules::calibrated_route_table(picks(true, true), 4U * mib); }, "above its capacity"),
           "a host pick above the capacity is refused by the builder, not emitted");
    // The device exchange wins the largest point: the table as before.
    table = rules::calibrated_route_table(picks(false, false), 8U * mib);
    expect(table == "65536:host,524288:gpu:2,2097152:gpu:1,inf:gpu:2", "the device exchange wins at 8 MiB: " + table);
    expect(admitted(table, 8U * mib), "a device tail is admitted at any capacity");
    // The explicit host mode is the same tail; the old open host band is what the validation refuses.
    expect(rules::host_capped_tail(mib) == "1048576:host,inf:gpu" && admitted(rules::host_capped_tail(mib), mib), "the host mode's table");
    expect(!admitted("65536:host,inf:host", 8U * mib), "an open host band fails the host-capacity validation");
    expect(rules::host_capped_tail(SIZE_MAX) == "inf:host", "an unbounded host capacity has no finite band to end at");
    expect(refuses([] { (void)rules::calibrated_route_table({}, 1U); }, "no measured point"), "an empty calibration is refused");
    const std::vector<rules::RoutePick> unordered{{4096U, true, 1U}, {4096U, true, 1U}};
    expect(refuses([&] { (void)rules::calibrated_route_table(unordered, 1U); }, "sizes must increase"), "repeated sizes are refused");
}
}  // namespace

int main() {
    const std::vector<std::string> cables{"0-1", "0-1", "0-2", "1-1", "1-1", "0-1"};
    expect(rules::spread_cables(cables, true) == std::vector<std::size_t>{0, 3, 2, 1, 4, 5},
           "Direct spreads over controllers before sibling cables and before the next ring of any cable");
    expect(rules::spread_cables(cables, false) == std::vector<std::size_t>{0, 2, 3, 1, 4, 5},
           "host cable order remains stable");
    expect(rules::spread_cables({}, true).empty(), "empty selection");
    test_cable_order();
    test_cable_ceiling();
    test_symmetric_link_weights();
    test_route_load();
    test_route_table_message();
    test_calibrated_route_table();
    if (failures) {
        std::fprintf(stderr, "dist pairing rules: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("dist pairing rules tests: PASS\n");
    return 0;
}
