#ifdef NDEBUG
#undef NDEBUG  // Exercise the contracts in release builds too.
#endif

#include "hy4/serve/session_service.hpp"
#include "strix/pair/handshake.hpp"
#include "strix/profile/split_phase_cost.hpp"
#include "strix/engram/row_reader.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace md = strix::profile::multi_device;

namespace {
struct Window {
#include "attn_core/group_key_window.inc"
#include "core/engram_window_read.inc"
};

void test_index_groups() {
    constexpr std::uint32_t ratio = 4U, ring = 11U;
    for (std::uint32_t start = 0; start < 96U; ++start) {
        for (std::uint32_t rows = 1; rows <= 8U; ++rows) {
            std::array<std::uint32_t, ring> keys{};
            const auto group_start = start / ratio * ratio;
            for (std::uint32_t pos = group_start; pos < start + rows; ++pos) keys[pos % ring] = pos;
            const auto actual = Window::group_key_window(start, rows, ratio, ring);
            std::uint32_t found = 0;
            for (std::uint32_t pos = start; pos < start + rows; ++pos) {
                if ((pos + 1U) % ratio != 0U) continue;
                const auto group = pos / ratio;
                assert(actual.first + found == group);
                ++found;
                for (std::uint32_t token = group * ratio; token <= pos; ++token) assert(keys[token % ring] == token);
            }
            assert(actual.count == found);
        }
    }
    assert(Window::group_key_window(3U, 8U, 4U, 10U).count == 0U);
    assert(Window::group_key_window(7U, 1U, 0U, 1U).count == 0U);
}

struct Reader {
    unsigned reads = 0;
    void read(std::span<const strix::engram::RowRequest> requests, std::span<std::uint8_t> bytes) {
        ++reads;
        assert(requests.size() * 2U == bytes.size());
        for (std::size_t i = 0; i < requests.size(); ++i) {
            bytes[2U * i] = static_cast<std::uint8_t>(requests[i].row);
            bytes[2U * i + 1U] = static_cast<std::uint8_t>(requests[i].row >> 8U);
        }
    }
};

void test_engram_order() {
    using strix::engram::RowRequest;
    const RowRequest first[] = {{0U, 513U}, {0U, 5U}};
    const RowRequest second[] = {{0U, 5U}, {0U, 86U}};
    Reader serial, window;
    std::array<std::uint8_t, 8> expected{}, actual{};
    serial.read(first, std::span(expected).first(4U));
    serial.read(second, std::span(expected).last(4U));
    std::vector<RowRequest> requests{{9U, 21U}};
    Window::read_engram_window(window, requests, 4U, actual, [&](auto& out) {
        out.insert(out.end(), std::begin(first), std::end(first));
        out.insert(out.end(), std::begin(second), std::end(second));
    });
    assert(actual == expected && serial.reads == 2U && window.reads == 1U);
    try {
        Window::read_engram_window(window, requests, 1U, actual, [](auto&) {});
        assert(false);
    } catch (const std::logic_error&) {
        assert(window.reads == 1U);
    }
}

void test_http_tensor_options() {
    namespace hy = strix::hy4::serve;
    const auto tensor = hy::parse_options(std::vector<std::string>{"--tp2", "--rank", "1", "--transport", "tcp", "--peer", "host"});
    assert(tensor.tensor_pair && tensor.pair_rank == 1U && tensor.slots == 1U);
    assert(tensor.profile.profile == strix::profile::Name::turbo);
    const auto exact = hy::parse_options(std::vector<std::string>{"--tp2", "--rank", "0", "--profile", "exact"});
    assert(exact.profile.profile == strix::profile::Name::standard && !exact.head_q8 && !exact.prompt_rows);
    const auto config = hy::effective_config(tensor, {}).dump();
    assert(config.find("\"placement\":{\"value\":\"tensor\"") != std::string::npos);
    const auto invalid = [](std::vector<std::string> args) {
        try { (void)hy::parse_options(args); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    assert(invalid({"--tp2"}));
    assert(invalid({"--tp2", "--rank", "0", "--slots", "2"}));
    assert(invalid({"--tp2", "--rank", "0", "--pair-cut", "21"}));
    assert(invalid({"--tp2", "--rank", "1", "--transport", "tcp"}));
    const auto fast = hy::parse_options(std::vector<std::string>{
        "--tp2", "--rank", "0", "--profile", "fast", "--head-q8", "1", "--prompt-rows", "1024"});
    assert(fast.head_q8 == true && fast.prompt_rows == 1024U);
    assert(invalid({"--tp2", "--rank", "0", "--profile", "quality"}));
    assert(invalid({"--tp2", "--rank", "0", "--prefix-cache-mb", "64"}));
    assert(hy::parse_options(std::vector<std::string>{"--pair-cut", "21", "--slots", "2", "--rank", "0"}).pair_cut == 21U);
}

void test_peer_prefill_route() {
    strix::pair::PairHello one, peer;
    one.protocol = peer.protocol = 1U;
    peer.rank = 1U;
    one.route = md::phase_route_fingerprint("one", "");
    peer.route = md::phase_route_fingerprint("stages", "");
    assert(strix::pair::hello_mismatch(one, peer) == "resolved route fingerprint");
    one.route = md::phase_route_fingerprint("auto", "identical measurements");
    peer.route = md::phase_route_fingerprint("auto", "identical measurements");
    assert(strix::pair::hello_mismatch(one, peer).empty());
    peer.route = md::phase_route_fingerprint("auto", "stale measurements");
    assert(strix::pair::hello_mismatch(one, peer) == "resolved route fingerprint");
}

void test_phase_costs() {
    constexpr auto input = "strix-split-phase-v1 8192 16384 2048 64 ring 11000 6800 5400 135 33 23 80 4.5 "
                           "600000000 600000000 400000000 500000000";
    auto measurements = md::parse_phase_measurements(input);
    const auto shape = measurements.shape;
    constexpr std::uint64_t states[] = {200000000U, 0U, 67000000U};
    const auto handoff = md::replicated_relayout_cost(states, 100663296U, 500000U);
    assert(handoff.state_bytes == 267000000U && handoff.framing_bytes == 176U && handoff.trips == 12U);
    const auto evaluate = [&](bool exact = true) {
        return md::measured_layer_tensor(measurements, shape, handoff, {243., 245.}, exact);
    };
    const auto winning = evaluate();
    const double wire = 12.0 * 0.08 + static_cast<double>(handoff.wire_bytes) / 4.5e6;
    assert(winning.admissible && winning.exact && winning.handoff_bytes == handoff.wire_bytes);
    assert(std::abs(winning.handoff_ms - 135.0 - wire) < 1e-8);
    assert(!evaluate(false).admissible);
    ++measurements.shape.window_rows;
    assert(!evaluate().admissible);
    measurements.shape = shape;
    measurements.incumbent_prefill_ms = 5500.;
    assert(evaluate().reason.find("incumbent") != std::string::npos);
    measurements.incumbent_prefill_ms = 6800.;
    measurements.tensor_decode_ms = 34.;
    assert(evaluate().reason.find("decode does not clear") != std::string::npos);
    measurements.tensor_decode_ms = 23.;
    measurements.free_bytes[1] = 499999999U;
    assert(evaluate().reason.find("headroom of rank1") != std::string::npos);
    measurements.free_bytes[1] = 600000000U;
    measurements.extra_bytes[0] = 199999999U;
    assert(evaluate().reason.find("omits the layer staging") != std::string::npos);
    try {
        (void)md::parse_phase_measurements(std::string(input) + " extra");
        assert(false);
    } catch (const std::invalid_argument&) {}
    constexpr std::uint64_t huge[] = {UINT64_MAX};
    try {
        (void)md::replicated_relayout_cost(huge, 1U, 0U);
        assert(false);
    } catch (const std::invalid_argument&) {}
}
} // namespace

int main() {
    test_index_groups();
    test_engram_order();
    test_http_tensor_options();
    test_peer_prefill_route();
    test_phase_costs();
    std::cout << "hy4 audit host tests passed\n";
}
