#pragma once

// Pure rules of the USB4 pairing and of the route calibration: the cable order of the striping plan, the cable-rate
// ceiling of calibrated weights, the declared load of STRIX_DIST_ROUTE=auto_loaded and the route-table message both
// ranks exchange. No descriptor, no device, no environment: the callers pass what they read, and the host tests
// evaluate the same functions.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::dist::rules {

// Preserve the preferred order within each cable. First take one stream
// per cable, then a second from each and so on. For Direct, choose the
// first cable of each controller before siblings on the same controller.
// The controller is the domain number preceding '-' in a Linux XDomain.
[[nodiscard]] inline std::vector<std::size_t> spread_cables(std::span<const std::string> cables, bool controllers_first) {
    std::map<std::string, std::size_t> cable_index;
    std::map<std::string, std::size_t> per_controller;
    std::vector<std::vector<std::size_t>> members;
    std::vector<std::size_t> order, controller_round;
    for (std::size_t j = 0; j < cables.size(); ++j) {
        const auto& cable = cables[j];
        const auto [it, first] = cable_index.emplace(cable, members.size());
        if (first) {
            order.push_back(members.size());
            members.emplace_back();
            controller_round.push_back(per_controller[cable.substr(0, cable.find('-'))]++);
        }
        members[it->second].push_back(j);
    }
    if (controllers_first)
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return controller_round[a] < controller_round[b]; });
    std::vector<std::size_t> out;
    for (std::size_t n = 0; out.size() < cables.size(); ++n)
        for (auto k : order) if (n < members[k].size()) out.push_back(members[k][n]);
    return out;
}

// Fastest cable first: the positions 0..n-1 of the streams, reordered so that the streams of the cable with the higher
// link rate come first. Stable: streams of one cable, cables of equal rate and cables of unknown rate (0) keep their
// order. A cable's rate is the highest its streams report.
[[nodiscard]] inline std::vector<std::size_t> fastest_cable_first(std::span<const std::string> cable, std::span<const double> link_gbps) {
    if (cable.size() != link_gbps.size()) throw std::invalid_argument("cable order: one rate per stream");
    std::map<std::string, double> rate;
    for (std::size_t i = 0; i < cable.size(); ++i) {
        auto& r = rate[cable[i]];
        r = std::max(r, link_gbps[i]);
    }
    std::vector<std::size_t> order(cable.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return rate[cable[a]] > rate[cable[b]]; });
    return order;
}

// The streams of a cable cannot carry more than the cable. weights[k] is stream k's calibrated rate in Mb/s; a cable
// whose streams sum above `per_mille` thousandths of its link rate is scaled back to that ceiling (each weight stays
// at least 1). per_mille 0: no ceiling. A cable without a known link rate (0) keeps what was measured.
inline void apply_cable_ceiling(std::span<std::uint32_t> weights, std::span<const std::string> cable, std::span<const double> link_gbps,
                                std::uint32_t per_mille) {
    if (weights.size() != cable.size() || cable.size() != link_gbps.size()) throw std::invalid_argument("cable ceiling: one cable and rate per weight");
    if (per_mille == 0U) return;
    std::map<std::string, std::pair<std::uint64_t, double>> cables;  // sum of the weights, link rate
    for (std::size_t k = 0; k < weights.size(); ++k) {
        auto& [sum, gbps] = cables[cable[k]];
        sum += weights[k];
        gbps = std::max(gbps, link_gbps[k]);
    }
    for (std::size_t k = 0; k < weights.size(); ++k) {
        const auto& [sum, gbps] = cables[cable[k]];
        const double cap = gbps * static_cast<double>(per_mille);  // Gb/s x per mille = Mb/s
        if (cap < 1.0 || static_cast<double>(sum) <= cap) continue;
        weights[k] = std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(static_cast<double>(weights[k]) * cap / static_cast<double>(sum)));
    }
}

// Equalize per-cable total weight when every cable reports the same positive link rate and the measured per-cable
// totals are within 2x of each other (so a noisy startup probe cannot skew symmetric links for a whole run, while a
// genuinely degraded cable or asymmetric link speeds like 20 vs 40 Gb/s keep their measured weights). Returns true
// when weights were updated.
inline bool equalize_symmetric_link_weights(std::span<std::uint32_t> weights, std::span<const std::string> cable,
                                            std::span<const double> link_gbps) {
    if (weights.size() != cable.size() || cable.size() != link_gbps.size())
        throw std::invalid_argument("symmetric link weights: one cable and rate per weight");
    struct CableStats {
        std::uint64_t sum = 0;
        std::size_t count = 0;
        double gbps = 0.0;
    };
    std::map<std::string, CableStats> cables;
    for (std::size_t k = 0; k < weights.size(); ++k) {
        auto& st = cables[cable[k]];
        st.sum += weights[k];
        ++st.count;
        st.gbps = std::max(st.gbps, link_gbps[k]);
    }
    if (cables.size() < 2U) return false;
    const double ref_gbps = cables.begin()->second.gbps;
    if (!std::isfinite(ref_gbps) || ref_gbps <= 0.0) return false;
    std::uint64_t min_sum = cables.begin()->second.sum;
    std::uint64_t max_sum = min_sum;
    std::uint64_t total_sum = 0;
    for (const auto& [name, st] : cables) {
        (void)name;
        if (!std::isfinite(st.gbps) || st.gbps <= 0.0 || std::fabs(st.gbps - ref_gbps) > 1e-6 * ref_gbps) return false;
        min_sum = std::min(min_sum, st.sum);
        max_sum = std::max(max_sum, st.sum);
        total_sum += st.sum;
    }
    if (min_sum == 0U || max_sum > 2U * min_sum) return false;
    const std::uint64_t n = static_cast<std::uint64_t>(cables.size());
    const std::uint64_t target_per_cable = (total_sum + n / 2U) / n;
    for (std::size_t k = 0; k < weights.size(); ++k) {
        const std::uint64_t count = static_cast<std::uint64_t>(cables.at(cable[k]).count);
        weights[k] = std::max<std::uint32_t>(1U, static_cast<std::uint32_t>((target_per_cable + count / 2U) / count));
    }
    return true;
}

// The device load of STRIX_DIST_ROUTE=auto_loaded, declared by the operator for the pair's devices
// (STRIX_DIST_ROUTE_LOAD); nothing of it is compiled in. Both ranks must declare the same regime.
//   ring=BYTES     the buffer a load pass reads (choose it larger than the device's caches; K/M/G suffixes)
//   passes=N       launches per queued batch
//   blocks=N       workgroups per launch
//   gap_us=N       idle time left before each timed exchange of at most gap_up_to bytes
//   gap_up_to=B    the largest exchange that gets the gap (0: none)
struct RouteLoad {
    std::uint64_t ring_bytes = 0, gap_up_to = 0;
    std::uint32_t passes = 0, blocks = 0, gap_us = 0;
    [[nodiscard]] bool operator==(const RouteLoad&) const = default;
    [[nodiscard]] std::string text() const {
        return "ring=" + std::to_string(ring_bytes) + ",passes=" + std::to_string(passes) + ",blocks=" + std::to_string(blocks) +
               ",gap_us=" + std::to_string(gap_us) + ",gap_up_to=" + std::to_string(gap_up_to);
    }
};
[[nodiscard]] inline RouteLoad parse_route_load(std::string_view text) {
    const auto bad = [&](const std::string& why) {
        return std::invalid_argument("STRIX_DIST_ROUTE_LOAD: " + why + " (expected ring=BYTES,passes=N,blocks=N,gap_us=N,gap_up_to=BYTES; got \"" +
                                     std::string(text) + "\")");
    };
    const auto number = [&](std::string_view value, bool bytes) {
        std::uint64_t v = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), v);
        if (error != std::errc{} || end == value.data()) throw bad("not a number: " + std::string(value));
        std::string_view suffix(end, static_cast<std::size_t>(value.data() + value.size() - end));
        unsigned shift = 0;
        if (bytes && !suffix.empty()) {
            const char c = suffix.front();
            shift = c == 'K' || c == 'k' ? 10U : c == 'M' || c == 'm' ? 20U : c == 'G' || c == 'g' ? 30U : 0U;
            if (shift) suffix.remove_prefix(1);
        }
        if (!suffix.empty() || (shift && v > (UINT64_MAX >> shift))) throw bad("not a number: " + std::string(value));
        return v << shift;
    };
    RouteLoad load;
    unsigned seen = 0;
    while (!text.empty()) {
        const auto comma = text.find(',');
        const auto item = text.substr(0, comma);
        text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1U);
        const auto equals = item.find('=');
        if (equals == std::string_view::npos) throw bad("missing '=' in " + std::string(item));
        const auto key = item.substr(0, equals), value = item.substr(equals + 1U);
        const auto narrow = [&](std::uint64_t v) {
            if (v > UINT32_MAX) throw bad("too large: " + std::string(item));
            return static_cast<std::uint32_t>(v);
        };
        unsigned bit = 0;
        if (key == "ring") { load.ring_bytes = number(value, true); bit = 1U; }
        else if (key == "passes") { load.passes = narrow(number(value, false)); bit = 2U; }
        else if (key == "blocks") { load.blocks = narrow(number(value, false)); bit = 4U; }
        else if (key == "gap_us") { load.gap_us = narrow(number(value, false)); bit = 8U; }
        else if (key == "gap_up_to") { load.gap_up_to = number(value, true); bit = 16U; }
        else throw bad("unknown key " + std::string(key));
        if (seen & bit) throw bad("repeated key " + std::string(key));
        seen |= bit;
    }
    if (seen != 31U) throw bad("every key is required");
    if (load.ring_bytes < 4096U || load.ring_bytes % 16U || load.ring_bytes > (std::uint64_t{1} << 36U)) throw bad("ring: a multiple of 16 in [4096, 64G]");
    if (load.passes == 0U || load.passes > 4096U) throw bad("passes: 1..4096");
    if (load.blocks == 0U || load.blocks > 65535U) throw bad("blocks: 1..65535");
    if (load.gap_us > 1000000U) throw bad("gap_us: at most 1000000");
    return load;
}

// The message both ranks exchange after an automatic route calibration: the calibration mode with its load regime,
// then the table this rank measured. A plain `auto` calibration sends the table alone (the incumbent bytes).
[[nodiscard]] inline std::string route_table_message(const std::string& mode, const std::string& table) {
    return mode == "auto" ? table : mode + ";" + table;
}
struct RouteTableMessage {
    std::string mode, table;
};
[[nodiscard]] inline RouteTableMessage parse_route_table_message(const std::string& message) {
    const auto cut = message.find(';');
    if (cut == std::string::npos) return {"auto", message};
    return {message.substr(0, cut), message.substr(cut + 1U)};
}


// The host path carries at most `max_bytes` (the communicator's staging buffers), so a table's host band ends there
// and every larger message goes to the device exchange (rings 0: the engine's own rule from the size). The explicit
// host mode and a calibration the host path wins at its largest size share this tail.
[[nodiscard]] inline std::string host_capped_tail(std::size_t max_bytes) {
    if (max_bytes == SIZE_MAX) return "inf:host";  // no finite bound to end the band at
    return std::to_string(max_bytes) + ":host,inf:gpu";
}

// One point of a route calibration: the fastest candidate at `bytes` (the host path, or the device exchange on
// `rings` rings).
struct RoutePick {
    std::size_t bytes = 0;
    bool direct = true;
    unsigned rings = 0;
};
// The table of a calibration, one band per point in increasing size and the last one open ended. The host path is
// only measured up to its capacity, so a host band never reaches past `max_bytes`: when the host path wins the
// largest point its band ends at the capacity (host_capped_tail), never at `inf`.
[[nodiscard]] inline std::string calibrated_route_table(std::span<const RoutePick> picks, std::size_t max_bytes) {
    if (picks.empty()) throw std::invalid_argument("route calibration: no measured point");
    std::string table;
    for (std::size_t i = 0; i < picks.size(); ++i) {
        const auto& pick = picks[i];
        const bool last = i + 1U == picks.size();
        if (i != 0U && pick.bytes <= picks[i - 1U].bytes) throw std::invalid_argument("route calibration: sizes must increase");
        if (!pick.direct && pick.bytes > max_bytes)
            throw std::invalid_argument("route calibration: the host path was picked at " + std::to_string(pick.bytes) +
                                        " B, above its capacity of " + std::to_string(max_bytes) + " B");
        if (i != 0U) table += ',';
        if (pick.direct) table += (last ? std::string("inf") : std::to_string(pick.bytes)) + ":gpu:" + std::to_string(pick.rings);
        else if (last) table += host_capped_tail(max_bytes);
        else table += std::to_string(pick.bytes) + ":host";
    }
    return table;
}

}  // namespace strix::dist::rules
