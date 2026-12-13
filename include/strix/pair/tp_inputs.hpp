#pragma once
// Inputs of the tensor-parallel placement (split_plan.hpp) that come from a declaration or a start-up measurement,
// never from a number compiled into a binary:
//   rank_rates - per-rank read rate (GB/s): an explicit override (--tp-rates) wins, else the topology declaration
//                (strix/device/topology.hpp memory_gbytes_ps of every rank); neither -> refused (shares and the
//                placement need a rate per rank).
//   trip_cost  - one gather's cost = the link measured at start-up over the gather form the decode runs
//                (dist/link_cost.hpp measure + agree: both ranks hold the same bits), optionally with an explicit
//                latency override (--tp-trip-us) that replaces only the measured latency.
// Home: shared (host shared, pair facility). Bound by: qwen35 dense HIP exact TP decode (apps/hip_qwen35_decode_main.hip).
// Host test: tests/pair_tp_gather_tests.cpp.
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "strix/dist/link_cost.hpp"
#include "strix/pair/column_split.hpp"

namespace strix::pair::tp {

struct RankRates {
    std::vector<double> gbytes_ps;  // one per rank, > 0
    std::string source;             // "flag" | "topology"
};

// `override_gbps`: the flag's list (empty = not given). `declared_gbps`: the declaration's rate per rank (0 = unknown;
// empty = no declaration loaded).
[[nodiscard]] inline RankRates rank_rates(const std::vector<double>& override_gbps, const std::vector<double>& declared_gbps,
                                          std::uint32_t ranks) {
    const auto valid = [&](const std::vector<double>& v) {
        if (v.size() != ranks) return false;
        for (const double g : v) if (!std::isfinite(g) || !(g > 0.0)) return false;
        return true;
    };
    if (!override_gbps.empty()) {
        if (!valid(override_gbps)) throw std::invalid_argument("tp rates: --tp-rates needs one positive GB/s per rank");
        return {override_gbps, "flag"};
    }
    if (valid(declared_gbps)) return {declared_gbps, "topology"};
    throw std::invalid_argument("tp rates: no read rate per rank: declare memory_gbytes_ps for every node in the topology "
                                "(--topology FILE --node ID or STRIX_TOPOLOGY) or pass --tp-rates G0,G1");
}

[[nodiscard]] inline std::vector<double> parse_pair_rates(std::string_view text) {
    std::vector<double> rates;
    for (unsigned rank = 0; rank < 2U; ++rank) {
        const auto comma = text.find(',');
        const auto word = text.substr(0, comma);
        if (word.empty()) throw std::invalid_argument("--tp-rates requires two comma-separated rates in GB/s");
        double rate = 0;
        const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), rate);
        if (error != std::errc{} || end != word.data() + word.size() ||
            (rank == 0U) != (comma != std::string_view::npos))
            throw std::invalid_argument("--tp-rates requires two comma-separated rates in GB/s");
        rates.push_back(rate);
        if (comma != std::string_view::npos) text.remove_prefix(comma + 1U);
    }
    return rank_rates(rates, {}, 2U).gbytes_ps;
}

// Trip cost of one gather from the agreed link measurement. override_us > 0 replaces the measured latency only.
[[nodiscard]] inline TripCost trip_cost(const dist::LinkCost& measured, double override_us = 0.0) {
    if (!measured.valid()) throw std::invalid_argument("tp trip cost: the link measurement is not valid");
    if (!std::isfinite(override_us) || override_us < 0.0)
        throw std::invalid_argument("tp trip cost: --tp-trip-us must be finite and non-negative");
    return TripCost{(override_us > 0.0 ? override_us : measured.latency_us) / 1000.0, measured.bytes_per_ms()};
}

}  // namespace strix::pair::tp
