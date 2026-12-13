#pragma once

#include "strix/dist/transport.hpp"
#include "strix/pair/handshake.hpp"
#include "strix/pair/tp_inputs.hpp"
#include "strix/serve/replicated_cohort.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix::serve {

[[nodiscard]] inline std::vector<double> serial_tp_rates(std::string_view text) {
    return pair::tp::parse_pair_rates(text);
}

// Use the common wire handshake. This route owns one native lane per rank.
inline void agree_serial_tp(CohortBackend& backend, dist::Transport& link, pair::PairHello hello) {
    const dist::PairAbortOnUnwind abort(&link, hello.rank);
    if (!link.supports_peer_abort() || backend.lanes() != 1U)
        throw std::invalid_argument("serial TP requires one model lane and peer abort");
    hello.slots = backend.lanes();
    hello.max_rows = backend.rows_per_forward();
    hello.context = backend.max_positions();
    hello.transport_capabilities = (hello.transport_capabilities & 0x7fffffffU) |
                                   (link.verifies_delivery() ? 0x80000000U : 0U);
    (void)pair::exchange_hello(hello, [&](auto out, auto in) { link.exchange(out, in); });
}

// Price the regular replica control exchange on the same ordered transport.
[[nodiscard]] inline double measure_serial_tp_control(dist::Transport& link) {
    std::array<std::uint32_t, kReplicaBlockWords> out{}, in{};
    const auto probe = [&] {
        const auto start = std::chrono::steady_clock::now();
        link.exchange(std::as_bytes(std::span(out)), std::as_writable_bytes(std::span(in)));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    (void)probe();
    std::array<double, 3> samples{};
    for (auto& sample : samples) sample = probe();
    std::ranges::sort(samples);
    return samples[1];
}

struct SerialTpCost {
    double single_ms = 0;
    double tensor_ms = 0;
    double control_ms = 0;

    [[nodiscard]] bool faster() const {
        return std::isfinite(single_ms) && std::isfinite(tensor_ms) && std::isfinite(control_ms) &&
               single_ms > 0 && tensor_ms > 0 && control_ms >= 0 && single_ms > tensor_ms + control_ms;
    }
};

[[nodiscard]] inline double fastest_serial_tp_rank(dist::Transport& link, double local) {
    double peer = 0;
    link.exchange(std::as_bytes(std::span(&local, 1U)), std::as_writable_bytes(std::span(&peer, 1U)));
    if (!std::isfinite(local) || !std::isfinite(peer) || local <= 0 || peer <= 0)
        throw std::runtime_error("serial TP requires valid one-rank measurements");
    return std::min(local, peer);
}

template <class Gather, class Measure, class Activate>
void require_faster_serial_tp(Gather& gather, dist::Transport& link, Measure measure, Activate activate,
                              std::ostream& receipt) {
    SerialTpCost cost;
    cost.control_ms = gather.agree_max(measure_serial_tp_control(link));
    cost.single_ms = fastest_serial_tp_rank(link, measure());
    activate();
    cost.tensor_ms = gather.agree_max(measure());
    const bool admitted = cost.faster();
    receipt << "serial tp serve: one_rank_ms=" << cost.single_ms << " tensor_ms=" << cost.tensor_ms
            << " control_ms=" << cost.control_ms << " admitted=" << (admitted ? 1 : 0) << '\n';
    if (!admitted) throw std::runtime_error("serial TP decode plus control did not beat one rank");
}

[[nodiscard]] inline CohortConfig serial_tp_schedule(std::uint32_t prompt_rows, bool drafts = false) {
    CohortConfig config;
    config.prompt_slice = prompt_rows;
    config.forward_prompts = false;
    if (!drafts) config.max_draft = 0;
    config.context_draft = drafts;
    config.sampled_drafts = drafts;
    return config;
}

}  // namespace strix::serve
