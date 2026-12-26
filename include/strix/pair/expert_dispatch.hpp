#pragma once

#include "strix/dist/link_cost.hpp"
#include "strix/pair/expert_partition.hpp"

#include <cstring>
#include <type_traits>

namespace strix::pair::experts {

inline constexpr std::size_t kMaxEpRanks = 8U;

struct ExpertSlot {
    std::size_t index; // original flat top-k position, independent of residency
    std::size_t row;
    std::uint32_t expert;
};

struct ExpertWork {
    std::vector<std::size_t> dispatch;  // outgoing rows, each once and in row order
    std::vector<ExpertSlot> compute;    // locally resident work in slot order
    std::vector<std::size_t> returns;   // computed slots to send to the peer
    std::vector<std::size_t> combine;   // slots to hand back to the engine in its original order
};

// All N ranks build this from the same immutable ownership map and logical route table.
// For replicated rows only the results cross the link; for sharded rows each token has
// an input owner and the same rank consumes its ordered slot results. A backend with
// independent routers must make their route tables common before entering this step.
template<std::size_t N = 2U>
[[nodiscard]] inline std::array<ExpertWork, N> dispatch_experts(
    const ExpertPartition& partition, std::span<const std::uint32_t> ids, std::size_t top_k,
    std::span<const std::uint32_t> row_owners = {}) {
    static_assert(N >= 2U && N <= kMaxEpRanks, "expert dispatch: N must be in [2, kMaxEpRanks]");
    if (top_k == 0U || ids.size() % top_k != 0U || partition.owner.empty())
        throw std::invalid_argument("expert dispatch: invalid bank or top-k geometry");
    const bool replicated = row_owners.empty();
    if ((!replicated && row_owners.size() != ids.size() / top_k) ||
        std::ranges::any_of(row_owners, [](auto rank) { return rank >= N; }) ||
        std::ranges::any_of(partition.owner, [](auto rank) { return rank >= N; }))
        throw std::invalid_argument("expert dispatch: invalid rank ownership");

    std::array<ExpertWork, N> work;
    for (std::size_t index = 0; index < ids.size(); ++index) {
        const auto id = ids[index];
        const auto row = index / top_k;
        const auto rank = partition.owner.at(id);
        work[rank].compute.push_back({index, row, id});
        if (replicated) {
            work[rank].returns.push_back(index);
            for (std::size_t r = 0; r < N; ++r) work[r].combine.push_back(index);
        } else {
            const auto owner = row_owners[row];
            work[owner].combine.push_back(index);
            if (owner != rank) {
                work[rank].returns.push_back(index);
                auto& send = work[owner].dispatch;
                if (send.empty() || send.back() != row) send.push_back(row);
            }
        }
    }
    return work;
}

enum class ExpertFrame { dispatch, combine };

struct ExpertWire {
    std::size_t input_bytes;  // bytes of one native expert input row
    std::size_t slot_bytes;   // bytes of one native result slot
};

[[nodiscard]] inline std::size_t expert_frame_bytes(std::size_t rows, std::size_t pitch) {
    if (pitch == 0U || rows > std::vector<std::byte>{}.max_size() / pitch)
        throw std::length_error("expert dispatch: invalid frame size");
    return rows * pitch;
}

// Before overlap and staging. Padding on symmetric transports consumes the smaller
// direction's slack and leaves the critical direction's byte count unchanged.
template<std::size_t N = 2U>
[[nodiscard]] inline std::array<double, 2> price_expert_frames(const std::array<ExpertWork, N>& plan,
                                                               ExpertWire wire, const dist::LinkCost& link) {
    static_assert(N >= 2U && N <= kMaxEpRanks, "expert dispatch: N must be in [2, kMaxEpRanks]");
    if (!link.valid()) throw std::invalid_argument("expert dispatch: invalid link cost");
    std::size_t max_dispatch = 0U;
    std::size_t max_returns = 0U;
    for (const auto& rank_work : plan) {
        max_dispatch = std::max(max_dispatch, rank_work.dispatch.size());
        max_returns = std::max(max_returns, rank_work.returns.size());
    }
    const auto dispatch = expert_frame_bytes(max_dispatch, wire.input_bytes);
    const auto combine = expert_frame_bytes(max_returns, wire.slot_bytes);
    return {dispatch == 0U ? 0. : link.exchange_us(dispatch), combine == 0U ? 0. : link.exchange_us(combine)};
}

struct ExpertRouteSample {
    std::span<const std::uint32_t> ids;
    std::size_t top_k;
    std::span<const std::uint32_t> row_owners{};
};

// Evaluate the balanced map against the same committed routing samples as
// the incumbent. A faster compute barrier must also pay for any additional
// dispatch and combine bytes before the map is admitted.
[[nodiscard]] inline ExpertPartition balance_dispatch_partition(
    const Residency& baseline, std::span<const ExpertRouteSample> samples,
    const std::array<ExpertCost, 2>& cost, ExpertWire wire, const dist::LinkCost& link) {
    if (!link.valid() || wire.input_bytes == 0U || wire.slot_bytes == 0U)
        throw std::invalid_argument("expert placement: invalid measured link or frame geometry");
    RouteStats stats(baseline.experts());
    for (const auto& sample : samples) stats.observe(sample.ids);
    auto candidate = balance_partition(baseline, stats.traffic(), cost);
    ExpertPartition incumbent = candidate;
    incumbent.planned_us = incumbent.baseline_us;
    for (std::uint32_t id = 0; id < baseline.experts(); ++id) incumbent.owner[id] = baseline.owner(id);
    if (candidate.owner == incumbent.owner) return incumbent;
    double before = std::max(candidate.baseline_us[0], candidate.baseline_us[1]);
    double after = std::max(candidate.planned_us[0], candidate.planned_us[1]);
    for (const auto& sample : samples) {
        const auto price = [&](const ExpertPartition& partition) {
            const auto work = dispatch_experts(partition, sample.ids, sample.top_k, sample.row_owners);
            const auto wire_us = price_expert_frames(work, wire, link);
            return wire_us[0] + wire_us[1];
        };
        before += price(incumbent);
        after += price(candidate);
    }
    return after < before ? std::move(candidate) : std::move(incumbent);
}

// Host binding for symmetric transports. Use a transport that verifies delivery (or a
// checked engine exchange callback below). Drain each transfer even if the dense hook fails.
template<class Dense>
void exchange_expert_frame(dist::Transport& transport, std::span<const std::byte> out, std::span<std::byte> in,
                           Dense&& dense) {
    if (!transport.verifies_delivery()) throw std::invalid_argument("expert dispatch: unchecked transport");
    const auto size = std::max(out.size(), in.size());
    std::vector<std::byte> tx, rx;
    auto send = out;
    auto receive = in;
    if (out.size() < size) {
        tx.resize(size);
        std::ranges::copy(out, tx.begin());
        send = tx;
    }
    if (in.size() < size) {
        rx.resize(size);
        receive = rx;
    }
    std::exception_ptr error;
    auto on_wire = [&] {
        try { dense(); } catch (...) { error = std::current_exception(); }
    };
    using Hook = decltype(on_wire);
    transport.exchange_overlapped(send, receive, [](void* context) {
        (*static_cast<Hook*>(context))();
    }, &on_wire);
    if (error) std::rethrow_exception(error);
    if (!rx.empty()) std::ranges::copy(std::span(rx).first(in.size()), in.begin());
}

// Host byte-staging driver. The caller wraps the rank session in PairAbortOnUnwind and
// keeps layer/step ordering across all N ranks.
// - For N == 2, `exchange(frame, out, in, on_wire)` (zero-overhead pair path) or
//   `exchange(peer, frame, out, in, on_wire)` is accepted.
// - For N > 2, `exchange(peer, frame, out, in, on_wire)` is called per peer in ascending
//   rank order (deadlock-free for symmetric pairwise transports); `dense(frame)` runs once
//   per phase, overlapped with the first non-empty peer exchange.
// evaluate(jobs, input_for_row, result_bytes) writes one native slot per job, in job
// order. The returned bytes contain slots in `combine` order, ready for the engine's
// existing weighted reduction. No floats are decoded, reduced or cast on the wire.
template<std::size_t N, class LocalRow, class Evaluate, class Exchange, class Dense>
[[nodiscard]] std::vector<std::byte> run_expert_step(const std::array<ExpertWork, N>& plan, std::uint32_t rank,
                                                     ExpertWire wire, LocalRow&& local_row, Evaluate&& evaluate,
                                                     Exchange&& exchange, Dense&& dense) {
    static_assert(N >= 2U && N <= kMaxEpRanks, "expert dispatch: N must be in [2, kMaxEpRanks]");
    const auto& local = plan.at(rank);
    const auto input_row = [&](std::size_t row) -> std::span<const std::byte> {
        std::span<const std::byte> bytes = local_row(row);
        if (bytes.size() != wire.input_bytes) throw std::invalid_argument("expert dispatch: bad local row size");
        return bytes;
    };
    const auto probe_overlap = [&] { dense(ExpertFrame::dispatch); };
    constexpr bool peer_indexed = std::is_invocable_v<Exchange&, std::uint32_t, ExpertFrame,
                                                      std::span<const std::byte>, std::span<std::byte>,
                                                      decltype(probe_overlap)>;
    static_assert(peer_indexed || N == 2U,
                  "expert dispatch: N > 2 requires peer-indexed exchange(peer, phase, out, in, on_wire)");

    std::vector<std::byte> computed(expert_frame_bytes(local.compute.size(), wire.slot_bytes));
    if constexpr (!peer_indexed) {
        const auto& peer = plan[1U - rank];
        const auto transfer = [&](ExpertFrame phase, std::span<const std::byte> out, std::span<std::byte> in) {
            const auto overlap = [&] { dense(phase); };
            if (out.empty() && in.empty()) overlap();
            else exchange(phase, out, in, overlap);
        };
        {
            std::vector<std::byte> input_out(expert_frame_bytes(local.dispatch.size(), wire.input_bytes));
            std::vector<std::byte> input_in(expert_frame_bytes(peer.dispatch.size(), wire.input_bytes));
            for (std::size_t i = 0; i < local.dispatch.size(); ++i)
                std::memcpy(input_out.data() + i * wire.input_bytes, input_row(local.dispatch[i]).data(), wire.input_bytes);
            transfer(ExpertFrame::dispatch, input_out, input_in);
            if (!local.compute.empty()) {
                const auto row = [&](std::size_t id) -> std::span<const std::byte> {
                    const auto it = std::ranges::lower_bound(peer.dispatch, id);
                    if (it == peer.dispatch.end() || *it != id) return input_row(id);
                    const auto offset = static_cast<std::size_t>(it - peer.dispatch.begin()) * wire.input_bytes;
                    return std::span(input_in).subspan(offset, wire.input_bytes);
                };
                evaluate(std::span(local.compute), row, std::span(computed));
            }
        }

        std::vector<std::byte> slot_out(expert_frame_bytes(local.returns.size(), wire.slot_bytes));
        std::vector<std::byte> slot_in(expert_frame_bytes(peer.returns.size(), wire.slot_bytes));
        std::size_t from = 0;
        for (std::size_t i = 0; i < local.returns.size(); ++i) {
            while (local.compute.at(from).index != local.returns[i]) ++from;
            std::memcpy(slot_out.data() + i * wire.slot_bytes, computed.data() + from * wire.slot_bytes, wire.slot_bytes);
        }
        transfer(ExpertFrame::combine, slot_out, slot_in);
        std::vector<std::byte> joined(expert_frame_bytes(local.combine.size(), wire.slot_bytes));
        std::size_t own = 0, remote = 0;
        for (std::size_t i = 0; i < local.combine.size(); ++i) {
            const auto index = local.combine[i];
            while (own < local.compute.size() && local.compute[own].index < index) ++own;
            const std::byte* bytes;
            if (own < local.compute.size() && local.compute[own].index == index) {
                bytes = computed.data() + own * wire.slot_bytes;
            } else {
                if (peer.returns.at(remote) != index) throw std::logic_error("expert combine: peer slot out of order");
                bytes = slot_in.data() + remote++ * wire.slot_bytes;
            }
            std::memcpy(joined.data() + i * wire.slot_bytes, bytes, wire.slot_bytes);
        }
        return joined;
    } else {
        const auto transfer_all = [&](ExpertFrame phase, std::span<const std::byte> out,
                                      std::array<std::vector<std::byte>, N>& in) {
            bool dense_ran = false;
            const auto overlap = [&] {
                if (!dense_ran) {
                    dense_ran = true;
                    dense(phase);
                }
            };
            for (std::uint32_t peer = 0; peer < N; ++peer) {
                if (peer == rank) continue;
                if (!out.empty() || !in[peer].empty())
                    exchange(peer, phase, out, std::span<std::byte>(in[peer]), overlap);
            }
            if (!dense_ran) overlap();
        };
        {
            std::vector<std::byte> input_out(expert_frame_bytes(local.dispatch.size(), wire.input_bytes));
            std::array<std::vector<std::byte>, N> input_in;
            for (std::uint32_t peer = 0; peer < N; ++peer) {
                if (peer == rank) continue;
                input_in[peer].resize(expert_frame_bytes(plan[peer].dispatch.size(), wire.input_bytes));
            }
            for (std::size_t i = 0; i < local.dispatch.size(); ++i)
                std::memcpy(input_out.data() + i * wire.input_bytes, input_row(local.dispatch[i]).data(), wire.input_bytes);
            transfer_all(ExpertFrame::dispatch, input_out, input_in);
            if (!local.compute.empty()) {
                const auto row = [&](std::size_t id) -> std::span<const std::byte> {
                    for (std::uint32_t peer = 0; peer < N; ++peer) {
                        if (peer == rank) continue;
                        const auto& dispatched = plan[peer].dispatch;
                        const auto it = std::ranges::lower_bound(dispatched, id);
                        if (it != dispatched.end() && *it == id) {
                            const auto offset = static_cast<std::size_t>(it - dispatched.begin()) * wire.input_bytes;
                            return std::span(input_in[peer]).subspan(offset, wire.input_bytes);
                        }
                    }
                    return input_row(id);
                };
                evaluate(std::span(local.compute), row, std::span(computed));
            }
        }

        std::vector<std::byte> slot_out(expert_frame_bytes(local.returns.size(), wire.slot_bytes));
        std::array<std::vector<std::byte>, N> slot_in;
        for (std::uint32_t peer = 0; peer < N; ++peer) {
            if (peer == rank) continue;
            slot_in[peer].resize(expert_frame_bytes(plan[peer].returns.size(), wire.slot_bytes));
        }
        std::size_t from = 0;
        for (std::size_t i = 0; i < local.returns.size(); ++i) {
            while (local.compute.at(from).index != local.returns[i]) ++from;
            std::memcpy(slot_out.data() + i * wire.slot_bytes, computed.data() + from * wire.slot_bytes, wire.slot_bytes);
        }
        transfer_all(ExpertFrame::combine, slot_out, slot_in);
        std::vector<std::byte> joined(expert_frame_bytes(local.combine.size(), wire.slot_bytes));
        std::size_t own = 0;
        std::array<std::size_t, N> remote{};
        for (std::size_t i = 0; i < local.combine.size(); ++i) {
            const auto index = local.combine[i];
            while (own < local.compute.size() && local.compute[own].index < index) ++own;
            const std::byte* bytes = nullptr;
            if (own < local.compute.size() && local.compute[own].index == index) {
                bytes = computed.data() + own * wire.slot_bytes;
            } else {
                for (std::uint32_t peer = 0; peer < N; ++peer) {
                    if (peer == rank) continue;
                    const auto& peer_returns = plan[peer].returns;
                    auto& cursor = remote[peer];
                    while (cursor < peer_returns.size() && peer_returns[cursor] < index) ++cursor;
                    if (cursor < peer_returns.size() && peer_returns[cursor] == index) {
                        bytes = slot_in[peer].data() + cursor++ * wire.slot_bytes;
                        break;
                    }
                }
                if (bytes == nullptr) throw std::logic_error("expert combine: peer slot out of order");
            }
            std::memcpy(joined.data() + i * wire.slot_bytes, bytes, wire.slot_bytes);
        }
        return joined;
    }
}

} // namespace strix::pair::experts
