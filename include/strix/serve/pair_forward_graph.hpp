#pragma once

#include "strix/dist/replay_ring.hpp"
#include "strix/serve/forward_graphs.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace strix::serve {

[[nodiscard]] inline bool pair_forward_graph_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_PAIR_FORWARD_GRAPH", true, EnvFlagMatch::exact);
    return enabled && forward_graphs_enabled();
}

template <class Wire>
struct PairForwardRound {
    Wire wire;
    std::uint64_t producer_publications = 0;
};

struct PairForwardStep {
    unsigned rows;
    unsigned layers;
    bool verify;
    bool defer_checks;
};

struct PairForwardState {
    float*& residual;
    float*& other_residual;
    unsigned& layer;
    std::uint64_t& producer_publications;
};

namespace pair_forward_detail {

template <class Recording>
struct Restore {
    PairForwardState state;
    Recording& recording;
    float* residual = state.residual;
    float* other_residual = state.other_residual;
    unsigned layer = state.layer;
    std::uint64_t publications = state.producer_publications;

    ~Restore() {
        recording(false);
        state.residual = residual;
        state.other_residual = other_residual;
        state.layer = layer;
        state.producer_publications = publications;
    }
};

}  // namespace pair_forward_detail

// The engine supplies admission of its resources, model-specific key fields
// and enqueue bodies. The driver owns the lifetime of a wire recording and
// restores the host cursor when native graph recording executes the bodies.
template <class Graph, class Exchange, class Stream, class Ready, class BindKey, class Recording,
          class Enqueue, class Head>
bool run_pair_forward(Graph& graph, Exchange& exchange, Stream stream, const ForwardGraphDiagnostics& diagnostics,
                      PairForwardStep step, PairForwardState state, const DecodeGraphStats& stats,
                      Ready&& ready, BindKey&& bind_key, Recording&& recording, Enqueue&& enqueue, Head&& head) {
    if (!capture_eligible(diagnostics) || (!step.verify && !step.defer_checks) || !ready()) return false;
    const auto phase = exchange.forward_replay_phase(stream);
    if (!phase) return false;
    typename Graph::KeyType key{};
    if (!bind_key(key, *phase)) return false;

    const unsigned reductions = 2U * step.layers;
    const unsigned messages = reductions * exchange.reduction_messages(step.rows) + 1U;
    const auto captures = graph.instantiations();
    bool prepared = false;
    bool ran = false;
    try {
        ran = graph.try_run(key, stream, [&](auto& round) {
            const pair_forward_detail::Restore<Recording> restore{state, recording};
            recording(true);
            exchange.record_forward(round.wire, messages, [&] {
                enqueue();
                head();
            });
            round.producer_publications = state.producer_publications - restore.publications;
        }, [&](const auto& round) {
            prepared = exchange.prepare_forward(round.wire, messages);
            return prepared;
        }, [&](const auto& round) {
            exchange.submit_forward(round.wire, reductions);
            state.producer_publications += round.producer_publications;
        });
    } catch (...) {
        if (prepared) exchange.fail_forward();
        throw;
    }
    if (!ran) return false;
    state.layer = step.layers - 1U;
    stats.pair_capture(step.verify, step.rows, messages, captures, graph.instantiations(), graph.runs());
    return true;
}

// ---- Run-ahead of whole rounds ----
//
// The exchange keeps the sequence base of each launched round in its own word of a four-epoch ring
// (strix/dist/replay_ring.hpp), so the host may launch round t while round t - 1 still runs on the device and the
// link, and read the result of round t - 1 afterwards. At most kPairForwardRunAhead rounds are in flight; the host
// retires them in launch order. The ledger below is the owner's half: which rounds are in flight and what the owner
// needs to finish each one (Token: its step, its pinned reply, its commit record).
inline constexpr unsigned kPairForwardEpochs = dist::kReplayRingEpochs;
inline constexpr unsigned kPairForwardRunAhead = dist::kReplayRunAhead;

template <class Token>
class PairForwardEpochs {
public:
    enum class State : std::uint8_t { empty = 0, launched = 1, retired = 2 };
    struct Epoch {
        std::uint64_t id = 0;  // launch number; the exchange's ring word is id mod kPairForwardEpochs
        PairForwardStep step{};
        Token token{};
        State state = State::empty;
    };

    [[nodiscard]] unsigned in_flight() const noexcept { return static_cast<unsigned>(launched_ - retired_); }
    [[nodiscard]] bool can_launch() const noexcept { return in_flight() < kPairForwardRunAhead; }
    [[nodiscard]] std::uint64_t launched() const noexcept { return launched_; }
    [[nodiscard]] std::uint64_t retired() const noexcept { return retired_; }
    [[nodiscard]] State state(std::uint64_t id) const noexcept {
        if (id >= launched_) return State::empty;
        // A slot is reused four launches later: older rounds are retired by the run-ahead bound.
        return id < retired_ ? State::retired : State::launched;
    }
    // The round just submitted to the exchange. Throws when the run-ahead bound is exceeded: the owner retires first.
    std::uint64_t launch(PairForwardStep step, Token token) {
        if (!can_launch()) throw std::logic_error("pair forward: round launched beyond the run-ahead bound");
        Epoch& epoch = epochs_[launched_ % kPairForwardEpochs];
        epoch = Epoch{launched_, step, std::move(token), State::launched};
        return launched_++;
    }
    // The oldest round in flight, or nullptr.
    [[nodiscard]] const Epoch* oldest() const noexcept {
        return in_flight() == 0 ? nullptr : &epochs_[retired_ % kPairForwardEpochs];
    }
    // Retires the oldest round in flight and returns it (rounds complete in launch order on one ordered stream).
    Epoch retire() {
        if (in_flight() == 0) throw std::logic_error("pair forward: no round in flight");
        Epoch& epoch = epochs_[retired_ % kPairForwardEpochs];
        epoch.state = State::retired;
        ++retired_;
        return std::move(epoch);
    }

private:
    std::array<Epoch, kPairForwardEpochs> epochs_{};
    std::uint64_t launched_ = 0, retired_ = 0;
};

// Harvests the oldest round in flight, then retires it. The round stays in the ledger while `harvest` runs, so a
// harvest that throws leaves its token (pinned reply, commit record) with the owner, who may retry or release it.
template <class Token, class Harvest>
void retire_oldest_pair_forward(PairForwardEpochs<Token>& epochs, Harvest&& harvest) {
    const auto* oldest = epochs.oldest();
    if (oldest == nullptr) throw std::logic_error("pair forward: no round in flight");
    harvest(*oldest);
    (void)epochs.retire();
}

// Completes every round in flight, oldest first. `harvest(epoch)` waits for that round's exchanges and consumes its
// result. Call it before any work that is not a recorded round (an eager step, a prefill, a control exchange).
template <class Token, class Harvest>
void retire_pair_forward(PairForwardEpochs<Token>& epochs, Harvest&& harvest) {
    while (epochs.in_flight() != 0) retire_oldest_pair_forward(epochs, harvest);
}

// run_pair_forward with late retirement. The round of this step is launched while up to kPairForwardRunAhead - 1
// earlier rounds are still in flight; only when the bound is reached is the oldest one harvested first. Returns
// false, with nothing launched and the ledger unchanged apart from those harvests, when the step cannot run as a
// recorded round: the owner then retires the rounds in flight (retire_pair_forward) and runs the step eagerly.
//
// A round's result must be copied out by the round's own nodes (or read by its harvest before the round two launches
// later): with two rounds in flight the next round reuses the exchange's `depth` TX / RX / fold slots, and the
// exchange's last_local() / last_folded() name the newest submitted round, not the one being harvested.
template <class Graph, class Exchange, class Stream, class Token, class Ready, class BindKey, class Recording,
          class Enqueue, class Head, class Harvest>
bool run_pair_forward_ahead(Graph& graph, Exchange& exchange, Stream stream, const ForwardGraphDiagnostics& diagnostics,
                            PairForwardStep step, PairForwardState state, const DecodeGraphStats& stats,
                            PairForwardEpochs<Token>& epochs, Token token, Ready&& ready, BindKey&& bind_key,
                            Recording&& recording, Enqueue&& enqueue, Head&& head, Harvest&& harvest) {
    while (!epochs.can_launch()) retire_oldest_pair_forward(epochs, harvest);
    if (!run_pair_forward(graph, exchange, stream, diagnostics, step, state, stats, std::forward<Ready>(ready),
                          std::forward<BindKey>(bind_key), std::forward<Recording>(recording),
                          std::forward<Enqueue>(enqueue), std::forward<Head>(head)))
        return false;
    (void)epochs.launch(step, std::move(token));
    return true;
}

#if defined(__HIPCC__) || defined(__CUDACC__)

// The transport owns its replay metadata and the progress lifetime. Recording
// can fail locally and fall back only before the graph is submitted. Prepare
// publishes the replay inputs, then Submit releases the wire jobs after the
// native runtime has accepted the graph.
template <class Key, class Round, std::size_t Capacity>
class PairForwardGraph {
public:
    using KeyType = Key;

    PairForwardGraph() = default;
    explicit PairForwardGraph(bool allow_events) : programs_(1U, allow_events) {}
    [[nodiscard]] const ForwardGraphRefusal& refusal() const noexcept { return programs_.capture_refusal(); }

    template <class Record, class Prepare, class Submit>
    bool try_run(const Key& key, device::native::Stream stream, Record&& record, Prepare&& prepare, Submit&& submit) {
        auto* programs = programs_.programs(key);
        if (!programs) return false;
        auto& round = programs->metadata;
        if (!programs_.try_launch(*programs, 0U, stream, [&] { record(round); }, [&] { return prepare(round); }))
            return false;
        submit(round);
        return true;
    }

    [[nodiscard]] bool capturing() const noexcept { return programs_.capturing(); }
    [[nodiscard]] unsigned instantiations() const noexcept { return programs_.instantiations(); }
    [[nodiscard]] std::uint64_t runs() const noexcept { return programs_.runs(); }
    void clear() noexcept { programs_.clear(); }

private:
    ForwardGraphs<Key, Capacity, Round> programs_;
};

#endif

}  // namespace strix::serve
