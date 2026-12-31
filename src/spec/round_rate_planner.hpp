#pragma once

#include <chrono>
#include <cmath>
#include <vector>
#include <compare>
#include <cstdint>
#include <map>
#include <optional>
#include <span>

namespace strix::spec {

enum class Family { AR, MTP, Eagle3, DFlash };

struct Arm {
    Family family = Family::AR;
    unsigned k = 0;
    auto operator<=>(const Arm&) const = default;
};

struct Regime {
    std::uint64_t device = 0, plan = 0, sampler = 0;
    unsigned context_band = 0, concurrency = 1, graph_state = 0;
    auto operator<=>(const Regime&) const = default;
};

struct RateBin {
    double tokens = 0, us = 0;
    unsigned samples = 0;
    double rate() const { return us > 0 ? tokens / us : 0; }
};

struct RoundObs {
    Arm arm;
    unsigned drafted, accepted, committed;
    // Wall time from proposal through rollback, state repair and commit.
    double elapsed_us;
    bool forced = false, aborted = false, capture = false;
};

// One serial decision stream. Legal arms already satisfy verifier capacity
// and state transition constraints. Remaining is min(output, context) room.
class RoundRatePlanner {
    struct History {
        RateBin bin;
        std::uint64_t last = 0;
    };
    struct State {
        std::map<Arm, History> history;
        std::uint64_t rounds = 0;
        Arm incumbent{};
        std::optional<Arm> challenger, frozen;
    };
    std::map<Regime, State> states_;
    unsigned short_limit_;

    static bool valid(Arm arm) {
        switch (arm.family) {
        case Family::AR: return arm.k == 0;
        case Family::MTP:
        case Family::Eagle3:
        case Family::DFlash: return arm.k > 0;
        }
        return false;
    }

public:
    explicit RoundRatePlanner(unsigned short_limit = 32) : short_limit_(short_limit) {}

    // Keep calibration across requests, clear request-local decisions.
    void begin_request() {
        for (auto& entry : states_) {
            entry.second.frozen.reset();
            entry.second.challenger.reset();
        }
    }

    RateBin bin(const Regime& regime, Arm arm) const {
        const auto state = states_.find(regime);
        if (state == states_.end()) return {};
        const auto it = state->second.history.find(arm);
        return it == state->second.history.end() ? RateBin{} : it->second.bin;
    }

    Arm choose(const Regime& regime, std::span<const Arm> legal, unsigned remaining) {
        if (!remaining) return {};
        auto& state = states_[regime];
        auto& history = state.history;
        const bool short_run = remaining <= short_limit_;
        bool incumbent_ok = state.incumbent == Arm{};
        bool frozen_ok = state.frozen == Arm{};
        Arm best{};
        double top = -1;
        std::optional<Arm> seed, stale;
        auto consider = [&](Arm arm) {
            if (!valid(arm) || arm.k >= remaining) return;
            incumbent_ok |= arm == state.incumbent;
            frozen_ok |= state.frozen == arm;
            const auto& h = history[arm];
            if (h.bin.samples < 2) {
                if (!seed) seed = arm;
                return;
            }
            if (h.bin.rate() > top) {
                top = h.bin.rate();
                best = arm;
            }
            if (arm != state.incumbent && (!stale || h.last < history[*stale].last))
                stale = arm;
        };
        consider({});
        for (Arm arm : legal) consider(arm);

        if (short_run) {
            state.challenger.reset();
            if (!frozen_ok) state.frozen = best;
            return *state.frozen;
        }
        state.frozen.reset();
        if (!incumbent_ok) {
            state.incumbent = {};
            state.challenger.reset();
        }
        // Exploration never replaces the incumbent.
        if (seed || (stale && state.rounds % 32 == 0)) {
            state.challenger.reset();
            return seed ? *seed : *stale;
        }
        if (best != state.incumbent && top >= 1.05 * history[state.incumbent].bin.rate()) {
            if (state.challenger != best) {
                state.challenger = best;
                return state.incumbent;
            }
            state.incumbent = best;
        }
        state.challenger.reset();
        return state.incumbent;
    }

    void observe(const Regime& regime, RoundObs obs) {
        if (obs.forced || obs.aborted || obs.capture || !valid(obs.arm) ||
            obs.drafted != obs.arm.k || obs.accepted > obs.drafted ||
            !obs.committed || obs.committed - 1 > obs.accepted ||
            !std::isfinite(obs.elapsed_us) || obs.elapsed_us <= 0) return;
        auto& state = states_[regime];
        auto& h = state.history[obs.arm];
        h.bin.tokens = 0.9 * h.bin.tokens + obs.committed;
        h.bin.us = 0.9 * h.bin.us + obs.elapsed_us;
        ++h.bin.samples;
        h.last = ++state.rounds;
    }
};

// Single-slot MTP calibration for one runner. The caller supplies synchronized
// timestamps and cumulative output counts, including any EOS actually emitted.
class MtpRoundRate {
    using Time = std::chrono::steady_clock::time_point;
    RoundRatePlanner planner_;
    std::vector<Arm> legal_;
    Regime regime_{};
    Arm arm_{};
    Time start_{};
    std::size_t before_ = 0;
    unsigned captures_ = 0;
    bool switched_ = false;

public:
    void begin_request(unsigned depth, bool graph) {
        planner_.begin_request();
        regime_.plan = depth;
        regime_.graph_state = unsigned(graph);
        arm_ = {};
        switched_ = false;
        legal_.clear();
        for (unsigned k = 1; k <= depth; ++k) legal_.push_back({Family::MTP, k});
    }

    unsigned choose(unsigned remaining, unsigned pos, std::size_t emitted, unsigned captures) {
        regime_.context_band = pos / 4096U;
        before_ = emitted;
        captures_ = captures;
        // Repeat a switched probe once so stale-arm exploration yields a usable sample.
        const Arm next = switched_ && remaining > 32U && arm_.k < remaining
            ? arm_ : planner_.choose(regime_, legal_, remaining);
        switched_ = next != arm_;
        arm_ = next;
        return arm_.k;
    }

    void start(Time now) { start_ = now; }

    void finish(Time now, unsigned accepted, std::size_t emitted, unsigned captures) {
        if (switched_ || emitted <= before_) return;
        const double us = std::chrono::duration<double, std::micro>(now - start_).count();
        const auto committed = emitted - before_;
        planner_.observe(regime_, {arm_, arm_.k, accepted, unsigned(committed), us,
                                   false, committed != accepted + 1U, captures != captures_});
    }
};

} // namespace strix::spec
