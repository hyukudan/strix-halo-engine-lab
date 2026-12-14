#pragma once

// The communicator and a Channel must never progress the same transport together. A run that takes the lease has the
// communicator relinquish the transport (between complete exchanges), drives every exchange of the run through the
// Channel and yields at the end, after the Channel has drained: from then on the communicator owns the transport
// again. A drained Channel is idle (its progress thread waits for a job and does not touch the transport), so it may
// stay resident between runs:
//
//   per-run     the Channel is created at the acquire and destroyed at the yield.
//   persistent  the Channel of the first leased run is kept and reused by the next ones: one registration of its
//               slots and one progress thread for the whole session.
//
// The two ranks pair their Channels explicitly, never by assuming symmetric outcomes. At the start of every distributed run,
// while the communicator still owns the transport, each rank offers its peer (one control exchange, Offer) the
// generation of the Channel it could reuse and whether this run persists; both compute the same Pairing from the two
// offers. If either rank declines, both keep the communicator. A resident Channel is reused only when both ranks
// persist and offer the same nonzero generation. For every other mutually enabled run,
// both discard what they hold and make a fresh Channel of the next generation (the max of both ranks' latest, plus
// one), which is also the Channel's wire epoch. So a rank that ended its last run without a drain (an exception, a
// cancellation), released its Channel, or runs another form, makes its peer start fresh too at the next run, instead of
// pairing a fresh sequence against a resident one (a validation failure at best, the drain deadline at worst); and a
// stale peer is refused by the trailer's epoch at its first message. A resident Channel is also bound to the transport,
// stream and rank it was made on (Binding): offered on any other, it is discarded first. A run that ends without a
// drained Channel discards it on both forms: its wire state is unknown. In-run failures are unchanged: a peer already
// inside the run waits for its own deadline, as on the per-run form.

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace strix::dist::transport_lease {

struct Decision {
    bool requested = false, effective = false, persistent = false;
    const char* reason = "off";
    [[nodiscard]] constexpr bool operator==(const Decision& o) const noexcept {
        return requested == o.requested && effective == o.effective && persistent == o.persistent;
    }
};

struct Counters {
    std::uint64_t acquires = 0;  // leased runs
    std::uint64_t creates = 0;   // Channels made
    std::uint64_t reuses = 0;    // leased runs on a resident Channel
    std::uint64_t yields = 0;    // leases returned to the communicator with the Channel drained
    std::uint64_t discards = 0;  // Channels destroyed (per-run yields, unclean ends, a decision that stops persisting)
    std::uint64_t rebinds = 0;   // resident Channels discarded because the transport, stream or rank changed
    std::uint64_t unpaired = 0;  // resident Channels discarded because the peer could not reuse the same generation
    [[nodiscard]] constexpr bool operator==(const Counters&) const noexcept = default;
};

// The transport, stream and rank a Channel is made on: a resident Channel is reused on the same binding only.
struct Binding {
    const void* transport = nullptr;
    const void* stream = nullptr;
    std::uint32_t rank = 0;
    [[nodiscard]] constexpr bool operator==(const Binding&) const noexcept = default;
};

// All participating ranks send this offer before any optional channel owns
// the link. A disabled vote is distinct from a fresh non-persistent channel.
struct Offer {
    std::uint64_t resident = 0, latest = 0, persistent = 0;
    bool enabled = false;

    constexpr Offer() = default;
    constexpr Offer(std::uint64_t held, std::uint64_t last, std::uint64_t keep)
        : resident(held), latest(last), persistent(keep), enabled(true) {}
    using Frame = std::array<std::uint64_t, 4>;
    static constexpr std::uint64_t version = 0x4c53453200000000ULL;  // LSE2

    [[nodiscard]] constexpr Frame wire(std::uint64_t round = 0) const noexcept {
        return {version | (enabled ? 1U : 0U) | (persistent << 1U), round, resident, latest};
    }
    [[nodiscard]] static constexpr Offer from_wire(const Frame& w, std::uint64_t round = 0) {
        if (w[1] != round || (w[0] != version && w[0] != version + 1U && w[0] != version + 3U) ||
            w[2] > w[3] || w[3] == UINT64_MAX || (w[0] == version && w[3] != 0U))
            throw std::runtime_error("transport lease: invalid offer or stale round");
        return w[0] == version ? Offer{} : Offer{w[2], w[3], (w[0] >> 1U) & 1U};
    }
    [[nodiscard]] constexpr bool operator==(const Offer&) const noexcept = default;
};

struct Pairing {
    bool reuse = false;
    std::uint64_t generation = 0;  // the Channel both ranks use for this run (its wire epoch)
    const char* reason = "first";  // reuse | first | per-run | persist-mismatch | generation-mismatch
    [[nodiscard]] constexpr bool operator==(const Pairing& o) const noexcept { return reuse == o.reuse && generation == o.generation; }
};

// The same answer on both ranks: pair(a, b) == pair(b, a) for every pair of offers (also the reason).
[[nodiscard]] constexpr Pairing pair(const Offer& mine, const Offer& peer) noexcept {
    if (!mine.enabled || !peer.enabled) return {false, 0U, "communicator"};
    const bool both_persist = mine.persistent != 0U && peer.persistent != 0U;
    if (both_persist && mine.resident != 0U && mine.resident == peer.resident) return {true, mine.resident, "reuse"};
    const std::uint64_t next = std::max(mine.latest, peer.latest) + 1U;
    if ((mine.persistent != 0U) != (peer.persistent != 0U)) return {false, next, "persist-mismatch"};
    if (!both_persist) return {false, next, "per-run"};
    if (mine.resident == 0U && peer.resident == 0U) return {false, next, "first"};
    return {false, next, "generation-mismatch"};
}

// Who owns the transport, and the resident Channel. One ledger per pair of channel owners.
template <class Channel>
class Ledger {
public:
    Ledger() = default;
    Ledger(const Ledger&) = delete;
    Ledger& operator=(const Ledger&) = delete;

    // Phase 1. A resident channel on another binding cannot be offered for reuse.
    [[nodiscard]] Offer offer(const Decision& decision, const Binding& binding) {
        if (leased_) throw std::logic_error("transport lease: offer while the Channel holds the transport");
        offered_ = false;
        if (!decision.effective) return {};
        if (channel_ && !(binding_ == binding)) {
            discard();
            ++counters_.rebinds;
        }
        mine_ = {channel_ && decision.persistent ? generation_ : 0U, latest_, decision.persistent ? 1U : 0U};
        binding_offered_ = binding;
        offered_ = true;
        return mine_;
    }

    // Every distributed run, including an off vote, enters this round. A bad
    // exchange invalidates the resident sequence before the exception escapes.
    template <class Exchange>
    [[nodiscard]] Offer negotiate(const Decision& decision, const Binding& binding, Exchange&& exchange) {
        const auto local = offer(decision, binding);
        const auto mine = local.wire(++round_);
        Offer::Frame other{};
        try {
            std::forward<Exchange>(exchange)(mine, other);
            return Offer::from_wire(other, round_);
        } catch (...) {
            (void)reset_if_idle();
            throw;
        }
    }

    // Phase 2, with the peer's offer. Not effective: the communicator keeps the transport, nullptr. Effective:
    // `relinquish()` has the communicator give up the transport, then the resident Channel is reused when the pairing
    // says so, or `make(generation)` (-> std::unique_ptr<Channel>) creates one of the agreed generation. The Channel is
    // touched only after the communicator has let go; if either callback throws, the ledger is not leased.
    template <class Relinquish, class Make>
    [[nodiscard]] Channel* acquire(const Decision& decision, const Offer& peer, Relinquish&& relinquish, Make&& make) {
        if (leased_) throw std::logic_error("transport lease: acquire while the Channel holds the transport");
        if (!decision.effective) return nullptr;
        if (!offered_ || mine_.persistent != (decision.persistent ? 1U : 0U))
            throw std::logic_error("transport lease: acquire without this run's offer");
        offered_ = false;
        last_ = pair(mine_, peer);
        if (!peer.enabled) return nullptr;
        latest_ = std::max(latest_, last_.generation);
        std::forward<Relinquish>(relinquish)();
        if (!last_.reuse && channel_) {
            discard();
            ++counters_.unpaired;
        }
        if (last_.reuse) {
            ++counters_.reuses;
        } else {
            channel_ = std::forward<Make>(make)(last_.generation);
            if (!channel_) throw std::logic_error("transport lease: no Channel was made");
            generation_ = last_.generation;
            binding_ = binding_offered_;
            ++counters_.creates;
        }
        persistent_ = decision.persistent;
        leased_ = true;
        ++counters_.acquires;
        return channel_.get();
    }

    // End of a run that acquired (a no-op otherwise). drained: the Channel completed its drain, so the communicator
    // may progress the transport again; the Channel stays resident on a persistent lease. Not drained, or a per-run
    // lease: the Channel is destroyed here (its destructor ends its own progress).
    void yield(bool drained) noexcept {
        if (!leased_) return;
        leased_ = false;
        if (drained) ++counters_.yields;
        if (!drained || !persistent_) discard();
    }

    // Drop a resident Channel (teardown, an error path, or before another owner rebuilds the transport). Never while
    // leased. The peer learns of it at the next leased run (this rank offers no generation) and starts fresh too.
    void reset() {
        if (leased_) throw std::logic_error("transport lease: reset while the Channel holds the transport");
        offered_ = false;
        if (channel_) discard();
    }
    // reset() where throwing is not an option (destructors, catch blocks): false, and nothing dropped, while leased.
    bool reset_if_idle() noexcept {
        if (leased_) return false;
        offered_ = false;
        if (channel_) discard();
        return true;
    }

    [[nodiscard]] bool leased() const noexcept { return leased_; }      // the Channel owns the transport now
    [[nodiscard]] bool resident() const noexcept { return channel_ != nullptr; }
    [[nodiscard]] const Counters& counters() const noexcept { return counters_; }
    [[nodiscard]] std::uint64_t generation() const noexcept { return channel_ ? generation_ : 0U; }  // of the resident Channel
    [[nodiscard]] const Pairing& last_pairing() const noexcept { return last_; }

private:
    void discard() noexcept {
        channel_.reset();
        ++counters_.discards;
    }
    std::unique_ptr<Channel> channel_;
    std::uint64_t generation_ = 0, latest_ = 0, round_ = 0;
    Binding binding_, binding_offered_;
    Offer mine_;
    Pairing last_;
    bool leased_ = false, persistent_ = false, offered_ = false;
    Counters counters_;
};

// Returns the lease at scope exit; drained() marks the clean end. Declare it before the Channel's users so that they
// are destroyed first.
template <class Channel>
class Scope {
public:
    explicit Scope(Ledger<Channel>& ledger) noexcept : ledger_(ledger) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { ledger_.yield(drained_); }
    void drained() noexcept { drained_ = true; }

private:
    Ledger<Channel>& ledger_;
    bool drained_ = false;
};

}  // namespace strix::dist::transport_lease
