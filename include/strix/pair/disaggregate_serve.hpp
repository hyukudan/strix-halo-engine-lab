#pragma once

// --pair-mode=disaggregate for a serving process: rank 0 owns the listener and every decode; each admitted prompt
// is prefilled by both ranks over the pair link and the peer's state is handed to rank 0, which then decodes alone.
// This header is the engine-neutral request contract that an engine binds with its own prefill, handoff and decode
// callbacks:
//
//   * admission of the executor (`executor_refusal`): the binding lists its requirements by name, the first unmet one
//     is the refusal carried into the pair-mode decision (pair::name_unbound_handoff);
//   * the route of one request (`choose_route`): a prefix-cache hit or a prompt the binding's own pair regime rule
//     does not pair runs on rank 0 alone and never touches the link, so rank 1 is not blocked by local work;
//   * request framing on the link (`Coordinator`, `Peer`): fixed 64-byte frames (job, idle, shutdown, done) carry a
//     sequence and a prompt hash, the peer validates both and acknowledges the end of each job after its handoff, so
//     the next request starts on a quiet link;
//   * failure symmetry: a rank that fails between the job frame and the acknowledgement aborts the link before it
//     rethrows, so its peer stops with a cause instead of waiting. The coordinator then degrades to local routing and
//     never writes to the dead link again; the peer process ends with the failure.
//
// Host only: no device, transport or model type appears here.

#include "strix/fnv.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::pair::disaggregate {

// ---- executor admission -------------------------------------------------------------------------------------------

struct Requirement {
    bool met = false;
    std::string_view refusal;  // what the operator changes, e.g. "HTTP disaggregate decodes target-only; pass --no-mtp"
};

// The first unmet requirement, or "" when the binding's executor can run the request.
[[nodiscard]] inline std::string executor_refusal(std::span<const Requirement> requirements) {
    for (const auto& requirement : requirements)
        if (!requirement.met) return std::string(requirement.refusal.empty() ? "requirement not met" : requirement.refusal);
    return {};
}

// ---- route of one request -----------------------------------------------------------------------------------------

enum class Route : std::uint8_t { paired, local };

[[nodiscard]] constexpr std::string_view route_name(Route route) noexcept {
    return route == Route::paired ? "paired" : "local";
}

struct RouteDecision {
    Route route = Route::local;
    std::string reason;
    std::uint64_t rows = 0;          // prompt rows
    std::uint64_t paired_rows = 0;   // rows the binding's regime rule pairs (0 on a local route)
};

// The binding's regime rule: the rows it would prefill on both ranks for a prompt of `rows` (0 = one node is the
// better route) and the rule's reason (a static string, e.g. "pipeline-measured-estimate" or "single-short").
struct PairRows {
    std::uint64_t rows = 0;
    std::string_view reason;
};
using PairRule = std::function<PairRows(std::uint64_t prompt_rows)>;

// A cached prefix is restored on rank 0 (no pair prefill can reuse it); a prompt the rule does not pair is local.
[[nodiscard]] inline RouteDecision choose_route(std::uint64_t prompt_rows, std::uint64_t cached_rows, const PairRule& rule) {
    RouteDecision d;
    d.rows = prompt_rows;
    if (cached_rows != 0U) {
        d.reason = "prefix-cache-hit";
        return d;
    }
    const auto paired = rule ? rule(prompt_rows) : PairRows{0U, "no-pair-rule"};
    if (paired.rows == 0U || paired.rows > prompt_rows) {
        d.reason = paired.reason.empty() ? "below-pair-threshold" : std::string(paired.reason);
        return d;
    }
    d.route = Route::paired;
    d.paired_rows = paired.rows;
    d.reason = paired.reason.empty() ? "paired" : std::string(paired.reason);
    return d;
}

// ---- request framing ----------------------------------------------------------------------------------------------

enum class FrameKind : std::uint64_t { job = 1, idle = 2, shutdown = 3, done = 4 };

struct Frame {
    std::uint64_t magic = 0;
    std::uint64_t kind = 0;
    std::uint64_t sequence = 0;
    std::uint64_t rows = 0;
    std::uint64_t prompt_hash = 0;
    std::uint64_t paired_rows = 0;
    std::uint64_t reserved0 = 0, reserved1 = 0;
};
static_assert(sizeof(Frame) == 64U);

inline constexpr std::uint64_t frame_magic = 0x31474153474452ULL;  // "RDGSAG1": disaggregate serve, version 1

[[nodiscard]] inline std::uint64_t prompt_hash(std::span<const std::uint32_t> prompt) noexcept {
    auto hash = host_fnv::offset64;
    hash = host_fnv::word(hash, prompt.size());
    for (const auto id : prompt) hash = host_fnv::word(hash, id);
    return hash;
}

class ProtocolError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

using Send = std::function<void(std::span<const std::byte>)>;
using Receive = std::function<void(std::span<std::byte>)>;
using Abort = std::function<void(const std::string&)>;

struct Link {
    Send send;
    Receive receive;
    Abort abort;  // best effort: end the peer's pending I/O with a cause
};

namespace detail {
inline void send_frame(const Link& link, const Frame& frame) { link.send(std::as_bytes(std::span(&frame, 1))); }

inline Frame receive_frame(const Link& link) {
    Frame frame;
    link.receive(std::as_writable_bytes(std::span(&frame, 1)));
    if (frame.magic != frame_magic) throw ProtocolError("disaggregate serve: bad frame magic from the peer");
    if (frame.kind < static_cast<std::uint64_t>(FrameKind::job) || frame.kind > static_cast<std::uint64_t>(FrameKind::done))
        throw ProtocolError("disaggregate serve: unknown frame kind " + std::to_string(frame.kind));
    if (frame.reserved0 != 0U || frame.reserved1 != 0U) throw ProtocolError("disaggregate serve: non-zero frame padding");
    return frame;
}

inline Frame make(FrameKind kind, std::uint64_t sequence, std::uint64_t rows = 0, std::uint64_t hash = 0, std::uint64_t paired = 0) {
    return {frame_magic, static_cast<std::uint64_t>(kind), sequence, rows, hash, paired, 0, 0};
}

// Run `work`; on any exception abort the link with the failure text, then rethrow the original failure.
template<class Work>
decltype(auto) abort_on_failure(const Link& link, std::string_view where, Work&& work) {
    try {
        return work();
    } catch (const std::exception& e) {
        if (link.abort) try { link.abort(std::string(where) + ": " + e.what()); } catch (...) {}
        throw;
    } catch (...) {
        if (link.abort) try { link.abort(std::string(where) + ": failure"); } catch (...) {}
        throw;
    }
}
} // namespace detail

struct Limits {
    std::uint64_t context = 0;  // a prompt must leave room for at least one generated row
    std::uint64_t vocab = 0;
};

[[nodiscard]] inline bool accepts_prompt(std::span<const std::uint32_t> prompt, const Limits& limits) noexcept {
    return !prompt.empty() && prompt.size() < limits.context &&
        std::all_of(prompt.begin(), prompt.end(), [&](auto id) { return id < limits.vocab; });
}

// Rank 0. One request at a time (the serving runner serializes requests); keepalive() may run on another thread.
class Coordinator {
public:
    // Rank 0's half of one request: the cooperative prefill and the handoff on a paired route, or the whole-model
    // prefill on a local route. Returns the first generated token.
    using Prefill = std::function<std::uint32_t(std::span<const std::uint32_t> prompt, const RouteDecision& route)>;
    // One whole-model decode step on rank 0: input token -> next token. Never touches the pair link.
    using Decode = std::function<std::uint32_t(std::uint32_t token)>;
    // Generated token -> continue? (the serving layer's budget, stop ids and cancellation).
    using Emit = std::function<bool(std::uint32_t token)>;

    struct Outcome {
        RouteDecision route;
        std::uint64_t generated = 0;
        std::uint64_t position = 0;  // rows written to the decode state
    };

    struct Counters {
        std::uint64_t paired = 0, local = 0, failed = 0;
    };

    Coordinator(Link link, Limits limits, PairRule rule, Prefill prefill, Decode decode)
        : link_(std::move(link)), limits_(limits), rule_(std::move(rule)), prefill_(std::move(prefill)),
          decode_(std::move(decode)) {
        if (!link_.send || !link_.receive || !prefill_ || !decode_ || !limits_.context || !limits_.vocab)
            throw std::invalid_argument("disaggregate serve: coordinator needs a link, limits, prefill and decode");
    }

    [[nodiscard]] const Limits& limits() const noexcept { return limits_; }
    [[nodiscard]] bool accepts(std::span<const std::uint32_t> prompt) const noexcept { return accepts_prompt(prompt, limits_); }

    // The route the next request with this prompt would take (no side effects).
    [[nodiscard]] RouteDecision route_for(std::span<const std::uint32_t> prompt, std::uint64_t cached_rows = 0) const {
        std::lock_guard lock(state_mutex_);
        return route_locked(prompt, cached_rows);
    }

    Outcome request(std::span<const std::uint32_t> prompt, std::uint64_t cached_rows, const Emit& emit) {
        if (!accepts(prompt)) throw std::invalid_argument("disaggregate prompt is empty, fills the context or is outside the vocabulary");
        Outcome out;
        std::uint32_t token = 0;
        {
            std::lock_guard state_lock(state_mutex_);
            out.route = route_locked(prompt, cached_rows);
            if (out.route.route == Route::local) ++counters_.local;
        }
        if (out.route.route == Route::paired) {
            // Compute the prompt digest once outside any mutex; reuse it for the job frame and ack check.
            const auto digest = prompt_hash(prompt);
            // Only link_mutex_ is held across the paired wire phase (job -> prompt -> paired prefill -> done),
            // leaving state_mutex_ unlocked so route_for(), counters() and lost() never block on prefill/I/O.
            std::unique_lock link_lock(link_mutex_);
            {
                std::lock_guard state_lock(state_mutex_);
                if (!lost_.empty() || closed_) {
                    out.route.route = Route::local;
                    out.route.paired_rows = 0;
                    out.route.reason = closed_ ? "pair-closed" : "pair-link-lost";
                    ++counters_.local;
                }
            }
            if (out.route.route == Route::paired) {
                const auto sequence = ++sequence_;
                try {
                    token = detail::abort_on_failure(link_, "disaggregate prefill failed on rank 0", [&] {
                        detail::send_frame(link_, detail::make(FrameKind::job, sequence, prompt.size(), digest,
                                                               out.route.paired_rows));
                        link_.send(std::as_bytes(prompt));
                        const auto first = prefill_(prompt, out.route);
                        const auto done = detail::receive_frame(link_);
                        if (done.kind != static_cast<std::uint64_t>(FrameKind::done) || done.sequence != sequence ||
                            done.prompt_hash != digest)
                            throw ProtocolError("disaggregate serve: peer acknowledged another job");
                        return first;
                    });
                } catch (const std::exception& e) {
                    std::lock_guard state_lock(state_mutex_);
                    if (lost_.empty()) lost_ = e.what();
                    ++counters_.failed;
                    throw;
                } catch (...) {
                    std::lock_guard state_lock(state_mutex_);
                    if (lost_.empty()) lost_ = "disaggregate prefill failed on rank 0";
                    ++counters_.failed;
                    throw;
                }
                std::lock_guard state_lock(state_mutex_);
                ++counters_.paired;
            }
        }
        if (out.route.route == Route::local) token = prefill_(prompt, out.route);
        out.position = prompt.size();
        for (;;) {
            if (token >= limits_.vocab) throw std::runtime_error("disaggregate serve: prediction outside the vocabulary");
            ++out.generated;
            if (!emit || !emit(token) || out.position >= limits_.context) break;
            token = decode_(token);
            ++out.position;
        }
        return out;
    }

    // Bounded transport idle timeouts: one idle frame on a healthy idle link. No-op while a paired job holds the link,
    // or after a failure/shutdown. A failed idle frame takes the pair out of service and aborts the link, so the peer
    // stops instead of waiting for the next job.
    void keepalive() {
        std::unique_lock link_lock(link_mutex_, std::try_to_lock);
        if (!link_lock.owns_lock()) return;
        {
            std::lock_guard state_lock(state_mutex_);
            if (!lost_.empty() || closed_) return;
        }
        try {
            detail::abort_on_failure(link_, "disaggregate keepalive failed on rank 0",
                [&] { detail::send_frame(link_, detail::make(FrameKind::idle, sequence_)); });
        } catch (const std::exception& e) {
            std::lock_guard state_lock(state_mutex_);
            if (lost_.empty()) lost_ = e.what();
            throw;
        } catch (...) {
            std::lock_guard state_lock(state_mutex_);
            if (lost_.empty()) lost_ = "disaggregate keepalive failed on rank 0";
            throw;
        }
    }

    // Release the peer (it returns from Peer::serve). No-op after a failure or a second call.
    void shutdown() {
        std::lock_guard link_lock(link_mutex_);
        {
            std::lock_guard state_lock(state_mutex_);
            if (!lost_.empty() || closed_) return;
            closed_ = true;
        }
        detail::send_frame(link_, detail::make(FrameKind::shutdown, sequence_));
    }

    [[nodiscard]] Counters counters() const {
        std::lock_guard lock(state_mutex_);
        return counters_;
    }
    // The failure that took the pair out of service ("" while it serves).
    [[nodiscard]] std::string lost() const {
        std::lock_guard lock(state_mutex_);
        return lost_;
    }

private:
    RouteDecision route_locked(std::span<const std::uint32_t> prompt, std::uint64_t cached_rows) const {
        auto d = choose_route(prompt.size(), cached_rows, rule_);
        if (d.route == Route::paired && (!lost_.empty() || closed_)) {
            d.route = Route::local;
            d.paired_rows = 0;
            d.reason = closed_ ? "pair-closed" : "pair-link-lost";
        }
        return d;
    }

    Link link_;
    Limits limits_;
    PairRule rule_;
    Prefill prefill_;
    Decode decode_;
    // Lock order when both are taken: link_mutex_ before state_mutex_.
    // link_mutex_ serializes wire framing and sequence_; state_mutex_ guards lost_, closed_ and counters_.
    mutable std::mutex link_mutex_;
    mutable std::mutex state_mutex_;
    std::uint64_t sequence_ = 0;
    std::string lost_;
    bool closed_ = false;
    Counters counters_;
};

// Rank 1: wait for jobs until the coordinator shuts the pair down.
class Peer {
public:
    // Rank 1's half of one paired request: its prefill stage and the handoff of its state to rank 0.
    using Prefill = std::function<void(std::span<const std::uint32_t> prompt, std::uint64_t paired_rows)>;

    Peer(Link link, Limits limits, Prefill prefill)
        : link_(std::move(link)), limits_(limits), prefill_(std::move(prefill)) {
        if (!link_.send || !link_.receive || !prefill_ || !limits_.context || !limits_.vocab)
            throw std::invalid_argument("disaggregate serve: peer needs a link, limits and prefill");
    }

    // Returns the number of jobs served after a clean shutdown; throws on a protocol error, a link failure or a failed
    // job (after aborting the link).
    std::uint64_t serve() {
        std::uint64_t served = 0, last = 0;
        for (;;) {
            const auto frame = detail::abort_on_failure(link_, "disaggregate peer framing failed", [&] {
                auto f = detail::receive_frame(link_);
                if (f.sequence < last || (f.kind == static_cast<std::uint64_t>(FrameKind::job) && f.sequence != last + 1U))
                    throw ProtocolError("disaggregate serve: out-of-order job sequence " + std::to_string(f.sequence));
                if (f.kind == static_cast<std::uint64_t>(FrameKind::done))
                    throw ProtocolError("disaggregate serve: acknowledgement sent to the peer");
                return f;
            });
            switch (static_cast<FrameKind>(frame.kind)) {
            case FrameKind::shutdown: return served;
            case FrameKind::idle: continue;
            case FrameKind::job: break;
            case FrameKind::done: break;  // refused above
            }
            last = frame.sequence;
            detail::abort_on_failure(link_, "disaggregate prefill failed on rank 1", [&] {
                if (frame.rows == 0U || frame.rows >= limits_.context || frame.paired_rows == 0U || frame.paired_rows > frame.rows)
                    throw ProtocolError("disaggregate serve: job outside the admitted context");
                std::vector<std::uint32_t> prompt(static_cast<std::size_t>(frame.rows));
                link_.receive(std::as_writable_bytes(std::span(prompt)));
                if (prompt_hash(prompt) != frame.prompt_hash) throw ProtocolError("disaggregate serve: prompt hash differs");
                if (!accepts_prompt(prompt, limits_)) throw ProtocolError("disaggregate serve: prompt outside the vocabulary");
                prefill_(prompt, frame.paired_rows);
                detail::send_frame(link_, detail::make(FrameKind::done, frame.sequence, frame.rows, frame.prompt_hash,
                                                       frame.paired_rows));
            });
            ++served;
        }
    }

private:
    Link link_;
    Limits limits_;
    Prefill prefill_;
};

} // namespace strix::pair::disaggregate
