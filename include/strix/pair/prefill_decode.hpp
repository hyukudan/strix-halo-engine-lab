#pragma once

#include "strix/dist/link_cost.hpp"
#include "strix/fnv.hpp"
#include "strix/pair/pipe.hpp"
#include "strix/pair/state_commit.hpp"
#include "strix/pair/state_owners.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <functional>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::pair::prefill_decode {

namespace detail {
using Hello = std::array<std::uint64_t, 8>;
} // namespace detail

// A byte range in one native state piece. Adapters resolve (piece, layer) in their own layout.
struct Range {
    std::size_t piece;
    std::uint32_t layer;
    std::uint64_t offset;
    std::size_t bytes;
};

struct Frame {
    std::uint64_t frontier;
    std::size_t bytes = 0;
    std::vector<Range> ranges;
    // Last model layer whose state this frame carries: the frame can be saved once its window has run through it.
    std::uint32_t ready_layer = 0;
};

// Order of the ranges inside one window.
//   pieces: every layer of a piece, then the next piece (the incumbent schedule and wire identity);
//   layers: every piece of a layer, then the next layer, so a frame is complete as soon as its last layer has run
//           the window and its bytes travel while the later layers still compute.
enum class Order : std::uint8_t { pieces, layers };

// Wire compatibility result for sender vs receiver state piece/family declarations.
struct Compatibility {
    bool ok = true;
    std::string reason{};
    explicit operator bool() const noexcept { return ok; }
};

// Fail-closed comparison of sender vs receiver Piece lists on bytes, dtype, layout, and numeric_identity.
// Both sides leaving dtype/layout/numeric_identity unspecified (default) is backward-compatible; any disagreement
// (including one side specifying a value while the other leaves it unspecified) fails closed with a diagnostic.
[[nodiscard]] inline Compatibility check_piece_compatibility(std::span<const state::Piece> sender,
                                                             std::span<const state::Piece> receiver) {
    if (sender.size() != receiver.size()) {
        return {false, "prefill/decode: piece count mismatch (sender=" + std::to_string(sender.size()) +
                           ", receiver=" + std::to_string(receiver.size()) + ")"};
    }
    for (std::size_t i = 0; i < sender.size(); ++i) {
        const auto& s = sender[i];
        const auto& r = receiver[i];
        const std::string_view label = !s.name.empty() ? s.name : r.name;
        const auto prefix = [&] {
            std::string p = "prefill/decode: piece[" + std::to_string(i) + "]";
            if (!label.empty()) p += " (" + std::string(label) + ")";
            return p;
        };
        if (s.bytes != r.bytes) {
            return {false, prefix() + " bytes mismatch (sender=" + std::to_string(s.bytes) +
                               ", receiver=" + std::to_string(r.bytes) + ")"};
        }
        if (s.dtype != r.dtype) {
            return {false, prefix() + " dtype mismatch (sender=" + std::string(state::dtype_name(s.dtype)) +
                               ", receiver=" + std::string(state::dtype_name(r.dtype)) + ")"};
        }
        if (s.layout != r.layout) {
            return {false, prefix() + " layout mismatch (sender=" + std::string(state::layout_name(s.layout)) +
                               ", receiver=" + std::string(state::layout_name(r.layout)) + ")"};
        }
        if (s.numeric_identity != r.numeric_identity) {
            return {false, prefix() + " numeric_identity mismatch (sender=" + std::to_string(s.numeric_identity) +
                               ", receiver=" + std::to_string(r.numeric_identity) + ")"};
        }
    }
    return {true, {}};
}

// Fail-closed comparison of sender vs receiver Family declarations (world >= 1, matching world, and piece compatibility).
[[nodiscard]] inline Compatibility check_family_compatibility(const state::Family& sender,
                                                              const state::Family& receiver) {
    if (sender.world == 0U || receiver.world == 0U) {
        return {false, "prefill/decode: invalid world size (sender=" + std::to_string(sender.world) +
                           ", receiver=" + std::to_string(receiver.world) + ")"};
    }
    if (sender.world != receiver.world) {
        return {false, "prefill/decode: world mismatch (sender=" + std::to_string(sender.world) +
                           ", receiver=" + std::to_string(receiver.world) + ")"};
    }
    return check_piece_compatibility(sender.pieces, receiver.pieces);
}

class Plan {
public:
    // `frontiers` are the ends of the native prefill windows in Family::rows_of units. `append_only`
    // contains indices in Family::pieces, not kinds (several declarations may share a kind).
    // A row declared append-only must already have its final bits when its frontier is reached.
    // `continuation_bytes` is the native entry to the first decode step (e.g. the prompt logits).
    Plan(const state::Family& family, std::span<const std::uint64_t> frontiers,
         std::span<const std::size_t> append_only, std::size_t continuation_bytes,
         std::size_t frame_bytes = seam_piece_bytes, Order order = Order::pieces)
        : order_(order), world_(family.world) {
        constexpr std::size_t max_plan_entries = 1U << 20U;
        if (family.world == 0U || family.name.empty() || family.pieces.empty() || family.pieces.size() > max_plan_entries ||
            frontiers.empty() || frontiers.size() > max_plan_entries || frame_bytes == 0U || frame_bytes > seam_piece_bytes ||
            continuation_bytes == 0U || continuation_bytes > frame_bytes)
            throw std::invalid_argument("prefill/decode: invalid whole-model state, windows or frame size");
        std::vector<bool> early(family.pieces.size());
        for (const auto piece : append_only) {
            if (piece >= family.pieces.size() || early[piece] || family.pieces[piece].extent != state::Extent::rows)
                throw std::invalid_argument("prefill/decode: invalid append-only piece");
            early[piece] = true;
        }
        // Bound both the stored plan and the work of visiting every piece at each frontier.
        if (family.pieces.size() > max_plan_entries / frontiers.size())
            throw std::invalid_argument("prefill/decode: oversized state schedule");
        for (const auto& p : family.pieces) {
            if (p.name.empty() || p.bytes == 0U || p.layers == 0U || p.layer_stride == 0U || p.row_div == 0U ||
                std::uint64_t{p.layers - 1U} * p.layer_stride + p.layer0 > std::numeric_limits<std::uint32_t>::max() ||
                state::stored_rows(p, frontiers.back()) > std::numeric_limits<std::uint64_t>::max() / p.bytes)
                throw std::invalid_argument("prefill/decode: invalid state piece geometry");
            layers_ = std::max(layers_, std::uint64_t{p.layers - 1U} * p.layer_stride + p.layer0 + 1U);
        }

        std::uint64_t previous = 0;
        std::size_t entries = 0;
        for (const auto frontier : frontiers) {
            if (frontier <= previous) throw std::invalid_argument("prefill/decode: windows must be increasing");
            windows_.push_back(frontier);
            window_first_.push_back(frames_.size());
            // One span per (piece, layer) of this window, in the incumbent piece order.
            struct Span { std::size_t piece; std::uint32_t layer; std::uint64_t begin, bytes; };
            std::vector<Span> spans;
            for (std::size_t i = 0; i < family.pieces.size(); ++i) {
                const auto& p = family.pieces[i];
                if (!early[i] && frontier != frontiers.back()) continue;
                const auto begin = early[i] ? state::stored_rows(p, previous) * p.bytes : 0U;
                const auto bytes = state::piece_bytes(p, early[i] ? previous : 0U, frontier);
                if (bytes == 0U) continue;
                if (p.layers > max_plan_entries - std::min<std::size_t>(spans.size(), max_plan_entries))
                    throw std::invalid_argument("prefill/decode: oversized frame directory");
                for (std::uint32_t layer = 0; layer < p.layers; ++layer)
                    spans.push_back({i, p.layer0 + layer * p.layer_stride, begin, bytes});
            }
            if (order == Order::layers)
                std::ranges::stable_sort(spans, {}, [](const Span& span) { return span.layer; });
            for (const auto& span : spans) {
                std::uint64_t remaining = span.bytes;
                for (auto offset = span.begin; remaining != 0U;) {
                    if (++entries > max_plan_entries)
                        throw std::invalid_argument("prefill/decode: oversized frame directory");
                    if (frames_.size() == window_first_.back() || frames_.back().bytes == frame_bytes)
                        frames_.push_back({frontier, 0, {}});
                    auto& frame = frames_.back();
                    const auto length = static_cast<std::size_t>(std::min<std::uint64_t>(remaining, frame_bytes - frame.bytes));
                    frame.ranges.push_back({span.piece, span.layer, offset, length});
                    frame.ready_layer = std::max(frame.ready_layer, span.layer);
                    frame.bytes += length;
                    remaining -= length;
                    offset += length;
                }
            }
            previous = frontier;
        }
        if (frames_.empty()) throw std::invalid_argument("prefill/decode: empty native state");
        // The continuation follows the whole final window.
        frames_.push_back({frontiers.back(), continuation_bytes, {}, static_cast<std::uint32_t>(layers_ - 1U)});
        window_first_.push_back(frames_.size());

        // Same-build wire identity of the complete schedule, including the semantic piece labels.
        const auto words = [&](auto... values) {
            ((hash_ = host_fnv::word(hash_, static_cast<std::uint64_t>(values))), ...);
        };
        hash_ = host_fnv::field(host_fnv::field(hash_, family.name), family.rows_of);
        words(family.pieces.size());
        for (const auto& p : family.pieces) {
            words(p.kind, p.owner, p.extent);
            hash_ = host_fnv::field(hash_, p.name);
        }
        words(windows_.size());
        for (std::size_t i = 0; i < windows_.size(); ++i) words(windows_[i], window_first_[i]);
        for (const auto& frame : frames_) {
            words(frame.bytes, frame.ranges.size());
            for (const auto& r : frame.ranges) words(r.piece, r.layer, r.offset, r.bytes);
        }
        // The piece order keeps the hash it always had; another order is part of the identity.
        if (order != Order::pieces) words(order);
        // Preserve legacy world==1 / unspecified-metadata hashes; bind non-default world and piece metadata into identity.
        if (world_ != 1U) words(0x574F524C44ULL, world_);
        for (std::size_t i = 0; i < family.pieces.size(); ++i) {
            const auto& p = family.pieces[i];
            if (p.dtype != state::Dtype::unspecified || p.layout != state::Layout::unspecified || p.numeric_identity != 0U)
                words(0x5049454345ULL, i, p.dtype, p.layout, p.numeric_identity);
        }
    }

    [[nodiscard]] std::span<const std::uint64_t> windows() const { return windows_; }
    [[nodiscard]] std::span<const Frame> frames() const { return frames_; }
    [[nodiscard]] std::size_t first_frame(std::size_t window) const { return window_first_.at(window); }
    [[nodiscard]] std::uint64_t hash() const { return hash_; }
    [[nodiscard]] Order order() const { return order_; }
    [[nodiscard]] std::uint32_t world() const { return world_; }
    // One past the last model layer that carries state: the bound a window runs to.
    [[nodiscard]] std::uint64_t layers() const { return layers_; }

private:
    Order order_;
    std::uint32_t world_ = 1;
    std::uint64_t layers_ = 0;
    std::vector<std::uint64_t> windows_;
    std::vector<std::size_t> window_first_;
    std::vector<Frame> frames_;
    std::uint64_t hash_ = host_fnv::offset64;
};

struct Budget {
    std::uint64_t payload_bytes = 0;
    double wire_us = 0.0;
    double extra_us = 0.0;              // extra wall beyond the same compute alone (including producer backpressure)
    double wire_requests_per_s = 0.0;   // link-only ceiling for a stream of these requests
};

// Window compute times exclude staging and wire waits. Uses the same two-slot and delayed-ACK ordering as Pipe.
// This prices only transport. Supply a loaded-link calibration and measure D2H/H2D, checksum and queueing separately.
// layer_overlap: the producer saves each frame as soon as its window has run through the frame's last layer (send()
// with a layer-granular advance), with the window's compute spread evenly over the layers; false prices every frame
// of a window after the whole window.
[[nodiscard]] inline Budget budget(const Plan& plan, const dist::LinkCost& link, std::span<const double> window_us,
                                   bool landing_vote = false, bool layer_overlap = false) {
    if (!link.valid() || link.us_per_byte == 0.0 || window_us.size() != plan.windows().size())
        throw std::invalid_argument("prefill/decode: measured link and window times are required");
    constexpr std::uint64_t overhead = sizeof(PipeHeader) + 2U * sizeof(std::uint32_t) + 2U * sizeof(std::uint64_t);
    Budget result;
    double compute = 0.0, producer = link.exchange_us(sizeof(detail::Hello));
    if (landing_vote) producer += link.exchange_us(sizeof(std::uint64_t) * 2U);
    double wire = producer;
    result.wire_us = wire;
    for (std::size_t win = 0; win < window_us.size(); ++win) {
        const auto elapsed = window_us[win];
        if (!std::isfinite(elapsed) || elapsed < 0.0) throw std::invalid_argument("prefill/decode: invalid window time");
        compute += elapsed;
        if (!layer_overlap) producer += elapsed;
        double run = 0.0;   // share of this window already computed (layer overlap)
        for (std::size_t i = plan.first_frame(win); i < plan.first_frame(win + 1U); ++i) {
            if (layer_overlap) {
                // Monotone within a window: in piece order a frame of a later piece carries an earlier layer than
                // the frame before it, and compute already spent is not returned (send() keeps the same bound).
                const double through = std::max(run, static_cast<double>(std::uint64_t{plan.frames()[i].ready_layer} + 1U) /
                                                         static_cast<double>(plan.layers()));
                producer += elapsed * (through - run);
                run = through;
            }
            if (i >= 2U) producer = std::max(producer, wire);
            const auto payload = plan.frames()[i].bytes;
            const double cost = link.exchange_us(payload + overhead) + 4.0 * link.latency_us;
            wire = std::max(wire, producer) + cost;
            result.payload_bytes += payload;
            result.wire_us += cost;
        }
        if (layer_overlap) producer += elapsed * (1.0 - run);
    }
    result.extra_us = wire - compute;
    result.wire_requests_per_s = 1e6 / result.wire_us;
    return result;
}

// The binder covers model assets, numerical/storage identity, layout and prompt/continuation identity in `binding`.
// Request IDs distinguish repeated prompts. Each transfer owns its link until both sides return.
struct Request {
    std::uint64_t id;
    state::ImportBinding binding;
    // Engages the admission handshake. Zero asks for prompt backing only.
    std::optional<std::uint64_t> lookahead_rows{};
};

enum class TransferResult { committed, retry, cancelled };
using ReserveLanding = std::function<std::shared_ptr<void>(std::uint64_t)>;

// Where one side of a transfer stands. Forward only:
//   idle -> agreed -> [reserved] -> streaming -> final_window -> continuation -> committed
// and from any state before committed: retry (landing refused, nothing sent), cancelled or failed.
enum class Stage : std::uint8_t {
    idle, agreed, reserved, streaming, final_window, continuation, committed, retry, cancelled, failed
};
[[nodiscard]] constexpr bool terminal(Stage stage) noexcept { return stage >= Stage::committed; }

// Written by send() / receive(), readable from any thread (a scheduler's status, a test).
struct Progress {
    std::atomic<Stage> stage{Stage::idle};
    std::atomic<std::uint64_t> windows{0};   // producer: windows completed
    std::atomic<std::uint64_t> frames{0};    // frames handed to (producer) or taken from (decoder) the pipe
    std::atomic<std::uint64_t> bytes{0};     // their payload
    // Decoder: the request was published and the final acknowledgement did not complete.
    // Producer: the link failed after continuation handover, so publication on the decoder is unknown.
    // In both cases the scheduler must deduplicate by Request::id before retrying.
    std::atomic<bool> ack_uncertain{false};
    // Text of an exception that a cancellation absorbed. A side whose cancel flag is set reports `cancelled` for
    // any exception (a wait interrupted by aborting the link ends in one by design), so a real fault raised at the
    // same moment would otherwise leave no trace. Empty when the side stopped at a polling point.
    [[nodiscard]] std::string absorbed_error() const {
        const std::lock_guard lock(absorbed_mutex_);
        return absorbed_;
    }
    void note_absorbed(std::string text) {
        const std::lock_guard lock(absorbed_mutex_);
        absorbed_ = std::move(text);
    }

private:
    mutable std::mutex absorbed_mutex_;
    std::string absorbed_;
};

// Cancellation and observation of one side. `cancelled` is polled before every window and frame up to the
// continuation; once it answers true the side aborts the link and returns TransferResult::cancelled: nothing is
// published and a landing lease is released. To interrupt a wait on the peer, set the flag and abort the transport:
// the failed wait then reports cancelled, not an error. The peer of a cancelled side fails (its call throws) and
// never publishes either. After the continuation the outcome is the commit's.
struct Control {
    std::function<bool()> cancelled{};
    Progress* progress = nullptr;
};

namespace detail {
inline constexpr std::uint64_t version = 1;
inline constexpr std::uint64_t magic = 0x5354524958504644ULL; // STRIXPFD

template <class Transport>
inline void agree(Transport& link, const Plan& plan, const Request& request, std::uint64_t role) {
    bool peer_abort = false;
    if constexpr (requires { link.supports_peer_abort(); }) peer_abort = link.supports_peer_abort();
    if (!peer_abort || request.id == 0U || request.binding == state::ImportBinding{})
        throw std::invalid_argument("prefill/decode: request binding and abortable transport are required");
    const auto negotiation = version + (request.lookahead_rows ? 1U : 0U);
    Hello local{magic ^ negotiation, request.id, plan.hash(), role}, remote{};
    std::memcpy(local.data() + 4, request.binding.data(), request.binding.size());
    const auto out = std::as_bytes(std::span(local));
    const auto in = std::as_writable_bytes(std::span(remote));
    if constexpr (requires { link.exchange(out, in); }) link.exchange(out, in);
    else link.exchange_control(out, in);
    local[3] = 1U - role;
    if (remote != local) throw std::runtime_error("prefill/decode: request, role, identity or state schedule differs");
}

inline std::uint64_t landing_rows(const Plan& plan, const Request& request) {
    const auto rows = plan.windows().back();
    const auto lookahead = request.lookahead_rows.value_or(0U);
    if (lookahead > UINT64_MAX - rows) throw std::length_error("prefill/decode: landing rows overflow");
    return rows + lookahead;
}

template <class Transport>
inline bool landing_vote(Transport& link, std::uint64_t rows, bool ready) {
    const std::array<std::uint64_t, 2> local{rows, ready ? 1U : 0U};
    std::array<std::uint64_t, 2> remote{};
    const auto out = std::as_bytes(std::span(local));
    const auto in = std::as_writable_bytes(std::span(remote));
    if constexpr (requires { link.exchange(out, in); }) link.exchange(out, in);
    else link.exchange_control(out, in);
    if (remote[0] != rows || remote[1] > 1U) throw std::runtime_error("prefill/decode: landing extent differs");
    return ready && remote[1] == 1U;
}

inline PipeHeader header(const Plan& plan, std::uint64_t sequence) {
    const auto& frame = plan.frames()[static_cast<std::size_t>(sequence)];
    PipeHeader h{};
    h[0] = magic;
    h[1] = sequence;
    h[3] = frame.frontier;
    h[4] = frame.bytes;
    h[41] = 1U;
    h[42] = version;
    return h;
}

inline void enter(const Control& control, Stage stage) noexcept {
    if (control.progress) control.progress->stage.store(stage, std::memory_order_release);
}
inline bool stop_requested(const Control& control) { return control.cancelled && control.cancelled(); }
inline void count_frame(const Control& control, std::size_t bytes) noexcept {
    if (!control.progress) return;
    control.progress->frames.fetch_add(1U, std::memory_order_relaxed);
    control.progress->bytes.fetch_add(bytes, std::memory_order_relaxed);
}
// Inside a handler: records the text of the exception being handled before a cancellation replaces it.
inline void note_absorbed(const Control& control) noexcept {
    if (!control.progress) return;
    try {
        try { throw; }
        catch (const std::exception& e) { control.progress->note_absorbed(e.what()); }
        catch (...) { control.progress->note_absorbed("unknown exception"); }
    } catch (...) {}
}
template <class Transport>
inline TransferResult cancel(Transport& link, const Control& control, const char* why) noexcept {
    try { link.abort(why); } catch (...) {}
    enter(control, Stage::cancelled);
    return TransferResult::cancelled;
}

template <class Transport>
inline Pipe open_pipe(Transport& link, const Plan& plan, unsigned role, Pipe::Checksum checksum) {
    PipeOptions opts;
    opts.wire_version = version;
    // A link that negotiated seam CRC elision (agree_link / use_agreement) governs delivery_verified, so a device
    // route without agreed device CRC keeps its seam CRC even when the host transport verifies delivery. A host-only
    // link without link agreement falls back to verifies_delivery() (usb4 integrity, in-process).
    if constexpr (requires { link.crc_elided(); })
        opts.delivery_verified = link.crc_elided();
    else if constexpr (requires { link.verifies_delivery(); })
        opts.delivery_verified = link.verifies_delivery();
    opts.validate = [&](const PipeHeader& h, std::uint64_t seq) {
        if (h != header(plan, seq)) throw std::runtime_error("prefill/decode: unexpected state frame header");
        return plan.frames()[static_cast<std::size_t>(seq)].bytes;
    };
    return Pipe(role, plan.frames().size(), [&](auto bytes) { link.send(bytes); },
                [&](auto bytes) { link.receive(bytes); }, [&] { link.abort("prefill/decode: state pipe failed"); },
                std::move(opts), {}, std::move(checksum));
}
} // namespace detail

// advance(frontier) runs exactly one native window up to `frontier`. An advance that also takes a layer bound,
// advance(frontier, layers), runs that window through layers [previous bound, layers) only: each frame is then saved
// as soon as the window has passed its last layer and travels while the later layers compute (a Plan in
// Order::layers makes that every layer; the final call of a window always carries Plan::layers()).
// save snapshots the requested bytes into the current slot.
// continuation writes the native first-step input after the final window and its state have been captured.
template <class Advance, class Save, class Continuation, class Transport = dist::Transport>
TransferResult send(Transport& link, const Plan& plan, const Request& request, Advance&& advance, Save&& save,
                    Continuation&& continuation, Pipe::Checksum checksum = {}, const Control& control = {}) {
    constexpr bool by_layer = std::invocable<Advance&, std::uint64_t, std::uint64_t>;
    bool handed_over = false;   // the continuation is with the pipe: the outcome is the commit's
    try {
        detail::agree(link, plan, request, 0U);
        detail::enter(control, Stage::agreed);
        if (request.lookahead_rows) {
            if (!detail::landing_vote(link, detail::landing_rows(plan, request), true)) {
                detail::enter(control, Stage::retry);
                return TransferResult::retry;
            }
            detail::enter(control, Stage::reserved);
        }
        auto pipe = detail::open_pipe(link, plan, 0U, std::move(checksum));
        detail::enter(control, Stage::streaming);
        for (std::size_t win = 0; win < plan.windows().size(); ++win) {
            if (detail::stop_requested(control)) return detail::cancel(link, control, "prefill/decode: producer cancelled");
            const auto frontier = plan.windows()[win];
            if (win + 1U == plan.windows().size()) detail::enter(control, Stage::final_window);
            std::uint64_t bound = 0;
            const auto run_through = [&](std::uint64_t layers) {
                if constexpr (by_layer) {
                    if (layers > bound) advance(frontier, layers);
                    bound = std::max(bound, layers);
                } else {
                    (void)layers;
                    (void)bound;
                }
            };
            if constexpr (!by_layer) advance(frontier);
            for (std::size_t i = plan.first_frame(win); i < plan.first_frame(win + 1U); ++i) {
                const auto& f = plan.frames()[i];
                run_through(f.ranges.empty() ? plan.layers() : std::uint64_t{f.ready_layer} + 1U);
                if (detail::stop_requested(control))
                    return detail::cancel(link, control, "prefill/decode: producer cancelled");
                auto& slot = pipe.acquire(i);
                slot.header = detail::header(plan, i);
                slot.resize(f.bytes);
                auto bytes = slot.payload;
                for (const auto& range : f.ranges) {
                    save(range, bytes.first(range.bytes));
                    bytes = bytes.subspan(range.bytes);
                }
                if (f.ranges.empty()) {
                    detail::enter(control, Stage::continuation);
                    continuation(bytes);
                    handed_over = true;
                }
                pipe.release(i);
                detail::count_frame(control, f.bytes);
            }
            run_through(plan.layers());
            if (control.progress) control.progress->windows.fetch_add(1U, std::memory_order_relaxed);
        }
        pipe.finish(plan.frames().size());
        detail::enter(control, Stage::committed);
        return TransferResult::committed;
    } catch (...) {
        // A wait that the canceller interrupted by aborting the link is the cancellation, not a fault.
        bool cancelled = false;
        if (!handed_over) { try { cancelled = detail::stop_requested(control); } catch (...) {} }
        if (cancelled) {
            detail::note_absorbed(control);
            return detail::cancel(link, control, "prefill/decode: producer cancelled");
        }
        if (handed_over && control.progress)
            control.progress->ack_uncertain.store(true, std::memory_order_release);
        link.abort("prefill/decode: producer failed");
        detail::enter(control, Stage::failed);
        throw;
    }
}

// The incumbent caller reserves a private decode slot before calling.
// With negotiated lookahead, acquire it through reserve before the producer
// runs a window. An empty lease returns retry on both ends with no state sent.
// publish receives the lease and takes ownership together with the continuation.
// restore must finish using each span before it returns. publish atomically installs the complete request and
// must either succeed or throw before making it visible. The final ACK denotes publication; if the ACK is lost,
// the sender's outcome is unknown and the scheduler must deduplicate by Request::id before retrying.
// The lease has exactly one of two ends: publish takes it, or receive() releases it before returning (retry,
// cancellation, any failure). Bytes restored before a cancellation or failure stay in the private slot the lease
// covers and are never visible. A failure after publish returned does not undo the publication: receive() then
// reports committed and sets Progress::ack_uncertain.
template <class Restore, class Publish, class Transport = dist::Transport>
TransferResult receive(Transport& link, const Plan& plan, const Request& request, Restore&& restore, Publish&& publish,
                       Pipe::Checksum checksum = {}, const ReserveLanding& reserve = {}, const Control& control = {}) {
    bool published = false;
    try {
        constexpr bool accepts_lease = std::invocable<Publish&, std::span<const std::byte>, std::shared_ptr<void>>;
        if (request.lookahead_rows && (!reserve || !accepts_lease))
            throw std::invalid_argument("prefill/decode: landing lease requires reservation and publication hooks");
        detail::agree(link, plan, request, 1U);
        detail::enter(control, Stage::agreed);
        std::shared_ptr<void> landing;
        if (request.lookahead_rows) {
            const auto rows = detail::landing_rows(plan, request);
            landing = reserve(rows);
            if (!detail::landing_vote(link, rows, bool(landing))) {
                detail::enter(control, Stage::retry);
                return TransferResult::retry;
            }
            detail::enter(control, Stage::reserved);
        }
        auto pipe = detail::open_pipe(link, plan, 1U, std::move(checksum));
        detail::enter(control, Stage::streaming);
        const auto final_first = plan.first_frame(plan.windows().size() - 1U);
        for (std::size_t i = 0; i < plan.frames().size(); ++i) {
            if (detail::stop_requested(control)) return detail::cancel(link, control, "prefill/decode: decoder cancelled");
            const auto& f = plan.frames()[i];
            const auto& slot = pipe.acquire(i);
            if (i >= final_first && !f.ranges.empty()) detail::enter(control, Stage::final_window);
            std::span<const std::byte> bytes = slot.payload;
            for (const auto& range : f.ranges) {
                restore(range, bytes.first(range.bytes));
                bytes = bytes.subspan(range.bytes);
            }
            if (f.ranges.empty()) {
                detail::enter(control, Stage::continuation);
                // Last point of return: a request cancelled while its state streamed is not published.
                if (detail::stop_requested(control))
                    return detail::cancel(link, control, "prefill/decode: decoder cancelled");
                if constexpr (accepts_lease) publish(bytes, std::move(landing));
                else publish(bytes);
                published = true;
                detail::enter(control, Stage::committed);
            }
            pipe.release(i);
            detail::count_frame(control, f.bytes);
        }
        pipe.finish(plan.frames().size());
        return TransferResult::committed;
    } catch (...) {
        if (published) {
            // Visible here whatever happened to the acknowledgement: the producer sees a failed link and deduplicates.
            try { link.abort("prefill/decode: acknowledgement failed after publication"); } catch (...) {}
            if (control.progress) control.progress->ack_uncertain.store(true, std::memory_order_release);
            return TransferResult::committed;
        }
        bool cancelled = false;
        try { cancelled = detail::stop_requested(control); } catch (...) {}
        if (cancelled) {
            detail::note_absorbed(control);
            return detail::cancel(link, control, "prefill/decode: decoder cancelled");
        }
        link.abort("prefill/decode: decoder failed");
        detail::enter(control, Stage::failed);
        throw;
    }
}

} // namespace strix::pair::prefill_decode
