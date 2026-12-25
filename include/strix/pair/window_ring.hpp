#pragma once
// Pair/ring context-parallel prefill: the window ring (shared by every engine's pair/ring route; backend-neutral, host only).
//
// Window k of layers::windows(prompt, width) runs on rank k % world (world >= 2) through EVERY layer. Before layer L of
// window k its rank loads every earlier window's layer-L cache rows not yet held (Ops::load), forwarding frames along
// the directed ring (rank -> (rank + 1) % world) for world - 1 hops so every rank receives every window in strictly
// ascending window order; after layer L it saves the layer-L rows of window k and sends them to (rank + 1) % world
// (Ops::save). Every other operation of a layer is row-local (norms, Linears, experts, row mixes), so each window runs
// the one-node kernels on the one-node inputs: the bits equal the one-node prefill at the same width, provided "the rows
// of a window" are every cache slot the window writes (attn/cache_rows.hpp slot_spans of its positions in each cache).
// Then the receiver's caches at the start of window k equal the one-node caches: by-position caches hold every earlier
// window (own or loaded), a sliding ring's slots reflect all earlier windows in prompt order, and fixed-size recurrent
// state holds window k-1's post-window state.
// After the prefill finishes, trailing windows complete their world - 1 ring hops so ALL world ranks end with complete
// identical cache rows and recurrent state: an exact replicated-state (TP) decode starts with 0 B relayout.
//
// For world == 2, no frame is ever forwarded (1 hop = direct peer) and the protocol executes the exact two-rank fast
// path (same wire framing, zero extra allocations, zero extra terminal hops).
//
// Message order: on every directed ring edge prev -> rank, every message is consumed in the exact order prev sends it,
// so ONE ordered byte stream per ring edge carries them and the next message a rank waits for is always the head of
// prev's stream. The link must still drain incoming frames into memory (like LinkMux's reader thread); with an
// unbuffered synchronous link, bounded sender queues (max_queued=4) and >=12 layers can block ranks in push. Each
// message is a header {magic, identity, window, layer, bytes} + payload, checked on receipt (a mismatch aborts the link
// and throws). Sends run on a sender thread with a bounded queue (pooled buffers), so the compute thread does not wait
// on the link. The link's send and receive are called from two threads (LinkMux, strix/pair/link_mux.hpp, is the
// binding's link).
//
// Makespan with one layer-window time h, L layers, K windows: rank of window k starts layer l at max(own layer l-1 done,
// peer's window k-1 layer l done + message): even K -> (K/2 x L + 1) h against K x L x h on one node (2K: 1.95x).
// Home: shared (host shared). Bound by: the Hy4 TP prime (apps/hy4_rows_main.cpp --prefill-route ring).
#include "strix/pair/layer_pipeline.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strix::pair::ring {

[[nodiscard]] constexpr unsigned owner(std::size_t window, unsigned world = 2U) noexcept {
    return world == 0U ? 0U : static_cast<unsigned>(window % world);
}

// The ring needs at least two ranks and two windows (one window = one node's work on one rank).
[[nodiscard]] inline bool admits(std::size_t prompt, std::uint32_t width, unsigned world = 2U) {
    return world >= 2U && width != 0U && layers::windows(prompt, width).size() >= 2U;
}

struct Link {
    std::function<void(std::span<const std::byte>)> send;
    std::function<void(std::span<std::byte>)> receive;
    std::function<void(const std::string&)> abort;
};

struct Ops {
    // layer `layer` of window `k` (= ws[k]) on this rank; the window's rows stay resident between its layers
    std::function<void(std::size_t k, const layers::Window&, std::uint32_t layer)> run;
    // bytes of the layer's state handoff for a window (both ranks must agree).
    // For attention caches this is every cache slot the window writes (attn/cache_rows.hpp slot_spans).
    // For fixed-size recurrent state (e.g., DeltaNet/GDP matrix S + conv history) this is the full state size,
    // independent of w.rows (including for a short last window).
    std::function<std::size_t(const layers::Window&, std::uint32_t layer)> bytes;
    // Synchronously copy the layer's post-window handoff bytes into `out` before returning.
    // The caller queues `out` for sending immediately on return and later recycles the buffer, while the live layer
    // buffer will be overwritten by the `load` of window k+1; so all bytes in `out` must be final on return (no
    // deferred copy or alias referencing the live buffer).
    std::function<void(const layers::Window&, std::uint32_t layer, std::span<std::byte>)> save;
    // Synchronously restore the layer's handoff bytes from `in` before returning.
    // For fixed-size recurrent state, `load` must overwrite the ENTIRE state (S + conv history), because the
    // receiver's live buffer still holds stale state from window k-2 (or initial zeros). Window 0 never calls `load`,
    // so the caller must reset recurrent state on rank 0 before `prefill` (otherwise repeated requests start stale).
    std::function<void(const layers::Window&, std::uint32_t layer, std::span<const std::byte>)> load;
    // Optional cooperative cancellation predicate (polled between layers / trailing receives). When either rank
    // returns true, both ranks exchange a terminal cancel frame, drain in-flight peer frames so the underlying
    // LinkMux closes with zero unread bytes, and return Stats::cancelled = true without aborting the shared link.
    std::function<bool()> cancelled{};
};

struct Stats {
    std::size_t windows_here = 0;
    std::uint64_t sent = 0, received = 0;
    double run_ms = 0, wait_ms = 0, load_ms = 0, save_ms = 0, send_wait_ms = 0;
    bool cancelled = false;
};

struct Header {
    std::uint64_t magic = 0, identity = 0;
    std::uint32_t window = 0, layer = 0;
    std::uint64_t bytes = 0;
};
inline constexpr std::uint64_t kMagic = 0x57494E5252494E47ULL;  // "WINRRING"
inline constexpr std::uint32_t kDoneWindow = 0xFFFFFFFEU;
inline constexpr std::uint32_t kCancelWindow = 0xFFFFFFFFU;

namespace detail {
// One sender thread: frames go out in push order; buffers come back to a pool. A send failure aborts the link and is
// rethrown by the next push / finish on the compute thread.
class Sender {
public:
    Sender(const Link& link, std::size_t max_queued) : link_(link), max_(max_queued == 0U ? 1U : max_queued), th_([this] { loop(); }) {}
    ~Sender() {
        {
            std::lock_guard<std::mutex> g(m_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    Sender(const Sender&) = delete;
    Sender& operator=(const Sender&) = delete;
    std::vector<std::byte> acquire(std::size_t bytes) {
        std::lock_guard<std::mutex> g(m_);
        std::vector<std::byte> b;
        if (!pool_.empty()) {
            b = std::move(pool_.back());
            pool_.pop_back();
        }
        b.resize(bytes);
        return b;
    }
    // returns the ms the caller waited for queue room
    double push(const Header& h, std::vector<std::byte> payload) {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> g(m_);
        cv_.wait(g, [this] { return error_ || q_.size() < max_; });
        if (error_) std::rethrow_exception(error_);
        q_.push_back({h, std::move(payload)});
        cv_.notify_all();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    void finish() {
        std::unique_lock<std::mutex> g(m_);
        cv_.wait(g, [this] { return error_ || (q_.empty() && !busy_); });
        if (error_) std::rethrow_exception(error_);
    }

private:
    struct Frame {
        Header h;
        std::vector<std::byte> payload;
    };
    void loop() {
        for (;;) {
            Frame f;
            {
                std::unique_lock<std::mutex> g(m_);
                cv_.wait(g, [this] { return stop_ || !q_.empty(); });
                if (q_.empty()) return;
                f = std::move(q_.front());
                q_.pop_front();
                busy_ = true;
            }
            try {
                link_.send(std::as_bytes(std::span(&f.h, 1)));
                if (!f.payload.empty()) link_.send(std::span<const std::byte>(f.payload));
            } catch (...) {
                std::lock_guard<std::mutex> g(m_);
                error_ = std::current_exception();
                busy_ = false;
                q_.clear();
                cv_.notify_all();
                try { link_.abort("window ring send failed"); } catch (...) {}
                return;
            }
            std::lock_guard<std::mutex> g(m_);
            busy_ = false;
            pool_.push_back(std::move(f.payload));
            cv_.notify_all();
        }
    }
    const Link& link_;
    const std::size_t max_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Frame> q_;
    std::vector<std::vector<std::byte>> pool_;
    std::exception_ptr error_;
    bool stop_ = false, busy_ = false;
    std::thread th_;  // last: starts after every member above is constructed
};
}  // namespace detail

// One ring prefill on this rank (all `world` ranks call it with the same windows, layer count, identity, and world;
// `link.send` writes to (rank + 1) % world and `link.receive` reads from (rank + world - 1) % world). Throws (after
// aborting the link) on any header disagreement or a failure of any rank.
inline Stats prefill(const std::vector<layers::Window>& ws, std::uint32_t layer_count, unsigned rank, std::uint64_t identity,
                     const Link& link, const Ops& ops, std::size_t max_queued = 4U, unsigned world = 2U) {
    using clock = std::chrono::steady_clock;
    const auto ms = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (world < 2U) throw std::invalid_argument("window ring: world must be at least 2");
    if (rank >= world) throw std::invalid_argument("window ring: rank must be in [0, world)");
    if (ws.size() < 2U) throw std::invalid_argument("window ring: needs at least two windows");
    if (ws.size() >= kDoneWindow) throw std::invalid_argument("window ring: window count overflow");
    if (layer_count == 0U) throw std::invalid_argument("window ring: no layers");
    if (!link.send || !link.receive || !link.abort || !ops.run || !ops.bytes || !ops.save || !ops.load)
        throw std::invalid_argument("window ring: link and ops must be complete");
    Stats st;
    std::vector<std::byte> in;
    bool local_cancelled = false, peer_cancelled = false, peer_terminal = false;
    const auto check_cancelled = [&ops] { return ops.cancelled && ops.cancelled(); };
    const auto fail = [&link](const std::string& why) {
        try { link.abort(why); } catch (...) {}
        throw std::runtime_error(why);
    };
    detail::Sender sender(link, max_queued);
    const auto receive_one = [&](std::size_t j, std::uint32_t l, bool forward) -> bool {
        auto t0 = clock::now();
        Header h;
        link.receive(std::as_writable_bytes(std::span(&h, 1)));
        if (h.magic == kMagic && h.identity == identity && h.window == kCancelWindow) {
            if (h.layer != 0U || h.bytes != 0U) fail("window ring: malformed cancel header");
            peer_cancelled = true;
            peer_terminal = true;
            return false;
        }
        const std::size_t want = ops.bytes(ws[j], l);
        if (h.magic != kMagic || h.identity != identity || h.window != j || h.layer != l || h.bytes != want)
            fail("window ring: peer message " + std::to_string(h.window) + ":" + std::to_string(h.layer) + " (" + std::to_string(h.bytes) +
                 " B) where window " + std::to_string(j) + " layer " + std::to_string(l) + " (" + std::to_string(want) +
                 " B) was due (identity / order / size differ)");
        if (forward) {
            auto fwd = sender.acquire(want);
            if (want != 0U) link.receive(std::span<std::byte>(fwd));
            auto t1 = clock::now();
            st.wait_ms += ms(t0, t1);
            ops.load(ws[j], l, std::span<const std::byte>(fwd));
            st.load_ms += ms(t1, clock::now());
            st.received += sizeof(Header) + want;
            st.send_wait_ms += sender.push(h, std::move(fwd));
            st.sent += sizeof(Header) + want;
        } else {
            in.resize(want);
            if (want != 0U) link.receive(std::span<std::byte>(in));
            auto t1 = clock::now();
            st.wait_ms += ms(t0, t1);
            ops.load(ws[j], l, std::span<const std::byte>(in));
            st.load_ms += ms(t1, clock::now());
            st.received += sizeof(Header) + want;
        }
        return true;
    };
    try {
        const unsigned next_rank = (rank + 1U) % world;
        for (std::size_t round = 0; !local_cancelled && !peer_cancelled; ++round) {
            const std::size_t k = static_cast<std::size_t>(rank) + round * static_cast<std::size_t>(world);
            const std::size_t j_lo = round == 0U ? 0U : (k - static_cast<std::size_t>(world) + 1U);
            if (j_lo >= ws.size() && k >= ws.size()) break;
            const std::size_t j_hi = std::min(k, ws.size());
            const bool run_k = k < ws.size();
            bool started = false;
            for (std::uint32_t l = 0; l < layer_count && !local_cancelled && !peer_cancelled; ++l) {
                if (check_cancelled()) {
                    local_cancelled = true;
                    break;
                }
                for (std::size_t j = j_lo; j < j_hi; ++j) {
                    if (j > j_lo && check_cancelled()) {
                        local_cancelled = true;
                        break;
                    }
                    const bool forward = world > 2U && next_rank != owner(j, world);
                    if (!receive_one(j, l, forward)) break;
                }
                if (local_cancelled || peer_cancelled) break;
                if (!run_k) continue;
                if (check_cancelled()) {
                    local_cancelled = true;
                    break;
                }
                if (!started) {
                    ++st.windows_here;
                    started = true;
                }
                auto t0 = clock::now();
                ops.run(k, ws[k], l);
                auto t1 = clock::now();
                st.run_ms += ms(t0, t1);
                const std::size_t n = ops.bytes(ws[k], l);
                auto buf = sender.acquire(n);
                ops.save(ws[k], l, std::span<std::byte>(buf));
                st.save_ms += ms(t1, clock::now());
                Header h{kMagic, identity, static_cast<std::uint32_t>(k), l, n};
                st.send_wait_ms += sender.push(h, std::move(buf));
                st.sent += sizeof(Header) + n;
            }
        }
        // Symmetric terminal handshake: each rank sends one terminal header (kCancelWindow or kDoneWindow)
        // and drains in-flight peer frames until the peer's terminal header arrives, so LinkMux::close()
        // leaves the shared transport aligned with zero unread bytes even on mid-prefill cancellation.
        const std::uint32_t terminal = (local_cancelled || peer_cancelled) ? kCancelWindow : kDoneWindow;
        st.send_wait_ms += sender.push(Header{kMagic, identity, terminal, 0U, 0U}, {});
        while (!peer_terminal) {
            Header h;
            link.receive(std::as_writable_bytes(std::span(&h, 1)));
            if (h.magic != kMagic || h.identity != identity)
                fail("window ring: bad peer header during close/cancel drain");
            if (h.window == kCancelWindow) {
                if (h.layer != 0U || h.bytes != 0U) fail("window ring: malformed cancel header");
                peer_cancelled = true;
                peer_terminal = true;
            } else if (h.window == kDoneWindow) {
                if (h.layer != 0U || h.bytes != 0U) fail("window ring: malformed done header");
                peer_terminal = true;
            } else if (local_cancelled && h.window < ws.size() && h.layer < layer_count) {
                const std::size_t want = ops.bytes(ws[h.window], h.layer);
                if (h.bytes != want) fail("window ring: peer payload size mismatch during cancel drain");
                in.resize(want);
                if (want != 0U) link.receive(std::span<std::byte>(in));
            } else {
                fail("window ring: unexpected peer frame " + std::to_string(h.window) + ":" + std::to_string(h.layer) +
                     " during close/cancel drain");
            }
        }
        // For world >= 3, propagate cancel status across the remaining world - 2 ring hops so a late cancel
        // originated after an intermediate rank sent kDoneWindow still reaches every rank symmetrically.
        // For world == 2, the single terminal exchange above already reaches both ranks (zero extra wire traffic).
        for (unsigned hop = 1U; hop + 1U < world; ++hop) {
            const std::uint32_t status = (local_cancelled || peer_cancelled) ? kCancelWindow : kDoneWindow;
            st.send_wait_ms += sender.push(Header{kMagic, identity, status, hop, 0U}, {});
            Header h;
            link.receive(std::as_writable_bytes(std::span(&h, 1)));
            if (h.magic != kMagic || h.identity != identity || h.layer != hop || h.bytes != 0U ||
                (h.window != kCancelWindow && h.window != kDoneWindow))
                fail("window ring: bad peer status header during ring cancel propagation");
            if (h.window == kCancelWindow) peer_cancelled = true;
        }
        sender.finish();
        st.cancelled = local_cancelled || peer_cancelled;
    } catch (...) {
        try { link.abort("window ring stopped"); } catch (...) {}
        throw;
    }
    return st;
}

}  // namespace strix::pair::ring
