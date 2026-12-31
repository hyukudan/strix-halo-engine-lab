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
#include <optional>
#include <new>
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

// Largest aligned width giving both ranks the same number of full windows.
// Keep the original plan (including any short last window) if no exact split fits.
[[nodiscard]] constexpr std::uint32_t pair_width(std::uint32_t rows, std::uint32_t cap,
                                                  std::uint32_t align, std::uint32_t minimum) noexcept {
    if (!rows || !align || !minimum || cap < minimum || rows % align || (rows / align) % 2U) return cap;
    const auto half = rows / 2U;
    // Bound the extra communication to one additional window per rank.
    const auto min_windows_per_rank = 1U + (half - 1U) / cap;
    for (auto per_rank = min_windows_per_rank;
         per_rank <= min_windows_per_rank + 1U && per_rank <= half / minimum; ++per_rank) {
        const auto width = half / per_rank;
        if (width % align == 0U && half % per_rank == 0U) return width;
    }
    return cap;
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

struct BufferAllocator {
    std::function<std::byte*(std::size_t)> allocate{};
    std::function<void(std::byte*)> deallocate{};
    std::size_t min_slab_bytes = 0;  // optional floor so variable-sized layers reuse slabs without reallocation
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
    // Optional async save hook: enqueues copying the layer's post-window handoff bytes into `out` and returns a
    // completion callback invoked by the sender thread before sending `out` over the link and before `out` is
    // recycled or destroyed (including on error/cancel). When unset, `save` is called synchronously.
    std::function<std::function<void()>(const layers::Window&, std::uint32_t layer, std::span<std::byte>)> save_async{};
    // Optional async load hook: enqueues restoring handoff bytes from `in` (e.g. H2D on the compute stream) and
    // returns a completion callback invoked before `in` is recycled or destroyed (keeping up to `max_queued` receive
    // slabs in flight with zero per-layer host sync). When unset, `load` is called synchronously.
    std::function<std::function<void()>(const layers::Window&, std::uint32_t layer, std::span<const std::byte>)> load_async{};
    // Optional reusable slab allocator (e.g., pinned host memory for GPU DMA). When unset, standard host slabs
    // are pooled and reused across frames without zero-filling.
    BufferAllocator allocator{};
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
// Move-only reusable slab buffer: avoids per-frame heap allocations and zero-fill, with an optional caller-supplied
// allocator (e.g. pinned host memory via hipHostMalloc for zero-bounce GPU DMA).
class Slab {
public:
    Slab() = default;
    explicit Slab(const BufferAllocator* alloc) noexcept : alloc_(alloc) {}
    ~Slab() { release(); }
    Slab(const Slab&) = delete;
    Slab& operator=(const Slab&) = delete;
    Slab(Slab&& o) noexcept
        : alloc_(o.alloc_), ptr_(std::exchange(o.ptr_, nullptr)), size_(std::exchange(o.size_, 0U)),
          cap_(std::exchange(o.cap_, 0U)) {}
    Slab& operator=(Slab&& o) noexcept {
        if (this != &o) {
            release();
            alloc_ = o.alloc_;
            ptr_ = std::exchange(o.ptr_, nullptr);
            size_ = std::exchange(o.size_, 0U);
            cap_ = std::exchange(o.cap_, 0U);
        }
        return *this;
    }

    void resize(std::size_t bytes) {
        if (bytes > cap_) {
            const std::size_t floor = alloc_ ? alloc_->min_slab_bytes : 0U;
            const std::size_t want = bytes > floor ? bytes : floor;
            release();
            if (alloc_ && alloc_->allocate) {
                ptr_ = alloc_->allocate(want);
                if (ptr_ == nullptr) throw std::bad_alloc();
            } else {
                ptr_ = new std::byte[want];
            }
            cap_ = want;
        }
        size_ = bytes;
    }

    [[nodiscard]] bool empty() const noexcept { return size_ == 0U; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return cap_; }
    [[nodiscard]] std::span<std::byte> span() noexcept { return {ptr_, size_}; }
    [[nodiscard]] std::span<const std::byte> cspan() const noexcept { return {ptr_, size_}; }

private:
    void release() noexcept {
        if (ptr_ != nullptr) {
            if (alloc_ && alloc_->deallocate) {
                try { alloc_->deallocate(ptr_); } catch (...) {}
            } else {
                delete[] ptr_;
            }
            ptr_ = nullptr;
            size_ = 0U;
            cap_ = 0U;
        }
    }

    const BufferAllocator* alloc_ = nullptr;
    std::byte* ptr_ = nullptr;
    std::size_t size_ = 0U;
    std::size_t cap_ = 0U;
};

// One sender thread: frames go out in push order; slab buffers come back to a pool. A send or ready-wait failure
// aborts the link and is rethrown by the next push / finish on the compute thread.
class Sender {
public:
    Sender(const Link& link, std::size_t max_queued, const BufferAllocator* alloc = nullptr)
        : link_(link), max_(max_queued == 0U ? 1U : max_queued), alloc_(alloc), th_([this] { loop(); }) {}
    ~Sender() {
        {
            std::lock_guard<std::mutex> g(m_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
        // Drain any un-sent queued frames before pool/allocator destruction; Frame destroys `ready` before `payload`.
        q_.clear();
    }
    Sender(const Sender&) = delete;
    Sender& operator=(const Sender&) = delete;
    Slab acquire(std::size_t bytes) {
        Slab b(alloc_);
        if (bytes == 0U) return b;
        {
            std::lock_guard<std::mutex> g(m_);
            if (!pool_.empty()) {
                // Prefer a pooled slab that already fits `bytes` so variable-sized layers avoid reallocations.
                std::size_t best = pool_.size();
                for (std::size_t i = 0; i < pool_.size(); ++i) {
                    if (pool_[i].capacity() >= bytes &&
                        (best == pool_.size() || pool_[i].capacity() < pool_[best].capacity()))
                        best = i;
                }
                const std::size_t pick = best != pool_.size() ? best : (pool_.size() - 1U);
                b = std::move(pool_[pick]);
                if (pick + 1U != pool_.size()) pool_[pick] = std::move(pool_.back());
                pool_.pop_back();
            }
        }
        b.resize(bytes);
        return b;
    }
    // returns the ms the caller waited for queue room
    double push(const Header& h, Slab payload, std::function<void()> ready = {}) {
        Frame frame{h, std::move(payload), std::move(ready)};  // Outlives the lock on rejection.
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> g(m_);
        cv_.wait(g, [this] { return error_ || q_.size() < max_; });
        if (error_) std::rethrow_exception(error_);
        q_.push_back(std::move(frame));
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
        Slab payload;
        std::function<void()> ready;

        Frame(const Header& header, Slab buf, std::function<void()> wait) noexcept
            : h(header), payload(std::move(buf)), ready(std::move(wait)) {}
        Frame(Frame&& other) noexcept
            : h(other.h), payload(std::move(other.payload)), ready(std::exchange(other.ready, {})) {}
        ~Frame() {
            if (ready) {
                try { std::exchange(ready, {})(); } catch (...) {}
            }
        }
    };
    void loop() {
        for (;;) {
            std::optional<Frame> frame;
            {
                std::unique_lock<std::mutex> g(m_);
                cv_.wait(g, [this] { return stop_ || !q_.empty(); });
                if (q_.empty()) return;
                frame.emplace(std::move(q_.front()));
                q_.pop_front();
                busy_ = true;
            }
            auto& f = *frame;
            try {
                if (f.ready) std::exchange(f.ready, {})();
                link_.send(std::as_bytes(std::span(&f.h, 1)));
                if (!f.payload.empty()) link_.send(f.payload.cspan());
            } catch (...) {
                std::deque<Frame> discard;
                {
                    std::lock_guard<std::mutex> g(m_);
                    error_ = std::current_exception();
                    busy_ = false;
                    discard.swap(q_);
                    cv_.notify_all();
                }
                // Wait any queued async-save completions before destroying their slabs (outside lock).
                discard.clear();
                try { link_.abort("window ring send failed"); } catch (...) {}
                return;
            }
            std::lock_guard<std::mutex> g(m_);
            busy_ = false;
            if (f.payload.capacity() != 0U) pool_.push_back(std::move(f.payload));
            cv_.notify_all();
        }
    }
    const Link& link_;
    const std::size_t max_;
    const BufferAllocator* alloc_ = nullptr;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Frame> q_;
    std::vector<Slab> pool_;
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
    if (!link.send || !link.receive || !link.abort || !ops.run || !ops.bytes || (!ops.save && !ops.save_async) ||
        (!ops.load && !ops.load_async))
        throw std::invalid_argument("window ring: link and ops must be complete");
    if (static_cast<bool>(ops.allocator.allocate) != static_cast<bool>(ops.allocator.deallocate))
        throw std::invalid_argument("window ring: allocator must supply both allocate and deallocate");
    Stats st;
    const BufferAllocator* alloc = (ops.allocator.allocate || ops.allocator.min_slab_bytes != 0U) ? &ops.allocator : nullptr;
    struct PendingRecv {
        detail::Slab buf;           // destroyed AFTER `done` so async H2D finishes before slab release
        std::function<void()> done;
        PendingRecv(detail::Slab b, std::function<void()> d) noexcept : buf(std::move(b)), done(std::move(d)) {}
        PendingRecv(PendingRecv&& o) noexcept : buf(std::move(o.buf)), done(std::exchange(o.done, {})) {}
        PendingRecv& operator=(PendingRecv&& o) noexcept {
            if (this != &o) {
                if (done) {
                    try { done(); } catch (...) {}
                }
                buf = std::move(o.buf);
                done = std::exchange(o.done, {});
            }
            return *this;
        }
        PendingRecv(const PendingRecv&) = delete;
        PendingRecv& operator=(const PendingRecv&) = delete;
        ~PendingRecv() {
            if (done) {
                try { done(); } catch (...) {}
            }
        }
    };
    const std::size_t max_recv_inflight = max_queued == 0U ? 1U : max_queued;
    std::deque<PendingRecv> recv_inflight;
    std::vector<detail::Slab> recv_pool;
    detail::Slab in(alloc);
    const auto acquire_recv_slab = [&](std::size_t want) -> detail::Slab {
        detail::Slab s(alloc);
        if (want == 0U) return s;
        if (!recv_pool.empty()) {
            s = std::move(recv_pool.back());
            recv_pool.pop_back();
        } else if (recv_inflight.size() >= max_recv_inflight) {
            auto old = std::move(recv_inflight.front());
            recv_inflight.pop_front();
            if (old.done) std::exchange(old.done, {})();
            s = std::move(old.buf);
        }
        s.resize(want);
        return s;
    };
    const auto drain_recv = [&] {
        while (!recv_inflight.empty()) {
            auto old = std::move(recv_inflight.front());
            recv_inflight.pop_front();
            if (old.done) std::exchange(old.done, {})();
            if (old.buf.capacity() != 0U) recv_pool.push_back(std::move(old.buf));
        }
    };
    bool local_cancelled = false, peer_cancelled = false, peer_terminal = false;
    const auto check_cancelled = [&ops] { return ops.cancelled && ops.cancelled(); };
    const auto fail = [&link](const std::string& why) {
        try { link.abort(why); } catch (...) {}
        throw std::runtime_error(why);
    };
    detail::Sender sender(link, max_queued, alloc);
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
            if (want != 0U) link.receive(fwd.span());
            auto t1 = clock::now();
            st.wait_ms += ms(t0, t1);
            std::function<void()> load_done;
            if (ops.load_async) load_done = ops.load_async(ws[j], l, fwd.cspan());
            else ops.load(ws[j], l, fwd.cspan());
            st.load_ms += ms(t1, clock::now());
            st.received += sizeof(Header) + want;
            // For forwarded frames (`world >= 3`), passing `load_done` into `sender.push` ensures `fwd` is not
            // recycled until both the local async load and the peer forward send have completed.
            st.send_wait_ms += sender.push(h, std::move(fwd), std::move(load_done));
            st.sent += sizeof(Header) + want;
        } else if (ops.load_async) {
            auto slab = acquire_recv_slab(want);
            if (want != 0U) link.receive(slab.span());
            auto t1 = clock::now();
            st.wait_ms += ms(t0, t1);
            auto done = ops.load_async(ws[j], l, slab.cspan());
            st.load_ms += ms(t1, clock::now());
            st.received += sizeof(Header) + want;
            if (done) recv_inflight.push_back(PendingRecv{std::move(slab), std::move(done)});
            else if (slab.capacity() != 0U) recv_pool.push_back(std::move(slab));
        } else {
            in.resize(want);
            if (want != 0U) link.receive(in.span());
            auto t1 = clock::now();
            st.wait_ms += ms(t0, t1);
            ops.load(ws[j], l, in.cspan());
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
                std::function<void()> ready;
                if (ops.save_async) ready = ops.save_async(ws[k], l, buf.span());
                else ops.save(ws[k], l, buf.span());
                st.save_ms += ms(t1, clock::now());
                Header h{kMagic, identity, static_cast<std::uint32_t>(k), l, n};
                st.send_wait_ms += sender.push(h, std::move(buf), std::move(ready));
                st.sent += sizeof(Header) + n;
            }
        }
        // Symmetric terminal handshake: each rank sends one terminal header (kCancelWindow or kDoneWindow)
        // and drains in-flight peer frames until the peer's terminal header arrives, so LinkMux::close()
        // leaves the shared transport aligned with zero unread bytes even on mid-prefill cancellation.
        const std::uint32_t terminal = (local_cancelled || peer_cancelled) ? kCancelWindow : kDoneWindow;
        st.send_wait_ms += sender.push(Header{kMagic, identity, terminal, 0U, 0U}, detail::Slab(alloc));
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
                if (want != 0U) link.receive(in.span());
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
            st.send_wait_ms += sender.push(Header{kMagic, identity, status, hop, 0U}, detail::Slab(alloc));
            Header h;
            link.receive(std::as_writable_bytes(std::span(&h, 1)));
            if (h.magic != kMagic || h.identity != identity || h.layer != hop || h.bytes != 0U ||
                (h.window != kCancelWindow && h.window != kDoneWindow))
                fail("window ring: bad peer status header during ring cancel propagation");
            if (h.window == kCancelWindow) peer_cancelled = true;
        }
        sender.finish();
        drain_recv();
        st.cancelled = local_cancelled || peer_cancelled;
    } catch (...) {
        try { link.abort("window ring stopped"); } catch (...) {}
        throw;
    }
    return st;
}

}  // namespace strix::pair::ring
