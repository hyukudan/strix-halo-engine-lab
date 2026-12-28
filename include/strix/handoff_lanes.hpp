#pragma once
// strix::handoff::Lanes: urgent-first scheduling and dual-lane direct rank-0 / rank-1 ingress over strix::handoff::Sender.
//
// Two operating modes (opt-in via Options):
//   1. Shared-egress urgent-first (default: group_gate = true, independent_feeders = false): several Sender sessions
//      leave through ONE egress link. Urgent pieces (data that gates the receiver's pipeline, e.g. layer-cut
//      activations) go to their Sender at once. Bulk pieces wait here and are handed to their Sender only while (a) no
//      urgent piece of ANY member is unreleased and (b) that member holds fewer than bulk_ahead_bytes of handed-but-
//      unreleased bulk.
//   2. Dual-lane / multi-rank direct ingress (Options::dual_lane(): group_gate = false, independent_feeders = true):
//      each destination rank gets its own independent feeder thread so rank-0 and rank-1 slices stream concurrently
//      across independent NICs / switch ports (2x aggregate ingress bandwidth) without cross-lane head-of-line blocking,
//      and replicated pieces can fan out directly via broadcast_bulk() / broadcast_urgent() without a rank-0 store-and-
//      forward relay hop.
//
// Scheduling only: piece bytes, headers and the per-session seq order the receiver checks are the Sender's. Release
// contract: every callback runs exactly once (by the Sender, or here when a queued bulk piece is dropped on abort).
// Identity pieces release after their last byte reached the socket; bp-v1 pieces after encoding (bound the encoded
// backlog with SenderOptions::max_queued_wire_bytes and the kernel backlog with SenderOptions::socket_buffer).
#include "strix/handoff.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace strix::handoff {

class Lanes {
public:
    struct Options {
        std::size_t bulk_ahead_bytes = std::size_t{4} << 20;  // per member; one piece always passes when nothing is ahead
        bool group_gate = true;          // false: bulk ignores unreleased urgent pieces (urgent still jumps the local queue)
        bool independent_feeders = false;  // true: one feeder thread per lane (concurrent dual-lane rank-0/rank-1 ingress)

        [[nodiscard]] static constexpr Options dual_lane(std::size_t ahead_bytes = std::size_t{8} << 20) noexcept {
            return {ahead_bytes, false, true};
        }
    };
    struct Stats {
        double bulk_held_s = 0;  // feeder time with bulk ready but held by an unreleased urgent piece
        std::uint64_t urgent_pieces = 0, bulk_pieces = 0, bulk_bytes = 0;
    };

    Lanes(std::vector<Sender*> senders, Options options) : s_(std::make_shared<State>()) {
        if (senders.empty()) throw std::invalid_argument("handoff lanes: no senders");
        for (const auto* sender : senders)
            if (!sender) throw std::invalid_argument("handoff lanes: null sender");
        s_->senders = std::move(senders);
        s_->opt = options;
        s_->queues.resize(s_->senders.size());
        s_->ahead.assign(s_->senders.size(), 0);
        for (auto* sender : s_->senders) sender->on_failure([weak = std::weak_ptr<State>(s_)](std::exception_ptr e) {
            if (auto s = weak.lock()) s->cancel(e);
        });
        try {
            if (s_->opt.independent_feeders && s_->senders.size() > 1) {
                feeders_.reserve(s_->senders.size());
                for (std::size_t dst = 0; dst < s_->senders.size(); ++dst)
                    feeders_.emplace_back([s = s_, dst = static_cast<unsigned>(dst)] { feed_lane(*s, s, dst); });
            } else {
                feeders_.emplace_back([s = s_] { feed(*s, s); });
            }
        } catch (...) {
            abort();
            join_feeders();
            throw;
        }
    }
    ~Lanes() { abort(); join_feeders(); }
    Lanes(const Lanes&) = delete;
    Lanes& operator=(const Lanes&) = delete;

    [[nodiscard]] std::size_t lane_count() const noexcept { return s_->senders.size(); }

    // On the caller's thread (Sender::submit may wait on its own max_pending_plain_bytes).
    void urgent(unsigned dst, const PieceHeader& header, std::span<const bp_codec::Region> regions,
                std::function<void()> release, bool identity = true) {
        ReleaseGuard guard{std::move(release)};
        auto& S = *s_;
        S.check_dst(dst);
        std::function<void()> done = [s = s_, fn = guard.fn]() mutable {
            if (fn) { try { fn(); } catch (...) {} }
            { std::lock_guard<std::mutex> g(s->m); --s->urgent_open; }
            s->cv.notify_all();
        };
        {
            std::lock_guard<std::mutex> g(S.m);
            if (S.error) std::rethrow_exception(S.error);
            if (S.stop) throw std::runtime_error("handoff lanes: urgent after abort");
            ++S.urgent_open; ++S.stats.urgent_pieces;
        }
        guard.fn = {};
        S.senders[dst]->submit(header, regions, std::move(done), identity);
    }
    void bulk(unsigned dst, const PieceHeader& header, std::vector<bp_codec::Region> regions, std::function<void()> release) {
        ReleaseGuard guard{std::move(release)};
        auto& S = *s_;
        S.check_dst(dst);
        std::unique_lock<std::mutex> g(S.m);
        if (S.error || S.stop) {
            const auto e = S.error;
            g.unlock();
            if (e) std::rethrow_exception(e);
            throw std::runtime_error("handoff lanes: bulk after abort");
        }
        S.queues[dst].push_back(Bulk{header, std::move(regions), std::move(guard.fn)});
        guard.fn = {};
        S.cv.notify_all();
    }
    // Direct replicated fan-out to ALL lanes concurrently (zero host copy; release runs once after all lanes finish).
    void broadcast_bulk(const PieceHeader& header, std::vector<bp_codec::Region> regions,
                        std::function<void()> release = {}) {
        const std::size_t n = s_->senders.size();
        if (n == 1) {
            bulk(0, header, std::move(regions), std::move(release));
            return;
        }
        auto shared = std::make_shared<SharedRelease>(n, std::move(release));
        std::size_t entered = 0;
        try {
            for (std::size_t dst = 0; dst < n; ++dst) {
                auto copy = (dst + 1 == n) ? std::move(regions) : regions;
                std::function<void()> cb = [shared] { shared->release_one(); };
                ++entered;
                bulk(static_cast<unsigned>(dst), header, std::move(copy), std::move(cb));
            }
        } catch (...) {
            for (std::size_t k = entered; k < n; ++k) shared->release_one();
            throw;
        }
    }
    void broadcast_urgent(const PieceHeader& header, std::span<const bp_codec::Region> regions,
                          std::function<void()> release = {}, bool identity = true) {
        const std::size_t n = s_->senders.size();
        if (n == 1) {
            urgent(0, header, regions, std::move(release), identity);
            return;
        }
        auto shared = std::make_shared<SharedRelease>(n, std::move(release));
        std::size_t entered = 0;
        try {
            for (std::size_t dst = 0; dst < n; ++dst) {
                std::function<void()> cb = [shared] { shared->release_one(); };
                ++entered;
                urgent(static_cast<unsigned>(dst), header, regions, std::move(cb), identity);
            }
        } catch (...) {
            for (std::size_t k = entered; k < n; ++k) shared->release_one();
            throw;
        }
    }
    // Every queued bulk piece handed to its Sender (call before Sender::finish; submit is then quiet).
    void drain() {
        auto& S = *s_;
        std::unique_lock<std::mutex> g(S.m);
        S.cv.wait(g, [&] { return S.error || S.stop || (S.handing == 0 && S.all_empty()); });
        if (S.error) {
            const auto error = S.error;
            g.unlock();
            // Never join from a Sender callback. Cancel and join here before borrowed storage can be reclaimed.
            for (auto* sender : S.senders) sender->abort("handoff lanes failed");
            join_feeders();
            std::rethrow_exception(error);
        }
        if (S.stop) throw std::runtime_error("handoff lanes: aborted");
    }
    // Drops queued bulk (its callbacks run here) and stops the feeder(s); pieces already handed belong to their Sender.
    void abort() noexcept {
        s_->cancel({});
    }
    [[nodiscard]] Stats stats() const { std::lock_guard<std::mutex> g(s_->m); return s_->stats; }

private:
    struct ReleaseGuard {
        std::function<void()> fn;
        ~ReleaseGuard() { if (fn) { try { fn(); } catch (...) {} } }
    };
    struct SharedRelease {
        std::atomic<std::size_t> remaining;
        std::function<void()> fn;
        SharedRelease(std::size_t count, std::function<void()> f) : remaining(count), fn(std::move(f)) {}
        void release_one() noexcept {
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1 && fn) {
                auto f = std::move(fn);
                fn = nullptr;
                try { f(); } catch (...) {}
            }
        }
    };
    struct Bulk {
        PieceHeader header;
        std::vector<bp_codec::Region> regions;
        std::function<void()> release;
    };
    // Shared with the release callbacks, which may run on a Sender thread after this object is gone.
    struct State {
        std::vector<Sender*> senders;
        Options opt;
        std::mutex m;
        std::condition_variable cv;
        std::vector<std::deque<Bulk>> queues;
        std::vector<std::size_t> ahead;
        unsigned urgent_open = 0, handing = 0, rr = 0;
        bool stop = false;
        std::exception_ptr error;
        Stats stats;
        void cancel(std::exception_ptr e) noexcept {
            std::vector<std::deque<Bulk>> dropped;
            {
                std::lock_guard<std::mutex> g(m);
                if (!error) error = e;
                stop = true;
                dropped.swap(queues);
            }
            cv.notify_all();
            for (auto& q : dropped) for (auto& b : q)
                if (b.release) { try { b.release(); } catch (...) {} }
        }
        void check_dst(unsigned dst) const { if (dst >= senders.size()) throw std::out_of_range("handoff lanes: destination"); }
        bool all_empty() const { for (const auto& q : queues) if (!q.empty()) return false; return true; }
        // Round robin over members with queued bulk and room ahead; -1 = none.
        int pick(bool advance) {
            const auto n = static_cast<unsigned>(queues.size());
            for (unsigned i = 0; i < n; ++i) {
                const unsigned d = (rr + i) % n;
                if (!queues[d].empty() && (ahead[d] == 0 || ahead[d] < opt.bulk_ahead_bytes)) {
                    if (advance) rr = d + 1;
                    return static_cast<int>(d);
                }
            }
            return -1;
        }
    };
    void join_feeders() noexcept {
        for (auto& t : feeders_)
            if (t.joinable()) t.join();
    }
    static void submit_bulk(State& S, const std::shared_ptr<State>& keep, unsigned dst, Bulk& b, std::size_t bytes) {
        try {
            S.senders[dst]->submit(b.header, b.regions, [s = keep, dst, bytes, fn = std::move(b.release)]() mutable {
                if (fn) fn();
                { std::lock_guard<std::mutex> g(s->m); s->ahead[dst] -= bytes; }
                s->cv.notify_all();
            }, false);
        } catch (...) {
            S.cancel(std::current_exception());
        }
        { std::lock_guard<std::mutex> g(S.m); --S.handing; }
        S.cv.notify_all();
    }
    static void feed(State& S, const std::shared_ptr<State>& keep) {
        for (;;) {
            Bulk b;
            unsigned dst = 0;
            std::size_t bytes = 0;
            {
                std::unique_lock<std::mutex> g(S.m);
                for (;;) {
                    if (S.stop || S.error) return;
                    const bool ready = S.pick(false) >= 0;
                    if (ready && (S.urgent_open == 0 || !S.opt.group_gate)) break;
                    const auto t0 = std::chrono::steady_clock::now();
                    S.cv.wait(g);
                    if (ready) S.stats.bulk_held_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                }
                dst = static_cast<unsigned>(S.pick(true));
                b = std::move(S.queues[dst].front());
                S.queues[dst].pop_front();
                for (const auto& r : b.regions) bytes += r.bytes;
                S.ahead[dst] += bytes;
                ++S.handing; ++S.stats.bulk_pieces; S.stats.bulk_bytes += bytes;
            }
            submit_bulk(S, keep, dst, b, bytes);
        }
    }
    static void feed_lane(State& S, const std::shared_ptr<State>& keep, unsigned dst) {
        for (;;) {
            Bulk b;
            std::size_t bytes = 0;
            {
                std::unique_lock<std::mutex> g(S.m);
                for (;;) {
                    if (S.stop || S.error) return;
                    const bool ready = !S.queues[dst].empty() &&
                                       (S.ahead[dst] == 0 || S.ahead[dst] < S.opt.bulk_ahead_bytes);
                    if (ready && (S.urgent_open == 0 || !S.opt.group_gate)) break;
                    const auto t0 = std::chrono::steady_clock::now();
                    S.cv.wait(g);
                    if (ready && S.opt.group_gate && S.urgent_open > 0)
                        S.stats.bulk_held_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                }
                b = std::move(S.queues[dst].front());
                S.queues[dst].pop_front();
                for (const auto& r : b.regions) bytes += r.bytes;
                S.ahead[dst] += bytes;
                ++S.handing; ++S.stats.bulk_pieces; S.stats.bulk_bytes += bytes;
            }
            submit_bulk(S, keep, dst, b, bytes);
        }
    }

    std::shared_ptr<State> s_;
    std::vector<std::thread> feeders_;
};

struct LaneGroupOptions {
    SenderOptions sender{};
    Lanes::Options lanes = Lanes::Options::dual_lane();
};

struct LaneGroupStats {
    std::vector<SenderStats> per_lane;
    Lanes::Stats lanes{};
    std::uint64_t total_pieces = 0;
    std::uint64_t total_plain_bytes = 0;
    std::uint64_t total_wire_bytes = 0;
    double wall_seconds = 0.0;
};

// Owns 1..N concurrently opened Sender sessions plus a Lanes scheduler for direct rank-0 / rank-1 ingress.
// Works seamlessly for single-lane (endpoints.size() == 1) and dual/multi-lane (endpoints.size() >= 2).
class LaneGroup {
public:
    LaneGroup(std::span<const Endpoint> endpoints, const Hello& base_hello, LaneGroupOptions options = {})
        : senders_(open_senders(endpoints, base_hello, options.sender)) {
        std::vector<Sender*> raw;
        raw.reserve(senders_.size());
        for (auto& s : senders_) raw.push_back(s.get());
        lanes_ = std::make_unique<Lanes>(std::move(raw), options.lanes);
    }
    ~LaneGroup() {
        if (!finished_) abort("lane group destroyed before finish()");
    }
    LaneGroup(const LaneGroup&) = delete;
    LaneGroup& operator=(const LaneGroup&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return senders_.size(); }
    [[nodiscard]] Sender& sender(std::size_t lane) { return *senders_.at(lane); }
    [[nodiscard]] const Sender& sender(std::size_t lane) const { return *senders_.at(lane); }
    [[nodiscard]] Lanes& lanes() noexcept { return *lanes_; }

    void submit_slice(unsigned rank, const PieceHeader& header, std::vector<bp_codec::Region> regions,
                      std::function<void()> release = {}) {
        lanes_->bulk(rank, header, std::move(regions), std::move(release));
    }
    void submit_slice(unsigned rank, const PieceHeader& header, std::vector<std::uint8_t> bytes,
                      std::uint32_t width = 1) {
        auto owned = std::make_shared<std::vector<std::uint8_t>>(std::move(bytes));
        std::vector<bp_codec::Region> regs{{owned->data(), owned->size(), width}};
        lanes_->bulk(rank, header, std::move(regs), [owned]() mutable { owned.reset(); });
    }
    void submit_urgent(unsigned rank, const PieceHeader& header, std::span<const bp_codec::Region> regions,
                       std::function<void()> release = {}, bool identity = true) {
        lanes_->urgent(rank, header, regions, std::move(release), identity);
    }
    void broadcast(const PieceHeader& header, std::vector<bp_codec::Region> regions,
                   std::function<void()> release = {}) {
        lanes_->broadcast_bulk(header, std::move(regions), std::move(release));
    }
    void broadcast(const PieceHeader& header, std::vector<std::uint8_t> bytes, std::uint32_t width = 1) {
        auto owned = std::make_shared<std::vector<std::uint8_t>>(std::move(bytes));
        std::vector<bp_codec::Region> regs{{owned->data(), owned->size(), width}};
        lanes_->broadcast_bulk(header, std::move(regs), [owned]() mutable { owned.reset(); });
    }
    void broadcast_urgent(const PieceHeader& header, std::span<const bp_codec::Region> regions,
                          std::function<void()> release = {}, bool identity = true) {
        lanes_->broadcast_urgent(header, regions, std::move(release), identity);
    }

    std::vector<Reply> finish() {
        if (finished_) throw std::logic_error("handoff lane group: finish() twice");
        finished_ = true;
        lanes_->drain();
        return finish_senders(senders_);
    }
    void abort(std::string_view why) noexcept {
        if (lanes_) lanes_->abort();
        for (auto& s : senders_)
            if (s) s->abort(why);
    }
    [[nodiscard]] LaneGroupStats stats() const {
        LaneGroupStats out;
        out.per_lane.reserve(senders_.size());
        if (lanes_) out.lanes = lanes_->stats();
        double min_first = -1.0, max_last = -1.0;
        for (const auto& s : senders_) {
            const auto st = s->stats();
            out.total_pieces += st.pieces;
            out.total_plain_bytes += st.plain_bytes;
            out.total_wire_bytes += st.wire_bytes;
            if (st.first_byte >= 0.0 && (min_first < 0.0 || st.first_byte < min_first)) min_first = st.first_byte;
            if (st.last_byte >= 0.0 && st.last_byte > max_last) max_last = st.last_byte;
            out.per_lane.push_back(st);
        }
        if (min_first >= 0.0 && max_last >= min_first) out.wall_seconds = max_last - min_first;
        return out;
    }

private:
    // Order matters: lanes_ must be destroyed before senders_ so feeders never dereference destroyed Senders.
    std::vector<std::unique_ptr<Sender>> senders_;
    std::unique_ptr<Lanes> lanes_;
    bool finished_ = false;
};

}  // namespace strix::handoff
