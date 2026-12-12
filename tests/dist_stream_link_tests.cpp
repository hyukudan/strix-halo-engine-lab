// Host tests of the per-stream integrity of the USB4 host transport (src/dist_stream_link.hpp): two ranks talk through
// a relay that cuts each direction into 4 KiB frames and can drop, damage or duplicate them, the way the link below the
// streams loses a frame. Invariant: every message arrives bit-exact or the transport fails with a named error; no
// silent corruption, no stall past the loss clock.
#include "strix/dist/communicator.hpp"
#include "strix/dist/host_copy.hpp"
#include "strix/dist/transport.hpp"
#include "strix/pair/replicated_state.hpp"
#include "strix/levers.hpp"

#include "dist_stream_link.hpp"

#include <fcntl.h>
#include <poll.h>
#include <pty.h>
#include <sys/socket.h>
#include <termios.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <exception>
#include <span>
#include <thread>
#include <vector>

namespace dist = strix::dist;
namespace pair = strix::pair;

namespace strix::dist {
// The CPU stub's device memory is host memory (the transport file links the mapped-host copy hook).
void enqueue_host_d2h_copy(void* mapped_host, const void* device, std::size_t bytes, hipStream_t) {
    std::memcpy(mapped_host, device, bytes);
}
// The route calibration's load kernel (STRIX_DIST_ROUTE=auto_loaded) has no host form: nothing to read here.
void enqueue_read_test(const void*, void*, std::size_t, int, unsigned, void*, hipStream_t) {}
}  // namespace strix::dist

namespace {

int failures = 0;
void require(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// What the relay does with the frame that holds byte `offset` of one direction.
struct Fault {
    enum Kind { none, drop, damage, duplicate, drop_from } kind = none;
    std::uint64_t offset = 0;
    int direction = 0;  // 0: rank 0 -> rank 1, 1: rank 1 -> rank 0
    std::size_t stream = 0;
};

// One stream: rank 0 end, rank 1 end, and two relay threads (one per direction) in between.
struct RelayStream {
    int rank_fd[2] = {-1, -1};
    int relay_fd[2] = {-1, -1};
    std::thread pump[2];
    std::atomic<bool> stop{false};
    std::atomic<int> faults_done{0};

    ~RelayStream() {
        for (const int fd : rank_fd) if (fd >= 0) ::close(fd);
        for (const int fd : relay_fd) if (fd >= 0) ::close(fd);
    }
};

class Relay {
public:
    Relay(std::size_t streams, std::vector<Fault> faults, bool character_stream) : faults_(std::move(faults)) {
        for (std::size_t s = 0; s < streams; ++s) {
            auto rs = std::make_unique<RelayStream>();
            for (int r = 0; r < 2; ++r) {
                if (character_stream) {
                    if (::openpty(&rs->relay_fd[r], &rs->rank_fd[r], nullptr, nullptr, nullptr) < 0)
                        throw std::runtime_error("openpty");
                    termios raw{};
                    if (::tcgetattr(rs->rank_fd[r], &raw) < 0) throw std::runtime_error("read PTY settings");
                    ::cfmakeraw(&raw);
                    if (::tcsetattr(rs->rank_fd[r], TCSANOW, &raw) < 0) throw std::runtime_error("set raw PTY settings");
                } else {
                    int sv[2];
                    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) throw std::runtime_error("socketpair");
                    rs->rank_fd[r] = sv[0];
                    rs->relay_fd[r] = sv[1];
                }
                const int fd = rs->relay_fd[r];
                const int flags = ::fcntl(fd, F_GETFL);
                if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0)
                    throw std::runtime_error("set relay descriptor nonblocking");
            }
            streams_.push_back(std::move(rs));
        }
        for (std::size_t s = 0; s < streams_.size(); ++s)
            for (int dir = 0; dir < 2; ++dir) streams_[s]->pump[dir] = std::thread([this, s, dir] { run(s, dir); });
    }
    ~Relay() {
        for (auto& rs : streams_) rs->stop = true;
        for (auto& rs : streams_)
            for (auto& t : rs->pump)
                if (t.joinable()) t.join();
    }
    std::vector<int> fds(int rank) const {
        std::vector<int> out;
        for (const auto& rs : streams_) out.push_back(rs->rank_fd[rank]);
        return out;
    }
    int applied() const {
        int n = 0;
        for (const auto& rs : streams_) n += rs->faults_done.load();
        return n;
    }

private:
    static bool wait_ready(const RelayStream& stream, int fd, short events) {
        // The test owns the stop flag. A peer close or a denied shutdown must not strand a pump.
        while (!stream.stop) {
            pollfd p{fd, events, 0};
            const int ready = ::poll(&p, 1, 10);
            if (ready > 0) return true;
            if (ready < 0 && errno != EINTR) return false;
        }
        return false;
    }

    void run(std::size_t s, int dir) {
        auto& rs = *streams_[s];
        const int from = rs.relay_fd[dir], to = rs.relay_fd[1 - dir];
        std::vector<char> frame(4096);
        std::uint64_t at = 0;
        bool dropping = false;
        while (wait_ready(rs, from, POLLIN)) {
            const auto n = ::read(from, frame.data(), frame.size());
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (n <= 0) break;
            const auto len = static_cast<std::uint64_t>(n);
            bool drop = dropping, twice = false;
            for (const auto& f : faults_) {
                if (f.stream != s || f.direction != dir || f.offset < at || f.offset >= at + len) continue;
                rs.faults_done.fetch_add(1);
                if (f.kind == Fault::drop) drop = true;
                if (f.kind == Fault::drop_from) drop = dropping = true;
                if (f.kind == Fault::damage) frame[static_cast<std::size_t>(f.offset - at)] ^= 0x5a;
                if (f.kind == Fault::duplicate) twice = true;
            }
            at += len;
            if (drop) continue;
            for (int copy = 0; copy < (twice ? 2 : 1); ++copy) {
                std::size_t done = 0;
                while (done < len) {
                    if (!wait_ready(rs, to, POLLOUT)) return;
                    const auto w = ::write(to, frame.data() + done, static_cast<std::size_t>(len) - done);
                    if (w < 0 && (errno == EINTR || errno == EAGAIN)) continue;
                    if (w <= 0) return;
                    done += static_cast<std::size_t>(w);
                }
            }
        }
    }
    std::vector<Fault> faults_;
    std::vector<std::unique_ptr<RelayStream>> streams_;
};

std::vector<std::byte> pattern(std::size_t size, unsigned seed) {
    std::vector<std::byte> v(size);
    std::uint32_t x = seed * 2654435761U + 1U;
    for (auto& b : v) {
        x ^= x << 13U;
        x ^= x >> 17U;
        x ^= x << 5U;
        b = static_cast<std::byte>(x & 0xffU);
    }
    return v;
}

using Step = std::function<void(dist::Transport&, int rank)>;

// Runs both ranks over a relay; returns the error text of each rank ("" when it finished).
std::array<std::string, 2> run_pair(std::size_t streams, std::vector<Fault> faults, const Step& step, std::string* state0 = nullptr,
                                    std::chrono::milliseconds timeout = std::chrono::milliseconds(8000),
                                    bool character_stream = false) {
    Relay relay(streams, std::move(faults), character_stream);
    std::array<std::string, 2> errors;
    std::array<std::unique_ptr<dist::Transport>, 2> t;
    std::vector<std::string> names;
    std::vector<std::uint32_t> weights;
    for (std::size_t s = 0; s < streams; ++s) {
        names.push_back("s" + std::to_string(s));
        weights.push_back(1U);
    }
    for (int r = 0; r < 2; ++r) {
        std::vector<int> fds;
        for (const int fd : relay.fds(r)) fds.push_back(::dup(fd));
        t[static_cast<std::size_t>(r)] = dist::usb4_host_descriptors(fds, names, weights, 4096, timeout);
    }
    std::thread ranks[2];
    for (int r = 0; r < 2; ++r)
        ranks[r] = std::thread([&, r] {
            try {
                step(*t[static_cast<std::size_t>(r)], r);
            } catch (const std::exception& e) {
                errors[static_cast<std::size_t>(r)] = e.what();
                t[static_cast<std::size_t>(r)]->abort(e.what());
            }
        });
    for (auto& th : ranks) th.join();
    if (state0) *state0 = t[0]->state() + " | " + t[1]->state();
    t[0].reset();
    t[1].reset();
    return errors;
}

// Both directions, sizes on both paths (eager up to 64 KiB, stream threads above), exchange and one-way.
void traffic(dist::Transport& t, int rank, int rounds, bool* bad) {
    const std::size_t sizes[] = {1, 100, 4096, 65536, 65537, 300 * 1024, 1 << 20, (5 << 20) + 3};
    unsigned seed = 1;
    for (int round = 0; round < rounds; ++round)
        for (const auto size : sizes) {
            const auto a = pattern(size, seed), b = pattern(size, seed + 1000U);
            ++seed;
            std::vector<std::byte> in(size);
            t.exchange(rank == 0 ? a : b, in);
            if (in != (rank == 0 ? b : a)) *bad = true;
            if (rank == 0) t.send(a);
            else {
                t.receive(in);
                if (in != a) *bad = true;
            }
            if (rank == 1) t.send(b);
            else {
                t.receive(in);
                if (in != b) *bad = true;
            }
        }
}

void test_unit_format() {
    dist::link::Unit u;
    u.kind = dist::link::kind_data;
    u.seq = 7;
    u.message = 100;
    u.offset = 50;
    u.size = 50;
    u = dist::link::sealed(u);
    require(dist::link::valid(u), "a sealed DATA unit is valid");
    auto bent = u;
    bent.seq ^= 1U;
    require(!dist::link::valid(bent), "one flipped bit in the header is refused");
    auto past = u;
    past.size = 51;
    past = dist::link::sealed(past);
    require(!dist::link::valid(past), "a piece past its message end is refused");

    dist::link::Unit notice;
    notice.kind = dist::link::kind_abort;
    notice.flags = pair::encode_failure({1U, pair::FailureReason::worker});
    require(dist::link::valid(dist::link::sealed(notice)), "rank failure is a valid control unit");
    notice.size = 1U;
    require(!dist::link::valid(dist::link::sealed(notice)), "failure control cannot carry a payload");
    notice.size = 0U;
    notice.flags = 0x10000U;
    require(!dist::link::valid(dist::link::sealed(notice)), "failure control rejects unknown codes");
}

void test_pair_abort() {
    // The USB4 driver exposes character devices. A raw PTY exercises that
    // notice path while preserving the real descriptors, relay and frame checks.
    constexpr pair::Failure failure{1U, pair::FailureReason::worker};
    std::array<std::optional<pair::Failure>, 2> seen;
    const auto errors = run_pair(1, {}, [&](dist::Transport& t, int rank) {
        if (rank == 1) {
            t.abort_pair(failure, "fixture failure");
            seen[1] = t.pair_failure();
            return;
        }
        std::array<std::byte, 128> bytes{};
        try {
            t.receive(bytes);
        } catch (...) {
            seen[0] = t.pair_failure();
            throw;
        }
    }, nullptr, std::chrono::seconds(8), true);
    require(seen[0] == failure && seen[1] == failure, "both ranks keep the same failure reason");
    require(errors[0].find("peer rank 1 aborted: worker") != std::string::npos && errors[1].empty(),
            "the failed collective surfaces the notice: " + errors[0] + " / " + errors[1]);
}

void test_exchange_callback_failure() {
    // The socketpair stands in for the USB4 device descriptors, whose writes never raise SIGPIPE: a write after the
    // peer closed must fail with EPIPE here as well, not end the process.
    std::signal(SIGPIPE, SIG_IGN);
    for (const std::size_t size : {1024U, 512U << 10U}) {
        // Give the transports ownership of the sockets. The relay fixture retains
        // duplicate descriptors and cannot model the peer observing close here.
        int sockets[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) throw std::runtime_error("socketpair");
        auto local = dist::usb4_host_descriptors({sockets[0]}, {"local"}, {1U}, 0, std::chrono::milliseconds(1000));
        auto peer = dist::usb4_host_descriptors({sockets[1]}, {"peer"}, {1U}, 0, std::chrono::milliseconds(1000));
        std::string peer_error;
        std::jthread receiver([&] {
            try {
                const std::vector<std::byte> out(size);
                std::vector<std::byte> in(size);
                peer->exchange(out, in);
                // The first exchange may arrive before the local callback fails.
                std::array<std::byte, 1> next{};
                peer->receive(next);
            } catch (const std::exception& error) {
                peer_error = error.what();
            }
        });
        std::string local_error;
        try {
            const std::vector<std::byte> out(size);
            std::vector<std::byte> in(size);
            local->exchange_overlapped(out, in,
                [](void*) { throw std::runtime_error("fixture callback failed"); }, nullptr);
        } catch (const std::exception& error) {
            local_error = error.what();
        }
        receiver.join();
        require(local_error.find("exchange") != std::string::npos && !peer_error.empty() &&
                peer_error.find("timed out") == std::string::npos,
                "callback failure cancels both ranks: " + local_error + " / " + peer_error);
    }
}

void test_threaded_worker_deadline() {
    // Keep a raw reader making progress without completing its borrowed span.
    // Its per-I/O clock keeps resetting, so only the outer worker deadline can
    // cancel the transaction and retire the reader.
    int sockets[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) throw std::runtime_error("socketpair");
    ::setenv("STRIX_DIST_USB4_INTEGRITY", "0", 1);
    auto local = dist::usb4_host_descriptors({sockets[0]}, {"local"}, {1U}, 0, std::chrono::milliseconds(200));
    ::unsetenv("STRIX_DIST_USB4_INTEGRITY");
    const int flags = ::fcntl(sockets[1], F_GETFL);
    if (flags < 0 || ::fcntl(sockets[1], F_SETFL, flags | O_NONBLOCK) < 0)
        throw std::runtime_error("non-blocking socketpair");
    auto receive = pattern(8U << 20U, 1);
    std::jthread peer([fd = sockets[1]](std::stop_token stop) {
        std::array<std::byte, 1024> piece{};
        while (!stop.stop_requested()) {
            if (::write(fd, piece.data(), piece.size()) < 0 && errno != EAGAIN && errno != EINTR) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ::close(fd);
    });
    const auto start = std::chrono::steady_clock::now();
    std::string error;
    try {
        local->receive(receive);
    } catch (const std::exception& e) {
        error = e.what();
    }
    peer.request_stop();
    require(error.find("USB4 stream worker timed out") != std::string::npos &&
            std::chrono::steady_clock::now() - start < std::chrono::seconds(5),
            "threaded receive aborts at the worker deadline: " + error);
    try {
        std::array<std::byte, 1> next{};
        local->receive(next);
        require(false, "threaded receive must poison the transport");
    } catch (const std::exception& e) {
        require(std::string_view(e.what()).find("unusable after an earlier stream failure") != std::string_view::npos,
                "threaded receive preserves the abort");
    }
}

void test_replicated_state_digest() {
    constexpr auto plan = 0x584d4c47ULL;
    static_assert(pair::replicated_state_plan(plan, false) == plan);
    static_assert(pair::replicated_state_plan(plan, true) != plan);
    for (const bool diverged : {false, true}) {
        std::array<bool, 2> equal{};
        std::string link_state;
        const auto errors = run_pair(1, {}, [&](dist::Transport& transport, int rank) {
            auto state = pattern(16U << 10U, 5);
            if (diverged && rank == 1) state[1024] ^= std::byte{1};
            const auto digest = pair::replicated_state_digest(state);
            equal[static_cast<std::size_t>(rank)] = pair::exchange_matching_state_digest(
                digest, [&](auto out, auto in) { transport.exchange(out, in); });
        }, &link_state);
        require(errors[0].empty() && errors[1].empty() &&
                link_state.find("usb4 integrity: clean") != std::string::npos,
                "replicated-state witness has valid wire CRCs");
        require(equal[0] == !diverged && equal[1] == !diverged,
                "both ranks agree on the replicated-state comparison");
    }
}

// One fault in one direction of one stream at a byte offset of that direction's stream; the traffic must still match.
void test_repaired(const char* what, Fault fault) {
    std::array<bool, 2> bad{};
    std::string state;
    const auto t0 = std::chrono::steady_clock::now();
    const auto errors = run_pair(2, {fault}, [&](dist::Transport& t, int r) { traffic(t, r, 1, &bad[static_cast<std::size_t>(r)]); }, &state);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    require(errors[0].empty() && errors[1].empty(), std::string(what) + ": " + errors[0] + " / " + errors[1]);
    require(!bad[0] && !bad[1], std::string(what) + ": bytes equal");
    require(state.find("REPAIRED") != std::string::npos, std::string(what) + ": the repair is counted: " + state);
    std::printf("  %-34s %5lld ms  %s\n", what, static_cast<long long>(ms), state.substr(state.find("usb4 integrity")).substr(0, 160).c_str());
}

void test_native_injection(dist::Usb4IntegrityFault fault) {
    std::string state;
    const auto errors = run_pair(2, {}, [&](dist::Transport& transport, int rank) {
        const auto mine = pattern(1U << 20, static_cast<unsigned>(rank));
        const auto expected = pattern(mine.size(), static_cast<unsigned>(1 - rank));
        std::vector<std::byte> peer(mine.size());
        if (rank == 0) dist::arm_usb4_integrity_fault(transport, fault);
        transport.exchange(mine, peer);
        if (peer != expected || (rank == 0 && dist::usb4_integrity_fault_pending(transport)))
            throw std::runtime_error("native injection must repair the original bytes");
        transport.exchange(mine, peer);
        if (peer != expected) throw std::runtime_error("native injection must leave the next exchange clean");
    }, &state);
    require(errors[0].empty() && errors[1].empty(), "native injection: " + errors[0] + " / " + errors[1]);
    require(state.find("REPAIRED") != std::string::npos, "native injection: the repair is counted: " + state);
}

// The eager loop's poll ownership (Link::claim_poll / end_poll, used by Usb4HostTransport::eager_links): while one
// thread owns the poll of a descriptor, another thread's progress pass (a writer, need_rx = false) must not take
// the input that thread waits for; without the claim it does, and the poller would then sleep a whole poll slice
// on an empty descriptor (the lost wake-up). Deterministic: two links on one socket pair, no relay.
void test_eager_poll_ownership() {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) throw std::runtime_error("socketpair");
    for (const int fd : sv) {
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) throw std::runtime_error("non-blocking socketpair");
    }
    {
        dist::link::Options options;
        options.timeout = std::chrono::milliseconds(4000);
        dist::link::Link a(sv[0], "a", options), b(sv[1], "b", options);
        const auto readable = [&] { pollfd p{sv[1], POLLIN, 0}; return ::poll(&p, 1, 0) == 1; };
        const auto message = pattern(16, 41U);
        // Without a claim a writer's pass takes the input (this is what left an eager poller asleep).
        std::vector<std::byte> first(message.size());
        b.begin_receive(first);
        a.send(message);
        require(readable(), "poll ownership: the message waits on the descriptor");
        for (int pass = 0; pass < 100 && !b.received(); ++pass) (void)b.progress(false);
        require(b.received() && first == message, "poll ownership: an unclaimed descriptor is pumped by any thread");
        // With the claim held, the writer's pass leaves the input for the poller.
        std::vector<std::byte> second(message.size());
        b.begin_receive(second);
        const auto seen = b.news();
        require(b.claim_poll(seen) == dist::link::Link::PollClaim::claimed, "poll ownership: the first claim owns the poll");
        require(b.claim_poll(b.news()) == dist::link::Link::PollClaim::other, "poll ownership: a second claim is refused");
        a.send(message);
        for (int pass = 0; pass < 5; ++pass) (void)b.progress(false);
        require(!b.received() && readable(), "poll ownership: a writer's pass does not take the poller's input");
        b.end_poll();
        require(b.news() != seen, "poll ownership: releasing the poll is news for the waiters");
        require(b.claim_poll(seen) == dist::link::Link::PollClaim::changed, "poll ownership: a stale view must not sleep");
        for (int pass = 0; pass < 100 && !b.received(); ++pass)
            if (!b.progress(true)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(b.received() && second == message, "poll ownership: the poller takes its input after the release");
    }
    ::close(sv[0]);
    ::close(sv[1]);
}

// Concurrent eager traffic on one stream per rank (a mux reader and its senders): one thread receives small pings
// while another thread of the same rank sends small messages. Every byte arrives, nothing stalls; the worst ping
// latency is printed (a lost wake-up costs a whole 20 ms poll slice).
void test_concurrent_eager() {
    constexpr int pings = 300, chatter = 600;
    std::atomic<long long> worst_us{0};
    std::array<bool, 2> bad{};
    const auto errors = run_pair(1, {}, [&](dist::Transport& t, int r) {
        std::exception_ptr failed;
        std::thread side([&] {
            try {
                if (r == 0) {  // rank 0 writer: chatter to rank 1 while its reader waits for pings
                    for (int i = 0; i < chatter; ++i) {
                        t.send(pattern(64, static_cast<unsigned>(i)));
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                    }
                } else {  // rank 1 pinger: a timestamp per ping
                    for (int i = 0; i < pings; ++i) {
                        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
                        std::array<long long, 2> ping{static_cast<long long>(i), static_cast<long long>(stamp)};
                        t.send(std::as_bytes(std::span(ping)));
                        std::this_thread::sleep_for(std::chrono::microseconds(700));
                    }
                }
            } catch (...) { failed = std::current_exception(); }
        });
        if (r == 0) {  // rank 0 reader
            for (int i = 0; i < pings; ++i) {
                std::array<long long, 2> ping{};
                t.receive(std::as_writable_bytes(std::span(ping)));
                const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
                if (ping[0] != i) bad[0] = true;
                const auto us = static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::duration(now - ping[1])).count());
                if (us > worst_us.load()) worst_us.store(us);
            }
        } else {  // rank 1 drain of the chatter
            std::vector<std::byte> in(64);
            for (int i = 0; i < chatter; ++i) {
                t.receive(in);
                if (in != pattern(64, static_cast<unsigned>(i))) bad[1] = true;
            }
        }
        side.join();
        if (failed) std::rethrow_exception(failed);
    });
    require(errors[0].empty() && errors[1].empty(), "concurrent eager: " + errors[0] + " / " + errors[1]);
    require(!bad[0] && !bad[1], "concurrent eager: every message in order and intact");
    std::printf("  concurrent eager: %d pings beside %d sends, worst ping latency %.3f ms\n", pings, chatter,
        static_cast<double>(worst_us.load()) / 1000.0);
}

// Both ranks send before either receives (each part larger than the eager limit, within what the streams buffer, as
// the raw transport needs too): no deadlock, the acknowledgement wait lingers and keeps a copy.
void test_symmetric_sends() {
    std::array<bool, 2> bad{};
    const auto errors = run_pair(2, {}, [&](dist::Transport& t, int r) {
        const auto mine = pattern(150000, static_cast<unsigned>(10 + r)), theirs = pattern(150000, static_cast<unsigned>(11 - r));
        std::vector<std::byte> in(mine.size());
        t.send(mine);
        t.receive(in);
        if (in != theirs) bad[static_cast<std::size_t>(r)] = true;
    });
    require(errors[0].empty() && errors[1].empty(), "symmetric sends: " + errors[0] + " / " + errors[1]);
    require(!bad[0] && !bad[1], "symmetric sends: bytes equal");
}

// A direction that loses everything from some point: a named hard error on a bounded clock, never a silent result.
void test_dead_direction() {
    const auto t0 = std::chrono::steady_clock::now();
    const auto errors = run_pair(1, {{Fault::drop_from, 200000, 0, 0}}, [&](dist::Transport& t, int r) {
        bool bad = false;
        traffic(t, r, 1, &bad);
        if (bad) throw std::runtime_error("silent corruption");
    }, nullptr, std::chrono::milliseconds(4000));
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    require(!errors[0].empty() || !errors[1].empty(), "dead direction fails");
    require(errors[0].find("silent") == std::string::npos && errors[1].find("silent") == std::string::npos, "dead direction: no silent corruption");
    require(ms < 20000, "dead direction fails within the bounded clock (" + std::to_string(ms) + " ms)");
    std::printf("  dead direction: %lld ms: %s | %s\n", static_cast<long long>(ms), errors[0].substr(0, 140).c_str(), errors[1].substr(0, 140).c_str());
}

// Sets (or, with a null value, unsets) a variable for a scope and restores what was there before: the suite runs once
// under the defaults (small messages without a copy, eager ownership) and once under their off switches.
struct EnvScope {
    std::string name;
    std::optional<std::string> before;
    EnvScope(const char* variable, const char* value) : name(variable) {
        if (const char* old = std::getenv(variable)) before = old;
        if (value) ::setenv(variable, value, 1);
        else ::unsetenv(variable);
    }
    ~EnvScope() {
        if (before) ::setenv(name.c_str(), before->c_str(), 1);
        else ::unsetenv(name.c_str());
    }
    EnvScope(const EnvScope&) = delete;
    EnvScope& operator=(const EnvScope&) = delete;
};

void test_clean() {
    // The fault cases accelerate recovery. A descheduled relay can cross
    // those deadlines on a clean socket, so check clean traffic with the
    // production clocks and restore the short clocks for fault injection.
    const EnvScope loss("STRIX_DIST_USB4_LOSS_MS", nullptr);
    const EnvScope ack("STRIX_DIST_USB4_ACK_MS", nullptr);
    std::array<bool, 2> bad{};
    std::string state;
    const auto errors = run_pair(2, {}, [&](dist::Transport& t, int r) { traffic(t, r, 2, &bad[static_cast<std::size_t>(r)]); }, &state);
    require(errors[0].empty() && errors[1].empty(), "clean run: " + errors[0] + " / " + errors[1]);
    require(!bad[0] && !bad[1], "clean run: bytes equal");
    require(state.find("usb4 integrity: clean") != std::string::npos && state.find("REPAIRED") == std::string::npos,
            "clean run reports clean: " + state);
}

void test_setup_exceptions() {
    const EnvScope integrity("STRIX_DIST_USB4_INTEGRITY", "1");
    const auto attempt = [](const char* name, const char* value, bool valid) {
        const EnvScope setting(name, value);
        int fds[2]{};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) throw std::runtime_error("socketpair");
        bool opened = false;
        try {
            auto transport = dist::usb4_host_descriptors({fds[0]}, {"local"}, {1U}, 0, std::chrono::milliseconds(200));
            opened = transport->verifies_delivery();
        } catch (const std::exception&) {}
        require(opened == valid, std::string("setup option ") + name + "=" + value);
        require(::fcntl(fds[0], F_GETFD) < 0 && errno == EBADF, "setup must close owned FD");
        ::close(fds[1]);
    };
    for (const char* bad : {"-1", "x", "32z", "9999999999999999999999999"})
        attempt("STRIX_DIST_USB4_EAGER", bad, false);
    for (const char* bad : {"-1", "1,", "0,1", "999999", "1x"})
        attempt("STRIX_DIST_USB4_READ_CPUS", bad, false);
    attempt("STRIX_DIST_USB4_TIMEOUT_MS", "-1", false);
    attempt("STRIX_XPORT_SMALL_SPIN", "bogus", false);
    attempt("STRIX_XPORT_SMALL_SPIN", "auto", true);
}

// STRIX_DIST_USB4_SMALL_RESEND=0 (the default; `value` null runs it unset): damage in a small message sent without a
// copy is detected and named, not delivered.
void test_small_damage(const char* value = "0") {
    const EnvScope small("STRIX_DIST_USB4_SMALL_RESEND", value);
    std::array<bool, 2> bad{};
    const auto errors = run_pair(1, {{Fault::damage, 64 + 500, 0, 0}}, [&](dist::Transport& t, int r) {
        const auto a = pattern(1000, 5), b = pattern(1000, 6);
        std::vector<std::byte> in(1000);
        t.exchange(r == 0 ? a : b, in);
        if (in != (r == 0 ? b : a)) bad[static_cast<std::size_t>(r)] = true;
    }, nullptr, std::chrono::milliseconds(4000));
    require(!bad[0] && !bad[1], "small damage: never delivered silently");
    const bool named = errors[0].find("not repairable") != std::string::npos || errors[1].find("not repairable") != std::string::npos;
    require(named, "small damage: named as not repairable: " + errors[0] + " / " + errors[1]);
}

// Size disagreement between the ranks is a named error (the peer's size is in the unit).
void test_size_mismatch() {
    const auto errors = run_pair(1, {}, [&](dist::Transport& t, int r) {
        if (r == 0) t.send(pattern(200000, 1));
        else {
            std::vector<std::byte> in(100000);
            t.receive(in);
        }
    }, nullptr, std::chrono::milliseconds(3000));
    require(errors[1].find("size mismatch") != std::string::npos, "size mismatch named: " + errors[1]);
}

// Random faults (kinds, directions, streams, offsets) over two rounds of traffic on four streams: every run either
// delivers every byte exactly or fails by name (here: always repaired, a handful of faults never exhausts the resends).
// repair = false is the default small-message contract (STRIX_DIST_USB4_SMALL_RESEND=0: no copy, no resend): a fault that
// lands in a small unit may stop the run, by name; it never delivers a wrong byte.
void test_random(unsigned seed, bool repair = true) {
    std::uint32_t x = seed * 747796405U + 2891336453U;
    const auto next = [&] {
        x ^= x << 13U;
        x ^= x >> 17U;
        x ^= x << 5U;
        return x;
    };
    std::vector<Fault> faults;
    for (int i = 0; i < 4; ++i) {
        Fault f;
        f.kind = static_cast<Fault::Kind>(1U + next() % 3U);
        f.direction = static_cast<int>(next() % 2U);
        f.stream = next() % 4U;
        f.offset = next() % 3000000U;
        faults.push_back(f);
    }
    std::array<bool, 2> bad{};
    std::string state;
    const auto errors = run_pair(4, faults, [&](dist::Transport& t, int r) { traffic(t, r, 2, &bad[static_cast<std::size_t>(r)]); }, &state);
    if (repair) require(errors[0].empty() && errors[1].empty(), "random seed " + std::to_string(seed) + ": " + errors[0] + " / " + errors[1]);
    require(!bad[0] && !bad[1], "random seed " + std::to_string(seed) + (repair ? ": bytes equal" : " (small messages not resent): bytes equal"));
}

// ---- CRC-32C folding: the digest of a run from the digests of its parts ----
void test_crc_fold() {
    std::uint32_t x = 0x9e3779b9U;
    const auto next = [&] {
        x ^= x << 13U;
        x ^= x >> 17U;
        x ^= x << 5U;
        return x;
    };
    bool multiply = true, shift = true;
    for (int i = 0; i < 20000; ++i) {
        const auto a = next(), b = next();
        multiply = multiply && dist::link::gf_multiply(a, b) == strix::xport::crc32c_multiply(a, b);
    }
    for (const std::uint64_t n : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{63}, std::uint64_t{64}, std::uint64_t{4096}, std::uint64_t{262144},
                                  std::uint64_t{4194304 + 128}, (std::uint64_t{1} << 40U) + 12345U})
        shift = shift && dist::link::crc_shift(n) == strix::xport::crc32c_shift(n);
    require(multiply, "crc fold: the carry-less multiply equals the reference bit loop");
    require(shift, "crc fold: the shift factors equal the reference");
    // Any cut of a buffer into parts (empty parts too): the fold equals one pass over the whole.
    const auto data = pattern((3U << 20) + 777U, 99U);
    bool concat = true;
    for (int round = 0; round < 40; ++round) {
        const std::size_t parts = 1U + next() % 8U;
        std::vector<std::size_t> sizes(parts, 0U);
        std::size_t left = round == 0 ? data.size() : 1U + next() % data.size();
        const std::size_t total = left;
        for (std::size_t k = 0; k + 1U < parts; ++k) {
            sizes[k] = next() % 4U == 0U ? 0U : next() % (left + 1U);
            left -= sizes[k];
        }
        sizes[parts - 1U] = left;
        std::vector<std::uint32_t> crcs;
        std::size_t at = 0;
        for (const auto n : sizes) {
            crcs.push_back(dist::crc32c(std::span<const std::byte>(data.data() + at, n)));
            at += n;
        }
        concat = concat && dist::link::crc_concat(crcs, sizes) == dist::crc32c(std::span<const std::byte>(data.data(), total));
    }
    require(concat, "crc fold: the fold of the parts' CRCs equals the CRC of the whole");
    // The cost of one striped message's digest: four parts folded (three shifts and multiplies), no payload read.
    const std::array<std::uint32_t, 4> crcs{next(), next(), next(), next()};
    const std::array<std::size_t, 4> sizes{1048576U + 32U, 1048576U + 32U, 1048576U + 32U, 1048576U + 32U};
    std::uint32_t sink = 0;
    const int rounds = 200000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i) sink ^= dist::link::crc_concat(crcs, sizes) + static_cast<std::uint32_t>(i);
    const auto fold_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / rounds;
    const auto s1 = dist::link::crc_shift(sizes[0]);
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i) {
        std::uint32_t crc = crcs[0] + static_cast<std::uint32_t>(i);
        for (std::size_t k = 1; k < 4U; ++k) crc = dist::link::crc_append(crc, crcs[k], s1);
        sink ^= crc;
    }
    const auto append_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t1).count() / rounds;
    std::printf("  crc fold of 4 parts: %.1f ns with the shift factors computed, %.1f ns with them known (host CPU, sink %08x)\n", fold_ns,
                append_ns, sink);
}

// exchange_verified(): the digests the links folded equal one CRC-32C pass over each buffer, on the eager path and on
// the stream threads, clean and across a repaired fault.
void test_verified_digests(const char* what, std::vector<Fault> faults) {
    std::array<bool, 2> bad{};
    std::array<int, 2> unverified{};
    const auto errors = run_pair(2, std::move(faults), [&](dist::Transport& t, int r) {
        auto* links = dynamic_cast<dist::link::VerifiedExchange*>(&t);
        if (!links) throw std::runtime_error("the USB4 host transport exposes its links");
        const auto rank = static_cast<std::size_t>(r);
        unsigned seed = 300;
        for (const std::size_t size : {std::size_t{1}, std::size_t{128}, std::size_t{4096}, std::size_t{65536}, std::size_t{65537},
                                       std::size_t{300} * 1024U, std::size_t{1} << 20U, (std::size_t{5} << 20U) + 3U})
            for (const std::size_t eager : {std::size_t{0}, std::size_t{65536}}) {
                const auto a = pattern(size, seed), b = pattern(size, seed + 1000U);
                ++seed;
                const auto& out = r == 0 ? a : b;
                std::vector<std::byte> in(size);
                dist::link::ExchangeDigests d;
                links->exchange_verified(out, in, eager, &d, false);
                if (in != (r == 0 ? b : a)) bad[rank] = true;
                if (!d.verified) ++unverified[rank];
                else if (d.tx_crc32c != dist::crc32c(out) || d.rx_crc32c != dist::crc32c(in)) bad[rank] = true;
            }
    });
    require(errors[0].empty() && errors[1].empty(), std::string(what) + ": " + errors[0] + " / " + errors[1]);
    require(!bad[0] && !bad[1], std::string(what) + ": bytes equal and every reported digest is the CRC-32C of its buffer");
    require(unverified[0] == 0 && unverified[1] == 0, std::string(what) + ": every exchange reports its digests (" +
                                                          std::to_string(unverified[0]) + " / " + std::to_string(unverified[1]) + " without)");
}

// exchange_pipelined(): a run of chunks out of one slab, no acknowledgement wait between them, one settle at the end.
void test_pipelined_transport(const char* what, std::vector<Fault> faults, bool expect_repair) {
    const std::size_t chunk = (std::size_t{1} << 20U) + 128U, chunks = 5U;
    std::array<bool, 2> bad{};
    std::string state;
    const auto errors = run_pair(2, std::move(faults), [&](dist::Transport& t, int r) {
        auto* links = dynamic_cast<dist::link::VerifiedExchange*>(&t);
        if (!links) throw std::runtime_error("the USB4 host transport exposes its links");
        const auto rank = static_cast<std::size_t>(r);
        for (unsigned round = 0; round < 2U; ++round) {
            const auto mine = pattern(chunk * chunks - 4000U, 500U + round * 2U + static_cast<unsigned>(r));
            const auto theirs = pattern(mine.size(), 500U + round * 2U + static_cast<unsigned>(1 - r));
            std::vector<std::byte> in(mine.size());
            std::uint32_t sent = 0, received = 0;
            for (std::size_t at = 0, k = 0; at < mine.size(); at += chunk, ++k) {
                const auto n = std::min(chunk, mine.size() - at);
                dist::link::ExchangeDigests d;
                links->exchange_pipelined({mine.data() + at, n}, {in.data() + at, n}, at + chunk >= mine.size(), &d);
                if (!d.verified) d = {dist::crc32c({mine.data() + at, n}), dist::crc32c({in.data() + at, n}), true};
                const auto shift = dist::link::crc_shift(n);
                sent = k == 0U ? d.tx_crc32c : dist::link::crc_append(sent, d.tx_crc32c, shift);
                received = k == 0U ? d.rx_crc32c : dist::link::crc_append(received, d.rx_crc32c, shift);
            }
            links->settle_pipelined();
            if (in != theirs || sent != dist::crc32c(mine) || received != dist::crc32c(theirs)) bad[rank] = true;
            // a small exchange between the runs
            std::array<std::uint32_t, 2> seal{sent, received}, peer{};
            links->exchange_verified(std::as_bytes(std::span(seal)), std::as_writable_bytes(std::span(peer)), 0, nullptr, false);
            if (peer[0] != received || peer[1] != sent) bad[rank] = true;
        }
    }, &state);
    require(errors[0].empty() && errors[1].empty(), std::string(what) + ": " + errors[0] + " / " + errors[1]);
    require(!bad[0] && !bad[1], std::string(what) + ": bytes and collective digests equal");
    require((state.find("REPAIRED") != std::string::npos) == expect_repair, std::string(what) + ": integrity line: " + state);
}

// The collective of the chunked host pipeline, in its order: pipelined chunks, the seal (a small resendable exchange
// behind chunks that are not acknowledged yet), one settle. Rank 0's link loses a piece of the LAST chunk; that chunk
// is one piece per stream, so the only unit behind the lost piece is the seal, and the peer learns of the loss from
// the seal's sequence number. The piece and the seal are sent again and the collective completes: with eager small
// messages sent without a copy (STRIX_DIST_USB4_SMALL_RESEND=0) the seal used to go unretained behind the chunk, and
// the peer's request then ended the transport ("not repairable") although the chunk was still in the slab.
void test_pipelined_last_chunk_loss(const char* what, dist::Usb4IntegrityFault fault, const char* small_resend, const char* eager) {
    // A null value keeps what the caller's scope set (or the default): the scopes only apply a stated value.
    std::optional<EnvScope> small, eager_path;
    if (small_resend) small.emplace("STRIX_DIST_USB4_SMALL_RESEND", small_resend);
    if (eager) eager_path.emplace("STRIX_DIST_USB4_EAGER", eager);
    const std::size_t chunk = (std::size_t{1} << 20U) + 128U, chunks = 4U, tail = 20000U;
    std::array<bool, 2> bad{};
    std::string state;
    const auto errors = run_pair(2, {}, [&](dist::Transport& t, int r) {
        auto* links = dynamic_cast<dist::link::VerifiedExchange*>(&t);
        if (!links) throw std::runtime_error("the USB4 host transport exposes its links");
        const auto rank = static_cast<std::size_t>(r);
        for (unsigned round = 0; round < 2U; ++round) {
            const auto mine = pattern(chunk * (chunks - 1U) + tail, 700U + round * 2U + static_cast<unsigned>(r));
            const auto theirs = pattern(mine.size(), 700U + round * 2U + static_cast<unsigned>(1 - r));
            std::vector<std::byte> in(mine.size());
            std::uint32_t sent = 0, received = 0;
            for (std::size_t at = 0, k = 0; at < mine.size(); at += chunk, ++k) {
                const auto n = std::min(chunk, mine.size() - at);
                const bool last = at + chunk >= mine.size();
                if (last && r == 0 && round == 0U) dist::arm_usb4_integrity_fault(t, fault);
                dist::link::ExchangeDigests d;
                links->exchange_pipelined({mine.data() + at, n}, {in.data() + at, n}, last, &d);
                if (!d.verified) d = {dist::crc32c({mine.data() + at, n}), dist::crc32c({in.data() + at, n}), true};
                const auto shift = dist::link::crc_shift(n);
                sent = k == 0U ? d.tx_crc32c : dist::link::crc_append(sent, d.tx_crc32c, shift);
                received = k == 0U ? d.rx_crc32c : dist::link::crc_append(received, d.rx_crc32c, shift);
            }
            std::array<std::uint32_t, 2> seal{sent, received}, peer{};
            links->exchange_verified(std::as_bytes(std::span(seal)), std::as_writable_bytes(std::span(peer)), 0, nullptr, true);
            links->settle_pipelined();
            if (r == 0 && round == 0U && dist::usb4_integrity_fault_pending(t)) bad[rank] = true;  // the fault was applied
            if (in != theirs || sent != dist::crc32c(mine) || received != dist::crc32c(theirs)) bad[rank] = true;
            if (peer[0] != received || peer[1] != sent) bad[rank] = true;
        }
    }, &state);
    require(errors[0].empty() && errors[1].empty(), std::string(what) + ": " + errors[0] + " / " + errors[1]);
    require(!bad[0] && !bad[1], std::string(what) + ": the fault was applied, bytes and collective digests equal");
    require(state.find("REPAIRED") != std::string::npos, std::string(what) + ": the repair is counted: " + state);
    std::printf("  %-58s %s\n", what, state.substr(state.find("usb4 integrity")).substr(0, 150).c_str());
}

// Two links on one socket pair, each driven by its own thread (no transport, no relay): what the link itself keeps.
struct LinkPair {
    int sv[2] = {-1, -1};
    LinkPair() {
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) throw std::runtime_error("socketpair");
        for (const int fd : sv) {
            const int flags = ::fcntl(fd, F_GETFL);
            if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) throw std::runtime_error("non-blocking socketpair");
        }
    }
    ~LinkPair() {
        ::close(sv[0]);
        ::close(sv[1]);
    }
};
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }
std::uint64_t retained(const dist::link::Link& l) { return l.counters().retained.load(std::memory_order_relaxed); }

void acknowledge(LinkPair& pair, dist::link::Link& sender, std::uint64_t through) {
    using namespace dist::link;
    Unit ack;
    ack.kind = kind_ack;
    ack.seq = through;
    ack = sealed(ack);
    require(::write(pair.sv[1], &ack, sizeof(ack)) == static_cast<ssize_t>(sizeof(ack)), "write cumulative ACK");
    (void)sender.progress(false);
}

// Neither queue insertion nor a partial first write grants the peer credit.
// Even after backpressure clears, the rejected ACK must not release the copy.
void test_ack_before_first_write() {
    using namespace dist::link;
    for (bool partial : {false, true}) {
        LinkPair pair;
        const int small = 4096;
        if (::setsockopt(pair.sv[0], SOL_SOCKET, SO_SNDBUF, &small, sizeof(small))) throw std::runtime_error("SO_SNDBUF");
        Link a(pair.sv[0], "backpressure", {});
        const auto first = pattern(64, 13U), second = pattern(65536, 14U);
        std::array<std::byte, 8192> buf{};
        const auto drain = [&] {
            while (::read(pair.sv[1], buf.data(), buf.size()) > 0) {}
            require(errno == EAGAIN, "drain backpressure socket");
        };
        a.begin_send(first, true, true);
        (void)a.progress(false);
        require(a.send_written(), "first piece was not written");
        drain();
        if (!partial) {
            while (::write(pair.sv[0], buf.data(), buf.size()) > 0) {}
            require(errno == EAGAIN, "fill backpressure socket");
        }
        a.begin_send(second, true, true);
        const bool moved = a.progress(false);
        require(moved == partial && !a.send_written(), "expected a blocked or partial first write");
        acknowledge(pair, a, 1);
        bool refused = false;
        try { acknowledge(pair, a, 2); }
        catch (const Error& e) { refused = has(e.what(), "beyond the last written piece"); }
        require(refused && has(a.state(), "acked 1 "), "credited an unwritten piece");
        for (unsigned i = 0; i < 128 && !a.send_written(); ++i) {
            drain();
            (void)a.progress(false);
        }
        require(a.send_written() && a.retaining(), "premature ACK discarded the resend copy");
        acknowledge(pair, a, 2);
        a.settle();
        require(!a.retaining(), "valid ACK failed to release the written piece");
    }
}

// Arm a real ACK timeout, then deliver the cumulative ACK before the
// retransmission can finish. At a unit boundary the prefix may be released
// while an earlier RESYNC is still in flight. The suffix must stay readable.
void test_late_ack_during_replay() {
    using namespace dist::link;
    for (const bool blocked : {false, true}) {
        LinkPair pair;
        Options options;
        options.ack = std::chrono::milliseconds(0);
        Link a(pair.sv[0], "late ACK", options);
        const auto first = pattern(512, 81U), second = pattern(512, 82U);
        a.begin_send(first, true);
        (void)a.progress(false);
        a.begin_send(second, true);
        (void)a.progress(false);
        require(a.send_written(), "both retained messages written before the timeout");
        std::array<std::byte, 4096> buf{};
        const auto drain_socket = [&] {
            while (::read(pair.sv[1], buf.data(), buf.size()) > 0) {}
            require(errno == EAGAIN, "drain late ACK test socket");
        };
        drain_socket();
        (void)a.progress_eager(false);
        require(a.counters().ack_timeouts == 1, "ACK timeout must be pending");
        if (blocked) {
            // Complete the rewind, but force EAGAIN on RESYNC itself.
            while (::write(pair.sv[0], buf.data(), buf.size()) > 0) {}
            require(errno == EAGAIN, "fill late ACK test socket");
            (void)a.progress(false);
            require(a.counters().resends == 2, "replay selected before late ACK");
            drain_socket();
        }
        acknowledge(pair, a, 1);
        Unit resync{}, data{};
        const auto read_header = [&](Unit& u) {
            return ::read(pair.sv[1], &u, sizeof(u)) == static_cast<ssize_t>(sizeof(u)) && valid(u);
        };
        require(read_header(resync) && resync.kind == kind_resync && resync.seq == (blocked ? 0U : 1U),
                "replay must respect ACKs received before RESYNC");
        require(read_header(data) && data.kind == kind_data && data.seq == 1 && data.size == second.size(),
                "replay must skip only the acknowledged prefix");
        require(::read(pair.sv[1], buf.data(), buf.size()) == static_cast<ssize_t>(second.size()) &&
                std::equal(second.begin(), second.end(), buf.begin()), "unacknowledged suffix changed");
        acknowledge(pair, a, 2);
        a.settle();
        require(!a.retaining() && retained(a) == 0, "late ACK left retained pieces");
        bool refused = false;
        try { acknowledge(pair, a, 3); }
        catch (const Error& e) { refused = has(e.what(), "beyond the last written piece"); }
        require(refused, "accepted an ACK for a future message");
    }
}

// Pipelined chunks stay in the caller's slab (never copied) and are all acknowledged at the settle. A small message
// sent the way the eager loop does (not asked to be retained) while a chunk is still unacknowledged is kept with a
// copy of its own, so everything behind a resendable chunk is resendable; once the chunks are acknowledged it goes
// without a copy.
void test_link_pipelined_no_copy() {
    LinkPair pair;
    dist::link::Options options;
    options.timeout = std::chrono::milliseconds(4000);
    options.piece = 65536;
    dist::link::Link a(pair.sv[0], "a", options), b(pair.sv[1], "b", options);
    const std::size_t chunk = 300000, chunks = 4;
    const auto slab = pattern(chunk * chunks, 71U);
    const auto small = pattern(900, 72U);
    std::vector<std::byte> got(slab.size()), got_small(small.size() * chunks);
    std::string peer_error;
    std::atomic<bool> stop{false};
    std::thread peer([&] {
        try {
            for (std::size_t k = 0; k < chunks; ++k) {
                b.receive({got.data() + k * chunk, chunk});
                b.receive({got_small.data() + k * small.size(), small.size()});
            }
            // The last small message may be a kept copy: its acknowledgement goes out on b's lazy clock, so b keeps
            // running (as a rank does) until a has settled.
            const auto use = b.hold();
            while (!stop.load()) {
                if (!b.progress(true)) std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        } catch (const std::exception& e) { peer_error = e.what(); }
    });
    std::string error;
    try {
        for (std::size_t k = 0; k < chunks; ++k) {
            a.send_pipelined({slab.data() + k * chunk, chunk}, k + 1U == chunks);
            const auto use = a.hold();
            a.begin_send(small, false);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
            while (!a.send_written()) {
                if (!a.progress(false)) std::this_thread::sleep_for(std::chrono::microseconds(50));
                if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("small send stalled");
            }
        }
        a.settle();
    } catch (const std::exception& e) { error = e.what(); }
    stop = true;
    peer.join();
    require(error.empty() && peer_error.empty(), "link pipelined: " + error + " / " + peer_error);
    bool smalls = true;
    for (std::size_t k = 0; k < chunks; ++k) smalls = smalls && std::equal(small.begin(), small.end(), got_small.begin() + static_cast<std::ptrdiff_t>(k * small.size()));
    require(got == slab && smalls, "link pipelined: chunks and the small messages between them arrive intact");
    // At most the small messages were copied (each only if its chunk was still unacknowledged); never a chunk.
    require(retained(a) <= chunks * small.size() && retained(a) % small.size() == 0U && a.clean() && b.clean(),
            "link pipelined: no chunk was copied, nothing was resent: " + a.summary());
    require(!a.retaining(), "link pipelined: nothing refers to the slab after the settle");
}

// A blocking send behind an unacknowledged pipelined chunk (the seal of a collective with STRIX_DIST_USB4_EAGER=0 goes
// this way) copies its own message when the linger passes, and only that: the chunk stays in its slab until the
// settle. (The send's closing keep_copies() used to copy every user-backed queue entry, the chunk included.)
void test_link_send_keeps_pipelined_in_place() {
    LinkPair pair;
    dist::link::Options options;
    options.timeout = std::chrono::milliseconds(4000);
    options.piece = 65536;
    dist::link::Link a(pair.sv[0], "a", options), b(pair.sv[1], "b", options);
    const auto chunk = pattern(100000, 91U), small = pattern(600, 92U);  // both fit the socket buffers: b need not read yet
    std::vector<std::byte> got(chunk.size()), got_small(small.size());
    std::atomic<bool> go{false};
    std::string peer_error;
    std::thread peer([&] {
        try {
            while (!go.load()) std::this_thread::sleep_for(std::chrono::microseconds(200));  // no acknowledgement until then
            b.receive(got);
            b.receive(got_small);
        } catch (const std::exception& e) { peer_error = e.what(); }
    });
    std::string error;
    std::uint64_t after_send = 0;
    bool queued = false;
    try {
        a.send_pipelined(chunk, false);
        a.send(small);  // returns after the linger with the peer silent
        after_send = retained(a);
        queued = a.retaining();
        go = true;
        a.settle();
    } catch (const std::exception& e) {
        error = e.what();
        go = true;
    }
    peer.join();
    require(error.empty() && peer_error.empty(), "send behind a pipelined chunk: " + error + " / " + peer_error);
    require(after_send == small.size() && queued, "send behind a pipelined chunk: only the small message was copied (" +
                                                      std::to_string(after_send) + " B retained, chunk " + std::to_string(chunk.size()) + " B)");
    require(got == chunk && got_small == small, "send behind a pipelined chunk: bytes equal");
    require(retained(a) == small.size() && !a.retaining(), "send behind a pipelined chunk: settled, the chunk was never copied: " + a.summary());
}

// A pipelined chunk whose acknowledgement is lost (the relay drops the peer's first frame), followed by a small
// message begun without retention: behind the unacknowledged chunk it is kept with a copy, so the acknowledgement
// clock resends the chunk's pieces from the slab and the small message from its copy, and the settle completes with
// intact data (nothing is skipped, nothing stalls until the no-progress timeout).
void test_link_resend_behind_chunk() {
    Relay relay(1, {{Fault::drop, 0, 1, 0}}, false);
    struct { int sv[2]; } pair{{relay.fds(0)[0], relay.fds(1)[0]}};
    for (const int fd : pair.sv) {
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) throw std::runtime_error("non-blocking relay end");
    }
    dist::link::Options options;
    options.timeout = std::chrono::milliseconds(4000);
    options.ack = std::chrono::milliseconds(50);
    options.piece = 65536;
    dist::link::Link a(pair.sv[0], "a", options), b(pair.sv[1], "b", options);
    const auto chunk = pattern(200000, 81U), small = pattern(700, 82U);
    std::vector<std::byte> got(chunk.size()), got_small(small.size());
    std::atomic<bool> stop{false};
    std::string peer_error;
    std::thread peer([&] {
        try {
            // The dropped frame must be the only acknowledgement of the chunk. b sends its lazy ACK 1 ms after the
            // first piece that asked for it: with the chunk trickling in through the relay on a busy host, a partial
            // ACK and then a cumulative one would go out, and losing the first would need no resend. Starting once
            // the whole chunk waits in the socket buffers (about 400 KB between the ranks), b takes it in one burst.
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            b.receive(got);
            b.receive(got_small);
            const auto use = b.hold();
            while (!stop.load()) {  // the peer keeps reading (duplicates of what it already has) and answers them
                if (!b.progress(true)) std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        } catch (const std::exception& e) { peer_error = e.what(); }
    });
    std::string error;
    try {
        a.send_pipelined(chunk, false);
        {
            const auto use = a.hold();
            a.begin_send(small, false);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
            while (!a.send_written()) {
                if (!a.progress(false)) std::this_thread::sleep_for(std::chrono::microseconds(50));
                if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("small send stalled");
            }
        }
        a.settle();
    } catch (const std::exception& e) { error = e.what(); }
    stop = true;
    peer.join();
    require(error.empty() && peer_error.empty(), "resend behind a chunk: " + error + " / " + peer_error);
    require(got == chunk && got_small == small, "resend behind a chunk: bytes equal");
    require(!a.retaining() && retained(a) == small.size(), "resend behind a chunk: settled; the small message was the only copy: " + a.summary());
    require(relay.applied() > 0 && !has(a.summary(), "ack timeouts 0,") && !has(b.summary(), "duplicates 0,"),
            "resend behind a chunk: the acknowledgement clock resent the chunk and the message: " + a.summary() + " | " + b.summary());
    std::printf("  resend behind a chunk: %s | %s\n", a.summary().c_str(), b.summary().c_str());
}

// Host cost of the integrity layer (no relay: socket pairs straight between the ranks, faster than a USB4 stream, so
// this is the CPU cost bound, not the link time): a 64 MiB exchange on 4 streams and 2000 small eager exchanges.
void cost(const char* label) {
    std::array<int, 4> a{}, b{};
    for (std::size_t s = 0; s < 4; ++s) {
        int sv[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) throw std::runtime_error("socketpair");
        a[s] = sv[0];
        b[s] = sv[1];
    }
    const std::vector<std::string> names{"s0", "s1", "s2", "s3"};
    const std::vector<std::uint32_t> weights{1U, 1U, 1U, 1U};
    std::array<std::unique_ptr<dist::Transport>, 2> t{dist::usb4_host_descriptors({a.begin(), a.end()}, names, weights, 4096, std::chrono::milliseconds(8000)),
                                                    dist::usb4_host_descriptors({b.begin(), b.end()}, names, weights, 4096, std::chrono::milliseconds(8000))};
    std::array<double, 2> big_ms{}, small_us{};
    std::thread ranks[2];
    for (int r = 0; r < 2; ++r)
        ranks[r] = std::thread([&, r] {
            const auto out = pattern(std::size_t{64} << 20, static_cast<unsigned>(r));
            std::vector<std::byte> in(out.size());
            auto& tr = *t[static_cast<std::size_t>(r)];
            const bool big = std::string(::strix::levers::raw("STRIX_LINK_TEST_COST")) != "small";
            if (big) tr.exchange(out, in);  // warm
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; big && i < 4; ++i) tr.exchange(out, in);
            big_ms[static_cast<std::size_t>(r)] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 4.0;
            std::vector<std::byte> so(8192), si(8192);
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < 2000; ++i) tr.exchange(so, si);
            small_us[static_cast<std::size_t>(r)] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 2000.0;
        });
    for (auto& th : ranks) th.join();
    std::printf("  cost %-14s 64 MiB exchange %.2f ms (%.2f GB/s each way), 8 KiB eager exchange %.1f us\n", label, big_ms[0],
                64.0 * 1.048576 / big_ms[0], small_us[0]);
}

}  // namespace

int main() {
    // Socket pairs stand in for device streams. Report peer close as EPIPE.
    if (std::signal(SIGPIPE, SIG_IGN) == SIG_ERR) return 1;
    ::setenv("STRIX_DIST_USB4_LOSS_MS", "100", 1);
    ::setenv("STRIX_DIST_USB4_ACK_MS", "300", 1);
    ::setenv("STRIX_DIST_USB4_RESENDS", "3", 1);
    test_setup_exceptions();
    test_unit_format();
    test_ack_before_first_write();
    test_late_ack_during_replay();
    // The defaults (nothing set): small messages go without a copy (STRIX_DIST_USB4_SMALL_RESEND=0) and an exchange
    // owns its links (STRIX_DIST_USB4_EAGER_OWN=1). Bulk damage is repaired, small damage is named, pipelined chunks
    // and their seal stay repairable.
    std::printf("defaults (small resend 0, eager ownership 1):\n");
    test_pair_abort();
    test_clean();
    test_repaired("default: drop mid message 0->1", {Fault::drop, 3u << 20, 0, 0});
    test_repaired("default: drop mid message 1->0 stream 1", {Fault::drop, 2u << 20, 1, 1});
    test_repaired("default: damage payload byte", {Fault::damage, (1u << 20) + 12345, 0, 0});
    test_repaired("default: duplicate frame", {Fault::duplicate, (2u << 20) + 7, 0, 1});
    test_eager_poll_ownership();
    test_concurrent_eager();
    test_symmetric_sends();
    test_small_damage(nullptr);
    for (unsigned seed = 1; seed <= 12; ++seed) test_random(seed, false);
    test_verified_digests("default: verified digests (clean)", {});
    test_verified_digests("default: verified digests (damage payload)", {{Fault::damage, (2u << 20) + 4321, 1, 1}});
    test_pipelined_transport("default: pipelined chunks (clean)", {}, false);
    test_pipelined_transport("default: pipelined chunks (drop mid chunk)", {{Fault::drop, (1u << 20) + 5000, 0, 0}}, true);
    for (const auto fault : {dist::Usb4IntegrityFault::lost_piece, dist::Usb4IntegrityFault::bad_crc})
        test_pipelined_last_chunk_loss(fault == dist::Usb4IntegrityFault::lost_piece ? "default: last chunk lost piece, eager seal"
            : "default: last chunk bad CRC, eager seal", fault, nullptr, nullptr);
    // The off switches (STRIX_DIST_USB4_SMALL_RESEND=1, STRIX_DIST_USB4_EAGER_OWN=0: the earlier defaults) for the rest
    // of the suite; its inner scopes turn each default back on.
    std::printf("off switches (small resend 1, eager ownership 0):\n");
    const EnvScope earlier_small("STRIX_DIST_USB4_SMALL_RESEND", "1");
    const EnvScope earlier_own("STRIX_DIST_USB4_EAGER_OWN", "0");
    test_pair_abort();
    test_exchange_callback_failure();
    test_threaded_worker_deadline();
    test_replicated_state_digest();
    test_clean();
    std::printf("repairs:\n");
    test_repaired("drop mid message 0->1", {Fault::drop, 3u << 20, 0, 0});
    test_repaired("drop mid message 1->0 stream 1", {Fault::drop, 2u << 20, 1, 1});
    // Small messages are kept until acknowledged with STRIX_DIST_USB4_SMALL_RESEND=1: damage to one is repaired.
    test_repaired("drop first small unit", {Fault::drop, 10, 0, 0});
    test_repaired("damage small payload", {Fault::damage, 64 + 30, 1, 0});
    test_repaired("damage payload byte", {Fault::damage, (1u << 20) + 12345, 0, 0});
    test_repaired("damage header byte", {Fault::damage, (4u << 20) + 3, 1, 0});
    test_repaired("duplicate frame", {Fault::duplicate, (2u << 20) + 7, 0, 1});
    test_repaired("drop late (tail region)", {Fault::drop, 6600000, 0, 0});
    test_native_injection(dist::Usb4IntegrityFault::bad_crc);
    test_native_injection(dist::Usb4IntegrityFault::lost_piece);
    test_eager_poll_ownership();
    test_concurrent_eager();
    test_symmetric_sends();
    test_dead_direction();
    test_small_damage();
    test_size_mismatch();
    for (unsigned seed = 1; seed <= 12; ++seed) test_random(seed);
    {
        const EnvScope small("STRIX_DIST_USB4_SMALL_RESEND", "0");
        for (unsigned seed = 1; seed <= 12; ++seed) test_random(seed, false);
    }
    // The eager ownership (STRIX_DIST_USB4_EAGER_OWN=1, the default: Link::Exclusive) runs the same protocol underneath,
    // here with small messages kept.
    std::printf("eager ownership (small resend 1):\n");
    {
        const EnvScope own("STRIX_DIST_USB4_EAGER_OWN", "1");
        test_clean();
        test_repaired("own: drop first small unit", {Fault::drop, 10, 0, 0});
        test_repaired("own: drop mid message 0->1", {Fault::drop, 3u << 20, 0, 0});
        test_eager_poll_ownership();
        test_concurrent_eager();
        for (unsigned seed = 1; seed <= 6; ++seed) test_random(seed);
        {
            const EnvScope small("STRIX_DIST_USB4_SMALL_RESEND", "0");
            test_small_damage();
            for (unsigned seed = 1; seed <= 6; ++seed) test_random(seed, false);
        }
        test_verified_digests("own: verified digests (clean)", {});
        test_verified_digests("own: verified digests (damage payload)", {{Fault::damage, (2u << 20) + 4321, 1, 1}});
    }
    std::printf("digests and pipelined chunks:\n");
    test_crc_fold();
    test_verified_digests("verified digests (clean)", {});
    test_verified_digests("verified digests (drop mid message)", {{Fault::drop, 3u << 20, 0, 0}});
    test_verified_digests("verified digests (damage payload)", {{Fault::damage, (2u << 20) + 4321, 1, 1}});
    test_pipelined_transport("pipelined chunks (clean)", {}, false);
    test_pipelined_transport("pipelined chunks (drop mid chunk)", {{Fault::drop, (1u << 20) + 5000, 0, 0}}, true);
    test_pipelined_transport("pipelined chunks (damage, other direction)", {{Fault::damage, (2u << 20) + 99, 1, 1}}, true);
    // A lost piece in the last pipelined chunk, the seal right behind it: repaired in every small-message policy.
    for (const auto fault : {dist::Usb4IntegrityFault::lost_piece, dist::Usb4IntegrityFault::bad_crc}) {
        const std::string kind = fault == dist::Usb4IntegrityFault::lost_piece ? "lost piece" : "bad CRC";
        test_pipelined_last_chunk_loss(("last chunk " + kind + ", eager seal, small resend 0").c_str(), fault, "0", nullptr);
        test_pipelined_last_chunk_loss(("last chunk " + kind + ", eager seal, small resend 1").c_str(), fault, "1", nullptr);
        test_pipelined_last_chunk_loss(("last chunk " + kind + ", stream-thread seal (eager 0)").c_str(), fault, "0", "0");
    }
    {
        const EnvScope own("STRIX_DIST_USB4_EAGER_OWN", "1");
        test_pipelined_last_chunk_loss("last chunk lost piece, owned eager seal, small resend 0", dist::Usb4IntegrityFault::lost_piece, "0", nullptr);
    }
    test_link_pipelined_no_copy();
    test_link_send_keeps_pipelined_in_place();
    test_link_resend_behind_chunk();
    if (::strix::levers::raw("STRIX_LINK_TEST_COST")) {
        ::setenv("STRIX_DIST_USB4_INTEGRITY", "0", 1);
        cost("integrity off");
        ::unsetenv("STRIX_DIST_USB4_INTEGRITY");
        cost("integrity on");
    }
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("dist stream link tests: PASS\n");
    return 0;
}
