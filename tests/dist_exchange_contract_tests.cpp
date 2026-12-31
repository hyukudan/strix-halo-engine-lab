// Host contract of dist::Communicator (CPU HIP stub: device memory is host memory, copies complete at once; an
// in-process transport pair and an in-process device exchange). Checks:
//  - exchange_host() and exchange() are interchangeable on the wire, also after ready-view exchanges whose CRC is
//    deferred: the deferred CRC is carried and checked by both calls, in both mixed orders (host/device, device/host),
//    host/host, host/host/device/device and staged/host/staged/device, and after fused-staging views (start_staged,
//    deferred like ready views); a corrupted deferred payload fails the next
//    exchange_host() on the receiving rank (before: it was never checked by exchange_host()); the damage is injected
//    above a transport that verifies delivery (a host-memory fault after delivery);
//  - over a transport that does not verify delivery (raw stream) the CRC is never deferred: a damaged payload fails
//    the exchange that carries it, before its view is handed to a consumer;
//  - transfer() is one way on every route of the default table (host <= 64 KiB, device <= 1 MiB, mixed above):
//    the bytes arrive, nothing travels in the unused direction (host or device), no early receive is posted; a
//    deferred CRC rides one-way messages per direction (a corrupted one fails at the receiving rank);
//  - a device engine without a one-way form: transfer() refuses device and mixed routes on both ranks, keeps the host one;
//  - the chunked host pipeline over integrity links (socket pairs under the USB4 host transport): the single-CRC
//    contract and the pipelined chunks deliver the same bytes as the two-pass contract (each switch alone and both),
//    a collective digest that differs from the peer's seal fails the collective by name, and a transport that hides
//    its links keeps the two-pass contract (damage above the links is still caught).
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/dist/host_copy.hpp"
#include "strix/dist/lockstep_schedule.hpp"
#include "strix/dist/transport_spec.hpp"
#include "strix/dist/peer_set.hpp"
#include "strix/pair/gather_link.hpp"
#include "strix/pair/segmented_merge.hpp"
#include "strix/levers.hpp"

#include "dist_stream_link.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <csignal>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strix::dist {
// The stub's device memory is host memory: the mapped-host copy kernel is a plain copy.
void enqueue_host_d2h_copy(void* mapped_host, const void* device, std::size_t bytes, hipStream_t) {
    std::memcpy(mapped_host, device, bytes);
}
// The route calibration's load kernel (STRIX_DIST_ROUTE=auto_loaded) has no host form: nothing to read here.
void enqueue_read_test(const void*, void*, std::size_t, int, unsigned, void*, hipStream_t) {}
} // namespace strix::dist

namespace {
using namespace strix::dist;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}
std::byte pattern(unsigned rank, std::size_t i, unsigned salt) {
    return static_cast<std::byte>((i * 131U + rank * 71U + salt * 29U + (i >> 9U)) & 0xffU);
}

// Counts the bytes this rank puts on the host transport; optionally flips one payload bit of received message `at`.
class Counting final : public Transport {
    std::unique_ptr<Transport> inner_;
    long corrupt_at_;
    bool verifies_;
    long seen_ = 0;
public:
    std::atomic<std::uint64_t> sent{0};
    std::vector<std::byte>* captured = nullptr;
    Counting(std::unique_ptr<Transport> inner, long corrupt_at, bool verifies)
        : inner_(std::move(inner)), corrupt_at_(corrupt_at), verifies_(verifies) {}
    bool verifies_delivery() const noexcept override { return verifies_ && inner_->verifies_delivery(); }
    void send(std::span<const std::byte> b) override { sent += b.size(); inner_->send(b); }
    void receive(std::span<std::byte> b) override { inner_->receive(b); flip(b); }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        sent += out.size();
        if (captured) captured->assign(out.begin(), out.end());
        inner_->exchange(out, in);
        flip(in);
    }
    std::string name() const override { return "memory-counting"; }
    void abort(const std::string& reason) override { if (captured) inner_->abort(reason); }
private:
    void flip(std::span<std::byte> b) {
        if (seen_++ == corrupt_at_) b[(b.size() - sizeof(Trailer)) / 3U] ^= std::byte{0x10};
    }
};

// In-process device exchange: messages per direction, one-way when asked, counting bytes and early-receive hints.
struct DeviceWire {
    std::mutex mutex;
    std::condition_variable ready;
    std::array<std::deque<std::vector<std::byte>>, 2> to; // to[r]: messages for rank r
};
class FakeDirect final : public DeviceExchange, public DeviceCancellation {
    std::shared_ptr<DeviceWire> wire_;
    unsigned rank_;
    bool one_way_form_;
    std::size_t capacity_;
    ExchangeDirection next_ = ExchangeDirection::both, current_ = ExchangeDirection::both;
    std::size_t bytes_ = 0;
    DeviceExchangeStats stats_;
public:
    std::atomic<unsigned> hints{0};
    bool cancelled = false, retired = false;
    void signal_cancel(const char*) noexcept override { cancelled = true; }
    void retire_cancelled() noexcept override { retired = cancelled; }
    FakeDirect(std::shared_ptr<DeviceWire> wire, unsigned rank, bool one_way_form, std::size_t capacity)
        : wire_(std::move(wire)), rank_(rank), one_way_form_(one_way_form), capacity_(capacity) {}
    std::size_t capacity() const noexcept override { return capacity_; }
    unsigned rings() const noexcept override { return 2U; }
    bool use_direction(ExchangeDirection d) override {
        if (!one_way_form_) return false;
        next_ = d;
        return true;
    }
    std::vector<std::pair<std::size_t, unsigned>> predictions;
    unsigned drains = 0, windows = 0;
    std::size_t window_bytes = 0;
    bool start_window(hipStream_t stream, const void* local, std::size_t bytes, const ExchangeIdentity& id,
                      unsigned full_rings, unsigned tail_rings) override {
        if (full_rings != 2 || tail_rings != 2 || id.request != 14U)
            throw std::runtime_error("window route or identity differs");
        ++windows;
        window_bytes = bytes;
        for (std::size_t i = 0; i < bytes; i += capacity_)
            start(stream, static_cast<const std::byte*>(local) + i, std::min(capacity_, bytes - i), id);
        return true;
    }
    void quiesce(hipStream_t) override { ++drains; }
    void expect_next(std::size_t bytes, unsigned rings) override {
        if (bytes) ++hints;
        predictions.emplace_back(bytes, rings);
    }
    void start(hipStream_t, const void* local, std::size_t bytes, const ExchangeIdentity&) override {
        if (!bytes || bytes > capacity_) throw std::invalid_argument("fake direct: invalid chunk size");
        current_ = next_;
        next_ = ExchangeDirection::both;
        bytes_ = bytes;
        ++stats_.exchanges;
        if (current_ != ExchangeDirection::both) ++stats_.one_way;
        if (current_ != ExchangeDirection::receive) {
            const auto* p = static_cast<const std::byte*>(local);
            {
                std::lock_guard lock(wire_->mutex);
                wire_->to[1U - rank_].emplace_back(p, p + bytes);
            }
            wire_->ready.notify_all();
            stats_.bytes_tx += bytes;
        }
    }
    void finish(hipStream_t, void* remote) override {
        if (window_bytes) {
            for (std::size_t i = 0; i < window_bytes; i += capacity_) {
                bytes_ = std::min(capacity_, window_bytes - i);
                receive(static_cast<std::byte*>(remote) + i);
            }
            window_bytes = 0;
        } else receive(remote);
    }
    void receive(void* remote) {
        if (current_ == ExchangeDirection::send) return;
        std::unique_lock lock(wire_->mutex);
        if (!wire_->ready.wait_for(lock, std::chrono::seconds(30), [&] { return !wire_->to[rank_].empty(); }))
            throw std::runtime_error("fake direct: receive timed out");
        auto message = std::move(wire_->to[rank_].front());
        wire_->to[rank_].pop_front();
        if (message.size() != bytes_) throw std::runtime_error("fake direct: size differs");
        if (remote) std::memcpy(remote, message.data(), message.size());
        stats_.bytes_rx += bytes_;
    }
    std::string name() const override { return "fake-direct"; }
    DeviceExchangeStats stats() const override { return stats_; }
    std::string failure() const override { return {}; }
};

struct Rank {
    Counting* host = nullptr;
    FakeDirect* direct = nullptr;
    std::unique_ptr<Communicator> comm;
};
struct PairOptions {
    bool direct = false, one_way_form = true;
    long corrupt_rank1_at = -1;
    bool raw_host = false;  // the host transport does not verify delivery (a raw USB4 stream)
    std::size_t max_bytes = std::size_t{1} << 20U;
    std::size_t direct_capacity = std::size_t{32} << 20U;
    Communicator::DeviceRouting routing = Communicator::DeviceRouting::configured;
};
std::array<Rank, 2> make_pair(const PairOptions& o) {
    auto p = memory_pair();
    std::array<std::unique_ptr<Transport>, 2> t{std::move(p.first), std::move(p.second)};
    auto wire = std::make_shared<DeviceWire>();
    std::array<Rank, 2> ranks;
    for (unsigned r = 0; r < 2U; ++r) {
        auto host = std::make_unique<Counting>(std::move(t[r]), r == 1U ? o.corrupt_rank1_at : -1L, !o.raw_host);
        ranks[r].host = host.get();
        const Group group{r, 2U, 1U, 0x7465737400000001ULL};
        if (o.direct) {
            auto direct = std::make_unique<FakeDirect>(wire, r, o.one_way_form, o.direct_capacity);
            ranks[r].direct = direct.get();
            ranks[r].comm = std::make_unique<Communicator>(group, std::move(host), std::move(direct), o.max_bytes, o.routing);
        } else {
            ranks[r].comm = std::make_unique<Communicator>(group, std::move(host), o.max_bytes);
        }
    }
    return ranks;
}
// A device exchange without DeviceCancellation: it can be neither signalled nor retired.
class UncancellableDirect final : public DeviceExchange {
public:
    std::size_t capacity() const noexcept override { return std::size_t{1} << 20U; }
    void start(hipStream_t, const void*, std::size_t, const ExchangeIdentity&) override {}
    void finish(hipStream_t, void*) override {}
    std::string name() const override { return "uncancellable-direct"; }
    DeviceExchangeStats stats() const override { return {}; }
    std::string failure() const override { return {}; }
};
// Runs one body per rank on two threads; returns each rank's error ("" = passed).
std::array<std::string, 2> run(std::array<Rank, 2>& ranks, const std::function<void(unsigned, Rank&)>& body) {
    std::array<std::string, 2> errors;
    auto one = [&](unsigned r) {
        try { body(r, ranks[r]); } catch (const std::exception& e) { errors[r] = e.what(); }
    };
    std::thread peer(one, 1U);
    one(0U);
    peer.join();
    return errors;
}

// One ready-view (deferred CRC) exchange of n bytes.
// compare = false: the payload is not compared (a corrupted view is delivered before its deferred CRC is known).
void staged(Communicator& c, unsigned rank, std::size_t n, unsigned salt, bool compare = true) {
    auto producer = c.prepare_staged_ready(nullptr, n);
    if (!producer.data) throw std::runtime_error("no ready view for this size");
    auto* data = static_cast<std::byte*>(producer.data);
    for (std::size_t i = 0; i < n; ++i) data[i] = pattern(rank, i, salt);
    __atomic_store_n(&producer.flag->done, producer.token, __ATOMIC_RELEASE);
    c.start_staged_ready(nullptr, n, Tag{static_cast<std::uint32_t>(TagKind::raw_slots), 0U, salt});
    auto consumer = c.finish_staged_ready();
    const auto* got = static_cast<const std::byte*>(consumer.data);
    for (std::size_t i = 0; compare && i < n; ++i)
        if (got[i] != pattern(1U - rank, i, salt)) throw std::runtime_error("ready view payload differs");
    __atomic_store_n(&consumer.flag->done, consumer.token, __ATOMIC_RELEASE);
    c.release_staged_ready(nullptr);
}
// One fused-staging view exchange of n bytes (send_staging / start_staged / finish_staged): the CRC is deferred
// like a ready view's (over a transport that verifies delivery).
void fused(Communicator& c, unsigned rank, std::size_t n, unsigned salt, bool compare = true) {
    auto* data = static_cast<std::byte*>(c.send_staging(n));
    if (!data) throw std::runtime_error("no fused staging for this size");
    for (std::size_t i = 0; i < n; ++i) data[i] = pattern(rank, i, salt);
    c.start_staged(nullptr, n, Tag{static_cast<std::uint32_t>(TagKind::half_sum), 0U, salt});
    const auto* got = static_cast<const std::byte*>(c.finish_staged(nullptr));
    for (std::size_t i = 0; compare && i < n; ++i)
        if (got[i] != pattern(1U - rank, i, salt)) throw std::runtime_error("fused view payload differs");
    c.release_staged(nullptr);
}
void host_control(Communicator& c, unsigned rank, unsigned salt) {
    std::array<std::byte, 512> out{}, in{};
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = pattern(rank, i, salt);
    c.exchange_host(out, in, Tag{static_cast<std::uint32_t>(TagKind::control), 0xC0U, salt});
    for (std::size_t i = 0; i < in.size(); ++i)
        if (in[i] != pattern(1U - rank, i, salt)) throw std::runtime_error("exchange_host payload differs");
}
void device_control(Communicator& c, unsigned rank, unsigned salt) {
    std::array<std::byte, 512> out{}, in{};
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = pattern(rank, i, salt);
    c.exchange(nullptr, out.data(), in.data(), out.size(), Tag{static_cast<std::uint32_t>(TagKind::control), 0xC0U, salt});
    for (std::size_t i = 0; i < in.size(); ++i)
        if (in[i] != pattern(1U - rank, i, salt)) throw std::runtime_error("exchange payload differs");
}
// One-way transfer of n bytes from rank `from`; returns transfer()'s answer and checks the payload on the receiver.
bool one_way(Communicator& c, unsigned rank, unsigned from, std::size_t n, unsigned salt) {
    std::vector<std::byte> buffer(n);
    const bool sending = rank == from;
    if (sending)
        for (std::size_t i = 0; i < n; ++i) buffer[i] = pattern(from, i, salt);
    const bool moved = c.transfer(nullptr, sending, buffer.data(), n, Tag{static_cast<std::uint32_t>(TagKind::raw_slots), 0U, salt});
    if (moved && !sending)
        for (std::size_t i = 0; i < n; ++i)
            if (buffer[i] != pattern(from, i, salt)) throw std::runtime_error("one-way payload differs at " + std::to_string(i));
    return moved;
}

void carry_interop() {
    using Step = std::function<void(Communicator&, unsigned)>;
    const Step staged_step = [](Communicator& c, unsigned r) { staged(c, r, 4096U, 1U); };
    const Step fused_step = [](Communicator& c, unsigned r) { fused(c, r, 300000U, 3U); };
    const Step host = [](Communicator& c, unsigned r) { host_control(c, r, 2U); };
    const Step device = [](Communicator& c, unsigned r) { device_control(c, r, 2U); }; // the same collective as `host`
    struct Case { const char* name; std::vector<Step> rank0, rank1; };
    const Case cases[] = {
        {"hd", {staged_step, host}, {staged_step, device}},
        {"dh", {staged_step, device}, {staged_step, host}},
        {"hh", {staged_step, host, host}, {staged_step, host, host}},
        {"hhdd", {staged_step, host, host, device, device}, {staged_step, host, host, device, device}},
        {"staged-host-staged-device", {staged_step, host, staged_step, device}, {staged_step, host, staged_step, device}},
        {"staged-host-staged-mixed", {staged_step, host, staged_step, device}, {staged_step, device, staged_step, host}},
        {"fused-host", {fused_step, host}, {fused_step, host}},
        {"fused-device-mixed", {fused_step, device}, {fused_step, host}},
        {"fused-fused-staged-host", {fused_step, fused_step, staged_step, host}, {fused_step, fused_step, staged_step, host}},
    };
    for (const auto& k : cases) {
        std::fprintf(stderr, "[dist-contract] carry_interop case=%s\n", k.name);
        auto ranks = make_pair({});
        const auto errors = run(ranks, [&](unsigned r, Rank& rank) {
            for (const auto& step : r == 0U ? k.rank0 : k.rank1) step(*rank.comm, r);
        });
        expect(errors[0].empty() && errors[1].empty(), std::string("carry ") + k.name + ": " + errors[0] + " | " + errors[1]);
    }
    // The ready view's payload is corrupted on rank 1: its deferred CRC is checked by the next exchange_host().
    // (The view is delivered before its CRC is known, so the payload is not compared here.)
    for (const bool host_next : {true, false}) {
        std::fprintf(stderr, "[dist-contract] carry_interop corrupted host_next=%d\n", host_next ? 1 : 0);
        auto fresh = make_pair({.corrupt_rank1_at = 0});
        const auto errs = run(fresh, [&](unsigned r, Rank& rank) {
            auto& c = *rank.comm;
            staged(c, r, 4096U, 1U, false);
            if (host_next) host_control(c, r, 2U);
            else device_control(c, r, 2U);
        });
        expect(errs[1].find("payload CRC mismatch (deferred") != std::string::npos,
               std::string("corrupted deferred payload, then ") + (host_next ? "exchange_host" : "exchange") +
                   ": rank 1 must fail on the deferred CRC, got '" + errs[1] + "'");
        expect(errs[0].empty(), "corrupted deferred payload: rank 0 (sound data) passes, got '" + errs[0] + "'");
    }
    // Over a raw host stream the same damage fails the ready-view exchange itself (checked before the view is handed
    // over); the deferred carry never starts. (Rank 0's outcome is the two-rank failure contract, not checked here.)
    {
        std::fputs("[dist-contract] carry_interop corrupted raw host\n", stderr);
        auto fresh = make_pair({.corrupt_rank1_at = 0, .raw_host = true});
        bool viewed = false;
        const auto errs = run(fresh, [&](unsigned r, Rank& rank) {
            auto& c = *rank.comm;
            staged(c, r, 4096U, 1U, false);
            if (r == 1U) viewed = true;
            host_control(c, r, 2U);
        });
        expect(errs[1].find("payload CRC mismatch [exchange 0") != std::string::npos && errs[1].find("(deferred") == std::string::npos,
               "raw host stream: the damaged ready view fails its own exchange, got '" + errs[1] + "'");
        expect(!viewed, "raw host stream: rank 1 never gets past the damaged ready view");
    }
    // Fused views defer like ready views: a damaged fused payload (verified transport) is delivered and fails the next
    // exchange on rank 1 with the deferred CRC; over a raw host stream it fails its own exchange before the view.
    for (const bool raw : {false, true}) {
        std::fprintf(stderr, "[dist-contract] carry_interop corrupted fused raw=%d\n", raw ? 1 : 0);
        auto fresh = make_pair({.corrupt_rank1_at = 0, .raw_host = raw});
        bool viewed = false;
        const auto errs = run(fresh, [&](unsigned r, Rank& rank) {
            auto& c = *rank.comm;
            fused(c, r, 300000U, 3U, false);
            if (r == 1U) viewed = true;
            host_control(c, r, 2U);
        });
        if (!raw) {
            expect(errs[1].find("payload CRC mismatch (deferred, exchange 0") != std::string::npos,
                   "corrupted fused view: rank 1 must fail on the deferred CRC at the next exchange, got '" + errs[1] + "'");
            expect(viewed, "corrupted fused view: the view is handed over before its deferred CRC is known");
            expect(errs[0].empty(), "corrupted fused view: rank 0 (sound data) passes, got '" + errs[0] + "'");
        } else {
            expect(errs[1].find("payload CRC mismatch [exchange 0") != std::string::npos && errs[1].find("(deferred") == std::string::npos,
                   "raw host stream: the damaged fused view fails its own exchange, got '" + errs[1] + "'");
            expect(!viewed, "raw host stream: rank 1 never gets past the damaged fused view");
        }
    }
}

void prefixed_host_pieces() {
    constexpr auto bytes = (std::size_t{1} << 20U) + 64U;
    constexpr auto gpu_bytes = std::size_t{1} << 20U;
    const Tag tag{static_cast<std::uint32_t>(TagKind::raw_slots), 1U, 17U};
    for (bool corrupt : {false, true}) {
        auto peers = make_pair({.direct = true, .corrupt_rank1_at = corrupt ? 1L : -1L, .max_bytes = bytes});
        std::vector<std::byte> source(bytes), target(bytes);
        for (std::size_t i = 0; i < bytes; ++i) source[i] = pattern(0U, i, 17U);
        const auto expected = crc32c(source);
        auto& sender = *peers[0].comm;
        bool refused = false;
        try { (void)sender.send_crc_prefixed(nullptr, source.data(), gpu_bytes, tag); }
        catch (const std::invalid_argument&) { refused = true; }
        expect(refused && !peers[0].host->sent, "a device route cannot emit a host CRC prefix");
        std::uint32_t sent = 0, received = 0;
        const auto errors = run(peers, [&](unsigned rank, Rank& side) {
            if (rank == 0U) {
                const auto copies = stub_d2h_copies, releases = stub_system_releases;
                sent = side.comm->send_crc_prefixed(nullptr, source.data(), bytes, tag);
                if (stub_d2h_copies != copies + 1U || stub_system_releases != releases + 1U)
                    throw std::runtime_error("expected one D2H copy with system publication");
            } else {
                // Unchanged receiver: the seam word is separate from the
                // message with the ordinary sequence, tag and CRC trailer.
                side.host->receive(std::as_writable_bytes(std::span(&received, 1)));
                if (!side.comm->transfer(nullptr, false, target.data(), bytes, tag))
                    throw std::runtime_error("host receiver declined");
            }
        });
        expect(errors[0].empty() && sent == expected && received == expected, "seam CRC matches the tagged payload");
        expect(peers[0].host->sent == sizeof(sent) + bytes + sizeof(Trailer) && !peers[1].host->sent,
            "one sender, one CRC word and one framed payload");
        if (corrupt) {
            expect(errors[1].find("CRC") != std::string::npos, "corruption after the prefix fails the trailer check");
        } else {
            expect(errors[1].empty() && target == source, "CRC-prefixed one-way payload arrives intact");
            const auto follow = run(peers, [&](unsigned rank, Rank& side) {
                if (!one_way(*side.comm, rank, 1U, 4096U, 18U)) throw std::runtime_error("reverse host transfer declined");
            });
            expect(follow[0].empty() && follow[1].empty(), "sequence and direction survive the prefixed transfer");
        }
    }
}

void one_way_routes() {
    const std::size_t sizes[] = {std::size_t{64} << 10U, std::size_t{1} << 20U, (std::size_t{1} << 20U) + 64U,
                                 std::size_t{16} << 20U, (std::size_t{5} << 20U) + 192U};
    // The default table (above 1 MB the host path up to the host capacity) and an explicit mixed tail.
    const std::string mixed_table = "65536:host,1048576:gpu:2,inf:mix:2:35";
    for (const bool mixed : {false, true})
    for (const std::size_t n : sizes) {
        for (const unsigned from : {0U, 1U}) {
            std::fprintf(stderr, "[dist-contract] one_way_routes bytes=%zu from=%u mixed=%d\n", n, from, mixed ? 1 : 0);
            auto ranks = make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U,
                                    .direct_capacity = std::size_t{512} << 10U});
            if (mixed)
                for (auto& rank : ranks) rank.comm->set_routes(mixed_table);
            const std::string route = ranks[0].comm->route_text();
            if (!mixed) expect(route == "65536:host,1048576:gpu:2,16777216:host,inf:mix:2:35", "default table with host streams: " + route);
            std::array<bool, 2> moved{};
            std::array<unsigned, 2> records{};
            const auto errors = run(ranks, [&](unsigned r, Rank& rank) {
                const auto before = stub_event_records;
                moved[r] = one_way(*rank.comm, r, from, n, 5U);
                records[r] = stub_event_records - before;
            });
            const std::string label = "one-way " + std::to_string(n) + " B from rank " + std::to_string(from) + " (" + route + ")";
            if (n == (std::size_t{64} << 10U) && !::strix::levers::raw("STRIX_DIST_TRACE"))
                expect(records[from] == 1U && records[1U - from] == 1U, label + ": one event per active host copy");
            expect(errors[0].empty() && errors[1].empty(), label + ": " + errors[0] + " | " + errors[1]);
            expect(moved[0] && moved[1], label + ": transfer() must move it on both ranks");
            const unsigned to = 1U - from;
            const auto rx = ranks[to].direct->stats(), tx = ranks[from].direct->stats();
            expect(ranks[to].host->sent.load() == 0U, label + ": the receiver sent " + std::to_string(ranks[to].host->sent.load()) + " host bytes");
            expect(rx.bytes_tx == 0U && tx.bytes_rx == 0U, label + ": device bytes in the unused direction");
            expect(ranks[0].direct->hints.load() == 0U && ranks[1].direct->hints.load() == 0U, label + ": an early receive was posted");
            const std::uint64_t host = ranks[from].host->sent.load();
            const bool device_only = n > (std::size_t{64} << 10U) && n <= (std::size_t{1} << 20U);
            const bool host_only = n <= (std::size_t{64} << 10U) || (!mixed && n > (std::size_t{1} << 20U));
            if (host_only) expect(host == n + sizeof(Trailer) && tx.bytes_tx == 0U, label + ": host route");
            else if (device_only) expect(host == 0U && tx.bytes_tx == n, label + ": device route");
            else expect(host > sizeof(Trailer) && tx.bytes_tx > 0U && host - sizeof(Trailer) + tx.bytes_tx == n, label + ": mixed route split");
        }
    }
    // An engine without a one-way form: device and mixed routes refuse (nothing sent), the host route still goes one way.
    for (const bool mixed : {false, true})
    for (const std::size_t n : {std::size_t{1} << 20U, std::size_t{16} << 20U, std::size_t{64} << 10U}) {
        std::fprintf(stderr, "[dist-contract] one_way_routes unsupported bytes=%zu mixed=%d\n", n, mixed ? 1 : 0);
        auto ranks = make_pair({.direct = true, .one_way_form = false, .max_bytes = std::size_t{16} << 20U});
        if (mixed)
            for (auto& rank : ranks) rank.comm->set_routes(mixed_table);
        std::array<bool, 2> moved{};
        const auto errors = run(ranks, [&](unsigned r, Rank& rank) { moved[r] = one_way(*rank.comm, r, 0U, n, 6U); });
        const bool host_route = n <= (std::size_t{64} << 10U) || (!mixed && n > (std::size_t{1} << 20U));
        expect(errors[0].empty() && errors[1].empty(), "no one-way form " + std::to_string(n) + ": " + errors[0] + " | " + errors[1]);
        expect(moved[0] == host_route && moved[1] == host_route, "no one-way form " + std::to_string(n) + ": transfer() answer");
        if (!host_route) expect(ranks[0].host->sent.load() == 0U && ranks[1].host->sent.load() == 0U, "no one-way form: nothing sent");
    }
}

void route_table_overrides() {
    auto clear_env = [] {
        unsetenv("STRIX_DIST_ROUTE");
        unsetenv("STRIX_DIST_ROUTE_HOST_MAX_BYTES");
        unsetenv("STRIX_DIST_ROUTE_LARGE");
    };
    clear_env();
    // 1. Named preset STRIX_DIST_ROUTE=gpu_table routes both decode (<=64 KiB) and 16 MiB prefill over GPU-direct.
    {
        setenv("STRIX_DIST_ROUTE", "gpu_table", 1);
        auto ranks = make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U,
                                .direct_capacity = std::size_t{512} << 10U});
        expect(ranks[0].comm->route_text() == "32768:gpu:1,262144:gpu:2,inf:gpu:2",
               "gpu_table preset: " + ranks[0].comm->route_text());
        for (const std::size_t n : {std::size_t{16} << 10U, std::size_t{64} << 10U, std::size_t{16} << 20U}) {
            expect(!ranks[0].comm->host_routed(n), "gpu_table routes " + std::to_string(n) + " B to GPU-direct");
        }
        const auto errors = run(ranks, [&](unsigned r, Rank& rank) {
            if (!one_way(*rank.comm, r, 0U, std::size_t{16} << 10U, 9U)) throw std::runtime_error("decode gpu_table failed");
        });
        expect(errors[0].empty() && errors[1].empty(), "gpu_table decode exchange: " + errors[0] + " | " + errors[1]);
        expect(ranks[0].host->sent.load() == 0U && ranks[0].direct->stats().bytes_tx == (std::size_t{16} << 10U),
               "gpu_table sent 16 KiB purely over GPU-direct");
        clear_env();
    }
    // 2. Granular table overrides: host_max_bytes=0 + large=gpu closes both decode & 16 MiB prefill holes.
    {
        setenv("STRIX_DIST_ROUTE_HOST_MAX_BYTES", "0", 1);
        setenv("STRIX_DIST_ROUTE_LARGE", "gpu", 1);
        auto ranks = make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U,
                                .direct_capacity = std::size_t{512} << 10U});
        expect(ranks[0].comm->route_text() == "32768:gpu:1,262144:gpu:2,inf:gpu:2",
               "host_max=0 + large=gpu: " + ranks[0].comm->route_text());
        expect(configured_device_route_identity() != device_route_identity("table"),
               "non-default table overrides change route identity");
        clear_env();
    }
    // 3. Independent A/B: decode-only GPU-direct (host_max=0) and prefill-only GPU-direct (large=gpu / large=mix).
    {
        setenv("STRIX_DIST_ROUTE_HOST_MAX_BYTES", "0", 1);
        auto ranks = make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U});
        expect(ranks[0].comm->route_text() == "32768:gpu:1,1048576:gpu:2,16777216:host,inf:mix:2:35",
               "decode-only GPU-direct: " + ranks[0].comm->route_text());
        expect(!ranks[0].comm->host_routed(65536U) && ranks[0].comm->host_routed(std::size_t{16} << 20U),
               "decode-only override routes 64 KiB to GPU and 16 MiB to host");
        clear_env();
    }
    {
        setenv("STRIX_DIST_ROUTE_LARGE", "gpu", 1);
        auto ranks = make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U});
        expect(ranks[0].comm->route_text() == "65536:host,1048576:gpu:2,inf:gpu:2",
               "prefill-only GPU-direct: " + ranks[0].comm->route_text());
        expect(ranks[0].comm->host_routed(65536U) && !ranks[0].comm->host_routed(std::size_t{16} << 20U),
               "prefill-only override routes 64 KiB to host and 16 MiB to GPU");
        clear_env();
    }
    {
        setenv("STRIX_DIST_ROUTE_LARGE", "mix", 1);
        auto ranks = make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U});
        expect(ranks[0].comm->route_text() == "65536:host,1048576:gpu:2,inf:mix:2:35",
               "prefill-only mix: " + ranks[0].comm->route_text());
        clear_env();
    }
    // 4. Invalid override values are rejected loudly.
    {
        setenv("STRIX_DIST_ROUTE_LARGE", "bogus", 1);
        bool threw = false;
        try { (void)make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U}); }
        catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "invalid STRIX_DIST_ROUTE_LARGE rejected");
        clear_env();
    }
    // 5. Large (>1 MiB) direct exchanges without an explicit hint must NOT blindly prepost (avoids dummy() miss rounds),
    // while <=1 MiB exchanges keep blind prepost and explicit hints on >1 MiB are still honored.
    {
        constexpr std::size_t large = 1720320U;  // 1.64 MiB (short_64 prefill size)
        constexpr std::size_t mid = std::size_t{256} << 10U;
        setenv("STRIX_DIST_ROUTE_LARGE", "gpu", 1);
        auto single = make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U,
                                 .direct_capacity = std::size_t{4} << 20U});
        const auto err1 = run(single, [&](unsigned r, Rank& rank) {
            std::vector<std::byte> out(large), in(large);
            for (std::size_t i = 0; i < large; ++i) out[i] = pattern(r, i, 21U);
            rank.comm->exchange(nullptr, out.data(), in.data(), large, Tag{1U, 0U, 1U});
            rank.comm->exchange(nullptr, out.data(), in.data(), mid, Tag{1U, 1U, 2U});
            rank.comm->set_next_direct_hint(large);
            rank.comm->exchange(nullptr, out.data(), in.data(), large, Tag{1U, 2U, 3U});
        });
        expect(err1[0].empty() && err1[1].empty(), "large direct hint policy (single): " + err1[0] + " | " + err1[1]);
        const auto& pred1 = single[0].direct->predictions;
        expect(pred1.size() == 3U && pred1[0].first == 0U && pred1[1].first == mid && pred1[2].first == large,
               "single-chunk >1 MiB must suppress blind prepost while preserving <=1 MiB and explicit hints");

        auto chunked = make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U,
                                  .direct_capacity = std::size_t{1} << 20U});
        const auto err2 = run(chunked, [&](unsigned r, Rank& rank) {
            std::vector<std::byte> out(large), in(large);
            for (std::size_t i = 0; i < large; ++i) out[i] = pattern(r, i, 22U);
            rank.comm->exchange(nullptr, out.data(), in.data(), large, Tag{1U, 0U, 4U});
        });
        expect(err2[0].empty() && err2[1].empty(), "large direct hint policy (chunked): " + err2[0] + " | " + err2[1]);
        const auto& pred2 = chunked[0].direct->predictions;
        expect(pred2.size() == 2U && pred2[0].first == large - (std::size_t{1} << 20U) && pred2[1].first == 0U,
               "multi-chunk >1 MiB must prepost intermediate chunk and suppress blind prepost after final chunk");
        clear_env();
    }
    expect(configured_device_route_identity() == device_route_identity("table"),
           "unset overrides preserve incumbent table identity");
}

void direct_chunk_overlap() {
    constexpr std::size_t capacity = std::size_t{256} << 10U;
    constexpr std::size_t bytes = 3U * capacity + 65U;
    for (const bool window : {false, true}) for (const bool overlap : {true, false}) {
        if (window) setenv("STRIX_DIST_GPU_SLIDING_WINDOW", "1", 1);
        else unsetenv("STRIX_DIST_GPU_SLIDING_WINDOW");
        if (overlap) unsetenv("STRIX_DIST_GPU_CHUNK_OVERLAP");
        else setenv("STRIX_DIST_GPU_CHUNK_OVERLAP", "0", 1);
        for (const bool mixed : {false, true}) {
            auto ranks = make_pair({.direct = true, .direct_capacity = capacity});
            for (auto& rank : ranks) rank.comm->set_routes(mixed ? "inf:mix:2:35" : "inf:gpu:2");
            const auto host_bytes = mixed ? (bytes * 35U / 100U) & ~std::size_t{63} : 0U;
            const auto device_bytes = bytes - host_bytes;
            const std::size_t chunks = 1U + (device_bytes - 1U) / capacity;
            const auto errors = run(ranks, [&](unsigned r, Rank& rank) {
                auto& c = *rank.comm;
                std::vector<std::byte> out(bytes), in(bytes + 1U, std::byte{0x5a});
                for (std::size_t i = 0; i < bytes; ++i) out[i] = pattern(r, i, 14U);

                c.start(nullptr, out.data(), bytes, Tag{static_cast<std::uint32_t>(TagKind::raw_slots), 0U, 14U});
                const auto early = rank.direct->stats();
                c.finish(nullptr, in.data());

                if (early.exchanges != (overlap ? (window ? chunks : 1U) : 0U) ||
                    early.bytes_tx != (overlap ? (window ? device_bytes : capacity) : 0U) ||
                    rank.direct->windows != (window ? 1U : 0U))
                    throw std::runtime_error("chunk start differs");
                const auto final = rank.direct->stats();
                if (final.exchanges != chunks || final.bytes_tx != device_bytes || final.bytes_rx != device_bytes)
                    throw std::runtime_error("device chunk count or size differs");
                if (rank.host->sent != (mixed ? host_bytes + sizeof(Trailer) : 0U))
                    throw std::runtime_error("host head size differs");
                for (std::size_t i = 0; i < bytes; ++i)
                    if (in[i] != pattern(1U - r, i, 14U)) throw std::runtime_error("chunked payload differs");
                if (in.back() != std::byte{0x5a}) throw std::runtime_error("final chunk overwrote its tail");
            });
            const std::string label = std::string(mixed ? "mixed" : "device-only") +
                (overlap ? " default overlap" : " late start override");
            expect(errors[0].empty() && errors[1].empty(), label + ": " + errors[0] + " | " + errors[1]);
        }
    }
    unsetenv("STRIX_DIST_GPU_CHUNK_OVERLAP");
    unsetenv("STRIX_DIST_GPU_SLIDING_WINDOW");
}

// Channel borrows the exact host wire owned by Communicator. Any hidden
// host/mixed traffic breaks this pairing. The Direct fixture counts every
// predicted RX, including an explicit stop and all internal chunk boundaries.
void lockstep_schedule() {
    using lockstep::Schedule;
    struct Channel {
        Transport& wire;
        void exchange(hipStream_t, const void* tx, void* rx, std::size_t n, Tag) {
            wire.exchange({static_cast<const std::byte*>(tx), n}, {static_cast<std::byte*>(rx), n});
        }
    };
    constexpr unsigned limit = 65536U, slot = limit + 4U, large = 2U * limit + 76U;
    constexpr Schedule hybrid{large, slot, limit}, gpu{large, slot, 0}, host{large, 0, 0};
    constexpr std::array pass{slot, large, limit, 128U, slot, 128U, large, slot};
    expect(hybrid.has_channel() && !hybrid.direct(limit) && hybrid.direct(limit + 1U),
           "lockstep threshold includes the payload boundary");
    expect(!gpu.has_channel() && gpu.direct(1U) && !gpu.direct(0) && host.has_channel() && !host.direct(large),
           "zero threshold preserves Direct-only and Channel-only links");
    for (bool repeat : {false, true}) {
        expect(hybrid.next_direct(pass, 0, repeat) == large && hybrid.next_direct(pass, 6, repeat) == slot &&
               !hybrid.next_direct(pass, 1, repeat) && !hybrid.next_direct(pass, 4, repeat) &&
               !hybrid.next_direct(pass, 5, repeat) && !hybrid.next_direct(pass, 7, repeat) &&
               gpu.next_direct(pass, 4, repeat) == 128U && !gpu.next_direct(pass, 7, repeat) &&
               !host.next_direct(pass, 1, repeat), "prepost only adjacent Direct calls within a pass");
    }
    const auto pair = PairOptions{.direct = true, .max_bytes = large, .direct_capacity = slot,
                                  .routing = Communicator::DeviceRouting::lockstep};
    for (const bool overlap : {true, false}) {
        if (!overlap) setenv("STRIX_DIST_GPU_CHUNK_OVERLAP", "0", 1);
        auto ranks = make_pair(pair);
        const auto errors = run(ranks, [&](unsigned r, Rank& rank) {
            auto& comm = *rank.comm;
            Channel channel{comm.transport()};
            Schedule::Policy policy{.rings = 2U, .routes = device_route_identity(comm.route_text()), .crc = 1U};
            hybrid.agree(channel.wire, r, policy);
            const auto startup = rank.host->sent.load();
            std::vector<std::byte> out(large), in(large + 1U);
            unsigned salt = 0;
            for (unsigned iter = 0; iter < 2; ++iter) {
                for (std::size_t j = 0; j < pass.size(); ++j) {
                    const auto n = pass[j];
                    ++salt;
                    for (std::size_t k = 0; k < n; ++k) out[k] = pattern(r, k, salt);
                    in[n] = std::byte{0xab};
                    hybrid.exchange(comm, &channel, nullptr, out.data(), in.data(), n,
                                    hybrid.next_direct(pass, j, iter == 0U), Tag{2U, salt, iter});
                    for (std::size_t k = 0; k < n; ++k)
                        if (in[k] != pattern(1U - r, k, salt)) throw std::runtime_error("hybrid payload mismatch");
                    if (in[n] != std::byte{0xab}) throw std::runtime_error("hybrid changed tail");
                }
            }
            const auto* direct = rank.direct;
            const std::vector<std::pair<std::size_t, unsigned>> expected{
                {limit, 2}, {limit, 2}, {76, 1}, {0, 1}, {0, 2}, {limit, 2}, {76, 1}, {slot, 2}, {0, 2},
                {limit, 2}, {limit, 2}, {76, 1}, {0, 1}, {0, 2}, {limit, 2}, {76, 1}, {slot, 2}, {0, 2}};
            if (rank.host->sent != startup + 2U * (limit + 2U * 128U) ||
                direct->stats().bytes_tx != 2U * (2U * large + 3U * slot) ||
                direct->stats().exchanges != expected.size() || direct->predictions != expected || direct->drains)
                throw std::runtime_error("wrong hybrid route, hint or unexpected drain");
            // A caller which knows only the next Channel size must suppress
            // preposting. No stale zero hint may leak into the next call.
            hybrid.exchange(comm, &channel, nullptr, out.data(), in.data(), slot, 128U, Tag{2U, 0U, 17U});
            if (direct->predictions.back().first) throw std::runtime_error("preposted a Channel payload");
            comm.exchange(nullptr, out.data(), in.data(), slot, Tag{2U, 1U, 17U});
            if (direct->predictions.back().first != slot) throw std::runtime_error("stale one-shot hint");
            comm.quiesce(nullptr);
            if (direct->drains != 1U) throw std::runtime_error("final quiescence skipped");
        });
        expect(errors[0].empty() && errors[1].empty(), "lockstep schedule: " + errors[0] + " | " + errors[1]);
        unsetenv("STRIX_DIST_GPU_CHUNK_OVERLAP");
    }

    auto ranks = make_pair(pair);
    for (unsigned fault = 0; fault < 9U; ++fault) {
        const auto errors = run(ranks, [&](unsigned r, Rank& rank) {
            auto plan = hybrid;
            Schedule::Policy policy{.rings = 2U, .routes = 11U, .crc = 1U};
            if (fault == 8U) plan.direct_capacity = 0;
            if (r) {
                if (fault == 0U) plan.channel_bytes = 0;
                if (fault == 1U) --plan.capacity;
                if (fault == 2U) --plan.direct_capacity;
                if (fault == 3U) ++policy.routes;
                if (fault == 4U) ++policy.rings;
                if (fault == 5U) policy.deferred = 1;
                if (fault == 6U) policy.crc = 0;
                if (fault == 7U) r = 0;
            }
            plan.agree(*rank.host, r, policy);
        });
        expect(!errors[0].empty() && !errors[1].empty(), "both peers must refuse an invalid lockstep schedule");
    }
}

void one_way_carry() {
    // Deferred CRCs ride one-way messages per direction: rank 0 -> 1, then 1 -> 0, then a control round.
    {
        std::fputs("[dist-contract] one_way_carry normal\n", stderr);
        auto ranks = make_pair({});
        const auto errors = run(ranks, [&](unsigned r, Rank& rank) {
            staged(*rank.comm, r, 4096U, 1U);
            if (!one_way(*rank.comm, r, 0U, std::size_t{32} << 10U, 7U)) throw std::runtime_error("host one-way refused");
            if (!one_way(*rank.comm, r, 1U, std::size_t{32} << 10U, 8U)) throw std::runtime_error("host one-way refused");
            host_control(*rank.comm, r, 9U);
            device_control(*rank.comm, r, 10U);
        });
        expect(errors[0].empty() && errors[1].empty(), "one-way carry: " + errors[0] + " | " + errors[1]);
    }
    // A corrupted ready view on rank 1 fails at the first message rank 1 receives (rank 0's one-way transfer).
    {
        std::fputs("[dist-contract] one_way_carry corrupted\n", stderr);
        auto ranks = make_pair({.corrupt_rank1_at = 0});
        const auto errors = run(ranks, [&](unsigned r, Rank& rank) {
            auto& c = *rank.comm;
            staged(c, r, 4096U, 1U, false);
            static_cast<void>(one_way(c, r, 0U, std::size_t{32} << 10U, 7U));
        });
        expect(errors[1].find("payload CRC mismatch (deferred") != std::string::npos,
               "corrupted ready view then one-way 0->1: rank 1 must fail on the deferred CRC, got '" + errors[1] + "'");
        expect(errors[0].empty(), "corrupted ready view then one-way 0->1: rank 0 passes, got '" + errors[0] + "'");
    }
}

// Host-resident control (DS41 forwards' exchange_host): host_routed() gives the per-size path, the same on both ranks;
// a rank that sends host-routed chunks with exchange_host() works with a peer on the device round trip (exchange()),
// between ready-view exchanges, and the bytes arrive.
void host_control_routing() {
    {
        auto ranks = make_pair({.direct = true, .max_bytes = std::size_t{16} << 20U});
        const auto& c = *ranks[0].comm;
        expect(c.host_routed(512U) && c.host_routed(std::size_t{64} << 10U), "host_routed: control sizes take the host route");
        expect(!c.host_routed((std::size_t{64} << 10U) + 64U) && !c.host_routed(std::size_t{1} << 20U),
               "host_routed: device-routed sizes");
        auto plain = make_pair({});
        expect(plain[0].comm->host_routed(std::size_t{1} << 20U), "host_routed: no device exchange");
    }
    auto ranks = make_pair({});
    const auto errors = run(ranks, [&](unsigned r, Rank& rank) {
        auto& c = *rank.comm;
        const std::size_t total = (std::size_t{128} << 10U) + 4096U, chunk = std::size_t{64} << 10U;
        std::vector<std::byte> out(total), in(total);
        for (std::size_t i = 0; i < total; ++i) out[i] = pattern(r, i, 11U);
        staged(c, r, 4096U, 1U);
        for (std::size_t at = 0; at < total; at += chunk) {
            const std::size_t n = std::min(chunk, total - at);
            const Tag tag{static_cast<std::uint32_t>(TagKind::control), 0xC1U, at};
            if (r == 0U && c.host_routed(n)) c.exchange_host(std::span(out).subspan(at, n), std::span(in).subspan(at, n), tag);
            else c.exchange(nullptr, out.data() + at, in.data() + at, n, tag);
        }
        staged(c, r, 4096U, 12U);
        device_control(c, r, 13U);
        for (std::size_t i = 0; i < total; ++i)
            if (in[i] != pattern(1U - r, i, 11U)) throw std::runtime_error("chunked control payload differs");
    });
    expect(errors[0].empty() && errors[1].empty(), "chunked host control vs device round trip: " + errors[0] + " | " + errors[1]);
}
struct GatherOps {
    using Stream = hipStream_t;
    static Tag tag(std::uint64_t call) { return {std::uint32_t(TagKind::raw_slots), 0U, call}; }
    static void sync(Stream stream) { (void)hipStreamSynchronize(stream); }
};

using MeshGather = strix::pair::MeshGatherLink<GatherOps, PeerSet>;
using PairGather = strix::pair::GatherLink<GatherOps, Communicator, strix::pair::NoExchange>;
using Frame = std::vector<std::byte>;

std::vector<std::vector<Frame>> gather_loopback(std::uint32_t world, bool legacy) {
    using Links = std::vector<std::unique_ptr<Communicator>>;
    std::vector<Links> links(world);
    std::vector<std::vector<Frame>> wire(world, std::vector<Frame>(world));
    for (std::uint32_t rank = 0; rank < world; ++rank) {
        for (auto peer = world - 1U; peer > rank; --peer) {
            auto [left, right] = memory_pair();
            const auto open = [&](std::uint32_t a, std::uint32_t b, std::unique_ptr<Transport> t) {
                Group group{a, world, 41U, 17U};
                if (!legacy) group.peer = b;
                auto host = std::make_unique<Counting>(std::move(t), -1L, false);
                host->captured = &wire[a][b];
                links[a].push_back(std::make_unique<Communicator>(group, std::move(host), 64U));
            };
            open(rank, peer, std::move(left));
            open(peer, rank, std::move(right));
        }
    }

    const std::array<std::uint32_t, 4> joined{0x80000000U, 0x7fc00125U, 0U, 0x7f800000U};
    std::vector<std::string> errors(world);
    std::vector<std::jthread> workers;
    for (std::uint32_t rank = 0; rank < world; ++rank) {
        workers.emplace_back([&, rank] {
            try {
                std::vector<std::uint32_t> slots(world, 1U);
                slots[rank] = joined[rank];
                if (legacy) {
                    PairGather gather(rank, strix::pair::GatherRoute::staged, links[rank].front().get(), nullptr);
                    gather.gather(nullptr, slots.data(), sizeof(slots[0]), sizeof(slots[0]));
                } else {
                    PeerSet peers(rank, world, std::move(links[rank]));
                    MeshGather gather(peers);
                    gather.gather(nullptr, slots.data(), sizeof(slots[0]), sizeof(slots[0]));
                    gather.finish(nullptr);
                }
                if (!std::equal(slots.begin(), slots.end(), joined.begin())) errors[rank] = "gather differs from the one-rank image";
            } catch (const std::exception& e) { errors[rank] = e.what(); }
        });
    }
    for (auto& worker : workers) worker.join();
    for (const auto& error : errors) expect(error.empty(), "mesh gather: " + error);

    for (std::uint32_t rank = 0; rank < world; ++rank) {
        for_each_peer(rank, world, [&](std::uint32_t peer) {
            auto& frame = wire[rank][peer];
            constexpr auto bytes = sizeof(joined[0]);
            expect(frame.size() == bytes + sizeof(Trailer), "mesh gather sends one payload and one trailer per edge");
            if (frame.size() != bytes + sizeof(Trailer)) return;
            Trailer sent;
            std::memcpy(&sent, frame.data() + bytes, sizeof(sent));
            expect(sent.rank == rank && sent.bytes == bytes && sent.plan == 17U && sent.epoch == 41U &&
                   sent.tag == std::uint32_t(TagKind::raw_slots) && sent.request == 0U, "mesh gather trailer uses global rank");
            std::fill_n(frame.data() + bytes + offsetof(Trailer, staged_ns), sizeof(sent.staged_ns), std::byte{0});
        });
    }
    return wire;
}

void segmented_merge() {
    const std::array<unsigned, 2> ends{1, 3};
    const std::array<int, 3> original{2, 3, 5};
    const std::array<int, 2> initial{7, 11};
    auto rows = original;
    auto controls = initial;
    unsigned exchanges = 0, merges = 0;
    const auto loopback = [&](std::span<const std::byte> tx, std::span<std::byte> rx) {
        ++exchanges;
        std::ranges::copy(tx, rx.begin());
    };
    const auto merge = [&](std::span<int> local, int& ctl, std::span<const int> peer, int peer_ctl) {
        ++merges;
        expect(local.size() == (merges == 1 ? 1U : 2U), "segmented merge preserves ragged slices");
        expect(ctl == initial.at(merges - 1U) && ctl == peer_ctl, "segmented merge preserves per-slice control");
        for (std::size_t i = 0; i < local.size(); ++i) local[i] += peer[i];
        ctl += peer_ctl;
    };
    strix::pair::exchange_segmented_merge(std::span<int>(rows), std::span<int>(controls), ends, loopback, merge);
    expect(exchanges == 1 && merges == 2, "segmented merge uses one exchange for all slices");
    expect(rows == std::array{4, 6, 10} && controls == std::array{14, 22}, "segmented merge output ordering");

    bool shape_rejected = false;
    try {
        strix::pair::exchange_segmented_merge<8>(
            std::span<int>(rows), std::span<int>(controls), ends,
            [&](std::span<const std::byte> tx, std::span<std::byte> rx) {
                loopback(tx, rx);
                const unsigned wrong_end = 2;
                std::memcpy(rx.data(), &wrong_end, sizeof(wrong_end));
            }, merge);
    } catch (const std::runtime_error&) { shape_rejected = true; }
    expect(shape_rejected && merges == 2, "segmented merge rejects divergent peer slice boundaries before merging");

    int scalar_control = 19;
    const unsigned single_end = static_cast<unsigned>(original.size());
    const std::array legacy{scalar_control, original[0], original[1], original[2]};
    rows = original;
    strix::pair::exchange_segmented_merge<8>(
        std::span<int>(rows), std::span<int>(&scalar_control, 1), {&single_end, 1},
        [&](std::span<const std::byte> tx, std::span<std::byte> rx) {
            expect(std::ranges::equal(tx, std::as_bytes(std::span(legacy))), "single-slice frame matches legacy bytes");
            loopback(tx, rx);
        },
        [](std::span<int>, int&, std::span<const int>, int) {});

    std::array<int, 9> wide{1, 2, 3, 4, 5, 6, 7, 8, 9};
    const unsigned wide_end = 9;
    strix::pair::exchange_segmented_merge(
        std::span<int>(wide), std::span<int>(&scalar_control, 1), {&wide_end, 1}, loopback,
        [](std::span<int> local, int& ctl, std::span<const int> peer, int peer_ctl) {
            std::ranges::copy(peer, local.begin());
            ctl += peer_ctl;
        });
    expect(wide.back() == 9 && scalar_control == 38, "runtime segmented merge accepts frames above eight rows");
}

// A transport over integrity links that can misreport one collective digest (the links' fold disagreeing with the
// bytes: what a stripe put in the wrong place would look like), or hide its links altogether.
class LinkFault final : public Transport, public link::VerifiedExchange {
    std::unique_ptr<Transport> inner_;
    link::VerifiedExchange* links_;
    long bend_at_;
    long seen_ = 0;
public:
    std::atomic<unsigned> pipelined{0}, verified{0}, settles{0};
    std::atomic<int> lose_last_chunk{0};  // > 0: the link loses a piece of that many last chunks (one each)
    LinkFault(std::unique_ptr<Transport> inner, long bend_at)
        : inner_(std::move(inner)), links_(dynamic_cast<link::VerifiedExchange*>(inner_.get())), bend_at_(bend_at) {
        if (!links_) throw std::logic_error("LinkFault needs a transport with integrity links");
    }
    bool verifies_delivery() const noexcept override { return inner_->verifies_delivery(); }
    void send(std::span<const std::byte> b) override { inner_->send(b); }
    void receive(std::span<std::byte> b) override { inner_->receive(b); }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override { inner_->exchange(out, in); }
    std::string name() const override { return inner_->name(); }
    std::string state() const override { return inner_->state(); }
    void abort(const std::string& reason) override { inner_->abort(reason); }
    void exchange_verified(std::span<const std::byte> out, std::span<std::byte> in, std::size_t eager_bytes,
                           link::ExchangeDigests* digests, bool resendable) override {
        ++verified;
        links_->exchange_verified(out, in, eager_bytes, digests, resendable);
        bend(digests);
    }
    void exchange_pipelined(std::span<const std::byte> out, std::span<std::byte> in, bool last, link::ExchangeDigests* digests) override {
        ++pipelined;
        if (last && lose_last_chunk.load() > 0) {
            --lose_last_chunk;
            arm_usb4_integrity_fault(*inner_, Usb4IntegrityFault::lost_piece);
        }
        links_->exchange_pipelined(out, in, last, digests);
        bend(digests);
    }
    void settle_pipelined() override {
        ++settles;
        links_->settle_pipelined();
    }
    void release_pipelined() noexcept override { links_->release_pipelined(); }
private:
    void bend(link::ExchangeDigests* digests) {
        if (digests && seen_++ == bend_at_) digests->rx_crc32c ^= 0x00010000U;
    }
};

struct LinkPairOptions {
    long bend_rank1_at = -1;  // LinkFault on both ranks; rank 1 misreports this digest
    long flip_rank1_at = -1;  // Counting on both ranks (the links are hidden); rank 1's received message `at` is damaged
    std::chrono::milliseconds timeout{20000};  // per-stream no-progress limit
    std::function<void(unsigned)> before_rank;  // runs before rank r's transport and communicator are built (its environment)
};
// Two communicators over two socket-pair streams each, under the USB4 host transport with its integrity links.
std::array<std::unique_ptr<Communicator>, 2> link_pair(std::size_t max_bytes, const LinkPairOptions& o, std::array<LinkFault*, 2>* faults = nullptr) {
    std::array<std::vector<int>, 2> fds;
    for (int stream = 0; stream < 2; ++stream) {
        int sv[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) throw std::runtime_error("socketpair");
        fds[0].push_back(sv[0]);
        fds[1].push_back(sv[1]);
    }
    std::array<std::unique_ptr<Communicator>, 2> ranks;
    for (unsigned r = 0; r < 2U; ++r) {
        if (o.before_rank) o.before_rank(r);
        auto host = usb4_host_descriptors(fds[r], {"s0", "s1"}, {3U, 2U}, 4096, o.timeout);
        const Group group{r, 2U, 1U, 0x7465737400000002ULL};
        if (o.flip_rank1_at >= 0) {
            ranks[r] = std::make_unique<Communicator>(group, std::make_unique<Counting>(std::move(host), r == 1U ? o.flip_rank1_at : -1L, true), max_bytes);
        } else if (o.bend_rank1_at >= 0 || faults) {
            auto fault = std::make_unique<LinkFault>(std::move(host), r == 1U ? o.bend_rank1_at : -1L);
            if (faults) (*faults)[r] = fault.get();
            ranks[r] = std::make_unique<Communicator>(group, std::move(fault), max_bytes);
        } else {
            ranks[r] = std::make_unique<Communicator>(group, std::move(host), max_bytes);
        }
    }
    return ranks;
}
std::array<std::string, 2> run_links(std::array<std::unique_ptr<Communicator>, 2>& ranks, const std::function<void(unsigned, Communicator&)>& body) {
    std::array<std::string, 2> errors;
    auto one = [&](unsigned r) {
        try { body(r, *ranks[r]); } catch (const std::exception& e) { errors[r] = e.what(); }
    };
    std::thread peer(one, 1U);
    one(0U);
    peer.join();
    return errors;
}
// A chunked collective each way (three chunks, the last one short and odd), twice, then a small one.
void bulk_round(unsigned rank, Communicator& c, std::size_t n) {
    std::vector<std::byte> out(n), in(n);
    for (unsigned salt = 1; salt <= 2U; ++salt) {
        for (std::size_t i = 0; i < n; ++i) out[i] = pattern(rank, i, salt);
        std::fill(in.begin(), in.end(), std::byte{0});
        c.exchange(nullptr, out.data(), in.data(), n, Tag{static_cast<std::uint32_t>(TagKind::raw_slots), salt, 40U + salt});
        for (std::size_t i = 0; i < n; ++i)
            if (in[i] != pattern(1U - rank, i, salt)) throw std::runtime_error("pipeline payload differs at " + std::to_string(i));
    }
    device_control(c, rank, 77U);
}
void pipeline_over_links() {
    // The socket pairs stand in for the USB4 device descriptors, whose writes never raise SIGPIPE: a rank that fails
    // closes its streams while the peer may still be writing (the failure cases below), which must be an error, not a signal.
    if (std::signal(SIGPIPE, SIG_IGN) == SIG_ERR) expect(false, "ignore SIGPIPE");
    const std::size_t chunk = std::size_t{1} << 20U, n = 2U * chunk + 12345U;
    setenv("STRIX_DIST_HOST_CHUNK_BYTES", "1048576", 1);
    // Both forms are on by default: an arm states its value explicitly ("1" / "0"), `defaults` leaves both unset.
    const auto set = [](const char* name, bool on) { setenv(name, on ? "1" : "0", 1); };
    const auto variant = [&](const char* label, bool single, bool pipelined, const char* eager = nullptr, bool defaults = false) {
        if (defaults) {
            unsetenv("STRIX_DIST_SINGLE_CRC");
            unsetenv("STRIX_DIST_HOST_PIPELINED");
        } else {
            set("STRIX_DIST_SINGLE_CRC", single);
            set("STRIX_DIST_HOST_PIPELINED", pipelined);
        }
        if (eager) setenv("STRIX_DIST_USB4_EAGER", eager, 1);
        std::array<LinkFault*, 2> faults{};
        auto ranks = link_pair(n, {}, &faults);
        const auto errors = run_links(ranks, [&](unsigned r, Communicator& c) { bulk_round(r, c, n); });
        expect(errors[0].empty() && errors[1].empty(), std::string("pipeline over links (") + label + "): " + errors[0] + " / " + errors[1]);
        // per rank: 2 collectives x 3 chunks; single CRC adds one seal per collective on the verified path
        const unsigned chunks = faults[0]->pipelined.load(), verified = faults[0]->verified.load(), settles = faults[0]->settles.load();
        expect(chunks == (pipelined ? 6U : 0U), std::string(label) + ": pipelined chunk exchanges " + std::to_string(chunks));
        expect(settles == (pipelined ? 2U : 0U), std::string(label) + ": one settle per collective, " + std::to_string(settles));
        expect(verified == (single ? (pipelined ? 2U : 8U) : 0U), std::string(label) + ": verified exchanges " + std::to_string(verified));
        const auto state = ranks[0]->transport().state();
        expect(state.find("usb4 integrity: clean") != std::string::npos, std::string(label) + ": links clean: " + state);
        unsetenv("STRIX_DIST_SINGLE_CRC");
        unsetenv("STRIX_DIST_HOST_PIPELINED");
        unsetenv("STRIX_DIST_USB4_EAGER");
    };
    variant("single CRC + pipelined (default, both unset)", true, true, nullptr, true);
    variant("two-pass, acknowledged chunks (both =0, the earlier default)", false, false);
    variant("single CRC + pipelined", true, true);
    variant("two-pass + pipelined", false, true);
    variant("single CRC, acknowledged chunks", true, false);
    variant("single CRC + pipelined, no eager path", true, true, "0");
    {  // plain transport object (no wrapper): the default path end to end (single CRC + pipelined), then both off
        auto ranks = link_pair(n, {});
        const auto errors = run_links(ranks, [&](unsigned r, Communicator& c) { bulk_round(r, c, n); });
        expect(errors[0].empty() && errors[1].empty(), "pipeline over links (plain, default): " + errors[0] + " / " + errors[1]);
    }
    {
        set("STRIX_DIST_SINGLE_CRC", false);
        set("STRIX_DIST_HOST_PIPELINED", false);
        auto ranks = link_pair(n, {});
        const auto errors = run_links(ranks, [&](unsigned r, Communicator& c) { bulk_round(r, c, n); });
        expect(errors[0].empty() && errors[1].empty(), "pipeline over links (plain, two-pass + acknowledged): " + errors[0] + " / " + errors[1]);
        set("STRIX_DIST_SINGLE_CRC", true);
        set("STRIX_DIST_HOST_PIPELINED", true);
    }
    // A piece of the last pipelined chunk is lost on rank 0's first stream. The last chunk here is one piece per
    // stream, so the only unit behind the lost piece is the collective's seal: the peer asks for the piece again when
    // the seal arrives, and both are resent. Repaired with small messages kept (=1) and with them sent without a
    // copy (STRIX_DIST_USB4_SMALL_RESEND=0, the default, where the seal used to go unretained and the request ended the transport),
    // on the eager path and on the stream threads.
    for (const char* small_resend : {"0", "1"})
        for (const char* eager : {static_cast<const char*>(nullptr), "0"}) {
            const std::string label = std::string("lost piece in the last pipelined chunk (small resend ") + small_resend + (eager ? ", eager 0)" : ")");
            set("STRIX_DIST_SINGLE_CRC", true);
            set("STRIX_DIST_HOST_PIPELINED", true);
            setenv("STRIX_DIST_USB4_SMALL_RESEND", small_resend, 1);
            if (eager) setenv("STRIX_DIST_USB4_EAGER", eager, 1);
            std::array<LinkFault*, 2> faults{};
            auto ranks = link_pair(n, {}, &faults);
            faults[0]->lose_last_chunk = 2;  // both collectives of the round
            const auto errors = run_links(ranks, [&](unsigned r, Communicator& c) { bulk_round(r, c, n); });
            expect(errors[0].empty() && errors[1].empty(), label + ": " + errors[0] + " / " + errors[1]);
            const auto state = ranks[0]->transport().state();
            expect(faults[0]->lose_last_chunk.load() == 0 && state.find("REPAIRED") != std::string::npos, label + ": the loss was repaired: " + state);
            unsetenv("STRIX_DIST_USB4_SMALL_RESEND");
            unsetenv("STRIX_DIST_USB4_EAGER");
        }
    {  // rank 1's fold of the second chunk disagrees with what rank 0 sent: the seal fails the collective by name
        LinkPairOptions o;
        o.bend_rank1_at = 1;
        auto ranks = link_pair(n, o);
        const auto errors = run_links(ranks, [&](unsigned r, Communicator& c) { bulk_round(r, c, n); });
        expect(errors[1].find("collective seal") != std::string::npos, "a collective digest that differs from the seal is named: " + errors[1]);
        expect(!errors[0].empty(), "the peer of a failed seal stops too: " + errors[0]);
    }
    unsetenv("STRIX_DIST_SINGLE_CRC");
    unsetenv("STRIX_DIST_HOST_PIPELINED");
    // One rank runs the single-CRC contract, the other does not (no pairing here to refuse it): named on the exchange
    // thread at the first chunk, with the CRC stages inline and on their own workers (STRIX_DIST_HOST_CRC_OVERLAP=1),
    // acknowledged and pipelined chunks, and neither rank left waiting for the no-progress limit.
    for (const bool overlap : {false, true})
        for (const bool pipelined : {false, true})
            for (const unsigned single_rank : {0U, 1U}) {
                const std::string label = std::string("single-CRC mismatch (rank ") + std::to_string(single_rank) + " only" +
                                          (overlap ? ", CRC workers" : "") + (pipelined ? ", pipelined)" : ")");
                set("STRIX_DIST_HOST_CRC_OVERLAP", overlap);
                set("STRIX_DIST_HOST_PIPELINED", pipelined);
                LinkPairOptions o;
                o.before_rank = [&](unsigned r) { set("STRIX_DIST_SINGLE_CRC", r == single_rank); };
                auto ranks = link_pair(n, o);
                const auto t0 = std::chrono::steady_clock::now();
                const auto errors = run_links(ranks, [&](unsigned r, Communicator& c) { bulk_round(r, c, n); });
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                const auto named = [](const std::string& e) { return e.find("disagree on the single-CRC contract") != std::string::npos; };
                expect(!errors[0].empty() && !errors[1].empty() && (named(errors[0]) || named(errors[1])), label + ": " + errors[0] + " / " + errors[1]);
                expect(ms < 10000, label + ": stopped at the first chunk, not at the no-progress limit (" + std::to_string(ms) + " ms)");
                unsetenv("STRIX_DIST_SINGLE_CRC");
                unsetenv("STRIX_DIST_HOST_CRC_OVERLAP");
                unsetenv("STRIX_DIST_HOST_PIPELINED");
            }
    {  // links hidden behind a wrapper: the two-pass contract stays and catches damage above the links
        LinkPairOptions o;
        o.flip_rank1_at = 1;
        o.timeout = std::chrono::milliseconds(2000);  // the wrapper does not pass the abort on: the peer waits this long
        auto ranks = link_pair(n, o);
        const auto errors = run_links(ranks, [&](unsigned r, Communicator& c) { bulk_round(r, c, n); });
        expect(errors[1].find("payload CRC mismatch") != std::string::npos && errors[1].find("seal") == std::string::npos,
               "a transport without visible links keeps the payload CRC: " + errors[1]);
    }
    unsetenv("STRIX_DIST_HOST_CHUNK_BYTES");
}

// A communicator whose constructor throws releases everything it had acquired: each of its allocations fails in turn,
// then the steps behind them (the chunk size, the trace file) do, and the stub's live allocations return to the count
// before the attempt every time.
void constructor_rollback() {
    const auto build = [](std::size_t max_bytes) {
        auto p = memory_pair();
        const Group group{0U, 2U, 1U, 0x7465737400000001ULL};
        Communicator made(group, std::make_unique<Counting>(std::move(p.first), -1L, true), max_bytes);
    };
    const long before = stub_live_allocations.load();
    setenv("STRIX_DIST_HOST_CHUNK_BYTES", "65536", 1);  // a pipeline: its allocations fail in turn as well
    unsigned failed = 0;
    bool completed = false;
    for (long nth = 1; nth <= 64 && !completed; ++nth) {
        stub_fail_allocation_in.store(nth);
        try {
            build(std::size_t{1} << 20U);
            completed = true;
        } catch (const std::exception&) {
            ++failed;
        }
        stub_fail_allocation_in.store(0);
        expect(stub_live_allocations.load() == before,
               "constructor rollback: allocation " + std::to_string(nth) + " failed and " +
                   std::to_string(stub_live_allocations.load() - before) + " earlier allocation(s) stayed");
    }
    expect(completed && failed >= 6U, "constructor rollback: every allocation failed once (" + std::to_string(failed) + "), then none");
    const auto refused = [&](const char* what) {
        bool threw = false;
        try {
            build(std::size_t{1} << 20U);
        } catch (const std::exception&) {
            threw = true;
        }
        expect(threw && stub_live_allocations.load() == before,
               std::string("constructor rollback: ") + what + " leaves " + std::to_string(stub_live_allocations.load() - before) +
                   " allocation(s)");
    };
    setenv("STRIX_DIST_HOST_CHUNK_BYTES", "1000", 1);  // refused after the staging buffers exist
    refused("a refused chunk size");
    setenv("STRIX_DIST_HOST_CHUNK_BYTES", "65536", 1);
    setenv("STRIX_DIST_TRACE", "/nonexistent-strix-directory/trace", 1);  // refused after the pipeline exists
    refused("a trace file that cannot be opened");
    unsetenv("STRIX_DIST_TRACE");
    unsetenv("STRIX_DIST_HOST_CHUNK_BYTES");
}
} // namespace

int main() {
    setenv("STRIX_HOST_ANON_PIN", "0", 1);
    constructor_rollback();
    {
        PairOptions options;
        options.direct = true;
        auto peers = make_pair(options);
        auto& rank = peers[0];
        rank.comm->signal_cancel("test Direct wake");
        expect(rank.direct->cancelled && !rank.direct->retired, "Direct phase one must only signal");
        expect(!rank.comm->cancel_retired(), "nothing is retired before phase two");
        rank.comm->retire_cancelled();
        expect(rank.direct->retired, "Direct phase two did not retire the worker");
        expect(rank.comm->cancel_retired(), "a cancellable engine that retired lets the communicator report it");
        FakeDirect cancellable(std::make_shared<DeviceWire>(), 0U, true, 4096U);
        DeviceExchange& engine = cancellable;
        expect(engine.signal_cancel("wrapper") && engine.retire_cancelled() && cancellable.retired,
               "the wrappers report an engine that implements cancellation");
    }
    {   // An engine without DeviceCancellation joined no worker: the communicator must not claim the retirement.
        UncancellableDirect bare;
        DeviceExchange& engine = bare;
        expect(!engine.signal_cancel("wrapper") && !engine.retire_cancelled(),
               "the wrappers report an engine without cancellation");
        setenv("STRIX_DIST_ROUTE", "gpu", 1);  // no calibration exchange in the constructor
        auto p = memory_pair();
        const Group group{0U, 2U, 1U, 0x7465737400000001ULL};
        Communicator comm(group, std::make_unique<Counting>(std::move(p.first), -1L, true), std::make_unique<UncancellableDirect>(),
                          std::size_t{1} << 20U);
        unsetenv("STRIX_DIST_ROUTE");
        comm.cancel_pending("test uncancellable engine");
        expect(!comm.cancel_retired(), "an engine without cancellation is not reported as retired");
    }
    // HIP's pinned allocations must support the alignas(64) staged readiness control lines. A CPU stub
    // based on calloc's max_align_t guarantee is insufficient even when most ordinary tests happen to pass.
    void* coherent = nullptr;
    expect(hipHostMalloc(&coherent, sizeof(StagedReady), hipHostMallocCoherent) == hipSuccess && coherent != nullptr,
           "HIP stub coherent allocation");
    if (coherent) {
        expect(reinterpret_cast<std::uintptr_t>(coherent) % alignof(StagedReady) == 0U,
               "HIP stub pinned memory must align StagedReady");
        (void)hipHostFree(coherent);
    }
    if (failures) return 1;
    std::fputs("[dist-contract] starting carry_interop\n", stderr);
    carry_interop();
    std::fputs("[dist-contract] starting one_way_routes\n", stderr);
    prefixed_host_pieces();
    setenv("STRIX_DIST_STAGING", "copy", 1);
    prefixed_host_pieces();
    unsetenv("STRIX_DIST_STAGING");
    one_way_routes();
    route_table_overrides();
    std::fputs("[dist-contract] starting one_way_carry\n", stderr);
    one_way_carry();
    host_control_routing();
    direct_chunk_overlap();
    lockstep_schedule();
    const auto legacy_wire = gather_loopback(2U, true);
    expect(legacy_wire == gather_loopback(2U, false), "two-rank mesh and legacy gather have identical wire bytes except timestamps");
    (void)gather_loopback(3U, false);
    (void)gather_loopback(4U, false);
    segmented_merge();
    std::fputs("[dist-contract] starting pipeline_over_links\n", stderr);
    pipeline_over_links();
    if (failures) {
        std::fprintf(stderr, "dist exchange contract: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("dist exchange contract: all checks passed\n");
    return 0;
}
