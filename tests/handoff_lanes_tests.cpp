// strix::handoff::Lanes over loopback: an urgent piece submitted behind a deep bulk queue reaches its receiver early
// (FIFO would deliver it last), every piece arrives once with a valid manifest, and abort releases queued bulk once.
#include "strix/handoff_lanes.hpp"
#include "strix/deepseek41_state_frames.hpp"

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace ho = strix::handoff;
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
constexpr std::uint32_t kUrgent = 1, kBulk = 2;
constexpr unsigned kBulkPieces = 24;
constexpr std::size_t kBulkBytes = 256 << 10, kUrgentBytes = 64 << 10;

struct Receiver {
    ho::Codec codec = ho::Codec::identity;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> order;  // (kind, index) in delivery order
    std::exception_ptr error;
    std::thread thread;
    void run(ho::Listener& l, std::atomic<bool>* go) {
        thread = std::thread([this, &l, go] {
            try {
                ho::ReceiverOptions o;
                o.max_buffered_wire_bytes = 512 << 10;  // a slow consumer: the transport stops reading ahead
                o.socket_buffer = 64 << 10;
                auto s = l.accept(o);
                codec = s->codec();
                while (go && !go->load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                ho::Piece p;
                while (s->next(p)) {
                    order.emplace_back(p.header.kind, p.header.index);
                    for (std::size_t i = 0; i < p.plain.size(); i += 4099)
                        if (p.plain[i] != static_cast<std::uint8_t>(p.header.kind * 31 + p.header.index)) throw std::runtime_error("payload");
                }
                s->reply(0);
            } catch (...) { error = std::current_exception(); }
        });
    }
};

template<class F> void wait_for(F ready) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ready()) {
        require(std::chrono::steady_clock::now() < end, "fixture readiness timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void failed_write() {
    // Leave seq 0 buffered: the receiver then reads seq 1's header but cannot consume its payload.
    ho::Listener listener(0, "127.0.0.1");
    auto accepted = std::async(std::launch::async, [&] {
        ho::ReceiverOptions ro; ro.max_buffered_wire_bytes = 1; ro.socket_buffer = 4096;
        return listener.accept(ro);
    });
    std::vector<std::uint8_t> bytes(128U << 20, 42);
    std::atomic<unsigned> primed{0}, first{0}, second{0}, bulk{0};
    ho::SenderOptions so; so.codec = ho::Codec::identity; so.socket_buffer = 4096;
    so.send_timeout = std::chrono::seconds(3);
    ho::Sender sender({"127.0.0.1", listener.port(), ""}, {10, "lanes-failure", 0, 1, {}}, so);
    auto session = accepted.get();
    const strix::bp_codec::Region seed{bytes.data(), 1, 1}, big{bytes.data(), bytes.size(), 1};
    sender.submit({}, {&seed, 1}, [&] { ++primed; });
    wait_for([&] { return primed.load() == 1; });
    ho::Lanes lanes({&sender}, {});
    lanes.urgent(0, {}, {&big, 1}, [&] { ++first; });
    lanes.urgent(0, {}, {&seed, 1}, [&] { ++second; });
    wait_for([&] { return sender.stats().pieces == 3; });
    require(first == 0 && second == 0, "first urgent blocked, second encoded and queued");
    lanes.bulk(0, {}, {seed}, [&] { ++bulk; });
    bool failed = false;
    try { lanes.drain(); } catch (const std::runtime_error&) { failed = true; }
    require(failed, "asynchronous write failure reaches drain");
    require(first == 1 && second == 1 && bulk == 1, "failed drain joins sender and releases every piece once");
}

void rejected_urgent(bool stopped_only) {
    ho::Listener listener(0, "127.0.0.1");
    auto receiver = std::async(std::launch::async, [&] {
        auto session = listener.accept(); ho::Piece piece;
        require(!session->next(piece), "empty session"); session->reply(0);
    });
    ho::Sender sender({"127.0.0.1", listener.port(), ""}, {11, "lanes-reject", 0, 1, {}});
    sender.finish(); receiver.get();
    std::atomic<unsigned> released{0};
    if (stopped_only) {
        ho::Lanes stopped({&sender}, {}); stopped.abort();
        bool rejected = false;
        try { stopped.urgent(0, {}, {}, [&] { ++released; }); }
        catch (const std::runtime_error& e) { rejected = std::string(e.what()).find("urgent after abort") != std::string::npos; }
        require(rejected && released == 1, "urgent rejected by stopped lane releases once");
        rejected = false;
        try { stopped.urgent(1, {}, {}, [&] { ++released; }); } catch (const std::out_of_range&) { rejected = true; }
        require(rejected && released == 2, "invalid urgent destination releases once");
        return;
    }
    ho::Lanes lanes({&sender}, {});
    // A completed Sender rejects the feeder's submit synchronously, latching a lane error.
    lanes.bulk(0, {}, {}, [&] { ++released; });
    bool failed = false;
    try { lanes.drain(); } catch (const std::exception&) { failed = true; }
    require(failed && released == 1, "feeder error latched");
    failed = false;
    try { lanes.urgent(0, {}, {}, [&] { ++released; }); } catch (const std::exception&) { failed = true; }
    require(failed && released == 2, "urgent rejected after feeder error releases once");
}

std::vector<std::uint8_t> make_synth_ds41_state(std::uint32_t layers, std::uint32_t position) {
    namespace dp = strix::deepseek41::pieces;
    std::vector<std::uint8_t> head(dp::kHeadBytes, 0);
    std::memcpy(head.data(), "DS41ATST", 8);
    const std::uint32_t version = 1U, next_token = 42U;
    std::memcpy(head.data() + 8, &version, 4);
    std::memcpy(head.data() + 12, &position, 4);
    std::memcpy(head.data() + 16, &next_token, 4);
    std::memcpy(head.data() + 20, &layers, 4);
    std::vector<std::vector<std::uint8_t>> records(layers);
    for (std::uint32_t l = 0; l < layers; ++l) {
        strix::deepseek41::AttentionLayerState st;
        st.owns_kv = (l % 2 == 0);
        st.owns_index = true;
        st.ratio = (l % 2 == 0) ? 2U : 1U;
        st.ring.assign(256, static_cast<std::uint8_t>(0x10 + l));
        if (st.owns_kv) {
            st.kv.assign(512, static_cast<std::uint8_t>(0x40 + l));
            st.idx_keys.assign(128, static_cast<std::uint8_t>(0x80 + l));
        }
        st.topk = {0U, 1U, 2U, l};
        records[l] = dp::layer_record(st);
    }
    std::vector<std::uint8_t> tail;
    const std::uint64_t tok_n = position;
    tail.insert(tail.end(), reinterpret_cast<const std::uint8_t*>(&tok_n), reinterpret_cast<const std::uint8_t*>(&tok_n) + 8);
    for (std::uint32_t i = 0; i < position; ++i) {
        const std::uint32_t tok = 100U + i;
        tail.insert(tail.end(), reinterpret_cast<const std::uint8_t*>(&tok), reinterpret_cast<const std::uint8_t*>(&tok) + 4);
    }
    const std::uint64_t dummy_digest = 0x123456789abcdef0ULL, dummy_cksum = 0xfedcba9876543210ULL;
    tail.insert(tail.end(), reinterpret_cast<const std::uint8_t*>(&dummy_digest), reinterpret_cast<const std::uint8_t*>(&dummy_digest) + 8);
    tail.insert(tail.end(), reinterpret_cast<const std::uint8_t*>(&dummy_cksum), reinterpret_cast<const std::uint8_t*>(&dummy_cksum) + 8);
    return dp::assemble(head, records, tail);
}

void dual_lane_ingress() {
    // 1. Concurrent dual-lane sliced ingress (identity and bp-v1, 2 streams per lane) + pair-barrier finish().
    for (const ho::Codec codec : {ho::Codec::identity, ho::Codec::bp_v1}) {
        ho::Listener l0(0, "127.0.0.1"), l1(0, "127.0.0.1");
        const std::string path = "127.0.0.1:" + std::to_string(l0.port()) + ",127.0.0.1:" + std::to_string(l1.port());
        const auto endpoints = ho::parse_path_map(path);
        require(endpoints.size() == 2, "path map parsed 2 endpoints");

        constexpr unsigned kSlices = 16;
        constexpr std::size_t kSliceBytes = 128U << 10;
        std::barrier commit_barrier(2);
        std::vector<std::vector<std::uint8_t>> got_payloads[2];
        ho::Hello got_hello[2];
        std::exception_ptr rx_err[2];
        auto start_rx = [&](unsigned rank, ho::Listener& lis) {
            return std::thread([&, rank] {
                try {
                    auto s = lis.accept();
                    got_hello[rank] = s->hello();
                    ho::Piece p;
                    while (s->next(p)) got_payloads[rank].push_back(p.plain);
                    // Simulate a 2x Strix pair commit collective before replying: serial finish() would deadlock.
                    commit_barrier.arrive_and_wait();
                    const std::uint8_t tag = static_cast<std::uint8_t>(10U + rank);
                    s->reply(10U + rank, std::span<const std::uint8_t>(&tag, 1));
                } catch (...) { rx_err[rank] = std::current_exception(); }
            });
        };
        std::thread r0 = start_rx(0, l0), r1 = start_rx(1, l1);

        ho::LaneGroupOptions opt;
        opt.sender.codec = codec;
        opt.sender.streams = 2;
        opt.sender.encode_threads = 2;
        opt.sender.socket_buffer = 256 << 10;
        opt.lanes = ho::Lanes::Options::dual_lane(512 << 10);
        ho::Hello base;
        base.session = codec == ho::Codec::bp_v1 ? 102ULL : 101ULL;
        base.model = "dual-lane/slice-v1";
        ho::LaneGroup group(endpoints, base, opt);
        require(group.size() == 2, "dual lane group has 2 lanes");

        std::vector<std::vector<std::uint8_t>> slices[2];
        std::atomic<unsigned> released{0};
        for (unsigned i = 0; i < kSlices; ++i) {
            for (unsigned rank = 0; rank < 2; ++rank) {
                slices[rank].emplace_back(kSliceBytes, static_cast<std::uint8_t>(rank * 97 + i));
                const auto& buf = slices[rank].back();
                group.submit_slice(rank, {kBulk, i, 0, i, 1}, {strix::bp_codec::Region{buf.data(), buf.size(), 2}},
                                   [&] { ++released; });
            }
        }
        // Also verify direct broadcast (both bulk and urgent) releases the shared caller buffer exactly once.
        std::vector<std::uint8_t> shared_bulk(64U << 10, 0x5A), shared_urgent(16U << 10, 0xA5);
        std::atomic<unsigned> bcast_released{0};
        group.broadcast({kBulk, 1000, 0, 0, 1}, {strix::bp_codec::Region{shared_bulk.data(), shared_bulk.size(), 2}},
                        [&] { ++bcast_released; });
        const strix::bp_codec::Region ur{shared_urgent.data(), shared_urgent.size(), 1};
        group.broadcast_urgent({kUrgent, 2000, 0, 0, 1}, {&ur, 1}, [&] { ++bcast_released; }, true);

        const auto replies = group.finish();
        r0.join(); r1.join();
        if (rx_err[0]) std::rethrow_exception(rx_err[0]);
        if (rx_err[1]) std::rethrow_exception(rx_err[1]);
        require(replies.size() == 2 && replies[0].status == 10 && replies[1].status == 11, "dual lane replies");
        require(replies[0].payload.size() == 1 && replies[0].payload[0] == 10 &&
                replies[1].payload.size() == 1 && replies[1].payload[0] == 11, "dual lane reply payloads");
        require(got_hello[0].rank == 0 && got_hello[0].world == 2 &&
                got_hello[1].rank == 1 && got_hello[1].world == 2, "dual lane hello rank/world");
        require(released.load() == 2 * kSlices && bcast_released.load() == 2, "slice and broadcast released once");
        for (unsigned rank = 0; rank < 2; ++rank) {
            require(got_payloads[rank].size() == kSlices + 2, "rank received all slices + broadcasts");
            unsigned bulk_seen = 0, shared_seen = 0, urgent_seen = 0;
            for (const auto& payload : got_payloads[rank]) {
                if (payload.size() == kSliceBytes) {
                    require(payload == slices[rank][bulk_seen], "rank slice payload byte-exact");
                    ++bulk_seen;
                } else if (payload.size() == shared_bulk.size()) {
                    require(payload == shared_bulk, "broadcast bulk payload byte-exact");
                    ++shared_seen;
                } else if (payload.size() == shared_urgent.size()) {
                    require(payload == shared_urgent, "broadcast urgent payload byte-exact");
                    ++urgent_seen;
                }
            }
            require(bulk_seen == kSlices && shared_seen == 1 && urgent_seen == 1, "all piece types accounted");
        }
        const auto st = group.stats();
        require(st.per_lane.size() == 2 && st.total_pieces == 2 * (kSlices + 2), "lane group stats");
    }

    // 2. Independent per-lane feeders: rank 1 makes full progress while rank 0 is completely stalled on backpressure.
    {
        ho::Listener l0(0, "127.0.0.1"), l1(0, "127.0.0.1");
        std::atomic<bool> go0{false};
        std::atomic<unsigned> r1_received{0};
        std::exception_ptr err0, err1;
        std::thread r0([&] {
            try {
                ho::ReceiverOptions ro;
                ro.max_buffered_wire_bytes = 256 << 10;
                ro.socket_buffer = 64 << 10;
                auto s = l0.accept(ro);
                while (!go0.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                ho::Piece p;
                while (s->next(p)) {}
                s->reply(0);
            } catch (...) { err0 = std::current_exception(); }
        });
        std::thread r1([&] {
            try {
                auto s = l1.accept();
                ho::Piece p;
                while (s->next(p)) ++r1_received;
                s->reply(0);
            } catch (...) { err1 = std::current_exception(); }
        });
        const std::vector<ho::Endpoint> eps{{"127.0.0.1", l0.port(), ""}, {"127.0.0.1", l1.port(), ""}};
        ho::LaneGroupOptions opt;
        opt.sender.codec = ho::Codec::identity;
        opt.sender.socket_buffer = 64 << 10;
        opt.sender.max_pending_plain_bytes = 256 << 10;  // forces rank 0 Sender::submit() to block while r0 is paused
        opt.lanes = ho::Lanes::Options::dual_lane(256 << 10);
        ho::LaneGroup group(eps, {103ULL, "dual-lane/no-hol", 0, 2, {}}, opt);
        constexpr unsigned kCount = 12;
        std::vector<std::uint8_t> chunk(256U << 10, 0x33);
        for (unsigned i = 0; i < kCount; ++i) {
            group.submit_slice(0, {kBulk, i, 0, i, 1}, {strix::bp_codec::Region{chunk.data(), chunk.size(), 1}});
            group.submit_slice(1, {kBulk, i, 0, i, 1}, {strix::bp_codec::Region{chunk.data(), chunk.size(), 1}});
        }
        // Rank 1 MUST finish receiving all its pieces while rank 0 is still completely paused (proves no HoL blocking).
        wait_for([&] { return r1_received.load() == kCount; });
        go0.store(true);
        const auto replies = group.finish();
        r0.join(); r1.join();
        if (err0) std::rethrow_exception(err0);
        if (err1) std::rethrow_exception(err1);
        require(replies.size() == 2 && replies[0].status == 0 && replies[1].status == 0, "no-HoL finish replies");
    }

    // 3. Peer-abort on finish() failure (fails fast instead of waiting reply_timeout) + broadcast after abort releases once.
    {
        ho::Listener l0(0, "127.0.0.1"), l1(0, "127.0.0.1");
        std::atomic<bool> release_r0{false};
        std::thread r0([&] {
            try {
                auto s = l0.accept();
                ho::Piece p;
                while (s->next(p)) {}
                // Intentionally wait instead of replying; rank 1's abort must wake sender 0 immediately.
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (!release_r0.load() && std::chrono::steady_clock::now() < until)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
            } catch (...) {}
        });
        std::thread r1([&] {
            try {
                auto s = l1.accept();
                ho::Piece p;
                while (s->next(p)) {}
                s->abort("simulated rank-1 failure");
            } catch (...) {}
        });
        const std::vector<ho::Endpoint> eps{{"127.0.0.1", l0.port(), ""}, {"127.0.0.1", l1.port(), ""}};
        ho::LaneGroupOptions opt;
        opt.sender.codec = ho::Codec::identity;
        opt.sender.reply_timeout = std::chrono::seconds(30);
        ho::LaneGroup group(eps, {104ULL, "dual-lane/peer-abort", 0, 2, {}}, opt);
        std::vector<std::uint8_t> payload(1024, 0x77);
        group.broadcast({kBulk, 0, 0, 0, 1}, {strix::bp_codec::Region{payload.data(), payload.size(), 1}});
        const auto t0 = std::chrono::steady_clock::now();
        bool failed = false;
        try { (void)group.finish(); } catch (const std::exception&) { failed = true; }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        release_r0.store(true);
        r0.join(); r1.join();
        require(failed && elapsed < 5.0, "peer finish failure aborts sibling lane promptly");
    }

    // 4. open_senders partial failure cancels sibling cleanly without leaking or hanging.
    {
        ho::Listener l0(0, "127.0.0.1"), l1(0, "127.0.0.1");
        const std::uint16_t dead_port = l1.port();
        l1.shutdown();
        std::thread r0([&] {
            try {
                auto s = l0.accept();
                ho::Piece p;
                while (s->next(p)) {}
            } catch (...) {}
        });
        const std::vector<ho::Endpoint> eps{{"127.0.0.1", l0.port(), ""}, {"127.0.0.1", dead_port, ""}};
        ho::SenderOptions so;
        so.connect_timeout = std::chrono::seconds(1);
        so.reply_timeout = std::chrono::seconds(5);
        bool open_failed = false;
        try { (void)ho::open_senders(eps, {105ULL, "dual-lane/open-fail", 0, 2, {}}, so); }
        catch (const std::exception&) { open_failed = true; }
        l0.shutdown();
        r0.join();
        require(open_failed, "open_senders fails cleanly when rank 1 is unreachable");
    }

    // 5. broadcast after abort runs caller release callback exactly once.
    {
        ho::Listener l0(0, "127.0.0.1"), l1(0, "127.0.0.1");
        auto a0 = std::async(std::launch::async, [&] { return l0.accept(); });
        auto a1 = std::async(std::launch::async, [&] { return l1.accept(); });
        const std::vector<ho::Endpoint> eps{{"127.0.0.1", l0.port(), ""}, {"127.0.0.1", l1.port(), ""}};
        ho::LaneGroup group(eps, {106ULL, "dual-lane/abort-release", 0, 2, {}});
        auto s0 = a0.get(), s1 = a1.get();
        group.abort("test");
        std::atomic<unsigned> rel{0};
        const std::uint8_t b = 1;
        const strix::bp_codec::Region reg{&b, 1, 1};
        bool threw = false;
        try { group.broadcast({kBulk, 0, 0, 0, 1}, {reg}, [&] { ++rel; }); } catch (const std::exception&) { threw = true; }
        require(threw && rel.load() == 1, "broadcast_bulk after abort releases once");
        threw = false;
        try { group.broadcast_urgent({kUrgent, 0, 0, 0, 1}, {&reg, 1}, [&] { ++rel; }); } catch (const std::exception&) { threw = true; }
        require(threw && rel.load() == 2, "broadcast_urgent after abort releases once");
        s0->cancel("done"); s1->cancel("done");
    }

    // 6. Single-lane backward compatibility via LaneGroup + dual-lane DeepSeek-V4.1 state frames direct ingress.
    {
        namespace dp = strix::deepseek41::pieces;
        constexpr std::uint32_t kLayers = 4, kPos = 16;
        const auto state_blob = make_synth_ds41_state(kLayers, kPos);
        const dp::StateMeta meta{kLayers, kPos, 64U};

        // 6a. Single-lane (world=1, rank=0) unchanged contract.
        {
            ho::Listener lis(0, "127.0.0.1");
            dp::Received got;
            std::exception_ptr rx_err;
            std::thread rx([&] {
                try {
                    auto s = lis.accept();
                    got = dp::receive_state_file(*s, kLayers);
                    s->reply(0);
                } catch (...) { rx_err = std::current_exception(); }
            });
            const std::vector<ho::Endpoint> eps{{"127.0.0.1", lis.port(), ""}};
            const auto replies = dp::send_state_file(eps, state_blob, 201ULL, meta);
            rx.join();
            if (rx_err) std::rethrow_exception(rx_err);
            require(replies.size() == 1 && replies[0].status == 0 && got.bytes == state_blob,
                    "single-lane DS41 state frames byte-exact");
        }

        // 6b. Dual-lane (world=2, rank=0 and rank=1 directly, zero USB4 store-and-forward).
        {
            ho::Listener l0(0, "127.0.0.1"), l1(0, "127.0.0.1");
            dp::Received got[2];
            std::exception_ptr rx_err[2];
            auto run_rx = [&](unsigned rank, ho::Listener& lis) {
                return std::thread([&, rank] {
                    try {
                        auto s = lis.accept();
                        // Single-lane receiver default (world=1) must reject a world=2 session unless opted in.
                        bool rejected_default = false;
                        try { (void)dp::read_meta(s->hello()); } catch (const std::runtime_error&) { rejected_default = true; }
                        require(rejected_default, "default read_meta rejects world=2 unless opted in");
                        got[rank] = dp::receive_state_file(*s, kLayers, 2U, rank);
                        s->reply(rank);
                    } catch (...) { rx_err[rank] = std::current_exception(); }
                });
            };
            std::thread r0 = run_rx(0, l0), r1 = run_rx(1, l1);
            const std::vector<ho::Endpoint> eps{{"127.0.0.1", l0.port(), ""}, {"127.0.0.1", l1.port(), ""}};
            const auto replies = dp::send_state_file(eps, state_blob, 202ULL, meta);
            r0.join(); r1.join();
            if (rx_err[0]) std::rethrow_exception(rx_err[0]);
            if (rx_err[1]) std::rethrow_exception(rx_err[1]);
            require(replies.size() == 2 && replies[0].status == 0 && replies[1].status == 1, "dual-lane DS41 replies");
            require(got[0].bytes == state_blob && got[1].bytes == state_blob, "dual-lane DS41 state frames byte-exact on both ranks");
        }
    }
    std::puts("PASS: handoff dual-lane direct ingress (slices, broadcast, no-HoL, barrier, peer-abort, DS41 frames)");
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc > 1 && std::string(argv[1]) == "--failure") { failed_write(); return 0; }
    if (argc > 1 && std::string(argv[1]) == "--rejection") { rejected_urgent(false); return 0; }
    if (argc > 1 && std::string(argv[1]) == "--stopped") { rejected_urgent(true); return 0; }
    if (argc > 1 && std::string(argv[1]) == "--dual-lane") { dual_lane_ingress(); return 0; }
    const bool mixed = argc > 1 && std::string(argv[1]) == "--mixed";
    ho::Listener la(0, "127.0.0.1"), lb(0, "127.0.0.1");
    std::atomic<bool> go{false};
    Receiver ra, rb;
    ra.run(la, &go);
    rb.run(lb, nullptr);
    ho::SenderOptions so;
    so.codec = mixed ? ho::Codec::bp_v1 : ho::Codec::identity;
    so.socket_buffer = 64 << 10;
    so.connect_timeout = std::chrono::seconds(20);
    auto a = std::make_unique<ho::Sender>(ho::Endpoint{"127.0.0.1", la.port(), ""}, ho::Hello{7, "lanes-test", 0, 1, {}}, so);
    auto b = std::make_unique<ho::Sender>(ho::Endpoint{"127.0.0.1", lb.port(), ""}, ho::Hello{8, "lanes-test", 0, 1, {}}, so);
    std::vector<std::vector<std::uint8_t>> data;
    for (unsigned i = 0; i < 2 * kBulkPieces; ++i)
        data.emplace_back(kBulkBytes, static_cast<std::uint8_t>(kBulk * 31 + i % kBulkPieces));
    std::vector<std::uint8_t> urgent(kUrgentBytes, static_cast<std::uint8_t>(kUrgent * 31 + 0));
    std::atomic<unsigned> released{0};
    {
        ho::Lanes lanes({a.get(), b.get()}, ho::Lanes::Options{kBulkBytes, true});
        for (unsigned i = 0; i < kBulkPieces; ++i)
            for (unsigned dst = 0; dst < 2; ++dst) {
                auto& d = data[dst * kBulkPieces + i];
                lanes.bulk(dst, {kBulk, i, 0, i, 1}, {strix::bp_codec::Region{d.data(), d.size(), 1}}, [&] { ++released; });
            }
        std::this_thread::sleep_for(std::chrono::milliseconds(300));  // the feeder fills what the slow receiver allows
        const strix::bp_codec::Region r{urgent.data(), urgent.size(), 1};
        lanes.urgent(0, {kUrgent, 0, 0, 0, 1}, {&r, 1}, [&] { ++released; });
        go = true;
        lanes.drain();
        require(a->finish().status == 0 && b->finish().status == 0, "replies");
        const auto st = lanes.stats();
        require(st.urgent_pieces == 1 && st.bulk_pieces == 2 * kBulkPieces && st.bulk_bytes == 2 * kBulkPieces * kBulkBytes, "stats");
    }
    ra.thread.join(); rb.thread.join();
    if (ra.error) std::rethrow_exception(ra.error);
    if (rb.error) std::rethrow_exception(rb.error);
    require(ra.codec == so.codec && rb.codec == so.codec, "negotiated codec");
    require(released.load() == 2 * kBulkPieces + 1, "every release ran once");
    require(ra.order.size() == kBulkPieces + 1 && rb.order.size() == kBulkPieces, "every piece arrived");
    std::size_t at = ra.order.size();
    for (std::size_t i = 0; i < ra.order.size(); ++i) if (ra.order[i].first == kUrgent) at = i;
    std::printf("urgent piece delivered at position %zu of %zu (FIFO: %u)\n", at, ra.order.size(), kBulkPieces);
    if (!mixed) require(at < kBulkPieces / 2, "urgent piece must overtake the queued bulk");
    for (unsigned i = 0, k = 0; i < ra.order.size(); ++i)
        if (ra.order[i].first == kBulk) require(ra.order[i].second == k++, "bulk keeps its order");

    // abort: queued bulk is released exactly once, later bulk is refused (and released)
    {
        ho::Listener lc(0, "127.0.0.1");
        Receiver rc;
        std::atomic<bool> never{false};
        rc.run(lc, &never);
        auto c = std::make_unique<ho::Sender>(ho::Endpoint{"127.0.0.1", lc.port(), ""}, ho::Hello{9, "lanes-test", 0, 1, {}}, so);
        std::atomic<unsigned> dropped{0};
        {
            ho::Lanes lanes({c.get()}, ho::Lanes::Options{kBulkBytes, true});
            for (unsigned i = 0; i < kBulkPieces; ++i)
                lanes.bulk(0, {kBulk, i, 0, i, 1}, {strix::bp_codec::Region{data[i].data(), data[i].size(), 1}}, [&] { ++dropped; });
            lanes.abort();
            bool refused = false;
            try { lanes.bulk(0, {kBulk, 0, 0, 0, 1}, {strix::bp_codec::Region{data[0].data(), 1, 1}}, [&] { ++dropped; }); }
            catch (const std::runtime_error&) { refused = true; }
            require(refused, "bulk after abort is refused");
        }
        c->abort("test");
        c.reset();  // the Sender releases what it was handed
        never = true;
        lc.shutdown();
        rc.thread.join();
        require(dropped.load() == kBulkPieces + 1, "abort releases every callback once");
    }
    std::puts("PASS: handoff lanes (urgent overtakes bulk, manifest, abort releases)");
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
