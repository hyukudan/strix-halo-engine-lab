// Host loopback unit tests for strix/serve/pair_serial_control.hpp (PR-5.3).
// Covers:
//   - Normal request framing + prompt IDs + digest match
//   - Prompt hash mismatch rejection (follower aborts cleanly)
//   - Digest mismatch rejection (follower aborts cleanly)
//   - Bad magic / bad version / bad lockstep round / non-monotonic request_seq rejection
//   - keepalive round-trip (5 s heartbeat constant < 120 s USB4 timeout)
//   - shutdown clean exit
//   - DecodeControlWord continue / stop (cancel) / bad_flag propagation & validation
//   - long -> short -> long request sequencing (plus identical back-to-back long prompts)
#include "strix/serve/pair_serial_control.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

template <class Fn>
void check_throws(Fn&& fn, const char* what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, what);
}

struct BytePipe {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::byte> buf;
    bool closed = false;

    void write(std::span<const std::byte> data) {
        std::lock_guard<std::mutex> lock(mu);
        if (closed) throw std::runtime_error("pipe closed on write");
        buf.insert(buf.end(), data.begin(), data.end());
        cv.notify_all();
    }

    void read(std::span<std::byte> out) {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return buf.size() >= out.size() || closed; });
        if (buf.size() < out.size()) throw std::runtime_error("pipe closed on read");
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = buf.front();
            buf.pop_front();
        }
    }

    void close() {
        std::lock_guard<std::mutex> lock(mu);
        closed = true;
        cv.notify_all();
    }
};

struct LoopbackPair {
    BytePipe r0_to_r1;
    BytePipe r1_to_r0;

    strix::serve::pair_control::ByteTransport rank0() {
        return {
            [this](std::span<const std::byte> d) { r0_to_r1.write(d); },
            [this](std::span<std::byte> d) { r1_to_r0.read(d); },
        };
    }

    strix::serve::pair_control::ByteTransport rank1() {
        return {
            [this](std::span<const std::byte> d) { r1_to_r0.write(d); },
            [this](std::span<std::byte> d) { r0_to_r1.read(d); },
        };
    }
};

namespace pc = strix::serve::pair_control;
namespace ho = strix::pair::handoff;

void test_normal_request_and_shutdown() {
    LoopbackPair pair;
    std::vector<std::int32_t> observed_prompt;
    std::uint64_t observed_seq = 0;
    bool shutdown_seen = false;

    pc::FollowerCallbacks cb;
    cb.verify_request = [](const pc::RequestFrame& f, std::span<const std::int32_t>) {
        return pc::compute_request_digest(f);
    };
    cb.run_request = [&](const pc::RequestFrame& f, std::span<const std::int32_t> ids) {
        observed_seq = f.request_seq;
        observed_prompt.assign(ids.begin(), ids.end());
    };
    cb.on_shutdown = [&] { shutdown_seen = true; };

    pc::FollowerLoop follower(pair.rank1(), pc::Lockstep(1U), std::move(cb));
    pc::FollowerResult f_res;
    std::thread t([&] { f_res = follower.run(); });

    auto tx0 = pair.rank0();
    pc::Lockstep lock0(0U);
    const std::vector<std::int32_t> prompt{101, 202, 303, 404, 505};
    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, true, true};
    const pc::RequestFrame req = pc::make_request_frame(lock0, 1ULL, route, prompt, 8192U, 256U, true, 16U);

    pc::send_request_frame(tx0, req);
    pc::send_prompt_ids(tx0, prompt);
    const std::uint64_t local_d = pc::compute_request_digest(req);
    const std::uint64_t peer_d = pc::exchange_digest(tx0, local_d, 0U);
    check(peer_d == local_d, "normal request digest match");
    lock0.accept({req.round, req.ack_round, 1U});

    pc::send_shutdown(tx0, lock0, 2ULL);
    t.join();

    check(f_res.exit == pc::FollowerExit::shutdown, "normal shutdown exit");
    check(f_res.requests_handled == 1ULL, "normal requests_handled == 1");
    check(observed_seq == 1ULL, "normal observed request_seq == 1");
    check(observed_prompt == prompt, "normal prompt round-trip exact");
    check(shutdown_seen, "normal on_shutdown invoked");
}

void test_keepalive_round_trip() {
    check(pc::kDefaultKeepaliveInterval < pc::kUsb4NoProgressTimeout,
          "keepalive interval strictly below USB4 timeout");
    check(pc::kDefaultKeepaliveInterval.count() == 5, "keepalive interval is 5s");
    check(pc::kUsb4NoProgressTimeout.count() == 120, "USB4 timeout constant is 120s");

    LoopbackPair pair;
    std::vector<std::uint64_t> ka_seqs;
    pc::FollowerCallbacks cb;
    cb.on_keepalive = [&](std::uint64_t seq) { ka_seqs.push_back(seq); };

    pc::FollowerLoop follower(pair.rank1(), pc::Lockstep(1U), std::move(cb));
    pc::FollowerResult f_res;
    std::thread t([&] { f_res = follower.run(); });

    auto tx0 = pair.rank0();
    pc::Lockstep lock0(0U);
    pc::send_keepalive(tx0, lock0, 10ULL);
    pc::send_keepalive(tx0, lock0, 10ULL);
    pc::send_keepalive(tx0, lock0, 11ULL);
    pc::send_shutdown(tx0, lock0, 12ULL);
    t.join();

    check(f_res.exit == pc::FollowerExit::shutdown, "keepalive shutdown exit");
    check(f_res.keepalives_handled == 3ULL, "keepalive count == 3");
    check(ka_seqs.size() == 3U && ka_seqs[0] == 10ULL && ka_seqs[2] == 11ULL, "keepalive seqs matched");
}

void test_prompt_hash_mismatch_rejected() {
    LoopbackPair pair;
    bool aborted = false;
    bool ran = false;

    pc::FollowerCallbacks cb;
    cb.run_request = [&](const pc::RequestFrame&, std::span<const std::int32_t>) { ran = true; };
    cb.on_abort = [&](const std::string&) { aborted = true; };

    pc::FollowerLoop follower(pair.rank1(), pc::Lockstep(1U), std::move(cb));
    pc::FollowerResult f_res;
    std::thread t([&] { f_res = follower.run(); });

    auto tx0 = pair.rank0();
    pc::Lockstep lock0(0U);
    const std::vector<std::int32_t> prompt{1, 2, 3, 4};
    std::vector<std::int32_t> corrupted{1, 2, 999, 4};
    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, true, false};
    const pc::RequestFrame req = pc::make_request_frame(lock0, 1ULL, route, prompt, 8192U, 64U, false, 0U);

    pc::send_request_frame(tx0, req);
    pc::send_prompt_ids(tx0, corrupted);
    t.join();

    check(f_res.exit == pc::FollowerExit::aborted, "prompt hash mismatch aborted");
    check(aborted, "prompt hash mismatch invoked on_abort");
    check(!ran, "prompt hash mismatch did not execute request");
    check(f_res.error.find("prompt hash") != std::string::npos, "prompt hash error message");
}

void test_digest_mismatch_rejected() {
    LoopbackPair pair;
    bool aborted = false;
    bool ran = false;

    pc::FollowerCallbacks cb;
    cb.verify_request = [](const pc::RequestFrame& f, std::span<const std::int32_t>) {
        return pc::compute_request_digest(f) ^ 0xDEADBEEFULL;
    };
    cb.run_request = [&](const pc::RequestFrame&, std::span<const std::int32_t>) { ran = true; };
    cb.on_abort = [&](const std::string&) { aborted = true; };

    pc::FollowerLoop follower(pair.rank1(), pc::Lockstep(1U), std::move(cb));
    pc::FollowerResult f_res;
    std::thread t([&] { f_res = follower.run(); });

    auto tx0 = pair.rank0();
    pc::Lockstep lock0(0U);
    const std::vector<std::int32_t> prompt{10, 20, 30};
    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, true, true};
    const pc::RequestFrame req = pc::make_request_frame(lock0, 1ULL, route, prompt, 8192U, 32U, true, 8U);

    pc::send_request_frame(tx0, req);
    pc::send_prompt_ids(tx0, prompt);
    const std::uint64_t peer_d = pc::exchange_digest(tx0, pc::compute_request_digest(req), 0U);
    check(peer_d != pc::compute_request_digest(req), "leader saw mismatched peer digest");
    t.join();

    check(f_res.exit == pc::FollowerExit::aborted, "digest mismatch aborted");
    check(aborted, "digest mismatch invoked on_abort");
    check(!ran, "digest mismatch did not execute request");
    check(f_res.error.find("digest mismatch") != std::string::npos, "digest mismatch error message");
}

void test_header_validation_failures() {
    const std::vector<std::int32_t> prompt{7, 8, 9};
    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, false, false};

    {
        pc::Lockstep l0(0U), l1(1U);
        auto f = pc::make_request_frame(l0, 1ULL, route, prompt, 8192U, 16U, false, 0U);
        f.magic ^= 1U;
        check_throws([&] { pc::validate_request_frame(f, l1); }, "bad magic rejected");
    }
    {
        pc::Lockstep l0(0U), l1(1U);
        auto f = pc::make_request_frame(l0, 1ULL, route, prompt, 8192U, 16U, false, 0U);
        f.version += 1U;
        check_throws([&] { pc::validate_request_frame(f, l1); }, "bad version rejected");
    }
    {
        pc::Lockstep l0(0U), l1(1U, 1U);
        auto f = pc::make_request_frame(l0, 1ULL, route, prompt, 8192U, 16U, false, 0U);
        check_throws([&] { pc::validate_request_frame(f, l1); }, "bad lockstep round rejected");
    }
    {
        pc::Lockstep l0(0U), l1(1U);
        auto f = pc::make_request_frame(l0, 1ULL, route, prompt, 8192U, 16U, false, 0U);
        f.digest ^= 1ULL;
        check_throws([&] { pc::validate_request_frame(f, l1); }, "corrupted frame digest rejected");
    }
    {
        pc::Lockstep l0(0U), l1(1U);
        auto f = pc::make_request_frame(l0, 1ULL, route, prompt, 8192U, 16U, false, 0U);
        f.reserved[0] = 1U;
        check_throws([&] { pc::validate_request_frame(f, l1); }, "non-zero reserved byte rejected");
    }
    check_throws([&] { pc::validate_request_seq(5ULL, true, 5ULL); }, "duplicate request_seq rejected");
    check_throws([&] { pc::validate_request_seq(5ULL, true, 4ULL); }, "regressing request_seq rejected");
}

void test_decode_control_word() {
    LoopbackPair pair;
    auto tx0 = pair.rank0();
    auto tx1 = pair.rank1();

    // Continue word
    pc::DecodeControlWord w0;
    w0.round = 0ULL;
    w0.request_seq = 42ULL;
    w0.pos = 100;
    w0.token = 777;
    w0.cont = 1U;
    w0.bad_flag = 0U;
    pc::send_decode_control(tx0, w0);
    const auto r0 = pc::recv_decode_control(tx1);
    pc::validate_decode_control_word(r0, 0ULL, 42ULL);
    check(r0.should_continue() && !r0.is_bad() && r0.pos == 100 && r0.token == 777, "decode control continue");

    // Stop / cancel word
    pc::DecodeControlWord w1 = w0;
    w1.round = 1ULL;
    w1.pos = 101;
    w1.token = 888;
    w1.cont = 0U;
    pc::send_decode_control(tx0, w1);
    const auto r1 = pc::recv_decode_control(tx1);
    pc::validate_decode_control_word(r1, 1ULL, 42ULL);
    check(!r1.should_continue() && !r1.is_bad() && r1.pos == 101 && r1.token == 888, "decode control stop/cancel");

    // bad_flag word (non-finite logits on one rank)
    pc::DecodeControlWord w2 = w0;
    w2.round = 2ULL;
    w2.cont = 1U;
    w2.bad_flag = 1U;
    pc::send_decode_control(tx0, w2);
    const auto r2 = pc::recv_decode_control(tx1);
    pc::validate_decode_control_word(r2, 2ULL, 42ULL);
    check(!r2.should_continue() && r2.is_bad(), "decode control bad_flag forces stop");

    // Mismatched seq rejected
    check_throws([&] { pc::validate_decode_control_word(r2, 2ULL, 43ULL); }, "decode control seq mismatch rejected");
    check_throws([&] { pc::validate_decode_control_word(r2, 3ULL, 42ULL); }, "decode control round mismatch rejected");
}

void test_long_short_long_sequencing() {
    LoopbackPair pair;
    std::vector<std::uint64_t> follower_seqs;

    pc::FollowerCallbacks cb;
    cb.run_request = [&](const pc::RequestFrame& f, std::span<const std::int32_t>) {
        follower_seqs.push_back(f.request_seq);
    };

    pc::FollowerLoop follower(pair.rank1(), pc::Lockstep(1U), std::move(cb));
    pc::FollowerResult f_res;
    std::thread t([&] { f_res = follower.run(); });

    auto tx0 = pair.rank0();
    pc::Lockstep lock0(0U);

    ho::Traits traits;
    traits.world = 2U;
    traits.has_full_weights = true;
    traits.supports_ring = true;
    traits.supports_tensor_decode = true;
    traits.supports_shared_weights = true;
    traits.supports_drafter = true;

    ho::Policy policy;
    policy.preferred_prefill = ho::Prefill::ring;
    policy.decode_route = ho::DecodeRoute::automatic;
    policy.allow_shared_weights = true;
    policy.allow_drafter = true;

    // 1. Long prompt (16384 -> ring + tp2) -> sent to rank 1
    std::vector<std::int32_t> long_prompt(16384, 42);
    const ho::Route r_long1 = ho::choose(long_prompt.size(), 8192U, traits, policy);
    check(r_long1.prefill == ho::Prefill::ring && r_long1.decode == ho::Decode::tensor, "long1 routes ring+tp2");
    {
        const auto f = pc::make_request_frame(lock0, 1ULL, r_long1, long_prompt, 8192U, 256U, true, 16U);
        pc::send_request_frame(tx0, f);
        pc::send_prompt_ids(tx0, long_prompt);
        const std::uint64_t d = pc::compute_request_digest(f);
        check(pc::exchange_digest(tx0, d, 0U) == d, "long1 digest match");
        lock0.accept({f.round, f.ack_round, 1U});
    }

    // 2. Short prompt (173 -> solo + solo) -> rank 0 only, NO wire traffic!
    const ho::Route r_short = ho::choose(173U, 8192U, traits, policy);
    check(r_short.prefill == ho::Prefill::solo && r_short.decode == ho::Decode::solo, "short routes solo+solo");
    // Rank 0 optionally sends keepalive while running short solo request
    pc::send_keepalive(tx0, lock0, 2ULL);

    // 3. Same long prompt again (seq 3 > seq 1) -> ring + tp2, distinguished by request_seq
    const ho::Route r_long2 = ho::choose(long_prompt.size(), 8192U, traits, policy);
    check(r_long2.prefill == ho::Prefill::ring && r_long2.decode == ho::Decode::tensor, "long2 routes ring+tp2");
    {
        const auto f = pc::make_request_frame(lock0, 3ULL, r_long2, long_prompt, 8192U, 256U, true, 16U);
        pc::send_request_frame(tx0, f);
        pc::send_prompt_ids(tx0, long_prompt);
        const std::uint64_t d = pc::compute_request_digest(f);
        check(pc::exchange_digest(tx0, d, 0U) == d, "long2 digest match");
        lock0.accept({f.round, f.ack_round, 1U});
    }

    pc::send_shutdown(tx0, lock0, 4ULL);
    t.join();

    check(f_res.exit == pc::FollowerExit::shutdown, "long-short-long shutdown exit");
    check(f_res.requests_handled == 2ULL, "follower handled exactly the 2 ring requests");
    check(f_res.keepalives_handled == 1ULL, "follower handled 1 keepalive during short turn");
    check(follower_seqs.size() == 2U && follower_seqs[0] == 1ULL && follower_seqs[1] == 3ULL,
          "follower saw seq 1 then seq 3");
}

} // namespace

int main() {
    test_normal_request_and_shutdown();
    test_keepalive_round_trip();
    test_prompt_hash_mismatch_rejected();
    test_digest_mismatch_rejected();
    test_header_validation_failures();
    test_decode_control_word();
    test_long_short_long_sequencing();
    if (failures != 0) {
        std::printf("FAILED %d checks\n", failures);
        return 1;
    }
    std::printf("PASS pair_serial_control_tests (all checks passed)\n");
    return 0;
}
