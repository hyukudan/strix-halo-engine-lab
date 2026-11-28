// Host control messages on the shared channel (xport::Channel::exchange_host): one GPU, two ranks in one process over
// the in-process memory pair, no model.
//   1. interleaved with device messages (send_copy + recv), host messages of 1, 120 and an above-inline-CRC size (the
//      deferred CRC sealed before return) deliver exactly the peer's bytes, and the device messages after them still
//      deliver exactly (the sequence and slot ring stay aligned on both ranks);
//   2. exchange_host() with an earlier send() not received is refused before anything is published;
//   3. a host message corrupted on receipt fails its own exchange_host() and the peer sees the same cause;
//   4. stream-ordered aliases exchange directly and preserve the sequence before the next caller-ordered message.
// Every wait is bounded by the channel timeout (5 s here), so a hang fails the test instead of blocking it.
#include <hip/hip_runtime.h>

#include "glm/xfer/glm_traits.hpp"
#include "xport/channel_device.hpp"
#include "xport/channel_impl.hip"
#include "strix/dist/communicator.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strix::xport {
template struct ChannelOptions<glm::xfer::GlmTraits>;
template class Channel<glm::xfer::GlmTraits>;
}  // namespace strix::xport

namespace {
using namespace strix;
using Traits = glm::xfer::GlmTraits;
using Chan = xport::Channel<Traits>;
using Tag = Traits::Tag;
using Kind = Traits::Kind;

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

std::uint8_t pattern(unsigned rank, unsigned msg, std::size_t i) {
    return static_cast<std::uint8_t>((rank * 151U + msg * 37U + static_cast<unsigned>(i) * 13U + 1U) & 0xFFU);
}

Chan::Options options(unsigned rank, hipStream_t s, std::uint64_t corrupt = 0) {
    Chan::Options o;
    o.rank = rank;
    o.capacity = 64U * 1024U;
    o.stream = s;
    o.publish = xport::Publish::producer;
    o.timeout = std::chrono::milliseconds(5000);
    o.test_corrupt_sequence = corrupt;
    return o;
}

std::atomic<int> failures{0};

void expect(bool ok, unsigned rank, const std::string& what) {
    if (ok) return;
    std::printf("FAIL rank %u: %s\n", rank, what.c_str());
    failures.fetch_add(1);
}

// Device message `msg` of `bytes`: the rank's pattern copied from a device buffer, the peer's checked on the host.
void device_message(Chan& x, hipStream_t s, unsigned rank, unsigned msg, std::size_t bytes, void* dbuf, std::uint64_t step) {
    std::vector<std::uint8_t> mine(bytes), got(bytes);
    for (std::size_t i = 0; i < bytes; ++i) mine[i] = pattern(rank, msg, i);
    hip_ok(hipMemcpyAsync(dbuf, mine.data(), bytes, hipMemcpyHostToDevice, s), "device message upload");
    x.send_copy(dbuf, bytes, Tag{Kind::control, 1U, step});
    const void* peer = x.recv();
    hip_ok(hipMemcpyAsync(got.data(), peer, bytes, hipMemcpyDeviceToHost, s), "device message read");
    hip_ok(hipStreamSynchronize(s), "device message sync");
    bool same = true;
    for (std::size_t i = 0; i < bytes; ++i) same = same && got[i] == pattern(1U - rank, msg, i);
    expect(same, rank, "device message " + std::to_string(msg) + " bytes differ");
}

void host_message(Chan& x, unsigned rank, unsigned msg, std::size_t bytes, std::uint64_t step) {
    std::vector<std::uint8_t> mine(bytes), got(bytes, 0);
    for (std::size_t i = 0; i < bytes; ++i) mine[i] = pattern(rank, msg, i);
    x.exchange_host(mine.data(), got.data(), bytes, Tag{Kind::control, 2U, step});
    bool same = true;
    for (std::size_t i = 0; i < bytes; ++i) same = same && got[i] == pattern(1U - rank, msg, i);
    expect(same, rank, "host message " + std::to_string(msg) + " (" + std::to_string(bytes) + " B) bytes differ");
}

template<class Side>
void pair_run(Side side, std::uint64_t corrupt1 = 0) {
    auto [ta, tb] = dist::memory_pair();
    auto run = [&](unsigned rank, std::unique_ptr<dist::Transport> t) {
        hipStream_t s = nullptr;
        void* dbuf = nullptr;
        try {
            hip_ok(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "stream");
            hip_ok(hipMalloc(&dbuf, 64U * 1024U), "device buffer");
            Chan x(std::move(t), options(rank, s, rank == 1U ? corrupt1 : 0U));
            side(x, s, rank, dbuf);
        } catch (const std::exception& e) {
            std::printf("FAIL rank %u: unexpected exception: %s\n", rank, e.what());
            failures.fetch_add(1);
        }
        if (dbuf) (void)hipFree(dbuf);
        if (s) (void)hipStreamDestroy(s);
    };
    std::thread b([&] { run(1U, std::move(tb)); });
    run(0U, std::move(ta));
    b.join();
}

void test_interleaved() {
    const std::size_t deferred = Chan::kInlineCrcMax + 4096U;
    pair_run([&](Chan& x, hipStream_t s, unsigned rank, void* dbuf) {
        unsigned msg = 0;
        std::uint64_t step = 0;
        for (int round = 0; round < 6; ++round) {  // more rounds than slots: the ring wraps under both message kinds
            device_message(x, s, rank, msg++, 4096U, dbuf, step++);
            host_message(x, rank, msg++, 1U, step++);
            host_message(x, rank, msg++, 120U, step++);
            device_message(x, s, rank, msg++, 20000U, dbuf, step++);
            host_message(x, rank, msg++, deferred, step++);
        }
        x.drain();
        expect(x.sent() == 30U, rank, "sequence count " + std::to_string(x.sent()) + " != 30");
        expect(x.stats().exchanges == 30U, rank, "channel exchanges " + std::to_string(x.stats().exchanges) + " != 30");
    });
    std::printf("interleaved device / host messages: %s\n", failures.load() ? "FAIL" : "PASS");
}

void test_refused_with_pending_send() {
    const int before = failures.load();
    pair_run([&](Chan& x, hipStream_t s, unsigned rank, void* dbuf) {
        std::vector<std::uint8_t> mine(64, 1), got(64, 0);
        hip_ok(hipMemsetAsync(dbuf, 7, 64, s), "fill");
        x.send_copy(dbuf, 64, Tag{Kind::control, 1U, 0});
        bool refused = false;
        try {
            x.exchange_host(mine.data(), got.data(), 64, Tag{Kind::control, 2U, 1});
        } catch (const std::logic_error&) {
            refused = true;
        }
        expect(refused, rank, "exchange_host() with a pending send() was not refused");
        expect(x.sent() == 1U, rank, "refused exchange_host() changed the sequence");
        (void)x.recv();
        hip_ok(hipStreamSynchronize(s), "sync");
        host_message(x, rank, 0U, 64U, 2U);  // the channel is still aligned after the refusal
        x.drain();
    });
    std::printf("refusal with an unreceived send: %s\n", failures.load() != before ? "FAIL" : "PASS");
}

void test_corrupt_fails() {
    const int before = failures.load();
    // Sequence 2 is a host message; rank 1 flips one received byte of it: its exchange_host() must throw.
    pair_run([&](Chan& x, hipStream_t s, unsigned rank, void* dbuf) {
        device_message(x, s, rank, 0U, 256U, dbuf, 0U);
        std::vector<std::uint8_t> mine(96), got(96, 0);
        for (std::size_t i = 0; i < mine.size(); ++i) mine[i] = pattern(rank, 1U, i);
        bool threw = false;
        try {
            x.exchange_host(mine.data(), got.data(), mine.size(), Tag{Kind::control, 2U, 1U});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (rank == 0U && !threw) {
            std::fill(got.begin(), got.end(), 0);
            try {
                x.exchange_host(mine.data(), got.data(), mine.size(), Tag{Kind::control, 2U, 2U});
            } catch (const std::runtime_error&) {
                threw = true;
            }
        }
        expect(threw, rank, "the pair did not fail on the bad frame");
        expect(x.pair_failure() == pair::Failure{1U, pair::FailureReason::protocol}, rank, "the originating rank or reason differs");
        expect(std::all_of(got.begin(), got.end(), [](auto byte) { return byte == 0; }), rank, "failed exchange published bytes");
    }, 2U);
    std::printf("corrupted host message fails its exchange: %s\n", failures.load() != before ? "FAIL" : "PASS");
}

void test_stream_ordered_host() {
    pair_run([](Chan& x, hipStream_t s, unsigned rank, void*) {
        constexpr std::size_t bytes = 256;
        void* mapped = nullptr;
        hip_ok(hipHostMalloc(&mapped, bytes * 2, hipHostMallocMapped | hipHostMallocCoherent), "coherent aliases");
        auto* tx = static_cast<std::uint8_t*>(mapped);
        auto* rx = tx + bytes;
        try {
            std::memset(tx, static_cast<int>(rank + 1U), bytes);
            x.exchange_host(tx, rx, bytes, Tag{Kind::control, 3U, 0U}, Chan::HostOrdering::stream);
            hip_ok(hipStreamSynchronize(s), "coherent exchange");
            x.drain();
            expect(std::all_of(rx, rx + bytes, [&](auto byte) { return byte == 2U - rank; }), rank, "direct alias received wrong bytes");
            host_message(x, rank, 0U, 120U, 1U);
            expect(x.sent() == 2U, rank, "coherent alias changed the host sequence");
        } catch (...) {
            try {
                x.drain();
                if (hipStreamSynchronize(s) == hipSuccess) (void)hipHostFree(mapped);
            } catch (...) {}
            throw;
        }
        hip_ok(hipHostFree(mapped), "free coherent aliases");
    });
}
}  // namespace

int main() {
    try {
        test_interleaved();
        test_refused_with_pending_send();
        test_corrupt_fails();
        test_stream_ordered_host();
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s host exchange tests\n", failures.load() ? "FAIL" : "PASS");
    return failures.load() ? 1 : 0;
}
