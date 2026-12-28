// Seam pipe CRC over a verifying transport (include/strix/pair/pipe.hpp, PipeOptions::delivery_verified): the host
// piece CRC is skipped on both ends, the wire keeps its size (the CRC slot is 0), the payload arrives intact, and
// ranks that disagree fail closed on a checking receiver instead of passing silently.
#include "strix/pair/pipe.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
int failures = 0;
void require(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; }
}
// One ordered byte stream (one direction of a loopback transport); records what crossed it.
class Stream {
public:
    void send(std::span<const std::byte> data) {
        std::lock_guard lock(mutex_);
        bytes_.insert(bytes_.end(), data.begin(), data.end());
        log_.insert(log_.end(), data.begin(), data.end());
        cv_.notify_all();
    }
    void receive(std::span<std::byte> data) {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return aborted_ || bytes_.size() >= data.size(); });
        if (aborted_) throw std::runtime_error("loopback aborted");
        std::copy_n(bytes_.begin(), data.size(), data.begin());
        bytes_.erase(bytes_.begin(), bytes_.begin() + static_cast<std::ptrdiff_t>(data.size()));
    }
    void abort() { std::lock_guard lock(mutex_); aborted_ = true; cv_.notify_all(); }
    std::vector<std::byte> log() { std::lock_guard lock(mutex_); return log_; }
private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::byte> bytes_;
    std::vector<std::byte> log_;
    bool aborted_ = false;
};
struct Channel {
    Stream ab, ba;  // rank 0 -> rank 1 (header, CRC slots, pieces), rank 1 -> rank 0 (ACKs)
    void abort() { ab.abort(); ba.abort(); }
};
constexpr std::uint64_t magic = 0x43524354ULL;
std::byte pattern(std::uint64_t chunk, std::size_t i) { return static_cast<std::byte>((chunk * 29U + i * 13U + 5U) & 0xffU); }

struct Result {
    std::string error[2];
    bool payload_ok = true;
    std::vector<std::byte> forward;
};
// Rank 0 produces `chunks` frames of `bytes` each; rank 1 checks every byte. verified[r]: rank r's option.
Result run(std::array<bool, 2> verified, std::size_t bytes, std::uint64_t chunks, bool recheck_sender = false) {
    Channel channel;
    Result result;
    const auto body = [&](unsigned rank) {
        try {
            strix::pair::PipeOptions options;
            options.validate = [](const strix::pair::PipeHeader& header, std::uint64_t sequence) {
                if (header[0] != magic || header[1] != sequence) throw std::runtime_error("engine header mismatch");
                return static_cast<std::size_t>(header[3]);
            };
            options.delivery_verified = verified[rank];
            options.recheck_sent = recheck_sender && rank == 0U;
            auto& out = rank == 0U ? channel.ab : channel.ba;
            auto& in = rank == 0U ? channel.ba : channel.ab;
            strix::pair::Pipe pipe(rank, chunks, [&out](std::span<const std::byte> d) { out.send(d); },
                [&in](std::span<std::byte> d) { in.receive(d); }, [&channel] { channel.abort(); }, options);
            for (std::uint64_t c = 0; c < chunks; ++c) {
                auto& frame = pipe.acquire(c);
                if (rank == 0U) {
                    frame.header[0] = magic; frame.header[1] = c; frame.header[3] = bytes; frame.header[41] = chunks;
                    frame.resize(bytes);
                    for (std::size_t i = 0; i < bytes; ++i) frame.payload[i] = pattern(c, i);
                } else {
                    for (std::size_t i = 0; i < bytes; ++i)
                        if (frame.payload[i] != pattern(c, i)) { result.payload_ok = false; break; }
                }
                pipe.release(c);
            }
            pipe.finish(chunks);
        } catch (const std::exception& e) {
            result.error[rank] = e.what();
            channel.abort();
        }
    };
    std::thread r0(body, 0U), r1(body, 1U);
    r0.join(); r1.join();
    result.forward = channel.ab.log();
    return result;
}
std::uint32_t slot(const std::vector<std::byte>& wire, std::size_t offset) {
    std::uint32_t value = 0;
    if (wire.size() >= offset + sizeof value) std::memcpy(&value, wire.data() + offset, sizeof value);
    return value;
}
std::uint32_t host_crc(std::uint64_t chunk, std::size_t bytes) {
    std::vector<std::byte> payload(bytes);
    for (std::size_t i = 0; i < bytes; ++i) payload[i] = pattern(chunk, i);
    strix::pair::SeamCrc crc;
    crc.update(payload);
    return crc.value();
}
constexpr std::size_t header_bytes = sizeof(strix::pair::PipeHeader);

// Two-phase link teardown (dist::Communicator::signal_cancel / retire_cancelled). A pipe stops by calling its abort
// callback BEFORE joining its worker, and the worker may be inside the link (a host-routed piece in start_host()/finish()).
// The callback therefore only signals; the link's storage is retired after the pipe joined. `Link` models the
// communicator: `inside` is the worker standing in a link call, `freed` the retired progress state.
struct FakeLink {
    std::mutex mutex;
    std::condition_variable cv;
    bool signalled = false;
    std::atomic<bool> inside{false}, freed{false};
    std::atomic<int> used_after_free{0};
    void signal() { std::lock_guard lock(mutex); signalled = true; cv.notify_all(); }
    void retire() {
        if (inside.load()) used_after_free.fetch_add(1);  // retiring while a thread is still in a link call
        freed.store(true);
    }
    // A link call that blocks until the cancellation, then still touches the state it holds (progress_ in the real one).
    void blocking_call() {
        inside.store(true);
        std::unique_lock lock(mutex);
        cv.wait(lock, [&] { return signalled; });
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the wake-to-return window of the real wait
        if (freed.load()) used_after_free.fetch_add(1);
        inside.store(false);
        throw std::runtime_error("link cancelled");
    }
};
// retire_in_callback = true is the old order (the abort callback retires): the check must catch it.
int teardown_violations(bool retire_in_callback) {
    FakeLink link;
    {
        strix::pair::PipeOptions options;
        options.validate = [](const strix::pair::PipeHeader&, std::uint64_t) { return std::size_t{0}; };
        strix::pair::Pipe pipe(0U, 1U, [&link](std::span<const std::byte>) { link.blocking_call(); },
            [](std::span<std::byte>) { throw std::runtime_error("unused receive"); },
            [&] { link.signal(); if (retire_in_callback) link.retire(); }, options);
        auto& frame = pipe.acquire(0U);
        frame.header[0] = magic; frame.header[1] = 0U; frame.header[3] = 16U; frame.header[41] = 1U;
        frame.resize(16U);
        pipe.release(0U);
        while (!link.inside.load()) std::this_thread::yield();  // the worker is inside the link call
    }  // ~Pipe: abort callback (signal) -> join
    require(!link.freed.load() || retire_in_callback, "the pipe teardown retired nothing before the owner did");
    link.retire();  // phase 2: after the join
    return link.used_after_free.load();
}

// Exact legacy byte-at-a-time SeamCrc table reference for wire-compatibility verification.
std::uint32_t legacy_bytewise_update(std::uint32_t raw_crc, std::span<const std::byte> bytes) noexcept {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> values{};
        for (std::uint32_t index = 0; index < 256U; ++index) {
            auto value = index;
            for (unsigned bit = 0; bit < 8U; ++bit) value = (value >> 1U) ^ ((value & 1U) ? 0x82f63b78U : 0U);
            values[index] = value;
        }
        return values;
    }();
    std::uint32_t crc = raw_crc;
    for (const auto value : bytes) crc = table[(crc ^ std::to_integer<unsigned>(value)) & 255U] ^ (crc >> 8U);
    return crc;
}
std::uint32_t legacy_bytewise_crc(std::span<const std::byte> bytes) noexcept {
    return ~legacy_bytewise_update(0xffffffffU, bytes);
}
std::uint32_t seam_crc_oneshot(std::span<const std::byte> bytes) noexcept {
    strix::pair::SeamCrc crc;
    crc.update(bytes);
    return crc.value();
}

void verify_seam_crc_exactness() {
    // 1. Standard RFC 3720 / Castagnoli vectors.
    {
        require(seam_crc_oneshot({}) == 0x00000000U, "SeamCrc empty vector");
        const char* digits = "123456789";
        const std::span<const std::byte> digits_span(reinterpret_cast<const std::byte*>(digits), 9U);
        require(seam_crc_oneshot(digits_span) == 0xe3069283U, "SeamCrc '123456789' vector");
        require(legacy_bytewise_crc(digits_span) == 0xe3069283U, "legacy table '123456789' vector");
        std::array<std::byte, 32> zeros{};
        std::array<std::byte, 32> ones{};
        ones.fill(std::byte{0xff});
        require(seam_crc_oneshot(zeros) == 0x8a9136aaU, "SeamCrc 32x0x00 vector");
        require(seam_crc_oneshot(ones) == 0x62a8ab43U, "SeamCrc 32x0xff vector");
    }

    // Deterministic corpus large enough for 3-way parallel (12 KiB+), vector (256 B+), and unaligned starts.
    std::mt19937 rng(0x5eed32cU);
    std::vector<std::byte> corpus(80000U);
    for (auto& b : corpus) b = static_cast<std::byte>(rng() & 0xffU);

    // 2. Exhaustive lengths 0..4096.
    for (std::size_t len = 0; len <= 4096U; ++len) {
        const auto span = std::span<const std::byte>(corpus).subspan(0, len);
        const auto expected = legacy_bytewise_crc(span);
        const auto got = seam_crc_oneshot(span);
        if (got != expected) {
            require(false, "SeamCrc mismatch at length " + std::to_string(len));
            break;
        }
    }

    // 3. Unaligned starts (0..63) across small, edge, and large multi-chain/vector lengths.
    const std::array<std::size_t, 28> unaligned_lengths{
        0U,     1U,     2U,     3U,     4U,     5U,     7U,     8U,     9U,     15U,    16U,    17U,    31U,    63U,
        64U,    255U,   256U,   257U,   1023U,  1024U,  1025U,  4095U,  4096U,  8192U,  12287U, 12288U, 12289U, 24581U};
    for (std::size_t offset = 0; offset < 64U; ++offset) {
        for (const std::size_t len : unaligned_lengths) {
            const auto span = std::span<const std::byte>(corpus).subspan(offset, len);
            const auto expected = legacy_bytewise_crc(span);
            if (seam_crc_oneshot(span) != expected || strix::crc32c::compute(span, false) != expected ||
                strix::crc32c::compute(span, true) != expected) {
                require(false, "SeamCrc unaligned mismatch at offset=" + std::to_string(offset) +
                                   " len=" + std::to_string(len));
                return;
            }
        }
    }

    // 4. Split streaming updates (2-way, 3-way, and multi-chunk with empty updates and threshold crossings).
    {
        // All 2-way splits of a 2053-byte unaligned span.
        const auto span = std::span<const std::byte>(corpus).subspan(5U, 2053U);
        const auto expected = legacy_bytewise_crc(span);
        for (std::size_t cut = 0; cut <= span.size(); ++cut) {
            strix::pair::SeamCrc crc;
            crc.update(span.subspan(0, cut));
            crc.update({});
            crc.update(span.subspan(cut));
            if (crc.value() != expected) {
                require(false, "SeamCrc 2-way split mismatch at cut=" + std::to_string(cut));
                return;
            }
        }
    }
    {
        // Multi-chunk splits crossing SSE4.2 / vector (1 KiB) / 3-way parallel (12 KiB) boundaries.
        const auto span = std::span<const std::byte>(corpus).subspan(13U, 40000U);
        const auto expected = legacy_bytewise_crc(span);
        const std::array<std::size_t, 12> chunk_sizes{
            0U, 1U, 3U, 7U, 16U, 257U, 1024U, 12289U, 0U, 13000U, 4096U, 99999U};
        strix::pair::SeamCrc streamed;
        std::size_t pos = 0;
        for (const std::size_t step : chunk_sizes) {
            const std::size_t take = std::min(step, span.size() - pos);
            streamed.update(span.subspan(pos, take));
            pos += take;
        }
        require(pos == span.size(), "streaming split covered full span");
        require(streamed.value() == expected, "SeamCrc multi-chunk streaming matches legacy bytewise table");

        // Random multi-chunk splits across various offsets and sizes.
        for (unsigned trial = 0; trial < 200U; ++trial) {
            const std::size_t offset = rng() % 64U;
            const std::size_t total = rng() % 30000U;
            const auto s = std::span<const std::byte>(corpus).subspan(offset, total);
            strix::pair::SeamCrc crc;
            std::size_t cursor = 0;
            while (cursor < s.size()) {
                const std::size_t remaining = s.size() - cursor;
                const std::size_t take = (rng() % 8U == 0U) ? 0U : (rng() % std::min<std::size_t>(remaining, 15000U) + 1U);
                crc.update(s.subspan(cursor, take));
                cursor += take;
            }
            if (crc.value() != legacy_bytewise_crc(s)) {
                require(false, "SeamCrc random split mismatch on trial " + std::to_string(trial));
                return;
            }
        }
    }

    // 5. SeamCrc::append concatenation matches single-pass legacy bytewise CRC.
    {
        const auto full = std::span<const std::byte>(corpus).subspan(7U, 30007U);
        const std::array<std::size_t, 4> parts{13U, 4096U, 16385U, full.size() - (13U + 4096U + 16385U)};
        strix::pair::SeamCrc combined;
        std::size_t pos = 0;
        for (const std::size_t len : parts) {
            strix::pair::SeamCrc piece;
            piece.update(full.subspan(pos, len));
            combined.append(piece.value(), len);
            pos += len;
        }
        require(combined.value() == legacy_bytewise_crc(full), "SeamCrc::append matches legacy bytewise CRC");
    }

    // 6. Direct backend streaming check with non-default initial raw CRC states.
    {
        const std::array<std::uint32_t, 4> seeds{0xffffffffU, 0x00000000U, 0x12345678U, 0xa5a55a5aU};
        const std::array<std::size_t, 7> lens{0U, 1U, 15U, 256U, 1025U, 12289U, 26000U};
        for (const std::uint32_t seed : seeds) {
            for (const std::size_t len : lens) {
                const auto s = std::span<const std::byte>(corpus).subspan(3U, len);
                const auto ref_raw = legacy_bytewise_update(seed, s);
                require(strix::crc32c::detail::update_software(seed, s) == ref_raw, "software streaming raw state");
                require(strix::crc32c::update(seed, s, false) == ref_raw, "dispatch(parallel=false) streaming raw state");
                require(strix::crc32c::update(seed, s, true) == ref_raw, "dispatch(parallel=true) streaming raw state");
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
                if (strix::crc32c::detail::sse42_available()) {
                    require(strix::crc32c::detail::update_sse42(seed, s) == ref_raw, "sse42 streaming raw state");
                    require(strix::crc32c::detail::update_parallel(seed, s) == ref_raw, "parallel streaming raw state");
                }
                if (strix::crc32c::detail::vector_available()) {
                    require(strix::crc32c::detail::update_vector(seed, s) == ref_raw, "vector streaming raw state");
                }
#endif
            }
        }
    }
}
}  // namespace

int main() {
    verify_seam_crc_exactness();
    require(teardown_violations(false) == 0, "signal, join, retire: no link state used after retirement");
    require(teardown_violations(true) != 0, "control: retiring inside the abort callback is detected (the old order)");
    const std::size_t small = 4099;
    {  // Incumbent: both ranks check; the slot carries the host CRC.
        const auto r = run({false, false}, small, 3U);
        require(r.error[0].empty() && r.error[1].empty(), "checked pipe: " + r.error[0] + " / " + r.error[1]);
        require(r.payload_ok, "checked pipe: payload intact");
        require(slot(r.forward, header_bytes) == host_crc(0U, small), "checked pipe: CRC slot is the piece CRC");
    }
    const auto checked_wire = run({false, false}, small, 3U).forward.size();
    {  // Verifying transport: no host CRC, same wire size, CRC slot 0, payload intact.
        const auto r = run({true, true}, small, 3U);
        require(r.error[0].empty() && r.error[1].empty(), "verified pipe: " + r.error[0] + " / " + r.error[1]);
        require(r.payload_ok, "verified pipe: payload intact");
        require(r.forward.size() == checked_wire, "verified pipe: wire size unchanged");
        require(slot(r.forward, header_bytes) == 0U, "verified pipe: the sender skipped the piece CRC");
    }
    {  // Two pieces (a frame above seam_piece_bytes): every slot 0, payload intact.
        const std::size_t big = strix::pair::seam_piece_bytes + 257U;
        const auto r = run({true, true}, big, 1U);
        require(r.error[0].empty() && r.error[1].empty(), "verified two-piece pipe: " + r.error[0] + " / " + r.error[1]);
        require(r.payload_ok, "verified two-piece pipe: payload intact");
        require(slot(r.forward, header_bytes) == 0U &&
                slot(r.forward, header_bytes + 4U + strix::pair::seam_piece_bytes) == 0U, "verified two-piece pipe: both slots 0");
    }
    {  // Ranks disagree, checking receiver: fails closed with a named piece CRC mismatch.
        const auto r = run({true, false}, small, 2U);
        require(r.error[1].find("piece CRC mismatch") != std::string::npos,
            "skipping sender + checking receiver must fail closed, got: '" + r.error[1] + "'");
    }
    {  // Ranks disagree, skipping receiver: the transport checked the bytes; the sender's CRC is simply not read.
        const auto r = run({false, true}, small, 2U);
        require(r.error[0].empty() && r.error[1].empty() && r.payload_ok, "checking sender + skipping receiver: " + r.error[1]);
    }
    {  // recheck_sent keeps the sender's CRC (it compares against it), even on a verifying transport.
        const auto r = run({true, true}, small, 2U, true);
        require(r.error[0].empty() && r.error[1].empty() && r.payload_ok, "recheck sender: " + r.error[0]);
        require(slot(r.forward, header_bytes) == host_crc(0U, small), "recheck sender: CRC slot is the piece CRC");
    }
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("pair pipe CRC tests: PASS\n");
    return 0;
}
