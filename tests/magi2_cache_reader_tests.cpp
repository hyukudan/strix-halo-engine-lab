#include "strix/exec/expert_tier_cache.hpp"
#include "strix/models/magi2/magi2_win_async_reader.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using Cache = strix::exec::ExpertTierCache;
using enum Cache::Tier;
using enum Cache::Result;
using enum Cache::State;

void check(bool ok, int line) {
    if (!ok) throw std::runtime_error("check failed at line " + std::to_string(line));
}
#define CHECK(expr) check((expr), __LINE__)

Cache::Ticket fill(Cache& cache, Cache::Key key) {
    auto r = cache.request(key);
    CHECK(r.result == miss);
    CHECK(cache.complete(r.ticket, reading, true));
    return r.ticket;
}

void lifecycle() {
    Cache host(ram, 1), gpu(device, 1);
    auto src = fill(host, 7);
    CHECK(host.state(src) == ready && host.lease(src));
    auto r = gpu.request(7);
    CHECK(r.result == miss);
    auto t = r.ticket;
    CHECK(!gpu.complete(src, reading, true));
    CHECK(!gpu.complete(t, h2d, true));
    auto duplicate = gpu.request(7);
    CHECK(duplicate.result == pending && duplicate.ticket == t);
    CHECK(!gpu.lease(t) && gpu.request(8).result == busy);
    CHECK(gpu.complete(t, reading, true));
    CHECK(gpu.state(t) == h2d && gpu.request(7).result == pending);
    CHECK(!gpu.complete(t, reading, true));
    CHECK(gpu.complete(t, h2d, true) && host.release(src));
    CHECK(gpu.state(t) == ready && gpu.request(8).result == busy);
    CHECK(gpu.lease(t) && gpu.lease(duplicate.ticket));
    CHECK(gpu.release(t) && gpu.state(t) == leased);
    CHECK(gpu.request(8).result == busy);
    CHECK(gpu.release(t) && gpu.state(t) == evictable && !gpu.release(t));
    auto next = gpu.request(8);
    CHECK(next.result == miss && next.ticket.slot == t.slot && next.ticket != t);
    CHECK(!gpu.complete(t, reading, true) && !gpu.cancel(t) && !gpu.lease(t));
    CHECK(gpu.complete(next.ticket, reading, true));
    CHECK(!gpu.complete(t, h2d, true) && gpu.state(next.ticket) == h2d);
    CHECK(gpu.complete(next.ticket, h2d, false));
    CHECK(gpu.request(8).result == miss);
}

void pressure() {
    Cache empty(ram, 0);
    CHECK(empty.request(0).result == busy);
    Cache c(ram, 3);
    auto hot = fill(c, 1);
    for (int i = 0; i < 3; ++i) CHECK(c.lease(hot) && c.release(hot));
    auto cold = fill(c, 2);
    CHECK(c.lease(cold) && c.release(cold));
    auto newer = fill(c, 3);
    CHECK(c.lease(newer) && c.release(newer));
    CHECK(fill(c, 4).slot == cold.slot);
    CHECK(c.request(1).result == hit && c.request(3).result == hit);
    CHECK(c.lease(newer) && c.release(newer));
    CHECK(fill(c, 5).slot == hot.slot);
}

void cancellation() {
    Cache c(device, 4);
    auto a = c.request(1).ticket;
    CHECK(c.cancel(a) && c.request(1).result == busy);
    CHECK(c.complete(a, reading, true) && !c.lease(a));
    CHECK(!c.complete(a, reading, false));
    auto b = fill(c, 1);
    auto d = fill(c, 2);
    CHECK(c.complete(d, h2d, true) && c.lease(d));
    auto e = fill(c, 3);
    CHECK(c.complete(e, h2d, true));
    auto f = c.request(4).ticket;
    c.begin_drain();
    CHECK(c.request(5).result == draining && !c.lease(d) && !c.lease(e));
    CHECK(c.complete(b, h2d, true) && !c.lease(b));
    CHECK(c.complete(f, reading, false) && !c.drained());
    CHECK(c.release(d) && c.drained());
}

#ifdef _WIN32
void gather() {
    using namespace strix::magi2;
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("magi2-read-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path file;
        ~Cleanup() { std::error_code ec; fs::remove(file, ec); }
    };
    static_assert(slot_bytes == 1769472);
    std::vector<std::byte> expected(slot_bytes), dst(slot_bytes);
    for (std::size_t i = 0; i < expected.size(); ++i)
        expected[i] = static_cast<std::byte>((i * 13 + i / 257) & 255);
    std::ofstream out(path, std::ios::binary);
    CHECK(out.good());
    Cleanup cleanup{path};
    std::array<Bytes, 4> offsets{};
    for (auto i : {2u, 1u, 0u, 3u}) {
        out << "unused gap";
        offsets[i] = static_cast<Bytes>(out.tellp());
        out.write(reinterpret_cast<const char*>(expected.data() + slot_offsets[i]),
                  static_cast<std::streamsize>(span_bytes[i]));
    }
    out.close();
    CHECK(out.good());
    WinAsyncFile file(path.c_str());
    WinAsyncReader reader;
    WinAsyncReader::Sources ranges{{{file, offsets[0]}, {file, offsets[1]},
                                    {file, offsets[2]}, {file, offsets[3]}}};
    CHECK(reader.start(ranges, {}) == ERROR_INVALID_PARAMETER);
    CHECK(reader.start(ranges, dst) == ERROR_SUCCESS);
    CHECK(reader.start(ranges, dst) == ERROR_BUSY);
    CHECK(reader.wait() == ERROR_SUCCESS && dst == expected);
    ++ranges[3].offset;
    DWORD error = reader.start(ranges, dst);
    if (!error) error = reader.wait();
    CHECK(error == ERROR_HANDLE_EOF);
    ranges[3].offset = offsets[3] + (1ULL << 32);
    error = reader.start(ranges, dst);
    if (!error) error = reader.wait();
    CHECK(error == ERROR_HANDLE_EOF);
    ranges[3].offset = offsets[3];
    CHECK(reader.start(ranges, dst) == ERROR_SUCCESS);
    reader.cancel();
    CHECK(reader.wait() == ERROR_INVALID_STATE);
    std::fill(dst.begin(), dst.end(), std::byte{});
    CHECK(reader.start(ranges, dst) == ERROR_SUCCESS);
    CHECK(reader.wait() == ERROR_SUCCESS && dst == expected);
}
#endif
} // namespace

int main() try {
    lifecycle();
    pressure();
    cancellation();
#ifdef _WIN32
    gather();
#endif
    std::cout << "MAGI-2 cache/reader tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
