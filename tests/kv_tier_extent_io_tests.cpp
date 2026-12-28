#include "strix/tier/extent_io.hpp"
#include "strix/tier/io_arbiter.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace strix::tier;
void check(bool condition) {
    if (!condition) throw std::runtime_error("extent test failed");
}
template <class F> void rejects(F call) {
    try {
        call();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected rejection");
}
void geometry() {
    for (auto size : {4096U, 8192U}) {
        auto block = map_block(3, size);
        check(block.extent_id == 3 && block.extent_offset == 3 * size && !block.offset && block.length == size);
    }
    std::array<std::uint64_t, 8> ids{};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = i + 8;
        auto block = map_block(ids[i], 4608);
        check(block.extent_id == 1 && block.extent_offset == 36864 && block.offset == i * 4608);
        auto single = plan_extents({&ids[i], 1}, 4608);
        check(single.reads.front().offset == 36864 + i * 4096 && single.physical_bytes == 8192);
    }
    auto packed = plan_extents(ids, 4608);
    check(packed.reads.size() == 1 && packed.logical_bytes == 36864 && packed.physical_bytes == 36864);
    const std::uint64_t sparse[]{3, 0, 3, 1};
    auto tight = plan_extents(sparse, 4096, 1.3);
    check(tight.reads.size() == 2 && tight.physical_bytes == 12288 && tight.logical_bytes == 12288);
    auto loose = plan_extents(sparse, 4096, 1.4);
    check(loose.reads.size() == 1 && loose.reads.front().offset == 0 && loose.physical_bytes == 16384);
    rejects([] { map_block(UINT64_MAX, 4608); });
    rejects([] { map_block(0, 512); });
    rejects([&] { plan_extents(ids, 4608, 0.9); });
    static_assert(ExtentTopology::for_device(true).uma_zero_copy_stage &&
                  !ExtentTopology::for_device(true).enable_host_l2);
    static_assert(ExtentTopology::for_device(false).enable_host_l2 &&
                  !ExtentTopology::for_device(false).uma_zero_copy_stage);
}
void arbitration() {
    IoArbiter queue(2, 12288);
    queue.enqueue({3, IoStream::KV, IoPriority::P3, 4096});
    queue.enqueue({2, IoStream::TierStream, IoPriority::P2, 4096});
    queue.enqueue({1, IoStream::Engram, IoPriority::P1, 8192});
    queue.enqueue({0, IoStream::KV, IoPriority::P0, 8192});
    rejects([&] { queue.enqueue({0, IoStream::TierStream, IoPriority::P0, 1}); });
    check(queue.dispatch(true).value().id == 0);
    check(!queue.dispatch());
    queue.complete(0);
    rejects([&] { queue.complete(0); });
    check(queue.dispatch().value().id == 1);
    check(queue.dispatch().value().id == 2);
    queue.complete(1);
    queue.enqueue({4, IoStream::Engram, IoPriority::P2, 4096});
    check(queue.dispatch(true).value().id == 3);
    check(!queue.dispatch());
    queue.complete(2);
    check(queue.dispatch().value().id == 4);
    rejects([&] { queue.enqueue({5, IoStream::KV, IoPriority::P0, 12289}); });
}
void roundtrip(const std::filesystem::path &path, bool direct) {
    ExtentIo io(path, 36864, direct);
    check(io.stats().direct_requested == direct);
    check(direct ? io.stats().direct || io.stats().direct_fallback : !io.stats().direct);
    std::vector<std::byte> bytes(36864);
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<std::byte>((i ^ (i >> 9)) & 255);
    for (auto n : {4096U, 8192U, 36864U}) {
        auto expected = std::span(bytes).first(n);
        check(io.wait(io.write(36864, expected, 1)));
        auto t = io.read({36864, n}, 2);
        check(io.wait(t) && io.state(t.slot) == SlabState::READY);
        auto data = io.begin_copy(t);
        check(std::ranges::equal(data, expected));
        io.cancel(2);
        check(io.state(t.slot) == SlabState::GPU_COPY_ACTIVE);
        io.finish_copy(t);
        check(io.state(t.slot) == SlabState::FREE);
    }
    const auto block = map_block(13, 4608);
    const std::uint64_t id = 13;
    const auto range = plan_extents({&id, 1}, 4608).reads.front();
    auto a = io.read(range, 3);
    auto b = io.read(range, 4);
    io.cancel(3);
    check(io.state(a.slot) == SlabState::IO_ACTIVE);
    rejects([&] { io.read(range, 5); });
    check(!io.wait(a));
    auto c = io.read(range, 3);
    rejects([&] { io.wait(a); });
    check(io.wait(b));
    auto slice = io.begin_copy(b).subspan(static_cast<std::size_t>(block.extent_offset + block.offset - range.offset),
                                          block.length);
    check(std::ranges::equal(slice, std::span(bytes).subspan(block.offset, block.length)));
    io.finish_copy(b);
    check(io.wait(c));
    io.cancel(3);
    check(io.state(c.slot) == SlabState::FREE);
    rejects([&] { io.begin_copy(c); });
    rejects([&] { io.read({1, 4096}, 6); });
    rejects([&] { io.read({0, 40960}, 6); });
    auto eof = io.read({73728, 4096}, 6);
    rejects([&] { io.wait(eof); });
    auto stats = io.stats();
    check(stats.failed == 1 && stats.cancelled == 5 && stats.written_bytes == 49152 && stats.read_bytes == 73728);
    check(io.state(eof.slot) == SlabState::FREE);
    std::cout << "direct=" << stats.direct << " fallback=" << stats.direct_fallback.value() << " uring=" << stats.uring
              << " uring_fallback=" << stats.uring_fallback.value() << '\n';
}
} // namespace
int main() try {
    geometry();
    arbitration();
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("extent-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(dir)) throw std::runtime_error("temporary directory collision");
    for (bool direct : {false, true}) {
        roundtrip(dir / "records", direct);
        fs::remove(dir / "records");
    }
    fs::remove(dir);
    std::cout << "extent tests passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
