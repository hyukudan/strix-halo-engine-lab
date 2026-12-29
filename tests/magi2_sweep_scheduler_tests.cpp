#include "strix/models/magi2/magi2_sweep_scheduler.hpp"
#include "strix/models/magi2/magi2_rank_pack.hpp"

#include <cassert>
#include <fstream>
#include <future>

using namespace strix::magi2;
namespace io = strix::cuda::core;

template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    assert(false);
}

struct HostRing {
    struct FileRange {
        const io::PositionedFile* file;
        Bytes file_offset;
        void* dst;
        Bytes bytes;
    };
    unsigned calls{}, drains{};
    void upload_file_ranges(std::span<const FileRange> ranges) {
        ++calls;
        for (auto r : ranges) r.file->read_exact(r.file_offset, r.bytes, r.dst);
    }
    void drain() { ++drains; }
};

void file_test() {
    const auto path = std::filesystem::current_path() / "sweep-fixture.bin";
    { std::ofstream out(path, std::ios::binary); out << "abcdef"; }
    rejects([&] { RankPack invalid(uma::plan(uma::Layout::split), 0, 0, 8, path, path, UINT64_MAX); });
    HostRing ring;
    {
        io::PositionedFile file(path);
        std::array<std::byte, 3> dst{};
        auto read = [&](std::array<Bytes, 3> keys) {
            io::upload_records(ring, file, keys, [](Bytes k) { return k; }, 1, dst, {});
        };
        read({1, 2, 5});
        assert(std::memcmp(dst.data(), "bcf", 3) == 0 && ring.calls == 1);
        rejects([&] { read({2, 3, 6}); });
        assert(ring.drains == 2);
    }
    std::filesystem::remove(path);
}

int main() {
    using namespace uma;
    static_assert(plan(Layout::single).slots() == 60469);
    static_assert(plan_bytes(Layout::split, 7 * gib, default_gtt, 0).slots() == 127340);
    constexpr auto p = plan(Layout::split);
    static_assert(p.slots() == 126888);
    for (Bytes rank : {0U, 1U}) {
        const auto half = expert_instances / 2 * slot_bytes;
        const auto disk = half + p.fixed_per_rank;
        auto admit = [&](Bytes head, Bytes size) {
            return admit_shard(p, rank, head, 8, half, p.fixed_per_rank, size);
        };
        auto shard = admit(rank * 8, disk);
        assert(shard.offset(rank * 2048) == 0);
        assert(shard.offset(expert_instances - 2049 + rank * 2048) + slot_bytes == half);
        rejects([&] { shard.offset((1 - rank) * 2048); });
        rejects([&] { admit(rank * 8, disk - 1); });
        rejects([&] { admit((1 - rank) * 8, disk); });
    }
    std::vector<Counts> freq(moe_layers * heads);
    freq[8].back() = 90;
    SweepScheduler s(p, 1, freq);
    assert(s.pinned().size() == p.slots_per_rank);
    assert(std::binary_search(s.pinned().begin(), s.pinned().end(), 2048 + 255));
    assert(s.bank_bytes_required() * 2 < gib);
    s.admit_staging(7 * gib, 5 * gib, gib);
    rejects([&] { s.admit_staging(7 * gib, 6 * gib, gib); });
    rejects([&] { s.admit_staging(gib, UINT64_MAX, gib); });
    std::promise<void> reading, computed;
    auto done = computed.get_future();
    std::array<Bytes, 2> banks{};
    auto run = s.run([&](std::span<const Bytes> keys, Bytes bank, std::stop_token) {
        const auto l = keys.front() / experts_per_layer;
        assert(keys.size() > 256 && bank == l % 2);
        if (l == 1) {
            reading.set_value();
            assert(done.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        }
        banks[bank] = l + 1;
    });
    run.start();
    rejects([&] { run.acquire(1); });
    Bytes total = s.pinned().size();
    for (Bytes l = 0; l < moe_layers; ++l) {
        run.acquire(l);
        if (!l) {
            assert(reading.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready);
            computed.set_value();
        }
        assert(banks[l % 2] == l + 1);
        for (auto key : s.cold(l)) {
            assert(key % experts_per_layer >= 2048);
            assert(!std::binary_search(s.pinned().begin(), s.pinned().end(), key));
            ++total;
        }
    }
    assert(total == expert_instances / 2);
    auto failed = s.run([](auto, auto, auto) { throw std::runtime_error("short read"); });
    failed.start();
    rejects([&] { failed.acquire(0); });
    auto cancelled = s.run([](auto, auto, std::stop_token stop) {
        while (!stop.stop_requested()) std::this_thread::yield();
    });
    cancelled.start();
    cancelled.cancel();
    rejects([&] { cancelled.acquire(0); });
    file_test();
}
