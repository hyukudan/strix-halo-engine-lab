#include "strix/cuda/core/bank_read.hpp"
#include "strix/exec/static_bank.hpp"
#include "strix/models/magi2/magi2_geometry.hpp"
#include <cassert>

using namespace strix::magi2;
using namespace strix::cuda::core;
using Cache = strix::exec::StaticBank;

static void sweep(Bytes gpu, Bytes ram) {
    constexpr auto count = moe_layers * router_heads, bytes = experts_per_head * slot_bytes;
    Cache plan(count, bytes, gpu * bytes, ram * bytes);
    std::array<unsigned, count> reads{};
    for (unsigned step = 0; step < 16; ++step) {
        Bytes hits[3]{};
        for (Bytes i = 0; i < count; ++i) {
            auto source = plan.source(i, step != 0);
            ++hits[static_cast<unsigned>(source)];
            if (source == Cache::Tier::disk) ++reads[i];
            assert(reads[i] == (i < gpu + ram ? 1 : step + 1));
        }
        assert(hits[0] == (step ? gpu : 0));
        assert(hits[1] == (step ? ram : 0));
        assert(hits[2] == count - hits[0] - hits[1]);
    }
}

int main() {
    sweep(0, 0);
    sweep(7, 137);
    sweep(32, moe_layers * router_heads - 32);
    sweep(moe_layers * router_heads, 0);

    constexpr size_t n = 11;
    std::vector<unsigned char> expected(n * slot_bytes), storage(expected.size() + PositionedFile::kAlign);
    auto space = storage.size();
    void *ptr = storage.data();
    auto aligned = std::align(PositionedFile::kAlign, expected.size(), ptr, space);
    assert(aligned);
    std::span actual(static_cast<unsigned char *>(aligned), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        expected[i] = static_cast<unsigned char>((i * 17 + i / 65536) % 251);
    const auto path = std::filesystem::path("magi2_t2v_cache_test.bin");
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(expected.data()), std::streamsize(expected.size()));
        out.put('x');
        for (size_t j = 0; j < 4; ++j)
            for (size_t i = 0; i < n; ++i)
                out.write(reinterpret_cast<const char *>(expected.data() + i * slot_bytes + slot_offsets[j]),
                          std::streamsize(span_bytes[j]));
        assert(out.good());
    }
    for (bool direct : {false, true}) {
        PositionedFile file;
        file.open(path, direct);
        if (!direct) assert(!file.has_direct());
        auto check = [&](std::vector<BankPlane> planes) {
            std::fill(actual.begin(), actual.end(), 0);
            auto tasks = read_bank(planes, actual.data(), slot_bytes, n, 8);
            for (auto &task : tasks) task.get();
            assert(std::equal(actual.begin(), actual.end(), expected.begin()));
        };
        check({{&file, 0, slot_bytes, 0}});
        std::vector<BankPlane> raw;
        for (size_t j = 0; j < 4; ++j)
            raw.push_back({&file, expected.size() + 1 + n * slot_offsets[j], span_bytes[j], slot_offsets[j]});
        check(raw);
    }
    std::filesystem::remove(path);
}
