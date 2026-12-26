#include "strix/exec/prefix_ring.hpp"

#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace strix::exec;
namespace fs = std::filesystem;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

int main() {
    PrefixIdentity id{std::string(64, 'a'), "tok", "exact/fp16", "40x528", "rank0/ep2"};
    std::vector<std::uint32_t> ids(391);
    std::iota(ids.begin(), ids.end(), 1);
    auto prefix = [&](std::size_t n) { return std::span(ids).first(n); };
    PrefixSnapshot a{128, {1,2}, {3}, {4}, {5}, {6}};
    auto b = a;
    b.causal_length = 256;
    b.kv[0] = 9;
    PrefixSnapshot sentinel{99, {44}, {55}, {66}, {77}, {88}}, out = sentinel;
    auto miss = [&](PrefixRing& ring, const PrefixIdentity& identity) {
        out = sentinel;
        auto count = ring.restore(identity, ids, out);
        CHECK(!count.restored_tokens && count.fresh_tokens == ids.size() && out == sentinel);
    };
    PrefixRing ring;
    CHECK(!ring.store(id, prefix(127), a));
    auto odd = a;
    odd.causal_length = 129;
    CHECK(!ring.store(id, prefix(129), odd));
    CHECK(!ring.store(id, prefix(256), a));
    CHECK(ring.store(id, prefix(128), a));
    auto cost = ring.resident_bytes();
    CHECK(ring.store(id, prefix(256), b));
    auto count = ring.restore(id, ids, out);
    CHECK(count.restored_tokens == 256 && count.fresh_tokens == 135 && out == b);
    CHECK(ring.restore(id, prefix(127), out).restored_tokens == 0 && out == b);
    ids[128]++;
    CHECK(ring.restore(id, ids, out).restored_tokens == 128 && out == a);
    ids[128]--;
    ids[0]++;
    miss(ring, id); // identical second block, different parent
    ids[0]--;
    for (auto field : {&PrefixIdentity::model_sha256, &PrefixIdentity::tokenizer_hash,
                       &PrefixIdentity::numerics, &PrefixIdentity::kv_geometry, &PrefixIdentity::partition}) {
        auto wrong = id;
        (wrong.*field)[0] = 'b';
        miss(ring, wrong);
    }
    auto incomplete = id;
    incomplete.tokenizer_hash.clear();
    CHECK(!ring.store(incomplete, prefix(128), a));
    miss(ring, incomplete);
    auto replacement = a;
    replacement.drafter = {22};
    PrefixRing one(cost);
    CHECK(one.store(id, prefix(128), a) && one.store(id, prefix(128), replacement));
    CHECK(one.resident_bytes() == cost && one.restore(id, ids, out).restored_tokens == 128 && out == replacement);
    PrefixRing small(cost * 2);
    auto other = id, third = id;
    other.partition = "rank1/ep2";
    third.partition = "rank2/ep3";
    CHECK(small.store(id, prefix(128), a) && small.store(other, prefix(128), a));
    CHECK(small.restore(id, ids, out).restored_tokens == 128);
    CHECK(small.store(third, prefix(128), a) && small.resident_bytes() <= cost * 2);
    miss(small, other);
    auto big = a;
    big.kv.resize(cost * 2);
    CHECK(!small.store(id, prefix(128), big));
    CHECK(small.restore(id, ids, out).restored_tokens == 128 && out == a);

    auto dir = fs::temp_directory_path() / ("strix-ring-" + std::to_string(std::random_device{}()));
    CHECK(fs::create_directory(dir));
    {
        PrefixRing disk(8192, dir);
        CHECK(disk.store(id, prefix(256), b));
    }
    PrefixRing disabled(0, dir);
    CHECK(!disabled.store(id, prefix(128), a));
    miss(disabled, id);
    PrefixRing reopened(8192, dir);
    CHECK(reopened.restore(id, ids, out).restored_tokens == 256 && out == b);
    auto file = fs::directory_iterator(dir)->path();
    {
        std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(-33, std::ios::end);
        auto byte = f.get();
        f.seekp(-33, std::ios::end);
        f.put(static_cast<char>(byte ^ 1));
        CHECK(f.good());
    }
    miss(reopened, id);
    fs::resize_file(file, 12);
    miss(reopened, id);
    CHECK(reopened.store(id, prefix(128), a));
    PrefixRing fallback(8192, dir);
    CHECK(fallback.restore(id, ids, out).restored_tokens == 128 && out == a);
    fs::remove_all(dir);
}
