#include "../tools/magi2_pack_io.hpp"
#include <cassert>
#include <chrono>

using namespace strix::magi2;
using namespace strix::magi2::packing;

int main() {
    static_assert(slot_bytes == 432 * 4096);
    Bytes cursor[2]{};
    for (Bytes key = 0; key < expert_instances; ++key) {
        const auto disk = key / experts_per_layer % 3 == 2;
        assert(RankStripe::secondary(key) == disk);
        assert(RankStripe::offset(key) == cursor[disk]);
        cursor[disk] += slot_bytes;
    }
    assert(cursor[0] == 2 * cursor[1] && cursor[1] == RankStripe::secondary_bytes_total);
    const uma::Plan plan{2, 0, fixed_bytes, 0};
    for (Bytes r = 0; r < 2; ++r) {
        const auto shard = rank_shard(plan, r);
        assert(shard.first_head == 8 * r && shard.head_count == 8);
        assert(shard.offset(r * 2048) == 0);
        assert(shard.offset(expert_instances - 4096 + (r + 1) * 2048 - 1) + slot_bytes == shard.expert_payload);
    }

    const auto dir = fs::temp_directory_path() / ("magi2-pack-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    assert(fs::create_directory(dir));
    const auto path = dir / "test.safetensors";
    const auto packed = dir / "experts.bin";
    // Three slices per projection. Scales precede codes and a quant record
    // shifts the four starts away from both page and vector boundaries.
    std::ostringstream json, map;
    std::vector<char> data;
    auto tensor = [&](std::string name, std::string type, std::string shape, Bytes size, int tag) {
        json << (data.empty() ? "{" : ",") << '"' << name << R"(":{"dtype":")" << type
             << R"(","shape":[)" << shape << R"(],"data_offsets":[)" << data.size() << ','
             << data.size() + size << "]}";
        map << (data.empty() ? "{" : ",") << '"' << name << R"(":"test.safetensors")";
        for (Bytes i = 0; i < size; ++i)
            data.push_back(static_cast<char>(tag + static_cast<int>(i / (size / 3))));
    };
    tensor("g.weight_scale_2", "F32", "3", 12, 0);
    tensor("d.weight_scale_2", "F32", "3", 12, 0);
    tensor("g.comfy_quant", "U8", "40", 40, 0);
    tensor("d.weight_scale", "F8_E4M3", "3,512,128", 3 * 65536, 40);
    tensor("g.weight_scale", "F8_E4M3", "3,4096,32", 3 * 131072, 20);
    tensor("d.weight", "U8", "3,512,1024", 3 * 524288, 30);
    tensor("g.weight", "U8", "3,4096,256", 3 * 1048576, 10);
    tensor("d.comfy_quant", "U8", "40", 40, 0);
    auto h = json.str() + "}";
    while (h.size() % 16) h += ' ';
    {
        std::ofstream f(path, std::ios::binary);
        for (unsigned i = 0; i < 8; ++i) f.put(static_cast<char>(h.size() >> (8 * i)));
        f << h;
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
        std::ofstream(dir / "model.safetensors.index.json") << R"({"metadata":{"total_size":)"
            << data.size() << R"(},"weight_map":)" << map.str() << "}}";
    }
    const auto cp = safetensors::load(dir);
    const auto& g = cp.projections.at("g.weight");
    const auto& d = cp.projections.at("d.weight");
    const Bank bank{g.codes, g.scales, d.codes, d.scales};
    for (auto& t : bank) assert(t.offset % 4096 && t.offset % 16);
    {
        Source src;
        for (bool verify : {false, true}) {
            Output out(packed, verify);
            records(src, out, bank, 1, 2);
            out.finish(2 * slot_bytes);
        }
        std::ifstream in(packed, std::ios::binary);
        for (int id : {1, 2}) {
            assert(in.tellg() % 4096 == 0);
            for (int n : {1048576, 131072, 524288, 65536}) {
                const int tag = n == 1048576 ? 10 : n == 131072 ? 20 : n == 524288 ? 30 : 40;
                for (int i = 0; i < n; ++i) assert(in.get() == tag + id);
            }
        }
        assert(in.get() == EOF);
        in.close();
        std::fstream(packed, std::ios::binary | std::ios::in | std::ios::out).put('X');
        try {
            Output check(packed, true);
            records(src, check, bank, 1, 2);
            assert(false);
        } catch (const std::runtime_error&) {}
    }
    fs::remove_all(dir);
}
