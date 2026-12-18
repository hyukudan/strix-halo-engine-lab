#include "strix/ds41_tier_order.hpp"
#include "strix/model_description.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>

using namespace strix::tier;
static void require(bool ok) {
    if (!ok) throw std::runtime_error("runtime tier plan test failed");
}
template <class F> void rejects(F run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted invalid tier plan");
}
int main(int argc, char** argv) {
    require(argc == 2);
    const auto& ds = strix::ds41::tier_profile();
    require(ds.guard_layers == Keys{0, 1, 13, 14} && ds.layer_weights.at(15) == 100);
    auto hybrid = profile(strix::model_description::load(argv[1]));
    require(hybrid.moe_layers.size() == 36 && hybrid.moe_layers.front() == 5 && hybrid.moe_layers.back() == 86 &&
            hybrid.units.size() == 37);
    auto p = profile(strix::model_description::parse(R"(
[extras]
engram_layer_ids = [0,1]
[tierstream]
units_per_layer = [2,3,1]
layer_weights = [1,2,1]
fixed_experts = [[1,2]]
pin_experts = [[0,1]]
fixed_layers = [2]
)"));
    require(p.fixed == Keys{1, 4, 5} && p.guard_layers == Keys{0, 1});
    Options opts;
    require(opts.parse_flag("--pin-experts", "1:0,1:2"));
    require(fixed_keys(p, opts) == Keys{1, 2, 4, 5});
    require(opts.parse_flag("--vram-total-gib", "1.5") && opts.vram_total_gib == 1.5);
    rejects([&] { opts.parse_flag("--ram-total-gib", "1x"); });
    require(order(Keys{3, 3}, p.units, p.layer_weights, 4, 1, p.fixed) == Keys{1, 4, 5, 3, 2, 0});
    rejects([&] { order({}, p.units, {}, 2, 1, p.fixed); });
    const std::string path = "runtime-tier-test.seed";
    Keys keys{5, 0, 3};
    std::ofstream(path) << encode_seed(keys, p.units, "abc");
    require(read_seed(path, p.units, "abc") == keys);
    rejects([&] { read_seed(path, p.units, "def"); });
    rejects([&] { read_seed(path, Keys{2, 2, 2}, "abc"); });
    std::ofstream(path) << "ds41-residency-v1 sha256=abc layers=2 experts=3 n=3\n5 0 3\n";
    Keys units{3, 3};
    require(read_seed(path, units, "abc") == keys);
    std::ofstream(path) << encode_seed(keys, units, "abc");
    require(read_seed(path, units, "abc") == keys);
    std::ofstream(path) << "ds41-residency-v1 sha256=abc layers=2 experts=3 n=3\n5 0\n";
    rejects([&] { read_seed(path, units, "abc"); });
    std::ofstream(path) << "# seq 0\n0:0,1\n# seq 1\n1:2,2,1\n";
    require(seed_from_routes(path, "2:0", 2, 3) == Keys{5, 4, 0, 1, 2, 3});
    Heat heat{7, 0, 0, UINT64_MAX, 0, 7}, loaded;
    std::ofstream(path) << encode_seed(keys, units, "abc", heat);
    require(read_seed(path, units, "abc", &loaded) == Keys{3, 5, 0} && loaded == heat);
    heat[2] = 8; // observed but no longer resident
    std::ofstream(path) << encode_seed(keys, units, "abc", heat);
    require(read_seed(path, units, "abc") == Keys{3, 2, 5, 0});
    require(order(Keys{5, 4, 3, 0}, units, Keys{165, 100}, 2, 2, {}, true) == Keys{5, 4, 3, 0, 1, 2});
    std::ofstream(path) << "tierstream/residency-v2 sha256=abc layers=2 units_per_layer=3,3 n=2\n1:2 0:1\n";
    require(read_seed(path, units, "abc") == Keys{5, 1});
    std::ofstream(path) << "residency-v2 sha256=abc layers=2 units_per_layer=3,3 n=1\n1:2:18446744073709551616\n";
    rejects([&] { read_seed(path, units, "abc"); });
    std::filesystem::remove(path);
    Protection protection;
    protection.assign(Keys{1, 2}, 3);
    const int temporary[]{2, 0};
    auto keep = [](int, int, const int* ids, int n) { return Keys(ids, ids + n); };
    require(protection.apply(keep, 0, 0, temporary, 2) == Keys{1, 2, 0});
    require(protection.apply(keep, 0, 0, nullptr, 0) == Keys{1, 2});
    Slice left{4, 0, 2}, right{4, 2, 2};
    Keys seed{7, 4, 2, 1};
    require(left.local(seed) == Keys{2, 1} && right.local(seed) == Keys{3, 0});
    require(right.global(right.local(seed)) == Keys{7, 2});
    require(order(right.local(seed), Keys{2, 2}, Keys{1, 2}, 2, 0).front() == 3);
}
