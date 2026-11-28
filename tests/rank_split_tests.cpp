#include "strix/ernie/pair_plan.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/plan/rank_split.hpp"
#include "strix/qwen35/config.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace plan = strix::plan;
namespace model = strix::model_data;
namespace layers = strix::pair::layers;

constexpr plan::RankDevice kDevice{1'000'000, 200.0, 40};
constexpr plan::PairDevices kEqual{kDevice, kDevice};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void equal_profiles() {
    const auto check_layers = [](std::uint32_t total, std::uint32_t expected, const char* message) {
        const auto first = layers::pair_placement(total, 0U, expected, kEqual);
        const auto second = layers::pair_placement(total, 1U, expected, kEqual);
        require(first.first() == 0U && first.last() == expected &&
                second.first() == expected && second.last() == total, message);
    };
    const auto check_shards = [](std::uint32_t total, std::uint32_t expected, const char* message) {
        const auto cut = plan::rank_cut(total, plan::uniform_rank_cut(total), kEqual);
        const auto first = plan::uniform_rank_range(total, 2U, 0U);
        const auto second = plan::uniform_rank_range(total, 2U, 1U);
        require(cut == expected && first.begin == 0U && first.end == expected &&
                second.begin == expected && second.end == total, message);
    };
    check_shards(static_cast<std::uint32_t>(model::deepseek_v4_1_flash::moe::n_routed_experts), 192U, "DeepSeek EP");
    check_shards(static_cast<std::uint32_t>(model::glm_5_3_flash::moe::intermediate), 1024U, "GLM expert TP");
    check_shards(static_cast<std::uint32_t>(model::minimax_m3_1_flash::moe::intermediate), 1536U, "MiniMax expert TP");
    check_layers(strix::qwen35::Config{}.layers, 32U, "Qwen 27B layer prefill");
    check_layers(42U, 21U, "Hy4 contiguous layer pair");
    const strix::ernie::PairLimits limits{4096U, 2U, 256U, 65536U, {}, {}};
    const auto ernie_cut = strix::ernie::pair_cut(limits);
    require(ernie_cut == 22U, "ERNIE legacy head-adjusted cut");
    check_layers(strix::ernie::kLayerCount, ernie_cut, "ERNIE layer pair");
}

void bandwidth_and_capacity() {
    strix::device::Topology topology;
    topology.nodes.resize(2);
    topology.nodes[0].memory_bytes = 600U;
    topology.nodes[0].memory_gbytes_ps = 300.0;
    topology.nodes[0].units = 48U;
    topology.nodes[1].memory_bytes = 1000U;
    topology.nodes[1].memory_gbytes_ps = 100.0;
    topology.nodes[1].units = 16U;
    auto ranks = plan::rank_devices(&topology);
    require(ranks[0] == plan::RankDevice{600, 300.0, 48} &&
            ranks[1] == plan::RankDevice{1000, 100.0, 16}, "topology facts keep rank order");
    require(plan::rank_cut(12U, 6U, ranks) == 9U, "faster rank gets three quarters");
    require(plan::rank_cut(384U, 192U, ranks) == 288U, "expert IDs follow bandwidth");
    const auto peer = plan::rank_range(384U, 288U, 1U);
    require(peer.begin == 288U && peer.end == 384U && peer.count() == 96U, "complementary expert ID range");

    std::vector<plan::LayerMemory> memory(12, {80, 20});
    const std::array<plan::LayerMemory, 2> fixed{};
    const auto fits = [&](std::uint32_t cut) { return plan::layer_cut_fits(ranks, fixed, memory, cut); };
    require(plan::rank_cut(12U, 6U, ranks, fits) == 6U, "memory caps the faster rank");
    ranks[0].memory_bytes = 400U;
    ranks[0].memory_gbytes_ps = ranks[1].memory_gbytes_ps;
    require(plan::rank_cut(12U, 6U, ranks, fits) == 4U, "capacity can move an equal-rate cut");
    ranks[1].memory_bytes = 700U;
    bool refused = false;
    try { (void)plan::rank_cut(12U, 6U, ranks, fits); }
    catch (const std::invalid_argument&) { refused = true; }
    require(refused, "rank split refuses when no cut fits");

    ranks[0].memory_gbytes_ps = 0.0;
    require(plan::rank_cut(12U, 5U, ranks) == 5U, "missing peer bandwidth keeps legacy geometry");
    require(layers::pair_placement(12U, 1U, 6U, ranks, 8U).first() == 8U, "explicit cut wins");
}

void slot_budget() {
    constexpr plan::RankMemory demand{100, 10, 40};
    const auto cap = plan::rank_capacity({300U, 0.0, 0U}, demand, 8U, 2U);
    require(cap.fits && cap.known && cap.resident_experts == 12U &&
            cap.kv_budget_bytes == 120U && cap.slots == 3U, "experts and KV share remaining memory");
    require(!plan::rank_capacity({259U, 0.0, 0U}, demand, 8U, 2U).fits, "one byte short refuses");
    const auto unknown = plan::rank_capacity({}, demand, 8U, 2U);
    require(unknown.fits && !unknown.known && unknown.resident_experts == 8U &&
            unknown.kv_budget_bytes == 0U && unknown.slots == 2U, "unknown capacity cannot promise headroom");
    require(!plan::rank_capacity({std::numeric_limits<std::uint64_t>::max(), 0.0, 0U},
                                {0, std::numeric_limits<std::uint64_t>::max(), 0}, 2U, 0U).fits,
            "expert byte multiplication does not wrap");
}
// Strix Halo 128 + Gorgon Halo 192: equal bandwidth keeps the layer cut and the larger rank gets the extra
// KV / resident capacity; unequal bandwidth moves layers toward the faster rank.
void halo_gorgon_pair() {
    constexpr std::uint64_t gib = 1ULL << 30U;
    plan::PairDevices ranks{plan::RankDevice{128U * gib, 243.0, 0U}, plan::RankDevice{192U * gib, 243.0, 0U}};
    const std::vector<plan::LayerMemory> memory(64, {gib, gib / 8U});
    const std::array<plan::LayerMemory, 2> fixed{};
    const auto fits = [&](std::uint32_t cut) { return plan::layer_cut_fits(ranks, fixed, memory, cut); };
    require(plan::rank_cut(64U, 32U, ranks, fits) == 32U, "equal bandwidth keeps the layer cut");
    constexpr plan::RankMemory demand{64U * gib, gib, 4U * gib};
    const auto small = plan::rank_capacity(ranks[0], demand, 8U, 1U);
    const auto large = plan::rank_capacity(ranks[1], demand, 8U, 1U);
    require(small.fits && large.fits && large.kv_budget_bytes > small.kv_budget_bytes &&
                large.resident_experts > small.resident_experts && large.slots > small.slots,
            "the 192 GiB rank gets more KV / resident capacity");
    ranks[1].memory_gbytes_ps = 486.0;
    require(plan::rank_cut(64U, 32U, ranks, fits) < 32U, "the faster rank takes more layers");
}
} // namespace

int main() try {
    equal_profiles();
    bandwidth_and_capacity();
    slot_budget();
    halo_gorgon_pair();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "rank split: %s\n", e.what());
    return 1;
}
