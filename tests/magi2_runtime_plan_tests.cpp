#include "strix/models/magi2/magi2_runtime_plan.hpp"

#include <iostream>
#include <vector>

namespace {
using namespace strix::magi2;
using Cache = strix::exec::ExpertTierCache;
constexpr Bytes gib = 1ULL << 30;
constexpr ProjectionShape gate{4096, 512}, down{512, 2048};

void check(bool ok) {
    if (!ok) throw std::runtime_error("MAGI-2 plan check failed");
}

template<class Error, class F>
void rejects(F fn) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error("expected rejection");
}

DenseShapes fixture() {
    DenseShapes shapes{};
    shapes.fill({128, 128});
    return shapes;
}

void scenario(Bytes ram, Bytes expected_ram, Bytes uncovered) {
    const RuntimeBudget budget{96*gib, ram*gib, 8*gib, 16*gib, gib};
    const RuntimePlan plan(budget, 8, gate, down, fixture());
    const auto host = plan.host();
    check(plan.device_capacity() == 46997 && host.ring_slots == 606);
    check(host.cache_slots == expected_ram && plan.coverage() == expert_instances - uncovered);
    check(fixed_bytes + plan.device_capacity()*slot_bytes <= 88*gib);
    check((host.cache_slots + host.ring_slots)*slot_bytes <= (ram-16)*gib);
    check(plan.routes_per_token() == 4608 && plan.ssd_bytes(plan.routes_per_token()) == 8153726976ULL);
    check(plan.requests() == 147456 && plan.ssd_bytes(plan.requests()) == tensor_bytes - fixed_bytes);
    check(plan.ssd_bytes(0) == 0 && plan.ssd_bytes(1) == 1769472);
    rejects<std::out_of_range>([&] { plan.ssd_bytes(expert_instances + 1); });
    const auto json = plan.summary_json(1);
    check(json == RuntimePlan(budget, 8, gate, down, fixture()).summary_json(1));
    check(json.find(R"("ssd_bytes_per_step":1769472,)") != std::string::npos);
    check(json.ends_with(std::to_string((tensor_bytes - fixed_bytes) * uncovered) + R"(,"denominator":147456}})"));
    std::cout << json << '\n';
    for (auto tier : {Cache::Tier::device, Cache::Tier::ram}) {
        auto cache = plan.make_cache(tier);
        const Bytes capacity = tier == Cache::Tier::device ? 46997 : expected_ram;
        for (Bytes i = 0; i < capacity; ++i)
            check(cache.request(i).result == Cache::Result::miss);
        check(cache.request(capacity).result == Cache::Result::busy);
    }
}

void views() {
    const RuntimePlan plan({UINT64_MAX, 0, 0, 0, 0}, 256, gate, down, fixture());
    check(plan.device_capacity() == expert_instances && plan.host().ring_slots == 0);
    check(plan.ssd_bytes(plan.requests()) == tensor_bytes - fixed_bytes);
    std::vector<std::byte> slot(slot_bytes);
    std::vector<float> gs(expert_instances, 2), ds(expert_instances, 3);
    slot[0] = slot[slot_offsets[2]] = std::byte{0x2f};
    slot[slot_offsets[1]] = slot[slot_offsets[3]] = std::byte{0x38};
    for (Bytes i = 0; i < 36; ++i) {
        const auto& layer = plan.layers().at(i);
        const auto v = layer.bind(4095, slot, gs, ds);
        check(layer.key(0) == i*4096 && v.gate.secondary.data() == gs.data() + i*4096 + 4095);
        check(v.gate.at(0, 0, 0) == 2 && v.down.at(0, 0, 1) == -18);
        rejects<std::out_of_range>([&] { layer.key(4096); });
    }
    rejects<std::invalid_argument>([&] { plan.layers()[0].bind(0, {}, gs, ds); });
    alignas(16) std::uint8_t codes[8192]{0x20}, scales[1024]{0x38};
    const float secondary[]{4};
    for (Bytes i = 0; i < 304; ++i)
        check(plan.dense().at(i).bind(codes, scales, secondary).at(0, 0, 0) == 4);
}

void boundaries() {
    const RuntimeBudget full{UINT64_MAX, UINT64_MAX, 0, 0, UINT64_MAX};
    auto shapes = fixture();
    auto make = [&](RuntimeBudget b, Bytes k) { return RuntimePlan(b, k, gate, down, shapes); };
    const auto p = make(full, 1);
    check(p.host().cache_slots == expert_instances && p.host().ring_slots == expert_instances);
    rejects<std::invalid_argument>([&] { make({}, 1); });
    rejects<std::invalid_argument>([&] { make({fixed_bytes + slot_bytes, 0, 0, 0, 0}, 1); });
    rejects<std::invalid_argument>([&] { make(full, 0); });
    rejects<std::invalid_argument>([&] { make(full, UINT64_MAX); });
    for (Bytes rows : {UINT64_MAX - Bytes{127}, Bytes{1} << 57, Bytes{129}}) {
        shapes.back() = {rows, 128};
        rejects<std::invalid_argument>([&] { make(full, 1); });
    }
}
} // namespace

int main() {
    scenario(128, 67357, 33102);
    scenario(256, 145029, 0);
    scenario(384, 147456, 0);
    views();
    boundaries();
    std::cout << "PASS MAGI-2 runtime plan\n";
}
