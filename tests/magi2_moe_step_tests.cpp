#include "strix/models/magi2/magi2_moe_step.hpp"

#include <atomic>
#include <iostream>

namespace {
using namespace strix::magi2;
void check(bool ok) {
    if (!ok) throw std::runtime_error("MAGI-2 step test failed");
}

void exercise() {
    std::array<float, experts_per_layer> logits{};
    check(route_top8(logits).ids == PrefetchSchedule::Route{0,1,2,3,4,5,6,7});
    logits.fill(-10000.f);
    for (std::size_t i = 0; i < 8; ++i) logits[4095 - i] = 10000.f - float(i);
    const auto route = route_top8(logits);
    check(std::accumulate(route.weights.begin(), route.weights.end(), 0.) == 1.);
    double z = 0;
    for (int i = 0; i < 8; ++i) z += std::exp(-double(i));
    for (std::size_t i = 0; i < 8; ++i) {
        check(route.ids[i] == 4095 - i);
        check(std::abs(route.weights[i] - std::exp(-double(i)) / z) < 1e-15);
    }

    Header shard;
    shard.base = 123;
    shard.size = shard.base + expert_instances * slot_bytes;
    shard.tensors["bank"] = Tensor{"U8", {expert_instances, slot_bytes}, 0, shard.size - shard.base};
    auto resolve = [&](Bytes key, std::size_t p) {
        return ExpertPlane{shard, "bank", key * slot_bytes + slot_offsets[p]};
    };
    std::atomic<Bytes> calls{};
    std::atomic<bool> fail{true};
    auto read = [&](const Header& h, Bytes offset, std::span<std::byte> dst) {
        check(&h == &shard);
        ++calls;
        const auto key = (offset - h.base) / slot_bytes;
        const auto part = (offset - h.base) % slot_bytes;
        if (part == slot_offsets[1] && fail.exchange(false))
            throw std::ios_base::failure("injected read error");
        if (part == 0) {
            std::fill(dst.begin(), dst.end(), std::byte{});
            dst[0] = std::byte{0xc7}; // -2, unused low nibble
            dst[2048 * 256] = std::byte{0x27}; // +1
        } else if (part == slot_offsets[2]) {
            std::fill(dst.begin(), dst.end(), std::byte{});
            dst[0] = (key + key / experts_per_layer) % 2 ? std::byte{0xa7} : std::byte{0xb7};
        } else {
            check(part == slot_offsets[1] || part == slot_offsets[3]);
            std::fill(dst.begin(), dst.end(), std::byte{0x38});
        }
    };
    std::vector<float> gate(expert_instances, 1.f), down(expert_instances, 3.5f);
    Hidden input{1.f};
    std::array<float, moe_layers + 1> expected{1.f};
    for (std::size_t l = 0; l < moe_layers; ++l) {
        const float x = expected[l];
        const float mid = (-2.f * x / (1.f + std::exp(2.f * x))) * x;
        double sum = 0;
        for (int i = 0; i < 8; ++i) {
            const float scale = (l + std::size_t(i)) % 2 ? -5.25f : -3.5f;
            sum += std::exp(-double(i)) / z * (scale * mid);
        }
        expected[l + 1] = float(sum);
    }
    auto router = [&](std::size_t l, const Hidden& x) -> std::span<const float> {
        check(std::abs(x.front() - expected[l]) < 1e-6f);
        return logits;
    };
    auto verify = [&](const MoeStepResult& r, Bytes hits) {
        check(r.hits == hits && r.misses == 288 - hits);
        check(r.output.front() > 0 && std::abs(r.output.front() - expected.back()) < 1e-6f);
        for (float v : r.output) check(std::isfinite(v));
        for (const auto& layer : r.routes) {
            check(layer.ids == route.ids && layer.weights == route.weights);
            check(std::accumulate(layer.weights.begin(), layer.weights.end(), 0.) == 1.);
        }
        const auto json = r.json();
        const auto j = strix::weight::st_index::Parser(json).read();
        check(j.at("layers").number() == 36 && j.at("requests").number() == 288);
        check(j.at("hits").number() == hits && j.at("misses").number() == r.misses);
        check(j.at("read_bytes").number() == r.misses * slot_bytes);
        check(std::stod(j.at("hit_rate").value) == double(hits) / 288.);
        check(j.at("total_ns").number() >= j.at("route_ns").number() + j.at("lookup_ns").number()
              + j.at("read_ns").number() + j.at("combine_ns").number());
        std::cout << json << '\n';
    };

    MoeStep small(8, gate, down, resolve, read);
    try {
        small.run(input, router);
        check(false);
    } catch (const std::ios_base::failure&) {}
    check(calls == 4);
    calls = 0;
    const auto pressure = small.run(input, router);
    verify(pressure, 0);
    check(calls == 288 * 4 && small.drain());

    // Retain layer zero and replace its last rank with a same-valued key.
    MoeStep mixed(8, gate, down, resolve, read);
    struct Stop {};
    auto first = [&](std::size_t l, const Hidden& x) -> std::span<const float> {
        if (l == 1) {
            check(std::abs(x.front() - expected[1]) < 1e-6f);
            throw Stop{};
        }
        return logits;
    };
    calls = 0;
    for (int pass = 0; pass < 2; ++pass) {
        try {
            mixed.run(input, first);
            check(false);
        } catch (const Stop&) {}
        check(calls == (pass == 0 ? 32u : 36u));
        std::swap(logits[4088], logits[4086]);
    }
    check(mixed.drain());

    MoeStep full(288, gate, down, resolve, read);
    calls = 0;
    const auto cold = full.run(input, router);
    const auto warm = full.run(input, router);
    verify(cold, 0);
    verify(warm, 288);
    check(calls == 288 * 4 && full.drain());
    check(pressure.output == cold.output && cold.output == warm.output);
}
} // namespace

int main() {
    exercise();
}
