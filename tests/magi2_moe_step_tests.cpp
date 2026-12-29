#include "strix/models/magi2/magi2_moe_step.hpp"

#include <atomic>
#include <iostream>

namespace {
using namespace strix::magi2;
void check(bool ok) {
    if (!ok) throw std::runtime_error("MAGI-2 step test failed");
}

void exercise() {
    std::array<float, experts_per_layer> logits{}, bias{};
    for (std::size_t h = 0; h < 16; ++h) {
        const auto base = h * 256;
        logits[base + 255] = -std::log(3.f); // sigmoid = 1/4
        bias[base + 255] = 1.f;
    }
    const auto routes = route_heads(logits, bias);
    for (std::size_t h = 0; h < 16; ++h) {
        const auto& [ids, weights] = routes[h];
        check(ids.front() == h * 256 + 255);
        check(std::abs(weights.front() - 5.16 / 15) < 1e-6);
        for (std::size_t i = 1; i < 8; ++i) {
            check(ids[i] == h * 256 + i - 1);
            check(std::abs(weights[i] - 5.16 * 2 / 15) < 1e-6);
        }
        check(std::abs(std::accumulate(weights.begin(), weights.end(), 0.) - 5.16) < 1e-6);
    }
    check(std::abs(clamped_swiglu(1, 0) - 0.84579577f) < 1e-6f);
    check(clamped_swiglu(9, 10) == clamped_swiglu(7, 7));
    check(clamped_swiglu(1, -8) == clamped_swiglu(1, -7));
    check(clamped_swiglu(-9, 1) != clamped_swiglu(-7, 1));
    auto extreme = logits;
    extreme.fill(-10000);
    check(route_heads(extreme, bias)[0].weights[0] == 0);
    extreme[4095] = std::numeric_limits<float>::infinity();
    try { route_heads(logits, extreme); check(false); }
    catch (const std::invalid_argument&) {}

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
    SplitHidden input{};
    input[0][0] = 1;
    auto router = [&](std::size_t l, const SplitHidden& x) {
        if (l == 1) {
            // Four odd and four even experts, biased odd expert has half weight.
            const double mid = -4 / (1 + std::exp(3.404));
            const double expected = mid * 5.16 * (-3.5 * 7 - 5.25 * 8) / 15;
            check(std::abs(x[0][0] - expected) < 1e-5);
            check(x[1][0] == 0);
        }
        return std::pair{std::span(logits), std::span(bias)};
    };
    MoeStep small(8, gate, down, resolve, read);
    try {
        small.run(input, router);
        check(false);
    } catch (const std::ios_base::failure&) {}
    check(calls == 2);
    calls = 0;
    const auto result = small.run(input, router);
    check(result.hits == 0 && result.misses == 4608 && calls == 4608 * 4);
    check(small.drain());
    const auto json = strix::weight::st_index::Parser(result.json()).read();
    check(json.at("requests").number() == 4608);
    check(json.at("read_bytes").number() == 4608 * slot_bytes);
    for (const auto& layer : result.routes)
        for (std::size_t h = 0; h < 16; ++h)
            check(layer[h].ids == routes[h].ids);
}
} // namespace

int main() { exercise(); }
