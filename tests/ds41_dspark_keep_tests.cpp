// A pruned DSpark stage (fewer router rows, routed tensors compacted to the same count) against the full stage with
// the dropped experts masked out of selection (bias -1e30). Keeping the contiguous ids [E/4, 3E/4) puts the same
// experts below the combine split on both sides (split = count / 2), so the host reference MoE must agree bitwise.
#include "strix/deepseek41/dspark/ds41_dspark.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strix::ds41::dspark;
using strix::ds41::ExpertTensors;
using strix::ds41::WeightFormat;

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::uint32_t next(std::uint32_t& s) {
    s = s * 1664525U + 1013904223U;
    return s >> 8U;
}
// Bytes in [lo, lo + 16): every byte is a sane E8M0 / FP16-high scale and any code nibble.
std::vector<std::uint8_t> fill(std::size_t n, std::uint8_t lo, std::uint32_t seed) {
    std::vector<std::uint8_t> v(n);
    for (auto& b : v) b = static_cast<std::uint8_t>(lo + (next(seed) & 15U));
    return v;
}
std::vector<float> values(std::size_t n, float scale, std::uint32_t seed) {
    std::vector<float> v(n);
    for (auto& x : v) x = (static_cast<float>(next(seed) & 0xffffU) / 32768.0F - 1.0F) * scale;
    return v;
}

void test_pruned_stage_matches_masked_full() {
    constexpr std::uint32_t full = 8, first = full / 4U, count = full / 2U, rows = block_size;
    ExpertTensors routed;
    routed.gate_up_format = WeightFormat::mxfp4; routed.down_format = WeightFormat::mxfp4; routed.hidden = hidden; routed.inter = inter;
    ExpertTensors shared;
    shared.gate_up_format = WeightFormat::q8_0; shared.down_format = WeightFormat::q8_0; shared.hidden = hidden; shared.inter = inter;
    const std::size_t g = routed.gate_row_bytes() * inter, d = routed.down_row_bytes() * hidden;
    const auto gate = fill(full * g, 0x78U, 1U), up = fill(full * g, 0x78U, 2U), down = fill(full * d, 0x78U, 3U);
    const auto sg = fill(shared.gate_row_bytes() * inter, 0x10U, 4U), su = fill(shared.gate_row_bytes() * inter, 0x10U, 5U);
    const auto sd = fill(shared.down_row_bytes() * hidden, 0x10U, 6U);
    shared.gate = sg; shared.up = su; shared.down = sd;
    const auto router = values(std::size_t{full} * hidden, 0.05F, 7U), x = values(std::size_t{rows} * hidden, 1.0F, 8U);
    auto bias = values(full, 0.01F, 9U), bias_image = values(full, 0.01F, 10U);
    for (std::uint32_t e = 0; e < full; ++e)
        if (e < first || e >= first + count) bias[e] = bias_image[e] = -1.0e30F;

    StageWeights a{};
    a.router = router; a.bias = bias; a.bias_image = bias_image; a.routed = routed; a.shared = shared;
    a.routed.gate = gate; a.routed.up = up; a.routed.down = down;
    StageWeights b = a;
    b.router = std::span<const float>(router).subspan(std::size_t{first} * hidden, std::size_t{count} * hidden);
    b.bias = std::span<const float>(bias).subspan(first, count);
    b.bias_image = std::span<const float>(bias_image).subspan(first, count);
    b.routed.gate = std::span<const std::uint8_t>(gate).subspan(first * g, count * g);
    b.routed.up = std::span<const std::uint8_t>(up).subspan(first * g, count * g);
    b.routed.down = std::span<const std::uint8_t>(down).subspan(first * d, count * d);
    expect(stage_experts(a) == full && stage_experts(b) == count, "stage_experts from router rows");

    const auto ya = moe(a, x, rows), yb = moe(b, x, rows);
    expect(ya.size() == yb.size() && ya.size() == std::size_t{rows} * hidden, "moe sizes");
    std::size_t diff = 0, nonzero = 0;
    for (std::size_t i = 0; i < ya.size(); ++i) {
        diff += std::memcmp(&ya[i], &yb[i], sizeof(float)) != 0 ? 1U : 0U;
        nonzero += ya[i] != 0.0F ? 1U : 0U;
    }
    expect(nonzero > ya.size() / 2U, "moe output is populated");
    expect(diff == 0U, "pruned stage differs from the masked full stage in " + std::to_string(diff) + " values");
}

} // namespace

int main() {
    try {
        test_pruned_stage_matches_masked_full();
        std::printf("ds41 dspark keep tests: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41 dspark keep tests: FAIL: %s\n", e.what());
        return 1;
    }
}
