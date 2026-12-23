#include "strix/weight/formats/fractional_q4_pack.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <vector>

namespace {

using strix::numeric::f16_bits::f16_bits_to_f32;
using strix::numeric::f16_bits::f32_to_f16_bits;
using strix::weight::FractionalKV;
using strix::weight::dequant_q4_group;
using strix::weight::dequant_q4_group_f16_bits;
using strix::weight::dequant_q4_row;
using strix::weight::dequant_q4_row_f16_bits;
using strix::weight::fractional_q4_fp16_bytes;
using strix::weight::fractional_q4_packed_bytes;
using strix::weight::kFractionalQ4Fp16Bytes;
using strix::weight::kFractionalQ4GroupSize;
using strix::weight::kFractionalQ4PackedBytes;
using strix::weight::pack_q4_codes;
using strix::weight::pack_q4_group;
using strix::weight::pack_q4_row;
using strix::weight::unpack_q4_code;
using strix::weight::unpack_q4_group;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::uint32_t f32_bits(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

// Reference matching strix::exec::dense_step::fractional_round (gqa_step_device.hpp).
float reference_fractional_round_value(const float group[32], unsigned i) {
    float lo = group[0];
    float hi = group[0];
    for (unsigned k = 1; k < 32; ++k) {
        lo = std::fmin(lo, group[k]);
        hi = std::fmax(hi, group[k]);
    }
    const float s = f16_bits_to_f32(f32_to_f16_bits(std::fmax((hi > lo ? hi - lo : std::fabs(hi)) / 15.F, 0x1p-24F)));
    const float o = f16_bits_to_f32(f32_to_f16_bits(lo / s));
    return (std::fmin(15.F, std::fmax(0.F, std::nearbyint(group[i] / s - o))) + o) * s;
}

void test_layout_and_ratio() {
    static_assert(sizeof(FractionalKV) == 20);
    static_assert(kFractionalQ4GroupSize == 32);
    static_assert(kFractionalQ4PackedBytes == 20);
    static_assert(kFractionalQ4Fp16Bytes == 64);

    require(sizeof(FractionalKV) == 20, "FractionalKV size must be 20 bytes");
    require(kFractionalQ4Fp16Bytes * 5 == kFractionalQ4PackedBytes * 16, "ratio must be exactly 64/20 = 3.2x");
    const double ratio = static_cast<double>(kFractionalQ4Fp16Bytes) / static_cast<double>(kFractionalQ4PackedBytes);
    require(ratio == 3.2, "exact 3.2x compression ratio");
    std::printf("[PASS] layout: sizeof(FractionalKV)=%zu B vs FP16=%zu B (%.1fx reduction)\n",
                sizeof(FractionalKV), kFractionalQ4Fp16Bytes, ratio);
}

void test_all_nibble_codes_and_edge_scales() {
    // Test every nibble code 0..15 across all 32 positions, with edge FP16 scales/offsets:
    // zero, min subnormal, negative, normal, and large finite values.
    const std::array<std::uint16_t, 7> edge_scales{
        0x0000U,  // +0.0
        0x0001U,  // smallest positive subnormal (2^-24)
        0x03FFU,  // largest subnormal
        0x3C00U,  // 1.0
        0xBC00U,  // -1.0
        0x4A00U,  // 12.0
        0x7BFFU,  // max finite FP16 (65504.0)
    };
    const std::array<std::uint16_t, 6> edge_offsets{
        0x0000U,  // +0.0
        0x0001U,  // min subnormal
        0xB800U,  // -0.5
        0xC780U,  // -7.5
        0x4000U,  // 2.0
        0xC900U,  // -10.0
    };

    for (const std::uint16_t s_bits : edge_scales) {
        for (const std::uint16_t o_bits : edge_offsets) {
            std::array<std::uint8_t, 32> codes{};
            for (unsigned i = 0; i < 32; ++i) {
                codes[i] = static_cast<std::uint8_t>((i + (s_bits & 0xFU)) & 0x0FU);
            }
            FractionalKV packed{};
            pack_q4_codes(codes.data(), s_bits, o_bits, packed);
            require(packed.scale == s_bits, "scale bits preserved");
            require(packed.offset == o_bits, "offset bits preserved");

            std::array<std::uint8_t, 32> unpacked_codes{};
            unpack_q4_group(packed, unpacked_codes.data());
            for (unsigned i = 0; i < 32; ++i) {
                require(unpacked_codes[i] == codes[i], "unpack_q4_group nibble round-trip");
                require(unpack_q4_code(packed, i) == codes[i], "unpack_q4_code nibble round-trip");
            }

            std::array<float, 32> deq_f32{};
            std::array<std::uint16_t, 32> deq_f16{};
            dequant_q4_group(packed, deq_f32.data());
            dequant_q4_group_f16_bits(packed, deq_f16.data());

            const float s = f16_bits_to_f32(s_bits);
            const float o = f16_bits_to_f32(o_bits);
            for (unsigned i = 0; i < 32; ++i) {
                const float ref_f32 = (static_cast<float>(codes[i]) + o) * s;
                const std::uint16_t ref_f16 = f32_to_f16_bits(ref_f32);
                require(f32_bits(deq_f32[i]) == f32_bits(packed.decode(i)),
                        "dequant_q4_group bit-exact with FractionalKV::decode");
                require(f32_bits(deq_f32[i]) == f32_bits(ref_f32),
                        "dequant_q4_group bit-exact with reference formula");
                require(deq_f16[i] == ref_f16,
                        "dequant_q4_group_f16_bits bit-exact with reference FP16 bits");
            }
        }
    }

    // Explicit edge groups for pack_q4_group: zero, subnormal, negative constant, large range.
    const std::array<std::array<float, 32>, 4> edge_groups = {{
        [] {
            std::array<float, 32> g{};
            return g;
        }(),
        [] {
            std::array<float, 32> g{};
            for (unsigned i = 0; i < 32; ++i) g[i] = static_cast<float>(i % 16) * 0x1p-24F;
            return g;
        }(),
        [] {
            std::array<float, 32> g{};
            g.fill(-3.75F);
            return g;
        }(),
        [] {
            std::array<float, 32> g{};
            for (unsigned i = 0; i < 32; ++i) g[i] = (static_cast<float>(i) - 15.5F) * 2048.F;
            return g;
        }(),
    }};

    for (const auto& g : edge_groups) {
        const FractionalKV ref = FractionalKV::encode(std::span<const float, 32>(g));
        const FractionalKV got = pack_q4_group(g.data());
        require(got.scale == ref.scale, "edge group scale matches FractionalKV::encode");
        require(got.offset == ref.offset, "edge group offset matches FractionalKV::encode");
        require(got.packed == ref.packed, "edge group packed nibbles match FractionalKV::encode");

        std::array<float, 32> deq_f32{};
        std::array<std::uint16_t, 32> deq_f16{};
        dequant_q4_group(got, deq_f32.data());
        dequant_q4_group_f16_bits(got, deq_f16.data());
        for (unsigned i = 0; i < 32; ++i) {
            const float ref_fr = reference_fractional_round_value(g.data(), i);
            require(f32_bits(deq_f32[i]) == f32_bits(ref_fr),
                    "edge group dequant matches fractional_round bit-for-bit");
            require(deq_f16[i] == f32_to_f16_bits(ref_fr),
                    "edge group FP16 bits match __float2half(fractional_round) bit-for-bit");
        }
    }

    // Repacking already-dequantized FP32 values (lossless idempotence) for clean representable group.
    std::array<float, 32> clean{};
    for (unsigned i = 0; i < 32; ++i) clean[i] = static_cast<float>(i % 16) - 7.25F;
    const FractionalKV p1 = pack_q4_group(clean.data());
    std::array<float, 32> d1{};
    dequant_q4_group(p1, d1.data());
    for (unsigned i = 0; i < 32; ++i) {
        require(f32_bits(d1[i]) == f32_bits(clean[i]), "clean group exact round-trip");
    }

    std::printf("[PASS] edge cases: all 16 nibble codes, %zu scales x %zu offsets, 4 edge groups\n",
                edge_scales.size(), edge_offsets.size());
}

void test_multi_group_random_rows() {
    std::mt19937 rng(0x5A17C0DEu);
    std::uniform_real_distribution<float> dist(-32.0F, 32.0F);
    // 16 groups per token = 512 elements (Muse-Glimmer full layer: kv=2, K+V, 128 head dim).
    constexpr std::size_t kRows = 64;
    constexpr std::size_t kGroupsPerRow = 16;
    constexpr std::size_t kRowElems = kGroupsPerRow * kFractionalQ4GroupSize;

    std::vector<float> src(kRows * kRowElems);
    for (float& v : src) v = dist(rng);

    std::vector<FractionalKV> packed(kRows * kGroupsPerRow);
    std::vector<float> deq_f32(src.size());
    std::vector<std::uint16_t> deq_f16(src.size());

    pack_q4_row(src.data(), packed.data(), packed.size());
    dequant_q4_row(packed.data(), deq_f32.data(), packed.size());
    dequant_q4_row_f16_bits(packed.data(), deq_f16.data(), packed.size());

    for (std::size_t g = 0; g < packed.size(); ++g) {
        const std::span<const float, 32> in_span(src.data() + g * 32, 32);
        const FractionalKV ref = FractionalKV::encode(in_span);
        require(packed[g].scale == ref.scale, "random row scale matches FractionalKV::encode");
        require(packed[g].offset == ref.offset, "random row offset matches FractionalKV::encode");
        require(packed[g].packed == ref.packed, "random row nibbles match FractionalKV::encode");
        for (unsigned i = 0; i < 32; ++i) {
            const float ref_f32 = reference_fractional_round_value(src.data() + g * 32, i);
            require(f32_bits(deq_f32[g * 32 + i]) == f32_bits(ref_f32),
                    "random row dequant matches fractional_round bit-for-bit");
            require(deq_f16[g * 32 + i] == f32_to_f16_bits(ref_f32),
                    "random row FP16 bits match store_heads bit-for-bit");
        }
    }

    // Also verify byte-exact re-packing of the quantized codes (lossless transport).
    std::vector<FractionalKV> repacked(packed.size());
    for (std::size_t g = 0; g < packed.size(); ++g) {
        std::array<std::uint8_t, 32> codes{};
        unpack_q4_group(packed[g], codes.data());
        pack_q4_codes(codes.data(), packed[g].scale, packed[g].offset, repacked[g]);
        require(std::memcmp(&repacked[g], &packed[g], sizeof(FractionalKV)) == 0,
                "lossless byte-exact code unpack/repack");
    }

    std::printf("[PASS] random rows: %zu rows x %zu groups (%zu elements) bit-exact vs FractionalKV & fractional_round\n",
                kRows, kGroupsPerRow, src.size());
}

void test_memory_budget_460k() {
    // Muse-Glimmer: 13 full-attention layers, kv=2, K+V, head_dim=128 -> 512 elements/token/layer.
    constexpr std::size_t kCtx = 460800;  // 450 * 1024 (~460K tokens)
    constexpr std::size_t kFullLayers = 13;
    constexpr std::size_t kElemsPerTokenPerLayer = 2 * 2 * 128;  // 512
    constexpr std::size_t kTotalElems = kCtx * kFullLayers * kElemsPerTokenPerLayer;

    const std::size_t fp16_bytes = fractional_q4_fp16_bytes(kTotalElems);
    const std::size_t packed_bytes = fractional_q4_packed_bytes(kTotalElems);
    const double fp16_gb = static_cast<double>(fp16_bytes) / 1e9;
    const double packed_gb = static_cast<double>(packed_bytes) / 1e9;
    const double reduction = static_cast<double>(fp16_bytes) / static_cast<double>(packed_bytes);

    require(fp16_bytes == 6'134'169'600ULL, "expected 6.134 GB expanded FP16 KV at 460K ctx");
    require(packed_bytes == 1'916'928'000ULL, "expected 1.917 GB packed Q4 KV at 460K ctx");
    require(reduction == 3.2, "expected exact 3.2x memory reduction");

    std::printf("[PASS] memory budget (460K ctx x 13 full layers): %.2f GB -> %.2f GB (%.1fx smaller, saved %.2f GB)\n",
                fp16_gb, packed_gb, reduction, fp16_gb - packed_gb);
}

}  // namespace

int main() {
    test_layout_and_ratio();
    test_all_nibble_codes_and_edge_scales();
    test_multi_group_random_rows();
    test_memory_budget_460k();
    std::printf("ALL muse_kv4_pack_tests PASSED\n");
    return 0;
}
