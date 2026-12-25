// Minimal unit + GPU lifecycle tests for Wave-B2 (hy4_cuda_loader):
//   1. Carbon P3-3 dfly_uses_logit_correction predicate alignment.
//   2. Opt-in int4_g128 DFly2 draft head quantization (BF16 / F32 / Q8_0 -> 68 B/group) & VRAM math.
//   3. Opt-in MoE int4_g128 split-scale de-interleaving (68 B/group -> 64 B-aligned nibbles + FP32 scales, 0 ULP).
//   4. Default-off struct invariants and DeviceArena 256 B alignment + release lifecycle.

#include "cuda/models/hy4/hy4_cuda_loader.hpp"

#include "strix/q8_0_rule.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strix::hy4::cuda_backend;
namespace g128 = strix::weight::int4_g128;
namespace sf = strix::weight::scalar_float;

int failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
            ++failures;                                                                   \
        }                                                                                 \
    } while (0)

void test_p3_3_use_lc_predicate() {
    strix::hy4::dfly::Geometry g{};

    g.has_hidden_correction = false;
    g.has_logit_correction = true;
    CHECK(dfly_uses_logit_correction(g), "v4.1 (!hc && lc) must enable use_lc");

    g.has_hidden_correction = true;
    g.has_logit_correction = true;
    CHECK(!dfly_uses_logit_correction(g), "dual (hc && lc) must disable use_lc consistently");

    g.has_hidden_correction = true;
    g.has_logit_correction = false;
    CHECK(!dfly_uses_logit_correction(g), "v4.0 (hc && !lc) must disable use_lc");

    g.has_hidden_correction = false;
    g.has_logit_correction = false;
    CHECK(!dfly_uses_logit_correction(g), "(!hc && !lc) must disable use_lc");
}

void test_default_off_invariants() {
    LoaderOptions opts{};
    CHECK(!opts.dfly_int4_head, "LoaderOptions::dfly_int4_head must default false");
    CHECK(!opts.moe_split_scales, "LoaderOptions::moe_split_scales must default false");
    CHECK(opts.moe_fused_gate_up, "LoaderOptions::moe_fused_gate_up must default true");

    Hy4CudaDflyWeights dw{};
    CHECK(dw.lm_head_int4 == nullptr, "Hy4CudaDflyWeights::lm_head_int4 must default nullptr");

    Hy4CudaLayerWeights lw{};
    CHECK(lw.ffn_gate_up_exps == nullptr, "ffn_gate_up_exps must default nullptr");
    CHECK(lw.ffn_gate_exps_scales == nullptr, "ffn_gate_exps_scales must default nullptr");
    CHECK(lw.ffn_up_exps_scales == nullptr, "ffn_up_exps_scales must default nullptr");
    CHECK(lw.ffn_down_exps_scales == nullptr, "ffn_down_exps_scales must default nullptr");

    LoadSummary sum{};
    CHECK(!sum.dfly_int4_head, "LoadSummary::dfly_int4_head must default false");
    CHECK(sum.dfly_int4_head_bytes == 0ULL, "LoadSummary::dfly_int4_head_bytes must default 0");
    CHECK(!sum.moe_split_scales, "LoadSummary::moe_split_scales must default false");
    CHECK(!sum.moe_fused_gate_up, "LoadSummary::moe_fused_gate_up must default false");
}

void test_vram_and_geometry_math() {
    // Hy4.1-flash-INT4 lm_head: vocab=120832, hidden=3072.
    constexpr std::uint64_t kVocab = 120832ULL;
    constexpr std::uint64_t kHidden = 3072ULL;
    constexpr std::uint64_t bf16_bytes = kVocab * kHidden * 2ULL;
    constexpr std::uint64_t int4_bytes = kVocab * g128::row_block_bytes(kHidden);
    static_assert(bf16_bytes == 742391808ULL, "BF16 lm_head exact byte size");
    static_assert(int4_bytes == 197197824ULL, "int4_g128 draft head exact byte size (~197.2 MB)");
    static_assert(bf16_bytes - int4_bytes == 545193984ULL, "bandwidth savings per DFly2 block (~545.2 MB)");

    // Hy4.1-flash-INT4 MoE bank per tensor: E=512, rows=1536, cols=1536 (12 groups).
    constexpr std::uint64_t kExperts = 512ULL;
    constexpr std::uint64_t kRows = 1536ULL;
    constexpr std::uint64_t kCols = 1536ULL;
    constexpr std::uint64_t groups = kExperts * kRows * (kCols / g128::kGroupSize);
    constexpr std::uint64_t interleaved_bytes = groups * g128::kRowBlockBytes;
    constexpr std::uint64_t nibble_bytes = groups * g128::kCodeBytesPerGroup;
    constexpr std::uint64_t scale_bytes = groups * sizeof(float);
    static_assert(nibble_bytes + scale_bytes == interleaved_bytes, "split-scale MoE has 0 B net VRAM delta");
    static_assert((nibble_bytes % 256ULL) == 0ULL, "MoE nibble plane size is 256 B aligned");
    static_assert((scale_bytes % 256ULL) == 0ULL, "MoE scale plane size is 256 B aligned");
}

void test_quantize_int4_g128_roundtrip() {
    constexpr std::size_t kCols = 3072U;
    constexpr std::size_t kRows = 8U;
    constexpr std::size_t kElems = kRows * kCols;
    constexpr std::size_t kGroups = kElems / g128::kGroupSize;
    constexpr std::size_t kOutBytes = kGroups * g128::kRowBlockBytes;

    std::mt19937 rng(0x57415645U);
    std::normal_distribution<float> dist(0.0F, 0.05F);
    std::vector<float> f32_in(kElems);
    for (float& v : f32_in) v = dist(rng);

    // Group 0: exact zeros.
    for (std::size_t j = 0U; j < g128::kGroupSize; ++j) f32_in[j] = 0.0F;
    // Group 1: sub-FP16 BF16 tiny magnitudes (~1e-10F, which would flush to 0 in FP16!).
    for (std::size_t j = 0U; j < g128::kGroupSize; ++j) {
        f32_in[g128::kGroupSize + j] = (j % 2U == 0U ? 1.0F : -0.5F) * 1.0e-10F;
    }

    // 1. BF16 -> int4_g128 round-trip.
    std::vector<std::uint8_t> bf16_bytes(kElems * 2U);
    std::vector<float> bf16_ref(kElems);
    for (std::size_t i = 0U; i < kElems; ++i) {
        const std::uint16_t b = sf::bf16_encode(f32_in[i]);
        g128::write_u16_le(bf16_bytes.data() + i * 2U, b);
        bf16_ref[i] = sf::u2f(std::uint32_t{b} << 16U);
    }

    std::vector<std::uint8_t> blocks_bf16(kOutBytes);
    CHECK(quantize_bf16_to_int4_g128(bf16_bytes, blocks_bf16), "quantize_bf16_to_int4_g128 succeeded");

    double dot = 0.0, na = 0.0, nb = 0.0;
    std::vector<float> dec_row(kCols);
    for (std::size_t r = 0U; r < kRows; ++r) {
        const auto row_blk = std::span<const std::uint8_t>(
            blocks_bf16.data() + r * g128::row_block_bytes(kCols), g128::row_block_bytes(kCols));
        CHECK(g128::decode_row_blocks(row_blk, kCols, dec_row), "decode_row_blocks succeeded");
        for (std::size_t c = 0U; c < kCols; ++c) {
            const float ref = bf16_ref[r * kCols + c];
            const float got = dec_row[c];
            dot += double(ref) * double(got);
            na += double(ref) * double(ref);
            nb += double(got) * double(got);
        }
        if (r == 0U) {
            for (std::size_t j = 0U; j < g128::kGroupSize; ++j) {
                CHECK(dec_row[j] == 0.0F, "zero group decodes to exact 0.0F");
            }
            for (std::size_t j = 0U; j < g128::kGroupSize; ++j) {
                const float ref = bf16_ref[g128::kGroupSize + j];
                const float got = dec_row[g128::kGroupSize + j];
                CHECK(std::fabs(got - ref) <= std::fabs(ref) * 0.25F, "sub-FP16 BF16 tiny scale preserved");
            }
        }
    }
    const double cos_bf16 = dot / (std::sqrt(na) * std::sqrt(nb));
    CHECK(cos_bf16 > 0.992, "BF16 -> int4_g128 cosine > 0.992");

    // 2. F32 -> int4_g128 matches BF16 input when given exact BF16-rounded floats.
    std::vector<std::uint8_t> blocks_f32(kOutBytes);
    CHECK(quantize_f32_to_int4_g128(bf16_ref, blocks_f32), "quantize_f32_to_int4_g128 succeeded");
    CHECK(blocks_f32 == blocks_bf16, "BF16 and BF16-widened F32 quantize bit-identically");

    // 3. Q8_0 -> int4_g128 round-trip.
    constexpr std::size_t kQ8Blocks = kElems / strix::q8_0::group_values;
    std::vector<std::uint8_t> q8_bytes(kQ8Blocks * strix::q8_0::block_bytes);
    for (std::size_t b = 0U; b < kQ8Blocks; ++b) {
        const auto grp = strix::q8_0::quantize_group(f32_in.data() + b * strix::q8_0::group_values);
        std::uint16_t d_f16 = 0U;
        (void)strix::weight::ieee_half::encode_finite(grp.d, d_f16);
        std::uint8_t* p = q8_bytes.data() + b * strix::q8_0::block_bytes;
        g128::write_u16_le(p, d_f16);
        std::memcpy(p + 2U, grp.q, strix::q8_0::group_values);
    }
    std::vector<std::uint8_t> blocks_q8(kOutBytes);
    CHECK(quantize_q8_0_to_int4_g128(q8_bytes, blocks_q8), "quantize_q8_0_to_int4_g128 succeeded");

    // 4. Non-finite and size mismatch rejection.
    std::vector<float> bad_f32(g128::kGroupSize, 0.0F);
    bad_f32[17] = std::numeric_limits<float>::quiet_NaN();
    std::vector<std::uint8_t> one_blk(g128::kRowBlockBytes);
    CHECK(!quantize_f32_to_int4_g128(bad_f32, one_blk), "rejects NaN in f32 quantize");
    bad_f32[17] = std::numeric_limits<float>::infinity();
    CHECK(!quantize_f32_to_int4_g128(bad_f32, one_blk), "rejects Inf in f32 quantize");
    CHECK(!quantize_f32_to_int4_g128(std::span<const float>(f32_in.data(), 64U), one_blk),
          "rejects non-multiple-of-128 size");
}

void test_split_int4_g128_blocks_exact() {
    constexpr std::size_t kCols = 1536U;
    constexpr std::size_t kRows = 16U;
    constexpr std::size_t kGroups = kRows * (kCols / g128::kGroupSize);

    std::mt19937 rng(0x53504C54U);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    std::vector<float> src(kRows * kCols);
    for (float& v : src) v = dist(rng);

    std::vector<std::uint8_t> interleaved(kGroups * g128::kRowBlockBytes);
    CHECK(quantize_f32_to_int4_g128(src, interleaved), "quantize source for split test");

    std::vector<std::uint8_t> nibbles(kGroups * g128::kCodeBytesPerGroup);
    std::vector<float> scales(kGroups);
    CHECK(split_int4_g128_blocks(interleaved, nibbles, scales), "split_int4_g128_blocks succeeded");

    // Verify 0-ULP bitwise match against decode_row_blocks for every element.
    std::vector<float> ref_row(kCols);
    for (std::size_t r = 0U; r < kRows; ++r) {
        const std::size_t r_groups = kCols / g128::kGroupSize;
        CHECK(g128::decode_row_blocks(
                  std::span<const std::uint8_t>(interleaved.data() + r * r_groups * g128::kRowBlockBytes,
                                                r_groups * g128::kRowBlockBytes),
                  kCols, ref_row),
              "decode interleaved row");
        for (std::size_t g = 0U; g < r_groups; ++g) {
            const std::size_t gi = r * r_groups + g;
            const float s = scales[gi];
            const std::uint8_t* nib_p = nibbles.data() + gi * g128::kCodeBytesPerGroup;
            for (std::size_t w = 0U; w < g128::kWordsPerGroup; ++w) {
                const std::uint32_t word = g128::read_u32_le(nib_p + w * 4U);
                for (unsigned j = 0U; j < g128::kPackFactor; ++j) {
                    const float got = static_cast<float>(g128::decode_nibble(word, j)) * s;
                    const float ref = ref_row[g * g128::kGroupSize + w * g128::kPackFactor + j];
                    CHECK(sf::f2u(got) == sf::f2u(ref), "0-ULP exact match after split_int4_g128_blocks");
                }
            }
        }
    }

    // Reject non-finite scale in interleaved input.
    std::vector<std::uint8_t> bad_blk(g128::kRowBlockBytes, 0U);
    g128::write_u32_le(bad_blk.data(), 0x7FC00000U);  // NaN
    std::vector<std::uint8_t> one_nib(g128::kCodeBytesPerGroup);
    float one_scale = 0.0F;
    CHECK(!split_int4_g128_blocks(bad_blk, one_nib, std::span<float>(&one_scale, 1U)),
          "split_int4_g128_blocks rejects NaN scale");
}

void test_device_arena_int4_head_lifecycle() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP GPU lifecycle check (no CUDA device)\n");
        return;
    }
    CHECK(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0)");

    // Simulate dfly.lm_head_int4 (197.2 MB) + split-scale MoE nibble/scale planes in DeviceArena.
    constexpr std::uint64_t kDraftHeadBytes = 120832ULL * g128::row_block_bytes(3072U);
    constexpr std::uint64_t kSampleGroups = 256ULL;
    const std::vector<std::uint64_t> sizes = {
        kDraftHeadBytes,
        kSampleGroups * g128::kCodeBytesPerGroup,
        kSampleGroups * sizeof(float),
    };
    DeviceArena arena;
    const auto res = arena.plan(sizes, 2ULL << 30U, 256ULL);
    arena.commit();
    CHECK(arena.slab_count() == 1U, "single slab for ~197 MB allocation");
    CHECK(arena.requested_bytes() == sizes[0] + sizes[1] + sizes[2], "exact requested bytes");

    for (std::size_t i = 0U; i < res.size(); ++i) {
        void* p = arena.resolve(res[i]);
        CHECK(p != nullptr, "resolved pointer non-null");
        CHECK((reinterpret_cast<std::uintptr_t>(p) & 255ULL) == 0ULL, "256-byte aligned device pointer");
    }

    // Upload a quantized strip into the draft head slab and verify D2H round-trip.
    std::vector<float> h_src(kSampleGroups * g128::kGroupSize);
    for (std::size_t i = 0U; i < h_src.size(); ++i) h_src[i] = static_cast<float>(int(i % 15U) - 7) * 0.01F;
    std::vector<std::uint8_t> h_blk(kSampleGroups * g128::kRowBlockBytes);
    CHECK(quantize_f32_to_int4_g128(h_src, h_blk), "quantize sample strip");

    void* d_head = arena.resolve(res[0]);
    CHECK(cudaMemcpy(d_head, h_blk.data(), h_blk.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D strip");
    std::vector<std::uint8_t> h_back(h_blk.size());
    CHECK(cudaMemcpy(h_back.data(), d_head, h_back.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H strip");
    CHECK(h_back == h_blk, "H2D -> D2H int4_g128 draft head strip bit-identical");

    arena.release();
    CHECK(arena.slab_count() == 0U && arena.allocated_bytes() == 0ULL, "arena.release() cleans up slabs");
}

}  // namespace

int main() {
    test_p3_3_use_lc_predicate();
    test_default_off_invariants();
    test_vram_and_geometry_math();
    test_quantize_int4_g128_roundtrip();
    test_split_int4_g128_blocks_exact();
    test_device_arena_int4_head_lifecycle();

    if (failures != 0) {
        std::fprintf(stderr, "hy4_loader_wave_b2_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("hy4_loader_wave_b2_tests: PASS\n");
    return 0;
}
