// Focused unit & GPU smoke test for Hy4.1-flash-INT4 CUDA multimodal vision:
//   1. Standalone CUDA GPU unit tests (always run, no external checkpoint required):
//      - Hy4 M-RoPE [12, 10, 10] interleaved table gather & CUDA enqueue_rope_interleaved_bf16 0-ULP parity
//        (native 1D identity past native_from, 3D spatial divergence inside image span)
//      - CUDA cc::embedding_rows BF16 image row splice + enqueue_broadcast_4stream 0-ULP parity
//      - Engram kDeadBit n-gram barrier (strix::engram::dead_token + hy4::EngramRows) + CUDA
//        eng::enqueue_inject_normalized_bf16 gate_off masking (0-ULP preservation on image rows)
//   2. Live Hy4CudaForward GPU smoke test (when `--model <hy4-checkpoint>` is supplied):
//      - Text-only prompts stay 100% bit-identical (0-ULP) before bind, after empty bind, after clear_slot_image,
//        and after reset_slot across prefill, step, forward_rows, and multi-slot forward_cohort
//      - Synthetic SlotImage span splices BF16 image embeddings, applies KV-aligned M-RoPE, and enforces
//        kDeadBit + gate_off barrier across prefill (single & multi-chunk lookahead), step, forward_rows,
//        and multi-slot forward_cohort (verified at 0-ULP by swapping plan.token A <-> B with identical image rows!)
//      - Input validation (mismatched image token, out-of-range slot/width/axis/positions)

#include "cuda/core/engram_row_prep.cuh"
#include "cuda/core/mla_ops.cuh"
#include "cuda/models/hy4/hy4_cuda_forward.hpp"
#include "hy4/ref/hy4_host_ref.hpp"
#include "ops/rope/rope.hpp"
#include "strix/cuda_core/dense.hpp"
#include "strix/engram/hasher.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/vision/mrope.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace cc = ::strix::cuda_core;
namespace mla = ::strix::cuda::core::mla_ops;
namespace eng = ::strix::cuda::core::engram;
namespace vis = ::strix::vision;
namespace hy4 = ::strix::hy4;
namespace hy4c = ::strix::hy4::cuda_backend;

int g_failures = 0;

void require_true(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(cond) require_true((cond), #cond, __LINE__)

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

std::uint16_t f32_to_bf16(float x) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    const std::uint32_t lsb = (u >> 16U) & 1U;
    return static_cast<std::uint16_t>((u + 0x7FFFU + lsb) >> 16U);
}

float bf16_to_f32(std::uint16_t h) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U);
}

bool vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    float m = 0.0F;
    for (std::size_t i = 0U; i < n; ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0U; i < n; ++i) {
        const double x = a[i];
        const double y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

bool all_finite(const std::vector<float>& v) noexcept {
    for (const float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return !v.empty();
}

std::array<std::uint8_t, 32> hy4_mrope_axis() {
    const vis::MropeSections sec{{12U, 10U, 10U}, true};
    return vis::mrope_axis_table<32>(sec);
}

// Builds a synthetic ImagePromptPlan with a 2x2 spatial grid at [img_pos0, img_pos0 + 4).
vis::ImagePromptPlan make_synthetic_plan(std::uint32_t hidden, std::uint32_t image_token,
                                         std::uint32_t context, std::uint32_t prompt_len,
                                         std::uint32_t img_pos0, float value_bias,
                                         bool spatial_2d = true) {
    constexpr std::uint32_t kImgRows = 4U;
    vis::ImagePromptPlan plan;
    plan.width = hidden;
    plan.token = image_token;
    plan.tokens.resize(prompt_len);
    for (std::uint32_t i = 0U; i < prompt_len; ++i) {
        plan.tokens[i] = 40U + i * 7U;
    }
    for (std::uint32_t r = 0U; r < kImgRows; ++r) {
        plan.tokens[img_pos0 + r] = image_token;
    }
    plan.spans.push_back({img_pos0, kImgRows, 0U});
    plan.rows.resize(std::size_t{kImgRows} * hidden);
    for (std::uint32_t r = 0U; r < kImgRows; ++r) {
        for (std::uint32_t c = 0U; c < hidden; ++c) {
            const float v = value_bias + 0.03125F * static_cast<float>((static_cast<int>((r * 31U + c * 13U) % 29U) - 14));
            plan.rows[std::size_t{r} * hidden + c] = f32_to_bf16(v);
        }
    }

    vis::SpanLayout layout;
    layout.role.assign(kImgRows, vis::SpanLayout::Role::image);
    if (spatial_2d) {
        // 2x2 grid -> (t=0, h=r/2, w=r%2), giving delta = -2 and KV-aligned shift +2 on image span!
        for (std::uint32_t r = 0U; r < kImgRows; ++r) {
            layout.lm_pos.push_back({0U, r / 2U, r % 2U});
        }
    } else {
        // 1D sequential positions -> (r, r, r), delta = 0, identical to native 1D RoPE!
        for (std::uint32_t r = 0U; r < kImgRows; ++r) {
            layout.lm_pos.push_back({r, r, r});
        }
    }
    const std::array<vis::MropeSpan, 1> mspans{{{img_pos0, &layout}}};
    const vis::MropePositions mp = vis::mrope_positions(prompt_len, mspans);
    plan.positions = vis::mrope_kv_aligned(mp);
    plan.delta = mp.delta;
    for (std::uint32_t p = prompt_len; p < context; ++p) {
        const auto v = static_cast<std::int64_t>(p);
        plan.positions.push_back({v, v, v});
    }
    return plan;
}

// ---- 1. Standalone GPU unit tests (always run) ----------------------------------------------------------------------

void test_mrope_and_cuda_rope_kernel(cudaStream_t stream) {
    constexpr std::uint32_t kCtx = 32U;
    constexpr std::uint32_t kPairs = 32U;
    constexpr std::uint32_t kRows = 10U;
    constexpr std::uint32_t kHeads = 2U;
    constexpr std::uint32_t kHeadDim = 64U;
    constexpr float kTheta = 1000000.0F;

    const auto axis = hy4_mrope_axis();
    const auto plan = make_synthetic_plan(64U, 120025U, kCtx, kRows, 2U, 0.25F, true);
    const std::uint32_t until = static_cast<std::uint32_t>(plan.override_until(4U));
    CHECK(plan.native_from() == 6U);
    CHECK(until == 8U);

    std::vector<float> h_cos_1d(kCtx * kPairs), h_sin_1d(kCtx * kPairs);
    ::strix::ops::rope::build_native_table(kTheta, kPairs, 0U, kCtx,
                                           ::strix::ops::rope::Round::bf16,
                                           h_cos_1d.data(), h_sin_1d.data());

    std::vector<float> h_cos_mr(kCtx * kPairs), h_sin_mr(kCtx * kPairs);
    h_cos_mr = h_cos_1d;
    h_sin_mr = h_sin_1d;
    vis::mrope_gather_split_rows<32>(
        h_cos_1d, h_sin_1d,
        std::span<const std::array<std::int64_t, 3>>(plan.positions.data(), until),
        axis,
        std::span<float>(h_cos_mr.data(), std::size_t{until} * kPairs),
        std::span<float>(h_sin_mr.data(), std::size_t{until} * kPairs));

    // Past native_from (positions 6..31), M-RoPE table must match native 1D bit-for-bit.
    for (std::uint32_t p = static_cast<std::uint32_t>(plan.native_from()); p < kCtx; ++p) {
        for (std::uint32_t j = 0U; j < kPairs; ++j) {
            const std::size_t idx = std::size_t{p} * kPairs + j;
            CHECK(std::bit_cast<std::uint32_t>(h_cos_mr[idx]) == std::bit_cast<std::uint32_t>(h_cos_1d[idx]));
            CHECK(std::bit_cast<std::uint32_t>(h_sin_mr[idx]) == std::bit_cast<std::uint32_t>(h_sin_1d[idx]));
        }
    }

    // Run CUDA enqueue_rope_interleaved_bf16 with both 1D and M-RoPE tables and check 0-ULP on rows >= 6 + divergence on image rows 2..5.
    const std::size_t n_elems = std::size_t{kRows} * kHeads * kHeadDim;
    std::vector<float> h_in(n_elems);
    for (std::size_t i = 0U; i < n_elems; ++i) {
        h_in[i] = bf16_to_f32(f32_to_bf16(0.125F * static_cast<float>((static_cast<int>(i % 19U) - 9))));
    }

    float *d_x1 = nullptr, *d_x2 = nullptr, *d_c1 = nullptr, *d_s1 = nullptr, *d_cm = nullptr, *d_sm = nullptr;
    check_cuda(cudaMalloc(&d_x1, n_elems * sizeof(float)), "d_x1");
    check_cuda(cudaMalloc(&d_x2, n_elems * sizeof(float)), "d_x2");
    check_cuda(cudaMalloc(&d_c1, h_cos_1d.size() * sizeof(float)), "d_c1");
    check_cuda(cudaMalloc(&d_s1, h_sin_1d.size() * sizeof(float)), "d_s1");
    check_cuda(cudaMalloc(&d_cm, h_cos_mr.size() * sizeof(float)), "d_cm");
    check_cuda(cudaMalloc(&d_sm, h_sin_mr.size() * sizeof(float)), "d_sm");

    check_cuda(cudaMemcpyAsync(d_x1, h_in.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice, stream), "x1 H2D");
    check_cuda(cudaMemcpyAsync(d_x2, h_in.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice, stream), "x2 H2D");
    check_cuda(cudaMemcpyAsync(d_c1, h_cos_1d.data(), h_cos_1d.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "c1 H2D");
    check_cuda(cudaMemcpyAsync(d_s1, h_sin_1d.data(), h_sin_1d.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "s1 H2D");
    check_cuda(cudaMemcpyAsync(d_cm, h_cos_mr.data(), h_cos_mr.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "cm H2D");
    check_cuda(cudaMemcpyAsync(d_sm, h_sin_mr.data(), h_sin_mr.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "sm H2D");

    check_cuda(mla::enqueue_rope_interleaved_bf16(d_x1, kRows, kHeads, kHeads * kHeadDim, kHeadDim, 0U, kPairs,
                                                  d_c1, d_s1, 0U, nullptr, stream),
               "rope 1d");
    check_cuda(mla::enqueue_rope_interleaved_bf16(d_x2, kRows, kHeads, kHeads * kHeadDim, kHeadDim, 0U, kPairs,
                                                  d_cm, d_sm, 0U, nullptr, stream),
               "rope mrope");

    std::vector<float> out_1d(n_elems), out_mr(n_elems);
    check_cuda(cudaMemcpyAsync(out_1d.data(), d_x1, n_elems * sizeof(float), cudaMemcpyDeviceToHost, stream), "x1 D2H");
    check_cuda(cudaMemcpyAsync(out_mr.data(), d_x2, n_elems * sizeof(float), cudaMemcpyDeviceToHost, stream), "x2 D2H");
    check_cuda(cudaStreamSynchronize(stream), "rope sync");

    const std::size_t row_stride = std::size_t{kHeads} * kHeadDim;
    // Rows 2..5 (image span) must differ under 2D M-RoPE vs 1D RoPE.
    bool any_img_diff = false;
    for (std::size_t i = 2U * row_stride; i < 6U * row_stride; ++i) {
        if (std::bit_cast<std::uint32_t>(out_1d[i]) != std::bit_cast<std::uint32_t>(out_mr[i])) {
            any_img_diff = true;
            break;
        }
    }
    CHECK(any_img_diff);

    // Rows 6..9 (text after image, KV-aligned) must be 0-ULP bit-identical!
    for (std::size_t i = 6U * row_stride; i < kRows * row_stride; ++i) {
        CHECK(std::bit_cast<std::uint32_t>(out_1d[i]) == std::bit_cast<std::uint32_t>(out_mr[i]));
    }

    (void)cudaFree(d_x1);
    (void)cudaFree(d_x2);
    (void)cudaFree(d_c1);
    (void)cudaFree(d_s1);
    (void)cudaFree(d_cm);
    (void)cudaFree(d_sm);
}

void test_embedding_splice_and_broadcast(cudaStream_t stream) {
    constexpr std::uint32_t kVocab = 16U;
    constexpr std::uint32_t kHidden = 128U;
    constexpr std::uint32_t kRows = 8U;
    constexpr std::uint32_t kImgRows = 3U;

    std::vector<std::uint16_t> h_vocab(std::size_t{kVocab} * kHidden);
    for (std::uint32_t v = 0U; v < kVocab; ++v) {
        for (std::uint32_t c = 0U; c < kHidden; ++c) {
            h_vocab[std::size_t{v} * kHidden + c] = f32_to_bf16(static_cast<float>(v + 1U) + 0.0078125F * static_cast<float>(c));
        }
    }
    std::vector<std::uint16_t> h_img(std::size_t{kImgRows} * kHidden);
    for (std::uint32_t r = 0U; r < kImgRows; ++r) {
        for (std::uint32_t c = 0U; c < kHidden; ++c) {
            h_img[std::size_t{r} * kHidden + c] = f32_to_bf16(-10.0F - static_cast<float>(r) - 0.015625F * static_cast<float>(c));
        }
    }
    const std::array<std::uint32_t, kRows> h_tok_ids{1U, 2U, 15U, 15U, 15U, 5U, 6U, 7U};
    const std::array<std::uint32_t, kImgRows> h_img_ids{0U, 1U, 2U};

    std::uint16_t *d_vocab = nullptr, *d_img = nullptr;
    std::uint32_t *d_toks = nullptr, *d_img_ids = nullptr;
    float *d_xn = nullptr, *d_x0 = nullptr;
    check_cuda(cudaMalloc(&d_vocab, h_vocab.size() * sizeof(std::uint16_t)), "d_vocab");
    check_cuda(cudaMalloc(&d_img, h_img.size() * sizeof(std::uint16_t)), "d_img");
    check_cuda(cudaMalloc(&d_toks, sizeof(h_tok_ids)), "d_toks");
    check_cuda(cudaMalloc(&d_img_ids, sizeof(h_img_ids)), "d_img_ids");
    check_cuda(cudaMalloc(&d_xn, std::size_t{kRows} * kHidden * sizeof(float)), "d_xn");
    check_cuda(cudaMalloc(&d_x0, std::size_t{kRows} * 4U * kHidden * sizeof(float)), "d_x0");

    check_cuda(cudaMemcpyAsync(d_vocab, h_vocab.data(), h_vocab.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream), "vocab H2D");
    check_cuda(cudaMemcpyAsync(d_img, h_img.data(), h_img.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream), "img H2D");
    check_cuda(cudaMemcpyAsync(d_toks, h_tok_ids.data(), sizeof(h_tok_ids), cudaMemcpyHostToDevice, stream), "toks H2D");
    check_cuda(cudaMemcpyAsync(d_img_ids, h_img_ids.data(), sizeof(h_img_ids), cudaMemcpyHostToDevice, stream), "img ids H2D");

    cc::DenseWeight emb_w{};
    emb_w.data = d_vocab;
    emb_w.format = cc::WeightFormat::bf16;
    emb_w.in = kHidden;
    emb_w.out = kVocab;
    cc::DenseWeight img_w{};
    img_w.data = d_img;
    img_w.format = cc::WeightFormat::bf16;
    img_w.in = kHidden;
    img_w.out = kImgRows;
    check_cuda(cc::embedding_rows(emb_w, d_toks, d_xn, kRows, stream), "emb");
    check_cuda(cc::embedding_rows(img_w, d_img_ids, d_xn + std::size_t{2U} * kHidden, kImgRows, stream), "splice img");
    check_cuda(mla::enqueue_broadcast_4stream(d_xn, d_x0, kRows, kHidden, stream), "broadcast");

    std::vector<float> h_x0(std::size_t{kRows} * 4U * kHidden);
    check_cuda(cudaMemcpyAsync(h_x0.data(), d_x0, h_x0.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "x0 D2H");
    check_cuda(cudaStreamSynchronize(stream), "splice sync");

    for (std::uint32_t r = 0U; r < kRows; ++r) {
        const bool is_img = (r >= 2U && r < 5U);
        for (std::uint32_t s = 0U; s < 4U; ++s) {
            for (std::uint32_t c = 0U; c < kHidden; ++c) {
                const float got = h_x0[(std::size_t{r} * 4U + s) * kHidden + c];
                const float want = is_img
                    ? bf16_to_f32(h_img[std::size_t{r - 2U} * kHidden + c])
                    : bf16_to_f32(h_vocab[std::size_t{h_tok_ids[r]} * kHidden + c]);
                CHECK(std::bit_cast<std::uint32_t>(got) == std::bit_cast<std::uint32_t>(want));
            }
        }
    }

    (void)cudaFree(d_vocab);
    (void)cudaFree(d_img);
    (void)cudaFree(d_toks);
    (void)cudaFree(d_img_ids);
    (void)cudaFree(d_xn);
    (void)cudaFree(d_x0);
}

void test_engram_dead_token_and_gate_off(cudaStream_t stream) {
    // 1. Verify Hy4 EngramRows + strix::engram::dead_token barrier on a synthetic tiny Config.
    const hy4::Config cfg = hy4::Config::tiny();
    const hy4::EngramRows erows(cfg);
    const std::uint32_t cols = erows.columns();
    CHECK(cols > 0U);

    // Sequence: [10, 11, dead(imgA), dead(imgA), 20, 21] vs [10, 11, dead(imgB), dead(imgB), 20, 21]
    // vs sequence starting fresh at [20, 21] (at pos 4, dead barrier must match sequence start!).
    const std::array<std::uint32_t, 6> seq_a{
        10U, 11U, ::strix::engram::dead_token(30U), ::strix::engram::dead_token(30U), 20U, 21U};
    const std::array<std::uint32_t, 6> seq_b{
        10U, 11U, ::strix::engram::dead_token(45U), ::strix::engram::dead_token(45U), 20U, 21U};
    const std::array<std::uint32_t, 6> seq_alive_a{10U, 11U, 30U, 30U, 20U, 21U};
    const std::array<std::uint32_t, 2> seq_fresh{20U, 21U};

    std::vector<std::uint64_t> r_a(cols), r_b(cols), r_alive(cols), r_fresh(cols);
    // Position 4 (immediately after dead span): A == B == fresh[0], and != alive_a!
    erows.at_local(seq_a, 4U, 0U, r_a);
    erows.at_local(seq_b, 4U, 0U, r_b);
    erows.at_local(seq_alive_a, 4U, 0U, r_alive);
    erows.at_local(seq_fresh, 0U, 0U, r_fresh);
    CHECK(r_a == r_b);
    CHECK(r_a == r_fresh);
    CHECK(r_a != r_alive);

    // Position 5 (two tokens after dead span): 2-gram sees (21, 20), 3-gram blocked at dead pos 3 -> matches fresh[1]!
    erows.at_local(seq_a, 5U, 0U, r_a);
    erows.at_local(seq_b, 5U, 0U, r_b);
    erows.at_local(seq_fresh, 1U, 0U, r_fresh);
    CHECK(r_a == r_b);
    CHECK(r_a == r_fresh);

    // 2. Verify CUDA enqueue_inject_normalized_bf16 respects gate_off[r] == 1 at 0-ULP!
    constexpr std::uint32_t kRows = 4U;
    constexpr std::uint32_t kHidden = 256U;
    std::vector<float> h_x0(std::size_t{kRows} * 4U * kHidden);
    std::vector<float> h_kv(std::size_t{kRows} * 5U * kHidden);
    std::vector<float> h_gate_w(4U * kHidden, 0.5F);
    std::vector<float> h_hc_scale(4U * kHidden, 0.25F);
    std::vector<float> h_pre_gamma(kHidden, 1.0F);
    const std::array<std::uint8_t, kRows> h_gate_off{0U, 1U, 1U, 0U};

    for (std::size_t i = 0U; i < h_x0.size(); ++i) {
        h_x0[i] = bf16_to_f32(f32_to_bf16(0.25F + 0.015625F * static_cast<float>(i % 23U)));
    }
    for (std::size_t i = 0U; i < h_kv.size(); ++i) {
        h_kv[i] = bf16_to_f32(f32_to_bf16(0.5F - 0.03125F * static_cast<float>(i % 17U)));
    }

    float *d_x0 = nullptr, *d_kv = nullptr, *d_gw = nullptr, *d_hc = nullptr, *d_pg = nullptr;
    std::uint8_t* d_go = nullptr;
    check_cuda(cudaMalloc(&d_x0, h_x0.size() * sizeof(float)), "d_x0");
    check_cuda(cudaMalloc(&d_kv, h_kv.size() * sizeof(float)), "d_kv");
    check_cuda(cudaMalloc(&d_gw, h_gate_w.size() * sizeof(float)), "d_gw");
    check_cuda(cudaMalloc(&d_hc, h_hc_scale.size() * sizeof(float)), "d_hc");
    check_cuda(cudaMalloc(&d_pg, h_pre_gamma.size() * sizeof(float)), "d_pg");
    check_cuda(cudaMalloc(&d_go, kRows), "d_go");

    check_cuda(cudaMemcpyAsync(d_x0, h_x0.data(), h_x0.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "x0 H2D");
    check_cuda(cudaMemcpyAsync(d_kv, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "kv H2D");
    check_cuda(cudaMemcpyAsync(d_gw, h_gate_w.data(), h_gate_w.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "gw H2D");
    check_cuda(cudaMemcpyAsync(d_hc, h_hc_scale.data(), h_hc_scale.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "hc H2D");
    check_cuda(cudaMemcpyAsync(d_pg, h_pre_gamma.data(), h_pre_gamma.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "pg H2D");
    check_cuda(cudaMemcpyAsync(d_go, h_gate_off.data(), kRows, cudaMemcpyHostToDevice, stream), "go H2D");

    check_cuda(eng::enqueue_inject_normalized_bf16(d_x0, d_kv, d_gw, d_hc, d_pg, d_go, kRows, kHidden, 1e-5F, stream),
               "engram inject");

    std::vector<float> h_out(h_x0.size());
    check_cuda(cudaMemcpyAsync(h_out.data(), d_x0, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "x0 D2H");
    check_cuda(cudaStreamSynchronize(stream), "engram sync");

    const std::size_t row_elems = 4U * kHidden;
    for (std::uint32_t r = 0U; r < kRows; ++r) {
        bool any_diff = false;
        for (std::size_t i = 0U; i < row_elems; ++i) {
            const std::size_t idx = std::size_t{r} * row_elems + i;
            if (std::bit_cast<std::uint32_t>(h_out[idx]) != std::bit_cast<std::uint32_t>(h_x0[idx])) {
                any_diff = true;
            }
        }
        if (h_gate_off[r] != 0U) {
            CHECK(!any_diff);  // Image / pad rows MUST be 0-ULP unchanged!
        } else {
            CHECK(any_diff);   // Active text rows MUST receive Engram injection!
        }
    }

    (void)cudaFree(d_x0);
    (void)cudaFree(d_kv);
    (void)cudaFree(d_gw);
    (void)cudaFree(d_hc);
    (void)cudaFree(d_pg);
    (void)cudaFree(d_go);
}

// ---- 2. Live Hy4CudaForward GPU smoke test (optional --model <path>) ------------------------------------------------

void test_live_hy4_cuda_forward(const std::filesystem::path& model_path, std::uint32_t depth) {
    std::printf("[live] Loading Hy4CudaForward from %s (depth=%u, slots=2, engram=ON)...\n",
                model_path.string().c_str(), depth);
    hy4c::ForwardOptions opts{};
    opts.loader.checkpoint_path = model_path;
    opts.loader.load_dfly = false;
    opts.loader.depth = depth;
    opts.context = 256U;
    opts.max_chunk_rows = 32U;
    opts.slots = 2U;
    opts.enable_engram = true;
    opts.enable_cuda_graphs = true;
    opts.q8_prefill_mma1 = false;  // Exact FP32 Q8 GEMV so step vs prefill vs forward_rows are 0-ULP comparable!

    hy4c::Hy4CudaForward fwd(opts);
    const auto& cfg = fwd.config();
    const auto axis = hy4_mrope_axis();

    // (a) Text-only 0-ULP parity: unbound vs empty-plan vs post-clear vs post-reset_slot.
    const std::vector<std::uint32_t> text_prompt{1U, 100U, 200U, 300U, 400U, 500U, 600U, 700U};
    CHECK(!fwd.has_slot_image(0U));
    CHECK(!fwd.has_slot_image(1U));

    fwd.reset();
    const std::uint32_t g_base = fwd.prefill(text_prompt, 0U, true);
    const std::vector<float> logits_base_pf = fwd.last_logits();
    const std::vector<float> logits_base_d0 = fwd.step(g_base);
    CHECK(all_finite(logits_base_pf));
    CHECK(all_finite(logits_base_d0));

    // Empty plan leaves slot unbound and 0-ULP identical.
    vis::ImagePromptPlan empty_plan;
    fwd.bind_slot_image(0U, empty_plan, axis);
    CHECK(!fwd.has_slot_image(0U));
    fwd.reset();
    const std::uint32_t g_empty = fwd.prefill(text_prompt, 0U, true);
    CHECK(g_empty == g_base);
    CHECK(vec_bit_equal(fwd.last_logits(), logits_base_pf));
    CHECK(vec_bit_equal(fwd.step(g_empty), logits_base_d0));

    // Bind a non-empty plan, then clear_slot_image(0) -> text-only stays 0-ULP identical.
    const auto plan_a = make_synthetic_plan(cfg.hidden, 120025U, opts.context, 10U, 2U, 0.25F, true);
    fwd.bind_slot_image(0U, plan_a, axis);
    CHECK(fwd.has_slot_image(0U));
    fwd.clear_slot_image(0U);
    CHECK(!fwd.has_slot_image(0U));
    fwd.reset();
    const std::uint32_t g_cleared = fwd.prefill(text_prompt, 0U, true);
    CHECK(g_cleared == g_base);
    CHECK(vec_bit_equal(fwd.last_logits(), logits_base_pf));
    CHECK(vec_bit_equal(fwd.step(g_cleared), logits_base_d0));

    // reset_slot(0) also clears bound slot image.
    fwd.bind_slot_image(0U, plan_a, axis);
    CHECK(fwd.has_slot_image(0U));
    fwd.reset_slot(0U);
    CHECK(!fwd.has_slot_image(0U));

    // Validation error checks.
    {
        bool threw = false;
        try { fwd.bind_slot_image(99U, plan_a, axis); } catch (const std::out_of_range&) { threw = true; }
        CHECK(threw);

        auto bad_width = plan_a;
        bad_width.width = cfg.hidden + 1U;
        threw = false;
        try { fwd.bind_slot_image(0U, bad_width, axis); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);

        auto bad_axis = axis;
        bad_axis[0] = 3U;
        threw = false;
        try { fwd.bind_slot_image(0U, plan_a, bad_axis); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);

        // Mismatched token at image position must throw during prefill.
        fwd.bind_slot_image(0U, plan_a, axis);
        auto bad_tokens = plan_a.tokens;
        bad_tokens[3] = 42U;
        threw = false;
        try { (void)fwd.prefill(bad_tokens, 0U, true); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
        fwd.reset_slot(0U);
    }

    // (b) Synthetic SlotImage splice + M-RoPE + Engram kDeadBit/gate_off barrier verification!
    // Plan A uses image token 120025; Plan B has IDENTICAL BF16 image rows, IDENTICAL M-RoPE positions,
    // and IDENTICAL text tokens, differing ONLY in image token ID (120025 -> 120022).
    // Because splice overwrites embeddings, gate_off masks image rows, and kDeadBit blocks n-grams across the
    // image span, Plan A and Plan B MUST produce 100% 0-ULP bit-identical logits in prefill, chunked prefill
    // (lookahead across image span), step-by-step decode, forward_rows, and multi-slot forward_cohort!
    const auto plan_b = make_synthetic_plan(cfg.hidden, 120022U, opts.context, 10U, 2U, 0.25F, true);
    const auto plan_diff_emb = make_synthetic_plan(cfg.hidden, 120025U, opts.context, 10U, 2U, -0.75F, true);
    const auto plan_1d_rope = make_synthetic_plan(cfg.hidden, 120025U, opts.context, 10U, 2U, 0.25F, false);

    // 1. Unbound text-only run on plan_a.tokens vs bound SlotImage run -> must differ!
    fwd.reset_slot(0U);
    (void)fwd.prefill(plan_a.tokens, 0U, true);
    const std::vector<float> logits_unbound = fwd.last_logits();

    // 2. Single-chunk prefill with Plan A + 2 decode steps (crossing override_until = 8 -> whole graphs!).
    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_a, axis);
    const std::uint32_t tok_a0 = fwd.prefill(plan_a.tokens, 0U, true);
    const std::vector<float> logits_a_pf = fwd.last_logits();
    const std::vector<float> logits_a_dec0 = fwd.step(tok_a0);
    const std::vector<float> logits_a_dec1 = fwd.step(42U);
    CHECK(all_finite(logits_a_pf));
    CHECK(all_finite(logits_a_dec0));
    CHECK(all_finite(logits_a_dec1));
    CHECK(max_abs_diff(logits_unbound, logits_a_pf) > 1e-2F);

    // 3. Single-chunk prefill with Plan B (different image token ID, identical spliced rows) -> 0-ULP identical!
    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_b, axis);
    const std::uint32_t tok_b0 = fwd.prefill(plan_b.tokens, 0U, true);
    const std::vector<float> logits_b_pf = fwd.last_logits();
    const std::vector<float> logits_b_dec0 = fwd.step(tok_b0);
    const std::vector<float> logits_b_dec1 = fwd.step(42U);
    CHECK(tok_a0 == tok_b0);
    CHECK(vec_bit_equal(logits_a_pf, logits_b_pf));
    CHECK(vec_bit_equal(logits_a_dec0, logits_b_dec0));
    CHECK(vec_bit_equal(logits_a_dec1, logits_b_dec1));

    // 4. Multi-chunk prefill (chunk_rows=3 -> chunks [0..2], [3..5], [6..8], [9], straddling image span + lookahead!).
    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_a, axis);
    const std::uint32_t tok_a_chunk = fwd.prefill(plan_a.tokens, 3U, true);
    const std::vector<float> logits_a_chunk = fwd.last_logits();
    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_b, axis);
    const std::uint32_t tok_b_chunk = fwd.prefill(plan_b.tokens, 3U, true);
    const std::vector<float> logits_b_chunk = fwd.last_logits();
    // Check text-only R=10 vs R=3 baseline diff (enqueue_moe_prefill R>8 vs enqueue_moe_union R<=8).
    const std::vector<std::uint32_t> text_prompt10{1U, 100U, 200U, 300U, 400U, 500U, 600U, 700U, 800U, 900U};
    fwd.reset_slot(0U);
    (void)fwd.prefill(text_prompt10, 0U, true);
    const std::vector<float> text10_r10 = fwd.last_logits();
    fwd.reset_slot(0U);
    (void)fwd.prefill(text_prompt10, 3U, true);
    const std::vector<float> text10_r3 = fwd.last_logits();
    const float text_r10_vs_r3 = max_abs_diff(text10_r10, text10_r3);

    CHECK(tok_a_chunk == tok_b_chunk);
    CHECK(vec_bit_equal(logits_a_chunk, logits_b_chunk));
    CHECK(tok_a_chunk == tok_a0);
    const float pf_vs_chunk_diff = max_abs_diff(logits_a_pf, logits_a_chunk);
    const double pf_vs_chunk_cos = cosine_similarity(logits_a_pf, logits_a_chunk);
    const double text_r10_cos = cosine_similarity(text10_r10, text10_r3);
    std::printf("[live] R=10 vs R=3: vision max_abs=%.6g cos=%.8f, text-only max_abs=%.6g cos=%.8f (tok %u vs %u)\n",
                static_cast<double>(pf_vs_chunk_diff), pf_vs_chunk_cos,
                static_cast<double>(text_r10_vs_r3), text_r10_cos, tok_a0, tok_a_chunk);
    CHECK(pf_vs_chunk_cos > 0.9995);

    // 5. Step-by-step decode & forward_rows across image span + post-image text -> 0-ULP parity between Plan A & B,
    //    AND 0-ULP parity across all R <= 8 row-invariant paths (step R=1, chunked prefill R=3, forward_rows R=6+4)!
    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_a, axis);
    std::vector<float> logits_a_step;
    for (const std::uint32_t t : plan_a.tokens) {
        logits_a_step = fwd.step(t);
    }
    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_b, axis);
    std::vector<float> logits_b_step;
    for (const std::uint32_t t : plan_b.tokens) {
        logits_b_step = fwd.step(t);
    }
    CHECK(vec_bit_equal(logits_a_step, logits_b_step));
    CHECK(vec_bit_equal(logits_a_step, logits_a_chunk));

    // forward_rows(tokens[0..5]) covering image span, then forward_rows(tokens[6..9]) covering post-image text.
    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_a, axis);
    fwd.forward_rows(std::span<const std::uint32_t>(plan_a.tokens.data(), 6U), false);
    fwd.commit_rows(6U);
    fwd.forward_rows(std::span<const std::uint32_t>(plan_a.tokens.data() + 6U, 4U), true);
    const std::vector<float> vrows_a(
        fwd.rows_logits().begin() + static_cast<std::ptrdiff_t>(3U * cfg.vocab),
        fwd.rows_logits().end());
    fwd.commit_rows(4U);

    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_b, axis);
    fwd.forward_rows(std::span<const std::uint32_t>(plan_b.tokens.data(), 6U), false);
    fwd.commit_rows(6U);
    fwd.forward_rows(std::span<const std::uint32_t>(plan_b.tokens.data() + 6U, 4U), true);
    const std::vector<float> vrows_b(
        fwd.rows_logits().begin() + static_cast<std::ptrdiff_t>(3U * cfg.vocab),
        fwd.rows_logits().end());
    fwd.commit_rows(4U);
    CHECK(vec_bit_equal(vrows_a, vrows_b));
    CHECK(vec_bit_equal(vrows_a, logits_a_step));

    // 6. Changing spliced BF16 image embeddings MUST change output logits.
    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_diff_emb, axis);
    (void)fwd.prefill(plan_diff_emb.tokens, 0U, true);
    CHECK(max_abs_diff(logits_a_pf, fwd.last_logits()) > 1e-2F);

    // 7. Changing M-RoPE 2D spatial positions vs 1D sequential positions MUST change output logits.
    fwd.reset_slot(0U);
    fwd.bind_slot_image(0U, plan_1d_rope, axis);
    (void)fwd.prefill(plan_1d_rope.tokens, 0U, true);
    const float mrope_diff = max_abs_diff(logits_a_pf, fwd.last_logits());
    CHECK(mrope_diff > 1e-4F);

    // 8. Multi-slot forward_cohort: slot 0 multimodal (inside override_until) + slot 1 text-only.
    //    Slot 1 must match standalone text-only at 0-ULP; slot 0 must match standalone step at 0-ULP!
    fwd.reset_slot(0U);
    fwd.reset_slot(1U);
    fwd.bind_slot_image(0U, plan_a, axis);
    // Run positions 0..7 in cohort (covering image span 2..5 and post-image text 6..7!).
    const std::array<std::uint32_t, 2> coh_slots{0U, 1U};
    std::vector<float> coh_slot0_last, coh_slot1_last;
    for (std::uint32_t p = 0U; p < 8U; ++p) {
        const std::array<std::uint32_t, 2> coh_toks{plan_a.tokens[p], text_prompt[p]};
        const bool fetch = (p == 7U);
        (void)fwd.forward_cohort(coh_slots, coh_toks, fetch);
        if (fetch) {
            const auto& fl = fwd.last_logits();
            coh_slot0_last.assign(fl.begin(), fl.begin() + static_cast<std::ptrdiff_t>(cfg.vocab));
            coh_slot1_last.assign(fl.begin() + static_cast<std::ptrdiff_t>(cfg.vocab), fl.end());
        }
    }
    CHECK(vec_bit_equal(coh_slot1_last, logits_base_pf));
    // Compare cohort slot 0 at pos 7 against Plan B in cohort slot 0 at pos 7 -> 0-ULP!
    fwd.reset_slot(0U);
    fwd.reset_slot(1U);
    fwd.bind_slot_image(0U, plan_b, axis);
    std::vector<float> coh_slot0_b_last;
    for (std::uint32_t p = 0U; p < 8U; ++p) {
        const std::array<std::uint32_t, 2> coh_toks{plan_b.tokens[p], text_prompt[p]};
        const bool fetch = (p == 7U);
        (void)fwd.forward_cohort(coh_slots, coh_toks, fetch);
        if (fetch) {
            const auto& fl = fwd.last_logits();
            coh_slot0_b_last.assign(fl.begin(), fl.begin() + static_cast<std::ptrdiff_t>(cfg.vocab));
        }
    }
    CHECK(vec_bit_equal(coh_slot0_last, coh_slot0_b_last));

    std::printf("[live] PASS: text-only 0-ULP parity, SlotImage splice, M-RoPE (delta=%.5f), "
                "kDeadBit+gate_off 0-ULP invariance across prefill/chunked/step/forward_rows/cohort!\n",
                static_cast<double>(mrope_diff));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path model_path;
        std::uint32_t depth = 4U;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--model" && i + 1 < argc) {
                model_path = argv[++i];
            } else if (arg == "--depth" && i + 1 < argc) {
                depth = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            }
        }

        cudaStream_t stream = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
        test_mrope_and_cuda_rope_kernel(stream);
        test_embedding_splice_and_broadcast(stream);
        test_engram_dead_token_and_gate_off(stream);
        check_cuda(cudaStreamDestroy(stream), "stream destroy");
        std::printf("[unit] PASS: M-RoPE CUDA RoPE, BF16 splice+4stream broadcast, Engram kDeadBit+gate_off!\n");

        if (!model_path.empty()) {
            test_live_hy4_cuda_forward(model_path, depth);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 2;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED with %d check failure(s)\n", g_failures);
        return 1;
    }
    return 0;
}
