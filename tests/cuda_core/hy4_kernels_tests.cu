// Focused CUDA (sm_120a) parity & RTX PRO 6000 benchmark suite for Hy4.1-flash-INT4 core kernels:
//   1. Native 68 B/group symmetric int4_g128 MoE (decode R=1, verify union R=2..8, grouped prefill R=16..128)
//      vs FP32 host reference (project_routed_experts(..., exact_dequant)), including sub-FP16 BF16 scales (1.4e-8).
//   2. PR-B bit-exact A8 g32 int4_g128 (quantize_a8_g32, __dp4a decode, IMMA m16n8k32 prefill) -> 0 ULP vs CPU oracle.
//   3. Fused HC mix_partial + mix_final + collapse + RMSNorm + expand (Hy4 iHC + Sinkhorn mHC) -> 0 ULP vs host oracle.
//   4. Engram row_prep (bf16 192 B/row, i8_bf16_per_row 98 B/row, e4m3 96 B/row) -> 0 ULP vs row_prep_reference().
//   5. DFly2 block_chain BF16 fusion, logit-correction combine, concat_scaled -> 0 ULP vs host reference.
//   6. Real RTX PRO 6000 Blackwell (sm_120a) latency & effective GB/s benchmark at full Hy4.1 dims
//      (L=1536, I=1536, E=512, K=16, hidden=3072, Engram 16x96).

#include "cuda/core/block_chain.cuh"
#include "cuda/core/dense/q8_a8_packed.cuh"
#include "cuda/core/dense/row_dot.cuh"
#include "cuda/core/engram_row_prep.cuh"
#include "cuda/core/hc_collapse_rms.cuh"
#include "cuda/core/int4_g128.cuh"
#include "cuda/core/mla_ops.cuh"
#include "moe_core/grouped_int4_g128.hpp"
#include "ops/norm/reference.hpp"
#include "strix/attn/group_indexer.hpp"
#include "strix/cuda_core/dense.hpp"
#include "strix/engram/row_prep.hpp"
#include "strix/hc/hc_ref.hpp"
#include "strix/hy4/presets.hpp"
#include "strix/moe/combine.hpp"
#include "strix/moe_q4k_a8_contract.hpp"
#include "strix/numeric/declared.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace g128 = strix::weight::int4_g128;
namespace moe_g128 = strix::moe_core::int4_g128;
namespace cuda_g128 = strix::cuda::core::int4_g128;
namespace cuda_hc = strix::cuda::core::hc;
namespace cuda_engram = strix::cuda::core::engram;
namespace cuda_bc = strix::cuda::core::block_chain;
namespace cuda_mla = strix::cuda::core::mla_ops;
namespace cuda_q8a8 = strix::cuda::core::dense;
namespace cc = strix::cuda_core;
namespace a8 = strix::moe_q4k_a8;
namespace eu = strix::moe::expert_union;

int g_failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

void expect(bool ok, const std::string& msg) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << "\n";
    }
}

struct DevBuf {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    explicit DevBuf(std::size_t n) : bytes(n == 0 ? 16 : n) {
        ck(cudaMalloc(&ptr, bytes), "cudaMalloc");
        ck(cudaMemset(ptr, 0, bytes), "cudaMemset");
    }
    ~DevBuf() {
        if (ptr) (void)cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <class T>
    T* as() const noexcept { return static_cast<T*>(ptr); }
    void upload(const void* src, std::size_t n) const {
        ck(cudaMemcpy(ptr, src, n, cudaMemcpyHostToDevice), "H2D");
    }
    template <class T>
    std::vector<T> download(std::size_t count) const {
        std::vector<T> out(count);
        ck(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return out;
    }
};

struct ParityStats {
    double cosine = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    std::size_t bit_diffs = 0;
};

ParityStats compare_f32(std::span<const float> ref, std::span<const float> got) {
    ParityStats st{};
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const float a = ref[i], b = got[i];
        if (std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b)) ++st.bit_diffs;
        const double da = static_cast<double>(a), db = static_cast<double>(b);
        dot += da * db;
        na += da * da;
        nb += db * db;
        const double diff = std::abs(da - db);
        if (diff > st.max_abs) st.max_abs = diff;
        const double denom = std::max(1e-6, std::abs(da));
        if (diff / denom > st.max_rel) st.max_rel = diff / denom;
    }
    if (na == 0.0 && nb == 0.0) st.cosine = 1.0;
    else if (na == 0.0 || nb == 0.0) st.cosine = 0.0;
    else st.cosine = dot / (std::sqrt(na) * std::sqrt(nb));
    return st;
}

// Generates native 68 B/group symmetric INT4 g128 matrix [rows, cols].
// Injects sub-FP16 BF16 normal scales (~1.4e-8), negative scales, and zero scales when requested.
std::vector<std::uint8_t> make_g128_blocks(std::size_t rows, std::size_t cols, std::mt19937& rng,
                                           bool inject_edge_scales = true) {
    const std::size_t groups = cols / g128::kGroupSize;
    const std::size_t stride = g128::row_block_bytes(cols);
    std::vector<std::uint8_t> out(rows * stride);
    std::uniform_int_distribution<std::uint32_t> u32_dist(0U, 0xFFFFFFFFU);
    std::uniform_real_distribution<float> scale_dist(0.003F, 0.025F);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t g = 0; g < groups; ++g) {
            std::uint8_t* blk = out.data() + r * stride + g * g128::kRowBlockBytes;
            float s = strix::weight::scalar_float::bf16_round(scale_dist(rng));
            if (inject_edge_scales) {
                const std::size_t tag = (r * 7U + g * 13U) % 29U;
                if (tag == 0U) s = strix::weight::scalar_float::bf16_round(1.4e-8F);    // sub-FP16 BF16 normal
                else if (tag == 1U) s = -strix::weight::scalar_float::bf16_round(2.9e-8F);
                else if (tag == 2U) s = 0.0F;
                else if (tag == 3U) s = -s;
            }
            g128::write_u32_le(blk, strix::weight::scalar_float::f2u(s));
            for (std::size_t w = 0; w < g128::kWordsPerGroup; ++w) {
                g128::write_u32_le(blk + 4U + w * 4U, u32_dist(rng));
            }
        }
    }
    return out;
}

moe_g128::ExpertBank make_expert_bank(std::size_t E, std::size_t L, std::size_t I, std::mt19937& rng,
                                      bool inject_edge_scales = true) {
    moe_g128::ExpertBank bank;
    bank.experts = E;
    bank.latent = L;
    bank.intermediate = I;
    bank.gate_up.rows = E * 2U * I;
    bank.gate_up.cols = L;
    bank.gate_up.row_stride = g128::row_block_bytes(L);
    bank.gate_up.blocks = make_g128_blocks(bank.gate_up.rows, L, rng, inject_edge_scales);

    bank.down.rows = E * L;
    bank.down.cols = I;
    bank.down.row_stride = g128::row_block_bytes(I);
    bank.down.blocks = make_g128_blocks(bank.down.rows, I, rng, inject_edge_scales);
    return bank;
}

// ============================================================================================================
// Test 1: Sub-FP16 scale fidelity & native int4_g128 MoE parity across R=1, 4, 8, 32 at Hy4.1 dims (L=1536)
// ============================================================================================================

void test_int4_g128_moe_parity(std::mt19937& rng) {
    // Verify sub-FP16 BF16 normal scale cannot convert losslessly to Q4_0 FP16, confirming native 68 B/group necessity.
    {
        const float tiny_bf16 = strix::weight::scalar_float::bf16_round(1.4e-8F);
        std::uint16_t f16_bits = 0U;
        expect(!g128::scale_fits_f16_exact(tiny_bf16, f16_bits),
               "sub-FP16 BF16 scale 1.4e-8 must NOT fit IEEE FP16 losslessly");
    }

    // 1A: Extreme sub-FP16-only scale stress test (every single group has sub-FP16 BF16 scale ~1.4e-8..4e-7).
    {
        constexpr std::uint32_t L = 256, I = 256, E = 4, K = 2, R = 1;
        moe_g128::ExpertBank bank;
        bank.experts = E; bank.latent = L; bank.intermediate = I;
        bank.gate_up.rows = E * 2U * I; bank.gate_up.cols = L; bank.gate_up.row_stride = g128::row_block_bytes(L);
        bank.gate_up.blocks.resize(bank.gate_up.rows * bank.gate_up.row_stride);
        bank.down.rows = E * L; bank.down.cols = I; bank.down.row_stride = g128::row_block_bytes(I);
        bank.down.blocks.resize(bank.down.rows * bank.down.row_stride);
        std::uniform_int_distribution<std::uint32_t> u32d(0U, 0xFFFFFFFFU);
        auto fill_tiny = [&](std::vector<std::uint8_t>& buf, std::size_t rows, std::size_t cols) {
            const std::size_t groups = cols / g128::kGroupSize;
            const std::size_t stride = g128::row_block_bytes(cols);
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t g = 0; g < groups; ++g) {
                    std::uint8_t* blk = buf.data() + r * stride + g * g128::kRowBlockBytes;
                    float s = strix::weight::scalar_float::bf16_round(((r + g) & 1U) ? 1.4e-8F : -3.7e-8F);
                    g128::write_u32_le(blk, strix::weight::scalar_float::f2u(s));
                    for (std::size_t w = 0; w < g128::kWordsPerGroup; ++w)
                        g128::write_u32_le(blk + 4U + w * 4U, u32d(rng));
                }
        };
        fill_tiny(bank.gate_up.blocks, bank.gate_up.rows, L);
        fill_tiny(bank.down.blocks, bank.down.rows, I);

        std::vector<float> x(L), rw = {0.65F, 0.35F}, ref_out(L);
        std::normal_distribution<float> nd(0.0F, 100.0F);
        for (float& v : x) v = nd(rng);
        std::vector<std::uint32_t> routes = {1U, 3U};
        auto st = moe_g128::project_routed_experts(bank, x, routes, rw, R, K, 10.0F, ref_out,
                                                   moe_g128::DotMode::exact_dequant);
        expect(static_cast<bool>(st), "host sub-FP16 reference succeeded");

        DevBuf d_x(L * 4ULL), d_gu(bank.gate_up.blocks.size()), d_dn(bank.down.blocks.size()),
            d_routes(K * 4ULL), d_rw(K * 4ULL), d_act(K * I * 4ULL), d_raw(K * L * 4ULL),
            d_comb(L * 4ULL), d_status(4ULL);
        d_x.upload(x.data(), d_x.bytes);
        d_gu.upload(bank.gate_up.blocks.data(), d_gu.bytes);
        d_dn.upload(bank.down.blocks.data(), d_dn.bytes);
        d_routes.upload(routes.data(), d_routes.bytes);
        d_rw.upload(rw.data(), d_rw.bytes);

        cuda_g128::MoeBindings b{};
        b.input = d_x.as<float>();
        b.gate = d_gu.as<std::uint8_t>();
        b.down = d_dn.as<std::uint8_t>();
        b.routes = d_routes.as<std::uint32_t>();
        b.route_weights = d_rw.as<float>();
        b.act_scratch = d_act.as<float>();
        b.rawdots = d_raw.as<float>();
        b.combined = d_comb.as<float>();
        b.status = d_status.as<std::uint32_t>();
        b.fused_gate_up = true;
        b.swiglu_limit = 10.0F;
        b.combine_mode = cuda_g128::CombineMode::plain_f32;

        ck(cuda_g128::enqueue_moe_decode_r1({L, I, E, K, R}, b), "sub-FP16 decode");
        ck(cudaDeviceSynchronize(), "sub-FP16 sync");
        const auto got = d_comb.download<float>(L);
        const auto ps = compare_f32(ref_out, got);
        expect(ps.cosine > 0.999999 && ps.max_abs < 1e-12,
               "sub-FP16 scale stress parity failed (cos=" + std::to_string(ps.cosine) + ")");
        std::cout << "[PASS] int4_g128 sub-FP16 scale stress (1.4e-8/-3.7e-8): cosine="
                  << std::setprecision(9) << ps.cosine << " max_abs=" << std::scientific << ps.max_abs << "\n"
                  << std::fixed;
    }

    // 1B: Hy4.1 geometry L=1536, I=1536, K=16 across R=1 (decode), R=4 & R=8 (verify union), R=32 (grouped prefill).
    // Uses E=32 experts in the parity bank so both host reference and GPU verify all 16 active experts + heavy overlap
    // (exercise BOTH count <= 8 half-warp path AND count in [9..32] TF32 Tensor Core path!).
    constexpr std::uint32_t L = 1536, I = 1536, E = 32, K = 16;
    const auto bank = make_expert_bank(E, L, I, rng, true);
    DevBuf d_gu(bank.gate_up.blocks.size()), d_dn(bank.down.blocks.size());
    d_gu.upload(bank.gate_up.blocks.data(), d_gu.bytes);
    d_dn.upload(bank.down.blocks.data(), d_dn.bytes);

    // Split each native group into the uint4 payload plane and its FP32 scale.
    struct SplitBank {
        DevBuf codes, scales;
        explicit SplitBank(const DevBuf& native)
            : codes(native.bytes / g128::kRowBlockBytes * g128::kCodeBytesPerGroup),
              scales(native.bytes / g128::kRowBlockBytes * sizeof(float)) {
            const auto groups = native.bytes / g128::kRowBlockBytes;
            ck(cudaMemcpy2D(codes.ptr, g128::kCodeBytesPerGroup, native.as<std::uint8_t>() + sizeof(float),
                            g128::kRowBlockBytes, g128::kCodeBytesPerGroup, groups, cudaMemcpyDeviceToDevice),
               "split codes");
            ck(cudaMemcpy2D(scales.ptr, sizeof(float), native.ptr, g128::kRowBlockBytes, sizeof(float),
                            groups, cudaMemcpyDeviceToDevice), "split scales");
        }
    };

    // Also test separate gate / up buffers once on R=1 to verify both layouts.
    const std::size_t gu_stride = g128::row_block_bytes(L);
    std::vector<std::uint8_t> sep_gate(std::size_t{E} * I * gu_stride);
    std::vector<std::uint8_t> sep_up(std::size_t{E} * I * gu_stride);
    for (std::uint32_t e = 0; e < E; ++e) {
        std::memcpy(sep_gate.data() + std::size_t{e} * I * gu_stride, bank.gate_row(e, 0), std::size_t{I} * gu_stride);
        std::memcpy(sep_up.data() + std::size_t{e} * I * gu_stride, bank.up_row(e, 0), std::size_t{I} * gu_stride);
    }
    DevBuf d_sep_g(sep_gate.size()), d_sep_u(sep_up.size());
    d_sep_g.upload(sep_gate.data(), d_sep_g.bytes);
    d_sep_u.upload(sep_up.data(), d_sep_u.bytes);

    SplitBank gate(d_sep_g), up(d_sep_u), down(d_dn);
    const cuda_g128::MoeSplitScales scales{gate.scales.as<float>(), up.scales.as<float>(), down.scales.as<float>()};

    std::normal_distribution<float> nd(0.0F, 1.2F);
    std::uniform_real_distribution<float> wd(0.02F, 0.25F);

    auto run_r_case = [&](std::uint32_t R, bool skewed_routing, const char* label, bool bf16_input = false) {
        std::vector<float> x(std::size_t{R} * L);
        for (float& v : x) v = nd(rng);
        if (bf16_input) {
            for (float& v : x) v = strix::numeric::round_to_bf16(v);
        }
        std::vector<std::uint32_t> routes(std::size_t{R} * K);
        std::vector<float> weights(std::size_t{R} * K);
        for (std::uint32_t r = 0; r < R; ++r) {
            for (std::uint32_t k = 0; k < K; ++k) {
                if (skewed_routing) {
                    // Experts 0..15 hit by all R rows (forces count=R > 8 TF32 Tensor Core path at R=32).
                    routes[std::size_t{r} * K + k] = (k < 12U) ? k : (12U + ((r + k) % (E - 12U)));
                } else {
                    routes[std::size_t{r} * K + k] = (k * 3U + r * 2U) % E;
                }
                // Deduplicate within a row if wrap occurred.
                for (std::uint32_t p = 0; p < k; ++p) {
                    if (routes[std::size_t{r} * K + p] == routes[std::size_t{r} * K + k]) {
                        routes[std::size_t{r} * K + k] = (routes[std::size_t{r} * K + k] + 1U) % E;
                        p = static_cast<std::uint32_t>(-1);
                    }
                }
                weights[std::size_t{r} * K + k] = wd(rng);
            }
        }

        // Host FP32 exact_dequant reference (check first 4 rows for R=32 to keep test snappy, all rows for R<=8).
        const std::uint32_t ref_rows = (R <= 8U) ? R : 4U;
        std::vector<float> ref_out(std::size_t{ref_rows} * L);
        auto st = moe_g128::project_routed_experts(
            bank, std::span(x).first(std::size_t{ref_rows} * L),
            std::span(routes).first(std::size_t{ref_rows} * K),
            std::span(weights).first(std::size_t{ref_rows} * K),
            ref_rows, K, 10.0F, ref_out, moe_g128::DotMode::exact_dequant);
        expect(static_cast<bool>(st), std::string(label) + ": host ref ok");

        DevBuf d_x(x.size() * 4ULL), d_routes(routes.size() * 4ULL), d_rw(weights.size() * 4ULL),
            d_act(std::size_t{R} * K * I * 4ULL), d_raw(std::size_t{R} * K * L * 4ULL),
            d_comb(std::size_t{R} * L * 4ULL), d_status(4ULL);
        d_x.upload(x.data(), d_x.bytes);
        d_routes.upload(routes.data(), d_routes.bytes);
        d_rw.upload(weights.data(), d_rw.bytes);

        cuda_g128::MoeBindings b{};
        b.input = d_x.as<float>();
        b.input_bf16_exact = bf16_input;
        b.gate = d_gu.as<std::uint8_t>();
        b.down = d_dn.as<std::uint8_t>();
        b.routes = d_routes.as<std::uint32_t>();
        b.route_weights = d_rw.as<float>();
        b.act_scratch = d_act.as<float>();
        b.rawdots = d_raw.as<float>();
        b.combined = d_comb.as<float>();
        b.status = d_status.as<std::uint32_t>();
        b.fused_gate_up = true;
        b.swiglu_limit = 10.0F;
        b.combine_mode = cuda_g128::CombineMode::plain_f32;

        const auto check_split = [&](const std::vector<float>& reference, eu::Plan* plan) {
            auto split = b;
            split.fused_gate_up = false;
            split.gate = gate.codes.as<std::uint8_t>();
            split.up = up.codes.as<std::uint8_t>();
            split.down = down.codes.as<std::uint8_t>();
            DevBuf output(reference.size() * sizeof(float));
            split.combined = output.as<float>();
            const cuda_g128::MoeShape shape{L, I, E, K, R};
            ck(plan ? cuda_g128::enqueue_moe_union(shape, split, plan, scales)
                    : cuda_g128::enqueue_moe_decode_r1(shape, split, scales), "split MoE");
            const auto result = output.download<float>(reference.size());
            expect(compare_f32(reference, result).bit_diffs == 0U, std::string(label) + ": split MoE 0 ULP");
        };

        if (R == 1U) {
            ck(cuda_g128::enqueue_moe_decode_r1({L, I, E, K, 1U}, b), "decode R=1");
            ck(cudaDeviceSynchronize(), "decode R=1 sync");
            const auto got_fused = d_comb.download<float>(L);
            const auto ps = compare_f32(ref_out, got_fused);
            expect(ps.cosine > 0.999999, std::string(label) + ": cosine > 0.999999");

            // Also verify separate gate/up buffers match fused gate_up at 0 ULP!
            DevBuf d_comb_sep(L * 4ULL);
            b.fused_gate_up = false;
            b.gate = d_sep_g.as<std::uint8_t>();
            b.up = d_sep_u.as<std::uint8_t>();
            b.combined = d_comb_sep.as<float>();
            ck(cuda_g128::enqueue_moe_decode_r1({L, I, E, K, 1U}, b), "decode R=1 sep");
            ck(cudaDeviceSynchronize(), "decode R=1 sep sync");
            const auto got_sep = d_comb_sep.download<float>(L);
            check_split(got_sep, nullptr);
            const auto ps_sep = compare_f32(got_fused, got_sep);
            expect(ps_sep.bit_diffs == 0U, std::string(label) + ": separate vs fused gate_up 0 ULP");
            std::cout << "[PASS] " << label << ": cosine=" << std::setprecision(9) << ps.cosine
                      << " max_abs=" << std::scientific << ps.max_abs
                      << " (sep vs fused bit_diffs=" << ps_sep.bit_diffs << ")\n" << std::fixed;
        } else if (R <= 8U) {
            DevBuf d_plan(eu::plan_bytes);
            ck(cuda_g128::enqueue_moe_union({L, I, E, K, R}, b, d_plan.as<eu::Plan>()), "union");
            ck(cudaDeviceSynchronize(), "union sync");
            auto expected = eu::build(routes, R, K, E);
            std::sort(expected.begin(), expected.end(),
                      [](const eu::Entry& a, const eu::Entry& other) { return a.expert < other.expert; });
            const auto plan = d_plan.download<eu::Plan>(1U);
            expect(plan[0].header.count == expected.size() &&
                       std::memcmp(plan[0].entries, expected.data(), expected.size() * sizeof(eu::Entry)) == 0,
                   std::string(label) + ": sorted union preserves slot maps");
            const auto got_union = d_comb.download<float>(std::size_t{R} * L);
            check_split(got_union, d_plan.as<eu::Plan>());
            const auto ps = compare_f32(ref_out, got_union);
            expect(ps.cosine > 0.999999, std::string(label) + ": union cosine > 0.999999");

            // Compare union against R independent R=1 decode calls -> MUST BE 0 ULP!
            std::vector<float> got_r1_all(std::size_t{R} * L);
            DevBuf d_r1_act(K * I * 4ULL), d_r1_raw(K * L * 4ULL), d_r1_comb(L * 4ULL);
            for (std::uint32_t r = 0; r < R; ++r) {
                cuda_g128::MoeBindings br = b;
                br.input = d_x.as<float>() + std::size_t{r} * L;
                br.routes = d_routes.as<std::uint32_t>() + std::size_t{r} * K;
                br.route_weights = d_rw.as<float>() + std::size_t{r} * K;
                br.act_scratch = d_r1_act.as<float>();
                br.rawdots = d_r1_raw.as<float>();
                br.combined = d_r1_comb.as<float>();
                ck(cuda_g128::enqueue_moe_decode_r1({L, I, E, K, 1U}, br), "r1 loop");
                ck(cudaDeviceSynchronize(), "r1 loop sync");
                const auto row_out = d_r1_comb.download<float>(L);
                std::memcpy(got_r1_all.data() + std::size_t{r} * L, row_out.data(), L * sizeof(float));
            }
            const auto ps_r1 = compare_f32(got_r1_all, got_union);
            expect(ps_r1.bit_diffs == 0U, std::string(label) + ": union vs R x R=1 must be 0 ULP (got " +
                                              std::to_string(ps_r1.bit_diffs) + " diffs)");
            std::cout << "[PASS] " << label << ": cosine=" << std::setprecision(9) << ps.cosine
                      << " union_vs_RxR1_bit_diffs=" << ps_r1.bit_diffs << "\n" << std::fixed;
        } else {
            const std::size_t csr_bytes = cuda_g128::prefill_csr_workspace_bytes(R, K, E);
            DevBuf d_csr(csr_bytes);
            const auto csr = cuda_g128::bind_prefill_csr_plan(d_csr.ptr, R, K, E);
            ck(cuda_g128::enqueue_moe_prefill({L, I, E, K, R}, b, csr), "prefill");
            ck(cudaDeviceSynchronize(), "prefill sync");
            const auto got_pf = d_comb.download<float>(std::size_t{ref_rows} * L);
            const auto ps = compare_f32(ref_out, got_pf);
            expect(ps.cosine > 0.99999, std::string(label) + ": prefill cosine > 0.99999 (got " +
                                            std::to_string(ps.cosine) + ")");
            std::cout << "[PASS] " << label << ": cosine=" << std::setprecision(9) << ps.cosine
                      << " max_abs=" << std::scientific << ps.max_abs << "\n" << std::fixed;
        }

        const auto status_h = d_status.download<std::uint32_t>(1);
        expect(status_h[0] == 0U, std::string(label) + ": status == 0");
    };

    run_r_case(1U, false, "int4_g128 MoE decode R=1 (L=1536,I=1536,K=16)");
    run_r_case(4U, false, "int4_g128 MoE union  R=4 (L=1536,I=1536,K=16)");
    run_r_case(8U, false, "int4_g128 MoE union  R=8 (L=1536,I=1536,K=16)");
    run_r_case(8U, true, "int4_g128 MoE union R=8 BF16 input, shared experts", true);
    run_r_case(32U, false, "int4_g128 MoE prefill R=32 spread (L=1536,I=1536,K=16)");
    run_r_case(32U, true, "int4_g128 MoE prefill R=32 skewed-TF32 (L=1536,I=1536,K=16)");

    // Also test CombineMode::bf16_steps against host strix::moe::combine_ref at 0 ULP!
    {
        constexpr std::uint32_t R = 4, K_c = 16, W_c = 1536;
        std::vector<float> eo(std::size_t{R} * K_c * W_c), rw(std::size_t{R} * K_c),
            base(std::size_t{R} * W_c), ref_y(std::size_t{R} * W_c);
        for (float& v : eo) v = nd(rng);
        for (float& v : rw) v = wd(rng);
        for (float& v : base) v = nd(rng);
        strix::moe::combine_ref(strix::moe::CombineForm::bf16_steps, R, K_c, W_c, rw, eo, base, ref_y);

        DevBuf d_eo(eo.size() * 4ULL), d_rw(rw.size() * 4ULL), d_base(base.size() * 4ULL), d_y(ref_y.size() * 4ULL);
        d_eo.upload(eo.data(), d_eo.bytes);
        d_rw.upload(rw.data(), d_rw.bytes);
        d_base.upload(base.data(), d_base.bytes);
        ck(cuda_g128::enqueue_moe_combine(R, K_c, W_c, cuda_g128::CombineMode::bf16_steps,
                                          d_eo.as<float>(), d_rw.as<float>(), d_base.as<float>(), d_y.as<float>()),
           "combine bf16_steps");
        ck(cudaDeviceSynchronize(), "combine sync");
        const auto got_y = d_y.download<float>(ref_y.size());
        const auto ps = compare_f32(ref_y, got_y);
        expect(ps.bit_diffs == 0U, "combine bf16_steps must be 0 ULP vs combine_ref");
        std::cout << "[PASS] moe_combine bf16_steps (R=4,K=16,L=1536): bit_diffs=" << ps.bit_diffs << "\n";
    }
}

// ============================================================================================================
// Test 2: PR-B Bit-Exact A8 g32 int4_g128 (quantize + __dp4a + IMMA m16n8k32 prefill -> 0 ULP vs CPU oracle)
// ============================================================================================================

void test_prb_a8_int4_g128_parity(std::mt19937& rng) {
    constexpr std::uint32_t L = 1536, I = 1536, E = 16, K = 4, R = 32;
    const auto weights_h = make_g128_blocks(std::size_t{E} * I, L, rng, true);
    const std::size_t row_stride = g128::row_block_bytes(L);

    std::vector<float> x(std::size_t{R} * L);
    std::normal_distribution<float> nd(0.0F, 1.5F);
    for (float& v : x) v = nd(rng);

    std::vector<std::uint32_t> routes(std::size_t{R} * K);
    for (std::uint32_t r = 0; r < R; ++r)
        for (std::uint32_t k = 0; k < K; ++k) routes[std::size_t{r} * K + k] = (k * 3U + (r & 1U)) % E;

    // CPU reference quantization & row evaluation.
    std::vector<a8::QuantizedRow> q_rows(R);
    for (std::uint32_t r = 0; r < R; ++r) {
        q_rows[r] = a8::quantize_f32(std::span(x).subspan(std::size_t{r} * L, L));
    }

    DevBuf d_x(x.size() * 4ULL), d_w(weights_h.size()), d_routes(routes.size() * 4ULL),
        d_codes(std::size_t{R} * L), d_deltas(std::size_t{R} * (L / 32U) * 4ULL),
        d_sums(std::size_t{R} * (L / 32U) * 4ULL), d_status(4ULL),
        d_out_dp4a(std::size_t{R} * K * I * 4ULL), d_out_imma(std::size_t{R} * K * I * 4ULL);
    d_x.upload(x.data(), d_x.bytes);
    d_w.upload(weights_h.data(), d_w.bytes);
    d_routes.upload(routes.data(), d_routes.bytes);

    ck(cuda_g128::enqueue_quantize_a8_g32_f32(d_x.as<float>(), R, L, d_codes.as<std::int8_t>(),
                                              d_deltas.as<float>(), d_sums.as<std::int32_t>(),
                                              d_status.as<std::uint32_t>()),
       "quantize_a8_g32_f32");
    ck(cuda_g128::enqueue_a8_int4_g128_dp4a(d_w.as<std::uint8_t>(), d_codes.as<std::int8_t>(),
                                            d_deltas.as<float>(), d_sums.as<std::int32_t>(),
                                            d_routes.as<std::uint32_t>(), R, K, E, L, I,
                                            d_out_dp4a.as<float>(), d_status.as<std::uint32_t>()),
       "a8_int4_g128_dp4a");

    DevBuf d_csr(cuda_g128::prefill_csr_workspace_bytes(R, K, E));
    const auto csr = cuda_g128::bind_prefill_csr_plan(d_csr.ptr, R, K, E);
    ck(cuda_g128::enqueue_build_prefill_csr(d_routes.as<std::uint32_t>(), R, K, E, csr, d_status.as<std::uint32_t>()),
       "build_prefill_csr a8");
    ck(cuda_g128::enqueue_a8_int4_g128_imma_prefill(d_w.as<std::uint8_t>(), d_codes.as<std::int8_t>(),
                                                    d_deltas.as<float>(), d_sums.as<std::int32_t>(),
                                                    csr, E, L, I, K, d_out_imma.as<float>()),
       "a8_int4_g128_imma_prefill");
    ck(cudaDeviceSynchronize(), "a8 sync");

    // Check quantizer 0 ULP.
    const auto gpu_codes = d_codes.download<std::int8_t>(std::size_t{R} * L);
    const auto gpu_deltas = d_deltas.download<float>(std::size_t{R} * (L / 32U));
    const auto gpu_sums = d_sums.download<std::int32_t>(std::size_t{R} * (L / 32U));
    std::size_t q_diffs = 0;
    for (std::uint32_t r = 0; r < R; ++r) {
        for (std::uint32_t c = 0; c < L; ++c)
            if (gpu_codes[std::size_t{r} * L + c] != q_rows[r].codes[c]) ++q_diffs;
        for (std::uint32_t g = 0; g < L / 32U; ++g) {
            if (std::bit_cast<std::uint32_t>(gpu_deltas[std::size_t{r} * (L / 32U) + g]) !=
                std::bit_cast<std::uint32_t>(q_rows[r].deltas[g])) ++q_diffs;
            if (gpu_sums[std::size_t{r} * (L / 32U) + g] != q_rows[r].sums[g]) ++q_diffs;
        }
    }
    expect(q_diffs == 0U, "quantize_a8_g32_f32 must be 0 ULP vs CPU oracle");

    // Check dp4a and IMMA m16n8k32 outputs against CPU oracle evaluate_int4_g128_row -> 0 ULP!
    const auto gpu_dp4a = d_out_dp4a.download<float>(std::size_t{R} * K * I);
    const auto gpu_imma = d_out_imma.download<float>(std::size_t{R} * K * I);
    const auto imma_vs_dp4a = compare_f32(gpu_dp4a, gpu_imma);
    expect(imma_vs_dp4a.bit_diffs == 0U,
           "A8 IMMA m16n8k32 vs dp4a must be 0 ULP (got " + std::to_string(imma_vs_dp4a.bit_diffs) + " diffs)");

    std::size_t oracle_diffs = 0;
    for (std::uint32_t r : {0U, 1U, 15U, 31U}) {
        for (std::uint32_t k = 0; k < K; ++k) {
            const std::uint32_t e = routes[std::size_t{r} * K + k];
            for (std::uint32_t o = 0; o < 128U; ++o) {
                const auto* wp =
                    reinterpret_cast<const std::byte*>(weights_h.data() + (std::size_t{e} * I + o) * row_stride);
                const float ref = a8::evaluate_int4_g128_row({wp, row_stride}, q_rows[r]);
                const float got = gpu_imma[(std::size_t{r} * K + k) * I + o];
                if (std::bit_cast<std::uint32_t>(ref) != std::bit_cast<std::uint32_t>(got)) ++oracle_diffs;
            }
        }
    }
    expect(oracle_diffs == 0U,
           "A8 int4_g128 IMMA/dp4a vs CPU oracle evaluate_int4_g128_row must be 0 ULP (diffs=" +
               std::to_string(oracle_diffs) + ")");
    std::cout << "[PASS] PR-B A8 int4_g128 (L=1536,I=1536,R=32): quant_diffs=" << q_diffs
              << " imma_vs_dp4a_diffs=" << imma_vs_dp4a.bit_diffs
              << " oracle_bit_diffs=" << oracle_diffs << "\n";
}

// ============================================================================================================
// Test 3: Fused HC mix_partial + mix_final + collapse + RMSNorm + expand (0 ULP vs host oracle)
// ============================================================================================================

void test_fused_hc_parity(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0F, 1.1F);

    auto check_hc = [&](const strix::hc::Spec& spec, strix::ops::norm::OutputForm norm_form,
                        std::uint32_t R, const char* label) {
        const std::size_t flat = spec.flat();
        const std::uint32_t mix_rows = spec.mix_rows();
        const std::uint32_t sc_cnt = spec.scale_count();

        std::vector<float> stream(std::size_t{R} * flat);
        std::vector<float> fn_f32(spec.fn == strix::hc::FnType::f32 ? std::size_t{mix_rows} * flat : 0U);
        std::vector<std::uint16_t> fn_f16(spec.fn == strix::hc::FnType::f16 ? std::size_t{mix_rows} * flat : 0U);
        std::vector<float> base(mix_rows), scale(sc_cnt), gain(spec.hidden);
        for (float& v : stream) v = (spec.store == strix::hc::Store::bf16) ? strix::numeric::round_to_bf16(nd(rng)) : nd(rng);
        for (float& v : fn_f32) v = nd(rng) * 0.05F;
        for (std::uint16_t& h : fn_f16) {
            std::uint16_t bits = 0U;
            strix::weight::ieee_half::encode_finite(nd(rng) * 0.05F, bits);
            h = bits;
        }
        for (float& v : base) v = nd(rng) * 0.2F;
        for (float& v : scale) v = 0.25F + std::abs(nd(rng)) * 0.1F;
        for (float& v : gain) v = 0.8F + std::abs(nd(rng)) * 0.4F;
        const float rms_eps = 1e-5F;

        // Host reference: strix::hc::mixes + strix::hc::collapse + lane_strided_square_sum<256> + ops::norm::finish.
        std::vector<float> ref_mixes(std::size_t{R} * mix_rows);
        std::vector<float> ref_collapsed(std::size_t{R} * spec.hidden);
        std::vector<float> ref_out(std::size_t{R} * spec.hidden);
        strix::hc::SiteWeights sw;
        sw.fn_f32 = fn_f32;
        sw.fn_f16 = fn_f16;
        sw.base = base;
        sw.scale = scale;
        sw.epsilon_position = strix::hc::MixEpsilon::inside_sqrt;

        for (std::uint32_t r = 0; r < R; ++r) {
            const auto sr = std::span(stream).subspan(std::size_t{r} * flat, flat);
            const auto mx = strix::hc::mixes(spec, sr, sw);
            float* mp = ref_mixes.data() + std::size_t{r} * mix_rows;
            std::copy(mx.pre.begin(), mx.pre.end(), mp);
            if (!mx.post.empty()) std::copy(mx.post.begin(), mx.post.end(), mp + spec.streams);
            if (!mx.comb.empty()) std::copy(mx.comb.begin(), mx.comb.end(), mp + 2U * spec.streams);

            const auto col_span = std::span(ref_collapsed).subspan(std::size_t{r} * spec.hidden, spec.hidden);
            strix::hc::collapse(spec, sr, mx.pre, col_span);

            std::array<float, 256> scratch{};
            const float ss = strix::ops::norm::lane_strided_square_sum<strix::ops::norm::SquareForm::fma>(
                col_span.data(), spec.hidden, 256U, scratch.data());
            const float inv = 1.0F / strix::numeric::declared_sqrt(ss / static_cast<float>(spec.hidden) + rms_eps);
            float* out_r = ref_out.data() + std::size_t{r} * spec.hidden;
            for (std::uint32_t i = 0; i < spec.hidden; ++i) {
                if (norm_form == strix::ops::norm::OutputForm::bf16_double)
                    out_r[i] = strix::ops::norm::finish<strix::ops::norm::OutputForm::bf16_double>(
                        col_span[i] * inv, gain[i], true);
                else if (norm_form == strix::ops::norm::OutputForm::bf16_once)
                    out_r[i] = strix::ops::norm::finish<strix::ops::norm::OutputForm::bf16_once>(
                        col_span[i] * inv, gain[i], true);
                else
                    out_r[i] = strix::ops::norm::finish<strix::ops::norm::OutputForm::plain>(
                        col_span[i] * inv, gain[i], true);
            }
        }

        DevBuf d_stream(stream.size() * 4ULL),
            d_fn(spec.fn == strix::hc::FnType::f16 ? fn_f16.size() * 2ULL : fn_f32.size() * 4ULL),
            d_base(base.size() * 4ULL), d_scale(scale.size() * 4ULL), d_gain(gain.size() * 4ULL),
            d_part(cuda_hc::mix_partial_floats(spec, R) * 4ULL),
            d_mixes(ref_mixes.size() * 4ULL), d_col(ref_collapsed.size() * 4ULL), d_out(ref_out.size() * 4ULL);
        d_stream.upload(stream.data(), d_stream.bytes);
        if (spec.fn == strix::hc::FnType::f16) d_fn.upload(fn_f16.data(), d_fn.bytes);
        else d_fn.upload(fn_f32.data(), d_fn.bytes);
        d_base.upload(base.data(), d_base.bytes);
        d_scale.upload(scale.data(), d_scale.bytes);
        d_gain.upload(gain.data(), d_gain.bytes);

        cuda_hc::FusedHcRmsView v{};
        v.spec = spec;
        v.mix_epsilon = strix::hc::MixEpsilon::inside_sqrt;
        v.norm_form = norm_form;
        v.rows = R;
        v.stream = d_stream.as<float>();
        v.fn_f32 = spec.fn == strix::hc::FnType::f32 ? d_fn.as<float>() : nullptr;
        v.fn_f16 = spec.fn == strix::hc::FnType::f16 ? d_fn.as<std::uint16_t>() : nullptr;
        v.base = d_base.as<float>();
        v.scale = d_scale.as<float>();
        v.gain = d_gain.as<float>();
        v.rms_eps = rms_eps;
        v.partial = d_part.as<float>();
        v.mixes = d_mixes.as<float>();
        v.output = d_out.as<float>();
        v.collapsed_out = d_col.as<float>();

        ck(cuda_hc::enqueue_mix_collapse_rms(v), "enqueue_mix_collapse_rms");
        ck(cudaDeviceSynchronize(), "hc sync");

        const auto got_mixes = d_mixes.download<float>(ref_mixes.size());
        const auto got_col = d_col.download<float>(ref_collapsed.size());
        const auto got_out = d_out.download<float>(ref_out.size());
        const auto pm = compare_f32(ref_mixes, got_mixes);
        const auto pc = compare_f32(ref_collapsed, got_col);
        const auto po = compare_f32(ref_out, got_out);
        expect(pm.bit_diffs == 0U && pc.bit_diffs == 0U && po.bit_diffs == 0U,
               std::string(label) + ": 0 ULP failed (mix=" + std::to_string(pm.bit_diffs) +
                   " col=" + std::to_string(pc.bit_diffs) + " out=" + std::to_string(po.bit_diffs) + ")");

        // Also test HC expand for sublayer sites!
        std::size_t exp_diffs = 0;
        if (spec.site == strix::hc::Site::sublayer) {
            std::vector<float> sub(std::size_t{R} * spec.hidden), ref_exp(std::size_t{R} * flat);
            for (float& x : sub) x = nd(rng);
            for (std::uint32_t r = 0; r < R; ++r) {
                strix::hc::Mix mx;
                const float* mp = ref_mixes.data() + std::size_t{r} * mix_rows;
                mx.pre.assign(mp, mp + spec.streams);
                mx.post.assign(mp + spec.streams, mp + 2U * spec.streams);
                if (spec.comb_rows() != 0U) mx.comb.assign(mp + 2U * spec.streams, mp + mix_rows);
                strix::hc::expand(spec, std::span(sub).subspan(std::size_t{r} * spec.hidden, spec.hidden),
                                  std::span(stream).subspan(std::size_t{r} * flat, flat), mx,
                                  std::span(ref_exp).subspan(std::size_t{r} * flat, flat));
            }
            DevBuf d_sub(sub.size() * 4ULL), d_exp(ref_exp.size() * 4ULL);
            d_sub.upload(sub.data(), d_sub.bytes);
            ck(cuda_hc::enqueue_hc_expand(spec, R, d_sub.as<float>(), d_stream.as<float>(),
                                          d_mixes.as<float>(), d_exp.as<float>()),
               "enqueue_hc_expand");
            ck(cudaDeviceSynchronize(), "hc expand sync");
            const auto got_exp = d_exp.download<float>(ref_exp.size());
            exp_diffs = compare_f32(ref_exp, got_exp).bit_diffs;
            expect(exp_diffs == 0U, std::string(label) + ": expand 0 ULP failed");
        }
        std::cout << "[PASS] " << label << ": mix_diffs=" << pm.bit_diffs << " col_diffs=" << pc.bit_diffs
                  << " rms_diffs=" << po.bit_diffs << " expand_diffs=" << exp_diffs << "\n";
    };

    check_hc(strix::hy4::preset::hc_spec(strix::hc::Site::sublayer),
             strix::ops::norm::OutputForm::bf16_double, 1U, "Fused HC Hy4 sublayer iHC R=1 (hidden=3072)");
    check_hc(strix::hy4::preset::hc_spec(strix::hc::Site::sublayer),
             strix::ops::norm::OutputForm::bf16_double, 8U, "Fused HC Hy4 sublayer iHC R=8 (hidden=3072)");
    check_hc(strix::hy4::preset::hc_spec(strix::hc::Site::head),
             strix::ops::norm::OutputForm::bf16_double, 4U, "Fused HC Hy4 head iHC R=4 (hidden=3072)");

    strix::hc::Spec sink_spec{};
    sink_spec.streams = 4;
    sink_spec.hidden = 3072;
    sink_spec.site = strix::hc::Site::sublayer;
    sink_spec.comb = strix::hc::Comb::sinkhorn;
    sink_spec.sinkhorn_iters = 20;
    sink_spec.fn = strix::hc::FnType::f16;
    sink_spec.store = strix::hc::Store::f32;
    sink_spec.post_magnitude = 2.0F;
    sink_spec.pre_eps = 1e-6F;
    sink_spec.post_eps = 0.0F;
    sink_spec.comb_eps = 1e-6F;
    sink_spec.norm_eps = 1e-5F;
    check_hc(sink_spec, strix::ops::norm::OutputForm::plain, 4U, "Fused HC Sinkhorn mHC F16 R=4 (hidden=3072)");

    // Test 3B: Fused hc_expand_mix_partial & hc_expand_mix_collapse_rms vs separate hc_expand + hc_mix_partial / mix_collapse_rms (0 ULP).
    auto check_expand_mix_fused = [&](const strix::hc::Spec& expand_spec, const strix::hc::Spec& next_spec,
                                      strix::ops::norm::OutputForm norm_form, std::uint32_t R,
                                      bool test_inplace, const char* label) {
        const std::size_t flat = expand_spec.flat();
        const std::uint32_t prev_mix_rows = expand_spec.mix_rows();
        const std::uint32_t next_mix_rows = next_spec.mix_rows();
        const std::size_t part_floats = cuda_hc::mix_partial_floats(next_spec, R);

        std::vector<float> sub(std::size_t{R} * expand_spec.hidden);
        std::vector<float> residual(std::size_t{R} * flat);
        std::vector<float> prev_mixes(std::size_t{R} * prev_mix_rows);
        std::vector<float> next_fn_f32(next_spec.fn == strix::hc::FnType::f32 ? std::size_t{next_mix_rows} * flat : 0U);
        std::vector<std::uint16_t> next_fn_f16(next_spec.fn == strix::hc::FnType::f16 ? std::size_t{next_mix_rows} * flat : 0U);
        std::vector<float> next_base(next_mix_rows), next_scale(next_spec.scale_count()), next_gain(next_spec.hidden);

        for (float& v : sub) v = (expand_spec.store == strix::hc::Store::bf16) ? strix::numeric::round_to_bf16(nd(rng)) : nd(rng);
        for (float& v : residual) v = (expand_spec.store == strix::hc::Store::bf16) ? strix::numeric::round_to_bf16(nd(rng)) : nd(rng);
        for (float& v : prev_mixes) v = 0.25F + 0.15F * nd(rng);
        for (float& v : next_fn_f32) v = nd(rng) * 0.05F;
        for (std::uint16_t& h : next_fn_f16) {
            std::uint16_t bits = 0U;
            strix::weight::ieee_half::encode_finite(nd(rng) * 0.05F, bits);
            h = bits;
        }
        for (float& v : next_base) v = nd(rng) * 0.2F;
        for (float& v : next_scale) v = 0.25F + std::abs(nd(rng)) * 0.1F;
        for (float& v : next_gain) v = 0.8F + std::abs(nd(rng)) * 0.4F;
        const float rms_eps = 1e-5F;

        DevBuf d_sub(sub.size() * 4ULL), d_res(residual.size() * 4ULL), d_pmix(prev_mixes.size() * 4ULL),
            d_fn(next_spec.fn == strix::hc::FnType::f16 ? next_fn_f16.size() * 2ULL : next_fn_f32.size() * 4ULL),
            d_base(next_base.size() * 4ULL), d_scale(next_scale.size() * 4ULL), d_gain(next_gain.size() * 4ULL);
        d_sub.upload(sub.data(), d_sub.bytes);
        d_res.upload(residual.data(), d_res.bytes);
        d_pmix.upload(prev_mixes.data(), d_pmix.bytes);
        if (next_spec.fn == strix::hc::FnType::f16) d_fn.upload(next_fn_f16.data(), d_fn.bytes);
        else d_fn.upload(next_fn_f32.data(), d_fn.bytes);
        d_base.upload(next_base.data(), d_base.bytes);
        d_scale.upload(next_scale.data(), d_scale.bytes);
        d_gain.upload(next_gain.data(), d_gain.bytes);

        // Reference: separate enqueue_hc_expand + enqueue_hc_mix_partial + enqueue_mix_collapse_rms.
        DevBuf d_ref_stream(residual.size() * 4ULL), d_ref_part(part_floats * 4ULL),
            d_ref_mix(std::size_t{R} * next_mix_rows * 4ULL), d_ref_col(std::size_t{R} * next_spec.hidden * 4ULL),
            d_ref_out(std::size_t{R} * next_spec.hidden * 4ULL);
        ck(cuda_hc::enqueue_hc_expand(expand_spec, R, d_sub.as<float>(), d_res.as<float>(), d_pmix.as<float>(),
                                      d_ref_stream.as<float>()),
           "ref hc_expand");
        cuda_hc::FusedHcRmsView ref_v{};
        ref_v.spec = next_spec;
        ref_v.mix_epsilon = strix::hc::MixEpsilon::inside_sqrt;
        ref_v.norm_form = norm_form;
        ref_v.rows = R;
        ref_v.stream = d_ref_stream.as<float>();
        ref_v.fn_f32 = next_spec.fn == strix::hc::FnType::f32 ? d_fn.as<float>() : nullptr;
        ref_v.fn_f16 = next_spec.fn == strix::hc::FnType::f16 ? d_fn.as<std::uint16_t>() : nullptr;
        ref_v.base = d_base.as<float>();
        ref_v.scale = d_scale.as<float>();
        ref_v.gain = d_gain.as<float>();
        ref_v.rms_eps = rms_eps;
        ref_v.partial = d_ref_part.as<float>();
        ref_v.mixes = d_ref_mix.as<float>();
        ref_v.output = d_ref_out.as<float>();
        ref_v.collapsed_out = d_ref_col.as<float>();
        ck(cuda_hc::enqueue_mix_collapse_rms(ref_v), "ref mix_collapse_rms");
        ck(cudaDeviceSynchronize(), "ref expand_mix sync");

        const auto ref_stream_h = d_ref_stream.download<float>(residual.size());
        const auto ref_part_h = d_ref_part.download<float>(part_floats);
        const auto ref_mix_h = d_ref_mix.download<float>(std::size_t{R} * next_mix_rows);
        const auto ref_col_h = d_ref_col.download<float>(std::size_t{R} * next_spec.hidden);
        const auto ref_out_h = d_ref_out.download<float>(std::size_t{R} * next_spec.hidden);

        // Candidate 1: standalone fused enqueue_hc_expand_mix_partial.
        DevBuf d_got_stream(residual.size() * 4ULL), d_got_part(part_floats * 4ULL);
        cuda_hc::HcExpandMixPartialView ev{};
        ev.expand_spec = expand_spec;
        ev.next_spec = next_spec;
        ev.rows = R;
        ev.sub = d_sub.as<float>();
        ev.residual = d_res.as<float>();
        ev.prev_mixes = d_pmix.as<float>();
        ev.next_fn_f32 = ref_v.fn_f32;
        ev.next_fn_f16 = ref_v.fn_f16;
        ev.stream_out = d_got_stream.as<float>();
        ev.next_partial = d_got_part.as<float>();
        ck(cuda_hc::enqueue_hc_expand_mix_partial(ev), "fused hc_expand_mix_partial");
        ck(cudaDeviceSynchronize(), "fused expand_mix_partial sync");
        const auto p_stream = compare_f32(ref_stream_h, d_got_stream.download<float>(residual.size()));
        const auto p_part = compare_f32(ref_part_h, d_got_part.download<float>(part_floats));

        // Candidate 2: full fused boundary enqueue_hc_expand_mix_collapse_rms.
        DevBuf d_f2_stream(residual.size() * 4ULL), d_f2_part(part_floats * 4ULL),
            d_f2_mix(std::size_t{R} * next_mix_rows * 4ULL), d_f2_col(std::size_t{R} * next_spec.hidden * 4ULL),
            d_f2_out(std::size_t{R} * next_spec.hidden * 4ULL);
        cuda_hc::FusedHcRmsView f2_v = ref_v;
        f2_v.stream = d_f2_stream.as<float>();
        f2_v.partial = d_f2_part.as<float>();
        f2_v.mixes = d_f2_mix.as<float>();
        f2_v.collapsed_out = d_f2_col.as<float>();
        f2_v.output = d_f2_out.as<float>();
        ck(cuda_hc::enqueue_hc_expand_mix_collapse_rms(expand_spec, d_sub.as<float>(), d_res.as<float>(),
                                                      d_pmix.as<float>(), d_f2_stream.as<float>(), f2_v),
           "fused hc_expand_mix_collapse_rms");
        ck(cudaDeviceSynchronize(), "fused expand_mix_collapse_rms sync");
        const auto p_f2_stream = compare_f32(ref_stream_h, d_f2_stream.download<float>(residual.size()));
        const auto p_f2_mix = compare_f32(ref_mix_h, d_f2_mix.download<float>(std::size_t{R} * next_mix_rows));
        const auto p_f2_col = compare_f32(ref_col_h, d_f2_col.download<float>(std::size_t{R} * next_spec.hidden));
        const auto p_f2_out = compare_f32(ref_out_h, d_f2_out.download<float>(std::size_t{R} * next_spec.hidden));

        std::size_t inplace_diffs = 0U;
        if (test_inplace) {
            DevBuf d_inp(residual.size() * 4ULL), d_inp_part(part_floats * 4ULL);
            d_inp.upload(residual.data(), d_inp.bytes);
            cuda_hc::HcExpandMixPartialView iv = ev;
            iv.residual = d_inp.as<float>();
            iv.stream_out = d_inp.as<float>();
            iv.next_partial = d_inp_part.as<float>();
            if (expand_spec.comb == strix::hc::Comb::sinkhorn) {
                const cudaError_t rej = cuda_hc::enqueue_hc_expand_mix_partial(iv);
                expect(rej == cudaErrorInvalidValue, std::string(label) + ": sinkhorn in-place must be rejected");
            } else {
                ck(cuda_hc::enqueue_hc_expand_mix_partial(iv), "fused in-place identity");
                ck(cudaDeviceSynchronize(), "fused in-place sync");
                inplace_diffs = compare_f32(ref_stream_h, d_inp.download<float>(residual.size())).bit_diffs +
                                compare_f32(ref_part_h, d_inp_part.download<float>(part_floats)).bit_diffs;
                expect(inplace_diffs == 0U, std::string(label) + ": in-place identity 0 ULP failed");
            }
        }

        expect(p_stream.bit_diffs == 0U && p_part.bit_diffs == 0U &&
                   p_f2_stream.bit_diffs == 0U && p_f2_mix.bit_diffs == 0U &&
                   p_f2_col.bit_diffs == 0U && p_f2_out.bit_diffs == 0U,
               std::string(label) + ": 0 ULP failed (stream=" + std::to_string(p_stream.bit_diffs) +
                   " part=" + std::to_string(p_part.bit_diffs) + " mix=" + std::to_string(p_f2_mix.bit_diffs) +
                   " col=" + std::to_string(p_f2_col.bit_diffs) + " out=" + std::to_string(p_f2_out.bit_diffs) + ")");
        std::cout << "[PASS] " << label << ": stream_diffs=" << p_stream.bit_diffs
                  << " part_diffs=" << p_part.bit_diffs << " mix_diffs=" << p_f2_mix.bit_diffs
                  << " rms_diffs=" << p_f2_out.bit_diffs << " inplace_diffs=" << inplace_diffs << "\n";
    };

    const auto hy4_sub = strix::hy4::preset::hc_spec(strix::hc::Site::sublayer);
    const auto hy4_head = strix::hy4::preset::hc_spec(strix::hc::Site::head);
    check_expand_mix_fused(hy4_sub, hy4_sub, strix::ops::norm::OutputForm::bf16_double, 1U, true,
                           "Fused HC expand->mix_partial Hy4 sub->sub R=1");
    check_expand_mix_fused(hy4_sub, hy4_sub, strix::ops::norm::OutputForm::bf16_double, 8U, true,
                           "Fused HC expand->mix_partial Hy4 sub->sub R=8");
    check_expand_mix_fused(hy4_sub, hy4_sub, strix::ops::norm::OutputForm::bf16_double, 11U, false,
                           "Fused HC expand->mix_partial Hy4 sub->sub R=11 (multi-tile)");
    check_expand_mix_fused(hy4_sub, hy4_head, strix::ops::norm::OutputForm::bf16_double, 4U, false,
                           "Fused HC expand->mix_partial Hy4 sub->head R=4");
    check_expand_mix_fused(sink_spec, sink_spec, strix::ops::norm::OutputForm::plain, 4U, true,
                           "Fused HC expand->mix_partial Sinkhorn mHC F16 R=4");
}

// ============================================================================================================
// Test 4: Engram row_prep parity (bf16 192 B/row, i8_bf16_per_row 98 B/row, e4m3 96 B/row -> 0 ULP)
// ============================================================================================================

void test_engram_row_prep_parity(std::mt19937& rng) {
    using strix::engram::RowFormat;
    using strix::engram::RowPrepForm;
    using strix::engram::RowPrepView;
    using strix::engram::RowScale;

    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    constexpr std::uint32_t kHeads = 16U, kElements = 96U, kTokens = 8U;
    constexpr std::uint64_t kRows = kTokens * kHeads;

    std::vector<float> norm_w(kHeads * kElements);
    for (float& w : norm_w) w = strix::numeric::round_to_bf16(0.5F + std::abs(nd(rng)));
    DevBuf d_w(norm_w.size() * 4ULL);
    d_w.upload(norm_w.data(), d_w.bytes);

    auto run_case = [&](RowScale scale, RowPrepForm form, const char* label) {
        const RowFormat fmt{kElements, scale};
        const std::uint32_t rb = fmt.bytes();
        std::vector<std::uint8_t> raw(kRows * rb);
        for (std::uint64_t r = 0; r < kRows; ++r) {
            std::uint8_t* row = raw.data() + r * rb;
            if (scale == RowScale::bf16) {
                for (std::uint32_t j = 0; j < kElements; ++j) {
                    const std::uint16_t b = strix::weight::scalar_float::bf16_encode(nd(rng));
                    row[2U * j] = static_cast<std::uint8_t>(b & 0xFFU);
                    row[2U * j + 1U] = static_cast<std::uint8_t>(b >> 8U);
                }
            } else if (scale == RowScale::i8_bf16_per_row) {
                for (std::uint32_t j = 0; j < kElements; ++j) {
                    row[j] = static_cast<std::uint8_t>(static_cast<std::int8_t>((byte_dist(rng) % 255) - 127));
                }
                const float s = ((r % 11U) == 0U) ? 1.4e-8F : (0.005F + 0.02F * std::abs(nd(rng)));
                const std::uint16_t sb = strix::weight::scalar_float::bf16_encode(s);
                row[kElements] = static_cast<std::uint8_t>(sb & 0xFFU);
                row[kElements + 1U] = static_cast<std::uint8_t>(sb >> 8U);
            } else {
                for (std::uint32_t j = 0; j < rb; ++j) {
                    std::uint8_t b = static_cast<std::uint8_t>(byte_dist(rng));
                    if ((b & 0x7FU) == 0x7FU) b &= 0xFEU;  // avoid NaN for exact bit check
                    row[j] = b;
                }
            }
        }
        std::vector<float> ref_out(kRows * kElements);
        RowPrepView ref_v{form, fmt, raw.data(), kRows, ref_out.data(), norm_w.data(), kHeads, 1e-5F};
        strix::engram::row_prep_reference(ref_v);

        DevBuf d_in(raw.size()), d_out(ref_out.size() * 4ULL);
        d_in.upload(raw.data(), d_in.bytes);
        RowPrepView dev_v{form, fmt, d_in.as<std::uint8_t>(), kRows, d_out.as<float>(), d_w.as<float>(), kHeads, 1e-5F};
        ck(cuda_engram::enqueue_row_prep(dev_v), label);
        ck(cudaDeviceSynchronize(), label);
        const auto got = d_out.download<float>(ref_out.size());
        const auto ps = compare_f32(ref_out, got);
        expect(ps.bit_diffs == 0U, std::string(label) + ": bit_diffs=" + std::to_string(ps.bit_diffs));
        std::cout << "[PASS] " << label << " (" << rb << " B/row): bit_diffs=" << ps.bit_diffs << "\n";
    };

    run_case(RowScale::bf16, RowPrepForm::decode, "Engram row_prep bf16 decode");
    run_case(RowScale::bf16, RowPrepForm::head_rms_bf16, "Engram row_prep bf16 head_rms_bf16");
    run_case(RowScale::i8_bf16_per_row, RowPrepForm::decode, "Engram row_prep i8_bf16_per_row decode");
    run_case(RowScale::i8_bf16_per_row, RowPrepForm::decode_bf16, "Engram row_prep i8_bf16_per_row decode_bf16");
    run_case(RowScale::i8_bf16_per_row, RowPrepForm::head_rms_bf16, "Engram row_prep i8_bf16_per_row head_rms_bf16");
    run_case(RowScale::none, RowPrepForm::head_rms_bf16, "Engram row_prep e4m3 head_rms_bf16");
}

// ============================================================================================================
// Test 5: DFly2 block_chain parity (0 ULP vs host reference)
// ============================================================================================================

void test_dfly2_block_chain_parity(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0F, 1.0F);
    constexpr std::uint32_t kHidden = 3072U, kSlots = 3U, kLcRank = 128U, kVocab = 120832U, kCand = 256U;

    std::vector<float> x(kSlots * kHidden), eh0(kHidden), g0(kHidden), g1(kHidden), g2(kHidden);
    for (float& v : x) v = strix::numeric::round_to_bf16(nd(rng));
    for (float& v : eh0) v = strix::numeric::round_to_bf16(nd(rng));
    for (float& v : g0) v = strix::numeric::round_to_bf16(nd(rng));
    for (float& v : g1) v = strix::numeric::round_to_bf16(nd(rng));
    for (float& v : g2) v = strix::numeric::round_to_bf16(nd(rng));

    std::vector<float> ref_x = x;
    const float* gates[3] = {g0.data(), g1.data(), g2.data()};
    for (std::uint32_t s = 0; s < kSlots; ++s)
        for (std::uint32_t c = 0; c < kHidden; ++c) {
            const float term = strix::numeric::round_to_bf16(gates[s][c] * eh0[c]);
            ref_x[s * kHidden + c] = strix::numeric::round_to_bf16(ref_x[s * kHidden + c] + term);
        }

    DevBuf d_x(x.size() * 4ULL), d_eh0(kHidden * 4ULL), d_g0(kHidden * 4ULL), d_g1(kHidden * 4ULL), d_g2(kHidden * 4ULL);
    d_x.upload(x.data(), d_x.bytes);
    d_eh0.upload(eh0.data(), d_eh0.bytes);
    d_g0.upload(g0.data(), d_g0.bytes);
    d_g1.upload(g1.data(), d_g1.bytes);
    d_g2.upload(g2.data(), d_g2.bytes);
    ck(cuda_bc::enqueue_fuse_slots_bf16(d_x.as<float>(), d_eh0.as<float>(), d_g0.as<float>(),
                                        d_g1.as<float>(), d_g2.as<float>(), kHidden, kSlots),
       "fuse_slots_bf16");
    ck(cudaDeviceSynchronize(), "fuse_slots sync");
    const auto got_x = d_x.download<float>(x.size());
    const auto pf = compare_f32(ref_x, got_x);
    expect(pf.bit_diffs == 0U, "DFly2 fuse_slots_bf16 0 ULP");

    // logit_correction_combine_bf16 + concat_scaled_bf16
    std::vector<float> base_logits(kVocab), raw_deltas(kCand), ref_scores(kCand);
    std::vector<std::uint32_t> cand_ids(kCand);
    for (float& v : base_logits) v = nd(rng) * 5.0F;
    for (std::uint32_t q = 0; q < kCand; ++q) {
        cand_ids[q] = (q * 467U) % kVocab;
        raw_deltas[q] = nd(rng);
        ref_scores[q] = base_logits[cand_ids[q]] + 0.375F * strix::numeric::round_to_bf16(raw_deltas[q]);
    }
    DevBuf d_bl(base_logits.size() * 4ULL), d_ci(cand_ids.size() * 4ULL), d_rd(raw_deltas.size() * 4ULL);
    d_bl.upload(base_logits.data(), d_bl.bytes);
    d_ci.upload(cand_ids.data(), d_ci.bytes);
    d_rd.upload(raw_deltas.data(), d_rd.bytes);
    ck(cuda_bc::enqueue_logit_correction_combine_bf16(d_bl.as<float>(), d_ci.as<std::uint32_t>(),
                                                      d_rd.as<float>(), 0.375F, kVocab, kCand, d_rd.as<float>()),
       "logit_correction_combine");
    ck(cudaDeviceSynchronize(), "lc combine sync");
    const auto got_scores = d_rd.download<float>(kCand);
    const auto pl = compare_f32(ref_scores, got_scores);
    expect(pl.bit_diffs == 0U, "DFly2 logit_correction_combine_bf16 0 ULP");

    std::vector<float> lc_lat(kLcRank), ref_cat(kHidden + kLcRank);
    for (float& v : lc_lat) v = nd(rng);
    std::copy(eh0.begin(), eh0.end(), ref_cat.begin());
    for (std::uint32_t i = 0; i < kLcRank; ++i)
        ref_cat[kHidden + i] = strix::numeric::round_to_bf16(0.5F * lc_lat[i]);
    DevBuf d_lat(kLcRank * 4ULL), d_cat((kHidden + kLcRank) * 4ULL);
    d_lat.upload(lc_lat.data(), d_lat.bytes);
    ck(cuda_bc::enqueue_concat_scaled_bf16(d_eh0.as<float>(), d_lat.as<float>(), 0.5F, kHidden, kLcRank, d_cat.as<float>()),
       "concat_scaled");
    ck(cudaDeviceSynchronize(), "concat sync");
    const auto got_cat = d_cat.download<float>(kHidden + kLcRank);
    const auto pc = compare_f32(ref_cat, got_cat);
    expect(pc.bit_diffs == 0U, "DFly2 concat_scaled_bf16 0 ULP");

    std::cout << "[PASS] DFly2 block_chain (hidden=3072,lc_rank=128): fuse_diffs=" << pf.bit_diffs
              << " lc_diffs=" << pl.bit_diffs << " cat_diffs=" << pc.bit_diffs << "\n";

    // Full-vocab fused logit correction + greedy argmax parity across int4_g128, q8_0, bf16 (plus non-finite & ties).
    {
        constexpr std::uint32_t V = 4111U;  // non-multiple of 16 to stress half-warp mask safety!
        constexpr std::uint32_t R = 128U;
        const float slot_scale = 0.625F;
        std::vector<float> base(V), lat(R);
        for (float& v : base) v = nd(rng) * 2.0F;
        for (float& v : lat) v = strix::numeric::round_to_bf16(nd(rng));

        // 1. int4_g128 (with sub-FP16 scales)
        const auto lc_i4 = make_g128_blocks(V, R, rng, true);
        std::uint32_t ref_tok_i4 = 0U;
        float best_i4 = -std::numeric_limits<float>::infinity();
        const std::size_t i4_stride = g128::row_block_bytes(R);
        for (std::uint32_t row = 0U; row < V; ++row) {
            const std::uint8_t* blk = lc_i4.data() + std::size_t{row} * i4_stride;
            float scale = 0.0F;
            std::memcpy(&scale, blk, 4U);
            float acc = 0.0F;
            for (std::uint32_t w = 0U; w < 16U; ++w) {
                const std::uint32_t word = g128::read_u32_le(blk + 4U + w * 4U);
                float gsum = 0.0F;
                for (unsigned j = 0U; j < 8U; ++j) {
                    gsum += static_cast<float>(g128::decode_nibble(word, j)) * lat[w * 8U + j];
                }
                acc += gsum * scale;
            }
            const float score = base[row] + slot_scale * strix::numeric::round_to_bf16(acc);
            if (score > best_i4) { best_i4 = score; ref_tok_i4 = row; }
        }
        DevBuf d_base(V * 4ULL), d_lat2(R * 4ULL), d_lci4(lc_i4.size()),
            d_part(cuda_bc::kFullLogitCorrMaxBlocks * sizeof(strix::head_argmax::Pick)),
            d_tok(4ULL), d_stat(4ULL);
        d_base.upload(base.data(), d_base.bytes);
        d_lat2.upload(lat.data(), d_lat2.bytes);
        d_lci4.upload(lc_i4.data(), d_lci4.bytes);
        ck(cuda_bc::enqueue_full_vocab_lc_argmax(d_base.as<float>(), d_lci4.as<std::uint8_t>(),
                                                 cuda_bc::LogitCorrWeightFormat::int4_g128, d_lat2.as<float>(),
                                                 slot_scale, V, R, d_part.as<strix::head_argmax::Pick>(),
                                                 d_tok.as<std::uint32_t>(), d_stat.as<std::uint32_t>()),
           "full_vocab_lc_argmax int4_g128");
        ck(cudaDeviceSynchronize(), "full_vocab_lc_argmax i4 sync");
        const auto got_tok_i4 = d_tok.download<std::uint32_t>(1)[0];
        const auto got_stat_i4 = d_stat.download<std::uint32_t>(1)[0];
        expect(got_stat_i4 == 0U && got_tok_i4 == ref_tok_i4,
               "full_vocab_lc_argmax int4_g128 mismatch: got=" + std::to_string(got_tok_i4) +
                   " ref=" + std::to_string(ref_tok_i4));

        // 2. bf16 (with planted tie -> lowest index must win!)
        std::vector<std::uint16_t> lc_bf16(std::size_t{V} * R);
        for (auto& h : lc_bf16) h = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.25F);
        // Plant identical top score at rows 17 and 1029.
        std::vector<float> base_tie = base;
        base_tie[17] = 100.0F;
        base_tie[1029] = 100.0F;
        for (std::uint32_t c = 0U; c < R; ++c) {
            lc_bf16[17U * R + c] = 0U;
            lc_bf16[1029U * R + c] = 0U;
        }
        DevBuf d_btie(V * 4ULL), d_lcbf(lc_bf16.size() * 2ULL);
        d_btie.upload(base_tie.data(), d_btie.bytes);
        d_lcbf.upload(lc_bf16.data(), d_lcbf.bytes);
        ck(cuda_bc::enqueue_full_vocab_lc_argmax(d_btie.as<float>(), d_lcbf.as<std::uint8_t>(),
                                                 cuda_bc::LogitCorrWeightFormat::bf16, d_lat2.as<float>(),
                                                 slot_scale, V, R, d_part.as<strix::head_argmax::Pick>(),
                                                 d_tok.as<std::uint32_t>(), d_stat.as<std::uint32_t>()),
           "full_vocab_lc_argmax bf16 tie");
        ck(cudaDeviceSynchronize(), "full_vocab_lc_argmax bf16 sync");
        expect(d_stat.download<std::uint32_t>(1)[0] == 0U && d_tok.download<std::uint32_t>(1)[0] == 17U,
               "full_vocab_lc_argmax bf16 tie-break lowest index failed");

        // A single exact correction breaks the tie. The shortlist excludes
        // the full-vocab winner and must apply both the base dot and correction.
        using Format = cuda_bc::LogitCorrWeightFormat;
        for (const auto format : {Format::bf16, Format::q8_0, Format::int4_g128}) {
            constexpr std::uint32_t H = 8U;
            std::vector<float> unit(R, 0.0F);
            unit[0] = 1.0F;
            const auto stride = format == Format::bf16 ? R * sizeof(std::uint16_t)
                              : format == Format::q8_0 ? R / 32U * 34U : i4_stride;
            std::vector<std::uint8_t> corr(V * stride, 0U);
            const auto set_first = [&](std::uint32_t row, std::uint8_t value) {
                auto* dst = corr.data() + row * stride;
                if (format == Format::bf16) {
                    const auto bits = strix::weight::scalar_float::bf16_encode(static_cast<float>(value));
                    std::memcpy(dst, &bits, sizeof(bits));
                } else if (format == Format::q8_0) {
                    std::uint16_t scale = 0;
                    strix::weight::ieee_half::encode_finite(1.0F, scale);
                    std::memcpy(dst, &scale, sizeof(scale));
                    dst[2] = value;
                } else {
                    const float scale = 1.0F;
                    std::memcpy(dst, &scale, sizeof(scale));
                    std::memset(dst + sizeof(scale), 0x88, g128::kCodeBytesPerGroup);
                    dst[sizeof(scale)] += value;
                }
            };
            std::vector<std::uint16_t> head(std::size_t{V} * H, 0U);
            DevBuf partials(cuda_bc::kFullLogitCorrMaxBlocks * sizeof(cuda_bc::LcTop2Partial)),
                second(4), gap(4), feature(R * sizeof(float)), weights(head.size() * sizeof(std::uint16_t)),
                ids(64 * sizeof(std::uint32_t)), correction(corr.size());
            feature.upload(unit.data(), feature.bytes);
            const auto check_pair = [&](std::uint32_t first, std::uint32_t next, float delta) {
                correction.upload(corr.data(), correction.bytes);
                ck(cuda_bc::enqueue_full_vocab_lc_top2(
                       d_btie.as<float>(), correction.as<std::uint8_t>(), format,
                       feature.as<float>(), 0.5F, V, R, partials.as<cuda_bc::LcTop2Partial>(),
                       d_tok.as<std::uint32_t>(), second.as<std::uint32_t>(), gap.as<float>(), d_stat.as<std::uint32_t>()),
                   "full_vocab_lc_top2");
                expect(d_stat.download<std::uint32_t>(1)[0] == 0U && d_tok.download<std::uint32_t>(1)[0] == first &&
                       second.download<std::uint32_t>(1)[0] == next && gap.download<float>(1)[0] == delta,
                       "full_vocab_lc_top2 IDs or gap");
            };
            check_pair(17U, 1029U, 0.0F);
            set_first(1029U, 4U);
            set_first(63U, 2U);
            check_pair(1029U, 17U, 2.0F);

            head[17U * H] = strix::weight::scalar_float::bf16_encode(3.0F);
            head[63U * H] = strix::weight::scalar_float::bf16_encode(2.5F);
            head[1029U * H] = strix::weight::scalar_float::bf16_encode(100.0F);
            weights.upload(head.data(), weights.bytes);
            std::vector<std::uint32_t> candidates(64);
            for (std::uint32_t i = 0; i < 64U; ++i) candidates[i] = i;
            const auto check_list = [&](std::uint32_t count, std::uint32_t winner, std::uint32_t status) {
                ids.upload(candidates.data(), ids.bytes);
                ck(cuda_bc::enqueue_rescore_top64_lc(
                       ids.as<std::uint32_t>(), weights.as<std::uint16_t>(), feature.as<float>(),
                       correction.as<std::uint8_t>(), format, feature.as<float>(),
                       0.5F, V, H, R, count, d_part.as<strix::head_argmax::Pick>(), d_tok.as<std::uint32_t>(),
                       d_stat.as<std::uint32_t>()), "rescore_top64_lc");
                expect(d_stat.download<std::uint32_t>(1)[0] == status &&
                       d_tok.download<std::uint32_t>(1)[0] == winner, "rescore_top64_lc status or ID");
            };
            check_list(63U, 17U, 0U);
            check_list(64U, 63U, 0U);
            candidates[63] = V;
            check_list(64U, 0U, 1U);
        }

        // 3. q8_0 + non-finite detection
        std::vector<std::uint8_t> lc_q8(std::size_t{V} * (R / 32U) * 34U);
        std::uniform_int_distribution<int> qdist(-127, 127);
        for (std::uint32_t row = 0U; row < V; ++row) {
            for (std::uint32_t b = 0U; b < R / 32U; ++b) {
                std::uint8_t* bp = lc_q8.data() + (std::size_t{row} * (R / 32U) + b) * 34U;
                std::uint16_t d_bits = 0U;
                strix::weight::ieee_half::encode_finite(0.015F, d_bits);
                bp[0] = static_cast<std::uint8_t>(d_bits & 0xFFU);
                bp[1] = static_cast<std::uint8_t>(d_bits >> 8U);
                for (std::uint32_t j = 0U; j < 32U; ++j)
                    bp[2U + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qdist(rng)));
            }
        }
        std::uint32_t ref_tok_q8 = 0U;
        float best_q8 = -std::numeric_limits<float>::infinity();
        for (std::uint32_t row = 0U; row < V; ++row) {
            float acc = 0.0F;
            for (std::uint32_t b = 0U; b < R / 32U; ++b) {
                const std::uint8_t* bp = lc_q8.data() + (std::size_t{row} * (R / 32U) + b) * 34U;
                const std::uint16_t db = static_cast<std::uint16_t>(bp[0]) | (static_cast<std::uint16_t>(bp[1]) << 8U);
                const float d = strix::weight::ieee_half::decode(db);
                float gsum = 0.0F;
                for (std::uint32_t j = 0U; j < 32U; ++j)
                    gsum += static_cast<float>(static_cast<std::int8_t>(bp[2U + j])) * lat[b * 32U + j];
                acc += gsum * d;
            }
            const float score = base[row] + slot_scale * strix::numeric::round_to_bf16(acc);
            if (score > best_q8) { best_q8 = score; ref_tok_q8 = row; }
        }
        DevBuf d_lcq8(lc_q8.size());
        d_lcq8.upload(lc_q8.data(), d_lcq8.bytes);
        ck(cuda_bc::enqueue_full_vocab_lc_argmax(d_base.as<float>(), d_lcq8.as<std::uint8_t>(),
                                                 cuda_bc::LogitCorrWeightFormat::q8_0, d_lat2.as<float>(),
                                                 slot_scale, V, R, d_part.as<strix::head_argmax::Pick>(),
                                                 d_tok.as<std::uint32_t>(), d_stat.as<std::uint32_t>()),
           "full_vocab_lc_argmax q8_0");
        ck(cudaDeviceSynchronize(), "full_vocab_lc_argmax q8 sync");
        expect(d_stat.download<std::uint32_t>(1)[0] == 0U && d_tok.download<std::uint32_t>(1)[0] == ref_tok_q8,
               "full_vocab_lc_argmax q8_0 mismatch");

        // Plant NaN -> status must be 1!
        base_tie[2000] = std::numeric_limits<float>::quiet_NaN();
        d_btie.upload(base_tie.data(), d_btie.bytes);
        ck(cuda_bc::enqueue_full_vocab_lc_argmax(d_btie.as<float>(), d_lcbf.as<std::uint8_t>(),
                                                 cuda_bc::LogitCorrWeightFormat::bf16, d_lat2.as<float>(),
                                                 slot_scale, V, R, d_part.as<strix::head_argmax::Pick>(),
                                                 d_tok.as<std::uint32_t>(), d_stat.as<std::uint32_t>()),
           "full_vocab_lc_argmax nan");
        ck(cudaDeviceSynchronize(), "full_vocab_lc_argmax nan sync");
        expect(d_stat.download<std::uint32_t>(1)[0] == 1U, "full_vocab_lc_argmax NaN status must be 1");

        std::cout << "[PASS] DFly2 full_vocab_lc_argmax (V=" << V << ",R=" << R
                  << "): int4_g128=" << got_tok_i4 << " q8_0=" << ref_tok_q8 << " bf16_tie=17 nan_stat=1\n";
    }
}

// ============================================================================================================
// Test 6 (Wave-B1): 512-row BF16 Router full-SM parity, DenseArith::mma1 (R=2..8) parity, and q8_0_a8 R=1 parity
// ============================================================================================================

template <int R, int ORO, bool UseFma>
__global__ void __launch_bounds__(256)
audit_dot_bf16_kernel(const std::uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                      std::uint32_t in, std::uint32_t out, std::uint32_t rows) {
    const std::uint32_t g = blockIdx.x * 8U + (threadIdx.x >> 5);
    const std::uint32_t o0 = g * ORO;
    if (o0 >= out) return;
    const int lane = static_cast<int>(threadIdx.x & 31U);
    float acc[ORO][R];
#pragma unroll
    for (int oi = 0; oi < ORO; ++oi)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[oi][r] = 0.0F;
    strix::cuda_core::row_dot::dot_bf16<R, ORO, UseFma>(
        w + static_cast<std::size_t>(o0) * in, in, x, in, rows, lane, acc, false);
#pragma unroll
    for (int oi = 0; oi < ORO; ++oi) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = strix::cuda_core::warp_sum_xor(acc[oi][r]);
            if (lane == 0 && static_cast<std::uint32_t>(r) < rows) {
                y[static_cast<std::size_t>(r) * out + (o0 + oi)] = v;
            }
        }
    }
}

std::vector<std::uint8_t> make_q8_0_matrix(std::size_t rows, std::size_t cols, std::mt19937& rng) {
    const std::size_t nb = cols / 32U;
    const std::size_t row_bytes = nb * 34U;
    std::vector<std::uint8_t> w(rows * row_bytes);
    std::uniform_real_distribution<float> sd(0.004F, 0.025F);
    std::uniform_int_distribution<int> qd(-127, 127);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < nb; ++b) {
            std::uint8_t* bp = w.data() + r * row_bytes + b * 34U;
            std::uint16_t d_bits = 0U;
            strix::weight::ieee_half::encode_finite(sd(rng), d_bits);
            bp[0] = static_cast<std::uint8_t>(d_bits & 0xFFU);
            bp[1] = static_cast<std::uint8_t>(d_bits >> 8U);
            for (std::size_t j = 0; j < 32U; ++j) {
                bp[2U + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qd(rng)));
            }
        }
    }
    return w;
}

std::vector<std::uint16_t> make_bf16_matrix(std::size_t rows, std::size_t cols, std::mt19937& rng) {
    std::vector<std::uint16_t> w(rows * cols);
    std::normal_distribution<float> nd(0.0F, 0.08F);
    for (auto& h : w) h = strix::weight::scalar_float::bf16_encode(nd(rng));
    return w;
}

void test_wave_b1_dense_and_q8_a8_parity(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0F, 1.0F);

    // 6A: 512-row BF16 Router (512 x 3072) across R=1..8: dense_fp32_rows_grid == dense_rows(fp32) == R x R=1 at 0 ULP!
    {
        constexpr std::uint32_t kOut = 512U, kIn = 3072U, kMaxR = 8U;
        const auto w_h = make_bf16_matrix(kOut, kIn, rng);
        std::vector<float> x_h(std::size_t{kMaxR} * kIn);
        for (float& v : x_h) v = strix::numeric::round_to_bf16(nd(rng));

        DevBuf d_w(w_h.size() * 2ULL), d_x(x_h.size() * 4ULL),
            d_ref(std::size_t{kMaxR} * kOut * 4ULL), d_grid(std::size_t{kMaxR} * kOut * 4ULL),
            d_r1(std::size_t{kMaxR} * kOut * 4ULL);
        d_w.upload(w_h.data(), d_w.bytes);
        d_x.upload(x_h.data(), d_x.bytes);
        const cc::DenseWeight dw{d_w.ptr, cc::WeightFormat::bf16, kOut, kIn};

        // Compute R=1 reference for every row individually.
        for (std::uint32_t r = 0U; r < kMaxR; ++r) {
            ck(cc::dense_rows(dw, d_x.as<float>() + std::size_t{r} * kIn,
                              d_r1.as<float>() + std::size_t{r} * kOut, 1U, nullptr, nullptr, cc::DenseArith::fp32),
               "router R=1 ref");
        }
        ck(cudaDeviceSynchronize(), "router R=1 sync");
        const auto ref_r1_all = d_r1.download<float>(std::size_t{kMaxR} * kOut);

        std::size_t total_diffs = 0U;
        for (std::uint32_t R : {1U, 2U, 3U, 4U, 5U, 8U}) {
            ck(cc::dense_rows(dw, d_x.as<float>(), d_ref.as<float>(), R, nullptr, nullptr, cc::DenseArith::fp32),
               "router dense_rows fp32");
            ck(cc::dense_fp32_rows_grid(dw, d_x.as<float>(), d_grid.as<float>(), R, nullptr),
               "router dense_fp32_rows_grid");
            ck(cudaDeviceSynchronize(), "router sync");
            const auto got_ref = d_ref.download<float>(std::size_t{R} * kOut);
            const auto got_grid = d_grid.download<float>(std::size_t{R} * kOut);
            const auto r1_slice = std::span(ref_r1_all).first(std::size_t{R} * kOut);
            const std::size_t d1 = compare_f32(r1_slice, got_ref).bit_diffs;
            const std::size_t d2 = compare_f32(r1_slice, got_grid).bit_diffs;
            total_diffs += d1 + d2;
            expect(d1 == 0U && d2 == 0U,
                   "512-row BF16 router R=" + std::to_string(R) + " 0 ULP mismatch (dense_rows=" +
                       std::to_string(d1) + " rows_grid=" + std::to_string(d2) + ")");
        }
        std::cout << "[PASS] 512-row BF16 router (512x3072, R=1..8) dense_fp32_rows_grid vs dense_rows vs RxR1: bit_diffs="
                  << total_diffs << "\n";
    }

    // 6B: DenseArith::mma1 parity for R=2,4,8 on Hy4 Q8_0 shapes & BF16 lm_head (both BF16-rounded Hy4 inputs & raw FP32).
    {
        struct Shape { const char* name; std::uint32_t out; std::uint32_t in; };
        const Shape q8_shapes[] = {
            {"Q8_0 3072x1024", 3072U, 1024U},
            {"Q8_0 3072x1536", 3072U, 1536U},
            {"Q8_0 6144x3072", 6144U, 3072U},
            {"Q8_0 8192x3072", 8192U, 3072U},
        };
        for (const auto& sh : q8_shapes) {
            constexpr std::uint32_t kMaxR = 8U;
            const auto w_h = make_q8_0_matrix(sh.out, sh.in, rng);
            std::vector<float> x_bf16(std::size_t{kMaxR} * sh.in), x_f32(std::size_t{kMaxR} * sh.in);
            for (std::size_t i = 0; i < x_f32.size(); ++i) {
                const float v = nd(rng);
                x_f32[i] = v;
                x_bf16[i] = strix::numeric::round_to_bf16(v);
            }
            DevBuf d_w(w_h.size()), d_x_bf(x_bf16.size() * 4ULL), d_x_f32(x_f32.size() * 4ULL),
                d_fp32(std::size_t{kMaxR} * sh.out * 4ULL), d_mma1(std::size_t{kMaxR} * sh.out * 4ULL);
            d_w.upload(w_h.data(), d_w.bytes);
            d_x_bf.upload(x_bf16.data(), d_x_bf.bytes);
            d_x_f32.upload(x_f32.data(), d_x_f32.bytes);
            const cc::DenseWeight dw{d_w.ptr, cc::WeightFormat::q8_0, sh.out, sh.in};

            for (std::uint32_t R : {2U, 4U, 8U}) {
                // BF16-rounded input (exact Hy4 runtime input after bf16_double RMSNorm / bf16 round)
                ck(cc::dense_rows(dw, d_x_bf.as<float>(), d_fp32.as<float>(), R, nullptr, nullptr, cc::DenseArith::fp32),
                   "q8 fp32 bf16-in");
                ck(cc::dense_rows(dw, d_x_bf.as<float>(), d_mma1.as<float>(), R, nullptr, nullptr, cc::DenseArith::mma1),
                   "q8 mma1 bf16-in");
                ck(cudaDeviceSynchronize(), "q8 mma1 bf16 sync");
                const auto st_bf = compare_f32(d_fp32.download<float>(std::size_t{R} * sh.out),
                                               d_mma1.download<float>(std::size_t{R} * sh.out));
                expect(st_bf.cosine > 0.9999999 && st_bf.max_abs < 1e-3,
                       std::string(sh.name) + " mma1 (BF16-in) R=" + std::to_string(R) + " parity failed");

                // Raw FP32 input (worst-case truncation to BF16 in mma1)
                ck(cc::dense_rows(dw, d_x_f32.as<float>(), d_fp32.as<float>(), R, nullptr, nullptr, cc::DenseArith::fp32),
                   "q8 fp32 f32-in");
                ck(cc::dense_rows(dw, d_x_f32.as<float>(), d_mma1.as<float>(), R, nullptr, nullptr, cc::DenseArith::mma1),
                   "q8 mma1 f32-in");
                ck(cudaDeviceSynchronize(), "q8 mma1 f32 sync");
                const auto st_f32 = compare_f32(d_fp32.download<float>(std::size_t{R} * sh.out),
                                                d_mma1.download<float>(std::size_t{R} * sh.out));
                expect(st_f32.cosine > 0.99998,
                       std::string(sh.name) + " mma1 (FP32-in) R=" + std::to_string(R) + " parity failed");
                if (R == 8U) {
                    std::cout << "[PASS] DenseArith::mma1 " << sh.name << " R=2,4,8: "
                              << "bf16-in cos=" << std::fixed << std::setprecision(9) << st_bf.cosine
                              << " max_abs=" << std::scientific << std::setprecision(2) << st_bf.max_abs
                              << " | f32-in cos=" << std::fixed << std::setprecision(7) << st_f32.cosine
                              << " max_abs=" << std::scientific << std::setprecision(2) << st_f32.max_abs << "\n"
                              << std::fixed;
                }
            }
        }

        // BF16 lm_head slice (4096 x 3072) R=2,4,8: mma1 vs fp32 (both BF16-rounded & raw FP32 input)
        {
            constexpr std::uint32_t kOut = 4096U, kIn = 3072U, kMaxR = 8U;
            const auto w_h = make_bf16_matrix(kOut, kIn, rng);
            std::vector<float> x_bf16(std::size_t{kMaxR} * kIn), x_f32(std::size_t{kMaxR} * kIn);
            for (std::size_t i = 0; i < x_f32.size(); ++i) {
                const float v = nd(rng);
                x_f32[i] = v;
                x_bf16[i] = strix::numeric::round_to_bf16(v);
            }
            DevBuf d_w(w_h.size() * 2ULL), d_x_bf(x_bf16.size() * 4ULL), d_x_f32(x_f32.size() * 4ULL),
                d_fp32(std::size_t{kMaxR} * kOut * 4ULL), d_mma1(std::size_t{kMaxR} * kOut * 4ULL);
            d_w.upload(w_h.data(), d_w.bytes);
            d_x_bf.upload(x_bf16.data(), d_x_bf.bytes);
            d_x_f32.upload(x_f32.data(), d_x_f32.bytes);
            const cc::DenseWeight dw{d_w.ptr, cc::WeightFormat::bf16, kOut, kIn};

            for (std::uint32_t R : {2U, 4U, 8U}) {
                ck(cc::dense_rows(dw, d_x_bf.as<float>(), d_fp32.as<float>(), R, nullptr, nullptr, cc::DenseArith::fp32),
                   "lm fp32 bf16");
                ck(cc::dense_rows(dw, d_x_bf.as<float>(), d_mma1.as<float>(), R, nullptr, nullptr, cc::DenseArith::mma1),
                   "lm mma1 bf16");
                ck(cudaDeviceSynchronize(), "lm bf16 sync");
                const auto st_bf = compare_f32(d_fp32.download<float>(std::size_t{R} * kOut),
                                               d_mma1.download<float>(std::size_t{R} * kOut));
                expect(st_bf.cosine > 0.9999999 && st_bf.max_abs < 1e-3,
                       "BF16 lm_head mma1 (BF16-in) R=" + std::to_string(R) + " parity failed");

                ck(cc::dense_rows(dw, d_x_f32.as<float>(), d_fp32.as<float>(), R, nullptr, nullptr, cc::DenseArith::fp32),
                   "lm fp32 f32");
                ck(cc::dense_rows(dw, d_x_f32.as<float>(), d_mma1.as<float>(), R, nullptr, nullptr, cc::DenseArith::mma1),
                   "lm mma1 f32");
                ck(cudaDeviceSynchronize(), "lm f32 sync");
                const auto st_f32 = compare_f32(d_fp32.download<float>(std::size_t{R} * kOut),
                                                d_mma1.download<float>(std::size_t{R} * kOut));
                expect(st_f32.cosine > 0.99998,
                       "BF16 lm_head mma1 (FP32-in) R=" + std::to_string(R) + " parity failed");
                if (R == 8U) {
                    std::cout << "[PASS] DenseArith::mma1 BF16 lm_head (4096x3072) R=2,4,8: "
                              << "bf16-in cos=" << std::fixed << std::setprecision(9) << st_bf.cosine
                              << " max_abs=" << std::scientific << std::setprecision(2) << st_bf.max_abs
                              << " | f32-in cos=" << std::fixed << std::setprecision(7) << st_f32.cosine
                              << " max_abs=" << std::scientific << std::setprecision(2) << st_f32.max_abs << "\n"
                              << std::fixed;
                }
            }
        }
    }

    // 6C: q8_0_a8_kernel (__dp4a) parity for R=1 on 3072x1024, 3072x1536, attn_k_b (32x512x192, 204 B/row!), attn_v_b (32x256x512)
    {
        auto check_q8_a8 = [&](std::uint32_t out, std::uint32_t in, const char* label) {
            const auto w_h = make_q8_0_matrix(out, in, rng);
            std::vector<float> x_h(in);
            for (float& v : x_h) v = strix::numeric::round_to_bf16(nd(rng));
            const std::size_t row_bytes = std::size_t{in / 32U} * 34U;

            DevBuf d_w(w_h.size()), d_x(in * 4ULL), d_codes(in), d_deltas((in / 32U) * 4ULL),
                d_y_a8(out * 4ULL), d_y_fp32(out * 4ULL);
            d_w.upload(w_h.data(), d_w.bytes);
            d_x.upload(x_h.data(), d_x.bytes);

            const cc::DenseWeight dw{d_w.ptr, cc::WeightFormat::q8_0, out, in};
            ck(cc::dense_rows(dw, d_x.as<float>(), d_y_fp32.as<float>(), 1U, nullptr, nullptr, cc::DenseArith::fp32),
               "q8_a8 ref fp32");
            ck(cuda_q8a8::launch_quantize_a8(d_x.as<float>(), 1U, in / 32U, in, d_codes.as<std::int8_t>(),
                                             d_deltas.as<float>(), nullptr, in, nullptr),
               "quantize_a8");
            ck(cuda_q8a8::launch_packed_q8_a8({d_w.as<std::uint8_t>(), row_bytes, 0U, out, out, 0U, in,
                                               d_codes.as<std::int8_t>(), d_deltas.as<float>(), 1U, in,
                                               d_y_a8.as<float>(), out, false},
                                              nullptr),
               "packed_q8_a8");
            ck(cudaDeviceSynchronize(), "q8_a8 sync");
            const auto st = compare_f32(d_y_fp32.download<float>(out), d_y_a8.download<float>(out));
            expect(st.cosine > 0.9999, std::string(label) + ": q8_0_a8 cosine failed (" + std::to_string(st.cosine) + ")");
            std::cout << "[PASS] q8_0_a8 (__dp4a) " << label << ": cosine=" << std::fixed << std::setprecision(7)
                      << st.cosine << " max_abs=" << std::scientific << std::setprecision(3) << st.max_abs
                      << " max_rel=" << st.max_rel << "\n" << std::fixed;
        };
        check_q8_a8(3072U, 1024U, "R=1 3072x1024");
        check_q8_a8(3072U, 1536U, "R=1 3072x1536");

        // Per-head k_b (H=32, head_out=512, head_in=192 -> 204 B/row non-16B-aligned, strided x_head_stride=256!)
        {
            constexpr std::uint32_t H = 32U, head_in = 192U, head_out = 512U, x_hstride = 256U;
            const std::size_t row_bytes = std::size_t{head_in / 32U} * 34U;  // 204 B
            const auto w_h = make_q8_0_matrix(std::size_t{H} * head_out, head_in, rng);
            std::vector<float> x_h(std::size_t{H} * x_hstride);
            for (float& v : x_h) v = strix::numeric::round_to_bf16(nd(rng));

            DevBuf d_w(w_h.size()), d_x(x_h.size() * 4ULL), d_codes(std::size_t{H} * head_in),
                d_deltas(std::size_t{H} * (head_in / 32U) * 4ULL),
                d_y_ref(std::size_t{H} * head_out * 4ULL), d_y_a8(std::size_t{H} * head_out * 4ULL);
            d_w.upload(w_h.data(), d_w.bytes);
            d_x.upload(x_h.data(), d_x.bytes);

            ck(cuda_mla::enqueue_head_q8_linear_f32(d_w.as<std::uint8_t>(), d_x.as<float>(), d_y_ref.as<float>(),
                                                    1U, H, head_in, head_out, H * x_hstride, x_hstride,
                                                    H * head_out, head_out, false, nullptr),
               "k_b ref head_q8");
            ck(cuda_q8a8::launch_quantize_a8(d_x.as<float>(), H, head_in / 32U, x_hstride,
                                             d_codes.as<std::int8_t>(), d_deltas.as<float>(), nullptr, head_in, nullptr),
               "k_b quantize_a8");
            ck(cuda_q8a8::launch_packed_q8_a8({d_w.as<std::uint8_t>(), row_bytes, 0U, H * head_out, head_out, 0U,
                                               head_in, d_codes.as<std::int8_t>(), d_deltas.as<float>(), 1U,
                                               H * head_in, d_y_a8.as<float>(), H * head_out, false},
                                              nullptr),
               "k_b packed_q8_a8");
            ck(cudaDeviceSynchronize(), "k_b sync");
            const auto st = compare_f32(d_y_ref.download<float>(std::size_t{H} * head_out),
                                        d_y_a8.download<float>(std::size_t{H} * head_out));
            expect(st.cosine > 0.9999, "k_b q8_0_a8 cosine failed (" + std::to_string(st.cosine) + ")");
            std::cout << "[PASS] q8_0_a8 (__dp4a) R=1 k_b (H=32, 512x192, 204B/row): cosine=" << std::fixed
                      << std::setprecision(7) << st.cosine << " max_abs=" << std::scientific << std::setprecision(3)
                      << st.max_abs << " max_rel=" << st.max_rel << "\n" << std::fixed;
        }

        // Per-head v_b (H=32, head_out=256, head_in=512 -> 544 B/row)
        {
            constexpr std::uint32_t H = 32U, head_in = 512U, head_out = 256U;
            const std::size_t row_bytes = std::size_t{head_in / 32U} * 34U;  // 544 B
            const auto w_h = make_q8_0_matrix(std::size_t{H} * head_out, head_in, rng);
            std::vector<float> x_h(std::size_t{H} * head_in);
            for (float& v : x_h) v = strix::numeric::round_to_bf16(nd(rng));

            DevBuf d_w(w_h.size()), d_x(x_h.size() * 4ULL), d_codes(std::size_t{H} * head_in),
                d_deltas(std::size_t{H} * (head_in / 32U) * 4ULL),
                d_y_ref(std::size_t{H} * head_out * 4ULL), d_y_a8(std::size_t{H} * head_out * 4ULL);
            d_w.upload(w_h.data(), d_w.bytes);
            d_x.upload(x_h.data(), d_x.bytes);

            ck(cuda_mla::enqueue_head_q8_linear_f32(d_w.as<std::uint8_t>(), d_x.as<float>(), d_y_ref.as<float>(),
                                                    1U, H, head_in, head_out, H * head_in, head_in,
                                                    H * head_out, head_out, false, nullptr),
               "v_b ref head_q8");
            ck(cuda_q8a8::launch_quantize_a8(d_x.as<float>(), H, head_in / 32U, head_in,
                                             d_codes.as<std::int8_t>(), d_deltas.as<float>(), nullptr, head_in, nullptr),
               "v_b quantize_a8");
            ck(cuda_q8a8::launch_packed_q8_a8({d_w.as<std::uint8_t>(), row_bytes, 0U, H * head_out, head_out, 0U,
                                               head_in, d_codes.as<std::int8_t>(), d_deltas.as<float>(), 1U,
                                               H * head_in, d_y_a8.as<float>(), H * head_out, false},
                                              nullptr),
               "v_b packed_q8_a8");
            ck(cudaDeviceSynchronize(), "v_b sync");
            const auto st = compare_f32(d_y_ref.download<float>(std::size_t{H} * head_out),
                                        d_y_a8.download<float>(std::size_t{H} * head_out));
            expect(st.cosine > 0.9999, "v_b q8_0_a8 cosine failed (" + std::to_string(st.cosine) + ")");
            std::cout << "[PASS] q8_0_a8 (__dp4a) R=1 v_b (H=32, 256x512, 544B/row): cosine=" << std::fixed
                      << std::setprecision(7) << st.cosine << " max_abs=" << std::scientific << std::setprecision(3)
                      << st.max_abs << " max_rel=" << st.max_rel << "\n" << std::fixed;
        }
    }
}

// ============================================================================================================
// Test 7 (Wave-A): MLA ops parity (q8_linear_f32_multi, head_q8_linear_f32, mla_attention dense / SWA / sparse)
// ============================================================================================================

std::vector<std::uint8_t> make_q8_blocks(std::size_t rows, std::size_t cols, std::mt19937& rng) {
    const std::size_t nb = cols / 32U;
    const std::size_t stride = nb * 34U;
    std::vector<std::uint8_t> out(rows * stride);
    std::uniform_real_distribution<float> sd(0.004F, 0.03F);
    std::uniform_int_distribution<int> qd(-127, 127);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < nb; ++b) {
            std::uint8_t* bp = out.data() + r * stride + b * 34U;
            std::uint16_t db = 0U;
            strix::weight::ieee_half::encode_finite(((r + b) % 13U == 0U) ? -sd(rng) : sd(rng), db);
            bp[0] = static_cast<std::uint8_t>(db & 0xFFU);
            bp[1] = static_cast<std::uint8_t>(db >> 8U);
            for (std::size_t j = 0; j < 32U; ++j) {
                bp[2U + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qd(rng)));
            }
        }
    }
    return out;
}

float ref_q8_dot(const std::uint8_t* wrow, const float* x, std::uint32_t cols) {
    const std::uint32_t nb = cols / 32U;
    double total = 0.0;
    for (std::uint32_t b = 0; b < nb; ++b) {
        const std::uint8_t* bp = wrow + std::size_t{b} * 34U;
        const std::uint16_t db = static_cast<std::uint16_t>(bp[0]) | (static_cast<std::uint16_t>(bp[1]) << 8U);
        const double d = static_cast<double>(strix::weight::ieee_half::decode(db));
        double s = 0.0;
        for (std::uint32_t j = 0; j < 32U; ++j) {
            s += static_cast<double>(static_cast<std::int8_t>(bp[2U + j])) * static_cast<double>(x[b * 32U + j]);
        }
        total += d * s;
    }
    return static_cast<float>(total);
}

void test_mla_ops_parity(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0F, 0.8F);

    // 6A: q8_linear_f32_multi (Aligned16 single-chunk, Aligned16 multi-chunk multi-desc, and unaligned partial-CTA)
    {
        auto check_q8_multi = [&](std::uint32_t in_cols, std::uint32_t out0, std::uint32_t out1,
                                  std::uint32_t R, bool with_bias, bool round_bf16, const char* label) {
            const auto w0 = make_q8_blocks(out0, in_cols, rng);
            const auto w1 = (out1 > 0U) ? make_q8_blocks(out1, in_cols, rng) : std::vector<std::uint8_t>{};
            std::vector<float> x(std::size_t{R} * in_cols), b0(out0), b1(out1);
            for (float& v : x) v = nd(rng);
            for (float& v : b0) v = nd(rng) * 0.25F;
            for (float& v : b1) v = nd(rng) * 0.25F;

            const std::size_t stride = (in_cols / 32U) * 34U;
            std::vector<float> ref0(std::size_t{R} * out0), ref1(std::size_t{R} * out1);
            for (std::uint32_t r = 0; r < R; ++r) {
                for (std::uint32_t o = 0; o < out0; ++o) {
                    float v = ref_q8_dot(w0.data() + o * stride, x.data() + std::size_t{r} * in_cols, in_cols);
                    if (with_bias) v += b0[o];
                    if (round_bf16) v = strix::numeric::round_to_bf16(v);
                    ref0[std::size_t{r} * out0 + o] = v;
                }
                for (std::uint32_t o = 0; o < out1; ++o) {
                    float v = ref_q8_dot(w1.data() + o * stride, x.data() + std::size_t{r} * in_cols, in_cols);
                    if (with_bias) v += b1[o];
                    if (round_bf16) v = strix::numeric::round_to_bf16(v);
                    ref1[std::size_t{r} * out1 + o] = v;
                }
            }

            DevBuf d_w0(w0.size()), d_w1(w1.size()), d_x(x.size() * 4ULL),
                d_b0(b0.size() * 4ULL), d_b1(b1.size() * 4ULL),
                d_y0(ref0.size() * 4ULL), d_y1(ref1.size() * 4ULL);
            d_w0.upload(w0.data(), w0.size());
            if (!w1.empty()) d_w1.upload(w1.data(), w1.size());
            d_x.upload(x.data(), d_x.bytes);
            if (with_bias) {
                d_b0.upload(b0.data(), d_b0.bytes);
                if (out1 > 0U) d_b1.upload(b1.data(), d_b1.bytes);
            }

            cuda_mla::Q8MultiDesc desc{};
            desc.w[0] = d_w0.as<std::uint8_t>();
            desc.bias[0] = with_bias ? d_b0.as<float>() : nullptr;
            desc.y[0] = d_y0.as<float>();
            desc.out[0] = out0;
            desc.n = 1U;
            if (out1 > 0U) {
                desc.w[1] = d_w1.as<std::uint8_t>();
                desc.bias[1] = with_bias ? d_b1.as<float>() : nullptr;
                desc.y[1] = d_y1.as<float>();
                desc.out[1] = out1;
                desc.n = 2U;
            }
            desc.round_bf16 = round_bf16;

            ck(cuda_mla::enqueue_q8_linear_f32_multi(desc, d_x.as<float>(), in_cols, R), label);
            ck(cudaDeviceSynchronize(), label);
            const auto got0 = d_y0.download<float>(ref0.size());
            const auto p0 = compare_f32(ref0, got0);
            expect(p0.cosine > 0.999999, std::string(label) + ": seg0 cosine failed");

            std::size_t r1_diffs = 0U;
            if (R > 1U) {
                DevBuf d_y0_r1(out0 * 4ULL), d_y1_r1(out1 * 4ULL);
                for (std::uint32_t r = 0; r < R; ++r) {
                    auto dr = desc;
                    dr.y[0] = d_y0_r1.as<float>();
                    if (out1 > 0U) dr.y[1] = d_y1_r1.as<float>();
                    ck(cuda_mla::enqueue_q8_linear_f32_multi(dr, d_x.as<float>() + std::size_t{r} * in_cols, in_cols, 1U),
                       "q8 multi r1 check");
                    ck(cudaDeviceSynchronize(), "q8 multi r1 sync");
                    const auto row0 = d_y0_r1.download<float>(out0);
                    r1_diffs += compare_f32(row0, std::span(got0).subspan(std::size_t{r} * out0, out0)).bit_diffs;
                }
                expect(r1_diffs == 0U, std::string(label) + ": R>1 vs R=1 bit_diffs=" + std::to_string(r1_diffs));
            }
            if (out1 > 0U) {
                const auto got1 = d_y1.download<float>(ref1.size());
                const auto p1 = compare_f32(ref1, got1);
                expect(p1.cosine > 0.999999, std::string(label) + ": seg1 cosine failed");
            }
            // Use the production cache packer and independent output buffers for bitwise comparison.
            DevBuf codes(cuda_q8a8::q8_split_code_bytes(out0 + out1, in_cols)),
                scales(cuda_q8a8::q8_split_scale_count(out0 + out1, in_cols) * sizeof(std::uint16_t)),
                result((ref0.size() + ref1.size()) * sizeof(float));
            cuda_mla::Q8SplitMultiDesc split{};
            split.n = desc.n;
            split.round_bf16 = round_bf16;
            for (std::uint32_t i = 0; i < desc.n; ++i) {
                const std::size_t offset = std::size_t{i} * out0;
                auto* c = codes.as<std::int8_t>() + offset * in_cols;
                auto* s = scales.as<std::uint16_t>() + offset * (in_cols / 32U);
                ck(cuda_q8a8::launch_q8_0_split_pack(desc.w[i], stride, desc.out[i], in_cols, c, s, nullptr), label);
                split.w[i] = {c, s};
                split.bias[i] = desc.bias[i];
                split.out[i] = desc.out[i];
                split.y[i] = result.as<float>() + offset * R;
            }
            if (split.n == 1U) {
                ck(cuda_mla::enqueue_q8_linear_f32(split.w[0], d_x.as<float>(), split.y[0], in_cols,
                                                   out0, R, split.bias[0], round_bf16), label);
            } else {
                ck(cuda_mla::enqueue_q8_linear_f32_multi(split, d_x.as<float>(), in_cols, R), label);
            }
            const auto actual = result.download<float>(ref0.size() + ref1.size());
            expect(std::memcmp(actual.data(), got0.data(), d_y0.bytes) == 0, std::string(label) + ": split seg0");
            if (out1 > 0U) {
                const auto got1 = d_y1.download<float>(ref1.size());
                expect(std::memcmp(actual.data() + got0.size(), got1.data(), d_y1.bytes) == 0,
                       std::string(label) + ": split seg1");
            }
            std::cout << "[PASS] " << label << ": cosine=" << std::setprecision(9) << p0.cosine
                      << " r_vs_r1_diffs=" << r1_diffs << "\n" << std::fixed;
        };

        check_q8_multi(1024U, 256U, 0U, 1U, false, false, "q8_linear_multi aligned16 1-chunk (1024->256, R=1)");
        check_q8_multi(1536U, 512U, 256U, 4U, true, true, "q8_linear_multi aligned16 2-seg (1536->512+256, R=4)");
        check_q8_multi(3072U, 389U, 131U, 8U, true, false, "q8_linear_multi aligned16 partial-CTA (3072->389+131, R=8)");
        check_q8_multi(576U, 133U, 0U, 5U, false, false, "q8_linear_multi unaligned (576->133, R=5)");
        for (std::uint32_t r = 1U; r <= 8U; ++r) {
            const auto label = "q8 split pipeline refill + tail R=" + std::to_string(r);
            check_q8_multi(3104U, 7U, 6U, r, true, false, label.c_str());
            check_q8_multi(256U, 9U, 0U, r, false, true, label.c_str());
        }
    }

    // 6B: head_q8_linear_f32 (k_b 192->512 strided, v_b 512->192, and multi-chunk unaligned 640->37)
    {
        auto check_head_q8 = [&](std::uint32_t R, std::uint32_t H, std::uint32_t hin, std::uint32_t hout,
                                 std::uint32_t x_hstride, std::uint32_t y_hstride, bool round_bf16, const char* label) {
            const std::uint32_t x_rstride = H * x_hstride;
            const std::uint32_t y_rstride = H * y_hstride;
            const auto w = make_q8_blocks(std::size_t{H} * hout, hin, rng);
            std::vector<float> x(std::size_t{R} * x_rstride);
            for (float& v : x) v = nd(rng);

            const std::size_t stride = (hin / 32U) * 34U;
            std::vector<float> ref(std::size_t{R} * y_rstride, 0.0F);
            for (std::uint32_t r = 0; r < R; ++r) {
                for (std::uint32_t h = 0; h < H; ++h) {
                    const float* xh = x.data() + std::size_t{r} * x_rstride + std::size_t{h} * x_hstride;
                    for (std::uint32_t o = 0; o < hout; ++o) {
                        float v = ref_q8_dot(w.data() + (std::size_t{h} * hout + o) * stride, xh, hin);
                        if (round_bf16) v = strix::numeric::round_to_bf16(v);
                        ref[std::size_t{r} * y_rstride + std::size_t{h} * y_hstride + o] = v;
                    }
                }
            }

            DevBuf d_w(w.size()), d_x(x.size() * 4ULL), d_y(ref.size() * 4ULL);
            d_w.upload(w.data(), w.size());
            d_x.upload(x.data(), d_x.bytes);
            ck(cuda_mla::enqueue_head_q8_linear_f32(d_w.as<std::uint8_t>(), d_x.as<float>(), d_y.as<float>(),
                                                    R, H, hin, hout, x_rstride, x_hstride, y_rstride, y_hstride,
                                                    round_bf16),
               label);
            ck(cudaDeviceSynchronize(), label);
            const auto got = d_y.download<float>(ref.size());
            const auto ps = compare_f32(ref, got);
            expect(ps.cosine > 0.999999, std::string(label) + ": cosine failed");

            std::size_t r1_diffs = 0U;
            if (R > 1U) {
                DevBuf d_y1(std::size_t{y_rstride} * 4ULL);
                for (std::uint32_t r = 0; r < R; ++r) {
                    ck(cuda_mla::enqueue_head_q8_linear_f32(d_w.as<std::uint8_t>(),
                                                            d_x.as<float>() + std::size_t{r} * x_rstride,
                                                            d_y1.as<float>(), 1U, H, hin, hout,
                                                            x_rstride, x_hstride, y_rstride, y_hstride, round_bf16),
                       "head_q8 r1");
                    ck(cudaDeviceSynchronize(), "head_q8 r1 sync");
                    const auto row = d_y1.download<float>(y_rstride);
                    r1_diffs += compare_f32(row, std::span(got).subspan(std::size_t{r} * y_rstride, y_rstride)).bit_diffs;
                }
                expect(r1_diffs == 0U, std::string(label) + ": R>1 vs R=1 bit_diffs=" + std::to_string(r1_diffs));
            }
            std::cout << "[PASS] " << label << ": cosine=" << std::setprecision(9) << ps.cosine
                      << " r_vs_r1_diffs=" << r1_diffs << "\n" << std::fixed;
        };

        check_head_q8(8U, 16U, 192U, 512U, 256U, 512U, false, "head_q8 k_b (H=16, 192->512, R=8)");
        check_head_q8(8U, 16U, 512U, 192U, 512U, 192U, true, "head_q8 v_b (H=16, 512->192, R=8)");
        check_head_q8(3U, 5U, 640U, 37U, 640U, 37U, false, "head_q8 multi-chunk tail (H=5, 640->37, R=3)");
    }

    // 6C: mla_attention parity (dense causal, sliding window ring, shared_sparse_list, per-row sparse)
    {
        constexpr std::uint32_t kLat = 512U, kRow = 576U;
        auto check_mla = [&](std::uint32_t R, std::uint32_t H, std::uint32_t pos0, std::uint32_t window,
                             std::uint32_t cache_slots, bool use_sparse, bool shared_sparse,
                             std::uint32_t sparse_cnt, const char* label) {
            std::vector<std::uint16_t> qt(std::size_t{R} * H * kRow);
            std::vector<std::uint16_t> latent(std::size_t{cache_slots} * kRow);
            std::vector<float> sinks(H);
            for (auto& v : qt) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.5F);
            for (auto& v : latent) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.5F);
            for (float& s : sinks) s = nd(rng) * 0.5F;

            const std::uint32_t list_stride = 256U;
            std::vector<std::uint32_t> sp_lists(use_sparse ? std::size_t{shared_sparse ? 1U : R} * list_stride : 0U, 0U);
            std::vector<std::uint32_t> sp_counts(use_sparse ? (shared_sparse ? 1U : R) : 0U, sparse_cnt);
            if (use_sparse) {
                for (std::uint32_t rr = 0; rr < (shared_sparse ? 1U : R); ++rr) {
                    const std::uint32_t cnt = shared_sparse ? sparse_cnt : (sparse_cnt - rr);
                    sp_counts[rr] = cnt;
                    for (std::uint32_t i = 0; i < cnt; ++i) {
                        sp_lists[std::size_t{rr} * list_stride + i] = (i * 3U + rr) % pos0;
                    }
                }
            }

            const float scale = 0.0625F;
            const std::uint32_t ring_mask = (window != 0U) ? (cache_slots - 1U) : 0U;

            // CPU FP64 reference
            std::vector<float> ref(std::size_t{R} * H * kLat, 0.0F);
            for (std::uint32_t r = 0; r < R; ++r) {
                std::vector<std::uint32_t> slots;
                if (use_sparse) {
                    if (shared_sparse) {
                        for (std::uint32_t i = 0; i < sp_counts[0]; ++i) slots.push_back(sp_lists[i]);
                        for (std::uint32_t i = 0; i <= r; ++i) slots.push_back(pos0 + i);
                    } else {
                        for (std::uint32_t i = 0; i < sp_counts[r]; ++i)
                            slots.push_back(sp_lists[std::size_t{r} * list_stride + i]);
                    }
                } else if (window != 0U) {
                    const std::uint32_t pos = pos0 + r;
                    const std::uint32_t wb = (pos + 1U > window) ? (pos + 1U - window) : 0U;
                    for (std::uint32_t t = wb; t <= pos; ++t) slots.push_back(t & ring_mask);
                } else {
                    for (std::uint32_t t = 0; t <= pos0 + r; ++t) slots.push_back(t);
                }
                for (std::uint32_t h = 0; h < H; ++h) {
                    const std::uint16_t* qh = qt.data() + (std::size_t{r} * H + h) * kRow;
                    std::vector<double> scores(slots.size());
                    double m = static_cast<double>(sinks[h]);
                    for (std::size_t s = 0; s < slots.size(); ++s) {
                        const std::uint16_t* kh = latent.data() + std::size_t{slots[s]} * kRow;
                        double dot = 0.0;
                        for (std::uint32_t d = 0; d < kRow; ++d) {
                            const float qf = std::bit_cast<float>(static_cast<std::uint32_t>(qh[d]) << 16U);
                            const float kf = std::bit_cast<float>(static_cast<std::uint32_t>(kh[d]) << 16U);
                            dot += static_cast<double>(qf) * static_cast<double>(kf);
                        }
                        scores[s] = dot * static_cast<double>(scale);
                        if (scores[s] > m) m = scores[s];
                    }
                    double l = std::exp(static_cast<double>(sinks[h]) - m);
                    std::vector<double> acc(kLat, 0.0);
                    for (std::size_t s = 0; s < slots.size(); ++s) {
                        const double p = std::exp(scores[s] - m);
                        l += p;
                        const std::uint16_t* kh = latent.data() + std::size_t{slots[s]} * kRow;
                        for (std::uint32_t d = 0; d < kLat; ++d) {
                            const float vf = std::bit_cast<float>(static_cast<std::uint32_t>(kh[d]) << 16U);
                            acc[d] += p * static_cast<double>(vf);
                        }
                    }
                    float* dst = ref.data() + (std::size_t{r} * H + h) * kLat;
                    for (std::uint32_t d = 0; d < kLat; ++d) dst[d] = static_cast<float>(acc[d] / l);
                }
            }

            constexpr std::uint32_t kMaxSplits = 16U;
            DevBuf d_qt(qt.size() * 2ULL), d_lat(latent.size() * 2ULL), d_sinks(H * 4ULL),
                d_out(ref.size() * 4ULL),
                d_sm(std::size_t{R} * H * kMaxSplits * 4ULL),
                d_sl(std::size_t{R} * H * kMaxSplits * 4ULL),
                d_so(std::size_t{R} * H * kMaxSplits * kLat * 4ULL),
                d_spl(std::max<std::size_t>(1U, sp_lists.size()) * 4ULL),
                d_spc(std::max<std::size_t>(1U, sp_counts.size()) * 4ULL);
            d_qt.upload(qt.data(), d_qt.bytes);
            d_lat.upload(latent.data(), d_lat.bytes);
            d_sinks.upload(sinks.data(), d_sinks.bytes);
            if (use_sparse) {
                d_spl.upload(sp_lists.data(), sp_lists.size() * 4ULL);
                d_spc.upload(sp_counts.data(), sp_counts.size() * 4ULL);
            }

            cuda_mla::MlaAttentionParams ap{};
            ap.qt = d_qt.as<std::uint16_t>();
            ap.latent = d_lat.as<std::uint16_t>();
            ap.sinks = d_sinks.as<float>();
            ap.out = d_out.as<float>();
            ap.split_m = d_sm.as<float>();
            ap.split_l = d_sl.as<float>();
            ap.split_o = d_so.as<float>();
            ap.sparse_lists = use_sparse ? d_spl.as<std::uint32_t>() : nullptr;
            ap.sparse_counts = use_sparse ? d_spc.as<std::uint32_t>() : nullptr;
            ap.list_stride = list_stride;
            ap.rows = R;
            ap.heads = H;
            ap.pos0 = pos0;
            ap.window = window;
            ap.ring_mask = ring_mask;
            ap.max_splits = kMaxSplits;
            ap.scale = scale;
            ap.shared_sparse_list = shared_sparse;

            ck(cuda_mla::enqueue_mla_attention(ap), label);
            ck(cudaDeviceSynchronize(), label);
            const auto got = d_out.download<float>(ref.size());
            const auto ps = compare_f32(ref, got);
            expect(ps.cosine > 0.999999 && ps.max_abs < 2e-5,
                   std::string(label) + ": parity failed (cos=" + std::to_string(ps.cosine) +
                       " max_abs=" + std::to_string(ps.max_abs) + ")");
            std::cout << "[PASS] " << label << ": cosine=" << std::setprecision(9) << ps.cosine
                      << " max_abs=" << std::scientific << ps.max_abs << "\n" << std::fixed;
        };

        check_mla(4U, 32U, 20U, 0U, 256U, false, false, 0U, "mla_attn dense 1-split (H=32, pos0=20, R=4)");
        check_mla(8U, 32U, 150U, 0U, 256U, false, false, 0U, "mla_attn dense multi-split (H=32, pos0=150, R=8)");
        check_mla(2U, 64U, 100U, 64U, 64U, false, false, 0U, "mla_attn SWA ring (H=64, win=64, pos0=100, R=2)");
        check_mla(8U, 64U, 100U, 64U, 64U, false, false, 0U, "mla_attn SWA ring (H=64, win=64, pos0=100, R=8)");
        check_mla(7U, 32U, 200U, 0U, 256U, true, true, 140U, "mla_attn shared_sparse DFly2 (H=32, cnt=140, R=7)");
        check_mla(4U, 32U, 200U, 0U, 256U, true, false, 140U, "mla_attn per-row sparse (H=32, cnt=140, R=4)");
    }

    // 7A-FlashMLA: BF16 Tensor Core Multi-Query FlashMLA Prefill (fast_flash_prefill=true)
    // Covers causal dense, SWA ring wraparound, wrap-boundary crossing, partial query/KV tails,
    // odd head counts, extreme learnable sinks, and d_pos0 CUDA Graph capture & replay.
    {
        constexpr std::uint32_t kLat = 512U, kRow = 576U;
        auto check_flash = [&](std::uint32_t R, std::uint32_t H, std::uint32_t pos0, std::uint32_t window,
                               std::uint32_t cache_slots, bool extreme_sinks, const char* label) {
            std::vector<std::uint16_t> qt(std::size_t{R} * H * kRow);
            std::vector<std::uint16_t> latent(std::size_t{cache_slots} * kRow);
            std::vector<float> sinks(H);
            for (auto& v : qt) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 1.2F);
            for (auto& v : latent) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 1.2F);
            for (std::uint32_t h = 0; h < H; ++h) {
                if (extreme_sinks) {
                    sinks[h] = (h % 3U == 0U) ? 4.5F : ((h % 3U == 1U) ? -6.0F : (nd(rng) * 0.8F));
                } else {
                    sinks[h] = nd(rng) * 0.5F;
                }
            }
            const float scale = 0.0625F;
            const std::uint32_t ring_mask = (window != 0U) ? (cache_slots - 1U) : 0U;

            // CPU FP64 reference over all R rows x H heads (plus BF16-P reference matching Tensor Core P rounding).
            std::vector<float> ref(std::size_t{R} * H * kLat, 0.0F);
            std::vector<float> ref_bf16p(std::size_t{R} * H * kLat, 0.0F);
            for (std::uint32_t r = 0; r < R; ++r) {
                const std::uint32_t pos = pos0 + r;
                const std::uint32_t wb = (window != 0U && pos + 1U > window) ? (pos + 1U - window) : 0U;
                const std::uint32_t cnt = pos + 1U - wb;
                for (std::uint32_t h = 0; h < H; ++h) {
                    const std::uint16_t* qh = qt.data() + (std::size_t{r} * H + h) * kRow;
                    std::vector<double> scores(cnt);
                    double m = static_cast<double>(sinks[h]);
                    for (std::uint32_t s = 0; s < cnt; ++s) {
                        const std::uint32_t tk = wb + s;
                        const std::uint32_t slot = (window != 0U) ? (tk & ring_mask) : tk;
                        const std::uint16_t* kh = latent.data() + std::size_t{slot} * kRow;
                        double dot = 0.0;
                        for (std::uint32_t d = 0; d < kRow; ++d) {
                            const float qf = std::bit_cast<float>(static_cast<std::uint32_t>(qh[d]) << 16U);
                            const float kf = std::bit_cast<float>(static_cast<std::uint32_t>(kh[d]) << 16U);
                            dot += static_cast<double>(qf) * static_cast<double>(kf);
                        }
                        scores[s] = dot * static_cast<double>(scale);
                        if (scores[s] > m) m = scores[s];
                    }
                    double l = std::exp(static_cast<double>(sinks[h]) - m);
                    std::vector<double> acc(kLat, 0.0);
                    std::vector<double> acc_bf(kLat, 0.0);
                    for (std::uint32_t s = 0; s < cnt; ++s) {
                        const double p = std::exp(scores[s] - m);
                        const double p_bf = static_cast<double>(strix::numeric::round_to_bf16(static_cast<float>(p)));
                        l += p;
                        const std::uint32_t tk = wb + s;
                        const std::uint32_t slot = (window != 0U) ? (tk & ring_mask) : tk;
                        const std::uint16_t* kh = latent.data() + std::size_t{slot} * kRow;
                        for (std::uint32_t d = 0; d < kLat; ++d) {
                            const float vf = std::bit_cast<float>(static_cast<std::uint32_t>(kh[d]) << 16U);
                            acc[d] += p * static_cast<double>(vf);
                            acc_bf[d] += p_bf * static_cast<double>(vf);
                        }
                    }
                    float* dst = ref.data() + (std::size_t{r} * H + h) * kLat;
                    float* dst_bf = ref_bf16p.data() + (std::size_t{r} * H + h) * kLat;
                    for (std::uint32_t d = 0; d < kLat; ++d) {
                        dst[d] = static_cast<float>(acc[d] / l);
                        dst_bf[d] = static_cast<float>(acc_bf[d] / l);
                    }
                }
            }

            DevBuf d_qt(qt.size() * 2ULL), d_lat(latent.size() * 2ULL), d_sinks(H * 4ULL),
                d_out(ref.size() * 4ULL);
            d_qt.upload(qt.data(), d_qt.bytes);
            d_lat.upload(latent.data(), d_lat.bytes);
            d_sinks.upload(sinks.data(), d_sinks.bytes);

            cuda_mla::MlaAttentionParams ap{};
            ap.qt = d_qt.as<std::uint16_t>();
            ap.latent = d_lat.as<std::uint16_t>();
            ap.sinks = d_sinks.as<float>();
            ap.out = d_out.as<float>();
            ap.rows = R;
            ap.heads = H;
            ap.pos0 = pos0;
            ap.window = window;
            ap.ring_mask = ring_mask;
            ap.scale = scale;
            ap.fast_flash_prefill = true;

            ck(cuda_mla::enqueue_mla_attention(ap), label);
            ck(cudaDeviceSynchronize(), label);
            const auto got = d_out.download<float>(ref.size());
            const auto ps = compare_f32(ref, got);
            const auto ps_bf = compare_f32(ref_bf16p, got);
            expect(ps.cosine > 0.999999 && ps.max_abs < 5e-3 && ps_bf.cosine > 0.999999,
                   std::string(label) + ": FlashMLA parity failed (cos=" + std::to_string(ps.cosine) +
                       " cos_bf16p=" + std::to_string(ps_bf.cosine) +
                       " max_abs=" + std::to_string(ps.max_abs) + ")");
            std::cout << "[PASS] " << label << ": cosine=" << std::setprecision(9) << ps.cosine
                      << " (bf16p=" << ps_bf.cosine << ") max_abs=" << std::scientific << ps.max_abs << "\n"
                      << std::fixed;
        };

        check_flash(64U, 32U, 0U, 0U, 128U, false, "FlashMLA causal dense (H=32, pos0=0, R=64)");
        check_flash(100U, 32U, 73U, 0U, 256U, false, "FlashMLA causal partial-tail (H=32, pos0=73, R=100)");
        check_flash(96U, 64U, 100U, 64U, 64U, false, "FlashMLA SWA ring wrap (H=64, win=64, pos0=100, R=96)");
        check_flash(80U, 64U, 480U, 512U, 512U, true, "FlashMLA SWA cross-boundary + extreme sinks (H=64, win=512, pos0=480, R=80)");
        check_flash(37U, 13U, 19U, 0U, 128U, true, "FlashMLA odd-H partial-tail causal (H=13, pos0=19, R=37)");
        check_flash(37U, 13U, 41U, 32U, 32U, true, "FlashMLA odd-H partial-tail SWA ring (H=13, win=32, pos0=41, R=37)");

        // FlashMLA d_pos0 CUDA Graph capture & replay test (0 ULP vs eager scalar pos0 + cos > 0.999999 vs FP64 ref).
        {
            constexpr std::uint32_t kR = 64U, kH = 32U, kMaxCtx = 1152U, kWin = 512U;
            std::vector<std::uint16_t> qt(std::size_t{kR} * kH * kRow);
            std::vector<std::uint16_t> lat_dense(std::size_t{kMaxCtx} * kRow);
            std::vector<std::uint16_t> lat_swa(std::size_t{kWin} * kRow);
            std::vector<float> sinks(kH);
            for (auto& v : qt) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.5F);
            for (auto& v : lat_dense) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.5F);
            for (auto& v : lat_swa) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.5F);
            for (float& v : sinks) v = nd(rng) * 0.6F;

            DevBuf d_qt(qt.size() * 2ULL), d_lat_dense(lat_dense.size() * 2ULL), d_lat_swa(lat_swa.size() * 2ULL),
                d_sinks(kH * 4ULL), d_pos0(4ULL),
                d_od_g(std::size_t{kR} * kH * kLat * 4ULL), d_od_e(std::size_t{kR} * kH * kLat * 4ULL),
                d_os_g(std::size_t{kR} * kH * kLat * 4ULL), d_os_e(std::size_t{kR} * kH * kLat * 4ULL);
            d_qt.upload(qt.data(), d_qt.bytes);
            d_lat_dense.upload(lat_dense.data(), d_lat_dense.bytes);
            d_lat_swa.upload(lat_swa.data(), d_lat_swa.bytes);
            d_sinks.upload(sinks.data(), d_sinks.bytes);

            const std::uint32_t sentinel = 0xDEAD0002U;
            d_pos0.upload(&sentinel, 4ULL);

            cudaStream_t gs = nullptr;
            ck(cudaStreamCreate(&gs), "flash dpos0 stream");
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal), "flash dpos0 begin");
            {
                cuda_mla::MlaAttentionParams ap{};
                ap.qt = d_qt.as<std::uint16_t>();
                ap.latent = d_lat_dense.as<std::uint16_t>();
                ap.sinks = d_sinks.as<float>();
                ap.out = d_od_g.as<float>();
                ap.rows = kR;
                ap.heads = kH;
                ap.pos0 = 77777U;
                ap.window = 0U;
                ap.scale = 0.0625F;
                ap.d_pos0 = d_pos0.as<std::uint32_t>();
                ap.fast_flash_prefill = true;
                ck(cuda_mla::enqueue_mla_attention(ap, gs), "flash graph dense");

                ap.latent = d_lat_swa.as<std::uint16_t>();
                ap.out = d_os_g.as<float>();
                ap.window = kWin;
                ap.ring_mask = kWin - 1U;
                ck(cuda_mla::enqueue_mla_attention(ap, gs), "flash graph swa");
            }
            ck(cudaStreamEndCapture(gs, &g), "flash dpos0 end");
            ck(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0), "flash dpos0 inst");

            std::size_t total_diffs = 0;
            for (std::uint32_t pos0 : {0U, 17U, 480U, 520U, 1024U}) {
                d_pos0.upload(&pos0, 4ULL);
                ck(cudaGraphLaunch(ex, gs), "flash graph launch");
                ck(cudaStreamSynchronize(gs), "flash graph sync");

                cuda_mla::MlaAttentionParams ap{};
                ap.qt = d_qt.as<std::uint16_t>();
                ap.latent = d_lat_dense.as<std::uint16_t>();
                ap.sinks = d_sinks.as<float>();
                ap.out = d_od_e.as<float>();
                ap.rows = kR;
                ap.heads = kH;
                ap.pos0 = pos0;
                ap.window = 0U;
                ap.scale = 0.0625F;
                ap.fast_flash_prefill = true;
                ck(cuda_mla::enqueue_mla_attention(ap), "flash eager dense");

                ap.latent = d_lat_swa.as<std::uint16_t>();
                ap.out = d_os_e.as<float>();
                ap.window = kWin;
                ap.ring_mask = kWin - 1U;
                ck(cuda_mla::enqueue_mla_attention(ap), "flash eager swa");
                ck(cudaDeviceSynchronize(), "flash eager sync");

                const auto ps_d = compare_f32(d_od_e.download<float>(std::size_t{kR} * kH * kLat),
                                              d_od_g.download<float>(std::size_t{kR} * kH * kLat));
                const auto ps_s = compare_f32(d_os_e.download<float>(std::size_t{kR} * kH * kLat),
                                              d_os_g.download<float>(std::size_t{kR} * kH * kLat));
                total_diffs += ps_d.bit_diffs + ps_s.bit_diffs;
            }
            expect(total_diffs == 0U,
                   "FlashMLA d_pos0 CUDA Graph replay must be 0 ULP vs eager scalar pos0 (diffs=" +
                       std::to_string(total_diffs) + ")");
            std::cout << "[PASS] FlashMLA d_pos0 CUDA Graph replay (R=64, H=32, dense+SWA, 5 positions): bit_diffs="
                      << total_diffs << "\n";
            ck(cudaGraphExecDestroy(ex), "flash ex destroy");
            ck(cudaGraphDestroy(g), "flash g destroy");
            ck(cudaStreamDestroy(gs), "flash gs destroy");
        }

        // 7A-Opus5: Chunk-invariance across chunks of 512, 1024, 2048, and non-32-aligned odd splits (bit_diffs=0).
        // Simulates real ring-buffer streaming (ring = next_pow2(window + max_chunk) per schedule) and verifies
        // bit-identical outputs for Hy4.1 SWA (H=64, W=512, R=2048), multi-row CTA SWA (H=32 / H=48 / H=13),
        // and dense causal (H=32, W=0, R=2048), plus R=1..8 SWA 0-ULP invariance (fast_flash_prefill=true vs false).
        {
            auto next_pow2 = [](std::uint32_t v) -> std::uint32_t {
                std::uint32_t p = 1U;
                while (p < v) p <<= 1U;
                return p;
            };
            auto check_chunk_invariance = [&](std::uint32_t total_R, std::uint32_t H, std::uint32_t window,
                                              const std::vector<std::vector<std::uint32_t>>& schedules,
                                              const char* label) {
                std::vector<std::uint16_t> h_qt(std::size_t{total_R} * H * kRow);
                std::vector<std::uint16_t> h_lat_all(std::size_t{total_R} * kRow);
                std::vector<float> h_sinks(H);
                // Populate latent once with RNG, and derive qt deterministically so R=2048 H=64 init stays snappy.
                for (auto& v : h_lat_all) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.9F);
                const std::size_t seed_qt = std::min<std::size_t>(h_qt.size(), std::size_t{64U} * H * kRow);
                for (std::size_t i = 0; i < seed_qt; ++i) {
                    h_qt[i] = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.9F);
                }
                for (std::size_t i = seed_qt; i < h_qt.size(); ++i) {
                    h_qt[i] = h_qt[i - seed_qt] ^ static_cast<std::uint16_t>(((i >> 9U) & 7U) << 3U);
                }
                for (float& s : h_sinks) s = nd(rng) * 0.7F;

                DevBuf d_qt(h_qt.size() * 2ULL), d_sinks(H * 4ULL),
                    d_out(std::size_t{total_R} * H * kLat * 4ULL);
                d_qt.upload(h_qt.data(), d_qt.bytes);
                d_sinks.upload(h_sinks.data(), d_sinks.bytes);

                auto run_schedule = [&](const std::vector<std::uint32_t>& chunks) -> std::vector<float> {
                    std::uint32_t max_chunk = 0U;
                    for (std::uint32_t c : chunks) max_chunk = std::max(max_chunk, c);
                    const std::uint32_t cache_slots =
                        (window > 0U) ? next_pow2(window + max_chunk) : total_R;
                    const std::uint32_t ring_mask = (window > 0U) ? (cache_slots - 1U) : 0U;

                    // Pre-fill ring buffer with distinct non-zero pattern before streaming chunks to catch
                    // any accidental read of overwritten/unmasked prefix slots outside [kv_begin_raw, kv_end).
                    std::vector<std::uint16_t> h_ring(std::size_t{cache_slots} * kRow, 0x3F80U);
                    DevBuf d_lat(h_ring.size() * 2ULL);
                    d_lat.upload(h_ring.data(), d_lat.bytes);
                    ck(cudaMemset(d_out.ptr, 0, d_out.bytes), "chunk inv zero out");

                    std::uint32_t pos0 = 0U;
                    for (const std::uint32_t cr : chunks) {
                        // Stream this chunk's KV rows into the ring/linear cache before attention.
                        for (std::uint32_t r = 0U; r < cr; ++r) {
                            const std::uint32_t pos = pos0 + r;
                            const std::uint32_t slot = (window > 0U) ? (pos & ring_mask) : pos;
                            std::memcpy(h_ring.data() + std::size_t{slot} * kRow,
                                        h_lat_all.data() + std::size_t{pos} * kRow,
                                        kRow * sizeof(std::uint16_t));
                        }
                        d_lat.upload(h_ring.data(), d_lat.bytes);

                        cuda_mla::MlaAttentionParams ap{};
                        ap.qt = d_qt.as<std::uint16_t>() + std::size_t{pos0} * H * kRow;
                        ap.latent = d_lat.as<std::uint16_t>();
                        ap.sinks = d_sinks.as<float>();
                        ap.out = d_out.as<float>() + std::size_t{pos0} * H * kLat;
                        ap.rows = cr;
                        ap.heads = H;
                        ap.pos0 = pos0;
                        ap.window = window;
                        ap.ring_mask = ring_mask;
                        ap.scale = 0.0625F;
                        ap.fast_flash_prefill = true;
                        ck(cuda_mla::enqueue_mla_attention(ap), label);
                        pos0 += cr;
                    }
                    ck(cudaDeviceSynchronize(), label);
                    expect(pos0 == total_R, std::string(label) + ": schedule sum mismatch");
                    return d_out.download<float>(std::size_t{total_R} * H * kLat);
                };

                const auto ref_out = run_schedule(schedules[0]);
                std::size_t total_diffs = 0U;
                for (std::size_t si = 1U; si < schedules.size(); ++si) {
                    const auto got = run_schedule(schedules[si]);
                    const auto ps = compare_f32(ref_out, got);
                    total_diffs += ps.bit_diffs;
                    expect(ps.bit_diffs == 0U,
                           std::string(label) + ": schedule[" + std::to_string(si) + "] bit_diffs=" +
                               std::to_string(ps.bit_diffs) + " max_abs=" + std::to_string(ps.max_abs));
                }
                std::cout << (total_diffs == 0U ? "[PASS] " : "[FAIL] ") << label
                          << ": bit_diffs=" << total_diffs << "\n";
            };

            const std::vector<std::vector<std::uint32_t>> r2048_schedules = {
                {2048U},
                {1024U, 1024U},
                {512U, 512U, 512U, 512U},
                {37U, 500U, 513U, 487U, 511U},  // non-32-aligned + odd chunk boundaries
            };
            check_chunk_invariance(2048U, 64U, 512U, r2048_schedules,
                                   "FlashMLA chunk-invariance SWA (H=64, W=512, R=2048: 2048/1024/512/odd)");
            check_chunk_invariance(2048U, 32U, 512U, r2048_schedules,
                                   "FlashMLA chunk-invariance SWA (H=32, W=512, R=2048: 2048/1024/512/odd)");
            check_chunk_invariance(2048U, 48U, 512U,
                                   {{2048U}, {1024U, 1024U}, {512U, 512U, 512U, 512U}, {501U, 501U, 501U, 545U}},
                                   "FlashMLA chunk-invariance SWA (H=48, W=512, R=2048: 2048/1024/512/501)");
            check_chunk_invariance(512U, 13U, 64U,
                                   {{512U}, {256U, 256U}, {128U, 128U, 128U, 128U}, {53U, 199U, 260U}},
                                   "FlashMLA chunk-invariance SWA odd-H (H=13, W=64, R=512)");
            check_chunk_invariance(2048U, 32U, 0U, r2048_schedules,
                                   "FlashMLA chunk-invariance dense causal (H=32, W=0, R=2048: 2048/1024/512/odd)");

            // Verify R=1..8 SWA 0-ULP invariance (fast_flash_prefill=true stays on split-KV, 0-ULP vs false).
            for (std::uint32_t R : {1U, 4U, 8U}) {
                constexpr std::uint32_t H = 64U, kWin = 512U, kMaxSplits = 16U;
                std::vector<std::uint16_t> qt(std::size_t{R} * H * kRow);
                std::vector<std::uint16_t> lat(std::size_t{kWin} * kRow);
                std::vector<float> sinks(H, 0.25F);
                for (auto& v : qt) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.6F);
                for (auto& v : lat) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.6F);
                DevBuf d_qt(qt.size() * 2ULL), d_lat(lat.size() * 2ULL), d_sinks(H * 4ULL),
                    d_o0(std::size_t{R} * H * kLat * 4ULL), d_o1(std::size_t{R} * H * kLat * 4ULL),
                    d_sm(std::size_t{R} * H * kMaxSplits * 4ULL), d_sl(std::size_t{R} * H * kMaxSplits * 4ULL),
                    d_so(std::size_t{R} * H * kMaxSplits * kLat * 4ULL);
                d_qt.upload(qt.data(), d_qt.bytes);
                d_lat.upload(lat.data(), d_lat.bytes);
                d_sinks.upload(sinks.data(), d_sinks.bytes);

                cuda_mla::MlaAttentionParams ap{};
                ap.qt = d_qt.as<std::uint16_t>();
                ap.latent = d_lat.as<std::uint16_t>();
                ap.sinks = d_sinks.as<float>();
                ap.out = d_o0.as<float>();
                ap.split_m = d_sm.as<float>();
                ap.split_l = d_sl.as<float>();
                ap.split_o = d_so.as<float>();
                ap.rows = R;
                ap.heads = H;
                ap.pos0 = 520U;
                ap.window = kWin;
                ap.ring_mask = kWin - 1U;
                ap.max_splits = kMaxSplits;
                ap.scale = 0.0625F;
                ap.fast_flash_prefill = false;
                ck(cuda_mla::enqueue_mla_attention(ap), "r<=8 swa off");
                ap.out = d_o1.as<float>();
                ap.fast_flash_prefill = true;
                ck(cuda_mla::enqueue_mla_attention(ap), "r<=8 swa on");
                ck(cudaDeviceSynchronize(), "r<=8 swa sync");
                const auto diffs = compare_f32(d_o0.download<float>(std::size_t{R} * H * kLat),
                                               d_o1.download<float>(std::size_t{R} * H * kLat))
                                       .bit_diffs;
                expect(diffs == 0U, "R=" + std::to_string(R) + " SWA fast_flash_prefill must stay 0-ULP");
            }
            std::cout << "[PASS] FlashMLA SWA R=1,4,8 invariance (fast_flash_prefill=true vs false): bit_diffs=0\n";
        }
    }
}

// ============================================================================================================
// Test 7C (Opus #4): Sparse FlashMLA (pos=2048/8192/32768 + odd tails + d_pos0 graph + R=1..8 0-ULP)
//                    & Tiled 0-ULP Indexer Score Parity
// ============================================================================================================

__global__ __launch_bounds__(128) void legacy_scalar_indexer_score_kernel(
    const std::uint16_t* __restrict__ group_keys, const float* __restrict__ iq,
    const float* __restrict__ hw, std::uint32_t* __restrict__ score_keys,
    std::uint32_t pos0_arg, std::uint32_t pick_groups, std::uint32_t ratio, std::uint32_t group_cap,
    float head_scale, const std::uint32_t* __restrict__ d_pos0) {
    constexpr unsigned kIdxDim = 128U;
    constexpr unsigned kIdxHeads = 16U;
    const std::uint32_t r = blockIdx.y;
    const std::uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_arg;
    const std::uint32_t pos = pos0 + r;
    const std::uint32_t own = pos / ratio;
    if (own <= pick_groups || g >= own) return;

    const std::uint16_t* gk = group_keys + static_cast<std::size_t>(g) * kIdxDim;
    const float* qr = iq + static_cast<std::size_t>(r) * kIdxHeads * kIdxDim;
    const float* hwr = hw + static_cast<std::size_t>(r) * kIdxHeads;

    float key_f[kIdxDim];
#pragma unroll
    for (unsigned i = 0U; i < kIdxDim; ++i) {
        key_f[i] = __uint_as_float(static_cast<std::uint32_t>(__ldg(gk + i)) << 16U);
    }
    float total = 0.0F;
    for (unsigned h = 0U; h < kIdxHeads; ++h) {
        const float* qh = qr + static_cast<std::size_t>(h) * kIdxDim;
        float dot = 0.0F;
#pragma unroll
        for (unsigned i = 0U; i < kIdxDim; ++i) {
            dot = __fmaf_rn(qh[i], key_f[i], dot);
        }
        const float rel = (dot > 0.0F) ? dot : 0.0F;
        total = __fmaf_rn(hwr[h] * head_scale, rel, total);
    }
    score_keys[static_cast<std::size_t>(r) * group_cap + g] = ::strix::attn::group_indexer::score_key(total);
}

void test_sparse_flashmla_and_indexer_parity(std::mt19937& rng) {
    constexpr std::uint32_t kLat = 512U, kRow = 576U;
    std::normal_distribution<float> nd(0.0F, 0.7F);

    // 7C-1: Sparse FlashMLA parity across pos=2048, 8192, 32768 + odd tails, H=13/32/48/64, shared_sparse, empty cnt=0.
    {
        constexpr std::uint32_t kMaxCache = 32768U + 128U;
        std::vector<std::uint16_t> h_lat(std::size_t{kMaxCache} * kRow);
        for (std::size_t i = 0; i < 4096U * kRow; ++i) {
            h_lat[i] = strix::weight::scalar_float::bf16_encode(nd(rng) * 1.1F);
        }
        // Tile deterministically with row-dependent perturbation so every 32K slot is distinct and fast to init.
        for (std::uint32_t slot = 4096U; slot < kMaxCache; ++slot) {
            const std::uint32_t src_slot = (slot * 131U + 17U) & 4095U;
            std::memcpy(h_lat.data() + std::size_t{slot} * kRow,
                        h_lat.data() + std::size_t{src_slot} * kRow, kRow * sizeof(std::uint16_t));
            h_lat[std::size_t{slot} * kRow + (slot % kRow)] ^= 0x0010U;
        }
        DevBuf d_lat(h_lat.size() * 2ULL);
        d_lat.upload(h_lat.data(), d_lat.bytes);

        auto check_sparse_flash = [&](std::uint32_t R, std::uint32_t H, std::uint32_t pos0,
                                      std::uint32_t cnt_base, bool shared_sparse, bool extreme_sinks,
                                      bool inject_empty_row, const char* label) {
            const std::uint32_t list_stride = 2048U;
            std::vector<std::uint16_t> qt(std::size_t{R} * H * kRow);
            std::vector<float> sinks(H);
            for (auto& v : qt) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 1.1F);
            for (std::uint32_t h = 0; h < H; ++h) {
                if (extreme_sinks) {
                    sinks[h] = (h % 3U == 0U) ? 4.5F : ((h % 3U == 1U) ? -6.0F : (nd(rng) * 0.8F));
                } else {
                    sinks[h] = nd(rng) * 0.5F;
                }
            }
            const std::uint32_t num_lists = shared_sparse ? 1U : R;
            std::vector<std::uint32_t> sp_lists(std::size_t{num_lists} * list_stride, 0U);
            std::vector<std::uint32_t> sp_counts(num_lists, 0U);
            for (std::uint32_t rr = 0; rr < num_lists; ++rr) {
                std::uint32_t cnt = cnt_base;
                if (!shared_sparse) {
                    if (inject_empty_row && rr == R / 2U) {
                        cnt = 0U;
                    } else if (rr % 4U == 1U && cnt_base > 3U) {
                        cnt = cnt_base - 3U;
                    } else if (rr % 4U == 2U && cnt_base > 1U) {
                        cnt = cnt_base - 1U;
                    }
                }
                sp_counts[rr] = cnt;
                const std::uint32_t mod_pos = std::max<std::uint32_t>(1U, pos0 + rr);
                for (std::uint32_t i = 0; i < cnt; ++i) {
                    // Spread gathered slots across [0 .. pos0 + rr) including high 8K/32K slots.
                    const std::uint32_t g = i >> 2U;
                    const std::uint32_t sub = i & 3U;
                    const std::uint32_t slot = ((g * 17U + rr * 29U) % std::max<std::uint32_t>(1U, mod_pos / 4U)) * 4U + sub;
                    sp_lists[std::size_t{rr} * list_stride + i] = std::min(slot, kMaxCache - 1U);
                }
            }

            const float scale = 0.0625F;
            DevBuf d_qt(qt.size() * 2ULL), d_sinks(H * 4ULL),
                d_out_flash(std::size_t{R} * H * kLat * 4ULL),
                d_out_ref(std::size_t{R} * H * kLat * 4ULL),
                d_spl(sp_lists.size() * 4ULL), d_spc(sp_counts.size() * 4ULL);
            d_qt.upload(qt.data(), d_qt.bytes);
            d_sinks.upload(sinks.data(), d_sinks.bytes);
            d_spl.upload(sp_lists.data(), d_spl.bytes);
            d_spc.upload(sp_counts.data(), d_spc.bytes);

            cuda_mla::MlaAttentionParams ap{};
            ap.qt = d_qt.as<std::uint16_t>();
            ap.latent = d_lat.as<std::uint16_t>();
            ap.sinks = d_sinks.as<float>();
            ap.out = d_out_flash.as<float>();
            ap.sparse_lists = d_spl.as<std::uint32_t>();
            ap.sparse_counts = d_spc.as<std::uint32_t>();
            ap.list_stride = list_stride;
            ap.rows = R;
            ap.heads = H;
            ap.pos0 = pos0;
            ap.window = 0U;
            ap.scale = scale;
            ap.shared_sparse_list = shared_sparse;
            ap.fast_flash_prefill = true;

            ck(cuda_mla::enqueue_mla_attention(ap), label);
            auto ap_ref = ap;
            ap_ref.out = d_out_ref.as<float>();
            ap_ref.fast_flash_prefill = false;
            ck(cuda_mla::enqueue_mla_attention(ap_ref), "sparse ref scalar");
            ck(cudaDeviceSynchronize(), label);

            const auto got_flash = d_out_flash.download<float>(std::size_t{R} * H * kLat);
            const auto got_ref = d_out_ref.download<float>(std::size_t{R} * H * kLat);
            const auto ps_gpu = compare_f32(got_ref, got_flash);

            // Also verify sampled boundary/interior rows against independent CPU FP64 oracle.
            std::vector<std::uint32_t> probe_rows = {0U, 1U, R / 2U, R - 1U};
            std::vector<float> cpu_ref;
            std::vector<float> gpu_sub;
            cpu_ref.reserve(probe_rows.size() * H * kLat);
            gpu_sub.reserve(probe_rows.size() * H * kLat);
            for (const std::uint32_t r : probe_rows) {
                if (r >= R) continue;
                std::vector<std::uint32_t> slots;
                if (shared_sparse) {
                    for (std::uint32_t i = 0; i < sp_counts[0]; ++i) slots.push_back(sp_lists[i]);
                    for (std::uint32_t i = 0; i <= r; ++i) slots.push_back(pos0 + i);
                } else {
                    for (std::uint32_t i = 0; i < sp_counts[r]; ++i) {
                        slots.push_back(sp_lists[std::size_t{r} * list_stride + i]);
                    }
                }
                for (std::uint32_t h = 0; h < H; ++h) {
                    const std::uint16_t* qh = qt.data() + (std::size_t{r} * H + h) * kRow;
                    std::vector<double> scores(slots.size());
                    double m = static_cast<double>(sinks[h]);
                    for (std::size_t s = 0; s < slots.size(); ++s) {
                        const std::uint16_t* kh = h_lat.data() + std::size_t{slots[s]} * kRow;
                        double dot = 0.0;
                        for (std::uint32_t d = 0; d < kRow; ++d) {
                            const float qf = std::bit_cast<float>(static_cast<std::uint32_t>(qh[d]) << 16U);
                            const float kf = std::bit_cast<float>(static_cast<std::uint32_t>(kh[d]) << 16U);
                            dot += static_cast<double>(qf) * static_cast<double>(kf);
                        }
                        scores[s] = dot * static_cast<double>(scale);
                        if (scores[s] > m) m = scores[s];
                    }
                    double l = std::exp(static_cast<double>(sinks[h]) - m);
                    std::vector<double> acc(kLat, 0.0);
                    for (std::size_t s = 0; s < slots.size(); ++s) {
                        const double p = std::exp(scores[s] - m);
                        l += p;
                        const std::uint16_t* kh = h_lat.data() + std::size_t{slots[s]} * kRow;
                        for (std::uint32_t d = 0; d < kLat; ++d) {
                            const float vf = std::bit_cast<float>(static_cast<std::uint32_t>(kh[d]) << 16U);
                            acc[d] += p * static_cast<double>(vf);
                        }
                    }
                    const float* gptr = got_flash.data() + (std::size_t{r} * H + h) * kLat;
                    for (std::uint32_t d = 0; d < kLat; ++d) {
                        cpu_ref.push_back(static_cast<float>(acc[d] / l));
                        gpu_sub.push_back(gptr[d]);
                    }
                }
            }
            const auto ps_cpu = compare_f32(cpu_ref, gpu_sub);
            expect(ps_gpu.cosine > 0.999998 && ps_gpu.max_abs < 5e-3 &&
                       ps_cpu.cosine > 0.999998 && ps_cpu.max_abs < 5e-3,
                   std::string(label) + ": Sparse FlashMLA parity failed (cos_gpu=" +
                       std::to_string(ps_gpu.cosine) + " max_abs_gpu=" + std::to_string(ps_gpu.max_abs) +
                       " cos_cpu=" + std::to_string(ps_cpu.cosine) + " max_abs_cpu=" +
                       std::to_string(ps_cpu.max_abs) + ")");
            std::cout << "[PASS] " << label << ": cos_gpu=" << std::setprecision(9) << ps_gpu.cosine
                      << " cos_cpu=" << ps_cpu.cosine << " max_abs=" << std::scientific << ps_gpu.max_abs << "\n"
                      << std::fixed;
        };

        check_sparse_flash(64U, 32U, 2048U, 2048U, false, false, false,
                           "Sparse FlashMLA pos=2048 (H=32, R=64, cnt=2048)");
        check_sparse_flash(37U, 32U, 2048U, 2045U, false, true, true,
                           "Sparse FlashMLA pos=2048 odd-tail+cnt0 (H=32, R=37, cnt=2045)");
        check_sparse_flash(73U, 32U, 8192U, 2048U, false, true, false,
                           "Sparse FlashMLA pos=8192 (H=32, R=73, cnt=2048)");
        check_sparse_flash(67U, 32U, 32768U, 2047U, false, true, false,
                           "Sparse FlashMLA pos=32768 odd-KV (H=32, R=67, cnt=2047)");
        check_sparse_flash(37U, 13U, 8192U, 517U, false, true, false,
                           "Sparse FlashMLA odd-H pos=8192 (H=13, R=37, cnt=517)");
        check_sparse_flash(41U, 64U, 8192U, 1029U, false, true, false,
                           "Sparse FlashMLA H=64 BM64 pos=8192 (H=64, R=41, cnt=1029)");
        check_sparse_flash(39U, 48U, 8192U, 515U, false, false, false,
                           "Sparse FlashMLA H=48 tail pos=8192 (H=48, R=39, cnt=515)");
        check_sparse_flash(64U, 32U, 8192U, 1024U, true, true, false,
                           "Sparse FlashMLA shared_sparse pos=8192 (H=32, R=64, cnt=1024)");

        // 7C-2: R=1..8 0-ULP invariance (even if fast_flash_prefill=true, R<=8 stays on split-KV).
        for (std::uint32_t R : {1U, 4U, 8U}) {
            constexpr std::uint32_t H = 32U, list_stride = 2048U, kMaxSplits = 16U;
            std::vector<std::uint16_t> qt(std::size_t{R} * H * kRow);
            std::vector<float> sinks(H, 0.1F);
            std::vector<std::uint32_t> sp_lists(std::size_t{R} * list_stride, 0U);
            std::vector<std::uint32_t> sp_counts(R, 2045U);
            for (auto& v : qt) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.6F);
            for (std::uint32_t r = 0; r < R; ++r) {
                for (std::uint32_t i = 0; i < sp_counts[r]; ++i) sp_lists[std::size_t{r} * list_stride + i] = (i * 3U + r) % 8192U;
            }
            DevBuf d_qt(qt.size() * 2ULL), d_sinks(H * 4ULL),
                d_o0(std::size_t{R} * H * kLat * 4ULL), d_o1(std::size_t{R} * H * kLat * 4ULL),
                d_sm(std::size_t{R} * H * kMaxSplits * 4ULL), d_sl(std::size_t{R} * H * kMaxSplits * 4ULL),
                d_so(std::size_t{R} * H * kMaxSplits * kLat * 4ULL),
                d_spl(sp_lists.size() * 4ULL), d_spc(sp_counts.size() * 4ULL);
            d_qt.upload(qt.data(), d_qt.bytes);
            d_sinks.upload(sinks.data(), d_sinks.bytes);
            d_spl.upload(sp_lists.data(), d_spl.bytes);
            d_spc.upload(sp_counts.data(), d_spc.bytes);
            for (bool sh : {false, true}) {
                cuda_mla::MlaAttentionParams ap{};
                ap.qt = d_qt.as<std::uint16_t>();
                ap.latent = d_lat.as<std::uint16_t>();
                ap.sinks = d_sinks.as<float>();
                ap.out = d_o0.as<float>();
                ap.split_m = d_sm.as<float>();
                ap.split_l = d_sl.as<float>();
                ap.split_o = d_so.as<float>();
                ap.sparse_lists = d_spl.as<std::uint32_t>();
                ap.sparse_counts = d_spc.as<std::uint32_t>();
                ap.list_stride = list_stride;
                ap.rows = R;
                ap.heads = H;
                ap.pos0 = 8192U;
                ap.max_splits = kMaxSplits;
                ap.scale = 0.0625F;
                ap.shared_sparse_list = sh;
                ap.fast_flash_prefill = false;
                ck(cuda_mla::enqueue_mla_attention(ap), "r<=8 sparse off");
                ap.out = d_o1.as<float>();
                ap.fast_flash_prefill = true;
                ck(cuda_mla::enqueue_mla_attention(ap), "r<=8 sparse on");
                ck(cudaDeviceSynchronize(), "r<=8 sparse sync");
                const auto diffs = compare_f32(d_o0.download<float>(std::size_t{R} * H * kLat),
                                               d_o1.download<float>(std::size_t{R} * H * kLat)).bit_diffs;
                expect(diffs == 0U, "R=" + std::to_string(R) + " sparse fast_flash_prefill must stay 0-ULP");
            }
        }
        std::cout << "[PASS] Sparse FlashMLA R=1,4,8 invariance (per-row + shared): bit_diffs=0\n";

        // 7C-3: Sparse FlashMLA + Indexer d_pos0 CUDA Graph capture & replay across pos=2048, 8192, 32768 (0-ULP).
        {
            constexpr std::uint32_t kR = 64U, kH = 32U, kIdxDim = 128U, kIdxH = 16U, kRatio = 4U;
            constexpr std::uint32_t kPickGroups = 511U, kListStride = 2048U;
            constexpr std::uint32_t kGroupCap = (32768U + kR) / kRatio;
            constexpr float kHeadScale = 0.0220970869F;

            std::vector<std::uint16_t> h_gk(std::size_t{kGroupCap} * kIdxDim);
            std::vector<float> h_iq(std::size_t{kR} * kIdxH * kIdxDim);
            std::vector<float> h_hw(std::size_t{kR} * kIdxH);
            std::vector<std::uint16_t> h_qt(std::size_t{kR} * kH * kRow);
            std::vector<float> h_sinks(kH);
            for (std::size_t i = 0; i < 1024U * kIdxDim; ++i) h_gk[i] = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.5F);
            for (std::uint32_t g = 1024U; g < kGroupCap; ++g) {
                const std::uint32_t src = (g * 73U + 11U) & 1023U;
                std::memcpy(h_gk.data() + std::size_t{g} * kIdxDim, h_gk.data() + std::size_t{src} * kIdxDim,
                            kIdxDim * sizeof(std::uint16_t));
                h_gk[std::size_t{g} * kIdxDim + (g & 127U)] ^= 0x0008U;
            }
            for (float& v : h_iq) v = strix::numeric::round_to_bf16(nd(rng) * 0.5F);
            for (float& v : h_hw) v = nd(rng) * 0.4F;
            for (auto& v : h_qt) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.5F);
            for (float& v : h_sinks) v = nd(rng) * 0.5F;

            DevBuf d_gk(h_gk.size() * 2ULL), d_iq(h_iq.size() * 4ULL), d_hw(h_hw.size() * 4ULL),
                d_qt(h_qt.size() * 2ULL), d_sinks(kH * 4ULL), d_pos0(4ULL),
                d_skeys_g(std::size_t{kR} * kGroupCap * 4ULL), d_skeys_e(std::size_t{kR} * kGroupCap * 4ULL),
                d_lists_g(std::size_t{kR} * kListStride * 4ULL), d_lists_e(std::size_t{kR} * kListStride * 4ULL),
                d_cnts_g(kR * 4ULL), d_cnts_e(kR * 4ULL),
                d_o_sp_g(std::size_t{kR} * kH * kLat * 4ULL), d_o_sp_e(std::size_t{kR} * kH * kLat * 4ULL),
                d_o_sh_g(std::size_t{kR} * kH * kLat * 4ULL), d_o_sh_e(std::size_t{kR} * kH * kLat * 4ULL);
            d_gk.upload(h_gk.data(), d_gk.bytes);
            d_iq.upload(h_iq.data(), d_iq.bytes);
            d_hw.upload(h_hw.data(), d_hw.bytes);
            d_qt.upload(h_qt.data(), d_qt.bytes);
            d_sinks.upload(h_sinks.data(), d_sinks.bytes);

            const std::uint32_t sentinel = 0xDEAD0003U;
            d_pos0.upload(&sentinel, 4ULL);

            cudaStream_t gs = nullptr;
            ck(cudaStreamCreate(&gs), "sp flash graph stream");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal), "sp flash graph begin");
            {
                cuda_mla::IndexerSelectParams sp{};
                sp.group_keys = d_gk.as<std::uint16_t>();
                sp.iq = d_iq.as<float>();
                sp.hw = d_hw.as<float>();
                sp.score_keys = d_skeys_g.as<std::uint32_t>();
                sp.lists = d_lists_g.as<std::uint32_t>();
                sp.counts = d_cnts_g.as<std::uint32_t>();
                sp.rows = kR;
                sp.pos0 = 77777U;
                sp.group_cap = kGroupCap;
                sp.pick_groups = kPickGroups;
                sp.ratio = kRatio;
                sp.list_stride = kListStride;
                sp.head_scale = kHeadScale;
                sp.d_pos0 = d_pos0.as<std::uint32_t>();
                ck(cuda_mla::enqueue_indexer_score_select(sp, gs), "sp flash graph indexer");

                cuda_mla::MlaAttentionParams ap{};
                ap.qt = d_qt.as<std::uint16_t>();
                ap.latent = d_lat.as<std::uint16_t>();
                ap.sinks = d_sinks.as<float>();
                ap.out = d_o_sp_g.as<float>();
                ap.sparse_lists = d_lists_g.as<std::uint32_t>();
                ap.sparse_counts = d_cnts_g.as<std::uint32_t>();
                ap.list_stride = kListStride;
                ap.rows = kR;
                ap.heads = kH;
                ap.pos0 = 77777U;
                ap.scale = 0.0625F;
                ap.d_pos0 = d_pos0.as<std::uint32_t>();
                ap.fast_flash_prefill = true;
                ck(cuda_mla::enqueue_mla_attention(ap, gs), "sp flash graph per-row");

                ap.out = d_o_sh_g.as<float>();
                ap.shared_sparse_list = true;
                ck(cuda_mla::enqueue_mla_attention(ap, gs), "sp flash graph shared");
            }
            ck(cudaStreamEndCapture(gs, &graph), "sp flash graph end");
            ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "sp flash graph inst");

            std::size_t total_diffs = 0U;
            for (const std::uint32_t pos0 : {2048U, 8192U, 32768U}) {
                d_pos0.upload(&pos0, 4ULL);
                ck(cudaGraphLaunch(exec, gs), "sp flash graph launch");
                ck(cudaStreamSynchronize(gs), "sp flash graph sync");

                cuda_mla::IndexerSelectParams sp{};
                sp.group_keys = d_gk.as<std::uint16_t>();
                sp.iq = d_iq.as<float>();
                sp.hw = d_hw.as<float>();
                sp.score_keys = d_skeys_e.as<std::uint32_t>();
                sp.lists = d_lists_e.as<std::uint32_t>();
                sp.counts = d_cnts_e.as<std::uint32_t>();
                sp.rows = kR;
                sp.pos0 = pos0;
                sp.group_cap = kGroupCap;
                sp.pick_groups = kPickGroups;
                sp.ratio = kRatio;
                sp.list_stride = kListStride;
                sp.head_scale = kHeadScale;
                ck(cuda_mla::enqueue_indexer_score_select(sp), "sp flash eager indexer");

                cuda_mla::MlaAttentionParams ap{};
                ap.qt = d_qt.as<std::uint16_t>();
                ap.latent = d_lat.as<std::uint16_t>();
                ap.sinks = d_sinks.as<float>();
                ap.out = d_o_sp_e.as<float>();
                ap.sparse_lists = d_lists_e.as<std::uint32_t>();
                ap.sparse_counts = d_cnts_e.as<std::uint32_t>();
                ap.list_stride = kListStride;
                ap.rows = kR;
                ap.heads = kH;
                ap.pos0 = pos0;
                ap.scale = 0.0625F;
                ap.fast_flash_prefill = true;
                ck(cuda_mla::enqueue_mla_attention(ap), "sp flash eager per-row");

                ap.out = d_o_sh_e.as<float>();
                ap.shared_sparse_list = true;
                ck(cuda_mla::enqueue_mla_attention(ap), "sp flash eager shared");
                ck(cudaDeviceSynchronize(), "sp flash eager sync");

                total_diffs += compare_f32(d_o_sp_e.download<float>(std::size_t{kR} * kH * kLat),
                                           d_o_sp_g.download<float>(std::size_t{kR} * kH * kLat)).bit_diffs;
                total_diffs += compare_f32(d_o_sh_e.download<float>(std::size_t{kR} * kH * kLat),
                                           d_o_sh_g.download<float>(std::size_t{kR} * kH * kLat)).bit_diffs;
            }
            expect(total_diffs == 0U,
                   "Sparse FlashMLA d_pos0 CUDA Graph replay must be 0 ULP vs eager (diffs=" +
                       std::to_string(total_diffs) + ")");
            std::cout << "[PASS] Sparse FlashMLA d_pos0 CUDA Graph replay (R=64, H=32, pos=2048/8192/32768, per-row+shared): bit_diffs="
                      << total_diffs << "\n";
            ck(cudaGraphExecDestroy(exec), "sp flash destroy exec");
            ck(cudaGraphDestroy(graph), "sp flash destroy graph");
            ck(cudaStreamDestroy(gs), "sp flash destroy stream");
        }
    }

    // 7C-4: Tiled Indexer Score + Radix Select 0-ULP bit-exact parity vs CPU group_indexer::score_group
    //       across pos=2048, 8192, 32768 + odd tails (R=1, 4, 37, 131).
    {
        namespace gi = strix::attn::group_indexer;
        constexpr std::uint32_t kIdxDim = 128U, kIdxH = 16U, kRatio = 4U, kPickGroups = 511U, kListStride = 2048U;
        constexpr float kHeadScale = 0.0220970869F;
        constexpr gi::Shape kShape{kRatio, kIdxH, kIdxDim, kPickGroups + 1U, gi::Pooling::GatedSoftmaxApe,
                                   gi::OwnGroup::AlwaysOwn, gi::ScoreScale::InHeadWeight};
        constexpr std::uint32_t kMaxGroups = (32768U + 256U) / kRatio;

        std::vector<std::uint16_t> h_gk(std::size_t{kMaxGroups} * kIdxDim);
        for (std::size_t i = 0; i < 1024U * kIdxDim; ++i) {
            h_gk[i] = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.6F);
        }
        for (std::uint32_t g = 1024U; g < kMaxGroups; ++g) {
            const std::uint32_t src = (g * 53U + 7U) & 1023U;
            std::memcpy(h_gk.data() + std::size_t{g} * kIdxDim, h_gk.data() + std::size_t{src} * kIdxDim,
                        kIdxDim * sizeof(std::uint16_t));
            h_gk[std::size_t{g} * kIdxDim + (g & 127U)] ^= 0x0010U;
        }
        DevBuf d_gk(h_gk.size() * 2ULL);
        d_gk.upload(h_gk.data(), d_gk.bytes);

        struct IdxCase {
            std::uint32_t pos0;
            std::uint32_t R;
            const char* name;
        };
        const std::array<IdxCase, 6> cases = {{
            {2048U, 4U, "indexer_score pos=2048 R=4 (decode/verify 32g/CTA)"},
            {2051U, 37U, "indexer_score pos=2051 R=37 odd-tail (prefill 128g/CTA)"},
            {8192U, 1U, "indexer_score pos=8192 R=1 (decode 8K)"},
            {8195U, 65U, "indexer_score pos=8195 R=65 odd-tail (prefill 8K)"},
            {32768U, 4U, "indexer_score pos=32768 R=4 (verify 32K)"},
            {32771U, 131U, "indexer_score pos=32771 R=131 odd-tail (prefill 32K)"},
        }};

        for (const auto& tc : cases) {
            const std::uint32_t group_cap = (tc.pos0 + tc.R) / kRatio + 1U;
            std::vector<float> h_iq(std::size_t{tc.R} * kIdxH * kIdxDim);
            std::vector<float> h_hw(std::size_t{tc.R} * kIdxH);
            for (float& v : h_iq) v = nd(rng) * 0.6F;  // General FP32 (not only BF16) to verify exact FP32 FMA parity!
            for (float& v : h_hw) v = nd(rng) * 0.5F;

            DevBuf d_iq(h_iq.size() * 4ULL), d_hw(h_hw.size() * 4ULL),
                d_skeys(std::size_t{tc.R} * group_cap * 4ULL),
                d_skeys_old(std::size_t{tc.R} * group_cap * 4ULL),
                d_lists(std::size_t{tc.R} * kListStride * 4ULL),
                d_cnts(tc.R * 4ULL);
            d_iq.upload(h_iq.data(), d_iq.bytes);
            d_hw.upload(h_hw.data(), d_hw.bytes);

            cuda_mla::IndexerSelectParams sp{};
            sp.group_keys = d_gk.as<std::uint16_t>();
            sp.iq = d_iq.as<float>();
            sp.hw = d_hw.as<float>();
            sp.score_keys = d_skeys.as<std::uint32_t>();
            sp.lists = d_lists.as<std::uint32_t>();
            sp.counts = d_cnts.as<std::uint32_t>();
            sp.rows = tc.R;
            sp.pos0 = tc.pos0;
            sp.group_cap = group_cap;
            sp.pick_groups = kPickGroups;
            sp.ratio = kRatio;
            sp.list_stride = kListStride;
            sp.head_scale = kHeadScale;
            ck(cuda_mla::enqueue_indexer_score_select(sp), tc.name);

            const std::uint32_t max_own = (tc.pos0 + tc.R - 1U) / kRatio;
            if (max_own > kPickGroups) {
                const dim3 old_grid((max_own + 127U) / 128U, tc.R);
                legacy_scalar_indexer_score_kernel<<<old_grid, 128U>>>(
                    d_gk.as<std::uint16_t>(), d_iq.as<float>(), d_hw.as<float>(),
                    d_skeys_old.as<std::uint32_t>(), tc.pos0, kPickGroups, kRatio, group_cap, kHeadScale, nullptr);
                ck(cudaGetLastError(), "legacy indexer score");
            }
            ck(cudaDeviceSynchronize(), tc.name);

            const auto got_keys = d_skeys.download<std::uint32_t>(std::size_t{tc.R} * group_cap);
            const auto old_keys = d_skeys_old.download<std::uint32_t>(std::size_t{tc.R} * group_cap);
            const auto got_lists = d_lists.download<std::uint32_t>(std::size_t{tc.R} * kListStride);
            const auto got_cnts = d_cnts.download<std::uint32_t>(tc.R);

            std::size_t key_diffs_old = 0U;
            for (std::uint32_t r = 0; r < tc.R; ++r) {
                const std::uint32_t own = (tc.pos0 + r) / kRatio;
                if (own <= kPickGroups) continue;
                for (std::uint32_t g = 0; g < own; ++g) {
                    if (got_keys[std::size_t{r} * group_cap + g] != old_keys[std::size_t{r} * group_cap + g]) {
                        ++key_diffs_old;
                    }
                }
            }

            // Verify boundary rows (0, R-1) against CPU group_indexer::score_group!
            std::size_t cpu_key_diffs = 0U;
            std::size_t cpu_list_diffs = 0U;
            std::vector<float> key_f(kIdxDim);
            std::vector<float> scaled_w(kIdxH);
            for (const std::uint32_t r : {0U, tc.R - 1U}) {
                const std::uint32_t pos = tc.pos0 + r;
                const std::uint32_t own = pos / kRatio;
                if (own <= kPickGroups) continue;
                for (std::uint32_t h = 0; h < kIdxH; ++h) scaled_w[h] = h_hw[std::size_t{r} * kIdxH + h] * kHeadScale;
                std::vector<float> cpu_scores(own);
                for (std::uint32_t g = 0; g < own; ++g) {
                    const std::uint16_t* gk = h_gk.data() + std::size_t{g} * kIdxDim;
                    for (std::uint32_t i = 0; i < kIdxDim; ++i) {
                        key_f[i] = std::bit_cast<float>(static_cast<std::uint32_t>(gk[i]) << 16U);
                    }
                    const float sc = gi::score_group(kShape, h_iq.data() + std::size_t{r} * kIdxH * kIdxDim,
                                                     key_f.data(), scaled_w.data(), 1.0F);
                    cpu_scores[g] = sc;
                    if (gi::score_key(sc) != got_keys[std::size_t{r} * group_cap + g]) ++cpu_key_diffs;
                }
                // Check exact selected token list against CPU top-k tie-break rule.
                std::vector<std::uint32_t> order(own);
                for (std::uint32_t g = 0; g < own; ++g) order[g] = g;
                std::nth_element(order.begin(), order.begin() + kPickGroups, order.end(),
                                 [&](std::uint32_t a, std::uint32_t b) {
                                     const std::uint32_t ka = gi::score_key(cpu_scores[a]);
                                     const std::uint32_t kb = gi::score_key(cpu_scores[b]);
                                     return (ka != kb) ? (ka > kb) : (a < b);
                                 });
                order.resize(kPickGroups);
                std::sort(order.begin(), order.end());
                std::vector<std::uint32_t> expected;
                expected.reserve(kListStride);
                for (std::uint32_t g : order) {
                    for (std::uint32_t j = 0; j < kRatio; ++j) expected.push_back(g * kRatio + j);
                }
                for (std::uint32_t t = own * kRatio; t <= pos; ++t) expected.push_back(t);
                if (got_cnts[r] != expected.size()) {
                    ++cpu_list_diffs;
                } else {
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        if (got_lists[std::size_t{r} * kListStride + i] != expected[i]) ++cpu_list_diffs;
                    }
                }
            }
            expect(key_diffs_old == 0U && cpu_key_diffs == 0U && cpu_list_diffs == 0U,
                   std::string(tc.name) + ": 0-ULP mismatch (old=" + std::to_string(key_diffs_old) +
                       " cpu_key=" + std::to_string(cpu_key_diffs) + " cpu_list=" +
                       std::to_string(cpu_list_diffs) + ")");
            std::cout << "[PASS] " << tc.name << ": key_diffs_vs_old=" << key_diffs_old
                      << " cpu_key_diffs=" << cpu_key_diffs << " cpu_list_diffs=" << cpu_list_diffs << "\n";
        }
    }
}

// ============================================================================================================
// Test 7B: Device-pointer d_pos0 CUDA Graph replay parity (0 ULP vs eager scalar pos0 across pos=0,17,511,520,2048)
// ============================================================================================================

void test_mla_ops_dpos0_graph_parity(std::mt19937& rng) {
    constexpr std::uint32_t kMaxCtx = 2064U;
    constexpr std::uint32_t kGroupCap = kMaxCtx / 4U;  // 516 groups (> 512 at pos=2048)
    constexpr std::uint32_t kH = 32U;
    constexpr std::uint32_t kQkHead = 256U;
    constexpr std::uint32_t kQkNope = 192U;
    constexpr std::uint32_t kRope = 64U;
    constexpr std::uint32_t kLat = 512U;
    constexpr std::uint32_t kRow = kLat + kRope;       // 576
    constexpr std::uint32_t kSwaWin = 512U;
    constexpr std::uint32_t kSwaRing = 512U;
    constexpr std::uint32_t kIdxDim = 128U;
    constexpr std::uint32_t kIdxHeads = 16U;
    constexpr std::uint32_t kIdxRatio = 4U;
    constexpr std::uint32_t kPickGroups = 511U;
    constexpr std::uint32_t kListStride = 2048U;
    constexpr std::uint32_t kTokenRing = 512U;
    constexpr std::uint32_t kMaxSplits = 16U;
    constexpr std::uint32_t kSharedCnt = 140U;
    constexpr float kScale = 0.0625F;
    constexpr float kHeadScale = 0.0220970869F;
    constexpr float kRmsEps = 1e-5F;
    constexpr std::array<std::uint32_t, 5> kPositions = {0U, 17U, 511U, 520U, 2048U};

    std::normal_distribution<float> nd(0.0F, 0.7F);

    // Deterministic RoPE tables [kMaxCtx, 32] (BF16-valued FP32)
    std::vector<float> h_cos(std::size_t{kMaxCtx} * 32U);
    std::vector<float> h_sin(std::size_t{kMaxCtx} * 32U);
    for (std::uint32_t p = 0; p < kMaxCtx; ++p) {
        for (std::uint32_t j = 0; j < 32U; ++j) {
            const double inv_freq = std::pow(1e7, -2.0 * static_cast<double>(j) / 64.0);
            const double ang = static_cast<double>(p) * inv_freq;
            h_cos[std::size_t{p} * 32U + j] = strix::numeric::round_to_bf16(static_cast<float>(std::cos(ang)));
            h_sin[std::size_t{p} * 32U + j] = strix::numeric::round_to_bf16(static_cast<float>(std::sin(ang)));
        }
    }

    // Shared static weights & pre-filled cache initial states
    const auto h_w_val = make_q8_blocks(kIdxDim, kIdxDim, rng);
    const auto h_w_gate = make_q8_blocks(kIdxDim, kIdxDim, rng);
    std::vector<float> h_ape(std::size_t{kIdxRatio} * kIdxDim);
    std::vector<float> h_norm_w(kIdxDim);
    std::vector<float> h_sinks(kH);
    for (float& v : h_ape) v = nd(rng) * 0.25F;
    for (float& v : h_norm_w) v = 0.8F + std::abs(nd(rng)) * 0.4F;
    for (float& v : h_sinks) v = nd(rng) * 0.5F;

    std::vector<std::uint16_t> h_lat_init(std::size_t{kMaxCtx} * kRow);
    std::vector<std::uint16_t> h_swa_init(std::size_t{kSwaRing} * kRow);
    std::vector<std::uint16_t> h_tk_init(std::size_t{kTokenRing} * kIdxDim);
    std::vector<std::uint16_t> h_gk_init(std::size_t{kGroupCap} * kIdxDim);
    for (auto& v : h_lat_init) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.4F);
    for (auto& v : h_swa_init) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.4F);
    for (auto& v : h_tk_init) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.4F);
    for (auto& v : h_gk_init) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.4F);

    std::vector<std::uint32_t> h_shared_list(kListStride, 0U);
    for (std::uint32_t i = 0; i < kSharedCnt; ++i) h_shared_list[i] = (i * 11U) % kMaxCtx;
    const std::uint32_t h_shared_cnt = kSharedCnt;

    DevBuf d_cos(h_cos.size() * 4ULL), d_sin(h_sin.size() * 4ULL),
        d_w_val(h_w_val.size()), d_w_gate(h_w_gate.size()),
        d_ape(h_ape.size() * 4ULL), d_norm_w(h_norm_w.size() * 4ULL),
        d_sinks(h_sinks.size() * 4ULL),
        d_shared_list(h_shared_list.size() * 4ULL), d_shared_cnt(4ULL);
    d_cos.upload(h_cos.data(), d_cos.bytes);
    d_sin.upload(h_sin.data(), d_sin.bytes);
    d_w_val.upload(h_w_val.data(), d_w_val.bytes);
    d_w_gate.upload(h_w_gate.data(), d_w_gate.bytes);
    d_ape.upload(h_ape.data(), d_ape.bytes);
    d_norm_w.upload(h_norm_w.data(), d_norm_w.bytes);
    d_sinks.upload(h_sinks.data(), d_sinks.bytes);
    d_shared_list.upload(h_shared_list.data(), d_shared_list.bytes);
    d_shared_cnt.upload(&h_shared_cnt, 4ULL);

    auto run_for_rows = [&](std::uint32_t R) {
        DevBuf d_pos0(4ULL);
        // Parallel buffers for graphed (g) and eager scalar (ref) execution.
        DevBuf d_q_g(std::size_t{R} * kH * kQkHead * 4ULL), d_q_ref(std::size_t{R} * kH * kQkHead * 4ULL),
            d_ckv_g(std::size_t{R} * kRow * 4ULL), d_ckv_ref(std::size_t{R} * kRow * 4ULL),
            d_ik_g(std::size_t{R} * kIdxDim * 4ULL), d_ik_ref(std::size_t{R} * kIdxDim * 4ULL),
            d_iq_g(std::size_t{R} * kIdxHeads * kIdxDim * 4ULL), d_iq_ref(std::size_t{R} * kIdxHeads * kIdxDim * 4ULL),
            d_hw_g(std::size_t{R} * kIdxHeads * 4ULL), d_hw_ref(std::size_t{R} * kIdxHeads * 4ULL),
            d_qt_g(std::size_t{R} * kH * kRow * 2ULL), d_qt_ref(std::size_t{R} * kH * kRow * 2ULL),
            d_lat_g(h_lat_init.size() * 2ULL), d_lat_ref(h_lat_init.size() * 2ULL),
            d_swa_g(h_swa_init.size() * 2ULL), d_swa_ref(h_swa_init.size() * 2ULL),
            d_tk_g(h_tk_init.size() * 2ULL), d_tk_ref(h_tk_init.size() * 2ULL),
            d_gk_g(h_gk_init.size() * 2ULL), d_gk_ref(h_gk_init.size() * 2ULL),
            d_skeys_g(std::size_t{R} * kGroupCap * 4ULL), d_skeys_ref(std::size_t{R} * kGroupCap * 4ULL),
            d_lists_g(std::size_t{R} * kListStride * 4ULL), d_lists_ref(std::size_t{R} * kListStride * 4ULL),
            d_counts_g(std::size_t{R} * 4ULL), d_counts_ref(std::size_t{R} * 4ULL),
            d_sm_g(std::size_t{R} * kH * kMaxSplits * 4ULL), d_sm_ref(std::size_t{R} * kH * kMaxSplits * 4ULL),
            d_sl_g(std::size_t{R} * kH * kMaxSplits * 4ULL), d_sl_ref(std::size_t{R} * kH * kMaxSplits * 4ULL),
            d_so_g(std::size_t{R} * kH * kMaxSplits * kLat * 4ULL), d_so_ref(std::size_t{R} * kH * kMaxSplits * kLat * 4ULL),
            d_odense_g(std::size_t{R} * kH * kLat * 4ULL), d_odense_ref(std::size_t{R} * kH * kLat * 4ULL),
            d_oswa_g(std::size_t{R} * kH * kLat * 4ULL), d_oswa_ref(std::size_t{R} * kH * kLat * 4ULL),
            d_osparse_g(std::size_t{R} * kH * kLat * 4ULL), d_osparse_ref(std::size_t{R} * kH * kLat * 4ULL),
            d_oshared_g(std::size_t{R} * kH * kLat * 4ULL), d_oshared_ref(std::size_t{R} * kH * kLat * 4ULL);

        d_lat_g.upload(h_lat_init.data(), d_lat_g.bytes);
        d_lat_ref.upload(h_lat_init.data(), d_lat_ref.bytes);
        d_swa_g.upload(h_swa_init.data(), d_swa_g.bytes);
        d_swa_ref.upload(h_swa_init.data(), d_swa_ref.bytes);
        d_tk_g.upload(h_tk_init.data(), d_tk_g.bytes);
        d_tk_ref.upload(h_tk_init.data(), d_tk_ref.bytes);
        d_gk_g.upload(h_gk_init.data(), d_gk_g.bytes);
        d_gk_ref.upload(h_gk_init.data(), d_gk_ref.bytes);

        // Poison *d_pos0 during graph capture to prove capture never reads or bakes *d_pos0.
        const std::uint32_t sentinel_pos = 0xDEAD0001U;
        d_pos0.upload(&sentinel_pos, 4ULL);

        cudaStream_t gs = nullptr;
        ck(cudaStreamCreate(&gs), "dpos0 graph stream");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;

        ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal), "dpos0 begin capture");
        {
            const std::uint32_t* dp = d_pos0.as<std::uint32_t>();
            // 1. RoPE on Q, K, and Indexer Q
            ck(cuda_mla::enqueue_rope_interleaved_bf16(
                   d_q_g.as<float>(), R, kH, kH * kQkHead, kQkHead, kQkNope, kRope / 2U,
                   d_cos.as<float>(), d_sin.as<float>(), 99999U, nullptr, gs, dp),
               "graph q rope");
            ck(cuda_mla::enqueue_rope_interleaved_bf16(
                   d_ckv_g.as<float>(), R, 1U, kRow, kRow, kLat, kRope / 2U,
                   d_cos.as<float>(), d_sin.as<float>(), 99999U, nullptr, gs, dp),
               "graph k rope");
            ck(cuda_mla::enqueue_rope_interleaved_bf16(
                   d_iq_g.as<float>(), R, kIdxHeads, kIdxHeads * kIdxDim, kIdxDim, kIdxDim / 2U, kIdxDim / 4U,
                   d_cos.as<float>(), d_sin.as<float>(), 99999U, nullptr, gs, dp),
               "graph iq rope");

            // 2. Store BF16 rows into dense latent, SWA ring latent, and indexer token ring
            ck(cuda_mla::enqueue_store_bf16_rows(
                   d_ckv_g.as<float>(), kRow, d_lat_g.as<std::uint16_t>(), R, kRow, 99999U, 0U, gs, dp),
               "graph store dense latent");
            ck(cuda_mla::enqueue_store_bf16_rows(
                   d_ckv_g.as<float>(), kRow, d_swa_g.as<std::uint16_t>(), R, kRow, 99999U, kSwaRing, gs, dp),
               "graph store swa latent");
            ck(cuda_mla::enqueue_store_bf16_rows(
                   d_ik_g.as<float>(), kIdxDim, d_tk_g.as<std::uint16_t>(), R, kIdxDim, 99999U, kTokenRing, gs, dp),
               "graph store token ring");

            // 3. Indexer group pooling (no-op unless [*d_pos0 .. *d_pos0+R) closes a 4-token group)
            cuda_mla::IndexerPoolParams pp{};
            pp.token_ring = d_tk_g.as<std::uint16_t>();
            pp.ring_slots = kTokenRing;
            pp.w_value_q8 = d_w_val.as<std::uint8_t>();
            pp.w_gate_q8 = d_w_gate.as<std::uint8_t>();
            pp.ape = d_ape.as<float>();
            pp.norm_w = d_norm_w.as<float>();
            pp.cos_table = d_cos.as<float>();
            pp.sin_table = d_sin.as<float>();
            pp.group_keys = d_gk_g.as<std::uint16_t>();
            pp.rms_eps = kRmsEps;
            pp.d_pos0 = dp;
            pp.rows = R;
            ck(cuda_mla::enqueue_indexer_pool_groups(pp, gs), "graph indexer pool");

            // 4. Indexer score & radix top-K select (test explicit max_pos on R=1 and group_cap fallback on R>1)
            cuda_mla::IndexerSelectParams sp{};
            sp.group_keys = d_gk_g.as<std::uint16_t>();
            sp.iq = d_iq_g.as<float>();
            sp.hw = d_hw_g.as<float>();
            sp.score_keys = d_skeys_g.as<std::uint32_t>();
            sp.lists = d_lists_g.as<std::uint32_t>();
            sp.counts = d_counts_g.as<std::uint32_t>();
            sp.rows = R;
            sp.pos0 = 99999U;
            sp.group_cap = kGroupCap;
            sp.pick_groups = kPickGroups;
            sp.ratio = kIdxRatio;
            sp.list_stride = kListStride;
            sp.head_scale = kHeadScale;
            sp.max_pos = (R == 1U) ? (2048U + R - 1U) : 0U;
            sp.d_pos0 = dp;
            ck(cuda_mla::enqueue_indexer_score_select(sp, gs), "graph indexer select");

            // 5a. MLA attention: dense causal (fixed num_splits at capture; empty splits early-return l=0)
            cuda_mla::MlaAttentionParams ap{};
            ap.qt = d_qt_g.as<std::uint16_t>();
            ap.latent = d_lat_g.as<std::uint16_t>();
            ap.sinks = d_sinks.as<float>();
            ap.out = d_odense_g.as<float>();
            ap.split_m = d_sm_g.as<float>();
            ap.split_l = d_sl_g.as<float>();
            ap.split_o = d_so_g.as<float>();
            ap.rows = R;
            ap.heads = kH;
            ap.pos0 = 99999U;
            ap.window = 0U;
            ap.ring_mask = 0U;
            ap.max_splits = kMaxSplits;
            ap.scale = kScale;
            ap.d_pos0 = dp;
            ap.split_max_kv = (R == 1U) ? 0U : (2048U + R);
            ck(cuda_mla::enqueue_mla_attention(ap, gs), "graph mla dense");

            // 5b. MLA attention: SWA sliding-window ring (window=512, ring_mask=511)
            cuda_mla::MlaAttentionParams ap_swa = ap;
            ap_swa.latent = d_swa_g.as<std::uint16_t>();
            ap_swa.out = d_oswa_g.as<float>();
            ap_swa.window = kSwaWin;
            ap_swa.ring_mask = kSwaRing - 1U;
            ap_swa.split_max_kv = 0U;
            ck(cuda_mla::enqueue_mla_attention(ap_swa, gs), "graph mla swa");

            // 5c. MLA attention: per-row sparse using the in-graph indexer lists/counts
            cuda_mla::MlaAttentionParams ap_sp = ap;
            ap_sp.out = d_osparse_g.as<float>();
            ap_sp.sparse_lists = d_lists_g.as<std::uint32_t>();
            ap_sp.sparse_counts = d_counts_g.as<std::uint32_t>();
            ap_sp.list_stride = kListStride;
            ap_sp.split_max_kv = 0U;
            ck(cuda_mla::enqueue_mla_attention(ap_sp, gs), "graph mla sparse");

            // 5d. MLA attention: shared_sparse_list DFly2 mode (causal suffix pos0..pos0+r uses *d_pos0)
            cuda_mla::MlaAttentionParams ap_sh = ap;
            ap_sh.out = d_oshared_g.as<float>();
            ap_sh.sparse_lists = d_shared_list.as<std::uint32_t>();
            ap_sh.sparse_counts = d_shared_cnt.as<std::uint32_t>();
            ap_sh.list_stride = kListStride;
            ap_sh.shared_sparse_list = true;
            ap_sh.split_max_kv = 0U;
            ck(cuda_mla::enqueue_mla_attention(ap_sh, gs), "graph mla shared sparse");
        }
        ck(cudaStreamEndCapture(gs, &graph), "dpos0 end capture");
        ck(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "dpos0 instantiate");

        bool saw_group_pool = false;
        bool saw_sparse_select = false;

        for (const std::uint32_t pos : kPositions) {
            // Fresh deterministic inputs for this replay step
            std::vector<float> h_q(std::size_t{R} * kH * kQkHead);
            std::vector<float> h_ckv(std::size_t{R} * kRow);
            std::vector<float> h_ik(std::size_t{R} * kIdxDim);
            std::vector<float> h_iq(std::size_t{R} * kIdxHeads * kIdxDim);
            std::vector<float> h_hw(std::size_t{R} * kIdxHeads);
            std::vector<std::uint16_t> h_qt(std::size_t{R} * kH * kRow);
            for (float& v : h_q) v = strix::numeric::round_to_bf16(nd(rng));
            for (float& v : h_ckv) v = strix::numeric::round_to_bf16(nd(rng));
            for (float& v : h_ik) v = strix::numeric::round_to_bf16(nd(rng));
            for (float& v : h_iq) v = strix::numeric::round_to_bf16(nd(rng));
            for (float& v : h_hw) v = nd(rng) * 0.5F;
            for (auto& v : h_qt) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.4F);

            d_q_g.upload(h_q.data(), d_q_g.bytes);
            d_q_ref.upload(h_q.data(), d_q_ref.bytes);
            d_ckv_g.upload(h_ckv.data(), d_ckv_g.bytes);
            d_ckv_ref.upload(h_ckv.data(), d_ckv_ref.bytes);
            d_ik_g.upload(h_ik.data(), d_ik_g.bytes);
            d_ik_ref.upload(h_ik.data(), d_ik_ref.bytes);
            d_iq_g.upload(h_iq.data(), d_iq_g.bytes);
            d_iq_ref.upload(h_iq.data(), d_iq_ref.bytes);
            d_hw_g.upload(h_hw.data(), d_hw_g.bytes);
            d_hw_ref.upload(h_hw.data(), d_hw_ref.bytes);
            d_qt_g.upload(h_qt.data(), d_qt_g.bytes);
            d_qt_ref.upload(h_qt.data(), d_qt_ref.bytes);

            const auto gk_before = d_gk_g.download<std::uint16_t>(h_gk_init.size());

            // Replay captured graph WITHOUT recapturing: only update *d_pos0!
            ck(cudaMemcpyAsync(d_pos0.ptr, &pos, sizeof(pos), cudaMemcpyHostToDevice, gs), "update d_pos0");
            ck(cudaGraphLaunch(graph_exec, gs), "launch dpos0 graph");

            // Eager scalar pos0 reference (d_pos0 == nullptr)
            ck(cuda_mla::enqueue_rope_interleaved_bf16(
                   d_q_ref.as<float>(), R, kH, kH * kQkHead, kQkHead, kQkNope, kRope / 2U,
                   d_cos.as<float>(), d_sin.as<float>(), pos, nullptr, gs),
               "eager q rope");
            ck(cuda_mla::enqueue_rope_interleaved_bf16(
                   d_ckv_ref.as<float>(), R, 1U, kRow, kRow, kLat, kRope / 2U,
                   d_cos.as<float>(), d_sin.as<float>(), pos, nullptr, gs),
               "eager k rope");
            ck(cuda_mla::enqueue_rope_interleaved_bf16(
                   d_iq_ref.as<float>(), R, kIdxHeads, kIdxHeads * kIdxDim, kIdxDim, kIdxDim / 2U, kIdxDim / 4U,
                   d_cos.as<float>(), d_sin.as<float>(), pos, nullptr, gs),
               "eager iq rope");
            ck(cuda_mla::enqueue_store_bf16_rows(
                   d_ckv_ref.as<float>(), kRow, d_lat_ref.as<std::uint16_t>(), R, kRow, pos, 0U, gs),
               "eager store dense latent");
            ck(cuda_mla::enqueue_store_bf16_rows(
                   d_ckv_ref.as<float>(), kRow, d_swa_ref.as<std::uint16_t>(), R, kRow, pos, kSwaRing, gs),
               "eager store swa latent");
            ck(cuda_mla::enqueue_store_bf16_rows(
                   d_ik_ref.as<float>(), kIdxDim, d_tk_ref.as<std::uint16_t>(), R, kIdxDim, pos, kTokenRing, gs),
               "eager store token ring");

            const std::uint32_t g_first = pos / kIdxRatio;
            const std::uint32_t g_end = (pos + R) / kIdxRatio;
            if (g_end > g_first) {
                cuda_mla::IndexerPoolParams pp{};
                pp.token_ring = d_tk_ref.as<std::uint16_t>();
                pp.ring_slots = kTokenRing;
                pp.w_value_q8 = d_w_val.as<std::uint8_t>();
                pp.w_gate_q8 = d_w_gate.as<std::uint8_t>();
                pp.ape = d_ape.as<float>();
                pp.norm_w = d_norm_w.as<float>();
                pp.cos_table = d_cos.as<float>();
                pp.sin_table = d_sin.as<float>();
                pp.group_keys = d_gk_ref.as<std::uint16_t>();
                pp.first_group = g_first;
                pp.num_groups = g_end - g_first;
                pp.rms_eps = kRmsEps;
                ck(cuda_mla::enqueue_indexer_pool_groups(pp, gs), "eager indexer pool");
            }

            cuda_mla::IndexerSelectParams sp{};
            sp.group_keys = d_gk_ref.as<std::uint16_t>();
            sp.iq = d_iq_ref.as<float>();
            sp.hw = d_hw_ref.as<float>();
            sp.score_keys = d_skeys_ref.as<std::uint32_t>();
            sp.lists = d_lists_ref.as<std::uint32_t>();
            sp.counts = d_counts_ref.as<std::uint32_t>();
            sp.rows = R;
            sp.pos0 = pos;
            sp.group_cap = kGroupCap;
            sp.pick_groups = kPickGroups;
            sp.ratio = kIdxRatio;
            sp.list_stride = kListStride;
            sp.head_scale = kHeadScale;
            ck(cuda_mla::enqueue_indexer_score_select(sp, gs), "eager indexer select");

            cuda_mla::MlaAttentionParams ap{};
            ap.qt = d_qt_ref.as<std::uint16_t>();
            ap.latent = d_lat_ref.as<std::uint16_t>();
            ap.sinks = d_sinks.as<float>();
            ap.out = d_odense_ref.as<float>();
            ap.split_m = d_sm_ref.as<float>();
            ap.split_l = d_sl_ref.as<float>();
            ap.split_o = d_so_ref.as<float>();
            ap.rows = R;
            ap.heads = kH;
            ap.pos0 = pos;
            ap.window = 0U;
            ap.ring_mask = 0U;
            ap.max_splits = kMaxSplits;
            ap.scale = kScale;
            ck(cuda_mla::enqueue_mla_attention(ap, gs), "eager mla dense");

            cuda_mla::MlaAttentionParams ap_swa = ap;
            ap_swa.latent = d_swa_ref.as<std::uint16_t>();
            ap_swa.out = d_oswa_ref.as<float>();
            ap_swa.window = kSwaWin;
            ap_swa.ring_mask = kSwaRing - 1U;
            ck(cuda_mla::enqueue_mla_attention(ap_swa, gs), "eager mla swa");

            cuda_mla::MlaAttentionParams ap_sp = ap;
            ap_sp.out = d_osparse_ref.as<float>();
            ap_sp.sparse_lists = d_lists_ref.as<std::uint32_t>();
            ap_sp.sparse_counts = d_counts_ref.as<std::uint32_t>();
            ap_sp.list_stride = kListStride;
            ck(cuda_mla::enqueue_mla_attention(ap_sp, gs), "eager mla sparse");

            cuda_mla::MlaAttentionParams ap_sh = ap;
            ap_sh.out = d_oshared_ref.as<float>();
            ap_sh.sparse_lists = d_shared_list.as<std::uint32_t>();
            ap_sh.sparse_counts = d_shared_cnt.as<std::uint32_t>();
            ap_sh.list_stride = kListStride;
            ap_sh.shared_sparse_list = true;
            ck(cuda_mla::enqueue_mla_attention(ap_sh, gs), "eager mla shared sparse");

            ck(cudaStreamSynchronize(gs), "dpos0 replay sync");

            const std::string tag = "d_pos0 graph (R=" + std::to_string(R) + ", pos=" + std::to_string(pos) + ")";
            const auto q_d = compare_f32(d_q_ref.download<float>(h_q.size()), d_q_g.download<float>(h_q.size())).bit_diffs;
            const auto k_d = compare_f32(d_ckv_ref.download<float>(h_ckv.size()), d_ckv_g.download<float>(h_ckv.size())).bit_diffs;
            const auto iq_d = compare_f32(d_iq_ref.download<float>(h_iq.size()), d_iq_g.download<float>(h_iq.size())).bit_diffs;
            expect(q_d == 0U && k_d == 0U && iq_d == 0U,
                   tag + ": RoPE bit_diffs q=" + std::to_string(q_d) + " k=" + std::to_string(k_d) +
                       " iq=" + std::to_string(iq_d));

            const auto lat_ref_h = d_lat_ref.download<std::uint16_t>(h_lat_init.size());
            const auto lat_g_h = d_lat_g.download<std::uint16_t>(h_lat_init.size());
            const auto swa_ref_h = d_swa_ref.download<std::uint16_t>(h_swa_init.size());
            const auto swa_g_h = d_swa_g.download<std::uint16_t>(h_swa_init.size());
            const auto tk_ref_h = d_tk_ref.download<std::uint16_t>(h_tk_init.size());
            const auto tk_g_h = d_tk_g.download<std::uint16_t>(h_tk_init.size());
            const auto gk_ref_h = d_gk_ref.download<std::uint16_t>(h_gk_init.size());
            const auto gk_g_h = d_gk_g.download<std::uint16_t>(h_gk_init.size());
            expect(lat_ref_h == lat_g_h, tag + ": dense latent cache mismatch");
            expect(swa_ref_h == swa_g_h, tag + ": SWA ring latent cache mismatch");
            expect(tk_ref_h == tk_g_h, tag + ": indexer token ring mismatch");
            expect(gk_ref_h == gk_g_h, tag + ": indexer group_keys mismatch");
            if (g_end > g_first && gk_g_h != gk_before) saw_group_pool = true;
            if (g_end == g_first) expect(gk_g_h == gk_before, tag + ": non-closing pos modified group_keys");

            const auto cnt_ref_h = d_counts_ref.download<std::uint32_t>(R);
            const auto cnt_g_h = d_counts_g.download<std::uint32_t>(R);
            const auto lst_ref_h = d_lists_ref.download<std::uint32_t>(std::size_t{R} * kListStride);
            const auto lst_g_h = d_lists_g.download<std::uint32_t>(std::size_t{R} * kListStride);
            expect(cnt_ref_h == cnt_g_h, tag + ": indexer counts mismatch");
            bool list_ok = true;
            for (std::uint32_t r = 0; r < R; ++r) {
                for (std::uint32_t i = 0; i < cnt_ref_h[r]; ++i) {
                    if (lst_ref_h[std::size_t{r} * kListStride + i] != lst_g_h[std::size_t{r} * kListStride + i]) {
                        list_ok = false;
                        break;
                    }
                }
            }
            expect(list_ok, tag + ": indexer selected lists mismatch");
            if (pos >= 2048U) {
                expect(cnt_g_h[0] == kPickGroups * kIdxRatio + 1U, tag + ": expected radix top-511 sparse count=2045");
                saw_sparse_select = true;
            }

            const std::size_t out_n = std::size_t{R} * kH * kLat;
            const auto d_diff = compare_f32(d_odense_ref.download<float>(out_n), d_odense_g.download<float>(out_n)).bit_diffs;
            const auto s_diff = compare_f32(d_oswa_ref.download<float>(out_n), d_oswa_g.download<float>(out_n)).bit_diffs;
            const auto p_diff = compare_f32(d_osparse_ref.download<float>(out_n), d_osparse_g.download<float>(out_n)).bit_diffs;
            const auto sh_diff = compare_f32(d_oshared_ref.download<float>(out_n), d_oshared_g.download<float>(out_n)).bit_diffs;
            expect(d_diff == 0U && s_diff == 0U && p_diff == 0U && sh_diff == 0U,
                   tag + ": MLA attn 0-ULP mismatch (dense=" + std::to_string(d_diff) +
                       " swa=" + std::to_string(s_diff) + " sparse=" + std::to_string(p_diff) +
                       " shared=" + std::to_string(sh_diff) + ")");
        }

        expect(saw_group_pool, "d_pos0 graph (R=" + std::to_string(R) + "): never exercised closed group pooling");
        expect(saw_sparse_select, "d_pos0 graph (R=" + std::to_string(R) + "): never exercised sparse radix selection");

        ck(cudaGraphExecDestroy(graph_exec), "dpos0 destroy exec");
        ck(cudaGraphDestroy(graph), "dpos0 destroy graph");
        ck(cudaStreamDestroy(gs), "dpos0 destroy stream");
        std::cout << "[PASS] mla_ops d_pos0 single-graph replay (R=" << R
                  << ", pos=0,17,511,520,2048): 0-ULP bit-exact across RoPE/store/pool/select/MLA(dense+SWA+sparse+shared)\n";
    };

    run_for_rows(1U);
    run_for_rows(4U);
}

// Test-local reference copy of the legacy t == 0 serial CSR builder for head-to-head R=2048 timing & 0-diff parity.
__global__ __launch_bounds__(256) void serial_ref_build_prefill_csr_kernel(
    const std::uint32_t* __restrict__ routes, std::uint32_t rows, std::uint32_t top_k,
    std::uint32_t experts, cuda_g128::PrefillCsrPlan csr, std::uint32_t* __restrict__ status) {
    const unsigned t = threadIdx.x;
    const std::uint32_t total = rows * top_k;
    constexpr unsigned kMaxFast = 1024U;
    if (experts <= kMaxFast) {
        __shared__ std::uint32_t s_counts[kMaxFast];
        __shared__ std::uint32_t s_offsets[kMaxFast + 1U];
        __shared__ std::uint32_t s_cursors[kMaxFast];
        __shared__ std::uint32_t s_tile_base[kMaxFast + 1U];

        for (std::uint32_t e = t; e < experts; e += 256U) s_counts[e] = 0U;
        __syncthreads();
        for (std::uint32_t i = t; i < total; i += 256U) {
            const std::uint32_t e = routes[i];
            if (e < experts) atomicAdd(&s_counts[e], 1U);
            else if (status != nullptr) atomicOr(status, 1U);
        }
        __syncthreads();
        if (t == 0U) {
            std::uint32_t off = 0U;
            std::uint32_t t_off = 0U;
            for (std::uint32_t e = 0U; e < experts; ++e) {
                const std::uint32_t c = s_counts[e];
                s_offsets[e] = off;
                s_cursors[e] = off;
                s_tile_base[e] = t_off;
                off += c;
                t_off += (c + cuda_g128::kPrefillTileM - 1U) / cuda_g128::kPrefillTileM;
            }
            s_offsets[experts] = off;
            s_tile_base[experts] = t_off;
            csr.offsets[experts] = off;
            csr.tile_begins[t_off] = off;
            *csr.tile_count = t_off;
        }
        __syncthreads();
        for (std::uint32_t e = t; e < experts; e += 256U) {
            const std::uint32_t c = s_counts[e];
            const std::uint32_t off = s_offsets[e];
            csr.counts[e] = c;
            csr.offsets[e] = off;
            const std::uint32_t tb = s_tile_base[e];
            const std::uint32_t nt = (c + cuda_g128::kPrefillTileM - 1U) / cuda_g128::kPrefillTileM;
            for (std::uint32_t k = 0U; k < nt; ++k) {
                if (tb + k < csr.max_tiles) {
                    csr.tile_experts[tb + k] = e;
                    csr.tile_begins[tb + k] = off + k * cuda_g128::kPrefillTileM;
                }
            }
        }
        if (t == 0U) {
            for (std::uint32_t i = 0U; i < total; ++i) {
                const std::uint32_t e = routes[i];
                if (e < experts) {
                    const std::uint32_t pos = s_cursors[e]++;
                    csr.sorted_rows[pos] = i / top_k;
                    csr.sorted_slots[pos] = i % top_k;
                }
            }
        }
    }
}

// ============================================================================================================
// Test 8: int4_g128 Prefill Scaling (kMaxPrefillRows=4096, Warp-Parallel Deterministic CSR, R=128..4096 Parity)
// ============================================================================================================

void test_int4_g128_prefill_r2048_scaling(std::mt19937& rng) {
    static_assert(cuda_g128::kMaxPrefillRows == 4096U, "kMaxPrefillRows must be 4096U");
    expect(cuda_g128::max_prefill_tiles(4096U, 16U, 512U) == 2560U,
           "tight max_prefill_tiles(4096, 16, 512) must be 2560 <= 65535");
    expect(cuda_g128::max_prefill_tiles(128U, 16U, 512U) == 576U,
           "tight max_prefill_tiles(128, 16, 512) must be 576");

    // 8A: Deterministic warp-parallel build_prefill_csr exact parity vs CPU oracle across R=128, 512, 1024, 2048, 4096
    //     + non-pow2 top_k=6 + E=1088 (>1024 fallback path) + invalid route sticky status bit.
    auto check_csr_case = [&](std::uint32_t R, std::uint32_t K, std::uint32_t E,
                              bool inject_invalid, const char* label) {
        const std::uint32_t total = R * K;
        std::vector<std::uint32_t> h_routes(total);
        std::uniform_int_distribution<std::uint32_t> edist(0U, E - 1U);
        for (std::uint32_t r = 0U; r < R; ++r) {
            for (std::uint32_t k = 0U; k < K; ++k) {
                // Mix heavy skewed experts (0..7) with uniform scatter to stress intra-warp & cross-warp collisions.
                h_routes[std::size_t{r} * K + k] = (k < 2U) ? (k & 1U) : edist(rng);
            }
        }
        if (inject_invalid && total > 37U) {
            h_routes[17U] = E;
            h_routes[total - 5U] = E + 99U;
        }

        // CPU golden reference CSR in exact ascending (row, slot) order.
        std::vector<std::uint32_t> ref_counts(E, 0U);
        for (std::uint32_t e : h_routes) {
            if (e < E) ++ref_counts[e];
        }
        std::vector<std::uint32_t> ref_offsets(E + 1U, 0U);
        std::vector<std::uint32_t> ref_cursors(E, 0U);
        std::vector<std::uint32_t> ref_tile_experts;
        std::vector<std::uint32_t> ref_tile_begins;
        std::uint32_t off = 0U;
        for (std::uint32_t e = 0U; e < E; ++e) {
            ref_offsets[e] = off;
            ref_cursors[e] = off;
            const std::uint32_t c = ref_counts[e];
            for (std::uint32_t b = 0U; b < c; b += cuda_g128::kPrefillTileM) {
                ref_tile_experts.push_back(e);
                ref_tile_begins.push_back(off + b);
            }
            off += c;
        }
        ref_offsets[E] = off;
        const std::uint32_t ref_tile_count = static_cast<std::uint32_t>(ref_tile_experts.size());
        ref_tile_begins.push_back(off);
        std::vector<std::uint32_t> ref_rows(off, 0U);
        std::vector<std::uint32_t> ref_slots(off, 0U);
        for (std::uint32_t i = 0U; i < total; ++i) {
            const std::uint32_t e = h_routes[i];
            if (e < E) {
                const std::uint32_t pos = ref_cursors[e]++;
                ref_rows[pos] = i / K;
                ref_slots[pos] = i % K;
            }
        }

        const std::size_t ws_bytes = cuda_g128::prefill_csr_workspace_bytes(R, K, E);
        DevBuf d_routes(total * sizeof(std::uint32_t));
        DevBuf d_csr1(ws_bytes), d_csr2(ws_bytes), d_status(sizeof(std::uint32_t));
        d_routes.upload(h_routes.data(), d_routes.bytes);
        const auto csr1 = cuda_g128::bind_prefill_csr_plan(d_csr1.ptr, R, K, E);
        const auto csr2 = cuda_g128::bind_prefill_csr_plan(d_csr2.ptr, R, K, E);

        ck(cuda_g128::enqueue_build_prefill_csr(d_routes.as<std::uint32_t>(), R, K, E, csr1, d_status.as<std::uint32_t>()),
           "build_prefill_csr run1");
        ck(cuda_g128::enqueue_build_prefill_csr(d_routes.as<std::uint32_t>(), R, K, E, csr2, nullptr),
           "build_prefill_csr run2");
        ck(cudaDeviceSynchronize(), "build_prefill_csr sync");

        auto dl = [](const std::uint32_t* dev, std::size_t n) {
            std::vector<std::uint32_t> v(n);
            if (n > 0U) ck(cudaMemcpy(v.data(), dev, n * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "csr D2H");
            return v;
        };
        const auto got_tc1 = dl(csr1.tile_count, 1U)[0];
        const auto got_tc2 = dl(csr2.tile_count, 1U)[0];
        const auto got_cnt = dl(csr1.counts, E);
        const auto got_off = dl(csr1.offsets, E + 1U);
        const auto got_te = dl(csr1.tile_experts, ref_tile_count);
        const auto got_tb = dl(csr1.tile_begins, ref_tile_count + 1U);
        const auto got_rows1 = dl(csr1.sorted_rows, off);
        const auto got_slots1 = dl(csr1.sorted_slots, off);
        const auto got_rows2 = dl(csr2.sorted_rows, off);
        const auto got_slots2 = dl(csr2.sorted_slots, off);
        const auto st_h = d_status.download<std::uint32_t>(1U)[0];

        const bool exact = (got_tc1 == ref_tile_count) && (got_tc2 == ref_tile_count) &&
                           (got_cnt == ref_counts) && (got_off == ref_offsets) &&
                           (got_te == ref_tile_experts) && (got_tb == ref_tile_begins) &&
                           (got_rows1 == ref_rows) && (got_slots1 == ref_slots) &&
                           (got_rows2 == got_rows1) && (got_slots2 == got_slots1) &&
                           (st_h == (inject_invalid ? 1U : 0U));
        expect(exact, std::string(label) + ": exact deterministic CSR mismatch");
        std::cout << "[PASS] " << label << ": tiles=" << got_tc1 << "/" << csr1.max_tiles
                  << " valid=" << off << " status=" << st_h << " (0 diffs vs CPU & repeat)\n";
    };

    check_csr_case(128U, 16U, 512U, false, "build_prefill_csr R=128  E=512 K=16");
    check_csr_case(512U, 16U, 512U, false, "build_prefill_csr R=512  E=512 K=16");
    check_csr_case(1024U, 16U, 512U, false, "build_prefill_csr R=1024 E=512 K=16");
    check_csr_case(2048U, 16U, 512U, false, "build_prefill_csr R=2048 E=512 K=16");
    check_csr_case(4096U, 16U, 512U, false, "build_prefill_csr R=4096 E=512 K=16");
    check_csr_case(512U, 6U, 512U, true, "build_prefill_csr R=512  E=512 K=6  (non-pow2 + invalid)");
    check_csr_case(512U, 16U, 1088U, true, "build_prefill_csr R=512  E=1088 K=16 (fallback + invalid)");

    // 8B: enqueue_moe_prefill correctness & determinism at R=128, 512, 2048 (L=1536, I=1536, E=64, K=16)
    //     plus R=4096 ceiling check & R=4097 rejection check.
    {
        constexpr std::uint32_t L = 1536U, I = 1536U, E = 64U, K = 16U;
        const auto bank = make_expert_bank(E, L, I, rng, true);
        DevBuf d_gu(bank.gate_up.blocks.size()), d_dn(bank.down.blocks.size());
        d_gu.upload(bank.gate_up.blocks.data(), d_gu.bytes);
        d_dn.upload(bank.down.blocks.data(), d_dn.bytes);

        constexpr std::uint32_t kMaxTestR = 2048U;
        std::normal_distribution<float> nd(0.0F, 1.1F);
        std::uniform_real_distribution<float> wd(0.02F, 0.25F);
        std::vector<float> h_x(std::size_t{kMaxTestR} * L);
        std::vector<float> h_rw(std::size_t{kMaxTestR} * K);
        std::vector<std::uint32_t> h_routes(std::size_t{kMaxTestR} * K);
        for (float& v : h_x) v = nd(rng);
        for (float& v : h_rw) v = wd(rng);
        for (std::uint32_t r = 0U; r < kMaxTestR; ++r) {
            for (std::uint32_t k = 0U; k < K; ++k) {
                h_routes[std::size_t{r} * K + k] = (r * 7U + k * 3U) % E;
            }
        }

        DevBuf d_x(h_x.size() * 4ULL), d_rw(h_rw.size() * 4ULL), d_routes(h_routes.size() * 4ULL),
            d_act(std::size_t{kMaxTestR} * K * I * 4ULL), d_raw(std::size_t{kMaxTestR} * K * L * 4ULL),
            d_comb(std::size_t{kMaxTestR} * L * 4ULL), d_comb2(std::size_t{kMaxTestR} * L * 4ULL),
            d_csr(cuda_g128::prefill_csr_workspace_bytes(kMaxTestR, K, E)), d_status(4ULL);
        d_x.upload(h_x.data(), d_x.bytes);
        d_rw.upload(h_rw.data(), d_rw.bytes);
        d_routes.upload(h_routes.data(), d_routes.bytes);

        cuda_g128::MoeBindings b{};
        b.input = d_x.as<float>();
        b.gate = d_gu.as<std::uint8_t>();
        b.down = d_dn.as<std::uint8_t>();
        b.routes = d_routes.as<std::uint32_t>();
        b.route_weights = d_rw.as<float>();
        b.act_scratch = d_act.as<float>();
        b.rawdots = d_raw.as<float>();
        b.combined = d_comb.as<float>();
        b.status = d_status.as<std::uint32_t>();
        b.fused_gate_up = true;
        b.swiglu_limit = 10.0F;
        b.combine_mode = cuda_g128::CombineMode::plain_f32;

        for (std::uint32_t R : {128U, 512U, 2048U}) {
            const auto csr = cuda_g128::bind_prefill_csr_plan(d_csr.ptr, R, K, E);
            ck(cuda_g128::enqueue_moe_prefill({L, I, E, K, R}, b, csr), "prefill scaling parity");
            ck(cudaDeviceSynchronize(), "prefill scaling sync");

            // Check 4 boundary/interior rows against host exact_dequant reference.
            const std::array<std::uint32_t, 4> probe_rows = {0U, 1U, R / 2U, R - 1U};
            double min_cos = 1.0;
            double max_abs = 0.0;
            std::vector<float> ref_row(L), got_row(L);
            for (std::uint32_t r : probe_rows) {
                auto st = moe_g128::project_routed_experts(
                    bank, std::span(h_x).subspan(std::size_t{r} * L, L),
                    std::span(h_routes).subspan(std::size_t{r} * K, K),
                    std::span(h_rw).subspan(std::size_t{r} * K, K),
                    1U, K, 10.0F, ref_row, moe_g128::DotMode::exact_dequant);
                expect(static_cast<bool>(st), "scaling host ref ok");
                ck(cudaMemcpy(got_row.data(), d_comb.as<float>() + std::size_t{r} * L, L * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "scaling D2H row");
                const auto ps = compare_f32(ref_row, got_row);
                min_cos = std::min(min_cos, ps.cosine);
                max_abs = std::max(max_abs, ps.max_abs);
            }
            expect(min_cos > 0.99999, "prefill scaling R=" + std::to_string(R) + " cosine > 0.99999");

            // Determinism check across two runs at R=2048 (must be 0 ULP bit-identical!).
            std::size_t det_diffs = 0U;
            if (R == 2048U) {
                auto b2 = b;
                b2.combined = d_comb2.as<float>();
                ck(cuda_g128::enqueue_moe_prefill({L, I, E, K, R}, b2, csr), "prefill R=2048 repeat");
                ck(cudaDeviceSynchronize(), "prefill R=2048 repeat sync");
                const auto run1 = d_comb.download<float>(std::size_t{R} * L);
                const auto run2 = d_comb2.download<float>(std::size_t{R} * L);
                det_diffs = compare_f32(run1, run2).bit_diffs;
                expect(det_diffs == 0U, "prefill R=2048 repeat run must be 0 ULP deterministic");
            }
            std::cout << "[PASS] enqueue_moe_prefill R=" << std::setw(4) << R
                      << " (L=1536,I=1536,E=64,K=16): min_cos=" << std::setprecision(9) << min_cos
                      << " max_abs=" << std::scientific << max_abs << std::fixed;
            if (R == 2048U) std::cout << " repeat_bit_diffs=" << det_diffs;
            std::cout << "\n";
        }
        expect(d_status.download<std::uint32_t>(1U)[0] == 0U, "prefill scaling status == 0");

        // Reject R > kMaxPrefillRows cleanly with cudaErrorInvalidValue.
        const auto csr_max = cuda_g128::bind_prefill_csr_plan(d_csr.ptr, kMaxTestR, K, E);
        const cudaError_t err_over =
            cuda_g128::enqueue_moe_prefill({L, I, E, K, cuda_g128::kMaxPrefillRows + 1U}, b, csr_max);
        expect(err_over == cudaErrorInvalidValue, "R = kMaxPrefillRows + 1 must return cudaErrorInvalidValue");
    }

    // 8C: Ceiling R=4096 end-to-end enqueue_moe_prefill parity check (compact L=256, I=256, E=32, K=16).
    {
        constexpr std::uint32_t L = 256U, I = 256U, E = 32U, K = 16U, R = cuda_g128::kMaxPrefillRows;
        const auto bank = make_expert_bank(E, L, I, rng, true);
        std::normal_distribution<float> nd(0.0F, 1.0F);
        std::uniform_real_distribution<float> wd(0.02F, 0.25F);
        std::vector<float> h_x(std::size_t{R} * L), h_rw(std::size_t{R} * K);
        std::vector<std::uint32_t> h_routes(std::size_t{R} * K);
        for (float& v : h_x) v = nd(rng);
        for (float& v : h_rw) v = wd(rng);
        for (std::uint32_t r = 0U; r < R; ++r) {
            for (std::uint32_t k = 0U; k < K; ++k) h_routes[std::size_t{r} * K + k] = (r * 5U + k) % E;
        }
        DevBuf d_gu(bank.gate_up.blocks.size()), d_dn(bank.down.blocks.size()),
            d_x(h_x.size() * 4ULL), d_rw(h_rw.size() * 4ULL), d_routes(h_routes.size() * 4ULL),
            d_act(std::size_t{R} * K * I * 4ULL), d_raw(std::size_t{R} * K * L * 4ULL),
            d_comb(std::size_t{R} * L * 4ULL), d_csr(cuda_g128::prefill_csr_workspace_bytes(R, K, E)),
            d_status(4ULL);
        d_gu.upload(bank.gate_up.blocks.data(), d_gu.bytes);
        d_dn.upload(bank.down.blocks.data(), d_dn.bytes);
        d_x.upload(h_x.data(), d_x.bytes);
        d_rw.upload(h_rw.data(), d_rw.bytes);
        d_routes.upload(h_routes.data(), d_routes.bytes);

        cuda_g128::MoeBindings b{};
        b.input = d_x.as<float>();
        b.gate = d_gu.as<std::uint8_t>();
        b.down = d_dn.as<std::uint8_t>();
        b.routes = d_routes.as<std::uint32_t>();
        b.route_weights = d_rw.as<float>();
        b.act_scratch = d_act.as<float>();
        b.rawdots = d_raw.as<float>();
        b.combined = d_comb.as<float>();
        b.status = d_status.as<std::uint32_t>();
        b.fused_gate_up = true;
        b.swiglu_limit = 10.0F;
        b.combine_mode = cuda_g128::CombineMode::plain_f32;

        const auto csr = cuda_g128::bind_prefill_csr_plan(d_csr.ptr, R, K, E);
        ck(cuda_g128::enqueue_moe_prefill({L, I, E, K, R}, b, csr), "prefill ceiling R=4096");
        ck(cudaDeviceSynchronize(), "prefill ceiling sync");

        double min_cos = 1.0;
        std::vector<float> ref_row(L), got_row(L);
        for (std::uint32_t r : {0U, 2047U, 4095U}) {
            auto st = moe_g128::project_routed_experts(
                bank, std::span(h_x).subspan(std::size_t{r} * L, L),
                std::span(h_routes).subspan(std::size_t{r} * K, K),
                std::span(h_rw).subspan(std::size_t{r} * K, K),
                1U, K, 10.0F, ref_row, moe_g128::DotMode::exact_dequant);
            expect(static_cast<bool>(st), "ceiling host ref ok");
            ck(cudaMemcpy(got_row.data(), d_comb.as<float>() + std::size_t{r} * L, L * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "ceiling D2H row");
            min_cos = std::min(min_cos, compare_f32(ref_row, got_row).cosine);
        }
        expect(min_cos > 0.99999 && d_status.download<std::uint32_t>(1U)[0] == 0U,
               "prefill ceiling R=4096 parity failed");
        std::cout << "[PASS] enqueue_moe_prefill ceiling R=4096 (L=256,I=256,E=32,K=16): min_cos="
                  << std::setprecision(9) << min_cos << "\n" << std::fixed;
    }
}

// ============================================================================================================
// Benchmark: Real RTX PRO 6000 Blackwell (sm_120a) at exact Hy4.1-flash-INT4 geometry
// ============================================================================================================

template <class Fn>
double bench_us(Fn&& fn, int warmup = 15, int iters = 60) {
    for (int i = 0; i < warmup; ++i) fn();
    ck(cudaDeviceSynchronize(), "bench warmup");
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event create");
    ck(cudaEventCreate(&t1), "event create");
    ck(cudaEventRecord(t0), "event record");
    for (int i = 0; i < iters; ++i) fn();
    ck(cudaEventRecord(t1), "event record");
    ck(cudaEventSynchronize(t1), "event sync");
    float ms = 0.0F;
    ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
    ck(cudaEventDestroy(t0), "destroy");
    ck(cudaEventDestroy(t1), "destroy");
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
}

void run_rtx_benchmarks(std::mt19937& rng) {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::cout << "\n=== RTX Blackwell (sm_" << prop.major << prop.minor << ") Hy4.1-flash-INT4 Core Benchmarks ===\n";
    std::cout << "Device: " << prop.name << " | SMs: " << prop.multiProcessorCount
              << " | VRAM: " << (prop.totalGlobalMem >> 20) << " MiB | L2: " << (prop.l2CacheSize >> 20) << " MiB\n";

    // Allocate full 512-expert Hy4.1 layer: L=1536, I=1536, E=512, K=16 (~1.925 GB total weights).
    constexpr std::uint32_t L = 1536, I = 1536, E = 512, K = 16;
    const std::size_t gu_row_bytes = g128::row_block_bytes(L);  // 816 B
    const std::size_t dn_row_bytes = g128::row_block_bytes(I);  // 816 B
    const std::size_t expert_bytes = (2ULL * I * gu_row_bytes) + (std::size_t{L} * dn_row_bytes);  // 3,760,128 B
    const std::size_t total_gu_bytes = std::size_t{E} * 2U * I * gu_row_bytes;
    const std::size_t total_dn_bytes = std::size_t{E} * L * dn_row_bytes;

    DevBuf d_gu(total_gu_bytes), d_dn(total_dn_bytes);
    // Fill with non-zero realistic bit pattern directly on device (fast!).
    ck(cudaMemset(d_gu.ptr, 0x3C, total_gu_bytes), "memset gu");
    ck(cudaMemset(d_dn.ptr, 0x3C, total_dn_bytes), "memset dn");

    constexpr std::uint32_t kMaxR = 128;
    std::vector<float> h_x(std::size_t{kMaxR} * L, 0.25F);
    std::vector<float> h_rw(std::size_t{kMaxR} * K, 1.0F / K);
    DevBuf d_x(h_x.size() * 4ULL), d_rw(h_rw.size() * 4ULL),
        d_act(std::size_t{kMaxR} * K * I * 4ULL), d_raw(std::size_t{kMaxR} * K * L * 4ULL),
        d_comb(std::size_t{kMaxR} * L * 4ULL), d_routes(std::size_t{kMaxR} * K * 4ULL),
        d_plan(eu::plan_bytes), d_csr(cuda_g128::prefill_csr_workspace_bytes(kMaxR, K, E)), d_status(4ULL);
    d_x.upload(h_x.data(), d_x.bytes);
    d_rw.upload(h_rw.data(), d_rw.bytes);

    auto make_routes = [&](std::uint32_t R, bool skewed) {
        std::vector<std::uint32_t> r_ids(std::size_t{R} * K);
        std::vector<std::uint8_t> seen(E, 0);
        std::uint32_t unique = 0;
        for (std::uint32_t r = 0; r < R; ++r) {
            for (std::uint32_t k = 0; k < K; ++k) {
                std::uint32_t e = skewed ? ((k < 12U) ? k : (12U + ((r * 7U + k * 13U) % (E - 12U))))
                                         : ((r * 19U + k * 31U) % E);
                r_ids[std::size_t{r} * K + k] = e;
                if (!seen[e]) { seen[e] = 1; ++unique; }
            }
        }
        d_routes.upload(r_ids.data(), r_ids.size() * sizeof(std::uint32_t));
        return unique;
    };

    cuda_g128::MoeBindings b{};
    b.input = d_x.as<float>();
    b.gate = d_gu.as<std::uint8_t>();
    b.down = d_dn.as<std::uint8_t>();
    b.routes = d_routes.as<std::uint32_t>();
    b.route_weights = d_rw.as<float>();
    b.act_scratch = d_act.as<float>();
    b.rawdots = d_raw.as<float>();
    b.combined = d_comb.as<float>();
    b.status = d_status.as<std::uint32_t>();
    b.fused_gate_up = true;
    b.swiglu_limit = 10.0F;
    b.combine_mode = cuda_g128::CombineMode::bf16_steps;

    std::cout << std::fixed << std::setprecision(2);
    // R=1 Decode (cold-DRAM: rotate across 32 disjoint 16-expert slices = 512 experts = 1.925 GB >> 128 MiB L2)
    {
        constexpr int kSlices = 32;
        std::vector<std::uint32_t> rot_ids(kSlices * K);
        for (int s = 0; s < kSlices; ++s)
            for (std::uint32_t k = 0; k < K; ++k) rot_ids[s * K + k] = static_cast<std::uint32_t>(s * K + k);
        DevBuf d_rot_routes(rot_ids.size() * 4ULL);
        d_rot_routes.upload(rot_ids.data(), d_rot_routes.bytes);
        int slice = 0;
        const double us = bench_us(
            [&] {
                auto br = b;
                br.routes = d_rot_routes.as<std::uint32_t>() + (slice++ % kSlices) * K;
                ck(cuda_g128::enqueue_moe_decode_r1({L, I, E, K, 1U}, br), "b r1 cold");
            },
            16, 64);
        const double bytes = static_cast<double>(K) * static_cast<double>(expert_bytes);
        const double gbps = (bytes / 1e9) / (us * 1e-6);
        std::cout << "  MoE int4_g128 Decode R=1   (cold-DRAM 16 exp, "
                  << std::setw(6) << (bytes / 1e6) << " MB): "
                  << std::setw(7) << us << " us | " << std::setw(7) << gbps << " GB/s ("
                  << (gbps / 18.0) << "% of 1.8 TB/s)\n";

        // CUDA-Graph captured 32-slice cold-DRAM replay (eliminates host launch latency, true GPU steady-state)
        cudaStream_t gs = nullptr;
        ck(cudaStreamCreate(&gs), "graph stream");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal), "begin capture");
        for (int s = 0; s < kSlices; ++s) {
            auto br = b;
            br.routes = d_rot_routes.as<std::uint32_t>() + s * K;
            ck(cuda_g128::enqueue_moe_decode_r1({L, I, E, K, 1U}, br, gs), "graph r1");
        }
        ck(cudaStreamEndCapture(gs, &graph), "end capture");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph instantiate");
        const double g_us_all = bench_us([&] { ck(cudaGraphLaunch(exec, gs), "graph launch"); }, 2, 8);
        const double g_us = g_us_all / static_cast<double>(kSlices);
        const double g_gbps = (bytes / 1e9) / (g_us * 1e-6);
        std::cout << "  MoE int4_g128 Decode R=1   (CUDA-Graph cold,  "
                  << std::setw(6) << (bytes / 1e6) << " MB): "
                  << std::setw(7) << g_us << " us | " << std::setw(7) << g_gbps << " GB/s ("
                  << (g_gbps / 18.0) << "% of 1.8 TB/s)\n";
        ck(cudaGraphExecDestroy(exec), "destroy exec");
        ck(cudaGraphDestroy(graph), "destroy graph");
        ck(cudaStreamDestroy(gs), "destroy stream");
    }
    // R=4 & R=8 Verify Union (uniform m==1 AND skewed m>=2)
    for (std::uint32_t R : {4U, 8U}) {
        for (bool skewed : {false, true}) {
            const std::uint32_t u = make_routes(R, skewed);
            const double us =
                bench_us([&] { ck(cuda_g128::enqueue_moe_union({L, I, E, K, R}, b, d_plan.as<eu::Plan>()), "b union"); });
            const double bytes = static_cast<double>(u) * static_cast<double>(expert_bytes);
            const double gbps = (bytes / 1e9) / (us * 1e-6);
            std::cout << "  MoE int4_g128 Union  R=" << R << (skewed ? " [skew]" : " [unif]")
                      << " (unique=" << std::setw(3) << u << " exp, "
                      << std::setw(6) << (bytes / 1e6) << " MB): "
                      << std::setw(7) << us << " us | " << std::setw(7) << gbps << " GB/s ("
                      << (gbps / 18.0) << "% of 1.8 TB/s)\n";
        }
    }
    // R=32, 64, 128 Grouped Prefill (uniform + skewed)
    for (std::uint32_t R : {32U, 64U, 128U}) {
        for (bool skewed : {false, true}) {
            const std::uint32_t u = make_routes(R, skewed);
            const auto csr = cuda_g128::bind_prefill_csr_plan(d_csr.ptr, R, K, E);
            const double us = bench_us([&] { ck(cuda_g128::enqueue_moe_prefill({L, I, E, K, R}, b, csr), "b pf"); });
            const double bytes = static_cast<double>(u) * static_cast<double>(expert_bytes);
            const double gbps = (bytes / 1e9) / (us * 1e-6);
            const double flops = static_cast<double>(R) * K * (6.0 * L * I);
            const double tflops = (flops / 1e12) / (us * 1e-6);
            std::cout << "  MoE int4_g128 Prefill R=" << std::setw(3) << R << (skewed ? " [skew]" : " [unif]")
                      << " (unique=" << std::setw(3) << u << " exp): "
                      << std::setw(8) << us << " us | " << std::setw(7) << gbps << " GB/s | "
                      << std::setw(5) << tflops << " TFLOP/s\n";
        }
    }

    // Fused HC mix_partial + mix_collapse_rms benchmark (hidden=3072, streams=4)
    {
        const auto spec = strix::hy4::preset::hc_spec(strix::hc::Site::sublayer);
        const std::size_t flat = spec.flat();
        DevBuf d_stream(std::size_t{32} * flat * 4ULL), d_fn(spec.mix_rows() * flat * 4ULL),
            d_base(spec.mix_rows() * 4ULL), d_scale(spec.scale_count() * 4ULL),
            d_gain(spec.hidden * 4ULL), d_part(cuda_hc::mix_partial_floats(spec, 32U) * 4ULL),
            d_mix(32U * spec.mix_rows() * 4ULL), d_out(32U * spec.hidden * 4ULL);
        for (std::uint32_t R : {1U, 8U, 32U}) {
            cuda_hc::FusedHcRmsView v{};
            v.spec = spec;
            v.rows = R;
            v.stream = d_stream.as<float>();
            v.fn_f32 = d_fn.as<float>();
            v.base = d_base.as<float>();
            v.scale = d_scale.as<float>();
            v.gain = d_gain.as<float>();
            v.rms_eps = 1e-5F;
            v.partial = d_part.as<float>();
            v.mixes = d_mix.as<float>();
            v.output = d_out.as<float>();
            const double us = bench_us([&] { ck(cuda_hc::enqueue_mix_collapse_rms(v), "b hc"); });
            std::cout << "  Fused HC mix+collapse+RMSNorm (hidden=3072, R=" << std::setw(2) << R << "): "
                      << std::setw(6) << us << " us\n";
        }
    }

    // Engram row_prep head_rms_bf16 benchmark (16 heads x 96 elements)
    {
        DevBuf d_in(32ULL * 16ULL * 192ULL), d_w(16ULL * 96ULL * 4ULL), d_out(32ULL * 16ULL * 96ULL * 4ULL);
        for (auto sc : {strix::engram::RowScale::bf16, strix::engram::RowScale::i8_bf16_per_row}) {
            const char* name = (sc == strix::engram::RowScale::bf16) ? "bf16 (192B)" : "i8_bf16 (98B)";
            for (std::uint32_t R : {1U, 8U, 32U}) {
                strix::engram::RowPrepView v{strix::engram::RowPrepForm::head_rms_bf16, {96U, sc},
                                             d_in.as<std::uint8_t>(), R * 16ULL, d_out.as<float>(),
                                             d_w.as<float>(), 16U, 1e-5F};
                const double us = bench_us([&] { ck(cuda_engram::enqueue_row_prep(v), "b engram"); });
                std::cout << "  Engram row_prep head_rms_bf16 " << name << " (R=" << std::setw(2) << R << "): "
                          << std::setw(6) << us << " us\n";
            }
        }
    }

    // Wave-A Benchmarks: Q8_0 linear multi, head_q8_linear, MLA attention, DFly2 full_vocab_lc_argmax
    {
        // 1. Q8_0 linear multi (cold-DRAM rotating across 4x 53.5 MB SWA attn_output 16384->3072 = 214 MB >> 128 MiB L2)
        constexpr std::uint32_t kIn = 16384U, kOut = 3072U, kCopies = 4U;
        const std::size_t mat_bytes = std::size_t{kOut} * (kIn / 32U) * 34U;
        DevBuf d_w(mat_bytes * kCopies), d_x(8ULL * kIn * 4ULL), d_y(8ULL * kOut * 4ULL);
        ck(cudaMemset(d_w.ptr, 0x3C, d_w.bytes), "memset q8w");
        ck(cudaMemset(d_x.ptr, 0x3C, d_x.bytes), "memset q8x");
        for (std::uint32_t R : {1U, 4U, 8U}) {
            int idx = 0;
            const double us = bench_us([&] {
                cuda_mla::Q8MultiDesc d{};
                d.w[0] = d_w.as<std::uint8_t>() + (idx++ % kCopies) * mat_bytes;
                d.y[0] = d_y.as<float>();
                d.out[0] = kOut;
                d.n = 1U;
                d.round_bf16 = true;
                ck(cuda_mla::enqueue_q8_linear_f32_multi(d, d_x.as<float>(), kIn, R), "b q8 swa");
            }, 8, 32);
            const double gbps = (static_cast<double>(mat_bytes) / 1e9) / (us * 1e-6);
            std::cout << "  Q8_0 linear SWA out (16384->3072, cold " << (mat_bytes / 1e6) << " MB, R=" << R << "): "
                      << std::setw(7) << us << " us | " << std::setw(7) << gbps << " GB/s\n";
        }
    }
    {
        // 2. Q8_0 linear multi (cold-DRAM 1536->3072, 32 copies = 160 MB >> 128 MiB L2)
        constexpr std::uint32_t kIn = 1536U, kOut = 3072U, kCopies = 32U;
        const std::size_t mat_bytes = std::size_t{kOut} * (kIn / 32U) * 34U;
        DevBuf d_w(mat_bytes * kCopies), d_x(8ULL * kIn * 4ULL), d_y(8ULL * kOut * 4ULL);
        ck(cudaMemset(d_w.ptr, 0x3C, d_w.bytes), "memset q8w2");
        ck(cudaMemset(d_x.ptr, 0x3C, d_x.bytes), "memset q8x2");
        for (std::uint32_t R : {1U, 4U, 8U}) {
            int idx = 0;
            const double us = bench_us([&] {
                cuda_mla::Q8MultiDesc d{};
                d.w[0] = d_w.as<std::uint8_t>() + (idx++ % kCopies) * mat_bytes;
                d.y[0] = d_y.as<float>();
                d.out[0] = kOut;
                d.n = 1U;
                d.round_bf16 = true;
                ck(cuda_mla::enqueue_q8_linear_f32_multi(d, d_x.as<float>(), kIn, R), "b q8 moe");
            }, 16, 64);
            const double gbps = (static_cast<double>(mat_bytes) / 1e9) / (us * 1e-6);
            std::cout << "  Q8_0 linear MoE/sh  ( 1536->3072, cold " << std::setw(5) << (mat_bytes / 1e6) << " MB, R=" << R << "): "
                      << std::setw(7) << us << " us | " << std::setw(7) << gbps << " GB/s\n";
        }
    }
    {
        // 3. Head Q8_0 linear (k_b H=64 192->512 and v_b H=64 512->192, cold-DRAM 24 copies = 160 MB)
        constexpr std::uint32_t kH = 64U, kCopies = 24U;
        for (bool is_kb : {true, false}) {
            const std::uint32_t hin = is_kb ? 192U : 512U;
            const std::uint32_t hout = is_kb ? 512U : 192U;
            const std::size_t mat_bytes = std::size_t{kH} * hout * (hin / 32U) * 34U;
            DevBuf d_w(mat_bytes * kCopies), d_x(8ULL * kH * hin * 4ULL), d_y(8ULL * kH * hout * 4ULL);
            ck(cudaMemset(d_w.ptr, 0x3C, d_w.bytes), "memset hq8w");
            ck(cudaMemset(d_x.ptr, 0x3C, d_x.bytes), "memset hq8x");
            for (std::uint32_t R : {1U, 4U, 8U}) {
                int idx = 0;
                const double us = bench_us([&] {
                    ck(cuda_mla::enqueue_head_q8_linear_f32(
                           d_w.as<std::uint8_t>() + (idx++ % kCopies) * mat_bytes,
                           d_x.as<float>(), d_y.as<float>(), R, kH, hin, hout,
                           kH * hin, hin, kH * hout, hout, false),
                       "b head_q8");
                }, 16, 64);
                const double gbps = (static_cast<double>(mat_bytes) / 1e9) / (us * 1e-6);
                std::cout << "  Head Q8_0 " << (is_kb ? "k_b (64x192->512" : "v_b (64x512->192")
                          << ", cold " << (mat_bytes / 1e6) << " MB, R=" << R << "): "
                          << std::setw(7) << us << " us | " << std::setw(7) << gbps << " GB/s\n";
            }
        }
    }
    {
        // 4. MLA attention (SWA H=64 win=512, DSA dense H=32 pos0=1024, DSA shared-sparse H=32 cnt=2048)
        constexpr std::uint32_t kLat = 512U, kRow = 576U, kMaxSplits = 16U, kCache = 4096U;
        DevBuf d_qt(8ULL * 64ULL * kRow * 2ULL), d_lat(std::size_t{kCache} * kRow * 2ULL),
            d_sinks(64ULL * 4ULL), d_out(8ULL * 64ULL * kLat * 4ULL),
            d_sm(8ULL * 64ULL * kMaxSplits * 4ULL), d_sl(8ULL * 64ULL * kMaxSplits * 4ULL),
            d_so(8ULL * 64ULL * kMaxSplits * kLat * 4ULL),
            d_spl(2048ULL * 4ULL), d_spc(4ULL);
        ck(cudaMemset(d_qt.ptr, 0x3C, d_qt.bytes), "memset mla qt");
        ck(cudaMemset(d_lat.ptr, 0x3C, d_lat.bytes), "memset mla lat");
        std::vector<std::uint32_t> h_spl(2048U);
        for (std::uint32_t i = 0; i < 2048U; ++i) h_spl[i] = i;
        std::uint32_t h_cnt = 2048U;
        d_spl.upload(h_spl.data(), d_spl.bytes);
        d_spc.upload(&h_cnt, 4ULL);

        for (std::uint32_t R : {1U, 4U, 8U}) {
            cuda_mla::MlaAttentionParams ap{};
            ap.qt = d_qt.as<std::uint16_t>();
            ap.latent = d_lat.as<std::uint16_t>();
            ap.sinks = d_sinks.as<float>();
            ap.out = d_out.as<float>();
            ap.split_m = d_sm.as<float>();
            ap.split_l = d_sl.as<float>();
            ap.split_o = d_so.as<float>();
            ap.rows = R;
            ap.heads = 64U;
            ap.pos0 = 1024U;
            ap.window = 512U;
            ap.ring_mask = 511U;
            ap.max_splits = kMaxSplits;
            ap.scale = 0.0625F;
            const double us_swa = bench_us([&] { ck(cuda_mla::enqueue_mla_attention(ap), "b mla swa"); });
            std::cout << "  MLA Attn SWA (H=64, win=512, R=" << R << "): " << std::setw(7) << us_swa << " us\n";

            ap.heads = 32U;
            ap.window = 0U;
            ap.ring_mask = 0U;
            ap.pos0 = 1024U;
            const double us_dsa = bench_us([&] { ck(cuda_mla::enqueue_mla_attention(ap), "b mla dsa"); });
            std::cout << "  MLA Attn DSA (H=32, pos=1024, R=" << R << "): " << std::setw(7) << us_dsa << " us\n";

            ap.sparse_lists = d_spl.as<std::uint32_t>();
            ap.sparse_counts = d_spc.as<std::uint32_t>();
            ap.list_stride = 2048U;
            ap.pos0 = 2048U;
            ap.shared_sparse_list = true;
            const double us_sp = bench_us([&] { ck(cuda_mla::enqueue_mla_attention(ap), "b mla sp"); });
            std::cout << "  MLA Attn SharedSparse (H=32, cnt=2048, R=" << R << "): " << std::setw(7) << us_sp << " us\n";
        }
    }
    {
        // 5. DFly2 full_vocab_lc_argmax (V=120832, lc_rank=128, int4_g128 = 8.22 MB L2-resident)
        constexpr std::uint32_t kV = 120832U, kRank = 128U;
        const std::size_t i4_bytes = std::size_t{kV} * g128::row_block_bytes(kRank);
        DevBuf d_base(std::size_t{kV} * 4ULL), d_lc(i4_bytes), d_lat(kRank * 4ULL),
            d_part(cuda_bc::kFullLogitCorrMaxBlocks * sizeof(strix::head_argmax::Pick)),
            d_tok(4ULL), d_stat(4ULL);
        ck(cudaMemset(d_base.ptr, 0x3C, d_base.bytes), "memset lc base");
        ck(cudaMemset(d_lc.ptr, 0x3C, d_lc.bytes), "memset lc w");
        ck(cudaMemset(d_lat.ptr, 0x3C, d_lat.bytes), "memset lc lat");
        const double us = bench_us([&] {
            ck(cuda_bc::enqueue_full_vocab_lc_argmax(d_base.as<float>(), d_lc.as<std::uint8_t>(),
                                                     cuda_bc::LogitCorrWeightFormat::int4_g128,
                                                     d_lat.as<float>(), 0.5F, kV, kRank,
                                                     d_part.as<strix::head_argmax::Pick>(),
                                                     d_tok.as<std::uint32_t>(), d_stat.as<std::uint32_t>()),
               "b lc argmax");
        }, 20, 100);
        std::cout << "  DFly2 full_vocab_lc_argmax int4_g128 (V=120832, R=128, 8.22 MB): "
                  << std::setw(7) << us << " us\n";
    }
    (void)rng;
}

void run_wave_b1_benchmarks(std::mt19937& rng) {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::cout << "\n=== Wave-B1 RTX PRO 6000 (sm_" << prop.major << prop.minor << ", "
              << prop.multiProcessorCount << " SMs, L2=" << (prop.l2CacheSize >> 20)
              << " MiB) Benchmarks ===\n" << std::fixed << std::setprecision(2);

    // 1. HC boundary: Unfused (hc_expand + mix_collapse_rms) vs Fused (hc_expand_mix_collapse_rms), CUDA-Graph 16 sites
    std::cout << "\n-- [1] Fused hc_expand_mix_collapse_rms vs Unfused (hidden=3072, 16-site CUDA Graph) --\n";
    {
        const auto spec = strix::hy4::preset::hc_spec(strix::hc::Site::sublayer);
        const std::size_t flat = spec.flat();
        constexpr int kSites = 16;
        DevBuf d_sub(32ULL * spec.hidden * 4ULL), d_x0(32ULL * flat * 4ULL), d_x1(32ULL * flat * 4ULL),
            d_pmix(32ULL * spec.mix_rows() * 4ULL), d_fn(std::size_t{kSites} * spec.mix_rows() * flat * 4ULL),
            d_base(spec.mix_rows() * 4ULL), d_scale(spec.scale_count() * 4ULL), d_gain(spec.hidden * 4ULL),
            d_part(cuda_hc::mix_partial_floats(spec, 32U) * 4ULL), d_mix(32ULL * spec.mix_rows() * 4ULL),
            d_out(32ULL * spec.hidden * 4ULL);
        ck(cudaMemset(d_x0.ptr, 0x3C, d_x0.bytes), "memset x0");
        ck(cudaMemset(d_fn.ptr, 0x3C, d_fn.bytes), "memset fn");

        cudaStream_t gs = nullptr;
        ck(cudaStreamCreate(&gs), "hc graph stream");
        for (std::uint32_t R : {1U, 4U, 8U, 32U}) {
            auto capture_and_time = [&](bool fused) {
                cudaGraph_t g = nullptr;
                cudaGraphExec_t ex = nullptr;
                ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal), "hc begin cap");
                for (int s = 0; s < kSites; ++s) {
                    float* src = (s & 1) ? d_x1.as<float>() : d_x0.as<float>();
                    float* dst = (s & 1) ? d_x0.as<float>() : d_x1.as<float>();
                    cuda_hc::FusedHcRmsView v{};
                    v.spec = spec;
                    v.rows = R;
                    v.stream = dst;
                    v.fn_f32 = d_fn.as<float>() + static_cast<std::size_t>(s) * spec.mix_rows() * flat;
                    v.base = d_base.as<float>();
                    v.scale = d_scale.as<float>();
                    v.gain = d_gain.as<float>();
                    v.rms_eps = 1e-5F;
                    v.partial = d_part.as<float>();
                    v.mixes = d_mix.as<float>();
                    v.output = d_out.as<float>();
                    if (fused) {
                        ck(cuda_hc::enqueue_hc_expand_mix_collapse_rms(spec, d_sub.as<float>(), src,
                                                                       d_pmix.as<float>(), dst, v, gs),
                           "hc fused cap");
                    } else {
                        ck(cuda_hc::enqueue_hc_expand(spec, R, d_sub.as<float>(), src, d_pmix.as<float>(), dst, gs),
                           "hc exp cap");
                        ck(cuda_hc::enqueue_mix_collapse_rms(v, gs), "hc mix cap");
                    }
                }
                ck(cudaStreamEndCapture(gs, &g), "hc end cap");
                ck(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0), "hc inst");
                const double us = bench_us([&] { ck(cudaGraphLaunch(ex, gs), "hc launch"); }, 10, 80) / kSites;
                ck(cudaGraphExecDestroy(ex), "hc ex");
                ck(cudaGraphDestroy(g), "hc g");
                return us;
            };
            const double unfused_us = capture_and_time(false);
            const double fused_us = capture_and_time(true);
            std::cout << "  R=" << std::setw(2) << R << " | unfused=" << std::setw(6) << unfused_us
                      << " us | fused=" << std::setw(6) << fused_us << " us | speedup="
                      << std::setprecision(2) << (unfused_us / fused_us) << "x (84 sites saved: "
                      << ((unfused_us - fused_us) * 84.0 / 1000.0) << " ms)\n";
        }
        ck(cudaStreamDestroy(gs), "hc destroy stream");
    }

    // Helper: capture `steps` calls into a CUDA Graph and take median of 5 trials to reject WDDM spikes.
    auto graph_bench_us = [&](int steps, auto&& emit_step, int warmup = 4, int iters = 12) {
        cudaStream_t gs = nullptr;
        ck(cudaStreamCreate(&gs), "gb stream");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal), "gb begin");
        for (int s = 0; s < steps; ++s) emit_step(s, gs);
        ck(cudaStreamEndCapture(gs, &g), "gb end");
        ck(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0), "gb inst");
        for (int i = 0; i < warmup; ++i) ck(cudaGraphLaunch(ex, gs), "gb warm");
        ck(cudaStreamSynchronize(gs), "gb warm sync");
        cudaEvent_t t0, t1;
        ck(cudaEventCreate(&t0), "gb e0");
        ck(cudaEventCreate(&t1), "gb e1");
        std::array<double, 5> trials{};
        for (double& tr : trials) {
            ck(cudaEventRecord(t0, gs), "gb r0");
            for (int i = 0; i < iters; ++i) ck(cudaGraphLaunch(ex, gs), "gb run");
            ck(cudaEventRecord(t1, gs), "gb r1");
            ck(cudaEventSynchronize(t1), "gb sync");
            float ms = 0.0F;
            ck(cudaEventElapsedTime(&ms, t0, t1), "gb elapsed");
            tr = (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters * steps);
        }
        std::sort(trials.begin(), trials.end());
        ck(cudaEventDestroy(t0), "gb d0");
        ck(cudaEventDestroy(t1), "gb d1");
        ck(cudaGraphExecDestroy(ex), "gb dex");
        ck(cudaGraphDestroy(g), "gb dg");
        ck(cudaStreamDestroy(gs), "gb ds");
        return trials[2];
    };

    // 2. 512-row BF16 Router (512 x 3072, R=1..8): dense_fp32_rows_grid vs dense_rows(fp32) vs mma1 vs mma3
    //    Uses 64-layer weight ring (64 x 3 MiB = 192 MiB > 128 MiB L2) in a CUDA Graph for cold-DRAM GPU timing.
    std::cout << "\n-- [2] 512-row BF16 Router (512x3072, cold-DRAM 64-layer graph = 192 MiB) --\n";
    {
        constexpr std::uint32_t kOut = 512U, kIn = 3072U, kRing = 64U;
        const std::size_t mat_bytes = std::size_t{kOut} * kIn * 2ULL;
        DevBuf d_w(kRing * mat_bytes), d_x(8ULL * kIn * 4ULL), d_y(8ULL * kOut * 4ULL);
        ck(cudaMemset(d_w.ptr, 0x3C, d_w.bytes), "memset router w");
        ck(cudaMemset(d_x.ptr, 0x3C, d_x.bytes), "memset router x");

        for (std::uint32_t R : {1U, 2U, 3U, 4U, 8U}) {
            auto w_at = [&](int s) {
                return cc::DenseWeight{d_w.as<std::uint8_t>() + static_cast<std::size_t>(s % kRing) * mat_bytes,
                                       cc::WeightFormat::bf16, kOut, kIn};
            };
            const double us_grid = graph_bench_us(
                kRing, [&](int s, cudaStream_t st) { ck(cc::dense_fp32_rows_grid(w_at(s), d_x.as<float>(), d_y.as<float>(), R, st), "r grid"); });
            const double us_fp32 = graph_bench_us(
                kRing, [&](int s, cudaStream_t st) { ck(cc::dense_rows(w_at(s), d_x.as<float>(), d_y.as<float>(), R, nullptr, st, cc::DenseArith::fp32), "r fp32"); });
            const double us_mma1 = graph_bench_us(
                kRing, [&](int s, cudaStream_t st) { ck(cc::dense_rows(w_at(s), d_x.as<float>(), d_y.as<float>(), R, nullptr, st, cc::DenseArith::mma1), "r mma1"); });
            const double us_mma3 = graph_bench_us(
                kRing, [&](int s, cudaStream_t st) { ck(cc::dense_rows(w_at(s), d_x.as<float>(), d_y.as<float>(), R, nullptr, st, cc::DenseArith::mma3), "r mma3"); });
            const double gbps_grid = (static_cast<double>(mat_bytes) / 1e9) / (us_grid * 1e-6);
            std::cout << "  R=" << R << " | rows_grid=" << std::setw(6) << us_grid << " us (" << std::setw(6)
                      << gbps_grid << " GB/s) | dense_fp32=" << std::setw(6) << us_fp32
                      << " us | mma1=" << std::setw(6) << us_mma1 << " us | mma3=" << std::setw(6) << us_mma3 << " us\n";
        }
    }

    // 3. dot_bf16 FMA vs non-FMA audit (120832 x 3072 BF16 lm_head, R=1 & R=8, BF16-in & raw FP32-in)
    std::cout << "\n-- [3] dot_bf16 Non-FMA (Order::dense8) vs FMA (__fmaf_rn) Audit (lm_head 120832x3072) --\n";
    {
        constexpr std::uint32_t kVocab = 120832U, kIn = 3072U;
        const std::size_t mat_bytes = std::size_t{kVocab} * kIn * 2ULL;  // 742.4 MB >> L2
        DevBuf d_w(mat_bytes), d_x_bf(8ULL * kIn * 4ULL), d_x_f32(8ULL * kIn * 4ULL),
            d_y0(8ULL * kVocab * 4ULL), d_y1(8ULL * kVocab * 4ULL);
        const auto w_slice = make_bf16_matrix(4096U, kIn, rng);
        for (std::size_t off = 0; off < mat_bytes; off += w_slice.size() * 2ULL) {
            const std::size_t cp = std::min(w_slice.size() * 2ULL, mat_bytes - off);
            ck(cudaMemcpy(d_w.as<std::uint8_t>() + off, w_slice.data(), cp, cudaMemcpyHostToDevice), "upload lm slice");
        }
        std::vector<float> x_bf_h(8ULL * kIn), x_f32_h(8ULL * kIn);
        std::normal_distribution<float> nd(0.0F, 1.0F);
        for (std::size_t i = 0; i < x_f32_h.size(); ++i) {
            x_f32_h[i] = nd(rng);
            x_bf_h[i] = strix::numeric::round_to_bf16(x_f32_h[i]);
        }
        d_x_bf.upload(x_bf_h.data(), d_x_bf.bytes);
        d_x_f32.upload(x_f32_h.data(), d_x_f32.bytes);

        auto run_audit = [&]<int R, int ORO>(const char* tag) {
            const dim3 grid((kVocab / ORO + 7U) / 8U), block(256U);
            const double us_nofma = graph_bench_us(
                4, [&](int, cudaStream_t st) { audit_dot_bf16_kernel<R, ORO, false><<<grid, block, 0, st>>>(d_w.as<std::uint16_t>(), d_x_bf.as<float>(), d_y0.as<float>(), kIn, kVocab, R); },
                2, 8);
            const double us_fma = graph_bench_us(
                4, [&](int, cudaStream_t st) { audit_dot_bf16_kernel<R, ORO, true><<<grid, block, 0, st>>>(d_w.as<std::uint16_t>(), d_x_bf.as<float>(), d_y1.as<float>(), kIn, kVocab, R); },
                2, 8);
            const auto st_bf = compare_f32(d_y0.download<float>(4096U), d_y1.download<float>(4096U));
            // Also check raw FP32 input difference (proving why CC_DENSE_FMA changes Order::dense8 for raw FP32).
            audit_dot_bf16_kernel<R, ORO, false><<<grid, block>>>(d_w.as<std::uint16_t>(), d_x_f32.as<float>(), d_y0.as<float>(), kIn, kVocab, R);
            audit_dot_bf16_kernel<R, ORO, true><<<grid, block>>>(d_w.as<std::uint16_t>(), d_x_f32.as<float>(), d_y1.as<float>(), kIn, kVocab, R);
            ck(cudaDeviceSynchronize(), "audit f32 sync");
            const auto st_f32 = compare_f32(d_y0.download<float>(4096U), d_y1.download<float>(4096U));
            std::cout << "  " << tag << " | non-FMA=" << std::setw(7) << us_nofma << " us ("
                      << std::setw(7) << (static_cast<double>(mat_bytes) / 1e9) / (us_nofma * 1e-6) << " GB/s)"
                      << " | FMA=" << std::setw(7) << us_fma << " us ("
                      << std::setw(7) << (static_cast<double>(mat_bytes) / 1e9) / (us_fma * 1e-6) << " GB/s)"
                      << " | speedup=" << (us_nofma / us_fma) << "x | bf16_in_diffs=" << st_bf.bit_diffs
                      << " | f32_in_diffs=" << st_f32.bit_diffs << " (max_abs=" << std::scientific
                      << std::setprecision(2) << st_f32.max_abs << ")\n" << std::fixed << std::setprecision(2);
        };
        run_audit.template operator()<1, 1>("R=1 ORO=1");
        run_audit.template operator()<8, 1>("R=8 ORO=1");
        run_audit.template operator()<8, 4>("R=8 ORO=4");

        // Also benchmark BF16 lm_head via cc::dense_rows: fp32 vs mma1 vs mma3 for R=1,2,4,8!
        std::cout << "\n-- [4] BF16 lm_head (120832x3072, 742.4 MB cold-DRAM, CUDA Graph): fp32 vs mma1 vs mma3 (R=1..8) --\n";
        const cc::DenseWeight lm_w{d_w.ptr, cc::WeightFormat::bf16, kVocab, kIn};
        for (std::uint32_t R : {1U, 2U, 4U, 8U}) {
            const double us_fp32 = graph_bench_us(
                4, [&](int, cudaStream_t st) { ck(cc::dense_rows(lm_w, d_x_bf.as<float>(), d_y0.as<float>(), R, nullptr, st, cc::DenseArith::fp32), "lm fp32"); },
                2, 8);
            const double us_mma1 = graph_bench_us(
                4, [&](int, cudaStream_t st) { ck(cc::dense_rows(lm_w, d_x_bf.as<float>(), d_y0.as<float>(), R, nullptr, st, cc::DenseArith::mma1), "lm mma1"); },
                2, 8);
            const double us_mma3 = graph_bench_us(
                4, [&](int, cudaStream_t st) { ck(cc::dense_rows(lm_w, d_x_bf.as<float>(), d_y0.as<float>(), R, nullptr, st, cc::DenseArith::mma3), "lm mma3"); },
                2, 8);
            const double gb = static_cast<double>(mat_bytes) / 1e9;
            std::cout << "  R=" << R << " | fp32=" << std::setw(7) << us_fp32 << " us (" << std::setw(7)
                      << gb / (us_fp32 * 1e-6) << " GB/s) | mma1=" << std::setw(7) << us_mma1 << " us ("
                      << std::setw(7) << gb / (us_mma1 * 1e-6) << " GB/s, " << (us_fp32 / us_mma1)
                      << "x) | mma3=" << std::setw(7) << us_mma3 << " us\n";
        }
    }

    // 5. DenseArith::mma1 (R=1,2,4,8) vs mla::q8_linear_f32 on Hy4 Q8_0 shapes (cold-DRAM graph ring >= 256 MiB)
    std::cout << "\n-- [5] Hy4 Q8_0 Shapes (cold-DRAM >= 256 MiB CUDA Graph): mla_f32 vs DenseArith::mma1 (R=1,2,4,8) --\n";
    {
        struct Q8Shape { const char* name; std::uint32_t out; std::uint32_t in; };
        const Q8Shape shapes[] = {
            {"3072x1024", 3072U, 1024U},
            {"1024x3072", 1024U, 3072U},
            {"3072x1536", 3072U, 1536U},
            {"1536x3072", 1536U, 3072U},
            {"6144x3072", 6144U, 3072U},
            {"8192x3072", 8192U, 3072U},
            {"3072x8192", 3072U, 8192U},
            {"3072x16384", 3072U, 16384U},
        };
        DevBuf d_x(8ULL * 16384ULL * 4ULL), d_y(8ULL * 8192ULL * 4ULL);
        ck(cudaMemset(d_x.ptr, 0x3C, d_x.bytes), "memset q8 x");
        for (const auto& sh : shapes) {
            const std::size_t mat_bytes = std::size_t{sh.out} * (sh.in / 32U) * 34ULL;
            const std::uint32_t ring = static_cast<std::uint32_t>(
                std::max<std::size_t>(6ULL, (256ULL * 1024ULL * 1024ULL + mat_bytes - 1ULL) / mat_bytes));
            DevBuf d_w(std::size_t{ring} * mat_bytes);
            ck(cudaMemset(d_w.ptr, 0x3C, d_w.bytes), "memset q8 ring");

            std::cout << "  Shape " << sh.name << " (" << (static_cast<double>(mat_bytes) / 1e6) << " MB, ring=" << ring << "):\n";
            for (std::uint32_t R : {1U, 2U, 4U, 8U}) {
                const double us_mla = graph_bench_us(
                    static_cast<int>(ring), [&](int s, cudaStream_t st) {
                        cuda_mla::Q8MultiDesc d{};
                        d.w[0] = d_w.as<std::uint8_t>() + static_cast<std::size_t>(s) * mat_bytes;
                        d.y[0] = d_y.as<float>();
                        d.out[0] = sh.out;
                        d.n = 1U;
                        d.round_bf16 = false;
                        ck(cuda_mla::enqueue_q8_linear_f32_multi(d, d_x.as<float>(), sh.in, R, st), "b mla q8");
                    },
                    3, 12);
                const double us_mma1 = graph_bench_us(
                    static_cast<int>(ring), [&](int s, cudaStream_t st) {
                        const cc::DenseWeight dw{d_w.as<std::uint8_t>() + static_cast<std::size_t>(s) * mat_bytes,
                                                 cc::WeightFormat::q8_0, sh.out, sh.in};
                        ck(cc::dense_rows(dw, d_x.as<float>(), d_y.as<float>(), R, nullptr, st, cc::DenseArith::mma1),
                           "b mma1 q8");
                    },
                    3, 12);
                const double gb = static_cast<double>(mat_bytes) / 1e9;
                std::cout << "    R=" << R << " | mla_f32=" << std::setw(7) << us_mla << " us (" << std::setw(7)
                          << gb / (us_mla * 1e-6) << " GB/s) | mma1=" << std::setw(7) << us_mma1 << " us ("
                          << std::setw(7) << gb / (us_mma1 * 1e-6) << " GB/s) | speedup="
                          << (us_mla / us_mma1) << "x\n";
            }
        }
    }

    // 6. R=1 Decode: q8_0_a8_kernel (__dp4a, kernel-only AND quantize+kernel) vs mla_f32 vs dense_fp32 (CUDA Graph >= 256 MiB)
    std::cout << "\n-- [6] R=1 Decode (cold-DRAM >= 256 MiB CUDA Graph): q8_0_a8 (__dp4a) vs mla_f32 vs dense_fp32 --\n";
    {
        struct R1Shape { const char* name; std::uint32_t out; std::uint32_t in; };
        const R1Shape r1_shapes[] = {
            {"3072x1024", 3072U, 1024U},
            {"3072x1536", 3072U, 1536U},
            {"1536x3072", 1536U, 3072U},
            {"8192x3072", 8192U, 3072U},
            {"3072x8192", 3072U, 8192U},
            {"3072x16384", 3072U, 16384U},
        };
        DevBuf d_x(16384ULL * 4ULL), d_codes(16384ULL), d_deltas((16384ULL / 32ULL) * 4ULL), d_y(8192ULL * 4ULL);
        ck(cudaMemset(d_x.ptr, 0x3C, d_x.bytes), "memset r1 x");
        for (const auto& sh : r1_shapes) {
            const std::size_t row_bytes = std::size_t{sh.in / 32U} * 34ULL;
            const std::size_t mat_bytes = std::size_t{sh.out} * row_bytes;
            const std::uint32_t ring = static_cast<std::uint32_t>(
                std::max<std::size_t>(6ULL, (256ULL * 1024ULL * 1024ULL + mat_bytes - 1ULL) / mat_bytes));
            DevBuf d_w(std::size_t{ring} * mat_bytes);
            ck(cudaMemset(d_w.ptr, 0x3C, d_w.bytes), "memset r1 ring");

            ck(cuda_q8a8::launch_quantize_a8(d_x.as<float>(), 1U, sh.in / 32U, sh.in,
                                             d_codes.as<std::int8_t>(), d_deltas.as<float>(), nullptr, sh.in, nullptr),
               "pre quant");
            const double us_mla = graph_bench_us(
                static_cast<int>(ring), [&](int s, cudaStream_t st) {
                    cuda_mla::Q8MultiDesc d{};
                    d.w[0] = d_w.as<std::uint8_t>() + static_cast<std::size_t>(s) * mat_bytes;
                    d.y[0] = d_y.as<float>();
                    d.out[0] = sh.out;
                    d.n = 1U;
                    d.round_bf16 = false;
                    ck(cuda_mla::enqueue_q8_linear_f32_multi(d, d_x.as<float>(), sh.in, 1U, st), "r1 mla");
                },
                3, 12);
            const double us_fp32 = graph_bench_us(
                static_cast<int>(ring), [&](int s, cudaStream_t st) {
                    const cc::DenseWeight dw{d_w.as<std::uint8_t>() + static_cast<std::size_t>(s) * mat_bytes,
                                             cc::WeightFormat::q8_0, sh.out, sh.in};
                    ck(cc::dense_rows(dw, d_x.as<float>(), d_y.as<float>(), 1U, nullptr, st, cc::DenseArith::fp32),
                       "r1 fp32");
                },
                3, 12);
            const double us_a8_only = graph_bench_us(
                static_cast<int>(ring), [&](int s, cudaStream_t st) {
                    const auto* wp = d_w.as<std::uint8_t>() + static_cast<std::size_t>(s) * mat_bytes;
                    ck(cuda_q8a8::launch_packed_q8_a8({wp, row_bytes, 0U, sh.out, sh.out, 0U, sh.in,
                                                       d_codes.as<std::int8_t>(), d_deltas.as<float>(), 1U, sh.in,
                                                       d_y.as<float>(), sh.out, false},
                                                      st),
                       "r1 a8");
                },
                3, 12);
            const double us_a8_full = graph_bench_us(
                static_cast<int>(ring), [&](int s, cudaStream_t st) {
                    const auto* wp = d_w.as<std::uint8_t>() + static_cast<std::size_t>(s) * mat_bytes;
                    ck(cuda_q8a8::launch_quantize_a8(d_x.as<float>(), 1U, sh.in / 32U, sh.in,
                                                     d_codes.as<std::int8_t>(), d_deltas.as<float>(), nullptr, sh.in, st),
                       "r1 q");
                    ck(cuda_q8a8::launch_packed_q8_a8({wp, row_bytes, 0U, sh.out, sh.out, 0U, sh.in,
                                                       d_codes.as<std::int8_t>(), d_deltas.as<float>(), 1U, sh.in,
                                                       d_y.as<float>(), sh.out, false},
                                                      st),
                       "r1 a8f");
                },
                3, 12);
            const double gb = static_cast<double>(mat_bytes) / 1e9;
            std::cout << "  " << std::setw(10) << sh.name << " | fp32=" << std::setw(6) << us_fp32
                      << " us | mla_f32=" << std::setw(6) << us_mla << " us (" << std::setw(7)
                      << gb / (us_mla * 1e-6) << " GB/s) | a8_dp4a=" << std::setw(6) << us_a8_only << " us ("
                      << std::setw(7) << gb / (us_a8_only * 1e-6) << " GB/s, " << (us_mla / us_a8_only)
                      << "x) | q+a8=" << std::setw(6) << us_a8_full << " us (" << (us_mla / us_a8_full) << "x)\n";
        }

        // Per-head k_b (H=32,64; 512x192, 204 B/row) and v_b (H=32,64; 256x512, 544 B/row)
        struct HeadShape { const char* name; std::uint32_t H; std::uint32_t out; std::uint32_t in; std::uint32_t x_hstride; };
        const HeadShape h_shapes[] = {
            {"k_b DSA (32x512x192)", 32U, 512U, 192U, 256U},
            {"k_b SWA (64x512x192)", 64U, 512U, 192U, 256U},
            {"v_b DSA (32x256x512)", 32U, 256U, 512U, 512U},
            {"v_b SWA (64x256x512)", 64U, 256U, 512U, 512U},
        };
        DevBuf d_hx(64ULL * 512ULL * 4ULL), d_hc(64ULL * 512ULL), d_hd(64ULL * 16ULL * 4ULL), d_hy(64ULL * 512ULL * 4ULL);
        ck(cudaMemset(d_hx.ptr, 0x3C, d_hx.bytes), "memset hx");
        for (const auto& hs : h_shapes) {
            const std::size_t row_bytes = std::size_t{hs.in / 32U} * 34ULL;
            const std::size_t mat_bytes = std::size_t{hs.H} * hs.out * row_bytes;
            const std::uint32_t ring = static_cast<std::uint32_t>(
                std::max<std::size_t>(6ULL, (256ULL * 1024ULL * 1024ULL + mat_bytes - 1ULL) / mat_bytes));
            DevBuf d_w(std::size_t{ring} * mat_bytes);
            ck(cudaMemset(d_w.ptr, 0x3C, d_w.bytes), "memset h ring");

            ck(cuda_q8a8::launch_quantize_a8(d_hx.as<float>(), hs.H, hs.in / 32U, hs.x_hstride,
                                             d_hc.as<std::int8_t>(), d_hd.as<float>(), nullptr, hs.in, nullptr),
               "pre h quant");
            const double us_head_f32 = graph_bench_us(
                static_cast<int>(ring), [&](int s, cudaStream_t st) {
                    const auto* wp = d_w.as<std::uint8_t>() + static_cast<std::size_t>(s) * mat_bytes;
                    ck(cuda_mla::enqueue_head_q8_linear_f32(wp, d_hx.as<float>(), d_hy.as<float>(), 1U, hs.H,
                                                            hs.in, hs.out, hs.H * hs.x_hstride, hs.x_hstride,
                                                            hs.H * hs.out, hs.out, false, st),
                       "h f32");
                },
                3, 12);
            const double us_a8_only = graph_bench_us(
                static_cast<int>(ring), [&](int s, cudaStream_t st) {
                    const auto* wp = d_w.as<std::uint8_t>() + static_cast<std::size_t>(s) * mat_bytes;
                    ck(cuda_q8a8::launch_packed_q8_a8({wp, row_bytes, 0U, hs.H * hs.out, hs.out, 0U, hs.in,
                                                       d_hc.as<std::int8_t>(), d_hd.as<float>(), 1U, hs.H * hs.in,
                                                       d_hy.as<float>(), hs.H * hs.out, false},
                                                      st),
                       "h a8");
                },
                3, 12);
            const double us_a8_full = graph_bench_us(
                static_cast<int>(ring), [&](int s, cudaStream_t st) {
                    const auto* wp = d_w.as<std::uint8_t>() + static_cast<std::size_t>(s) * mat_bytes;
                    ck(cuda_q8a8::launch_quantize_a8(d_hx.as<float>(), hs.H, hs.in / 32U, hs.x_hstride,
                                                     d_hc.as<std::int8_t>(), d_hd.as<float>(), nullptr, hs.in, st),
                       "h q");
                    ck(cuda_q8a8::launch_packed_q8_a8({wp, row_bytes, 0U, hs.H * hs.out, hs.out, 0U, hs.in,
                                                       d_hc.as<std::int8_t>(), d_hd.as<float>(), 1U, hs.H * hs.in,
                                                       d_hy.as<float>(), hs.H * hs.out, false},
                                                      st),
                       "h a8f");
                },
                3, 12);
            const double gb = static_cast<double>(mat_bytes) / 1e9;
            std::cout << "  " << std::setw(20) << hs.name << " | head_f32=" << std::setw(6) << us_head_f32
                      << " us (" << std::setw(7) << gb / (us_head_f32 * 1e-6) << " GB/s) | a8_dp4a="
                      << std::setw(6) << us_a8_only << " us (" << std::setw(7) << gb / (us_a8_only * 1e-6)
                      << " GB/s, " << (us_head_f32 / us_a8_only) << "x) | q+a8=" << std::setw(6) << us_a8_full
                      << " us (" << (us_head_f32 / us_a8_full) << "x)\n";
        }
    }
}

void run_prefill_r2048_benchmarks(std::mt19937& rng) {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::cout << "\n=== RTX PRO 6000 (sm_" << prop.major << prop.minor << ", "
              << prop.multiProcessorCount << " SMs, L2=" << (prop.l2CacheSize >> 20)
              << " MiB) int4_g128 Prefill Scaling Micro-Bench ===\n"
              << std::fixed << std::setprecision(2);

    constexpr std::uint32_t L = 1536U, I = 1536U, E = 512U, K = 16U;

    // 1. CSR builder: Legacy serial t==0 scatter vs New warp-parallel local-rank scatter (R=128..4096, E=512, K=16)
    std::cout << "\n-- [A] build_prefill_csr: Old Serial (t==0) vs New Warp-Parallel Local-Rank (E=512, K=16) --\n";
    {
        constexpr std::uint32_t kMaxR = 4096U;
        std::vector<std::uint32_t> h_routes(std::size_t{kMaxR} * K);
        std::uniform_int_distribution<std::uint32_t> edist(0U, E - 1U);
        for (std::uint32_t& e : h_routes) e = edist(rng);
        DevBuf d_routes(h_routes.size() * sizeof(std::uint32_t));
        d_routes.upload(h_routes.data(), d_routes.bytes);
        const std::size_t ws_bytes = cuda_g128::prefill_csr_workspace_bytes(kMaxR, K, E);
        DevBuf d_csr_old(ws_bytes), d_csr_new(ws_bytes);

        for (std::uint32_t R : {128U, 512U, 1024U, 2048U, 4096U}) {
            const auto csr_old = cuda_g128::bind_prefill_csr_plan(d_csr_old.ptr, R, K, E);
            const auto csr_new = cuda_g128::bind_prefill_csr_plan(d_csr_new.ptr, R, K, E);

            const double us_old = bench_us(
                [&] {
                    serial_ref_build_prefill_csr_kernel<<<1, 256>>>(
                        d_routes.as<std::uint32_t>(), R, K, E, csr_old, nullptr);
                    ck(cudaGetLastError(), "serial csr");
                },
                5, 25);
            const double us_new = bench_us(
                [&] {
                    ck(cuda_g128::enqueue_build_prefill_csr(
                           d_routes.as<std::uint32_t>(), R, K, E, csr_new, nullptr),
                       "parallel csr");
                },
                10, 50);

            // Verify 0 diffs between legacy serial and new warp-parallel outputs.
            const std::size_t assign = std::size_t{R} * K;
            std::vector<std::uint32_t> r_old(assign), r_new(assign), s_old(assign), s_new(assign);
            ck(cudaMemcpy(r_old.data(), csr_old.sorted_rows, assign * 4ULL, cudaMemcpyDeviceToHost), "d2h r_old");
            ck(cudaMemcpy(r_new.data(), csr_new.sorted_rows, assign * 4ULL, cudaMemcpyDeviceToHost), "d2h r_new");
            ck(cudaMemcpy(s_old.data(), csr_old.sorted_slots, assign * 4ULL, cudaMemcpyDeviceToHost), "d2h s_old");
            ck(cudaMemcpy(s_new.data(), csr_new.sorted_slots, assign * 4ULL, cudaMemcpyDeviceToHost), "d2h s_new");
            expect(r_old == r_new && s_old == s_new, "CSR bench old vs new mismatch at R=" + std::to_string(R));

            std::cout << "  R=" << std::setw(4) << R << " (assign=" << std::setw(5) << assign << ")"
                      << " | old_serial=" << std::setw(7) << us_old << " us"
                      << " | new_parallel=" << std::setw(6) << us_new << " us"
                      << " | speedup=" << std::setw(6) << (us_old / us_new) << "x"
                      << " (41L saved: " << ((us_old - us_new) * 41.0 / 1000.0) << " ms)\n";
        }
    }

    // 2. enqueue_moe_prefill scaling at R=128 vs R=512 vs R=2048 (full Hy4.1 E=512, L=1536, I=1536, K=16, 1.925 GB)
    std::cout << "\n-- [B] enqueue_moe_prefill Scaling on Full 512-Expert Hy4.1 Layer (1.925 GB, Uniform Routing) --\n";
    {
        const std::size_t gu_row_bytes = g128::row_block_bytes(L);
        const std::size_t dn_row_bytes = g128::row_block_bytes(I);
        const std::size_t expert_bytes = (2ULL * I * gu_row_bytes) + (std::size_t{L} * dn_row_bytes);
        const std::size_t total_gu_bytes = std::size_t{E} * 2U * I * gu_row_bytes;
        const std::size_t total_dn_bytes = std::size_t{E} * L * dn_row_bytes;

        constexpr std::uint32_t kMaxR = 2048U;
        DevBuf d_gu(total_gu_bytes), d_dn(total_dn_bytes);
        ck(cudaMemset(d_gu.ptr, 0x3C, total_gu_bytes), "memset gu r2048");
        ck(cudaMemset(d_dn.ptr, 0x3C, total_dn_bytes), "memset dn r2048");

        std::vector<float> h_x(std::size_t{kMaxR} * L, 0.25F);
        std::vector<float> h_rw(std::size_t{kMaxR} * K, 1.0F / K);
        DevBuf d_x(h_x.size() * 4ULL), d_rw(h_rw.size() * 4ULL),
            d_act(std::size_t{kMaxR} * K * I * 4ULL), d_raw(std::size_t{kMaxR} * K * L * 4ULL),
            d_comb(std::size_t{kMaxR} * L * 4ULL), d_routes(std::size_t{kMaxR} * K * 4ULL),
            d_csr(cuda_g128::prefill_csr_workspace_bytes(kMaxR, K, E)), d_status(4ULL);
        d_x.upload(h_x.data(), d_x.bytes);
        d_rw.upload(h_rw.data(), d_rw.bytes);

        cuda_g128::MoeBindings b{};
        b.input = d_x.as<float>();
        b.gate = d_gu.as<std::uint8_t>();
        b.down = d_dn.as<std::uint8_t>();
        b.routes = d_routes.as<std::uint32_t>();
        b.route_weights = d_rw.as<float>();
        b.act_scratch = d_act.as<float>();
        b.rawdots = d_raw.as<float>();
        b.combined = d_comb.as<float>();
        b.status = d_status.as<std::uint32_t>();
        b.fused_gate_up = true;
        b.swiglu_limit = 10.0F;
        b.combine_mode = cuda_g128::CombineMode::bf16_steps;

        std::uniform_int_distribution<std::uint32_t> edist(0U, E - 1U);
        double base_p2048_layer_ms = 0.0;
        for (std::uint32_t R : {128U, 512U, 2048U}) {
            std::vector<std::uint32_t> r_ids(std::size_t{R} * K);
            std::vector<std::uint32_t> counts(E, 0U);
            for (std::uint32_t r = 0U; r < R; ++r) {
                for (std::uint32_t k = 0U; k < K; ++k) {
                    std::uint32_t e = edist(rng);
                    for (std::uint32_t p = 0U; p < k; ++p) {
                        if (r_ids[std::size_t{r} * K + p] == e) {
                            e = (e + 1U) % E;
                            p = static_cast<std::uint32_t>(-1);
                        }
                    }
                    r_ids[std::size_t{r} * K + k] = e;
                    ++counts[e];
                }
            }
            std::uint32_t unique = 0U, simt_experts = 0U, tc_experts = 0U;
            for (std::uint32_t c : counts) {
                if (c > 0U) {
                    ++unique;
                    if (c <= cuda_g128::kMaxUnionRows) ++simt_experts;
                    else ++tc_experts;
                }
            }
            d_routes.upload(r_ids.data(), r_ids.size() * sizeof(std::uint32_t));
            const auto csr = cuda_g128::bind_prefill_csr_plan(d_csr.ptr, R, K, E);
            const double us = bench_us(
                [&] { ck(cuda_g128::enqueue_moe_prefill({L, I, E, K, R}, b, csr), "b pf scale"); },
                3, 10);

            const double chunks_for_2048 = 2048.0 / static_cast<double>(R);
            const double call_ms = us / 1000.0;
            const double p2048_layer_ms = call_ms * chunks_for_2048;
            const double p2048_41L_ms = p2048_layer_ms * 41.0;
            const double layer_wt_gb = (static_cast<double>(unique) * static_cast<double>(expert_bytes)) / 1e9;
            const double p2048_41L_wt_gb = layer_wt_gb * chunks_for_2048 * 41.0;
            const double eff_gbps = layer_wt_gb / (us * 1e-6);
            const double flops = static_cast<double>(R) * K * (6.0 * L * I);
            const double tflops = (flops / 1e12) / (us * 1e-6);
            if (R == 128U) base_p2048_layer_ms = p2048_layer_ms;

            std::cout << "  R=" << std::setw(4) << R << " (" << std::setw(2) << static_cast<int>(chunks_for_2048)
                      << "x for p2048 | uniq=" << std::setw(3) << unique << ", TC=" << std::setw(3) << tc_experts
                      << ", SIMT=" << std::setw(3) << simt_experts << "): "
                      << std::setw(6) << call_ms << " ms/call"
                      << " | p2048/L=" << std::setw(6) << p2048_layer_ms << " ms"
                      << " | 41L=" << std::setw(7) << p2048_41L_ms << " ms"
                      << " | 41L_wt=" << std::setw(6) << p2048_41L_wt_gb << " GB"
                      << " | " << std::setw(6) << eff_gbps << " GB/s"
                      << " | " << std::setw(5) << tflops << " TFLOP/s"
                      << " | vs 16x128: " << (base_p2048_layer_ms / p2048_layer_ms) << "x\n";
        }
    }
}

// ============================================================================================================
// Test 10 (C1): Q8_0 x A8 IMMA Prefill GEMM (Raw V2 BM=128xBN=128 + Q8SplitPack) 0-ULP Parity & R=2048 Bench
// ============================================================================================================

float q8_a8_gemm_cpu_oracle_elem(const std::uint8_t* raw_w, std::size_t row_bytes,
                                 const std::int8_t* x_codes, const float* x_deltas,
                                 std::uint32_t width, std::uint32_t per_group, std::uint32_t x_stride,
                                 std::uint32_t r, std::uint32_t o,
                                 const float* bias, bool round_bf16) {
    const std::uint32_t xg = o / per_group;
    const std::size_t xoff = static_cast<std::size_t>(xg) * width;
    const std::int8_t* xc = x_codes + static_cast<std::size_t>(r) * x_stride + xoff;
    const float* xd = x_deltas + (static_cast<std::size_t>(r) * x_stride + xoff) / 32U;
    const std::uint8_t* wrow = raw_w + static_cast<std::size_t>(o) * row_bytes;
    const std::uint32_t groups = width / 32U;
    float acc = 0.0F;
    for (std::uint32_t g = 0U; g < groups; ++g) {
        const std::uint8_t* blk = wrow + static_cast<std::size_t>(g) * 34U;
        const std::uint16_t d_bits =
            static_cast<std::uint16_t>(static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8U));
        const float sc = strix::weight::ieee_half::decode(d_bits);
        int dot = 0;
        for (std::uint32_t j = 0U; j < 32U; ++j) {
            dot += static_cast<int>(static_cast<std::int8_t>(blk[2U + j])) *
                   static_cast<int>(xc[static_cast<std::size_t>(g) * 32U + j]);
        }
        acc = std::fmaf(static_cast<float>(dot), sc * xd[g], acc);
    }
    if (bias != nullptr) acc = acc + bias[o];
    if (round_bf16) acc = strix::numeric::round_to_bf16(acc);
    return acc;
}

void test_q8_a8_prefill_c1_parity(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0F, 1.25F);
    std::normal_distribution<float> bd(0.0F, 0.25F);

    struct Case {
        const char* name;
        std::uint32_t R;
        std::uint32_t count;
        std::uint32_t per_group;
        std::uint32_t width;
        bool has_bias;
        bool round_bf16;
    };
    const std::array<Case, 8> cases = {{
        {"BM64xBN64 1-step (R=64, 64x64)", 64U, 64U, 64U, 64U, false, false},
        {"BM128xBN128 2-step odd tail (R=131, 197x128)", 131U, 197U, 197U, 128U, true, false},
        {"Hy4 3072x1024 partial-M bias+bf16 (R=137)", 137U, 3072U, 3072U, 1024U, true, true},
        {"Hy4 3072x1536 full-tile f32 (R=256)", 256U, 3072U, 3072U, 1536U, false, false},
        {"Hy4 6144x3072 bf16 (R=128)", 128U, 6144U, 6144U, 3072U, false, true},
        {"Hy4 k_b H=4 512x192 204B/row (R=128)", 128U, 2048U, 512U, 192U, false, false},
        {"Hy4 v_b H=4 256x512 BN128 (R=128)", 128U, 1024U, 256U, 512U, true, true},
        {"Hy4 v_b_swa H=4 192x512 BN64 (R=128)", 128U, 768U, 192U, 512U, false, true},
    }};

    for (const auto& tc : cases) {
        const std::uint32_t groups_h = tc.count / tc.per_group;
        const std::uint32_t x_stride = groups_h * tc.width;
        const std::size_t row_bytes = static_cast<std::size_t>(tc.width / 32U) * 34U;
        const auto w_h = make_q8_0_matrix(tc.count, tc.width, rng);
        std::vector<float> x_h(static_cast<std::size_t>(tc.R) * x_stride);
        for (float& v : x_h) v = nd(rng);
        std::vector<float> bias_h(tc.has_bias ? tc.count : 0U);
        for (float& v : bias_h) v = bd(rng);

        DevBuf d_w(w_h.size()), d_x(x_h.size() * 4ULL),
            d_codes(static_cast<std::size_t>(tc.R) * x_stride),
            d_deltas(static_cast<std::size_t>(tc.R) * (x_stride / 32U) * 4ULL),
            d_bias(tc.has_bias ? tc.count * 4ULL : 16ULL),
            d_out_raw(static_cast<std::size_t>(tc.R) * tc.count * 4ULL),
            d_out_split(static_cast<std::size_t>(tc.R) * tc.count * 4ULL),
            d_w_codes(cuda_q8a8::q8_split_code_bytes(tc.count, tc.width)),
            d_w_scales(cuda_q8a8::q8_split_scale_count(tc.count, tc.width) * sizeof(std::uint16_t));
        d_w.upload(w_h.data(), d_w.bytes);
        d_x.upload(x_h.data(), d_x.bytes);
        if (tc.has_bias) d_bias.upload(bias_h.data(), bias_h.size() * 4ULL);

        ck(cuda_q8a8::launch_quantize_a8(d_x.as<float>(), tc.R, x_stride / 32U, x_stride,
                                         d_codes.as<std::int8_t>(), d_deltas.as<float>(), nullptr, x_stride, nullptr),
           "c1 quantize_a8");

        cuda_q8a8::RawQ8A8GemmDesc rd{};
        rd.weight = d_w.as<std::uint8_t>();
        rd.bias = tc.has_bias ? d_bias.as<float>() : nullptr;
        rd.weight_row_bytes = row_bytes;
        rd.count = tc.count;
        rd.per_group = tc.per_group;
        rd.width = tc.width;
        rd.codes = d_codes.as<std::int8_t>();
        rd.deltas = d_deltas.as<float>();
        rd.rows = tc.R;
        rd.x_stride = x_stride;
        rd.out = d_out_raw.as<float>();
        rd.out_stride = tc.count;
        rd.round_bf16 = tc.round_bf16;
        ck(cuda_q8a8::launch_q8_0_a8_gemm_prefill(rd, nullptr), "c1 raw gemm prefill");

        ck(cuda_q8a8::launch_q8_0_split_pack(d_w.as<std::uint8_t>(), row_bytes, tc.count, tc.width,
                                             d_w_codes.as<std::int8_t>(), d_w_scales.as<std::uint16_t>(), nullptr),
           "c1 split_pack");
        cuda_q8a8::SplitQ8A8GemmDesc sd{};
        sd.w_codes = d_w_codes.as<std::int8_t>();
        sd.w_scales = d_w_scales.as<std::uint16_t>();
        sd.bias = tc.has_bias ? d_bias.as<float>() : nullptr;
        sd.count = tc.count;
        sd.per_group = tc.per_group;
        sd.width = tc.width;
        sd.codes = d_codes.as<std::int8_t>();
        sd.deltas = d_deltas.as<float>();
        sd.rows = tc.R;
        sd.x_stride = x_stride;
        sd.out = d_out_split.as<float>();
        sd.out_stride = tc.count;
        sd.round_bf16 = tc.round_bf16;
        ck(cuda_q8a8::launch_q8_0_split_a8_gemm_prefill(sd, nullptr), "c1 split gemm prefill");
        ck(cudaDeviceSynchronize(), "c1 parity sync");

        const auto h_codes = d_codes.download<std::int8_t>(static_cast<std::size_t>(tc.R) * x_stride);
        const auto h_deltas = d_deltas.download<float>(static_cast<std::size_t>(tc.R) * (x_stride / 32U));
        const auto h_raw = d_out_raw.download<float>(static_cast<std::size_t>(tc.R) * tc.count);
        const auto h_split = d_out_split.download<float>(static_cast<std::size_t>(tc.R) * tc.count);

        const auto split_vs_raw = compare_f32(h_raw, h_split);
        expect(split_vs_raw.bit_diffs == 0U,
               std::string(tc.name) + ": Q8SplitPack vs Raw bit_diffs=" + std::to_string(split_vs_raw.bit_diffs));

        // Check exact 0-ULP vs CPU oracle across sampled rows & cols (first, mid, last, tile boundaries).
        std::vector<std::uint32_t> check_rows = {0U, 7U, 15U, 31U, 63U, tc.R / 2U, tc.R - 1U};
        if (tc.R > 128U) {
            check_rows.push_back(127U);
            check_rows.push_back(128U);
        }
        std::vector<std::uint32_t> check_cols = {0U, 1U, 7U, 15U, 31U, 63U, tc.count / 2U, tc.count - 1U};
        if (tc.count > 128U) {
            check_cols.push_back(127U);
            check_cols.push_back(128U);
        }
        if (tc.per_group < tc.count) {
            check_cols.push_back(tc.per_group - 1U);
            check_cols.push_back(tc.per_group);
            check_cols.push_back(tc.per_group + 17U);
        }
        std::size_t oracle_raw_diffs = 0U, oracle_split_diffs = 0U;
        for (std::uint32_t r : check_rows) {
            if (r >= tc.R) continue;
            for (std::uint32_t o : check_cols) {
                if (o >= tc.count) continue;
                const float ref = q8_a8_gemm_cpu_oracle_elem(
                    w_h.data(), row_bytes, h_codes.data(), h_deltas.data(),
                    tc.width, tc.per_group, x_stride, r, o,
                    tc.has_bias ? bias_h.data() : nullptr, tc.round_bf16);
                const float got_r = h_raw[static_cast<std::size_t>(r) * tc.count + o];
                const float got_s = h_split[static_cast<std::size_t>(r) * tc.count + o];
                if (std::bit_cast<std::uint32_t>(ref) != std::bit_cast<std::uint32_t>(got_r)) ++oracle_raw_diffs;
                if (std::bit_cast<std::uint32_t>(ref) != std::bit_cast<std::uint32_t>(got_s)) ++oracle_split_diffs;
            }
        }
        expect(oracle_raw_diffs == 0U && oracle_split_diffs == 0U,
               std::string(tc.name) + ": oracle 0-ULP failed (raw=" + std::to_string(oracle_raw_diffs) +
                   " split=" + std::to_string(oracle_split_diffs) + ")");
        std::cout << "[PASS] C1 Q8_0xA8 Prefill " << tc.name
                  << ": split_vs_raw_diffs=" << split_vs_raw.bit_diffs
                  << " oracle_raw_diffs=" << oracle_raw_diffs
                  << " oracle_split_diffs=" << oracle_split_diffs << "\n";
    }
}

void test_rtx_c1_phase2_fusions_parity(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0F, 0.5F);

    // 1. Q8SplitPack Q8A8MultiOut sibling scatter (4 siblings with mixed tile boundaries + odd tail) -> 0-ULP vs single.
    {
        const std::uint32_t R = 133U, width = 256U;
        const std::array<std::uint32_t, 4> segs{256U, 192U, 96U, 64U};  // total = 608 (crosses BN=128 tiles!)
        const std::uint32_t total_out = segs[0] + segs[1] + segs[2] + segs[3];
        const std::size_t row_bytes = static_cast<std::size_t>(width / 32U) * 34U;
        const auto w_h = make_q8_0_matrix(total_out, width, rng);
        std::vector<float> x_h(static_cast<std::size_t>(R) * width);
        for (float& v : x_h) v = nd(rng);

        DevBuf d_w(w_h.size()), d_x(x_h.size() * 4ULL),
            d_codes(static_cast<std::size_t>(R) * width),
            d_deltas(static_cast<std::size_t>(R) * (width / 32U) * 4ULL),
            d_wc(cuda_q8a8::q8_split_code_bytes(total_out, width)),
            d_ws(cuda_q8a8::q8_split_scale_count(total_out, width) * sizeof(std::uint16_t)),
            d_ref(static_cast<std::size_t>(R) * total_out * 4ULL);
        d_w.upload(w_h.data(), d_w.bytes);
        d_x.upload(x_h.data(), d_x.bytes);
        ck(cuda_q8a8::launch_quantize_a8(d_x.as<float>(), R, width / 32U, width,
                                         d_codes.as<std::int8_t>(), d_deltas.as<float>(), nullptr, width, nullptr),
           "c1p2 multi quant");
        ck(cuda_q8a8::launch_q8_0_split_pack(d_w.as<std::uint8_t>(), row_bytes, total_out, width,
                                             d_wc.as<std::int8_t>(), d_ws.as<std::uint16_t>(), nullptr),
           "c1p2 multi split_pack");

        cuda_q8a8::SplitQ8A8GemmDesc ref_d{};
        ref_d.w_codes = d_wc.as<std::int8_t>();
        ref_d.w_scales = d_ws.as<std::uint16_t>();
        ref_d.count = total_out;
        ref_d.per_group = total_out;
        ref_d.width = width;
        ref_d.codes = d_codes.as<std::int8_t>();
        ref_d.deltas = d_deltas.as<float>();
        ref_d.rows = R;
        ref_d.x_stride = width;
        ref_d.out = d_ref.as<float>();
        ref_d.out_stride = total_out;
        ref_d.round_bf16 = true;
        ck(cuda_q8a8::launch_q8_0_split_a8_gemm_prefill(ref_d, nullptr), "c1p2 multi ref");

        std::array<DevBuf, 4> d_ys = {
            DevBuf(static_cast<std::size_t>(R) * segs[0] * 4ULL),
            DevBuf(static_cast<std::size_t>(R) * segs[1] * 4ULL),
            DevBuf(static_cast<std::size_t>(R) * segs[2] * 4ULL),
            DevBuf(static_cast<std::size_t>(R) * segs[3] * 4ULL),
        };
        cuda_q8a8::SplitQ8A8GemmDesc md = ref_d;
        md.out = nullptr;
        md.multi_out.n = 4U;
        std::uint32_t acc_o = 0U;
        for (std::uint32_t s = 0U; s < 4U; ++s) {
            acc_o += segs[s];
            md.multi_out.out[s] = d_ys[s].as<float>();
            md.multi_out.out_stride[s] = segs[s];
            md.multi_out.row_end[s] = acc_o;
        }
        ck(cuda_q8a8::launch_q8_0_split_a8_gemm_prefill(md, nullptr), "c1p2 multi fused");
        ck(cudaDeviceSynchronize(), "c1p2 multi sync");

        const auto h_ref = d_ref.download<float>(static_cast<std::size_t>(R) * total_out);
        std::size_t diffs = 0U;
        std::uint32_t base = 0U;
        for (std::uint32_t s = 0U; s < 4U; ++s) {
            const auto hy = d_ys[s].download<float>(static_cast<std::size_t>(R) * segs[s]);
            for (std::uint32_t r = 0U; r < R; ++r) {
                for (std::uint32_t c = 0U; c < segs[s]; ++c) {
                    const float a = h_ref[static_cast<std::size_t>(r) * total_out + base + c];
                    const float b = hy[static_cast<std::size_t>(r) * segs[s] + c];
                    if (std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b)) ++diffs;
                }
            }
            base += segs[s];
        }
        expect(diffs == 0U, "C1P2 Q8SplitPack MultiOut 4-way bit_diffs=" + std::to_string(diffs));
        std::cout << "[PASS] C1P2 Q8SplitPack MultiOut 4-way (R=133, 256+192+96+64): bit_diffs=0\n";
    }

    // 2. Direct BF16 strided-group attn_k_b -> qt + fused RoPE dst_bf16 -> 0-ULP vs FP32 q_lat + pack_mla_query_bf16.
    {
        const std::uint32_t R = 131U, H = 4U, qk_nope = 192U, qk_rope = 64U, qk = 256U, kl = 512U, row_w = 576U;
        const std::size_t row_bytes = static_cast<std::size_t>(qk_nope / 32U) * 34U;
        const auto w_h = make_q8_0_matrix(H * kl, qk_nope, rng);
        std::vector<float> qv_h(static_cast<std::size_t>(R) * H * qk);
        for (float& v : qv_h) v = strix::numeric::round_to_bf16(nd(rng));
        std::vector<float> cos_h(static_cast<std::size_t>(R + 16U) * (qk_rope / 2U));
        std::vector<float> sin_h(cos_h.size());
        for (std::size_t i = 0; i < cos_h.size(); ++i) {
            const float ang = 0.01F * static_cast<float>(i);
            cos_h[i] = strix::numeric::round_to_bf16(std::cos(ang));
            sin_h[i] = strix::numeric::round_to_bf16(std::sin(ang));
        }

        DevBuf d_w(w_h.size()), d_qv_ref(qv_h.size() * 4ULL), d_qv_dir(qv_h.size() * 4ULL),
            d_cos(cos_h.size() * 4ULL), d_sin(sin_h.size() * 4ULL),
            d_codes(static_cast<std::size_t>(R) * H * qk_nope),
            d_deltas(static_cast<std::size_t>(R) * H * (qk_nope / 32U) * 4ULL),
            d_wc(cuda_q8a8::q8_split_code_bytes(H * kl, qk_nope)),
            d_ws(cuda_q8a8::q8_split_scale_count(H * kl, qk_nope) * sizeof(std::uint16_t)),
            d_qlat(static_cast<std::size_t>(R) * H * kl * 4ULL),
            d_qt_ref(static_cast<std::size_t>(R) * H * row_w * 2ULL),
            d_qt_split(static_cast<std::size_t>(R) * H * row_w * 2ULL),
            d_qt_raw(static_cast<std::size_t>(R) * H * row_w * 2ULL);
        d_w.upload(w_h.data(), d_w.bytes);
        d_qv_ref.upload(qv_h.data(), d_qv_ref.bytes);
        d_qv_dir.upload(qv_h.data(), d_qv_dir.bytes);
        d_cos.upload(cos_h.data(), d_cos.bytes);
        d_sin.upload(sin_h.data(), d_sin.bytes);
        ck(cuda_q8a8::launch_q8_0_split_pack(d_w.as<std::uint8_t>(), row_bytes, H * kl, qk_nope,
                                             d_wc.as<std::int8_t>(), d_ws.as<std::uint16_t>(), nullptr),
           "c1p2 kb split_pack");
        ck(cuda_q8a8::launch_quantize_a8(d_qv_ref.as<float>(), R * H, qk_nope / 32U, qk,
                                         d_codes.as<std::int8_t>(), d_deltas.as<float>(), nullptr, qk_nope, nullptr),
           "c1p2 kb quant");

        // Reference: in-place RoPE + FP32 q_lat + pack_mla_query_bf16.
        ck(cuda_mla::enqueue_rope_interleaved_bf16(d_qv_ref.as<float>(), R, H, H * qk, qk, qk_nope, qk_rope / 2U,
                                                   d_cos.as<float>(), d_sin.as<float>(), 7U, nullptr, nullptr),
           "c1p2 rope ref");
        cuda_q8a8::SplitQ8A8GemmDesc sd{};
        sd.w_codes = d_wc.as<std::int8_t>();
        sd.w_scales = d_ws.as<std::uint16_t>();
        sd.count = H * kl;
        sd.per_group = kl;
        sd.width = qk_nope;
        sd.codes = d_codes.as<std::int8_t>();
        sd.deltas = d_deltas.as<float>();
        sd.rows = R;
        sd.x_stride = H * qk_nope;
        sd.out = d_qlat.as<float>();
        sd.out_stride = H * kl;
        sd.round_bf16 = true;
        ck(cuda_q8a8::launch_q8_0_split_a8_gemm_prefill(sd, nullptr), "c1p2 kb ref");
        ck(cuda_mla::enqueue_pack_mla_query_bf16(d_qlat.as<float>(), d_qv_ref.as<float>(), d_qt_ref.as<std::uint16_t>(),
                                                 R, H, kl, qk_nope, qk_rope, nullptr),
           "c1p2 pack ref");

        // Fused Split: RoPE direct dst_bf16 -> qt + SplitQ8A8 direct out_bf16 -> qt (zero q_lat, zero pack!).
        ck(cuda_mla::enqueue_rope_interleaved_bf16(d_qv_dir.as<float>(), R, H, H * qk, qk, qk_nope, qk_rope / 2U,
                                                   d_cos.as<float>(), d_sin.as<float>(), 7U, nullptr, nullptr, nullptr,
                                                   d_qt_split.as<std::uint16_t>(), H * row_w, row_w, kl),
           "c1p2 rope dir split");
        cuda_q8a8::SplitQ8A8GemmDesc sd_dir = sd;
        sd_dir.out = nullptr;
        sd_dir.out_bf16 = d_qt_split.as<std::uint16_t>();
        sd_dir.out_stride = H * row_w;
        sd_dir.out_group_stride = row_w;
        ck(cuda_q8a8::launch_q8_0_split_a8_gemm_prefill(sd_dir, nullptr), "c1p2 kb dir split");

        // Fused Raw: RoPE direct dst_bf16 -> qt + RawQ8A8 direct out_bf16 -> qt.
        ck(cuda_mla::enqueue_rope_interleaved_bf16(d_qv_dir.as<float>(), R, H, H * qk, qk, qk_nope, qk_rope / 2U,
                                                   d_cos.as<float>(), d_sin.as<float>(), 7U, nullptr, nullptr, nullptr,
                                                   d_qt_raw.as<std::uint16_t>(), H * row_w, row_w, kl),
           "c1p2 rope dir raw");
        cuda_q8a8::RawQ8A8GemmDesc rd_dir{};
        rd_dir.weight = d_w.as<std::uint8_t>();
        rd_dir.weight_row_bytes = row_bytes;
        rd_dir.count = H * kl;
        rd_dir.per_group = kl;
        rd_dir.width = qk_nope;
        rd_dir.codes = d_codes.as<std::int8_t>();
        rd_dir.deltas = d_deltas.as<float>();
        rd_dir.rows = R;
        rd_dir.x_stride = H * qk_nope;
        rd_dir.out_bf16 = d_qt_raw.as<std::uint16_t>();
        rd_dir.out_stride = H * row_w;
        rd_dir.out_group_stride = row_w;
        rd_dir.round_bf16 = true;
        ck(cuda_q8a8::launch_q8_0_a8_gemm_prefill(rd_dir, nullptr), "c1p2 kb dir raw");
        ck(cudaDeviceSynchronize(), "c1p2 kb dir sync");

        const std::size_t n_qt = static_cast<std::size_t>(R) * H * row_w;
        const auto h_ref = d_qt_ref.download<std::uint16_t>(n_qt);
        const auto h_spl = d_qt_split.download<std::uint16_t>(n_qt);
        const auto h_raw = d_qt_raw.download<std::uint16_t>(n_qt);
        std::size_t spl_diffs = 0U, raw_diffs = 0U;
        for (std::size_t i = 0; i < n_qt; ++i) {
            if (h_ref[i] != h_spl[i]) ++spl_diffs;
            if (h_ref[i] != h_raw[i]) ++raw_diffs;
        }
        expect(spl_diffs == 0U && raw_diffs == 0U,
               "C1P2 direct BF16 qt diffs: split=" + std::to_string(spl_diffs) + " raw=" + std::to_string(raw_diffs));
        std::cout << "[PASS] C1P2 direct BF16 qt (attn_k_b + RoPE, R=131, H=4): split_diffs=0 raw_diffs=0\n";
    }

    // 3. Producer-side A8Store 0-ULP parity: HC collapse+RMSNorm, RMSNorm in-place, sigmoid_gate, swiglu, FlashMLA v2 (dense + sparse32).
    {
        const std::uint32_t R = 67U, hidden = 512U, groups = hidden / 32U;
        std::vector<float> stream_h(static_cast<std::size_t>(R) * 4U * hidden);
        std::vector<float> fn_h(8U * 4U * hidden), base_h(8U), scale_h(2U, 0.25F), gain_h(hidden);
        std::vector<float> a_h(static_cast<std::size_t>(R) * hidden), b_h(static_cast<std::size_t>(R) * hidden);
        for (float& v : stream_h) v = nd(rng);
        for (float& v : fn_h) v = nd(rng) * 0.1F;
        for (float& v : base_h) v = nd(rng) * 0.1F;
        for (float& v : gain_h) v = 1.0F + nd(rng) * 0.1F;
        for (float& v : a_h) v = nd(rng);
        for (float& v : b_h) v = nd(rng);

        strix::hc::Spec spec{};
        spec.streams = 4U;
        spec.hidden = hidden;
        spec.site = strix::hc::Site::sublayer;
        spec.comb = strix::hc::Comb::identity;
        spec.fn = strix::hc::FnType::f32;
        spec.store = strix::hc::Store::bf16;
        spec.pre_eps = spec.post_eps = 1e-6F;
        spec.norm_eps = 1e-5F;

        DevBuf d_stream(stream_h.size() * 4ULL), d_fn(fn_h.size() * 4ULL), d_base(base_h.size() * 4ULL),
            d_scale(scale_h.size() * 4ULL), d_gain(gain_h.size() * 4ULL),
            d_part(cuda_hc::mix_partial_floats(spec, R) * 4ULL),
            d_mix(static_cast<std::size_t>(R) * 8U * 4ULL),
            d_y_ref(static_cast<std::size_t>(R) * hidden * 4ULL),
            d_y_fus(static_cast<std::size_t>(R) * hidden * 4ULL),
            d_c_ref(static_cast<std::size_t>(R) * hidden),
            d_d_ref(static_cast<std::size_t>(R) * groups * 4ULL),
            d_c_fus(static_cast<std::size_t>(R) * hidden),
            d_d_fus(static_cast<std::size_t>(R) * groups * 4ULL),
            d_a(a_h.size() * 4ULL), d_b(b_h.size() * 4ULL);
        d_stream.upload(stream_h.data(), d_stream.bytes);
        d_fn.upload(fn_h.data(), d_fn.bytes);
        d_base.upload(base_h.data(), d_base.bytes);
        d_scale.upload(scale_h.data(), d_scale.bytes);
        d_gain.upload(gain_h.data(), d_gain.bytes);
        d_a.upload(a_h.data(), d_a.bytes);
        d_b.upload(b_h.data(), d_b.bytes);

        auto check_a8_exact = [&](const char* label, std::size_t n_elems) {
            const auto cr = d_c_ref.download<std::int8_t>(n_elems);
            const auto cf = d_c_fus.download<std::int8_t>(n_elems);
            const auto dr = d_d_ref.download<float>(n_elems / 32U);
            const auto df = d_d_fus.download<float>(n_elems / 32U);
            std::size_t cdiff = 0U, ddiff = 0U;
            for (std::size_t i = 0; i < n_elems; ++i)
                if (cr[i] != cf[i]) ++cdiff;
            for (std::size_t i = 0; i < n_elems / 32U; ++i)
                if (std::bit_cast<std::uint32_t>(dr[i]) != std::bit_cast<std::uint32_t>(df[i])) ++ddiff;
            expect(cdiff == 0U && ddiff == 0U,
                   std::string(label) + ": cdiff=" + std::to_string(cdiff) + " ddiff=" + std::to_string(ddiff));
            std::cout << "[PASS] C1P2 A8Store " << label << ": code_diffs=0 delta_diffs=0\n";
        };

        // 3a. HC mix_collapse_rms A8Store
        cuda_hc::FusedHcRmsView hv{};
        hv.spec = spec;
        hv.rows = R;
        hv.stream = d_stream.as<float>();
        hv.fn_f32 = d_fn.as<float>();
        hv.base = d_base.as<float>();
        hv.scale = d_scale.as<float>();
        hv.gain = d_gain.as<float>();
        hv.rms_eps = 1e-5F;
        hv.partial = d_part.as<float>();
        hv.mixes = d_mix.as<float>();
        hv.output = d_y_ref.as<float>();
        ck(cuda_hc::enqueue_mix_collapse_rms(hv, nullptr), "c1p2 hc ref");
        ck(cuda_q8a8::launch_quantize_a8(d_y_ref.as<float>(), R, groups, hidden,
                                         d_c_ref.as<std::int8_t>(), d_d_ref.as<float>(), nullptr, hidden, nullptr),
           "c1p2 hc q ref");
        hv.output = d_y_fus.as<float>();
        hv.a8_codes = d_c_fus.as<std::int8_t>();
        hv.a8_deltas = d_d_fus.as<float>();
        ck(cuda_hc::enqueue_mix_collapse_rms(hv, nullptr), "c1p2 hc fus");
        ck(cudaDeviceSynchronize(), "c1p2 hc sync");
        expect(compare_f32(d_y_ref.download<float>(std::size_t{R} * hidden),
                           d_y_fus.download<float>(std::size_t{R} * hidden)).bit_diffs == 0U,
               "C1P2 HC f32 out diffs");
        check_a8_exact("hc_mix_collapse_rms", std::size_t{R} * hidden);

        // 3b. RMSNorm in-place A8Store
        d_y_ref.upload(a_h.data(), d_y_ref.bytes);
        d_y_fus.upload(a_h.data(), d_y_fus.bytes);
        ck(cuda_mla::enqueue_rmsnorm_bf16_double(d_y_ref.as<float>(), hidden, d_gain.as<float>(),
                                                 d_y_ref.as<float>(), hidden, R, hidden, 1e-5F, nullptr),
           "c1p2 rms ref");
        ck(cuda_q8a8::launch_quantize_a8(d_y_ref.as<float>(), R, groups, hidden,
                                         d_c_ref.as<std::int8_t>(), d_d_ref.as<float>(), nullptr, hidden, nullptr),
           "c1p2 rms q ref");
        ck(cuda_mla::enqueue_rmsnorm_bf16_double(d_y_fus.as<float>(), hidden, d_gain.as<float>(),
                                                 d_y_fus.as<float>(), hidden, R, hidden, 1e-5F, nullptr,
                                                 d_c_fus.as<std::int8_t>(), d_d_fus.as<float>()),
           "c1p2 rms fus");
        ck(cudaDeviceSynchronize(), "c1p2 rms sync");
        expect(compare_f32(d_y_ref.download<float>(std::size_t{R} * hidden),
                           d_y_fus.download<float>(std::size_t{R} * hidden)).bit_diffs == 0U,
               "C1P2 rms in-place f32 diffs");
        check_a8_exact("rmsnorm_bf16_double(in-place)", std::size_t{R} * hidden);

        // 3c. sigmoid_gate_bf16 A8Store (out = nullptr)
        ck(cuda_mla::enqueue_sigmoid_gate_bf16(d_a.as<float>(), d_b.as<float>(), d_y_ref.as<float>(),
                                               std::size_t{R} * hidden, nullptr),
           "c1p2 sig ref");
        ck(cuda_q8a8::launch_quantize_a8(d_y_ref.as<float>(), R, groups, hidden,
                                         d_c_ref.as<std::int8_t>(), d_d_ref.as<float>(), nullptr, hidden, nullptr),
           "c1p2 sig q ref");
        ck(cuda_mla::enqueue_sigmoid_gate_bf16(d_a.as<float>(), d_b.as<float>(), nullptr,
                                               std::size_t{R} * hidden, nullptr,
                                               d_c_fus.as<std::int8_t>(), d_d_fus.as<float>()),
           "c1p2 sig fus");
        ck(cudaDeviceSynchronize(), "c1p2 sig sync");
        check_a8_exact("sigmoid_gate_bf16(out=null)", std::size_t{R} * hidden);

        // 3d. swiglu_bf16 A8Store (out = nullptr)
        const float glu_no_clamp = std::numeric_limits<float>::infinity();
        ck(cuda_mla::enqueue_swiglu_bf16(d_a.as<float>(), d_b.as<float>(), d_y_ref.as<float>(),
                                         std::size_t{R} * hidden, glu_no_clamp, nullptr),
           "c1p2 glu ref");
        ck(cuda_q8a8::launch_quantize_a8(d_y_ref.as<float>(), R, groups, hidden,
                                         d_c_ref.as<std::int8_t>(), d_d_ref.as<float>(), nullptr, hidden, nullptr),
           "c1p2 glu q ref");
        ck(cuda_mla::enqueue_swiglu_bf16(d_a.as<float>(), d_b.as<float>(), nullptr,
                                         std::size_t{R} * hidden, glu_no_clamp, nullptr,
                                         d_c_fus.as<std::int8_t>(), d_d_fus.as<float>()),
           "c1p2 glu fus");
        ck(cudaDeviceSynchronize(), "c1p2 glu sync");
        check_a8_exact("swiglu_bf16(out=null)", std::size_t{R} * hidden);
    }

    // 3e. FlashMLA v2 (dense/SWA + sparse32) A8Store 0-ULP parity vs FP32 out + launch_quantize_a8.
    {
        const std::uint32_t R = 37U, H = 32U, kl = 512U, row_w = 576U, kv_len = 128U;
        std::vector<std::uint16_t> h_qt(static_cast<std::size_t>(R) * H * row_w);
        std::vector<std::uint16_t> h_lat(static_cast<std::size_t>(kv_len) * row_w);
        std::vector<float> h_sinks(H, 0.1F);
        std::vector<std::uint32_t> h_lists(static_cast<std::size_t>(R) * kv_len);
        std::vector<std::uint32_t> h_counts(R, 97U);
        for (auto& v : h_qt) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.4F);
        for (auto& v : h_lat) v = strix::weight::scalar_float::bf16_encode(nd(rng) * 0.4F);
        for (std::uint32_t r = 0U; r < R; ++r) {
            for (std::uint32_t j = 0U; j < kv_len; ++j) h_lists[static_cast<std::size_t>(r) * kv_len + j] = j;
        }
        const std::size_t n_out = static_cast<std::size_t>(R) * H * kl;
        DevBuf d_qt(h_qt.size() * 2ULL), d_lat(h_lat.size() * 2ULL), d_sinks(H * 4ULL),
            d_lists(h_lists.size() * 4ULL), d_counts(R * 4ULL),
            d_out(n_out * 4ULL), d_c_ref(n_out), d_d_ref((n_out / 32U) * 4ULL),
            d_c_fus(n_out), d_d_fus((n_out / 32U) * 4ULL);
        d_qt.upload(h_qt.data(), d_qt.bytes);
        d_lat.upload(h_lat.data(), d_lat.bytes);
        d_sinks.upload(h_sinks.data(), d_sinks.bytes);
        d_lists.upload(h_lists.data(), d_lists.bytes);
        d_counts.upload(h_counts.data(), d_counts.bytes);

        auto verify_flash_a8 = [&](const char* label, bool sparse) {
            cuda_mla::MlaAttentionParams ap{};
            ap.qt = d_qt.as<std::uint16_t>();
            ap.latent = d_lat.as<std::uint16_t>();
            ap.sinks = d_sinks.as<float>();
            ap.out = d_out.as<float>();
            ap.rows = R;
            ap.heads = H;
            ap.pos0 = 64U;
            ap.window = sparse ? 0U : 64U;
            ap.ring_mask = sparse ? 0U : (kv_len - 1U);
            ap.scale = 0.0625F;
            ap.fast_flash_prefill = true;
            if (sparse) {
                ap.sparse_lists = d_lists.as<std::uint32_t>();
                ap.sparse_counts = d_counts.as<std::uint32_t>();
                ap.list_stride = kv_len;
            }
            ck(cuda_mla::enqueue_mla_attention(ap, nullptr), "c1p2 mla ref");
            ck(cuda_q8a8::launch_quantize_a8(d_out.as<float>(), R * H, kl / 32U, kl,
                                             d_c_ref.as<std::int8_t>(), d_d_ref.as<float>(), nullptr, kl, nullptr),
               "c1p2 mla q ref");

            ap.out_a8_codes = d_c_fus.as<std::int8_t>();
            ap.out_a8_deltas = d_d_fus.as<float>();
            ap.out_a8_only = true;
            ck(cuda_mla::enqueue_mla_attention(ap, nullptr), "c1p2 mla fus");
            ck(cudaDeviceSynchronize(), "c1p2 mla sync");

            const auto cr = d_c_ref.download<std::int8_t>(n_out);
            const auto cf = d_c_fus.download<std::int8_t>(n_out);
            const auto dr = d_d_ref.download<float>(n_out / 32U);
            const auto df = d_d_fus.download<float>(n_out / 32U);
            std::size_t cdiff = 0U, ddiff = 0U;
            for (std::size_t i = 0; i < n_out; ++i)
                if (cr[i] != cf[i]) ++cdiff;
            for (std::size_t i = 0; i < n_out / 32U; ++i)
                if (std::bit_cast<std::uint32_t>(dr[i]) != std::bit_cast<std::uint32_t>(df[i])) ++ddiff;
            expect(cdiff == 0U && ddiff == 0U,
                   std::string(label) + ": cdiff=" + std::to_string(cdiff) + " ddiff=" + std::to_string(ddiff));
            std::cout << "[PASS] C1P2 A8Store " << label << ": code_diffs=0 delta_diffs=0\n";
        };
        verify_flash_a8("FlashMLA v2 SWA(H=32,R=37)", false);
        verify_flash_a8("FlashMLA v2 sparse32(H=32,R=37)", true);
    }
}

void run_q8_a8_prefill_r2048_benchmarks(std::mt19937& rng) {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::cout << "\n=== RTX PRO 6000 (sm_" << prop.major << prop.minor << ", "
              << prop.multiProcessorCount << " SMs) C1 Q8_0 x A8 IMMA Prefill Bench (R=2048) ===\n"
              << std::fixed << std::setprecision(2);

    constexpr std::uint32_t R = 2048U;
    struct Shape {
        const char* name;
        std::uint32_t count;
        std::uint32_t per_group;
        std::uint32_t width;
    };
    const std::array<Shape, 8> shapes = {{
        {"3072x1024",            3072U,  3072U, 1024U},
        {"3072x1536",            3072U,  3072U, 1536U},
        {"6144x3072",            6144U,  6144U, 3072U},
        {"8192x3072",            8192U,  8192U, 3072U},
        {"k_b H=32 (512x192)",  16384U,   512U,  192U},
        {"k_b H=64 (512x192)",  32768U,   512U,  192U},
        {"v_b H=32 (256x512)",   8192U,   256U,  512U},
        {"v_b H=64 (192x512)",  12288U,   192U,  512U},
    }};

    double sum_raw_us = 0.0, sum_split_us = 0.0;
    for (const auto& sh : shapes) {
        const std::uint32_t groups_h = sh.count / sh.per_group;
        const std::uint32_t x_stride = groups_h * sh.width;
        const std::size_t row_bytes = static_cast<std::size_t>(sh.width / 32U) * 34U;
        const std::size_t w_bytes = static_cast<std::size_t>(sh.count) * row_bytes;
        DevBuf d_w(w_bytes), d_codes(static_cast<std::size_t>(R) * x_stride),
            d_deltas(static_cast<std::size_t>(R) * (x_stride / 32U) * 4ULL),
            d_out(static_cast<std::size_t>(R) * sh.count * 4ULL),
            d_w_codes(cuda_q8a8::q8_split_code_bytes(sh.count, sh.width)),
            d_w_scales(cuda_q8a8::q8_split_scale_count(sh.count, sh.width) * sizeof(std::uint16_t));
        ck(cudaMemset(d_w.ptr, 0x11, w_bytes), "memset q8 w");
        ck(cudaMemset(d_codes.ptr, 0x05, d_codes.bytes), "memset a8 codes");
        ck(cudaMemset(d_deltas.ptr, 0x3C, d_deltas.bytes), "memset a8 deltas");
        ck(cuda_q8a8::launch_q8_0_split_pack(d_w.as<std::uint8_t>(), row_bytes, sh.count, sh.width,
                                             d_w_codes.as<std::int8_t>(), d_w_scales.as<std::uint16_t>(), nullptr),
           "bench split_pack");
        ck(cudaDeviceSynchronize(), "bench split_pack sync");

        cuda_q8a8::RawQ8A8GemmDesc rd{};
        rd.weight = d_w.as<std::uint8_t>();
        rd.weight_row_bytes = row_bytes;
        rd.count = sh.count;
        rd.per_group = sh.per_group;
        rd.width = sh.width;
        rd.codes = d_codes.as<std::int8_t>();
        rd.deltas = d_deltas.as<float>();
        rd.rows = R;
        rd.x_stride = x_stride;
        rd.out = d_out.as<float>();
        rd.out_stride = sh.count;
        rd.round_bf16 = true;

        cuda_q8a8::SplitQ8A8GemmDesc sd{};
        sd.w_codes = d_w_codes.as<std::int8_t>();
        sd.w_scales = d_w_scales.as<std::uint16_t>();
        sd.count = sh.count;
        sd.per_group = sh.per_group;
        sd.width = sh.width;
        sd.codes = d_codes.as<std::int8_t>();
        sd.deltas = d_deltas.as<float>();
        sd.rows = R;
        sd.x_stride = x_stride;
        sd.out = d_out.as<float>();
        sd.out_stride = sh.count;
        sd.round_bf16 = true;

        const double us_raw = bench_us([&] { ck(cuda_q8a8::launch_q8_0_a8_gemm_prefill(rd, nullptr), "b raw"); }, 5, 25);
        const double us_split =
            bench_us([&] { ck(cuda_q8a8::launch_q8_0_split_a8_gemm_prefill(sd, nullptr), "b split"); }, 5, 25);
        const double ops = 2.0 * static_cast<double>(R) * static_cast<double>(sh.count) * static_cast<double>(sh.width);
        const double tops_raw = (ops / 1e12) / (us_raw * 1e-6);
        const double tops_split = (ops / 1e12) / (us_split * 1e-6);
        sum_raw_us += us_raw;
        sum_split_us += us_split;
        std::cout << "  " << std::setw(20) << sh.name
                  << " | raw=" << std::setw(7) << us_raw << " us (" << std::setw(6) << tops_raw << " TOPS)"
                  << " | split=" << std::setw(7) << us_split << " us (" << std::setw(6) << tops_split << " TOPS)"
                  << " | split/raw=" << std::setw(4) << (us_raw / us_split) << "x\n";
    }
    std::cout << "  " << std::setw(20) << "TOTAL (8 shapes)"
              << " | raw=" << std::setw(7) << sum_raw_us << " us"
              << " | split=" << std::setw(7) << sum_split_us << " us"
              << " | split/raw=" << std::setw(4) << (sum_raw_us / sum_split_us) << "x\n";
    (void)rng;
}

void run_flashmla_p2048_benchmarks(std::mt19937& rng) {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::cout << "\n=== RTX PRO 6000 (sm_" << prop.major << prop.minor << ", "
              << prop.multiProcessorCount << " SMs, L2=" << (prop.l2CacheSize >> 20)
              << " MiB) FlashMLA p2048 Prefill Benchmark ===\n"
              << std::fixed << std::setprecision(3);

    constexpr std::uint32_t kR = 2048U, kLat = 512U, kRow = 576U, kSwaH = 64U, kDsaH = 32U, kWin = 512U;
    std::normal_distribution<float> nd(0.0F, 0.4F);
    std::vector<std::uint16_t> h_qt(std::size_t{kR} * kSwaH * kRow);
    std::vector<std::uint16_t> h_lat(std::size_t{kR} * kRow);
    std::vector<float> h_sinks(kSwaH, 0.1F);
    for (std::size_t i = 0; i < h_lat.size(); ++i) h_lat[i] = strix::weight::scalar_float::bf16_encode(nd(rng));
    // Fill qt with repeating realistic BF16 pattern without slow RNG across 75M elems.
    for (std::size_t i = 0; i < h_qt.size(); ++i) h_qt[i] = h_lat[i % h_lat.size()];

    DevBuf d_qt(h_qt.size() * 2ULL), d_lat(h_lat.size() * 2ULL), d_sinks(kSwaH * 4ULL),
        d_out(std::size_t{kR} * kSwaH * kLat * 4ULL);
    d_qt.upload(h_qt.data(), d_qt.bytes);
    d_lat.upload(h_lat.data(), d_lat.bytes);
    d_sinks.upload(h_sinks.data(), d_sinks.bytes);

    auto measure_median_ms = [&](const cuda_mla::MlaAttentionParams& ap) {
        for (int i = 0; i < 4; ++i) ck(cuda_mla::enqueue_mla_attention(ap), "flashmla warm");
        ck(cudaDeviceSynchronize(), "flashmla warm sync");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "fm e0");
        ck(cudaEventCreate(&e1), "fm e1");
        std::array<double, 5> trials{};
        constexpr int kIters = 10;
        for (double& tr : trials) {
            ck(cudaEventRecord(e0), "fm r0");
            for (int i = 0; i < kIters; ++i) ck(cuda_mla::enqueue_mla_attention(ap), "fm run");
            ck(cudaEventRecord(e1), "fm r1");
            ck(cudaEventSynchronize(e1), "fm sync");
            float ms = 0.0F;
            ck(cudaEventElapsedTime(&ms, e0, e1), "fm elapsed");
            tr = static_cast<double>(ms) / static_cast<double>(kIters);
        }
        std::sort(trials.begin(), trials.end());
        ck(cudaEventDestroy(e0), "fm d0");
        ck(cudaEventDestroy(e1), "fm d1");
        return trials[2];
    };

    // 1. SWA H=64, W=512, ring=512 (30 layers in Hy4.1)
    cuda_mla::MlaAttentionParams ap_swa{};
    ap_swa.qt = d_qt.as<std::uint16_t>();
    ap_swa.latent = d_lat.as<std::uint16_t>();
    ap_swa.sinks = d_sinks.as<float>();
    ap_swa.out = d_out.as<float>();
    ap_swa.rows = kR;
    ap_swa.heads = kSwaH;
    ap_swa.pos0 = 0U;
    ap_swa.window = kWin;
    ap_swa.ring_mask = kWin - 1U;
    ap_swa.scale = 0.0625F;
    ap_swa.fast_flash_prefill = true;

    const double swa_ms = measure_median_ms(ap_swa);
    // Exact valid key pairs for p2048 SWA W=512: sum_{r=0}^{511}(r+1) + (2048-512)*512 = 131328 + 786432 = 917760
    const double swa_pairs = 917760.0 * static_cast<double>(kSwaH);
    const double swa_gflops = swa_pairs * 2.0 * (static_cast<double>(kRow) + static_cast<double>(kLat)) / 1e9;
    const double swa_tflops = (swa_gflops / 1e3) / (swa_ms * 1e-3);

    // 2. DSA H=32, dense causal W=0 (12 layers in Hy4.1)
    cuda_mla::MlaAttentionParams ap_dsa = ap_swa;
    ap_dsa.heads = kDsaH;
    ap_dsa.window = 0U;
    ap_dsa.ring_mask = 0U;

    const double dsa_ms = measure_median_ms(ap_dsa);
    // Exact valid key pairs for p2048 causal: 2048*2049/2 = 2098176
    const double dsa_pairs = 2098176.0 * static_cast<double>(kDsaH);
    const double dsa_gflops = dsa_pairs * 2.0 * (static_cast<double>(kRow) + static_cast<double>(kLat)) / 1e9;
    const double dsa_tflops = (dsa_gflops / 1e3) / (dsa_ms * 1e-3);

    const double total_42L_ms = 30.0 * swa_ms + 12.0 * dsa_ms;
    const double total_42L_tflops = ((30.0 * swa_gflops + 12.0 * dsa_gflops) / 1e3) / (total_42L_ms * 1e-3);

    std::cout << "  SWA (H=64, W=512, R=2048): " << std::setw(7) << swa_ms << " ms/layer | 30L=" << std::setw(7)
              << (30.0 * swa_ms) << " ms | " << std::setprecision(1) << swa_tflops << " TFLOP/s\n"
              << std::setprecision(3);
    std::cout << "  DSA (H=32, causal, R=2048): " << std::setw(6) << dsa_ms << " ms/layer | 12L=" << std::setw(7)
              << (12.0 * dsa_ms) << " ms | " << std::setprecision(1) << dsa_tflops << " TFLOP/s\n"
              << std::setprecision(3);
    std::cout << "  Total 42L p2048 FlashMLA (30 SWA + 12 DSA): " << std::setw(7) << total_42L_ms
              << " ms | effective " << std::setprecision(1) << total_42L_tflops << " TFLOP/s\n"
              << std::setprecision(2);
}

void run_sparse_flashmla_benchmarks(std::mt19937& rng) {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::cout << "\n=== RTX PRO 6000 (sm_" << prop.major << prop.minor << ", "
              << prop.multiProcessorCount << " SMs, L2=" << (prop.l2CacheSize >> 20)
              << " MiB) Opus #4 Sparse FlashMLA & Indexer Benchmark (8K / 32K) ===\n"
              << std::fixed << std::setprecision(3);

    constexpr std::uint32_t kMaxR = 2048U, kLat = 512U, kRow = 576U, kDsaH = 32U, kListStride = 2048U;
    constexpr std::uint32_t kMaxCache = 32768U + kMaxR;
    constexpr std::uint32_t kIdxDim = 128U, kIdxH = 16U, kRatio = 4U, kPickGroups = 511U;
    constexpr std::uint32_t kGroupCap = kMaxCache / kRatio;
    constexpr float kHeadScale = 0.0220970869F;

    std::normal_distribution<float> nd(0.0F, 0.4F);
    std::vector<std::uint16_t> h_lat(std::size_t{kMaxCache} * kRow);
    for (std::size_t i = 0; i < 4096U * kRow; ++i) h_lat[i] = strix::weight::scalar_float::bf16_encode(nd(rng));
    for (std::uint32_t s = 4096U; s < kMaxCache; ++s) {
        std::memcpy(h_lat.data() + std::size_t{s} * kRow, h_lat.data() + std::size_t{s & 4095U} * kRow,
                    kRow * sizeof(std::uint16_t));
    }
    std::vector<std::uint16_t> h_qt(std::size_t{kMaxR} * 64U * kRow);
    for (std::size_t i = 0; i < h_qt.size(); ++i) h_qt[i] = h_lat[i % (4096U * kRow)];
    std::vector<float> h_sinks(64U, 0.1F);

    DevBuf d_qt(h_qt.size() * 2ULL), d_lat(h_lat.size() * 2ULL), d_sinks(64U * 4ULL),
        d_out(std::size_t{kMaxR} * 64U * kLat * 4ULL),
        d_spl(std::size_t{kMaxR} * kListStride * 4ULL), d_spc(kMaxR * 4ULL);
    d_qt.upload(h_qt.data(), d_qt.bytes);
    d_lat.upload(h_lat.data(), d_lat.bytes);
    d_sinks.upload(h_sinks.data(), d_sinks.bytes);

    auto measure_median_ms = [&](auto&& fn, int warm = 3, int iters = 8) {
        for (int i = 0; i < warm; ++i) fn();
        ck(cudaDeviceSynchronize(), "sp bench warm sync");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "sp e0");
        ck(cudaEventCreate(&e1), "sp e1");
        std::array<double, 5> trials{};
        for (double& tr : trials) {
            ck(cudaEventRecord(e0), "sp r0");
            for (int i = 0; i < iters; ++i) fn();
            ck(cudaEventRecord(e1), "sp r1");
            ck(cudaEventSynchronize(e1), "sp sync");
            float ms = 0.0F;
            ck(cudaEventElapsedTime(&ms, e0, e1), "sp elapsed");
            tr = static_cast<double>(ms) / static_cast<double>(iters);
        }
        std::sort(trials.begin(), trials.end());
        ck(cudaEventDestroy(e0), "sp d0");
        ck(cudaEventDestroy(e1), "sp d1");
        return trials[2];
    };

    struct SpBenchCase {
        std::uint32_t pos0;
        std::uint32_t R;
        std::uint32_t H;
        std::uint32_t cnt;
        const char* label;
    };
    const std::array<SpBenchCase, 4> sp_cases = {{
        {8192U,  2048U, kDsaH, 2048U, "DSA Sparse 8K  (pos=8192,  R=2048, H=32, cnt=2048)"},
        {32768U, 2048U, kDsaH, 2048U, "DSA Sparse 32K (pos=32768, R=2048, H=32, cnt=2048)"},
        {32768U, 515U,  kDsaH, 2045U, "DSA Sparse 32K odd-tail (pos=32768, R=515, cnt=2045)"},
        {8192U,  2048U, 64U,   2048U, "Sparse H=64 8K (pos=8192,  R=2048, H=64, cnt=2048)"},
    }};

    std::cout << "\n-- [A] Sparse MLA Attention (controlled by STRIX_CUDA_SPARSE_FLASH_MLA=0|1) --\n";
    for (const auto& sc : sp_cases) {
        std::vector<std::uint32_t> h_lists(std::size_t{sc.R} * kListStride, 0U);
        std::vector<std::uint32_t> h_cnts(sc.R, sc.cnt);
        const std::uint32_t groups_avail = sc.pos0 / kRatio;
        for (std::uint32_t r = 0; r < sc.R; ++r) {
            for (std::uint32_t i = 0; i < sc.cnt; ++i) {
                const std::uint32_t g = ((i >> 2U) * 13U + r * 7U) % groups_avail;
                h_lists[std::size_t{r} * kListStride + i] = g * kRatio + (i & 3U);
            }
        }
        d_spl.upload(h_lists.data(), h_lists.size() * 4ULL);
        d_spc.upload(h_cnts.data(), h_cnts.size() * 4ULL);

        cuda_mla::MlaAttentionParams ap{};
        ap.qt = d_qt.as<std::uint16_t>();
        ap.latent = d_lat.as<std::uint16_t>();
        ap.sinks = d_sinks.as<float>();
        ap.out = d_out.as<float>();
        ap.sparse_lists = d_spl.as<std::uint32_t>();
        ap.sparse_counts = d_spc.as<std::uint32_t>();
        ap.list_stride = kListStride;
        ap.rows = sc.R;
        ap.heads = sc.H;
        ap.pos0 = sc.pos0;
        ap.scale = 0.0625F;
        ap.fast_flash_prefill = true;

        const double ms = measure_median_ms([&] { ck(cuda_mla::enqueue_mla_attention(ap), sc.label); }, 2, 5);
        const double pairs = static_cast<double>(sc.R) * static_cast<double>(sc.H) * static_cast<double>(sc.cnt);
        const double gflops = pairs * 2.0 * (static_cast<double>(kRow) + static_cast<double>(kLat)) / 1e9;
        const double tflops = (gflops / 1e3) / (ms * 1e-3);
        std::cout << "  " << std::setw(52) << sc.label << ": " << std::setw(7) << ms << " ms/layer | 12L="
                  << std::setw(7) << (12.0 * ms) << " ms | " << std::setprecision(1) << tflops << " TFLOP/s\n"
                  << std::setprecision(3);
    }

    // [B] Indexer Score Kernel: Legacy Scalar vs New 0-ULP Tiled cp.async.cg (8K & 32K, R=2048 and R=1).
    std::cout << "\n-- [B] Indexer Score Kernel: Legacy Scalar vs New 0-ULP Tiled cp.async.cg --\n";
    {
        DevBuf d_gk(std::size_t{kGroupCap} * kIdxDim * 2ULL),
            d_iq(std::size_t{kMaxR} * kIdxH * kIdxDim * 4ULL),
            d_hw(std::size_t{kMaxR} * kIdxH * 4ULL),
            d_skeys_old(std::size_t{kMaxR} * kGroupCap * 4ULL),
            d_skeys_new(std::size_t{kMaxR} * kGroupCap * 4ULL),
            d_lists(std::size_t{kMaxR} * kListStride * 4ULL),
            d_cnts(kMaxR * 4ULL);
        ck(cudaMemset(d_gk.ptr, 0x3C, d_gk.bytes), "memset gk");
        ck(cudaMemset(d_iq.ptr, 0x3C, d_iq.bytes), "memset iq");
        ck(cudaMemset(d_hw.ptr, 0x3C, d_hw.bytes), "memset hw");

        struct IdxBench {
            std::uint32_t pos0;
            std::uint32_t R;
            const char* label;
        };
        const std::array<IdxBench, 3> ib_cases = {{
            {8192U,  2048U, "Indexer 8K  prefill (pos=8192,  own=2048, R=2048)"},
            {32768U, 2048U, "Indexer 32K prefill (pos=32768, own=8192, R=2048)"},
            {32768U, 1U,    "Indexer 32K decode  (pos=32768, own=8192, R=1)   "},
        }};
        for (const auto& ib : ib_cases) {
            const std::uint32_t max_own = (ib.pos0 + ib.R - 1U) / kRatio;
            const dim3 old_grid((max_own + 127U) / 128U, ib.R);
            const double old_ms = measure_median_ms(
                [&] {
                    legacy_scalar_indexer_score_kernel<<<old_grid, 128U>>>(
                        d_gk.as<std::uint16_t>(), d_iq.as<float>(), d_hw.as<float>(),
                        d_skeys_old.as<std::uint32_t>(), ib.pos0, kPickGroups, kRatio, kGroupCap, kHeadScale, nullptr);
                    ck(cudaGetLastError(), "legacy idx bench");
                },
                2, 5);
            cuda_mla::IndexerSelectParams sp{};
            sp.group_keys = d_gk.as<std::uint16_t>();
            sp.iq = d_iq.as<float>();
            sp.hw = d_hw.as<float>();
            sp.score_keys = d_skeys_new.as<std::uint32_t>();
            sp.lists = d_lists.as<std::uint32_t>();
            sp.counts = d_cnts.as<std::uint32_t>();
            sp.rows = ib.R;
            sp.pos0 = ib.pos0;
            sp.group_cap = kGroupCap;
            sp.pick_groups = kPickGroups;
            sp.ratio = kRatio;
            sp.list_stride = kListStride;
            sp.head_scale = kHeadScale;
            const double new_total_ms = measure_median_ms(
                [&] { ck(cuda_mla::enqueue_indexer_score_select(sp), "new idx select bench"); }, 3, 10);
            std::cout << "  " << ib.label << ": old_score=" << std::setw(7) << old_ms
                      << " ms | new_score+radix=" << std::setw(6) << new_total_ms << " ms | speedup>="
                      << std::setprecision(2) << (old_ms / new_total_ms) << "x (12L saved: "
                      << ((old_ms - new_total_ms) * 12.0) << " ms)\n"
                      << std::setprecision(3);
        }
    }
    std::cout << std::setprecision(2);
}

// ============================================================================================================
// Test 11 (C2): Fused A8 g32 IMMA int4_g128 MoE Prefill v2 (5x16B cp.async.cg + ldmatrix.x4 + BN=128 down +
//               vec4 combine) 0-ULP Parity vs CPU FMA Oracle
// ============================================================================================================

float a8_int4_g128_fma_oracle_row(const std::uint8_t* w_row, std::uint32_t width,
                                  const std::int8_t* codes, const float* deltas, const std::int32_t* sums) {
    const std::uint32_t groups128 = width / 128U;
    float acc = 0.0F;
    for (std::uint32_t grp = 0U; grp < groups128; ++grp) {
        const std::uint8_t* blk = w_row + static_cast<std::size_t>(grp) * 68U;
        float sc = 0.0F;
        std::memcpy(&sc, blk, sizeof(float));
        for (std::uint32_t sub = 0U; sub < 4U; ++sub) {
            const std::uint32_t g32 = grp * 4U + sub;
            int dot = 0;
            for (std::uint32_t j = 0U; j < 32U; ++j) {
                const std::uint32_t col = sub * 32U + j;
                const std::uint8_t byte = blk[4U + (col >> 1U)];
                const int nib = static_cast<int>((col & 1U) ? (byte >> 4U) : (byte & 0xFU));
                dot += nib * static_cast<int>(codes[static_cast<std::size_t>(g32) * 32U + j]);
            }
            acc = std::fmaf(sc * deltas[g32], static_cast<float>(dot - 8 * sums[g32]), acc);
        }
    }
    return acc;
}

void test_int4_g128_moe_imma_c2_parity(std::mt19937& rng) {
    constexpr std::uint32_t L = 1536, I = 1536, E = 8, K = 4, R = 73;
    const auto gate_h = make_g128_blocks(std::size_t{E} * I, L, rng, true);
    const auto up_h = make_g128_blocks(std::size_t{E} * I, L, rng, true);
    const auto down_h = make_g128_blocks(std::size_t{E} * L, I, rng, true);

    std::normal_distribution<float> nd(0.0F, 0.8F);
    std::uniform_real_distribution<float> wd(0.1F, 1.5F);
    std::vector<float> x(std::size_t{R} * L);
    for (float& v : x) v = nd(rng);
    std::vector<std::uint32_t> routes(std::size_t{R} * K);
    std::vector<float> rweights(std::size_t{R} * K);
    for (std::uint32_t r = 0U; r < R; ++r) {
        for (std::uint32_t k = 0U; k < K; ++k) {
            // Skew expert 0 to >64 assignments (73 -> splits into 64 + 9 tiles!) while spreading others.
            routes[std::size_t{r} * K + k] = (k == 0U) ? 0U : (1U + ((r + k * 2U) % (E - 1U)));
            rweights[std::size_t{r} * K + k] = wd(rng);
        }
    }

    DevBuf d_x(x.size() * 4ULL), d_gate(gate_h.size()), d_up(up_h.size()), d_down(down_h.size()),
        d_routes(routes.size() * 4ULL), d_rw(rweights.size() * 4ULL),
        d_rawdots(std::size_t{R} * K * L * 4ULL), d_comb(std::size_t{R} * L * 4ULL),
        d_status(4ULL),
        d_xc(std::size_t{R} * L), d_xd(std::size_t{R} * (L / 32U) * 4ULL), d_xs(std::size_t{R} * (L / 32U) * 4ULL),
        d_ac(std::size_t{R} * K * I), d_ad(std::size_t{R} * K * (I / 32U) * 4ULL),
        d_as(std::size_t{R} * K * (I / 32U) * 4ULL),
        d_csr(cuda_g128::prefill_csr_workspace_bytes(R, K, E));
    d_x.upload(x.data(), d_x.bytes);
    d_gate.upload(gate_h.data(), d_gate.bytes);
    d_up.upload(up_h.data(), d_up.bytes);
    d_down.upload(down_h.data(), d_down.bytes);
    d_routes.upload(routes.data(), d_routes.bytes);
    d_rw.upload(rweights.data(), d_rw.bytes);
    ck(cudaMemset(d_status.ptr, 0, 4ULL), "c2 clear status");

    const auto csr = cuda_g128::bind_prefill_csr_plan(d_csr.ptr, R, K, E);
    cuda_g128::MoeShape ms{L, I, E, K, R};
    cuda_g128::MoeBindings mb{};
    mb.input = d_x.as<float>();
    mb.gate = d_gate.as<std::uint8_t>();
    mb.up = d_up.as<std::uint8_t>();
    mb.down = d_down.as<std::uint8_t>();
    mb.routes = d_routes.as<std::uint32_t>();
    mb.route_weights = d_rw.as<float>();
    mb.rawdots = d_rawdots.as<float>();
    mb.combined = d_comb.as<float>();
    mb.status = d_status.as<std::uint32_t>();
    mb.fused_gate_up = false;
    mb.swiglu_limit = 10.0F;
    mb.combine_mode = cuda_g128::CombineMode::bf16_steps;

    cuda_g128::MoeA8Scratch a8s{};
    a8s.x_codes = d_xc.as<std::int8_t>();
    a8s.x_deltas = d_xd.as<float>();
    a8s.x_sums = d_xs.as<std::int32_t>();
    a8s.act_codes = d_ac.as<std::int8_t>();
    a8s.act_deltas = d_ad.as<float>();
    a8s.act_sums = d_as.as<std::int32_t>();

    ck(cuda_g128::enqueue_moe_prefill_a8_imma(ms, mb, csr, a8s), "c2 moe prefill a8 imma");
    ck(cudaDeviceSynchronize(), "c2 moe sync");

    const auto gpu_raw = d_rawdots.download<float>(std::size_t{R} * K * L);
    const auto gpu_comb = d_comb.download<float>(std::size_t{R} * L);
    const auto gpu_stat = d_status.download<std::uint32_t>(1U);
    expect(gpu_stat[0] == 0U, "c2 moe status != 0");

    // Check sampled rows (0, 31, 63, 64, 72) across ALL L columns with 0-ULP bit-exact oracle!
    const bool raw_bf16 = ::strix::envcfg::strict_flag("STRIX_CUDA_INT4_RAW_BF16", false);
    const std::size_t row_stride_l = g128::row_block_bytes(L);
    const std::size_t row_stride_i = g128::row_block_bytes(I);
    const std::array<std::uint32_t, 5> sample_rows{0U, 31U, 63U, 64U, 72U};
    std::size_t raw_diffs = 0U, comb_diffs = 0U;
    std::vector<float> ref_comb_all, got_comb_all;
    std::vector<float> act_f(I);
    for (const std::uint32_t r : sample_rows) {
        const auto qx = a8::quantize_f32(std::span(x).subspan(std::size_t{r} * L, L));
        std::vector<std::vector<float>> slot_raw(K, std::vector<float>(L));
        for (std::uint32_t k = 0U; k < K; ++k) {
            const std::uint32_t e = routes[std::size_t{r} * K + k];
            for (std::uint32_t i = 0U; i < I; ++i) {
                const std::uint8_t* gr = gate_h.data() + (std::size_t{e} * I + i) * row_stride_l;
                const std::uint8_t* ur = up_h.data() + (std::size_t{e} * I + i) * row_stride_l;
                const float gv = a8_int4_g128_fma_oracle_row(gr, L, qx.codes.data(), qx.deltas.data(), qx.sums.data());
                const float uv = a8_int4_g128_fma_oracle_row(ur, L, qx.codes.data(), qx.deltas.data(), qx.sums.data());
                act_f[i] = strix::moe::declared_math::swiglu_clamped(gv, uv, 10.0F);
            }
            const auto qa = a8::quantize_f32(act_f);
            for (std::uint32_t d = 0U; d < L; ++d) {
                const std::uint8_t* dr = down_h.data() + (std::size_t{e} * L + d) * row_stride_i;
                const float ref_v = a8_int4_g128_fma_oracle_row(dr, I, qa.codes.data(), qa.deltas.data(), qa.sums.data());
                slot_raw[k][d] = ref_v;
                if (!raw_bf16) {
                    const float got_v = gpu_raw[(std::size_t{r} * K + k) * L + d];
                    if (std::bit_cast<std::uint32_t>(ref_v) != std::bit_cast<std::uint32_t>(got_v)) ++raw_diffs;
                }
            }
        }
        for (std::uint32_t d = 0U; d < L; ++d) {
            float acc = 0.0F;
            float acc_bf16 = 0.0F;
            for (std::uint32_t k = 0U; k < K; ++k) {
                const float w = rweights[std::size_t{r} * K + k];
                const float term = strix::numeric::round_to_bf16(slot_raw[k][d] * w);
                acc = strix::numeric::round_to_bf16(acc + term);
                const float term_b = strix::numeric::round_to_bf16(strix::numeric::round_to_bf16(slot_raw[k][d]) * w);
                acc_bf16 = strix::numeric::round_to_bf16(acc_bf16 + term_b);
            }
            const float got_c = gpu_comb[std::size_t{r} * L + d];
            ref_comb_all.push_back(acc);
            got_comb_all.push_back(got_c);
            const float expected_c = raw_bf16 ? acc_bf16 : acc;
            if (std::bit_cast<std::uint32_t>(expected_c) != std::bit_cast<std::uint32_t>(got_c)) ++comb_diffs;
        }
    }
    expect(raw_diffs == 0U && comb_diffs == 0U,
           "C2 int4_g128 MoE IMMA v2 parity failed: raw_diffs=" + std::to_string(raw_diffs) +
               " comb_diffs=" + std::to_string(comb_diffs));
    if (raw_bf16) {
        const auto m = compare_f32(ref_comb_all, got_comb_all);
        expect(m.cosine > 0.99999, "C2 raw_bf16 cosine too low");
        std::cout << "[PASS] C2 int4_g128 MoE IMMA v2 (RAW_BF16=1, L=1536,I=1536,E=8,K=4,R=73): bf16_oracle_diffs="
                  << comb_diffs << " vs_f32_raw_cos=" << std::setprecision(9) << m.cosine
                  << " max_abs=" << m.max_abs << "\n";
    } else {
        std::cout << "[PASS] C2 int4_g128 MoE IMMA v2 (L=1536,I=1536,E=8,K=4,R=73): raw_diffs=" << raw_diffs
                  << " comb_diffs=" << comb_diffs << "\n";
        // Also verify policy-driven MoeBindings::raw_bf16=true when STRIX_CUDA_INT4_RAW_BF16 is unset.
        const char* raw_env = ::strix::envcfg::lookup_unrecorded("STRIX_CUDA_INT4_RAW_BF16");
        if (raw_env == nullptr || raw_env[0] == '\0') {
            mb.raw_bf16 = true;
            ck(cuda_g128::enqueue_moe_prefill_a8_imma(ms, mb, csr, a8s), "c2 moe prefill a8 imma raw_bf16");
            ck(cudaDeviceSynchronize(), "c2 moe raw_bf16 sync");
            const auto gpu_comb_bf16 = d_comb.download<float>(std::size_t{R} * L);
            std::size_t bf16_diffs = 0U;
            std::vector<float> got_bf16_all;
            for (const std::uint32_t r : sample_rows) {
                const auto qx = a8::quantize_f32(std::span(x).subspan(std::size_t{r} * L, L));
                std::vector<std::vector<float>> slot_raw(K, std::vector<float>(L));
                for (std::uint32_t k = 0U; k < K; ++k) {
                    const std::uint32_t e = routes[std::size_t{r} * K + k];
                    for (std::uint32_t i = 0U; i < I; ++i) {
                        const std::uint8_t* gr = gate_h.data() + (std::size_t{e} * I + i) * row_stride_l;
                        const std::uint8_t* ur = up_h.data() + (std::size_t{e} * I + i) * row_stride_l;
                        const float gv = a8_int4_g128_fma_oracle_row(gr, L, qx.codes.data(), qx.deltas.data(), qx.sums.data());
                        const float uv = a8_int4_g128_fma_oracle_row(ur, L, qx.codes.data(), qx.deltas.data(), qx.sums.data());
                        act_f[i] = strix::moe::declared_math::swiglu_clamped(gv, uv, 10.0F);
                    }
                    const auto qa = a8::quantize_f32(act_f);
                    for (std::uint32_t d = 0U; d < L; ++d) {
                        const std::uint8_t* dr = down_h.data() + (std::size_t{e} * L + d) * row_stride_i;
                        slot_raw[k][d] = a8_int4_g128_fma_oracle_row(dr, I, qa.codes.data(), qa.deltas.data(), qa.sums.data());
                    }
                }
                for (std::uint32_t d = 0U; d < L; ++d) {
                    float acc_bf16 = 0.0F;
                    for (std::uint32_t k = 0U; k < K; ++k) {
                        const float w = rweights[std::size_t{r} * K + k];
                        const float term_b = strix::numeric::round_to_bf16(strix::numeric::round_to_bf16(slot_raw[k][d]) * w);
                        acc_bf16 = strix::numeric::round_to_bf16(acc_bf16 + term_b);
                    }
                    const float got_c = gpu_comb_bf16[std::size_t{r} * L + d];
                    got_bf16_all.push_back(got_c);
                    if (std::bit_cast<std::uint32_t>(acc_bf16) != std::bit_cast<std::uint32_t>(got_c)) ++bf16_diffs;
                }
            }
            const auto mb_m = compare_f32(ref_comb_all, got_bf16_all);
            expect(bf16_diffs == 0U && mb_m.cosine > 0.99999,
                   "C2 MoeBindings::raw_bf16=true parity failed: diffs=" + std::to_string(bf16_diffs));
            std::cout << "[PASS] C2 int4_g128 MoE IMMA v2 (MoeBindings::raw_bf16=true): bf16_oracle_diffs="
                      << bf16_diffs << " vs_f32_raw_cos=" << std::setprecision(9) << mb_m.cosine
                      << " max_abs=" << mb_m.max_abs << "\n";
        }
    }
}

void test_int4_g128_linear_rows_parity(std::mt19937& rng) {
    // Tests shared int4_g128::enqueue_linear_rows across even & odd group counts and R=1, 2, 7, 8, 11:
    //   1. High-precision match against double-precision CPU decode_row_blocks reference.
    //   2. 0-ULP bitwise parity between multi-row R=k and k independent R=1 calls.
    struct Case {
        std::uint32_t in_cols;
        std::uint32_t out_rows;
        std::uint32_t rows;
    };
    const std::array<Case, 5> cases{{
        {3072U, 257U, 7U},   // Hy4.1 DFly2 draft head hidden=3072, k=7, non-multiple-of-8 out_rows
        {3072U, 128U, 1U},   // R=1 single-load path
        {384U, 73U, 8U},     // Odd group count (3 groups) + max batch R=8
        {128U, 64U, 2U},     // Single group (1 group)
        {512U, 99U, 11U},    // Multi-batch R=11 (8 + 3)
    }};

    std::uniform_real_distribution<float> xdist(-1.0F, 1.0F);
    for (const auto& tc : cases) {
        const std::size_t row_bytes = g128::row_block_bytes(tc.in_cols);
        const std::vector<std::uint8_t> w_h = make_g128_blocks(tc.out_rows, tc.in_cols, rng, true);

        std::vector<float> x_h(std::size_t{tc.rows} * tc.in_cols);
        for (float& v : x_h) v = xdist(rng);

        // Double-precision CPU reference from decoded int4_g128 weights.
        std::vector<float> w_dec(std::size_t{tc.out_rows} * tc.in_cols);
        for (std::uint32_t o = 0U; o < tc.out_rows; ++o) {
            expect(g128::decode_row_blocks(
                       std::span<const std::uint8_t>(w_h.data() + std::size_t{o} * row_bytes, row_bytes),
                       tc.in_cols, std::span<float>(w_dec.data() + std::size_t{o} * tc.in_cols, tc.in_cols)),
                   "linear_rows decode_row_blocks failed");
        }
        std::vector<float> ref(std::size_t{tc.rows} * tc.out_rows, 0.0F);
        for (std::uint32_t r = 0U; r < tc.rows; ++r) {
            for (std::uint32_t o = 0U; o < tc.out_rows; ++o) {
                double s = 0.0;
                for (std::uint32_t c = 0U; c < tc.in_cols; ++c) {
                    s += double(w_dec[std::size_t{o} * tc.in_cols + c]) * double(x_h[std::size_t{r} * tc.in_cols + c]);
                }
                ref[std::size_t{r} * tc.out_rows + o] = static_cast<float>(s);
            }
        }

        DevBuf d_w(w_h.size()), d_x(x_h.size() * sizeof(float)), d_y(ref.size() * sizeof(float)),
            d_y_r1(ref.size() * sizeof(float));
        d_w.upload(w_h.data(), d_w.bytes);
        d_x.upload(x_h.data(), d_x.bytes);

        ck(cuda_g128::enqueue_linear_rows(d_w.as<std::uint8_t>(), d_x.as<float>(), d_y.as<float>(),
                                          tc.rows, tc.in_cols, tc.out_rows),
           "enqueue_linear_rows batched");
        for (std::uint32_t r = 0U; r < tc.rows; ++r) {
            ck(cuda_g128::enqueue_linear_rows(d_w.as<std::uint8_t>(),
                                              d_x.as<float>() + std::size_t{r} * tc.in_cols,
                                              d_y_r1.as<float>() + std::size_t{r} * tc.out_rows,
                                              1U, tc.in_cols, tc.out_rows),
               "enqueue_linear_rows r1");
        }
        ck(cudaDeviceSynchronize(), "linear_rows sync");

        const auto got = d_y.download<float>(ref.size());
        const auto got_r1 = d_y_r1.download<float>(ref.size());
        const auto m = compare_f32(ref, got);
        std::size_t bit_diffs = 0U;
        for (std::size_t i = 0U; i < ref.size(); ++i) {
            if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(got_r1[i])) ++bit_diffs;
        }
        expect(m.cosine > 0.999999 && m.max_abs < 1e-4,
               "int4_g128 linear_rows ref mismatch (in=" + std::to_string(tc.in_cols) +
                   " out=" + std::to_string(tc.out_rows) + " R=" + std::to_string(tc.rows) +
                   "): cos=" + std::to_string(m.cosine) + " max_abs=" + std::to_string(m.max_abs));
        expect(bit_diffs == 0U,
               "int4_g128 linear_rows R-vs-R1 bit_diffs=" + std::to_string(bit_diffs));
    }
    std::cout << "[PASS] int4_g128 enqueue_linear_rows parity (5 shapes, R=1..11, 0-ULP vs R=1)\n";
}

void run_c2_imma_r2048_benchmarks(std::mt19937& rng) {
    constexpr std::uint32_t L = 1536, I = 1536, E = 512, K = 16, R = 2048;
    const std::size_t gu_row_bytes = g128::row_block_bytes(L);
    const std::size_t dn_row_bytes = g128::row_block_bytes(I);
    const std::size_t total_gu_bytes = std::size_t{E} * 2U * I * gu_row_bytes;
    const std::size_t total_dn_bytes = std::size_t{E} * L * dn_row_bytes;

    DevBuf d_gu(total_gu_bytes), d_dn(total_dn_bytes);
    ck(cudaMemset(d_gu.ptr, 0x3C, total_gu_bytes), "c2b memset gu");
    ck(cudaMemset(d_dn.ptr, 0x3C, total_dn_bytes), "c2b memset dn");

    std::vector<float> h_x(std::size_t{R} * L, 0.25F);
    std::vector<float> h_rw(std::size_t{R} * K, 1.0F / K);
    DevBuf d_x(h_x.size() * 4ULL), d_rw(h_rw.size() * 4ULL),
        d_raw(std::size_t{R} * K * L * 4ULL), d_comb(std::size_t{R} * L * 4ULL),
        d_routes(std::size_t{R} * K * 4ULL),
        d_xc(std::size_t{R} * L), d_xd(std::size_t{R} * (L / 32U) * 4ULL), d_xs(std::size_t{R} * (L / 32U) * 4ULL),
        d_ac(std::size_t{R} * K * I), d_ad(std::size_t{R} * K * (I / 32U) * 4ULL),
        d_as(std::size_t{R} * K * (I / 32U) * 4ULL),
        d_csr(cuda_g128::prefill_csr_workspace_bytes(R, K, E)), d_status(4ULL);
    d_x.upload(h_x.data(), d_x.bytes);
    d_rw.upload(h_rw.data(), d_rw.bytes);

    cuda_g128::MoeShape ms{L, I, E, K, R};
    cuda_g128::MoeBindings mb{};
    mb.input = d_x.as<float>();
    mb.gate = d_gu.as<std::uint8_t>();
    mb.down = d_dn.as<std::uint8_t>();
    mb.routes = d_routes.as<std::uint32_t>();
    mb.route_weights = d_rw.as<float>();
    mb.rawdots = d_raw.as<float>();
    mb.combined = d_comb.as<float>();
    mb.status = d_status.as<std::uint32_t>();
    mb.fused_gate_up = true;
    mb.swiglu_limit = 10.0F;
    mb.combine_mode = cuda_g128::CombineMode::bf16_steps;

    cuda_g128::MoeA8Scratch a8s{};
    a8s.x_codes = d_xc.as<std::int8_t>();
    a8s.x_deltas = d_xd.as<float>();
    a8s.x_sums = d_xs.as<std::int32_t>();
    a8s.act_codes = d_ac.as<std::int8_t>();
    a8s.act_deltas = d_ad.as<float>();
    a8s.act_sums = d_as.as<std::int32_t>();
    const auto csr = cuda_g128::bind_prefill_csr_plan(d_csr.ptr, R, K, E);

    for (int mode = 0; mode < 2; ++mode) {
        std::vector<std::uint32_t> r_ids(std::size_t{R} * K);
        std::uniform_int_distribution<std::uint32_t> edist(0U, E - 1U);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (std::uint32_t r = 0U; r < R; ++r) {
            for (std::uint32_t k = 0U; k < K; ++k) {
                std::uint32_t e = (mode == 0)
                    ? edist(rng)
                    : static_cast<std::uint32_t>(std::min<double>(E - 1.0, std::pow(u01(rng), 2.2) * E));
                for (std::uint32_t p = 0U; p < k; ++p) {
                    if (r_ids[std::size_t{r} * K + p] == e) {
                        e = (e + 1U) % E;
                        p = static_cast<std::uint32_t>(-1);
                    }
                }
                r_ids[std::size_t{r} * K + k] = e;
            }
        }
        d_routes.upload(r_ids.data(), r_ids.size() * sizeof(std::uint32_t));
        const double us = bench_us(
            [&] { ck(cuda_g128::enqueue_moe_prefill_a8_imma(ms, mb, csr, a8s), "c2 bench"); },
            5, 25);
        std::cout << "  C2 IMMA R=2048 (" << (mode == 0 ? "uniform" : "skewed ") << "): "
                  << std::fixed << std::setprecision(3) << (us / 1000.0) << " ms/L | 41L="
                  << (us * 41.0 / 1000.0) << " ms\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool check_only = false;
    bool wave_b1_only = false;
    bool prefill_r2048_only = false;
    bool q8_prefill_only = false;
    bool flashmla_only = false;
    bool sparse_flashmla_only = false;
    bool c2_bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check-only") == 0) check_only = true;
        if (std::strcmp(argv[i], "--wave-b1-bench") == 0) wave_b1_only = true;
        if (std::strcmp(argv[i], "--prefill-r2048-bench") == 0) prefill_r2048_only = true;
        if (std::strcmp(argv[i], "--q8-prefill-bench") == 0) q8_prefill_only = true;
        if (std::strcmp(argv[i], "--flashmla-bench") == 0) flashmla_only = true;
        if (std::strcmp(argv[i], "--sparse-flashmla-bench") == 0) sparse_flashmla_only = true;
        if (std::strcmp(argv[i], "--c2-bench") == 0) c2_bench_only = true;
    }

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::cout << "SKIP: no CUDA device available\n";
        return 77;
    }

    try {
        std::mt19937 rng(0x57A11C41U);
        if (c2_bench_only) {
            test_int4_g128_moe_imma_c2_parity(rng);
            run_c2_imma_r2048_benchmarks(rng);
        } else if (q8_prefill_only) {
            test_q8_a8_prefill_c1_parity(rng);
            test_rtx_c1_phase2_fusions_parity(rng);
            run_q8_a8_prefill_r2048_benchmarks(rng);
        } else if (sparse_flashmla_only) {
            test_sparse_flashmla_and_indexer_parity(rng);
            run_sparse_flashmla_benchmarks(rng);
        } else if (flashmla_only) {
            test_mla_ops_parity(rng);
            test_mla_ops_dpos0_graph_parity(rng);
            test_sparse_flashmla_and_indexer_parity(rng);
            run_flashmla_p2048_benchmarks(rng);
            run_sparse_flashmla_benchmarks(rng);
        } else {
            test_int4_g128_moe_parity(rng);
            test_prb_a8_int4_g128_parity(rng);
            test_fused_hc_parity(rng);
            test_engram_row_prep_parity(rng);
            test_dfly2_block_chain_parity(rng);
            test_wave_b1_dense_and_q8_a8_parity(rng);
            test_mla_ops_parity(rng);
            test_mla_ops_dpos0_graph_parity(rng);
            test_sparse_flashmla_and_indexer_parity(rng);
            test_int4_g128_prefill_r2048_scaling(rng);
            test_q8_a8_prefill_c1_parity(rng);
            test_rtx_c1_phase2_fusions_parity(rng);
            test_int4_g128_moe_imma_c2_parity(rng);
            test_int4_g128_linear_rows_parity(rng);
            if (!check_only) {
                if (prefill_r2048_only) {
                    run_prefill_r2048_benchmarks(rng);
                    run_q8_a8_prefill_r2048_benchmarks(rng);
                    run_flashmla_p2048_benchmarks(rng);
                    run_sparse_flashmla_benchmarks(rng);
                } else {
                    if (!wave_b1_only) {
                        run_rtx_benchmarks(rng);
                        run_prefill_r2048_benchmarks(rng);
                        run_q8_a8_prefill_r2048_benchmarks(rng);
                        run_flashmla_p2048_benchmarks(rng);
                        run_sparse_flashmla_benchmarks(rng);
                    }
                    run_wave_b1_benchmarks(rng);
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s)\n";
        return 1;
    }
    std::cout << "\nALL HY4 CUDA CORE KERNEL TESTS PASSED (0 failures).\n";
    return 0;
}
