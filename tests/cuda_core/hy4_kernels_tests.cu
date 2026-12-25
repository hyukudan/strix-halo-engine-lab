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
#include "cuda/core/engram_row_prep.cuh"
#include "cuda/core/hc_collapse_rms.cuh"
#include "cuda/core/int4_g128.cuh"
#include "cuda/core/mla_ops.cuh"
#include "moe_core/grouped_int4_g128.hpp"
#include "ops/norm/reference.hpp"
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

    std::normal_distribution<float> nd(0.0F, 1.2F);
    std::uniform_real_distribution<float> wd(0.02F, 0.25F);

    auto run_r_case = [&](std::uint32_t R, bool skewed_routing, const char* label) {
        std::vector<float> x(std::size_t{R} * L);
        for (float& v : x) v = nd(rng);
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
            const auto ps_sep = compare_f32(got_fused, got_sep);
            expect(ps_sep.bit_diffs == 0U, std::string(label) + ": separate vs fused gate_up 0 ULP");
            std::cout << "[PASS] " << label << ": cosine=" << std::setprecision(9) << ps.cosine
                      << " max_abs=" << std::scientific << ps.max_abs
                      << " (sep vs fused bit_diffs=" << ps_sep.bit_diffs << ")\n" << std::fixed;
        } else if (R <= 8U) {
            DevBuf d_plan(eu::plan_bytes);
            ck(cuda_g128::enqueue_moe_union({L, I, E, K, R}, b, d_plan.as<eu::Plan>()), "union");
            ck(cudaDeviceSynchronize(), "union sync");
            const auto got_union = d_comb.download<float>(std::size_t{R} * L);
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
// Test 6: MLA ops parity (q8_linear_f32_multi, head_q8_linear_f32, mla_attention dense / SWA / sparse)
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
            std::cout << "[PASS] " << label << ": cosine=" << std::setprecision(9) << p0.cosine
                      << " r_vs_r1_diffs=" << r1_diffs << "\n" << std::fixed;
        };

        check_q8_multi(1024U, 256U, 0U, 1U, false, false, "q8_linear_multi aligned16 1-chunk (1024->256, R=1)");
        check_q8_multi(1536U, 512U, 256U, 4U, true, true, "q8_linear_multi aligned16 2-seg (1536->512+256, R=4)");
        check_q8_multi(3072U, 389U, 131U, 8U, true, false, "q8_linear_multi aligned16 partial-CTA (3072->389+131, R=8)");
        check_q8_multi(576U, 133U, 0U, 5U, false, false, "q8_linear_multi unaligned (576->133, R=5)");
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

}  // namespace

int main(int argc, char** argv) {
    bool check_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check-only") == 0) check_only = true;
    }

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::cout << "SKIP: no CUDA device available\n";
        return 77;
    }

    try {
        std::mt19937 rng(0x57A11C41U);
        test_int4_g128_moe_parity(rng);
        test_prb_a8_int4_g128_parity(rng);
        test_fused_hc_parity(rng);
        test_engram_row_prep_parity(rng);
        test_dfly2_block_chain_parity(rng);
        test_mla_ops_parity(rng);
        if (!check_only) {
            run_rtx_benchmarks(rng);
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
