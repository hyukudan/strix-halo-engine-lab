// Device parity, quality, and direct A/B HY4-1L benchmark tests for shared HIP
// int4_g128 -> fwht128 iu4 (W4A4, 1-phase 64-row v_wmma_i32_16x16x16_iu4 @ 118.8 TOPS).
//
// Tests:
//   1. GPU vs Host int4_g128 -> fwht128 iu4 weight converter (amax / mse_clip / mse_s16): byte-identical!
//   2. GPU vs Host BF16/FP32 per-128-block fwht128 iu4 activation quantizer: byte-identical!
//   3. GPU 1-phase 64-row v_wmma_iu4 (project + down, FP32 & compact BF16, NtW=false/true, 1-phase & multi-phase)
//      vs Host exact W4A4 oracle (`dot_w4a4_ref`).
//   4. Quality (cosine similarity, rel-L2, max-abs) vs int4_g128 FP32 BASE reference and int4_g128 A8 iu8 reference
//      across amax / mse_clip / mse_s16 on HY4 geometry (L=1536, I=1536, K=16) for both Gaussian and uniform weights.
//   5. Optional `--bench`: direct A/B ms/layer on HY4-1L (L=1536, I=1536, E=512, K=16, R=2048) comparing
//      incumbent WmmaRowsStage64<24> (iu8) vs 1-phase 64-row W4A4 (iu4), plus per-stage timings and VGPR/LDS report.
#include "moe_core/grouped_int4_g128.hpp"
#include "moe_core/hip_moe_int4_g128_w4a4.hpp"
#include "strix/hip_moe_int4_g128_ref.hpp"
#include "strix/hip_moe_q4k_a8_known_rows.hpp"
#include "strix/hip_moe_q4k_a8_probe.hpp"
#include "strix/moe_route_bf16.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace a8 = strix::moe_q4k_a8;
namespace kr = strix::moe_q4k_a8::known_rows;
namespace g128 = strix::weight::int4_g128;
namespace w4 = strix::moe_core::int4_g128_w4a4;
namespace rot = strix::core::iu4a4_rot;

int failures = 0;

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Buffer {
    void* p = nullptr;
    std::uint64_t bytes = 0;
    explicit Buffer(std::uint64_t n) : bytes(n) {
        hip_ok(hipMalloc(&p, n > 0U ? n : 16U), "hipMalloc");
        if (n > 0U) hip_ok(hipMemset(p, 0, n), "hipMemset");
    }
    ~Buffer() { static_cast<void>(hipFree(p)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const void* src, std::uint64_t n) {
        hip_ok(hipMemcpy(p, src, n, hipMemcpyHostToDevice), "upload");
    }
    std::vector<std::uint8_t> host_bytes() const {
        std::vector<std::uint8_t> h(bytes);
        hip_ok(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost), "download");
        return h;
    }
    std::vector<float> host_floats() const {
        std::vector<float> h(bytes / sizeof(float));
        hip_ok(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost), "download floats");
        return h;
    }
    std::vector<std::uint16_t> host_u16() const {
        std::vector<std::uint16_t> h(bytes / sizeof(std::uint16_t));
        hip_ok(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost), "download u16");
        return h;
    }
};

std::uint16_t bf16_rne_bits(float v) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
}

std::vector<std::uint16_t> to_bf16(const std::vector<float>& src) {
    std::vector<std::uint16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = bf16_rne_bits(src[i]);
    return out;
}

std::vector<float> from_bf16(const std::vector<std::uint16_t>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = std::bit_cast<float>(std::uint32_t{src[i]} << 16U);
    return out;
}

// Generates native 68B/group INT4 g128 row-block bytes for [rows, cols].
// gaussian=true simulates realistic quantized LLM weights; gaussian=false uses uniform random nibbles.
std::vector<std::uint8_t> make_g128_matrix(
    std::size_t rows, std::size_t cols, std::mt19937& rng,
    bool gaussian = true, bool include_tiny_bf16_scales = true) {
    const std::size_t groups = cols / g128::kGroupSize;
    const std::size_t stride = g128::row_block_bytes(cols);
    std::vector<std::uint8_t> out(rows * stride);
    std::uniform_int_distribution<std::uint32_t> u32_dist(0U, 0xFFFFFFFFU);
    std::uniform_real_distribution<float> scale_dist(0.003F, 0.025F);
    std::normal_distribution<float> q_norm(0.0F, 2.6F);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t g = 0; g < groups; ++g) {
            std::uint8_t* blk = out.data() + r * stride + g * g128::kRowBlockBytes;
            float s = strix::weight::scalar_float::bf16_round(scale_dist(rng));
            if (include_tiny_bf16_scales && ((r * 7U + g * 13U) % 23U == 0U)) {
                s = strix::weight::scalar_float::bf16_round(1.4e-8F);
            }
            if ((r + g) % 19U == 0U) s = -s;
            g128::write_u32_le(blk, strix::weight::scalar_float::f2u(s));
            if (gaussian) {
                for (std::size_t w = 0; w < g128::kWordsPerGroup; ++w) {
                    int q[8];
                    for (unsigned j = 0; j < 8U; ++j) {
                        const int v = static_cast<int>(std::lround(q_norm(rng)));
                        q[j] = std::clamp(v, -8, 7);
                    }
                    g128::write_u32_le(blk + 4U + w * 4U, g128::pack_8_signed(q));
                }
            } else {
                for (std::size_t w = 0; w < g128::kWordsPerGroup; ++w) {
                    g128::write_u32_le(blk + 4U + w * 4U, u32_dist(rng));
                }
            }
        }
    }
    return out;
}

struct HostCsr {
    std::vector<unsigned> summary;
    std::vector<unsigned> rows;
    std::vector<unsigned> slots;
    std::vector<unsigned> experts;
    std::vector<unsigned> begins;
    unsigned num_batches = 0U;
};

HostCsr build_host_csr(const std::vector<std::uint32_t>& ids, unsigned R, unsigned E, unsigned K, unsigned cap = 64U) {
    std::vector<std::vector<std::pair<unsigned, unsigned>>> by_exp(E);
    for (unsigned r = 0U; r < R; ++r) {
        for (unsigned k = 0U; k < K; ++k) {
            const unsigned e = ids[std::size_t{r} * K + k];
            by_exp[e].push_back({r, k});
        }
    }
    HostCsr csr;
    csr.rows.reserve(std::size_t{R} * K);
    csr.slots.reserve(std::size_t{R} * K);
    csr.begins.push_back(0U);
    for (unsigned e = 0U; e < E; ++e) {
        const auto& v = by_exp[e];
        for (std::size_t off = 0U; off < v.size(); off += cap) {
            const std::size_t cnt = std::min<std::size_t>(cap, v.size() - off);
            for (std::size_t i = 0U; i < cnt; ++i) {
                csr.rows.push_back(v[off + i].first);
                csr.slots.push_back(v[off + i].second);
            }
            csr.experts.push_back(e);
            csr.begins.push_back(static_cast<unsigned>(csr.rows.size()));
        }
    }
    csr.num_batches = static_cast<unsigned>(csr.experts.size());
    csr.summary = {0U, 0U, csr.num_batches, 0U};
    return csr;
}

struct QualityMetrics {
    double cosine = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double rms_ref = 0.0;
};

QualityMetrics compute_quality(const std::vector<float>& ref, const std::vector<float>& got) {
    double dot = 0.0, n_ref = 0.0, n_got = 0.0, diff2 = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        dot += a * b;
        n_ref += a * a;
        n_got += b * b;
        const double d = std::abs(a - b);
        diff2 += d * d;
        if (d > max_abs) max_abs = d;
    }
    QualityMetrics q;
    q.cosine = (n_ref > 0.0 && n_got > 0.0) ? dot / (std::sqrt(n_ref) * std::sqrt(n_got)) : 0.0;
    q.rel_l2 = (n_ref > 0.0) ? std::sqrt(diff2 / n_ref) : 0.0;
    q.max_abs = max_abs;
    q.rms_ref = std::sqrt(n_ref / static_cast<double>(std::max<std::size_t>(1U, ref.size())));
    return q;
}

const char* rule_name(rot::WeightRule r) {
    switch (r) {
    case rot::WeightRule::amax: return "amax";
    case rot::WeightRule::mse_clip: return "mse_clip";
    case rot::WeightRule::mse_s16: return "mse_s16";
    }
    return "unknown";
}

// Test 1: GPU vs Host weight converter (byte-exact for amax, mse_clip, mse_s16).
void test_converter_parity(std::mt19937& rng, hipStream_t s) {
    constexpr unsigned E = 4U, N = 256U, K = 1536U;
    const auto src_h = make_g128_matrix(std::size_t{E} * N, K, rng, true, true);
    Buffer d_src(src_h.size());
    d_src.upload(src_h.data(), src_h.size());

    const std::size_t code_bytes = std::size_t{E} * w4::matrix_code_bytes(N, K);
    const std::size_t step_count = std::size_t{E} * w4::matrix_step_count(N, K);
    Buffer d_codes(code_bytes), d_steps(step_count * sizeof(float));

    for (rot::WeightRule rule : {rot::WeightRule::amax, rot::WeightRule::mse_clip, rot::WeightRule::mse_s16}) {
        std::vector<std::uint8_t> h_codes(code_bytes, 0U);
        std::vector<float> h_steps(step_count, 0.0F);
        w4::convert_int4_g128_matrix_host(src_h.data(), E, N, K, rule, h_codes.data(), h_steps.data());

        hip_ok(hipMemsetAsync(d_codes.p, 0, code_bytes, s), "zero codes");
        hip_ok(hipMemsetAsync(d_steps.p, 0, step_count * sizeof(float), s), "zero steps");
        hip_ok(w4::enqueue_convert_int4_g128_to_w4a4(
            static_cast<const std::uint8_t*>(d_src.p), E, N, K, rule,
            static_cast<std::uint8_t*>(d_codes.p), static_cast<float*>(d_steps.p), s), "convert gpu");
        hip_ok(hipStreamSynchronize(s), "convert sync");

        const auto g_codes = d_codes.host_bytes();
        const auto g_steps = d_steps.host_floats();
        bool steps_eq = (g_steps.size() == h_steps.size());
        for (std::size_t i = 0; steps_eq && i < h_steps.size(); ++i) {
            if (std::bit_cast<std::uint32_t>(g_steps[i]) != std::bit_cast<std::uint32_t>(h_steps[i])) {
                steps_eq = false;
            }
        }
        const bool codes_eq = (g_codes == h_codes);
        expect(steps_eq, std::string("converter steps bit-exact (") + rule_name(rule) + ")");
        expect(codes_eq, std::string("converter codes byte-exact (") + rule_name(rule) + ")");
    }
    std::cout << "converter parity (amax/mse_clip/mse_s16): PASS\n";
}

// Test 2: GPU vs Host input quantizer (BF16 and FP32, including zero rows & NaN propagation).
void test_input_quantise_parity(std::mt19937& rng, hipStream_t s) {
    constexpr unsigned R = 19U, L = 1536U;
    std::normal_distribution<float> nd(0.0F, 1.5F);
    std::vector<float> x_f32(std::size_t{R} * L);
    for (float& v : x_f32) v = nd(rng);
    // Row 0 all zeros; Row 7 has a NaN in block 3.
    for (unsigned k = 0; k < L; ++k) x_f32[k] = 0.0F;
    x_f32[7U * L + 3U * 128U + 19U] = std::numeric_limits<float>::quiet_NaN();

    const auto x_bf16 = to_bf16(x_f32);
    const auto x_bf16_f32 = from_bf16(x_bf16);

    const unsigned blocks = L / w4::kBlock;
    for (bool is_bf16 : {false, true}) {
        const auto& src_ref = is_bf16 ? x_bf16_f32 : x_f32;
        std::vector<std::uint8_t> h_codes(std::size_t{R} * (L / 2U), 0U);
        std::vector<std::uint32_t> h_u(std::size_t{R} * blocks, 0U);
        std::vector<float> h_base(std::size_t{R} * blocks, 0.0F);
        for (unsigned r = 0; r < R; ++r) {
            for (unsigned b = 0; b < blocks; ++b) {
                w4::quantise_act_block_host(
                    src_ref.data() + std::size_t{r} * L + std::size_t{b} * w4::kBlock,
                    h_codes.data() + std::size_t{r} * (L / 2U) + std::size_t{b} * 64U,
                    h_u[std::size_t{r} * blocks + b],
                    h_base[std::size_t{r} * blocks + b]);
            }
        }
        Buffer d_in(is_bf16 ? x_bf16.size() * 2ULL : x_f32.size() * 4ULL);
        if (is_bf16) d_in.upload(x_bf16.data(), d_in.bytes);
        else d_in.upload(x_f32.data(), d_in.bytes);
        Buffer d_codes(h_codes.size()), d_u(h_u.size() * 4ULL), d_base(h_base.size() * 4ULL), d_status(R * 4ULL);
        const w4::ActImage out{
            static_cast<std::uint8_t*>(d_codes.p),
            static_cast<std::uint32_t*>(d_u.p),
            static_cast<float*>(d_base.p),
        };
        if (is_bf16) {
            hip_ok(w4::enqueue_quantise_input<true>(
                d_in.p, std::size_t{L} * 2U, R, L, out, static_cast<unsigned*>(d_status.p), s), "q bf16");
        } else {
            hip_ok(w4::enqueue_quantise_input<false>(
                d_in.p, std::size_t{L} * 4U, R, L, out, static_cast<unsigned*>(d_status.p), s), "q f32");
        }
        hip_ok(hipStreamSynchronize(s), "q sync");

        const auto g_codes = d_codes.host_bytes();
        const auto g_u_b = d_u.host_bytes();
        std::vector<std::uint32_t> g_u(h_u.size());
        std::memcpy(g_u.data(), g_u_b.data(), g_u_b.size());
        const auto g_base = d_base.host_floats();
        const auto g_st_b = d_status.host_bytes();
        std::vector<unsigned> g_st(R);
        std::memcpy(g_st.data(), g_st_b.data(), g_st_b.size());

        bool base_eq = true;
        for (std::size_t i = 0; i < h_base.size(); ++i) {
            if (std::isnan(h_base[i])) {
                if (!std::isnan(g_base[i])) base_eq = false;
            } else if (std::bit_cast<std::uint32_t>(h_base[i]) != std::bit_cast<std::uint32_t>(g_base[i])) {
                base_eq = false;
            }
        }
        expect(g_codes == h_codes, std::string("input quantise codes byte-exact (bf16=") + (is_bf16 ? "1" : "0") + ")");
        expect(g_u == h_u, std::string("input quantise u exact (bf16=") + (is_bf16 ? "1" : "0") + ")");
        expect(base_eq, std::string("input quantise base exact (bf16=") + (is_bf16 ? "1" : "0") + ")");
        expect((g_st[7] & w4::kNonFiniteFlag) != 0U && g_st[0] == 0U, "input quantise non-finite status flag");
    }
    std::cout << "input quantise parity (FP32 & BF16, zero & NaN): PASS\n";
}

// Test 3: Full GPU 1-phase & multi-phase 64-row W4A4 pipeline vs exact host W4A4 oracle.
void test_w4a4_vs_host_oracle(
    unsigned L, unsigned I, unsigned E, unsigned K, unsigned R,
    bool compact_bf16, bool ntw, rot::WeightRule rule, std::mt19937& rng, hipStream_t s) {
    const auto gate_h = make_g128_matrix(std::size_t{E} * I, L, rng, true, true);
    const auto up_h = make_g128_matrix(std::size_t{E} * I, L, rng, true, true);
    const auto down_h = make_g128_matrix(std::size_t{E} * L, I, rng, true, true);

    const std::size_t gu_code_bytes = std::size_t{E} * w4::matrix_code_bytes(I, L);
    const std::size_t gu_step_cnt = std::size_t{E} * w4::matrix_step_count(I, L);
    const std::size_t dn_code_bytes = std::size_t{E} * w4::matrix_code_bytes(L, I);
    const std::size_t dn_step_cnt = std::size_t{E} * w4::matrix_step_count(L, I);

    std::vector<std::uint8_t> gc_h(gu_code_bytes), uc_h(gu_code_bytes), dc_h(dn_code_bytes);
    std::vector<float> gs_h(gu_step_cnt), us_h(gu_step_cnt), ds_h(dn_step_cnt);
    w4::convert_int4_g128_matrix_host(gate_h.data(), E, I, L, rule, gc_h.data(), gs_h.data());
    w4::convert_int4_g128_matrix_host(up_h.data(), E, I, L, rule, uc_h.data(), us_h.data());
    w4::convert_int4_g128_matrix_host(down_h.data(), E, L, I, rule, dc_h.data(), ds_h.data());

    Buffer d_gc(gu_code_bytes), d_gs(gu_step_cnt * 4ULL);
    Buffer d_uc(gu_code_bytes), d_us(gu_step_cnt * 4ULL);
    Buffer d_dc(dn_code_bytes), d_ds(dn_step_cnt * 4ULL);
    d_gc.upload(gc_h.data(), gc_h.size());
    d_gs.upload(gs_h.data(), gs_h.size() * 4ULL);
    d_uc.upload(uc_h.data(), uc_h.size());
    d_us.upload(us_h.data(), us_h.size() * 4ULL);
    d_dc.upload(dc_h.data(), dc_h.size());
    d_ds.upload(ds_h.data(), ds_h.size() * 4ULL);

    std::normal_distribution<float> nd(0.0F, 0.8F);
    std::vector<float> x_f32(std::size_t{R} * L);
    for (float& v : x_f32) v = nd(rng);
    const auto x_bf16 = to_bf16(x_f32);
    const auto x_ref = from_bf16(x_bf16);

    std::vector<std::uint32_t> ids(std::size_t{R} * K);
    for (unsigned r = 0; r < R; ++r) {
        for (unsigned k = 0; k < K; ++k) {
            ids[std::size_t{r} * K + k] = (r * 7U + k * 3U) % E;
        }
    }
    const HostCsr csr = build_host_csr(ids, R, E, K, w4::kBatchCap);
    const unsigned assignments = R * K;
    const float swiglu_limit = 10.0F;

    Buffer d_in(x_bf16.size() * 2ULL);
    d_in.upload(x_bf16.data(), d_in.bytes);
    Buffer d_sum(csr.summary.size() * 4ULL), d_rows(csr.rows.size() * 4ULL),
        d_slots(csr.slots.size() * 4ULL), d_exps(csr.experts.size() * 4ULL),
        d_begins(csr.begins.size() * 4ULL);
    d_sum.upload(csr.summary.data(), d_sum.bytes);
    d_rows.upload(csr.rows.data(), d_rows.bytes);
    d_slots.upload(csr.slots.data(), d_slots.bytes);
    d_exps.upload(csr.experts.data(), d_exps.bytes);
    d_begins.upload(csr.begins.data(), d_begins.bytes);

    const auto ws_lay = w4::compute_workspace_layout(R, assignments, L, I);
    Buffer d_ws(ws_lay.total_bytes);
    const std::size_t raw_row_bytes = strix::moe_route_row_bytes(L, K, compact_bf16);
    Buffer d_raw(std::size_t{R} * raw_row_bytes);

    w4::W4A4ExpertBank bank{};
    bank.gate = {static_cast<const std::uint8_t*>(d_gc.p), static_cast<const float*>(d_gs.p)};
    bank.up = {static_cast<const std::uint8_t*>(d_uc.p), static_cast<const float*>(d_us.p)};
    bank.down = {static_cast<const std::uint8_t*>(d_dc.p), static_cast<const float*>(d_ds.p)};
    bank.experts = E;
    bank.hidden = L;
    bank.inter = I;

    w4::PrefillLaunchArgs args{};
    args.bank = &bank;
    args.input = d_in.p;
    args.input_row_stride_bytes = std::size_t{L} * 2U;
    args.input_bf16 = true;
    args.csr = {
        static_cast<const unsigned*>(d_sum.p),
        static_cast<const unsigned*>(d_rows.p),
        static_cast<const unsigned*>(d_slots.p),
        static_cast<const unsigned*>(d_exps.p),
        static_cast<const unsigned*>(d_begins.p),
    };
    args.rows = R;
    args.assignments = assignments;
    args.max_batches = csr.num_batches;
    args.swiglu_limit = swiglu_limit;
    args.workspace = static_cast<std::uint8_t*>(d_ws.p);
    args.workspace_bytes = ws_lay.total_bytes;
    args.rawdots = d_raw.p;
    args.rawdots_row_stride_bytes = raw_row_bytes;
    args.compact_bf16 = compact_bf16;
    args.nontemporal_weights = ntw;
    args.phase_blocks = w4::kPhaseBlocks;

    hip_ok(w4::enqueue_prefill_w4a4_stage64(args, s), "enqueue_prefill_w4a4_stage64 (12-block)");
    hip_ok(hipStreamSynchronize(s), "w4a4 sync (12-block)");

    std::vector<float> gpu_raw(std::size_t{R} * K * L);
    std::vector<std::uint16_t> gpu_raw_u16;
    if (compact_bf16) {
        gpu_raw_u16 = d_raw.host_u16();
        gpu_raw = from_bf16(gpu_raw_u16);
    } else {
        gpu_raw = d_raw.host_floats();
    }

    // Verify all supported phase_blocks schedules (12-block full & 6-block compact) are 0-ULP bit-identical to 8-block default.
    for (unsigned alt_pb : {w4::kPhaseBlocksFull, w4::kPhaseBlocksCompact}) {
        Buffer d_ws_alt(ws_lay.total_bytes);
        Buffer d_raw_alt(std::size_t{R} * raw_row_bytes);
        args.workspace = static_cast<std::uint8_t*>(d_ws_alt.p);
        args.rawdots = d_raw_alt.p;
        args.phase_blocks = alt_pb;
        hip_ok(w4::enqueue_prefill_w4a4_stage64(args, s), "enqueue_prefill_w4a4_stage64 (alt phase_blocks)");
        hip_ok(hipStreamSynchronize(s), "w4a4 sync (alt phase_blocks)");
        bool alt_exact = true;
        if (compact_bf16) {
            const auto raw_alt_u16 = d_raw_alt.host_u16();
            alt_exact = (raw_alt_u16 == gpu_raw_u16);
        } else {
            const auto raw_alt_f32 = d_raw_alt.host_floats();
            for (std::size_t i = 0; i < raw_alt_f32.size(); ++i) {
                if (std::bit_cast<std::uint32_t>(raw_alt_f32[i]) != std::bit_cast<std::uint32_t>(gpu_raw[i])) {
                    alt_exact = false;
                    break;
                }
            }
        }
        expect(alt_exact,
               "W4A4 PB=" + std::to_string(alt_pb) + " schedule is 0-ULP bit-identical to default PB=8 (L=" +
                   std::to_string(L) + " I=" + std::to_string(I) + " R=" + std::to_string(R) +
                   " bf16=" + std::to_string(compact_bf16) + " ntw=" + std::to_string(ntw) + ")");
    }

    // Host exact W4A4 oracle over a sample of rows (or all rows for small R).
    const unsigned check_rows = std::min(R, 12U);
    const unsigned l_blocks = L / w4::kBlock;
    const unsigned i_blocks = I / w4::kBlock;
    const std::size_t gu_exp_c = w4::matrix_code_bytes(I, L);
    const std::size_t gu_exp_s = w4::matrix_step_count(I, L);
    const std::size_t dn_exp_c = w4::matrix_code_bytes(L, I);
    const std::size_t dn_exp_s = w4::matrix_step_count(L, I);

    std::vector<float> ref_vals, got_vals;
    ref_vals.reserve(std::size_t{check_rows} * K * L);
    got_vals.reserve(std::size_t{check_rows} * K * L);

    std::vector<std::uint8_t> tok_c(L / 2U), in_c(I / 2U);
    std::vector<std::uint32_t> tok_u(l_blocks), in_u(i_blocks);
    std::vector<float> tok_b(l_blocks), in_b(i_blocks), hv(I);

    for (unsigned r = 0U; r < check_rows; ++r) {
        for (unsigned b = 0U; b < l_blocks; ++b) {
            w4::quantise_act_block_host(
                x_ref.data() + std::size_t{r} * L + std::size_t{b} * w4::kBlock,
                tok_c.data() + std::size_t{b} * 64U, tok_u[b], tok_b[b]);
        }
        for (unsigned k = 0U; k < K; ++k) {
            const unsigned e = ids[std::size_t{r} * K + k];
            for (unsigned c = 0U; c < I; ++c) {
                const float g = w4::dot_w4a4_ref(
                    tok_c.data(), tok_u.data(), tok_b.data(),
                    gc_h.data() + std::size_t{e} * gu_exp_c,
                    gs_h.data() + std::size_t{e} * gu_exp_s, L, c);
                const float u = w4::dot_w4a4_ref(
                    tok_c.data(), tok_u.data(), tok_b.data(),
                    uc_h.data() + std::size_t{e} * gu_exp_c,
                    us_h.data() + std::size_t{e} * gu_exp_s, L, c);
                const auto cl = strix::moe::swiglu_clamp(g, u, swiglu_limit);
                hv[c] = (cl.gate / (1.0F + std::exp(-cl.gate))) * cl.up;
            }
            for (unsigned b = 0U; b < i_blocks; ++b) {
                w4::quantise_act_block_host(
                    hv.data() + std::size_t{b} * w4::kBlock,
                    in_c.data() + std::size_t{b} * 64U, in_u[b], in_b[b]);
            }
            for (unsigned c = 0U; c < L; ++c) {
                float y = w4::dot_w4a4_ref(
                    in_c.data(), in_u.data(), in_b.data(),
                    dc_h.data() + std::size_t{e} * dn_exp_c,
                    ds_h.data() + std::size_t{e} * dn_exp_s, I, c);
                if (compact_bf16) y = std::bit_cast<float>(std::uint32_t{bf16_rne_bits(y)} << 16U);
                ref_vals.push_back(y);
                got_vals.push_back(gpu_raw[(std::size_t{r} * K + k) * L + c]);
            }
        }
    }
    const QualityMetrics q = compute_quality(ref_vals, got_vals);
    expect(q.cosine > 0.999999 && q.rel_l2 < 1e-4,
           "W4A4 GPU vs host oracle L=" + std::to_string(L) + " I=" + std::to_string(I) +
               " R=" + std::to_string(R) + " bf16=" + std::to_string(compact_bf16) +
               " ntw=" + std::to_string(ntw) + " cos=" + std::to_string(q.cosine) +
               " rel_l2=" + std::to_string(q.rel_l2) + " max_abs=" + std::to_string(q.max_abs));
    std::printf("oracle parity (L=%u I=%u R=%u bf16=%d ntw=%d %s): cos=%.8f rel_l2=%.2e max_abs=%.2e PASS\n",
                L, I, R, compact_bf16 ? 1 : 0, ntw ? 1 : 0, rule_name(rule), q.cosine, q.rel_l2, q.max_abs);
}

// Test 4: Quality vs int4_g128 FP32 BASE reference and int4_g128 A8 iu8 reference on HY4 geometry.
void test_quality_vs_fp32_and_a8(bool gaussian, std::mt19937& rng, hipStream_t s) {
    constexpr unsigned L = 1536U, I = 1536U, E = 64U, K = 16U, R = 64U;
    const float swiglu_limit = 10.0F;
    const auto gate_h = make_g128_matrix(std::size_t{E} * I, L, rng, gaussian, true);
    const auto up_h = make_g128_matrix(std::size_t{E} * I, L, rng, gaussian, true);
    const auto down_h = make_g128_matrix(std::size_t{E} * L, I, rng, gaussian, true);

    Buffer d_gate(gate_h.size()), d_up(up_h.size()), d_down(down_h.size());
    d_gate.upload(gate_h.data(), gate_h.size());
    d_up.upload(up_h.data(), up_h.size());
    d_down.upload(down_h.data(), down_h.size());

    std::normal_distribution<float> nd(0.0F, 0.75F);
    std::vector<float> x_f32(std::size_t{R} * L);
    for (float& v : x_f32) v = nd(rng);
    const auto x_bf16 = to_bf16(x_f32);

    std::vector<std::uint32_t> ids(std::size_t{R} * K);
    std::vector<float> rw(std::size_t{R} * K, 1.0F / static_cast<float>(K));
    for (unsigned r = 0; r < R; ++r) {
        std::vector<std::uint32_t> perm(E);
        std::iota(perm.begin(), perm.end(), 0U);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (unsigned k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = perm[k];
    }

    Buffer d_in(x_bf16.size() * 2ULL), d_ids(ids.size() * 4ULL), d_rw(rw.size() * 4ULL);
    d_in.upload(x_bf16.data(), d_in.bytes);
    d_ids.upload(ids.data(), d_ids.bytes);
    d_rw.upload(rw.data(), d_rw.bytes);

    // 1. Slow FP32 BASE reference
    Buffer d_act(std::uint64_t{R} * K * I * 4ULL), d_raw_fp32(std::uint64_t{R} * K * L * 4ULL),
        d_comb_fp32(std::uint64_t{R} * L * 4ULL), d_ref_status(4);
    a8::Int4G128Fp32RefBindings ref_b{};
    ref_b.input = d_in.p;
    ref_b.gate = static_cast<const std::uint8_t*>(d_gate.p);
    ref_b.up = static_cast<const std::uint8_t*>(d_up.p);
    ref_b.down = static_cast<const std::uint8_t*>(d_down.p);
    ref_b.routes = static_cast<const std::uint32_t*>(d_ids.p);
    ref_b.route_weights = static_cast<const float*>(d_rw.p);
    ref_b.act_scratch = static_cast<float*>(d_act.p);
    ref_b.rawdots = static_cast<float*>(d_raw_fp32.p);
    ref_b.combined = static_cast<float*>(d_comb_fp32.p);
    ref_b.status = static_cast<std::uint32_t*>(d_ref_status.p);
    a8::enqueue_int4_g128_fp32_reference({L, I, E, K, R}, a8::InputKind::bf16, swiglu_limit, ref_b, s);
    hip_ok(hipStreamSynchronize(s), "fp32 ref sync");
    const auto fp32_raw = d_raw_fp32.host_floats();
    const auto fp32_comb = d_comb_fp32.host_floats();

    // 2. Incumbent A8 iu8 WmmaRowsStage64<24> reference
    kr::reserve_prefill_pools(std::max(R, (R * K + 9U) / 10U));
    const auto csr_lay = strix::q51_known_rows::scratch_layout(R, E, K, true);
    Buffer p_codes(std::size_t{R} * L), p_deltas(std::size_t{R} * (L / 32U) * 4ULL),
        p_sums(std::size_t{R} * (L / 32U) * 4ULL), p_status(std::size_t{R} * 4ULL),
        p_out(std::size_t{R} * K * 2ULL * I * 4ULL),
        p_clear(std::size_t{R} * L * 4ULL), p_dcodes(std::size_t{R} * K * I),
        p_ddeltas(std::size_t{R} * K * (I / 32U) * 4ULL), p_dsums(std::size_t{R} * K * (I / 32U) * 4ULL),
        p_raw_a8(std::size_t{R} * K * L * 4ULL), p_csr(csr_lay.bytes);
    kr::PrefillRows v{};
    v.input = {d_in.p, L * 2ULL};
    v.routes = {static_cast<const unsigned*>(d_ids.p), K * 4ULL};
    v.route_weights = {static_cast<const float*>(d_rw.p), K * 4ULL};
    v.codes = {static_cast<signed char*>(p_codes.p), L};
    v.deltas = {static_cast<float*>(p_deltas.p), (L / 32U) * 4ULL};
    v.sums = {static_cast<int*>(p_sums.p), (L / 32U) * 4ULL};
    v.status = {static_cast<unsigned*>(p_status.p), 4ULL};
    v.output = {static_cast<float*>(p_out.p), K * 2ULL * I * 4ULL};
    v.clear = {static_cast<float*>(p_clear.p), L * 4ULL};
    v.down_codes = {static_cast<signed char*>(p_dcodes.p), K * I};
    v.down_deltas = {static_cast<float*>(p_ddeltas.p), K * (I / 32U) * 4ULL};
    v.down_sums = {static_cast<int*>(p_dsums.p), K * (I / 32U) * 4ULL};
    v.route_bf16 = false;
    v.rawdots = {static_cast<float*>(p_raw_a8.p), K * L * 4ULL};
    auto* csr_base = static_cast<std::uint8_t*>(p_csr.p);
    auto csr_ptr = [&](std::uint64_t off) { return reinterpret_cast<unsigned*>(csr_base + off); };
    v.csr = {csr_ptr(csr_lay.header), csr_ptr(csr_lay.offsets), csr_ptr(csr_lay.touched),
             csr_ptr(csr_lay.rows), csr_ptr(csr_lay.slots), csr_ptr(csr_lay.batch_experts),
             csr_ptr(csr_lay.batch_begins)};
    a8::Request rq{};
    rq.enabled = true;
    rq.gate_operand = a8::WeightOperand::int4_g128;
    rq.up_operand = a8::WeightOperand::int4_g128;
    rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
    rq.input = a8::InputKind::bf16;
    rq.shape = {L, I, E, K, R};
    rq.swiglu_limit = swiglu_limit;
    kr::enqueue_prefill(rq, v, R, 0U, static_cast<const unsigned char*>(d_gate.p),
                        static_cast<const unsigned char*>(d_up.p), a8::WeightOperand::int4_g128,
                        static_cast<const unsigned char*>(d_down.p), s, a8::int4_g128_a8_prefill_form);
    hip_ok(hipStreamSynchronize(s), "a8 ref sync");
    const auto a8_raw = p_raw_a8.host_floats();

    auto combine_slots = [&](const std::vector<float>& raw) {
        std::vector<float> out(std::size_t{R} * L, 0.0F);
        for (unsigned r = 0; r < R; ++r) {
            for (unsigned k = 0; k < K; ++k) {
                const float w = rw[std::size_t{r} * K + k];
                for (unsigned c = 0; c < L; ++c) {
                    out[std::size_t{r} * L + c] += w * raw[(std::size_t{r} * K + k) * L + c];
                }
            }
        }
        return out;
    };

    const QualityMetrics q_a8 = compute_quality(fp32_comb, combine_slots(a8_raw));
    std::printf("QUALITY [%s] A8 iu8 vs FP32 BASE (L=%u I=%u E=%u K=%u R=%u): cos=%.6f rel_l2=%.4f max_abs=%.4f\n",
                gaussian ? "gaussian" : "uniform", L, I, E, K, R, q_a8.cosine, q_a8.rel_l2, q_a8.max_abs);

    // 3. W4A4 IU4 across amax / mse_clip / mse_s16
    const std::size_t gu_c = std::size_t{E} * w4::matrix_code_bytes(I, L);
    const std::size_t gu_s = std::size_t{E} * w4::matrix_step_count(I, L);
    const std::size_t dn_c = std::size_t{E} * w4::matrix_code_bytes(L, I);
    const std::size_t dn_s = std::size_t{E} * w4::matrix_step_count(L, I);
    Buffer d_gc(gu_c), d_gs(gu_s * 4ULL), d_uc(gu_c), d_us(gu_s * 4ULL), d_dc(dn_c), d_ds(dn_s * 4ULL);
    const auto ws_lay = w4::compute_workspace_layout(R, R * K, L, I);
    Buffer d_ws(ws_lay.total_bytes), d_raw_w4(std::size_t{R} * K * L * 4ULL);
    unsigned csr_summary[4] = {};
    hip_ok(hipMemcpy(csr_summary, v.csr.summary, sizeof(csr_summary), hipMemcpyDeviceToHost), "read quality csr summary");
    const unsigned max_batches = csr_summary[2];

    for (rot::WeightRule rule : {rot::WeightRule::amax, rot::WeightRule::mse_clip, rot::WeightRule::mse_s16}) {
        hip_ok(w4::enqueue_convert_int4_g128_to_w4a4(
            static_cast<const std::uint8_t*>(d_gate.p), E, I, L, rule,
            static_cast<std::uint8_t*>(d_gc.p), static_cast<float*>(d_gs.p), s), "conv g");
        hip_ok(w4::enqueue_convert_int4_g128_to_w4a4(
            static_cast<const std::uint8_t*>(d_up.p), E, I, L, rule,
            static_cast<std::uint8_t*>(d_uc.p), static_cast<float*>(d_us.p), s), "conv u");
        hip_ok(w4::enqueue_convert_int4_g128_to_w4a4(
            static_cast<const std::uint8_t*>(d_down.p), E, L, I, rule,
            static_cast<std::uint8_t*>(d_dc.p), static_cast<float*>(d_ds.p), s), "conv d");

        w4::W4A4ExpertBank bank{
            {static_cast<const std::uint8_t*>(d_gc.p), static_cast<const float*>(d_gs.p)},
            {static_cast<const std::uint8_t*>(d_uc.p), static_cast<const float*>(d_us.p)},
            {static_cast<const std::uint8_t*>(d_dc.p), static_cast<const float*>(d_ds.p)},
            E, L, I};
        w4::PrefillLaunchArgs args{};
        args.bank = &bank;
        args.input = d_in.p;
        args.input_row_stride_bytes = std::size_t{L} * 2U;
        args.input_bf16 = true;
        args.csr = {v.csr.summary, v.csr.rows, v.csr.slots, v.csr.experts, v.csr.begins};
        args.rows = R;
        args.assignments = R * K;
        args.max_batches = max_batches;
        args.swiglu_limit = swiglu_limit;
        args.workspace = static_cast<std::uint8_t*>(d_ws.p);
        args.workspace_bytes = ws_lay.total_bytes;
        args.rawdots = d_raw_w4.p;
        args.rawdots_row_stride_bytes = std::size_t{K} * L * 4U;
        args.compact_bf16 = false;
        hip_ok(w4::enqueue_prefill_w4a4_stage64(args, s), "w4a4 quality run");
        hip_ok(hipStreamSynchronize(s), "w4a4 quality sync");

        const auto w4_raw = d_raw_w4.host_floats();
        const auto w4_comb = combine_slots(w4_raw);
        const QualityMetrics q_fp32_raw = compute_quality(fp32_raw, w4_raw);
        const QualityMetrics q_fp32_comb = compute_quality(fp32_comb, w4_comb);
        const QualityMetrics q_a8_raw = compute_quality(a8_raw, w4_raw);
        std::printf("QUALITY [%s] W4A4 %-8s vs FP32 BASE: raw_cos=%.6f comb_cos=%.6f rel_l2=%.4f max_abs=%.4f | vs A8 raw_cos=%.6f\n",
                    gaussian ? "gaussian" : "uniform", rule_name(rule),
                    q_fp32_raw.cosine, q_fp32_comb.cosine, q_fp32_comb.rel_l2, q_fp32_comb.max_abs, q_a8_raw.cosine);
        expect(q_fp32_comb.cosine > 0.96, std::string("W4A4 cosine > 0.96 (") + rule_name(rule) + ")");
    }
}

void print_kernel_attrs() {
    auto show = [](const char* name, const void* fn) {
        hipFuncAttributes attr{};
        if (hipFuncGetAttributes(&attr, fn) == hipSuccess) {
            std::printf("ATTR %-38s: regs=%3d shared=%5zu B local=%zu B maxThreads=%d\n",
                        name, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, attr.maxThreadsPerBlock);
        }
    };
    show("convert_int4_g128_to_w4a4<-8>", reinterpret_cast<const void*>(w4::detail::convert_int4_g128_to_w4a4_kernel<-8>));
    show("quantise_input_fwht128<BF16>", reinterpret_cast<const void*>(w4::detail::quantise_input_fwht128_kernel<true>));
    show("project_prefill_w4a4_stage64<16,0,8>", reinterpret_cast<const void*>(w4::detail::project_prefill_w4a4_stage64<16U, false, w4::kPhaseBlocks>));
    show("project_prefill_w4a4_stage64<16,1,8>", reinterpret_cast<const void*>(w4::detail::project_prefill_w4a4_stage64<16U, true, w4::kPhaseBlocks>));
    show("project_prefill_w4a4_stage64<16,0,12>", reinterpret_cast<const void*>(w4::detail::project_prefill_w4a4_stage64<16U, false, w4::kPhaseBlocksFull>));
    show("project_prefill_w4a4_stage64<16,1,12>", reinterpret_cast<const void*>(w4::detail::project_prefill_w4a4_stage64<16U, true, w4::kPhaseBlocksFull>));
    show("project_prefill_w4a4_stage64<16,0,6>", reinterpret_cast<const void*>(w4::detail::project_prefill_w4a4_stage64<16U, false, w4::kPhaseBlocksCompact>));
    show("project_prefill_w4a4_stage64<16,1,6>", reinterpret_cast<const void*>(w4::detail::project_prefill_w4a4_stage64<16U, true, w4::kPhaseBlocksCompact>));
    show("down_prefill_w4a4_stage64<16,bf16,0,8>", reinterpret_cast<const void*>(w4::detail::down_prefill_w4a4_stage64<16U, true, false, w4::kPhaseBlocks>));
    show("down_prefill_w4a4_stage64<16,bf16,1,8>", reinterpret_cast<const void*>(w4::detail::down_prefill_w4a4_stage64<16U, true, true, w4::kPhaseBlocks>));
    show("down_prefill_w4a4_stage64<16,bf16,0,12>", reinterpret_cast<const void*>(w4::detail::down_prefill_w4a4_stage64<16U, true, false, w4::kPhaseBlocksFull>));
    show("down_prefill_w4a4_stage64<16,bf16,1,12>", reinterpret_cast<const void*>(w4::detail::down_prefill_w4a4_stage64<16U, true, true, w4::kPhaseBlocksFull>));
    show("down_prefill_w4a4_stage64<16,bf16,0,6>", reinterpret_cast<const void*>(w4::detail::down_prefill_w4a4_stage64<16U, true, false, w4::kPhaseBlocksCompact>));
    show("down_prefill_w4a4_stage64<16,bf16,1,6>", reinterpret_cast<const void*>(w4::detail::down_prefill_w4a4_stage64<16U, true, true, w4::kPhaseBlocksCompact>));
}

// Test 5 (--bench): Direct A/B HY4-1L (L=1536, I=1536, E=512, K=16, R=2048) vs WmmaRowsStage64<24>.
void run_bench(std::mt19937& rng, hipStream_t s) {
    print_kernel_attrs();

    constexpr unsigned L = 1536U, I = 1536U, E_tile = 128U, E = 512U, K = 16U, R = 2048U;
    const float swiglu_limit = 10.0F;

    hipEvent_t t0{}, t1{};
    hip_ok(hipEventCreate(&t0), "ev0");
    hip_ok(hipEventCreate(&t1), "ev1");
    auto time_ms = [&](int warmup, int iters, auto&& fn) {
        for (int i = 0; i < warmup; ++i) fn();
        hip_ok(hipStreamSynchronize(s), "warmup sync");
        hip_ok(hipEventRecord(t0, s), "ev0 rec");
        for (int i = 0; i < iters; ++i) fn();
        hip_ok(hipEventRecord(t1, s), "ev1 rec");
        hip_ok(hipEventSynchronize(t1), "ev1 sync");
        float ms = 0.0F;
        hip_ok(hipEventElapsedTime(&ms, t0, t1), "elapsed");
        return ms / static_cast<float>(iters);
    };

    // Build E=512 native int4_g128 bank by tiling E=128 4x (matches hip_moe_int4_g128_tests.hip --bench).
    const auto g_tile = make_g128_matrix(std::size_t{E_tile} * I, L, rng, true, true);
    const auto u_tile = make_g128_matrix(std::size_t{E_tile} * I, L, rng, true, true);
    const auto d_tile = make_g128_matrix(std::size_t{E_tile} * L, I, rng, true, true);
    Buffer d_gt(g_tile.size()), d_ut(u_tile.size()), d_dt(d_tile.size());
    d_gt.upload(g_tile.data(), g_tile.size());
    d_ut.upload(u_tile.data(), u_tile.size());
    d_dt.upload(d_tile.data(), d_tile.size());

    const std::size_t mat_bytes = std::size_t{E} * I * g128::row_block_bytes(L);
    Buffer g5(mat_bytes), u5(mat_bytes), d5(mat_bytes);
    for (unsigned rep = 0; rep < 4U; ++rep) {
        const std::size_t off = std::size_t{rep} * g_tile.size();
        hip_ok(hipMemcpyAsync(static_cast<std::uint8_t*>(g5.p) + off, d_gt.p, g_tile.size(), hipMemcpyDeviceToDevice, s), "tile g");
        hip_ok(hipMemcpyAsync(static_cast<std::uint8_t*>(u5.p) + off, d_ut.p, u_tile.size(), hipMemcpyDeviceToDevice, s), "tile u");
        hip_ok(hipMemcpyAsync(static_cast<std::uint8_t*>(d5.p) + off, d_dt.p, d_tile.size(), hipMemcpyDeviceToDevice, s), "tile d");
    }

    // Inputs & realistic uniform-random top-16 routes (lambda = 64 tok/expert).
    std::vector<std::uint16_t> x_h(std::size_t{R} * L);
    std::normal_distribution<float> nd(0.0F, 0.75F);
    for (auto& v : x_h) v = bf16_rne_bits(nd(rng));
    std::vector<std::uint32_t> ids(std::size_t{R} * K);
    std::vector<float> rw(std::size_t{R} * K, 1.0F / static_cast<float>(K));
    for (unsigned r = 0; r < R; ++r) {
        std::vector<std::uint32_t> perm(E);
        std::iota(perm.begin(), perm.end(), 0U);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (unsigned k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = perm[k];
    }

    // 1. Baseline: incumbent WmmaRowsStage64<24> (int4_g128 A8 iu8)
    kr::reserve_prefill_pools(std::max(R, (R * K + 9U) / 10U));
    const auto csr_lay = strix::q51_known_rows::scratch_layout(R, E, K, true);
    const std::size_t compact_row_bytes = strix::moe_route_row_bytes(L, K, true);
    Buffer p_in(x_h.size() * 2ULL), p_ids(ids.size() * 4ULL), p_rw(rw.size() * 4ULL),
        p_codes(std::size_t{R} * L), p_deltas(std::size_t{R} * (L / 32U) * 4ULL),
        p_sums(std::size_t{R} * (L / 32U) * 4ULL), p_status(std::size_t{R} * 4ULL),
        p_clear(std::size_t{R} * L * 4ULL),
        p_dcodes(std::size_t{R} * K * I), p_ddeltas(std::size_t{R} * K * (I / 32U) * 4ULL),
        p_dsums(std::size_t{R} * K * (I / 32U) * 4ULL),
        p_compact_a8(std::size_t{R} * compact_row_bytes), p_csr(csr_lay.bytes);
    p_in.upload(x_h.data(), p_in.bytes);
    p_ids.upload(ids.data(), p_ids.bytes);
    p_rw.upload(rw.data(), p_rw.bytes);

    kr::PrefillRows v{};
    v.input = {p_in.p, L * 2ULL};
    v.routes = {static_cast<const unsigned*>(p_ids.p), K * 4ULL};
    v.route_weights = {static_cast<const float*>(p_rw.p), K * 4ULL};
    v.codes = {static_cast<signed char*>(p_codes.p), L};
    v.deltas = {static_cast<float*>(p_deltas.p), (L / 32U) * 4ULL};
    v.sums = {static_cast<int*>(p_sums.p), (L / 32U) * 4ULL};
    v.status = {static_cast<unsigned*>(p_status.p), 4ULL};
    v.output = {nullptr, 0U};
    v.clear = {static_cast<float*>(p_clear.p), L * 4ULL};
    v.down_codes = {static_cast<signed char*>(p_dcodes.p), K * I};
    v.down_deltas = {static_cast<float*>(p_ddeltas.p), K * (I / 32U) * 4ULL};
    v.down_sums = {static_cast<int*>(p_dsums.p), K * (I / 32U) * 4ULL};
    v.route_bf16 = true;
    v.rawdots = {static_cast<float*>(p_compact_a8.p), compact_row_bytes};
    auto* csr_base = static_cast<std::uint8_t*>(p_csr.p);
    auto csr_ptr = [&](std::uint64_t off) { return reinterpret_cast<unsigned*>(csr_base + off); };
    v.csr = {csr_ptr(csr_lay.header), csr_ptr(csr_lay.offsets), csr_ptr(csr_lay.touched),
             csr_ptr(csr_lay.rows), csr_ptr(csr_lay.slots), csr_ptr(csr_lay.batch_experts),
             csr_ptr(csr_lay.batch_begins)};

    a8::Request rq{};
    rq.enabled = true;
    rq.gate_operand = a8::WeightOperand::int4_g128;
    rq.up_operand = a8::WeightOperand::int4_g128;
    rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
    rq.input = a8::InputKind::bf16;
    rq.shape = {L, I, E, K, R};
    rq.swiglu_limit = swiglu_limit;

    const float ms_a8 = time_ms(2, 6, [&] {
        kr::enqueue_prefill(rq, v, R, 0U, static_cast<const unsigned char*>(g5.p),
                            static_cast<const unsigned char*>(u5.p), a8::WeightOperand::int4_g128,
                            static_cast<const unsigned char*>(d5.p), s, a8::int4_g128_a8_prefill_form);
    });
    std::printf("BENCH BASELINE WmmaRowsStage64<24> (iu8) HY4-1L (L=%u I=%u E=%u K=%u R=%u): %.3f ms/L (41L=%.1f ms)\n",
                L, I, E, K, R, ms_a8, 41.0 * ms_a8);

    // Inspect CSR batch count populated by baseline.
    unsigned csr_summary[4] = {};
    hip_ok(hipMemcpy(csr_summary, v.csr.summary, sizeof(csr_summary), hipMemcpyDeviceToHost), "read csr summary");
    const unsigned live_batches = csr_summary[2];
    const unsigned max_batches = std::min(R * K, E + (R * K + w4::kBatchCap - 1U) / w4::kBatchCap);
    std::printf("INFO  CSR batches: live=%u max_bound=%u (assignments=%u, lambda=%.1f)\n",
                live_batches, max_batches, R * K, static_cast<double>(R * K) / E);

    // 2. Convert weights int4_g128 -> fwht128 iu4 (measure one-time conversion for mse_s16 & amax)
    const std::size_t code_bytes = std::size_t{E} * w4::matrix_code_bytes(I, L);
    const std::size_t step_bytes = std::size_t{E} * w4::matrix_step_bytes(I, L);
    Buffer d_gc(code_bytes), d_gs(step_bytes), d_uc(code_bytes), d_us(step_bytes), d_dc(code_bytes), d_ds(step_bytes);

    for (rot::WeightRule rule : {rot::WeightRule::amax, rot::WeightRule::mse_s16}) {
        const float ms_conv = time_ms(1, 3, [&] {
            hip_ok(w4::enqueue_convert_int4_g128_to_w4a4(
                static_cast<const std::uint8_t*>(g5.p), E, I, L, rule,
                static_cast<std::uint8_t*>(d_gc.p), static_cast<float*>(d_gs.p), s), "conv g5");
            hip_ok(w4::enqueue_convert_int4_g128_to_w4a4(
                static_cast<const std::uint8_t*>(u5.p), E, I, L, rule,
                static_cast<std::uint8_t*>(d_uc.p), static_cast<float*>(d_us.p), s), "conv u5");
            hip_ok(w4::enqueue_convert_int4_g128_to_w4a4(
                static_cast<const std::uint8_t*>(d5.p), E, L, I, rule,
                static_cast<std::uint8_t*>(d_dc.p), static_cast<float*>(d_ds.p), s), "conv d5");
        });
        std::printf("BENCH Convert 1L int4_g128->fwht128 iu4 (%s, 1.925 GB): %.3f ms\n", rule_name(rule), ms_conv);
    }

    // 3. Benchmark 1-phase 64-row W4A4 IU4 (both NtW=0 and NtW=1, plus per-stage breakdown)
    const auto ws_lay = w4::compute_workspace_layout(R, R * K, L, I);
    Buffer d_ws(ws_lay.total_bytes), p_compact_w4(std::size_t{R} * compact_row_bytes);
    std::printf("INFO  W4A4 workspace: %.2f MiB (tok=%.2f MiB, inner=%.2f MiB)\n",
                ws_lay.total_bytes / (1024.0 * 1024.0),
                ws_lay.inner_codes / (1024.0 * 1024.0),
                (ws_lay.total_bytes - ws_lay.inner_codes) / (1024.0 * 1024.0));

    w4::W4A4ExpertBank bank{
        {static_cast<const std::uint8_t*>(d_gc.p), static_cast<const float*>(d_gs.p)},
        {static_cast<const std::uint8_t*>(d_uc.p), static_cast<const float*>(d_us.p)},
        {static_cast<const std::uint8_t*>(d_dc.p), static_cast<const float*>(d_ds.p)},
        E, L, I};
    const w4::CsrView csr_view{v.csr.summary, v.csr.rows, v.csr.slots, v.csr.experts, v.csr.begins};

    for (unsigned pb : {w4::kPhaseBlocks, w4::kPhaseBlocksFull, w4::kPhaseBlocksCompact}) {
        for (bool ntw : {false, true}) {
            w4::PrefillLaunchArgs args{};
            args.bank = &bank;
            args.input = p_in.p;
            args.input_row_stride_bytes = std::size_t{L} * 2U;
            args.input_bf16 = true;
            args.csr = csr_view;
            args.rows = R;
            args.assignments = R * K;
            args.max_batches = max_batches;
            args.swiglu_limit = swiglu_limit;
            args.workspace = static_cast<std::uint8_t*>(d_ws.p);
            args.workspace_bytes = ws_lay.total_bytes;
            args.rawdots = p_compact_w4.p;
            args.rawdots_row_stride_bytes = compact_row_bytes;
            args.compact_bf16 = true;
            args.nontemporal_weights = ntw;
            args.phase_blocks = pb;

            const float ms_w4 = time_ms(2, 6, [&] {
                hip_ok(w4::enqueue_prefill_w4a4_stage64(args, s), "bench w4a4");
            });
            const float delta_41l = 41.0F * (ms_w4 - ms_a8);
            std::printf("BENCH W4A4 IU4 stage64 (PB=%2u NtW=%d) HY4-1L: %.3f ms/L (41L=%.1f ms, delta=%.1f ms, speedup=%.2fx)\n",
                        pb, ntw ? 1 : 0, ms_w4, 41.0 * ms_w4, delta_41l, ms_a8 / ms_w4);

            // Per-stage breakdown
            const w4::ActImage tok_act{
                args.workspace + ws_lay.token_codes,
                reinterpret_cast<std::uint32_t*>(args.workspace + ws_lay.token_u),
                reinterpret_cast<float*>(args.workspace + ws_lay.token_base),
            };
            const w4::ActImage inner_act{
                args.workspace + ws_lay.inner_codes,
                reinterpret_cast<std::uint32_t*>(args.workspace + ws_lay.inner_u),
                reinterpret_cast<float*>(args.workspace + ws_lay.inner_base),
            };
            const float ms_q = time_ms(2, 10, [&] {
                hip_ok(w4::enqueue_quantise_input<true>(p_in.p, std::size_t{L} * 2U, R, L, tok_act, nullptr, s), "q");
            });
            const dim3 proj_grid(I / 128U, max_batches);
            const dim3 down_grid((L + 255U) / 256U, max_batches);
            const float ms_proj = time_ms(2, 6, [&] {
                if (pb == w4::kPhaseBlocksFull) {
                    if (ntw) {
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::project_prefill_w4a4_stage64<16U, true, w4::kPhaseBlocksFull>),
                                             proj_grid, dim3(512U), 0, s,
                                             bank.gate, bank.up, tok_act, inner_act, csr_view, L, I, swiglu_limit, nullptr);
                    } else {
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::project_prefill_w4a4_stage64<16U, false, w4::kPhaseBlocksFull>),
                                             proj_grid, dim3(512U), 0, s,
                                             bank.gate, bank.up, tok_act, inner_act, csr_view, L, I, swiglu_limit, nullptr);
                    }
                } else if (pb == w4::kPhaseBlocksCompact) {
                    if (ntw) {
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::project_prefill_w4a4_stage64<16U, true, w4::kPhaseBlocksCompact>),
                                             proj_grid, dim3(512U), 0, s,
                                             bank.gate, bank.up, tok_act, inner_act, csr_view, L, I, swiglu_limit, nullptr);
                    } else {
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::project_prefill_w4a4_stage64<16U, false, w4::kPhaseBlocksCompact>),
                                             proj_grid, dim3(512U), 0, s,
                                             bank.gate, bank.up, tok_act, inner_act, csr_view, L, I, swiglu_limit, nullptr);
                    }
                } else if (ntw) {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::project_prefill_w4a4_stage64<16U, true, w4::kPhaseBlocks>),
                                         proj_grid, dim3(512U), 0, s,
                                         bank.gate, bank.up, tok_act, inner_act, csr_view, L, I, swiglu_limit, nullptr);
                } else {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::project_prefill_w4a4_stage64<16U, false, w4::kPhaseBlocks>),
                                         proj_grid, dim3(512U), 0, s,
                                         bank.gate, bank.up, tok_act, inner_act, csr_view, L, I, swiglu_limit, nullptr);
                }
            });
            const float ms_down = time_ms(2, 6, [&] {
                if (pb == w4::kPhaseBlocksFull) {
                    if (ntw) {
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::down_prefill_w4a4_stage64<16U, true, true, w4::kPhaseBlocksFull>),
                                             down_grid, dim3(512U), 0, s,
                                             bank.down, inner_act, csr_view, p_compact_w4.p, compact_row_bytes, L, I);
                    } else {
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::down_prefill_w4a4_stage64<16U, true, false, w4::kPhaseBlocksFull>),
                                             down_grid, dim3(512U), 0, s,
                                             bank.down, inner_act, csr_view, p_compact_w4.p, compact_row_bytes, L, I);
                    }
                } else if (pb == w4::kPhaseBlocksCompact) {
                    if (ntw) {
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::down_prefill_w4a4_stage64<16U, true, true, w4::kPhaseBlocksCompact>),
                                             down_grid, dim3(512U), 0, s,
                                             bank.down, inner_act, csr_view, p_compact_w4.p, compact_row_bytes, L, I);
                    } else {
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::down_prefill_w4a4_stage64<16U, true, false, w4::kPhaseBlocksCompact>),
                                             down_grid, dim3(512U), 0, s,
                                             bank.down, inner_act, csr_view, p_compact_w4.p, compact_row_bytes, L, I);
                    }
                } else if (ntw) {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::down_prefill_w4a4_stage64<16U, true, true, w4::kPhaseBlocks>),
                                         down_grid, dim3(512U), 0, s,
                                         bank.down, inner_act, csr_view, p_compact_w4.p, compact_row_bytes, L, I);
                } else {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (w4::detail::down_prefill_w4a4_stage64<16U, true, false, w4::kPhaseBlocks>),
                                         down_grid, dim3(512U), 0, s,
                                         bank.down, inner_act, csr_view, p_compact_w4.p, compact_row_bytes, L, I);
                }
            });
            std::printf("  Breakdown (PB=%2u NtW=%d): quantise=%.3f ms | project(gate+up+SwiGLU+fwht+q)=%.3f ms | down=%.3f ms | sum=%.3f ms\n",
                        pb, ntw ? 1 : 0, ms_q, ms_proj, ms_down, ms_q + ms_proj + ms_down);
        }
    }

    // 4. Full HY4-1L (R=2048) cosine / max-abs quality of W4A4 (mse_s16) vs A8 iu8 baseline
    const auto a8_u16 = p_compact_a8.host_u16();
    const auto w4_u16 = p_compact_w4.host_u16();
    const auto a8_f = from_bf16(a8_u16);
    const auto w4_f = from_bf16(w4_u16);
    const QualityMetrics q_raw = compute_quality(a8_f, w4_f);
    std::vector<float> a8_comb(std::size_t{R} * L, 0.0F), w4_comb(std::size_t{R} * L, 0.0F);
    for (unsigned r = 0; r < R; ++r) {
        for (unsigned k = 0; k < K; ++k) {
            const float w = rw[std::size_t{r} * K + k];
            const std::size_t base = (std::size_t{r} * K + k) * L;
            for (unsigned c = 0; c < L; ++c) {
                a8_comb[std::size_t{r} * L + c] += w * a8_f[base + c];
                w4_comb[std::size_t{r} * L + c] += w * w4_f[base + c];
            }
        }
    }
    const QualityMetrics q_comb = compute_quality(a8_comb, w4_comb);
    std::printf("QUALITY HY4-1L (R=%u E=%u K=%u mse_s16) vs A8 iu8: raw_cos=%.6f comb_cos=%.6f rel_l2=%.4f max_abs=%.4f\n",
                R, E, K, q_raw.cosine, q_comb.cosine, q_comb.rel_l2, q_comb.max_abs);
    expect(q_comb.cosine > 0.96, "HY4-1L W4A4 vs A8 combined cosine > 0.96");

    hip_ok(hipEventDestroy(t0), "ev0 destroy");
    hip_ok(hipEventDestroy(t1), "ev1 destroy");
}

// Test 6: Direct W4A8 decode & multi-row union parity (0-ULP vs host oracle, 0-ULP union==row, quality vs FP32 ref,
// invalid-route fail-closed).
void test_w4a8_decode_and_union(unsigned L, unsigned I, unsigned E, unsigned K, unsigned R,
                                rot::WeightRule rule, std::mt19937& rng, hipStream_t s) {
    const auto g_src = make_g128_matrix(std::size_t{E} * I, L, rng, true, true);
    const auto u_src = make_g128_matrix(std::size_t{E} * I, L, rng, true, true);
    const auto d_src = make_g128_matrix(std::size_t{E} * L, I, rng, true, true);

    const std::size_t gu_cb = std::size_t{E} * w4::matrix_code_bytes(I, L);
    const std::size_t gu_sc = std::size_t{E} * w4::matrix_step_count(I, L);
    const std::size_t dn_cb = std::size_t{E} * w4::matrix_code_bytes(L, I);
    const std::size_t dn_sc = std::size_t{E} * w4::matrix_step_count(L, I);

    std::vector<std::uint8_t> h_gc(gu_cb), h_uc(gu_cb), h_dc(dn_cb);
    std::vector<float> h_gs(gu_sc), h_us(gu_sc), h_ds(dn_sc);
    w4::convert_int4_g128_matrix_host(g_src.data(), E, I, L, rule, h_gc.data(), h_gs.data());
    w4::convert_int4_g128_matrix_host(u_src.data(), E, I, L, rule, h_uc.data(), h_us.data());
    w4::convert_int4_g128_matrix_host(d_src.data(), E, L, I, rule, h_dc.data(), h_ds.data());

    Buffer d_gc(gu_cb), d_gs(gu_sc * 4ULL), d_uc(gu_cb), d_us(gu_sc * 4ULL), d_dc(dn_cb), d_ds(dn_sc * 4ULL);
    d_gc.upload(h_gc.data(), gu_cb); d_gs.upload(h_gs.data(), gu_sc * 4ULL);
    d_uc.upload(h_uc.data(), gu_cb); d_us.upload(h_us.data(), gu_sc * 4ULL);
    d_dc.upload(h_dc.data(), dn_cb); d_ds.upload(h_ds.data(), dn_sc * 4ULL);

    w4::W4A4ExpertBank bank{};
    bank.gate = {static_cast<const std::uint8_t*>(d_gc.p), static_cast<const float*>(d_gs.p)};
    bank.up = {static_cast<const std::uint8_t*>(d_uc.p), static_cast<const float*>(d_us.p)};
    bank.down = {static_cast<const std::uint8_t*>(d_dc.p), static_cast<const float*>(d_ds.p)};
    bank.experts = E; bank.hidden = L; bank.inter = I;

    std::normal_distribution<float> nd(0.0F, 0.7F);
    std::vector<float> h_in(std::size_t{R} * L);
    for (float& v : h_in) v = nd(rng);
    // Distinct expert routes per row with intentional cross-row sharing.
    std::vector<unsigned> h_ids(std::size_t{R} * K);
    std::vector<unsigned> perm(E);
    std::iota(perm.begin(), perm.end(), 0U);
    for (unsigned r = 0U; r < R; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (unsigned k = 0U; k < K; ++k) h_ids[std::size_t{r} * K + k] = perm[k];
    }

    const float swiglu_limit = 7.0F;
    const unsigned blocks_l = L / w4::kBlock, blocks_i = I / w4::kBlock;
    // Host exact W4A8 oracle
    std::vector<float> ref_raw(std::size_t{R} * K * L, 0.0F);
    for (unsigned r = 0U; r < R; ++r) {
        std::vector<std::int8_t> tc(L);
        std::vector<float> td(L / 32U);
        std::vector<std::int32_t> ts(L / 32U);
        for (unsigned b = 0U; b < blocks_l; ++b) {
            expect(w4::quantise_act_block_w4a8_host(
                       h_in.data() + std::size_t{r} * L + b * w4::kBlock,
                       tc.data() + b * w4::kBlock, td.data() + b * 4U, ts.data() + b * 4U),
                   "host w4a8 quant finite");
        }
        for (unsigned k = 0U; k < K; ++k) {
            const unsigned e = h_ids[std::size_t{r} * K + k];
            const std::uint8_t* gce = h_gc.data() + std::size_t{e} * w4::matrix_code_bytes(I, L);
            const float* gse = h_gs.data() + std::size_t{e} * w4::matrix_step_count(I, L);
            const std::uint8_t* uce = h_uc.data() + std::size_t{e} * w4::matrix_code_bytes(I, L);
            const float* use = h_us.data() + std::size_t{e} * w4::matrix_step_count(I, L);
            const std::uint8_t* dce = h_dc.data() + std::size_t{e} * w4::matrix_code_bytes(L, I);
            const float* dse = h_ds.data() + std::size_t{e} * w4::matrix_step_count(L, I);
            std::vector<float> hv(I);
            for (unsigned col = 0U; col < I; ++col) {
                const float gv = w4::dot_w4a8_ref(tc.data(), td.data(), ts.data(), gce, gse, L, col);
                const float uv = w4::dot_w4a8_ref(tc.data(), td.data(), ts.data(), uce, use, L, col);
                const auto cl = strix::moe::swiglu_clamp(gv, uv, swiglu_limit);
                hv[col] = (cl.gate / (1.0F + std::exp(-cl.gate))) * cl.up;
            }
            std::vector<std::int8_t> ic(I);
            std::vector<float> id(I / 32U);
            std::vector<std::int32_t> is(I / 32U);
            for (unsigned b = 0U; b < blocks_i; ++b) {
                expect(w4::quantise_act_block_w4a8_host(
                           hv.data() + b * w4::kBlock,
                           ic.data() + b * w4::kBlock, id.data() + b * 4U, is.data() + b * 4U),
                       "host w4a8 inner quant finite");
            }
            for (unsigned col = 0U; col < L; ++col) {
                ref_raw[(std::size_t{r} * K + k) * L + col] =
                    w4::dot_w4a8_ref(ic.data(), id.data(), is.data(), dce, dse, I, col);
            }
        }
    }

    Buffer d_in(h_in.size() * 4ULL), d_ids(h_ids.size() * 4ULL);
    d_in.upload(h_in.data(), d_in.bytes);
    d_ids.upload(h_ids.data(), d_ids.bytes);
    Buffer d_tc(std::size_t{R} * L), d_td(std::size_t{R} * (L / 32U) * 4ULL), d_ts(std::size_t{R} * (L / 32U) * 4ULL);
    Buffer d_pout(std::size_t{R} * K * 2U * I * 4ULL);
    Buffer d_ic(std::size_t{R} * K * I), d_id(std::size_t{R} * K * (I / 32U) * 4ULL), d_is(std::size_t{R} * K * (I / 32U) * 4ULL);
    Buffer d_raw_row(std::size_t{R} * K * L * 4ULL), d_raw_u0(std::size_t{R} * K * L * 4ULL), d_raw_u1(std::size_t{R} * K * L * 4ULL);
    Buffer d_st(8ULL);

    // 1) Row-by-row decode
    for (unsigned r = 0U; r < R; ++r) {
        hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st");
        w4::DecodeRowArgs ra{};
        ra.bank = &bank;
        ra.input = static_cast<const float*>(d_in.p) + std::size_t{r} * L;
        ra.routes = static_cast<const unsigned*>(d_ids.p) + std::size_t{r} * K;
        ra.top_k = K;
        ra.swiglu_limit = swiglu_limit;
        ra.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
        ra.pout = static_cast<float*>(d_pout.p);
        ra.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
        ra.rawdots = static_cast<float*>(d_raw_row.p) + std::size_t{r} * K * L;
        ra.gate_status = static_cast<unsigned*>(d_st.p);
        ra.down_status = static_cast<unsigned*>(d_st.p) + 1U;
        hip_ok(w4::enqueue_decode_w4a8_row(ra, s), "decode row");
    }
    hip_ok(hipStreamSynchronize(s), "decode row sync");
    const auto got_row = d_raw_row.host_floats();

    // Verify GPU row decode vs Host exact oracle (allow <= 1 ULP for expf in SwiGLU).
    const QualityMetrics q_oracle = compute_quality(ref_raw, got_row);
    expect(q_oracle.cosine > 0.999999 && q_oracle.rel_l2 < 1e-5,
           "W4A8 row decode matches host oracle (cos=" + std::to_string(q_oracle.cosine) +
           " rel_l2=" + std::to_string(q_oracle.rel_l2) + ")");

    // 2) Union decode (compact=true and compact=false when R <= 8): MUST be 0-ULP bitwise identical to row decode!
    const std::size_t plan_b = std::max<std::size_t>(
        strix::moe_core::expert_batch_decode::compact_tile_bytes(R, K, E),
        strix::moe::expert_union::plan_bytes);
    Buffer d_plan(plan_b);
    for (bool compact : {true, false}) {
        if (!compact && !strix::moe::expert_union::admits(R, K)) continue;
        Buffer& dst = compact ? d_raw_u1 : d_raw_u0;
        hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st union");
        w4::DecodeUnionArgs ua{};
        ua.bank = &bank;
        ua.input = static_cast<const float*>(d_in.p);
        ua.routes = static_cast<const unsigned*>(d_ids.p);
        ua.rows = R;
        ua.top_k = K;
        ua.swiglu_limit = swiglu_limit;
        ua.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
        ua.pout = static_cast<float*>(d_pout.p);
        ua.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
        ua.rawdots = static_cast<float*>(dst.p);
        ua.plan_buf = d_plan.p;
        ua.plan_bytes = plan_b;
        ua.compact_plan = compact;
        ua.gate_status = static_cast<unsigned*>(d_st.p);
        ua.down_status = static_cast<unsigned*>(d_st.p) + 1U;
        hip_ok(w4::enqueue_decode_w4a8_union(ua, s), "decode union");
        hip_ok(hipStreamSynchronize(s), "decode union sync");

        const auto got_u = dst.host_floats();
        bool bit_exact = (got_u.size() == got_row.size());
        for (std::size_t idx = 0; bit_exact && idx < got_row.size(); ++idx) {
            if (std::bit_cast<std::uint32_t>(got_u[idx]) != std::bit_cast<std::uint32_t>(got_row[idx])) {
                bit_exact = false;
            }
        }
        expect(bit_exact, std::string("W4A8 union (compact=") + (compact ? "1" : "0") +
                              ") 0-ULP bitwise == row decode (L=" + std::to_string(L) +
                              " I=" + std::to_string(I) + " R=" + std::to_string(R) + " K=" + std::to_string(K) + ")");
    }

    // 3) Invalid route fail-closed test (both row and union)
    {
        auto bad_ids = h_ids;
        bad_ids[0] = E;
        d_ids.upload(bad_ids.data(), d_ids.bytes);
        hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st bad");
        w4::DecodeRowArgs ra{};
        ra.bank = &bank; ra.input = static_cast<const float*>(d_in.p);
        ra.routes = static_cast<const unsigned*>(d_ids.p); ra.top_k = K; ra.swiglu_limit = swiglu_limit;
        ra.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
        ra.pout = static_cast<float*>(d_pout.p);
        ra.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
        ra.rawdots = static_cast<float*>(d_raw_u0.p);
        ra.gate_status = static_cast<unsigned*>(d_st.p); ra.down_status = static_cast<unsigned*>(d_st.p) + 1U;
        hip_ok(w4::enqueue_decode_w4a8_row(ra, s), "bad route row");
        hip_ok(hipStreamSynchronize(s), "bad route row sync");
        unsigned st_host[2] = {};
        hip_ok(hipMemcpy(st_host, d_st.p, 8U, hipMemcpyDeviceToHost), "read st bad");
        expect((st_host[0] & w4::kInvalidRouteFlag) != 0U, "W4A8 row decode flags invalid route");

        hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st bad union");
        w4::DecodeUnionArgs ua{};
        ua.bank = &bank; ua.input = static_cast<const float*>(d_in.p);
        ua.routes = static_cast<const unsigned*>(d_ids.p); ua.rows = R; ua.top_k = K; ua.swiglu_limit = swiglu_limit;
        ua.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
        ua.pout = static_cast<float*>(d_pout.p);
        ua.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
        ua.rawdots = static_cast<float*>(d_raw_u0.p);
        ua.plan_buf = d_plan.p; ua.plan_bytes = plan_b; ua.compact_plan = true;
        ua.gate_status = static_cast<unsigned*>(d_st.p); ua.down_status = static_cast<unsigned*>(d_st.p) + 1U;
        hip_ok(w4::enqueue_decode_w4a8_union(ua, s), "bad route union");
        hip_ok(hipStreamSynchronize(s), "bad route union sync");
        hip_ok(hipMemcpy(st_host, d_st.p, 8U, hipMemcpyDeviceToHost), "read st bad union");
        expect((st_host[0] & w4::kInvalidRouteFlag) != 0U, "W4A8 union decode flags invalid route");
        expect((st_host[1] & w4::kInvalidRouteFlag) != 0U, "W4A8 union decode propagates invalid route to down_status");
    }

    std::printf("W4A8 decode+union (L=%u I=%u E=%u K=%u R=%u rule=%s): oracle_cos=%.8f union==row=0ULP PASS\n",
                L, I, E, K, R, rule_name(rule), q_oracle.cosine);
}

// Test 7: Carbon b2b1babb P3-2 grid.z / grid.y <= 65535U guards and explicit kNonFiniteFlag / down_status propagation.
void test_w4a8_grid_guards_and_status_propagation(std::mt19937& rng, hipStream_t s) {
    constexpr unsigned L = 256U, I = 256U, E = 16U, K = 4U, R = 4U;
    const auto g_src = make_g128_matrix(std::size_t{E} * I, L, rng, true, true);
    const auto u_src = make_g128_matrix(std::size_t{E} * I, L, rng, true, true);
    const auto d_src = make_g128_matrix(std::size_t{E} * L, I, rng, true, true);

    const std::size_t gu_cb = std::size_t{E} * w4::matrix_code_bytes(I, L);
    const std::size_t gu_sc = std::size_t{E} * w4::matrix_step_count(I, L);
    const std::size_t dn_cb = std::size_t{E} * w4::matrix_code_bytes(L, I);
    const std::size_t dn_sc = std::size_t{E} * w4::matrix_step_count(L, I);

    std::vector<std::uint8_t> h_gc(gu_cb), h_uc(gu_cb), h_dc(dn_cb);
    std::vector<float> h_gs(gu_sc), h_us(gu_sc), h_ds(dn_sc);
    w4::convert_int4_g128_matrix_host(g_src.data(), E, I, L, rot::WeightRule::amax, h_gc.data(), h_gs.data());
    w4::convert_int4_g128_matrix_host(u_src.data(), E, I, L, rot::WeightRule::amax, h_uc.data(), h_us.data());
    w4::convert_int4_g128_matrix_host(d_src.data(), E, L, I, rot::WeightRule::amax, h_dc.data(), h_ds.data());

    Buffer d_gc(gu_cb), d_gs(gu_sc * 4ULL), d_uc(gu_cb), d_us(gu_sc * 4ULL), d_dc(dn_cb), d_ds(dn_sc * 4ULL);
    d_gc.upload(h_gc.data(), gu_cb); d_gs.upload(h_gs.data(), gu_sc * 4ULL);
    d_uc.upload(h_uc.data(), gu_cb); d_us.upload(h_us.data(), gu_sc * 4ULL);
    d_dc.upload(h_dc.data(), dn_cb); d_ds.upload(h_ds.data(), dn_sc * 4ULL);

    w4::W4A4ExpertBank bank{};
    bank.gate = {static_cast<const std::uint8_t*>(d_gc.p), static_cast<const float*>(d_gs.p)};
    bank.up = {static_cast<const std::uint8_t*>(d_uc.p), static_cast<const float*>(d_us.p)};
    bank.down = {static_cast<const std::uint8_t*>(d_dc.p), static_cast<const float*>(d_ds.p)};
    bank.experts = E; bank.hidden = L; bank.inter = I;

    std::vector<float> h_in(std::size_t{R} * L, 0.25F);
    std::vector<unsigned> h_ids(std::size_t{R} * K);
    for (unsigned r = 0U; r < R; ++r)
        for (unsigned k = 0U; k < K; ++k) h_ids[std::size_t{r} * K + k] = (r + k) % E;

    Buffer d_in(h_in.size() * 4ULL), d_ids(h_ids.size() * 4ULL);
    d_in.upload(h_in.data(), d_in.bytes);
    d_ids.upload(h_ids.data(), d_ids.bytes);
    Buffer d_tc(std::size_t{R} * L), d_td(std::size_t{R} * (L / 32U) * 4ULL), d_ts(std::size_t{R} * (L / 32U) * 4ULL);
    Buffer d_pout(std::size_t{R} * K * 2U * I * 4ULL);
    Buffer d_ic(std::size_t{R} * K * I), d_id(std::size_t{R} * K * (I / 32U) * 4ULL), d_is(std::size_t{R} * K * (I / 32U) * 4ULL);
    Buffer d_raw(std::size_t{R} * K * L * 4ULL), d_st(8ULL);
    const std::size_t plan_b = std::max<std::size_t>(
        strix::moe_core::expert_batch_decode::compact_tile_bytes(R, K, E),
        strix::moe::expert_union::plan_bytes);
    Buffer d_plan(plan_b);

    // 1) Grid.z / grid.y <= 65535U host guards (must reject synchronously before launching any kernel).
    {
        expect(w4::enqueue_convert_int4_g128_to_w4a4(
                   static_cast<const std::uint8_t*>(d_gc.p), 65536U, I, L, rot::WeightRule::amax,
                   static_cast<std::uint8_t*>(d_gc.p), static_cast<float*>(d_gs.p), s) == hipErrorInvalidValue,
               "convert rejects experts > 65535 (grid.z)");

        w4::DecodeRowArgs ra{};
        ra.bank = &bank; ra.input = static_cast<const float*>(d_in.p);
        ra.routes = static_cast<const unsigned*>(d_ids.p); ra.top_k = 65536U;
        ra.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
        ra.pout = static_cast<float*>(d_pout.p);
        ra.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
        ra.rawdots = static_cast<float*>(d_raw.p);
        ra.gate_status = static_cast<unsigned*>(d_st.p);
        expect(w4::enqueue_decode_w4a8_row(ra, s) == hipErrorInvalidValue,
               "decode_w4a8_row rejects top_k > 65535 (grid.z)");

        // Compact union where tile_capacity(rows, top_k, experts) = 16 + (65536*16 - 1)/16 = 65551 > 65535 (grid.z / grid.y).
        w4::DecodeUnionArgs ua{};
        ua.bank = &bank; ua.input = static_cast<const float*>(d_in.p);
        ua.routes = static_cast<const unsigned*>(d_ids.p);
        ua.rows = 65536U; ua.top_k = 16U;
        ua.tok_a8 = ra.tok_a8; ua.pout = ra.pout; ua.inner_a8 = ra.inner_a8; ua.rawdots = ra.rawdots;
        ua.plan_buf = d_plan.p;
        ua.plan_bytes = strix::moe_core::expert_batch_decode::compact_tile_bytes(ua.rows, ua.top_k, E);
        ua.compact_plan = true;
        ua.gate_status = static_cast<unsigned*>(d_st.p);
        expect(w4::enqueue_decode_w4a8_union(ua, s) == hipErrorInvalidValue,
               "decode_w4a8_union rejects tiles > 65535 (grid.z / grid.y)");

        // Assignment overflow guard (rows * top_k > UINT32_MAX).
        ua.rows = 100000U; ua.top_k = 100000U;
        expect(w4::enqueue_decode_w4a8_union(ua, s) == hipErrorInvalidValue,
               "decode_w4a8_union rejects rows*top_k overflow");

        // Prefill max_batches > 65535 (grid.y).
        w4::PrefillLaunchArgs pa{};
        pa.bank = &bank; pa.input = d_in.p; pa.workspace = static_cast<std::uint8_t*>(d_plan.p);
        pa.workspace_bytes = 1ULL << 30U; pa.rawdots = d_raw.p;
        pa.csr = {static_cast<const unsigned*>(d_ids.p), static_cast<const unsigned*>(d_ids.p),
                  static_cast<const unsigned*>(d_ids.p), static_cast<const unsigned*>(d_ids.p),
                  static_cast<const unsigned*>(d_ids.p)};
        pa.rows = 1U; pa.assignments = 1U; pa.max_batches = 65536U;
        expect(w4::enqueue_prefill_w4a4_stage64(pa, s) == hipErrorInvalidValue,
               "prefill_w4a4_stage64 rejects max_batches > 65535 (grid.y)");
        pa.max_batches = 1U;
        pa.phase_blocks = 7U;
        expect(w4::enqueue_prefill_w4a4_stage64(pa, s) == hipErrorInvalidValue,
               "prefill_w4a4_stage64 rejects unsupported phase_blocks");
        expect(w4::parse_prefill_phase_blocks(nullptr) == w4::kPhaseBlocks &&
                   w4::parse_prefill_phase_blocks("") == w4::kPhaseBlocks &&
                   w4::parse_prefill_phase_blocks("8") == w4::kPhaseBlocks &&
                   w4::parse_prefill_phase_blocks("12") == w4::kPhaseBlocksFull &&
                   w4::parse_prefill_phase_blocks("6") == w4::kPhaseBlocksCompact,
               "parse_prefill_phase_blocks accepts unset/empty/8/12/6");
        bool bad_pb = false;
        try {
            (void)w4::parse_prefill_phase_blocks("7");
        } catch (const std::invalid_argument&) {
            bad_pb = true;
        }
        expect(bad_pb, "parse_prefill_phase_blocks rejects invalid value");
    }

    const std::vector<float> sentinel(std::size_t{R} * K * L, -42.5F);
    auto check_sentinel = [&](const char* label, std::size_t count) {
        const auto got = d_raw.host_floats();
        bool intact = true;
        for (std::size_t i = 0; i < count; ++i) {
            if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(sentinel[i])) {
                intact = false;
                break;
            }
        }
        expect(intact, std::string(label) + ": down GEMV bailed early (rawdots sentinel preserved)");
    };

    // 2) NaN in input -> kNonFiniteFlag set on gate_status AND propagated to distinct down_status,
    //    plus down_status == nullptr defaulting to gate_status (both row and union, compact=true/false).
    {
        auto nan_in = h_in;
        nan_in[13] = std::numeric_limits<float>::quiet_NaN();
        d_in.upload(nan_in.data(), d_in.bytes);

        for (bool distinct_down : {true, false}) {
            d_raw.upload(sentinel.data(), d_raw.bytes);
            hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st nan row");
            w4::DecodeRowArgs ra{};
            ra.bank = &bank; ra.input = static_cast<const float*>(d_in.p);
            ra.routes = static_cast<const unsigned*>(d_ids.p); ra.top_k = K; ra.swiglu_limit = 7.0F;
            ra.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
            ra.pout = static_cast<float*>(d_pout.p);
            ra.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
            ra.rawdots = static_cast<float*>(d_raw.p);
            ra.gate_status = static_cast<unsigned*>(d_st.p);
            ra.down_status = distinct_down ? (static_cast<unsigned*>(d_st.p) + 1U) : nullptr;
            hip_ok(w4::enqueue_decode_w4a8_row(ra, s), "nan row");
            hip_ok(hipStreamSynchronize(s), "nan row sync");
            unsigned st_h[2] = {};
            hip_ok(hipMemcpy(st_h, d_st.p, 8U, hipMemcpyDeviceToHost), "read st nan row");
            expect((st_h[0] & w4::kNonFiniteFlag) != 0U, "W4A8 row NaN input sets gate_status kNonFiniteFlag");
            if (distinct_down) {
                expect((st_h[1] & w4::kNonFiniteFlag) != 0U, "W4A8 row NaN input propagates kNonFiniteFlag to down_status");
            } else {
                expect(st_h[1] == 0U, "W4A8 row down_status=null leaves adjacent word untouched");
            }
            check_sentinel("W4A8 row NaN input", std::size_t{K} * L);

            for (bool compact : {true, false}) {
                d_raw.upload(sentinel.data(), d_raw.bytes);
                hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st nan union");
                w4::DecodeUnionArgs ua{};
                ua.bank = &bank; ua.input = static_cast<const float*>(d_in.p);
                ua.routes = static_cast<const unsigned*>(d_ids.p); ua.rows = R; ua.top_k = K; ua.swiglu_limit = 7.0F;
                ua.tok_a8 = ra.tok_a8; ua.pout = ra.pout; ua.inner_a8 = ra.inner_a8; ua.rawdots = ra.rawdots;
                ua.plan_buf = d_plan.p; ua.plan_bytes = plan_b; ua.compact_plan = compact;
                ua.gate_status = static_cast<unsigned*>(d_st.p);
                ua.down_status = distinct_down ? (static_cast<unsigned*>(d_st.p) + 1U) : nullptr;
                hip_ok(w4::enqueue_decode_w4a8_union(ua, s), "nan union");
                hip_ok(hipStreamSynchronize(s), "nan union sync");
                hip_ok(hipMemcpy(st_h, d_st.p, 8U, hipMemcpyDeviceToHost), "read st nan union");
                expect((st_h[0] & w4::kNonFiniteFlag) != 0U, "W4A8 union NaN input sets gate_status kNonFiniteFlag");
                if (distinct_down) {
                    expect((st_h[1] & w4::kNonFiniteFlag) != 0U, "W4A8 union NaN input propagates kNonFiniteFlag to down_status");
                } else {
                    expect(st_h[1] == 0U, "W4A8 union down_status=null leaves adjacent word untouched");
                }
                check_sentinel("W4A8 union NaN input", std::size_t{R} * K * L);
            }
        }
        d_in.upload(h_in.data(), d_in.bytes);
    }

    // 3) Finite input & valid routes, but non-finite intermediate in SwiGLU (Inf in gate weight step):
    //    gate_status remains 0 after input quant + proj GEMV, swiglu_quantise catches non-finite pout and flags
    //    down_status (or gate_status when down_status == nullptr) with kNonFiniteFlag, and down GEMV bails early!
    {
        auto inf_gs = h_gs;
        std::fill(inf_gs.begin(), inf_gs.end(), std::numeric_limits<float>::infinity());
        d_gs.upload(inf_gs.data(), inf_gs.size() * 4ULL);

        for (bool distinct_down : {true, false}) {
            d_raw.upload(sentinel.data(), d_raw.bytes);
            hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st swiglu row");
            w4::DecodeRowArgs ra{};
            ra.bank = &bank; ra.input = static_cast<const float*>(d_in.p);
            ra.routes = static_cast<const unsigned*>(d_ids.p); ra.top_k = K; ra.swiglu_limit = 7.0F;
            ra.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
            ra.pout = static_cast<float*>(d_pout.p);
            ra.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
            ra.rawdots = static_cast<float*>(d_raw.p);
            ra.gate_status = static_cast<unsigned*>(d_st.p);
            ra.down_status = distinct_down ? (static_cast<unsigned*>(d_st.p) + 1U) : nullptr;
            hip_ok(w4::enqueue_decode_w4a8_row(ra, s), "swiglu inf row");
            hip_ok(hipStreamSynchronize(s), "swiglu inf row sync");
            unsigned st_h[2] = {};
            hip_ok(hipMemcpy(st_h, d_st.p, 8U, hipMemcpyDeviceToHost), "read st swiglu row");
            if (distinct_down) {
                expect(st_h[0] == 0U && (st_h[1] & w4::kNonFiniteFlag) != 0U,
                       "W4A8 row SwiGLU non-finite sets distinct down_status kNonFiniteFlag");
            } else {
                expect((st_h[0] & w4::kNonFiniteFlag) != 0U,
                       "W4A8 row SwiGLU non-finite falls back to gate_status when down_status==nullptr");
            }
            check_sentinel("W4A8 row SwiGLU non-finite", std::size_t{K} * L);

            d_raw.upload(sentinel.data(), d_raw.bytes);
            hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st swiglu union");
            w4::DecodeUnionArgs ua{};
            ua.bank = &bank; ua.input = static_cast<const float*>(d_in.p);
            ua.routes = static_cast<const unsigned*>(d_ids.p); ua.rows = R; ua.top_k = K; ua.swiglu_limit = 7.0F;
            ua.tok_a8 = ra.tok_a8; ua.pout = ra.pout; ua.inner_a8 = ra.inner_a8; ua.rawdots = ra.rawdots;
            ua.plan_buf = d_plan.p; ua.plan_bytes = plan_b; ua.compact_plan = true;
            ua.gate_status = static_cast<unsigned*>(d_st.p);
            ua.down_status = distinct_down ? (static_cast<unsigned*>(d_st.p) + 1U) : nullptr;
            hip_ok(w4::enqueue_decode_w4a8_union(ua, s), "swiglu inf union");
            hip_ok(hipStreamSynchronize(s), "swiglu inf union sync");
            hip_ok(hipMemcpy(st_h, d_st.p, 8U, hipMemcpyDeviceToHost), "read st swiglu union");
            if (distinct_down) {
                expect(st_h[0] == 0U && (st_h[1] & w4::kNonFiniteFlag) != 0U,
                       "W4A8 union SwiGLU non-finite sets distinct down_status kNonFiniteFlag");
            } else {
                expect((st_h[0] & w4::kNonFiniteFlag) != 0U,
                       "W4A8 union SwiGLU non-finite falls back to gate_status when down_status==nullptr");
            }
            check_sentinel("W4A8 union SwiGLU non-finite", std::size_t{R} * K * L);
        }
    }

    std::cout << "W4A8 grid guards (<=65535) & kNonFiniteFlag/down_status propagation: PASS\n";
}

// Test 8: W4A4ExpertBank EP2 expert-range sharding (view slice + owned compact D2D copy) produces 0-ULP
// bit-identical W4A8 decode row & union (compact + row_mask) outputs vs unsharded bank for [e0, e0 + count),
// skips peer-owned slots cleanly (even with stale NaNs in pout), and fails closed on invalid global routes.
void test_w4a8_ep2_expert_range_shard(std::mt19937& rng, hipStream_t s) {
    constexpr unsigned L = 1536U, I = 1536U, E = 24U, K = 16U, R = 6U;
    const float swiglu_limit = 7.0F;

    const auto g_src = make_g128_matrix(std::size_t{E} * I, L, rng, true, true);
    const auto u_src = make_g128_matrix(std::size_t{E} * I, L, rng, true, true);
    const auto d_src = make_g128_matrix(std::size_t{E} * L, I, rng, true, true);

    const auto full_bytes = w4::expert_range_bytes(E, L, I);
    std::vector<std::uint8_t> h_gc(full_bytes.gate_codes), h_uc(full_bytes.up_codes), h_dc(full_bytes.down_codes);
    std::vector<float> h_gs(full_bytes.gate_steps / sizeof(float)),
        h_us(full_bytes.up_steps / sizeof(float)), h_ds(full_bytes.down_steps / sizeof(float));
    w4::convert_int4_g128_matrix_host(g_src.data(), E, I, L, rot::WeightRule::mse_s16, h_gc.data(), h_gs.data());
    w4::convert_int4_g128_matrix_host(u_src.data(), E, I, L, rot::WeightRule::mse_s16, h_uc.data(), h_us.data());
    w4::convert_int4_g128_matrix_host(d_src.data(), E, L, I, rot::WeightRule::mse_s16, h_dc.data(), h_ds.data());

    Buffer d_gc(full_bytes.gate_codes), d_gs(full_bytes.gate_steps),
        d_uc(full_bytes.up_codes), d_us(full_bytes.up_steps),
        d_dc(full_bytes.down_codes), d_ds(full_bytes.down_steps);
    d_gc.upload(h_gc.data(), full_bytes.gate_codes);
    d_gs.upload(h_gs.data(), full_bytes.gate_steps);
    d_uc.upload(h_uc.data(), full_bytes.up_codes);
    d_us.upload(h_us.data(), full_bytes.up_steps);
    d_dc.upload(h_dc.data(), full_bytes.down_codes);
    d_ds.upload(h_ds.data(), full_bytes.down_steps);

    w4::W4A4ExpertBank full_bank{};
    full_bank.gate = {static_cast<const std::uint8_t*>(d_gc.p), static_cast<const float*>(d_gs.p)};
    full_bank.up = {static_cast<const std::uint8_t*>(d_uc.p), static_cast<const float*>(d_us.p)};
    full_bank.down = {static_cast<const std::uint8_t*>(d_dc.p), static_cast<const float*>(d_ds.p)};
    full_bank.experts = E;
    full_bank.hidden = L;
    full_bank.inter = I;

    // 1) Pure host validation for supported_ep2_shard, shard_expert_range, and ExpertRange.
    expect(w4::supported_ep2_shard(full_bank, 0U, E / 2U), "supported_ep2_shard accepts rank-0 half");
    expect(w4::supported_ep2_shard(full_bank, E / 2U, E / 2U), "supported_ep2_shard accepts rank-1 half");
    expect(w4::supported_ep2_shard(full_bank, 5U, 12U), "supported_ep2_shard accepts interior slice");
    expect(!w4::supported_ep2_shard(full_bank, 0U, 0U), "supported_ep2_shard rejects zero count");
    expect(!w4::supported_ep2_shard(full_bank, E, 1U), "supported_ep2_shard rejects first == E");
    expect(!w4::supported_ep2_shard(full_bank, E - 4U, 5U), "supported_ep2_shard rejects first+count > E");
    expect(!w4::supported_ep2_shard(full_bank, 0xFFFFFFFFU, 2U), "supported_ep2_shard rejects u32 wrap");
    expect(!w4::supported_ep2_shard(w4::W4A4ExpertBank{}, 0U, 1U), "supported_ep2_shard rejects empty bank");
    const auto bad_view = w4::shard_expert_range(full_bank, E - 1U, 2U);
    expect(bad_view.experts == 0U && bad_view.gate.codes == nullptr && bad_view.down.steps == nullptr,
           "shard_expert_range returns empty bank on invalid range");
    expect(!(w4::ExpertRange{}).active() && (w4::ExpertRange{}).valid_for(E), "default ExpertRange inactive & valid");
    expect((w4::ExpertRange{5U, 0U, E}).active() && !(w4::ExpertRange{5U, 0U, E}).valid_for(E),
           "half-populated ExpertRange rejected");
    expect(!(w4::ExpertRange{0U, 12U, E}).valid_for(E), "ExpertRange rejects mismatched bank.experts");
    expect((w4::ExpertRange{12U, 24U, E}).valid_for(12U), "ExpertRange accepts matching local bank.experts");

    // 2) Inputs & global routes spanning [0, E) across R rows.
    std::normal_distribution<float> nd(0.0F, 0.7F);
    std::vector<float> h_in(std::size_t{R} * L);
    for (float& v : h_in) v = nd(rng);
    std::vector<unsigned> h_ids(std::size_t{R} * K);
    std::vector<unsigned> perm(E);
    std::iota(perm.begin(), perm.end(), 0U);
    for (unsigned r = 0U; r < R; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (unsigned k = 0U; k < K; ++k) h_ids[std::size_t{r} * K + k] = perm[k];
    }

    Buffer d_in(h_in.size() * 4ULL), d_ids(h_ids.size() * 4ULL);
    d_in.upload(h_in.data(), d_in.bytes);
    d_ids.upload(h_ids.data(), d_ids.bytes);
    Buffer d_tc(std::size_t{R} * L), d_td(std::size_t{R} * (L / 32U) * 4ULL), d_ts(std::size_t{R} * (L / 32U) * 4ULL);
    Buffer d_pout(std::size_t{R} * K * 2U * I * 4ULL);
    Buffer d_ic(std::size_t{R} * K * I), d_id(std::size_t{R} * K * (I / 32U) * 4ULL), d_is(std::size_t{R} * K * (I / 32U) * 4ULL);
    Buffer d_raw_ref(std::size_t{R} * K * L * 4ULL), d_raw_got(std::size_t{R} * K * L * 4ULL);
    Buffer d_st(8ULL);
    const std::size_t plan_b = std::max<std::size_t>(
        strix::moe_core::expert_batch_decode::compact_tile_bytes(R, K, E),
        strix::moe::expert_union::plan_bytes);
    Buffer d_plan(plan_b);

    // Unsharded full-bank baseline.
    {
        hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st ref");
        w4::DecodeUnionArgs ua{};
        ua.bank = &full_bank;
        ua.input = static_cast<const float*>(d_in.p);
        ua.routes = static_cast<const unsigned*>(d_ids.p);
        ua.rows = R;
        ua.top_k = K;
        ua.swiglu_limit = swiglu_limit;
        ua.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
        ua.pout = static_cast<float*>(d_pout.p);
        ua.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
        ua.rawdots = static_cast<float*>(d_raw_ref.p);
        ua.plan_buf = d_plan.p;
        ua.plan_bytes = plan_b;
        ua.compact_plan = true;
        ua.gate_status = static_cast<unsigned*>(d_st.p);
        ua.down_status = static_cast<unsigned*>(d_st.p) + 1U;
        hip_ok(w4::enqueue_decode_w4a8_union(ua, s), "ep2 ref unsharded union");
        hip_ok(hipStreamSynchronize(s), "ep2 ref sync");
    }
    const auto ref_raw = d_raw_ref.host_floats();

    const float sentinel_val = -42.5F;
    const std::uint32_t sentinel_bits = std::bit_cast<std::uint32_t>(sentinel_val);
    const std::vector<float> sentinel(std::size_t{R} * K * L, sentinel_val);
    const std::vector<float> nan_pout(std::size_t{R} * K * 2U * I, std::numeric_limits<float>::quiet_NaN());

    auto verify_shard = [&](const w4::W4A4ExpertBank& shard_bank, unsigned e0, unsigned count,
                            const char* tag, std::vector<float>* merged_ep2) {
        const w4::ExpertRange range{e0, e0 + count, E};
        const std::size_t shard_plan_b = std::max<std::size_t>(
            strix::moe_core::expert_batch_decode::compact_tile_bytes(R, K, count),
            strix::moe::expert_union::plan_bytes);

        auto check_outputs = [&](const std::vector<float>& got, const char* mode) {
            bool owned_exact = true;
            bool peer_intact = true;
            for (unsigned r = 0U; r < R; ++r) {
                for (unsigned k = 0U; k < K; ++k) {
                    const unsigned e = h_ids[std::size_t{r} * K + k];
                    const bool owned = (e >= e0 && e < e0 + count);
                    const std::size_t base = (std::size_t{r} * K + k) * L;
                    for (unsigned col = 0U; col < L; ++col) {
                        const std::uint32_t gb = std::bit_cast<std::uint32_t>(got[base + col]);
                        if (owned) {
                            if (gb != std::bit_cast<std::uint32_t>(ref_raw[base + col])) owned_exact = false;
                            if (merged_ep2) (*merged_ep2)[base + col] = got[base + col];
                        } else if (gb != sentinel_bits) {
                            peer_intact = false;
                        }
                    }
                }
            }
            expect(owned_exact, std::string("EP2 ") + tag + " " + mode + ": owned slots 0-ULP == unsharded");
            expect(peer_intact, std::string("EP2 ") + tag + " " + mode + ": peer-owned slots untouched");
        };

        // (a) Row-by-row decode
        d_pout.upload(nan_pout.data(), d_pout.bytes);
        d_raw_got.upload(sentinel.data(), d_raw_got.bytes);
        for (unsigned r = 0U; r < R; ++r) {
            hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st ep2 row");
            w4::DecodeRowArgs ra{};
            ra.bank = &shard_bank;
            ra.input = static_cast<const float*>(d_in.p) + std::size_t{r} * L;
            ra.routes = static_cast<const unsigned*>(d_ids.p) + std::size_t{r} * K;
            ra.top_k = K;
            ra.swiglu_limit = swiglu_limit;
            ra.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
            ra.pout = static_cast<float*>(d_pout.p);
            ra.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
            ra.rawdots = static_cast<float*>(d_raw_got.p) + std::size_t{r} * K * L;
            ra.gate_status = static_cast<unsigned*>(d_st.p);
            ra.down_status = static_cast<unsigned*>(d_st.p) + 1U;
            ra.expert_range = range;
            hip_ok(w4::enqueue_decode_w4a8_row(ra, s), "ep2 row");
            hip_ok(hipStreamSynchronize(s), "ep2 row sync");
            unsigned st_h[2] = {};
            hip_ok(hipMemcpy(st_h, d_st.p, 8U, hipMemcpyDeviceToHost), "read st ep2 row");
            expect(st_h[0] == 0U && st_h[1] == 0U, std::string("EP2 ") + tag + " row: status == 0 despite NaN peer pout");
        }
        check_outputs(d_raw_got.host_floats(), "row");

        // (b) Union decode (compact=true & compact=false)
        for (bool compact : {true, false}) {
            d_pout.upload(nan_pout.data(), d_pout.bytes);
            d_raw_got.upload(sentinel.data(), d_raw_got.bytes);
            hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st ep2 union");
            w4::DecodeUnionArgs ua{};
            ua.bank = &shard_bank;
            ua.input = static_cast<const float*>(d_in.p);
            ua.routes = static_cast<const unsigned*>(d_ids.p);
            ua.rows = R;
            ua.top_k = K;
            ua.swiglu_limit = swiglu_limit;
            ua.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
            ua.pout = static_cast<float*>(d_pout.p);
            ua.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
            ua.rawdots = static_cast<float*>(d_raw_got.p);
            ua.plan_buf = d_plan.p;
            ua.plan_bytes = shard_plan_b;
            ua.compact_plan = compact;
            ua.gate_status = static_cast<unsigned*>(d_st.p);
            ua.down_status = static_cast<unsigned*>(d_st.p) + 1U;
            ua.expert_range = range;
            hip_ok(w4::enqueue_decode_w4a8_union(ua, s), "ep2 union");
            hip_ok(hipStreamSynchronize(s), "ep2 union sync");
            unsigned st_h[2] = {};
            hip_ok(hipMemcpy(st_h, d_st.p, 8U, hipMemcpyDeviceToHost), "read st ep2 union");
            expect(st_h[0] == 0U && st_h[1] == 0U,
                   std::string("EP2 ") + tag + (compact ? " union-compact" : " union-mask") +
                       ": status == 0 despite NaN peer pout");
            check_outputs(d_raw_got.host_floats(), compact ? "union-compact" : "union-mask");
        }
    };

    // 3) Verify EP2 rank-0 [0, E/2), rank-1 [E/2, E) view slices AND interior slice [5, 17).
    std::vector<float> merged_ep2(std::size_t{R} * K * L, sentinel_val);
    const w4::W4A4ExpertBank view_r0 = w4::shard_expert_range(full_bank, 0U, E / 2U);
    const w4::W4A4ExpertBank view_r1 = w4::shard_expert_range(full_bank, E / 2U, E / 2U);
    const w4::W4A4ExpertBank view_mid = w4::shard_expert_range(full_bank, 5U, 12U);
    verify_shard(view_r0, 0U, E / 2U, "view[0,12)", &merged_ep2);
    verify_shard(view_r1, E / 2U, E / 2U, "view[12,24)", &merged_ep2);
    verify_shard(view_mid, 5U, 12U, "view[5,17)", nullptr);

    bool merged_exact = true;
    for (std::size_t i = 0U; i < ref_raw.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(merged_ep2[i]) != std::bit_cast<std::uint32_t>(ref_raw[i])) {
            merged_exact = false;
            break;
        }
    }
    expect(merged_exact, "EP2 rank0 + rank1 combined cover 100% of slots 0-ULP == unsharded");

    // 4) Verify owned compact D2D copy via enqueue_copy_expert_range (simulates freeing full bank for -50% RAM).
    const auto half_bytes = w4::expert_range_bytes(E / 2U, L, I);
    expect(half_bytes.total_bytes * 2U == full_bytes.total_bytes, "EP2 half shard uses exact 50% bank bytes");
    Buffer c_gc(half_bytes.gate_codes), c_gs(half_bytes.gate_steps),
        c_uc(half_bytes.up_codes), c_us(half_bytes.up_steps),
        c_dc(half_bytes.down_codes), c_ds(half_bytes.down_steps);
    w4::W4A4ExpertBank owned_r1{};
    expect(w4::enqueue_copy_expert_range(
               full_bank, E, 1U,
               static_cast<std::uint8_t*>(c_gc.p), static_cast<float*>(c_gs.p),
               static_cast<std::uint8_t*>(c_uc.p), static_cast<float*>(c_us.p),
               static_cast<std::uint8_t*>(c_dc.p), static_cast<float*>(c_ds.p),
               owned_r1, s) == hipErrorInvalidValue && owned_r1.experts == 0U,
           "enqueue_copy_expert_range rejects out-of-range slice fail-closed");
    hip_ok(w4::enqueue_copy_expert_range(
               full_bank, E / 2U, E / 2U,
               static_cast<std::uint8_t*>(c_gc.p), static_cast<float*>(c_gs.p),
               static_cast<std::uint8_t*>(c_uc.p), static_cast<float*>(c_us.p),
               static_cast<std::uint8_t*>(c_dc.p), static_cast<float*>(c_ds.p),
               owned_r1, s),
           "enqueue_copy_expert_range rank1");
    hip_ok(hipStreamSynchronize(s), "copy shard sync");
    verify_shard(owned_r1, E / 2U, E / 2U, "owned_copy[12,24)", nullptr);

    // 5) Edge case: zero owned experts on this rank (all routes in [0, 12), rank owns [12, 24)).
    {
        std::vector<unsigned> peer_only_ids(std::size_t{R} * 8U);
        for (unsigned r = 0U; r < R; ++r) {
            for (unsigned k = 0U; k < 8U; ++k) peer_only_ids[std::size_t{r} * 8U + k] = (r + k) % 12U;
        }
        Buffer d_peer_ids(peer_only_ids.size() * 4ULL);
        d_peer_ids.upload(peer_only_ids.data(), d_peer_ids.bytes);
        const w4::ExpertRange r1_range{12U, 24U, E};
        for (bool compact : {true, false}) {
            d_pout.upload(nan_pout.data(), d_pout.bytes);
            d_raw_got.upload(sentinel.data(), d_raw_got.bytes);
            hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st zero-owned");
            w4::DecodeUnionArgs ua{};
            ua.bank = &owned_r1;
            ua.input = static_cast<const float*>(d_in.p);
            ua.routes = static_cast<const unsigned*>(d_peer_ids.p);
            ua.rows = R;
            ua.top_k = 8U;
            ua.swiglu_limit = swiglu_limit;
            ua.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
            ua.pout = static_cast<float*>(d_pout.p);
            ua.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
            ua.rawdots = static_cast<float*>(d_raw_got.p);
            ua.plan_buf = d_plan.p;
            ua.plan_bytes = plan_b;
            ua.compact_plan = compact;
            ua.gate_status = static_cast<unsigned*>(d_st.p);
            ua.down_status = static_cast<unsigned*>(d_st.p) + 1U;
            ua.expert_range = r1_range;
            hip_ok(w4::enqueue_decode_w4a8_union(ua, s), "ep2 zero-owned union");
            hip_ok(hipStreamSynchronize(s), "ep2 zero-owned sync");
            unsigned st_h[2] = {};
            hip_ok(hipMemcpy(st_h, d_st.p, 8U, hipMemcpyDeviceToHost), "read st zero-owned");
            expect(st_h[0] == 0U && st_h[1] == 0U, "EP2 zero-owned rank: status == 0");
            const auto got = d_raw_got.host_floats();
            bool intact = true;
            for (std::size_t i = 0U; i < std::size_t{R} * 8U * L; ++i) {
                if (std::bit_cast<std::uint32_t>(got[i]) != sentinel_bits) { intact = false; break; }
            }
            expect(intact, "EP2 zero-owned rank: rawdots sentinel preserved");
        }
    }

    // 6) Fail-closed invalid global route (>= total_experts) & synchronous host rejection of bad ExpertRange.
    {
        auto bad_ids = h_ids;
        bad_ids[0] = E;
        d_ids.upload(bad_ids.data(), d_ids.bytes);
        const w4::ExpertRange r1_range{12U, 24U, E};

        // Host guard rejects malformed ExpertRange synchronously.
        w4::DecodeRowArgs bad_ra{};
        bad_ra.bank = &owned_r1;
        bad_ra.input = static_cast<const float*>(d_in.p);
        bad_ra.routes = static_cast<const unsigned*>(d_ids.p);
        bad_ra.top_k = K;
        bad_ra.tok_a8 = {static_cast<std::int8_t*>(d_tc.p), static_cast<float*>(d_td.p), static_cast<std::int32_t*>(d_ts.p)};
        bad_ra.pout = static_cast<float*>(d_pout.p);
        bad_ra.inner_a8 = {static_cast<std::int8_t*>(d_ic.p), static_cast<float*>(d_id.p), static_cast<std::int32_t*>(d_is.p)};
        bad_ra.rawdots = static_cast<float*>(d_raw_got.p);
        bad_ra.gate_status = static_cast<unsigned*>(d_st.p);
        bad_ra.down_status = static_cast<unsigned*>(d_st.p) + 1U;
        bad_ra.expert_range = {10U, 24U, E};  // 14 != owned_r1.experts (12)
        expect(w4::enqueue_decode_w4a8_row(bad_ra, s) == hipErrorInvalidValue,
               "EP2 decode row rejects mismatched ExpertRange");

        // Device fail-closed on global route >= total_experts (row & union).
        bad_ra.expert_range = r1_range;
        d_raw_got.upload(sentinel.data(), d_raw_got.bytes);
        hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st bad ep2 row");
        hip_ok(w4::enqueue_decode_w4a8_row(bad_ra, s), "bad ep2 row");
        hip_ok(hipStreamSynchronize(s), "bad ep2 row sync");
        unsigned st_h[2] = {};
        hip_ok(hipMemcpy(st_h, d_st.p, 8U, hipMemcpyDeviceToHost), "read st bad ep2 row");
        expect((st_h[0] & w4::kInvalidRouteFlag) != 0U && (st_h[1] & w4::kInvalidRouteFlag) != 0U,
               "EP2 row flags invalid global route and propagates to down_status");

        for (bool compact : {true, false}) {
            d_raw_got.upload(sentinel.data(), d_raw_got.bytes);
            hip_ok(hipMemsetAsync(d_st.p, 0, 8U, s), "clear st bad ep2 union");
            w4::DecodeUnionArgs ua{};
            ua.bank = &owned_r1;
            ua.input = static_cast<const float*>(d_in.p);
            ua.routes = static_cast<const unsigned*>(d_ids.p);
            ua.rows = R;
            ua.top_k = K;
            ua.swiglu_limit = swiglu_limit;
            ua.tok_a8 = bad_ra.tok_a8;
            ua.pout = bad_ra.pout;
            ua.inner_a8 = bad_ra.inner_a8;
            ua.rawdots = bad_ra.rawdots;
            ua.plan_buf = d_plan.p;
            ua.plan_bytes = plan_b;
            ua.compact_plan = compact;
            ua.gate_status = static_cast<unsigned*>(d_st.p);
            ua.down_status = static_cast<unsigned*>(d_st.p) + 1U;
            ua.expert_range = r1_range;
            hip_ok(w4::enqueue_decode_w4a8_union(ua, s), "bad ep2 union");
            hip_ok(hipStreamSynchronize(s), "bad ep2 union sync");
            hip_ok(hipMemcpy(st_h, d_st.p, 8U, hipMemcpyDeviceToHost), "read st bad ep2 union");
            expect((st_h[0] & w4::kInvalidRouteFlag) != 0U && (st_h[1] & w4::kInvalidRouteFlag) != 0U,
                   std::string("EP2 union (compact=") + (compact ? "1" : "0") +
                       ") flags invalid global route and propagates to down_status");
            const auto got = d_raw_got.host_floats();
            bool intact = true;
            for (std::size_t i = 0U; i < sentinel.size(); ++i) {
                if (std::bit_cast<std::uint32_t>(got[i]) != sentinel_bits) { intact = false; break; }
            }
            expect(intact, "EP2 invalid global route bails early (rawdots sentinel preserved)");
        }
    }

    std::cout << "W4A8 EP2 expert-range sharding (view + owned D2D copy, row + union, 0-ULP parity): PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    try {
        hipStream_t s = nullptr;
        hip_ok(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "stream create");
        std::mt19937 rng(20261225U);

        test_converter_parity(rng, s);
        test_input_quantise_parity(rng, s);

        // Exact oracle parity across 1-phase (L=1536, I=1536), odd-block (L=384, I=128), and multi-phase (L=2048, I=384)
        test_w4a4_vs_host_oracle(384, 128, 8, 4, 32, false, false, rot::WeightRule::amax, rng, s);
        test_w4a4_vs_host_oracle(384, 128, 8, 4, 160, true, true, rot::WeightRule::mse_s16, rng, s);
        test_w4a4_vs_host_oracle(1536, 1536, 16, 4, 32, true, false, rot::WeightRule::mse_s16, rng, s);
        test_w4a4_vs_host_oracle(1536, 1536, 16, 4, 128, false, true, rot::WeightRule::mse_clip, rng, s);
        test_w4a4_vs_host_oracle(2048, 384, 8, 4, 96, true, false, rot::WeightRule::mse_s16, rng, s);

        // Quality vs FP32 BASE reference and A8 iu8 reference
        test_quality_vs_fp32_and_a8(true, rng, s);
        test_quality_vs_fp32_and_a8(false, rng, s);

        // Direct W4A8 decode & multi-row union parity (1x K=16, TP2 K=8, multi-phase K=2048, wide R=10)
        test_w4a8_decode_and_union(1536, 1536, 16, 16, 1, rot::WeightRule::amax, rng, s);
        test_w4a8_decode_and_union(1536, 1536, 24, 16, 6, rot::WeightRule::amax, rng, s);
        test_w4a8_decode_and_union(1536, 1536, 24, 8, 8, rot::WeightRule::mse_s16, rng, s);
        test_w4a8_decode_and_union(2048, 384, 12, 8, 10, rot::WeightRule::mse_clip, rng, s);

        // Carbon b2b1babb P3-2 grid.z / grid.y <= 65535U guards & kNonFiniteFlag / down_status propagation
        test_w4a8_grid_guards_and_status_propagation(rng, s);

        // EP2 expert-range sharding helper (view slice + owned compact copy, 0-ULP parity vs unsharded bank)
        test_w4a8_ep2_expert_range_shard(rng, s);

        if (do_bench) run_bench(rng, s);

        hip_ok(hipStreamDestroy(s), "stream destroy");
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " int4_g128 W4A4 check(s) failed\n";
        return 1;
    }
    std::cout << "INT4 g128 W4A4 IU4 MoE device tests: PASS\n";
    return 0;
}
