// Device parity, union, grouped-prefill, and no-model benchmark tests for native 68B/group INT4 g128 MoE kernels:
//   1. Slow FP32 Chunk<Format::int4_g128> reference matches host project_routed_experts(..., exact_dequant) bitwise
//      (including sub-FP16 BF16 scales such as 1.4e-8 that cannot convert losslessly to Q4_0).
//   2. A8 C1 probe and down match CPU oracles (evaluate_int4_g128_row / evaluate_down_row) bitwise, and stay close to
//      the FP32 BASE reference.
//   3. A8 union rows (row_mask and compact layouts) match R x C1 single-row calls bitwise.
//   4. Grouped prefill (iu8 WMMA form 1/71 and dot4 form 0, plus rawdots_bf16 / route_bf16) match R x C1 bitwise.
//   5. Optional `--bench` mode reports no-model decode / union / prefill / FP32-ref timings at Hy4.1-flash geometry.
#include "moe_core/grouped_int4_g128.hpp"
#include "strix/hip_moe_a8_down.hpp"
#include "strix/hip_moe_int4_g128_ref.hpp"
#include "strix/hip_moe_q4k_a8_known_rows.hpp"
#include "strix/hip_moe_q4k_a8_probe.hpp"
#include "strix/moe/expert_union.hpp"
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
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace a8 = strix::moe_q4k_a8;
namespace kr = strix::moe_q4k_a8::known_rows;
namespace eu = strix::moe::expert_union;
namespace g128 = strix::weight::int4_g128;
namespace moe_g128 = strix::moe_core::int4_g128;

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
        hip_ok(hipMalloc(&p, n), "hipMalloc");
        hip_ok(hipMemset(p, 0, n), "hipMemset");
    }
    ~Buffer() { static_cast<void>(hipFree(p)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    a8::DeviceBytes all() const { return {reinterpret_cast<std::uintptr_t>(p), bytes}; }
    a8::DeviceBytes row(std::uint32_t r, std::uint32_t rows) const {
        const std::uint64_t each = bytes / rows;
        return {reinterpret_cast<std::uintptr_t>(p) + static_cast<std::uintptr_t>(each * r), each};
    }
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
};

// Generates native 68B/group INT4 g128 row-block bytes for [rows, cols].
// Includes sub-FP16 normal BF16 scales (1.4e-8) when include_tiny_bf16_scales is true.
std::vector<std::uint8_t> make_g128_matrix(std::size_t rows, std::size_t cols, std::mt19937& rng,
                                           bool include_tiny_bf16_scales = true) {
    const std::size_t groups = cols / g128::kGroupSize;
    const std::size_t stride = g128::row_block_bytes(cols);
    std::vector<std::uint8_t> out(rows * stride);
    std::uniform_int_distribution<std::uint32_t> u32_dist(0U, 0xFFFFFFFFU);
    std::uniform_real_distribution<float> scale_dist(0.003F, 0.025F);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t g = 0; g < groups; ++g) {
            std::uint8_t* blk = out.data() + r * stride + g * g128::kRowBlockBytes;
            float s = strix::weight::scalar_float::bf16_round(scale_dist(rng));
            if (include_tiny_bf16_scales && ((r * 7U + g * 13U) % 23U == 0U)) {
                // Exact BF16 normal scale (~1.4e-8) that underflows IEEE FP16: proves native 68B block fidelity.
                s = strix::weight::scalar_float::bf16_round(1.4e-8F);
            }
            if ((r + g) % 19U == 0U) s = -s;
            g128::write_u32_le(blk, strix::weight::scalar_float::f2u(s));
            for (std::size_t w = 0; w < g128::kWordsPerGroup; ++w) {
                g128::write_u32_le(blk + 4U + w * 4U, u32_dist(rng));
            }
        }
    }
    return out;
}

std::vector<std::uint16_t> to_bf16(const std::vector<float>& src) {
    std::vector<std::uint16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = strix::weight::scalar_float::bf16_encode(src[i]);
    return out;
}

std::vector<float> from_bf16(const std::vector<std::uint16_t>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = std::bit_cast<float>(std::uint32_t{src[i]} << 16U);
    return out;
}

std::uint16_t bf16_rne_bits(float v) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
}

float bf16_round_f32(float v) {
    return std::bit_cast<float>(std::uint32_t{bf16_rne_bits(v)} << 16U);
}

void test_contract_validation() {
    a8::Request rq;
    rq.enabled = true;
    rq.gate_operand = a8::WeightOperand::int4_g128;
    rq.up_operand = a8::WeightOperand::int4_g128;
    rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
    rq.input = a8::InputKind::fp32;
    rq.shape = {128, 128, 4, 2, 1};
    const std::uint64_t wb = 4ULL * 128ULL * g128::row_block_bytes(128);
    std::uintptr_t addr = 0x100000ULL;
    auto mk = [&](std::uint64_t bytes) {
        const a8::DeviceBytes d{addr, bytes};
        addr += ((bytes + 63ULL) & ~63ULL);
        return d;
    };
    const a8::Bindings b{mk(128 * 4), mk(wb), mk(wb), mk(2 * 4), mk(128), mk(4 * 4), mk(4 * 4), mk(4), mk(2 * 2 * 128 * 4)};
    a8::validate(rq, b);

    auto rejects = [](auto&& fn, const std::string& label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, label);
    };
    {
        auto bad = rq;
        bad.up_operand = a8::WeightOperand::q4_k;
        rejects([&] { a8::validate(bad, b); }, "validate rejects mismatched gate/up operands");
    }
    {
        auto bad = rq;
        bad.approved_numerical_identity = a8::numerical_identity;
        rejects([&] { a8::validate(bad, b); }, "validate rejects Q4K identity for int4_g128");
    }
    {
        a8::DownRequest dq;
        dq.enabled = true;
        dq.weight_operand = a8::WeightOperand::int4_g128;
        dq.approved_numerical_identity = a8::down_numerical_identity(a8::WeightOperand::int4_g128);
        dq.shape = {128, 128, 4, 2};
        dq.swiglu_limit = 10.0F;
        std::uintptr_t daddr = 0x400000ULL;
        auto dmk = [&](std::uint64_t bytes) {
            const a8::DeviceBytes d{daddr, bytes};
            daddr += ((bytes + 63ULL) & ~63ULL);
            return d;
        };
        const a8::DownBindings db{dmk(2 * 2 * 128 * 4), dmk(wb), dmk(2 * 4), dmk(2 * 128),
                                  dmk(2 * 4 * 4), dmk(2 * 4 * 4), dmk(2 * 128 * 4), dmk(4), {0, 0}};
        a8::validate_down(dq, db);
        auto bad_dq = dq;
        bad_dq.approved_numerical_identity = a8::q4k_a8_down_numerical_identity;
        rejects([&] { a8::validate_down(bad_dq, db); }, "validate_down rejects Q4K identity for int4_g128");
    }
    std::cout << "contract validation: PASS\n";
}

void test_known_rows_and_ref_refusals(hipStream_t s) {
    auto rejects_with = [](auto&& fn, std::string_view needle, const std::string& label) {
        bool threw = false;
        std::string msg;
        try {
            fn();
        } catch (const std::invalid_argument& e) {
            threw = true;
            msg = e.what();
        }
        expect(threw && (needle.empty() || msg.find(needle) != std::string::npos),
               label + (threw ? (" (msg=" + msg + ")") : " (did not throw)"));
    };

    // P1: known_rows::{preflight,enqueue,enqueue_window} must reject any WeightOperand that differs from
    // gate_type/up_type (both int4_g128 and q5_k with default gate_type=12), even with otherwise valid bindings,
    // workspace, window, and eager stream.
    {
        constexpr std::uint32_t L = 256, I = 128, E = 4, K = 2, R = 2;
        const auto csr_layout = strix::q51_known_rows::scratch_layout(R, E, K);
        std::uintptr_t addr = 0x1000000ULL;
        auto mk = [&](std::uint64_t bytes, std::uint64_t align = 256ULL) {
            addr = (addr + align - 1ULL) & ~(align - 1ULL);
            const a8::DeviceBytes d{addr, bytes};
            addr += bytes;
            return d;
        };
        const a8::DeviceBytes csr_view = mk(csr_layout.bytes, 256ULL);
        strix::q51_known_rows::Workspace ws{};
        ws.owner = std::make_shared<int>(1);
        ws.memory.arena_base = csr_view.address;
        ws.memory.arena_bytes = csr_view.bytes;
        ws.memory.execution_identity = 1ULL;
        ws.memory.allocation_generation = 1ULL;

        auto make_case = [&](a8::WeightOperand op) {
            a8::Request rq;
            rq.enabled = true;
            rq.gate_operand = op;
            rq.up_operand = op;
            rq.gate_type = 12U;
            rq.up_type = 12U;
            rq.approved_numerical_identity = a8::numerical_identity_for_gate(op);
            rq.input = a8::InputKind::fp32;
            rq.shape = {L, I, E, K, 1U};
            const std::uint64_t wb = static_cast<std::uint64_t>(E) * I * a8::gate_row_bytes(op, L);
            const a8::DeviceBytes gate = mk(wb, 16ULL);
            const a8::DeviceBytes up = mk(wb, 16ULL);
            std::array<a8::Bindings, R> rows{};
            kr::WindowRows win{};
            win.down_type = 0U;
            for (std::uint32_t r = 0; r < R; ++r) {
                rows[r] = a8::Bindings{mk(L * 4ULL, 16ULL), gate, up, mk(K * 4ULL, 16ULL),
                                       mk(L, 16ULL), mk((L / 32U) * 4ULL, 16ULL), mk((L / 32U) * 4ULL, 16ULL),
                                       mk(4ULL, 16ULL), mk(K * 2ULL * I * 4ULL, 16ULL)};
                win.route_weights[r] = mk(K * 4ULL, 16ULL);
                win.clear[r] = mk(L * 4ULL, 16ULL);
            }
            return std::tuple{rq, rows, win};
        };

        for (const auto [op, tag] : std::array<std::pair<a8::WeightOperand, const char*>, 2>{
                 {{a8::WeightOperand::int4_g128, "int4_g128"}, {a8::WeightOperand::q5_k, "q5_k"}}}) {
            const auto [rq, rows, win] = make_case(op);
            rejects_with([&] { kr::preflight(rq, rows, ws, s); }, "gate_type/up_type",
                         std::string("known_rows::preflight rejects ") + tag + " with gate_type=12");
            rejects_with([&] { kr::enqueue(rq, rows, ws, s); }, "gate_type/up_type",
                         std::string("known_rows::enqueue rejects ") + tag + " with gate_type=12");
            rejects_with([&] { kr::enqueue_window(rq, rows, ws, win, s); }, "gate_type/up_type",
                         std::string("known_rows::enqueue_window rejects ") + tag + " with gate_type=12");
        }
    }

    // P2-1: enqueue_prefill legacy overload rejects mismatched gate_operand/gate_type; WeightOperand overload
    // rejects unknown operands.
    {
        kr::PrefillRows empty_rows{};
        a8::Request rq;
        rq.enabled = true;
        rq.gate_operand = a8::WeightOperand::q5_k;
        rq.up_operand = a8::WeightOperand::q5_k;
        rq.gate_type = 12U;
        rq.up_type = 12U;
        rq.shape = {256, 256, 4, 2, 16};
        rejects_with([&] {
            kr::enqueue_prefill(rq, empty_rows, 16U, 0U, nullptr, nullptr, 8U, nullptr, s, 0);
        }, "matching gate_type/up_type", "enqueue_prefill legacy overload rejects q5_k operand with gate_type=12");
        rejects_with([&] {
            kr::enqueue_prefill(rq, empty_rows, 16U, 0U, nullptr, nullptr, a8::WeightOperand::unknown, nullptr, s, 0);
        }, "unsupported down WeightOperand", "enqueue_prefill WeightOperand overload rejects unknown down operand");
    }

    // P2-2: FP32 reference requires status binding and writes NaN on out-of-range routes.
    {
        constexpr std::uint32_t L = 128, I = 128, E = 4, K = 2, R = 1;
        Buffer d_in(L * 4ULL), d_gate(std::uint64_t{E} * I * g128::row_block_bytes(L)),
            d_up(std::uint64_t{E} * I * g128::row_block_bytes(L)),
            d_down(std::uint64_t{E} * L * g128::row_block_bytes(I));
        Buffer d_ids(K * 4ULL), d_rw(K * 4ULL), d_act(std::uint64_t{K} * I * 4ULL),
            d_raw(std::uint64_t{K} * L * 4ULL), d_out(L * 4ULL), d_status(4);
        const std::array<std::uint32_t, K> bad_ids{0U, E};  // slot 1 is out of range
        const std::array<float, K> rw{0.5F, 0.5F};
        d_ids.upload(bad_ids.data(), d_ids.bytes);
        d_rw.upload(rw.data(), d_rw.bytes);

        a8::Int4G128Fp32RefBindings ref_b;
        ref_b.input = d_in.p;
        ref_b.gate = static_cast<const std::uint8_t*>(d_gate.p);
        ref_b.up = static_cast<const std::uint8_t*>(d_up.p);
        ref_b.down = static_cast<const std::uint8_t*>(d_down.p);
        ref_b.routes = static_cast<const std::uint32_t*>(d_ids.p);
        ref_b.route_weights = static_cast<const float*>(d_rw.p);
        ref_b.act_scratch = static_cast<float*>(d_act.p);
        ref_b.rawdots = static_cast<float*>(d_raw.p);
        ref_b.combined = static_cast<float*>(d_out.p);
        ref_b.status = nullptr;
        rejects_with([&] {
            a8::enqueue_int4_g128_fp32_reference({L, I, E, K, R}, a8::InputKind::fp32, 10.0F, ref_b, s);
        }, "missing required device binding", "FP32 reference rejects null status binding");

        ref_b.status = static_cast<std::uint32_t*>(d_status.p);
        a8::enqueue_int4_g128_fp32_reference({L, I, E, K, R}, a8::InputKind::fp32, 10.0F, ref_b, s);
        hip_ok(hipStreamSynchronize(s), "fp32 ref invalid route sync");
        std::uint32_t status = 0;
        std::memcpy(&status, d_status.host_bytes().data(), 4);
        expect((status & a8::invalid_route) != 0U, "FP32 reference flags invalid_route on out-of-range expert");
        const auto raw = d_raw.host_floats();
        const auto comb = d_out.host_floats();
        expect(std::isnan(raw[L]) && std::isnan(comb[0]),
               "FP32 reference writes NaN to rawdots and combined on invalid route");
    }
    std::cout << "known_rows & FP32 ref refusals: PASS\n";
}

void test_fp32_reference_vs_host(std::uint32_t L, std::uint32_t I, std::uint32_t E, std::uint32_t K, std::uint32_t R,
                                 float swiglu_limit, a8::InputKind input_kind, std::mt19937& rng, hipStream_t s) {
    const auto gate_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
    const auto up_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
    const auto down_h = make_g128_matrix(std::size_t{E} * L, I, rng, true);

    moe_g128::ExpertBank bank;
    bank.experts = E;
    bank.latent = L;
    bank.intermediate = I;
    bank.gate_up.rows = std::size_t{E} * 2U * I;
    bank.gate_up.cols = L;
    bank.gate_up.row_stride = g128::row_block_bytes(L);
    bank.gate_up.blocks.resize(bank.gate_up.rows * bank.gate_up.row_stride);
    const std::size_t expert_gu_bytes = std::size_t{I} * bank.gate_up.row_stride;
    for (std::size_t e = 0; e < E; ++e) {
        std::memcpy(bank.gate_up.blocks.data() + (e * 2U * I) * bank.gate_up.row_stride,
                    gate_h.data() + e * expert_gu_bytes, expert_gu_bytes);
        std::memcpy(bank.gate_up.blocks.data() + (e * 2U * I + I) * bank.gate_up.row_stride,
                    up_h.data() + e * expert_gu_bytes, expert_gu_bytes);
    }
    bank.down.rows = std::size_t{E} * L;
    bank.down.cols = I;
    bank.down.row_stride = g128::row_block_bytes(I);
    bank.down.blocks = down_h;

    std::normal_distribution<float> nd(0.0F, 1.2F);
    std::vector<float> x_f32(std::size_t{R} * L);
    for (float& v : x_f32) v = nd(rng);
    const auto x_bf16 = to_bf16(x_f32);
    const auto x_host = (input_kind == a8::InputKind::bf16) ? from_bf16(x_bf16) : x_f32;

    std::vector<std::uint32_t> ids(std::size_t{R} * K);
    std::vector<float> rweights(std::size_t{R} * K);
    for (std::uint32_t r = 0; r < R; ++r) {
        float wsum = 0.0F;
        for (std::uint32_t k = 0; k < K; ++k) {
            ids[std::size_t{r} * K + k] = (k * 3U + r * 5U) % E;
            rweights[std::size_t{r} * K + k] = 0.05F + 0.02F * static_cast<float>((k + r) % 7U);
            wsum += rweights[std::size_t{r} * K + k];
        }
        for (std::uint32_t k = 0; k < K; ++k) rweights[std::size_t{r} * K + k] /= wsum;
    }

    std::vector<float> host_out(std::size_t{R} * L, 0.0F);
    const auto st = moe_g128::project_routed_experts(bank, x_host, ids, rweights, R, K, swiglu_limit, host_out,
                                                     moe_g128::DotMode::exact_dequant);
    expect(static_cast<bool>(st), "host project_routed_experts ok");

    Buffer d_in(input_kind == a8::InputKind::bf16 ? x_bf16.size() * 2ULL : x_f32.size() * 4ULL);
    if (input_kind == a8::InputKind::bf16) d_in.upload(x_bf16.data(), d_in.bytes);
    else d_in.upload(x_f32.data(), d_in.bytes);
    Buffer d_gate(gate_h.size()), d_up(up_h.size()), d_down(down_h.size());
    d_gate.upload(gate_h.data(), gate_h.size());
    d_up.upload(up_h.data(), up_h.size());
    d_down.upload(down_h.data(), down_h.size());
    Buffer d_ids(ids.size() * 4ULL), d_rw(rweights.size() * 4ULL);
    d_ids.upload(ids.data(), d_ids.bytes);
    d_rw.upload(rweights.data(), d_rw.bytes);
    Buffer d_act(std::uint64_t{R} * K * I * 4ULL), d_raw(std::uint64_t{R} * K * L * 4ULL), d_out(std::uint64_t{R} * L * 4ULL);
    Buffer d_status(4);

    a8::Int4G128Fp32RefBindings ref_b;
    ref_b.input = d_in.p;
    ref_b.gate = static_cast<const std::uint8_t*>(d_gate.p);
    ref_b.up = static_cast<const std::uint8_t*>(d_up.p);
    ref_b.down = static_cast<const std::uint8_t*>(d_down.p);
    ref_b.routes = static_cast<const std::uint32_t*>(d_ids.p);
    ref_b.route_weights = static_cast<const float*>(d_rw.p);
    ref_b.act_scratch = static_cast<float*>(d_act.p);
    ref_b.rawdots = static_cast<float*>(d_raw.p);
    ref_b.combined = static_cast<float*>(d_out.p);
    ref_b.status = static_cast<std::uint32_t*>(d_status.p);

    a8::enqueue_int4_g128_fp32_reference({L, I, E, K, R}, input_kind, swiglu_limit, ref_b, s);
    hip_ok(hipStreamSynchronize(s), "fp32 ref sync");

    std::uint32_t status = 0;
    std::memcpy(&status, d_status.host_bytes().data(), 4);
    expect(status == 0U, "fp32 ref status == 0");

    const auto gpu_out = d_out.host_floats();
    std::size_t bit_diff = 0;
    float max_abs = 0.0F;
    for (std::size_t idx = 0; idx < host_out.size(); ++idx) {
        if (std::bit_cast<std::uint32_t>(host_out[idx]) != std::bit_cast<std::uint32_t>(gpu_out[idx])) ++bit_diff;
        max_abs = std::max(max_abs, std::fabs(host_out[idx] - gpu_out[idx]));
    }
    const std::string tag = "FP32 ref L=" + std::to_string(L) + " I=" + std::to_string(I) +
                            " K=" + std::to_string(K) + " R=" + std::to_string(R) +
                            (input_kind == a8::InputKind::bf16 ? " bf16" : " fp32") +
                            (std::isfinite(swiglu_limit) ? " clamped" : " unclamped");
    expect(bit_diff == 0U, tag + ": bitwise match with host project_routed_experts (diff=" +
                               std::to_string(bit_diff) + ", max_abs=" + std::to_string(max_abs) + ")");
    std::cout << tag << ": 0 ULP bitwise match (" << host_out.size() << " floats)\n";
}

void test_c1_oracle_and_accuracy(std::uint32_t L, std::uint32_t I, std::uint32_t E, std::uint32_t K,
                                 float swiglu_limit, a8::InputKind input_kind, std::mt19937& rng, hipStream_t s) {
    const auto gate_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
    const auto up_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
    const auto down_h = make_g128_matrix(std::size_t{E} * L, I, rng, true);

    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> x_f32(L);
    for (float& v : x_f32) v = nd(rng);
    const auto x_bf16 = to_bf16(x_f32);
    const auto q_in = (input_kind == a8::InputKind::bf16) ? a8::quantize_bf16(x_bf16) : a8::quantize_f32(x_f32);

    std::vector<std::uint32_t> ids(K);
    for (std::uint32_t k = 0; k < K; ++k) ids[k] = (k * 3U + 1U) % E;

    Buffer d_in(input_kind == a8::InputKind::bf16 ? x_bf16.size() * 2ULL : x_f32.size() * 4ULL);
    if (input_kind == a8::InputKind::bf16) d_in.upload(x_bf16.data(), d_in.bytes);
    else d_in.upload(x_f32.data(), d_in.bytes);
    Buffer d_gate(gate_h.size()), d_up(up_h.size()), d_down(down_h.size());
    d_gate.upload(gate_h.data(), gate_h.size());
    d_up.upload(up_h.data(), up_h.size());
    d_down.upload(down_h.data(), down_h.size());
    Buffer d_ids(K * 4ULL);
    d_ids.upload(ids.data(), d_ids.bytes);
    Buffer d_codes(L), d_deltas((L / 32U) * 4ULL), d_sums((L / 32U) * 4ULL), d_status(4);
    Buffer d_out(std::uint64_t{K} * 2U * I * 4ULL);
    Buffer d_dcodes(std::uint64_t{K} * I), d_ddeltas(std::uint64_t{K} * (I / 32U) * 4ULL),
        d_dsums(std::uint64_t{K} * (I / 32U) * 4ULL), d_raw(std::uint64_t{K} * L * 4ULL), d_dstatus(4);

    a8::Request rq;
    rq.enabled = true;
    rq.gate_operand = a8::WeightOperand::int4_g128;
    rq.up_operand = a8::WeightOperand::int4_g128;
    rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
    rq.input = input_kind;
    rq.shape = {L, I, E, K, 1U};
    const a8::Bindings pb{d_in.all(), d_gate.all(), d_up.all(), d_ids.all(), d_codes.all(),
                          d_deltas.all(), d_sums.all(), d_status.all(), d_out.all()};
    a8::enqueue_probe(rq, pb, s);
    hip_ok(hipStreamSynchronize(s), "c1 probe sync");

    const auto gpu_gu = d_out.host_floats();
    const std::size_t gu_stride = g128::row_block_bytes(L);
    std::size_t gu_bit_diff = 0;
    for (std::uint32_t k = 0; k < K; ++k) {
        const std::uint32_t e = ids[k];
        for (std::uint32_t row = 0; row < I; ++row) {
            const auto* gp = reinterpret_cast<const std::byte*>(gate_h.data() + (std::size_t{e} * I + row) * gu_stride);
            const auto* up = reinterpret_cast<const std::byte*>(up_h.data() + (std::size_t{e} * I + row) * gu_stride);
            const float ref_g = a8::evaluate_int4_g128_row({gp, gu_stride}, q_in);
            const float ref_u = a8::evaluate_int4_g128_row({up, gu_stride}, q_in);
            const float got_g = gpu_gu[(std::size_t{k} * 2U + 0U) * I + row];
            const float got_u = gpu_gu[(std::size_t{k} * 2U + 1U) * I + row];
            if (std::bit_cast<std::uint32_t>(ref_g) != std::bit_cast<std::uint32_t>(got_g)) ++gu_bit_diff;
            if (std::bit_cast<std::uint32_t>(ref_u) != std::bit_cast<std::uint32_t>(got_u)) ++gu_bit_diff;
        }
    }

    a8::DownRequest dq;
    dq.enabled = true;
    dq.weight_operand = a8::WeightOperand::int4_g128;
    dq.approved_numerical_identity = a8::down_numerical_identity(a8::WeightOperand::int4_g128);
    dq.shape = {L, I, E, K};
    dq.swiglu_limit = swiglu_limit;
    const a8::DownBindings db{d_out.all(), d_down.all(), d_ids.all(), d_dcodes.all(),
                              d_ddeltas.all(), d_dsums.all(), d_raw.all(), d_dstatus.all(), {0, 0}};
    a8::enqueue_down_activation_quantize(dq, db, s);
    a8::enqueue_down_rawdots(dq, db, s);
    hip_ok(hipStreamSynchronize(s), "c1 down sync");

    const auto gpu_raw = d_raw.host_floats();
    const auto dcodes_h = d_dcodes.host_bytes();
    const auto ddeltas_h = d_ddeltas.host_floats();
    const auto dsums_raw = d_dsums.host_bytes();
    std::vector<std::int32_t> dsums_h(dsums_raw.size() / sizeof(std::int32_t));
    std::memcpy(dsums_h.data(), dsums_raw.data(), dsums_raw.size());

    const std::size_t dn_stride = g128::row_block_bytes(I);
    std::size_t dn_bit_diff = 0;
    for (std::uint32_t k = 0; k < K; ++k) {
        const std::uint32_t e = ids[k];
        a8::QuantizedRow q_act;
        q_act.codes.resize(I);
        std::memcpy(q_act.codes.data(), dcodes_h.data() + std::size_t{k} * I, I);
        q_act.deltas.assign(ddeltas_h.begin() + std::ptrdiff_t(k * (I / 32U)),
                            ddeltas_h.begin() + std::ptrdiff_t((k + 1U) * (I / 32U)));
        q_act.sums.assign(dsums_h.begin() + std::ptrdiff_t(k * (I / 32U)),
                          dsums_h.begin() + std::ptrdiff_t((k + 1U) * (I / 32U)));
        for (std::uint32_t row = 0; row < L; ++row) {
            const auto* dp = reinterpret_cast<const std::byte*>(down_h.data() + (std::size_t{e} * L + row) * dn_stride);
            const float ref_y = a8::evaluate_down_row({dp, dn_stride}, q_act, a8::WeightOperand::int4_g128);
            const float got_y = gpu_raw[std::size_t{k} * L + row];
            if (std::bit_cast<std::uint32_t>(ref_y) != std::bit_cast<std::uint32_t>(got_y)) ++dn_bit_diff;
        }
    }

    // Also compare A8 rawdots against slow FP32 BASE reference rawdots (cosine similarity check).
    Buffer ref_act(std::uint64_t{K} * I * 4ULL), ref_raw(std::uint64_t{K} * L * 4ULL), ref_status(4);
    a8::Int4G128Fp32RefBindings ref_b;
    ref_b.input = d_in.p;
    ref_b.gate = static_cast<const std::uint8_t*>(d_gate.p);
    ref_b.up = static_cast<const std::uint8_t*>(d_up.p);
    ref_b.down = static_cast<const std::uint8_t*>(d_down.p);
    ref_b.routes = static_cast<const std::uint32_t*>(d_ids.p);
    ref_b.act_scratch = static_cast<float*>(ref_act.p);
    ref_b.rawdots = static_cast<float*>(ref_raw.p);
    ref_b.status = static_cast<std::uint32_t*>(ref_status.p);
    a8::enqueue_int4_g128_fp32_reference({L, I, E, K, 1U}, input_kind, swiglu_limit, ref_b, s);
    hip_ok(hipStreamSynchronize(s), "c1 ref sync");
    const auto base_raw = ref_raw.host_floats();
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t idx = 0; idx < base_raw.size(); ++idx) {
        dot += double(base_raw[idx]) * double(gpu_raw[idx]);
        na += double(base_raw[idx]) * double(base_raw[idx]);
        nb += double(gpu_raw[idx]) * double(gpu_raw[idx]);
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);

    const std::string tag = "C1 oracle L=" + std::to_string(L) + " I=" + std::to_string(I) + " K=" + std::to_string(K);
    expect(gu_bit_diff == 0U, tag + ": gate/up bitwise == CPU oracle (diff=" + std::to_string(gu_bit_diff) + ")");
    expect(dn_bit_diff == 0U, tag + ": down bitwise == CPU oracle (diff=" + std::to_string(dn_bit_diff) + ")");
    expect(cos_sim > 0.999, tag + ": A8 vs FP32 BASE cosine > 0.999 (got " + std::to_string(cos_sim) + ")");
    std::cout << tag << ": gate/up & down 0 ULP vs CPU oracle, cosine vs FP32 BASE = " << cos_sim << "\n";
}

struct UnionPath {
    Buffer input, routes, codes, deltas, sums, status, output, dcodes, ddeltas, dsums, rawdots, dstatus;
    UnionPath(std::uint32_t R, std::uint32_t L, std::uint32_t I, std::uint32_t K)
        : input(std::uint64_t{R} * L * 4ULL), routes(std::uint64_t{R} * K * 4ULL),
          codes(std::uint64_t{R} * L), deltas(std::uint64_t{R} * (L / 32U) * 4ULL),
          sums(std::uint64_t{R} * (L / 32U) * 4ULL), status(4),
          output(std::uint64_t{R} * K * 2ULL * I * 4U), dcodes(std::uint64_t{R} * K * I),
          ddeltas(std::uint64_t{R} * K * (I / 32U) * 4ULL), dsums(std::uint64_t{R} * K * (I / 32U) * 4ULL),
          rawdots(std::uint64_t{R} * K * L * 4ULL), dstatus(4) {}
};

void test_union_vs_c1(std::uint32_t L, std::uint32_t I, std::uint32_t E, std::uint32_t K, std::uint32_t R,
                      const Buffer& d_gate, const Buffer& d_up, const Buffer& d_down,
                      a8::UnionPlanLayout layout, std::mt19937& rng, hipStream_t s) {
    const bool compact = layout == a8::UnionPlanLayout::compact;
    std::vector<std::uint32_t> ids(std::size_t{R} * K);
    for (std::uint32_t r = 0; r < R; ++r)
        for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = (k * 5U + r * 3U) % E;
    std::vector<float> x(std::size_t{R} * L);
    std::normal_distribution<float> nd(0.0F, 1.3F);
    for (float& v : x) v = nd(rng);

    UnionPath c1(R, L, I, K), un(R, L, I, K);
    for (UnionPath* p : {&c1, &un}) {
        p->input.upload(x.data(), p->input.bytes);
        p->routes.upload(ids.data(), p->routes.bytes);
    }
    Buffer plan(compact ? a8::compact_union_plan_bytes(R, K, E) : eu::plan_bytes);

    auto mk_rq = [&](std::uint32_t rows) {
        a8::Request rq;
        rq.enabled = true;
        rq.gate_operand = a8::WeightOperand::int4_g128;
        rq.up_operand = a8::WeightOperand::int4_g128;
        rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
        rq.input = a8::InputKind::fp32;
        rq.shape = {L, I, E, K, rows};
        return rq;
    };
    a8::DownRequest dq;
    dq.enabled = true;
    dq.weight_operand = a8::WeightOperand::int4_g128;
    dq.approved_numerical_identity = a8::down_numerical_identity(a8::WeightOperand::int4_g128);
    dq.shape = {L, I, E, K};
    dq.swiglu_limit = 10.0F;

    for (std::uint32_t r = 0; r < R; ++r) {
        const a8::Bindings b{c1.input.row(r, R), d_gate.all(), d_up.all(), c1.routes.row(r, R), c1.codes.row(r, R),
                             c1.deltas.row(r, R), c1.sums.row(r, R), c1.status.all(), c1.output.row(r, R)};
        a8::enqueue_probe(mk_rq(1U), b, s);
        const a8::DownBindings db{c1.output.row(r, R), d_down.all(), c1.routes.row(r, R), c1.dcodes.row(r, R),
                                  c1.ddeltas.row(r, R), c1.dsums.row(r, R), c1.rawdots.row(r, R), c1.dstatus.all(), {0, 0}};
        a8::enqueue_down_activation_quantize(dq, db, s);
        a8::enqueue_down_rawdots(dq, db, s);
    }
    const a8::Bindings ub{un.input.all(), d_gate.all(), d_up.all(), un.routes.all(), un.codes.all(), un.deltas.all(),
                          un.sums.all(), un.status.all(), un.output.all()};
    a8::enqueue_probe_union(mk_rq(R), ub, plan.all(), s, layout);
    const a8::DownBindings udb{un.output.all(), d_down.all(), un.routes.all(), un.dcodes.all(), un.ddeltas.all(),
                               un.dsums.all(), un.rawdots.all(), un.dstatus.all(), {0, 0}};
    a8::enqueue_down_activation_quantize_union(dq, udb, R, plan.all(), s, layout);
    a8::enqueue_down_rawdots_union(dq, udb, R, plan.all(), s, layout);
    hip_ok(hipStreamSynchronize(s), "union sync");

    const std::string tag = (compact ? "union-compact R=" : "union-mask R=") + std::to_string(R);
    const std::pair<const Buffer*, const Buffer*> pairs[] = {
        {&c1.codes, &un.codes}, {&c1.deltas, &un.deltas}, {&c1.sums, &un.sums}, {&c1.output, &un.output},
        {&c1.dcodes, &un.dcodes}, {&c1.ddeltas, &un.ddeltas}, {&c1.dsums, &un.dsums}, {&c1.rawdots, &un.rawdots}};
    const char* names[] = {"codes", "deltas", "sums", "intermediates", "down_codes", "down_deltas", "down_sums", "rawdots"};
    for (int i = 0; i < 8; ++i) {
        expect(pairs[i].first->host_bytes() == pairs[i].second->host_bytes(), tag + ": " + names[i] + " bitwise == R x C1");
    }
    std::cout << tag << ": all 8 buffers bitwise == R x C1\n";
}

void test_prefill_vs_c1(std::uint32_t L, std::uint32_t I, std::uint32_t E, std::uint32_t K, std::uint32_t R,
                        const Buffer& d_gate, const Buffer& d_up, const Buffer& d_down,
                        std::mt19937& rng, hipStream_t s) {
    kr::reserve_prefill_pools(std::max(R, (R * K + 9U) / 10U));
    std::vector<float> x_f32(std::size_t{R} * L);
    std::normal_distribution<float> nd(0.0F, 1.1F);
    for (float& v : x_f32) v = nd(rng);
    const auto x_bf16 = to_bf16(x_f32);

    std::vector<std::uint32_t> ids(std::size_t{R} * K);
    std::vector<float> rw(std::size_t{R} * K, 1.0F / static_cast<float>(K));
    for (std::uint32_t r = 0; r < R; ++r)
        for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = (k * 5U + r * 3U) % E;

    // Run C1 single-row baseline for R rows.
    Buffer c_in(x_bf16.size() * 2ULL);
    c_in.upload(x_bf16.data(), c_in.bytes);
    Buffer c_ids(ids.size() * 4ULL);
    c_ids.upload(ids.data(), c_ids.bytes);
    Buffer c_codes(std::uint64_t{R} * L), c_deltas(std::uint64_t{R} * (L / 32U) * 4ULL),
        c_sums(std::uint64_t{R} * (L / 32U) * 4ULL), c_status(4),
        c_out(std::uint64_t{R} * K * 2ULL * I * 4ULL), c_dcodes(std::uint64_t{R} * K * I),
        c_ddeltas(std::uint64_t{R} * K * (I / 32U) * 4ULL), c_dsums(std::uint64_t{R} * K * (I / 32U) * 4ULL),
        c_raw(std::uint64_t{R} * K * L * 4ULL), c_dstatus(4);

    a8::Request rq;
    rq.enabled = true;
    rq.gate_operand = a8::WeightOperand::int4_g128;
    rq.up_operand = a8::WeightOperand::int4_g128;
    rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
    rq.input = a8::InputKind::bf16;
    rq.shape = {L, I, E, K, 1U};
    rq.swiglu_limit = 10.0F;
    a8::DownRequest dq;
    dq.enabled = true;
    dq.weight_operand = a8::WeightOperand::int4_g128;
    dq.approved_numerical_identity = a8::down_numerical_identity(a8::WeightOperand::int4_g128);
    dq.shape = {L, I, E, K};
    dq.swiglu_limit = 10.0F;
    for (std::uint32_t r = 0; r < R; ++r) {
        const a8::Bindings pb{c_in.row(r, R), d_gate.all(), d_up.all(), c_ids.row(r, R), c_codes.row(r, R),
                              c_deltas.row(r, R), c_sums.row(r, R), c_status.all(), c_out.row(r, R)};
        a8::enqueue_probe(rq, pb, s);
        const a8::DownBindings db{c_out.row(r, R), d_down.all(), c_ids.row(r, R), c_dcodes.row(r, R),
                                  c_ddeltas.row(r, R), c_dsums.row(r, R), c_raw.row(r, R), c_dstatus.all(), {0, 0}};
        a8::enqueue_down_activation_quantize(dq, db, s);
        a8::enqueue_down_rawdots(dq, db, s);
    }
    hip_ok(hipStreamSynchronize(s), "prefill baseline c1 sync");
    const auto c1_raw_bytes = c_raw.host_bytes();
    const auto c1_raw_f32 = c_raw.host_floats();

    const auto lay = strix::q51_known_rows::scratch_layout(R, E, K, true);
    Buffer p_rw(rw.size() * 4ULL);
    p_rw.upload(rw.data(), p_rw.bytes);
    Buffer p_codes(std::uint64_t{R} * L), p_deltas(std::uint64_t{R} * (L / 32U) * 4ULL),
        p_sums(std::uint64_t{R} * (L / 32U) * 4ULL), p_status(std::uint64_t{R} * 4ULL),
        p_out(std::uint64_t{R} * K * 2ULL * I * 4ULL), p_clear(std::uint64_t{R} * L * 4ULL),
        p_dcodes(std::uint64_t{R} * K * I), p_ddeltas(std::uint64_t{R} * K * (I / 32U) * 4ULL),
        p_dsums(std::uint64_t{R} * K * (I / 32U) * 4ULL), p_raw(std::uint64_t{R} * K * L * 4ULL),
        p_compact(std::uint64_t{R} * strix::moe_route_row_bytes(L, K, true)), p_csr(lay.bytes);

    auto run_form = [&](int form, bool rawdots_bf16, bool route_bf16, const std::string& label, bool null_output = false) {
        hip_ok(hipMemsetAsync(p_raw.p, 0, p_raw.bytes, s), "clear p_raw");
        hip_ok(hipMemsetAsync(p_compact.p, 0, p_compact.bytes, s), "clear p_compact");
        kr::PrefillRows v;
        v.input = {c_in.p, L * 2ULL};
        v.routes = {static_cast<const unsigned*>(c_ids.p), K * 4ULL};
        v.route_weights = {static_cast<const float*>(p_rw.p), K * 4ULL};
        v.codes = {static_cast<signed char*>(p_codes.p), L};
        v.deltas = {static_cast<float*>(p_deltas.p), (L / 32U) * 4ULL};
        v.sums = {static_cast<int*>(p_sums.p), (L / 32U) * 4ULL};
        v.status = {static_cast<unsigned*>(p_status.p), 4ULL};
        v.output = null_output ? kr::StridedRows<float>{nullptr, 0U}
                               : kr::StridedRows<float>{static_cast<float*>(p_out.p), K * 2ULL * I * 4ULL};
        v.clear = {static_cast<float*>(p_clear.p), L * 4ULL};
        v.down_codes = {static_cast<signed char*>(p_dcodes.p), K * I};
        v.down_deltas = {static_cast<float*>(p_ddeltas.p), K * (I / 32U) * 4ULL};
        v.down_sums = {static_cast<int*>(p_dsums.p), K * (I / 32U) * 4ULL};
        v.route_bf16 = route_bf16;
        v.rawdots_bf16 = rawdots_bf16;
        v.rawdots = {route_bf16 ? static_cast<float*>(p_compact.p) : static_cast<float*>(p_raw.p),
                     strix::moe_route_row_bytes(L, K, route_bf16)};
        auto* csr_base = static_cast<std::uint8_t*>(p_csr.p);
        auto ptr = [&](std::uint64_t off) { return reinterpret_cast<unsigned*>(csr_base + off); };
        v.csr = {ptr(lay.header), ptr(lay.offsets), ptr(lay.touched), ptr(lay.rows), ptr(lay.slots),
                 ptr(lay.batch_experts), ptr(lay.batch_begins)};

        a8::Request prq = rq;
        prq.shape.logical_rows = R;
        kr::enqueue_prefill(prq, v, R, L, static_cast<const unsigned char*>(d_gate.p),
                            static_cast<const unsigned char*>(d_up.p), a8::WeightOperand::int4_g128,
                            static_cast<const unsigned char*>(d_down.p), s, form);
        hip_ok(hipStreamSynchronize(s), "prefill sync");

        const auto st_bytes = p_status.host_bytes();
        std::uint32_t st_or = 0;
        for (std::uint32_t r = 0; r < R; ++r) {
            std::uint32_t w = 0;
            std::memcpy(&w, st_bytes.data() + r * 4U, 4);
            st_or |= w;
        }
        expect(st_or == 0U, label + ": status == 0");
        if (!rawdots_bf16 && !route_bf16) {
            expect(p_raw.host_bytes() == c1_raw_bytes, label + ": rawdots bitwise == R x C1");
        } else if (rawdots_bf16) {
            const auto got = p_raw.host_floats();
            std::size_t diff = 0;
            for (std::size_t idx = 0; idx < c1_raw_f32.size(); ++idx) {
                if (std::bit_cast<std::uint32_t>(bf16_round_f32(c1_raw_f32[idx])) != std::bit_cast<std::uint32_t>(got[idx]))
                    ++diff;
            }
            expect(diff == 0U, label + ": rawdots_bf16 bitwise == bf16(C1)");
        } else {
            const auto got_bytes = p_compact.host_bytes();
            std::size_t diff = 0;
            const std::size_t row_stride = strix::moe_route_row_bytes(L, K, true);
            for (std::uint32_t r = 0; r < R; ++r) {
                for (std::size_t idx = 0; idx < std::size_t{K} * L; ++idx) {
                    std::uint16_t got_h = 0;
                    std::memcpy(&got_h, got_bytes.data() + r * row_stride + idx * 2U, 2);
                    if (got_h != bf16_rne_bits(c1_raw_f32[std::size_t{r} * K * L + idx])) ++diff;
                }
            }
            expect(diff == 0U, label + ": route_bf16 bitwise == bf16(C1)");
        }
        std::cout << label << ": PASS\n";
    };

    const std::string pfx = "prefill L=" + std::to_string(L) + " I=" + std::to_string(I) + " R=" + std::to_string(R);
    run_form(a8::int4_g128_a8_prefill_form, false, false, pfx + " wmma(71) f32");
    run_form(a8::int4_g128_a8_prefill_form, false, true, pfx + " wmma(71) route_bf16 null_out", true);
    run_form(1, true, false, pfx + " wmma(1) rawdots_bf16");
    run_form(-1, false, true, pfx + " wmma(-1) route_bf16");
    run_form(0, false, false, pfx + " dot4(0) f32", true);
    run_form(0, true, false, pfx + " dot4(0) rawdots_bf16");
}

void run_bench(hipStream_t s) {
    constexpr std::uint32_t L = 1536, I = 1536, E = 128, K = 16;
    std::mt19937 rng(7777U);
    const auto gate_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
    const auto up_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
    const auto down_h = make_g128_matrix(std::size_t{E} * L, I, rng, true);
    Buffer d_gate(gate_h.size()), d_up(up_h.size()), d_down(down_h.size());
    d_gate.upload(gate_h.data(), gate_h.size());
    d_up.upload(up_h.data(), up_h.size());
    d_down.upload(down_h.data(), down_h.size());

    hipEvent_t t0{}, t1{};
    hip_ok(hipEventCreate(&t0), "ev0");
    hip_ok(hipEventCreate(&t1), "ev1");
    auto time_ms = [&](int warmup, int iters, auto&& fn) {
        for (int i = 0; i < warmup; ++i) fn();
        hip_ok(hipStreamSynchronize(s), "warmup sync");
        hip_ok(hipEventRecord(t0, s), "rec0");
        for (int i = 0; i < iters; ++i) fn();
        hip_ok(hipEventRecord(t1, s), "rec1");
        hip_ok(hipEventSynchronize(t1), "t1 sync");
        float ms = 0.0F;
        hip_ok(hipEventElapsedTime(&ms, t0, t1), "elapsed");
        return ms / static_cast<float>(iters);
    };

    // 1. C1 single-row decode
    {
        UnionPath p(1U, L, I, K);
        std::vector<std::uint32_t> ids(K);
        for (std::uint32_t k = 0; k < K; ++k) ids[k] = k * 7U % E;
        p.routes.upload(ids.data(), p.routes.bytes);
        a8::Request rq;
        rq.enabled = true;
        rq.gate_operand = a8::WeightOperand::int4_g128;
        rq.up_operand = a8::WeightOperand::int4_g128;
        rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
        rq.input = a8::InputKind::fp32;
        rq.shape = {L, I, E, K, 1U};
        a8::DownRequest dq;
        dq.enabled = true;
        dq.weight_operand = a8::WeightOperand::int4_g128;
        dq.approved_numerical_identity = a8::down_numerical_identity(a8::WeightOperand::int4_g128);
        dq.shape = {L, I, E, K};
        dq.swiglu_limit = 10.0F;
        const a8::Bindings pb{p.input.all(), d_gate.all(), d_up.all(), p.routes.all(), p.codes.all(),
                              p.deltas.all(), p.sums.all(), p.status.all(), p.output.all()};
        const a8::DownBindings db{p.output.all(), d_down.all(), p.routes.all(), p.dcodes.all(),
                                  p.ddeltas.all(), p.dsums.all(), p.rawdots.all(), p.dstatus.all(), {0, 0}};
        const float ms = time_ms(5, 50, [&] {
            a8::enqueue_probe(rq, pb, s);
            a8::enqueue_down_activation_quantize(dq, db, s);
            a8::enqueue_down_rawdots(dq, db, s);
        });
        const double weight_mb = double(K) * 3.0 * double(I) * double(g128::row_block_bytes(L)) / 1e6;
        std::printf("BENCH C1 decode R=1 (L=%u I=%u K=%u): %.3f ms (%.1f GB/s weights)\n",
                    L, I, K, ms, weight_mb / ms);
    }

    // 2. Union rows R=8 (compact)
    {
        constexpr std::uint32_t R = 8U;
        UnionPath p(R, L, I, K);
        std::vector<std::uint32_t> ids(std::size_t{R} * K);
        for (std::uint32_t r = 0; r < R; ++r)
            for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = (k * 5U + r * 3U) % E;
        p.routes.upload(ids.data(), p.routes.bytes);
        Buffer plan(a8::compact_union_plan_bytes(R, K, E));
        a8::Request rq;
        rq.enabled = true;
        rq.gate_operand = a8::WeightOperand::int4_g128;
        rq.up_operand = a8::WeightOperand::int4_g128;
        rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
        rq.input = a8::InputKind::fp32;
        rq.shape = {L, I, E, K, R};
        a8::DownRequest dq;
        dq.enabled = true;
        dq.weight_operand = a8::WeightOperand::int4_g128;
        dq.approved_numerical_identity = a8::down_numerical_identity(a8::WeightOperand::int4_g128);
        dq.shape = {L, I, E, K};
        dq.swiglu_limit = 10.0F;
        const a8::Bindings ub{p.input.all(), d_gate.all(), d_up.all(), p.routes.all(), p.codes.all(),
                              p.deltas.all(), p.sums.all(), p.status.all(), p.output.all()};
        const a8::DownBindings udb{p.output.all(), d_down.all(), p.routes.all(), p.dcodes.all(),
                                   p.ddeltas.all(), p.dsums.all(), p.rawdots.all(), p.dstatus.all(), {0, 0}};
        const float ms = time_ms(5, 30, [&] {
            a8::enqueue_probe_union(rq, ub, plan.all(), s, a8::UnionPlanLayout::compact);
            a8::enqueue_down_activation_quantize_union(dq, udb, R, plan.all(), s, a8::UnionPlanLayout::compact);
            a8::enqueue_down_rawdots_union(dq, udb, R, plan.all(), s, a8::UnionPlanLayout::compact);
        });
        std::printf("BENCH Union compact R=%u (L=%u I=%u K=%u): %.3f ms (%.3f ms/row)\n", R, L, I, K, ms, ms / R);
    }

    // 3. Grouped prefill R=128 (WMMA vs dot4)
    {
        constexpr std::uint32_t R = 128U;
        kr::reserve_prefill_pools(std::max(R, (R * K + 9U) / 10U));
        const auto lay = strix::q51_known_rows::scratch_layout(R, E, K, true);
        Buffer p_in(std::uint64_t{R} * L * 2ULL), p_ids(std::uint64_t{R} * K * 4ULL), p_rw(std::uint64_t{R} * K * 4ULL);
        std::vector<std::uint32_t> ids(std::size_t{R} * K);
        for (std::uint32_t r = 0; r < R; ++r)
            for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = (k * 5U + r * 3U) % E;
        p_ids.upload(ids.data(), p_ids.bytes);
        Buffer p_codes(std::uint64_t{R} * L), p_deltas(std::uint64_t{R} * (L / 32U) * 4ULL),
            p_sums(std::uint64_t{R} * (L / 32U) * 4ULL), p_status(std::uint64_t{R} * 4ULL),
            p_out(std::uint64_t{R} * K * 2ULL * I * 4ULL), p_clear(std::uint64_t{R} * L * 4ULL),
            p_dcodes(std::uint64_t{R} * K * I), p_ddeltas(std::uint64_t{R} * K * (I / 32U) * 4ULL),
            p_dsums(std::uint64_t{R} * K * (I / 32U) * 4ULL), p_raw(std::uint64_t{R} * K * L * 4ULL),
            p_csr(lay.bytes);
        kr::PrefillRows v;
        v.input = {p_in.p, L * 2ULL};
        v.routes = {static_cast<const unsigned*>(p_ids.p), K * 4ULL};
        v.route_weights = {static_cast<const float*>(p_rw.p), K * 4ULL};
        v.codes = {static_cast<signed char*>(p_codes.p), L};
        v.deltas = {static_cast<float*>(p_deltas.p), (L / 32U) * 4ULL};
        v.sums = {static_cast<int*>(p_sums.p), (L / 32U) * 4ULL};
        v.status = {static_cast<unsigned*>(p_status.p), 4ULL};
        v.output = {static_cast<float*>(p_out.p), K * 2ULL * I * 4ULL};
        v.clear = {static_cast<float*>(p_clear.p), L * 4ULL};
        v.down_codes = {static_cast<signed char*>(p_dcodes.p), K * I};
        v.down_deltas = {static_cast<float*>(p_ddeltas.p), K * (I / 32U) * 4ULL};
        v.down_sums = {static_cast<int*>(p_dsums.p), K * (I / 32U) * 4ULL};
        v.rawdots = {static_cast<float*>(p_raw.p), K * L * 4ULL};
        auto* csr_base = static_cast<std::uint8_t*>(p_csr.p);
        auto ptr = [&](std::uint64_t off) { return reinterpret_cast<unsigned*>(csr_base + off); };
        v.csr = {ptr(lay.header), ptr(lay.offsets), ptr(lay.touched), ptr(lay.rows), ptr(lay.slots),
                 ptr(lay.batch_experts), ptr(lay.batch_begins)};
        a8::Request rq;
        rq.enabled = true;
        rq.gate_operand = a8::WeightOperand::int4_g128;
        rq.up_operand = a8::WeightOperand::int4_g128;
        rq.input = a8::InputKind::bf16;
        rq.shape = {L, I, E, K, R};
        rq.swiglu_limit = 10.0F;
        for (int form : {1, 0}) {
            const float ms = time_ms(3, 20, [&] {
                kr::enqueue_prefill(rq, v, R, 0U, static_cast<const unsigned char*>(d_gate.p),
                                    static_cast<const unsigned char*>(d_up.p), a8::WeightOperand::int4_g128,
                                    static_cast<const unsigned char*>(d_down.p), s, form);
            });
            std::printf("BENCH Prefill %s R=%u (L=%u I=%u E=%u K=%u): %.3f ms (%.1f tok/s)\n",
                        form == 1 ? "WMMA" : "dot4", R, L, I, E, K, ms, 1000.0 * R / ms);
        }
    }

    // 4. Prefill lambda=64 regime (R=512, E=128, K=16 -> 64 tok/expert, matching Hy4.1-flash p2048 R=2048 E=512 K=16)
    {
        constexpr std::uint32_t R = 512U;
        std::vector<std::uint16_t> x_h(std::size_t{R} * L);
        std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
        for (auto& v : x_h) v = bf16_rne_bits(dist(rng));
        std::vector<std::uint32_t> ids(std::size_t{R} * K);
        std::vector<float> rw(std::size_t{R} * K, 1.0F / float(K));
        for (std::uint32_t r = 0; r < R; ++r) {
            std::vector<std::uint32_t> perm(E);
            std::iota(perm.begin(), perm.end(), 0U);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = perm[k];
        }
        const auto lay = strix::q51_known_rows::scratch_layout(R, E, K, true);
        Buffer p_in(x_h.size() * 2ULL), p_ids(ids.size() * 4ULL), p_rw(rw.size() * 4ULL),
            p_codes(std::size_t{R} * L), p_deltas(std::size_t{R} * (L / 32U) * 4ULL),
            p_sums(std::size_t{R} * (L / 32U) * 4ULL), p_status(std::size_t{R} * 4ULL),
            p_out(std::size_t{R} * K * 2ULL * I * 4ULL), p_clear(std::size_t{R} * L * 4ULL),
            p_dcodes(std::size_t{R} * K * I), p_ddeltas(std::size_t{R} * K * (I / 32U) * 4ULL),
            p_dsums(std::size_t{R} * K * (I / 32U) * 4ULL),
            p_compact(std::size_t{R} * strix::moe_route_row_bytes(L, K, true)), p_csr(lay.bytes);
        p_in.upload(x_h.data(), p_in.bytes);
        p_ids.upload(ids.data(), p_ids.bytes);
        p_rw.upload(rw.data(), p_rw.bytes);
        kr::PrefillRows v;
        v.input = {p_in.p, L * 2ULL};
        v.routes = {static_cast<const unsigned*>(p_ids.p), K * 4ULL};
        v.route_weights = {static_cast<const float*>(p_rw.p), K * 4ULL};
        v.codes = {static_cast<signed char*>(p_codes.p), L};
        v.deltas = {static_cast<float*>(p_deltas.p), (L / 32U) * 4ULL};
        v.sums = {static_cast<int*>(p_sums.p), (L / 32U) * 4ULL};
        v.status = {static_cast<unsigned*>(p_status.p), 4ULL};
        v.output = {static_cast<float*>(p_out.p), K * 2ULL * I * 4ULL};
        v.clear = {static_cast<float*>(p_clear.p), L * 4ULL};
        v.down_codes = {static_cast<signed char*>(p_dcodes.p), K * I};
        v.down_deltas = {static_cast<float*>(p_ddeltas.p), K * (I / 32U) * 4ULL};
        v.down_sums = {static_cast<int*>(p_dsums.p), K * (I / 32U) * 4ULL};
        v.route_bf16 = true;
        v.rawdots = {static_cast<float*>(p_compact.p), strix::moe_route_row_bytes(L, K, true)};
        auto* csr_base = static_cast<std::uint8_t*>(p_csr.p);
        auto ptr = [&](std::uint64_t off) { return reinterpret_cast<unsigned*>(csr_base + off); };
        v.csr = {ptr(lay.header), ptr(lay.offsets), ptr(lay.touched), ptr(lay.rows), ptr(lay.slots),
                 ptr(lay.batch_experts), ptr(lay.batch_begins)};
        a8::Request rq;
        rq.enabled = true;
        rq.gate_operand = a8::WeightOperand::int4_g128;
        rq.up_operand = a8::WeightOperand::int4_g128;
        rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
        rq.input = a8::InputKind::bf16;
        rq.shape = {L, I, E, K, R};
        rq.swiglu_limit = 10.0F;
        for (bool null_out : {false, true}) {
            v.output = null_out ? kr::StridedRows<float>{nullptr, 0U}
                                : kr::StridedRows<float>{static_cast<float*>(p_out.p), K * 2ULL * I * 4ULL};
            const float ms = time_ms(3, 15, [&] {
                kr::enqueue_prefill(rq, v, R, 0U, static_cast<const unsigned char*>(d_gate.p),
                                    static_cast<const unsigned char*>(d_up.p), a8::WeightOperand::int4_g128,
                                    static_cast<const unsigned char*>(d_down.p), s, a8::int4_g128_a8_prefill_form);
            });
            std::printf("BENCH Prefill WMMA lambda=64 R=%u null_out=%d (L=%u I=%u E=%u K=%u): %.3f ms (%.1f tok/s)\n",
                        R, null_out ? 1 : 0, L, I, E, K, ms, 1000.0 * R / ms);
        }
    }

    // 5. Full 1-layer Hy4.1-flash-INT4 geometry: E=512, R=2048, L=1536, I=1536, K=16 (1.925 GB weights, lambda=64)
    {
        constexpr std::uint32_t E5 = 512U, R5 = 2048U;
        const std::size_t mat_bytes = std::size_t{E5} * I * g128::row_block_bytes(L);
        Buffer g5(mat_bytes), u5(mat_bytes), d5(mat_bytes);
        // Tile the already-generated E=128 matrices 4x so setup takes <20 ms
        for (unsigned rep = 0; rep < 4U; ++rep) {
            const std::size_t off = std::size_t{rep} * gate_h.size();
            hip_ok(hipMemcpyAsync(static_cast<std::uint8_t*>(g5.p) + off, d_gate.p, gate_h.size(), hipMemcpyDeviceToDevice, s), "tile g5");
            hip_ok(hipMemcpyAsync(static_cast<std::uint8_t*>(u5.p) + off, d_up.p, up_h.size(), hipMemcpyDeviceToDevice, s), "tile u5");
            hip_ok(hipMemcpyAsync(static_cast<std::uint8_t*>(d5.p) + off, d_down.p, down_h.size(), hipMemcpyDeviceToDevice, s), "tile d5");
        }
        std::vector<std::uint16_t> x_h(std::size_t{R5} * L);
        std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
        for (auto& v : x_h) v = bf16_rne_bits(dist(rng));
        std::vector<std::uint32_t> ids(std::size_t{R5} * K);
        std::vector<float> rw(std::size_t{R5} * K, 1.0F / float(K));
        for (std::uint32_t r = 0; r < R5; ++r) {
            std::vector<std::uint32_t> perm(E5);
            std::iota(perm.begin(), perm.end(), 0U);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (std::uint32_t k = 0; k < K; ++k) ids[std::size_t{r} * K + k] = perm[k];
        }
        const auto lay = strix::q51_known_rows::scratch_layout(R5, E5, K, true);
        Buffer p_in(x_h.size() * 2ULL), p_ids(ids.size() * 4ULL), p_rw(rw.size() * 4ULL),
            p_codes(std::size_t{R5} * L), p_deltas(std::size_t{R5} * (L / 32U) * 4ULL),
            p_sums(std::size_t{R5} * (L / 32U) * 4ULL), p_status(std::size_t{R5} * 4ULL),
            p_clear(std::size_t{R5} * L * 4ULL),
            p_dcodes(std::size_t{R5} * K * I), p_ddeltas(std::size_t{R5} * K * (I / 32U) * 4ULL),
            p_dsums(std::size_t{R5} * K * (I / 32U) * 4ULL),
            p_compact(std::size_t{R5} * strix::moe_route_row_bytes(L, K, true)), p_csr(lay.bytes);
        p_in.upload(x_h.data(), p_in.bytes);
        p_ids.upload(ids.data(), p_ids.bytes);
        p_rw.upload(rw.data(), p_rw.bytes);
        kr::PrefillRows v;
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
        v.rawdots = {static_cast<float*>(p_compact.p), strix::moe_route_row_bytes(L, K, true)};
        auto* csr_base = static_cast<std::uint8_t*>(p_csr.p);
        auto ptr = [&](std::uint64_t off) { return reinterpret_cast<unsigned*>(csr_base + off); };
        v.csr = {ptr(lay.header), ptr(lay.offsets), ptr(lay.touched), ptr(lay.rows), ptr(lay.slots),
                 ptr(lay.batch_experts), ptr(lay.batch_begins)};
        a8::Request rq;
        rq.enabled = true;
        rq.gate_operand = a8::WeightOperand::int4_g128;
        rq.up_operand = a8::WeightOperand::int4_g128;
        rq.approved_numerical_identity = a8::numerical_identity_for_gate(a8::WeightOperand::int4_g128);
        rq.input = a8::InputKind::bf16;
        rq.shape = {L, I, E5, K, R5};
        rq.swiglu_limit = 10.0F;
        const float ms = time_ms(2, 6, [&] {
            kr::enqueue_prefill(rq, v, R5, 0U, static_cast<const unsigned char*>(g5.p),
                                static_cast<const unsigned char*>(u5.p), a8::WeightOperand::int4_g128,
                                static_cast<const unsigned char*>(d5.p), s, a8::int4_g128_a8_prefill_form);
        });
        std::printf("BENCH Prefill HY4-1L R=%u null_out=1 (L=%u I=%u E=%u K=%u): %.3f ms (41L=%.1f ms)\n",
                    R5, L, I, E5, K, ms, 41.0 * ms);
    }

    hip_ok(hipEventDestroy(t0), "ev0 destroy");
    hip_ok(hipEventDestroy(t1), "ev1 destroy");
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
        std::mt19937 rng(20261224U);

        test_contract_validation();
        test_known_rows_and_ref_refusals(s);

        // Slow FP32 Chunk<int4_g128> reference vs host project_routed_experts (exact_dequant)
        test_fp32_reference_vs_host(256, 256, 8, 4, 3, 10.0F, a8::InputKind::fp32, rng, s);
        test_fp32_reference_vs_host(256, 256, 8, 4, 2, strix::moe::kSwigluNoClamp, a8::InputKind::bf16, rng, s);
        test_fp32_reference_vs_host(128, 128, 4, 2, 2, 10.0F, a8::InputKind::fp32, rng, s);
        test_fp32_reference_vs_host(1536, 1536, 32, 16, 2, 10.0F, a8::InputKind::bf16, rng, s);

        // C1 A8 probe & down vs CPU oracle + cosine vs FP32 BASE reference
        test_c1_oracle_and_accuracy(128, 128, 4, 2, 10.0F, a8::InputKind::fp32, rng, s);
        test_c1_oracle_and_accuracy(384, 128, 8, 4, strix::moe::kSwigluNoClamp, a8::InputKind::bf16, rng, s);
        test_c1_oracle_and_accuracy(1536, 1536, 32, 16, 10.0F, a8::InputKind::fp32, rng, s);

        // Union rows & grouped prefill in Hy4.1-flash geometry (L=1536, I=1536, E=64, K=16)
        {
            constexpr std::uint32_t L = 1536, I = 1536, E = 64, K = 16;
            const auto gate_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
            const auto up_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
            const auto down_h = make_g128_matrix(std::size_t{E} * L, I, rng, true);
            Buffer d_gate(gate_h.size()), d_up(up_h.size()), d_down(down_h.size());
            d_gate.upload(gate_h.data(), gate_h.size());
            d_up.upload(up_h.data(), up_h.size());
            d_down.upload(down_h.data(), down_h.size());

            for (std::uint32_t R : {1U, 2U, 3U, 8U})
                test_union_vs_c1(L, I, E, K, R, d_gate, d_up, d_down, a8::UnionPlanLayout::row_mask, rng, s);
            for (std::uint32_t R : {2U, 8U, 32U})
                test_union_vs_c1(L, I, E, K, R, d_gate, d_up, d_down, a8::UnionPlanLayout::compact, rng, s);

            test_prefill_vs_c1(L, I, E, K, 16U, d_gate, d_up, d_down, rng, s);
            test_prefill_vs_c1(L, I, E, K, 32U, d_gate, d_up, d_down, rng, s);
            // Wide batch stress: R=256, E=64, K=16 -> lambda=64 rows/expert (spans sub_batches 1..4 & >64 splits)
            test_prefill_vs_c1(L, I, E, K, 256U, d_gate, d_up, d_down, rng, s);
        }

        // Odd 128-group prefill check (L=384, I=128) with wide batches (> 64 assignments/expert)
        {
            constexpr std::uint32_t L = 384, I = 128, E = 8, K = 4;
            const auto gate_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
            const auto up_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
            const auto down_h = make_g128_matrix(std::size_t{E} * L, I, rng, true);
            Buffer d_gate(gate_h.size()), d_up(up_h.size()), d_down(down_h.size());
            d_gate.upload(gate_h.data(), gate_h.size());
            d_up.upload(up_h.data(), up_h.size());
            d_down.upload(down_h.data(), down_h.size());
            test_prefill_vs_c1(L, I, E, K, 16U, d_gate, d_up, d_down, rng, s);
            test_prefill_vs_c1(L, I, E, K, 160U, d_gate, d_up, d_down, rng, s);
        }

        // Stage64 multi-K-phase & odd-group parity check (L=2048 -> 3 K-phases 6+6+4; I=384 -> 1 odd K-phase of 3)
        {
            constexpr std::uint32_t L = 2048, I = 384, E = 8, K = 4;
            const auto gate_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
            const auto up_h = make_g128_matrix(std::size_t{E} * I, L, rng, true);
            const auto down_h = make_g128_matrix(std::size_t{E} * L, I, rng, true);
            Buffer d_gate(gate_h.size()), d_up(up_h.size()), d_down(down_h.size());
            d_gate.upload(gate_h.data(), gate_h.size());
            d_up.upload(up_h.data(), up_h.size());
            d_down.upload(down_h.data(), down_h.size());
            test_prefill_vs_c1(L, I, E, K, 160U, d_gate, d_up, d_down, rng, s);
        }

        if (do_bench) run_bench(s);

        hip_ok(hipStreamDestroy(s), "stream destroy");
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " int4_g128 check(s) failed\n";
        return 1;
    }
    std::cout << "INT4 g128 MoE device tests: PASS\n";
    return 0;
}
