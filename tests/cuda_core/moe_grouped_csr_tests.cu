// Standalone CUDA unit & parity tests for strix::cuda::core::moe_grouped_csr:
//   1. Device CSR builder (single-CTA & multi-CTA) bit-exact vs CPU reference.
//   2. Grouped BF16 Tensor Core up_relu2 + down_f32 vs FP32 CPU reference
//      (micro shape, K-tail shape, and Cascade-3 30B non-128 intermediate=1856 / hidden=2688).
//   3. Grouped FP8 E4M3 Tensor Core up_relu2 + down_f32 vs FP8->FP32 CPU reference (BM=32 & BM=64).
//   4. Grouped NVFP4 (on-the-fly E2M1->E4M3 SMEM unpack) up_relu2 + down_f32 vs exact CPU reference.
//   5. Repeatability (bitwise determinism across back-to-back runs).

#include "cuda/core/moe_grouped_csr.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace devcsr = strix::cuda::core::moe_grouped_csr;

namespace {

void ck(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error at line ") + std::to_string(line) +
                                 " (" + expr + "): " + cudaGetErrorString(err));
    }
}
#define CK(x) ck((x), #x, __LINE__)

struct DevBuf {
    void* ptr = nullptr;
    explicit DevBuf(std::size_t bytes) {
        if (bytes > 0U) CK(cudaMalloc(&ptr, bytes));
    }
    ~DevBuf() {
        if (ptr) (void)cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <typename T>
    T* as() const noexcept {
        return static_cast<T*>(ptr);
    }
};

struct CpuCsr {
    std::vector<std::uint32_t> counts;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> sorted_tok_idx;
    std::vector<std::uint32_t> tok_to_sorted;
    std::vector<std::uint32_t> tile_experts;
    std::vector<std::uint32_t> tile_begins;
    std::uint32_t tile_count = 0U;
};

CpuCsr build_cpu_csr(const std::vector<std::uint32_t>& routes, std::uint32_t rows,
                     std::uint32_t top_k, std::uint32_t experts, std::uint32_t tile_m) {
    const std::uint32_t total = rows * top_k;
    CpuCsr out;
    out.counts.assign(experts, 0U);
    out.offsets.assign(experts + 1U, 0U);
    out.sorted_tok_idx.assign(total, 0U);
    out.tok_to_sorted.assign(total, 0U);
    for (std::uint32_t i = 0U; i < total; ++i) ++out.counts[routes[i]];
    for (std::uint32_t e = 0U; e < experts; ++e) out.offsets[e + 1U] = out.offsets[e] + out.counts[e];
    std::vector<std::uint32_t> cur = out.offsets;
    for (std::uint32_t r = 0U; r < rows; ++r) {
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            const std::uint32_t flat = r * top_k + k;
            const std::uint32_t e = routes[flat];
            const std::uint32_t pos = cur[e]++;
            out.sorted_tok_idx[pos] = r;
            out.tok_to_sorted[flat] = pos;
        }
    }
    for (std::uint32_t e = 0U; e < experts; ++e) {
        const std::uint32_t c = out.counts[e];
        const std::uint32_t nt = (c + tile_m - 1U) / tile_m;
        for (std::uint32_t b = 0U; b < nt; ++b) {
            out.tile_experts.push_back(e);
            out.tile_begins.push_back(out.offsets[e] + b * tile_m);
        }
    }
    out.tile_count = static_cast<std::uint32_t>(out.tile_experts.size());
    out.tile_begins.push_back(total);
    return out;
}

float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16_rn(x); }

std::uint8_t f32_to_e4m3(float x) {
    return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}
float e4m3_to_f32(std::uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(hr));
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0U; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

void test_csr(std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts, std::uint32_t tile_m, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::uint32_t> dist(0U, experts - 1U);
    const std::uint32_t total = rows * top_k;
    std::vector<std::uint32_t> routes(total);
    // Skewed routing so some experts are empty and some span multiple tiles.
    for (std::uint32_t r = 0U; r < rows; ++r) {
        for (std::uint32_t k = 0U; k < top_k; ++k) {
            std::uint32_t e = (r % 5U == 0U && k == 0U) ? 0U : dist(rng);
            if (experts > 3U && e == 2U) e = 3U;  // guarantee at least one empty expert
            routes[r * top_k + k] = e;
        }
    }

    const CpuCsr ref = build_cpu_csr(routes, rows, top_k, experts, tile_m);
    const std::size_t ws_bytes = devcsr::csr_workspace_bytes(rows, top_k, experts);
    DevBuf d_ws(ws_bytes);
    DevBuf d_routes(total * sizeof(std::uint32_t));
    DevBuf d_sorted_tok(total * sizeof(std::uint32_t));
    DevBuf d_tok_to_sorted(total * sizeof(std::uint32_t));
    CK(cudaMemcpy(d_routes.ptr, routes.data(), total * sizeof(std::uint32_t), cudaMemcpyHostToDevice));

    const devcsr::CsrPlan plan = devcsr::bind_csr_plan(
        d_ws.ptr, rows, top_k, experts, tile_m, d_sorted_tok.as<std::uint32_t>(), d_tok_to_sorted.as<std::uint32_t>());
    CK(devcsr::enqueue_build_csr(d_routes.as<std::uint32_t>(), rows, top_k, experts, plan));
    CK(cudaDeviceSynchronize());

    std::uint32_t h_tc = 0U;
    std::vector<std::uint32_t> h_counts(experts), h_offsets(experts + 1U), h_st(total), h_tts(total);
    CK(cudaMemcpy(&h_tc, plan.tile_count, sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_counts.data(), plan.counts, experts * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_offsets.data(), plan.offsets, (experts + 1U) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_st.data(), plan.sorted_tok_idx, total * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_tts.data(), plan.tok_to_sorted, total * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));

    if (h_tc != ref.tile_count) throw std::runtime_error("CSR tile_count mismatch");
    std::vector<std::uint32_t> h_te(h_tc), h_tb(h_tc + 1U);
    CK(cudaMemcpy(h_te.data(), plan.tile_experts, h_tc * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_tb.data(), plan.tile_begins, (h_tc + 1U) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));

    if (h_counts != ref.counts) throw std::runtime_error("CSR counts mismatch");
    if (h_offsets != ref.offsets) throw std::runtime_error("CSR offsets mismatch");
    if (h_st != ref.sorted_tok_idx) throw std::runtime_error("CSR sorted_tok_idx mismatch");
    if (h_tts != ref.tok_to_sorted) throw std::runtime_error("CSR tok_to_sorted mismatch");
    if (h_te != ref.tile_experts) throw std::runtime_error("CSR tile_experts mismatch");
    if (h_tb != ref.tile_begins) throw std::runtime_error("CSR tile_begins mismatch");
    std::printf("  PASS CSR(rows=%u, K=%u, E=%u, tile_m=%u): tile_count=%u exact\n",
                rows, top_k, experts, tile_m, h_tc);
}

void test_bf16(std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts,
               std::uint32_t H, std::uint32_t I, std::uint32_t tile_m, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fdist(-0.35f, 0.35f);
    std::uniform_int_distribution<std::uint32_t> edist(0U, experts - 1U);

    const std::uint32_t total = rows * top_k;
    std::vector<std::uint32_t> routes(total);
    for (auto& e : routes) e = edist(rng);
    const CpuCsr ref_csr = build_cpu_csr(routes, rows, top_k, experts, tile_m);

    const float w_scale_up = 1.0f / std::sqrt(static_cast<float>(H));
    const float w_scale_dn = 1.0f / std::sqrt(static_cast<float>(I));
    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(rows) * H);
    std::vector<__nv_bfloat16> h_up(static_cast<std::size_t>(experts) * I * H);
    std::vector<__nv_bfloat16> h_dn(static_cast<std::size_t>(experts) * H * I);
    for (auto& v : h_x) v = f32_to_bf16(fdist(rng));
    for (auto& v : h_up) v = f32_to_bf16(fdist(rng) * w_scale_up * 4.0f);
    for (auto& v : h_dn) v = f32_to_bf16(fdist(rng) * w_scale_dn * 4.0f);

    // GPU run
    DevBuf d_ws(devcsr::csr_workspace_bytes(rows, top_k, experts));
    DevBuf d_routes(total * sizeof(std::uint32_t));
    DevBuf d_st(total * sizeof(std::uint32_t));
    DevBuf d_tts(total * sizeof(std::uint32_t));
    DevBuf d_x(h_x.size() * sizeof(__nv_bfloat16));
    DevBuf d_up(h_up.size() * sizeof(__nv_bfloat16));
    DevBuf d_dn(h_dn.size() * sizeof(__nv_bfloat16));
    DevBuf d_act(static_cast<std::size_t>(total) * I * sizeof(__nv_bfloat16));
    DevBuf d_out(static_cast<std::size_t>(total) * H * sizeof(float));
    DevBuf d_out2(static_cast<std::size_t>(total) * H * sizeof(float));

    CK(cudaMemcpy(d_routes.ptr, routes.data(), total * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_up.ptr, h_up.data(), h_up.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dn.ptr, h_dn.data(), h_dn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    const devcsr::CsrPlan plan = devcsr::bind_csr_plan(
        d_ws.ptr, rows, top_k, experts, tile_m, d_st.as<std::uint32_t>(), d_tts.as<std::uint32_t>());
    const std::uint32_t max_tiles = devcsr::max_tiles_for(rows, top_k, experts, tile_m);
    CK(devcsr::enqueue_build_csr(d_routes.as<std::uint32_t>(), rows, top_k, experts, plan));
    CK(devcsr::enqueue_grouped_bf16_up_relu2(
        d_x.as<__nv_bfloat16>(), d_up.as<__nv_bfloat16>(), d_act.as<__nv_bfloat16>(), plan, max_tiles, I, H));
    CK(devcsr::enqueue_grouped_bf16_down_f32(
        d_act.as<__nv_bfloat16>(), d_dn.as<__nv_bfloat16>(), d_out.as<float>(), plan, max_tiles, H, I));
    // Determinism check: repeat into d_out2
    CK(devcsr::enqueue_grouped_bf16_down_f32(
        d_act.as<__nv_bfloat16>(), d_dn.as<__nv_bfloat16>(), d_out2.as<float>(), plan, max_tiles, H, I));
    CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_act(static_cast<std::size_t>(total) * I);
    std::vector<float> h_out(static_cast<std::size_t>(total) * H);
    std::vector<float> h_out2(static_cast<std::size_t>(total) * H);
    CK(cudaMemcpy(h_act.data(), d_act.ptr, h_act.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_out.data(), d_out.ptr, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_out2.data(), d_out2.ptr, h_out2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(h_out.data(), h_out2.data(), h_out.size() * sizeof(float)) != 0) {
        throw std::runtime_error("BF16 grouped GEMM non-deterministic!");
    }

    // Check both up_relu2 and down_f32 (spot-check boundary slots per expert for large H*I so CPU ref stays <1s).
    const std::uint32_t check_e = std::min(experts, 8U);
    const std::uint32_t max_pos_per_e = (static_cast<std::uint64_t>(H) * I > 100000ULL) ? 3U : 64U;
    std::vector<float> ref_up, gpu_up, ref_dn, gpu_dn;
    float max_up_err = 0.0f;
    for (std::uint32_t e = 0U; e < check_e; ++e) {
        const std::uint32_t beg = ref_csr.offsets[e];
        const std::uint32_t end = ref_csr.offsets[e + 1U];
        const std::uint32_t cnt = end - beg;
        const std::uint32_t stride = std::max(1U, cnt / max_pos_per_e);
        for (std::uint32_t pos = beg; pos < end; pos += stride) {
            const std::uint32_t tok = ref_csr.sorted_tok_idx[pos];
            for (std::uint32_t n = 0U; n < I; ++n) {
                double acc = 0.0;
                for (std::uint32_t k = 0U; k < H; ++k) {
                    acc += static_cast<double>(bf16_to_f32(h_x[static_cast<std::size_t>(tok) * H + k])) *
                           static_cast<double>(bf16_to_f32(h_up[(static_cast<std::size_t>(e) * I + n) * H + k]));
                }
                const float r = acc > 0.0 ? static_cast<float>(acc) : 0.0f;
                const float ref_a = bf16_to_f32(f32_to_bf16(r * r));
                const float gpu_a = bf16_to_f32(h_act[static_cast<std::size_t>(pos) * I + n]);
                ref_up.push_back(ref_a);
                gpu_up.push_back(gpu_a);
                max_up_err = std::max(max_up_err, std::fabs(ref_a - gpu_a));
            }
            for (std::uint32_t n = 0U; n < H; ++n) {
                double acc = 0.0;
                for (std::uint32_t k = 0U; k < I; ++k) {
                    acc += static_cast<double>(bf16_to_f32(h_act[static_cast<std::size_t>(pos) * I + k])) *
                           static_cast<double>(bf16_to_f32(h_dn[(static_cast<std::size_t>(e) * H + n) * I + k]));
                }
                ref_dn.push_back(static_cast<float>(acc));
                gpu_dn.push_back(h_out[static_cast<std::size_t>(pos) * H + n]);
            }
        }
    }
    float down_err = 0.0f;
    for (std::size_t i = 0U; i < ref_dn.size(); ++i) down_err = std::max(down_err, std::fabs(ref_dn[i] - gpu_dn[i]));
    const double up_cos = cosine_sim(ref_up, gpu_up);
    const double dn_cos = cosine_sim(ref_dn, gpu_dn);
    std::printf("  PASS BF16(rows=%u, E=%u, H=%u, I=%u, tile_m=%u): up_err=%.6f (cos=%.7f) dn_err=%.6f (cos=%.7f)\n",
                rows, experts, H, I, tile_m, max_up_err, up_cos, down_err, dn_cos);
    if (up_cos < 0.99999 || dn_cos < 0.99999 || down_err > 1e-3f) {
        throw std::runtime_error("BF16 grouped GEMM parity failure");
    }
}

void test_fp8(std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts,
              std::uint32_t H, std::uint32_t I, std::uint32_t tile_m, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sdist(0.05f, 0.25f);
    std::uniform_int_distribution<std::uint32_t> edist(0U, experts - 1U);

    const std::uint32_t total = rows * top_k;
    std::vector<std::uint32_t> routes(total);
    for (auto& e : routes) e = edist(rng);
    const CpuCsr ref_csr = build_cpu_csr(routes, rows, top_k, experts, tile_m);

    const float x_scale = 0.015f;
    std::vector<std::uint8_t> h_x(static_cast<std::size_t>(rows) * H);
    std::vector<std::uint8_t> h_up(static_cast<std::size_t>(experts) * I * H);
    std::vector<float> h_up_rs(static_cast<std::size_t>(experts) * I);
    std::vector<std::uint8_t> h_dn(static_cast<std::size_t>(experts) * H * I);
    for (auto& v : h_x) v = f32_to_e4m3(fdist(rng));
    for (auto& v : h_up) v = f32_to_e4m3(fdist(rng));
    for (auto& v : h_up_rs) v = sdist(rng);
    for (auto& v : h_dn) v = f32_to_e4m3(fdist(rng));

    DevBuf d_ws(devcsr::csr_workspace_bytes(rows, top_k, experts));
    DevBuf d_routes(total * sizeof(std::uint32_t));
    DevBuf d_st(total * sizeof(std::uint32_t));
    DevBuf d_tts(total * sizeof(std::uint32_t));
    DevBuf d_x(h_x.size());
    DevBuf d_xscale(sizeof(float));
    DevBuf d_up(h_up.size());
    DevBuf d_up_rs(h_up_rs.size() * sizeof(float));
    DevBuf d_dn(h_dn.size());
    DevBuf d_up_out(static_cast<std::size_t>(total) * I * sizeof(float));
    DevBuf d_dn_in(static_cast<std::size_t>(total) * I);
    DevBuf d_dn_out(static_cast<std::size_t>(total) * H * sizeof(float));

    std::vector<std::uint8_t> h_dn_in(static_cast<std::size_t>(total) * I);
    for (auto& v : h_dn_in) v = f32_to_e4m3(fdist(rng));

    CK(cudaMemcpy(d_routes.ptr, routes.data(), total * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xscale.ptr, &x_scale, sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_up.ptr, h_up.data(), h_up.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_up_rs.ptr, h_up_rs.data(), h_up_rs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dn.ptr, h_dn.data(), h_dn.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dn_in.ptr, h_dn_in.data(), h_dn_in.size(), cudaMemcpyHostToDevice));

    const devcsr::CsrPlan plan = devcsr::bind_csr_plan(
        d_ws.ptr, rows, top_k, experts, tile_m, d_st.as<std::uint32_t>(), d_tts.as<std::uint32_t>());
    const std::uint32_t max_tiles = devcsr::max_tiles_for(rows, top_k, experts, tile_m);
    CK(devcsr::enqueue_build_csr(d_routes.as<std::uint32_t>(), rows, top_k, experts, plan));
    CK(devcsr::enqueue_grouped_fp8_up_relu2(
        d_x.as<std::uint8_t>(), d_xscale.as<float>(), d_up.as<std::uint8_t>(), d_up_rs.as<float>(),
        d_up_out.as<float>(), plan, max_tiles, I, H));
    CK(devcsr::enqueue_grouped_fp8_down_f32(
        d_dn_in.as<std::uint8_t>(), d_xscale.as<float>(), d_dn.as<std::uint8_t>(),
        d_dn_out.as<float>(), plan, max_tiles, H, I));
    CK(cudaDeviceSynchronize());

    std::vector<float> h_up_out(static_cast<std::size_t>(total) * I);
    std::vector<float> h_dn_out(static_cast<std::size_t>(total) * H);
    CK(cudaMemcpy(h_up_out.data(), d_up_out.ptr, h_up_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dn_out.data(), d_dn_out.ptr, h_dn_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const std::uint32_t check_e = std::min(experts, 8U);
    const std::uint32_t max_pos_per_e = (static_cast<std::uint64_t>(H) * I > 100000ULL) ? 3U : 64U;
    std::vector<float> ref_up, gpu_up, ref_dn, gpu_dn;
    for (std::uint32_t e = 0U; e < check_e; ++e) {
        const std::uint32_t beg = ref_csr.offsets[e];
        const std::uint32_t end = ref_csr.offsets[e + 1U];
        const std::uint32_t cnt = end - beg;
        const std::uint32_t stride = std::max(1U, cnt / max_pos_per_e);
        for (std::uint32_t pos = beg; pos < end; pos += stride) {
            const std::uint32_t tok = ref_csr.sorted_tok_idx[pos];
            for (std::uint32_t n = 0U; n < I; ++n) {
                double acc = 0.0;
                for (std::uint32_t k = 0U; k < H; ++k) {
                    acc += static_cast<double>(e4m3_to_f32(h_x[static_cast<std::size_t>(tok) * H + k])) *
                           static_cast<double>(e4m3_to_f32(h_up[(static_cast<std::size_t>(e) * I + n) * H + k]));
                }
                const float v = static_cast<float>(acc) * x_scale * h_up_rs[static_cast<std::size_t>(e) * I + n];
                const float r = v > 0.0f ? v : 0.0f;
                ref_up.push_back(r * r);
                gpu_up.push_back(h_up_out[static_cast<std::size_t>(pos) * I + n]);
            }
            for (std::uint32_t n = 0U; n < H; ++n) {
                double acc = 0.0;
                for (std::uint32_t k = 0U; k < I; ++k) {
                    acc += static_cast<double>(e4m3_to_f32(h_dn_in[static_cast<std::size_t>(pos) * I + k])) *
                           static_cast<double>(e4m3_to_f32(h_dn[(static_cast<std::size_t>(e) * H + n) * I + k]));
                }
                ref_dn.push_back(static_cast<float>(acc) * x_scale);
                gpu_dn.push_back(h_dn_out[static_cast<std::size_t>(pos) * H + n]);
            }
        }
    }
    float up_err = 0.0f, dn_err = 0.0f;
    for (std::size_t i = 0U; i < ref_up.size(); ++i) up_err = std::max(up_err, std::fabs(ref_up[i] - gpu_up[i]));
    for (std::size_t i = 0U; i < ref_dn.size(); ++i) dn_err = std::max(dn_err, std::fabs(ref_dn[i] - gpu_dn[i]));
    const double up_cos = cosine_sim(ref_up, gpu_up);
    const double dn_cos = cosine_sim(ref_dn, gpu_dn);
    std::printf("  PASS FP8(rows=%u, E=%u, H=%u, I=%u, tile_m=%u): up_err=%.6f (cos=%.7f) dn_err=%.6f (cos=%.7f)\n",
                rows, experts, H, I, tile_m, up_err, up_cos, dn_err, dn_cos);
    if (up_cos < 0.9999 || dn_cos < 0.9999) throw std::runtime_error("FP8 grouped GEMM parity failure");
}

void test_nvfp4(std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts,
                std::uint32_t H, std::uint32_t I, std::uint32_t tile_m, std::uint32_t seed) {
    static constexpr float kE2M1[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<std::uint32_t> bdist(0U, 255U);
    std::uniform_real_distribution<float> scdist(0.5f, 4.0f);
    std::uniform_int_distribution<std::uint32_t> edist(0U, experts - 1U);

    const std::uint32_t total = rows * top_k;
    std::vector<std::uint32_t> routes(total);
    for (auto& e : routes) e = edist(rng);
    const CpuCsr ref_csr = build_cpu_csr(routes, rows, top_k, experts, tile_m);

    const float x_scale = 0.01f;
    std::vector<std::uint8_t> h_x(static_cast<std::size_t>(rows) * H);
    std::vector<std::uint8_t> h_fp4(static_cast<std::size_t>(experts) * I * (H / 2U));
    std::vector<std::uint8_t> h_sc(static_cast<std::size_t>(experts) * I * (H / 16U));
    std::vector<float> h_rs(static_cast<std::size_t>(experts) * I);
    for (auto& v : h_x) v = f32_to_e4m3(fdist(rng));
    for (auto& v : h_fp4) v = static_cast<std::uint8_t>(bdist(rng));
    for (auto& v : h_sc) v = f32_to_e4m3(scdist(rng));
    for (auto& v : h_rs) v = 0.02f;

    DevBuf d_ws(devcsr::csr_workspace_bytes(rows, top_k, experts));
    DevBuf d_routes(total * sizeof(std::uint32_t));
    DevBuf d_st(total * sizeof(std::uint32_t));
    DevBuf d_tts(total * sizeof(std::uint32_t));
    DevBuf d_x(h_x.size());
    DevBuf d_xscale(sizeof(float));
    DevBuf d_fp4(h_fp4.size());
    DevBuf d_sc(h_sc.size());
    DevBuf d_rs(h_rs.size() * sizeof(float));
    DevBuf d_out(static_cast<std::size_t>(total) * I * sizeof(float));
    DevBuf d_out2(static_cast<std::size_t>(total) * I * sizeof(float));
    DevBuf d_dn_in(static_cast<std::size_t>(total) * I);
    DevBuf d_dn_fp4(static_cast<std::size_t>(experts) * H * (I / 2U));
    DevBuf d_dn_sc(static_cast<std::size_t>(experts) * H * (I / 16U));
    DevBuf d_dn_out(static_cast<std::size_t>(total) * H * sizeof(float));

    std::vector<std::uint8_t> h_dn_in(static_cast<std::size_t>(total) * I);
    std::vector<std::uint8_t> h_dn_fp4(static_cast<std::size_t>(experts) * H * (I / 2U));
    std::vector<std::uint8_t> h_dn_sc(static_cast<std::size_t>(experts) * H * (I / 16U));
    for (auto& v : h_dn_in) v = f32_to_e4m3(fdist(rng));
    for (auto& v : h_dn_fp4) v = static_cast<std::uint8_t>(bdist(rng));
    for (auto& v : h_dn_sc) v = f32_to_e4m3(scdist(rng));

    CK(cudaMemcpy(d_routes.ptr, routes.data(), total * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xscale.ptr, &x_scale, sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fp4.ptr, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sc.ptr, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rs.ptr, h_rs.data(), h_rs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dn_in.ptr, h_dn_in.data(), h_dn_in.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dn_fp4.ptr, h_dn_fp4.data(), h_dn_fp4.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dn_sc.ptr, h_dn_sc.data(), h_dn_sc.size(), cudaMemcpyHostToDevice));

    const devcsr::CsrPlan plan = devcsr::bind_csr_plan(
        d_ws.ptr, rows, top_k, experts, tile_m, d_st.as<std::uint32_t>(), d_tts.as<std::uint32_t>());
    const std::uint32_t max_tiles = devcsr::max_tiles_for(rows, top_k, experts, tile_m);
    CK(devcsr::enqueue_build_csr(d_routes.as<std::uint32_t>(), rows, top_k, experts, plan));
    CK(devcsr::enqueue_grouped_nvfp4_up_relu2(
        d_x.as<std::uint8_t>(), d_xscale.as<float>(), d_fp4.as<std::uint8_t>(), d_sc.as<std::uint8_t>(),
        d_rs.as<float>(), d_out.as<float>(), plan, max_tiles, I, H));
    CK(devcsr::enqueue_grouped_nvfp4_up_relu2(
        d_x.as<std::uint8_t>(), d_xscale.as<float>(), d_fp4.as<std::uint8_t>(), d_sc.as<std::uint8_t>(),
        d_rs.as<float>(), d_out2.as<float>(), plan, max_tiles, I, H));
    CK(devcsr::enqueue_grouped_nvfp4_down_f32(
        d_dn_in.as<std::uint8_t>(), d_xscale.as<float>(), d_dn_fp4.as<std::uint8_t>(), d_dn_sc.as<std::uint8_t>(),
        d_dn_out.as<float>(), plan, max_tiles, H, I));
    CK(cudaDeviceSynchronize());

    std::vector<float> h_out(static_cast<std::size_t>(total) * I);
    std::vector<float> h_out2(static_cast<std::size_t>(total) * I);
    std::vector<float> h_dn_out(static_cast<std::size_t>(total) * H);
    CK(cudaMemcpy(h_out.data(), d_out.ptr, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_out2.data(), d_out2.ptr, h_out2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dn_out.data(), d_dn_out.ptr, h_dn_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(h_out.data(), h_out2.data(), h_out.size() * sizeof(float)) != 0) {
        throw std::runtime_error("NVFP4 grouped GEMM non-deterministic!");
    }

    const std::uint32_t check_e = std::min(experts, 8U);
    const std::uint32_t max_pos_per_e = (static_cast<std::uint64_t>(H) * I > 100000ULL) ? 3U : 64U;
    std::vector<float> ref_vals, gpu_vals, ref_dn, gpu_dn;
    for (std::uint32_t e = 0U; e < check_e; ++e) {
        const std::uint32_t beg = ref_csr.offsets[e];
        const std::uint32_t end = ref_csr.offsets[e + 1U];
        const std::uint32_t cnt = end - beg;
        const std::uint32_t stride = std::max(1U, cnt / max_pos_per_e);
        for (std::uint32_t pos = beg; pos < end; pos += stride) {
            const std::uint32_t tok = ref_csr.sorted_tok_idx[pos];
            for (std::uint32_t n = 0U; n < I; ++n) {
                double acc = 0.0;
                const std::size_t row_idx = static_cast<std::size_t>(e) * I + n;
                for (std::uint32_t k = 0U; k < H; ++k) {
                    const std::uint8_t byte = h_fp4[row_idx * (H / 2U) + (k >> 1U)];
                    const std::uint32_t nib = (k & 1U) ? (byte >> 4U) : (byte & 0xFU);
                    const float blk_sc = e4m3_to_f32(h_sc[row_idx * (H / 16U) + (k >> 4U)]);
                    const float w_fp8 = e4m3_to_f32(f32_to_e4m3(kE2M1[nib] * blk_sc * (1.0f / 6.0f)));
                    const float x_val = e4m3_to_f32(h_x[static_cast<std::size_t>(tok) * H + k]);
                    acc += static_cast<double>(x_val) * static_cast<double>(w_fp8);
                }
                const float v = static_cast<float>(acc) * x_scale * 6.0f * h_rs[row_idx];
                const float r = v > 0.0f ? v : 0.0f;
                ref_vals.push_back(r * r);
                gpu_vals.push_back(h_out[static_cast<std::size_t>(pos) * I + n]);
            }
            for (std::uint32_t n = 0U; n < H; ++n) {
                double acc = 0.0;
                const std::size_t row_idx = static_cast<std::size_t>(e) * H + n;
                for (std::uint32_t k = 0U; k < I; ++k) {
                    const std::uint8_t byte = h_dn_fp4[row_idx * (I / 2U) + (k >> 1U)];
                    const std::uint32_t nib = (k & 1U) ? (byte >> 4U) : (byte & 0xFU);
                    const float blk_sc = e4m3_to_f32(h_dn_sc[row_idx * (I / 16U) + (k >> 4U)]);
                    const float w_fp8 = e4m3_to_f32(f32_to_e4m3(kE2M1[nib] * blk_sc * (1.0f / 6.0f)));
                    const float x_val = e4m3_to_f32(h_dn_in[static_cast<std::size_t>(pos) * I + k]);
                    acc += static_cast<double>(x_val) * static_cast<double>(w_fp8);
                }
                ref_dn.push_back(static_cast<float>(acc) * x_scale * 6.0f);
                gpu_dn.push_back(h_dn_out[static_cast<std::size_t>(pos) * H + n]);
            }
        }
    }
    float err = 0.0f, dn_err = 0.0f;
    for (std::size_t i = 0U; i < ref_vals.size(); ++i) err = std::max(err, std::fabs(ref_vals[i] - gpu_vals[i]));
    for (std::size_t i = 0U; i < ref_dn.size(); ++i) dn_err = std::max(dn_err, std::fabs(ref_dn[i] - gpu_dn[i]));
    const double cos = cosine_sim(ref_vals, gpu_vals);
    const double dn_cos = cosine_sim(ref_dn, gpu_dn);
    std::printf("  PASS NVFP4(rows=%u, E=%u, H=%u, I=%u, tile_m=%u): up_err=%.6f (cos=%.7f) dn_err=%.6f (cos=%.7f)\n",
                rows, experts, H, I, tile_m, err, cos, dn_err, dn_cos);
    if (cos < 0.999 || dn_cos < 0.999) throw std::runtime_error("NVFP4 grouped GEMM parity failure");
}

}  // namespace

int main() try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA device available\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const int sm = prop.major * 10 + prop.minor;
    std::printf("=== moe_grouped_csr CUDA unit/parity tests (%s, sm_%d) ===\n", prop.name, sm);

    // 1. CSR single-CTA & multi-CTA exactness (including multi-CTA block-prefix scan,
    //    non-32-multiple experts, max experts=1024, register-cached scatter tiers, and RegCache=0 fallback)
    test_csr(13U, 2U, 8U, 32U, 1U);
    test_csr(128U, 6U, 128U, 32U, 2U);
    test_csr(512U, 6U, 128U, 32U, 3U);
    test_csr(1024U, 6U, 128U, 64U, 4U);
    test_csr(2048U, 6U, 128U, 64U, 5U);
    test_csr(4096U, 6U, 333U, 32U, 6U);
    test_csr(8192U, 8U, 1024U, 64U, 7U);
    test_csr(24576U, 8U, 256U, 64U, 8U);
    test_csr(40960U, 8U, 128U, 64U, 9U);
    test_csr(70000U, 8U, 128U, 64U, 10U);

    // 2. BF16 grouped GEMM (micro, K-tail, and Cascade-3 non-128 intermediate=1856)
    if (sm >= 80) {
        test_bf16(13U, 2U, 8U, 64U, 32U, 32U, 11U);
        test_bf16(37U, 4U, 16U, 80U, 48U, 32U, 12U);
        test_bf16(64U, 6U, 16U, 2688U, 1856U, 32U, 13U);
        test_bf16(256U, 6U, 16U, 2688U, 1856U, 64U, 14U);
    }

    // 3. FP8 & NVFP4 grouped GEMM (sm_89+ / sm_120a)
    if (sm >= 89) {
        test_fp8(13U, 2U, 8U, 64U, 32U, 32U, 21U);
        test_fp8(37U, 4U, 16U, 80U, 48U, 32U, 22U);
        test_fp8(64U, 6U, 16U, 2688U, 1856U, 32U, 23U);
        test_fp8(256U, 6U, 16U, 2688U, 1856U, 64U, 24U);

        test_nvfp4(13U, 2U, 8U, 64U, 32U, 32U, 31U);
        test_nvfp4(64U, 6U, 16U, 2688U, 1856U, 32U, 32U);
        test_nvfp4(256U, 6U, 16U, 2688U, 1856U, 64U, 33U);
    }

    std::printf("PASS: all moe_grouped_csr CUDA tests passed!\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
