#ifdef NDEBUG
#undef NDEBUG
#endif

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "strix/moe/sparse_w2_cuda.cuh"

namespace {

using namespace strix::moe;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

std::vector<float> cpu_ref_sparse_w2_gemv(
    const W2ColPlanes& w2_col,
    const std::vector<float>& h,
    const std::vector<unsigned>& expert_ids,
    unsigned slots,
    unsigned out_dim,
    unsigned mid_dim) {
    const auto& layout = w2_col.layout;
    const std::size_t out_blocks = layout.col_layout.blocks_per_row;
    std::vector<float> out(std::size_t(slots) * out_dim, 0.0F);
    std::array<float, kMxfp4BlockElements> deq{};

    for (unsigned s = 0; s < slots; ++s) {
        const unsigned e = expert_ids.empty() ? s : expert_ids[s];
        const std::uint8_t* exp_codes = w2_col.codes.data() + layout.expert_codes_offset(e);
        const std::uint8_t* exp_scales = w2_col.scales.data() + layout.expert_scales_offset(e);
        const float* slot_h = h.data() + std::size_t(s) * mid_dim;
        float* slot_out = out.data() + std::size_t(s) * out_dim;

        for (unsigned k = 0; k < mid_dim; ++k) {
            const float hv = slot_h[k];
            if (hv == 0.0F) continue;
            for (std::size_t rb = 0; rb < out_blocks; ++rb) {
                const std::size_t blk_idx = std::size_t(k) * out_blocks + rb;
                dequant_mxfp4_soa_block_fp32(
                    exp_codes + blk_idx * kMxfp4CodeBytesPerBlock,
                    exp_scales[blk_idx],
                    deq);
                const std::size_t r_base = rb * kMxfp4BlockElements;
                for (std::size_t j = 0; j < kMxfp4BlockElements; ++j) {
                    slot_out[r_base + j] += hv * deq[j];
                }
            }
        }
    }
    return out;
}

void run_case(const char* name,
              unsigned num_experts,
              unsigned slots,
              unsigned out_dim,
              unsigned mid_dim,
              float active_prob,
              bool use_expert_ids,
              std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(120, 132);
    std::uniform_real_distribution<float> prob_dist(0.0F, 1.0F);
    std::uniform_real_distribution<float> val_dist(-2.0F, 2.0F);

    const W2ColLayout layout = make_w2_col_layout(num_experts, out_dim, mid_dim);
    std::vector<std::uint8_t> row_codes(layout.total_codes_bytes);
    std::vector<std::uint8_t> row_scales(layout.total_scales_bytes);
    for (auto& b : row_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
    for (auto& s : row_scales) s = static_cast<std::uint8_t>(scale_dist(rng));

    const W2ColPlanes w2_col = prepare_w2_col(row_codes, row_scales, num_experts, out_dim, mid_dim);

    std::vector<float> h(std::size_t(slots) * mid_dim, 0.0F);
    for (unsigned s = 0; s < slots; ++s) {
        for (unsigned k = 0; k < mid_dim; ++k) {
            if (prob_dist(rng) < active_prob) {
                h[std::size_t(s) * mid_dim + k] = val_dist(rng);
            } else if ((k & 1U) == 0U) {
                h[std::size_t(s) * mid_dim + k] = -0.0F; // ensure -0.0F is treated as inactive
            }
        }
    }

    std::vector<unsigned> expert_ids;
    if (use_expert_ids) {
        std::uniform_int_distribution<unsigned> exp_dist(0, num_experts - 1U);
        expert_ids.resize(slots);
        for (auto& e : expert_ids) e = exp_dist(rng);
    }

    const std::vector<float> ref = cpu_ref_sparse_w2_gemv(
        w2_col, h, expert_ids, slots, out_dim, mid_dim);

    const std::size_t words = mask_words(mid_dim);
    std::uint8_t* d_codes = nullptr;
    std::uint8_t* d_scales = nullptr;
    float* d_h = nullptr;
    std::uint32_t* d_mask = nullptr;
    float* d_out = nullptr;
    unsigned* d_exp_ids = nullptr;

    check_cuda(cudaMalloc(&d_codes, w2_col.codes.size()), "malloc codes");
    check_cuda(cudaMalloc(&d_scales, w2_col.scales.size()), "malloc scales");
    check_cuda(cudaMalloc(&d_h, h.size() * sizeof(float)), "malloc h");
    check_cuda(cudaMalloc(&d_mask, std::size_t(slots) * words * sizeof(std::uint32_t)), "malloc mask");
    check_cuda(cudaMalloc(&d_out, ref.size() * sizeof(float)), "malloc out");
    if (use_expert_ids) {
        check_cuda(cudaMalloc(&d_exp_ids, expert_ids.size() * sizeof(unsigned)), "malloc expert_ids");
        check_cuda(cudaMemcpy(d_exp_ids, expert_ids.data(),
                              expert_ids.size() * sizeof(unsigned), cudaMemcpyHostToDevice),
                   "copy expert_ids");
    }

    check_cuda(cudaMemcpy(d_codes, w2_col.codes.data(), w2_col.codes.size(), cudaMemcpyHostToDevice),
               "copy codes");
    check_cuda(cudaMemcpy(d_scales, w2_col.scales.data(), w2_col.scales.size(), cudaMemcpyHostToDevice),
               "copy scales");
    check_cuda(cudaMemcpy(d_h, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "copy h");

    check_cuda(launch_w1_nz_mask(d_h, d_mask, slots, mid_dim, nullptr, false), "launch_w1_nz_mask");
    check_cuda(launch_sparse_w2_gemv(
                   d_codes, d_scales, d_h, d_mask, d_out,
                   slots, out_dim, mid_dim, nullptr,
                   use_expert_ids ? d_exp_ids : nullptr,
                   use_expert_ids ? num_experts : 0U,
                   false),
               "launch_sparse_w2_gemv");
    check_cuda(cudaDeviceSynchronize(), "sync");

    std::vector<float> got(ref.size(), 0.0F);
    check_cuda(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "copy out");

    float max_abs = 0.0F;
    float max_rel = 0.0F;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const float abs_err = std::fabs(got[i] - ref[i]);
        const float rel_err = abs_err / (1.0F + std::fabs(ref[i]));
        if (abs_err > max_abs) max_abs = abs_err;
        if (rel_err > max_rel) max_rel = rel_err;
        assert(rel_err < 1e-4F);
    }

    std::printf("PASS %-24s max_abs=%.3e max_rel=%.3e\n", name, max_abs, max_rel);

    cudaFree(d_codes);
    cudaFree(d_scales);
    cudaFree(d_h);
    cudaFree(d_mask);
    cudaFree(d_out);
    if (d_exp_ids) cudaFree(d_exp_ids);
}

} // namespace

int main() {
    run_case("all_zero", 2, 2, 64, 128, 0.0F, false, 1);
    run_case("sparse_85pct", 4, 4, 128, 256, 0.15F, false, 2);
    run_case("sparse_expert_ids", 8, 6, 160, 192, 0.18F, true, 3);
    run_case("dense_100pct", 2, 2, 96, 64, 1.0F, false, 4);
    std::puts("sparse_w2_cuda_test: ALL PASSED");
    return 0;
}
