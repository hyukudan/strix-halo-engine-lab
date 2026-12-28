// nvcc -std=c++20 -arch=sm_120a -O3 -Xptxas=-v -Iinclude tests/bitplane_w1_cuda_test.cu -o w1
#include "strix/moe/bitplane_w1_cuda.cuh"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strix::moe;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

constexpr unsigned n = 8195;
struct Batch {
    std::uint8_t codes[n][16], scales[n], skip[n];
    float x[n][32], tau[n];
    std::uint32_t sign[n], coarse[n];
    std::uint64_t fine[n];
    BitplaneW1Bound bounds[n];
};

static int test_legacy_block_api() {
    int resident = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, bitplane_w1_detail::split_and_bound, 128, 0));
    std::printf("split_and_bound resident blocks/SM %d at 128 threads\n", resident);
    Batch* p = nullptr;
    check(cudaMallocManaged(&p, sizeof(Batch)));
    std::mt19937 rng(42);
    for (unsigned b = 0; b < n; ++b) {
        for (auto& c : p->codes[b]) c = static_cast<std::uint8_t>(rng());
        p->scales[b] = static_cast<std::uint8_t>(b);
        for (float& v : p->x[b]) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
        if (b == 0) p->x[b][7] = NAN;
        if (b == 1) p->x[b][9] = INFINITY;
    }
    for (float conf : {kBitplaneConfExact, kBitplaneConfFast}) {
        unsigned skips = 0;
        for (unsigned b = 0; b < n; ++b) {
            const auto planes = split_mxfp4_block_to_bitplanes(p->codes[b]);
            const auto ref = bitplane_w1_block_bound(planes, p->scales[b], p->x[b]);
            const float edge = ref.y_coarse + conf * ref.err_bound;
            if (b % 4 == 0) p->tau[b] = 0.f;
            else p->tau[b] = b % 3 == 0 ? edge : std::nextafter(edge, b % 3 == 1 ? -INFINITY : INFINITY);
        }
        check(launch_bitplane_w1(p->codes[0], p->scales, p->x[0], p->tau,
                                 {p->sign, p->coarse, p->fine}, p->bounds, p->skip, n, conf));
        check(cudaDeviceSynchronize());
        for (unsigned b = 0; b < n; ++b) {
            Mxfp4BitplaneBlock planes{};
            std::memcpy(planes.sign_b3.data(), &p->sign[b], 4);
            std::memcpy(planes.coarse_b2.data(), &p->coarse[b], 4);
            std::memcpy(planes.fine_b1b0.data(), &p->fine[b], 8);
            std::uint8_t restored[16];
            reconstruct_mxfp4_block_from_bitplanes(planes, restored);
            const auto ref = bitplane_w1_block_bound(planes, p->scales[b], p->x[b]);
            const bool skip = bitplane_w1_should_skip(ref.y_coarse, ref.err_bound, p->tau[b], conf);
            float dot = 0.f;
            for (unsigned i = 0; i < 32; ++i) {
                const auto code = static_cast<std::uint8_t>(restored[i / 2] >> (4 * (i % 2)));
                dot += e2m1_nibble_to_fp32(code) * e8m0_to_fp32(p->scales[b]) * p->x[b][i];
            }
            if (std::memcmp(restored, p->codes[b], 16) ||
                std::memcmp(&ref, &p->bounds[b], sizeof(ref)) ||
                static_cast<std::uint8_t>(skip) != p->skip[b] ||
                (conf == kBitplaneConfExact && skip && !(dot <= p->tau[b]))) {
                std::fprintf(stderr, "Mismatch block %u conf %.2f\n", b, conf);
                check(cudaFree(p));
                return 1;
            }
            skips += skip;
        }
        if (!skips || skips == n) {
            check(cudaFree(p));
            return 1;
        }
        std::printf("legacy conf %.2f: %u/%u matches (100%%), %u skips\n", conf, n, n, skips);
    }
    check(cudaFree(p));
    return 0;
}

static int run_batch_case(const char* name,
                          unsigned num_experts,
                          unsigned slots,
                          unsigned rows,
                          unsigned cols,
                          bool use_expert_ids,
                          bool inject_oob_expert,
                          bool inject_nonfinite,
                          bool use_tau_array,
                          bool apply_relu2,
                          float conf,
                          std::uint32_t seed) {
    const unsigned blocks_per_row = cols / static_cast<unsigned>(kMxfp4BlockElements);
    const std::size_t total_blocks = std::size_t(num_experts) * rows * blocks_per_row;
    const std::size_t total_out = std::size_t(slots) * rows;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(121, 131);
    std::uniform_real_distribution<float> x_dist(-1.0F, 1.0F);
    std::uniform_real_distribution<float> tau_dist(-0.5F, 0.5F);

    std::vector<std::uint8_t> h_codes(total_blocks * kMxfp4CodeBytesPerBlock);
    std::vector<std::uint8_t> h_scales(total_blocks);
    for (auto& c : h_codes) c = static_cast<std::uint8_t>(byte_dist(rng));
    for (auto& s : h_scales) s = static_cast<std::uint8_t>(scale_dist(rng));

    // Bias roughly half of the rows negative so exact early-exit genuinely triggers
    // alongside active rows.
    for (unsigned e = 0; e < num_experts; ++e) {
        for (unsigned r = 0; r < rows; ++r) {
            if ((r & 1U) == 0U) {
                for (unsigned b = 0; b < blocks_per_row; ++b) {
                    const std::size_t idx = (std::size_t(e) * rows + r) * blocks_per_row + b;
                    std::uint8_t* blk = h_codes.data() + idx * kMxfp4CodeBytesPerBlock;
                    // Force all signs negative (b3 = 1) with large coarse magnitude (b2 = 1).
                    for (std::size_t j = 0; j < kMxfp4CodeBytesPerBlock; ++j) {
                        blk[j] = static_cast<std::uint8_t>(blk[j] | 0xCCU);
                    }
                }
            }
        }
    }

    std::vector<float> h_x(std::size_t(slots) * cols);
    for (unsigned s = 0; s < slots; ++s) {
        for (unsigned c = 0; c < cols; ++c) {
            // Keep x predominantly positive on even-row-biased cases so negative rows skip.
            h_x[std::size_t(s) * cols + c] = 0.75F + 0.5F * x_dist(rng);
        }
    }

    if (inject_nonfinite && slots > 0 && cols >= 32) {
        // Inject NaN scale on expert 0, row 0, block 0 and +INF on slot 0 last element.
        h_scales[0] = 0xFFU;
        if (rows > 2) {
            h_x[cols - 1] = INFINITY;
        }
    }

    std::vector<unsigned> h_expert_ids;
    if (use_expert_ids) {
        std::uniform_int_distribution<unsigned> exp_dist(0, num_experts - 1U);
        h_expert_ids.resize(slots);
        for (unsigned s = 0; s < slots; ++s) h_expert_ids[s] = exp_dist(rng);
        if (inject_oob_expert && slots > 1) {
            h_expert_ids[slots - 1] = num_experts + 3U; // intentionally OOB
        }
    }

    std::vector<float> h_tau;
    if (use_tau_array) {
        h_tau.resize(total_out);
        for (auto& t : h_tau) t = tau_dist(rng);
    }

    // Host split reference.
    std::vector<std::uint32_t> h_sign_ref(total_blocks);
    std::vector<std::uint32_t> h_coarse_ref(total_blocks);
    std::vector<std::uint64_t> h_fine_ref(total_blocks);
    split_mxfp4_soa_to_bitplanes_host(
        h_codes.data(), total_blocks, {h_sign_ref.data(), h_coarse_ref.data(), h_fine_ref.data()});

    // Allocate device buffers and test device load-time split parity.
    std::uint8_t* d_codes = nullptr;
    std::uint8_t* d_scales = nullptr;
    std::uint32_t* d_sign = nullptr;
    std::uint32_t* d_coarse = nullptr;
    std::uint64_t* d_fine = nullptr;
    float* d_x = nullptr;
    float* d_out = nullptr;
    std::uint8_t* d_skip = nullptr;
    unsigned* d_expert_ids = nullptr;
    float* d_tau = nullptr;

    check(cudaMalloc(&d_codes, h_codes.size()));
    check(cudaMalloc(&d_scales, h_scales.size()));
    check(cudaMalloc(&d_sign, total_blocks * sizeof(std::uint32_t)));
    check(cudaMalloc(&d_coarse, total_blocks * sizeof(std::uint32_t)));
    check(cudaMalloc(&d_fine, total_blocks * sizeof(std::uint64_t)));
    check(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    check(cudaMalloc(&d_out, total_out * sizeof(float)));
    check(cudaMalloc(&d_skip, total_out * sizeof(std::uint8_t)));

    check(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_scales, h_scales.data(), h_scales.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Poison outputs to verify OOB slots and skipped rows are overwritten cleanly.
    check(cudaMemset(d_out, 0xFF, total_out * sizeof(float)));
    check(cudaMemset(d_skip, 0x7F, total_out * sizeof(std::uint8_t)));

    if (use_expert_ids) {
        check(cudaMalloc(&d_expert_ids, h_expert_ids.size() * sizeof(unsigned)));
        check(cudaMemcpy(d_expert_ids, h_expert_ids.data(),
                         h_expert_ids.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
    }
    if (use_tau_array) {
        check(cudaMalloc(&d_tau, h_tau.size() * sizeof(float)));
        check(cudaMemcpy(d_tau, h_tau.data(), h_tau.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Device load-time split & verify exact parity with host split.
    BitplaneW1Planes d_planes{d_sign, d_coarse, d_fine};
    check(launch_bitplane_w1_split(d_codes, d_planes, total_blocks));
    check(cudaDeviceSynchronize());

    std::vector<std::uint32_t> h_sign_dev(total_blocks);
    std::vector<std::uint32_t> h_coarse_dev(total_blocks);
    std::vector<std::uint64_t> h_fine_dev(total_blocks);
    check(cudaMemcpy(h_sign_dev.data(), d_sign, total_blocks * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(h_coarse_dev.data(), d_coarse, total_blocks * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(h_fine_dev.data(), d_fine, total_blocks * sizeof(std::uint64_t), cudaMemcpyDeviceToHost));

    if (h_sign_dev != h_sign_ref || h_coarse_dev != h_coarse_ref || h_fine_dev != h_fine_ref) {
        std::fprintf(stderr, "FAIL %s: launch_bitplane_w1_split mismatch vs host split\n", name);
        return 1;
    }

    // Run batched W1 early-exit kernel.
    const float scalar_tau = 0.0F;
    check(launch_bitplane_w1_batch(
        d_planes, d_scales, d_x, d_out,
        slots, rows, cols,
        scalar_tau, conf, nullptr,
        use_expert_ids ? d_expert_ids : nullptr,
        use_expert_ids ? num_experts : 0U,
        d_skip,
        use_tau_array ? d_tau : nullptr,
        apply_relu2));
    check(cudaDeviceSynchronize());

    std::vector<float> h_out(total_out);
    std::vector<std::uint8_t> h_skip(total_out);
    check(cudaMemcpy(h_out.data(), d_out, total_out * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(h_skip.data(), d_skip, total_out * sizeof(std::uint8_t), cudaMemcpyDeviceToHost));

    // Verify every (slot, row) against CPU reference.
    unsigned total_skips = 0;
    unsigned total_valid = 0;
    float max_rel_err = 0.0F;
    std::array<float, kMxfp4BlockElements> deq{};

    for (unsigned s = 0; s < slots; ++s) {
        const unsigned e = use_expert_ids ? h_expert_ids[s] : s;
        for (unsigned r = 0; r < rows; ++r) {
            const std::size_t idx = std::size_t(s) * rows + r;
            if (use_expert_ids && e >= num_experts) {
                if (h_out[idx] != 0.0F || h_skip[idx] != 1U) {
                    std::fprintf(stderr, "FAIL %s: OOB expert slot=%u row=%u out=%f skip=%u\n",
                                 name, s, r, h_out[idx], unsigned(h_skip[idx]));
                    return 1;
                }
                continue;
            }
            ++total_valid;
            double dot_f64 = 0.0;
            bool nonfinite_row = false;
            for (unsigned b = 0; b < blocks_per_row; ++b) {
                const std::size_t blk_idx = (std::size_t(e) * rows + r) * blocks_per_row + b;
                if (h_scales[blk_idx] == 0xFFU) {
                    nonfinite_row = true;
                }
                dequant_mxfp4_soa_block_fp32(
                    h_codes.data() + blk_idx * kMxfp4CodeBytesPerBlock,
                    h_scales[blk_idx],
                    deq);
                for (unsigned i = 0; i < kMxfp4BlockElements; ++i) {
                    const float xv = h_x[std::size_t(s) * cols + b * kMxfp4BlockElements + i];
                    if (!std::isfinite(xv)) nonfinite_row = true;
                    dot_f64 += static_cast<double>(deq[i]) * static_cast<double>(xv);
                }
            }
            const float row_tau = use_tau_array ? h_tau[idx] : scalar_tau;
            const bool skipped = (h_skip[idx] != 0U);
            if (nonfinite_row && skipped) {
                std::fprintf(stderr, "FAIL %s: nonfinite row skipped slot=%u row=%u\n", name, s, r);
                return 1;
            }
            if (skipped) {
                ++total_skips;
                if (h_out[idx] != 0.0F) {
                    std::fprintf(stderr, "FAIL %s: skipped row nonzero out=%f slot=%u row=%u\n",
                                 name, h_out[idx], s, r);
                    return 1;
                }
                if (conf == kBitplaneConfExact && dot_f64 > static_cast<double>(row_tau) + 1e-4) {
                    std::fprintf(stderr, "FAIL %s: exact early-exit unsound slot=%u row=%u dot=%g tau=%g\n",
                                 name, s, r, dot_f64, row_tau);
                    return 1;
                }
            } else if (!nonfinite_row) {
                const float ref_y = static_cast<float>(dot_f64);
                const float expected = apply_relu2 ? ((ref_y > 0.0F) ? ref_y * ref_y : 0.0F) : ref_y;
                const float abs_err = std::fabs(h_out[idx] - expected);
                const float rel_err = abs_err / (1.0F + std::fabs(expected));
                if (rel_err > max_rel_err) max_rel_err = rel_err;
                if (rel_err > 1e-4F) {
                    std::fprintf(stderr, "FAIL %s: slot=%u row=%u got=%g expected=%g rel=%g\n",
                                 name, s, r, h_out[idx], expected, rel_err);
                    return 1;
                }
            }
        }
    }

    // Verify skipped rows truly never read fine_b1b0: overwrite fine_b1b0 on every
    // skipped (expert, row) only when no active slot shares that expert, or run a
    // second pass with tau=+1e30F and all-0xFF fine_b1b0 when !inject_nonfinite.
    if (!inject_nonfinite && !use_tau_array) {
        std::vector<std::uint64_t> poisoned_fine(total_blocks, 0xFFFFFFFFFFFFFFFFULL);
        check(cudaMemcpy(d_fine, poisoned_fine.data(),
                         total_blocks * sizeof(std::uint64_t), cudaMemcpyHostToDevice));
        check(launch_bitplane_w1_batch(
            d_planes, d_scales, d_x, d_out,
            slots, rows, cols,
            1e30F, kBitplaneConfExact, nullptr,
            use_expert_ids ? d_expert_ids : nullptr,
            use_expert_ids ? num_experts : 0U,
            d_skip, nullptr, apply_relu2));
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(h_out.data(), d_out, total_out * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(h_skip.data(), d_skip, total_out * sizeof(std::uint8_t), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < total_out; ++i) {
            if (h_skip[i] != 1U || h_out[i] != 0.0F) {
                std::fprintf(stderr, "FAIL %s: all-skip check failed at %zu\n", name, i);
                return 1;
            }
        }
    }

    if (!inject_nonfinite && total_valid > 1 && (total_skips == 0 || total_skips == total_valid)) {
        std::fprintf(stderr, "FAIL %s: expected mixed skip/active, got %u/%u\n",
                     name, total_skips, total_valid);
        return 1;
    }

    std::printf("PASS %-26s skips=%u/%u max_rel=%.3e\n",
                name, total_skips, total_valid, max_rel_err);

    check(cudaFree(d_codes));
    check(cudaFree(d_scales));
    check(cudaFree(d_sign));
    check(cudaFree(d_coarse));
    check(cudaFree(d_fine));
    check(cudaFree(d_x));
    check(cudaFree(d_out));
    check(cudaFree(d_skip));
    if (d_expert_ids) check(cudaFree(d_expert_ids));
    if (d_tau) check(cudaFree(d_tau));
    return 0;
}

static int test_batch_validation() {
    std::uint32_t dummy_u32 = 0;
    std::uint64_t dummy_u64 = 0;
    std::uint8_t dummy_u8 = 0;
    float dummy_f = 0.0F;
    unsigned dummy_id = 0;
    BitplaneW1ConstPlanes planes{&dummy_u32, &dummy_u32, &dummy_u64};

    // slots == 0
    if (launch_bitplane_w1_batch(planes, &dummy_u8, &dummy_f, &dummy_f, 0, 4, 32) != cudaErrorInvalidValue)
        return 1;
    // cols not multiple of 32
    if (launch_bitplane_w1_batch(planes, &dummy_u8, &dummy_f, &dummy_f, 1, 4, 48) != cudaErrorInvalidValue)
        return 1;
    // d_expert_ids != nullptr with num_experts == 0
    if (launch_bitplane_w1_batch(planes, &dummy_u8, &dummy_f, &dummy_f, 1, 4, 32,
                                 0.0F, kBitplaneConfExact, nullptr, &dummy_id, 0U) != cudaErrorInvalidValue)
        return 1;
    // negative conf / NaN conf
    if (launch_bitplane_w1_batch(planes, &dummy_u8, &dummy_f, &dummy_f, 1, 4, 32,
                                 0.0F, -0.1F) != cudaErrorInvalidValue)
        return 1;
    if (launch_bitplane_w1_batch(planes, &dummy_u8, &dummy_f, &dummy_f, 1, 4, 32,
                                 0.0F, NAN) != cudaErrorInvalidValue)
        return 1;
    // null plane pointer
    if (launch_bitplane_w1_batch({nullptr, &dummy_u32, &dummy_u64},
                                 &dummy_u8, &dummy_f, &dummy_f, 1, 4, 32) != cudaErrorInvalidValue)
        return 1;
    std::puts("PASS batch_validation");
    return 0;
}

int main() {
    cudaDeviceProp dev{};
    check(cudaGetDeviceProperties(&dev, 0));
    std::printf("GPU 0 %s\n", dev.name);
    if (dev.major != 12 || dev.minor != 0) return 1;

    int res_raw = 0, res_relu2 = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &res_raw, bitplane_w1_detail::bitplane_w1_batch_kernel<4U, false>, 128, 0));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &res_relu2, bitplane_w1_detail::bitplane_w1_batch_kernel<4U, true>, 128, 0));
    std::printf("bitplane_w1_batch_kernel resident blocks/SM: raw=%d relu2=%d at 128 threads\n",
                res_raw, res_relu2);

    if (test_legacy_block_api() != 0) return 1;
    if (test_batch_validation() != 0) return 1;

    if (run_batch_case("slot1_blk1_exact", 1, 1, 16, 32, false, false, false, false, false,
                       kBitplaneConfExact, 101) != 0) return 1;
    if (run_batch_case("slots6_exp8_exact", 8, 6, 128, 256, true, false, false, false, false,
                       kBitplaneConfExact, 102) != 0) return 1;
    if (run_batch_case("slots4_blk33_relu2_exact", 4, 4, 96, 1056, false, false, false, false, true,
                       kBitplaneConfExact, 103) != 0) return 1;
    if (run_batch_case("slots4_blk33_relu2_fast", 4, 4, 96, 1056, true, false, false, false, true,
                       kBitplaneConfFast, 104) != 0) return 1;
    if (run_batch_case("slots3_tau_arr_nonfin", 3, 3, 37, 128, false, false, true, true, false,
                       kBitplaneConfExact, 105) != 0) return 1;
    if (run_batch_case("slots5_oob_expert_guard", 4, 5, 64, 192, true, true, false, false, true,
                       kBitplaneConfExact, 106) != 0) return 1;

    std::puts("bitplane_w1_cuda_test: ALL PASSED");
    return 0;
}
