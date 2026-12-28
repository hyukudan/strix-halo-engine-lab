// nvcc -std=c++20 -arch=sm_120a -O3 -Xptxas=-v -Iinclude tests/bitplane_w1_cuda_test.cu -o w1
#include "strix/moe/bitplane_w1_cuda.cuh"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>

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

int main() {
    cudaDeviceProp dev{};
    check(cudaGetDeviceProperties(&dev, 0));
    std::printf("GPU 0 %s\n", dev.name);
    if (dev.major != 12 || dev.minor != 0) return 1;
    int resident = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, bitplane_w1_detail::split_and_bound, 128, 0));
    std::printf("resident blocks/SM %d at 128 threads\n", resident);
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
                const auto code = static_cast<std::uint8_t>(restored[i/2] >> (4 * (i%2)));
                dot += e2m1_nibble_to_fp32(code) * e8m0_to_fp32(p->scales[b]) * p->x[b][i];
            }
            if (std::memcmp(restored, p->codes[b], 16) ||
                std::memcmp(&ref, &p->bounds[b], sizeof(ref)) || static_cast<std::uint8_t>(skip) != p->skip[b] ||
                (conf == kBitplaneConfExact && skip && !(dot <= p->tau[b]))) {
                std::fprintf(stderr, "Mismatch block %u conf %.2f\n", b, conf);
                return 1;
            }
            skips += skip;
        }
        if (!skips || skips == n) return 1;
        std::printf("conf %.2f: %u/%u matches (100%%), %u skips\n", conf, n, n, skips);
    }
    check(cudaFree(p));
}
