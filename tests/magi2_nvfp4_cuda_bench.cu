// nvcc -std=c++20 -O3 --fmad=false -arch=sm_120a -Xptxas=-v -Iinclude -Isrc/cuda/core tests/magi2_nvfp4_cuda_bench.cu
#include "moe_microscaled_high_even.cuh"
#include "strix/models/magi2/magi2_nvfp4_cuda.cuh"
#include "strix/lowprec/nvfp4_high_even_view.hpp"
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace gpu = strix::cuda_core::high_even;
using namespace strix::magi2;
using Slot = Nvfp4Slot;
constexpr int batch = 8, h = Slot::hidden, m = Slot::inter;
static_assert(slot_bytes == 1769472);

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

template<class T>
T* device(size_t n, const T* src = nullptr) {
    T* p{};
    check(cudaMalloc(&p, n * sizeof(T)));
    if (src) check(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template<class T>
void verify(const char* label, const std::vector<T>& ref, const T* p, size_t count) {
    std::vector<T> got(count);
    check(cudaMemcpy(got.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    size_t errors = 0;
    float worst = 0;
    for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&got[i], &ref[i], sizeof(T))) ++errors;
        worst = std::max(worst, std::abs(float(got[i]) - float(ref[i])));
    }
    std::printf("%s n=%zu mismatches=%zu max_err=%g\n", label, count, errors, worst);
    if (errors || !std::isfinite(worst)) std::exit(1);
}

template<bool Gate>
void reference(Slot slots, const unsigned char* host, const float2* scales,
               const float* input, float* output) {
    constexpr int rows = Gate ? 2 * m : h, k = Gate ? h : m;
    constexpr int part = Gate ? 0 : 2;
    std::vector<float> weights(batch * rows * k);
    for (int e = 0; e < batch; ++e) {
        const auto* base = host + e * slot_bytes;
        const float secondary = Gate ? scales[e].x : scales[e].y;
        strix::lowprec::Nvfp4HighEvenView view{1, rows, k,
            {base + slot_offsets[part], span_bytes[part]},
            {base + slot_offsets[part + 1], span_bytes[part + 1]}, {&secondary, 1}};
        const float* x = input + (Gate ? 0 : e * k);
        for (int r = 0; r < rows; ++r) {
            float lanes[32]{};
            for (int i = 0; i < k; ++i) {
                const float w = view.at(0, r, i);
                weights[(e * rows + r) * k + i] = w;
                auto& a = lanes[i / 2 % 32];
                a = std::fma(w, x[i], a);
            }
            for (int d = 16; d; d /= 2)
                for (int i = 0; i < d; ++i) lanes[i] += lanes[i + d];
            if constexpr (Gate) {
                auto& a = output[e * m + r % m];
                a = r < m ? lanes[0] : strix::moe::declared_math::swiglu_clamped(a, lanes[0], INFINITY);
            } else output[e * h + r] = lanes[0];
        }
    }
    auto* fp = device<float>(weights.size());
    gpu::unpack<Gate><<<dim3(rows, batch), 256>>>(slots, fp);
    check(cudaGetLastError());
    verify("fp32", weights, fp, weights.size());
    check(cudaFree(fp));
    std::vector<__nv_bfloat16> rounded(weights.begin(), weights.end());
    auto* bf = device<__nv_bfloat16>(weights.size());
    gpu::unpack<Gate><<<dim3(rows, batch), 256>>>(slots, bf);
    check(cudaGetLastError());
    verify("bf16", rounded, bf, rounded.size());
    check(cudaFree(bf));
}

int main() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s sm_%d%d\n", prop.name, prop.major, prop.minor);
    if (prop.major != 12 || prop.minor != 0) return 1;
    int blocks{};
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gpu::project<true, Slot>, 128, 0));
    std::printf("gate blocks/SM=%d\n", blocks);
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gpu::project<false, Slot>, 128, 0));
    std::printf("down blocks/SM=%d\n", blocks);

    std::mt19937 rng(173);
    std::vector<unsigned char> host(batch * slot_bytes);
    float2 scales[batch];
    std::uniform_real_distribution<float> secondary(0.0001f, 0.0005f);
    for (int e = 0; e < batch; ++e) {
        scales[e] = make_float2(secondary(rng), secondary(rng));
        for (size_t j = 0; j < 4; ++j)
            for (size_t i = slot_offsets[j]; i < slot_offsets[j + 1]; ++i)
                host[e * slot_bytes + i] = static_cast<unsigned char>(rng() % (j % 2 ? 127 : 256));
    }
    float input[h];
    for (auto& v : input) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    Slot slots{device(host.size(), host.data()), device(batch, scales)};
    auto* x = device(h, input);
    auto* act = device<float>(batch * m);
    auto* out = device<float>(batch * h);
    std::vector<float> mid(batch * m), result(batch * h);
    reference<true>(slots, host.data(), scales, input, mid.data());
    reference<false>(slots, host.data(), scales, mid.data(), result.data());
    for (int n : {1, batch}) {
        check(gpu::experts(slots, n, x, act, out));
        verify("swiglu", mid, act, n * m);
        verify("down", result, out, n * h);
    }

    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int n : {1, batch}) {
        auto run = [&] { check(gpu::experts(slots, n, x, act, out)); };
        for (int i = 0; i < 200; ++i) run();
        std::array<float, 11> times{};
        constexpr int repeats = 500;
        for (auto& t : times) {
            check(cudaEventRecord(start));
            for (int i = 0; i < repeats; ++i) run();
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            check(cudaEventElapsedTime(&t, start, stop));
            t /= repeats;
        }
        std::sort(times.begin(), times.end());
        const double ms = times[times.size() / 2];
        std::printf("BASE n=%d median_ms=%.8f range=[%.8f,%.8f] ms/expert=%.8f effective_GB/s=%.2f\n",
                    n, ms, times.front(), times.back(), ms / n, n * slot_bytes / (ms * 1e6));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(x));
    check(cudaFree(act));
    check(cudaFree(out));
    check(cudaFree(const_cast<float2*>(slots.secondary)));
    check(cudaFree(const_cast<unsigned char*>(slots.slots)));
}
