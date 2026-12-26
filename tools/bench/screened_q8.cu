#include "strix/cuda/core/screened_q8.hpp"
#include "strix/cuda/ds41_core.hpp"
#include "strix/head_argmax.hpp"
#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <cmath>

using namespace strix::ds41::cuda;
namespace screen = strix::cuda::core::screened_q8;

namespace {
constexpr unsigned V = 129280, K = 5120, G = K / 32;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

__device__ unsigned mix(unsigned a) {
    a = (a ^ (a >> 16)) * 0x7feb352dU;
    a = (a ^ (a >> 15)) * 0x846ca68bU;
    return a ^ (a >> 16);
}

__global__ void init(unsigned char* raw, A8Rows x) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V * G) return;
    unsigned h = mix(i + 17);
    auto* p = raw + i * 34;
    p[0] = h;
    p[1] = 32 + ((h >> 8) % 4) + ((h >> 31) << 7);
    for (unsigned j = 0; j < 32; ++j) p[j + 2] = mix(i * 32 + j);
    if (i < 8 * G) {
        x.deltas[i] = 0.00001f * (100 + i % 23);
        for (unsigned j = 0; j < 32; ++j) x.codes[i * 32 + j] = mix(i * 32 + j + 1234567);
    }
}
}  // namespace

int main() {
    DeviceBuffer<unsigned char> raw(V * G * 34);
    A8Buffer a;
    a.resize(8, K);
    init<<<(V * G + 255) / 256, 256>>>(raw.get(), a.view());
    Q8TiledBuffer image;
    image.repack(raw.get(), V, K, nullptr);
    DeviceBuffer<unsigned char> storage(screen::bytes(image.view())), partial(strix::head_argmax::workspace_bytes(8));
    screen::prepare(image.view(), storage.get(), nullptr);
    DeviceBuffer<float> logits(8 * V);
    DeviceBuffer<unsigned> pick(3 * 8);
    Q8A8View v;
    v.tiled = image.view();
    v.count = V;
    v.x = a.view();
    v.out = logits.get();
    auto run = [&](bool enabled) {
        if (enabled) screen::enqueue(v.tiled, v.x, storage.get(), v.out, nullptr);
        else enqueue_q8_0_a8(v, nullptr);
        enqueue_argmax({v.out, v.x.rows, V, 0, 0, pick.get(), partial.get()}, nullptr);
    };
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    auto time = [&](bool enabled) {
        for (int i = 0; i < 5; ++i) run(enabled);
        check(cudaEventRecord(start));
        for (int i = 0; i < 50; ++i) run(enabled);
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        return ms * 1000 / 50;
    };
    for (unsigned r = 1; r <= 12; ++r) {
        v.x.rows = r <= 8 ? r : 2;
        if (r == 9) check(cudaMemset(v.x.codes, 0, K)); // all tied
        if (r == 12) {
            // Duplicate the winning weight row. All other rows should
            // also be replayed, including those outside the certificate.
            init<<<(V * G + 255) / 256, 256>>>(raw.get(), a.view());
            run(false);
            unsigned best;
            check(cudaMemcpy(&best, pick.get() + 1, 4, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(raw.get() + (best ^ 1U) * G * 34, raw.get() + best * G * 34,
                             G * 34, cudaMemcpyDeviceToDevice));
            image.repack(raw.get(), V, K, nullptr);
            v.tiled = image.view();
            screen::prepare(v.tiled, storage.get(), nullptr);
            v.x.rows = 1;
        } else if (r >= 10) {
            float bad = r == 10 ? NAN : FLT_MAX;
            check(cudaMemcpy(v.x.deltas + G, &bad, sizeof(float), cudaMemcpyHostToDevice));
        }
        unsigned n = V * v.x.rows;
        std::vector<float> full(n), result(n);
        unsigned ref[24], got[24];
        auto size = 12 * v.x.rows;
        run(false);
        check(cudaMemcpy(ref, pick.get(), size, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(full.data(), v.out, n * 4, cudaMemcpyDeviceToHost));
        run(true);
        check(cudaMemcpy(got, pick.get(), size, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(result.data(), v.out, n * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(ref, got, size)) throw std::runtime_error("pick mismatch");
        unsigned eliminated = 0;
        for (unsigned i = 0; i < n; ++i) {
            if (result[i] == -FLT_MAX) ++eliminated;
            else if (std::memcmp(&full[i], &result[i], 4) && !(std::isnan(full[i]) && std::isnan(result[i])))
                throw std::runtime_error("rescore mismatch");
        }
        if (r <= 8 && eliminated < 0.98 * n) throw std::runtime_error("pruning regression");
        if (r >= 10 && eliminated) throw std::runtime_error("unsafe prune");
        std::printf("case=%u R=%u identity=100%% prune=%.5f%%", r, v.x.rows, 100.0 * eliminated / n);
        if (r == 1 || r == 6) {
            float base[7], screened[7];
            for (int i = 0; i < 7; ++i) {
                base[i] = time(false);
                screened[i] = time(true);
            }
            std::sort(base, base + 7);
            std::sort(screened, screened + 7);
            std::printf(" full_us=%.3f screened_us=%.3f", base[3], screened[3]);
        }
        std::puts("");
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}
