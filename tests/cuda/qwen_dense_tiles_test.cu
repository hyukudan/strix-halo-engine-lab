#include "strix/cuda/qwen_dense.hpp"
#include "../../src/cuda/models/qwen/qwen_dense_tiles.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace dn = strix::cuda::qwen_dense;
namespace cc = strix::cuda_core;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T> static T* buffer(std::size_t count) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, count * sizeof(T)));
    return p;
}

int main() {
    if (!cc::nvfp4_supported()) return 77;
    constexpr unsigned k = 128, n = 128, rows = 9, pitch = 16, stride = 2 * n + 3;
    auto* codes = buffer<std::int8_t>(rows * k);
    auto* delta = buffer<float>(pitch * (k / 32));
    auto* x = buffer<float>(rows * k);
    auto* w = buffer<float>(n * k);
    auto* q8 = buffer<unsigned char>(2 * n * (k / 32) * 34);
    auto* out = buffer<float>(rows * stride);
    auto* ref = buffer<float>(rows * n);
    auto* data = buffer<unsigned char>(cc::nvfp4_bytes(n, k));
    dn::DecodeTiles tiles;
    tiles.scratch = buffer<float>(dn::DecodeTiles::chunk * (k + n));
    for (unsigned r = 0; r < rows; ++r) {
        out[r * stride + 2 * n] = -1;
        for (unsigned i = 0; i < k; ++i) {
            codes[r * k + i] = 1 + i % 3;
            delta[i / 32 * pitch + r] = float(1 + r + i / 32);
            x[r * k + i] = codes[r * k + i] * delta[i / 32 * pitch + r];
        }
    }
    // Unit FP16 block scale. The 5s round to a different FP4 value alongside the 6s.
    for (unsigned i = 0; i < 2 * n * k; ++i) {
        auto* block = q8 + i / 32 * 34;
        block[0] = 0;
        block[1] = 0x3c;
        block[2 + i % 32] = i < n * k ? (i % 16 == (i / k) % 16 ? 5 : 6) : 1;
        if (i < n * k) w[i] = block[2 + i % 32];
    }
    cc::DenseWeight tile{data, cc::WeightFormat::nvfp4, n, k, 1.f, 1};
    check(cc::nvfp4_quantize_f32(w, n, k, data, &tile.gscale, nullptr));
    tiles.weights.emplace(q8, tile);
    check(cc::nvfp4_dense_rows(tile, x, ref, rows, nullptr, nullptr));
    dn::Site site{};
    site.width = k;
    site.segments = 2;
    site.segment[0] = {q8, n, out, stride};
    site.segment[1] = {q8 + n * (k / 32) * 34, n, out + n, stride};
    for (bool decode : {true, false}) {
        if (decode) {
            dn::TileScope scope(&tiles);
            check(dn::project(nullptr, site, rows, codes, delta, pitch));
        } else {
            check(dn::project(nullptr, site, rows, codes, delta, pitch));
        }
        check(cudaDeviceSynchronize());
        for (unsigned r = 0; r < rows; ++r) {
            float sum = 0;
            for (unsigned i = 0; i < k; ++i) {
                sum += x[r * k + i];
            }
            for (unsigned j = 0; j < n; ++j) {
                float dense = 0;
                for (unsigned i = 0; i < k; ++i) dense += x[r * k + i] * w[j * k + i];
                const float y = out[r * stride + j];
                if (y != (decode ? ref[r * n + j] : dense) || (decode && y == dense) ||
                    !(std::abs(y - dense) <= 0.02f * dense) || out[r * stride + n + j] != sum ||
                    out[r * stride + 2 * n] != -1) {
                    std::fprintf(stderr, "decode=%d row=%u col=%u got=%g packed=%g dense=%g\n",
                                 decode, r, j, y, ref[r * n + j], dense);
                    return 1;
                }
            }
        }
    }
    std::puts("PASS NVFP4 decode, mixed Q8 segment, pitch, stride and scope exit");
}
