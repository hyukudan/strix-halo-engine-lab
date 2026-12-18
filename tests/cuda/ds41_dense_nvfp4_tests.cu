// deepseek41 binding of nvfp4-a8-v1 (strix/cuda/ds41_dense_nvfp4.hpp): the two-tensor site image == the shared host
// converter oracle per tensor, and the GEMV on ds41's A8 rows (row-major deltas, row stride wider than K, grouped
// column slices) == the shared host GEMV oracle bit for bit at sizes through 65 rows, every row equal to its one-row value.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "strix/cuda/core/nvfp4_a8.hpp"
#include "strix/cuda/ds41_core.hpp"
#include "strix/cuda/ds41_dense_nvfp4.hpp"

namespace a8 = strix::cuda::core::nvfp4_a8;
using namespace strix::ds41::cuda;

namespace {

int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { ++failures; std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

std::uint16_t half_bits(float f) {  // positive normal only (test deltas)
    int e;
    const float m = std::frexp(f, &e);
    const auto man = static_cast<std::uint32_t>(std::lround((m * 2 - 1) * 1024));
    return static_cast<std::uint16_t>(((e - 1 + 15) << 10) | (man & 1023U));
}

std::vector<std::uint8_t> make_q8(std::uint32_t n, std::uint32_t k, float scale, std::mt19937& rng) {
    std::vector<std::uint8_t> q(std::size_t{n} * (k / 32) * 34);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> d(1e-4F * scale, 3e-2F * scale);
    for (std::size_t b = 0; b < q.size() / 34; ++b) {
        std::uint16_t h = half_bits(d(rng));
        if (b % 97 == 5) h = 0;
        std::memcpy(&q[b * 34], &h, 2);
        for (int j = 0; j < 32; ++j) q[b * 34 + 2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(code(rng)));
    }
    return q;
}

struct HostImage {
    std::vector<std::uint8_t> codes, scales;
    float ts = 0;
};
HostImage host_image(const std::vector<std::uint8_t>& q8, std::uint32_t n, std::uint32_t k) {
    HostImage h;
    h.codes.resize(std::size_t{n} * k / 2);
    h.scales.resize(std::size_t{n} * k / 16);
    a8::reference_convert_q8_0(q8.data(), n, k, h.codes.data(), h.scales.data(), &h.ts);
    return h;
}

// rows x stride A8 rows of random activations (ds41's quantizer, the exact route's operand)
void make_a8(A8Buffer& a, std::uint32_t rows, std::uint32_t stride, std::mt19937& rng) {
    std::vector<float> x(std::size_t{rows} * stride);
    std::normal_distribution<float> nd(0, 1);
    for (auto& v : x) v = nd(rng);
    DeviceBuffer<float> dx(x.size());
    dx.upload(x);
    a.resize(rows, stride);
    enqueue_quantize_a8({dx.get(), rows, stride, 0, a.view()}, nullptr);
    STRIX_CUDA_CHECK(cudaDeviceSynchronize());
}

// Two source tensors (q_a + kv form) in one site: image == per-tensor oracle; GEMV == oracle (x stride > K).
void test_site(std::mt19937& rng) {
    constexpr std::uint32_t k = 2048, n0 = 48, n1 = 80, stride = k + 64, maxr = 33;
    const auto q0 = make_q8(n0, k, 1.0F, rng), q1 = make_q8(n1, k, 7.0F, rng);
    std::vector<std::uint8_t> cat(q0);
    cat.insert(cat.end(), q1.begin(), q1.end());
    DeviceBuffer<std::uint8_t> dq(cat.size());
    dq.upload(cat);
    DeviceBuffer<float> scratch(1);
    Nvfp4DenseBuffer site;
    const std::uint32_t rows_of[2] = {n0, n1};
    site.convert(dq.get(), rows_of, k, scratch.get(), nullptr);
    STRIX_CUDA_CHECK(cudaDeviceSynchronize());
    const HostImage h0 = host_image(q0, n0, k), h1 = host_image(q1, n1, k);
    const auto dc = site.codes.download(), ds = site.scales.download();
    CHECK(std::memcmp(dc.data(), h0.codes.data(), h0.codes.size()) == 0 &&
              std::memcmp(dc.data() + h0.codes.size(), h1.codes.data(), h1.codes.size()) == 0, "site codes differ from the oracle");
    CHECK(std::memcmp(ds.data(), h0.scales.data(), h0.scales.size()) == 0 &&
              std::memcmp(ds.data() + h0.scales.size(), h1.scales.data(), h1.scales.size()) == 0, "site scales differ from the oracle");
    const auto v = site.view();
    CHECK(v.segments == 2 && v.segment_end[0] == n0 && v.segment_end[1] == n0 + n1, "site segments");
    CHECK(std::memcmp(&v.tensor_scale[0], &h0.ts, 4) == 0 && std::memcmp(&v.tensor_scale[1], &h1.ts, 4) == 0, "site tensor scales");

    A8Buffer a;
    make_a8(a, maxr, stride, rng);
    const auto hcodes = a.codes.download();
    const auto hdel = a.deltas.download();
    std::vector<float> one;
    for (const std::uint32_t rows : {1U, 2U, 3U, 4U, 5U, 8U, 9U, 16U, 33U}) {
        DeviceBuffer<float> out(std::size_t{rows} * (n0 + n1));
        Nvfp4A8View g;
        g.weight = v;
        g.count = n0 + n1;
        g.x = a.view();
        g.x.rows = rows;
        g.out = out.get();
        enqueue_nvfp4_a8(g, nullptr);
        const auto got = out.download();
        std::size_t bad = 0;
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t o = 0; o < n0 + n1; ++o) {
                const bool s1 = o >= n0;
                const std::uint32_t i = s1 ? o - n0 : o;
                const HostImage& h = s1 ? h1 : h0;
                const float y = a8::reference_dot(h.codes.data() + std::size_t{i} * k / 2, h.scales.data() + std::size_t{i} * k / 16, h.ts,
                                                  hcodes.data() + std::size_t{r} * stride, hdel.data() + std::size_t{r} * stride / 32, k);
                bad += std::memcmp(&y, &got[std::size_t{r} * (n0 + n1) + o], 4) != 0;
            }
        CHECK(bad == 0, "site rows %u: %zu outputs differ from the host oracle", rows, bad);
        if (rows == 1U) one.assign(got.begin(), got.end());
        CHECK(std::memcmp(one.data(), got.data(), one.size() * 4) == 0, "site rows %u: row 0 differs from the one-row value", rows);
    }
    std::printf("site %u + %u x %u: image == oracle, GEMV == oracle at rows 1..33\n", n0, n1, k);
}

// Grouped site (attn_output_a form): output o reads columns [(o / per_group) * k, + k) of the row.
template<unsigned per_group>
void test_grouped(std::mt19937& rng) {
    constexpr std::uint32_t k = 1024, groups = 4, n = groups * per_group, maxr = 65;
    const auto q = make_q8(n, k, 1.0F, rng);
    DeviceBuffer<std::uint8_t> dq(q.size());
    dq.upload(q);
    DeviceBuffer<float> scratch(1);
    Nvfp4DenseBuffer site;
    const std::uint32_t rows_of[1] = {n};
    site.convert(dq.get(), rows_of, k, scratch.get(), nullptr);
    const HostImage h = host_image(q, n, k);
    A8Buffer a;
    make_a8(a, maxr, groups * k, rng);
    const auto hcodes = a.codes.download();
    const auto hdel = a.deltas.download();
    for (const std::uint32_t rows : {1U, 2U, 6U, 9U, 32U, 65U}) {
        DeviceBuffer<float> out(std::size_t{rows} * n);
        Nvfp4A8View g;
        g.weight = site.view();
        g.count = n;
        g.per_group = per_group;
        g.x = a.view();
        g.x.rows = rows;
        g.out = out.get();
        enqueue_nvfp4_a8(g, nullptr);
        const auto got = out.download();
        std::size_t bad = 0;
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t o = 0; o < n; ++o) {
                const std::size_t col = std::size_t{o / per_group} * k, at = std::size_t{r} * groups * k + col;
                const float y = a8::reference_dot(h.codes.data() + std::size_t{o} * k / 2, h.scales.data() + std::size_t{o} * k / 16, h.ts,
                                                  hcodes.data() + at, hdel.data() + at / 32, k);
                bad += std::memcmp(&y, &got[std::size_t{r} * n + o], 4) != 0;
            }
        CHECK(bad == 0, "grouped rows %u: %zu outputs differ from the host oracle", rows, bad);
    }
    std::printf("grouped %u x %u (%u groups): GEMV == oracle at rows 1..65\n", n, k, groups);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 0;
    }
    std::mt19937 rng(20261217U);
    try {
        test_site(rng);
        test_grouped<64>(rng);
        test_grouped<6>(rng);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
