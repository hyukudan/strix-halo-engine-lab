// No-model identity gate. A and B run in one binary on identical data. Every
// output byte and trailing guard must match before the optional ABBA timings.
#include <hip/hip_runtime.h>
#include "attn_core/dense_flash_prefill_panel.hpp"
#include "core/f16_tile_gemm_rows.hpp"
#include "core/fma_rows.hpp"
#include "core/lowprec_hip/f16_panel_launch.hpp"
#include "core/microscaled_f16_panel.hpp"
#include "vision/patch_output.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace core = strix::core;
namespace panel = core::f16_tile_gemm::panel;
namespace tile = core::f16_tile_gemm::rows;
namespace attn = strix::attn_core::dense::panel;

void ok(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

template<class T> struct Buffer {
    T* p = nullptr;
    std::size_t n;
    explicit Buffer(std::size_t count) : n(count) { ok(hipMalloc(&p, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) { set(v); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { (void)hipFree(p); }
    void set(const std::vector<T>& v) {
        if (v.size() != n) throw std::runtime_error("upload size");
        ok(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> out(n);
        ok(hipMemcpy(out.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

template<class T>
void same(const std::vector<T>& a, const std::vector<T>& b, const char* op) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0)
        throw std::runtime_error(std::string(op) + " byte mismatch");
}

template<class T> std::vector<T> values(std::size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> d(-0.25F, 0.25F);
    std::vector<T> data(n);
    for (auto& x : data) x = static_cast<T>(d(gen));
    return data;
}

bool bench = false;
template<class T, class Run>
void compare(const char* name, std::size_t n, Run run) {
    constexpr unsigned guard = 32;
    const auto init = values<T>(n + guard, 197);
    Buffer<T> dst(init);
    run(false, dst.p);
    ok(hipGetLastError());
    const auto want = dst.get();
    same(std::vector<T>(init.end() - guard, init.end()), std::vector<T>(want.end() - guard, want.end()), "guard");
    if (std::memcmp(init.data(), want.data(), n * sizeof(T)) == 0) throw std::runtime_error("empty reference");
    dst.set(init);
    run(true, dst.p);
    ok(hipGetLastError());
    same(want, dst.get(), name);
    if (!bench) return;
    hipEvent_t start{}, stop{};
    ok(hipEventCreate(&start));
    ok(hipEventCreate(&stop));
    for (unsigned repeat = 0; repeat < 3; ++repeat)
        for (bool candidate : {false, true, true, false}) {
            dst.set(init);
            ok(hipEventRecord(start));
            run(candidate, dst.p);
            ok(hipGetLastError());
            ok(hipEventRecord(stop));
            ok(hipEventSynchronize(stop));
            float ms = 0;
            ok(hipEventElapsedTime(&ms, start, stop));
            same(want, dst.get(), name);
            std::printf("EXACT %s elements=%zu arm=%c ms=%.6f\n", name, n, candidate ? 'B' : 'A', double(ms));
        }
    ok(hipEventDestroy(stop));
    ok(hipEventDestroy(start));
}

void expansion() {
    using core::microscaled_f16::panel::expand_kernel;
    constexpr unsigned rows = 32, k = 17 * 16;
    constexpr float mag[] = {0, 0.5F, 1, 1.5F, 2, 3, 4, 6};
    std::vector<unsigned char> codes(rows * k / 2), scales(rows * k / 16);
    std::vector<_Float16> expected(rows * k);
    for (unsigned i = 0; i < scales.size(); ++i) {
        const unsigned n = i / 17, col = i % 17;
        scales[i] = static_cast<unsigned char>(i);
        const unsigned e = (i >> 3) & 15, m = i & 7;
        float s = e ? std::ldexp(float(8 + m), int(e) - 10) : std::ldexp(float(m), -9);
        if (i & 128) s = -s;
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned v = (j + i) % 16;
            codes[8 * i + j / 2] |= static_cast<unsigned char>(v << (j % 2 ? 0 : 4));
            expected[(n / 16 * 17 + col) * 256 + n % 16 * 16 + j] =
                static_cast<_Float16>((v & 8 ? -mag[v & 7] : mag[v & 7]) * s);
        }
    }
    Buffer<unsigned char> dc(codes), ds(scales);
    auto run = [&](bool tiled, _Float16* out) {
        if (tiled) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (expand_kernel<true>), dim3(2, 2), dim3(256), 0, nullptr,
                                        dc.p, ds.p, rows, k, out);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (expand_kernel<false>), dim3(2, 2), dim3(256), 0, nullptr,
                                  dc.p, ds.p, rows, k, out);
    };
    Buffer<_Float16> dst(expected.size());
    run(true, dst.p);
    ok(hipGetLastError());
    same(expected, dst.get(), "E2M1 signed products");
    compare<_Float16>("expand", expected.size(), run);
}

template<bool Accumulate> void gemm(unsigned rows, bool split) {
    constexpr unsigned n = 272, k = 160;
    Buffer<_Float16> w(values<_Float16>(n * k, 1)), x(values<_Float16>(rows * k * (1 + unsigned(split)), 2));
    Buffer<float> scale(values<float>(n, 3)), bias(values<float>(n, 4));
    compare<float>(split ? "K16-split" : "K16", rows * n, [&](bool pipe, float* out) {
        panel::launch<Accumulate>(w.p, x.p, rows, n, k, scale.p, bias.p, out, split, pipe, nullptr);
    });
}

template<bool Split> void attention(unsigned rows) {
    constexpr unsigned heads = 2, d = 72;
    const unsigned padded = (rows + 31) / 32 * 32;
    const std::size_t qsize = heads * padded * 80, osize = heads * rows * d;
    const std::size_t size = qsize * (1 + unsigned(Split));
    Buffer<_Float16> q(values<_Float16>(size, 10)), k(values<_Float16>(size, 11)), v(values<_Float16>(size, 12));
    compare<_Float16>(Split ? "attention-split" : "attention", osize * (1 + unsigned(Split)), [&](bool grouped, _Float16* out) {
        const auto enqueue = [&]<unsigned Waves>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (attn::attention_kernel<80, 1, false, Split, Split, Split, Waves>),
                dim3((rows + 16 * Waves - 1) / (16 * Waves), heads), dim3(32 * Waves), 0, nullptr,
                q.p, k.p, v.p, rows, padded, 0.11785113019775792F, d, static_cast<const float*>(nullptr),
                out, Split ? osize : 0U, qsize, qsize, attn::Probe{});
        };
        if (grouped) enqueue.template operator()<4>();
        else enqueue.template operator()<1>();
    });
}

template<unsigned Mode> void row_tiles() {
    struct Dense {};
    constexpr unsigned m = 4097, n = 512, k = 64, cols = Mode == 3 ? n / 2 : n;
    Buffer<_Float16> a(values<_Float16>(m * k, 21)), w(values<_Float16>(n * k, 22)), b(values<_Float16>(n, 23));
    compare<_Float16>("grouped", m * cols, [&](bool grouped, _Float16* out) {
        const auto g = tile::GroupedRaster::grid((m + 127) / 128, n / 128, grouped);
        STRIX_HIP_LAUNCH(Rdna3Layout, tile::gemm_tiled_kernel<128, 128, Mode, false, Dense>
            <<<dim3(g.x, g.y), 128>>>(a.p, k, w.p, b.p, nullptr, out, cols, m, n, k, Dense{}));
    });
}

void fp32_rows(unsigned in, unsigned rows, unsigned out) {
    const auto x = values<float>(rows * in, 30), w = values<float>(out * in, 31);
    std::vector<float> want((rows + 2) * out, -777.25F);
    Buffer<float> dx(x), dw(w), dy(want);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned n = 0; n < out; ++n) {
            float a[8]{};
            for (unsigned k = 0; k < in; ++k) a[k % 8] += x[r * in + k] * w[n * in + k];
            want[r * out + n] = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        }
    core::fma_rows::launch_interleaved8(dx.p, dw.p, dy.p, in, out, rows, nullptr);
    ok(hipGetLastError());
    same(want, dy.get(), "FP32 eight sums");
}

void patches(unsigned steps) {
    using namespace strix::vision;
    const unsigned blocks = (steps + 4) / 5;
    const PatchOutput<16, 4, 5, 3> shape{2, 3, 5, 4 * steps - 3 * blocks, {0.25F, 0.5F, 0.125F}, {0.3F, 0.25F, 0.5F}};
    auto pr = values<_Float16>((steps * 6 + blocks * 5) * 3072, 32);
    for (auto& v : pr) v *= static_cast<_Float16>(16);
    const auto pixels = shape.plane() * shape.frames;
    std::vector<float> planar(3 * pixels, -1.0F);
    std::vector<std::uint8_t> rgb(3 * pixels, 0);
    unsigned frame = 0, row = 0;
    for (unsigned t = 0; t < steps; ++t) {
        if (t && t % 5 == 0) row += 5;
        for (unsigned pt = t % 5 ? 0U : 3U; pt < 4; ++pt, ++frame)
            for (unsigned patch = 0; patch < 6; ++patch)
                for (unsigned c = 0; c < 3; ++c)
                    for (unsigned j = 0; j < 256; ++j) {
                        const float x = float(pr[((row + patch) * 12 + 4 * c + pt) * 256 + j]);
                        const float u = std::clamp(x * shape.scale[c] + shape.offset[c], 0.0F, 1.0F);
                        const auto i = frame * shape.plane() + (patch / 3 * 16 + j / 16) * 48 + patch % 3 * 16 + j % 16;
                        planar[c * pixels + i] = u;
                        rgb[3 * i + c] = static_cast<std::uint8_t>(255.0F * u);
                    }
        row += 6;
    }
    Buffer<_Float16> src(pr);
    Buffer<float> dst(planar.size());
    Buffer<std::uint8_t> bytes(rgb.size());
    const dim3 grid(static_cast<unsigned>((shape.plane() + 1023) / 1024), shape.frames);
    STRIX_HIP_LAUNCH(Rdna3Layout, patch_output_kernel<<<grid, 256>>>(src.p, shape, dst.p));
    ok(hipGetLastError());
    STRIX_HIP_LAUNCH(Rdna3Layout, patch_output_kernel<<<grid, 256>>>(src.p, shape, bytes.p));
    ok(hipGetLastError());
    same(planar, dst.get(), "patch FP32");
    same(rgb, bytes.get(), "patch RGB24");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
        if (argc != 1 && !bench) throw std::invalid_argument("expected [--bench]");
        expansion();
        for (unsigned n : {1U, 17U, 31U, 32U, 33U, 63U, 64U, 65U, 129U}) {
            attention<true>(n);
            attention<false>(n);
            for (bool split : {false, true}) {
                gemm<true>(n, split);
                gemm<false>(n, split);
            }
        }
        row_tiles<0>();
        row_tiles<3>();
        fp32_rows(8, 1, 1);
        fp32_rows(24, 65, 33);
        fp32_rows(2048, 127, 64);
        fp32_rows(8192, 9, 97);
        for (unsigned steps : {1U, 5U, 6U, 37U}) patches(steps);
        std::puts("vision schedules: EXACT");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vision schedules: %s\n", e.what());
        return 1;
    }
}
