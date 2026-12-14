// kRows2 form of the shared Q8_0 x A8 dense core (core/f16_dense_q8a8.hpp, core's kWaveRowTiles = 2): every output
// must have the bits of the one-row-tile form. Same binary, explicit forms (enqueue's `form` argument), synthetic Q8_0
// weights and A8 rows on the Hy4 prompt-window shapes: full and partial row blocks (dead waves, a wave whose second row
// tile is past the last row), 16-tile CTA columns with remainder launches, 8- and 16-wave CTAs, both stager forms, the
// Linear epilogue (bias), accumulation, the operand-image store and the batched form. Negative control: one changed
// weight byte must be detected. Prints per-shape ms of both forms (scheduling information, not a speed claim).
// Device test: GPU required (no ctest registration).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "attn_core/cache_rows.hpp"
#include "core/f16_dense_q8a8.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace q8 = strix::core::f16_dense_tall::q8a8;
using Image = strix::attn_core::cache_rows::ImageEpilogue;

void check(hipError_t result) {
    if (result != hipSuccess) {
        std::fprintf(stderr, "FAIL HIP %s\n", hipGetErrorString(result));
        std::exit(1);
    }
}
template <class T> struct Buffer {
    T* pointer = nullptr;
    std::size_t count;
    explicit Buffer(std::size_t n) : count(n) { check(hipMalloc(&pointer, n * sizeof(T))); }
    ~Buffer() { (void)hipFree(pointer); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& data) { check(hipMemcpy(pointer, data.data(), count * sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> download() const {
        std::vector<T> data(count);
        check(hipMemcpy(data.data(), pointer, count * sizeof(T), hipMemcpyDeviceToHost));
        return data;
    }
};

struct Shape {
    unsigned in, outputs, rows, batch, waves;
};

std::uint32_t mix(std::uint64_t i) {
    i = (i ^ (i >> 33U)) * 0xff51afd7ed558ccdULL;
    i = (i ^ (i >> 33U)) * 0xc4ceb9fe1a85ec53ULL;
    return static_cast<std::uint32_t>(i ^ (i >> 33U));
}

// Runs `launch(form)` for the incumbent form and its kRows2 twin from the same initial output and compares the bytes.
template <class T, class Launch>
bool same(Buffer<T>& out, const std::vector<T>& init, unsigned form, const Launch& launch) {
    out.upload(init);
    launch(form);
    check(hipGetLastError());
    const auto expected = out.download();
    out.upload(init);
    launch(form | q8::kRows2);
    check(hipGetLastError());
    const auto candidate = out.download();
    return std::memcmp(expected.data(), candidate.data(), sizeof(T) * out.count) == 0;
}

bool run(const Shape& sh, bool timing) {
    const unsigned bytes_per_row = sh.in / 32U * 34U;
    const unsigned x_stride = sh.in * sh.batch, out_stride = sh.outputs * sh.batch;
    std::vector<std::uint8_t> weights(std::size_t{out_stride} * bytes_per_row);
    for (std::size_t p = 0; p < weights.size(); p += 34U) {
        const std::uint16_t scale = static_cast<std::uint16_t>(0x1c00U + mix(p) % 0x0c00U);  // FP16 scales 2^-8 .. ~2^-5
        std::memcpy(weights.data() + p, &scale, sizeof(scale));
        for (unsigned j = 0; j < 32; ++j) weights[p + 2U + j] = static_cast<std::uint8_t>(mix(p * 37U + j));
    }
    std::vector<std::int8_t> codes(std::size_t{sh.rows} * x_stride);
    for (std::size_t j = 0; j < codes.size(); ++j) codes[j] = static_cast<std::int8_t>(int(mix(j + 7U) % 255U) - 127);
    std::vector<float> deltas(codes.size() / 32U);
    for (std::size_t j = 0; j < deltas.size(); ++j) deltas[j] = static_cast<float>(1U + mix(j + 11U) % 97U) / 8192.0F;
    std::vector<float> bias(sh.outputs), init(std::size_t{sh.rows} * out_stride);
    for (std::size_t j = 0; j < bias.size(); ++j) bias[j] = static_cast<float>(int(mix(j + 3U) % 2001U) - 1000) / 4096.0F;
    for (std::size_t j = 0; j < init.size(); ++j) init[j] = static_cast<float>(int(mix(j + 5U) % 2001U) - 1000) / 1024.0F;
    const std::vector<std::uint16_t> image_init(init.size(), 0xa5a5U);

    Buffer<std::uint8_t> dw(weights.size());
    Buffer<std::int8_t> da(codes.size());
    Buffer<float> dd(deltas.size()), db(bias.size()), out(init.size());
    Buffer<std::uint16_t> image(init.size());
    dw.upload(weights);
    da.upload(codes);
    dd.upload(deltas);
    db.upload(bias);
    q8::View v{};
    v.weight = dw.pointer;
    v.codes = da.pointer;
    v.deltas = dd.pointer;
    v.out = out.pointer;
    v.row_bytes = bytes_per_row;
    v.in = sh.in;
    v.count = sh.outputs;
    v.rows = sh.rows;
    v.x_stride = x_stride;
    v.out_stride = out_stride;
    v.batch = sh.batch;
    v.batch_in = sh.in;
    v.batch_out = sh.outputs;
    v.batch_weight_bytes = std::uint64_t{sh.outputs} * bytes_per_row;

    bool passed = true;
    const auto expect = [&](bool ok, const char* what, unsigned form) {
        if (!ok) std::printf("FAIL in=%u outputs=%u rows=%u batch=%u waves=%u form=%u %s\n", sh.in, sh.outputs, sh.rows, sh.batch,
                             sh.waves, form, what);
        passed &= ok;
    };
    for (unsigned form : {0U, q8::kWPacked}) {
        const auto plain = [&](unsigned f) { q8::enqueue(v, nullptr, sh.waves, f); };
        if (!q8::supported(v)) {
            expect(false, "shape not admitted", form);
            continue;
        }
        expect(same(out, init, form, plain), "raw store", form);
        v.accumulate = 1U;
        expect(same(out, init, form, plain), "accumulate", form);
        v.accumulate = 0U;
        v.round_bf16 = 1U;
        v.bias = sh.batch > 1U ? nullptr : db.pointer;  // a bias is one product's (supported())
        expect(q8::supported(v) && same(out, init, form, plain), "linear epilogue", form);
        v.round_bf16 = 0U;
        v.bias = nullptr;
        if (q8::supported_image(v, image.pointer)) {
            expect(same(image, image_init, form, [&](unsigned f) {
                       q8::enqueue_image<Image>(v, image.pointer, nullptr, nullptr, sh.waves, f);
                   }), "operand image", form);
        }
    }
    if (timing) {
        const auto elapsed = [&](unsigned form) {
            q8::enqueue(v, nullptr, sh.waves, form);
            check(hipDeviceSynchronize());
            std::vector<double> ms;
            for (unsigned rep = 0; rep < 9U; ++rep) {
                const auto begin = std::chrono::steady_clock::now();
                q8::enqueue(v, nullptr, sh.waves, form);
                check(hipDeviceSynchronize());
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
            }
            std::sort(ms.begin(), ms.end());
            return ms[ms.size() / 2U];
        };
        double base = elapsed(q8::kWPacked), rows2 = elapsed(q8::kWPacked | q8::kRows2);  // A B
        rows2 += elapsed(q8::kWPacked | q8::kRows2);                                      // B A
        base += elapsed(q8::kWPacked);
        std::printf("time in=%u outputs=%u rows=%u batch=%u waves=%u one_row_ms=%.4f rows2_ms=%.4f (median of 9, ABBA mean)\n",
                    sh.in, sh.outputs, sh.rows, sh.batch, sh.waves, base / 2.0, rows2 / 2.0);
    }
    std::printf("%s in=%u outputs=%u rows=%u batch=%u waves=%u\n", passed ? "PASS" : "FAIL", sh.in, sh.outputs, sh.rows, sh.batch,
                sh.waves);
    return passed;
}

// One changed weight byte in a 16-tile CTA column must change the kRows2 result (the comparison can fail).
bool negative_control() {
    const Shape sh{256U, 256U, 64U, 1U, 8U};
    const unsigned bytes_per_row = sh.in / 32U * 34U;
    std::vector<std::uint8_t> weights(std::size_t{sh.outputs} * bytes_per_row);
    for (std::size_t p = 0; p < weights.size(); p += 34U) {
        const std::uint16_t scale = 0x2000U;
        std::memcpy(weights.data() + p, &scale, sizeof(scale));
        for (unsigned j = 0; j < 32; ++j) weights[p + 2U + j] = static_cast<std::uint8_t>(mix(p + j));
    }
    std::vector<std::int8_t> codes(std::size_t{sh.rows} * sh.in);
    for (std::size_t j = 0; j < codes.size(); ++j) codes[j] = static_cast<std::int8_t>(int(mix(j) % 255U) - 127);
    std::vector<float> deltas(codes.size() / 32U, 1.0F / 1024.0F);
    Buffer<std::uint8_t> dw(weights.size());
    Buffer<std::int8_t> da(codes.size());
    Buffer<float> dd(deltas.size()), out(std::size_t{sh.rows} * sh.outputs);
    dw.upload(weights);
    da.upload(codes);
    dd.upload(deltas);
    q8::View v{};
    v.weight = dw.pointer;
    v.codes = da.pointer;
    v.deltas = dd.pointer;
    v.out = out.pointer;
    v.row_bytes = bytes_per_row;
    v.in = sh.in;
    v.count = sh.outputs;
    v.rows = sh.rows;
    v.x_stride = sh.in;
    v.out_stride = sh.outputs;
    q8::enqueue(v, nullptr, 8U, q8::kWPacked);
    check(hipGetLastError());
    const auto expected = out.download();
    auto& byte = weights[2U + 5U * std::size_t{bytes_per_row} + 7U];  // output column 5, k = 7
    byte = static_cast<std::uint8_t>(byte ^ 0x40U);
    dw.upload(weights);
    q8::enqueue(v, nullptr, 8U, q8::kWPacked | q8::kRows2);
    check(hipGetLastError());
    const auto changed = out.download();
    const bool detected = std::memcmp(expected.data(), changed.data(), expected.size() * sizeof(float)) != 0;
    std::printf("%s negative control (one weight byte changed: kRows2 output differs)\n", detected ? "PASS" : "FAIL");
    return detected;
}
}  // namespace

int main() {
    bool ok = negative_control();
    // Hy4 prompt-window products (hidden 3072, q_lora 1024, latent 1536, H * v_head 8192) at 2048 rows, plus partial row
    // blocks (1000: the last CTA's waves past row 999; 17 and 40: a wave whose second row tile has no live row), column
    // remainders (576 = 2 x 256 + 64, 1056 = 4 x 256 + 32) and the batched form.
    const Shape shapes[] = {
        {3072U, 1024U, 2048U, 1U, 8U},  {3072U, 1536U, 2048U, 1U, 8U}, {1024U, 8192U, 2048U, 1U, 8U},
        {8192U, 3072U, 2048U, 1U, 16U}, {3072U, 576U, 1000U, 1U, 8U},  {1536U, 3072U, 1000U, 1U, 16U},
        {1024U, 1056U, 17U, 1U, 8U},    {256U, 512U, 40U, 1U, 16U},    {512U, 256U, 300U, 4U, 8U},
    };
    for (const auto& sh : shapes) ok &= run(sh, sh.rows == 2048U);
    std::printf("%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
