// Schedule forms of the shared Q8_0 x A8 dense core (core/f16_dense_q8a8.hpp): kRows2 (core's kWaveRowTiles = 2),
// kStageA (core's kStageA: the A fragments staged once per CTA stage in LDS), kStageA | kRows2, kRows4 (kWaveRowTiles = 4
// on the A stage), their column-fast twins (kColFast), and the 32-k stage forms (kStage32: 30,720 bytes of LDS instead of
// 55,296; kLate: the next stage's loads after the WMMAs; kHold: the 64-k kRows4 form with its loads issued with no branch,
// as the 32-k forms without kLate issue theirs). Every output of every form must have the bits of the one-row-
// tile form. Same binary, explicit forms (enqueue's `form` argument), synthetic Q8_0 weights and A8 rows on the Hy4
// prompt-window shapes: full and partial row blocks (dead waves, a wave whose later row tiles are past the last row),
// 16-tile CTA columns with remainder launches, 8- and 16-wave CTAs (kStageA forms run 8-wave CTAs), both stager forms
// (the kStageA forms bind the packed stagers only and fall back otherwise), the Linear epilogue (bias), accumulation,
// the operand-image store and the batched form. Negative controls: one changed weight byte and one changed A8 code
// byte must be detected by every form. Prints per-shape ms of every form on the six Hy4 2048-row shapes and on 8192-row
// shapes of a hidden-2048 contract (scheduling information for the device receipt, not a speed claim), with the grid
// kColAuto would pick (col_fast_rule) and the staged forms' CTA grid (staged_ctas), plus three grid probes.
// Device test: GPU required (no ctest registration).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/a8_row_pitch.hpp"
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
    bool light = false;  // large shapes: packed stagers, raw and Linear stores only (the other stores run on the small shapes)
};

// The candidate schedules (each combined with the stager bit of the incumbent it is compared with).
struct Schedule {
    unsigned bits;
    const char* name;
};
constexpr Schedule kSchedules[] = {
    {q8::kRows2, "rows2"},
    {q8::kStageA, "stageA"},
    {q8::kStageA | q8::kRows2, "stageA_rows2"},
    {q8::kRows4, "rows4"},
    {q8::kStageA | q8::kColFast, "stageA_colfast"},
    {q8::kStageA | q8::kRows2 | q8::kColFast, "stageA_rows2_colfast"},
    {q8::kRows4 | q8::kColFast, "rows4_colfast"},
    {q8::kRows4 | q8::kStage32, "rows4_s32"},
    {q8::kRows4 | q8::kStage32 | q8::kColFast, "rows4_s32_colfast"},
    {q8::kRows4 | q8::kStage32 | q8::kLate, "rows4_s32_late"},
    {q8::kRows4 | q8::kStage32 | q8::kLate | q8::kColFast, "rows4_s32_late_colfast"},
    {q8::kStageA | q8::kRows2 | q8::kStage32 | q8::kLate, "stageA_rows2_s32_late"},
    {q8::kStageA | q8::kRows2 | q8::kStage32 | q8::kLate | q8::kColFast, "stageA_rows2_s32_late_colfast"},
    {q8::kRows4 | q8::kHold, "rows4_hold"},
    {q8::kRows4 | q8::kHold | q8::kColFast, "rows4_hold_colfast"},
};

std::uint32_t mix(std::uint64_t i) {
    i = (i ^ (i >> 33U)) * 0xff51afd7ed558ccdULL;
    i = (i ^ (i >> 33U)) * 0xc4ceb9fe1a85ec53ULL;
    return static_cast<std::uint32_t>(i ^ (i >> 33U));
}

// Runs `launch(form)` for the incumbent form and `launch(candidate)` from the same initial output and compares the bytes.
template <class T, class Launch>
bool same(Buffer<T>& out, const std::vector<T>& init, unsigned form, unsigned candidate, const Launch& launch) {
    out.upload(init);
    launch(form);
    check(hipGetLastError());
    const auto expected = out.download();
    out.upload(init);
    launch(candidate);
    check(hipGetLastError());
    const auto result = out.download();
    return std::memcmp(expected.data(), result.data(), sizeof(T) * out.count) == 0;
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
    const std::vector<std::uint16_t> image_init(sh.light ? 0U : init.size(), 0xa5a5U);

    Buffer<std::uint8_t> dw(weights.size());
    Buffer<std::int8_t> da(codes.size());
    Buffer<float> dd(deltas.size()), db(bias.size()), out(init.size());
    Buffer<std::uint16_t> image(std::max<std::size_t>(image_init.size(), 2U));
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
    const auto expect = [&](bool ok, const char* what, unsigned form, const char* schedule) {
        if (!ok) std::printf("FAIL in=%u outputs=%u rows=%u batch=%u waves=%u form=%u %s %s\n", sh.in, sh.outputs, sh.rows,
                             sh.batch, sh.waves, form, schedule, what);
        passed &= ok;
    };
    for (unsigned form : {0U, q8::kWPacked}) {
        if (sh.light && form == 0U) continue;
        if (!q8::supported(v)) {
            expect(false, "shape not admitted", form, "-");
            continue;
        }
        const auto plain = [&](unsigned f) { q8::enqueue(v, nullptr, sh.waves, f); };
        for (const Schedule& sc : kSchedules) {
            const unsigned candidate = form | sc.bits;
            expect(same(out, init, form, candidate, plain), "raw store", form, sc.name);
            if (!sh.light) {
                v.accumulate = 1U;
                expect(same(out, init, form, candidate, plain), "accumulate", form, sc.name);
                v.accumulate = 0U;
            }
            v.round_bf16 = 1U;
            v.bias = sh.batch > 1U ? nullptr : db.pointer;  // a bias is one product's (supported())
            expect(q8::supported(v) && same(out, init, form, candidate, plain), "linear epilogue", form, sc.name);
            v.round_bf16 = 0U;
            v.bias = nullptr;
            if (!sh.light && q8::supported_image(v, image.pointer)) {
                expect(same(image, image_init, form, candidate, [&](unsigned f) {
                           q8::enqueue_image<Image>(v, image.pointer, nullptr, nullptr, sh.waves, f);
                       }), "operand image", form, sc.name);
            }
        }
    }
    if (timing) {
        // The production store of these windows (Linear epilogue, bias), one form at a time; median of 9 after a warm call.
        v.round_bf16 = 1U;
        v.bias = db.pointer;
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
        constexpr unsigned kForms = 1U + sizeof(kSchedules) / sizeof(kSchedules[0]);
        const auto form_of = [](unsigned i) { return q8::kWPacked | (i == 0U ? 0U : kSchedules[i - 1U].bits); };
        double ms[kForms] = {};
        for (unsigned i = 0; i < kForms; ++i) ms[i] += elapsed(form_of(i));            // forward pass
        for (unsigned i = kForms; i-- > 0U;) ms[i] += elapsed(form_of(i));             // reverse pass (ABBA over forms)
        // staged_ctas: the 16-tile grid of the staged forms (always 128-row CTAs, whatever `waves` gives the one-row form).
        std::printf("time in=%u outputs=%u rows=%u waves=%u staged_ctas=%ux%u colauto=%s one_row_ms=%.4f", sh.in, sh.outputs,
                    sh.rows, sh.waves, sh.outputs / 256U, (sh.rows + 127U) / 128U, q8::col_fast_rule(v) ? "colfast" : "rowfast",
                    ms[0] / 2.0);
        for (unsigned i = 1; i < kForms; ++i)
            std::printf(" %s_ms=%.4f(%+.1f%%)", kSchedules[i - 1U].name, ms[i] / 2.0, 100.0 * (ms[i] / ms[0] - 1.0));
        std::printf(" (median of 9, forward+reverse mean)\n");
        v.round_bf16 = 0U;
        v.bias = nullptr;
    }
    std::printf("%s in=%u outputs=%u rows=%u batch=%u waves=%u\n", passed ? "PASS" : "FAIL", sh.in, sh.outputs, sh.rows, sh.batch,
                sh.waves);
    return passed;
}

// One changed weight byte and one changed A8 code byte in a 16-tile CTA column must change the result of every candidate
// form (the comparisons can fail).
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
    bool ok = true;
    for (const Schedule& sc : kSchedules) {
        for (unsigned which = 0; which < 2U; ++which) {
            dw.upload(weights);
            da.upload(codes);
            q8::enqueue(v, nullptr, 8U, q8::kWPacked);
            check(hipGetLastError());
            const auto expected = out.download();
            if (which == 0U) {
                auto changed = weights;
                auto& byte = changed[2U + 5U * std::size_t{bytes_per_row} + 7U];  // output column 5, k = 7
                byte = static_cast<std::uint8_t>(byte ^ 0x40U);
                dw.upload(changed);
            } else {
                auto changed = codes;
                auto& code = changed[37U * std::size_t{sh.in} + 70U];  // row 37, k = 70
                code = static_cast<std::int8_t>(code == 0 ? 1 : -code);
                da.upload(changed);
            }
            q8::enqueue(v, nullptr, 8U, q8::kWPacked | sc.bits);
            check(hipGetLastError());
            const auto result = out.download();
            const bool detected = std::memcmp(expected.data(), result.data(), expected.size() * sizeof(float)) != 0;
            std::printf("%s negative control (%s: one %s byte changed: output differs)\n", detected ? "PASS" : "FAIL", sc.name,
                        which == 0U ? "weight" : "A8 code");
            ok &= detected;
        }
    }
    return ok;
}
bool test_r16_q8a8(bool bench) {
    bool ok = true;
    struct Case { unsigned in, outputs, rows, batch; };
    const Case cases[] = {
        {256U, 72U, 1U, 1U}, {384U, 96U, 7U, 1U}, {512U, 272U, 16U, 1U}, {256U, 128U, 16U, 3U},
    };
    for (const auto& c : cases) {
        const unsigned bytes_per_row = c.in / 32U * 34U;
        const unsigned x_stride = c.in * c.batch, out_stride = c.outputs * c.batch;
        std::vector<std::uint8_t> weights(std::size_t{out_stride} * bytes_per_row);
        for (std::size_t p = 0; p < weights.size(); p += 34U) {
            const std::uint16_t scale = static_cast<std::uint16_t>(0x1c00U + mix(p) % 0x0c00U);
            std::memcpy(weights.data() + p, &scale, sizeof(scale));
            for (unsigned j = 0; j < 32; ++j) weights[p + 2U + j] = static_cast<std::uint8_t>(mix(p * 37U + j));
        }
        std::vector<std::int8_t> codes(std::size_t{c.rows} * x_stride);
        for (std::size_t j = 0; j < codes.size(); ++j) codes[j] = static_cast<std::int8_t>(int(mix(j + 7U) % 255U) - 127);
        std::vector<float> deltas(codes.size() / 32U), bias(c.outputs), init(std::size_t{c.rows} * out_stride);
        for (std::size_t j = 0; j < deltas.size(); ++j) deltas[j] = static_cast<float>(1U + mix(j + 11U) % 97U) / 8192.0F;
        for (std::size_t j = 0; j < bias.size(); ++j) bias[j] = static_cast<float>(int(mix(j + 3U) % 2001U) - 1000) / 4096.0F;
        for (std::size_t j = 0; j < init.size(); ++j) init[j] = static_cast<float>(int(mix(j + 5U) % 2001U) - 1000) / 1024.0F;
        const std::vector<std::uint16_t> image_init(init.size(), 0xa5a5U);
        Buffer<std::uint8_t> dw(weights.size()); Buffer<std::int8_t> da(codes.size());
        Buffer<float> dd(deltas.size()), db(bias.size()), out(init.size());
        Buffer<std::uint16_t> image(image_init.size());
        dw.upload(weights); da.upload(codes); dd.upload(deltas); db.upload(bias);
        q8::View v{};
        v.weight = dw.pointer; v.codes = da.pointer; v.deltas = dd.pointer; v.out = out.pointer;
        v.row_bytes = bytes_per_row; v.in = c.in; v.count = c.outputs; v.rows = c.rows;
        v.x_stride = x_stride; v.out_stride = out_stride; v.batch = c.batch;
        v.batch_in = c.in; v.batch_out = c.outputs; v.batch_weight_bytes = std::uint64_t{c.outputs} * bytes_per_row;
        for (unsigned form : {0U, q8::kWPacked}) {
            auto cmp = [&](auto fn, const char* what) {
                out.upload(init); fn(8U, form); check(hipGetLastError()); auto ref = out.download();
                out.upload(init); fn(0U, form); check(hipGetLastError()); auto got = out.download();
                if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
                    std::printf("FAIL r16 q8a8 %s in=%u out=%u rows=%u batch=%u form=%u\n", what, c.in, c.outputs, c.rows, c.batch, form);
                    ok = false;
                }
            };
            cmp([&](unsigned w, unsigned f) { q8::enqueue(v, nullptr, w, f); }, "raw");
            v.accumulate = 1U;
            cmp([&](unsigned w, unsigned f) { q8::enqueue(v, nullptr, w, f); }, "accum");
            v.accumulate = 0U; v.round_bf16 = 1U; v.bias = c.batch > 1U ? nullptr : db.pointer;
            cmp([&](unsigned w, unsigned f) { q8::enqueue(v, nullptr, w, f); }, "linear");
            v.round_bf16 = 0U; v.bias = nullptr;
            if (q8::supported_image(v, image.pointer)) {
                image.upload(image_init); q8::enqueue_image<Image>(v, image.pointer, nullptr, nullptr, 8U, form); check(hipGetLastError()); auto ref = image.download();
                image.upload(image_init); q8::enqueue_image<Image>(v, image.pointer, nullptr, nullptr, 0U, form); check(hipGetLastError()); auto got = image.download();
                if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(std::uint16_t)) != 0) {
                    std::printf("FAIL r16 q8a8 image in=%u out=%u rows=%u batch=%u form=%u\n", c.in, c.outputs, c.rows, c.batch, form);
                    ok = false;
                }
            }
        }
    }
    std::printf("%s r16 q8a8 bitwise vs 8-wave (R=1/7/16, raw/accum/linear/image/batched)\n", ok ? "PASS" : "FAIL");
    if (!bench) return ok;
    struct BShape { const char* name; unsigned in, out; };
    const BShape bshapes[] = {
        {"qwen4 2048x12288", 2048U, 12288U}, {"qwen4 4096x2048", 4096U, 2048U},
        {"qwen4 2048x1024", 2048U, 1024U},   {"hy4 3072x6144", 3072U, 6144U},
        {"hy4 8192x3072", 8192U, 3072U},
    };
    const unsigned R = 16U;
    hipEvent_t e0, e1;
    check(hipEventCreate(&e0)); check(hipEventCreate(&e1));
    for (const auto& s : bshapes) {
        const unsigned bpr = s.in / 32U * 34U;
        Buffer<std::uint8_t> dw(std::size_t{s.out} * bpr);
        Buffer<std::int8_t> da(std::size_t{R} * s.in);
        Buffer<float> dd(std::size_t{R} * (s.in / 32U)), db(s.out), out(std::size_t{R} * s.out);
        check(hipMemset(dw.pointer, 0x2c, dw.count));
        check(hipMemset(da.pointer, 0x11, da.count));
        check(hipMemset(dd.pointer, 0x3b, dd.count * 4U));
        check(hipMemset(db.pointer, 0, db.count * 4U));
        q8::View v{};
        v.weight = dw.pointer; v.codes = da.pointer; v.deltas = dd.pointer; v.out = out.pointer;
        v.row_bytes = bpr; v.in = s.in; v.count = s.out; v.rows = R; v.x_stride = s.in; v.out_stride = s.out;
        v.round_bf16 = 1U; v.bias = db.pointer;
        constexpr int kIters = 20;
        auto measure = [&](unsigned waves) {
            for (int it = -3; it < kIters; ++it) {
                if (it == 0) check(hipEventRecord(e0, nullptr));
                q8::enqueue(v, nullptr, waves);
            }
            check(hipEventRecord(e1, nullptr)); check(hipGetLastError()); check(hipEventSynchronize(e1));
            float ms = 0.0F; check(hipEventElapsedTime(&ms, e0, e1));
            return double(ms) / double(kIters);
        };
        const double t_r16 = measure(0U), t_old = measure(8U);
        const double bytes = double(dw.count) / 1e6;
        std::printf("f16_q8a8 R=16 %-18s r16 %.3f ms (%5.1f GB/s) vs 8w %.3f ms (%5.1f GB/s) | %.2fx\n",
                    s.name, t_r16, bytes / t_r16, t_old, bytes / t_old, t_old / t_r16);
    }
    check(hipEventDestroy(e0)); check(hipEventDestroy(e1));
    return ok;
}
__global__ void flush_mall_buffer(std::uint32_t* buf, std::size_t n, std::uint32_t seed) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) buf[i] = static_cast<std::uint32_t>(i) ^ seed;
}

bool test_mall_prefill_r2048() {
    bool ok = true;
    struct MallShape {
        const char* name;
        unsigned in, outputs, rows;
    };
    const MallShape shapes[] = {
        {"attn_gate_swa_53MB",   3072U, 16384U, 2048U},
        {"attn_output_swa_53MB", 16384U,  3072U, 2048U},
        {"l0_ffn_gate_45MB",     3072U, 13824U, 2048U},
        {"l0_ffn_down_45MB",    13824U,  3072U, 2048U},
        {"attn_gate_dsa_27MB",   3072U,  8192U, 2048U},
        {"attn_output_dsa_27MB",  8192U,  3072U, 2048U},
    };
    constexpr std::size_t kFlushElems = (64ULL << 20U) / sizeof(std::uint32_t);
    Buffer<std::uint32_t> flush_buf(kFlushElems);
    hipEvent_t e0, e1;
    check(hipEventCreate(&e0));
    check(hipEventCreate(&e1));

    constexpr unsigned kPreS2Form = q8::kWPacked | q8::kRows4 | q8::kHold | q8::kColFast;
    for (const auto& s : shapes) {
        const unsigned bpr = s.in / 32U * 34U;
        const unsigned pitch = strix::a8_row_pitch(s.in);
        const std::size_t w_bytes = std::size_t{s.outputs} * bpr;
        std::vector<std::uint8_t> weights(w_bytes);
        for (std::size_t p = 0; p < weights.size(); p += 34U) {
            const std::uint16_t scale = static_cast<std::uint16_t>(0x1c00U + mix(p) % 0x0c00U);
            std::memcpy(weights.data() + p, &scale, sizeof(scale));
            for (unsigned j = 0; j < 32U; ++j) weights[p + 2U + j] = static_cast<std::uint8_t>(mix(p * 37U + j));
        }
        std::vector<std::int8_t> codes(std::size_t{s.rows} * pitch, 0);
        for (unsigned r = 0; r < s.rows; ++r) {
            for (unsigned k = 0; k < s.in; ++k) {
                const std::size_t idx = std::size_t{r} * pitch + k;
                codes[idx] = static_cast<std::int8_t>(int(mix(idx + 7U) % 255U) - 127);
            }
        }
        std::vector<float> deltas(std::size_t{s.rows} * (pitch / 32U), 0.0F);
        for (std::size_t j = 0; j < deltas.size(); ++j) deltas[j] = static_cast<float>(1U + mix(j + 11U) % 97U) / 8192.0F;
        std::vector<float> bias(s.outputs), init(std::size_t{s.rows} * s.outputs, 0.0F);
        for (std::size_t j = 0; j < bias.size(); ++j) bias[j] = static_cast<float>(int(mix(j + 3U) % 2001U) - 1000) / 4096.0F;

        Buffer<std::uint8_t> dw(w_bytes);
        Buffer<std::int8_t> da(codes.size());
        Buffer<float> dd(deltas.size()), db(bias.size()), out(init.size());
        dw.upload(weights);
        da.upload(codes);
        dd.upload(deltas);
        db.upload(bias);

        q8::View v{};
        v.weight = dw.pointer;
        v.codes = da.pointer;
        v.deltas = dd.pointer;
        v.out = out.pointer;
        v.row_bytes = bpr;
        v.in = s.in;
        v.count = s.outputs;
        v.rows = s.rows;
        v.x_stride = pitch;
        v.out_stride = s.outputs;

        const auto launch = [&](unsigned form) { q8::enqueue(v, nullptr, 0U, form); };
        const bool raw_ok = same(out, init, q8::kWPacked, q8::kFormRule, launch);
        v.round_bf16 = 1U;
        v.bias = db.pointer;
        const bool lin_ok = same(out, init, kPreS2Form, q8::kFormRule, launch);
        if (!raw_ok || !lin_ok) {
            std::printf("FAIL mall %s raw=%d linear=%d\n", s.name, int(raw_ok), int(lin_ok));
            ok = false;
        }

        // Cold-MALL ABBA measurement: pre-S2 (kRows4 | kHold | kColFast) vs S2 auto (kFormRule).
        auto cold_ms = [&](unsigned form) {
            q8::enqueue(v, nullptr, 0U, form);
            check(hipDeviceSynchronize());
            std::vector<double> ts;
            for (int rep = 0; rep < 7; ++rep) {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, flush_mall_buffer, dim3(160), dim3(256), 0, nullptr, flush_buf.pointer,
                                     kFlushElems, static_cast<std::uint32_t>(rep * 19U + form));
                check(hipEventRecord(e0, nullptr));
                q8::enqueue(v, nullptr, 0U, form);
                check(hipEventRecord(e1, nullptr));
                check(hipEventSynchronize(e1));
                float ms = 0.0F;
                check(hipEventElapsedTime(&ms, e0, e1));
                ts.push_back(ms);
            }
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2U];
        };
        const double pre_a = cold_ms(kPreS2Form);
        const double s2_a = cold_ms(q8::kFormRule);
        const double s2_b = cold_ms(q8::kFormRule);
        const double pre_b = cold_ms(kPreS2Form);
        const double before = 0.5 * (pre_a + pre_b);
        const double after = 0.5 * (s2_a + s2_b);
        const unsigned resolved = q8::resolve_grid(v, q8::form_for()) & q8::kSchedule;
        std::printf("%s mall %-20s in=%5u out=%5u R=%u W=%.1fMB resolved=0x%x before=%.3fms after=%.3fms delta=%+.3fms (%+.1f%%)\n",
                    (raw_ok && lin_ok) ? "PASS" : "FAIL", s.name, s.in, s.outputs, s.rows,
                    double(w_bytes) / 1e6, resolved, before, after, after - before, 100.0 * (after / before - 1.0));
    }
    check(hipEventDestroy(e0));
    check(hipEventDestroy(e1));
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--bench-r16") == 0) return test_r16_q8a8(true) ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--bench-mall") == 0) return test_mall_prefill_r2048() ? 0 : 1;
    bool ok = test_r16_q8a8(false) && negative_control();
    // Hy4 prompt-window products at 2048 rows (hidden 3072, q_lora 1024, latent 1536, H * v_head 8192, and the square and
    // double-width hidden products), plus partial row blocks (1000: the last CTA's waves past row 999; 17 and 40: waves
    // whose later row tiles have no live row), column remainders (576 = 2 x 256 + 64, 1056 = 4 x 256 + 32) and the
    // batched form.
    const Shape shapes[] = {
        {3072U, 1024U, 2048U, 1U, 8U},  {3072U, 1536U, 2048U, 1U, 8U}, {1024U, 8192U, 2048U, 1U, 8U},
        {8192U, 3072U, 2048U, 1U, 16U}, {3072U, 3072U, 2048U, 1U, 8U}, {3072U, 6144U, 2048U, 1U, 8U},
        {3072U, 576U, 1000U, 1U, 8U},   {1536U, 3072U, 1000U, 1U, 16U}, {1024U, 1056U, 17U, 1U, 8U},
        {256U, 512U, 40U, 1U, 16U},     {512U, 256U, 300U, 4U, 8U},     {512U, 768U, 100U, 3U, 16U},
    };
    for (const auto& sh : shapes) ok &= run(sh, sh.rows == 2048U);
    // 8192-row windows of a hidden-2048 contract (the Qwen4-35B-A3B dimensions: hidden 2048, expert / shared intermediate
    // 512, GDN key 16 x 128 and value 32 x 128, QSA 16 x 256 with 2 KV heads), and the wide 6144 / 8192 outputs. That
    // model's HIP route does not bind this core today: the lines say what the forms would do on its shapes (64 row blocks;
    // 2 to 32 column blocks).
    const Shape tall[] = {
        {2048U, 512U, 8192U, 1U, 8U, true},  {512U, 2048U, 8192U, 1U, 8U, true},  {2048U, 2048U, 8192U, 1U, 8U, true},
        {2048U, 4096U, 8192U, 1U, 8U, true}, {4096U, 2048U, 8192U, 1U, 8U, true}, {2048U, 6144U, 8192U, 1U, 8U, true},
        {2048U, 8192U, 8192U, 1U, 8U, true},
    };
    for (const auto& sh : tall) ok &= run(sh, true);
    // Grid probes for the 2048 x 512 line above (2 x 64 = 128 staged CTAs, where the 32-k forms lost most on gfx1151):
    // the same two column blocks with 80 and 256 CTAs, and 128 CTAs as four column blocks. They separate the CTA count
    // of the launch (a last partial round of CTAs) from the two-column-block shape (each row block's A rows feed only
    // two CTAs).
    const Shape probes[] = {
        {2048U, 512U, 5120U, 1U, 8U, true}, {2048U, 512U, 16384U, 1U, 8U, true}, {2048U, 1024U, 4096U, 1U, 8U, true},
    };
    for (const auto& sh : probes) ok &= run(sh, true);
    // Unit checks isolating every clause of MALL-aware col_fast_rule() and resolve_grid() (no GPU launch needed).
    {
        struct RuleCase {
            unsigned in, outputs, rows, batch;
            bool expect;
            const char* why;
        };
        const RuleCase rule_cases[] = {
            {4096U,  5120U,  1024U, 0U, false, "default batch=0 small-row wide -> rows-fast"},
            {4096U,  5120U,  1024U, 1U, false, "batch=1 small-row wide -> rows-fast"},
            {4096U,  2048U,  1024U, 2U, true,  "batched wide (isolates batch > 1) -> col-fast"},
            {4096U,  5120U,  2048U, 1U, true,  "W+A <= 32 MiB MALL (21.25+8.5=29.75 MiB) -> col-fast"},
            {4096U,  1024U,  1024U, 1U, true,  "square boundary (isolates count > rows) -> col-fast"},
            {4096U,   256U,  1024U, 1U, false, "single column block (count <= 256) -> rows-fast"},
            {4096U,  5120U,   128U, 1U, false, "single row block (rows <= 128) -> rows-fast"},
            {3072U, 16384U,  2048U, 1U, false, "MALL-exceeding 51 MiB attn_gate @ R=2048 -> rows-fast"},
            {16384U, 3072U,  2048U, 1U, false, "MALL-exceeding 51 MiB attn_output @ R=2048 (W > A) -> rows-fast"},
            {3072U, 13824U,  2048U, 1U, false, "MALL-exceeding 43 MiB L0 ffn_gate @ R=2048 -> rows-fast"},
            {13824U, 3072U,  2048U, 1U, false, "MALL-exceeding 43 MiB L0 ffn_down @ R=2048 (W > A) -> rows-fast"},
            {8192U,  3072U,  2048U, 1U, false, "MALL-exceeding 25.5+17=42.5 MiB attn_output_dsa @ R=2048 -> rows-fast"},
            {3072U,  8192U,  2048U, 1U, true,  "MALL-resident 25.5+6.4=31.9 MiB attn_gate_dsa @ R=2048 -> col-fast"},
            {3072U,  6144U,  2048U, 1U, true,  "W <= 20 MiB (19.1 MiB) @ R=2048 -> col-fast"},
            {3072U, 16384U,  2048U, 2U, true,  "batched 51 MiB -> col-fast"},
            {16384U, 3072U,  4096U, 1U, true,  "huge-row A > W (51 MiB W vs 68 MiB A) -> col-fast"},
        };
        for (const auto& rc : rule_cases) {
            q8::View v{};
            v.in = rc.in;
            v.count = rc.outputs;
            v.rows = rc.rows;
            v.batch = rc.batch;
            if (q8::col_fast_rule(v) != rc.expect) {
                std::fprintf(stderr, "FAIL col_fast_rule (%s): in=%u outputs=%u rows=%u batch=%u\n",
                             rc.why, rc.in, rc.outputs, rc.rows, rc.batch);
                ok = false;
            }
        }
        // Auto kStage32 / kLate selection and rollback checks via resolve_grid().
        constexpr unsigned kAutoBase = q8::kStageA | q8::kRows4 | q8::kHold | q8::kColFast | q8::kColAuto | q8::kStage32Auto;
        constexpr unsigned kRollbackBase = q8::kStageA | q8::kRows4 | q8::kHold | q8::kColFast | q8::kColAuto;
        constexpr unsigned kExplicitRowFast = q8::kStageA | q8::kRows4 | q8::kHold | q8::kStage32Auto;
        struct SchedCase {
            unsigned in, outputs, rows, batch, base, expect;
            const char* why;
        };
        const SchedCase sched_cases[] = {
            {3072U, 16384U, 2048U, 1U, kAutoBase, q8::kStageA | q8::kRows2 | q8::kStage32 | q8::kLate | q8::kColFast,
             "ultra-wide 51 MiB attn_gate @ R=2048 -> kRows2 | kStage32 | kLate | kColFast (2 CTAs/CU)"},
            {3072U,  8192U, 2048U, 1U, kAutoBase, q8::kStageA | q8::kRows4 | q8::kStage32 | q8::kColFast,
             "wide MALL-resident attn_gate_dsa @ R=2048 -> kRows4 | kStage32 | kColFast"},
            {16384U, 3072U, 2048U, 1U, kAutoBase, q8::kStageA | q8::kRows4 | q8::kHold,
             "deep-K 51 MiB attn_output @ R=2048 -> rows-fast 64-k kHold"},
            {3072U, 13824U, 2048U, 1U, kAutoBase, q8::kStageA | q8::kRows4 | q8::kHold,
             "43 MiB L0 ffn_gate @ R=2048 -> rows-fast 64-k kHold"},
            {3072U, 16384U, 1024U, 1U, kAutoBase, q8::kStageA | q8::kRows4 | q8::kHold,
             "R=1024 wide -> rows-fast 64-k kHold"},
            {3072U, 16384U, 2048U, 1U, kRollbackBase, q8::kStageA | q8::kRows4 | q8::kHold,
             "STAGE32=0 rollback disables kStage32Auto, retains MALL rows-fast"},
            {3072U, 16384U, 2048U, 1U, kExplicitRowFast, q8::kStageA | q8::kRows4 | q8::kHold,
             "explicit COLFAST=0 preserves rows-fast grid"},
        };
        for (const auto& sc : sched_cases) {
            q8::View v{};
            v.in = sc.in;
            v.count = sc.outputs;
            v.rows = sc.rows;
            v.batch = sc.batch;
            const unsigned got = q8::resolve_grid(v, sc.base) & q8::kSchedule;
            if (got != sc.expect) {
                std::fprintf(stderr, "FAIL resolve_grid (%s): got=0x%x expect=0x%x\n", sc.why, got, sc.expect);
                ok = false;
            }
        }
        std::printf("%s col_fast_rule + resolve_grid unit checks\n", ok ? "PASS" : "FAIL");
    }
    // Small-row wide shapes (<= 1024 rows, outputs > rows, single product): col_fast_rule selects rows-fast,
    // while batched or tall shapes keep column-fast.
    const Shape small_wide[] = {
        {1280U, 16384U, 1024U, 1U, 8U, true},
        {4096U, 5120U, 1024U, 1U, 8U, true},
        {4096U, 1024U, 1024U, 8U, 8U, true},
    };
    for (const auto& sh : small_wide) {
        q8::View v{};
        v.in = sh.in;
        v.count = sh.outputs;
        v.rows = sh.rows;
        v.batch = sh.batch;
        const bool expect_colfast = sh.batch > 1U || sh.rows > 1024U || sh.outputs <= sh.rows;
        if (q8::col_fast_rule(v) != expect_colfast) {
            std::fprintf(stderr, "FAIL col_fast_rule in=%u outputs=%u rows=%u batch=%u\n", sh.in, sh.outputs, sh.rows, sh.batch);
            ok = false;
        }
        ok &= run(sh, true);
    }
    ok &= test_mall_prefill_r2048();
    std::printf("%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
