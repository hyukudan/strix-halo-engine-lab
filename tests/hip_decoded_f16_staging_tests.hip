// Device test of core/decoded_f16_staging.hpp (FAST): the 128-row projection tile over weight_decode row images
// (e4m3_b128, mxfp4_b32) against an FP64 reference of the declared arithmetic (x -> FP16 RNE, operand x multiplier per
// group), the BF16 store against bf16_round of the raw store, and the incumbent row sweep (informative rel RMS).
// Timing (no model): tile vs row sweep on ERNIE-like shapes. Prints RESULT lines; exit 1 on any failure.
#include "core/decoded_f16_staging.hpp"
#include "core/dense_linear.hpp"
#include "strix/attn/group_indexer.hpp"
#include "strix/weight/formats/fp8_block.hpp"
#include "strix/weight/formats/microscaled.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace {

namespace df = strix::core::decoded_f16;
namespace dl = strix::core::dense_linear;
namespace sf = strix::weight::scalar_float;
namespace tg = strix::core::f16_tile_gemm;
namespace wd = strix::core::weight_decode;

int failures = 0;
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

template <class T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    check(hipMalloc(&d, v.size() * sizeof(T) + 64U), "malloc");
    check(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return d;
}

// One row image matrix with its host decode (operand, multiplier) per element.
struct Matrix {
    unsigned outputs = 0, inputs = 0;
    wd::Format format{};
    std::vector<std::uint8_t> image;        // rows x row_bytes
    std::vector<double> operand, multiplier;  // per element: staged FP16 operand value, group multiplier
    std::vector<float> sweep;               // the row sweep's FP32 decoded weight
};

Matrix make_e4m3(unsigned outputs, unsigned inputs, std::mt19937& rng) {
    Matrix m{outputs, inputs, wd::Format::e4m3_b128, {}, {}, {}, {}};
    std::vector<std::uint8_t> codes(std::size_t{outputs} * inputs);
    for (auto& c : codes) do c = static_cast<std::uint8_t>(rng()); while (sf::e4m3_is_nan(c));
    using Fp8 = strix::weight::BlockScaledE4M3<128, 128, float>;
    std::vector<float> scales(Fp8::scale_rows(outputs) * Fp8::scale_columns(inputs));
    std::uniform_real_distribution<float> s(1.0e-4F, 4.0e-3F);
    for (auto& v : scales) v = s(rng);
    const Fp8 fp8(codes, scales, outputs, inputs);
    const std::size_t rb = wd::row_bytes(m.format, inputs);
    m.image.resize(rb * outputs);
    m.sweep.resize(codes.size());
    for (unsigned o = 0; o < outputs; ++o) {
        fp8.pack_row_blocks(o, std::span<std::uint8_t>(m.image.data() + rb * o, rb));
        fp8.decode_row(o, std::span<float>(m.sweep.data() + std::size_t{o} * inputs, inputs));
    }
    for (std::size_t i = 0; i < codes.size(); ++i) {
        const unsigned o = static_cast<unsigned>(i / inputs), k = static_cast<unsigned>(i % inputs);
        m.operand.push_back(double(df::e4m3_operand(codes[i])));
        m.multiplier.push_back(double(df::e4m3_b128_multiplier(scales[(o / 128U) * Fp8::scale_columns(inputs) + k / 128U])));
    }
    return m;
}

Matrix make_mxfp4(unsigned outputs, unsigned inputs, std::mt19937& rng) {
    Matrix m{outputs, inputs, wd::Format::mxfp4_b32, {}, {}, {}, {}};
    const std::size_t rb = wd::row_bytes(m.format, inputs);
    m.image.resize(rb * outputs);
    std::vector<std::uint8_t> codes(inputs / 2U), scales(inputs / 32U);
    for (unsigned o = 0; o < outputs; ++o) {
        for (auto& c : codes) c = static_cast<std::uint8_t>(rng());
        for (auto& e : scales) e = static_cast<std::uint8_t>(118U + rng() % 12U);
        strix::weight::microscaled::pack_mxfp4_row_blocks(codes, scales, std::span<std::uint8_t>(m.image.data() + rb * o, rb));
        for (unsigned k = 0; k < inputs; ++k) {
            const auto nib = static_cast<std::uint8_t>((codes[k / 2U] >> (4U * (k % 2U))) & 15U);
            m.operand.push_back(double(sf::e2m1(nib)));
            m.multiplier.push_back(double(df::mxfp4_b32_multiplier(scales[k / 32U])));
            m.sweep.push_back(sf::e2m1(nib) * sf::e8m0(scales[k / 32U]));
        }
    }
    return m;
}

float fp16(float v) { return static_cast<float>(static_cast<_Float16>(v)); }

template <wd::Format F>
void identity(const char* name, Matrix (*make)(unsigned, unsigned, std::mt19937&), unsigned inputs, std::mt19937& rng) {
    Matrix a = make(300U, inputs, rng), b = make(136U, inputs, rng);
    for (const unsigned rows : {1U, 37U, 200U}) {
        std::vector<float> x(std::size_t{rows} * inputs);
        std::normal_distribution<float> n(0.0F, 1.0F);
        for (auto& v : x) v = n(rng);
        float* dx = upload(x);
        const Matrix* ms[2] = {&a, &b};
        unsigned bad = 0, bad_round = 0;
        double num = 0.0, den = 0.0, worst = 0.0;
        for (unsigned which = 0; which < 2U; ++which) {
            const Matrix& m = *ms[which];
            auto* dw = upload(m.image);
            float *raw = nullptr, *rnd = nullptr, *swp = nullptr;
            const std::size_t n_out = std::size_t{rows} * m.outputs;
            check(hipMalloc(&raw, n_out * 4U), "malloc");
            check(hipMalloc(&rnd, n_out * 4U), "malloc");
            check(hipMalloc(&swp, n_out * 4U), "malloc");
            tg::Q8ProjectionGroup<2> g{};
            g.append({dw, m.outputs, raw});
            check(tg::gemm_decoded_projections<F, false>(dx, rows, inputs, g, nullptr), "tile raw");
            tg::Q8ProjectionGroup<2> gr{};
            gr.append({dw, m.outputs, rnd});
            check(tg::gemm_decoded_projections<F, true>(dx, rows, inputs, gr, nullptr), "tile bf16");
            const dl::View v{dw, inputs, m.outputs, wd::row_bytes(F, inputs)};
            for (unsigned r0 = 0; r0 < rows; r0 += 16U)
                check(dl::enqueue_tight_rows<F, false>(v, dx + std::size_t{r0} * inputs, swp + std::size_t{r0} * m.outputs,
                                                       std::min(16U, rows - r0), nullptr), "sweep");
            check(hipDeviceSynchronize(), "sync");
            std::vector<float> hr(n_out), hb(n_out), hs(n_out);
            check(hipMemcpy(hr.data(), raw, n_out * 4U, hipMemcpyDeviceToHost), "d2h");
            check(hipMemcpy(hb.data(), rnd, n_out * 4U, hipMemcpyDeviceToHost), "d2h");
            check(hipMemcpy(hs.data(), swp, n_out * 4U, hipMemcpyDeviceToHost), "d2h");
            const unsigned group = df::Block<F>::group;
            for (unsigned r = 0; r < rows; ++r)
                for (unsigned o = 0; o < m.outputs; ++o) {
                    double ref = 0.0, mag = 0.0;
                    for (unsigned k0 = 0; k0 < inputs; k0 += group) {
                        double gs = 0.0;
                        for (unsigned k = k0; k < k0 + group; ++k) {
                            const double p = double(fp16(x[std::size_t{r} * inputs + k])) * m.operand[std::size_t{o} * inputs + k];
                            gs += p;
                            mag += std::fabs(p * m.multiplier[std::size_t{o} * inputs + k0]);
                        }
                        ref += gs * m.multiplier[std::size_t{o} * inputs + k0];
                    }
                    const std::size_t i = std::size_t{r} * m.outputs + o;
                    const double tol = (double(inputs) / 16.0 + 8.0) * std::ldexp(1.0, -23) * mag + 1e-30;
                    if (!(std::fabs(double(hr[i]) - ref) <= tol)) ++bad;
                    worst = std::max(worst, std::fabs(double(hr[i]) - ref) / (mag + 1e-30));
                    if (std::bit_cast<std::uint32_t>(hb[i]) != std::bit_cast<std::uint32_t>(strix::attn::group_indexer::bf16_round(hr[i])))
                        ++bad_round;
                    num += (double(hr[i]) - double(hs[i])) * (double(hr[i]) - double(hs[i]));
                    den += double(hs[i]) * double(hs[i]);
                }
            (void)hipFree(raw); (void)hipFree(rnd); (void)hipFree(swp); (void)hipFree(dw);
        }
        (void)hipFree(dx);
        const bool ok = bad == 0U && bad_round == 0U;
        if (!ok) ++failures;
        std::printf("RESULT identity %s rows=%u inputs=%u ref_out_of_bound=%u bf16_store_mismatch=%u worst_rel=%.3e rel_rms_vs_sweep=%.3e -> %s\n",
                    name, rows, inputs, bad, bad_round, worst, std::sqrt(num / (den + 1e-300)), ok ? "PASS" : "FAIL");
    }
}

template <wd::Format F>
void timing(const char* name, Matrix (*make)(unsigned, unsigned, std::mt19937&), unsigned outputs, unsigned inputs, std::mt19937& rng) {
    const Matrix m = make(outputs, inputs, rng);
    auto* dw = upload(m.image);
    const unsigned max_rows = 512U;
    std::vector<float> x(std::size_t{max_rows} * inputs, 0.25F);
    float* dx = upload(x);
    float* dy = nullptr;
    check(hipMalloc(&dy, std::size_t{max_rows} * outputs * 4U), "malloc");
    const dl::View v{dw, inputs, outputs, wd::row_bytes(F, inputs)};
    hipEvent_t e0, e1;
    check(hipEventCreate(&e0), "event");
    check(hipEventCreate(&e1), "event");
    for (const unsigned rows : {16U, 32U, 64U, 128U, 512U}) {
        auto run_tile = [&] {
            tg::Q8ProjectionGroup<2> g{};
            g.append({dw, outputs, dy});
            check(tg::gemm_decoded_projections<F, true>(dx, rows, inputs, g, nullptr), "tile");
        };
        auto run_sweep = [&] {
            for (unsigned r0 = 0; r0 < rows; r0 += 16U)
                check(dl::enqueue_tight_rows<F, true>(v, dx + std::size_t{r0} * inputs, dy + std::size_t{r0} * outputs,
                                                      std::min(16U, rows - r0), nullptr), "sweep");
        };
        float ms_tile = 1e30F, ms_sweep = 1e30F;
        for (unsigned rep = 0; rep < 3U; ++rep) {  // ABAB, best of 3 x 10 launches each
            for (unsigned arm = 0; arm < 2U; ++arm) {
                run_tile(); run_sweep();
                check(hipDeviceSynchronize(), "warm");
                check(hipEventRecord(e0, nullptr), "rec");
                for (unsigned it = 0; it < 10U; ++it) arm == 0U ? run_tile() : run_sweep();
                check(hipEventRecord(e1, nullptr), "rec");
                check(hipEventSynchronize(e1), "sync");
                float ms = 0.0F;
                check(hipEventElapsedTime(&ms, e0, e1), "elapsed");
                (arm == 0U ? ms_tile : ms_sweep) = std::min(arm == 0U ? ms_tile : ms_sweep, ms / 10.0F);
            }
        }
        const double flop = 2.0 * rows * double(outputs) * inputs;
        std::printf("RESULT timing %s O=%u K=%u rows=%u sweep_ms=%.4f tile_ms=%.4f speedup=%.2f tile_TF=%.2f sweep_TF=%.2f\n", name,
                    outputs, inputs, rows, ms_sweep, ms_tile, ms_sweep / ms_tile, flop / (ms_tile * 1e9), flop / (ms_sweep * 1e9));
    }
    (void)hipFree(dw); (void)hipFree(dx); (void)hipFree(dy);
}

}  // namespace

int main(int argc, char** argv) {
    std::mt19937 rng(20261128U);
    identity<wd::Format::e4m3_b128>("e4m3_b128", make_e4m3, 512U, rng);
    identity<wd::Format::mxfp4_b32>("mxfp4_b32", make_mxfp4, 2048U, rng);
    if (argc > 1 && std::string_view(argv[1]) == "--timing") {
        timing<wd::Format::e4m3_b128>("e4m3_b128", make_e4m3, 4096U, 4096U, rng);
        timing<wd::Format::mxfp4_b32>("mxfp4_b32", make_mxfp4, 2048U, 2048U, rng);
    }
    std::printf("RESULT decoded_f16_staging %s failures=%d\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
