// ERNIE 5.5 Flash Preview device-vs-host identity fixtures on real checkpoint tensors (a rank copy is enough: only the
// named tensors are read). Not a ctest: it needs the checkpoint. One subcommand per bound operator family:
//
//   proj MODEL_DIR NAME...   FP8 128 x 128 block-scaled projections on the shared row sweep (core/dense_linear.hpp,
//                            weight_decode Format::e4m3_b128, image from BlockScaledE4M3::pack_row_blocks).
//     1. image: every weight of the row-block image, decoded with the chunk decoder arithmetic, equals the host
//        checkpoint decode (CheckpointWeights::read) bit for bit;
//     2. device rows 1 and 5 (embedding rows of fixed tokens when the width is the hidden size, else BF16 values of a
//        fixed sequence) against core::linear_reference on the host decode: relative RMS <= 1e-6 (the two FP32 sums
//        differ only in order) and every device row bitwise independent of the row bucket (row 0 of 1 == row 0 of 5).
//     Prints one line per tensor and "ernie-fixture proj: PASS" or exits 1.
//
//   order MODEL_DIR NAME...  any projection matrix (FP8 / MXFP4 expert / BF16 incl. the router planes) through the bound
//                            device::linear (shared row sweep, tight rows, row counts 1, 5, 16 and 19 = a 16 launch plus a
//                            3 tail) against the declared row-sweep order of the host reference (cpu/core/chunk16_reduce.hpp:
//                            32 lane accumulators over chunks l, l+32, ..., products rounded before each add, butterfly
//                            16, 8, 4, 2, 1): every FP32 sum bitwise (bitwise_mismatch must be 0), and with the BF16
//                            store (linear<true>) against the rounded host sum. The ordered-FMA host sum is printed as
//                            the old reference gap.
//
//   hc MODEL_DIR LAYER       the two residual sites of LAYER (attention, then FFN) on the shared HIP HC core
//                            (core/hc_core.hpp) and the shared BF16 RMS rows (ops/norm/rms_bf16_rows.hpp), against the
//                            host oracle the engine calls (strix/hc/hc_ref.hpp with the checkpoint Spec of
//                            src/ernie/engine.cpp hc_spec): five rows, attention-site streams = embedding rows of fixed
//                            tokens on the four streams (the layer-0 input), FFN-site streams = the host expansion.
//     mixes (pre / post / Sinkhorn comb), FP32 collapse, expansion and the serial-reference norm: bitwise; the parallel
//     norm (rounded numerator over the FP32 variance): at most 1 BF16 ulp per element. fn arrives feature-major from the
//     checkpoint and is transposed to the device's mix-major rows at load (data).
//
//   head MODEL_DIR           (rank-1 copy) the head closure (pre-only mixes, BF16 collapse, final RMS) on the shared HC
//                            core and BF16 RMS rows vs the engine's head_input calls, bitwise (parallel norm <= 1 ulp), on
//                            fixed BF16 streams; then the MultiMax epilogue (core/bf16_lm_head.hpp enqueue_logit_hinges)
//                            vs apply_logit_epilogue with the checkpoint hinges, bitwise on every threshold and its
//                            neighbours, signed zeros, NaN, +-inf and a 201,216-logit sweep, with and without the mask.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "core/bf16_lm_head.hpp"
#include "core/bf16_reference.hpp"
#include "core/dense_linear.hpp"
#include "core/hc_collapse_rms.hpp"
#include "core/linear_reference.hpp"
#include "cpu/core/chunk16_reduce.hpp"
#include "ernie/hip/device_weights.hpp"
#include "core/multimax_reference.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#include "strix/hc/hc_ref.hpp"
#include "strix/ernie/checkpoint.hpp"
#include "strix/ernie/inventory.hpp"
#include "strix/weight/formats/fp8_block.hpp"
#include "strix/weight/typed_slice.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace ernie = strix::ernie;
namespace wd = strix::core::weight_decode;
namespace dl = strix::core::dense_linear;
using Matrix = strix::weight::BlockScaledE4M3<128, 128, float>;

constexpr unsigned kHidden = 4096U;
constexpr std::uint32_t kTokens[5] = {100U, 2024U, 30000U, 77777U, 150000U};

bool ok(hipError_t status, const char* what) {
    if (status == hipSuccess) return true;
    std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(status));
    return false;
}

float bf16_round(float x) {
    const auto u = std::bit_cast<std::uint32_t>(x);
    return std::bit_cast<float>((u + 0x7FFFU + ((u >> 16U) & 1U)) & 0xFFFF0000U);
}

struct Planes {
    std::vector<std::uint8_t> codes;
    std::vector<float> scales;
    std::size_t rows = 0, columns = 0;
};

bool read_planes(const ernie::Inventory& inventory, const std::string& name, Planes& p) {
    const auto it = inventory.tensors.find(name);
    const auto scale_it = inventory.tensors.find(ernie::inverse_scale_name(name));
    if (it == inventory.tensors.end() || scale_it == inventory.tensors.end() || it->second.wire_dtype != "F8_E4M3" ||
        it->second.shape.size() != 2U) {
        std::fprintf(stderr, "%s: not an FP8 matrix with a scale plane in this copy\n", name.c_str());
        return false;
    }
    p.rows = static_cast<std::size_t>(it->second.shape[0]);
    p.columns = static_cast<std::size_t>(it->second.shape[1]);
    p.codes.resize(p.rows * p.columns);
    p.scales.resize(Matrix::scale_rows(p.rows) * Matrix::scale_columns(p.columns));
    strix::weight::RawTensor raw{};
    raw.name = scale_it->first;
    raw.wire_dtype = scale_it->second.wire_dtype;
    raw.payload = scale_it->second.payload;
    return strix::weight::read_slice(it->second.payload, std::as_writable_bytes(std::span(p.codes))) &&
           strix::weight::read_float_slice(raw, p.scales);
}

bool proj(const std::string& dir, const std::vector<std::string>& names) {
    ernie::Inventory inventory;
    if (const auto status = ernie::inspect_weights(dir, inventory); !status) {
        std::fprintf(stderr, "inventory: %s\n", status.detail.c_str());
        return false;
    }
    const ernie::CheckpointWeights weights(inventory);
    std::vector<float> embedding(5U * kHidden);
    for (unsigned r = 0; r < 5U; ++r)
        weights.read("model.embed_tokens.weight", std::span(embedding).subspan(r * kHidden, kHidden),
                     std::size_t{kTokens[r]} * kHidden);
    bool all = true;
    for (const auto& name : names) {
        Planes p;
        if (!read_planes(inventory, name, p) || p.columns % 128U != 0U) return false;
        const Matrix matrix(p.codes, p.scales, p.rows, p.columns);
        std::vector<float> host_w(p.rows * p.columns);
        weights.read(name, host_w);
        const auto row_bytes = wd::row_bytes(wd::Format::e4m3_b128, p.columns);
        std::vector<std::uint8_t> image(p.rows * row_bytes);
        std::size_t image_mismatch = 0;
        for (std::size_t o = 0; o < p.rows; ++o) {
            const std::span<std::uint8_t> row(image.data() + o * row_bytes, row_bytes);
            matrix.pack_row_blocks(o, row);
            // The chunk decoder's arithmetic on the image bytes (tests/weight_e4m3_rows_tests.cpp: the chunk equals it).
            for (unsigned i = 0; i < p.columns; ++i) {
                const std::uint8_t* block = row.data() + std::size_t(i / 128U) * 132U;
                float s = 0.0F;
                std::memcpy(&s, block, sizeof(s));
                const float w = strix::weight::scalar_float::e4m3(block[4U + i % 128U]) * s;
                image_mismatch += std::bit_cast<std::uint32_t>(w) != std::bit_cast<std::uint32_t>(host_w[o * p.columns + i]);
            }
        }
        // Activations: five rows.
        std::vector<float> x(5U * p.columns);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = p.columns == kHidden ? embedding[i]
                                        : bf16_round(std::sin(0.37F * float(i % 9973U)) * (1.0F + float(i % 7U)));
        std::vector<float> host(5U * p.rows);
        for (unsigned r = 0; r < 5U; ++r)
            strix::core::linear_reference(host_w, std::span(x).subspan(r * p.columns, p.columns),
                                          std::span(host).subspan(r * p.rows, p.rows));
        std::uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_one = nullptr, *d_five = nullptr;
        if (!ok(hipMalloc(&d_w, image.size()), "malloc w") || !ok(hipMalloc(&d_x, x.size() * 4U), "malloc x") ||
            !ok(hipMalloc(&d_one, p.rows * 4U), "malloc one") || !ok(hipMalloc(&d_five, 5U * p.rows * 4U), "malloc five") ||
            !ok(hipMemcpy(d_w, image.data(), image.size(), hipMemcpyHostToDevice), "copy w") ||
            !ok(hipMemcpy(d_x, x.data(), x.size() * 4U, hipMemcpyHostToDevice), "copy x"))
            return false;
        const dl::View view{d_w, static_cast<unsigned>(p.columns), static_cast<unsigned>(p.rows), row_bytes};
        const auto t0 = std::chrono::steady_clock::now();
        if (!ok(dl::enqueue_tight_rows<wd::Format::e4m3_b128>(view, d_x, d_one, 1U, nullptr), "rows 1") ||
            !ok(dl::enqueue_tight_rows<wd::Format::e4m3_b128>(view, d_x, d_five, 5U, nullptr), "rows 5") ||
            !ok(hipDeviceSynchronize(), "sync"))
            return false;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::vector<float> one(p.rows), five(5U * p.rows);
        if (!ok(hipMemcpy(one.data(), d_one, one.size() * 4U, hipMemcpyDeviceToHost), "read one") ||
            !ok(hipMemcpy(five.data(), d_five, five.size() * 4U, hipMemcpyDeviceToHost), "read five"))
            return false;
        (void)hipFree(d_w), (void)hipFree(d_x), (void)hipFree(d_one), (void)hipFree(d_five);
        double err = 0.0, ref = 0.0, err64 = 0.0, host64 = 0.0;
        std::size_t bucket_mismatch = 0;
        for (std::size_t o = 0; o < p.rows; ++o)
            bucket_mismatch += std::bit_cast<std::uint32_t>(one[o]) != std::bit_cast<std::uint32_t>(five[o]);
        for (unsigned r = 0; r < 5U; ++r)
            for (std::size_t o = 0; o < p.rows; ++o) {
                double exact = 0.0;
                for (std::size_t i = 0; i < p.columns; ++i)
                    exact += double(host_w[o * p.columns + i]) * double(x[r * p.columns + i]);
                const double d = five[r * p.rows + o], h = host[r * p.rows + o];
                err += (d - h) * (d - h);
                ref += h * h;
                err64 += (d - exact) * (d - exact);
                host64 += (h - exact) * (h - exact);
            }
        const double rel = std::sqrt(err / ref), rel_dev = std::sqrt(err64 / ref), rel_host = std::sqrt(host64 / ref);
        const bool pass = image_mismatch == 0U && bucket_mismatch == 0U && rel <= 1.0e-6;
        all = all && pass;
        std::printf("%s %s rows=%zu cols=%zu image_mismatch=%zu bucket_mismatch=%zu rel_rms_dev_vs_host=%.3e "
                    "rel_rms_vs_f64 dev=%.3e host=%.3e first_launches_ms=%.2f\n",
                    pass ? "PASS" : "FAIL", name.c_str(), p.rows, p.columns, image_mismatch, bucket_mismatch, rel,
                    rel_dev, rel_host, ms);
    }
    return all;
}

float declared_dot(const float* w, const float* x, std::uint32_t width) {
    return strix::cpu::detail::chunk16_reduce(w, x, width, [](const float* a, const float* b, float* products) {
        for (unsigned i = 0; i < 16U; ++i) products[i] = a[i] * b[i];
    });
}

bool order(const std::string& dir, const std::vector<std::string>& names) {
    namespace dev = ernie::device;
    dev::Weights weights(dir);
    bool all = true;
    for (const auto& name : names) {
        const dev::Matrix& m = weights.matrix(name);
        const unsigned inputs = m.view.inputs, outputs = m.view.outputs;
        std::vector<float> host_w(std::size_t{outputs} * inputs);
        weights.host().read(name, host_w);
        std::size_t mismatch = 0, mismatch_bf16 = 0, total = 0, old_diff = 0;
        double old_err = 0.0, old_ref = 0.0;
        for (const unsigned rows : {1U, 5U, 16U, 19U}) {
            std::vector<float> x(std::size_t{rows} * inputs);
            if (inputs == kHidden)
                for (unsigned r = 0; r < rows; ++r)
                    weights.host().read("model.embed_tokens.weight", std::span(x).subspan(std::size_t{r} * inputs, inputs),
                                        std::size_t{100U + 977U * r} * kHidden);
            else
                for (std::size_t i = 0; i < x.size(); ++i)
                    x[i] = bf16_round(std::sin(0.37F * float(i % 9973U)) * (1.0F + float(i % 7U)));
            float *d_x = nullptr, *d_y = nullptr, *d_b = nullptr;
            const std::size_t out_count = std::size_t{rows} * outputs;
            if (!ok(hipMalloc(&d_x, x.size() * 4U), "malloc x") || !ok(hipMalloc(&d_y, out_count * 4U), "malloc y") ||
                !ok(hipMalloc(&d_b, out_count * 4U), "malloc b") ||
                !ok(hipMemcpy(d_x, x.data(), x.size() * 4U, hipMemcpyHostToDevice), "copy x") ||
                !ok(dev::linear<false>(m, d_x, d_y, rows, nullptr), "linear raw") ||
                !ok(dev::linear<true>(m, d_x, d_b, rows, nullptr), "linear bf16") || !ok(hipDeviceSynchronize(), "sync"))
                return false;
            std::vector<float> y(out_count), b(out_count);
            if (!ok(hipMemcpy(y.data(), d_y, y.size() * 4U, hipMemcpyDeviceToHost), "read y") ||
                !ok(hipMemcpy(b.data(), d_b, b.size() * 4U, hipMemcpyDeviceToHost), "read b"))
                return false;
            (void)hipFree(d_x), (void)hipFree(d_y), (void)hipFree(d_b);
            for (unsigned r = 0; r < rows; ++r)
                for (unsigned o = 0; o < outputs; ++o) {
                    const float want = declared_dot(&host_w[std::size_t{o} * inputs], &x[std::size_t{r} * inputs], inputs);
                    const std::size_t at = std::size_t{r} * outputs + o;
                    mismatch += std::bit_cast<std::uint32_t>(y[at]) != std::bit_cast<std::uint32_t>(want);
                    mismatch_bf16 += std::bit_cast<std::uint32_t>(b[at]) != std::bit_cast<std::uint32_t>(bf16_round(want));
                    if (rows == 5U) {
                        float fma_sum = 0.0F;
                        for (unsigned i = 0; i < inputs; ++i)
                            fma_sum = std::fma(host_w[std::size_t{o} * inputs + i], x[std::size_t{r} * inputs + i], fma_sum);
                        old_diff += std::bit_cast<std::uint32_t>(fma_sum) != std::bit_cast<std::uint32_t>(want);
                        old_err += (double(fma_sum) - want) * (double(fma_sum) - want);
                        old_ref += double(want) * want;
                    }
                    ++total;
                }
        }
        const bool pass = mismatch == 0U && mismatch_bf16 == 0U;
        all = all && pass;
        std::printf("%s %s format=%d outputs=%u inputs=%u sums=%zu bitwise_mismatch=%zu bitwise_mismatch_bf16_store=%zu "
                    "old_ordered_fma_differs_rows5=%zu old_rel_rms=%.3e\n",
                    pass ? "PASS" : "FAIL", name.c_str(), static_cast<int>(m.format), outputs, inputs, total, mismatch,
                    mismatch_bf16, old_diff, old_ref > 0.0 ? std::sqrt(old_err / old_ref) : 0.0);
    }
    return all;
}

namespace hc = strix::hc;
namespace hcc = strix::core::hc;
namespace norm = strix::ops::norm;

// The checkpoint residual site on the device (model data of the binding): Sinkhorn comb, F32 fn rows, BF16 stores,
// RMS eps after the root; the collapse feeding the norm keeps FP32 (CollapseVariance::before_store).
constexpr hc::Spec kSite{.streams = 4, .hidden = 0, .site = hc::Site::sublayer, .comb = hc::Comb::sinkhorn,
                         .sinkhorn_iters = 0, .fn = hc::FnType::f32, .store = hc::Store::bf16,
                         .post_magnitude = 2.0F, .norm_eps_outside_sqrt = true};
constexpr hc::Spec kCollapseF32 = [] {
    auto spec = kSite;
    spec.store = hc::Store::f32;
    return spec;
}();
constexpr unsigned kRows = 5U, kStreams = 4U, kMix = 24U, kIters = 20U;
constexpr float kEps = 1.0e-6F;

template <class T>
struct Dev {
    T* p = nullptr;
    explicit Dev(std::size_t n) { (void)ok(hipMalloc(&p, n * sizeof(T)), "malloc"); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) {
        (void)ok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    ~Dev() { (void)hipFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    std::vector<T> get(std::size_t n) const {
        std::vector<T> v(n);
        (void)ok(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "download");
        return v;
    }
};

std::size_t bit_mismatch(const float* a, const float* b, std::size_t n) {
    std::size_t m = 0;
    for (std::size_t i = 0; i < n; ++i) m += std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i]);
    return m;
}

bool hc_site(const ernie::CheckpointWeights& weights, const std::string& layer, const char* site, const char* gain_name,
             const std::vector<float>& streams, std::vector<float>& next) {
    constexpr unsigned hidden = kHidden, flat = kStreams * kHidden;
    const std::string hp = layer + site;
    std::vector<float> fn(std::size_t{flat} * kMix), base(kMix), gain(hidden), a(1);
    weights.read(hp + "mapping_proj.weight", fn);
    weights.read(hp + "bias", base);
    weights.read(layer + gain_name, gain);
    std::vector<float> scale(3);
    for (unsigned i = 0; i < 3U; ++i) {
        weights.read(hp + (i == 0U ? "alpha_pre" : i == 1U ? "alpha_post" : "alpha_res"), a);
        scale[i] = a[0];
    }
    // Host: the engine's calls (src/ernie/engine.cpp FirstRowReference::block run_site, checkpoint contract).
    hc::Spec host{};
    host.hidden = hidden;
    host.streams = kStreams;
    host.site = hc::Site::sublayer;
    host.sinkhorn_iters = kIters;
    host.post_magnitude = 2.0F;
    host.pre_eps = host.comb_eps = kEps;
    host.norm_eps = kEps;
    host.norm_eps_outside_sqrt = true;
    host.store = hc::Store::bf16;
    auto host_f32 = host;
    host_f32.store = hc::Store::f32;
    const hc::SiteWeights w{{}, fn, base, scale, hc::FnLayout::feature_major};
    std::vector<float> sub(std::size_t{kRows} * hidden), mixes(std::size_t{kRows} * kMix), m(sub.size()),
        normalized(sub.size());
    next.assign(streams.size(), 0.0F);
    for (std::size_t i = 0; i < sub.size(); ++i) sub[i] = bf16_round(0.05F * std::sin(0.013F * float(i % 65536U)));
    for (unsigned r = 0; r < kRows; ++r) {
        const auto row = std::span(streams).subspan(std::size_t{r} * flat, flat);
        const auto mix = hc::mixes(host, row, w);
        std::copy(mix.pre.begin(), mix.pre.end(), mixes.begin() + r * kMix);
        std::copy(mix.post.begin(), mix.post.end(), mixes.begin() + r * kMix + 4);
        std::copy(mix.comb.begin(), mix.comb.end(), mixes.begin() + r * kMix + 8);
        hc::collapse(host_f32, row, mix.pre, std::span(m).subspan(std::size_t{r} * hidden, hidden));
        hc::collapse_rms_bf16(host, row, mix.pre, gain, kEps, hc::CollapseVariance::before_store,
                              std::span(normalized).subspan(std::size_t{r} * hidden, hidden),
                              strix::attn::ReferenceOrder::declared);  // the device site norm is the declared lane tree
        hc::expand(host, std::span(sub).subspan(std::size_t{r} * hidden, hidden), row, mix,
                   std::span(next).subspan(std::size_t{r} * flat, flat));
    }
    // Device: fn transposed to mix-major rows (load-time data), gains as BF16 bits.
    std::vector<float> fn_rows(fn.size());
    for (unsigned j = 0; j < kMix; ++j)
        for (unsigned f = 0; f < flat; ++f) fn_rows[std::size_t{j} * flat + f] = fn[std::size_t{f} * kMix + j];
    std::vector<std::uint16_t> gain_bits(hidden);
    for (unsigned i = 0; i < hidden; ++i)
        gain_bits[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(gain[i]) >> 16U);
    using M = hcc::MixRow<kSite>;
    static_assert(sizeof(M) == kMix * sizeof(float));
    Dev<float> d_stream(streams), d_fn(fn_rows), d_base(base), d_scale(scale), d_sub(sub);
    Dev<float> d_partial(hcc::mix_partial_floats<kSite>(kRows, hidden)), d_m(m.size()), d_serial(m.size()),
        d_parallel(m.size()), d_fused(m.size()), d_next(next.size());
    Dev<std::uint16_t> d_gain(gain_bits);
    Dev<M> d_mix(kRows), d_fused_mix(kRows);
    hipStream_t s = nullptr;
    const norm::Bf16RmsRows serial{d_m.p, d_gain.p, d_serial.p, kRows, hidden, hidden, hidden};
    auto parallel = serial;
    parallel.output = d_parallel.p;
    using DeclaredNorm = norm::DeclaredSqrtOf<norm::Bf16RoundedNumeratorTraits>;
    if (!ok(hcc::enqueue_mixes<kSite>(d_stream.p, d_fn.p, d_base.p, d_scale.p, kRows, hidden, kIters, kEps, kEps, d_mix.p,
                                      d_partial.p, s), "mixes") ||
        !ok(hcc::enqueue_collapse<kCollapseF32>(d_stream.p, d_mix.p, kRows, hidden, d_m.p, s), "collapse") ||
        !ok(norm::enqueue_rms_bf16_rows_rounded_numerator(serial, kEps, norm::RmsRowsReduction::serial_reference, s),
            "norm serial") ||
        !ok(norm::enqueue_rms_bf16_rows_rounded_numerator<DeclaredNorm>(parallel, kEps, norm::RmsRowsReduction::parallel, s),
            "norm parallel") ||
        !ok(hcc::enqueue_expand<kSite>(hcc::SubSum{d_sub.p, nullptr, nullptr}, d_stream.p, d_mix.p, kRows, hidden,
                                       d_next.p, s), "expand") ||
        !ok(hcc::enqueue_mix_collapse_rms<kSite, strix::hc::Store::f32, DeclaredNorm, 4096U>(
                d_stream.p, d_fn.p, d_base.p, d_scale.p, kRows, kIters, kEps, kEps, d_gain.p, kEps, d_fused_mix.p,
                d_partial.p, d_fused.p, s), "fused mix, collapse and norm") ||
        !ok(hipDeviceSynchronize(), "sync"))
        return false;
    const auto dev_mix = d_mix.get(kRows);
    std::vector<float> dev_mixes(mixes.size());
    std::memcpy(dev_mixes.data(), dev_mix.data(), dev_mixes.size() * sizeof(float));
    const auto dev_m = d_m.get(m.size()), dev_serial = d_serial.get(m.size()), dev_parallel = d_parallel.get(m.size()),
               dev_next = d_next.get(next.size());
    unsigned max_ulp = 0;
    std::size_t differing = 0;
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        const auto x = std::bit_cast<std::uint32_t>(dev_parallel[i]) >> 16U;
        const auto y = std::bit_cast<std::uint32_t>(normalized[i]) >> 16U;
        const unsigned d = x > y ? x - y : y - x;
        max_ulp = std::max(max_ulp, d);
        differing += d != 0U;
    }
    const std::size_t mm = bit_mismatch(dev_mixes.data(), mixes.data(), mixes.size()),
                      cm = bit_mismatch(dev_m.data(), m.data(), m.size()),
                      sm = bit_mismatch(dev_serial.data(), normalized.data(), normalized.size()),
                      em = bit_mismatch(dev_next.data(), next.data(), next.size());
    const auto fused = d_fused.get(normalized.size());
    const auto fm = bit_mismatch(fused.data(), dev_parallel.data(), fused.size());
    const auto fused_mixes = d_fused_mix.get(kRows);
    const bool mix_equal = std::memcmp(dev_mix.data(), fused_mixes.data(), kRows * sizeof(M)) == 0;
    std::printf("fused_norm_mismatch=%zu fused_mix_identical=%u\n", fm, static_cast<unsigned>(mix_equal));
    const bool pass = mm == 0U && cm == 0U && sm == 0U && em == 0U && max_ulp <= 1U && fm == 0U && mix_equal;
    std::printf("%s %s%s rows=%u mix_mismatch=%zu/%zu collapse_f32_mismatch=%zu norm_serial_mismatch=%zu "
                "norm_parallel_bf16_ulp_max=%u (differing %zu/%zu) expand_mismatch=%zu/%zu pre0=%.6g post0=%.6g\n",
                pass ? "PASS" : "FAIL", layer.c_str(), site, kRows, mm, mixes.size(), cm, sm, max_ulp, differing,
                normalized.size(), em, next.size(), double(mixes[0]), double(mixes[4]));
    return pass;
}

bool hc_layer(const std::string& dir, unsigned layer) {
    ernie::Inventory inventory;
    if (const auto status = ernie::inspect_weights(dir, inventory); !status) {
        std::fprintf(stderr, "inventory: %s\n", status.detail.c_str());
        return false;
    }
    const ernie::CheckpointWeights weights(inventory);
    std::vector<float> streams(std::size_t{kRows} * kStreams * kHidden), next, ffn_next;
    std::vector<float> e(kHidden);
    for (unsigned r = 0; r < kRows; ++r) {
        weights.read("model.embed_tokens.weight", e, std::size_t{kTokens[r]} * kHidden);
        for (unsigned k = 0; k < kStreams; ++k)
            std::copy(e.begin(), e.end(), streams.begin() + static_cast<std::ptrdiff_t>((r * kStreams + k) * kHidden));
    }
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    const bool attention =
        hc_site(weights, prefix, "self_attention_hyper_connection.", "input_layernorm.weight", streams, next);
    const bool ffn = hc_site(weights, prefix, "mlp_hyper_connection.", "post_attention_layernorm.weight", next, ffn_next);
    return attention && ffn;
}

// The checkpoint head closure on the device: pre-only mixes (RMS eps inside the root), BF16 collapse store.
constexpr hc::Spec kHead{.streams = 4, .hidden = 0, .site = hc::Site::head, .comb = hc::Comb::sinkhorn,
                         .sinkhorn_iters = 0, .fn = hc::FnType::f32, .store = hc::Store::bf16,
                         .post_magnitude = 2.0F, .norm_eps_outside_sqrt = false};

bool head(const std::string& dir) {
    ernie::Inventory inventory;
    if (const auto status = ernie::inspect_weights(dir, inventory); !status) {
        std::fprintf(stderr, "inventory: %s\n", status.detail.c_str());
        return false;
    }
    const ernie::CheckpointWeights weights(inventory);
    constexpr unsigned hidden = kHidden, flat = kStreams * kHidden;
    // 1. Head closure + final norm (src/ernie/engine.cpp FirstRowReference::head_input, checkpoint contract).
    std::vector<float> fn(std::size_t{flat} * kStreams), base(kStreams), scale(1), gain(hidden);
    weights.read("model.mhc_contract.hc_head_fn", fn);
    weights.read("model.mhc_contract.hc_head_base", base);
    weights.read("model.mhc_contract.hc_head_scale", scale);
    weights.read("model.norm.weight", gain);
    std::vector<float> streams(std::size_t{kRows} * flat);
    for (std::size_t i = 0; i < streams.size(); ++i)  // stream 0 carries the large residual of the late layers
        streams[i] = bf16_round(std::sin(0.71F * float(i % 100003U)) * ((i / hidden) % kStreams == 0U ? 40.0F : 4.0F));
    hc::Spec host{};
    host.hidden = hidden;
    host.streams = kStreams;
    host.site = hc::Site::head;
    host.sinkhorn_iters = kIters;
    host.post_magnitude = 2.0F;
    host.pre_eps = host.comb_eps = kEps;
    host.norm_eps = kEps;
    host.store = hc::Store::bf16;
    const hc::SiteWeights w{{}, fn, base, scale, hc::FnLayout::feature_major};
    std::vector<float> pre(std::size_t{kRows} * kStreams), collapsed(std::size_t{kRows} * hidden), normalized;
    for (unsigned r = 0; r < kRows; ++r) {
        const auto row = std::span(streams).subspan(std::size_t{r} * flat, flat);
        const auto mix = hc::mixes(host, row, w);
        std::copy(mix.pre.begin(), mix.pre.end(), pre.begin() + r * kStreams);
        hc::collapse(host, row, mix.pre, std::span(collapsed).subspan(std::size_t{r} * hidden, hidden));
    }
    normalized = collapsed;
    for (unsigned r = 0; r < kRows; ++r)
        strix::core::rms_norm_bf16_reference(std::span(normalized).subspan(std::size_t{r} * hidden, hidden), gain, kEps);
    std::vector<float> fn_rows(fn.size());
    for (unsigned j = 0; j < kStreams; ++j)
        for (unsigned f = 0; f < flat; ++f) fn_rows[std::size_t{j} * flat + f] = fn[std::size_t{f} * kStreams + j];
    std::vector<std::uint16_t> gain_bits(hidden);
    for (unsigned i = 0; i < hidden; ++i)
        gain_bits[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(gain[i]) >> 16U);
    using M = hcc::MixRow<kHead>;
    static_assert(sizeof(M) == kStreams * sizeof(float));
    Dev<float> d_stream(streams), d_fn(fn_rows), d_base(base), d_scale(scale);
    Dev<float> d_partial(hcc::mix_partial_floats<kHead>(kRows, hidden)), d_c(collapsed.size()), d_serial(collapsed.size()),
        d_parallel(collapsed.size()), d_fused(collapsed.size());
    Dev<std::uint16_t> d_gain(gain_bits);
    Dev<M> d_mix(kRows), d_fused_mix(kRows);
    const norm::Bf16RmsRows serial{d_c.p, d_gain.p, d_serial.p, kRows, hidden, hidden, hidden};
    auto parallel = serial;
    parallel.output = d_parallel.p;
    if (!ok(hcc::enqueue_mixes<kHead>(d_stream.p, d_fn.p, d_base.p, d_scale.p, kRows, hidden, 0U, kEps, kEps, d_mix.p,
                                      d_partial.p, nullptr), "head mixes") ||
        !ok(hcc::enqueue_collapse<kHead>(d_stream.p, d_mix.p, kRows, hidden, d_c.p, nullptr), "head collapse") ||
        !ok(norm::enqueue_rms_bf16_rows(serial, kEps, norm::RmsRowsReduction::serial_reference, nullptr), "norm serial") ||
        !ok(norm::enqueue_rms_bf16_rows<norm::Bf16DeclaredSqrtTraits>(parallel, kEps, norm::RmsRowsReduction::parallel, nullptr), "norm parallel") ||
        !ok(hcc::enqueue_mix_collapse_rms<kHead, hc::Store::bf16, norm::Bf16DeclaredSqrtTraits, hidden>(
                d_stream.p, d_fn.p, d_base.p, d_scale.p, kRows, 0U, kEps, kEps, d_gain.p, kEps, d_fused_mix.p,
                d_partial.p, d_fused.p, nullptr), "fused head closure") ||
        !ok(hipDeviceSynchronize(), "sync"))
        return false;
    const auto dev_mix = d_mix.get(kRows);
    std::vector<float> dev_pre(pre.size());
    std::memcpy(dev_pre.data(), dev_mix.data(), dev_pre.size() * sizeof(float));
    const auto dev_c = d_c.get(collapsed.size()), dev_serial = d_serial.get(collapsed.size()),
               dev_parallel = d_parallel.get(collapsed.size());
    unsigned max_ulp = 0;
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        const auto x = std::bit_cast<std::uint32_t>(dev_parallel[i]) >> 16U;
        const auto y = std::bit_cast<std::uint32_t>(normalized[i]) >> 16U;
        max_ulp = std::max(max_ulp, x > y ? x - y : y - x);
    }
    const std::size_t pm = bit_mismatch(dev_pre.data(), pre.data(), pre.size()),
                      cm = bit_mismatch(dev_c.data(), collapsed.data(), collapsed.size()),
                      sm = bit_mismatch(dev_serial.data(), normalized.data(), normalized.size());
    const auto fused = d_fused.get(normalized.size());
    const auto fm = bit_mismatch(fused.data(), dev_parallel.data(), fused.size());
    const auto fused_mixes = d_fused_mix.get(kRows);
    const bool mix_equal = std::memcmp(dev_mix.data(), fused_mixes.data(), kRows * sizeof(M)) == 0;
    std::printf("fused_head_norm_mismatch=%zu fused_head_mix_identical=%u\n", fm, static_cast<unsigned>(mix_equal));
    const bool closure_pass = pm == 0U && cm == 0U && sm == 0U && max_ulp <= 1U && fm == 0U && mix_equal;
    std::printf("%s head-closure rows=%u pre_mismatch=%zu/%zu collapse_mismatch=%zu norm_serial_mismatch=%zu "
                "norm_parallel_bf16_ulp_max=%u pre0=%.6g\n",
                closure_pass ? "PASS" : "FAIL", kRows, pm, pre.size(), cm, sm, max_ulp, double(pre[0]));

    // 2. MultiMax (linear / quadratic hinges): every threshold, its neighbours, signed zeros, NaN, +-inf, a sweep.
    strix::core::LinearQuadraticHinges hinges;
    weights.read("model.lm_head.multimax_ranges", hinges.thresholds);
    weights.read("model.lm_head.multimax_ts", hinges.gains);
    std::vector<float> logits;
    for (const float t : hinges.thresholds)
        for (const float v : {t, std::nextafter(t, -1e30F), std::nextafter(t, 1e30F), -t, 2.0F * t, 0.5F * t})
            logits.push_back(v);
    for (const float v : {0.0F, -0.0F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(), 1e30F, -1e30F, 1e-40F, -1e-40F})
        logits.push_back(v);
    while (logits.size() < 201216U) logits.push_back(-60.0F + 120.0F * float(logits.size()) / 201216.0F);
    bool hinge_pass = true;
    for (const bool mask : {false, true}) {
        auto host_logits = logits;
        strix::core::apply_logit_epilogue(host_logits, hinges, mask);
        Dev<float> d_logits(logits);
        if (!ok(strix::core::enqueue_logit_hinges(1U, static_cast<unsigned>(logits.size()), d_logits.p, hinges, mask,
                                                  nullptr), "hinges") ||
            !ok(hipDeviceSynchronize(), "sync"))
            return false;
        const auto dev_logits = d_logits.get(logits.size());
        std::size_t mismatch = 0;
        for (std::size_t i = 0; i < logits.size(); ++i) {
            const bool both_nan = std::isnan(dev_logits[i]) && std::isnan(host_logits[i]);
            mismatch += !both_nan && std::bit_cast<std::uint32_t>(dev_logits[i]) != std::bit_cast<std::uint32_t>(host_logits[i]);
        }
        hinge_pass = hinge_pass && mismatch == 0U;
        std::printf("%s multimax preserve_mask=%d logits=%zu mismatch=%zu thresholds=%g,%g,%g,%g gains=%g,%g,%g,%g\n",
                    mismatch == 0U ? "PASS" : "FAIL", int(mask), logits.size(), mismatch,
                    double(hinges.thresholds[0]), double(hinges.thresholds[1]), double(hinges.thresholds[2]),
                    double(hinges.thresholds[3]), double(hinges.gains[0]), double(hinges.gains[1]),
                    double(hinges.gains[2]), double(hinges.gains[3]));
    }
    return closure_pass && hinge_pass;
}

} // namespace

int main(int argc, char** argv) {
    const bool is_proj = argc >= 4 && std::strcmp(argv[1], "proj") == 0;
    const bool is_order = argc >= 4 && std::strcmp(argv[1], "order") == 0;
    const bool is_hc = argc == 4 && std::strcmp(argv[1], "hc") == 0;
    const bool is_head = argc == 3 && std::strcmp(argv[1], "head") == 0;
    if (!is_proj && !is_order && !is_hc && !is_head) {
        std::fprintf(stderr, "usage: %s proj MODEL_DIR TENSOR... | order MODEL_DIR TENSOR... | hc MODEL_DIR LAYER | head MODEL_DIR\n", argv[0]);
        return 2;
    }
    try {
        if (is_proj && !proj(argv[2], std::vector<std::string>(argv + 3, argv + argc))) return 1;
        if (is_order && !order(argv[2], std::vector<std::string>(argv + 3, argv + argc))) return 1;
        if (is_hc && !hc_layer(argv[2], static_cast<unsigned>(std::stoul(argv[3])))) return 1;
        if (is_head && !head(argv[2])) return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("ernie-fixture %s: PASS\n", argv[1]);
    return 0;
}
