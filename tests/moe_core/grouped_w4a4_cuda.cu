// Device fixture + no-model bench of the grouped W4A4 expert tile (moe_core/grouped_w4a4.hpp, sm_120a).
// 1. Quantiser: FP32 rows by assignment index and BF16 rows, bitwise against a host reference of the family rule.
// 2. Projection: ragged tiles (1..64 rows, offsets, contiguous and interleaved-halves weights, K 2304 and 1152) against a double
//    reference of the same NVFP4 operands (FP32 tensor accumulation, bound 1e-4 of the absolute product sum), padding never
//    stored, two launches bitwise equal.
// 3. Bench (--bench): one Inkling-class chunk (128 experts x 2 tiles of 64 rows) per projection, BF16 shift-decode tile vs
//    quantiser + W4A4 tile, median of 20 launches each (cudaEvent); then the same chunk in the tall plan (uneven expert loads,
//    tiles of <= 128 rows), BF16 tile vs W4A4 tile, with the W4A4 output digest; BENCH-R2 lines: the two-term quantiser +
//    projection.
// DIGEST lines: FNV-1a of the projection outputs of the fixture (identity evidence between two builds).
// 4. Two-term rule r2@1: quantiser [term 1 | residual term] bitwise against the host rule, projection q1 W + q2 W (one K sweep)
//    against the double reference.
#include "cuda/core/grouped_w4a4.hpp"
#include "cuda/core/arch/sm120/grouped_w4a4_layout.hpp"
#include "cuda/core/mma_tile.cuh"
#include "strix/moe/activation_policy.hpp"
#include "moe_core/expert_activation.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace gw = strix::moe_core::grouped_w4a4;
namespace packed = strix::weight::microscaled;
namespace view = strix::moe_core::grouped_microscaled;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);     \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

// ---- host reference of the family quantiser (exhaustive nearest, ties to the even code)
float e4m3_value(unsigned c) {
    const unsigned e = (c >> 3) & 15U, m = c & 7U;
    return e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0F + static_cast<float>(m) / 8.0F, static_cast<int>(e) - 7);
}
std::uint8_t encode_e4m3_satfinite(float x) {  // x >= 0 finite
    unsigned best = 0;
    for (unsigned c = 1; c <= 0x7eU; ++c) {
        const float d = std::fabs(e4m3_value(c) - x), b = std::fabs(e4m3_value(best) - x);
        if (d < b || (d == b && (c & 1U) == 0U)) best = c;
    }
    return static_cast<std::uint8_t>(best);
}
float e2m1_value(unsigned n) {
    static constexpr float mag[8] = {0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F};
    return (n & 8U) ? -mag[n & 7U] : mag[n & 7U];
}
std::uint8_t encode_e2m1(float x) {  // |x| <= 6
    const float a = std::fabs(x);
    unsigned best = 0;
    for (unsigned c = 1; c < 8U; ++c) {
        const float d = std::fabs(e2m1_value(c) - a), b = std::fabs(e2m1_value(best) - a);
        if (d < b || (d == b && (c & 1U) == 0U)) best = c;
    }
    return static_cast<std::uint8_t>(best | (std::signbit(x) ? 8U : 0U));
}
// Expected residual of the two-term rule r2@1, written independently of moe_core/nvfp4_act_rule.hpp: the literal E2M1
// values above and one FP32 FMA per element, r_i = -fma(q_i, scale, -v_i) = v_i - q_i * scale rounded once.
void residual_expected(const float (&v)[16], float scale, const std::uint8_t* codes, float (&r)[16]) {
    for (unsigned i = 0; i < 16U; ++i) r[i] = -std::fma(e2m1_value((codes[i / 2U] >> (4U * (i & 1U))) & 15U), scale, -v[i]);
}
// Code bytes equal up to the sign of zero (E2M1 0x8 = -0 decodes to 0 like 0x0).
bool same_codes(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
    const auto norm = [](std::uint8_t v) {
        const unsigned lo = (v & 15U) == 8U ? 0U : (v & 15U), hi = (v >> 4U) == 8U ? 0U : (v >> 4U);
        return lo | (hi << 4U);
    };
    for (std::size_t i = 0; i < n; ++i)
        if (norm(a[i]) != norm(b[i])) return false;
    return true;
}
// fixed_ts: the row scale of term 1 (the two-term rule encodes the residual at the same row scale).
void quantize_host(const float* x, unsigned width, std::uint8_t* codes, std::uint8_t* scales, float* rs, bool mse = false,
                   const float* fixed_ts = nullptr) {
    float amax = 0.F;
    for (unsigned i = 0; i < width; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float ts = fixed_ts ? *fixed_ts : amax / gw::kRowScaleDiv;
    *rs = ts;
    for (unsigned q = 0; q < width / 16U; ++q) {
        float a16 = 0.F;
        for (unsigned i = 0; i < 16U; ++i) a16 = std::max(a16, std::fabs(x[16U * q + i]));
        std::uint8_t sc = 0;
        float scale = 0.F;
        if (ts > 0.F) {
            sc = encode_e4m3_satfinite(std::min(448.F, (a16 / 6.F) / ts));
            if (mse) {  // scale rule mse@1 (moe_core/nvfp4_act_rule.hpp), from the nearest code
                float v[16];
                std::memcpy(v, x + 16U * q, sizeof v);
                sc = strix::moe_core::nvfp4_act::search_scale_code(v, ts, sc);
            }
            scale = e4m3_value(sc) * ts;
        }
        scales[q] = sc;
        for (unsigned p = 0; p < 8U; ++p) {
            const float u = scale != 0.F ? std::min(6.F, std::max(-6.F, x[16U * q + 2U * p] / scale)) : 0.F;
            const float w = scale != 0.F ? std::min(6.F, std::max(-6.F, x[16U * q + 2U * p + 1U] / scale)) : 0.F;
            codes[8U * q + p] = static_cast<std::uint8_t>(encode_e2m1(u) | (encode_e2m1(w) << 4U));
        }
    }
}
float bf16_round(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffU + ((u >> 16) & 1U);
    u &= 0xffff0000U;
    float y;
    std::memcpy(&y, &u, 4);
    return y;
}
std::uint16_t bf16_bits(float x) {
    std::uint32_t u;
    const float y = bf16_round(x);
    std::memcpy(&u, &y, 4);
    return static_cast<std::uint16_t>(u >> 16);
}

template <class T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T) + 256));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// Output digest of a projection (the identity evidence between two builds of this fixture: same seeds, same bytes).
std::uint64_t fnv1a64(const void* p, std::size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    return h;
}

struct Expert {
    std::vector<std::uint8_t> codes, scales;
    packed::RowOrder order;
};

void check_tiles(gw::Args args, float* output, const std::vector<float>& incumbent, std::vector<float>& result) {
    const auto bytes = incumbent.size() * sizeof(float);
    for (unsigned rows : {16U, 32U, 64U, 128U}) {
        for (unsigned outputs : {64U, 128U}) {
            for (unsigned stages : {2U, 3U, 4U}) {
                args.tile = {rows, outputs, stages};
                if (!gw::valid_tile(args.tile)) continue;
                args.adaptive_decode_rows = args.terms == 1U && outputs == gw::kTileOutputs &&
                                            stages == gw::decode_tile_stages(rows);
                CK(cudaMemset(output, 0xff, bytes));
                CK(strix::cuda::core::grouped_w4a4::launch(args, nullptr));
                CK(cudaMemcpy(result.data(), output, bytes, cudaMemcpyDeviceToHost));
                check(std::memcmp(incumbent.data(), result.data(), bytes) == 0, "tile schedule preserves projection bits");
            }
        }
    }
}

void correctness(std::mt19937& rng) {
    constexpr unsigned kOut = 256U, kTokens = 40U;
    const unsigned widths[2] = {2304U, 1152U};
    const struct { unsigned expert, rows; } tiles_spec[] = {{0, 64}, {0, 17}, {1, 1}, {2, 64}, {3, 33}, {1, 50}};
    for (unsigned wi = 0; wi < 2U; ++wi) {
        const unsigned K = widths[wi];
        std::uniform_int_distribution<int> byte(0, 255), sc(0x28, 0x48);
        std::normal_distribution<float> normal(0.F, 1.F);
        std::vector<Expert> experts(4);
        for (unsigned e = 0; e < 4U; ++e) {
            experts[e].codes.resize(std::size_t{kOut} * K / 2U);
            experts[e].scales.resize(std::size_t{kOut} * K / 16U);
            for (auto& b : experts[e].codes) b = static_cast<std::uint8_t>(byte(rng));
            for (auto& b : experts[e].scales) b = static_cast<std::uint8_t>(sc(rng));
            experts[e].order = (e & 1U) ? packed::RowOrder::interleaved_halves : packed::RowOrder::contiguous;
        }
        unsigned assignments = 0;
        for (const auto& t : tiles_spec) assignments += t.rows;
        std::vector<float> tokens(std::size_t{kTokens} * K);
        for (auto& v : tokens) {  // two sequenced draws: the fixture's inputs (and digests) must not depend on the compiler
            const float n = normal(rng);
            v = n * (1.F + static_cast<float>(byte(rng) % 7));
        }
        std::vector<std::uint32_t> index(assignments);
        for (auto& i : index) i = static_cast<std::uint32_t>(byte(rng)) % kTokens;
        // device operands
        std::vector<std::uint8_t*> dcodes(4), dscales(4);
        for (unsigned e = 0; e < 4U; ++e) {
            dcodes[e] = upload(experts[e].codes);
            dscales[e] = upload(experts[e].scales);
        }
        float* dtokens = upload(tokens);
        std::uint32_t* dindex = upload(index);
        const auto layout = gw::image_layout(assignments, K);
        std::uint8_t* dimage = nullptr;
        CK(cudaMalloc(&dimage, layout.bytes));
        const auto image = gw::make_image(dimage, assignments, K);
        CK(strix::cuda::core::grouped_w4a4::quantize(
            gw::QuantizeArgs<float>{dtokens, K, dindex, assignments, K, image, nullptr}, nullptr));
        // quantiser bitwise
        std::vector<std::uint8_t> qc(std::size_t{assignments} * K / 2U), qs(std::size_t{assignments} * K / 16U);
        std::vector<float> qr(assignments);
        CK(cudaMemcpy(qc.data(), image.codes, qc.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qs.data(), image.scales, qs.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qr.data(), image.row_scale, qr.size() * 4, cudaMemcpyDeviceToHost));
        bool quant_ok = true;
        std::vector<std::uint8_t> hc(K / 2U), hs(K / 16U);
        for (unsigned a = 0; a < assignments; ++a) {
            float hr;
            quantize_host(tokens.data() + std::size_t{index[a]} * K, K, hc.data(), hs.data(), &hr);
            quant_ok = quant_ok && hr == qr[a] && same_codes(hc.data(), qc.data() + std::size_t{a} * K / 2U, hc.size()) &&
                       std::memcmp(hs.data(), qs.data() + std::size_t{a} * K / 16U, hs.size()) == 0;
        }
        check(quant_ok, "quantiser FP32 gather bitwise");
        // scale rule mse@1: same image layout, bitwise against the host rule
        CK(strix::cuda::core::grouped_w4a4::quantize(gw::QuantizeArgs<float>{dtokens, K, dindex, assignments, K, image, nullptr},
                                                     nullptr, gw::ScaleRule::mse));
        CK(cudaMemcpy(qc.data(), image.codes, qc.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qs.data(), image.scales, qs.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qr.data(), image.row_scale, qr.size() * 4, cudaMemcpyDeviceToHost));
        quant_ok = true;
        unsigned moved = 0;
        for (unsigned a = 0; a < assignments; ++a) {
            float hr;
            std::vector<std::uint8_t> nc(K / 2U), ns(K / 16U);
            quantize_host(tokens.data() + std::size_t{index[a]} * K, K, hc.data(), hs.data(), &hr, true);
            quantize_host(tokens.data() + std::size_t{index[a]} * K, K, nc.data(), ns.data(), &hr);
            for (unsigned q = 0; q < K / 16U; ++q) moved += hs[q] != ns[q] ? 1U : 0U;
            quant_ok = quant_ok && hr == qr[a] && same_codes(hc.data(), qc.data() + std::size_t{a} * K / 2U, hc.size()) &&
                       std::memcmp(hs.data(), qs.data() + std::size_t{a} * K / 16U, hs.size()) == 0;
        }
        check(quant_ok && moved > 0U, "quantiser mse@1 FP32 gather bitwise (and some group scales move)");
        std::printf("mse@1: %u of %u group scales differ from nearest@1\n", moved,assignments * (K / 16U));
        CK(strix::cuda::core::grouped_w4a4::quantize(gw::QuantizeArgs<float>{dtokens, K, dindex, assignments, K, image, nullptr},
                                                     nullptr));
        // BF16 source rows (contiguous), bitwise as their FP32 widening
        std::vector<std::uint16_t> brows(std::size_t{assignments} * K);
        std::vector<float> bwide(brows.size());
        for (std::size_t i = 0; i < brows.size(); ++i) {
            brows[i] = bf16_bits(tokens[(i / K) % kTokens * K + i % K]);
            bwide[i] = bf16_round(tokens[(i / K) % kTokens * K + i % K]);
        }
        std::uint16_t* dbrows = upload(brows);
        std::uint8_t* dimage2 = nullptr;
        CK(cudaMalloc(&dimage2, layout.bytes));
        const auto image2 = gw::make_image(dimage2, assignments, K);
        CK(strix::cuda::core::grouped_w4a4::quantize(
            gw::QuantizeArgs<std::uint16_t>{dbrows, K, nullptr, assignments, K, image2, nullptr}, nullptr));
        CK(cudaMemcpy(qc.data(), image2.codes, qc.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qs.data(), image2.scales, qs.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qr.data(), image2.row_scale, qr.size() * 4, cudaMemcpyDeviceToHost));
        quant_ok = true;
        for (unsigned a = 0; a < assignments; ++a) {
            float hr;
            quantize_host(bwide.data() + std::size_t{a} * K, K, hc.data(), hs.data(), &hr);
            quant_ok = quant_ok && hr == qr[a] && same_codes(hc.data(), qc.data() + std::size_t{a} * K / 2U, hc.size()) &&
                       std::memcmp(hs.data(), qs.data() + std::size_t{a} * K / 16U, hs.size()) == 0;
        }
        check(quant_ok, "quantiser BF16 rows bitwise");
        // projection over the FP32-gather image
        CK(cudaMemcpy(qc.data(), image.codes, qc.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qs.data(), image.scales, qs.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qr.data(), image.row_scale, qr.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<std::uint16_t> base(std::size_t{assignments} * K + 8U);  // index base only (never read)
        std::uint16_t* dbase = upload(base);
        float* dout = nullptr;
        const std::size_t out_bytes = std::size_t{assignments} * kOut * 4U;
        CK(cudaMalloc(&dout, out_bytes));
        CK(cudaMemset(dout, 0xff, out_bytes));  // NaN poison: padding rows must never be stored over live rows
        std::vector<view::TileRows> tiles;
        unsigned first = 0;
        const float outer = 0.0123F;
        for (const auto& t : tiles_spec) {
            const packed::PackedMatrix w{dcodes[t.expert], dscales[t.expert], kOut, K, outer, experts[t.expert].order};
            view::TileRows tile{w, dbase + std::size_t{first} * K, dout + std::size_t{first} * kOut, K, kOut, t.rows};
            check(gw::fits_tile(tile, K, kOut), "fixture tile admitted");
            tiles.push_back(tile);
            first += t.rows;
        }
        view::TileRows* dtiles = upload(tiles);
        const gw::Args args{{dtiles, static_cast<unsigned>(tiles.size()), K, kOut, nullptr, nullptr, 64U}, dbase, image};
        CK(strix::cuda::core::grouped_w4a4::launch(args, nullptr));
        CK(cudaDeviceSynchronize());
        std::vector<float> got(std::size_t{assignments} * kOut), again(got.size());
        CK(cudaMemcpy(got.data(), dout, out_bytes, cudaMemcpyDeviceToHost));
        std::printf("DIGEST projection K %u fnv1a64 %016llx\n", K, static_cast<unsigned long long>(fnv1a64(got.data(), out_bytes)));
        CK(strix::cuda::core::grouped_w4a4::launch(args, nullptr));
        CK(cudaMemcpy(again.data(), dout, out_bytes, cudaMemcpyDeviceToHost));
        check(std::memcmp(got.data(), again.data(), out_bytes) == 0, "two launches bitwise equal");
        {
            // Exercise the shared GELU epilogue on both schedules of the same
            // NVFP4 projection, including ragged and interleaved expert tiles.
            namespace act = strix::moe_core::expert_activation;
            const std::size_t values = std::size_t{assignments} * kOut / 2U;
            std::vector<std::uint16_t> gelu(values), candidate(values);
            std::uint16_t* dgelu = upload(gelu);
            const act::Args epilogue{dout, dgelu, assignments, kOut / 2U, kOut, kOut / 2U, nullptr, act::Form::gelu_tanh};
            CK(act::launch(epilogue, 0.0F, 0.0F, nullptr));
            CK(cudaMemcpy(gelu.data(), dgelu, values * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
            auto small = args;
            small.tile = {64U, kOut >= 128U ? 128U : 64U, 0U};
            CK(strix::cuda::core::grouped_w4a4::launch(small, nullptr));
            CK(act::launch(epilogue, 0.0F, 0.0F, nullptr));
            CK(cudaMemcpy(candidate.data(), dgelu, values * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
            check(gelu == candidate, "NVFP4 + GELU, 128- versus 64-row schedules");
            CK(cudaFree(dgelu));
        }
        {  // 128-row plan: expert 0's two tiles (64 + 17 rows) as one 81-row tile, run as row slices: bitwise the 64-row plan.
            std::vector<view::TileRows> merged(tiles.begin() + 1, tiles.end());
            merged.front() = tiles[0];
            merged.front().rows = tiles[0].rows + tiles[1].rows;
            check(gw::fits_tile(merged.front(), K, kOut), "81-row tile of a 128-row plan admitted");
            view::TileRows* dmerged = upload(merged);
            const gw::Args margs{{dmerged, static_cast<unsigned>(merged.size()), K, kOut, nullptr, nullptr, 128U}, dbase,
                                 image};
            CK(cudaMemset(dout, 0xff, out_bytes));
            CK(strix::cuda::core::grouped_w4a4::launch(margs, nullptr));
            CK(cudaMemcpy(again.data(), dout, out_bytes, cudaMemcpyDeviceToHost));
            check(std::memcmp(got.data(), again.data(), out_bytes) == 0, "128-row plan (row slices) bitwise the 64-row plan");
            check_tiles(margs, dout, got, again);
            CK(cudaFree(dmerged));
        }
        {  // token image: the kTokens token rows quantised once, the projection reads image row index[first + r]: bitwise the
           // image quantised per assignment from the gathered rows (every assignment of a token reads the same codes).
            std::uint8_t* dtoken = nullptr;
            CK(cudaMalloc(&dtoken, gw::image_layout(kTokens, K).bytes));
            const auto timage = gw::make_image(dtoken, kTokens, K);
            CK(strix::cuda::core::grouped_w4a4::quantize(gw::QuantizeArgs<float>{dtokens, K, nullptr, kTokens, K, timage, nullptr},
                                                         nullptr));
            gw::Args targs = args;
            targs.input = timage;
            targs.row_index = dindex;
            CK(cudaMemset(dout, 0xff, out_bytes));
            CK(strix::cuda::core::grouped_w4a4::launch(targs, nullptr));
            CK(cudaMemcpy(again.data(), dout, out_bytes, cudaMemcpyDeviceToHost));
            check(std::memcmp(got.data(), again.data(), out_bytes) == 0, "token image + row index bitwise the per-assignment image");
            // Paired gate/up must use the same BF16 roundings and token scale as the unfused path.
            namespace act = strix::moe_core::expert_activation;
            constexpr float gate_cap = 5.0F, up_cap = 7.0F;
            constexpr unsigned inner = kOut / 2U;
            const std::size_t values = std::size_t{assignments} * inner;
            const auto bytes = values * sizeof(std::uint16_t);
            std::vector<std::uint16_t> reference(values), candidate(values);
            auto* activated = upload(reference);
            CK(act::launch({dout, activated, assignments, inner, kOut, inner, nullptr}, gate_cap, up_cap, nullptr));
            CK(cudaMemcpy(reference.data(), activated, bytes, cudaMemcpyDeviceToHost));
            targs.tiles.gate_cap = gate_cap;
            targs.tiles.up_cap = up_cap;
            targs.tiles.rebase_to = activated;
            targs.store_bf16_activation = true;
            targs.adaptive_decode_rows = true;
            for (const unsigned block_rows : {16U, 32U, 64U, 128U}) {
                targs.tile = {block_rows, gw::kTileOutputs, gw::decode_tile_stages(block_rows)};
                CK(cudaMemset(activated, 0xff, bytes));
                CK(strix::cuda::core::grouped_w4a4::launch(targs, nullptr));
                CK(cudaMemcpy(candidate.data(), activated, bytes, cudaMemcpyDeviceToHost));
                check(reference == candidate, "fused NVFP4 gate-up matches the separate BF16 activation");
            }
            CK(cudaFree(activated));
            CK(cudaFree(dtoken));
        }
        double worst = 0.0;
        first = 0;
        for (const auto& t : tiles_spec) {
            const auto& ex = experts[t.expert];
            for (unsigned r = 0; r < t.rows; ++r) {
                const unsigned a = first + r;
                for (unsigned o = 0; o < kOut; ++o) {
                    const auto prow = packed::physical_row(ex.order, kOut, o);
                    double sum = 0.0, mag = 0.0;
                    for (unsigned k = 0; k < K; ++k) {
                        const double wv = e2m1_value((ex.codes[prow * (K / 2U) + k / 2U] >> (4U * (k & 1U))) & 15U) *
                                          e4m3_value(ex.scales[prow * (K / 16U) + k / 16U]);
                        const double xv = e2m1_value((qc[std::size_t{a} * K / 2U + k / 2U] >> (4U * (k & 1U))) & 15U) *
                                          e4m3_value(qs[std::size_t{a} * K / 16U + k / 16U]);
                        sum += wv * xv;
                        mag += std::fabs(wv * xv);
                    }
                    const double scale = static_cast<double>(outer) * qr[a];
                    const double want = sum * scale, bound = 1e-4 * mag * scale + 1e-30;
                    const double err = std::fabs(static_cast<double>(got[std::size_t{a} * kOut + o]) - want);
                    if (!(err <= bound)) {
                        if (worst == 0.0)
                            std::printf("  K %u assignment %u output %u got %.9g want %.9g\n", K, a, o,
                                        static_cast<double>(got[std::size_t{a} * kOut + o]), want);
                        worst = 1.0;
                    }
                }
            }
            first += t.rows;
        }
        check(worst == 0.0, "W4A4 projection within 1e-4 of the product magnitude (and every live row stored)");
        {  // Two-term rule r2@1 (mse@1 terms, then nearest@1 terms): the quantiser bitwise against the host rule (term 1 = the one-term mse@1 image,
           // term 2 = the image of the residual at the same row scale), the projection = the double sum over [q1 | q2] x [W | W].
            const auto layout2 = gw::image_layout(assignments, K, 2U);
            std::uint8_t* dimage3 = nullptr;
            CK(cudaMalloc(&dimage3, layout2.bytes));
            const auto image3 = gw::make_image(dimage3, assignments, K, 2U);
            std::vector<std::uint8_t> c2(std::size_t{assignments} * K), s2(std::size_t{assignments} * K / 8U);
            std::vector<float> r2(assignments);
            std::vector<std::uint8_t> h2c(K / 2U), h2s(K / 16U);
            std::vector<float> resid(K);
            for (const bool mse : {true, false}) {  // r2@1 with mse@1 terms, then with nearest@1 terms (class nvfp4_r2)
                const auto rule = mse ? gw::ScaleRule::mse : gw::ScaleRule::nearest;
                CK(strix::cuda::core::grouped_w4a4::quantize(
                    gw::QuantizeArgs<float>{dtokens, K, dindex, assignments, K, image3, nullptr, 2U}, nullptr, rule));
                CK(cudaMemcpy(c2.data(), image3.codes, c2.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(s2.data(), image3.scales, s2.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(r2.data(), image3.row_scale, r2.size() * 4, cudaMemcpyDeviceToHost));
                bool ok2 = true;
                for (unsigned a = 0; a < assignments; ++a) {
                    const float* x = tokens.data() + std::size_t{index[a]} * K;
                    float hr;
                    quantize_host(x, K, hc.data(), hs.data(), &hr, mse);
                    for (unsigned q = 0; q < K / 16U; ++q) {
                        float v[16], r[16];
                        std::memcpy(v, x + 16U * q, sizeof v);
                        residual_expected(v, e4m3_value(hs[q]) * hr, hc.data() + 8U * q, r);
                        std::memcpy(resid.data() + 16U * q, r, sizeof r);
                    }
                    float hr2;
                    quantize_host(resid.data(), K, h2c.data(), h2s.data(), &hr2, mse, &hr);
                    const std::uint8_t* dc = c2.data() + std::size_t{a} * K;
                    const std::uint8_t* ds = s2.data() + std::size_t{a} * K / 8U;
                    ok2 = ok2 && hr == r2[a] && same_codes(hc.data(), dc, K / 2U) && same_codes(h2c.data(), dc + K / 2U, K / 2U) &&
                          std::memcmp(hs.data(), ds, K / 16U) == 0 && std::memcmp(h2s.data(), ds + K / 16U, K / 16U) == 0;
                }
                check(ok2, "quantiser r2@1 (each rule) FP32 gather: scales and row scale bitwise, codes equal modulo signed zero, "
                           "residual expected independently (literal E2M1 values, FP32 FMA)");
                const gw::Args args2{{dtiles, static_cast<unsigned>(tiles.size()), K, kOut, nullptr, nullptr, 64U}, dbase, image3, nullptr, 2U};
                check(gw::fits(args2) && !gw::fits(gw::Args{args2.tiles, dbase, image, nullptr, 2U}),
                      "two-term projection admits a two-term image only");
                CK(cudaMemset(dout, 0xff, out_bytes));
                CK(strix::cuda::core::grouped_w4a4::launch(args2, nullptr));
                CK(cudaMemcpy(got.data(), dout, out_bytes, cudaMemcpyDeviceToHost));
                check_tiles(args2, dout, got, again);
                double worst2 = 0.0;
                first = 0;
                for (const auto& t : tiles_spec) {
                    const auto& ex = experts[t.expert];
                    for (unsigned r = 0; r < t.rows; ++r) {
                        const unsigned a = first + r;
                        for (unsigned o = 0; o < kOut; ++o) {
                            const auto prow = packed::physical_row(ex.order, kOut, o);
                            double sum = 0.0, mag = 0.0;
                            for (unsigned k = 0; k < 2U * K; ++k) {
                                const unsigned kw = k % K;
                                const double wv = e2m1_value((ex.codes[prow * (K / 2U) + kw / 2U] >> (4U * (kw & 1U))) & 15U) *
                                                  e4m3_value(ex.scales[prow * (K / 16U) + kw / 16U]);
                                const double xv = e2m1_value((c2[std::size_t{a} * K + k / 2U] >> (4U * (k & 1U))) & 15U) *
                                                  e4m3_value(s2[std::size_t{a} * K / 8U + k / 16U]);
                                sum += wv * xv;
                                mag += std::fabs(wv * xv);
                            }
                            const double scale = static_cast<double>(outer) * r2[a];
                            const double want = sum * scale, bound = 1e-4 * mag * scale + 1e-30;
                            const double err = std::fabs(static_cast<double>(got[std::size_t{a} * kOut + o]) - want);
                            if (!(err <= bound)) {
                                if (worst2 == 0.0)
                                    std::printf("  r2 K %u assignment %u output %u got %.9g want %.9g\n", K, a, o,
                                                static_cast<double>(got[std::size_t{a} * kOut + o]), want);
                                worst2 = 1.0;
                            }
                        }
                    }
                    first += t.rows;
                }
                check(worst2 == 0.0, "two-term W4A4 projection within 1e-4 of the product magnitude over [q1 | q2] x [W | W]");
                std::printf("DIGEST projection r2 %s K %u fnv1a64 %016llx\n", mse ? "mse" : "nearest", K,
                            static_cast<unsigned long long>(fnv1a64(got.data(), out_bytes)));
                {  // token image (one two-term row per token) + row index: bitwise the per-assignment two-term image
                    std::uint8_t* dtok2 = nullptr;
                    CK(cudaMalloc(&dtok2, gw::image_layout(kTokens, K, 2U).bytes));
                    const auto timage2 = gw::make_image(dtok2, kTokens, K, 2U);
                    CK(strix::cuda::core::grouped_w4a4::quantize(
                        gw::QuantizeArgs<float>{dtokens, K, nullptr, kTokens, K, timage2, nullptr, 2U}, nullptr, rule));
                    gw::Args targs2 = args2;
                    targs2.input = timage2;
                    targs2.row_index = dindex;
                    CK(cudaMemset(dout, 0xff, out_bytes));
                    CK(strix::cuda::core::grouped_w4a4::launch(targs2, nullptr));
                    CK(cudaMemcpy(again.data(), dout, out_bytes, cudaMemcpyDeviceToHost));
                    check(std::memcmp(got.data(), again.data(), out_bytes) == 0,
                          "two-term token image + row index bitwise the per-assignment two-term image");
                    CK(cudaFree(dtok2));
                }
            }
            // BF16 source rows (the down input of the two-term classes), two terms with mse@1 (nvfp4_mse_r2) and nearest@1 terms
            // (nvfp4_r2): as the rule on their FP32 widening.
            for (const bool mse : {true, false}) {
                CK(strix::cuda::core::grouped_w4a4::quantize(
                    gw::QuantizeArgs<std::uint16_t>{dbrows, K, nullptr, assignments, K, image3, nullptr, 2U}, nullptr,
                    mse ? gw::ScaleRule::mse : gw::ScaleRule::nearest));
                CK(cudaMemcpy(c2.data(), image3.codes, c2.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(s2.data(), image3.scales, s2.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(r2.data(), image3.row_scale, r2.size() * 4, cudaMemcpyDeviceToHost));
                bool okb = true;
                for (unsigned a = 0; a < assignments; ++a) {
                    const float* x = bwide.data() + std::size_t{a} * K;
                    float hr;
                    quantize_host(x, K, hc.data(), hs.data(), &hr, mse);
                    for (unsigned q = 0; q < K / 16U; ++q) {
                        float v[16], r[16];
                        std::memcpy(v, x + 16U * q, sizeof v);
                        residual_expected(v, e4m3_value(hs[q]) * hr, hc.data() + 8U * q, r);
                        std::memcpy(resid.data() + 16U * q, r, sizeof r);
                    }
                    float hr2;
                    quantize_host(resid.data(), K, h2c.data(), h2s.data(), &hr2, mse, &hr);
                    const std::uint8_t* dc = c2.data() + std::size_t{a} * K;
                    const std::uint8_t* ds = s2.data() + std::size_t{a} * K / 8U;
                    okb = okb && hr == r2[a] && same_codes(hc.data(), dc, K / 2U) &&
                          same_codes(h2c.data(), dc + K / 2U, K / 2U) && std::memcmp(hs.data(), ds, K / 16U) == 0 &&
                          std::memcmp(h2s.data(), ds + K / 16U, K / 16U) == 0;
                }
                check(okb, mse ? "quantiser r2@1 (mse@1 terms) BF16 rows: scales bitwise, codes equal modulo signed zero, one row scale"
                               : "quantiser r2@1 (nearest@1 terms) BF16 rows: scales bitwise, codes equal modulo signed zero, one row scale");
            }
            // Native admission: a base width the projection rejects (K = 64, so K x terms = 128) is refused by the quantiser.
            const auto narrow = gw::make_image(dimage3, assignments, 64U, 2U);
            check(strix::cuda::core::grouped_w4a4::quantize(
                      gw::QuantizeArgs<std::uint16_t>{dbrows, K, nullptr, assignments, 64U, narrow, nullptr, 2U}, nullptr,
                      gw::ScaleRule::mse) == cudaErrorInvalidValue && cudaGetLastError() == cudaSuccess,
                  "quantiser refuses a two-term image of base width 64 (projection needs K % 128)");
            CK(cudaFree(dimage3));
        }
        std::printf("fixture K %u: %u assignments, %zu tiles checked\n", K, assignments, tiles.size());
    }
}

__global__ void fill_bytes(std::uint8_t* p, std::size_t n, std::uint32_t seed, std::uint8_t lo, std::uint8_t span) {
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U ^ seed;
        h ^= h >> 15;
        h *= 2246822519U;
        h ^= h >> 13;
        p[i] = span ? static_cast<std::uint8_t>(lo + h % span) : static_cast<std::uint8_t>(h);
    }
}
__global__ void fill_floats(float* p, std::size_t n, std::uint32_t seed) {
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2246822519U ^ seed;
        h ^= h >> 16;
        h *= 2654435761U;
        p[i] = (static_cast<float>(h & 0xffffU) - 32768.F) / 16384.F;
    }
}
__global__ void to_bf16(const float* x, std::uint16_t* y, std::size_t n) {
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x)
        y[i] = static_cast<std::uint16_t>(__float_as_uint(x[i]) >> 16);
}

template <class F>
float median_ms(F&& f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    f();
    CK(cudaDeviceSynchronize());
    std::vector<float> t;
    for (int i = 0; i < 20; ++i) {
        CK(cudaEventRecord(a));
        f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0.F;
        CK(cudaEventElapsedTime(&ms, a, b));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2U];
}

void bench() {
    constexpr unsigned kExperts = 128U, kTilesPerExpert = 2U, kRows = 64U, kAssign = kExperts * kTilesPerExpert * kRows;
    constexpr unsigned kTokens = 2048U, kOut = 2304U;
    const struct { const char* name; unsigned K; packed::RowOrder order; } projs[] = {
        {"gate_up", 2304U, packed::RowOrder::interleaved_halves}, {"down", 1152U, packed::RowOrder::contiguous}};
    for (const auto& pj : projs) {
        const unsigned K = pj.K;
        const std::size_t wcodes = std::size_t{kOut} * K / 2U, wscales = std::size_t{kOut} * K / 16U;
        std::uint8_t *codes = nullptr, *scales = nullptr, *image_bytes = nullptr;
        CK(cudaMalloc(&codes, wcodes * kExperts));
        CK(cudaMalloc(&scales, wscales * kExperts));
        fill_bytes<<<1024, 256>>>(codes, wcodes * kExperts, 7U, 0, 0);
        fill_bytes<<<1024, 256>>>(scales, wscales * kExperts, 9U, 0x30, 0x10);
        float *tokens = nullptr, *out = nullptr;
        std::uint16_t* bf = nullptr;
        std::uint32_t* index = nullptr;
        CK(cudaMalloc(&tokens, std::size_t{kTokens} * K * 4U));
        CK(cudaMalloc(&bf, std::size_t{kAssign} * K * 2U));
        CK(cudaMalloc(&out, std::size_t{kAssign} * kOut * 4U));
        CK(cudaMalloc(&index, kAssign * 4U));
        fill_floats<<<1024, 256>>>(tokens, std::size_t{kTokens} * K, 3U);
        std::vector<std::uint32_t> hindex(kAssign);
        for (unsigned a = 0; a < kAssign; ++a) hindex[a] = (a * 2654435761U) % kTokens;
        CK(cudaMemcpy(index, hindex.data(), kAssign * 4U, cudaMemcpyHostToDevice));
        float* gathered = nullptr;
        CK(cudaMalloc(&gathered, std::size_t{kAssign} * K * 4U));
        fill_floats<<<1024, 256>>>(gathered, std::size_t{kAssign} * K, 5U);
        to_bf16<<<1024, 256>>>(gathered, bf, std::size_t{kAssign} * K);
        const auto layout = gw::image_layout(kAssign, K);
        CK(cudaMalloc(&image_bytes, layout.bytes));
        const auto image = gw::make_image(image_bytes, kAssign, K);
        std::vector<view::TileRows> tiles;
        for (unsigned t = 0; t < kExperts * kTilesPerExpert; ++t) {
            const unsigned e = t / kTilesPerExpert;
            const packed::PackedMatrix w{codes + wcodes * e, scales + wscales * e, kOut, K, 0.01F, pj.order};
            tiles.push_back({w, bf + std::size_t{t} * kRows * K, out + std::size_t{t} * kRows * kOut, K, kOut, kRows});
        }
        view::TileRows* dtiles = upload(tiles);
        view::Args bargs{dtiles, static_cast<unsigned>(tiles.size()), K, kOut, nullptr, nullptr, kRows};
        bargs.decode = view::Decode::shift;
        const gw::Args wargs{bargs, bf, image};
        const float t_bf16 = median_ms([&] { CK(strix::cuda::core::mma::microscaled::launch<packed::MatrixFormat::nvfp4>(bargs, nullptr)); });
        const float t_quant = median_ms([&] {
            CK(strix::cuda::core::grouped_w4a4::quantize(gw::QuantizeArgs<float>{tokens, K, index, kAssign, K, image, nullptr}, nullptr));
        });
        const float t_w4a4 = median_ms([&] { CK(strix::cuda::core::grouped_w4a4::launch(wargs, nullptr)); });
        const double macs = double(kAssign) * kOut * K;
        std::printf("BENCH %s K %u rows %u: bf16_shift %.3f ms (%.0f TFLOPS)  quant %.3f ms  w4a4 %.3f ms (%.0f TFLOPS)  ratio %.2fx\n",
                    pj.name, K, kAssign, t_bf16, 2.0 * macs / t_bf16 / 1e9, t_quant, t_w4a4, 2.0 * macs / t_w4a4 / 1e9,
                    t_bf16 / (t_w4a4 + t_quant));
        {  // two-term rule r2@1 (mse@1 terms): quantiser + projection over [q1 | q2] x [W | W]
            std::uint8_t* image2_bytes = nullptr;
            CK(cudaMalloc(&image2_bytes, gw::image_layout(kAssign, K, 2U).bytes));
            const auto image2 = gw::make_image(image2_bytes, kAssign, K, 2U);
            const float t_quant2 = median_ms([&] {
                CK(strix::cuda::core::grouped_w4a4::quantize(
                    gw::QuantizeArgs<float>{tokens, K, index, kAssign, K, image2, nullptr, 2U}, nullptr, gw::ScaleRule::mse));
            });
            const gw::Args rargs{bargs, bf, image2, nullptr, 2U};
            const float t_r2 = median_ms([&] { CK(strix::cuda::core::grouped_w4a4::launch(rargs, nullptr)); });
            std::printf("BENCH-R2 %s K %u rows %u: quant_r2 %.3f ms  w4a4_r2 %.3f ms  (r2 / one term %.2fx, bf16 / r2 %.2fx)\n",
                        pj.name, K, kAssign, t_quant2, t_r2, (t_r2 + t_quant2) / (t_w4a4 + t_quant), t_bf16 / (t_r2 + t_quant2));
            CK(cudaFree(image2_bytes));
        }
        CK(cudaFree(codes));
        CK(cudaFree(scales));
        CK(cudaFree(tokens));
        CK(cudaFree(bf));
        CK(cudaFree(out));
        CK(cudaFree(index));
        CK(cudaFree(gathered));
        CK(cudaFree(image_bytes));
        CK(cudaFree(dtiles));
    }
}

// Bench of an Inkling-class prefill chunk in the plan the dispatcher builds today: 2,048 tokens x top-8 = 16,384 assignments
// over 128 experts with uneven loads (log-normal weights, fixed seed), each expert cut into tiles of <= 128 rows (the tall
// plan); BF16 grouped tile (EXACT incumbent at max_tile_rows 128) vs the W4A4 tile on the same tiles. Useful MACs only.
void ragged_bench(unsigned kTokens = 2048U) {
    constexpr unsigned kExperts = 128U, kTopK = 8U, kOut = 2304U, kTileCap = 128U;
    const unsigned kAssign = kTokens * kTopK;
    const bool decode = kTokens <= 512U;
    std::mt19937 rng(20261124U);
    std::normal_distribution<double> nd(0.0, 0.6);
    std::vector<double> w(kExperts);
    double sum = 0.0;
    for (auto& x : w) sum += (x = std::exp(nd(rng)));
    std::vector<unsigned> count(kExperts);
    unsigned assigned = 0;
    for (unsigned e = 0; e < kExperts; ++e) assigned += (count[e] = static_cast<unsigned>(kAssign * w[e] / sum));
    for (unsigned e = 0; assigned < kAssign; e = (e + 1U) % kExperts, ++assigned) ++count[e];
    unsigned max_count = 0, tiles_total = 0, empty = 0;
    for (unsigned c : count) {
        max_count = std::max(max_count, c);
        tiles_total += (c + kTileCap - 1U) / kTileCap;
        empty += c == 0U;
    }
    std::printf("RAGGED plan: %u assignments, %u experts (max %u rows, %u empty), %u tiles of <= %u rows\n", kAssign, kExperts,
                max_count, empty, tiles_total, kTileCap);
    const struct { const char* name; unsigned K; packed::RowOrder order; } projs[] = {
        {"gate_up", 2304U, packed::RowOrder::interleaved_halves}, {"down", 1152U, packed::RowOrder::contiguous}};
    for (const auto& pj : projs) {
        const unsigned K = pj.K;
        const std::size_t wcodes = std::size_t{kOut} * K / 2U, wscales = std::size_t{kOut} * K / 16U;
        std::uint8_t *codes = nullptr, *scales = nullptr, *image_bytes = nullptr;
        CK(cudaMalloc(&codes, wcodes * kExperts));
        CK(cudaMalloc(&scales, wscales * kExperts));
        fill_bytes<<<1024, 256>>>(codes, wcodes * kExperts, 7U, 0, 0);
        fill_bytes<<<1024, 256>>>(scales, wscales * kExperts, 9U, 0x30, 0x10);
        float *tokens = nullptr, *out = nullptr, *gathered = nullptr;
        std::uint16_t* bf = nullptr;
        std::uint32_t* index = nullptr;
        CK(cudaMalloc(&tokens, std::size_t{kTokens} * K * 4U));
        CK(cudaMalloc(&bf, std::size_t{kAssign} * K * 2U));
        CK(cudaMalloc(&out, std::size_t{kAssign} * kOut * 4U));
        CK(cudaMalloc(&index, kAssign * 4U));
        CK(cudaMalloc(&gathered, std::size_t{kAssign} * K * 4U));
        fill_floats<<<1024, 256>>>(tokens, std::size_t{kTokens} * K, 3U);
        fill_floats<<<1024, 256>>>(gathered, std::size_t{kAssign} * K, 5U);
        to_bf16<<<1024, 256>>>(gathered, bf, std::size_t{kAssign} * K);
        std::vector<std::uint32_t> hindex(kAssign);
        for (unsigned a = 0; a < kAssign; ++a) hindex[a] = (a * 2654435761U) % kTokens;
        CK(cudaMemcpy(index, hindex.data(), kAssign * 4U, cudaMemcpyHostToDevice));
        const auto layout = gw::image_layout(kAssign, K);
        CK(cudaMalloc(&image_bytes, layout.bytes));
        const auto image = gw::make_image(image_bytes, kAssign, K);
        std::vector<view::TileRows> tiles;
        unsigned first = 0;
        for (unsigned e = 0; e < kExperts; ++e) {
            const packed::PackedMatrix wm{codes + wcodes * e, scales + wscales * e, kOut, K, 0.01F, pj.order};
            for (unsigned done = 0; done < count[e]; done += kTileCap) {
                const unsigned rows = std::min(kTileCap, count[e] - done);
                tiles.push_back({wm, bf + std::size_t{first} * K, out + std::size_t{first} * kOut, K, kOut, rows});
                first += rows;
            }
        }
        view::TileRows* dtiles = upload(tiles);
        view::Args bargs{dtiles, static_cast<unsigned>(tiles.size()), K, kOut, nullptr, nullptr, kTileCap};
        const gw::Args wargs{bargs, bf, image};
        CK(strix::cuda::core::grouped_w4a4::quantize(gw::QuantizeArgs<float>{tokens, K, index, kAssign, K, image, nullptr}, nullptr));
        const float t_bf16 = median_ms([&] { CK(strix::cuda::core::mma::microscaled::launch<packed::MatrixFormat::nvfp4>(bargs, nullptr)); });
        const float t_quant = median_ms([&] {
            CK(strix::cuda::core::grouped_w4a4::quantize(gw::QuantizeArgs<float>{tokens, K, index, kAssign, K, image, nullptr}, nullptr));
        });
        const float t_w4a4 = median_ms([&] { CK(strix::cuda::core::grouped_w4a4::launch(wargs, nullptr)); });
        const auto sweep = [&](gw::Args args, float quant_ms) {
            namespace layout = strix::cuda::core::grouped_w4a4::sm120;
            const auto histogram = view::row_histogram(count);
            for (unsigned rows : {16U, 32U, 64U, 128U}) {
                for (unsigned outputs : {64U, 128U}) {
                    for (unsigned stages : {2U, 3U, 4U}) {
                        const auto smem = layout::tile_smem_bytes(outputs, rows, stages, args.terms);
                        if (smem > layout::kMaxSharedBytes || kOut % outputs != 0U) continue;
                        args.tile = {rows, outputs, stages};
                        if (!gw::valid_tile(args.tile)) continue;
                        const auto ms = median_ms([&] { CK(strix::cuda::core::grouped_w4a4::launch(args, nullptr)); });
                        std::printf("candidate %s terms %u K %u M %u N %u stages %u shared %u panels64 %llu panels128 %llu "
                                    "pack %.3f ms GEMM %.3f ms\n", pj.name, args.terms, K, rows, outputs, stages, smem,
                                    static_cast<unsigned long long>(histogram.panels64),
                                    static_cast<unsigned long long>(histogram.panels128), quant_ms, ms);
                    }
                }
            }
        };
        if (decode) {
            const unsigned mean = (kAssign + kExperts - 1U) / kExperts;
            const unsigned panel = gw::decode_tile_rows(mean);
            std::vector<view::TileRows> panels;
            for (const auto& tile : tiles) {
                for (unsigned row = 0; row < tile.rows; row += panel) {
                    auto slice = tile;
                    slice.input += std::size_t{row} * tile.input_row;
                    slice.output += std::size_t{row} * tile.output_row;
                    slice.rows = std::min(tile.rows - row, panel);
                    panels.push_back(slice);
                }
            }
            auto selected = wargs;
            auto* descriptors = upload(panels);
            selected.tiles.tiles = descriptors;
            selected.tiles.count = static_cast<unsigned>(panels.size());
            selected.tiles.max_tile_rows = panel;
            selected.tile.rows = panel;
            selected.adaptive_decode_rows = true;
            namespace act = strix::moe_core::expert_activation;
            const bool gate = pj.order == packed::RowOrder::interleaved_halves;
            constexpr float gate_cap = 5.0F, up_cap = 7.0F;
            const act::Args separate{out, bf, kAssign, kOut / 2U, kOut, kOut / 2U, nullptr};
            if (gate) {
                selected.tiles.gate_cap = gate_cap;
                selected.tiles.up_cap = up_cap;
                selected.tiles.rebase_to = bf;
                selected.store_bf16_activation = true;
            }
            const float legacy = median_ms([&] {
                CK(strix::cuda::core::grouped_w4a4::launch(wargs, nullptr));
                if (gate) CK(act::launch(separate, gate_cap, up_cap, nullptr));
            });
            const float candidate = median_ms([&] { CK(strix::cuda::core::grouped_w4a4::launch(selected, nullptr)); });
            std::printf("RAGGED decode %s tokens=%u assignments=%u experts=%u max=%u M=%u N=%u K=%u "
                        "descriptors=%zu->%zu BF16=%.4f ms legacy=%.4f ms adaptive=%.4f ms\n",
                        pj.name, kTokens, kAssign, kExperts - empty, max_count, panel, kOut, K, tiles.size(), panels.size(),
                        static_cast<double>(t_bf16), static_cast<double>(legacy), static_cast<double>(candidate));
            CK(cudaFree(descriptors));
        }
        if (!decode) sweep(wargs, t_quant);
        std::vector<float> h(std::size_t{kAssign} * kOut);
        CK(cudaMemcpy(h.data(), out, h.size() * 4U, cudaMemcpyDeviceToHost));
        const double macs = double(kAssign) * kOut * K;
        std::printf("RAGGED %s K %u rows %u tiles %zu: bf16_tile %.3f ms (%.0f TFLOPS)  quant %.3f ms  w4a4 %.3f ms (%.0f TFLOPS)  "
                    "w4a4 digest %016llx\n",
                    pj.name, K, kAssign, tiles.size(), t_bf16, 2.0 * macs / t_bf16 / 1e9, t_quant, t_w4a4, 2.0 * macs / t_w4a4 / 1e9,
                    static_cast<unsigned long long>(fnv1a64(h.data(), h.size() * 4U)));
        if (!decode) {  // token image arm (the gate/up input of the dispatch): quantise the kTokens token rows once, the projection reads
           // image row index[first + r]; digest equal to the per-assignment image line above.
            const auto timage = gw::make_image(image_bytes, kTokens, K);  // kTokens < kAssign rows: fits the image bytes
            gw::Args targs = wargs;
            targs.input = timage;
            targs.row_index = index;
            const float t_tq = median_ms([&] {
                CK(strix::cuda::core::grouped_w4a4::quantize(gw::QuantizeArgs<float>{tokens, K, nullptr, kTokens, K, timage, nullptr},
                                                             nullptr));
            });
            const float t_tw = median_ms([&] { CK(strix::cuda::core::grouped_w4a4::launch(targs, nullptr)); });
            CK(cudaMemcpy(h.data(), out, h.size() * 4U, cudaMemcpyDeviceToHost));
            std::printf("RAGGED %s token-image K %u tokens %u: quant %.3f ms  w4a4 %.3f ms (%.0f TFLOPS)  w4a4 digest %016llx\n", pj.name,
                        K, kTokens, t_tq, t_tw, 2.0 * macs / t_tw / 1e9, static_cast<unsigned long long>(fnv1a64(h.data(), h.size() * 4U)));
        }
        if (!decode) {  // two-term arms (one K sweep): r2@1 nearest@1 terms per assignment (the down input) and per token + row index (the
           // gate/up input; digest equal to the per-assignment line), and the mse@1 terms' quantiser for comparison.
            std::uint8_t* image2_bytes = nullptr;
            CK(cudaMalloc(&image2_bytes, gw::image_layout(kAssign, K, 2U).bytes));
            const auto image2 = gw::make_image(image2_bytes, kAssign, K, 2U);
            const auto timage2 = gw::make_image(image2_bytes, kTokens, K, 2U);  // kTokens < kAssign rows: fits
            const gw::Args rargs{bargs, bf, image2, nullptr, 2U};
            gw::Args targs2 = rargs;
            targs2.input = timage2;
            targs2.row_index = index;
            const auto quant2 = [&](gw::ScaleRule rule, bool token) {
                CK(strix::cuda::core::grouped_w4a4::quantize(
                    gw::QuantizeArgs<float>{tokens, K, token ? nullptr : index, token ? kTokens : kAssign, K, token ? timage2 : image2,
                                            nullptr, 2U},
                    nullptr, rule));
            };
            const float t_qmse = median_ms([&] { quant2(gw::ScaleRule::mse, false); });
            const float t_qa = median_ms([&] { quant2(gw::ScaleRule::nearest, false); });
            const float t_ra = median_ms([&] { CK(strix::cuda::core::grouped_w4a4::launch(rargs, nullptr)); });
            CK(cudaMemcpy(h.data(), out, h.size() * 4U, cudaMemcpyDeviceToHost));
            const auto da = fnv1a64(h.data(), h.size() * 4U);
            const float t_qt = median_ms([&] { quant2(gw::ScaleRule::nearest, true); });
            const float t_rt = median_ms([&] { CK(strix::cuda::core::grouped_w4a4::launch(targs2, nullptr)); });
            sweep(targs2, t_qt);
            CK(cudaMemcpy(h.data(), out, h.size() * 4U, cudaMemcpyDeviceToHost));
            const auto dt = fnv1a64(h.data(), h.size() * 4U);
            std::printf("RAGGED-R2 %s K %u rows %u: quant_mse %.3f  quant_nearest %.3f  token %.3f ms | w4a4_r2 %.3f ms (%.2fx one term)  "
                        "token %.3f ms | digest %016llx token %016llx\n",
                        pj.name, K, kAssign, t_qmse, t_qa, t_qt, t_ra, t_ra / t_w4a4, t_rt, static_cast<unsigned long long>(da),
                        static_cast<unsigned long long>(dt));
            CK(cudaFree(image2_bytes));
        }
        CK(cudaFree(codes));
        CK(cudaFree(scales));
        CK(cudaFree(tokens));
        CK(cudaFree(bf));
        CK(cudaFree(out));
        CK(cudaFree(index));
        CK(cudaFree(gathered));
        CK(cudaFree(image_bytes));
        CK(cudaFree(dtiles));
    }
}

void mxfp8_correctness(bool time) {
    constexpr unsigned rows = 37U, outputs = 32U, width = 64U, pitch = outputs + 4U;
    constexpr auto order = packed::RowOrder::interleaved_halves;
    std::vector<std::uint8_t> codes(outputs * width), scales(outputs * (width / 32U));
    std::vector<std::uint16_t> x(rows * width);
    std::vector<float> out(rows * pitch, -10000.0F);
    for (unsigned o = 0; o < outputs; ++o) {
        const auto p = packed::physical_row(order, outputs, o);
        for (unsigned k = 0; k < width; ++k)
            codes[p * width + k] = (o + k / 4U) % 3U == 0U ? 0xb8U : 0x38U;
        for (unsigned g = 0; g < width / 32U; ++g)
            scales[p * (width / 32U) + g] = static_cast<std::uint8_t>(125U + (o + g) % 5U);
    }
    const auto input = [](unsigned r, unsigned k) {
        const float sign = (r + k) % 3U == 0U ? -1.0F : 1.0F;
        return std::ldexp(sign, static_cast<int>((r + k / 32U) % 5U) - 2);
    };
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < width; ++k) x[r * width + k] = bf16_bits(input(r, k));
    auto* dc = upload(codes);
    auto* ds = upload(scales);
    auto* dx = upload(x);
    auto* dy = upload(out);
    const packed::PackedMatrix w{dc, ds, outputs, width, 1.0F, order};
    auto* dt = upload(std::vector<view::TileRows>{{w, dx, dy, width, pitch, rows}});
    const view::Args args{dt, 1U, width, outputs, nullptr, nullptr, rows};
    CK(strix::cuda::core::grouped_w4a4::launch_mxfp8(args, nullptr));
    CK(cudaMemcpy(out.data(), dy, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool equal = true;
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned o = 0; o < outputs; ++o) {
            const auto p = packed::physical_row(order, outputs, o);
            double sum = 0.0;
            for (unsigned k = 0; k < width; ++k) {
                const float sign = codes[p * width + k] == 0xb8U ? -1.0F : 1.0F;
                sum += std::ldexp(sign, static_cast<int>(scales[p * (width / 32U) + k / 32U]) - 127) * input(r, k);
            }
            equal &= out[r * pitch + o] == static_cast<float>(sum);
        }
        for (unsigned o = outputs; o < pitch; ++o) equal &= out[r * pitch + o] == -10000.0F;
    }
    check(equal, "MXFP8 native, two K32 groups, interleaved rows and distinct scales");
    if (time) {
        const float a = median_ms([&] {
            CK(strix::cuda::core::mma::microscaled::launch<packed::MatrixFormat::mxfp8>(args, nullptr));
        });
        const float b = median_ms([&] { CK(strix::cuda::core::grouped_w4a4::launch_mxfp8(args, nullptr)); });
        std::printf("MXFP8 R%u K%u N%u BF16 %.6f ms native %.6f ms\n",
                    rows, width, outputs, static_cast<double>(a), static_cast<double>(b));
    }
    CK(cudaFree(dt));
    CK(cudaFree(dy));
    CK(cudaFree(dx));
    CK(cudaFree(ds));
    CK(cudaFree(dc));
}

struct SmokeMath {
    __host__ __device__ static float exp(float x) { return ::expf(x); }
    __host__ __device__ static float tanh(float x) { return ::tanhf(x); }
};

void mxfp8_smoke(unsigned rows) {
    namespace cuda_gw = strix::cuda::core::grouped_w4a4;
    namespace mx = strix::core::mxfp8_quant;
    namespace sf = strix::weight::scalar_float;
    constexpr unsigned hidden = 256U, inner = 128U, first = 2U;
    constexpr float cap = 4.F;
    const bool warmup = rows == 2U;
    const unsigned tokens = warmup ? 2U : 5U;

    std::vector<float> input(tokens * hidden);
    for (unsigned r = 0; r < tokens; ++r)
        for (unsigned k = 0; k < hidden; ++k)
            input[r * hidden + k] = std::ldexp(((r + k) % 2U ? -1.F : 1.F),
                                             static_cast<int>((k / 32U + r) % 5U) - 4);
    std::vector<std::uint32_t> index(first + rows);
    for (unsigned r = 0; r < index.size(); ++r) index[r] = (warmup ? r : 2U * r + 1U) % tokens;

    // One nonzero in each of the four scale positions of each K128 panel.
    // Held weights have unequal UE8M0 rows and distinct logical gate/up rows.
    const auto weight_order = packed::RowOrder::interleaved_halves;
    std::vector<std::uint8_t> gate_codes(hidden * hidden, 0U), gate_scales(hidden * hidden / 32U);
    for (unsigned o = 0; o < hidden; ++o) {
        const auto w = packed::physical_row(weight_order, hidden, o);
        for (unsigned b = 0; b < hidden / 32U; ++b) {
            const unsigned k = b * 32U + (o * 5U + b * 3U) % 32U;
            gate_codes[w * hidden + k] = ((o + b) % 3U == 0U) ? 0xB0U : 0x28U;
            gate_scales[w * (hidden / 32U) + b] = static_cast<std::uint8_t>(123U + (o + b) % 5U);
        }
    }

    std::vector<std::uint8_t> down_codes(hidden * inner, 0U), down_scales(hidden * inner / 32U, 127U);
    for (unsigned o = 0; o < hidden; ++o) down_codes[o * inner + o % inner] = 0x38U;
    auto* d_input = upload(input);
    auto* d_index = upload(index);
    auto* d_gate_codes = upload(gate_codes);
    auto* d_gate_scales = upload(gate_scales);
    auto* d_down_codes = upload(down_codes);
    auto* d_down_scales = upload(down_scales);
    std::uint16_t* bf16{};
    float* results{};
    std::uint8_t* images{};
    CK(cudaMalloc(&bf16, (first + rows) * hidden * sizeof(std::uint16_t)));
    CK(cudaMalloc(&results, (first + rows) * hidden * sizeof(float)));
    CK(cudaMemset(results, 0xff, (first + rows) * hidden * sizeof(float)));
    const auto bytes = gw::mxfp8_image_bytes(tokens, first + rows, hidden, inner);
    const auto inputs_bytes = gw::mxfp8_layout(tokens, hidden).bytes;
    CK(cudaMalloc(&images, bytes));
    CK(cudaMemset(images, 0xa5, bytes));
    const auto token_image = gw::make_mxfp8_image(images, tokens, hidden);
    const auto down_image = gw::make_mxfp8_image(images + inputs_bytes, first + rows, inner);
    const packed::PackedMatrix gate{d_gate_codes, d_gate_scales, hidden, hidden, 1.F, weight_order};
    const packed::PackedMatrix down{d_down_codes, d_down_scales, hidden, inner, 1.F, packed::RowOrder::contiguous};
    const std::vector<view::TileRows> tiles{
        {gate, bf16 + first * hidden, results + first * hidden, hidden, hidden, rows},
        {down, bf16 + first * inner, results + first * hidden, inner, hidden, rows}};
    auto* d_tiles = upload(tiles);
    view::Args gate_args{d_tiles, 1U, hidden, hidden, nullptr, nullptr, rows};
    gate_args.gate_cap = gate_args.up_cap = cap;
    const view::Args down_args{d_tiles + 1U, 1U, inner, hidden, nullptr, nullptr, rows};
    const gw::Args fused{gate_args, bf16, token_image, d_index, 1U, {}, down_image, warmup};
    const gw::Args project_down{down_args, bf16, down_image, nullptr, 1U, {}, {}, warmup};
    const auto visit = [&] {
        CK(cuda_gw::quantize_mxfp8({d_input, hidden, nullptr, tokens, hidden, token_image}, nullptr));
        CK(cuda_gw::launch_mxfp8_image(fused, nullptr));
        CK(cuda_gw::launch_mxfp8_image(project_down, nullptr));
    };
    visit();

    std::vector<std::uint8_t> image_bytes(bytes);
    CK(cudaMemcpy(image_bytes.data(), images, bytes, cudaMemcpyDeviceToHost));
    std::vector<float> result((first + rows) * hidden);
    CK(cudaMemcpy(result.data(), results, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<std::uint8_t> alternate_image(bytes);
    std::vector<float> alternate_result(result.size());
    for (unsigned block_rows : {0U, 16U, 32U, 64U, 128U}) {
        auto alternate_fused = fused;
        auto alternate_down = project_down;
        alternate_fused.adaptive_decode_rows = alternate_down.adaptive_decode_rows = true;
        if (block_rows != 0U) {
            alternate_fused.tile.rows = alternate_down.tile.rows = block_rows;
            alternate_fused.tiles.max_tile_rows = alternate_down.tiles.max_tile_rows = std::max(rows, block_rows);
        }
        CK(cudaMemset(images, 0xa5, bytes));
        CK(cudaMemset(results + first * hidden, 0xff, rows * hidden * sizeof(float)));
        CK(cuda_gw::quantize_mxfp8({d_input, hidden, nullptr, tokens, hidden, token_image}, nullptr));
        CK(cuda_gw::launch_mxfp8_image(alternate_fused, nullptr));
        CK(cuda_gw::launch_mxfp8_image(alternate_down, nullptr));
        CK(cudaMemcpy(alternate_image.data(), images, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(alternate_result.data(), results, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(alternate_image == image_bytes, "MXFP8 tile schedule preserves activation image bytes");
        check(std::memcmp(result.data(), alternate_result.data(), result.size() * sizeof(float)) == 0,
              "MXFP8 tile schedule preserves projection bits and prefix sentinel");
    }
    const auto host_token = gw::make_mxfp8_image(image_bytes.data(), tokens, hidden);
    const auto host_down = gw::make_mxfp8_image(image_bytes.data() + inputs_bytes, first + rows, inner);
    for (unsigned r = 0; r < tokens; ++r)
        for (unsigned k = 0; k < hidden; ++k) {
            const float x = input[r * hidden + k];
            const auto scale = mx::block_scale(std::fabs(x));
            check(host_token.scales[r * host_token.scale_row + k / 32U] == scale &&
                      host_token.codes[r * host_token.code_row + k] == mx::encode(x, scale),
                  "MXFP8 token bytes match CPU");
        }
    const strix::moe::SoftcappedSwiglu<SmokeMath> swiglu{cap, cap};
    for (unsigned r = first; r < first + rows; ++r) {
        const auto dot = [&](unsigned o) {
            const auto w = packed::physical_row(weight_order, hidden, o);
            float sum = 0.F;
            for (unsigned b = 0; b < hidden / 32U; ++b) {
                const unsigned k = b * 32U + (o * 5U + b * 3U) % 32U;
                const float v = sf::e4m3(gate_codes[w * hidden + k]) * sf::e8m0(gate_scales[w * (hidden / 32U) + b]);
                sum += input[index[r] * hidden + k] * v;
            }
            return sf::bf16_round(sum);
        };
        std::array<float, inner> expected{};
        for (unsigned c = 0; c < inner; ++c) expected[c] = sf::bf16_round(swiglu(dot(c), dot(inner + c)));
        for (unsigned b = 0; b < inner / 32U; ++b) {
            float amax = 0.F;
            for (unsigned c = 0; c < 32U; ++c) amax = std::max(amax, std::fabs(expected[32U * b + c]));
            const auto scale = mx::block_scale(amax);
            check(host_down.scales[r * host_down.scale_row + b] == scale, "fused down image scale agrees with CPU");
            for (unsigned c = 0; c < 32U; ++c) {
                const unsigned col = 32U * b + c;
                const auto code = mx::encode(expected[col], scale);
                check(host_down.codes[r * host_down.code_row + col] == code, "fused down image code agrees with CPU");
                const float value = sf::e4m3(code) * sf::e8m0(scale);
                check(result[r * hidden + col] == value && result[r * hidden + inner + col] == value,
                      "MXFP8 down output agrees with dequantized CPU dot");
            }
        }
    }
    check(host_down.codes[0] == 0xa5U && host_down.scales[first * host_down.scale_row - 1U] == 0xa5U,
          "MXFP8 epilogue keeps prefix rows intact");
    if (failures == 0) {
        std::printf("SMOKE MXFP8 PASS rows=%u token bytes, fused gate/up bytes, down projection\n", rows);
        if (rows == 17U)
            std::printf("SMOKE MXFP8 no-model visit %.4f ms\n", static_cast<double>(median_ms(visit)));
    }
    for (void* p : {static_cast<void*>(d_input), static_cast<void*>(d_index), static_cast<void*>(d_gate_codes),
                    static_cast<void*>(d_gate_scales), static_cast<void*>(d_down_codes), static_cast<void*>(d_down_scales),
                    static_cast<void*>(d_tiles), static_cast<void*>(bf16), static_cast<void*>(results), static_cast<void*>(images)})
        CK(cudaFree(p));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--mxfp8-r2") == 0) {
        mxfp8_smoke(2U);
        return failures == 0 ? 0 : 1;
    }
    if (argc > 1 && std::strcmp(argv[1], "--mxfp8") == 0) {
        mxfp8_smoke(1U);
        mxfp8_smoke(17U);
        mxfp8_smoke(73U);
        return failures == 0 ? 0 : 1;
    }
    if (argc > 1 && std::strcmp(argv[1], "--decode-bench") == 0) {
        for (const unsigned rows : {1U, 8U, 32U, 64U, 256U, 512U}) ragged_bench(rows);
        return failures == 0 ? 0 : 1;
    }
    std::mt19937 rng(20261122U);
    const bool time = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    correctness(rng);
    mxfp8_correctness(time);
    if (failures != 0) {
        std::printf("grouped_w4a4_cuda: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("grouped_w4a4_cuda: PASS (quantiser bitwise FP32+BF16, projection ragged tiles K 2304/1152, deterministic)\n");
    if (time) {
        bench();
        ragged_bench();
    }
    return 0;
}
