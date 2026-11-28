// Shared FAST split-K decode attention (src/attn_core/split_decode.hpp) and the BF16-master Int8G16 shadow writer
// (src/attn_core/cache_shadow.hpp mirror_i8g16_bf16):
//   1. the device shadow of BF16 rows == cache_shadow::mirror_i8g16_ref over the widened rows, byte for byte, failure
//      word included (planted outlier, all-zero and non-finite groups);
//   2. each read form (bf16, kv8) == an FP64 causal GQA attention over the values it reads (BF16 values / dequantized
//      shadow), gate included, within FP32 rounding;
//   3. row r of an R-row window == the one-row window at pos0 + r, bit for bit (bits never depend on the row count);
//   4. two launches give the same bits.
// Shapes: Dim 256, group 6, 4 kv heads (the 27B dense geometry), tile 256; contexts crossing tile edges.
#include <hip/hip_runtime.h>

#include "attn_core/cache_shadow.hpp"
#include "attn_core/split_decode.hpp"
#include "strix/attn/cache_shadow.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        const hipError_t e_ = (x);                                                                  \
        if (e_ != hipSuccess) {                                                                     \
            std::printf("HIP %s at %d\n", hipGetErrorString(e_), __LINE__);                         \
            return 1;                                                                               \
        }                                                                                           \
    } while (0)

namespace {
namespace sd = strix::attn_core::split_decode;
namespace cs = strix::attn::cache_shadow;
constexpr unsigned Dim = 256, Group = 6, KvHeads = 4, Heads = Group * KvHeads, Tile = 256, Width = KvHeads * Dim;

std::uint16_t bf16_bits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return std::uint16_t((u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U);
}
float widen(std::uint16_t h) {
    const std::uint32_t u = std::uint32_t(h) << 16U;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// FP64 attention of one (row, head) over values vk / vv [positions][Width], keys [0, last].
void reference(const std::vector<float>& vk, const std::vector<float>& vv, const float* q, const float* gate, unsigned head,
               unsigned last, float scale, double* out) {
    const unsigned kvh = head / Group;
    std::vector<double> s(last + 1U);
    double m = -INFINITY;
    for (unsigned p = 0; p <= last; ++p) {
        double acc = 0.0;
        for (unsigned d = 0; d < Dim; ++d)
            acc += double(q[d]) * double(vk[std::size_t(p) * Width + kvh * Dim + d]);
        s[p] = acc * double(scale);
        m = std::fmax(m, s[p]);
    }
    double l = 0.0;
    for (unsigned p = 0; p <= last; ++p) {
        s[p] = std::exp(s[p] - m);
        l += s[p];
    }
    for (unsigned d = 0; d < Dim; ++d) {
        double o = 0.0;
        for (unsigned p = 0; p <= last; ++p)
            o += s[p] * double(vv[std::size_t(p) * Width + kvh * Dim + d]);
        o /= l;
        if (gate != nullptr)
            o *= 1.0 / (1.0 + std::exp(-double(gate[d])));
        out[d] = o;
    }
}

struct Device {
    std::uint16_t *k = nullptr, *v = nullptr, *sk = nullptr, *sv = nullptr;
    std::int8_t *ck = nullptr, *cv = nullptr;
    float *q = nullptr, *gate = nullptr, *partials = nullptr, *ctx = nullptr;
    unsigned* failure = nullptr;
};

int run(unsigned positions, unsigned rows, std::mt19937& rng, int& failures) {
    std::normal_distribution<float> n01(0.0F, 1.0F);
    std::vector<std::uint16_t> hk(std::size_t(positions) * Width), hv(hk.size());
    for (std::size_t i = 0; i < hk.size(); ++i) {
        hk[i] = bf16_bits(n01(rng) * 2.0F);
        hv[i] = bf16_bits(n01(rng));
    }
    // Planted groups: an outlier, an all-zero group (scale 0, codes 0).
    hk[std::size_t(positions / 3U) * Width + 17U] = bf16_bits(300.0F);
    for (unsigned j = 0; j < 16U; ++j)
        hv[std::size_t(positions / 2U) * Width + 32U + j] = 0;
    std::vector<float> fk(hk.size()), fv(hv.size());
    for (std::size_t i = 0; i < hk.size(); ++i) {
        fk[i] = widen(hk[i]);
        fv[i] = widen(hv[i]);
    }
    // Host shadow (shared reference) and its dequantized values.
    const unsigned groups = Width / cs::group;
    std::vector<std::int8_t> rck(hk.size()), rcv(hk.size());
    std::vector<std::uint16_t> rsk(std::size_t(positions) * groups), rsv(rsk.size());
    const unsigned ref_failure =
        cs::mirror_i8g16_ref(fk.data(), fv.data(), nullptr, 0, positions, Width, rck.data(), rcv.data(), rsk.data(), rsv.data());
    std::vector<float> dk(hk.size()), dv(hk.size());
    for (std::size_t i = 0; i < hk.size(); ++i) {
        const std::size_t p = i / Width, g = (i % Width) / cs::group;
        dk[i] = cs::Int8G16::decode(rck[i], cs::Int8G16::scale_value(rsk[p * groups + g]));
        dv[i] = cs::Int8G16::decode(rcv[i], cs::Int8G16::scale_value(rsv[p * groups + g]));
    }
    std::vector<float> hq(std::size_t(rows) * Heads * Dim), hg(std::size_t(rows) * Heads * Dim);
    for (auto& x : hq)
        x = n01(rng);
    for (auto& x : hg)
        x = n01(rng);
    const unsigned pos0 = positions - rows;
    const float scale = 1.0F / std::sqrt(float(Dim));

    Device d;
    const std::size_t scratch = sd::scratch_floats<Dim, Group, Tile>(rows, KvHeads, positions);
    CHECK(hipMalloc(&d.k, hk.size() * 2U));
    CHECK(hipMalloc(&d.v, hk.size() * 2U));
    CHECK(hipMalloc(&d.ck, hk.size()));
    CHECK(hipMalloc(&d.cv, hk.size()));
    CHECK(hipMalloc(&d.sk, rsk.size() * 2U));
    CHECK(hipMalloc(&d.sv, rsk.size() * 2U));
    CHECK(hipMalloc(&d.q, hq.size() * 4U));
    CHECK(hipMalloc(&d.gate, hg.size() * 4U));
    CHECK(hipMalloc(&d.partials, scratch * 4U));
    CHECK(hipMalloc(&d.ctx, hq.size() * 4U));
    CHECK(hipMalloc(&d.failure, 4U));
    CHECK(hipMemcpy(d.k, hk.data(), hk.size() * 2U, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.v, hv.data(), hv.size() * 2U, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.q, hq.data(), hq.size() * 4U, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.gate, hg.data(), hg.size() * 4U, hipMemcpyHostToDevice));
    CHECK(hipMemset(d.failure, 0, 4U));
    // 1. Writer: two calls ([0, pos0), then the window rows) as the engine mirrors prefill then decode.
    strix::attn_core::cache_shadow::mirror_i8g16_bf16(d.k, d.v, 0, pos0, Width, d.ck, d.cv, d.sk, d.sv, d.failure, nullptr);
    strix::attn_core::cache_shadow::mirror_i8g16_bf16(d.k, d.v, pos0, rows, Width, d.ck, d.cv, d.sk, d.sv, d.failure, nullptr);
    CHECK(hipDeviceSynchronize());
    std::vector<std::int8_t> gck(hk.size()), gcv(hk.size());
    std::vector<std::uint16_t> gsk(rsk.size()), gsv(rsk.size());
    unsigned dev_failure = 0;
    CHECK(hipMemcpy(gck.data(), d.ck, gck.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gcv.data(), d.cv, gcv.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gsk.data(), d.sk, gsk.size() * 2U, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gsv.data(), d.sv, gsv.size() * 2U, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(&dev_failure, d.failure, 4U, hipMemcpyDeviceToHost));
    const bool bytes = gck == rck && gcv == rcv && gsk == rsk && gsv == rsv && dev_failure == ref_failure;
    std::printf("L=%u rows=%u writer bytes %s (failure %u / %u)\n", positions, rows, bytes ? "EQUAL" : "DIFFER", dev_failure,
                ref_failure);
    failures += bytes ? 0 : 1;

    sd::Kv kv;
    kv.k = d.k;
    kv.v = d.v;
    kv.shadow.k = d.ck;
    kv.shadow.v = d.cv;
    kv.shadow.k_scale = d.sk;
    kv.shadow.v_scale = d.sv;
    kv.shadow.mirrored = positions;
    kv.shadow.width = Width;
    kv.shadow.format = std::uint32_t(cs::Form::kv8);
    for (const sd::Read read : {sd::Read::bf16, sd::Read::kv8}) {
        const char* name = read == sd::Read::kv8 ? "kv8" : "bf16";
        sd::Args a{rows, Heads, KvHeads, pos0, scale, d.gate, Dim};
        sd::attend<Dim, Group, Tile>(a, d.q, kv, read, d.partials, d.ctx, nullptr);
        CHECK(hipDeviceSynchronize());
        std::vector<float> out(hq.size()), again(hq.size());
        CHECK(hipMemcpy(out.data(), d.ctx, out.size() * 4U, hipMemcpyDeviceToHost));
        sd::attend<Dim, Group, Tile>(a, d.q, kv, read, d.partials, d.ctx, nullptr);
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(again.data(), d.ctx, again.size() * 4U, hipMemcpyDeviceToHost));
        const bool repeat = std::memcmp(out.data(), again.data(), out.size() * 4U) == 0;
        // 2. vs FP64 over the values this form reads.
        const auto& vk = read == sd::Read::kv8 ? dk : fk;
        const auto& vv = read == sd::Read::kv8 ? dv : fv;
        double worst = 0.0;
        std::vector<double> ref(Dim);
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned h = 0; h < Heads; ++h) {
                const std::size_t at = (std::size_t(r) * Heads + h) * Dim;
                reference(vk, vv, hq.data() + at, hg.data() + at, h, pos0 + r, scale, ref.data());
                for (unsigned e = 0; e < Dim; ++e)
                    worst = std::fmax(worst, std::fabs(double(out[at + e]) - ref[e]) / (std::fabs(ref[e]) + 1e-3));
            }
        // 3. row r == the one-row window at pos0 + r.
        bool rows_equal = true;
        for (unsigned r = 0; r < rows && rows > 1U; ++r) {
            sd::Args one{1U, Heads, KvHeads, pos0 + r, scale, d.gate + std::size_t(r) * Heads * Dim, Dim};
            sd::attend<Dim, Group, Tile>(one, d.q + std::size_t(r) * Heads * Dim, kv, read, d.partials, d.ctx, nullptr);
            CHECK(hipDeviceSynchronize());
            std::vector<float> single(std::size_t(Heads) * Dim);
            CHECK(hipMemcpy(single.data(), d.ctx, single.size() * 4U, hipMemcpyDeviceToHost));
            rows_equal &= std::memcmp(single.data(), out.data() + std::size_t(r) * Heads * Dim, single.size() * 4U) == 0;
        }
        const bool ok = repeat && rows_equal && worst < 2e-4;
        std::printf("L=%u rows=%u %s: max rel err %.3g vs FP64, repeat %s, rows==one-row %s -> %s\n", positions, rows, name,
                    worst, repeat ? "EQUAL" : "DIFFER", rows_equal ? "EQUAL" : "DIFFER", ok ? "PASS" : "FAIL");
        failures += ok ? 0 : 1;
    }
    for (void* p : {static_cast<void*>(d.k), static_cast<void*>(d.v), static_cast<void*>(d.ck), static_cast<void*>(d.cv),
                    static_cast<void*>(d.sk), static_cast<void*>(d.sv), static_cast<void*>(d.q), static_cast<void*>(d.gate),
                    static_cast<void*>(d.partials), static_cast<void*>(d.ctx), static_cast<void*>(d.failure)})
        CHECK(hipFree(p));
    return 0;
}

// Non-finite source: the writer raises flag_nonfinite like the shared reference.
int nonfinite(int& failures) {
    std::vector<std::uint16_t> hk(Width * 2U, bf16_bits(0.5F)), hv(hk.size(), bf16_bits(-0.25F));
    hk[5] = 0x7fc0U;  // NaN
    std::vector<float> fk(hk.size()), fv(hk.size());
    for (std::size_t i = 0; i < hk.size(); ++i) {
        fk[i] = widen(hk[i]);
        fv[i] = widen(hv[i]);
    }
    const unsigned groups = Width / cs::group;
    std::vector<std::int8_t> rck(hk.size()), rcv(hk.size()), gck(hk.size()), gcv(hk.size());
    std::vector<std::uint16_t> rsk(2U * groups), rsv(rsk.size()), gsk(rsk.size()), gsv(rsk.size());
    const unsigned ref = cs::mirror_i8g16_ref(fk.data(), fv.data(), nullptr, 0, 2U, Width, rck.data(), rcv.data(), rsk.data(), rsv.data());
    std::uint16_t *k, *v, *sk, *sv;
    std::int8_t *ck, *cv;
    unsigned* f;
    CHECK(hipMalloc(&k, hk.size() * 2U));
    CHECK(hipMalloc(&v, hk.size() * 2U));
    CHECK(hipMalloc(&ck, hk.size()));
    CHECK(hipMalloc(&cv, hk.size()));
    CHECK(hipMalloc(&sk, rsk.size() * 2U));
    CHECK(hipMalloc(&sv, rsk.size() * 2U));
    CHECK(hipMalloc(&f, 4U));
    CHECK(hipMemset(f, 0, 4U));
    CHECK(hipMemcpy(k, hk.data(), hk.size() * 2U, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(v, hv.data(), hv.size() * 2U, hipMemcpyHostToDevice));
    strix::attn_core::cache_shadow::mirror_i8g16_bf16(k, v, 0, 2U, Width, ck, cv, sk, sv, f, nullptr);
    CHECK(hipDeviceSynchronize());
    unsigned dev = 0;
    CHECK(hipMemcpy(gck.data(), ck, gck.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gcv.data(), cv, gcv.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gsk.data(), sk, gsk.size() * 2U, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gsv.data(), sv, gsv.size() * 2U, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(&dev, f, 4U, hipMemcpyDeviceToHost));
    const bool ok = dev == ref && (ref & cs::flag_nonfinite) != 0U && gck == rck && gcv == rcv && gsk == rsk && gsv == rsv;
    std::printf("non-finite row: failure %u / %u, bytes %s -> %s\n", dev, ref, gck == rck ? "EQUAL" : "DIFFER", ok ? "PASS" : "FAIL");
    failures += ok ? 0 : 1;
    for (void* p : {static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(ck), static_cast<void*>(cv),
                    static_cast<void*>(sk), static_cast<void*>(sv), static_cast<void*>(f)})
        CHECK(hipFree(p));
    return 0;
}
}  // namespace

int main() {
    std::mt19937 rng(20261128U);
    int failures = 0;
    // Contexts on both sides of a tile edge, a single partial tile, and a multi-row window crossing an edge.
    const unsigned cases[][2] = {{1U, 1U}, {200U, 1U}, {256U, 1U}, {257U, 1U}, {1000U, 4U}, {4100U, 8U}, {9000U, 1U}};
    for (const auto& c : cases)
        if (run(c[0], c[1], rng, failures) != 0)
            return 1;
    if (nonfinite(failures) != 0)
        return 1;
    std::printf("%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
