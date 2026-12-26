// Shared FAST split-K decode attention (src/attn_core/split_decode.hpp) and the BF16-master Int8G16 shadow writer
// (src/attn_core/cache_shadow.hpp mirror_i8g16_bf16):
//   1. the device shadow of BF16 rows == cache_shadow::mirror_i8g16_ref over the widened rows, byte for byte, failure
//      word included (planted outlier, all-zero and non-finite groups);
//   2. each read form (bf16, kv8) == an FP64 causal GQA attention over the values it reads (BF16 values / dequantized
//      shadow), gate included, within FP32 rounding;
//   3. row r of an R-row window == the one-row window at pos0 + r, bit for bit (bits never depend on the row count);
//   4. two launches give the same bits.
//   5. the 4-bit shadows (Int4G16, Fp4G16 = NVFP4 row values; mirror_q4_bf16): device bytes == mirror_q4_bf16_ref, and the
//      i4 / fp4 reads (plain and with the BF16 sink / recent tiles) pass 2-4 over their decoded values.
// Shapes: Dim 256, group 6, 4 kv heads (the 27B dense geometry), tile 256; contexts crossing tile edges.
#include <hip/hip_runtime.h>

#include "attn_core/cache_shadow.hpp"
#include "attn_core/split_decode.hpp"
#include "strix/attn/cache_shadow.hpp"

#include <algorithm>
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

// Compare the new C1 schedule and a physically reordered page pool against the
// original value schedule on the same KV bytes. The final page is only partial.
int check_paged_c1(Device& d, unsigned positions, float scale, const std::vector<std::uint16_t>& hk,
                   const std::vector<std::uint16_t>& hv, const std::vector<std::int8_t>& ck,
                   const std::vector<std::int8_t>& cv, const std::vector<std::uint16_t>& sk,
                   const std::vector<std::uint16_t>& sv, int& failures) {
    namespace dk = strix::attn::decode_kv;
    constexpr unsigned shift = 6U, page_rows = 1U << shift;
    const unsigned full_pages = positions / page_rows;
    std::vector<std::uint32_t> page_ids((positions + page_rows - 1U) / page_rows);
    for (unsigned p = 0; p < page_ids.size(); ++p)
        page_ids[p] = p < full_pages ? full_pages - 1U - p : p;
    const dk::PageMap host_map{page_ids.data(), shift};
    std::uint32_t* device_ids = nullptr;
    CHECK(hipMalloc(&device_ids, page_ids.size() * sizeof(std::uint32_t)));
    CHECK(hipMemcpy(device_ids, page_ids.data(), page_ids.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice));
    sd::Kv kv{d.k, d.v, {d.ck, d.cv, d.sk, d.sv, positions, Width, std::uint32_t(cs::Form::kv8)}};
    sd::Args a{1U, Heads, KvHeads, positions - 1U, scale, d.gate, Dim};
    a.bf16_head = Tile - 5U;
    a.bf16_tail = Tile + 9U;
    const unsigned tiles = sd::tiles<Tile>(a);
    const auto read = [&]<bool Custom, unsigned Batch>() {
        sd::split_kernel<Dim, Group, Tile, sd::Read::kv8, Custom, Batch>
            <<<dim3(KvHeads, tiles), sd::threads>>>(a, d.q, kv, d.partials);
        sd::merge_kernel<Dim, Group, Tile><<<dim3(Heads, Dim / 32U), sd::threads>>>(a, tiles, d.partials, d.ctx);
        return hipGetLastError();
    };
    const auto upload = [&]<class T>(T* dest, const std::vector<T>& src, bool paged) {
        if (!paged)
            return hipMemcpy(dest, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice);
        const std::size_t width = src.size() / positions;
        std::vector<T> order(src.size());
        for (unsigned p = 0; p < positions; ++p)
            std::memcpy(order.data() + host_map.row(p) * width, src.data() + std::size_t(p) * width, width * sizeof(T));
        return hipMemcpy(dest, order.data(), order.size() * sizeof(T), hipMemcpyHostToDevice);
    };
    std::vector<float> ref(Heads * Dim), out(ref.size());
    const auto out_bytes = out.size() * sizeof(float);
    auto half_k = hk, half_v = hv;
    for (std::size_t i = 0; i < hk.size(); ++i) {
        half_k[i] = cs::F16::encode(widen(hk[i]) + 0.00048828125F);
        half_v[i] = cs::F16::encode(widen(hv[i]) - 0.00048828125F);
    }
    for (const auto format : {dk::Word16::bf16, dk::Word16::fp16}) {
        const auto& keys = format == dk::Word16::bf16 ? hk : half_k;
        const auto& values = format == dk::Word16::bf16 ? hv : half_v;
        kv.edge_format = format;
        for (const bool paged : {false, true}) {
            CHECK(upload(d.k, keys, paged));
            CHECK(upload(d.v, values, paged));
            CHECK(upload(d.ck, ck, paged));
            CHECK(upload(d.cv, cv, paged));
            CHECK(upload(d.sk, sk, paged));
            CHECK(upload(d.sv, sv, paged));
            kv.pages = paged ? dk::PageMap{device_ids, shift} : dk::PageMap{};
            const bool custom = paged || format == dk::Word16::fp16;
            CHECK((custom ? read.template operator()<true, 2U>() : read.template operator()<false, 2U>()));
            CHECK(hipMemcpy(out.data(), d.ctx, out_bytes, hipMemcpyDeviceToHost));
            if (!paged)
                ref = out;
            const bool mapping_equal = std::memcmp(ref.data(), out.data(), out_bytes) == 0;
            CHECK((custom ? read.template operator()<true, 4U>() : read.template operator()<false, 4U>()));
            CHECK(hipMemcpy(out.data(), d.ctx, out_bytes, hipMemcpyDeviceToHost));
            const bool schedule_equal = std::memcmp(ref.data(), out.data(), out_bytes) == 0;
            failures += mapping_equal && schedule_equal ? 0 : 1;
            std::printf("C1 kv8 %s edges, page map %u: %s\n", format == dk::Word16::bf16 ? "bf16" : "fp16",
                        unsigned(paged), mapping_equal && schedule_equal ? "EQUAL" : "DIFFER");
        }
    }
    CHECK(hipFree(device_ids));
    return 0;
}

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
    // Reuse the random buffers before shadow creation. The failure word
    // temporarily holds the device position, as it would during graph replay.
    constexpr unsigned online_heads = 32U, online_dim = 128U;
    static_assert(online_heads * online_dim <= Heads * Dim && 2U * online_dim <= Width);
    float* scores = nullptr;
    CHECK(hipMalloc(&scores, std::size_t(online_heads) * positions * sizeof(float)));
    std::vector<float> direct(online_heads * online_dim), tiled(direct.size());
    const auto online_bytes = direct.size() * sizeof(float);
    for (unsigned last : {positions - 1U, pos0, 0U}) {
        CHECK(hipMemcpy(d.failure, &last, sizeof(last), hipMemcpyHostToDevice));
        CHECK(sd::launch_online_bf16(d.q, d.k, d.v, d.failure, online_heads, 2U, online_dim,
                                     d.ctx, positions, nullptr, nullptr));
        CHECK(hipMemcpy(direct.data(), d.ctx, online_bytes, hipMemcpyDeviceToHost));
        CHECK(hipMemset(d.ctx, 0xff, online_bytes));
        CHECK(sd::launch_online_bf16(d.q, d.k, d.v, d.failure, online_heads, 2U, online_dim,
                                     d.ctx, positions, scores, nullptr));
        CHECK(hipMemcpy(tiled.data(), d.ctx, online_bytes, hipMemcpyDeviceToHost));
        if (std::memcmp(direct.data(), tiled.data(), online_bytes) != 0) {
            std::printf("online BF16 mismatch at position %u, capacity %u\n", last, positions);
            ++failures;
        }
    }
    CHECK(hipFree(scores));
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
    // Modes: bf16, kv8, kv8 with the BF16 sink / recent tile policy (head = tail = Tile).
    for (unsigned mode = 0; mode < 3U; ++mode) {
        const sd::Read read = mode == 0U ? sd::Read::bf16 : sd::Read::kv8;
        const unsigned head = mode == 2U ? Tile : 0U, tail = mode == 2U ? Tile : 0U;
        const char* name = mode == 0U ? "bf16" : mode == 1U ? "kv8" : "kv8 bf16 head/tail";
        sd::Args a{rows, Heads, KvHeads, pos0, scale, d.gate, Dim};
        a.bf16_head = head;
        a.bf16_tail = tail;
        sd::attend<Dim, Group, Tile>(a, d.q, kv, read, d.partials, d.ctx, nullptr);
        CHECK(hipDeviceSynchronize());
        std::vector<float> out(hq.size()), again(hq.size());
        CHECK(hipMemcpy(out.data(), d.ctx, out.size() * 4U, hipMemcpyDeviceToHost));
        sd::attend<Dim, Group, Tile>(a, d.q, kv, read, d.partials, d.ctx, nullptr);
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(again.data(), d.ctx, again.size() * 4U, hipMemcpyDeviceToHost));
        const bool repeat = std::memcmp(out.data(), again.data(), out.size() * 4U) == 0;
        // 2. vs FP64 over the values this form reads.
        double worst = 0.0;
        std::vector<double> ref(Dim);
        std::vector<float> vk, vv;
        for (unsigned r = 0; r < rows; ++r) {
            // Values this row reads: a tile holding a key < head or one of the row's last `tail` keys is BF16.
            const std::uint64_t last = pos0 + r;
            vk = read == sd::Read::kv8 ? dk : fk;
            vv = read == sd::Read::kv8 ? dv : fv;
            for (std::uint64_t begin = 0; mode == 2U && begin <= last; begin += Tile) {
                const std::uint64_t end = std::min<std::uint64_t>(begin + Tile, last + 1U);
                if (begin < head || end + tail > last + 1U)
                    for (std::size_t i = begin * Width; i < end * Width; ++i) {
                        vk[i] = fk[i];
                        vv[i] = fv[i];
                    }
            }
            for (unsigned h = 0; h < Heads; ++h) {
                const std::size_t at = (std::size_t(r) * Heads + h) * Dim;
                reference(vk, vv, hq.data() + at, hg.data() + at, h, pos0 + r, scale, ref.data());
                for (unsigned e = 0; e < Dim; ++e)
                    worst = std::fmax(worst, std::fabs(double(out[at + e]) - ref[e]) / (std::fabs(ref[e]) + 1e-3));
            }
        }
        // 3. row r == the one-row window at pos0 + r.
        bool rows_equal = true;
        for (unsigned r = 0; r < rows && rows > 1U; ++r) {
            sd::Args one{1U, Heads, KvHeads, pos0 + r, scale, d.gate + std::size_t(r) * Heads * Dim, Dim};
            one.bf16_head = head;
            one.bf16_tail = tail;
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
    if (positions == 9000U && rows == 1U &&
        check_paged_c1(d, positions, scale, hk, hv, gck, gcv, gsk, gsv, failures) != 0)
        return 1;
    for (void* p : {static_cast<void*>(d.k), static_cast<void*>(d.v), static_cast<void*>(d.ck), static_cast<void*>(d.cv),
                    static_cast<void*>(d.sk), static_cast<void*>(d.sv), static_cast<void*>(d.q), static_cast<void*>(d.gate),
                    static_cast<void*>(d.partials), static_cast<void*>(d.ctx), static_cast<void*>(d.failure)})
        CHECK(hipFree(p));
    return 0;
}

// 5. The 4-bit shadows: writer bytes and reads, the steps of run() over the form's decoded values.
template <cs::Form F>
int run_q4(unsigned positions, unsigned rows, std::mt19937& rng, int& failures) {
    constexpr sd::Read Read = F == cs::Form::i4 ? sd::Read::i4 : (F == cs::Form::fp4 || F == cs::Form::fp4_rne) ? sd::Read::fp4 : sd::Read::k8v4;
    const char* form = F == cs::Form::i4 ? "i4" : F == cs::Form::fp4 ? "fp4" : F == cs::Form::fp4_rne ? "fp4-rne" : "k8v4";
    std::normal_distribution<float> n01(0.0F, 1.0F);
    std::vector<std::uint16_t> hk(std::size_t(positions) * Width), hv(hk.size());
    for (std::size_t i = 0; i < hk.size(); ++i) {
        hk[i] = bf16_bits(n01(rng) * 2.0F);
        hv[i] = bf16_bits(n01(rng));
    }
    hk[std::size_t(positions / 3U) * Width + 17U] = bf16_bits(300.0F);
    for (unsigned j = 0; j < 16U; ++j)
        hv[std::size_t(positions / 2U) * Width + 32U + j] = 0;
    std::vector<float> fk(hk.size()), fv(hv.size());
    for (std::size_t i = 0; i < hk.size(); ++i) {
        fk[i] = widen(hk[i]);
        fv[i] = widen(hv[i]);
    }
    const unsigned groups = Width / cs::group;
    constexpr auto k_stride = cs::code_bytes(cs::plane_form(F, false), Width);
    constexpr auto v_stride = cs::code_bytes(cs::plane_form(F, true), Width);
    std::vector<std::uint8_t> rck(std::size_t(positions) * k_stride), rcv(std::size_t(positions) * v_stride);
    std::vector<std::uint16_t> rsk(std::size_t(positions) * groups), rsv(rsk.size());
    const unsigned ref_failure = cs::mirror_q4_bf16_ref<F>(hk.data(), hv.data(), nullptr, 0, positions, Width, Dim, rck.data(),
                                                           rcv.data(), rsk.data(), rsv.data());
    std::vector<float> dk(hk.size()), dv(hk.size());
    for (std::size_t i = 0; i < hk.size(); ++i) {
        const std::size_t p = i / Width;
        const unsigned e = unsigned(i % Width);
        dk[i] = cs::plane_value<F, false>(rck.data() + p * k_stride, rsk.data() + p * groups, e);
        dv[i] = cs::plane_value<F, true>(rcv.data() + p * v_stride, rsv.data() + p * groups, e);
    }
    std::vector<float> hq(std::size_t(rows) * Heads * Dim), hg(std::size_t(rows) * Heads * Dim);
    for (auto& x : hq)
        x = n01(rng);
    for (auto& x : hg)
        x = n01(rng);
    const unsigned pos0 = positions - rows;
    const float scale = 1.0F / std::sqrt(float(Dim));

    std::uint16_t *k = nullptr, *v = nullptr, *sk = nullptr, *sv = nullptr;
    std::uint8_t *ck = nullptr, *cv = nullptr;
    float *q = nullptr, *gate = nullptr, *partials = nullptr, *ctx = nullptr;
    unsigned* failure = nullptr;
    const std::size_t scratch = sd::scratch_floats<Dim, Group, Tile>(rows, KvHeads, positions);
    CHECK(hipMalloc(&k, hk.size() * 2U));
    CHECK(hipMalloc(&v, hk.size() * 2U));
    CHECK(hipMalloc(&ck, rck.size()));
    CHECK(hipMalloc(&cv, rcv.size()));
    CHECK(hipMalloc(&sk, rsk.size() * 2U));
    CHECK(hipMalloc(&sv, rsk.size() * 2U));
    CHECK(hipMalloc(&q, hq.size() * 4U));
    CHECK(hipMalloc(&gate, hg.size() * 4U));
    CHECK(hipMalloc(&partials, scratch * 4U));
    CHECK(hipMalloc(&ctx, hq.size() * 4U));
    CHECK(hipMalloc(&failure, 4U));
    CHECK(hipMemcpy(k, hk.data(), hk.size() * 2U, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(v, hv.data(), hv.size() * 2U, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(q, hq.data(), hq.size() * 4U, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(gate, hg.data(), hg.size() * 4U, hipMemcpyHostToDevice));
    CHECK(hipMemset(failure, 0, 4U));
    namespace acs = strix::attn_core::cache_shadow;
    acs::mirror_q4_bf16<F, Dim>(k, v, 0, pos0, Width, ck, cv, sk, sv, failure, nullptr);
    acs::mirror_q4_bf16<F, Dim>(k, v, pos0, rows, Width, ck, cv, sk, sv, failure, nullptr);
    CHECK(hipDeviceSynchronize());
    std::vector<std::uint8_t> gck(rck.size()), gcv(rcv.size());
    std::vector<std::uint16_t> gsk(rsk.size()), gsv(rsk.size());
    unsigned dev_failure = 0;
    CHECK(hipMemcpy(gck.data(), ck, gck.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gcv.data(), cv, gcv.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gsk.data(), sk, gsk.size() * 2U, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(gsv.data(), sv, gsv.size() * 2U, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(&dev_failure, failure, 4U, hipMemcpyDeviceToHost));
    const bool bytes = gck == rck && gcv == rcv && gsk == rsk && gsv == rsv && dev_failure == ref_failure;
    std::printf("L=%u rows=%u %s writer bytes %s (failure %u / %u)\n", positions, rows, form, bytes ? "EQUAL" : "DIFFER",
                dev_failure, ref_failure);
    failures += bytes ? 0 : 1;

    sd::Kv kv;
    kv.k = k;
    kv.v = v;
    kv.shadow = {ck, cv, sk, sv, positions, Width, std::uint32_t(F)};
    for (const unsigned tail : {0U, Tile, 4U * Tile}) {
        const unsigned head = tail == 0U ? 0U : Tile;
        sd::Args a{rows, Heads, KvHeads, pos0, scale, gate, Dim};
        a.bf16_head = head;
        a.bf16_tail = tail;
        sd::attend<Dim, Group, Tile>(a, q, kv, Read, partials, ctx, nullptr);
        CHECK(hipDeviceSynchronize());
        std::vector<float> out(hq.size()), again(hq.size());
        CHECK(hipMemcpy(out.data(), ctx, out.size() * 4U, hipMemcpyDeviceToHost));
        sd::attend<Dim, Group, Tile>(a, q, kv, Read, partials, ctx, nullptr);
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(again.data(), ctx, again.size() * 4U, hipMemcpyDeviceToHost));
        const bool repeat = std::memcmp(out.data(), again.data(), out.size() * 4U) == 0;
        double worst = 0.0, err2 = 0.0, ref2 = 0.0;
        std::vector<double> ref(Dim), exact(Dim);
        std::vector<float> vk, vv;
        for (unsigned r = 0; r < rows; ++r) {
            const std::uint64_t last = pos0 + r;
            vk = dk;
            vv = dv;
            for (std::uint64_t begin = 0; tail != 0U && begin <= last; begin += Tile) {
                const std::uint64_t end = std::min<std::uint64_t>(begin + Tile, last + 1U);
                if (begin < head || end + tail > last + 1U)
                    for (std::size_t i = begin * Width; i < end * Width; ++i) {
                        vk[i] = fk[i];
                        vv[i] = fv[i];
                    }
            }
            for (unsigned h = 0; h < Heads; ++h) {
                const std::size_t at = (std::size_t(r) * Heads + h) * Dim;
                reference(vk, vv, hq.data() + at, hg.data() + at, h, pos0 + r, scale, ref.data());
                reference(fk, fv, hq.data() + at, hg.data() + at, h, pos0 + r, scale, exact.data());
                for (unsigned e = 0; e < Dim; ++e) {
                    worst = std::fmax(worst, std::fabs(double(out[at + e]) - ref[e]) / (std::fabs(ref[e]) + 1e-3));
                    err2 += (double(out[at + e]) - exact[e]) * (double(out[at + e]) - exact[e]);
                    ref2 += exact[e] * exact[e];
                }
            }
        }
        bool rows_equal = true;
        for (unsigned r = 0; r < rows && rows > 1U; ++r) {
            sd::Args one{1U, Heads, KvHeads, pos0 + r, scale, gate + std::size_t(r) * Heads * Dim, Dim};
            one.bf16_head = head;
            one.bf16_tail = tail;
            sd::attend<Dim, Group, Tile>(one, q + std::size_t(r) * Heads * Dim, kv, Read, partials, ctx, nullptr);
            CHECK(hipDeviceSynchronize());
            std::vector<float> single(std::size_t(Heads) * Dim);
            CHECK(hipMemcpy(single.data(), ctx, single.size() * 4U, hipMemcpyDeviceToHost));
            rows_equal &= std::memcmp(single.data(), out.data() + std::size_t(r) * Heads * Dim, single.size() * 4U) == 0;
        }
        const bool ok = repeat && rows_equal && worst < 2e-4;
        std::printf("L=%u rows=%u %s BF16 head/tail %u/%u: max rel err %.3g vs FP64 over its values (output rel-L2 %.4f "
                    "vs the BF16 cache), repeat %s, rows==one-row %s -> %s\n",
                    positions, rows, form, head, tail, worst, std::sqrt(err2 / ref2),
                    repeat ? "EQUAL" : "DIFFER", rows_equal ? "EQUAL" : "DIFFER", ok ? "PASS" : "FAIL");
        failures += ok ? 0 : 1;
    }
    for (void* ptr : {static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(ck), static_cast<void*>(cv),
                      static_cast<void*>(sk), static_cast<void*>(sv), static_cast<void*>(q), static_cast<void*>(gate),
                      static_cast<void*>(partials), static_cast<void*>(ctx), static_cast<void*>(failure)})
        CHECK(hipFree(ptr));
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
    for (const auto& c : cases)
        if (run_q4<cs::Form::i4>(c[0], c[1], rng, failures) != 0 || run_q4<cs::Form::fp4>(c[0], c[1], rng, failures) != 0 ||
            run_q4<cs::Form::fp4_rne>(c[0], c[1], rng, failures) != 0)
            return 1;
    for (const auto& c : cases)
        if (run_q4<cs::Form::k8v4>(c[0], c[1], rng, failures) != 0)
            return 1;
    std::printf("%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
