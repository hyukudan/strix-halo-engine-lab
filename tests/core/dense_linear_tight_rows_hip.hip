// Decode tight BF16 GEMV: the rows-1 bucket (one output per wave, chunk loop unrolled by two) stores the same bits as
// the two-outputs-per-wave tile it replaced, for single launches and same-input groups, FP32 and BF16-rounded stores,
// K with an odd chunk count per lane, partial blocks, non-finite / signed-zero / subnormal activations.
// Tall form (enqueue_tight_row_chunks): BF16 and E4M3-b128 views (32 / 64 column blocks: grid; 65: loop), both stores, rows 17 / 2053 / 4096:
// bitwise the loop of 16-row enqueue_tight_rows calls it replaces (the exact prefill sweep of an engine linear).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "core/dense_linear.hpp"
#include "core/fma_bf16_rows.hpp"
#include "core/pointwise.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include <array>
#include <chrono>
#include <numeric>
#include <span>

namespace {

namespace dl = strix::core::dense_linear;
using strix::core::weight_decode::Format;

bool ok(hipError_t status) { return status == hipSuccess; }

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    if (!ok(hipMalloc(&device, host.size() * sizeof(T)))) return nullptr;
    if (!ok(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice))) return nullptr;
    return device;
}

std::vector<float> download(const float* device, std::size_t count) {
    std::vector<float> host(count);
    if (!ok(hipMemcpy(host.data(), device, count * sizeof(float), hipMemcpyDeviceToHost))) host.clear();
    return host;
}

// Match the two-launch FP32 reference, including the untouched tail of a padded row bucket.
template <unsigned Rows>
bool accumulate(unsigned live, std::mt19937& random) {
    namespace pw = strix::core::pointwise;
    constexpr unsigned inputs = 48U, outputs = 137U, tile = Rows <= 8U ? 2U : 4U;
    constexpr unsigned blocks = (outputs + 4U * tile - 1U) / (4U * tile);
    std::uniform_real_distribution<float> value(-2.0F, 2.0F);
    std::vector<float> input(Rows * inputs), initial(Rows * outputs + 8U);
    for (auto& f : input) f = value(random);
    for (auto& f : initial) f = value(random);
    std::vector<std::uint16_t> weights(inputs * outputs);
    for (auto& b : weights) {
        const float f = value(random);
        std::uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        b = static_cast<std::uint16_t>(bits >> 16U);
    }
    auto* w = upload(weights);
    auto* x = upload(input);
    auto* site = upload(initial);
    auto* ref = upload(initial);
    auto* got = upload(initial);
    bool pass = w && x && site && ref && got;
    if (pass) {
        const dl::View v{reinterpret_cast<const std::uint8_t*>(w), inputs, outputs, inputs * sizeof(*w)};
        dl::kernel<Rows, tile, Format::bf16, dl::Epilogue::store><<<blocks, 128>>>(v, v, x, site, live);
        pass = ok(hipGetLastError()) && ok(pw::elements(live * outputs, pw::Add{ref, site, ref}, nullptr));
        dl::kernel<Rows, tile, Format::bf16, dl::Epilogue::accumulate><<<blocks, 128>>>(v, v, x, got, live);
        pass = pass && ok(hipGetLastError()) && ok(hipDeviceSynchronize());
        const auto a = download(ref, initial.size()), b = download(got, initial.size());
        pass = pass && a.size() == initial.size() && b.size() == a.size() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    }
    if (w) (void)hipFree(w);
    for (auto* p : {x, site, ref, got}) if (p) (void)hipFree(p);
    return pass;
}

template <bool RoundBf16>
bool run(unsigned K, const std::vector<unsigned>& widths, std::mt19937& random, std::size_t& compared) {
    constexpr auto epilogue = RoundBf16 ? dl::Epilogue::store_tight_rows_bf16 : dl::Epilogue::store_tight_rows;
    std::uniform_real_distribution<float> value(-2.0F, 2.0F);
    std::vector<float> x(K);
    for (auto& v : x) v = value(random);
    const std::uint32_t specials[] = {0x7F800000U, 0xFF800000U, 0x7FC00000U, 0x80000000U, 0x00000001U, 0x7F7FFFFFU};
    for (std::size_t i = 3; i < x.size(); i += 211U) std::memcpy(&x[i], &specials[random() % 6U], sizeof(float));
    float* d_x = upload(x);
    const unsigned count = static_cast<unsigned>(widths.size());
    std::vector<std::uint8_t*> weights(count, nullptr);
    std::vector<float*> group_out(count, nullptr), single_out(count, nullptr), reference(count, nullptr);
    std::vector<dl::View> views(count);
    bool pass = d_x != nullptr;
    for (unsigned p = 0; p < count && pass; ++p) {
        std::vector<std::uint16_t> w(std::size_t{widths[p]} * K);
        for (auto& v : w) {
            const float f = value(random);
            std::uint32_t bits;
            std::memcpy(&bits, &f, sizeof bits);
            v = static_cast<std::uint16_t>(bits >> 16U);
        }
        auto* d_w = upload(w);
        weights[p] = reinterpret_cast<std::uint8_t*>(d_w);
        views[p] = {weights[p], K, widths[p], std::size_t{K} * 2U};
        const std::size_t bytes = std::size_t{widths[p]} * sizeof(float);
        pass = d_w && ok(hipMalloc(&group_out[p], bytes)) && ok(hipMalloc(&single_out[p], bytes)) &&
               ok(hipMalloc(&reference[p], bytes)) && ok(hipMemset(group_out[p], 0x5A, bytes)) &&
               ok(hipMemset(single_out[p], 0x5A, bytes));
    }
    if (pass) {
        for (unsigned p = 0; p < count && pass; ++p) {
            // The replaced rows-1 tile: two outputs per wave, the compiler's chunk loop.
            dl::kernel<1, 2, Format::bf16, epilogue>
                <<<(widths[p] + 7U) / 8U, 128>>>(views[p], views[p], d_x, reference[p], 1U);
            pass = ok(dl::enqueue_bf16_tight_rows<RoundBf16>(views[p], d_x, single_out[p], 1U, nullptr));
        }
        pass = pass &&
               ok(dl::enqueue_bf16_tight_rows_group<RoundBf16>(views.data(), group_out.data(), count, d_x, 1U, nullptr)) &&
               ok(hipDeviceSynchronize());
    }
    for (unsigned p = 0; p < count && pass; ++p) {
        const auto want = download(reference[p], widths[p]), single = download(single_out[p], widths[p]),
                   grouped = download(group_out[p], widths[p]);
        pass = want.size() == widths[p] && single.size() == widths[p] && grouped.size() == widths[p] &&
               std::memcmp(want.data(), single.data(), widths[p] * sizeof(float)) == 0 &&
               std::memcmp(want.data(), grouped.data(), widths[p] * sizeof(float)) == 0;
        compared += 2U * widths[p];
    }
    (void)hipFree(d_x);
    for (unsigned p = 0; p < count; ++p)
        for (void* q : {static_cast<void*>(weights[p]), static_cast<void*>(group_out[p]),
                        static_cast<void*>(single_out[p]), static_cast<void*>(reference[p])})
            if (q) (void)hipFree(q);
    return pass;
}

bool wide_group(std::mt19937& random) {
    constexpr unsigned width = 2304U, guard = 4U;
    constexpr std::array widths{3072U, 384U, 24U, 3072U, 1024U, 32U, 1024U, 32U};
    constexpr auto elements = std::accumulate(widths.begin(), widths.end(), 0U);
    constexpr auto pitch = width + 8U;
    std::vector<float> input(3U * width);
    std::uniform_real_distribution<float> values(-2.0F, 2.0F);
    for (auto& x : input) x = values(random);
    std::vector<std::uint16_t> weights(std::size_t{pitch} * elements);
    std::uniform_int_distribution<unsigned> bits(0x3e80U, 0x3f80U);
    for (auto& w : weights) w = static_cast<std::uint16_t>(bits(random));

    constexpr float canary = -45678.0F;
    const std::vector<float> initial(elements + 2U * guard, canary);
    auto* x = upload(input);
    auto* w = upload(weights);
    auto* separate = upload(initial);
    auto* grouped = upload(initial);
    bool pass = x && w && separate && grouped;
    if (pass) {
        dl::WideTightGroup group{};
        std::array<float*, widths.size()> baseline{};
        unsigned first = 0U;
        for (std::size_t i = 0; i < widths.size(); ++i) {
            const auto lane = i < 4U ? 0U : i < 6U ? 1U : 2U;
            const auto* weight = w + std::size_t{first} * pitch;
            group.w[i] = {reinterpret_cast<const std::uint8_t*>(weight), width, widths[i], pitch * sizeof(*w)};
            group.in[i] = x + lane * width;
            group.out[i] = grouped + guard + first;
            baseline[i] = separate + guard + first;
            first += widths[i];
        }
        const auto submit = [&](bool fused) {
            if (fused)
                return ok(dl::enqueue_wide_tight_rows_group<Format::bf16, false>(
                    group, static_cast<unsigned>(widths.size()), 1U, nullptr));
            return ok(dl::enqueue_bf16_tight_rows_group(group.w, baseline.data(), 4U, x, 1U, nullptr)) &&
                   ok(dl::enqueue_bf16_tight_rows_group(group.w + 4U, baseline.data() + 4U, 2U, x + width, 1U, nullptr)) &&
                   ok(dl::enqueue_bf16_tight_rows_group(group.w + 6U, baseline.data() + 6U, 2U, x + 2U * width, 1U, nullptr));
        };
        pass = submit(false) && submit(true) && ok(hipDeviceSynchronize());
        const auto a = pass ? download(separate, initial.size()) : std::vector<float>{};
        const auto b = pass ? download(grouped, initial.size()) : std::vector<float>{};
        pass = a.size() == initial.size() && b.size() == initial.size() &&
            std::memcmp(a.data(), b.data(), b.size() * sizeof(float)) == 0 &&
            std::ranges::all_of(std::span(b).first(guard), [](float v) { return v == canary; }) &&
            std::ranges::all_of(std::span(b).last(guard), [](float v) { return v == canary; }) &&
            std::ranges::none_of(std::span(b).subspan(guard, elements), [](float v) { return v == canary; });
        if (pass) std::printf("dense-linear-wide-row: %u outputs bitwise equal, guards intact\n", elements);
        constexpr unsigned repeats = 64U;
        for (const bool fused : {false, true, false, true, false, true}) {
            const auto start = std::chrono::steady_clock::now();
            for (unsigned repeat = 0; pass && repeat < repeats; ++repeat) pass = submit(fused);
            pass = pass && ok(hipDeviceSynchronize());
            if (pass) {
                const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                std::printf("dense-linear-wide-row: launches %u, wall %.2f us/visit\n", fused ? 1U : 3U, us / repeats);
            }
        }
    }
    if (x) (void)hipFree(x);
    if (w) (void)hipFree(w);
    if (separate) (void)hipFree(separate);
    if (grouped) (void)hipFree(grouped);
    return pass;
}

// One tall launch (whole 16-row chunks in one grid + the tail call) vs the loop of 16-row calls.
template <Format F, bool RoundBf16>
bool tall(unsigned K, unsigned outputs, unsigned rows, std::mt19937& random, std::size_t& compared, unsigned groups = 1U) {
    std::uniform_real_distribution<float> value(-2.0F, 2.0F);
    const std::size_t row_bytes = strix::core::weight_decode::row_bytes(F, K);
    std::vector<std::uint8_t> image(std::size_t{groups} * outputs * row_bytes);
    if constexpr (F == Format::bf16) {
        for (std::size_t i = 0; i + 1U < image.size(); i += 2U) {
            const float f = value(random);
            std::uint32_t bits;
            std::memcpy(&bits, &f, sizeof bits);
            image[i] = static_cast<std::uint8_t>(bits >> 16U);
            image[i + 1U] = static_cast<std::uint8_t>(bits >> 24U);
        }
    } else {  // e4m3_b128: {f32 scale, 128 E4M3 codes} per block; the NaN codes 0x7F / 0xFF are avoided
        for (std::size_t b = 0; b < image.size(); b += 132U) {
            const float scale = 0.001F + 0.01F * static_cast<float>(random() % 100U);
            std::memcpy(&image[b], &scale, sizeof scale);
            for (unsigned i = 0; i < 128U; ++i) {
                auto code = static_cast<std::uint8_t>(random());
                if ((code & 0x7FU) == 0x7FU) code = static_cast<std::uint8_t>(code ^ 1U);
                image[b + 4U + i] = code;
            }
        }
    }
    std::vector<float> x(std::size_t{groups} * rows * K);
    for (auto& v : x) v = value(random);
    const std::uint32_t specials[] = {0x7F800000U, 0x80000000U, 0x00000001U, 0x7F7FFFFFU};
    for (std::size_t i = 5; i < x.size(); i += 1543U) std::memcpy(&x[i], &specials[random() % 4U], sizeof(float));
    auto* d_w = upload(image);
    auto* d_x = upload(x);
    float *d_tall = nullptr, *d_loop = nullptr;
    const std::size_t n = std::size_t{groups} * rows * outputs;
    bool pass = d_w && d_x && ok(hipMalloc(&d_tall, n * sizeof(float))) && ok(hipMalloc(&d_loop, n * sizeof(float))) &&
                ok(hipMemset(d_tall, 0xA5, n * sizeof(float))) && ok(hipMemset(d_loop, 0x5A, n * sizeof(float)));
    const dl::View w{d_w, K, groups * outputs, static_cast<std::uint32_t>(row_bytes)};
    if (groups == 1U)
        pass = pass && ok(dl::enqueue_tight_row_chunks<F, RoundBf16>(w, d_x, d_tall, rows, nullptr));
    else
        pass = pass && ok(dl::enqueue_tight_group_sweep<F, RoundBf16>(
                           w, d_x, d_tall, {groups, rows, K, outputs}, nullptr));
    for (unsigned g = 0; pass && g < groups; ++g) {
        const dl::View member{d_w + std::size_t{g} * outputs * row_bytes, K, outputs, static_cast<std::uint32_t>(row_bytes)};
        for (unsigned first = 0; pass && first < rows; first += 16U) {
            const auto offset = std::size_t{g} * rows + first;
            pass = ok(dl::enqueue_tight_rows<F, RoundBf16>(member, d_x + offset * K, d_loop + offset * outputs,
                                                          rows - first < 16U ? rows - first : 16U, nullptr));
        }
    }
    pass = pass && ok(hipDeviceSynchronize());
    const auto a = pass ? download(d_tall, n) : std::vector<float>{};
    const auto b = pass ? download(d_loop, n) : std::vector<float>{};
    pass = pass && a.size() == n && b.size() == n && std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0;
    compared += pass ? n : 0U;
    if (d_w) (void)hipFree(d_w);
    if (d_x) (void)hipFree(d_x);
    if (d_tall) (void)hipFree(d_tall);
    if (d_loop) (void)hipFree(d_loop);
    return pass;
}

// Compare the public shared dispatch with the direct incumbent launcher, including canaries after each output.
bool compare_few_rows(unsigned K, unsigned rows, std::size_t pitch, const std::vector<unsigned>& widths,
                      bool round, bool separate, std::mt19937& random, bool packed_window = false) {
    namespace core = strix::core;
    namespace tile = core::f16_tile_gemm;
    constexpr unsigned kGuard = 16U;
    const std::uint32_t specials[] = {0x7F800000U, 0xFF800000U, 0x7FC10000U, 0x80000000U, 1U, 0x7F7FFFFFU};
    std::uniform_real_distribution<float> value(-2.0F, 2.0F);
    std::vector<float> x(std::size_t{rows} * K);
    for (auto& f : x) f = value(random);
    for (std::size_t i = K; i < x.size(); i += 7U * K + 5U)
        std::memcpy(&x[i], &specials[random() % 6U], sizeof(float));
    auto* d_x = upload(x);
    const auto count = static_cast<unsigned>(widths.size());
    std::vector<std::uint16_t*> weights(count, nullptr);
    std::vector<float*> got(count, nullptr), want(count, nullptr);
    std::vector<core::Bf16RowProjection> projections(count);
    tile::Bf16ProjectionGroup<core::fma_rows::kGroupMax> legacy_group{};
    bool pass = d_x != nullptr;
    for (unsigned p = 0; p < count && pass; ++p) {
        std::vector<std::uint16_t> w(std::size_t{widths[p]} * pitch);
        for (auto& b : w) {
            const float f = value(random);
            std::uint32_t bits;
            std::memcpy(&bits, &f, sizeof(bits));
            b = static_cast<std::uint16_t>(bits >> 16U);
        }
        const std::size_t bytes = (std::size_t{rows} * widths[p] + kGuard) * sizeof(float);
        weights[p] = upload(w);
        pass = weights[p] && ok(hipMalloc(&got[p], bytes)) && ok(hipMalloc(&want[p], bytes)) &&
               ok(hipMemset(got[p], 0xA5, bytes)) && ok(hipMemset(want[p], 0xA5, bytes));
        projections[p] = {weights[p], widths[p], got[p], round, pitch * sizeof(std::uint16_t), separate};
        legacy_group.append({weights[p], widths[p], want[p], round});
    }
    if (pass) {
        if (rows <= core::gemv_rows::max_rows) {
            dl::View views[dl::kTightGroupMax]{};
            for (unsigned p = 0; p < count; ++p)
                views[p] = {reinterpret_cast<const std::uint8_t*>(weights[p]), K, widths[p], pitch * sizeof(std::uint16_t)};
            pass = round ? ok(dl::enqueue_bf16_tight_rows_group<true>(views, want.data(), count, d_x, rows, nullptr))
                         : ok(dl::enqueue_bf16_tight_rows_group(views, want.data(), count, d_x, rows, nullptr));
        } else {
            if (separate)
                tile::gemm_bf16_projections<core::RoundStore::separate>(d_x, rows, K, legacy_group, nullptr, pitch);
            else
                tile::gemm_bf16_projections(d_x, rows, K, legacy_group, nullptr, pitch);
            pass = ok(hipGetLastError());
        }
        pass = pass && ok(core::fma_rows::enqueue_bf16_rows(d_x, K, rows, projections, 4096U, nullptr, nullptr,
            core::fma_rows::Bf16RowsPurpose::automatic, packed_window)) && ok(hipDeviceSynchronize());
    }
    for (unsigned p = 0; p < count && pass; ++p) {
        const auto live = std::size_t{rows} * widths[p];
        const auto a = download(want[p], live + kGuard), b = download(got[p], live + kGuard);
        pass = a.size() == live + kGuard && b.size() == a.size() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        for (std::size_t i = live; pass && i < b.size(); ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, &b[i], sizeof(bits));
            pass = bits == 0xA5A5A5A5U;
        }
    }
    (void)hipFree(d_x);
    for (unsigned p = 0; p < count; ++p) {
        (void)hipFree(weights[p]);
        (void)hipFree(got[p]);
        (void)hipFree(want[p]);
    }
    return pass;
}

}  // namespace

int main() {
    std::mt19937 add_random(20261212U);
    if (!accumulate<1>(1, add_random) || !accumulate<2>(2, add_random) || !accumulate<4>(3, add_random) ||
        !accumulate<8>(7, add_random) || !accumulate<16>(13, add_random) || !accumulate<16>(16, add_random)) {
        std::printf("dense-linear-accumulate: FAIL\n");
        return 1;
    }
    std::mt19937 random(20261122U);
    if (!wide_group(random)) {
        std::printf("dense-linear-wide-row: FAIL\n");
        return 1;
    }
    std::size_t compared = 0;
    // K 3072 (6 chunks per lane), K 2304 (4-5, an odd count on half the lanes), K 48 (lanes past the chunk count idle),
    // K 1040 (65 chunks: one lane runs a third iteration); widths with a partial last block and a group of four.
    const struct { unsigned K; std::vector<unsigned> widths; bool round; } cases[] = {
        {3072U, {2304U}, false}, {2304U, {3072U, 384U, 37U}, false}, {48U, {200U, 9U}, true},
        {1040U, {64U, 65U, 1U, 129U}, true}, {2304U, {2304U, 2304U}, true},
        // six same-input projections in one launch (the attention-prepare group of a sliding layer)
        {2304U, {3072U, 384U, 16U, 8U, 512U, 512U}, true}, {2304U, {3072U, 384U, 16U, 8U, 512U}, false},
    };
    for (const auto& c : cases) {
        const bool pass = c.round ? run<true>(c.K, c.widths, random, compared) : run<false>(c.K, c.widths, random, compared);
        if (!pass) {
            std::printf("dense-linear-tight-rows: FAIL K %u projections %zu\n", c.K, c.widths.size());
            return 1;
        }
    }
    std::printf("dense-linear-tight-rows: %zu outputs bitwise equal (rows-1 tile vs two outputs per wave)\n", compared);
    std::size_t tall_compared = 0;
    const struct { unsigned K, outputs, rows; } shapes[] = {{4096U, 512U, 17U}, {4096U, 512U, 2053U}, {4096U, 1024U, 2053U}, {1024U, 1040U, 4096U}};
    for (const auto& t : shapes) {
        const bool pass = tall<Format::bf16, false>(t.K, t.outputs, t.rows, random, tall_compared) &&
                          tall<Format::bf16, true>(t.K, t.outputs, t.rows, random, tall_compared) &&
                          tall<Format::e4m3_b128, false>(t.K, t.outputs, t.rows, random, tall_compared) &&
                          tall<Format::e4m3_b128, true>(t.K, t.outputs, t.rows, random, tall_compared);
        if (!pass) {
            std::printf("dense-linear-tight-rows: FAIL tall K %u outputs %u rows %u\n", t.K, t.outputs, t.rows);
            return 1;
        }
    }
    for (auto groups : {4U, 8U})
        for (auto rows : {17U, 31U, 32U, 33U, 2048U})
            if (!tall<Format::e4m3_b128, true>(4096U, 1024U, rows, random, tall_compared, groups)) {
                std::printf("dense-linear-tight-rows: FAIL grouped sweep groups %u rows %u\n", groups, rows);
                return 1;
            }
    std::printf("dense-linear-tight-rows: %zu outputs bitwise equal (tall row chunks vs the 16-row loop)\n", tall_compared);
    for (const unsigned rows : {1U, 2U, 3U, 4U, 8U, 9U, 16U, 17U, 31U, 32U, 33U, 63U, 64U, 65U}) {
        const bool tight = rows <= strix::core::gemv_rows::max_rows;
        const auto widths = tight ? std::vector<unsigned>{24U, 128U} : std::vector<unsigned>{65U, 129U};
        if (!compare_few_rows(48U, rows, 56U, widths, false, false, random) ||
            !compare_few_rows(2304U, rows, 2304U, {widths.back()}, false, false, random) ||
            (!tight && (!compare_few_rows(48U, rows, 48U, widths, true, false, random) ||
                       !compare_few_rows(64U, rows, 72U, widths, true, true, random)))) {
            std::printf("bf16-few-rows: FAIL rows %u\n", rows);
            return 1;
        }
    }
    std::printf("bf16-few-rows: PASS byte equality and output canaries\n");
    for (const unsigned rows : {2U, 4U, 8U}) {
        if (!compare_few_rows(2304U, rows, 2312U, {24U, 128U}, false, false, random, true) ||
            !compare_few_rows(48U, rows, 48U, {65U, 129U}, true, false, random, true)) {
            std::printf("bf16-packed-verify: FAIL rows %u\n", rows);
            return 1;
        }
    }
    if (!compare_few_rows(48U, 2U, 56U, {1536U}, false, false, random, true) ||
        !compare_few_rows(48U, 5U, 48U, {768U}, true, false, random, true)) {
        std::printf("bf16-packed-verify: FAIL intermediate buckets\n");
        return 1;
    }
    std::printf("bf16-packed-verify: PASS byte equality and output canaries\n");
    return 0;
}
