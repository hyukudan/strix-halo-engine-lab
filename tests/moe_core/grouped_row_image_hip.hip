// Grouped row-image expert GEMM (moe_core/grouped_row_image.hpp, FAST) against an FP64 reference and the exact row sweep
// (core/dense_linear enqueue_expert_rows) on the same MXFP4 row images and the same device plan
// (moe_core/expert_rows_plan.hpp). Shapes: inputs = outputs = 2048, top-10 (the MXFP4 expert class of a 512-expert,
// top-10 checkpoint); EXPERTS experts (default 64) so a ROWS-row launch has the rows per expert of
// ROWS * 512 / EXPERTS rows over 512 experts.
//   strix-hip-grouped-row-image-test [--timing] [--experts E] [--rows R,R,...]
// Checks per row count: gate-up (gather side, two projections) and down (scatter side) vs FP64 within the FP32
// accumulation bound, the round_bf16 store = bf16_round of the raw store bit for bit, every flat slot written by the
// scatter side, and rel RMS vs the sweep. --timing: median ms of the sweep (shared tile-rows policy) and of the grouped
// tile per side, and the tile TF/s.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "core/dense_linear.hpp"
#include "core/fma_bf16_rows.hpp"
#include "moe_core/expert_rows_plan.hpp"
#include "moe_core/grouped_row_image.hpp"
#include "strix/weight/formats/microscaled.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace {

namespace sf = strix::weight::scalar_float;
namespace dl = strix::core::dense_linear;
namespace wd = strix::core::weight_decode;
namespace er = strix::moe_core::expert_rows;
namespace gri = strix::moe_core::grouped_row_image;

constexpr unsigned kWidth = 2048U, kTopK = 10U, kMaxExperts = 512U, kTileMin = 4U, kCap = 256U;
int failures = 0;

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::printf("HIP error %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}
template <class T> T* dalloc(std::size_t n) {
    void* p = nullptr;
    check(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
    return static_cast<T*>(p);
}
template <class T> T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    check(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return d;
}
template <class T> std::vector<T> download(const T* d, std::size_t n) {
    std::vector<T> h(n);
    check(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost), "download");
    return h;
}

struct Rng {
    std::uint64_t s;
    std::uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 33U);
    }
    float uniform() { return static_cast<float>(next() & 0xFFFFFFU) / 16777216.0F; }
};

// One expert matrix: kWidth row images of kWidth inputs (scales near 2^-7 like trained experts).
std::vector<std::uint8_t> expert_image(Rng& rng) {
    const auto bytes = strix::core::Mxfp4RowsOperand::row_image_bytes(kWidth);
    std::vector<std::uint8_t> image(std::size_t{kWidth} * bytes);
    std::vector<std::uint8_t> codes(kWidth / 2U), scales(kWidth / 32U);
    for (unsigned r = 0; r < kWidth; ++r) {
        for (auto& c : codes) c = static_cast<std::uint8_t>(rng.next());
        for (auto& s : scales) s = static_cast<std::uint8_t>(118U + rng.next() % 4U);
        strix::weight::microscaled::pack_mxfp4_row_blocks(codes, scales, std::span(image).subspan(std::size_t{r} * bytes, bytes));
    }
    return image;
}

// The row sweep's weight (weight_decode mxfp4_b32: e2m1(nibble) x e8m0(scale)) read from the image bytes.
float image_weight(const std::vector<std::uint8_t>& image, unsigned n, unsigned k) {
    const std::uint8_t* block = image.data() + std::size_t{n} * (kWidth / 32U * 17U) + std::size_t{k / 32U} * 17U;
    const std::uint8_t byte = block[1U + (k % 32U) / 2U];
    return sf::e2m1(static_cast<std::uint8_t>(k % 2U == 0U ? byte & 0x0FU : byte >> 4U)) * sf::e8m0(block[0]);
}

// Expert banks (p 0 = gate, 1 = up, 2 = down), on the host and the device.
struct Banks {
    std::vector<std::vector<std::uint8_t>> host[3];
    const std::uint8_t* const* table_d[3]{};
    std::vector<std::uint8_t*> owned;
};
Banks make_banks(unsigned experts);

double rel_rms(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        num += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        den += double(b[i]) * b[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

template <class F> double median_ms(F&& f, hipStream_t s, unsigned reps = 10U) {
    hipEvent_t a, b;
    check(hipEventCreate(&a), "event"), check(hipEventCreate(&b), "event");
    std::vector<double> t;
    for (unsigned i = 0; i < reps + 2U; ++i) {
        check(hipEventRecord(a, s), "record");
        f();
        check(hipEventRecord(b, s), "record");
        check(hipEventSynchronize(b), "sync");
        float ms = 0;
        check(hipEventElapsedTime(&ms, a, b), "elapsed");
        if (i >= 2U) t.push_back(ms);
    }
    (void)hipEventDestroy(a), (void)hipEventDestroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2U];
}

Banks make_banks(unsigned experts) {
    Rng rng{0xBA2C5ULL};
    Banks b;
    for (unsigned p = 0; p < 3U; ++p) {
        std::vector<const std::uint8_t*> table;
        for (unsigned e = 0; e < experts; ++e) {
            b.host[p].push_back(expert_image(rng));
            b.owned.push_back(upload(b.host[p].back()));
            table.push_back(b.owned.back());
        }
        b.table_d[p] = upload(table);
    }
    return b;
}

void run(const Banks& banks, unsigned experts, unsigned rows, bool timing, hipStream_t s) {
    Rng rng{0x5eedULL + rows};
    const auto& table_d = banks.table_d;
    const std::size_t row_bytes = strix::core::Mxfp4RowsOperand::row_image_bytes(kWidth);

    // Route: kTopK distinct experts per row, ascending.
    std::vector<std::uint32_t> ids(std::size_t{rows} * kTopK);
    for (unsigned r = 0; r < rows; ++r) {
        std::vector<std::uint32_t> pick;
        while (pick.size() < kTopK) {
            const std::uint32_t e = rng.next() % experts;
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        std::sort(pick.begin(), pick.end());
        std::copy(pick.begin(), pick.end(), ids.begin() + std::ptrdiff_t(r) * kTopK);
    }
    // Activations: BF16 values (the producers store BF16-rounded FP32).
    const std::size_t slots = std::size_t{rows} * kTopK;
    std::vector<float> x(std::size_t{rows} * kWidth), act(slots * kWidth);
    for (auto& v : x) v = sf::bf16_round(rng.uniform() * 2.0F - 1.0F);
    for (auto& v : act) v = sf::bf16_round(rng.uniform() * 2.0F - 1.0F);

    auto* ids_d = upload(ids);
    auto* x_d = upload(x);
    auto* act_d = upload(act);
    auto* plan_d = dalloc<unsigned>(er::words<kMaxExperts, kTopK>(rows, kTileMin));
    // The plan is built for at most kMaxExperts ids; ids < experts are a valid subset.
    const unsigned bound = er::tile_capacity(rows, kTopK, kMaxExperts, kTileMin);
    er::Tables t{};
    check(er::enqueue<kMaxExperts, kTopK>(ids_d, rows, rows, kCap, kTileMin, plan_d, t, s), "plan cap");
    check(hipStreamSynchronize(s), "plan sync");
    const unsigned live = download(t.tile_count, 1U)[0];
    const auto offsets = download(t.offsets, kMaxExperts + 1U);
    const auto p_rows = download(t.rows, slots), p_slots = download(t.slots, slots);
    const auto p_experts = download(t.experts, live), p_begins = download(t.begins, live + 1U);
    if (live == 0U || download(t.failure, 1U)[0] != 0U) {
        std::printf("FAIL plan rows=%u live=%u\n", rows, live);
        ++failures;
        return;
    }
    unsigned max_tile = 0;
    for (unsigned i = 0; i < live; ++i)
        max_tile = std::max(max_tile, std::min(kCap, offsets[p_experts[i] + 1U] - p_begins[i]));

    // Operand images.
    auto* x16 = dalloc<std::uint16_t>(x.size());
    check(strix::core::fma_rows::enqueue_bf16_operand_image(x_d, kWidth, rows, x16, s), "x image");
    std::vector<float> act_plan(slots * kWidth);  // plan order a <- flat slot of a
    for (std::size_t a = 0; a < slots; ++a) {
        const std::size_t flat = std::size_t{p_rows[a]} * kTopK + p_slots[a];
        std::copy_n(act.begin() + std::ptrdiff_t(flat * kWidth), kWidth, act_plan.begin() + std::ptrdiff_t(a * kWidth));
    }
    auto* actp_d = upload(act_plan);
    auto* act16 = dalloc<std::uint16_t>(act_plan.size());
    check(strix::core::fma_rows::enqueue_bf16_operand_image(actp_d, kWidth, static_cast<unsigned>(slots), act16, s), "act image");

    float *g_d = dalloc<float>(slots * kWidth), *u_d = dalloc<float>(slots * kWidth), *o_d = dalloc<float>(slots * kWidth);
    float *g2_d = dalloc<float>(slots * kWidth), *o2_d = dalloc<float>(slots * kWidth);
    gri::Args gu{};
    gu.table[0] = table_d[0], gu.table[1] = table_d[1], gu.out[0] = g_d, gu.out[1] = u_d, gu.a16 = x16;
    gu.plan = {t.offsets, t.experts, t.begins, t.rows, t.slots, t.tile_count};
    gu.row_bytes = row_bytes, gu.inputs = kWidth, gu.outputs = kWidth, gu.top_k = kTopK, gu.projections = 2U;
    gu.cap = kCap, gu.tile_bound = bound, gu.max_tile_rows = max_tile;
    gu.mean_tile_rows = static_cast<unsigned>((slots + experts - 1U) / experts);
    gri::Args dn = gu;
    dn.table[0] = table_d[2], dn.table[1] = nullptr, dn.out[0] = o_d, dn.out[1] = nullptr, dn.projections = 1U, dn.a16 = act16;
    check(hipMemset(o_d, 0xFF, slots * kWidth * sizeof(float)), "poison");  // NaN: an unwritten slot shows
    check(gri::launch<gri::Side::gather>(gu, s), "gate-up tile");
    check(gri::launch<gri::Side::scatter>(dn, s), "down tile");
    gri::Args gr = gu, dr = dn;
    gr.round_bf16 = dr.round_bf16 = true, gr.projections = 1U, gr.out[0] = g2_d, dr.out[0] = o2_d;
    check(gri::launch<gri::Side::gather>(gr, s), "gate round");
    check(gri::launch<gri::Side::scatter>(dr, s), "down round");
    check(hipStreamSynchronize(s), "tile sync");
    const auto g = download(g_d, slots * kWidth), u = download(u_d, slots * kWidth), o = download(o_d, slots * kWidth);
    const auto g2 = download(g2_d, slots * kWidth), o2 = download(o2_d, slots * kWidth);

    // FP64 reference on every 7th output of a sample of assignments; FP32 accumulation bound K * 1.2e-7 * sum |w x|.
    unsigned bad = 0, checked = 0, round_bad = 0, unwritten = 0;
    const std::size_t astep = slots > 256U ? slots / 256U : 1U;
    for (std::size_t i = 0; i < o.size(); ++i) unwritten += std::isnan(o[i]) ? 1U : 0U;
    for (std::size_t a = 0; a < slots; a += astep) {
        const std::size_t flat = std::size_t{p_rows[a]} * kTopK + p_slots[a];
        const unsigned e = ids[flat];
        const float* xr = x.data() + std::size_t{p_rows[a]} * kWidth;
        const float* ar = act.data() + flat * kWidth;
        for (unsigned n = static_cast<unsigned>(a % 7U); n < kWidth; n += 7U) {
            double rg = 0, ru = 0, rd = 0, mg = 0, mu = 0, md = 0;
            for (unsigned k = 0; k < kWidth; ++k) {
                const double wg = image_weight(banks.host[0][e], n, k), wu = image_weight(banks.host[1][e], n, k);
                const double wdn = image_weight(banks.host[2][e], n, k);
                rg += wg * xr[k], mg += std::fabs(wg * xr[k]);
                ru += wu * xr[k], mu += std::fabs(wu * xr[k]);
                rd += wdn * ar[k], md += std::fabs(wdn * ar[k]);
            }
            const double c = kWidth * 1.2e-7;
            bad += std::fabs(g[a * kWidth + n] - rg) > c * mg + 1e-30 ? 1U : 0U;
            bad += std::fabs(u[a * kWidth + n] - ru) > c * mu + 1e-30 ? 1U : 0U;
            bad += std::fabs(o[flat * kWidth + n] - rd) > c * md + 1e-30 ? 1U : 0U;
            checked += 3U;
        }
    }
    for (std::size_t i = 0; i < g.size(); ++i) {
        round_bad += sf::f2u(g2[i]) != sf::f2u(sf::bf16_round(g[i])) ? 1U : 0U;
        round_bad += sf::f2u(o2[i]) != sf::f2u(sf::bf16_round(o[i])) ? 1U : 0U;
    }

    // The exact sweep on the same images (its own plan): 4-row expert tiles below 12 rows per expert, else 16 (the
    // measured choice of the engines that bind the sweep's expert tiles).
    const unsigned sweep_cap = slots < std::size_t{experts} * 12U ? 4U : 16U;
    auto* plan2_d = dalloc<unsigned>(er::words<kMaxExperts, kTopK>(rows, kTileMin));
    er::Tables t2{};
    float *sg_d = dalloc<float>(slots * kWidth), *su_d = dalloc<float>(slots * kWidth), *so_d = dalloc<float>(slots * kWidth);
    const auto sweep = [&] {
        check(er::enqueue<kMaxExperts, kTopK>(ids_d, rows, rows, sweep_cap, kTileMin, plan2_d, t2, s), "sweep plan");
        const dl::ExpertTiles tiles{t2.offsets, t2.experts, t2.begins, t2.rows, t2.slots, t2.tile_count};
        const unsigned sb = er::tile_capacity(rows, kTopK, kMaxExperts, sweep_cap);
        const dl::ExpertRows up{{table_d[0], table_d[1]}, {sg_d, su_d}, kWidth, kWidth, kTopK, kTopK, 2U, row_bytes, tiles};
        check(dl::enqueue_expert_rows<wd::Format::mxfp4_b32, false>(up, sweep_cap, sb, x_d, s), "sweep up");
        const dl::ExpertRows down{{table_d[2], nullptr}, {so_d, nullptr}, kWidth, kWidth, 1U, kTopK, 1U, row_bytes, tiles};
        check(dl::enqueue_expert_rows<wd::Format::mxfp4_b32, false>(down, sweep_cap, sb, act_d, s), "sweep down");
    };
    sweep();
    check(hipStreamSynchronize(s), "sweep sync");
    const auto sg = download(sg_d, slots * kWidth), so = download(so_d, slots * kWidth);
    std::vector<float> g_flat(slots * kWidth);
    for (std::size_t a = 0; a < slots; ++a)
        std::copy_n(g.begin() + std::ptrdiff_t(a * kWidth), kWidth,
                    g_flat.begin() + std::ptrdiff_t((std::size_t{p_rows[a]} * kTopK + p_slots[a]) * kWidth));
    const double rr_g = rel_rms(g_flat, sg), rr_o = rel_rms(o, so);
    const bool ok = bad == 0U && round_bad == 0U && unwritten == 0U && rr_g < 1e-5 && rr_o < 1e-5;
    failures += ok ? 0 : 1;
    std::printf("RESULT identity experts=%u rows=%u tiles=%u max_tile_rows=%u fp64_bad=%u/%u round_bf16_bad=%u unwritten=%u "
                "rel_rms_vs_sweep gate=%.2e down=%.2e -> %s\n", experts, rows, live, max_tile, bad, checked, round_bad,
                unwritten, rr_g, rr_o, ok ? "PASS" : "FAIL");

    if (timing) {
        const double flops_gu = 2.0 * 2.0 * double(slots) * kWidth * kWidth, flops_dn = 2.0 * double(slots) * kWidth * kWidth;
        const double ms_sweep = median_ms(sweep, s);
        const double ms_gu = median_ms([&] {
            check(strix::core::fma_rows::enqueue_bf16_operand_image(x_d, kWidth, rows, x16, s), "x image");
            check(gri::launch<gri::Side::gather>(gu, s), "gate-up tile");
        }, s);
        const double ms_dn = median_ms([&] {
            check(strix::core::fma_rows::enqueue_bf16_operand_image(actp_d, kWidth, static_cast<unsigned>(slots), act16, s), "act image");
            check(gri::launch<gri::Side::scatter>(dn, s), "down tile");
        }, s);
        std::printf("RESULT timing experts=%u rows=%u rows_per_expert=%.1f sweep_tile=%u sweep_ms=%.3f tile_gate_up_ms=%.3f "
                    "tile_down_ms=%.3f tile_ms=%.3f x=%.2f tile_tflops=%.2f sweep_tflops=%.2f\n", experts, rows,
                    double(slots) / experts, sweep_cap, ms_sweep, ms_gu, ms_dn, ms_gu + ms_dn, ms_sweep / (ms_gu + ms_dn),
                    (flops_gu + flops_dn) / (ms_gu + ms_dn) * 1e-9, (flops_gu + flops_dn) / ms_sweep * 1e-9);
    }
    for (void* p : std::initializer_list<void*>{ids_d, x_d, act_d, plan_d, plan2_d, x16, actp_d, act16, g_d, u_d, o_d, g2_d,
                                               o2_d, sg_d, su_d, so_d})
        (void)hipFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    bool timing = false;
    unsigned experts = 64U;
    std::vector<unsigned> rows{16U, 128U, 512U};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--timing") timing = true;
        else if (a == "--experts" && i + 1 < argc) experts = static_cast<unsigned>(std::stoul(argv[++i]));
        else if (a == "--rows" && i + 1 < argc) {
            rows.clear();
            std::string v = argv[++i];
            for (std::size_t at = 0; at < v.size();) {
                const auto comma = v.find(',', at);
                rows.push_back(static_cast<unsigned>(std::stoul(v.substr(at, comma - at))));
                at = comma == std::string::npos ? v.size() : comma + 1U;
            }
        }
    }
    if (experts < kTopK || experts > kMaxExperts) return 2;
    hipStream_t s;
    check(hipStreamCreate(&s), "stream");
    const Banks banks = make_banks(experts);
    for (const unsigned r : rows) run(banks, experts, r, timing, s);
    std::printf("%s grouped_row_image_hip (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
