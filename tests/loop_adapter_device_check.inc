// Loop adapter device bodies (src/core/loop_adapter_device.hpp) against the FP32 host reference of
// strix/core/loop_adapter.hpp: entry combine, mixer combine and extrapolation over rows 1, 5, 63 and 64 of width 5120 (and one
// odd width). The low-rank terms and norms come from the host reference helpers, so each device body is compared with
// the reference function it implements. Prints the max error per body, normalised by the largest reference value.
// Manual GPU check (no ctest label): one HIP binary (.hip) and one CUDA binary (.cu) include this body.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/loop_adapter_device.hpp"
#include "core/pointwise.hpp"
#include "strix/core/loop_adapter.hpp"

#if defined(__HIPCC__)
#define LAD_API(name) hip##name
#define LAD_H2D hipMemcpyHostToDevice
#define LAD_D2H hipMemcpyDeviceToHost
using LadError = hipError_t;
#else
#define LAD_API(name) cuda##name
#define LAD_H2D cudaMemcpyHostToDevice
#define LAD_D2H cudaMemcpyDeviceToHost
using LadError = cudaError_t;
#endif

namespace {
namespace lad = strix::core::loop_adapter_device;
namespace sc = strix::core;

void ok(LadError e, const char* what) {
    if (e != LAD_API(Success)) {
        std::fprintf(stderr, "device error %d at %s\n", static_cast<int>(e), what);
        std::exit(2);
    }
}
float* up(const std::vector<float>& v) {
    float* d = nullptr;
    ok(LAD_API(Malloc)(reinterpret_cast<void**>(&d), v.size() * sizeof(float)), "malloc");
    ok(LAD_API(Memcpy)(d, v.data(), v.size() * sizeof(float), LAD_H2D), "upload");
    return d;
}
std::vector<float> down(const float* d, std::size_t n) {
    std::vector<float> v(n);
    ok(LAD_API(DeviceSynchronize)(), "sync");
    ok(LAD_API(Memcpy)(v.data(), d, n * sizeof(float), LAD_D2H), "download");
    return v;
}
struct Err { double abs = 0.0, ref = 0.0; double norm() const { return ref > 0.0 ? abs / ref : abs; } };
void accumulate(Err& e, const std::vector<float>& got, const std::vector<float>& want) {
    for (std::size_t i = 0; i < got.size(); ++i) {
        e.abs = std::fmax(e.abs, std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i])));
        e.ref = std::fmax(e.ref, std::fabs(static_cast<double>(want[i])));
    }
}
std::vector<float> random(std::mt19937& g, std::size_t n, float scale, float offset = 0.0F) {
    std::normal_distribution<float> d(0.0F, 1.0F);
    std::vector<float> v(n);
    for (auto& x : v) x = offset + scale * d(g);
    return v;
}

int run(unsigned rows, unsigned width, std::mt19937& g, double limit) {
    const unsigned rank = 8;
    const std::size_t n = std::size_t{rows} * width;
    // Weights of one folded pass.
    const auto norm_a = random(g, width, 0.05F, 1.0F), norm_s = random(g, width, 0.05F, 1.0F);
    const auto entry_a = random(g, std::size_t{rank} * 2U * width, 0.02F), entry_b = random(g, std::size_t{width} * rank, 0.02F);
    auto gate_state = random(g, width, 0.5F);
    for (auto& v : gate_state) v = std::tanh(v);
    const auto gate_mix = random(g, width, 0.02F);
    const auto mnorm = random(g, width, 0.05F, 1.0F), mix_a = random(g, std::size_t{rank} * width, 0.02F),
               mix_b = random(g, std::size_t{width} * rank, 0.02F), gamma = random(g, width, 0.02F),
               kappa = random(g, width, 0.01F);
    // Rows: anchor a, state s (with a few outlier channels), previous-pass m_ref.
    auto anchor = random(g, n, 1.0F), state = random(g, n, 1.2F), ref = random(g, n, 1.1F);
    for (unsigned r = 0; r < rows; ++r) { state[std::size_t{r} * width + 3U] = 60.0F; state[std::size_t{r} * width + 17U] = -55.0F; }
    std::vector<float> ns(n), delta_e(n), delta_m(n), want_e(n), want_m(n), want_c(n), scratch(4U * width + rank), tmp(rank);
    const std::vector<float> ones(rank, 1.0F);
    std::vector<std::uint8_t> thinking(rows);
    for (unsigned r = 0; r < rows; ++r) {
        const std::size_t o = std::size_t{r} * width;
        const auto row = [&](std::vector<float>& v) { return std::span<float>(v.data() + o, width); };
        const auto crow = [&](const std::vector<float>& v) { return std::span<const float>(v.data() + o, width); };
        // entry: reference output, and the ns / delta it computes internally (same helpers, same order)
        sc::EntryRow ew{norm_a, norm_s, entry_a, entry_b, gate_state, gate_mix};
        sc::entry_row_reference(crow(anchor), crow(state), ew, row(want_e), scratch);
        std::vector<float> cat(2U * width);
        sc::rms_norm_reference(crow(state), norm_s, std::span<float>(cat.data(), width));
        sc::rms_norm_reference(crow(anchor), norm_a, std::span<float>(cat.data() + width, width));
        std::copy_n(cat.begin(), width, ns.begin() + static_cast<std::ptrdiff_t>(o));
        sc::low_rank_row(cat, entry_a, entry_b, ones, row(delta_e), tmp, false);
        // mixer on x = anchor with m_prev = state
        std::copy_n(anchor.begin() + static_cast<std::ptrdiff_t>(o), width, want_m.begin() + static_cast<std::ptrdiff_t>(o));
        sc::MixerRow mw{mnorm, mix_a, mix_b, gamma, kappa};
        sc::mixer_row_reference(row(want_m), crow(state), mw, scratch);
        std::vector<float> u(width);
        sc::rms_norm_reference(crow(state), mnorm, u);
        sc::low_rank_row(u, mix_a, mix_b, ones, row(delta_m), tmp, false);
        // extrapolation of m = state from ref; rows 1, 4, 7, ... are not thinking rows (row 0 and row 63 are)
        thinking[r] = r % 3U == 1U && r != 64U ? 0U : 1U;
        sc::loopcd_row_reference(crow(state), crow(ref), 0.15F, thinking[r] != 0U, row(want_c));
    }
    float *d_anchor = up(anchor), *d_ns = up(ns), *d_delta = up(delta_e), *d_gs = up(gate_state), *d_gm = up(gate_mix);
    float* d_x = up(std::vector<float>(n, 0.0F));
    lad::entry_combine_rows<<<rows, lad::kThreads>>>(lad::EntryArgs{d_anchor, d_ns, d_delta, d_gs, d_gm, d_x, width});
    ok(LAD_API(GetLastError)(), "entry launch");
    Err ee;
    accumulate(ee, down(d_x, n), want_e);
    float *d_mx = up(anchor), *d_dm = up(delta_m), *d_g = up(gamma), *d_k = up(kappa);
    ok(strix::core::pointwise::elements(n, lad::MixerCombine{d_mx, d_dm, d_g, d_k, width}, nullptr), "mixer launch");
    Err em;
    accumulate(em, down(d_mx, n), want_m);
    float *d_m = up(state), *d_ref = up(ref);
    std::uint8_t* d_think = nullptr;
    ok(LAD_API(Malloc)(reinterpret_cast<void**>(&d_think), rows), "malloc think");
    ok(LAD_API(Memcpy)(d_think, thinking.data(), rows, LAD_H2D), "upload think");
    lad::loopcd_rows<<<rows, lad::kThreads>>>(lad::LoopCdArgs{d_m, d_ref, d_think, 0.15F, width});
    ok(LAD_API(GetLastError)(), "loopcd launch");
    Err ec;
    const auto got_c = down(d_m, n);
    accumulate(ec, got_c, want_c);
    // Inline-mask mode (thinking == nullptr): the same rows from a by-value uint64 mask must match the byte flags bitwise.
    bool mask_same = true;
    if (rows <= 64U) {
        std::uint64_t mask = 0;
        for (unsigned r = 0; r < rows; ++r)
            if (thinking[r] != 0U) mask |= std::uint64_t{1} << r;
        float* d_mm = up(state);
        lad::LoopCdArgs ma{d_mm, d_ref, nullptr, 0.15F, width};
        ma.think_mask = mask;
        lad::loopcd_rows<<<rows, lad::kThreads>>>(ma);
        ok(LAD_API(GetLastError)(), "loopcd mask launch");
        mask_same = std::memcmp(down(d_mm, n).data(), got_c.data(), n * sizeof(float)) == 0;
        (void)LAD_API(Free)(d_mm);
    }
    for (float* p : {d_anchor, d_ns, d_delta, d_gs, d_gm, d_x, d_mx, d_dm, d_g, d_k, d_m, d_ref}) (void)LAD_API(Free)(p);
    (void)LAD_API(Free)(d_think);
    std::printf("rows %u width %u: entry max_abs %.3e max_rel %.3e | mixer max_abs %.3e max_rel %.3e | loopcd max_abs %.3e max_rel %.3e | mask %s\n",
                rows, width, ee.abs, ee.norm(), em.abs, em.norm(), ec.abs, ec.norm(),
                rows > 64U ? "n/a" : mask_same ? "bitwise" : "DIFFERS");
    return ee.norm() <= limit && em.norm() <= limit && ec.norm() <= limit && mask_same ? 0 : 1;
}
}  // namespace

int main() {
    std::mt19937 g(20261129U);
    const double limit = 1e-5;  // FP32 bodies vs the FP32 reference (double-accumulated means): order differences only
    int fail = 0;
    fail += run(1, 5120, g, limit);
    fail += run(5, 5120, g, limit);
    fail += run(3, 1000, g, limit);  // a width that is not a multiple of the block
    fail += run(63, 5120, g, limit);  // inline mask: one short of the mask width
    fail += run(64, 5120, g, limit);  // inline mask: full width, bit 63 set
    fail += run(65, 5120, g, limit);  // byte flags: row 64 active beyond the inline mask
    std::puts(fail == 0 ? "loop adapter device check PASS (limit 1e-5)" : "loop adapter device check FAIL");
    return fail == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
