// Serial-lane route projection (src/moe_core/route_serial_plan.hpp; CUDA bodies src/cuda/core/route_project_serial.cuh):
// - plan: form by rows / weight width / geometry, grids, refusals;
// - both forms replayed on the host thread by thread with the index maps the bodies use (staged_pair, tiled_slot,
//   tiled_group), staging included: every logit is stored exactly once and equals the one-lane chain of
//   include/strix/moe/route_project.hpp (RouteLaneDot<RouteAccFma, 1>::dot_ref) bit for bit, and the literal serial
//   loop v = fmaf(x[k], w[k], v) from +0 (the CUDA GLM router's chain), with FP16 weights widened exactly.
#include "moe_core/route_serial_plan.hpp"
#include "strix/moe/route_project.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
namespace mc = strix::moe_core;
using Dot = strix::moe::RouteLaneDot<strix::moe::RouteAccFma, 1>;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        if (failures < 16) std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Lcg {
    std::uint64_t s;
    std::uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 33U);
    }
    float uniform(float a) { return (static_cast<float>(next() % 2000001U) / 1000000.0F - 1.0F) * a; }
};

float widen(std::uint16_t h) { return strix::weight::ieee_half::decode(h); }

struct Case {
    std::size_t rows;
    unsigned experts, hidden;
    std::vector<float> x;
    std::vector<std::uint16_t> w;
};

Case make(std::size_t rows, unsigned experts, unsigned hidden, std::uint64_t seed) {
    Case c{rows, experts, hidden, std::vector<float>(rows * hidden), std::vector<std::uint16_t>(std::size_t(experts) * hidden)};
    Lcg g{seed};
    for (auto& v : c.x) v = g.uniform(3.0F);
    for (auto& v : c.w) {
        std::uint16_t h = 0;
        while (!strix::weight::ieee_half::encode_finite(g.uniform(0.08F), h)) {}
        v = h;
    }
    return c;
}

// Reference logits: the contract's one-lane chain, and the literal serial loop.
std::vector<float> reference(const Case& c, bool literal) {
    std::vector<float> z(c.rows * c.experts);
    std::vector<float> wf(c.hidden);
    for (unsigned e = 0; e < c.experts; ++e) {
        for (unsigned k = 0; k < c.hidden; ++k) wf[k] = widen(c.w[std::size_t(e) * c.hidden + k]);
        for (std::size_t r = 0; r < c.rows; ++r) {
            const float* xr = c.x.data() + r * c.hidden;
            if (literal) {
                float v = 0.0F;
                for (unsigned k = 0; k < c.hidden; ++k) v = std::fmaf(xr[k], wf[k], v);
                z[r * c.experts + e] = v;
            } else {
                z[r * c.experts + e] = Dot::dot_ref({xr, c.hidden}, {wf.data(), c.hidden});
            }
        }
    }
    return z;
}

// Host replay of route_serial_staged: block (bx, r), 128 threads, chunks of k columns staged as u32 weight pairs.
std::vector<float> replay_staged(const Case& c, std::vector<int>& stores) {
    using S = mc::RouteSerialStaged;
    constexpr unsigned C = S::k, E = S::experts, Wd = C / 2 + 1, Q = E * (C / 2) / S::threads;
    const auto p = mc::plan_route_serial(c.rows, c.experts, c.hidden, 2);
    std::vector<float> z(c.rows * c.experts, NAN);
    const std::size_t pairs = c.hidden / 2U;
    for (unsigned by = 0; by < p.grid_y; ++by)
        for (unsigned bx = 0; bx < p.grid_x; ++bx) {
            const unsigned e0 = bx * E;
            const std::uint16_t* rows = c.w.data() + std::size_t(e0) * c.hidden;  // pairs as two halves
            const float* xr = c.x.data() + std::size_t(by) * c.hidden;
            std::vector<std::uint16_t> sw(E * Wd * 2);
            std::vector<float> sx(C), v(S::threads, 0.0F);
            for (unsigned ch = 0; ch < c.hidden; ch += C) {
                for (unsigned t = 0; t < S::threads; ++t) {
                    for (unsigned q = 0; q < Q; ++q) {
                        const auto s = mc::staged_pair(t, q);
                        const std::size_t src = 2 * (std::size_t(s.major) * pairs + ch / 2 + s.column);
                        sw[2 * (s.major * Wd + s.column)] = rows[src];
                        sw[2 * (s.major * Wd + s.column) + 1] = rows[src + 1];
                    }
                    for (unsigned i = 0; i < C / S::threads; ++i) sx[t + S::threads * i] = xr[ch + t + S::threads * i];
                }
                for (unsigned t = 0; t < E; ++t)
                    for (unsigned k = 0; k < C; ++k)
                        v[t] = strix::moe::RouteAccFma::step(v[t], widen(sw[2 * t * Wd + k]), sx[k]);
            }
            for (unsigned t = 0; t < E; ++t) {
                z[std::size_t(by) * c.experts + e0 + t] = v[t];
                ++stores[std::size_t(by) * c.experts + e0 + t];
            }
        }
    return z;
}

// Host replay of route_serial_tiled: block (row tile, expert tile), 256 threads, k-column chunks staged as floats.
std::vector<float> replay_tiled(const Case& c, std::vector<int>& stores) {
    using T = mc::RouteSerialTiled;
    const auto p = mc::plan_route_serial(c.rows, c.experts, c.hidden, 2);
    std::vector<float> z(c.rows * c.experts, NAN);
    for (unsigned by = 0; by < p.grid_y; ++by)
        for (unsigned bx = 0; bx < p.grid_x; ++bx) {
            const std::size_t r0 = std::size_t(bx) * T::rows;
            const unsigned e0 = by * T::experts;
            std::vector<float> xs(T::k * T::x_stride, NAN), ws(T::k * T::w_stride, NAN);
            std::vector<float> acc(T::threads * 16, 0.0F);
            for (unsigned ch = 0; ch < c.hidden; ch += T::k) {
                for (unsigned t = 0; t < T::threads; ++t) {
                    for (unsigned q = 0; q < T::x_per_thread; ++q) {
                        const auto s = mc::tiled_slot(t, q);
                        const std::size_t r = r0 + s.major;
                        xs[s.column * T::x_stride + s.major] = r < c.rows ? c.x[r * c.hidden + ch + s.column] : 0.0F;
                    }
                    for (unsigned q = 0; q < T::w_per_thread; ++q) {
                        const auto s = mc::tiled_slot(t, q);
                        const unsigned e = e0 + s.major;
                        ws[s.column * T::w_stride + s.major] =
                            e < c.experts ? widen(c.w[std::size_t(e) * c.hidden + ch + s.column]) : 0.0F;
                    }
                }
                for (unsigned t = 0; t < T::threads; ++t) {
                    const auto g = mc::tiled_group(t);
                    for (unsigned k = 0; k < T::k; ++k)
                        for (unsigned i = 0; i < 4; ++i)
                            for (unsigned j = 0; j < 4; ++j) {
                                float& a = acc[t * 16 + i * 4 + j];
                                a = strix::moe::RouteAccFma::step(a, ws[k * T::w_stride + g.gx * 4 + j],
                                                                  xs[k * T::x_stride + g.gy * 4 + i]);
                            }
                }
            }
            for (unsigned t = 0; t < T::threads; ++t) {
                const auto g = mc::tiled_group(t);
                for (unsigned i = 0; i < 4; ++i)
                    for (unsigned j = 0; j < 4; ++j) {
                        const std::size_t r = r0 + g.gy * 4 + i;
                        const unsigned e = e0 + g.gx * 4 + j;
                        if (r < c.rows && e < c.experts) {
                            z[r * c.experts + e] = acc[t * 16 + i * 4 + j];
                            ++stores[r * c.experts + e];
                        }
                    }
            }
        }
    return z;
}

void compare(const Case& c, mc::RouteSerialForm form, const char* what) {
    std::vector<int> stores(c.rows * c.experts, 0);
    const auto z = form == mc::RouteSerialForm::staged ? replay_staged(c, stores) : replay_tiled(c, stores);
    const auto ref = reference(c, false), lit = reference(c, true);
    unsigned diff = 0, lit_diff = 0, once = 0;
    for (std::size_t i = 0; i < z.size(); ++i) {
        diff += std::bit_cast<std::uint32_t>(z[i]) != std::bit_cast<std::uint32_t>(ref[i]);
        lit_diff += std::bit_cast<std::uint32_t>(ref[i]) != std::bit_cast<std::uint32_t>(lit[i]);
        once += stores[i] == 1;
    }
    std::printf("%s rows %zu experts %u hidden %u: logits %zu, stored once %u, differ from the chain %u, chain vs literal %u\n",
                what, c.rows, c.experts, c.hidden, z.size(), once, diff, lit_diff);
    check(once == z.size(), "every logit stored exactly once");
    check(diff == 0, "replay == RouteLaneDot<RouteAccFma, 1>");
    check(lit_diff == 0, "one-lane chain == literal fmaf loop");
}

void plan_tests() {
    using F = mc::RouteSerialForm;
    const auto d = mc::plan_route_serial(1, 288, 4096, 2);
    check(d.form == F::staged && d.grid_x == 9 && d.grid_y == 1 && d.threads == 128, "decode row: staged (9, 1) x 128");
    const auto v = mc::plan_route_serial(4, 288, 4096, 2);
    check(v.form == F::staged && v.grid_y == 4, "verify rows 4: staged");
    const auto f = mc::plan_route_serial(5, 288, 4096, 2);
    check(f.form == F::tiled && f.grid_x == 1 && f.grid_y == 5 && f.threads == 256, "rows 5: tiled (1, 5) x 256");
    const auto p = mc::plan_route_serial(8192, 288, 4096, 2);
    check(p.form == F::tiled && p.grid_x == 128 && p.grid_y == 5, "prefill tile 8192: tiled (128, 5)");
    check(mc::plan_route_serial(4, 288, 4096, 4).form == F::tiled, "FP32 weights: tiled at any rows");
    check(mc::plan_route_serial(4, 280, 4096, 2).form == F::tiled, "experts not a multiple of 32: tiled");
    check(!mc::plan_route_serial(0, 288, 4096, 2).valid(), "no rows: refused");
    check(!mc::plan_route_serial(64, 288, 4080, 2).valid(), "hidden not a multiple of 32: refused");
    check(!mc::plan_route_serial(64, 288, 4096, 1).valid(), "8-bit weights: refused");
    check(!mc::plan_route_serial(64, 288, 4096, 2, 0x7fffffffU, 4).valid(), "grid y over the limit: refused");
    // every thread of a tiled block owns a distinct 4 x 4 group, and the warp shape is 8 expert x 4 row groups
    std::vector<int> owner(mc::RouteSerialTiled::groups_x * mc::RouteSerialTiled::groups_y, 0);
    for (unsigned t = 0; t < mc::RouteSerialTiled::threads; ++t) {
        const auto g = mc::tiled_group(t);
        ++owner[g.gy * mc::RouteSerialTiled::groups_x + g.gx];
    }
    bool distinct = true;
    for (int o : owner) distinct = distinct && o == 1;
    check(distinct, "tiled groups: a bijection of threads onto 4 x 4 groups");
}

}  // namespace

int main() {
    plan_tests();
    compare(make(1, 288, 4096, 11), mc::RouteSerialForm::staged, "staged");
    compare(make(4, 288, 4096, 12), mc::RouteSerialForm::staged, "staged");
    compare(make(5, 288, 4096, 13), mc::RouteSerialForm::tiled, "tiled");
    compare(make(131, 288, 4096, 14), mc::RouteSerialForm::tiled, "tiled");
    compare(make(70, 100, 96, 15), mc::RouteSerialForm::tiled, "tiled");
    if (failures) {
        std::fprintf(stderr, "route_serial_plan_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("route_serial_plan_tests: PASS");
    return 0;
}
