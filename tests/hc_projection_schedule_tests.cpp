// Shared CUDA HC projection schedule (src/cuda/core/hc_projection.cuh): the kernel's steps replayed thread by
// thread between its barriers (grid (mixes, rows), Lanes threads, W-column stages, last-arrival finish) must give
// the scalar oracle's bits: NormalizedProjection::project_row (squares tree, f = x * rr, blocked dots + tree),
// mix_final_packed (R6) and packed_dot (collapse). Also: one serial chain over the whole row (the order this
// schedule replaces in the GLM CUDA producer) is a different identity on these inputs.
#include "cuda/core/hc_projection.cuh"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {
namespace hc = strix::core::hc;
using Form = hc::PackedForm<hc::DeclaredArithmetic, hc::PackedInput::projected, 20>;

int failures = 0;

void same(float actual, float expected, const char* what, unsigned row, unsigned index) {
    if (std::bit_cast<std::uint32_t>(actual) != std::bit_cast<std::uint32_t>(expected)) {
        if (failures < 8)
            std::fprintf(stderr, "%s row %u [%u]: %a != %a\n", what, row, index, static_cast<double>(actual),
                         static_cast<double>(expected));
        ++failures;
    }
}

struct Lcg {
    std::uint64_t s;
    float next(float lo, float hi) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const float u = static_cast<float>(static_cast<std::uint32_t>(s >> 40)) / 16777216.0F;
        return lo + (hi - lo) * u;
    }
};

template <class P, unsigned W>
unsigned check(unsigned rows, std::uint64_t seed) {
    using K = strix::cuda::hc::PackedProjection<P, Form, W>;
    constexpr unsigned C = P::columns, M = Form::mixes, H = K::hidden;
    constexpr float eps = 1.0e-6F, norm_eps = 1.0e-5F;
    Lcg g{seed};
    std::vector<float> x(static_cast<std::size_t>(rows) * C), fn(static_cast<std::size_t>(M) * C), scale(3), base(M);
    for (unsigned r = 0; r < rows; ++r) {
        const float magnitude = r % 3 == 0 ? 0.01F : (r % 3 == 1 ? 1.0F : 40.0F);  // small, unit and large rows
        for (unsigned i = 0; i < C; ++i) x[static_cast<std::size_t>(r) * C + i] = g.next(-magnitude, magnitude);
    }
    for (float& v : fn) v = g.next(-0.05F, 0.05F);
    for (float& v : scale) v = g.next(0.2F, 2.0F);
    for (float& v : base) v = g.next(-1.0F, 1.0F);

    unsigned serial_differs = 0;
    auto sh = std::make_unique<typename K::Shared>();
    std::vector<float> f(C), z_ref(M), z(M), acc(P::lanes);
    for (unsigned r = 0; r < rows; ++r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * C;
        // Oracle.
        P::template project_row<hc::DeclaredArithmetic>(xr, fn.data(), M, norm_eps, f.data(), z_ref.data());
        float m_ref[M];
        hc::mix_final_packed<Form>(z_ref.data(), scale.data(), base.data(), eps, m_ref);
        // Schedule: every block (o, r) of the grid, its threads in order between the kernel's barriers.
        for (unsigned o = 0; o < M; ++o) {
            for (unsigned l = 0; l < P::lanes; ++l) K::squares(*sh, xr, l);
            for (unsigned h = P::lanes / 2; h > 0; h >>= 1U)
                for (unsigned l = 0; l < P::lanes; ++l) K::tree_level(*sh, l, h);
            const float rr = K::rstd(*sh, norm_eps);
            if (o == 0)
                for (unsigned i = 0; i < C; ++i) same(P::normalized(xr[i], rr), f[i], "f", r, i);
            const float* w = fn.data() + static_cast<std::size_t>(o) * C;
            for (unsigned l = 0; l < P::lanes; ++l) acc[l] = 0.0F;
            for (unsigned c = 0; c < P::block; c += W) {
                for (unsigned l = 0; l < P::lanes; ++l) K::stage(*sh, xr, w, rr, c, l);
                for (unsigned l = 0; l < P::lanes; ++l) acc[l] = K::chain(*sh, l, acc[l]);
            }
            for (unsigned l = 0; l < P::lanes; ++l) K::partial(*sh, l, acc[l]);
            for (unsigned h = P::blocks / 2; h > 0; h >>= 1U)
                for (unsigned l = 0; l < P::lanes; ++l) K::tree_level(*sh, l, h);
            z[o] = sh->s[0];
            same(z[o], z_ref[o], "z", r, o);
            // The replaced order: one ascending chain over the whole normalized row.
            float serial = 0.0F;
            for (unsigned i = 0; i < C; ++i) serial = hc::projection_fma(f[i], w[i], serial);
            if (std::bit_cast<std::uint32_t>(serial) != std::bit_cast<std::uint32_t>(z_ref[o])) ++serial_differs;
        }
        // Last arrival: finish on lane 0, then the collapse by every lane.
        K::finish(sh->m, z.data(), scale.data(), base.data(), eps);
        for (unsigned k = 0; k < M; ++k) same(sh->m[k], m_ref[k], "mix", r, k);
        for (unsigned d = 0; d < H; ++d) same(K::collapse(sh->m, xr, d), hc::packed_dot(m_ref, xr, d, H), "collapse", r, d);
    }
    return serial_differs;
}

}  // namespace

int main() {
    // GLM-5.3 Flash R1b geometry: 4 x 4096 columns, 256 lanes, 64 blocks of 256, stages of 64 columns.
    const unsigned glm_serial = check<hc::NormalizedProjection<256, 256, 64>, 64>(5, 0x51u);
    // A second geometry: 1024 columns, 32 lanes, 8 blocks of 128, stages of 32 and of the whole block.
    const unsigned small_serial = check<hc::NormalizedProjection<32, 128, 8>, 32>(4, 0x77u);
    check<hc::NormalizedProjection<32, 128, 8>, 128>(3, 0x99u);
    if (glm_serial == 0) {
        std::fprintf(stderr, "the serial whole-row chain matched every blocked mix: the inputs do not separate the orders\n");
        ++failures;
    }
    if (failures != 0) {
        std::fprintf(stderr, "hc_projection_schedule_tests: %d mismatches\n", failures);
        return 1;
    }
    std::printf("hc_projection_schedule_tests: PASS (schedule == oracle bitwise; serial chain differs in %u/%u GLM mixes, %u/%u small)\n",
                glm_serial, 5U * 24U, small_serial, 4U * 24U);
    return 0;
}
