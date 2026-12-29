#include "strix/models/magi2/magi2_dit_ops.hpp"
#include <cassert>
#include <vector>

using namespace strix::magi2::dit_ops;

static void mixing() {
    float logits[24]{}, bias[24]{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            logits[8 + i * 4 + j] = j > i ? -12.f : 0.f;
    bias[4] = logf(3.f);
    Mix m{};
    Prepare{logits, bias, &m}(0);
    // Asymmetric, deliberately slow convergence. Double-precision oracle
    // after 20 column/row pairs, before rounding to BF16.
    assert(m.res[4] == bf(.0627120129f) && m.res[3] == bf(.0168501294f));
    assert(m.post[0] == 1.5f && m.pre[0] == .5f);
    std::vector<float> x(wide), y(width);
    for (size_t j = 0; j < 4; ++j)
        x[j * width] = float(j + 1);
    Streams{x.data(), y.data(), &m, false}(0);
    assert(y[0] == 5);
    Streams{x.data(), y.data(), &m, true}(0);
    assert(x[0] == bf(m.res[0] + 2 * m.res[1] + 3 * m.res[2] + 4 * m.res[3] + 7.5f));
    assert(x[width] == bf(m.res[4] + 2 * m.res[5] + 3 * m.res[6] + 4 * m.res[7] + 5));
}

static void projection() {
    unsigned mod[] = {2, 0, 1};
    float x[] = {1, 2, 3, 4, 5, 6}, w[] = {1, 0, 0, 1, 1, 1}, out[6]{};
    for (size_t t = 0; t < 3; ++t)
        Project{{w, mod}, x, out, 2, 1}(t);
    assert(out[0] == 3 && out[1] == 3 && out[2] == 6);
    Norm{{w, mod}, x, out, 2}(1);
    assert(out[2] == bf(3.f / sqrtf(12.5f + 1e-6f)) && out[3] == 0);
}

static void final_rows() {
    unsigned mod[] = {0, 1, 2};
    std::vector<float> input(3 * wide, 1), v(48 * wide), a(64 * wide), out(192, -1);
    v[47 * wide] = 2;
    a[63 * wide] = 3;
    Final f{mod, input.data(), v.data(), a.data(), out.data()};
    for (size_t i = 0; i < 192; ++i)
        f(i);
    assert(out[47] == 2 && out[48] == 0 && out[127] == 3 && out[128] == 0);
}

static void attention() {
    std::vector<float> x(2 * packed), y(2 * q_width), gate(2 * queries);
    float rope[dim]{}, q[dim]{}, k[dim]{}, sinks[queries]{};
    rope[0] = 1;
    q[0] = 2;
    k[0] = 3;
    x[0] = x[q_width] = 1;
    x[q_width + kv_width] = 9;
    Rotate rotate{x.data(), {q}, {k}, rope};
    rotate(0);
    rotate(queries);
    float scale = 1.f / sqrtf(1.f / 128 + 1e-6f);
    assert(x[0] == 0 && x[64] == bf(2 * scale) && x[q_width + 64] == bf(3 * scale));
    assert(x[q_width + kv_width] == 9);
    for (size_t t = 0; t < 2; ++t)
        for (size_t g = 0; g < groups; ++g)
            x[t * packed + q_width + kv_width + g * dim] = float(4 * (g + 1) + 4 * t);
    sinks[8] = logf(2);
    gate[8] = logf(3);
    Attend run{x.data(), sinks, gate.data(), y.data(), 2};
    for (size_t i = 0; i < 2 * queries * 4; ++i)
        run(i);
    assert(y[0] == 2);       // large rotated score selects first value
    assert(y[7 * dim] == 2); // (4+8)/(1+1+1) times half
    assert(y[8 * dim] == 3.75f);
    assert(y[(2 * queries - 1) * dim] == bf(bf(34.f * 2 / 3) * .5f));
}

static void routing() {
    std::vector<float> x(2 * 8192), w(4096 * 512), bias(4096), p(32 * 8);
    std::vector<unsigned> ids(32 * 8);
    x[8192 + 15 * 512] = 1;
    w[4095 * 512] = logf(3);
    bias[4094] = 1;
    Route route{x.data(), w.data(), bias.data(), ids.data(), p.data(), 2};
    for (size_t i = 0; i < 32; ++i) {
        route(i);
        float sum = 0;
        for (size_t j = 0; j < 8; ++j)
            sum += p[i * 8 + j];
        assert(fabsf(sum - 5.16f) < 1e-5f);
    }
    assert(ids[0] == 0 && ids[7] == 7 && ids[30 * 8] == 254 && ids[30 * 8 + 1] == 0);
    assert(ids[248] == 254 && ids[249] == 255 && ids[250] == 0);
    assert(fabsf(p[249] / p[248] - 1.5f) < 1e-6f);
}

int main() {
    mixing();
    projection();
    final_rows();
    attention();
    routing();
}
