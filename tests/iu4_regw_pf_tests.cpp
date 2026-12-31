#include "strix/hip/core/iu4_regw_pf.cuh"

#include <cassert>
#include <vector>

namespace rw = strix::core::f16_dense_tall::iu4a16::regw;

static_assert(rw::aligned_shape(16, 16, 128));
static_assert(!rw::aligned_shape(17, 256, 128));
static_assert(!rw::aligned_shape(128, 257, 128));
static_assert(!rw::aligned_shape(128, 256, 64));
static_assert(rw::panel_tiles(1024, 4096, 4096) == 8);
static_assert(rw::panel_tiles(4096, 4096, 4096) == 1);
static_assert(rw::panel_tiles(4096, 16384, 4096) == 6);

static void parity(unsigned m, unsigned n, unsigned k) {
    // Dyadic values make every product and sum exactly representable.
    const unsigned groups = k / 64;
    std::vector<float> x(m * k), xt(m * k), weight(n * k), scale(n * groups);
    std::vector<unsigned char> packed(n * k / 2);
    unsigned seed = 123;
    auto next = [&] { seed = seed * 1664525U + 1013904223U; return seed >> 28; };
    for (unsigned r = 0; r < m; ++r)
        for (unsigned t = 0; t < k; ++t)
            xt[(t / 64 * m + r) * 64 + t % 64] = x[r * k + t] = (float(next()) - 8) / 4;
    for (auto& s : scale) s = (float(next()) + 1) / 16;
    for (unsigned p = 0; p < n * k; ++p) {
        const unsigned code = next();
        packed[p / 2] |= static_cast<unsigned char>(code << (4 * (p % 2)));
        weight[p] = float(int(code ^ 8) - 8) * scale[p / 64];
    }
    const unsigned mt = (m + 127) / 128, nt = (n + 255) / 256;
    std::vector<unsigned> seen(m * n);
    for (unsigned id = 0; id < mt * nt; ++id) {
        const auto tile = rw::PanelTile(id, mt, nt, rw::panel_tiles(m, n, k));
        for (unsigned wave = 0; wave < 8; ++wave)
        for (unsigned lane = 0; lane < 32; ++lane)
        for (unsigned i = 0; i < 4; ++i)
        for (unsigned j = 0; j < 4; ++j)
        for (unsigned z = 0; z < 8; ++z) {
            const unsigned r = tile.m * 128 + rw::fragment_row(wave, i) + 2 * z + lane / 16;
            const unsigned c = tile.n * 256 + rw::fragment_col(wave, j) + lane % 16;
            if (r >= m || c >= n) continue;
            ++seen[r * n + c];
            float ref = 0, got = 0;
            for (unsigned t = 0; t < k; ++t) ref += x[r * k + t] * weight[c * k + t];
            for (unsigned g = 0; g < groups; ++g)
            for (unsigned pair = 0; pair < 2; ++pair)
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned source = (lane / 16 == h ? lane : lane ^ 16) / 16;
                for (unsigned b = 0; b < 16; ++b) {
                    const unsigned offset = pair * 32 + source * 16 + b;
                    const unsigned group = c * groups + g;
                    const unsigned byte = packed[group * 32 + offset / 2];
                    const int code = int((byte >> (4 * (b % 2))) & 15);
                    got += xt[(g * m + r) * 64 + offset] * float(code < 8 ? code : code - 16) * scale[group];
                }
            }
            assert(ref == got);
        }
    }
    for (unsigned count : seen) assert(count == 1);
}

int main() {
    for (unsigned mt = 1; mt <= 19; ++mt)
    for (unsigned nt = 1; nt <= 11; ++nt)
    for (unsigned panel = 1; panel <= mt; ++panel) {
        std::vector<unsigned> seen(mt * nt);
        for (unsigned id = 0; id < mt * nt; ++id) {
            const auto t = rw::PanelTile(id, mt, nt, panel);
            assert(t.m < mt && t.n < nt);
            assert(++seen[t.m * nt + t.n] == 1);
        }
    }
    parity(128, 256, 64);
    parity(144, 272, 256);
    parity(131, 259, 128);
}
