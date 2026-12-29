#include "strix/hip/core/dsa_select_rows.cuh"
#include "strix/hip/core/dsa_index_select.cuh"

#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace dsa = strix::hip::core::dsa;
static_assert(dsa::top == dsa::rows::k);

int main() {
    std::mt19937 rng(93);
    if (dsa::rows::select_cpu(nullptr, dsa::top, nullptr)) return 1;
    for (unsigned n : {2049U, 4096U, 16384U, 16385U, 32768U, 131073U}) {
        std::vector<float> data(n + 5, 1.e20f);
        std::vector<unsigned> ref(n);
        for (unsigned mode = 0; mode < 6; ++mode) {
            float *p = data.data() + (mode & 1);
            for (unsigned i = 0; i < n; ++i) {
                switch (mode) {
                case 0: p[i] = float(int(rng() % 1000000) - 500000); break;
                case 1: p[i] = float(int(rng() % 7) - 3); break;
                case 2: p[i] = i % 2 ? -0.f : 0.f; break;
                case 3: p[i] = 1.f + float(rng() % 8192) * 0x1p-23f; break;
                case 4: p[i] = i >= n - 997 ? 2.f : 1.f; break;
                default: p[i] = -float(n - i); break;
                }
            }
            std::iota(ref.begin(), ref.end(), 0U);
            std::stable_sort(ref.begin(), ref.end(), [p](unsigned a, unsigned b) { return p[a] > p[b]; });
            std::sort(ref.begin(), ref.begin() + dsa::top);
            std::array<unsigned, dsa::top> got{}, old{};
            if (dsa::rows::select_cpu(p, n, got.data()) != dsa::top ||
                dsa::select_cpu(p, n, old.data()) != dsa::top ||
                got != old || !std::equal(got.begin(), got.end(), ref.begin())) {
                std::fprintf(stderr, "DSA mismatch n=%u mode=%u\n", n, mode);
                return 1;
            }
        }
    }
}
