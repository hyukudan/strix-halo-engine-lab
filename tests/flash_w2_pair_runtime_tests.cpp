#include <strix/models/nemochonk/flash_w2_pair_runtime.hpp>

namespace flash = strix::nemochonk::flash_w2_pair_sparse;
using W2 = flash::Binding;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Flash W2 runtime contract");
}

int main(int argc, char**) {
    flash::Runtime runtime;
    std::vector<std::uint8_t> src(W2::expert_bytes);
    for (std::size_t i = 0; i < src.size(); ++i)
        src[i] = std::uint8_t((i * 73 + i / 37) % 255);
    check(!runtime.view(1, 0).codes);
    const bool ready = runtime.prepare(7, src);
    if (argc > 1) {
        check(!ready && !runtime.view(1, 7).codes);
        return 0;
    }
    check(ready);
    check(!runtime.view(0, 7).codes && !runtime.view(2, 7).codes && !runtime.view(1, 8).codes);
    const auto p = runtime.view(1, 7);
    check(p.experts == 1 && p.codes && p.exponents == p.codes + W2::code_bytes);
    for (unsigned r = 0; r < flash::D; ++r) {
        for (std::size_t b = 0; b < W2::blocks; ++b) {
            const auto idx = r * W2::blocks + b;
            check(p.exponents[b * flash::D + r] == src[W2::code_bytes + idx]);
            for (unsigned k = 0; k < 32; ++k) {
                const auto raw = src[idx * 16 + k / 2];
                const auto packed = p.codes[(b * 16 + k % 16) * flash::D + r];
                check(((raw >> (4 * (k % 2))) & 15) == ((packed >> (4 * (k / 16))) & 15));
            }
        }
    }
    check(!runtime.prepare(7, {}) && !runtime.view(1, 7).codes);
    check(!runtime.prepare(flash::E, src));
    check(runtime.prepare(0, src));
    runtime.free();
    runtime.free();
    check(!runtime.view(1, 0).codes);
    src.back() = 255;
    check(!runtime.prepare(0, src) && !runtime.view(1, 0).codes);
}
