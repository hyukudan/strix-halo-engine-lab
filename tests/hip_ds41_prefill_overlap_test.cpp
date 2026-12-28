#include "strix/ds41_attention.hpp"
#include <array>
#include <bit>
#include <stdexcept>

namespace {
namespace attn = strix::ds41::attn;
using Row = attn::RopeRow;
constexpr auto pairs = attn::kRopePairs;
void check(const Row& reference, const attn::RopeRows::Rotation& rotation) {
    for (unsigned i = 0; i < pairs; ++i) {
        float c, s;
        rotation.pair(i, c, s);
        if (std::bit_cast<unsigned>(c) != std::bit_cast<unsigned>(reference.c[i]) ||
            std::bit_cast<unsigned>(s) != std::bit_cast<unsigned>(reference.s[i]))
            throw std::runtime_error("rotary coefficient mismatch");
    }
}
}

int main() {
    constexpr std::array<std::uint64_t, 9> pos{0, 1, 8191, 8192, 65535, 65536, 1048575, 0, 513};
    for (unsigned mode = 0; mode < 3; ++mode) {
        const auto f = strix::attn::RopeFreqs32::make(mode ? attn::kCompressedTheta : attn::kWindowTheta,
                                                      mode ? &attn::kCompressedYarn : nullptr);
        const attn::RopeRows view(pos.data(), &f, mode == 2);
        for (std::size_t r = 0; r < pos.size(); ++r) {
            Row reference{};
            strix::attn::hybrid_rope_row(mode == 2 ? pos[r] / 2 * 2 : pos[r],
                mode ? attn::kCompressedTheta : attn::kWindowTheta,
                mode ? &attn::kCompressedYarn : nullptr, reference.c, reference.s);
            check(reference, (view + r)[0]);
            check(reference, attn::RopeRows(&reference)[0]);
        }
    }
}
