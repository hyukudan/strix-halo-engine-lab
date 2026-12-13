#pragma once

#include "strix/weight/strixpack_cpu.hpp"

namespace strix::weight::sp::cpu_detail {

struct Operations {
    DecodeRows decode;
    ProjectRows project;
    ProjectBatch batch;
};

#if defined(STRIX_SP_X86_SIMD)
extern const Operations avx2[3], avx512[3];
#elif defined(STRIX_SP_NEON)
extern const Operations neon[3];
#endif

// One projection implementation per ISA. Pick the number of inputs outside
// the block decoder, so a single input carries no batch loop or extra storage.
template <auto One, auto Two, auto Three, auto Four>
constexpr Operations operations(DecodeRows decode) {
    return {decode,
            [](const Header& h, const std::uint8_t* w, std::size_t rows, std::size_t k, const float* x, float* y) {
                One(h, w, rows, k, &x, y);
            },
            [](const Header& h, const std::uint8_t* w, std::size_t rows, std::size_t k,
               std::span<const float* const> x, float* y) {
                while (x.size() >= 4) {
                    Four(h, w, rows, k, x.data(), y);
                    x = x.subspan(4);
                    y += 4 * rows;
                }
                if (x.size() == 3) Three(h, w, rows, k, x.data(), y);
                if (x.size() == 2) Two(h, w, rows, k, x.data(), y);
                if (x.size() == 1) One(h, w, rows, k, x.data(), y);
            }};
}

template <class S>
inline float level(const Header& h, unsigned code) {
    const auto mag = static_cast<float>(h.table[code % S::levels]);
    return code < S::levels ? mag : -mag;
}

}  // namespace strix::weight::sp::cpu_detail
