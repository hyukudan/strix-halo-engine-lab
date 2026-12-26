#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::weight::fp8_palette {

// Each group stores 16 sign/mantissa bytes followed by three 32-bit index planes.
// Seven frequent exponents occupy nibbles of one register. Index seven escapes
// to row-ordered exponent nibbles. The intersection of the three planes
// already encodes the escape columns. A sparse prefix bounds the rank scan.
struct Block {
    std::uint8_t sm[16];
    std::uint32_t plane[3];
};
static_assert(sizeof(Block) == 28);

struct View {
    const Block* blocks;
    const std::uint32_t* offsets;
    const std::uint32_t* escapes;
    const std::uint32_t* prefixes;
    unsigned width, palette;
    static constexpr unsigned interval = 32;  // blocks per rank checkpoint

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    std::uint8_t decode(unsigned row, unsigned col) const {
        const auto& b = blocks[std::size_t(row) * (width / 32) + col / 32];
        const unsigned j = col % 32;
        const unsigned sm = (b.sm[j % 16] >> (j / 16 * 4)) & 15;
        const unsigned idx = ((b.plane[0] >> j) & 1) | (((b.plane[1] >> j) & 1) << 1)
                           | (((b.plane[2] >> j) & 1) << 2);
        unsigned exp = (palette >> (4 * idx)) & 15;
        if (idx == 7) {
            const unsigned group = col / 32, chunk = group / interval;
            unsigned rank = offsets[row];
            if (chunk) rank += prefixes[std::size_t(row) * ((width / 32 - 1) / interval) + chunk - 1];
            for (unsigned g = chunk * interval; g <= group; ++g) {
                const auto& prev = blocks[std::size_t(row) * (width / 32) + g];
                unsigned mask = prev.plane[0] & prev.plane[1] & prev.plane[2];
                if (g == group) mask &= (1U << j) - 1;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                rank += __popc(mask);
#else
                rank += std::popcount(mask);
#endif
            }
            exp = (escapes[rank / 8] >> (4 * (rank % 8))) & 15;
        }
        return static_cast<std::uint8_t>(((sm & 8) << 4) | (exp << 3) | (sm & 7));
    }
};

struct Image {
    std::vector<Block> blocks;
    std::vector<std::uint32_t> offsets, escapes, prefixes;
    unsigned width{}, palette{};
    View view() const { return {blocks.data(), offsets.data(), escapes.data(), prefixes.data(), width, palette}; }
    std::size_t bytes() const { return blocks.size() * sizeof(Block) + 4 * (offsets.size() + escapes.size() + prefixes.size() + 1); }
};

inline Image pack_matrix(std::span<const std::uint8_t> codes, unsigned rows, unsigned width) {
    if (!rows || !width || width % 32 || width > (1U << 28) || codes.size() != std::size_t(rows) * width)
        throw std::invalid_argument("invalid FP8 palette shape");
    std::array<std::size_t, 16> histogram{};
    for (auto c : codes) ++histogram[(c >> 3) & 15];
    std::array<unsigned, 16> index;
    index.fill(7);
    Image out;
    out.width = width;
    for (unsigned i = 0; i < 7; ++i) {
        auto best = std::max_element(histogram.begin(), histogram.end());
        if (!*best) break;
        unsigned exp = static_cast<unsigned>(best - histogram.begin());
        index[exp] = i;
        out.palette |= exp << (4 * i);
        *best = 0;
    }
    out.blocks.resize(codes.size() / 32);
    out.offsets.push_back(0);
    unsigned count = 0;
    for (std::size_t k = 0; k < codes.size(); ++k) {
        auto& b = out.blocks[k / 32];
        const unsigned c = codes[k], exp = (c >> 3) & 15, j = k % 32;
        b.sm[j % 16] |= static_cast<std::uint8_t>(((c & 7) | ((c >> 4) & 8)) << (4 * (j / 16)));
        for (unsigned p = 0; p < 3; ++p) b.plane[p] |= ((index[exp] >> p) & 1U) << j;
        const unsigned col = static_cast<unsigned>(k % width);
        if (col && col % (32 * View::interval) == 0) out.prefixes.push_back(count - out.offsets.back());
        if (index[exp] == 7) {
            if (count == UINT32_MAX) throw std::overflow_error("FP8 escape count");
            if (count % 8 == 0) out.escapes.push_back(0);
            out.escapes.back() |= exp << (4 * (count % 8));
            ++count;
        }
        if ((k + 1) % width == 0) out.offsets.push_back(count);
    }
    return out;
}

}  // namespace strix::weight::fp8_palette
