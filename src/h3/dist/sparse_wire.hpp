#pragma once
// Lossless transport for h3-attn-sparse-thr-v1. Query and key indices
// in this header are local to a block. Its cut is a multiple of 128.
#include "h3/dist/schedule.hpp"

#include <span>
#include <vector>

namespace strix::h3::dist::sparse_wire {

inline constexpr unsigned query_rows = 128U;
inline constexpr unsigned key_rows = 64U;
inline constexpr unsigned vector_lanes = 8U;
inline constexpr unsigned plane_vectors = key_rows * kHeadDim / vector_lanes;
inline constexpr unsigned tile_bytes = 2U * key_rows * kHeadDim * sizeof(std::uint16_t);

struct Block {
    unsigned rows, tiles, words, prefix;
    std::size_t centroid_bytes() const { return std::size_t{tiles} * kInner * sizeof(std::uint16_t); }
    std::size_t query_bytes() const { return std::size_t{prefix} * kInner * sizeof(std::uint16_t); }
    std::size_t result_bytes() const { return std::size_t{prefix} * kHeads * (kHeadDim + 2U) * sizeof(float); }
};

struct Geometry {
    Block block[2]{};
    std::size_t control_bytes = 0, mask_words = 0, capacity = 0;
    Geometry(const Split& split, unsigned prefix_rows);
};

struct Tile {
    unsigned head, row;
    bool operator==(const Tile&) const = default;
};

// An exchange always has the same length at both ends. Enumerate in
// (head, local key tile) order, excluding only explicitly returned rows.
// frame.tx and frame.rx count real tiles. Zero-fill the shorter send.
struct Frame {
    std::size_t first, tx, rx, bytes;
};
struct Request {
    std::vector<Tile> send, receive;
    std::vector<Frame> frames;
    void plan(const Geometry& g, unsigned own, std::span<const unsigned> local, std::span<const unsigned> peer);
};

#if defined(__HIPCC__) || defined(__CUDACC__)
#define H3_WIRE_HD __host__ __device__
#else
#define H3_WIRE_HD
#endif

// mask[t][h][word]. OR within a head, never across heads. A dense
// prefix is omitted only if the owner computes its entire partial.
H3_WIRE_HD inline unsigned request_word(const unsigned* mask, unsigned index, unsigned words,
                                       unsigned first_query_tile, unsigned query_tiles) {
    unsigned bits = 0;
    for (unsigned t = first_query_tile; t < query_tiles; ++t)
        bits |= mask[std::size_t{t} * kHeads * words + index];
    return bits;
}

// Each 32 KiB tile carries the head's 64 x 128 K, then 128 x 64 V^T.
// One vector is eight BF16 values. K has no storage past max_rows,
// V^T is padded through the end of the last tile. Never read a K tail.
struct Location {
    std::size_t vector;
    unsigned valid;
};
H3_WIRE_HD inline Location locate(Tile tile, unsigned v, unsigned rows, std::size_t pitch,
                                  std::size_t vt_start) {
    if (v < plane_vectors) {
        const unsigned row = tile.row + v / (kHeadDim / vector_lanes);
        const auto col = tile.head * (kHeadDim / vector_lanes) + v % (kHeadDim / vector_lanes);
        return {std::size_t{row} * (kInner / vector_lanes) + col, row < rows ? vector_lanes : 0U};
    }
    const unsigned i = v - plane_vectors;
    const unsigned row = tile.row + (i % (key_rows / vector_lanes)) * vector_lanes;
    const unsigned col = tile.head * kHeadDim + i / (key_rows / vector_lanes);
    const unsigned left = rows > row ? rows - row : 0U;
    return {vt_start + (std::size_t{col} * pitch + row) / vector_lanes, left < vector_lanes ? left : vector_lanes};
}

#undef H3_WIRE_HD

}  // namespace strix::h3::dist::sparse_wire
