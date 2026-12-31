#pragma once

#include "strix/moe/var16_tile_plan.hpp"
#include <cstddef>
#include <cstdint>

namespace strix::moe::var16 {

// One per stream. Separate cursors let down reuse the up list without a reset.
struct Queue {
    unsigned size, up, down;
};

static __global__ void build_queue(Queue *q, Tile *tiles, const unsigned *offsets, unsigned experts) {
    if (threadIdx.x == 0) *q = {};
    __syncthreads();
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) {
        const unsigned end = offsets[e + 1];
        for (unsigned first = offsets[e]; first < end;) {
            const Tile tile = next(e, first, end);
            tiles[atomicAdd(&q->size, 1U)] = tile;
            first += tile.rows;
        }
    }
}

// Eight wave32s each own 16 output columns. Share the decoded K32 panel
// across every live row fragment before advancing to the next K block.
template<bool Up, class Ops>
__global__ __launch_bounds__(256) void b17_persistent(
    Queue *q, const Tile *tiles, const std::uint8_t *weights, const _Float16 *x,
    void *out, unsigned k, unsigned n, float clamp) {
    constexpr unsigned pitch = 40;
    __shared__ unsigned claim;
    alignas(16) __shared__ _Float16 a[max_rows][pitch];
    alignas(16) __shared__ _Float16 b[128][pitch];
    const unsigned tid = threadIdx.x;
    const unsigned col = (tid >> 5) * 16 + (tid & 15);
    const unsigned panels = n / 128;
    for (;;) {
        if (tid == 0) claim = atomicAdd(Up ? &q->up : &q->down, 1U);
        __syncthreads();
        const unsigned job = claim;
        if (job / panels >= q->size) return;
        const Tile tile = tiles[job / panels];
        const unsigned base = job % panels * 128;
        const unsigned nf = tile.fragments();
        typename Ops::Acc acc[max_rows / fragment] = {};
        const auto row = std::size_t(tile.expert) * n + base + tid / 2;
        const auto *w = weights + row * (k / 32) * 17;
        for (unsigned p = 0; p < k; p += 32, w += 17) {
            for (unsigned r = tid / 8; r < nf * fragment; r += 32) {
                const unsigned c = tid % 8 * 4;
                *reinterpret_cast<uint2 *>(&a[r][c]) = r < tile.rows
                    ? *reinterpret_cast<const uint2 *>(x + std::size_t(tile.first + r) * k + p + c)
                    : make_uint2(0, 0);
            }
            Ops::decode(w, tid & 1, b[tid / 2]);
            __syncthreads();
            const auto lo = Ops::load(b[col]);
            const auto hi = Ops::load(b[col] + 16);
#pragma unroll
            for (unsigned f = 0; f < max_rows / fragment; ++f) {
                if (f >= nf) break;
                const auto *src = a[f * fragment + (tid & 15)];
                acc[f] = Ops::mma(Ops::load(src), lo, acc[f]);
                acc[f] = Ops::mma(Ops::load(src + 16), hi, acc[f]);
            }
            __syncthreads();
        }
#pragma unroll
        for (unsigned f = 0; f < max_rows / fragment; ++f) {
            if (f >= nf) break;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned r = f * fragment + 2 * i + ((tid >> 4) & 1);
                if (r < tile.rows)
                    Ops::template store<Up>(out, std::size_t(tile.first + r) * n + base + col,
                                             acc[f][i], clamp);
            }
        }
        __syncthreads();
    }
}

} // namespace strix::moe::var16
