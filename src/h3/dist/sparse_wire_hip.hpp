#pragma once
// The shared pointwise launcher visits one union word or one 16-byte vector.
#include "core/pointwise.hpp"
#include "h3/dist/sparse_wire.hpp"

namespace strix::h3::dist::sparse_wire {

struct Union {
    const unsigned* mask;
    unsigned* request;
    unsigned words, first, end;

    __device__ void operator()(std::size_t index) const {
        request[index] = index < kHeads * words
            ? request_word(mask, static_cast<unsigned>(index), words, first, end) : 0U;
    }
};

using Vector = std::uint16_t __attribute__((ext_vector_type(8)));
static_assert(sizeof(Vector) == 16);

template <bool Pack>
struct Copy {
    const Vector* src;
    Vector* dst;
    const Tile* map;
    unsigned rows;
    std::size_t pitch, vt_start;

    __device__ void operator()(std::size_t index) const {
        const auto tile = map[index / (2U * plane_vectors)];
        const unsigned v = static_cast<unsigned>(index % (2U * plane_vectors));
        const auto at = locate(tile, v, rows, pitch, vt_start);
        if constexpr (Pack) {
            Vector bits{};
            if (at.valid) bits = src[at.vector];
            if (at.valid < vector_lanes) {
#pragma unroll
                for (unsigned i = 0; i < vector_lanes; ++i)
                    if (i >= at.valid) bits[i] = 0;
            }
            dst[index] = bits;
        } else if (at.valid) {
            dst[at.vector] = src[index];
        }
    }
};

template <bool Pack>
inline hipError_t copy_tiles(const void* src, void* dst, const Split& split, unsigned block,
                             const Tile* map, std::size_t count, hipStream_t stream) {
    const Copy<Pack> copy{static_cast<const Vector*>(src), static_cast<Vector*>(dst), map, split.rows(block),
                          split.vt_pitch(), split.k_bytes() / sizeof(Vector)};
    return core::pointwise::elements(count * 2U * plane_vectors, copy, stream);
}

}  // namespace strix::h3::dist::sparse_wire
