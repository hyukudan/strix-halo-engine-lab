// Strix pack (SP2 / SP3) operand of the grouped expert family's streamed body (microscaled_r1.hpp stream_rows): the
// format is data, the body is the same. `SpOperand<Bits>` carries the row addresses and the per-tensor table and base;
// the chunk load and decode below are the overloads the body's `load_chunk<Operand>` / `decode_chunk` calls pick for
// it (the NVFP4 / MXFP8 bodies are not touched). A lane chunk is 32 columns: three plain loads (two low-plane words, one
// sign word, one scale byte), the 4 scaled magnitudes built once per chunk from the tensor table (uniform: scalar
// registers), FMAs in ascending K. Weight values come from expert_sp_chunk.hpp, whose host test is bit-exact against
// the reference decoder.
#pragma once

#include "moe_core/expert_sp_chunk.hpp"
#include "moe_core/microscaled_r1.hpp"

namespace strix::moe_core::microscaled_r1 {

template <unsigned Bits>
struct SpOperand : SpTensorView<Bits> {
    using Trait = ExpertSpChunk<Bits>;
    static constexpr unsigned kLaneValues = Trait::kColumns;
    static constexpr unsigned kSpBits = Bits;

    struct Tile16Address {
        const std::uint8_t* row;  // superblocks of the row, row start
    };

    // The PackedMatrix of an SP expert matrix: `codes` = the tensor blob (16-byte header, then the 4-byte aligned
    // payload), `columns` the logical columns (a multiple of 128). block_scales is unused.
    __host__ __device__ static SpOperand from_matrix(const packed::PackedMatrix& matrix) {
        SpOperand o;
        static_cast<SpTensorView<Bits>&>(o) = SpTensorView<Bits>::from_blob(matrix.codes, matrix.columns);
        return o;
    }
    __host__ __device__ Tile16Address tile16_address(std::size_t row, std::size_t k) const {
        return {this->block(row, k)};
    }
};

template <class Operand>
inline constexpr bool kIsSpOperand = requires { Operand::kSpBits; };

namespace detail {

template <unsigned Bits, unsigned Outputs>
struct LaneChunk<SpOperand<Bits>, Outputs> {
    typename ExpertSpChunk<Bits>::Chunk c[Outputs];
};

template <class Operand, unsigned Outputs>
    requires kIsSpOperand<Operand>
__device__ __forceinline__ void load_chunk(const typename Operand::Tile16Address (&rows)[Outputs], unsigned k,
                                           LaneChunk<Operand, Outputs>& chunk) {
    using Trait = typename Operand::Trait;
    const unsigned g = (k / Trait::kColumns) % Trait::kGroupsPerBlock;
    const unsigned block = (k / 128U) * Trait::Storage::bytes;
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) chunk.c[i] = Trait::load(rows[i].row + block, g);
}

template <unsigned Bits, unsigned Outputs, class Input>
__device__ __forceinline__ void decode_chunk(const SpOperand<Bits>& weights, LaneChunk<SpOperand<Bits>, Outputs>& chunk,
                                             Input input, unsigned k, float (&out)[Outputs]) {
    using Trait = ExpertSpChunk<Bits>;
    // The activations of the chunk are read once; each output then decodes its chunk against them, four weights per
    // table permute (Trait::quad, the same values as Trait::value), every accumulator in ascending K.
    InputQuad x[Trait::kColumns / 4U];
#pragma unroll
    for (unsigned quad = 0; quad < Trait::kColumns / 4U; ++quad) x[quad] = load_inputs(input, k + quad * 4U);
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) {
        const float scale = Trait::scale_value(chunk.c[i].scale, weights.base);
        const float neg32 = -32.0F * scale;
#pragma unroll
        for (unsigned quad = 0; quad < Trait::kColumns / 4U; ++quad) {
            float w[4];
            Trait::quad(chunk.c[i], weights.perm, scale, neg32, quad, w);
#pragma unroll
            for (unsigned t = 0; t < 4U; ++t) out[i] = __fmaf_rn(w[t], x[quad][t], out[i]);
        }
    }
}

}  // namespace detail
}  // namespace strix::moe_core::microscaled_r1
