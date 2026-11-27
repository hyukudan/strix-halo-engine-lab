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
struct SpOperand {
    using Trait = ExpertSpChunk<Bits>;
    static constexpr unsigned kLaneValues = Trait::kColumns;
    static constexpr unsigned kSpBits = Bits;

    struct Tile16Address {
        const std::uint8_t* row;  // superblocks of the row, row start
    };

    const std::uint8_t* payload{};  // after the 16-byte tensor header; 4-byte aligned
    std::uint64_t columns{};        // multiple of 128
    std::uint8_t table[8]{};        // header bytes 8..15
    int base{};                     // header byte 4 (signed)

    static SpOperand from_header(const std::uint8_t* header, const std::uint8_t* payload_bytes, std::uint64_t cols) {
        SpOperand o;
        o.payload = payload_bytes;
        o.columns = cols;
        for (unsigned i = 0; i < 8U; ++i) o.table[i] = header[8U + i];
        o.base = static_cast<std::int8_t>(header[4]);
        return o;
    }
    __host__ __device__ Tile16Address tile16_address(std::size_t row, std::size_t k) const {
        const std::uint64_t row_bytes = columns / 128U * Trait::Storage::bytes;
        return {payload + row * row_bytes + k / 128U * Trait::Storage::bytes};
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
    // The activations of the chunk are read once; each output then decodes its chunk against them (one output's
    // scaled magnitudes live at a time), every accumulator in ascending K.
    InputQuad x[Trait::kColumns / 4U];
#pragma unroll
    for (unsigned quad = 0; quad < Trait::kColumns / 4U; ++quad) x[quad] = load_inputs(input, k + quad * 4U);
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) {
        const auto scaled = Trait::scaled(weights.table, chunk.c[i].scale, weights.base);
#pragma unroll
        for (unsigned quad = 0; quad < Trait::kColumns / 4U; ++quad) {
#pragma unroll
            for (unsigned t = 0; t < 4U; ++t) {
                out[i] = __fmaf_rn(Trait::value(chunk.c[i], scaled, quad * 4U + t), x[quad][t], out[i]);
            }
        }
    }
}

}  // namespace detail
}  // namespace strix::moe_core::microscaled_r1
