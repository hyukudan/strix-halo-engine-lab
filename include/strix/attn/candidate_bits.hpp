#pragma once
// Bit-packed candidate-block membership of the shared select family (src/attn_core/select_threshold.hpp writes and reads it, the
// index scorers read it). One bit per candidate block instead of one byte:
//   row r of a call with `max_count` positions and blocks of `block_size` positions holds
//   blocks(max_count, block_size) bits in row_words(...) 32-bit words, row-aligned (a word belongs to one row);
//   block b is bit b % 32 of word b / 32; the bits of the last word above the row's own block count are 0 once the
//   row was written.
// Writers: a word has exactly ONE writer (word ownership): the thread that owns word w builds all of its bits from
// per-block flags and stores the word once. No read-modify-write of a shared word, so no ordering between the block
// decisions of a row is needed. Rows never share a word, so the thread blocks of different rows do not meet either.
// Host and device (HIP / CUDA) share these statements; nothing here needs an SDK.
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_CAND_BITS_HD __host__ __device__ constexpr
#else
#define STRIX_CAND_BITS_HD constexpr
#endif

namespace strix::attn::candidate_bits {

using Word = std::uint32_t;
inline constexpr std::uint32_t kWordBits = 32;

// Candidate blocks of a row with `count` positions.
[[nodiscard]] constexpr std::uint64_t blocks(std::uint64_t count, std::uint32_t block_size) noexcept {
    return (count + block_size - 1U) / block_size;
}
// Words of one row holding `block_count` blocks (the row stride of a call: block_count from the call's max_count).
[[nodiscard]] constexpr std::uint64_t words(std::uint64_t block_count) noexcept { return (block_count + kWordBits - 1U) / kWordBits; }
[[nodiscard]] constexpr std::uint64_t row_words(std::uint64_t max_count, std::uint32_t block_size) noexcept {
    return words(blocks(max_count, block_size));
}

[[nodiscard]] STRIX_CAND_BITS_HD bool test(const Word* row, std::uint32_t block) {
    return ((row[block / kWordBits] >> (block % kWordBits)) & 1U) != 0U;
}

// Word w of a row of `block_count` blocks: bit j = member(w * 32 + j) for the blocks below block_count, 0 above.
template <class Member>
[[nodiscard]] STRIX_CAND_BITS_HD Word pack_word(std::uint32_t w, std::uint32_t block_count, Member&& member) {
    const std::uint32_t b0 = w * kWordBits;
    Word bits = 0;
    for (std::uint32_t j = 0; j < kWordBits && b0 + j < block_count; ++j) bits |= member(b0 + j) ? Word{1} << j : Word{0};
    return bits;
}
// Word w of a row whose `block_count` blocks are all members.
[[nodiscard]] STRIX_CAND_BITS_HD Word full_word(std::uint32_t w, std::uint32_t block_count) {
    const std::uint32_t b0 = w * kWordBits;
    if (b0 >= block_count) return 0U;
    const std::uint32_t n = block_count - b0;
    return n >= kWordBits ? ~Word{0} : (Word{1} << n) - 1U;
}

// ---- host conversions (the byte form: one byte per block, nonzero = member; wires and host references keep it) ----

// `rows` rows of `byte_stride` block bytes -> rows of words(byte_stride) words (`out` holds rows x that many words).
inline void pack_rows(const std::uint8_t* bytes, std::size_t rows, std::size_t byte_stride, Word* out) noexcept {
    const auto stride = static_cast<std::size_t>(words(byte_stride));
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t w = 0; w < stride; ++w)
            out[r * stride + w] = pack_word(static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(byte_stride),
                                            [&](std::uint32_t b) { return bytes[r * byte_stride + b] != 0U; });
}
// Rows of words(byte_stride) words -> `rows` rows of `byte_stride` block bytes (0 / 1). row_blocks(r): the blocks row r
// owns; the bytes at and above it are written 0 (no reader takes them: a row's readers stay below its own count).
template <class RowBlocks>
inline void unpack_rows(const Word* in, std::size_t rows, std::size_t byte_stride, RowBlocks&& row_blocks, std::uint8_t* bytes) {
    const auto stride = static_cast<std::size_t>(words(byte_stride));
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t own = row_blocks(r) < byte_stride ? static_cast<std::size_t>(row_blocks(r)) : byte_stride;
        for (std::size_t b = 0; b < byte_stride; ++b)
            bytes[r * byte_stride + b] = b < own && test(in + r * stride, static_cast<std::uint32_t>(b)) ? std::uint8_t{1} : std::uint8_t{0};
    }
}

}  // namespace strix::attn::candidate_bits
