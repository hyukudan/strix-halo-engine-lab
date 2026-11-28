// Lane chunk of a Strix pack (SP2 / SP3) expert row: the format trait a grouped MoE consumer declares as data.
//
// One lane owns a 32-column group of a 128-element superblock (the width of the grouped family's lane chunk). In
// weight/host_lowbit.hpp's sp::Storage layout that group is three independent pieces, so a lane loads them with
// three plain loads and no repacking:
//   SP3: 8 B low plane (2 bits per code, two u32), 4 B sign plane (one u32), 1 scale byte   = 13 B per 32 weights
//   SP2: 8 B code plane (sign << 1 | index, two u32), 1 scale byte                         =  9 B per 32 weights
// The per-tensor table (4 magnitudes) and the tensor base are uniform across the lane and the wave, so a device
// consumer keeps the scaled table in scalar registers. Value of weight j of the group:
//   (sign ? -1 : 1) * table[index] * scale(scale byte, base)
// computed here exactly as the host reference does (one float product of the integer magnitude and the scale).
#pragma once

#include <cstdint>

#include "strix/weight/host_lowbit.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_EXPERT_SP_HD __host__ __device__ inline
#else
#define STRIX_EXPERT_SP_HD inline
#endif

namespace strix::moe_core {

template <unsigned Bits>
struct ExpertSpChunk {
    static_assert(Bits == 2U || Bits == 3U);
    using Storage = weight::sp::Storage<Bits>;
    static constexpr unsigned kColumns = 32;                      // weights per lane chunk
    static constexpr unsigned kGroupsPerBlock = Storage::groups;  // 4 chunks per superblock
    static constexpr unsigned kLowBytes = kColumns / 4U;          // 2 bits per weight
    static constexpr unsigned kSignBytes = Bits == 3U ? kColumns / 8U : 0U;
    static constexpr unsigned kChunkBytes = kLowBytes + kSignBytes + 1U;  // + the scale byte
    static constexpr unsigned kLevels = Storage::levels;                  // table entries (2 for SP2, 4 for SP3)

    struct Chunk {
        std::uint32_t low[2];  // weight j in word j / 16 at bit 2 * (j % 16)
        std::uint32_t sign;    // SP3: weight j at bit j (zero for SP2)
        std::uint32_t scale;   // scale byte
    };

    // Byte offsets of chunk g (0..3) of the superblock at `block`.
    STRIX_EXPERT_SP_HD static unsigned low_offset(unsigned g) { return g * kLowBytes; }
    STRIX_EXPERT_SP_HD static unsigned sign_offset(unsigned g) { return Storage::code_bytes - 16U + g * kSignBytes; }
    STRIX_EXPERT_SP_HD static unsigned scale_offset(unsigned g) { return Storage::scale_offset + g; }

    // Little-endian word at p; the payload of a tensor is 4-byte aligned (every plane offset is a multiple of 4).
    STRIX_EXPERT_SP_HD static std::uint32_t load_u32(const std::uint8_t* p) {
        std::uint32_t v;
        __builtin_memcpy(&v, __builtin_assume_aligned(p, 4), sizeof v);
        return v;
    }

    STRIX_EXPERT_SP_HD static Chunk load(const std::uint8_t* block, unsigned g) {
        Chunk c{};
        c.low[0] = load_u32(block + low_offset(g));
        c.low[1] = load_u32(block + low_offset(g) + 4U);
        if constexpr (Bits == 3U) c.sign = load_u32(block + sign_offset(g));
        c.scale = block[scale_offset(g)];
        return c;
    }

    // The scaled magnitudes of a chunk: table[i] * scale, built once per chunk and tensor.
    struct Scaled {
        float magnitude[kLevels];
    };

    STRIX_EXPERT_SP_HD static Scaled scaled(const std::uint8_t* table, std::uint32_t scale_byte, int base) {
        Scaled s{};
        const std::uint32_t bits = weight::sp::scale_bits(static_cast<std::uint8_t>(scale_byte), base);
        float scale = 0.0F;
        __builtin_memcpy(&scale, &bits, sizeof scale);
        for (unsigned i = 0; i < kLevels; ++i) s.magnitude[i] = static_cast<float>(table[i]) * scale;
        return s;
    }

    // Weight j (0..31) of the chunk. The magnitude is picked by selects on the two index bits (a run-time index into
    // the 4-entry array would go to scratch on a GPU); the product is the same float.
    STRIX_EXPERT_SP_HD static float value(const Chunk& c, const Scaled& s, unsigned j) {
        const unsigned low = (c.low[j / 16U] >> (2U * (j % 16U))) & 3U;
        if constexpr (Bits == 3U) {
            const float lo = (low & 1U) != 0U ? s.magnitude[1] : s.magnitude[0];
            const float hi = (low & 1U) != 0U ? s.magnitude[3] : s.magnitude[2];
            const float m = (low & 2U) != 0U ? hi : lo;
            return ((c.sign >> j) & 1U) != 0U ? -m : m;
        } else {
            const float m = (low & 1U) != 0U ? s.magnitude[1] : s.magnitude[0];
            return (low >> 1U) != 0U ? -m : m;
        }
    }

    // In-register decode (the device body). The signed level of a weight, offset by 32, is one byte of an 8-byte
    // per-tensor table: u = 32 + t for the positive levels, 32 - t for the negative ones (|t| <= 31, so 1 <= u <= 63),
    // picked by a byte permute whose selector byte is the weight's table index (code | sign << 2 for SP3, the 2-bit code
    // for SP2, whose high bit is the sign). The weight is fma(u, scale, -32 * scale) = (u - 32) * scale: u * scale and
    // 32 * scale are exact (6-bit and 1-bit by 4-bit significands) and so is the representable result, so every weight
    // equals value() bit for bit, with 4 weights per permute instead of a select chain per weight.
    struct PermTable {
        std::uint32_t lo;  // selector bytes 0..3
        std::uint32_t hi;  // selector bytes 4..7 (SP3 negative levels)
    };

    STRIX_EXPERT_SP_HD static PermTable perm_table(const std::uint8_t* table) {
        PermTable p{0U, 0U};
        for (unsigned i = 0; i < kLevels; ++i) {
            const std::uint32_t pos = 32U + table[i];
            const std::uint32_t neg = 32U - table[i];
            if constexpr (Bits == 3U) {
                p.lo |= pos << (8U * i);
                p.hi |= neg << (8U * i);
            } else {
                p.lo |= pos << (8U * i);
                p.lo |= neg << (8U * (i + 2U));
            }
        }
        return p;
    }

    // Table indices of weights 4q .. 4q + 3 of the chunk, one per selector byte (every byte 0..7).
    STRIX_EXPERT_SP_HD static std::uint32_t quad_selector(const Chunk& c, unsigned q) {
        const std::uint32_t b = (c.low[q / 4U] >> (8U * (q % 4U))) & 0xffU;  // four 2-bit codes
        const std::uint32_t t = b | (b << 6U);                                 // codes 0, 1 at bits 0, 8
        const std::uint32_t codes = (t | ((t >> 4U) << 16U)) & 0x03030303U;    // codes 2, 3 at bits 16, 24
        if constexpr (Bits == 3U) {
            const std::uint32_t n = (c.sign >> (4U * q)) & 0xfU;
            return codes | ((n * 0x810204U) & 0x04040404U);  // sign bit j at bit 2 of byte j (copies do not overlap)
        } else {
            return codes;
        }
    }

    // Byte permute of {hi, lo} (v_perm_b32 for selector bytes 0..7).
    STRIX_EXPERT_SP_HD static std::uint32_t permute(std::uint32_t hi, std::uint32_t lo, std::uint32_t selector) {
#if defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_perm(hi, lo, selector);
#else
        std::uint32_t out = 0;
        for (unsigned k = 0; k < 4U; ++k) {
            const unsigned s = (selector >> (8U * k)) & 7U;
            const std::uint32_t byte = s < 4U ? (lo >> (8U * s)) & 0xffU : (hi >> (8U * (s - 4U))) & 0xffU;
            out |= byte << (8U * k);
        }
        return out;
#endif
    }

    STRIX_EXPERT_SP_HD static float scale_value(std::uint32_t scale_byte, int base) {
        const std::uint32_t bits = weight::sp::scale_bits(static_cast<std::uint8_t>(scale_byte), base);
        float scale = 0.0F;
        __builtin_memcpy(&scale, &bits, sizeof scale);
        return scale;
    }

    // Weights 4q .. 4q + 3 of the chunk; neg32 = -32 * scale.
    STRIX_EXPERT_SP_HD static void quad(const Chunk& c, PermTable table, float scale, float neg32, unsigned q,
                                        float (&w)[4]) {
        const std::uint32_t u = permute(table.hi, table.lo, quad_selector(c, q));
        for (unsigned k = 0; k < 4U; ++k) {
            w[k] = __builtin_fmaf(static_cast<float>((u >> (8U * k)) & 0xffU), scale, neg32);
        }
    }
};

// The bytes of one Strix pack tensor as a device consumer reads them: a blob = the 16-byte tensor header followed by the
// payload (rows of superblocks, 4-byte aligned). The per-tensor table and base are copied out of the header (uniform
// across the wave), the rows are addressed by superblock.
template <unsigned Bits>
struct SpTensorView {
    using Trait = ExpertSpChunk<Bits>;
    const std::uint8_t* payload{};  // after the 16-byte tensor header
    std::uint64_t columns{};        // multiple of 128
    std::uint8_t table[8]{};        // header bytes 8..15
    int base{};                     // header byte 4 (signed)
    typename Trait::PermTable perm{0U, 0U};  // the table as permute sources (Trait::perm_table)

    STRIX_EXPERT_SP_HD static SpTensorView from_blob(const std::uint8_t* blob, std::uint64_t cols) {
        SpTensorView v;
        v.payload = blob + weight::sp::kHeaderBytes;
        v.columns = cols;
        for (unsigned i = 0; i < 8U; ++i) v.table[i] = blob[8U + i];
        v.base = static_cast<std::int8_t>(blob[4]);
        v.perm = Trait::perm_table(v.table);
        return v;
    }
    // Start of the superblock holding column k of row `row`.
    STRIX_EXPERT_SP_HD const std::uint8_t* block(std::size_t row, std::size_t k) const {
        const std::uint64_t row_bytes = columns / 128U * Trait::Storage::bytes;
        return payload + row * row_bytes + k / 128U * Trait::Storage::bytes;
    }
};

}  // namespace strix::moe_core
