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
};

}  // namespace strix::moe_core
