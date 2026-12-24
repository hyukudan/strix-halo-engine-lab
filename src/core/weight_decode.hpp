#pragma once
// Shared 16-weight chunk decoders for the small-row GEMV sweeps (gemv_rows_direct.inc binds
// GEMV_ROWS_CHUNK / GEMV_ROWS_LOAD_CHUNK to these). One copy for BF16 and Q8_0 rows:
//   bf16  weight = float(bits << 16)                        (exact)
//   q8_0  34-byte blocks {f16 d, int8 q[32]}; weight = d * float(q)   (one FP32 product, as the g4 chunk decoder)
//   q4_g64 / q6_g64  128-element superblocks (strix/weight/host_lowbit.hpp): weight = d * float(q), d the FP16 scale of
//         the element's 64-group; a 16-weight chunk never crosses a group, its code words load 8 + 4 bytes aligned.
//         This is the FP32 sweep decoder. The opt-in FP16 tile decodes integer operands via lowbit_f16_staging.hpp.
//   e4m3_b128  row-local 132-byte blocks {f32 s, e4m3 q[128]} (strix/weight/formats/fp8_block.hpp pack_row_blocks: a
//         128 x 128 block-scaled FP8 checkpoint matrix with its tile scale copied into each row); weight =
//         e4m3(q) * s, the one FP32 product of the host decode (BlockScaledE4M3::decode_row), so the same weight bits.
//   mxfp4_b32  row-local 17-byte blocks {u8 e8m0, 16 B of E2M1 nibbles, low nibble first} (strix/weight/formats/
//         microscaled.hpp pack_mxfp4_row_blocks: split MXFP4 with the block scale copied in front of its 32 columns);
//         weight = e2m1(nibble) * e8m0(scale), the one FP32 product of decode_mxfp4_row. A 16-chunk is half a block
//         (8 nibble bytes), never crossing one; the 17-byte stride keeps the payload byte aligned only.
//   bf16_band128  lossless exponent-banded BF16 rows (strix/weight/formats/bf16_exponent_band.hpp): 196-byte
//         superblocks of 128 weights; weight = the original BF16 halfword rebuilt from {sign, mantissa} bytes, the
//         block base exponent and a 4-bit offset (or a raw exponent byte of the escape table), so the same weight bits.
//         Every load is a 4-byte aligned word (the row pitch, 196 and all field offsets are multiples of 4).
#include "strix/weight/decoder_format.hpp"
#include "strix/weight/formats/bf16_exponent_band.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/host_lowbit.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define STRIX_WEIGHT_CHUNK_DEVICE __device__
#define STRIX_WEIGHT_CHUNK_HD __host__ __device__
#define STRIX_WEIGHT_CHUNK_INLINE __device__ __forceinline__
#else
#include <bit>
#include <cstring>
#define STRIX_WEIGHT_CHUNK_DEVICE
#define STRIX_WEIGHT_CHUNK_HD
#define STRIX_WEIGHT_CHUNK_INLINE inline
#endif

namespace strix::core::weight_decode {

using Format = ::strix::weight::DecoderFormat;
enum class HalfScale : std::uint8_t { hardware, software };
// The shared Q4 operand source trait. Other formats keep their incumbent source.
enum class Q4Source : std::uint8_t { packed_alu, expanded_global, expanded_texture };

// SP2 row images prefix each wire row with the tensor base (biased by 127), both magnitudes and one pad byte.
// The payload stays in its wire layout, and all 16-code loads are word aligned in the resident image.
using Sp2 = weight::sp::SP2Storage;
inline constexpr unsigned kSp2RowPrefix = 4U;
inline constexpr std::size_t sp2_row_bytes(std::size_t inputs) {
    return kSp2RowPrefix + static_cast<std::size_t>(Sp2::row_bytes(inputs));
}

inline bool pack_sp2_rows(const weight::sp::Header& header, std::size_t rows, std::size_t inputs,
                          std::span<const std::uint8_t> wire, std::span<std::uint8_t> image) {
    if (rows == 0U || inputs == 0U || inputs % Sp2::elements != 0U || header.bits != Sp2::bits || *header.invalid())
        return false;
    const auto stride = sp2_row_bytes(inputs), payload = stride - kSp2RowPrefix;
    if (rows > std::numeric_limits<std::size_t>::max() / stride || wire.size() != rows * payload ||
        image.size() != rows * stride) return false;
    for (std::size_t r = 0; r < rows; ++r) {
        auto* row = image.data() + r * stride;
        row[0] = static_cast<std::uint8_t>(header.base + 127);
        row[1] = header.table[0];
        row[2] = header.table[1];
        row[3] = 0U;
        std::copy_n(wire.data() + r * payload, payload, row + kSp2RowPrefix);
    }
    return true;
}

#if !defined(__HIPCC__) && !defined(__HIP__)
struct uint4 { unsigned x, y, z, w; };
#endif

STRIX_WEIGHT_CHUNK_INLINE uint4 load_chunk_bytes(const std::uint8_t* p) {
    uint4 v;
#if defined(__HIPCC__) || defined(__HIP__)
    __builtin_memcpy(&v, p, sizeof(v));
#else
    std::memcpy(&v, p, sizeof(v));
#endif
    return v;
}
STRIX_WEIGHT_CHUNK_INLINE unsigned word_of(uint4 v, unsigned i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
STRIX_WEIGHT_CHUNK_INLINE float bf16_to_float(std::uint16_t h) {
#if defined(__HIPCC__) || defined(__HIP__)
    return __builtin_bit_cast(float, std::uint32_t(h) << 16U);
#else
    return std::bit_cast<float>(std::uint32_t(h) << 16U);
#endif
}

template <bool Streaming, unsigned Align = 1U>
STRIX_WEIGHT_CHUNK_INLINE uint4 load_chunk(const std::uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Streaming) {
        // Q8_0 payloads need not be vector-aligned; aligned formats pass Align = 16U.
        if constexpr (Align >= 16U) {
            if (__builtin_expect((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U, 1)) {
                typedef unsigned Words16 __attribute__((ext_vector_type(4), aligned(16), may_alias));
                const auto words = __builtin_nontemporal_load(reinterpret_cast<const Words16*>(p));
                return make_uint4(words[0], words[1], words[2], words[3]);
            }
            return load_chunk_bytes(p);
        } else {
            typedef unsigned Words1 __attribute__((ext_vector_type(4), aligned(1), may_alias));
            const auto words = __builtin_nontemporal_load(reinterpret_cast<const Words1*>(p));
            return make_uint4(words[0], words[1], words[2], words[3]);
        }
    }
#endif
    return load_chunk_bytes(p);
}

STRIX_WEIGHT_CHUNK_INLINE std::uint32_t software_half_bits(std::uint16_t h) {
    const auto sign = std::uint32_t(h & 0x8000U) << 16U;
    const std::uint32_t e = (h >> 10U) & 31U;
    std::uint32_t m = h & 1023U;
    if (e == 31U) return sign | 0x7f800000U | (m << 13U);
    if (e == 0U) {
        if (m == 0U) return sign;
        int k = -14;
        while ((m & 1024U) == 0U) { m <<= 1U; --k; }
        return sign | (std::uint32_t(k + 127) << 23U) | ((m & 1023U) << 13U);
    }
    return sign | ((e + 112U) << 23U) | (m << 13U);
}

template <Format F, bool Streaming = false, HalfScale Scale = HalfScale::hardware,
          Q4Source Source = Q4Source::packed_alu>
struct Chunk;
template <bool Streaming, HalfScale Scale> struct Chunk<Format::bf16, Streaming, Scale> {
    uint4 a, b;
    STRIX_WEIGHT_CHUNK_DEVICE Chunk() = default;
    STRIX_WEIGHT_CHUNK_DEVICE Chunk(const std::uint8_t* row, unsigned i) {
        const std::uint8_t* p = row + 2ULL * i;
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (Streaming) {
            if (__builtin_expect((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U, 1)) {
                a = load_chunk<true, 16U>(p);
                b = load_chunk<true, 16U>(p + 16);
                return;
            }
        }
#endif
        a = load_chunk_bytes(p);
        b = load_chunk_bytes(p + 16);
    }
    STRIX_WEIGHT_CHUNK_DEVICE float at(unsigned e) const {
        const auto w = word_of(e < 8U ? a : b, (e % 8U) / 2U);
        return bf16_to_float(std::uint16_t(w >> ((e % 2U) * 16U)));
    }
};
template <bool Streaming, HalfScale Scale> struct Chunk<Format::q8_0, Streaming, Scale> {
    uint4 codes;
    float d;
    STRIX_WEIGHT_CHUNK_DEVICE Chunk() = default;
    // A 16-chunk never crosses a 32-block; the 34-byte block stride keeps the payload 2-byte aligned only.
    STRIX_WEIGHT_CHUNK_DEVICE Chunk(const std::uint8_t* row, unsigned i) {
        const std::uint8_t* p = row + std::size_t(i / 32U) * 34U;
        std::uint16_t h;
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (Streaming) {
            using U16 = std::uint16_t __attribute__((aligned(2), may_alias));
            h = __builtin_nontemporal_load(reinterpret_cast<const U16*>(p));
        } else {
            __builtin_memcpy(&h, p, 2);
        }
#elif defined(__HIPCC__) || defined(__HIP__)
        __builtin_memcpy(&h, p, 2);
#else
        std::memcpy(&h, p, sizeof(h));
#endif
#if defined(__HIPCC__) || defined(__HIP__)
        if constexpr (Scale == HalfScale::hardware)
            d = float(__builtin_bit_cast(_Float16, h));
        else
            d = __builtin_bit_cast(float, software_half_bits(h));
        if constexpr (!Streaming)
            __builtin_memcpy(&codes, p + 2 + i % 32U, sizeof(codes));
        else
            codes = load_chunk<Streaming>(p + 2 + i % 32U);
#else
        // Host arithmetic fixture. Both modes widen every finite scale exactly.
        d = std::bit_cast<float>(software_half_bits(h));
        codes = load_chunk<Streaming>(p + 2 + i % 32U);
#endif
    }
    STRIX_WEIGHT_CHUNK_DEVICE float at(unsigned e) const {
        const unsigned q = (word_of(codes, e / 4U) >> ((e % 4U) * 8U)) & 255U;
        return d * float(q < 128U ? int(q) : int(q) - 256);
    }
};
template <bool Streaming, HalfScale Scale> struct Chunk<Format::e4m3_b128, Streaming, Scale> {
    uint4 codes;
    float s;
    STRIX_WEIGHT_CHUNK_DEVICE Chunk() = default;
    // A 16-chunk never crosses a 128-block; the 132-byte block stride keeps the payload 4-byte aligned only.
    STRIX_WEIGHT_CHUNK_DEVICE Chunk(const std::uint8_t* row, unsigned i) {
        const std::uint8_t* p = row + std::size_t(i / 128U) * 132U;
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (Streaming) {
            using F32 = float __attribute__((aligned(4), may_alias));
            s = __builtin_nontemporal_load(reinterpret_cast<const F32*>(p));
        } else {
            __builtin_memcpy(&s, p, sizeof(s));
        }
#elif defined(__HIPCC__) || defined(__HIP__)
        __builtin_memcpy(&s, p, sizeof(s));
#else
        std::memcpy(&s, p, sizeof(s));
#endif
        codes = load_chunk<Streaming>(p + 4 + i % 128U);
    }
    STRIX_WEIGHT_CHUNK_DEVICE float at(unsigned e) const {
        const auto q = static_cast<std::uint8_t>(word_of(codes, e / 4U) >> ((e % 4U) * 8U));
        return weight::scalar_float::e4m3(q) * s;
    }
};
template <bool Streaming, HalfScale Scale> struct Chunk<Format::mxfp4_b32, Streaming, Scale> {
    unsigned lo, hi;  // 8 nibble bytes (16 weights)
    float s;
    STRIX_WEIGHT_CHUNK_DEVICE Chunk() = default;
    STRIX_WEIGHT_CHUNK_DEVICE Chunk(const std::uint8_t* row, unsigned i) {
        const std::uint8_t* p = row + std::size_t(i / 32U) * 17U;
        const std::uint8_t* q = p + 1 + (i % 32U) / 2U;
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (Streaming) {
            using U8 = std::uint8_t __attribute__((may_alias));
            using U32 = unsigned __attribute__((aligned(1), may_alias));
            s = weight::scalar_float::e8m0(__builtin_nontemporal_load(reinterpret_cast<const U8*>(p)));
            lo = __builtin_nontemporal_load(reinterpret_cast<const U32*>(q));
            hi = __builtin_nontemporal_load(reinterpret_cast<const U32*>(q + 4));
        } else {
            s = weight::scalar_float::e8m0(p[0]);
            __builtin_memcpy(&lo, q, sizeof(lo));
            __builtin_memcpy(&hi, q + 4, sizeof(hi));
        }
#elif defined(__HIPCC__) || defined(__HIP__)
        s = weight::scalar_float::e8m0(p[0]);
        __builtin_memcpy(&lo, q, sizeof(lo));
        __builtin_memcpy(&hi, q + 4, sizeof(hi));
#else
        s = weight::scalar_float::e8m0(p[0]);
        std::memcpy(&lo, q, sizeof(lo));
        std::memcpy(&hi, q + 4, sizeof(hi));
#endif
    }
    STRIX_WEIGHT_CHUNK_DEVICE float at(unsigned e) const {
        const unsigned word = e < 8U ? lo : hi;
        const auto code = static_cast<std::uint8_t>((word >> ((e % 8U) * 4U)) & 15U);
        return weight::scalar_float::e2m1(code) * s;
    }
};
template <bool Streaming, HalfScale Scale> struct Chunk<Format::int4_g128, Streaming, Scale> {
    unsigned lo, hi;  // 2 little-endian uint32 words = 16 offset-8 signed 4-bit nibbles
    float s;
    STRIX_WEIGHT_CHUNK_HD Chunk() = default;
    // A 16-chunk never crosses a 128-group; the 68-byte block stride keeps scale and nibble words 4-byte aligned.
    STRIX_WEIGHT_CHUNK_HD Chunk(const std::uint8_t* row, unsigned i) {
        const std::uint8_t* p = row + std::size_t(i / weight::int4_g128::kGroupSize) * weight::int4_g128::kRowBlockBytes;
        const std::uint8_t* q = p + 4U + (i % weight::int4_g128::kGroupSize) / 2U;
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (Streaming) {
            using F32 = float __attribute__((aligned(4), may_alias));
            using U32 = unsigned __attribute__((aligned(4), may_alias));
            s = __builtin_nontemporal_load(reinterpret_cast<const F32*>(p));
            lo = __builtin_nontemporal_load(reinterpret_cast<const U32*>(q));
            hi = __builtin_nontemporal_load(reinterpret_cast<const U32*>(q + 4U));
        } else {
            __builtin_memcpy(&s, p, sizeof(s));
            __builtin_memcpy(&lo, q, sizeof(lo));
            __builtin_memcpy(&hi, q + 4U, sizeof(hi));
        }
#elif defined(__HIPCC__) || defined(__HIP__)
        __builtin_memcpy(&s, p, sizeof(s));
        __builtin_memcpy(&lo, q, sizeof(lo));
        __builtin_memcpy(&hi, q + 4U, sizeof(hi));
#else
        std::memcpy(&s, p, sizeof(s));
        std::memcpy(&lo, q, sizeof(lo));
        std::memcpy(&hi, q + 4U, sizeof(hi));
#endif
    }
    STRIX_WEIGHT_CHUNK_HD float at(unsigned e) const {
        const unsigned word = e < 8U ? lo : hi;
        return static_cast<float>(weight::int4_g128::decode_nibble(word, e & 7U)) * s;
    }
};

// The 4-byte word at a 4-byte aligned superblock offset (low-bit planes).
template <bool Streaming = false>
STRIX_WEIGHT_CHUNK_INLINE unsigned load_word(const std::uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* aligned = static_cast<const unsigned*>(__builtin_assume_aligned(p, 4));
    if constexpr (Streaming) return __builtin_nontemporal_load(aligned);
    return *aligned;
#elif defined(__HIPCC__) || defined(__HIP__)
    unsigned v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#else
    unsigned v;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

template <bool Streaming, HalfScale Scale> struct Chunk<Format::sp2_b32, Streaming, Scale> {
    unsigned codes, table;
    float scale;
    STRIX_WEIGHT_CHUNK_DEVICE Chunk() = default;
    STRIX_WEIGHT_CHUNK_INLINE Chunk(const std::uint8_t* row, unsigned i) {
        const unsigned j = i % Sp2::elements;
        const auto* block = row + kSp2RowPrefix + std::size_t{i / Sp2::elements} * Sp2::bytes;
        codes = load_word<Streaming>(block + j / 4U);
        table = load_word<Streaming>(row);
        const auto bits = weight::sp::scale_bits(Sp2::scale_byte(block, j / Sp2::group), int(table & 255U) - 127);
#if defined(__HIPCC__) || defined(__HIP__)
        scale = __builtin_bit_cast(float, bits);
#else
        scale = std::bit_cast<float>(bits);
#endif
    }
    STRIX_WEIGHT_CHUNK_INLINE float at(unsigned j) const {
        const unsigned code = (codes >> (j * 2U)) & 3U;
        const float magnitude = float((table >> (8U * (1U + (code & 1U)))) & 255U) * scale;
        return (code & 2U) != 0U ? -magnitude : magnitude;
    }
};
// 16 weights of a band128 row: 16 {sign, mantissa} bytes and 16 exponent bytes (base + offset, no byte carries:
// each sum is the weight's own exponent), or the 16 raw exponent bytes of an escape block.
template <bool Streaming, HalfScale Scale> struct Chunk<Format::bf16_band128, Streaming, Scale> {
    uint4 sm, ex;
    STRIX_WEIGHT_CHUNK_DEVICE Chunk() = default;
    STRIX_WEIGHT_CHUNK_INLINE Chunk(const std::uint8_t* row, unsigned i) {
        namespace band = weight::bf16_band;
        const auto* super = row + std::size_t{i / band::kSuperWeights} * band::kSuperBytes;
        const unsigned j = i % band::kSuperWeights, block = j / band::kBlockWeights;
        const auto* bytes = super + band::kSignMantissaOffset + j;
        sm.x = load_word<Streaming>(bytes);
        sm.y = load_word<Streaming>(bytes + 4);
        sm.z = load_word<Streaming>(bytes + 8);
        sm.w = load_word<Streaming>(bytes + 12);
        const unsigned base = (load_word<Streaming>(super) >> (8U * block)) & 255U;
        const auto* offsets = super + band::kOffsetsOffset + block * band::kOffsetBytesPerBlock;
        if (base == band::kEscape) {
            const auto* raw = row + load_word<Streaming>(offsets) + (j % band::kBlockWeights);
            ex.x = load_word<Streaming>(raw);
            ex.y = load_word<Streaming>(raw + 4);
            ex.z = load_word<Streaming>(raw + 8);
            ex.w = load_word<Streaming>(raw + 12);
        } else {
            const unsigned half = (j % band::kBlockWeights) / 2U;  // 0 or 8: the chunk's two offset words
            const unsigned lo = load_word<Streaming>(offsets + half), hi = load_word<Streaming>(offsets + half + 4U);
            const unsigned splat = base * 0x01010101U;
            ex.x = (lo & 0x0F0F0F0FU) + splat;
            ex.y = ((lo >> 4U) & 0x0F0F0F0FU) + splat;
            ex.z = (hi & 0x0F0F0F0FU) + splat;
            ex.w = ((hi >> 4U) & 0x0F0F0F0FU) + splat;
        }
    }
    STRIX_WEIGHT_CHUNK_INLINE float at(unsigned e) const {
        const unsigned shift = (e % 4U) * 8U;
        const unsigned s = (word_of(sm, e / 4U) >> shift) & 255U, x = (word_of(ex, e / 4U) >> shift) & 255U;
        return bf16_to_float(std::uint16_t(((s & 0x80U) << 8U) | (x << 7U) | (s & 0x7FU)));
    }
};
STRIX_WEIGHT_CHUNK_INLINE float half_scale(std::uint16_t h, HalfScale scale) {
#if defined(__HIPCC__) || defined(__HIP__)
    if (scale == HalfScale::hardware) return float(__builtin_bit_cast(_Float16, h));
    return __builtin_bit_cast(float, software_half_bits(h));
#else
    (void)scale;
    return std::bit_cast<float>(software_half_bits(h));
#endif
}
// A naturally aligned piece of the on-wire Q4 row. Sign-extended bytes let decode paths reuse
// their Q8/Q6 lane reductions. The half scale is kept in bits until its consumer needs it.
template <unsigned Values>
struct Q4G64Fragment {
    static_assert(Values == 4U || Values == 8U);
    using Codes = std::conditional_t<Values == 4U, std::uint32_t, std::uint64_t>;
    Codes codes = 0;
    std::uint16_t scale = 0;

    STRIX_WEIGHT_CHUNK_DEVICE Q4G64Fragment() = default;
    STRIX_WEIGHT_CHUNK_DEVICE Q4G64Fragment(const std::uint8_t* row, unsigned feature) {
        using Storage = weight::Q4G64Storage;
        const auto* block = row + std::size_t(feature / Storage::elements) * Storage::bytes;
        const unsigned local = feature % Storage::elements;
        using Packed = std::conditional_t<Values == 4U, std::uint16_t, std::uint32_t>;
        Packed packed;
#if defined(__HIPCC__) || defined(__HIP__)
        __builtin_memcpy(&packed, block + local / 2U, sizeof(packed));
#else
        std::memcpy(&packed, block + local / 2U, sizeof(packed));
#endif
        for (unsigned i = 0; i < Values; ++i) {
            const unsigned nibble = (static_cast<unsigned>(packed) >> (4U * i)) & 15U;
            const unsigned sign_extended = (nibble ^ 8U) - 8U;
            codes |= static_cast<Codes>(sign_extended & 255U) << (8U * i);
        }
        scale = Storage::scale_bits(block, local / Storage::group);
    }
};

template <class Storage, HalfScale Scale, bool Streaming = false>
struct LowBitChunk {
    unsigned lo0, lo1, hi;
    float d;
    STRIX_WEIGHT_CHUNK_DEVICE LowBitChunk() = default;
    STRIX_WEIGHT_CHUNK_DEVICE LowBitChunk(const std::uint8_t* row, unsigned i) {
        const std::uint8_t* block = row + std::size_t(i / Storage::elements) * Storage::bytes;
        const unsigned j = i % Storage::elements;
        lo0 = load_word<Streaming>(block + j / 2U);
        lo1 = load_word<Streaming>(block + j / 2U + 4U);
        if constexpr (Storage::high_bytes != 0U) hi = load_word<Streaming>(block + Storage::low_bytes + j / 4U);
        else hi = 0U;
        d = half_scale(Storage::scale_bits(block, j / Storage::group), Scale);
    }
    STRIX_WEIGHT_CHUNK_DEVICE float at(unsigned e) const {
        const unsigned low = ((e < 8U ? lo0 : lo1) >> ((e % 8U) * 4U)) & 15U;
        int q;
        if constexpr (Storage::high_bytes != 0U)
            q = static_cast<int>((low | (((hi >> (e * 2U)) & 3U) << 4U)) << 26U) >> 26;
        else
            q = static_cast<int>(low << 28U) >> 28;
        return d * float(q);
    }
};
template <bool Streaming, HalfScale Scale>
struct Chunk<Format::q4_g64, Streaming, Scale> : LowBitChunk<weight::Q4G64Storage, Scale, Streaming> {
    using LowBitChunk<weight::Q4G64Storage, Scale, Streaming>::LowBitChunk;
};
template <bool Streaming, HalfScale Scale>
struct Chunk<Format::q6_g64, Streaming, Scale> : LowBitChunk<weight::Q6G64Storage, Scale, Streaming> {
    using LowBitChunk<weight::Q6G64Storage, Scale, Streaming>::LowBitChunk;
};
inline constexpr std::size_t row_bytes(Format f, std::size_t inputs) {
    return f == Format::bf16        ? inputs * 2U
           : f == Format::q8_0      ? (inputs / 32U) * 34U
           : f == Format::e4m3_b128 ? (inputs / 128U) * 132U
           : f == Format::mxfp4_b32 ? (inputs / 32U) * 17U
           : f == Format::int4_g128 ? weight::int4_g128::row_block_bytes(inputs)
           : f == Format::sp2_b32 ? sp2_row_bytes(inputs)
           : f == Format::bf16_band128 ? weight::bf16_band::row_bytes(inputs)
           : f == Format::q4_g64    ? std::size_t(weight::Q4G64Storage::row_bytes(inputs))
                                    : std::size_t(weight::Q6G64Storage::row_bytes(inputs));
}
// Elements per storage block: the K granularity a matrix of this format needs.
// bf16_band128 keeps its escape table after the last row: its images carry that table beyond rows * row_bytes.
inline constexpr unsigned block_elements(Format f) { return f == Format::bf16 ? 16U : (f == Format::q8_0 || f == Format::mxfp4_b32) ? 32U : 128U; }

} // namespace strix::core::weight_decode

#undef STRIX_WEIGHT_CHUNK_INLINE
#undef STRIX_WEIGHT_CHUNK_HD
#undef STRIX_WEIGHT_CHUNK_DEVICE
