#pragma once

#include "cpu/arch/neon/intrinsics.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define STRIX_ARM_SHA2 __declspec(noinline)
#define STRIX_ARM_CRC __declspec(noinline)
#else
#include <arm_acle.h>
#if defined(__clang__)
#define STRIX_ARM_SHA2 __attribute__((target("sha2")))
#define STRIX_ARM_CRC __attribute__((target("crc")))
#else
#define STRIX_ARM_SHA2 __attribute__((target("+crypto")))
#define STRIX_ARM_CRC __attribute__((target("+crc")))
#endif
#endif

namespace strix::cpu::arch::neon {

// FIPS 180-4, section 6.2.2. The caller supplies its round constants,
// handles padding and tests the host SHA2 capability before entry.
STRIX_ARM_SHA2 inline void sha256_blocks(std::uint32_t* state, const std::uint8_t* data,
                                         std::size_t count, const std::uint32_t* constants) noexcept {
    auto abcd = vld1q_u32(state);
    auto efgh = vld1q_u32(state + 4);
    for (; count; --count, data += 64) {
        const auto first = abcd, last = efgh;
        uint32x4_t words[4];
        for (unsigned j = 0; j < 4; ++j)
            words[j] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16 * j)));
        for (unsigned i = 0; i < 16; ++i) {
            auto& w = words[i % 4];
            const auto term = vaddq_u32(w, vld1q_u32(constants + 4 * i));
            const auto previous = abcd;
            abcd = vsha256hq_u32(abcd, efgh, term);
            efgh = vsha256h2q_u32(efgh, previous, term);
            if (i < 12) {
                w = vsha256su0q_u32(w, words[(i + 1) % 4]);
                w = vsha256su1q_u32(w, words[(i + 2) % 4], words[(i + 3) % 4]);
            }
        }
        abcd = vaddq_u32(abcd, first);
        efgh = vaddq_u32(efgh, last);
    }
    vst1q_u32(state, abcd);
    vst1q_u32(state + 4, efgh);
}

// Castagnoli, reflected, little-endian. memcpy permits arbitrary alignment.
STRIX_ARM_CRC inline std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
    std::uint32_t state = 0xffffffffU;
    while (bytes.size() >= 8) {
        std::uint64_t word;
        std::memcpy(&word, bytes.data(), 8);
        state = __crc32cd(state, word);
        bytes = bytes.subspan(8);
    }
    for (const auto b : bytes) state = __crc32cb(state, std::to_integer<std::uint8_t>(b));
    return ~state;
}

}  // namespace strix::cpu::arch::neon

#undef STRIX_ARM_SHA2
#undef STRIX_ARM_CRC
