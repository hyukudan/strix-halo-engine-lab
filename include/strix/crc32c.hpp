// SPDX-License-Identifier: BSD-3-Clause
// Header-only streaming CRC-32C (Castagnoli, reflected polynomial 0x82F63B78,
// initial register 0xFFFFFFFF, final XOR 0xFFFFFFFF).
//
// Vector folding sequence/constants adapted from Intel ISA-L:
// crc32_iscsi_by16_10.asm (Git blob 6ba8ee3ee6d142e818dfde75b051ed7f01e275a1),
// crc_const.asm (Git blob 417ff3e8ba7b4cf2db989a576643bd18fca63e67).
// Original assembly authors: Erdinc Ozturk, Vinodh Gopal, James Guilford.
// https://github.com/intel/isa-l ; distribution notice: LICENSES/ISA-L-CRC32C.txt.
/*
Copyright(c) 2011-2020 Intel Corporation All rights reserved.
Copyright(c) 2026 Intel Corporation All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the
    distribution.
  * Neither the name of Intel Corporation nor the names of its
    contributors may be used to endorse or promote products derived
    from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#define STRIX_CRC32C_X86_64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#define STRIX_CRC32C_X86_64 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#define STRIX_CRC32C_ARM64 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <arm_acle.h>
#endif
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#else
#define STRIX_CRC32C_ARM64 0
#endif

namespace strix::crc32c {

namespace detail {

inline constexpr std::uint32_t polynomial = 0x82f63b78U;

inline constexpr auto software_table = [] {
    std::array<std::uint32_t, 256> values{};
    for (std::uint32_t index = 0; index < 256U; ++index) {
        std::uint32_t value = index;
        for (unsigned bit = 0; bit < 8U; ++bit) value = (value >> 1U) ^ ((value & 1U) ? polynomial : 0U);
        values[index] = value;
    }
    return values;
}();

[[nodiscard]] inline std::uint32_t update_software(std::uint32_t raw_crc, std::span<const std::byte> bytes) noexcept {
    std::uint32_t crc = raw_crc;
    for (const auto value : bytes) crc = software_table[(crc ^ std::to_integer<unsigned>(value)) & 255U] ^ (crc >> 8U);
    return crc;
}

#if STRIX_CRC32C_X86_64

#if defined(_MSC_VER) && !defined(__clang__)
#define STRIX_CRC32C_SSE42_TARGET __declspec(noinline)
#define STRIX_CRC32C_VECTOR_TARGET __declspec(noinline)
#else
#define STRIX_CRC32C_SSE42_TARGET __attribute__((target("sse4.2")))
#define STRIX_CRC32C_VECTOR_TARGET \
    __attribute__((target("sse4.2,pclmul,avx512f,avx512dq,avx512bw,avx512vl,vpclmulqdq")))
#endif

#if defined(_MSC_VER)
struct X86Features {
    bool sse42 = false;
    bool avx512_vpclmul = false;
};

[[nodiscard]] inline const X86Features& x86_features() noexcept {
    static const X86Features features = [] {
        X86Features out{};
        int regs[4] = {};
        __cpuid(regs, 0);
        const int max_leaf = regs[0];
        if (max_leaf >= 1) {
            __cpuid(regs, 1);
            const unsigned ecx1 = static_cast<unsigned>(regs[2]);
            out.sse42 = (ecx1 & (1U << 20U)) != 0U;
            const bool pclmul = (ecx1 & (1U << 1U)) != 0U;
            const bool osxsave = (ecx1 & (1U << 27U)) != 0U;
            if (out.sse42 && pclmul && osxsave && max_leaf >= 7) {
                const unsigned long long xcr0 = _xgetbv(0);
                if ((xcr0 & 0xE6ULL) == 0xE6ULL) {
                    __cpuidex(regs, 7, 0);
                    const unsigned ebx7 = static_cast<unsigned>(regs[1]);
                    const unsigned ecx7 = static_cast<unsigned>(regs[2]);
                    const bool avx512f = (ebx7 & (1U << 16U)) != 0U;
                    const bool avx512dq = (ebx7 & (1U << 17U)) != 0U;
                    const bool avx512bw = (ebx7 & (1U << 30U)) != 0U;
                    const bool avx512vl = (ebx7 & (1U << 31U)) != 0U;
                    const bool vpclmulqdq = (ecx7 & (1U << 10U)) != 0U;
                    out.avx512_vpclmul = avx512f && avx512dq && avx512bw && avx512vl && vpclmulqdq;
                }
            }
        }
        return out;
    }();
    return features;
}

[[nodiscard]] inline bool sse42_available() noexcept { return x86_features().sse42; }
[[nodiscard]] inline bool vector_available() noexcept { return x86_features().avx512_vpclmul; }
#else
[[nodiscard]] inline bool sse42_available() noexcept {
    static const bool supported = __builtin_cpu_supports("sse4.2");
    return supported;
}

[[nodiscard]] inline bool vector_available() noexcept {
    static const bool supported = __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("pclmul") &&
                                  __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                                  __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
                                  __builtin_cpu_supports("vpclmulqdq");
    return supported;
}
#endif

// Shift a raw reflected CRC by 4096 zero bytes. This is a linear map over GF(2);
// four byte lookup tables apply it without serialising the three CRC chains.
[[nodiscard]] inline const std::array<std::array<std::uint32_t, 256>, 4>& shift4096_table() noexcept {
    static const auto table = [] {
        std::array<std::array<std::uint32_t, 256>, 4> out{};
        std::array<std::uint32_t, 32> basis{};
        for (unsigned b = 0; b < 32U; ++b) {
            std::uint32_t c = std::uint32_t{1} << b;
            for (unsigned i = 0; i < 4096U * 8U; ++i) c = (c >> 1U) ^ ((c & 1U) ? polynomial : 0U);
            basis[b] = c;
        }
        for (unsigned k = 0; k < 4U; ++k)
            for (unsigned v = 0; v < 256U; ++v)
                for (unsigned b = 0; b < 8U; ++b)
                    if ((v & (1U << b)) != 0U) out[k][v] ^= basis[k * 8U + b];
        return out;
    }();
    return table;
}

[[nodiscard]] STRIX_CRC32C_SSE42_TARGET inline std::uint32_t update_sse42(std::uint32_t raw_crc,
                                                                          std::span<const std::byte> bytes) noexcept {
    unsigned long long c = raw_crc;
    const auto* p = bytes.data();
    std::size_t n = bytes.size();
    while (n >= 8U) {
        unsigned long long word;
        std::memcpy(&word, p, 8U);
        c = _mm_crc32_u64(c, word);
        p += 8U;
        n -= 8U;
    }
    auto c32 = static_cast<unsigned int>(c);
    if (n >= 4U) {
        unsigned int word;
        std::memcpy(&word, p, 4U);
        c32 = _mm_crc32_u32(c32, word);
        p += 4U;
        n -= 4U;
    }
    while (n != 0U) {
        c32 = _mm_crc32_u8(c32, static_cast<unsigned char>(*p++));
        --n;
    }
    return static_cast<std::uint32_t>(c32);
}

[[nodiscard]] STRIX_CRC32C_SSE42_TARGET inline std::uint32_t update_parallel(std::uint32_t raw_crc,
                                                                             std::span<const std::byte> bytes) noexcept {
    const auto& table = shift4096_table();
    const auto shift = [&](std::uint32_t state) noexcept {
        return table[0][state & 255U] ^ table[1][(state >> 8U) & 255U] ^
               table[2][(state >> 16U) & 255U] ^ table[3][state >> 24U];
    };
    unsigned long long c = raw_crc;
    std::size_t i = 0;
    for (; bytes.size() - i >= 3U * 4096U; i += 3U * 4096U) {
        unsigned long long a = c, b = 0ULL, d = 0ULL;
        for (std::size_t j = 0; j < 4096U; j += 8U) {
            unsigned long long x, y, z;
            std::memcpy(&x, bytes.data() + i + j, 8U);
            std::memcpy(&y, bytes.data() + i + 4096U + j, 8U);
            std::memcpy(&z, bytes.data() + i + 8192U + j, 8U);
            a = _mm_crc32_u64(a, x);
            b = _mm_crc32_u64(b, y);
            d = _mm_crc32_u64(d, z);
        }
        c = shift(shift(static_cast<std::uint32_t>(a)) ^ static_cast<std::uint32_t>(b)) ^ static_cast<std::uint32_t>(d);
    }
    for (; bytes.size() - i >= 8U; i += 8U) {
        unsigned long long word;
        std::memcpy(&word, bytes.data() + i, 8U);
        c = _mm_crc32_u64(c, word);
    }
    auto tail = static_cast<unsigned int>(c);
    if (bytes.size() - i >= 4U) {
        unsigned int word;
        std::memcpy(&word, bytes.data() + i, 4U);
        tail = _mm_crc32_u32(tail, word);
        i += 4U;
    }
    for (; i < bytes.size(); ++i) tail = _mm_crc32_u8(tail, static_cast<unsigned char>(bytes[i]));
    return static_cast<std::uint32_t>(tail);
}

STRIX_CRC32C_VECTOR_TARGET inline __m512i fold512(__m512i a, __m512i k, __m512i b) noexcept {
    const auto x = _mm512_clmulepi64_epi128(a, k, 0x01);
    const auto y = _mm512_clmulepi64_epi128(a, k, 0x10);
    return _mm512_ternarylogic_epi64(x, y, b, 0x96);
}

STRIX_CRC32C_VECTOR_TARGET inline __m128i fold128(__m128i a, __m128i k, __m128i b) noexcept {
    return _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(a, k, 0x01), _mm_clmulepi64_si128(a, k, 0x10)), b);
}

// Target-isolated entry: callers must check vector_available().
// Unaligned loads stay within the span, including the 256-byte boundary/tail.
[[nodiscard]] STRIX_CRC32C_VECTOR_TARGET inline std::uint32_t update_vector(std::uint32_t raw_crc,
                                                                            std::span<const std::byte> bytes) noexcept {
    const auto* p = bytes.data();
    std::size_t n = bytes.size();
    if (n < 256U) {
        unsigned long long crc = raw_crc;
        while (n >= 8U) {
            unsigned long long word;
            std::memcpy(&word, p, 8U);
            crc = _mm_crc32_u64(crc, word);
            p += 8U;
            n -= 8U;
        }
        auto c32 = static_cast<unsigned int>(crc);
        while (n != 0U) {
            c32 = _mm_crc32_u8(c32, static_cast<unsigned char>(*p++));
            --n;
        }
        return static_cast<std::uint32_t>(c32);
    }
    auto a = _mm512_loadu_si512(p);
    auto b = _mm512_loadu_si512(p + 64U);
    auto c = _mm512_loadu_si512(p + 128U);
    auto d = _mm512_loadu_si512(p + 192U);
    a = _mm512_xor_si512(a, _mm512_zextsi128_si512(_mm_cvtsi32_si128(static_cast<int>(raw_crc))));
    const auto k = _mm512_broadcast_i32x4(_mm_set_epi64x(0xdcb17aa4LL, 0xb9e02b86LL));
    p += 256U;
    n -= 256U;
    while (n >= 256U) {
        a = fold512(a, k, _mm512_loadu_si512(p));
        b = fold512(b, k, _mm512_loadu_si512(p + 64U));
        c = fold512(c, k, _mm512_loadu_si512(p + 128U));
        d = fold512(d, k, _mm512_loadu_si512(p + 192U));
        p += 256U;
        n -= 256U;
    }
    alignas(64) __m128i lanes[16];
    _mm512_store_si512(lanes, a);
    _mm512_store_si512(lanes + 4, b);
    _mm512_store_si512(lanes + 8, c);
    _mm512_store_si512(lanes + 12, d);
    const auto k1 = _mm_set_epi64x(0xec1068c50LL, 0x493c7d27LL);
    auto x = lanes[0];
    for (unsigned i = 1U; i < 16U; ++i) x = fold128(x, k1, lanes[i]);
    while (n >= 16U) {
        x = fold128(x, k1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        p += 16U;
        n -= 16U;
    }
    unsigned long long crc = _mm_crc32_u64(0ULL, static_cast<unsigned long long>(_mm_cvtsi128_si64(x)));
    crc = _mm_crc32_u64(crc, static_cast<unsigned long long>(_mm_extract_epi64(x, 1)));
    auto c32 = static_cast<unsigned int>(crc);
    while (n != 0U) {
        c32 = _mm_crc32_u8(c32, static_cast<unsigned char>(*p++));
        --n;
    }
    return static_cast<std::uint32_t>(c32);
}

#undef STRIX_CRC32C_SSE42_TARGET
#undef STRIX_CRC32C_VECTOR_TARGET

#endif  // STRIX_CRC32C_X86_64

#if STRIX_CRC32C_ARM64

#if defined(_MSC_VER) && !defined(__clang__)
#define STRIX_CRC32C_ARM_TARGET __declspec(noinline)
#elif defined(__clang__)
#define STRIX_CRC32C_ARM_TARGET __attribute__((target("crc")))
#else
#define STRIX_CRC32C_ARM_TARGET __attribute__((target("+crc")))
#endif

[[nodiscard]] inline bool arm_crc32_available() noexcept {
    static const bool supported = [] {
#if defined(__linux__) && defined(HWCAP_CRC32)
        return (getauxval(AT_HWCAP) & HWCAP_CRC32) != 0UL;
#elif defined(__APPLE__)
        const auto query = [](const char* name) noexcept {
            int value = 0;
            std::size_t bytes = sizeof(value);
            return sysctlbyname(name, &value, &bytes, nullptr, 0) == 0 && bytes == sizeof(value) && value != 0;
        };
        return query("hw.optional.armv8_crc32") || query("hw.optional.arm.FEAT_CRC32");
#elif defined(_WIN32) && defined(PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE)
        return IsProcessorFeaturePresent(PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE) != 0;
#else
        return false;
#endif
    }();
    return supported;
}

[[nodiscard]] STRIX_CRC32C_ARM_TARGET inline std::uint32_t update_arm_crc32(std::uint32_t raw_crc,
                                                                            std::span<const std::byte> bytes) noexcept {
    std::uint32_t state = raw_crc;
    const auto* p = bytes.data();
    std::size_t n = bytes.size();
    while (n >= 8U) {
        std::uint64_t word;
        std::memcpy(&word, p, 8U);
        state = __crc32cd(state, word);
        p += 8U;
        n -= 8U;
    }
    if (n >= 4U) {
        std::uint32_t word;
        std::memcpy(&word, p, 4U);
        state = __crc32cw(state, word);
        p += 4U;
        n -= 4U;
    }
    while (n != 0U) {
        state = __crc32cb(state, std::to_integer<std::uint8_t>(*p++));
        --n;
    }
    return state;
}

#undef STRIX_CRC32C_ARM_TARGET

#endif  // STRIX_CRC32C_ARM64

}  // namespace detail

// Streaming CRC-32C update over raw (unfinalized) state. Callers start from
// 0xFFFFFFFF and finalize with ~raw_crc (equivalently raw_crc ^ 0xFFFFFFFF).
[[nodiscard]] inline std::uint32_t update(std::uint32_t raw_crc, std::span<const std::byte> bytes,
                                          bool allow_parallel = true) noexcept {
    if (bytes.empty()) return raw_crc;
#if STRIX_CRC32C_X86_64
    if (detail::sse42_available()) {
        if (allow_parallel && bytes.size() >= 1024U && detail::vector_available())
            return detail::update_vector(raw_crc, bytes);
        if (allow_parallel && bytes.size() >= 12288U) return detail::update_parallel(raw_crc, bytes);
        return detail::update_sse42(raw_crc, bytes);
    }
#elif STRIX_CRC32C_ARM64
    (void)allow_parallel;
    if (detail::arm_crc32_available()) return detail::update_arm_crc32(raw_crc, bytes);
#else
    (void)allow_parallel;
#endif
    return detail::update_software(raw_crc, bytes);
}

[[nodiscard]] inline std::uint32_t compute(std::span<const std::byte> bytes, bool allow_parallel = true) noexcept {
    return ~update(0xffffffffU, bytes, allow_parallel);
}

}  // namespace strix::crc32c

#undef STRIX_CRC32C_X86_64
#undef STRIX_CRC32C_ARM64
