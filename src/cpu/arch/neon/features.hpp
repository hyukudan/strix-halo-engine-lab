#pragma once

// The weight library and the standalone hashing tools use this same probe.
// Compile-time feature macros of an optional ISA object cannot authorize it.
#include "cpu/core/isa.hpp"

#include <bit>
#include <cstddef>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strix::cpu::arch::neon {

inline const Caps& hardware() noexcept {
    static const Caps cached = [] {
        Caps c;
#if defined(__linux__)
        const auto hw = getauxval(AT_HWCAP);
        c.neon = (hw & HWCAP_ASIMD) != 0;
#ifdef HWCAP_ASIMDDP
        c.dotprod = c.neon && (hw & HWCAP_ASIMDDP) != 0;
#endif
#ifdef HWCAP_SHA2
        c.sha2 = c.neon && (hw & HWCAP_SHA2) != 0;
#endif
#ifdef HWCAP_CRC32
        c.crc32 = (hw & HWCAP_CRC32) != 0;
#endif
#if defined(HWCAP_FPHP) && defined(HWCAP_ASIMDHP)
        c.fp16 = c.neon && (hw & HWCAP_FPHP) != 0 && (hw & HWCAP_ASIMDHP) != 0;
#endif
#ifdef HWCAP_SVE
        c.sve = (hw & HWCAP_SVE) != 0;
#endif
#ifdef AT_HWCAP2
        [[maybe_unused]] const auto hw2 = getauxval(AT_HWCAP2);
#ifdef HWCAP2_I8MM
        c.i8mm = c.neon && (hw2 & HWCAP2_I8MM) != 0;
#endif
#ifdef HWCAP2_BF16
        c.bf16 = c.neon && (hw2 & HWCAP2_BF16) != 0;
#endif
#ifdef HWCAP2_SVE2
        c.sve2 = c.sve && (hw2 & HWCAP2_SVE2) != 0;
#endif
#ifdef HWCAP2_SVEI8MM
        c.sve_i8mm = c.sve && (hw2 & HWCAP2_SVEI8MM) != 0;
#endif
#ifdef HWCAP2_SVEBF16
        c.sve_bf16 = c.sve && (hw2 & HWCAP2_SVEBF16) != 0;
#endif
#endif
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
        const auto line = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
        if (line > 0) c.cache_line_bytes = static_cast<unsigned>(line);
#endif
#elif defined(__APPLE__)
        const auto feature = [](const char* name) {
            int value = 0;
            std::size_t bytes = sizeof(value);
            return sysctlbyname(name, &value, &bytes, nullptr, 0) == 0 && bytes == sizeof(value) && value != 0;
        };
        c.neon = feature("hw.optional.neon");
        c.dotprod = c.neon && feature("hw.optional.arm.FEAT_DotProd");
        c.sha2 = c.neon && feature("hw.optional.arm.FEAT_SHA256");
        c.crc32 = feature("hw.optional.armv8_crc32") || feature("hw.optional.arm.FEAT_CRC32");
        c.i8mm = c.neon && feature("hw.optional.arm.FEAT_I8MM");
        c.fp16 = c.neon && feature("hw.optional.arm.FEAT_FP16");
        c.bf16 = c.neon && feature("hw.optional.arm.FEAT_BF16");
        std::uint64_t line = 0;
        std::size_t bytes = sizeof(line);
        if (sysctlbyname("hw.cachelinesize", &line, &bytes, nullptr, 0) == 0 && line <= UINT32_MAX)
            c.cache_line_bytes = static_cast<unsigned>(line);
#elif defined(_WIN32)
        c.neon = IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE) != 0;
#ifdef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
        c.dotprod = c.neon && IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
#endif
#ifdef PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE
        c.i8mm = c.neon && IsProcessorFeaturePresent(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE) != 0;
#endif
#ifdef PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE
        c.fp16 = c.neon && IsProcessorFeaturePresent(PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE) != 0;
#endif
#ifdef PF_ARM_V86_BF16_INSTRUCTIONS_AVAILABLE
        c.bf16 = c.neon && IsProcessorFeaturePresent(PF_ARM_V86_BF16_INSTRUCTIONS_AVAILABLE) != 0;
#endif
#ifdef PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE
        c.sha2 = c.neon && IsProcessorFeaturePresent(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE) != 0;
#endif
#ifdef PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE
        c.crc32 = IsProcessorFeaturePresent(PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE) != 0;
#endif
#elif defined(__ARM_NEON)
        c.neon = true;
#endif
        if constexpr (std::endian::native != std::endian::little) {
            c.sha2 = false;
            c.crc32 = false;
        }
        return c;
    }();
    return cached;
}

}  // namespace strix::cpu::arch::neon
