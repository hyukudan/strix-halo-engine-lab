#pragma once

#include <cstdint>
#include <string_view>

namespace strix::lowprec {

enum class Device : std::uint8_t {
    unknown, rdna3, rdna35, rdna4, cdna3, cdna4, sm_80, sm_89, sm_90, sm_100, sm_120, cpu_reference,
    gfx1151 = rdna35, sm_86 = sm_80,
};
enum class InstructionFamily : std::uint8_t { none, rdna_wmma, cdna_mfma, nv_mma, nv_wgmma, nv_blackwell, scalar };
enum class MatrixClass : std::uint8_t {
    none, bf16, fp16, iu8, iu4, fp8_e4m3, fp8_e5m2, nvfp4, int8, int4,
    fp8_e4m3_fnuz, fp8_e5m2_fnuz, fp4, mxfp4, fp6,
};

[[nodiscard]] constexpr unsigned matrix_bit(MatrixClass matrix) noexcept {
    const auto index = static_cast<unsigned>(matrix);
    return index > 0U && index <= static_cast<unsigned>(MatrixClass::fp6) ? 1U << index : 0U;
}

struct InstructionTile {
    unsigned m = 0, n = 0, k = 0;

    constexpr bool operator==(const InstructionTile&) const noexcept = default;
};

struct DeviceCaps {
    Device device = Device::unknown;
    unsigned matrix_mask = 0;
    bool scalar_reference = false;
    InstructionFamily family = InstructionFamily::none;
    bool sparse_wmma = false;

    [[nodiscard]] constexpr bool supports(MatrixClass matrix) const noexcept {
        return (matrix_mask & matrix_bit(matrix)) != 0U;
    }

    // One available instruction shape for a class. Block scheduling and
    // alternative shapes are properties of the backend's binding.
    [[nodiscard]] constexpr InstructionTile instruction_tile(MatrixClass matrix) const noexcept {
        if (!supports(matrix)) return {};
        using enum MatrixClass;
        const bool half = matrix == bf16 || matrix == fp16;
        const bool narrow_float = matrix == fp4 || matrix == mxfp4 || matrix == fp6;
        switch (family) {
            case InstructionFamily::rdna_wmma: return {16, 16, 16};
            case InstructionFamily::cdna_mfma: return {16, 16, half ? 16U : narrow_float ? 128U : 32U};
            case InstructionFamily::nv_mma: return {16, 8, half ? 16U : 32U};
            case InstructionFamily::nv_wgmma: return {64, 8, half ? 16U : 32U};
            case InstructionFamily::nv_blackwell: {
                const bool scaled_fp4 = matrix == nvfp4 || matrix == mxfp4;
                const unsigned k = half ? 16U : scaled_fp4 ? 64U : 32U;
                const unsigned m = device == Device::sm_100 ? (scaled_fp4 ? 128U : 64U) : 16U;
                return {m, 8, k};
            }
            case InstructionFamily::none:
            case InstructionFamily::scalar: return {};
        }
        return {};
    }
};

// Hardware classes alone do not promise an operation binding or its quality.
// A backend may mask classes unavailable in its build or at runtime.
[[nodiscard]] constexpr DeviceCaps capabilities(Device device) noexcept {
    using enum MatrixClass;
    using Family = InstructionFamily;
    constexpr unsigned half = matrix_bit(bf16) | matrix_bit(fp16);
    constexpr unsigned rdna_int = matrix_bit(iu8) | matrix_bit(iu4);
    constexpr unsigned nv_int = matrix_bit(int8) | matrix_bit(int4);
    constexpr unsigned fp8 = matrix_bit(fp8_e4m3) | matrix_bit(fp8_e5m2);
    constexpr unsigned fnuz = matrix_bit(fp8_e4m3_fnuz) | matrix_bit(fp8_e5m2_fnuz);
    constexpr unsigned narrow_float = matrix_bit(fp4) | matrix_bit(mxfp4) | matrix_bit(fp6);
    switch (device) {
        case Device::rdna3:
        case Device::rdna35: return {device, half | rdna_int, false, Family::rdna_wmma};
        case Device::rdna4: return {device, half | rdna_int | fp8, false, Family::rdna_wmma, true};
        case Device::cdna3: return {device, half | matrix_bit(int8) | fnuz, false, Family::cdna_mfma};
        case Device::cdna4: return {device, half | matrix_bit(int8) | fp8 | narrow_float, false, Family::cdna_mfma};
        case Device::sm_80: return {device, half | nv_int, false, Family::nv_mma};
        case Device::sm_89: return {device, half | nv_int | fp8, false, Family::nv_mma};
        case Device::sm_90: return {device, half | matrix_bit(int8) | fp8, false, Family::nv_wgmma};
        case Device::sm_100:
        case Device::sm_120:
            return {device, half | matrix_bit(int8) | fp8 | narrow_float | matrix_bit(nvfp4), false, Family::nv_blackwell};
        case Device::cpu_reference: return {device, 0, true, Family::scalar};
        case Device::unknown: return {};
    }
    return {};
}

[[nodiscard]] constexpr Device device_for_gfx(std::string_view target) noexcept {
    const auto arch = target.substr(0, target.find(':'));
    if (arch == "gfx1100" || arch == "gfx1101" || arch == "gfx1102" || arch == "gfx1103") return Device::rdna3;
    if (arch == "gfx1150" || arch == "gfx1151" || arch == "gfx1152" || arch == "gfx1153") return Device::rdna35;
    if (arch == "gfx1200" || arch == "gfx1201") return Device::rdna4;
    if (arch == "gfx940" || arch == "gfx941" || arch == "gfx942") return Device::cdna3;
    if (arch == "gfx950") return Device::cdna4;
    return Device::unknown;
}

[[nodiscard]] constexpr Device device_for_sm(unsigned major, unsigned minor) noexcept {
    switch (major) {
        case 8:
            if (minor == 0U || minor == 6U || minor == 7U) return Device::sm_80;
            if (minor == 9U) return Device::sm_89;
            break;
        case 9: if (minor == 0U) return Device::sm_90; break;
        case 10: if (minor == 0U || minor == 3U) return Device::sm_100; break;
        case 12: if (minor == 0U || minor == 1U) return Device::sm_120; break;
        default: break;
    }
    return Device::unknown;
}

} // namespace strix::lowprec
