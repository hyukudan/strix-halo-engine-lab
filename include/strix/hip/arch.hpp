#pragma once
// Capability layer for AMD architectures (HIP backend, layer 3 of MODULAR BY DEVICE).
// Pure constexpr C++20: no HIP include, usable from host code, device code and host tests.
//
// A kernel or a host-side tuning rule reads its architecture constants from ArchCaps instead of literals, and picks a
// specialisation with ArchTraits<Target> / if constexpr on the capability fields, never on the model.
// Instruction availability for a compile pass stays in strix/hip_arch_caps.hpp (macro level, fail closed);
// this header describes the hardware budget and the memory kind of a named target.
//
// Values are the hardware budget of each target; only Gfx1151 is qualified. Other rows are declarations so code can be
// written against them; they do not qualify any tuning or numerical path.
#include <cstdint>
#include <string_view>

namespace strix::hip::arch {

enum class Target : std::uint8_t { Gfx1151, Gfx1200, Gfx1201, Gfx942, Gfx950, Unknown };
enum class Family : std::uint8_t { Rdna35, Rdna4, Cdna3, Cdna4, Unknown, Rdna3 };
// Matrix instruction family: WMMA (wave32, 16x16x16, RDNA) or MFMA (wave64, CDNA).
enum class Matrix : std::uint8_t { Wmma16Rdna3, Wmma16Rdna4, Mfma, None };
// Unified: device memory is host LPDDR (zero-copy and host-visible pointers are cheap, no PCIe hop).
// Discrete: device VRAM behind PCIe (host-visible pointers cross the link; weights need explicit residency).
enum class Memory : std::uint8_t { Unified, Discrete, Unknown };

struct ArchCaps {
    Target target;
    Family family;
    const char* name;
    unsigned wave_size;          // lanes per wave
    Matrix matrix;               // matrix instruction family
    unsigned matrix_m, matrix_n, matrix_k;  // f16 matrix tile of the primary instruction
    bool matrix_fp8;             // FP8 matrix inputs
    bool matrix_int4;            // packed IU4 matrix inputs
    unsigned lds_bytes;          // LDS per work-group
    unsigned vgprs_per_lane;     // architectural VGPR cap per lane
    unsigned compute_units;      // CUs of the reference part (tuning only)
    Memory memory;
    bool qualified;              // tuning and numerics measured on this target

    constexpr bool rdna3_wmma_wave32() const { return matrix == Matrix::Wmma16Rdna3; }
    constexpr bool rdna4_wmma() const { return matrix == Matrix::Wmma16Rdna4; }
    constexpr bool mfma() const { return matrix == Matrix::Mfma; }
    constexpr bool dpp_row_share_xmask() const {
        return family == Family::Rdna3 || family == Family::Rdna35 || family == Family::Rdna4;
    }
    constexpr bool native_exchange16() const { return rdna3_wmma_wave32(); }
    constexpr bool native_sudot4() const { return rdna3_wmma_wave32(); }
    constexpr bool native_udot4() const { return rdna3_wmma_wave32(); }
};

inline constexpr ArchCaps kGfx1151{Target::Gfx1151, Family::Rdna35, "gfx1151", 32U, Matrix::Wmma16Rdna3, 16U, 16U, 16U,
                                   false, true, 65536U, 256U, 40U, Memory::Unified, true};
inline constexpr ArchCaps kGfx1200{Target::Gfx1200, Family::Rdna4, "gfx1200", 32U, Matrix::Wmma16Rdna4, 16U, 16U, 16U,
                                   true, false, 65536U, 256U, 32U, Memory::Discrete, false};
inline constexpr ArchCaps kGfx1201{Target::Gfx1201, Family::Rdna4, "gfx1201", 32U, Matrix::Wmma16Rdna4, 16U, 16U, 16U,
                                   true, false, 65536U, 256U, 64U, Memory::Discrete, false};
inline constexpr ArchCaps kGfx942{Target::Gfx942, Family::Cdna3, "gfx942", 64U, Matrix::Mfma, 16U, 16U, 16U,
                                  true, false, 65536U, 512U, 304U, Memory::Discrete, false};
inline constexpr ArchCaps kGfx950{Target::Gfx950, Family::Cdna4, "gfx950", 64U, Matrix::Mfma, 16U, 16U, 32U,
                                  true, false, 163840U, 512U, 256U, Memory::Discrete, false};
inline constexpr ArchCaps kUnknown{Target::Unknown, Family::Unknown, "unknown", 0U, Matrix::None, 0U, 0U, 0U,
                                    false, false, 0U, 0U, 0U, Memory::Unknown, false};

constexpr const ArchCaps& caps(Target t) {
    switch (t) {
        case Target::Gfx1200: return kGfx1200;
        case Target::Gfx1201: return kGfx1201;
        case Target::Gfx942: return kGfx942;
        case Target::Gfx950: return kGfx950;
        case Target::Gfx1151: return kGfx1151;
        case Target::Unknown: break;
    }
    return kUnknown;
}

// A target ID can qualify its ISA with signed features. Refuse malformed or
// conflicting qualifiers before using the base ISA to select a kernel.
constexpr std::string_view base_name(std::string_view name) {
    const auto base = name.substr(0, name.find(':'));
    name.remove_prefix(base.size());
    bool xnack = false, sramecc = false;
    while (!name.empty()) {
        name.remove_prefix(1);
        const auto feature = name.substr(0, name.find(':'));
        if (!xnack && (feature == "xnack+" || feature == "xnack-")) xnack = true;
        else if (!sramecc && (feature == "sramecc+" || feature == "sramecc-")) sramecc = true;
        else return {};
        name.remove_prefix(feature.size());
    }
    return base;
}

constexpr Target target_from_name(std::string_view name) {
    name = base_name(name);
    constexpr Target known[] = {Target::Gfx1151, Target::Gfx1200, Target::Gfx1201,
                                Target::Gfx942, Target::Gfx950};
    for (const Target target : known) {
        if (name == caps(target).name) return target;
    }
    return Target::Unknown;
}

constexpr Family family_from_name(std::string_view name) {
    name = base_name(name);
    const Target target = target_from_name(name);
    if (target != Target::Unknown) return caps(target).family;
    if (name == "gfx1100" || name == "gfx1101" || name == "gfx1102" || name == "gfx1103") return Family::Rdna3;
    if (name == "gfx1150" || name == "gfx1152" || name == "gfx1153") return Family::Rdna35;
    return Family::Unknown;
}

// HIP reports WGPs on RDNA and CUs on GCN/CDNA.
constexpr unsigned compute_units_from(std::string_view arch, unsigned multiprocessors) {
    if (arch.size() < 5U || !arch.starts_with("gfx")) return 0U;
    const char major = arch[3];
    if (major == '1' && (arch[4] == '0' || arch[4] == '1' || arch[4] == '2')) return 2U * multiprocessors;
    if (major == '9') return multiprocessors;
    return 0U;
}

// hipDeviceProp_t::multiProcessorCount in named units. RDNA reports workgroup processors (WGPs, two CUs each);
// GCN/CDNA report CUs and have no WGP. A planner states which unit it budgets in: `compute_units` for a per-CU
// contract, `workgroup_processors` for a per-WGP one. `reported` is the raw count; a binding that budgets in it says
// so next to the use, because on RDNA it is half the CUs (gfx1151: 20 reported = 20 WGPs = 40 CUs).
struct ProcessorUnits {
    unsigned reported = 0U;              // multiProcessorCount as HIP returned it
    unsigned workgroup_processors = 0U;  // RDNA: reported; 0 on GCN/CDNA and for an unknown architecture
    unsigned compute_units = 0U;         // RDNA: 2 x reported; GCN/CDNA: reported; 0 for an unknown architecture

    constexpr bool operator==(const ProcessorUnits&) const = default;
};

constexpr ProcessorUnits processor_units_from(std::string_view arch, unsigned multiprocessors) {
    const unsigned units = compute_units_from(arch, multiprocessors);
    const bool wgp_report = units != 0U && units != multiprocessors;
    return {multiprocessors, wgp_report ? multiprocessors : 0U, units};
}

// The unit `reported` counts on this device: "wgp", "cu", or "unknown" (no report or not a HIP architecture name).
constexpr std::string_view reported_unit_name(const ProcessorUnits& units) {
    return units.workgroup_processors != 0U ? "wgp" : units.compute_units != 0U ? "cu" : "unknown";
}

enum class LaunchRequirement : std::uint8_t { Wave32, Rdna3Layout };

// An empty reason admits the instruction and layout contract only.
constexpr std::string_view launch_refusal(std::string_view name, unsigned wave_size,
                                           LaunchRequirement requirement) {
    const Family family = family_from_name(name);
    const bool legacy = family == Family::Rdna3 || family == Family::Rdna35;
    if (family == Family::Unknown) return "unknown HIP architecture";
    if (wave_size != 32U || family == Family::Cdna3 || family == Family::Cdna4) return "requires wave32 lane layout";
    if (requirement == LaunchRequirement::Rdna3Layout && !legacy)
        return "requires RDNA3/RDNA3.5 wave32 instruction and fragment layout";
    return {};
}

// A workgroup must consist of complete waves. Zero means no valid launch.
constexpr unsigned waves_per_block(Target target, unsigned threads) {
    const unsigned width = caps(target).wave_size;
    return width && threads <= 1024U && threads % width == 0U ? threads / width : 0U;
}

// Compile-time dispatch: template kernels take a Target parameter and read ArchTraits<T>::caps.
template <Target T>
struct ArchTraits {
    static constexpr ArchCaps value = caps(T);
    static constexpr bool wave32 = value.wave_size == 32U;
    static constexpr bool unified = value.memory == Memory::Unified;
};

// The tuning target of host-side selection rules. Stays Gfx1151 until a second target is qualified; changing it
// changes tuning decisions and needs its own measurement.
inline constexpr Target kTuningTarget = Target::Gfx1151;

// Host passes use the default; unsupported device passes expose no capabilities.
#if !defined(__HIP_DEVICE_COMPILE__) || !__HIP_DEVICE_COMPILE__
inline constexpr Target kCompileTarget = Target::Gfx1151;
#elif defined(__gfx1151__)
inline constexpr Target kCompileTarget = Target::Gfx1151;
#elif defined(__gfx1200__)
inline constexpr Target kCompileTarget = Target::Gfx1200;
#elif defined(__gfx1201__)
inline constexpr Target kCompileTarget = Target::Gfx1201;
#elif defined(__gfx942__)
inline constexpr Target kCompileTarget = Target::Gfx942;
#elif defined(__gfx950__)
inline constexpr Target kCompileTarget = Target::Gfx950;
#else
inline constexpr Target kCompileTarget = Target::Unknown;
#endif

using Tuning = ArchTraits<kTuningTarget>;

}  // namespace strix::hip::arch
