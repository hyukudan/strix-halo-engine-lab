#pragma once
#include "types.hpp"
namespace strix::weight {
inline constexpr FormatId kBf16WeightStorage{"plain.bf16", 1};
inline constexpr FormatId kQ8WeightStorage{"gguf.q8_0", 1};
inline constexpr FormatId kQ8Planes4WeightStorage{"gguf.q8_0_planes4.strix", 1};
// Low-bit resident row storages produced at load from a BF16 matrix (strix/weight/host_lowbit.hpp layout).
inline constexpr FormatId kQ4G64WeightStorage{"strix.q4_g64", 1};
inline constexpr FormatId kQ6G64WeightStorage{"strix.q6_g64", 1};
inline constexpr FormatId kQ6P32WeightStorage{"strix.q6p32", 1};
// Strix pack storages for the host grouped reference. Native consumers are admitted separately.
inline constexpr FormatId kSP4WeightStorage{"strix.sp4", 1};
inline constexpr FormatId kSP3WeightStorage{"strix.sp3", 1};
inline constexpr FormatId kSP2WeightStorage{"strix.sp2", 1};
[[nodiscard]] inline unsigned strixpack_bits(FormatId id) noexcept {
    if (id == kSP2WeightStorage) return 2U;
    if (id == kSP3WeightStorage) return 3U;
    if (id == kSP4WeightStorage) return 4U;
    return 0U;
}
[[nodiscard]] inline bool is_strixpack_storage(FormatId id) noexcept { return strixpack_bits(id) != 0U; }
// Strix pack SP4 with the fixed 4-bit table {1,3,5,8,10,14,18,24} (strix/weight/host_lowbit.hpp sp::, 68 B per 128
// weights, one scale byte per 32): produced only by strix-lowbit-calib-pack (calibrated pack, never at load). The
// per-tensor base travels in the pack entry and reaches the consumers as ResidentMatrixView::outer_exponent.
inline constexpr FormatId kSP4TWeightStorage{"strix.sp4t", 1};
// Rotated micro-tiered rows (strix/weight/formats/rot_lut_g32.hpp: rot-lut4-g32-v1, 4.14 bit per weight at K = 2048, and
// rot-lut6-g32-v1, 6.14). Pack-only storages: produced by strix-rot-lut-pack-build from the source checkpoint, never at
// load, and admitted only through strix/weight/rot_lut_pack.hpp (LowbitPack::open refuses a pack that carries them, so
// no existing consumer can meet one). A pack payload is the row scales (rows x FP32 LE) followed by the tiles; the
// level table travels in the entry header.
inline constexpr FormatId kRotLut4G32WeightStorage{"strix.rot_lut4_g32", 1};
inline constexpr FormatId kRotLut6G32WeightStorage{"strix.rot_lut6_g32", 1};
// Self-describing H64 pair tiles. Distinct from the G32 row-scale pack ABI.
inline constexpr FormatId kRotLut325WeightStorage{"strix.rot_lut325_h64", 1};
[[nodiscard]] inline unsigned rot_lut_bits(FormatId id) noexcept {
    if (id.revision != 1U) return 0U;
    return id.name == kRotLut4G32WeightStorage.name ? 4U : id.name == kRotLut6G32WeightStorage.name ? 6U : 0U;
}
[[nodiscard]] inline bool is_rot_lut_storage(FormatId id) noexcept { return rot_lut_bits(id) != 0U; }
// A pack entry of the H64 pair tiles is one [rows, columns] matrix (one expert of a routed bank): the tiles alone, no
// tensor header and no row scales. Pack-only like the G32 storages, and admitted through the same loader.
[[nodiscard]] inline bool is_rot_lut325_storage(FormatId id) noexcept {
    return id.revision == 1U && id.name == kRotLut325WeightStorage.name;
}
// The 2.75-bit member of the H64 pair tiles (strix/core/rot_lut275.hpp): the same entry form, pack-only.
inline constexpr FormatId kRotLut275WeightStorage{"strix.rot_lut275_h64", 1};
[[nodiscard]] inline bool is_rot_lut275_storage(FormatId id) noexcept {
    return id.revision == 1U && id.name == kRotLut275WeightStorage.name;
}
// The 2.25-bit member of the H64 pair tiles (strix/core/rot_lut225.hpp): the same entry form, pack-only.
inline constexpr FormatId kRotLut225WeightStorage{"strix.rot_lut225_h64", 1};
[[nodiscard]] inline bool is_rot_lut225_storage(FormatId id) noexcept {
    return id.revision == 1U && id.name == kRotLut225WeightStorage.name;
}
// Any H64 pair storage.
[[nodiscard]] inline bool is_rot_lut_pair_storage(FormatId id) noexcept {
    return is_rot_lut325_storage(id) || is_rot_lut275_storage(id) || is_rot_lut225_storage(id);
}
inline constexpr std::uint64_t plain_linear = 1ull << 0;
inline constexpr std::uint64_t quantized_linear = 1ull << 1;
inline constexpr std::uint64_t transformed_linear = 1ull << 2;
inline constexpr std::uint64_t row_lookup = 1ull << 3;
inline constexpr std::uint64_t typed_auxiliary = 1ull << 4;
// Empty name means the reader does not recognise the wire type.
FormatId gguf_format(std::uint32_t) noexcept;
std::uint32_t gguf_type(FormatId) noexcept; // UINT32_MAX if not a GGUF wire alias
Status format_geometry(FormatId, const Parameters&, Geometry&);
Status validate_weight(const WeightView&);
Status validate_metadata(const WeightView&);
Status validate_binding(const Registry&, const WeightMapEntry&);
}
