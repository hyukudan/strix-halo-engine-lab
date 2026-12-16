#pragma once
// rot-lut4-g32-v1 / rot-lut6-g32-v1 matrices in the shared low-bit pack container (strix/weight/lowbit_pack.hpp): the
// entry encoding, the pack identity and the loader. Host side, any model and backend.
//
// Entry. storage strix.rot_lut4_g32@1 / strix.rot_lut6_g32@1 (strix/weight/registry.hpp), rows x columns as the source
// matrix [outputs, inputs], the tensor header of formats/rot_lut_g32.hpp in the entry line, and the payload
//   row scales: rows x FP32 LE | tiles: rows x columns / 256 tiles (132 B lut4, 196 B lut6)
// at a 4096-aligned file offset, so both planes are 4-byte aligned in a mapping (the device tensor schedule loads a
// group's words as aligned words). The rows are in the rotated basis (W' = W R^T, iu4r-h256-v1): the consumer rotates
// its input once.
//
// Identity. The coder label of an entry is its numerical identity (rot-lut4-g32-v1 or rot-lut6-g32-v1): the label says
// which evaluation rule the bytes are for, never how they were chosen. What chose them (source bytes, calibration
// statistics, coder options) is covered by the source digest, the calibration digest and the payload digest of the
// entry, and by the pack's content identity. A pack is described by PackSummary::identity:
//   rot-lut6-g32-v1      every entry 6-bit      (the candidate for the FAST gate)
//   rot-lut4-g32-v1      every entry 4-bit
//   rot-lut4+6-g32-v1    both widths
// followed by '@' and the first 16 hex digits of the pack content identity in PackSummary::tag. A receipt quotes the
// tag; a binding pins the full content identity (CalibratedPackBinding).
//
// Admission. open_pack takes the checked container version only (strix-lowbit-pack/v3: per-entry payload digests and
// a whole-file digest), bound to the checkpoint it was coded from, and requires every entry to be a rot-lut matrix
// with the coder label of its storage. LowbitPack::open (the loader the engines use for their existing storages)
// refuses such a pack, so nothing consumes it unless a binding asks for this loader.
//
// rot-lut325 entries. A third width, written 325 wherever a width is a number (plan lines, receipts): storage
// strix.rot_lut325_h64@1, coder label rot-lut325-h64-pair-v1, no tensor header, and the payload is the tiles of one
// [rows, columns] matrix (strix/core/rot_lut325.hpp, 832 B per 2048 weights, 3.25 bit per weight all-in; the file
// offset is 4096-aligned, so the tiles are 64-byte aligned in a mapping). It is the form of routed expert banks: one
// entry per expert matrix, and a consumer assembles its resident bank from one core::rot_lut325::window per expert
// (a tensor-parallel rank keeps its output rows or its input groups). bind_matrix refuses such an entry (it has no row
// scales); bind_tiles is its loader. A pack with a 3.25-bit entry has first gate "turbo".
//
// rot-lut275 entries. The 2.75-bit member of the same tile family, width word 275: storage strix.rot_lut275_h64@1,
// coder label rot-lut275-h64-pair-v1, the same entry form (strix/core/rot_lut275.hpp, 704 B per 2048 weights) and the
// same loader, bind_tiles into PackTiles275. First gate "turbo".
// Home: shared (backend-neutral loading).
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"
#include "strix/weight/lowbit_pack.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::weight::rot_lut {

inline constexpr unsigned kPairBits = 325U;     // the width word of a rot-lut325 entry (3.25 bit per weight)
inline constexpr unsigned kPair275Bits = 275U;  // the width word of a rot-lut275 entry (2.75 bit per weight)
inline constexpr unsigned kPair225Bits = 225U;  // the width word of a rot-lut225 entry (2.25 bit per weight)
// Whether a width word names an H64 pair format (strix/core/rot_lut_pair.hpp).
[[nodiscard]] constexpr bool pair_width(unsigned bits) noexcept {
    return bits == kPairBits || bits == kPair275Bits || bits == kPair225Bits;
}
[[nodiscard]] constexpr FormatId storage_of(unsigned bits) noexcept {
    return bits == 4U ? kRotLut4G32WeightStorage : bits == 6U ? kRotLut6G32WeightStorage
         : bits == kPairBits ? kRotLut325WeightStorage : bits == kPair275Bits ? kRotLut275WeightStorage
         : bits == kPair225Bits ? kRotLut225WeightStorage : FormatId{{}, 0};
}
[[nodiscard]] constexpr std::string_view identity_of(unsigned bits) noexcept {
    return bits == 4U ? kLut4Identity : bits == 6U ? kLut6Identity
         : bits == kPairBits ? core::rot_lut325::kIdentity
         : bits == kPair275Bits ? core::rot_lut275::kIdentity
         : bits == kPair225Bits ? core::rot_lut225::kIdentity : std::string_view{};
}
// The name of a pair width in messages, and the payload bytes of one [rows, columns] matrix of it (0: not a shape of
// complete 64-column groups and tiles, or not a pair width).
[[nodiscard]] constexpr std::string_view pair_name(unsigned bits) noexcept {
    return bits == kPairBits ? "rot-lut325" : bits == kPair275Bits ? "rot-lut275" : bits == kPair225Bits ? "rot-lut225" : std::string_view{};
}
[[nodiscard]] constexpr std::uint64_t pair_payload_bytes(unsigned bits, std::uint64_t rows, std::uint64_t columns) noexcept {
    if (rows == 0U || rows > UINT32_MAX || columns > UINT32_MAX) return 0U;
    const auto r = static_cast<std::uint32_t>(rows), k = static_cast<std::uint32_t>(columns);
    return bits == kPairBits ? core::rot_lut325::Shape{r, k, 1U}.bytes()
         : bits == kPair275Bits ? core::rot_lut275::Shape{r, k, 1U}.bytes()
         : bits == kPair225Bits ? core::rot_lut225::Shape{r, k, 1U}.bytes() : 0U;
}
// The width word of a storage: 4, 6, kPairBits, kPair275Bits, kPair225Bits, or 0 for a storage this loader does not read.
[[nodiscard]] inline unsigned width_of(FormatId storage) noexcept {
    return is_rot_lut325_storage(storage) ? kPairBits
         : is_rot_lut275_storage(storage) ? kPair275Bits
         : is_rot_lut225_storage(storage) ? kPair225Bits : rot_lut_bits(storage);
}
inline constexpr std::string_view kMixedIdentity = "rot-lut4+6-g32-v1";
// A pack that also holds pair entries: the pair label ("rot-lut325", "rot-lut275" or "rot-lut275+325"), '+', then the
// identity of its G32 entries. A pack of pair entries only: the format's identity, or kPairBothIdentity for both.
inline constexpr std::string_view kPairMixedPrefix = "rot-lut325+";
inline constexpr std::string_view kPairBothIdentity = "rot-lut275+325-h64-pair-v1";

// Device bytes of `rows` rows of a `bits`-bit entry of `columns` inputs as a device matrix holds them (the HIP
// DeviceMatrix of strix/hip_rot_lut_launcher.hpp): the payload as stored (rows x FP32 row scales, then the rows'
// tiles), then the FP16 table (kTiers << bits halves) at the next 64-byte boundary. Zero for a width the format does
// not have. One rule for a whole entry and for a row window of it (a rank's vocabulary slice), so a receipt can state
// the bytes a load keeps and the bytes a window leaves on the host.
[[nodiscard]] constexpr std::uint64_t resident_bytes(unsigned bits, std::uint64_t columns, std::uint64_t rows) noexcept {
    if (bits != 4U && bits != 6U) return 0U;
    const std::uint64_t row_bytes = bits == 4U ? Lut4Storage::row_bytes(columns) : Lut6Storage::row_bytes(columns);
    const std::uint64_t payload = rows * 4U + rows * row_bytes;
    return (payload + 63U) / 64U * 64U + (std::uint64_t{kTiers} << bits) * 2U;
}

// The header and payload bytes of an entry.
struct EncodedMatrix {
    std::vector<std::uint8_t> header, payload;
};
template <unsigned Bits>
[[nodiscard]] EncodedMatrix encode_entry(const Image<Bits>& image) {
    using S = Storage<Bits>;
    EncodedMatrix out;
    out.header.resize(S::header_bytes);
    image.header.write(out.header.data());
    out.payload.resize(image.row_scale.size() * 4U + image.tiles.size());
    std::uint8_t* p = out.payload.data();
    for (const float s : image.row_scale) {
        const auto bits = __builtin_bit_cast(std::uint32_t, s);
        for (unsigned i = 0; i < 4U; ++i) *p++ = static_cast<std::uint8_t>(bits >> (8U * i));
    }
    std::copy(image.tiles.begin(), image.tiles.end(), p);
    return out;
}

// One admitted matrix of an open pack. The spans point into `mapping`, which keeps the payload resident.
struct PackMatrix {
    std::string tensor, role;
    unsigned bits = 0;
    std::uint32_t rows = 0, columns = 0;
    std::vector<std::uint8_t> header;          // Storage<bits>::header_bytes, validated
    MappedBytes mapping;
    std::span<const std::uint8_t> row_scales;  // rows x FP32 LE, 4-byte aligned
    std::span<const std::uint8_t> tiles;       // rows x row_bytes(), 4-byte aligned
    Digest256 source{}, calibration{}, payload{};

    [[nodiscard]] std::uint64_t row_bytes() const noexcept {
        return bits == 4U ? Lut4Storage::row_bytes(columns) : Lut6Storage::row_bytes(columns);
    }
    [[nodiscard]] float row_scale(std::size_t row) const noexcept {
        return __builtin_bit_cast(float, detail::load32(row_scales.data() + 4U * row));
    }
    // A host copy for the reference evaluations. Throws std::invalid_argument when Bits is not the entry's width.
    template <unsigned Bits>
    [[nodiscard]] Image<Bits> image() const {
        if (Bits != bits) throw std::invalid_argument("rot-lut: image width differs from the pack entry");
        Header<Bits> h;
        if (const char* why = Header<Bits>::read(header, h); *why != '\0') throw std::invalid_argument(why);
        Image<Bits> out(h, rows, columns);
        for (std::size_t r = 0; r < rows; ++r) out.row_scale[r] = row_scale(r);
        std::copy(tiles.begin(), tiles.end(), out.tiles.begin());
        return out;
    }
};

// Checks one entry and maps it: rot-lut storage, coder label == the storage identity, header rules, payload size,
// 4-byte alignment of both planes in the mapping, every row scale finite. The checked container verifies the payload
// digest on this first access. No entry for the tensor is Error::malformed.
[[nodiscard]] Status bind_matrix(const LowbitPack& pack, std::string_view tensor, PackMatrix& out);
// The same, and the entry must have been coded from exactly `source` (shape and source digest).
[[nodiscard]] Status bind_matrix(const LowbitPack& pack, std::string_view tensor, const PackMatrixSource& source,
                                 PackMatrix& out);

// One admitted pair matrix of an open pack: the tiles of a [rows, columns] matrix (one expert), 64-byte aligned in
// `mapping`. Every tile is checked against the shape (magic and dimension tags, finite positive scales). View is the
// format's checked view (core::rot_lut325::View, core::rot_lut275::View).
template <class View>
struct BasicPackTiles {
    using Shape = decltype(std::declval<const View&>().shape());
    std::string tensor, role;
    Shape shape{};
    MappedBytes mapping;
    std::span<const std::uint8_t> tiles;
    Digest256 source{}, payload{};
    [[nodiscard]] View view() const { return View::open(tiles); }
};
using PackTiles = BasicPackTiles<core::rot_lut325::View>;
using PackTiles275 = BasicPackTiles<core::rot_lut275::View>;
using PackTiles225 = BasicPackTiles<core::rot_lut225::View>;
// Checks one pair entry of that format and maps it. No entry for the tensor, or an entry of another storage, is
// Error::malformed.
[[nodiscard]] Status bind_tiles(const LowbitPack& pack, std::string_view tensor, PackTiles& out);
[[nodiscard]] Status bind_tiles(const LowbitPack& pack, std::string_view tensor, PackTiles275& out);
[[nodiscard]] Status bind_tiles(const LowbitPack& pack, std::string_view tensor, PackTiles225& out);

struct PackSummary {
    std::string identity;      // rot-lut6-g32-v1 | rot-lut4-g32-v1 | rot-lut4+6-g32-v1 | rot-lut{225,275,325,...}-h64-pair-v1 | ...
    std::string tag;           // identity '@' first 16 hex digits of the pack content identity
    std::string_view first_gate;  // "fast" for a pack of 6-bit entries only, "turbo" otherwise: the gate to run first
    std::size_t lut4_entries = 0, lut6_entries = 0, lut325_entries = 0, lut275_entries = 0, lut225_entries = 0;
    std::uint64_t weights = 0, payload_bytes = 0;
    [[nodiscard]] double bits_per_weight() const noexcept {
        return weights ? static_cast<double>(payload_bytes) * 8.0 / static_cast<double>(weights) : 0.0;
    }
};
// Index-only description of an open pack (no payload read). Error::unsupported_arithmetic when the pack is not the
// checked version or holds an entry that is not a rot-lut matrix with its identity label.
[[nodiscard]] Status summarise(const LowbitPack& pack, PackSummary& out);

// Opens a rot-lut pack bound to `checkpoint` (raw SHA-256 of the checkpoint the engine loads) and describes it.
// `expected` (optional): the pinned content identity of a receipt; a different pack is Error::stale_source.
[[nodiscard]] Status open_pack(const std::string& path, const Digest256& checkpoint,
                               std::shared_ptr<const LowbitPack>& pack, PackSummary& summary,
                               const Digest256* expected = nullptr, bool trust_pinned_trailer = false);

}  // namespace strix::weight::rot_lut
