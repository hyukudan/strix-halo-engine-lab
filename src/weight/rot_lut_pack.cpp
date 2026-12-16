#include "strix/weight/rot_lut_pack.hpp"

#include "strix/weight/pack_source.hpp"

#include <cmath>
#include <utility>

namespace strix::weight::rot_lut {
namespace {

Status fail(Error code, std::string detail) { return {code, std::move(detail)}; }
const Status kOk{Error::ok, {}};

// The index rules of one entry (no payload access).
Status entry_admitted(const LowbitPackEntry& e) {
    const unsigned bits = width_of(e.storage);
    if (bits == 0U) return fail(Error::unsupported_arithmetic, e.tensor + ": not a rot-lut entry");
    if (e.coding.coder != identity_of(bits))
        return fail(Error::unsupported_arithmetic,
                    e.tensor + ": coder label " + e.coding.coder + " is not the identity " + std::string(identity_of(bits)));
    if (pair_width(bits)) {
        if (!e.rot_lut_header.empty() || e.sp_header)
            return fail(Error::malformed, e.tensor + ": a " + std::string(pair_name(bits)) + " entry carries no header");
        if (const auto want = pair_payload_bytes(bits, e.rows, e.columns); want == 0U || want != e.bytes)
            return fail(Error::malformed, e.tensor + ": payload size does not match the shape");
        return kOk;
    }
    if (const auto why = rot_lut_header_defect(e.storage, e.rot_lut_header); !why.empty())
        return fail(Error::malformed, e.tensor + ": " + why);
    std::uint64_t want = 0;
    if (const auto status = rot_lut_payload_bytes(e.storage, e.rows, e.columns, want); !status) return status;
    if (want != e.bytes) return fail(Error::malformed, e.tensor + ": payload size does not match the shape");
    return kOk;
}

std::string hex16(const Digest256& d) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string s;
    for (std::size_t i = 0; i < 8U; ++i) {
        s.push_back(digits[d.bytes[i] >> 4U]);
        s.push_back(digits[d.bytes[i] & 15U]);
    }
    return s;
}

}  // namespace

Status bind_matrix(const LowbitPack& pack, std::string_view tensor, PackMatrix& out) {
    out = {};
    if (pack.version() != PackVersion::checked)
        return fail(Error::unsupported_arithmetic, "a rot-lut matrix is bound from a checked pack (strix-lowbit-pack/v3) only");
    const auto* e = pack.entry(tensor);
    if (!e) return fail(Error::malformed, "pack has no tensor " + std::string(tensor));
    if (const auto status = entry_admitted(*e); !status) return status;
    if (is_rot_lut_pair_storage(e->storage))
        return fail(Error::malformed, e->tensor + ": a " + std::string(pair_name(width_of(e->storage))) +
                                          " entry has no row scales (bind_tiles is its loader)");
    MappedBytes mapping;
    if (const auto status = pack.map_tensor(tensor, mapping); !status) return status;
    if (mapping.bytes.size() != e->bytes) return fail(Error::malformed, e->tensor + ": short mapping");
    const auto* base = reinterpret_cast<const std::uint8_t*>(mapping.bytes.data());
    const std::size_t scale_bytes = static_cast<std::size_t>(e->rows) * 4U;
    if ((reinterpret_cast<std::uintptr_t>(base) & 3U) != 0U)
        return fail(Error::malformed, e->tensor + ": payload mapping is not 4-byte aligned");
    PackMatrix m;
    m.tensor = e->tensor;
    m.role = e->coding.role;
    m.bits = rot_lut_bits(e->storage);
    m.rows = static_cast<std::uint32_t>(e->rows);
    m.columns = static_cast<std::uint32_t>(e->columns);
    m.header = e->rot_lut_header;
    m.row_scales = {base, scale_bytes};
    m.tiles = {base + scale_bytes, static_cast<std::size_t>(e->bytes) - scale_bytes};
    m.source = e->source;
    m.calibration = e->coding.calibration;
    m.payload = e->payload;
    for (std::size_t r = 0; r < m.rows; ++r)
        if (!std::isfinite(m.row_scale(r)))
            return fail(Error::malformed, e->tensor + ": row scale " + std::to_string(r) + " is not finite");
    m.mapping = std::move(mapping);
    out = std::move(m);
    return kOk;
}

Status bind_matrix(const LowbitPack& pack, std::string_view tensor, const PackMatrixSource& source, PackMatrix& out) {
    out = {};
    const auto* e = pack.entry(tensor);
    if (!e) return fail(Error::malformed, "pack has no tensor " + std::string(tensor));
    // find() compares the shape and the source digest (and verifies the payload digest).
    std::optional<Slice> slice;
    if (const auto status = pack.find(tensor, e->storage, source, slice); !status) return status;
    return bind_matrix(pack, tensor, out);
}

namespace {

template <class View>
Status bind_pair_tiles(const LowbitPack& pack, std::string_view tensor, unsigned bits, BasicPackTiles<View>& out) {
    out = {};
    if (pack.version() != PackVersion::checked)
        return fail(Error::unsupported_arithmetic, "a rot-lut matrix is bound from a checked pack (strix-lowbit-pack/v3) only");
    const auto* e = pack.entry(tensor);
    if (!e) return fail(Error::malformed, "pack has no tensor " + std::string(tensor));
    if (const auto status = entry_admitted(*e); !status) return status;
    if (width_of(e->storage) != bits) return fail(Error::malformed, e->tensor + ": not a " + std::string(pair_name(bits)) + " entry");
    MappedBytes mapping;
    if (const auto status = pack.map_tensor(tensor, mapping); !status) return status;
    if (mapping.bytes.size() != e->bytes) return fail(Error::malformed, e->tensor + ": short mapping");
    const auto* base = reinterpret_cast<const std::uint8_t*>(mapping.bytes.data());
    BasicPackTiles<View> t;
    t.tensor = e->tensor;
    t.role = e->coding.role;
    t.shape = {static_cast<std::uint32_t>(e->rows), static_cast<std::uint32_t>(e->columns), 1U};
    t.tiles = {base, static_cast<std::size_t>(e->bytes)};
    t.source = e->source;
    t.payload = e->payload;
    // The tiles describe themselves: every one must carry this entry's shape and finite positive scales.
    try {
        if (View::open(t.tiles).shape() != t.shape)
            return fail(Error::malformed, e->tensor + ": the tiles describe another shape than the entry");
    } catch (const std::exception& error) {
        return fail(Error::malformed, e->tensor + ": " + error.what());
    }
    t.mapping = std::move(mapping);
    out = std::move(t);
    return kOk;
}

}  // namespace

Status bind_tiles(const LowbitPack& pack, std::string_view tensor, PackTiles& out) {
    return bind_pair_tiles(pack, tensor, kPairBits, out);
}
Status bind_tiles(const LowbitPack& pack, std::string_view tensor, PackTiles275& out) {
    return bind_pair_tiles(pack, tensor, kPair275Bits, out);
}
Status bind_tiles(const LowbitPack& pack, std::string_view tensor, PackTiles225& out) {
    return bind_pair_tiles(pack, tensor, kPair225Bits, out);
}

Status summarise(const LowbitPack& pack, PackSummary& out) {
    out = {};
    if (pack.version() != PackVersion::checked)
        return fail(Error::unsupported_arithmetic, "a rot-lut pack is the checked container version (strix-lowbit-pack/v3)");
    if (pack.entries().empty()) return fail(Error::malformed, "empty rot-lut pack");
    PackSummary s;
    for (const auto& e : pack.entries()) {
        if (const auto status = entry_admitted(e); !status) return status;
        const unsigned bits = width_of(e.storage);
        ++(bits == kPairBits      ? s.lut325_entries
           : bits == kPair275Bits ? s.lut275_entries
           : bits == kPair225Bits ? s.lut225_entries
           : bits == 4U           ? s.lut4_entries
                                  : s.lut6_entries);
        s.weights += e.rows * e.columns;
        s.payload_bytes += e.bytes;
    }
    const bool g32 = s.lut4_entries + s.lut6_entries != 0U;
    if (g32) s.identity = std::string(s.lut4_entries == 0U ? kLut6Identity : s.lut6_entries == 0U ? kLut4Identity : kMixedIdentity);
    if (s.lut325_entries + s.lut275_entries + s.lut225_entries != 0U) {
        std::string label;
        const auto add_width = [&](const char* w) {
            label += label.empty() ? std::string("rot-lut") + w : std::string("+") + w;
        };
        if (s.lut225_entries != 0U) add_width("225");
        if (s.lut275_entries != 0U) add_width("275");
        if (s.lut325_entries != 0U) add_width("325");
        s.identity = g32 ? label + "+" + s.identity : label + "-h64-pair-v1";
    }
    s.tag = s.identity + "@" + hex16(pack.identity());
    // The pair widths are below the 4-bit width, whose gate is TURBO: the same first gate until a receipt says FAST.
    s.first_gate = s.lut4_entries == 0U && s.lut325_entries == 0U && s.lut275_entries == 0U && s.lut225_entries == 0U ? "fast" : "turbo";
    out = std::move(s);
    return kOk;
}

Status open_pack(const std::string& path, const Digest256& checkpoint, std::shared_ptr<const LowbitPack>& pack,
                 PackSummary& summary, const Digest256* expected, bool trust_pinned_trailer) {
    pack.reset();
    summary = {};
    auto opened = std::make_shared<LowbitPack>();
    if (const auto status = LowbitPack::open_host(path, checkpoint, *opened); !status) return status;
    if (expected && opened->identity().bytes != expected->bytes)
        return fail(Error::stale_source, "rot-lut pack content does not match the pinned identity");
    if (const auto status = summarise(*opened, summary); !status) return status;
    if (trust_pinned_trailer) {
        if (!expected) return fail(Error::stale_source, "trusted pack requires a pinned identity");
    } else if (const auto status = opened->verify_identity(); !status) return status;
    pack = std::move(opened);
    return kOk;
}

}  // namespace strix::weight::rot_lut
