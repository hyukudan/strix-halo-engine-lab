#pragma once

// Shared backend-neutral contract for NemoChonk-Flash-422B routed experts stored
// in the H64 rot-lut pair formats (rot-lut225 / rot-lut275 / rot-lut325).
//
// Flash-422B routed experts are 2-matrix (non-SwiGLU) MLPs:
//   W1: [hidden=7168, latent=1536]  with apply_sq_clamp(acc, kClamp=16.0f)
//   W2: [latent=1536, hidden=7168]  scaled by kRoutedScale=3.16f * router_weight
//
// All dimensions are exact multiples of 64 (and 256):
//   - W1 columns = 1536 = 24 * 64  -> 8 lanes/group, 4 rows/tile, 1792 panels, 3 steps
//   - W2 columns = 7168 = 112 * 64 -> 16 lanes/group, 2 rows/tile, 768 panels, 7 steps
//
// On-disk layer file format (magic "NCRTLT01", version 1):
//   [0, 64)                      LayerFileHeader (little-endian, 64-byte aligned)
//   [64, 64 + w1_bytes)          Contiguous W1 rot-lut tile bank [expert_count, hidden, latent]
//   [64 + w1_bytes, +w2_bytes)   Contiguous W2 rot-lut tile bank [expert_count, latent, hidden]
//
// Both HIP (gfx1151) and CUDA (sm_120) load the W1 and W2 tile banks directly into
// 64-byte-aligned device memory and dispatch through the shared rot-lut{225,275,325}
// launchers with zero padding or per-expert side tables.
// Home: shared (backend-neutral model contract + host reference).
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/core/rot_lut_pair.hpp"
#include "strix/weight/formats/microscaled.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::nemochonk::rot_lut {

inline constexpr std::uint32_t kLatent = 1536U;
inline constexpr std::uint32_t kHidden = 7168U;
inline constexpr std::uint32_t kExperts = 512U;
inline constexpr std::uint32_t kTopK = 10U;
inline constexpr std::uint32_t kMoeLayers = 36U;
inline constexpr float kRoutedScale = 3.16F;
inline constexpr float kClamp = 16.0F;

inline constexpr std::array<std::uint8_t, 8> kFileMagic{'N', 'C', 'R', 'T', 'L', 'T', '0', '1'};
inline constexpr std::uint32_t kFileVersion = 1U;
inline constexpr std::size_t kHeaderBytes = 64U;

enum class Bits : std::uint16_t {
    b225 = 225U,
    b275 = 275U,
    b325 = 325U,
};

[[nodiscard]] constexpr bool valid_bits(std::uint32_t v) noexcept {
    return v == 225U || v == 275U || v == 325U;
}

[[nodiscard]] constexpr std::optional<Bits> parse_bits(std::string_view text) noexcept {
    if (text == "225" || text == "rot-lut225" || text == "2.25") return Bits::b225;
    if (text == "275" || text == "rot-lut275" || text == "2.75") return Bits::b275;
    if (text == "325" || text == "rot-lut325" || text == "3.25") return Bits::b325;
    return std::nullopt;
}

[[nodiscard]] constexpr const char* bits_name(Bits b) noexcept {
    switch (b) {
    case Bits::b225: return "rot-lut225";
    case Bits::b275: return "rot-lut275";
    case Bits::b325: return "rot-lut325";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::string_view format_identity(Bits b) noexcept {
    switch (b) {
    case Bits::b225: return core::rot_lut225::kIdentity;
    case Bits::b275: return core::rot_lut275::kIdentity;
    case Bits::b325: return core::rot_lut325::kIdentity;
    }
    return {};
}

[[nodiscard]] constexpr unsigned tile_bytes(Bits b) noexcept {
    switch (b) {
    case Bits::b225: return core::rot_lut225::kTileBytes;  // 576 B (2.25 bpw)
    case Bits::b275: return core::rot_lut275::kTileBytes;  // 704 B (2.75 bpw)
    case Bits::b325: return core::rot_lut325::kTileBytes;  // 832 B (3.25 bpw)
    }
    return 0U;
}

[[nodiscard]] constexpr double bits_per_weight(Bits b) noexcept {
    return 8.0 * static_cast<double>(tile_bytes(b)) / static_cast<double>(core::rot_lut_pair::kTileWeights);
}

template <class ShapeT>
struct BankShapes {
    ShapeT w1{};  // [experts, hidden, latent]
    ShapeT w2{};  // [experts, latent, hidden]
    [[nodiscard]] constexpr bool valid() const noexcept { return w1.bytes() != 0U && w2.bytes() != 0U; }
    [[nodiscard]] constexpr std::size_t total_bytes() const noexcept { return w1.bytes() + w2.bytes(); }
};

template <class ShapeT>
[[nodiscard]] constexpr BankShapes<ShapeT> make_bank_shapes(std::uint32_t experts,
                                                            std::uint32_t hidden = kHidden,
                                                            std::uint32_t latent = kLatent) noexcept {
    return {ShapeT{hidden, latent, experts}, ShapeT{latent, hidden, experts}};
}

// Exact size accounting for Flash-422B (or any subset of layers / experts).
struct ByteSummary {
    std::uint64_t w1_bytes = 0;
    std::uint64_t w2_bytes = 0;
    std::uint64_t layer_bytes = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t mxfp4_layer_bytes = 0;
    std::uint64_t mxfp4_total_bytes = 0;
    std::uint64_t weights_per_layer = 0;
    std::uint64_t total_weights = 0;
    std::uint64_t groups_per_layer = 0;
};

[[nodiscard]] constexpr std::uint64_t planar_mxfp4_matrix_bytes(std::uint32_t rows, std::uint32_t cols) noexcept {
    return static_cast<std::uint64_t>(rows) * (cols / 2U) + static_cast<std::uint64_t>(rows) * (cols / 32U);
}

[[nodiscard]] constexpr ByteSummary byte_summary(Bits b,
                                                 std::uint32_t experts = kExperts,
                                                 std::uint32_t hidden = kHidden,
                                                 std::uint32_t latent = kLatent,
                                                 std::uint32_t layers = kMoeLayers) noexcept {
    ByteSummary s{};
    const std::uint64_t per_mat_w = static_cast<std::uint64_t>(experts) * hidden * latent;
    const std::uint64_t tb = tile_bytes(b);
    const std::uint64_t tw = core::rot_lut_pair::kTileWeights;
    if (tb == 0U || hidden % 64U != 0U || latent % 64U != 0U || experts == 0U) return s;
    const auto mat_bytes = [&](std::uint32_t r, std::uint32_t c) -> std::uint64_t {
        const std::uint64_t w = static_cast<std::uint64_t>(experts) * r * c;
        return (w / tw) * tb;
    };
    s.w1_bytes = mat_bytes(hidden, latent);
    s.w2_bytes = mat_bytes(latent, hidden);
    s.layer_bytes = s.w1_bytes + s.w2_bytes;
    s.total_bytes = s.layer_bytes * layers;
    const std::uint64_t mxfp4_exp = planar_mxfp4_matrix_bytes(hidden, latent) + planar_mxfp4_matrix_bytes(latent, hidden);
    s.mxfp4_layer_bytes = mxfp4_exp * experts;
    s.mxfp4_total_bytes = s.mxfp4_layer_bytes * layers;
    s.weights_per_layer = 2ULL * per_mat_w;
    s.total_weights = s.weights_per_layer * layers;
    s.groups_per_layer = s.weights_per_layer / core::rot_lut_pair::kGroup;
    return s;
}

// 64-byte little-endian header preceding contiguous W1 and W2 tile banks.
// V2 uses bits for W1 and flags for W2. Single-codec loaders must reject it.
inline constexpr std::uint32_t kSplitVersion = 2U;
struct alignas(64) LayerFileHeader {
    std::array<std::uint8_t, 8> magic = kFileMagic;
    std::uint32_t version = kFileVersion;
    std::uint16_t bits = 0;
    std::uint16_t flags = 0;
    std::uint32_t first_expert = 0;
    std::uint32_t expert_count = 0;
    std::uint32_t hidden = 0;
    std::uint32_t latent = 0;
    std::uint64_t w1_bytes = 0;
    std::uint64_t w2_bytes = 0;
    std::array<std::uint8_t, 16> reserved{};
};
static_assert(sizeof(LayerFileHeader) == kHeaderBytes);

[[nodiscard]] inline bool validate_header(const LayerFileHeader& h, std::string* err = nullptr) {
    const auto fail = [&](const char* msg) {
        if (err) *err = msg;
        return false;
    };
    if (h.magic != kFileMagic) return fail("invalid rot-lut layer magic");
    if (h.version != kFileVersion && h.version != kSplitVersion) return fail("unsupported rot-lut layer version");
    if (!valid_bits(h.bits)) return fail("invalid rot-lut width (expected 225, 275, or 325)");
    if (h.expert_count == 0U || h.hidden == 0U || h.latent == 0U) return fail("empty rot-lut layer dimensions");
    if (h.hidden % 64U != 0U || h.latent % 64U != 0U) return fail("rot-lut layer dimensions must be multiples of 64");
    const auto w2 = h.version == kSplitVersion ? h.flags : h.bits;
    if (!valid_bits(w2)) return fail("invalid W2 width");
    const Bits b = static_cast<Bits>(h.bits);
    const auto expected = byte_summary(b, h.expert_count, h.hidden, h.latent, 1U);
    if (h.w1_bytes != expected.w1_bytes || h.w2_bytes != byte_summary(static_cast<Bits>(w2), h.expert_count, h.hidden, h.latent, 1U).w2_bytes)
        return fail("rot-lut layer payload sizes disagree with header shape");
    for (const auto z : h.reserved)
        if (z != 0U) return fail("non-zero reserved bytes in rot-lut layer header");
    return true;
}

inline void write_layer_file(const std::string& path,
                             Bits bits,
                             std::uint32_t first_expert,
                             std::uint32_t expert_count,
                             std::uint32_t hidden,
                             std::uint32_t latent,
                             std::span<const std::uint8_t> w1_tiles,
                             std::span<const std::uint8_t> w2_tiles,
                             std::optional<Bits> w2_bits = {}) {
    LayerFileHeader hdr{};
    if (w2_bits && *w2_bits != bits) {
        hdr.version = kSplitVersion;
        hdr.flags = static_cast<std::uint16_t>(*w2_bits);
    }
    hdr.bits = static_cast<std::uint16_t>(bits);
    hdr.first_expert = first_expert;
    hdr.expert_count = expert_count;
    hdr.hidden = hidden;
    hdr.latent = latent;
    hdr.w1_bytes = w1_tiles.size();
    hdr.w2_bytes = w2_tiles.size();
    std::string err;
    if (!validate_header(hdr, &err)) throw std::invalid_argument("write_layer_file: " + err);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("write_layer_file: cannot open " + path);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(w1_tiles.data()), static_cast<std::streamsize>(w1_tiles.size()));
    out.write(reinterpret_cast<const char*>(w2_tiles.data()), static_cast<std::streamsize>(w2_tiles.size()));
    out.flush();
    if (!out) throw std::runtime_error("write_layer_file: short write on " + path);
}

[[nodiscard]] inline LayerFileHeader read_layer_header(std::ifstream& in, bool allow_split = false) {
    LayerFileHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (static_cast<std::size_t>(in.gcount()) != sizeof(hdr))
        throw std::runtime_error("read_layer_header: truncated header");
    std::string err;
    if (!validate_header(hdr, &err)) throw std::runtime_error("read_layer_header: " + err);
    if (!allow_split && hdr.version == kSplitVersion)
        throw std::runtime_error("read_layer_header: mixed W1/W2 requires a dual-codec reader");
    return hdr;
}

// Matches gguf_nano::apply_sq_clamp exactly: squared (tanh-clamped ReLU).
[[nodiscard]] inline float apply_sq_clamp(float v, float clamp) noexcept {
    if (clamp >= 0.0F) {
        v = std::max(v, 0.0F);
        if (clamp > 0.0F) v = clamp * std::tanh(v / clamp);
        v *= v;
    }
    return v;
}

// Decode a planar MXFP4+E8M0 matrix ([rows, cols/2] codes followed by [rows, cols/32] E8M0 scales)
// into row-major FP32 [rows, cols].
inline void decode_planar_mxfp4_matrix(std::span<const std::uint8_t> planar,
                                       std::uint32_t rows,
                                       std::uint32_t cols,
                                       std::span<float> out) {
    if (cols % 32U != 0U) throw std::invalid_argument("decode_planar_mxfp4_matrix: cols must be multiple of 32");
    const std::size_t code_bytes = std::size_t{rows} * (cols / 2U);
    const std::size_t scale_bytes = std::size_t{rows} * (cols / 32U);
    if (planar.size() < code_bytes + scale_bytes)
        throw std::invalid_argument("decode_planar_mxfp4_matrix: input buffer too small");
    if (out.size() < std::size_t{rows} * cols)
        throw std::invalid_argument("decode_planar_mxfp4_matrix: output buffer too small");
    const auto codes = planar.subspan(0U, code_bytes);
    const auto scales = planar.subspan(code_bytes, scale_bytes);
    const std::size_t row_codes = cols / 2U;
    const std::size_t row_scales = cols / 32U;
    for (std::uint32_t r = 0; r < rows; ++r) {
        weight::microscaled::decode_mxfp4_row_table(codes.subspan(std::size_t{r} * row_codes, row_codes),
                                                    scales.subspan(std::size_t{r} * row_scales, row_scales),
                                                    out.subspan(std::size_t{r} * cols, cols));
    }
}

// Uniform codec trait wrappers over the three H64 pair format namespaces.
struct Codec225 {
    using Shape = core::rot_lut225::Shape;
    using View = core::rot_lut225::View;
    using Image = core::rot_lut225::Image;
    using Tile = core::rot_lut225::Tile;
    static constexpr Bits kBits = Bits::b225;
    static Image pack(Shape s, std::span<const float> src) { return core::rot_lut225::pack(s, src); }
    static std::span<const std::uint8_t> bytes(std::span<const Tile> img) { return core::rot_lut225::bytes(img); }
    static void gemv_a8(View v, std::span<const std::int8_t> c, std::span<const float> st, unsigned r, std::span<float> o,
                        unsigned e = 0U) {
        core::rot_lut225::gemv_a8(v, c, st, r, o, e);
    }
};

struct Codec275 {
    using Shape = core::rot_lut275::Shape;
    using View = core::rot_lut275::View;
    using Image = core::rot_lut275::Image;
    using Tile = core::rot_lut275::Tile;
    static constexpr Bits kBits = Bits::b275;
    static Image pack(Shape s, std::span<const float> src) { return core::rot_lut275::pack(s, src); }
    static std::span<const std::uint8_t> bytes(std::span<const Tile> img) { return core::rot_lut275::bytes(img); }
    static void gemv_a8(View v, std::span<const std::int8_t> c, std::span<const float> st, unsigned r, std::span<float> o,
                        unsigned e = 0U) {
        core::rot_lut275::gemv_a8(v, c, st, r, o, e);
    }
};

struct Codec325 {
    using Shape = core::rot_lut325::Shape;
    using View = core::rot_lut325::View;
    using Image = core::rot_lut325::Image;
    using Tile = core::rot_lut325::Tile;
    static constexpr Bits kBits = Bits::b325;
    static Image pack(Shape s, std::span<const float> src) { return core::rot_lut325::pack(s, src); }
    static std::span<const std::uint8_t> bytes(std::span<const Tile> img) { return core::rot_lut325::bytes(img); }
    static void gemv_a8(View v, std::span<const std::int8_t> c, std::span<const float> st, unsigned r, std::span<float> o,
                        unsigned e = 0U) {
        core::rot_lut325::gemv_a8(v, c, st, r, o, e);
    }
};

// Host-side packer for a single 2-matrix planar MXFP4+E8M0 Flash-422B layer.
// Suitable for unit tests and small fixtures; for full 422B packing use the CUDA packer.
template <class Codec>
struct PackedHostLayer {
    typename Codec::Image w1;
    typename Codec::Image w2;
    typename Codec::Shape w1_shape{};
    typename Codec::Shape w2_shape{};
};

template <class Codec>
[[nodiscard]] PackedHostLayer<Codec> pack_planar_mxfp4_layer(std::span<const std::uint8_t> experts_blob,
                                                             std::uint32_t experts,
                                                             std::uint32_t hidden,
                                                             std::uint32_t latent,
                                                             std::size_t expert_stride = 0U) {
    const std::size_t w1_planar = static_cast<std::size_t>(planar_mxfp4_matrix_bytes(hidden, latent));
    const std::size_t w2_planar = static_cast<std::size_t>(planar_mxfp4_matrix_bytes(latent, hidden));
    const std::size_t stride = expert_stride ? expert_stride : (w1_planar + w2_planar);
    if (stride < w1_planar + w2_planar) throw std::invalid_argument("pack_planar_mxfp4_layer: stride too small");
    if (experts_blob.size() < std::size_t{experts} * stride)
        throw std::invalid_argument("pack_planar_mxfp4_layer: blob too small");

    const auto shapes = make_bank_shapes<typename Codec::Shape>(experts, hidden, latent);
    if (!shapes.valid()) throw std::invalid_argument("pack_planar_mxfp4_layer: shape not admitted by rot-lut");

    const std::size_t mat_floats = std::size_t{hidden} * latent;
    std::vector<float> w1_fp32(std::size_t{experts} * mat_floats);
    std::vector<float> w2_fp32(std::size_t{experts} * mat_floats);
    for (std::uint32_t e = 0; e < experts; ++e) {
        const auto slice = experts_blob.subspan(std::size_t{e} * stride, w1_planar + w2_planar);
        decode_planar_mxfp4_matrix(slice.subspan(0U, w1_planar), hidden, latent,
                                   std::span<float>(w1_fp32).subspan(std::size_t{e} * mat_floats, mat_floats));
        decode_planar_mxfp4_matrix(slice.subspan(w1_planar, w2_planar), latent, hidden,
                                   std::span<float>(w2_fp32).subspan(std::size_t{e} * mat_floats, mat_floats));
    }

    PackedHostLayer<Codec> out;
    out.w1_shape = shapes.w1;
    out.w2_shape = shapes.w2;
    out.w1 = Codec::pack(shapes.w1, w1_fp32);
    out.w2 = Codec::pack(shapes.w2, w2_fp32);
    return out;
}

// Host integer-evaluation reference for a single routed token across top_k experts.
template <class Codec>
void routed_moe_a8_reference(typename Codec::View w1_view,
                             typename Codec::View w2_view,
                             std::span<const float> x,
                             std::span<const std::uint32_t> routed_ids,
                             std::span<const float> routed_weights,
                             std::uint32_t first_expert,
                             std::uint32_t expert_count,
                             float clamp,
                             float routed_scale,
                             std::span<float> out) {
    const std::uint32_t hidden = w1_view.shape().rows;
    const std::uint32_t latent = w1_view.shape().columns;
    const auto top_k = static_cast<std::uint32_t>(routed_ids.size());
    std::vector<std::int8_t> x_codes(latent);
    std::vector<float> x_steps(latent / core::rot_lut_pair::kGroup);
    core::rot_lut_pair::stage_a8(x, latent, x_codes, x_steps);

    std::vector<float> h(hidden);
    std::vector<std::int8_t> h_codes(hidden);
    std::vector<float> h_steps(hidden / core::rot_lut_pair::kGroup);
    std::vector<float> y_slot(latent);
    std::fill(out.begin(), out.end(), 0.0F);

    for (std::uint32_t s = 0; s < top_k; ++s) {
        const std::uint32_t gid = routed_ids[s];
        if (gid < first_expert || gid >= first_expert + expert_count) continue;
        const std::uint32_t lid = gid - first_expert;
        Codec::gemv_a8(w1_view, x_codes, x_steps, 1U, h, lid);
        for (float& v : h) v = apply_sq_clamp(v, clamp);
        core::rot_lut_pair::stage_a8(h, hidden, h_codes, h_steps);
        Codec::gemv_a8(w2_view, h_codes, h_steps, 1U, y_slot, lid);
        const float coeff = routed_scale * routed_weights[s];
        for (std::uint32_t i = 0; i < latent; ++i) out[i] += coeff * y_slot[i];
    }
}

}  // namespace strix::nemochonk::rot_lut
