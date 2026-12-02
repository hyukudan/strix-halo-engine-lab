#pragma once
// FAST W4A4 operand class of the grouped expert projection (Home: shared, backend-neutral moe_core contract; the sm_120 body is
// src/cuda/core/arch/sm120/grouped_w4a4.cuh, a backend without a block-scaled FP4 tensor instruction declines by name).
//
// Same plan, tiles and outputs as grouped_microscaled (TileRows of <= 128 routed rows of one expert, FP32 [rows][outputs]); only
// the activation operand changes: instead of BF16 rows each tile row reads an NVFP4 image of the same assignment row, made once
// per projection input by the family's activation quantiser (one FP32 scale per row, rs = amax / 2688; per 16 inputs an E4M3
// scale and 16 E2M1 codes; the rule of strix/cuda/core/nvfp4_tile.hpp, stored canonically: codes [rows][K/2] low nibble first,
// scales [rows][K/16]). NVFP4 weights are consumed as stored (PackedMatrix codes / block scales), with no decode.
//
// Arithmetic identity "grouped-nvfp4-w4a4-f32-v1": per (row, output) the exact E2M1 x E4M3 products are summed in FP32 by the
// tensor core over 64-input blocks in ascending order (order inside a block not specified by the ISA, deterministic for one
// plan), then y = acc * (outer_scale * rs[row]) with IEEE single rounding. Bits differ from the BF16 tile: FAST class only.
#include "core/mxfp8_quant.hpp"
#include "moe_core/grouped_microscaled_rows.hpp"
#include "moe_core/nvfp4_act_rule.hpp"
#include "strix/env_flags.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::moe_core::grouped_w4a4 {

namespace packed = strix::weight::microscaled;
using grouped_microscaled::TileRows;

inline constexpr const char* kArithmeticId = "grouped-nvfp4-w4a4-f32-v1";
inline constexpr float kRowScaleDiv = 2688.0F;  // 6 * 448: a block scale never saturates
inline constexpr unsigned kTileRows = 128U;     // routed rows per CTA
// Rows per plan tile: a tile above kTileRows rows would run as row slices of kTileRows (grid y). An output element's bits do not
// depend on its row or slice position (one thread's MMA chain over the 64-input blocks in ascending order), so any plan tile
// size gives the bits of any other.
inline constexpr unsigned kMaxTileRows = 128U;
inline constexpr unsigned kTileOutputs = 128U;
inline constexpr unsigned kInputBlock = 128U;   // inputs per pipeline stage (two 64-input MMA blocks)
inline constexpr unsigned kGroup = 16U;

// Scheduling only. Stage zero resolves the depth from the tile geometry
// and activation terms. K panels and the reduction order are fixed.
struct Tile {
    unsigned rows = kTileRows;
    unsigned outputs = kTileOutputs;
    unsigned stages = 0U;

    constexpr bool operator==(const Tile&) const = default;
};

constexpr bool valid_tile(Tile tile) {
    if (tile.rows == 16U || tile.rows == 32U)
        return tile.outputs == kTileOutputs && (tile.stages == 0U || tile.stages == 2U);
    return (tile.rows == 64U || tile.rows == kTileRows) &&
           (tile.outputs == 64U || tile.outputs == kTileOutputs) &&
           (tile.stages == 0U || (tile.stages >= 2U && tile.stages <= 4U));
}

// The device plan supplies a conservative maximum. A short tile avoids
// staging inactive rows, while a large tile reads its expert panel once.
constexpr unsigned decode_tile_rows(unsigned max_tile_rows) {
    if (max_tile_rows == 0U || max_tile_rows > 64U) return kTileRows;
    return max_tile_rows <= 16U ? 16U : 64U;
}

constexpr unsigned decode_tile_stages(unsigned rows) {
    if (rows <= 32U) return 2U;
    return rows == 64U ? 3U : 4U;
}

// Resolve the automatic native decode form. The launchers may still accept
// explicit tiles from operator fixtures and non-decode callers.
constexpr Tile select_decode_tile(Tile tile, unsigned max_tile_rows, bool adaptive) {
    if (!adaptive || tile != Tile{}) return tile;
    const auto rows = decode_tile_rows(max_tile_rows);
    return {rows, kTileOutputs, rows == kTileRows ? 0U : decode_tile_stages(rows)};
}

inline bool adaptive_decode_rows_enabled() {
    static const bool enabled = ::strix::env_flag_default_on("STRIX_CUDA_MOE_ADAPTIVE_ROWS");
    return enabled;
}

// Activation operand class of a grouped projection pair (backend-neutral trait; bf16 = grouped_microscaled, the default).
//   nvfp4          both projections on the NVFP4 image, group scale rule nearest@1 (identity grouped-nvfp4-w4a4-f32-v1).
//   nvfp4_mse      both projections on the NVFP4 image, scale rule mse@1 (moe_core/nvfp4_act_rule.hpp); same GEMM identity.
//   nvfp4_mse_gate_up W4A4 gate-up (mse@1) and the down projection on BF16 activations (the grouped_microscaled down of bf16):
//                  removes the down input's share of the activation error at the cost of the down GEMM's FP4 rate.
//   nvfp4_mse_r2_gate_up  gate-up input as TWO NVFP4 terms (two-term rule r2@1 of moe_core/nvfp4_act_rule.hpp, mse@1 each),
//                  down input one term (mse@1); both projections on the FP4 MMA. Two terms cost two FP4 passes of that
//                  projection.
//   nvfp4_mse_r2   both projection inputs as two NVFP4 terms (mse@1 each).
//   nvfp4_r2       both projection inputs as two NVFP4 terms, scale rule nearest@1 for each term (no scale search).
//   iu4_rot        the rotated integer class of the same projections (moe_core/grouped_iu4a4.hpp, grouped-iu4a4-rot-v1:
//                  rotated IU4 expert images + A4 activations on integer 4-bit WMMA): a HIP value; this NVFP4 class declines it
//                  (the BF16 tile runs) and a backend without the integer class declines it as well.
// Two terms: the image row holds [term 1 | term 2] (codes 2 x K/2 bytes, scales 2 x K/16, one row scale), and the projection
// sums q1 W + q2 W in one K sweep (each stored weight fragment is loaded once and feeds both terms' MMAs): same instruction,
// same stored weights, K/128 pipeline stages.
enum class Activations : std::uint8_t {
    bf16, nvfp4, nvfp4_mse, nvfp4_mse_gate_up, nvfp4_mse_r2_gate_up, nvfp4_mse_r2, nvfp4_r2, iu4_rot, mxfp8, mxfp8_r2
};
// The prompt policy can pair the MXFP8 trait with the qualified NVFP4 r2
// class. Resolve the actual operand class once for each bank.
constexpr bool uses_mxfp8(Activations a) { return a == Activations::mxfp8 || a == Activations::mxfp8_r2; }
constexpr Activations for_weight_format(Activations a, packed::MatrixFormat format) {
    if (!uses_mxfp8(a)) return a;
    if (format == packed::MatrixFormat::mxfp8) return Activations::mxfp8;
    return a == Activations::mxfp8_r2 ? Activations::nvfp4_r2 : Activations::bf16;
}

using ScaleRule = nvfp4_act::ScaleRule;
inline constexpr unsigned kMaxTerms = 2U;
constexpr bool w4a4_gate_up(Activations a) {
    return a != Activations::bf16 && a != Activations::iu4_rot && !uses_mxfp8(a);
}
constexpr bool w4a4_down(Activations a) {
    return w4a4_gate_up(a) && a != Activations::nvfp4_mse_gate_up;
}
constexpr ScaleRule scale_rule(Activations a) {
    return a == Activations::nvfp4 || a == Activations::nvfp4_r2 ? ScaleRule::nearest : ScaleRule::mse;
}
constexpr unsigned terms_gate_up(Activations a) {
    return a == Activations::nvfp4_mse_r2_gate_up || a == Activations::nvfp4_mse_r2 || a == Activations::nvfp4_r2 ? 2U : 1U;
}
constexpr unsigned terms_down(Activations a) { return a == Activations::nvfp4_mse_r2 || a == Activations::nvfp4_r2 ? 2U : 1U; }
constexpr const char* identity(Activations a) {
    return a == Activations::bf16 ? "bf16" : a == Activations::nvfp4 ? "nvfp4-nearest@1"
         : a == Activations::nvfp4_mse ? "nvfp4-mse@1" : a == Activations::nvfp4_mse_gate_up ? "nvfp4-mse-gate-up@1"
         : a == Activations::nvfp4_mse_r2_gate_up ? "nvfp4-mse-r2-gate-up@1" : a == Activations::nvfp4_mse_r2 ? "nvfp4-mse-r2@1"
         : a == Activations::nvfp4_r2 ? "nvfp4-r2@1"
         : a == Activations::mxfp8 ? "grouped-mxfp8-w8a8-f32-fused@1"
         : a == Activations::mxfp8_r2 ? "grouped-mxfp8-w8a8-f32-fused+nvfp4-r2@1" : "iu4a4-rot@1";
}

enum class Leg : std::uint8_t { gate_up, down };

// The caller supplies records for one device and one kernel-image catalogue.
// Rates include operand preparation and the selected projection epilogue.
struct TileRegime {
    grouped_microscaled::RowHistogram rows{};
    unsigned n{}, k{};
    std::size_t workspace_bytes{};
    Activations activations = Activations::bf16;
    Leg leg = Leg::gate_up;

    constexpr bool operator==(const TileRegime&) const = default;
};

struct TileReceipt {
    TileRegime regime{};
    Tile tile{};
    std::uint64_t time_ns{};
};

constexpr Tile resolve_tile(const TileRegime& regime, std::uint64_t incumbent_ns,
                            std::span<const TileReceipt> receipts, std::span<const Tile> images) {
    const bool uses_w4a4 = regime.leg == Leg::gate_up ? w4a4_gate_up(regime.activations)
                                                     : w4a4_down(regime.activations);
    Tile best{};
    if (!uses_w4a4 || !regime.rows.live_rows || !incumbent_ns ||
        !regime.n || !regime.k || regime.k % kInputBlock != 0U) return best;
    for (const auto& receipt : receipts) {
        bool bound = false;
        for (const auto& image : images) bound |= receipt.tile == image;
        if (receipt.regime == regime && valid_tile(receipt.tile) && regime.n % receipt.tile.outputs == 0U &&
            bound && receipt.time_ns && receipt.time_ns < incumbent_ns) {
            best = receipt.tile;
            incumbent_ns = receipt.time_ns;
        }
    }
    return best;
}

// Canonical activation planes (device addresses). Row a holds assignment
// a or token a. MXFP8 uses one byte per value and one UE8M0 byte per 32 values.
struct Image {
    std::uint8_t* codes{};
    std::uint8_t* scales{};
    float* row_scale{};
    std::size_t code_row{};   // bytes
    std::size_t scale_row{};  // bytes
};

// Bytes of an image of `rows` rows of `width` inputs in `terms` terms at offset 0 of a 256-byte aligned buffer (codes, scales,
// row scales). Term t of a row starts at code byte t * width / 2 and scale byte t * width / 16 of that row.
struct ImageLayout {
    std::size_t codes{}, scales{}, row_scale{}, bytes{};
};
constexpr std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1U) / a * a; }
constexpr ImageLayout image_layout(std::size_t rows, unsigned width, unsigned terms = 1U) {
    ImageLayout l{};
    l.codes = 0U;
    l.scales = align_up(rows * terms * (width / 2U), 256U);
    l.row_scale = align_up(l.scales + rows * terms * (width / kGroup), 256U);
    l.bytes = align_up(l.row_scale + rows * sizeof(float), 256U);
    return l;
}
// Bytes of the one NVFP4 image buffer an operand class needs for `rows` assignment rows: both projection inputs reuse it in
// stream order, so the larger of the gate-up input image (hidden, terms_gate_up) and the down input image (intermediate,
// terms_down). One-term classes (and bf16): exactly the one-term layouts' maximum, whether or not down runs W4A4.
constexpr std::size_t image_bytes(Activations a, std::size_t rows, unsigned hidden, unsigned intermediate) {
    const auto gate_up = image_layout(rows, hidden, terms_gate_up(a)).bytes;
    const auto down = image_layout(rows, intermediate, terms_down(a)).bytes;
    return gate_up > down ? gate_up : down;
}
inline Image make_image(std::uint8_t* base, std::size_t rows, unsigned width, unsigned terms = 1U) {
    const auto l = image_layout(rows, width, terms);
    return {base + l.codes, base + l.scales, reinterpret_cast<float*>(base + l.row_scale), terms * (width / 2U),
            terms * (width / kGroup)};
}

// MXFP8 gate-up reads the token image while it writes the disjoint down
// image. Gate and up accumulators cover paired channel groups. Each completed
// block of 32 channels is softcapped, BF16-rounded and encoded in the store.
inline constexpr unsigned kMxGroup = core::mxfp8_quant::kBlock;
inline constexpr unsigned kMxStageInputs = 64U;
constexpr ImageLayout mxfp8_layout(std::size_t rows, unsigned width) {
    ImageLayout l{};
    l.scales = align_up(rows * width, 256U);
    l.bytes = align_up(l.scales + rows * (width / kMxGroup), 256U);
    return l;
}
inline Image make_mxfp8_image(std::uint8_t* base, std::size_t rows, unsigned width) {
    const auto l = mxfp8_layout(rows, width);
    return {base, base + l.scales, nullptr, width, width / kMxGroup};
}
constexpr std::size_t mxfp8_image_bytes(std::size_t tokens, std::size_t assignments,
                                        unsigned hidden, unsigned intermediate) {
    return mxfp8_layout(tokens, hidden).bytes + mxfp8_layout(assignments, intermediate).bytes;
}

inline bool fits_mxfp8_image(const Image& image, unsigned width) {
    return width >= kInputBlock && width % kInputBlock == 0U && image.codes && image.scales &&
           image.code_row >= width && image.code_row % 16U == 0U &&
           image.scale_row >= width / kMxGroup && image.scale_row % 4U == 0U &&
           reinterpret_cast<std::uintptr_t>(image.codes) % 16U == 0U &&
           reinterpret_cast<std::uintptr_t>(image.scales) % 4U == 0U;
}

inline bool fits_mxfp8_matrix(const packed::PackedMatrix& w, unsigned inputs, unsigned outputs) {
    return grouped_microscaled::fits_small_matrix(w, inputs, outputs) && outputs % kTileOutputs == 0U;
}

// A grouped projection over the plan's tiles whose input rows are taken from `input`: tile t reads image rows
// first + r, first = (tiles[t].input - row_base) / tiles[t].input_row (the tile's BF16 address is used as an index only and is
// never dereferenced). With row_index, tile row first + r reads image row row_index[first + r] instead: a token image (one
// quantised row per token, the plan's assignment -> token map as the index) gives every assignment of a token the same codes,
// scales and row scale as an image quantised per assignment from the gathered rows, so the outputs keep their bits.
// terms 2: image rows hold [q1 | q2] of tiles.inputs each; the projection sums both against the same weights.
struct Args {
    grouped_microscaled::Args tiles;
    const std::uint16_t* row_base{};
    Image input;
    const std::uint32_t* row_index{};  // optional
    unsigned terms{1U};
    Tile tile{};
    // Optional W8A8 gate-up epilogue. The output row uses assignment order.
    Image activated{};
    // Marks a block-scaled decode/verify launch for CUDA scheduling policies.
    bool adaptive_decode_rows = false;
    // Optional NVFP4 gate-up epilogue. Write the compact BF16 activation to
    // tiles.rebase_to in assignment order, with tiles.outputs / 2 elements per row.
    bool store_bf16_activation = false;
};

// Quantiser launch: dst row a = quantise(source row (index ? index[a] : a)), rows x width.
template <class T>
struct QuantizeArgs {
    const T* source{};
    std::size_t source_row{};         // elements
    const std::uint32_t* index{};     // optional
    unsigned rows{};
    unsigned width{};
    Image output;
    const unsigned* failure{};
    unsigned terms{1U};  // 2: term 2 = the image of the residual (nvfp4_act::residual) at the same row scale and scale rule
};
constexpr bool valid_terms(unsigned terms) { return terms >= 1U && terms <= kMaxTerms; }

inline bool fits_image(const Image& image, unsigned width) {
    return image.codes && image.scales && image.row_scale && width % kInputBlock == 0U &&
           image.code_row >= width / 2U && image.code_row % 16U == 0U && image.scale_row >= width / kGroup &&
           image.scale_row % 8U == 0U && reinterpret_cast<std::uintptr_t>(image.codes) % 16U == 0U &&
           reinterpret_cast<std::uintptr_t>(image.scales) % 8U == 0U &&
           reinterpret_cast<std::uintptr_t>(image.row_scale) % 4U == 0U;
}

// Quantiser output admission: the base width obeys the projection's input rule (positive, a multiple of kInputBlock) before
// the term-expanded row is checked against the image, so no quantiser accepts an image its projection rejects.
inline bool fits_quantize(const Image& image, unsigned width, unsigned terms) {
    return width > 0U && width % kInputBlock == 0U && valid_terms(terms) && width <= ~0U / terms &&
           fits_image(image, width * terms);
}

inline bool fits(const Args& args) {
    return valid_tile(args.tile) && grouped_microscaled::fits_args(args.tiles, kInputBlock, args.tile.outputs) && args.row_base &&
           args.tiles.max_tile_rows <= kMaxTileRows &&
           valid_terms(args.terms) && args.tiles.inputs <= ~0U / args.terms &&
           fits_image(args.input, args.tiles.inputs * args.terms) &&
           (!args.store_bf16_activation || (args.tiles.rebase_to && args.terms == 1U && args.tile.outputs == kTileOutputs &&
             (args.tile.stages == 0U || args.tile.stages == decode_tile_stages(args.tile.rows)) &&
             std::isfinite(args.tiles.gate_cap) && args.tiles.gate_cap > 0.F &&
             std::isfinite(args.tiles.up_cap) && args.tiles.up_cap > 0.F));
}

inline bool fits_mxfp8(const Args& args) {
    const auto& tiles = args.tiles;
    if (!valid_tile(args.tile) || args.tile.outputs != kTileOutputs || args.tile.stages != 0U ||
        !grouped_microscaled::fits_args(tiles, kInputBlock, kTileOutputs) || !args.row_base ||
        tiles.max_tile_rows > kMaxTileRows || args.terms != 1U || args.store_bf16_activation || !fits_mxfp8_image(args.input, tiles.inputs))
        return false;
    if (!args.activated.codes) return !args.activated.scales;
    return args.activated.codes != args.input.codes &&
           fits_mxfp8_image(args.activated, tiles.outputs / 2U) &&
           std::isfinite(tiles.gate_cap) && tiles.gate_cap > 0.F &&
           std::isfinite(tiles.up_cap) && tiles.up_cap > 0.F;
}

// Admission of one tile: an NVFP4 matrix whose code and scale rows start on 16- / 8-byte boundaries (stage copies of 64 code
// bytes and 8 scale bytes per row), plus the grouped_microscaled tile rules.
inline bool fits_tile(const TileRows& tile, unsigned inputs, unsigned outputs) {
    const auto& w = tile.weights;
    return outputs % kTileOutputs == 0U && inputs % kInputBlock == 0U &&
           grouped_microscaled::fits_rows<packed::MatrixFormat::nvfp4>(tile, inputs, outputs, kInputBlock, kMaxTileRows) &&
           reinterpret_cast<std::uintptr_t>(w.codes) % 16U == 0U &&
           reinterpret_cast<std::uintptr_t>(w.block_scales) % 8U == 0U;
}

}  // namespace strix::moe_core::grouped_w4a4
