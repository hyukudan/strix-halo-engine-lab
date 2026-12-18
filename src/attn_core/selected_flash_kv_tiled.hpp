#pragma once
// KV source trait of the selected-key flash attend (hip_qsa_fast_prefill.inc): where the loader waves of one chunk
// (4 selected blocks = 16 token slots of one kv head) read their K and V words.
//
//   rows_bf16    the incumbent: token-major BF16 rows [K heads | V heads]. A block's 4 tokens are 4 rows apart
//                (2 x kv_heads x head_dim x 2 bytes each), K and V of a token are kv_heads x head_dim x 2 bytes apart,
//                and the loader transposes the 4 x 8 V values of a task into the staged [feature][slot] tile.
//   tiled_bf16   the block-tiled image of attn_core/paged_kv_block_tiled.hpp, form exact_bf16: the 4 tokens of a block
//                are adjacent per 16-feature K tile and per V feature. A V task (one block, 8 features) is one 64-byte
//                run of 8 VLoadHoist groups already in staged order, so the loader converts and stores without the
//                transposition; a K task is one 16-byte word of the block's 2 KiB (per kv head) run. Same BF16 bits,
//                same BF16 -> FP16 statement, so the staged tiles and every later statement are the incumbent's.
//   tiled_f16v   the same image, form fast_f16v: K as tiled_bf16; V is stored as binary16 (round to nearest even of
//                the BF16 value, the store statement of paged_kv_block_tiled) and staged as stored. It equals the
//                incumbent's staged V wherever the BF16 value is zero or a binary16 normal; below 2^-14 the incumbent
//                truncates and above 65504 it saturates, so this form is a separate identity (a bit-changing lever).
//
// The image is the page layout of strix/session/paged_kv_pool.hpp with one layer and consecutive physical pages
// (page p holds positions [64 p, 64 p + 64)): the bytes append_rows_reference<Kind> writes through an identity page
// table. A solo slot of the paged pool has this shape (its readers hoist one base pointer), so the same loader reads
// either a per-call image of the contiguous KV or a pool arena.
//
// Stale bytes. Tokens at or past the image's length are not written; the loader stages a slot as +0.0 unless its token
// is below the tile's visible prefix (the incumbent's rule), so a stale token is never an operand.
//
// This header is addressing and word statements only (host and device); the HIP bodies are in
// hip_qsa_fast_prefill.inc. The host reference below is the oracle of tests/selected_flash_kv_tiled_tests.cpp.
#include "paged_kv_block_tiled.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SFKT_HD __host__ __device__
#else
#define STRIX_SFKT_HD
#endif

namespace strix::attn_core::selected_flash_kv {

namespace bt = strix::attn_core::paged_kv_block_tiled;
namespace pkv = strix::session::paged_kv;

enum class Source : std::uint32_t { rows_bf16 = 0, tiled_bf16 = 1, tiled_f16v = 2 };

[[nodiscard]] constexpr bool tiled(Source source) noexcept { return source != Source::rows_bf16; }
// A source whose staged tiles equal the incumbent's for every input (an EXACT schedule change).
[[nodiscard]] constexpr bool bit_exact(Source source) noexcept { return source != Source::tiled_f16v; }
[[nodiscard]] constexpr pkv::LayoutKind layout_kind(Source source) noexcept {
    return source == Source::tiled_f16v ? pkv::LayoutKind::fast_f16v : pkv::LayoutKind::exact_bf16;
}

// Chunk geometry of the loaders: 4 blocks x 4 tokens; a K task is 8 features of one slot, a V task 8 features of one
// block (attend_body: K task = (slot, 8 features 8 j), V task = (block, 8 features 8 j), j < head_dim / 8).
inline constexpr std::uint32_t kChunkBlocks = 4U, kChunkSlots = kChunkBlocks * pkv::kBlockTokens, kTaskFeatures = 8U;
static_assert(kChunkSlots == 16U && pkv::kFeatureTile == 2U * kTaskFeatures);

// One layer, consecutive pages. The index trailer of the page layout is kept (one element: 1 KiB per page) so the
// bytes are exactly a paged layer image.
[[nodiscard]] constexpr pkv::Layout image_layout(Source source, std::uint32_t kv_heads, std::uint32_t head_dim) {
    return pkv::make_layout(layout_kind(source), pkv::Geometry{1U, kv_heads, head_dim, 1U});
}
[[nodiscard]] STRIX_SFKT_HD constexpr std::uint64_t image_pages(std::uint64_t tokens) noexcept {
    return pkv::pages_for(tokens);
}
[[nodiscard]] STRIX_SFKT_HD constexpr std::uint64_t image_bytes(const pkv::Layout& l, std::uint64_t tokens) noexcept {
    return image_pages(tokens) * l.page_bytes;
}

// What a device loader needs of the layout, as scalars (a kernel argument).
struct Image {
    const std::uint8_t* base = nullptr;
    std::uint64_t page_bytes = 0;
    std::uint32_t k_offset = 0, v_offset = 0;
    std::uint32_t kv_heads = 0, head_dim = 0;
};
[[nodiscard]] constexpr Image make_image(const std::uint8_t* base, const pkv::Layout& l) noexcept {
    return Image{base, l.page_bytes, l.k_offset, l.v_offset, l.geometry.kv_heads, l.geometry.head_dim};
}

namespace detail {
[[nodiscard]] STRIX_SFKT_HD constexpr pkv::Geometry geometry(const Image& image) noexcept {
    return pkv::Geometry{1U, image.kv_heads, image.head_dim, 1U};
}
}  // namespace detail

// Byte offset in the image of the 16-byte K word of token 4 block + tok, kv head, features [8 j, 8 j + 8).
[[nodiscard]] STRIX_SFKT_HD constexpr std::uint64_t k_task_offset(const Image& image, std::uint32_t block,
    std::uint32_t tok, std::uint32_t kv_head, std::uint32_t j) noexcept {
    const std::uint32_t page = block / pkv::kPageBlocks, pblk = block % pkv::kPageBlocks;
    return std::uint64_t{page} * image.page_bytes + image.k_offset +
           2ULL * bt::k_element(detail::geometry(image), pblk * pkv::kBlockTokens + tok, kv_head, kTaskFeatures * j);
}
// Byte offset in the image of the two adjacent VLoadHoist groups (16 bytes) of features f and f + 1 (f even) of a block:
// 16-bit values [f: tok 0 .. 3][f + 1: tok 0 .. 3].
[[nodiscard]] STRIX_SFKT_HD constexpr std::uint64_t v_pair_offset(const Image& image, std::uint32_t block,
    std::uint32_t kv_head, std::uint32_t feature) noexcept {
    const std::uint32_t page = block / pkv::kPageBlocks, pblk = block % pkv::kPageBlocks;
    return std::uint64_t{page} * image.page_bytes + image.v_offset +
           2ULL * bt::v_element(detail::geometry(image), pblk * pkv::kBlockTokens, kv_head, feature);
}

// ---- word statements (a word = two adjacent 16-bit values, low half first) -------------------------------------------
// Transposition of one feature pair of a V task. in[t] = token t's word (features f, f + 1); the result is the 16-byte
// image word group [f: tok 0 1][f: tok 2 3][f + 1: tok 0 1][f + 1: tok 2 3]. These are the incumbent loader's staging
// statements (the uint2 it stores per feature row).
struct VPairWords {
    std::uint32_t f_lo, f_hi, g_lo, g_hi;  // feature f tokens (0,1), (2,3); feature f + 1 tokens (0,1), (2,3)
};
[[nodiscard]] STRIX_SFKT_HD constexpr VPairWords transpose_v_pair(std::uint32_t t0, std::uint32_t t1, std::uint32_t t2,
    std::uint32_t t3) noexcept {
    return VPairWords{(t0 & 0xffffU) | (t1 << 16U), (t2 & 0xffffU) | (t3 << 16U), (t0 >> 16U) | (t1 & 0xffff0000U),
        (t2 >> 16U) | (t3 & 0xffff0000U)};
}
// Keep mask of a token pair word: 16 bits per live token (bit `first` of `live` is the low token).
[[nodiscard]] STRIX_SFKT_HD constexpr std::uint32_t pair_mask(std::uint32_t live, std::uint32_t first) noexcept {
    return (((live >> first) & 1U) != 0U ? 0x0000ffffU : 0U) | (((live >> (first + 1U)) & 1U) != 0U ? 0xffff0000U : 0U);
}
// The fast_f16v store statement on a word of two BF16 values (paged_kv_block_tiled::store_head_row).
[[nodiscard]] STRIX_SFKT_HD inline std::uint32_t bf16x2_to_f16x2_rne(std::uint32_t word) noexcept {
    const auto one = [](std::uint32_t bits) {
        return static_cast<std::uint32_t>(numeric::f16_bits::f32_to_f16_bits(
            numeric::bf16_bits::bf16_to_float(static_cast<std::uint16_t>(bits))));
    };
    return one(word & 0xffffU) | (one(word >> 16U) << 16U);
}

// ---- image build: one (block, kv head, 8-feature task j) of the token-major rows --------------------------------------
// rows: token-major BF16 rows, kv_heads x head_dim K values then kv_heads x head_dim V values per token. `tokens` is the
// number of rows the image covers; a token of the block at or past it is read from row tokens - 1 (mapped memory, never
// a staged operand). Writes the 4 K words and the 4 V pair groups of the task. Word load / store are the caller's
// (16-byte device loads, or the byte copies of the host reference).
template <class Load, class Store>
STRIX_SFKT_HD inline void tile_task(Source source, const Image& image, std::uint32_t block, std::uint32_t kv_head,
    std::uint32_t j, std::uint64_t tokens, Load&& load_row_word, Store&& store_image_word) {
    const std::uint64_t row_values = 2ULL * image.kv_heads * image.head_dim;
    std::uint32_t v[pkv::kBlockTokens][4];
    for (std::uint32_t tok = 0; tok < pkv::kBlockTokens; ++tok) {
        const std::uint64_t token = std::uint64_t{block} * pkv::kBlockTokens + tok;
        const std::uint64_t at = (token < tokens ? token : tokens - 1U) * row_values;
        const std::uint64_t k_at = at + std::uint64_t{kv_head} * image.head_dim + kTaskFeatures * j;
        const std::uint64_t v_at = k_at + std::uint64_t{image.kv_heads} * image.head_dim;
        const std::uint64_t k_out = k_task_offset(image, block, tok, kv_head, j);
        for (std::uint32_t w = 0; w < 4U; ++w) {
            store_image_word(k_out + 4U * w, load_row_word(2U * k_at + 4U * w));
            v[tok][w] = load_row_word(2U * v_at + 4U * w);
        }
    }
    for (std::uint32_t p = 0; p < 4U; ++p) {
        VPairWords out = transpose_v_pair(v[0][p], v[1][p], v[2][p], v[3][p]);
        if (source == Source::tiled_f16v) {
            out.f_lo = bf16x2_to_f16x2_rne(out.f_lo); out.f_hi = bf16x2_to_f16x2_rne(out.f_hi);
            out.g_lo = bf16x2_to_f16x2_rne(out.g_lo); out.g_hi = bf16x2_to_f16x2_rne(out.g_hi);
        }
        const std::uint64_t v_out = v_pair_offset(image, block, kv_head, kTaskFeatures * j + 2U * p);
        store_image_word(v_out, out.f_lo); store_image_word(v_out + 4U, out.f_hi);
        store_image_word(v_out + 8U, out.g_lo); store_image_word(v_out + 12U, out.g_hi);
    }
}
// Tasks of an image of `tokens` rows: every (block, kv head, j).
[[nodiscard]] STRIX_SFKT_HD constexpr std::uint64_t tile_tasks(const Image& image, std::uint64_t tokens) noexcept {
    const std::uint64_t blocks = (tokens + pkv::kBlockTokens - 1U) / pkv::kBlockTokens;
    return blocks * image.kv_heads * (image.head_dim / kTaskFeatures);
}

// ---- loader plan ------------------------------------------------------------------------------------------------------
// Block a loader addresses for a selected block: clamped to the last block of the tile's visible prefix, as the
// incumbent clamps its token (the padding entries of a union's last chunk may name any block; their slots are staged as
// zero either way).
[[nodiscard]] STRIX_SFKT_HD constexpr std::uint32_t loader_block(std::uint32_t block, std::uint32_t visible) noexcept {
    const std::uint32_t last = (visible - 1U) / pkv::kBlockTokens;
    return block < last ? block : last;
}
// Live tokens of a selected block as a 4-bit mask: bit tok is set when token 4 block + tok is below `visible`.
[[nodiscard]] STRIX_SFKT_HD constexpr std::uint32_t live_tokens(std::uint32_t block, std::uint32_t visible) noexcept {
    std::uint32_t live = 0U;
    for (std::uint32_t tok = 0; tok < pkv::kBlockTokens; ++tok)
        if (std::uint64_t{block} * pkv::kBlockTokens + tok < visible) live |= 1U << tok;
    return live;
}
// Bytes between the first and the last byte a chunk's loaders read for one selected block of one kv head: the
// locality the tiled image buys.
[[nodiscard]] constexpr std::uint64_t block_span_bytes(Source source, std::uint32_t kv_heads,
    std::uint32_t head_dim) noexcept {
    const std::uint64_t head = 2ULL * head_dim;  // one kv head of one plane of one token
    if (source == Source::rows_bf16)  // K of token 0 .. V of token 3: three whole rows plus the K-to-V distance
        return 3ULL * 2U * kv_heads * head + std::uint64_t{kv_heads} * head + head;
    return pkv::kBlockTokens * head;  // per plane: the block's K run and its V run are each one contiguous run
}

// ---- launch policy ----------------------------------------------------------------------------------------------------
// The source a launch asks for: the FP16-V option (a governed bit-changing prefill option) implies the tiled image; the
// EXACT schedule switch asks for the BF16 image.
[[nodiscard]] constexpr Source requested_source(bool tiled_switch, bool f16v_option) noexcept {
    return f16v_option ? Source::tiled_f16v : tiled_switch ? Source::tiled_bf16 : Source::rows_bf16;
}
// A per-call image is taken only while this much device memory stays free beside it (the rule of the FP16 shadow
// candidate of the same launcher), so it never costs context length.
inline constexpr std::uint64_t kImageReserveBytes = std::uint64_t{2} << 30U;
[[nodiscard]] constexpr bool image_fits(std::uint64_t bytes, std::uint64_t free_bytes) noexcept {
    return bytes != 0U && free_bytes >= bytes && free_bytes - bytes >= kImageReserveBytes;
}
// A launch whose image is not available reads the rows instead only when that keeps the bits (tiled_bf16). The FP16-V
// form is an identity: it is refused by name, never replaced by the rows (free memory must not choose the arithmetic).
[[nodiscard]] constexpr bool falls_back_to_rows(Source source) noexcept { return bit_exact(source); }

// ---- attend dispatch ----------------------------------------------------------------------------------------------------
// Which batched attend a flush launches for a requested source. The image is a loader trait, so it binds to every wave
// form of the batched attend. The four-row tile: three 16-column wave pairs per head group (twelve query heads per
// (tile, y)), and the eight-head form, two wave pairs per KV head (a KV head that owns eight query heads: 16 / 2). The
// eight-row ordered tile (qsa_attend_tr8, strix::QsaAttendEightRowTile): four wave pairs of two query heads x eight
// rows per KV head, so one chunk's K / V tiles serve eight prompt rows instead of four (half the chunk fetches per row).
// The grid is the row attend's own for that form, so only the KV loads differ:
//   twelve heads  group-major with STRIX_QPF2K_QSA bit 6, else (tile, kv head x head group);
//   eight heads   group-major with bits 6 and 14, else (tile, kv head);
//   eight rows    group-major always (the eight-row tile is admitted on the ordered batch only), ys = kv heads.
// The tiled image keeps the row source's staged bits for every tile height (the loaders stage a chunk from its blocks
// and the tile's visible prefix alone), so binding it to the eight-row tile keeps that tile's own bits (qsa-tr8-v1).
// The FP16 shadow attend keeps the row source.
inline constexpr std::uint32_t kAttendTileRows = 4U;
inline constexpr std::uint32_t kAttendEightTileRows = 8U, kAttendEightRowWaveGroups = 4U;
inline constexpr std::uint32_t kMaskGroupMajor = 0x40U, kMaskEightHeadGroupMajor = 0x4040U;
enum class AttendGrid : std::uint32_t { tile_by_head, group_major };
enum class AttendDecline : std::uint32_t { none, not_requested, eight_row_tile, shadow_attend, head_groups, tile_rows };
// Static LDS of attend_body (hip_qsa_fast_prefill.inc) for G wave pairs, BF16 / FP16 KV: double-buffered K tile
// [2][16][256 + 8] and V tile [2][256][16] FP16, the softmax exchange [G][2][32][8] FP32, the chunk meta [2][4] uint2
// and the one-float scale slot. The image changes no LDS (the loaders stage the same tiles).
inline constexpr std::uint32_t kAttendLdsLimit = 64U * 1024U;
[[nodiscard]] constexpr std::uint32_t attend_lds_bytes(std::uint32_t wave_groups) noexcept {
    return 2U * kChunkSlots * (256U + 8U) * 2U + 2U * 256U * kChunkSlots * 2U + wave_groups * 2U * 32U * 8U * 4U +
        2U * 4U * 8U + 4U;
}
struct AttendPlan {
    Source source = Source::rows_bf16;   // what the attend loaders read
    AttendDecline decline = AttendDecline::not_requested;
    std::uint32_t wave_groups = 0;       // G: 16-column wave pairs per workgroup
    std::uint32_t ys = 0;                // kv heads x head groups: grid y, or the group-major stride
    AttendGrid grid = AttendGrid::tile_by_head;
    std::uint32_t tile_rows = kAttendTileRows;  // TR: prompt rows per tile (a 16-column wave pair: 16 / TR heads)
    [[nodiscard]] constexpr bool tiled() const noexcept { return selected_flash_kv::tiled(source); }
    [[nodiscard]] constexpr std::uint32_t threads() const noexcept { return (2U * wave_groups + 4U) * 32U; }
    [[nodiscard]] constexpr std::uint32_t heads_per_workgroup() const noexcept {
        return wave_groups * (16U / tile_rows);
    }
    [[nodiscard]] constexpr std::uint32_t lds_bytes() const noexcept { return attend_lds_bytes(wave_groups); }
};
[[nodiscard]] constexpr AttendPlan attend_plan(Source request, bool eight_heads, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t tile_rows, std::uint32_t mask, bool shadow) noexcept {
    AttendPlan plan{};
    if (!tiled(request)) return plan;
    const auto declined = [&](AttendDecline why) { plan.decline = why; return plan; };
    const bool eight_rows = tile_rows == kAttendEightTileRows;
    if (eight_rows && !eight_heads) return declined(AttendDecline::eight_row_tile);
    if (!eight_rows && tile_rows != kAttendTileRows) return declined(AttendDecline::tile_rows);
    if (shadow) return declined(AttendDecline::shadow_attend);
    plan.tile_rows = tile_rows;
    plan.wave_groups = eight_rows ? kAttendEightRowWaveGroups : eight_heads ? 2U : 3U;
    const std::uint32_t hg = plan.heads_per_workgroup();
    if (kv_heads == 0U || heads % kv_heads != 0U || (heads / kv_heads) % hg != 0U)
        return declined(AttendDecline::head_groups);
    plan.ys = kv_heads * (heads / kv_heads / hg);
    const bool group_major = eight_rows ? true
        : eight_heads ? (mask & kMaskEightHeadGroupMajor) == kMaskEightHeadGroupMajor
                      : (mask & kMaskGroupMajor) != 0U;
    plan.grid = group_major ? AttendGrid::group_major : AttendGrid::tile_by_head;
    plan.source = request;
    plan.decline = AttendDecline::none;
    return plan;
}
[[nodiscard]] constexpr const char* decline_reason(AttendDecline why) noexcept {
    switch (why) {
        case AttendDecline::none: return "taken";
        case AttendDecline::not_requested: return "not requested";
        case AttendDecline::eight_row_tile: return "the eight-row tile binds the image only on the eight-head form";
        case AttendDecline::shadow_attend: return "the FP16 shadow attend runs instead";
        case AttendDecline::head_groups: return "query heads per KV head do not fill the attend's wave groups";
        case AttendDecline::tile_rows: return "the attend tile height has no block-tiled loader form";
    }
    return "unknown";
}

#if !defined(__HIPCC__) && !defined(__CUDACC__)
// ---- host reference ---------------------------------------------------------------------------------------------------
// v_cvt_pkrtz_f16_f32 on one value: binary16 with round toward zero. A finite magnitude beyond the largest binary16
// saturates at it (65504), an infinity stays an infinity, a NaN stays a NaN.
[[nodiscard]] inline std::uint16_t f32_to_f16_bits_rtz(float value) noexcept {
    const std::uint32_t x = __builtin_bit_cast(std::uint32_t, value);
    const std::uint32_t sign = (x >> 16U) & 0x8000U, e = (x >> 23U) & 0xffU, m = x & 0x7fffffU;
    if (e == 0xffU) return static_cast<std::uint16_t>(sign | 0x7c00U | (m != 0U ? 0x200U | (m >> 13U) : 0U));
    const int exp = static_cast<int>(e) - 112;
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7bffU);
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        return static_cast<std::uint16_t>(sign | ((m | 0x800000U) >> static_cast<std::uint32_t>(14 - exp)));
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) | (m >> 13U));
}
// The incumbent loader's bf16x2_to_f16x2 on one BF16 value.
[[nodiscard]] inline std::uint16_t staged_from_bf16(std::uint16_t bf16) noexcept {
    return f32_to_f16_bits_rtz(numeric::bf16_bits::bf16_to_float(bf16));
}

// Build the image of rows [0, tokens) with tile_task (the device kernel's statement).
inline void build_image_reference(Source source, const Image& image, std::uint8_t* bytes, const std::uint16_t* rows,
    std::uint64_t tokens) {
    const auto load = [&](std::uint64_t byte) {
        std::uint32_t word;
        __builtin_memcpy(&word, reinterpret_cast<const std::uint8_t*>(rows) + byte, 4U);
        return word;
    };
    const auto store = [&](std::uint64_t byte, std::uint32_t word) { __builtin_memcpy(bytes + byte, &word, 4U); };
    const std::uint32_t blocks = static_cast<std::uint32_t>((tokens + pkv::kBlockTokens - 1U) / pkv::kBlockTokens);
    for (std::uint32_t block = 0; block < blocks; ++block)
        for (std::uint32_t h = 0; h < image.kv_heads; ++h)
            for (std::uint32_t j = 0; j < image.head_dim / kTaskFeatures; ++j)
                tile_task(source, image, block, h, j, tokens, load, store);
}

// The staged tiles of one chunk of one kv head: k[slot][feature] and v[feature][slot] as FP16 bits (the LDS tiles of
// attend_body without the bank permutation of the V rows). blocks[i] is the chunk's i-th selected block; `visible` the
// tile's visible prefix (> 0).
struct StagedChunk {
    std::uint16_t k[kChunkSlots][256];
    std::uint16_t v[256][kChunkSlots];
};
// rows_bf16: the incumbent statements on the token-major rows.
inline void stage_rows_reference(const std::uint16_t* rows, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t kv_head, const std::uint32_t* blocks, std::uint32_t visible, StagedChunk& out) {
    const std::uint64_t row_values = 2ULL * kv_heads * head_dim;
    for (std::uint32_t slot = 0; slot < kChunkSlots; ++slot) {
        const std::uint32_t token = blocks[slot / 4U] * 4U + slot % 4U;
        const bool live = token < visible;
        const std::uint64_t at = std::uint64_t{live ? token : visible - 1U} * row_values;
        for (std::uint32_t f = 0; f < head_dim; ++f) {
            out.k[slot][f] = live ? staged_from_bf16(rows[at + std::uint64_t{kv_head} * head_dim + f]) : std::uint16_t{0};
            out.v[f][slot] = live ? staged_from_bf16(rows[at + (std::uint64_t{kv_heads} + kv_head) * head_dim + f])
                                  : std::uint16_t{0};
        }
    }
}
// tiled_*: the tiled loader's statements on the image (word loads at k_task_offset / v_pair_offset, the keep masks, the
// BF16 -> FP16 statement for BF16 planes, the stored FP16 V as is).
inline void stage_tiled_reference(Source source, const Image& image, std::uint32_t kv_head, const std::uint32_t* blocks,
    std::uint32_t visible, StagedChunk& out) {
    const auto word = [&](std::uint64_t byte) {
        std::uint32_t w;
        __builtin_memcpy(&w, image.base + byte, 4U);
        return w;
    };
    const auto convert = [](std::uint32_t w) {
        return static_cast<std::uint32_t>(staged_from_bf16(static_cast<std::uint16_t>(w & 0xffffU))) |
               (static_cast<std::uint32_t>(staged_from_bf16(static_cast<std::uint16_t>(w >> 16U))) << 16U);
    };
    for (std::uint32_t b = 0; b < kChunkBlocks; ++b) {
        const std::uint32_t live = live_tokens(blocks[b], visible), block = loader_block(blocks[b], visible);
        for (std::uint32_t j = 0; j < image.head_dim / kTaskFeatures; ++j) {
            for (std::uint32_t tok = 0; tok < pkv::kBlockTokens; ++tok) {
                const std::uint64_t at = k_task_offset(image, block, tok, kv_head, j);
                for (std::uint32_t w = 0; w < 4U; ++w) {
                    const std::uint32_t x = ((live >> tok) & 1U) != 0U ? convert(word(at + 4U * w)) : 0U;
                    out.k[4U * b + tok][kTaskFeatures * j + 2U * w] = static_cast<std::uint16_t>(x & 0xffffU);
                    out.k[4U * b + tok][kTaskFeatures * j + 2U * w + 1U] = static_cast<std::uint16_t>(x >> 16U);
                }
            }
            for (std::uint32_t p = 0; p < 4U; ++p) {
                const std::uint32_t f = kTaskFeatures * j + 2U * p;
                const std::uint64_t at = v_pair_offset(image, block, kv_head, f);
                for (std::uint32_t w = 0; w < 4U; ++w) {  // words: f (0,1), f (2,3), f + 1 (0,1), f + 1 (2,3)
                    std::uint32_t x = word(at + 4U * w);
                    if (source != Source::tiled_f16v) x = convert(x);
                    x &= pair_mask(live, 2U * (w % 2U));
                    out.v[f + w / 2U][4U * b + 2U * (w % 2U)] = static_cast<std::uint16_t>(x & 0xffffU);
                    out.v[f + w / 2U][4U * b + 2U * (w % 2U) + 1U] = static_cast<std::uint16_t>(x >> 16U);
                }
            }
        }
    }
}
#endif  // host

}  // namespace strix::attn_core::selected_flash_kv

#undef STRIX_SFKT_HD
