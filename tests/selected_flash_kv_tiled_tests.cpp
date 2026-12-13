// Host checks of the KV source trait of the selected-key flash attend (src/attn_core/selected_flash_kv_tiled.hpp):
// the per-call block-tiled image is byte for byte a paged layer image (append_rows_reference through an identity page
// table), the tiled loader stages the incumbent's K and V tiles bit for bit with BF16 V, and the FP16 V form differs
// from the incumbent exactly where the stored binary16 is not the truncated one (below 2^-14, above 65504).
#include "attn_core/selected_flash_kv_tiled.hpp"
#include "strix/qpf2k_defaults.hpp"
#include "strix/qsa_prefill_stage_plan.hpp"
#include "strix/qsa_shape.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string_view>
#include <vector>

namespace {
namespace kv = strix::attn_core::selected_flash_kv;
namespace bt = strix::attn_core::paged_kv_block_tiled;
namespace pkv = strix::session::paged_kv;
using kv::Source;

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "selected_flash_kv_tiled_tests: FAIL %s\n", what); ++g_failures; }
}

std::uint32_t mix(std::uint32_t x) {
    x ^= x >> 16U; x *= 0x7feb352dU; x ^= x >> 15U; x *= 0x846ca68bU; x ^= x >> 16U;
    return x;
}
// BF16 bit patterns: mostly ordinary activations, plus the classes the two V statements treat differently.
std::uint16_t pattern(std::uint32_t i, bool finite_only) {
    const std::uint32_t r = mix(i * 2654435761U + 17U);
    switch (r % 16U) {
        case 0:  // any bits (NaN and infinity included unless finite_only)
            return static_cast<std::uint16_t>(finite_only && ((r >> 23U) & 0xffU) == 0xffU ? 0x3f80U : (r >> 16U));
        case 1: return static_cast<std::uint16_t>(((r >> 8U) & 0x8000U) | 0x3800U | ((r >> 20U) & 0x7fU));  // ~2^-15: binary16 subnormal
        case 2: return static_cast<std::uint16_t>(((r >> 8U) & 0x8000U) | 0x3300U | ((r >> 20U) & 0x7fU));  // ~2^-25: below half the least subnormal
        case 3: return static_cast<std::uint16_t>(((r >> 8U) & 0x8000U) | 0x4780U | ((r >> 20U) & 0x7fU));  // >= 65536: beyond binary16
        case 4: return static_cast<std::uint16_t>(((r >> 8U) & 0x8000U) | 0x477fU);                         // 65280: largest BF16 in range
        case 5: return static_cast<std::uint16_t>((r >> 8U) & 0x8000U);                                     // signed zero
        default: {
            const float value = (static_cast<float>(r >> 8U) / 8388608.0F - 1.0F) * std::ldexp(1.0F, static_cast<int>(r % 7U) - 3);
            return strix::numeric::bf16_bits::float_to_bf16(value);
        }
    }
}
bool f16_normal_or_zero(std::uint16_t bf16) {
    const float value = std::fabs(strix::numeric::bf16_bits::bf16_to_float(bf16));
    return value == 0.0F || (value >= 0x1p-14F && value <= 65504.0F);
}

struct Fixture {
    std::uint32_t kv_heads, tokens;
    std::vector<std::uint16_t> rows;  // [tokens][K heads | V heads][256]
    Fixture(std::uint32_t heads, std::uint32_t count, bool finite_only) : kv_heads(heads), tokens(count),
        rows(std::size_t{count} * 2U * heads * 256U) {
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = pattern(static_cast<std::uint32_t>(i) + heads * 977U, finite_only);
    }
};

struct Built {
    pkv::Layout layout;
    std::vector<std::uint8_t> bytes;
    kv::Image image;
};
Built build(Source source, const Fixture& f) {
    Built b{kv::image_layout(source, f.kv_heads, 256U), {}, {}};
    b.bytes.assign(kv::image_bytes(b.layout, f.tokens), std::uint8_t{0xa5});
    b.image = kv::make_image(b.bytes.data(), b.layout);
    kv::build_image_reference(source, b.image, b.bytes.data(), f.rows.data(), f.tokens);
    return b;
}

// The image equals the paged store of the same rows (identity page table), on every live element.
void image_is_a_paged_layer(Source source, std::uint32_t heads, std::uint32_t tokens) {
    const Fixture f(heads, tokens, false);
    const Built b = build(source, f);
    const pkv::LayoutKind kind = kv::layout_kind(source);
    std::vector<std::uint8_t> arena(b.bytes.size(), std::uint8_t{0xa5});
    std::vector<std::uint32_t> table(kv::image_pages(tokens));
    std::iota(table.begin(), table.end(), 0U);
    const bt::LayerView view{arena.data(), table.data(), b.layout, 0U};
    std::vector<std::uint16_t> k(std::size_t{tokens} * heads * 256U), v(k.size());
    for (std::uint32_t t = 0; t < tokens; ++t)
        for (std::uint32_t h = 0; h < heads; ++h) {
            const std::size_t row = std::size_t{t} * 2U * heads * 256U, at = (std::size_t{t} * heads + h) * 256U;
            std::memcpy(&k[at], &f.rows[row + std::size_t{h} * 256U], 512U);
            std::memcpy(&v[at], &f.rows[row + (std::size_t{heads} + h) * 256U], 512U);
        }
    unsigned status = 1U;
    if (kind == pkv::LayoutKind::exact_bf16)
        status = bt::append_rows_reference<pkv::LayoutKind::exact_bf16>(view, 0U, tokens, k.data(), v.data());
    else status = bt::append_rows_reference<pkv::LayoutKind::fast_f16v>(view, 0U, tokens, k.data(), v.data());
    check(status == 0U, "paged append status");
    bool equal = true;
    const pkv::Geometry& g = b.layout.geometry;
    for (std::uint32_t t = 0; t < tokens && equal; ++t) {
        const std::uint64_t page = std::uint64_t{t / pkv::kPageTokens} * b.layout.page_bytes;
        for (std::uint32_t h = 0; h < heads && equal; ++h)
            for (std::uint32_t d = 0; d < 256U && equal; ++d) {
                const std::uint64_t ka = page + b.layout.k_offset + 2ULL * bt::k_element(g, t % pkv::kPageTokens, h, d);
                const std::uint64_t va = page + b.layout.v_offset + 2ULL * bt::v_element(g, t % pkv::kPageTokens, h, d);
                equal = std::memcmp(&arena[ka], &b.bytes[ka], 2U) == 0 && std::memcmp(&arena[va], &b.bytes[va], 2U) == 0;
            }
    }
    check(equal, "the per-call image is the paged layer image of the same rows");
    // Whole blocks: nothing but the K and V planes of the live pages is written (index trailer and guard bytes kept).
    if (tokens % pkv::kPageTokens == 0U) check(arena == b.bytes, "whole pages: image bytes equal the paged store");
}

// A chunk's staged tiles: tiled against the incumbent rows.
struct Diff { std::size_t k = 0, v = 0, v_outside_normal = 0, v_values = 0; };
Diff compare(Source source, const Fixture& f, const Built& b, std::uint32_t head, const std::uint32_t* blocks,
    std::uint32_t visible) {
    kv::StagedChunk rows{}, tiled{};
    kv::stage_rows_reference(f.rows.data(), f.kv_heads, 256U, head, blocks, visible, rows);
    kv::stage_tiled_reference(source, b.image, head, blocks, visible, tiled);
    Diff d;
    for (std::uint32_t slot = 0; slot < kv::kChunkSlots; ++slot) {
        const std::uint32_t token = blocks[slot / 4U] * 4U + slot % 4U;
        for (std::uint32_t feature = 0; feature < 256U; ++feature) {
            d.k += rows.k[slot][feature] != tiled.k[slot][feature];
            ++d.v_values;
            if (rows.v[feature][slot] == tiled.v[feature][slot]) continue;
            ++d.v;
            // A staged V may differ only for a live token whose BF16 value is not zero or a binary16 normal.
            const bool live = token < visible;
            const std::uint16_t bits = live ? f.rows[std::size_t{token} * 2U * f.kv_heads * 256U +
                (std::size_t{f.kv_heads} + head) * 256U + feature] : std::uint16_t{0};
            if (live && !f16_normal_or_zero(bits)) ++d.v_outside_normal;
        }
    }
    return d;
}

void staged_tiles(std::uint32_t heads, std::uint32_t tokens) {
    const Fixture f(heads, tokens, false);
    const Built bf16 = build(Source::tiled_bf16, f), f16v = build(Source::tiled_f16v, f);
    const std::uint32_t blocks = (tokens + 3U) / 4U;
    std::size_t f16v_changed = 0, f16v_values = 0;
    for (std::uint32_t trial = 0; trial < 64U; ++trial) {
        // Selected blocks in ascending order with repeats, the tail block, and (last trials) padding entries that name
        // blocks past the visible prefix, as a union's last chunk may.
        std::uint32_t chunk[kv::kChunkBlocks];
        for (std::uint32_t i = 0; i < kv::kChunkBlocks; ++i) chunk[i] = mix(trial * 131U + i) % blocks;
        if (trial % 4U == 1U) chunk[3] = blocks - 1U;
        if (trial % 8U == 7U) { chunk[2] = blocks + 5U; chunk[3] = 0xfffffff0U / 4U; }
        // Visible prefixes: the whole image, a prefix ending inside a block, a one-token tile.
        const std::uint32_t visible = trial % 3U == 0U ? tokens : trial % 3U == 1U ? 1U + mix(trial) % tokens : 1U;
        for (std::uint32_t head = 0; head < heads; ++head) {
            const Diff exact = compare(Source::tiled_bf16, f, bf16, head, chunk, visible);
            check(exact.k == 0U && exact.v == 0U, "tiled BF16 stages the incumbent K and V tiles bit for bit");
            const Diff fast = compare(Source::tiled_f16v, f, f16v, head, chunk, visible);
            check(fast.k == 0U, "tiled FP16-V stages the incumbent K tile bit for bit");
            check(fast.v == fast.v_outside_normal, "FP16 V differs only outside zero and the binary16 normals");
            f16v_changed += fast.v; f16v_values += fast.v_values;
        }
    }
    check(f16v_changed != 0U, "the fixture exercises the FP16-V difference (a new identity, not an exact schedule)");
    std::printf("selected_flash_kv_tiled_tests: kv_heads %u tokens %u: BF16 tiles bitwise, FP16 V changed %zu of %zu staged values\n",
        heads, tokens, f16v_changed, f16v_values);
}

// With every V value zero or a binary16 normal, the FP16-V form stages the incumbent's tiles too.
void f16v_equal_on_normals() {
    Fixture f(2U, 200U, true);
    for (auto& bits : f.rows) if (!f16_normal_or_zero(bits)) bits = 0x3f80U;
    const Built f16v = build(Source::tiled_f16v, f);
    const std::uint32_t chunk[kv::kChunkBlocks] = {0U, 7U, 31U, 49U};
    for (std::uint32_t head = 0; head < 2U; ++head) {
        const Diff d = compare(Source::tiled_f16v, f, f16v, head, chunk, 199U);
        check(d.k == 0U && d.v == 0U, "FP16 V equals the incumbent on zero and binary16-normal values");
    }
}

void statements() {
    // Round-toward-zero model of the loader conversion against the rounding store, on every BF16 bit pattern.
    std::size_t differ = 0;
    for (std::uint32_t bits = 0; bits < 65536U; ++bits) {
        const auto b = static_cast<std::uint16_t>(bits);
        const float value = strix::numeric::bf16_bits::bf16_to_float(b);
        const std::uint16_t rtz = kv::staged_from_bf16(b), rne = strix::numeric::f16_bits::f32_to_f16_bits(value);
        if (std::isnan(value)) continue;
        if (f16_normal_or_zero(b)) {
            check(rtz == rne, "truncation and rounding agree on zero and the binary16 normals");
            check(strix::numeric::f16_bits::f16_bits_to_f32(rtz) == value, "BF16 normals are exact in binary16");
        } else {
            differ += rtz != rne;
            check(std::fabs(strix::numeric::f16_bits::f16_bits_to_f32(rtz)) <= std::fabs(value) || std::isinf(value),
                "truncation never grows a magnitude");
        }
    }
    check(differ != 0U, "the two statements differ outside the normals");
    check(kv::staged_from_bf16(0x4780U) == 0x7bffU && strix::numeric::f16_bits::f32_to_f16_bits(65536.0F) == 0x7c00U,
        "65536: the loader saturates at 65504, the store rounds to infinity");
    check(kv::bf16x2_to_f16x2_rne(0x3f80bf80U) == 0x3c00bc00U, "word statement of the FP16-V store");
    // Transposition: token words (f, f + 1) to feature words (tok 0 1)(tok 2 3).
    const kv::VPairWords w = kv::transpose_v_pair(0x00b100a1U, 0x00b200a2U, 0x00b300a3U, 0x00b400a4U);
    check(w.f_lo == 0x00a200a1U && w.f_hi == 0x00a400a3U && w.g_lo == 0x00b200b1U && w.g_hi == 0x00b400b3U, "V transposition");
    check(kv::pair_mask(0b0101U, 0U) == 0x0000ffffU && kv::pair_mask(0b0101U, 2U) == 0x0000ffffU &&
        kv::pair_mask(0b1010U, 0U) == 0xffff0000U && kv::pair_mask(0b1111U, 2U) == 0xffffffffU &&
        kv::pair_mask(0U, 0U) == 0U, "token pair keep mask");
    check(kv::live_tokens(5U, 24U) == 0b1111U && kv::live_tokens(5U, 22U) == 0b0011U && kv::live_tokens(5U, 20U) == 0U &&
        kv::live_tokens(0x3fffffffU, 0xffffffffU) == 0b0111U, "live tokens of a block");
    check(kv::loader_block(9U, 22U) == 5U && kv::loader_block(3U, 22U) == 3U && kv::loader_block(0U, 1U) == 0U,
        "loader block clamps to the visible prefix");
    // Addressing: the loader's words are the paged elements, 16-byte aligned, and a V task is one 64-byte run.
    const pkv::Layout l = kv::image_layout(Source::tiled_bf16, 2U, 256U);
    const kv::Image image = kv::make_image(nullptr, l);
    check(l.geometry.layers == 1U && l.page_bytes == l.layer_bytes && l.page_bytes % 1024U == 0U, "one-layer page layout");
    check(kv::image_bytes(l, 1U) == l.page_bytes && kv::image_bytes(l, 64U) == l.page_bytes &&
        kv::image_bytes(l, 65U) == 2U * l.page_bytes && kv::image_bytes(l, 262144U) == 4096ULL * l.page_bytes,
        "image bytes are whole pages");
    bool aligned = true, hoist = true, run = true;
    for (std::uint32_t block : {0U, 15U, 16U, 4097U})
        for (std::uint32_t h = 0; h < 2U; ++h)
            for (std::uint32_t j = 0; j < 32U; ++j) {
                for (std::uint32_t tok = 0; tok < 4U; ++tok)
                    aligned = aligned && kv::k_task_offset(image, block, tok, h, j) % 16U == 0U;
                for (std::uint32_t p = 0; p < 4U; ++p) {
                    const std::uint64_t at = kv::v_pair_offset(image, block, h, 8U * j + 2U * p);
                    aligned = aligned && at % 16U == 0U;
                    using Hoist = bt::VLoadHoist<pkv::LayoutKind::exact_bf16>;
                    const std::uint64_t page = std::uint64_t{block / 16U} * l.page_bytes;
                    hoist = hoist && Hoist::group_bytes(l) == 8U &&
                        at == page + Hoist::group_offset(l, block % 16U, h, 8U * j + 2U * p) &&
                        at + 8U == page + Hoist::group_offset(l, block % 16U, h, 8U * j + 2U * p + 1U);
                    run = run && at == kv::v_pair_offset(image, block, h, 8U * j) + 16ULL * p;
                }
            }
    check(aligned, "every loader word is 16-byte aligned in the image");
    check(hoist, "a V pair is two adjacent VLoadHoist groups");
    check(run, "a V task is one 64-byte run");
    check(kv::tile_tasks(image, 1U) == 2U * 32U && kv::tile_tasks(image, 262144U) == 65536ULL * 2U * 32U, "build tasks");
    check(kv::block_span_bytes(Source::tiled_bf16, 2U, 256U) == 2048U &&
        kv::block_span_bytes(Source::rows_bf16, 2U, 256U) == 3U * 2048U + 1024U + 512U, "bytes a block's loads span");
    check(!kv::tiled(Source::rows_bf16) && kv::tiled(Source::tiled_bf16) && kv::bit_exact(Source::tiled_bf16) &&
        !kv::bit_exact(Source::tiled_f16v) && kv::layout_kind(Source::tiled_f16v) == pkv::LayoutKind::fast_f16v,
        "source classes");
    // Launch policy: the option implies the image; only the bit-exact form may read the rows when no image is taken.
    check(kv::requested_source(false, false) == Source::rows_bf16 && kv::requested_source(true, false) == Source::tiled_bf16 &&
        kv::requested_source(false, true) == Source::tiled_f16v && kv::requested_source(true, true) == Source::tiled_f16v,
        "requested source");
    check(kv::falls_back_to_rows(Source::tiled_bf16) && !kv::falls_back_to_rows(Source::tiled_f16v),
        "the FP16-V identity never falls back to the rows");
    const std::uint64_t gib = std::uint64_t{1} << 30U;
    check(!kv::image_fits(0U, 64U * gib) && kv::image_fits(gib, 3U * gib) && !kv::image_fits(gib, 3U * gib - 1U) &&
        !kv::image_fits(4U * gib, 3U * gib) && kv::image_fits(kv::image_bytes(l, 262144U), 8U * gib),
        "an image is taken only beside the free-memory reserve");
}

// The mask of STRIX_QPF2K_QSA_MASK a run without switches resolves (strix/qpf2k_defaults.hpp).
std::uint32_t default_qsa_mask() {
    for (const auto& d : strix::qpf2k::defaults)
        if (d.item == strix::qpf2k::Item::qsa_mask) return static_cast<std::uint32_t>(std::strtoul(d.on, nullptr, 0));
    return 0U;
}
// Dispatch of the image onto the batched attend each described model runs by default (kv::attend_plan is what
// qsa_fast_batch_flush launches from). Qwen4-35B-A3B is 16 query heads on 2 KV heads: the eight-head form, two wave
// pairs per KV head on the (tile, kv head) grid under the default mask. A request that only the twelve-head form
// served never executed there.
void dispatch() {
    namespace shape = strix::qsa_shape;
    using kv::AttendDecline;
    using kv::AttendGrid;
    const std::uint32_t mask = default_qsa_mask();
    check(mask == 0x2257U && (mask & kv::kMaskGroupMajor) != 0U &&
        (mask & kv::kMaskEightHeadGroupMajor) != kv::kMaskEightHeadGroupMajor, "default QSA mask: bit 6 set, bit 14 clear");
    const shape::Shape* qwen4 = nullptr;
    for (const auto& s : shape::kDescribed) {
        const bool eight = shape::prefill_eight_heads(s.heads, s.kv_heads, s.head_dim);
        if (s.name == std::string_view("qwen4-35b-a3b")) qwen4 = &s;
        for (const Source source : {Source::tiled_bf16, Source::tiled_f16v}) {
            // Every described model's default batched attend takes the requested image.
            const auto plan = kv::attend_plan(source, eight, s.heads, s.kv_heads, kv::kAttendTileRows, mask, false);
            check(plan.tiled() && plan.source == source && plan.decline == AttendDecline::none, "described model takes the image");
            check(plan.wave_groups == (eight ? 2U : 3U) && (s.heads / s.kv_heads) % plan.heads_per_workgroup() == 0U &&
                plan.ys * plan.heads_per_workgroup() == s.heads, "the workgroups of a tile cover every query head once");
            // The grid is the row attend's own for the form (hip_indexed_attention_launcher.hip, qsa_fast_batch_flush).
            check(plan.grid == (eight ? AttendGrid::tile_by_head : AttendGrid::group_major), "default grid of the form");
            check(kv::image_layout(source, s.kv_heads, s.head_dim).geometry.kv_heads == s.kv_heads, "image geometry");
        }
    }
    check(qwen4 != nullptr, "Qwen4-35B-A3B is a described model");
    if (qwen4 == nullptr) return;
    check(qwen4->heads == 16U && qwen4->kv_heads == 2U && qwen4->head_dim == 256U &&
        shape::prefill_eight_heads(qwen4->heads, qwen4->kv_heads, qwen4->head_dim), "Qwen4 attend geometry: 16 / 2 x 256");
    for (const Source source : {Source::tiled_bf16, Source::tiled_f16v}) {
        const auto plan = kv::attend_plan(source, true, qwen4->heads, qwen4->kv_heads, kv::kAttendTileRows, mask, false);
        // attend_multi_kernel<64, 4, 2>'s launch: grid (groups x 16 tiles, 2 kv heads), 256 threads, 8 heads per workgroup.
        check(plan.tiled() && plan.wave_groups == 2U && plan.ys == 2U && plan.threads() == 256U &&
            plan.heads_per_workgroup() == 8U && plan.grid == AttendGrid::tile_by_head, "Qwen4 default attend launch");
        // Bits 6 and 14 select the group-major grid of the eight-head form; bit 6 alone does not.
        check(kv::attend_plan(source, true, 16U, 2U, 4U, mask | 0x4000U, false).grid == AttendGrid::group_major &&
            kv::attend_plan(source, true, 16U, 2U, 4U, 0x4000U, false).grid == AttendGrid::tile_by_head, "eight-head grid bits");
        // Routes that keep the row source say why.
        const auto tr8 = kv::attend_plan(source, true, 16U, 2U, strix::QsaAttendEightRowTile::rows, mask, false);
        check(!tr8.tiled() && tr8.source == Source::rows_bf16 && tr8.decline == AttendDecline::eight_row_tile, "eight-row tile declines");
        const auto shadow = kv::attend_plan(source, false, 24U, 2U, 4U, mask, true);
        check(!shadow.tiled() && shadow.decline == AttendDecline::shadow_attend, "shadow attend declines");
        // Without the eight-head form 16 / 2 has no whole twelve-head group: declined, never a short grid.
        const auto twelve = kv::attend_plan(source, false, 16U, 2U, 4U, mask, false);
        check(!twelve.tiled() && twelve.decline == AttendDecline::head_groups, "partial head group declines");
        check(!kv::attend_plan(source, true, 16U, 0U, 4U, mask, false).tiled() &&
            !kv::attend_plan(source, true, 17U, 2U, 4U, mask, false).tiled(), "malformed head counts decline");
        // Twelve-head form (24 / 2): group-major with bit 6, (tile, kv head x head group) without.
        const auto wide = kv::attend_plan(source, false, 24U, 2U, 4U, mask, false);
        check(wide.tiled() && wide.wave_groups == 3U && wide.ys == 2U && wide.threads() == 320U &&
            wide.grid == AttendGrid::group_major &&
            kv::attend_plan(source, false, 24U, 2U, 4U, mask & ~kv::kMaskGroupMajor, false).grid == AttendGrid::tile_by_head,
            "twelve-head launch");
    }
    const auto off = kv::attend_plan(Source::rows_bf16, true, 16U, 2U, 4U, mask, false);
    check(!off.tiled() && off.decline == AttendDecline::not_requested && off.wave_groups == 0U, "no request, no image");
    for (const AttendDecline why : {AttendDecline::none, AttendDecline::not_requested, AttendDecline::eight_row_tile,
             AttendDecline::shadow_attend, AttendDecline::head_groups})
        check(kv::decline_reason(why) != nullptr && kv::decline_reason(why)[0] != '\0', "every decline has a reason");
    // The image of the Qwen4 attend at the two measured lengths fits beside the reserve on a 64 GiB-class device.
    const auto l = kv::image_layout(Source::tiled_bf16, qwen4->kv_heads, qwen4->head_dim);
    check(kv::image_bytes(l, 32768U) == 512U * l.page_bytes && kv::image_bytes(l, 131072U) == 2048U * l.page_bytes &&
        kv::image_fits(kv::image_bytes(l, 131072U), std::uint64_t{8} << 30U), "Qwen4 image at 32K and 131K");
    std::printf("selected_flash_kv_tiled_tests: dispatch: Qwen4 16/2 -> %u wave pairs, grid (tile, %u), image %llu MiB at 131K\n",
        kv::attend_plan(Source::tiled_bf16, true, 16U, 2U, 4U, mask, false).wave_groups,
        kv::attend_plan(Source::tiled_bf16, true, 16U, 2U, 4U, mask, false).ys,
        static_cast<unsigned long long>(kv::image_bytes(l, 131072U) >> 20U));
}
}  // namespace

// Image reuse across the flushes of one layer call (retile_first_block): after each flush the incrementally extended
// image equals the image built from scratch for that flush's prefix on every word of every block the attend can address
// (all blocks below ceil(tokens / 4), the clamped tail of the last partial block included). The flush sequence grows,
// repeats and shrinks the prefix. Negative control: skipping the last partial block of the previous flush (first block
// one too far) leaves its clamped tail words and must mismatch.
std::uint64_t incremental_mismatches(Source source, std::uint32_t heads, bool skip_partial_block) {
    const std::uint32_t flushes[] = {37U, 64U, 65U, 130U, 129U, 129U, 197U, 256U, 300U};
    const Fixture f(heads, 300U, false);
    const auto layout = kv::image_layout(source, heads, 256U);
    std::vector<std::uint8_t> kept(kv::image_bytes(layout, f.tokens), std::uint8_t{0xa5});
    const auto image = kv::make_image(kept.data(), layout);
    const auto load = [&](std::uint64_t byte) {
        std::uint32_t word;
        std::memcpy(&word, reinterpret_cast<const std::uint8_t*>(f.rows.data()) + byte, 4U);
        return word;
    };
    std::uint64_t built = 0U, mismatches = 0U;
    for (const std::uint32_t tokens : flushes) {
        std::uint64_t first = kv::retile_first_block(built, tokens);
        if (skip_partial_block && built % pkv::kBlockTokens != 0U && built < tokens) ++first;
        kv::build_image_reference(source, image, kept.data(), f.rows.data(), tokens, first);
        built = tokens;
        std::vector<std::uint8_t> fresh(kv::image_bytes(layout, tokens), std::uint8_t{0x5a});
        kv::build_image_reference(source, image, fresh.data(), f.rows.data(), tokens);
        const auto blocks = static_cast<std::uint32_t>((tokens + pkv::kBlockTokens - 1U) / pkv::kBlockTokens);
        for (std::uint32_t block = 0; block < blocks; ++block)
            for (std::uint32_t h = 0; h < heads; ++h)
                for (std::uint32_t j = 0; j < 256U / kv::kTaskFeatures; ++j)
                    kv::tile_task(source, image, block, h, j, tokens, load, [&](std::uint64_t byte, std::uint32_t) {
                        if (std::memcmp(kept.data() + byte, fresh.data() + byte, 4U) != 0) ++mismatches;
                    });
        check(kv::retile_tasks(image, kv::retile_first_block(0U, tokens), tokens) == kv::tile_tasks(image, tokens),
              "a first build covers every task");
    }
    return mismatches;
}
void incremental_image() {
    for (const Source source : {Source::tiled_bf16, Source::tiled_f16v})
        for (const std::uint32_t heads : {1U, 2U}) {
            check(incremental_mismatches(source, heads, false) == 0U, "an extended image equals the image built from scratch");
            check(incremental_mismatches(source, heads, true) != 0U, "control: skipping the partial block mismatches");
        }
    check(kv::retile_first_block(37U, 64U) == 9U && kv::retile_first_block(64U, 65U) == 16U &&
              kv::retile_first_block(130U, 129U) == 32U && kv::retile_first_block(0U, 300U) == 0U,
          "re-tile starts at the partial block of the shorter prefix");
    const auto image = kv::make_image(nullptr, kv::image_layout(Source::tiled_bf16, 2U, 256U));
    check(kv::tasks_per_block(image) == 64U && kv::retile_tasks(image, 16U, 65U) == 64U &&
              kv::retile_tasks(image, 17U, 65U) == 0U && kv::retile_tasks(image, 20U, 65U) == 0U,
          "re-tile task counts");
}

int main() {
    statements();
    dispatch();
    incremental_image();
    for (const Source source : {Source::tiled_bf16, Source::tiled_f16v}) {
        image_is_a_paged_layer(source, 2U, 256U);
        image_is_a_paged_layer(source, 2U, 197U);
        image_is_a_paged_layer(source, 1U, 64U);
        image_is_a_paged_layer(source, 4U, 3U);
    }
    staged_tiles(2U, 256U);
    staged_tiles(2U, 197U);
    staged_tiles(1U, 67U);
    f16v_equal_on_normals();
    if (g_failures != 0) {
        std::printf("selected_flash_kv_tiled_tests: FAIL (%d)\n", g_failures);
        return 1;
    }
    std::printf("selected_flash_kv_tiled_tests: PASS\n");
    return 0;
}
