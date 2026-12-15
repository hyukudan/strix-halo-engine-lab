// Host unit and oracle tests of the 64-token block-tiled paged KV + index pool
// (strix/session/paged_kv_pool.hpp, attn_core/paged_kv_block_tiled.hpp): byte layout of the three forms, element
// addressing, BF16 / FP16 / int8 round trips through interleaved page tables, incremental sealing of the pooled index
// trailer against a batch oracle (with draft rollback), the stale-byte reader rule, the slot lifecycle, the cohort
// budget arithmetic on both sides of its boundary and the pre-softmax V-load hoist against the load-after-softmax order
// (complete blocks, partial tail blocks and poisoned stale tokens). Prints one PASS line; exit 0 only on PASS.
#include "attn_core/paged_kv_block_tiled.hpp"
#include "strix/session/paged_kv_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace pkv = strix::session::paged_kv;
namespace bt = strix::attn_core::paged_kv_block_tiled;
namespace q8 = strix::attn::kv_int8_token;
using pkv::LayoutKind;
using strix::numeric::bf16_bits::bf16_to_float;
using strix::numeric::bf16_bits::float_to_bf16;
using strix::numeric::f16_bits::f16_bits_to_f32;
using strix::numeric::f16_bits::f32_to_f16_bits;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
template <class F> bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}
std::uint32_t bits_of(float x) { return __builtin_bit_cast(std::uint32_t, x); }

// The Qwen4 sparse-attention shape of the layout arithmetic: 10 layers, 2 kv heads of width 256, 128 BF16 elements per
// pooled index key. A small shape keeps the data tests fast; the element formulas do not depend on the sizes.
constexpr pkv::Geometry kQwen4{10U, 2U, 256U, 128U};
constexpr pkv::Geometry kSmall{3U, 2U, 32U, 8U};
constexpr std::uint64_t KiB = 1024U, MiB = 1024U * KiB;

constexpr auto kExact = pkv::make_layout(LayoutKind::exact_bf16, kQwen4);
constexpr auto kFast = pkv::make_layout(LayoutKind::fast_f16v, kQwen4);
constexpr auto kTurbo = pkv::make_layout(LayoutKind::turbo_int8, kQwen4);
static_assert(kExact.k_bytes == 64U * KiB && kExact.v_bytes == 64U * KiB && kExact.index_bytes == 4U * KiB);
static_assert(kExact.scale_bytes == 0U && kExact.layer_bytes == 132U * KiB && kExact.bytes_per_token() == 21120U);
static_assert(kFast.layer_bytes == 132U * KiB && kFast.bytes_per_token() == 21120U);
static_assert(kTurbo.k_bytes == 32U * KiB && kTurbo.v_bytes == 32U * KiB && kTurbo.scale_bytes == 1U * KiB);
static_assert(kTurbo.index_bytes == 4U * KiB && kTurbo.layer_bytes == 69U * KiB && kTurbo.bytes_per_token() == 11040U);
// The FP32 scales of 2 kv heads fill the 1 KiB scale region exactly: 2 planes x 2 heads x 64 tokens x 4 bytes.
static_assert(std::uint64_t{2U} * kQwen4.kv_heads * pkv::kPageTokens * pkv::kScaleBytes == kTurbo.scale_bytes);

void check_layout() {
    require(pkv::kPageTokens == 64U && pkv::kPageBlocks == 16U && pkv::kPageTiles == 4U, "page quantum");
    require(kExact.page_bytes == 1320U * KiB && kTurbo.page_bytes == 690U * KiB, "page bytes");
    require(kExact.v_offset == kExact.k_bytes && kExact.index_offset == 128U * KiB, "exact offsets");
    require(kTurbo.scale_offset == 64U * KiB && kTurbo.index_offset == 65U * KiB, "int8 offsets");
    require(kExact.layer_page_offset(3U, 7U) == 3U * kExact.page_bytes + 7U * kExact.layer_bytes, "layer page offset");
    require(pkv::identity(LayoutKind::exact_bf16) == "kv-bf16-block64-v1" &&
            pkv::identity(LayoutKind::fast_f16v) == "kv-f16v-block64-v1" &&
            pkv::identity(LayoutKind::turbo_int8) == "kv-int8-block64-v1", "identities");
    require(pkv::bit_exact(LayoutKind::exact_bf16) && !pkv::bit_exact(LayoutKind::fast_f16v) &&
            !pkv::bit_exact(LayoutKind::turbo_int8), "only the BF16 form is bit exact");
    require(pkv::pages_for(0U) == 0U && pkv::pages_for(1U) == 1U && pkv::pages_for(64U) == 1U &&
            pkv::pages_for(65U) == 2U && pkv::pages_for(1U << 20U) == 16384U, "pages_for");
    require(pkv::pages_for(std::uint64_t{1U} << 38U) == std::uint64_t{1U} << 32U &&
            pkv::pages_for(~std::uint64_t{0}) == std::uint64_t{1U} << 58U, "pages_for does not narrow or wrap");
    // Any geometry: every region, and so every layer image, is a multiple of the 1 KiB quantum (a K tile read of any
    // layer is 128-byte aligned in the page), also with an odd index width and an odd head count.
    for (const auto kind : {LayoutKind::exact_bf16, LayoutKind::fast_f16v, LayoutKind::turbo_int8})
        for (const auto& g : {pkv::Geometry{3U, 2U, 32U, 8U}, pkv::Geometry{5U, 3U, 48U, 7U}, pkv::Geometry{2U, 1U, 16U, 1U},
                 pkv::Geometry{7U, 5U, 80U, 129U}}) {
            const auto l = pkv::make_layout(kind, g);
            require(l.k_bytes % 1024U == 0U && l.v_offset % 1024U == 0U && l.scale_offset % 1024U == 0U &&
                    l.index_offset % 1024U == 0U && l.layer_bytes % 1024U == 0U, "regions are 1 KiB aligned");
            require(l.index_bytes >= 16U * g.index_elements * 2U && l.index_bytes < 16U * g.index_elements * 2U + 1024U,
                "index trailer is padded to the quantum");
            require(l.scale_bytes >= (kind == LayoutKind::turbo_int8 ? 2U * g.kv_heads * 64U * 4U : 0U), "scale region holds FP32 scales");
            for (std::uint32_t layer = 0; layer < g.layers; ++layer)
                require((l.layer_page_offset(3U, layer) + l.k_offset) % 128U == 0U, "K plane of every layer is 128-byte aligned");
            require(l.layer_bytes == l.k_bytes + l.v_bytes + l.scale_bytes + l.index_bytes &&
                    l.page_bytes == std::uint64_t{l.layer_bytes} * g.layers, "regions are disjoint and cover the image");
        }
    require(throws([] { (void)pkv::make_layout(LayoutKind::exact_bf16, pkv::Geometry{1U, 2U, 24U, 8U}); }),
        "head width must be a multiple of the feature tile");
}

// K and V element maps are bijections with the stated adjacency, for the Qwen4 shape.
void check_addressing() {
    const auto& g = kQwen4;
    const std::uint32_t elements = pkv::kPageTokens * g.kv_heads * g.head_dim;
    std::vector<std::uint8_t> seen_k(elements, 0U), seen_v(elements, 0U);
    for (std::uint32_t t = 0; t < pkv::kPageTokens; ++t)
        for (std::uint32_t h = 0; h < g.kv_heads; ++h)
            for (std::uint32_t f = 0; f < g.head_dim; ++f) {
                const auto k = bt::k_element(g, t, h, f), v = bt::v_element(g, t, h, f);
                require(k < elements && v < elements, "element in range");
                ++seen_k[k];
                ++seen_v[v];
                const std::uint32_t pblk = t / 4U, tok = t % 4U, tile = f / 16U, d = f % 16U;
                // K [16 pblk][kv_h][16 tiles][4 tok][16]
                require(k == (((pblk * g.kv_heads + h) * 16U + tile) * 4U + tok) * 16U + d, "K block-tiled index");
                // the 4 x 16 operand tile of (block, head, tile) is one run of 64 elements
                require(k - bt::k_element(g, pblk * 4U, h, tile * 16U) == tok * 16U + d, "K tile adjacency");
                // V [16 pblk][kv_h][256][4 tok]
                require(v == ((pblk * g.kv_heads + h) * g.head_dim + f) * 4U + tok, "V transposed index");
                require(v - bt::v_element(g, pblk * 4U, h, f) == tok, "V group adjacency");
            }
    require(std::all_of(seen_k.begin(), seen_k.end(), [](std::uint8_t n) { return n == 1U; }), "K map is a bijection");
    require(std::all_of(seen_v.begin(), seen_v.end(), [](std::uint8_t n) { return n == 1U; }), "V map is a bijection");
    // a 16-token tile of one head is 4 consecutive blocks: 4 * (kv_heads) block images apart
    require(bt::k_element(g, 16U, 0U, 0U) - bt::k_element(g, 0U, 0U, 0U) == 4U * g.kv_heads * g.head_dim * 4U,
        "tile stride");
    require(bt::scale_element(g, bt::kPlaneV, 1U, 63U) == 2U * g.kv_heads * 64U - 1U, "scale index");
    require(bt::index_element(g, 15U, 127U) == 16U * 128U - 1U, "index element");
}

// A pool with several slots whose appends interleave (non-contiguous page tables) plus an arena.
struct Fixture {
    pkv::Layout layout;
    pkv::PagedKvIndexPool pool;
    std::vector<std::uint8_t> arena;

    Fixture(LayoutKind kind, const pkv::Geometry& g, std::uint32_t pages, std::uint32_t slots)
        : layout(pkv::make_layout(kind, g)), pool(pkv::PoolConfig{layout, pages, slots}),
          arena(std::size_t{pages} * layout.page_bytes, std::uint8_t{0xa5U}) {}
    bt::LayerView view(std::uint32_t slot, std::uint32_t layer) {
        return {arena.data(), pool.page_table(slot).data(), layout, layer};
    }
};

std::vector<std::uint16_t> random_rows(std::mt19937& random, std::size_t elements, float sigma) {
    std::normal_distribution<float> normal(0.0F, sigma);
    std::vector<std::uint16_t> rows(elements);
    for (auto& r : rows) r = float_to_bf16(normal(random));
    return rows;
}

// Appends rows of every layer to three slots in interleaved steps; returns the canonical rows per (slot, layer).
template <LayoutKind Kind>
struct Filled {
    Fixture fx;
    std::vector<std::vector<std::uint16_t>> k, v;  // [slot * layers + layer][rows][kv_heads][head_dim]
    std::vector<std::uint32_t> rows;

    explicit Filled(std::uint32_t seed, float sigma = 1.0F) : fx(Kind, kSmall, 24U, 3U), rows(3U, 0U) {
        const auto& g = kSmall;
        std::mt19937 random(seed);
        k.resize(std::size_t{3U} * g.layers);
        v.resize(std::size_t{3U} * g.layers);
        for (std::uint32_t slot = 0; slot < 3U; ++slot) fx.pool.open(slot);
        for (std::uint32_t step = 0; step < 40U; ++step) {
            const std::uint32_t slot = step % 3U, count = 1U + static_cast<std::uint32_t>(random() % 23U);
            const auto first = fx.pool.length(slot);
            require(fx.pool.append(slot, count), "fixture append");
            for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
                const auto nk = random_rows(random, std::size_t{count} * g.kv_heads * g.head_dim, sigma);
                const auto nv = random_rows(random, std::size_t{count} * g.kv_heads * g.head_dim, sigma);
                const auto status = bt::append_rows_reference<Kind>(fx.view(slot, layer), first, count, nk.data(), nv.data());
                require(status == 0U, "finite rows store without a status");
                auto& sk = k[std::size_t{slot} * g.layers + layer];
                auto& sv = v[std::size_t{slot} * g.layers + layer];
                sk.insert(sk.end(), nk.begin(), nk.end());
                sv.insert(sv.end(), nv.begin(), nv.end());
            }
            rows[slot] += count;
        }
        require(!fx.pool.contiguous(1U) || !fx.pool.contiguous(2U), "interleaved slots are not all contiguous");
    }
};

void check_exact_round_trip() {
    Filled<LayoutKind::exact_bf16> filled(11U);
    const auto& g = kSmall;
    const auto& l = filled.fx.layout;
    for (std::uint32_t slot = 0; slot < 3U; ++slot)
        for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
            const auto& sk = filled.k[std::size_t{slot} * g.layers + layer];
            const auto& sv = filled.v[std::size_t{slot} * g.layers + layer];
            std::vector<float> gk(sk.size()), gv(sv.size());
            const auto view = filled.fx.view(slot, layer);
            bt::gather_rows_reference<LayoutKind::exact_bf16>(view, 0U, filled.rows[slot], gk.data(), gv.data());
            for (std::size_t i = 0; i < sk.size(); ++i)
                require(bits_of(gk[i]) == std::uint32_t{sk[i]} << 16U && bits_of(gv[i]) == std::uint32_t{sv[i]} << 16U,
                    "exact form returns the canonical BF16 bits");
            // The stored bytes are the canonical bits at the documented address (little-endian 16-bit elements).
            for (std::uint32_t r = 0; r < filled.rows[slot]; ++r)
                for (std::uint32_t h = 0; h < g.kv_heads; ++h)
                    for (std::uint32_t f = 0; f < g.head_dim; ++f) {
                        const std::uint8_t* page = filled.fx.arena.data() +
                            l.layer_page_offset(filled.fx.pool.page_of(slot, r), layer);
                        std::uint16_t kb = 0, vb = 0;
                        std::memcpy(&kb, page + l.k_offset + 2U * bt::k_element(g, r % 64U, h, f), 2U);
                        std::memcpy(&vb, page + l.v_offset + 2U * bt::v_element(g, r % 64U, h, f), 2U);
                        const std::size_t at = (std::size_t{r} * g.kv_heads + h) * g.head_dim + f;
                        require(kb == sk[at] && vb == sv[at], "exact bytes at the block-tiled address");
                    }
        }
}

void check_fast_round_trip() {
    const auto& g = kSmall;
    // Values in the binary16 normal range: the FP16 V equals the BF16 value, K is the exact form.
    Filled<LayoutKind::fast_f16v> filled(12U);
    for (std::uint32_t slot = 0; slot < 3U; ++slot)
        for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
            const auto& sk = filled.k[std::size_t{slot} * g.layers + layer];
            const auto& sv = filled.v[std::size_t{slot} * g.layers + layer];
            std::vector<float> gk(sk.size()), gv(sv.size());
            bt::gather_rows_reference<LayoutKind::fast_f16v>(filled.fx.view(slot, layer), 0U, filled.rows[slot],
                gk.data(), gv.data());
            for (std::size_t i = 0; i < sk.size(); ++i) {
                require(bits_of(gk[i]) == std::uint32_t{sk[i]} << 16U, "fast form keeps BF16 K bits");
                const float x = bf16_to_float(sv[i]);
                require(bits_of(gv[i]) == bits_of(f16_bits_to_f32(f32_to_f16_bits(x))), "fast V is the binary16 rounding");
                if (std::fabs(x) >= 0x1p-14F && std::fabs(x) <= 65504.0F)
                    require(bits_of(gv[i]) == bits_of(x), "a binary16 normal keeps the BF16 value");
            }
        }
    // Outside the normal range the form changes bits: it is not an EXACT form.
    Fixture fx(LayoutKind::fast_f16v, kSmall, 1U, 1U);
    fx.pool.open(0U);
    require(fx.pool.append(0U, 1U), "append");
    std::vector<std::uint16_t> k(std::size_t{g.kv_heads} * g.head_dim, float_to_bf16(1.0F)), v(k.size());
    const float specials[] = {0.0F, -0.0F, 0x1.8p-26F, 1.0e6F, -1.0e6F, std::numeric_limits<float>::infinity()};
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = float_to_bf16(specials[i % std::size(specials)]);
    (void)bt::append_rows_reference<LayoutKind::fast_f16v>(fx.view(0U, 0U), 0U, 1U, k.data(), v.data());
    std::vector<float> gk(k.size()), gv(v.size());
    bt::gather_rows_reference<LayoutKind::fast_f16v>(fx.view(0U, 0U), 0U, 1U, gk.data(), gv.data());
    require(bits_of(gv[0]) == 0U && bits_of(gv[1]) == 0x80000000U, "signed zeros survive");
    require(gv[2] != bf16_to_float(v[2]) && std::isinf(gv[3]) && std::isinf(gv[4]) && gv[4] < 0.0F && std::isinf(gv[5]),
        "values outside the binary16 range change");
}

// One int8 row against the independent statement of the form: kv-int8-tok-v1 (encode_row_ref) on the BF16 values, the
// FP32 scale stored as its 4 bytes. Returns the largest |code| of the row.
int check_int8_row(const pkv::Layout& l, const std::uint8_t* page, std::uint32_t token, std::uint32_t head,
    std::uint32_t plane, const std::uint16_t* source, const float* got) {
    const auto& g = l.geometry;
    std::vector<float> x(g.head_dim);
    float amax = 0.0F;
    for (std::uint32_t f = 0; f < g.head_dim; ++f) {
        x[f] = bf16_to_float(source[f]);
        amax = std::max(amax, std::fabs(x[f]));
    }
    std::vector<std::int8_t> codes(g.head_dim);
    float s = 0.0F;
    require(q8::encode_row_ref(x.data(), g.head_dim, codes.data(), s) == 0U, "a finite row has no status");
    require(bits_of(s) == bits_of(amax / 127.0F) && std::isfinite(s), "int8 scale is FP32 amax / 127");
    require((amax == 0.0F) == (s == 0.0F), "a non-zero finite row has a non-zero scale");
    std::uint32_t stored = 0;
    std::memcpy(&stored, page + l.scale_offset + 4U * bt::scale_element(g, plane, head, token), 4U);
    require(stored == bits_of(s), "the stored scale is the 4 bytes of the FP32 scale");
    int largest = 0;
    for (std::uint32_t f = 0; f < g.head_dim; ++f) {
        const std::uint32_t element = plane == 0U ? bt::k_element(g, token, head, f) : bt::v_element(g, token, head, f);
        const auto byte = static_cast<std::int8_t>(page[(plane == 0U ? l.k_offset : l.v_offset) + element]);
        require(byte == codes[f], "int8 code at the block-tiled address is the kv-int8-tok-v1 code");
        require(static_cast<float>(byte) == std::clamp(std::rint(x[f] / s), -127.0F, 127.0F) || s == 0.0F, "int8 code statement");
        require(bits_of(got[f]) == bits_of(static_cast<float>(byte) * s), "int8 reader value");
        // half a step, plus the rounding of the quotient and of the product
        require(std::isfinite(got[f]) && std::fabs(got[f] - x[f]) <= 0.5F * s + amax * 0x1p-21F, "int8 error bound");
        largest = std::max(largest, std::abs(static_cast<int>(byte)));
    }
    return largest;
}

void check_int8_round_trip() {
    const auto& g = kSmall;
    // Amplitudes across the whole finite range. The scale of a row at 1e-6 is below the smallest binary16 (5.96e-8) and
    // the scale of a row at 1e7 is above the largest (65504): both are ordinary FP32 scales here.
    for (const float sigma : {1.0F, 0.01F, 300.0F, 2.0e-5F, 1.0e-6F, 1.0e7F, 1.0e-30F, 1.0e30F}) {
        Filled<LayoutKind::turbo_int8> filled(13U, sigma);
        const auto& l = filled.fx.layout;
        for (std::uint32_t slot = 0; slot < 3U; ++slot)
            for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
                const auto& sk = filled.k[std::size_t{slot} * g.layers + layer];
                const auto& sv = filled.v[std::size_t{slot} * g.layers + layer];
                std::vector<float> gk(sk.size()), gv(sv.size());
                bt::gather_rows_reference<LayoutKind::turbo_int8>(filled.fx.view(slot, layer), 0U, filled.rows[slot],
                    gk.data(), gv.data());
                for (std::uint32_t r = 0; r < filled.rows[slot]; ++r)
                    for (std::uint32_t h = 0; h < g.kv_heads; ++h)
                        for (std::uint32_t plane = 0; plane < 2U; ++plane) {
                            const std::size_t at = (std::size_t{r} * g.kv_heads + h) * g.head_dim;
                            const std::uint8_t* page = filled.fx.arena.data() +
                                l.layer_page_offset(filled.fx.pool.page_of(slot, r), layer);
                            const int largest = check_int8_row(l, page, r % 64U, h, plane,
                                (plane == 0U ? sk : sv).data() + at, (plane == 0U ? gk : gv).data() + at);
                            require(largest == 127, "the row maximum takes the full code range at every amplitude");
                        }
            }
    }
    // Rows at the edges of the finite BF16 range, where a narrower scale would be zero or infinite: the smallest
    // subnormal, small normals (row maxima below 3.8e-6), large values (row maxima from 8.32e6) and the largest finite.
    {
        const float maxima[] = {bf16_to_float(0x0001U), 0x1p-126F, 1.0e-20F, 2.2e-6F, 3.7e-6F, 8.32e6F, 1.0e7F, 3.0e20F,
            bf16_to_float(0x7f7fU)};
        const auto rows = static_cast<std::uint32_t>(std::size(maxima));
        Fixture fx(LayoutKind::turbo_int8, kSmall, 1U, 1U);
        fx.pool.open(0U);
        require(fx.pool.append(0U, rows), "append");
        const std::size_t row = std::size_t{g.kv_heads} * g.head_dim;
        std::vector<std::uint16_t> k(rows * row), v(rows * row);
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::size_t i = 0; i < row; ++i) {
                const float ramp = static_cast<float>(static_cast<int>(i % g.head_dim) - 9) / static_cast<float>(g.head_dim);
                k[r * row + i] = float_to_bf16(i % g.head_dim == 5U ? maxima[r] : maxima[r] * ramp);
                v[r * row + i] = float_to_bf16(i % g.head_dim == 7U ? -maxima[r] : maxima[r] * ramp * 0.5F);
            }
        require(bt::append_rows_reference<LayoutKind::turbo_int8>(fx.view(0U, 0U), 0U, rows, k.data(), v.data()) == 0U,
            "finite rows at the range edges store without a status");
        std::vector<float> gk(k.size()), gv(v.size());
        bt::gather_rows_reference<LayoutKind::turbo_int8>(fx.view(0U, 0U), 0U, rows, gk.data(), gv.data());
        const std::uint8_t* page = fx.arena.data() + fx.layout.layer_page_offset(fx.pool.page_of(0U, 0U), 0U);
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t h = 0; h < g.kv_heads; ++h) {
                const std::size_t at = (std::size_t{r} * g.kv_heads + h) * g.head_dim;
                require(check_int8_row(fx.layout, page, r, h, 0U, k.data() + at, gk.data() + at) == 127 &&
                        check_int8_row(fx.layout, page, r, h, 1U, v.data() + at, gv.data() + at) == 127,
                    "range-edge rows keep the full code range");
                // The row maximum itself comes back within one rounding of the product, never zero, never NaN.
                require(std::fabs(gk[at + 5U] - maxima[r]) <= maxima[r] * 0x1p-7F && gk[at + 5U] > 0.0F &&
                        std::fabs(gv[at + 7U] + maxima[r]) <= maxima[r] * 0x1p-7F && gv[at + 7U] < 0.0F,
                    "a small or large finite row decodes to its values");
            }
    }
    // Zero rows and non-finite rows.
    Fixture fx(LayoutKind::turbo_int8, kSmall, 1U, 1U);
    fx.pool.open(0U);
    require(fx.pool.append(0U, 2U), "append");
    const std::size_t row = std::size_t{g.kv_heads} * g.head_dim;
    std::vector<std::uint16_t> k(2U * row, 0U), v(2U * row, 0U);
    v[row + 3U] = float_to_bf16(std::numeric_limits<float>::quiet_NaN());
    k[row + 5U] = float_to_bf16(1.0F);
    const auto status = bt::append_rows_reference<LayoutKind::turbo_int8>(fx.view(0U, 0U), 0U, 2U, k.data(), v.data());
    require(status == q8::status_nonfinite, "a non-finite row raises the status");
    std::vector<float> gk(2U * row), gv(2U * row);
    bt::gather_rows_reference<LayoutKind::turbo_int8>(fx.view(0U, 0U), 0U, 2U, gk.data(), gv.data());
    for (std::size_t i = 0; i < row; ++i) require(bits_of(gk[i]) == 0U && bits_of(gv[i]) == 0U, "zero row decodes to zero");
    for (std::uint32_t f = 0; f < g.head_dim; ++f) require(std::isnan(gv[row + f]), "non-finite row decodes non-finite");
    require(gk[row + 5U] == 127.0F * (1.0F / 127.0F) && gk[row + 4U] == 0.0F, "the finite plane of that token is unaffected");
    // An infinite value: scale NaN (never +Inf), status raised, the row decodes to NaN.
    v[3U] = float_to_bf16(std::numeric_limits<float>::infinity());
    require(bt::append_rows_reference<LayoutKind::turbo_int8>(fx.view(0U, 0U), 0U, 1U, k.data(), v.data()) ==
            q8::status_nonfinite, "an infinite row raises the status");
    bt::gather_rows_reference<LayoutKind::turbo_int8>(fx.view(0U, 0U), 0U, 1U, gk.data(), gv.data());
    for (std::uint32_t f = 0; f < g.head_dim; ++f) require(std::isnan(gv[f]) && bits_of(gk[f]) == 0U, "infinite row decodes to NaN");
}

// A stand-in for the indexer block pool: any deterministic function of the 4 token rows of a block. The trailer only
// stores the bits it is handed, so the test needs a key that changes whenever a token of the block changes.
std::vector<std::uint16_t> toy_block_key(const std::vector<std::uint32_t>& tokens, std::uint32_t block, std::uint32_t layer,
    std::uint32_t elements) {
    std::vector<std::uint16_t> key(elements);
    for (std::uint32_t e = 0; e < elements; ++e) {
        std::uint32_t x = 0x9e3779b9U * (layer + 1U) + e;
        for (std::uint32_t t = 0; t < 4U; ++t) x = (x ^ tokens[block * 4U + t]) * 0x85ebca6bU + (x >> 13U);
        key[e] = static_cast<std::uint16_t>(x >> 8U);
    }
    return key;
}

void check_incremental_sealing() {
    const auto& g = kSmall;
    std::mt19937 random(21U);
    std::uint64_t seals = 0, reseals = 0;
    for (std::uint32_t trial = 0; trial < 60U; ++trial) {
        Fixture fx(LayoutKind::exact_bf16, g, 12U, 2U);
        fx.pool.open(0U);
        fx.pool.open(1U);
        require(fx.pool.append(1U, 70U), "the other slot interleaves pages");
        std::vector<std::uint32_t> tokens;  // committed + draft "rows" of slot 0, one id per position
        std::vector<std::uint32_t> sealed_with;  // block -> first token id it was sealed with (staleness check)
        const auto seal_all = [&] {
            const auto pending = fx.pool.seal_pending(0U);
            require(pending.first == fx.pool.sealed_blocks(0U) && pending.end == tokens.size() / 4U, "pending range");
            for (std::uint32_t layer = 0; layer < g.layers; ++layer)
                for (std::uint32_t b = pending.first; b < pending.end; ++b) {
                    const auto key = toy_block_key(tokens, b, layer, g.index_elements);
                    bt::seal_index_reference(fx.view(0U, layer), {b, b + 1U}, key.data());
                }
            seals += pending.count();
            sealed_with.resize(pending.end);
            for (std::uint32_t b = pending.first; b < pending.end; ++b) sealed_with[b] = tokens[b * 4U];
            fx.pool.seal(0U, pending.end);
            require(fx.pool.unsealed_tokens(0U) < 4U && fx.pool.unsealed_tokens(0U) == tokens.size() % 4U,
                "at most 3 unsealed tail tokens");
        };
        for (std::uint32_t step = 0; step < 50U && tokens.size() < 300U; ++step) {
            const std::uint32_t count = 1U + static_cast<std::uint32_t>(random() % 9U);
            if (step % 2U == 1U && fx.pool.slot_pages(1U) < 5U) require(fx.pool.append(1U, 40U), "interleave");
            require(fx.pool.append(0U, count), "append");
            for (std::uint32_t i = 0; i < count; ++i) tokens.push_back(static_cast<std::uint32_t>(random()));
            seal_all();
            if (random() % 3U == 0U && !tokens.empty()) {  // a verify window rejects the last rows
                const auto before = fx.pool.sealed_blocks(0U);
                const auto keep = static_cast<std::uint32_t>(tokens.size() - 1U - random() % std::min<std::size_t>(tokens.size(), 7U));
                fx.pool.truncate(0U, keep);
                tokens.resize(keep);
                require(fx.pool.sealed_blocks(0U) == std::min(before, keep / 4U), "a broken block loses its seal");
                reseals += before - fx.pool.sealed_blocks(0U);
            }
        }
        seal_all();
        // Batch oracle: the keys of every complete block of the final rows, formed in one pass.
        for (std::uint32_t layer = 0; layer < g.layers; ++layer)
            for (std::uint32_t b = 0; b < tokens.size() / 4U; ++b) {
                const auto key = toy_block_key(tokens, b, layer, g.index_elements);
                for (std::uint32_t e = 0; e < g.index_elements; ++e)
                    require(bt::load_index_bits(fx.view(0U, layer), b, e) == key[e], "incremental trailer equals the batch pool");
            }
        require(throws([&] { fx.pool.seal(0U, static_cast<std::uint32_t>(tokens.size() / 4U) + 1U); }),
            "an incomplete block cannot be sealed");
    }
    require(seals > 2000U && reseals > 100U, "sealing test covered seals and re-seals");
}

// Reader rule of the trailer: an entry at or past the sealed count is stale and is not read. A rollback leaves the old
// key of a broken block in place; a recycled page arrives with the previous owner's keys.
void check_stale_trailer_rule() {
    const auto& g = kSmall;
    Fixture fx(LayoutKind::exact_bf16, g, 4U, 2U);
    fx.pool.open(0U);
    require(fx.pool.append(0U, 24U), "append");
    std::vector<std::uint32_t> tokens(24U);
    for (std::uint32_t i = 0; i < 24U; ++i) tokens[i] = 100U + i;
    for (std::uint32_t b = 0; b < 6U; ++b)
        bt::seal_index_reference(fx.view(0U, 0U), {b, b + 1U}, toy_block_key(tokens, b, 0U, g.index_elements).data());
    fx.pool.seal(0U, 6U);
    const auto old_key = toy_block_key(tokens, 5U, 0U, g.index_elements);
    require(fx.pool.trailer_readable(0U, 5U) && !fx.pool.trailer_readable(0U, 6U), "sealed entries are readable");
    // Reject the last 3 rows: block 5 is no longer complete.
    fx.pool.truncate(0U, 21U);
    require(fx.pool.sealed_blocks(0U) == 5U && !fx.pool.trailer_readable(0U, 5U) && fx.pool.trailer_readable(0U, 4U),
        "a broken block is outside the readable trailer");
    require(bt::load_index_bits(fx.view(0U, 0U), 5U, 0U) == old_key[0],
        "the stale key is still in the page: only the sealed count excludes it");
    // Different rows complete the block: it is pending again and the new key replaces the stale one.
    require(fx.pool.append(0U, 3U), "append");
    for (std::uint32_t i = 21U; i < 24U; ++i) tokens[i] = 900U + i;
    const auto pending = fx.pool.seal_pending(0U);
    require(pending.first == 5U && pending.end == 6U && !fx.pool.trailer_readable(0U, 5U), "the block is pending, not readable");
    const auto new_key = toy_block_key(tokens, 5U, 0U, g.index_elements);
    require(new_key != old_key, "the key follows the rows");
    bt::seal_index_reference(fx.view(0U, 0U), pending, new_key.data());
    fx.pool.seal(0U, 6U);
    for (std::uint32_t e = 0; e < g.index_elements; ++e)
        require(bt::load_index_bits(fx.view(0U, 0U), 5U, e) == new_key[e], "the re-sealed entry holds the new key");
    // A recycled page: the next owner's trailer starts with the previous owner's keys and none of them is readable.
    fx.pool.close(0U);
    fx.pool.open(1U);
    require(fx.pool.append(1U, 24U) && fx.pool.page_of(1U, 0U) == 0U, "the page is recycled");
    require(bt::load_index_bits(fx.view(1U, 0U), 5U, 0U) == new_key[0], "the recycled page still holds the old owner's key");
    for (std::uint32_t b = 0; b < 6U; ++b) require(!fx.pool.trailer_readable(1U, b), "no entry of a recycled page is readable before its seal");
    require(fx.pool.seal_pending(1U).first == 0U && fx.pool.seal_pending(1U).end == 6U, "every block of the new owner is pending");
}

void check_trailer_does_not_overlap() {
    // Sealing every block and then storing every row leaves both intact (regions are disjoint), all three forms.
    const auto run = [](auto kind_tag) {
        constexpr LayoutKind Kind = decltype(kind_tag)::value;
        const auto& g = kSmall;
        Fixture fx(Kind, g, 2U, 1U);
        fx.pool.open(0U);
        require(fx.pool.append(0U, 128U), "append");
        std::mt19937 random(5U);
        const auto k = random_rows(random, std::size_t{128U} * g.kv_heads * g.head_dim, 1.0F);
        const auto v = random_rows(random, k.size(), 1.0F);
        std::vector<std::uint16_t> keys(std::size_t{32U} * g.index_elements);
        for (auto& key : keys) key = static_cast<std::uint16_t>(random());
        for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
            bt::seal_index_reference(fx.view(0U, layer), {0U, 32U}, keys.data());
            (void)bt::append_rows_reference<Kind>(fx.view(0U, layer), 0U, 128U, k.data(), v.data());
        }
        const auto snapshot = fx.arena;
        for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
            for (std::uint32_t b = 0; b < 32U; ++b)
                for (std::uint32_t e = 0; e < g.index_elements; ++e)
                    require(bt::load_index_bits(fx.view(0U, layer), b, e) == keys[std::size_t{b} * g.index_elements + e],
                        "rows do not overwrite the trailer");
            bt::seal_index_reference(fx.view(0U, layer), {0U, 32U}, keys.data());
        }
        require(snapshot == fx.arena, "re-sealing the same keys is idempotent and touches no row byte");
    };
    run(std::integral_constant<LayoutKind, LayoutKind::exact_bf16>{});
    run(std::integral_constant<LayoutKind, LayoutKind::fast_f16v>{});
    run(std::integral_constant<LayoutKind, LayoutKind::turbo_int8>{});
}

void check_forks() {
    const auto layout = pkv::make_layout(LayoutKind::exact_bf16, {1, 1, 16, 16});
    pkv::PagedKvIndexPool pool({layout, 5, 3});
    pool.open(0);
    require(pool.reserve(0, 192) && pool.append(0, 67), "prefix");
    require(!pool.fork_prefix(0, 1), "pending trailer");
    pool.seal(0, 16);
    require(pool.fork_prefix(0, 1) && pool.fork_prefix(1, 2), "nested fork");
    require(!pool.fork_prefix(0, 1) && !pool.fork_prefix(0, 0), "busy");
    require(pool.used_pages() == 3 && pool.refcount(2) == 1 && pool.refcount(1) == 3 &&
            pool.sealed_blocks(2) == 16, "only live pages shared");
    std::vector<std::vector<unsigned char>> arena(5, std::vector<unsigned char>(layout.page_bytes, 42));
    const auto epoch = pool.table_epoch(1);
    require(!pool.append(1, 1) && !pool.append(1, 1, [](auto, auto){ return false; }) &&
            pool.table_epoch(1) == epoch && pool.used_pages() == 3, "failed copy atomic");
    unsigned copies = 0;
    auto copy = [&](auto old, auto fresh) {
        ++copies;
        arena[fresh] = arena[old];
        return true;
    };
    require(pool.append(1, 1, copy) && pool.table_epoch(1) != epoch, "tail detached");
    arena[pool.page_of(1, 67)].back() = 9;
    require(arena[pool.page_of(2, 66)].back() == 42 && pool.refcount(1) == 2, "isolated");
    require(!pool.append(2, 64, copy) && copies == 1, "capacity preflight");
    pool.truncate(0, 63);
    require(pool.trim(0) == 2 && pool.append(0, 2, copy) && copies == 2, "parent rollback");
    pool.close(0);
    require(pool.append(2, 1) && pool.refcount(0) == 2, "last owner writes directly");
    pool.truncate(2, 0);
    require(pool.append(2, 65) && pool.page_of(2, 0) != pool.page_of(1, 0), "full overwrite");
    pool.close(2);
    pool.close(1);
    require(pool.used_pages() == 0, "all pages released");
}

void check_lifecycle() {
    const auto layout = pkv::make_layout(LayoutKind::exact_bf16, kSmall);
    {   // Solo session: pages 0, 1, 2, ... in position order, the same ids after rollback and trim.
        pkv::PagedKvIndexPool pool(pkv::PoolConfig{layout, 64U, 1U});
        pool.open(0U);
        for (std::uint32_t step = 0; step < 500U; ++step) require(pool.append(0U, 1U + step % 7U), "solo append");
        const auto table = pool.page_table(0U);
        require(table.size() == pkv::pages_for(pool.length(0U)) && pool.contiguous(0U), "solo slot is contiguous");
        for (std::size_t i = 0; i < table.size(); ++i) require(table[i] == i, "solo pages are 0, 1, 2, ...");
        const auto length = pool.length(0U);
        const auto pages = pool.slot_pages(0U);
        const auto epoch = pool.table_epoch(0U);
        require(pool.append(0U, 15U), "draft rows");
        pool.truncate(0U, length);  // rejected drafts
        require(pool.length(0U) == length && pool.slot_pages(0U) >= pages, "rollback keeps the pages mapped");
        require(pool.append(0U, 15U) && pool.contiguous(0U), "rows after a rollback reuse the mapped pages");
        pool.truncate(0U, 100U);
        require(pool.trim(0U) == pool.committed_pages() - 2U && pool.slot_pages(0U) == 2U, "trim releases the tail pages");
        require(pool.table_epoch(0U) != epoch, "the table epoch moves with the table");
        require(pool.append(0U, 1000U) && pool.contiguous(0U) && pool.page_of(0U, 1099U) == 17U,
            "released pages come back lowest first");
        require(pool.used_bytes() == std::uint64_t{pool.used_pages()} * layout.page_bytes, "byte accounting");
        require(throws([&] { pool.truncate(0U, 5000U); }), "truncate past the end");
        require(throws([&] { (void)pool.page_of(0U, 64U * 64U); }), "unmapped position");
    }
    {   // Several slots: interleaved growth, budget refusal with no change, reuse after close.
        pkv::PagedKvIndexPool pool(pkv::PoolConfig{layout, 10U, 3U});
        require(throws([&] { (void)pool.append(0U, 1U); }), "a closed slot refuses rows");
        for (std::uint32_t s = 0; s < 3U; ++s) pool.open(s);
        require(throws([&] { pool.open(1U); }), "double open");
        for (std::uint32_t round = 0; round < 3U; ++round)
            for (std::uint32_t s = 0; s < 3U; ++s) require(pool.append(s, 64U), "interleaved append");
        require(pool.used_pages() == 9U && !pool.contiguous(0U), "interleaved tables are not contiguous");
        require(pool.page_table(1U)[0] == 1U && pool.page_table(1U)[1] == 4U && pool.page_table(1U)[2] == 7U, "table order");
        const auto epoch = pool.table_epoch(2U);
        require(!pool.append(2U, 200U), "over budget is refused");
        require(pool.length(2U) == 192U && pool.slot_pages(2U) == 3U && pool.used_pages() == 9U &&
                pool.table_epoch(2U) == epoch, "a refused append changes nothing");
        require(pool.append(2U, 64U) && pool.free_pages() == 0U && pool.peak_pages() == 10U, "last page");
        pool.close(1U);
        require(pool.free_pages() == 3U && !pool.is_open(1U), "close frees the pages");
        require(pool.append(0U, 128U), "freed pages are reused");
        require(pool.page_table(0U)[3] == 1U && pool.page_table(0U)[4] == 4U, "lowest free id first");
        pool.open(1U);
        require(pool.length(1U) == 0U && pool.sealed_blocks(1U) == 0U && pool.slot_pages(1U) == 0U, "reopened slot is empty");
        require(throws([&] { pool.close(1U); pool.close(1U); }), "double close");
    }
    {   // Pre-reservation keeps a slot contiguous while another slot allocates.
        pkv::PagedKvIndexPool pool(pkv::PoolConfig{layout, 40U, 2U});
        pool.open(0U);
        pool.open(1U);
        require(pool.reserve(0U, 16U * 64U), "reserve");
        for (std::uint32_t round = 0; round < 16U; ++round) require(pool.append(0U, 64U) && pool.append(1U, 64U), "append");
        require(pool.contiguous(0U) && pool.contiguous(1U) && pool.page_table(1U)[0] == 16U, "reserved slots stay contiguous");
        require(!pool.reserve(1U, 64U * 64U) && pool.slot_pages(1U) == 16U, "a refused reserve changes nothing");
    }
    {   // One slot up to 1 Mi positions: 16,384 table entries (64 KiB), the slot bound refuses more.
        pkv::PagedKvIndexPool pool(pkv::PoolConfig{layout, 16384U, 1U});
        pool.open(0U);
        require(pool.append(0U, 1U << 20U) && pool.page_table(0U).size() == 16384U, "1 Mi positions");
        require(pool.page_table(0U).size_bytes() == 64U * KiB && pool.contiguous(0U), "64 KiB page table");
        require(pool.page_of(0U, (1U << 20U) - 1U) == 16383U && !pool.append(0U, 1U), "slot bound");
    }
    {
        pkv::PageFreeList list(4U);
        const auto a = list.acquire();
        require(throws([&] { list.release(3U); }), "release of a page never handed out");
        list.release(a);
        require(throws([&] { list.release(a); }), "double release");
    }
}

// Cohort budget arithmetic on synthetic inputs placed on both sides of the admission boundary: a budget of exactly the
// other bytes plus N pages admits N pages, and one byte less refuses. No device or model size appears here.
void check_budget() {
    struct Case {
        const pkv::Layout* layout;
        std::uint32_t slots;
        std::uint64_t tokens, fixed, per_slot;
    };
    const Case cases[] = {
        {&kExact, 1U, 64U, 0U, 0U},
        {&kExact, 32U, 4096U, 5U * MiB + 3U, 70001U},
        {&kFast, 8U, 1000U, 123456789U, 64U * KiB},
        {&kTurbo, 64U, 2048U, 987654321U, 1U},
        {&kTurbo, 3U, 65U, 1U, 0U},
    };
    for (const auto& c : cases) {
        const std::uint64_t slot_pages = (c.tokens + 63U) / 64U, pages = c.slots * slot_pages;
        const std::uint64_t other = c.fixed + c.slots * c.per_slot;
        pkv::BudgetInput in;
        in.fixed_bytes = c.fixed;
        in.per_slot_bytes = c.per_slot;
        in.slots = c.slots;
        in.tokens_per_slot = c.tokens;
        in.device_budget_bytes = other + pages * c.layout->page_bytes;  // exactly fits
        const auto fits = pkv::plan_budget(*c.layout, in);
        require(fits.pages == pages && fits.pool_bytes == pages * c.layout->page_bytes &&
                fits.total_bytes == in.device_budget_bytes && fits.capacity_pages == pages && fits.admitted,
            "a budget of exactly the planned bytes is admitted");
        in.device_budget_bytes -= 1U;  // one byte short
        const auto short_one = pkv::plan_budget(*c.layout, in);
        require(short_one.capacity_pages == pages - 1U && !short_one.admitted && short_one.total_bytes == fits.total_bytes,
            "one byte below the planned bytes is refused");
        in.device_budget_bytes += c.layout->page_bytes;  // one byte short of one more page
        const auto slack = pkv::plan_budget(*c.layout, in);
        require(slack.capacity_pages == pages && slack.admitted, "slack below one page adds no capacity");
        in.device_budget_bytes = other;  // nothing left for the pool
        require(!pkv::plan_budget(*c.layout, in).admitted && pkv::plan_budget(*c.layout, in).capacity_pages == 0U,
            "no room beside the other bytes");
        in.device_budget_bytes = other > 0U ? other - 1U : 0U;
        require(!pkv::plan_budget(*c.layout, in).admitted, "a budget below the other bytes is refused");
        // The pool executes the admitted plan: every slot fills its share, and the capacity is the bound.
        pkv::PagedKvIndexPool pool(pkv::PoolConfig{*c.layout, static_cast<std::uint32_t>(fits.pages), c.slots});
        for (std::uint32_t slot = 0; slot < c.slots; ++slot) pool.open(slot);
        for (std::uint32_t slot = 0; slot < c.slots; ++slot)
            require(pool.append(slot, static_cast<std::uint32_t>(c.tokens)), "cohort append");
        require(pool.used_bytes() == fits.pool_bytes && pool.free_pages() == 0U &&
                !pool.append(0U, static_cast<std::uint32_t>(slot_pages * 64U - c.tokens) + 1U),
            "the pool holds exactly the planned bytes");
    }
    // Requests beyond any 32-bit page count are planned in 64 bits and refused; nothing wraps into an admitted plan.
    pkv::BudgetInput huge;
    huge.device_budget_bytes = ~std::uint64_t{0};
    huge.slots = 1U;
    huge.tokens_per_slot = std::uint64_t{1U} << 38U;  // 2^32 pages
    auto plan = pkv::plan_budget(kTurbo, huge);
    require(plan.pages == std::uint64_t{1U} << 32U && plan.pool_bytes == (std::uint64_t{1U} << 32U) * kTurbo.page_bytes &&
            plan.admitted, "2^38 tokens are 2^32 pages (admitted only by a budget that holds them)");
    huge.device_budget_bytes = 1024U * MiB * 1024U;
    require(!pkv::plan_budget(kTurbo, huge).admitted, "2^38 tokens do not fit a budget of 2^40 bytes");
    huge.tokens_per_slot = ~std::uint64_t{0};
    huge.slots = 0xffffffffU;
    huge.device_budget_bytes = ~std::uint64_t{0};
    plan = pkv::plan_budget(kExact, huge);
    require(plan.pool_bytes == ~std::uint64_t{0} && plan.total_bytes == ~std::uint64_t{0} && !plan.admitted,
        "an overflowing request saturates and is refused");
    huge.slots = 2U;
    huge.tokens_per_slot = 64U;
    huge.per_slot_bytes = ~std::uint64_t{0};
    require(!pkv::plan_budget(kExact, huge).admitted, "overflowing other bytes are refused");
    // Layout arithmetic: 131,072 positions are 2,048 pages, 2,640 MiB in the 16-bit forms and 1,380 MiB in the int8 form.
    require(2048U * kExact.page_bytes == 2640U * MiB && 2048U * kTurbo.page_bytes == 1380U * MiB, "aggregate pool bytes");
}

template <LayoutKind Kind>
void check_v_hoist(std::uint32_t seed) {
    using Hoist = bt::VLoadHoist<Kind>;
    const auto& g = kSmall;
    Filled<Kind> filled(seed);
    const auto& l = filled.fx.layout;
    std::mt19937 random(seed * 7U + 1U);
    std::uniform_real_distribution<float> uniform(0.0F, 1.0F);
    for (std::uint32_t trial = 0; trial < 40U; ++trial) {
        const std::uint32_t slot = trial % 3U, layer = trial % g.layers, head = trial % g.kv_heads;
        const auto view = filled.fx.view(slot, layer);
        const std::uint32_t complete = filled.rows[slot] / 4U;
        std::vector<std::uint32_t> blocks;  // selected blocks in key order
        for (std::uint32_t b = 0; b < complete; ++b)
            if (random() % 3U == 0U) blocks.push_back(b);
        if (blocks.empty()) blocks.push_back(0U);
        // Scores first; the weights exist only after the normalisation over every selected token.
        std::vector<float> score(blocks.size() * 4U);
        for (auto& s : score) s = uniform(random) * 6.0F - 3.0F;
        // Hoisted reader: stage every group while "scoring", before any weight exists.
        std::vector<typename Hoist::Group> staged(blocks.size() * g.head_dim);
        for (std::size_t i = 0; i < blocks.size(); ++i)
            for (std::uint32_t f = 0; f < g.head_dim; ++f)
                staged[i * g.head_dim + f] = Hoist::load(view.page(blocks[i] * 4U), l, blocks[i] % 16U, head, f,
                    Hoist::block_tokens(filled.rows[slot], blocks[i]));
        float sum = 0.0F;
        std::vector<float> p(score.size());
        for (std::size_t i = 0; i < score.size(); ++i) sum += (p[i] = std::exp(score[i]));
        for (auto& w : p) w /= sum;
        for (std::uint32_t f = 0; f < g.head_dim; ++f) {
            float hoisted = 0.0F, reference = 0.0F;
            for (std::size_t i = 0; i < blocks.size(); ++i)
                hoisted = Hoist::accumulate(hoisted, p.data() + i * 4U, staged[i * g.head_dim + f], 4U);
            // Reference reader: loads each token's value after the softmax, in key order.
            for (std::size_t i = 0; i < blocks.size(); ++i)
                for (std::uint32_t tok = 0; tok < 4U; ++tok) {
                    const std::uint32_t position = blocks[i] * 4U + tok;
                    const float product = p[i * 4U + tok] * bt::load_v<Kind>(view.page(position), l, position % 64U, head, f);
                    reference = reference + product;
                }
            require(bits_of(hoisted) == bits_of(reference), "hoisted V loads give the load-after-softmax bits");
        }
        // The group is one adjacent run at group_offset.
        const std::uint32_t b = blocks.front(), f = trial % g.head_dim;
        require(Hoist::group_offset(l, b % 16U, head, f) ==
                l.v_offset + l.v_element_bytes * bt::v_element(g, (b % 16U) * 4U, head, f), "group offset");
        require(Hoist::group_bytes(l) == 4U * l.v_element_bytes, "group bytes");
        if (Kind == LayoutKind::exact_bf16) {
            std::uint16_t raw[4];
            std::memcpy(raw, view.page(b * 4U) + Hoist::group_offset(l, b % 16U, head, f), sizeof(raw));
            const auto& sv = filled.v[std::size_t{slot} * g.layers + layer];
            for (std::uint32_t tok = 0; tok < 4U; ++tok)
                require(raw[tok] == sv[(std::size_t{b * 4U + tok} * g.kv_heads + head) * g.head_dim + f],
                    "one 8-byte read is the 4 token values of a feature");
        }
    }
    require(Hoist::staging_bytes(l, 5U) == 5U * g.head_dim * 16U && Hoist::admitted(l, 5U, 5U * g.head_dim * 16U) &&
            !Hoist::admitted(l, 6U, 5U * g.head_dim * 16U), "hoist staging admission");
}

// Partial tail blocks and stale tokens. The arena starts as 0xff bytes (BF16 NaN, FP16 NaN, int8 scale NaN), so every
// token the slot has not written is poison; a rollback then leaves finite stale rows behind the length. The hoisted
// reader, given the live token count, equals the reader that stops at the last position, bit for bit, and is finite.
template <LayoutKind Kind>
void check_v_hoist_partial(std::uint32_t seed) {
    using Hoist = bt::VLoadHoist<Kind>;
    const auto& g = kSmall;
    require(Hoist::block_tokens(0U, 0U) == 0U && Hoist::block_tokens(1U, 0U) == 1U && Hoist::block_tokens(4U, 0U) == 4U &&
            Hoist::block_tokens(4U, 1U) == 0U && Hoist::block_tokens(7U, 1U) == 3U && Hoist::block_tokens(9U, 1U) == 4U &&
            Hoist::block_tokens(0xffffffffU, 0x3fffffffU) == 3U && Hoist::block_tokens(5U, 0x40000000U) == 0U, "live tokens of a block");
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> uniform(0.0F, 1.0F);
    std::uint32_t partial_checked = 0;
    for (std::uint32_t trial = 0; trial < 24U; ++trial) {
        Fixture fx(Kind, g, 4U, 1U);
        std::fill(fx.arena.begin(), fx.arena.end(), std::uint8_t{0xffU});
        fx.pool.open(0U);
        const auto& l = fx.layout;
        const std::uint32_t rows = 5U + trial * 7U % 120U, rolled_back = trial % 3U == 0U ? 0U : 1U + trial % 6U;
        require(fx.pool.append(0U, rows + rolled_back), "append");
        const std::size_t row = std::size_t{g.kv_heads} * g.head_dim;
        const auto k = random_rows(random, (rows + rolled_back) * row, 1.0F);
        const auto v = random_rows(random, (rows + rolled_back) * row, 1.0F);
        const std::uint32_t layer = trial % g.layers, head = trial % g.kv_heads;
        const auto view = fx.view(0U, layer);
        require(bt::append_rows_reference<Kind>(view, 0U, rows + rolled_back, k.data(), v.data()) == 0U, "store");
        fx.pool.truncate(0U, rows);  // the draft rows stay in the page as finite stale values
        const std::uint32_t length = fx.pool.length(0U), blocks = (length + 3U) / 4U;
        std::vector<float> p(std::size_t{blocks} * 4U);  // weights of the live tokens; none exists for the others
        float sum = 0.0F;
        for (std::uint32_t t = 0; t < length; ++t) sum += (p[t] = std::exp(uniform(random) * 4.0F - 2.0F));
        for (std::uint32_t t = 0; t < length; ++t) p[t] /= sum;
        for (std::uint32_t f = 0; f < g.head_dim; ++f) {
            float hoisted = 0.0F, reference = 0.0F, careless = 0.0F;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const std::uint32_t live = Hoist::block_tokens(length, b);
                const auto group = Hoist::load(view.page(b * 4U), l, b % 16U, head, f, live);
                hoisted = Hoist::accumulate(hoisted, p.data() + std::size_t{b} * 4U, group, live);
                // What the rule forbids: all 4 tokens with zero weights for the stale ones.
                const auto all = Hoist::load(view.page(b * 4U), l, b % 16U, head, f, 4U);
                careless = Hoist::accumulate(careless, p.data() + std::size_t{b} * 4U, all, 4U);
            }
            for (std::uint32_t t = 0; t < length; ++t) {  // the incumbent order: stop at the last position
                const float product = p[t] * bt::load_v<Kind>(view.page(t), l, t % 64U, head, f);
                reference = reference + product;
            }
            require(std::isfinite(hoisted) && bits_of(hoisted) == bits_of(reference),
                "the hoist of a partial block gives the bits of the reader that stops at the last position");
            if (length % 4U != 0U && rolled_back == 0U)
                require(std::isnan(careless), "a zero weight does not exclude a poisoned stale token");
        }
        partial_checked += length % 4U != 0U;
    }
    require(partial_checked >= 12U, "partial tail blocks were covered");
}

}  // namespace

int main() {
    try {
        check_layout();
        check_addressing();
        check_exact_round_trip();
        check_fast_round_trip();
        check_int8_round_trip();
        check_incremental_sealing();
        check_stale_trailer_rule();
        check_trailer_does_not_overlap();
        check_forks();
        check_lifecycle();
        check_budget();
        check_v_hoist<LayoutKind::exact_bf16>(31U);
        check_v_hoist<LayoutKind::fast_f16v>(32U);
        check_v_hoist<LayoutKind::turbo_int8>(33U);
        check_v_hoist_partial<LayoutKind::exact_bf16>(41U);
        check_v_hoist_partial<LayoutKind::fast_f16v>(42U);
        check_v_hoist_partial<LayoutKind::turbo_int8>(43U);
    } catch (const std::exception& error) {
        std::cerr << "FAIL paged_kv_pool_tests: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS paged_kv_pool_tests\n";
    return 0;
}
