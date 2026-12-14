// Shared attention cache-row contract (strix/attn/cache_rows.hpp): RNE encoding vs an independent nearest-value
// reference, slot rule (full cache / ring), the Window reader's ring size, ring wrap overwrite, non-finite flag, and
// the MODEL_B geometries (MLA 576-wide rows in a full cache and in the SWA ring, 128-wide token keys in the indexer ring).
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/group_indexer.hpp"
#include "strix/core/a8g32.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace cr = strix::attn::cache_rows;

namespace {

int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

struct Rng {
    std::uint64_t s;
    std::uint32_t bits() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 32U);
    }
    float uniform() { return static_cast<float>(static_cast<double>(bits() >> 8U) / 8388608.0 - 1.0); }
};

float as_float(std::uint32_t u) {
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// Independent reference: the bf16 value nearest to x (exact in double), ties to the even mantissa; overflow past
// the largest finite bf16 by at least half an ulp -> infinity (IEEE RNE).
std::uint16_t nearest_bf16(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    const auto lo = static_cast<std::uint16_t>(u >> 16U);
    if ((u & 0xffffU) == 0U) return lo;
    const auto hi = static_cast<std::uint16_t>(lo + 1U);  // next magnitude (same sign); 0x7f80 / 0xff80 = inf
    const double ax = std::fabs(static_cast<double>(x));
    const double vl = std::fabs(static_cast<double>(cr::decode(lo)));
    // IEEE RNE rounds as if the exponent were unbounded: infinity stands for 2^128 (max finite has an odd mantissa)
    const double vh = (hi & 0x7f80U) == 0x7f80U ? std::ldexp(1.0, 128) : std::fabs(static_cast<double>(cr::decode(hi)));
    const double dl = ax - vl, dh = vh - ax;
    if (dl < dh) return lo;
    if (dh < dl) return hi;
    return (lo & 1U) == 0U ? lo : hi;
}

void encoding() {
    // hand cases: ties to even, carry into the exponent, signed zero, max finite, overflow to inf
    CHECK(cr::encode(1.0F) == 0x3f80U);
    CHECK(cr::encode(as_float(0x3f808000U)) == 0x3f80U);  // tie, even below
    CHECK(cr::encode(as_float(0x3f818000U)) == 0x3f82U);  // tie, even above
    CHECK(cr::encode(as_float(0x3f808001U)) == 0x3f81U);
    CHECK(cr::encode(as_float(0x3fffffffU)) == 0x4000U);  // carry
    CHECK(cr::encode(-0.0F) == 0x8000U);
    CHECK(cr::encode(as_float(0x7f7fffffU)) == 0x7f80U);  // rounds past max finite -> inf: flagged by finite()
    CHECK(!cr::finite(cr::encode(as_float(0x7f7fffffU))));
    Rng r{7};
    for (int k = 0; k < 2000000; ++k) {
        std::uint32_t u = r.bits();
        if ((u & 0x7f800000U) == 0x7f800000U) continue;  // finite inputs only (the contract's domain)
        const float x = as_float(u);
        if (cr::encode(x) != nearest_bf16(x)) {
            std::fprintf(stderr, "FAIL encode 0x%08x -> 0x%04x, nearest 0x%04x\n", u, cr::encode(x), nearest_bf16(x));
            ++failures;
            break;
        }
        CHECK(cr::decode(cr::encode(cr::decode(cr::encode(x)))) == cr::decode(cr::encode(x)));  // idempotent
    }
    CHECK(cr::finite(1.0F) && !cr::finite(std::numeric_limits<float>::infinity()) && !cr::finite(std::nanf("")));
}

void slots_and_rings() {
    cr::Rows full{576U, 0U};  // runtime values: the checks are not constant expressions
    CHECK(cr::slot(full, 123456U) == 123456U && cr::row_offset(full, 3U) == 3U * 576U);
    // the sparse flash Window reader (sparse_flash_mla.hpp key_row: pos & ring_mask) and the writer agree for a
    // power-of-two ring
    constexpr unsigned ring = cr::window_ring(512U, 1U);
    static_assert(ring == 512U && cr::is_pow2(ring));
    static_assert(cr::window_ring(512U, 64U) == 1024U && cr::window_ring(512U, 2U) == 1024U && cr::window_ring(1U, 1U) == 1U);
    cr::Rows swa{576U, ring};
    for (std::uint64_t p = 0; p < 5000U; p += 7U) CHECK(cr::slot(swa, p) == (p & (ring - 1U)));
    // a window of `w` keys plus a chunk of c rows never shares a slot inside one launch
    for (unsigned c : {1U, 3U, 64U, 513U}) {
        const unsigned rr = cr::window_ring(512U, c);
        CHECK(rr >= 512U - 1U + c);
    }
    // indexer token-key ring (not a power of two): slot = position % ring
    static_assert(strix::attn::group_indexer::token_ring_slots(
        strix::attn::group_indexer::Shape{4U, 16U, 128U, 512U, strix::attn::group_indexer::Pooling::GatedSoftmaxApe,
                                          strix::attn::group_indexer::OwnGroup::AlwaysOwn,
                                          strix::attn::group_indexer::ScoreScale::InHeadWeight},
        4U) == 7U);
    cr::Rows keys{128U, 7U};
    CHECK(cr::slot(keys, 20U) == 6U && cr::row_offset(keys, 21U) == 0U);
}

void store_reference() {
    // SWA ring of 8 rows of width 5: 13 positions written one per launch; the ring holds the last 8, each at p % 8.
    constexpr cr::Rows r{5U, 8U};
    std::vector<std::uint16_t> cache(8U * 5U, 0xdeadU);
    Rng g{11};
    std::vector<float> all(13U * 6U);
    for (auto& v : all) v = g.uniform() * 4.0F;
    for (unsigned p = 0; p < 13U; ++p) CHECK(cr::store_rows_ref(all.data() + p * 6U, 6U, nullptr, p, 1U, r, cache.data()));
    for (unsigned p = 5; p < 13U; ++p)
        for (unsigned i = 0; i < 5U; ++i) CHECK(cache[(p % 8U) * 5U + i] == cr::encode(all[p * 6U + i]));
    // explicit positions (a verify window), full cache; one non-finite element flags the call, bits still stored
    constexpr cr::Rows f{4U, 0U};
    std::vector<std::uint16_t> full(32U * 4U, 0U);
    const std::uint32_t pos[3] = {9U, 30U, 2U};
    std::vector<float> src(3U * 4U, 0.5F);
    src[5] = std::numeric_limits<float>::infinity();
    CHECK(!cr::store_rows_ref(src.data(), 4U, pos, 0U, 3U, f, full.data()));
    CHECK(full[30U * 4U + 1U] == 0x7f80U && full[9U * 4U] == cr::encode(0.5F) && full[2U * 4U + 3U] == cr::encode(0.5F));
    src[5] = 0.25F;
    CHECK(cr::store_rows_ref(src.data(), 4U, pos, 0U, 3U, f, full.data()));
    // the GLM C3 case: a value past the largest finite bf16 encodes to inf and flags
    src[0] = as_float(0x7f7fffffU);
    CHECK(!cr::store_rows_ref(src.data(), 4U, pos, 0U, 1U, f, full.data()));
}

// The producer-store form (src/attn_core/cache_rows.hpp ImageEpilogue on the q8a8 StoreImage path) rounds with the
// attention operand function tile::to_bf16 (attn_core/wmma_types.hpp), restated here: RNE, a NaN stays a quiet NaN.
std::uint16_t operand_bf16(float x) {
    std::uint32_t u = 0U;
    std::memcpy(&u, &x, sizeof u);
    if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>((u >> 16U) | 0x40U);
    return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U);
}

void checkpoint_ranges() {
    constexpr unsigned capacity = 11U;
    for (const unsigned ring : {0U, capacity}) {
        for (const unsigned keep : {0U, 4U, capacity, 15U}) {
            for (std::uint64_t frontier = 0; frontier <= 4U * capacity; ++frontier) {
                const cr::Rows layout{3U, ring};
                const auto spans = cr::checkpoint_spans(layout, frontier, keep);
                std::array<bool, 4U * capacity> copied{}, expected{};
                const auto history = std::min(ring, keep);
                const auto first = ring != 0U && frontier > history ? frontier - history : 0U;
                for (auto position = first; position < frontier; ++position)
                    expected[cr::slot(layout, position)] = true;
                for (unsigned i = 0; i < spans.count; ++i)
                    for (auto slot = spans.span[i].slot; slot < spans.span[i].slot + spans.span[i].rows; ++slot) {
                        CHECK(!copied[slot]);
                        copied[slot] = true;
                    }
                CHECK(copied == expected);
                if (ring && keep >= ring && frontier >= ring)
                    CHECK(spans.count == 1U && spans.span[0].slot == 0U && spans.span[0].rows == ring);
            }
        }
    }
}

// A new owner (or a restored forward) has just the live cache rows. Poison
// everything else, including the rotary tail, and compare the operand with
// the original BF16-valued FP32 rows, including signed zeros and wraparound.
void window_prefix() {
    constexpr unsigned cols = 512U, pitch = 576U, window = 512U;
    for (const unsigned p0 : {0U, 8U, 504U, 512U, 520U, 1024U, 4096U, 8192U, 8200U, 12288U}) {
        for (const unsigned n : {16U, 24U, 4096U}) {
            const unsigned live = p0 > 511U ? p0 - 511U : 0U;
            const auto view = cr::aligned_window<16U>(live, p0 + n);
            CHECK(view.begin == live / 16U * 16U && view.rows() == n + p0 - view.begin);
            if (p0 == 520U) CHECK(view.rows() == n + 520U && view.live - view.begin == 9U);
            const cr::Rows layout{pitch, cr::window_ring(window, n)};
            std::vector<std::uint16_t> image(std::size_t{layout.ring} * pitch, 0x7fc0U);
            const auto original = [](unsigned p, unsigned c) {
                if (c == 0U) return -0.0F;
                return static_cast<float>(static_cast<int>((p * 173U + c) % 509U) - 254);
            };
            for (unsigned p = live; p < p0 + n; ++p)
                for (unsigned c = 0; c < cols; ++c)
                    image[std::size_t{p % layout.ring} * pitch + c] = cr::encode(original(p, c));
            const cr::WindowPrefix<cols> read{image.data(), layout, view};
            CHECK(read.valid());
            for (unsigned p = view.begin; p < p0 + n + 15U; ++p) {
                const auto safe = view.readable(p);
                CHECK(safe >= live && safe < p0 + n);
                if (p >= live && p < p0 + n) CHECK(safe == p);
            }
            bool exact = true;
            for (unsigned r = 0; r < view.rows(); ++r) {
                std::array<float, cols> want{}, got{};
                for (unsigned c = 0; c < cols; ++c) {
                    if (view.begin + r >= live) want[c] = original(view.begin + r, c);
                    got[c] = read(std::size_t{r} * cols + c);
                }
                exact = exact && std::memcmp(want.data(), got.data(), sizeof(want)) == 0;
                // Compare both the codes and group metadata at the seams.
                if (r != 0U && r + 1U != view.rows() && r + view.begin != live && r + view.begin + 1U != p0) continue;
                std::array<std::int8_t, cols> a{}, b{};
                std::array<float, cols / 32U> da{}, db{};
                std::array<std::int32_t, cols / 32U> sa{}, sb{};
                strix::core::a8g32::quantize_row(want, a.data(), da.data(), sa.data());
                strix::core::a8g32::quantize_row(got, b.data(), db.data(), sb.data());
                CHECK(a == b && std::memcmp(da.data(), db.data(), sizeof(da)) == 0 && sa == sb);
            }
            CHECK(exact);
        }
    }
    const std::uint16_t full[] = {0U, 0U, 0x3f80U, 0x8000U};
    const cr::WindowPrefix<1U> linear{full, {2U, 0U}, cr::aligned_window<1U>(1U, 2U)};
    CHECK(linear.valid() && linear(0U) == 1.0F);
    CHECK((!cr::WindowPrefix<2U>{full, {1U, 0U}, linear.window}.valid()));
    CHECK((!cr::WindowPrefix<1U>{full, {2U, 1U}, {0U, 0U, 2U}}.valid()));
    CHECK((!cr::WindowPrefix<1U>{full, {2U, 3U}, linear.window}.valid()));
}

void store_epilogue_image() {
    // (1) operand rounding == encode on every non-NaN input; a NaN input raises the flag on both paths
    bool same = true, nan_flags = true;
    for (std::uint64_t u = 0; u <= 0xffffffffULL; u += 65521U) {
        const float x = as_float(static_cast<std::uint32_t>(u));
        if (std::isnan(x)) nan_flags = nan_flags && !cr::encodes_finite(x);
        else same = same && operand_bf16(x) == cr::encode(x) && cr::encodes_finite(x) == (cr::finite(x) && cr::finite(cr::encode(x)));
    }
    for (const std::uint32_t u : {0x7f7fffffU, 0x7f7f8000U, 0x7f7f7fffU, 0x7f800000U, 0xff800000U, 0x00000001U, 0x80000000U, 0x3f808000U})
        same = same && operand_bf16(as_float(u)) == cr::encode(as_float(u));
    CHECK(same);
    CHECK(nan_flags);
    CHECK(!cr::encodes_finite(as_float(0x7f7fffffU)) && cr::encodes_finite(as_float(0x7f7f7fffU)));
    // (2) subrow: the rope tail [512, 576) of a 576-wide query row k is row 9k + 8 of the buffer read as 64-wide rows
    CHECK(cr::subrow_ok(576U, 64U, 512U) && !cr::subrow_ok(576U, 64U, 500U) && !cr::subrow_ok(576U, 100U, 0U) &&
          !cr::subrow_ok(576U, 64U, 576U) && !cr::subrow_ok(576U, 0U, 0U));
    for (std::uint32_t k = 0; k < 300U; ++k)
        CHECK(cr::row_offset(cr::Rows{64U, 0U}, cr::subrow(k, 576U, 64U, 512U)) == std::size_t{k} * 576U + 512U);
    // (3) Hy4 query image, old vs new path (both through the reference writer, bits == the device writers):
    //     old: FP32 qfull = [K_b sums (512) | rope tail of qv (64)] -> store_rows rows of 576;
    //     new: the GEMM store writes operand_bf16(sum) at column o of row k (product h of query row r: k = r * H + h) and
    //          the tail goes through store_rows from qv (stride 256, columns 192..255) as 64-wide rows at subrow(k).
    constexpr unsigned kl = 512U, rope = 64U, row = kl + rope, qk = 256U, nope = 192U, H = 5U, R = 7U, N = R * H;
    Rng g{29};
    std::vector<float> sums(std::size_t{N} * kl), qv(std::size_t{N} * qk);
    for (auto& v : sums) v = g.uniform() * 300.0F;
    for (auto& v : qv) v = cr::decode(cr::encode(g.uniform() * 8.0F));  // the roped q row: bf16 values in FP32
    for (const bool poison : {false, true}) {
        if (poison) sums[3U * kl + 17U] = std::numeric_limits<float>::infinity();
        std::vector<float> qfull(std::size_t{N} * row);
        for (unsigned k = 0; k < N; ++k) {
            for (unsigned o = 0; o < kl; ++o) qfull[std::size_t{k} * row + o] = sums[std::size_t{k} * kl + o];
            for (unsigned i = 0; i < rope; ++i) qfull[std::size_t{k} * row + kl + i] = qv[std::size_t{k} * qk + nope + i];
        }
        std::vector<std::uint16_t> before(qfull.size(), 0x1234U), after(qfull.size(), 0x5678U);
        const bool ok_before = cr::store_rows_ref(qfull.data(), row, nullptr, 0U, N, cr::Rows{row, 0U}, before.data());
        bool ok_after = true;
        std::vector<unsigned> hits(after.size(), 0U);
        for (unsigned k = 0; k < N; ++k)
            for (unsigned o = 0; o < kl; o += 2U) {  // StoreImage::put: the pair (o, o + 1), flag rule of ImageEpilogue
                const float x0 = sums[std::size_t{k} * kl + o], x1 = sums[std::size_t{k} * kl + o + 1U];
                ok_after = ok_after && cr::encodes_finite(x0) && cr::encodes_finite(x1);
                after[std::size_t{k} * row + o] = operand_bf16(x0);
                after[std::size_t{k} * row + o + 1U] = operand_bf16(x1);
                ++hits[std::size_t{k} * row + o];
                ++hits[std::size_t{k} * row + o + 1U];
            }
        std::vector<std::uint32_t> pos(N);
        for (unsigned k = 0; k < N; ++k) pos[k] = cr::subrow(k, row, rope, kl);
        ok_after = cr::store_rows_ref(qv.data() + nope, qk, pos.data(), 0U, N, cr::Rows{rope, 0U}, after.data()) && ok_after;
        for (unsigned k = 0; k < N; ++k)
            for (unsigned i = 0; i < rope; ++i) ++hits[std::size_t{k} * row + kl + i];
        bool once = true;
        for (const unsigned h : hits) once = once && h == 1U;
        CHECK(once);
        CHECK(before == after);
        CHECK(ok_before == ok_after && ok_before == !poison);
    }
}

}  // namespace

int main() {
    encoding();
    slots_and_rings();
    store_reference();
    checkpoint_ranges();
    window_prefix();
    store_epilogue_image();
    if (failures != 0) {
        std::fprintf(stderr, "cache_rows: %d failures\n", failures);
        return 1;
    }
    std::printf("cache_rows: PASS\n");
    return 0;
}
