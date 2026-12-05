#include "attn_core/causal_gqa_reference.hpp"
#include "attn_core/hip_decode_wmma_plan.hpp"
#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/attn/long_context_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace sp = strix::attn_split;
namespace ac = strix::attn_core;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

constexpr unsigned kKvHeads = 2U;
constexpr unsigned kQueryHeads = 4U;
constexpr unsigned kDim = 4U;
constexpr unsigned kKvWidth = kKvHeads * kDim;
constexpr unsigned kQWidth = kQueryHeads * kDim;
constexpr unsigned kExtent = 31U;

float sample(unsigned i, unsigned salt) {
    return static_cast<float>(static_cast<int>((i * 73U + i / 11U + salt) % 127U) - 63) / 64.0F;
}

// Span replay keeps the reference's online state live across every boundary.
// The page layout and split traversal change while the sequence of FP32
// operations for each query head stays the same.
void test_span_replay(unsigned context, unsigned page_keys) {
    constexpr unsigned rows = 2U;
    const unsigned first = context - 1U;
    const unsigned published = first + rows;
    const unsigned page_count = (published + page_keys - 1U) / page_keys;
    std::vector<std::uint32_t> table(page_count);
    for (unsigned page = 0; page < page_count; ++page) table[page] = page_count - 1U - page;
    const sp::KvHeadPages pages{table.data(), page_count, page_count, page_keys};
    require(pages.valid(published, kKvHeads, kDim), "page geometry rejected");
    require(pages.page(page_count * page_keys) == sp::KvHeadPages::invalid_page, "page range");
    std::vector<float> keys(std::size_t{published} * kKvWidth);
    std::vector<float> values(keys.size()), pk(std::size_t{page_count} * page_keys * kKvWidth), pv(pk.size());
    for (unsigned key = 0; key < published; ++key) {
        for (unsigned h = 0; h < kKvHeads; ++h) {
            const auto offset = pages.offset(pages.page(key), key, h, kKvHeads, kDim);
            for (unsigned d = 0; d < kDim; ++d) {
                const unsigned i = key * kKvWidth + h * kDim + d;
                keys[i] = pk[offset + d] = sample(i, 5U);
                values[i] = pv[offset + d] = sample(i, 19U);
            }
        }
    }
    std::array<float, rows * kQWidth> q{}, expected{}, actual{};
    std::array<float, rows * kQueryHeads> sinks{};
    std::array<float, rows * kQueryHeads * kExtent> bias{};
    for (unsigned i = 0; i < q.size(); ++i) q[i] = sample(i, 34U);
    for (unsigned i = 0; i < sinks.size(); ++i) sinks[i] = sample(i, 87U);
    for (unsigned i = 0; i < bias.size(); ++i) bias[i] = sample(i, 47U);
    auto key_cache = keys;
    auto value_cache = values;
    ac::causal_gqa_reference({kQueryHeads, kKvHeads, kDim},
        {first, q, std::span(keys).subspan(std::size_t{first} * kKvWidth),
         std::span(values).subspan(std::size_t{first} * kKvWidth), kExtent, bias, sinks},
        {key_cache, value_cache}, expected);
    require(key_cache == keys && value_cache == values, "reference published rows");

    for (unsigned r = 0; r < rows; ++r) {
        const unsigned position = first + r;
        const auto plan = sp::decode_split_plan(position, 0U, sp::kLongContextDecodeShape);
        require(plan.splits > 1U && plan.splits <= sp::kLongContextDecodeShape.max_splits, "split bound");
        require(plan.splits <= sp::decode_split_capacity(published, 0U, sp::kLongContextDecodeShape),
                "split capacity");
        unsigned next = 0U;
        for (unsigned z = 0; z < plan.splits; ++z) {
            const auto tile = sp::decode_tile_span(plan, z);
            require(plan.chunk_begin(z) == next && plan.chunk_end(z) > next, "gap or overlap in spans");
            require(tile.begin % 16U == 0U && tile.end % 16U == 0U && tile.begin <= next &&
                    tile.end >= plan.chunk_end(z), "tile span alignment");
            next = plan.chunk_end(z);
        }
        require(next == position + 1U, "causal end");
        for (unsigned h = 0; h < kQueryHeads; ++h) {
            const unsigned head_row = r * kQueryHeads + h;
            const unsigned kv_head = h / (kQueryHeads / kKvHeads);
            float m = sinks[head_row];
            float l = 1.0F;
            auto out = std::span(actual).subspan(head_row * kDim, kDim);
            for (unsigned z = 0; z < plan.splits; ++z) {
                for (unsigned key = plan.chunk_begin(z); key < plan.chunk_end(z); ++key) {
                    const auto offset = pages.offset(pages.page(key), key, kv_head, kKvHeads, kDim);
                    float score = 0.0F;
                    for (unsigned d = 0; d < kDim; ++d) score += q[head_row * kDim + d] * pk[offset + d];
                    const unsigned distance = position - key;
                    score = score * 0.5F + (distance < kExtent ? bias[head_row * kExtent + distance] : 0.0F);
                    const float max = std::max(m, score);
                    const float before = std::exp(m - max), scale = std::exp(score - max);
                    l = l * before + scale;
                    for (unsigned d = 0; d < kDim; ++d) out[d] = out[d] * before + scale * pv[offset + d];
                    m = max;
                }
            }
            for (float& x : out) x /= l;
        }
    }
    require(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0, "span replay changed reference bits");
    std::printf("LONGKV_HOST_REPLAY context=%u page_keys=%u rows=%u bitwise=PASS\n", context, page_keys, rows);
}

template <class Scalar>
struct Partial {
    sp::LseStats<Scalar> stats;
    Scalar numerator = Scalar{0};

    void add(Scalar score, Scalar value) {
        const Scalar m = std::max(stats.maximum, score);
        const Scalar old_weight = std::exp(stats.maximum - m);
        const Scalar new_weight = std::exp(score - m);
        stats.mass = stats.mass * old_weight + new_weight;
        numerator = numerator * old_weight + new_weight * value;
        stats.maximum = m;
    }
};

template <class Scalar>
Scalar merge(const std::array<Partial<Scalar>, 2>& parts, Scalar sink, Scalar gate) {
    Scalar m = -std::numeric_limits<Scalar>::infinity();
    for (const auto& p : parts) m = p.stats.maximum_with(m);
    // The FP64 host comparison can include the sink in the common max to
    // cover logits too large for an exp(score - maximum) relative to the keys.
    m = std::max(m, sink);
    Scalar mass = Scalar{0};
    Scalar out = Scalar{0};
    for (const auto& p : parts) {
        if (!p.stats.present()) continue;
        const Scalar weight = std::exp(p.stats.maximum - m);
        p.stats.add_mass(weight, mass);
        out += weight * p.numerator;
    }
    mass += std::exp(sink - m);
    return (out / mass) * (Scalar{1} / (Scalar{1} + std::exp(-gate)));
}

void test_far_near(unsigned context, unsigned extent) {
    const unsigned pos = context - 1U;
    const auto tiles = sp::far_near_tiles(pos, pos, extent);
    require(tiles.span(0).end == tiles.span(1).begin && tiles.cut <= context, "far/near coverage");
    require(tiles.cut <= (extent <= context ? context - extent : 0U) &&
            tiles.end == sp::tile_ceil(context), "far/near clipped boundary");
    double worst = 0.0;
    for (const bool uniform : {false, true}) {
        for (const double sink : {-std::numeric_limits<double>::infinity(), -32.0, 0.0, 4.0, 1000.0}) {
            for (const double gate : {-12.0, 0.0, 4.0}) {
                std::array<Partial<double>, 2> parts;
                Partial<double> serial;
                if (std::isfinite(sink)) serial.add(sink, 0.0);
                for (unsigned key = 0; key < context; ++key) {
                    const unsigned d = pos - key;
                    const double rel = d < extent ? sample(d, 17U) : 0.0;
                    const double score = uniform ? 0.0 : 12.0 * sample(key, 68U) + rel;
                    const double value = uniform ? 0.25 : sample(key, 35U);
                    parts[key < tiles.cut ? 0U : 1U].add(score, value);
                    serial.add(score, value);
                }
                const double expected = (serial.numerator / serial.stats.mass) * (1.0 / (1.0 + std::exp(-gate)));
                const double actual = merge(parts, sink, gate);
                const double error = std::abs(expected - actual);
                worst = std::max(worst, error);
                if (uniform && (sink == 0.0 || !std::isfinite(sink))) {
                    require(expected == actual, "equal-mass far/near must equal one pass exactly");
                }
                require(error <= 1.0e-11, "far/near exceeds FP64 error bound");
            }
        }
    }
    std::array<Partial<float>, 2> equal_mass;
    for (unsigned key = 0; key < context; ++key) equal_mass[key < tiles.cut ? 0U : 1U].add(0.0F, 0.25F);
    const float count = static_cast<float>(context);
    require(merge(equal_mass, 0.0F, 0.0F) == (0.25F * count / (count + 1.0F)) * 0.5F,
            "equal FP32 mass with sink and gate");
    std::printf("LONGKV_HOST_LSE context=%u cut=%u max_abs=%.3g sink=PASS gate=PASS\n", context, tiles.cut, worst);
}

void test_page_descriptor() {
    std::array<std::uint32_t, 2> ids{0U, 2U};
    const sp::KvHeadPages pages{ids.data(), 2U, 2U, 64U};
    require(pages.valid(65U, kKvHeads, kDim) && !pages.valid(129U, kKvHeads, kDim), "logical page coverage");
    require(pages.page(64U) == sp::KvHeadPages::invalid_page, "out-of-range physical page");
    if constexpr (sizeof(std::size_t) > sizeof(unsigned)) {
        const auto id = std::uint32_t{1} << 25U;
        const auto offset = pages.offset(id, 0U, 0U, kKvHeads, kDim);
        require(offset > std::numeric_limits<std::uint32_t>::max(), "physical page stride widened too late");
    }
}

void test_million_row_page_run() {
    namespace grouped = strix::attn::kv_grouped_rows;
    constexpr unsigned context = 1U << 20U;
    constexpr unsigned blocks = context / grouped::page_rows;
    constexpr unsigned stride = 1U << 20U;
    constexpr std::uintptr_t base = 0x1000U;
    // The affine prefix spans almost 8 GiB. Probe the computed address only.
    const std::vector<std::uintptr_t> directory(blocks, 0x2000U);
    const grouped::Pages pages{directory.data(), 0U, 0U, {base, stride, blocks}};
    require(pages.row_index(context - 1U) == grouped::page_rows - 1U, "last row within 1M page");
    require(reinterpret_cast<std::uintptr_t>(pages.block(context - 1U)) == 0x1fff01000ULL,
            "1M affine page address must retain upper bits");
    std::puts("LONGKV_HOST_PAGE_RUN context=1048576 address64=PASS");
}

void test_hip_decode_wmma_policy() {
    using strix::attn::HipDecodeWmma;
    using strix::kv::Form;
    using strix::profile::Name;
    static_assert(!HipDecodeWmma::resolve(Name::standard, "gfx1151", true).enabled);
    static_assert(!HipDecodeWmma::resolve(Name::fast, "gfx1151", false).enabled);
    static_assert(!HipDecodeWmma::resolve(Name::fast, "gfx1100", true).enabled);
    static_assert(HipDecodeWmma::resolve(Name::fast, "gfx1151", true).admits(Form::bf16));
    constexpr auto turbo = HipDecodeWmma::resolve(Name::turbo, "gfx1151", true);
    static_assert(turbo.admits(Form::int8_token) && !turbo.admits(Form::int4_g16) && !turbo.admits(Form::nvfp4_g16_paged));
    static_assert(turbo.for_decode(true).enabled && !turbo.for_decode(false).enabled);
    static_assert(!turbo.for_window(1U, 2047U).enabled && turbo.for_window(1U, 2048U).enabled);
    static_assert(turbo.for_window(2U, 128U).enabled);
    static_assert(!turbo.for_decode(true, true).for_window(64U, 2047U).enabled);
    static_assert(ac::hip_decode_wmma_short(2046U, 0U) && !ac::hip_decode_wmma_short(2047U, 0U));
    static_assert(ac::hip_decode_wmma_short(32767U, 2047U) && !ac::hip_decode_wmma_short(32767U, 2048U));
    static_assert(!HipDecodeWmma::resolve(Name::standard, "gfx1151", true).for_window(8U, 4096U).enabled);
    // Window mode: every row takes the row-invariant route (no short-row lane fallback), and decode keeps the mode.
    constexpr auto window = HipDecodeWmma::resolve(Name::fast, "gfx1151", true, false, true);
    static_assert(window.invariant_window && !turbo.invariant_window && window.short_keys() == 1U);
    static_assert(window.for_window(1U, 1U).enabled && window.for_decode(true).invariant_window);
    static_assert(!ac::hip_decode_wmma_short(0U, 0U, window.short_keys()));
    static_assert(std::string_view(window.active_identity()) == HipDecodeWmma::window_identity);
    static_assert(!HipDecodeWmma::resolve(Name::fast, "gfx1151", true, true, true).invariant_window);

    using Tile = ac::HipDecodeWmmaTile<3U>;
    static_assert(Tile::panel_rows == 5U && Tile::tile_rows == 10U);
    static_assert(ac::HipDecodeWmmaTile<3U, HipDecodeWmma::panel_queries>::tile_rows == 5U);
    static_assert(!Tile::uses_two_panels(5U) && Tile::uses_two_panels(6U));
    // Adjacent independent decode rows, an unaligned 8-row verify window,
    // a 12-row window spanning tiles, and an independent padding row.
    constexpr auto continues = [](unsigned row) { return (row >= 3U && row < 10U) || (row >= 11U && row < 22U); };
    constexpr std::array<unsigned, 23U> expected{1U, 1U, 8U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
        10U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 2U, 0U, 1U};
    for (unsigned row = 0U; row < expected.size(); ++row)
        require(Tile::count(row, static_cast<unsigned>(expected.size()), continues) == expected[row],
                "query tile must cover each verify window exactly once with its own KV cache");
    require(Tile::count(2U, 8U, continues) == 6U, "query tile must stop at the current launch boundary");
    require(ac::hip_decode_wmma_chunk(8U, 23U, continues) == 2U, "eager chunk must keep the next verify window intact");
    require(ac::hip_decode_wmma_chunk(8U, 13U, [&](unsigned i) { return continues(10U + i); }) == 8U,
            "a window taller than the eager workspace must make progress");
    const auto position = [](unsigned i) { return 256U + i; };
    const auto verify = ac::hip_decode_wmma_batch(turbo, 10U, 257U, continues, position);
    require(verify.wmma.enabled && verify.wmma.max_window_rows == 8U && verify.filter_short,
            "short singleton routes stay separate from the neighboring verify window");
    require(!ac::hip_decode_wmma_batch(turbo, 2U, 257U, continues, position).wmma.enabled,
            "short independent lanes use the incumbent");
    // Four 16-row scratch slices, first grouped by context and then interleaved.
    constexpr auto separate = [](unsigned) { return false; };
    for (const bool interleaved : {false, true}) {
        for (unsigned first = 0U; first < 64U; first += 16U) {
            const auto context = [&](unsigned i) {
                const auto row = first + i;
                return (interleaved ? row % 2U == 0U : row < 32U) ? 2046U : 2047U;
            };
            const auto batch = ac::hip_decode_wmma_batch(turbo, 16U, 0U, separate, context);
            require(batch.wmma.enabled == (interleaved || first >= 32U) && batch.filter_short == interleaved &&
                    batch.wmma.max_window_rows <= 1U, "scratch slices cannot promote short singleton windows");
        }
    }
    std::puts("HIP_DECODE_WMMA_POLICY PASS");
}

void test_wmma_row_schedule_bytes() {
    using strix::attn::HipDecodeWmma;
    using strix::profile::Name;
    constexpr auto wmma = HipDecodeWmma::resolve(Name::fast, "gfx1151", true, true).for_decode(true);
    // Row mode admits one decode row from row_min_decode_keys visible keys; the legacy window mode keeps 2048.
    static_assert(wmma.short_keys() == HipDecodeWmma::row_min_decode_keys);
    static_assert(HipDecodeWmma::resolve(Name::fast, "gfx1151", true).short_keys() == HipDecodeWmma::min_decode_keys);
    static_assert(!wmma.for_window(1U, 511U).enabled && wmma.for_window(1U, 512U).enabled);
    static_assert(ac::hip_decode_wmma_short(510U, 0U, 512U) && !ac::hip_decode_wmma_short(511U, 0U, 512U));
    for (const unsigned position : {510U, 511U, 512U, 1023U, 2046U, 2047U, 2048U, 8191U}) {
        const auto schedule = [&](unsigned rows, unsigned at) {
            const auto route = ac::hip_decode_wmma_batch(wmma, rows, 0U,
                [](unsigned) { return true; }, [&](unsigned row) { return position - at + row; });
            const bool uses_wmma = route.wmma.enabled &&
                (!route.filter_short || !ac::hip_decode_wmma_short(position, 0U, route.wmma.short_keys()));
            const unsigned key_waves = !uses_wmma ? 0U :
                ac::HipDecodeWmmaTile<3U>::uses_two_panels(route.wmma.max_window_rows) ? 2U : 4U;
            return std::array<unsigned, 2>{uses_wmma, key_waves};
        };
        const auto solo = schedule(1U, 0U);
        for (const unsigned rows : {2U, 5U, 6U, 8U, 10U, 11U}) {
            for (unsigned at = 0U; at < rows; ++at) {
                const auto verify = schedule(rows, at);
                require(std::memcmp(solo.data(), verify.data(), sizeof(solo)) == 0,
                        "WMMA row schedule bytes depend on verify window size or position");
            }
        }
    }
}

void test_fp32_reassociation() {
    std::array<Partial<float>, 2> parts;
    Partial<float> serial;
    serial.add(0.0F, 0.0F);
    for (unsigned key = 0; key < 18U; ++key) {
        const float value = key == 0U ? 0x1p25F : key == 16U ? -0x1p25F :
                            key == 1U || key == 17U ? 1.0F : 0.0F;
        parts[key < 16U ? 0U : 1U].add(0.0F, value);
        serial.add(0.0F, value);
    }
    const float one_pass = (serial.numerator / serial.stats.mass) * 0.5F;
    require(one_pass != merge(parts, 0.0F, 0.0F), "FP32 independent partials do not guarantee bitwise serial output");
    std::puts("LONGKV_HOST_FP32_REASSOCIATION different_bits=PASS");
}

}  // namespace

int main() {
    try {
        for (const unsigned context : {8192U, 32768U, 131072U}) {
            test_span_replay(context, 16U);
            test_span_replay(context, 64U);
            test_far_near(context, 1024U);
        }
        test_span_replay(1U << 20U, 16U);
        test_span_replay(1U << 20U, 64U);
        test_far_near(17U, 1024U);
        test_page_descriptor();
        test_million_row_page_run();
        test_fp32_reassociation();
        test_hip_decode_wmma_policy();
        test_wmma_row_schedule_bytes();
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "LONGKV_HOST_FAIL %s\n", failure.what());
        return 1;
    }
}
