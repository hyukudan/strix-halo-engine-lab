// F9 gated delta output prologue (src/ops/recur/gated_delta_out_prologue.hpp): host oracle of the 4-lane gated RMS norm.
// 1. sum128_lane4 (in-lane strides 64 and 32, exchange strides 2 and 1 with the lower lane first, in-lane 4..1) is the
//    128-leaf halving tree of the serial norm (window::sum128) bit for bit, and so is the scan epilogue's lane layout
//    (window::key_sum: lane l holds channels l, l + 32, l + 64, l + 96). All four lanes of a group hold the root.
// 2. y = O * rsqrt(sum / 128 + eps) * g * sigmoid(z) from the 4-lane form equals the serial norm's y bit for bit, for
//    FP32 rows and for the FP16 operand rows (one RNE narrowing of the same float).
// 3. A reduction in another order differs on the same inputs (the comparison can fail).
// 4. The channel map is a bijection with 32 contiguous channels per stage and lane group; the raster of a span
//    visits every (row, head) once, a whole 64-row strip at a time.
// 5. Span plan: spans are whole scan chunks, cover every row of the call once, and their raw-O scratch never exceeds
//    the declared bytes; no declaration, or one smaller than a chunk of rows, is refused (no size is assumed). The
//    byte accounting is the plan's own arithmetic. A host model of the route (each span stored into the one scratch,
//    then normed from it into FP16 operand rows below the CORE16 boundary and FP32 rows above it) gives the rows of
//    the norm applied to the whole call, bit for bit, wherever the span and CORE16 boundaries fall.
// Build: -ffp-contract=off -fno-fast-math (the device hides its adds from contraction; the products have no add to fuse).
#include "attn_core/recurrent_state.hpp"
#include "ops/recur/gated_delta_chunk_plan.hpp"
#include "ops/recur/gated_delta_out_prologue.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace prologue = strix::ops::recur::out_prologue;
namespace rstate = strix::attn_core::rstate;

constexpr std::uint32_t kD = prologue::kHeadDim;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
bool same(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// Host exchange policy: the four lanes of one (row, head) group at once.
struct GroupOps {
    using V = std::array<float, prologue::kLanes>;
    V add(const V& lower, const V& upper) const {
        V out{};
        for (std::uint32_t p = 0; p < prologue::kLanes; ++p) out[p] = lower[p] + upper[p];
        return out;
    }
    template <unsigned D> V pair(const V& value) const {
        V out{};
        for (std::uint32_t p = 0; p < prologue::kLanes; ++p)
            out[p] = (p & D) != 0U ? value[p ^ D] + value[p] : value[p] + value[p ^ D];
        return out;
    }
};

// The serial norm's tree (window::sum128): t[l] = t[l] + t[l + h], h = 64 .. 1.
float halving_tree(const float* leaf) {
    float t[kD];
    for (std::uint32_t l = 0; l < kD; ++l) t[l] = leaf[l];
    for (std::uint32_t h = kD / 2U; h > 0U; h >>= 1U)
        for (std::uint32_t l = 0; l < h; ++l) t[l] = t[l] + t[l + h];
    return t[0];
}
// The scan epilogue's layout (window::key_sum): lane l holds channels l + 32 p; (p0 + p2) + (p1 + p3), then 16 .. 1.
float key_sum_layout(const float* leaf) {
    float lane[32];
    for (std::uint32_t l = 0; l < 32U; ++l) lane[l] = (leaf[l] + leaf[l + 64U]) + (leaf[l + 32U] + leaf[l + 96U]);
    for (std::uint32_t h = 16U; h > 0U; h >>= 1U)
        for (std::uint32_t l = 0; l < h; ++l) lane[l] = lane[l] + lane[l + h];
    return lane[0];
}
float lane4_sum(const float* leaf, bool& lanes_agree) {
    GroupOps::V square[prologue::kStages][prologue::kStageValues];
    for (std::uint32_t s = 0; s < prologue::kStages; ++s)
        for (std::uint32_t i = 0; i < prologue::kStageValues; ++i)
            for (std::uint32_t p = 0; p < prologue::kLanes; ++p) square[s][i][p] = leaf[prologue::channel(s, p, i)];
    const auto root = prologue::sum128_lane4(GroupOps{}, square);
    lanes_agree = same(root[0], root[1]) && same(root[0], root[2]) && same(root[0], root[3]);
    return root[0];
}
float inverse_rms(float sum, float epsilon) { return 1.0F / std::sqrt(sum / static_cast<float>(kD) + epsilon); }
float gated(float value, float inv, float weight, float z) {
    const float gate_value = 1.0F / (1.0F + std::exp(-z));
    return value * inv * weight * gate_value;
}

void check_norm() {
    std::mt19937 rng(0x5eed1234U);
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    const float scales[] = {1.0e-20F, 1.0e-6F, 1.0e-2F, 1.0F, 37.5F, 4.0e3F, 6.0e18F};
    bool tree = true, layout = true, lanes = true, rows32 = true, rows16 = true, other_differs = false;
    for (unsigned trial = 0; trial < 4096U; ++trial) {
        float o[kD], square[kD], z[kD], weight[kD];
        const float scale = scales[trial % std::size(scales)];
        for (std::uint32_t c = 0; c < kD; ++c) {
            // Mixed magnitudes inside a head make the reduction order observable.
            o[c] = unit(rng) * scale * (c % 7U == 0U ? 1024.0F : 1.0F);
            if (trial % 11U == 0U && c % 5U == 0U) o[c] = 0.0F;
            square[c] = o[c] * o[c];
            z[c] = rstate::f32_from_bf16(rstate::bf16_from_f32(unit(rng) * 9.0F));
            weight[c] = 1.0F + unit(rng) * 0.5F;
        }
        const float serial = halving_tree(square);
        bool agree = false;
        const float four = lane4_sum(square, agree);
        tree = tree && same(serial, four);
        lanes = lanes && agree;
        layout = layout && same(serial, key_sum_layout(square));
        float sequential = 0.0F;
        for (std::uint32_t c = 0; c < kD; ++c) sequential += square[c];
        other_differs = other_differs || !same(sequential, serial);
        const float epsilon = 1.0e-6F;
        const float inv_serial = inverse_rms(serial, epsilon), inv_four = inverse_rms(four, epsilon);
        for (std::uint32_t c = 0; c < kD; ++c) {
            const float a = gated(o[c], inv_serial, weight[c], z[c]), b = gated(o[c], inv_four, weight[c], z[c]);
            rows32 = rows32 && same(a, b);
            rows16 = rows16 && rstate::f16_from_f32(a) == rstate::f16_from_f32(b);
        }
    }
    check(tree, "4-lane sum of squares is the 128-leaf halving tree bit for bit");
    check(lanes, "all four lanes of a group hold the root");
    check(layout, "the scan epilogue's lane layout is the same tree");
    check(rows32, "4-lane gated norm rows equal the serial norm (FP32)");
    check(rows16, "4-lane gated norm rows equal the serial norm (FP16 operand)");
    check(other_differs, "a sequential sum differs on the same inputs (the oracle can fail)");
}

void check_layout() {
    std::array<unsigned, kD> seen{};
    bool contiguous = true;
    for (std::uint32_t s = 0; s < prologue::kStages; ++s) {
        std::uint32_t low = kD, high = 0U;
        for (std::uint32_t p = 0; p < prologue::kLanes; ++p)
            for (std::uint32_t i = 0; i < prologue::kStageValues; ++i) {
                const auto c = prologue::channel(s, p, i);
                if (c >= kD) { contiguous = false; continue; }
                ++seen[c];
                low = c < low ? c : low;
                high = c > high ? c : high;
            }
        contiguous = contiguous && low == 32U * s && high == 32U * s + 31U;
    }
    bool once = true;
    for (const auto n : seen) once = once && n == 1U;
    check(once, "every channel of a head belongs to exactly one (stage, lane, value)");
    check(contiguous, "a stage's four lanes cover 32 contiguous channels");

    bool raster = true;
    for (const std::uint32_t rows : {1U, 63U, 64U, 65U, 128U, 3456U, 11664U})
        for (const std::uint32_t heads : {1U, 16U, 32U}) {
            const auto blocks = prologue::blocks(rows, heads);
            std::vector<unsigned> cover(static_cast<std::size_t>(rows) * heads);
            std::uint32_t previous_strip = 0U;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const auto where = prologue::block(b, heads);
                raster = raster && where.first_row % prologue::kStripRows == 0U && where.head < heads &&
                    where.first_row >= previous_strip;
                previous_strip = where.first_row;
                for (std::uint32_t r = 0; r < prologue::kStripRows; ++r)
                    if (where.first_row + r < rows) ++cover[static_cast<std::size_t>(where.first_row + r) * heads + where.head];
            }
            for (const auto n : cover) raster = raster && n == 1U;
            raster = raster && blocks == prologue::strips(rows) * heads;
        }
    check(raster, "the span raster covers every (row, head) once, strip by strip");
}

void check_span_plan() {
    using prologue::span_plan;
    bool whole = true, fits = true, covers = true, refused = true;
    for (const std::uint32_t chunk : {32U, 64U})
        for (const std::uint32_t width : {2048U, 4096U, 6144U})
            for (const std::uint32_t count : {1U, 31U, 64U, 100U, 2048U, 8192U, 11700U})
                for (const std::uint64_t budget : {0ULL, 1ULL << 16U, 1ULL << 20U, 3ULL << 20U, 8ULL << 20U, 1ULL << 40U}) {
                    const auto plan = span_plan(budget, count, width, chunk);
                    const std::uint64_t chunk_bytes = prologue::raw_row_bytes(width) * chunk;
                    if (budget < chunk_bytes) { refused = refused && !plan.admitted() && plan.spans == 0U; continue; }
                    whole = whole && plan.admitted() && plan.span_rows % chunk == 0U;
                    fits = fits && plan.span_rows * prologue::raw_row_bytes(width) <= budget;
                    std::uint64_t rows = 0;
                    for (std::uint32_t i = 0; i < plan.spans; ++i) {
                        const auto n = prologue::span_count(plan, i, count);
                        covers = covers && n != 0U && prologue::span_first(plan, i) == rows && (i + 1U == plan.spans || n == plan.span_rows);
                        rows += n;
                    }
                    covers = covers && rows == count && prologue::span_count(plan, plan.spans, count) == 0U;
                    const auto bytes = prologue::span_bytes(plan, count, width, 1000U);
                    fits = fits && bytes.scratch == plan.span_rows * prologue::raw_row_bytes(width) &&
                        bytes.raw_store_load == 2U * std::uint64_t{count} * width * 4U &&
                        bytes.state_reload == 2000U * (std::uint64_t{plan.spans} - 1U);
                }
    check(refused, "no declared scratch, or less than one chunk of rows, refuses the route");
    check(whole, "a span is whole scan chunks");
    check(fits, "the raw-O scratch never exceeds the declared bytes; the byte accounting is the plan's arithmetic");
    check(covers, "the spans cover every row of the call once, in order");
    const auto plan = span_plan(8ULL << 20U, 2048U, 4096U, 64U);
    check(plan.span_rows == 512U && plan.spans == 4U, "2048 x 4096 FP32 rows in an 8 MiB scratch: 4 spans of 512 rows");
    check(span_plan(1ULL << 40U, 100U, 4096U, 64U).span_rows == 128U && span_plan(1ULL << 40U, 100U, 4096U, 64U).spans == 1U,
        "a scratch larger than the call holds its padded chunks in one span");
    check(!span_plan(8ULL << 20U, 0U, 4096U, 64U).admitted() && !span_plan(8ULL << 20U, 64U, 0U, 64U).admitted() &&
        !span_plan(8ULL << 20U, 64U, 4096U, 0U).admitted(), "an empty call or geometry has no plan");
}

// Replay the scan's lane stores against a contiguous row copy. Include nonzero
// span origins, a wide pitch, every partial panel, signed zero and NaN payloads.
template <unsigned C> void check_raw_span() {
    using Tile = strix::ops::recur::gdn_chunk::Geometry<C>;
    constexpr unsigned width = 2U * kD, pitch = width + 12U, start = 7U;
    constexpr std::uint64_t wide = (1ULL << 33U) + pitch;
    static_assert(Tile::span_offset((start + 2U) * C, start, wide) == 2U * C * wide);
    // Compare the wave-relative Q/K load, LDS row and transposed K indices
    // with the flat 4-half pack walk, including the last padded row.
    if constexpr (C == 64U) {
        constexpr unsigned stride = C + 8U;
        for (unsigned pack = 0; pack < C * kD / 4U; ++pack) {
            const unsigned tid = pack % 256U;
            const unsigned r = tid / 32U + 8U * (pack / 256U), i = (tid % 32U) * 4U;
            check(r * kD + i == 4U * pack && r == pack / 32U, "wave-relative Q/K pack and row");
            for (unsigned q = 0; q < 4U; ++q)
                check((i + q) * stride + r == ((pack * 4U + q) % kD) * stride + pack / 32U,
                      "wave-relative K transpose");
        }
    }
    std::vector<std::uint32_t> source(2U * C * width);
    std::mt19937 rng(C);
    for (auto& bits : source) bits = static_cast<std::uint32_t>(rng());
    source[0] = 0x80000000U;
    source[1] = 0x7fc01234U;
    for (unsigned tail = 1U; tail <= C; ++tail) {
        std::vector<std::uint32_t> expected(2U * C * pitch, 0xdeadbeefU), actual = expected;
        for (unsigned row = 0; row < C + tail; ++row)
            std::copy_n(source.data() + row * width, width, expected.data() + row * pitch);
        for (unsigned chunk = start; chunk < start + 2U; ++chunk) {
            const auto base = Tile::span_offset(chunk * C, start, pitch);
            for (unsigned tid = 0; tid < 256U; ++tid)
                for (unsigned panel = 0; panel < Tile::panels; ++panel)
                    for (unsigned e = 0; e < 8U; ++e) {
                        const unsigned row = Tile::output_row(panel, e, (tid % 32U) / 16U);
                        const unsigned ref = (chunk - start) * C + panel * 16U + 2U * e + ((tid >> 4U) & 1U);
                        if (row >= (chunk == start ? C : tail)) continue;
                        for (unsigned h = 0; h < 2U; ++h) {
                            const unsigned col = h * kD + 16U * (tid / 32U) + tid % 16U;
                            actual.at(base + row * pitch + col) = source.at(ref * width + col);
                        }
                    }
        }
        check(actual == expected, "FP32 span stores preserve every output bit, row padding and tail guard");
    }
}

// Host model of the route's addressing: every span is stored into the one scratch (overwriting the previous span) and
// normed from it; rows below the CORE16 boundary become FP16 operand rows, the others FP32 rows.
void check_span_route() {
    constexpr std::uint32_t heads = 2U, width = heads * kD, chunk = 32U;
    std::mt19937 rng(0x0badf00dU);
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    bool rows32 = true, rows16 = true, untouched = true;
    for (const std::uint32_t count : {32U, 100U, 257U})
        for (const std::uint32_t span_chunks : {1U, 3U, 16U})
            for (const std::uint32_t rows16_boundary : {0U, 40U, 96U, count}) {
                std::vector<float> o(static_cast<std::size_t>(count) * width), z(o.size()), weight(kD);
                for (auto& x : o) x = unit(rng) * 3.0F;
                for (auto& x : z) x = rstate::f32_from_bf16(rstate::bf16_from_f32(unit(rng) * 9.0F));
                for (auto& x : weight) x = 1.0F + unit(rng) * 0.5F;
                const float epsilon = 1.0e-6F;
                const auto y = [&](const float* row_o, const float* row_z, std::uint32_t c) {
                    const std::uint32_t head = c / kD;
                    float square[kD];
                    for (std::uint32_t i = 0; i < kD; ++i) square[i] = row_o[head * kD + i] * row_o[head * kD + i];
                    return gated(row_o[c], inverse_rms(halving_tree(square), epsilon), weight[c % kD], row_z[c]);
                };
                const auto plan = prologue::span_plan(std::uint64_t{span_chunks} * chunk * prologue::raw_row_bytes(width), count, width, chunk);
                std::vector<float> scratch(static_cast<std::size_t>(plan.span_rows) * width, 7.0F);
                std::vector<float> core32(o.size(), -1.0F);
                std::vector<std::uint16_t> core16(o.size(), 0xffffU);
                for (std::uint32_t i = 0; i < plan.spans; ++i) {
                    const std::uint32_t first = prologue::span_first(plan, i), span = prologue::span_count(plan, i, count);
                    // The scan of the span: call row r at scratch row r - first.
                    for (std::uint32_t r = 0; r < span; ++r)
                        std::copy_n(o.data() + static_cast<std::size_t>(first + r) * width, width, scratch.data() + static_cast<std::size_t>(r) * width);
                    // The norm of the span: the launcher's split at the CORE16 boundary.
                    const std::uint32_t half = first < rows16_boundary ? std::min(span, rows16_boundary - first) : 0U;
                    for (std::uint32_t r = 0; r < span; ++r)
                        for (std::uint32_t c = 0; c < width; ++c) {
                            const float value = y(scratch.data() + static_cast<std::size_t>(r) * width,
                                z.data() + static_cast<std::size_t>(first + r) * width, c);
                            const std::size_t at = static_cast<std::size_t>(first + r) * width + c;
                            if (r < half) core16[at] = rstate::f16_from_f32(value);
                            else core32[at] = value;
                        }
                }
                for (std::uint32_t r = 0; r < count; ++r)
                    for (std::uint32_t c = 0; c < width; ++c) {
                        const std::size_t at = static_cast<std::size_t>(r) * width + c;
                        const float whole = y(o.data() + static_cast<std::size_t>(r) * width, z.data() + static_cast<std::size_t>(r) * width, c);
                        if (r < rows16_boundary) {
                            rows16 = rows16 && core16[at] == rstate::f16_from_f32(whole);
                            untouched = untouched && same(core32[at], -1.0F);
                        } else {
                            rows32 = rows32 && same(core32[at], whole);
                            untouched = untouched && core16[at] == 0xffffU;
                        }
                    }
            }
    check(rows16, "span route: FP16 operand rows equal the whole-call norm");
    check(rows32, "span route: FP32 operand rows equal the whole-call norm");
    check(untouched, "span route: every row is written in exactly one operand form");
}

}  // namespace

int main() {
    check_norm();
    check_layout();
    check_span_plan();
    check_raw_span<32U>();
    check_raw_span<64U>();
    check_span_route();
    if (failures) return 1;
    std::printf("recur_gdn_out_prologue_tests: ok\n");
    return 0;
}
