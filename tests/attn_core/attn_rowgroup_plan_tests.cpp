#include "attn_core/rowgroup_plan.hpp"

#include "strix/attn_rowgroup_union.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace rg = strix::cuda::core::rowgroup;

namespace {
struct QwenShape {
    static constexpr unsigned D = 256, Heads = 12, Rows = 4, Cap = 2051;
    static constexpr float kScaleLog2 = 0.0625F * 1.44269504088896341F;
    std::uint32_t rows;
};
struct Narrow : QwenShape { static constexpr unsigned D = 64, Heads = 1, Rows = 1, Cap = 3; };
struct Wide : QwenShape { static constexpr unsigned D = 512, Heads = 16, Rows = 8, Cap = 512; };
struct BadDim : QwenShape { static constexpr unsigned D = 96; };
struct EmptyDim : QwenShape { static constexpr unsigned D = 0; };
struct EmptyHeads : QwenShape { static constexpr unsigned Heads = 0; };
struct TooManyHeads : QwenShape { static constexpr unsigned Heads = 17; };
struct TooManyRows : QwenShape { static constexpr unsigned Rows = 9; };
struct EmptyCap : QwenShape { static constexpr unsigned Cap = 0; };
struct TooManyKeys : QwenShape { static constexpr unsigned Cap = 65536; };
struct WrongRowType : QwenShape { float rows; };
struct Nontrivial : QwenShape { ~Nontrivial() {} };
struct BadScale : QwenShape { static constexpr float kScaleLog2 = std::numeric_limits<float>::infinity(); };

static_assert(rg::LaunchPolicy<QwenShape> && rg::LaunchPolicy<Narrow> && rg::LaunchPolicy<Wide>);
static_assert(!rg::LaunchPolicy<BadDim> && !rg::LaunchPolicy<EmptyDim>);
static_assert(!rg::LaunchPolicy<EmptyHeads> && !rg::LaunchPolicy<TooManyHeads> && !rg::LaunchPolicy<TooManyRows>);
static_assert(!rg::LaunchPolicy<EmptyCap> && !rg::LaunchPolicy<TooManyKeys> && !rg::LaunchPolicy<WrongRowType>);
static_assert(!rg::LaunchPolicy<Nontrivial> && !rg::LaunchPolicy<BadScale> && !rg::LaunchPolicy<int>);
constexpr rg::GridLimits large_grid{0x7fffffffU, 65535U};
constexpr auto empty = rg::make_launch_plan<QwenShape>(0, 0, {0, 0});
constexpr auto full = rg::make_launch_plan<QwenShape>(4, 2, large_grid);
constexpr auto partial = rg::make_launch_plan<QwenShape>(7, 2, large_grid);
constexpr auto odd = rg::make_launch_plan<Narrow>(3, 1, large_grid);
static_assert(empty && empty->tiles == 0 && empty->kv_heads == 0);
static_assert(full && full->tiles == 1 && full->kv_heads == 2);
static_assert(partial && partial->tiles == 2 && partial->kv_heads == 2);
static_assert(odd && odd->tiles == 3 && odd->kv_heads == 1);
static_assert(rg::make_launch_plan<Wide>(17, 3, large_grid)->tiles == 3);
static_assert(rg::make_launch_plan<Narrow>(65535, 0x7fffffffU, large_grid).has_value());
static_assert(!rg::make_launch_plan<Narrow>(65536, 1, large_grid));
static_assert(!rg::make_launch_plan<QwenShape>(7, 0, large_grid));
static_assert(!rg::make_launch_plan<QwenShape>(0xffffffffU, 1, large_grid));
static_assert(!rg::make_launch_plan<Narrow>(1, 0x80000000U, large_grid));

constexpr rg::GridLimits small_grid{3, 2};
static_assert(rg::make_launch_plan<QwenShape>(8, 3, small_grid).has_value());
static_assert(!rg::make_launch_plan<QwenShape>(9, 3, small_grid));
static_assert(!rg::make_launch_plan<QwenShape>(8, 4, small_grid));

// One query pair per two warps. Check ownership before testing the numerical walk.
struct Gqa8 : QwenShape { static constexpr unsigned Heads = 8U; };
using Pair = rg::RowPair<Gqa8>;
static_assert(Pair::supported && !rg::RowPair<QwenShape>::supported && !rg::RowPair<Narrow>::supported);
static_assert(Pair::query_bytes == 16896U && rg::Shape<Gqa8>::FlashSmem == 33792U);
static_assert(rg::workspace_bytes<Gqa8>(2U) == rg::workspace_bytes<QwenShape>(2U));

bool ownership(unsigned rows) {
    constexpr unsigned D = Gqa8::D;
    std::array<unsigned, 4U * 8U * D> reads{}, writes{};
    for (unsigned warp = 0; warp < 4U; ++warp)
        for (unsigned lane = 0; lane < 32U; ++lane) {
            for (unsigned i = Pair::query_start(warp, lane); i < 16U * D; i += 64U) {
                const unsigned row = Pair::first(warp) + i / (8U * D);
                if (row < rows) ++reads.at(Pair::first(warp) * 8U * D + i);
            }
            for (unsigned half = 0; half < 2U; ++half) {
                const unsigned row = Pair::first(warp) + half;
                if (row >= rows) continue;
                for (unsigned i = 0; i < Pair::width / 8U; ++i) {
                    const unsigned col = Pair::column(warp) + 8U * i + 2U * (lane % 4U);
                    const unsigned offset = (row * 8U + lane / 4U) * D + col;
                    ++writes.at(offset);
                    ++writes.at(offset + 1U);
                }
            }
        }
    for (unsigned i = 0; i < reads.size(); ++i)
        if (reads[i] != (i < rows * 8U * D ? 1U : 0U) || reads[i] != writes[i]) return false;
    return true;
}

template <unsigned Width> struct State {
    float maximum = -std::numeric_limits<float>::infinity();
    float sums[4]{};
    float out[Width];
    State() { std::fill_n(out, Width, -0.0F); }  // an inactive first chunk must preserve the sign
};

// Supply the same scores and BF16 probabilities to both schedules. This checks
// the chunk transitions and V column pitch independently of the MMA instruction.
template <unsigned Width>
void step(State<Width>& state, unsigned row, unsigned head, unsigned col, unsigned base, unsigned mask) {
    if (!mask) return;
    float scores[16], probs[16], tile_sums[4]{};
    float next = state.maximum;
    for (unsigned k = 0; k < 16U; ++k) {
        const unsigned token = (base + k) % 23U;  // repeated entries must keep their multiplicity
        scores[k] = (mask >> k) & 1U ? static_cast<float>((token * 7U + row * 5U + head) % 37U) * 0.125F
                                    : -std::numeric_limits<float>::infinity();
        next = std::max(next, scores[k]);
    }
    const float alpha = std::exp2(state.maximum - next);
    state.maximum = next;
    for (unsigned k = 0; k < 16U; ++k) {
        const float p = std::exp2(scores[k] - next);
        tile_sums[(k / 2U) % 4U] += p;
        const auto bits = std::bit_cast<std::uint32_t>(p);
        probs[k] = std::bit_cast<float>((bits + 0x7fffU + ((bits >> 16U) & 1U)) & 0xffff0000U);
    }
    for (unsigned t = 0; t < 4U; ++t) state.sums[t] = state.sums[t] * alpha + tile_sums[t];
    for (unsigned d = 0; d < Width; ++d) {
        state.out[d] *= alpha;
        for (unsigned k = 0; k < 16U; ++k) {
            const unsigned token = (base + k) % 23U;
            const float v = static_cast<float>((token * 13U + col + d) % 257U) - 128.0F;
            state.out[d] += probs[k] * v;
        }
    }
}

bool walk(unsigned rows, const std::vector<std::uint8_t>& masks) {
    State<Gqa8::D> single[4][8];
    State<Pair::width> paired[4][16];
    for (unsigned base = 0; base < masks.size(); base += 16U) {
        unsigned expected[4]{};
        for (unsigned r = 0; r < rows; ++r) {
            for (unsigned k = 0; k < 16U && base + k < masks.size(); ++k)
                if (masks[base + k] & (1U << r)) expected[r] |= 1U << k;
            for (unsigned h = 0; h < 8U; ++h) step(single[r][h], r, h, 0U, base, expected[r]);
        }
        for (unsigned warp = 0; warp < 4U; ++warp) {
            unsigned ballot = 0;
            for (unsigned lane = 0; lane < 32U; ++lane) {
                const unsigned e = base + lane % 16U;
                if (e < masks.size() && Pair::selected(masks[e], warp, lane)) ballot |= 1U << lane;
            }
            const strix::attn::rowgroup::ChunkKeys<true> chunk{ballot};
            for (unsigned half = 0; half < 2U; ++half) {
                const unsigned r = Pair::first(warp) + half, col = Pair::column(warp);
                if (chunk.active(half) != (expected[r] != 0U)) return false;
                unsigned keys = 0;
                for (unsigned k = 0; k < 16U; ++k)
                    if (chunk.includes(half, k)) keys |= 1U << k;
                if (keys != expected[r]) return false;
                for (unsigned h = 0; h < 8U; ++h) {
                    auto& actual = paired[warp][8U * half + h];
                    if (chunk.active(half)) step(actual, r, h, col, base, keys);
                    const auto& ref = single[r][h];
                    if (std::memcmp(&actual.maximum, &ref.maximum, sizeof(float)) ||
                        std::memcmp(actual.sums, ref.sums, sizeof(actual.sums)) ||
                        std::memcmp(actual.out, ref.out + col, sizeof(actual.out))) return false;
                }
            }
        }
    }
    return true;
}

bool paired_walks() {
    for (unsigned rows = 1U; rows <= 4U; ++rows) {
        if (!ownership(rows)) return false;
        const auto all = static_cast<std::uint8_t>((1U << rows) - 1U);
        for (unsigned count : {1U, 15U, 16U, 17U, 63U, 129U}) {
            std::vector<std::uint8_t> masks(count, all);
            if (!walk(rows, masks)) return false;
            for (unsigned i = 0; i < count; ++i) masks[i] = static_cast<std::uint8_t>(1U << ((i / 16U) % rows));
            if (!walk(rows, masks)) return false;
            for (unsigned i = 0; i < count; ++i) masks[i] = static_cast<std::uint8_t>(1U + (i * 13U + count) % all);
            if (!walk(rows, masks)) return false;
        }
    }
    strix::attn::rowgroup::PairOverlap work;
    const std::vector<std::uint8_t> dense(16U, 15U), sparse(16U, 5U);
    work.observe(dense.data(), 16U);
    if (!work.fewer_mma() || work.both != 2U) return false;
    work.observe(sparse.data(), 16U);
    if (work.fewer_mma() || work.one != 2U) return false;  // equal work stays single
    std::vector<std::uint8_t> disjoint(rg::Shape<Gqa8>::UnionCap);
    for (unsigned i = 0; i < disjoint.size(); ++i) disjoint[i] = static_cast<std::uint8_t>(1U << (i / Gqa8::Cap));
    return walk(4U, disjoint);
}
}  // namespace

int main() {
    if (!paired_walks()) {
        std::fputs("QSA paired row state or ownership mismatch\n", stderr);
        return 1;
    }
    std::puts("QSA launch plan PASS");
    return 0;
}
