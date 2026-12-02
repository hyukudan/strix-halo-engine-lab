#include "core/dense_row_plan.hpp"
#include "core/bf16_rows_plan.hpp"
#include "core/residual_mix.hpp"
#include "core/resident_row_plan.hpp"
#include "core/round_store.hpp"
#include "core/tall_k_plan.hpp"
#include "core/weight_certificate.hpp"
#include "cuda/core/dense/bf16_row_abi.hpp"
#include "cuda/core/dense/row_plan.hpp"
#include "strix/serve/resident_dense_policy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory_resource>
#include <new>
#include <stdexcept>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace {

enum class Status { ok, failed };

bool check_row_chunks() {
    std::vector<std::pair<unsigned, unsigned>> chunks;
    const auto record = [&](unsigned first, unsigned count) {
        chunks.emplace_back(first, count);
        return Status::ok;
    };
    using strix::core::for_each_dense_chunk;
    if (for_each_dense_chunk<32U>(0U, Status::ok, record) != Status::ok || !chunks.empty()) return false;
    if (for_each_dense_chunk<32U>(32U, Status::ok, record) != Status::ok ||
        chunks != decltype(chunks){{0U, 32U}}) return false;
    chunks.clear();
    if (for_each_dense_chunk<32U>(65U, Status::ok, record) != Status::ok ||
        chunks != decltype(chunks){{0U, 32U}, {32U, 32U}, {64U, 1U}}) return false;
    chunks.clear();
    constexpr auto max_rows = std::numeric_limits<unsigned>::max();
    return for_each_dense_chunk<max_rows - 1U>(max_rows, Status::ok, record) == Status::ok &&
           chunks == decltype(chunks){{0U, max_rows - 1U}, {max_rows - 1U, 1U}};
}

constexpr bool check_hip_verify_row_batches() {
    using strix::core::dense_linear::plan_bf16_verify_grid;
    using strix::core::sp4_m32_rows;
    constexpr unsigned narrow[] = {768U};
    constexpr unsigned wide[] = {1536U};
    constexpr unsigned empty[] = {0U};
    constexpr auto legacy_grid = plan_bf16_verify_grid(narrow, 1U, 5U, 40U, false);
    constexpr auto fine_grid = plan_bf16_verify_grid(narrow, 1U, 5U, 40U, true);
    return legacy_grid.rows_per_block == 1U && legacy_grid.row_blocks == 5U &&
        fine_grid.rows_per_block == 4U && fine_grid.row_blocks == 2U && fine_grid.reaches_wave_target() &&
        plan_bf16_verify_grid(wide, 1U, 2U, 40U, false).rows_per_block == 8U &&
        plan_bf16_verify_grid(wide, 1U, 2U, 40U, true).rows_per_block == 2U &&
        plan_bf16_verify_grid(narrow, 1U, 32U, 40U, true).rows_per_block == 8U &&
        plan_bf16_verify_grid(narrow, 1U, 64U, 40U, true).rows_per_block == 16U &&
        plan_bf16_verify_grid(empty, 1U, 8U, 40U, true).blocks == 0U &&
        plan_bf16_verify_grid(wide, 1U, 0U, 40U, true).blocks == 0U &&
        !sp4_m32_rows(16U, 80U, 40U) && !sp4_m32_rows(17U, 20U, 40U) &&
        sp4_m32_rows(17U, 40U, 40U) && sp4_m32_rows(32U, 40U, 40U) &&
        sp4_m32_rows(33U, 20U, 40U) && sp4_m32_rows(64U, 20U, 40U) &&
        !sp4_m32_rows(64U, 19U, 40U) && !sp4_m32_rows(65U, 80U, 40U) &&
        !sp4_m32_rows(33U, 80U, 0U) && !sp4_m32_rows(32U, 0U, 40U);
}
static_assert(check_hip_verify_row_batches());

constexpr bool check_sp4_cohort_passes() {
    using namespace strix::serve;
    using Kind = ResidentAppendKind;
    using Format = ResidentCompactWeights;
    constexpr auto pass = [](bool compact, Format route, Kind kind, unsigned rows, unsigned width) {
        return resident_compact_weight_pass(compact, true, route, false, kind, rows, width, 16U);
    };
    for (unsigned width : {8U, 32U, 64U}) {
        if (pass(true, Format::sp4_dense, Kind::prefill, width, 0U) != Format::incumbent ||
            pass(false, Format::sp4_dense, Kind::decode, width, width) != Format::incumbent ||
            pass(true, Format::sp4_dense, Kind::decode, width, width) != Format::sp4_dense ||
            pass(true, Format::sp4_dense, Kind::decode, 1U, width) != Format::sp4_dense ||
            pass(true, Format::sp4_dense, Kind::verify, 2U * width, 0U) != Format::sp4_dense)
            return false;
    }
    return pass(true, Format::incumbent, Kind::decode, 8U, 8U) == Format::incumbent &&
           pass(true, Format::all, Kind::decode, 1U, 1U) == Format::all &&
           pass(true, Format::all, Kind::decode, 1U, 64U) == Format::incumbent;
}
static_assert(check_sp4_cohort_passes());

bool check_projection_groups() {
    using namespace strix::core;
    std::array<Bf16RowProjection, 9> projections{};
    for (unsigned i = 0; i < projections.size(); ++i) projections[i].outputs = i + 1U;
    std::vector<unsigned> seen;
    std::vector<std::size_t> counts;
    const auto record = [&](std::span<const Bf16RowProjection> group) {
        counts.push_back(group.size());
        for (const auto& projection : group) seen.push_back(projection.outputs);
        return Status::ok;
    };
    if (for_each_bf16_projection_group<4U>(projections, Status::ok, record) != Status::ok ||
        counts != decltype(counts){4U, 4U, 1U} || seen != decltype(seen){1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U})
        return false;
    unsigned calls = 0;
    const auto fail_second = [&](std::span<const Bf16RowProjection>) {
        return ++calls == 2U ? Status::failed : Status::ok;
    };
    return for_each_bf16_projection_group<4U>(projections, Status::ok, fail_second) == Status::failed && calls == 2U;
}

bool check_cuda_bf16_paths() {
    using strix::core::Bf16RowPath;
    constexpr strix::core::Bf16RowLimits limits{32U, 65535U * 8U, 32U, 32U, 16U};
    const auto plan = [&](unsigned in, unsigned out, unsigned rows, bool tall) {
        return strix::core::plan_bf16_row_projection(in, out, rows, tall, limits);
    };
    constexpr unsigned input = 2304U;
    for (const unsigned rows : {33U, 2048U}) {
        for (const unsigned out : {384U, 1024U, 3072U})
            if (plan(input, out, rows, true) != Bf16RowPath::big) return false;
        for (const unsigned out : {16U, 32U})
            if (plan(input, out, rows, true) != Bf16RowPath::big_compact) return false;
        if (plan(input, 24U, rows, true) != Bf16RowPath::fp32_grid ||
            plan(input + 8U, 32U, rows, true) != Bf16RowPath::fp32_grid)
            return false;
    }
    return plan(input, 24U, limits.grid_rows, true) == Bf16RowPath::fp32_grid &&
           plan(input, 24U, limits.grid_rows + 1U, true) == Bf16RowPath::short_rows &&
           plan(input, 32U, limits.short_rows, true) == Bf16RowPath::short_rows &&
           plan(input, 3072U, 2048U, false) == Bf16RowPath::short_rows;
}

bool check_hip_few_rows_schedule() {
    using namespace strix::core;
    using namespace strix::core::fma_rows;
    using Shape = f16_tile_gemm::Bf16FewRowsShape;
    static_assert(Shape::rows == 64U && Shape::panel == 64U && Shape::threads == 128U);
    static_assert(Shape::row_tiles == 1U && Shape::col_tiles == 4U);
    constexpr unsigned width = 48U;
    alignas(16) static float input[65U * width], out_a[65U * 256U], out_b[65U * 256U];
    alignas(16) static std::uint16_t weights_a[256U * width], weights_b[256U * width];
    const Bf16RowProjection fp32[] = {{weights_a, 24U, out_a, false}, {weights_b, 255U, out_b, false}};
    const Bf16RowProjection wide[] = {{weights_a, 256U, out_a, false}};
    const Bf16RowProjection rounded[] = {{weights_a, 24U, out_a, true}};
    const Bf16RowProjection aliased[] = {{weights_a, 24U, out_a, false}, {weights_b, 128U, out_a, false}};
    const Bf16RowProjection inplace[] = {{weights_a, 24U, input, false}};
    const Bf16RowProjection pitched[] = {{weights_a, 24U, out_a, true, 112U}};
    for (const unsigned rows : {0U, 1U, 2U, 8U, 16U, 17U, 31U, 32U, 33U, 64U, 65U}) {
        const bool split = rows >= 2U && rows <= 16U;
        const bool wmma = rows >= 17U && rows <= 64U;
        if (bf16_fma_rows_split(input, width, rows, fp32) != split ||
            bf16_wmma_few_rows(input, width, rows, fp32) != wmma ||
            bf16_wmma_few_rows(input, width, rows, pitched) != wmma ||
            bf16_fma_rows_split(input, width, rows, wide) || bf16_fma_rows_split(input, width, rows, rounded) ||
            bf16_fma_rows_split(input, width, rows, aliased) || bf16_wmma_few_rows(input, width, rows, aliased) ||
            bf16_fma_rows_split(input, width, rows, inplace) || bf16_wmma_few_rows(input, width, rows, inplace))
            return false;
        if (rows && bf16_rows_path(width, rows, fp32, 256U) !=
                        (rows <= 16U ? Bf16RowsPath::tight_rows : Bf16RowsPath::wmma))
            return false;
    }
    return !bf16_fma_rows_split(input, width, 8U, {}) && !bf16_wmma_few_rows(input, width, 32U, {});
}

// The compact narrow schedule splits a call only with a narrow projection and no ordered alias between projections.
bool check_compact_call_split() {
    using namespace strix::core;
    using fma_rows::bf16_compact_call_split;
    using fma_rows::bf16_compact_narrow_present;
    alignas(16) static float input[2048U * 48U];
    alignas(16) static float out_a[2048U * 96U], out_b[2048U * 96U];
    static std::uint16_t weights_a[96U * 48U], weights_b[96U * 48U];
    const unsigned rows = 2048U, width = 48U;
    const Bf16RowProjection narrow{weights_a, 24U, out_a, true};
    const Bf16RowProjection wide{weights_b, 96U, out_b, true};
    const Bf16RowProjection both[] = {wide, narrow};
    const Bf16RowProjection only_wide[] = {wide};
    // the narrow output aliases the wide output: an ordered alias keeps the shared tile
    const Bf16RowProjection aliased[] = {wide, {weights_a, 24U, out_b, true}};
    return bf16_compact_narrow_present(width, rows, both) && !bf16_compact_narrow_present(width, rows, only_wide) &&
           !bf16_compact_narrow_present(width, gemv_rows::max_rows, both) &&
           bf16_compact_call_split(input, width, rows, both) && !bf16_compact_call_split(input, width, rows, only_wide) &&
           bf16_compact_narrow_present(width, rows, aliased) && !bf16_compact_call_split(input, width, rows, aliased);
}

bool check_hip_wide_row_admission() {
    using namespace strix::core;
    constexpr unsigned width = 32U;
    alignas(16) std::array<float, width> q{}, k{};
    std::array<float, 12U> output{};
    std::array<std::uint16_t, 4U * (width + 8U)> weights{};
    const std::array<InputRowProjection<Bf16RowProjection>, 3> members{{
        {q.data(), {weights.data(), 4U, output.data()}},
        {k.data(), {weights.data(), 4U, output.data() + 4U, false, (width + 8U) * sizeof(std::uint16_t)}},
        {k.data(), {weights.data(), 4U, output.data() + 8U}},
    }};
    const auto admitted = [](auto projections) {
        return fma_rows::bf16_wide_row_admitted(width, projections, 4U);
    };
    if (!admitted(std::span(members)) || admitted(std::span(members).first(1U))) return false;
    auto bad = members;
    bad[0].projection.output = k.data() + width - 1U;
    if (admitted(std::span(bad))) return false;
    bad = members;
    bad[1].projection.output = output.data() + 3U;
    if (admitted(std::span(bad))) return false;
    bad = members;
    bad[1].projection.output = reinterpret_cast<float*>(weights.data() + width);
    if (admitted(std::span(bad))) return false;
    bad = members;
    bad[0].input = q.data() + 1U;
    if (admitted(std::span(bad))) return false;
    bad = members;
    bad[0].projection.round_bf16 = true;
    return !admitted(std::span(bad));
}

bool check_hip_compact_bf16() {
    using namespace strix::core;
    using f16_tile_gemm::Bf16TileShape;
    using strix::weight::scalar_float::bf16_round;
    using fma_rows::admits_bf16_compact_projection;
    constexpr unsigned max_rows = 65535U * Bf16TileShape<true>::rows;
    static_assert(admits_bf16_compact_projection(48U, max_rows, {nullptr, 32U}));
    static_assert(!admits_bf16_compact_projection(48U, max_rows + 1U, {nullptr, 32U}));
    static_assert(!admits_bf16_compact_projection(48U, gemv_rows::max_rows, {nullptr, 24U}));
    static_assert(!admits_bf16_compact_projection(48U, 2048U, {nullptr, 33U}));
    static_assert(!admits_bf16_compact_projection(40U, 2048U, {nullptr, 24U}));
    static_assert(!admits_bf16_compact_projection(48U, 2048U, {nullptr, 24U, nullptr, false, 112U}));
    constexpr float guard = -999.0F;
    for (const unsigned width : {32U, 48U}) {
        const auto dot = [width](unsigned row, unsigned col) {
            float sum = 0.0F;
            for (unsigned stage = 0; stage < width; stage += 16U)
                for (unsigned k = stage; k < stage + 16U; ++k) {
                    const float a = bf16_round(static_cast<float>(static_cast<int>((row + k) % 11U) - 5) / 7.0F);
                    const float scale = k % 16U == 0U ? 0x1p24F : 1.0F;
                    const float b = bf16_round(scale * static_cast<float>(static_cast<int>((col + k) % 9U) - 4) / 8.0F);
                    sum = std::fma(a, b, sum);
                }
            return sum;
        };
        for (const unsigned rows : {17U, 32U, 33U, 129U}) {
            for (const unsigned outputs : {1U, 24U, 32U}) {
                const auto live = std::size_t{rows} * outputs;
                for (const unsigned store : {0U, 1U, 2U}) {
                    const auto value = [&](unsigned r, unsigned c) {
                        const float sum = dot(r, c);
                        if (store == 0U) return sum;
                        return store == 1U ? round_stored<RoundStore::incumbent>(sum)
                                           : round_stored<RoundStore::separate>(sum);
                    };
                    const auto check = [&]<bool Compact>() {
                        using Shape = Bf16TileShape<Compact>;
                        std::vector<float> actual(live + outputs, guard);
                        std::vector<unsigned> visits(actual.size());
                        for (unsigned base = 0; base < rows; base += Shape::rows)
                            for (unsigned wave = 0; wave < Shape::rows / (16U * Shape::row_tiles); ++wave)
                                for (unsigned m = 0; m < Shape::row_tiles; ++m)
                                    for (unsigned t = 0; t < Shape::col_tiles; ++t)
                                        for (unsigned lane = 0; lane < 32U; ++lane)
                                            for (unsigned j = 0; j < 8U; ++j) {
                                                const unsigned r = base + 16U * (wave * Shape::row_tiles + m) +
                                                    2U * j + lane / 16U;
                                                const unsigned c = 16U * t + lane % 16U;
                                                if (r >= rows || c >= outputs) continue;
                                                const auto i = std::size_t{r} * outputs + c;
                                                actual[i] = value(r, c);
                                                ++visits[i];
                                            }
                        for (std::size_t i = 0; i < actual.size(); ++i) {
                            const float ref = i < live ? value(static_cast<unsigned>(i / outputs),
                                                               static_cast<unsigned>(i % outputs)) : guard;
                            if (visits[i] != (i < live ? 1U : 0U) ||
                                std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(ref))
                                return false;
                        }
                        return true;
                    };
                    if (!check.template operator()<false>() || !check.template operator()<true>()) return false;
                }
            }
        }
    }
    return true;
}

// FAST mma2 / mma1 take the tall path where mma3 does, except that the
// three-term compact tile becomes plain big. Explicit terms 3 is the default.
bool check_cuda_bf16_fast_terms() {
    using strix::core::Bf16RowPath;
    constexpr unsigned input = 2304U;
    constexpr unsigned short_limit = 32U;
    const auto plan_bf16_row_projection = [](unsigned in, unsigned out, unsigned rows, unsigned short_rows, bool tall,
                                             int terms = 3) {
        const strix::core::Bf16RowLimits limits{short_rows, 65535U * 8U, 32U, 32U, 16U};
        return strix::core::plan_bf16_row_projection(in, out, rows, tall, limits, terms);
    };
    for (const unsigned rows : {16U, 32U, 33U, 2048U, 70000U})
        for (const unsigned in : {input, input + 8U})
            for (const unsigned out : {16U, 24U, 32U, 48U, 384U, 3072U})
                for (const bool tall : {false, true}) {
                    const auto exact = plan_bf16_row_projection(in, out, rows, short_limit, tall);
                    if (plan_bf16_row_projection(in, out, rows, short_limit, tall, 3) != exact) return false;
                    for (const int terms : {1, 2}) {
                        const auto fast = plan_bf16_row_projection(in, out, rows, short_limit, tall, terms);
                        const auto expected = exact == Bf16RowPath::big_compact ? Bf16RowPath::big : exact;
                        if (fast != expected) return false;
                    }
                    for (const int terms : {0, 4})
                        if (plan_bf16_row_projection(in, out, rows, short_limit, tall, terms) != Bf16RowPath::short_rows)
                            return false;
                }
    return plan_bf16_row_projection(input, 32U, 2048U, short_limit, true, 1) == Bf16RowPath::big &&
           plan_bf16_row_projection(input, 3072U, 2048U, short_limit, true, 2) == Bf16RowPath::big &&
           plan_bf16_row_projection(input, 3072U, short_limit, short_limit, true, 1) == Bf16RowPath::short_rows;
}

// The planes a dispatch reports are those of the path each projection actually takes: a tall tile reports the term
// count (3 exact, 1 BF16-exact declaration, 2 / 1 FAST), the FP32 row grid and short rows report none, and a mixed
// dispatch the split that ran. Includes the tall 2048-row case, an output width of 17 (FP32 grid) and short rows.
bool check_reported_planes() {
    using strix::cuda_core::Bf16RowPath;
    using strix::cuda_core::bf16_split_planes;
    using strix::cuda_core::plan_bf16_row_projection;
    constexpr unsigned short_limit = 16U;
    const auto reported = [&](unsigned in, unsigned rows, std::initializer_list<unsigned> outs, int terms, bool tall = true) {
        int planes = 0;
        for (const unsigned out : outs)
            planes = std::max(planes, bf16_split_planes(plan_bf16_row_projection(in, out, rows, short_limit, tall, terms), terms));
        return planes;
    };
    for (const int terms : {1, 2, 3}) {
        if (reported(2304U, 2048U, {3072U}, terms) != terms) return false;   // tall, plain big
        if (reported(2304U, 2048U, {32U}, terms) != terms) return false;     // tall, compact tile for 3 terms
        if (reported(64U, 2048U, {17U}, terms) != 0) return false;           // FP32 grid: the request splits nothing
        if (reported(64U, 8U, {32U}, terms) != 0) return false;              // short rows
        if (reported(64U, 2048U, {32U, 17U}, terms) != terms) return false;  // mixed reports the split that ran
        if (reported(64U, 2048U, {17U, 32U}, terms) != terms) return false;
        if (reported(2304U, 2048U, {3072U}, terms, false) != 0) return false;  // not an MMA request
    }
    return bf16_split_planes(Bf16RowPath::fp32_grid, 3) == 0 && bf16_split_planes(Bf16RowPath::short_rows, 3) == 0 &&
           bf16_split_planes(Bf16RowPath::big, 1) == 1 && bf16_split_planes(Bf16RowPath::big_compact, 3) == 3;
}

// Host model of the split kernel (RN-even to BF16, FP32 subtraction) and of the
// tall chain order (per K step lo, mid, hi into one accumulator from +0).
float bf16_rn(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t lsb = (bits >> 16U) & 1U;
    return std::bit_cast<float>((bits + 0x7FFFU + lsb) & 0xFFFF0000U);
}

struct Planes {
    float hi, mid, lo;
};

Planes split3(float x) {
    const float hi = bf16_rn(x);
    const float r = x - hi;
    const float mid = bf16_rn(r);
    return {hi, mid, bf16_rn(r - mid)};
}

// A BF16-exact finite operand needs one plane: mid and lo are +0 and the
// three-term chain adds only zero products to an accumulator that is never -0.
bool check_exact_operand_planes() {
    using strix::core::Bf16Operand;
    using strix::core::exact_bf16_planes;
    static_assert(exact_bf16_planes(Bf16Operand::fp32) == 3 && exact_bf16_planes(Bf16Operand::bf16_exact) == 1);
    std::mt19937 rng(20261122U);
    std::uniform_int_distribution<std::uint32_t> high(0U, 0xFFFFU);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    unsigned fp32_with_residual = 0;
    for (unsigned trial = 0; trial < 200U; ++trial) {
        constexpr unsigned k = 64U;
        std::array<float, k> x{}, w{};
        for (unsigned i = 0; i < k; ++i) {
            std::uint32_t bits = high(rng) << 16U;
            if (((bits >> 23U) & 0xFFU) > 0x9FU) bits &= 0xBFFFFFFFU;  // finite, |x| < 2^33 (no product overflow)
            x[i] = std::bit_cast<float>(bits);
            if (trial % 2U == 0U) x[i] = bf16_rn(normal(rng) * (trial % 4U == 0U ? 1.0e-30F : 1.0F));
            w[i] = bf16_rn(normal(rng));
            const auto planes = split3(x[i]);
            if (std::bit_cast<std::uint32_t>(planes.hi) != std::bit_cast<std::uint32_t>(x[i]) ||
                std::bit_cast<std::uint32_t>(planes.mid) != 0U || std::bit_cast<std::uint32_t>(planes.lo) != 0U)
                return false;
            const float y = normal(rng);
            const auto general = split3(y);
            if (std::bit_cast<std::uint32_t>(general.mid) != 0U) ++fp32_with_residual;
        }
        float three = 0.0F, one = 0.0F;
        for (unsigned i = 0; i < k; ++i) {
            const auto planes = split3(x[i]);
            three += planes.lo * w[i];
            three += planes.mid * w[i];
            three += planes.hi * w[i];
            one += planes.hi * w[i];
            if (std::signbit(three) && three == 0.0F) return false;  // the accumulator is never -0
        }
        if (std::bit_cast<std::uint32_t>(three) != std::bit_cast<std::uint32_t>(one)) return false;
    }
    return fp32_with_residual > 0U;  // an undeclared FP32 operand does need the extra planes
}

// A backend whose dense takes the operand class receives the caller's declaration; one without that overload is
// still called with its four arguments (the FP32 operand).
bool check_dense_declared() {
    using strix::core::Bf16Operand;
    using strix::core::Bf16RowProjection;
    struct Declaring {
        int calls = 0;
        Bf16Operand last = Bf16Operand::fp32;
        void dense(const float*, unsigned, unsigned, std::span<const Bf16RowProjection>, Bf16Operand operand) {
            ++calls;
            last = operand;
        }
    };
    struct Plain {
        int calls = 0;
        void dense(const float*, unsigned, unsigned, std::span<const Bf16RowProjection>) { ++calls; }
    };
    const float input[4]{};
    float output[2]{};
    const std::uint16_t weights[8]{};
    const Bf16RowProjection projections[] = {{weights, 2U, output, false, 0U}};
    Declaring declaring;
    strix::core::dense_declared(declaring, input, 4U, 1U, projections, true);
    if (declaring.calls != 1 || declaring.last != Bf16Operand::bf16_exact) return false;
    strix::core::dense_declared(declaring, input, 4U, 1U, projections, false);
    if (declaring.calls != 2 || declaring.last != Bf16Operand::fp32) return false;
    Plain plain;
    strix::core::dense_declared(plain, input, 4U, 1U, projections, true);
    return plain.calls == 1;
}

}  // namespace

bool check_low_rank_bound() {
    using strix::core::finite_magnitude_max;
    using strix::core::finite_magnitude_max_bf16;
    using strix::core::low_rank_operands_bounded;
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const float finite[] = {0.5F, -3.0F, 2.0F}, with_inf[] = {1.0F, -inf}, with_nan[] = {nan, 1.0F};
    const bool magnitudes = finite_magnitude_max(finite) == 3.0F && finite_magnitude_max(with_inf) == inf &&
                            finite_magnitude_max(with_nan) == inf && finite_magnitude_max({}) == 0.0F;
    const std::uint16_t bf_finite[] = {0x3F80U, 0xC040U, 0x7F7FU}, bf_inf[] = {0x3F80U, 0xFF80U}, bf_nan[] = {0x7FC0U};
    const bool bf16 = finite_magnitude_max_bf16(bf_finite) == std::bit_cast<float>(0x7F7F0000U) &&
                      finite_magnitude_max_bf16(bf_inf) == inf && finite_magnitude_max_bf16(bf_nan) == inf &&
                      finite_magnitude_max_bf16({}) == 0.0F;
    // Inkling's controller shape (width 2304, rank 64): ordinary weights pass, any non-finite weight or a maximum that
    // lets the latent or a gate sum reach 2^126 keeps the FP32 class.
    const bool bounds = low_rank_operands_bounded(2304, 64, 4.0F, 4.0F) &&
                        !low_rank_operands_bounded(2304, 64, inf, 1.0F) &&
                        !low_rank_operands_bounded(2304, 64, 1.0F, nan) &&
                        !low_rank_operands_bounded(2304, 64, 0x1p115F, 1.0F) &&   // latent ~ 2^127.2
                        low_rank_operands_bounded(2304, 64, 0x1p100F, 0x1p7F) &&   // gate sum ~ 2^125.2
                        !low_rank_operands_bounded(2304, 64, 0x1p100F, 0x1p8F);    // gate sum ~ 2^126.2
    // Tail geometry: the down operand is raw + one readout whatever message_count says. The review's example (width 1,
    // two normalised operands equal to 1, down coefficients 2^127 into one latent, unit gate weights) overflows the
    // latent, so it is refused with a zero, a one and a large bank count alike.
    bool tail = true;
    for (const unsigned banks : {0U, 1U, 2U, 64U}) {
        const strix::core::residual_mix::LowRankController plan{1U, 1U, banks, 1e-6F, true, true};
        tail = tail && plan.down_operand_elements() == 2U && !plan.operands_bounded(0x1p127F, 1.0F) &&
               plan.operands_bounded(1.0F, 1.0F) && !plan.operands_bounded(inf, 1.0F);
        const strix::core::residual_mix::LowRankController wide{2304U, 64U, banks, 1e-6F, true, true};
        tail = tail && wide.down_operand_elements() == 4608U && wide.operands_bounded(4.0F, 4.0F) &&
               !wide.operands_bounded(0x1p115F, 1.0F);
    }
    if (!magnitudes || !bf16 || !bounds || !tail)
        std::cerr << "low-rank operand bound: magnitudes " << magnitudes << " bf16 " << bf16 << " bounds " << bounds
                  << " tail " << tail << '\n';
    return magnitudes && bf16 && bounds && tail;
}

namespace {

// A memory resource that refuses every allocation: the scan scratch cannot be had.
class RefusingResource final : public std::pmr::memory_resource {
    void* do_allocate(std::size_t, std::size_t) override { throw std::bad_alloc(); }
    void do_deallocate(void*, std::size_t, std::size_t) override {}
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
};

}  // namespace

// The staged scan (device-resident bytes read back in bounded chunks): the maximum over chunk boundaries equals the
// whole-tensor magnitude, a non-finite element in any chunk gives infinity, lack of scratch is a refusal (infinity,
// no throw, no read), and an exception of the reader propagates.
bool check_staged_scan() {
    using strix::core::Bf16StagedScan;
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<std::uint16_t> tensor(11, 0x3F80U);  // 1.0
    tensor[10] = 0x4040U;                            // 3.0, in the last (short) chunk of a 4-element scratch
    const auto reader = [&](std::size_t offset, std::span<std::uint16_t> host) {
        std::copy_n(tensor.begin() + static_cast<std::ptrdiff_t>(offset), host.size(), host.begin());
    };
    Bf16StagedScan scan(std::pmr::get_default_resource(), 4U);
    const bool finite = scan.available() && scan.magnitude_max(tensor.size(), reader) == 3.0F &&
                        scan.magnitude_max(0U, reader) == 0.0F &&
                        scan.magnitude_max(tensor.size(), reader) == strix::core::finite_magnitude_max_bf16(tensor);
    tensor[5] = 0xFF80U;  // -inf in the middle chunk
    std::size_t reads = 0;
    const bool infinite = scan.magnitude_max(tensor.size(), [&](std::size_t offset, std::span<std::uint16_t> host) {
                              ++reads;
                              reader(offset, host);
                          }) == inf && reads == 2U;  // stops at the chunk that holds it
    tensor[5] = 0x7F00U;  // finite but huge: the scan reports the value, the model's bound refuses it
    const bool huge = scan.magnitude_max(tensor.size(), reader) == std::bit_cast<float>(0x7F000000U);
    RefusingResource refusing;
    Bf16StagedScan declined(&refusing, 4U);
    bool read_called = false;
    const bool declines = !declined.available() &&
                          declined.magnitude_max(tensor.size(), [&](std::size_t, std::span<std::uint16_t>) {
                              read_called = true;
                          }) == inf && !read_called;
    bool propagates = false;
    try {
        (void)scan.magnitude_max(tensor.size(), [](std::size_t, std::span<std::uint16_t>) {
            throw std::runtime_error("device copy failed");
        });
    } catch (const std::runtime_error&) {
        propagates = true;
    }
    if (!finite || !infinite || !huge || !declines || !propagates)
        std::cerr << "staged scan: finite " << finite << " infinite " << infinite << " huge " << huge << " declines "
                  << declines << " propagates " << propagates << '\n';
    return finite && infinite && huge && declines && propagates;
}

/// The image route plan: inside the incumbent groups the WMMA tile serves, whole-tile projections (pitched included)
// go packed, narrow contiguous ones to the image tile, what neither reads keeps the FP32 rows; a group the incumbent
// runs elsewhere (here: a misaligned weight) keeps every projection on the FP32 rows; a call below the height or the
// packed-column bar keeps every FP32 route; runs keep call order per route and split on the group limit, the rounding
// class and the row pitch, and an FP32 run never leaves its incumbent group.
static bool check_image_routes() {
    using strix::core::Bf16RowProjection;
    using strix::core::ImageRoute;
    using R = ImageRoute;
    // Measured geometries of this policy (exact outputs, K 2,304): 128 outputs to 8,192 rows, 384 / 1,024 / 2,304 /
    // 3,072 to the policy's 9,216, 512 from 4,096 rows only, and 2,304 outputs on a 3,200-element pitch (6,400-byte rows).
    static constexpr std::array<strix::core::ImageShapeRow, 7> shapes{{{2304U, 128U, 0U, 1024U, 8192U},
                                                                      {2304U, 384U, 0U, 1024U, 9216U},
                                                                      {2304U, 512U, 0U, 4096U, 9216U},
                                                                      {2304U, 1024U, 0U, 1024U, 9216U},
                                                                      {2304U, 2304U, 0U, 1024U, 9216U},
                                                                      {2304U, 3072U, 0U, 1024U, 9216U},
                                                                      {2304U, 2304U, 3200U, 1024U, 9216U}}};
    // Measured launch groups (exact outputs in launch order, one pitch, own heights): a launch over several projections
    // is only as measured as its listed tuple, whatever its members' single widths are.
    static constexpr std::array<strix::core::ImageGroupRow, 6> groups{{{2304U, 0U, 2U, {3072U, 1024U}, 1024U, 9216U},
                                                                      {2304U, 0U, 3U, {3072U, 1024U, 1024U}, 1024U, 9216U},
                                                                      {2304U, 0U, 2U, {3072U, 128U}, 1024U, 8192U},
                                                                      {2304U, 0U, 2U, {3072U, 384U}, 1024U, 9216U},
                                                                      {2304U, 0U, 2U, {1024U, 1024U}, 1024U, 9216U},
                                                                      {2304U, 0U, 3U, {1024U, 1024U, 1024U}, 1024U, 9216U}}};
    constexpr strix::core::ImageRoutePolicy policy{1024U, 64U, 128U, 2048U, 9216U, shapes, groups};
    constexpr unsigned K = 2304U;
    constexpr unsigned kWide = 1U << 20U;
    const auto* w = std::bit_cast<const std::uint16_t*>(std::uintptr_t{0x10000U});
    const auto* odd = std::bit_cast<const std::uint16_t*>(std::uintptr_t{0x10008U});
    auto* y = std::bit_cast<float*>(std::uintptr_t{0x20000U});
    const auto image_admits = [](const Bf16RowProjection& p) {  // the image tile: contiguous 16-byte aligned rows
        return p.weights != nullptr && p.contiguous(K) && std::bit_cast<std::uintptr_t>(p.weights) % 16U == 0U;
    };
    const auto group_admits = [](std::span<const Bf16RowProjection> group) {  // the incumbent's WMMA condition
        return std::all_of(group.begin(), group.end(), [](const Bf16RowProjection& p) {
            return std::bit_cast<std::uintptr_t>(p.weights) % 16U == 0U;
        });
    };
    std::array<ImageRoute, 8> routes{};
    std::vector<std::pair<R, std::vector<unsigned>>> runs;
    const auto record = [&](R route, std::span<const Bf16RowProjection> run) {
        std::vector<unsigned> widths;
        for (const auto& p : run) widths.push_back(p.outputs);
        runs.emplace_back(route, widths);
        return Status::ok;
    };
    const auto routed = [&](std::initializer_list<R> expect) {
        return std::equal(expect.begin(), expect.end(), routes.begin());
    };
    // Groups of 3: [q 3072, relative 384, sink 24] (WMMA) and [o-like pitched 2304 (6400 B rows, rounded), a misaligned
    // 128, k 1024] (FMA rows for the whole group: the misaligned weight sends the incumbent there).
    const std::array<Bf16RowProjection, 6> call{{{w, 3072U, y, false, 0U}, {w, 384U, y, false, 0U},
        {w, 24U, y, false, 0U}, {w, 2304U, y, true, 6400U}, {odd, 128U, y, false, 0U}, {w, 1024U, y, false, 0U}}};
    if (!strix::core::plan_image_routes<3U>(policy, K, 8192U, call, kWide, routes, group_admits, image_admits) ||
        !routed({R::packed, R::packed, R::image, R::fp32_rows, R::fp32_rows, R::fp32_rows}))
        return false;
    if (strix::core::for_each_image_route_run<3U>(call, routes, K, Status::ok, record) != Status::ok ||
        runs != decltype(runs){{R::packed, {3072U, 384U}}, {R::image, {24U}}, {R::fp32_rows, {2304U}},
                               {R::fp32_rows, {128U, 1024U}}})
        return false;
    // The same call without the misaligned weight: [q, rel, sink] [o, k]: packed [q, rel] then [o] (pitch + round
    // change) then [k]; image [sink].
    const std::array<Bf16RowProjection, 5> aligned{{{w, 3072U, y, false, 0U}, {w, 384U, y, false, 0U},
        {w, 24U, y, false, 0U}, {w, 2304U, y, true, 6400U}, {w, 1024U, y, false, 0U}}};
    runs.clear();
    if (!strix::core::plan_image_routes<3U>(policy, K, 8192U, aligned, kWide, routes, group_admits, image_admits) ||
        !routed({R::packed, R::packed, R::image, R::packed, R::packed}) ||
        strix::core::for_each_image_route_run<3U>(aligned, routes, K, Status::ok, record) != Status::ok ||
        runs != decltype(runs){{R::packed, {3072U, 384U}}, {R::packed, {2304U}}, {R::packed, {1024U}},
                               {R::image, {24U}}})
        return false;
    // Group limit: 4 packed projections in runs of 3 + 1.
    const std::array<Bf16RowProjection, 4> four{{{w, 1024U, y, false, 0U}, {w, 1024U, y, false, 0U},
        {w, 1024U, y, false, 0U}, {w, 1024U, y, false, 0U}}};
    runs.clear();
    if (!strix::core::plan_image_routes<3U>(policy, K, 4096U, four, kWide, routes, group_admits, image_admits) ||
        strix::core::for_each_image_route_run<3U>(four, routes, K, Status::ok, record) != Status::ok ||
        runs != decltype(runs){{R::packed, {1024U, 1024U, 1024U}}, {R::packed, {1024U}}})
        return false;
    // An unlisted grouping of measured widths: the launch cut stays the longest listed prefix (else one projection), but
    // a call whose cut makes more packed launches than its uncut runs is not a priced plan: every projection keeps the
    // FP32 rows, so the call makes the incumbent's launches (the plan counts the final launches, not packed columns).
    const std::array<Bf16RowProjection, 4> qgkv{{{w, 3072U, y, false, 0U}, {w, 3072U, y, false, 0U},
        {w, 1024U, y, false, 0U}, {w, 1024U, y, false, 0U}}};
    runs.clear();
    const std::array<ImageRoute, 4> qgkv_packed{R::packed, R::packed, R::packed, R::packed};
    if (strix::core::plan_image_routes<4U>(policy, K, 8192U, qgkv, kWide, routes, group_admits, image_admits) ||
        !std::all_of(routes.begin(), routes.begin() + 4, [](R r) { return r == R::fp32_rows; }) ||
        strix::core::for_each_image_route_run<4U>(qgkv, qgkv_packed, K, Status::ok, record, &policy, 8192U) != Status::ok ||
        runs != decltype(runs){{R::packed, {3072U}}, {R::packed, {3072U, 1024U, 1024U}}})
        return false;
    const std::array<Bf16RowProjection, 3> wide_pair{{{w, 3072U, y, false, 0U}, {w, 128U, y, false, 0U},
        {w, 128U, y, false, 0U}}};
    runs.clear();
    const std::array<ImageRoute, 3> wide_packed{R::packed, R::packed, R::packed};
    if (strix::core::plan_image_routes<4U>(policy, K, 8192U, wide_pair, kWide, routes, group_admits, image_admits) ||
        !std::all_of(routes.begin(), routes.begin() + 3, [](R r) { return r == R::fp32_rows; }) ||
        strix::core::for_each_image_route_run<4U>(wide_pair, wide_packed, K, Status::ok, record, &policy, 8192U) !=
            Status::ok ||
        runs != decltype(runs){{R::packed, {3072U, 128U}}, {R::packed, {128U}}} ||
        strix::core::image_packed_schedule(policy, true, K, 8192U, wide_pair))
        return false;
    // A listed grouping is one packed launch and routes.
    const std::array<Bf16RowProjection, 3> listed_group{{{w, 3072U, y, false, 0U}, {w, 1024U, y, false, 0U},
        {w, 1024U, y, false, 0U}}};
    if (!strix::core::plan_image_routes<4U>(policy, K, 8192U, listed_group, kWide, routes, group_admits, image_admits) ||
        !routed({R::packed, R::packed, R::packed}))
        return false;
    // Rounded projections of different store policies (separate / incumbent) never share a run.
    const std::array<Bf16RowProjection, 3> policies{{{w, 1024U, y, true, 0U, true}, {w, 1024U, y, true, 0U, true},
        {w, 1024U, y, true, 0U, false}}};
    runs.clear();
    if (!strix::core::plan_image_routes<3U>(policy, K, 4096U, policies, kWide, routes, group_admits, image_admits) ||
        strix::core::for_each_image_route_run<3U>(policies, routes, K, Status::ok, record) != Status::ok ||
        runs != decltype(runs){{R::packed, {1024U, 1024U}}, {R::packed, {1024U}}})
        return false;
    // Groups of 2: [q, a pitched 96 (FP32 inside a WMMA group)] [misaligned pitched 96, misaligned pitched 64]: the two
    // FP32 runs share pitch and rounding but not the incumbent group, so they stay apart.
    const std::array<Bf16RowProjection, 4> split{{{w, 3072U, y, false, 0U}, {w, 96U, y, false, 6400U},
        {odd, 96U, y, false, 6400U}, {odd, 64U, y, false, 6400U}}};
    runs.clear();
    if (!strix::core::plan_image_routes<2U>(policy, K, 8192U, split, kWide, routes, group_admits, image_admits) ||
        !routed({R::packed, R::fp32_rows, R::fp32_rows, R::fp32_rows}) ||
        strix::core::for_each_image_route_run<2U>(split, routes, K, Status::ok, record) != Status::ok ||
        runs != decltype(runs){{R::packed, {3072U}}, {R::fp32_rows, {96U}}, {R::fp32_rows, {96U, 64U}}})
        return false;
    const auto all_fp32 = [&](std::size_t n) {
        return std::all_of(routes.begin(), routes.begin() + static_cast<std::ptrdiff_t>(n),
                           [](R r) { return r == R::fp32_rows; });
    };
    // One group of an aligned 2048 and a misaligned contiguous 32: the incumbent runs both on the FMA rows, so the
    // 2,048 whole-tile columns do not take the image.
    const std::array<Bf16RowProjection, 2> mixed{{{w, 2048U, y, false, 0U}, {odd, 32U, y, false, 0U}}};
    if (strix::core::plan_image_routes<3U>(policy, K, 8192U, mixed, kWide, routes, group_admits, image_admits) ||
        !all_fp32(2U))
        return false;
    // A row pitch whose outputs x pitch wraps is not packed (2,048 outputs x 2^63 bytes).
    const std::array<Bf16RowProjection, 1> wrapped{{{w, 2048U, y, false, std::size_t{1} << 63U}}};
    if (strix::core::plan_image_routes<3U>(policy, K, 8192U, wrapped, kWide, routes, group_admits, image_admits) ||
        !all_fp32(1U))
        return false;
    // Narrow calls ([k], [k, k_taps]) stay on FP32: 1,024 packed columns < 2,048.
    const std::array<Bf16RowProjection, 2> narrow{{{w, 1024U, y, false, 0U}, {w, 32U, y, false, 0U}}};
    if (strix::core::plan_image_routes<3U>(policy, K, 8192U, narrow, kWide, routes, group_admits, image_admits) ||
        !all_fp32(2U))
        return false;
    // Below the height, K off the stage, outputs above max_outputs (384 packed columns left), too few route slots.
    if (strix::core::plan_image_routes<3U>(policy, K, 1023U, aligned, kWide, routes, group_admits, image_admits) ||
        !all_fp32(5U))
        return false;
    if (strix::core::plan_image_routes<3U>(policy, K + 32U, 8192U, aligned, kWide, routes, group_admits,
                                           image_admits) || !all_fp32(5U))
        return false;
    if (strix::core::plan_image_routes<3U>(policy, K, 8192U, call, 2048U, routes, group_admits, image_admits) ||
        !all_fp32(6U))
        return false;
    // Above the measured band (9,216 rows): the call keeps its FP32 rows; its top edge still routes.
    if (strix::core::plan_image_routes<3U>(policy, K, 16384U, aligned, kWide, routes, group_admits, image_admits) ||
        !all_fp32(5U) ||
        strix::core::plan_image_routes<3U>(policy, K, 9217U, aligned, kWide, routes, group_admits, image_admits) ||
        !strix::core::plan_image_routes<3U>(policy, K, 9216U, aligned, kWide, routes, group_admits, image_admits))
        return false;
    // A call on an existing image takes the packed schedule only on the measured device class, heights and shapes.
    using strix::core::image_packed_schedule;
    const std::array<Bf16RowProjection, 2> wide_image{{{w, 3072U, y, false, 0U}, {w, 1024U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 1> over_wide{{{w, 3200U, y, false, 0U}}};   // above the measured outputs
    const std::array<Bf16RowProjection, 1> off_pitch{{{w, 2304U, y, false, 6656U}}};  // pitch not measured
    const std::array<Bf16RowProjection, 1> partial_tile{{{w, 64U, y, false, 0U}}};    // not a whole tile
    const std::array<Bf16RowProjection, 2> one_bad{{{w, 3072U, y, false, 0U}, {w, 3200U, y, false, 0U}}};
    if (!image_packed_schedule(policy, true, K, 1024U, wide_image) ||
        !image_packed_schedule(policy, true, K, 9216U, wide_image) ||
        image_packed_schedule(policy, false, K, 4096U, wide_image) ||
        image_packed_schedule(policy, false, K, 8192U, wide_image) ||
        image_packed_schedule(policy, true, K, 1023U, wide_image) ||
        image_packed_schedule(policy, true, K, 9217U, wide_image) ||
        image_packed_schedule(policy, true, K, 16384U, wide_image) ||
        image_packed_schedule(policy, true, K, 0U, wide_image) ||
        image_packed_schedule(policy, true, K, 8192U, over_wide) ||
        image_packed_schedule(policy, true, K, 8192U, off_pitch) ||
        image_packed_schedule(policy, true, K, 8192U, partial_tile) ||
        image_packed_schedule(policy, true, K, 8192U, one_bad) ||
        image_packed_schedule(policy, true, K, 8192U, std::span<const Bf16RowProjection>{}))
        return false;
    // Exact geometries and per-shape heights: 128 outputs stop at 8,192 rows, 1,024 / the qkv group reach 9,216, 9,217
    // keeps K32; an unlisted width (256), a width listed from a higher height (512 below 4,096) and an unlisted pitch
    // never take the packed schedule, alone or inside a call with a measured one.
    const std::array<Bf16RowProjection, 1> n128{{{w, 128U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 1> n256{{{w, 256U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 1> n512{{{w, 512U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 1> n1024{{{w, 1024U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 3> qkv{{{w, 3072U, y, false, 0U}, {w, 1024U, y, false, 0U},
                                                {w, 1024U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 2> wide_n128{{{w, 3072U, y, false, 0U}, {w, 128U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 2> wide_n256{{{w, 3072U, y, false, 0U}, {w, 256U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 1> pitch3200{{{w, 2304U, y, false, 6400U}}};
    // Individually measured widths in an unlisted group or order, or outside the group's own heights, are K32.
    const std::array<Bf16RowProjection, 2> pair_3072{{{w, 3072U, y, false, 0U}, {w, 3072U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 3> qkv_swapped{{{w, 1024U, y, false, 0U}, {w, 3072U, y, false, 0U},
                                                        {w, 1024U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 3> wide_128_128{{{w, 3072U, y, false, 0U}, {w, 128U, y, false, 0U},
                                                         {w, 128U, y, false, 0U}}};
    const std::array<Bf16RowProjection, 4> four_wide{{{w, 3072U, y, false, 0U}, {w, 3072U, y, false, 0U},
                                                      {w, 1024U, y, false, 0U}, {w, 1024U, y, false, 0U}}};
    if (image_packed_schedule(policy, true, K, 8192U, pair_3072) ||
        image_packed_schedule(policy, true, K, 8192U, qkv_swapped) ||
        image_packed_schedule(policy, true, K, 8192U, wide_128_128) ||
        image_packed_schedule(policy, true, K, 8192U, four_wide) ||
        image_packed_schedule(policy, true, K, 8192U, std::span(qkv).first(2U)) == false ||
        image_packed_schedule(policy, true, K + 64U, 8192U, qkv))
        return false;
    if (!image_packed_schedule(policy, true, K, 4096U, n128) || !image_packed_schedule(policy, true, K, 8192U, n128) ||
        image_packed_schedule(policy, true, K, 8193U, n128) || image_packed_schedule(policy, true, K, 8236U, n128) ||
        image_packed_schedule(policy, true, K, 4096U, n256) || image_packed_schedule(policy, true, K, 8192U, n256) ||
        image_packed_schedule(policy, true, K, 4095U, n512) || !image_packed_schedule(policy, true, K, 4096U, n512) ||
        !image_packed_schedule(policy, true, K, 8236U, n1024) || !image_packed_schedule(policy, true, K, 9216U, n1024) ||
        image_packed_schedule(policy, true, K, 9217U, n1024) || !image_packed_schedule(policy, true, K, 8236U, qkv) ||
        !image_packed_schedule(policy, true, K, 9216U, qkv) || image_packed_schedule(policy, true, K, 9217U, qkv) ||
        !image_packed_schedule(policy, true, K, 8192U, wide_n128) ||
        image_packed_schedule(policy, true, K, 8236U, wide_n128) ||
        image_packed_schedule(policy, true, K, 4096U, wide_n256) ||
        !image_packed_schedule(policy, true, K, 4096U, pitch3200) ||
        !image_packed_schedule(policy, true, K, 9216U, pitch3200))
        return false;
    // The call that stores the image: the same rules per projection (a 256-output member stays off the packed route
    // and the 128-output one above 8,192 rows too; >= 16 wide tiles still route).
    const std::array<Bf16RowProjection, 3> routed_mix{{{w, 3072U, y, false, 0U}, {w, 1024U, y, false, 0U},
                                                       {w, 256U, y, false, 0U}}};
    if (!strix::core::plan_image_routes<3U>(policy, K, 8236U, routed_mix, kWide, routes, group_admits, image_admits) ||
        !routed({R::packed, R::packed, R::image}) ||
        strix::core::plan_image_routes<3U>(policy, K, 9217U, routed_mix, kWide, routes, group_admits, image_admits) ||
        !all_fp32(3U))
        return false;
    // A width outside every listed K (K 64, 2,048 outputs, a stage multiple, whole tiles, in band) is not calibrated,
    // for the image entry and for the call that stores the image.
    const std::array<Bf16RowProjection, 1> k64_wide{{{w, 2048U, y, false, 0U}}};
    if (image_packed_schedule(policy, true, 64U, 8192U, k64_wide) ||
        image_packed_schedule(policy, true, 64U, 9216U, k64_wide) ||
        strix::core::plan_image_routes<3U>(policy, 64U, 8192U, k64_wide, kWide, routes, group_admits, image_admits) ||
        !all_fp32(1U) ||
        strix::core::plan_image_routes<3U>(policy, 64U, 9216U, k64_wide, kWide, routes, group_admits, image_admits) ||
        !all_fp32(1U))
        return false;
    // The same width-K shapes through the call that stores the image: a pitch or an output count off the table keeps
    // the FP32 rows.
    const std::array<Bf16RowProjection, 2> off_table{{{w, 3200U, y, false, 0U}, {w, 2304U, y, false, 6656U}}};
    if (strix::core::plan_image_routes<3U>(policy, K, 8192U, off_table, kWide, routes, group_admits, image_admits) ||
        !all_fp32(2U))
        return false;
    constexpr strix::core::ImageRoutePolicy unbounded{1024U, 64U, 128U, 2048U, 0U};  // no measured height: none routes
    if (image_packed_schedule(unbounded, true, K, 4096U, wide_image) ||
        strix::core::plan_image_routes<3U>(unbounded, K, 8192U, aligned, kWide, routes, group_admits, image_admits))
        return false;
    std::array<ImageRoute, 2> few{};
    return !strix::core::plan_image_routes<3U>(policy, K, 8192U, call, kWide, few, group_admits, image_admits);
}

// A routed call reorders launches by route: an output that aliases the input, another output or another weight keeps
// the incumbent sequence (review r17: an FMA group 0 and a packed group 1 writing the same output buffer).
static bool check_image_route_order() {
    using strix::core::Bf16RowProjection;
    constexpr unsigned K = 2304U, rows = 4096U;
    const auto at = [](std::uintptr_t address) { return address; };
    const auto f32 = [](std::uintptr_t address) { return reinterpret_cast<float*>(address); };
    const auto w16 = [](std::uintptr_t address) { return reinterpret_cast<const std::uint16_t*>(address); };
    constexpr std::uintptr_t gib = std::uintptr_t{1} << 30U;
    const float* input = f32(at(1U * gib));
    const unsigned widths[4] = {2048U, 128U, 128U, 2048U};
    std::array<Bf16RowProjection, 4> call{};
    for (unsigned p = 0; p < 4U; ++p)
        call[p] = {w16(at((2U + p) * gib) + (p == 0U ? 2U : 0U)), widths[p], f32(at((8U + p) * gib)), false, 0U};
    if (!strix::core::image_routes_order_free(input, K, rows, call)) return false;  // disjoint: routes may reorder
    auto alias = call;
    alias[3].output = alias[0].output;  // FMA-first group 0 and packed group 1 write the same buffer
    if (strix::core::image_routes_order_free(input, K, rows, alias)) return false;
    auto inside = call;
    inside[3].output = alias[0].output + std::size_t{rows} * widths[0] - 1U;  // last float of output 0
    if (strix::core::image_routes_order_free(input, K, rows, inside)) return false;
    auto onto_weights = call;
    onto_weights[1].output = f32(reinterpret_cast<std::uintptr_t>(call[2].weights) + 64U);
    if (strix::core::image_routes_order_free(input, K, rows, onto_weights)) return false;
    auto onto_own_weights = call;
    onto_own_weights[1].output = f32(reinterpret_cast<std::uintptr_t>(call[1].weights));
    if (strix::core::image_routes_order_free(input, K, rows, onto_own_weights, true)) return false;
    auto onto_input = call;
    onto_input[2].output = const_cast<float*>(input) + 16U;
    if (strix::core::image_routes_order_free(input, K, rows, onto_input)) return false;
    auto adjacent = call;  // output 3 starts on the first byte after output 0: still disjoint
    adjacent[3].output = call[0].output + std::size_t{rows} * widths[0];
    if (!strix::core::image_routes_order_free(input, K, rows, adjacent)) return false;
    auto wrapped = call;  // a range past the top of the address space counts as overlapping
    wrapped[1].output = f32(std::numeric_limits<std::uintptr_t>::max() - 64U);
    return !strix::core::image_routes_order_free(input, K, rows, wrapped);
}

static bool check_resident_warp_k() {
    using namespace strix::core::tall;
    for (unsigned blocks = 1U; blocks <= 512U; ++blocks) {
        const auto staged = k_plan(Reduction::warp_chain, blocks * Bf16ExactPlan::block_k, 0U, 1);
        Bf16WarpK fused{blocks};
        for (const int block : staged.blocks)
            if (fused.pop() != static_cast<unsigned>(block)) return false;
        for (unsigned segment = 0U; segment < Bf16ExactPlan::segments; ++segment)
            if (fused.end(segment) != static_cast<unsigned>(staged.ends[segment])) return false;
    }
    return true;
}

static bool check_resident_dense_rows() {
    using strix::profile::all_on::Tier;
    using strix::serve::ResidentAppendKind;
    using strix::serve::ResidentDensePolicy;
    using strix::serve::ResidentDenseRows;
    using strix::serve::ResidentCudaDenseBand;
    constexpr auto exact = ResidentDensePolicy::resolve(Tier::exact, false, true, true);
    constexpr auto off = ResidentDensePolicy::resolve(Tier::fast, false, false, false);
    constexpr auto fast_cuda = ResidentDensePolicy::resolve(Tier::fast, false, true, true);
    constexpr auto cuda32 = ResidentDensePolicy::resolve(Tier::fast, false, true, false, ResidentCudaDenseBand::rows32);
    constexpr auto cuda64 = ResidentDensePolicy::resolve(Tier::fast, false, true, false, ResidentCudaDenseBand::rows33_to64);
    constexpr auto cuda_wide = ResidentDensePolicy::resolve(Tier::turbo, false, true, false, ResidentCudaDenseBand::wide);
    constexpr auto exact_hip = ResidentDensePolicy::resolve(Tier::exact, true, true, true);
    constexpr auto fast_hip = ResidentDensePolicy::resolve(Tier::turbo, true, true, true);
    static constexpr std::array receipts{
        strix::profile::DecodeWidthBand{ResidentDensePolicy::cuda_candidate_identity, "fixture", 64U, 128U, true},
        strix::profile::DecodeWidthBand{ResidentDensePolicy::cuda_candidate_identity, "fixture", 256U, 512U, false},
        strix::profile::DecodeWidthBand{"resident-wide-dense-gemm-candidate@3", "fixture", 512U, 1024U, true},
    };
    constexpr auto default_band = [](Tier tier, bool hip, std::string_view device) {
        return ResidentDensePolicy::resolve(tier, hip, true, false, ResidentCudaDenseBand::automatic, receipts, device);
    };
    constexpr auto qualified = default_band(Tier::fast, false, "fixture");
    static_assert(qualified.cuda_candidate() && qualified.prefers_cuda_tensor(64U) && qualified.prefers_cuda_tensor(128U));
    static_assert(!qualified.prefers_cuda_tensor(63U) && !qualified.prefers_cuda_tensor(129U));
    static_assert(!qualified.prefers_cuda_tensor(256U) && !qualified.prefers_cuda_tensor(1024U));
    static_assert(qualified.graph_width(96U, 128U) == 128U && qualified.graph_width(129U, 256U) == 256U);
    static_assert(qualified.graph_width(63U, 64U) == 63U && qualified.graph_width(128U, 192U) == 128U);
    static_assert(default_band(Tier::turbo, false, "fixture").prefers_cuda_tensor(64U));
    static_assert(!default_band(Tier::fast, false, "unmatched").cuda_candidate());
    static_assert(!default_band(Tier::fast, true, "fixture").cuda_candidate());
    static_assert(!default_band(Tier::exact, false, "fixture").cuda_candidate());
    static_assert(exact.packed_route(ResidentAppendKind::verify, true, 8U, true) == ResidentDenseRows::packed_window);
    static_assert(exact.packed_route(ResidentAppendKind::verify, true, 8U) == ResidentDenseRows::automatic);
    static_assert(exact.packed_route(ResidentAppendKind::verify, false, 8U, true) == ResidentDenseRows::automatic);
    static_assert(exact.packed_route(ResidentAppendKind::verify, true, 1U, true) == ResidentDenseRows::automatic);
    static_assert(exact.packed_route(ResidentAppendKind::decode, true, 8U, true) == ResidentDenseRows::automatic);
    static_assert(exact.packed_route(ResidentAppendKind::decode, true, 32U) == ResidentDenseRows::automatic);
    static_assert(exact.packed_route(ResidentAppendKind::decode, false, 64U) == ResidentDenseRows::automatic);
    static_assert(exact.packed_route(ResidentAppendKind::decode, true, 33U) == ResidentDenseRows::packed);
    static_assert(exact.packed_route(ResidentAppendKind::verify, true, 1024U) == ResidentDenseRows::packed);
    static_assert(exact.packed_route(ResidentAppendKind::prefill, true, 64U) == ResidentDenseRows::packed);
    static_assert(off.packed_route(ResidentAppendKind::verify, true, 64U) == ResidentDenseRows::packed);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::decode, true, 1U) == ResidentDenseRows::automatic);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::decode, true, 31U) == ResidentDenseRows::automatic);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::decode, true, 32U) == ResidentDenseRows::tensor);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::decode, true, 33U) == ResidentDenseRows::tensor);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::verify, true, 64U) == ResidentDenseRows::tensor);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::verify, true, 32U, true) == ResidentDenseRows::packed_window);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::verify, true, 65U) == ResidentDenseRows::tensor);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::decode, true, 1024U) == ResidentDenseRows::tensor);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::verify, true, 1025U) == ResidentDenseRows::packed);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::verify, false, 1024U) == ResidentDenseRows::automatic);
    static_assert(fast_cuda.packed_route(ResidentAppendKind::prefill, true, 64U) == ResidentDenseRows::packed);
    static_assert(exact.graph_width(1U, 64U) == 64U && off.graph_width(32U, 64U) == 64U);
    static_assert(fast_cuda.graph_width(1U, 64U) == 1U && fast_cuda.graph_width(32U, 64U) == 64U);
    static_assert(fast_cuda.graph_width(1U, 0U) == 0U && fast_cuda.graph_width(8U, 16U) == 16U);
    static_assert(fast_cuda.graph_width(33U, 64U) == 64U && fast_hip.graph_width(32U, 64U) == 32U);
    static_assert(!exact.prefers_candidate(64U) && !off.prefers_candidate(64U) && fast_cuda.prefers_candidate(64U));
    static_assert(!exact_hip.prefers_candidate(64U) && !fast_hip.prefers_candidate(32U) && fast_hip.prefers_candidate(33U));
    static_assert(!exact.cuda_candidate() && !fast_hip.cuda_candidate());
    static_assert(!fast_cuda.prefers_cuda_router(31U) && fast_cuda.prefers_cuda_router(32U));
    static_assert(fast_cuda.prefers_cuda_router(64U) && !fast_cuda.prefers_cuda_router(65U));
    static_assert(!fast_hip.prefers_cuda_router(64U) && fast_hip.prefers_candidate(64U));
    static_assert(cuda32.prefers_cuda_tensor(32U) && !cuda32.prefers_cuda_tensor(33U));
    static_assert(!cuda64.prefers_cuda_tensor(32U) && cuda64.prefers_cuda_tensor(64U));
    static_assert(!cuda64.prefers_cuda_tensor(65U) && !cuda_wide.prefers_cuda_tensor(32U));
    static_assert(cuda_wide.prefers_cuda_tensor(33U) && cuda_wide.prefers_cuda_tensor(1024U));
    static_assert(cuda_wide.graph_width(32U, 48U) == 32U && cuda_wide.graph_width(33U, 1024U) == 1024U);
    static_assert(cuda32.graph_width(32U, 64U) == 32U && cuda64.graph_width(32U, 64U) == 32U);
    static_assert(cuda64.graph_width(33U, 128U) == 33U);

    alignas(16) std::array<float, ResidentDensePolicy::wide_rows * 64U> input{};
    alignas(16) std::array<float, ResidentDensePolicy::wide_rows * 32U> output{};
    alignas(16) std::array<std::uint16_t, 64U * 32U + 8U> weights{};
    using strix::core::Bf16RowProjection;
    using strix::core::fma_rows::plan_wide_bf16_verify;
    using strix::core::fma_rows::WideBf16Verify;
    const auto plan = [&](const auto& group, bool candidate) {
        return plan_wide_bf16_verify(input.data(), 64U, 33U, group, 32U, true, true, false, candidate);
    };
    const std::array valid{Bf16RowProjection{weights.data(), 32U, output.data()}};
    const std::array scalar{Bf16RowProjection{weights.data() + 1U, 32U, output.data()}};
    const std::array alias{Bf16RowProjection{weights.data(), 32U, input.data()}};
    using strix::cuda_core::detail::fused_bf16_rows_admitted;
    if (!fused_bf16_rows_admitted({input.data(), 64U, valid}, 1024U) ||
        fused_bf16_rows_admitted({input.data(), 64U, valid}, 1025U) ||
        fused_bf16_rows_admitted({input.data(), 64U, scalar}, 1024U) ||
        fused_bf16_rows_admitted({input.data(), 64U, alias}, 1024U)) return false;
    return plan(valid, false) == WideBf16Verify::tight &&
        plan(valid, true) == WideBf16Verify::automatic &&
        plan(scalar, true) == WideBf16Verify::tight &&
        plan(alias, true) == WideBf16Verify::refused;
}

int main() {
    if (!check_row_chunks() || !check_projection_groups() || !check_cuda_bf16_paths() || !check_hip_few_rows_schedule() ||
        !check_cuda_bf16_fast_terms() || !check_reported_planes() || !check_exact_operand_planes() || !check_image_routes() ||
        !check_image_route_order() || !check_dense_declared() || !check_low_rank_bound() ||
        !check_staged_scan() || !check_hip_compact_bf16() || !check_compact_call_split() ||
        !check_resident_warp_k() || !check_resident_dense_rows()) {
        std::cerr << "Dense row or projection chunk policy failed\n";
        return 1;
    }
    if (!check_hip_wide_row_admission()) {
        std::cerr << "Independent BF16 projection admission failed\n";
        return 1;
    }
    return 0;
}
