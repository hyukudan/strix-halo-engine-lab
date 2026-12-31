#include "core/dense_row_plan.hpp"
#include "core/dense_group_stride.hpp"
#include "core/gemv_rows.hpp"
#include "core/bf16_rows_plan.hpp"
#include "core/residual_mix.hpp"
#include "core/resident_row_plan.hpp"
#include "core/round_store.hpp"
#include "core/tall_k_plan.hpp"
#include "core/weight_certificate.hpp"
#include "cuda/core/dense/bf16_row_abi.hpp"
#include "cuda/core/dense/row_plan.hpp"
#include "strix/serve/resident_arithmetic.hpp"
#include "strix/serve/fixed_weight_image.hpp"
#include "strix/serve/resident_dense_policy.hpp"
#include "strix/serve/resident_lowbit_calibration.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory_resource>
#include <new>
#include <stdexcept>
#include <random>
#include <span>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

static_assert(strix::core::dense_group_stride_fits(4096, 4096, 1));
static_assert(strix::core::dense_group_stride_fits(32768, 4096, 8));
static_assert(strix::core::dense_group_stride_fits(8200, 1024, 8));
static_assert(!strix::core::dense_group_stride_fits(4096, 4096, 8));
static_assert(!strix::core::dense_group_stride_fits(8191, 1024, 8));
static_assert(!strix::core::dense_group_stride_fits(UINT32_MAX, 1U << 31, 2));
static_assert(!strix::core::dense_group_stride_fits(1, 1, 0));
static_assert(!strix::core::dense_group_stride_fits(1, 0, 1));

namespace {

enum class Status { ok, failed };

bool check_mixed_lowbit_shape() {
    using strix::serve::ResidentLowBitShape;
    using strix::session::SlotRows;
    const auto live_rows = [](std::span<const SlotRows> lanes) {
        unsigned rows = 0U;
        for (const auto& lane : lanes) rows += lane.rows;
        return rows;
    };
    const std::array<SlotRows, 7U> ragged{{{0U, 1U}, {2U, 2U}, {4U, 3U}, {5U, 1U}, {6U, 2U}, {7U, 3U}, {8U, 4U}}};
    const std::array<SlotRows, 8U> wide{{{1U, 7U}, {2U, 7U}, {3U, 7U}, {4U, 7U}, {5U, 7U}, {6U, 7U}, {7U, 7U}, {8U, 7U}}};
    const auto seven = ResidentLowBitShape::mixed_pass(ragged, live_rows(ragged), 0U);
    const auto eight = ResidentLowBitShape::mixed_pass(wide, live_rows(wide), 64U);
    const auto eager = ResidentLowBitShape::mixed_pass(wide, live_rows(wide), 0U);
    if (seven.live_lanes == 7U && seven.physical_rows == 16U && eight.live_lanes == 8U && eight.physical_rows == 64U &&
        eager.live_lanes == 8U && eager.physical_rows == 56U) return true;
    std::cerr << "mixed low-bit calibration must use live lane count and executed width\n";
    return false;
}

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

// The 8-row verify (spec K=7) on 40 CUs. The attention-prepare group (q 3072, relative 384, sink 24, gate 3072,
// k/v 1024: 538 blocks at bucket 16, as traced) runs bucket 8 in one row block instead of the 16-row body; a
// 1024-output group runs bucket 4 in two row blocks (weights read twice) instead of bucket 1 in eight. The legacy
// plan is pinned for the A/B.
constexpr bool check_hip_verify_8_rows() {
    using strix::core::dense_linear::plan_bf16_verify_grid;
    constexpr unsigned prep[] = {3072U, 384U, 24U, 3072U, 1024U, 1024U};
    constexpr unsigned narrow[] = {1024U};
    constexpr auto prep_legacy = plan_bf16_verify_grid(prep, 6U, 8U, 40U, false);
    constexpr auto prep_fine = plan_bf16_verify_grid(prep, 6U, 8U, 40U, true);
    constexpr auto narrow_legacy = plan_bf16_verify_grid(narrow, 1U, 8U, 40U, false);
    constexpr auto narrow_fine = plan_bf16_verify_grid(narrow, 1U, 8U, 40U, true);
    return prep_legacy.rows_per_block == 16U && prep_legacy.row_blocks == 1U &&
        prep_fine.rows_per_block == 8U && prep_fine.row_blocks == 1U && prep_fine.reaches_wave_target() &&
        narrow_legacy.rows_per_block == 1U && narrow_legacy.row_blocks == 8U &&
        narrow_fine.rows_per_block == 4U && narrow_fine.row_blocks == 2U && narrow_fine.reaches_wave_target();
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
        check_hip_verify_8_rows() &&
        !sp4_m32_rows(16U, 80U, 40U) && !sp4_m32_rows(17U, 20U, 40U) &&
        sp4_m32_rows(17U, 40U, 40U) && sp4_m32_rows(32U, 40U, 40U) &&
        sp4_m32_rows(33U, 20U, 40U) && sp4_m32_rows(64U, 20U, 40U) &&
        !sp4_m32_rows(64U, 19U, 40U) && !sp4_m32_rows(65U, 80U, 40U) &&
        !sp4_m32_rows(33U, 80U, 0U) && !sp4_m32_rows(32U, 0U, 40U);
}
static_assert(check_hip_verify_row_batches());

// SP4 head row tiles: one M64 block reads each panel once at 33..64 rows (the 200058-output head has 3126 panels),
// M32 at 17..32 rows, M16 at <= 16 or > kWideVerifyRows rows; narrow grids fall back to the M32 / M16 geometry.
constexpr bool check_sp4_head_row_tiles() {
    using strix::core::sp4_head_row_tiles;
    return sp4_head_row_tiles(16U, 3126U, 40U) == 1U && sp4_head_row_tiles(17U, 3126U, 40U) == 2U &&
        sp4_head_row_tiles(32U, 3126U, 40U) == 2U && sp4_head_row_tiles(33U, 3126U, 40U) == 4U &&
        sp4_head_row_tiles(64U, 3126U, 40U) == 4U && sp4_head_row_tiles(65U, 3126U, 40U) == 1U &&
        sp4_head_row_tiles(64U, 40U, 40U) == 4U && sp4_head_row_tiles(64U, 39U, 40U) == 2U &&
        sp4_head_row_tiles(64U, 19U, 40U) == 1U && sp4_head_row_tiles(17U, 39U, 40U) == 1U &&
        sp4_head_row_tiles(64U, 0U, 40U) == 1U && sp4_head_row_tiles(64U, 3126U, 0U) == 1U;
}
static_assert(check_sp4_head_row_tiles());

// Panel-major row grid (STRIX_HIP_DENSE_PANEL_MAJOR): the same cells as the incumbent column-major grid, each owned by
// exactly one workgroup, and the row blocks of one weight panel on consecutive workgroup indices (x fastest).
constexpr bool check_panel_major_row_grid() {
    using strix::core::rows::cell_grid;
    using strix::core::rows::grid_cell;
    constexpr std::uint32_t kColumns = 37U, kRowBlocks = 4U;
    bool seen[kColumns][kRowBlocks]{};
    for (const bool panel_major : {false, true}) {
        for (std::uint32_t c = 0; c < kColumns; ++c)  // index loops: MSVC refuses range-for over a 2-D array in constexpr
            for (std::uint32_t b = 0; b < kRowBlocks; ++b) seen[c][b] = false;
        const auto dims = cell_grid(kColumns, kRowBlocks, panel_major);
        if (std::uint64_t{dims.x} * dims.y != std::uint64_t{kColumns} * kRowBlocks) return false;
        if (panel_major ? (dims.x != kRowBlocks || dims.y != kColumns) : (dims.x != kColumns || dims.y != kRowBlocks))
            return false;
        for (std::uint32_t y = 0; y < dims.y; ++y)
            for (std::uint32_t x = 0; x < dims.x; ++x) {
                const auto cell = grid_cell(x, y, panel_major);
                if (cell.column >= kColumns || cell.row_block >= kRowBlocks || seen[cell.column][cell.row_block])
                    return false;
                seen[cell.column][cell.row_block] = true;
                const auto linear = y * dims.x + x;  // hardware dispatch order
                if (panel_major && (cell.column != linear / kRowBlocks || cell.row_block != linear % kRowBlocks))
                    return false;
                if (!panel_major && (cell.column != linear % kColumns || cell.row_block != linear / kColumns))
                    return false;
            }
        for (std::uint32_t c = 0; c < kColumns; ++c)
            for (std::uint32_t b = 0; b < kRowBlocks; ++b)
                if (!seen[c][b]) return false;
    }
    // The verify planner's wide buckets give more than one row block, the only case the launcher reorders.
    constexpr unsigned qkvr[] = {3072U, 1024U, 1024U, 64U, 384U, 3072U};
    const auto grid = strix::core::dense_linear::plan_bf16_verify_grid(qkvr, 6U, 40U, 40U, false);
    return grid.row_blocks > 1U && grid.rows_per_block * grid.row_blocks >= 40U;
}
static_assert(check_panel_major_row_grid());

// Staged row grid (STRIX_HIP_DENSE_STAGED_ROWS): admitted buckets keep the direct block's output width (same cells),
// fit one LDS buffer and the staged sweep's T; the small buckets keep the direct sweep.
constexpr bool check_staged_row_policy() {
    using namespace strix::core;
    for (unsigned bucket = 1U; bucket <= gemv_rows::max_rows; bucket *= 2U) {
        const auto block_outputs = 4U * dense_linear::tight_output_tile(bucket);
        if (!rows::staged_row_bucket(bucket)) {
            if (bucket >= 8U) return false;
            continue;
        }
        const auto t = rows::staged_outputs_per_wave(block_outputs);
        if ((t != 1U && t != 2U) || t * rows::kStagedRowWaves != block_outputs) return false;
        if (gemv_rows::stage_bytes(bucket, 1U) > gemv_rows::lds_limit / 2U) return false;  // two blocks per CU fit
    }
    return !rows::staged_row_bucket(4U) && !rows::staged_row_bucket(17U) && rows::staged_row_bucket(16U);
}
static_assert(check_staged_row_policy());

// The staged sweep's LDS layout (gemv_rows_staged.inc stage() + the read in[(r * 4 + g) * 32 + lane]) hands every
// (row, chunk, group) exactly the float4 the direct sweep loads (gemv_rows_direct.inc: x[INPUT_ROW(r)][c * 16 + 4 g]),
// dead tail rows aliased to row 0 (dense_linear GEMV_ROWS_INPUT_ROW), every staged slot written by one thread only,
// partial last step included. Same values in the same accumulator order -> same bits.
template <unsigned Rows, unsigned Waves>
bool check_staged_layout(unsigned inputs, unsigned nrows) {
    const unsigned chunks = inputs / 16U, steps = (chunks + 31U) / 32U;
    const auto input_row = [&](unsigned r) { return r != 0U && r >= nrows ? 0U : r; };
    for (unsigned step = 0; step < steps; ++step) {
        // staged[slot] = source element index (row * inputs + column) of its float4, or ~0 when not written.
        std::array<std::size_t, Rows * 4U * 32U> slot{};
        slot.fill(~std::size_t{0});
        for (unsigned thread = 0; thread < Waves * 32U; ++thread)
            for (unsigned i = thread; i < Rows * 128U; i += Waves * 32U) {
                const unsigned r = i / 128U, group = i % 128U, c = step * 32U + group / 4U;
                if (c >= chunks) continue;
                auto& s = slot[(r * 4U + group % 4U) * 32U + group / 4U];
                if (s != ~std::size_t{0}) return false;
                s = std::size_t{input_row(r)} * inputs + std::size_t{c} * 16U + 4U * (group % 4U);
            }
        for (unsigned lane = 0; lane < 32U; ++lane) {
            const unsigned c = step * 32U + lane;
            if (c >= chunks) continue;
            for (unsigned g = 0; g < 4U; ++g)
                for (unsigned r = 0; r < Rows; ++r)
                    if (slot[(r * 4U + g) * 32U + lane] != std::size_t{input_row(r)} * inputs + std::size_t{c} * 16U + 4U * g)
                        return false;
        }
    }
    return true;
}

bool run_staged_layout_checks() {
    using strix::core::rows::kStagedRowWaves;
    // Inkling2-mini K (2304: 144 chunks, last step half full), 3072, a short K and tail buckets of 1..16 live rows.
    for (const unsigned inputs : {2304U, 3072U, 160U})
        for (const unsigned nrows : {1U, 3U, 8U, 16U})
            if (!check_staged_layout<16U, kStagedRowWaves>(inputs, nrows) ||
                !check_staged_layout<8U, kStagedRowWaves>(inputs, nrows < 8U ? nrows : 8U))
                return false;
    return true;
}

constexpr bool check_sp4_cohort_passes() {
    using namespace strix::serve;
    using Kind = ResidentAppendKind;
    using Format = ResidentCompactWeights;
    constexpr auto pass = [](bool compact, Format route, Kind kind, unsigned rows, unsigned width) {
        return resident_compact_weight_pass(compact, true, route, false, kind, rows, width, 16U);
    };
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

// The all-heights image plan (STRIX_HIP_BF16_IMAGE_ALL_ROWS): inside the WMMA groups a projection the image tile
// admits takes it, a pitched whole-tile one the packed schedule, FP32 elsewhere; below min_rows nothing routes; an
// image pass needs pass_columns routed columns, a producer-stored image any; no admitted projection keeps every FP32
// route.
static bool check_image_tile_routes() {
    using strix::core::Bf16RowProjection;
    using strix::core::ImageRoute;
    using strix::core::ImageSource;
    using R = ImageRoute;
    constexpr unsigned K = 2304U, kMin = 65U, kWide = 1U << 20U;
    constexpr std::size_t kPass = 2048U;
    constexpr strix::core::ImageRoutePolicy policy{4096U, 64U, 128U, 2048U, 9216U};  // no shape listed: none measured
    const auto* w = std::bit_cast<const std::uint16_t*>(std::uintptr_t{0x10000U});
    const auto* odd = std::bit_cast<const std::uint16_t*>(std::uintptr_t{0x10008U});
    auto* y = std::bit_cast<float*>(std::uintptr_t{0x20000U});
    const auto image_admits = [](const Bf16RowProjection& p) {
        return p.weights != nullptr && p.contiguous(K) && std::bit_cast<std::uintptr_t>(p.weights) % 16U == 0U;
    };
    const auto group_admits = [](std::span<const Bf16RowProjection> group) {
        return std::all_of(group.begin(), group.end(), [](const Bf16RowProjection& p) {
            return std::bit_cast<std::uintptr_t>(p.weights) % 16U == 0U;
        });
    };
    std::array<ImageRoute, 8> routes{};
    const auto routed = [&](std::initializer_list<R> expect) {
        return std::equal(expect.begin(), expect.end(), routes.begin());
    };
    const auto plan = [&](ImageSource source, unsigned rows, std::span<const Bf16RowProjection> call) {
        routes.fill(R::packed);  // a stale value the plan must overwrite
        return strix::core::plan_image_tile_routes<3U>(policy, source, kMin, kPass, K, rows, call, kWide, routes,
                                                       group_admits, image_admits);
    };
    // [q 3072, relative 384, pitched o-like 2304] (WMMA: image tile, image tile, packed one by one) and [misaligned 128,
    // k 1024] (FMA rows: the whole group FP32).
    const std::array<Bf16RowProjection, 5> call{{{w, 3072U, y, false, 0U}, {w, 384U, y, false, 0U},
        {w, 2304U, y, false, 6400U}, {odd, 128U, y, false, 0U}, {w, 1024U, y, false, 0U}}};
    for (const unsigned rows : {65U, 398U, 934U, 4095U, 9217U, 65535U}) {
        if (!plan(ImageSource::pass, rows, call) ||
            !routed({R::image, R::image, R::packed, R::fp32_rows, R::fp32_rows}) ||
            !plan(ImageSource::producer, rows, call) ||
            !routed({R::image, R::image, R::packed, R::fp32_rows, R::fp32_rows}))
            return false;
    }
    // Below min_rows (the few-rows tile heights) nothing routes.
    for (const unsigned rows : {0U, 1U, 16U, 17U, 64U})
        if (plan(ImageSource::producer, rows, call) || plan(ImageSource::pass, rows, call) ||
            !std::all_of(routes.begin(), routes.begin() + 5, [](R r) { return r == R::fp32_rows; }))
            return false;
    // An image pass below pass_columns keeps the FP32 rows; the producer's image routes the same call.
    const std::array<Bf16RowProjection, 2> narrow{{{w, 1024U, y, false, 0U}, {w, 512U, y, false, 0U}}};
    if (plan(ImageSource::pass, 934U, narrow) || !routed({R::fp32_rows, R::fp32_rows}) ||
        !plan(ImageSource::producer, 934U, narrow) || !routed({R::image, R::image}))
        return false;
    const std::array<Bf16RowProjection, 1> at_bar{{{w, 2048U, y, false, 0U}}};
    if (!plan(ImageSource::pass, 934U, at_bar) || !routed({R::image})) return false;
    // Nothing admitted (pitched and not whole tiles, or a pitch off 16-byte units): false, every route FP32.
    const std::array<Bf16RowProjection, 2> none{{{w, 2300U, y, false, 6400U}, {w, 2304U, y, false, 6408U}}};
    if (plan(ImageSource::producer, 934U, none) || !routed({R::fp32_rows, R::fp32_rows}) ||
        plan(ImageSource::pass, 934U, none) || !routed({R::fp32_rows, R::fp32_rows}))
        return false;
    // Too few routes: refused.
    std::array<ImageRoute, 1> one{};
    return !strix::core::plan_image_tile_routes<3U>(policy, ImageSource::producer, kMin, kPass, K, 934U, call, kWide,
                                                    one, group_admits, image_admits);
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

static bool check_resident_arithmetic() {
    using strix::profile::Name;
    using strix::serve::ResidentAppendKind;
    using strix::serve::ResidentArithmeticPolicy;
    constexpr auto fast_cuda = ResidentArithmeticPolicy::served(Name::fast, false);
    constexpr auto fast_hip = ResidentArithmeticPolicy::served(Name::fast, true);
    constexpr auto exact = ResidentArithmeticPolicy::served(Name::standard, false);
    constexpr auto turbo = ResidentArithmeticPolicy::served(Name::turbo, false);
    static_assert(fast_cuda.mixed_kind(ResidentAppendKind::verify) == ResidentAppendKind::verify);
    static_assert(fast_cuda.mixed_kind(ResidentAppendKind::decode) == ResidentAppendKind::verify);
    static_assert(fast_cuda.mixed_kind(ResidentAppendKind::prefill) == ResidentAppendKind::prefill);
    static_assert(fast_hip.mixed_kind(ResidentAppendKind::decode) == ResidentAppendKind::decode);
    static_assert(exact.mixed_kind(ResidentAppendKind::decode) == ResidentAppendKind::decode);
    // TURBO nests FAST on CUDA: the same fixed mixed-pass kind (ids independent of the live width); HIP TURBO unchanged.
    static_assert(turbo.mixed_kind(ResidentAppendKind::decode) == ResidentAppendKind::verify);
    static_assert(!turbo.width_dependent_mixed_kind() && exact.width_dependent_mixed_kind());
    static_assert(ResidentArithmeticPolicy::served(Name::turbo, true).mixed_kind(ResidentAppendKind::decode) ==
                  ResidentAppendKind::decode);
    static_assert(turbo.cuda_fixed_family() && !turbo.cuda_fast() && !exact.cuda_fixed_family());
    static_assert(fast_cuda.cuda_fast() && !fast_hip.cuda_fast());
    constexpr auto fast_trial = ResidentArithmeticPolicy::served(Name::fast, true, true);
    std::ostringstream receipt;
    if (fast_cuda.allow_width_dependent_trial(false, "fixture", receipt) ||
        !exact.allow_width_dependent_trial(true, "fixture", receipt) ||
        !turbo.allow_width_dependent_trial(true, "fixture", receipt) || !receipt.str().empty())
        return false;
    for (const auto* setting : {"STRIX_MOE_EXPERTS_NVFP4", "STRIX_SP4_SPLIT_K",
             "resident-lowbit-timing", "serve.chunked-prefill",
             "inkling2-mini-prompt-batch@1", "STRIX_HIP_DECODE_WMMA"}) {
        if (fast_hip.allow_width_dependent_trial(true, setting, receipt) ||
            !fast_trial.allow_width_dependent_trial(true, setting, receipt)) return false;
        if (receipt.str().find(std::string("lever=") + setting + " requested=on effective=off") == std::string::npos ||
            receipt.str().find(std::string("lever=") + setting + " requested=on effective=on") == std::string::npos)
            return false;
    }
    static constexpr strix::profile::Lever lever{
        .name = "fixture", .env = "STRIX_FIXTURE_PROMPT", .option = "", .value = {}, .builtin = "0",
        .target = "1", .off = "0", .source = "",
    };
    strix::profile::Entry entry;
    entry.lever = &lever;
    entry.value = "1";
    const auto env = [](const char* key) { return std::string_view(key) == lever.env ? "1" : "other"; };
    const auto fixed = fast_cuda.bind_trial_environment(env, &entry, receipt);
    const auto original = turbo.bind_trial_environment(env, &entry, receipt);
    return fixed && std::string_view((*fixed)("STRIX_FIXTURE_PROMPT")) == "0" &&
           std::string_view((*fixed)("STRIX_FIXTURE_OTHER")) == "other" && !original &&
           receipt.str().find("requires TURBO") != std::string::npos &&
           receipt.str().find("STRIX_FAST_WIDTH_TRIALS=1 overrides") != std::string::npos;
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
    constexpr auto fast_hip = ResidentDensePolicy::resolve(Tier::fast, true, true, true);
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
    // Zero bands (the shape of a profile with no sealed CUDA receipt yet) stay a constant expression and admit no
    // CUDA tensor width; a value-initialized band admits nothing without an explicit trial.
    static constexpr std::array<strix::profile::DecodeWidthBand, 0> no_receipts{};
    static_assert(!ResidentDensePolicy::resolve(Tier::fast, false, true, false, ResidentCudaDenseBand::automatic,
                                                no_receipts, "fixture").cuda_candidate());
    static_assert(!ResidentDensePolicy::resolve(Tier::turbo, false, true, false, ResidentCudaDenseBand::automatic,
                                                no_receipts, "fixture").prefers_cuda_tensor(64U));
    static_assert(!strix::profile::DecodeWidthBand{}.admits(strix::profile::Name::turbo, {}, 0U));
    static_assert(strix::profile::DecodeWidthBand{}.first_lane_count == 0U && !strix::profile::DecodeWidthBand{}.qualified);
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
    static_assert(fast_cuda.graph_width(33U, 64U) == 64U && fast_hip.graph_width(32U, 64U) == 64U);
    static_assert(fast_hip.graph_width(31U, 32U) == 32U);
    static_assert(!exact.prefers_candidate(64U) && !off.prefers_candidate(64U) && fast_cuda.prefers_candidate(64U));
    static_assert(!exact_hip.prefers_candidate(32U) && !exact_hip.prefers_candidate(64U));
    static_assert(fast_hip.prefers_candidate(1U) && fast_hip.prefers_candidate(31U) &&
                  fast_hip.prefers_candidate(32U) && fast_hip.prefers_candidate(33U));
    // Prompt rows: the fixed identity binds every call height (a prompt row's bits never follow the chunk the
    // scheduler cut: tails <= 64, pieces of 1024, rows riding in a mixed pass), with no operand-image route beside it.
    static_assert(!fast_hip.hip_fixed_rows(0U) && fast_hip.hip_fixed_rows(1U) && fast_hip.hip_fixed_rows(16U) &&
                  fast_hip.hip_fixed_rows(17U) && fast_hip.hip_fixed_rows(64U) && fast_hip.hip_fixed_rows(65U) &&
                  fast_hip.hip_fixed_rows(1024U) && fast_hip.hip_fixed_rows(8192U));
    static_assert(!exact_hip.hip_fixed_rows(65U) && !off.hip_fixed_rows(65U) && !fast_cuda.hip_fixed_rows(65U));
    static_assert(!fast_hip.hip_prompt_image_routes() && exact_hip.hip_prompt_image_routes() &&
                  off.hip_prompt_image_routes() && fast_cuda.hip_prompt_image_routes());
    // Decode experts: one-row R1 arithmetic at every width under the fixed identity only.
    static_assert(!fast_hip.hip_grouped_expert_decode() && exact_hip.hip_grouped_expert_decode() &&
                  off.hip_grouped_expert_decode() && fast_cuda.hip_grouped_expert_decode());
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
    const auto plan = [&](const auto& group, unsigned rows) {
        return plan_wide_bf16_verify(input.data(), 64U, rows, group, 32U, true, true, false);
    };
    const std::array valid{Bf16RowProjection{weights.data(), 32U, output.data()}};
    const std::array scalar{Bf16RowProjection{weights.data() + 1U, 32U, output.data()}};
    const std::array alias{Bf16RowProjection{weights.data(), 32U, input.data()}};
    using strix::cuda_core::detail::fused_bf16_rows_admitted;
    if (!fused_bf16_rows_admitted({input.data(), 64U, valid}, 1024U) ||
        fused_bf16_rows_admitted({input.data(), 64U, valid}, 1025U) ||
        fused_bf16_rows_admitted({input.data(), 64U, scalar}, 1024U) ||
        fused_bf16_rows_admitted({input.data(), 64U, alias}, 1024U)) return false;
    auto bound = fast_hip;
    std::ostringstream receipt;
    bound.bind_arithmetic(strix::serve::ResidentArithmeticPolicy::served(strix::profile::Name::fast, true), receipt);
    if (!bound.hip_fixed_wmma() || !receipt.str().empty() || bound.candidate_name() !=
        std::string_view{"resident-hip-dense-gemm-candidate@5"}) return false;
    using strix::core::fma_rows::bf16_fixed_wmma_group_admitted;
    for (unsigned rows = 1U; rows <= 64U; ++rows) {
        if (bound.graph_width(rows, 64U) != 64U || !bound.prefers_candidate(rows) ||
            !bf16_fixed_wmma_group_admitted(input.data(), 64U, rows, valid, 32U) ||
            bf16_fixed_wmma_group_admitted(input.data() + 1U, 64U, rows, valid, 32U) ||
            bf16_fixed_wmma_group_admitted(input.data(), 64U, rows, scalar, 32U) ||
            bf16_fixed_wmma_group_admitted(input.data(), 64U, rows, alias, 32U))
            return false;
    }
    return plan(valid, 1U) == WideBf16Verify::automatic &&
        plan(valid, 32U) == WideBf16Verify::tight && plan(scalar, 64U) == WideBf16Verify::tight &&
        plan(alias, 64U) == WideBf16Verify::refused;
}

// The fixed WMMA identity's placements, the controller kept fused-tight on packed decode, the fallback
// receipt and the SP4 head-only fixed-image gate.
static bool check_fixed_wmma_bindings() {
    using strix::core::fma_rows::Bf16FixedPlacement;
    using strix::core::fma_rows::bf16_fixed_placement;
    using strix::serve::ResidentDensePolicy;
    namespace tile = strix::core::f16_tile_gemm;
    static_assert(tile::Bf16Rows32Shape::rows == 32U && tile::Bf16Rows32Shape::panel == tile::kBN / 2U);
    static_assert(tile::Bf16Rows32Shape::threads / 2U == tile::Bf16Rows32Shape::rows);  // one A row per thread pair
    static_assert(tile::Bf16Rows32Shape::panel == tile::Bf16FewRowsShape::panel &&
                  tile::Bf16Rows32Shape::col_tiles == tile::Bf16FewRowsShape::col_tiles &&
                  tile::Bf16Rows32Shape::row_tiles == tile::Bf16FewRowsShape::row_tiles);
    for (unsigned rows = 1U; rows <= 65U; ++rows) {
        for (const bool rows32 : {false, true}) {
            const auto want = rows <= 16U ? Bf16FixedPlacement::short_rows :
                rows <= 32U && rows32 ? Bf16FixedPlacement::rows32 :
                rows <= 64U ? Bf16FixedPlacement::few_rows : Bf16FixedPlacement::tile;
            if (bf16_fixed_placement(rows, rows32) != want || bf16_fixed_placement(rows, rows32, false) != want) {
                std::cerr << "fixed placement rows " << rows << " rows32 " << rows32 << '\n';
                return false;
            }
            // Register-direct switch ON: one placement for every launch of 1..64 rows (live width cannot move a
            // row between kernels), the 128-row tile above.
            const auto want_register = rows <= 64U ? Bf16FixedPlacement::register_rows : Bf16FixedPlacement::tile;
            if (bf16_fixed_placement(rows, rows32, true) != want_register) {
                std::cerr << "fixed register placement rows " << rows << " rows32 " << rows32 << '\n';
                return false;
            }
        }
    }
    static_assert(tile::Bf16RegisterRowsShape::rows == tile::Bf16FewRowsShape::rows &&
                  tile::Bf16RegisterRowsShape::panel == tile::kBN / 2U &&
                  tile::Bf16RegisterRowsShape::threads == 32U * tile::Bf16RegisterRowsShape::waves &&
                  tile::Bf16RegisterRowsShape::stage_k == 16U * tile::Bf16RegisterRowsShape::units &&
                  // LDS A double buffer of the 64-row form fits the 64 KiB workgroup budget
                  2U * tile::Bf16RegisterRowsShape::rows * tile::Bf16RegisterRowsShape::pitch * 4U <= 65536U &&
                  // the pad keeps 16 fragment rows on distinct 4-dword bank groups
                  tile::Bf16RegisterRowsShape::pitch % 8U == 4U);
    static_assert(tile::Bf16RegisterRowsShape::panel ==
                  16U * tile::Bf16RegisterRowsShape::wave_col_tiles * tile::Bf16RegisterRowsShape::waves);
    if (::strix::levers::raw("STRIX_HIP_BF16_FIXED_REGISTER") == nullptr &&
        strix::core::fma_rows::bf16_fixed_register_enabled()) {
        std::cerr << "STRIX_HIP_BF16_FIXED_REGISTER default must be OFF\n";
        return false;
    }
    // Packed decode: fused tight controller at every row count of the cohort table, the fixed identity included.
    constexpr auto fixed = ResidentDensePolicy::resolve(strix::profile::all_on::Tier::fast, true, true, true);
    static_assert(fixed.hip_fixed_wmma());
    // Fused router + top-k: tight sweep only. Candidate on -> declined, so the fused and unfused settings launch
    // the same fixed WMMA router (ids equal); candidate off -> fused tight sweep == separate tight rows.
    static_assert(!fixed.hip_fused_router());
    static_assert(ResidentDensePolicy::resolve(strix::profile::all_on::Tier::fast, true, true, false).hip_fused_router());
    static_assert(ResidentDensePolicy::resolve(strix::profile::all_on::Tier::exact, true, false, false).hip_fused_router());
    static_assert(ResidentDensePolicy{}.hip_fused_router());
    for (const bool candidate : {false, true}) {
        const auto policy = ResidentDensePolicy::resolve(strix::profile::all_on::Tier::fast, true, true, candidate);
        // Router arithmetic chosen with fusion requested vs not: fused runs the tight sweep only when admitted.
        const bool fused_tight = policy.hip_fused_router() || !policy.hip_fixed_wmma();
        const bool unfused_tight = !policy.hip_fixed_wmma();
        if (fused_tight != unfused_tight || policy.hip_fused_router() == candidate) {
            std::cerr << "fused router arithmetic differs from the separate router, candidate=" << candidate << '\n';
            return false;
        }
    }
    static_assert(!ResidentDensePolicy::hip_controller_tiled(true) && ResidentDensePolicy::hip_controller_tiled(false));
    static_assert(ResidentDensePolicy::hip_controller_fused_rows(true, 16U) == strix::exec::kCohortTableMaxRows);
    static_assert(ResidentDensePolicy::hip_controller_fused_rows(false, 16U) == 16U);
    for (unsigned rows = 1U; rows <= strix::exec::kCohortTableMaxRows; ++rows)
        if (rows > ResidentDensePolicy::hip_controller_fused_rows(true, 16U)) return false;
    // Fallback receipt: one line at the first refusal, every refusal counted.
    auto& fallbacks = strix::core::fma_rows::bf16_fixed_fallbacks();
    const auto before = fallbacks.count.load();
    std::ostringstream receipt;
    strix::core::fma_rows::note_bf16_fixed_fallback(fixed.candidate_name(), 64U, 7U, 2U, receipt);
    strix::core::fma_rows::note_bf16_fixed_fallback(fixed.candidate_name(), 64U, 9U, 1U, receipt);
    if (receipt.str() != "strix-hip-dense-fixed-fallback/v1 identity=resident-hip-dense-gemm-candidate@5 width=64 "
                         "rows=7 projections=2 route=incumbent\n" || fallbacks.count.load() != before + 2U) {
        std::cerr << "fixed fallback receipt: " << receipt.str();
        return false;
    }
    // SP4 head-only fixed image: only the HIP decode-only calibrated SP4T head over BF16 attention and gates, and
    // only when requested.
    using strix::serve::FixedWeightImagePack;
    constexpr FixedWeightImagePack head_only{true, true, true, true, true, true};
    static_assert(head_only.binds(true) && !head_only.binds(false));
    static_assert(!FixedWeightImagePack{false, true, true, true, true, true}.binds(true));
    static_assert(!FixedWeightImagePack{true, false, true, true, true, true}.binds(true));
    static_assert(!FixedWeightImagePack{true, true, false, true, true, true}.binds(true));
    static_assert(!FixedWeightImagePack{true, true, true, false, true, true}.binds(true));
    static_assert(!FixedWeightImagePack{true, true, true, true, false, true}.binds(true));
    static_assert(!FixedWeightImagePack{true, true, true, true, true, false}.binds(true));
    return !strix::serve::fixed_weight_image_requested() ||
        std::string_view{strix::serve::kFixedWeightImageControl} == "STRIX_SERVE_SP4_HEAD_FIXED_IMAGE";
}

// Wide verify dense bit (STRIX_HIP_WIDE_VERIFY_FIXED_WMMA): OFF leaves every dense placement as today; ON moves only
// verify passes wider than the tight rows to the fixed WMMA placement and never flips the candidate (attention
// partition and other width-dependent routes); EXACT and CUDA refuse it.
bool check_hip_wide_verify_dense() {
    using strix::serve::ResidentDensePolicy;
    using Tier = strix::profile::all_on::Tier;
    if (std::getenv(ResidentDensePolicy::wide_verify_control) == nullptr &&
        ResidentDensePolicy::from_env(Tier::fast, true).wide_fixed_wmma) {
        std::cerr << "STRIX_HIP_WIDE_VERIFY_FIXED_WMMA default must be OFF\n";
        return false;
    }
    for (const bool candidate : {false, true}) {
        const auto base = ResidentDensePolicy::resolve(Tier::fast, true, false, candidate);
        const auto off = base.with_wide_verify(Tier::fast, false);
        for (const auto tier : {Tier::fast, Tier::turbo}) {
            const auto on = base.with_wide_verify(tier, true);
            if (!on.wide_fixed_wmma || on.candidate != base.candidate || on.hip_fixed_wmma() != base.hip_fixed_wmma() ||
                on.candidate_name() != base.candidate_name()) return false;
            for (const bool verify : {false, true})
                for (unsigned rows = 1U; rows <= strix::exec::kCohortTableMaxRows; ++rows) {
                    const auto pass = on.for_dense_pass(verify);
                    const bool want = candidate || (verify && rows > strix::core::gemv_rows::max_rows);
                    if (pass.hip_dense_fixed_wmma(rows) != want ||
                        off.for_dense_pass(verify).hip_dense_fixed_wmma(rows) != base.hip_fixed_wmma() ||
                        pass.prefers_candidate(rows) != base.prefers_candidate(rows) ||
                        pass.graph_width(rows, 64U) != base.graph_width(rows, 64U)) return false;
                }
        }
        if (base.with_wide_verify(Tier::exact, true).wide_fixed_wmma) return false;
    }
    const auto cuda = ResidentDensePolicy::resolve(Tier::fast, false, true, false).with_wide_verify(Tier::fast, true);
    return !cuda.wide_fixed_wmma && !cuda.hip_dense_fixed_wmma(40U);
}

// Weight-resident BF16 row sweep (dense_linear::bf16_resident_rows_kernel): admission, stage layout and the per-(output,
// row, lane) chain. The host emulates both loop nests with std::fma (the device contracts acc + w * x the same way in
// both bodies) and compares bits: the incumbent tight chain against the resident sweep (weights per lane class held
// across all rows, rows through the stage layout in passes of kResidentStageRows rows, dead rows aliased to row 0).
static bool check_resident_row_sweep() {
    namespace rows = strix::core::rows;
    namespace dl = strix::core::dense_linear;
    static_assert(rows::kResidentBlockOutputs == 4U * dl::tight_output_tile(16U), "same column blocks as the 16-row tile");
    static_assert(rows::resident_chunks_per_lane(2304U) == 5U && rows::resident_chunks_per_lane(3072U) == 6U);
    static_assert(rows::resident_rows_admitted(2304U, 17U, 538U, 40U) && rows::resident_rows_admitted(3072U, 64U, 144U, 40U));
    static_assert(!rows::resident_rows_admitted(2304U, 16U, 538U, 40U));  // one bucket: nothing to save
    static_assert(!rows::resident_rows_admitted(3088U, 64U, 538U, 40U));  // 7 chunks per lane
    static_assert(!rows::resident_rows_admitted(2312U, 64U, 538U, 40U));  // K % 16
    static_assert(!rows::resident_rows_admitted(2304U, 64U, 64U, 40U));   // under-fills 40 units
    static_assert(rows::weight_passes(true, rows::RowGrid{16U, 4U, 2152U, 160U}) == 1U &&
                  rows::weight_passes(false, rows::RowGrid{16U, 4U, 2152U, 160U}) == 4U);
    {
        constexpr unsigned qkv[3]{3072U, 1024U, 1024U}, o[1]{2304U}, small[1]{1024U};
        static_assert(dl::bf16_resident_rows_admitted(qkv, 3U, 2304U, 32U, 40U));
        static_assert(dl::bf16_resident_rows_admitted(o, 1U, 3072U, 64U, 40U));
        static_assert(!dl::bf16_resident_rows_admitted(small, 1U, 2304U, 64U, 40U));
        static_assert(!dl::bf16_resident_rows_admitted(qkv, 3U, 2304U, strix::exec::kCohortTableMaxRows + 1U, 40U));
    }
    // Stage layout: every (row, part, chunk) float4 of a stage is written exactly once by its slot.
    {
        std::array<int, rows::kResidentStageFloat4> hits{};
        for (unsigned j = 0; j < rows::kResidentStageSlots; ++j) {
            const auto slot = rows::resident_stage_slot(j);
            if (slot.row >= rows::kResidentStageRows || slot.chunk >= 32U) return false;
            for (unsigned g = 0; g < 4U; ++g) ++hits[rows::resident_stage_index(slot.row, g, slot.chunk)];
        }
        if (std::ranges::any_of(hits, [](int h) { return h != 1; })) return false;
    }
    const auto bits = [](float v) { return std::bit_cast<std::uint32_t>(v); };
    const auto bf16 = [](float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16U); };
    const auto widen = [](std::uint16_t h) { return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U); };
    for (const unsigned inputs : {160U, 2304U, 3072U}) {
        const unsigned outputs = 37U, chunks = inputs / 16U, steps = (chunks + 31U) / 32U;
        for (const unsigned live : {17U, 24U, 33U, 64U, 70U}) {
            std::vector<std::uint16_t> w(std::size_t{outputs} * inputs);
            std::vector<float> x(std::size_t{live} * inputs);
            std::uint32_t seed = 12345U + inputs + live;
            const auto next = [&seed] {
                seed = seed * 1664525U + 1013904223U;
                return static_cast<float>(static_cast<int>(seed >> 8U) % 2001 - 1000) / 337.0F;
            };
            for (auto& v : w) v = bf16(next());
            for (auto& v : x) v = next() * 1.0e-3F + next();
            const auto weight = [&](unsigned o, unsigned e) { return widen(w[std::size_t(o) * inputs + e]); };
            // Incumbent tight chain (gemv_rows_direct.inc): lane l, chunks l, l+32, ... ascending, elements ascending.
            const auto direct = [&](unsigned o, unsigned row, unsigned lane) {
                float acc = 0.0F;
                for (unsigned c = lane; c < chunks; c += 32U)
                    for (unsigned e = 0; e < 16U; ++e)
                        acc = std::fma(weight(o, c * 16U + e), x[std::size_t(row) * inputs + c * 16U + e], acc);
                return acc;
            };
            // Resident sweep: per pass, per step: stage (slot j = thread j), then lanes read the stage layout.
            std::vector<float> partial(std::size_t{outputs} * live * 32U, 0.0F);
            std::vector<float> lds(std::size_t{rows::kResidentStageFloat4} * 4U, 0.0F);
            const unsigned passes = (live + rows::kResidentStageRows - 1U) / rows::kResidentStageRows;
            for (unsigned pass = 0; pass < passes; ++pass)
                for (unsigned s = 0; s < steps; ++s) {
                    for (unsigned j = 0; j < rows::kResidentStageSlots; ++j) {
                        const auto slot = rows::resident_stage_slot(j);
                        const unsigned c = s * 32U + slot.chunk, r = pass * rows::kResidentStageRows + slot.row;
                        if (c >= chunks) continue;
                        for (unsigned g = 0; g < 4U; ++g)
                            for (unsigned q = 0; q < 4U; ++q)
                                lds[std::size_t{rows::resident_stage_index(slot.row, g, slot.chunk)} * 4U + q] =
                                    x[std::size_t(r < live ? r : 0U) * inputs + c * 16U + 4U * g + q];
                    }
                    for (unsigned o = 0; o < outputs; ++o)
                        for (unsigned lane = 0; lane < 32U; ++lane) {
                            const unsigned c = s * 32U + lane;
                            if (c >= chunks) continue;
                            for (unsigned g = 0; g < 4U; ++g)
                                for (unsigned k = 0; k < 4U; ++k)
                                    for (unsigned r = 0; r < rows::kResidentStageRows; ++r) {
                                        const unsigned row = pass * rows::kResidentStageRows + r;
                                        if (row >= live) continue;
                                        auto& acc = partial[(std::size_t(o) * live + row) * 32U + lane];
                                        acc = std::fma(weight(o, c * 16U + 4U * g + k),
                                                       lds[std::size_t{rows::resident_stage_index(r, g, lane)} * 4U + k], acc);
                                    }
                        }
                }
            for (unsigned o = 0; o < outputs; ++o)
                for (unsigned row = 0; row < live; ++row)
                    for (unsigned lane = 0; lane < 32U; ++lane)
                        if (bits(direct(o, row, lane)) != bits(partial[(std::size_t(o) * live + row) * 32U + lane])) {
                            std::cerr << "resident chain differs K " << inputs << " rows " << live << " o " << o
                                      << " row " << row << " lane " << lane << "\n";
                            return false;
                        }
        }
    }
    return true;
}

// Streamed ring schedule (dense_linear::bf16_streamed_rows_sweep) and the per-shape wide planner. The host replays the
// kernel's event order literally with tags: weight ring slots hold a global step, activation sets and LDS buffers hold a
// stage; every FMA reads the weight / activation its tag names. A wrong slot, set, buffer or stage order therefore
// changes the bits against the incumbent tight chain (or trips the tag checks).
static bool check_streamed_row_sweep() {
    namespace rows = strix::core::rows;
    static_assert(rows::kStreamGroupRows == 32U && rows::kStreamGroupPasses % 2U == 0U && rows::kStreamRingDepth == 2U);
    static_assert(rows::stream_groups(17U) == 1U && rows::stream_groups(32U) == 1U && rows::stream_groups(33U) == 2U &&
                  rows::stream_groups(64U) == 2U && rows::stream_groups(70U) == 3U);
    static_assert(rows::stream_group_passes(17U, 0U) == 3U && rows::stream_group_passes(64U, 1U) == 4U &&
                  rows::stream_group_passes(40U, 1U) == 1U);
    // Planner: Inkling verify groups on 40 units (gfx1151), last-level cache 32 MiB.
    {
        constexpr std::uint64_t mib = 1ULL << 20U;
        constexpr rows::WideShape qkv{8608ULL * 4608U, 2304U, 32U, 538U, 40U, 2U, 32U * mib, true};
        constexpr rows::WideShape kv{6560ULL * 4608U, 2304U, 32U, 410U, 40U, 2U, 32U * mib, true};
        constexpr rows::WideShape o{2304ULL * 6144U, 3072U, 64U, 144U, 40U, 4U, 32U * mib, true};
        auto qkv16 = qkv;
        qkv16.row_blocks = 16U;
        qkv16.rows = 256U;
        using S = rows::WideSchedule;
        static_assert(rows::wide_dense_schedule(qkv, 0U, false) == S::row_grid);
        static_assert(rows::wide_dense_schedule(qkv, 0U, true) == S::panel_major);  // 39.7 MB > 32 MiB, 2 blocks
        static_assert(rows::wide_dense_schedule(kv, 0U, true) == S::row_grid);      // 30.2 MB fits the MALL
        static_assert(rows::wide_dense_schedule(o, 0U, true) == S::row_grid);       // 14.2 MB
        if (rows::wide_dense_schedule(qkv16, 0U, true) != S::row_grid) return false;  // 16 blocks: 3.5x slower measured
        static_assert(rows::wide_dense_schedule(qkv, 1U, true) == S::resident);
        static_assert(rows::wide_dense_schedule(qkv, 2U, true) == S::streamed);
        static_assert(rows::wide_dense_schedule(o, 2U, false) == S::streamed);
        constexpr rows::WideShape c8{8608ULL * 4608U, 2304U, 16U, 538U, 40U, 1U, 32U * mib, true};
        static_assert(rows::wide_dense_schedule(c8, 2U, true) == S::row_grid);  // <= 16 rows: one bucket, nothing to do
        constexpr rows::WideShape mixed{8608ULL * 4608U, 2304U, 32U, 538U, 40U, 2U, 32U * mib, false};
        static_assert(rows::wide_dense_schedule(mixed, 2U, false) == S::row_grid);
        static_assert(rows::wide_dense_schedule(rows::WideShape{8608ULL * 4608U, 3088U, 32U, 538U, 40U, 2U, 32U * mib, true},
                                                2U, false) == S::row_grid);  // 7 chunks per lane
        const rows::RowGrid g4{16U, 4U, 2152U, 0U};
        if (rows::weight_passes(S::row_grid, g4, 64U) != 4U || rows::weight_passes(S::resident, g4, 64U) != 1U ||
            rows::weight_passes(S::streamed, g4, 64U) != 2U || rows::weight_passes(S::panel_major, g4, 64U) != 1U)
            return false;
    }
    const auto bits = [](float v) { return std::bit_cast<std::uint32_t>(v); };
    const auto bf16 = [](float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16U); };
    const auto widen = [](std::uint16_t h) { return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U); };
    constexpr unsigned GP = rows::kStreamGroupPasses, R = rows::kResidentStageRows;
    for (const unsigned inputs : {160U, 1024U, 2304U, 3072U}) {
        const unsigned outputs = 21U, chunks = inputs / 16U, steps = (chunks + 31U) / 32U;
        for (const unsigned live : {17U, 24U, 32U, 33U, 40U, 64U, 70U, 96U}) {
            std::vector<std::uint16_t> w(std::size_t{outputs} * inputs);
            std::vector<float> x(std::size_t{live} * inputs);
            std::uint32_t seed = 777U + inputs * 3U + live;
            const auto next = [&seed] {
                seed = seed * 1664525U + 1013904223U;
                return static_cast<float>(static_cast<int>(seed >> 8U) % 2001 - 1000) / 337.0F;
            };
            for (auto& v : w) v = bf16(next());
            for (auto& v : x) v = next() * 1.0e-3F + next();
            const auto weight = [&](unsigned o, unsigned e) { return widen(w[std::size_t(o) * inputs + e]); };
            const auto direct = [&](unsigned o, unsigned row, unsigned lane) {
                float acc = 0.0F;
                for (unsigned c = lane; c < chunks; c += 32U)
                    for (unsigned e = 0; e < 16U; ++e)
                        acc = std::fma(weight(o, c * 16U + e), x[std::size_t(row) * inputs + c * 16U + e], acc);
                return acc;
            };
            const unsigned groups = rows::stream_groups(live);
            const auto is_live = [&](rows::StreamStage st) { return rows::stream_stage_live(st, live); };
            // Tags: ring slot -> global step (-1 empty / consumed); set / buffer -> stage (valid = holds data).
            long ring[2]{-1, -1};
            rows::StreamStage set[2]{}, buffer[2]{};
            const auto fetch = [&](unsigned s, rows::StreamStage st) {
                if (set[s].valid) throw std::logic_error("activation set refetched before its commit");
                set[s] = is_live(st) ? st : rows::StreamStage{};
            };
            const auto commit = [&](unsigned s) {
                if (set[s].valid) buffer[s] = set[s];
                set[s] = {};
            };
            const auto refill = [&](unsigned slot, long global_step) {
                if (ring[slot] != -1) throw std::logic_error("ring slot refilled while live");
                ring[slot] = global_step;
            };
            std::vector<float> out(std::size_t{outputs} * live * 32U, 0.0F);
            std::size_t live_stages = 0;
            try {
                const rows::StreamStage s0{0U, 0U, 0U, true};
                fetch(0U, s0);
                refill(0U, 0);
                fetch(1U, rows::stream_next(s0, live, steps));
                commit(0U);
                for (unsigned g = 0; g < groups; ++g) {
                    const unsigned parity = (g * steps) % 2U;
                    std::vector<float> acc(std::size_t{outputs} * GP * R * 32U, 0.0F);
                    for (unsigned s = 0; s < steps; ++s)
                        for (unsigned q = 0; q < GP; ++q) {
                            const rows::StreamStage at{g, s, q, true};
                            const auto n1 = rows::stream_next(at, live, steps);
                            const auto n2 = n1.valid ? rows::stream_next(n1, live, steps) : rows::StreamStage{};
                            fetch(q % 2U, n2);
                            if (q == 0U) {
                                const unsigned slot = (parity + s + 1U) % 2U;
                                if (s + 1U < steps) refill(slot, long(g) * steps + s + 1U);
                                else if (g + 1U < groups) refill(slot, long(g + 1U) * steps);
                            }
                            const unsigned use = (parity + s) % 2U;
                            if ((g * GP + q) * R < live) {
                                ++live_stages;
                                const auto& b = buffer[q % 2U];
                                if (!b.valid || b.group != g || b.step != s || b.pass != q)
                                    throw std::logic_error("LDS buffer holds another stage");
                                if (ring[use] != long(g) * steps + s) throw std::logic_error("ring slot holds another step");
                                const unsigned ws = static_cast<unsigned>(ring[use] % long(steps));
                                for (unsigned o = 0; o < outputs; ++o)
                                    for (unsigned lane = 0; lane < 32U; ++lane) {
                                        const unsigned c = ws * 32U + lane, xc = b.step * 32U + lane;
                                        if (c >= chunks) continue;
                                        for (unsigned e = 0; e < 16U; ++e)
                                            for (unsigned r = 0; r < R; ++r) {
                                                const unsigned row = (b.group * GP + b.pass) * R + r;
                                                auto& a = acc[((std::size_t(o) * GP * R) + q * R + r) * 32U + lane];
                                                a = std::fma(weight(o, c * 16U + e),
                                                             x[std::size_t(row < live ? row : 0U) * inputs + xc * 16U + e], a);
                                            }
                                    }
                            }
                            if (q + 1U == GP) ring[use] = -1;  // step s's last pass consumed its slot
                            commit((q + 1U) % 2U);
                        }
                    for (unsigned o = 0; o < outputs; ++o)
                        for (unsigned rr = 0; rr < GP * R; ++rr) {
                            const unsigned row = g * GP * R + rr;
                            if (row >= live) continue;
                            for (unsigned lane = 0; lane < 32U; ++lane)
                                out[(std::size_t(o) * live + row) * 32U + lane] =
                                    acc[((std::size_t(o) * GP * R) + rr) * 32U + lane];
                        }
                }
                if (ring[0] != -1 || ring[1] != -1 || set[0].valid || set[1].valid)
                    throw std::logic_error("work left in flight after the last stage");
            } catch (const std::logic_error& e) {
                std::cerr << "streamed schedule K " << inputs << " rows " << live << ": " << e.what() << "\n";
                return false;
            }
            std::size_t expected = 0;
            for (unsigned g = 0; g < groups; ++g) expected += std::size_t{steps} * rows::stream_group_passes(live, g);
            if (live_stages != expected) {
                std::cerr << "streamed schedule K " << inputs << " rows " << live << ": live stages " << live_stages
                          << " != " << expected << "\n";
                return false;
            }
            for (unsigned o = 0; o < outputs; ++o)
                for (unsigned row = 0; row < live; ++row)
                    for (unsigned lane = 0; lane < 32U; ++lane)
                        if (bits(direct(o, row, lane)) != bits(out[(std::size_t(o) * live + row) * 32U + lane])) {
                            std::cerr << "streamed chain differs K " << inputs << " rows " << live << " o " << o
                                      << " row " << row << " lane " << lane << "\n";
                            return false;
                        }
        }
    }
    // Panel-major cell order: a bijection on (column, row block) cells.
    for (const auto& [columns, blocks] : {std::pair{538U, 2U}, std::pair{144U, 4U}, std::pair{7U, 3U}}) {
        std::vector<int> hits(std::size_t{columns} * blocks, 0);
        for (unsigned bx = 0; bx < blocks; ++bx)
            for (unsigned by = 0; by < columns; ++by) {
                const auto cell = rows::grid_cell(bx, by, true);
                if (cell.column >= columns || cell.row_block >= blocks) return false;
                ++hits[std::size_t{cell.column} * blocks + cell.row_block];
            }
        if (std::ranges::any_of(hits, [](int h) { return h != 1; })) return false;
        if (rows::grid_cell(3U, 1U, false).column != 3U || rows::grid_cell(3U, 1U, false).row_block != 1U) return false;
    }
    return true;
}

int main() {
    if (!check_streamed_row_sweep()) {
        std::cerr << "Streamed BF16 row sweep / wide planner failed\n";
        return 1;
    }
    if (!check_resident_row_sweep()) {
        std::cerr << "Weight-resident BF16 row sweep failed\n";
        return 1;
    }
    if (!check_fixed_wmma_bindings()) {
        std::cerr << "Fixed WMMA bindings failed\n";
        return 1;
    }
    if (!run_staged_layout_checks()) {
        std::cerr << "Staged row-grid layout failed\n";
        return 1;
    }
    if (!check_row_chunks() || !check_projection_groups() || !check_cuda_bf16_paths() || !check_hip_few_rows_schedule() ||
        !check_cuda_bf16_fast_terms() || !check_reported_planes() || !check_exact_operand_planes() || !check_image_routes() || !check_image_tile_routes() ||
        !check_image_route_order() || !check_dense_declared() || !check_low_rank_bound() ||
        !check_staged_scan() || !check_hip_compact_bf16() || !check_compact_call_split() ||
        !check_resident_warp_k() || !check_resident_dense_rows() || !check_mixed_lowbit_shape() ||
        !check_resident_arithmetic() || !check_hip_wide_verify_dense()) {
        std::cerr << "Dense row or projection chunk policy failed\n";
        return 1;
    }
    if (!check_hip_wide_row_admission()) {
        std::cerr << "Independent BF16 projection admission failed\n";
        return 1;
    }
    return 0;
}
