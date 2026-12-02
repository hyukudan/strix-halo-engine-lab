#include "cuda/core/mma_tile.cuh"
#include "moe_core/grouped_decode_plan.hpp"
#include "moe_core/microscaled_r1_cuda_plan.hpp"
#include "moe_core/microscaled_r1_pipe_plan.hpp"
#include "moe_core/microscaled_r1.hpp"

#include <array>
#include <cstdint>
#include <iostream>

namespace {

namespace r1 = strix::moe_core::microscaled_r1;

template <class Run, unsigned PairBytes, unsigned ScaleColumns>
constexpr bool coverage(unsigned width) {
    const unsigned full = width / Run::kColumns * Run::kColumns;
    for (unsigned lane = 0; lane < Run::kLanes; ++lane) {
        unsigned next = 2U * lane;
        for (unsigned base = 0; base < full; base += Run::kColumns) {
            for (unsigned stripe = 0; stripe < Run::kPairsPerWord; ++stripe) {
                const unsigned byte = Run::code_lane(stripe, lane) * Run::kWordBytes + Run::code_shift(lane) / 8U;
                const unsigned k = base + 2U * byte / PairBytes;
                const unsigned local_scale = Run::scale_lane(stripe, lane);
                const unsigned word_lane = r1::pipe::ScaleWord::lane(local_scale);
                const unsigned shift = r1::pipe::ScaleWord::shift(local_scale);
                const unsigned scale = base / ScaleColumns + word_lane * r1::pipe::ScaleWord::kBytes + shift / 8U;
                if (k != next || k + 1U >= width || scale != k / ScaleColumns || byte + PairBytes > Run::kRunBytes)
                    return false;
                if (word_lane >= Run::kScales / r1::pipe::ScaleWord::kBytes || shift >= 32U) return false;
                next += Run::kStripeColumns;
            }
        }
        if (next != full + 2U * lane) return false;
        for (unsigned k = full + 2U * lane; k < width; k += Run::kStripeColumns) {
            if (k != next || k + 1U >= width) return false;
            next += Run::kStripeColumns;
        }
        if (next < width) return false;
    }
    return true;
}

constexpr std::uint64_t matrix_bytes(unsigned rows, unsigned width, unsigned values_per_byte, unsigned scale_columns) {
    return std::uint64_t{rows} * (width / values_per_byte + width / scale_columns);
}

constexpr bool expert_tiles() {
    namespace decode = strix::moe_core::grouped_decode;
    constexpr std::array expected{0U, 1U, 2U, 4U, 4U, 8U, 8U, 8U, 8U};
    for (unsigned rows = 0; rows < expected.size(); ++rows)
        if (decode::nvfp4_register_rows(rows) != expected[rows]) return false;
    for (unsigned rows = 9U; rows <= decode::kTileAssignments; ++rows)
        if (decode::nvfp4_register_rows(rows) != 8U) return false;
    return true;
}

constexpr bool packed_tile_budget() {
    namespace decode = strix::moe_core::grouped_decode;
    constexpr std::size_t row_bytes = 528U;
    if (decode::budgeted_tile_rows(64U, row_bytes, 16U * row_bytes - 1U) != 0U ||
        decode::budgeted_tile_rows(64U, row_bytes, 32U * row_bytes - 1U) != 16U ||
        decode::budgeted_tile_rows(64U, row_bytes, 48U * row_bytes - 1U) != 32U ||
        decode::budgeted_tile_rows(64U, row_bytes, 48U * row_bytes) != 48U ||
        decode::budgeted_tile_rows(16U, row_bytes, 48U * row_bytes) != 16U ||
        decode::budgeted_tile_rows(17U, row_bytes, 48U * row_bytes) != 32U ||
        decode::budgeted_tile_rows(0U, row_bytes, 48U * row_bytes) != 0U ||
        decode::budgeted_tile_rows(64U, 0U, 48U * row_bytes) != 0U) return false;

    constexpr std::array counts{33U, 34U, 1U};
    const auto traversals = [&](unsigned cap) {
        unsigned total = 0U;
        for (const unsigned rows : counts) total += decode::slices(rows, cap);
        return total;
    };
    if (traversals(4U) != 19U || traversals(16U) != 7U || traversals(32U) != 5U || traversals(48U) != 3U)
        return false;

    for (unsigned rows = 1U; rows <= 1024U; ++rows) {
        for (const unsigned height : decode::kExpertTileHeights) {
            if (decode::compact_tile_bytes(rows, 8U, 128U, height) > decode::compact_tile_bytes(rows, 8U, 128U))
                return false;
        }
    }
    return true;
}

constexpr bool hip_whole_expert_verify_policy() {
    namespace decode = strix::moe_core::grouped_decode;
    using enum decode::PackedRowsMode;
    using decode::admit_hip_whole_expert_verify;
    for (const unsigned rows : std::array{0U, 1U, 8U, 9U, 16U, 32U, 64U}) {
        if (admit_hip_whole_expert_verify(rows, on, false, on, true) ||
            admit_hip_whole_expert_verify(rows, on, true, on, true) ||
            admit_hip_whole_expert_verify(rows, on, true, on, false)) return false;
    }
    for (const unsigned rows : std::array{2U, 4U, 7U}) {
        if (!admit_hip_whole_expert_verify(rows, automatic, true, automatic, true) ||
            !admit_hip_whole_expert_verify(rows, automatic, true, on, false) ||
            admit_hip_whole_expert_verify(rows, automatic, true, automatic, false) ||
            admit_hip_whole_expert_verify(rows, automatic, false, on, true) ||
            admit_hip_whole_expert_verify(rows, off, true, on, true) ||
            admit_hip_whole_expert_verify(rows, on, true, off, true)) return false;
    }
    for (const unsigned rows : std::array{8U, 9U, 16U, 32U, 64U}) {
        if (!decode::admit_packed_rows(rows, automatic) || !decode::admit_packed_rows(rows, on, true))
            return false;
    }
    return true;
}

} // namespace

int main() {
    static_assert(expert_tiles());
    static_assert(packed_tile_budget());
    static_assert(hip_whole_expert_verify_policy());
    using strix::moe_core::grouped_decode::hip_nvfp4_register_rows;
    static_assert(hip_nvfp4_register_rows(8U, 8U, 128U) == 2U);
    static_assert(hip_nvfp4_register_rows(32U, 8U, 128U) == 2U);
    static_assert(hip_nvfp4_register_rows(64U, 8U, 128U) == 4U);
    static_assert(hip_nvfp4_register_rows(16U, 8U, 128U) == 2U);
    static_assert(hip_nvfp4_register_rows(48U, 6U, 128U) == 4U);

    namespace grouped_decode = strix::moe_core::grouped_decode;
    using enum grouped_decode::PackedRowsMode;
    // HIP automatic keeps the incumbent row launch for narrow verify windows; CUDA admits from 2 rows.
    constexpr bool hip_auto = grouped_decode::narrow_verify_enabled(automatic, true);
    constexpr bool cuda_auto = grouped_decode::narrow_verify_enabled(automatic, false);
    static_assert(!hip_auto && cuda_auto);
    static_assert(!grouped_decode::admit_packed_rows(2U, automatic, hip_auto));
    static_assert(!grouped_decode::admit_packed_rows(7U, automatic, hip_auto));
    static_assert(grouped_decode::admit_packed_rows(8U, automatic, hip_auto));
    static_assert(grouped_decode::admit_packed_rows(2U, automatic, cuda_auto));
    static_assert(grouped_decode::narrow_verify_enabled(on, true));
    static_assert(grouped_decode::narrow_verify_enabled(on, false));
    static_assert(!grouped_decode::narrow_verify_enabled(off, true));
    static_assert(!grouped_decode::narrow_verify_enabled(off, false));
    using Geometry = strix::device::LaunchGeometry;
    static_assert(r1::gate_up_launch(1152U, 8U, 8U) == Geometry{{72, 64, 1}, {256, 1, 1}, 0});
    static_assert(r1::down_combine_launch(2304U, 8U) == Geometry{{576, 8, 1}, {256, 1, 1}, 0});
    static_assert(r1::pipe::gate_up_launch(1152U) == Geometry{{288, 8, 1}, {128, 1, 1}, 0});
    static_assert(r1::pipe::down_combine_launch(2304U) == Geometry{{1152, 1, 1}, {256, 1, 1}, 0});
    static_assert(strix::moe_core::grouped_rows::row_launch(257, 65536) == Geometry{{2, 65535, 1}, {256, 1, 1}, 0});
    namespace mma = strix::cuda::core::mma::microscaled;
    mma::view::Args grouped{};
    grouped.inputs = 2304;
    grouped.outputs = 1152;
    grouped.count = 8;
    grouped.max_tile_rows = 1;
    grouped.schedule = mma::view::Schedule::automatic;
    const auto decode = mma::choose_projection(grouped, true, [] { return 0U; });
    if (decode.kind != mma::ProjectionKind::decode || decode.geometry.blocks[2] != grouped.count) return 2;
    grouped.schedule = mma::view::Schedule::tall;
    const auto tall = mma::choose_projection(grouped, true, [] { return 128U * 1024U; });
    if (tall.kind != mma::ProjectionKind::tall || tall.geometry.blocks[0] != grouped.outputs / mma::tall::kOutputs ||
        tall.geometry.shared_bytes == 0 || tall.geometry == decode.geometry) return 3;
    if (mma::choose_projection(grouped, true, [] { return 0U; }).kind != mma::ProjectionKind::unsupported) return 4;
    using Fp4 = r1::CudaRun<1U, 16U>;
    using Fp8 = r1::CudaRun<2U, 32U>;
    static_assert(Fp4::kRunBytes == 128U && Fp8::kRunBytes == 128U);
    static_assert(Fp4::kColumns == 256U && Fp8::kColumns == 128U);
    static_assert(r1::pipe::gate_blocks(1152U) == 288U && r1::pipe::down_blocks(2304U) == 1152U);
    static_assert(r1::pipe::gate_blocks(17U) == 5U && r1::pipe::down_blocks(17U) == 9U);
    static_assert(matrix_bytes(16U, 2304U, 2U, 16U) == 20736U);
    static_assert(matrix_bytes(8U, 1152U, 2U, 16U) == 5184U);
    static_assert(matrix_bytes(16U, 2304U, 1U, 32U) == 38016U);
    static_assert(matrix_bytes(8U, 1152U, 1U, 32U) == 9504U);
    for (const unsigned width : std::array{16U, 48U, 64U, 112U, 128U, 240U, 256U, 272U, 1152U, 2304U}) {
        if (!coverage<Fp4, 1U, 16U>(width)) return 1;
    }
    for (const unsigned width : std::array{32U, 96U, 128U, 160U, 224U, 256U, 1152U, 2304U}) {
        if (!coverage<Fp8, 2U, 32U>(width)) return 1;
    }
    std::cout << "K3c R1 CUDA lane map and weight bytes: PASS\n";
}
