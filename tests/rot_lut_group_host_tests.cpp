// Exercise the real group dispatcher and shortlist adapter. The two simulated launches
// tag each input row and output column to detect a stale pack or an incorrect stride.
// The device fixtures check the arithmetic independently.
#include "strix/hip_rot_lut_draft_head.hpp"

#include <array>
#include <bit>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
namespace dev = strix::hip_rot_lut;
struct Calls {
    unsigned packs = 0, projections = 0, fail_at = 0, expected_lane_rows = dev::kLaneScheduleRows;
    const std::uint32_t* codes = nullptr;
    const float* scales = nullptr;
    unsigned rows = 0, width = 0;
} calls;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
constexpr unsigned width = 512U;
std::array<std::uint8_t, 16U * strix::weight::rot_lut::Lut6Storage::row_bytes(width)> tiles{};
std::array<float, 16> weights{};
dev::MatrixView matrix(unsigned bits, unsigned rows) {
    return {bits, rows, width, tiles.data(), weights.data()};
}
std::vector<float> inputs(unsigned rows) {
    std::vector<float> x(std::size_t{rows} * width);
    for (unsigned r = 0; r < rows; ++r) {
        x[r * width] = static_cast<float>(1000U * (r + 1U));
        x[(r + 1U) * width - 1U] = static_cast<float>(r + 1U);
    }
    return x;
}
}  // namespace

namespace strix::hip_rot_lut {
std::string_view tensor_schedules_refusal() { return {}; }
hipError_t pack_a8(const float* input, unsigned rows, unsigned columns, std::uint32_t* codes, float* scales,
                   hipStream_t stream) {
    require(stream == &calls && columns == width, "pack stream or width");
    ++calls.packs;
    calls.codes = codes;
    calls.scales = scales;
    calls.rows = rows;
    calls.width = columns;
    for (unsigned r = 0; r < rows; ++r) {
        codes[r] = std::bit_cast<std::uint32_t>(input[r * columns]);
        scales[r] = input[(r + 1U) * columns - 1U];
    }
    return hipSuccess;
}
hipError_t integer(const MatrixView& view, const std::uint32_t* codes, const float* scales, unsigned rows,
                   float* out, hipStream_t stream, unsigned lane_rows) {
    require(stream == &calls && codes == calls.codes && scales == calls.scales && rows == calls.rows &&
            view.columns == calls.width && lane_rows == calls.expected_lane_rows, "consumer pack, shape, stream or schedule");
    if (++calls.projections == calls.fail_at) return hipErrorInvalidValue;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < view.rows; ++c)
            out[r * view.rows + c] = std::bit_cast<float>(codes[r]) + scales[r] + static_cast<float>(10U * view.rows + c);
    return hipSuccess;
}
}  // namespace strix::hip_rot_lut

namespace {
void group() {
    constexpr unsigned rows = 9U, capacity = 4U;
    const auto x = inputs(rows);
    std::array<std::uint32_t, dev::a8_code_words(capacity, width)> codes{};
    std::array<float, dev::a8_scales(capacity, width)> scales{};
    dev::MatrixView views[] = {matrix(4, 5), matrix(6, 3), matrix(4, 7)};
    float out[3][rows * 7U]{};
    const auto launch = [&] {
        return dev::project_integer_group(x.data(), rows, width, codes.data(), scales.data(), capacity, 3U,
            [&](std::size_t i) { return dev::IntegerTarget{&views[i], out[i]}; }, &calls);
    };
    calls = {};
    views[2].columns += 256U;
    require(launch() == hipErrorInvalidValue && !calls.packs && !calls.projections, "validate every target before packing");
    views[2].columns = width;
    require(launch() == hipSuccess && calls.packs == 3U && calls.projections == 9U, "one pack per chunk");
    for (unsigned i = 0; i < 3U; ++i)
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned c = 0; c < views[i].rows; ++c)
                require(out[i][r * views[i].rows + c] == static_cast<float>(1001U * (r + 1U) + 10U * views[i].rows + c),
                        "independent row strides");
    calls = {};
    calls.fail_at = 2U;
    require(launch() == hipErrorInvalidValue && calls.packs == 1U && calls.projections == 2U, "stop on projection error");
    calls = {};
    calls.expected_lane_rows = dev::kMaxRowsValu;
    require(dev::project_integer_group(x.data(), rows, width, codes.data(), scales.data(), capacity, 3U,
        [&](std::size_t i) { return dev::IntegerTarget{&views[i], out[i]}; }, &calls, dev::kMaxRowsValu) == hipSuccess &&
            calls.packs == 3U && calls.projections == 9U,
            "forward custom lane_rows schedule");
}
void shortlist(unsigned bits) {
    using Head = strix::spec::dflash::DraftHead;
    dev::DraftHead head(matrix(bits, 16U), {});
    require(head.reserve_tail(3U, &calls), "reserve tail");
    for (unsigned rows : {1U, 3U, 16U}) {
        const auto x = inputs(rows);
        std::vector<float> prefix(rows * 5U), tail(rows * 3U), fixed_ref(prefix.size()), tail_ref(tail.size());
        calls = {};
        head.Head::score_shortlist(x.data(), rows, 5U, fixed_ref.data(), tail_ref.data(), &calls);
        require(calls.packs == 2U && calls.projections == 2U, "default adapter uses separate scores");
        calls = {};
        static_cast<Head&>(head).score_shortlist(x.data(), rows, 5U, prefix.data(), tail.data(), &calls);
        require(calls.packs == 1U && calls.projections == 2U, "shortlist shares one pack");
        require(prefix == fixed_ref && tail == tail_ref, "prefix and tail match separate scores");
    }
}
}  // namespace

int main() {
    try {
        group();
        shortlist(4U);
        shortlist(6U);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
