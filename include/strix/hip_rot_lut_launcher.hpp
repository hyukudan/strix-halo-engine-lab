#pragma once
// Device dispatch of rot-lut4-g32-v1 / rot-lut6-g32-v1 matrices (strix/weight/formats/rot_lut_g32.hpp): the upload of
// a pack entry (strix/weight/rot_lut_pack.hpp) and the three evaluations of core/lowprec_hip/rot_lut4_g32_kernels.hpp
// behind one compiled translation unit (src/hip_rot_lut_launcher.hip), so a host-compiled owner can launch them.
//
//   rows_valu   row decode: 1 .. 4 input rows, one wave per output (every wave32 device);
//   tile_iu8    batch decode: any number of input rows through the signed 8-bit tensor step (tile_iu8_multi: 64
//               outputs x up to 64 input rows per workgroup, the weights decoded once for all its input rows), bitwise
//               equal to rows_valu on the same rows (one identity; the schedule follows the row count in `integer`);
//   tile_f16    prefill: any number of rows through the FP16 tensor step, its own numerical identity.
// The integer evaluations read the A8 input pack (pack_a8), the FP16 one the FP16 pack (pack_f16); both packs rotate
// every 256-block of the input once, outside any output loop.
//
// One matrix view serves a dense projection, a vocabulary head and a routed bank: a bank is stored as one matrix
// whose experts are consecutive row windows, and MatrixView::window addresses one expert (or any row range of a head)
// without another upload. The view is all a launch reads; nothing here keeps the source matrix resident.
//
// Opt-in and unbound: no engine, profile row or default reaches this unit. An owner that binds it states the
// numerical identity of the matrix it launches (PackSummary::tag) in its own receipts.
// Launches return the HIP status: hipErrorInvalidValue for a shape, row count or pointer outside the contract,
// hipErrorNotSupported (and no launch) for a tensor schedule on a device without the RDNA3-layout tensor
// instructions (tensor_schedules_refusal() gives the reason).
// Home: shared (HIP backend launch).
#include "strix/weight/rot_lut_pack.hpp"

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strix::hip_rot_lut {

// kMaxRowsValu: rows of one row-decode launch. kMaxRowsInteger: rows of one batch-decode launch. kLaneScheduleRows:
// the default row count up to which `integer` takes the row decode (one identity either way, so the value is a
// schedule choice: an owner that has timed both on its matrices passes its own).
inline constexpr unsigned kMaxRowsValu = 8U, kMaxRowsInteger = 65535U, kLaneScheduleRows = 3U;

// What a launch reads. Device pointers; `table` holds the byte-select codebook words of the level table (four words
// for 4 bits, eight for 6) and `fp16_lut` the 16 << bits FP16 weights of the prefill evaluation.
struct MatrixView {
    unsigned bits = 0;
    std::uint32_t rows = 0, columns = 0;
    const std::uint8_t* tiles = nullptr;     // rows x columns / 256 tiles, 4-byte aligned
    const float* row_scale = nullptr;        // rows
    const std::uint16_t* fp16_lut = nullptr;
    std::array<std::uint32_t, 8> table{};

    [[nodiscard]] bool admitted() const noexcept {
        return (bits == 4U || bits == 6U) && rows != 0U && weight::rot_lut::admits(columns) && tiles && row_scale;
    }
    [[nodiscard]] std::uint64_t row_bytes() const noexcept {
        return bits == 4U ? weight::rot_lut::Lut4Storage::row_bytes(columns) : weight::rot_lut::Lut6Storage::row_bytes(columns);
    }
    // Rows [first, first + count) as a matrix of their own: one expert of a bank, a slice of a head. An empty view
    // when the range is outside the matrix.
    [[nodiscard]] MatrixView window(std::uint32_t first, std::uint32_t count) const noexcept {
        if (count == 0U || first > rows || count > rows - first) return {};
        MatrixView out = *this;
        out.rows = count;
        out.tiles = tiles + static_cast<std::size_t>(first) * row_bytes();
        out.row_scale = row_scale + first;
        return out;
    }
    // Expert `expert` of a bank of experts of `expert_rows` outputs each.
    [[nodiscard]] MatrixView expert(std::uint32_t expert_index, std::uint32_t expert_rows) const noexcept {
        if (expert_rows == 0U || expert_index >= rows / expert_rows) return {};
        return window(expert_index * expert_rows, expert_rows);
    }
};

// A matrix resident on the current device: one allocation holding the entry payload as stored (row scales, then
// tiles) followed by the FP16 table at the next 64-byte boundary. Move-only; frees on destruction.
class DeviceMatrix {
public:
    DeviceMatrix() = default;
    DeviceMatrix(DeviceMatrix&&) noexcept;
    DeviceMatrix& operator=(DeviceMatrix&&) noexcept;
    DeviceMatrix(const DeviceMatrix&) = delete;
    DeviceMatrix& operator=(const DeviceMatrix&) = delete;
    ~DeviceMatrix();

    // Uploads an admitted pack entry (synchronous copies). Throws std::runtime_error on a HIP failure and
    // std::invalid_argument on a matrix the format does not admit.
    [[nodiscard]] static DeviceMatrix upload(const weight::rot_lut::PackMatrix& matrix);
    // Uploads rows [first, first + count) of an admitted pack entry only, in the same layout as a matrix of `count`
    // rows (device_bytes() == weight::rot_lut::resident_bytes(bits, columns, count)): row r of the view holds the
    // bytes of row first + r of the entry, so a launch on it reads exactly what the same launch on
    // upload(matrix).view().window(first, count) reads. Throws std::invalid_argument for a window outside the entry.
    [[nodiscard]] static DeviceMatrix upload_rows(const weight::rot_lut::PackMatrix& matrix, std::uint32_t first, std::uint32_t count);
    [[nodiscard]] const MatrixView& view() const noexcept { return view_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return bytes_; }

private:
    void release() noexcept;
    MatrixView view_{};
    void* payload_ = nullptr;
    std::uint64_t bytes_ = 0;
};

// Sizes of the input packs of `rows` input rows of `width` values (width a positive multiple of 256).
[[nodiscard]] constexpr std::size_t a8_code_words(std::size_t rows, std::size_t width) noexcept { return rows * (width / 4U); }
[[nodiscard]] constexpr std::size_t a8_scales(std::size_t rows, std::size_t width) noexcept { return rows * (width / 256U); }

// Input packs. input: rows x width FP32 (source basis). codes: a8_code_words 32-bit words, scales: a8_scales FP32;
// output: rows x width FP16 bit patterns.
[[nodiscard]] hipError_t pack_a8(const float* input, unsigned rows, unsigned width, std::uint32_t* codes, float* scales,
                                 hipStream_t stream);
[[nodiscard]] hipError_t pack_swiglu_a8(const float* gate, const float* up, unsigned rows, unsigned width, float limit,
                                        std::uint32_t* codes, float* scales, hipStream_t stream);
[[nodiscard]] hipError_t pack_a8_halves(const float* first, const float* second, unsigned rows, unsigned half_width,
                                        std::uint32_t* codes, float* scales, hipStream_t stream);
[[nodiscard]] hipError_t pack_f16(const float* input, unsigned rows, unsigned width, std::uint16_t* output,
                                  hipStream_t stream);

// Integer evaluations of `inputs` packed rows against every row of the view. out[input * view.rows + output].
[[nodiscard]] hipError_t rows_valu(const MatrixView& matrix, const std::uint32_t* codes, const float* scales,
                                   unsigned inputs, float* out, hipStream_t stream);  // inputs 1 .. kMaxRowsValu
[[nodiscard]] hipError_t tile_iu8(const MatrixView& matrix, const std::uint32_t* codes, const float* scales,
                                  unsigned inputs, float* out, hipStream_t stream);   // inputs 1 .. kMaxRowsInteger
// rows_valu up to lane_rows rows (at most kMaxRowsValu), tile_iu8 above: the same bits either way. On a device without
// the tensor schedules, up to kMaxRowsValu rows take rows_valu whatever lane_rows is.
[[nodiscard]] hipError_t integer(const MatrixView& matrix, const std::uint32_t* codes, const float* scales,
                                 unsigned inputs, float* out, hipStream_t stream, unsigned lane_rows = kLaneScheduleRows);

// A group reads one FP32 input, with disjoint row-major output planes. Scratch holds at least
// min(rows, capacity) rows of this width. The caller supplies stable views and destinations,
// so that slices of a resident head need no temporary allocation or lifetime beyond this call.
struct IntegerTarget {
    const MatrixView* view;
    float* out;
};
template <class TargetAt>
[[nodiscard]] inline hipError_t project_integer_group(const float* input, unsigned rows, unsigned width,
    std::uint32_t* codes, float* scales, unsigned capacity, std::size_t count, const TargetAt& target_at,
    hipStream_t stream, unsigned lane_rows = kLaneScheduleRows) {
    if (!input || !codes || !scales || !rows || !count || !capacity || capacity > kMaxRowsInteger) return hipErrorInvalidValue;
    // Refuse the whole group before its first pack on a missing target or a mismatched input basis.
    for (std::size_t i = 0; i < count; ++i) {
        const IntegerTarget t = target_at(i);
        if (!t.view || !t.out || !t.view->admitted() || t.view->columns != width) return hipErrorInvalidValue;
    }
    for (unsigned first = 0; first < rows;) {
        const unsigned n = rows - first < capacity ? rows - first : capacity;
        if (const auto status = pack_a8(input + std::size_t{first} * width, n, width, codes, scales, stream);
            status != hipSuccess) return status;
        for (std::size_t i = 0; i < count; ++i) {
            const IntegerTarget t = target_at(i);
            if (const auto status = integer(*t.view, codes, scales, n, t.out + std::size_t{first} * t.view->rows, stream, lane_rows);
                status != hipSuccess) return status;
        }
        first += n;  // all consumers precede reuse of scratch on this stream
    }
    return hipSuccess;
}

// FP16 evaluation of `inputs` FP16 rows (pack_f16). waves = 0 picks the workgroup size from the row count; the
// result does not depend on it.
[[nodiscard]] hipError_t tile_f16(const MatrixView& matrix, const std::uint16_t* input, unsigned inputs, float* out,
                                  hipStream_t stream, unsigned waves = 0U);

// Empty when the current device runs tile_iu8 and tile_f16, otherwise the reason it cannot.
[[nodiscard]] std::string_view tensor_schedules_refusal();

}  // namespace strix::hip_rot_lut
