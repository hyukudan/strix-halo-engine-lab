#pragma once
// A rot-lut matrix as the block drafter's vocabulary head (strix/spec/dflash/draft_head.hpp): the image a target
// already holds for its own output head (strix/hip_rot_lut_binding.hpp, find_bound) scores the drafter's proposal
// rows, so a pass reads the 4-bit or 6-bit image instead of the stored head.
//
// Evaluation: pack_a8 of the hidden rows once per call, then the integer evaluation (rows_valu / tile_iu8, one
// numerical identity) over the requested row window. The raw FP32 products are the logits. A shortlist pass scores
// the window [0, static_rows) of the bound matrix and a packed tail image this head owns: single rows of the bound
// matrix (tiles and row scale) copied on the device, an empty row being a zero row.
//
// The drafter only proposes, so a target id never depends on this image; identity() names it for the record.
// No kernel lives here: the launches are the compiled rot-lut unit's (strix/hip_rot_lut_launcher.hpp). HIP only.
// Home: shared (HIP backend launch).
#include "strix/hip_rot_lut_launcher.hpp"
#include "strix/spec/dflash/draft_head.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace strix::hip_rot_lut {

class DraftHead final : public spec::dflash::DraftHead {
public:
    // matrix: [vocab][hidden] on the current device; owner keeps it alive (for example the BoundMatrix of find_bound).
    DraftHead(const MatrixView& matrix, std::shared_ptr<const void> owner)
        : matrix_(matrix), owner_(std::move(owner)),
          identity_("rot-lut" + std::to_string(matrix.bits) + "-g32-v1/a8-integer"),
          max_rows_(tensor_schedules_refusal().empty() ? kWideRows : kMaxRowsValu) {
        if ((matrix.bits != 4U && matrix.bits != 6U) || matrix.rows == 0U || matrix.columns == 0U ||
            matrix.columns % 256U != 0U || matrix.tiles == nullptr || matrix.row_scale == nullptr)
            throw std::invalid_argument("rot-lut draft head: the matrix is not a resident rot-lut image of 256-blocks");
        // The A8 pack of the widest call (max_rows() rows), so no score allocates or waits: a drafter pass recorded
        // into a graph records none.
        try {
            codes_bytes_ = a8_code_words(max_rows_, matrix.columns) * sizeof(std::uint32_t);
            check(hipMalloc(&codes_, codes_bytes_), "allocate the head's input pack");
            scales_bytes_ = a8_scales(max_rows_, matrix.columns) * sizeof(float);
            check(hipMalloc(&scales_, scales_bytes_), "allocate the head's input pack");
        } catch (...) {
            release(codes_);
            release(scales_);
            throw;
        }
    }
    DraftHead(const DraftHead&) = delete;
    DraftHead& operator=(const DraftHead&) = delete;
    ~DraftHead() override {
        release(tail_tiles_);
        release(tail_scale_);
        release(codes_);
        release(scales_);
    }

    [[nodiscard]] std::string_view identity() const noexcept override { return identity_; }
    [[nodiscard]] std::uint32_t rows() const noexcept override { return matrix_.rows; }
    [[nodiscard]] std::uint32_t width() const noexcept override { return matrix_.columns; }
    [[nodiscard]] unsigned max_rows() const noexcept override { return max_rows_; }

    void score(const float* hidden, unsigned count, std::uint32_t first, std::uint32_t rows, float* out,
               void* stream) override {
        const auto view = matrix_.window(first, rows);
        if (view.rows == 0U) throw std::invalid_argument("rot-lut draft head: the row window is outside the head");
        evaluate(view, hidden, count, out, static_cast<hipStream_t>(stream));
    }

    [[nodiscard]] bool reserve_tail(std::uint32_t tail_rows, void* stream) override {
        if (tail_rows == 0U) return false;
        const auto native = static_cast<hipStream_t>(stream);
        // A queued launch may still read the old image.
        check(hipStreamSynchronize(native), "wait for queued head launches");
        release(tail_tiles_);
        release(tail_scale_);
        tail_.rows = 0U;
        const std::size_t tile_bytes = static_cast<std::size_t>(tail_rows) * static_cast<std::size_t>(matrix_.row_bytes());
        const std::size_t scale_bytes = static_cast<std::size_t>(tail_rows) * sizeof(float);
        check(hipMalloc(&tail_tiles_, tile_bytes), "allocate the tail tiles");
        check(hipMalloc(&tail_scale_, scale_bytes), "allocate the tail row scales");
        check(hipMemsetAsync(tail_tiles_, 0, tile_bytes, native), "clear the tail tiles");
        check(hipMemsetAsync(tail_scale_, 0, scale_bytes, native), "clear the tail row scales");
        tail_ = matrix_;
        tail_.rows = tail_rows;
        tail_.tiles = static_cast<const std::uint8_t*>(tail_tiles_);
        tail_.row_scale = static_cast<const float*>(tail_scale_);
        return true;
    }

    void set_tail_row(std::uint32_t tail_row, std::uint32_t head_row, void* stream) override {
        if (tail_row >= tail_.rows || head_row >= matrix_.rows)
            throw std::invalid_argument("rot-lut draft head: a tail row is outside the image");
        const auto native = static_cast<hipStream_t>(stream);
        const std::size_t bytes = static_cast<std::size_t>(matrix_.row_bytes());
        check(hipMemcpyAsync(static_cast<std::uint8_t*>(tail_tiles_) + std::size_t{tail_row} * bytes,
                             matrix_.tiles + std::size_t{head_row} * bytes, bytes, hipMemcpyDeviceToDevice, native),
              "copy a tail row");
        check(hipMemcpyAsync(static_cast<float*>(tail_scale_) + tail_row, matrix_.row_scale + head_row, sizeof(float),
                             hipMemcpyDeviceToDevice, native),
              "copy a tail row scale");
    }

    void score_tail(const float* hidden, unsigned count, float* out, void* stream) override {
        if (tail_.rows == 0U) throw std::logic_error("rot-lut draft head: no tail image is reserved");
        evaluate(tail_, hidden, count, out, static_cast<hipStream_t>(stream));
    }

    void score_shortlist(const float* hidden, unsigned count, std::uint32_t static_rows,
                         float* fixed, float* tail, void* stream) override {
        const auto view = matrix_.window(0U, static_rows);
        if (!view.rows || !tail) throw std::invalid_argument("rot-lut draft head: invalid shortlist planes");
        if (!tail_.rows) throw std::logic_error("rot-lut draft head: no tail image is reserved");
        evaluate(view, hidden, count, fixed, static_cast<hipStream_t>(stream), tail);
    }

private:
    // Hidden rows of one call where the device has the tensor schedules (the batch decode takes them in one launch).
    static constexpr unsigned kWideRows = 16U;

    static void check(hipError_t status, const char* what) {
        if (status != hipSuccess)
            throw std::runtime_error(std::string("rot-lut draft head: ") + what + ": " + hipGetErrorString(status));
    }
    static void release(void*& pointer) noexcept {
        if (pointer) (void)hipFree(pointer);
        pointer = nullptr;
    }
    // Device words of the input pack. Growth waits for the stream: a queued launch may still read the old pack.
    [[nodiscard]] static void* reserve(void*& data, std::size_t& held, std::size_t bytes, hipStream_t stream) {
        if (bytes <= held) return data;
        check(hipStreamSynchronize(stream), "wait for queued head launches");
        release(data);
        held = 0U;
        check(hipMalloc(&data, bytes), "allocate the head's input pack");
        held = bytes;
        return data;
    }

    void evaluate(const MatrixView& view, const float* hidden, unsigned count, float* out, hipStream_t stream,
                  float* tail_out = nullptr) {
        if (hidden == nullptr || out == nullptr || count == 0U || count > max_rows_)
            throw std::invalid_argument("rot-lut draft head: a call scores 1 .. max_rows() hidden rows");
        const unsigned width = matrix_.columns;
        auto* codes = static_cast<std::uint32_t*>(
            reserve(codes_, codes_bytes_, a8_code_words(count, width) * sizeof(std::uint32_t), stream));
        auto* scales = static_cast<float*>(
            reserve(scales_, scales_bytes_, a8_scales(count, width) * sizeof(float), stream));
        const IntegerTarget targets[] = {{&view, out}, {&tail_, tail_out}};
        check(project_integer_group(hidden, count, width, codes, scales, count, tail_out ? 2U : 1U,
            [&](std::size_t i) { return targets[i]; }, stream), "integer rows");
    }

    MatrixView matrix_;
    std::shared_ptr<const void> owner_;
    std::string identity_;
    unsigned max_rows_;
    MatrixView tail_{};
    void* tail_tiles_ = nullptr;
    void* tail_scale_ = nullptr;
    void* codes_ = nullptr;
    void* scales_ = nullptr;
    std::size_t codes_bytes_ = 0U, scales_bytes_ = 0U;
};

}  // namespace strix::hip_rot_lut
