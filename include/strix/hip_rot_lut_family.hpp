#pragma once
// Device half of the model-family rot-lut binding (strix/weight/rot_lut_family.hpp): the matrices of the stage classes
// an engine consumes, resident on the current device through the shared launcher (strix/hip_rot_lut_launcher.hpp),
// and the two launches a stage needs.
//
//   DevicePack::upload(binding)   uploads every matrix of a consumed stage class (Binding::consumes). A stage class the
//                                 engine declined stays in the pack mapping and costs no device memory.
//   view(tensor)                  the launch view of one matrix; expert(bank, e, rows) one expert, whether the bank
//                                 was packed whole (a row window of one upload) or as BANK#EXPERT entries.
//   project_rows                  decode: pack_a8 of 1 .. 64 FP32 input rows, then the integer evaluation (rows_valu up
//                                 to 4 rows, tile_iu8 beyond: the same bits either way).
//   project_prefill               prefill: pack_f16, then the FP16 tensor evaluation (its own numerical identity).
//   RowsStage                     the decode scratch of one stage site, owned for the site's life, and project_rows
//                                 over any row count in pieces the scratch (and the device's schedules) take.
//
// Opt-in and default off: nothing here runs unless STRIX_ROT_LUT_PACK names a pack the family binding admitted. The
// launches return the HIP status of the launcher (hipErrorNotSupported, and no launch, for a tensor schedule on a
// device without the tensor instructions). No kernel lives here.
// Home: shared (HIP backend launch).
#include "strix/hip_rot_lut_launcher.hpp"
#include "strix/weight/rot_lut_family.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::hip_rot_lut::family {

namespace host = strix::weight::rot_lut::family;

struct DeviceEntry {
    std::string tensor, bank;
    host::Stage stage = host::Stage::head;
    bool expert_entry = false;
    std::uint32_t expert = 0;
    DeviceMatrix matrix;
};

class DevicePack {
public:
    DevicePack() = default;

    // Throws what DeviceMatrix::upload throws (std::runtime_error on a HIP failure). An empty pack for a binding that
    // is off or consumes nothing.
    [[nodiscard]] static DevicePack upload(const host::Binding& binding) {
        DevicePack out;
        if (!binding.enabled()) return out;
        out.tag_ = binding.summary.tag;
        for (const auto& bound : binding.matrices) {
            if (!binding.consumes(bound.stage) || bound.is_pair()) continue;
            DeviceEntry entry;
            entry.tensor = bound.matrix.tensor;
            entry.bank = bound.bank;
            entry.stage = bound.stage;
            entry.expert_entry = bound.expert.has_value();
            entry.expert = bound.expert.value_or(0U);
            entry.matrix = DeviceMatrix::upload(bound.matrix);
            out.bytes_ += entry.matrix.device_bytes();
            out.entries_.push_back(std::move(entry));
        }
        return out;
    }

    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] const std::string& tag() const noexcept { return tag_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return bytes_; }
    [[nodiscard]] const std::vector<DeviceEntry>& entries() const noexcept { return entries_; }

    // The launch view of a matrix by its pack entry name; an empty view (rows == 0) when it is not resident.
    [[nodiscard]] MatrixView view(std::string_view tensor) const noexcept {
        for (const auto& entry : entries_)
            if (entry.tensor == tensor) return entry.matrix.view();
        return {};
    }
    // Expert `expert` of `bank` with `expert_rows` outputs: its own entry (BANK#EXPERT), else a row window of the bank.
    [[nodiscard]] MatrixView expert(std::string_view bank, std::uint32_t expert, std::uint32_t expert_rows) const noexcept {
        for (const auto& entry : entries_)
            if (entry.bank == bank && entry.expert_entry && entry.expert == expert)
                return entry.matrix.view().rows == expert_rows ? entry.matrix.view() : MatrixView{};
        return view(bank).expert(expert, expert_rows);
    }

private:
    std::vector<DeviceEntry> entries_;
    std::string tag_;
    std::uint64_t bytes_ = 0;
};

// Scratch a decode projection of `rows` input rows of `width` values needs (device memory of the caller).
struct DecodeScratch {
    std::uint32_t* codes = nullptr;  // a8_code_words(rows, width)
    float* scales = nullptr;         // a8_scales(rows, width)
};

// out[input * matrix.rows + output] = the integer evaluation of `rows` FP32 input rows (source basis, width ==
// matrix.columns). hipErrorInvalidValue for a view, a row count or a pointer outside the contract.
[[nodiscard]] inline hipError_t project_rows(const MatrixView& matrix, const float* input, unsigned rows,
    const DecodeScratch& scratch, float* out, hipStream_t stream) {
    return project_integer_group(input, rows, matrix.columns, scratch.codes, scratch.scales, rows, 1U,
        [&](std::size_t) { return IntegerTarget{&matrix, out}; }, stream);
}

// The FP16 evaluation of `rows` FP32 input rows; `packed` holds rows x matrix.columns FP16 bit patterns.
[[nodiscard]] inline hipError_t project_prefill(const MatrixView& matrix, const float* input, unsigned rows,
    std::uint16_t* packed, float* out, hipStream_t stream) {
    if (matrix.rows == 0U || rows == 0U || input == nullptr || out == nullptr || packed == nullptr)
        return hipErrorInvalidValue;
    if (const auto status = pack_f16(input, rows, matrix.columns, packed, stream); status != hipSuccess) return status;
    return tile_f16(matrix, packed, rows, out, stream);
}

// The decode scratch of one stage site: the A8 packs of up to `capacity` input rows of `width` values, allocated once
// and kept at the same device addresses until the stage is destroyed, so a launch recorded in a replayed program keeps
// reading the words it was recorded with. project() evaluates any row count in pieces of `capacity` rows (pieces of
// kMaxRowsValu rows on a device without the tensor schedules): a row's bits do not depend on the piece it falls in
// (rows_valu and tile_iu8 are one identity). One launch sequence at a time, on the caller's stream. Move-only.
class RowsStage {
public:
    RowsStage() = default;
    // Throws std::invalid_argument for a width that is not a positive multiple of 256 or a zero capacity, and
    // std::runtime_error on a HIP allocation failure.
    RowsStage(unsigned width, unsigned capacity) : width_(width), capacity_(capacity) {
        if (width == 0U || width % 256U != 0U || capacity == 0U || capacity > kMaxRowsInteger)
            throw std::invalid_argument("rot-lut rows stage: the input is not rows of 256-blocks");
        void* codes = nullptr;
        void* scales = nullptr;
        if (hipMalloc(&codes, a8_code_words(capacity, width) * sizeof(std::uint32_t)) != hipSuccess ||
            hipMalloc(&scales, a8_scales(capacity, width) * sizeof(float)) != hipSuccess) {
            if (codes) (void)hipFree(codes);
            throw std::runtime_error("rot-lut rows stage: device allocation of the A8 input packs failed");
        }
        scratch_ = {static_cast<std::uint32_t*>(codes), static_cast<float*>(scales)};
        if (!tensor_schedules_refusal().empty()) piece_ = std::min(capacity_, kMaxRowsValu);
        else piece_ = capacity_;
    }
    RowsStage(RowsStage&& other) noexcept { *this = std::move(other); }
    RowsStage& operator=(RowsStage&& other) noexcept {
        if (this != &other) {
            release();
            scratch_ = std::exchange(other.scratch_, {});
            width_ = std::exchange(other.width_, 0U);
            capacity_ = std::exchange(other.capacity_, 0U);
            piece_ = std::exchange(other.piece_, 0U);
        }
        return *this;
    }
    RowsStage(const RowsStage&) = delete;
    RowsStage& operator=(const RowsStage&) = delete;
    ~RowsStage() { release(); }

    [[nodiscard]] unsigned width() const noexcept { return width_; }
    [[nodiscard]] unsigned capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept {
        return a8_code_words(capacity_, width_) * sizeof(std::uint32_t) + a8_scales(capacity_, width_) * sizeof(float);
    }

    // out[input * matrix.rows + output] for `rows` FP32 input rows [rows][width()]. hipErrorInvalidValue for a
    // matrix of another width or an unallocated stage.
    [[nodiscard]] hipError_t project(const MatrixView& matrix, const float* input, unsigned rows, float* out,
                                     hipStream_t stream) const {
        if (piece_ == 0U || matrix.columns != width_ || matrix.rows == 0U || rows == 0U || input == nullptr ||
            out == nullptr)
            return hipErrorInvalidValue;
        for (unsigned first = 0U; first < rows;) {
            const unsigned take = std::min(rows - first, piece_);
            if (const auto status = project_rows(matrix, input + std::size_t{first} * width_, take, scratch_,
                                                 out + std::size_t{first} * matrix.rows, stream);
                status != hipSuccess)
                return status;
            first += take;
        }
        return hipSuccess;
    }

private:
    void release() noexcept {
        if (scratch_.codes) (void)hipFree(scratch_.codes);
        if (scratch_.scales) (void)hipFree(scratch_.scales);
        scratch_ = {};
    }
    DecodeScratch scratch_{};
    unsigned width_ = 0U, capacity_ = 0U, piece_ = 0U;
};

}  // namespace strix::hip_rot_lut::family
