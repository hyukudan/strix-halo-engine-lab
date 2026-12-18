// Compiled home of the rot-lut4-g32-v1 / rot-lut6-g32-v1 launches (strix/hip_rot_lut_launcher.hpp). The kernels are
// the shared bodies of core/lowprec_hip/rot_lut4_g32_kernels.hpp, instantiated here for both bit widths; this unit
// adds the pack-entry upload and the argument checks of a caller that only holds device pointers.
#include "core/lowprec_hip/rot_lut4_g32_kernels.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_rot_lut_launcher.hpp"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::hip_rot_lut {
namespace {

namespace fmt = weight::rot_lut;
namespace kr = core::rot_lut_g32;

static_assert(kMaxRowsValu == kr::kMaxRowsValu && kMaxRowsInteger == kr::kMaxRowsInteger &&
              kLaneScheduleRows == kr::kLaneScheduleRows);
// The A8 pack is exchanged as plain 32-bit words: two per K8 word, even bytes then odd bytes.
static_assert(sizeof(core::iu4r_a8::ActivationWords) == 2U * sizeof(std::uint32_t) &&
              alignof(core::iu4r_a8::ActivationWords) == alignof(std::uint32_t));

fmt::Codebook16 codebook(const MatrixView& m, unsigned first) {
    return {m.table[first], m.table[first + 1U], m.table[first + 2U], m.table[first + 3U]};
}
void store(const fmt::Codebook16& c, MatrixView& m, unsigned first) {
    m.table[first] = c.a_lo;
    m.table[first + 1U] = c.a_hi;
    m.table[first + 2U] = c.b_lo;
    m.table[first + 3U] = c.b_hi;
}
fmt::Lut4Table table_of(const MatrixView& m, fmt::Lut4Table*) { return {codebook(m, 0U)}; }
fmt::Lut6Table table_of(const MatrixView& m, fmt::Lut6Table*) { return {codebook(m, 0U), codebook(m, 4U)}; }

template <unsigned Bits>
kr::IntegerArgs<Bits> integer_args(const MatrixView& m, const std::uint32_t* codes, const float* scales, unsigned inputs,
                                   float* out) {
    return {m.tiles, m.row_scale, table_of(m, static_cast<fmt::DeviceTable<Bits>*>(nullptr)),
            reinterpret_cast<const core::iu4r_a8::ActivationWords*>(codes), scales, out, m.rows, inputs, m.columns};
}

bool integer_admitted(const MatrixView& m, const std::uint32_t* codes, const float* scales, unsigned inputs,
                      const float* out, unsigned limit) {
    return m.admitted() && codes != nullptr && scales != nullptr && out != nullptr && inputs != 0U && inputs <= limit;
}

// The level table of an entry header as launch words, and its FP16 table.
template <unsigned Bits>
std::vector<std::uint16_t> describe(const weight::rot_lut::PackMatrix& matrix, MatrixView& view) {
    fmt::Header<Bits> header;
    if (const char* why = fmt::Header<Bits>::read(matrix.header, header); *why != '\0')
        throw std::invalid_argument(std::string("rot-lut upload: ") + why);
    const auto table = fmt::device_table(header);
    if constexpr (Bits == 4U) {
        store(table.level, view, 0U);
    } else {
        store(table.low, view, 0U);
        store(table.high, view, 4U);
    }
    const auto lut = fmt::fp16_lut(header);
    return {lut.begin(), lut.end()};
}

}  // namespace

DeviceMatrix::DeviceMatrix(DeviceMatrix&& other) noexcept
    : view_(std::exchange(other.view_, {})), payload_(std::exchange(other.payload_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0U)) {}

DeviceMatrix& DeviceMatrix::operator=(DeviceMatrix&& other) noexcept {
    if (this != &other) {
        release();
        view_ = std::exchange(other.view_, {});
        payload_ = std::exchange(other.payload_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0U);
    }
    return *this;
}

DeviceMatrix::~DeviceMatrix() { release(); }

void DeviceMatrix::release() noexcept {
    if (payload_) (void)hipFree(payload_);
    payload_ = nullptr;
    view_ = {};
    bytes_ = 0U;
}

DeviceMatrix DeviceMatrix::upload(const weight::rot_lut::PackMatrix& matrix) {
    if ((matrix.bits != 4U && matrix.bits != 6U) || matrix.rows == 0U || !fmt::admits(matrix.columns) ||
        matrix.row_scales.size() != std::size_t{matrix.rows} * 4U ||
        matrix.tiles.size() != std::size_t{matrix.rows} * matrix.row_bytes() ||
        matrix.tiles.data() != matrix.row_scales.data() + matrix.row_scales.size())
        throw std::invalid_argument("rot-lut upload: not an admitted pack matrix");
    DeviceMatrix out;
    out.view_.bits = matrix.bits;
    out.view_.rows = matrix.rows;
    out.view_.columns = matrix.columns;
    const std::vector<std::uint16_t> lut = matrix.bits == 4U ? describe<4>(matrix, out.view_) : describe<6>(matrix, out.view_);
    const std::size_t payload_bytes = matrix.row_scales.size() + matrix.tiles.size(), lut_bytes = lut.size() * sizeof(std::uint16_t);
    // One allocation: the payload as stored, then the FP16 table on its own 64-byte boundary (the table is read by
    // every prefill workgroup; it shares the matrix's mapping and lifetime, not a second allocation).
    const std::size_t lut_offset = (payload_bytes + 63U) / 64U * 64U;
    hip_check(hipMalloc(&out.payload_, lut_offset + lut_bytes), "rot-lut matrix allocation");
    auto* base = static_cast<std::uint8_t*>(out.payload_);
    // The payload is stored as the device reads it: one copy, no host transformation.
    hip_check(hipMemcpy(base, matrix.row_scales.data(), payload_bytes, hipMemcpyHostToDevice), "rot-lut matrix upload");
    hip_check(hipMemcpy(base + lut_offset, lut.data(), lut_bytes, hipMemcpyHostToDevice), "rot-lut FP16 table upload");
    out.view_.row_scale = static_cast<const float*>(out.payload_);
    out.view_.tiles = base + matrix.row_scales.size();
    out.view_.fp16_lut = reinterpret_cast<const std::uint16_t*>(base + lut_offset);
    out.bytes_ = lut_offset + lut_bytes;
    return out;
}

DeviceMatrix DeviceMatrix::upload_rows(const weight::rot_lut::PackMatrix& matrix, std::uint32_t first, std::uint32_t count) {
    if ((matrix.bits != 4U && matrix.bits != 6U) || matrix.rows == 0U || !fmt::admits(matrix.columns) ||
        matrix.row_scales.size() != std::size_t{matrix.rows} * 4U ||
        matrix.tiles.size() != std::size_t{matrix.rows} * matrix.row_bytes())
        throw std::invalid_argument("rot-lut upload: not an admitted pack matrix");
    if (count == 0U || first > matrix.rows || count > matrix.rows - first)
        throw std::invalid_argument("rot-lut upload: row window outside the pack matrix");
    DeviceMatrix out;
    out.view_.bits = matrix.bits;
    out.view_.rows = count;
    out.view_.columns = matrix.columns;
    const std::vector<std::uint16_t> lut = matrix.bits == 4U ? describe<4>(matrix, out.view_) : describe<6>(matrix, out.view_);
    // The layout of upload() for a matrix of `count` rows: the window's row scales, its tiles right after them, the
    // FP16 table at the next 64-byte boundary.
    const std::size_t scale_bytes = std::size_t{count} * 4U, tile_bytes = std::size_t{count} * matrix.row_bytes();
    const std::size_t lut_bytes = lut.size() * sizeof(std::uint16_t), lut_offset = (scale_bytes + tile_bytes + 63U) / 64U * 64U;
    hip_check(hipMalloc(&out.payload_, lut_offset + lut_bytes), "rot-lut matrix allocation");
    out.bytes_ = lut_offset + lut_bytes;
    auto* base = static_cast<std::uint8_t*>(out.payload_);
    // A failed copy throws; `out` frees the allocation on the way out.
    hip_check(hipMemcpy(base, matrix.row_scales.data() + std::size_t{first} * 4U, scale_bytes, hipMemcpyHostToDevice),
              "rot-lut row-scale window upload");
    hip_check(hipMemcpy(base + scale_bytes, matrix.tiles.data() + std::size_t{first} * matrix.row_bytes(), tile_bytes,
                        hipMemcpyHostToDevice), "rot-lut tile window upload");
    hip_check(hipMemcpy(base + lut_offset, lut.data(), lut_bytes, hipMemcpyHostToDevice), "rot-lut FP16 table upload");
    out.view_.row_scale = static_cast<const float*>(out.payload_);
    out.view_.tiles = base + scale_bytes;
    out.view_.fp16_lut = reinterpret_cast<const std::uint16_t*>(base + lut_offset);
    return out;
}

hipError_t pack_a8(const float* input, unsigned rows, unsigned width, std::uint32_t* codes, float* scales, hipStream_t stream) {
    if (!input || !codes || !scales) return hipErrorInvalidValue;
    return kr::launch_pack_a8({input, reinterpret_cast<core::iu4r_a8::ActivationWords*>(codes), scales, rows, width}, stream);
}

hipError_t pack_swiglu_a8(const float* gate, const float* up, unsigned rows, unsigned width, float limit,
                          std::uint32_t* codes, float* scales, hipStream_t stream) {
    if (!gate || !up || !codes || !scales) return hipErrorInvalidValue;
    return kr::launch_pack_swiglu_a8(
        {gate, up, limit, reinterpret_cast<core::iu4r_a8::ActivationWords*>(codes), scales, rows, width}, stream);
}

hipError_t pack_a8_halves(const float* first, const float* second, unsigned rows, unsigned half_width,
                          std::uint32_t* codes, float* scales, hipStream_t stream) {
    if (!first || !second || !codes || !scales) return hipErrorInvalidValue;
    return kr::launch_pack_a8_halves(
        {first, second, reinterpret_cast<core::iu4r_a8::ActivationWords*>(codes), scales, rows, half_width}, stream);
}

hipError_t pack_f16(const float* input, unsigned rows, unsigned width, std::uint16_t* output, hipStream_t stream) {
    if (!input || !output) return hipErrorInvalidValue;
    return kr::launch_pack_f16({input, output, rows, width}, stream);
}

bool valu_ahead_on() {
    static const bool on = strix::envcfg::flag("STRIX_ROT_LUT_VALU_AHEAD", true);
    return on;
}

hipError_t rows_valu(const MatrixView& m, const std::uint32_t* codes, const float* scales, unsigned inputs, float* out,
                     hipStream_t stream) {
    if (!integer_admitted(m, codes, scales, inputs, out, kMaxRowsValu)) return hipErrorInvalidValue;
    if (valu_ahead_on()) {
        return m.bits == 4U ? kr::launch_rows_valu<4U, kr::kRowsValuAhead>(integer_args<4>(m, codes, scales, inputs, out), stream)
                            : kr::launch_rows_valu<6U, kr::kRowsValuAhead>(integer_args<6>(m, codes, scales, inputs, out), stream);
    }
    return m.bits == 4U ? kr::launch_rows_valu<4U, 1U>(integer_args<4>(m, codes, scales, inputs, out), stream)
                        : kr::launch_rows_valu<6U, 1U>(integer_args<6>(m, codes, scales, inputs, out), stream);
}

hipError_t tile_iu8(const MatrixView& m, const std::uint32_t* codes, const float* scales, unsigned inputs, float* out,
                    hipStream_t stream) {
    if (!integer_admitted(m, codes, scales, inputs, out, kMaxRowsInteger)) return hipErrorInvalidValue;
    return m.bits == 4U ? kr::launch_tile_iu8(integer_args<4>(m, codes, scales, inputs, out), stream)
                        : kr::launch_tile_iu8(integer_args<6>(m, codes, scales, inputs, out), stream);
}

hipError_t integer(const MatrixView& m, const std::uint32_t* codes, const float* scales, unsigned inputs, float* out,
                   hipStream_t stream, unsigned lane_rows) {
    const unsigned limit = !kr::tensor_schedules_available() || lane_rows > kMaxRowsValu ? kMaxRowsValu : lane_rows;
    return inputs <= limit ? rows_valu(m, codes, scales, inputs, out, stream) : tile_iu8(m, codes, scales, inputs, out, stream);
}

hipError_t tile_f16(const MatrixView& m, const std::uint16_t* input, unsigned inputs, float* out, hipStream_t stream,
                    unsigned waves) {
    if (!m.admitted() || !m.fp16_lut || !input || !out || inputs == 0U) return hipErrorInvalidValue;
    const kr::F16Args args{m.tiles, m.row_scale, m.fp16_lut, input, out, m.rows, inputs, m.columns};
    return m.bits == 4U ? kr::launch_tile_f16<4>(args, stream, waves) : kr::launch_tile_f16<6>(args, stream, waves);
}

std::string_view tensor_schedules_refusal() { return kr::tensor_schedules_refusal(); }

}  // namespace strix::hip_rot_lut
