#include "strix/weight/rot_lut_pack_cuda.hpp"

#include "strix/weight/host_rot_lut_pair_calib.hpp"
#include "weight/rot_lut_pack_cuda_device.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::weight::rot_lut::cuda_pack {

#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
namespace {
std::string format_name(PairDeviceFormat format) {
    return format == PairDeviceFormat::rot_lut225 ? "rot-lut225"
         : format == PairDeviceFormat::rot_lut275 ? "rot-lut275" : "rot-lut325";
}
}  // namespace
#endif

bool compiled() noexcept {
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    return true;
#else
    return false;
#endif
}

void code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns,
                      const PairCoderOptions& options, PairCoderResult& out, unsigned bits) {
    const std::string name = device_pack::pair_format_name(bits);
    const auto shape = device_pack::pair_matrix_shape(w, rows, columns, bits, "CUDA coder");
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    // A non-finite weight is the non-finite rotation of its group on the device, so the first failing group in
    // [row, group] order decides between it and an overflow, as on the CPU.
    out = PairCoderResult{};
    out.payload.assign(shape.bytes, 0U);
    std::vector<double> row_error(rows), row_energy(rows);
    device::PlainRequest request{w.data(), shape.rows, shape.columns, options.device, options.max_chunk_bytes};
    device::PlainResult result{out.payload.data(), row_error.data(), row_energy.data(), 0, 0};
    std::string detail;
    const auto format = bits == 225U ? device::PairFormat::rot_lut225
                      : bits == 275U ? device::PairFormat::rot_lut275 : device::PairFormat::rot_lut325;
    const int status = device::code_plain(format, request, result, detail);
    out.chunks = result.chunks;
    out.peak_device_bytes = result.peak_device_bytes;
    switch (status) {
    case device::kOk: break;
    case device::kNonFinite: out.payload.clear(); throw std::invalid_argument(name + ": nonfinite input or rotation");
    case device::kOverflow: out.payload.clear(); throw std::overflow_error(name + ": scale outside finite range");
    default: out.payload.clear(); throw std::runtime_error(name + " CUDA coder: " + detail);
    }
    for (std::size_t r = 0; r < rows; ++r) {  // rows in order: build::pair_coded_matrix_of's sums
        out.weight_error += row_error[r];
        out.weight_energy += row_energy[r];
    }
    out.has_error_sums = true;
#else
    (void)shape;
    (void)options;
    (void)out;
    throw std::runtime_error(name + " CUDA coder: not built (reconfigure with -DSTRIX_ENABLE_CUDA=ON)");
#endif
}

struct PairCalibDevice::Impl {
    PairCalibOptions options;
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    device::CalibSession* session = nullptr;
    device::FastCalibSession* fast_session = nullptr;
    std::shared_ptr<const calib::Factor> factor;  // the factor on the device, kept alive so its address stays its own
    std::uint64_t gpu_token = 0;
    std::size_t gpu_k = 0;
    double gpu_identity_error = 0.0;
    ~Impl() {
        device::calib_close(session);
        device::fast_calib_close(fast_session);
    }
#endif
};

PairCalibDevice::PairCalibDevice(const PairCalibOptions& options) : impl_(std::make_unique<Impl>()) {
    impl_->options = options;
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    std::string detail;
    if (options.fast) {
        if (device::fast_calib_open(options.device, impl_->fast_session, detail) != device::kOk)
            throw std::runtime_error("rot-lut pair CUDA fast calibrated coder: " + detail);
    } else {
        if (device::calib_open(options.device, impl_->session, detail) != device::kOk)
            throw std::runtime_error("rot-lut pair CUDA calibrated coder: " + detail);
    }
#else
    throw std::runtime_error("rot-lut pair CUDA calibrated coder: not built (reconfigure with -DSTRIX_ENABLE_CUDA=ON)");
#endif
}

PairCalibDevice::~PairCalibDevice() = default;

bool PairCalibDevice::fast() const noexcept { return impl_->options.fast; }

double PairCalibDevice::bind_moments_gpu(std::uint64_t factor_token, std::span<const double> raw_moments_lower, std::size_t k, double damp,
                                         bool act_order, bool& rebuilt, double bound) {
    rebuilt = false;
    if (!impl_->options.fast) throw std::logic_error("rot-lut pair CUDA fast calibrated coder: bind_moments_gpu requires fast=true");
    if (k == 0U || k % core::rot_lut_pair::kGroup != 0U || raw_moments_lower.size() != k * k)
        throw std::invalid_argument("rot-lut pair calib: moments must be full, width x width, width % 64 == 0");
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    if (factor_token != 0U && impl_->gpu_token == factor_token && impl_->gpu_k == k) return impl_->gpu_identity_error;
    impl_->factor.reset();
    impl_->gpu_token = 0;
    impl_->gpu_k = 0;
    double id_err = 0.0;
    std::string detail;
    const int status = device::fast_calib_build_factor(impl_->fast_session, k, raw_moments_lower.data(), damp, act_order, bound, id_err,
                                                       detail);
    if (status != device::kOk) throw std::runtime_error(detail.empty() ? "rot-lut pair CUDA fast factor failed" : detail);
    impl_->gpu_token = factor_token;
    impl_->gpu_k = k;
    impl_->gpu_identity_error = id_err;
    rebuilt = true;
    return id_err;
#else
    (void)factor_token;
    (void)damp;
    (void)act_order;
    (void)bound;
    throw std::runtime_error("rot-lut pair CUDA fast calibrated coder: not built");
#endif
}

void PairCalibDevice::code_rows_resident(PairDeviceFormat format, std::span<const float> w, std::size_t rows, std::size_t columns,
                                         bool feedback, bool refit, unsigned sweeps, PairCalibRows& out) {
    if (!impl_->options.fast) throw std::logic_error("rot-lut pair CUDA fast calibrated coder: code_rows_resident requires fast=true");
    if (rows == 0U || rows > UINT32_MAX || columns == 0U || columns % core::rot_lut_pair::kGroup != 0U || w.size() != rows * columns)
        throw std::invalid_argument("rot-lut pair calib: rows > 0 and width a multiple of 64");
    if (format != PairDeviceFormat::rot_lut325 && format != PairDeviceFormat::rot_lut275 &&
        format != PairDeviceFormat::rot_lut225)
        throw std::invalid_argument("rot-lut pair CUDA calibrated coder: unknown pair format");
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    if (impl_->gpu_k != columns) throw std::invalid_argument("rot-lut pair calib: resident factor width mismatch");
    const std::size_t groups = rows * (columns / core::rot_lut_pair::kGroup);
    out.factor_uploaded = false;
    out.codes.assign(groups * core::rot_lut_pair::kPairs, 0U);
    out.scales.assign(groups, 0U);
    std::vector<double> row_values(5U * rows);
    device::CalibRequest request;
    request.w = w.data();
    request.rows = static_cast<std::uint32_t>(rows);
    request.feedback = feedback;
    request.refit = refit;
    request.sweeps = sweeps;
    request.max_slab_bytes = impl_->options.max_slab_bytes;
    device::CalibResult result;
    result.codes = out.codes.data();
    result.scales = out.scales.data();
    result.weight_error = row_values.data();
    result.weight_energy = row_values.data() + rows;
    result.output_error = row_values.data() + 2U * rows;
    result.output_energy = row_values.data() + 3U * rows;
    result.plain_output_error = row_values.data() + 4U * rows;
    std::string detail;
    const int status = device::fast_calib_code(impl_->fast_session, static_cast<device::PairFormat>(format), request, result, detail);
    out.slabs = result.slabs;
    out.peak_device_bytes = result.peak_device_bytes;
    switch (status) {
    case device::kOk: break;
    case device::kNonFinite: throw std::invalid_argument("rot-lut pair calib: non-finite weight");
    case device::kOverflow: throw std::overflow_error(format_name(format) + ": scale outside finite range");
    default: throw std::runtime_error("rot-lut pair CUDA fast calibrated coder: " + detail);
    }
    out.weight_error = out.weight_energy = out.output_error = out.output_energy = out.plain_output_error = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
        out.weight_error += result.weight_error[r];
        out.weight_energy += result.weight_energy[r];
        out.output_error += result.output_error[r];
        out.output_energy += result.output_energy[r];
        out.plain_output_error += result.plain_output_error[r];
    }
#else
    (void)feedback;
    (void)refit;
    (void)sweeps;
    (void)out;
    throw std::runtime_error("rot-lut pair CUDA fast calibrated coder: not built");
#endif
}

void PairCalibDevice::code_rows(PairDeviceFormat format, std::span<const float> w, std::size_t rows,
                                const std::shared_ptr<const calib::Factor>& factor, bool feedback, bool refit, unsigned sweeps,
                                PairCalibRows& out, unsigned threads) {
    if (!factor) throw std::invalid_argument("rot-lut pair CUDA calibrated coder: no factor");
    const std::size_t k = factor->k;
    if (rows == 0U || rows > UINT32_MAX || k == 0U || k % core::rot_lut_pair::kGroup != 0U || w.size() != rows * k ||
        factor->h.size() != k * k || factor->u.size() != k * k)
        throw std::invalid_argument("rot-lut pair calib: rows > 0 and a factor of a width that is a multiple of 64");
    if (format != PairDeviceFormat::rot_lut325 && format != PairDeviceFormat::rot_lut275 &&
        format != PairDeviceFormat::rot_lut225)
        throw std::invalid_argument("rot-lut pair CUDA calibrated coder: unknown pair format");
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    std::string detail;
    out.factor_uploaded = false;
    if (impl_->factor.get() != factor.get()) {
        impl_->factor.reset();
        impl_->gpu_token = 0;
        impl_->gpu_k = 0;
        const pair_calib::BlockMetrics metrics = pair_calib::block_metrics(*factor, threads);
        const std::uint32_t* order = factor->group_order.empty() ? nullptr : factor->group_order.data();
        if (!factor->group_order.empty() && factor->group_order.size() != k / core::rot_lut_pair::kGroup)
            throw std::invalid_argument("rot-lut pair calib: group_order size");
        const int bind_status = impl_->options.fast
            ? device::fast_calib_bind_factor(impl_->fast_session, k, factor->h.data(), factor->u.data(), metrics.v.data(), metrics.m.data(),
                                             order, detail)
            : device::calib_bind_factor(impl_->session, k, factor->h.data(), factor->u.data(), metrics.v.data(), metrics.m.data(), order,
                                        detail);
        if (bind_status != device::kOk) throw std::runtime_error("rot-lut pair CUDA calibrated coder: " + detail);
        impl_->factor = factor;
        impl_->gpu_k = k;
        out.factor_uploaded = true;
    }
    const std::size_t groups = rows * (k / core::rot_lut_pair::kGroup);
    out.codes.assign(groups * core::rot_lut_pair::kPairs, 0U);
    out.scales.assign(groups, 0U);
    std::vector<double> row_values(5U * rows);
    device::CalibRequest request;
    request.w = w.data();
    request.rows = static_cast<std::uint32_t>(rows);
    request.feedback = feedback;
    request.refit = refit;
    request.sweeps = sweeps;
    request.max_slab_bytes = impl_->options.max_slab_bytes;
    device::CalibResult result;
    result.codes = out.codes.data();
    result.scales = out.scales.data();
    result.weight_error = row_values.data();
    result.weight_energy = row_values.data() + rows;
    result.output_error = row_values.data() + 2U * rows;
    result.output_energy = row_values.data() + 3U * rows;
    result.plain_output_error = row_values.data() + 4U * rows;
    const int status = impl_->options.fast
        ? device::fast_calib_code(impl_->fast_session, static_cast<device::PairFormat>(format), request, result, detail)
        : device::calib_code(impl_->session, static_cast<device::PairFormat>(format), request, result, detail);
    out.slabs = result.slabs;
    out.peak_device_bytes = result.peak_device_bytes;
    // pair_calib::code_rows refuses a non-finite rotated weight anywhere in the matrix before it codes a group, then
    // the format's plain search throws its overflow (the run reports them in that order over all slabs).
    switch (status) {
    case device::kOk: break;
    case device::kNonFinite: throw std::invalid_argument("rot-lut pair calib: non-finite weight");
    case device::kOverflow: throw std::overflow_error(format_name(format) + ": scale outside finite range");
    default: throw std::runtime_error("rot-lut pair CUDA calibrated coder: " + detail);
    }
    // pair_calib::code_rows: the row results added in row order.
    out.weight_error = out.weight_energy = out.output_error = out.output_energy = out.plain_output_error = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
        out.weight_error += result.weight_error[r];
        out.weight_energy += result.weight_energy[r];
        out.output_error += result.output_error[r];
        out.output_energy += result.output_energy[r];
        out.plain_output_error += result.plain_output_error[r];
    }
#else
    (void)feedback;
    (void)refit;
    (void)sweeps;
    (void)out;
    (void)threads;
    throw std::runtime_error("rot-lut pair CUDA calibrated coder: not built");
#endif
}

}  // namespace strix::weight::rot_lut::cuda_pack
