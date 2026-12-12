// Compiled as HIP (CMakeLists.txt): the runtime header comes first, so the shared rot-lut format headers see the HIP
// function qualifiers their host / device helpers are declared with.
#include <hip/hip_runtime.h>

#include "strix/hip_hybrid_rot_lut_overlay.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace strix::hip_rot_lut {
namespace {

namespace hy = weight::hybrid_rot_lut;

void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess) throw std::runtime_error(std::string("hybrid rot-lut: ") + what + ": " + hipGetErrorString(status));
}

}  // namespace

HybridDevice::HybridDevice() = default;
HybridDevice::~HybridDevice() { release(); }

HybridDevice::HybridDevice(HybridDevice&& other) noexcept
    : matrices_(std::move(other.matrices_)), codes_(std::exchange(other.codes_, nullptr)),
      scales_(std::exchange(other.scales_, nullptr)), fp16_(std::exchange(other.fp16_, nullptr)),
      max_rows_(std::exchange(other.max_rows_, 0U)), width_(std::exchange(other.width_, 0U)),
      bytes_(std::exchange(other.bytes_, 0U)), tag_(std::move(other.tag_)), regime_(std::move(other.regime_)),
      wide_(other.wide_) {
    other.matrices_.clear();
}

HybridDevice& HybridDevice::operator=(HybridDevice&& other) noexcept {
    if (this != &other) {
        release();
        matrices_ = std::move(other.matrices_);
        other.matrices_.clear();
        codes_ = std::exchange(other.codes_, nullptr);
        scales_ = std::exchange(other.scales_, nullptr);
        fp16_ = std::exchange(other.fp16_, nullptr);
        max_rows_ = std::exchange(other.max_rows_, 0U);
        width_ = std::exchange(other.width_, 0U);
        bytes_ = std::exchange(other.bytes_, 0U);
        tag_ = std::move(other.tag_);
        regime_ = std::move(other.regime_);
        wide_ = other.wide_;
    }
    return *this;
}

void HybridDevice::release() noexcept {
    if (codes_) (void)hipFree(codes_);
    if (scales_) (void)hipFree(scales_);
    if (fp16_) (void)hipFree(fp16_);
    codes_ = nullptr;
    scales_ = nullptr;
    fp16_ = nullptr;
    matrices_.clear();
    bytes_ = 0U;
    max_rows_ = width_ = 0U;
}

HybridDevice HybridDevice::load(const hy::Overlay& overlay, unsigned max_rows, std::ostream& log) {
    HybridDevice out;
    if (!overlay.on() || max_rows == 0U) return out;
    const auto decline = [&](profile::DeclineOrigin origin, std::string reason) {
        static_cast<void>(profile::record_decline(
            hy::decline_of(overlay.summary().tag, origin, overlay.regime(), std::move(reason)), log));
        return HybridDevice{};
    };
    if (const auto refusal = tensor_schedules_refusal(); !refusal.empty())
        return decline(profile::DeclineOrigin::backend, "the device has no rot-lut tensor schedule: " + std::string(refusal));
    try {
        for (const auto& site : overlay.sites()) {
            if (!site.bound) continue;
            weight::rot_lut::PackMatrix host;
            if (const auto status = overlay.bind(site, host); !status)
                return decline(profile::DeclineOrigin::load, site.tensor + ": " + status.detail);
            Matrix matrix{site.tensor, site.role, site.family_role == hy::Role::head, DeviceMatrix::upload(host)};
            out.bytes_ += matrix.device.device_bytes();
            out.width_ = std::max(out.width_, site.columns);
            out.matrices_.push_back(std::move(matrix));
        }
        if (out.matrices_.empty()) return HybridDevice{};  // the role records of Overlay::open already say why
        out.max_rows_ = max_rows;
        out.wide_ = overlay.request().wide;
        const unsigned integer_rows = std::min(max_rows, hy::kIntegerRows);
        const std::size_t code_bytes = a8_code_words(integer_rows, out.width_) * sizeof(std::uint32_t);
        const std::size_t scale_bytes = a8_scales(integer_rows, out.width_) * sizeof(float);
        hip_check(hipMalloc(reinterpret_cast<void**>(&out.codes_), code_bytes), "input code allocation");
        hip_check(hipMalloc(reinterpret_cast<void**>(&out.scales_), scale_bytes), "input scale allocation");
        out.bytes_ += code_bytes + scale_bytes;
        if (out.wide_ == hy::WideRoute::f16 && max_rows >= hy::kWideFromRows) {
            const std::size_t fp16_bytes = std::size_t{max_rows} * out.width_ * sizeof(std::uint16_t);
            hip_check(hipMalloc(reinterpret_cast<void**>(&out.fp16_), fp16_bytes), "FP16 input allocation");
            out.bytes_ += fp16_bytes;
        }
    } catch (const std::exception& e) {
        (void)hipGetLastError();
        out.release();
        return decline(profile::DeclineOrigin::memory, std::string("the overlay is not resident: ") + e.what());
    }
    out.tag_ = overlay.summary().tag;
    out.regime_ = overlay.regime();
    return out;
}

HybridDevice HybridDevice::open(const hy::Family& family, const hy::Request& request, std::string_view regime,
                                unsigned max_rows, std::ostream& log) {
    if (!request.on()) return {};
    return load(hy::Overlay::open(family, request, regime, log), max_rows, log);
}

HybridDevice::HeadWindow HybridDevice::head_window(std::uint64_t vocab, std::uint64_t hidden, std::uint64_t first,
                                                   std::uint64_t count, std::ostream& log) const {
    const Matrix* m = head();
    if (m == nullptr) return {};
    const MatrixView& whole = m->device.view();
    const auto decline = [&](std::string reason) {
        static_cast<void>(profile::record_decline(
            hy::decline_of("head@" + tag_, profile::DeclineOrigin::load, regime_, m->tensor + ": " + std::move(reason)), log));
        return HeadWindow{};
    };
    if (whole.rows != vocab || whole.columns != hidden)
        return decline("pack shape " + std::to_string(whole.rows) + " x " + std::to_string(whole.columns) +
                       " is not the loaded model's " + std::to_string(vocab) + " x " + std::to_string(hidden));
    if (count == 0U || first > vocab || count > vocab - first)
        return decline("vocabulary slice [" + std::to_string(first) + ", +" + std::to_string(count) + ") is outside the head");
    return {whole.window(static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(count)), m->role};
}

const HybridDevice::Matrix* HybridDevice::matrix(std::string_view tensor) const noexcept {
    for (const auto& m : matrices_)
        if (m.tensor == tensor) return &m;
    return nullptr;
}

const HybridDevice::Matrix* HybridDevice::head() const noexcept {
    for (const auto& m : matrices_)
        if (m.head) return &m;
    return nullptr;
}

bool HybridDevice::launch(const MatrixView& view, hy::Role role, hy::Pass pass, const float* input, unsigned rows, float* out,
                          hipStream_t stream) const {
    if (matrices_.empty() || view.rows == 0U) return false;
    hy::Evaluation evaluation = hy::route(role, pass, rows, wide_);
    if (evaluation == hy::Evaluation::incumbent) return false;
    if (view.columns > width_ || input == nullptr || out == nullptr)
        throw std::invalid_argument("hybrid rot-lut: launch outside the loaded overlay");
    // A pass wider than the FP16 scratch keeps the integer identity rather than failing.
    if (evaluation == hy::Evaluation::f16 && (fp16_ == nullptr || rows > max_rows_)) evaluation = hy::Evaluation::integer;
    if (evaluation == hy::Evaluation::f16) {
        hip_check(pack_f16(input, rows, view.columns, fp16_, stream), "FP16 input pack");
        hip_check(tile_f16(view, fp16_, rows, out, stream), "FP16 evaluation");
        return true;
    }
    launch_status(project_integer_group(input, rows, view.columns, codes_, scales_, std::min(max_rows_, hy::kIntegerRows),
        1U, [&](std::size_t) { return IntegerTarget{&view, out}; }, stream));
    return true;
}

void HybridDevice::launch_status(hipError_t status) {
    hip_check(status, "integer projection");
}

}  // namespace strix::hip_rot_lut
