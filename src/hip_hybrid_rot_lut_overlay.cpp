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
      bytes_(std::exchange(other.bytes_, 0U)), trimmed_(std::exchange(other.trimmed_, 0U)), tag_(std::move(other.tag_)),
      content_hex_(std::move(other.content_hex_)), regime_(std::move(other.regime_)),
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
        trimmed_ = std::exchange(other.trimmed_, 0U);
        tag_ = std::move(other.tag_);
        content_hex_ = std::move(other.content_hex_);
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
    bytes_ = trimmed_ = 0U;
    max_rows_ = width_ = 0U;
    tag_.clear();
    content_hex_.clear();
    regime_.clear();
}

HybridDevice HybridDevice::load(const hy::Overlay& overlay, unsigned max_rows, std::ostream& log, hy::RowWindow head_rows,
                                const hy::RowWindowMap* site_rows) {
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
            // A routed (rot-lut325) site is the family's bank, assembled and launched by its routed site, not a matrix here.
            if (!site.bound || site.role == hy::Role::routed_expert) continue;
            weight::rot_lut::PackMatrix host;
            if (const auto status = overlay.bind(site, host); !status)
                return decline(profile::DeclineOrigin::load, site.tensor + ": " + status.detail);
            const bool head = site.family_role == hy::Role::head;
            const hy::RowWindow row_window = hy::site_window(site, head_rows, site_rows);
            if (!row_window.whole() && !hy::inside(row_window, host.rows))
                return decline(profile::DeclineOrigin::load,
                               site.tensor + ": row window [" + std::to_string(row_window.first) + ", +" +
                                   std::to_string(row_window.count) + ") is outside the pack's " + std::to_string(host.rows) + " rows");
            // A row window uploads this rank's rows only; every unwindowed site is uploaded as stored.
            const bool window = !row_window.whole();
            Matrix matrix{site.tensor, site.role, head,
                          window ? DeviceMatrix::upload_rows(host, row_window.first, row_window.count) : DeviceMatrix::upload(host),
                          window ? row_window.first : 0U, host.rows};
            if (window)
                out.trimmed_ += weight::rot_lut::resident_bytes(host.bits, host.columns, host.rows) - matrix.device.device_bytes();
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
    out.content_hex_ = overlay.content_hex();
    out.regime_ = overlay.regime();
    return out;
}

std::uint64_t HybridDevice::planned_bytes(const hy::Overlay& overlay, unsigned max_rows, hy::RowWindow head_rows,
                                          const hy::RowWindowMap* site_rows) {
    return hy::planned_device_bytes(overlay, max_rows, head_rows, site_rows);
}

HybridDevice HybridDevice::open(const hy::Family& family, const hy::Request& request, std::string_view regime,
                                unsigned max_rows, std::ostream& log, hy::RowWindow head_rows,
                                const hy::RowWindowMap* site_rows) {
    if (!request.on()) return {};
    return load(hy::Overlay::open(family, request, regime, log), max_rows, log, head_rows, site_rows);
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
    if (m->whole_rows != vocab || whole.columns != hidden)
        return decline("pack shape " + std::to_string(m->whole_rows) + " x " + std::to_string(whole.columns) +
                       " is not the loaded model's " + std::to_string(vocab) + " x " + std::to_string(hidden));
    if (count == 0U || first > vocab || count > vocab - first)
        return decline("vocabulary slice [" + std::to_string(first) + ", +" + std::to_string(count) + ") is outside the head");
    // `whole` holds entry rows [first_row, first_row + whole.rows): a slice must lie inside the resident window.
    if (first < m->first_row || first - m->first_row > whole.rows || count > whole.rows - (first - m->first_row))
        return decline("vocabulary slice [" + std::to_string(first) + ", +" + std::to_string(count) +
                       ") is outside the resident head rows [" + std::to_string(m->first_row) + ", +" + std::to_string(whole.rows) + ")");
    return {whole.window(static_cast<std::uint32_t>(first - m->first_row), static_cast<std::uint32_t>(count)), m->role};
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
                          hipStream_t stream, unsigned lane_rows) const {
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
        1U, [&](std::size_t) { return IntegerTarget{&view, out}; }, stream, lane_rows));
    return true;
}

bool HybridDevice::launch_swiglu_integer(const MatrixView& down, hy::Role role, hy::Pass pass, const float* gate,
                                         const float* up, unsigned rows, float limit, float* out, hipStream_t stream,
                                         unsigned lane_rows) const {
    if (matrices_.empty() || down.rows == 0U || rows == 0U) return false;
    if (hy::route(role, pass, rows, wide_) != hy::Evaluation::integer) return false;
    if (!down.admitted() || down.columns > width_ || gate == nullptr || up == nullptr || out == nullptr)
        throw std::invalid_argument("hybrid rot-lut: swiglu launch outside the loaded overlay");
    const unsigned capacity = std::min(max_rows_, hy::kIntegerRows);
    for (unsigned first = 0; first < rows;) {
        const unsigned n = rows - first < capacity ? rows - first : capacity;
        const std::size_t in_offset = std::size_t{first} * down.columns;
        hip_check(pack_swiglu_a8(gate + in_offset, up + in_offset, n, down.columns, limit, codes_, scales_, stream),
                  "SwiGLU A8 input pack");
        hip_check(integer(down, codes_, scales_, n, out + std::size_t{first} * down.rows, stream, lane_rows),
                  "integer projection");
        first += n;
    }
    return true;
}

bool HybridDevice::launch_halves_integer(const MatrixView& down, hy::Role role, hy::Pass pass, const float* first_half,
                                         const float* second_half, unsigned rows, unsigned half_columns, float* out,
                                         hipStream_t stream, unsigned lane_rows) const {
    if (matrices_.empty() || down.rows == 0U || rows == 0U) return false;
    if (hy::route(role, pass, rows, wide_) != hy::Evaluation::integer) return false;
    if (!down.admitted() || half_columns == 0U || half_columns > (~0U / 2U) || 2U * half_columns != down.columns ||
        down.columns > width_ || first_half == nullptr || second_half == nullptr || out == nullptr)
        throw std::invalid_argument("hybrid rot-lut: halves launch outside the loaded overlay");
    const unsigned capacity = std::min(max_rows_, hy::kIntegerRows);
    for (unsigned first = 0; first < rows;) {
        const unsigned n = rows - first < capacity ? rows - first : capacity;
        const std::size_t in_offset = std::size_t{first} * half_columns;
        hip_check(pack_a8_halves(first_half + in_offset, second_half + in_offset, n, half_columns, codes_, scales_, stream),
                  "halves A8 input pack");
        hip_check(integer(down, codes_, scales_, n, out + std::size_t{first} * down.rows, stream, lane_rows),
                  "integer projection");
        first += n;
    }
    return true;
}

void HybridDevice::launch_status(hipError_t status) {
    hip_check(status, "integer projection");
}

}  // namespace strix::hip_rot_lut
