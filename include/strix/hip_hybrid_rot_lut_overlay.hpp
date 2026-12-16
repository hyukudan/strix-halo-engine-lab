#pragma once
// Device half of the hybrid sidecar overlay (strix/weight/hybrid_rot_lut_overlay.hpp): the bound matrices of an
// admitted overlay resident on the current device, the input packs of a pass, and the one launch a family's site
// calls. Every evaluation is a launch of strix/hip_rot_lut_launcher.hpp; no kernel lives here.
//
//   HybridDevice::load      uploads the bound sites of an overlay and allocates the input packs for `max_rows` input
//                           rows. With a head window (weight::hybrid_rot_lut::RowWindow, a tensor-parallel rank's
//                           vocabulary slice) only those rows of the head are uploaded; head_window then serves
//                           slices inside it, with the same bits as the same slice of a whole upload. A failure (device memory, a tensor schedule the device lacks, a payload that does
//                           not verify) is one strix-decline/v1 record and an object that is off: nothing is half
//                           bound, the family keeps every incumbent matrix.
//   HybridDevice::matrix    the resident view of a tensor, or nullptr (not in the pack, role not bound).
//   HybridDevice::head      the resident vocabulary head, whatever the source checkpoint names it.
//   HybridDevice::launch    FP32 input rows [rows][columns] -> out[row * view.rows + output], through the evaluation
//                           weight::hybrid_rot_lut::route names for the pass. Returns false, and launches nothing,
//                           when the pass keeps the incumbent (a drafter matrix outside a draft pass, an object that
//                           is off): the caller then runs its own matrix. Throws std::runtime_error on a HIP failure.
//
// A view may be cut with MatrixView::window (a rank's vocabulary slice of the head). The input packs are one scratch
// per object: one launch at a time, on any stream, like the owner's own activation buffers. A pass wider than
// weight::hybrid_rot_lut::kIntegerRows is cut into integer launches of that many rows (the same bits as one row at a time).
// Off costs one pointer test at the site and nothing at load.
// Home: shared (HIP backend launch).
#include "strix/hip_rot_lut_launcher.hpp"
#include "strix/weight/hybrid_rot_lut_overlay.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace strix::hip_rot_lut {

// The overlay keeps its own integer window (the rows its input packs are sized for); the launcher admits wider batches.
static_assert(weight::hybrid_rot_lut::kIntegerRows <= kMaxRowsInteger, "the route's integer window fits one launcher batch");

class HybridDevice {
public:
    struct Matrix {
        std::string tensor;
        weight::hybrid_rot_lut::Role role = weight::hybrid_rot_lut::Role::unknown;  // what it serves (the pack label)
        bool head = false;                                                           // the family's vocabulary head
        DeviceMatrix device;
        std::uint32_t first_row = 0;   // the entry row device row 0 holds (a head window), else 0
        std::uint32_t whole_rows = 0;  // rows of the pack entry (device.view().rows when the whole entry is resident)
    };

    HybridDevice();
    HybridDevice(HybridDevice&&) noexcept;
    HybridDevice& operator=(HybridDevice&&) noexcept;
    HybridDevice(const HybridDevice&) = delete;
    HybridDevice& operator=(const HybridDevice&) = delete;
    ~HybridDevice();

    // `head_rows`: the rows of the head this rank keeps (whole when empty). `site_rows`: optional per-tensor row
    // windows (e.g. rank halves of split shared experts). Any window outside its matrix is one decline.
    [[nodiscard]] static HybridDevice load(const weight::hybrid_rot_lut::Overlay& overlay, unsigned max_rows, std::ostream& log,
                                           weight::hybrid_rot_lut::RowWindow head_rows = {},
                                           const weight::hybrid_rot_lut::RowWindowMap* site_rows = nullptr);
    // Overlay::open and load in one call: what a family's engine runs at load when the request is on.
    [[nodiscard]] static HybridDevice open(const weight::hybrid_rot_lut::Family& family,
                                           const weight::hybrid_rot_lut::Request& request, std::string_view regime,
                                           unsigned max_rows, std::ostream& log,
                                           weight::hybrid_rot_lut::RowWindow head_rows = {},
                                           const weight::hybrid_rot_lut::RowWindowMap* site_rows = nullptr);

    // The device bytes load() holds for these arguments (matrices, as stored or as a row window, and the input packs),
    // from the admitted sites alone: no device, no payload read. A memory ledger counts this before the load runs; load()
    // never holds more (a decline holds nothing). Zero for an off overlay or an overlay with no bound matrix.
    [[nodiscard]] static std::uint64_t planned_bytes(const weight::hybrid_rot_lut::Overlay& overlay, unsigned max_rows,
                                                     weight::hybrid_rot_lut::RowWindow head_rows = {},
                                                     const weight::hybrid_rot_lut::RowWindowMap* site_rows = nullptr);

    // What a head site launches: rows [first, first + count) of the resident head (a rank's vocabulary slice) and the
    // role it serves. Empty (rows == 0) when there is no resident head; a head whose shape is not `vocab` x `hidden`,
    // or a slice outside it, is one decline record and an empty window.
    struct HeadWindow {
        MatrixView view{};
        weight::hybrid_rot_lut::Role role = weight::hybrid_rot_lut::Role::unknown;
        [[nodiscard]] explicit operator bool() const noexcept { return view.rows != 0U; }
    };
    [[nodiscard]] HeadWindow head_window(std::uint64_t vocab, std::uint64_t hidden, std::uint64_t first, std::uint64_t count,
                                         std::ostream& log) const;

    [[nodiscard]] bool on() const noexcept { return !matrices_.empty(); }
    [[nodiscard]] const Matrix* matrix(std::string_view tensor) const noexcept;
    // The resident vocabulary head, or nullptr (no head in the pack, the role not selected or not bound).
    [[nodiscard]] const Matrix* head() const noexcept;
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return bytes_; }
    // Device bytes the rows outside the head window would have taken (zero for a whole upload).
    [[nodiscard]] std::uint64_t trimmed_bytes() const noexcept { return trimmed_; }
    [[nodiscard]] const std::string& tag() const noexcept { return tag_; }
    [[nodiscard]] const std::string& content_hex() const noexcept { return content_hex_; }
    [[nodiscard]] weight::hybrid_rot_lut::WideRoute wide() const noexcept { return wide_; }
    [[nodiscard]] bool wide_f16_resident() const noexcept { return fp16_ != nullptr; }
    // Post-load effective identity for cross-rank agreement and cache keys (content-addressed, never path-based).
    [[nodiscard]] std::string effective_head_identity(bool requested, const HeadWindow& window) const {
        return weight::hybrid_rot_lut::effective_head_identity(
            requested, on() && static_cast<bool>(window), tag_, content_hex_, window.role, wide_, fp16_ != nullptr);
    }

    bool launch(const MatrixView& view, weight::hybrid_rot_lut::Role role, weight::hybrid_rot_lut::Pass pass, const float* input,
                unsigned rows, float* out, hipStream_t stream, unsigned lane_rows = kLaneScheduleRows) const;

    // Shared A8 input pack for `count` integer projections reading the same normalized FP32 input (e.g. q_a + kv or
    // shared gate + up). Packs once per chunk and launches every target with `lane_rows`.
    template <class TargetAt>
    bool launch_integer_group(weight::hybrid_rot_lut::Role role, weight::hybrid_rot_lut::Pass pass, const float* input,
                              unsigned rows, unsigned columns, std::size_t count, const TargetAt& target_at,
                              hipStream_t stream, unsigned lane_rows = kLaneScheduleRows) const {
        namespace hy = weight::hybrid_rot_lut;
        if (!on() || count == 0U || columns > width_ ||
            hy::route(role, pass, rows, wide_) != hy::Evaluation::integer)
            return false;
        launch_status(project_integer_group(input, rows, columns, codes_, scales_,
                                            std::min(max_rows_, hy::kIntegerRows), count, target_at, stream, lane_rows));
        return true;
    }

    // Fused clamped FP32 SwiGLU -> rotated A8 pack -> integer projection (eliminates the separate SwiGLU kernel and
    // FP32 intermediate buffer; bitwise identical to enqueue_swiglu_f32 + launch).
    bool launch_swiglu_integer(const MatrixView& down, weight::hybrid_rot_lut::Role role, weight::hybrid_rot_lut::Pass pass,
                               const float* gate, const float* up, unsigned rows, float limit, float* out,
                               hipStream_t stream, unsigned lane_rows = kLaneScheduleRows) const;

    // Fused split-half rotated A8 pack (first[row][0..half_columns) + second[row][0..half_columns)) -> integer
    // projection (eliminates any assemble copy kernel when half_columns is not a multiple of 256).
    bool launch_halves_integer(const MatrixView& down, weight::hybrid_rot_lut::Role role, weight::hybrid_rot_lut::Pass pass,
                               const float* first, const float* second, unsigned rows, unsigned half_columns, float* out,
                               hipStream_t stream, unsigned lane_rows = kLaneScheduleRows) const;

    // Decode is always integer for a bound head. Each output window must refer to the
    // resident head and the same normalized input. Preserve the overlay's row tiling.
    template <class TargetAt>
    bool launch_head_rows(const HeadWindow& first, const float* input, unsigned rows, std::size_t count,
                          const TargetAt& target_at, hipStream_t stream) const {
        namespace hy = weight::hybrid_rot_lut;
        if (!on() || !first || first.view.columns > width_ ||
            hy::route(first.role, hy::Pass::decode, rows, wide_) != hy::Evaluation::integer) return false;
        launch_status(project_integer_group(input, rows, first.view.columns, codes_, scales_,
            std::min(max_rows_, hy::kIntegerRows), count, target_at, stream));
        return true;
    }

private:
    static void launch_status(hipError_t status);
    void release() noexcept;
    std::vector<Matrix> matrices_;
    std::uint32_t* codes_ = nullptr;   // a8_code_words(integer rows, widest K)
    float* scales_ = nullptr;          // a8_scales(integer rows, widest K)
    std::uint16_t* fp16_ = nullptr;    // max_rows x widest K, wide route only
    unsigned max_rows_ = 0, width_ = 0;
    std::uint64_t bytes_ = 0, trimmed_ = 0;
    std::string tag_, content_hex_, regime_;
    weight::hybrid_rot_lut::WideRoute wide_ = weight::hybrid_rot_lut::WideRoute::off;
};

}  // namespace strix::hip_rot_lut
