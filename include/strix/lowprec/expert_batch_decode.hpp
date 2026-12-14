#pragma once

#include "strix/exec/cohort_limits.hpp"
#include "strix/lowprec/capability.hpp"
#include "strix/profile/decline.hpp"
#include "strix/weight/formats/microscaled.hpp"

#include <string_view>

namespace strix::lowprec {

// Packed R1 and grouped BF16 tiles have different accumulation orders. This
// candidate keeps the expert weight storage and uses the existing BF16 tile.
inline constexpr std::string_view kGroupedBf16DecodeIdentity = "grouped-bf16-expert-decode-v1";
inline constexpr std::string_view kHipGroupedBf16DecodeIdentity = "grouped-bf16-expert-decode-v2";
inline constexpr std::string_view kCudaFixedGroupedBf16DecodeIdentity = "grouped-bf16-expert-decode-cuda-all-target@1";
inline constexpr std::string_view kCudaFixedGroupedBf16Value = "all";

inline constexpr std::string_view kHipGroupedFp16DecodeIdentity = "grouped-fp16-expert-decode-v1";
inline constexpr std::string_view kHipGroupedFp16PostDownIdentity = "grouped-fp16-expert-decode-v3";

enum class HipGroupedFp16 { off, preweighted, postweighted };

[[nodiscard]] constexpr std::string_view hip_grouped_fp16_identity(HipGroupedFp16 mode) {
    return mode == HipGroupedFp16::postweighted ? kHipGroupedFp16PostDownIdentity : kHipGroupedFp16DecodeIdentity;
}

[[nodiscard]] constexpr std::string_view hip_grouped_fp16_value(HipGroupedFp16 mode) {
    switch (mode) {
    case HipGroupedFp16::preweighted: return "1";
    case HipGroupedFp16::postweighted: return "2";
    default: return "0";
    }
}

struct ExpertBatchDecodeCapability {
    MatrixClass activation = MatrixClass::none;
    unsigned min_rows = 0;
    unsigned max_rows = 0;
    bool register_wmma = false;
    bool includes_verify = false;
    bool cuda_fixed = false;
    HipGroupedFp16 hip_fp16 = HipGroupedFp16::off;  // Independent of the incumbent BF16 target.

    [[nodiscard]] constexpr bool uses_hip_fp16() const noexcept { return hip_fp16 != HipGroupedFp16::off; }

    // A unified pass uses prefill arithmetic even for target rows.
    [[nodiscard]] constexpr bool shares_prefill_program() const noexcept { return !includes_verify; }

    [[nodiscard]] constexpr bool uses_target_phase(bool decode, bool prefill) const noexcept {
        return includes_verify ? !prefill : decode;
    }

    [[nodiscard]] constexpr std::string_view identity() const noexcept {
        if (cuda_fixed) return kCudaFixedGroupedBf16DecodeIdentity;
        return includes_verify ? kHipGroupedBf16DecodeIdentity : kGroupedBf16DecodeIdentity;
    }

    [[nodiscard]] constexpr bool admits_rows(unsigned rows) const noexcept {
        return activation == MatrixClass::bf16 && rows >= min_rows && rows <= max_rows;
    }

    [[nodiscard]] constexpr bool admits(unsigned rows, weight::microscaled::MatrixFormat weights) const noexcept {
        using enum weight::microscaled::MatrixFormat;
        return admits_rows(rows) && (weights == nvfp4 || weights == mxfp8);
    }

    [[nodiscard]] constexpr bool admits_target(unsigned rows, bool decode, bool prefill) const noexcept {
        return uses_target_phase(decode, prefill) && admits_rows(rows);
    }

    [[nodiscard]] constexpr bool admits_target(unsigned rows, weight::microscaled::MatrixFormat weights,
                                                bool decode, bool prefill) const noexcept {
        return uses_target_phase(decode, prefill) && admits(rows, weights);
    }
};

// A resident program binds one decode/verify arithmetic for every loaded
// expert image and every physical width it can submit.
template <class Format>
[[nodiscard]] inline ExpertBatchDecodeCapability bind_resident_expert_batch_decode(ExpertBatchDecodeCapability requested,
    unsigned max_rows, unsigned images, Format format, std::string_view setting, std::ostream& out) {
    if (!requested.includes_verify) return requested;
    const char* reason = nullptr;
    if (requested.min_rows != 1U || !requested.admits_rows(max_rows) || images == 0U) {
        reason = "grouped BF16 cannot cover every resident decode and verify width";
    } else {
        for (unsigned image = 0U; image < images; ++image) {
            if (requested.admits(max_rows, format(image))) continue;
            reason = "a resident expert image is outside the grouped BF16 format set";
            break;
        }
    }
    if (!reason) return requested;
    profile::record_decline({std::string(setting), std::string(requested.identity()), "packed-r1",
        profile::DeclineOrigin::load, "resident decode and verify", reason}, out);
    return {};
}

// Implementation availability. Per-profile defaults additionally require a
// model, device and workload receipt for this identity.
[[nodiscard]] constexpr ExpertBatchDecodeCapability expert_batch_decode_capability(DeviceCaps caps,
                                                                           bool fixed_cuda = false) noexcept {
    if (!caps.supports(MatrixClass::bf16)) return {};
    if (matches_device(Device::sm_120, caps.device))
        return {.activation = MatrixClass::bf16, .min_rows = fixed_cuda ? 1U : 33U,
                .max_rows = exec::kCohortTableMaxRows, .register_wmma = false,
                .includes_verify = fixed_cuda, .cuda_fixed = fixed_cuda};
    if (fixed_cuda) return {};
    if (is_rdna35(caps.device) || caps.device == Device::rdna3)
        return {.activation = MatrixClass::bf16, .min_rows = 1U, .max_rows = exec::kCohortTableMaxRows,
                .register_wmma = false, .includes_verify = true};
    return {};
}

// gfx1151 can also request register scheduling for the grouped BF16 target.
[[nodiscard]] constexpr ExpertBatchDecodeCapability hip_register_decode_capability(std::string_view target) noexcept {
    const auto arch = target.substr(0, target.find(':'));
    if (arch != "gfx1151") return {};
    return {.activation = MatrixClass::bf16, .min_rows = 1U, .max_rows = exec::kCohortTableMaxRows,
            .register_wmma = true, .includes_verify = true};
}

// Block-scaled activations and MMA reductions change the decode identity,
// including with the checkpoint's original expert weights.
inline constexpr std::string_view kBlockScaledDecodeIdentity = "grouped-nvfp4-mxfp8-expert-decode-v1";

struct BlockScaledDecodeCapability {
    bool nvfp4 = false;
    bool mxfp8 = false;

    [[nodiscard]] constexpr bool admits(weight::microscaled::MatrixFormat weights) const noexcept {
        using ExpertFormat = weight::microscaled::MatrixFormat;
        return (weights == ExpertFormat::nvfp4 && nvfp4) || (weights == ExpertFormat::mxfp8 && mxfp8);
    }

    [[nodiscard]] constexpr bool available() const noexcept { return nvfp4 || mxfp8; }
};

[[nodiscard]] constexpr BlockScaledDecodeCapability block_scaled_decode_capability(DeviceCaps caps) noexcept {
    if (!matches_device(Device::sm_120, caps.device)) return {};
    return {caps.supports(MatrixClass::nvfp4), caps.supports(MatrixClass::fp8_e4m3)};
}

} // namespace strix::lowprec
