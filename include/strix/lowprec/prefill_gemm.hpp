#pragma once

#include "strix/lowprec/capability.hpp"
#include "strix/lowprec/format.hpp"

#include <cstdint>

namespace strix::lowprec {

// Native implementations available to tall prefill. Device support is only
// one part of admission: the backend checks its compiled image and operand
// geometry, and the profile resolver owns quality and timing qualification.
enum class PrefillGemm : std::uint8_t { row_e4m3, grouped_nvfp4, grouped_mxfp8, grouped_iu4a4 };

struct PrefillGemmCapability {
    PrefillGemm body;
    Device device;
    MatrixClass matrix;
    Operand weights;
};

inline constexpr Operand kPrefillE4m3Rows{
    Format::fp8_e4m3, {ScaleGranularity::row, ScaleEncoding::fp32, 0}};
inline constexpr Operand kPrefillMxfp8Groups{
    Format::fp8_e4m3, {ScaleGranularity::group, ScaleEncoding::e8m0, 32}};
inline constexpr Operand kPrefillIu4Groups{
    Format::int4, {ScaleGranularity::group, ScaleEncoding::fp32, 128}};
inline constexpr PrefillGemmCapability kPrefillGemmCapabilities[]{
    {PrefillGemm::row_e4m3, Device::sm_120, MatrixClass::fp8_e4m3, kPrefillE4m3Rows},
    {PrefillGemm::grouped_nvfp4, Device::sm_120, MatrixClass::nvfp4, {Format::nvfp4}},
    {PrefillGemm::grouped_mxfp8, Device::sm_120, MatrixClass::fp8_e4m3, kPrefillMxfp8Groups},
    {PrefillGemm::grouped_iu4a4, Device::rdna3, MatrixClass::iu4, kPrefillIu4Groups},
    {PrefillGemm::grouped_iu4a4, Device::rdna35, MatrixClass::iu4, kPrefillIu4Groups},
    {PrefillGemm::grouped_iu4a4, Device::rdna4, MatrixClass::iu4, kPrefillIu4Groups},
};

[[nodiscard]] constexpr bool has_prefill_gemm(PrefillGemm body, DeviceCaps caps) noexcept {
    for (const auto& entry : kPrefillGemmCapabilities)
        if (entry.body == body && matches_device(entry.device, caps.device) && caps.supports(entry.matrix)) return true;
    return false;
}

} // namespace strix::lowprec
