#pragma once

#include "strix/env_flags.hpp"

namespace strix::serve {

enum class ResidentCudaControllerBand { off, all, rows17_to32, rows33_to64, rows65_to128 };

inline constexpr unsigned kCudaControllerMinRows = 17U;
inline constexpr unsigned kCudaControllerMaxRows = 128U;
inline constexpr auto kCudaControllerControl = "STRIX_SERVE_CUDA_CONTROLLER_SPLIT_K";
inline constexpr auto kCudaControllerIdentity = "resident-cuda-controller-split-k@1";

[[nodiscard]] inline ResidentCudaControllerBand resident_cuda_controller_band() {
    return static_cast<ResidentCudaControllerBand>(
        envcfg::choice(kCudaControllerControl, {"0", "1", "32", "64", "128"}, 0));
}

[[nodiscard]] constexpr bool cuda_controller_band_admits(ResidentCudaControllerBand band, unsigned rows) {
    if (rows < kCudaControllerMinRows || rows > kCudaControllerMaxRows) return false;
    if (band == ResidentCudaControllerBand::all) return true;
    if (rows <= 32U) return band == ResidentCudaControllerBand::rows17_to32;
    if (rows <= 64U) return band == ResidentCudaControllerBand::rows33_to64;
    return band == ResidentCudaControllerBand::rows65_to128;
}

[[nodiscard]] inline bool controller_fusion_enabled() {
    static const bool enabled = envcfg::flag("STRIX_RESIDUAL_CONTROLLER_FUSED", true, EnvFlagMatch::exact);
    return enabled;
}

}  // namespace strix::serve
