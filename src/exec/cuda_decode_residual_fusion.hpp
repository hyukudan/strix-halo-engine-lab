#pragma once

#include "strix/env_flags.hpp"

#include <cstdio>

namespace strix::exec::cuda_decode_fusion {

// CUDA cohort decode residual fusions (the CUDA twins of STRIX_HIP_DECODE_RESIDUAL_FUSION), one switch:
//   read_norm  the bank readout + layer-input RMSNorm of the cohort's rows as one launch
//              (core::residual_mix::try_launch_residual_read_norm, CUDA body cuda/core/mix_cuda_read_norm.cuh);
//   conv_add   the lane post convolution + residual add as one launch
//              (attn_core::launch_prepared_gqa_post_convolution_lanes_add).
// Both store the separate leaves' bits (EXACT and FAST unchanged); they only remove graph nodes. Default OFF until
// the TICKET's identity and timing cells; STRIX_CUDA_DECODE_RESIDUAL_FUSION=1 enables it. Unrecognized values
// keep it off. Decode only: a prefill chunk keeps its split chain.
inline constexpr const char* kSwitch = "STRIX_CUDA_DECODE_RESIDUAL_FUSION";
inline constexpr bool kDefault = false;

struct Resolved {
    bool on = false;
    bool from_env = false;
};

[[nodiscard]] inline Resolved resolve(const char* raw) {
    const int value = envcfg::boolean_value(raw);
    return {value < 0 ? kDefault : value != 0, value >= 0};
}

// Admission of one fused site: the switch, decode (not a prefill chunk) and rows the engine bound to the fused shape.
[[nodiscard]] constexpr bool admitted(bool enabled, bool prefill, bool bound) noexcept {
    return enabled && !prefill && bound;
}

// Resolved once per process (eager execution and graph capture select the same schedule), with its receipt.
inline bool enabled() {
    static const bool on = [] {
        const char* raw = envcfg::lookup_unrecorded(kSwitch);
        const auto resolved = resolve(raw);
        envcfg::record(kSwitch, raw, resolved.on ? "1" : "0");
        std::fprintf(stderr,
                     "strix-cuda-residual-fusion/v1 state=%s source=%s sites=read_norm,conv_add class=exact\n",
                     resolved.on ? "on" : "off", resolved.from_env ? "env" : "default");
        return resolved.on;
    }();
    return on;
}

}  // namespace strix::exec::cuda_decode_fusion
