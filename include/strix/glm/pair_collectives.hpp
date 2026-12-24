#pragma once

#include "strix/env_flags.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/pair/tensor_collectives.hpp"
#include "strix/profile/pair_collectives.hpp"

#include <stdexcept>
#include <string_view>

namespace strix::glm {

// Explicit FAST/TURBO opt-in (glm-pf-wire-bf16-v1): the per-layer sequence-parallel AG and RS travel as BF16 images.
// Final hidden gathers (LM head, MTP prompt cache, drafter seed) keep FP32 in every setting.
inline bool prefill_wire_bf16() {
    return envcfg::choice("STRIX_GLM_PF_WIRE_BF16", {"0", "1"}, 0) == 1;
}

// Explicit opt-in / TURBO wire (STRIX_TP2_WIRE_INT8=1, glm-pf-wire-i8b64-maxabs-v1): the per-layer sequence-parallel
// AG and RS travel as block-scaled INT8 (i8b64) images. Final hidden gathers keep FP32 in every setting.
inline bool prefill_wire_int8() {
    return envcfg::flag("STRIX_TP2_WIRE_INT8", false, EnvFlagMatch::exact);
}

// Default decode exchange is XferExchange ("xfer") on host-only transports, and CommExchange ("comm") when a direct
// DeviceExchange (usb4gpu) is open on the communicator so decode routes through DeviceExchange unless
// STRIX_GLM_DECODE_XCH=xfer or an explicit --decode-xch xfer opts back into the host-transport XferExchange.
[[nodiscard]] inline bool resolve_decode_xfer(bool opt_decode_xfer, bool direct_available,
                                              const char* env_value, bool opt_explicit = false) {
    if (env_value != nullptr) {
        const std::string_view kind(env_value);
        if (kind != "comm" && kind != "xfer")
            throw std::invalid_argument("STRIX_GLM_DECODE_XCH must be comm or xfer");
        return kind == "xfer";
    }
    if (opt_explicit) return opt_decode_xfer;
    return direct_available ? false : opt_decode_xfer;
}

// STRIX_GLM_PF_SEQPAR=auto declines when a direct DeviceExchange (usb4gpu) is open so prefill routes through
// CommExchange -> Communicator::device_exchange(); explicit STRIX_GLM_PF_SEQPAR=1 still admits SeqparExchange.
[[nodiscard]] inline bool admit_seqpar_prefill(profile::PairCollectiveMode mode, bool eligible,
                                               bool direct_available, const char* reason) {
    if (mode == profile::PairCollectiveMode::automatic && direct_available) return false;
    return profile::admit_pair_collective(mode, eligible, reason);
}

inline constexpr pair::TensorCollectives kTensorCollectives{
    static_cast<unsigned>(model_data::glm_5_3_flash::dims::hidden), pair::NormImage::fp32, true, true};

inline constexpr profile::DefaultItem kOwnerNorm{
    "pf-seqpar", "STRIX_GLM_PF_SEQPAR", "auto", "0",
    "Guard: ordinary TP2 ownership, pipeline-capable prefill and at least two rows; auto declines to legacy",
    false, true};

}  // namespace strix::glm
