#pragma once

#include "strix/deepseek41_model.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace strix::deepseek41 {

// Deployment sizing has the batch plan's mask before the banks are resident.
// DevicePrefill also checks the mask against the borrowed banks before upload.
// `routed` (a routed-expert pack outside the GGUF, validate_batch_target) binds every layer of a slim target by itself:
// no overlay and no mask then.
[[nodiscard]] inline TargetModel validate_prefill_target(const gguf::FileInfo& info,
                                                         const std::vector<bool>& replaced,
                                                         const weight::hybrid_rot_lut::Overlay* overlay,
                                                         const SlimRoutedBinder& routed = {}) {
    if (!info.find_metadata("deepseek41.slim.pack")) return validate_target(info);
    if (routed) return overlay ? validate_batch_target(info, *overlay, routed) : validate_routed_batch_target(info, routed);
    if (!overlay) throw std::invalid_argument("ds41 prefill: slim target requires the batch overlay");
    auto model = validate_batch_target(info, *overlay);
    if (replaced.size() != model.config.num_hidden_layers ||
        !std::all_of(replaced.begin(), replaced.end(), [](bool bound) { return bound; }))
        throw std::invalid_argument("ds41 prefill: slim target requires full routed bank coverage");
    return model;
}

} // namespace strix::deepseek41
