#pragma once

#include "core/gpu_port.hpp"
#include "strix/metal/batch.hpp"

namespace strix::metal {

std::unique_ptr<core::DenseReference> open_reference(core::gpu_port::Capabilities* = nullptr);
std::unique_ptr<core::DenseReference> open_reference(const Options&, core::gpu_port::Capabilities* = nullptr);

} // namespace strix::metal
