#pragma once

#include <array>
#include "strix/lowprec/capability.hpp"
#include "strix/weight/formats/microscaled.hpp"

namespace strix::lowprec {

// Routed GEMM consumes one matrix per selected expert. A BF16 body decodes
// the stored weights to BF16, and the block-scaled body consumes packed
// operands directly. Both accumulate in FP32 before the projection epilogue.
enum class MoeProjectionBody : std::uint8_t { packed_bf16, block_scaled };
using MoeWeightFormat = weight::microscaled::MatrixFormat;

struct MoeProjectionContract {
    MoeWeightFormat weights;
    MoeProjectionBody body;
    constexpr bool operator==(const MoeProjectionContract&) const noexcept = default;
};

struct MoeProjectionCapability {
    MoeProjectionContract contract;
    InstructionFamily family;
    MatrixClass matrix;
};

inline constexpr std::array kMoeProjectionCapabilities{
    MoeProjectionCapability{{MoeWeightFormat::nvfp4, MoeProjectionBody::packed_bf16},
                            InstructionFamily::rdna_wmma, MatrixClass::bf16},
    MoeProjectionCapability{{MoeWeightFormat::mxfp8, MoeProjectionBody::packed_bf16},
                            InstructionFamily::rdna_wmma, MatrixClass::bf16},
    MoeProjectionCapability{{MoeWeightFormat::affine4, MoeProjectionBody::packed_bf16},
                            InstructionFamily::rdna_wmma, MatrixClass::bf16},
    MoeProjectionCapability{{MoeWeightFormat::nvfp4, MoeProjectionBody::packed_bf16},
                            InstructionFamily::nv_blackwell, MatrixClass::bf16},
    MoeProjectionCapability{{MoeWeightFormat::mxfp8, MoeProjectionBody::packed_bf16},
                            InstructionFamily::nv_blackwell, MatrixClass::bf16},
    MoeProjectionCapability{{MoeWeightFormat::nvfp4, MoeProjectionBody::block_scaled},
                            InstructionFamily::nv_blackwell, MatrixClass::nvfp4},
    MoeProjectionCapability{{MoeWeightFormat::mxfp8, MoeProjectionBody::block_scaled},
                            InstructionFamily::nv_blackwell, MatrixClass::fp8_e4m3},
};

[[nodiscard]] constexpr bool supports_moe_projection(DeviceCaps caps, MoeProjectionContract contract) noexcept {
    // The CUDA block-scaled MoE body is compiled for SM120 and SM121.
    if (contract.body == MoeProjectionBody::block_scaled && !matches_device(Device::sm_120, caps.device)) return false;
    for (const auto& entry : kMoeProjectionCapabilities)
        if (entry.contract == contract && entry.family == caps.family)
            return caps.supports(entry.matrix);
    return false;
}

} // namespace strix::lowprec
