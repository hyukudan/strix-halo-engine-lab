#pragma once

#include "strix/lowprec/contract.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::lowprec {

// Owning, tightly packed host fixture. view() borrows its storage.
struct ReferenceMatrix {
    Operand operand;
    std::size_t rows{};
    std::size_t columns{};
    std::size_t code_stride{};
    std::size_t scale_stride{};
    std::vector<std::uint8_t> codes;
    std::vector<std::uint8_t> scales;
    std::vector<float> outer_scales;
    std::array<std::uint8_t, weight::sp::kHeaderBytes> metadata{};
    [[nodiscard]] OperandView view() const noexcept;
};

// Encode a contiguous row-major FP32 matrix into the declared storage.
// Scaled planar integers use symmetric max-abs scales and nearest-even
// saturation. NVFP4 and SP use the shared packers. Q4K uses affine min/max
// fits for deterministic fixtures. The input must be finite for scaled formats.
[[nodiscard]] ReferenceMatrix pack_reference(Operand operand, std::span<const float> values,
                                             std::size_t rows, std::size_t columns);
// Decode the stored values to FP32 in logical row/column order. INT32 is a
// GEMM output and has no operand packing policy.
[[nodiscard]] std::vector<float> unpack_reference(Operand operand, OperandView view,
                                                 std::size_t rows, std::size_t columns);

// Host oracle entry points. Invalid descriptors/geometry throw
// std::invalid_argument and out-of-range integer accumulators throw
// std::overflow_error.
void gemm_q_reference(const GemmQContract& contract, const GemmQArgs& args);
void kv_q_reference(const KvQReadContract& contract, const KvQReadArgs& args);
// Oracle of the BF16 dequantization body, using the same source views.
void kv_q_bf16_fallback_reference(const KvQReadContract& contract, const KvQReadArgs& args);

}  // namespace strix::lowprec
