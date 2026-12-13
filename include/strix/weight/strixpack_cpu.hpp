#pragma once

#include "strix/weight/host_lowbit.hpp"

#include <span>

namespace strix::weight::sp {

enum class CpuIsa { automatic, scalar, avx2, avx512, neon };
[[nodiscard]] bool cpu_supports(CpuIsa isa) noexcept;
[[nodiscard]] CpuIsa selected_cpu_isa() noexcept;

// Validated v1 operands only: a matching header, columns divisible by 128 and
// tightly packed [rows, columns] weights. The caller owns buffers and geometry.
// An unavailable requested ISA falls back to scalar.
using DecodeRows = void (*)(const Header&, const std::uint8_t*, std::size_t, std::size_t, float*);
using ProjectRows = void (*)(const Header&, const std::uint8_t*, std::size_t, std::size_t, const float*, float*);

// Each pointer addresses one K-wide input. Output [inputs.size()][rows] follows
// pointer order. Repeated inputs are valid and need no contiguous staging.
using ProjectBatch = void (*)(const Header&, const std::uint8_t*, std::size_t, std::size_t,
                              std::span<const float* const> inputs, float*);
[[nodiscard]] ProjectBatch cpu_project_batch(unsigned bits, CpuIsa isa = CpuIsa::automatic) noexcept;
[[nodiscard]] DecodeRows cpu_decode(unsigned bits, CpuIsa isa = CpuIsa::automatic) noexcept;
[[nodiscard]] ProjectRows cpu_project(unsigned bits, CpuIsa isa = CpuIsa::automatic) noexcept;

}  // namespace strix::weight::sp
