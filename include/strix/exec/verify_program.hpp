#pragma once

#include "strix/exec/program.hpp"
#include "strix/spec/verify/linear_verify_step.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::exec {

enum class VerifyFamily { dense, moe };

[[nodiscard]] std::uint32_t verify_bucket(std::uint32_t active_rows, VerifyFamily family = VerifyFamily::dense);

// Preserve the family's context class and arithmetic identity. Rows is the
// physical T bucket. Families with width-sensitive leaves can use exact T.
[[nodiscard]] constexpr ProgramKey verify_program_key(ProgramKey family, std::uint32_t rows) {
    if (rows == 0U || rows > kStepMaskRows) throw std::invalid_argument("invalid verify program width");
    family.phase = Phase::verify;
    family.rows = rows;
    return family;
}

// Positions, tokens and the active row count are runtime descriptor fields.
// Every step with the same key can reuse one compiler/executor program.
[[nodiscard]] constexpr StepBlock verify_program_step(const ProgramKey& key, std::span<const std::uint32_t> ids,
                                                      std::uint32_t first_position, std::uint32_t slot,
                                                      session::LinearVerifyRows convention, std::uint32_t step = 0U) {
    if (key.phase != Phase::verify || key.tree) throw std::invalid_argument("expected a linear verify program");
    return session::linear_verify_step({key.rows, first_position, slot, step, convention}, ids);
}

}  // namespace strix::exec
