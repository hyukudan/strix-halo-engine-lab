#pragma once

#include "strix/serve/json.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace strix::serve {

enum class RepetitionMode { off, observe };
[[nodiscard]] RepetitionMode repetition_mode(std::string_view word);

struct RepetitionReport {
    std::size_t tokens = 0;
    std::size_t period = 0;
    std::size_t coverage = 0;
    std::size_t end = 0;  // exclusive, in committed IDs
    bool excluded = false;

    [[nodiscard]] Json json() const;
};

// Call only in OBSERVE at the terminal receipt boundary. The owner already
// holds the committed IDs. No candidate, rollback or sampler hook is needed.
[[nodiscard]] RepetitionReport observe_repetition(std::span<const std::uint32_t> committed,
                                                  std::string_view text = {}, bool structured = false) noexcept;

}  // namespace strix::serve
